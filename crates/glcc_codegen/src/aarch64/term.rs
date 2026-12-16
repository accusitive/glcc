use glcc_mir::{Block, Function, Terminator};

use crate::isa::RetLoc;
use crate::machine::{BlockId, JumpTable, MInst, OpId, Operand, PReg, Reg, VReg, Width};
use crate::sel::{FuncSel, case_bits, value_width};

use super::cond::{cond_cc, icc};
use super::helpers::{canonicalize, piece_stride};
use super::mem::copy_bytes;
use super::regs;
use super::tables::{Op, op_id};

fn cmp_case(sel: &mut FuncSel, scrut: crate::machine::VReg, width: Width, bits: u64) {
    // imm12 covers 0..4095; the encoder materializes anything else.
    if bits <= 4095 {
        sel.emit(MInst::new(
            op_id(Op::CmpI),
            width,
            smallvec::smallvec![Operand::Reg(Reg::V(scrut)), Operand::Imm(bits as i64)],
        ));
    } else {
        let c = sel.alloc_vreg();
        sel.emit(MInst::new(
            sel.isa.const_move_op(bits as i64),
            width,
            smallvec::smallvec![Operand::Reg(Reg::V(c)), Operand::Imm(bits as i64)],
        ));
        sel.emit(MInst::new(
            op_id(Op::CmpRR),
            width,
            smallvec::smallvec![Operand::Reg(Reg::V(scrut)), Operand::Reg(Reg::V(c))],
        ));
    }
}

/// A jump table pays off when the case values are dense: at most two
/// spare entries per case. The low immediate fields (`sub`/`cmp`) keep
/// the base and span inside 0..=4095.
fn dense_range(sorted: &[(u64, Block)]) -> Option<(u64, u64)> {
    if sorted.len() < 4 {
        return None;
    }
    let (min, max) = (sorted[0].0, sorted[sorted.len() - 1].0);
    let span = max.checked_sub(min)? + 1;
    (min <= 4095 && span <= 4096 && span <= 2 * sorted.len() as u64 + 16).then_some((min, max))
}

fn jump_table(sel: &mut FuncSel, scrut: VReg, width: Width, min: u64, max: u64, cases: &[(u64, Block)], default: BlockId) {
    let mut entries = vec![default; (max - min + 1) as usize];
    for &(bits, block) in cases {
        entries[(bits - min) as usize] = block.index() as BlockId;
    }
    // The ABI leaves a 32-bit argument's upper half unspecified; the
    // table index is a 64-bit register offset, so clear it first.
    let wide = if width == Width::W64 {
        scrut
    } else {
        let tmp = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::MovRR),
            Width::W32,
            smallvec::smallvec![Operand::Reg(Reg::V(tmp)), Operand::Reg(Reg::V(scrut))],
        ));
        tmp
    };
    let index = if min == 0 {
        wide
    } else {
        let tmp = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::SubI),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(tmp)), Operand::Reg(Reg::V(wide)), Operand::Imm(min as i64)],
        ));
        tmp
    };
    let body = sel.new_block();
    sel.emit(MInst::new(
        op_id(Op::CmpI),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(index)), Operand::Imm((max - min) as i64)],
    ));
    sel.emit_branch(
        MInst::new(op_id(Op::BCond), Width::W64, smallvec::smallvec![Operand::Imm(icc(glcc_mir::IcmpPred::Ugt) as i64)]),
        &[default, body],
        &[&[], &[]],
    );
    sel.set_cur(body);
    let mut targets: Vec<BlockId> = Vec::new();
    for &target in &entries {
        if !targets.contains(&target) {
            targets.push(target);
        }
    }
    let mut inst = MInst::new(op_id(Op::JmpTable), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(index))]);
    inst.jump_table = Some(Box::new(JumpTable { entries }));
    let args: Vec<&[VReg]> = vec![&[]; targets.len()];
    sel.emit_branch(inst, &targets, &args);
}

/// Lower a `switch` as a balanced search over the cases sorted by their
/// unsigned bit pattern: `log2(n)` compares instead of one per case, and
/// the ordering is a valid total order for signed and unsigned cases
/// alike. Each node tests equality against its pivot, then splits on the
/// pivot; the default is every miss' target.
fn switch_tree(sel: &mut FuncSel, scrut: crate::machine::VReg, width: Width, cases: &[(u64, Block)], default: BlockId) {
    if cases.is_empty() {
        sel.emit_branch(MInst::new(OpId::JMP, Width::W64, smallvec::smallvec![]), &[default], &[&[]]);
        return;
    }
    let eq = icc(glcc_mir::IcmpPred::Eq) as i64;
    if cases.len() == 1 {
        cmp_case(sel, scrut, width, cases[0].0);
        sel.emit_branch(
            MInst::new(op_id(Op::BCond), Width::W64, smallvec::smallvec![Operand::Imm(eq)]),
            &[cases[0].1.index() as BlockId, default],
            &[&[], &[]],
        );
        return;
    }
    let mid = cases.len() / 2;
    let (bits, target) = cases[mid];
    let probe = sel.new_block();
    cmp_case(sel, scrut, width, bits);
    sel.emit_branch(
        MInst::new(op_id(Op::BCond), Width::W64, smallvec::smallvec![Operand::Imm(eq)]),
        &[target.index() as BlockId, probe],
        &[&[], &[]],
    );
    sel.set_cur(probe);
    cmp_case(sel, scrut, width, bits);
    let lower = sel.new_block();
    let upper = sel.new_block();
    sel.emit_branch(
        MInst::new(op_id(Op::BCond), Width::W64, smallvec::smallvec![Operand::Imm(icc(glcc_mir::IcmpPred::Ult) as i64)]),
        &[lower, upper],
        &[&[], &[]],
    );
    sel.set_cur(lower);
    switch_tree(sel, scrut, width, &cases[..mid], default);
    sel.set_cur(upper);
    switch_tree(sel, scrut, width, &cases[mid + 1..], default);
}

// -- terminators -----------------------------------------------------------

pub(super) fn term_hook(sel: &mut FuncSel, mir: &Function, block: Block) -> bool {
    let term = mir.blocks[block].term.clone().expect("verified terminator");
    match term {
        Terminator::Return { val } => {
            match val {
                Some(v) => {
                    let ty = mir.values[v].ty.clone();
                    if ty.is_aggregate() {
                        match sel.isa.abi().ret_loc(&ty) {
                            RetLoc::Regs(pregs, n) => {
                                // Pieces of a small aggregate return in
                                // x0(+x1) or v0(+v1); HFA pieces sit at
                                // member stride.
                                let addr = sel.mem_of(mir, v);
                                let stride = piece_stride(&ty);
                                let mut ops = smallvec::SmallVec::new();
                                for (i, preg) in pregs.iter().take(n as usize).enumerate() {
                                    let off = addr.disp + (i as i64) * stride as i64;
                                    let tmp = sel.alloc_vreg_class(preg.class);
                                    if preg.class == crate::machine::RegClass::Vec {
                                        let width = if stride >= 16 {
                                            Width::W128
                                        } else if stride >= 8 {
                                            Width::W64
                                        } else {
                                            Width::W32
                                        };
                                        sel.emit(MInst::new(
                                            op_id(Op::FLoad),
                                            width,
                                            smallvec::smallvec![Operand::Reg(Reg::V(tmp)), Operand::Mem(crate::machine::MemOperand { disp: off, ..addr.clone() })],
                                        ));
                                    } else {
                                        sel.emit(MInst::new(
                                            op_id(Op::Load),
                                            Width::W64,
                                            smallvec::smallvec![Operand::Reg(Reg::V(tmp)), Operand::Mem(crate::machine::MemOperand { disp: off, ..addr.clone() })],
                                        ));
                                    }
                                    ops.push(Operand::FixedReg(Reg::V(tmp), *preg));
                                }
                                sel.emit(MInst::new(OpId::RET, Width::W64, ops));
                            }
                            RetLoc::Memory => {
                                let sret = sel.sret_loc.expect("sret return without the entry prelude");
                                let src = sel.mem_of(mir, v);
                                let dst = crate::machine::MemOperand {
                                    base: Some(Reg::V(sret)),
                                    index: None,
                                    scale: 0,
                                    disp: 0,
                                    sym: None,
                                };
                                copy_bytes(sel, &dst, &src, ty.size_bytes(), glcc_mir::ty::ty_align(&ty).max(1).max(8) as u64);
                                // AAPCS64: the callee returns the
                                // indirect-result pointer in x8.
                                sel.emit(MInst::new(
                                    OpId::MOVE,
                                    Width::W64,
                                    smallvec::smallvec![Operand::Reg(Reg::P(PReg::gpr(regs::X8))), Operand::Reg(Reg::V(sret))],
                                ));
                                sel.emit(MInst::new(OpId::RET, Width::W64, smallvec::smallvec![]));
                            }
                            other => panic!("glcc native backend: aggregate return {other:?}"),
                        }
                    } else {
                        let vr = sel.value_vreg(mir, v);
                        sel.emit(MInst::new(OpId::RET, Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(vr))]));
                    }
                }
                None => sel.emit(MInst::new(OpId::RET, Width::W64, smallvec::smallvec![])),
            }
            true
        }
        Terminator::Br { dest, args } => {
            let args: Vec<_> = args.iter().map(|a| sel.value_vreg(mir, *a)).collect();
            sel.emit_branch(MInst::new(OpId::JMP, Width::W64, smallvec::smallvec![]), &[dest.index() as BlockId], &[&args]);
            true
        }
        Terminator::CondBr {
            cond,
            then_block,
            else_block,
            then_args,
            else_args,
        } => {
            let then_args: Vec<_> = then_args.iter().map(|a| sel.value_vreg(mir, *a)).collect();
            let else_args: Vec<_> = else_args.iter().map(|a| sel.value_vreg(mir, *a)).collect();
            let then_id = then_block.index() as BlockId;
            let else_id = else_block.index() as BlockId;
            let cc = cond_cc(sel, mir, cond);
            sel.emit_branch(
                MInst::new(op_id(Op::BCond), Width::W64, smallvec::smallvec![Operand::Imm(cc as i64)]),
                &[then_id, else_id],
                &[&then_args, &else_args],
            );
            true
        }
        Terminator::Switch { scrutinee, cases, default } => {
            let scrut = canonicalize(sel, mir, scrutinee, false);
            let width = value_width(&mir.values[scrutinee].ty);
            let mut sorted: Vec<(u64, Block)> = cases.iter().map(|&(v, b)| (case_bits(v, width), b)).collect();
            sorted.sort_by_key(|&(bits, _)| bits);
            match dense_range(&sorted) {
                Some((min, max)) if matches!(width, Width::W32 | Width::W64) => jump_table(sel, scrut, width, min, max, &sorted, default.index() as BlockId),
                _ => switch_tree(sel, scrut, width, &sorted, default.index() as BlockId),
            }
            true
        }
        Terminator::Unreachable => {
            sel.emit(MInst::new(OpId::UNREACHABLE, Width::W64, smallvec::smallvec![]));
            true
        }
        Terminator::BrOnCast { .. } => panic!("WasmGC types/instructions are only supported by the wasm backend"),
        Terminator::Invoke { .. } | Terminator::Resume { .. } => {
            panic!("glcc native backend: exception handling is not yet supported")
        }
    }
}
