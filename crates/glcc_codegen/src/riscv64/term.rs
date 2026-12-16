use glcc_mir::{Block, Function, Terminator};

use crate::isa::RetLoc;
use crate::machine::{BlockId, JumpTable, MInst, OpId, Operand, Reg, VReg, Width};
use crate::sel::{FuncSel, case_bits, value_width};

use super::cond::{cond_branch, pred_imm};
use super::helpers::canonicalize;
use super::mem::copy_bytes;
use super::tables::{Op, op_id};

fn const_reg(sel: &mut FuncSel, value: i64) -> VReg {
    let c = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::Const64),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(c)), Operand::Imm(value)],
    ));
    c
}

/// `br< pred > scrut, bits` to [then, else] (register compare).
fn cmp_branch(sel: &mut FuncSel, scrut: VReg, bits: i64, pred: glcc_mir::IcmpPred, then: BlockId, alt: BlockId) {
    let c = const_reg(sel, bits);
    sel.emit_branch(
        MInst::new(
            op_id(Op::BrCond),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(scrut)), Operand::Reg(Reg::V(c)), Operand::Imm(pred_imm(pred))],
        ),
        &[then, alt],
        &[&[], &[]],
    );
}

/// A jump table pays off when the case values are dense: at most two
/// spare entries per case.
fn dense_range(sorted: &[(u64, Block)]) -> Option<(u64, u64)> {
    if sorted.len() < 4 {
        return None;
    }
    let (min, max) = (sorted[0].0, sorted[sorted.len() - 1].0);
    let span = max.checked_sub(min)? + 1;
    (span <= 4096 && span <= 2 * sorted.len() as u64 + 16).then_some((min, max))
}

fn jump_table(sel: &mut FuncSel, scrut: VReg, min: u64, max: u64, cases: &[(u64, Block)], default: BlockId) {
    let mut entries = vec![default; (max - min + 1) as usize];
    for &(bits, block) in cases {
        entries[(bits - min) as usize] = block.index() as BlockId;
    }
    let index = if min == 0 {
        scrut
    } else {
        let tmp = sel.alloc_vreg();
        if min <= 2047 {
            sel.emit(MInst::new(
                op_id(Op::AddI),
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(tmp)), Operand::Reg(Reg::V(scrut)), Operand::Imm(-(min as i64))],
            ));
        } else {
            let c = const_reg(sel, min as i64);
            sel.emit(MInst::new(
                op_id(Op::SubRR),
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(tmp)), Operand::Reg(Reg::V(scrut)), Operand::Reg(Reg::V(c))],
            ));
        }
        tmp
    };
    let body = sel.new_block();
    cmp_branch(sel, index, (max - min) as i64, glcc_mir::IcmpPred::Ugt, default, body);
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

/// Balanced search over cases sorted by unsigned bit pattern.
fn switch_tree(sel: &mut FuncSel, scrut: VReg, cases: &[(u64, Block)], default: BlockId) {
    if cases.is_empty() {
        sel.emit_branch(MInst::new(OpId::JMP, Width::W64, smallvec::smallvec![]), &[default], &[&[]]);
        return;
    }
    if cases.len() == 1 {
        cmp_branch(sel, scrut, cases[0].0 as i64, glcc_mir::IcmpPred::Eq, cases[0].1.index() as BlockId, default);
        return;
    }
    let mid = cases.len() / 2;
    let (bits, target) = cases[mid];
    let probe = sel.new_block();
    cmp_branch(sel, scrut, bits as i64, glcc_mir::IcmpPred::Eq, target.index() as BlockId, probe);
    sel.set_cur(probe);
    let lower = sel.new_block();
    let upper = sel.new_block();
    cmp_branch(sel, scrut, bits as i64, glcc_mir::IcmpPred::Ult, lower, upper);
    sel.set_cur(lower);
    switch_tree(sel, scrut, &cases[..mid], default);
    sel.set_cur(upper);
    switch_tree(sel, scrut, &cases[mid + 1..], default);
}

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
                                let addr = sel.mem_of(mir, v);
                                let mut ops = smallvec::SmallVec::new();
                                for (i, preg) in pregs.iter().take(n as usize).enumerate() {
                                    let off = addr.disp + (i as i64) * 8;
                                    let tmp = sel.alloc_vreg_class(preg.class);
                                    if preg.class == crate::machine::RegClass::Vec {
                                        sel.emit(MInst::new(
                                            op_id(Op::FLoad),
                                            Width::W64,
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
                                // psABI: the hidden pointer also returns in a0.
                                sel.emit(MInst::new(
                                    OpId::MOVE,
                                    Width::W64,
                                    smallvec::smallvec![
                                        Operand::Reg(Reg::P(sel.isa.abi().ret_reg())),
                                        Operand::Reg(Reg::V(sret))
                                    ],
                                ));
                                sel.emit(MInst::new(OpId::RET, Width::W64, smallvec::smallvec![]));
                            }
                            other => panic!("glcc native backend: aggregate return {other:?}"),
                        }
                    } else if matches!(ty, glcc_mir::Ty::WideInt { .. }) {
                        // Two GP chunks in a0/a1.
                        let addr = sel.mem_of(mir, v);
                        let mut ops = smallvec::SmallVec::new();
                        for i in 0..2 {
                            let tmp = sel.alloc_vreg();
                            sel.emit(MInst::new(
                                op_id(Op::Load),
                                Width::W64,
                                smallvec::smallvec![
                                    Operand::Reg(Reg::V(tmp)),
                                    Operand::Mem(crate::machine::MemOperand {
                                        disp: addr.disp + i * 8,
                                        ..addr.clone()
                                    })
                                ],
                            ));
                            ops.push(Operand::FixedReg(Reg::V(tmp), crate::machine::PReg::gpr(10 + i as u8)));
                        }
                        sel.emit(MInst::new(OpId::RET, Width::W64, ops));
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
            let (a, b, pred) = cond_branch(sel, mir, cond);
            sel.emit_branch(
                MInst::new(
                    op_id(Op::BrCond),
                    Width::W64,
                    smallvec::smallvec![Operand::Reg(Reg::V(a)), Operand::Reg(Reg::V(b)), Operand::Imm(pred)],
                ),
                &[then_block.index() as BlockId, else_block.index() as BlockId],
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
                Some((min, max)) => jump_table(sel, scrut, min, max, &sorted, default.index() as BlockId),
                _ => switch_tree(sel, scrut, &sorted, default.index() as BlockId),
            }
            true
        }
        Terminator::Unreachable => {
            sel.emit(MInst::new(OpId::UNREACHABLE, Width::W64, smallvec::smallvec![]));
            true
        }
        Terminator::BrOnCast { .. } => panic!("WasmGC types/instructions are only supported by the wasm backend"),
        Terminator::Invoke { .. } | Terminator::Resume { .. } => panic!("glcc native backend: exception handling is not yet supported on riscv64"),
    }
}
