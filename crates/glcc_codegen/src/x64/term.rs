use glcc_mir::{Block, Function, Terminator};

use crate::isa::RetLoc;
use crate::machine::{BlockId, MInst, OpId, Operand, Reg, Width};
use crate::sel::{FuncSel, case_bits, value_width};

use super::cond::{cond_icc, icc};
use super::mem::copy_bytes;
use super::tables::{Op, op_id};

pub(super) fn term_hook(sel: &mut FuncSel, mir: &Function, block: Block) -> bool {
    let term = mir.blocks[block].term.clone().expect("verified terminator");
    match term {
        Terminator::Return { val } => {
            match val {
                Some(v) => {
                    let ty = mir.values[v].ty.clone();
                    if ty.is_aggregate() {
                        // Pieces of a small aggregate return in the
                        // piece registers (rax/rdx or xmm0/xmm1).
                        match sel.isa.abi().ret_loc(&ty) {
                            RetLoc::Regs(pregs, n) => {
                                let addr = sel.mem_of(mir, v);
                                let mut ops = smallvec::SmallVec::new();
                                for (i, preg) in pregs.iter().take(n as usize).enumerate() {
                                    let bytes = (ty.size_bytes() - (i as u64) * 8).min(8);
                                    let tmp = sel.alloc_vreg_class(if preg.class == crate::machine::RegClass::Vec { crate::machine::RegClass::Vec } else { crate::machine::RegClass::Gpr });
                                    match preg.class {
                                        crate::machine::RegClass::Vec => {
                                            let op = if bytes >= 8 { Op::MovsdL } else { Op::MovssL };
                                            sel.emit(MInst::new(op_id(op), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(tmp)), Operand::Mem(crate::machine::MemOperand { disp: addr.disp + (i as i64) * 8, ..addr.clone() })]));
                                        }
                                        _ => {
                                            // Whole eightbyte, matching
                                            // the entry-side store: the
                                            // caller reads only the
                                            // struct's own bytes.
                                            sel.emit(MInst::new(op_id(Op::Load), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(tmp)), Operand::Mem(crate::machine::MemOperand { disp: addr.disp + (i as i64) * 8, ..addr.clone() })]));
                                        }
                                    }
                                    ops.push(Operand::FixedReg(Reg::V(tmp), *preg));
                                }
                                sel.emit(MInst::new(OpId::RET, Width::W64, ops));
                            }
                            RetLoc::Memory => {
                                let sret = sel.sret_loc.expect("sret return without the entry prelude");
                                let src = sel.mem_of(mir, v);
                                let dst = crate::machine::MemOperand { base: Some(Reg::V(sret)), index: None, scale: 0, disp: 0, sym: None };
                                copy_bytes(sel, &dst, &src, ty.size_bytes(), glcc_mir::ty::ty_align(&ty).max(1).max(8) as u64);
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
        Terminator::CondBr { cond, then_block, else_block, then_args, else_args } => {
            let then_args: Vec<_> = then_args.iter().map(|a| sel.value_vreg(mir, *a)).collect();
            let else_args: Vec<_> = else_args.iter().map(|a| sel.value_vreg(mir, *a)).collect();
            let then_id = then_block.index() as BlockId;
            let else_id = else_block.index() as BlockId;
            let fused = cond_icc(sel, mir, cond);
            let cc = match fused {
                Some((pred, a, b, width)) => {
                    sel.emit(MInst::new(op_id(Op::CmpRR), width, smallvec::smallvec![Operand::Reg(Reg::V(a)), Operand::Reg(Reg::V(b))]));
                    icc(pred) as i64
                }
                None => {
                    let vr = sel.value_vreg(mir, cond);
                    sel.emit(MInst::new(
                        op_id(Op::TestRR),
                        value_width(&mir.values[cond].ty),
                        smallvec::smallvec![Operand::Reg(Reg::V(vr)), Operand::Reg(Reg::V(vr))],
                    ));
                    0xF // ne: bool is 0/1
                }
            };
            sel.emit_branch(
                MInst::new(op_id(Op::Jcc), Width::W64, smallvec::smallvec![Operand::Imm(cc)]),
                &[then_id, else_id],
                &[&then_args, &else_args],
            );
            true
        }
        Terminator::Switch { scrutinee, cases, default } => {
            let scrut = sel.value_vreg(mir, scrutinee);
            let width = value_width(&mir.values[scrutinee].ty);
            let mut sorted: Vec<(u64, Block)> = cases.iter().map(|&(v, b)| (case_bits(v, width), b)).collect();
            sorted.sort_by_key(|&(bits, _)| bits);
            switch_tree(sel, scrut, width, &sorted, default.index() as BlockId);
            true
        }
        Terminator::Unreachable => {
            sel.emit(MInst::new(OpId::UNREACHABLE, Width::W64, smallvec::smallvec![]));
            true
        }
        Terminator::Invoke { .. } | Terminator::Resume { .. } => {
            panic!("glcc native backend: exception handling is not yet supported")
        }
    }
}

fn cmp_case(sel: &mut FuncSel, scrut: crate::machine::VReg, width: Width, bits: u64) {
    if (i32::MIN as i64..=i32::MAX as i64).contains(&(bits as i64)) {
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
            MInst::new(op_id(Op::Jcc), Width::W64, smallvec::smallvec![Operand::Imm(eq)]),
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
        MInst::new(op_id(Op::Jcc), Width::W64, smallvec::smallvec![Operand::Imm(eq)]),
        &[target.index() as BlockId, probe],
        &[&[], &[]],
    );
    sel.set_cur(probe);
    cmp_case(sel, scrut, width, bits);
    let lower = sel.new_block();
    let upper = sel.new_block();
    sel.emit_branch(
        MInst::new(op_id(Op::Jcc), Width::W64, smallvec::smallvec![Operand::Imm(icc(glcc_mir::IcmpPred::Ult) as i64)]),
        &[lower, upper],
        &[&[], &[]],
    );
    sel.set_cur(lower);
    switch_tree(sel, scrut, width, &cases[..mid], default);
    sel.set_cur(upper);
    switch_tree(sel, scrut, width, &cases[mid + 1..], default);
}
