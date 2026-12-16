use glcc_mir::{Block, Function, Terminator};

use crate::isa::RetLoc;
use crate::machine::{BlockId, MInst, OpId, Operand, PReg, Reg, Width};
use crate::sel::{FuncSel, case_bits, value_width};

use super::cond::{EQ, LT, cond_cc};
use super::helpers::{canonicalize, check_no_quad};
use super::mem::copy_bytes;
use super::tables::{Op, op_id};

fn cmp_case(sel: &mut FuncSel, scrut: crate::machine::VReg, width: Width, bits: u64) {
    let c = sel.alloc_vreg();
    sel.emit(MInst::new(
        sel.isa.const_move_op(bits as i64),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(c)), Operand::Imm(bits as i64)],
    ));
    sel.emit(MInst::new(
        op_id(Op::Cmpl),
        width,
        smallvec::smallvec![Operand::Reg(Reg::V(scrut)), Operand::Reg(Reg::V(c))],
    ));
}

/// Balanced unsigned search over sorted case bit patterns; each level
/// costs an equality test plus one equality branch into the two halves.
fn switch_tree(sel: &mut FuncSel, scrut: crate::machine::VReg, width: Width, cases: &[(u64, Block)], default: BlockId) {
    if cases.is_empty() {
        sel.emit_branch(MInst::new(OpId::JMP, Width::W64, smallvec::smallvec![]), &[default], &[&[]]);
        return;
    }
    if cases.len() == 1 {
        cmp_case(sel, scrut, width, cases[0].0);
        sel.emit_branch(
            MInst::new(op_id(Op::BCond), Width::W64, smallvec::smallvec![Operand::Imm(EQ as i64)]),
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
        MInst::new(op_id(Op::BCond), Width::W64, smallvec::smallvec![Operand::Imm(EQ as i64)]),
        &[target.index() as BlockId, probe],
        &[&[], &[]],
    );
    sel.set_cur(probe);
    cmp_case(sel, scrut, width, bits);
    let lower = sel.new_block();
    let upper = sel.new_block();
    sel.emit_branch(
        MInst::new(op_id(Op::BCond), Width::W64, smallvec::smallvec![Operand::Imm(LT as i64)]),
        &[lower, upper],
        &[&[], &[]],
    );
    sel.set_cur(lower);
    switch_tree(sel, scrut, width, &cases[..mid], default);
    sel.set_cur(upper);
    switch_tree(sel, scrut, width, &cases[mid + 1..], default);
}

pub(super) fn term_hook(sel: &mut FuncSel, mir: &Function, block: Block) -> bool {
    let term = mir.blocks[block].term.clone().expect("verified terminator");
    match term {
        Terminator::Return { val } => {
            match val {
                Some(v) => {
                    let ty = mir.values[v].ty.clone();
                    check_no_quad(&ty);
                    if ty.is_aggregate() {
                        match sel.isa.abi().ret_loc(&ty) {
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
                                sel.emit(MInst::new(
                                    OpId::MOVE,
                                    Width::W64,
                                    smallvec::smallvec![Operand::Reg(Reg::P(PReg::gpr(3))), Operand::Reg(Reg::V(sret))],
                                ));
                                sel.emit(MInst::new(OpId::RET, Width::W64, smallvec::smallvec![]));
                            }
                            // Xenon small aggregates return in one GP
                            // register, right-justified (see abi.rs).
                            RetLoc::Reg(preg) => {
                                let src = sel.mem_of(mir, v);
                                let tmp = super::call::load_chunk(sel, &src, ty.size_bytes(), 0);
                                sel.emit(MInst::new(
                                    OpId::MOVE,
                                    Width::W64,
                                    smallvec::smallvec![Operand::Reg(Reg::P(preg)), Operand::Reg(Reg::V(tmp))],
                                ));
                                sel.emit(MInst::new(OpId::RET, Width::W64, smallvec::smallvec![]));
                            }
                            other => panic!("glcc native backend: aggregate return {other:?} on ppc64"),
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
            let cc = cond_cc(sel, mir, cond);
            sel.emit_branch(
                MInst::new(op_id(Op::BCond), Width::W64, smallvec::smallvec![Operand::Imm(cc as i64)]),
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
            switch_tree(sel, scrut, width, &sorted, default.index() as BlockId);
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
