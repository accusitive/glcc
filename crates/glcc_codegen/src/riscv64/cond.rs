//! RISC-V compares: there is no flags register, so integer compares
//! materialize a 0/1 value with `slt`/`sltu` (after canonicalizing
//! narrow operands to clean 64-bit values) and branches compare
//! register pairs directly with `beq/bne/blt/bge/bltu/bgeu`.

use glcc_mir::{Def, Function, Inst, InstKind, Value};

use crate::machine::{MInst, Operand, Reg, Width};
use crate::sel::{FuncSel, const_int, scalar_bits_of};

use super::helpers::canonicalize;
use super::tables::{Op, op_id};

/// Branch-predicate immediates for `Op::BrCond` (own encoding; the
/// encoder maps them to branch funct3 fields).
pub(super) const PRED_EQ: i64 = 0;
pub(super) const PRED_NE: i64 = 1;
pub(super) const PRED_ULT: i64 = 2;
pub(super) const PRED_ULE: i64 = 3;
pub(super) const PRED_UGT: i64 = 4;
pub(super) const PRED_UGE: i64 = 5;
pub(super) const PRED_SLT: i64 = 6;
pub(super) const PRED_SLE: i64 = 7;
pub(super) const PRED_SGT: i64 = 8;
pub(super) const PRED_SGE: i64 = 9;

pub(super) fn pred_imm(pred: glcc_mir::IcmpPred) -> i64 {
    use glcc_mir::IcmpPred::*;
    match pred {
        Eq => PRED_EQ,
        Ne => PRED_NE,
        Ult => PRED_ULT,
        Ule => PRED_ULE,
        Ugt => PRED_UGT,
        Uge => PRED_UGE,
        Slt => PRED_SLT,
        Sle => PRED_SLE,
        Sgt => PRED_SGT,
        Sge => PRED_SGE,
    }
}

pub(super) fn is_signed_pred(pred: glcc_mir::IcmpPred) -> bool {
    matches!(pred, glcc_mir::IcmpPred::Slt | glcc_mir::IcmpPred::Sle | glcc_mir::IcmpPred::Sgt | glcc_mir::IcmpPred::Sge)
}

/// Canonicalized compare operands `(a, b)` for predicate `pred`. A
/// constant 0 on the right degenerates to a test against zero, which
/// the register forms handle uniformly.
pub(super) fn cmp_pair(sel: &mut FuncSel, mir: &Function, a: Value, b: Value, pred: glcc_mir::IcmpPred) -> (crate::machine::VReg, crate::machine::VReg) {
    let signed = is_signed_pred(pred);
    let a2 = canonicalize(sel, mir, a, signed);
    let b2 = canonicalize(sel, mir, b, signed);
    (a2, b2)
}

/// Materialize `a pred b` as a clean 0/1 boolean in a fresh vreg.
pub(super) fn emit_icmp_bool(sel: &mut FuncSel, mir: &Function, inst: Inst, pred: glcc_mir::IcmpPred) -> crate::machine::VReg {
    let (a_val, b_val) = match mir.insts[inst].kind {
        InstKind::Icmp { lhs, rhs, .. } => (lhs, rhs),
        _ => unreachable!(),
    };
    emit_icmp_pair(sel, mir, pred, a_val, b_val)
}

pub(super) fn emit_icmp_pair(sel: &mut FuncSel, mir: &Function, pred: glcc_mir::IcmpPred, a_val: Value, b_val: Value) -> crate::machine::VReg {
    use glcc_mir::IcmpPred::*;
    let signed = is_signed_pred(pred);
    let a = canonicalize(sel, mir, a_val, signed);
    let b = canonicalize(sel, mir, b_val, signed);
    let dst = sel.alloc_vreg();
    match pred {
        Eq | Ne => {
            // (a ^ b) == 0
            let x = sel.alloc_vreg();
            sel.emit(MInst::new(
                op_id(Op::EorRR),
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(x)), Operand::Reg(Reg::V(a)), Operand::Reg(Reg::V(b))],
            ));
            let eq = sel.alloc_vreg();
            sel.emit(MInst::new(
                op_id(Op::SltiuI),
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(eq)), Operand::Reg(Reg::V(x)), Operand::Imm(1)],
            ));
            if pred == Eq {
                sel.emit(MInst::new(
                    op_id(Op::MovRR),
                    Width::W64,
                    smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(eq))],
                ));
            } else {
                sel.emit(MInst::new(
                    op_id(Op::EorI),
                    Width::W64,
                    smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(eq)), Operand::Imm(1)],
                ));
            }
        }
        Slt | Ult => {
            let op = if signed { Op::SltRR } else { Op::SltuRR };
            sel.emit(MInst::new(
                op_id(op),
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(a)), Operand::Reg(Reg::V(b))],
            ));
        }
        Sgt | Ugt => {
            let op = if signed { Op::SltRR } else { Op::SltuRR };
            sel.emit(MInst::new(
                op_id(op),
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(b)), Operand::Reg(Reg::V(a))],
            ));
        }
        Sle | Ule => {
            // !(b < a)
            let op = if signed { Op::SltRR } else { Op::SltuRR };
            let t = sel.alloc_vreg();
            sel.emit(MInst::new(
                op_id(op),
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(t)), Operand::Reg(Reg::V(b)), Operand::Reg(Reg::V(a))],
            ));
            sel.emit(MInst::new(
                op_id(Op::EorI),
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(t)), Operand::Imm(1)],
            ));
        }
        Sge | Uge => {
            let op = if signed { Op::SltRR } else { Op::SltuRR };
            let t = sel.alloc_vreg();
            sel.emit(MInst::new(
                op_id(op),
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(t)), Operand::Reg(Reg::V(a)), Operand::Reg(Reg::V(b))],
            ));
            sel.emit(MInst::new(
                op_id(Op::EorI),
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(t)), Operand::Imm(1)],
            ));
        }
    }
    dst
}

/// `(a, b, pred-imm)` for a conditional branch on `cond`: a fused
/// integer compare branches directly; anything else (plain bool,
/// fused float compare) tests a materialized boolean against zero.
pub(super) fn cond_branch(sel: &mut FuncSel, mir: &Function, cond: Value) -> (crate::machine::VReg, crate::machine::VReg, i64) {
    if sel.is_fused(cond)
        && let Def::Inst(cmp_inst) = mir.values[cond].def
    {
        match mir.insts[cmp_inst].kind {
            InstKind::Icmp { pred, lhs, rhs } => {
                let (a, b) = cmp_pair(sel, mir, lhs, rhs, pred);
                return (a, b, pred_imm(pred));
            }
            InstKind::Fcmp { .. } => {
                let b = super::float::fcmp_bool(sel, mir, cmp_inst);
                let z = sel.alloc_vreg();
                sel.emit(MInst::new(
                    op_id(Op::Const64),
                    Width::W64,
                    smallvec::smallvec![Operand::Reg(Reg::V(z)), Operand::Imm(0)],
                ));
                return (b, z, PRED_NE);
            }
            _ => {}
        }
    }
    let a = canonicalize(sel, mir, cond, false);
    let z = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::Const64),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(z)), Operand::Imm(0)],
    ));
    (a, z, PRED_NE)
}

/// Zero-extended 0/1 test helpers used by select lowering: returns a
/// vreg holding the boolean value of `cond`.
pub(super) fn bool_value(sel: &mut FuncSel, mir: &Function, cond: Value) -> crate::machine::VReg {
    if sel.is_fused(cond)
        && let Def::Inst(cmp_inst) = mir.values[cond].def
    {
        match mir.insts[cmp_inst].kind {
            InstKind::Icmp { pred, .. } => return emit_icmp_bool(sel, mir, cmp_inst, pred),
            InstKind::Fcmp { .. } => return super::float::fcmp_bool(sel, mir, cmp_inst),
            _ => {}
        }
    }
    canonicalize(sel, mir, cond, false)
}

/// Constant-zero comparison shortcut info: `narrow_bits` of a value
/// compared against a constant (kept for parity with aarch64; the
/// register forms handle all cases, so this only reports width).
pub(super) fn const_bits(mir: &Function, v: Value) -> Option<i64> {
    const_int(mir, v)
}

pub(super) fn value_bits(mir: &Function, v: Value) -> u32 {
    scalar_bits_of(mir, v)
}
