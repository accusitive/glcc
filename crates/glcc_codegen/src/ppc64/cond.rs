use glcc_mir::{Def, Function, Inst, InstKind, Value};

use crate::machine::{MInst, Operand, Reg, Width};
use crate::sel::{FuncSel, cmp_operands as neutral_cmp_operands, value_width};

use super::helpers::canonicalize;
use super::tables::{Op, op_id};

/// CR0 bit numbers: LT=0, GT=1, EQ=2, UN/SO=3.
pub const LT: u8 = 0;
pub const GT: u8 = 1;
pub const EQ: u8 = 2;
pub const UN: u8 = 3;

fn is_signed_pred(pred: glcc_mir::IcmpPred) -> bool {
    matches!(pred, glcc_mir::IcmpPred::Slt | glcc_mir::IcmpPred::Sle | glcc_mir::IcmpPred::Sgt | glcc_mir::IcmpPred::Sge)
}

fn combine(sel: &mut FuncSel, op: Op, a: u8, b: u8) -> u8 {
    sel.emit(MInst::new(
        op_id(op),
        Width::W64,
        smallvec::smallvec![Operand::Imm(LT as i64), Operand::Imm(a as i64), Operand::Imm(b as i64)],
    ));
    LT
}

/// Emit the compare and return the CR0 bit that is set when `pred`
/// holds. Conditions without a single CR bit are OR-combined into
/// CR0[LT].
pub(super) fn emit_icmp(sel: &mut FuncSel, mir: &Function, inst: Inst, pred: glcc_mir::IcmpPred) -> u8 {
    let (pred, a_val, b_val) = cmp_operands(sel, mir, inst, pred);
    let width = value_width(&mir.values[a_val].ty);
    let signed = is_signed_pred(pred);
    let (a, b) = if matches!(width, Width::W8 | Width::W16) {
        (canonicalize(sel, mir, a_val, signed), canonicalize(sel, mir, b_val, signed))
    } else {
        (sel.value_vreg(mir, a_val), sel.value_vreg(mir, b_val))
    };
    let op = if signed { Op::Cmp } else { Op::Cmpl };
    sel.emit(MInst::new(op_id(op), width, smallvec::smallvec![Operand::Reg(Reg::V(a)), Operand::Reg(Reg::V(b))]));
    use glcc_mir::IcmpPred::*;
    match pred {
        Eq => EQ,
        Ne => combine(sel, Op::Cror, LT, GT),
        Ult | Slt => LT,
        Ugt | Sgt => GT,
        Ule | Sle => combine(sel, Op::Cror, LT, EQ),
        Uge | Sge => combine(sel, Op::Cror, GT, EQ),
    }
}

/// Condition bit for a branch/select: fuse a single-use compare, else
/// test the boolean value against zero.
pub(super) fn cond_cc(sel: &mut FuncSel, mir: &Function, cond: Value) -> u8 {
    let Def::Inst(cmp_inst) = mir.values[cond].def else { return bool_test(sel, mir, cond) };
    let InstKind::Icmp { pred, .. } = mir.insts[cmp_inst].kind else {
        return bool_test(sel, mir, cond);
    };
    if mir.use_count(cond) != 1 {
        return bool_test(sel, mir, cond);
    }
    sel.mark_fused(cond);
    emit_icmp(sel, mir, cmp_inst, pred)
}

fn bool_test(sel: &mut FuncSel, mir: &Function, cond: Value) -> u8 {
    let vr = canonicalize(sel, mir, cond, false);
    sel.emit(MInst::new(op_id(Op::Tst), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(vr))]));
    combine(sel, Op::Cror, LT, GT)
}

fn cmp_operands(_sel: &mut FuncSel, mir: &Function, inst: Inst, pred: glcc_mir::IcmpPred) -> (glcc_mir::IcmpPred, Value, Value) {
    neutral_cmp_operands(mir, inst, pred)
}
