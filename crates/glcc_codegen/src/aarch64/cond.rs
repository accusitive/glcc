use glcc_mir::{Def, Function, Inst, InstKind, Value};

use crate::machine::{MInst, Operand, Reg, Width};
use crate::sel::{FuncSel, cmp_operands as neutral_cmp_operands, const_int, value_width};

use super::enc;
use super::helpers::canonicalize;
use super::tables::{Op, op_id};

/// Condition code for an `IcmpPred` (flags describe `a - b`).
pub(super) fn icc(pred: glcc_mir::IcmpPred) -> u8 {
    use glcc_mir::IcmpPred::*;
    match pred {
        Eq => enc::cc::EQ,
        Ne => enc::cc::NE,
        Ult => enc::cc::CC,
        Ule => enc::cc::LS,
        Ugt => enc::cc::HI,
        Uge => enc::cc::CS,
        Slt => enc::cc::LT,
        Sle => enc::cc::LE,
        Sgt => enc::cc::GT,
        Sge => enc::cc::GE,
    }
}

fn is_signed_pred(pred: glcc_mir::IcmpPred) -> bool {
    matches!(pred, glcc_mir::IcmpPred::Slt | glcc_mir::IcmpPred::Sle | glcc_mir::IcmpPred::Sgt | glcc_mir::IcmpPred::Sge)
}

/// Compare-and-flag for an `Icmp`: canonicalizes narrow operands (by
/// predicate signedness — AArch64 compares read whole W registers),
/// emits the compare, and returns the condition code.
pub(super) fn emit_icmp(sel: &mut FuncSel, mir: &Function, inst: Inst, pred: glcc_mir::IcmpPred) -> u8 {
    let (pred, a_val, b_val) = cmp_operands(sel, mir, inst, pred);
    let width = value_width(&mir.values[a_val].ty);
    let signed = is_signed_pred(pred);
    let a2 = canonicalize(sel, mir, a_val, signed);
    // `cmp` immediates are unsigned 12-bit fields. Narrow operands stay
    // register compares: their canonicalized W32 value may not equal the
    // constant's raw low bits.
    if matches!(width, Width::W32 | Width::W64)
        && let Some(imm) = const_int(mir, b_val)
        && (0..=4095).contains(&imm)
    {
        sel.emit(MInst::new(
            op_id(Op::CmpI),
            width,
            smallvec::smallvec![Operand::Reg(Reg::V(a2)), Operand::Imm(imm)],
        ));
        return icc(pred);
    }
    let b2 = canonicalize(sel, mir, b_val, signed);
    sel.emit(MInst::new(
        op_id(Op::CmpRR),
        width,
        smallvec::smallvec![Operand::Reg(Reg::V(a2)), Operand::Reg(Reg::V(b2))],
    ));
    icc(pred)
}

/// Condition code for a branch/select condition: fuse a single-use
/// compare feeding the condition, else test the boolean itself
/// (zero-extended: bools are 0/1 bytes with possible garbage upper
/// halves from logic ops).
pub(super) fn cond_cc(sel: &mut FuncSel, mir: &Function, cond: Value) -> u8 {
    let Def::Inst(cmp_inst) = mir.values[cond].def else { return bool_test(sel, mir, cond) };
    let InstKind::Icmp { pred, .. } = mir.insts[cmp_inst].kind else { return bool_test(sel, mir, cond) };
    if mir.use_count(cond) != 1 {
        return bool_test(sel, mir, cond);
    }
    sel.mark_fused(cond);
    emit_icmp(sel, mir, cmp_inst, pred)
}

fn bool_test(sel: &mut FuncSel, mir: &Function, cond: Value) -> u8 {
    let vr = canonicalize(sel, mir, cond, false);
    sel.emit(MInst::new(
        op_id(Op::TstRR),
        Width::W32,
        smallvec::smallvec![Operand::Reg(Reg::V(vr)), Operand::Reg(Reg::V(vr))],
    ));
    enc::cc::NE
}

/// Compare operands for `cmp a, b` (flags describe a - b). A constant
/// on the left swaps sides and mirrors the predicate.
fn cmp_operands(_sel: &mut FuncSel, mir: &Function, inst: Inst, pred: glcc_mir::IcmpPred) -> (glcc_mir::IcmpPred, Value, Value) {
    neutral_cmp_operands(mir, inst, pred)
}
