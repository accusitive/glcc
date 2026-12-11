use glcc_mir::{Def, Function, Inst, InstKind, Value};

use crate::machine::{MInst, Operand, Reg, Width};
use crate::sel::{FuncSel, cmp_operands as neutral_cmp_operands, const_int, scalar_bits_of, value_width};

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
    // `(x & mask) == 0` / `!= 0` is one `tst` when the mask is a
    // logical immediate: the AND's flags are exactly what tst sets.
    if matches!(pred, glcc_mir::IcmpPred::Eq | glcc_mir::IcmpPred::Ne)
        && const_int(mir, b_val) == Some(0)
        && sel.use_count(a_val) == 1
        && let Def::Inst(and_inst) = mir.values[a_val].def
        && let InstKind::And(x_val, k_val) = mir.insts[and_inst].kind
        && let Some(mask) = const_int(mir, k_val)
    {
        let x_width = value_width(&mir.values[x_val].ty);
        let w = if matches!(x_width, Width::W8 | Width::W16) { Width::W32 } else { x_width };
        if super::enc::logical_imm(mask as u64, w).is_some() {
            let x = canonicalize(sel, mir, x_val, false);
            sel.emit(MInst::new(op_id(Op::TstI), w, smallvec::smallvec![Operand::Reg(Reg::V(x)), Operand::Imm(mask)]));
            return icc(pred);
        }
    }
    // `cmp` immediates are unsigned 12-bit fields; negative constants
    // compare through `cmn` (identical flags). Narrow operands were
    // canonicalized to clean W32 values above (signed preds), so the
    // widened constant compares directly; unsigned narrow compares
    // against a negative constant stay register compares.
    let a2 = canonicalize(sel, mir, a_val, signed);
    if let Some(imm) = const_int(mir, b_val) {
        let narrow = matches!(width, Width::W8 | Width::W16);
        let imm_form = if (0..=4095).contains(&imm) {
            Some((Op::CmpI, imm))
        } else if narrow && !signed && imm < 0 {
            // The constant is stored signed (`i8(-56)` for 200): the
            // zero-extended operand compares against its masked value.
            let masked = imm & ((1i64 << scalar_bits_of(mir, a_val)) - 1);
            (masked <= 4095).then_some((Op::CmpI, masked))
        } else if (-4095..=-1).contains(&imm) && !(narrow && !signed) {
            Some((Op::CmnI, -imm))
        } else {
            None
        };
        if let Some((op, mag)) = imm_form {
            let w = if narrow { Width::W32 } else { width };
            sel.emit(MInst::new(op_id(op), w, smallvec::smallvec![Operand::Reg(Reg::V(a2)), Operand::Imm(mag)]));
            return icc(pred);
        }
    }
    let b2 = canonicalize(sel, mir, b_val, signed);
    sel.emit(MInst::new(op_id(Op::CmpRR), width, smallvec::smallvec![Operand::Reg(Reg::V(a2)), Operand::Reg(Reg::V(b2))]));
    icc(pred)
}

/// Condition code for a branch/select condition: fuse a single-use
/// compare feeding the condition, else test the boolean itself
/// (zero-extended: bools are 0/1 bytes with possible garbage upper
/// halves from logic ops).
pub(super) fn cond_cc(sel: &mut FuncSel, mir: &Function, cond: Value) -> u8 {
    let Def::Inst(cmp_inst) = mir.values[cond].def else { return bool_test(sel, mir, cond) };
    if !sel.is_fused(cond) {
        return bool_test(sel, mir, cond);
    }
    match mir.insts[cmp_inst].kind {
        InstKind::Icmp { pred, .. } => emit_icmp(sel, mir, cmp_inst, pred),
        InstKind::Fcmp { pred, lhs, rhs } => {
            let cc = super::float::single_cond_fcmp(pred).expect("fused fcmp predicate has a single condition code");
            let width = super::helpers::float_width(mir, lhs);
            let a = sel.value_vreg(mir, lhs);
            let b = sel.value_vreg(mir, rhs);
            sel.emit(MInst::new(op_id(Op::FCmp), width, smallvec::smallvec![Operand::Reg(Reg::V(a)), Operand::Reg(Reg::V(b))]));
            cc
        }
        _ => bool_test(sel, mir, cond),
    }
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
