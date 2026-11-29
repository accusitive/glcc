use glcc_mir::{Def, Function, Inst, InstKind, Value};

use crate::machine::{MInst, Operand, Reg, VReg, Width};
use crate::sel::{FuncSel, cmp_operands as neutral_cmp_operands, value_width};

use super::tables::{Op, op_id};

/// Condition-code field value (0F 8x / 0F 9x / 0F 4x families).
pub(super) fn icc(pred: glcc_mir::IcmpPred) -> u8 {
    use glcc_mir::IcmpPred::*;
    match pred {
        Eq => 0x4,
        Ne => 0x5,
        Ult => 0x2,
        Ule => 0x6,
        Ugt => 0x7,
        Uge => 0x3,
        Slt => 0xC,
        Sle => 0xE,
        Sgt => 0xF,
        Sge => 0xD,
    }
}

/// Lower a compare feeding a terminator (or standalone): returns
/// `Some((pred, a, b))` and marks the compare fused when the condition
/// is a single-use compare; `None` means test-a-boolean.
pub(super) fn cond_icc(sel: &mut FuncSel, mir: &Function, cond: Value) -> Option<(glcc_mir::IcmpPred, VReg, VReg, Width)> {
    let Def::Inst(cmp_inst) = mir.values[cond].def else { return None };
    let InstKind::Icmp { pred, .. } = mir.insts[cmp_inst].kind else { return None };
    if mir.use_count(cond) != 1 {
        return None;
    }
    sel.mark_fused(cond);
    let (pred, a, b) = cmp_operands(sel, mir, cmp_inst, pred);
    Some((pred, a, b, icmp_width(mir, cmp_inst)))
}

/// The compare width of an `Icmp`: its operands' scalar width. A W32
/// operand in a register may hold garbage in the upper half (32-bit
/// loads zero-extend, but spilled values and arguments do not
/// necessarily), so comparing at W64 would read those bits.
pub(super) fn icmp_width(mir: &Function, inst: Inst) -> Width {
    let InstKind::Icmp { lhs, .. } = mir.insts[inst].kind else { unreachable!() };
    value_width(&mir.values[lhs].ty)
}

/// Condition code for a select-style branch: fuse a compare feeding
/// the condition, else test the boolean itself.
pub(super) fn select_cc(sel: &mut FuncSel, mir: &Function, cond: Value) -> u8 {
    match cond_icc(sel, mir, cond) {
        Some((pred, a, b, width)) => {
            sel.emit(MInst::new(op_id(Op::CmpRR), width, smallvec::smallvec![Operand::Reg(Reg::V(a)), Operand::Reg(Reg::V(b))]));
            icc(pred)
        }
        None => {
            let vr = sel.value_vreg(mir, cond);
            sel.emit(MInst::new(
                op_id(Op::TestRR),
                value_width(&mir.values[cond].ty),
                smallvec::smallvec![Operand::Reg(Reg::V(vr)), Operand::Reg(Reg::V(vr))],
            ));
            0xF
        }
    }
}

/// Compare operands for `cmp a, b` (flags describe a - b). A constant
/// on the left swaps sides and mirrors the predicate.
pub(super) fn cmp_operands(sel: &mut FuncSel, mir: &Function, inst: Inst, pred: glcc_mir::IcmpPred) -> (glcc_mir::IcmpPred, VReg, VReg) {
    let (pred, lhs, rhs) = neutral_cmp_operands(mir, inst, pred);
    let a = sel.value_vreg(mir, lhs);
    let b = sel.value_vreg(mir, rhs);
    (pred, a, b)
}
