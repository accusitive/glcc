use glcc_mir::{Def, Function, Inst, InstKind, Value};

use crate::machine::{MInst, Operand, Reg, VReg, Width};
use crate::sel::{FuncSel, cmp_operands as neutral_cmp_operands, const_int, swap_pred, value_width};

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

/// The right-hand side of a compare: either a register or an immediate
/// that the `cmp r, imm32` form encodes directly.
enum Rhs {
    Reg(VReg),
    Imm(i64),
}

fn cmp_rhs(sel: &mut FuncSel, mir: &Function, v: Value) -> Rhs {
    match const_int(mir, v) {
        Some(imm) if (i32::MIN as i64..=i32::MAX as i64).contains(&imm) => Rhs::Imm(imm),
        _ => Rhs::Reg(sel.value_vreg(mir, v)),
    }
}

/// Emit the flags-setting compare for an `Icmp` and return the
/// condition code. A constant right operand uses the immediate form;
/// comparing against zero uses `test r, r` for every predicate: it
/// sets SF/ZF identically to `cmp r, 0` and clears OF/CF the same way.
pub(super) fn emit_icmp(sel: &mut FuncSel, mir: &Function, inst: Inst, pred: glcc_mir::IcmpPred) -> u8 {
    let (pred, lhs, rhs) = neutral_cmp_operands(mir, inst, pred);
    let width = icmp_width(mir, inst);
    // A fused load on the left compares straight from memory with
    // the operands (and predicate) swapped; its definition was
    // skipped, so its vreg must never be materialized here.
    let fused_load_addr = if sel.is_fused(lhs) {
        match mir.values[lhs].def {
            Def::Inst(li) => match mir.insts[li].kind {
                InstKind::Load { addr, .. } => Some(addr),
                _ => None,
            },
            _ => None,
        }
    } else {
        None
    };
    match cmp_rhs(sel, mir, rhs) {
        Rhs::Reg(b) if fused_load_addr.is_some() => {
            let mem = sel.mem_of(mir, fused_load_addr.expect("checked above"));
            sel.emit(MInst::new(op_id(Op::CmpRR), width, smallvec::smallvec![Operand::Reg(Reg::V(b)), Operand::Mem(mem)]));
            return icc(swap_pred(pred));
        }
        Rhs::Imm(0) => {
            let a = sel.value_vreg(mir, lhs);
            sel.emit(MInst::new(op_id(Op::TestRR), width, smallvec::smallvec![Operand::Reg(Reg::V(a)), Operand::Reg(Reg::V(a))]));
        }
        Rhs::Imm(imm) => {
            let a = sel.value_vreg(mir, lhs);
            sel.emit(MInst::new(op_id(Op::CmpI), width, smallvec::smallvec![Operand::Reg(Reg::V(a)), Operand::Imm(imm)]));
        }
        Rhs::Reg(b) => {
            let a = sel.value_vreg(mir, lhs);
            sel.emit(MInst::new(op_id(Op::CmpRR), width, smallvec::smallvec![Operand::Reg(Reg::V(a)), Operand::Reg(Reg::V(b))]));
        }
    }
    icc(pred)
}

/// Condition code for a branch/select: fuse a compare feeding the
/// condition (marked ahead of selection, and re-emitted here), else test
/// the boolean itself.
pub(super) fn select_cc(sel: &mut FuncSel, mir: &Function, cond: Value) -> u8 {
    if let Def::Inst(cmp_inst) = mir.values[cond].def
        && let InstKind::Icmp { pred, .. } = mir.insts[cmp_inst].kind
        && sel.is_fused(cond)
    {
        return emit_icmp(sel, mir, cmp_inst, pred);
    }
    if let Def::Inst(cmp_inst) = mir.values[cond].def
        && let InstKind::Fcmp { pred, .. } = mir.insts[cmp_inst].kind
        && sel.is_fused(cond)
    {
        return super::float::fcmp_cc(sel, mir, cmp_inst, pred);
    }
    let vr = sel.value_vreg(mir, cond);
    sel.emit(MInst::new(
        op_id(Op::TestRR),
        value_width(&mir.values[cond].ty),
        smallvec::smallvec![Operand::Reg(Reg::V(vr)), Operand::Reg(Reg::V(vr))],
    ));
    // TEST r, r sets ZF exactly when the (0/1) boolean is zero; the
    // sign flag is the boolean's top bit (always 0), so a signed
    // condition like NL would be taken unconditionally. NE is the
    // only flag pair that reads the tested value itself.
    0x5
}

/// The compare width of an `Icmp`: its operands' scalar width. A W32
/// operand in a register may hold garbage in the upper half (32-bit
/// loads zero-extend, but spilled values and arguments do not
/// necessarily), so comparing at W64 would read those bits.
pub(super) fn icmp_width(mir: &Function, inst: Inst) -> Width {
    let InstKind::Icmp { lhs, .. } = mir.insts[inst].kind else { unreachable!() };
    value_width(&mir.values[lhs].ty)
}
