use glcc_mir::{FloatKind, Function, Ty, Value};

use crate::machine::{MInst, Operand, Reg, Width};
use crate::sel::{FuncSel, is_f64, scalar_bits_of};

use super::regs;
use super::tables::{Op, op_id};

/// Reserve (`delta < 0`) or release the temporary outgoing area around
/// a libcall emitted outside `call.rs`.
pub(super) fn adjust_sp(sel: &mut FuncSel, delta: i64) {
    if delta == 0 {
        return;
    }
    let sp = crate::machine::PReg::gpr(regs::SP);
    let op = if delta < 0 { Op::SubI } else { Op::AddI };
    sel.emit(MInst::new(
        op_id(op),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::P(sp)), Operand::Reg(Reg::P(sp)), Operand::Imm(delta.abs())],
    ));
}

pub(super) fn float_width(mir: &Function, v: Value) -> Width {
    if is_f64(mir, v) { Width::W64 } else { Width::W32 }
}

/// IBM double-double `long double` is modelled as F128 in the frontend
/// for size/layout only; arithmetic is rejected here.
pub(super) fn check_no_quad(ty: &Ty) {
    if matches!(ty, Ty::Float(FloatKind::F128 | FloatKind::F80)) {
        panic!("glcc native backend: {ty:?} arithmetic is not yet supported on ppc64");
    }
}

/// Canonicalize a narrow value into a clean 64-bit register: signed
/// extends keep the sign, unsigned extends clear the upper bits. Full
/// doublewords pass through.
pub(super) fn canonicalize(sel: &mut FuncSel, mir: &Function, v: Value, signed: bool) -> crate::machine::VReg {
    let bits = scalar_bits_of(mir, v);
    let src = sel.value_vreg(mir, v);
    if bits >= 64 {
        return src;
    }
    let dst = sel.alloc_vreg();
    let (op, extra) = match (signed, bits <= 8, bits <= 16, bits <= 32) {
        (true, true, _, _) => (Op::Sxtb, None),
        (true, false, true, _) => (Op::Sxth, None),
        (true, false, false, true) => (Op::Sxtw, None),
        (true, false, false, false) => return src,
        (false, true, _, _) => (Op::Zrldi, Some(56)),
        (false, false, true, _) => (Op::Zrldi, Some(48)),
        (false, false, false, true) => (Op::Zrldi, Some(32)),
        (false, false, false, false) => return src,
    };
    let mut ops = smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src))];
    if let Some(n) = extra {
        ops.push(Operand::Imm(n));
    }
    sel.emit(MInst::new(op_id(op), Width::W64, ops));
    dst
}
