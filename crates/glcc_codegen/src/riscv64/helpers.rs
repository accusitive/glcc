use glcc_mir::{FloatKind, Function, Ty, Value};

use crate::machine::{MInst, Operand, Reg, Width};
use crate::sel::{FuncSel, is_f64, scalar_bits_of};

use super::tables::{Op, op_id};

/// Integer chunks are 8 bytes (no HFA convention on RISC-V).
pub(super) fn piece_stride(_ty: &Ty) -> u64 {
    8
}

pub(super) fn float_width(mir: &Function, v: Value) -> Width {
    match mir.values[v].ty {
        Ty::Float(FloatKind::F128) => Width::W128,
        _ if is_f64(mir, v) => Width::W64,
        _ => Width::W32,
    }
}

/// Quad (F128) values are not yet supported on riscv64.
pub(super) fn check_no_quad(ty: &Ty) {
    if matches!(ty, Ty::Float(FloatKind::F128) | Ty::Float(FloatKind::F80)) {
        panic!("glcc native backend: {ty:?} is not yet supported on riscv64");
    }
}

/// Canonicalize a sub-64-bit value into a clean 64-bit register:
/// signed interpretation sign-extends from the value's bit width,
/// unsigned/equality zero-extends. 64-bit values pass through.
pub(super) fn canonicalize(sel: &mut FuncSel, mir: &Function, v: Value, signed: bool) -> crate::machine::VReg {
    let bits = scalar_bits_of(mir, v);
    let src = sel.value_vreg(mir, v);
    if bits >= 64 {
        return src;
    }
    canonicalize_vreg(sel, src, bits, signed)
}

/// `canonicalize` on an already-materialized vreg of `bits` width.
pub(super) fn canonicalize_vreg(sel: &mut FuncSel, src: crate::machine::VReg, bits: u32, signed: bool) -> crate::machine::VReg {
    if bits >= 64 {
        return src;
    }
    let sh = 64 - bits as i64;
    let hi = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::ShlI),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(hi)), Operand::Reg(Reg::V(src)), Operand::Imm(sh)],
    ));
    let dst = sel.alloc_vreg();
    let op = if signed { Op::AsrI } else { Op::LshrI };
    sel.emit(MInst::new(
        op_id(op),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(hi)), Operand::Imm(sh)],
    ));
    dst
}
