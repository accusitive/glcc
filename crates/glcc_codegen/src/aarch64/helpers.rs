use glcc_mir::{FloatKind, Function, Ty, Value};

use crate::machine::{MInst, Operand, Reg, Width};
use crate::sel::{FuncSel, is_f64, scalar_bits_of};

use super::abi;
use super::tables::{Op, op_id};

pub(super) fn piece_stride(ty: &glcc_mir::Ty) -> u64 {
    match abi::hfa_pieces(ty) {
        Some(pieces) => pieces.first().copied().unwrap_or(8),
        None => 8,
    }
}

pub(super) fn float_width(mir: &Function, v: Value) -> Width {
    match mir.values[v].ty {
        Ty::Float(FloatKind::F128) => Width::W128,
        _ if is_f64(mir, v) => Width::W64,
        _ => Width::W32,
    }
}

/// F128 arithmetic/conversion panics loudly until the quad libcall
/// pass; loads, stores, calls, returns, and va_arg of F128 values
/// ride the 128-bit register moves instead. F80 never appears here.
pub(super) fn check_no_quad(ty: &Ty) {
    if matches!(ty, Ty::Float(FloatKind::F128 | FloatKind::F80)) {
        panic!("glcc native backend: {ty:?} arithmetic is not yet supported on aarch64");
    }
}

/// Canonicalize a narrow (sub-32-bit) value into a clean W32 register:
/// signed interpretation sign-extends, unsigned/equality zero-extends.
/// 32-bit and wider values pass through untouched.
pub(super) fn canonicalize(sel: &mut FuncSel, mir: &Function, v: Value, signed: bool) -> crate::machine::VReg {
    let bits = scalar_bits_of(mir, v);
    let src = sel.value_vreg(mir, v);
    if bits >= 32 {
        return src;
    }
    let dst = sel.alloc_vreg();
    let op = match (signed, bits <= 8) {
        (true, true) => Op::Sxtb,
        (true, false) => Op::Sxth,
        (false, true) => Op::Uxtb,
        (false, false) => Op::Uxth,
    };
    sel.emit(MInst::new(op_id(op), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src))]));
    dst
}
