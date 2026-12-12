//! Integer arithmetic, bitwise operations, compares, selects, and
//! casts. Integer values carry no signedness in MIR, so unsigned and
//! signed variants differ only in the Clif opcode (and in the x86-64
//! `sdiv` fault-preserving expansion).

use cranelift_codegen::ir::Value as ClifValue;
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{Endianness, InstBuilder, MemFlagsData};
use cranelift_frontend::FunctionBuilder;

use glcc_mir as mir;

use super::super::*;
use crate::abi::Arch;

#[derive(Clone, Copy)]
pub(super) enum IntBinOp {
    Add,
    Sub,
    Mul,
    Umulh,
    Smulh,
    Udiv,
    Sdiv,
    Urem,
    Srem,
    And,
    Or,
    Xor,
    Shl,
    Lshr,
    Ashr,
}

#[derive(Clone, Copy)]
pub(super) enum IntUnOp {
    Neg,
    Not,
    Clz,
    Ctz,
    Popcnt,
    Bswap,
}

impl<'m> Body<'m> {
    pub(super) fn emit_int_binop(&mut self, builder: &mut FunctionBuilder, op: IntBinOp, a: mir::Value, b: mir::Value) -> ClifValue {
        let x = self.operand(builder, a);
        let y = self.operand(builder, b);
        // Cranelift has no I128 division ISLE lowering: route
        // 128-bit div/rem through the compiler-rt helpers.
        if builder.func.dfg.value_type(x).bits() == 128 {
            let idx = match op {
                IntBinOp::Udiv => Some(0),
                IntBinOp::Sdiv => Some(1),
                IntBinOp::Urem => Some(2),
                IntBinOp::Srem => Some(3),
                _ => None,
            };
            if let Some(idx) = idx {
                let callee = self.ti3[idx].expect("ti3 helper declared for this function");
                let (xlo, xhi) = builder.ins().isplit(x);
                let (ylo, yhi) = builder.ins().isplit(y);
                let inst = builder.ins().call(callee, &[xlo, xhi, ylo, yhi]);
                let res = builder.inst_results(inst).to_vec();
                return builder.ins().iconcat(res[0], res[1]);
            }
        }
        match op {
            IntBinOp::Add => builder.ins().iadd(x, y),
            IntBinOp::Sub => builder.ins().isub(x, y),
            IntBinOp::Mul => builder.ins().imul(x, y),
            IntBinOp::Umulh => builder.ins().umulhi(x, y),
            IntBinOp::Smulh => builder.ins().smulhi(x, y),
            IntBinOp::Udiv => builder.ins().udiv(x, y),
            IntBinOp::Sdiv => self.emit_sdiv(builder, x, y),
            IntBinOp::Urem => builder.ins().urem(x, y),
            IntBinOp::Srem => builder.ins().srem(x, y),
            IntBinOp::And => builder.ins().band(x, y),
            IntBinOp::Or => builder.ins().bor(x, y),
            IntBinOp::Xor => builder.ins().bxor(x, y),
            IntBinOp::Shl => self.emit_shift(builder, IntBinOp::Shl, x, y),
            IntBinOp::Lshr => self.emit_shift(builder, IntBinOp::Lshr, x, y),
            IntBinOp::Ashr => self.emit_shift(builder, IntBinOp::Ashr, x, y),
        }
    }

    /// A shift: scalar counts take the Clif three-address form
    /// directly, but Cranelift's vector `ishl`/`ushr`/`sshr` take a
    /// scalar count, so packed shifts expand per lane (extract,
    /// shift, insert over a zero vector).
    fn emit_shift(&self, builder: &mut FunctionBuilder, op: IntBinOp, x: ClifValue, y: ClifValue) -> ClifValue {
        let ty = builder.func.dfg.value_type(x);
        if !ty.is_vector() {
            return match op {
                IntBinOp::Shl => builder.ins().ishl(x, y),
                IntBinOp::Lshr => builder.ins().ushr(x, y),
                _ => builder.ins().sshr(x, y),
            };
        }
        let lane = ty.lane_type();
        let resize_count = |builder: &mut FunctionBuilder, v: ClifValue| {
            let got = builder.func.dfg.value_type(v);
            if got == lane {
                v
            } else if got.bytes() > lane.bytes() {
                builder.ins().ireduce(lane, v)
            } else {
                builder.ins().uextend(lane, v)
            }
        };
        let y_vec = builder.func.dfg.value_type(y).is_vector();
        let scalar_count = if y_vec { None } else { Some(resize_count(builder, y)) };
        let zero_scalar = builder.ins().iconst(lane, 0);
        let zero = builder.ins().splat(ty, zero_scalar);
        let mut result = zero;
        for i in 0..ty.lane_count() {
            let xv = builder.ins().extractlane(x, i as u8);
            let cnt = match scalar_count {
                Some(c) => c,
                None => {
                    let raw = builder.ins().extractlane(y, i as u8);
                    resize_count(builder, raw)
                }
            };
            let shifted = match op {
                IntBinOp::Shl => builder.ins().ishl(xv, cnt),
                IntBinOp::Lshr => builder.ins().ushr(xv, cnt),
                _ => builder.ins().sshr(xv, cnt),
            };
            result = builder.ins().insertlane(result, shifted, i as u8);
        }
        result
    }

    /// Signed division that faults with SIGFPE on a zero divisor. `sdiv`
    /// itself traps with `ud2` (SIGILL) to keep the hardware fault
    /// reserved for overflow, so on x86-64 divide the absolute values
    /// and restore the sign afterwards. `INT_MIN / -1` wraps here
    /// instead of faulting, but that quotient is undefined behavior.
    fn emit_sdiv(&self, builder: &mut FunctionBuilder, x: ClifValue, y: ClifValue) -> ClifValue {
        if self.target.arch != Arch::X86_64 {
            return builder.ins().sdiv(x, y);
        }
        let ty = builder.func.dfg.value_type(x);
        let sign = builder.ins().iconst(ty, i64::from(ty.bits()) - 1);
        let sa = builder.ins().sshr(x, sign);
        let sb = builder.ins().sshr(y, sign);
        let xa = builder.ins().bxor(x, sa);
        let ax = builder.ins().isub(xa, sa);
        let yb = builder.ins().bxor(y, sb);
        let ay = builder.ins().isub(yb, sb);
        let q = builder.ins().udiv(ax, ay);
        let s = builder.ins().bxor(sa, sb);
        let qs = builder.ins().bxor(q, s);
        builder.ins().isub(qs, s)
    }

    pub(super) fn emit_int_unop(&mut self, builder: &mut FunctionBuilder, op: IntUnOp, a: mir::Value) -> ClifValue {
        let x = self.operand(builder, a);
        match op {
            IntUnOp::Neg => builder.ins().ineg(x),
            IntUnOp::Not => builder.ins().bnot(x),
            IntUnOp::Clz => builder.ins().clz(x),
            IntUnOp::Ctz => builder.ins().ctz(x),
            IntUnOp::Popcnt => builder.ins().popcnt(x),
            IntUnOp::Bswap => builder.ins().bswap(x),
        }
    }

    pub(super) fn emit_icmp(&mut self, builder: &mut FunctionBuilder, pred: mir::IcmpPred, lhs: mir::Value, rhs: mir::Value) -> ClifValue {
        let x = self.operand(builder, lhs);
        let y = self.operand(builder, rhs);
        let cc = match pred {
            mir::IcmpPred::Eq => IntCC::Equal,
            mir::IcmpPred::Ne => IntCC::NotEqual,
            mir::IcmpPred::Ult => IntCC::UnsignedLessThan,
            mir::IcmpPred::Ule => IntCC::UnsignedLessThanOrEqual,
            mir::IcmpPred::Ugt => IntCC::UnsignedGreaterThan,
            mir::IcmpPred::Uge => IntCC::UnsignedGreaterThanOrEqual,
            mir::IcmpPred::Slt => IntCC::SignedLessThan,
            mir::IcmpPred::Sle => IntCC::SignedLessThanOrEqual,
            mir::IcmpPred::Sgt => IntCC::SignedGreaterThan,
            mir::IcmpPred::Sge => IntCC::SignedGreaterThanOrEqual,
        };
        builder.ins().icmp(cc, x, y)
    }

    pub(super) fn emit_select(&mut self, builder: &mut FunctionBuilder, cond: mir::Value, then_val: mir::Value, else_val: mir::Value) -> ClifValue {
        let mut c = self.operand(builder, cond);
        let x = self.operand(builder, then_val);
        let y = self.operand(builder, else_val);
        let data = builder.func.dfg.value_type(x);
        let cond_ty = builder.func.dfg.value_type(c);
        if cond_ty.is_vector() && data.is_vector() {
            // Vector selects are bitwise: cranelift's `select` only takes
            // a scalar truthy condition, so an `fcmp` lane mask rides
            // `bitselect` in the data's own shape.
            if cond_ty != data {
                c = builder.ins().bitcast(data, MemFlagsData::new().with_endianness(Endianness::Little), c);
            }
            builder.ins().bitselect(c, x, y)
        } else {
            builder.ins().select(c, x, y)
        }
    }

    /// One of `trunc`/`zext`/`sext`. The MIR bit widths are authoritative
    /// inside one Clif type: `Bool` and sub-byte `Int`s all occupy `i8`,
    /// so `convert_int` masks or extends at the declared width.
    pub(super) fn emit_int_cast(&mut self, builder: &mut FunctionBuilder, convert: IntConvert, a: mir::Value, result_ty: &Option<mir::Ty>) -> ClifValue {
        let dst = result_clif(result_ty);
        let lowered = self.operand(builder, a);
        let src_bits = mir_int_bits(&self.func.values[a].ty);
        let dst_bits = mir_int_bits(result_ty.as_ref().expect("integer cast needs a result type"));
        convert_int(builder, lowered, dst, src_bits, dst_bits, convert)
    }

    pub(super) fn emit_bitcast(&mut self, builder: &mut FunctionBuilder, a: mir::Value, result_ty: &Option<mir::Ty>) -> ClifValue {
        let dst = result_clif(result_ty);
        let lowered = self.operand(builder, a);
        let from = builder.func.dfg.value_type(lowered);
        if from.bytes() == dst.bytes() {
            // A lane-count change needs an explicit byte order; the bit
            // puns are little-endian images.
            let flags = if from.lane_count() != dst.lane_count() {
                MemFlagsData::new().with_endianness(Endianness::Little)
            } else {
                MemFlagsData::new()
            };
            builder.ins().bitcast(dst, flags, lowered)
        } else if from.bytes() < dst.bytes() {
            // A narrow pointer widens back to the machine address width,
            // sign-extended like MSVC's default for `__ptr32`.
            builder.ins().sextend(dst, lowered)
        } else {
            builder.ins().ireduce(dst, lowered)
        }
    }

    /// `ptrtoint` and `inttoptr` share one value-preserving width change.
    pub(super) fn emit_ptr_int_cast(&mut self, builder: &mut FunctionBuilder, a: mir::Value, result_ty: &Option<mir::Ty>) -> ClifValue {
        let dst = result_clif(result_ty);
        let x = self.operand(builder, a);
        let from = builder.func.dfg.value_type(x);
        if from == dst {
            x
        } else if from.bytes() == dst.bytes() {
            builder.ins().bitcast(dst, MemFlagsData::new(), x)
        } else if from.bytes() < dst.bytes() {
            // A narrow pointer sign-extends into an integer, its default
            // `__ptr32` semantics.
            builder.ins().sextend(dst, x)
        } else {
            builder.ins().ireduce(dst, x)
        }
    }
}
