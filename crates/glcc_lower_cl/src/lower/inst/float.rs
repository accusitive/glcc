//! Floating-point lowering.
//!
//! F32/F64 use Clif float instructions directly. F80 (`long double` on
//! x86-64) and F128 (`long double` on quad targets, `__float128`
//! everywhere) ride `F128` carriers and lower through one of three
//! paths: the runtime's x87 helpers on x86-64, the toolchain
//! trampolines on AArch64/RISC-V, and the integer sequences in
//! [`crate::quad`]. The conversion arms below pick between them per
//! operand type and target, then all results land in the same carrier
//! form the rest of lowering expects.

use cranelift_codegen::ir::Value as ClifValue;
use cranelift_codegen::ir::condcodes::FloatCC;
use cranelift_codegen::ir::types;
use cranelift_codegen::ir::{InstBuilder, MemFlagsData, StackSlotData, StackSlotKind};
use cranelift_frontend::FunctionBuilder;
use cranelift_module::{FuncId, Module};

use glcc_mir as mir;

use super::super::*;
use crate::abi::Arch;
use crate::ty::clif_ty;

#[derive(Clone, Copy)]
pub(super) enum FloatBinOp {
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Clone, Copy)]
pub(super) enum FloatUnOp {
    Neg,
    Ceil,
    Floor,
    Sqrt,
}

/// Call a one-input helper that writes its result through an out-pointer
/// slot and return the F128 carrier loaded back from that slot.
fn call_out_slot<M: Module>(builder: &mut FunctionBuilder, clif: &mut M, helper: FuncId, args: &[ClifValue]) -> ClifValue {
    let slot = builder.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 16, 4));
    let out = builder.ins().stack_addr(types::I64, slot, 0);
    let callee = clif.declare_func_in_func(helper, builder.func);
    let mut call_args = Vec::with_capacity(args.len() + 1);
    call_args.push(out);
    call_args.extend_from_slice(args);
    builder.ins().call(callee, &call_args);
    f80_result(builder, out)
}

impl<'m> Body<'m> {
    pub(super) fn emit_float_binop<M: Module>(&mut self, builder: &mut FunctionBuilder, clif: &mut M, rt: &Rt, op: FloatBinOp, a: mir::Value, b: mir::Value) -> ClifValue {
        if self.is_f80(a) {
            let f80 = rt.f80.as_ref().expect("f80 arithmetic needs x86-64");
            let helper = match op {
                FloatBinOp::Add => f80.add,
                FloatBinOp::Sub => f80.sub,
                FloatBinOp::Mul => f80.mul,
                FloatBinOp::Div => f80.div,
            };
            self.f80_binop(builder, clif, helper, a, b)
        } else if self.is_f128(a) && self.target.arch != Arch::X86_64 {
            // Quad arithmetic through the toolchain trampolines, which
            // share the out-pointer convention.
            let quad = rt.quad.as_ref().expect("quad arithmetic needs trampolines");
            let helper = match op {
                FloatBinOp::Add => quad.add,
                FloatBinOp::Sub => quad.sub,
                FloatBinOp::Mul => quad.mul,
                FloatBinOp::Div => quad.div,
            };
            self.f80_binop(builder, clif, helper, a, b)
        } else if self.is_f128(a) {
            // x86-64 `__float128` arithmetic through the vendored runtime
            // (see `QuadDirectRt`): only this case reaches here, since
            // quad targets route through trampolines above.
            let quad = rt.quad_direct.as_ref().expect("quad arithmetic needs the soft-float runtime");
            let helper = match op {
                FloatBinOp::Add => quad.add,
                FloatBinOp::Sub => quad.sub,
                FloatBinOp::Mul => quad.mul,
                FloatBinOp::Div => quad.div,
            };
            self.f128_direct_binop(builder, clif, helper, a, b)
        } else {
            let x = self.operand(builder, a);
            let y = self.operand(builder, b);
            match op {
                FloatBinOp::Add => builder.ins().fadd(x, y),
                FloatBinOp::Sub => builder.ins().fsub(x, y),
                FloatBinOp::Mul => builder.ins().fmul(x, y),
                FloatBinOp::Div => builder.ins().fdiv(x, y),
            }
        }
    }

    pub(super) fn emit_float_unop<M: Module>(&mut self, builder: &mut FunctionBuilder, clif: &mut M, rt: &Rt, op: FloatUnOp, a: mir::Value) -> ClifValue {
        if self.is_f80(a) {
            let missing = match op {
                FloatUnOp::Neg => "f80 negation needs x86-64",
                FloatUnOp::Ceil => "f80 ceil needs x86-64",
                FloatUnOp::Floor => "f80 floor needs x86-64",
                FloatUnOp::Sqrt => "f80 sqrt needs x86-64",
            };
            let f80 = rt.f80.as_ref().expect(missing);
            let helper = match op {
                FloatUnOp::Neg => f80.neg,
                FloatUnOp::Ceil => f80.ceil,
                FloatUnOp::Floor => f80.floor,
                FloatUnOp::Sqrt => f80.sqrt,
            };
            // Through the helper's own x87 op: an F128 `fneg` would flip
            // the quad sign at bit 127 instead of bit 79, and the
            // rounding ops would read quad fields.
            let a_addr = self.f80_addr(builder, a);
            call_out_slot(builder, clif, helper, &[a_addr])
        } else if self.is_f128(a) {
            match op {
                // Bit-127 flip through integer ops: no Clif fneg on F128
                // anywhere (see `quad.rs`).
                FloatUnOp::Neg => {
                    let x = self.operand(builder, a);
                    crate::quad::quad_neg(builder, x)
                }
                // Truncate-and-adjust through integer ops (see `quad.rs`).
                FloatUnOp::Ceil => {
                    let x = self.operand(builder, a);
                    crate::quad::quad_ceil(builder, x)
                }
                FloatUnOp::Floor => {
                    let x = self.operand(builder, a);
                    crate::quad::quad_floor(builder, x)
                }
                FloatUnOp::Sqrt => {
                    if self.target.arch == Arch::X86_64 {
                        todo!("f128 sqrt lowering on x86-64");
                    }
                    // Through the toolchain `sqrtl` trampoline, like the
                    // legacy backend's complex magnitudes.
                    let quad = rt.quad.as_ref().expect("quad sqrt needs trampolines");
                    let a_addr = self.f80_addr(builder, a);
                    call_out_slot(builder, clif, quad.sqrt, &[a_addr])
                }
            }
        } else {
            let x = self.operand(builder, a);
            match op {
                FloatUnOp::Neg => builder.ins().fneg(x),
                FloatUnOp::Ceil => builder.ins().ceil(x),
                FloatUnOp::Floor => builder.ins().floor(x),
                FloatUnOp::Sqrt => builder.ins().sqrt(x),
            }
        }
    }

    pub(super) fn emit_fcmp<M: Module>(&mut self, builder: &mut FunctionBuilder, clif: &mut M, rt: &Rt, pred: mir::FcmpPred, lhs: mir::Value, rhs: mir::Value) -> ClifValue {
        if self.is_f80(lhs) {
            // Ordered comparisons through the fucomip helpers: an F128
            // fcmp would read quad fields, not x87 ones. Unordered/ordered
            // reuse the `ne` helper on each side against itself (`ne` is
            // true exactly for NaN, so no new asm or x87 bit-decoding is
            // needed).
            if matches!(pred, mir::FcmpPred::Uno | mir::FcmpPred::Ord) {
                let f80 = rt.f80.as_ref().expect("f80 comparison needs x86-64");
                let ne = f80.ne;
                let a_nan = self.f80_cmp(builder, clif, ne, lhs, lhs);
                let b_nan = self.f80_cmp(builder, clif, ne, rhs, rhs);
                let unordered = builder.ins().bor(a_nan, b_nan);
                if matches!(pred, mir::FcmpPred::Uno) {
                    unordered
                } else {
                    let one = builder.ins().iconst(types::I8, 1);
                    builder.ins().bxor(unordered, one)
                }
            } else {
                let f80 = rt.f80.as_ref().expect("f80 comparison needs x86-64");
                let helper = match pred {
                    mir::FcmpPred::Eq => f80.eq,
                    mir::FcmpPred::Ne => f80.ne,
                    mir::FcmpPred::Lt => f80.lt,
                    mir::FcmpPred::Le => f80.le,
                    mir::FcmpPred::Gt => f80.gt,
                    mir::FcmpPred::Ge => f80.ge,
                    mir::FcmpPred::Uno | mir::FcmpPred::Ord => unreachable!(),
                };
                self.f80_cmp(builder, clif, helper, lhs, rhs)
            }
        } else if self.is_f128(lhs) {
            // Ordered comparisons as integer sequences over the halves
            // (see `quad.rs`): no Clif fcmp on F128 anywhere, on any
            // target.
            let qpred = match pred {
                mir::FcmpPred::Eq => crate::quad::QuadCmp::Eq,
                mir::FcmpPred::Ne => crate::quad::QuadCmp::Ne,
                mir::FcmpPred::Lt => crate::quad::QuadCmp::Lt,
                mir::FcmpPred::Le => crate::quad::QuadCmp::Le,
                mir::FcmpPred::Gt => crate::quad::QuadCmp::Gt,
                mir::FcmpPred::Ge => crate::quad::QuadCmp::Ge,
                mir::FcmpPred::Uno => crate::quad::QuadCmp::Uno,
                mir::FcmpPred::Ord => crate::quad::QuadCmp::Ord,
            };
            let x = self.operand(builder, lhs);
            let y = self.operand(builder, rhs);
            let xa = crate::quad::quad_spill(builder, x);
            let (a_lo, a_hi) = crate::quad::quad_load_halves(builder, xa);
            let xb = crate::quad::quad_spill(builder, y);
            let (b_lo, b_hi) = crate::quad::quad_load_halves(builder, xb);
            let r = crate::quad::quad_cmp(builder, qpred, a_lo, a_hi, b_lo, b_hi);
            builder.ins().ireduce(types::I8, r)
        } else {
            let x = self.operand(builder, lhs);
            let y = self.operand(builder, rhs);
            let cc = match pred {
                mir::FcmpPred::Eq => FloatCC::Equal,
                mir::FcmpPred::Ne => FloatCC::NotEqual,
                mir::FcmpPred::Lt => FloatCC::LessThan,
                mir::FcmpPred::Le => FloatCC::LessThanOrEqual,
                mir::FcmpPred::Gt => FloatCC::GreaterThan,
                mir::FcmpPred::Ge => FloatCC::GreaterThanOrEqual,
                mir::FcmpPred::Uno => FloatCC::Unordered,
                mir::FcmpPred::Ord => FloatCC::Ordered,
            };
            builder.ins().fcmp(cc, x, y)
        }
    }

    /// `sitof`/`uitof`. Both F80 and F128 sub-word sources widen
    /// value-preservingly first; 128-bit sources take the runtime or
    /// rounding path.
    pub(super) fn emit_int_to_float<M: Module>(
        &mut self,
        builder: &mut FunctionBuilder,
        clif: &mut M,
        rt: &Rt,
        unsigned: bool,
        a: mir::Value,
        result_ty: &Option<mir::Ty>,
    ) -> ClifValue {
        let dst_ty = result_ty.clone().expect("integer-to-float needs a result type");
        if matches!(dst_ty, mir::Ty::Float(mir::FloatKind::F80)) {
            let f80 = rt.f80.as_ref().expect("f80 conversion needs x86-64");
            let src_ty = self.func.values[a].ty.clone();
            let bits = mir_int_bits(&src_ty);
            if bits > 64 {
                // Through the vendored runtime (`__glcc_floattixf` /
                // `__glcc_floatuntixf`), captured like a foreign return.
                let x = self.operand(builder, a);
                let (lo, hi) = builder.ins().isplit(x);
                let helper = if unsigned { f80.from_u128 } else { f80.from_i128 };
                let callee = clif.declare_func_in_func(helper, builder.func);
                builder.ins().call(callee, &[lo, hi]);
                foreign_f80_result(builder, clif, rt)
            } else {
                // Exact widening through fild.
                let x = self.operand(builder, a);
                let src_clif = clif_ty(&src_ty).expect("int source has a Clif type");
                let (helper, wide) = if bits <= 32 {
                    let w = if src_clif.bytes() < 4 {
                        if unsigned {
                            builder.ins().uextend(types::I32, x)
                        } else {
                            builder.ins().sextend(types::I32, x)
                        }
                    } else {
                        x
                    };
                    (if unsigned { f80.from_u32 } else { f80.from_i32 }, w)
                } else {
                    (if unsigned { f80.from_u64 } else { f80.from_i64 }, x)
                };
                call_out_slot(builder, clif, helper, &[wide])
            }
        } else if matches!(dst_ty, mir::Ty::Float(mir::FloatKind::F128)) {
            // Integer ops (see `quad.rs`), on every target including
            // x86-64 `__float128`.
            let src_ty = self.func.values[a].ty.clone();
            let bits = mir_int_bits(&src_ty);
            let x = self.operand(builder, a);
            if bits > 64 {
                let (lo, hi) = crate::quad::quad_from_int128(builder, x, unsigned);
                crate::quad::quad_store_carrier(builder, lo, hi)
            } else {
                let src_clif = clif_ty(&src_ty).expect("int source has a Clif type");
                let w32 = if src_clif.bytes() < 4 {
                    if unsigned {
                        builder.ins().uextend(types::I32, x)
                    } else {
                        builder.ins().sextend(types::I32, x)
                    }
                } else {
                    x
                };
                let wide = if bits <= 32 {
                    if unsigned {
                        builder.ins().uextend(types::I64, w32)
                    } else {
                        builder.ins().sextend(types::I64, w32)
                    }
                } else {
                    w32
                };
                let (lo, hi) = crate::quad::quad_from_int(builder, wide, unsigned);
                crate::quad::quad_store_carrier(builder, lo, hi)
            }
        } else if mir_int_bits(&self.func.values[a].ty) == 128 {
            // No fcvt_from_sint.i128 ISLE lowering: split into
            // halves and combine in f64 (then narrow to F32 when
            // asked; the double rounding is exact for values whose
            // precision fits, and a 1-ulp difference otherwise).
            let dst = result_clif(result_ty);
            let x = self.operand(builder, a);
            let (lo, hi) = builder.ins().isplit(x);
            let (mag_lo, mag_hi, neg) = if unsigned {
                let z = builder.ins().iconst(types::I64, 0);
                (lo, hi, z)
            } else {
                let z = builder.ins().iconst(types::I64, 0);
                let negated = {
                    let zero128 = builder.ins().iconcat(z, z);
                    builder.ins().isub(zero128, x)
                };
                let (nlo, nhi) = builder.ins().isplit(negated);
                let is_neg = builder.ins().icmp(cranelift_codegen::ir::condcodes::IntCC::SignedLessThan, hi, z);
                let neg64 = builder.ins().uextend(types::I64, is_neg);
                let mlo = builder.ins().select(is_neg, nlo, lo);
                let mhi = builder.ins().select(is_neg, nhi, hi);
                (mlo, mhi, neg64)
            };
            let hi_f = builder.ins().fcvt_from_uint(types::F64, mag_hi);
            let lo_f = builder.ins().fcvt_from_uint(types::F64, mag_lo);
            let two64 = builder.ins().f64const(18446744073709551616.0);
            let hi_scaled = builder.ins().fmul(hi_f, two64);
            let mag = builder.ins().fadd(hi_scaled, lo_f);
            let signed_mag = if unsigned {
                mag
            } else {
                let neg_i8 = builder.ins().ireduce(types::I8, neg);
                let negated_f = builder.ins().fneg(mag);
                builder.ins().select(neg_i8, negated_f, mag)
            };
            if dst == types::F64 {
                signed_mag
            } else {
                builder.ins().fdemote(dst, signed_mag)
            }
        } else {
            let dst = result_clif(result_ty);
            let lowered = self.operand(builder, a);
            if unsigned {
                builder.ins().fcvt_from_uint(dst, lowered)
            } else {
                builder.ins().fcvt_from_sint(dst, lowered)
            }
        }
    }

    /// `sftoi`/`uftoi`. Sub-word destinations convert at 32 bits and
    /// then narrow; F80 unsigned goes through the 64-bit conversion
    /// (gcc-observed: 32-bit results truncate the 64-bit outcome).
    pub(super) fn emit_float_to_int<M: Module>(
        &mut self,
        builder: &mut FunctionBuilder,
        clif: &mut M,
        rt: &Rt,
        unsigned: bool,
        a: mir::Value,
        result_ty: &Option<mir::Ty>,
    ) -> ClifValue {
        if self.is_f80(a) {
            let f80 = rt.f80.as_ref().expect("f80 conversion needs x86-64");
            let dst_ty = result_ty.clone().expect("float-to-int needs a result type");
            let dst_bits = mir_int_bits(&dst_ty);
            if dst_bits > 64 {
                // Through the vendored runtime (`__glcc_fixxfti` /
                // `__glcc_fixunsxfti`), matching clang exactly
                // (including out-of-range).
                let a_addr = self.f80_addr(builder, a);
                let helper = if unsigned { f80.to_u128 } else { f80.to_i128 };
                let callee = clif.declare_func_in_func(helper, builder.func);
                let inst = builder.ins().call(callee, &[a_addr]);
                let res = builder.inst_results(inst).to_vec();
                builder.ins().iconcat(res[0], res[1])
            } else if unsigned {
                let a_addr = self.f80_addr(builder, a);
                let callee = clif.declare_func_in_func(f80.to_u64, builder.func);
                let inst = builder.ins().call(callee, &[a_addr]);
                let r = builder.inst_results(inst)[0];
                let dst = result_clif(result_ty);
                resize_int(builder, r, types::I64, dst)
            } else {
                let a_addr = self.f80_addr(builder, a);
                let (helper, from) = if dst_bits <= 32 { (f80.to_i32, types::I32) } else { (f80.to_i64, types::I64) };
                let callee = clif.declare_func_in_func(helper, builder.func);
                let inst = builder.ins().call(callee, &[a_addr]);
                let r = builder.inst_results(inst)[0];
                let dst = result_clif(result_ty);
                resize_int(builder, r, from, dst)
            }
        } else if self.is_f128(a) {
            // Saturating truncation (see `quad.rs`).
            let dst_ty = result_ty.clone().expect("float-to-int needs a result type");
            let dst_bits = mir_int_bits(&dst_ty);
            let x = self.operand(builder, a);
            let xa = crate::quad::quad_spill(builder, x);
            let (lo, hi) = crate::quad::quad_load_halves(builder, xa);
            if dst_bits > 64 {
                if unsigned {
                    crate::quad::quad_to_u128(builder, lo, hi)
                } else {
                    crate::quad::quad_to_s128(builder, lo, hi)
                }
            } else {
                let r = match (unsigned, dst_bits <= 32) {
                    (false, true) => crate::quad::quad_to_s32(builder, lo, hi),
                    (false, false) => crate::quad::quad_to_s64(builder, lo, hi),
                    (true, true) => crate::quad::quad_to_u32(builder, lo, hi),
                    (true, false) => crate::quad::quad_to_u64(builder, lo, hi),
                };
                let dst = result_clif(result_ty);
                let from = if dst_bits <= 32 { types::I32 } else { types::I64 };
                resize_int(builder, r, from, dst)
            }
        } else if result_clif(result_ty).bits() == 128 {
            // No fcvt_to_sint.i128 ISLE lowering: decompose in f64.
            // hi = trunc(mag / 2^64), rem = mag - hi * 2^64 (exact:
            // the product is within a factor of two of mag, so the
            // subtraction is exact), lo = trunc(rem). Out-of-range
            // inputs wrap/trap in the i64 converts, as in the
            // hardware sequence for narrower widths.
            let lowered = self.operand(builder, a);
            let x64 = if builder.func.dfg.value_type(lowered) == types::F32 {
                builder.ins().fpromote(types::F64, lowered)
            } else {
                lowered
            };
            let mag = if unsigned { x64 } else { builder.ins().fabs(x64) };
            let inv64 = builder.ins().f64const(5.421010862427522e-20);
            let scaled = builder.ins().fmul(mag, inv64);
            let hi = builder.ins().fcvt_to_uint(types::I64, scaled);
            let hi_f = builder.ins().fcvt_from_uint(types::F64, hi);
            let two64 = builder.ins().f64const(18446744073709551616.0);
            let hi_scaled = builder.ins().fmul(hi_f, two64);
            let rem = builder.ins().fsub(mag, hi_scaled);
            let lo = builder.ins().fcvt_to_uint(types::I64, rem);
            let wide = builder.ins().iconcat(lo, hi);
            if unsigned {
                wide
            } else {
                let zero128 = {
                    let z = builder.ins().iconst(types::I64, 0);
                    builder.ins().iconcat(z, z)
                };
                let negated = builder.ins().isub(zero128, wide);
                let fzero = builder.ins().f64const(0.0);
                let is_neg64 = builder.ins().fcmp(FloatCC::LessThan, x64, fzero);
                let neg_wide = builder.ins().uextend(types::I64, is_neg64);
                let neg_i8 = builder.ins().ireduce(types::I8, neg_wide);
                builder.ins().select(neg_i8, negated, wide)
            }
        } else {
            let dst = result_clif(result_ty);
            let lowered = self.operand(builder, a);
            // x64 converts at 32/64 bits only: sub-word destinations go
            // through I32 and narrow (the value is in range or already
            // saturated).
            let wide = if dst.bits() < 32 { types::I32 } else { dst };
            let converted = if unsigned {
                builder.ins().fcvt_to_uint(wide, lowered)
            } else {
                builder.ins().fcvt_to_sint(wide, lowered)
            };
            resize_int(builder, converted, wide, dst)
        }
    }

    pub(super) fn emit_fptrunc<M: Module>(&mut self, builder: &mut FunctionBuilder, clif: &mut M, rt: &Rt, a: mir::Value, result_ty: &Option<mir::Ty>) -> ClifValue {
        let src_ty = self.func.values[a].ty.clone();
        let dst_ty = result_ty.clone().expect("fptrunc needs a result type");
        if matches!(src_ty, mir::Ty::Float(mir::FloatKind::F80)) {
            // Single rounding through fstp under the live control.
            let f80 = rt.f80.as_ref().expect("f80 narrowing needs x86-64");
            if matches!(dst_ty, mir::Ty::Float(mir::FloatKind::F128)) {
                // Exact widening to quad through the vendored runtime
                // (x87 has no quad op): source by value, carrier back.
                self.f80_extend(builder, clif, f80.extend, a)
            } else {
                let helper = match dst_ty {
                    mir::Ty::Float(mir::FloatKind::F32) => f80.to_f32,
                    mir::Ty::Float(mir::FloatKind::F64) => f80.to_f64,
                    _ => panic!("long double narrowing to non-float"),
                };
                let a_addr = self.f80_addr(builder, a);
                let callee = clif.declare_func_in_func(helper, builder.func);
                let inst = builder.ins().call(callee, &[a_addr]);
                builder.inst_results(inst)[0]
            }
        } else if matches!(src_ty, mir::Ty::Float(mir::FloatKind::F128)) {
            if matches!(dst_ty, mir::Ty::Float(mir::FloatKind::F80)) {
                // Narrowing to x87 through the vendored runtime, captured
                // like a foreign return (st(0) has no Clif name).
                let f80 = rt.f80.as_ref().expect("quad narrowing needs x86-64");
                self.quad_trunc(builder, clif, rt, f80.trunc, a)
            } else {
                // Single round-half-even through integer ops (see
                // `quad.rs`); works on every target.
                let x = self.operand(builder, a);
                let xa = crate::quad::quad_spill(builder, x);
                let (lo, hi) = crate::quad::quad_load_halves(builder, xa);
                let bits = match dst_ty {
                    mir::Ty::Float(mir::FloatKind::F32) => crate::quad::quad_to_f32(builder, lo, hi),
                    mir::Ty::Float(mir::FloatKind::F64) => crate::quad::quad_to_f64(builder, lo, hi),
                    _ => panic!("quad narrowing to non-float"),
                };
                let dst = result_clif(result_ty);
                builder.ins().bitcast(dst, MemFlagsData::new(), bits)
            }
        } else {
            let dst = result_clif(result_ty);
            let lowered = self.operand(builder, a);
            builder.ins().fdemote(dst, lowered)
        }
    }

    pub(super) fn emit_fpext<M: Module>(&mut self, builder: &mut FunctionBuilder, clif: &mut M, rt: &Rt, a: mir::Value, result_ty: &Option<mir::Ty>) -> ClifValue {
        let dst_ty = result_ty.clone().expect("fpext needs a result type");
        if matches!(dst_ty, mir::Ty::Float(mir::FloatKind::F80)) {
            if matches!(self.func.values[a].ty, mir::Ty::Float(mir::FloatKind::F128)) {
                // Narrowing from quad through the vendored runtime.
                let f80 = rt.f80.as_ref().expect("quad widening needs x86-64");
                self.quad_trunc(builder, clif, rt, f80.trunc, a)
            } else {
                // Exact widening through fld.
                let f80 = rt.f80.as_ref().expect("f80 widening needs x86-64");
                let src_ty = self.func.values[a].ty.clone();
                let helper = match src_ty {
                    mir::Ty::Float(mir::FloatKind::F32) => f80.from_f32,
                    mir::Ty::Float(mir::FloatKind::F64) => f80.from_f64,
                    _ => panic!("widening to long double from non-float"),
                };
                let x = self.operand(builder, a);
                call_out_slot(builder, clif, helper, &[x])
            }
        } else if matches!(dst_ty, mir::Ty::Float(mir::FloatKind::F128)) {
            if matches!(self.func.values[a].ty, mir::Ty::Float(mir::FloatKind::F80)) {
                // Exact widening from x87 through the vendored runtime.
                let f80 = rt.f80.as_ref().expect("f80 widening needs x86-64");
                self.f80_extend(builder, clif, f80.extend, a)
            } else {
                // Exact widening through integer ops (see `quad.rs`);
                // works on every target, including x86-64 `__float128`.
                let src_ty = self.func.values[a].ty.clone();
                let x = self.operand(builder, a);
                let (lo, hi) = match src_ty {
                    mir::Ty::Float(mir::FloatKind::F32) => {
                        let b = builder.ins().bitcast(types::I32, MemFlagsData::new(), x);
                        crate::quad::quad_from_f32(builder, b)
                    }
                    mir::Ty::Float(mir::FloatKind::F64) => {
                        let b = builder.ins().bitcast(types::I64, MemFlagsData::new(), x);
                        crate::quad::quad_from_f64(builder, b)
                    }
                    _ => panic!("widening to quad from non-float"),
                };
                crate::quad::quad_store_carrier(builder, lo, hi)
            }
        } else {
            let dst = result_clif(result_ty);
            let lowered = self.operand(builder, a);
            builder.ins().fpromote(dst, lowered)
        }
    }
}
