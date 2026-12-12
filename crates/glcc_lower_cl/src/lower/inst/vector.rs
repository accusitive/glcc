//! Vector construction and lane access. Vector values stay in vector
//! Clif types (see [`crate::ty::clif_ty`]); element-wise arithmetic and
//! compares reuse the integer/float arms unchanged.

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types;
use cranelift_codegen::ir::{ConstantData, Endianness, InstBuilder, MemFlagsData};
use cranelift_codegen::ir::{Type as ClifType, Value as ClifValue};
use cranelift_frontend::FunctionBuilder;

use glcc_mir as mir;

use super::super::*;
use crate::abi::Arch;
use crate::ty::clif_ty;

impl<'m> Body<'m> {
    pub(super) fn emit_splat(&mut self, builder: &mut FunctionBuilder, a: mir::Value, result_ty: &Option<mir::Ty>) -> ClifValue {
        let scalar = self.operand(builder, a);
        let ty = result_clif(result_ty);
        // The MIR scalar can be wider than the lane (an `int`
        // constant splatted into an `i16x8`): `splat` requires the
        // exact lane type, so narrow/widen first.
        let lane = ty.lane_type();
        let got = builder.func.dfg.value_type(scalar);
        let scalar = if got == lane {
            scalar
        } else if got.is_int() && lane.is_int() {
            if got.bytes() > lane.bytes() {
                builder.ins().ireduce(lane, scalar)
            } else {
                builder.ins().uextend(lane, scalar)
            }
        } else if got.is_float() && lane.is_float() {
            if got.bytes() > lane.bytes() {
                builder.ins().fdemote(lane, scalar)
            } else {
                builder.ins().fpromote(lane, scalar)
            }
        } else {
            scalar
        };
        builder.ins().splat(ty, scalar)
    }

    pub(super) fn emit_extract_lane(&mut self, builder: &mut FunctionBuilder, vec: mir::Value, lane: u8, result_ty: &Option<mir::Ty>) -> ClifValue {
        let v = self.operand(builder, vec);
        // The lane result must be a scalar Clif type; keep the validity
        // check even though `extractlane` derives its type from `v`.
        clif_ty(result_ty.as_ref().expect("extractlane needs a result type")).expect("extractlane result is a scalar");
        builder.ins().extractlane(v, lane)
    }

    pub(super) fn emit_shuffle_vector(&mut self, builder: &mut FunctionBuilder, lhs: mir::Value, rhs: mir::Value, lanes: &[u8], result_ty: &Option<mir::Ty>) -> ClifValue {
        // LoopVec emits shufflevector for constant building and
        // horizontal reductions, with lane counts that need not
        // match either operand (widening/narrowing forms), which
        // `shuffle` cannot type. Compose from extractlane into an
        // insertlane chain over a zero vector instead.
        let ty = result_clif(result_ty);
        let a = self.operand(builder, lhs);
        let b = self.operand(builder, rhs);
        let a_lanes = builder.func.dfg.value_type(a).lane_count();
        let mut result = self.sssea_vconst(builder, ty, &vec![0; ty.bytes() as usize]);
        for (i, lane) in lanes.iter().enumerate() {
            let (src, src_lane) = if (*lane as u32) < a_lanes {
                (a, *lane)
            } else {
                (b, *lane - a_lanes as u8)
            };
            let scalar = builder.ins().extractlane(src, src_lane);
            result = builder.ins().insertlane(result, scalar, i as u8);
        }
        result
    }

    /// One SSSE3 instruction over 128-bit vectors. Cranelift has
    /// direct forms for the pairwise add, `pmaddubsw`, `pmulhrsw`,
    /// `pshufb`, and absolute value; pairwise subtract, per-lane
    /// sign, and byte align compose from shuffles and packed
    /// select/arithmetic, and the saturating pairwise forms (no
    /// Clif counterpart) from scalar lanes. Like GCC, other
    /// targets reject the operation outright.
    pub(super) fn emit_sssea(
        &mut self,
        builder: &mut FunctionBuilder,
        op: mir::SsseaOp,
        lhs: mir::Value,
        rhs: Option<mir::Value>,
        imm: u32,
        result_ty: &Option<mir::Ty>,
    ) -> ClifValue {
        use mir::SsseaOp::*;
        if self.target.arch != Arch::X86_64 {
            panic!("sssea.{} requires an x86-64 target", op.name());
        }
        let a = self.operand(builder, lhs);
        let b = rhs.map(|v| self.operand(builder, v));
        match op {
            FloatHAdd { .. } | FloatHSub { .. } | FloatAddSub { .. } | MovDup { .. } => {
                return self.emit_sssea_float(builder, op, a, b, lhs, result_ty);
            }
            _ => {}
        }
        let (elem_bytes, _lanes) = match &self.func.values[lhs].ty {
            mir::Ty::Vector { elem, lanes } => match **elem {
                mir::Ty::Int { bits } => (bits / 8, *lanes),
                _ => panic!("sssea on non-integer lanes"),
            },
            _ => panic!("sssea on a non-vector operand"),
        };
        match op {
            HAdd => builder.ins().iadd_pairwise(a, b.expect("phadd rhs")),
            HSub => self.sssea_pairwise_sub(builder, a, b.expect("phsub rhs"), elem_bytes),
            HAddSat => self.sssea_sat_pairwise(builder, true, a, b.expect("phaddsw rhs")),
            HSubSat => self.sssea_sat_pairwise(builder, false, a, b.expect("phsubsw rhs")),
            // The Clif form reads its signed operand first.
            MaddUbs => builder.ins().x86_pmaddubsw(b.expect("pmaddubsw rhs"), a),
            MulHrs => builder.ins().x86_pmulhrsw(a, b.expect("pmulhrsw rhs")),
            ShufB => builder.ins().x86_pshufb(a, b.expect("pshufb rhs")),
            Abs => builder.ins().iabs(a),
            Sign => {
                let b = b.expect("psign rhs");
                let ty = builder.func.dfg.value_type(a);
                let zero = self.sssea_zero(builder, ty);
                let pos_raw = builder.ins().icmp(IntCC::SignedGreaterThan, b, zero);
                let pos = self.sssea_mask(builder, ty, pos_raw);
                let neg_raw = builder.ins().icmp(IntCC::SignedLessThan, b, zero);
                let neg = self.sssea_mask(builder, ty, neg_raw);
                let kept = builder.ins().bitselect(pos, a, zero);
                let negated = builder.ins().ineg(a);
                builder.ins().bitselect(neg, negated, kept)
            }
            AlignR => {
                let b = b.expect("palignr rhs");
                let n = (imm / 8) as usize;
                let a8 = self.sssea_bitcast(builder, types::I8X16, a);
                let b8 = self.sssea_bitcast(builder, types::I8X16, b);
                let mut mask = [0u8; 16];
                for (i, m) in mask.iter_mut().enumerate() {
                    *m = (n + i).min(31) as u8;
                }
                let mask_ref = self.sssea_shuffle_mask(builder, mask);
                let shuffled = builder.ins().shuffle(b8, a8, mask_ref);
                let bytes = if n <= 16 {
                    shuffled
                } else {
                    let mut keep = [0u8; 16];
                    for (i, k) in keep.iter_mut().enumerate() {
                        *k = if n + i < 32 { 0xFF } else { 0 };
                    }
                    let keep = self.sssea_vconst(builder, types::I8X16, &keep);
                    builder.ins().band(shuffled, keep)
                };
                self.sssea_bitcast(builder, result_clif(result_ty), bytes)
            }
            FloatHAdd { .. } | FloatHSub { .. } | FloatAddSub { .. } | MovDup { .. } => unreachable!("float sssea forms handled above"),
        }
    }

    /// The SSE3 float forms (`haddps`, `addsubpd`, `movshdup`, ...)
    /// as scalar lane compositions; Cranelift has no horizontal
    /// float-add instruction.
    fn emit_sssea_float(
        &mut self,
        builder: &mut FunctionBuilder,
        op: mir::SsseaOp,
        a: ClifValue,
        b: Option<ClifValue>,
        lhs_mir: mir::Value,
        result_ty: &Option<mir::Ty>,
    ) -> ClifValue {
        use mir::SsseaOp::*;
        let lanes = match &self.func.values[lhs_mir].ty {
            mir::Ty::Vector { lanes, .. } => *lanes,
            _ => panic!("sssea float form on a non-vector operand"),
        };
        let rty = result_clif(result_ty);
        let mut acc = self.sssea_zero(builder, rty);
        match op {
            FloatHAdd { .. } | FloatHSub { .. } => {
                let add = matches!(op, FloatHAdd { .. });
                let b = b.expect("float horizontal rhs");
                let half = lanes / 2;
                for i in 0..lanes {
                    let src = if i < half { a } else { b };
                    let p = 2 * (i % half);
                    let x = builder.ins().extractlane(src, p as u8);
                    let y = builder.ins().extractlane(src, p as u8 + 1);
                    let r = if add { builder.ins().fadd(x, y) } else { builder.ins().fsub(x, y) };
                    acc = builder.ins().insertlane(acc, r, i as u8);
                }
                acc
            }
            FloatAddSub { .. } => {
                let b = b.expect("addsub rhs");
                for i in 0..lanes {
                    let x = builder.ins().extractlane(a, i as u8);
                    let y = builder.ins().extractlane(b, i as u8);
                    let r = if i % 2 == 0 { builder.ins().fsub(x, y) } else { builder.ins().fadd(x, y) };
                    acc = builder.ins().insertlane(acc, r, i as u8);
                }
                acc
            }
            MovDup { high } => {
                for i in 0..lanes {
                    let src_lane = (i / 2) * 2 + u32::from(high);
                    let x = builder.ins().extractlane(a, src_lane as u8);
                    acc = builder.ins().insertlane(acc, x, i as u8);
                }
                acc
            }
            _ => unreachable!("not a float sssea form"),
        }
    }

    /// One SSE2 packed-integer instruction over 128-bit vectors.
    /// Min/max, multiply-high, and averaging have direct Clif
    /// forms; the rest compose from scalar lanes (like the
    /// saturating pairwise forms above). Like GCC, other targets
    /// reject the operation outright.
    pub(super) fn emit_packed_int(
        &mut self,
        builder: &mut FunctionBuilder,
        op: mir::PackedIntOp,
        lhs: mir::Value,
        rhs: Option<mir::Value>,
        imm: u32,
        result_ty: &Option<mir::Ty>,
    ) -> ClifValue {
        use mir::PackedIntOp::*;
        if self.target.arch != Arch::X86_64 {
            panic!("packed.{} requires an x86-64 target", op.name());
        }
        let a = self.operand(builder, lhs);
        let b = rhs.map(|v| self.operand(builder, v));
        let (elem_mir, lanes) = match &self.func.values[lhs].ty {
            mir::Ty::Vector { elem, lanes } => ((**elem).clone(), *lanes),
            _ => panic!("packed on a non-vector operand"),
        };
        let elem_bits = match &elem_mir {
            mir::Ty::Int { bits } => *bits,
            _ => panic!("packed on non-integer lanes"),
        };
        let lane_ty = clif_ty(&elem_mir).expect("packed lane type");
        let rty = result_clif(result_ty);
        match op {
            MinMax { min, signed } => {
                let b = b.expect("packed min/max rhs");
                match (min, signed) {
                    (true, true) => builder.ins().smin(a, b),
                    (true, false) => builder.ins().umin(a, b),
                    (false, true) => builder.ins().smax(a, b),
                    (false, false) => builder.ins().umax(a, b),
                }
            }
            MulHi { signed } => self.packed_mulhi(builder, signed, a, b.expect("packed mulhi rhs"), lane_ty, lanes),
            Avg => builder.ins().avg_round(a, b.expect("packed avg rhs")),
            SatAdd { unsigned } => self.packed_sat(builder, true, unsigned, a, b.expect("packed sat rhs"), rty, lane_ty, elem_bits, lanes),
            SatSub { unsigned } => self.packed_sat(builder, false, unsigned, a, b.expect("packed sat rhs"), rty, lane_ty, elem_bits, lanes),
            Pack { kind } => self.packed_pack(builder, kind, a, b.expect("packed pack rhs"), result_ty),
            Madd => self.packed_madd(builder, a, b.expect("packed madd rhs")),
            Sad => self.packed_sad(builder, a, b.expect("packed sad rhs")),
            MulLoDq => self.packed_muludq(builder, false, a, b.expect("packed muludq rhs")),
            MulDq => self.packed_muludq(builder, true, a, b.expect("packed muldq rhs")),
            Unpck { high } => {
                let b = b.expect("packed unpck rhs");
                let half = lanes / 2;
                let base = if high { half } else { 0 };
                let mut acc = self.sssea_zero(builder, rty);
                for i in 0..half {
                    let x = builder.ins().extractlane(a, (base + i) as u8);
                    acc = builder.ins().insertlane(acc, x, (2 * i) as u8);
                    let y = builder.ins().extractlane(b, (base + i) as u8);
                    acc = builder.ins().insertlane(acc, y, (2 * i + 1) as u8);
                }
                acc
            }
            Shuf { mode } => {
                let mut acc = self.sssea_zero(builder, rty);
                for lane in 0..lanes {
                    let src_lane = match mode {
                        mir::PackedShufMode::D => (imm >> (2 * lane)) & 3,
                        mir::PackedShufMode::LowW => {
                            if lane < 4 {
                                (imm >> (2 * lane)) & 3
                            } else {
                                lane
                            }
                        }
                        mir::PackedShufMode::HighW => {
                            if lane < 4 {
                                lane
                            } else {
                                4 + ((imm >> (2 * (lane - 4))) & 3)
                            }
                        }
                    };
                    let x = builder.ins().extractlane(a, src_lane as u8);
                    acc = builder.ins().insertlane(acc, x, lane as u8);
                }
                acc
            }
            ByteShift { left } => {
                // Byte-wise regardless of the operand lane spelling.
                let a8 = self.sssea_bitcast(builder, types::I8X16, a);
                let mut acc = self.sssea_zero(builder, types::I8X16);
                for i in 0..16u32 {
                    let src = if left { i.checked_sub(imm) } else { i.checked_add(imm).filter(|s| *s < 16) };
                    let x = match src {
                        Some(s) => builder.ins().extractlane(a8, s as u8),
                        None => builder.ins().iconst(types::I8, 0),
                    };
                    acc = builder.ins().insertlane(acc, x, i as u8);
                }
                self.sssea_bitcast(builder, rty, acc)
            }
        }
    }

    /// Saturating lane add/subtract in i64 lanes, clamped to the
    /// lane width (signedness per `unsigned`).
    fn packed_sat(
        &mut self,
        builder: &mut FunctionBuilder,
        add: bool,
        unsigned: bool,
        a: ClifValue,
        b: ClifValue,
        rty: ClifType,
        lane_ty: ClifType,
        elem_bits: u32,
        lanes: u32,
    ) -> ClifValue {
        let mut acc = self.sssea_zero(builder, rty);
        for i in 0..lanes {
            let xl = builder.ins().extractlane(a, i as u8);
            let x = self.packed_widen(builder, xl, !unsigned);
            let yl = builder.ins().extractlane(b, i as u8);
            let y = self.packed_widen(builder, yl, !unsigned);
            let s = if add { builder.ins().iadd(x, y) } else { builder.ins().isub(x, y) };
            let s = self.packed_clamp(builder, s, elem_bits, !unsigned);
            let lane = builder.ins().ireduce(lane_ty, s);
            acc = builder.ins().insertlane(acc, lane, i as u8);
        }
        acc
    }

    /// Widen a scalar lane to i64 (signed or unsigned per `signed`).
    fn packed_widen(&mut self, builder: &mut FunctionBuilder, v: ClifValue, signed: bool) -> ClifValue {
        if signed {
            builder.ins().sextend(types::I64, v)
        } else {
            builder.ins().uextend(types::I64, v)
        }
    }

    /// Clamp an i64 lane value to a signed/unsigned `bits`-wide range.
    fn packed_clamp(&mut self, builder: &mut FunctionBuilder, v: ClifValue, bits: u32, signed: bool) -> ClifValue {
        let (lo, hi) = if signed {
            (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1)
        } else {
            (0, if bits >= 64 { i64::MAX } else { (1i64 << bits) - 1 })
        };
        let lo_c = builder.ins().iconst(types::I64, lo);
        let below = builder.ins().icmp(IntCC::SignedLessThan, v, lo_c);
        let v = builder.ins().select(below, lo_c, v);
        let hi_c = builder.ins().iconst(types::I64, hi);
        let above = builder.ins().icmp(IntCC::SignedGreaterThan, v, hi_c);
        builder.ins().select(above, hi_c, v)
    }

    /// Pack: both operands' lanes clamp to the narrower result
    /// range and land in the result's low/high halves.
    fn packed_pack(&mut self, builder: &mut FunctionBuilder, kind: mir::PackedPackKind, a: ClifValue, b: ClifValue, result_ty: &Option<mir::Ty>) -> ClifValue {
        let (result_lane_ty, result_lanes) = match result_ty {
            Some(mir::Ty::Vector { elem, lanes }) => (clif_ty(elem).expect("pack result lane"), *lanes),
            _ => panic!("pack result is not a vector"),
        };
        let result_bits = result_lane_ty.bits();
        let signed = matches!(kind, mir::PackedPackKind::SignedByte | mir::PackedPackKind::SignedWord);
        let rty = result_clif(result_ty);
        let mut acc = self.sssea_zero(builder, rty);
        let half = result_lanes / 2;
        for i in 0..result_lanes {
            let src = if i < half { a } else { b };
            let lane = builder.ins().extractlane(src, (i % half) as u8);
            let w = self.packed_widen(builder, lane, true);
            let w = self.packed_clamp(builder, w, result_bits, signed);
            let out = builder.ins().ireduce(result_lane_ty, w);
            acc = builder.ins().insertlane(acc, out, i as u8);
        }
        acc
    }

    /// `pmulhw`/`pmulhuw` as widened multiplies shifted back down
    /// (Cranelift has no vector multiply-high ISLE rule).
    fn packed_mulhi(&mut self, builder: &mut FunctionBuilder, signed: bool, a: ClifValue, b: ClifValue, lane_ty: ClifType, lanes: u32) -> ClifValue {
        let vec_ty = builder.func.dfg.value_type(a);
        let mut acc = self.sssea_zero(builder, vec_ty);
        let shift = builder.ins().iconst(types::I32, 16);
        for i in 0..lanes {
            let xl = builder.ins().extractlane(a, i as u8);
            let yl = builder.ins().extractlane(b, i as u8);
            let (x, y) = if signed {
                (builder.ins().sextend(types::I32, xl), builder.ins().sextend(types::I32, yl))
            } else {
                (builder.ins().uextend(types::I32, xl), builder.ins().uextend(types::I32, yl))
            };
            let p = builder.ins().imul(x, y);
            let shifted = if signed { builder.ins().sshr(p, shift) } else { builder.ins().ushr(p, shift) };
            let lane = builder.ins().ireduce(lane_ty, shifted);
            acc = builder.ins().insertlane(acc, lane, i as u8);
        }
        acc
    }

    /// `pmaddwd`: each result lane sums two i16 products in i32.
    fn packed_madd(&mut self, builder: &mut FunctionBuilder, a: ClifValue, b: ClifValue) -> ClifValue {
        let mut acc = self.sssea_zero(builder, types::I32X4);
        for i in 0..4u8 {
            let mut sum = builder.ins().iconst(types::I32, 0);
            for k in 0..2u8 {
                let xl = builder.ins().extractlane(a, 2 * i + k);
                let x = builder.ins().sextend(types::I32, xl);
                let yl = builder.ins().extractlane(b, 2 * i + k);
                let y = builder.ins().sextend(types::I32, yl);
                let p = builder.ins().imul(x, y);
                sum = builder.ins().iadd(sum, p);
            }
            acc = builder.ins().insertlane(acc, sum, i);
        }
        acc
    }

    /// `psadbw`: absolute byte differences summed per 8-byte block.
    fn packed_sad(&mut self, builder: &mut FunctionBuilder, a: ClifValue, b: ClifValue) -> ClifValue {
        let mut acc = self.sssea_zero(builder, types::I64X2);
        for g in 0..2u8 {
            let mut sum = builder.ins().iconst(types::I64, 0);
            for j in 0..8u8 {
                let xl = builder.ins().extractlane(a, 8 * g + j);
                let x = self.packed_widen(builder, xl, false);
                let yl = builder.ins().extractlane(b, 8 * g + j);
                let y = self.packed_widen(builder, yl, false);
                let ge = builder.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, x, y);
                let d1 = builder.ins().isub(x, y);
                let d2 = builder.ins().isub(y, x);
                let d = builder.ins().select(ge, d1, d2);
                sum = builder.ins().iadd(sum, d);
            }
            acc = builder.ins().insertlane(acc, sum, g);
        }
        acc
    }

    /// `pmuludq`/`pmuldq`: even dwords multiplied into i64 lanes.
    fn packed_muludq(&mut self, builder: &mut FunctionBuilder, signed: bool, a: ClifValue, b: ClifValue) -> ClifValue {
        let mut acc = self.sssea_zero(builder, types::I64X2);
        for i in 0..2u8 {
            let xl = builder.ins().extractlane(a, 2 * i);
            let x = self.packed_widen(builder, xl, signed);
            let yl = builder.ins().extractlane(b, 2 * i);
            let y = self.packed_widen(builder, yl, signed);
            let p = builder.ins().imul(x, y);
            acc = builder.ins().insertlane(acc, p, i);
        }
        acc
    }

    /// One SSE4.1 instruction over 128-bit vectors. Cranelift has
    /// no direct forms for these, so everything composes from
    /// scalar lanes (the packed tests reduce over i64 lanes). Like
    /// GCC, other targets reject the operation outright.
    pub(super) fn emit_sse41(
        &mut self,
        builder: &mut FunctionBuilder,
        op: mir::Sse41Op,
        lhs: mir::Value,
        rhs: Option<mir::Value>,
        aux: Option<mir::Value>,
        imm: u32,
        result_ty: &Option<mir::Ty>,
    ) -> ClifValue {
        use mir::Sse41Op::*;
        if self.target.arch != Arch::X86_64 {
            panic!("sse41.{} requires an x86-64 target", op.name());
        }
        let a = self.operand(builder, lhs);
        let b = rhs.map(|v| self.operand(builder, v));
        let rty = result_clif(result_ty);
        let lanes = match &self.func.values[lhs].ty {
            mir::Ty::Vector { lanes, .. } => *lanes,
            _ => panic!("sse41 on a non-vector operand"),
        };
        match op {
            AesEnc | AesDec | AesEncLast | AesDecLast | AesImc | AesKeyGenAssist => {
                panic!("sse41.{} has no Cranelift lowering; use the native backend", op.name())
            }
            PcmpStr { estr, m_form, flag } => {
                return self.emit_sse41_pcmp_str(builder, estr, m_form, flag, a, b.expect("pcmpstr rhs"), aux, imm, result_ty);
            }
            TestZ | TestC | TestNzC => {
                let a64 = self.sssea_bitcast(builder, types::I64X2, a);
                let b64 = self.sssea_bitcast(builder, types::I64X2, b.expect("ptest rhs"));
                let is_zero = |_this: &mut Self, builder: &mut FunctionBuilder, v: ClifValue| {
                    let x = builder.ins().extractlane(v, 0);
                    let y = builder.ins().extractlane(v, 1);
                    let o = builder.ins().bor(x, y);
                    let zero = builder.ins().iconst(types::I64, 0);
                    let c = builder.ins().icmp(IntCC::Equal, o, zero);
                    let one = builder.ins().iconst(types::I32, 1);
                    let z32 = builder.ins().iconst(types::I32, 0);
                    builder.ins().select(c, one, z32)
                };
                let z01 = if matches!(op, TestC) {
                    // CF: (~lhs & rhs) == 0.
                    let not_a = builder.ins().bnot(a64);
                    let v = builder.ins().band(b64, not_a);
                    is_zero(self, builder, v)
                } else {
                    let v = builder.ins().band(a64, b64);
                    is_zero(self, builder, v)
                };
                if matches!(op, TestNzC) {
                    // !ZF && !CF: z01 holds ZF itself here, and the
                    // band/bnot form's is_zero is CF.
                    let not_a = builder.ins().bnot(a64);
                    let v = builder.ins().band(b64, not_a);
                    let cf = is_zero(self, builder, v);
                    let one = builder.ins().iconst(types::I32, 1);
                    let not_zf = builder.ins().isub(one, z01);
                    let not_cf = builder.ins().isub(one, cf);
                    builder.ins().band(not_zf, not_cf)
                } else {
                    z01
                }
            }
            RoundPs | RoundPd | RoundSs | RoundSd => {
                let scalar = matches!(op, RoundSs | RoundSd);
                let b = b.unwrap_or(a);
                let ty = builder.func.dfg.value_type(a);
                let mut acc = self.sssea_zero(builder, ty);
                for i in 0..lanes {
                    let src = if scalar && i == 0 { b } else { a };
                    let x = builder.ins().extractlane(src, i as u8);
                    let r = if scalar && i != 0 {
                        x
                    } else {
                        match imm & 7 {
                            1 => builder.ins().floor(x),
                            2 => builder.ins().ceil(x),
                            3 => builder.ins().trunc(x),
                            _ => builder.ins().nearest(x),
                        }
                    };
                    acc = builder.ins().insertlane(acc, r, i as u8);
                }
                acc
            }
            BlendImmW | BlendImmPs | BlendImmPd => {
                let b = b.expect("blend rhs");
                let mut acc = self.sssea_zero(builder, rty);
                for i in 0..lanes {
                    let src = if imm >> i & 1 == 1 { b } else { a };
                    let x = builder.ins().extractlane(src, i as u8);
                    acc = builder.ins().insertlane(acc, x, i as u8);
                }
                acc
            }
            BlendVarB | BlendVarPs | BlendVarPd => {
                let b = b.expect("blendv rhs");
                let m = aux.map(|v| self.operand(builder, v)).expect("blendv mask");
                let ty = builder.func.dfg.value_type(a);
                let expanded = match op {
                    BlendVarB => {
                        let zero = self.sssea_zero(builder, types::I8X16);
                        builder.ins().icmp(IntCC::SignedLessThan, m, zero)
                    }
                    BlendVarPs => {
                        let m32 = self.sssea_bitcast(builder, types::I32X4, m);
                        let zero = self.sssea_zero(builder, types::I32X4);
                        let raw = builder.ins().icmp(IntCC::SignedLessThan, m32, zero);
                        self.sssea_bitcast(builder, ty, raw)
                    }
                    _ => {
                        let m64 = self.sssea_bitcast(builder, types::I64X2, m);
                        let zero = self.sssea_zero(builder, types::I64X2);
                        let raw = builder.ins().icmp(IntCC::SignedLessThan, m64, zero);
                        self.sssea_bitcast(builder, ty, raw)
                    }
                };
                let mask = self.sssea_mask(builder, ty, expanded);
                builder.ins().bitselect(mask, b, a)
            }
            DpPs | DpPd => {
                let b = b.expect("dp rhs");
                let double = matches!(op, DpPd);
                let mut acc = self.sssea_zero(builder, rty);
                for i in 0..lanes {
                    if imm >> i & 1 == 0 {
                        continue;
                    }
                    let zero = if double { builder.ins().f64const(0.0) } else { builder.ins().f32const(0.0) };
                    let mut sum = zero;
                    for k in 0..lanes {
                        if imm >> (4 + k) & 1 == 0 {
                            continue;
                        }
                        let x = builder.ins().extractlane(a, k as u8);
                        let y = builder.ins().extractlane(b, k as u8);
                        let p = builder.ins().fmul(x, y);
                        sum = builder.ins().fadd(sum, p);
                    }
                    acc = builder.ins().insertlane(acc, sum, i as u8);
                }
                acc
            }
            InsertPs => {
                let b = b.expect("insertps rhs");
                let src_lane = ((imm >> 6) & 3) as u8;
                let dst_lane = ((imm >> 4) & 3) as u32;
                let rty_v = builder.func.dfg.value_type(a);
                let mut acc = self.sssea_zero(builder, rty_v);
                for i in 0..lanes {
                    let x = if imm >> i & 1 == 1 {
                        // Zero mask wins over the insert.
                        builder.ins().f32const(0.0)
                    } else if i == dst_lane {
                        builder.ins().extractlane(b, src_lane)
                    } else {
                        builder.ins().extractlane(a, i as u8)
                    };
                    acc = builder.ins().insertlane(acc, x, i as u8);
                }
                acc
            }
            MinPosU16 => {
                let a16 = self.sssea_bitcast(builder, types::I16X8, a);
                let mut min = builder.ins().extractlane(a16, 0);
                let mut idx = builder.ins().iconst(types::I32, 0);
                for i in 1..8u8 {
                    let x = builder.ins().extractlane(a16, i);
                    let c = builder.ins().icmp(IntCC::UnsignedLessThan, x, min);
                    min = builder.ins().select(c, x, min);
                    let ic = builder.ins().iconst(types::I32, i64::from(i));
                    idx = builder.ins().select(c, ic, idx);
                }
                let mut acc = self.sssea_zero(builder, types::I16X8);
                acc = builder.ins().insertlane(acc, min, 0);
                let idx16 = builder.ins().ireduce(types::I16, idx);
                acc = builder.ins().insertlane(acc, idx16, 1);
                self.sssea_bitcast(builder, rty, acc)
            }
            PmovExt { signed, src_bits, dst_bits } => {
                let src_ty = match src_bits {
                    8 => types::I8X16,
                    16 => types::I16X8,
                    _ => types::I32X4,
                };
                let dst_lane_ty = match dst_bits {
                    16 => types::I16,
                    32 => types::I32,
                    _ => types::I64,
                };
                let src = self.sssea_bitcast(builder, src_ty, a);
                let dst_lanes = 128 / u32::from(dst_bits);
                let mut acc = self.sssea_zero(builder, rty);
                for i in 0..dst_lanes {
                    let x = builder.ins().extractlane(src, i as u8);
                    let w = if signed {
                        builder.ins().sextend(dst_lane_ty, x)
                    } else {
                        builder.ins().uextend(dst_lane_ty, x)
                    };
                    acc = builder.ins().insertlane(acc, w, i as u8);
                }
                acc
            }
            MpsAdBw => {
                let b = b.expect("mpsadbw rhs");
                let a8 = self.sssea_bitcast(builder, types::I8X16, a);
                let b8 = self.sssea_bitcast(builder, types::I8X16, b);
                let p = ((imm >> 2) & 1) * 4;
                let q = (imm & 3) * 4;
                let mut acc = self.sssea_zero(builder, types::I16X8);
                for i in 0..8u32 {
                    let mut sum = builder.ins().iconst(types::I64, 0);
                    for j in 0..4u32 {
                        let xl = builder.ins().extractlane(a8, (p + i + j) as u8);
                        let x = self.packed_widen(builder, xl, false);
                        let yl = builder.ins().extractlane(b8, (q + j) as u8);
                        let y = self.packed_widen(builder, yl, false);
                        let ge = builder.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, x, y);
                        let d1 = builder.ins().isub(x, y);
                        let d2 = builder.ins().isub(y, x);
                        let d = builder.ins().select(ge, d1, d2);
                        sum = builder.ins().iadd(sum, d);
                    }
                    let lane = builder.ins().ireduce(types::I16, sum);
                    acc = builder.ins().insertlane(acc, lane, i as u8);
                }
                self.sssea_bitcast(builder, rty, acc)
            }
        }
    }

    /// The SSE4.2 string compares as the scalar SDM algorithm
    /// over extracted lanes (Cranelift has no `pcmpistri` form):
    /// the result indexes the second operand's elements, the
    /// explicit lengths clamp to `min(|len|, n)`, and the flag
    /// spellings read the packed result's carry/zero/sign/
    /// overflow quantities.
    #[allow(clippy::too_many_arguments)]
    fn emit_sse41_pcmp_str(
        &mut self,
        builder: &mut FunctionBuilder,
        estr: bool,
        m_form: bool,
        flag: u8,
        a: ClifValue,
        b: ClifValue,
        aux: Option<mir::Value>,
        imm: u32,
        result_ty: &Option<mir::Ty>,
    ) -> ClifValue {
        let word = imm & 1 != 0;
        let signed = imm & 2 != 0;
        let cmp_mode = (imm >> 2) & 3;
        let polarity = (imm >> 4) & 3;
        let most = imm & 0x40 != 0;
        let n: u32 = if word { 8 } else { 16 };
        let unit_ty = if word { types::I16X8 } else { types::I8X16 };
        let bitcast = |builder: &mut FunctionBuilder, ty: ClifType, v: ClifValue| {
            if builder.func.dfg.value_type(v) == ty {
                v
            } else {
                builder.ins().bitcast(ty, MemFlagsData::new().with_endianness(Endianness::Little), v)
            }
        };
        let ua = bitcast(builder, unit_ty, a);
        let ub = bitcast(builder, unit_ty, b);
        // Closures over the builder would fight the borrow checker;
        // the helpers below are small enough to inline by hand.
        let pred01 = |builder: &mut FunctionBuilder, pred: IntCC, x: ClifValue, y: ClifValue| {
            let c = builder.ins().icmp(pred, x, y);
            let one = builder.ins().iconst(types::I64, 1);
            let zero = builder.ins().iconst(types::I64, 0);
            builder.ins().select(c, one, zero)
        };
        let unit = |this: &mut Self, builder: &mut FunctionBuilder, v: ClifValue, i: u32| {
            let lane = builder.ins().extractlane(v, i as u8);
            this.packed_widen(builder, lane, signed)
        };
        let lt_const = |builder: &mut FunctionBuilder, pred01: &dyn Fn(&mut FunctionBuilder, IntCC, ClifValue, ClifValue) -> ClifValue, i: u32, bound: ClifValue| {
            let c = builder.ins().iconst(types::I64, i64::from(i));
            pred01(builder, IntCC::UnsignedLessThan, c, bound)
        };

        let clamp_len = |builder: &mut FunctionBuilder, raw: ClifValue| {
            let zero = builder.ins().iconst(types::I64, 0);
            let neg = builder.ins().icmp(IntCC::SignedLessThan, raw, zero);
            let negated = builder.ins().isub(zero, raw);
            let abs = builder.ins().select(neg, negated, raw);
            let nc = builder.ins().iconst(types::I64, i64::from(n));
            let over = builder.ins().icmp(IntCC::SignedGreaterThan, abs, nc);
            builder.ins().select(over, nc, abs)
        };
        let (la, lb) = if estr {
            let auxv = self.operand(builder, aux.expect("pcmpestr lengths"));
            let la_raw = builder.ins().extractlane(auxv, 0);
            let lb_raw = builder.ins().extractlane(auxv, 1);
            (clamp_len(builder, la_raw), clamp_len(builder, lb_raw))
        } else {
            let implicit = |this: &mut Self, builder: &mut FunctionBuilder, v: ClifValue, pred01: &dyn Fn(&mut FunctionBuilder, IntCC, ClifValue, ClifValue) -> ClifValue| {
                let mut len = builder.ins().iconst(types::I64, i64::from(n));
                let mut found = builder.ins().iconst(types::I64, 0);
                for i in 0..n {
                    let lane = builder.ins().extractlane(v, i as u8);
                    let x = this.packed_widen(builder, lane, false);
                    let zero = builder.ins().iconst(types::I64, 0);
                    let is_zero = pred01(builder, IntCC::Equal, x, zero);
                    let not_found = pred01(builder, IntCC::Equal, found, zero);
                    let take = builder.ins().band(is_zero, not_found);
                    let take_b = builder.ins().icmp(IntCC::NotEqual, take, zero);
                    let idx = builder.ins().iconst(types::I64, i64::from(i));
                    len = builder.ins().select(take_b, idx, len);
                    found = builder.ins().bor(found, is_zero);
                }
                len
            };
            (implicit(self, builder, ua, &pred01), implicit(self, builder, ub, &pred01))
        };

        let mut bits: Vec<ClifValue> = Vec::new();
        let mut r = builder.ins().iconst(types::I64, 0);
        for j in 0..n {
            let y = unit(self, builder, ub, j);
            let bit = match cmp_mode {
                0 => {
                    let mut acc = builder.ins().iconst(types::I64, 0);
                    for i in 0..n {
                        let x = unit(self, builder, ua, i);
                        let eq = pred01(builder, IntCC::Equal, x, y);
                        let valid = lt_const(builder, &pred01, i, la);
                        let hit = builder.ins().band(eq, valid);
                        acc = builder.ins().bor(acc, hit);
                    }
                    let in_b = lt_const(builder, &pred01, j, lb);
                    builder.ins().band(acc, in_b)
                }
                1 => {
                    let (le, ge) = if signed {
                        (IntCC::SignedLessThanOrEqual, IntCC::SignedGreaterThanOrEqual)
                    } else {
                        (IntCC::UnsignedLessThanOrEqual, IntCC::UnsignedGreaterThanOrEqual)
                    };
                    let mut acc = builder.ins().iconst(types::I64, 0);
                    let mut p = 0;
                    while p + 1 < n {
                        let lo = unit(self, builder, ua, p);
                        let hi = unit(self, builder, ua, p + 1);
                        let pair_valid = lt_const(builder, &pred01, p + 1, la);
                        let above = pred01(builder, ge, y, lo);
                        let below = pred01(builder, le, y, hi);
                        let in_range = builder.ins().band(above, below);
                        let hit = builder.ins().band(in_range, pair_valid);
                        acc = builder.ins().bor(acc, hit);
                        p += 2;
                    }
                    let in_b = lt_const(builder, &pred01, j, lb);
                    builder.ins().band(acc, in_b)
                }
                2 => {
                    let in_a = lt_const(builder, &pred01, j, la);
                    let in_b = lt_const(builder, &pred01, j, lb);
                    let both01 = builder.ins().band(in_a, in_b);
                    let x = unit(self, builder, ua, j);
                    let eq = pred01(builder, IntCC::Equal, x, y);
                    let zero = builder.ins().iconst(types::I64, 0);
                    let not_a = pred01(builder, IntCC::Equal, in_a, zero);
                    let not_b = pred01(builder, IntCC::Equal, in_b, zero);
                    let past = builder.ins().band(not_a, not_b);
                    let both_b = builder.ins().icmp(IntCC::NotEqual, both01, zero);
                    builder.ins().select(both_b, eq, past)
                }
                _ => {
                    let mut acc = builder.ins().iconst(types::I64, 1);
                    for i in 0..(n - j) {
                        let x = unit(self, builder, ua, i);
                        let z = unit(self, builder, ub, j + i);
                        let eq = pred01(builder, IntCC::Equal, x, z);
                        let in_b = lt_const(builder, &pred01, j + i, lb);
                        let ok = builder.ins().band(eq, in_b);
                        let in_a = lt_const(builder, &pred01, i, la);
                        let zero = builder.ins().iconst(types::I64, 0);
                        let in_a_b = builder.ins().icmp(IntCC::NotEqual, in_a, zero);
                        let one = builder.ins().iconst(types::I64, 1);
                        let term = builder.ins().select(in_a_b, ok, one);
                        acc = builder.ins().band(acc, term);
                    }
                    acc
                }
            };
            let bit = match polarity {
                1 => {
                    let one = builder.ins().iconst(types::I64, 1);
                    builder.ins().isub(one, bit)
                }
                3 => {
                    let in_b = lt_const(builder, &pred01, j, lb);
                    let zero = builder.ins().iconst(types::I64, 0);
                    let in_b_b = builder.ins().icmp(IntCC::NotEqual, in_b, zero);
                    let one = builder.ins().iconst(types::I64, 1);
                    let flipped = builder.ins().isub(one, bit);
                    builder.ins().select(in_b_b, flipped, bit)
                }
                _ => bit,
            };
            let shift = builder.ins().iconst(types::I64, i64::from(j));
            let shifted = builder.ins().ishl(bit, shift);
            r = builder.ins().bor(r, shifted);
            bits.push(bit);
        }

        if m_form {
            let rty = result_clif(result_ty);
            let mut acc = self.sssea_zero(builder, unit_ty);
            if most {
                let lane_ty = if word { types::I16 } else { types::I8 };
                for (j, bit) in bits.iter().enumerate() {
                    let zero = builder.ins().iconst(types::I64, 0);
                    let bit_b = builder.ins().icmp(IntCC::NotEqual, *bit, zero);
                    let all = builder.ins().iconst(types::I64, -1);
                    let val = builder.ins().select(bit_b, all, zero);
                    let lane = builder.ins().ireduce(lane_ty, val);
                    acc = builder.ins().insertlane(acc, lane, j as u8);
                }
            } else if word {
                let acc8 = self.sssea_zero(builder, types::I8X16);
                let lane = builder.ins().ireduce(types::I8, r);
                let acc8 = builder.ins().insertlane(acc8, lane, 0);
                acc = self.sssea_bitcast(builder, unit_ty, acc8);
            } else {
                let acc16 = self.sssea_zero(builder, types::I16X8);
                let lane = builder.ins().ireduce(types::I16, r);
                let acc16 = builder.ins().insertlane(acc16, lane, 0);
                acc = self.sssea_bitcast(builder, unit_ty, acc16);
            }
            self.sssea_bitcast(builder, rty, acc)
        } else {
            let zero = builder.ins().iconst(types::I64, 0);
            let one = builder.ins().iconst(types::I64, 1);
            let nc = builder.ins().iconst(types::I64, i64::from(n));
            let cf = pred01(builder, IntCC::NotEqual, r, zero);
            let result = match flag {
                0 => {
                    let mut idx = nc;
                    for (j, bit) in bits.iter().enumerate() {
                        let take = if most {
                            *bit
                        } else {
                            let at_end = pred01(builder, IntCC::Equal, idx, nc);
                            builder.ins().band(*bit, at_end)
                        };
                        let take_b = builder.ins().icmp(IntCC::NotEqual, take, zero);
                        let jc = builder.ins().iconst(types::I64, j as i64);
                        idx = builder.ins().select(take_b, jc, idx);
                    }
                    idx
                }
                2 => cf,
                3 => builder.ins().band(r, one),
                4 => pred01(builder, IntCC::UnsignedLessThan, la, nc),
                5 => pred01(builder, IntCC::UnsignedLessThan, lb, nc),
                _ => {
                    let zf = pred01(builder, IntCC::UnsignedLessThan, lb, nc);
                    let not_cf = builder.ins().isub(one, cf);
                    let not_zf = builder.ins().isub(one, zf);
                    builder.ins().band(not_cf, not_zf)
                }
            };
            builder.ins().ireduce(types::I32, result)
        }
    }

    /// Pairwise subtract as pairwise add over odd-lane-negated
    /// operands: pair sums of the negated forms are pair
    /// differences of the originals.
    fn sssea_pairwise_sub(&mut self, builder: &mut FunctionBuilder, a: ClifValue, b: ClifValue, elem_bytes: u32) -> ClifValue {
        let lane_ty = builder.func.dfg.value_type(a);
        let lanes = 16 / elem_bytes as usize;
        let mut odd_bytes = vec![0u8; 16];
        for lane in (0..lanes).filter(|l| l % 2 == 1) {
            for byte in odd_bytes[lane * elem_bytes as usize..(lane + 1) * elem_bytes as usize].iter_mut() {
                *byte = 0xFF;
            }
        }
        let odd_mask = self.sssea_vconst(builder, lane_ty, &odd_bytes);
        let neg_a = builder.ins().ineg(a);
        let a_odd_neg = builder.ins().bitselect(odd_mask, neg_a, a);
        let neg_b = builder.ins().ineg(b);
        let b_odd_neg = builder.ins().bitselect(odd_mask, neg_b, b);
        builder.ins().iadd_pairwise(a_odd_neg, b_odd_neg)
    }

    /// Saturating pairwise add/subtract over i16 lanes, one scalar
    /// lane at a time (no pairwise-saturating Clif instruction).
    fn sssea_sat_pairwise(&mut self, builder: &mut FunctionBuilder, add: bool, a: ClifValue, b: ClifValue) -> ClifValue {
        let mut acc = self.sssea_zero(builder, types::I16X8);
        let lo = builder.ins().iconst(types::I32, -32768);
        let hi = builder.ins().iconst(types::I32, 32767);
        for i in 0..8u8 {
            let src = if i < 4 { a } else { b };
            let p = 2 * (i % 4);
            let xl = builder.ins().extractlane(src, p);
            let x = builder.ins().sextend(types::I32, xl);
            let yl = builder.ins().extractlane(src, p + 1);
            let y = builder.ins().sextend(types::I32, yl);
            let s = if add { builder.ins().iadd(x, y) } else { builder.ins().isub(x, y) };
            let below = builder.ins().icmp(IntCC::SignedLessThan, s, lo);
            let s = builder.ins().select(below, lo, s);
            let above = builder.ins().icmp(IntCC::SignedGreaterThan, s, hi);
            let s = builder.ins().select(above, hi, s);
            let lane = builder.ins().ireduce(types::I16, s);
            acc = builder.ins().insertlane(acc, lane, i);
        }
        acc
    }

    fn sssea_zero(&mut self, builder: &mut FunctionBuilder, ty: ClifType) -> ClifValue {
        self.sssea_vconst(builder, ty, &vec![0u8; ty.bytes() as usize])
    }

    fn sssea_vconst(&mut self, builder: &mut FunctionBuilder, ty: ClifType, bytes: &[u8]) -> ClifValue {
        let data = ConstantData::from(bytes);
        let hub = builder.func.dfg.constants.insert(data);
        builder.ins().vconst(ty, hub)
    }

    fn sssea_shuffle_mask(&mut self, builder: &mut FunctionBuilder, mask: [u8; 16]) -> cranelift_codegen::ir::Immediate {
        let data = ConstantData::from(mask.as_ref());
        builder.func.dfg.immediates.push(data)
    }

    /// A compare mask in the data's own lane shape, for `bitselect`.
    fn sssea_mask(&mut self, builder: &mut FunctionBuilder, ty: ClifType, mask: ClifValue) -> ClifValue {
        if builder.func.dfg.value_type(mask) == ty {
            mask
        } else {
            builder.ins().bitcast(ty, MemFlagsData::new().with_endianness(Endianness::Little), mask)
        }
    }

    fn sssea_bitcast(&mut self, builder: &mut FunctionBuilder, ty: ClifType, v: ClifValue) -> ClifValue {
        builder.ins().bitcast(ty, MemFlagsData::new().with_endianness(Endianness::Little), v)
    }
}
