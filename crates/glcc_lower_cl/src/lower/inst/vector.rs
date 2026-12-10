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
        builder.ins().splat(ty, scalar)
    }

    pub(super) fn emit_extract_lane(&mut self, builder: &mut FunctionBuilder, vec: mir::Value, lane: u8, result_ty: &Option<mir::Ty>) -> ClifValue {
        let v = self.operand(builder, vec);
        // The lane result must be a scalar Clif type; keep the validity
        // check even though `extractlane` derives its type from `v`.
        clif_ty(result_ty.as_ref().expect("extractlane needs a result type")).expect("extractlane result is a scalar");
        builder.ins().extractlane(v, lane)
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
        let _ = result_ty;
        let a = self.operand(builder, lhs);
        let b = rhs.map(|v| self.operand(builder, v));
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
