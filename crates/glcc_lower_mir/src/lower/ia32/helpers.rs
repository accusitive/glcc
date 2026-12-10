//! Shared MIR-building helpers for the x86 intrinsic lowering.

use super::super::*;

/// One plain (untied, unnamed) inline-asm operand.
pub(super) fn asm_operand(value: mir::Value, constraint: &str, ty: mir::Ty) -> mir::AsmOperand {
    mir::AsmOperand {
        value,
        constraint: constraint.into(),
        ty,
        tie: None,
        name: None,
    }
}

impl<'s, 'i> Lowerer<'s, 'i> {
    /// Emit one inline-asm block with `outputs` output operands
    /// followed by input operands.
    pub(crate) fn asm(&self, func: &mut mir::Function, frame: &mut Frame, template: &str, outputs: u32, operands: Vec<mir::AsmOperand>, volatile: bool) {
        self.asm_with_clobbers(func, frame, template, outputs, operands, &[], volatile);
    }

    /// [`Self::asm`] with a clobber list: registers named here are
    /// reserved with the register allocator, so a literal `%%xmmN`
    /// scratch in the template cannot hold a live value.
    pub(crate) fn asm_with_clobbers(
        &self,
        func: &mut mir::Function,
        frame: &mut Frame,
        template: &str,
        outputs: u32,
        operands: Vec<mir::AsmOperand>,
        clobbers: &[&str],
        volatile: bool,
    ) {
        self.emit_unit(
            func,
            frame,
            mir::InstKind::InlineAsm {
                block: Box::new(mir::AsmBlock {
                    template: template.into(),
                    operands,
                    outputs,
                    clobbers: clobbers.iter().map(|c| c.to_string()).collect(),
                    labels: vec![],
                    is_volatile: volatile,
                    is_basic: false,
                }),
            },
        );
    }

    /// Run an asm template whose result lands in `rax` (the `=a`
    /// output operand, then `extra_outputs`, then `inputs`) and load
    /// it back: the `rdtsc` family writes `edx:eax`, and writing
    /// `eax` zero-extends `rax` on x86-64, so one 64-bit output
    /// carries the full result.
    /// One lane-wise float operation for the scalar-tail builtins.
    pub(crate) fn float_lane_bin(&self, func: &mut mir::Function, frame: &mut Frame, op: fe::check::SsOp, a: mir::Value, b: mir::Value, elem: &mir::Ty) -> mir::Value {
        use fe::check::SsOp;
        match op {
            SsOp::Add => self.emit(func, frame, mir::InstKind::FAdd(a, b), elem.clone()),
            SsOp::Sub => self.emit(func, frame, mir::InstKind::FSub(a, b), elem.clone()),
            SsOp::Mul => self.emit(func, frame, mir::InstKind::FMul(a, b), elem.clone()),
            SsOp::Div => self.emit(func, frame, mir::InstKind::FDiv(a, b), elem.clone()),
            // minss/maxss (and their SD spellings) return the second
            // operand when the first is NaN.
            SsOp::Min | SsOp::Max => {
                let pred = if matches!(op, SsOp::Min) { mir::FcmpPred::Lt } else { mir::FcmpPred::Gt };
                let test = self.emit(func, frame, mir::InstKind::Fcmp { pred, lhs: a, rhs: b }, mir::Ty::Bool);
                self.emit(
                    func,
                    frame,
                    mir::InstKind::Select {
                        cond: test,
                        then_val: a,
                        else_val: b,
                    },
                    elem.clone(),
                )
            }
        }
    }

    /// Build the lane mask of an SSE compare predicate (the `n*` forms
    /// OR in the unordered mask).
    pub(crate) fn float_mask(&self, func: &mut mir::Function, frame: &mut Frame, pred: fe::check::CmpPred, a: mir::Value, b: mir::Value, mask_ty: &mir::Ty) -> mir::Value {
        use fe::check::CmpPred;
        let fcmp = |pred: mir::FcmpPred, func: &mut mir::Function, frame: &mut Frame| self.emit(func, frame, mir::InstKind::Fcmp { pred, lhs: a, rhs: b }, mask_ty.clone());
        match pred {
            CmpPred::Eq => fcmp(mir::FcmpPred::Eq, func, frame),
            CmpPred::Lt => fcmp(mir::FcmpPred::Lt, func, frame),
            CmpPred::Le => fcmp(mir::FcmpPred::Le, func, frame),
            CmpPred::Gt => fcmp(mir::FcmpPred::Gt, func, frame),
            CmpPred::Ge => fcmp(mir::FcmpPred::Ge, func, frame),
            CmpPred::Neq => fcmp(mir::FcmpPred::Ne, func, frame),
            CmpPred::Nlt => {
                let ge = fcmp(mir::FcmpPred::Ge, func, frame);
                let uno = fcmp(mir::FcmpPred::Uno, func, frame);
                self.emit(func, frame, mir::InstKind::Or(ge, uno), mask_ty.clone())
            }
            CmpPred::Nle => {
                let gt = fcmp(mir::FcmpPred::Gt, func, frame);
                let uno = fcmp(mir::FcmpPred::Uno, func, frame);
                self.emit(func, frame, mir::InstKind::Or(gt, uno), mask_ty.clone())
            }
            CmpPred::Ngt => {
                let le = fcmp(mir::FcmpPred::Le, func, frame);
                let uno = fcmp(mir::FcmpPred::Uno, func, frame);
                self.emit(func, frame, mir::InstKind::Or(le, uno), mask_ty.clone())
            }
            CmpPred::Nge => {
                let lt = fcmp(mir::FcmpPred::Lt, func, frame);
                let uno = fcmp(mir::FcmpPred::Uno, func, frame);
                self.emit(func, frame, mir::InstKind::Or(lt, uno), mask_ty.clone())
            }
            CmpPred::Ord => fcmp(mir::FcmpPred::Ord, func, frame),
            CmpPred::Unord => fcmp(mir::FcmpPred::Uno, func, frame),
        }
    }

    /// An all-zero vector value of `ty` (first-class vector only).
    pub(crate) fn expr_zero(&self, func: &mut mir::Function, frame: &mut Frame, ty: &mir::Ty) -> mir::Value {
        let elem = match ty {
            mir::Ty::Vector { elem, .. } => (**elem).clone(),
            _ => unreachable!("vector zero"),
        };
        let zero = if matches!(elem, mir::Ty::Float(_)) {
            func.push_const(mir::Const::Float { kind: float_kind(&elem), bits: 0 })
        } else {
            self.iconst(func, int_bits(&elem), 0)
        };
        self.emit(func, frame, mir::InstKind::Splat(zero), ty.clone())
    }

    /// Round-to-nearest packed float→int through the instruction (MIR
    /// has no rounding conversion): one asm stub per site.
    pub(crate) fn round_cvt_packed(
        &self,
        func: &mut mir::Function,
        frame: &mut Frame,
        mnemonic: &str,
        in_fe_ty: &fe::parse::Ty,
        a: mir::Value,
        fe_ty: &fe::parse::Ty,
    ) -> mir::Value {
        let a_slot = self.alloca(func, frame, lower_ty(in_fe_ty, self.sema, self.interner));
        self.store(func, frame, a_slot, a, false);
        let out_slot = self.alloca(func, frame, mir::Ty::int(128));
        self.asm_with_clobbers(
            func,
            frame,
            &format!("movups %1, %%xmm0\n\t{mnemonic} %%xmm0, %%xmm0\n\tmovups %%xmm0, %0"),
            1,
            vec![asm_operand(out_slot, "=m", mir::Ty::int(128)), asm_operand(a_slot, "m", mir::Ty::int(128))],
            &["xmm0"],
            true,
        );
        let r = self.load(func, frame, out_slot, lower_ty(fe_ty, self.sema, self.interner), false);
        self.convert(func, frame, r, fe_ty, fe_ty)
    }

    /// A 16-byte vector with one lane replaced, by immediate index.
    pub(crate) fn vec_replace_lane_gen(&self, func: &mut mir::Function, frame: &mut Frame, v: mir::Value, lane: u8, new: mir::Value, fe_ty: &fe::parse::Ty) -> mir::Value {
        let vec_ty = lower_ty(fe_ty, self.sema, self.interner);
        let (_, lanes) = vec_ty.as_vector().expect("vector replace lane");
        let elem_size = vec_ty.size_bytes() / lanes as u64;
        let elem = match &vec_ty {
            mir::Ty::Vector { elem, .. } => (**elem).clone(),
            _ => unreachable!("vector replace lane"),
        };
        let slot = self.alloca(func, frame, vec_ty.clone());
        self.store(func, frame, slot, v, false);
        let idx = self.iconst(func, 64, i128::from(lane));
        let addr = self.scaled_index_addr(func, frame, slot, idx, &fe::parse::Ty::LongLong, elem_size, elem).0;
        self.store(func, frame, addr, new, false);
        self.load(func, frame, slot, vec_ty, false)
    }

    /// A 16-byte vector with lane 0 replaced: copy through a scratch
    /// slot, store the new lane over offset 0, reload.
    pub(crate) fn vec_replace_lane0(&self, func: &mut mir::Function, frame: &mut Frame, v: mir::Value, lane0: mir::Value, fe_ty: &fe::parse::Ty) -> mir::Value {
        let vec_ty = lower_ty(fe_ty, self.sema, self.interner);
        let elem_size = vec_ty.size_bytes() / vec_ty.as_vector().map(|(_, lanes)| lanes).unwrap_or(1) as u64;
        let slot = self.alloca(func, frame, vec_ty.clone());
        self.store(func, frame, slot, v, false);
        let zero = self.iconst(func, 64, 0);
        let addr = self.scaled_index_addr(func, frame, slot, zero, &fe::parse::Ty::LongLong, elem_size, mir::Ty::int(32)).0;
        self.store(func, frame, addr, lane0, false);
        self.load(func, frame, slot, vec_ty, false)
    }

    pub(crate) fn asm_result_in_rax(
        &self,
        func: &mut mir::Function,
        frame: &mut Frame,
        template: &str,
        extra_outputs: Vec<mir::AsmOperand>,
        inputs: Vec<mir::AsmOperand>,
    ) -> mir::Value {
        self.asm_result_in_rax_with_clobbers(func, frame, template, extra_outputs, inputs, &[])
    }

    /// [`Self::asm_result_in_rax`] with a clobber list (see
    /// [`Self::asm_with_clobbers`]).
    pub(crate) fn asm_result_in_rax_with_clobbers(
        &self,
        func: &mut mir::Function,
        frame: &mut Frame,
        template: &str,
        extra_outputs: Vec<mir::AsmOperand>,
        inputs: Vec<mir::AsmOperand>,
        clobbers: &[&str],
    ) -> mir::Value {
        let slot = self.alloca(func, frame, mir::Ty::int(64));
        let outputs = 1 + extra_outputs.len() as u32;
        let mut operands = vec![asm_operand(slot, "=a", mir::Ty::int(64))];
        operands.extend(extra_outputs);
        operands.extend(inputs);
        self.asm_with_clobbers(func, frame, template, outputs, operands, clobbers, true);
        self.load(func, frame, slot, mir::Ty::int(64), false)
    }

    /// One 32-bit half of a 64-bit MIR value: low when `high` is
    /// false, the `LShr`-by-32 half otherwise.
    pub(crate) fn half(&self, func: &mut mir::Function, frame: &mut Frame, v: mir::Value, high: bool) -> mir::Value {
        if !high {
            return self.emit(func, frame, mir::InstKind::Trunc(v), mir::Ty::int(32));
        }
        let shift = self.iconst(func, 64, 32);
        let hi = self.emit(func, frame, mir::InstKind::LShr(v, shift), mir::Ty::int(64));
        self.emit(func, frame, mir::InstKind::Trunc(hi), mir::Ty::int(32))
    }

    /// Reassemble two 32-bit halves into a 64-bit MIR value (the
    /// inverse of [`Self::half`]).
    pub(crate) fn join_halves(&self, func: &mut mir::Function, frame: &mut Frame, lo: mir::Value, hi: mir::Value) -> mir::Value {
        let image = mir::Ty::int(64);
        let wide_lo = self.emit(func, frame, mir::InstKind::Zext(lo), image.clone());
        let wide_hi = self.emit(func, frame, mir::InstKind::Zext(hi), image.clone());
        let shift = self.iconst(func, 64, 32);
        let shifted = self.emit(func, frame, mir::InstKind::Shl(wide_hi, shift), image.clone());
        self.emit(func, frame, mir::InstKind::Or(wide_lo, shifted), image)
    }

    /// The FE type matching a u32/u64 builtin width: the `eflags` and
    /// SSP reads convert to their declared result type.
    pub(crate) fn args_ty_of_width(&self, width: u8) -> fe::parse::Ty {
        if width == 4 { fe::parse::Ty::UnsignedInt } else { fe::parse::Ty::UnsignedLongLong }
    }

    /// `min(a, b)` over unsigned MIR integers.
    pub(crate) fn select_min(&self, func: &mut mir::Function, frame: &mut Frame, a: mir::Value, b: mir::Value, ty: mir::Ty) -> mir::Value {
        let cond = self.emit(
            func,
            frame,
            mir::InstKind::Icmp {
                pred: mir::IcmpPred::Ult,
                lhs: a,
                rhs: b,
            },
            mir::Ty::Bool,
        );
        self.emit(func, frame, mir::InstKind::Select { cond, then_val: a, else_val: b }, ty)
    }

    // ---- SSE2 128-bit integer lanes ----

    /// Widen a lane scalar to 64 bits. Vectors are unsigned bit
    /// containers, so the signedness is the operation's, not the
    /// lane's.
    pub(crate) fn lane_widen(&self, func: &mut mir::Function, frame: &mut Frame, v: mir::Value, signed: bool) -> mir::Value {
        let kind = if signed { mir::InstKind::Sext(v) } else { mir::InstKind::Zext(v) };
        self.emit(func, frame, kind, mir::Ty::int(64))
    }

    /// Store one widened lane of a 16-byte vector, truncating back to
    /// the element width first.
    pub(crate) fn vec128_store_lane(&self, func: &mut mir::Function, frame: &mut Frame, slot: mir::Value, lane: u32, v: mir::Value, elem: &mir::Ty) {
        let v = self.emit(func, frame, mir::InstKind::Trunc(v), elem.clone());
        let idx = self.iconst(func, 64, i128::from(lane));
        let addr = self.scaled_index_addr(func, frame, slot, idx, &fe::parse::Ty::LongLong, elem.size_bytes(), elem.clone()).0;
        self.store(func, frame, addr, v, false);
    }

    /// The element MIR type and lane count of a vector result (any GNU
    /// shape; 8-byte shapes bit-pun to an integer image).
    pub(crate) fn vec128_result(&self, fe_ty: &fe::parse::Ty) -> (mir::Ty, mir::Ty, u32) {
        let shape = self.vector_shape(fe_ty);
        (lower_ty(fe_ty, self.sema, self.interner), shape.elem_mir, shape.lanes)
    }

    /// A vector operand staged through a scratch slot: the value, the
    /// slot, and whether it is a first-class MIR vector (lane reads
    /// take `ExtractLane`) or a bit-punned image (byte-indexed loads).
    pub(crate) fn vec_stage(&self, func: &mut mir::Function, frame: &mut Frame, v: mir::Value, fe_ty: &fe::parse::Ty) -> (mir::Value, mir::Value, bool) {
        let vec_ty = lower_ty(fe_ty, self.sema, self.interner);
        let first_class = vec_ty.as_vector().is_some();
        let slot = self.alloca(func, frame, vec_ty);
        self.store(func, frame, slot, v, false);
        (v, slot, first_class)
    }

    /// Lane `lane` of a staged vector operand.
    pub(crate) fn vec_lane(&self, func: &mut mir::Function, frame: &mut Frame, v: mir::Value, slot: mir::Value, first_class: bool, lane: u32, elem: &mir::Ty) -> mir::Value {
        if first_class {
            return self.emit(func, frame, mir::InstKind::ExtractLane { vec: v, lane: lane as u8 }, elem.clone());
        }
        let idx = self.iconst(func, 64, i128::from(lane));
        let addr = self.scaled_index_addr(func, frame, slot, idx, &fe::parse::Ty::LongLong, elem.size_bytes(), elem.clone()).0;
        self.load(func, frame, addr, elem.clone(), false)
    }

    /// Per-lane binary map over two integer vectors of the result's
    /// shape.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn vec128_bin_map(
        &self,
        func: &mut mir::Function,
        frame: &mut Frame,
        a: mir::Value,
        b: mir::Value,
        signed: bool,
        fe_ty: &fe::parse::Ty,
        f: &mut dyn FnMut(&mut mir::Function, &mut Frame, mir::Value, mir::Value) -> mir::Value,
    ) -> mir::Value {
        let (vec_ty, elem, lanes) = self.vec128_result(fe_ty);
        let (a, a_slot, a_class) = self.vec_stage(func, frame, a, fe_ty);
        let (b, b_slot, b_class) = self.vec_stage(func, frame, b, fe_ty);
        let slot = self.alloca(func, frame, vec_ty);
        for lane in 0..lanes {
            let x = self.vec_lane(func, frame, a, a_slot, a_class, lane, &elem);
            let y = self.vec_lane(func, frame, b, b_slot, b_class, lane, &elem);
            let x = self.lane_widen(func, frame, x, signed);
            let y = self.lane_widen(func, frame, y, signed);
            let r = f(func, frame, x, y);
            self.vec128_store_lane(func, frame, slot, lane, r, &elem);
        }
        self.load(func, frame, slot, lower_ty(fe_ty, self.sema, self.interner), false)
    }

    /// Clamp a widened lane to the signed or unsigned `bits`-wide
    /// range (the saturating pack/add/sub semantics).
    pub(crate) fn lane_clamp(&self, func: &mut mir::Function, frame: &mut Frame, v: mir::Value, bits: u32, signed: bool) -> mir::Value {
        let (min, max) = if signed {
            (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1)
        } else {
            (0, (1i128 << bits) - 1)
        };
        let lo = self.iconst(func, 64, min);
        let hi = self.iconst(func, 64, max);
        let below = self.emit(
            func,
            frame,
            mir::InstKind::Icmp {
                pred: mir::IcmpPred::Slt,
                lhs: v,
                rhs: lo,
            },
            mir::Ty::Bool,
        );
        let v = self.emit(
            func,
            frame,
            mir::InstKind::Select {
                cond: below,
                then_val: lo,
                else_val: v,
            },
            mir::Ty::int(64),
        );
        let above = self.emit(
            func,
            frame,
            mir::InstKind::Icmp {
                pred: mir::IcmpPred::Sgt,
                lhs: v,
                rhs: hi,
            },
            mir::Ty::Bool,
        );
        self.emit(
            func,
            frame,
            mir::InstKind::Select {
                cond: above,
                then_val: hi,
                else_val: v,
            },
            mir::Ty::int(64),
        )
    }
}

/// The MIR float lane type of an SSE packed shape: `ps` spellings
/// carry `f32` lanes, `pd` spellings `f64`.
pub(super) fn packed_float_ty(ps: bool) -> mir::Ty {
    if ps { mir::Ty::Float(mir::FloatKind::F32) } else { mir::Ty::Float(mir::FloatKind::F64) }
}
