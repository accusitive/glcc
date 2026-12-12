use smallvec::SmallVec;

use super::*;

use fe::check::{ComplexKind, ScalarKind, VaKind};

impl<'s, 'i> Lowerer<'s, 'i> {
    /// The module extern for `name`, declaring it on first use so a
    /// source declaration of the same function is reused instead of
    /// declared twice.
    pub(crate) fn extern_fn(&self, module: &mut mir::ModuleBuilder, name: &str, params: Vec<mir::Ty>, ret: mir::Ty) -> mir::Extern {
        for (id, ext) in module.module.externs.iter_enumerated() {
            if ext.name == name {
                return id;
            }
        }
        module.module.push_extern(
            name,
            mir::Signature {
                params,
                ret,
                variadic: false,
                sret: false,
            },
        )
    }

    /// Which `va_*` builtin a call target names, if any.
    pub(crate) fn va_builtin(&self, id: fe::sema::DeclId) -> Option<VaKind> {
        let binding = &self.sema.decls[id.0 as usize];
        if !matches!(binding.kind, fe::sema::BindingKind::Func) {
            return None;
        }
        let name = binding.name.and_then(|n| self.interner.resolve(n))?;
        if self.sema.lang.builtin_disabled(name) {
            return None;
        }
        match fe::check::builtin_class(name)? {
            fe::check::BuiltinClass::Va(kind) => Some(kind),
            _ => None,
        }
    }

    /// Which single-instruction builtin a call target names, if any:
    /// bit counts, byte swaps, float rounding, traps, and fences. These
    /// have no library symbol behind them, so they lower inline like
    /// the legacy backend instead of calling out.
    pub(crate) fn scalar_builtin(&self, id: fe::sema::DeclId) -> Option<ScalarKind> {
        let binding = &self.sema.decls[id.0 as usize];
        if !matches!(binding.kind, fe::sema::BindingKind::Func) {
            return None;
        }
        let name = binding.name.and_then(|n| self.interner.resolve(n))?;
        if self.sema.lang.builtin_disabled(name) {
            return None;
        }
        let spec = fe::check::builtin_spec(name)?;
        let arity = match binding.ty.unqualified() {
            fe::parse::Ty::Func { params, .. } => Some(params.len()),
            _ => None,
        };
        if !spec.guard.allows(self.sema.lang.prism, arity) {
            return None;
        }
        match spec.class {
            fe::check::BuiltinClass::Scalar(kind) => Some(kind),
            // The checker turns a direct bswap call into its own node;
            // the spelling is still a scalar byte swap here.
            fe::check::BuiltinClass::Bswap { .. } => Some(ScalarKind::Bswap),
            _ => None,
        }
    }

    /// prism (`-fprism`) vector builtins declared by `prism.h`:
    /// per-width splats, lane-wise min/max/abs, and the matrix-vector
    /// product. All expand to MIR operations (dots are `FMul`/`FAdd`
    /// trees the shader backends fuse into `dp4`). Returns `None` for
    /// any other name so ordinary builtins and calls proceed.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_prism_builtin(
        &self,
        module: &mut mir::ModuleBuilder,
        func: &mut mir::Function,
        frame: &mut Frame,
        funcs: &HashMap<fe::sema::DeclId, mir::Func>,
        externs: &HashMap<fe::sema::DeclId, mir::Extern>,
        globals: &HashMap<fe::sema::DeclId, mir::Global>,
        id: fe::sema::DeclId,
        args: &[fe::check::CheckedExpr],
        mir_ty: &mir::Ty,
    ) -> Option<mir::Value> {
        let binding = &self.sema.decls[id.0 as usize];
        if !matches!(binding.kind, fe::sema::BindingKind::Func) || binding.defined {
            // A user definition of the name stays a normal call.
            return None;
        }
        let name = binding.name.and_then(|n| self.interner.resolve(n))?;
        let fe::check::BuiltinClass::Prism(kind) = fe::check::builtin_spec(name)?.class else {
            return None;
        };
        match kind {
            fe::check::PrismKind::Splat => {
                let [arg] = args else { return None };
                let scalar = self.expr_value(module, func, frame, funcs, externs, globals, arg);
                Some(self.emit(func, frame, mir::InstKind::Splat(scalar), mir_ty.clone()))
            }
            fe::check::PrismKind::Min | fe::check::PrismKind::Max => {
                let [a, b] = args else { return None };
                let a = self.expr_value(module, func, frame, funcs, externs, globals, a);
                let b = self.expr_value(module, func, frame, funcs, externs, globals, b);
                let kind = if matches!(kind, fe::check::PrismKind::Min) {
                    mir::InstKind::Min { a, b }
                } else {
                    mir::InstKind::Max { a, b }
                };
                Some(self.emit(func, frame, kind, mir_ty.clone()))
            }
            fe::check::PrismKind::Abs => {
                // `max(v, -v)` clears the sign per lane (a select would
                // keep `-0.0`, like the scalar `fabs` expansion).
                let [arg] = args else { return None };
                let v = self.expr_value(module, func, frame, funcs, externs, globals, arg);
                let neg = self.emit(func, frame, mir::InstKind::FNeg(v), mir_ty.clone());
                Some(self.emit(func, frame, mir::InstKind::Max { a: v, b: neg }, mir_ty.clone()))
            }
            fe::check::PrismKind::Mul4x4 => {
                let [m, v] = args else { return None };
                let m_val = self.expr_value(module, func, frame, funcs, externs, globals, m);
                let v_val = self.expr_value(module, func, frame, funcs, externs, globals, v);
                let f32_ty = mir::Ty::Float(mir::FloatKind::F32);
                let v4 = mir::Ty::vector_shape(f32_ty.clone(), 4);
                // One dot per column, then the four scalars compose
                // through splats and shuffles.
                let mut dots = Vec::new();
                for column in 0..4u32 {
                    let col = self.emit(func, frame, mir::InstKind::ExtractValue { agg: m_val, index: column }, v4.clone());
                    let mut sum = None;
                    for lane in 0..4u8 {
                        let a = self.emit(func, frame, mir::InstKind::ExtractLane { vec: col, lane }, f32_ty.clone());
                        let b = self.emit(func, frame, mir::InstKind::ExtractLane { vec: v_val, lane }, f32_ty.clone());
                        let product = self.emit(func, frame, mir::InstKind::FMul(a, b), f32_ty.clone());
                        sum = Some(match sum {
                            None => product,
                            Some(partial) => self.emit(func, frame, mir::InstKind::FAdd(partial, product), f32_ty.clone()),
                        });
                    }
                    dots.push(sum.expect("four lanes produce a dot"));
                }
                let splats: Vec<mir::Value> = dots.into_iter().map(|d| self.emit(func, frame, mir::InstKind::Splat(d), v4.clone())).collect();
                let xy = self.emit(
                    func,
                    frame,
                    mir::InstKind::ShuffleVector {
                        lhs: splats[0],
                        rhs: splats[1],
                        lanes: SmallVec::from_slice(&[0, 5]),
                    },
                    mir::Ty::vector_shape(f32_ty.clone(), 2),
                );
                let xyz = self.emit(
                    func,
                    frame,
                    mir::InstKind::ShuffleVector {
                        lhs: xy,
                        rhs: splats[2],
                        lanes: SmallVec::from_slice(&[0, 1, 4]),
                    },
                    mir::Ty::vector_shape(f32_ty.clone(), 3),
                );
                Some(self.emit(
                    func,
                    frame,
                    mir::InstKind::ShuffleVector {
                        lhs: xyz,
                        rhs: splats[3],
                        lanes: SmallVec::from_slice(&[0, 1, 2, 4]),
                    },
                    mir_ty.clone(),
                ))
            }
        }
    }

    /// A NaN/infinity builtin call target folded to a constant of
    /// the result type, or `None`. Covers every spelling the parser
    /// declares (`nanf`/`nan`/`nanl`, `inff`/`inf`/`infl`,
    /// `huge_valf`/`huge_val`/`huge_vall`).
    pub(crate) fn fp_const_builtin(&self, id: fe::sema::DeclId, mir_ty: &mir::Ty, func: &mut mir::Function) -> Option<mir::Value> {
        let binding = &self.sema.decls[id.0 as usize];
        if !matches!(binding.kind, fe::sema::BindingKind::Func) {
            return None;
        }
        let name = binding.name.and_then(|n| self.interner.resolve(n))?;
        let fe::check::BuiltinClass::FpConst(kind) = fe::check::builtin_spec(name)?.class else {
            return None;
        };
        let nan = matches!(kind, fe::check::FpConstKind::Nan);
        let mir::Ty::Float(kind) = mir_ty else {
            return None;
        };
        let bits = match kind {
            mir::FloatKind::F16 => u128::from(if nan { 0x7e00u16 } else { 0x7c00u16 }),
            mir::FloatKind::F32 => u128::from(if nan { 0x7fc00000u32 } else { 0x7f800000u32 }),
            mir::FloatKind::F64 => u128::from(if nan { 0x7ff8000000000000u64 } else { 0x7ff0000000000000u64 }),
            mir::FloatKind::F80 | mir::FloatKind::F128 => {
                let ld = if matches!(kind, mir::FloatKind::F80) {
                    fe::target::LongDoubleKind::F80
                } else {
                    fe::target::LongDoubleKind::F128
                };
                let value = if nan {
                    fe::eval::FloatValue::long_double_nan_in(ld)
                } else {
                    fe::eval::FloatValue::long_double_infinity_in(ld)
                };
                float_bits(value, mir_ty)
            }
        };
        Some(func.push_const(mir::Const::Float { kind: *kind, bits }))
    }

    /// Lower a single-instruction builtin call: evaluate the operand,
    /// apply the operation at the operand width, and convert to the
    /// declared result width (64-bit counts narrow to `int`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_scalar_builtin(
        &self,
        module: &mut mir::ModuleBuilder,
        func: &mut mir::Function,
        frame: &mut Frame,
        funcs: &HashMap<fe::sema::DeclId, mir::Func>,
        externs: &HashMap<fe::sema::DeclId, mir::Extern>,
        globals: &HashMap<fe::sema::DeclId, mir::Global>,
        builtin: ScalarKind,
        args: &[fe::check::CheckedExpr],
        fe_ty: &fe::parse::Ty,
        _mir_ty: &mir::Ty,
    ) -> mir::Value {
        // `trap` terminates the block, so materialize the dummy result
        // first: anything appended after a terminator panics.
        if matches!(builtin, ScalarKind::Trap) {
            let dummy = self.iconst(func, 32, 0);
            self.terminate(func, frame, mir::Terminator::Unreachable);
            return dummy;
        }
        if matches!(builtin, ScalarKind::Sync) {
            let _ = self.expr_values(module, func, frame, funcs, externs, globals, args);
            self.emit_unit(func, frame, mir::InstKind::AtomicFence);
            return self.iconst(func, 32, 0);
        }
        // `abs(x)` / `fabs(x)`: the magnitude with a single evaluation.
        // Floats clear the sign bit (a select would keep `-0.0`);
        // integers are `x < 0 ? -x : x`, where the negative extreme
        // wraps, like the machine sequence GCC emits.
        if matches!(builtin, ScalarKind::Abs) {
            let arg = &args[0];
            let operand_mir = lower_ty(&arg.ty, self.sema, self.interner);
            let value = self.expr_value(module, func, frame, funcs, externs, globals, arg);
            if let mir::Ty::Float(_) = operand_mir {
                let out = self.float_magnitude(func, frame, value, &operand_mir);
                return self.convert(func, frame, out, &arg.ty, fe_ty);
            }
            let bits = int_bits(&operand_mir);
            let zero = self.iconst(func, bits, 0);
            let neg = self.emit(func, frame, mir::InstKind::Neg(value), operand_mir.clone());
            let is_neg = self.emit(
                func,
                frame,
                mir::InstKind::Icmp {
                    pred: mir::IcmpPred::Slt,
                    lhs: value,
                    rhs: zero,
                },
                mir::Ty::Bool,
            );
            let raw = self.emit(
                func,
                frame,
                mir::InstKind::Select {
                    cond: is_neg,
                    then_val: neg,
                    else_val: value,
                },
                operand_mir.clone(),
            );
            return self.convert(func, frame, raw, &arg.ty, fe_ty);
        }
        // `clrsb(x)`: leading redundant sign bits. `x ^ (x >> w-1)` is
        // `x` for a non-negative operand and `~x` for a negative one
        // (the shift is arithmetic), so `clz` of it counts the sign
        // extension; `clz(0) == w` makes a zero operand count `w - 1`.
        if matches!(builtin, ScalarKind::Clrsb) {
            let arg = &args[0];
            let operand_mir = lower_ty(&arg.ty, self.sema, self.interner);
            let value = self.expr_value(module, func, frame, funcs, externs, globals, arg);
            let bits = (operand_mir.size_bytes() * 8) as u32;
            let shift = self.iconst(func, bits, (bits - 1) as i128);
            let sign = self.emit(func, frame, mir::InstKind::AShr(value, shift), operand_mir.clone());
            let folded = self.emit(func, frame, mir::InstKind::Xor(value, sign), operand_mir.clone());
            let leading = self.emit(func, frame, mir::InstKind::Clz(folded), operand_mir.clone());
            let one = self.iconst(func, bits, 1);
            let raw = self.emit(func, frame, mir::InstKind::Sub(leading, one), operand_mir.clone());
            return self.convert(func, frame, raw, &arg.ty, fe_ty);
        }
        // `ffs(x)`: one plus the least-significant set bit, or zero.
        if matches!(builtin, ScalarKind::Ffs) {
            let arg = &args[0];
            let operand_mir = lower_ty(&arg.ty, self.sema, self.interner);
            let value = self.expr_value(module, func, frame, funcs, externs, globals, arg);
            let bits = (operand_mir.size_bytes() * 8) as u32;
            let ctz = self.emit(func, frame, mir::InstKind::Ctz(value), operand_mir.clone());
            let zero = self.iconst(func, bits, 0);
            let one = self.iconst(func, bits, 1);
            let is_zero = self.emit(
                func,
                frame,
                mir::InstKind::Icmp {
                    pred: mir::IcmpPred::Eq,
                    lhs: value,
                    rhs: zero,
                },
                mir::Ty::Bool,
            );
            let plus_one = self.emit(func, frame, mir::InstKind::Add(ctz, one), operand_mir.clone());
            let raw = self.emit(
                func,
                frame,
                mir::InstKind::Select {
                    cond: is_zero,
                    then_val: zero,
                    else_val: plus_one,
                },
                operand_mir.clone(),
            );
            return self.convert(func, frame, raw, &arg.ty, fe_ty);
        }
        // `parity(x)`: `int` 0/1 of the low bit of the popcount.
        if matches!(builtin, ScalarKind::Parity) {
            let arg = &args[0];
            let operand_mir = lower_ty(&arg.ty, self.sema, self.interner);
            let value = self.expr_value(module, func, frame, funcs, externs, globals, arg);
            let bits = (operand_mir.size_bytes() * 8) as u32;
            let count = self.emit(func, frame, mir::InstKind::Popcnt(value), operand_mir.clone());
            let one = self.iconst(func, bits, 1);
            let raw = self.emit(func, frame, mir::InstKind::And(count, one), operand_mir.clone());
            return self.convert(func, frame, raw, &arg.ty, fe_ty);
        }
        // `copysign(x, y)`: x's magnitude with y's sign bit. Bit-level:
        // `(bits_x ^ (bits_x & mask)) | (bits_y & mask)` where the mask
        // is the top bit of the integer form (bit 79 for x87 long
        // doubles, whose register form keeps the 80-bit pattern padded
        // to 128 bits).
        if matches!(builtin, ScalarKind::Copysign) {
            let (x, y) = (&args[0], &args[1]);
            let operand_mir = lower_ty(&x.ty, self.sema, self.interner);
            let (int_ty, top) = float_int_form(&operand_mir);
            let bits = int_bits(&int_ty);
            let xv = self.expr_value(module, func, frame, funcs, externs, globals, x);
            let yv = self.expr_value(module, func, frame, funcs, externs, globals, y);
            let xb = self.emit(func, frame, mir::InstKind::Bitcast(xv), int_ty.clone());
            let yb = self.emit(func, frame, mir::InstKind::Bitcast(yv), int_ty.clone());
            let one = self.iconst(func, bits, 1);
            let shift = self.iconst(func, bits, i128::from(top));
            let mask = self.emit(func, frame, mir::InstKind::Shl(one, shift), int_ty.clone());
            let x_sign = self.emit(func, frame, mir::InstKind::And(xb, mask), int_ty.clone());
            let cleared = self.emit(func, frame, mir::InstKind::Xor(xb, x_sign), int_ty.clone());
            let y_sign = self.emit(func, frame, mir::InstKind::And(yb, mask), int_ty.clone());
            let combined = self.emit(func, frame, mir::InstKind::Or(cleared, y_sign), int_ty.clone());
            let raw = self.emit(func, frame, mir::InstKind::Bitcast(combined), operand_mir.clone());
            return self.convert(func, frame, raw, &x.ty, fe_ty);
        }
        // prism (`-fprism`): `min`/`max` are lane-wise MIR operations
        // (the checker's prototype validates the float shape).
        if matches!(builtin, ScalarKind::Min | ScalarKind::Max) {
            let lhs = &args[0];
            let rhs = &args[1];
            let operand_mir = lower_ty(&lhs.ty, self.sema, self.interner);
            let a = self.expr_value(module, func, frame, funcs, externs, globals, lhs);
            let b = self.expr_value(module, func, frame, funcs, externs, globals, rhs);
            let kind = if matches!(builtin, ScalarKind::Min) {
                mir::InstKind::Min { a, b }
            } else {
                mir::InstKind::Max { a, b }
            };
            let raw = self.emit(func, frame, kind, operand_mir);
            return self.convert(func, frame, raw, &lhs.ty, fe_ty);
        }
        if matches!(builtin, ScalarKind::Sqrt) {
            let arg = &args[0];
            let operand_mir = lower_ty(&arg.ty, self.sema, self.interner);
            let value = self.expr_value(module, func, frame, funcs, externs, globals, arg);
            let raw = self.emit(func, frame, mir::InstKind::Sqrt(value), operand_mir);
            return self.convert(func, frame, raw, &arg.ty, fe_ty);
        }
        let arg = &args[0];
        let operand_mir = lower_ty(&arg.ty, self.sema, self.interner);
        let value = self.expr_value(module, func, frame, funcs, externs, globals, arg);
        let kind = match builtin {
            ScalarKind::Clz => mir::InstKind::Clz(value),
            ScalarKind::Ctz => mir::InstKind::Ctz(value),
            ScalarKind::Popcnt => mir::InstKind::Popcnt(value),
            ScalarKind::Bswap => mir::InstKind::Bswap(value),
            ScalarKind::Ceil => mir::InstKind::Ceil(value),
            ScalarKind::Floor => mir::InstKind::Floor(value),
            ScalarKind::Trap
            | ScalarKind::Sync
            | ScalarKind::Abs
            | ScalarKind::Clrsb
            | ScalarKind::Ffs
            | ScalarKind::Parity
            | ScalarKind::Copysign
            | ScalarKind::Min
            | ScalarKind::Max
            | ScalarKind::Sqrt => {
                unreachable!("handled above")
            }
        };
        let raw = self.emit(func, frame, kind, operand_mir.clone());
        self.convert(func, frame, raw, &arg.ty, fe_ty)
    }

    /// Which complex accessor `id` names, if any: the real part,
    /// imaginary part, conjugate, or magnitude getters (plain, `f`/`l`
    /// suffixed, and `__builtin_` spellings).
    pub(crate) fn complex_builtin(&self, id: fe::sema::DeclId) -> Option<ComplexKind> {
        let binding = &self.sema.decls[id.0 as usize];
        if !matches!(binding.kind, fe::sema::BindingKind::Func) {
            return None;
        }
        let name = binding.name.and_then(|n| self.interner.resolve(n))?;
        if self.sema.lang.builtin_disabled(name) {
            return None;
        }
        let fe::check::BuiltinClass::Complex(kind) = fe::check::builtin_spec(name)?.class else {
            return None;
        };
        Some(kind)
    }

    /// Lower a complex accessor call directly off the components, or
    /// `None` when the callee's signature is not the exact glibc one
    /// (so same-named user functions still call out normally).
    /// Compiler builtins keep their declared prototypes, which always
    /// match; magnitudes over integer components never match (no
    /// glibc signature takes them, mirroring the legacy backend).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_complex_builtin(
        &self,
        module: &mut mir::ModuleBuilder,
        func: &mut mir::Function,
        frame: &mut Frame,
        funcs: &HashMap<fe::sema::DeclId, mir::Func>,
        externs: &HashMap<fe::sema::DeclId, mir::Extern>,
        globals: &HashMap<fe::sema::DeclId, mir::Global>,
        id: fe::sema::DeclId,
        args: &[fe::check::CheckedExpr],
    ) -> Option<mir::Value> {
        let op = self.complex_builtin(id)?;
        let name = self.sema.decls[id.0 as usize].name.and_then(|n| self.interner.resolve(n))?;
        // Compiler builtins need no signature check: the parser
        // declares their exact prototypes.
        if !name.starts_with("__builtin_") {
            let binding = &self.sema.decls[id.0 as usize];
            let fe::parse::Ty::Func { params, ret, .. } = binding.ty.unqualified() else {
                return None;
            };
            let [param] = params.as_slice() else {
                return None;
            };
            let fe::parse::Ty::Complex(inner) = param.unqualified() else {
                return None;
            };
            let comp = inner.as_ref().clone();
            let want_ret = match op {
                ComplexKind::Conj => param.clone(),
                ComplexKind::Real | ComplexKind::Imag | ComplexKind::Abs => comp.clone(),
            };
            if ret.unqualified() != want_ret.unqualified() {
                return None;
            }
            if matches!(op, ComplexKind::Abs) && !matches!(comp.unqualified(), fe::parse::Ty::Float | fe::parse::Ty::Double | fe::parse::Ty::LongDouble) {
                return None;
            }
        }
        let arg = args.first()?;
        if !is_complex(&arg.ty) {
            return None;
        }
        let lowered = self.expr_value(module, func, frame, funcs, externs, globals, arg);
        match op {
            ComplexKind::Real | ComplexKind::Imag => {
                let index = if matches!(op, ComplexKind::Real) { 0 } else { 1 };
                Some(self.complex_extract(func, frame, lowered, &arg.ty, index))
            }
            ComplexKind::Conj => Some(self.complex_conj(func, frame, lowered, &arg.ty)),
            ComplexKind::Abs => {
                let comp_fe = complex_component(&arg.ty);
                let comp_mir = lower_ty(&comp_fe, self.sema, self.interner);
                if !matches!(comp_mir, mir::Ty::Float(_)) {
                    return None;
                }
                let a = self.complex_extract(func, frame, lowered, &arg.ty, 0);
                let b = self.complex_extract(func, frame, lowered, &arg.ty, 1);
                let aa = self.emit(func, frame, mir::InstKind::FMul(a, a), comp_mir.clone());
                let bb = self.emit(func, frame, mir::InstKind::FMul(b, b), comp_mir.clone());
                let sum = self.emit(func, frame, mir::InstKind::FAdd(aa, bb), comp_mir.clone());
                Some(self.emit(func, frame, mir::InstKind::Sqrt(sum), comp_mir))
            }
        }
    }

    /// Lower a `va_*` builtin call to its MIR instruction. The list
    /// operand lowers to its address either way.
    pub(crate) fn lower_va_builtin(
        &self,
        module: &mut mir::ModuleBuilder,
        func: &mut mir::Function,
        frame: &mut Frame,
        funcs: &HashMap<fe::sema::DeclId, mir::Func>,
        externs: &HashMap<fe::sema::DeclId, mir::Extern>,
        globals: &HashMap<fe::sema::DeclId, mir::Global>,
        builtin: VaKind,
        args: &[fe::check::CheckedExpr],
        mir_ty: &mir::Ty,
    ) -> mir::Value {
        let kind = match builtin {
            VaKind::Start => mir::InstKind::VaStart {
                ap: self.place(module, func, frame, funcs, externs, globals, &args[0]).0,
            },
            // `__va_start(&ap, x)`: peel the `&` so the list place is
            // the operand, exactly like `__builtin_va_start(ap, x)`.
            VaKind::MsvcStart => {
                let fe::check::CheckedExprKind::Unary(fe::parse::UnaryOp::AddrOf, ap_expr) = &args[0].kind else {
                    let span = args[0].span;
                    panic!("__va_start expects &va_list as its first argument at {span:?}");
                };
                mir::InstKind::VaStart {
                    ap: self.place(module, func, frame, funcs, externs, globals, ap_expr).0,
                }
            }
            VaKind::End => mir::InstKind::VaEnd {
                ap: self.place(module, func, frame, funcs, externs, globals, &args[0]).0,
            },
            VaKind::Copy => mir::InstKind::VaCopy {
                dst: self.place(module, func, frame, funcs, externs, globals, &args[0]).0,
                src: self.place(module, func, frame, funcs, externs, globals, &args[1]).0,
            },
        };
        // Builtins are `void`; fabricate the unit value statements discard.
        if mir_ty.is_void() {
            self.emit_unit(func, frame, kind);
            self.iconst(func, 32, 0)
        } else {
            self.emit(func, frame, kind, mir_ty.clone())
        }
    }
}
