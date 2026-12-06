use super::super::*;

impl<'s, 'i> Lowerer<'s, 'i> {
    /// Any scalar condition as an I8 test: nonzero counts as true.
    pub(crate) fn bool_of(
        &self,
        module: &mut mir::ModuleBuilder,
        func: &mut mir::Function,
        frame: &mut Frame,
        funcs: &HashMap<fe::sema::DeclId, mir::Func>,
        externs: &HashMap<fe::sema::DeclId, mir::Extern>,
        globals: &HashMap<fe::sema::DeclId, mir::Global>,
        expr: &fe::check::CheckedExpr,
    ) -> mir::Value {
        // `&&`/`||` already decide a 0/1 truth value; lowering them
        // straight to `Bool` keeps that value from being widened to the
        // C result type and immediately narrowed again by the test.
        if let fe::check::CheckedExprKind::Binary(op @ (fe::parse::BinaryOp::And | fe::parse::BinaryOp::Or), lhs, rhs) = &expr.kind {
            return self.logical(module, func, frame, funcs, externs, globals, op, lhs, rhs, &mir::Ty::Bool);
        }
        let value = self.expr_value(module, func, frame, funcs, externs, globals, expr);
        // A comparison or `!` lowers to `zext (cond != 0)`. When the
        // value is tested right away, the zero-extension and the second
        // truth test cancel: use the `Bool` directly.
        if let Some(inner) = bool_extension(func, value) {
            return inner;
        }
        self.bool_of_value(func, frame, value, &expr.ty)
    }

    /// Truth value of an already-lowered scalar (for `?:` with no
    /// then-arm, whose condition value doubles as the result).
    pub(crate) fn bool_of_value(&self, func: &mut mir::Function, frame: &mut Frame, value: mir::Value, fe_ty: &fe::parse::Ty) -> mir::Value {
        match lower_ty(fe_ty, self.sema, self.interner) {
            mir::Ty::Bool | mir::Ty::Int { bits: 1 } => value,
            mir::Ty::Ptr { .. } => {
                let null = self.iconst(func, 64, 0);
                self.emit(
                    func,
                    frame,
                    mir::InstKind::Icmp {
                        pred: mir::IcmpPred::Ne,
                        lhs: value,
                        rhs: null,
                    },
                    mir::Ty::Bool,
                )
            }
            mir::Ty::Int { .. } => {
                // Compare at the operand's own width: narrowing to
                // I32 here dropped the high half of 64-bit conditions
                // (`while (1ULL << 32)` never ran).
                let mir_ty = lower_ty(fe_ty, self.sema, self.interner);
                let zero = self.iconst(func, int_bits(&mir_ty), 0);
                self.emit(
                    func,
                    frame,
                    mir::InstKind::Icmp {
                        pred: mir::IcmpPred::Ne,
                        lhs: value,
                        rhs: zero,
                    },
                    mir::Ty::Bool,
                )
            }
            // Floats (including long double) test against +0.0: NaN
            // is nonzero like every other float, and -0.0 compares
            // equal to +0.0, so `!=` is the truth test.
            mir::Ty::Float(kind) => {
                let zero = func.push_const(mir::Const::Float { kind, bits: 0 });
                self.emit(
                    func,
                    frame,
                    mir::InstKind::Fcmp {
                        pred: mir::FcmpPred::Ne,
                        lhs: value,
                        rhs: zero,
                    },
                    mir::Ty::Bool,
                )
            }
            // A complex condition holds when either part is nonzero
            // (NaN parts count as nonzero, like scalar floats).
            _ if is_complex(fe_ty) => self.complex_nonzero(func, frame, value, fe_ty),
            _ => todo!("non-integer condition lowering"),
        }
    }

    /// Explicit conversion between scalar MIR values, directed by the
    /// frontend types on each side. Complex on either side desugars
    /// through [`Self::convert_complex`]: the pair type erases the
    /// complex/real distinction, so this must branch on the frontend
    /// types first.
    pub(crate) fn convert(&self, func: &mut mir::Function, frame: &mut Frame, from: mir::Value, from_ty: &fe::parse::Ty, to_ty: &fe::parse::Ty) -> mir::Value {
        let from_mir = lower_ty(from_ty, self.sema, self.interner);
        let to_mir = lower_ty(to_ty, self.sema, self.interner);
        if from_mir == to_mir {
            return from;
        }
        // Casts to `void` discard: keep the value for the expression.
        if to_mir.is_void() {
            return from;
        }
        if is_complex(from_ty) || is_complex(to_ty) {
            return self.convert_complex(func, frame, from, from_ty, to_ty);
        }
        let kind = match (&from_mir, &to_mir) {
            (mir::Ty::Bool, mir::Ty::Int { .. }) => {
                // `Bool` occupies one byte and holds 0 or 1, so it is
                // already the representation of an 8-bit integer.
                if int_bits(&to_mir) == 8 {
                    return from;
                }
                mir::InstKind::Zext(from)
            }
            (mir::Ty::Int { .. }, mir::Ty::Int { .. }) => {
                let (from_bits, to_bits) = (int_bits(&from_mir), int_bits(&to_mir));
                if to_bits < from_bits {
                    mir::InstKind::Trunc(from)
                } else if is_signed(from_ty, self.sema) {
                    mir::InstKind::Sext(from)
                } else {
                    mir::InstKind::Zext(from)
                }
            }
            (mir::Ty::Int { .. } | mir::Ty::Bool, mir::Ty::Float(_)) => {
                if is_signed(from_ty, self.sema) {
                    mir::InstKind::SItoF(from)
                } else {
                    mir::InstKind::UItoF(from)
                }
            }
            (mir::Ty::Int { .. }, mir::Ty::Bool) => {
                // Truth test, not a truncation (which would misread
                // values like 256 as false): nonzero counts as true,
                // like `bool_of`.
                let zero = self.iconst(func, int_bits(&from_mir), 0);
                return self.emit(
                    func,
                    frame,
                    mir::InstKind::Icmp {
                        pred: mir::IcmpPred::Ne,
                        lhs: from,
                        rhs: zero,
                    },
                    to_mir,
                );
            }
            (mir::Ty::Float(_), mir::Ty::Bool) => {
                // Truth test, not an integer conversion (which is
                // undefined for NaN and out-of-range values): nonzero
                // counts as true, like `bool_of`.
                let zero = func.push_const(mir::Const::Float {
                    kind: float_kind(&from_mir),
                    bits: 0,
                });
                return self.emit(
                    func,
                    frame,
                    mir::InstKind::Fcmp {
                        pred: mir::FcmpPred::Ne,
                        lhs: from,
                        rhs: zero,
                    },
                    to_mir,
                );
            }
            (mir::Ty::Float(_), mir::Ty::Int { .. }) => {
                if is_signed(to_ty, self.sema) {
                    mir::InstKind::SFtoI(from)
                } else {
                    mir::InstKind::UFtoI(from)
                }
            }
            (mir::Ty::Float(_), mir::Ty::Float(_)) => {
                if to_mir.size_bytes() > from_mir.size_bytes() {
                    mir::InstKind::Fpext(from)
                } else {
                    mir::InstKind::Fptrunc(from)
                }
            }
            (mir::Ty::Ptr { .. }, mir::Ty::Bool) => {
                // Null test, not a truncation of the address (which
                // would misread addresses like 0x100 as null): nonzero
                // counts as true, like `bool_of`.
                let null = self.iconst(func, 64, 0);
                return self.emit(
                    func,
                    frame,
                    mir::InstKind::Icmp {
                        pred: mir::IcmpPred::Ne,
                        lhs: from,
                        rhs: null,
                    },
                    to_mir,
                );
            }
            (mir::Ty::Ptr { .. }, mir::Ty::Int { .. }) => mir::InstKind::PtrToInt(from),
            (mir::Ty::Ptr { .. }, mir::Ty::Ptr { .. }) => mir::InstKind::Bitcast(from),
            // Same-size vector and bit-punned image casts move the
            // bits whole (the SSE intrinsics pass `__m128`-class types
            // between the lane spellings).
            (mir::Ty::Vector { .. }, _) | (_, mir::Ty::Vector { .. }) if from_mir.size_bytes() == to_mir.size_bytes() => mir::InstKind::Bitcast(from),
            (mir::Ty::Int { .. } | mir::Ty::Bool, mir::Ty::Ptr { .. }) => {
                // MIR integer types are signless, so the source's
                // signedness applies here (C17 6.3.2.3p5-6): widen
                // narrow sources to pointer width (LP64), sign- or
                // zero-extending as the frontend type dictates.
                let src = if int_bits(&from_mir) < 64 {
                    let kind = if is_signed(from_ty, self.sema) {
                        mir::InstKind::Sext(from)
                    } else {
                        mir::InstKind::Zext(from)
                    };
                    self.emit(func, frame, kind, mir::Ty::int(64))
                } else {
                    from
                };
                mir::InstKind::IntToPtr(src)
            }
            _ => todo!("conversion lowering"),
        };
        self.emit(func, frame, kind, to_mir)
    }

    /// Resize an integer value to a result type by width.
    pub(crate) fn convert_int_width(&self, func: &mut mir::Function, frame: &mut Frame, value: mir::Value, from_bits: u32, to_mir: &mir::Ty) -> mir::Value {
        let to_bits = int_bits(to_mir);
        if to_bits == from_bits {
            return value;
        }
        if to_bits < from_bits {
            return self.emit(func, frame, mir::InstKind::Trunc(value), to_mir.clone());
        }
        self.emit(func, frame, mir::InstKind::Sext(value), to_mir.clone())
    }

    pub(crate) fn convert_bool(&self, func: &mut mir::Function, frame: &mut Frame, test: mir::Value, to_mir: &mir::Ty) -> mir::Value {
        if *to_mir == mir::Ty::Bool {
            return test;
        }
        // `Bool` is one byte; widening to `int` zero-extends.
        self.emit(func, frame, mir::InstKind::Zext(test), to_mir.clone())
    }

    /// Keep a `_BitInt(N)` value sign- or zero-extended from its
    /// declared precision. MIR carries the padded storage width, so
    /// arithmetic on a value narrower than its storage must mask here
    /// to wrap at N bits rather than at the storage width.
    pub(crate) fn normalize_bitint(&self, func: &mut mir::Function, frame: &mut Frame, value: mir::Value, ty: &fe::parse::Ty) -> mir::Value {
        let ty = match ty.unqualified() {
            fe::parse::Ty::Enum(id) => self.sema.enums[id.0 as usize].repr.unqualified(),
            other => other,
        };
        let fe::parse::Ty::BitInt { width, signed } = ty else {
            return value;
        };
        let mir_ty = lower_ty(ty, self.sema, self.interner);
        let storage = int_bits(&mir_ty);
        if *width >= storage {
            return value;
        }
        let int_ty = mir::Ty::int(storage);
        if *signed {
            let shift = self.iconst(func, storage, i128::from(storage - *width));
            let up = self.emit(func, frame, mir::InstKind::Shl(value, shift), int_ty.clone());
            self.emit(func, frame, mir::InstKind::AShr(up, shift), int_ty)
        } else {
            let mask = self.low_bits_mask(func, frame, storage, *width);
            self.emit(func, frame, mir::InstKind::And(value, mask), int_ty)
        }
    }
}

/// The `Bool` behind `value` when it is a zero/sign extension of one.
fn bool_extension(func: &mir::Function, value: mir::Value) -> Option<mir::Value> {
    let mir::Def::Inst(inst) = func.values[value].def else {
        return None;
    };
    let inner = match func.insts[inst].kind {
        mir::InstKind::Zext(inner) | mir::InstKind::Sext(inner) => inner,
        _ => return None,
    };
    (func.values[inner].ty == mir::Ty::Bool).then_some(inner)
}
