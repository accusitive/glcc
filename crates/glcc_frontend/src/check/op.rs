//! Operator checking: unary, binary, assignment and conditional
//! expressions, including their GNU vector forms.

use super::*;

impl<'a> Sema<'a> {
    pub(super) fn check_unary(&self, op: UnaryOp, operand: &Expr<'a>, interner: &Interner, span: Span) -> Result<CheckedExpr<'a>, CompileError> {
        use UnaryOp::*;
        match op {
            Pos | Neg => {
                let operand = self.decay_checked(self.check_expr(operand, interner)?);
                // GNU vectors negate lane-wise (`-v`); no promotion.
                if !is_arithmetic(&operand.ty) && !is_vector(&operand.ty) {
                    return Err(CompileError::new("unary operand must have arithmetic type", operand.span));
                }
                let operand = self.integer_promote(operand);
                let ty = operand.ty.clone();
                Ok(CheckedExpr {
                    ty,
                    span,
                    kind: CheckedExprKind::Unary(op, self.alloc(operand)),
                })
            }
            Not => {
                let operand = self.decay_checked(self.check_expr(operand, interner)?);
                if !is_scalar(&operand.ty) {
                    return Err(CompileError::new("operand of `!` must have scalar type", operand.span));
                }
                Ok(CheckedExpr {
                    ty: Ty::Int,
                    span,
                    kind: CheckedExprKind::Unary(op, self.alloc(operand)),
                })
            }
            BitNot => {
                let operand = self.decay_checked(self.check_expr(operand, interner)?);
                // GNU `~x` on a complex operand is the conjugate
                // (negated imaginary part), not a bitwise complement.
                if is_complex(&operand.ty) {
                    let ty = operand.ty.clone();
                    return Ok(CheckedExpr {
                        ty,
                        span,
                        kind: CheckedExprKind::Unary(op, self.alloc(operand)),
                    });
                }
                if !is_integer(&operand.ty) && !(is_vector(&operand.ty) && matches!(operand.ty.unqualified(), Ty::Vector { elem, .. } if is_integer(elem))) {
                    return Err(CompileError::new("operand of `~` must have integer type", operand.span));
                }
                let operand = self.integer_promote(operand);
                let ty = operand.ty.clone();
                Ok(CheckedExpr {
                    ty,
                    span,
                    kind: CheckedExprKind::Unary(op, self.alloc(operand)),
                })
            }
            Deref => {
                let operand = self.decay_checked(self.check_expr(operand, interner)?);
                let Ty::Pointer { pointee, .. } = operand.ty.clone() else {
                    return Err(CompileError::new("indirection requires a pointer operand", operand.span));
                };
                Ok(CheckedExpr {
                    ty: *pointee,
                    span,
                    kind: CheckedExprKind::Unary(op, self.alloc(operand)),
                })
            }
            AddrOf => {
                let operand = self.check_expr(operand, interner)?;
                let is_func = matches!(
                    operand.kind,
                    CheckedExprKind::Ident(id)
                        if self
                            .decls
                            .get(id.0 as usize)
                            .is_some_and(|b| b.kind == BindingKind::Func)
                );
                // String literals have static storage duration, so
                // `&"lit"` is the address of the literal object (a
                // `char (*)[N]` like GCC; the literal's own type is
                // already the bounded array). It is accepted with a
                // warning since the bare literal already decays to
                // `char *` and the `&` is usually redundant.
                if matches!(operand.kind, CheckedExprKind::Str(_)) {
                    self.warnings.borrow_mut().push(CompileError::warning("taking the address of a string literal", span));
                }
                let is_str = matches!(operand.kind, CheckedExprKind::Str(_));
                if !is_func && !is_str && !self.is_lvalue(&operand) {
                    return Err(CompileError::new("cannot take the address of an rvalue", operand.span));
                }
                // A bit-field has no addressable object (C17 §6.5.3.2p1:
                // the `&` operand is an lvalue other than a bit-field),
                // like GCC/Clang's "cannot take address of bit-field".
                if Self::designates_bitfield(&operand) {
                    return Err(CompileError::new("cannot take the address of a bit-field", operand.span));
                }
                self.note_address_taken(&operand);
                let ty = Ty::Pointer {
                    qualifiers: TypeQualifiers::empty(),
                    size: PtrSize::Default,
                    pointee: Box::new(self.as_callable_ty(operand.ty.clone(), &operand.kind)),
                };
                Ok(CheckedExpr {
                    ty,
                    span,
                    kind: CheckedExprKind::Unary(op, self.alloc(operand)),
                })
            }
            PreInc | PreDec | PostInc | PostDec => {
                // Modifiable-lvalue checks run before decay: arrays
                // decay to (scalar) pointers but are never modifiable,
                // and decay drops the `const` this must diagnose.
                let operand = self.check_expr(operand, interner)?;
                if !self.is_lvalue(&operand) {
                    return Err(CompileError::new("operand of `++`/`--` must be an lvalue", operand.span));
                }
                if operand.ty.is_const() {
                    return Err(self.readonly_error(&operand, interner));
                }
                if matches!(operand.ty.unqualified(), Ty::Array { .. }) {
                    return Err(CompileError::new("operand of `++`/`--` must be an lvalue", operand.span));
                }
                let operand = self.decay_checked(operand);
                if !is_scalar(&operand.ty) {
                    return Err(CompileError::new("operand of `++`/`--` must have scalar type", operand.span));
                }
                // Increment operands are real, complex, or pointer
                // (C17 §6.5.3.1p1; C2y adds complex, stepping the real
                // part). GNU and clang accept complex as an extension.
                if is_complex(&operand.ty) && !(self.lang.standard_includes(crate::lang::Std::C2y) || self.lang.gnu || self.lang.clang) {
                    return Err(CompileError::new("increment or decrement of a complex operand requires C2y", operand.span));
                }
                let ty = operand.ty.clone();
                Ok(CheckedExpr {
                    ty,
                    span,
                    kind: CheckedExprKind::Unary(op, self.alloc(operand)),
                })
            }
            Real | Imag => {
                let operand = self.check_expr(operand, interner)?;
                let is_const = operand.ty.is_const();
                let operand = self.decay_checked(operand);
                let Ty::Complex(inner) = operand.ty.unqualified().clone() else {
                    return Err(CompileError::new("operand of `__real__`/`__imag__` must have complex type", operand.span));
                };
                // A part of a `const` object is itself `const`, like a
                // member of one: `__real__ cx = 1` fails for const `cx`.
                let mut ty = *inner;
                if is_const {
                    ty = Ty::qualified(TypeQualifiers::CONST, ty);
                }
                Ok(CheckedExpr {
                    ty,
                    span,
                    kind: CheckedExprKind::Unary(op, self.alloc(operand)),
                })
            }
        }
    }

    /// GNU vector extension operands for a binary operator (GCC "Vector
    /// Extensions"): two same-shaped vectors compute lane-wise, and one
    /// arithmetic scalar splats across the lanes (converted to the
    /// element type first). Comparisons produce the same vector shape
    /// with 0/`-1` lanes, like GCC. Returns `None` when neither operand
    /// is a vector, so scalar paths proceed untouched.
    fn check_vector_binary(&self, op: BinaryOp, l: CheckedExpr<'a>, r: CheckedExpr<'a>, interner: &Interner, span: Span) -> Option<Result<CheckedExpr<'a>, CompileError>> {
        use BinaryOp::*;
        if !is_vector(&l.ty) && !is_vector(&r.ty) {
            return None;
        }
        let supported = matches!(op, Add | Sub | Mul | Div | Rem | BitAnd | BitOr | BitXor | Shl | Shr | Lt | Le | Gt | Ge | Eq | Ne);
        if !supported {
            return Some(Err(CompileError::new("invalid operands to binary operator", span)));
        }
        let (v, s, vector_first) = if is_vector(&l.ty) { (l, r, true) } else { (r, l, false) };
        // `%`, shifts, and bitwise operators need integer lanes, like
        // their scalar counterparts.
        if matches!(op, Rem | BitAnd | BitOr | BitXor | Shl | Shr)
            && let Ty::Vector { elem, .. } = v.ty.unqualified()
            && !is_integer(elem)
        {
            return Some(Err(CompileError::new("invalid operands to binary operator", span)));
        }
        let (vec_ty, elem) = match v.ty.unqualified() {
            Ty::Vector { elem, len } => {
                // Comparisons mask lane-wise: the result is a signed
                // integer vector of the operand shape (GCC: "a signed
                // vector of the same size"), so `v4sf < v4sf` yields
                // `v4si` masks, not float lanes.
                let result_ty = if matches!(op, Lt | Le | Gt | Ge | Eq | Ne) {
                    let mask_elem = match self.type_size(elem, interner) {
                        Some(1) => Ty::SignedChar,
                        Some(2) => Ty::Short,
                        Some(4) => Ty::Int,
                        _ => Ty::LongLong,
                    };
                    Ty::Vector {
                        elem: Box::new(mask_elem),
                        len: *len,
                    }
                } else {
                    v.ty.clone()
                };
                (result_ty, elem.as_ref().clone())
            }
            _ => unreachable!("vector operand selected above"),
        };
        if is_vector(&s.ty) {
            if s.ty.unqualified() != v.ty.unqualified() {
                return Some(Err(CompileError::new("vector operands must have the same shape", span)));
            }
            let node = if vector_first { (v, s) } else { (s, v) };
            return Some(Ok(CheckedExpr {
                ty: vec_ty,
                span,
                kind: CheckedExprKind::Binary(op, self.alloc(node.0), self.alloc(node.1)),
            }));
        }
        if !is_arithmetic(&s.ty) {
            return Some(Err(CompileError::new("invalid operands to binary operator", span)));
        }
        let s = self.convert(s, elem);
        let node = if vector_first { (v, s) } else { (s, v) };
        Some(Ok(CheckedExpr {
            ty: vec_ty,
            span,
            kind: CheckedExprKind::Binary(op, self.alloc(node.0), self.alloc(node.1)),
        }))
    }

    pub(super) fn check_binary(&self, op: BinaryOp, lhs: &Expr<'a>, rhs: &Expr<'a>, interner: &Interner, span: Span) -> Result<CheckedExpr<'a>, CompileError> {
        use BinaryOp::*;
        let lhs = self.check_expr(lhs, interner)?;
        let rhs = self.check_expr(rhs, interner)?;
        let build = |l: CheckedExpr<'a>, r: CheckedExpr<'a>, ty: Ty| CheckedExpr {
            ty,
            span,
            kind: CheckedExprKind::Binary(op, self.alloc(l), self.alloc(r)),
        };
        match op {
            // Shifts promote independently; the result takes the
            // promoted left type (C17 §6.5.7p3).
            Shl | Shr => {
                let (l, r) = (self.decay_checked(lhs), self.decay_checked(rhs));
                // Vector shifts (`2 << v0`, `v0 << v1`) are lane-wise
                // with the count splatted or per-lane, like the other
                // vector binary operators.
                if let Some(result) = self.check_vector_binary(op, l.clone(), r.clone(), interner, span) {
                    return result;
                }
                if !is_integer(&l.ty) || !is_integer(&r.ty) {
                    return Err(CompileError::new("shift operands must have integer type", span));
                }
                let l = self.integer_promote(l);
                let r = self.integer_promote(r);
                let ty = l.ty.clone();
                Ok(build(l, r, ty))
            }
            // Comparisons yield `int`; operands stay put, except a
            // null against a pointer converts to that pointer type
            // (C17 §6.5.9p2) so the backend compares equal widths.
            Eq | Ne => {
                let (l, r) = (self.decay_checked(lhs), self.decay_checked(rhs));
                if let Some(result) = self.check_vector_binary(op, l.clone(), r.clone(), interner, span) {
                    return result;
                }
                if is_arithmetic(&l.ty) && is_arithmetic(&r.ty) {
                    let (l, r, _) = self.usual_arithmetic_conversions(l, r);
                    return Ok(build(l, r, Ty::Int));
                }
                let l_null = matches!(l.ty.unqualified(), Ty::Nullptr);
                let r_null = matches!(r.ty.unqualified(), Ty::Nullptr);
                if l_null || r_null {
                    if l_null && r_null {
                        return Ok(build(l, r, Ty::Int));
                    }
                    if l_null {
                        if matches!(r.ty.unqualified(), Ty::Pointer { .. }) {
                            let ty = r.ty.clone();
                            return Ok(build(self.convert(l, ty), r, Ty::Int));
                        }
                        if self.is_null_pointer_constant(&r, interner) {
                            return Ok(build(l, self.convert(r, Ty::Nullptr), Ty::Int));
                        }
                    } else {
                        if matches!(l.ty.unqualified(), Ty::Pointer { .. }) {
                            let ty = l.ty.clone();
                            return Ok(build(l, self.convert(r, ty), Ty::Int));
                        }
                        if self.is_null_pointer_constant(&l, interner) {
                            return Ok(build(self.convert(l, Ty::Nullptr), r, Ty::Int));
                        }
                    }
                    return Err(CompileError::new("invalid operands to `==`/`!=`", span));
                }
                if matches!(&l.ty, Ty::Pointer { .. }) && matches!(&r.ty, Ty::Pointer { .. }) {
                    return Ok(build(l, r, Ty::Int));
                }
                if matches!(&l.ty, Ty::Pointer { .. }) && self.is_null_pointer_constant(&r, interner) {
                    let ty = l.ty.clone();
                    return Ok(build(l, self.convert(r, ty), Ty::Int));
                }
                if matches!(&r.ty, Ty::Pointer { .. }) && self.is_null_pointer_constant(&l, interner) {
                    let ty = r.ty.clone();
                    return Ok(build(self.convert(l, ty), r, Ty::Int));
                }
                Err(CompileError::new("invalid operands to `==`/`!=`", span))
            }
            Lt | Le | Gt | Ge => {
                let (l, r) = (self.decay_checked(lhs), self.decay_checked(rhs));
                // Ordered comparisons need real operands: complex only
                // compares for equality (C17 §6.5.8p1, §6.5.9p2).
                if is_complex(&l.ty) || is_complex(&r.ty) {
                    return Err(CompileError::new("invalid operands to relational operator", span));
                }
                if let Some(result) = self.check_vector_binary(op, l.clone(), r.clone(), interner, span) {
                    return result;
                }
                if is_arithmetic(&l.ty) && is_arithmetic(&r.ty) {
                    let (l, r, _) = self.usual_arithmetic_conversions(l, r);
                    return Ok(build(l, r, Ty::Int));
                }
                if matches!(&l.ty, Ty::Pointer { .. }) && matches!(&r.ty, Ty::Pointer { .. }) {
                    return Ok(build(l, r, Ty::Int));
                }
                Err(CompileError::new("invalid operands to relational operator", span))
            }
            And | Or => {
                let (l, r) = (self.decay_checked(lhs), self.decay_checked(rhs));
                if !is_scalar(&l.ty) || !is_scalar(&r.ty) {
                    return Err(CompileError::new("logical operands must have scalar type", span));
                }
                Ok(build(l, r, Ty::Int))
            }
            Comma => {
                let l = self.decay_checked(lhs);
                let r = self.decay_checked(rhs);
                let ty = r.ty.clone();
                Ok(build(l, r, ty))
            }
            // Additive and multiplicative operators, with pointer
            // arithmetic folded in (C17 §6.5.6).
            _ => {
                let (l, r) = (self.decay_checked(lhs), self.decay_checked(rhs));
                // GNU vectors compute lane-wise; the scalar operand
                // splats (see `check_vector_binary`).
                if let Some(result) = self.check_vector_binary(op, l.clone(), r.clone(), interner, span) {
                    return result;
                }
                // Complex operands only add, subtract, multiply, and
                // divide: `%`, shifts, and bitwise operators need real
                // (integer) operands.
                if (is_complex(&l.ty) || is_complex(&r.ty)) && !matches!(op, Add | Sub | Mul | Div) {
                    return Err(CompileError::new("invalid operands to binary operator", span));
                }
                // `%` needs integer operands (C17 §6.5.5p2): float
                // remainders are `fmod`, not an operator. The backend
                // keeps its `todo!()` until a second frontend needs it.
                if matches!(op, Rem) && (!is_integer(&l.ty) || !is_integer(&r.ty)) {
                    return Err(CompileError::new("invalid operands to binary operator", span));
                }
                if is_arithmetic(&l.ty) && is_arithmetic(&r.ty) {
                    let (l, r, ty) = self.usual_arithmetic_conversions(l, r);
                    return Ok(build(l, r, ty));
                }
                let l_ptr = matches!(&l.ty, Ty::Pointer { .. });
                let r_ptr = matches!(&r.ty, Ty::Pointer { .. });
                let l_int = is_integer(&l.ty);
                let r_int = is_integer(&r.ty);
                if matches!(op, Add | Sub) && l_ptr && r_int {
                    let r = self.integer_promote(r);
                    let ty = l.ty.clone();
                    return Ok(build(l, r, ty));
                }
                if matches!(op, Add) && l_int && r_ptr {
                    let l = self.integer_promote(l);
                    let ty = r.ty.clone();
                    return Ok(build(l, r, ty));
                }
                if matches!(op, Sub) && l_ptr && r_ptr {
                    // `ptrdiff_t` is `long` on LP64, `long long` on
                    // Windows (LLP64).
                    let ty = self.target.ptrdiff_type();
                    return Ok(build(l, r, ty));
                }
                Err(CompileError::new("invalid operands to binary operator", span))
            }
        }
    }

    /// An `asm` output operand: a writable lvalue, like the left side of
    /// an assignment.
    pub fn check_asm_output(&self, expr: &Expr<'a>, interner: &Interner) -> Result<CheckedExpr<'a>, CompileError> {
        let checked = self.check_expr(expr, interner)?;
        if !self.is_lvalue(&checked) {
            return Err(CompileError::new("asm output is not an lvalue", checked.span));
        }
        if checked.ty.is_const() {
            return Err(self.readonly_error(&checked, interner));
        }
        Ok(checked)
    }

    pub(super) fn check_assign(&self, op: AssignOp, lhs: &Expr<'a>, rhs: &Expr<'a>, interner: &Interner, span: Span) -> Result<CheckedExpr<'a>, CompileError> {
        let l = self.check_expr(lhs, interner)?;
        // prism (`-fprism`): a swizzle on the left of `=` replaces the
        // named lanes of the whole vector (`v.xy = e`), so intercept
        // before the plain lvalue rules.
        if self.lang.prism
            && let CheckedExprKind::Swizzle { base, lanes } = &l.kind
        {
            return self.check_swizzle_store(base, lanes, op, rhs, interner, span, &l);
        }
        if !self.is_lvalue(&l) {
            return Err(CompileError::new("assignment to a non-lvalue", l.span));
        }
        // A `const`-qualified object is not assignable (C17 §6.5.16p2),
        // by plain, compound, or increment assignment alike.
        if l.ty.is_const() {
            return Err(self.readonly_error(&l, interner));
        }
        let ty = l.ty.clone();
        if op == AssignOp::Assign {
            let r = self.convert_for_assignment(&ty, self.check_expr(rhs, interner)?, interner)?;
            return Ok(CheckedExpr {
                ty,
                span,
                kind: CheckedExprKind::Assign(op, self.alloc(l), self.alloc(r)),
            });
        }
        // `a op= b` ≡ `a = (a) op (b)`, with the operation itself under
        // the usual arithmetic conversions — except pointer arithmetic,
        // which keeps the pointer and promotes only the integer side.
        let r = self.check_expr(rhs, interner)?;
        let l_dec = self.decay_checked(l.clone());
        let r_dec = self.decay_checked(r);
        // Complex operands only combine with `+`/`-`/`*`/`/` (see
        // `check_binary`): `%=` and the shift/bitwise forms need real
        // operands.
        if is_complex(&l_dec.ty) && !matches!(op, AssignOp::Add | AssignOp::Sub | AssignOp::Mul | AssignOp::Div) {
            return Err(CompileError::new("invalid operands to compound assignment", span));
        }
        // `%=` needs integer operands (C17 §6.5.5p2), like `%` above.
        if matches!(op, AssignOp::Rem) && (!is_integer(&l_dec.ty) || !is_integer(&r_dec.ty)) {
            return Err(CompileError::new("invalid operands to compound assignment", span));
        }
        let ptr_op = matches!(&l_dec.ty, Ty::Pointer { .. }) && matches!(op, AssignOp::Add | AssignOp::Sub) && is_integer(&r_dec.ty);
        let (op_l, op_r) = if ptr_op {
            (l_dec, self.integer_promote(r_dec.clone()))
        } else if is_vector(&l_dec.ty) || is_vector(&r_dec.ty) {
            self.vector_compound_assign(op, l_dec, r_dec.clone(), span)?
        } else if is_arithmetic(&l_dec.ty) && is_arithmetic(&r_dec.ty) {
            let (a, b, _) = self.usual_arithmetic_conversions(l_dec, r_dec.clone());
            (a, b)
        } else {
            return Err(CompileError::new("invalid operands to compound assignment", span));
        };
        // The operation stays uncombined so the lowering reads the
        // lvalue exactly once; the operand types carry the conversions
        // computed above (the rhs converts in the lowering too).
        Ok(CheckedExpr {
            ty,
            span,
            kind: CheckedExprKind::CompoundAssign {
                op,
                lhs: self.alloc(l),
                rhs: self.alloc(r_dec),
                op_ty: Box::new(op_l.ty.clone()),
                rhs_ty: Box::new(op_r.ty.clone()),
            },
        })
    }

    /// GNU vector compound assignment (`v += w`, `v *= 2`): the left
    /// side is the vector, the right a same-shaped vector or a scalar
    /// splatting into the element type. The op operands carry the
    /// conversions; the assignment's own type stays the lvalue's.
    fn vector_compound_assign(&self, op: AssignOp, l: CheckedExpr<'a>, r: CheckedExpr<'a>, span: Span) -> Result<(CheckedExpr<'a>, CheckedExpr<'a>), CompileError> {
        if !matches!(
            op,
            AssignOp::Add | AssignOp::Sub | AssignOp::Mul | AssignOp::Div | AssignOp::Rem | AssignOp::BitAnd | AssignOp::BitOr | AssignOp::BitXor | AssignOp::Shl | AssignOp::Shr
        ) {
            return Err(CompileError::new("invalid operands to compound assignment", span));
        }
        if !is_vector(&l.ty) {
            return Err(CompileError::new("compound assignment to a scalar with a vector operand", span));
        }
        let elem = match l.ty.unqualified() {
            Ty::Vector { elem, .. } => elem.as_ref().clone(),
            _ => unreachable!("vector left operand checked above"),
        };
        let r = if is_vector(&r.ty) {
            if r.ty.unqualified() != l.ty.unqualified() {
                return Err(CompileError::new("vector operands must have the same shape", span));
            }
            r
        } else if is_arithmetic(&r.ty) {
            self.convert(r, elem)
        } else {
            return Err(CompileError::new("invalid operands to compound assignment", span));
        };
        Ok((l, r))
    }

    pub(super) fn check_ternary(&self, cond: &Expr<'a>, then: &Expr<'a>, els: &Expr<'a>, interner: &Interner, span: Span) -> Result<CheckedExpr<'a>, CompileError> {
        // Array and function operands decay (C17 §6.3.2.1), so
        // `cond ? array : pointer` and `cond ? f : g` compare as
        // pointers below.
        let cond = self.decay_checked(self.check_expr(cond, interner)?);
        let then = self.decay_checked(self.check_expr(then, interner)?);
        let els = self.decay_checked(self.check_expr(els, interner)?);
        self.check_conditional(cond, then, els, interner, span, false)
    }

    /// GNU `x ?: y`: like a ternary whose then-arm is the condition
    /// itself, except that the condition is evaluated once (the
    /// lowering keeps its value in a slot). The result type comes from
    /// the same rules as the ternary's.
    pub(super) fn check_elvis(&self, cond: &Expr<'a>, els: &Expr<'a>, interner: &Interner, span: Span) -> Result<CheckedExpr<'a>, CompileError> {
        let cond = self.decay_checked(self.check_expr(cond, interner)?);
        let els = self.decay_checked(self.check_expr(els, interner)?);
        let then = cond.clone();
        self.check_conditional(cond, then, els, interner, span, true)
    }

    /// The common tail of `?:`: the condition must be a scalar, and the
    /// arms convert to a shared result type. `elvis` picks the node
    /// shape (see [`Self::conditional_node`]).
    fn check_conditional(
        &self,
        cond: CheckedExpr<'a>,
        then: CheckedExpr<'a>,
        els: CheckedExpr<'a>,
        interner: &Interner,
        span: Span,
        elvis: bool,
    ) -> Result<CheckedExpr<'a>, CompileError> {
        if !is_scalar(&cond.ty) {
            return Err(CompileError::new("ternary condition must have scalar type", cond.span));
        }
        if is_arithmetic(&then.ty) && is_arithmetic(&els.ty) {
            let (then, els, ty) = self.usual_arithmetic_conversions(self.decay_checked(then), self.decay_checked(els));
            return Ok(self.conditional_node(cond, then, els, ty, span, elvis));
        }
        if matches!(then.ty.unqualified(), Ty::Nullptr) && matches!(els.ty.unqualified(), Ty::Nullptr) {
            return Ok(self.conditional_node(cond, then, els, Ty::Nullptr, span, elvis));
        }
        // A single void arm is a GNU extension (`c ? (void)0 : f()`):
        // the other arm's value is discarded and the result is void.
        if then.ty.unqualified() == &Ty::Void || els.ty.unqualified() == &Ty::Void {
            return Ok(self.conditional_node(cond, then, els, Ty::Void, span, elvis));
        }
        // Pointers: identical, `void *`-involved, or null-constant mixes.
        // Qualified mixes compose toward the more qualified side
        // (`cond ? char_ptr : const_char_ptr` is `const char *`), like
        // GCC and like assignment conversion: an exact (`Yes`) fit in
        // either direction beats a warning (`Warns`) fit, so a
        // qualifier-dropping direction never steals the composite.
        if matches!(&then.ty, Ty::Pointer { .. }) && matches!(&els.ty, Ty::Pointer { .. }) {
            if crate::sema::types_compatible(&then.ty, &els.ty) {
                let ty = then.ty.clone();
                return Ok(self.conditional_node(cond, then, els, ty, span, elvis));
            }
            // A null-constant arm (`(void *)0`) keeps the other arm's
            // pointer type (C17 §6.5.15p7), and that rule beats the
            // `void *` composition so `(i == 0 ? (void *)0 : s)->i`
            // stays `struct condstruct *` (tcctest.c). Two null
            // constants are both `void *`, so they return at the
            // compatibility check above.
            let then_null = self.is_null_pointer_constant(&then, interner);
            let els_null = self.is_null_pointer_constant(&els, interner);
            if then_null != els_null {
                let ty = if els_null { then.ty.clone() } else { els.ty.clone() };
                return Ok(self.conditional_node(cond, then, els, ty, span, elvis));
            }
            // `void *` mixes compose silently (C17 §6.5.15) before
            // assignment-compatibility is consulted: otherwise a
            // qualifier on either side (`const void *` vs `int *`,
            // `void *` vs `const int *`) falls into the warning path.
            if is_void_ptr(&then.ty) || is_void_ptr(&els.ty) {
                let ty = void_ptr_composite(&then.ty, &els.ty);
                return Ok(self.conditional_node(cond, then, els, ty, span, elvis));
            }
            let fwd = self.ptr_compat_kind(&then.ty, &els.ty);
            let rev = self.ptr_compat_kind(&els.ty, &then.ty);
            let take_then = fwd == PointeeConversion::Yes || (fwd == PointeeConversion::Warns && rev != PointeeConversion::Yes);
            if take_then && fwd != PointeeConversion::No {
                if fwd == PointeeConversion::Warns {
                    self.warnings
                        .borrow_mut()
                        .push(CompileError::warning("pointer type mismatch in conditional expression", span));
                }
                let ty = then.ty.clone();
                return Ok(self.conditional_node(cond, then, els, ty, span, elvis));
            }
            if rev != PointeeConversion::No {
                if rev == PointeeConversion::Warns {
                    self.warnings
                        .borrow_mut()
                        .push(CompileError::warning("pointer type mismatch in conditional expression", span));
                }
                let ty = els.ty.clone();
                return Ok(self.conditional_node(cond, then, els, ty, span, elvis));
            }
        }
        if (matches!(&then.ty, Ty::Pointer { .. }) && self.is_null_pointer_constant(&els, interner))
            || (matches!(&els.ty, Ty::Pointer { .. }) && self.is_null_pointer_constant(&then, interner))
        {
            let ty = if matches!(&then.ty, Ty::Pointer { .. }) { then.ty.clone() } else { els.ty.clone() };
            return Ok(self.conditional_node(cond, then, els, ty, span, elvis));
        }
        // Same struct/union on both sides keeps that type
        // (qualification aside: `cond ? cs : s` takes the left side,
        // like GCC's composite).
        if matches!(then.ty.unqualified(), Ty::Struct(_)) && then.ty.unqualified() == els.ty.unqualified() {
            let ty = then.ty.clone();
            return Ok(self.conditional_node(cond, then, els, ty, span, elvis));
        }
        Err(CompileError::new("incompatible operand types in ternary", span))
    }

    /// The node for a checked `?:`: `Ternary` for `c ? a : b`, `Elvis`
    /// for `c ?: b` — where the condition's own value is the result, so
    /// the converted then-arm is dropped (the lowering re-converts the
    /// condition value it already holds).
    fn conditional_node(&self, cond: CheckedExpr<'a>, then: CheckedExpr<'a>, els: CheckedExpr<'a>, ty: Ty, span: Span, elvis: bool) -> CheckedExpr<'a> {
        let kind = if elvis {
            CheckedExprKind::Elvis {
                cond: self.alloc(cond),
                els: self.alloc(els),
            }
        } else {
            CheckedExprKind::Ternary {
                cond: self.alloc(cond),
                then: self.alloc(then),
                els: self.alloc(els),
            }
        };
        CheckedExpr { ty, span, kind }
    }
}
