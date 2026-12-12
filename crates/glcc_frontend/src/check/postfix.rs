//! Postfix operators: calls and arguments, subscripts, members, `_Generic`,
//! `offsetof`, and casts.

use super::*;

/// One checked `_Generic` association: its type-name (`None` for
/// `default`) and the checked controlling expression.
type CheckedGenericAssoc<'a> = (Option<Ty>, CheckedExpr<'a>);

impl<'a> Sema<'a> {
    pub(super) fn check_call(&self, func: &Expr<'a>, args: &[Expr<'a>], interner: &Interner, span: Span) -> Result<CheckedExpr<'a>, CompileError> {
        // GCC atomic builtins type-check against their arguments (the
        // types are generic over the pointed-to type), so they check
        // inline instead of resolving to a declared prototype.
        if let Expr::Ident { name, .. } = func
            && let Some(text) = interner.resolve(*name)
        {
            // prism (`-fprism`): `tex2D` names a file-scope sampler
            // resource plus coordinates, checked into its own node.
            // A user-defined `tex2D` (a defined function) wins.
            if self.lang.prism && text == "tex2D" && !self.callee_is_defined(*name) {
                return self.check_tex2d(args, interner, span);
            }
            if text.starts_with("__atomic_") {
                return self.check_atomic(text, args, interner, span);
            }
            if text.starts_with("__c11_atomic_") {
                return self.check_c11_atomic(text, args, interner, span);
            }
            // The legacy `__sync` atomics (GCC §7.9.2), which the
            // docs define in terms of the `__atomic` builtins.
            if text.starts_with("__sync_")
                && let Some(result) = self.check_sync(text, args, interner, span)
            {
                return result;
                // Otherwise this is an ordinary function whose
                // name merely starts with `__sync_` (the RCU tree
                // has one).
            }
            // Everything the builtin catalog knows: the compiler
            // builtins it checks inline, the x86 intrinsic table,
            // and the generated overflow/elementwise/interlocked
            // families. Classes lowered later fall through to the
            // ordinary call path below.
            if !self.lang.builtin_disabled(text)
                && let Some(class) = builtin_class(text)
                && let Some(result) = self.check_catalog_builtin(class, text, args, interner, span)
            {
                return result;
            }
        }
        let callee = self.decay_checked(self.check_expr(func, interner)?);
        let (ret, params, variadic, prototyped) = match &callee.ty {
            Ty::Func {
                ret,
                params,
                variadic,
                prototyped,
            } => (ret.clone(), params.clone(), *variadic, *prototyped),
            Ty::Pointer { pointee, .. } => match &**pointee {
                Ty::Func {
                    ret,
                    params,
                    variadic,
                    prototyped,
                } => (ret.clone(), params.clone(), *variadic, *prototyped),
                _ => {
                    return Err(CompileError::new("called object is not a function", callee.span));
                }
            },
            _ => {
                return Err(CompileError::new("called object is not a function", callee.span));
            }
        };
        let mut checked = Vec::with_capacity(args.len());
        if prototyped {
            if !variadic && args.len() != params.len() {
                return Err(CompileError::new(format!("wrong number of arguments: expected {}, got {}", params.len(), args.len()), span));
            }
            if variadic && args.len() < params.len() {
                return Err(CompileError::new(
                    format!("not enough arguments: expected at least {}, got {}", params.len(), args.len()),
                    span,
                ));
            }
            for (i, arg) in args.iter().enumerate() {
                let arg = self.check_expr(arg, interner)?;
                if let Some(param) = params.get(i) {
                    // A transparent-union parameter accepts any member
                    // type; the call carries the first member's ABI, so
                    // convert the argument to that member type.
                    let target = match param.unqualified() {
                        Ty::Struct(id) if self.structs[id.0 as usize].transparent_union => {
                            self.structs[id.0 as usize].members.first().map(|member| member.ty.clone()).unwrap_or_else(|| param.clone())
                        }
                        _ => param.clone(),
                    };
                    checked.push(self.convert_for_assignment(&target, arg, interner)?);
                } else {
                    checked.push(self.default_arg_promote(arg));
                }
            }
        } else {
            for arg in args {
                checked.push(self.default_arg_promote(self.check_expr(arg, interner)?));
            }
        }
        Ok(CheckedExpr {
            ty: *ret,
            span,
            kind: CheckedExprKind::Call {
                func: self.alloc(callee),
                args: self.alloc_slice(checked),
            },
        })
    }

    pub(super) fn check_subscript(&self, base: &Expr<'a>, index: &Expr<'a>, interner: &Interner, span: Span) -> Result<CheckedExpr<'a>, CompileError> {
        // GNU vector subscript reads (`v[i]`, the rvalue of lane `i`):
        // reads only, like GCC — a subscripted vector is not a
        // per-lane lvalue, so `v[i] = x` fails as an assignment to a
        // non-lvalue. Indexing works on rvalues too (`(a + b)[0]`).
        {
            let base = self.check_expr(base, interner)?;
            let index = self.decay_checked(self.check_expr(index, interner)?);
            if let Ty::Vector { elem, .. } = base.ty.unqualified() {
                if !is_integer(&index.ty) {
                    return Err(CompileError::new("vector subscript requires an integer index", span));
                }
                let index = self.integer_promote(index);
                return Ok(CheckedExpr {
                    ty: elem.as_ref().clone(),
                    span,
                    kind: CheckedExprKind::Subscript {
                        base: self.alloc(base),
                        index: self.alloc(index),
                    },
                });
            }
        }
        let base = self.decay_checked(self.check_expr(base, interner)?);
        let index = self.decay_checked(self.check_expr(index, interner)?);
        // Either side may be the pointer (`i[a]` is legal).
        let (ptr, idx) = match (&base.ty, &index.ty) {
            (Ty::Pointer { .. }, t) if is_integer(t) => (base, index),
            (t, Ty::Pointer { .. }) if is_integer(t) => (index, base),
            _ => {
                return Err(CompileError::new("subscript requires a pointer and an integer", span));
            }
        };
        let idx = self.integer_promote(idx);
        let Ty::Pointer { pointee, .. } = ptr.ty.clone() else {
            unreachable!("pointer selected above")
        };
        Ok(CheckedExpr {
            ty: *pointee,
            span,
            kind: CheckedExprKind::Subscript {
                base: self.alloc(ptr),
                index: self.alloc(idx),
            },
        })
    }

    pub(super) fn check_member(&self, base: &Expr<'a>, field: SymbolU32, arrow: bool, interner: &Interner, span: Span) -> Result<CheckedExpr<'a>, CompileError> {
        let mut checked = self.check_expr(base, interner)?;
        if arrow {
            checked = self.decay_checked(checked);
            if !matches!(&checked.ty, Ty::Pointer { .. }) {
                return Err(CompileError::new("`->` requires a pointer to struct or union", checked.span));
            }
        }
        // prism (`-fprism`): swizzle member access on vector operands
        // (`v.xyzw`, `.rgba` aliases, up to four lanes of any vector).
        // Vectors have no real members, so this intercepts before the
        // struct path; a non-swizzle spelling on a vector gets a
        // prism-specific error instead of "member access requires a
        // struct".
        if self.lang.prism
            && !arrow
            && let Ty::Vector { .. } = checked.ty.unqualified()
        {
            let text = interner.resolve(field).unwrap_or("");
            match prism::parse_swizzle(text) {
                Some(lanes) => return self.swizzle_node(checked, &lanes, span),
                None => {
                    return Err(CompileError::new(format!("vectors have no member '{text}'; swizzles use the .xyzw or .rgba lanes"), span));
                }
            }
        }
        let target_ty = if arrow {
            match checked.ty.unqualified() {
                Ty::Pointer { pointee, .. } => (**pointee).clone(),
                _ => unreachable!("pointer checked above"),
            }
        } else {
            checked.ty.clone()
        };
        let Ty::Struct(id) = target_ty.unqualified() else {
            return Err(CompileError::new("member access requires a struct or union", span));
        };
        let id = *id;
        let mut visiting = Vec::new();
        let path = match self.find_field(id, field, &mut visiting) {
            FieldHit::Found(path) => path,
            FieldHit::Miss => return Err(self.no_member_error(id, field, span, interner)),
            FieldHit::Ambiguous => {
                let text = interner.resolve(field).unwrap_or("?");
                return Err(CompileError::new(format!("ambiguous member '{text}' (found in several anonymous members)"), span).with_code(DiagCode::AmbiguousMember));
            }
        };
        let mut ty = Ty::Struct(id);
        for &index in &path {
            let Ty::Struct(cur) = ty.unqualified() else {
                unreachable!("member path crosses only structs")
            };
            ty = self.structs[cur.0 as usize].members[index].ty.clone();
        }
        let decl_ty = ty.clone();
        // Total offset from the base object: each anonymous level
        // adds its containing member's offset, which anonymous
        // splicing does NOT fold into the innermost entry alone.
        let mut offset: u64 = 0;
        let mut level_ty = Ty::Struct(id);
        let mut bitfield: Option<(u32, u32)> = None;
        for (level, &index) in path.iter().enumerate() {
            let Ty::Struct(cur) = level_ty.unqualified() else {
                unreachable!("member path crosses only structs")
            };
            let layout = self.struct_layout(*cur, interner).expect("member access on a complete type");
            offset += layout.member_offsets[index];
            let member = &self.structs[cur.0 as usize].members[index];
            if level + 1 == path.len()
                && let Some(width_expr) = &member.bitfield
            {
                let w = *width_expr;
                // The unit byte this field starts in, relative to
                // the containing struct: `member_offsets` holds the
                // byte of the unit start, and `members` the exact
                // bit, keyed by the accessed name.
                if let Some(ml) = layout.members.iter().find(|m| m.name == member.name.unwrap()) {
                    bitfield = Some((ml.bit.unwrap_or(0), w as u32));
                }
            }
            level_ty = member.ty.clone();
        }
        // C17 §6.3.1.1: a counter-intuitive bit-field's expression
        // type is its integral promotion, NOT its declared type —
        // `unsigned int f : 7` reads as `int`, so `i % bit.u` is a
        // signed divide. Past 32 bits no int type suffices, so the
        // declared type stands (`long l : 40` reads as `long`,
        // matching GCC's full-width value).
        if let Some((_, width)) = &bitfield
            && *width <= 32
        {
            ty = if ty.is_unsigned_in(self.target.char_signed) {
                if *width >= 32 { Ty::UnsignedInt } else { Ty::Int }
            } else {
                Ty::Int
            };
        }
        // A member of a `const`-qualified object is itself `const`
        // (C17 §6.7.3p5): `const struct S s; s.x = 1;` fails, as does
        // `p->x = 1;` through a `const struct S *p`.
        if target_ty.is_const() {
            ty = Ty::qualified(TypeQualifiers::CONST, ty);
        }
        Ok(CheckedExpr {
            ty,
            span,
            kind: CheckedExprKind::Member {
                base: self.alloc(checked),
                path: self.alloc_slice(path),
                arrow,
                offset,
                bitfield,
                decl_ty,
            },
        })
    }

    /// Resolve `field` to a member path, descending into anonymous
    /// struct/union members (C11 §6.7.2.1p13). `visiting` guards
    /// pathological recursive types.
    pub(super) fn find_field(&self, id: StructId, field: SymbolU32, visiting: &mut Vec<StructId>) -> FieldHit {
        if visiting.contains(&id) {
            return FieldHit::Miss;
        }
        visiting.push(id);
        let result = self.find_field_inner(id, field, visiting);
        visiting.pop();
        result
    }

    fn find_field_inner(&self, id: StructId, field: SymbolU32, visiting: &mut Vec<StructId>) -> FieldHit {
        let def = &self.structs[id.0 as usize];
        if let Some(index) = def.members.iter().position(|m| m.name == Some(field)) {
            return FieldHit::Found(vec![index]);
        }
        let mut found: Option<Vec<usize>> = None;
        for (index, member) in def.members.iter().enumerate() {
            if member.name.is_some() {
                continue;
            }
            let Ty::Struct(inner) = member.ty.unqualified() else {
                continue;
            };
            if !self.structs.get(inner.0 as usize).is_some_and(|d| d.complete) {
                continue;
            }
            match self.find_field(*inner, field, visiting) {
                FieldHit::Miss => {}
                FieldHit::Ambiguous => return FieldHit::Ambiguous,
                FieldHit::Found(mut sub) => {
                    if found.is_some() {
                        return FieldHit::Ambiguous;
                    }
                    sub.insert(0, index);
                    found = Some(sub);
                }
            }
        }
        match found {
            Some(path) => FieldHit::Found(path),
            None => FieldHit::Miss,
        }
    }

    /// Check a `_Generic` selection (C11 §6.5.1.1): the controlling
    /// expression decays, then the first compatible type-name wins,
    /// else `default` (which must exist). Duplicate type-names and a
    /// second `default` are constraint violations. The result has the
    /// selected expression's type and is never an lvalue.
    pub(super) fn check_generic(&self, ctrl: &Expr<'a>, assocs: &[GenericAssoc<'a>], interner: &Interner, span: Span) -> Result<CheckedExpr<'a>, CompileError> {
        let ctrl = self.decay_checked(self.check_expr(ctrl, interner)?);
        let (index, checked) = self.check_generic_assocs(&ctrl.ty, assocs, interner, span)?;
        let ty = checked[index].1.ty.clone();
        Ok(CheckedExpr {
            ty,
            span,
            kind: CheckedExprKind::Generic {
                ctrl: self.alloc(ctrl),
                index,
                assocs: self.alloc_slice(checked),
            },
        })
    }

    /// C2y `_Generic ( type-name , ... )`: the type operand replaces the
    /// controlling expression, so no lvalue conversion or evaluation is
    /// involved.
    pub(super) fn check_generic_ty(&self, ty: &Ty, assocs: &[GenericAssoc<'a>], interner: &Interner, span: Span) -> Result<CheckedExpr<'a>, CompileError> {
        let (index, checked) = self.check_generic_assocs(ty, assocs, interner, span)?;
        let selected_ty = checked[index].1.ty.clone();
        Ok(CheckedExpr {
            ty: selected_ty,
            span,
            kind: CheckedExprKind::GenericTy {
                ty: ty.clone(),
                index,
                assocs: self.alloc_slice(checked),
            },
        })
    }

    /// Resolve the selected association for a controlling type. The
    /// first compatible type-name wins, else `default` (which must
    /// exist). Duplicate type-names and a second `default` are
    /// constraint violations.
    fn check_generic_assocs(&self, ctrl_ty: &Ty, assocs: &[GenericAssoc<'a>], interner: &Interner, span: Span) -> Result<(usize, Vec<CheckedGenericAssoc<'a>>), CompileError> {
        let mut checked: Vec<CheckedGenericAssoc<'a>> = Vec::with_capacity(assocs.len());
        let mut default = None;
        let mut selected = None;
        for assoc in assocs {
            let expr = self.check_expr(assoc.expr, interner)?;
            match &assoc.ty {
                None => {
                    if default.replace(checked.len()).is_some() {
                        return Err(CompileError::new("duplicate `default` in `_Generic`", assoc.span));
                    }
                }
                Some(ty) => {
                    if checked
                        .iter()
                        .filter_map(|(t, _)| t.as_ref())
                        .any(|previous| types_compatible(previous, ty) || self.enum_repr_pair(previous, ty))
                    {
                        return Err(CompileError::new("duplicate type in `_Generic`", assoc.span));
                    }
                    if selected.is_none() && (types_compatible(ctrl_ty, ty) || self.enum_repr_pair(ctrl_ty, ty)) {
                        selected = Some(checked.len());
                    }
                }
            }
            checked.push((assoc.ty.clone(), expr));
        }
        let index = selected.or(default).ok_or_else(|| CompileError::new("no matching generic association", span))?;
        Ok((index, checked))
    }

    /// Byte offset of a `__builtin_offsetof(TYPE, .a.b[i])` designator
    /// (GCC's `offsetof`): each `.field` descends through the current
    /// struct or union (anonymous members included), each `[i]` steps
    /// into a member array. Bit-fields have no addressable offset and
    /// are rejected, like GCC.
    ///
    /// A constant index folds into the byte offset; a runtime one is
    /// the GCC extension, lowered to `prefix + i * sizeof(elem)` as
    /// plain arithmetic (returned as the second component) so any
    /// context that truly needs a constant still rejects it.
    pub(super) fn check_offsetof(&self, ty: &Ty, designators: &[Designator<'a>], interner: &Interner, span: Span) -> Result<(u64, Option<&'a CheckedExpr<'a>>), CompileError> {
        let Ty::Struct(_) = ty.unqualified() else {
            return Err(CompileError::new("`offsetof` needs a struct or union type", span));
        };
        if !self.is_complete(ty) {
            return Err(CompileError::new("`offsetof` of an incomplete type", span));
        }
        let mut cur = ty.clone();
        let mut offset: u64 = 0;
        let mut runtime: Option<&'a CheckedExpr<'a>> = None;
        let mut visiting = Vec::new();
        for designator in designators {
            match designator {
                Designator::Field { name, span } => {
                    let Ty::Struct(cid) = cur.unqualified() else {
                        return Err(CompileError::new("invalid `.field` designator in `offsetof`", *span));
                    };
                    let path = match self.find_field(*cid, *name, &mut visiting) {
                        FieldHit::Found(path) => self.alloc_slice(path),
                        FieldHit::Miss => return Err(self.no_member_error(*cid, *name, *span, interner)),
                        FieldHit::Ambiguous => {
                            let text = interner.resolve(*name).unwrap_or("?");
                            return Err(CompileError::new(format!("ambiguous member '{text}' (found in several anonymous members)"), *span).with_code(DiagCode::AmbiguousMember));
                        }
                    };
                    let mut at = *cid;
                    let mut final_is_bitfield = false;
                    for &index in path {
                        let layout = self
                            .struct_layout(at, interner)
                            .ok_or_else(|| CompileError::new("cannot compute layout for `offsetof`", *span))?;
                        // `member_offsets` runs parallel to the
                        // definition's members (anonymous members and
                        // unnamed widths included), so the path index
                        // addresses it directly.
                        let off = layout
                            .member_offsets
                            .get(index)
                            .copied()
                            .ok_or_else(|| CompileError::new("cannot compute layout for `offsetof`", *span))?;
                        offset = offset.checked_add(off).ok_or_else(|| CompileError::new("cannot compute layout for `offsetof`", *span))?;
                        let member = &self.structs[at.0 as usize].members[index];
                        final_is_bitfield = member.bitfield.is_some();
                        cur = member.ty.clone();
                        if let Ty::Struct(next) = cur.unqualified() {
                            at = *next;
                        }
                    }
                    if final_is_bitfield {
                        return Err(CompileError::new("`offsetof` of bit-field", *span));
                    }
                }
                Designator::Index { index, span } => {
                    let Ty::Array { elem, .. } = cur.unqualified() else {
                        return Err(CompileError::new("invalid `[i]` designator in `offsetof`", *span));
                    };
                    if !is_integer(&index.ty) {
                        return Err(CompileError::new("array designator must have integer type", *span));
                    }
                    let elem_size = self
                        .type_size(elem, interner)
                        .ok_or_else(|| CompileError::new("cannot compute layout for `offsetof`", *span))?;
                    match crate::eval::eval_const(index, self, interner) {
                        Some(crate::eval::Value::Int(n)) if n >= 0 => {
                            offset = offset
                                .checked_add(
                                    (n as u64)
                                        .checked_mul(elem_size)
                                        .ok_or_else(|| CompileError::new("cannot compute layout for `offsetof`", *span))?,
                                )
                                .ok_or_else(|| CompileError::new("cannot compute layout for `offsetof`", *span))?;
                        }
                        // A negative constant index stays rejected like GCC.
                        Some(crate::eval::Value::Int(_)) => {
                            return Err(CompileError::new("offsetof index is not an integer constant expression", *span));
                        }
                        None => {
                            let size_ty = self.target.size_type();
                            let idx = self.convert(self.decay_checked(index.clone()), size_ty.clone());
                            let mul = CheckedExpr {
                                ty: size_ty.clone(),
                                span: *span,
                                kind: CheckedExprKind::Binary(
                                    BinaryOp::Mul,
                                    self.alloc(idx),
                                    self.alloc(CheckedExpr {
                                        ty: size_ty.clone(),
                                        span: *span,
                                        kind: CheckedExprKind::SizeofTy(elem.as_ref().clone()),
                                    }),
                                ),
                            };
                            runtime = Some(match runtime {
                                None => self.alloc(mul),
                                Some(prev) => self.alloc(CheckedExpr {
                                    ty: size_ty.clone(),
                                    span: *span,
                                    kind: CheckedExprKind::Binary(BinaryOp::Add, prev, self.alloc(mul)),
                                }),
                            });
                        }
                        _ => {
                            return Err(CompileError::new("offsetof index is not an integer constant expression", *span));
                        }
                    }
                    cur = elem.as_ref().clone();
                }
                Designator::AnonField { span, .. } => {
                    return Err(CompileError::new("invalid `.field` designator in `offsetof`", *span));
                }
            }
        }
        Ok((offset, runtime))
    }

    pub(super) fn check_cast(&self, ty: &Ty, operand: &Expr<'a>, interner: &Interner, span: Span) -> Result<CheckedExpr<'a>, CompileError> {
        let operand = self.decay_checked(self.check_expr(operand, interner)?);
        // An opaque intrinsic's result type is a guess (see
        // `Ia32Op::OpaqueIntrinsic`): a cast from it takes the
        // target type unconditionally, and lowering rejects the
        // call if it is reached.
        if matches!(operand.kind, CheckedExprKind::Ia32 { op: Ia32Op::OpaqueIntrinsic, .. }) {
            return Ok(CheckedExpr {
                ty: ty.clone(),
                span,
                kind: CheckedExprKind::Cast {
                    ty: ty.clone(),
                    expr: self.alloc(operand),
                },
            });
        }
        // `(void)e` discards the value: legal for any operand, including
        // a `void` one (EDG lowerings wrap `void` calls this way).
        if ty.unqualified() == &Ty::Void {
            return Ok(CheckedExpr {
                ty: ty.clone(),
                span,
                kind: CheckedExprKind::Cast {
                    ty: ty.clone(),
                    expr: self.alloc(operand),
                },
            });
        }
        let target_nullptr = matches!(ty.unqualified(), Ty::Nullptr);
        let operand_nullptr = matches!(operand.ty.unqualified(), Ty::Nullptr);
        if target_nullptr {
            let null_operand = operand_nullptr
                || (is_integer(&operand.ty) && matches!(crate::eval::eval_const(&operand, self, interner), Some(crate::eval::Value::Int(0))))
                || (is_void_ptr(&operand.ty) && self.is_null_pointer_constant(&operand, interner));
            if !null_operand {
                return Err(CompileError::new("cannot cast to `nullptr_t` from a non-null pointer constant", span));
            }
            return Ok(CheckedExpr {
                ty: ty.clone(),
                span,
                kind: CheckedExprKind::Cast {
                    ty: ty.clone(),
                    expr: self.alloc(operand),
                },
            });
        }
        if operand_nullptr {
            if !matches!(ty.unqualified(), Ty::Pointer { .. } | Ty::Bool) {
                return Err(CompileError::new("cannot cast `nullptr_t` to a non-pointer type", span));
            }
            return Ok(CheckedExpr {
                ty: ty.clone(),
                span,
                kind: CheckedExprKind::Cast {
                    ty: ty.clone(),
                    expr: self.alloc(operand),
                },
            });
        }
        // GNU vector casts: between vectors of the same size, and
        // between a vector and an arithmetic scalar of the same size —
        // the bits move untouched (`(__m64)__i` in mmintrin.h). Scalars
        // keep the ordinary scalar-cast rules below.
        if (is_vector(&operand.ty) || is_vector(ty))
            && !is_complex(&operand.ty)
            && !is_complex(ty)
            && (is_arithmetic(&operand.ty) || is_vector(&operand.ty))
            && (is_arithmetic(ty) || is_vector(ty))
            && self.type_size(&operand.ty, interner) == self.type_size(ty, interner)
        {
            return Ok(CheckedExpr {
                ty: ty.clone(),
                span,
                kind: CheckedExprKind::Cast {
                    ty: ty.clone(),
                    expr: self.alloc(operand),
                },
            });
        }
        // Scalar-to-vector cast splats the scalar across the lanes
        // (`(__vector signed int)(-1)` in Sony's vector headers),
        // converting to the element type first when they differ.
        if is_vector(ty) && is_arithmetic(&operand.ty) && !is_vector(&operand.ty) && !is_complex(&operand.ty) && !is_complex(ty) {
            let Ty::Vector { elem, .. } = ty.unqualified() else { unreachable!() };
            let elem = (**elem).clone();
            let operand = if types_compatible(operand.ty.unqualified(), elem.unqualified()) {
                operand
            } else {
                CheckedExpr {
                    ty: elem.clone(),
                    span,
                    kind: CheckedExprKind::Cast {
                        ty: elem.clone(),
                        expr: self.alloc(operand),
                    },
                }
            };
            return Ok(CheckedExpr {
                ty: ty.clone(),
                span,
                kind: CheckedExprKind::Splat { expr: self.alloc(operand) },
            });
        }
        if is_scalar(&operand.ty) && is_scalar(ty) {
            // Complex converts only with arithmetic: neither side of a
            // complex/pointer cast is meaningful.
            let complex = is_complex(&operand.ty) || is_complex(ty);
            let pointer = matches!(operand.ty.unqualified(), Ty::Pointer { .. }) || matches!(ty.unqualified(), Ty::Pointer { .. });
            if complex && pointer {
                return Err(CompileError::new("invalid operands to cast", span));
            }
            return Ok(CheckedExpr {
                ty: ty.clone(),
                span,
                kind: CheckedExprKind::Cast {
                    ty: ty.clone(),
                    expr: self.alloc(operand),
                },
            });
        }
        // A cast to a compatible struct/union type is a no-op, like
        // GCC (`(struct S)s`, qualified or not); the value's
        // representation is unchanged.
        if matches!(ty.unqualified(), Ty::Struct(_)) && types_compatible(ty.unqualified(), operand.ty.unqualified()) {
            return Ok(CheckedExpr {
                ty: ty.clone(),
                span,
                kind: CheckedExprKind::Cast {
                    ty: ty.clone(),
                    expr: self.alloc(operand),
                },
            });
        }
        // A cast to a union type is a GNU extension ("cast to a union
        // type"): the operand's type must match one of the members, and
        // the value initializes that member. Desugar to a compound
        // literal so lowering reuses the initializer path.
        if let Ty::Struct(id) = ty.unqualified() {
            let def = &self.structs[id.0 as usize];
            if def.is_union {
                let matched = def.members.iter().find_map(|member| {
                    let name = member.name?;
                    let compatible = types_compatible(member.ty.unqualified(), operand.ty.unqualified()) || types_compatible(operand.ty.unqualified(), member.ty.unqualified());
                    compatible.then_some(name)
                });
                let Some(name) = matched else {
                    return Err(CompileError::new("cast to union type from type not present in union", span));
                };
                return Ok(CheckedExpr {
                    ty: ty.clone(),
                    span,
                    kind: CheckedExprKind::CompoundLiteral {
                        ty: ty.clone(),
                        init: self.alloc(Initializer::List {
                            items: self.alloc_slice([InitItem {
                                designators: self.alloc_slice([Designator::Field { name, span }]),
                                init: self.alloc(Initializer::Expr(operand)),
                                span,
                            }]),
                            span,
                        }),
                        storage: crate::parse::CompoundStorage::default(),
                    },
                });
            }
        }
        Err(CompileError::new("invalid operands to cast", span))
    }
}
