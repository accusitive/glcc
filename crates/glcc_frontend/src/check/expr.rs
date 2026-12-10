//! The expression dispatcher, assignment-compatible `return`, operand
//! validation for `sizeof`-family operators, and name/member suggestions.

use super::*;

impl<'a> Sema<'a> {
    /// The ordinary identifier whose spelling is closest to `name`,
    /// plus a noun for its kind (used in the suggestion). Candidates
    /// include bindings from scopes that have already closed (the
    /// scope archive), which the suggestion marks out-of-scope.
    fn similar_symbol(&self, name: SymbolU32, interner: &Interner) -> Option<(DeclId, String)> {
        let needle = interner.resolve(name)?;
        let best = did_you_mean(needle, self.visible_symbols().filter_map(|symbol| interner.resolve(symbol)))?;
        let symbol = self.visible_symbols().find(|symbol| interner.resolve(*symbol) == Some(best))?;
        let (id, live) = match self.lookup_symbol(symbol) {
            Some(id) => (id, true),
            // The closest spelling only binds in scopes that have
            // already closed; still worth pointing at.
            None => (self.archived_symbol(symbol)?, false),
        };
        let kind = match self.decls[id.0 as usize].kind {
            BindingKind::Typedef => "type",
            BindingKind::Func => "function",
            BindingKind::Var => "variable",
            BindingKind::EnumConst { .. } => "enum constant",
        };
        let noun = if live {
            match kind {
                "enum constant" => "an enum constant".to_string(),
                other => format!("a {other}"),
            }
        } else {
            format!("an out-of-scope {kind}")
        };
        Some((id, noun))
    }

    /// Member names reachable from `id`, descending through anonymous
    /// struct/union members (which promote their members).
    fn collect_field_candidates(&self, id: StructId, out: &mut Vec<(SymbolU32, Span)>, visiting: &mut Vec<StructId>) {
        if visiting.contains(&id) {
            return;
        }
        let Some(def) = self.structs.get(id.0 as usize) else {
            return;
        };
        visiting.push(id);
        for member in &def.members {
            match member.name {
                Some(name) => out.push((name, member.span)),
                None => {
                    if let Ty::Struct(inner) = member.ty.unqualified() {
                        self.collect_field_candidates(*inner, out, visiting);
                    }
                }
            }
        }
        visiting.pop();
    }

    fn similar_field(&self, id: StructId, name: SymbolU32, interner: &Interner) -> Option<(SymbolU32, Span)> {
        let needle = interner.resolve(name)?;
        let mut candidates = Vec::new();
        self.collect_field_candidates(id, &mut candidates, &mut Vec::new());
        let best = did_you_mean(needle, candidates.iter().filter_map(|(symbol, _)| interner.resolve(*symbol)))?;
        candidates.into_iter().find(|(symbol, _)| interner.resolve(*symbol) == Some(best))
    }

    pub(super) fn no_member_error(&self, id: StructId, name: SymbolU32, span: Span, interner: &Interner) -> CompileError {
        let text = interner.resolve(name).unwrap_or("?");
        let mut err = CompileError::new(format!("no member named '{text}'"), span).with_code(DiagCode::NoSuchMember);
        if let Some((similar, similar_span)) = self.similar_field(id, name, interner) {
            let similar = interner.resolve(similar).unwrap_or("?");
            err = err
                .with_secondary(similar_span, format!("`{similar}` is defined here"))
                .with_help(format!("a field with a similar name exists: `{similar}`"));
        }
        err
    }

    /// Check a `return` value against the enclosing function's return
    /// type, converting as if by assignment. In a `void` function the
    /// value is legal only when it is itself `void` (`return f();`,
    /// C17 §6.8.6.4p1); anything else is a constraint violation.
    pub fn check_return(&self, ret: &Ty, expr: &Expr<'a>, interner: &Interner) -> Result<CheckedExpr<'a>, CompileError> {
        let checked = self.check_expr(expr, interner)?;
        if ret.unqualified() == &Ty::Void {
            if checked.ty.unqualified() == &Ty::Void {
                return Ok(checked);
            }
            return Err(CompileError::new("return with a value in void function", expr.span()));
        }
        self.convert_for_assignment(ret, checked, interner)
    }

    /// Annotate an expression with types, inserting conversions. Takes the
    /// interner for identifier spellings in diagnostics; Sema itself
    /// stays interner-free.
    pub fn check_expr(&self, expr: &Expr<'a>, interner: &Interner) -> Result<CheckedExpr<'a>, CompileError> {
        let span = expr.span();
        match expr {
            Expr::Ident { name, .. } => {
                let Some(id) = self.lookup_symbol(*name) else {
                    let text = interner.resolve(*name).unwrap_or("?");
                    let mut err = CompileError::new(format!("use of undeclared identifier '{text}'"), span).with_code(DiagCode::UndeclaredIdentifier);
                    if let Some((id, kind)) = self.similar_symbol(*name, interner) {
                        let binding = &self.decls[id.0 as usize];
                        if let Some(similar) = binding.name.and_then(|symbol| interner.resolve(symbol)) {
                            err = err
                                .with_secondary(binding.span, format!("`{similar}` is defined here"))
                                .with_help(format!("{kind} with a similar name exists: `{similar}`"));
                        }
                    }
                    return Err(err);
                };
                let binding = &self.decls[id.0 as usize];
                if binding.kind == BindingKind::Typedef {
                    let text = interner.resolve(*name).unwrap_or("?");
                    return Err(CompileError::new(format!("typedef name '{text}' used as a value"), span).with_code(DiagCode::TypedefUsedAsValue));
                }
                if self.std_attrs.get(&id).is_some_and(|attrs| attrs.contains(StdAttributes::DEPRECATED)) {
                    let text = interner.resolve(*name).unwrap_or("?");
                    self.warnings.borrow_mut().push(CompileError::warning(format!("'{text}' is deprecated"), span));
                }
                Ok(CheckedExpr {
                    ty: binding.ty.clone(),
                    span,
                    kind: CheckedExprKind::Ident(id),
                })
            }
            Expr::Int { lit, .. } => {
                // C2y's `0o`/`0O` octal spelling; GNU and clang accept
                // it as an extension in older dialects.
                if lit.radix == crate::lexer::Radix::Oct
                    && interner.resolve(lit.spelling).is_some_and(|s| s.starts_with("0o") || s.starts_with("0O"))
                    && !(self.lang.standard_includes(crate::lang::Std::C2y) || self.lang.gnu || self.lang.clang)
                {
                    return Err(CompileError::new("`0o` octal constants require C2y", span));
                }
                // The type comes from the value, not the suffix alone:
                // decimal `3000000000` is `long`, hex `0xFFFFFFFF` is
                // `unsigned int` (C17 §6.4.4.1). A GNU imaginary suffix
                // (`1i`) makes the value the imaginary part of a
                // complex number over that same type.
                let (ty, _) = crate::eval::int_constant(lit, interner, self.target.long_size).ok_or_else(|| CompileError::new("integer constant out of range", span))?;
                let ty = if lit.imag { Ty::Complex(Box::new(ty)) } else { ty };
                Ok(CheckedExpr {
                    ty,
                    span,
                    kind: CheckedExprKind::Int(*lit),
                })
            }
            Expr::Float { lit, .. } => {
                let base = match lit.suffix {
                    FloatSuffix::None => Ty::Double,
                    FloatSuffix::F => Ty::Float,
                    FloatSuffix::L => Ty::LongDouble,
                    FloatSuffix::F16 => Ty::Float16,
                    FloatSuffix::F128 => Ty::Float128,
                };
                // A GNU imaginary suffix (`1.0i`, `1.0fi`) makes the
                // value the imaginary part of a complex number.
                let ty = if lit.imag { Ty::Complex(Box::new(base)) } else { base };
                Ok(CheckedExpr {
                    ty,
                    span,
                    kind: CheckedExprKind::Float(*lit),
                })
            }
            // A narrow character constant checks as `int` (C17
            // §6.4.4.4p10); prefixed ones take their provided type
            // (`wchar_t` for `L`, `char16_t`/`char32_t` for `u`/`U`).
            Expr::Char { lit, .. } => {
                if lit.prefix == CharPrefix::U8 && !self.lang.standard_includes(crate::lang::Std::C23) {
                    return Err(CompileError::new("u8 character constants need C23", span));
                }
                Ok(CheckedExpr {
                    ty: match lit.prefix {
                        CharPrefix::None => Ty::Int,
                        CharPrefix::L => self.target.wchar().ty(),
                        CharPrefix::SmallU => Ty::UnsignedShort,
                        CharPrefix::BigU => Ty::UnsignedInt,
                        CharPrefix::U8 => Ty::UnsignedChar,
                    },
                    span,
                    kind: CheckedExprKind::Char(*lit),
                })
            }
            // Array of the literal's element type (`char` for narrow,
            // `int` for `L`, ...), bounded by its escape-aware element
            // count plus the NUL (`sizeof "ab"` is 3, including in
            // lowering, which reads the type rather than folding). A
            // malformed spelling keeps the incomplete type for the
            // caller to reject.
            Expr::Str { parts, .. } => Ok(CheckedExpr {
                ty: Ty::Array {
                    elem: Box::new(self.string_elem_ty(parts).unwrap_or(Ty::Char)),
                    quals: TypeQualifiers::empty(),
                    bound: crate::eval::string_length(parts, interner).map(|len| ArrayBound::Fixed(len + 1)),
                },
                span,
                kind: CheckedExprKind::Str(parts),
            }),
            Expr::Unary { op, operand, .. } => self.check_unary(*op, operand, interner, span),
            Expr::Binary { op, lhs, rhs, .. } => self.check_binary(*op, lhs, rhs, interner, span),
            Expr::Assign { op, lhs, rhs, .. } => self.check_assign(*op, lhs, rhs, interner, span),
            Expr::Ternary { cond, then, els, .. } => self.check_ternary(cond, then, els, interner, span),
            Expr::Elvis { cond, els, .. } => self.check_elvis(cond, els, interner, span),
            Expr::Call { func, args, .. } => self.check_call(func, args, interner, span),
            Expr::Subscript { base, index, .. } => self.check_subscript(base, index, interner, span),
            Expr::Member { base, field, arrow, .. } => self.check_member(base, *field, *arrow, interner, span),
            Expr::Cast { ty, expr: operand, .. } => self.check_cast(ty, operand, interner, span),
            Expr::Generic { ctrl, assocs, .. } => self.check_generic(ctrl, assocs, interner, span),
            Expr::GenericTy { ty, assocs, .. } => self.check_generic_ty(ty, assocs, interner, span),
            Expr::VaArg { ap, ty, .. } => {
                let ap = self.decay_checked(self.check_expr(ap, interner)?);
                // MSVC's `va_list` is a plain `char *` (and the backend
                // models it so on Windows), so pointers count there too.
                let va_list = ap.ty == Ty::BuiltinVaList || (self.target.os == Os::Windows && matches!(ap.ty, Ty::Pointer { .. }));
                if !va_list {
                    return Err(CompileError::new("`va_arg` needs a `va_list` argument", ap.span));
                }
                // The type must be a complete object type (neither
                // `void`, a function, nor an array). Promotable types
                // (`char`, `float`) stay accepted like GCC, which only
                // warns for those.
                match ty {
                    Ty::Void | Ty::Func { .. } | Ty::Array { .. } => {
                        return Err(CompileError::new("invalid type in `va_arg`", span));
                    }
                    t if !self.is_complete(t) => {
                        return Err(CompileError::new("invalid type in `va_arg`", span));
                    }
                    _ => {}
                }
                Ok(CheckedExpr {
                    ty: ty.clone(),
                    span,
                    kind: CheckedExprKind::VaArg {
                        ap: self.alloc(ap),
                        ty: ty.clone(),
                    },
                })
            }
            Expr::Offsetof { ty, designators, .. } => {
                let (offset, runtime) = self.check_offsetof(ty, designators, interner, span)?;
                let size_ty = self.target.size_type();
                // A runtime index keeps the folded prefix in the
                // `Offsetof` node and adds the index terms as ordinary
                // arithmetic, so lowering needs no new node kind.
                let kind = match runtime {
                    None => CheckedExprKind::Offsetof { ty: ty.clone(), offset },
                    Some(term) => CheckedExprKind::Binary(
                        BinaryOp::Add,
                        self.alloc(CheckedExpr {
                            ty: size_ty.clone(),
                            span,
                            kind: CheckedExprKind::Offsetof { ty: ty.clone(), offset },
                        }),
                        term,
                    ),
                };
                Ok(CheckedExpr { ty: size_ty, span, kind })
            }
            Expr::StmtExpr { items, .. } => {
                // Items checked inline at parse (declarations declared,
                // statements checked); the value is the last expression
                // statement, if any — `void` otherwise. Labels around it
                // do not hide the value (see `parse::stmt_expr_value`).
                let ty = match crate::parse::stmt_expr_value(items) {
                    Some(expr) => expr.ty.clone(),
                    None => Ty::Void,
                };
                Ok(CheckedExpr {
                    ty,
                    span,
                    kind: CheckedExprKind::StmtExpr { items },
                })
            }
            Expr::CompoundLiteral { ty, init, storage, .. } => {
                // An array of unknown size completes from the
                // initializer (see `complete_compound_ty`), like a
                // declaration's `[]` does.
                let ty = self.complete_compound_ty(ty, init, interner);
                // Constraints (C17 §6.5.2.5p1): a complete object type,
                // never variably modified and never a function (GCC's
                // message is kept verbatim). `void` and other bad
                // shapes fail in the initializer check below.
                if matches!(ty.unqualified(), Ty::Func { .. }) {
                    return Err(CompileError::new("compound literal has function type", span));
                }
                if self.is_variably_modified(&ty) {
                    return Err(CompileError::new("variable-sized object may not be initialized", span));
                }
                if !self.is_complete(&ty) || matches!(ty.unqualified(), Ty::Array { bound: None, .. }) {
                    return Err(CompileError::new("compound literal of incomplete type", span));
                }
                let init = self.check_initializer(&ty, init, interner)?;
                if !storage.is_automatic() && !crate::eval::initializer_is_constant(&init, self, interner) {
                    return Err(CompileError::new("initializer element is not constant", span));
                }
                Ok(CheckedExpr {
                    ty: ty.clone(),
                    span,
                    kind: CheckedExprKind::CompoundLiteral {
                        ty: ty.clone(),
                        init: self.alloc(init),
                        storage: *storage,
                    },
                })
            }
            Expr::SizeofExpr { expr: operand, .. } => {
                // The operand still checks (undeclared names must error);
                // `sizeof` itself needs a complete, non-void type — a
                // variable-length array keeps its node but never folds.
                let operand = self.check_expr(operand, interner)?;
                self.check_sizeof_operand(&operand.ty, operand.span)?;
                Ok(CheckedExpr {
                    ty: self.target.size_type(),
                    span,
                    kind: CheckedExprKind::SizeofExpr(self.alloc(operand)),
                })
            }
            Expr::SizeofTy { ty, .. } => {
                self.check_sizeof_operand(ty, span)?;
                Ok(CheckedExpr {
                    ty: self.target.size_type(),
                    span,
                    kind: CheckedExprKind::SizeofTy(ty.clone()),
                })
            }
            Expr::CountofExpr { expr: operand, .. } => {
                let operand = self.check_expr(operand, interner)?;
                self.check_countof_operand(&operand.ty, operand.span)?;
                Ok(CheckedExpr {
                    ty: self.target.size_type(),
                    span,
                    kind: CheckedExprKind::CountofExpr(self.alloc(operand)),
                })
            }
            Expr::CountofTy { ty, .. } => {
                self.check_countof_operand(ty, span)?;
                Ok(CheckedExpr {
                    ty: self.target.size_type(),
                    span,
                    kind: CheckedExprKind::CountofTy(ty.clone()),
                })
            }
            Expr::StaticAssert { .. } => Ok(CheckedExpr {
                ty: Ty::Void,
                span,
                kind: CheckedExprKind::StaticAssert,
            }),
            Expr::AlignofTy { ty, .. } => {
                self.check_alignof_operand(ty, span)?;
                Ok(CheckedExpr {
                    ty: self.target.size_type(),
                    span,
                    kind: CheckedExprKind::AlignofTy(ty.clone()),
                })
            }
            Expr::AlignofExpr { expr: operand, .. } => {
                // The operand still checks (undeclared names must error).
                let operand = self.check_expr(operand, interner)?;
                self.check_alignof_operand(&operand.ty, operand.span)?;
                Ok(CheckedExpr {
                    ty: self.target.size_type(),
                    span,
                    kind: CheckedExprKind::AlignofExpr(self.alloc(operand)),
                })
            }
            Expr::LabelAddr { label, .. } => Ok(CheckedExpr {
                ty: Ty::Pointer {
                    qualifiers: TypeQualifiers::empty(),
                    size: PtrSize::Default,
                    pointee: Box::new(Ty::Void),
                },
                span,
                kind: CheckedExprKind::LabelAddr(*label),
            }),
        }
    }

    /// Validate a `sizeof` operand's type. `void` and functions have no
    /// size in C, but GNU sizes them 1 (`sizeof(void)`, `sizeof f` for
    /// a function `f`) with a warning; incomplete types have no known
    /// size yet and stay errors.
    fn check_sizeof_operand(&self, ty: &Ty, span: Span) -> Result<(), CompileError> {
        match ty.unqualified() {
            Ty::Func { .. } => {
                self.warnings
                    .borrow_mut()
                    .push(CompileError::new("invalid application of `sizeof` to a function type", span));
                return Ok(());
            }
            Ty::Void => {
                self.warnings
                    .borrow_mut()
                    .push(CompileError::warning("invalid application of `sizeof` to a void type", span));
                return Ok(());
            }
            _ => {}
        }
        if !self.is_complete(ty) {
            return Err(CompileError::new("invalid application of `sizeof` to an incomplete type", span));
        }
        Ok(())
    }

    /// Validate a `_Countof` operand: a complete array type, with a
    /// known or variable top-level extent (but not `[]` or `[*]`).
    fn check_countof_operand(&self, ty: &Ty, span: Span) -> Result<(), CompileError> {
        match ty.unqualified() {
            Ty::Array {
                bound: Some(ArrayBound::Fixed(_) | ArrayBound::Vla(_)),
                ..
            } => Ok(()),
            Ty::Array {
                bound: Some(ArrayBound::Star) | None,
                ..
            } => Err(CompileError::new("invalid application of `_Countof` to an incomplete type", span)),
            _ => Err(CompileError::new("`_Countof` requires an argument of array type", span)),
        }
    }

    /// Validate a `__alignof__` operand's type: functions have no
    /// alignment, and incomplete types have no known alignment yet.
    /// `void` is allowed and aligns to 1 (GNU `__alignof__(void)`).
    fn check_alignof_operand(&self, ty: &Ty, span: Span) -> Result<(), CompileError> {
        // `void` is not a complete type but does align to 1 (GNU), and
        // a function type aligns to 1 as well (its `aligned` attribute
        // is reported through `align_of_expr`).
        if matches!(ty.unqualified(), Ty::Void | Ty::Func { .. }) {
            return Ok(());
        }
        if !self.is_complete(ty) {
            return Err(CompileError::new("invalid application of `__alignof__` to an incomplete type", span));
        }
        Ok(())
    }
}
