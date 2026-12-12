use super::*;
use smallvec::SmallVec;

mod altivec;
mod assign;
mod binary;
mod call;
mod convert;
mod lvalue;
mod shuffle;
mod ternary;
mod unary;

impl<'s, 'i> Lowerer<'s, 'i> {
    /// Rvalue of an expression as a MIR value.
    pub(crate) fn expr_value(
        &self,
        module: &mut mir::ModuleBuilder,
        func: &mut mir::Function,
        frame: &mut Frame,
        funcs: &HashMap<fe::sema::DeclId, mir::Func>,
        externs: &HashMap<fe::sema::DeclId, mir::Extern>,
        globals: &HashMap<fe::sema::DeclId, mir::Global>,
        expr: &fe::check::CheckedExpr,
    ) -> mir::Value {
        let value = self.expr_value_inner(module, func, frame, funcs, externs, globals, expr);
        self.normalize_bitint(func, frame, value, &expr.ty)
    }

    /// Lower rvalues left to right, for argument lists and other
    /// statement-shaped operand lists.
    pub(crate) fn expr_values(
        &self,
        module: &mut mir::ModuleBuilder,
        func: &mut mir::Function,
        frame: &mut Frame,
        funcs: &HashMap<fe::sema::DeclId, mir::Func>,
        externs: &HashMap<fe::sema::DeclId, mir::Extern>,
        globals: &HashMap<fe::sema::DeclId, mir::Global>,
        exprs: &[fe::check::CheckedExpr],
    ) -> Vec<mir::Value> {
        exprs.iter().map(|expr| self.expr_value(module, func, frame, funcs, externs, globals, expr)).collect()
    }

    /// `expr_value` without the `_BitInt` normalization wrapper; every
    /// recursive value request goes through the wrapper above.
    pub(crate) fn expr_value_inner(
        &self,
        module: &mut mir::ModuleBuilder,
        func: &mut mir::Function,
        frame: &mut Frame,
        funcs: &HashMap<fe::sema::DeclId, mir::Func>,
        externs: &HashMap<fe::sema::DeclId, mir::Extern>,
        globals: &HashMap<fe::sema::DeclId, mir::Global>,
        expr: &fe::check::CheckedExpr,
    ) -> mir::Value {
        let mir_ty = lower_ty(&expr.ty, self.sema, self.interner);
        match &expr.kind {
            fe::check::CheckedExprKind::Int(_) | fe::check::CheckedExprKind::Char(_) | fe::check::CheckedExprKind::Float(_) => {
                // A GNU imaginary literal (`1i`, `1.0i`) is an
                // `Int`/`Float` node with complex type: zero real
                // part, literal imaginary part.
                if is_complex(&expr.ty) {
                    return self.complex_literal(func, frame, expr);
                }
                let folded = fe::eval::eval_const(expr, self.sema, self.interner).unwrap_or_else(|| panic!("literal must fold"));
                func.push_const(self.const_of_folded(&folded, &mir_ty))
            }
            fe::check::CheckedExprKind::Ident(id) => {
                let binding = &self.sema.decls[id.0 as usize];
                match binding.kind {
                    fe::sema::BindingKind::EnumConst { value } => self.iconst(func, int_bits(&mir_ty), value),
                    fe::sema::BindingKind::Func => {
                        if let Some(target) = funcs.get(id) {
                            let target = *target;
                            self.emit(func, frame, mir::InstKind::FuncAddr { func: target }, mir_ty)
                        } else {
                            // Prototype-only functions are foreign
                            // imports; their address is an import
                            // address like any other.
                            let Some(target) = externs.get(id) else {
                                let binding = &self.sema.decls[id.0 as usize];
                                let name = binding.name.and_then(|n| self.interner.resolve(n)).unwrap_or("<anon>");
                                panic!("address of undefined function '{name}'");
                            };
                            let target = *target;
                            self.emit(func, frame, mir::InstKind::ExternAddr { target }, mir_ty)
                        }
                    }
                    fe::sema::BindingKind::Var => {
                        if let Some(reg) = self.register_var_slotless(frame, *id) {
                            if matches!(mir_ty, mir::Ty::Struct { .. } | mir::Ty::Array { .. }) {
                                panic!("register variable `{reg}` of aggregate type is not supported");
                            }
                            return self.emit(func, frame, mir::InstKind::ReadRegister { reg }, mir_ty);
                        }
                        let addr = self.place_of_var(func, frame, globals, *id);
                        let array = self.expr_denotes_array(expr);
                        self.rvalue_of_place(func, frame, addr, array, mir_ty, access_volatile(expr, &self.sema.decls))
                    }
                    _ => panic!("identifier is not a value"),
                }
            }
            fe::check::CheckedExprKind::Cast { ty, expr: inner } | fe::check::CheckedExprKind::Convert { expr: inner, ty } => {
                // A cast of a constant folds through constant
                // evaluation (GCC folds out-of-range float-to-int
                // by saturating; the runtime conversion would wrap
                // or trap instead).
                if let Some(v) = fe::eval::eval_const(expr, self.sema, self.interner) {
                    match &v {
                        fe::eval::Value::Int(n) if matches!(mir_ty, mir::Ty::Int { .. }) => {
                            return self.iconst(func, int_bits(&mir_ty), *n);
                        }
                        fe::eval::Value::Float(f) if matches!(mir_ty, mir::Ty::Float(_)) => {
                            let kind = float_kind(&mir_ty);
                            return func.push_const(mir::Const::Float { kind, bits: float_bits(*f, &mir_ty) });
                        }
                        _ => {}
                    }
                }
                let from_ty = &inner.ty;
                let from = self.expr_value(module, func, frame, funcs, externs, globals, inner);
                self.convert(func, frame, from, from_ty, ty)
            }
            fe::check::CheckedExprKind::Unary(op, inner) => self.lower_unary(module, func, frame, funcs, externs, globals, expr, op, inner, mir_ty),
            fe::check::CheckedExprKind::Binary(op, lhs, rhs) => self.lower_binary(module, func, frame, funcs, externs, globals, expr, op, lhs, rhs, mir_ty),
            fe::check::CheckedExprKind::Assign(fe::parse::AssignOp::Assign, lhs, rhs) => self.lower_assign(module, func, frame, funcs, externs, globals, lhs, rhs),
            fe::check::CheckedExprKind::CompoundAssign { op, lhs, rhs, op_ty, rhs_ty } => {
                self.lower_compound_assign(module, func, frame, funcs, externs, globals, expr, op, lhs, rhs, op_ty, rhs_ty)
            }
            fe::check::CheckedExprKind::Call { func: callee, args } => self.lower_call(module, func, frame, funcs, externs, globals, expr, callee, args, mir_ty),
            fe::check::CheckedExprKind::Await(inner) => {
                // The handle is any expression (typically an async
                // call, but a stored `_Future(T)` works too); evaluate
                // it, then mark the suspension. The coroutine pass
                // rewrites the marker into the poll loop and the
                // value into a load of the completed child's frame.
                let fut = self.expr_value(module, func, frame, funcs, externs, globals, inner);
                if mir_ty.is_void() {
                    self.emit_unit(func, frame, mir::InstKind::Await { fut });
                    self.iconst(func, 32, 0)
                } else {
                    self.emit(func, frame, mir::InstKind::Await { fut }, mir_ty)
                }
            }
            fe::check::CheckedExprKind::Ternary { cond, then, els } => self.lower_ternary(module, func, frame, funcs, externs, globals, expr, cond, then, els, mir_ty),
            fe::check::CheckedExprKind::Elvis { cond, els } => self.lower_elvis(module, func, frame, funcs, externs, globals, expr, cond, els, mir_ty),
            fe::check::CheckedExprKind::Member {
                bitfield: Some((bit, width)),
                decl_ty,
                ..
            } => {
                // Bit-field reads extract from the covering unit; the
                // address resolves like any member.
                let (addr, _) = self.place(module, func, frame, funcs, externs, globals, expr);
                self.bitfield_load(
                    func,
                    frame,
                    addr,
                    decl_ty,
                    &expr.ty,
                    *bit,
                    *width,
                    is_signed(decl_ty, self.sema),
                    access_volatile(expr, &self.sema.decls),
                )
            }
            fe::check::CheckedExprKind::Member { .. } => {
                let (addr, _) = self.place(module, func, frame, funcs, externs, globals, expr);
                let array = self.expr_denotes_array(expr);
                self.rvalue_of_place(func, frame, addr, array, mir_ty, access_volatile(expr, &self.sema.decls))
            }
            fe::check::CheckedExprKind::Subscript { .. } => {
                let (addr, _) = self.place(module, func, frame, funcs, externs, globals, expr);
                let array = self.expr_denotes_array(expr);
                self.rvalue_of_place(func, frame, addr, array, mir_ty, access_volatile(expr, &self.sema.decls))
            }
            fe::check::CheckedExprKind::CompoundLiteral { .. } => {
                let (addr, _) = self.place(module, func, frame, funcs, externs, globals, expr);
                let array = self.expr_denotes_array(expr);
                self.rvalue_of_place(func, frame, addr, array, mir_ty, access_volatile(expr, &self.sema.decls))
            }
            fe::check::CheckedExprKind::Str(parts) => {
                let addr = self.string_literal(module, func, frame, parts);
                // String literals decay to their element pointer at
                // creation: every use wants the element pointer, never
                // the array.
                self.emit(
                    func,
                    frame,
                    mir::InstKind::GetElementPtr {
                        base: addr,
                        indices: [mir::GepIndex::ConstIndex(0)].into_iter().collect(),
                    },
                    mir_ty,
                )
            }
            fe::check::CheckedExprKind::LabelAddr(name) => {
                // The label's "address" is its id: computed gotos
                // dispatch on it, and arithmetic between ids of one
                // function stays consecutive (`&&b - &&a` counts
                // labels, like GCC's byte offsets count jumps).
                let Some(id) = self.sema.label_ids.get(name).copied() else {
                    let text = self.interner.resolve(*name).unwrap_or("?");
                    panic!("label address taken for undefined label '{text}'");
                };
                self.iconst(func, 64, id as i128)
            }
            fe::check::CheckedExprKind::VaArg { ap, .. } => {
                let (addr, _) = self.place(module, func, frame, funcs, externs, globals, ap);
                self.emit(func, frame, mir::InstKind::VaArg { ap: addr }, mir_ty)
            }
            fe::check::CheckedExprKind::Shuffle { args } => self.lower_shuffle(module, func, frame, funcs, externs, globals, expr, args, mir_ty),
            fe::check::CheckedExprKind::ShuffleVector { args, indices } => self.lower_shuffle_vector(module, func, frame, funcs, externs, globals, args, indices, mir_ty),
            fe::check::CheckedExprKind::Altivec { op, args, aux } => self.lower_altivec(module, func, frame, funcs, externs, globals, *op, args, *aux, mir_ty),
            fe::check::CheckedExprKind::StmtExpr { items } => {
                // GNU statement expression: lower items in order like
                // a block; the value is the trailing expression
                // statement. Labels around it hand off to
                // `lower_value_stmt`, which still defines their jump
                // blocks (`&&label` scans `frame.labels`).
                // (Shadowing is safe: every declaration gets a fresh
                // `DeclId`, so inner homes never clobber outer
                // ones.)
                let n = items.len();
                let has_value = fe::parse::stmt_expr_value(items).is_some();
                let mut result = None;
                for (i, item) in items.iter().enumerate() {
                    match item {
                        fe::parse::BlockItem::Decl { ids, .. } => {
                            for id in *ids {
                                self.lower_local(module, func, frame, funcs, externs, globals, *id);
                            }
                        }
                        fe::parse::BlockItem::Stmt(stmt) => {
                            if i + 1 == n && has_value {
                                result = self.lower_value_stmt(module, func, frame, funcs, externs, globals, stmt);
                                continue;
                            }
                            self.lower_stmt(module, func, frame, funcs, externs, globals, stmt);
                        }
                    }
                }
                // No trailing expression: void-like dummy, like void
                // calls and void ternary arms.
                result.unwrap_or_else(|| self.iconst(func, 32, 0))
            }
            fe::check::CheckedExprKind::SizeofTy(ty) | fe::check::CheckedExprKind::AlignofTy(ty) => {
                let is_size = matches!(expr.kind, fe::check::CheckedExprKind::SizeofTy(_));
                if is_size && Self::ty_is_vm(ty) {
                    return self.vla_type_size(module, func, frame, funcs, externs, globals, ty);
                }
                let laid = if is_size {
                    fe::eval::sizeof_of(self.sema, ty, self.interner)
                } else {
                    fe::eval::align_of(self.sema, ty, self.interner)
                };
                let Some(n) = laid else {
                    todo!("layout of variable-length type");
                };
                self.iconst(func, int_bits(&mir_ty), n as i128)
            }
            fe::check::CheckedExprKind::SizeofExpr(inner) | fe::check::CheckedExprKind::AlignofExpr(inner) => {
                let is_size = matches!(expr.kind, fe::check::CheckedExprKind::SizeofExpr(_));
                if is_size && Self::ty_is_vm(&inner.ty) {
                    return self.vla_sizeof(module, func, frame, funcs, externs, globals, inner);
                }
                let laid = if is_size {
                    fe::eval::sizeof_of(self.sema, &inner.ty, self.interner)
                } else {
                    fe::eval::align_of_expr(self.sema, inner, self.interner)
                };
                let Some(n) = laid else {
                    todo!("layout of variable-length type");
                };
                self.iconst(func, int_bits(&mir_ty), n as i128)
            }
            fe::check::CheckedExprKind::StaticAssert => self.iconst(func, 32, 0),
            fe::check::CheckedExprKind::CountofTy(ty) => self.countof_value(module, func, frame, funcs, externs, globals, ty, None, &expr.ty),
            fe::check::CheckedExprKind::CountofExpr(inner) => {
                let cached = self.vla_cached_extents(frame, inner);
                self.countof_value(module, func, frame, funcs, externs, globals, &inner.ty, cached.as_ref(), &expr.ty)
            }
            fe::check::CheckedExprKind::Offsetof { offset, .. } => self.iconst(func, int_bits(&mir_ty), *offset as i128),
            fe::check::CheckedExprKind::Generic { index, assocs, .. } => {
                let Some((_, chosen)) = assocs.get(*index) else {
                    panic!("generic association index out of range");
                };
                self.expr_value(module, func, frame, funcs, externs, globals, chosen)
            }
            fe::check::CheckedExprKind::GenericTy { index, assocs, .. } => {
                let Some((_, chosen)) = assocs.get(*index) else {
                    panic!("generic association index out of range");
                };
                self.expr_value(module, func, frame, funcs, externs, globals, chosen)
            }
            fe::check::CheckedExprKind::ConstantP(b) => self.iconst(func, int_bits(&mir_ty), i128::from(*b)),
            fe::check::CheckedExprKind::ObjectSize(types_0_1) => self.iconst(func, int_bits(&mir_ty), if *types_0_1 { -1 } else { 0 }),
            fe::check::CheckedExprKind::ClassifyType(code) => self.iconst(func, int_bits(&mir_ty), i128::from(*code)),
            fe::check::CheckedExprKind::FpClass { op, arg } => self.lower_fp_class(module, func, frame, funcs, externs, globals, op, arg, &mir_ty),
            fe::check::CheckedExprKind::FpCmp { op, lhs, rhs } => self.lower_fp_cmp(module, func, frame, funcs, externs, globals, op, lhs, rhs, &mir_ty),
            fe::check::CheckedExprKind::FpClassify { codes, arg } => self.lower_fp_classify(module, func, frame, funcs, externs, globals, codes, arg, &mir_ty),
            fe::check::CheckedExprKind::Atomic { op, args } => self.lower_atomic(module, func, frame, funcs, externs, globals, op, args, &expr.ty, &mir_ty),
            fe::check::CheckedExprKind::Ia32 { op, args } => self.lower_ia32(module, func, frame, funcs, externs, globals, op, args, &expr.ty),
            fe::check::CheckedExprKind::Overflow { op, lhs, rhs, res, res_ty } => {
                self.lower_overflow(module, func, frame, funcs, externs, globals, op, lhs, rhs, res, res_ty, &mir_ty)
            }
            fe::check::CheckedExprKind::Alloca { size } => self.lower_alloca(module, func, frame, funcs, externs, globals, size),
            fe::check::CheckedExprKind::FrameAddress { level, returns_address } => {
                // [%rbp] holds the caller's frame pointer and [%rbp + 8]
                // the return address, so level N walks N links. GCC
                // requires a constant level (checked), so this unrolls.
                let ptr_ty = mir::Ty::ptr(mir::Ty::Void);
                let mut fp = self.emit(func, frame, mir::InstKind::GetFramePointer, ptr_ty.clone());
                for _ in 0..*level {
                    fp = self.load(func, frame, fp, ptr_ty.clone(), false);
                }
                if *returns_address {
                    let (addr, _) = self.ptr_offset_addr(func, frame, fp, 8, mir::Ty::Void);
                    fp = self.load(func, frame, addr, ptr_ty, false);
                }
                fp
            }
            fe::check::CheckedExprKind::Clz { ctz, arg, fallback } => {
                // Type-generic count at the operand's own width (no
                // promotion): the count converts to the declared `int`,
                // and a zero operand yields the fallback when given.
                let operand_mir = lower_ty(&arg.ty, self.sema, self.interner);
                let operand_bits = match arg.ty.unqualified() {
                    fe::parse::Ty::BitInt { width, .. } => *width,
                    _ => int_bits(&operand_mir),
                };
                let value = self.expr_value(module, func, frame, funcs, externs, globals, arg);
                let count = if matches!(operand_mir, mir::Ty::Bool) {
                    // A `_Bool` is one bit: its only nonzero value has
                    // no leading or trailing zeros, and zero counts
                    // one (the byte-wide `clz` would say seven).
                    let one = self.iconst(func, int_bits(&operand_mir), 1);
                    self.emit(func, frame, mir::InstKind::Sub(one, value), operand_mir.clone())
                } else {
                    let kind = if *ctz { mir::InstKind::Ctz(value) } else { mir::InstKind::Clz(value) };
                    let count = self.emit(func, frame, kind, operand_mir.clone());
                    if !*ctz && operand_bits < int_bits(&operand_mir) {
                        let extra = self.iconst(func, int_bits(&operand_mir), i128::from(int_bits(&operand_mir) - operand_bits));
                        self.emit(func, frame, mir::InstKind::Sub(count, extra), operand_mir.clone())
                    } else {
                        count
                    }
                };
                let count = self.convert(func, frame, count, &arg.ty, &expr.ty);
                let Some(fallback) = fallback else {
                    return count;
                };
                let nonzero = self.bool_of_value(func, frame, value, &arg.ty);
                let fallback = self.expr_value(module, func, frame, funcs, externs, globals, fallback);
                self.emit(
                    func,
                    frame,
                    mir::InstKind::Select {
                        cond: nonzero,
                        then_val: count,
                        else_val: fallback,
                    },
                    mir_ty,
                )
            }
            fe::check::CheckedExprKind::Bswap { arg, .. } => {
                // The operand was already converted to the builtin's
                // parameter width at check time (the result type is
                // the same unsigned type), so the swap emits at that
                // width with no further adjustment.
                let operand_mir = lower_ty(&arg.ty, self.sema, self.interner);
                let value = self.expr_value(module, func, frame, funcs, externs, globals, arg);
                let swapped = self.emit(func, frame, mir::InstKind::Bswap(value), operand_mir);
                self.convert(func, frame, swapped, &arg.ty, &expr.ty)
            }
            fe::check::CheckedExprKind::Rotate { left, arg, count, bits } => {
                // Rotate at the operand's declared width. Reduce the
                // count modulo that width in the count's own type: a
                // narrow `_BitInt` width or a bit-field width is not the
                // storage width, and converting first would drop count
                // bits that matter modulo the width.
                let operand_mir = lower_ty(&arg.ty, self.sema, self.interner);
                let value = self.expr_value(module, func, frame, funcs, externs, globals, arg);
                let count_ty = count.ty.clone();
                let count_mir = lower_ty(&count_ty, self.sema, self.interner);
                let count_storage = int_bits(&count_mir);
                let count = self.expr_value(module, func, frame, funcs, externs, globals, count);
                let work_ty = fe::parse::Ty::UnsignedLongLong;
                let work_mir = mir::Ty::int(64);
                let width = self.iconst(func, 64, i128::from(*bits));
                // The count is unsigned after checking, so a 64-bit
                // work type holds every count up to 64 bits exactly.
                // Wider counts split into halves: 128-bit remainder
                // has no backend lowering.
                let shift = if count_storage > 64 {
                    let half = self.iconst(func, count_storage, 64);
                    let high = self.emit(func, frame, mir::InstKind::LShr(count, half), count_mir);
                    let low64 = self.convert(func, frame, count, &count_ty, &work_ty);
                    let high64 = self.convert(func, frame, high, &count_ty, &work_ty);
                    let low_mod = self.emit(func, frame, mir::InstKind::Urem(low64, width), work_mir.clone());
                    let high_mod = self.emit(func, frame, mir::InstKind::Urem(high64, width), work_mir.clone());
                    let factor = self.iconst(func, 64, ((1u128 << 64) % u128::from(*bits)) as i128);
                    let scaled = self.emit(func, frame, mir::InstKind::Mul(high_mod, factor), work_mir.clone());
                    let sum = self.emit(func, frame, mir::InstKind::Add(scaled, low_mod), work_mir.clone());
                    self.emit(func, frame, mir::InstKind::Urem(sum, width), work_mir.clone())
                } else {
                    let count = if count_storage < 64 {
                        self.convert(func, frame, count, &count_ty, &work_ty)
                    } else {
                        count
                    };
                    self.emit(func, frame, mir::InstKind::Urem(count, width), work_mir.clone())
                };
                let complement = self.emit(func, frame, mir::InstKind::Sub(width, shift), work_mir.clone());
                let complement = self.emit(func, frame, mir::InstKind::Urem(complement, width), work_mir);
                let shift = self.convert(func, frame, shift, &work_ty, &arg.ty);
                let complement = self.convert(func, frame, complement, &work_ty, &arg.ty);
                let (near, far) = if *left { (shift, complement) } else { (complement, shift) };
                let low = self.emit(func, frame, mir::InstKind::Shl(value, near), operand_mir.clone());
                let high = self.emit(func, frame, mir::InstKind::LShr(value, far), operand_mir.clone());
                let raw = self.emit(func, frame, mir::InstKind::Or(low, high), operand_mir.clone());
                // A bit-field or `_BitInt` narrower than its storage
                // keeps only its declared precision.
                let raw = if *bits < int_bits(&operand_mir) {
                    let mask = self.low_bits_mask(func, frame, int_bits(&operand_mir), *bits);
                    self.emit(func, frame, mir::InstKind::And(raw, mask), operand_mir.clone())
                } else {
                    raw
                };
                self.convert(func, frame, raw, &arg.ty, &expr.ty)
            }
            // prism (`-fprism`): swizzle reads, swizzle stores, texture
            // samples, and scalar splats. Swizzles ride the first-class
            // MIR vectors `lower_ty` produces for prism shapes.
            fe::check::CheckedExprKind::Swizzle { base, lanes } => {
                let base_val = self.expr_value(module, func, frame, funcs, externs, globals, base);
                if lanes.len() == 1 {
                    self.emit(func, frame, mir::InstKind::ExtractLane { vec: base_val, lane: lanes[0] }, mir_ty)
                } else {
                    self.emit(
                        func,
                        frame,
                        mir::InstKind::ShuffleVector {
                            lhs: base_val,
                            rhs: base_val,
                            lanes: lanes.iter().copied().collect(),
                        },
                        mir_ty,
                    )
                }
            }
            fe::check::CheckedExprKind::SwizzleStore { base, lanes, rhs } => {
                // Read the base lvalue once, shuffle the assigned lanes
                // over its contents, store back; the assignment
                // evaluates to the stored vector. A scalar rhs (only
                // single-lane stores) rides the shuffle's scalar rule.
                let base_ty = lower_ty(&base.ty, self.sema, self.interner);
                let base_lanes = match &base_ty {
                    mir::Ty::Vector { lanes, .. } => *lanes,
                    _ => panic!("swizzle store on a non-vector base"),
                };
                let (base_addr, _) = self.place(module, func, frame, funcs, externs, globals, base);
                let old = self.load(func, frame, base_addr, base_ty.clone(), false);
                let rhs_val = self.expr_value(module, func, frame, funcs, externs, globals, rhs);
                let mask: SmallVec<[u8; 8]> = (0..base_lanes)
                    .map(|i| match lanes.iter().position(|&d| u32::from(d) == i) {
                        Some(j) => base_lanes as u8 + j as u8,
                        None => i as u8,
                    })
                    .collect();
                let combined = self.emit(
                    func,
                    frame,
                    mir::InstKind::ShuffleVector {
                        lhs: old,
                        rhs: rhs_val,
                        lanes: mask,
                    },
                    base_ty.clone(),
                );
                self.store(func, frame, base_addr, combined, access_volatile(base, &self.sema.decls));
                combined
            }
            fe::check::CheckedExprKind::PrismSample { global, coord } => {
                // The resource is a file-scope global; the sample op
                // references it through its address (one `GlobalAddr`
                // per resource, CSE'd away).
                let image = self.emit(func, frame, mir::InstKind::GlobalAddr { global: globals[global] }, mir::Ty::ptr(mir::Ty::Void));
                let coord_val = self.expr_value(module, func, frame, funcs, externs, globals, coord);
                self.emit(func, frame, mir::InstKind::SampleImage { image, coord: coord_val }, mir_ty)
            }
            fe::check::CheckedExprKind::Splat { expr } => {
                let value = self.expr_value(module, func, frame, funcs, externs, globals, expr);
                self.emit(func, frame, mir::InstKind::Splat(value), mir_ty)
            }
            other => todo!("expression lowering for {other:?}"),
        }
    }
}
