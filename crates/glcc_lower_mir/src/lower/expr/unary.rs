use super::super::*;

impl<'s, 'i> Lowerer<'s, 'i> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_unary(
        &self,
        module: &mut mir::ModuleBuilder,
        func: &mut mir::Function,
        frame: &mut Frame,
        funcs: &HashMap<fe::sema::DeclId, mir::Func>,
        externs: &HashMap<fe::sema::DeclId, mir::Extern>,
        globals: &HashMap<fe::sema::DeclId, mir::Global>,
        expr: &fe::check::CheckedExpr,
        op: &fe::parse::UnaryOp,
        inner: &fe::check::CheckedExpr,
        mir_ty: mir::Ty,
    ) -> mir::Value {
        use fe::parse::UnaryOp::*;
        if matches!(op, PreInc | PreDec | PostInc | PostDec) {
            if let fe::check::CheckedExprKind::Ident(id) = &inner.kind
                && let Some(reg) = self.register_var_slotless(frame, *id)
            {
                let inner_ty = lower_ty(&inner.ty, self.sema, self.interner);
                let cur = self.emit(func, frame, mir::InstKind::ReadRegister { reg: reg.clone() }, inner_ty.clone());
                let next = if let mir::Ty::Ptr { pointee, .. } = &inner_ty {
                    let fe::parse::Ty::Pointer { pointee: fe_pointee, .. } = inner.ty.unqualified().clone() else {
                        panic!("pointer step without a pointer");
                    };
                    let scale = match fe_pointee.unqualified() {
                        fe::parse::Ty::Void | fe::parse::Ty::Func { .. } => 1,
                        _ => self.sema.type_size(&fe_pointee, self.interner).expect("step over sized pointee"),
                    };
                    let one = self.iconst(func, 64, 1);
                    let mag = if matches!(op, PreInc | PostInc) {
                        one
                    } else {
                        self.emit(func, frame, mir::InstKind::Neg(one), mir::Ty::int(64))
                    };
                    let (next, _) = self.scaled_index_addr(func, frame, cur, mag, &fe::parse::Ty::LongLong, scale, pointee.as_ref().clone());
                    next
                } else {
                    let one = self.one_value(func, &inner_ty);
                    let kind = match (op, &inner_ty) {
                        (PreInc | PostInc, mir::Ty::Float(_)) => mir::InstKind::FAdd(cur, one),
                        (PreDec | PostDec, mir::Ty::Float(_)) => mir::InstKind::FSub(cur, one),
                        (PreInc | PostInc, _) => mir::InstKind::Add(cur, one),
                        _ => mir::InstKind::Sub(cur, one),
                    };
                    self.emit(func, frame, kind, inner_ty)
                };
                self.emit_unit(func, frame, mir::InstKind::WriteRegister { reg, val: next });
                return if matches!(op, PreInc | PreDec) { next } else { cur };
            }
            let (addr, _) = self.place(module, func, frame, funcs, externs, globals, inner);
            let inner_ty = lower_ty(&inner.ty, self.sema, self.interner);
            // Pointer steps scale by the frontend pointee size
            // through byte arithmetic: the MIR pointee is
            // erased (structs become `void`), so a GEP element
            // step cannot know the stride.
            if matches!(inner_ty, mir::Ty::Ptr { .. }) {
                let fe::parse::Ty::Pointer { pointee, .. } = inner.ty.unqualified().clone() else {
                    panic!("pointer step without a pointer");
                };
                let scale = match pointee.unqualified() {
                    fe::parse::Ty::Void | fe::parse::Ty::Func { .. } => 1,
                    _ => self.sema.type_size(&pointee, self.interner).expect("step over sized pointee"),
                };
                let mir::Ty::Ptr { pointee: pointee_mir, .. } = &inner_ty else {
                    panic!("pointer step without a pointer");
                };
                let pointee_mir = pointee_mir.as_ref().clone();
                let cur = self.load(func, frame, addr, inner_ty.clone(), access_volatile(inner, &self.sema.decls));
                let one = self.iconst(func, 64, 1);
                let mag = if matches!(op, PreInc | PostInc) {
                    one
                } else {
                    self.emit(func, frame, mir::InstKind::Neg(one), mir::Ty::int(64))
                };
                let (next, _) = self.scaled_index_addr(func, frame, cur, mag, &fe::parse::Ty::LongLong, scale, pointee_mir);
                self.store(func, frame, addr, next, access_volatile(inner, &self.sema.decls));
                return if matches!(op, PreInc | PreDec) { next } else { cur };
            }
            // Bit-fields step through extraction and RMW: the
            // unit address holds the whole unit, so a plain
            // load would step the packed neighbors.
            if let fe::check::CheckedExprKind::Member {
                bitfield: Some((bit, width)),
                decl_ty,
                ..
            } = &inner.kind
            {
                let cur = self.bitfield_load(
                    func,
                    frame,
                    addr,
                    decl_ty,
                    &inner.ty,
                    *bit,
                    *width,
                    is_signed(decl_ty, self.sema),
                    access_volatile(inner, &self.sema.decls),
                );
                let one = self.iconst(func, int_bits(&inner_ty), 1);
                let next = if matches!(op, PreInc | PostInc) {
                    self.emit(func, frame, mir::InstKind::Add(cur, one), inner_ty.clone())
                } else {
                    self.emit(func, frame, mir::InstKind::Sub(cur, one), inner_ty.clone())
                };
                let unit = self.convert(func, frame, next, &inner.ty, decl_ty);
                self.bitfield_store(func, frame, addr, decl_ty, unit, *bit, *width, access_volatile(inner, &self.sema.decls));
                // `++f` yields the value stored, narrowed to the
                // field: the step above wraps at the unit width.
                return if matches!(op, PreInc | PreDec) {
                    self.reduce_to_bits(func, frame, next, *width, is_signed(decl_ty, self.sema), inner_ty)
                } else {
                    cur
                };
            }
            if is_complex(&inner.ty) {
                // C2y `++`/`--` on a complex lvalue steps the
                // real part by one and leaves the imaginary part
                // untouched.
                let cur = self.load(func, frame, addr, inner_ty.clone(), access_volatile(inner, &self.sema.decls));
                let comp_fe = complex_component(&inner.ty);
                let comp_mir = lower_ty(&comp_fe, self.sema, self.interner);
                let re = self.complex_extract(func, frame, cur, &inner.ty, 0);
                let im = self.complex_extract(func, frame, cur, &inner.ty, 1);
                let one = self.one_value(func, &comp_mir);
                let next_re = self.complex_add(func, frame, re, one, &comp_mir, matches!(op, PreInc | PostInc));
                let next = self.complex_build(func, frame, &inner.ty, next_re, im);
                self.store(func, frame, addr, next, access_volatile(inner, &self.sema.decls));
                return if matches!(op, PreInc | PreDec) { next } else { cur };
            }
            let cur = self.load(func, frame, addr, inner_ty.clone(), access_volatile(inner, &self.sema.decls));
            let one = self.one_value(func, &inner_ty);
            let kind = match (op, &inner_ty) {
                (PreInc | PostInc, mir::Ty::Float(_)) => mir::InstKind::FAdd(cur, one),
                (PreDec | PostDec, mir::Ty::Float(_)) => mir::InstKind::FSub(cur, one),
                (PreInc | PostInc, _) => mir::InstKind::Add(cur, one),
                _ => mir::InstKind::Sub(cur, one),
            };
            let next = self.emit(func, frame, kind, inner_ty);
            self.store(func, frame, addr, next, access_volatile(inner, &self.sema.decls));
            // Prefix yields the new value, postfix the old one.
            return if matches!(op, PreInc | PreDec) { next } else { cur };
        }
        let operand_ty = lower_ty(&inner.ty, self.sema, self.interner);
        // The operand evaluates exactly once: value ops take it
        // here, while `AddrOf`/`Deref` address through `place`
        // or a single evaluation below. Eagerly taking it above
        // this match double-evaluated side effects (`&a[j++]`
        // stepped twice and stored the wrong address).
        match op {
            fe::parse::UnaryOp::Pos => self.expr_value(module, func, frame, funcs, externs, globals, inner),
            fe::parse::UnaryOp::Neg => {
                if is_complex(&inner.ty) {
                    let value = self.expr_value(module, func, frame, funcs, externs, globals, inner);
                    return self.complex_neg(func, frame, value, &inner.ty);
                }
                let value = self.expr_value(module, func, frame, funcs, externs, globals, inner);
                if fe::check::is_vector(&inner.ty) {
                    let shape = self.vector_shape(&inner.ty);
                    return self.vector_neg(func, frame, value, &shape, &mir_ty);
                }
                match operand_ty {
                    mir::Ty::Float(_) => self.emit(func, frame, mir::InstKind::FNeg(value), mir_ty),
                    _ => {
                        let neg = self.emit(func, frame, mir::InstKind::Neg(value), mir_ty.clone());
                        self.reduce_bitfield_precision(func, frame, neg, expr, mir_ty)
                    }
                }
            }
            fe::parse::UnaryOp::BitNot => {
                // GNU `~x` on a complex operand is the
                // conjugate (negated imaginary part), not a
                // bitwise complement.
                if is_complex(&inner.ty) {
                    let value = self.expr_value(module, func, frame, funcs, externs, globals, inner);
                    return self.complex_conj(func, frame, value, &inner.ty);
                }
                let value = self.expr_value(module, func, frame, funcs, externs, globals, inner);
                if fe::check::is_vector(&inner.ty) {
                    let shape = self.vector_shape(&inner.ty);
                    return self.vector_bitnot(func, frame, value, &shape, &mir_ty);
                }
                let not = self.emit(func, frame, mir::InstKind::Not(value), mir_ty.clone());
                self.reduce_bitfield_precision(func, frame, not, expr, mir_ty)
            }
            fe::parse::UnaryOp::Not => {
                if is_complex(&inner.ty) {
                    let value = self.expr_value(module, func, frame, funcs, externs, globals, inner);
                    let nz = self.complex_nonzero(func, frame, value, &inner.ty);
                    let one = self.iconst(func, 1, 1);
                    let is_zero = self.emit(func, frame, mir::InstKind::Xor(nz, one), mir::Ty::Bool);
                    return self.convert_bool(func, frame, is_zero, &mir_ty);
                }
                let value = self.expr_value(module, func, frame, funcs, externs, globals, inner);
                let zero = match &operand_ty {
                    mir::Ty::Bool | mir::Ty::Int { .. } => self.iconst(func, int_bits(&operand_ty), 0),
                    mir::Ty::Ptr { .. } => self.iconst(func, 64, 0),
                    mir::Ty::Float(kind) => func.push_const(mir::Const::Float { kind: *kind, bits: 0 }),
                    _ => todo!("logical negation lowering"),
                };
                let test = match &operand_ty {
                    mir::Ty::Float(_) => self.emit(
                        func,
                        frame,
                        mir::InstKind::Fcmp {
                            pred: mir::FcmpPred::Eq,
                            lhs: value,
                            rhs: zero,
                        },
                        mir::Ty::Bool,
                    ),
                    _ => self.emit(
                        func,
                        frame,
                        mir::InstKind::Icmp {
                            pred: mir::IcmpPred::Eq,
                            lhs: value,
                            rhs: zero,
                        },
                        mir::Ty::Bool,
                    ),
                };
                self.convert_bool(func, frame, test, &mir_ty)
            }
            fe::parse::UnaryOp::AddrOf => {
                // Bit-fields have no addressable storage (C17
                // §6.5.3.2p1); the checker should reject this,
                // so reaching here is a loud backstop.
                if matches!(&inner.kind, fe::check::CheckedExprKind::Member { bitfield: Some(_), .. }) {
                    panic!("cannot take address of bit-field");
                }
                match &inner.kind {
                    // Function designators decay without a load.
                    fe::check::CheckedExprKind::Ident(id) if matches!(self.sema.decls[id.0 as usize].kind, fe::sema::BindingKind::Func) => {
                        if let Some(target) = funcs.get(id) {
                            let target = *target;
                            self.emit(func, frame, mir::InstKind::FuncAddr { func: target }, mir_ty)
                        } else {
                            let Some(target) = externs.get(id) else {
                                panic!("address of undefined function");
                            };
                            let target = *target;
                            self.emit(func, frame, mir::InstKind::ExternAddr { target }, mir_ty)
                        }
                    }
                    _ => self.place(module, func, frame, funcs, externs, globals, inner).0,
                }
            }
            fe::parse::UnaryOp::Deref => {
                let ptr = self.expr_value(module, func, frame, funcs, externs, globals, inner);
                let fe::parse::Ty::Pointer { pointee, .. } = inner.ty.unqualified().clone() else {
                    panic!("dereference of non-pointer");
                };
                if matches!(pointee.unqualified(), fe::parse::Ty::Func { .. }) {
                    // A dereferenced function pointer is a
                    // function designator, which decays right
                    // back to the pointer: the value IS the
                    // address.
                    return ptr;
                }
                let array = self.expr_denotes_array(expr);
                self.rvalue_of_place(func, frame, ptr, array, mir_ty, access_volatile(expr, &self.sema.decls))
            }
            fe::parse::UnaryOp::Real | fe::parse::UnaryOp::Imag => {
                // `__real__ x` / `__imag__ x` select a
                // component of a complex operand. An lvalue
                // base addresses its own storage (stores land
                // in the right half); an rvalue base (a call,
                // a ternary, an arithmetic result) extracts
                // off the pair value, which has no address.
                let index = if matches!(op, fe::parse::UnaryOp::Real) { 0 } else { 1 };
                match &inner.kind {
                    fe::check::CheckedExprKind::Ident(_)
                    | fe::check::CheckedExprKind::Member { .. }
                    | fe::check::CheckedExprKind::Subscript { .. }
                    | fe::check::CheckedExprKind::CompoundLiteral { .. }
                    | fe::check::CheckedExprKind::Unary(fe::parse::UnaryOp::Deref, _)
                    | fe::check::CheckedExprKind::Unary(fe::parse::UnaryOp::Real | fe::parse::UnaryOp::Imag, _) => {
                        let (addr, _) = self.place(module, func, frame, funcs, externs, globals, expr);
                        self.load(func, frame, addr, mir_ty, access_volatile(inner, &self.sema.decls))
                    }
                    _ => {
                        let agg = self.expr_value(module, func, frame, funcs, externs, globals, inner);
                        self.complex_extract(func, frame, agg, &inner.ty, index)
                    }
                }
            }
            _ => todo!("unary operator lowering"),
        }
    }
}
