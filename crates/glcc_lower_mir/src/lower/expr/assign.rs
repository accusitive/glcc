use super::super::*;

impl<'s, 'i> Lowerer<'s, 'i> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_assign(
        &self,
        module: &mut mir::ModuleBuilder,
        func: &mut mir::Function,
        frame: &mut Frame,
        funcs: &HashMap<fe::sema::DeclId, mir::Func>,
        externs: &HashMap<fe::sema::DeclId, mir::Extern>,
        globals: &HashMap<fe::sema::DeclId, mir::Global>,
        lhs: &fe::check::CheckedExpr,
        rhs: &fe::check::CheckedExpr,
    ) -> mir::Value {
        if let fe::check::CheckedExprKind::Member {
            bitfield: Some((bit, width)),
            decl_ty,
            ..
        } = &lhs.kind
        {
            // Bit-field stores read-modify-write the covering
            // unit; the assignment evaluates to the stored
            // (width-clamped) value, so re-read it.
            let (addr, _) = self.place(module, func, frame, funcs, externs, globals, lhs);
            let rhs_val = self.expr_value(module, func, frame, funcs, externs, globals, rhs);
            let narrowed = self.convert(func, frame, rhs_val, &rhs.ty, &lhs.ty);
            let unit = self.convert(func, frame, narrowed, &lhs.ty, decl_ty);
            self.bitfield_store(func, frame, addr, decl_ty, unit, *bit, *width, access_volatile(lhs, &self.sema.decls));
            return self.bitfield_load(
                func,
                frame,
                addr,
                decl_ty,
                &lhs.ty,
                *bit,
                *width,
                is_signed(decl_ty, self.sema),
                access_volatile(lhs, &self.sema.decls),
            );
        }
        if let fe::check::CheckedExprKind::Ident(id) = &lhs.kind
            && let Some(reg) = self.register_var_slotless(frame, *id)
        {
            let rhs_val = self.expr_value(module, func, frame, funcs, externs, globals, rhs);
            let narrowed = self.convert(func, frame, rhs_val, &rhs.ty, &lhs.ty);
            self.emit_unit(func, frame, mir::InstKind::WriteRegister { reg, val: narrowed });
            return narrowed;
        }
        let (addr, _) = self.place(module, func, frame, funcs, externs, globals, lhs);
        let rhs_val = self.expr_value(module, func, frame, funcs, externs, globals, rhs);
        let narrowed = self.convert(func, frame, rhs_val, &rhs.ty, &lhs.ty);
        self.store(func, frame, addr, narrowed, access_volatile(lhs, &self.sema.decls));
        // An assignment evaluates to the stored value.
        narrowed
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_compound_assign(
        &self,
        module: &mut mir::ModuleBuilder,
        func: &mut mir::Function,
        frame: &mut Frame,
        funcs: &HashMap<fe::sema::DeclId, mir::Func>,
        externs: &HashMap<fe::sema::DeclId, mir::Extern>,
        globals: &HashMap<fe::sema::DeclId, mir::Global>,
        expr: &fe::check::CheckedExpr,
        op: &fe::parse::AssignOp,
        lhs: &fe::check::CheckedExpr,
        rhs: &fe::check::CheckedExpr,
        op_ty: &fe::parse::Ty,
        rhs_ty: &fe::parse::Ty,
    ) -> mir::Value {
        // The lvalue evaluates once (C17 §6.5.16.2): its
        // address serves the read, the combination, and the
        // store. Bit-fields read-modify-write the covering
        // unit and evaluate to the stored (width-clamped)
        // value.
        if let fe::check::CheckedExprKind::Ident(id) = &lhs.kind
            && let Some(reg) = self.register_var_slotless(frame, *id)
        {
            let mir_ty = lower_ty(&expr.ty, self.sema, self.interner);
            let rhs_val = self.expr_value(module, func, frame, funcs, externs, globals, rhs);
            let rhs_val = self.convert(func, frame, rhs_val, &rhs.ty, rhs_ty);
            let cur = self.emit(func, frame, mir::InstKind::ReadRegister { reg: reg.clone() }, lower_ty(&lhs.ty, self.sema, self.interner));
            let cur = self.convert(func, frame, cur, &lhs.ty, op_ty);
            let combined = self.compound_op(module, func, frame, funcs, externs, globals, op, cur, op_ty, rhs_val, rhs_ty, &mir_ty);
            let narrowed = self.convert(func, frame, combined, op_ty, &lhs.ty);
            self.emit_unit(func, frame, mir::InstKind::WriteRegister { reg, val: narrowed });
            return narrowed;
        }
        let (addr, _) = self.place(module, func, frame, funcs, externs, globals, lhs);
        let mir_ty = lower_ty(&expr.ty, self.sema, self.interner);
        let bitfield = match &lhs.kind {
            fe::check::CheckedExprKind::Member {
                bitfield: Some((bit, width)),
                decl_ty,
                ..
            } => Some((*bit, *width, decl_ty.clone())),
            _ => None,
        };
        // The right operand evaluates before the lvalue is read
        // (GCC's order): `x[0] |= foo ()` sees the store `foo`
        // made, so the compound result is 131, not 3.
        let rhs_val = self.expr_value(module, func, frame, funcs, externs, globals, rhs);
        let rhs_val = self.convert(func, frame, rhs_val, &rhs.ty, rhs_ty);
        let cur = match &bitfield {
            Some((bit, width, unit_ty)) => self.bitfield_load(
                func,
                frame,
                addr,
                unit_ty,
                &lhs.ty,
                *bit,
                *width,
                is_signed(unit_ty, self.sema),
                access_volatile(lhs, &self.sema.decls),
            ),
            None => self.load(func, frame, addr, mir_ty.clone(), access_volatile(lhs, &self.sema.decls)),
        };
        let cur = self.convert(func, frame, cur, &lhs.ty, op_ty);
        let combined = self.compound_op(module, func, frame, funcs, externs, globals, op, cur, op_ty, rhs_val, rhs_ty, &mir_ty);
        let narrowed = self.convert(func, frame, combined, op_ty, &lhs.ty);
        match &bitfield {
            Some((bit, width, unit_ty)) => {
                let unit = self.convert(func, frame, narrowed, &lhs.ty, unit_ty);
                self.bitfield_store(func, frame, addr, unit_ty, unit, *bit, *width, access_volatile(lhs, &self.sema.decls));
                self.bitfield_load(
                    func,
                    frame,
                    addr,
                    unit_ty,
                    &lhs.ty,
                    *bit,
                    *width,
                    is_signed(unit_ty, self.sema),
                    access_volatile(lhs, &self.sema.decls),
                )
            }
            None => {
                self.store(func, frame, addr, narrowed, access_volatile(lhs, &self.sema.decls));
                narrowed
            }
        }
    }
}
