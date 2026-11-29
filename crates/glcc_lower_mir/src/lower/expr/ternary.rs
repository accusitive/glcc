use super::super::*;

impl<'s, 'i> Lowerer<'s, 'i> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_ternary(
        &self,
        module: &mut mir::ModuleBuilder,
        func: &mut mir::Function,
        frame: &mut Frame,
        funcs: &HashMap<fe::sema::DeclId, mir::Func>,
        externs: &HashMap<fe::sema::DeclId, mir::Extern>,
        globals: &HashMap<fe::sema::DeclId, mir::Global>,
        expr: &fe::check::CheckedExpr,
        cond: &fe::check::CheckedExpr,
        then: &fe::check::CheckedExpr,
        els: &fe::check::CheckedExpr,
        mir_ty: mir::Ty,
    ) -> mir::Value {
        // A void ternary (`c ? (void)0 : f()`) has no value to
        // route: evaluate both arms for side effects only and
        // yield the same dummy a void call does.
        let slot = if mir_ty.is_void() {
            None
        } else {
            // Allocate the result slot before branching: it must
            // live in a block dominating both arms.
            Some(self.alloca(func, frame, mir_ty.clone()))
        };
        let test = self.bool_of(module, func, frame, funcs, externs, globals, cond);
        let then_block = func.push_block(vec![]);
        let else_block = func.push_block(vec![]);
        let merge = func.push_block(vec![]);
        self.terminate(
            func,
            frame,
            mir::Terminator::CondBr {
                cond: test,
                then_block,
                else_block,
                then_args: Default::default(),
                else_args: Default::default(),
            },
        );
        frame.current = Some(then_block);
        let then_val = self.expr_value(module, func, frame, funcs, externs, globals, then);
        if let Some(slot) = slot {
            self.store_ternary_arm(func, frame, slot, then_val, &then.ty, &expr.ty);
        }
        let then_open = frame.current.is_some();
        if then_open {
            self.branch(func, frame, merge, vec![]);
        }
        frame.current = Some(else_block);
        let else_val = self.expr_value(module, func, frame, funcs, externs, globals, els);
        if let Some(slot) = slot {
            self.store_ternary_arm(func, frame, slot, else_val, &els.ty, &expr.ty);
        }
        let else_open = frame.current.is_some();
        if else_open {
            self.branch(func, frame, merge, vec![]);
        }
        self.join(func, frame, merge, then_open || else_open);
        match slot {
            Some(slot) => self.load(func, frame, slot, mir_ty, false),
            None => self.iconst(func, 32, 0),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_elvis(
        &self,
        module: &mut mir::ModuleBuilder,
        func: &mut mir::Function,
        frame: &mut Frame,
        funcs: &HashMap<fe::sema::DeclId, mir::Func>,
        externs: &HashMap<fe::sema::DeclId, mir::Extern>,
        globals: &HashMap<fe::sema::DeclId, mir::Global>,
        expr: &fe::check::CheckedExpr,
        cond: &fe::check::CheckedExpr,
        els: &fe::check::CheckedExpr,
        mir_ty: mir::Ty,
    ) -> mir::Value {
        // The condition evaluates once: its value (converted to
        // the result type) goes into the slot before the branch
        // and comes back out when nonzero.
        let slot = self.alloca(func, frame, mir_ty.clone());
        let cond_val = self.expr_value(module, func, frame, funcs, externs, globals, cond);
        let test = self.bool_of_value(func, frame, cond_val, &cond.ty);
        self.store_ternary_arm(func, frame, slot, cond_val, &cond.ty, &expr.ty);
        let then_block = func.push_block(vec![]);
        let else_block = func.push_block(vec![]);
        let merge = func.push_block(vec![]);
        self.terminate(
            func,
            frame,
            mir::Terminator::CondBr {
                cond: test,
                then_block,
                else_block,
                then_args: Default::default(),
                else_args: Default::default(),
            },
        );
        frame.current = Some(then_block);
        let then_open = frame.current.is_some();
        if then_open {
            self.branch(func, frame, merge, vec![]);
        }
        frame.current = Some(else_block);
        let else_val = self.expr_value(module, func, frame, funcs, externs, globals, els);
        self.store_ternary_arm(func, frame, slot, else_val, &els.ty, &expr.ty);
        let else_open = frame.current.is_some();
        if else_open {
            self.branch(func, frame, merge, vec![]);
        }
        self.join(func, frame, merge, then_open || else_open);
        self.load(func, frame, slot, mir_ty, false)
    }

    /// Store one ternary arm into the result slot: scalars convert
    /// to the result type first (`cond ? p : 0` must store a full
    /// null pointer, not a 4-byte zero over garbage), aggregates
    /// copy whole (their value is the address).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn store_ternary_arm(&self, func: &mut mir::Function, frame: &mut Frame, slot: mir::Value, val: mir::Value, arm_fe_ty: &fe::parse::Ty, res_fe_ty: &fe::parse::Ty) {
        let arm_mir = lower_ty(arm_fe_ty, self.sema, self.interner);
        let res_mir = lower_ty(res_fe_ty, self.sema, self.interner);
        if arm_mir.is_aggregate() {
            self.emit_unit(
                func,
                frame,
                mir::InstKind::Memcpy {
                    dst: slot,
                    src: val,
                    len: res_mir.size_bytes(),
                },
            );
            return;
        }
        let narrowed = self.convert(func, frame, val, arm_fe_ty, res_fe_ty);
        self.store(func, frame, slot, narrowed, false);
    }
}
