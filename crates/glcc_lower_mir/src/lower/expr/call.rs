use super::super::*;

impl<'s, 'i> Lowerer<'s, 'i> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_call(
        &self,
        module: &mut mir::ModuleBuilder,
        func: &mut mir::Function,
        frame: &mut Frame,
        funcs: &HashMap<fe::sema::DeclId, mir::Func>,
        externs: &HashMap<fe::sema::DeclId, mir::Extern>,
        globals: &HashMap<fe::sema::DeclId, mir::Global>,
        expr: &fe::check::CheckedExpr,
        callee: &fe::check::CheckedExpr,
        args: &[fe::check::CheckedExpr],
        mir_ty: mir::Ty,
    ) -> mir::Value {
        // A call naming a function entity (`f()`, `(*f)()`) is
        // direct; anything else (a function-pointer variable,
        // member, or arbitrary expression) evaluates to a code
        // address for an indirect call.
        let direct = match &callee.kind {
            fe::check::CheckedExprKind::Ident(id) => matches!(self.sema.decls[id.0 as usize].kind, fe::sema::BindingKind::Func).then_some(*id),
            fe::check::CheckedExprKind::Unary(fe::parse::UnaryOp::Deref, inner) => match &inner.kind {
                fe::check::CheckedExprKind::Ident(id) => matches!(self.sema.decls[id.0 as usize].kind, fe::sema::BindingKind::Func).then_some(*id),
                _ => None,
            },
            _ => None,
        };
        if let Some(id) = direct {
            // `va_start`/`va_end`/`va_copy` are calls to
            // compiler builtins by name; they lower to dedicated
            // MIR ops.
            if let Some(builtin) = self.va_builtin(id) {
                return self.lower_va_builtin(module, func, frame, funcs, externs, globals, builtin, args, &mir_ty);
            }
            // Single-instruction compiler builtins
            // (`__builtin_clzll`, `__builtin_ceil`, ...): no
            // library symbol stands behind them, so they lower
            // inline like the legacy backend instead of calling
            // out.
            if let Some(builtin) = self.scalar_builtin(id) {
                return self.lower_scalar_builtin(module, func, frame, funcs, externs, globals, builtin, args, &expr.ty, &mir_ty);
            }
            // prism (`-fprism`) vector builtins from prism.h:
            // expanded to shader operations, never calls.
            if self.sema.lang.prism
                && let Some(value) = self.lower_prism_builtin(module, func, frame, funcs, externs, globals, id, args, &mir_ty)
            {
                return value;
            }
            // NaN/infinity constructors (`__builtin_nanf`,
            // `__builtin_inff`, ...): no library symbol stands
            // behind them either (the runtime ships no stubs),
            // so they fold to constants inline. The tag argument
            // of `nan*` is a string literal without effects.
            if let Some(value) = self.fp_const_builtin(id, &mir_ty, func) {
                return value;
            }
            // Complex accessors and conjugates
            // (`__builtin_creal/cimag/conj/cabs` and the glibc
            // `creal/cimag/conj/cabs` spellings): lowered
            // directly off the components, so they work
            // without libm. Only exact signatures intercept,
            // so same-named user functions still call out
            // normally.
            if self.complex_builtin(id).is_some()
                && let Some(value) = self.lower_complex_builtin(module, func, frame, funcs, externs, globals, id, args)
            {
                return value;
            }
            if let Some(target) = funcs.get(&id) {
                let target = *target;
                return self.emit_call(
                    module,
                    func,
                    frame,
                    funcs,
                    externs,
                    globals,
                    args,
                    &mir_ty,
                    mir::InstKind::Call {
                        callee: target,
                        args: Default::default(),
                    },
                );
            }
            // Prototype-only functions are foreign imports.
            let Some(target) = externs.get(&id) else {
                let binding = &self.sema.decls[id.0 as usize];
                let name = binding.name.and_then(|n| self.interner.resolve(n)).unwrap_or("<anon>");
                panic!("call to undefined function '{name}'");
            };
            let target = *target;
            // The runtime `setjmp`: the function can be
            // re-entered here by `longjmp`, so passes must keep
            // its slots in memory.
            if self.sema.decls[id.0 as usize].name.and_then(|n| self.interner.resolve(n)) == Some("__glccrt_setjmp") {
                func.returns_twice = true;
            }
            return self.emit_call(
                module,
                func,
                frame,
                funcs,
                externs,
                globals,
                args,
                &mir_ty,
                mir::InstKind::CallExtern { target, args: Default::default() },
            );
        }
        let callee_addr = self.expr_value(module, func, frame, funcs, externs, globals, callee);
        let sig = self.indirect_sig(callee);
        self.emit_call(
            module,
            func,
            frame,
            funcs,
            externs,
            globals,
            args,
            &mir_ty,
            mir::InstKind::CallIndirect {
                callee: callee_addr,
                args: Default::default(),
                sig,
            },
        )
    }

    /// Lower call arguments and install a call instruction of any
    /// flavor: `template` carries the callee addressing with empty
    /// args, filled here. Void calls fabricate a unit value the
    /// statement layer discards.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_call(
        &self,
        module: &mut mir::ModuleBuilder,
        func: &mut mir::Function,
        frame: &mut Frame,
        funcs: &HashMap<fe::sema::DeclId, mir::Func>,
        externs: &HashMap<fe::sema::DeclId, mir::Extern>,
        globals: &HashMap<fe::sema::DeclId, mir::Global>,
        args: &[fe::check::CheckedExpr],
        mir_ty: &mir::Ty,
        template: mir::InstKind,
    ) -> mir::Value {
        let mut lowered_args = self.expr_values(module, func, frame, funcs, externs, globals, args);
        let kind = match template {
            mir::InstKind::Call { callee, .. } => {
                // A definition without a prototype fixes its own
                // arity: extra arguments still evaluate, but only the
                // declared parameters pass, and missing ones pass
                // undefined values (C89 untyped assembly). Variadic
                // callees take their tail as-is.
                let sig = &module.module.funcs[callee].sig;
                if !sig.variadic && lowered_args.len() > sig.params.len() {
                    lowered_args.truncate(sig.params.len());
                }
                while !sig.variadic && lowered_args.len() < sig.params.len() {
                    let ty = sig.params[lowered_args.len()].clone();
                    let undef = self.undef_value(func, ty);
                    lowered_args.push(undef);
                }
                mir::InstKind::Call {
                    callee,
                    args: lowered_args.into_iter().collect(),
                }
            }
            mir::InstKind::CallExtern { target, .. } => mir::InstKind::CallExtern {
                target,
                args: lowered_args.into_iter().collect(),
            },
            mir::InstKind::CallIndirect { callee, sig, .. } => mir::InstKind::CallIndirect {
                callee,
                args: lowered_args.into_iter().collect(),
                sig,
            },
            _ => panic!("emit_call needs a call template"),
        };
        let has_result = !mir_ty.is_void();
        let result = has_result.then(|| {
            func.values.push(mir::ValueData {
                ty: mir_ty.clone(),
                def: mir::Def::Inst(mir::Inst::from_usize(func.insts.len())),
            })
        });
        let block = self.live_block(func, frame);
        let inst = func.insts.push(mir::InstData {
            block,
            kind,
            result,
            loc: frame.loc,
        });
        if let Some(v) = result {
            func.values[v].def = mir::Def::Inst(inst);
        }
        func.blocks[block].insts.push(inst);
        result.unwrap_or_else(|| self.iconst(func, 32, 0))
    }

    /// The callee signature of an indirect call, from the pointed-to
    /// function type. The callee arrives as a pointer to function
    /// (through decay or a designator dereference); a bare function
    /// type covers designator positions.
    pub(crate) fn indirect_sig(&self, callee: &fe::check::CheckedExpr) -> mir::Signature {
        let func_ty = match callee.ty.unqualified() {
            fe::parse::Ty::Pointer { pointee, .. } => match pointee.unqualified() {
                fe::parse::Ty::Func { .. } => pointee.as_ref().clone(),
                _ => panic!("indirect call to non-function"),
            },
            fe::parse::Ty::Func { .. } => callee.ty.clone(),
            _ => panic!("indirect call to non-function"),
        };
        let fe::parse::Ty::Func {
            ret,
            params,
            variadic,
            prototyped,
        } = func_ty.unqualified()
        else {
            panic!("indirect call to non-function");
        };
        let mut sig = mir::Signature::new(params.iter().map(|p| self.lower_param_ty(p)).collect(), lower_ty(ret, self.sema, self.interner));
        sig.variadic = *variadic || !*prototyped;
        sig
    }
}
