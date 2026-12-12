use super::super::*;

impl<'s, 'i> Lowerer<'s, 'i> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_binary(
        &self,
        module: &mut mir::ModuleBuilder,
        func: &mut mir::Function,
        frame: &mut Frame,
        funcs: &HashMap<fe::sema::DeclId, mir::Func>,
        externs: &HashMap<fe::sema::DeclId, mir::Extern>,
        globals: &HashMap<fe::sema::DeclId, mir::Global>,
        expr: &fe::check::CheckedExpr,
        op: &fe::parse::BinaryOp,
        lhs: &fe::check::CheckedExpr,
        rhs: &fe::check::CheckedExpr,
        mir_ty: mir::Ty,
    ) -> mir::Value {
        use fe::parse::BinaryOp::*;
        // Short-circuit operators must not evaluate the right
        // side eagerly.
        if matches!(op, And | Or) {
            return self.logical(module, func, frame, funcs, externs, globals, op, lhs, rhs, &mir_ty);
        }
        // Comma evaluates both sides for effects and yields the
        // right one, whatever their types (either side may be
        // a pointer without implying pointer arithmetic).
        if matches!(op, Comma) {
            self.expr_value(module, func, frame, funcs, externs, globals, lhs);
            return self.expr_value(module, func, frame, funcs, externs, globals, rhs);
        }
        let lhs_ty = lower_ty(&lhs.ty, self.sema, self.interner);
        let lhs_ptr = matches!(lhs_ty, mir::Ty::Ptr { .. });
        let rhs_ptr = matches!(lower_ty(&rhs.ty, self.sema, self.interner), mir::Ty::Ptr { .. });
        if lhs_ptr || rhs_ptr {
            return self.pointer_binary(module, func, frame, funcs, externs, globals, op, lhs, rhs, &mir_ty);
        }
        // Complex operands compute part-wise: `==`/`!=`
        // conjoin part equality, arithmetic follows the C
        // pair formulas. Both sides share the operand type
        // through the usual arithmetic conversions, so
        // either side names it.
        if is_complex(&lhs.ty) || is_complex(&rhs.ty) {
            let x = self.expr_value(module, func, frame, funcs, externs, globals, lhs);
            let y = self.expr_value(module, func, frame, funcs, externs, globals, rhs);
            if matches!(op, Eq | Ne) {
                return self.complex_cmp(func, frame, op, x, y, &lhs.ty, &mir_ty);
            }
            return self.complex_binop(func, frame, op, x, y, &lhs.ty);
        }
        // GNU vectors compute lane-wise: the scalar operand
        // splats in, comparisons yield integer mask vectors
        // (see `vector_binary`).
        if fe::check::is_vector(&lhs.ty) || fe::check::is_vector(&rhs.ty) {
            return self.vector_binary(module, func, frame, funcs, externs, globals, *op, lhs, rhs, &mir_ty);
        }
        // Comparisons finish through `Bool` conversion directly.
        if matches!(op, Lt | Le | Gt | Ge | Eq | Ne) {
            let x = self.expr_value(module, func, frame, funcs, externs, globals, lhs);
            let y = self.expr_value(module, func, frame, funcs, externs, globals, rhs);
            let (signed, float) = (is_signed(&lhs.ty, self.sema), matches!(lhs_ty, mir::Ty::Float(_)));
            // Ordering against an infinity is decidable without
            // evaluating the other side: nothing exceeds +inf and
            // nothing is below -inf (NaN compares false too), the
            // fold GCC makes for `x > __builtin_inf()` even at -O0.
            if float {
                let inf_sign = |e: &fe::check::CheckedExpr<'_>| match fe::eval::eval_const(e, self.sema, self.interner) {
                    Some(fe::eval::Value::Float(f)) if f.is_infinite() => Some(f.is_negative()),
                    _ => None,
                };
                let always_false = matches!(
                    (op, inf_sign(rhs), inf_sign(lhs)),
                    (Gt, Some(false), _) | (Lt, Some(true), _) | (Lt, _, Some(false)) | (Gt, _, Some(true))
                );
                if always_false {
                    let test = self.emit(
                        func,
                        frame,
                        mir::InstKind::Fcmp {
                            pred: mir::FcmpPred::Lt,
                            lhs: x,
                            rhs: x,
                        },
                        mir::Ty::Bool,
                    );
                    return self.convert_bool(func, frame, test, &mir_ty);
                }
            }
            let kind = match (op, float, signed) {
                (Lt, true, _) => mir::InstKind::Fcmp {
                    pred: mir::FcmpPred::Lt,
                    lhs: x,
                    rhs: y,
                },
                (Le, true, _) => mir::InstKind::Fcmp {
                    pred: mir::FcmpPred::Le,
                    lhs: x,
                    rhs: y,
                },
                (Gt, true, _) => mir::InstKind::Fcmp {
                    pred: mir::FcmpPred::Gt,
                    lhs: x,
                    rhs: y,
                },
                (Ge, true, _) => mir::InstKind::Fcmp {
                    pred: mir::FcmpPred::Ge,
                    lhs: x,
                    rhs: y,
                },
                (Eq, true, _) => mir::InstKind::Fcmp {
                    pred: mir::FcmpPred::Eq,
                    lhs: x,
                    rhs: y,
                },
                (Ne, true, _) => mir::InstKind::Fcmp {
                    pred: mir::FcmpPred::Ne,
                    lhs: x,
                    rhs: y,
                },
                (Lt, false, true) => mir::InstKind::Icmp {
                    pred: mir::IcmpPred::Slt,
                    lhs: x,
                    rhs: y,
                },
                (Le, false, true) => mir::InstKind::Icmp {
                    pred: mir::IcmpPred::Sle,
                    lhs: x,
                    rhs: y,
                },
                (Gt, false, true) => mir::InstKind::Icmp {
                    pred: mir::IcmpPred::Sgt,
                    lhs: x,
                    rhs: y,
                },
                (Ge, false, true) => mir::InstKind::Icmp {
                    pred: mir::IcmpPred::Sge,
                    lhs: x,
                    rhs: y,
                },
                (Eq, false, _) => mir::InstKind::Icmp {
                    pred: mir::IcmpPred::Eq,
                    lhs: x,
                    rhs: y,
                },
                (Ne, false, _) => mir::InstKind::Icmp {
                    pred: mir::IcmpPred::Ne,
                    lhs: x,
                    rhs: y,
                },
                _ => self.int_cmp(op, signed, x, y),
            };
            let test = self.emit(func, frame, kind, mir::Ty::Bool);
            return self.convert_bool(func, frame, test, &mir_ty);
        }
        let x = self.expr_value(module, func, frame, funcs, externs, globals, lhs);
        let y = self.expr_value(module, func, frame, funcs, externs, globals, rhs);
        let kind = match (op, &lhs_ty) {
            (Add, mir::Ty::Float(_)) => mir::InstKind::FAdd(x, y),
            (Sub, mir::Ty::Float(_)) => mir::InstKind::FSub(x, y),
            (Mul, mir::Ty::Float(_)) => mir::InstKind::FMul(x, y),
            (Div, mir::Ty::Float(_)) => mir::InstKind::FDiv(x, y),
            (Add, _) => mir::InstKind::Add(x, y),
            (Sub, _) => mir::InstKind::Sub(x, y),
            (Mul, _) => mir::InstKind::Mul(x, y),
            (Div, _) => {
                if is_signed(&lhs.ty, self.sema) {
                    mir::InstKind::Sdiv(x, y)
                } else {
                    mir::InstKind::Udiv(x, y)
                }
            }
            (Rem, mir::Ty::Float(_)) => todo!("float remainder lowering"),
            (Rem, _) => {
                if is_signed(&lhs.ty, self.sema) {
                    mir::InstKind::Srem(x, y)
                } else {
                    mir::InstKind::Urem(x, y)
                }
            }
            (Shl, _) => mir::InstKind::Shl(x, y),
            (Shr, _) => {
                if is_signed(&lhs.ty, self.sema) {
                    mir::InstKind::AShr(x, y)
                } else {
                    mir::InstKind::LShr(x, y)
                }
            }
            (BitAnd, _) => mir::InstKind::And(x, y),
            (BitXor, _) => mir::InstKind::Xor(x, y),
            (BitOr, _) => mir::InstKind::Or(x, y),
            _ => todo!("binary operator lowering"),
        };
        let value = self.emit(func, frame, kind, mir_ty.clone());
        self.reduce_bitfield_precision(func, frame, value, expr, mir_ty)
    }

    /// Short-circuit `&&`/`||`: the right side evaluates only on the
    /// deciding path. The decided value crosses through a slot, since
    /// this frame never passes block arguments.
    pub(crate) fn logical(
        &self,
        module: &mut mir::ModuleBuilder,
        func: &mut mir::Function,
        frame: &mut Frame,
        funcs: &HashMap<fe::sema::DeclId, mir::Func>,
        externs: &HashMap<fe::sema::DeclId, mir::Extern>,
        globals: &HashMap<fe::sema::DeclId, mir::Global>,
        op: &fe::parse::BinaryOp,
        lhs: &fe::check::CheckedExpr,
        rhs: &fe::check::CheckedExpr,
        mir_ty: &mir::Ty,
    ) -> mir::Value {
        let is_and = matches!(op, fe::parse::BinaryOp::And);
        let slot = self.alloca(func, frame, mir_ty.clone());
        let first = self.bool_of(module, func, frame, funcs, externs, globals, lhs);
        let rhs_block = func.push_block(vec![]);
        let bypass = func.push_block(vec![]);
        let merge = func.push_block(vec![]);
        let (go, stop) = if is_and { (rhs_block, bypass) } else { (bypass, rhs_block) };
        self.terminate(
            func,
            frame,
            mir::Terminator::CondBr {
                cond: first,
                then_block: go,
                else_block: stop,
                then_args: Default::default(),
                else_args: Default::default(),
            },
        );
        // Bypass edge: the first value already decides. Both sides
        // widen from `Bool` to the C result width before storing.
        frame.current = Some(bypass);
        let first_wide = self.convert_bool(func, frame, first, mir_ty);
        self.store(func, frame, slot, first_wide, false);
        self.branch(func, frame, merge, vec![]);
        // Deciding edge: evaluate the right side.
        frame.current = Some(rhs_block);
        let second = self.bool_of(module, func, frame, funcs, externs, globals, rhs);
        let second_wide = self.convert_bool(func, frame, second, mir_ty);
        self.store(func, frame, slot, second_wide, false);
        self.branch(func, frame, merge, vec![]);
        frame.current = Some(merge);
        self.load(func, frame, slot, mir_ty.clone(), false)
    }

    /// Apply a compound assignment's operation to the lvalue's current
    /// value (`x`, converted to `op_ty`) and the converted rhs (`y`,
    /// of type `rhs_ty`), producing a value of `op_ty` (MIR type
    /// `mir_ty`). Pointer arithmetic scales by the pointee size through
    /// byte arithmetic, like `pointer_binary`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compound_op(
        &self,
        _module: &mut mir::ModuleBuilder,
        func: &mut mir::Function,
        frame: &mut Frame,
        _funcs: &HashMap<fe::sema::DeclId, mir::Func>,
        _externs: &HashMap<fe::sema::DeclId, mir::Extern>,
        _globals: &HashMap<fe::sema::DeclId, mir::Global>,
        op: &fe::parse::AssignOp,
        x: mir::Value,
        op_ty: &fe::parse::Ty,
        y: mir::Value,
        rhs_ty: &fe::parse::Ty,
        mir_ty: &mir::Ty,
    ) -> mir::Value {
        use fe::parse::BinaryOp::*;
        if let fe::parse::Ty::Pointer { pointee, .. } = op_ty.unqualified() {
            // GNU void-pointer arithmetic: `void` (and function)
            // pointees step by one byte.
            let scale = match pointee.unqualified() {
                fe::parse::Ty::Void | fe::parse::Ty::Func { .. } => 1,
                _ => self.sema.type_size(pointee, self.interner).expect("sized pointee"),
            };
            let (index, index_ty) = if matches!(op, fe::parse::AssignOp::Sub) {
                (self.pointer_sub_index(func, frame, y, rhs_ty), fe::parse::Ty::LongLong)
            } else {
                (y, rhs_ty.clone())
            };
            let mir::Ty::Ptr { pointee: obj, .. } = mir_ty.clone() else {
                panic!("compound pointer assignment without a pointer result");
            };
            let (addr, _) = self.scaled_index_addr(func, frame, x, index, &index_ty, scale, obj.as_ref().clone());
            return addr;
        }
        let bin_op = compound_bin_op(op);
        if is_complex(op_ty) {
            return self.complex_binop(func, frame, &bin_op, x, y, op_ty);
        }
        if fe::check::is_vector(op_ty) {
            // Both operands already carry the vector type (the
            // caller converted them): share the vector binary tail
            // so float lanes take FAdd & kin and bit-punned images
            // expand per lane, instead of integer ops on the image.
            let shape = self.vector_shape(op_ty);
            let result_ty = lower_ty(op_ty, self.sema, self.interner);
            return self.vector_binary_values(func, frame, bin_op, x, y, &shape, &result_ty, false);
        }
        let kind = match (bin_op, lower_ty(op_ty, self.sema, self.interner)) {
            (Add, mir::Ty::Float(_)) => mir::InstKind::FAdd(x, y),
            (Sub, mir::Ty::Float(_)) => mir::InstKind::FSub(x, y),
            (Mul, mir::Ty::Float(_)) => mir::InstKind::FMul(x, y),
            (Div, mir::Ty::Float(_)) => mir::InstKind::FDiv(x, y),
            (Add, _) => mir::InstKind::Add(x, y),
            (Sub, _) => mir::InstKind::Sub(x, y),
            (Mul, _) => mir::InstKind::Mul(x, y),
            (Div, _) => {
                if is_signed(op_ty, self.sema) {
                    mir::InstKind::Sdiv(x, y)
                } else {
                    mir::InstKind::Udiv(x, y)
                }
            }
            (Rem, mir::Ty::Float(_)) => todo!("float remainder lowering"),
            (Rem, _) => {
                if is_signed(op_ty, self.sema) {
                    mir::InstKind::Srem(x, y)
                } else {
                    mir::InstKind::Urem(x, y)
                }
            }
            (Shl, _) => mir::InstKind::Shl(x, y),
            (Shr, _) => {
                if is_signed(op_ty, self.sema) {
                    mir::InstKind::AShr(x, y)
                } else {
                    mir::InstKind::LShr(x, y)
                }
            }
            (BitAnd, _) => mir::InstKind::And(x, y),
            (BitXor, _) => mir::InstKind::Xor(x, y),
            (BitOr, _) => mir::InstKind::Or(x, y),
            _ => todo!("compound assignment operator lowering"),
        };
        // The combination runs in the operator's type (`long double x`
        // with `int g` in `g += x`), not the lvalue's: the caller
        // narrows the result afterwards.
        let result_ty = lower_ty(op_ty, self.sema, self.interner);
        self.emit(func, frame, kind, result_ty)
    }

    /// Pointer-involving binary operators: scaled `p + i` / `p - i`
    /// through GEP element steps, `p - q` as a scaled byte difference,
    /// and unsigned comparisons.
    pub(crate) fn pointer_binary(
        &self,
        module: &mut mir::ModuleBuilder,
        func: &mut mir::Function,
        frame: &mut Frame,
        funcs: &HashMap<fe::sema::DeclId, mir::Func>,
        externs: &HashMap<fe::sema::DeclId, mir::Extern>,
        globals: &HashMap<fe::sema::DeclId, mir::Global>,
        op: &fe::parse::BinaryOp,
        lhs: &fe::check::CheckedExpr,
        rhs: &fe::check::CheckedExpr,
        mir_ty: &mir::Ty,
    ) -> mir::Value {
        use fe::parse::BinaryOp::*;
        match op {
            Add => {
                // Either side may carry the pointer. Steps scale by
                // the frontend pointee size through byte arithmetic:
                // the MIR pointee is erased, so a GEP element step
                // cannot know the stride.
                let (ptr_expr, idx_expr) = match (lhs.ty.unqualified(), rhs.ty.unqualified()) {
                    (fe::parse::Ty::Pointer { .. }, _) => (lhs, rhs),
                    (_, fe::parse::Ty::Pointer { .. }) => (rhs, lhs),
                    _ => panic!("pointer addition without a pointer"),
                };
                let fe::parse::Ty::Pointer { pointee, .. } = ptr_expr.ty.unqualified() else {
                    panic!("pointer addition without a pointer");
                };
                let base = self.expr_value(module, func, frame, funcs, externs, globals, ptr_expr);
                let index = self.expr_value(module, func, frame, funcs, externs, globals, idx_expr);
                let mir::Ty::Ptr { pointee: obj, .. } = mir_ty.clone() else {
                    panic!("pointer addition without a pointer result");
                };
                let (sum, _) = if Self::ty_is_vm(pointee) {
                    let scale = self.pointee_stride(module, func, frame, funcs, externs, globals, ptr_expr, pointee);
                    self.scaled_index_addr_dyn(func, frame, base, index, &idx_expr.ty, scale, obj.as_ref().clone())
                } else {
                    self.scaled_index_addr(func, frame, base, index, &idx_expr.ty, self.pointee_size(pointee), obj.as_ref().clone())
                };
                sum
            }
            Sub => {
                let lhs_ptr = matches!(lhs.ty.unqualified(), fe::parse::Ty::Pointer { .. });
                let rhs_ptr = matches!(rhs.ty.unqualified(), fe::parse::Ty::Pointer { .. });
                if lhs_ptr && rhs_ptr {
                    // `p - q`: byte difference scaled down by the element
                    // size, which a variably modified pointee computes at
                    // runtime (`int (*)[h][w]`).
                    let fe::parse::Ty::Pointer { pointee, .. } = lhs.ty.unqualified() else {
                        panic!("pointer difference without a pointer");
                    };
                    let scale = self.pointee_stride(module, func, frame, funcs, externs, globals, lhs, pointee);
                    let x = self.expr_value(module, func, frame, funcs, externs, globals, lhs);
                    let y = self.expr_value(module, func, frame, funcs, externs, globals, rhs);
                    let wide_x = self.emit(func, frame, mir::InstKind::PtrToInt(x), mir::Ty::int(64));
                    let wide_y = self.emit(func, frame, mir::InstKind::PtrToInt(y), mir::Ty::int(64));
                    let diff = self.emit(func, frame, mir::InstKind::Sub(wide_x, wide_y), mir::Ty::int(64));
                    let quot = self.emit(func, frame, mir::InstKind::Sdiv(diff, scale), mir::Ty::int(64));
                    return self.convert_int_width(func, frame, quot, 64, mir_ty);
                }
                if !lhs_ptr {
                    panic!("pointer subtraction without a pointer minuend");
                }
                let fe::parse::Ty::Pointer { pointee, .. } = lhs.ty.unqualified() else {
                    panic!("pointer subtraction without a pointer minuend");
                };
                let base = self.expr_value(module, func, frame, funcs, externs, globals, lhs);
                let index = self.expr_value(module, func, frame, funcs, externs, globals, rhs);
                let neg = self.pointer_sub_index(func, frame, index, &rhs.ty);
                let mir::Ty::Ptr { pointee: obj, .. } = mir_ty.clone() else {
                    panic!("pointer subtraction without a pointer result");
                };
                let (diff, _) = if Self::ty_is_vm(pointee) {
                    let scale = self.pointee_stride(module, func, frame, funcs, externs, globals, lhs, pointee);
                    self.scaled_index_addr_dyn(func, frame, base, neg, &fe::parse::Ty::LongLong, scale, obj.as_ref().clone())
                } else {
                    self.scaled_index_addr(func, frame, base, neg, &fe::parse::Ty::LongLong, self.pointee_size(pointee), obj.as_ref().clone())
                };
                diff
            }
            Lt | Le | Gt | Ge | Eq | Ne => {
                let x = self.expr_value(module, func, frame, funcs, externs, globals, lhs);
                let y = self.expr_value(module, func, frame, funcs, externs, globals, rhs);
                let pred = match op {
                    Lt => mir::IcmpPred::Ult,
                    Le => mir::IcmpPred::Ule,
                    Gt => mir::IcmpPred::Ugt,
                    Ge => mir::IcmpPred::Uge,
                    Eq => mir::IcmpPred::Eq,
                    Ne => mir::IcmpPred::Ne,
                    _ => panic!("not a comparison operator"),
                };
                let test = self.emit(func, frame, mir::InstKind::Icmp { pred, lhs: x, rhs: y }, mir::Ty::Bool);
                self.convert_bool(func, frame, test, mir_ty)
            }
            _ => panic!("pointer operator lowering: {op:?}"),
        }
    }

    /// Unsigned integer comparison. Signed and float cases are built
    /// inline at the use site; this covers what remains.
    pub(crate) fn int_cmp(&self, op: &fe::parse::BinaryOp, signed: bool, x: mir::Value, y: mir::Value) -> mir::InstKind {
        use fe::parse::BinaryOp::*;
        let pred = match (op, signed) {
            (Lt, false) => mir::IcmpPred::Ult,
            (Le, false) => mir::IcmpPred::Ule,
            (Gt, false) => mir::IcmpPred::Ugt,
            (Ge, false) => mir::IcmpPred::Uge,
            (Lt, true) => mir::IcmpPred::Slt,
            (Le, true) => mir::IcmpPred::Sle,
            (Gt, true) => mir::IcmpPred::Sgt,
            (Ge, true) => mir::IcmpPred::Sge,
            _ => panic!("not a comparison operator"),
        };
        mir::InstKind::Icmp { pred, lhs: x, rhs: y }
    }
}
