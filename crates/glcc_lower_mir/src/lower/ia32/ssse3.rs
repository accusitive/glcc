//! SSSE3 packed-integer operations (128-bit and MMX forms alike).
//! The 128-bit forms lower to one [`mir::InstKind::Sssea`] each,
//! which x86 backends instruction-select to the real SSSE3 opcode
//! (other targets reject the operation, as GCC rejects these
//! builtins there); the MMX forms (8-byte images) use lane
//! compositions over staged operands in pure MIR, like the SSE2
//! integer lanes. Operands stage through scratch slots and lanes
//! load at the width the operation names, whatever the operand
//! spelling.

use super::super::*;

impl<'s, 'i> Lowerer<'s, 'i> {
    /// Stage one operand through a scratch slot and return the slot.
    #[allow(clippy::too_many_arguments)]
    fn ssse3_stage(
        &self,
        module: &mut mir::ModuleBuilder,
        func: &mut mir::Function,
        frame: &mut Frame,
        funcs: &HashMap<fe::sema::DeclId, mir::Func>,
        externs: &HashMap<fe::sema::DeclId, mir::Extern>,
        globals: &HashMap<fe::sema::DeclId, mir::Global>,
        expr: &fe::check::CheckedExpr,
    ) -> mir::Value {
        let v = self.expr_value(module, func, frame, funcs, externs, globals, expr);
        self.vec_stage(func, frame, v, &expr.ty).1
    }

    /// Lane `lane` of a staged operand, loaded at `elem` width.
    fn ssse3_lane(&self, func: &mut mir::Function, frame: &mut Frame, slot: mir::Value, lane: u32, elem: &mir::Ty) -> mir::Value {
        let idx = self.iconst(func, 64, i128::from(lane));
        let addr = self.scaled_index_addr(func, frame, slot, idx, &fe::parse::Ty::LongLong, elem.size_bytes(), elem.clone()).0;
        self.load(func, frame, addr, elem.clone(), false)
    }

    /// One signed or unsigned lane of a staged operand, widened to 64 bits.
    fn ssse3_wide_lane(&self, func: &mut mir::Function, frame: &mut Frame, slot: mir::Value, lane: u32, elem: &mir::Ty, signed: bool) -> mir::Value {
        let x = self.ssse3_lane(func, frame, slot, lane, elem);
        self.lane_widen(func, frame, x, signed)
    }

    /// Lower one SSSE3 operation: a dedicated MIR op for the 128-bit
    /// forms (x86 backends instruction-select it; other targets
    /// reject it), the scalar lane expansion for the MMX forms.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_ia32_ssse3(
        &self,
        module: &mut mir::ModuleBuilder,
        func: &mut mir::Function,
        frame: &mut Frame,
        funcs: &HashMap<fe::sema::DeclId, mir::Func>,
        externs: &HashMap<fe::sema::DeclId, mir::Extern>,
        globals: &HashMap<fe::sema::DeclId, mir::Global>,
        op: &fe::check::Ia32Op,
        args: &[fe::check::CheckedExpr],
        fe_ty: &fe::parse::Ty,
    ) -> mir::Value {
        let vec_ty = lower_ty(fe_ty, self.sema, self.interner);
        if !matches!(vec_ty, mir::Ty::Vector { .. }) {
            return self.lower_ia32_ssse3_scalar(module, func, frame, funcs, externs, globals, op, args, fe_ty);
        }
        let sop = match op {
            fe::check::Ia32Op::SsseaHBin { add: true, sat: false } => mir::SsseaOp::HAdd,
            fe::check::Ia32Op::SsseaHBin { add: true, sat: true } => mir::SsseaOp::HAddSat,
            fe::check::Ia32Op::SsseaHBin { add: false, sat: false } => mir::SsseaOp::HSub,
            fe::check::Ia32Op::SsseaHBin { add: false, sat: true } => mir::SsseaOp::HSubSat,
            fe::check::Ia32Op::SsseaMaddUbsw => mir::SsseaOp::MaddUbs,
            fe::check::Ia32Op::SsseaMulHrsw => mir::SsseaOp::MulHrs,
            fe::check::Ia32Op::SsseaShufB => mir::SsseaOp::ShufB,
            fe::check::Ia32Op::SsseaSign => mir::SsseaOp::Sign,
            fe::check::Ia32Op::SsseaAlignR => mir::SsseaOp::AlignR,
            fe::check::Ia32Op::SsseaAbs => mir::SsseaOp::Abs,
            _ => unreachable!("ssse3 ia32 operation routed to the wrong family"),
        };
        let imm = if matches!(sop, mir::SsseaOp::AlignR) {
            match fe::eval::eval_const(&args[2], self.sema, self.interner) {
                Some(fe::eval::Value::Int(n)) => n,
                _ => panic!("palignr bit count must be a constant"),
            }
        } else {
            0
        };
        if matches!(sop, mir::SsseaOp::AlignR) && (imm < 0 || imm / 8 >= 32) {
            let zero = self.iconst(func, 128, 0);
            return self.emit(func, frame, mir::InstKind::Bitcast(zero), vec_ty);
        }
        let lhs = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
        let rhs = if args.len() > 1 && !matches!(sop, mir::SsseaOp::Abs) {
            Some(self.expr_value(module, func, frame, funcs, externs, globals, &args[1]))
        } else {
            None
        };
        let imm = u32::try_from(imm).unwrap_or(0);
        self.emit(func, frame, mir::InstKind::Sssea { op: sop, lhs, rhs, imm }, vec_ty)
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_ia32_ssse3_scalar(
        &self,
        module: &mut mir::ModuleBuilder,
        func: &mut mir::Function,
        frame: &mut Frame,
        funcs: &HashMap<fe::sema::DeclId, mir::Func>,
        externs: &HashMap<fe::sema::DeclId, mir::Extern>,
        globals: &HashMap<fe::sema::DeclId, mir::Global>,
        op: &fe::check::Ia32Op,
        args: &[fe::check::CheckedExpr],
        fe_ty: &fe::parse::Ty,
    ) -> mir::Value {
        match op {
            fe::check::Ia32Op::SsseaHBin { add, sat } => {
                let a_slot = self.ssse3_stage(module, func, frame, funcs, externs, globals, &args[0]);
                let b_slot = self.ssse3_stage(module, func, frame, funcs, externs, globals, &args[1]);
                let (vec_ty, elem, lanes) = self.vec128_result(fe_ty);
                let bits = (elem.size_bytes() * 8) as u32;
                let (add, sat) = (*add, *sat);
                let slot = self.alloca(func, frame, vec_ty);
                let half = lanes / 2;
                for i in 0..lanes {
                    let (src, pair) = if i < half { (a_slot, i) } else { (b_slot, i - half) };
                    let x = self.ssse3_wide_lane(func, frame, src, 2 * pair, &elem, true);
                    let y = self.ssse3_wide_lane(func, frame, src, 2 * pair + 1, &elem, true);
                    let r = self.emit(func, frame, if add { mir::InstKind::Add(x, y) } else { mir::InstKind::Sub(x, y) }, mir::Ty::int(64));
                    let r = if sat { self.lane_clamp(func, frame, r, bits, true) } else { r };
                    self.vec128_store_lane(func, frame, slot, i, r, &elem);
                }
                self.load(func, frame, slot, lower_ty(fe_ty, self.sema, self.interner), false)
            }
            fe::check::Ia32Op::SsseaMaddUbsw => {
                let a_slot = self.ssse3_stage(module, func, frame, funcs, externs, globals, &args[0]);
                let b_slot = self.ssse3_stage(module, func, frame, funcs, externs, globals, &args[1]);
                let (vec_ty, elem, lanes) = self.vec128_result(fe_ty);
                let byte = mir::Ty::int(8);
                let slot = self.alloca(func, frame, vec_ty);
                for i in 0..lanes {
                    let a0 = self.ssse3_wide_lane(func, frame, a_slot, 2 * i, &byte, false);
                    let a1 = self.ssse3_wide_lane(func, frame, a_slot, 2 * i + 1, &byte, false);
                    let b0 = self.ssse3_wide_lane(func, frame, b_slot, 2 * i, &byte, true);
                    let b1 = self.ssse3_wide_lane(func, frame, b_slot, 2 * i + 1, &byte, true);
                    let p0 = self.emit(func, frame, mir::InstKind::Mul(a0, b0), mir::Ty::int(64));
                    let p1 = self.emit(func, frame, mir::InstKind::Mul(a1, b1), mir::Ty::int(64));
                    let s = self.emit(func, frame, mir::InstKind::Add(p0, p1), mir::Ty::int(64));
                    let s = self.lane_clamp(func, frame, s, 16, true);
                    self.vec128_store_lane(func, frame, slot, i, s, &elem);
                }
                self.load(func, frame, slot, lower_ty(fe_ty, self.sema, self.interner), false)
            }
            fe::check::Ia32Op::SsseaMulHrsw => {
                let a_slot = self.ssse3_stage(module, func, frame, funcs, externs, globals, &args[0]);
                let b_slot = self.ssse3_stage(module, func, frame, funcs, externs, globals, &args[1]);
                let (vec_ty, elem, lanes) = self.vec128_result(fe_ty);
                let slot = self.alloca(func, frame, vec_ty);
                for i in 0..lanes {
                    let x = self.ssse3_wide_lane(func, frame, a_slot, i, &elem, true);
                    let y = self.ssse3_wide_lane(func, frame, b_slot, i, &elem, true);
                    let p = self.emit(func, frame, mir::InstKind::Mul(x, y), mir::Ty::int(64));
                    let round = self.iconst(func, 64, 1 << 14);
                    let p = self.emit(func, frame, mir::InstKind::Add(p, round), mir::Ty::int(64));
                    let sh = self.iconst(func, 64, 15);
                    let r = self.emit(func, frame, mir::InstKind::AShr(p, sh), mir::Ty::int(64));
                    self.vec128_store_lane(func, frame, slot, i, r, &elem);
                }
                self.load(func, frame, slot, lower_ty(fe_ty, self.sema, self.interner), false)
            }
            fe::check::Ia32Op::SsseaShufB => {
                let a_slot = self.ssse3_stage(module, func, frame, funcs, externs, globals, &args[0]);
                let b_slot = self.ssse3_stage(module, func, frame, funcs, externs, globals, &args[1]);
                let (vec_ty, elem, lanes) = self.vec128_result(fe_ty);
                let slot = self.alloca(func, frame, vec_ty);
                let mask = self.iconst(func, 64, i128::from(lanes - 1));
                let high_bit = self.iconst(func, 64, 128);
                for i in 0..lanes {
                    let ctl = self.ssse3_wide_lane(func, frame, b_slot, i, &elem, false);
                    let idx = self.emit(func, frame, mir::InstKind::And(ctl, mask), mir::Ty::int(64));
                    let mut sel = self.iconst(func, 64, 0);
                    for j in 0..lanes {
                        let src = self.ssse3_wide_lane(func, frame, a_slot, j, &elem, false);
                        let want = self.iconst(func, 64, i128::from(j));
                        let cond = self.emit(
                            func,
                            frame,
                            mir::InstKind::Icmp {
                                pred: mir::IcmpPred::Eq,
                                lhs: idx,
                                rhs: want,
                            },
                            mir::Ty::Bool,
                        );
                        sel = self.emit(
                            func,
                            frame,
                            mir::InstKind::Select {
                                cond,
                                then_val: src,
                                else_val: sel,
                            },
                            mir::Ty::int(64),
                        );
                    }
                    let in_range = self.emit(
                        func,
                        frame,
                        mir::InstKind::Icmp {
                            pred: mir::IcmpPred::Ult,
                            lhs: ctl,
                            rhs: high_bit,
                        },
                        mir::Ty::Bool,
                    );
                    let zero = self.iconst(func, 64, 0);
                    let r = self.emit(
                        func,
                        frame,
                        mir::InstKind::Select {
                            cond: in_range,
                            then_val: sel,
                            else_val: zero,
                        },
                        mir::Ty::int(64),
                    );
                    self.vec128_store_lane(func, frame, slot, i, r, &elem);
                }
                self.load(func, frame, slot, lower_ty(fe_ty, self.sema, self.interner), false)
            }
            fe::check::Ia32Op::SsseaSign => {
                let a_slot = self.ssse3_stage(module, func, frame, funcs, externs, globals, &args[0]);
                let b_slot = self.ssse3_stage(module, func, frame, funcs, externs, globals, &args[1]);
                let (vec_ty, elem, lanes) = self.vec128_result(fe_ty);
                let slot = self.alloca(func, frame, vec_ty);
                for i in 0..lanes {
                    let x = self.ssse3_wide_lane(func, frame, a_slot, i, &elem, true);
                    let c = self.ssse3_wide_lane(func, frame, b_slot, i, &elem, true);
                    let zero = self.iconst(func, 64, 0);
                    let neg_x = self.emit(func, frame, mir::InstKind::Sub(zero, x), mir::Ty::int(64));
                    let pos = self.emit(
                        func,
                        frame,
                        mir::InstKind::Icmp {
                            pred: mir::IcmpPred::Sgt,
                            lhs: c,
                            rhs: zero,
                        },
                        mir::Ty::Bool,
                    );
                    let neg = self.emit(
                        func,
                        frame,
                        mir::InstKind::Icmp {
                            pred: mir::IcmpPred::Slt,
                            lhs: c,
                            rhs: zero,
                        },
                        mir::Ty::Bool,
                    );
                    let r = self.emit(
                        func,
                        frame,
                        mir::InstKind::Select {
                            cond: neg,
                            then_val: neg_x,
                            else_val: zero,
                        },
                        mir::Ty::int(64),
                    );
                    let r = self.emit(
                        func,
                        frame,
                        mir::InstKind::Select {
                            cond: pos,
                            then_val: x,
                            else_val: r,
                        },
                        mir::Ty::int(64),
                    );
                    self.vec128_store_lane(func, frame, slot, i, r, &elem);
                }
                self.load(func, frame, slot, lower_ty(fe_ty, self.sema, self.interner), false)
            }
            fe::check::Ia32Op::SsseaAlignR => {
                let bits = match fe::eval::eval_const(&args[2], self.sema, self.interner) {
                    Some(fe::eval::Value::Int(n)) => n,
                    _ => panic!("palignr bit count must be a constant"),
                };
                let a_slot = self.ssse3_stage(module, func, frame, funcs, externs, globals, &args[0]);
                let b_slot = self.ssse3_stage(module, func, frame, funcs, externs, globals, &args[1]);
                let vec_ty = lower_ty(fe_ty, self.sema, self.interner);
                let bytes = self.vector_shape(fe_ty).bytes as u32;
                let byte = mir::Ty::int(8);
                let slot = self.alloca(func, frame, vec_ty);
                for i in 0..bytes {
                    let src = i128::from(i) + bits / 8;
                    let val = if src < 0 || src >= 2 * i128::from(bytes) {
                        self.iconst(func, 64, 0)
                    } else if src < i128::from(bytes) {
                        self.ssse3_wide_lane(func, frame, b_slot, src as u32, &byte, false)
                    } else {
                        self.ssse3_wide_lane(func, frame, a_slot, (src - i128::from(bytes)) as u32, &byte, false)
                    };
                    self.vec128_store_lane(func, frame, slot, i, val, &byte);
                }
                self.load(func, frame, slot, lower_ty(fe_ty, self.sema, self.interner), false)
            }
            fe::check::Ia32Op::SsseaAbs => {
                let a_slot = self.ssse3_stage(module, func, frame, funcs, externs, globals, &args[0]);
                let (vec_ty, elem, lanes) = self.vec128_result(fe_ty);
                let slot = self.alloca(func, frame, vec_ty);
                for i in 0..lanes {
                    let x = self.ssse3_wide_lane(func, frame, a_slot, i, &elem, true);
                    let zero = self.iconst(func, 64, 0);
                    let neg_x = self.emit(func, frame, mir::InstKind::Sub(zero, x), mir::Ty::int(64));
                    let neg = self.emit(
                        func,
                        frame,
                        mir::InstKind::Icmp {
                            pred: mir::IcmpPred::Slt,
                            lhs: x,
                            rhs: zero,
                        },
                        mir::Ty::Bool,
                    );
                    let r = self.emit(
                        func,
                        frame,
                        mir::InstKind::Select {
                            cond: neg,
                            then_val: neg_x,
                            else_val: x,
                        },
                        mir::Ty::int(64),
                    );
                    self.vec128_store_lane(func, frame, slot, i, r, &elem);
                }
                self.load(func, frame, slot, lower_ty(fe_ty, self.sema, self.interner), false)
            }
            _ => unreachable!("ssse3 ia32 operation routed to the wrong family"),
        }
    }
}
