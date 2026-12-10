//! PowerPC AltiVec builtin lowering (`__builtin_vec_*`).
//!
//! Most ops map straight onto MIR vector arithmetic. Three are
//! unfused or slot-scalarized: `vec_madd`/`vec_nmsub` emit
//! Mul+Add/Sub (MIR has no FMA; the rounding differs from the
//! fused VMX form in the last bit), and perm/sel/min/max/abs/
//! ceil/floor scalarize lane-wise through stack slots because
//! the shuffle/select shapes they need have no MIR form.

use super::super::*;
use glcc_frontend::check::AltivecOp;

impl<'s, 'i> Lowerer<'s, 'i> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_altivec(
        &self,
        module: &mut mir::ModuleBuilder,
        func: &mut mir::Function,
        frame: &mut Frame,
        funcs: &HashMap<fe::sema::DeclId, mir::Func>,
        externs: &HashMap<fe::sema::DeclId, mir::Extern>,
        globals: &HashMap<fe::sema::DeclId, mir::Global>,
        op: AltivecOp,
        args: &[fe::check::CheckedExpr],
        aux: Option<&[u32]>,
        mir_ty: mir::Ty,
    ) -> mir::Value {
        let vals: Vec<mir::Value> = args.iter().map(|a| self.expr_value(module, func, frame, funcs, externs, globals, a)).collect();
        let fe_ty = &args[0].ty;
        let shape = if matches!(fe_ty.unqualified(), fe::parse::Ty::Vector { .. }) {
            Some(self.vector_shape(fe_ty))
        } else {
            None
        };
        let emit = |func: &mut mir::Function, frame: &mut Frame, kind: mir::InstKind, ty: mir::Ty, s: &Self| s.emit(func, frame, kind, ty);
        let is_float_elem = matches!(shape.as_ref().map(|s| &s.elem_mir), Some(mir::Ty::Float(_)));
        match op {
            AltivecOp::Add => {
                if is_float_elem {
                    emit(func, frame, mir::InstKind::FAdd(vals[0], vals[1]), mir_ty.clone(), self)
                } else {
                    emit(func, frame, mir::InstKind::Add(vals[0], vals[1]), mir_ty.clone(), self)
                }
            }
            AltivecOp::Sub => {
                if is_float_elem {
                    emit(func, frame, mir::InstKind::FSub(vals[0], vals[1]), mir_ty.clone(), self)
                } else {
                    emit(func, frame, mir::InstKind::Sub(vals[0], vals[1]), mir_ty.clone(), self)
                }
            }
            AltivecOp::And => emit(func, frame, mir::InstKind::And(vals[0], vals[1]), mir_ty.clone(), self),
            AltivecOp::Or => emit(func, frame, mir::InstKind::Or(vals[0], vals[1]), mir_ty.clone(), self),
            AltivecOp::Xor => emit(func, frame, mir::InstKind::Xor(vals[0], vals[1]), mir_ty.clone(), self),
            AltivecOp::Andc => {
                let n = emit(func, frame, mir::InstKind::Not(vals[1]), mir_ty.clone(), self);
                emit(func, frame, mir::InstKind::And(vals[0], n), mir_ty.clone(), self)
            }
            AltivecOp::Nor => {
                let o = emit(func, frame, mir::InstKind::Or(vals[0], vals[1]), mir_ty.clone(), self);
                emit(func, frame, mir::InstKind::Not(o), mir_ty.clone(), self)
            }
            AltivecOp::Madd => {
                if is_float_elem {
                    let p = emit(func, frame, mir::InstKind::FMul(vals[0], vals[1]), mir_ty.clone(), self);
                    emit(func, frame, mir::InstKind::FAdd(p, vals[2]), mir_ty.clone(), self)
                } else {
                    let p = emit(func, frame, mir::InstKind::Mul(vals[0], vals[1]), mir_ty.clone(), self);
                    emit(func, frame, mir::InstKind::Add(p, vals[2]), mir_ty.clone(), self)
                }
            }
            AltivecOp::Nmsub => {
                if is_float_elem {
                    let p = emit(func, frame, mir::InstKind::FMul(vals[0], vals[1]), mir_ty.clone(), self);
                    emit(func, frame, mir::InstKind::FSub(vals[2], p), mir_ty.clone(), self)
                } else {
                    let p = emit(func, frame, mir::InstKind::Mul(vals[0], vals[1]), mir_ty.clone(), self);
                    emit(func, frame, mir::InstKind::Sub(vals[2], p), mir_ty.clone(), self)
                }
            }
            AltivecOp::Abs => {
                if matches!(shape.as_ref().expect("abs on vector").elem_mir, mir::Ty::Float(_)) {
                    // |x| = bitcast(bitcast(x) & 0x7fff...).
                    let int_ty = mir::Ty::Vector {
                        elem: Box::new(mir::Ty::int(32)),
                        lanes: shape.as_ref().expect("abs shape").lanes,
                    };
                    let bits = emit(func, frame, mir::InstKind::Bitcast(vals[0]), int_ty.clone(), self);
                    let mask_c = func.push_const(mir::Const::Int { bits: 32, value: 0x7fff_ffff });
                    let mask = emit(func, frame, mir::InstKind::Splat(mask_c), int_ty.clone(), self);
                    let cleared = emit(func, frame, mir::InstKind::And(bits, mask), int_ty, self);
                    emit(func, frame, mir::InstKind::Bitcast(cleared), mir_ty.clone(), self)
                } else {
                    self.altivec_lane_op(module, func, frame, AltivecOp::Abs, &vals, aux, mir_ty.clone(), mir_ty.clone(), true)
                }
            }
            AltivecOp::Min | AltivecOp::Max | AltivecOp::Sel | AltivecOp::Ceil | AltivecOp::Floor => self.altivec_lane_op(
                module,
                func,
                frame,
                op,
                &vals,
                aux,
                mir_ty.clone(),
                lower_ty(&args[0].ty, self.sema, self.interner),
                altivec_elem_signed(&args[0].ty),
            ),
            AltivecOp::Splat => emit(func, frame, mir::InstKind::Splat(vals[0]), mir_ty.clone(), self),
            AltivecOp::SplatI => {
                let imm = aux.expect("splat-immediate aux")[0] as i32 as i128;
                let bits = match &mir_ty {
                    mir::Ty::Vector { elem, .. } => elem.size_bytes() * 8,
                    _ => unreachable!(),
                } as u32;
                let c = self.iconst(func, bits, imm);
                emit(func, frame, mir::InstKind::Splat(c), mir_ty.clone(), self)
            }
            AltivecOp::SplatVec => {
                let lane = aux.expect("splat lane")[0] as u8;
                let lanes = shape.as_ref().expect("splat shape").lanes as usize;
                emit(
                    func,
                    frame,
                    mir::InstKind::ShuffleVector {
                        lhs: vals[0],
                        rhs: vals[0],
                        lanes: smallvec::SmallVec::from_elem(lane, lanes),
                    },
                    mir_ty.clone(),
                    self,
                )
            }
            AltivecOp::Promote => {
                let lane = aux.expect("promote lane")[0];
                let lanes = shape.as_ref().map(|s| s.lanes).unwrap_or_else(|| match &mir_ty {
                    mir::Ty::Vector { lanes, .. } => *lanes,
                    _ => unreachable!(),
                });
                let splat = emit(func, frame, mir::InstKind::Splat(vals[0]), mir_ty.clone(), self);
                let zero = self.altivec_zero_scalar(
                    func,
                    &match &mir_ty {
                        mir::Ty::Vector { elem, .. } => (**elem).clone(),
                        _ => unreachable!(),
                    },
                );
                let zeros = emit(func, frame, mir::InstKind::Splat(zero), mir_ty.clone(), self);
                let idx: smallvec::SmallVec<[u8; 8]> = (0..lanes).map(|i| if i == lane { 0 } else { (lanes + i) as u8 }).collect();
                emit(
                    func,
                    frame,
                    mir::InstKind::ShuffleVector {
                        lhs: splat,
                        rhs: zeros,
                        lanes: idx,
                    },
                    mir_ty.clone(),
                    self,
                )
            }
            AltivecOp::Extract => {
                let lane = aux.expect("extract lane")[0] as u8;
                emit(func, frame, mir::InstKind::ExtractLane { vec: vals[0], lane }, mir_ty.clone(), self)
            }
            AltivecOp::Insert => {
                let lane = aux.expect("insert lane")[0];
                let lanes = match args[1].ty.unqualified() {
                    fe::parse::Ty::Vector { len, .. } => *len,
                    _ => unreachable!(),
                };
                let splat = emit(func, frame, mir::InstKind::Splat(vals[0]), mir_ty.clone(), self);
                let idx: smallvec::SmallVec<[u8; 8]> = (0..lanes).map(|i| if i == lane { (lanes + i) as u8 } else { i as u8 }).collect();
                // lhs = existing vector, rhs = splat inserted at `lane`.
                emit(
                    func,
                    frame,
                    mir::InstKind::ShuffleVector {
                        lhs: vals[1],
                        rhs: splat,
                        lanes: idx,
                    },
                    mir_ty.clone(),
                    self,
                )
            }
            AltivecOp::Perm | AltivecOp::Sld => {
                let bytes = aux.expect("perm selector bytes");
                self.altivec_perm_bytes(module, func, frame, vals[0], vals[1], bytes, mir_ty)
            }
            AltivecOp::MergeH | AltivecOp::MergeL => {
                let lanes = shape.as_ref().expect("merge shape").lanes;
                let half = lanes / 2;
                let base = if matches!(op, AltivecOp::MergeH) { half } else { 0 };
                let mut idx = smallvec::SmallVec::new();
                for i in 0..half {
                    idx.push((base + i) as u8);
                    idx.push((lanes + base + i) as u8);
                }
                emit(
                    func,
                    frame,
                    mir::InstKind::ShuffleVector {
                        lhs: vals[0],
                        rhs: vals[1],
                        lanes: idx,
                    },
                    mir_ty.clone(),
                    self,
                )
            }
            AltivecOp::CmpGt | AltivecOp::CmpGe | AltivecOp::CmpEq => {
                let elem_fe = &shape.as_ref().expect("cmp shape").elem_fe;
                if matches!(elem_fe.unqualified(), fe::parse::Ty::Float | fe::parse::Ty::Double) {
                    let pred = match op {
                        AltivecOp::CmpGt => mir::FcmpPred::Gt,
                        AltivecOp::CmpGe => mir::FcmpPred::Ge,
                        _ => mir::FcmpPred::Eq,
                    };
                    emit(func, frame, mir::InstKind::Fcmp { pred, lhs: vals[0], rhs: vals[1] }, mir_ty.clone(), self)
                } else {
                    let signed = !matches!(
                        elem_fe.unqualified(),
                        fe::parse::Ty::UnsignedChar | fe::parse::Ty::UnsignedShort | fe::parse::Ty::UnsignedInt | fe::parse::Ty::UnsignedLong | fe::parse::Ty::UnsignedLongLong
                    );
                    let pred = match (op, signed) {
                        (AltivecOp::CmpGt, true) => mir::IcmpPred::Sgt,
                        (AltivecOp::CmpGt, false) => mir::IcmpPred::Ugt,
                        (AltivecOp::CmpGe, true) => mir::IcmpPred::Sge,
                        (AltivecOp::CmpGe, false) => mir::IcmpPred::Uge,
                        _ => mir::IcmpPred::Eq,
                    };
                    emit(func, frame, mir::InstKind::Icmp { pred, lhs: vals[0], rhs: vals[1] }, mir_ty.clone(), self)
                }
            }
            AltivecOp::CtF => {
                let signed = !matches!(
                    shape.as_ref().expect("ctf shape").elem_fe.unqualified(),
                    fe::parse::Ty::UnsignedChar | fe::parse::Ty::UnsignedShort | fe::parse::Ty::UnsignedInt | fe::parse::Ty::UnsignedLong | fe::parse::Ty::UnsignedLongLong
                );
                if signed {
                    emit(func, frame, mir::InstKind::SItoF(vals[0]), mir_ty.clone(), self)
                } else {
                    emit(func, frame, mir::InstKind::UItoF(vals[0]), mir_ty.clone(), self)
                }
            }
            AltivecOp::CtS | AltivecOp::CtU => self.altivec_lane_op(
                module,
                func,
                frame,
                op,
                &vals,
                aux,
                mir_ty.clone(),
                lower_ty(&args[0].ty, self.sema, self.interner),
                matches!(op, AltivecOp::CtS),
            ),
            AltivecOp::Round => self.altivec_lane_op(module, func, frame, op, &vals, aux, mir_ty.clone(), mir_ty.clone(), true),
            AltivecOp::Trunc => {
                let int_ty = mir::Ty::Vector {
                    elem: Box::new(mir::Ty::int(32)),
                    lanes: shape.as_ref().expect("trunc shape").lanes,
                };
                let i = emit(func, frame, mir::InstKind::SFtoI(vals[0]), int_ty.clone(), self);
                emit(func, frame, mir::InstKind::SItoF(i), mir_ty.clone(), self)
            }
            AltivecOp::Sl | AltivecOp::Sll => {
                let b = if matches!(op, AltivecOp::Sl) {
                    emit(func, frame, mir::InstKind::Splat(vals[1]), mir_ty.clone(), self)
                } else {
                    vals[1]
                };
                emit(func, frame, mir::InstKind::Shl(vals[0], b), mir_ty.clone(), self)
            }
            AltivecOp::Sr | AltivecOp::Srl => {
                let b = if matches!(op, AltivecOp::Sr) {
                    emit(func, frame, mir::InstKind::Splat(vals[1]), mir_ty.clone(), self)
                } else {
                    vals[1]
                };
                emit(func, frame, mir::InstKind::LShr(vals[0], b), mir_ty.clone(), self)
            }
            AltivecOp::Sra => emit(func, frame, mir::InstKind::AShr(vals[0], vals[1]), mir_ty.clone(), self),
            AltivecOp::Lvsl | AltivecOp::Lvsr => self.altivec_lvceil(module, func, frame, vals[0], op, mir_ty),
            AltivecOp::Ld => self.altivec_ld(module, func, frame, &vals, mir_ty),
            AltivecOp::St => {
                self.altivec_st(module, func, frame, &vals);
                self.undef_value(func, mir_ty)
            }
        }
    }

    fn altivec_zero_scalar(&self, func: &mut mir::Function, elem: &mir::Ty) -> mir::Value {
        match elem {
            mir::Ty::Float(kind) => func.push_const(mir::Const::Float { kind: *kind, bits: 0 }),
            _ => self.iconst(func, (elem.size_bytes() * 8) as u32, 0),
        }
    }

    /// Byte-wise permute through slots (also `vec_sld`, whose
    /// selector the checker folded into the same byte form).
    fn altivec_perm_bytes(
        &self,
        _module: &mut mir::ModuleBuilder,
        func: &mut mir::Function,
        frame: &mut Frame,
        a: mir::Value,
        b: mir::Value,
        bytes: &[u32],
        mir_ty: mir::Ty,
    ) -> mir::Value {
        let byte_ty = mir::Ty::int(8);
        let (sa, sb, sd) = (
            self.alloca(func, frame, mir_ty.clone()),
            self.alloca(func, frame, mir_ty.clone()),
            self.alloca(func, frame, mir_ty.clone()),
        );
        self.store(func, frame, sa, a, false);
        self.store(func, frame, sb, b, false);
        for (i, &sel) in bytes.iter().enumerate() {
            let (slot, off) = if sel < 16 { (sa, sel as u64) } else { (sb, (sel - 16) as u64) };
            let idx = self.iconst(func, 64, off as i128);
            let src = self.scaled_index_addr(func, frame, slot, idx, &fe::parse::Ty::LongLong, 1, byte_ty.clone()).0;
            let v = self.load(func, frame, src, byte_ty.clone(), false);
            let didx = self.iconst(func, 64, i as i128);
            let dst = self.scaled_index_addr(func, frame, sd, didx, &fe::parse::Ty::LongLong, 1, byte_ty.clone()).0;
            self.store(func, frame, dst, v, false);
        }
        self.load(func, frame, sd, mir_ty, false)
    }

    /// `vec_lvsl`/`vec_lvsr`: fill a slot with the shuffle-control
    /// bytes for the address's low nibble and load it back.
    fn altivec_lvceil(&self, _module: &mut mir::ModuleBuilder, func: &mut mir::Function, frame: &mut Frame, addr: mir::Value, op: AltivecOp, mir_ty: mir::Ty) -> mir::Value {
        let bits = (self.sema.target.pointer_size * 8) as u32;
        let int_ty = mir::Ty::int(bits);
        let a = self.emit(func, frame, mir::InstKind::PtrToInt(addr), int_ty.clone());
        let fifteen = self.iconst(func, bits, 15);
        let low = self.emit(func, frame, mir::InstKind::And(a, fifteen), int_ty);
        let byte_ty = mir::Ty::int(8);
        let slot = self.alloca(
            func,
            frame,
            mir::Ty::Array {
                elem: Box::new(byte_ty.clone()),
                len: 16,
            },
        );
        for i in 0..16i128 {
            let c = self.iconst(func, bits, i);
            let v = match op {
                AltivecOp::Lvsl => self.emit(func, frame, mir::InstKind::Add(low, c), mir::Ty::int(bits)),
                _ => {
                    let sixteen = self.iconst(func, bits, 16);
                    let t = self.emit(func, frame, mir::InstKind::Add(c, sixteen), mir::Ty::int(bits));
                    self.emit(func, frame, mir::InstKind::Sub(t, low), mir::Ty::int(bits))
                }
            };
            let truncated = self.emit(func, frame, mir::InstKind::Trunc(v), byte_ty.clone());
            let idx = self.iconst(func, 64, i);
            let dst = self.scaled_index_addr(func, frame, slot, idx, &fe::parse::Ty::LongLong, 1, byte_ty.clone()).0;
            self.store(func, frame, dst, truncated, false);
        }
        self.load(func, frame, slot, mir_ty, false)
    }

    fn altivec_ld(&self, _module: &mut mir::ModuleBuilder, func: &mut mir::Function, frame: &mut Frame, vals: &[mir::Value], mir_ty: mir::Ty) -> mir::Value {
        let byte_ty = mir::Ty::int(8);
        let base = self.scaled_index_addr(func, frame, vals[1], vals[0], &fe::parse::Ty::LongLong, 1, byte_ty.clone()).0;
        let slot = self.alloca(func, frame, mir_ty.clone());
        for i in 0..16i128 {
            let idx = self.iconst(func, 64, i);
            let src = self.scaled_index_addr(func, frame, base, idx, &fe::parse::Ty::LongLong, 1, byte_ty.clone()).0;
            let v = self.load(func, frame, src, byte_ty.clone(), false);
            let dst = self.scaled_index_addr(func, frame, slot, idx, &fe::parse::Ty::LongLong, 1, byte_ty.clone()).0;
            self.store(func, frame, dst, v, false);
        }
        self.load(func, frame, slot, mir_ty, false)
    }

    fn altivec_st(&self, _module: &mut mir::ModuleBuilder, func: &mut mir::Function, frame: &mut Frame, vals: &[mir::Value]) {
        let byte_ty = mir::Ty::int(8);
        let slot = self.alloca(
            func,
            frame,
            mir::Ty::Array {
                elem: Box::new(byte_ty.clone()),
                len: 16,
            },
        );
        self.store(func, frame, slot, vals[0], false);
        let base = self.scaled_index_addr(func, frame, vals[2], vals[1], &fe::parse::Ty::LongLong, 1, byte_ty.clone()).0;
        for i in 0..16i128 {
            let idx = self.iconst(func, 64, i);
            let src = self.scaled_index_addr(func, frame, slot, idx, &fe::parse::Ty::LongLong, 1, byte_ty.clone()).0;
            let v = self.load(func, frame, src, byte_ty.clone(), false);
            let dst = self.scaled_index_addr(func, frame, base, idx, &fe::parse::Ty::LongLong, 1, byte_ty.clone()).0;
            self.store(func, frame, dst, v, false);
        }
    }

    /// Round-to-nearest-even adjustment for one lane: `av` is the
    /// float lane, `t` its truncation back in float, `i` the
    /// truncated integer. Returns the rounded integer (`float` =
    /// false) or float (`float` = true) lane value.
    fn altivec_round_lane(
        &self,
        func: &mut mir::Function,
        frame: &mut Frame,
        av: mir::Value,
        t: mir::Value,
        i: mir::Value,
        elem: &mir::Ty,
        int_ty: &mir::Ty,
        float_result: bool,
    ) -> mir::Value {
        let frac = self.emit(func, frame, mir::InstKind::FSub(av, t), elem.clone());
        let zero_f = func.push_const(mir::Const::Float {
            kind: match elem {
                mir::Ty::Float(k) => *k,
                _ => unreachable!(),
            },
            bits: 0,
        });
        let neg_frac = self.emit(func, frame, mir::InstKind::FNeg(frac), elem.clone());
        let is_neg = self.emit(
            func,
            frame,
            mir::InstKind::Fcmp {
                pred: mir::FcmpPred::Lt,
                lhs: frac,
                rhs: zero_f,
            },
            mir::Ty::Bool,
        );
        let afrac = self.emit(
            func,
            frame,
            mir::InstKind::Select {
                cond: is_neg,
                then_val: neg_frac,
                else_val: frac,
            },
            elem.clone(),
        );
        let half = func.push_const(mir::Const::Float {
            kind: match elem {
                mir::Ty::Float(k) => *k,
                _ => unreachable!(),
            },
            bits: if matches!(elem, mir::Ty::Float(glcc_mir::FloatKind::F64)) {
                0.5f64.to_bits() as u128
            } else {
                (0.5f32).to_bits() as u128
            },
        });
        let gt = self.emit(
            func,
            frame,
            mir::InstKind::Fcmp {
                pred: mir::FcmpPred::Gt,
                lhs: afrac,
                rhs: half,
            },
            mir::Ty::Bool,
        );
        let eq = self.emit(
            func,
            frame,
            mir::InstKind::Fcmp {
                pred: mir::FcmpPred::Eq,
                lhs: afrac,
                rhs: half,
            },
            mir::Ty::Bool,
        );
        let one_i = self.iconst(func, 32, 1);
        let odd = self.emit(func, frame, mir::InstKind::And(i, one_i), int_ty.clone());
        let zero_i = self.iconst(func, 32, 0);
        let is_odd = self.emit(
            func,
            frame,
            mir::InstKind::Icmp {
                pred: mir::IcmpPred::Ne,
                lhs: odd,
                rhs: zero_i,
            },
            mir::Ty::Bool,
        );
        let tie_up = self.emit(func, frame, mir::InstKind::And(eq, is_odd), mir::Ty::Bool);
        let up = self.emit(func, frame, mir::InstKind::Or(gt, tie_up), mir::Ty::Bool);
        if float_result {
            let one = func.push_const(mir::Const::Float {
                kind: match elem {
                    mir::Ty::Float(k) => *k,
                    _ => unreachable!(),
                },
                bits: if matches!(elem, mir::Ty::Float(glcc_mir::FloatKind::F64)) {
                    1.0f64.to_bits() as u128
                } else {
                    (1.0f32).to_bits() as u128
                },
            });
            let neg_one = func.push_const(mir::Const::Float {
                kind: match elem {
                    mir::Ty::Float(k) => *k,
                    _ => unreachable!(),
                },
                bits: if matches!(elem, mir::Ty::Float(glcc_mir::FloatKind::F64)) {
                    (-1.0f64).to_bits() as u128
                } else {
                    (-1.0f32).to_bits() as u128
                },
            });
            let up_v = self.emit(func, frame, mir::InstKind::FAdd(t, one), elem.clone());
            let down_v = self.emit(func, frame, mir::InstKind::FAdd(t, neg_one), elem.clone());
            let bumped = self.emit(
                func,
                frame,
                mir::InstKind::Select {
                    cond: is_neg,
                    then_val: down_v,
                    else_val: up_v,
                },
                elem.clone(),
            );
            self.emit(
                func,
                frame,
                mir::InstKind::Select {
                    cond: up,
                    then_val: bumped,
                    else_val: t,
                },
                elem.clone(),
            )
        } else {
            let neg_one_i = self.iconst(func, 32, -1);
            let up_v = self.emit(func, frame, mir::InstKind::Add(i, one_i), int_ty.clone());
            let down_v = self.emit(func, frame, mir::InstKind::Add(i, neg_one_i), int_ty.clone());
            let bumped = self.emit(
                func,
                frame,
                mir::InstKind::Select {
                    cond: is_neg,
                    then_val: down_v,
                    else_val: up_v,
                },
                int_ty.clone(),
            );
            self.emit(
                func,
                frame,
                mir::InstKind::Select {
                    cond: up,
                    then_val: bumped,
                    else_val: i,
                },
                int_ty.clone(),
            )
        }
    }

    /// Lane-wise slot scalarization for Min/Max/Sel/Abs(int)/
    /// Ceil/Floor: load each lane, run the scalar op, store back.
    fn altivec_lane_op(
        &self,
        _module: &mut mir::ModuleBuilder,
        func: &mut mir::Function,
        frame: &mut Frame,
        op: AltivecOp,
        vals: &[mir::Value],
        _aux: Option<&[u32]>,
        mir_ty: mir::Ty,
        src_ty: mir::Ty,
        signed: bool,
    ) -> mir::Value {
        let (src_elem, _) = match &src_ty {
            mir::Ty::Vector { elem, .. } => ((**elem).clone(), 0),
            _ => unreachable!(),
        };
        let (elem_mir, lanes) = match &mir_ty {
            mir::Ty::Vector { elem, lanes } => ((**elem).clone(), *lanes),
            _ => unreachable!(),
        };
        let elem_size = elem_mir.size_bytes();
        let slots: Vec<mir::Value> = vals
            .iter()
            .map(|&v| {
                let s = self.alloca(func, frame, src_ty.clone());
                self.store(func, frame, s, v, false);
                s
            })
            .collect();
        let sd = self.alloca(func, frame, mir_ty.clone());
        let is_float = matches!(elem_mir, mir::Ty::Float(_));
        for lane in 0..lanes {
            let idx = self.iconst(func, 64, lane as i128);
            let load_lane = |s: &Self, func: &mut mir::Function, frame: &mut Frame, slot: mir::Value| {
                let a = s
                    .scaled_index_addr(func, frame, slot, idx, &fe::parse::Ty::LongLong, src_elem.size_bytes(), src_elem.clone())
                    .0;
                s.load(func, frame, a, src_elem.clone(), false)
            };
            let result = match op {
                AltivecOp::Sel => {
                    let m = load_lane(self, func, frame, slots[2]);
                    let av = load_lane(self, func, frame, slots[0]);
                    let bv = load_lane(self, func, frame, slots[1]);
                    let zero = self.altivec_zero_scalar(func, &elem_mir);
                    let cond = if is_float {
                        self.emit(
                            func,
                            frame,
                            mir::InstKind::Fcmp {
                                pred: mir::FcmpPred::Ne,
                                lhs: m,
                                rhs: zero,
                            },
                            mir::Ty::Bool,
                        )
                    } else {
                        self.emit(
                            func,
                            frame,
                            mir::InstKind::Icmp {
                                pred: mir::IcmpPred::Ne,
                                lhs: m,
                                rhs: zero,
                            },
                            mir::Ty::Bool,
                        )
                    };
                    self.emit(func, frame, mir::InstKind::Select { cond, then_val: av, else_val: bv }, elem_mir.clone())
                }
                AltivecOp::Min | AltivecOp::Max => {
                    let av = load_lane(self, func, frame, slots[0]);
                    let bv = load_lane(self, func, frame, slots[1]);
                    let cond = if is_float {
                        let pred = if matches!(op, AltivecOp::Min) { mir::FcmpPred::Lt } else { mir::FcmpPred::Gt };
                        self.emit(func, frame, mir::InstKind::Fcmp { pred, lhs: av, rhs: bv }, mir::Ty::Bool)
                    } else {
                        let pred = match (op, signed) {
                            (AltivecOp::Min, true) => mir::IcmpPred::Slt,
                            (AltivecOp::Min, false) => mir::IcmpPred::Ult,
                            (_, true) => mir::IcmpPred::Sgt,
                            _ => mir::IcmpPred::Ugt,
                        };
                        self.emit(func, frame, mir::InstKind::Icmp { pred, lhs: av, rhs: bv }, mir::Ty::Bool)
                    };
                    self.emit(func, frame, mir::InstKind::Select { cond, then_val: av, else_val: bv }, elem_mir.clone())
                }
                AltivecOp::Abs => {
                    let av = load_lane(self, func, frame, slots[0]);
                    let neg = self.emit(func, frame, mir::InstKind::Neg(av), elem_mir.clone());
                    let zero = self.altivec_zero_scalar(func, &elem_mir);
                    let cond = self.emit(
                        func,
                        frame,
                        mir::InstKind::Icmp {
                            pred: mir::IcmpPred::Slt,
                            lhs: av,
                            rhs: zero,
                        },
                        mir::Ty::Bool,
                    );
                    self.emit(
                        func,
                        frame,
                        mir::InstKind::Select {
                            cond,
                            then_val: neg,
                            else_val: av,
                        },
                        elem_mir.clone(),
                    )
                }
                AltivecOp::Ceil | AltivecOp::Floor => {
                    let av = load_lane(self, func, frame, slots[0]);
                    let int_ty = mir::Ty::int(32);
                    let i = self.emit(func, frame, mir::InstKind::SFtoI(av), int_ty.clone());
                    let t = self.emit(func, frame, mir::InstKind::SItoF(i), elem_mir.clone());
                    let pred = if matches!(op, AltivecOp::Ceil) { mir::FcmpPred::Gt } else { mir::FcmpPred::Lt };
                    let cond = self.emit(func, frame, mir::InstKind::Fcmp { pred, lhs: av, rhs: t }, mir::Ty::Bool);
                    let one_bits = match &elem_mir {
                        mir::Ty::Float(mir::FloatKind::F64) => 1.0f64.to_bits(),
                        _ => (1.0f32).to_bits() as u64,
                    };
                    let one = func.push_const(mir::Const::Float {
                        kind: match &elem_mir {
                            mir::Ty::Float(k) => *k,
                            _ => unreachable!(),
                        },
                        bits: one_bits as u128,
                    });
                    let adj = if matches!(op, AltivecOp::Ceil) {
                        self.emit(func, frame, mir::InstKind::FAdd(t, one), elem_mir.clone())
                    } else {
                        self.emit(func, frame, mir::InstKind::FSub(t, one), elem_mir.clone())
                    };
                    self.emit(func, frame, mir::InstKind::Select { cond, then_val: adj, else_val: t }, elem_mir.clone())
                }
                AltivecOp::CtS | AltivecOp::CtU => {
                    let av = load_lane(self, func, frame, slots[0]);
                    let int_ty = mir::Ty::int(32);
                    let i = if matches!(op, AltivecOp::CtS) {
                        self.emit(func, frame, mir::InstKind::SFtoI(av), int_ty.clone())
                    } else {
                        self.emit(func, frame, mir::InstKind::UFtoI(av), int_ty.clone())
                    };
                    let t = if matches!(op, AltivecOp::CtS) {
                        self.emit(func, frame, mir::InstKind::SItoF(i), elem_mir.clone())
                    } else {
                        self.emit(func, frame, mir::InstKind::UItoF(i), elem_mir.clone())
                    };
                    self.altivec_round_lane(func, frame, av, t, i, &src_elem, &int_ty, false)
                }
                AltivecOp::Round => {
                    let av = load_lane(self, func, frame, slots[0]);
                    let int_ty = mir::Ty::int(32);
                    let i = self.emit(func, frame, mir::InstKind::SFtoI(av), int_ty.clone());
                    let t = self.emit(func, frame, mir::InstKind::SItoF(i), elem_mir.clone());
                    self.altivec_round_lane(func, frame, av, t, i, &src_elem, &int_ty, true)
                }
                _ => unreachable!(),
            };
            let dst = self.scaled_index_addr(func, frame, sd, idx, &fe::parse::Ty::LongLong, elem_size, elem_mir.clone()).0;
            self.store(func, frame, dst, result, false);
        }
        self.load(func, frame, sd, mir_ty, false)
    }
}

fn altivec_elem_signed(fe_ty: &fe::parse::Ty) -> bool {
    match fe_ty.unqualified() {
        fe::parse::Ty::Vector { elem, .. } => !matches!(
            elem.unqualified(),
            fe::parse::Ty::UnsignedChar | fe::parse::Ty::UnsignedShort | fe::parse::Ty::UnsignedInt | fe::parse::Ty::UnsignedLong | fe::parse::Ty::UnsignedLongLong
        ),
        _ => true,
    }
}
