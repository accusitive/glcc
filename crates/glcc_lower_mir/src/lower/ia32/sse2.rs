//! SSE2 double-precision arithmetic, conversions, and half-vector moves.

use super::super::*;
use super::helpers::asm_operand;

impl<'s, 'i> Lowerer<'s, 'i> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_ia32_sse2(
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
            // ---- SSE2: the double-precision mirror of the SSE1 set ----
            // `*sd`: lane 0 of `__v2df` computes; `*pd`: both lanes.
            fe::check::Ia32Op::SdBin { op } => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let b = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let f64 = mir::Ty::Float(mir::FloatKind::F64);
                let a0 = self.emit(func, frame, mir::InstKind::ExtractLane { vec: a, lane: 0 }, f64.clone());
                let b0 = self.emit(func, frame, mir::InstKind::ExtractLane { vec: b, lane: 0 }, f64.clone());
                let r0 = self.float_lane_bin(func, frame, *op, a0, b0, &f64);
                let r = self.vec_replace_lane_gen(func, frame, a, 0, r0, fe_ty);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            fe::check::Ia32Op::PdBin { op } => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let b = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let f64 = mir::Ty::Float(mir::FloatKind::F64);
                let v2f = mir::Ty::Vector {
                    elem: Box::new(f64.clone()),
                    lanes: 2,
                };
                if matches!(op, fe::check::SsOp::Min | fe::check::SsOp::Max) {
                    let pred = if matches!(op, fe::check::SsOp::Min) { mir::FcmpPred::Lt } else { mir::FcmpPred::Gt };
                    let i64x2 = mir::Ty::Vector {
                        elem: Box::new(mir::Ty::int(64)),
                        lanes: 2,
                    };
                    let test = self.emit(func, frame, mir::InstKind::Fcmp { pred, lhs: a, rhs: b }, i64x2);
                    return self.emit(
                        func,
                        frame,
                        mir::InstKind::Select {
                            cond: test,
                            then_val: a,
                            else_val: b,
                        },
                        v2f,
                    );
                }
                let kind = match op {
                    fe::check::SsOp::Add => mir::InstKind::FAdd(a, b),
                    fe::check::SsOp::Sub => mir::InstKind::FSub(a, b),
                    fe::check::SsOp::Mul => mir::InstKind::FMul(a, b),
                    fe::check::SsOp::Div => mir::InstKind::FDiv(a, b),
                    _ => unreachable!("min/max handled above"),
                };
                self.emit(func, frame, kind, v2f)
            }
            fe::check::Ia32Op::CmpPd { ps, pred } => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let b = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let i64x2 = mir::Ty::Vector {
                    elem: Box::new(mir::Ty::int(64)),
                    lanes: 2,
                };
                let mask = self.float_mask(func, frame, *pred, a, b, &i64x2);
                if *ps {
                    let v2si_mask = fe::parse::Ty::Vector {
                        elem: Box::new(fe::parse::Ty::LongLong),
                        len: 2,
                    };
                    return self.convert(func, frame, mask, &v2si_mask, fe_ty);
                }
                let m0 = self.emit(func, frame, mir::InstKind::ExtractLane { vec: mask, lane: 0 }, mir::Ty::int(64));
                let r0 = self.emit(func, frame, mir::InstKind::Bitcast(m0), mir::Ty::Float(mir::FloatKind::F64));
                let r = self.vec_replace_lane_gen(func, frame, a, 0, r0, fe_ty);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            fe::check::Ia32Op::SqrtPd => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let f64 = mir::Ty::Float(mir::FloatKind::F64);
                let vec_ty = lower_ty(fe_ty, self.sema, self.interner);
                let slot = self.alloca(func, frame, vec_ty.clone());
                for lane in 0..2u8 {
                    let x = self.emit(func, frame, mir::InstKind::ExtractLane { vec: a, lane }, f64.clone());
                    let sq = self.emit(func, frame, mir::InstKind::Sqrt(x), f64.clone());
                    let idx = self.iconst(func, 64, i128::from(lane));
                    let addr = self.scaled_index_addr(func, frame, slot, idx, &fe::parse::Ty::LongLong, 8, f64.clone()).0;
                    self.store(func, frame, addr, sq, false);
                }
                let r = self.load(func, frame, slot, vec_ty, false);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            fe::check::Ia32Op::SqrtSd => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let f64 = mir::Ty::Float(mir::FloatKind::F64);
                let a0 = self.emit(func, frame, mir::InstKind::ExtractLane { vec: a, lane: 0 }, f64.clone());
                let r0 = self.emit(func, frame, mir::InstKind::Sqrt(a0), f64);
                let r = self.vec_replace_lane_gen(func, frame, a, 0, r0, fe_ty);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            // `shufpd`: one bit per half lane; result lane 0 from `a`,
            // lane 1 from `a` or `b` by the low bit, lane 2 from `b`,
            // lane 3 by the second bit.
            fe::check::Ia32Op::ShufPd => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let b = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let imm = match fe::eval::eval_const(&args[2], self.sema, self.interner) {
                    Some(fe::eval::Value::Int(n)) => n as u64,
                    _ => panic!("shufpd selector must be a constant"),
                };
                let f64 = mir::Ty::Float(mir::FloatKind::F64);
                let vec_ty = lower_ty(fe_ty, self.sema, self.interner);
                let slot = self.alloca(func, frame, vec_ty.clone());
                let picks = [(a, (imm & 1) as u8), (a, ((imm >> 1) & 1) as u8), (b, (imm & 1) as u8), (b, ((imm >> 1) & 1) as u8)];
                for (lane, (src, src_lane)) in picks.iter().enumerate() {
                    let x = self.emit(func, frame, mir::InstKind::ExtractLane { vec: *src, lane: *src_lane }, f64.clone());
                    let idx = self.iconst(func, 64, lane as i128);
                    let addr = self.scaled_index_addr(func, frame, slot, idx, &fe::parse::Ty::LongLong, 8, f64.clone()).0;
                    self.store(func, frame, addr, x, false);
                }
                let r = self.load(func, frame, slot, vec_ty, false);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            fe::check::Ia32Op::UnpckPd { high } => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let b = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let f64 = mir::Ty::Float(mir::FloatKind::F64);
                let vec_ty = lower_ty(fe_ty, self.sema, self.interner);
                let slot = self.alloca(func, frame, vec_ty.clone());
                // {a0 b0 a0 b0} low, {a1 b1 a1 b1} high.
                let base = if *high { 1 } else { 0 };
                let picks = [(a, base), (b, base), (a, base), (b, base)];
                for (lane, (src, src_lane)) in picks.iter().enumerate() {
                    let x = self.emit(func, frame, mir::InstKind::ExtractLane { vec: *src, lane: *src_lane }, f64.clone());
                    let idx = self.iconst(func, 64, lane as i128);
                    let addr = self.scaled_index_addr(func, frame, slot, idx, &fe::parse::Ty::LongLong, 8, f64.clone()).0;
                    self.store(func, frame, addr, x, false);
                }
                let r = self.load(func, frame, slot, vec_ty, false);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            fe::check::Ia32Op::LoadHalfPd { high } => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let p = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let f64 = mir::Ty::Float(mir::FloatKind::F64);
                let vec_ty = lower_ty(fe_ty, self.sema, self.interner);
                let slot = self.alloca(func, frame, vec_ty.clone());
                self.store(func, frame, slot, a, false);
                let val = self.load(func, frame, p, f64.clone(), false);
                let lane = if *high { 1 } else { 0 };
                let dst = self.iconst(func, 64, i128::from(lane));
                let addr = self.scaled_index_addr(func, frame, slot, dst, &fe::parse::Ty::LongLong, 8, f64.clone()).0;
                self.store(func, frame, addr, val, false);
                let r = self.load(func, frame, slot, vec_ty, false);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            fe::check::Ia32Op::StoreHalfPd { high } => {
                let p = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let f64 = mir::Ty::Float(mir::FloatKind::F64);
                let lane = if *high { 1 } else { 0 };
                let x = self.emit(func, frame, mir::InstKind::ExtractLane { vec: a, lane }, f64);
                self.store(func, frame, p, x, false);

                self.undef_value(func, mir::Ty::Void)
            }
            fe::check::Ia32Op::MovSd => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let b = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let f64 = mir::Ty::Float(mir::FloatKind::F64);
                let b0 = self.emit(func, frame, mir::InstKind::ExtractLane { vec: b, lane: 0 }, f64);
                let r = self.vec_replace_lane_gen(func, frame, a, 0, b0, fe_ty);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            // `cvtsd2ss`: lane 0 double to float over `__v4sf`.
            fe::check::Ia32Op::CvtSd2Ss => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let b = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let f64 = mir::Ty::Float(mir::FloatKind::F64);
                let b0 = self.emit(func, frame, mir::InstKind::ExtractLane { vec: b, lane: 0 }, f64);
                let narrow = self.emit(func, frame, mir::InstKind::Fptrunc(b0), mir::Ty::Float(mir::FloatKind::F32));
                let r = self.vec_replace_lane0(func, frame, a, narrow, fe_ty);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            // `cvtss2sd`: lanes 0-1 widened from `__v4sf` lanes 0-1.
            fe::check::Ia32Op::CvtSs2Sd => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let b = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let f32 = mir::Ty::Float(mir::FloatKind::F32);
                let f64 = mir::Ty::Float(mir::FloatKind::F64);
                let vec_ty = lower_ty(fe_ty, self.sema, self.interner);
                let slot = self.alloca(func, frame, vec_ty.clone());
                self.store(func, frame, slot, a, false);
                for k in 0..2u8 {
                    let x = self.emit(func, frame, mir::InstKind::ExtractLane { vec: b, lane: k }, f32.clone());
                    let wide = self.emit(func, frame, mir::InstKind::Fpext(x), f64.clone());
                    let idx = self.iconst(func, 64, i128::from(k));
                    let addr = self.scaled_index_addr(func, frame, slot, idx, &fe::parse::Ty::LongLong, 8, f64.clone()).0;
                    self.store(func, frame, addr, wide, false);
                }
                let r = self.load(func, frame, slot, vec_ty, false);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            fe::check::Ia32Op::CvtSi2Sd { .. } => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let v = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let f64 = mir::Ty::Float(mir::FloatKind::F64);
                let wide = self.emit(func, frame, mir::InstKind::Sext(v), mir::Ty::int(64));
                let r0 = self.emit(func, frame, mir::InstKind::SItoF(wide), f64);
                let r = self.vec_replace_lane_gen(func, frame, a, 0, r0, fe_ty);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            fe::check::Ia32Op::CvtSd2Si { width, truncate } => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let f64 = mir::Ty::Float(mir::FloatKind::F64);
                let bits = (*width * 8) as u32;
                let a0 = self.emit(func, frame, mir::InstKind::ExtractLane { vec: a, lane: 0 }, f64);
                if *truncate {
                    let r = self.emit(func, frame, mir::InstKind::SFtoI(a0), mir::Ty::int(bits));
                    return self.convert(func, frame, r, &fe::parse::Ty::LongLong, fe_ty);
                }
                let reg = if *width == 4 { "eax" } else { "rax" };
                let a_slot = self.alloca(func, frame, lower_ty(&args[0].ty, self.sema, self.interner));
                self.store(func, frame, a_slot, a, false);
                let out = self.asm_result_in_rax(func, frame, &format!("cvtsd2si %1, %%{reg}"), vec![], vec![asm_operand(a_slot, "m", mir::Ty::int(128))]);
                self.convert(func, frame, out, &fe::parse::Ty::LongLong, fe_ty)
            }
            fe::check::Ia32Op::CvtPd2Ps => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let f32 = mir::Ty::Float(mir::FloatKind::F32);
                let f64 = mir::Ty::Float(mir::FloatKind::F64);
                let vec_ty = lower_ty(fe_ty, self.sema, self.interner);
                let slot = self.alloca(func, frame, vec_ty.clone());
                let zero = self.expr_zero(func, frame, &vec_ty);
                self.store(func, frame, slot, zero, false);
                for k in 0..2u8 {
                    let x = self.emit(func, frame, mir::InstKind::ExtractLane { vec: a, lane: k }, f64.clone());
                    let narrow = self.emit(func, frame, mir::InstKind::Fptrunc(x), f32.clone());
                    let idx = self.iconst(func, 64, i128::from(k));
                    let addr = self.scaled_index_addr(func, frame, slot, idx, &fe::parse::Ty::LongLong, 4, f32.clone()).0;
                    self.store(func, frame, addr, narrow, false);
                }
                let r = self.load(func, frame, slot, vec_ty, false);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            fe::check::Ia32Op::CvtPs2Pd => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let f32 = mir::Ty::Float(mir::FloatKind::F32);
                let f64 = mir::Ty::Float(mir::FloatKind::F64);
                let vec_ty = lower_ty(fe_ty, self.sema, self.interner);
                let slot = self.alloca(func, frame, vec_ty.clone());
                for k in 0..2u8 {
                    let x = self.emit(func, frame, mir::InstKind::ExtractLane { vec: a, lane: k }, f32.clone());
                    let wide = self.emit(func, frame, mir::InstKind::Fpext(x), f64.clone());
                    let idx = self.iconst(func, 64, i128::from(k));
                    let addr = self.scaled_index_addr(func, frame, slot, idx, &fe::parse::Ty::LongLong, 8, f64.clone()).0;
                    self.store(func, frame, addr, wide, false);
                }
                let r = self.load(func, frame, slot, vec_ty, false);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            // `cvtpd2dq`: the two doubles to the LOW half (truncate
            // form zeroes the rest; the rounding form leaves lanes
            // 2-3 zero per the intrinsic spec too).
            fe::check::Ia32Op::CvtPd2Dq { truncate } => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let f64 = mir::Ty::Float(mir::FloatKind::F64);
                let vec_ty = lower_ty(fe_ty, self.sema, self.interner);
                let slot = self.alloca(func, frame, vec_ty.clone());
                let zero = self.expr_zero(func, frame, &vec_ty);
                self.store(func, frame, slot, zero, false);
                for k in 0..2u8 {
                    let x = self.emit(func, frame, mir::InstKind::ExtractLane { vec: a, lane: k }, f64.clone());
                    let i = if *truncate {
                        self.emit(func, frame, mir::InstKind::SFtoI(x), mir::Ty::int(32))
                    } else {
                        return self.round_cvt_packed(func, frame, "cvtpd2dq", &args[0].ty, a, fe_ty);
                    };
                    let idx = self.iconst(func, 64, i128::from(k));
                    let addr = self.scaled_index_addr(func, frame, slot, idx, &fe::parse::Ty::LongLong, 4, mir::Ty::int(32)).0;
                    self.store(func, frame, addr, i, false);
                }
                let r = self.load(func, frame, slot, vec_ty, false);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            fe::check::Ia32Op::CvtPd2Pi { truncate } => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let f64 = mir::Ty::Float(mir::FloatKind::F64);
                let mmx_vec = fe::parse::Ty::Vector {
                    elem: Box::new(fe::parse::Ty::Int),
                    len: 2,
                };
                let image_ty = mir::Ty::int(64);
                if *truncate {
                    let x0 = self.emit(func, frame, mir::InstKind::ExtractLane { vec: a, lane: 0 }, f64.clone());
                    let x1 = self.emit(func, frame, mir::InstKind::ExtractLane { vec: a, lane: 1 }, f64);
                    let i0 = self.emit(func, frame, mir::InstKind::SFtoI(x0), mir::Ty::int(32));
                    let i1 = self.emit(func, frame, mir::InstKind::SFtoI(x1), mir::Ty::int(32));
                    let wide0 = self.emit(func, frame, mir::InstKind::Zext(i0), image_ty.clone());
                    let shift = self.iconst(func, 64, 32);
                    let wide1 = self.emit(func, frame, mir::InstKind::Zext(i1), image_ty.clone());
                    let hi = self.emit(func, frame, mir::InstKind::Shl(wide1, shift), image_ty.clone());
                    let r = self.emit(func, frame, mir::InstKind::Or(wide0, hi), image_ty);
                    return self.convert(func, frame, r, &fe::parse::Ty::LongLong, &mmx_vec);
                }
                let a_slot = self.alloca(func, frame, lower_ty(&args[0].ty, self.sema, self.interner));
                self.store(func, frame, a_slot, a, false);
                let lo_slot = self.alloca(func, frame, mir::Ty::int(32));
                let hi_slot = self.alloca(func, frame, mir::Ty::int(32));
                self.asm_with_clobbers(
                    func,
                    frame,
                    "movupd %1, %%xmm0\n\tcvtpd2pi %%xmm0, %%mm0\n\tmovd %%mm0, %k0\n\tpunpckhdq %%mm0, %%mm0\n\tmovd %%mm0, %k1",
                    2,
                    vec![
                        asm_operand(lo_slot, "=a", mir::Ty::int(32)),
                        asm_operand(hi_slot, "=d", mir::Ty::int(32)),
                        asm_operand(a_slot, "m", mir::Ty::int(128)),
                    ],
                    &["xmm0"],
                    true,
                );
                let lo = self.load(func, frame, lo_slot, mir::Ty::int(32), false);
                let hi = self.load(func, frame, hi_slot, mir::Ty::int(32), false);
                let out = self.join_halves(func, frame, lo, hi);
                self.convert(func, frame, out, &fe::parse::Ty::LongLong, &mmx_vec)
            }
            // `cvtpi2pd`: the two integer lanes of the 8-byte vector
            // convert to the two doubles.
            fe::check::Ia32Op::CvtPi2Pd => {
                let m = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let f64 = mir::Ty::Float(mir::FloatKind::F64);
                let i32t = mir::Ty::int(32);
                let i0 = self.emit(func, frame, mir::InstKind::Trunc(m), i32t.clone());
                let shift = self.iconst(func, 64, 32);
                let hi = self.emit(func, frame, mir::InstKind::LShr(m, shift), mir::Ty::int(64));
                let i1 = self.emit(func, frame, mir::InstKind::Trunc(hi), i32t);
                let wide0 = self.emit(func, frame, mir::InstKind::Sext(i0), mir::Ty::int(64));
                let wide1 = self.emit(func, frame, mir::InstKind::Sext(i1), mir::Ty::int(64));
                let f0 = self.emit(func, frame, mir::InstKind::SItoF(wide0), f64.clone());
                let f1 = self.emit(func, frame, mir::InstKind::SItoF(wide1), f64.clone());
                let vec_ty = lower_ty(fe_ty, self.sema, self.interner);
                let slot = self.alloca(func, frame, vec_ty.clone());
                for (lane, val) in [(0u8, f0), (1, f1)] {
                    let idx = self.iconst(func, 64, i128::from(lane));
                    let addr = self.scaled_index_addr(func, frame, slot, idx, &fe::parse::Ty::LongLong, 8, f64.clone()).0;
                    self.store(func, frame, addr, val, false);
                }
                self.load(func, frame, slot, vec_ty, false)
            }
            // `cvtdq2ps`/`cvtdq2pd`: signed int lanes to float.
            fe::check::Ia32Op::CvtInt2Float { to } => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let (out_lanes, out_elem) = match to {
                    fe::check::CvtfTy::Ps => (4u8, mir::Ty::Float(mir::FloatKind::F32)),
                    fe::check::CvtfTy::Pd => (2u8, mir::Ty::Float(mir::FloatKind::F64)),
                };
                let i32t = mir::Ty::int(32);
                let vec_ty = lower_ty(fe_ty, self.sema, self.interner);
                let slot = self.alloca(func, frame, vec_ty.clone());
                for lane in 0..out_lanes {
                    let x = self.emit(func, frame, mir::InstKind::ExtractLane { vec: a, lane }, i32t.clone());
                    let wide = self.emit(func, frame, mir::InstKind::Sext(x), mir::Ty::int(64));
                    let f = self.emit(func, frame, mir::InstKind::SItoF(wide), out_elem.clone());
                    let bytes = out_elem.size_bytes();
                    let idx = self.iconst(func, 64, i128::from(lane));
                    let addr = self.scaled_index_addr(func, frame, slot, idx, &fe::parse::Ty::LongLong, bytes, out_elem.clone()).0;
                    self.store(func, frame, addr, f, false);
                }
                let r = self.load(func, frame, slot, vec_ty, false);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            // `cvtps2dq`/`cvttps2dq`/`cvtpd2dq`: float lanes to int.
            // The truncating forms ride MIR's float-to-int; the
            // round-to-nearest forms go through the instruction via
            // asm (`cvtps2dq`/`cvtpd2dq` honor the rounding mode).
            fe::check::Ia32Op::CvtFloat2Int { from, truncate } => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                if *truncate {
                    let (in_lanes, from_elem) = match from {
                        fe::check::CvtfTy::Ps => (4u8, mir::Ty::Float(mir::FloatKind::F32)),
                        fe::check::CvtfTy::Pd => (2u8, mir::Ty::Float(mir::FloatKind::F64)),
                    };
                    let i32t = mir::Ty::int(32);
                    let vec_ty = lower_ty(fe_ty, self.sema, self.interner);
                    let slot = self.alloca(func, frame, vec_ty.clone());
                    for lane in 0..in_lanes {
                        let x = self.emit(func, frame, mir::InstKind::ExtractLane { vec: a, lane }, from_elem.clone());
                        let i = self.emit(func, frame, mir::InstKind::SFtoI(x), i32t.clone());
                        let idx = self.iconst(func, 64, i128::from(lane));
                        let addr = self.scaled_index_addr(func, frame, slot, idx, &fe::parse::Ty::LongLong, 4, i32t.clone()).0;
                        self.store(func, frame, addr, i, false);
                    }
                    let r = self.load(func, frame, slot, vec_ty, false);
                    return self.convert(func, frame, r, &args[0].ty, fe_ty);
                }
                let mnemonic = match from {
                    fe::check::CvtfTy::Ps => "cvtps2dq",
                    fe::check::CvtfTy::Pd => "cvtpd2dq",
                };
                let a_slot = self.alloca(func, frame, lower_ty(&args[0].ty, self.sema, self.interner));
                self.store(func, frame, a_slot, a, false);
                let out_slot = self.alloca(func, frame, mir::Ty::int(128));
                self.asm_with_clobbers(
                    func,
                    frame,
                    &format!("movups %1, %%xmm0\n\t{mnemonic} %%xmm0, %%xmm0\n\tmovups %%xmm0, %0"),
                    1,
                    vec![asm_operand(out_slot, "=m", mir::Ty::int(128)), asm_operand(a_slot, "m", mir::Ty::int(128))],
                    &["xmm0"],
                    true,
                );
                let r = self.load(func, frame, out_slot, lower_ty(fe_ty, self.sema, self.interner), false);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            _ => unreachable!("sse2 ia32 operation routed to the wrong family"),
        }
    }
}
