//! SSE1 128-bit and MMX word-lane operations: packed float and integer
//! arithmetic, compares, lane moves, conversions, and MXCSR access.

use super::super::*;
use super::helpers::{asm_operand, packed_float_ty};

impl<'s, 'i> Lowerer<'s, 'i> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_ia32_sse1(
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
            // Lane composition over the 8-byte integer: each lane
            // masked to its width, widened, and shifted into place.
            fe::check::Ia32Op::VecInit { lanes } => {
                let lane_bits = u32::from(*lanes) * 8;
                let mut r = None;
                for (i, arg) in args.iter().enumerate() {
                    let lane = self.expr_value(module, func, frame, funcs, externs, globals, arg);
                    let mask = self.iconst(func, 64, (1i128 << lane_bits) - 1);
                    let lane = self.emit(func, frame, mir::InstKind::And(lane, mask), mir::Ty::int(64));
                    if i > 0 {
                        let shift = self.iconst(func, 64, i128::from(lane_bits) * i as i128);
                        let lane = self.emit(func, frame, mir::InstKind::Shl(lane, shift), mir::Ty::int(64));
                        let prev = r.take().unwrap();
                        r = Some(self.emit(func, frame, mir::InstKind::Or(prev, lane), mir::Ty::int(64)));
                    } else {
                        r = Some(lane);
                    }
                }
                let r = r.unwrap();
                self.convert(func, frame, r, &fe::parse::Ty::LongLong, fe_ty)
            }
            // `[a, b]`: stage `a` low, `b` high with the doubleword
            // interleave.
            fe::check::Ia32Op::VecInitV2Si => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let b = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                // {a, b} as dwords: pack the 64-bit image (the stub's
                // movd/punpckldq pair, without the asm) and bitcast.
                let out = self.join_halves(func, frame, a, b);
                self.convert(func, frame, out, &fe::parse::Ty::LongLong, fe_ty)
            }
            // Lane `idx` of an 8-byte vector: the low or high dword.
            fe::check::Ia32Op::VecExtV2Si => {
                let v = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                match fe::eval::eval_const(&args[1], self.sema, self.interner) {
                    Some(fe::eval::Value::Int(0)) => {
                        let r = self.emit(func, frame, mir::InstKind::Trunc(v), mir::Ty::int(32));
                        self.convert(func, frame, r, &fe::parse::Ty::Int, fe_ty)
                    }
                    Some(fe::eval::Value::Int(1)) => {
                        let shift = self.iconst(func, 64, 32);
                        let hi = self.emit(func, frame, mir::InstKind::LShr(v, shift), mir::Ty::int(64));
                        let r = self.emit(func, frame, mir::InstKind::Trunc(hi), mir::Ty::int(32));
                        self.convert(func, frame, r, &fe::parse::Ty::Int, fe_ty)
                    }
                    _ => panic!("vec_ext_v2si index must be a constant 0 or 1"),
                }
            }
            // SSE1 scalar tails: lane 0 computes, lanes 1-3 pass
            // through from the first operand.
            fe::check::Ia32Op::SsBin { op } => {
                use fe::check::SsOp;
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let b = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let f32 = mir::Ty::Float(mir::FloatKind::F32);
                let a0 = self.emit(func, frame, mir::InstKind::ExtractLane { vec: a, lane: 0 }, f32.clone());
                let b0 = self.emit(func, frame, mir::InstKind::ExtractLane { vec: b, lane: 0 }, f32.clone());
                let r0 = match op {
                    SsOp::Add => self.emit(func, frame, mir::InstKind::FAdd(a0, b0), f32.clone()),
                    SsOp::Sub => self.emit(func, frame, mir::InstKind::FSub(a0, b0), f32.clone()),
                    SsOp::Mul => self.emit(func, frame, mir::InstKind::FMul(a0, b0), f32.clone()),
                    SsOp::Div => self.emit(func, frame, mir::InstKind::FDiv(a0, b0), f32.clone()),
                    // minss/maxss return the second operand when the
                    // first is NaN; the ordered compare falls through
                    // to `b` exactly there.
                    SsOp::Min | SsOp::Max => {
                        let pred = if matches!(op, SsOp::Min) { mir::FcmpPred::Lt } else { mir::FcmpPred::Gt };
                        let test = self.emit(func, frame, mir::InstKind::Fcmp { pred, lhs: a0, rhs: b0 }, mir::Ty::Bool);
                        self.emit(
                            func,
                            frame,
                            mir::InstKind::Select {
                                cond: test,
                                then_val: a0,
                                else_val: b0,
                            },
                            f32,
                        )
                    }
                };
                let r = self.vec_replace_lane0(func, frame, a, r0, fe_ty);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            fe::check::Ia32Op::SqrtPs => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let f32 = mir::Ty::Float(mir::FloatKind::F32);
                let slot = self.alloca(func, frame, lower_ty(fe_ty, self.sema, self.interner));
                for lane in 0..4u8 {
                    let x = self.emit(func, frame, mir::InstKind::ExtractLane { vec: a, lane }, f32.clone());
                    let s = self.emit(func, frame, mir::InstKind::Sqrt(x), f32.clone());
                    let idx = self.iconst(func, 64, i128::from(lane));
                    let addr = self.scaled_index_addr(func, frame, slot, idx, &fe::parse::Ty::LongLong, 4, f32.clone()).0;
                    self.store(func, frame, addr, s, false);
                }
                self.load(func, frame, slot, lower_ty(fe_ty, self.sema, self.interner), false)
            }
            fe::check::Ia32Op::SqrtSs => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let f32 = mir::Ty::Float(mir::FloatKind::F32);
                let a0 = self.emit(func, frame, mir::InstKind::ExtractLane { vec: a, lane: 0 }, f32.clone());
                let r0 = self.emit(func, frame, mir::InstKind::Sqrt(a0), f32);
                let r = self.vec_replace_lane0(func, frame, a, r0, fe_ty);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            fe::check::Ia32Op::RcpSs { rsqrt } => {
                // The approximate instructions have no MIR opcode: one
                // asm stub applies the instruction to the vector
                // registers directly (lane semantics come from the
                // instruction: lane 0 for the `ss` forms).
                let mnemonic = if *rsqrt { "rsqrtss" } else { "rcpss" };
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let vec_ty = lower_ty(&args[0].ty, self.sema, self.interner);
                let out_slot = self.alloca(func, frame, vec_ty.clone());
                self.asm_with_clobbers(
                    func,
                    frame,
                    &format!("{mnemonic} %1, %0"),
                    1,
                    vec![asm_operand(out_slot, "=x", vec_ty.clone()), asm_operand(a, "x", vec_ty.clone())],
                    &[],
                    true,
                );
                let r = self.load(func, frame, out_slot, vec_ty, false);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            // SSE1 packed arithmetic and min/max: shape-generic over
            // `__v4sf`.
            fe::check::Ia32Op::PsBin { op } => {
                use fe::check::SsOp;
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let b = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let f32 = mir::Ty::Float(mir::FloatKind::F32);
                let v4f = mir::Ty::Vector {
                    elem: Box::new(f32.clone()),
                    lanes: 4,
                };
                let kind = match op {
                    SsOp::Add => mir::InstKind::FAdd(a, b),
                    SsOp::Sub => mir::InstKind::FSub(a, b),
                    SsOp::Mul => mir::InstKind::FMul(a, b),
                    SsOp::Div => mir::InstKind::FDiv(a, b),
                    // minps/maxps return the second operand when the
                    // first is NaN; the ordered compare falls through
                    // to `b` exactly there.
                    SsOp::Min | SsOp::Max => {
                        let pred = if matches!(op, SsOp::Min) { mir::FcmpPred::Lt } else { mir::FcmpPred::Gt };
                        let i32x4 = mir::Ty::Vector {
                            elem: Box::new(mir::Ty::int(32)),
                            lanes: 4,
                        };
                        let test = self.emit(func, frame, mir::InstKind::Fcmp { pred, lhs: a, rhs: b }, i32x4);
                        return self.emit(
                            func,
                            frame,
                            mir::InstKind::Select {
                                cond: test,
                                then_val: a,
                                else_val: b,
                            },
                            v4f,
                        );
                    }
                };
                self.emit(func, frame, kind, v4f)
            }
            // SSE1 bitwise pairs: integer ops over the 128 bits, the
            // float lane type bitcast away and back (the integer image
            // follows the lane width: `i64x2` for `__v2df`).
            fe::check::Ia32Op::PsBitwise { op } => {
                use fe::check::PsBitOp;
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let b = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let shape = self.vector_shape(&args[0].ty);
                let elem_bits = (shape.bytes * 8 / u64::from(shape.lanes)) as u32;
                let int_ty = mir::Ty::Vector {
                    elem: Box::new(mir::Ty::int(elem_bits)),
                    lanes: shape.lanes,
                };
                let ai = self.emit(func, frame, mir::InstKind::Bitcast(a), int_ty.clone());
                let bi = self.emit(func, frame, mir::InstKind::Bitcast(b), int_ty.clone());
                let kind = match op {
                    PsBitOp::And => mir::InstKind::And(ai, bi),
                    PsBitOp::AndN => {
                        let not_a = self.emit(func, frame, mir::InstKind::Not(ai), int_ty.clone());
                        mir::InstKind::And(not_a, bi)
                    }
                    PsBitOp::Or => mir::InstKind::Or(ai, bi),
                    PsBitOp::Xor => mir::InstKind::Xor(ai, bi),
                };
                let r = self.emit(func, frame, kind, int_ty);
                self.emit(func, frame, mir::InstKind::Bitcast(r), lower_ty(fe_ty, self.sema, self.interner))
            }
            // The approximate packed reciprocals: one asm stub applies
            // the instruction to the vector registers directly (all
            // lanes).
            fe::check::Ia32Op::RcpPs { rsqrt } => {
                let mnemonic = if *rsqrt { "rsqrtps" } else { "rcpps" };
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let vec_ty = lower_ty(&args[0].ty, self.sema, self.interner);
                let out_slot = self.alloca(func, frame, vec_ty.clone());
                self.asm_with_clobbers(
                    func,
                    frame,
                    &format!("{mnemonic} %1, %0"),
                    1,
                    vec![asm_operand(out_slot, "=x", vec_ty.clone()), asm_operand(a, "x", vec_ty.clone())],
                    &[],
                    true,
                );
                let r = self.load(func, frame, out_slot, vec_ty, false);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            // The SSE compare family: a full-width mask (`ps`) or lane
            // 0 over the first operand's remaining lanes (`ss`).
            fe::check::Ia32Op::Cmp { ps, pred } => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let b = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let i32x4 = mir::Ty::Vector {
                    elem: Box::new(mir::Ty::int(32)),
                    lanes: 4,
                };
                let mut fcmp = |pred: mir::FcmpPred| self.emit(func, frame, mir::InstKind::Fcmp { pred, lhs: a, rhs: b }, i32x4.clone());
                let mask = match pred {
                    fe::check::CmpPred::Eq => fcmp(mir::FcmpPred::Eq),
                    fe::check::CmpPred::Lt => fcmp(mir::FcmpPred::Lt),
                    fe::check::CmpPred::Le => fcmp(mir::FcmpPred::Le),
                    fe::check::CmpPred::Gt => fcmp(mir::FcmpPred::Gt),
                    fe::check::CmpPred::Ge => fcmp(mir::FcmpPred::Ge),
                    fe::check::CmpPred::Neq => fcmp(mir::FcmpPred::Ne),
                    // The `n*` forms are the complement of their base:
                    // unordered-or-the-swapped-compare, ORed over the
                    // lane masks.
                    fe::check::CmpPred::Nlt => {
                        let ge = fcmp(mir::FcmpPred::Ge);
                        let uno = fcmp(mir::FcmpPred::Uno);
                        self.emit(func, frame, mir::InstKind::Or(ge, uno), i32x4.clone())
                    }
                    fe::check::CmpPred::Nle => {
                        let gt = fcmp(mir::FcmpPred::Gt);
                        let uno = fcmp(mir::FcmpPred::Uno);
                        self.emit(func, frame, mir::InstKind::Or(gt, uno), i32x4.clone())
                    }
                    fe::check::CmpPred::Ngt => {
                        let le = fcmp(mir::FcmpPred::Le);
                        let uno = fcmp(mir::FcmpPred::Uno);
                        self.emit(func, frame, mir::InstKind::Or(le, uno), i32x4.clone())
                    }
                    fe::check::CmpPred::Nge => {
                        let lt = fcmp(mir::FcmpPred::Lt);
                        let uno = fcmp(mir::FcmpPred::Uno);
                        self.emit(func, frame, mir::InstKind::Or(lt, uno), i32x4.clone())
                    }
                    fe::check::CmpPred::Ord => fcmp(mir::FcmpPred::Ord),
                    fe::check::CmpPred::Unord => fcmp(mir::FcmpPred::Uno),
                };
                if *ps {
                    let v4si = fe::parse::Ty::Vector {
                        elem: Box::new(fe::parse::Ty::Int),
                        len: 4,
                    };
                    return self.convert(func, frame, mask, &v4si, fe_ty);
                }
                let m0 = self.emit(func, frame, mir::InstKind::ExtractLane { vec: mask, lane: 0 }, mir::Ty::int(32));
                let r0 = self.emit(func, frame, mir::InstKind::Bitcast(m0), mir::Ty::Float(mir::FloatKind::F32));
                let r = self.vec_replace_lane0(func, frame, a, r0, fe_ty);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            // The COMISS flag tests on lane 0, as 0/1. The instruction
            // sets ZF=CF=PF=1 when unordered, so: eq/lt/le are their
            // ordered form OR unordered (ZF/CF read), gt/ge are the
            // ordered forms alone (they read the complement flags),
            // and neq is `!ZF` — an *ordered* not-equal.
            fe::check::Ia32Op::Comi { pred, .. } => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let b = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let f32 = mir::Ty::Float(mir::FloatKind::F32);
                let a0 = self.emit(func, frame, mir::InstKind::ExtractLane { vec: a, lane: 0 }, f32.clone());
                let b0 = self.emit(func, frame, mir::InstKind::ExtractLane { vec: b, lane: 0 }, f32);
                let mut fcmp = |pred: mir::FcmpPred| self.emit(func, frame, mir::InstKind::Fcmp { pred, lhs: a0, rhs: b0 }, mir::Ty::Bool);
                let test = match pred {
                    fe::check::ComiPred::Eq => {
                        let eq = fcmp(mir::FcmpPred::Eq);
                        let uno = fcmp(mir::FcmpPred::Uno);
                        self.emit(func, frame, mir::InstKind::Or(eq, uno), mir::Ty::Bool)
                    }
                    fe::check::ComiPred::Lt => {
                        let lt = fcmp(mir::FcmpPred::Lt);
                        let uno = fcmp(mir::FcmpPred::Uno);
                        self.emit(func, frame, mir::InstKind::Or(lt, uno), mir::Ty::Bool)
                    }
                    fe::check::ComiPred::Le => {
                        let le = fcmp(mir::FcmpPred::Le);
                        let uno = fcmp(mir::FcmpPred::Uno);
                        self.emit(func, frame, mir::InstKind::Or(le, uno), mir::Ty::Bool)
                    }
                    fe::check::ComiPred::Gt => fcmp(mir::FcmpPred::Gt),
                    fe::check::ComiPred::Ge => fcmp(mir::FcmpPred::Ge),
                    fe::check::ComiPred::Neq => {
                        let ne = fcmp(mir::FcmpPred::Ne);
                        let ord = fcmp(mir::FcmpPred::Ord);
                        self.emit(func, frame, mir::InstKind::And(ne, ord), mir::Ty::Bool)
                    }
                };
                self.emit(func, frame, mir::InstKind::Zext(test), mir::Ty::int(32))
            }
            fe::check::Ia32Op::MovSs => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let b = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let f32 = mir::Ty::Float(mir::FloatKind::F32);
                let b0 = self.emit(func, frame, mir::InstKind::ExtractLane { vec: b, lane: 0 }, f32);
                let r = self.vec_replace_lane0(func, frame, a, b0, fe_ty);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            // An integer into lane 0, upper lanes preserved: stage the
            // vector through `%xmm0`, convert in place, store back.
            fe::check::Ia32Op::CvtSi2Ss { width } => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let v = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let vec_ty = lower_ty(&args[0].ty, self.sema, self.interner);
                let a_slot = self.alloca(func, frame, vec_ty.clone());
                self.store(func, frame, a_slot, a, false);
                let out_slot = self.alloca(func, frame, mir::Ty::int(128));
                self.asm_with_clobbers(
                    func,
                    frame,
                    "movups %2, %%xmm0\n\tcvtsi2ss %1, %%xmm0\n\tmovups %%xmm0, %0",
                    1,
                    vec![
                        asm_operand(out_slot, "=m", mir::Ty::int(128)),
                        asm_operand(v, "r", mir::Ty::int((*width * 8) as u32)),
                        asm_operand(a_slot, "m", vec_ty),
                    ],
                    &["xmm0"],
                    true,
                );
                let r = self.load(func, frame, out_slot, lower_ty(&args[0].ty, self.sema, self.interner), false);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            // Lane 0 to an integer. Truncating forms ride MIR's
            // float-to-int; the round-to-nearest forms need the
            // instruction (`cvtss2si` honors the rounding mode MIR
            // cannot express).
            fe::check::Ia32Op::CvtSs2Si { width, truncate } => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let bits = (*width * 8) as u32;
                let int_ty = mir::Ty::int(bits);
                if *truncate {
                    let f32 = mir::Ty::Float(mir::FloatKind::F32);
                    let a0 = self.emit(func, frame, mir::InstKind::ExtractLane { vec: a, lane: 0 }, f32);
                    let r = self.emit(func, frame, mir::InstKind::SFtoI(a0), int_ty);
                    return self.convert(func, frame, r, &fe::parse::Ty::LongLong, fe_ty);
                }
                let reg = if *width == 4 { "eax" } else { "rax" };
                let a_slot = self.alloca(func, frame, lower_ty(&args[0].ty, self.sema, self.interner));
                self.store(func, frame, a_slot, a, false);
                let out = self.asm_result_in_rax(func, frame, &format!("cvtss2si %1, %%{reg}"), vec![], vec![asm_operand(a_slot, "m", mir::Ty::int(128))]);
                // `eax` writes zero-extend into the rax slot; a 64-bit
                // result already fills it.
                self.convert(func, frame, out, &fe::parse::Ty::LongLong, fe_ty)
            }
            // Lanes 0-1 to the two 32-bit lanes of an 8-byte vector.
            fe::check::Ia32Op::CvtPs2Pi { truncate } => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let f32 = mir::Ty::Float(mir::FloatKind::F32);
                let mmx_vec = fe::parse::Ty::Vector {
                    elem: Box::new(fe::parse::Ty::Int),
                    len: 2,
                };
                let image_ty = mir::Ty::int(64);
                if *truncate {
                    let x0 = self.emit(func, frame, mir::InstKind::ExtractLane { vec: a, lane: 0 }, f32.clone());
                    let x1 = self.emit(func, frame, mir::InstKind::ExtractLane { vec: a, lane: 1 }, f32);
                    let i0 = self.emit(func, frame, mir::InstKind::SFtoI(x0), mir::Ty::int(32));
                    let i1 = self.emit(func, frame, mir::InstKind::SFtoI(x1), mir::Ty::int(32));
                    let wide0 = self.emit(func, frame, mir::InstKind::Zext(i0), image_ty.clone());
                    let shift = self.iconst(func, 64, 32);
                    let wide1 = self.emit(func, frame, mir::InstKind::Zext(i1), image_ty.clone());
                    let hi = self.emit(func, frame, mir::InstKind::Shl(wide1, shift), image_ty.clone());
                    let r = self.emit(func, frame, mir::InstKind::Or(wide0, hi), image_ty);
                    return self.convert(func, frame, r, &fe::parse::Ty::LongLong, fe_ty);
                }
                let a_slot = self.alloca(func, frame, lower_ty(&args[0].ty, self.sema, self.interner));
                self.store(func, frame, a_slot, a, false);
                let lo_slot = self.alloca(func, frame, mir::Ty::int(32));
                let hi_slot = self.alloca(func, frame, mir::Ty::int(32));
                self.asm_with_clobbers(
                    func,
                    frame,
                    "movups %2, %%xmm0\n\tcvtps2pi %%xmm0, %%mm0\n\tmovd %%mm0, %k0\n\tpunpckhdq %%mm0, %%mm0\n\tmovd %%mm0, %k1",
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
            // `__m128` from an MMX pair of ints (lanes 0-1 float) over
            // the first operand's lanes 2-3.
            fe::check::Ia32Op::CvtPi2Ps => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let m = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let f32 = mir::Ty::Float(mir::FloatKind::F32);
                let i32t = mir::Ty::int(32);
                let i0 = self.emit(func, frame, mir::InstKind::Trunc(m), i32t.clone());
                let shift = self.iconst(func, 64, 32);
                let hi = self.emit(func, frame, mir::InstKind::LShr(m, shift), mir::Ty::int(64));
                let i1 = self.emit(func, frame, mir::InstKind::Trunc(hi), i32t);
                let f0 = self.emit(func, frame, mir::InstKind::SItoF(i0), f32.clone());
                let f1 = self.emit(func, frame, mir::InstKind::SItoF(i1), f32.clone());
                let vec_ty = lower_ty(fe_ty, self.sema, self.interner);
                let slot = self.alloca(func, frame, vec_ty.clone());
                self.store(func, frame, slot, a, false);
                for (lane, val) in [(0u8, f0), (1, f1)] {
                    let idx = self.iconst(func, 64, i128::from(lane));
                    let addr = self.scaled_index_addr(func, frame, slot, idx, &fe::parse::Ty::LongLong, 4, f32.clone()).0;
                    self.store(func, frame, addr, val, false);
                }
                let r = self.load(func, frame, slot, vec_ty, false);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            // Low half from the first operand, high half from the
            // second.
            fe::check::Ia32Op::MovLhPs => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let b = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let f32 = mir::Ty::Float(mir::FloatKind::F32);
                let vec_ty = lower_ty(fe_ty, self.sema, self.interner);
                let slot = self.alloca(func, frame, vec_ty.clone());
                for lane in 0..4u8 {
                    let src = if lane < 2 { a } else { b };
                    let x = self.emit(func, frame, mir::InstKind::ExtractLane { vec: src, lane: lane % 2 }, f32.clone());
                    let idx = self.iconst(func, 64, i128::from(lane));
                    let addr = self.scaled_index_addr(func, frame, slot, idx, &fe::parse::Ty::LongLong, 4, f32.clone()).0;
                    self.store(func, frame, addr, x, false);
                }
                let r = self.load(func, frame, slot, vec_ty, false);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            // High half of the second operand into the low half, the
            // first operand's high half through.
            fe::check::Ia32Op::MovHlPs => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let b = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let f32 = mir::Ty::Float(mir::FloatKind::F32);
                let vec_ty = lower_ty(fe_ty, self.sema, self.interner);
                let slot = self.alloca(func, frame, vec_ty.clone());
                for lane in 0..4u8 {
                    let src = if lane < 2 { b } else { a };
                    let x = self.emit(func, frame, mir::InstKind::ExtractLane { vec: src, lane: lane + 2 }, f32.clone());
                    let idx = self.iconst(func, 64, i128::from(lane));
                    let addr = self.scaled_index_addr(func, frame, slot, idx, &fe::parse::Ty::LongLong, 4, f32.clone()).0;
                    self.store(func, frame, addr, x, false);
                }
                let r = self.load(func, frame, slot, vec_ty, false);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            // The float interleave: `unpcklps` pairs each operand's low
            // half (a0 b0 a1 b1), `unpckhps` the high (a2 b2 a3 b3).
            fe::check::Ia32Op::UnpckPs { high } => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let b = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let f32 = mir::Ty::Float(mir::FloatKind::F32);
                let base = if *high { 2 } else { 0 };
                let vec_ty = lower_ty(fe_ty, self.sema, self.interner);
                let slot = self.alloca(func, frame, vec_ty.clone());
                for (lane, (src, src_lane)) in [(a, base), (b, base), (a, base + 1), (b, base + 1)].iter().enumerate() {
                    let x = self.emit(func, frame, mir::InstKind::ExtractLane { vec: *src, lane: *src_lane }, f32.clone());
                    let idx = self.iconst(func, 64, lane as i128);
                    let addr = self.scaled_index_addr(func, frame, slot, idx, &fe::parse::Ty::LongLong, 4, f32.clone()).0;
                    self.store(func, frame, addr, x, false);
                }
                let r = self.load(func, frame, slot, vec_ty, false);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            // Two floats from memory into one half, the other half
            // through from the first operand.
            fe::check::Ia32Op::LoadHalfPs { high } => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let p = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let f32 = mir::Ty::Float(mir::FloatKind::F32);
                let vec_ty = lower_ty(fe_ty, self.sema, self.interner);
                let slot = self.alloca(func, frame, vec_ty.clone());
                self.store(func, frame, slot, a, false);
                for k in 0..2u8 {
                    let lane = if *high { k + 2 } else { k };
                    let x = self.load(func, frame, p, f32.clone(), false);
                    let _ = x;
                    let idx = self.iconst(func, 64, i128::from(k));
                    let elem_addr = self.scaled_index_addr(func, frame, p, idx, &fe::parse::Ty::LongLong, 4, f32.clone()).0;
                    let val = self.load(func, frame, elem_addr, f32.clone(), false);
                    let dst = self.iconst(func, 64, i128::from(lane));
                    let addr = self.scaled_index_addr(func, frame, slot, dst, &fe::parse::Ty::LongLong, 4, f32.clone()).0;
                    self.store(func, frame, addr, val, false);
                }
                let r = self.load(func, frame, slot, vec_ty, false);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            // One half of the vector to memory.
            fe::check::Ia32Op::StoreHalfPs { high } => {
                let p = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let f32 = mir::Ty::Float(mir::FloatKind::F32);
                for k in 0..2u8 {
                    let lane = if *high { k + 2 } else { k };
                    let x = self.emit(func, frame, mir::InstKind::ExtractLane { vec: a, lane }, f32.clone());
                    let idx = self.iconst(func, 64, i128::from(k));
                    let elem_addr = self.scaled_index_addr(func, frame, p, idx, &fe::parse::Ty::LongLong, 4, f32.clone()).0;
                    self.store(func, frame, elem_addr, x, false);
                }

                self.undef_value(func, mir::Ty::Void)
            }
            // `shufps`: each result lane is a two-bit selector into
            // `a` (low half) or `b` (high half).
            fe::check::Ia32Op::ShufPs => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let b = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let imm = match fe::eval::eval_const(&args[2], self.sema, self.interner) {
                    Some(fe::eval::Value::Int(n)) => n as u64,
                    _ => panic!("shufps selector must be a constant"),
                };
                let f32 = mir::Ty::Float(mir::FloatKind::F32);
                let vec_ty = lower_ty(fe_ty, self.sema, self.interner);
                let slot = self.alloca(func, frame, vec_ty.clone());
                for lane in 0..4u8 {
                    let sel = ((imm >> (lane * 2)) & 3) as u8;
                    let (src, src_lane) = if lane < 2 { (a, sel) } else { (b, sel) };
                    let x = self.emit(func, frame, mir::InstKind::ExtractLane { vec: src, lane: src_lane }, f32.clone());
                    let idx = self.iconst(func, 64, i128::from(lane));
                    let addr = self.scaled_index_addr(func, frame, slot, idx, &fe::parse::Ty::LongLong, 4, f32.clone()).0;
                    self.store(func, frame, addr, x, false);
                }
                let r = self.load(func, frame, slot, vec_ty, false);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            // SSE3 `addsub`: even lanes subtract, odd lanes add.
            fe::check::Ia32Op::AddSub { ps } => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let b = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let ft = packed_float_ty(*ps);
                let lanes = if *ps { 4 } else { 2 };
                let elem_size = if *ps { 4 } else { 8 };
                let vec_ty = lower_ty(fe_ty, self.sema, self.interner);
                if matches!(vec_ty, mir::Ty::Vector { .. }) {
                    return self.emit(
                        func,
                        frame,
                        mir::InstKind::Sssea {
                            op: mir::SsseaOp::FloatAddSub { ps: *ps },
                            lhs: a,
                            rhs: Some(b),
                            imm: 0,
                        },
                        vec_ty,
                    );
                }
                let slot = self.alloca(func, frame, vec_ty.clone());
                for lane in 0..lanes as u8 {
                    let ax = self.emit(func, frame, mir::InstKind::ExtractLane { vec: a, lane }, ft.clone());
                    let bx = self.emit(func, frame, mir::InstKind::ExtractLane { vec: b, lane }, ft.clone());
                    let r = if lane % 2 == 0 {
                        self.emit(func, frame, mir::InstKind::FSub(ax, bx), ft.clone())
                    } else {
                        self.emit(func, frame, mir::InstKind::FAdd(ax, bx), ft.clone())
                    };
                    let idx = self.iconst(func, 64, i128::from(lane));
                    let addr = self.scaled_index_addr(func, frame, slot, idx, &fe::parse::Ty::LongLong, elem_size, ft.clone()).0;
                    self.store(func, frame, addr, r, false);
                }
                let r = self.load(func, frame, slot, vec_ty, false);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            // The horizontal pairs: each operand's adjacent lane
            // pairs collapse into the result's own half.
            fe::check::Ia32Op::HBin { add, ps } => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let b = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let ft = packed_float_ty(*ps);
                let groups = if *ps { 2 } else { 1 };
                let elem_size = if *ps { 4 } else { 8 };
                let vec_ty = lower_ty(fe_ty, self.sema, self.interner);
                if matches!(vec_ty, mir::Ty::Vector { .. }) {
                    let sop = if *add {
                        mir::SsseaOp::FloatHAdd { ps: *ps }
                    } else {
                        mir::SsseaOp::FloatHSub { ps: *ps }
                    };
                    return self.emit(
                        func,
                        frame,
                        mir::InstKind::Sssea {
                            op: sop,
                            lhs: a,
                            rhs: Some(b),
                            imm: 0,
                        },
                        vec_ty,
                    );
                }
                let slot = self.alloca(func, frame, vec_ty.clone());
                for lane in 0..(groups * 2) {
                    let src = if lane < groups { a } else { b };
                    let lo = (lane % groups) * 2;
                    let x0 = self.emit(func, frame, mir::InstKind::ExtractLane { vec: src, lane: lo }, ft.clone());
                    let x1 = self.emit(func, frame, mir::InstKind::ExtractLane { vec: src, lane: lo + 1 }, ft.clone());
                    let r = if *add {
                        self.emit(func, frame, mir::InstKind::FAdd(x0, x1), ft.clone())
                    } else {
                        self.emit(func, frame, mir::InstKind::FSub(x0, x1), ft.clone())
                    };
                    let idx = self.iconst(func, 64, i128::from(lane));
                    let addr = self.scaled_index_addr(func, frame, slot, idx, &fe::parse::Ty::LongLong, elem_size, ft.clone()).0;
                    self.store(func, frame, addr, r, false);
                }
                let r = self.load(func, frame, slot, vec_ty, false);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            // `movshdup`/`movsldup`: the high or low lane of each
            // adjacent pair duplicated.
            fe::check::Ia32Op::MovDup { high } => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let ft = mir::Ty::Float(mir::FloatKind::F32);
                let vec_ty = lower_ty(fe_ty, self.sema, self.interner);
                if matches!(vec_ty, mir::Ty::Vector { .. }) {
                    return self.emit(
                        func,
                        frame,
                        mir::InstKind::Sssea {
                            op: mir::SsseaOp::MovDup { high: *high },
                            lhs: a,
                            rhs: None,
                            imm: 0,
                        },
                        vec_ty,
                    );
                }
                let slot = self.alloca(func, frame, vec_ty.clone());
                for lane in 0..4u8 {
                    let src_lane = (lane / 2) * 2 + u8::from(*high);
                    let x = self.emit(func, frame, mir::InstKind::ExtractLane { vec: a, lane: src_lane }, ft.clone());
                    let idx = self.iconst(func, 64, i128::from(lane));
                    let addr = self.scaled_index_addr(func, frame, slot, idx, &fe::parse::Ty::LongLong, 4, ft.clone()).0;
                    self.store(func, frame, addr, x, false);
                }
                let r = self.load(func, frame, slot, vec_ty, false);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            // `lddqu`: an unaligned load; MIR has no alignment hint,
            // so the ordinary load serves.
            fe::check::Ia32Op::Lddqu => {
                let p = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                self.load(func, frame, p, lower_ty(fe_ty, self.sema, self.interner), false)
            }
            // The sign bits of the four lanes packed into an int.
            fe::check::Ia32Op::MovmskPs => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let vec_ty = lower_ty(&args[0].ty, self.sema, self.interner);
                let slot = self.alloca(func, frame, vec_ty);
                self.store(func, frame, slot, a, false);
                let out = self.asm_result_in_rax_with_clobbers(
                    func,
                    frame,
                    "movups %1, %%xmm0\n\tmovmskps %%xmm0, %%eax",
                    vec![],
                    vec![asm_operand(slot, "m", mir::Ty::int(128))],
                    &["xmm0"],
                );
                self.convert(func, frame, out, &fe::parse::Ty::LongLong, fe_ty)
            }
            // The SSE control-status word.
            fe::check::Ia32Op::Ldmxcsr => {
                let v = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                self.asm(func, frame, "ldmxcsr %0", 0, vec![asm_operand(v, "r", mir::Ty::int(32))], true);

                self.undef_value(func, mir::Ty::Void)
            }
            fe::check::Ia32Op::Stmxcsr => {
                let slot = self.alloca(func, frame, mir::Ty::int(64));
                self.asm(func, frame, "stmxcsr %0", 0, vec![asm_operand(slot, "=m", mir::Ty::int(32))], true);
                let r = self.load(func, frame, slot, mir::Ty::int(32), false);
                self.convert(func, frame, r, &fe::parse::Ty::LongLong, fe_ty)
            }
            // One word lane by constant index (`pextrw`), or a word
            // written into one lane (`pinsrw`).
            fe::check::Ia32Op::Pextrw => {
                let v = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let imm = match fe::eval::eval_const(&args[1], self.sema, self.interner) {
                    Some(fe::eval::Value::Int(n)) => (n as u64 & 3) as u32,
                    _ => panic!("pextrw selector must be a constant"),
                };
                let r = self.emit(func, frame, mir::InstKind::ExtractLane { vec: v, lane: imm as u8 }, mir::Ty::int(16));
                self.convert(func, frame, r, &fe::parse::Ty::LongLong, fe_ty)
            }
            fe::check::Ia32Op::Pinsrw => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let v = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let imm = match fe::eval::eval_const(&args[2], self.sema, self.interner) {
                    Some(fe::eval::Value::Int(n)) => (n as u64 & 3) as u32,
                    _ => panic!("pinsrw selector must be a constant"),
                };
                let vec_ty = lower_ty(&args[0].ty, self.sema, self.interner);
                let slot = self.alloca(func, frame, vec_ty.clone());
                self.store(func, frame, slot, a, false);
                let idx = self.iconst(func, 64, i128::from(imm));
                let addr = self.scaled_index_addr(func, frame, slot, idx, &fe::parse::Ty::LongLong, 2, mir::Ty::int(16)).0;
                let word = self.convert(func, frame, v, &args[1].ty, &fe::parse::Ty::LongLong);
                let word = self.emit(func, frame, mir::InstKind::Trunc(word), mir::Ty::int(16));
                self.store(func, frame, addr, word, false);
                let r = self.load(func, frame, slot, vec_ty, false);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            // The byte sign mask (`pmovmskb`), one bit per lane. The
            // vector stages into `mm0` through 32-bit moves, as in
            // [`Ia32Op::MmxOp`].
            fe::check::Ia32Op::Pmovmskb => {
                let v = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let (v_lo, v_hi) = (self.half(func, frame, v, false), self.half(func, frame, v, true));
                let out = self.asm_result_in_rax(
                    func,
                    frame,
                    "movd %k1, %%mm0\n\tmovd %k2, %%mm1\n\tpunpckldq %%mm1, %%mm0\n\tpmovmskb %%mm0, %%eax",
                    vec![],
                    vec![asm_operand(v_lo, "r", mir::Ty::int(32)), asm_operand(v_hi, "r", mir::Ty::int(32))],
                );
                self.convert(func, frame, out, &fe::parse::Ty::LongLong, fe_ty)
            }
            // The MMX word shuffle with a two-bit-per-lane selector.
            fe::check::Ia32Op::Pshufw => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let imm = match fe::eval::eval_const(&args[1], self.sema, self.interner) {
                    Some(fe::eval::Value::Int(n)) => n as u64,
                    _ => panic!("pshufw selector must be a constant"),
                };
                let vec_ty = lower_ty(fe_ty, self.sema, self.interner);
                let slot = self.alloca(func, frame, vec_ty.clone());
                for lane in 0..4u8 {
                    let sel = ((imm >> (lane * 2)) & 3) as u8;
                    let x = self.emit(func, frame, mir::InstKind::ExtractLane { vec: a, lane: sel }, mir::Ty::int(16));
                    let idx = self.iconst(func, 64, i128::from(lane));
                    let addr = self.scaled_index_addr(func, frame, slot, idx, &fe::parse::Ty::LongLong, 2, mir::Ty::int(16)).0;
                    self.store(func, frame, addr, x, false);
                }
                let r = self.load(func, frame, slot, vec_ty, false);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            _ => unreachable!("sse1 ia32 operation routed to the wrong family"),
        }
    }
}
