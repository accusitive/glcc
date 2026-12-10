//! SSE4.1 packed operations and the SSE4.2 string compares.
//! Every form lowers to one [`mir::InstKind::Sse41`] each, which
//! x86 backends instruction-select to the real SSE4.1/SSE4.2
//! opcode (other targets reject the operation, as GCC rejects
//! these builtins there).

use super::super::*;

impl<'s, 'i> Lowerer<'s, 'i> {
    /// A constant immediate argument (round modes, blend/dp masks,
    /// insertps index, mpsadbw offsets), truncated to a byte.
    fn sse41_imm(&self, expr: &fe::check::CheckedExpr) -> u32 {
        match fe::eval::eval_const(expr, self.sema, self.interner) {
            Some(fe::eval::Value::Int(n)) => (n as u64 & 0xFF) as u32,
            _ => panic!("sse4.1 immediate must be a constant"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_ia32_sse41(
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
        use fe::check::{BlendKind, Ia32Op, PtestKind};
        // The string compares lower to the scalar algorithm below;
        // everything else is one MIR op (or a lane access).
        if let Ia32Op::PcmpStr { flag, .. } = op {
            return self.lower_ia32_pcmp_str(module, func, frame, funcs, externs, globals, *flag, args, fe_ty);
        }
        if matches!(
            op,
            Ia32Op::VecExtV16Qi | Ia32Op::VecExtV4Sf | Ia32Op::VecExtV2Di | Ia32Op::VecSetV16Qi | Ia32Op::VecSetV4Si | Ia32Op::VecSetV2Di
        ) {
            return self.lower_ia32_sse41_lane(module, func, frame, funcs, externs, globals, op, args, fe_ty);
        }
        if matches!(op, Ia32Op::OpaqueIntrinsic) {
            panic!("unsupported __builtin_ia32_* intrinsic (no lowering for this spelling)");
        }
        if matches!(op, Ia32Op::MovNtLoad) {
            let p = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
            let vec_ty = lower_ty(fe_ty, self.sema, self.interner);
            let r = self.load(func, frame, p, vec_ty, false);
            let pointee = match &args[0].ty {
                fe::parse::Ty::Pointer { pointee, .. } => (**pointee).clone(),
                other => other.clone(),
            };
            return self.convert(func, frame, r, &pointee, fe_ty);
        }
        let (sop, imm, lhs_idx, rhs_idx, aux_idx): (mir::Sse41Op, u32, usize, Option<usize>, Option<usize>) = match op {
            Ia32Op::Ptest { kind } => {
                let sop = match kind {
                    PtestKind::Z => mir::Sse41Op::TestZ,
                    PtestKind::C => mir::Sse41Op::TestC,
                    PtestKind::NzC => mir::Sse41Op::TestNzC,
                };
                (sop, 0, 0, Some(1), None)
            }
            Ia32Op::Round { ps, scalar } => {
                let sop = match (ps, scalar) {
                    (true, false) => mir::Sse41Op::RoundPs,
                    (false, false) => mir::Sse41Op::RoundPd,
                    (true, true) => mir::Sse41Op::RoundSs,
                    (false, true) => mir::Sse41Op::RoundSd,
                };
                let imm = self.sse41_imm(&args[args.len() - 1]);
                let rhs = if *scalar { Some(1) } else { None };
                (sop, imm, 0, rhs, None)
            }
            Ia32Op::BlendImm { kind } => {
                let sop = match kind {
                    BlendKind::Epi16 => mir::Sse41Op::BlendImmW,
                    BlendKind::Ps => mir::Sse41Op::BlendImmPs,
                    BlendKind::Pd => mir::Sse41Op::BlendImmPd,
                    BlendKind::Epi8 => unreachable!("pblendvb is the variable form"),
                };
                (sop, self.sse41_imm(&args[2]), 0, Some(1), None)
            }
            Ia32Op::BlendVar { kind } => {
                let sop = match kind {
                    BlendKind::Epi8 => mir::Sse41Op::BlendVarB,
                    BlendKind::Ps => mir::Sse41Op::BlendVarPs,
                    BlendKind::Pd => mir::Sse41Op::BlendVarPd,
                    BlendKind::Epi16 => unreachable!("pblendw is the immediate form"),
                };
                (sop, 0, 0, Some(1), Some(2))
            }
            Ia32Op::Dp { ps } => (if *ps { mir::Sse41Op::DpPs } else { mir::Sse41Op::DpPd }, self.sse41_imm(&args[2]), 0, Some(1), None),
            Ia32Op::InsertPs => (mir::Sse41Op::InsertPs, self.sse41_imm(&args[2]), 0, Some(1), None),
            Ia32Op::PhMinPosUw => (mir::Sse41Op::MinPosU16, 0, 0, None, None),
            Ia32Op::PmovExt { src_bits, dst_bits, signed } => (
                mir::Sse41Op::PmovExt {
                    signed: *signed,
                    src_bits: *src_bits,
                    dst_bits: *dst_bits,
                },
                0,
                0,
                None,
                None,
            ),
            Ia32Op::MpsAdBw => (mir::Sse41Op::MpsAdBw, self.sse41_imm(&args[2]), 0, Some(1), None),
            Ia32Op::AesEnc => (mir::Sse41Op::AesEnc, 0, 0, Some(1), None),
            Ia32Op::AesDec => (mir::Sse41Op::AesDec, 0, 0, Some(1), None),
            Ia32Op::AesEncLast => (mir::Sse41Op::AesEncLast, 0, 0, Some(1), None),
            Ia32Op::AesDecLast => (mir::Sse41Op::AesDecLast, 0, 0, Some(1), None),
            Ia32Op::AesImc => (mir::Sse41Op::AesImc, 0, 0, None, None),
            Ia32Op::AesKeyGenAssist => (mir::Sse41Op::AesKeyGenAssist, self.sse41_imm(&args[1]), 0, None, None),
            _ => unreachable!("sse41 ia32 operation routed to the wrong family"),
        };
        let vec_ty = lower_ty(fe_ty, self.sema, self.interner);
        let lhs = self.expr_value(module, func, frame, funcs, externs, globals, &args[lhs_idx]);
        let rhs = rhs_idx.map(|i| self.expr_value(module, func, frame, funcs, externs, globals, &args[i]));
        let aux = aux_idx.map(|i| self.expr_value(module, func, frame, funcs, externs, globals, &args[i]));
        self.emit(func, frame, mir::InstKind::Sse41 { op: sop, lhs, rhs, aux, imm }, vec_ty)
    }

    /// `vec_ext_*` (one constant-indexed lane out) and `vec_set_*`
    /// (one lane replaced), over the staged operand.
    #[allow(clippy::too_many_arguments)]
    fn lower_ia32_sse41_lane(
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
        use fe::check::Ia32Op;
        let (elem_mir, elem_fe, mask): (mir::Ty, fe::parse::Ty, u32) = match op {
            Ia32Op::VecExtV16Qi | Ia32Op::VecSetV16Qi => (mir::Ty::int(8), fe::parse::Ty::Char, 15),
            Ia32Op::VecExtV4Sf => (mir::Ty::Float(mir::FloatKind::F32), fe::parse::Ty::Float, 3),
            Ia32Op::VecExtV2Di | Ia32Op::VecSetV2Di => (mir::Ty::int(64), fe::parse::Ty::LongLong, 1),
            Ia32Op::VecSetV4Si => (mir::Ty::int(32), fe::parse::Ty::Int, 3),
            _ => unreachable!("lane ia32 operation routed to the wrong family"),
        };
        let idx_expr = if matches!(op, Ia32Op::VecExtV16Qi | Ia32Op::VecExtV4Sf | Ia32Op::VecExtV2Di) {
            &args[1]
        } else {
            &args[2]
        };
        let lane = match fe::eval::eval_const(idx_expr, self.sema, self.interner) {
            Some(fe::eval::Value::Int(n)) => (n as u64 & u64::from(mask)) as u32,
            _ => panic!("vec lane index must be a constant"),
        };
        let v = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
        if matches!(op, Ia32Op::VecExtV16Qi | Ia32Op::VecExtV4Sf | Ia32Op::VecExtV2Di) {
            let r = self.emit(func, frame, mir::InstKind::ExtractLane { vec: v, lane: lane as u8 }, elem_mir);
            self.convert(func, frame, r, &elem_fe, fe_ty)
        } else {
            let scalar = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
            let (_, slot, _) = self.vec_stage(func, frame, v, &args[0].ty);
            self.vec128_store_lane(func, frame, slot, lane, scalar, &elem_mir);
            let vec_ty = lower_ty(fe_ty, self.sema, self.interner);
            let r = self.load(func, frame, slot, vec_ty, false);
            self.convert(func, frame, r, &args[0].ty, fe_ty)
        }
    }

    /// The `pcmpistr`/`pcmpestr` family as one MIR op: the
    /// explicit-length forms pack their counts into a `<2 x i64>`
    /// aux operand (the hardware's length registers); the
    /// implicit forms leave it out. Backends select the real
    /// string-compare instructions or expand the SDM algorithm.
    #[allow(clippy::too_many_arguments)]
    fn lower_ia32_pcmp_str(
        &self,
        module: &mut mir::ModuleBuilder,
        func: &mut mir::Function,
        frame: &mut Frame,
        funcs: &HashMap<fe::sema::DeclId, mir::Func>,
        externs: &HashMap<fe::sema::DeclId, mir::Extern>,
        globals: &HashMap<fe::sema::DeclId, mir::Global>,
        flag: fe::check::PcmpFlagSel,
        args: &[fe::check::CheckedExpr],
        fe_ty: &fe::parse::Ty,
    ) -> mir::Value {
        use fe::check::PcmpFlagSel;
        let estr = args.len() == 5;
        let m_form = matches!(fe_ty, fe::parse::Ty::Vector { .. });
        let flag_u8 = match flag {
            PcmpFlagSel::Index => 0,
            PcmpFlagSel::All => 1,
            PcmpFlagSel::Carry => 2,
            PcmpFlagSel::Overflow => 3,
            PcmpFlagSel::Sign => 4,
            PcmpFlagSel::Zero => 5,
        };
        let sop = mir::Sse41Op::PcmpStr { estr, m_form, flag: flag_u8 };
        let imm = self.sse41_imm(&args[args.len() - 1]);
        let lhs = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
        let rhs = self.expr_value(module, func, frame, funcs, externs, globals, if estr { &args[2] } else { &args[1] });
        let aux = if estr {
            let la = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
            let lb = self.expr_value(module, func, frame, funcs, externs, globals, &args[3]);
            let la = self.convert(func, frame, la, &args[1].ty, &fe::parse::Ty::LongLong);
            let lb = self.convert(func, frame, lb, &args[3].ty, &fe::parse::Ty::LongLong);
            let ty = mir::Ty::Vector {
                elem: Box::new(mir::Ty::int(64)),
                lanes: 2,
            };
            let slot = self.alloca(func, frame, ty.clone());
            self.vec128_store_lane(func, frame, slot, 0, la, &mir::Ty::int(64));
            self.vec128_store_lane(func, frame, slot, 1, lb, &mir::Ty::int(64));
            Some(self.load(func, frame, slot, ty, false))
        } else {
            None
        };
        let vec_ty = lower_ty(fe_ty, self.sema, self.interner);
        self.emit(
            func,
            frame,
            mir::InstKind::Sse41 {
                op: sop,
                lhs,
                rhs: Some(rhs),
                aux,
                imm,
            },
            vec_ty,
        )
    }
}
