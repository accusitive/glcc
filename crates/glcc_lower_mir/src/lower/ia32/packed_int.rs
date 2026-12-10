//! SSE2 128-bit integer lanes, byte shifts, and vector moves.

use super::super::*;
use super::helpers::asm_operand;

impl<'s, 'i> Lowerer<'s, 'i> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_ia32_packed_int(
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
        // The packed SSE2 forms with a dedicated MIR op: x86
        // backends instruction-select them to the real opcode;
        // bit-pun (MMX-class) shapes keep the lane expansions below.
        {
            let vec_ty = lower_ty(fe_ty, self.sema, self.interner);
            if matches!(vec_ty, mir::Ty::Vector { .. }) {
                let mapped: Option<(mir::PackedIntOp, u32, bool)> = match op {
                    fe::check::Ia32Op::Vec128Sat { add, unsigned } => Some((
                        if *add {
                            mir::PackedIntOp::SatAdd { unsigned: *unsigned }
                        } else {
                            mir::PackedIntOp::SatSub { unsigned: *unsigned }
                        },
                        0,
                        true,
                    )),
                    fe::check::Ia32Op::Vec128MinMax { min, signed } => Some((mir::PackedIntOp::MinMax { min: *min, signed: *signed }, 0, true)),
                    fe::check::Ia32Op::Vec128Avg => Some((mir::PackedIntOp::Avg, 0, true)),
                    fe::check::Ia32Op::Vec128Pack { kind } => {
                        use fe::check::Vec128PackKind;
                        let kind = match kind {
                            Vec128PackKind::SignedByte => mir::PackedPackKind::SignedByte,
                            Vec128PackKind::SignedWord => mir::PackedPackKind::SignedWord,
                            Vec128PackKind::UnsignedByte => mir::PackedPackKind::UnsignedByte,
                            Vec128PackKind::UnsignedWord => mir::PackedPackKind::UnsignedWord,
                        };
                        Some((mir::PackedIntOp::Pack { kind }, 0, true))
                    }
                    fe::check::Ia32Op::Vec128Mul { high } => Some((mir::PackedIntOp::MulHi { signed: *high }, 0, true)),
                    fe::check::Ia32Op::Vec128Madd => Some((mir::PackedIntOp::Madd, 0, true)),
                    fe::check::Ia32Op::Vec128MullDq => Some((mir::PackedIntOp::MulLoDq, 0, true)),
                    fe::check::Ia32Op::Vec128MulDq => Some((mir::PackedIntOp::MulDq, 0, true)),
                    fe::check::Ia32Op::Vec128Sad => Some((mir::PackedIntOp::Sad, 0, true)),
                    fe::check::Ia32Op::Vec128Unpck { high } => Some((mir::PackedIntOp::Unpck { high: *high }, 0, true)),
                    fe::check::Ia32Op::Vec128Shuf { mode } => {
                        use fe::check::Vec128ShufMode;
                        let mode = match mode {
                            Vec128ShufMode::D => mir::PackedShufMode::D,
                            Vec128ShufMode::LowW => mir::PackedShufMode::LowW,
                            Vec128ShufMode::HighW => mir::PackedShufMode::HighW,
                        };
                        let imm = match fe::eval::eval_const(&args[1], self.sema, self.interner) {
                            Some(fe::eval::Value::Int(n)) => n as u32,
                            _ => panic!("pshuf selector must be a constant"),
                        };
                        Some((mir::PackedIntOp::Shuf { mode }, imm, false))
                    }
                    fe::check::Ia32Op::VecByteShift { left, bits } => {
                        let imm = match fe::eval::eval_const(&args[1], self.sema, self.interner) {
                            Some(fe::eval::Value::Int(n)) => {
                                let bytes = if *bits { n / 8 } else { n };
                                (bytes as u64).min(16) as u32
                            }
                            _ => panic!("byte shift count must be a constant"),
                        };
                        Some((mir::PackedIntOp::ByteShift { left: *left }, imm, false))
                    }
                    _ => None,
                };
                if let Some((pop, imm, has_rhs)) = mapped {
                    let lhs = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                    let rhs = if has_rhs {
                        Some(self.expr_value(module, func, frame, funcs, externs, globals, &args[1]))
                    } else {
                        None
                    };
                    return self.emit(func, frame, mir::InstKind::PackedInt { op: pop, lhs, rhs, imm }, vec_ty);
                }
            }
        }
        match op {
            // ---- SSE2: the 128-bit integer lanes ----
            // Plain lane arithmetic: MIR's shape-generic integer ops
            // over the first-class vectors; `pandn128` inverts the
            // first operand per lane.
            fe::check::Ia32Op::Vec128Bin { op } => {
                use fe::check::Vec128BinOp;
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let b = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let vec_ty = lower_ty(fe_ty, self.sema, self.interner);
                if matches!(op, Vec128BinOp::AndN) {
                    let r = self.vec128_bin_map(func, frame, a, b, false, fe_ty, &mut |func, frame, x, y| {
                        let ones = self.iconst(func, 64, -1);
                        let not_x = self.emit(func, frame, mir::InstKind::Xor(x, ones), mir::Ty::int(64));
                        self.emit(func, frame, mir::InstKind::And(not_x, y), mir::Ty::int(64))
                    });
                    return self.convert(func, frame, r, &args[0].ty, fe_ty);
                }
                let kind = match op {
                    Vec128BinOp::Add => mir::InstKind::Add(a, b),
                    Vec128BinOp::Sub => mir::InstKind::Sub(a, b),
                    Vec128BinOp::And => mir::InstKind::And(a, b),
                    Vec128BinOp::Or => mir::InstKind::Or(a, b),
                    Vec128BinOp::Xor => mir::InstKind::Xor(a, b),
                    Vec128BinOp::AndN => unreachable!("handled above"),
                };
                let r = self.emit(func, frame, kind, vec_ty);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            // Saturating add/sub: lanes compute in 64 bits and clamp
            // to the narrower lane's range before truncating back.
            fe::check::Ia32Op::Vec128Sat { add, unsigned } => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let b = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let shape = self.vector_shape(&args[0].ty);
                let bits = (shape.bytes * 8 / u64::from(shape.lanes)) as u32;
                let (add, unsigned) = (*add, *unsigned);
                let r = self.vec128_bin_map(func, frame, a, b, !unsigned, fe_ty, &mut |func, frame, x, y| {
                    let kind = if add { mir::InstKind::Add(x, y) } else { mir::InstKind::Sub(x, y) };
                    let v = self.emit(func, frame, kind, mir::Ty::int(64));
                    self.lane_clamp(func, frame, v, bits, !unsigned)
                });
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            // Lane shifts: per lane in 64 bits, like the rest of the
            // integer lanes. (Hardware zeroes lanes shifted past their
            // width and takes the vector-count form's count from its
            // low 64 bits; the counts ride per lane unmasked here.)
            fe::check::Ia32Op::Vec128Shift { dir, imm } => {
                let v = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let count = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let (vec_ty, elem, lanes) = self.vec128_result(fe_ty);
                let (v, v_slot, v_class) = self.vec_stage(func, frame, v, fe_ty);
                let (count, c_slot, c_class) = self.vec_stage(func, frame, count, &args[1].ty);
                let signed = matches!(dir, fe::check::Vec128ShiftDir::Ar);
                let slot = self.alloca(func, frame, vec_ty);
                for lane in 0..lanes {
                    let x = self.vec_lane(func, frame, v, v_slot, v_class, lane, &elem);
                    let x = self.lane_widen(func, frame, x, signed);
                    let c = if *imm {
                        self.convert(func, frame, count, &args[1].ty, &fe::parse::Ty::LongLong)
                    } else {
                        self.vec_lane(func, frame, count, c_slot, c_class, lane, &elem)
                    };
                    let kind = match dir {
                        fe::check::Vec128ShiftDir::Ll => mir::InstKind::Shl(x, c),
                        fe::check::Vec128ShiftDir::Lr => mir::InstKind::LShr(x, c),
                        fe::check::Vec128ShiftDir::Ar => mir::InstKind::AShr(x, c),
                    };
                    let r = self.emit(func, frame, kind, mir::Ty::int(64));
                    self.vec128_store_lane(func, frame, slot, lane, r, &elem);
                }
                self.load(func, frame, slot, lower_ty(fe_ty, self.sema, self.interner), false)
            }
            // Lane compare masks: MIR's vector Icmp yields the 0/-1
            // mask directly.
            fe::check::Ia32Op::Vec128Cmp { eq } => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let b = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let pred = if *eq { mir::IcmpPred::Eq } else { mir::IcmpPred::Sgt };
                let vec_ty = lower_ty(fe_ty, self.sema, self.interner);
                let mask = self.emit(func, frame, mir::InstKind::Icmp { pred, lhs: a, rhs: b }, vec_ty);
                self.convert(func, frame, mask, &args[0].ty, fe_ty)
            }
            fe::check::Ia32Op::Vec128MinMax { min, signed } => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let b = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let (min, signed) = (*min, *signed);
                let r = self.vec128_bin_map(func, frame, a, b, signed, fe_ty, &mut |func, frame, x, y| {
                    let pred = match (min, signed) {
                        (true, true) => mir::IcmpPred::Slt,
                        (true, false) => mir::IcmpPred::Ult,
                        (false, true) => mir::IcmpPred::Sgt,
                        (false, false) => mir::IcmpPred::Ugt,
                    };
                    let test = self.emit(func, frame, mir::InstKind::Icmp { pred, lhs: x, rhs: y }, mir::Ty::Bool);
                    self.emit(
                        func,
                        frame,
                        mir::InstKind::Select {
                            cond: test,
                            then_val: x,
                            else_val: y,
                        },
                        mir::Ty::int(64),
                    )
                });
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            // Unsigned rounding average: `(a + b + 1) >> 1` per lane.
            fe::check::Ia32Op::Vec128Avg => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let b = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let r = self.vec128_bin_map(func, frame, a, b, false, fe_ty, &mut |func, frame, x, y| {
                    let one = self.iconst(func, 64, 1);
                    let sum = self.emit(func, frame, mir::InstKind::Add(x, y), mir::Ty::int(64));
                    let sum = self.emit(func, frame, mir::InstKind::Add(sum, one), mir::Ty::int(64));
                    let sh = self.iconst(func, 64, 1);
                    self.emit(func, frame, mir::InstKind::LShr(sum, sh), mir::Ty::int(64))
                });
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            // Packs: the operands' lanes clamp to the narrower range
            // and truncate into the result's low and high halves.
            fe::check::Ia32Op::Vec128Pack { kind } => {
                use fe::check::Vec128PackKind;
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let b = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let in_elem = self.vector_shape(&args[0].ty).elem_mir;
                let (vec_ty, elem, lanes) = self.vec128_result(fe_ty);
                let (bits, signed) = match kind {
                    Vec128PackKind::SignedByte => (8, true),
                    Vec128PackKind::SignedWord => (16, true),
                    Vec128PackKind::UnsignedByte => (8, false),
                    Vec128PackKind::UnsignedWord => (16, false),
                };
                let slot = self.alloca(func, frame, vec_ty);
                let half = lanes / 2;
                for (src, base) in [(a, 0), (b, half)] {
                    for i in 0..half {
                        let x = self.emit(func, frame, mir::InstKind::ExtractLane { vec: src, lane: i as u8 }, in_elem.clone());
                        let x = self.lane_widen(func, frame, x, true);
                        let x = self.lane_clamp(func, frame, x, bits, signed);
                        self.vec128_store_lane(func, frame, slot, base + i, x, &elem);
                    }
                }
                let r = self.load(func, frame, slot, lower_ty(fe_ty, self.sema, self.interner), false);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            // `pmulhw`/`pmulhuw`: the high half of each 16-bit
            // product.
            fe::check::Ia32Op::Vec128Mul { high } => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let b = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let high = *high;
                let r = self.vec128_bin_map(func, frame, a, b, high, fe_ty, &mut |func, frame, x, y| {
                    let p = self.emit(func, frame, mir::InstKind::Mul(x, y), mir::Ty::int(64));
                    let sh = self.iconst(func, 64, 16);
                    let kind = if high { mir::InstKind::AShr(p, sh) } else { mir::InstKind::LShr(p, sh) };
                    self.emit(func, frame, kind, mir::Ty::int(64))
                });
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            // `pmaddwd128`: each pair's two 16-bit products sum into a
            // 32-bit lane.
            fe::check::Ia32Op::Vec128Madd => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let b = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let (vec_ty, elem, lanes) = self.vec128_result(fe_ty);
                let word = mir::Ty::int(16);
                let slot = self.alloca(func, frame, vec_ty);
                for i in 0..lanes {
                    let a0 = self.emit(func, frame, mir::InstKind::ExtractLane { vec: a, lane: (2 * i) as u8 }, word.clone());
                    let a1 = self.emit(func, frame, mir::InstKind::ExtractLane { vec: a, lane: (2 * i + 1) as u8 }, word.clone());
                    let b0 = self.emit(func, frame, mir::InstKind::ExtractLane { vec: b, lane: (2 * i) as u8 }, word.clone());
                    let b1 = self.emit(func, frame, mir::InstKind::ExtractLane { vec: b, lane: (2 * i + 1) as u8 }, word.clone());
                    let a0 = self.lane_widen(func, frame, a0, true);
                    let a1 = self.lane_widen(func, frame, a1, true);
                    let b0 = self.lane_widen(func, frame, b0, true);
                    let b1 = self.lane_widen(func, frame, b1, true);
                    let p0 = self.emit(func, frame, mir::InstKind::Mul(a0, b0), mir::Ty::int(64));
                    let p1 = self.emit(func, frame, mir::InstKind::Mul(a1, b1), mir::Ty::int(64));
                    let s = self.emit(func, frame, mir::InstKind::Add(p0, p1), mir::Ty::int(64));
                    self.vec128_store_lane(func, frame, slot, i, s, &elem);
                }
                let r = self.load(func, frame, slot, lower_ty(fe_ty, self.sema, self.interner), false);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            // `pmuludq128`: the even dwords (lanes 0 and 2) multiply
            // into the two 64-bit result lanes.
            fe::check::Ia32Op::Vec128MullDq => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let b = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let (vec_ty, elem, lanes) = self.vec128_result(fe_ty);
                let dword = mir::Ty::int(32);
                let slot = self.alloca(func, frame, vec_ty);
                for i in 0..lanes {
                    let x = self.emit(func, frame, mir::InstKind::ExtractLane { vec: a, lane: (2 * i) as u8 }, dword.clone());
                    let y = self.emit(func, frame, mir::InstKind::ExtractLane { vec: b, lane: (2 * i) as u8 }, dword.clone());
                    let x = self.lane_widen(func, frame, x, false);
                    let y = self.lane_widen(func, frame, y, false);
                    let p = self.emit(func, frame, mir::InstKind::Mul(x, y), mir::Ty::int(64));
                    let idx = self.iconst(func, 64, i128::from(i));
                    let addr = self.scaled_index_addr(func, frame, slot, idx, &fe::parse::Ty::LongLong, elem.size_bytes(), elem.clone()).0;
                    self.store(func, frame, addr, p, false);
                }
                let r = self.load(func, frame, slot, lower_ty(fe_ty, self.sema, self.interner), false);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            // `pmuldq128`: like `pmuludq128` over signed dwords.
            fe::check::Ia32Op::Vec128MulDq => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let b = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let (vec_ty, elem, lanes) = self.vec128_result(fe_ty);
                let dword = mir::Ty::int(32);
                let slot = self.alloca(func, frame, vec_ty);
                for i in 0..lanes {
                    let x = self.emit(func, frame, mir::InstKind::ExtractLane { vec: a, lane: (2 * i) as u8 }, dword.clone());
                    let y = self.emit(func, frame, mir::InstKind::ExtractLane { vec: b, lane: (2 * i) as u8 }, dword.clone());
                    let x = self.lane_widen(func, frame, x, true);
                    let y = self.lane_widen(func, frame, y, true);
                    let p = self.emit(func, frame, mir::InstKind::Mul(x, y), mir::Ty::int(64));
                    let idx = self.iconst(func, 64, i128::from(i));
                    let addr = self.scaled_index_addr(func, frame, slot, idx, &fe::parse::Ty::LongLong, elem.size_bytes(), elem.clone()).0;
                    self.store(func, frame, addr, p, false);
                }
                let r = self.load(func, frame, slot, lower_ty(fe_ty, self.sema, self.interner), false);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            // `psadbw128`: the absolute byte differences of each
            // 8-byte block sum into the block's low 16 bits (the sum
            // stays under 2^16, so the upper bytes are zero).
            fe::check::Ia32Op::Vec128Sad => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let b = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let (vec_ty, elem, lanes) = self.vec128_result(fe_ty);
                let byte = mir::Ty::int(8);
                let slot = self.alloca(func, frame, vec_ty);
                for g in 0..lanes as u8 {
                    let mut sum = self.iconst(func, 64, 0);
                    for i in 0..8u8 {
                        let x = self.emit(func, frame, mir::InstKind::ExtractLane { vec: a, lane: 8 * g + i }, byte.clone());
                        let y = self.emit(func, frame, mir::InstKind::ExtractLane { vec: b, lane: 8 * g + i }, byte.clone());
                        let x = self.lane_widen(func, frame, x, false);
                        let y = self.lane_widen(func, frame, y, false);
                        let ge = self.emit(
                            func,
                            frame,
                            mir::InstKind::Icmp {
                                pred: mir::IcmpPred::Uge,
                                lhs: x,
                                rhs: y,
                            },
                            mir::Ty::Bool,
                        );
                        let d1 = self.emit(func, frame, mir::InstKind::Sub(x, y), mir::Ty::int(64));
                        let d2 = self.emit(func, frame, mir::InstKind::Sub(y, x), mir::Ty::int(64));
                        let d = self.emit(
                            func,
                            frame,
                            mir::InstKind::Select {
                                cond: ge,
                                then_val: d1,
                                else_val: d2,
                            },
                            mir::Ty::int(64),
                        );
                        sum = self.emit(func, frame, mir::InstKind::Add(sum, d), mir::Ty::int(64));
                    }
                    let idx = self.iconst(func, 64, i128::from(g));
                    let addr = self.scaled_index_addr(func, frame, slot, idx, &fe::parse::Ty::LongLong, elem.size_bytes(), elem.clone()).0;
                    self.store(func, frame, addr, sum, false);
                }
                let r = self.load(func, frame, slot, lower_ty(fe_ty, self.sema, self.interner), false);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            // `punpck{h,l}*`: the interleave of one operand's half
            // with the other's.
            fe::check::Ia32Op::Vec128Unpck { high } => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let b = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let (vec_ty, elem, lanes) = self.vec128_result(fe_ty);
                let slot = self.alloca(func, frame, vec_ty);
                let half = lanes / 2;
                let base = if *high { half } else { 0 };
                for i in 0..half {
                    let x = self.emit(func, frame, mir::InstKind::ExtractLane { vec: a, lane: (base + i) as u8 }, elem.clone());
                    let idx = self.iconst(func, 64, i128::from(2 * i));
                    let addr = self.scaled_index_addr(func, frame, slot, idx, &fe::parse::Ty::LongLong, elem.size_bytes(), elem.clone()).0;
                    self.store(func, frame, addr, x, false);
                    let y = self.emit(func, frame, mir::InstKind::ExtractLane { vec: b, lane: (base + i) as u8 }, elem.clone());
                    let idx = self.iconst(func, 64, i128::from(2 * i + 1));
                    let addr = self.scaled_index_addr(func, frame, slot, idx, &fe::parse::Ty::LongLong, elem.size_bytes(), elem.clone()).0;
                    self.store(func, frame, addr, y, false);
                }
                let r = self.load(func, frame, slot, lower_ty(fe_ty, self.sema, self.interner), false);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            // `pshufd`/`pshuflw`/`pshufhw`: the two-bit selectors
            // index the dwords or the low/high words; the untouched
            // half passes through.
            fe::check::Ia32Op::Vec128Shuf { mode } => {
                use fe::check::Vec128ShufMode;
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let imm = match fe::eval::eval_const(&args[1], self.sema, self.interner) {
                    Some(fe::eval::Value::Int(n)) => n as u64,
                    _ => panic!("pshuf selector must be a constant"),
                };
                let (vec_ty, elem, lanes) = self.vec128_result(fe_ty);
                let slot = self.alloca(func, frame, vec_ty);
                let src_lane = |lane: u32| -> u8 {
                    match mode {
                        Vec128ShufMode::D => ((imm >> (lane * 2)) & 3) as u8,
                        Vec128ShufMode::LowW => {
                            if lane < 4 {
                                ((imm >> (lane * 2)) & 3) as u8
                            } else {
                                lane as u8
                            }
                        }
                        Vec128ShufMode::HighW => {
                            if lane < 4 {
                                lane as u8
                            } else {
                                4 + ((imm >> ((lane - 4) * 2)) & 3) as u8
                            }
                        }
                    }
                };
                for lane in 0..lanes {
                    let x = self.emit(func, frame, mir::InstKind::ExtractLane { vec: a, lane: src_lane(lane) }, elem.clone());
                    let idx = self.iconst(func, 64, i128::from(lane));
                    let addr = self.scaled_index_addr(func, frame, slot, idx, &fe::parse::Ty::LongLong, elem.size_bytes(), elem.clone()).0;
                    self.store(func, frame, addr, x, false);
                }
                let r = self.load(func, frame, slot, lower_ty(fe_ty, self.sema, self.interner), false);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            // One dword lane by constant index.
            fe::check::Ia32Op::VecExtV4Si => {
                let v = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let imm = match fe::eval::eval_const(&args[1], self.sema, self.interner) {
                    Some(fe::eval::Value::Int(n)) => (n as u64 & 3) as u8,
                    _ => panic!("vec_ext_v4si index must be a constant"),
                };
                let r = self.emit(func, frame, mir::InstKind::ExtractLane { vec: v, lane: imm }, mir::Ty::int(32));
                self.convert(func, frame, r, &fe::parse::Ty::Int, fe_ty)
            }
            // Clang `__builtin_elementwise_sqrt`: the square root of
            // every lane (or of the scalar).
            fe::check::Ia32Op::Vec128Sqrt => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                if fe::check::is_vector(&args[0].ty) {
                    let (vec_ty, elem, lanes) = self.vec128_result(fe_ty);
                    let (a, a_slot, a_class) = self.vec_stage(func, frame, a, fe_ty);
                    let slot = self.alloca(func, frame, vec_ty);
                    for lane in 0..lanes {
                        let x = self.vec_lane(func, frame, a, a_slot, a_class, lane, &elem);
                        let sq = self.emit(func, frame, mir::InstKind::Sqrt(x), elem.clone());
                        let idx = self.iconst(func, 64, i128::from(lane));
                        let addr = self.scaled_index_addr(func, frame, slot, idx, &fe::parse::Ty::LongLong, elem.size_bytes(), elem.clone()).0;
                        self.store(func, frame, addr, sq, false);
                    }
                    self.load(func, frame, slot, lower_ty(fe_ty, self.sema, self.interner), false)
                } else {
                    let elem = lower_ty(fe_ty, self.sema, self.interner);
                    self.emit(func, frame, mir::InstKind::Sqrt(a), elem)
                }
            }
            // Clang `__builtin_convertvector`: the element-wise
            // conversion to the target vector type. Source lanes read
            // at the source element's width, results store at the
            // destination's.
            fe::check::Ia32Op::ConvertVector => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let src_shape = self.vector_shape(&args[0].ty);
                let dst_elem_fe = self.vector_shape(fe_ty).elem_fe;
                let (vec_ty, elem, lanes) = self.vec128_result(fe_ty);
                let (a, a_slot, a_class) = self.vec_stage(func, frame, a, &args[0].ty);
                let slot = self.alloca(func, frame, vec_ty);
                for lane in 0..lanes {
                    let x = self.vec_lane(func, frame, a, a_slot, a_class, lane, &src_shape.elem_mir);
                    let c = self.convert(func, frame, x, &src_shape.elem_fe, &dst_elem_fe);
                    let idx = self.iconst(func, 64, i128::from(lane));
                    let addr = self.scaled_index_addr(func, frame, slot, idx, &fe::parse::Ty::LongLong, elem.size_bytes(), elem.clone()).0;
                    self.store(func, frame, addr, c, false);
                }
                self.load(func, frame, slot, lower_ty(fe_ty, self.sema, self.interner), false)
            }
            // Clang `__builtin_nontemporal_store`: an ordinary store,
            // the hint dropped.
            fe::check::Ia32Op::NtStore => {
                let v = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let p = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let slot = self.alloca(func, frame, lower_ty(&args[0].ty, self.sema, self.interner));
                self.store(func, frame, slot, v, false);
                let img = self.load(func, frame, slot, lower_ty(&args[0].ty, self.sema, self.interner), false);
                self.store(func, frame, p, img, false);

                self.undef_value(func, mir::Ty::Void)
            }
            // An undefined vector.
            fe::check::Ia32Op::Undef => self.undef_value(func, lower_ty(fe_ty, self.sema, self.interner)),
            // The whole 128-bit register shifted by whole bytes,
            // zero-filled (the `slli`/`srli_si128` semantics).
            fe::check::Ia32Op::VecByteShift { left, bits } => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let imm = match fe::eval::eval_const(&args[1], self.sema, self.interner) {
                    Some(fe::eval::Value::Int(n)) => {
                        let bytes = if *bits { n / 8 } else { n };
                        (bytes as u64).min(16)
                    }
                    _ => panic!("byte shift count must be a constant"),
                };
                let (vec_ty, elem, lanes) = self.vec128_result(fe_ty);
                let (a, a_slot, a_class) = self.vec_stage(func, frame, a, fe_ty);
                let slot = self.alloca(func, frame, vec_ty);
                for lane in 0..lanes {
                    let src = if *left {
                        lane.checked_sub(imm as u32)
                    } else {
                        lane.checked_add(imm as u32).filter(|s| *s < lanes)
                    };
                    let val = match src {
                        Some(s) => {
                            let x = self.vec_lane(func, frame, a, a_slot, a_class, s, &elem);
                            self.lane_widen(func, frame, x, false)
                        }
                        None => self.iconst(func, 64, 0),
                    };
                    self.vec128_store_lane(func, frame, slot, lane, val, &elem);
                }
                self.load(func, frame, slot, lower_ty(fe_ty, self.sema, self.interner), false)
            }
            // The 16 byte sign bits.
            fe::check::Ia32Op::Pmovmskb128 => {
                let v = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let vec_ty = lower_ty(&args[0].ty, self.sema, self.interner);
                let slot = self.alloca(func, frame, vec_ty);
                self.store(func, frame, slot, v, false);
                let out = self.asm_result_in_rax_with_clobbers(
                    func,
                    frame,
                    "movdqu %1, %%xmm0\n\tpmovmskb %%xmm0, %%eax",
                    vec![],
                    vec![asm_operand(slot, "m", mir::Ty::int(128))],
                    &["xmm0"],
                );
                self.convert(func, frame, out, &fe::parse::Ty::LongLong, fe_ty)
            }
            // `movq`: the low qword passes through, the high qword
            // zeroes.
            fe::check::Ia32Op::Movq128 => {
                let v = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let (vec_ty, elem, _) = self.vec128_result(fe_ty);
                let in_slot = self.alloca(func, frame, lower_ty(&args[0].ty, self.sema, self.interner));
                self.store(func, frame, in_slot, v, false);
                let lo = self.load(func, frame, in_slot, mir::Ty::int(64), false);
                let out_slot = self.alloca(func, frame, vec_ty);
                let zero = self.iconst(func, 128, 0);
                self.store(func, frame, out_slot, zero, false);
                let idx = self.iconst(func, 64, 0);
                let addr = self.scaled_index_addr(func, frame, out_slot, idx, &fe::parse::Ty::LongLong, elem.size_bytes(), elem).0;
                self.store(func, frame, addr, lo, false);
                let r = self.load(func, frame, out_slot, lower_ty(fe_ty, self.sema, self.interner), false);
                self.convert(func, frame, r, &args[0].ty, fe_ty)
            }
            // Non-temporal stores: ordinary MIR stores, the hint
            // dropped.
            fe::check::Ia32Op::MovNt { bytes } => {
                let p = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let v = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let bits = u32::from(*bytes) * 8;
                let slot = self.alloca(func, frame, lower_ty(&args[1].ty, self.sema, self.interner));
                self.store(func, frame, slot, v, false);
                let img = self.load(func, frame, slot, mir::Ty::int(bits), false);
                self.store(func, frame, p, img, false);

                self.undef_value(func, mir::Ty::Void)
            }
            // `maskmovdqu`/`maskmovq`: the mask-selected bytes of the
            // first operand go to `[rdi]`; the instruction's AT&T form
            // takes the mask first, then the data.
            fe::check::Ia32Op::MaskMov => {
                let a = self.expr_value(module, func, frame, funcs, externs, globals, &args[0]);
                let m = self.expr_value(module, func, frame, funcs, externs, globals, &args[1]);
                let p = self.expr_value(module, func, frame, funcs, externs, globals, &args[2]);
                let xmm = lower_ty(&args[0].ty, self.sema, self.interner).size_bytes() == 16;
                let (mov, insn, vec_ty) = if xmm {
                    ("movdqu", "maskmovdqu", mir::Ty::int(128))
                } else {
                    ("movq", "maskmovq", mir::Ty::int(64))
                };
                let mask_ty = vec_ty.clone();
                let a_slot = self.alloca(func, frame, lower_ty(&args[0].ty, self.sema, self.interner));
                self.store(func, frame, a_slot, a, false);
                let m_slot = self.alloca(func, frame, lower_ty(&args[1].ty, self.sema, self.interner));
                self.store(func, frame, m_slot, m, false);
                self.asm_with_clobbers(
                    func,
                    frame,
                    &format!("{mov} %0, %%xmm0\n\t{mov} %1, %%xmm1\n\tmovq %2, %%rdi\n\t{insn} %%xmm1, %%xmm0"),
                    0,
                    vec![
                        asm_operand(a_slot, "m", vec_ty),
                        asm_operand(m_slot, "m", mask_ty),
                        asm_operand(p, "r", mir::Ty::ptr(mir::Ty::Void)),
                    ],
                    &["xmm0", "xmm1"],
                    true,
                );

                self.undef_value(func, mir::Ty::Void)
            }
            _ => unreachable!("packed_int ia32 operation routed to the wrong family"),
        }
    }
}
