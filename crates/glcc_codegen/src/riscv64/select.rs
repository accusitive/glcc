use glcc_mir::{Const, Def, FloatKind, Function, Inst, InstKind, Ty, Value};

use crate::machine::{MInst, Operand, Reg, SymOperand, SymTarget, Width};
use crate::sel::{FuncSel, is_f64, result_dest, result_vreg, result_width, scalar_bits_of, single_operand, single_value, store_result, value_width};

use super::arith::{alu, bswap, count_zeros, divide, mulh, popcount, shift};
use super::call::call;
use super::cond::{cond_branch, emit_icmp_bool, pred_imm};
use super::float::fcmp_bool;
use super::helpers::check_no_quad;
use super::helpers::{canonicalize, canonicalize_vreg, float_width};
use super::mem::{addr, copy_bytes, gep, mem_intrinsic};
use super::tables::{Op, op_id};
use super::vaarg::{va_arg, va_start};

pub(super) fn inst_hook(sel: &mut FuncSel, mir: &Function, inst: Inst) -> bool {
    let kind = &mir.insts[inst].kind;
    match kind {
        // The slot is preassigned in `FuncSel::new`; the address is
        // rematerialized at each use by `value_vreg`.
        InstKind::Alloca { .. } => true,
        InstKind::GetElementPtr { .. } => {
            gep(sel, mir, inst);
            true
        }
        InstKind::FuncAddr { func } => {
            addr(sel, mir, inst, SymTarget::Func(*func));
            true
        }
        InstKind::ExternAddr { target } => {
            addr(sel, mir, inst, SymTarget::Extern(*target));
            true
        }
        InstKind::GlobalAddr { global } => {
            addr(sel, mir, inst, SymTarget::Global(*global));
            true
        }
        InstKind::Call { callee, args } => {
            call(sel, mir, inst, glcc_mir::InvokeCallee::Func(*callee), args, None);
            true
        }
        InstKind::CallExtern { target, args } => {
            call(sel, mir, inst, glcc_mir::InvokeCallee::Extern(*target), args, None);
            true
        }
        InstKind::CallIndirect { callee, args, sig } => {
            call(sel, mir, inst, glcc_mir::InvokeCallee::Indirect(*callee), args, Some(sig.clone()));
            true
        }
        InstKind::Icmp { pred, .. } => {
            if sel.is_fused(mir.insts[inst].result.expect("icmp has a result")) {
                return true;
            }
            let (dst, slot) = result_dest(sel, mir, inst);
            let b = emit_icmp_bool(sel, mir, inst, *pred);
            sel.emit(MInst::new(
                op_id(Op::MovRR),
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(b))],
            ));
            store_result(sel, slot, dst, Width::W8);
            true
        }
        InstKind::Select { .. } => {
            select(sel, mir, inst);
            true
        }
        InstKind::Udiv(..) | InstKind::Sdiv(..) | InstKind::Urem(..) | InstKind::Srem(..) => {
            divide(sel, mir, inst);
            true
        }
        InstKind::Umulh(..) | InstKind::Smulh(..) => {
            mulh(sel, mir, inst);
            true
        }
        InstKind::Trunc(_) => {
            let dst = result_vreg(sel, mir, inst);
            let src = single_operand(sel, mir, inst);
            sel.emit(MInst::new(
                op_id(Op::MovRR),
                result_width(mir, inst),
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src))],
            ));
            true
        }
        InstKind::Zext(_) => {
            let dst = result_vreg(sel, mir, inst);
            if sel.is_fused(single_value(mir, inst))
                && let Def::Inst(li) = mir.values[single_value(mir, inst)].def
                && let InstKind::Load { addr, .. } = mir.insts[li].kind
            {
                let src_bits = scalar_bits_of(mir, single_value(mir, inst));
                let width = match src_bits {
                    b if b <= 8 => Width::W8,
                    b if b <= 16 => Width::W16,
                    _ => Width::W32,
                };
                let mem = sel.mem_of(mir, addr);
                sel.emit(MInst::new(op_id(Op::Load), width, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(mem)]));
                return true;
            }
            let src = single_operand(sel, mir, inst);
            let src_bits = scalar_bits_of(mir, single_value(mir, inst));
            let cleaned = canonicalize_vreg(sel, src, src_bits, false);
            sel.emit(MInst::new(
                op_id(Op::MovRR),
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(cleaned))],
            ));
            true
        }
        InstKind::Sext(_) => {
            let dst = result_vreg(sel, mir, inst);
            // A fused load sign-extends in the addressing form
            // (`ldrsb`/`ldrsh`/`ldrsw`) at its access width.
            if sel.is_fused(single_value(mir, inst))
                && let Def::Inst(li) = mir.values[single_value(mir, inst)].def
                && let InstKind::Load { addr, .. } = mir.insts[li].kind
            {
                let src_bits = scalar_bits_of(mir, single_value(mir, inst));
                let width = match src_bits {
                    b if b <= 8 => Width::W8,
                    b if b <= 16 => Width::W16,
                    _ => Width::W32,
                };
                let mem = sel.mem_of(mir, addr);
                sel.emit(MInst::new(op_id(Op::LoadS), width, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(mem)]));
                return true;
            }
            let src = single_operand(sel, mir, inst);
            let src_ty = &mir.values[single_value(mir, inst)].ty;
            // A Bool is one bit: sign-extending true means all ones,
            // not `sxtb` of the 0/1 byte.
            if *src_ty == Ty::Bool {
                // Canonicalize the 0/1 byte first: `neg` reads the full
                // result width, and a bool's upper bits may be garbage.
                // The zero-extended value is a fresh vreg so `neg`'s
                // in-place def does not redefine it.
                let zero_ext = sel.alloc_vreg();
                sel.emit(MInst::new(
                    op_id(Op::Uxtb),
                    Width::W32,
                    smallvec::smallvec![Operand::Reg(Reg::V(zero_ext)), Operand::Reg(Reg::V(src))],
                ));
                sel.emit(MInst::new(
                    op_id(Op::Neg),
                    result_width(mir, inst),
                    smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(zero_ext))],
                ));
                return true;
            }
            let src_bits = scalar_bits_of(mir, single_value(mir, inst));
            let (op, width) = match src_bits {
                b if b <= 8 => (Op::Sxtb, Width::W64),
                b if b <= 16 => (Op::Sxth, Width::W64),
                b if b <= 32 => (Op::Sxtw, Width::W64),
                _ => (Op::MovRR, Width::W64),
            };
            sel.emit(MInst::new(op_id(op), width, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src))]));
            true
        }
        InstKind::PtrToInt(_) | InstKind::IntToPtr(_) | InstKind::Bitcast(_) => {
            // Aggregate operands have no register form (mirrors the
            // x86-64 arm): copy slot-to-slot, store a scalar source's
            // bits into the result slot, or load a scalar result out
            // of the source slot.
            {
                let res = mir.insts[inst].result.expect("cast has a result");
                let dst_ty = mir.values[res].ty.clone();
                let src_v0 = single_value(mir, inst);
                let src_ty = mir.values[src_v0].ty.clone();
                if dst_ty.is_aggregate() && src_ty.is_aggregate() && !crate::sel::is_wide_float(&src_ty) {
                    let align = glcc_mir::ty::ty_align(&dst_ty).max(1);
                    let slot = sel.ensure_slot(res, dst_ty.size_bytes().max(1) as u32, align as u32);
                    let dst_mem = crate::machine::MemOperand { base: Some(Reg::FI(slot)), index: None, scale: 0, disp: 0, sym: None };
                    let src_mem = sel.mem_of(mir, src_v0);
                    copy_bytes(sel, &dst_mem, &src_mem, dst_ty.size_bytes(), align);
                    return true;
                }
                if dst_ty.is_aggregate() && !crate::sel::is_wide_float(&src_ty) {
                    let align = glcc_mir::ty::ty_align(&dst_ty).max(1);
                    let slot = sel.ensure_slot(res, dst_ty.size_bytes().max(1) as u32, align as u32);
                    let dst_mem = crate::machine::MemOperand { base: Some(Reg::FI(slot)), index: None, scale: 0, disp: 0, sym: None };
                    let v = sel.value_vreg(mir, src_v0);
                    if matches!(src_ty, Ty::Float(_)) {
                        check_no_quad(&src_ty);
                        sel.emit(MInst::new(op_id(Op::FStore), float_width(mir, src_v0), smallvec::smallvec![Operand::Reg(Reg::V(v)), Operand::Mem(dst_mem)]));
                    } else {
                        sel.emit(MInst::new(op_id(Op::Store), value_width(&src_ty), smallvec::smallvec![Operand::Reg(Reg::V(v)), Operand::Mem(dst_mem)]));
                    }
                    return true;
                }
                if src_ty.is_aggregate() && !crate::sel::is_wide_float(&src_ty) && !crate::sel::is_wide_float(&dst_ty) {
                    let dst = result_vreg(sel, mir, inst);
                    let mem = sel.mem_of(mir, src_v0);
                    let (op, width) = match &dst_ty {
                        Ty::Float(FloatKind::F64) => (Op::FLoad, Width::W64),
                        Ty::Float(_) => (Op::FLoad, Width::W32),
                        _ => (Op::Load, value_width(&dst_ty)),
                    };
                    if matches!(dst_ty, Ty::Float(_)) {
                        check_no_quad(&dst_ty);
                    }
                    sel.emit(MInst::new(op_id(op), width, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(mem)]));
                    return true;
                }
            }
            let (dst, slot) = result_dest(sel, mir, inst);
            let src_v = single_value(mir, inst);
            let src = single_operand(sel, mir, inst);
            // Same-width integer/pointer casts were preassigned to the
            // source register: the identity needs no instruction.
            if dst == src && !matches!(mir.values[src_v].ty, glcc_mir::Ty::Float(_)) {
                return true;
            }
            let src_float = matches!(mir.values[src_v].ty, Ty::Float(_));
            let dst_float = matches!(mir.values[mir.insts[inst].result.expect("cast has a result")].ty, Ty::Float(_));
            let op = match (src_float, dst_float) {
                (false, false) => Op::MovRR,
                (true, false) => Op::VecToGpr,
                (false, true) => Op::GprToVec,
                (true, true) => Op::FMovRR,
            };
            let width = if src_float {
                float_width(mir, src_v)
            } else if dst_float {
                float_width(mir, mir.insts[inst].result.expect("cast has a result"))
            } else {
                Width::W64
            };
            sel.emit(MInst::new(op_id(op), width, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src))]));
            store_result(sel, slot, dst, width);
            true
        }
        InstKind::Memcpy { dst, src, len } => {
            mem_intrinsic(sel, mir, inst, "memcpy", &[*dst, *src], Some((*len as i64, 0)));
            true
        }
        InstKind::Memset { dst, byte, len } => {
            mem_intrinsic(sel, mir, inst, "memset", &[*dst], Some((*len as i64, *byte as i64)));
            true
        }
        // seqcst scalar load/store are plain moves; a full fence is dmb
        // ish. CAS is an `ldaxr`/`stlxr` loop in the encoder; RMW is a
        // CAS retry loop around the computed value.
        InstKind::AtomicLoad { addr } => {
            let dst = result_vreg(sel, mir, inst);
            if matches!(mir.values[mir.insts[inst].result.expect("load has a result")].ty, Ty::Float(_)) {
                panic!("glcc native backend: atomic float load is not yet supported");
            }
            let mem = sel.mem_of(mir, *addr);
            sel.emit(MInst::new(
                op_id(Op::Load),
                result_width(mir, inst),
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(mem)],
            ));
            true
        }
        InstKind::AtomicStore { addr, val } => {
            let ty = mir.values[*val].ty.clone();
            if matches!(ty, Ty::Float(_)) {
                panic!("glcc native backend: atomic float store is not yet supported");
            }
            let src = sel.value_vreg(mir, *val);
            let mem = sel.mem_of(mir, *addr);
            sel.emit(MInst::new(
                op_id(Op::Store),
                value_width(&ty),
                smallvec::smallvec![Operand::Reg(Reg::V(src)), Operand::Mem(mem)],
            ));
            true
        }
        InstKind::AtomicFence => {
            sel.emit(MInst::new(op_id(Op::Fence), Width::W64, smallvec::smallvec![]));
            true
        }
        InstKind::AtomicCas { addr, expected, replacement } => {
            let result = mir.insts[inst].result.expect("atomic cas has a result");
            let ty = mir.values[result].ty.clone();
            if matches!(ty, Ty::Float(_)) {
                panic!("glcc native backend: atomic float compare-and-swap is not yet supported");
            }
            if ty.is_aggregate() {
                panic!("glcc native backend: atomic compare-and-swap of an aggregate is not yet supported");
            }
            let width = value_width(&ty);
            let dst = result_vreg(sel, mir, inst);
            // Narrow compares read whole W registers: zero-extend the
            // expected and replacement values to match the zero-
            // extending `ldaxr`.
            let expected = canonicalize(sel, mir, *expected, false);
            let replacement = canonicalize(sel, mir, *replacement, false);
            let bits = scalar_bits_of(mir, result);
            if bits < 32 {
                // Subword CAS via an aligned-word CAS loop.
                let (aligned, shift, mask) = narrow_parts(sel, mir, *addr, bits);
                let mem = narrow_mem(aligned);
                let first_word = sel.alloc_vreg();
                sel.emit(MInst::new(
                    op_id(Op::Load),
                    Width::W32,
                    smallvec::smallvec![Operand::Reg(Reg::V(first_word)), Operand::Mem(mem.clone())],
                ));
                let loop_block = sel.new_block();
                let word_old = sel.alloc_vreg();
                sel.f.blocks[loop_block as usize].params.push(word_old);
                sel.emit_branch(MInst::new(crate::machine::OpId::JMP, Width::W64, smallvec::smallvec![]), &[loop_block], &[&[first_word]]);
                sel.set_cur(loop_block);
                let extracted = extract_sub(sel, word_old, shift, mask);
                // Compare is on the extracted subword: retry only
                // when it still equals the expected subword.
                let exp_sub = {
                    let m = sel.alloc_vreg();
                    sel.emit(MInst::new(
                        op_id(Op::AndRR),
                        Width::W64,
                        smallvec::smallvec![Operand::Reg(Reg::V(m)), Operand::Reg(Reg::V(expected)), Operand::Reg(Reg::V(mask))],
                    ));
                    m
                };
                let exit_block = sel.new_block();
                let ex_param = sel.alloc_vreg();
                sel.f.blocks[exit_block as usize].params.push(ex_param);
                let try_block = sel.new_block();
                let try_word = sel.alloc_vreg();
                let try_extracted = sel.alloc_vreg();
                sel.f.blocks[try_block as usize].params.push(try_word);
                sel.f.blocks[try_block as usize].params.push(try_extracted);
                // Mismatch: exit with the extracted old value, no store.
                sel.emit_branch(
                    MInst::new(
                        op_id(Op::BrCond),
                        Width::W64,
                        smallvec::smallvec![
                            Operand::Reg(Reg::V(extracted)),
                            Operand::Reg(Reg::V(exp_sub)),
                            Operand::Imm(pred_imm(glcc_mir::IcmpPred::Eq)),
                        ],
                    ),
                    &[try_block, exit_block],
                    &[&[word_old, extracted], &[extracted]],
                );
                sel.set_cur(try_block);
                let desired = merge_sub(sel, try_word, replacement, shift, mask);
                let cas_old = sel.alloc_vreg();
                sel.emit(MInst::new(
                    op_id(Op::Cas),
                    Width::W32,
                    smallvec::smallvec![
                        Operand::Reg(Reg::V(cas_old)),
                        Operand::Reg(Reg::V(try_word)),
                        Operand::Reg(Reg::V(desired)),
                        Operand::Mem(mem),
                    ],
                ));
                sel.emit_branch(
                    MInst::new(
                        op_id(Op::BrCond),
                        Width::W64,
                        smallvec::smallvec![
                            Operand::Reg(Reg::V(cas_old)),
                            Operand::Reg(Reg::V(try_word)),
                            Operand::Imm(pred_imm(glcc_mir::IcmpPred::Eq)),
                        ],
                    ),
                    &[exit_block, loop_block],
                    &[&[try_extracted], &[cas_old]],
                );
                sel.set_cur(exit_block);
                sel.emit(MInst::new(
                    crate::machine::OpId::MOVE,
                    Width::W64,
                    smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(ex_param))],
                ));
                return true;
            }
            let mem = cas_mem(sel, mir, *addr);
            sel.emit(MInst::new(
                op_id(Op::Cas),
                width,
                smallvec::smallvec![
                    Operand::Reg(Reg::V(dst)),
                    Operand::Reg(Reg::V(expected)),
                    Operand::Reg(Reg::V(replacement)),
                    Operand::Mem(mem)
                ],
            ));
            true
        }
        InstKind::AtomicRmw { op, addr, val } => {
            atomic_rmw(sel, mir, inst, *op, *addr, *val);
            true
        }
        InstKind::InlineAsm { .. } => {
            super::asm::select_asm(sel, mir, inst);
            true
        }
        InstKind::VaStart { ap } => {
            va_start(sel, mir, *ap);
            true
        }
        InstKind::VaArg { .. } => {
            va_arg(sel, mir, inst);
            true
        }
        InstKind::VaEnd { .. } => true,
        InstKind::VaCopy { dst, src } => {
            // va_list is one pointer word on RISC-V.
            let tmp = sel.alloc_vreg();
            let mut sm = sel.mem_of(mir, *src);
            sm.disp = 0;
            sel.emit(MInst::new(op_id(Op::Load), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(tmp)), Operand::Mem(sm)]));
            let mut dm = sel.mem_of(mir, *dst);
            dm.disp = 0;
            sel.emit(MInst::new(op_id(Op::Store), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(tmp)), Operand::Mem(dm)]));
            true
        }
        InstKind::GetFramePointer => {
            let dst = result_vreg(sel, mir, inst);
            sel.emit(MInst::new(
                crate::machine::OpId::MOVE,
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::P(crate::machine::PReg::gpr(super::regs::FP)))],
            ));
            true
        }
        InstKind::ReadRegister { reg } => {
            let preg = reg_by_name_rv(reg);
            let dst = result_vreg(sel, mir, inst);
            sel.emit(MInst::new(
                crate::machine::OpId::MOVE,
                result_width(mir, inst),
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::P(preg))],
            ));
            true
        }
        InstKind::WriteRegister { reg, val } => {
            let preg = reg_by_name_rv(reg);
            let src = sel.value_vreg(mir, *val);
            sel.emit(MInst::new(
                crate::machine::OpId::MOVE,
                value_width(&mir.values[*val].ty),
                smallvec::smallvec![Operand::Reg(Reg::P(preg)), Operand::Reg(Reg::V(src))],
            ));
            true
        }
        InstKind::EhTypeId { .. } => panic!("glcc native backend: EH is not yet supported"),
        InstKind::Ceil(_) | InstKind::Floor(_) => {
            // Baseline ARMv8-A has no rounding instruction, so these go
            // through libm.
            let src = single_value(mir, inst);
            check_no_quad(&mir.values[src].ty);
            let dst = result_vreg(sel, mir, inst);
            let arg = sel.value_vreg(mir, src);
            let name = match (kind, is_f64(mir, src)) {
                (InstKind::Ceil(_), true) => "ceil",
                (InstKind::Ceil(_), false) => "ceilf",
                (InstKind::Floor(_), true) => "floor",
                (InstKind::Floor(_), false) => "floorf",
                _ => unreachable!(),
            };
            let mut ops = smallvec::SmallVec::new();
            ops.push(Operand::FixedReg(Reg::V(dst), sel.isa.abi().vec_ret_reg()));
            ops.push(Operand::Sym(SymOperand {
                target: SymTarget::Named(name),
                reloc: crate::machine::RelocKind::Plt32,
                addend: 0,
            }));
            ops.push(Operand::Reg(Reg::V(arg)));
            let mut call = MInst::new(op_id(Op::Bl), Width::W64, ops);
            call.call_args = Some(smallvec::smallvec![sel.isa.abi().vec_arg_regs()[0]]);
            sel.emit(call);
            true
        }
        InstKind::FAdd(..) | InstKind::FSub(..) | InstKind::FMul(..) | InstKind::FDiv(..) | InstKind::FNeg(_) => {
            check_no_quad(&mir.values[single_value(mir, inst)].ty);
            let (op, a, b) = match kind {
                InstKind::FAdd(a, b) => (Op::FAddRR, *a, *b),
                InstKind::FSub(a, b) => (Op::FSubRR, *a, *b),
                InstKind::FMul(a, b) => (Op::FMulRR, *a, *b),
                InstKind::FDiv(a, b) => (Op::FDivRR, *a, *b),
                InstKind::FNeg(_) => {
                    let dst = result_vreg(sel, mir, inst);
                    let src = single_operand(sel, mir, inst);
                    let width = float_width(mir, single_value(mir, inst));
                    sel.emit(MInst::new(
                        op_id(Op::FNeg),
                        width,
                        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src))],
                    ));
                    return true;
                }
                _ => unreachable!(),
            };
            let width = float_width(mir, a);
            let dst = result_vreg(sel, mir, inst);
            let a = sel.value_vreg(mir, a);
            let b = sel.value_vreg(mir, b);
            sel.emit(MInst::new(
                op_id(op),
                width,
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(a)), Operand::Reg(Reg::V(b))],
            ));
            true
        }
        InstKind::Sqrt(_) => {
            check_no_quad(&mir.values[single_value(mir, inst)].ty);
            let src_v = single_value(mir, inst);
            let src = single_operand(sel, mir, inst);
            let dst = result_vreg(sel, mir, inst);
            let width = float_width(mir, src_v);
            sel.emit(MInst::new(
                op_id(Op::FSqrt),
                width,
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src))],
            ));
            true
        }
        InstKind::Fcmp { .. } => {
            if sel.is_fused(mir.insts[inst].result.expect("fcmp has a result")) {
                return true;
            }
            let (dst, slot) = result_dest(sel, mir, inst);
            let b = fcmp_bool(sel, mir, inst);
            sel.emit(MInst::new(
                op_id(Op::MovRR),
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(b))],
            ));
            store_result(sel, slot, dst, Width::W8);
            true
        }
        InstKind::SItoF(_) | InstKind::UItoF(_) => {
            check_no_quad(&mir.values[mir.insts[inst].result.expect("cast has a result")].ty);
            let (dst, src) = (result_vreg(sel, mir, inst), single_operand(sel, mir, inst));
            let to_f64 = matches!(mir.values[mir.insts[inst].result.expect("cast has a result")].ty, Ty::Float(FloatKind::F64));
            let bits = scalar_bits_of(mir, single_value(mir, inst));
            let op = if matches!(kind, InstKind::SItoF(_)) { Op::Scvtf } else { Op::Ucvtf };
            // Width = source size; the imm slot names the destination
            // precision.
            let w = if bits <= 32 { Width::W32 } else { Width::W64 };
            sel.emit(MInst::new(
                op_id(op),
                w,
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src)), Operand::Imm(to_f64 as i64)],
            ));
            true
        }
        InstKind::SFtoI(_) | InstKind::UFtoI(_) => {
            check_no_quad(&mir.values[single_value(mir, inst)].ty);
            let (dst, src) = (result_vreg(sel, mir, inst), single_operand(sel, mir, inst));
            let op = if matches!(kind, InstKind::SFtoI(_)) { Op::Fcvtzs } else { Op::Fcvtzu };
            let dst_bits = scalar_bits_of(mir, mir.insts[inst].result.expect("cast has a result"));
            // Width = destination size; the imm slot names the source
            // precision.
            let w = if dst_bits <= 32 { Width::W32 } else { Width::W64 };
            let src_d = is_f64(mir, single_value(mir, inst));
            sel.emit(MInst::new(
                op_id(op),
                w,
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src)), Operand::Imm(src_d as i64)],
            ));
            true
        }
        InstKind::Fptrunc(_) | InstKind::Fpext(_) => {
            check_no_quad(&mir.values[mir.insts[inst].result.expect("cast has a result")].ty);
            check_no_quad(&mir.values[single_value(mir, inst)].ty);
            let (dst, src) = (result_vreg(sel, mir, inst), single_operand(sel, mir, inst));
            let op = match kind {
                InstKind::Fptrunc(_) => Op::FCvtDS, // f64 -> f32
                _ => Op::FCvtSD,                    // f32 -> f64
            };
            sel.emit(MInst::new(op_id(op), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src))]));
            true
        }
        InstKind::Load { addr, .. } => {
            let res = mir.insts[inst].result.expect("load has a result");
            let ty = mir.values[res].ty.clone();
            if matches!(ty, Ty::Float(_)) {
                check_no_quad(&ty);
                let dst = result_vreg(sel, mir, inst);
                let mem = sel.mem_of(mir, *addr);
                let width = float_width(mir, res);
                sel.emit(MInst::new(op_id(Op::FLoad), width, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(mem)]));
                return true;
            }
            if ty.is_aggregate() {
                // Aggregate values are addresses: load into a fresh
                // scratch slot; its address is the value.
                let slot = sel.slot(ty.size_bytes().max(1) as u32, glcc_mir::ty::ty_align(&ty).max(1) as u32);
                sel.set_slot(res, slot);
                let src = sel.mem_of(mir, *addr);
                let dstm = crate::machine::MemOperand {
                    base: Some(Reg::FI(slot)),
                    index: None,
                    scale: 0,
                    disp: 0,
                    sym: None,
                };
                copy_bytes(sel, &dstm, &src, ty.size_bytes(), glcc_mir::ty::ty_align(&ty).max(1) as u64);
                return true;
            }
            let dst = result_vreg(sel, mir, inst);
            let mem = sel.mem_of(mir, *addr);
            sel.emit(MInst::new(
                op_id(Op::Load),
                result_width(mir, inst),
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(mem)],
            ));
            true
        }
        InstKind::Store { addr, val, .. } => {
            let ty = mir.values[*val].ty.clone();
            if matches!(ty, Ty::Float(_)) {
                let v = sel.value_vreg(mir, *val);
                let mem = sel.mem_of(mir, *addr);
                let width = float_width(mir, *val);
                sel.emit(MInst::new(op_id(Op::FStore), width, smallvec::smallvec![Operand::Reg(Reg::V(v)), Operand::Mem(mem)]));
                return true;
            }
            if ty.is_aggregate() {
                let src = sel.mem_of(mir, *val);
                let dst = sel.mem_of(mir, *addr);
                copy_bytes(sel, &dst, &src, ty.size_bytes(), glcc_mir::ty::ty_align(&ty).max(1) as u64);
                return true;
            }
            let src = sel.value_vreg(mir, *val);
            let mem = sel.mem_of(mir, *addr);
            sel.emit(MInst::new(
                op_id(Op::Store),
                value_width(&ty),
                smallvec::smallvec![Operand::Reg(Reg::V(src)), Operand::Mem(mem)],
            ));
            true
        }
        InstKind::ExtractValue { agg, index } => {
            let res = mir.insts[inst].result.expect("extractvalue has a result");
            let agg_ty = mir.values[*agg].ty.clone();
            let (off, field_ty) = crate::sel::aggregate_field(&agg_ty, *index);
            if field_ty.is_aggregate() {
                let slot = sel.slot(field_ty.size_bytes().max(1) as u32, glcc_mir::ty::ty_align(&field_ty).max(1) as u32);
                sel.set_slot(res, slot);
                let src = crate::machine::MemOperand {
                    disp: off as i64,
                    ..sel.mem_of(mir, *agg)
                };
                let dstm = crate::machine::MemOperand {
                    base: Some(Reg::FI(slot)),
                    index: None,
                    scale: 0,
                    disp: 0,
                    sym: None,
                };
                copy_bytes(sel, &dstm, &src, field_ty.size_bytes(), glcc_mir::ty::ty_align(&field_ty).max(1) as u64);
            } else {
                let dst = result_vreg(sel, mir, inst);
                let base = sel.mem_of(mir, *agg);
                if matches!(field_ty, Ty::Float(_)) {
                    check_no_quad(&field_ty);
                    let width = match field_ty {
                        Ty::Float(FloatKind::F64) => Width::W64,
                        _ => Width::W32,
                    };
                    sel.emit(MInst::new(
                        op_id(Op::FLoad),
                        width,
                        smallvec::smallvec![
                            Operand::Reg(Reg::V(dst)),
                            Operand::Mem(crate::machine::MemOperand {
                                disp: base.disp + off as i64,
                                ..base
                            })
                        ],
                    ));
                } else {
                    sel.emit(MInst::new(
                        op_id(Op::Load),
                        value_width(&field_ty),
                        smallvec::smallvec![
                            Operand::Reg(Reg::V(dst)),
                            Operand::Mem(crate::machine::MemOperand {
                                disp: base.disp + off as i64,
                                ..base
                            })
                        ],
                    ));
                }
            }
            true
        }
        InstKind::InsertValue { agg, elem, index } => {
            let res = mir.insts[inst].result.expect("insertvalue has a result");
            let agg_ty = mir.values[*agg].ty.clone();
            let (off, field_ty) = crate::sel::aggregate_field(&agg_ty, *index);
            let slot = sel.slot(agg_ty.size_bytes().max(1) as u32, glcc_mir::ty::ty_align(&agg_ty).max(1) as u32);
            sel.set_slot(res, slot);
            let src = sel.mem_of(mir, *agg);
            let dstm = crate::machine::MemOperand {
                base: Some(Reg::FI(slot)),
                index: None,
                scale: 0,
                disp: 0,
                sym: None,
            };
            if !matches!(mir.values[*agg].def, Def::Const(Const::Undef) | Def::Const(Const::Zero)) {
                copy_bytes(sel, &dstm, &src, agg_ty.size_bytes(), glcc_mir::ty::ty_align(&agg_ty).max(1) as u64);
            }
            let field_src = sel.mem_of(mir, *elem);
            let field_dst = crate::machine::MemOperand { disp: off as i64, ..dstm };
            if field_ty.is_aggregate() {
                copy_bytes(sel, &field_dst, &field_src, field_ty.size_bytes(), glcc_mir::ty::ty_align(&field_ty).max(1) as u64);
            } else {
                let v = sel.value_vreg(mir, *elem);
                if matches!(field_ty, Ty::Float(_)) {
                    check_no_quad(&field_ty);
                    let width = match field_ty {
                        Ty::Float(FloatKind::F64) => Width::W64,
                        _ => Width::W32,
                    };
                    sel.emit(MInst::new(op_id(Op::FStore), width, smallvec::smallvec![Operand::Reg(Reg::V(v)), Operand::Mem(field_dst)]));
                } else {
                    sel.emit(MInst::new(
                        op_id(Op::Store),
                        value_width(&field_ty),
                        smallvec::smallvec![Operand::Reg(Reg::V(v)), Operand::Mem(field_dst)],
                    ));
                }
            }
            true
        }
        // Integer ALU, loads, stores: the narrow-width invariant keeps
        // most of these canonicalization-free.
        InstKind::Add(..) | InstKind::Sub(..) | InstKind::And(..) | InstKind::Or(..) | InstKind::Xor(..) | InstKind::Mul(..) => {
            alu(sel, mir, inst);
            true
        }
        InstKind::Shl(..) | InstKind::LShr(..) | InstKind::AShr(..) => {
            shift(sel, mir, inst);
            true
        }
        InstKind::Neg(_) => {
            let dst = result_vreg(sel, mir, inst);
            let src = single_operand(sel, mir, inst);
            sel.emit(MInst::new(
                op_id(Op::Neg),
                result_width(mir, inst),
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src))],
            ));
            true
        }
        InstKind::Not(_) => {
            let dst = result_vreg(sel, mir, inst);
            let src = single_operand(sel, mir, inst);
            sel.emit(MInst::new(
                op_id(Op::Not),
                result_width(mir, inst),
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src))],
            ));
            true
        }
        InstKind::Bswap(_) => {
            bswap(sel, mir, inst);
            true
        }
        InstKind::Clz(_) | InstKind::Ctz(_) => {
            count_zeros(sel, mir, inst, matches!(kind, InstKind::Clz(_)));
            true
        }
        InstKind::Popcnt(_) => {
            popcount(sel, mir, inst);
            true
        }
        _ => panic!("glcc native backend: cannot select {:?}", kind),
    }
}

/// Select via blocks: RISC-V has no conditional-move, so branch to
/// per-arm blocks that pass the chosen register into the exit block's
/// parameter (the result vreg).
fn select_regs(
    sel: &mut FuncSel,
    dst: crate::machine::VReg,
    a: crate::machine::VReg,
    b: crate::machine::VReg,
    pred: i64,
    then_vr: crate::machine::VReg,
    else_vr: crate::machine::VReg,
) {
    let then_block = sel.new_block();
    let else_block = sel.new_block();
    let exit_block = sel.new_block();
    sel.f.blocks[exit_block as usize].params.push(dst);
    sel.emit_branch(
        MInst::new(
            op_id(Op::BrCond),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(a)), Operand::Reg(Reg::V(b)), Operand::Imm(pred)],
        ),
        &[then_block, else_block],
        &[&[], &[]],
    );
    sel.set_cur(then_block);
    sel.emit_branch(MInst::new(crate::machine::OpId::JMP, Width::W64, smallvec::smallvec![]), &[exit_block], &[&[then_vr]]);
    sel.set_cur(else_block);
    sel.emit_branch(MInst::new(crate::machine::OpId::JMP, Width::W64, smallvec::smallvec![]), &[exit_block], &[&[else_vr]]);
    sel.set_cur(exit_block);
}

fn select(sel: &mut FuncSel, mir: &Function, inst: Inst) {
    let InstKind::Select { cond, then_val, else_val } = mir.insts[inst].kind else {
        unreachable!()
    };
    // Aggregate arms are slot addresses: the branch picks the chosen
    // address into a temp parameter, then its bytes land in the
    // result slot (the exit block is current after `select_regs`).
    {
        let result_ty = mir.values[mir.insts[inst].result.expect("select has a result")].ty.clone();
        if result_ty.is_aggregate() {
            let (dst, slot) = result_dest(sel, mir, inst);
            let then_vr = sel.value_vreg(mir, then_val);
            let else_vr = sel.value_vreg(mir, else_val);
            let (a, b, pred) = cond_branch(sel, mir, cond);
            select_regs(sel, dst, a, b, pred, then_vr, else_vr);
            if let Some(slot) = slot {
                let dst_mem = crate::machine::MemOperand { base: Some(Reg::FI(slot)), index: None, scale: 0, disp: 0, sym: None };
                let src_mem = crate::machine::MemOperand { base: Some(Reg::V(dst)), index: None, scale: 0, disp: 0, sym: None };
                copy_bytes(sel, &dst_mem, &src_mem, result_ty.size_bytes(), glcc_mir::ty::ty_align(&result_ty).max(1) as u64);
            }
            return;
        }
    }
    let dst = result_vreg(sel, mir, inst);
    let then_vr = sel.value_vreg(mir, then_val);
    let else_vr = sel.value_vreg(mir, else_val);
    if matches!(mir.values[then_val].ty, Ty::Float(_)) {
        check_no_quad(&mir.values[then_val].ty);
    }
    let (a, b, pred) = cond_branch(sel, mir, cond);
    select_regs(sel, dst, a, b, pred, then_vr, else_vr);
}

/// Memory operand for exclusive operations: the address in a fresh
/// register copy. Exclusives encode only `[base]`, so the copy keeps
/// the address computation (and any displacement the peephole would
/// fold into it) out of the operand.
/// Aligned-word decomposition for sub-32-bit atomics: LL/SC word
/// operations cannot address subword locations, so narrow atomics
/// round-trip through the containing aligned word. Returns
/// (aligned address, bit shift, subword mask) vregs.
fn narrow_parts(sel: &mut FuncSel, mir: &Function, addr: Value, bits: u32) -> (crate::machine::VReg, crate::machine::VReg, crate::machine::VReg) {
    let base = sel.value_vreg(mir, addr);
    let aligned = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::AndI),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(aligned)), Operand::Reg(Reg::V(base)), Operand::Imm(-4)],
    ));
    let off = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::AndI),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(off)), Operand::Reg(Reg::V(base)), Operand::Imm(3)],
    ));
    let shift = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::ShlI),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(shift)), Operand::Reg(Reg::V(off)), Operand::Imm(3)],
    ));
    let mask = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::Const64),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(mask)), Operand::Imm(((1u64 << bits) - 1) as i64)],
    ));
    (aligned, shift, mask)
}

fn narrow_mem(v: crate::machine::VReg) -> crate::machine::MemOperand {
    crate::machine::MemOperand { base: Some(Reg::V(v)), index: None, scale: 0, disp: 0, sym: None }
}

fn extract_sub(sel: &mut FuncSel, word: crate::machine::VReg, shift: crate::machine::VReg, mask: crate::machine::VReg) -> crate::machine::VReg {
    let t = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::LshrRR),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(t)), Operand::Reg(Reg::V(word)), Operand::Reg(Reg::V(shift))],
    ));
    let o = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::AndRR),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(o)), Operand::Reg(Reg::V(t)), Operand::Reg(Reg::V(mask))],
    ));
    o
}

fn merge_sub(sel: &mut FuncSel, word: crate::machine::VReg, sub: crate::machine::VReg, shift: crate::machine::VReg, mask: crate::machine::VReg) -> crate::machine::VReg {
    let sm = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::AndRR),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(sm)), Operand::Reg(Reg::V(sub)), Operand::Reg(Reg::V(mask))],
    ));
    let sw = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::ShlRR),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(sw)), Operand::Reg(Reg::V(sm)), Operand::Reg(Reg::V(shift))],
    ));
    let mw = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::ShlRR),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(mw)), Operand::Reg(Reg::V(mask)), Operand::Reg(Reg::V(shift))],
    ));
    let inv = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::Not),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(inv)), Operand::Reg(Reg::V(mw))],
    ));
    let keep = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::AndRR),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(keep)), Operand::Reg(Reg::V(word)), Operand::Reg(Reg::V(inv))],
    ));
    let d = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::OrRR),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(d)), Operand::Reg(Reg::V(keep)), Operand::Reg(Reg::V(sw))],
    ));
    d
}

fn cas_mem(sel: &mut FuncSel, mir: &Function, addr: Value) -> crate::machine::MemOperand {
    let base = sel.value_vreg(mir, addr);
    let copy = sel.alloc_vreg();
    sel.emit(MInst::new(
        crate::machine::OpId::MOVE,
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(copy)), Operand::Reg(Reg::V(base))],
    ));
    crate::machine::MemOperand {
        base: Some(Reg::V(copy)),
        index: None,
        scale: 0,
        disp: 0,
        sym: None,
    }
}

/// Atomic read-modify-write returning the previous value: a CAS
/// retry loop computing `op(old, val)` each round (baseline AArch64
/// has no single-instruction RMW for these operations).
fn atomic_rmw(sel: &mut FuncSel, mir: &Function, inst: Inst, op: glcc_mir::AtomicRmwOp, addr: Value, val: Value) {
    use glcc_mir::AtomicRmwOp::*;
    let result = mir.insts[inst].result.expect("atomic rmw has a result");
    let ty = mir.values[result].ty.clone();
    if matches!(ty, Ty::Float(_)) {
        panic!("glcc native backend: atomic float read-modify-write is not yet supported");
    }
    if ty.is_aggregate() {
        panic!("glcc native backend: atomic read-modify-write of an aggregate is not yet supported");
    }
    let width = value_width(&ty);
    let dst = result_vreg(sel, mir, inst);
    let signed = matches!(op, Smin | Smax);
    let val_vr = canonicalize(sel, mir, val, signed);
    let bits = scalar_bits_of(mir, result);
    if bits < 32 {
        // Subword RMW via an aligned-word CAS loop.
        let (aligned, shift, mask) = narrow_parts(sel, mir, addr, bits);
        let mem = narrow_mem(aligned);
        let first_word = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::Load),
            Width::W32,
            smallvec::smallvec![Operand::Reg(Reg::V(first_word)), Operand::Mem(mem.clone())],
        ));
        let loop_block = sel.new_block();
        let word_old = sel.alloc_vreg();
        sel.f.blocks[loop_block as usize].params.push(word_old);
        sel.emit_branch(MInst::new(crate::machine::OpId::JMP, Width::W64, smallvec::smallvec![]), &[loop_block], &[&[first_word]]);
        sel.set_cur(loop_block);
        let extracted = extract_sub(sel, word_old, shift, mask);
        let mut new_vr = val_vr;
        match op {
            Xchg => {}
            Add | Sub | And | Or | Xor | Nand => {
                new_vr = sel.alloc_vreg();
                sel.emit(MInst::new(
                    op_id(match op {
                        Add => Op::AddRR,
                        Sub => Op::SubRR,
                        And | Nand => Op::AndRR,
                        Or => Op::OrRR,
                        _ => Op::EorRR,
                    }),
                    width,
                    smallvec::smallvec![Operand::Reg(Reg::V(new_vr)), Operand::Reg(Reg::V(extracted)), Operand::Reg(Reg::V(val_vr))],
                ));
                if op == Nand {
                    let not_vr = sel.alloc_vreg();
                    sel.emit(MInst::new(
                        op_id(Op::Not),
                        width,
                        smallvec::smallvec![Operand::Reg(Reg::V(not_vr)), Operand::Reg(Reg::V(new_vr))],
                    ));
                    new_vr = not_vr;
                }
            }
            Umin | Umax | Smin | Smax => {
                new_vr = sel.alloc_vreg();
                let pred = match op {
                    Umin => glcc_mir::IcmpPred::Ult,
                    Umax => glcc_mir::IcmpPred::Ugt,
                    Smin => glcc_mir::IcmpPred::Slt,
                    _ => glcc_mir::IcmpPred::Sgt,
                };
                let old_c = super::helpers::canonicalize_vreg(sel, extracted, bits, signed);
                select_regs(sel, new_vr, old_c, val_vr, pred_imm(pred), extracted, val_vr);
            }
        }
        let desired = merge_sub(sel, word_old, new_vr, shift, mask);
        let cas_old = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::Cas),
            Width::W32,
            smallvec::smallvec![
                Operand::Reg(Reg::V(cas_old)),
                Operand::Reg(Reg::V(word_old)),
                Operand::Reg(Reg::V(desired)),
                Operand::Mem(mem),
            ],
        ));
        let exit_block = sel.new_block();
        let ex_param = sel.alloc_vreg();
        sel.f.blocks[exit_block as usize].params.push(ex_param);
        sel.emit_branch(
            MInst::new(
                op_id(Op::BrCond),
                Width::W64,
                smallvec::smallvec![
                    Operand::Reg(Reg::V(cas_old)),
                    Operand::Reg(Reg::V(word_old)),
                    Operand::Imm(pred_imm(glcc_mir::IcmpPred::Eq)),
                ],
            ),
            &[exit_block, loop_block],
            &[&[extracted], &[cas_old]],
        );
        sel.set_cur(exit_block);
        sel.emit(MInst::new(
            crate::machine::OpId::MOVE,
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(ex_param))],
        ));
        return;
    }
    let mem = cas_mem(sel, mir, addr);
    let loop_block = sel.new_block();
    let old_param = sel.alloc_vreg();
    sel.f.blocks[loop_block as usize].params.push(old_param);
    let exit_block = sel.new_block();
    let first_old = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::Load),
        width,
        smallvec::smallvec![Operand::Reg(Reg::V(first_old)), Operand::Mem(mem.clone())],
    ));
    sel.emit_branch(MInst::new(crate::machine::OpId::JMP, Width::W64, smallvec::smallvec![]), &[loop_block], &[&[first_old]]);
    sel.set_cur(loop_block);
    let mut new_vr = val_vr;
    let alu = |sel: &mut FuncSel, op: Op, new_vr: crate::machine::VReg| {
        sel.emit(MInst::new(
            op_id(op),
            width,
            smallvec::smallvec![Operand::Reg(Reg::V(new_vr)), Operand::Reg(Reg::V(old_param)), Operand::Reg(Reg::V(val_vr))],
        ));
    };
    match op {
        Xchg => {}
        Add | Sub | And | Or | Xor | Nand => {
            new_vr = sel.alloc_vreg();
            alu(
                sel,
                match op {
                    Add => Op::AddRR,
                    Sub => Op::SubRR,
                    And | Nand => Op::AndRR,
                    Or => Op::OrRR,
                    _ => Op::EorRR,
                },
                new_vr,
            );
            if op == Nand {
                let not_vr = sel.alloc_vreg();
                sel.emit(MInst::new(
                    op_id(Op::Not),
                    width,
                    smallvec::smallvec![Operand::Reg(Reg::V(not_vr)), Operand::Reg(Reg::V(new_vr))],
                ));
                new_vr = not_vr;
            }
        }
        Umin | Umax | Smin | Smax => {
            new_vr = sel.alloc_vreg();
            let pred = match op {
                Umin => glcc_mir::IcmpPred::Ult,
                Umax => glcc_mir::IcmpPred::Ugt,
                Smin => glcc_mir::IcmpPred::Slt,
                _ => glcc_mir::IcmpPred::Sgt,
            };
            let bits = scalar_bits_of(mir, val);
            let old_c = super::helpers::canonicalize_vreg(sel, old_param, bits, signed);
            select_regs(sel, new_vr, old_c, val_vr, pred_imm(pred), old_param, val_vr);
        }
    }
sel.emit(MInst::new(
        op_id(Op::Cas),
        width,
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(old_param)), Operand::Reg(Reg::V(new_vr)), Operand::Mem(mem),],
    ));
    let bits = scalar_bits_of(mir, result);
    let dst_c = super::helpers::canonicalize_vreg(sel, dst, bits, false);
    let old_c = super::helpers::canonicalize_vreg(sel, old_param, bits, false);
    sel.emit_branch(
        MInst::new(
            op_id(Op::BrCond),
            Width::W64,
            smallvec::smallvec![
                Operand::Reg(Reg::V(dst_c)),
                Operand::Reg(Reg::V(old_c)),
                Operand::Imm(pred_imm(glcc_mir::IcmpPred::Eq))
            ],
        ),
        &[exit_block, loop_block],
        &[&[], &[dst]],
    );
    sel.set_cur(exit_block);
}


fn reg_by_name_rv(name: &str) -> crate::machine::PReg {
    if let Some(hw) = glasm::riscv::gpr(name) {
        return crate::machine::PReg::gpr(hw);
    }
    if let Some(hw) = glasm::riscv::freg(name) {
        return crate::machine::PReg::vec(hw);
    }
    panic!("glcc native backend: register variable `{name}` is not a RISC-V register")
}
