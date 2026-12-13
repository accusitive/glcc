use glcc_mir::{Const, Def, FloatKind, Function, Inst, InstKind, Ty, Value};

use crate::machine::{MInst, Operand, Reg, SymOperand, SymTarget, Width};
use crate::sel::{FuncSel, is_f64, result_dest, result_vreg, result_width, scalar_bits_of, single_operand, single_value, store_result, value_width};

use super::arith::{alu, count_zeros, divide, mulh, popcount, shift};
use super::call::call;
use super::cond::{cond_cc, emit_icmp, icc};
use super::enc;
use super::float::{check_no_f80, fcmp, fusable_fcmp, is_quad_ty, quad_binop, quad_conv, quad_fneg, quad_select, quad_unop, single_cond_fcmp};
use super::helpers::{canonicalize, float_width};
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
            let cond = emit_icmp(sel, mir, inst, *pred);
            sel.emit(MInst::new(
                op_id(Op::Cset),
                Width::W32,
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Imm(cond as i64)],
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
            // A fused load zero-extends by construction: load it
            // straight into the destination at its access width.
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
            // A 32-bit write zero-extends into the upper half, which
            // 64-bit consumers (shifts, div) rely on.
            let (op, width) = match src_bits {
                b if b <= 8 => (Op::Uxtb, Width::W32),
                b if b <= 16 => (Op::Uxth, Width::W32),
                b if b <= 32 => (Op::MovRR, Width::W32),
                _ => (Op::MovRR, Width::W64),
            };
            sel.emit(MInst::new(op_id(op), width, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src))]));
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
                let dest_wide = scalar_bits_of(mir, mir.insts[inst].result.expect("sext has a result")) > 32;
                let mem = sel.mem_of(mir, addr);
                sel.emit(MInst::new(op_id(Op::LoadS), width, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(mem), Operand::Imm(i64::from(dest_wide))]));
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
                    sel.emit(MInst::new(op_id(op), width, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(mem)]));
                    return true;
                }
            }
            let (dst, slot) = result_dest(sel, mir, inst);
            let src_v = single_value(mir, inst);
            let src = single_operand(sel, mir, inst);
            // Wide-float <-> aggregate bitcasts (F128 to/from i128
            // limbs after wide-int legalization) reinterpret the
            // full 16-byte pattern through memory; the scalar
            // VecToGpr/GprToVec moves below would carry only the
            // low qword (in the aggregate direction, the slot
            // address).
            {
                let src_ty = &mir.values[src_v].ty;
                let dst_ty = &mir.values[mir.insts[inst].result.expect("cast has a result")].ty;
                if crate::sel::is_wide_float(src_ty) && !matches!(dst_ty, Ty::Float(_)) {
                    let dst_mem = sel.mem_of(mir, mir.insts[inst].result.expect("cast has a result"));
                    sel.emit(MInst::new(op_id(Op::FStore), Width::W128, smallvec::smallvec![Operand::Reg(Reg::V(src)), Operand::Mem(dst_mem)]));
                    return true;
                }
                if crate::sel::is_wide_float(dst_ty) && !matches!(src_ty, Ty::Float(_)) {
                    let src_mem = sel.mem_of(mir, src_v);
                    sel.emit(MInst::new(op_id(Op::FLoad), Width::W128, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(src_mem)]));
                    return true;
                }
            }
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
            sel.emit(MInst::new(op_id(op), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src))]));
            store_result(sel, slot, dst, Width::W64);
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
            sel.emit(MInst::new(op_id(Op::Dmb), Width::W64, smallvec::smallvec![]));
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
            let mem = cas_mem(sel, mir, *addr);
            // Narrow compares read whole W registers: zero-extend the
            // expected and replacement values to match the zero-
            // extending `ldaxr`.
            let expected = canonicalize(sel, mir, *expected, false);
            let replacement = canonicalize(sel, mir, *replacement, false);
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
            // The 32-byte tag: four 8-byte words (the last covers both
            // 32-bit offset fields).
            for k in 0..4i64 {
                let tmp = sel.alloc_vreg();
                let mut sm = sel.mem_of(mir, *src);
                sm.disp += k * 8;
                sel.emit(MInst::new(op_id(Op::Load), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(tmp)), Operand::Mem(sm)]));
                let mut dm = sel.mem_of(mir, *dst);
                dm.disp += k * 8;
                sel.emit(MInst::new(op_id(Op::Store), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(tmp)), Operand::Mem(dm)]));
            }
            true
        }
        InstKind::GetFramePointer => {
            let dst = result_vreg(sel, mir, inst);
            sel.emit(MInst::new(
                crate::machine::OpId::MOVE,
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::P(crate::machine::PReg::gpr(super::regs::X29)))],
            ));
            true
        }
        InstKind::ReadRegister { reg } => {
            let preg = reg_by_name_generic(reg, &super::tables::REGINFO);
            let dst = result_vreg(sel, mir, inst);
            sel.emit(MInst::new(
                crate::machine::OpId::MOVE,
                result_width(mir, inst),
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::P(preg))],
            ));
            true
        }
        InstKind::WriteRegister { reg, val } => {
            let preg = reg_by_name_generic(reg, &super::tables::REGINFO);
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
            check_no_f80(&mir.values[src].ty);
            if is_quad_ty(&mir.values[src].ty) {
                let name = if matches!(kind, InstKind::Ceil(_)) { "ceill" } else { "floorl" };
                quad_unop(sel, mir, inst, name);
                return true;
            }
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
            check_no_f80(&mir.values[single_value(mir, inst)].ty);
            if is_quad_ty(&mir.values[single_value(mir, inst)].ty) {
                if matches!(kind, InstKind::FNeg(_)) {
                    quad_fneg(sel, mir, inst);
                } else {
                    quad_binop(sel, mir, inst);
                }
                return true;
            }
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
            check_no_f80(&mir.values[single_value(mir, inst)].ty);
            if is_quad_ty(&mir.values[single_value(mir, inst)].ty) {
                quad_unop(sel, mir, inst, "sqrtl");
                return true;
            }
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
            fcmp(sel, mir, inst);
            true
        }
        InstKind::SItoF(_) | InstKind::UItoF(_) => {
            check_no_f80(&mir.values[mir.insts[inst].result.expect("cast has a result")].ty);
            if is_quad_ty(&mir.values[mir.insts[inst].result.expect("cast has a result")].ty) {
                quad_conv(sel, mir, inst);
                return true;
            }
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
            check_no_f80(&mir.values[single_value(mir, inst)].ty);
            if is_quad_ty(&mir.values[single_value(mir, inst)].ty) {
                quad_conv(sel, mir, inst);
                return true;
            }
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
            check_no_f80(&mir.values[mir.insts[inst].result.expect("cast has a result")].ty);
            check_no_f80(&mir.values[single_value(mir, inst)].ty);
            if is_quad_ty(&mir.values[mir.insts[inst].result.expect("cast has a result")].ty) || is_quad_ty(&mir.values[single_value(mir, inst)].ty) {
                quad_conv(sel, mir, inst);
                return true;
            }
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
                    let width = match field_ty {
                        Ty::Float(FloatKind::F128) => Width::W128,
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
                    let width = match field_ty {
                        Ty::Float(FloatKind::F128) => Width::W128,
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
        InstKind::Bswap(arg) => {
            let dst = result_vreg(sel, mir, inst);
            let src = sel.value_vreg(mir, *arg);
            sel.emit(MInst::new(
                op_id(Op::Bswap),
                result_width(mir, inst),
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src))],
            ));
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

/// Integer select: csel defines a fresh register (no reuse constraint).
/// Float select rides fcsel when the condition is a fusable compare
/// with a single condition code; pair predicates (eq/ne/le) and plain
/// bool conditions go through GPR copies.
fn select(sel: &mut FuncSel, mir: &Function, inst: Inst) {
    let InstKind::Select { cond, then_val, else_val } = mir.insts[inst].kind else {
        unreachable!()
    };
    // Aggregate arms are slot addresses: csel picks the chosen address
    // into a temp, then its bytes land in the result slot.
    {
        let result_ty = mir.values[mir.insts[inst].result.expect("select has a result")].ty.clone();
        if result_ty.is_aggregate() {
            let (dst, slot) = result_dest(sel, mir, inst);
            let then_vr = sel.value_vreg(mir, then_val);
            let else_vr = sel.value_vreg(mir, else_val);
            let cc = cond_cc(sel, mir, cond);
            sel.emit(MInst::new(
                op_id(Op::Csel),
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(then_vr)), Operand::Reg(Reg::V(else_vr)), Operand::Imm(cc as i64)],
            ));
            if let Some(slot) = slot {
                let dst_mem = crate::machine::MemOperand { base: Some(Reg::FI(slot)), index: None, scale: 0, disp: 0, sym: None };
                let src_mem = crate::machine::MemOperand { base: Some(Reg::V(dst)), index: None, scale: 0, disp: 0, sym: None };
                copy_bytes(sel, &dst_mem, &src_mem, result_ty.size_bytes(), glcc_mir::ty::ty_align(&result_ty).max(1) as u64);
            }
            return;
        }
    }
    let dst = result_vreg(sel, mir, inst);
    // Conditional negate/increment: the fused arm's definition was
    // skipped, so detect the shape before materializing either arm.
    if !matches!(mir.values[mir.insts[inst].result.expect("select has a result")].ty, Ty::Float(_)) {
        let shape_of = |v: Value| -> Option<(Value, bool)> {
            let Def::Inst(i) = mir.values[v].def else { return None };
            match mir.insts[i].kind {
                InstKind::Neg(x) => Some((x, false)),
                InstKind::Add(a, b) if crate::sel::const_int(mir, a) == Some(1) => Some((b, true)),
                InstKind::Add(a, b) if crate::sel::const_int(mir, b) == Some(1) => Some((a, true)),
                _ => None,
            }
        };
        let fused_shape = [(then_val, else_val, false), (else_val, then_val, true)].into_iter().find_map(|(arm, other, invert)| {
            if sel.is_fused(arm)
                && let Some((x, is_inc)) = shape_of(arm)
                && x == other
            {
                Some((x, is_inc, invert))
            } else {
                None
            }
        });
        if let Some((x, is_inc, invert)) = fused_shape {
            let mut cc = cond_cc(sel, mir, cond);
            if invert {
                cc = enc::cc::invert(cc);
            }
            let xv = sel.value_vreg(mir, x);
            sel.emit(MInst::new(
                op_id(if is_inc { Op::Csinc } else { Op::Cneg }),
                result_width(mir, inst),
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(xv)), Operand::Reg(Reg::V(xv)), Operand::Imm(cc as i64)],
            ));
            return;
        }
    }
    let then_vr = sel.value_vreg(mir, then_val);
    let else_vr = sel.value_vreg(mir, else_val);
    if matches!(mir.values[mir.insts[inst].result.expect("select has a result")].ty, Ty::Float(_)) {
        check_no_f80(&mir.values[then_val].ty);
        if is_quad_ty(&mir.values[then_val].ty) {
            quad_select(sel, mir, inst, then_vr, else_vr);
            return;
        }
        let width = float_width(mir, then_val);
        let mut cc: Option<u8> = None;
        if let Some((pred, a, b)) = fusable_fcmp(sel, mir, cond) {
            let fa = sel.value_vreg(mir, a);
            let fb = sel.value_vreg(mir, b);
            sel.emit(MInst::new(op_id(Op::FCmp), width, smallvec::smallvec![Operand::Reg(Reg::V(fa)), Operand::Reg(Reg::V(fb))]));
            if let Some(single) = single_cond_fcmp(pred) {
                sel.emit(MInst::new(
                    op_id(Op::FCsel),
                    width,
                    smallvec::smallvec![
                        Operand::Reg(Reg::V(dst)),
                        Operand::Reg(Reg::V(then_vr)),
                        Operand::Reg(Reg::V(else_vr)),
                        Operand::Imm(single as i64)
                    ],
                ));
                return;
            }
            // Pair predicate: materialize the bool from the live flags
            // (fcmp's), then csel through GPR copies below.
            use glcc_mir::FcmpPred;
            let (cc1, cc2, logic) = match pred {
                FcmpPred::Eq => (enc::cc::EQ, Some(enc::cc::VC), Op::AndRR),
                FcmpPred::Ne => (enc::cc::NE, Some(enc::cc::VS), Op::OrRR),
                FcmpPred::Le => (enc::cc::LS, Some(enc::cc::VC), Op::AndRR),
                _ => unreachable!(),
            };
            let t1 = sel.alloc_vreg();
            sel.emit(MInst::new(
                op_id(Op::Cset),
                Width::W32,
                smallvec::smallvec![Operand::Reg(Reg::V(t1)), Operand::Imm(cc1 as i64)],
            ));
            let bool_vr = match cc2 {
                Some(cc2) => {
                    let t2 = sel.alloc_vreg();
                    sel.emit(MInst::new(
                        op_id(Op::Cset),
                        Width::W32,
                        smallvec::smallvec![Operand::Reg(Reg::V(t2)), Operand::Imm(cc2 as i64)],
                    ));
                    let b = sel.alloc_vreg();
                    sel.emit(MInst::new(
                        op_id(logic),
                        Width::W32,
                        smallvec::smallvec![Operand::Reg(Reg::V(b)), Operand::Reg(Reg::V(t1)), Operand::Reg(Reg::V(t2))],
                    ));
                    b
                }
                None => t1,
            };
            sel.emit(MInst::new(
                op_id(Op::TstRR),
                Width::W32,
                smallvec::smallvec![Operand::Reg(Reg::V(bool_vr)), Operand::Reg(Reg::V(bool_vr))],
            ));
            cc = Some(enc::cc::NE);
        }
        // Flags are live here on every path above (the pair-predicate
        // tst, or cond_cc's compare): select in the vector register
        // directly instead of round-tripping through GPRs.
        let cc = cc.unwrap_or_else(|| cond_cc(sel, mir, cond));
        sel.emit(MInst::new(
            op_id(Op::FCsel),
            width,
            smallvec::smallvec![
                Operand::Reg(Reg::V(dst)),
                Operand::Reg(Reg::V(then_vr)),
                Operand::Reg(Reg::V(else_vr)),
                Operand::Imm(cc as i64)
            ],
        ));
        return;
    }
    let cc = cond_cc(sel, mir, cond);
    sel.emit(MInst::new(
        op_id(Op::Csel),
        result_width(mir, inst),
        smallvec::smallvec![
            Operand::Reg(Reg::V(dst)),
            Operand::Reg(Reg::V(then_vr)),
            Operand::Reg(Reg::V(else_vr)),
            Operand::Imm(cc as i64)
        ],
    ));
}

/// Memory operand for exclusive operations: the address in a fresh
/// register copy. Exclusives encode only `[base]`, so the copy keeps
/// the address computation (and any displacement the peephole would
/// fold into it) out of the operand.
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
            sel.emit(MInst::new(
                op_id(Op::CmpRR),
                width,
                smallvec::smallvec![Operand::Reg(Reg::V(old_param)), Operand::Reg(Reg::V(val_vr))],
            ));
            let cc = match op {
                Umin => icc(glcc_mir::IcmpPred::Ult),
                Umax => icc(glcc_mir::IcmpPred::Ugt),
                Smin => icc(glcc_mir::IcmpPred::Slt),
                _ => icc(glcc_mir::IcmpPred::Sgt),
            };
            sel.emit(MInst::new(
                op_id(Op::Csel),
                width,
                smallvec::smallvec![
                    Operand::Reg(Reg::V(new_vr)),
                    Operand::Reg(Reg::V(old_param)),
                    Operand::Reg(Reg::V(val_vr)),
                    Operand::Imm(cc as i64)
                ],
            ));
        }
    }
    sel.emit(MInst::new(
        op_id(Op::Cas),
        width,
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(old_param)), Operand::Reg(Reg::V(new_vr)), Operand::Mem(mem),],
    ));
    sel.emit(MInst::new(
        op_id(Op::CmpRR),
        width,
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(old_param))],
    ));
    sel.emit_branch(
        MInst::new(op_id(Op::BCond), Width::W64, smallvec::smallvec![Operand::Imm(icc(glcc_mir::IcmpPred::Eq) as i64)]),
        &[exit_block, loop_block],
        &[&[], &[dst]],
    );
    sel.set_cur(exit_block);
}

fn reg_by_name_generic(name: &str, reginfo: &crate::isa::RegInfo) -> crate::machine::PReg {
    reginfo
        .pregs
        .iter()
        .find(|info| info.name == name)
        .map(|info| info.preg)
        .unwrap_or_else(|| panic!("glcc native backend: register variable `{name}` is not a known register on this target"))
}
