use glcc_mir::{Const, Def, FloatKind, Function, Inst, InstKind, Ty};

use crate::machine::{MInst, OpId, Operand, PReg, Reg, SymOperand, SymTarget, Width};
use crate::sel::{FuncSel, is_f64, result_dest, result_vreg, result_width, scalar_bits_of, single_operand, single_value, store_result, value_width};

use super::arith::{alu, count_zeros, divide, mulh, popcount, shift};
use super::call::call;
use super::cond::{cond_cc, emit_icmp};
use super::float::{cond_bit, fcmp, fusable_fcmp};
use super::helpers::{adjust_sp, check_no_quad, float_width};
use super::mem::{addr, copy_bytes, gep, mem_intrinsic};
use super::tables::{Op, op_id};
use super::vaarg::{ap_width, va_arg, va_start};

/// Width of a scalar store: the destination object's width, not
/// the value's. GEP results are typed as 64-bit pointers even on
/// the ILP32 flavors (PS3/Xenon), and storing one at full register
/// width into a 4-byte pointer local would overwrite the
/// neighbouring frame slot.
fn store_width(mir: &Function, addr: glcc_mir::Value, val_ty: &Ty) -> Width {
    match &mir.values[addr].ty {
        Ty::Ptr { pointee, .. } if !pointee.is_aggregate() && !matches!(pointee.as_ref(), Ty::Float(_) | Ty::Vector { .. }) => value_width(pointee),
        _ => value_width(val_ty),
    }
}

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
            if super::vmx::is_vector(&mir.values[mir.insts[inst].result.expect("icmp has a result")].ty) {
                super::vmx::vec_icmp(sel, mir, inst, *pred);
                return true;
            }
            if sel.is_fused(mir.insts[inst].result.expect("icmp has a result")) {
                return true;
            }
            let (dst, slot) = result_dest(sel, mir, inst);
            let bit = emit_icmp(sel, mir, inst, *pred);
            sel.emit(MInst::new(
                op_id(Op::Cset),
                Width::W32,
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Imm(bit as i64)],
            ));
            store_result(sel, slot, dst, Width::W8);
            true
        }
        InstKind::Select { cond, then_val, else_val } => {
            select(sel, mir, inst, *cond, *then_val, *else_val);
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
        InstKind::Trunc(_) | InstKind::Zext(_) | InstKind::Sext(_) if super::vmx::is_vector(&mir.values[mir.insts[inst].result.expect("cast result")].ty) => {
            super::vmx::convert(sel, mir, inst, single_value(mir, inst));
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
            let src = single_operand(sel, mir, inst);
            let bits = scalar_bits_of(mir, single_value(mir, inst));
            let (op, imm) = match bits {
                b if b <= 8 => (Op::Zrldi, Some(56)),
                b if b <= 16 => (Op::Zrldi, Some(48)),
                b if b <= 32 => (Op::Zrldi, Some(32)),
                _ => (Op::MovRR, None),
            };
            let mut ops = smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src))];
            if let Some(n) = imm {
                ops.push(Operand::Imm(n));
            }
            sel.emit(MInst::new(op_id(op), Width::W64, ops));
            true
        }
        InstKind::Sext(_) => {
            let dst = result_vreg(sel, mir, inst);
            let src = single_operand(sel, mir, inst);
            let src_ty = &mir.values[single_value(mir, inst)].ty;
            if *src_ty == Ty::Bool {
                // Bool true sign-extends to all ones, not 0xff.
                sel.emit(MInst::new(
                    op_id(Op::Zrldi),
                    Width::W64,
                    smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src)), Operand::Imm(56)],
                ));
                sel.emit(MInst::new(
                    op_id(Op::Neg),
                    result_width(mir, inst),
                    smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(dst))],
                ));
                return true;
            }
            let bits = scalar_bits_of(mir, single_value(mir, inst));
            let op = match bits {
                b if b <= 8 => Op::Sxtb,
                b if b <= 16 => Op::Sxth,
                b if b <= 32 => Op::Sxtw,
                _ => Op::MovRR,
            };
            sel.emit(MInst::new(op_id(op), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src))]));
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
                    if super::vmx::is_vector(&src_ty) {
                        sel.emit(MInst::new(op_id(Op::VStore), Width::W128, smallvec::smallvec![Operand::Reg(Reg::V(v)), Operand::Mem(dst_mem)]));
                    } else if matches!(src_ty, Ty::Float(_)) {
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
                    let (op, width) = if super::vmx::is_vector(&dst_ty) {
                        (Op::VLoad, Width::W128)
                    } else if matches!(dst_ty, Ty::Float(_)) {
                        check_no_quad(&dst_ty);
                        (Op::FLoad, float_width(mir, res))
                    } else {
                        (Op::Load, value_width(&dst_ty))
                    };
                    sel.emit(MInst::new(op_id(op), width, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(mem)]));
                    return true;
                }
            }
            let (dst, slot) = result_dest(sel, mir, inst);
            let src_v = single_value(mir, inst);
            let src = single_operand(sel, mir, inst);
            // Same-width integer/pointer casts were preassigned to the
            // source register: the identity needs no instruction.
            if dst == src && !matches!(mir.values[src_v].ty, Ty::Float(_)) {
                return true;
            }
            if super::vmx::is_vector(&mir.values[src_v].ty) && super::vmx::is_vector(&mir.values[mir.insts[inst].result.expect("cast has a result")].ty) {
                if dst != src {
                    sel.emit(MInst::new(
                        op_id(Op::VMovRR),
                        Width::W128,
                        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src)), Operand::Reg(Reg::V(src))],
                    ));
                }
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
            let width = if src_float || dst_float {
                let v = if src_float { src_v } else { mir.insts[inst].result.expect("cast has a result") };
                if matches!(mir.values[v].ty, Ty::Float(FloatKind::F32)) {
                    Width::W32
                } else {
                    Width::W64
                }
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
                store_width(mir, *addr, &ty),
                smallvec::smallvec![Operand::Reg(Reg::V(src)), Operand::Mem(mem)],
            ));
            true
        }
        InstKind::AtomicFence => {
            sel.emit(MInst::new(op_id(Op::Sync), Width::W64, smallvec::smallvec![]));
            true
        }
        InstKind::AtomicRmw { .. } | InstKind::AtomicCas { .. } => {
            panic!("glcc native backend: atomic read-modify-write is not yet supported")
        }
        InstKind::InlineAsm { .. } => {
            #[cfg(feature = "inline-asm")]
            super::asm::select_asm(sel, mir, inst);
            #[cfg(not(feature = "inline-asm"))]
            panic!("glcc native backend: inline asm is disabled in this build (glcc_codegen `inline-asm` feature)");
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
            // The old-style va_list is a single pointer.
            let w = ap_width(mir, *src);
            let tmp = sel.alloc_vreg();
            let sm = sel.mem_of(mir, *src);
            sel.emit(MInst::new(op_id(Op::Load), w, smallvec::smallvec![Operand::Reg(Reg::V(tmp)), Operand::Mem(sm)]));
            let dm = sel.mem_of(mir, *dst);
            sel.emit(MInst::new(op_id(Op::Store), w, smallvec::smallvec![Operand::Reg(Reg::V(tmp)), Operand::Mem(dm)]));
            true
        }
        InstKind::GetFramePointer => {
            let dst = result_vreg(sel, mir, inst);
            sel.emit(MInst::new(
                OpId::MOVE,
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::P(PReg::gpr(super::regs::R31)))],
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
            let src = single_value(mir, inst);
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
            adjust_sp(sel, -112);
            sel.emit(call);
            adjust_sp(sel, 112);
            true
        }
        InstKind::FAdd(..) | InstKind::FSub(..) | InstKind::FMul(..) | InstKind::FDiv(..) | InstKind::FNeg(_) if super::vmx::is_vector(&mir.values[single_value(mir, inst)].ty) => {
            if matches!(kind, InstKind::FNeg(_)) {
                super::vmx::unary_op(sel, mir, inst);
            } else {
                super::vmx::float_binop(sel, mir, inst);
            }
            true
        }
        InstKind::FAdd(..) | InstKind::FSub(..) | InstKind::FMul(..) | InstKind::FDiv(..) | InstKind::FNeg(_) => {
            let (op, a, b) = match kind {
                InstKind::FAdd(a, b) => (Op::FAddRR, Some(*a), Some(*b)),
                InstKind::FSub(a, b) => (Op::FSubRR, Some(*a), Some(*b)),
                InstKind::FMul(a, b) => (Op::FMulRR, Some(*a), Some(*b)),
                InstKind::FDiv(a, b) => (Op::FDivRR, Some(*a), Some(*b)),
                InstKind::FNeg(_) => (Op::FNeg, None, None),
                _ => unreachable!(),
            };
            let dst = result_vreg(sel, mir, inst);
            let width = float_width(mir, single_value(mir, inst));
            let mut ops = smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(single_operand(sel, mir, inst)))];
            if let (Some(a), Some(b)) = (a, b) {
                ops.push(Operand::Reg(Reg::V(sel.value_vreg(mir, a))));
                ops.push(Operand::Reg(Reg::V(sel.value_vreg(mir, b))));
                // Rebuild with the correct three-operand order.
                ops = smallvec::smallvec![
                    Operand::Reg(Reg::V(dst)),
                    Operand::Reg(Reg::V(sel.value_vreg(mir, a))),
                    Operand::Reg(Reg::V(sel.value_vreg(mir, b))),
                ];
            }
            sel.emit(MInst::new(op_id(op), width, ops));
            true
        }
        InstKind::Sqrt(_) => {
            let src_v = single_value(mir, inst);
            let dst = result_vreg(sel, mir, inst);
            let width = float_width(mir, src_v);
            let src = sel.value_vreg(mir, src_v);
            sel.emit(MInst::new(
                op_id(Op::FSqrt),
                width,
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src))],
            ));
            true
        }
        InstKind::Fcmp { pred, .. } => {
            if super::vmx::is_vector(&mir.values[mir.insts[inst].result.expect("fcmp result")].ty) {
                super::vmx::vec_fcmp(sel, mir, inst, *pred);
            } else {
                fcmp(sel, mir, inst);
            }
            true
        }
        InstKind::SItoF(_) | InstKind::UItoF(_) if super::vmx::is_vector(&mir.values[single_value(mir, inst)].ty) => {
            super::vmx::convert(sel, mir, inst, single_value(mir, inst));
            true
        }
        InstKind::SItoF(_) | InstKind::UItoF(_) => {
            let (dst, src) = (result_vreg(sel, mir, inst), single_operand(sel, mir, inst));
            let bits = scalar_bits_of(mir, single_value(mir, inst));
            let to_f32 = matches!(mir.values[mir.insts[inst].result.expect("cast has a result")].ty, Ty::Float(FloatKind::F32));
            let op = if matches!(kind, InstKind::SItoF(_)) { Op::Scvtf } else { Op::Ucvtf };
            sel.emit(MInst::new(
                op_id(op),
                if to_f32 { Width::W32 } else { Width::W64 },
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src)), Operand::Imm(bits as i64)],
            ));
            true
        }
        InstKind::SFtoI(_) | InstKind::UFtoI(_) if super::vmx::is_vector(&mir.values[single_value(mir, inst)].ty) => {
            super::vmx::convert(sel, mir, inst, single_value(mir, inst));
            true
        }
        InstKind::SFtoI(_) | InstKind::UFtoI(_) => {
            let (dst, src) = (result_vreg(sel, mir, inst), single_operand(sel, mir, inst));
            let dst_bits = scalar_bits_of(mir, mir.insts[inst].result.expect("cast has a result"));
            let src_bits = if is_f64(mir, single_value(mir, inst)) { 64 } else { 32 };
            let op = if matches!(kind, InstKind::SFtoI(_)) { Op::Fcvtzs } else { Op::Fcvtzus };
            sel.emit(MInst::new(
                op_id(op),
                if dst_bits <= 32 { Width::W32 } else { Width::W64 },
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src)), Operand::Imm(src_bits)],
            ));
            true
        }
        InstKind::Fptrunc(_) | InstKind::Fpext(_) if super::vmx::is_vector(&mir.values[single_value(mir, inst)].ty) => {
            super::vmx::convert(sel, mir, inst, single_value(mir, inst));
            true
        }
        InstKind::Fptrunc(_) => {
            let (dst, src) = (result_vreg(sel, mir, inst), single_operand(sel, mir, inst));
            sel.emit(MInst::new(
                op_id(Op::Frsp),
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src))],
            ));
            true
        }
        InstKind::Fpext(_) => {
            // Single-precision values are held in double format already.
            let (dst, src) = (result_vreg(sel, mir, inst), single_operand(sel, mir, inst));
            sel.emit(MInst::new(
                op_id(Op::FMovRR),
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src))],
            ));
            true
        }
        InstKind::Load { addr, .. } => {
            let res = mir.insts[inst].result.expect("load has a result");
            let ty = mir.values[res].ty.clone();
            check_no_quad(&ty);
            if super::vmx::is_vector(&ty) {
                let dst = result_vreg(sel, mir, inst);
                let mem = sel.mem_of(mir, *addr);
                sel.emit(MInst::new(op_id(Op::VLoad), Width::W128, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(mem)]));
                return true;
            }
            if matches!(ty, Ty::Float(_)) {
                let dst = result_vreg(sel, mir, inst);
                let mem = sel.mem_of(mir, *addr);
                sel.emit(MInst::new(
                    op_id(Op::FLoad),
                    float_width(mir, res),
                    smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(mem)],
                ));
                return true;
            }
            if ty.is_aggregate() {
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
            check_no_quad(&ty);
            if super::vmx::is_vector(&ty) {
                let v = sel.value_vreg(mir, *val);
                let mem = sel.mem_of(mir, *addr);
                sel.emit(MInst::new(op_id(Op::VStore), Width::W128, smallvec::smallvec![Operand::Reg(Reg::V(v)), Operand::Mem(mem)]));
                return true;
            }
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
                store_width(mir, *addr, &ty),
                smallvec::smallvec![Operand::Reg(Reg::V(src)), Operand::Mem(mem)],
            ));
            true
        }
        InstKind::ExtractValue { agg, index } => {
            let res = mir.insts[inst].result.expect("extractvalue has a result");
            let agg_ty = mir.values[*agg].ty.clone();
            let (off, field_ty) = crate::sel::aggregate_field(&agg_ty, *index);
            check_no_quad(&field_ty);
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
                let mem = crate::machine::MemOperand {
                    disp: base.disp + off as i64,
                    ..base
                };
                if super::vmx::is_vector(&field_ty) {
                    sel.emit(MInst::new(op_id(Op::VLoad), Width::W128, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(mem)]));
                } else if matches!(field_ty, Ty::Float(_)) {
                    let width = if matches!(field_ty, Ty::Float(FloatKind::F64)) { Width::W64 } else { Width::W32 };
                    sel.emit(MInst::new(op_id(Op::FLoad), width, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(mem)]));
                } else {
                    sel.emit(MInst::new(
                        op_id(Op::Load),
                        value_width(&field_ty),
                        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(mem)],
                    ));
                }
            }
            true
        }
        InstKind::InsertValue { agg, elem, index } => {
            let res = mir.insts[inst].result.expect("insertvalue has a result");
            let agg_ty = mir.values[*agg].ty.clone();
            let (off, field_ty) = crate::sel::aggregate_field(&agg_ty, *index);
            check_no_quad(&field_ty);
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
                if super::vmx::is_vector(&field_ty) {
                    sel.emit(MInst::new(
                        op_id(Op::VStore),
                        Width::W128,
                        smallvec::smallvec![Operand::Reg(Reg::V(v)), Operand::Mem(field_dst)],
                    ));
                } else if matches!(field_ty, Ty::Float(_)) {
                    let width = if matches!(field_ty, Ty::Float(FloatKind::F64)) { Width::W64 } else { Width::W32 };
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
        InstKind::Add(..) | InstKind::Sub(..) | InstKind::And(..) | InstKind::Or(..) | InstKind::Xor(..) | InstKind::Mul(..) => {
            alu(sel, mir, inst);
            true
        }
        InstKind::Shl(..) | InstKind::LShr(..) | InstKind::AShr(..) => {
            shift(sel, mir, inst);
            true
        }
        InstKind::Neg(_) if super::vmx::is_vector(&mir.values[single_value(mir, inst)].ty) => {
            super::vmx::unary_op(sel, mir, inst);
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
        InstKind::Not(_) if super::vmx::is_vector(&mir.values[single_value(mir, inst)].ty) => {
            super::vmx::unary_op(sel, mir, inst);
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
        InstKind::Bswap(_) if super::vmx::is_vector(&mir.values[single_value(mir, inst)].ty) => {
            let src_v = single_value(mir, inst);
            let (elem, lanes) = super::vmx::elem_of(&mir.values[src_v].ty);
            if elem.size_bytes() < 4 {
                panic!("glcc native backend: vector bswap of {}-byte lanes is not yet supported on ppc64", elem.size_bytes());
            }
            let dst = result_vreg(sel, mir, inst);
            let width = super::vmx::elem_width(&elem);
            super::vmx::scalarize_unary_into(sel, dst, src_v, mir, &elem, &elem, lanes, |sel, x| {
                let r = sel.alloc_vreg();
                sel.emit(MInst::new(op_id(Op::Bswap), width, smallvec::smallvec![Operand::Reg(Reg::V(r)), Operand::Reg(Reg::V(x))]));
                r
            });
            true
        }
        InstKind::Bswap(_) => {
            let dst = result_vreg(sel, mir, inst);
            let src = single_operand(sel, mir, inst);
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
        InstKind::Splat(scalar) => {
            super::vmx::splat(sel, mir, inst, *scalar);
            true
        }
        InstKind::ExtractLane { vec, lane } => {
            super::vmx::extract_lane(sel, mir, inst, *vec, *lane);
            true
        }
        InstKind::ShuffleVector { lhs, rhs, lanes } => {
            super::vmx::shuffle(sel, mir, inst, *lhs, *rhs, lanes);
            true
        }
        _ => panic!("glcc native backend: cannot select {:?} on ppc64", kind),
    }
}

fn select(sel: &mut FuncSel, mir: &Function, inst: Inst, cond: glcc_mir::Value, then_val: glcc_mir::Value, else_val: glcc_mir::Value) {
    if super::vmx::is_vector(&mir.values[mir.insts[inst].result.expect("select has a result")].ty) {
        super::vmx::vec_select(sel, mir, inst, cond, then_val, else_val);
        return;
    }
    // Aggregate arms are slot addresses: Sel picks the chosen address
    // into a temp, then its bytes land in the result slot.
    {
        let result_ty = mir.values[mir.insts[inst].result.expect("select has a result")].ty.clone();
        if result_ty.is_aggregate() {
            let (dst, slot) = result_dest(sel, mir, inst);
            let then_vr = sel.value_vreg(mir, then_val);
            let else_vr = sel.value_vreg(mir, else_val);
            let bit = cond_cc(sel, mir, cond);
            sel.emit(MInst::new(
                op_id(Op::Sel),
                Width::W64,
                smallvec::smallvec![
                    Operand::Reg(Reg::V(dst)),
                    Operand::Reg(Reg::V(then_vr)),
                    Operand::Reg(Reg::V(else_vr)),
                    Operand::Imm(bit as i64)
                ],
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
    let then_vr = sel.value_vreg(mir, then_val);
    let else_vr = sel.value_vreg(mir, else_val);
    if matches!(mir.values[mir.insts[inst].result.expect("select has a result")].ty, Ty::Float(_)) {
        let width = if is_f64(mir, then_val) { Width::W64 } else { Width::W32 };
        let bit = if let Some((pred, a, b)) = fusable_fcmp(sel, mir, cond) {
            let fa = sel.value_vreg(mir, a);
            let fb = sel.value_vreg(mir, b);
            sel.emit(MInst::new(op_id(Op::FCmp), width, smallvec::smallvec![Operand::Reg(Reg::V(fa)), Operand::Reg(Reg::V(fb))]));
            cond_bit(sel, pred)
        } else {
            cond_cc(sel, mir, cond)
        };
        let g_then = sel.alloc_vreg();
        let g_else = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::VecToGpr),
            width,
            smallvec::smallvec![Operand::Reg(Reg::V(g_then)), Operand::Reg(Reg::V(then_vr))],
        ));
        sel.emit(MInst::new(
            op_id(Op::VecToGpr),
            width,
            smallvec::smallvec![Operand::Reg(Reg::V(g_else)), Operand::Reg(Reg::V(else_vr))],
        ));
        let g_res = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::Sel),
            Width::W64,
            smallvec::smallvec![
                Operand::Reg(Reg::V(g_res)),
                Operand::Reg(Reg::V(g_then)),
                Operand::Reg(Reg::V(g_else)),
                Operand::Imm(bit as i64)
            ],
        ));
        sel.emit(MInst::new(
            op_id(Op::GprToVec),
            width,
            smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(g_res))],
        ));
        return;
    }
    let bit = cond_cc(sel, mir, cond);
    sel.emit(MInst::new(
        op_id(Op::Sel),
        result_width(mir, inst),
        smallvec::smallvec![
            Operand::Reg(Reg::V(dst)),
            Operand::Reg(Reg::V(then_vr)),
            Operand::Reg(Reg::V(else_vr)),
            Operand::Imm(bit as i64)
        ],
    ));
}

fn reg_by_name_generic(name: &str, reginfo: &crate::isa::RegInfo) -> crate::machine::PReg {
    reginfo
        .pregs
        .iter()
        .find(|info| info.name == name)
        .map(|info| info.preg)
        .unwrap_or_else(|| panic!("glcc native backend: register variable `{name}` is not a known register on this target"))
}
