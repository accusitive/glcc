use glcc_mir::{Const, Def, Function, Inst, InstKind, Value};

use crate::machine::{MInst, Operand, PReg, Reg, SymOperand, SymTarget, Width};
use crate::sel::{FuncSel, is_f64, is_wide_float, result_dest, result_vreg, result_width, scalar_bits_of, single_operand, single_value, store_result, value_width};

use super::arith::{divide, mulh};
#[cfg(feature = "inline-asm")]
use super::asm::select_asm;
use super::call::call;
use super::cond::{emit_icmp, icc, select_cc};
use super::float::{fabs, fcmp, fneg, load_float, store_float, uf_to_i, wide_float_binop, wide_float_conv, wide_float_fcmp, wide_float_unop, widen_sse};
use super::mem::{addr, copy_bytes, gep, mem_intrinsic, memset_inline};
use super::regs;
use super::tables::{Op, op_id};
use super::vaarg::{va_arg, va_start};

/// Whether a MIR value is produced directly by a load. Two-address
/// FP binops tie their destination to the left operand, so for the
/// commutative forms selection prefers the loaded operand on the
/// left: it lands in the destination register with no copy of the
/// other operand.
pub(super) fn is_load_value(mir: &Function, v: Value) -> bool {
    matches!(&mir.values[v].def, Def::Inst(i) if matches!(mir.insts[*i].kind, InstKind::Load { .. }))
}

/// Whether a MIR value is produced directly by an int-to-float
/// conversion. Accumulating a long FP chain into a `cvtsi2sd`
/// destination register serializes on Zen3 (the next iteration's
/// conversion waits on the chain's last reader), so commutative FP
/// binops tie their destination to the other operand instead.
pub(super) fn is_convert_value(mir: &Function, v: Value) -> bool {
    matches!(&mir.values[v].def, Def::Inst(i) if matches!(mir.insts[*i].kind, InstKind::SItoF(_) | InstKind::UItoF(_)))
}

/// The displacement `v` contributes if it is an integer constant that
/// fits a disp32 field at `width`: any 32-bit constant (wrapped) for a
/// 32-bit add, a sign-extended i32-range constant for a 64-bit one.
/// `Outer::None` means `v` is not a constant; `Inner::None` means it is
/// one but cannot be a displacement.
fn lea_disp(mir: &Function, v: Value, width: Width) -> Option<Option<i64>> {
    match &mir.values[v].def {
        Def::Const(Const::Int { value, .. }) => Some(if width == Width::W32 {
            Some((*value as u32 as i32) as i64)
        } else if *value >= i32::MIN as i128 && *value <= i32::MAX as i128 {
            Some(*value as i64)
        } else {
            None
        }),
        Def::Const(Const::Null) => Some(Some(0)),
        _ => None,
    }
}

/// `a + b` (or `a - const`) as one `lea`, when the shape permits. The
/// ALU patterns tie the destination to the left operand, so a register
/// add often costs a copy the allocator cannot forward away; `lea`
/// computes the sum in the destination register directly and frees the
/// allocation. The low bits of a sum depend only on the low bits of its
/// inputs, so the 32-bit form is exact even when the upper halves of
/// the operand registers hold garbage.
///
/// Returns false where the pattern forms win or `lea` cannot express
/// the operation: results narrower than 32 bits (no narrow `lea`), a
/// constant outside disp32 range, two constants, a register
/// subtrahend, or a single-use load operand (the peephole folds that
/// load into the `add`'s memory operand instead).
fn add_via_lea(sel: &mut FuncSel, mir: &Function, inst: Inst, a: Value, b: Value, sub: bool) -> bool {
    let width = result_width(mir, inst);
    if !matches!(width, Width::W32 | Width::W64) {
        return false;
    }
    let result = mir.insts[inst].result.expect("add/sub has a result");
    if !matches!(mir.values[result].ty, glcc_mir::Ty::Int { .. } | glcc_mir::Ty::Ptr { .. }) {
        return false;
    }
    for v in [a, b] {
        if !matches!(mir.values[v].ty, glcc_mir::Ty::Int { .. } | glcc_mir::Ty::Ptr { .. }) {
            return false;
        }
        if is_load_value(mir, v) && sel.use_count(v) == 1 {
            return false;
        }
    }
    let a_disp = lea_disp(mir, a, width);
    let b_disp = lea_disp(mir, b, width);
    // A slot address serves directly as the lea base; anything else
    // (including a slot address in the index) goes through a vreg.
    let base_reg = |sel: &mut FuncSel, v: Value| match sel.value_loc(mir, v) {
        crate::sel::ValLoc::Slot(s) => Reg::FI(s),
        crate::sel::ValLoc::Reg(vr) => Reg::V(vr),
    };
    let mem = if sub {
        let (Some(Some(disp)), None) = (b_disp, a_disp) else { return false };
        let disp = if width == Width::W32 {
            (disp as i32).wrapping_neg() as i64
        } else if disp == i32::MIN as i64 {
            return false;
        } else {
            -disp
        };
        crate::machine::MemOperand {
            base: Some(base_reg(sel, a)),
            index: None,
            scale: 0,
            disp,
            sym: None,
        }
    } else {
        match (a_disp, b_disp) {
            (None, None) => crate::machine::MemOperand {
                base: Some(base_reg(sel, a)),
                index: Some(Reg::V(sel.value_vreg(mir, b))),
                scale: 0,
                disp: 0,
                sym: None,
            },
            (None, Some(Some(disp))) => crate::machine::MemOperand {
                base: Some(base_reg(sel, a)),
                index: None,
                scale: 0,
                disp,
                sym: None,
            },
            (Some(Some(disp)), None) => crate::machine::MemOperand {
                base: Some(base_reg(sel, b)),
                index: None,
                scale: 0,
                disp,
                sym: None,
            },
            _ => return false,
        }
    };
    let dst = result_vreg(sel, mir, inst);
    sel.emit(MInst::new(op_id(Op::Lea), width, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(mem)]));
    true
}

/// Materialize a fused `icmp` (see `sel::premark_fused_compares`:
/// its only use is this extension) as `xor` + compare + `setcc` into
/// `dst`, in that order: the 32-bit xor zeroes the whole register
/// (upper half included), then the compare sets flags, then `setcc`
/// writes the low byte. Returns false when `src` is not a fused icmp.
fn fused_icmp_into_dst(sel: &mut FuncSel, mir: &Function, src: Value, dst: crate::machine::VReg) -> bool {
    if !sel.is_fused(src) {
        return false;
    }
    let Def::Inst(cmp) = mir.values[src].def else { return false };
    let InstKind::Icmp { pred, .. } = mir.insts[cmp].kind else { return false };
    // The xor defines a fresh temporary (one SSA definition per
    // vreg); `SetccZ`'s tied operand forces the result into the same
    // physical register, so the byte write lands in a cleared byte.
    let zero = sel.alloc_vreg();
    sel.emit(MInst::new(op_id(Op::XorSelf), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(zero))]));
    let cc = emit_icmp(sel, mir, cmp, pred);
    sel.emit(MInst::new(op_id(Op::SetccZ), Width::W8, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(zero)), Operand::Imm(cc as i64)]));
    true
}

pub(super) fn inst_hook(sel: &mut FuncSel, mir: &Function, inst: Inst) -> bool {
    if super::vector::handles(mir, inst) {
        return super::vector::select(sel, mir, inst);
    }
    let kind = &mir.insts[inst].kind;
    match kind {
        // The slot is preassigned in `FuncSel::new`; the address is
        // rematerialized at each use by `value_vreg`.
        InstKind::Alloca { .. } => true,
        InstKind::DynamicAlloca { size } => {
            dynamic_alloca(sel, mir, inst, *size);
            true
        }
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
            let cc = emit_icmp(sel, mir, inst, *pred);
            let (dst, slot) = result_dest(sel, mir, inst);
            sel.emit(MInst::new(
                op_id(Op::Setcc),
                Width::W8,
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Imm(cc as i64)],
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
            // Sub-register copy: the encoder's width picks the move.
            sel.emit(MInst::new(
                op_id(Op::MovRR),
                result_width(mir, inst),
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src))],
            ));
            true
        }
        // `BSWAP r16` (66 0F C8+r) does not swap the low word on
        // x86 — it zeroes it — so the 16-bit byte swap is a rotate
        // by 8, matching what GCC emits for `__builtin_bswap16`.
        InstKind::Bswap(_) if result_width(mir, inst) == Width::W16 => {
            let dst = result_vreg(sel, mir, inst);
            let src = single_operand(sel, mir, inst);
            let tmp = sel.alloc_vreg();
            sel.emit(MInst::new(
                op_id(Op::MovRR),
                Width::W16,
                smallvec::smallvec![Operand::Reg(Reg::V(tmp)), Operand::Reg(Reg::V(src))],
            ));
            sel.emit(MInst::new(
                op_id(Op::RolI),
                Width::W16,
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(tmp)), Operand::Imm(8)],
            ));
            true
        }
        InstKind::Zext(_) => {
            let dst = result_vreg(sel, mir, inst);
            if fused_icmp_into_dst(sel, mir, single_value(mir, inst), dst) {
                return true;
            }
            // Fused load: emit the widened load form directly.
            let src_val = single_value(mir, inst);
            if sel.is_fused(src_val)
                && let Def::Inst(li) = mir.values[src_val].def
                && let InstKind::Load { addr, .. } = mir.insts[li].kind
            {
                let mem = sel.mem_of(mir, addr);
                let src_bits = scalar_bits_of(mir, src_val);
                let (op, width) = match src_bits {
                    b if b <= 8 => (Op::Movzx8, result_width(mir, inst)),
                    b if b <= 16 => (Op::Movzx16, result_width(mir, inst)),
                    _ => (Op::Load, Width::W32),
                };
                sel.emit(MInst::new(op_id(op), width, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(mem)]));
                return true;
            }
            let src = single_operand(sel, mir, inst);
            let src_bits = scalar_bits_of(mir, single_value(mir, inst));
            let op = match src_bits {
                b if b <= 8 => Op::Movzx8,
                b if b <= 16 => Op::Movzx16,
                _ => Op::MovRR,
            };
            // The width is the destination's: at W64 the encoder sets
            // REX.W and the movzx fills the whole register, which a
            // 64-bit consumer (shifts, div) relies on.
            let width = result_width(mir, inst);
            sel.emit(MInst::new(op_id(op), width, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src))]));
            true
        }
        InstKind::Sext(_) => {
            let dst = result_vreg(sel, mir, inst);
            let src_val = single_value(mir, inst);
            // `sext(zext(icmp))`: the zext already landed 0/1 in a
            // zeroed register, and sign-extending 0/1 is the identity.
            if let Def::Inst(z) = mir.values[src_val].def
                && let InstKind::Zext(inner) = mir.insts[z].kind
                && sel.is_fused(inner)
            {
                let zr = sel.value_vreg(mir, src_val);
                sel.set_reg(mir.insts[inst].result.expect("sext has a result"), zr);
                return true;
            }
            // `sext` of a fused bool: 0/1 in a zeroed register, negated
            // into a fresh tied temporary the result aliases.
            if mir.values[src_val].ty == glcc_mir::Ty::Bool && fused_icmp_into_dst(sel, mir, src_val, dst) {
                let negated = sel.alloc_vreg();
                sel.emit(MInst::new(op_id(Op::Neg), result_width(mir, inst), smallvec::smallvec![Operand::Reg(Reg::V(negated)), Operand::Reg(Reg::V(dst))]));
                sel.set_reg(mir.insts[inst].result.expect("sext has a result"), negated);
                return true;
            }
            // Fused load: emit the widened load form directly.
            if sel.is_fused(src_val)
                && let Def::Inst(li) = mir.values[src_val].def
                && let InstKind::Load { addr, .. } = mir.insts[li].kind
            {
                let mem = sel.mem_of(mir, addr);
                let src_bits = scalar_bits_of(mir, src_val);
                let op = match src_bits {
                    b if b <= 8 => Op::Movsx8,
                    b if b <= 16 => Op::Movsx16,
                    _ => Op::Movsxd,
                };
                sel.emit(MInst::new(op_id(op), result_width(mir, inst), smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(mem)]));
                return true;
            }
            let src = single_operand(sel, mir, inst);
            let src_ty = &mir.values[single_value(mir, inst)].ty;
            // A Bool is one bit: sign-extending true means all ones,
            // not `movsx` of the 0/1 byte.
            if *src_ty == glcc_mir::Ty::Bool {
                // Canonicalize the 0/1 byte first: `setcc` leaves the
                // upper bits alone and `neg` reads the result width.
                // The zero-extended value is a fresh vreg so `neg`'s
                // in-place def does not redefine it.
                let zero_ext = sel.alloc_vreg();
                sel.emit(MInst::new(
                    op_id(Op::Movzx8),
                    result_width(mir, inst),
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
            let op = match src_bits {
                b if b <= 8 => Op::Movsx8,
                b if b <= 16 => Op::Movsx16,
                _ => Op::Movsxd,
            };
            let width = result_width(mir, inst);
            sel.emit(MInst::new(op_id(op), width, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src))]));
            true
        }
        InstKind::Clz(v) | InstKind::Ctz(v) => {
            let dst = result_vreg(sel, mir, inst);
            let src = sel.value_vreg(mir, *v);
            let bits = scalar_bits_of(mir, *v);
            // bsr/bsf are 16/32/64-bit only and read the whole operand,
            // so narrow values are zero-extended first and the count is
            // corrected back to the source width.
            let (work, work_bits) = if bits <= 8 {
                let t = sel.alloc_vreg();
                sel.emit(MInst::new(
                    op_id(Op::Movzx8),
                    Width::W32,
                    smallvec::smallvec![Operand::Reg(Reg::V(t)), Operand::Reg(Reg::V(src))],
                ));
                (t, 32)
            } else if bits <= 16 {
                let t = sel.alloc_vreg();
                sel.emit(MInst::new(
                    op_id(Op::Movzx16),
                    Width::W32,
                    smallvec::smallvec![Operand::Reg(Reg::V(t)), Operand::Reg(Reg::V(src))],
                ));
                (t, 32)
            } else {
                (src, bits)
            };
            let width = if work_bits == 64 { Width::W64 } else { Width::W32 };
            let scanned = sel.alloc_vreg();
            let op = if matches!(kind, InstKind::Clz(_)) { Op::Bsr } else { Op::Bsf };
            sel.emit(MInst::new(op_id(op), width, smallvec::smallvec![Operand::Reg(Reg::V(scanned)), Operand::Reg(Reg::V(work))]));
            let count = if matches!(kind, InstKind::Clz(_)) {
                let inverted = sel.alloc_vreg();
                sel.emit(MInst::new(
                    op_id(Op::XorI),
                    width,
                    smallvec::smallvec![Operand::Reg(Reg::V(inverted)), Operand::Reg(Reg::V(scanned)), Operand::Imm(i64::from(work_bits - 1))],
                ));
                if bits < 32 {
                    let adjusted = sel.alloc_vreg();
                    sel.emit(MInst::new(
                        op_id(Op::SubI),
                        width,
                        smallvec::smallvec![Operand::Reg(Reg::V(adjusted)), Operand::Reg(Reg::V(inverted)), Operand::Imm(i64::from(32 - bits))],
                    ));
                    adjusted
                } else {
                    inverted
                }
            } else {
                scanned
            };
            sel.emit(MInst::new(
                op_id(Op::MovRR),
                result_width(mir, inst),
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(count))],
            ));
            true
        }
        InstKind::Popcnt(v) => {
            let dst = result_vreg(sel, mir, inst);
            let src = sel.value_vreg(mir, *v);
            let bits = scalar_bits_of(mir, *v);
            // `popcnt` is 32/64-bit only; narrow values zero-extend
            // first (the count is unaffected).
            let (work, work_bits) = if bits <= 8 {
                let t = sel.alloc_vreg();
                sel.emit(MInst::new(
                    op_id(Op::Movzx8),
                    Width::W32,
                    smallvec::smallvec![Operand::Reg(Reg::V(t)), Operand::Reg(Reg::V(src))],
                ));
                (t, 32)
            } else if bits <= 16 {
                let t = sel.alloc_vreg();
                sel.emit(MInst::new(
                    op_id(Op::Movzx16),
                    Width::W32,
                    smallvec::smallvec![Operand::Reg(Reg::V(t)), Operand::Reg(Reg::V(src))],
                ));
                (t, 32)
            } else {
                (src, bits)
            };
            let width = if work_bits == 64 { Width::W64 } else { Width::W32 };
            sel.emit(MInst::new(
                op_id(Op::Popcnt),
                width,
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(work))],
            ));
            true
        }
        InstKind::PtrToInt(_) | InstKind::IntToPtr(_) | InstKind::Bitcast(_) => {
            // The `fabs` integer chain collapses to one masked AND.
            if sel.isa.fuse_fabs()
                && let Some(shape) = crate::sel::fabs_shape(mir, inst)
                && sel.is_fused(shape.chain[2])
            {
                return fabs(sel, mir, inst);
            }
            // Aggregate operands have no register form: a cast to an
            // aggregate result writes the source bits into its slot,
            // and a cast from an aggregate source loads the result
            // bits out of the source's slot. Moving registers instead
            // would redefine the slot-address register `result_vreg`
            // defines with a `lea` (or read that address as the value).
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
                    if matches!(src_ty, glcc_mir::Ty::Float(glcc_mir::FloatKind::F32 | glcc_mir::FloatKind::F64)) {
                        store_float(sel, mir, res, src_v0);
                    } else if matches!(src_ty, glcc_mir::Ty::Vector { .. }) {
                        let v = sel.value_vreg(mir, src_v0);
                        sel.emit(MInst::new(op_id(Op::MovupsS), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(v)), Operand::Mem(dst_mem)]));
                    } else {
                        let v = sel.value_vreg(mir, src_v0);
                        sel.emit(MInst::new(op_id(Op::Store), value_width(&src_ty), smallvec::smallvec![Operand::Reg(Reg::V(v)), Operand::Mem(dst_mem)]));
                    }
                    return true;
                }
                if src_ty.is_aggregate() && !crate::sel::is_wide_float(&src_ty) && !crate::sel::is_wide_float(&dst_ty) {
                    let dst = result_vreg(sel, mir, inst);
                    let mem = sel.mem_of(mir, src_v0);
                    let (op, width) = match &dst_ty {
                        glcc_mir::Ty::Float(glcc_mir::FloatKind::F64) => (Op::MovsdL, Width::W64),
                        glcc_mir::Ty::Float(_) => (Op::MovssL, Width::W32),
                        glcc_mir::Ty::Vector { .. } => (Op::MovupsL, Width::W64),
                        _ => (Op::Load, value_width(&dst_ty)),
                    };
                    sel.emit(MInst::new(op_id(op), width, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(mem)]));
                    return true;
                }
            }
            let dst = result_vreg(sel, mir, inst);
            let src_v = single_value(mir, inst);
            let src = single_operand(sel, mir, inst);
            // Wide-float <-> aggregate bitcasts (F80/F128 to/from
            // i128 limbs after wide-int legalization) reinterpret
            // the full 16-byte pattern through memory; the scalar
            // GPR/XMM moves below would carry only the low qword
            // (in the aggregate direction, the slot address).
            {
                let src_ty = &mir.values[src_v].ty;
                let dst_ty = &mir.values[mir.insts[inst].result.expect("cast has a result")].ty;
                if crate::sel::is_wide_float(src_ty) && !matches!(dst_ty, glcc_mir::Ty::Float(_)) {
                    let dst_mem = sel.mem_of(mir, mir.insts[inst].result.expect("cast has a result"));
                    sel.emit(MInst::new(op_id(Op::MovupsS), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(src)), Operand::Mem(dst_mem)]));
                    return true;
                }
                if crate::sel::is_wide_float(dst_ty) && !matches!(src_ty, glcc_mir::Ty::Float(_)) {
                    let src_mem = sel.mem_of(mir, src_v);
                    sel.emit(MInst::new(op_id(Op::MovupsL), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(src_mem)]));
                    return true;
                }
            }
            // Same-width integer/pointer casts were preassigned to the
            // source register: the identity needs no instruction.
            if dst == src && !matches!(mir.values[src_v].ty, glcc_mir::Ty::Float(_)) {
                return true;
            }
            // Float<->integer bitcasts ride the GPR/XMM bit moves.
            let src_float = matches!(mir.values[src_v].ty, glcc_mir::Ty::Float(_));
            let dst_float = matches!(mir.values[mir.insts[inst].result.expect("cast has a result")].ty, glcc_mir::Ty::Float(_));
            let op = match (src_float, dst_float) {
                (false, false) => Op::MovRR,
                (true, false) => Op::MovqX2G,
                (false, true) => Op::MovqG2X,
                (true, true) => {
                    let op = if is_f64(mir, src_v) { Op::MovsdL } else { Op::MovssL };
                    sel.emit(MInst::new(op_id(op), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src))]));
                    return true;
                }
            };
            // Integer-to-integer moves use the result width (a
            // 32-bit move zero-extends and is a byte shorter);
            // the GPR/XMM bit moves are always 64-bit.
            let width = if op == Op::MovRR { result_width(mir, inst) } else { Width::W64 };
            sel.emit(MInst::new(op_id(op), width, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src))]));
            true
        }
        InstKind::Memcpy { dst, src, len } => {
            if *len <= 32 {
                // Small fixed copy: chunked loads/stores beat a PLT
                // call (and the frame a call forces in a leaf).
                // Unaligned chunk accesses stay within the object,
                // which is architectural on x86-64.
                let dmem = sel.mem_of(mir, *dst);
                let smem = sel.mem_of(mir, *src);
                copy_bytes(sel, &dmem, &smem, *len, 8);
                if mir.insts[inst].result.is_some() {
                    let rv = result_vreg(sel, mir, inst);
                    let dv = sel.value_vreg(mir, *dst);
                    sel.emit(MInst::new(crate::machine::OpId::MOVE, Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(rv)), Operand::Reg(Reg::V(dv))]));
                }
            } else {
                mem_intrinsic(sel, mir, inst, "memcpy", &[*dst, *src], Some((*len as i64, 0)));
            }
            true
        }
        InstKind::Memset { dst, byte, len } => {
            if *len <= 32 {
                let dmem = sel.mem_of(mir, *dst);
                memset_inline(sel, &dmem, *byte, *len);
                if mir.insts[inst].result.is_some() {
                    let rv = result_vreg(sel, mir, inst);
                    let dv = sel.value_vreg(mir, *dst);
                    sel.emit(MInst::new(crate::machine::OpId::MOVE, Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(rv)), Operand::Reg(Reg::V(dv))]));
                }
            } else {
                // The byte is a constant, not a MIR value; it rides in
                // `extra` and mem_intrinsic materializes it into slot 1.
                mem_intrinsic(sel, mir, inst, "memset", &[*dst], Some((*len as i64, *byte as i64)));
            }
            true
        }
        // Relaxed/seqcst scalar load and store are plain moves on
        // x86-64; a full fence is mfence.
        InstKind::AtomicLoad { addr } => {
            let res = mir.insts[inst].result.expect("atomic load has a result");
            if matches!(mir.values[res].ty, glcc_mir::Ty::Float(_)) {
                panic!("glcc native backend: atomic float load is not yet supported");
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
        InstKind::AtomicStore { addr, val } => {
            let ty = mir.values[*val].ty.clone();
            if matches!(ty, glcc_mir::Ty::Float(_)) {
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
            sel.emit(MInst::new(op_id(Op::Mfence), Width::W64, smallvec::smallvec![]));
            true
        }
        InstKind::AtomicCas { addr, expected, replacement } => {
            // CMPXCHG compares RAX with memory and stores the
            // replacement only on equality; RAX keeps the old value
            // either way, which is the MIR result.
            let result = mir.insts[inst].result.expect("atomic cas has a result");
            let width = value_width(&mir.values[result].ty);
            let dst = result_vreg(sel, mir, inst);
            let expected = sel.value_vreg(mir, *expected);
            let replacement = sel.value_vreg(mir, *replacement);
            let mem = sel.mem_of(mir, *addr);
            sel.emit(MInst::new(
                op_id(Op::Cmpxchg),
                width,
                smallvec::smallvec![
                    Operand::Reg(Reg::V(dst)),
                    Operand::Reg(Reg::V(expected)),
                    Operand::Reg(Reg::V(replacement)),
                    Operand::Mem(mem),
                ],
            ));
            true
        }
        InstKind::AtomicRmw { op, addr, val } => {
            atomic_rmw(sel, mir, inst, *op, *addr, *val);
            true
        }
        InstKind::InlineAsm { .. } => {
            #[cfg(feature = "inline-asm")]
            select_asm(sel, mir, inst);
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
            // SysV's tag is three 8-byte words; Win64's va_list is a
            // single pointer.
            let words = if sel.isa.abi().va_register_save_area() { 3 } else { 1 };
            for k in 0..words {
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
            // With the frame-pointer prologue in place, rbp holds the
            // caller-frame base, which is exactly what
            // __builtin_frame_address(0) asks for.
            let dst = result_vreg(sel, mir, inst);
            sel.emit(MInst::new(
                op_id(Op::MovRR),
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::P(PReg::gpr(regs::RBP)))],
            ));
            true
        }
        InstKind::ReadRegister { reg } => {
            let preg = reg_by_name_generic(reg, &super::tables::REGINFO);
            let dst = result_vreg(sel, mir, inst);
            sel.emit(MInst::new(
                op_id(Op::MovRR),
                result_width(mir, inst),
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::P(preg))],
            ));
            true
        }
        InstKind::WriteRegister { reg, val } => {
            let preg = reg_by_name_generic(reg, &super::tables::REGINFO);
            let src = sel.value_vreg(mir, *val);
            sel.emit(MInst::new(
                op_id(Op::MovRR),
                value_width(&mir.values[*val].ty),
                smallvec::smallvec![Operand::Reg(Reg::P(preg)), Operand::Reg(Reg::V(src))],
            ));
            true
        }
        InstKind::EhTypeId { typeinfo } => {
            // The selector is the clause's 1-based position in the LSDA
            // type table, which holds only catch and catch-all entries in
            // landing-pad clause order (cleanups are actions, not types).
            let mut index = 0u64;
            let mut found = None;
            'outer: for block in mir.blocks.iter() {
                let Some(clauses) = &block.lpad else { continue };
                for clause in clauses {
                    match clause {
                        glcc_mir::LpadClause::Catch(global) => {
                            index += 1;
                            if *global == *typeinfo {
                                found = Some(index);
                                break 'outer;
                            }
                        }
                        glcc_mir::LpadClause::CatchAll => index += 1,
                        glcc_mir::LpadClause::Cleanup => {}
                    }
                }
            }
            let selector = found.unwrap_or_else(|| panic!("eh.typeid for a typeinfo this function never catches"));
            let dst = result_vreg(sel, mir, inst);
            sel.emit(MInst::new(
                sel.isa.const_move_op(selector as i64),
                Width::W32,
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Imm(selector as i64)],
            ));
            true
        }
        InstKind::Ceil(_) | InstKind::Floor(_) => {
            // Baseline x86-64 has no rounding instruction (SSE4.1's
            // roundss is not assumed), so these go through libm.
            let src = single_value(mir, inst);
            if is_wide_float(&mir.values[src].ty) {
                return wide_float_unop(sel, mir, inst);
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
            let mut call = MInst::new(op_id(Op::Call), Width::W64, ops);
            call.call_args = Some(smallvec::smallvec![sel.isa.abi().vec_arg_regs()[0]]);
            sel.emit(call);
            true
        }
        InstKind::FAdd(..) | InstKind::FSub(..) | InstKind::FMul(..) | InstKind::FDiv(..) | InstKind::FNeg(_) => {
            if is_wide_float(&mir.values[single_value(mir, inst)].ty) {
                return if matches!(kind, InstKind::FNeg(_)) {
                    fneg(sel, mir, inst)
                } else {
                    wide_float_binop(sel, mir, inst)
                };
            }
            let (op, a, b) = match kind {
                InstKind::FAdd(a, b) => (Op::AddSS, *a, *b),
                InstKind::FSub(a, b) => (Op::SubSS, *a, *b),
                InstKind::FMul(a, b) => (Op::MulSS, *a, *b),
                InstKind::FDiv(a, b) => (Op::DivSS, *a, *b),
                InstKind::FNeg(_) => return fneg(sel, mir, inst),
                _ => unreachable!(),
            };
            // Commutative: prefer a loaded left operand (see
            // `is_load_value`), and never tie the destination to an
            // int-to-float conversion result when the other operand
            // is available (see `is_convert_value`).
            let (a, b) = if matches!(kind, InstKind::FAdd(..) | InstKind::FMul(..))
                && ((!is_load_value(mir, a) && is_load_value(mir, b)) || (is_convert_value(mir, a) && !is_convert_value(mir, b)))
            {
                (b, a)
            } else {
                (a, b)
            };
            let op = widen_sse(op, is_f64(mir, a));
            let dst = result_vreg(sel, mir, inst);
            let a = sel.value_vreg(mir, a);
            let b = sel.value_vreg(mir, b);
            sel.emit(MInst::new(
                op_id(op),
                Width::W32,
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(a)), Operand::Reg(Reg::V(b))],
            ));
            true
        }
        InstKind::Sqrt(_) => {
            let src_v = single_value(mir, inst);
            if is_wide_float(&mir.values[src_v].ty) {
                return wide_float_unop(sel, mir, inst);
            }
            let src = single_operand(sel, mir, inst);
            let op = if is_f64(mir, src_v) { Op::SqrtSD } else { Op::SqrtSS };
            let dst = result_vreg(sel, mir, inst);
            sel.emit(MInst::new(op_id(op), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src))]));
            true
        }
        InstKind::Fcmp { .. } => {
            if sel.is_fused(mir.insts[inst].result.expect("fcmp has a result")) {
                return true;
            }
            let mut operands: Vec<glcc_mir::Value> = Vec::new();
            mir.insts[inst].kind.for_each_operand(&mut |v| operands.push(v));
            if is_wide_float(&mir.values[operands[0]].ty) {
                return wide_float_fcmp(sel, mir, inst);
            }
            fcmp(sel, mir, inst);
            true
        }
        InstKind::SItoF(_) | InstKind::UItoF(_) => {
            let res = mir.insts[inst].result.expect("cast has a result");
            if is_wide_float(&mir.values[res].ty) {
                return wide_float_conv(sel, mir, inst);
            }
            let (dst, src) = (result_vreg(sel, mir, inst), single_operand(sel, mir, inst));
            let to_f64 = matches!(
                mir.values[mir.insts[inst].result.expect("cast has a result")].ty,
                glcc_mir::Ty::Float(glcc_mir::FloatKind::F64)
            );
            let bits = scalar_bits_of(mir, single_value(mir, inst));
            match kind {
                InstKind::SItoF(_) => {
                    // cvtsi2ss/sd sign-interpret the source; width
                    // carries the source size (32- or 64-bit).
                    let op = if to_f64 { Op::CvtSi2sd } else { Op::CvtSi2ss };
                    let w = if bits <= 32 { Width::W32 } else { Width::W64 };
                    sel.emit(MInst::new(op_id(op), w, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src))]));
                    true
                }
                InstKind::UItoF(_) => {
                    if bits <= 32 {
                        // Zero-extend into a 64-bit register (a 32-bit
                        // move clears the upper half), then treat as
                        // signed 64-bit.
                        let zx = sel.alloc_vreg();
                        sel.emit(MInst::new(
                            op_id(Op::MovRR),
                            Width::W32,
                            smallvec::smallvec![Operand::Reg(Reg::V(zx)), Operand::Reg(Reg::V(src))],
                        ));
                        let op = if to_f64 { Op::CvtSi2sd } else { Op::CvtSi2ss };
                        sel.emit(MInst::new(op_id(op), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(zx))]));
                        true
                    } else {
                        // No unsigned 64-bit cvt on x86-64: convert
                        // (x>>1), double it, and add the low bit — the
                        // standard gcc/llvm sequence.
                        let cvt = if to_f64 { Op::CvtSi2sd } else { Op::CvtSi2ss };
                        let add = if to_f64 { Op::AddSD } else { Op::AddSS };
                        let hi = sel.alloc_vreg();
                        sel.emit(MInst::new(
                            op_id(Op::ShrI),
                            Width::W64,
                            smallvec::smallvec![Operand::Reg(Reg::V(hi)), Operand::Reg(Reg::V(src)), Operand::Imm(1)],
                        ));
                        let dhi = sel.alloc_vreg_class(crate::machine::RegClass::Vec);
                        sel.emit(MInst::new(op_id(cvt), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(dhi)), Operand::Reg(Reg::V(hi))]));
                        // The add's destination is a reuse-def, so it
                        // must be a fresh vreg (regalloc2 SSA): dhi
                        // stays the untouched first conversion.
                        let dhi2 = sel.alloc_vreg_class(crate::machine::RegClass::Vec);
                        sel.emit(MInst::new(
                            op_id(add),
                            Width::W32,
                            smallvec::smallvec![Operand::Reg(Reg::V(dhi2)), Operand::Reg(Reg::V(dhi)), Operand::Reg(Reg::V(dhi))],
                        ));
                        let lo = sel.alloc_vreg();
                        sel.emit(MInst::new(
                            op_id(Op::AndI),
                            Width::W64,
                            smallvec::smallvec![Operand::Reg(Reg::V(lo)), Operand::Reg(Reg::V(src)), Operand::Imm(1)],
                        ));
                        let dlo = sel.alloc_vreg_class(crate::machine::RegClass::Vec);
                        sel.emit(MInst::new(op_id(cvt), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(dlo)), Operand::Reg(Reg::V(lo))]));
                        sel.emit(MInst::new(
                            op_id(add),
                            Width::W32,
                            smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(dhi2)), Operand::Reg(Reg::V(dlo))],
                        ));
                        true
                    }
                }
                _ => unreachable!(),
            }
        }
        InstKind::SFtoI(_) | InstKind::UFtoI(_) => {
            if is_wide_float(&mir.values[single_value(mir, inst)].ty) {
                return wide_float_conv(sel, mir, inst);
            }
            let (dst, src) = (result_vreg(sel, mir, inst), single_operand(sel, mir, inst));
            let dst_bits = scalar_bits_of(mir, mir.insts[inst].result.expect("cast has a result"));
            if matches!(kind, InstKind::UFtoI(_)) {
                uf_to_i(sel, dst, src, is_f64(mir, single_value(mir, inst)), dst_bits);
                return true;
            }
            let op = if is_f64(mir, single_value(mir, inst)) { Op::CvtSD2si } else { Op::CvtSS2si };
            let w = if dst_bits <= 32 { Width::W32 } else { Width::W64 };
            sel.emit(MInst::new(op_id(op), w, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src))]));
            true
        }
        InstKind::Fptrunc(_) | InstKind::Fpext(_) => {
            let res = mir.insts[inst].result.expect("cast has a result");
            if is_wide_float(&mir.values[res].ty) || is_wide_float(&mir.values[single_value(mir, inst)].ty) {
                return wide_float_conv(sel, mir, inst);
            }
            let (dst, src) = (result_vreg(sel, mir, inst), single_operand(sel, mir, inst));
            let op = match kind {
                InstKind::Fptrunc(_) => Op::CvtSD2ss, // f64 -> f32
                _ => Op::CvtSS2sd,                    // f32 -> f64
            };
            sel.emit(MInst::new(op_id(op), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src))]));
            true
        }
        InstKind::Load { addr, .. } => {
            let res = mir.insts[inst].result.expect("load has a result");
            if matches!(mir.values[res].ty, glcc_mir::Ty::Float(_)) {
                load_float(sel, mir, inst);
                return true;
            }
            let ty = mir.values[res].ty.clone();
            if ty.is_aggregate() {
                // Aggregate values are addresses: load into the value's
                // home slot; its address is the value.
                let slot = sel.ensure_slot(res, ty.size_bytes().max(1) as u32, glcc_mir::ty::ty_align(&ty).max(1) as u32);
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
            // Scalar integer/pointer load through any address value
            // (the patterns only cover slot addresses).
            let dst = result_vreg(sel, mir, inst);
            let mem = sel.mem_of(mir, *addr);
            sel.emit(MInst::new(
                op_id(Op::Load),
                value_width(&ty),
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(mem)],
            ));
            true
        }
        InstKind::Store { addr, val, .. } => {
            let ty = mir.values[*val].ty.clone();
            // `*p op= v` as one read-modify-write on memory (the load
            // and binop were marked fused by the premark pass).
            if sel.isa.fuse_store_op()
                && let Some(shape) = crate::sel::store_op_shape(sel, mir, inst)
            {
                use crate::sel::StoreOpKind::*;
                let width = value_width(&ty);
                let mem = sel.mem_of(mir, *addr);
                let imm = crate::sel::const_int(mir, shape.other);
                let fits_i32 = imm.is_some_and(|v| (i32::MIN as i64..=i32::MAX as i64).contains(&v));
                let (op, operand) = match shape.kind {
                    Add if fits_i32 => (Op::AddIM, Operand::Imm(imm.unwrap())),
                    Sub if fits_i32 => (Op::SubIM, Operand::Imm(imm.unwrap())),
                    And if fits_i32 => (Op::AndIM, Operand::Imm(imm.unwrap())),
                    Or if fits_i32 => (Op::OrIM, Operand::Imm(imm.unwrap())),
                    Xor if fits_i32 => (Op::XorIM, Operand::Imm(imm.unwrap())),
                    Shl => (Op::ShlIM, Operand::Imm(imm.expect("shift shape has a const count"))),
                    LShr => (Op::ShrIM, Operand::Imm(imm.expect("shift shape has a const count"))),
                    AShr => (Op::SarIM, Operand::Imm(imm.expect("shift shape has a const count"))),
                    Add => (Op::AddRM, Operand::Reg(Reg::V(sel.value_vreg(mir, shape.other)))),
                    Sub => (Op::SubRM, Operand::Reg(Reg::V(sel.value_vreg(mir, shape.other)))),
                    And => (Op::AndRM, Operand::Reg(Reg::V(sel.value_vreg(mir, shape.other)))),
                    Or => (Op::OrRM, Operand::Reg(Reg::V(sel.value_vreg(mir, shape.other)))),
                    Xor => (Op::XorRM, Operand::Reg(Reg::V(sel.value_vreg(mir, shape.other)))),
                };
                sel.emit(MInst::new(op_id(op), width, smallvec::smallvec![Operand::Mem(mem), operand]));
                return true;
            }
            if matches!(ty, glcc_mir::Ty::Float(_)) {
                store_float(sel, mir, *addr, *val);
                return true;
            }
            if ty.is_aggregate() {
                let src = sel.mem_of(mir, *val);
                let dst = sel.mem_of(mir, *addr);
                copy_bytes(sel, &dst, &src, ty.size_bytes(), glcc_mir::ty::ty_align(&ty).max(1) as u64);
                return true;
            }
            // Constant scalar store as one `mov $imm, mem` (the
            // imm32 form sign-extends, so 64-bit stores need the
            // value in i32 range; narrower stores truncate by
            // construction).
            if let Some(imm) = crate::sel::const_int(mir, *val) {
                let width = value_width(&ty);
                let fits = width != Width::W64 || (i32::MIN as i64..=i32::MAX as i64).contains(&imm);
                if fits && matches!(ty, glcc_mir::Ty::Int { .. } | glcc_mir::Ty::Ptr { .. } | glcc_mir::Ty::Bool) {
                    let mem = sel.mem_of(mir, *addr);
                    sel.emit(MInst::new(op_id(Op::MovIM), width, smallvec::smallvec![Operand::Mem(mem), Operand::Imm(imm)]));
                    return true;
                }
            }
            // Scalar store through any address value.
            let v = sel.value_vreg(mir, *val);
            let mem = sel.mem_of(mir, *addr);
            sel.emit(MInst::new(
                op_id(Op::Store),
                value_width(&ty),
                smallvec::smallvec![Operand::Reg(Reg::V(v)), Operand::Mem(mem)],
            ));
            true
        }
        InstKind::ExtractValue { agg, index } => {
            let res = mir.insts[inst].result.expect("extractvalue has a result");
            let agg_ty = mir.values[*agg].ty.clone();
            let (off, field_ty) = crate::sel::aggregate_field(&agg_ty, *index);
            if field_ty.is_aggregate() {
                let slot = sel.ensure_slot(res, field_ty.size_bytes().max(1) as u32, glcc_mir::ty::ty_align(&field_ty).max(1) as u32);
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
                // Scalar field: load from agg_addr + offset.
                let dst = result_vreg(sel, mir, inst);
                let base = sel.mem_of(mir, *agg);
                let (op, width) = if crate::sel::is_wide_float(&field_ty) || matches!(field_ty, glcc_mir::Ty::Vector { .. }) {
                    (Op::MovupsL, Width::W64)
                } else if matches!(field_ty, glcc_mir::Ty::Float(_)) {
                    (
                        if matches!(field_ty, glcc_mir::Ty::Float(glcc_mir::FloatKind::F64)) {
                            Op::MovsdL
                        } else {
                            Op::MovssL
                        },
                        Width::W64,
                    )
                } else {
                    (Op::Load, value_width(&field_ty))
                };
                sel.emit(MInst::new(
                    op_id(op),
                    width,
                    smallvec::smallvec![
                        Operand::Reg(Reg::V(dst)),
                        Operand::Mem(crate::machine::MemOperand {
                            disp: base.disp + off as i64,
                            ..base
                        })
                    ],
                ));
            }
            true
        }
        InstKind::InsertValue { agg, elem, index } => {
            let res = mir.insts[inst].result.expect("insertvalue has a result");
            let agg_ty = mir.values[*agg].ty.clone();
            let (off, field_ty) = crate::sel::aggregate_field(&agg_ty, *index);
            let slot = sel.ensure_slot(res, agg_ty.size_bytes().max(1) as u32, glcc_mir::ty::ty_align(&agg_ty).max(1) as u32);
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
            let field_dst = crate::machine::MemOperand { disp: off as i64, ..dstm };
            if field_ty.is_aggregate() {
                let field_src = sel.mem_of(mir, *elem);
                copy_bytes(sel, &field_dst, &field_src, field_ty.size_bytes(), glcc_mir::ty::ty_align(&field_ty).max(1) as u64);
            } else {
                let v = sel.value_vreg(mir, *elem);
                let (op, width) = if crate::sel::is_wide_float(&field_ty) || matches!(field_ty, glcc_mir::Ty::Vector { .. }) {
                    (Op::MovupsS, Width::W64)
                } else if matches!(field_ty, glcc_mir::Ty::Float(_)) {
                    (
                        if matches!(field_ty, glcc_mir::Ty::Float(glcc_mir::FloatKind::F64)) {
                            Op::MovsdS
                        } else {
                            Op::MovssS
                        },
                        Width::W64,
                    )
                } else {
                    (Op::Store, value_width(&field_ty))
                };
                sel.emit(MInst::new(op_id(op), width, smallvec::smallvec![Operand::Reg(Reg::V(v)), Operand::Mem(field_dst)]));
            }
            true
        }
        InstKind::Add(a, b) => add_via_lea(sel, mir, inst, *a, *b, false),
        InstKind::Sub(a, b) => add_via_lea(sel, mir, inst, *a, *b, true),
        // Everything else (ALU, load, store, shifts, ...) goes through
        // the pattern table.
        _ => false,
    }
}

/// `alloca(size)`: round the size up to 16, subtract it from rsp,
/// align rsp down to 16, and materialize the result as rsp. Locals
/// live at rbp-relative slots and every epilogue restores rsp from
/// rbp, so the space is reclaimed at every return; the ELF CFI
/// switches CFA to rbp in the prologue, so the adjustment needs no
/// unwind notation. No page probing yet: a multi-page allocation
/// relies on the caller's first touch at the returned pointer.
fn dynamic_alloca(sel: &mut FuncSel, mir: &Function, inst: Inst, size: Value) {
    let size = sel.value_vreg(mir, size);
    let rounded = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::AddI),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(rounded)), Operand::Reg(Reg::V(size)), Operand::Imm(15)],
    ));
    let aligned = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::AndI),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(aligned)), Operand::Reg(Reg::V(rounded)), Operand::Imm(-16)],
    ));
    let rsp = Operand::Reg(Reg::P(PReg::gpr(regs::RSP)));
    sel.emit(MInst::new(
        op_id(Op::SubRR),
        Width::W64,
        smallvec::smallvec![rsp.clone(), rsp.clone(), Operand::Reg(Reg::V(aligned))],
    ));
    sel.emit(MInst::new(op_id(Op::AndI), Width::W64, smallvec::smallvec![rsp.clone(), rsp.clone(), Operand::Imm(-16)]));
    let dst = result_vreg(sel, mir, inst);
    sel.emit(MInst::new(op_id(Op::MovRR), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(dst)), rsp]));
}

fn select(sel: &mut FuncSel, mir: &Function, inst: Inst) {
    let InstKind::Select { cond, then_val, else_val } = mir.insts[inst].kind else {
        unreachable!()
    };
    let result_ty = &mir.values[mir.insts[inst].result.expect("select has a result")].ty;
    // Aggregate arms are slot addresses: cmov picks the chosen address
    // into a temp, then its bytes land in the result slot.
    if result_ty.is_aggregate() {
        let (dst, slot) = result_dest(sel, mir, inst);
        let then_vr = sel.value_vreg(mir, then_val);
        let else_vr = sel.value_vreg(mir, else_val);
        let cc = select_cc(sel, mir, cond);
        sel.emit(MInst::new(
            op_id(Op::Cmov),
            Width::W64,
            smallvec::smallvec![
                Operand::Reg(Reg::V(dst)),
                Operand::Reg(Reg::V(else_vr)),
                Operand::Reg(Reg::V(then_vr)),
                Operand::Imm(cc as i64)
            ],
        ));
        if let Some(slot) = slot {
            let dst_mem = crate::machine::MemOperand { base: Some(Reg::FI(slot)), index: None, scale: 0, disp: 0, sym: None };
            let src_mem = crate::machine::MemOperand { base: Some(Reg::V(dst)), index: None, scale: 0, disp: 0, sym: None };
            copy_bytes(sel, &dst_mem, &src_mem, result_ty.size_bytes(), glcc_mir::ty::ty_align(result_ty).max(1) as u64);
        }
        return;
    }
    // Min/max idiom: `a<b ? a : b` (and its symmetric/Gt forms) is
    // one scalar min/max. The operand tied to the destination is the
    // `then` arm, so the source operand is the `else` arm: unordered
    // (false) yields the source, exactly the C result, and ordered
    // equality likewise yields the source, matching the false arm.
    // Le/Ge are excluded: their ±0 demands conflict with min/max's.
    if let glcc_mir::Ty::Float(kind) = result_ty
        && matches!(kind, glcc_mir::FloatKind::F32 | glcc_mir::FloatKind::F64)
        && sel.is_fused(cond)
        && let Def::Inst(fcmp_inst) = mir.values[cond].def
        && let InstKind::Fcmp { pred, lhs, rhs } = mir.insts[fcmp_inst].kind
        && matches!(pred, glcc_mir::FcmpPred::Lt | glcc_mir::FcmpPred::Gt)
        && ((then_val == lhs && else_val == rhs) || (then_val == rhs && else_val == lhs))
    {
        let is_min = matches!(pred, glcc_mir::FcmpPred::Lt) == (then_val == lhs);
        let op = match (kind, is_min) {
            (glcc_mir::FloatKind::F32, true) => Op::MinSS,
            (glcc_mir::FloatKind::F32, false) => Op::MaxSS,
            (glcc_mir::FloatKind::F64, true) => Op::MinSD,
            (glcc_mir::FloatKind::F64, false) => Op::MaxSD,
            _ => unreachable!("wide float select is handled by the bitcast path"),
        };
        let dst = result_vreg(sel, mir, inst);
        let then_vr = sel.value_vreg(mir, then_val);
        let else_vr = sel.value_vreg(mir, else_val);
        sel.emit(MInst::new(op_id(op), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(then_vr)), Operand::Reg(Reg::V(else_vr))]));
        return;
    }
    if let glcc_mir::Ty::Float(kind) = result_ty {
        // Two constant arms need no vector registers: materialize each as
        // an integer immediate, `cmov` the winner in a GPR, and move it
        // into the destination once.
        if let (Some(then_bits), Some(else_bits)) = (float_const_bits(mir, then_val), float_const_bits(mir, else_val)) {
            let width = match kind {
                glcc_mir::FloatKind::F32 => Width::W32,
                glcc_mir::FloatKind::F64 => Width::W64,
                _ => return select_via_bitcasts(sel, mir, inst, then_val, else_val, cond),
            };
            let dst = result_vreg(sel, mir, inst);
            let g_then = sel.alloc_vreg();
            let g_else = sel.alloc_vreg();
            for (g, bits) in [(g_then, then_bits), (g_else, else_bits)] {
                sel.emit(MInst::new(
                    sel.isa.const_move_op(bits as i64),
                    width,
                    smallvec::smallvec![Operand::Reg(Reg::V(g)), Operand::Imm(bits as i64)],
                ));
            }
            let cc = select_cc(sel, mir, cond);
            let g_res = sel.alloc_vreg();
            sel.emit(MInst::new(
                op_id(Op::Cmov),
                Width::W64,
                smallvec::smallvec![
                    Operand::Reg(Reg::V(g_res)),
                    Operand::Reg(Reg::V(g_else)),
                    Operand::Reg(Reg::V(g_then)),
                    Operand::Imm(cc as i64)
                ],
            ));
            sel.emit(MInst::new(
                sel.isa.gpr_to_vec_op(),
                width,
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(g_res))],
            ));
            return;
        }
    }
    if matches!(result_ty, glcc_mir::Ty::Float(_)) {
        select_via_bitcasts(sel, mir, inst, then_val, else_val, cond);
        return;
    }
    // `x<0 ? -x : x` (abs): the neg's own flags carry the condition
    // -- SF is set iff -x is negative iff x > 0 (x == 0 keeps -x ==
    // x either way; x == INT_MIN negates to itself) -- so a single
    // cmov on S takes x exactly when wanted, with no compare at all.
    // Requires the neg to be
    // the immediately preceding instruction (its flags must reach
    // the cmov untouched; moves inserted by allocation write no
    // flags, and the scheduler never crosses flag barriers).
    if let Def::Inst(ci) = mir.values[cond].def
        && let InstKind::Icmp { pred, lhs: x, rhs } = mir.insts[ci].kind
        && matches!(pred, glcc_mir::IcmpPred::Slt | glcc_mir::IcmpPred::Sge)
        && crate::sel::const_int(mir, rhs) == Some(0)
        && matches!(mir.values[x].ty, glcc_mir::Ty::Int { .. })
    {
        let neg_of = |v: Value| -> bool {
            matches!(mir.values[v].def, Def::Inst(i) if matches!(mir.insts[i].kind, InstKind::Neg(o) if o == x))
        };
        let neg_val = match pred {
            glcc_mir::IcmpPred::Slt if neg_of(then_val) && else_val == x => Some(then_val),
            glcc_mir::IcmpPred::Sge if neg_of(else_val) && then_val == x => Some(else_val),
            _ => None,
        };
        if let Some(neg_val) = neg_val
            && !sel.is_fused(neg_val)
            && sel.use_count(neg_val) == 1
            && let Def::Inst(ni) = mir.values[neg_val].def
            && mir.blocks.iter().any(|b| b.insts.windows(2).any(|w| w[0] == ni && w[1] == inst))
        {
            let dst = result_vreg(sel, mir, inst);
            let negv = sel.value_vreg(mir, neg_val);
            let xv = sel.value_vreg(mir, x);
            sel.emit(MInst::new(
                op_id(Op::Cmov),
                result_width(mir, inst),
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(negv)), Operand::Reg(Reg::V(xv)), Operand::Imm(0x8)],
            ));
            return;
        }
    }
    let dst = result_vreg(sel, mir, inst);
    let then_vr = sel.value_vreg(mir, then_val);
    let else_vr = sel.value_vreg(mir, else_val);
    let cc = select_cc(sel, mir, cond);
    // dst is defined once, tied to the false path's register: the
    // cmov overwrites it only when the condition holds.
    sel.emit(MInst::new(
        op_id(Op::Cmov),
        result_width(mir, inst),
        smallvec::smallvec![
            Operand::Reg(Reg::V(dst)),
            Operand::Reg(Reg::V(else_vr)),
            Operand::Reg(Reg::V(then_vr)),
            Operand::Imm(cc as i64)
        ],
    ));
}

/// Integer bits of a float constant operand, if it is one.
fn float_const_bits(mir: &Function, v: Value) -> Option<u128> {
    match mir.values[v].def {
        Def::Const(Const::Float { bits, .. }) => Some(bits),
        _ => None,
    }
}

/// CMOV is integer-only: move both values through GPRs, cmov, and move
/// the winner back. The upper bits are don't-care for the losing lane.
/// A wide float is 16 bytes: no single GPR move carries it, so both
/// arms spill and each 64-bit half is picked through a slot (the
/// loads/stores between the cmovs write no flags, so the condition
/// `select_cc` set survives both).
fn select_via_bitcasts(sel: &mut FuncSel, mir: &Function, inst: Inst, then_val: Value, else_val: Value, cond: Value) {
    let dst = result_vreg(sel, mir, inst);
    let then_vr = sel.value_vreg(mir, then_val);
    let else_vr = sel.value_vreg(mir, else_val);
    if is_wide_float(&mir.values[mir.insts[inst].result.expect("select has a result")].ty) {
        let cc = select_cc(sel, mir, cond);
        let slot_mem = |slot: u32, disp: i64| crate::machine::MemOperand {
            base: Some(Reg::FI(slot)),
            index: None,
            scale: 0,
            disp,
            sym: None,
        };
        let then_slot = sel.slot(16, 16);
        sel.emit(MInst::new(
            op_id(Op::MovupsS),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(then_vr)), Operand::Mem(slot_mem(then_slot, 0))],
        ));
        let else_slot = sel.slot(16, 16);
        sel.emit(MInst::new(
            op_id(Op::MovupsS),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(else_vr)), Operand::Mem(slot_mem(else_slot, 0))],
        ));
        let out_slot = sel.slot(16, 16);
        for disp in [0i64, 8] {
            let t = sel.alloc_vreg();
            sel.emit(MInst::new(op_id(Op::Load), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(t)), Operand::Mem(slot_mem(then_slot, disp))]));
            let e = sel.alloc_vreg();
            sel.emit(MInst::new(op_id(Op::Load), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(e)), Operand::Mem(slot_mem(else_slot, disp))]));
            let chosen = sel.alloc_vreg();
            sel.emit(MInst::new(
                op_id(Op::Cmov),
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(chosen)), Operand::Reg(Reg::V(e)), Operand::Reg(Reg::V(t)), Operand::Imm(cc as i64)],
            ));
            sel.emit(MInst::new(
                op_id(Op::Store),
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(chosen)), Operand::Mem(slot_mem(out_slot, disp))],
            ));
        }
        sel.emit(MInst::new(
            op_id(Op::MovupsL),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(slot_mem(out_slot, 0))],
        ));
        return;
    }
    let g_else = sel.alloc_vreg();
    let g_then = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::MovqX2G),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(g_else)), Operand::Reg(Reg::V(else_vr))],
    ));
    sel.emit(MInst::new(
        op_id(Op::MovqX2G),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(g_then)), Operand::Reg(Reg::V(then_vr))],
    ));
    let cc = select_cc(sel, mir, cond);
    let g_res = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::Cmov),
        Width::W64,
        smallvec::smallvec![
            Operand::Reg(Reg::V(g_res)),
            Operand::Reg(Reg::V(g_else)),
            Operand::Reg(Reg::V(g_then)),
            Operand::Imm(cc as i64)
        ],
    ));
    sel.emit(MInst::new(
        op_id(Op::MovqG2X),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(g_res))],
    ));
}

/// Atomic read-modify-write returning the previous value. `xchg`
/// against memory is implicitly atomic and hands the old value back
/// in the operand register; every other operation is a compare-and-
/// swap retry loop: compute `op(old, val)`, `cmpxchg`, and repeat
/// with the value the failed `cmpxchg` left in the accumulator.
fn atomic_rmw(sel: &mut FuncSel, mir: &Function, inst: Inst, op: glcc_mir::AtomicRmwOp, addr: Value, val: Value) {
    use glcc_mir::AtomicRmwOp::*;
    let result = mir.insts[inst].result.expect("atomic rmw has a result");
    let ty = mir.values[result].ty.clone();
    if matches!(ty, glcc_mir::Ty::Float(_)) {
        panic!("glcc native backend: atomic float read-modify-write is not yet supported");
    }
    if ty.is_aggregate() {
        panic!("glcc native backend: atomic read-modify-write of an aggregate is not yet supported");
    }
    let width = value_width(&ty);
    let dst = result_vreg(sel, mir, inst);
    let val_vr = sel.value_vreg(mir, val);
    let mem = sel.mem_of(mir, addr);
    if op == Xchg {
        sel.emit(MInst::new(
            op_id(Op::Xchg),
            width,
            smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(val_vr)), Operand::Mem(mem)],
        ));
        return;
    }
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
    let mut new_vr = sel.alloc_vreg();
    let alu = |sel: &mut FuncSel, op: Op| {
        sel.emit(MInst::new(
            op_id(op),
            width,
            smallvec::smallvec![Operand::Reg(Reg::V(new_vr)), Operand::Reg(Reg::V(old_param)), Operand::Reg(Reg::V(val_vr))],
        ));
    };
    match op {
        Add => alu(sel, Op::AddRR),
        Sub => alu(sel, Op::SubRR),
        And => alu(sel, Op::AndRR),
        Or => alu(sel, Op::OrRR),
        Xor => alu(sel, Op::XorRR),
        Nand => {
            alu(sel, Op::AndRR);
            let not_vr = sel.alloc_vreg();
            sel.emit(MInst::new(
                op_id(Op::Not),
                width,
                smallvec::smallvec![Operand::Reg(Reg::V(not_vr)), Operand::Reg(Reg::V(new_vr))],
            ));
            new_vr = not_vr;
        }
        Umin | Umax | Smin | Smax => {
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
            // dst reuses the val register: the winner is `old` when
            // the compare holds, `val` otherwise.
            sel.emit(MInst::new(
                op_id(Op::Cmov),
                width,
                smallvec::smallvec![
                    Operand::Reg(Reg::V(new_vr)),
                    Operand::Reg(Reg::V(val_vr)),
                    Operand::Reg(Reg::V(old_param)),
                    Operand::Imm(cc as i64)
                ],
            ));
        }
        Xchg => unreachable!(),
    }
    sel.emit(MInst::new(
        op_id(Op::Cmpxchg),
        width,
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(old_param)), Operand::Reg(Reg::V(new_vr)), Operand::Mem(mem),],
    ));
    sel.emit(MInst::new(
        op_id(Op::CmpRR),
        width,
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(old_param))],
    ));
    sel.emit_branch(
        MInst::new(op_id(Op::Jcc), Width::W64, smallvec::smallvec![Operand::Imm(icc(glcc_mir::IcmpPred::Eq) as i64)]),
        &[exit_block, loop_block],
        &[&[], &[dst]],
    );
    sel.set_cur(exit_block);
}

fn reg_by_name_generic(name: &str, reginfo: &crate::isa::RegInfo) -> crate::machine::PReg {
    // Kernel headers spell registers AT&T-style (`%rax`, sometimes
    // subregisters like `%eax`/`%al`): canonicalize to the 64-bit
    // REGINFO spelling before lookup.
    let canon = |raw: &str| -> String {
        let n = raw.trim_start_matches('%');
        let sub = match n {
            "eax" | "ax" | "al" => Some("rax"),
            "ecx" | "cx" | "cl" => Some("rcx"),
            "edx" | "dx" | "dl" => Some("rdx"),
            "ebx" | "bx" | "bl" => Some("rbx"),
            "esp" | "sp" => Some("rsp"),
            "ebp" | "bp" => Some("rbp"),
            "esi" | "si" | "sil" => Some("rsi"),
            "edi" | "di" | "dil" => Some("rdi"),
            _ => None,
        };
        if let Some(c) = sub {
            return c.to_string();
        }
        if let Some(digits) = n.strip_prefix('r')
            && let Some(num) = digits.strip_suffix(['d', 'w', 'b'])
            && num.parse::<u32>().is_ok_and(|v| (8..16).contains(&v))
        {
            return format!("r{num}");
        }
        n.to_string()
    };
    let want = canon(name);
    reginfo
        .pregs
        .iter()
        .find(|info| info.name == want)
        .map(|info| info.preg)
        .unwrap_or_else(|| panic!("glcc native backend: register variable `{name}` is not a known register on this target"))
}
