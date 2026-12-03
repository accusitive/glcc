use glcc_mir::{Function, Inst, InstKind, Value};

use crate::machine::{MInst, Operand, PReg, Reg, Width};
use crate::sel::{FuncSel, is_f64, result_vreg, value_width};

use super::abi;
use super::mem::copy_bytes;
use super::regs;
use super::tables::{Op, op_id};

/// va_arg of a small aggregate: INTEGER-class pieces are fetched
/// whole from the register save area when the cursor plus the argument
/// size still fits (48-byte GP area), else from the overflow area;
/// memory-class aggregates always come from the overflow area. The
/// result value is the fresh home slot's address.
fn va_arg_aggregate(sel: &mut FuncSel, mir: &Function, inst: Inst) -> bool {
    let InstKind::VaArg { ap: ap_val } = mir.insts[inst].kind else { unreachable!() };
    let res = mir.insts[inst].result.expect("va_arg has a result");
    let ty = mir.values[res].ty.clone();
    let size = ty.size_bytes();
    if size > 16 {
        panic!("glcc native backend: va_arg of {ty:?} is not yet supported");
    }
    let Some(pieces) = abi::struct_pieces(&ty) else {
        panic!("glcc native backend: va_arg of {ty:?} is not yet supported");
    };
    if pieces.iter().any(|(c, _)| *c != crate::machine::RegClass::Gpr) {
        panic!("glcc native backend: va_arg of {ty:?} with float pieces is not yet supported");
    }
    let ap_addr = sel.value_vreg(mir, ap_val);
    let mem = |sel: &mut FuncSel, base: crate::machine::Reg, disp: i64, dst: crate::machine::VReg| {
        sel.emit(MInst::new(
            op_id(Op::Load),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(crate::machine::MemOperand { base: Some(base), index: None, scale: 0, disp, sym: None })],
        ));
    };
    let off = sel.alloc_vreg();
    mem(sel, Reg::V(ap_addr), 0, off);
    let save = sel.alloc_vreg();
    mem(sel, Reg::V(ap_addr), 16, save);
    let off64 = sel.alloc_vreg();
    sel.emit(MInst::new(op_id(Op::MovRR), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(off64)), Operand::Reg(Reg::V(off))]));
    let reg_addr = sel.alloc_vreg();
    sel.emit(MInst::new(op_id(Op::AddRR), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(reg_addr)), Operand::Reg(Reg::V(save)), Operand::Reg(Reg::V(off64))]));
    let ovf = sel.alloc_vreg();
    mem(sel, Reg::V(ap_addr), 8, ovf);
    // Fits when gp_offset + size <= 48. The cursor is slot-aligned, so
    // the equality case matters: cc 0x6 (BE), where the scalar path's
    // B (0x2) suffices only because its step is the full slot.
    sel.emit(MInst::new(op_id(Op::CmpI), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(off)), Operand::Imm(48 - size as i64)]));
    // addr = fits ? reg_addr : ovf: defined once by the Cmov, whose
    // dst is reuse-tied to the overflow (false) path. A preceding MOVE
    // into the same vreg would be a second def and break SSA.
    let addr = sel.alloc_vreg();
    sel.emit(MInst::new(op_id(Op::Cmov), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(addr)), Operand::Reg(Reg::V(ovf)), Operand::Reg(Reg::V(reg_addr)), Operand::Imm(0x6)]));
    // Home the bytes.
    let slot = sel.ensure_slot(res, size.max(1) as u32, glcc_mir::ty::ty_align(&ty).max(1) as u32);
    let dst = crate::machine::MemOperand { base: Some(Reg::FI(slot)), index: None, scale: 0, disp: 0, sym: None };
    let src = crate::machine::MemOperand { base: Some(Reg::V(addr)), index: None, scale: 0, disp: 0, sym: None };
    copy_bytes(sel, &dst, &src, size, glcc_mir::ty::ty_align(&ty).max(1).max(8) as u64);
    // Advance: the GP cursor moves a full slot (8) when the register
    // path was taken; the overflow area always absorbs the whole
    // aligned argument otherwise.
    let step = size.next_multiple_of(8) as i64;
    let new_off = sel.alloc_vreg();
    sel.emit(MInst::new(op_id(Op::AddI), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(new_off)), Operand::Reg(Reg::V(off)), Operand::Imm(step)]));
    let off_m = sel.mem_of(mir, ap_val);
    sel.emit(MInst::new(
        op_id(Op::Store),
        Width::W32,
        smallvec::smallvec![Operand::Reg(Reg::V(new_off)), Operand::Mem(off_m)],
    ));
    // Overflow cursor only moves when the register path was not taken:
    // bumped = fits ? ovf : ovf + step. The compare is re-emitted —
    // copy_bytes and the cursor store clobbered the flags — and the
    // Cmov's dst is reuse-tied to ovf, so cc 0x7 (strictly above,
    // equality stays on the register path) brings in ovf + step.
    let plus = sel.alloc_vreg();
    sel.emit(MInst::new(op_id(Op::AddI), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(plus)), Operand::Reg(Reg::V(ovf)), Operand::Imm(step)]));
    sel.emit(MInst::new(op_id(Op::CmpI), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(off)), Operand::Imm(48 - size as i64)]));
    let bumped = sel.alloc_vreg();
    sel.emit(MInst::new(op_id(Op::Cmov), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(bumped)), Operand::Reg(Reg::V(ovf)), Operand::Reg(Reg::V(plus)), Operand::Imm(0x7)]));
    let mut ovf_m = sel.mem_of(mir, ap_val);
    ovf_m.disp += 8;
    sel.emit(MInst::new(
        op_id(Op::Store),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(bumped)), Operand::Mem(ovf_m)],
    ));
    true
}

/// Seed the va_list tag: {gp_offset, fp_offset, overflow_arg_area,
/// reg_save_area}. The offsets come from the Entry prelude's counts.
pub(super) fn va_start(sel: &mut FuncSel, mir: &Function, ap: Value) {
    if !sel.isa.abi().va_register_save_area() {
        // Win64 `va_list` is a pointer into the caller's argument area.
        // The Entry prelude computed where the first variadic argument
        // starts (shadow space or the stack).
        let base = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::Lea),
            Width::W64,
            smallvec::smallvec![
                Operand::Reg(Reg::V(base)),
                Operand::Mem(crate::machine::MemOperand {
                    base: Some(Reg::P(PReg::gpr(regs::RBP))),
                    index: None,
                    scale: 0,
                    disp: sel.va_overflow_disp,
                    sym: None,
                }),
            ],
        ));
        let m = sel.mem_of(mir, ap);
        sel.emit(MInst::new(
            op_id(Op::Store),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(base)), Operand::Mem(m)],
        ));
        return;
    }
    let save_slot = sel.va_save_slot.expect("va_start without a variadic prelude");
    let field = |sel: &mut FuncSel, val: Operand, disp: i64, width: Width| {
        let v = match &val {
            Operand::Reg(Reg::V(v)) => *v,
            other => panic!("glcc native backend: va_start field {other:?}"),
        };
        let mut m = sel.mem_of(mir, ap);
        m.disp += disp;
        sel.emit(MInst::new(
            op_id(Op::Store),
            width,
            smallvec::smallvec![Operand::Reg(Reg::V(v)), Operand::Mem(m)],
        ));
    };
    let gp = sel.alloc_vreg();
    sel.emit(MInst::new(sel.isa.const_move_op(sel.va_gp_off), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(gp)), Operand::Imm(sel.va_gp_off)]));
    field(sel, Operand::Reg(Reg::V(gp)), 0, Width::W32);
    let fp = sel.alloc_vreg();
    sel.emit(MInst::new(sel.isa.const_move_op(sel.va_fp_off), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(fp)), Operand::Imm(sel.va_fp_off)]));
    field(sel, Operand::Reg(Reg::V(fp)), 4, Width::W32);
    let ovf = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::Lea),
        Width::W64,
        smallvec::smallvec![
            Operand::Reg(Reg::V(ovf)),
            Operand::Mem(crate::machine::MemOperand { base: Some(Reg::P(PReg::gpr(regs::RBP))), index: None, scale: 0, disp: sel.va_overflow_disp, sym: None }),
        ],
    ));
    field(sel, Operand::Reg(Reg::V(ovf)), 8, Width::W64);
    let save = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::Lea),
        Width::W64,
        smallvec::smallvec![
            Operand::Reg(Reg::V(save)),
            Operand::Mem(crate::machine::MemOperand { base: Some(Reg::FI(save_slot)), index: None, scale: 0, disp: 0, sym: None }),
        ],
    ));
    field(sel, Operand::Reg(Reg::V(save)), 16, Width::W64);
}

/// Read the next variadic argument of the result type. Scalars only:
/// pick the register-save-area cursor or the overflow area, load the
/// value, and advance the cursor (16 bytes per FP slot, 8 per GP).
pub(super) fn va_arg(sel: &mut FuncSel, mir: &Function, inst: Inst) -> bool {
    if !sel.isa.abi().va_register_save_area() {
        return va_arg_win64(sel, mir, inst);
    }
    let InstKind::VaArg { ap } = mir.insts[inst].kind else { unreachable!() };
    let res = mir.insts[inst].result.expect("va_arg has a result");
    let res_ty = mir.values[res].ty.clone();
    let is_float = matches!(res_ty, glcc_mir::Ty::Float(_));
    if res_ty.is_aggregate() {
        return va_arg_aggregate(sel, mir, inst);
    }
    if matches!(res_ty, glcc_mir::Ty::WideInt { .. }) {
        panic!("glcc native backend: va_arg of {res_ty:?} is not yet supported");
    }
    let is_f64 = is_f64(mir, res);

    // cursor field: +0 for GP, +4 for FP; limits 48 / 176.
    let (field_disp, limit, step): (i64, i64, i64) = if is_float { (4, 176, 16) } else { (0, 48, 8) };
    let ap_addr = sel.value_vreg(mir, ap);

    let mem = |sel: &mut FuncSel, base: crate::machine::Reg, disp: i64, op: Op, width: Width, dst: crate::machine::VReg| {
        sel.emit(MInst::new(
            op_id(op),
            width,
            smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(crate::machine::MemOperand { base: Some(base), index: None, scale: 0, disp, sym: None })],
        ));
    };

    let off = sel.alloc_vreg();
    mem(sel, Reg::V(ap_addr), field_disp, Op::Load, Width::W32, off);
    // reg_save_area + offset
    let save = sel.alloc_vreg();
    mem(sel, Reg::V(ap_addr), 16, Op::Load, Width::W64, save);
    let off64 = sel.alloc_vreg();
    sel.emit(MInst::new(op_id(Op::MovRR), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(off64)), Operand::Reg(Reg::V(off))]));
    let reg_addr = sel.alloc_vreg();
    sel.emit(MInst::new(op_id(Op::AddRR), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(reg_addr)), Operand::Reg(Reg::V(save)), Operand::Reg(Reg::V(off64))]));
    let ovf = sel.alloc_vreg();
    mem(sel, Reg::V(ap_addr), 8, Op::Load, Width::W64, ovf);
    // addr = cursor < limit ? reg_path : overflow
    sel.emit(MInst::new(op_id(Op::CmpI), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(off)), Operand::Imm(limit)]));
    // addr = cursor < limit ? reg_path : overflow: defined once, tied
    // to the overflow (false) path.
    let addr = sel.alloc_vreg();
    sel.emit(MInst::new(op_id(Op::Cmov), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(addr)), Operand::Reg(Reg::V(ovf)), Operand::Reg(Reg::V(reg_addr)), Operand::Imm(0x2)]));

    // the value itself
    let dst = result_vreg(sel, mir, inst);
    let (load_op, width) = if is_float {
        (if is_f64 { Op::MovsdL } else { Op::MovssL }, Width::W64)
    } else {
        (Op::Load, value_width(&res_ty))
    };
    mem(sel, Reg::V(addr), 0, load_op, width, dst);

    // advance: cursor += step; bump the overflow area only when the
    // register path was not taken.
    let new_off = sel.alloc_vreg();
    sel.emit(MInst::new(op_id(Op::AddI), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(new_off)), Operand::Reg(Reg::V(off)), Operand::Imm(step)]));
    let mut off_m = sel.mem_of(mir, ap);
    off_m.disp += field_disp;
    sel.emit(MInst::new(
        op_id(Op::Store),
        Width::W32,
        smallvec::smallvec![Operand::Reg(Reg::V(new_off)), Operand::Mem(off_m)],
    ));
    // overflow cursor bumps only when the register path was not
    // taken: bumped = cursor < limit ? ovf : ovf + 8. The Cmov's dst
    // is reuse-tied to ovf, so cmovAE brings in ovf + 8 exactly on the
    // overflow path (cc 0x2/B would invert it). The compare is
    // re-emitted: the first Cmov's flags were consumed and the
    // intervening address-load/add clobber them.
    let bumped = sel.alloc_vreg();
    let plus8 = sel.alloc_vreg();
    sel.emit(MInst::new(op_id(Op::AddI), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(plus8)), Operand::Reg(Reg::V(ovf)), Operand::Imm(8)]));
    sel.emit(MInst::new(op_id(Op::CmpI), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(off)), Operand::Imm(limit)]));
    sel.emit(MInst::new(op_id(Op::Cmov), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(bumped)), Operand::Reg(Reg::V(ovf)), Operand::Reg(Reg::V(plus8)), Operand::Imm(0x3)]));
    let mut ovf_m = sel.mem_of(mir, ap);
    ovf_m.disp += 8;
    sel.emit(MInst::new(
        op_id(Op::Store),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(bumped)), Operand::Mem(ovf_m)],
    ));
    true
}

/// Win64 `va_arg`: the `va_list` is a pointer to the next argument in
/// the caller's argument area. Every slot is eight bytes wide, so the
/// cursor advances by the argument's size rounded up to 8.
fn va_arg_win64(sel: &mut FuncSel, mir: &Function, inst: Inst) -> bool {
    let InstKind::VaArg { ap } = mir.insts[inst].kind else { unreachable!() };
    let res = mir.insts[inst].result.expect("va_arg has a result");
    let ty = mir.values[res].ty.clone();
    if matches!(ty, glcc_mir::Ty::WideInt { .. }) {
        panic!("glcc native backend: va_arg of {ty:?} is not yet supported");
    }
    let size = ty.size_bytes();
    let ap_addr = sel.value_vreg(mir, ap);
    let cursor = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::Load),
        Width::W64,
        smallvec::smallvec![
            Operand::Reg(Reg::V(cursor)),
            Operand::Mem(crate::machine::MemOperand { base: Some(Reg::V(ap_addr)), index: None, scale: 0, disp: 0, sym: None }),
        ],
    ));
    // An argument wider than one eightbyte starts on an eightbyte
    // boundary; narrower ones are already aligned.
    let addr = if size > 8 {
        let rounded = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::AddI),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(rounded)), Operand::Reg(Reg::V(cursor)), Operand::Imm(7)],
        ));
        let aligned = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::AndI),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(aligned)), Operand::Reg(Reg::V(rounded)), Operand::Imm(-8)],
        ));
        aligned
    } else {
        cursor
    };
    if ty.is_aggregate() && size > 8 {
        // Win64 passes aggregates wider than one eightbyte by reference,
        // so the cursor holds the address of the caller's copy.
        let ptr = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::Load),
            Width::W64,
            smallvec::smallvec![
                Operand::Reg(Reg::V(ptr)),
                Operand::Mem(crate::machine::MemOperand { base: Some(Reg::V(addr)), index: None, scale: 0, disp: 0, sym: None }),
            ],
        ));
        let align = glcc_mir::ty::ty_align(&ty).max(1).max(8) as u32;
        let slot = sel.ensure_slot(res, size.max(1) as u32, align);
        let dst = crate::machine::MemOperand { base: Some(Reg::FI(slot)), index: None, scale: 0, disp: 0, sym: None };
        let src = crate::machine::MemOperand { base: Some(Reg::V(ptr)), index: None, scale: 0, disp: 0, sym: None };
        copy_bytes(sel, &dst, &src, size, align as u64);
    } else if ty.is_aggregate() {
        let align = glcc_mir::ty::ty_align(&ty).max(1).max(8) as u32;
        let slot = sel.ensure_slot(res, size.max(1) as u32, align);
        let dst = crate::machine::MemOperand { base: Some(Reg::FI(slot)), index: None, scale: 0, disp: 0, sym: None };
        let src = crate::machine::MemOperand { base: Some(Reg::V(addr)), index: None, scale: 0, disp: 0, sym: None };
        copy_bytes(sel, &dst, &src, size, align as u64);
    } else {
        let dst = result_vreg(sel, mir, inst);
        let (load_op, width) = if matches!(ty, glcc_mir::Ty::Float(_)) {
            (if is_f64(mir, res) { Op::MovsdL } else { Op::MovssL }, Width::W64)
        } else {
            (Op::Load, value_width(&ty))
        };
        sel.emit(MInst::new(
            op_id(load_op),
            width,
            smallvec::smallvec![
                Operand::Reg(Reg::V(dst)),
                Operand::Mem(crate::machine::MemOperand { base: Some(Reg::V(addr)), index: None, scale: 0, disp: 0, sym: None }),
            ],
        ));
    }
    // By-reference aggregates occupy one pointer slot; everything else
    // advances by its size rounded up to an eightbyte. The cursor (not
    // the loaded address) is what moves.
    let step = if ty.is_aggregate() && size > 8 { 8 } else { size.next_multiple_of(8) as i64 };
    let next = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::AddI),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(next)), Operand::Reg(Reg::V(cursor)), Operand::Imm(step)],
    ));
    sel.emit(MInst::new(
        op_id(Op::Store),
        Width::W64,
        smallvec::smallvec![
            Operand::Reg(Reg::V(next)),
            Operand::Mem(crate::machine::MemOperand { base: Some(Reg::V(ap_addr)), index: None, scale: 0, disp: 0, sym: None }),
        ],
    ));
    true
}
