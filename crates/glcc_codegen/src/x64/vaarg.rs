use glcc_mir::{Function, Inst, InstKind, Value};

use crate::machine::{MInst, Operand, PReg, Reg, Width};
use crate::sel::{FuncSel, is_f64, result_vreg, value_width};

use super::abi;
use super::mem::copy_bytes;
use super::regs;
use super::tables::{Op, op_id};

/// va_arg of an aggregate (SysV register save area).
///
/// Pieces up to 16 bytes classify per eightbyte like a named argument:
/// INTEGER pieces occupy successive 8-byte GP save slots, SSE pieces
/// successive 16-byte XMM save slots (only the piece's own bytes at
/// the slot's base are the argument's). The register path is taken
/// only when both cursors still have room for every piece; otherwise
/// the whole argument comes from the overflow area, whose cursor is
/// aligned to the argument's stack alignment and advances by the
/// argument size rounded up to eightbytes. Aggregates over 16 bytes
/// (and non-struct aggregates, which have no pieces) always take the
/// overflow path. Register cursors advance only on the register path.
/// The result value is the fresh home slot's address.
fn va_arg_aggregate(sel: &mut FuncSel, mir: &Function, inst: Inst) -> bool {
    let InstKind::VaArg { ap: ap_val } = mir.insts[inst].kind else { unreachable!() };
    let res = mir.insts[inst].result.expect("va_arg has a result");
    let ty = mir.values[res].ty.clone();
    let size = ty.size_bytes();
    let pieces = if size <= 16 { abi::struct_pieces(&ty) } else { None };
    let ap_addr = sel.value_vreg(mir, ap_val);
    let load = |sel: &mut FuncSel, disp: i64, width: Width, dst: crate::machine::VReg| {
        sel.emit(MInst::new(
            op_id(Op::Load),
            width,
            smallvec::smallvec![
                Operand::Reg(Reg::V(dst)),
                Operand::Mem(crate::machine::MemOperand {
                    base: Some(Reg::V(ap_addr)),
                    index: None,
                    scale: 0,
                    disp,
                    sym: None
                })
            ],
        ));
    };
    // Defined once by the Cmov, whose dst is reuse-tied to its false
    // operand; the caller emits the compare immediately before it.
    let cmov_sel = |sel: &mut FuncSel, false_v: crate::machine::VReg, true_v: crate::machine::VReg, cc: i64| {
        let dst = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::Cmov),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(false_v)), Operand::Reg(Reg::V(true_v)), Operand::Imm(cc)],
        ));
        dst
    };
    let ovf_step = size.next_multiple_of(8) as i64;
    // The overflow cursor, aligned the way the caller aligned the
    // stack slot (see `stack_arg_align` in the call path).
    let ovf = sel.alloc_vreg();
    load(sel, 8, Width::W64, ovf);
    let align = abi::stack_arg_align(&ty);
    let align = if align > 0 && align & (align - 1) == 0 { align } else { 8 };
    let aligned_ovf = if align > 1 {
        let plus = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::AddI),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(plus)), Operand::Reg(Reg::V(ovf)), Operand::Imm(align - 1)],
        ));
        let aligned = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::AndI),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(aligned)), Operand::Reg(Reg::V(plus)), Operand::Imm(-align)],
        ));
        aligned
    } else {
        ovf
    };
    let slot = sel.ensure_slot(res, size.max(1) as u32, glcc_mir::ty::ty_align(&ty).max(1) as u32);
    let home = |disp: i64| crate::machine::MemOperand {
        base: Some(Reg::FI(slot)),
        index: None,
        scale: 0,
        disp,
        sym: None,
    };
    let copy_align = glcc_mir::ty::ty_align(&ty).max(1).max(8) as u64;

    let Some(pieces) = pieces else {
        // Overflow only: copy the whole argument and advance.
        let src = crate::machine::MemOperand {
            base: Some(Reg::V(aligned_ovf)),
            index: None,
            scale: 0,
            disp: 0,
            sym: None,
        };
        copy_bytes(sel, &home(0), &src, size, copy_align);
        let next = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::AddI),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(next)), Operand::Reg(Reg::V(aligned_ovf)), Operand::Imm(ovf_step)],
        ));
        let mut ovf_m = sel.mem_of(mir, ap_val);
        ovf_m.disp += 8;
        sel.emit(MInst::new(
            op_id(Op::Store),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(next)), Operand::Mem(ovf_m)],
        ));
        return true;
    };

    // Both cursors, as clean 64-bit values, and whether the register
    // save area still has room for every piece. Fits is materialized
    // as 0/1 so each per-piece select can re-derive flags from it.
    let gp_need = pieces.iter().filter(|(c, _)| *c == crate::machine::RegClass::Gpr).count() as i64;
    let fp_need = pieces.len() as i64 - gp_need;
    let gp_off = sel.alloc_vreg();
    load(sel, 0, Width::W32, gp_off);
    let fp_off = sel.alloc_vreg();
    load(sel, 4, Width::W32, fp_off);
    let save = sel.alloc_vreg();
    load(sel, 16, Width::W64, save);
    let extend = |sel: &mut FuncSel, v: crate::machine::VReg| {
        let wide = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::MovRR),
            Width::W32,
            smallvec::smallvec![Operand::Reg(Reg::V(wide)), Operand::Reg(Reg::V(v))],
        ));
        wide
    };
    let gp64 = extend(sel, gp_off);
    let fp64 = extend(sel, fp_off);
    let zero = sel.alloc_vreg();
    sel.emit(MInst::new(
        sel.isa.const_move_op(0),
        Width::W32,
        smallvec::smallvec![Operand::Reg(Reg::V(zero)), Operand::Imm(0)],
    ));
    let one = sel.alloc_vreg();
    sel.emit(MInst::new(
        sel.isa.const_move_op(1),
        Width::W32,
        smallvec::smallvec![Operand::Reg(Reg::V(one)), Operand::Imm(1)],
    ));
    // cc 0x6 (BE): cursor <= limit, unsigned — the equality case is
    // the last slot that still fits.
    sel.emit(MInst::new(
        op_id(Op::CmpI),
        Width::W32,
        smallvec::smallvec![Operand::Reg(Reg::V(gp_off)), Operand::Imm(48 - 8 * gp_need)],
    ));
    let fits_gp = cmov_sel(sel, zero, one, 0x6);
    sel.emit(MInst::new(
        op_id(Op::CmpI),
        Width::W32,
        smallvec::smallvec![Operand::Reg(Reg::V(fp_off)), Operand::Imm(176 - 16 * fp_need)],
    ));
    let fits = cmov_sel(sel, zero, fits_gp, 0x6);

    // Home each piece from its save slot or from the overflow area.
    let (mut gp_idx, mut fp_idx) = (0i64, 0i64);
    let mut piece_off = 0i64;
    for (class, piece_len) in &pieces {
        let (cursor, stride, idx) = match class {
            crate::machine::RegClass::Vec | crate::machine::RegClass::Vmx => {
                let i = fp_idx;
                fp_idx += 1;
                (fp64, 16, i)
            }
            _ => {
                let i = gp_idx;
                gp_idx += 1;
                (gp64, 8, i)
            }
        };
        let at_cursor = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::AddRR),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(at_cursor)), Operand::Reg(Reg::V(save)), Operand::Reg(Reg::V(cursor))],
        ));
        let reg_src = if stride * idx > 0 {
            let a = sel.alloc_vreg();
            sel.emit(MInst::new(
                op_id(Op::AddI),
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(a)), Operand::Reg(Reg::V(at_cursor)), Operand::Imm(stride * idx)],
            ));
            a
        } else {
            at_cursor
        };
        let ovf_src = if piece_off > 0 {
            let a = sel.alloc_vreg();
            sel.emit(MInst::new(
                op_id(Op::AddI),
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(a)), Operand::Reg(Reg::V(aligned_ovf)), Operand::Imm(piece_off)],
            ));
            a
        } else {
            aligned_ovf
        };
        sel.emit(MInst::new(op_id(Op::CmpI), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(fits)), Operand::Imm(0)]));
        let src_v = cmov_sel(sel, ovf_src, reg_src, 0x5);
        let src = crate::machine::MemOperand {
            base: Some(Reg::V(src_v)),
            index: None,
            scale: 0,
            disp: 0,
            sym: None,
        };
        copy_bytes(sel, &home(piece_off), &src, *piece_len, copy_align);
        piece_off += *piece_len as i64;
    }

    // Advance each cursor only on the path that consumed it. The
    // compares are re-emitted per select: the intervening adds and
    // stores clobbered the flags.
    let advance = |sel: &mut FuncSel, cursor: crate::machine::VReg, step: i64, disp: i64, width: Width| {
        if step == 0 {
            return;
        }
        let bumped = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::AddI),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(bumped)), Operand::Reg(Reg::V(cursor)), Operand::Imm(step)],
        ));
        sel.emit(MInst::new(op_id(Op::CmpI), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(fits)), Operand::Imm(0)]));
        let next = cmov_sel(sel, cursor, bumped, 0x5);
        let mut m = sel.mem_of(mir, ap_val);
        m.disp += disp;
        sel.emit(MInst::new(op_id(Op::Store), width, smallvec::smallvec![Operand::Reg(Reg::V(next)), Operand::Mem(m)]));
    };
    advance(sel, gp64, 8 * gp_need, 0, Width::W32);
    advance(sel, fp64, 16 * fp_need, 4, Width::W32);
    // Overflow cursor: aligned_ovf + step when taken from overflow.
    let ovf_next = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::AddI),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(ovf_next)), Operand::Reg(Reg::V(aligned_ovf)), Operand::Imm(ovf_step)],
    ));
    sel.emit(MInst::new(op_id(Op::CmpI), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(fits)), Operand::Imm(0)]));
    let ovf_stored = cmov_sel(sel, ovf_next, ovf, 0x5);
    let mut ovf_m = sel.mem_of(mir, ap_val);
    ovf_m.disp += 8;
    sel.emit(MInst::new(
        op_id(Op::Store),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(ovf_stored)), Operand::Mem(ovf_m)],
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
        sel.emit(MInst::new(op_id(Op::Store), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(base)), Operand::Mem(m)]));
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
        sel.emit(MInst::new(op_id(Op::Store), width, smallvec::smallvec![Operand::Reg(Reg::V(v)), Operand::Mem(m)]));
    };
    let gp = sel.alloc_vreg();
    sel.emit(MInst::new(
        sel.isa.const_move_op(sel.va_gp_off),
        Width::W32,
        smallvec::smallvec![Operand::Reg(Reg::V(gp)), Operand::Imm(sel.va_gp_off)],
    ));
    field(sel, Operand::Reg(Reg::V(gp)), 0, Width::W32);
    let fp = sel.alloc_vreg();
    sel.emit(MInst::new(
        sel.isa.const_move_op(sel.va_fp_off),
        Width::W32,
        smallvec::smallvec![Operand::Reg(Reg::V(fp)), Operand::Imm(sel.va_fp_off)],
    ));
    field(sel, Operand::Reg(Reg::V(fp)), 4, Width::W32);
    let ovf = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::Lea),
        Width::W64,
        smallvec::smallvec![
            Operand::Reg(Reg::V(ovf)),
            Operand::Mem(crate::machine::MemOperand {
                base: Some(Reg::P(PReg::gpr(regs::RBP))),
                index: None,
                scale: 0,
                disp: sel.va_overflow_disp,
                sym: None
            }),
        ],
    ));
    field(sel, Operand::Reg(Reg::V(ovf)), 8, Width::W64);
    let save = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::Lea),
        Width::W64,
        smallvec::smallvec![
            Operand::Reg(Reg::V(save)),
            Operand::Mem(crate::machine::MemOperand {
                base: Some(Reg::FI(save_slot)),
                index: None,
                scale: 0,
                disp: 0,
                sym: None
            }),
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
    if res_ty.is_aggregate() {
        return va_arg_aggregate(sel, mir, inst);
    }
    if matches!(res_ty, glcc_mir::Ty::WideInt { .. }) {
        panic!("glcc native backend: va_arg of {res_ty:?} is not yet supported");
    }
    // SysV passes long double wholly on the stack (16-byte slot in
    // the overflow area, never the FP register save area): read it
    // there and bump the overflow cursor by the full slot.
    if matches!(res_ty, glcc_mir::Ty::Float(glcc_mir::FloatKind::F80)) {
        let ap_addr = sel.value_vreg(mir, ap);
        let dst = result_vreg(sel, mir, inst);
        let ovf = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::Load),
            Width::W64,
            smallvec::smallvec![
                Operand::Reg(Reg::V(ovf)),
                Operand::Mem(crate::machine::MemOperand {
                    base: Some(Reg::V(ap_addr)),
                    index: None,
                    scale: 0,
                    disp: 8,
                    sym: None
                })
            ],
        ));
        sel.emit(MInst::new(
            op_id(Op::MovupsL),
            Width::W64,
            smallvec::smallvec![
                Operand::Reg(Reg::V(dst)),
                Operand::Mem(crate::machine::MemOperand {
                    base: Some(Reg::V(ovf)),
                    index: None,
                    scale: 0,
                    disp: 0,
                    sym: None
                })
            ],
        ));
        let bumped = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::AddI),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(bumped)), Operand::Reg(Reg::V(ovf)), Operand::Imm(16)],
        ));
        let mut ovf_m = sel.mem_of(mir, ap);
        ovf_m.disp += 8;
        sel.emit(MInst::new(op_id(Op::Store), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(bumped)), Operand::Mem(ovf_m)]));
        return true;
    }
    // Vectors up to 16 bytes ride one FP save slot like F128;
    // wider vectors would need two slots (32 bytes), which the
    // wide-float carrier cannot hold here.
    if matches!(res_ty, glcc_mir::Ty::Vector { .. }) && res_ty.size_bytes() > 16 {
        panic!("glcc native backend: va_arg of {res_ty:?} is not yet supported");
    }
    let is_float = matches!(res_ty, glcc_mir::Ty::Float(_)) || matches!(res_ty, glcc_mir::Ty::Vector { .. });
    let is_f64 = is_f64(mir, res);

    // cursor field: +0 for GP, +4 for FP; limits 48 / 176.
    let (field_disp, limit, step): (i64, i64, i64) = if is_float { (4, 176, 16) } else { (0, 48, 8) };
    let ap_addr = sel.value_vreg(mir, ap);

    let mem = |sel: &mut FuncSel, base: crate::machine::Reg, disp: i64, op: Op, width: Width, dst: crate::machine::VReg| {
        sel.emit(MInst::new(
            op_id(op),
            width,
            smallvec::smallvec![
                Operand::Reg(Reg::V(dst)),
                Operand::Mem(crate::machine::MemOperand {
                    base: Some(base),
                    index: None,
                    scale: 0,
                    disp,
                    sym: None
                })
            ],
        ));
    };

    let off = sel.alloc_vreg();
    mem(sel, Reg::V(ap_addr), field_disp, Op::Load, Width::W32, off);
    // reg_save_area + offset
    let save = sel.alloc_vreg();
    mem(sel, Reg::V(ap_addr), 16, Op::Load, Width::W64, save);
    let off64 = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::MovRR),
        Width::W32,
        smallvec::smallvec![Operand::Reg(Reg::V(off64)), Operand::Reg(Reg::V(off))],
    ));
    let reg_addr = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::AddRR),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(reg_addr)), Operand::Reg(Reg::V(save)), Operand::Reg(Reg::V(off64))],
    ));
    let ovf = sel.alloc_vreg();
    mem(sel, Reg::V(ap_addr), 8, Op::Load, Width::W64, ovf);
    // addr = cursor < limit ? reg_path : overflow
    sel.emit(MInst::new(op_id(Op::CmpI), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(off)), Operand::Imm(limit)]));
    // addr = cursor < limit ? reg_path : overflow: defined once, tied
    // to the overflow (false) path.
    let addr = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::Cmov),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(addr)), Operand::Reg(Reg::V(ovf)), Operand::Reg(Reg::V(reg_addr)), Operand::Imm(0x2)],
    ));

    // the value itself
    let dst = result_vreg(sel, mir, inst);
    let is_wide = matches!(res_ty, glcc_mir::Ty::Float(glcc_mir::FloatKind::F128)) || matches!(res_ty, glcc_mir::Ty::Vector { .. });
    let (load_op, width) = if is_wide {
        (Op::MovupsL, Width::W64)
    } else if is_float {
        (if is_f64 { Op::MovsdL } else { Op::MovssL }, Width::W64)
    } else {
        (Op::Load, value_width(&res_ty))
    };
    mem(sel, Reg::V(addr), 0, load_op, width, dst);

    // advance: cursor += step; bump the overflow area only when the
    // register path was not taken.
    let new_off = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::AddI),
        Width::W32,
        smallvec::smallvec![Operand::Reg(Reg::V(new_off)), Operand::Reg(Reg::V(off)), Operand::Imm(step)],
    ));
    let mut off_m = sel.mem_of(mir, ap);
    off_m.disp += field_disp;
    sel.emit(MInst::new(
        op_id(Op::Store),
        Width::W32,
        smallvec::smallvec![Operand::Reg(Reg::V(new_off)), Operand::Mem(off_m)],
    ));
    // overflow cursor bumps only when the register path was not
    // taken: bumped = cursor < limit ? ovf : ovf + slot. The Cmov's dst
    // is reuse-tied to ovf, so cmovAE brings in ovf + slot exactly on the
    // overflow path (cc 0x2/B would invert it). The compare is
    // re-emitted: the first Cmov's flags were consumed and the
    // intervening address-load/add clobber them. An overflowed wide
    // argument occupies a full 16-byte slot.
    let bumped = sel.alloc_vreg();
    let plus8 = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::AddI),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(plus8)), Operand::Reg(Reg::V(ovf)), Operand::Imm(if is_wide { 16 } else { 8 })],
    ));
    sel.emit(MInst::new(op_id(Op::CmpI), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(off)), Operand::Imm(limit)]));
    sel.emit(MInst::new(
        op_id(Op::Cmov),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(bumped)), Operand::Reg(Reg::V(ovf)), Operand::Reg(Reg::V(plus8)), Operand::Imm(0x3)],
    ));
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
            Operand::Mem(crate::machine::MemOperand {
                base: Some(Reg::V(ap_addr)),
                index: None,
                scale: 0,
                disp: 0,
                sym: None
            }),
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
                Operand::Mem(crate::machine::MemOperand {
                    base: Some(Reg::V(addr)),
                    index: None,
                    scale: 0,
                    disp: 0,
                    sym: None
                }),
            ],
        ));
        let align = glcc_mir::ty::ty_align(&ty).max(1).max(8) as u32;
        let slot = sel.ensure_slot(res, size.max(1) as u32, align);
        let dst = crate::machine::MemOperand {
            base: Some(Reg::FI(slot)),
            index: None,
            scale: 0,
            disp: 0,
            sym: None,
        };
        let src = crate::machine::MemOperand {
            base: Some(Reg::V(ptr)),
            index: None,
            scale: 0,
            disp: 0,
            sym: None,
        };
        copy_bytes(sel, &dst, &src, size, align as u64);
    } else if ty.is_aggregate() {
        let align = glcc_mir::ty::ty_align(&ty).max(1).max(8) as u32;
        let slot = sel.ensure_slot(res, size.max(1) as u32, align);
        let dst = crate::machine::MemOperand {
            base: Some(Reg::FI(slot)),
            index: None,
            scale: 0,
            disp: 0,
            sym: None,
        };
        let src = crate::machine::MemOperand {
            base: Some(Reg::V(addr)),
            index: None,
            scale: 0,
            disp: 0,
            sym: None,
        };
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
                Operand::Mem(crate::machine::MemOperand {
                    base: Some(Reg::V(addr)),
                    index: None,
                    scale: 0,
                    disp: 0,
                    sym: None
                }),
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
            Operand::Mem(crate::machine::MemOperand {
                base: Some(Reg::V(ap_addr)),
                index: None,
                scale: 0,
                disp: 0,
                sym: None
            }),
        ],
    ));
    true
}
