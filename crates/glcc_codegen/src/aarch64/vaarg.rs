use glcc_mir::{Function, Inst, InstKind, Ty, Value};

use crate::machine::{MInst, Operand, PReg, Reg, Width};
use crate::sel::{FuncSel, result_vreg, value_width};

use super::abi;
use super::enc;
use super::helpers::float_width;
use super::mem::copy_bytes;
use super::regs;
use super::tables::{Op, op_id};

// -- va_list (AAPCS64) -------------------------------------------------------

/// Seed the 32-byte tag {__stack, __gr_top, __vr_top, __gr_offs,
/// __vr_offs}. Offsets are descending and signed; negative means
/// registers remain.
pub(super) fn va_start(sel: &mut FuncSel, mir: &Function, ap: Value) {
    let save_slot = sel.va_save_slot.expect("va_start without a variadic prelude");
    let field = |sel: &mut FuncSel, vr: crate::machine::VReg, disp: i64, width: Width| {
        let mut m = sel.mem_of(mir, ap);
        m.disp += disp;
        sel.emit(MInst::new(op_id(Op::Store), width, smallvec::smallvec![Operand::Reg(Reg::V(vr)), Operand::Mem(m)]));
    };
    let ovf = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::Lea),
        Width::W64,
        smallvec::smallvec![
            Operand::Reg(Reg::V(ovf)),
            Operand::Mem(crate::machine::MemOperand {
                base: Some(Reg::P(PReg::gpr(regs::X29))),
                index: None,
                scale: 0,
                disp: sel.va_overflow_disp,
                sym: None
            }),
        ],
    ));
    field(sel, ovf, 0, Width::W64);
    let gr_top = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::Lea),
        Width::W64,
        smallvec::smallvec![
            Operand::Reg(Reg::V(gr_top)),
            Operand::Mem(crate::machine::MemOperand {
                base: Some(Reg::FI(save_slot)),
                index: None,
                scale: 0,
                disp: 64,
                sym: None
            }),
        ],
    ));
    field(sel, gr_top, 8, Width::W64);
    let vr_top = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::Lea),
        Width::W64,
        smallvec::smallvec![
            Operand::Reg(Reg::V(vr_top)),
            Operand::Mem(crate::machine::MemOperand {
                base: Some(Reg::FI(save_slot)),
                index: None,
                scale: 0,
                disp: 192,
                sym: None
            }),
        ],
    ));
    field(sel, vr_top, 16, Width::W64);
    let goff = sel.alloc_vreg();
    sel.emit(MInst::new(
        sel.isa.const_move_op(sel.va_gp_off),
        Width::W32,
        smallvec::smallvec![Operand::Reg(Reg::V(goff)), Operand::Imm(sel.va_gp_off)],
    ));
    field(sel, goff, 24, Width::W32);
    let voff = sel.alloc_vreg();
    sel.emit(MInst::new(
        sel.isa.const_move_op(sel.va_fp_off),
        Width::W32,
        smallvec::smallvec![Operand::Reg(Reg::V(voff)), Operand::Imm(sel.va_fp_off)],
    ));
    field(sel, voff, 28, Width::W32);
}

/// One scalar read through a register/stack cursor pair: GP is
/// (offset@24, top@8, step 8); VR is (offset@28, top@16, step 16).
/// Negative offsets read the save area; the stack pointer bumps only
/// on the stack path.
fn va_scalar_path(sel: &mut FuncSel, mir: &Function, ap: Value, off_field: i64, top_field: i64, step: i64, dst: crate::machine::VReg, width: Width, float: bool) {
    let ap_addr = sel.value_vreg(mir, ap);
    let load = |sel: &mut FuncSel, base: crate::machine::Reg, disp: i64, width: Width, dst: crate::machine::VReg, float: bool| {
        let op = if float { Op::FLoad } else { Op::Load };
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
    let offs = sel.alloc_vreg();
    load(sel, Reg::V(ap_addr), off_field, Width::W32, offs, false);
    let top = sel.alloc_vreg();
    load(sel, Reg::V(ap_addr), top_field, Width::W64, top, false);
    let stack = sel.alloc_vreg();
    load(sel, Reg::V(ap_addr), 0, Width::W64, stack, false);
    // in_reg = offs < 0 (signed).
    sel.emit(MInst::new(op_id(Op::CmpI), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(offs)), Operand::Imm(0)]));
    let in_reg = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::Cset),
        Width::W32,
        smallvec::smallvec![Operand::Reg(Reg::V(in_reg)), Operand::Imm(enc::cc::LT as i64)],
    ));
    let offs_wide = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::Sxtw),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(offs_wide)), Operand::Reg(Reg::V(offs))],
    ));
    let reg_addr = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::AddRR),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(reg_addr)), Operand::Reg(Reg::V(top)), Operand::Reg(Reg::V(offs_wide))],
    ));
    let addr = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::Csel),
        Width::W64,
        smallvec::smallvec![
            Operand::Reg(Reg::V(addr)),
            Operand::Reg(Reg::V(reg_addr)),
            Operand::Reg(Reg::V(stack)),
            Operand::Imm(enc::cc::NE as i64)
        ],
    ));
    load(sel, Reg::V(addr), 0, width, dst, float);
    // Advance the cursor (registers) and the stack pointer (stack path).
    let bumped = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::AddI),
        Width::W32,
        smallvec::smallvec![Operand::Reg(Reg::V(bumped)), Operand::Reg(Reg::V(offs)), Operand::Imm(step)],
    ));
    let new_offs = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::Csel),
        Width::W32,
        smallvec::smallvec![
            Operand::Reg(Reg::V(new_offs)),
            Operand::Reg(Reg::V(bumped)),
            Operand::Reg(Reg::V(offs)),
            Operand::Imm(enc::cc::NE as i64)
        ],
    ));
    let mut off_m = sel.mem_of(mir, ap);
    off_m.disp += off_field;
    sel.emit(MInst::new(
        op_id(Op::Store),
        Width::W32,
        smallvec::smallvec![Operand::Reg(Reg::V(new_offs)), Operand::Mem(off_m)],
    ));
    let stack8 = sel.alloc_vreg();
    let stack_step = if width == Width::W128 { 16 } else { 8 };
    sel.emit(MInst::new(
        op_id(Op::AddI),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(stack8)), Operand::Reg(Reg::V(stack)), Operand::Imm(stack_step)],
    ));
    let new_stack = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::Csel),
        Width::W64,
        smallvec::smallvec![
            Operand::Reg(Reg::V(new_stack)),
            Operand::Reg(Reg::V(stack)),
            Operand::Reg(Reg::V(stack8)),
            Operand::Imm(enc::cc::NE as i64)
        ],
    ));
    let stack_m = sel.mem_of(mir, ap);
    sel.emit(MInst::new(
        op_id(Op::Store),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(new_stack)), Operand::Mem(stack_m)],
    ));
}

/// Round a 16-byte-aligned composite's GP cursor toward zero to an even
/// slot (a 16-aligned argument starts at an even X register).
fn va_gp_align16(sel: &mut FuncSel, mir: &Function, ap: Value) {
    let ap_addr = sel.value_vreg(mir, ap);
    let offs = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::Load),
        Width::W32,
        smallvec::smallvec![
            Operand::Reg(Reg::V(offs)),
            Operand::Mem(crate::machine::MemOperand {
                base: Some(Reg::V(ap_addr)),
                index: None,
                scale: 0,
                disp: 24,
                sym: None
            })
        ],
    ));
    sel.emit(MInst::new(op_id(Op::CmpI), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(offs)), Operand::Imm(0)]));
    let in_regs = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::Cset),
        Width::W32,
        smallvec::smallvec![Operand::Reg(Reg::V(in_regs)), Operand::Imm(enc::cc::LT as i64)],
    ));
    // (offs + 15) & -16 rounds -56 up to -48 in place.
    let plus = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::AddI),
        Width::W32,
        smallvec::smallvec![Operand::Reg(Reg::V(plus)), Operand::Reg(Reg::V(offs)), Operand::Imm(15)],
    ));
    let mask = sel.alloc_vreg();
    sel.emit(MInst::new(
        sel.isa.const_move_op(-16),
        Width::W32,
        smallvec::smallvec![Operand::Reg(Reg::V(mask)), Operand::Imm(-16)],
    ));
    let rounded = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::AndRR),
        Width::W32,
        smallvec::smallvec![Operand::Reg(Reg::V(rounded)), Operand::Reg(Reg::V(plus)), Operand::Reg(Reg::V(mask))],
    ));
    let new_offs = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::Csel),
        Width::W32,
        smallvec::smallvec![
            Operand::Reg(Reg::V(new_offs)),
            Operand::Reg(Reg::V(rounded)),
            Operand::Reg(Reg::V(offs)),
            Operand::Imm(enc::cc::NE as i64)
        ],
    ));
    let mut off_m = sel.mem_of(mir, ap);
    off_m.disp += 24;
    sel.emit(MInst::new(
        op_id(Op::Store),
        Width::W32,
        smallvec::smallvec![Operand::Reg(Reg::V(new_offs)), Operand::Mem(off_m)],
    ));
}

/// Read the next variadic argument. Scalars read through one
/// register/stack path; aggregates land in a fresh slot whose address
/// is the result (aggregates are addresses in MIR).
pub(super) fn va_arg(sel: &mut FuncSel, mir: &Function, inst: Inst) -> bool {
    let InstKind::VaArg { ap } = mir.insts[inst].kind else { unreachable!() };
    let res = mir.insts[inst].result.expect("va_arg has a result");
    let res_ty = mir.values[res].ty.clone();
    if matches!(res_ty, Ty::WideInt { .. }) {
        panic!("glcc native backend: va_arg of {res_ty:?} is not yet supported");
    }
    if res_ty.is_aggregate() {
        return va_arg_aggregate(sel, mir, inst, ap);
    }
    let is_float = matches!(res_ty, Ty::Float(_));
    let dst = result_vreg(sel, mir, inst);
    if is_float && sel.isa.soft_float_variadic() {
        // Soft-float variadics: the bits rode in GP registers (or
        // the stack overflow), so read through the GP cursor and
        // move into the FP result register.
        let width = float_width(mir, res);
        if width == Width::W128 {
            let slot = sel.slot(16, 16);
            for half in 0..2 {
                let tmp = sel.alloc_vreg();
                va_scalar_path(sel, mir, ap, 24, 8, 8, tmp, Width::W64, false);
                sel.emit(MInst::new(
                    op_id(Op::Store),
                    Width::W64,
                    smallvec::smallvec![
                        Operand::Reg(Reg::V(tmp)),
                        Operand::Mem(crate::machine::MemOperand {
                            base: Some(Reg::FI(slot)),
                            index: None,
                            scale: 0,
                            disp: half * 8,
                            sym: None
                        })
                    ],
                ));
            }
            sel.emit(MInst::new(
                op_id(Op::FLoad),
                Width::W128,
                smallvec::smallvec![
                    Operand::Reg(Reg::V(dst)),
                    Operand::Mem(crate::machine::MemOperand {
                        base: Some(Reg::FI(slot)),
                        index: None,
                        scale: 0,
                        disp: 0,
                        sym: None
                    })
                ],
            ));
        } else {
            let tmp = sel.alloc_vreg();
            va_scalar_path(sel, mir, ap, 24, 8, 8, tmp, width, false);
            sel.emit(MInst::new(
                op_id(Op::GprToVec),
                width,
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(tmp))],
            ));
        }
        return true;
    }
    let (off_field, top_field, step) = if is_float { (28i64, 16i64, 16i64) } else { (24, 8, 8) };
    let width = if is_float { float_width(mir, res) } else { value_width(&res_ty) };
    va_scalar_path(sel, mir, ap, off_field, top_field, step, dst, width, is_float);
    true
}

/// Aggregate va_arg: multi-piece arguments follow the whole-argument
/// rule (one fit check gates every piece and the cursor updates
/// together); single pieces read through the scalar path. HFAs read
/// their V-register pieces at any size; other aggregates over
/// 16 bytes cross by reference (the pointer rides the GP path).
fn va_arg_aggregate(sel: &mut FuncSel, mir: &Function, inst: Inst, ap: Value) -> bool {
    let res = mir.insts[inst].result.expect("va_arg has a result");
    let ty = mir.values[res].ty.clone();
    let size = ty.size_bytes();
    let ap_addr = sel.value_vreg(mir, ap);
    let hfa = abi::hfa_pieces(&ty);
    if size > 16 && hfa.is_none() {
        // By reference: the pointer rides the GP path.
        let ptr = sel.alloc_vreg();
        va_scalar_path(sel, mir, ap, 24, 8, 8, ptr, Width::W64, false);
        let slot = sel.slot(size.max(1) as u32, glcc_mir::ty::ty_align(&ty).max(1).max(8) as u32);
        sel.set_slot(res, slot);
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
        copy_bytes(sel, &dst, &src, size, glcc_mir::ty::ty_align(&ty).max(1).max(8) as u64);
        return true;
    }
    // Piece layout: HFA members at member width, else 8-byte chunks.
    // 16-byte-aligned multi-chunk composites start at an even X
    // register (single-chunk and HFA pieces need no pair).
    if (hfa.is_none() || sel.isa.soft_float_variadic()) && glcc_mir::ty::ty_align(&ty) == 16 && size > 8 {
        va_gp_align16(sel, mir, ap);
    }
    // Soft-float variadics carry aggregate pieces in GP registers:
    // read HFAs as 8-byte GP chunks (the by-reference test above
    // still uses the hard-float HFA classification).
    let soft = sel.isa.soft_float_variadic();
    let pieces: Vec<(u64, bool, u64)> = if soft {
        let chunks = size.div_ceil(8);
        (0..chunks).map(|i| (i * 8, false, 8)).collect()
    } else {
        match hfa {
        Some(widths) => {
            let mut off = 0u64;
            widths
                .iter()
                .map(|&w| {
                    let p = (off, true, w);
                    off += w;
                    p
                })
                .collect()
        }
        None => {
            let chunks = size.div_ceil(8);
            (0..chunks).map(|i| (i * 8, false, 8)).collect()
        }
        }
    };
    let slot = sel.slot(size.max(1) as u32, glcc_mir::ty::ty_align(&ty).max(1).max(8) as u32);
    sel.set_slot(res, slot);
    let piece_width = |w: u64| match w {
        16 => Width::W128,
        8 => Width::W64,
        _ => Width::W32,
    };
    if pieces.len() == 1 {
        // One piece: the scalar path reads it whole.
        let (off, float, width) = pieces[0];
        let tmp = sel.alloc_vreg_class(if float { crate::machine::RegClass::Vec } else { crate::machine::RegClass::Gpr });
        let (off_field, top_field, step) = if float { (28i64, 16i64, 16i64) } else { (24, 8, 8) };
        va_scalar_path(sel, mir, ap, off_field, top_field, step, tmp, piece_width(width), float);
        let dst = crate::machine::MemOperand {
            base: Some(Reg::FI(slot)),
            index: None,
            scale: 0,
            disp: off as i64,
            sym: None,
        };
        let (op, w) = if float { (Op::FStore, piece_width(width)) } else { (Op::Store, Width::W64) };
        sel.emit(MInst::new(op_id(op), w, smallvec::smallvec![Operand::Reg(Reg::V(tmp)), Operand::Mem(dst)]));
        return true;
    }
    // Whole-argument read: gp_end <= 0 && fp_end <= 0 means every
    // piece still sits in the register files.
    let load32 = |sel: &mut FuncSel, disp: i64, dst: crate::machine::VReg| {
        sel.emit(MInst::new(
            op_id(Op::Load),
            Width::W32,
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
    let load64 = |sel: &mut FuncSel, disp: i64, dst: crate::machine::VReg| {
        sel.emit(MInst::new(
            op_id(Op::Load),
            Width::W64,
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
    let gp_cur = sel.alloc_vreg();
    load32(sel, 24, gp_cur);
    let fp_cur = sel.alloc_vreg();
    load32(sel, 28, fp_cur);
    let gp_base = sel.alloc_vreg();
    load64(sel, 8, gp_base);
    let fp_base = sel.alloc_vreg();
    load64(sel, 16, fp_base);
    let stack = sel.alloc_vreg();
    load64(sel, 0, stack);
    let gp_bytes = pieces.iter().filter(|(_, f, _)| !*f).count() as i64 * 8;
    let fp_bytes = pieces.iter().filter(|(_, f, _)| *f).count() as i64 * 16;
    let gp_end = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::AddI),
        Width::W32,
        smallvec::smallvec![Operand::Reg(Reg::V(gp_end)), Operand::Reg(Reg::V(gp_cur)), Operand::Imm(gp_bytes)],
    ));
    let fp_end = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::AddI),
        Width::W32,
        smallvec::smallvec![Operand::Reg(Reg::V(fp_end)), Operand::Reg(Reg::V(fp_cur)), Operand::Imm(fp_bytes)],
    ));
    sel.emit(MInst::new(op_id(Op::CmpI), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(gp_end)), Operand::Imm(0)]));
    let gp_ok = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::Cset),
        Width::W32,
        smallvec::smallvec![Operand::Reg(Reg::V(gp_ok)), Operand::Imm(enc::cc::LE as i64)],
    ));
    sel.emit(MInst::new(op_id(Op::CmpI), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(fp_end)), Operand::Imm(0)]));
    let fp_ok = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::Cset),
        Width::W32,
        smallvec::smallvec![Operand::Reg(Reg::V(fp_ok)), Operand::Imm(enc::cc::LE as i64)],
    ));
    let in_regs = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::AndRR),
        Width::W32,
        smallvec::smallvec![Operand::Reg(Reg::V(in_regs)), Operand::Reg(Reg::V(gp_ok)), Operand::Reg(Reg::V(fp_ok))],
    ));
    // The AND above does not set flags (S=0): the csels below consume
    // NE from this compare. The flag-preserving adds/loads between
    // here and the cursor updates keep it live.
    sel.emit(MInst::new(op_id(Op::CmpI), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(in_regs)), Operand::Imm(0)]));
    // Fetch each piece into the home slot from either path.
    let mut gp_at = 0i64;
    let mut fp_at = 0i64;
    for (off, float, width) in &pieces {
        let (cur, base, piece_at) = if *float {
            let at = fp_at;
            fp_at += 16;
            (fp_cur, fp_base, at)
        } else {
            let at = gp_at;
            gp_at += 8;
            (gp_cur, gp_base, at)
        };
        let cur_wide = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::Sxtw),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(cur_wide)), Operand::Reg(Reg::V(cur))],
        ));
        let reg_base = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::AddRR),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(reg_base)), Operand::Reg(Reg::V(base)), Operand::Reg(Reg::V(cur_wide))],
        ));
        let reg_addr = sel.alloc_vreg();
        if piece_at != 0 {
            sel.emit(MInst::new(
                op_id(Op::AddI),
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(reg_addr)), Operand::Reg(Reg::V(reg_base)), Operand::Imm(piece_at)],
            ));
        } else {
            sel.emit(MInst::new(
                op_id(Op::MovRR),
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(reg_addr)), Operand::Reg(Reg::V(reg_base))],
            ));
        }
        let stack_addr = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::AddI),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(stack_addr)), Operand::Reg(Reg::V(stack)), Operand::Imm(*off as i64)],
        ));
        let addr = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::Csel),
            Width::W64,
            smallvec::smallvec![
                Operand::Reg(Reg::V(addr)),
                Operand::Reg(Reg::V(reg_addr)),
                Operand::Reg(Reg::V(stack_addr)),
                Operand::Imm(enc::cc::NE as i64)
            ],
        ));
        let tmp = sel.alloc_vreg_class(if *float { crate::machine::RegClass::Vec } else { crate::machine::RegClass::Gpr });
        let (lop, lw) = if *float { (Op::FLoad, piece_width(*width)) } else { (Op::Load, Width::W64) };
        sel.emit(MInst::new(
            op_id(lop),
            lw,
            smallvec::smallvec![
                Operand::Reg(Reg::V(tmp)),
                Operand::Mem(crate::machine::MemOperand {
                    base: Some(Reg::V(addr)),
                    index: None,
                    scale: 0,
                    disp: 0,
                    sym: None
                })
            ],
        ));
        let (sop, sw) = if *float { (Op::FStore, piece_width(*width)) } else { (Op::Store, Width::W64) };
        let dst = crate::machine::MemOperand {
            base: Some(Reg::FI(slot)),
            index: None,
            scale: 0,
            disp: *off as i64,
            sym: None,
        };
        sel.emit(MInst::new(op_id(sop), sw, smallvec::smallvec![Operand::Reg(Reg::V(tmp)), Operand::Mem(dst)]));
    }
    // Cursor updates: register paths move by their byte counts, the
    // stack pointer only on the stack path.
    let new_gp = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::Csel),
        Width::W32,
        smallvec::smallvec![
            Operand::Reg(Reg::V(new_gp)),
            Operand::Reg(Reg::V(gp_end)),
            Operand::Reg(Reg::V(gp_cur)),
            Operand::Imm(enc::cc::NE as i64)
        ],
    ));
    let mut gm = sel.mem_of(mir, ap);
    gm.disp += 24;
    sel.emit(MInst::new(
        op_id(Op::Store),
        Width::W32,
        smallvec::smallvec![Operand::Reg(Reg::V(new_gp)), Operand::Mem(gm)],
    ));
    let new_fp = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::Csel),
        Width::W32,
        smallvec::smallvec![
            Operand::Reg(Reg::V(new_fp)),
            Operand::Reg(Reg::V(fp_end)),
            Operand::Reg(Reg::V(fp_cur)),
            Operand::Imm(enc::cc::NE as i64)
        ],
    ));
    let mut fm = sel.mem_of(mir, ap);
    fm.disp += 28;
    sel.emit(MInst::new(
        op_id(Op::Store),
        Width::W32,
        smallvec::smallvec![Operand::Reg(Reg::V(new_fp)), Operand::Mem(fm)],
    ));
    let stack_step = size.next_multiple_of(8) as i64;
    let stack8 = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::AddI),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(stack8)), Operand::Reg(Reg::V(stack)), Operand::Imm(stack_step)],
    ));
    let new_stack = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::Csel),
        Width::W64,
        smallvec::smallvec![
            Operand::Reg(Reg::V(new_stack)),
            Operand::Reg(Reg::V(stack)),
            Operand::Reg(Reg::V(stack8)),
            Operand::Imm(enc::cc::NE as i64)
        ],
    ));
    let sm = sel.mem_of(mir, ap);
    sel.emit(MInst::new(
        op_id(Op::Store),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(new_stack)), Operand::Mem(sm)],
    ));
    true
}
