use glcc_mir::{Function, Inst, InstKind, Ty, Value};

use crate::machine::{MInst, Operand, Reg, Width};
use crate::sel::{FuncSel, result_vreg, value_width};

use super::helpers::{check_no_quad, float_width};
use super::mem::copy_bytes;
use super::regs;
use super::tables::{Op, op_id};

/// Old-style (ELFv1 big-endian) va_list: a single pointer into the
/// caller's contiguous parameter area. The entry hook set
/// `va_overflow_disp` to the first anonymous slot relative to fp.
pub(super) fn ap_width(mir: &Function, ap: Value) -> Width {
    // The old-style va_list is one pointer: 8 bytes on Linux ELFv1,
    // 4 bytes (a `char *`) on PS3's ILP32 model. The MIR operand
    // points at the va_list object, so take the pointee's size.
    let size = match &mir.values[ap].ty {
        Ty::Ptr { pointee, .. } => pointee.size_bytes(),
        ty => ty.size_bytes(),
    };
    if size <= 4 { Width::W32 } else { Width::W64 }
}

pub(super) fn va_start(sel: &mut FuncSel, mir: &Function, ap: Value) {
    let dst = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::Lea),
        Width::W64,
        smallvec::smallvec![
            Operand::Reg(Reg::V(dst)),
            Operand::Mem(crate::machine::MemOperand {
                base: Some(Reg::P(crate::machine::PReg::gpr(regs::R31))),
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
        ap_width(mir, ap),
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(m)],
    ));
}

fn load_cur(sel: &mut FuncSel, mir: &Function, ap: Value) -> crate::machine::VReg {
    let cur = sel.alloc_vreg();
    let m = sel.mem_of(mir, ap);
    sel.emit(MInst::new(
        op_id(Op::Load),
        ap_width(mir, ap),
        smallvec::smallvec![Operand::Reg(Reg::V(cur)), Operand::Mem(m)],
    ));
    cur
}

fn store_cur(sel: &mut FuncSel, mir: &Function, ap: Value, cur: crate::machine::VReg) {
    let m = sel.mem_of(mir, ap);
    sel.emit(MInst::new(
        op_id(Op::Store),
        ap_width(mir, ap),
        smallvec::smallvec![Operand::Reg(Reg::V(cur)), Operand::Mem(m)],
    ));
}

fn add_const(sel: &mut FuncSel, src: crate::machine::VReg, imm: i64) -> crate::machine::VReg {
    let dst = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::AddI),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src)), Operand::Imm(imm)],
    ));
    dst
}

pub(super) fn va_arg(sel: &mut FuncSel, mir: &Function, inst: Inst) -> bool {
    let InstKind::VaArg { ap } = mir.insts[inst].kind else { unreachable!() };
    let res = mir.insts[inst].result.expect("va_arg has a result");
    let ty = mir.values[res].ty.clone();
    check_no_quad(&ty);
    if matches!(ty, Ty::WideInt { .. }) {
        panic!("glcc native backend: va_arg of {ty:?} is not yet supported");
    }
    let cur = load_cur(sel, mir, ap);

    if ty.is_aggregate() || super::vmx::is_vector(&ty) {
        let align = glcc_mir::ty::ty_align(&ty).max(1);
        let mut ptr = cur;
        if align > 8 {
            // Round up to the aggregate's alignment (a power of two).
            let plus = add_const(sel, ptr, align as i64 - 1);
            let mask = sel.alloc_vreg();
            let m = -(align as i64); // ty_align is a power of two
            sel.emit(MInst::new(
                sel.isa.const_move_op(m),
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(mask)), Operand::Imm(m)],
            ));
            let rounded = sel.alloc_vreg();
            sel.emit(MInst::new(
                op_id(Op::AndRR),
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(rounded)), Operand::Reg(Reg::V(plus)), Operand::Reg(Reg::V(mask))],
            ));
            ptr = rounded;
        }
        let slot = sel.slot(ty.size_bytes().max(1) as u32, align.max(8) as u32);
        if !super::vmx::is_vector(&ty) {
            sel.set_slot(res, slot);
        }
        let dst = crate::machine::MemOperand {
            base: Some(Reg::FI(slot)),
            index: None,
            scale: 0,
            disp: 0,
            sym: None,
        };
        // A ≤8-byte aggregate sits right-justified in its slot, the
        // mirror of the register placement.
        let within = if ty.size_bytes() <= 8 { (8 - ty.size_bytes()) as i64 } else { 0 };
        let src = crate::machine::MemOperand {
            base: Some(Reg::V(ptr)),
            index: None,
            scale: 0,
            disp: within,
            sym: None,
        };
        copy_bytes(sel, &dst, &src, ty.size_bytes(), align.min(8));
        if super::vmx::is_vector(&ty) {
            // Vector results live in VMX registers, not slots (the
            // slot is only the copy staging area).
            let vdst = result_vreg(sel, mir, inst);
            sel.emit(MInst::new(
                op_id(Op::VLoad),
                Width::W128,
                smallvec::smallvec![Operand::Reg(Reg::V(vdst)), Operand::Mem(dst)],
            ));
        }
        let next = add_const(sel, ptr, ty.size_bytes().next_multiple_of(8) as i64);
        store_cur(sel, mir, ap, next);
        return true;
    }

    let dst = result_vreg(sel, mir, inst);
    let within = (8 - ty.size_bytes().min(8)) as i64;
    if matches!(ty, Ty::Float(_)) {
        let width = float_width(mir, res);
        sel.emit(MInst::new(
            op_id(Op::FLoad),
            width,
            smallvec::smallvec![
                Operand::Reg(Reg::V(dst)),
                Operand::Mem(crate::machine::MemOperand {
                    base: Some(Reg::V(cur)),
                    index: None,
                    scale: 0,
                    disp: within,
                    sym: None
                })
            ],
        ));
    } else {
        sel.emit(MInst::new(
            op_id(Op::Load),
            value_width(&ty),
            smallvec::smallvec![
                Operand::Reg(Reg::V(dst)),
                Operand::Mem(crate::machine::MemOperand {
                    base: Some(Reg::V(cur)),
                    index: None,
                    scale: 0,
                    disp: within,
                    sym: None
                })
            ],
        ));
    }
    let next = add_const(sel, cur, 8);
    store_cur(sel, mir, ap, next);
    true
}
