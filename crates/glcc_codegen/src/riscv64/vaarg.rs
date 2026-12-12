use glcc_mir::{Function, Inst, InstKind, Ty, Value};

use crate::machine::{MInst, Operand, PReg, Reg, Width};
use crate::sel::{FuncSel, result_vreg, value_width};

use super::helpers::{check_no_quad, float_width};
use super::mem::copy_bytes;
use super::regs;
use super::tables::{Op, op_id};

// RISC-V psABI `va_list` is a single pointer (8 bytes) to the next
// variadic argument slot: GP registers spilled at FP+16..FP+80
// followed contiguously by the stack-passed overflow arguments.
// `va_start` seeds the cursor past the named GP arguments; every
// variadic argument (including FP ones, which psABI passes in GP
// registers) occupies 8-byte slots.

pub(super) fn va_start(sel: &mut FuncSel, mir: &Function, ap: Value) {
    let cursor = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::Lea),
        Width::W64,
        smallvec::smallvec![
            Operand::Reg(Reg::V(cursor)),
            Operand::Mem(crate::machine::MemOperand {
                base: Some(Reg::P(PReg::gpr(regs::FP))),
                index: None,
                scale: 0,
                disp: sel.va_gp_off,
                sym: None
            }),
        ],
    ));
    let m = sel.mem_of(mir, ap);
    sel.emit(MInst::new(op_id(Op::Store), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(cursor)), Operand::Mem(m)]));
}

/// Read one 8-byte slot through the cursor and advance it.
fn va_next_slot(sel: &mut FuncSel, mir: &Function, ap: Value, dst: crate::machine::VReg, width: Width, float: bool) {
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
    let op = if float { Op::FLoad } else { Op::Load };
    sel.emit(MInst::new(
        op_id(op),
        width,
        smallvec::smallvec![
            Operand::Reg(Reg::V(dst)),
            Operand::Mem(crate::machine::MemOperand {
                base: Some(Reg::V(cursor)),
                index: None,
                scale: 0,
                disp: 0,
                sym: None
            }),
        ],
    ));
    let next = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::AddI),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(next)), Operand::Reg(Reg::V(cursor)), Operand::Imm(8)],
    ));
    let m = crate::machine::MemOperand {
        base: Some(Reg::V(ap_addr)),
        index: None,
        scale: 0,
        disp: 0,
        sym: None,
    };
    sel.emit(MInst::new(op_id(Op::Store), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(next)), Operand::Mem(m)]));
}

pub(super) fn va_arg(sel: &mut FuncSel, mir: &Function, inst: Inst) {
    let InstKind::VaArg { ap } = mir.insts[inst].kind else { unreachable!() };
    let res = mir.insts[inst].result.expect("va_arg has a result");
    let res_ty = mir.values[res].ty.clone();
    if matches!(res_ty, Ty::WideInt { .. }) {
        panic!("glcc native backend: va_arg of {res_ty:?} is not yet supported on riscv64");
    }
    if res_ty.is_aggregate() {
        va_arg_aggregate(sel, mir, inst, ap, &res_ty);
        return;
    }
    let is_float = matches!(res_ty, Ty::Float(_));
    if is_float {
        check_no_quad(&res_ty);
    }
    let dst = result_vreg(sel, mir, inst);
    let width = if is_float { float_width(mir, res) } else { value_width(&res_ty) };
    va_next_slot(sel, mir, ap, dst, width, is_float);
}

fn va_arg_aggregate(sel: &mut FuncSel, mir: &Function, inst: Inst, ap: Value, ty: &Ty) {
    let res = mir.insts[inst].result.expect("va_arg has a result");
    let size = ty.size_bytes();
    let slot = sel.slot(size.max(1) as u32, glcc_mir::ty::ty_align(ty).max(1).max(8) as u32);
    sel.set_slot(res, slot);
    if size > 16 {
        // By reference: the pointer rides one slot.
        let ptr = sel.alloc_vreg();
        va_next_slot(sel, mir, ap, ptr, Width::W64, false);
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
        copy_bytes(sel, &dst, &src, size, glcc_mir::ty::ty_align(ty).max(1).max(8) as u64);
        return;
    }
    // Small aggregates: 8-byte chunks read sequentially. Float
    // members are last-piece only in our model (GP chunks), so a
    // plain load/store per chunk matches the call hook verbatim.
    let chunks = size.div_ceil(8).max(1);
    // Boundary aggregates are split by the caller (first chunks in
    // GP registers, the rest on the stack), so sequential slot
    // reads through the contiguous save area + stack match.
    for i in 0..chunks {
        let tmp = sel.alloc_vreg();
        va_next_slot(sel, mir, ap, tmp, Width::W64, false);
        let dst = crate::machine::MemOperand {
            base: Some(Reg::FI(slot)),
            index: None,
            scale: 0,
            disp: (i * 8) as i64,
            sym: None,
        };
        sel.emit(MInst::new(op_id(Op::Store), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(tmp)), Operand::Mem(dst)]));
    }
}
