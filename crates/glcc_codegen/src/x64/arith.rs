use glcc_mir::{Function, Inst, InstKind, Value};

use crate::machine::{MInst, Operand, Reg, Width};
use crate::sel::{FuncSel, scalar_bits_of};

use super::tables::{Op, op_id};

/// Integer divide/remainder. The setup instruction defines the
/// high-half scratch in RDX (sign-extend or zero) and pins the
/// dividend into RAX; the divide's early fixed uses hold RDX/RAX
/// across it while its late fixed def lands the result.
///
/// Operands at most 32 bits divide at 32 bits (`cdq`/`idiv %e`);
/// wider divides run at 64 bits, so sub-64-bit operands are
/// canonicalized first: register upper halves are undefined for narrow
/// values (32-bit reloads zero-extend, movsx sign-extends), and cqo or
/// the wide divisor would consume that garbage.
pub(super) fn divide(sel: &mut FuncSel, mir: &Function, inst: Inst) {
    let (signed, want_rem) = match mir.insts[inst].kind {
        InstKind::Udiv(..) => (false, false),
        InstKind::Sdiv(..) => (true, false),
        InstKind::Urem(..) => (false, true),
        InstKind::Srem(..) => (true, true),
        _ => unreachable!(),
    };
    let mut ops: Vec<Value> = Vec::new();
    mir.insts[inst].kind.for_each_operand(&mut |v| ops.push(v));
    let (a, b) = (ops[0], ops[1]);
    // Both operands at most 32 bits divide in 32 bits (`cdq`/`idiv`
    // on %e registers): the 64-bit detour through `movslq` pairs and
    // `cqo` buys nothing, and the quotient's low half is the result.
    let narrow = scalar_bits_of(mir, a) <= 32 && scalar_bits_of(mir, b) <= 32;
    let width = if narrow { Width::W32 } else { Width::W64 };
    let a_vr = if narrow { divide_operand32(sel, mir, a, signed) } else { divide_operand(sel, mir, a, signed) };
    let b_vr = if narrow { divide_operand32(sel, mir, b, signed) } else { divide_operand(sel, mir, b, signed) };
    let result = sel.value_vreg(mir, mir.insts[inst].result.expect("div has a result"));
    let scratch = sel.alloc_vreg();

    if signed {
        let setup = if narrow { Op::Cdq } else { Op::Cqo };
        sel.emit(MInst::new(
            op_id(setup),
            width,
            smallvec::smallvec![Operand::Reg(Reg::V(scratch)), Operand::Reg(Reg::V(a_vr))],
        ));
    } else {
        sel.emit(MInst::new(op_id(Op::XorRdx), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(scratch))]));
    }

    let div_op = match (signed, want_rem) {
        (false, false) => Op::DivQU,
        (true, false) => Op::DivQS,
        (false, true) => Op::RemQU,
        (true, true) => Op::RemQS,
    };
    // The divide writes both halves; the trailing slot is a
    // throwaway def of the half this form does not return, so the
    // allocator reloads anything else living there across it.
    let clobber = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(div_op),
        width,
        smallvec::smallvec![
            Operand::Reg(Reg::V(result)),
            Operand::Reg(Reg::V(scratch)),
            Operand::Reg(Reg::V(a_vr)),
            Operand::Reg(Reg::V(b_vr)),
            Operand::Reg(Reg::V(clobber)),
        ],
    ));
}

/// Widening multiply high half. `mul`/`imul` read RAX implicitly and
/// write RDX:RAX; the op's slots pin those so the allocator moves the
/// dividend in and the high half out.
pub(super) fn mulh(sel: &mut FuncSel, mir: &Function, inst: Inst) {
    let signed = matches!(mir.insts[inst].kind, InstKind::Smulh(..));
    let mut ops: Vec<Value> = Vec::new();
    mir.insts[inst].kind.for_each_operand(&mut |v| ops.push(v));
    let a_vr = divide_operand(sel, mir, ops[0], signed);
    let b_vr = divide_operand(sel, mir, ops[1], signed);
    let result = sel.value_vreg(mir, mir.insts[inst].result.expect("mulh has a result"));
    // The mul also writes the low half to RAX. Its slot carries a
    // throwaway vreg so the allocator treats RAX as clobbered.
    let clobber = sel.alloc_vreg();
    let op = if signed { Op::MulQS } else { Op::MulQU };
    sel.emit(MInst::new(
        op_id(op),
        Width::W64,
        smallvec::smallvec![
            Operand::Reg(Reg::V(result)),
            Operand::Reg(Reg::V(a_vr)),
            Operand::Reg(Reg::V(b_vr)),
            Operand::Reg(Reg::V(clobber)),
        ],
    ));
}

/// Canonicalize a divide operand to a clean 32-bit vreg: sub-32-bit
/// values sign/zero-extend at W32 (the 32-bit forms read the whole
/// register), 32-bit values pass through (their upper halves are
/// ignored by every 32-bit form).
fn divide_operand32(sel: &mut FuncSel, mir: &Function, v: Value, signed: bool) -> crate::machine::VReg {
    let bits = scalar_bits_of(mir, v);
    if bits >= 32 {
        return sel.value_vreg(mir, v);
    }
    let dst = sel.alloc_vreg();
    let src = sel.value_vreg(mir, v);
    let op = match (signed, bits) {
        (true, b) if b <= 8 => Op::Movsx8,
        (true, _) => Op::Movsx16,
        (false, b) if b <= 8 => Op::Movzx8,
        _ => Op::Movzx16,
    };
    sel.emit(MInst::new(op_id(op), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src))]));
    dst
}

/// Widen a divide operand to a clean 64-bit vreg. Signed narrows get
/// movsx (movsxd for i32), unsigned narrows a 32-bit register move,
/// which zero-extends into the upper half.
fn divide_operand(sel: &mut FuncSel, mir: &Function, v: Value, signed: bool) -> crate::machine::VReg {
    let bits = scalar_bits_of(mir, v);
    if bits >= 64 {
        return sel.value_vreg(mir, v);
    }
    let dst = sel.alloc_vreg();
    let src = sel.value_vreg(mir, v);
    let (op, width) = match (signed, bits) {
        (true, b) if b <= 8 => (Op::Movsx8, Width::W64),
        (true, b) if b <= 16 => (Op::Movsx16, Width::W64),
        (true, _) => (Op::Movsxd, Width::W64),
        (false, b) if b <= 8 => (Op::Movzx8, Width::W64),
        (false, b) if b <= 16 => (Op::Movzx16, Width::W64),
        (false, _) => (Op::MovRR, Width::W32),
    };
    sel.emit(MInst::new(op_id(op), width, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src))]));
    dst
}
