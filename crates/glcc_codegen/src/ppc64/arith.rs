use glcc_mir::{Const, Def, Function, Inst, InstKind, Value};

use crate::machine::{MInst, Operand, PReg, Reg, SymOperand, SymTarget, Width};
use crate::sel::{FuncSel, result_vreg, result_width};

use super::helpers::{adjust_sp, canonicalize};
use super::tables::{Op, op_id};

pub(super) fn alu(sel: &mut FuncSel, mir: &Function, inst: Inst) {
    if super::vmx::is_vector(&mir.values[mir.insts[inst].result.expect("alu result")].ty) {
        super::vmx::int_binop(sel, mir, inst);
        return;
    }
    let kind = mir.insts[inst].kind.clone();
    let dst = result_vreg(sel, mir, inst);
    let width = result_width(mir, inst);
    let mut ops: Vec<Value> = Vec::new();
    kind.for_each_operand(&mut |v| ops.push(v));
    let (a, b) = (ops[0], ops[1]);
    let rhs_const = const_of(mir, b);
    match &kind {
        InstKind::Add(..) => {
            if let Some(c) = rhs_const.filter(|c| (-32768..=32767).contains(c)) {
                return imm(sel, mir, Op::AddI, dst, a, c);
            }
            rr(sel, mir, op_id(Op::AddRR), width, dst, a, b)
        }
        InstKind::Sub(..) => {
            if let Some(c) = rhs_const.filter(|c| (-32767..=32768).contains(c)) {
                return imm(sel, mir, Op::SubI, dst, a, c);
            }
            rr(sel, mir, op_id(Op::SubRR), width, dst, a, b)
        }
        InstKind::Mul(..) => {
            if let Some(c) = rhs_const {
                return imm(sel, mir, Op::MulI, dst, a, c);
            }
            rr(sel, mir, op_id(Op::MulRR), width, dst, a, b)
        }
        InstKind::And(..) => rr(sel, mir, op_id(Op::AndRR), width, dst, a, b),
        InstKind::Or(..) => rr(sel, mir, op_id(Op::OrRR), width, dst, a, b),
        InstKind::Xor(..) => rr(sel, mir, op_id(Op::EorRR), width, dst, a, b),
        _ => unreachable!(),
    }
}

fn imm(sel: &mut FuncSel, mir: &Function, op: Op, dst: crate::machine::VReg, a: Value, c: i64) {
    let av = sel.value_vreg(mir, a);
    sel.emit(MInst::new(
        op_id(op),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(av)), Operand::Imm(c)],
    ));
}

pub(super) fn rr(sel: &mut FuncSel, mir: &Function, op: crate::machine::OpId, width: Width, dst: crate::machine::VReg, a: Value, b: Value) {
    let av = sel.value_vreg(mir, a);
    let bv = sel.value_vreg(mir, b);
    sel.emit(MInst::new(
        op,
        width,
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(av)), Operand::Reg(Reg::V(bv))],
    ));
}

fn const_of(mir: &Function, v: Value) -> Option<i64> {
    match &mir.values[v].def {
        Def::Const(Const::Int { value, .. }) => i64::try_from(*value).ok(),
        Def::Const(Const::Null) => Some(0),
        _ => None,
    }
}

pub(super) fn shift(sel: &mut FuncSel, mir: &Function, inst: Inst) {
    if super::vmx::is_vector(&mir.values[mir.insts[inst].result.expect("shift result")].ty) {
        super::vmx::shift_op(sel, mir, inst);
        return;
    }
    let kind = mir.insts[inst].kind.clone();
    let dst = result_vreg(sel, mir, inst);
    let width = result_width(mir, inst);
    let mut ops: Vec<Value> = Vec::new();
    kind.for_each_operand(&mut |v| ops.push(v));
    let (a, b) = (ops[0], ops[1]);
    let (rr_op, i_op) = match &kind {
        InstKind::Shl(..) => (Op::ShlRR, Op::ShlI),
        InstKind::LShr(..) => (Op::LshrRR, Op::LshrI),
        InstKind::AShr(..) => (Op::AshrRR, Op::AsrI),
        _ => unreachable!(),
    };
    // Right shifts interpret the whole register; canonicalize first.
    // Left shifts only care about the low bits.
    let a2 = match &kind {
        InstKind::LShr(..) => canonicalize(sel, mir, a, false),
        InstKind::AShr(..) => canonicalize(sel, mir, a, true),
        _ => sel.value_vreg(mir, a),
    };
    if let Some(c) = const_of(mir, b).filter(|c| (0..=63).contains(c)) {
        sel.emit(MInst::new(
            op_id(i_op),
            width,
            smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(a2)), Operand::Imm(c)],
        ));
        return;
    }
    let bv = sel.value_vreg(mir, b);
    sel.emit(MInst::new(
        op_id(rr_op),
        width,
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(a2)), Operand::Reg(Reg::V(bv))],
    ));
}

/// Integer divide/remainder through libgcc's 64-bit helpers, matching
/// what GCC emits on PowerPC 2.02 (the ISA has no integer divide).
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
    let dst = result_vreg(sel, mir, inst);
    let a_vr = canonicalize(sel, mir, a, signed);
    let b_vr = canonicalize(sel, mir, b, signed);
    let name = match (signed, want_rem) {
        (false, false) => "__udivdi3",
        (true, false) => "__divdi3",
        (false, true) => "__umoddi3",
        (true, true) => "__moddi3",
    };
    let mut call_ops: smallvec::SmallVec<[Operand; 4]> = smallvec::SmallVec::new();
    call_ops.push(Operand::FixedReg(Reg::V(dst), PReg::gpr(3)));
    call_ops.push(Operand::Sym(SymOperand {
        target: SymTarget::Named(name),
        reloc: crate::machine::RelocKind::Plt32,
        addend: 0,
    }));
    call_ops.push(Operand::Reg(Reg::V(a_vr)));
    call_ops.push(Operand::Reg(Reg::V(b_vr)));
    let mut call = MInst::new(op_id(Op::Bl), Width::W64, call_ops);
    call.call_args = Some(smallvec::smallvec![PReg::gpr(3), PReg::gpr(4)]);
    adjust_sp(sel, -112);
    sel.emit(call);
    adjust_sp(sel, 112);
}

pub(super) fn mulh(sel: &mut FuncSel, mir: &Function, inst: Inst) {
    let dst = result_vreg(sel, mir, inst);
    let mut ops: Vec<Value> = Vec::new();
    mir.insts[inst].kind.for_each_operand(&mut |v| ops.push(v));
    let op = if matches!(mir.insts[inst].kind, InstKind::Umulh(..)) { Op::MulhU } else { Op::MulhS };
    rr(sel, mir, op_id(op), Width::W64, dst, ops[0], ops[1]);
}
