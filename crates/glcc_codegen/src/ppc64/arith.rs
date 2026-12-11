use glcc_mir::{Const, Def, Function, Inst, InstKind, Value};

use crate::machine::{MInst, Operand, PReg, Reg, SymOperand, SymTarget, Width};
use crate::sel::{FuncSel, result_vreg, result_width, scalar_bits_of, single_value};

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
    if sel.isa.xenon() {
        // Xenon has hardware divide; MSVC emits the divide plus a
        // trap on a zero divisor, and for signed division a second
        // trap on the INT_MIN / -1 overflow (its rotl-andc sequence).
        let bits = crate::sel::scalar_bits_of(mir, a);
        let wide = bits > 32;
        let width = if wide { Width::W64 } else { Width::W32 };
        let div_op = match (wide, signed) {
            (false, true) => Op::DivW,
            (false, false) => Op::DivWu,
            (true, true) => Op::DivD,
            (true, false) => Op::DivDu,
        };
        let q = if want_rem { sel.alloc_vreg() } else { dst };
        sel.emit(MInst::new(
            op_id(div_op),
            width,
            vec![Operand::Reg(Reg::V(q)), Operand::Reg(Reg::V(a_vr)), Operand::Reg(Reg::V(b_vr))],
        ));
        sel.emit(MInst::new(op_id(Op::TrapLeZ), width, vec![Operand::Reg(Reg::V(b_vr))]));
        if signed {
            let t1 = sel.alloc_vreg();
            let rot = if wide { Op::RotlI64 } else { Op::RotlI32 };
            sel.emit(MInst::new(
                op_id(rot),
                Width::W64,
                vec![Operand::Reg(Reg::V(t1)), Operand::Reg(Reg::V(a_vr)), Operand::Imm(1)],
            ));
            let t2 = sel.alloc_vreg();
            sel.emit(MInst::new(
                op_id(Op::AddI),
                Width::W64,
                vec![Operand::Reg(Reg::V(t2)), Operand::Reg(Reg::V(t1)), Operand::Imm(-1)],
            ));
            let t3 = sel.alloc_vreg();
            sel.emit(MInst::new(
                op_id(Op::AndcRR),
                Width::W64,
                vec![Operand::Reg(Reg::V(t3)), Operand::Reg(Reg::V(b_vr)), Operand::Reg(Reg::V(t2))],
            ));
            sel.emit(MInst::new(op_id(Op::TrapGeM1), width, vec![Operand::Reg(Reg::V(t3))]));
        }
        if want_rem {
            let t = sel.alloc_vreg();
            sel.emit(MInst::new(
                op_id(Op::MulRR),
                width,
                vec![Operand::Reg(Reg::V(t)), Operand::Reg(Reg::V(q)), Operand::Reg(Reg::V(b_vr))],
            ));
            let rem = sel.alloc_vreg();
            sel.emit(MInst::new(
                op_id(Op::SubRR),
                width,
                vec![Operand::Reg(Reg::V(rem)), Operand::Reg(Reg::V(a_vr)), Operand::Reg(Reg::V(t))],
            ));
            sel.emit(MInst::new(
                crate::machine::OpId::MOVE,
                Width::W64,
                vec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(rem))],
            ));
        }
        return;
    }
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

fn const_reg(sel: &mut FuncSel, value: i64) -> crate::machine::VReg {
    let dst = sel.alloc_vreg();
    sel.emit(MInst::new(op_id(Op::Const64), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Imm(value)]));
    dst
}

fn rr_vr(sel: &mut FuncSel, op: Op, dst: crate::machine::VReg, a: crate::machine::VReg, b: crate::machine::VReg) {
    sel.emit(MInst::new(op_id(op), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(a)), Operand::Reg(Reg::V(b))]));
}

/// Leading/trailing zero counts on the canonical 64-bit value.
/// `clz` over-counts a zero-extended narrow value by `64 - bits`.
/// `ctz` counts the low bit via `x & -x`: `63 - cntlzd(lowbit)`,
/// with a sentinel bit above narrow values so zero counts `bits`;
/// at 64 bits zero gives `63 - 64 = -1`, and `(p >>a 63) & 65`
/// adds the missing 65 (wrapping to 64) exactly then.
pub(super) fn count_zeros(sel: &mut FuncSel, mir: &Function, inst: Inst, leading: bool) {
    let src = single_value(mir, inst);
    let dst = result_vreg(sel, mir, inst);
    let bits = scalar_bits_of(mir, src);
    let src64 = canonicalize(sel, mir, src, false);
    let counted = if leading {
        let c = sel.alloc_vreg();
        sel.emit(MInst::new(op_id(Op::Cntlzd), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(c)), Operand::Reg(Reg::V(src64))]));
        if bits < 64 {
            let adjusted = sel.alloc_vreg();
            sel.emit(MInst::new(op_id(Op::SubI), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(adjusted)), Operand::Reg(Reg::V(c)), Operand::Imm(i64::from(64 - bits))]));
            adjusted
        } else {
            c
        }
    } else {
        let marked = if bits < 64 {
            let sentinel = const_reg(sel, 1i64 << bits);
            let m = sel.alloc_vreg();
            rr_vr(sel, Op::OrRR, m, src64, sentinel);
            m
        } else {
            src64
        };
        let negated = sel.alloc_vreg();
        sel.emit(MInst::new(op_id(Op::Neg), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(negated)), Operand::Reg(Reg::V(marked))]));
        let lowbit = sel.alloc_vreg();
        rr_vr(sel, Op::AndRR, lowbit, marked, negated);
        let c = sel.alloc_vreg();
        sel.emit(MInst::new(op_id(Op::Cntlzd), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(c)), Operand::Reg(Reg::V(lowbit))]));
        let sixty_three = const_reg(sel, 63);
        let p = sel.alloc_vreg();
        rr_vr(sel, Op::SubRR, p, sixty_three, c);
        let sign = sel.alloc_vreg();
        sel.emit(MInst::new(op_id(Op::AsrI), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(sign)), Operand::Reg(Reg::V(p)), Operand::Imm(63)]));
        let sixty_five = const_reg(sel, 65);
        let fix = sel.alloc_vreg();
        rr_vr(sel, Op::AndRR, fix, sign, sixty_five);
        let total = sel.alloc_vreg();
        rr_vr(sel, Op::AddRR, total, p, fix);
        total
    };
    sel.emit(MInst::new(op_id(Op::MovRR), result_width(mir, inst), smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(counted))]));
}

pub(super) fn popcount(sel: &mut FuncSel, mir: &Function, inst: Inst) {
    let src = single_value(mir, inst);
    let dst = result_vreg(sel, mir, inst);
    let bits = scalar_bits_of(mir, src);
    let src64 = if bits < 64 { canonicalize(sel, mir, src, false) } else { sel.value_vreg(mir, src) };
    let counted = sel.alloc_vreg();
    sel.emit(MInst::new(op_id(Op::Popcntb), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(counted)), Operand::Reg(Reg::V(src64))]));
    sel.emit(MInst::new(op_id(Op::MovRR), result_width(mir, inst), smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(counted))]));
}

pub(super) fn mulh(sel: &mut FuncSel, mir: &Function, inst: Inst) {
    let dst = result_vreg(sel, mir, inst);
    let mut ops: Vec<Value> = Vec::new();
    mir.insts[inst].kind.for_each_operand(&mut |v| ops.push(v));
    let op = if matches!(mir.insts[inst].kind, InstKind::Umulh(..)) { Op::MulhU } else { Op::MulhS };
    rr(sel, mir, op_id(op), Width::W64, dst, ops[0], ops[1]);
}
