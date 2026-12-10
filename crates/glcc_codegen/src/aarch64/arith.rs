use glcc_mir::{Const, Def, Function, Inst, InstKind, Value};

use crate::machine::{MInst, OpId, Operand, Reg, Width};
use crate::sel::{FuncSel, result_vreg, result_width, scalar_bits_of, single_value};

use super::helpers::canonicalize;
use super::tables::{Op, op_id};

/// Integer ALU with immediate folding. No canonicalization: add/sub/
/// mul/logic are correct in the low bits, and narrow consumers
/// canonicalize on their own.
pub(super) fn alu(sel: &mut FuncSel, mir: &Function, inst: Inst) {
    let kind = mir.insts[inst].kind.clone();
    let dst = result_vreg(sel, mir, inst);
    let width = result_width(mir, inst);
    let mut ops: Vec<Value> = Vec::new();
    kind.for_each_operand(&mut |v| ops.push(v));
    let (a, b) = (ops[0], ops[1]);
    let rhs_const = const_of(mir, b);
    match &kind {
        InstKind::Add(..) => {
            if let Some(c) = rhs_const.filter(|c| (0..=4095).contains(c)) {
                return imm_op(sel, mir, op_id(Op::AddI), width, dst, a, c);
            }
            if let Some(c) = rhs_const.filter(|c| (-4095..=-1).contains(c)) {
                return imm_op(sel, mir, op_id(Op::SubI), width, dst, a, -c);
            }
            rr(sel, mir, op_id(Op::AddRR), width, dst, a, b)
        }
        InstKind::Sub(..) => {
            if let Some(c) = rhs_const.filter(|c| (0..=4095).contains(c)) {
                return imm_op(sel, mir, op_id(Op::SubI), width, dst, a, c);
            }
            rr(sel, mir, op_id(Op::SubRR), width, dst, a, b)
        }
        InstKind::Mul(..) => {
            if let Some(c) = rhs_const.filter(|c| (0..=4095).contains(c)) {
                let av = sel.value_vreg(mir, a);
                sel.emit(MInst::new(
                    op_id(Op::MulI),
                    width,
                    smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(av)), Operand::Imm(c)],
                ));
                return;
            }
            rr(sel, mir, op_id(Op::MulRR), width, dst, a, b)
        }
        // Logic ops have no cheap immediate encoding (bitmask
        // immediates need a mask search): constants materialize into
        // registers.
        InstKind::And(..) => rr(sel, mir, op_id(Op::AndRR), width, dst, a, b),
        InstKind::Or(..) => rr(sel, mir, op_id(Op::OrRR), width, dst, a, b),
        InstKind::Xor(..) => rr(sel, mir, op_id(Op::EorRR), width, dst, a, b),
        _ => unreachable!(),
    }
}

fn imm_op(sel: &mut FuncSel, mir: &Function, op: OpId, width: Width, dst: crate::machine::VReg, a: Value, c: i64) {
    let av = sel.value_vreg(mir, a);
    sel.emit(MInst::new(
        op,
        width,
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(av)), Operand::Imm(c)],
    ));
}

pub(super) fn rr(sel: &mut FuncSel, mir: &Function, op: OpId, width: Width, dst: crate::machine::VReg, a: Value, b: Value) {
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
    let kind = mir.insts[inst].kind.clone();
    let dst = result_vreg(sel, mir, inst);
    let width = result_width(mir, inst);
    let mut ops: Vec<Value> = Vec::new();
    kind.for_each_operand(&mut |v| ops.push(v));
    let (a, b) = (ops[0], ops[1]);
    let (rr_op, i_op) = match &kind {
        InstKind::Shl(..) => (Op::ShlRR, Op::ShlI),
        InstKind::LShr(..) => (Op::LshrRR, Op::LshrI),
        InstKind::AShr(..) => (Op::AsrRR, Op::AsrI),
        _ => unreachable!(),
    };
    // Right shifts interpret the value: narrow widths canonicalize
    // first (asr sign-extends; lsl's count may also be narrow but the
    // shifted value is what canonicalization protects).
    let signed = matches!(&kind, InstKind::AShr(..));
    let a2 = canonicalize(sel, mir, a, signed);
    let b2 = canonicalize(sel, mir, b, false);
    if let Some(c) = const_of(mir, b).filter(|c| (0..=63).contains(c)) {
        sel.emit(MInst::new(
            op_id(i_op),
            width,
            smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(a2)), Operand::Imm(c)],
        ));
        return;
    }
    sel.emit(MInst::new(
        op_id(rr_op),
        width,
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(a2)), Operand::Reg(Reg::V(b2))],
    ));
}

/// Integer divide/remainder: sdiv, then msub for the remainder. Narrow
/// operands canonicalize first (the register forms read whole W/X
/// registers).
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
    let result = sel.value_vreg(mir, mir.insts[inst].result.expect("div has a result"));
    let width = result_width(mir, inst);
    let a_vr = canonicalize(sel, mir, a, signed);
    let b_vr = canonicalize(sel, mir, b, signed);
    if !want_rem {
        let op = if signed { Op::SdivRR } else { Op::UdivRR };
        sel.emit(MInst::new(
            op_id(op),
            width,
            smallvec::smallvec![Operand::Reg(Reg::V(result)), Operand::Reg(Reg::V(a_vr)), Operand::Reg(Reg::V(b_vr))],
        ));
        return;
    }
    let op = if signed { Op::Srem } else { Op::Urem };
    sel.emit(MInst::new(
        op_id(op),
        width,
        smallvec::smallvec![Operand::Reg(Reg::V(result)), Operand::Reg(Reg::V(a_vr)), Operand::Reg(Reg::V(b_vr))],
    ));
}

/// Count leading/trailing zeros at the operand width (a zero operand
/// counts `bits`, matching Cranelift's `clz`/`ctz`). `clz`/`rbit` only
/// have W/X forms and read the whole register, so a narrow operand
/// zero-extends first and the count is corrected back to the source
/// width.
///
/// * `clz`: a zero-extended narrow value over-counts by `reg_bits - bits`,
///   so subtract that.
/// * `ctz x` is `rbit x; clz x`. `rbit` fans the cleared high bits into
///   the low bits, so a non-zero value's trailing count already carries
///   the source width; a zero value would still read the full register
///   width, so a sentinel bit just above the value is set first — `rbit`
///   moves it to the leading position, making the zero count `bits`.
pub(super) fn count_zeros(sel: &mut FuncSel, mir: &Function, inst: Inst, leading: bool) {
    let src = single_value(mir, inst);
    let dst = result_vreg(sel, mir, inst);
    let bits = scalar_bits_of(mir, src);
    let (op_width, reg_bits) = if bits <= 32 { (Width::W32, 32) } else { (Width::W64, 64) };
    let narrow = bits < reg_bits;
    let src_vr = if bits <= 32 { canonicalize(sel, mir, src, false) } else { sel.value_vreg(mir, src) };
    let reversed = if leading {
        src_vr
    } else {
        // ctz: set a sentinel just above the value so a zero operand's
        // count lands at the operand width (rbit moves the sentinel to
        // the leading position) rather than the full register width.
        let scanned = if narrow {
            let sentinel = sel.alloc_vreg();
            sel.emit(MInst::new(
                op_id(Op::Const64),
                op_width,
                smallvec::smallvec![Operand::Reg(Reg::V(sentinel)), Operand::Imm((1i64) << bits)],
            ));
            let marked = sel.alloc_vreg();
            sel.emit(MInst::new(
                op_id(Op::OrRR),
                op_width,
                smallvec::smallvec![Operand::Reg(Reg::V(marked)), Operand::Reg(Reg::V(src_vr)), Operand::Reg(Reg::V(sentinel))],
            ));
            marked
        } else {
            src_vr
        };
        let t = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::Rbit),
            op_width,
            smallvec::smallvec![Operand::Reg(Reg::V(t)), Operand::Reg(Reg::V(scanned))],
        ));
        t
    };
    let leading_zeros = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::Clz),
        op_width,
        smallvec::smallvec![Operand::Reg(Reg::V(leading_zeros)), Operand::Reg(Reg::V(reversed))],
    ));
    // clz over-counts a zero-extended narrow value by `reg_bits - bits`.
    let counted = if leading && narrow {
        let adjusted = sel.alloc_vreg();
        let excess = i64::from(reg_bits - bits);
        sel.emit(MInst::new(
            op_id(Op::SubI),
            op_width,
            smallvec::smallvec![Operand::Reg(Reg::V(adjusted)), Operand::Reg(Reg::V(leading_zeros)), Operand::Imm(excess)],
        ));
        adjusted
    } else {
        leading_zeros
    };
    sel.emit(MInst::new(
        op_id(Op::MovRR),
        result_width(mir, inst),
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(counted))],
    ));
}

/// Widening multiply high half: `smulh`/`umulh` write the high 64 bits
/// of the 128-bit product.
pub(super) fn mulh(sel: &mut FuncSel, mir: &Function, inst: Inst) {
    let dst = result_vreg(sel, mir, inst);
    let (a, b) = {
        let mut ops: Vec<Value> = Vec::new();
        mir.insts[inst].kind.for_each_operand(&mut |v| ops.push(v));
        (ops[0], ops[1])
    };
    let op = if matches!(mir.insts[inst].kind, InstKind::Umulh(..)) {
        Op::UmulhRR
    } else {
        Op::SmulhRR
    };
    rr(sel, mir, op_id(op), Width::W64, dst, a, b);
}
