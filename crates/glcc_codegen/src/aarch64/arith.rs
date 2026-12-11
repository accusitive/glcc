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
            if rhs_const.is_some_and(|c| imm_add_seq(sel, mir, width, dst, a, c)) {
                return;
            }
            rr(sel, mir, op_id(Op::AddRR), width, dst, a, b)
        }
        InstKind::Sub(..) => {
            if rhs_const.is_some_and(|c| c.checked_neg().is_some_and(|neg| imm_add_seq(sel, mir, width, dst, a, neg))) {
                return;
            }
            rr(sel, mir, op_id(Op::SubRR), width, dst, a, b)
        }
        InstKind::Mul(..) => {
            if let Some(c) = rhs_const.filter(|c| matches!(c.unsigned_abs(), 3 | 5 | 6 | 7 | 9 | 10)) {
                let av = sel.value_vreg(mir, a);
                mul_small_const(sel, width, dst, av, c);
                return;
            }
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
        // Logic immediates when the constant is a bitmask immediate.
        InstKind::And(..) => {
            if let Some(c) = rhs_const.filter(|&c| super::enc::logical_imm(c as u64, width).is_some()) {
                let av = sel.value_vreg(mir, a);
                sel.emit(MInst::new(op_id(Op::AndI), width, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(av)), Operand::Imm(c)]));
                return;
            }
            rr(sel, mir, op_id(Op::AndRR), width, dst, a, b)
        }
        InstKind::Or(..) => {
            if let Some(c) = rhs_const.filter(|&c| super::enc::logical_imm(c as u64, width).is_some()) {
                let av = sel.value_vreg(mir, a);
                sel.emit(MInst::new(op_id(Op::OrI), width, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(av)), Operand::Imm(c)]));
                return;
            }
            rr(sel, mir, op_id(Op::OrRR), width, dst, a, b)
        }
        InstKind::Xor(..) => {
            if let Some(c) = rhs_const.filter(|&c| super::enc::logical_imm(c as u64, width).is_some()) {
                let av = sel.value_vreg(mir, a);
                sel.emit(MInst::new(op_id(Op::EorI), width, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(av)), Operand::Imm(c)]));
                return;
            }
            rr(sel, mir, op_id(Op::EorRR), width, dst, a, b)
        }
        _ => unreachable!(),
    }
}

/// `av * c` for the small constants a shifted-register add reaches
/// in one or two instructions, negated forms via a final `neg`.
fn mul_small_const(sel: &mut FuncSel, width: Width, dst: crate::machine::VReg, av: crate::machine::VReg, c: i64) {
    fn emit(sel: &mut FuncSel, op: Op, width: Width, _dst: crate::machine::VReg, ops: smallvec::SmallVec<[Operand; 4]>) {
        sel.emit(MInst::new(op_id(op), width, ops));
    }
    fn mag_into(sel: &mut FuncSel, width: Width, dst: crate::machine::VReg, av: crate::machine::VReg, mag: u64) {
        match mag {
            3 => emit(sel, Op::AddLsl, width, dst, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(av)), Operand::Reg(Reg::V(av)), Operand::Imm(1)]),
            5 => emit(sel, Op::AddLsl, width, dst, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(av)), Operand::Reg(Reg::V(av)), Operand::Imm(2)]),
            9 => emit(sel, Op::AddLsl, width, dst, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(av)), Operand::Reg(Reg::V(av)), Operand::Imm(3)]),
            6 => {
                let t = sel.alloc_vreg();
                emit(sel, Op::AddLsl, width, t, smallvec::smallvec![Operand::Reg(Reg::V(t)), Operand::Reg(Reg::V(av)), Operand::Reg(Reg::V(av)), Operand::Imm(1)]);
                emit(sel, Op::AddRR, width, dst, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(t)), Operand::Reg(Reg::V(t))]);
            }
            10 => {
                let t = sel.alloc_vreg();
                emit(sel, Op::AddLsl, width, t, smallvec::smallvec![Operand::Reg(Reg::V(t)), Operand::Reg(Reg::V(av)), Operand::Reg(Reg::V(av)), Operand::Imm(2)]);
                emit(sel, Op::AddRR, width, dst, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(t)), Operand::Reg(Reg::V(t))]);
            }
            _ => {
                debug_assert_eq!(mag, 7);
                let t = sel.alloc_vreg();
                emit(sel, Op::AddLsl, width, t, smallvec::smallvec![Operand::Reg(Reg::V(t)), Operand::Reg(Reg::V(av)), Operand::Reg(Reg::V(av)), Operand::Imm(3)]);
                emit(sel, Op::SubRR, width, dst, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(t)), Operand::Reg(Reg::V(av))]);
            }
        }
    }
    if c < 0 {
        let t = sel.alloc_vreg();
        mag_into(sel, width, t, av, c.unsigned_abs());
        emit(sel, Op::Neg, width, dst, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(t))]);
    } else {
        mag_into(sel, width, dst, av, c.unsigned_abs());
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

/// `a + delta` through add/sub-immediate forms: one instruction for
/// imm12 and shifted-imm12 (`#1, lsl #12`) magnitudes, two for
/// anything below 2^24 (low imm12 plus the shifted high part).
/// Wider constants fall back to the register form.
fn imm_add_seq(sel: &mut FuncSel, mir: &Function, width: Width, dst: crate::machine::VReg, a: Value, delta: i64) -> bool {
    let op = op_id(if delta < 0 { Op::SubI } else { Op::AddI });
    let mag = delta.unsigned_abs();
    if mag <= 4095 {
        imm_op(sel, mir, op, width, dst, a, mag as i64);
        return true;
    }
    if mag % 4096 == 0 && mag / 4096 <= 4095 {
        imm_op(sel, mir, op, width, dst, a, mag as i64);
        return true;
    }
    if mag < (1 << 24) {
        let (lo, hi) = ((mag & 4095) as i64, (mag >> 12) as i64);
        if lo == 0 {
            imm_op(sel, mir, op, width, dst, a, (hi << 12) as i64);
            return true;
        }
        let tmp = sel.alloc_vreg();
        imm_op(sel, mir, op, width, tmp, a, lo);
        let tv = tmp;
        sel.emit(MInst::new(op, width, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(tv)), Operand::Imm(hi << 12)]));
        return true;
    }
    false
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
    // Right shifts interpret the whole value register, so narrow
    // values canonicalize first (asr sign-extends); left shifts
    // only read the low bits. A constant count is checked before
    // anything is materialized for it.
    let signed = matches!(&kind, InstKind::AShr(..));
    let a2 = if matches!(&kind, InstKind::Shl(..)) {
        sel.value_vreg(mir, a)
    } else {
        canonicalize(sel, mir, a, signed)
    };
    if let Some(c) = const_of(mir, b).filter(|c| (0..=63).contains(c)) {
        sel.emit(MInst::new(
            op_id(i_op),
            width,
            smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(a2)), Operand::Imm(c)],
        ));
        return;
    }
    let b2 = canonicalize(sel, mir, b, false);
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

/// Population count by SWAR parallel-bit summation (the NEON
/// `cnt`/`uaddlv` pair is not encodable through this backend's
/// tables yet): pairwise sums collapse each field to a byte count,
/// one multiply gathers the bytes, and the top byte is shifted down.
pub(super) fn popcount(sel: &mut FuncSel, mir: &Function, inst: Inst) {
    let src = single_value(mir, inst);
    let dst = result_vreg(sel, mir, inst);
    let bits = scalar_bits_of(mir, src);
    let (width, reg_bits, x) = if bits <= 32 {
        (Width::W32, 32, canonicalize(sel, mir, src, false))
    } else {
        (Width::W64, 64, sel.value_vreg(mir, src))
    };
    let const_reg = |sel: &mut FuncSel, value: i64| {
        let r = sel.alloc_vreg();
        sel.emit(MInst::new(op_id(Op::Const64), width, smallvec::smallvec![Operand::Reg(Reg::V(r)), Operand::Imm(value)]));
        r
    };
    let rr = |sel: &mut FuncSel, op: Op, a: crate::machine::VReg, b: crate::machine::VReg| {
        let r = sel.alloc_vreg();
        sel.emit(MInst::new(op_id(op), width, smallvec::smallvec![Operand::Reg(Reg::V(r)), Operand::Reg(Reg::V(a)), Operand::Reg(Reg::V(b))]));
        r
    };
    let shr = |sel: &mut FuncSel, a: crate::machine::VReg, n: i64| {
        let r = sel.alloc_vreg();
        sel.emit(MInst::new(op_id(Op::LshrI), width, smallvec::smallvec![Operand::Reg(Reg::V(r)), Operand::Reg(Reg::V(a)), Operand::Imm(n)]));
        r
    };
    let rep = |byte: u64, reg_bits: u32| -> i64 {
        let mut m: u64 = 0;
        let mut i = 0;
        while i < reg_bits / 8 {
            m |= byte << (8 * i);
            i += 1;
        }
        m as i64
    };
    // x -= (x >> 1) & 0101...
    let t = shr(sel, x, 1);
    let m = const_reg(sel, rep(0x55, reg_bits));
    let a = rr(sel, Op::AndRR, t, m);
    let x = rr(sel, Op::SubRR, x, a);
    // x = (x & 0011...) + ((x >> 2) & 0011...)
    let t = shr(sel, x, 2);
    let m = const_reg(sel, rep(0x33, reg_bits));
    let a = rr(sel, Op::AndRR, t, m);
    let b = rr(sel, Op::AndRR, x, m);
    let x = rr(sel, Op::AddRR, b, a);
    // x = (x + (x >> 4)) & 00001111...
    let t = shr(sel, x, 4);
    let a = rr(sel, Op::AddRR, x, t);
    let m = const_reg(sel, rep(0x0F, reg_bits));
    let x = rr(sel, Op::AndRR, a, m);
    // Gather the byte counts to the top and shift them down.
    let m = const_reg(sel, rep(0x01, reg_bits));
    let x = rr(sel, Op::MulRR, x, m);
    let counted = shr(sel, x, i64::from(reg_bits - 8));
    sel.emit(MInst::new(op_id(Op::MovRR), result_width(mir, inst), smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(counted))]));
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
