use glcc_mir::{Const, Def, Function, Inst, InstKind, Value};

use crate::machine::{MInst, OpId, Operand, Reg, Width};
use crate::sel::{FuncSel, result_vreg, result_width, scalar_bits_of, single_value};

use super::helpers::canonicalize;
use super::tables::{Op, op_id};

fn const_of(mir: &Function, v: Value) -> Option<i64> {
    match &mir.values[v].def {
        Def::Const(Const::Int { value, .. }) => i64::try_from(*value).ok(),
        Def::Const(Const::Null) => Some(0),
        _ => None,
    }
}

fn rr(sel: &mut FuncSel, mir: &Function, op: OpId, width: Width, dst: crate::machine::VReg, a: Value, b: Value) {
    use crate::machine::OpId;
    let av = sel.value_vreg(mir, a);
    let bv = sel.value_vreg(mir, b);
    sel.emit(MInst::new(op, width, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(av)), Operand::Reg(Reg::V(bv))]));
}

pub(super) fn alu(sel: &mut FuncSel, mir: &Function, inst: Inst) {
    let kind = mir.insts[inst].kind.clone();
    let dst = result_vreg(sel, mir, inst);
    let width = result_width(mir, inst);
    let mut ops: Vec<Value> = Vec::new();
    kind.for_each_operand(&mut |v| ops.push(v));
    let (a, b) = (ops[0], ops[1]);
    let rhs_const = const_of(mir, b);
    // The W instruction forms at W32 read only the low 32 bits, so
    // narrow (8/16-bit) results are correct in their low bits and
    // narrow consumers canonicalize on their own.
    let w32 = matches!(width, Width::W8 | Width::W16 | Width::W32);
    let eff = if w32 { Width::W32 } else { Width::W64 };
    match &kind {
        InstKind::Add(..) => {
            if let Some(c) = rhs_const.filter(|c| (-2048..=2047).contains(c)) {
                let av = sel.value_vreg(mir, a);
                sel.emit(MInst::new(
                    op_id(Op::AddI),
                    eff,
                    smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(av)), Operand::Imm(c)],
                ));
                return;
            }
            rr(sel, mir, op_id(Op::AddRR), eff, dst, a, b)
        }
        InstKind::Sub(..) => {
            if let Some(c) = rhs_const.filter(|c| (-2048..=2047).contains(c)) {
                if let Some(neg) = c.checked_neg().filter(|n| (-2048..=2047).contains(n)) {
                    let av = sel.value_vreg(mir, a);
                    sel.emit(MInst::new(
                        op_id(Op::AddI),
                        eff,
                        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(av)), Operand::Imm(neg)],
                    ));
                    return;
                }
            }
            rr(sel, mir, op_id(Op::SubRR), eff, dst, a, b)
        }
        InstKind::Mul(..) => {
            if let Some(c) = rhs_const {
                let av = sel.value_vreg(mir, a);
                sel.emit(MInst::new(
                    op_id(Op::MulI),
                    eff,
                    smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(av)), Operand::Imm(c)],
                ));
                return;
            }
            rr(sel, mir, op_id(Op::MulRR), eff, dst, a, b)
        }
        InstKind::And(..) => {
            if let Some(c) = rhs_const.filter(|c| (-2048..=2047).contains(c)) {
                let av = sel.value_vreg(mir, a);
                sel.emit(MInst::new(
                    op_id(Op::AndI),
                    Width::W64,
                    smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(av)), Operand::Imm(c)],
                ));
                return;
            }
            rr(sel, mir, op_id(Op::AndRR), Width::W64, dst, a, b)
        }
        InstKind::Or(..) => {
            if let Some(c) = rhs_const.filter(|c| (-2048..=2047).contains(c)) {
                let av = sel.value_vreg(mir, a);
                sel.emit(MInst::new(
                    op_id(Op::OrI),
                    Width::W64,
                    smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(av)), Operand::Imm(c)],
                ));
                return;
            }
            rr(sel, mir, op_id(Op::OrRR), Width::W64, dst, a, b)
        }
        InstKind::Xor(..) => {
            if let Some(c) = rhs_const.filter(|c| (-2048..=2047).contains(c)) {
                let av = sel.value_vreg(mir, a);
                sel.emit(MInst::new(
                    op_id(Op::EorI),
                    Width::W64,
                    smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(av)), Operand::Imm(c)],
                ));
                return;
            }
            rr(sel, mir, op_id(Op::EorRR), Width::W64, dst, a, b)
        }
        _ => unreachable!(),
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
    let is_shl = matches!(&kind, InstKind::Shl(..));
    let signed = matches!(&kind, InstKind::AShr(..));
    let w32 = matches!(width, Width::W8 | Width::W16 | Width::W32);
    let eff = if w32 { Width::W32 } else { Width::W64 };
    // Right shifts interpret the whole value, so narrow operands
    // canonicalize first; left shifts only read the low bits (masked
    // by the W forms at W32).
    let a2 = if is_shl { sel.value_vreg(mir, a) } else { canonicalize(sel, mir, a, signed) };
    if let Some(c) = const_of(mir, b) {
        let shamt = if w32 { c & 31 } else { c & 63 };
        sel.emit(MInst::new(
            op_id(i_op),
            eff,
            smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(a2)), Operand::Imm(shamt)],
        ));
        return;
    }
    let b2 = canonicalize(sel, mir, b, false);
    sel.emit(MInst::new(
        op_id(rr_op),
        eff,
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(a2)), Operand::Reg(Reg::V(b2))],
    ));
}

pub(super) fn divide(sel: &mut FuncSel, mir: &Function, inst: Inst) {
    let (signed, op) = match mir.insts[inst].kind {
        InstKind::Udiv(..) => (false, Op::UdivRR),
        InstKind::Sdiv(..) => (true, Op::SdivRR),
        InstKind::Urem(..) => (false, Op::Urem),
        InstKind::Srem(..) => (true, Op::Srem),
        _ => unreachable!(),
    };
    let mut ops: Vec<Value> = Vec::new();
    mir.insts[inst].kind.for_each_operand(&mut |v| ops.push(v));
    let (a, b) = (ops[0], ops[1]);
    let result = result_vreg(sel, mir, inst);
    let width = result_width(mir, inst);
    let bits = scalar_bits_of(mir, a);
    let eff = if bits <= 32 { Width::W32 } else { Width::W64 };
    let _ = width;
    let a_vr = canonicalize(sel, mir, a, signed);
    let b_vr = canonicalize(sel, mir, b, signed);
    sel.emit(MInst::new(
        op_id(op),
        eff,
        smallvec::smallvec![Operand::Reg(Reg::V(result)), Operand::Reg(Reg::V(a_vr)), Operand::Reg(Reg::V(b_vr))],
    ));
}

pub(super) fn mulh(sel: &mut FuncSel, mir: &Function, inst: Inst) {
    let dst = result_vreg(sel, mir, inst);
    let (a, b) = {
        let mut ops: Vec<Value> = Vec::new();
        mir.insts[inst].kind.for_each_operand(&mut |v| ops.push(v));
        (ops[0], ops[1])
    };
    let op = if matches!(mir.insts[inst].kind, InstKind::Umulh(..)) { Op::UmulhRR } else { Op::SmulhRR };
    rr(sel, mir, op_id(op), Width::W64, dst, a, b);
}

/// SWAR population count of a clean register value at `width`
/// (W32 or W64). Returns a fresh vreg.
pub(super) fn popcount_vreg(sel: &mut FuncSel, width: Width, x_in: crate::machine::VReg) -> crate::machine::VReg {
    let reg_bits: u32 = if width == Width::W32 { 32 } else { 64 };
    let const_reg = |sel: &mut FuncSel, value: i64| {
        let r = sel.alloc_vreg();
        sel.emit(MInst::new(op_id(Op::Const64), width, smallvec::smallvec![Operand::Reg(Reg::V(r)), Operand::Imm(value)]));
        r
    };
    let rr_op = |sel: &mut FuncSel, op: Op, a: crate::machine::VReg, b: crate::machine::VReg| {
        let r = sel.alloc_vreg();
        sel.emit(MInst::new(op_id(op), width, smallvec::smallvec![Operand::Reg(Reg::V(r)), Operand::Reg(Reg::V(a)), Operand::Reg(Reg::V(b))]));
        r
    };
    let shr = |sel: &mut FuncSel, a: crate::machine::VReg, n: i64| {
        let r = sel.alloc_vreg();
        sel.emit(MInst::new(op_id(Op::LshrI), width, smallvec::smallvec![Operand::Reg(Reg::V(r)), Operand::Reg(Reg::V(a)), Operand::Imm(n)]));
        r
    };
    let rep = |byte: u64| -> i64 {
        let mut m: u64 = 0;
        let mut i = 0;
        while i < reg_bits / 8 {
            m |= byte << (8 * i);
            i += 1;
        }
        m as i64
    };
    let t = shr(sel, x_in, 1);
    let m = const_reg(sel, rep(0x55));
    let a = rr_op(sel, Op::AndRR, t, m);
    let x = rr_op(sel, Op::SubRR, x_in, a);
    let t = shr(sel, x, 2);
    let m = const_reg(sel, rep(0x33));
    let a = rr_op(sel, Op::AndRR, t, m);
    let b = rr_op(sel, Op::AndRR, x, m);
    let x = rr_op(sel, Op::AddRR, b, a);
    let t = shr(sel, x, 4);
    let a = rr_op(sel, Op::AddRR, x, t);
    let m = const_reg(sel, rep(0x0F));
    let x = rr_op(sel, Op::AndRR, a, m);
    let m = const_reg(sel, rep(0x01));
    let x = rr_op(sel, Op::MulRR, x, m);
    shr(sel, x, i64::from(reg_bits - 8))
}

pub(super) fn popcount(sel: &mut FuncSel, mir: &Function, inst: Inst) {
    let src = single_value(mir, inst);
    let dst = result_vreg(sel, mir, inst);
    let bits = scalar_bits_of(mir, src);
    let width = if bits <= 32 { Width::W32 } else { Width::W64 };
    let x = canonicalize(sel, mir, src, false);
    let counted = popcount_vreg(sel, width, x);
    sel.emit(MInst::new(
        op_id(Op::MovRR),
        result_width(mir, inst),
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(counted))],
    ));
}

/// Software clz/ctz (no Zbb assumed): clz smears the bits and counts
/// the complement; ctz isolates the low bit via `x & -x` and counts
/// the bits below it. Narrow widths zero-extend first and the count
/// is corrected back to the source width.
pub(super) fn count_zeros(sel: &mut FuncSel, mir: &Function, inst: Inst, leading: bool) {
    let src = single_value(mir, inst);
    let dst = result_vreg(sel, mir, inst);
    let bits = scalar_bits_of(mir, src);
    let (width, reg_bits) = if bits <= 32 { (Width::W32, 32u32) } else { (Width::W64, 64u32) };
    let x = canonicalize(sel, mir, src, false);
    let counted = if leading {
        // smear: x |= x>>1; x>>2; x>>4; x>>8; x>>16; (x>>32)
        let mut v = x;
        let mut s = 1i64;
        while s < reg_bits as i64 {
            let t = sel.alloc_vreg();
            sel.emit(MInst::new(
                op_id(Op::LshrI),
                width,
                smallvec::smallvec![Operand::Reg(Reg::V(t)), Operand::Reg(Reg::V(v)), Operand::Imm(s)],
            ));
            let n = sel.alloc_vreg();
            sel.emit(MInst::new(
                op_id(Op::OrRR),
                width,
                smallvec::smallvec![Operand::Reg(Reg::V(n)), Operand::Reg(Reg::V(v)), Operand::Reg(Reg::V(t))],
            ));
            v = n;
            s *= 2;
        }
        let inv = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::Not),
            width,
            smallvec::smallvec![Operand::Reg(Reg::V(inv)), Operand::Reg(Reg::V(v))],
        ));
        let c = popcount_vreg(sel, width, inv);
        if bits < reg_bits {
            // A zero-extended narrow value over-counts by the excess.
            let adj = sel.alloc_vreg();
            sel.emit(MInst::new(
                op_id(Op::AddI),
                width,
                smallvec::smallvec![Operand::Reg(Reg::V(adj)), Operand::Reg(Reg::V(c)), Operand::Imm(-((reg_bits - bits) as i64))],
            ));
            adj
        } else {
            c
        }
    } else {
        // ctz = popcount((x & -x) - 1); x == 0 reads reg_bits, and the
        // zero case is corrected down to `bits` for narrow widths.
        let neg = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::Neg),
            width,
            smallvec::smallvec![Operand::Reg(Reg::V(neg)), Operand::Reg(Reg::V(x))],
        ));
        let low = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::AndRR),
            width,
            smallvec::smallvec![Operand::Reg(Reg::V(low)), Operand::Reg(Reg::V(x)), Operand::Reg(Reg::V(neg))],
        ));
        let below = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::AddI),
            width,
            smallvec::smallvec![Operand::Reg(Reg::V(below)), Operand::Reg(Reg::V(low)), Operand::Imm(-1)],
        ));
        let c = popcount_vreg(sel, width, below);
        if bits < reg_bits {
            let eqz = sel.alloc_vreg();
            sel.emit(MInst::new(
                op_id(Op::SltiuI),
                width,
                smallvec::smallvec![Operand::Reg(Reg::V(eqz)), Operand::Reg(Reg::V(x)), Operand::Imm(1)],
            ));
            let corr = sel.alloc_vreg();
            sel.emit(MInst::new(
                op_id(Op::MulI),
                width,
                smallvec::smallvec![
                    Operand::Reg(Reg::V(corr)),
                    Operand::Reg(Reg::V(eqz)),
                    Operand::Imm((reg_bits - bits) as i64)
                ],
            ));
            let adj = sel.alloc_vreg();
            sel.emit(MInst::new(
                op_id(Op::SubRR),
                width,
                smallvec::smallvec![Operand::Reg(Reg::V(adj)), Operand::Reg(Reg::V(c)), Operand::Reg(Reg::V(corr))],
            ));
            adj
        } else {
            c
        }
    };
    sel.emit(MInst::new(
        op_id(Op::MovRR),
        result_width(mir, inst),
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(counted))],
    ));
}

/// Byte swap by selection-level shifts/masks at the value width.
pub(super) fn bswap(sel: &mut FuncSel, mir: &Function, inst: Inst) {
    let src = single_value(mir, inst);
    let dst = result_vreg(sel, mir, inst);
    let bits = scalar_bits_of(mir, src);
    let bytes = (bits / 8).max(1);
    let x = sel.value_vreg(mir, src);
    let mut acc: Option<crate::machine::VReg> = None;
    for i in 0..bytes {
        let shift_in = 8 * i as i64;
        let part = if shift_in == 0 {
            x
        } else {
            let t = sel.alloc_vreg();
            sel.emit(MInst::new(
                op_id(Op::LshrI),
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(t)), Operand::Reg(Reg::V(x)), Operand::Imm(shift_in)],
            ));
            t
        };
        let byte = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::AndI),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(byte)), Operand::Reg(Reg::V(part)), Operand::Imm(0xff)],
        ));
        let shift_out = 8 * (bytes - 1 - i) as i64;
        let placed = if shift_out == 0 {
            byte
        } else {
            let t = sel.alloc_vreg();
            sel.emit(MInst::new(
                op_id(Op::ShlI),
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(t)), Operand::Reg(Reg::V(byte)), Operand::Imm(shift_out)],
            ));
            t
        };
        acc = Some(match acc {
            None => placed,
            Some(prev) => {
                let t = sel.alloc_vreg();
                sel.emit(MInst::new(
                    op_id(Op::OrRR),
                    Width::W64,
                    smallvec::smallvec![Operand::Reg(Reg::V(t)), Operand::Reg(Reg::V(prev)), Operand::Reg(Reg::V(placed))],
                ));
                t
            }
        });
    }
    sel.emit(MInst::new(
        op_id(Op::MovRR),
        result_width(mir, inst),
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(acc.expect("bswap has a byte")))],
    ));
}
