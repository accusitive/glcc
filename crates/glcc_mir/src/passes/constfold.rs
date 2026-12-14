//! Constant folding: arithmetic, conversions, comparisons, and branches
//! whose operands are all known.

use crate::ir::{Const, Def, FcmpPred, Function, InstKind, Terminator, Value};
use crate::pass::FunctionPass;
use crate::ty::{FloatKind, Ty};

use super::{
    eval_icmp, fold_ashr_bits, fold_bswap_bits, fold_clz_bits, fold_ctz_bits, fold_div_bits, fold_fcmp_bits, fold_int2_bits, fold_mulh_bits,
    fold_neg_bits, fold_not_bits, fold_popcnt_bits, fold_shift_bits, int_const, int_ty_bits, mask, wrap,
};

/// Fold constant arithmetic, comparisons, selects, and branches on
/// constant conditions.
///
/// Division/modulo by zero and oversized shifts never fold: both trap
/// (or are backend-defined) at runtime, and folding them away would
/// delete the trap. `f32`/`f64` arithmetic folds when both operands are
/// constants; the wider carriers stay for codegen.
#[derive(Default)]
pub struct ConstFold;

impl FunctionPass for ConstFold {
    fn name(&self) -> &'static str {
        "const-fold"
    }

    fn run(&mut self, func: &mut Function) -> bool {
        let mut changed = false;
        // Folded instructions leave the block even when they are impure
        // (`udiv` and friends): the fold proved they cannot trap, and
        // leaving them behind makes the pass fire forever, because DCE
        // does not remove impure instructions.
        let mut folded_away: std::collections::HashSet<crate::ir::Inst> = std::collections::HashSet::new();
        // Collect replacements and apply them in one sweep; rewriting
        // per fold is O(function size).
        let mut redirect: std::collections::HashMap<Value, Value> = std::collections::HashMap::new();
        let insts: Vec<_> = func.blocks.iter().flat_map(|b| b.insts.clone()).collect();
        for inst in insts {
            let mut kind = func.insts[inst].kind.clone();
            if !redirect.is_empty() {
                let mut hit = false;
                kind.for_each_operand(&mut |v| hit |= redirect.contains_key(&v));
                if hit {
                    kind = crate::ir::remap_inst(&kind, |v| redirect.get(&v).copied().unwrap_or(v));
                }
            }
            let result_ty = func.insts[inst].result.map(|v| func.values[v].ty.clone());
            let folded: Option<Const> = match &kind {
                InstKind::Add(a, b) => fold_int2(func, *a, *b, |x, y| x.wrapping_add(y)),
                InstKind::Sub(a, b) => fold_int2(func, *a, *b, |x, y| x.wrapping_sub(y)),
                InstKind::Mul(a, b) => fold_int2(func, *a, *b, |x, y| x.wrapping_mul(y)),
                InstKind::And(a, b) => fold_int2(func, *a, *b, |x, y| x & y),
                InstKind::Or(a, b) => fold_int2(func, *a, *b, |x, y| x | y),
                InstKind::Xor(a, b) => fold_int2(func, *a, *b, |x, y| x ^ y),
                InstKind::Shl(a, b) => fold_shift(func, *a, *b, |x, s| x.wrapping_shl(s)),
                InstKind::LShr(a, b) => fold_shift(func, *a, *b, |x, s| x.wrapping_shr(s)),
                InstKind::AShr(a, b) => fold_ashr(func, *a, *b),
                InstKind::Udiv(a, b) => fold_div(func, *a, *b, false, false),
                InstKind::Sdiv(a, b) => fold_div(func, *a, *b, true, false),
                InstKind::Urem(a, b) => fold_div(func, *a, *b, false, true),
                InstKind::Srem(a, b) => fold_div(func, *a, *b, true, true),
                InstKind::Neg(a) => fold_neg(func, *a),
                InstKind::Not(a) => fold_not(func, *a),
                InstKind::Clz(a) => fold_int_unary(func, *a, result_ty.as_ref(), fold_clz_bits),
                InstKind::Ctz(a) => fold_int_unary(func, *a, result_ty.as_ref(), fold_ctz_bits),
                InstKind::Popcnt(a) => fold_int_unary(func, *a, result_ty.as_ref(), fold_popcnt_bits),
                InstKind::Bswap(a) => fold_int_unary(func, *a, result_ty.as_ref(), fold_bswap_bits),
                InstKind::Umulh(a, b) => fold_mulh(func, *a, *b, false),
                InstKind::Smulh(a, b) => fold_mulh(func, *a, *b, true),
                InstKind::Sqrt(a) => fold_float_unary(func, *a, FloatUnary::Sqrt),
                InstKind::Ceil(a) => fold_float_unary(func, *a, FloatUnary::Ceil),
                InstKind::Floor(a) => fold_float_unary(func, *a, FloatUnary::Floor),
                InstKind::Min { a, b } => fold_float_minmax(func, *a, *b, true),
                InstKind::Max { a, b } => fold_float_minmax(func, *a, *b, false),
                InstKind::Trunc(a) => fold_conv(func, *a, result_ty.as_ref(), |x, _, tb| wrap(tb, x)),
                InstKind::Zext(a) => fold_conv(func, *a, result_ty.as_ref(), |x, ob, tb| wrap(tb, ((x as u128) & mask(ob)) as i128)),
                InstKind::Sext(a) => fold_conv(func, *a, result_ty.as_ref(), |x, _, tb| wrap(tb, x)),
                InstKind::Bitcast(a) => fold_bitcast(func, *a, result_ty.as_ref()),
                InstKind::FNeg(a) => match func.const_value(*a) {
                    Some(Const::Float { kind, bits }) => {
                        let sign = match kind {
                            FloatKind::F16 => 1u128 << 15,
                            FloatKind::F32 => 1u128 << 31,
                            FloatKind::F64 => 1u128 << 63,
                            // F80 rides a 16-byte carrier with the
                            // x87 sign at bit 79, not the top.
                            FloatKind::F80 => 1u128 << 79,
                            FloatKind::F128 => 1u128 << 127,
                        };
                        Some(Const::Float { kind: *kind, bits: bits ^ sign })
                    }
                    _ => None,
                },
                InstKind::FAdd(a, b) => fold_float2(func, *a, *b, FloatOp::Add),
                InstKind::FSub(a, b) => fold_float2(func, *a, *b, FloatOp::Sub),
                InstKind::FMul(a, b) => fold_float2(func, *a, *b, FloatOp::Mul),
                InstKind::FDiv(a, b) => fold_float2(func, *a, *b, FloatOp::Div),
                InstKind::Fcmp { pred, lhs, rhs } => fold_fcmp(func, *pred, *lhs, *rhs),
                InstKind::SItoF(a) => fold_int_to_float(func, *a, result_ty.as_ref(), false),
                InstKind::UItoF(a) => fold_int_to_float(func, *a, result_ty.as_ref(), true),
                InstKind::SFtoI(a) => fold_float_to_int(func, *a, result_ty.as_ref(), false),
                InstKind::UFtoI(a) => fold_float_to_int(func, *a, result_ty.as_ref(), true),
                InstKind::Fptrunc(a) => fold_float_width(func, *a, result_ty.as_ref(), false),
                InstKind::Fpext(a) => fold_float_width(func, *a, result_ty.as_ref(), true),
                InstKind::Icmp { pred, lhs, rhs } => {
                    if let (Some((bits, l)), Some((_, r))) = (int_const(func, *lhs), int_const(func, *rhs)) {
                        let b = eval_icmp(*pred, bits, l, r);
                        Some(Const::Int { bits: 1, value: i128::from(b) })
                    } else {
                        None
                    }
                }
                InstKind::Select { cond, then_val, else_val } => match int_const(func, *cond) {
                    Some((_, 0)) => func.const_value(*else_val).cloned(),
                    Some(_) => func.const_value(*then_val).cloned(),
                    None => None,
                },
                _ => None,
            };
            if let Some(c) = folded
                && let Some(result) = func.insts[inst].result
            {
                // The replacement stands in for `result`, so it must
                // carry `result`'s type: `c.ty()` loses it (`Undef` is
                // `Void`, `Null` is `ptr(Void)`, aggregates have none).
                let ty = func.values[result].ty.clone();
                let origin = crate::ir::ValueOrigin {
                    pass: "const-fold",
                    text: crate::display::inst_str(func, &kind),
                    loc: func.insts[inst].loc,
                };
                let replacement = func.values.push(crate::ir::ValueData { ty, def: Def::Const(c) });
                func.origins.insert(replacement, origin);
                redirect.insert(result, replacement);
                folded_away.insert(inst);
                changed = true;
            }
        }
        if !folded_away.is_empty() {
            for block in func.blocks.iter_mut() {
                block.insts.retain(|i| !folded_away.contains(i));
            }
        }
        for idx in 0..func.blocks.len() {
            let block_id = crate::ir::Block::from_usize(idx);
            let term = func.blocks[block_id].term.clone();
            let term = term.map(|t| {
                let mut hit = false;
                t.for_each_operand(&mut |v| hit |= redirect.contains_key(&v));
                if hit {
                    crate::ir::remap_term(&t, |v| redirect.get(&v).copied().unwrap_or(v))
                } else {
                    t
                }
            });
            let folded = match term {
                Some(Terminator::CondBr {
                    cond,
                    then_block,
                    else_block,
                    then_args,
                    else_args,
                }) => {
                    if then_block == else_block && then_args == else_args {
                        Some(Terminator::Br {
                            dest: then_block,
                            args: then_args,
                        })
                    } else {
                        match func.const_value(cond) {
                            Some(Const::Int { value: 0, .. }) => Some(Terminator::Br {
                                dest: else_block,
                                args: else_args,
                            }),
                            Some(Const::Int { .. }) => Some(Terminator::Br {
                                dest: then_block,
                                args: then_args,
                            }),
                            _ => None,
                        }
                    }
                }
                Some(Terminator::Switch { scrutinee, cases, default }) => match func.const_value(scrutinee) {
                    Some(Const::Int { bits, value }) => {
                        // Cases compare in the scrutinee's own width
                        // (lowering promotes the scrutinee first, so
                        // widths already agree): match low bits.
                        let m = mask(*bits);
                        let v = (*value as u128) & m;
                        let dest = cases.iter().find(|(k, _)| (*k as u128) & m == v).map(|(_, b)| *b).unwrap_or(default);
                        Some(Terminator::Br { dest, args: Default::default() })
                    }
                    _ => None,
                },
                _ => None,
            };
            if let Some(term) = folded {
                func.blocks[block_id].term = Some(term);
                changed = true;
            }
        }
        if !redirect.is_empty() {
            func.remap_operands(&redirect);
        }
        changed
    }
}

fn fold_int2(func: &Function, a: Value, b: Value, f: impl Fn(i128, i128) -> i128) -> Option<Const> {
    let (bits, x) = int_const(func, a)?;
    let (_, y) = int_const(func, b)?;
    fold_int2_bits(bits, x, y, f)
}

/// Fold a bit-shifting op, refusing oversized shifts (C UB, and the
/// backend defines the hardware behavior): those stay for codegen.
fn fold_shift(func: &Function, a: Value, b: Value, f: impl Fn(u128, u32) -> u128) -> Option<Const> {
    let (bits, x) = int_const(func, a)?;
    let (_, y) = int_const(func, b)?;
    fold_shift_bits(bits, x as u128, y, f)
}

/// Fold division/remainder, refusing zero divisors so the runtime
/// trap survives.
fn fold_div(func: &Function, a: Value, b: Value, signed: bool, is_rem: bool) -> Option<Const> {
    let (bits, x) = int_const(func, a)?;
    let (_, y) = int_const(func, b)?;
    fold_div_bits(bits, x, y, signed, is_rem)
}

/// Fold two's-complement negation with wraparound.
fn fold_neg(func: &Function, a: Value) -> Option<Const> {
    let (bits, x) = int_const(func, a)?;
    fold_neg_bits(bits, x)
}

/// Fold bitwise complement.
fn fold_not(func: &Function, a: Value) -> Option<Const> {
    let (bits, x) = int_const(func, a)?;
    fold_not_bits(bits, x)
}

/// Fold a width-taking unary integer op (`clz`/`ctz`/`popcnt`/`bswap`).
fn fold_int_unary(func: &Function, a: Value, result_ty: Option<&Ty>, f: fn(u32, i128, u32) -> Option<Const>) -> Option<Const> {
    let (bits, x) = int_const(func, a)?;
    let result_bits = result_ty.and_then(int_ty_bits)?;
    f(bits, x, result_bits)
}

/// Fold the high half of a widening multiply.
fn fold_mulh(func: &Function, a: Value, b: Value, signed: bool) -> Option<Const> {
    let (bits, x) = int_const(func, a)?;
    let (_, y) = int_const(func, b)?;
    fold_mulh_bits(bits, x, y, signed)
}

#[derive(Clone, Copy)]
enum FloatUnary {
    Sqrt,
    Ceil,
    Floor,
}

/// Fold `sqrt`/`ceil`/`floor` over an `f32`/`f64` constant. Negative
/// square roots stay unfolded (the NaN bit pattern is the backend's).
fn fold_float_unary(func: &Function, a: Value, op: FloatUnary) -> Option<Const> {
    let (kind, v) = match func.const_value(a)? {
        Const::Float {
            kind: kind @ FloatKind::F32,
            bits,
        } => (*kind, f32::from_bits(*bits as u32) as f64),
        Const::Float {
            kind: kind @ FloatKind::F64,
            bits,
        } => (*kind, f64::from_bits(*bits as u64)),
        _ => return None,
    };
    let apply = |v: f64| match op {
        FloatUnary::Sqrt => v.sqrt(),
        FloatUnary::Ceil => v.ceil(),
        FloatUnary::Floor => v.floor(),
    };
    let bits = match kind {
        FloatKind::F32 => {
            let v = v as f32;
            if matches!(op, FloatUnary::Sqrt) && v < 0.0 {
                return None;
            }
            let r = match op {
                FloatUnary::Sqrt => v.sqrt(),
                FloatUnary::Ceil => v.ceil(),
                FloatUnary::Floor => v.floor(),
            };
            r.to_bits() as u128
        }
        FloatKind::F64 => {
            if matches!(op, FloatUnary::Sqrt) && v < 0.0 {
                return None;
            }
            apply(v).to_bits() as u128
        }
        _ => return None,
    };
    Some(Const::Float { kind, bits })
}

/// Fold a float `min`/`max` only where every backend agrees: equal
/// bit patterns, or unequal non-NaN operands (NaN propagation and
/// signed zeros differ between `minss` and the prism hardware op).
fn fold_float_minmax(func: &Function, a: Value, b: Value, is_min: bool) -> Option<Const> {
    let (kind, l, r) = match (func.const_value(a)?, func.const_value(b)?) {
        (
            Const::Float {
                kind: kind @ FloatKind::F32,
                bits: l,
            },
            Const::Float { kind: FloatKind::F32, bits: r },
        ) => (*kind, l, r),
        (
            Const::Float {
                kind: kind @ FloatKind::F64,
                bits: l,
            },
            Const::Float { kind: FloatKind::F64, bits: r },
        ) => (*kind, l, r),
        _ => return None,
    };
    if l == r {
        return Some(Const::Float { kind, bits: *l });
    }
    let (lf, rf) = match kind {
        FloatKind::F32 => (f32::from_bits(*l as u32) as f64, f32::from_bits(*r as u32) as f64),
        _ => (f64::from_bits(*l as u64), f64::from_bits(*r as u64)),
    };
    if lf.is_nan() || rf.is_nan() || lf == rf {
        return None;
    }
    let pick_l = if is_min { lf < rf } else { lf > rf };
    Some(Const::Float {
        kind,
        bits: if pick_l { *l } else { *r },
    })
}

/// Fold an arithmetic shift right (sign-preserving Rust `>>` on the
/// wrapped value), refusing oversized shifts like the other shifts.
fn fold_ashr(func: &Function, a: Value, b: Value) -> Option<Const> {
    let (bits, x) = int_const(func, a)?;
    let (_, y) = int_const(func, b)?;
    fold_ashr_bits(bits, x, y)
}

/// Fold an int-to-int bitcast, only when the widths agree (a
/// width-changing bitcast has no MIR meaning to preserve).
fn fold_bitcast(func: &Function, a: Value, result_ty: Option<&Ty>) -> Option<Const> {
    let (obits, x) = int_const(func, a)?;
    let tbits = result_ty.and_then(int_ty_bits)?;
    if obits != tbits {
        return None;
    }
    let c = Const::Int {
        bits: tbits,
        value: wrap(tbits, x),
    };
    if result_ty != Some(&c.ty()) {
        return None;
    }
    Some(c)
}

fn fold_conv(func: &Function, a: Value, result_ty: Option<&Ty>, f: impl Fn(i128, u32, u32) -> i128) -> Option<Const> {
    let (obits, x) = int_const(func, a)?;
    let tbits = result_ty.and_then(int_ty_bits)?;
    let c = Const::Int {
        bits: tbits,
        value: f(x, obits, tbits),
    };
    if result_ty != Some(&c.ty()) {
        return None;
    }
    Some(c)
}

#[derive(Clone, Copy)]
enum FloatOp {
    Add,
    Sub,
    Mul,
    Div,
}

/// Fold `f32`/`f64` arithmetic over two constants. Host arithmetic is
/// IEEE-754 round-to-nearest for both widths, matching the targets.
fn fold_float2(func: &Function, a: Value, b: Value, op: FloatOp) -> Option<Const> {
    let (kind, l, r) = match (func.const_value(a)?, func.const_value(b)?) {
        (
            Const::Float {
                kind: kind @ FloatKind::F32,
                bits: l,
            },
            Const::Float { kind: FloatKind::F32, bits: r },
        ) => (*kind, f32::from_bits(*l as u32) as f64, f32::from_bits(*r as u32) as f64),
        (
            Const::Float {
                kind: kind @ FloatKind::F64,
                bits: l,
            },
            Const::Float { kind: FloatKind::F64, bits: r },
        ) => (*kind, f64::from_bits(*l as u64), f64::from_bits(*r as u64)),
        _ => return None,
    };
    let bits = match kind {
        FloatKind::F32 => {
            let (l, r) = (l as f32, r as f32);
            let value = match op {
                FloatOp::Add => l + r,
                FloatOp::Sub => l - r,
                FloatOp::Mul => l * r,
                FloatOp::Div => l / r,
            };
            value.to_bits() as u128
        }
        FloatKind::F64 => {
            let value = match op {
                FloatOp::Add => l + r,
                FloatOp::Sub => l - r,
                FloatOp::Mul => l * r,
                FloatOp::Div => l / r,
            };
            value.to_bits() as u128
        }
        _ => return None,
    };
    Some(Const::Float { kind, bits })
}

/// Convert an integer constant to `f32`/`f64`. Wider float carriers stay
/// unfolded because they need target-specific helpers.
fn fold_int_to_float(func: &Function, a: Value, result_ty: Option<&Ty>, unsigned: bool) -> Option<Const> {
    let (bits, value) = int_const(func, a)?;
    let kind = match result_ty? {
        Ty::Float(kind @ (FloatKind::F32 | FloatKind::F64)) => *kind,
        _ => return None,
    };
    let magnitude = (value as u128) & mask(bits);
    let bits = match (kind, unsigned) {
        (FloatKind::F32, false) => (value as f32).to_bits() as u128,
        (FloatKind::F64, false) => (value as f64).to_bits() as u128,
        (FloatKind::F32, true) => (magnitude as f32).to_bits() as u128,
        (FloatKind::F64, true) => (magnitude as f64).to_bits() as u128,
        _ => return None,
    };
    Some(Const::Float { kind, bits })
}

/// Convert an `f32`/`f64` constant to an integer. Values outside the
/// target range and non-finite inputs stay unfolded: C leaves those
/// conversions undefined, so the backend keeps its current behavior.
fn fold_float_to_int(func: &Function, a: Value, result_ty: Option<&Ty>, unsigned: bool) -> Option<Const> {
    let value = match func.const_value(a)? {
        Const::Float { kind: FloatKind::F32, bits } => f32::from_bits(*bits as u32) as f64,
        Const::Float { kind: FloatKind::F64, bits } => f64::from_bits(*bits as u64),
        _ => return None,
    };
    let bits = match result_ty? {
        Ty::Int { bits } => *bits,
        _ => return None,
    };
    if bits == 0 || bits > 128 || !value.is_finite() {
        return None;
    }
    let truncated = value.trunc();
    let value = if unsigned {
        if truncated < 0.0 {
            return None;
        }
        if bits == 128 {
            if truncated >= 2f64.powi(128) {
                return None;
            }
        } else if truncated >= 2f64.powi(bits as i32) {
            return None;
        }
        (truncated as u128) as i128
    } else {
        let limit = if bits == 128 { 2f64.powi(127) } else { 2f64.powi(bits as i32 - 1) };
        if truncated < -limit || truncated >= limit {
            return None;
        }
        truncated as i128
    };
    Some(Const::Int { bits, value: wrap(bits, value) })
}

/// Widen or narrow a floating-point constant. The opposite direction is
/// a separate instruction, so only one conversion applies here.
fn fold_float_width(func: &Function, a: Value, result_ty: Option<&Ty>, extend: bool) -> Option<Const> {
    let value = match (func.const_value(a)?, result_ty?) {
        (Const::Float { kind: FloatKind::F32, bits }, Ty::Float(FloatKind::F64)) if extend => (f32::from_bits(*bits as u32) as f64).to_bits(),
        (Const::Float { kind: FloatKind::F64, bits }, Ty::Float(FloatKind::F32)) if !extend => (f64::from_bits(*bits as u64) as f32).to_bits() as u64,
        _ => return None,
    };
    Some(Const::Float {
        kind: if extend { FloatKind::F64 } else { FloatKind::F32 },
        bits: value as u128,
    })
}

/// Fold an `Fcmp` over `f32`/`f64` constants with IEEE NaN semantics.
/// Wider carriers stay unfolded (no host-side `f80`/`f128` compare).
fn fold_fcmp(func: &Function, pred: FcmpPred, lhs: Value, rhs: Value) -> Option<Const> {
    let (l, r) = match (func.const_value(lhs), func.const_value(rhs)) {
        (Some(Const::Float { kind: FloatKind::F32, bits: lb }), Some(Const::Float { kind: FloatKind::F32, bits: rb })) => {
            (f32::from_bits(*lb as u32) as f64, f32::from_bits(*rb as u32) as f64)
        }
        (Some(Const::Float { kind: FloatKind::F64, bits: lb }), Some(Const::Float { kind: FloatKind::F64, bits: rb })) => (f64::from_bits(*lb as u64), f64::from_bits(*rb as u64)),
        _ => return None,
    };
    Some(Const::Int {
        bits: 1,
        value: i128::from(fold_fcmp_bits(pred, l, r)),
    })
}
