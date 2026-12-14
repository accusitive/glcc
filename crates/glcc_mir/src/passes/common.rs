//! Folding and construction primitives shared by the optimization passes.
//!
//! The bits-level folders take already-resolved integer operands so both
//! `ConstFold` (which resolves `Value` operands first) and `SCCP` (whose
//! operands are lattice contents) can share the trap-preserving rules.
//! `int_const` resolves constants and constant-only address arithmetic.

use crate::ir::{Block, Const, Def, FcmpPred, Function, IcmpPred, Inst, InstData, InstKind, Value, ValueData};
use crate::ty::{GepIndex, Ty};

pub(crate) fn int_const(func: &Function, v: Value) -> Option<(u32, i128)> {
    int_const_depth(func, v, 0)
}

/// Resolve the integer value of constants and constant-only integer
/// expressions. Address lowering emits `sext`/`mul`/`add` chains even
/// for literal indices, so analyses that ask for a byte offset need to
/// see through them.
fn int_const_depth(func: &Function, v: Value, depth: u32) -> Option<(u32, i128)> {
    if depth > 64 {
        return None;
    }
    if let Some(Const::Int { bits, value }) = func.const_value(v) {
        return Some((*bits, *value));
    }
    let Def::Inst(inst) = func.values[v].def else {
        return None;
    };
    let bits = int_ty_bits(&func.values[v].ty)?;
    let recurse = |value| int_const_depth(func, value, depth + 1);
    let (bits, value) = match &func.insts[inst].kind {
        InstKind::Zext(x) => {
            let (source_bits, value) = recurse(*x)?;
            (bits, wrap(bits, ((value as u128) & mask(source_bits)) as i128))
        }
        InstKind::Sext(x) => {
            let (_, value) = recurse(*x)?;
            (bits, wrap(bits, value))
        }
        InstKind::Trunc(x) => {
            let (_, value) = recurse(*x)?;
            (bits, wrap(bits, value))
        }
        InstKind::Bitcast(x) => {
            let (source_bits, value) = recurse(*x)?;
            if source_bits != bits {
                return None;
            }
            (bits, wrap(bits, value))
        }
        InstKind::Add(a, b) => {
            let (_, x) = recurse(*a)?;
            let (_, y) = recurse(*b)?;
            (bits, wrap(bits, x.wrapping_add(y)))
        }
        InstKind::Sub(a, b) => {
            let (_, x) = recurse(*a)?;
            let (_, y) = recurse(*b)?;
            (bits, wrap(bits, x.wrapping_sub(y)))
        }
        InstKind::Mul(a, b) => {
            let (_, x) = recurse(*a)?;
            let (_, y) = recurse(*b)?;
            (bits, wrap(bits, x.wrapping_mul(y)))
        }
        InstKind::And(a, b) => {
            let (_, x) = recurse(*a)?;
            let (_, y) = recurse(*b)?;
            (bits, wrap(bits, x & y))
        }
        InstKind::Or(a, b) => {
            let (_, x) = recurse(*a)?;
            let (_, y) = recurse(*b)?;
            (bits, wrap(bits, x | y))
        }
        InstKind::Xor(a, b) => {
            let (_, x) = recurse(*a)?;
            let (_, y) = recurse(*b)?;
            (bits, wrap(bits, x ^ y))
        }
        InstKind::Neg(x) => {
            let (_, value) = recurse(*x)?;
            (bits, wrap(bits, value.wrapping_neg()))
        }
        InstKind::Not(x) => {
            let (_, value) = recurse(*x)?;
            (bits, wrap(bits, !value))
        }
        InstKind::Shl(a, b) => {
            let (_, x) = recurse(*a)?;
            let (_, shift) = recurse(*b)?;
            let Const::Int { bits, value } = fold_shift_bits(bits, x as u128, shift, |x, s| x << s)? else {
                return None;
            };
            return Some((bits, value));
        }
        InstKind::LShr(a, b) => {
            let (_, x) = recurse(*a)?;
            let (_, shift) = recurse(*b)?;
            let Const::Int { bits, value } = fold_shift_bits(bits, x as u128, shift, |x, s| x >> s)? else {
                return None;
            };
            return Some((bits, value));
        }
        InstKind::AShr(a, b) => {
            let (_, x) = recurse(*a)?;
            let (_, shift) = recurse(*b)?;
            let Const::Int { bits, value } = fold_ashr_bits(bits, x, shift)? else {
                return None;
            };
            return Some((bits, value));
        }
        _ => return None,
    };
    Some((bits, value))
}

/// Integer/bool width of a MIR type, for conversion folds.
pub(crate) fn int_ty_bits(ty: &Ty) -> Option<u32> {
    match ty {
        Ty::Int { bits } => Some(*bits),
        Ty::Bool => Some(1),
        _ => None,
    }
}

pub(crate) fn mask(bits: u32) -> u128 {
    if bits >= 128 {
        u128::MAX
    } else if bits == 0 {
        0
    } else {
        (1u128 << bits) - 1
    }
}

pub(crate) fn wrap(bits: u32, v: i128) -> i128 {
    let m = mask(bits);
    let truncated = (v as u128) & m;
    if bits == 0 {
        return 0;
    }
    if truncated >> (bits - 1) & 1 == 1 {
        (truncated | !m) as i128
    } else {
        truncated as i128
    }
}

pub(crate) fn eval_icmp(pred: IcmpPred, bits: u32, lhs: i128, rhs: i128) -> bool {
    let um = mask(bits);
    let ul = (lhs as u128) & um;
    let ur = (rhs as u128) & um;
    match pred {
        IcmpPred::Eq => ul == ur,
        IcmpPred::Ne => ul != ur,
        IcmpPred::Ult => ul < ur,
        IcmpPred::Ule => ul <= ur,
        IcmpPred::Ugt => ul > ur,
        IcmpPred::Uge => ul >= ur,
        IcmpPred::Slt => lhs < rhs,
        IcmpPred::Sle => lhs <= rhs,
        IcmpPred::Sgt => lhs > rhs,
        IcmpPred::Sge => lhs >= rhs,
    }
}

/// Bits-level fold helpers shared by ConstFold (which resolves `Value`
/// operands first) and SCCP (whose operands are lattice contents). Each
/// refuses to produce a constant where that would erase a runtime trap
/// or read a bit pattern the backend defines: division by a wrapped
/// zero and oversized shifts never fold.
pub(crate) fn fold_int2_bits(bits: u32, x: i128, y: i128, f: impl FnOnce(i128, i128) -> i128) -> Option<Const> {
    Some(Const::Int { bits, value: wrap(bits, f(x, y)) })
}

/// Refuse oversized shifts (C UB, and the backend defines the hardware
/// behavior): those stay for codegen.
pub(crate) fn fold_shift_bits(bits: u32, x: u128, s: i128, f: impl FnOnce(u128, u32) -> u128) -> Option<Const> {
    if bits == 0 || bits > 128 || s < 0 || s as u128 >= bits as u128 {
        return None;
    }
    let m = mask(bits);
    Some(Const::Int {
        bits,
        value: wrap(bits, f(x & m, s as u32) as i128),
    })
}

/// Refuse zero divisors so the runtime trap survives.
pub(crate) fn fold_div_bits(bits: u32, x: i128, y: i128, signed: bool, is_rem: bool) -> Option<Const> {
    if y == 0 || bits == 0 || bits > 128 {
        return None;
    }
    let value = if signed {
        wrap(bits, if is_rem { x.wrapping_rem(y) } else { x.wrapping_div(y) })
    } else {
        let m = mask(bits);
        let xu = (x as u128) & m;
        let yu = (y as u128) & m;
        // `y != 0` as a wrapped value implies `yu != 0`.
        let q = if is_rem { xu.wrapping_rem(yu) } else { xu.wrapping_div(yu) };
        wrap(bits, q as i128)
    };
    Some(Const::Int { bits, value })
}

pub(crate) fn fold_neg_bits(bits: u32, x: i128) -> Option<Const> {
    Some(Const::Int {
        bits,
        value: wrap(bits, x.wrapping_neg()),
    })
}

pub(crate) fn fold_not_bits(bits: u32, x: i128) -> Option<Const> {
    Some(Const::Int { bits, value: wrap(bits, !x) })
}

/// An arithmetic shift right (sign-preserving Rust `>>` on the wrapped
/// value), refusing oversized shifts like the other shifts.
pub(crate) fn fold_ashr_bits(bits: u32, x: i128, s: i128) -> Option<Const> {
    if bits == 0 || bits > 128 || s < 0 || s as u128 >= bits as u128 {
        return None;
    }
    Some(Const::Int {
        bits,
        value: wrap(bits, x >> s as u32),
    })
}

/// Count leading zeros at the operand width. Zero stays unfolded:
/// `__builtin_clz(0)` is UB in C and the backends leave the result
/// undefined there (`bsr` with no bits set).
pub(crate) fn fold_clz_bits(bits: u32, x: i128, result_bits: u32) -> Option<Const> {
    if bits == 0 || bits > 128 || result_bits == 0 || result_bits > 128 {
        return None;
    }
    let v = (x as u128) & mask(bits);
    if v == 0 {
        return None;
    }
    let count = v.leading_zeros() - (128 - bits);
    Some(Const::Int {
        bits: result_bits,
        value: wrap(result_bits, count as i128),
    })
}

/// Count trailing zeros at the operand width; zero stays unfolded
/// like [`fold_clz_bits`].
pub(crate) fn fold_ctz_bits(bits: u32, x: i128, result_bits: u32) -> Option<Const> {
    if bits == 0 || bits > 128 || result_bits == 0 || result_bits > 128 {
        return None;
    }
    let v = (x as u128) & mask(bits);
    if v == 0 {
        return None;
    }
    Some(Const::Int {
        bits: result_bits,
        value: wrap(result_bits, v.trailing_zeros() as i128),
    })
}

/// Count set bits in the operand's low `bits`.
pub(crate) fn fold_popcnt_bits(bits: u32, x: i128, result_bits: u32) -> Option<Const> {
    if bits == 0 || bits > 128 || result_bits == 0 || result_bits > 128 {
        return None;
    }
    let v = (x as u128) & mask(bits);
    Some(Const::Int {
        bits: result_bits,
        value: wrap(result_bits, v.count_ones() as i128),
    })
}

/// Reverse the bytes of a byte-multiple width.
pub(crate) fn fold_bswap_bits(bits: u32, x: i128, result_bits: u32) -> Option<Const> {
    if bits == 0 || bits > 128 || bits % 8 != 0 || result_bits == 0 || result_bits > 128 {
        return None;
    }
    let v = (x as u128) & mask(bits);
    let swapped = v.swap_bytes() >> (128 - bits);
    Some(Const::Int {
        bits: result_bits,
        value: wrap(result_bits, swapped as i128),
    })
}

/// High half of a widening multiply, widths up to 64 (the product
/// fits in `i128`; wider widths stay for the legalizer).
pub(crate) fn fold_mulh_bits(bits: u32, x: i128, y: i128, signed: bool) -> Option<Const> {
    if bits == 0 || bits > 64 {
        return None;
    }
    let high = if signed {
        (x.wrapping_mul(y)) >> bits
    } else {
        let m = mask(bits);
        (((x as u128) & m) * ((y as u128) & m) >> bits) as i128
    };
    Some(Const::Int {
        bits,
        value: wrap(bits, high),
    })
}

pub(crate) fn bit_length(d: u128) -> u32 {
    128 - (d - 1).leading_zeros()
}

/// `ceil(2^p / d)` for a `d` that does not divide `2^p`, valid up to
/// `p == 128` because `d` is not a power of two.
pub(crate) fn ceil_pow2_over(p: u32, d: u128) -> u128 {
    let numerator = if p >= 128 { u128::MAX } else { (1u128 << p) - 1 };
    numerator / d + 1
}

/// The multiplier `e` and shift for unsigned division by `d`:
/// `(x + (x*e >> n)) >> shift`, truncated to `n` bits, is `x / d` for
/// every `n`-bit `x`. `d` must be at least two and fit in `n` bits; a
/// power of two takes the shift rewrite instead. With `l` the bit
/// length of `d` and `m = ceil(2^(n+l)/d)`, `floor(x*m/2^(n+l))`
/// equals `x/d` for every `n`-bit `x`, because the multiplier's
/// rounding error stays below `2^-l * x/(d*2^n) < 1/d`; `e = m - 2^n`
/// carries that high part through a double-width product.
pub(crate) fn unsigned_magic(d: u128, n: u32) -> Option<(u128, u32)> {
    if d < 2 || n == 0 || n > 64 || d >= 1u128 << n || d.count_ones() == 1 {
        return None;
    }
    let shift = bit_length(d);
    let m = ceil_pow2_over(n + shift, d);
    let e = m - (1u128 << n);
    (e != 0 && e < 1u128 << n).then_some((e, shift))
}

/// IEEE NaN semantics for one `Fcmp` over resolved float values.
pub(crate) fn fold_fcmp_bits(pred: FcmpPred, l: f64, r: f64) -> bool {
    let nan = l.is_nan() || r.is_nan();
    match pred {
        FcmpPred::Eq => !nan && l == r,
        FcmpPred::Ne => nan || l != r,
        FcmpPred::Lt => !nan && l < r,
        FcmpPred::Le => !nan && l <= r,
        FcmpPred::Gt => !nan && l > r,
        FcmpPred::Ge => !nan && l >= r,
        FcmpPred::Uno => nan,
        FcmpPred::Ord => !nan,
    }
}

pub(crate) fn zero_const_for(ty: &Ty) -> Const {
    match ty {
        Ty::Bool => Const::Int { bits: 1, value: 0 },
        Ty::Int { bits } => Const::Int { bits: *bits, value: 0 },
        Ty::Float(kind) => Const::Float { kind: *kind, bits: 0 },
        Ty::Ptr { .. } => Const::Null,
        _ => unreachable!("aggregate leaves are scalar"),
    }
}

/// Follow pointer-to-pointer bitcasts to the address they alias.
pub(crate) fn strip_pointer_bitcasts(func: &Function, mut value: Value) -> Value {
    while let Def::Inst(inst) = func.values[value].def {
        let InstKind::Bitcast(inner) = func.insts[inst].kind else {
            break;
        };
        if !matches!(func.values[value].ty, Ty::Ptr { .. }) || !matches!(func.values[inner].ty, Ty::Ptr { .. }) {
            break;
        }
        value = inner;
    }
    value
}

pub(crate) fn collect_copy_leaves(ty: &Ty, path: &mut Vec<GepIndex>, out: &mut Vec<(Vec<GepIndex>, Ty)>, budget: usize) -> bool {
    match ty {
        Ty::Bool | Ty::Int { .. } | Ty::Float(_) | Ty::Ptr { .. } if budget > 0 => {
            out.push((path.clone(), ty.clone()));
            true
        }
        Ty::Struct { fields, offsets, .. } => {
            if fields.len() != offsets.len() {
                return false;
            }
            let mut end = 0;
            for (index, (field, offset)) in fields.iter().zip(offsets).enumerate() {
                if *offset < end {
                    return false;
                }
                path.push(GepIndex::Field(index as u32));
                if !collect_copy_leaves(field, path, out, budget.saturating_sub(out.len())) {
                    return false;
                }
                path.pop();
                end = match offset.checked_add(field.size_bytes()) {
                    Some(end) => end,
                    None => return false,
                };
            }
            true
        }
        Ty::Array { elem, len } => {
            for index in 0..*len {
                path.push(GepIndex::ConstIndex(index));
                if !collect_copy_leaves(elem, path, out, budget.saturating_sub(out.len())) {
                    return false;
                }
                path.pop();
            }
            true
        }
        _ => false,
    }
}

pub(crate) fn make_value(func: &mut Function, block: Block, kind: InstKind, ty: Ty) -> (Value, Inst) {
    let result = func.values.push(ValueData {
        ty,
        def: Def::Inst(Inst::from_usize(func.insts.len())),
    });
    let inst = func.insts.push(InstData {
        block,
        kind,
        result: Some(result),
        loc: None,
    });
    func.values[result].def = Def::Inst(inst);
    (result, inst)
}

pub(crate) fn make_unit(func: &mut Function, block: Block, kind: InstKind) -> Inst {
    func.insts.push(InstData {
        block,
        kind,
        result: None,
        loc: None,
    })
}

pub(crate) fn aggregate_leaves(ty: &Ty) -> Option<Vec<(Vec<GepIndex>, Ty)>> {
    let mut leaves = Vec::new();
    collect_copy_leaves(ty, &mut Vec::new(), &mut leaves, 16).then_some(leaves)
}

pub(crate) fn extract_step(ty: &Ty, index: u32) -> Option<(GepIndex, Ty)> {
    match ty {
        Ty::Struct { fields, .. } => fields.get(index as usize).map(|field| (GepIndex::Field(index), field.clone())),
        Ty::Array { elem, len } if u64::from(index) < *len => Some((GepIndex::ConstIndex(u64::from(index)), (**elem).clone())),
        _ => None,
    }
}

/// One `undef` value per pointee type, since replacements must carry
/// the promoted slot's type.
pub(crate) fn undef_value(func: &mut Function, ty: &Ty, cache: &mut Vec<(Ty, Value)>) -> Value {
    if let Some((_, value)) = cache.iter().find(|(cached, _)| cached == ty) {
        return *value;
    }
    let value = func.values.push(crate::ir::ValueData {
        ty: ty.clone(),
        def: Def::Const(Const::Undef),
    });
    cache.push((ty.clone(), value));
    value
}

/// Resolve replacement chains in place (`v2 -> v1`, `v1 -> x` becomes
/// `v2 -> x`) so one `remap_operands` sweep reaches final targets.
pub(crate) fn collapse_chains(map: &mut std::collections::HashMap<Value, Value>) {
    let keys: Vec<Value> = map.keys().copied().collect();
    for key in keys {
        let mut target = map[&key];
        let mut steps = 0;
        while target != key {
            match map.get(&target).copied() {
                Some(next) if next != target => {
                    target = next;
                    steps += 1;
                    if steps > map.len() {
                        break;
                    }
                }
                _ => break,
            }
        }
        map.insert(key, target);
    }
}
