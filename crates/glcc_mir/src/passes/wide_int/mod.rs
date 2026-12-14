//! Legalize arbitrary-width integers into limb operations.
//!
//! [`Ty::Int`] is native only up to [`MAX_SCALAR_INT_BITS`] (the widest
//! scalar Cranelift lowers). A `_BitInt(4096)` or any other wider
//! integer becomes a [`Ty::WideInt`]: an aggregate whose representation
//! is a little-endian sequence of [`LIMB_BITS`]-bit limbs. This module
//! rewrites every integer operation over such a type into scalar
//! operations over its limbs, so the rest of MIR (and the backend)
//! never has to know how wide the original integer was.
//!
//! Values of a wide type always carry canonical limbs: unused bits in
//! the last limb are zero. Signedness lives on the operation, exactly
//! as it does for [`Ty::Int`].
//!
//! Loads, stores, allocas, GEPs, calls, and block arguments need no
//! rewriting: a [`Ty::WideInt`] is an aggregate, so existing aggregate
//! plumbing copies it through memory with the same size and layout the
//! original integer had.

use std::collections::HashMap;

use crate::ir::{Block, Const, Def, Func, Function, IcmpPred, Inst, InstData, InstKind, Module, Terminator, Value, ValueData};
use crate::pass::ModulePass;
use crate::ty::{LIMB_BITS, MAX_SCALAR_INT_BITS, Signature, Ty};

/// Rewrite every integer field of `ty` wider than `max_bits` into a
/// [`Ty::WideInt`]. Recurses through pointers, arrays, and structs so
/// nested wide integers keep their byte layout.
pub fn legalize_ty(ty: &Ty, max_bits: u32) -> Ty {
    match ty {
        Ty::Int { bits } if *bits > max_bits => Ty::WideInt { bits: *bits },
        Ty::Ptr { pointee, bits } => Ty::Ptr {
            pointee: Box::new(legalize_ty(pointee, max_bits)),
            bits: *bits,
        },
        Ty::Array { elem, len } => Ty::Array {
            elem: Box::new(legalize_ty(elem, max_bits)),
            len: *len,
        },
        Ty::Struct { fields, offsets, size } => Ty::Struct {
            fields: fields.iter().map(|f| legalize_ty(f, max_bits)).collect(),
            offsets: offsets.clone(),
            size: *size,
        },
        other => other.clone(),
    }
}

fn legalize_sig(sig: &Signature, max_bits: u32) -> Signature {
    Signature {
        params: sig.params.iter().map(|ty| legalize_ty(ty, max_bits)).collect(),
        ret: legalize_ty(&sig.ret, max_bits),
        variadic: sig.variadic,
        sret: sig.sret,
    }
}

fn legalize_inst_types(kind: &mut InstKind, max_bits: u32) {
    match kind {
        InstKind::Alloca { pointee, .. } => *pointee = legalize_ty(pointee, max_bits),
        InstKind::CallIndirect { sig, .. } => *sig = legalize_sig(sig, max_bits),
        InstKind::InlineAsm { block } => {
            for operand in &mut block.operands {
                operand.ty = legalize_ty(&operand.ty, max_bits);
            }
        }
        _ => {}
    }
}

/// Whether the module still contains a scalar integer that needs
/// legalization, anywhere.
fn module_needs_legalizing(module: &Module, max_bits: u32) -> bool {
    fn ty_needs(ty: &Ty, max_bits: u32) -> bool {
        match ty {
            Ty::Int { bits } => *bits > max_bits,
            Ty::Ptr { pointee, .. } => ty_needs(pointee, max_bits),
            Ty::Array { elem, .. } => ty_needs(elem, max_bits),
            Ty::Struct { fields, .. } => fields.iter().any(|f| ty_needs(f, max_bits)),
            _ => false,
        }
    }
    module.globals.iter().any(|g| ty_needs(&g.ty, max_bits))
        || module
            .externs
            .iter()
            .any(|e| e.sig.params.iter().any(|t| ty_needs(t, max_bits)) || ty_needs(&e.sig.ret, max_bits))
        || module.funcs.iter().any(|f| {
            ty_needs(&f.sig.ret, max_bits)
                || f.sig.params.iter().any(|t| ty_needs(t, max_bits))
                || f.values.iter().any(|v| ty_needs(&v.ty, max_bits))
                || f.insts.iter().any(|inst| match &inst.kind {
                    InstKind::Alloca { pointee, .. } => ty_needs(pointee, max_bits),
                    InstKind::CallIndirect { sig, .. } => ty_needs(&sig.ret, max_bits) || sig.params.iter().any(|t| ty_needs(t, max_bits)),
                    InstKind::InlineAsm { block } => block.operands.iter().any(|o| ty_needs(&o.ty, max_bits)),
                    _ => false,
                })
        })
}

/// Rewrite all wide integer types in signatures, globals, and values.
/// Returns whether anything changed.
fn legalize_module_types(module: &mut Module, max_bits: u32) -> bool {
    let mut changed = false;
    for global in module.globals.iter_mut() {
        let ty = legalize_ty(&global.ty, max_bits);
        changed |= ty != global.ty;
        global.ty = ty;
    }
    for external in module.externs.iter_mut() {
        let sig = legalize_sig(&external.sig, max_bits);
        changed |= sig != external.sig;
        external.sig = sig;
    }
    for func in module.funcs.iter_mut() {
        let sig = legalize_sig(&func.sig, max_bits);
        changed |= sig != func.sig;
        func.sig = sig;
        if let Some(ret) = func.coroutine.take() {
            func.coroutine = Some(legalize_ty(&ret, max_bits));
        }
        for value in func.values.iter_mut() {
            let ty = legalize_ty(&value.ty, max_bits);
            changed |= ty != value.ty;
            value.ty = ty;
        }
        for inst in func.insts.iter_mut() {
            legalize_inst_types(&mut inst.kind, max_bits);
        }
        for block in func.blocks.iter_mut() {
            for param in &block.params {
                let ty = legalize_ty(&func.values[*param].ty, max_bits);
                changed |= ty != func.values[*param].ty;
                func.values[*param].ty = ty;
            }
        }
    }
    changed
}

/// Which unsigned division helper a call site needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum DivKind {
    Quotient,
    Remainder,
}

pub struct LegalizeWideInts {
    /// Integers wider than this lower to limb operations; narrower ones
    /// stay scalar. Targets that carry native 128-bit scalars (Cranelift)
    /// pass [`MAX_SCALAR_INT_BITS`]; the machine-code backend's 64-bit
    /// units pass [`LIMB_BITS`].
    max_bits: u32,
    helpers: HashMap<(u32, DivKind), Func>,
    float_helpers: HashMap<(u32, crate::ty::FloatKind, bool), Func>,
}

impl Default for LegalizeWideInts {
    fn default() -> Self {
        Self::new()
    }
}

impl LegalizeWideInts {
    pub fn new() -> Self {
        Self::with_max_scalar_bits(MAX_SCALAR_INT_BITS)
    }

    pub fn with_max_scalar_bits(max_bits: u32) -> Self {
        Self {
            max_bits,
            helpers: HashMap::new(),
            float_helpers: HashMap::new(),
        }
    }
}

impl ModulePass for LegalizeWideInts {
    fn name(&self) -> &'static str {
        "legalize-wide-ints"
    }

    fn run(&mut self, module: &mut Module) -> bool {
        if !module_needs_legalizing(module, self.max_bits) {
            return false;
        }
        legalize_module_types(module, self.max_bits);
        // Helpers are synthesized before rewriting so call sites can
        // refer to them without borrowing two functions at once.
        let mut needed: Vec<(u32, DivKind)> = Vec::new();
        for func in module.funcs.iter() {
            for inst in func.insts.iter() {
                match &inst.kind {
                    InstKind::Udiv(a, _) | InstKind::Sdiv(a, _) if wide_of(func, *a) => {
                        push_unique(&mut needed, (wide_bits(func, *a), DivKind::Quotient));
                    }
                    InstKind::Urem(a, _) | InstKind::Srem(a, _) if wide_of(func, *a) => {
                        push_unique(&mut needed, (wide_bits(func, *a), DivKind::Remainder));
                    }
                    _ => {}
                }
            }
        }
        for (bits, kind) in needed {
            self.ensure_helper(module, bits, kind);
        }
        // Integer-to-float conversions go through synthesized helpers
        // (one per width/kind/sign): the exact RNE extraction is a
        // few hundred limb instructions, and inlining it at every
        // call site produced function bodies the backends'
        // constant preparation and allocation handled poorly. The helper
        // body is the same float_from_limbs chain, compiled once.
        let mut needed_f: Vec<(u32, crate::ty::FloatKind, bool)> = Vec::new();
        for func in module.funcs.iter() {
            for inst in func.insts.iter() {
                let signed = match &inst.kind {
                    InstKind::SItoF(a) if wide_of(func, *a) => true,
                    InstKind::UItoF(a) if wide_of(func, *a) => false,
                    _ => continue,
                };
                let a = single_operand_of(&inst.kind);
                let kind = match &func.values[inst.result.expect("cast has a result")].ty {
                    Ty::Float(kind) => *kind,
                    _ => continue,
                };
                let key = (wide_bits(func, a), kind, signed);
                if !needed_f.contains(&key) {
                    needed_f.push(key);
                }
            }
        }
        for (bits, kind, signed) in needed_f {
            self.ensure_float_helper(module, bits, kind, signed);
        }
        for index in 0..module.funcs.len() {
            let func = &mut module.funcs[Func::from_usize(index)];
            legalize_function(func, &self.helpers, &self.float_helpers, self.max_bits);
        }
        true
    }
}

fn push_unique(list: &mut Vec<(u32, DivKind)>, item: (u32, DivKind)) {
    if !list.contains(&item) {
        list.push(item);
    }
}

fn wide_of(func: &Function, value: Value) -> bool {
    matches!(func.values[value].ty, Ty::WideInt { .. })
}

fn wide_bits(func: &Function, value: Value) -> u32 {
    match func.values[value].ty {
        Ty::WideInt { bits } => bits,
        ref other => panic!("expected a wide integer operand, found {other:?}"),
    }
}

fn wide_ty(bits: u32) -> Ty {
    Ty::WideInt { bits }
}

fn emit_value(func: &mut Function, block: Block, kind: InstKind, ty: Ty) -> Value {
    let id = Inst::from_usize(func.insts.len());
    let value = func.values.push(ValueData { ty, def: Def::Inst(id) });
    let inst = func.insts.push(InstData {
        block,
        kind,
        result: Some(value),
        loc: None,
    });
    func.blocks[block].insts.push(inst);
    value
}

fn emit_unit(func: &mut Function, block: Block, kind: InstKind) -> Inst {
    let inst = func.insts.push(InstData {
        block,
        kind,
        result: None,
        loc: None,
    });
    func.blocks[block].insts.push(inst);
    inst
}

/// Emit `kind` and make it the definition of `value`, preserving the
/// value id used by earlier code.
fn emit_as(func: &mut Function, block: Block, kind: InstKind, ty: Ty, value: Value) -> Value {
    let id = Inst::from_usize(func.insts.len());
    let inst = func.insts.push(InstData {
        block,
        kind,
        result: Some(value),
        loc: None,
    });
    func.values[value] = ValueData { ty, def: Def::Inst(id) };
    func.blocks[block].insts.push(inst);
    value
}

fn typed_const(func: &mut Function, ty: Ty, c: Const) -> Value {
    func.values.push(ValueData { ty, def: Def::Const(c) })
}

fn bool_const(func: &mut Function, value: bool) -> Value {
    typed_const(
        func,
        Ty::Bool,
        Const::Int {
            bits: 1,
            value: i128::from(value),
        },
    )
}

fn i64_const(func: &mut Function, value: i64) -> Value {
    func.push_const(Const::Int {
        bits: LIMB_BITS,
        value: i128::from(value),
    })
}

fn zext_i64(func: &mut Function, block: Block, value: Value) -> Value {
    match func.values[value].ty {
        Ty::Int { bits } if bits < LIMB_BITS => emit_value(func, block, InstKind::Zext(value), Ty::int(LIMB_BITS)),
        Ty::Bool => emit_value(func, block, InstKind::Zext(value), Ty::int(LIMB_BITS)),
        _ => value,
    }
}

fn to_i64_count(func: &mut Function, block: Block, value: Value) -> Value {
    match func.values[value].ty.clone() {
        Ty::Bool => emit_value(func, block, InstKind::Zext(value), Ty::int(LIMB_BITS)),
        Ty::Int { bits } if bits < LIMB_BITS => emit_value(func, block, InstKind::Zext(value), Ty::int(LIMB_BITS)),
        Ty::Int { bits } if bits == LIMB_BITS => value,
        Ty::Int { .. } => emit_value(func, block, InstKind::Trunc(value), Ty::int(LIMB_BITS)),
        Ty::WideInt { .. } => {
            let limbs = limbs_of(func, block, value);
            trunc_limb(func, block, limbs[0], Ty::int(LIMB_BITS))
        }
        _ => panic!("shift count is not an integer"),
    }
}

fn limb_ty_of(ty: &Ty, index: u32) -> Ty {
    ty.limb_ty(index)
}

fn trunc_limb(func: &mut Function, block: Block, value: Value, limb_ty: Ty) -> Value {
    if func.values[value].ty == limb_ty {
        return value;
    }
    emit_value(func, block, InstKind::Trunc(value), limb_ty)
}

/// Split a wide value into canonical 64-bit limbs. Constants are split
/// directly; anything else is read out of its aggregate slot by
/// `ExtractValue`.
fn limbs_of(func: &mut Function, block: Block, value: Value) -> Vec<Value> {
    let Ty::WideInt { bits } = func.values[value].ty else {
        panic!("limb split of a non-wide value {:?}", func.values[value].ty);
    };
    let count = bits.div_ceil(LIMB_BITS);
    if let Def::Const(c) = func.values[value].def.clone() {
        match c {
            Const::Int { value: n, .. } => {
                let raw = n as u128;
                return (0..count)
                    .map(|i| {
                        let limb = if i < 2 {
                            (raw >> (i * LIMB_BITS)) as u64
                        } else if n < 0 {
                            u64::MAX
                        } else {
                            0
                        };
                        i64_const(func, limb as i64)
                    })
                    .collect();
            }
            Const::Zero | Const::Undef => return (0..count).map(|_| i64_const(func, 0)).collect(),
            Const::Bytes(_) | Const::Null | Const::Float { .. } => {}
        }
    }
    let wide = wide_ty(bits);
    (0..count)
        .map(|i| {
            let limb = emit_value(func, block, InstKind::ExtractValue { agg: value, index: i }, limb_ty_of(&wide, i));
            zext_i64(func, block, limb)
        })
        .collect()
}

/// Assemble a wide value from canonical 64-bit limbs. The final insert
/// defines `result` when one is supplied.
fn build_wide(func: &mut Function, block: Block, bits: u32, limbs: &[Value], result: Option<Value>) -> Value {
    let ty = wide_ty(bits);
    assert_eq!(limbs.len() as u32, bits.div_ceil(LIMB_BITS), "limb count mismatch");
    let mut agg = typed_const(func, ty.clone(), Const::Undef);
    let last = limbs.len() - 1;
    for (index, &limb) in limbs.iter().enumerate() {
        let elem_ty = limb_ty_of(&ty, index as u32);
        let elem = trunc_limb(func, block, limb, elem_ty);
        let kind = InstKind::InsertValue { agg, elem, index: index as u32 };
        agg = if index == last {
            match result {
                Some(value) => emit_as(func, block, kind, ty.clone(), value),
                None => emit_value(func, block, kind, ty.clone()),
            }
        } else {
            emit_value(func, block, kind, ty.clone())
        };
    }
    agg
}

fn and_bool(func: &mut Function, block: Block, a: Value, b: Value) -> Value {
    emit_value(func, block, InstKind::And(a, b), Ty::Bool)
}

fn or_bool(func: &mut Function, block: Block, a: Value, b: Value) -> Value {
    emit_value(func, block, InstKind::Or(a, b), Ty::Bool)
}

fn bool_not(func: &mut Function, block: Block, a: Value) -> Value {
    let zero = bool_const(func, false);
    emit_value(
        func,
        block,
        InstKind::Icmp {
            pred: IcmpPred::Eq,
            lhs: a,
            rhs: zero,
        },
        Ty::Bool,
    )
}

fn icmp_i64(func: &mut Function, block: Block, pred: IcmpPred, a: Value, b: Value) -> Value {
    emit_value(func, block, InstKind::Icmp { pred, lhs: a, rhs: b }, Ty::Bool)
}

fn add_limbs(func: &mut Function, block: Block, a: &[Value], b: &[Value]) -> Vec<Value> {
    let mut out = Vec::with_capacity(a.len());
    let mut carry = bool_const(func, false);
    for (&x, &y) in a.iter().zip(b) {
        let t = emit_value(func, block, InstKind::Add(x, y), Ty::int(LIMB_BITS));
        let c1 = icmp_i64(func, block, IcmpPred::Ult, t, x);
        let carry64 = zext_i64(func, block, carry);
        let u = emit_value(func, block, InstKind::Add(t, carry64), Ty::int(LIMB_BITS));
        let c2 = icmp_i64(func, block, IcmpPred::Ult, u, carry64);
        carry = or_bool(func, block, c1, c2);
        out.push(u);
    }
    out
}

fn sub_limbs(func: &mut Function, block: Block, a: &[Value], b: &[Value]) -> Vec<Value> {
    let mut out = Vec::with_capacity(a.len());
    let mut borrow = bool_const(func, false);
    for (&x, &y) in a.iter().zip(b) {
        let t = emit_value(func, block, InstKind::Sub(x, y), Ty::int(LIMB_BITS));
        let b1 = icmp_i64(func, block, IcmpPred::Ult, x, y);
        let borrow64 = zext_i64(func, block, borrow);
        let u = emit_value(func, block, InstKind::Sub(t, borrow64), Ty::int(LIMB_BITS));
        let b2 = icmp_i64(func, block, IcmpPred::Ult, t, borrow64);
        borrow = or_bool(func, block, b1, b2);
        out.push(u);
    }
    out
}

fn bitwise_limbs(func: &mut Function, block: Block, a: &[Value], b: &[Value], op: fn(Value, Value) -> InstKind) -> Vec<Value> {
    a.iter().zip(b).map(|(&x, &y)| emit_value(func, block, op(x, y), Ty::int(LIMB_BITS))).collect()
}

fn mul_limbs(func: &mut Function, block: Block, a: &[Value], b: &[Value]) -> Vec<Value> {
    let n = a.len();
    let mut out = Vec::with_capacity(n);
    let mut carry = i64_const(func, 0);
    for k in 0..n {
        let mut cur = i64_const(func, 0);
        let first = k.saturating_sub(n - 1);
        for (&ai, &bj) in a[first..=k].iter().zip(b[..=(k - first)].iter().rev()) {
            // 64x64 -> 128 product as two 64-bit limbs, then the running
            // sum `cur + product + carry` with its carry-out.
            let product = emit_value(func, block, InstKind::Mul(ai, bj), Ty::int(LIMB_BITS));
            let product_hi = emit_value(func, block, InstKind::Umulh(ai, bj), Ty::int(LIMB_BITS));
            let t = emit_value(func, block, InstKind::Add(product, cur), Ty::int(LIMB_BITS));
            let t_carry = icmp_i64(func, block, IcmpPred::Ult, t, product);
            let t_hi = zext_i64(func, block, t_carry);
            let t_hi = emit_value(func, block, InstKind::Add(product_hi, t_hi), Ty::int(LIMB_BITS));
            let u = emit_value(func, block, InstKind::Add(t, carry), Ty::int(LIMB_BITS));
            let u_carry = icmp_i64(func, block, IcmpPred::Ult, u, t);
            let u_hi = zext_i64(func, block, u_carry);
            cur = u;
            carry = emit_value(func, block, InstKind::Add(t_hi, u_hi), Ty::int(LIMB_BITS));
        }
        out.push(cur);
    }
    out
}

fn negate_limbs(func: &mut Function, block: Block, a: &[Value]) -> Vec<Value> {
    let zeros: Vec<Value> = (0..a.len()).map(|_| i64_const(func, 0)).collect();
    sub_limbs(func, block, &zeros, a)
}

fn not_limbs(func: &mut Function, block: Block, a: &[Value]) -> Vec<Value> {
    a.iter()
        .map(|&x| {
            let ones = i64_const(func, -1);
            emit_value(func, block, InstKind::Xor(x, ones), Ty::int(LIMB_BITS))
        })
        .collect()
}

fn select_limbs(func: &mut Function, block: Block, cond: Value, a: &[Value], b: &[Value]) -> Vec<Value> {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| emit_value(func, block, InstKind::Select { cond, then_val: x, else_val: y }, Ty::int(LIMB_BITS)))
        .collect()
}

fn select_i64(func: &mut Function, block: Block, cond: Value, a: Value, b: Value) -> Value {
    emit_value(func, block, InstKind::Select { cond, then_val: a, else_val: b }, Ty::int(LIMB_BITS))
}

fn top_limb_bits(bits: u32) -> u32 {
    let rem = bits % LIMB_BITS;
    if rem == 0 { LIMB_BITS } else { rem }
}

fn sign_bit(func: &mut Function, block: Block, limbs: &[Value], bits: u32) -> Value {
    let top = *limbs.last().expect("wide value has limbs");
    let shift = i64_const(func, i64::from(top_limb_bits(bits) - 1));
    let shifted = emit_value(func, block, InstKind::LShr(top, shift), Ty::int(LIMB_BITS));
    let one = i64_const(func, 1);
    emit_value(func, block, InstKind::And(shifted, one), Ty::int(LIMB_BITS))
}

fn sign_mask(func: &mut Function, block: Block, limbs: &[Value], bits: u32) -> Value {
    let bit = sign_bit(func, block, limbs, bits);
    let zero = i64_const(func, 0);
    emit_value(func, block, InstKind::Sub(zero, bit), Ty::int(LIMB_BITS))
}

/// Unsigned comparison of canonical limbs. Returns `(lt, eq)`.
fn compare_limbs(func: &mut Function, block: Block, a: &[Value], b: &[Value]) -> (Value, Value) {
    let mut lt = bool_const(func, false);
    let mut eq = bool_const(func, true);
    for (&x, &y) in a.iter().zip(b).rev() {
        let x_lt = icmp_i64(func, block, IcmpPred::Ult, x, y);
        let x_eq = icmp_i64(func, block, IcmpPred::Eq, x, y);
        let lt_here = and_bool(func, block, eq, x_lt);
        lt = or_bool(func, block, lt, lt_here);
        eq = and_bool(func, block, eq, x_eq);
    }
    (lt, eq)
}

fn eval_icmp_limbs(func: &mut Function, block: Block, pred: IcmpPred, a: &[Value], b: &[Value], bits: u32) -> Value {
    let signed = matches!(pred, IcmpPred::Slt | IcmpPred::Sle | IcmpPred::Sgt | IcmpPred::Sge);
    let mut a = a.to_vec();
    let mut b = b.to_vec();
    if signed {
        let flip = 1i64 << (top_limb_bits(bits) - 1);
        let flip = i64_const(func, flip);
        let last = a.len() - 1;
        a[last] = emit_value(func, block, InstKind::Xor(a[last], flip), Ty::int(LIMB_BITS));
        b[last] = emit_value(func, block, InstKind::Xor(b[last], flip), Ty::int(LIMB_BITS));
    }
    let (lt, eq) = compare_limbs(func, block, &a, &b);
    match pred {
        IcmpPred::Eq => eq,
        IcmpPred::Ne => bool_not(func, block, eq),
        IcmpPred::Ult | IcmpPred::Slt => lt,
        IcmpPred::Ule | IcmpPred::Sle => or_bool(func, block, lt, eq),
        IcmpPred::Ugt | IcmpPred::Sgt => {
            let le = or_bool(func, block, lt, eq);
            bool_not(func, block, le)
        }
        IcmpPred::Uge | IcmpPred::Sge => bool_not(func, block, lt),
    }
}

fn shift_limbs(func: &mut Function, block: Block, a: &[Value], count: Value, bits: u32, kind: ShiftKind) -> Vec<Value> {
    let n = a.len();
    let count = to_i64_count(func, block, count);
    let six = i64_const(func, i64::from(LIMB_BITS.trailing_zeros()));
    let limb_shift = emit_value(func, block, InstKind::LShr(count, six), Ty::int(LIMB_BITS));
    let mask = i64_const(func, i64::from(LIMB_BITS - 1));
    let bit_shift = emit_value(func, block, InstKind::And(count, mask), Ty::int(LIMB_BITS));
    let ext = |func: &mut Function, index: usize, sign: Option<Value>| -> Value {
        if index < n {
            a[index]
        } else {
            match sign {
                Some(mask) => mask,
                None => i64_const(func, 0),
            }
        }
    };
    let sign = matches!(kind, ShiftKind::AShr).then(|| sign_mask(func, block, a, bits));
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut value = if matches!(kind, ShiftKind::AShr) {
            sign.expect("ashr has a sign mask")
        } else {
            i64_const(func, 0)
        };
        // A left shift pulls source limb `i - limb_shift`; a right shift
        // pulls `i + limb_shift`, so the two scan opposite directions.
        let sources: Box<dyn Iterator<Item = usize>> = match kind {
            ShiftKind::Shl => Box::new((0..=i).rev()),
            ShiftKind::LShr | ShiftKind::AShr => Box::new(i..n),
        };
        for j in sources {
            let source = match kind {
                ShiftKind::Shl => {
                    let lo = if j == 0 { i64_const(func, 0) } else { ext(func, j - 1, None) };
                    let hi = ext(func, j, None);
                    pair_shift(func, block, lo, hi, bit_shift, true)
                }
                ShiftKind::LShr | ShiftKind::AShr => {
                    let lo = ext(func, j, sign);
                    let hi = ext(func, j + 1, sign);
                    pair_shift(func, block, lo, hi, bit_shift, false)
                }
            };
            let distance = j.abs_diff(i) as i64;
            let distance = i64_const(func, distance);
            let matches = icmp_i64(func, block, IcmpPred::Eq, limb_shift, distance);
            value = select_i64(func, block, matches, source, value);
        }
        out.push(value);
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ShiftKind {
    Shl,
    LShr,
    AShr,
}

/// Shift the 128-bit pair `lo | hi << 64` by `0..63` and return the
/// selected 64-bit half.
fn pair_shift(func: &mut Function, block: Block, lo: Value, hi: Value, shift: Value, left: bool) -> Value {
    let i64_ty = Ty::int(LIMB_BITS);
    // A left shift returns the high half, `(hi << s) | (lo >> (64 - s))`;
    // a right shift returns the low half, `(lo >> s) | (hi << (64 - s))`.
    // The crossing term is written as `(lo >> 1) >> (63 - s)` (or
    // `(hi << (63 - s)) << 1`) so no shift count reaches 64: at `s == 0`
    // the extra step discards the whole crossing half instead of the
    // hardware masking 64 down to zero and OR-ing the operand back in.
    let one = i64_const(func, 1);
    let sixty_three = i64_const(func, i64::from(LIMB_BITS - 1));
    let crossing = emit_value(func, block, InstKind::Sub(sixty_three, shift), i64_ty.clone());
    if left {
        let hi_shifted = emit_value(func, block, InstKind::Shl(hi, shift), i64_ty.clone());
        let lo_high = emit_value(func, block, InstKind::LShr(lo, one), i64_ty.clone());
        let lo_shifted = emit_value(func, block, InstKind::LShr(lo_high, crossing), i64_ty.clone());
        emit_value(func, block, InstKind::Or(hi_shifted, lo_shifted), i64_ty)
    } else {
        let lo_shifted = emit_value(func, block, InstKind::LShr(lo, shift), i64_ty.clone());
        let hi_low = emit_value(func, block, InstKind::Shl(hi, crossing), i64_ty.clone());
        let hi_shifted = emit_value(func, block, InstKind::Shl(hi_low, one), i64_ty.clone());
        emit_value(func, block, InstKind::Or(lo_shifted, hi_shifted), i64_ty)
    }
}

/// Extend a scalar or wide integer into canonical 64-bit limbs, filling
/// with the sign bit for `sext` and zero otherwise.
fn extend_to_limbs(func: &mut Function, block: Block, value: Value, target_bits: u32, sext: bool) -> Vec<Value> {
    let target_count = target_bits.div_ceil(LIMB_BITS);
    let source_ty = func.values[value].ty.clone();
    let (mut limbs, source_bits) = match source_ty {
        Ty::WideInt { bits } => (limbs_of(func, block, value), bits),
        Ty::Bool => {
            let v = zext_i64(func, block, value);
            (vec![v], 1)
        }
        Ty::Int { bits } if bits <= LIMB_BITS => {
            let v = if bits < LIMB_BITS {
                let kind = if sext { InstKind::Sext(value) } else { InstKind::Zext(value) };
                emit_value(func, block, kind, Ty::int(LIMB_BITS))
            } else {
                value
            };
            (vec![v], bits)
        }
        // Wider than one limb but still scalar (i128 as built by the
        // native backend's front end): split out both halves so the sign
        // fill reads the source's real sign bit, not bit 63 of the low
        // half.
        Ty::Int { bits } => {
            let lo = emit_value(func, block, InstKind::Trunc(value), Ty::int(LIMB_BITS));
            let sixty_four = i64_const(func, i64::from(LIMB_BITS));
            let high = emit_value(func, block, InstKind::LShr(value, sixty_four), Ty::int(bits));
            let hi = emit_value(func, block, InstKind::Trunc(high), Ty::int(LIMB_BITS));
            (vec![lo, hi], bits)
        }
        other => panic!("cannot extend {other:?} to a wide integer"),
    };
    let fill = if sext { sign_mask(func, block, &limbs, source_bits) } else { i64_const(func, 0) };
    while limbs.len() < target_count as usize {
        limbs.push(fill);
    }
    limbs.truncate(target_count as usize);
    limbs
}

/// Low `target_bits` of a wide value as a scalar. Scalars reach at most
/// one limb, so this is always limb 0 truncated.
fn trunc_wide_to_scalar(func: &mut Function, block: Block, limbs: &[Value], _source_bits: u32, target_bits: u32) -> Value {
    assert!(target_bits <= LIMB_BITS);
    trunc_limb(func, block, limbs[0], Ty::int(target_bits))
}

fn udiv_limbs(func: &mut Function, block: Block, a: &[Value], b: &[Value], bits: u32, kind: DivKind, helpers: &HashMap<(u32, DivKind), Func>) -> Vec<Value> {
    let helper = helpers[&(bits, kind)];
    let a = build_wide(func, block, bits, a, None);
    let b = build_wide(func, block, bits, b, None);
    let out = emit_value(
        func,
        block,
        InstKind::Call {
            callee: helper,
            args: [a, b].into_iter().collect(),
        },
        wide_ty(bits),
    );
    limbs_of(func, block, out)
}

fn sdiv_limbs(func: &mut Function, block: Block, a: &[Value], b: &[Value], bits: u32, remainder: bool, kind: DivKind, helpers: &HashMap<(u32, DivKind), Func>) -> Vec<Value> {
    let a_neg = sign_bit(func, block, a, bits);
    let b_neg = sign_bit(func, block, b, bits);
    let zero = i64_const(func, 0);
    let a_neg_bool = icmp_i64(func, block, IcmpPred::Ne, a_neg, zero);
    let b_neg_bool = icmp_i64(func, block, IcmpPred::Ne, b_neg, zero);
    let neg_a = negate_limbs(func, block, a);
    let neg_b = negate_limbs(func, block, b);
    let ua = select_limbs(func, block, a_neg_bool, &neg_a, a);
    let ub = select_limbs(func, block, b_neg_bool, &neg_b, b);
    let quotient = udiv_limbs(func, block, &ua, &ub, bits, kind, helpers);
    let negate_result = if remainder {
        a_neg_bool
    } else {
        emit_value(func, block, InstKind::Xor(a_neg_bool, b_neg_bool), Ty::Bool)
    };
    let neg_quotient = negate_limbs(func, block, &quotient);
    select_limbs(func, block, negate_result, &neg_quotient, &quotient)
}

/// Number of significant bits in one limb (0 for zero), by a
/// branchless descending-shift scan. The scan leaves the top set
/// bit in `x` (0 or 1), which the final add counts.
fn limb_bitlen(func: &mut Function, block: Block, v: Value) -> Value {
    let mut result = i64_const(func, 0);
    let mut x = v;
    for shift in [32, 16, 8, 4, 2, 1] {
        let shifted = shr_imm(func, block, x, shift);
        let zero = i64_const(func, 0);
        let cond = icmp_i64(func, block, IcmpPred::Ne, shifted, zero);
        let step = i64_const(func, shift);
        let cand = emit_value(func, block, InstKind::Add(result, step), Ty::int(LIMB_BITS));
        result = select_i64(func, block, cond, cand, result);
        x = select_i64(func, block, cond, shifted, x);
    }
    emit_value(func, block, InstKind::Add(result, x), Ty::int(LIMB_BITS))
}

/// `2^e` in `kind`'s encoding, saturating to infinity past the
/// largest finite exponent (a scaling factor that large only occurs
/// when the scaled value overflows anyway).
fn pow2_const(kind: crate::ty::FloatKind, e: i32) -> Const {
    use crate::ty::FloatKind;
    let bits: u128 = match kind {
        FloatKind::F16 => unreachable!("float16 is legalized before wide integers"),
        FloatKind::F32 => {
            let f = e + 127;
            if f < 0 {
                0
            } else if f >= 255 {
                0x7f80_0000
            } else {
                (f as u128) << 23
            }
        }
        FloatKind::F64 => {
            let f = e + 1023;
            if f < 0 {
                0
            } else if f >= 2047 {
                0x7ff0_0000_0000_0000
            } else {
                (f as u128) << 52
            }
        }
        FloatKind::F80 => {
            let f = e + 16383;
            if f < 0 {
                0
            } else if f >= 32767 {
                (1u128 << 63) | (0x7fffu128 << 64)
            } else {
                (1u128 << 63) | ((f as u128) << 64)
            }
        }
        FloatKind::F128 => {
            let f = e + 16383;
            if f < 0 {
                0
            } else if f >= 32767 {
                0x7fffu128 << 112
            } else {
                (f as u128) << 112
            }
        }
    };
    Const::Float { kind, bits }
}

/// Convert wide limbs to a float with one round-to-nearest-even.
///
/// The magnitude's top mantissa bits are extracted with the wide
/// shift, the discarded low bits form the round and sticky bits, and
/// the (at most M+1-bit) mantissa is converted exactly limb by limb
/// (top-down Horner: every partial sum is representable) and scaled
/// by a power of two built by squaring. One rounding total, in
/// integer space; accumulating in the destination float (the old
/// F64 limb sum) rounded at every limb and again on widening.
fn float_from_limbs(func: &mut Function, block: Block, limbs: &[Value], bits: u32, result_ty: Ty, signed: bool, scalar128: bool) -> Value {
    let kind = match result_ty {
        Ty::Float(kind) => kind,
        ref other => panic!("integer-to-float result is {other:?}"),
    };
    let mantissa_bits: i64 = match kind {
        crate::ty::FloatKind::F16 => unreachable!("float16 is legalized before wide integers"),
        crate::ty::FloatKind::F32 => 24,
        crate::ty::FloatKind::F64 => 53,
        crate::ty::FloatKind::F80 => 64,
        crate::ty::FloatKind::F128 => 113,
    };
    let zero = i64_const(func, 0);
    let one = i64_const(func, 1);
    // A negative value is converted through its magnitude, so the
    // limbs never have to be interpreted modulo 2^bits in float space.
    let (limbs, negative) = if signed {
        let sign = sign_bit(func, block, limbs, bits);
        let negative = icmp_i64(func, block, IcmpPred::Ne, sign, zero);
        let negated = negate_limbs(func, block, limbs);
        (select_limbs(func, block, negative, &negated, limbs), Some(negative))
    } else {
        (limbs.to_vec(), None)
    };
    let nonzero = limbs.iter().fold(bool_const(func, false), |acc, &limb| {
        let nz = icmp_i64(func, block, IcmpPred::Ne, limb, zero);
        or_bool(func, block, acc, nz)
    });
    // Highest set bit position p (0 for zero), by descending scan.
    // A limb's top bit sits at i*64 + bitlen - 1; the -1 folds into
    // the base (only consulted when the limb is nonzero).
    let mut p = zero;
    let mut found = bool_const(func, false);
    for (i, &limb) in limbs.iter().enumerate().rev() {
        let bl = limb_bitlen(func, block, limb);
        let base = i64_const(func, (i as i64) * i64::from(LIMB_BITS) - 1);
        let cand = emit_value(func, block, InstKind::Add(bl, base), Ty::int(LIMB_BITS));
        let has = icmp_i64(func, block, IcmpPred::Ne, bl, zero);
        let not_found = bool_not(func, block, found);
        let use_it = and_bool(func, block, not_found, has);
        // Arithmetic select: p += use * (cand - p). A MIR Select on
        // this And-chain condition reached the backend's plain-bool
        // test path, which no fused compare covers.
        let use01 = zext_i64(func, block, use_it);
        let diff = emit_value(func, block, InstKind::Sub(cand, p), Ty::int(LIMB_BITS));
        let delta = emit_value(func, block, InstKind::Mul(use01, diff), Ty::int(LIMB_BITS));
        p = emit_value(func, block, InstKind::Add(p, delta), Ty::int(LIMB_BITS));
        found = or_bool(func, block, found, use_it);
    }
    // s = max(p + 1 - M, 0): bits to discard for an M-bit mantissa.
    let p1 = emit_value(func, block, InstKind::Add(p, one), Ty::int(LIMB_BITS));
    let m_const = i64_const(func, mantissa_bits);
    let over = emit_value(func, block, InstKind::Sub(p1, m_const), Ty::int(LIMB_BITS));
    let s_pos = icmp_i64(func, block, IcmpPred::Slt, zero, over);
    let s_mask_i = zext_i64(func, block, s_pos);
    let s_mask = emit_value(func, block, InstKind::Neg(s_mask_i), Ty::int(LIMB_BITS));
    let s = emit_value(func, block, InstKind::And(over, s_mask), Ty::int(LIMB_BITS));
    let t_limbs = shift_limbs(func, block, &limbs, s, bits, ShiftKind::LShr);
    // Round and sticky bits: bit s-1 of the magnitude, and any below.
    let s_gt1 = icmp_i64(func, block, IcmpPred::Slt, one, s);
    let s_minus1 = emit_value(func, block, InstKind::Sub(s, one), Ty::int(LIMB_BITS));
    let s1 = select_i64(func, block, s_pos, s_minus1, zero);
    let shifted = shift_limbs(func, block, &limbs, s1, bits, ShiftKind::LShr);
    let round_limb = and_imm(func, block, shifted[0], 1);
    let round_bit = icmp_i64(func, block, IcmpPred::Ne, round_limb, zero);
    let back = shift_limbs(func, block, &shifted, s1, bits, ShiftKind::Shl);
    let sticky_any = limbs.iter().zip(back.iter()).fold(bool_const(func, false), |acc, (&a, &b)| {
        let diff = emit_value(func, block, InstKind::Xor(a, b), Ty::int(LIMB_BITS));
        let nz = icmp_i64(func, block, IcmpPred::Ne, diff, zero);
        or_bool(func, block, acc, nz)
    });
    let sticky = and_bool(func, block, s_gt1, sticky_any);
    let t_limb = and_imm(func, block, t_limbs[0], 1);
    let t_odd = icmp_i64(func, block, IcmpPred::Ne, t_limb, zero);
    let sticky_or_odd = or_bool(func, block, sticky, t_odd);
    let round_and = and_bool(func, block, round_bit, sticky_or_odd);
    let round_up = and_bool(func, block, s_pos, round_and);
    let inc = zext_i64(func, block, round_up);
    let mut inc_limbs = vec![inc];
    inc_limbs.resize(limbs.len(), zero);
    let t_limbs = add_limbs(func, block, &t_limbs, &inc_limbs);
    // Exact conversion of the (M+1)-bit mantissa, top limb first.
    // Every partial sum is the mantissa with its low limbs cleared,
    // whose significant span fits the destination mantissa, and each
    // limb piece is narrower than the destination precision at its
    // position (a nonzero limb i exists only when 64i < M+1), so the
    // multiply-by-2^64/add chain never rounds.
    let mut acc = typed_const(func, result_ty.clone(), Const::Float { kind, bits: 0 });
    let two64 = typed_const(func, result_ty.clone(), pow2_const(kind, 64));
    for (idx, &limb) in t_limbs.iter().enumerate().rev() {
        if idx + 1 != t_limbs.len() {
            acc = emit_value(func, block, InstKind::FMul(acc, two64), result_ty.clone());
        }
        let piece = emit_value(func, block, InstKind::UItoF(limb), result_ty.clone());
        acc = emit_value(func, block, InstKind::FAdd(acc, piece), result_ty.clone());
    }
    // Scale by 2^s, constructed directly in the destination
    // encoding: the exponent field is s+bias (clamped to the all-ones
    // field, which is infinity with a zero mantissa — the correct
    // overflow result for a conversion), the mantissa is 1.0's. No
    // float Select chain: a wide-float select's cmov pair depends on
    // flags surviving spills, and a 0/1 select chain needs none.
    let (bias, max_field): (i64, i64) = match kind {
        crate::ty::FloatKind::F16 => unreachable!("float16 is legalized before wide integers"),
        crate::ty::FloatKind::F32 => (127, 255),
        crate::ty::FloatKind::F64 => (1023, 2047),
        crate::ty::FloatKind::F80 | crate::ty::FloatKind::F128 => (16383, 32767),
    };
    let bias_const = i64_const(func, bias);
    let exp_val = emit_value(func, block, InstKind::Add(s, bias_const), Ty::int(LIMB_BITS));
    let max_const = i64_const(func, max_field);
    let over_max = icmp_i64(func, block, IcmpPred::Sgt, exp_val, max_const);
    let exp_field = select_i64(func, block, over_max, max_const, exp_val);
    let scale = match kind {
        crate::ty::FloatKind::F32 => {
            let e32 = emit_value(func, block, InstKind::Trunc(exp_field), Ty::int(32));
            let sh = typed_const(func, Ty::int(32), Const::Int { bits: 32, value: 23 });
            let bits32 = emit_value(func, block, InstKind::Shl(e32, sh), Ty::int(32));
            emit_value(func, block, InstKind::Bitcast(bits32), result_ty.clone())
        }
        crate::ty::FloatKind::F64 => {
            let bits64 = shr_imm(func, block, exp_field, 0);
            let sh = i64_const(func, 52);
            let bits64 = emit_value(func, block, InstKind::Shl(bits64, sh), Ty::int(LIMB_BITS));
            emit_value(func, block, InstKind::Bitcast(bits64), result_ty.clone())
        }
        crate::ty::FloatKind::F80 => {
            if scalar128 {
                // Scalar-i128 construction for backends that carry
                // i128 natively (Cranelift bitcasts cannot read
                // aggregate values): exponent field at bits 64..79.
                let e128 = emit_value(func, block, InstKind::Zext(exp_field), Ty::int(128));
                let sh = i128_const(func, 64);
                let shifted = emit_value(func, block, InstKind::Shl(e128, sh), Ty::int(128));
                let mant = i128_const(func, 1 << 63);
                let bits = emit_value(func, block, InstKind::Or(shifted, mant), Ty::int(128));
                emit_value(func, block, InstKind::Bitcast(bits), result_ty.clone())
            } else {
                let mant_lo = i64_const(func, i64::MIN);
                let wide = build_wide(func, block, 128, &[mant_lo, exp_field], None);
                emit_value(func, block, InstKind::Bitcast(wide), result_ty.clone())
            }
        }
        crate::ty::FloatKind::F128 => {
            if scalar128 {
                let e128 = emit_value(func, block, InstKind::Zext(exp_field), Ty::int(128));
                let sh = i128_const(func, 112);
                let bits = emit_value(func, block, InstKind::Shl(e128, sh), Ty::int(128));
                emit_value(func, block, InstKind::Bitcast(bits), result_ty.clone())
            } else {
                let hi = shr_imm(func, block, exp_field, 0);
                let sh = i64_const(func, 48);
                let hi = emit_value(func, block, InstKind::Shl(hi, sh), Ty::int(LIMB_BITS));
                let zero_lo = i64_const(func, 0);
                let wide = build_wide(func, block, 128, &[zero_lo, hi], None);
                emit_value(func, block, InstKind::Bitcast(wide), result_ty.clone())
            }
        }
        crate::ty::FloatKind::F16 => unreachable!("float16 is legalized before wide integers"),
    };
    acc = emit_value(func, block, InstKind::FMul(acc, scale), result_ty.clone());
    match negative {
        None => acc,
        Some(negative) => {
            // Sign by multiplying by a constructed -1.0/+1.0 factor:
            // the sign bit is XORed into the factor's encoding (the
            // same limb arithmetic as the scale above), gated by the
            // magnitude being nonzero so a signed zero stays +0.0.
            let (limb_idx, sign_bit): (usize, i64) = match kind {
                crate::ty::FloatKind::F32 => (0, 1 << 31),
                crate::ty::FloatKind::F64 => (0, i64::MIN),
                crate::ty::FloatKind::F80 => (1, 1 << 15),
                crate::ty::FloatKind::F128 => (1, i64::MIN),
                crate::ty::FloatKind::F16 => unreachable!("float16 is legalized before wide integers"),
            };
            let apply_sign = and_bool(func, block, negative, nonzero);
            let apply01 = zext_i64(func, block, apply_sign);
            let neg_mask = emit_value(func, block, InstKind::Neg(apply01), Ty::int(LIMB_BITS));
            let xor_bit = and_imm(func, block, neg_mask, sign_bit);
            let factor = match kind {
                crate::ty::FloatKind::F32 => {
                    let base = typed_const(func, Ty::int(32), Const::Int { bits: 32, value: 127 << 23 });
                    let base64 = emit_value(func, block, InstKind::Zext(base), Ty::int(LIMB_BITS));
                    let xored = emit_value(func, block, InstKind::Xor(base64, xor_bit), Ty::int(LIMB_BITS));
                    let back = emit_value(func, block, InstKind::Trunc(xored), Ty::int(32));
                    emit_value(func, block, InstKind::Bitcast(back), result_ty.clone())
                }
                crate::ty::FloatKind::F64 => {
                    let base = i64_const(func, 1023 << 52);
                    let xored = emit_value(func, block, InstKind::Xor(base, xor_bit), Ty::int(LIMB_BITS));
                    emit_value(func, block, InstKind::Bitcast(xored), result_ty.clone())
                }
                crate::ty::FloatKind::F80 => {
                    if scalar128 {
                        let a128 = emit_value(func, block, InstKind::Zext(apply01), Ty::int(128));
                        let nmask = emit_value(func, block, InstKind::Neg(a128), Ty::int(128));
                        let sbit = i128_const(func, 1 << 79);
                        let xbit = emit_value(func, block, InstKind::And(nmask, sbit), Ty::int(128));
                        let base = i128_const(func, (16383i128 << 64) | (1 << 63));
                        let bits = emit_value(func, block, InstKind::Xor(base, xbit), Ty::int(128));
                        emit_value(func, block, InstKind::Bitcast(bits), result_ty.clone())
                    } else {
                        let mant = i64_const(func, i64::MIN);
                        let exp = i64_const(func, 16383);
                        let hi = emit_value(func, block, InstKind::Xor(exp, xor_bit), Ty::int(LIMB_BITS));
                        let wide = build_wide(func, block, 128, &[mant, hi], None);
                        emit_value(func, block, InstKind::Bitcast(wide), result_ty.clone())
                    }
                }
                crate::ty::FloatKind::F128 => {
                    if scalar128 {
                        let a128 = emit_value(func, block, InstKind::Zext(apply01), Ty::int(128));
                        let nmask = emit_value(func, block, InstKind::Neg(a128), Ty::int(128));
                        let sbit = i128_const(func, i128::MIN);
                        let xbit = emit_value(func, block, InstKind::And(nmask, sbit), Ty::int(128));
                        let base = i128_const(func, ((16383u128) << 112) as i128);
                        let bits = emit_value(func, block, InstKind::Xor(base, xbit), Ty::int(128));
                        emit_value(func, block, InstKind::Bitcast(bits), result_ty.clone())
                    } else {
                        let zero_lo = i64_const(func, 0);
                        let exp = i64_const(func, 16383 << 48);
                        let hi = emit_value(func, block, InstKind::Xor(exp, xor_bit), Ty::int(LIMB_BITS));
                        let wide = build_wide(func, block, 128, &[zero_lo, hi], None);
                        emit_value(func, block, InstKind::Bitcast(wide), result_ty.clone())
                    }
                }
                crate::ty::FloatKind::F16 => unreachable!("float16 is legalized before wide integers"),
            };
            let _ = limb_idx;
            emit_value(func, block, InstKind::FMul(acc, factor), result_ty.clone())
        }
    }
}

/// Truncate a float to a wide integer's limbs.
///
/// Every source kind is split into its integer mantissa and binary
/// exponent here and the mantissa is shifted into place with the wide
/// integer shift: the 80- and 128-bit sources bitcast to a 128-bit
/// wide value and read back as two limbs, so no backend ever sees a
/// scalar `i128` conversion or shift. The decomposition is exact for
/// every finite value (subnormals included: a zero exponent field
/// uses effective exponent 1 with no implicit bit, which is the
/// subnormal scaling for all four formats, and the x87 pseudo-
/// denormal reading for F80). Out-of-range and NaN inputs are
/// undefined behavior in C; the shifts simply wrap modulo the target
/// width there, as the old scalar-`i128` path wrapped through its
/// extension.
fn shr_imm(func: &mut Function, block: Block, v: Value, amt: i64) -> Value {
    let c = i64_const(func, amt);
    emit_value(func, block, InstKind::LShr(v, c), Ty::int(LIMB_BITS))
}

fn and_imm(func: &mut Function, block: Block, v: Value, mask: i64) -> Value {
    let c = i64_const(func, mask);
    emit_value(func, block, InstKind::And(v, c), Ty::int(LIMB_BITS))
}

fn or_imm(func: &mut Function, block: Block, v: Value, mask: i64) -> Value {
    let c = i64_const(func, mask);
    emit_value(func, block, InstKind::Or(v, c), Ty::int(LIMB_BITS))
}

fn sub_imm(func: &mut Function, block: Block, v: Value, amt: i64) -> Value {
    let c = i64_const(func, amt);
    emit_value(func, block, InstKind::Sub(v, c), Ty::int(LIMB_BITS))
}

fn i128_const(func: &mut Function, value: i128) -> Value {
    typed_const(func, Ty::int(128), Const::Int { bits: 128, value })
}

fn limbs_from_float(func: &mut Function, block: Block, value: Value, target_bits: u32, signed: bool, scalar128: bool) -> Vec<Value> {
    let kind = match func.values[value].ty {
        Ty::Float(kind) => kind,
        ref other => panic!("float-to-integer source is {other:?}"),
    };
    // Backends with native scalar i128 (Cranelift) convert through
    // the scalar path: their bitcast cannot produce an aggregate
    // result. The limb decomposition below is for 64-bit backends,
    // whose selectors cannot shift a scalar i128 either.
    if scalar128 && matches!(kind, crate::ty::FloatKind::F80 | crate::ty::FloatKind::F128) {
        let scalar_ty = Ty::int(MAX_SCALAR_INT_BITS);
        let conv = if signed { InstKind::SFtoI(value) } else { InstKind::UFtoI(value) };
        let scalar = emit_value(func, block, conv, scalar_ty);
        return extend_to_limbs(func, block, scalar, target_bits, signed);
    }
    let zero = i64_const(func, 0);
    let one = i64_const(func, 1);
    // (sign bit, exponent field, mantissa limbs with the implicit bit
    // applied for normals, exponent bias including the fraction
    // width). For F80 the explicit integer bit is already mantissa
    // bit 63, subnormals included, so no implicit select applies.
    let (sign, exp_field, mantissa_limbs, bias) = match kind {
        crate::ty::FloatKind::F16 => unreachable!("float16 is legalized before wide integers"),
        crate::ty::FloatKind::F32 => {
            let raw32 = emit_value(func, block, InstKind::Bitcast(value), Ty::int(32));
            let raw = emit_value(func, block, InstKind::Zext(raw32), Ty::int(LIMB_BITS));
            let shifted = shr_imm(func, block, raw, 31);
            let sign = emit_value(func, block, InstKind::And(shifted, one), Ty::int(LIMB_BITS));
            let shifted = shr_imm(func, block, raw, 23);
            let exp_field = and_imm(func, block, shifted, 0xff);
            let fraction = and_imm(func, block, raw, (1 << 23) - 1);
            let normal = icmp_i64(func, block, IcmpPred::Ne, exp_field, zero);
            let implicit = i64_const(func, 1 << 23);
            let with_implicit = emit_value(func, block, InstKind::Or(fraction, implicit), Ty::int(LIMB_BITS));
            let mantissa = select_i64(func, block, normal, with_implicit, fraction);
            (sign, exp_field, vec![mantissa], 127 + 23)
        }
        crate::ty::FloatKind::F64 => {
            let raw = emit_value(func, block, InstKind::Bitcast(value), Ty::int(LIMB_BITS));
            let shifted = shr_imm(func, block, raw, 63);
            let sign = emit_value(func, block, InstKind::And(shifted, one), Ty::int(LIMB_BITS));
            let shifted = shr_imm(func, block, raw, 52);
            let exp_field = and_imm(func, block, shifted, 0x7ff);
            let fraction = and_imm(func, block, raw, (1 << 52) - 1);
            let normal = icmp_i64(func, block, IcmpPred::Ne, exp_field, zero);
            let implicit = i64_const(func, 1 << 52);
            let with_implicit = emit_value(func, block, InstKind::Or(fraction, implicit), Ty::int(LIMB_BITS));
            let mantissa = select_i64(func, block, normal, with_implicit, fraction);
            (sign, exp_field, vec![mantissa], 1023 + 52)
        }
        crate::ty::FloatKind::F80 => {
            let raw = emit_value(func, block, InstKind::Bitcast(value), wide_ty(128));
            let limbs = limbs_of(func, block, raw);
            let shifted = shr_imm(func, block, limbs[1], 15);
            let sign = emit_value(func, block, InstKind::And(shifted, one), Ty::int(LIMB_BITS));
            let exp_field = and_imm(func, block, limbs[1], 0x7fff);
            // The 64-bit mantissa (explicit integer bit included) is
            // limb 0 verbatim; value = mantissa * 2^(e' - 16383 - 63).
            (sign, exp_field, vec![limbs[0]], 16383 + 63)
        }
        crate::ty::FloatKind::F128 => {
            let raw = emit_value(func, block, InstKind::Bitcast(value), wide_ty(128));
            let limbs = limbs_of(func, block, raw);
            let shifted = shr_imm(func, block, limbs[1], 63);
            let sign = emit_value(func, block, InstKind::And(shifted, one), Ty::int(LIMB_BITS));
            let shifted = shr_imm(func, block, limbs[1], 48);
            let exp_field = and_imm(func, block, shifted, 0x7fff);
            let frac_hi = and_imm(func, block, limbs[1], (1i64 << 48) - 1);
            let normal = icmp_i64(func, block, IcmpPred::Ne, exp_field, zero);
            let with_implicit_hi = or_imm(func, block, frac_hi, 1 << 48);
            let hi = select_i64(func, block, normal, with_implicit_hi, frac_hi);
            (sign, exp_field, vec![limbs[0], hi], 16383 + 112)
        }
    };

    let negative = icmp_i64(func, block, IcmpPred::Ne, sign, zero);
    // value = mantissa * 2^(e' - bias), truncated toward zero, with
    // e' = max(exp_field, 1) (the subnormal scaling).
    let normal = icmp_i64(func, block, IcmpPred::Ne, exp_field, zero);
    let e_prime = select_i64(func, block, normal, exp_field, one);
    let exponent = sub_imm(func, block, e_prime, bias);
    let shift_right = icmp_i64(func, block, IcmpPred::Slt, exponent, zero);
    let distance = emit_value(func, block, InstKind::Neg(exponent), Ty::int(LIMB_BITS));
    let amount = select_i64(func, block, shift_right, distance, exponent);

    let count = target_bits.div_ceil(LIMB_BITS) as usize;
    let mut mantissa_limbs = mantissa_limbs;
    mantissa_limbs.resize(count, zero);
    let left = shift_limbs(func, block, &mantissa_limbs, amount, target_bits, ShiftKind::Shl);
    let right = shift_limbs(func, block, &mantissa_limbs, amount, target_bits, ShiftKind::LShr);
    let magnitude = select_limbs(func, block, shift_right, &right, &left);
    let negated = negate_limbs(func, block, &magnitude);
    select_limbs(func, block, negative, &negated, &magnitude)
}


fn legalize_function(func: &mut Function, helpers: &HashMap<(u32, DivKind), Func>, float_helpers: &HashMap<(u32, crate::ty::FloatKind, bool), Func>, max_bits: u32) {
    let blocks = func.blocks.len();
    for index in 0..blocks {
        let block = Block::from_usize(index);
        // The resident arena keeps instructions no block lists any more
        // (dead defs, relied-upon allocas); only the block's live list
        // is rewritten. The list grows as helpers emit, so step it by
        // index and stop at the length the input had.
        let mut live_len = func.blocks[block].insts.len();
        let mut index = 0usize;
        while index < live_len {
            let inst = func.blocks[block].insts[index];
            index += 1;
            let data = func.insts[inst].clone();
            let Some(result) = data.result else {
                continue;
            };
            let result_ty = func.values[result].ty.clone();
            let is_wide_result = matches!(result_ty, Ty::WideInt { .. });
            let operands = data.kind.operands();
            let has_wide_operand = operands.iter().any(|v| matches!(func.values[*v].ty, Ty::WideInt { .. }));
            if (!is_wide_result && !has_wide_operand) || !needs_limb_rewrite(&data.kind) {
                continue;
            }
            func.insts[inst].result = None;
            func.blocks[block].insts.retain(|i| *i != inst);
            index -= 1;
            live_len -= 1;
            let first_new = func.insts.len();
            match &data.kind {
                InstKind::Add(a, b) => {
                    let bits = wide_result_bits(func, result, &result_ty);
                    let x = limbs_of(func, block, *a);
                    let y = limbs_of(func, block, *b);
                    let limbs = add_limbs(func, block, &x, &y);
                    build_wide(func, block, bits, &limbs, Some(result));
                }
                InstKind::Sub(a, b) => {
                    let bits = wide_result_bits(func, result, &result_ty);
                    let x = limbs_of(func, block, *a);
                    let y = limbs_of(func, block, *b);
                    let limbs = sub_limbs(func, block, &x, &y);
                    build_wide(func, block, bits, &limbs, Some(result));
                }
                InstKind::Mul(a, b) => {
                    let bits = wide_result_bits(func, result, &result_ty);
                    let x = limbs_of(func, block, *a);
                    let y = limbs_of(func, block, *b);
                    let limbs = mul_limbs(func, block, &x, &y);
                    build_wide(func, block, bits, &limbs, Some(result));
                }
                InstKind::And(a, b) => {
                    let bits = wide_result_bits(func, result, &result_ty);
                    let x = limbs_of(func, block, *a);
                    let y = limbs_of(func, block, *b);
                    let limbs = bitwise_limbs(func, block, &x, &y, InstKind::And);
                    build_wide(func, block, bits, &limbs, Some(result));
                }
                InstKind::Or(a, b) => {
                    let bits = wide_result_bits(func, result, &result_ty);
                    let x = limbs_of(func, block, *a);
                    let y = limbs_of(func, block, *b);
                    let limbs = bitwise_limbs(func, block, &x, &y, InstKind::Or);
                    build_wide(func, block, bits, &limbs, Some(result));
                }
                InstKind::Xor(a, b) => {
                    let bits = wide_result_bits(func, result, &result_ty);
                    let x = limbs_of(func, block, *a);
                    let y = limbs_of(func, block, *b);
                    let limbs = bitwise_limbs(func, block, &x, &y, InstKind::Xor);
                    build_wide(func, block, bits, &limbs, Some(result));
                }
                InstKind::Neg(a) => {
                    let bits = wide_result_bits(func, result, &result_ty);
                    let x = limbs_of(func, block, *a);
                    let limbs = negate_limbs(func, block, &x);
                    build_wide(func, block, bits, &limbs, Some(result));
                }
                InstKind::Not(a) => {
                    let bits = wide_result_bits(func, result, &result_ty);
                    let x = limbs_of(func, block, *a);
                    let limbs = not_limbs(func, block, &x);
                    build_wide(func, block, bits, &limbs, Some(result));
                }
                InstKind::Shl(a, b) | InstKind::LShr(a, b) | InstKind::AShr(a, b) => {
                    let bits = wide_bits(func, *a);
                    let kind = match data.kind {
                        InstKind::Shl(..) => ShiftKind::Shl,
                        InstKind::LShr(..) => ShiftKind::LShr,
                        _ => ShiftKind::AShr,
                    };
                    let x = limbs_of(func, block, *a);
                    let limbs = shift_limbs(func, block, &x, *b, bits, kind);
                    build_wide(func, block, bits, &limbs, Some(result));
                }
                InstKind::Icmp { pred, lhs, rhs } => {
                    let bits = wide_bits(func, *lhs);
                    let a = limbs_of(func, block, *lhs);
                    let b = limbs_of(func, block, *rhs);
                    let cmp = eval_icmp_limbs(func, block, *pred, &a, &b, bits);
                    emit_as(func, block, InstKind::Bitcast(cmp), result_ty.clone(), result);
                }
                InstKind::Select { cond, then_val, else_val } => {
                    let bits = wide_bits(func, *then_val);
                    let a = limbs_of(func, block, *then_val);
                    let b = limbs_of(func, block, *else_val);
                    let limbs = select_limbs(func, block, *cond, &a, &b);
                    build_wide(func, block, bits, &limbs, Some(result));
                }
                InstKind::Trunc(a) => {
                    let Ty::WideInt { bits } = func.values[*a].ty else {
                        panic!("wide trunc of a non-wide value");
                    };
                    let limbs = limbs_of(func, block, *a);
                    match result_ty {
                        Ty::WideInt { bits: target } => {
                            let count = target.div_ceil(LIMB_BITS);
                            let mut out = limbs;
                            out.truncate(count as usize);
                            while out.len() < count as usize {
                                out.push(i64_const(func, 0));
                            }
                            build_wide(func, block, target, &out, Some(result));
                        }
                        Ty::Int { bits: target } => {
                            let value = trunc_wide_to_scalar(func, block, &limbs, bits, target);
                            emit_as(func, block, InstKind::Bitcast(value), result_ty.clone(), result);
                        }
                        other => panic!("wide trunc to {other:?}"),
                    }
                }
                InstKind::Zext(a) | InstKind::Sext(a) => {
                    let sext = matches!(data.kind, InstKind::Sext(_));
                    let bits = wide_result_bits(func, result, &result_ty);
                    let limbs = extend_to_limbs(func, block, *a, bits, sext);
                    build_wide(func, block, bits, &limbs, Some(result));
                }
                InstKind::Bitcast(a) => {
                    let src_ty = func.values[*a].ty.clone();
                    if matches!(src_ty, Ty::Float(_)) {
                        // Float -> wide int (F80/F128 -> i128, from
                        // fpclassify's float_magnitude): re-bitcast to
                        // the wide type first so limbs_of can split
                        // the aggregate; the backend lowers this
                        // same-size bitcast as a slot reinterpret.
                        let bits = wide_result_bits(func, result, &result_ty);
                        let wide_src = emit_value(func, block, InstKind::Bitcast(*a), Ty::WideInt { bits });
                        let limbs = limbs_of(func, block, wide_src);
                        build_wide(func, block, bits, &limbs, Some(result));
                    } else if matches!(result_ty, Ty::Float(_)) {
                        // Wide int -> float: split the source, rebuild
                        // the aggregate, then bitcast to define the
                        // float result from it.
                        let bits = wide_bits(func, *a);
                        let limbs = limbs_of(func, block, *a);
                        let agg = build_wide(func, block, bits, &limbs, None);
                        emit_as(func, block, InstKind::Bitcast(agg), result_ty.clone(), result);
                    } else {
                        let bits = wide_result_bits(func, result, &result_ty);
                        let limbs = limbs_of(func, block, *a);
                        build_wide(func, block, bits, &limbs, Some(result));
                    }
                }
                InstKind::Udiv(a, b) => {
                    let bits = wide_bits(func, *a);
                    let x = limbs_of(func, block, *a);
                    let y = limbs_of(func, block, *b);
                    let limbs = udiv_limbs(func, block, &x, &y, bits, DivKind::Quotient, helpers);
                    build_wide(func, block, bits, &limbs, Some(result));
                }
                InstKind::Urem(a, b) => {
                    let bits = wide_bits(func, *a);
                    let x = limbs_of(func, block, *a);
                    let y = limbs_of(func, block, *b);
                    let limbs = udiv_limbs(func, block, &x, &y, bits, DivKind::Remainder, helpers);
                    build_wide(func, block, bits, &limbs, Some(result));
                }
                InstKind::Sdiv(a, b) => {
                    let bits = wide_bits(func, *a);
                    let x = limbs_of(func, block, *a);
                    let y = limbs_of(func, block, *b);
                    let limbs = sdiv_limbs(func, block, &x, &y, bits, false, DivKind::Quotient, helpers);
                    build_wide(func, block, bits, &limbs, Some(result));
                }
                InstKind::Srem(a, b) => {
                    let bits = wide_bits(func, *a);
                    let x = limbs_of(func, block, *a);
                    let y = limbs_of(func, block, *b);
                    let limbs = sdiv_limbs(func, block, &x, &y, bits, true, DivKind::Remainder, helpers);
                    build_wide(func, block, bits, &limbs, Some(result));
                }
                InstKind::SItoF(a) | InstKind::UItoF(a) => {
                    let bits = wide_bits(func, *a);
                    let signed = matches!(data.kind, InstKind::SItoF(_));
                    let kind = match &result_ty {
                        Ty::Float(kind) => *kind,
                        other => panic!("integer-to-float result is {other:?}"),
                    };
                    let helper = float_helpers[&(bits, kind, signed)];
                    emit_as(
                        func,
                        block,
                        InstKind::Call {
                            callee: helper,
                            args: [*a].into_iter().collect(),
                        },
                        result_ty.clone(),
                        result,
                    );
                }
                InstKind::SFtoI(a) | InstKind::UFtoI(a) => {
                    let bits = wide_result_bits(func, result, &result_ty);
                    let signed = matches!(data.kind, InstKind::SFtoI(_));
                    let limbs = limbs_from_float(func, block, *a, bits, signed, max_bits >= MAX_SCALAR_INT_BITS);
                    build_wide(func, block, bits, &limbs, Some(result));
                }
                other => panic!("wide integer legalization does not support {other:?} in {}", func.name),
            }
            let loc = data.loc;
            for id in first_new..func.insts.len() {
                if func.insts[id].loc.is_none() {
                    func.insts[id].loc = loc;
                }
            }
            // Helpers emitted into this block while its list was being
            // walked; splice them in place of the retired instruction.
            let appended = func.blocks[block].insts.len() - live_len;
            if appended > 0 {
                let new: Vec<Inst> = func.blocks[block].insts.drain(live_len..).collect();
                func.blocks[block].insts.splice(index..index, new);
                index += appended;
                live_len += appended;
            }
        }
    }
}

/// Instructions whose wide operands cannot flow through as aggregate
/// values: they compute a value in registers and must be rewritten
/// limb by limb. Everything else (loads, stores, calls, GEPs, aggregate
/// inserts/extracts, ...) already moves wide integers through memory.
fn needs_limb_rewrite(kind: &InstKind) -> bool {
    matches!(
        kind,
        InstKind::Add(..)
            | InstKind::Sub(..)
            | InstKind::Mul(..)
            | InstKind::Udiv(..)
            | InstKind::Sdiv(..)
            | InstKind::Urem(..)
            | InstKind::Srem(..)
            | InstKind::And(..)
            | InstKind::Or(..)
            | InstKind::Xor(..)
            | InstKind::Shl(..)
            | InstKind::LShr(..)
            | InstKind::AShr(..)
            | InstKind::Neg(..)
            | InstKind::Not(..)
            | InstKind::Icmp { .. }
            | InstKind::Trunc(..)
            | InstKind::Zext(..)
            | InstKind::Sext(..)
            | InstKind::Bitcast(..)
            | InstKind::SItoF(..)
            | InstKind::UItoF(..)
            | InstKind::SFtoI(..)
            | InstKind::UFtoI(..)
            | InstKind::Select { .. }
    )
}

fn wide_result_bits(func: &Function, result: Value, ty: &Ty) -> u32 {
    match ty {
        Ty::WideInt { bits } => *bits,
        other => panic!("wide operation has non-wide result {} of type {other:?}", func.values[result].ty.size_bytes()),
    }
}

impl LegalizeWideInts {
    fn ensure_float_helper(&mut self, module: &mut Module, bits: u32, kind: crate::ty::FloatKind, signed: bool) {
        if self.float_helpers.contains_key(&(bits, kind, signed)) {
            return;
        }
        let helper = build_float_helper(bits, kind, signed, self.max_bits >= MAX_SCALAR_INT_BITS);
        let id = module.push_func(helper);
        self.float_helpers.insert((bits, kind, signed), id);
    }

    fn ensure_helper(&mut self, module: &mut Module, bits: u32, kind: DivKind) {
        if self.helpers.contains_key(&(bits, kind)) {
            return;
        }
        let helper = build_div_helper(bits, kind);
        let id = module.push_func(helper);
        self.helpers.insert((bits, kind), id);
    }
}

fn single_operand_of(kind: &InstKind) -> Value {
    match kind {
        InstKind::SItoF(a) | InstKind::UItoF(a) => *a,
        _ => unreachable!("single_operand_of on a conversion"),
    }
}

/// One synthesized `WideInt -> float` conversion helper: the exact
/// RNE extraction of [`float_from_limbs`] as a standalone function.
fn build_float_helper(bits: u32, kind: crate::ty::FloatKind, signed: bool, scalar128: bool) -> Function {
    let suffix = match kind {
        crate::ty::FloatKind::F16 => unreachable!("float16 is legalized before wide integers"),
        crate::ty::FloatKind::F32 => "f32",
        crate::ty::FloatKind::F64 => "f64",
        crate::ty::FloatKind::F80 => "f80",
        crate::ty::FloatKind::F128 => "f128",
    };
    let name = format!("__glcc_wide_to_{}{}${bits}", suffix, if signed { "s" } else { "u" });
    let ret_ty = Ty::Float(kind);
    let (mut func, entry) = Function::new(&name, Signature::new(vec![wide_ty(bits)], ret_ty.clone()));
    func.local = true;
    let a = add_param(&mut func, entry, wide_ty(bits), 0);
    let limbs = limbs_of(&mut func, entry, a);
    let value = float_from_limbs(&mut func, entry, &limbs, bits, ret_ty, signed, scalar128);
    func.blocks[entry].term = Some(Terminator::Return { val: Some(value) });
    func
}

fn build_div_helper(bits: u32, kind: DivKind) -> Function {
    let name = match kind {
        DivKind::Quotient => format!("__glcc_wide_udiv${bits}"),
        DivKind::Remainder => format!("__glcc_wide_urem${bits}"),
    };
    let wide = wide_ty(bits);
    let (mut func, entry) = Function::new(&name, Signature::new(vec![wide.clone(), wide.clone()], wide.clone()));
    func.local = true;
    let a = add_param(&mut func, entry, wide.clone(), 0);
    let b = add_param(&mut func, entry, wide.clone(), 1);
    let n = bits.div_ceil(LIMB_BITS);

    let a_arr = alloca_limbs(&mut func, entry, n);
    let b_arr = alloca_limbs(&mut func, entry, n);
    let q_arr = alloca_limbs(&mut func, entry, n);
    let r_arr = alloca_limbs(&mut func, entry, n);
    let a_limbs = limbs_of(&mut func, entry, a);
    let b_limbs = limbs_of(&mut func, entry, b);
    store_limbs(&mut func, entry, a_arr, &a_limbs, n);
    store_limbs(&mut func, entry, b_arr, &b_limbs, n);
    let zero = i64_const(&mut func, 0);
    for i in 0..n {
        store_limb(&mut func, entry, q_arr, i, zero);
        store_limb(&mut func, entry, r_arr, i, zero);
    }

    let loop_block = func.push_block(vec![Ty::int(LIMB_BITS)]);
    let body = func.push_block(vec![Ty::int(LIMB_BITS)]);
    let done = func.push_block(vec![]);
    let i0 = func.push_const(Const::Int {
        bits: LIMB_BITS,
        value: i128::from(bits - 1),
    });
    func.blocks[entry].term = Some(Terminator::Br {
        dest: loop_block,
        args: [i0].into_iter().collect(),
    });

    let i = func.blocks[loop_block].params[0];
    let zero64 = i64_const(&mut func, 0);
    let nonneg = icmp_i64(&mut func, loop_block, IcmpPred::Sge, i, zero64);
    func.blocks[loop_block].term = Some(Terminator::CondBr {
        cond: nonneg,
        then_block: body,
        else_block: done,
        then_args: [i].into_iter().collect(),
        else_args: Default::default(),
    });

    // r = (r << 1) | bit(a, i). The shifted-out bit of the top limb is
    // tracked separately: the remainder can transiently need one bit
    // more than the integer's precision.
    let last = n - 1;
    let top_width = top_limb_bits(bits);
    let mut carry = i64_const(&mut func, 0);
    let mut carry_out = bool_const(&mut func, false);
    for index in 0..n {
        let w = load_limb(&mut func, body, r_arr, index);
        let one = i64_const(&mut func, 1);
        let left = emit_value(&mut func, body, InstKind::Shl(w, one), Ty::int(LIMB_BITS));
        let next = emit_value(&mut func, body, InstKind::Or(left, carry), Ty::int(LIMB_BITS));
        if index == last && top_width < LIMB_BITS {
            let shift = i64_const(&mut func, i64::from(top_width - 1));
            let out = emit_value(&mut func, body, InstKind::LShr(next, shift), Ty::int(LIMB_BITS));
            let mask = i64_const(&mut func, 1);
            let out = emit_value(&mut func, body, InstKind::And(out, mask), Ty::int(LIMB_BITS));
            let out_zero = i64_const(&mut func, 0);
            carry_out = icmp_i64(&mut func, body, IcmpPred::Ne, out, out_zero);
        } else if index == last {
            carry_out = icmp_i64(&mut func, body, IcmpPred::Slt, next, zero64);
        }
        let next = mask_last_limb(&mut func, body, next, bits, index);
        store_limb(&mut func, body, r_arr, index, next);
        let rem = i64_const(&mut func, 63);
        carry = emit_value(&mut func, body, InstKind::LShr(w, rem), Ty::int(LIMB_BITS));
    }
    // r |= (a >> i) & 1, with `i` a runtime bit index.
    let six = i64_const(&mut func, i64::from(LIMB_BITS.trailing_zeros()));
    let word = emit_value(&mut func, body, InstKind::LShr(i, six), Ty::int(LIMB_BITS));
    let bit_mask = i64_const(&mut func, i64::from(LIMB_BITS - 1));
    let bit = emit_value(&mut func, body, InstKind::And(i, bit_mask), Ty::int(LIMB_BITS));
    let a_word = load_limb_dynamic(&mut func, body, a_arr, word);
    let a_bit = emit_value(&mut func, body, InstKind::LShr(a_word, bit), Ty::int(LIMB_BITS));
    let one = i64_const(&mut func, 1);
    let a_bit = emit_value(&mut func, body, InstKind::And(a_bit, one), Ty::int(LIMB_BITS));
    let r0 = load_limb(&mut func, body, r_arr, 0);
    let r0 = emit_value(&mut func, body, InstKind::Or(r0, a_bit), Ty::int(LIMB_BITS));
    store_limb(&mut func, body, r_arr, 0, r0);

    // The one extra bit decides the comparison: when the shift carried
    // out of the top, r is certainly at least b.
    let r_limbs: Vec<Value> = (0..n).map(|index| load_limb(&mut func, body, r_arr, index)).collect();
    let b_limbs: Vec<Value> = (0..n).map(|index| load_limb(&mut func, body, b_arr, index)).collect();
    let (lt, _) = compare_limbs(&mut func, body, &r_limbs, &b_limbs);
    let lt_or_carry = or_bool(&mut func, body, lt, carry_out);
    let ge = bool_not(&mut func, body, lt_or_carry);

    // r -= b when ge, with a borrow chain; q gets the current bit.
    let mut borrow = bool_const(&mut func, false);
    for index in 0..n {
        let rw = load_limb(&mut func, body, r_arr, index);
        let bw = load_limb(&mut func, body, b_arr, index);
        let t = emit_value(&mut func, body, InstKind::Sub(rw, bw), Ty::int(LIMB_BITS));
        let b1 = icmp_i64(&mut func, body, IcmpPred::Ult, rw, bw);
        let borrow64 = zext_i64(&mut func, body, borrow);
        let u = emit_value(&mut func, body, InstKind::Sub(t, borrow64), Ty::int(LIMB_BITS));
        let b2 = icmp_i64(&mut func, body, IcmpPred::Ult, t, borrow64);
        borrow = or_bool(&mut func, body, b1, b2);
        let u = mask_last_limb(&mut func, body, u, bits, index);
        let next = select_i64(&mut func, body, ge, u, rw);
        store_limb(&mut func, body, r_arr, index, next);
    }
    let q_word = load_limb_dynamic(&mut func, body, q_arr, word);
    let one_shifted = emit_value(&mut func, body, InstKind::Shl(one, bit), Ty::int(LIMB_BITS));
    let q_zero = i64_const(&mut func, 0);
    let set = select_i64(&mut func, body, ge, one_shifted, q_zero);
    let q_word = emit_value(&mut func, body, InstKind::Or(q_word, set), Ty::int(LIMB_BITS));
    store_limb_dynamic(&mut func, body, q_arr, word, q_word);

    let one = i64_const(&mut func, 1);
    let dec = emit_value(&mut func, body, InstKind::Sub(i, one), Ty::int(LIMB_BITS));
    func.blocks[body].term = Some(Terminator::Br {
        dest: loop_block,
        args: [dec].into_iter().collect(),
    });

    let result_limbs = (0..n)
        .map(|index| match kind {
            DivKind::Quotient => load_limb(&mut func, done, q_arr, index),
            DivKind::Remainder => load_limb(&mut func, done, r_arr, index),
        })
        .collect::<Vec<_>>();
    let result = build_wide(&mut func, done, bits, &result_limbs, None);
    func.blocks[done].term = Some(Terminator::Return { val: Some(result) });
    func
}

fn add_param(func: &mut Function, block: Block, ty: Ty, index: u32) -> Value {
    let value = func.values.push(ValueData {
        ty,
        def: Def::Param(block, index),
    });
    func.blocks[block].params.push(value);
    value
}

fn alloca_limbs(func: &mut Function, block: Block, count: u32) -> Value {
    emit_value(
        func,
        block,
        InstKind::Alloca {
            pointee: Ty::int(LIMB_BITS),
            count: u64::from(count),
        },
        Ty::ptr(Ty::int(LIMB_BITS)),
    )
}

fn limb_ptr(func: &mut Function, block: Block, base: Value, index: u32) -> Value {
    emit_value(
        func,
        block,
        InstKind::GetElementPtr {
            base,
            indices: [crate::ty::GepIndex::ConstIndex(u64::from(index))].into_iter().collect(),
        },
        Ty::ptr(Ty::int(LIMB_BITS)),
    )
}

fn limb_ptr_dynamic(func: &mut Function, block: Block, base: Value, index: Value) -> Value {
    emit_value(
        func,
        block,
        InstKind::GetElementPtr {
            base,
            indices: [crate::ty::GepIndex::Index(index)].into_iter().collect(),
        },
        Ty::ptr(Ty::int(LIMB_BITS)),
    )
}

fn load_limb(func: &mut Function, block: Block, base: Value, index: u32) -> Value {
    let addr = limb_ptr(func, block, base, index);
    emit_value(
        func,
        block,
        InstKind::Load {
            addr,
            flags: crate::ir::MemFlags::plain(),
        },
        Ty::int(LIMB_BITS),
    )
}

fn load_limb_dynamic(func: &mut Function, block: Block, base: Value, index: Value) -> Value {
    let addr = limb_ptr_dynamic(func, block, base, index);
    emit_value(
        func,
        block,
        InstKind::Load {
            addr,
            flags: crate::ir::MemFlags::plain(),
        },
        Ty::int(LIMB_BITS),
    )
}

fn store_limb(func: &mut Function, block: Block, base: Value, index: u32, value: Value) {
    let addr = limb_ptr(func, block, base, index);
    emit_unit(
        func,
        block,
        InstKind::Store {
            addr,
            val: value,
            flags: crate::ir::MemFlags::plain(),
        },
    );
}

fn store_limb_dynamic(func: &mut Function, block: Block, base: Value, index: Value, value: Value) {
    let addr = limb_ptr_dynamic(func, block, base, index);
    emit_unit(
        func,
        block,
        InstKind::Store {
            addr,
            val: value,
            flags: crate::ir::MemFlags::plain(),
        },
    );
}

fn store_limbs(func: &mut Function, block: Block, base: Value, limbs: &[Value], count: u32) {
    for index in 0..count {
        store_limb(func, block, base, index, limbs[index as usize]);
    }
}

fn mask_last_limb(func: &mut Function, block: Block, value: Value, bits: u32, index: u32) -> Value {
    let last = bits.div_ceil(LIMB_BITS) - 1;
    if index != last {
        return value;
    }
    let width = top_limb_bits(bits);
    if width == LIMB_BITS {
        return value;
    }
    let mask = i64_const(func, ((1u128 << width) - 1) as u64 as i64);
    emit_value(func, block, InstKind::And(value, mask), Ty::int(LIMB_BITS))
}

#[cfg(test)]
mod tests;
