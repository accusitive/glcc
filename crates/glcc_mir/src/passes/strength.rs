//! Induction-variable strength reduction.
//!
//! Counted loops recompute every address from the induction variable
//! each iteration (`base + sext(i) * 1536` for `B[k][j]`), paying a
//! widen-extend, a multiply, and an add on the load's critical path.
//! This pass replaces each affine address family over a step-by-one
//! induction variable with a pointer phi: initialized on the entry
//! edges to the family's first-iteration address, bumped by the
//! stride on the back edge. The affine analysis is the vectorizer's
//! ([`super::loopvec::affine`]), so the frontend's
//! `ptrtoint`/`inttoptr` arithmetic and GEPs both qualify.
//!
//! One induction variable (the first with address families) and one
//! latch per loop, repeated to a fixpoint by the caller loop in
//! `run`: each rewrite adds header parameters, and recomputing
//! dominators between rewrites keeps every entry-edge redirect
//! honest.

use std::collections::{HashMap, HashSet};

use crate::Ty;
use crate::ir::{Block, Const, Def, Function, Inst, InstData, InstKind, Terminator, Value, ValueData};
use crate::pass::FunctionPass;

use super::DomInfo;
use super::int_const;
use super::licm;
use super::loopvec::affine::affine_of_with_inv;

/// Replace affine loop addresses with bumped pointer phis.
#[derive(Default)]
pub struct StrengthReduce;

impl FunctionPass for StrengthReduce {
    fn name(&self) -> &'static str {
        "strength-reduce"
    }

    fn run(&mut self, func: &mut Function) -> bool {
        let mut changed = false;
        for _ in 0..32 {
            if !reduce_one(func) {
                return changed;
            }
            changed = true;
        }
        changed
    }
}

fn value_block(func: &Function, v: Value) -> Option<Block> {
    match &func.values[v].def {
        Def::Const(_) => None,
        Def::Param(b, _) => Some(*b),
        Def::Inst(i) => Some(func.insts[*i].block),
    }
}

fn dominates(func: &Function, dom: &DomInfo, a: Block, b: Block) -> bool {
    dom.dominates(a, b, func.entry)
}

/// One address family: every load/store address in the loop with the
/// same (base, invariant term, stride) affine form. Addresses that
/// differ only by a constant offset share one pointer phi (the
/// family's minimum offset); the constant difference becomes a
/// small add at the address site, which machine address folding
/// absorbs into the load's displacement. One phi per *stride*, not
/// per field, keeps struct-field loops (`b[j].x`, `b[j].y`, ...)
/// from paying a pointer bump per field.
struct Family {
    root: Option<Value>,
    root_int: Option<Value>,
    inv: Option<Value>,
    /// Minimum `base_off` over the family's addresses.
    base_off: i64,
    coeff: i64,
    ty: Ty,
    /// `(address value, its own base_off)`.
    addrs: Vec<(Value, i64)>,
}

fn reduce_one(func: &mut Function) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let reachable = func.reachable_blocks();
    let dom = DomInfo::compute(func, &reachable);
    let loops = licm::natural_loops(func, &dom);
    for (header, set) in &loops {
        if reachable[header.index()] && try_reduce(func, &dom, *header, set) {
            return true;
        }
    }
    false
}

fn try_reduce(func: &mut Function, dom: &DomInfo, header: Block, set: &HashSet<Block>) -> bool {
    if func.blocks[header].lpad.is_some() || func.blocks[header].params.is_empty() {
        return false;
    }
    // Vector loops keep the indexed addressing the vectorizer
    // chose: pointer phis there add bumps and live ranges across
    // the vector body, and even two families measured slower
    // (saxpy/copy) than the scaled-index form.
    let is_vector_loop = func.blocks[header].params.iter().any(|&p| matches!(func.values[p].ty, Ty::Vector { .. }))
        || set.iter().any(|&b| {
            func.blocks[b]
                .insts
                .iter()
                .any(|&i| func.insts[i].result.is_some_and(|r| matches!(func.values[r].ty, Ty::Vector { .. })))
        });
    if is_vector_loop {
        return false;
    }
    // Exactly one latch: the unique in-loop predecessor of the header.
    let mut latches: Vec<Block> = Vec::new();
    for &pred in &dom.preds[header.index()] {
        if set.contains(&pred) && !latches.contains(&pred) {
            latches.push(pred);
        }
    }
    if latches.len() != 1 {
        return false;
    }
    let latch = latches[0];
    // The latch either branches straight back (`Br`), or is a rotated
    // bottom-tested loop whose conditional exits on one arm and
    // continues on the other. The header arm's arguments are the
    // back-edge values either way.
    #[derive(Clone, Copy, PartialEq)]
    enum LatchArm {
        Br,
        CondBrThen,
        CondBrElse,
    }
    let (back_args, latch_arm) = match &func.blocks[latch].term {
        Some(Terminator::Br { dest, args }) if *dest == header => (args.clone(), LatchArm::Br),
        Some(Terminator::CondBr {
            then_block,
            else_block,
            then_args,
            else_args,
            ..
        }) if *then_block == header && *else_block != header => (then_args.clone(), LatchArm::CondBrThen),
        Some(Terminator::CondBr {
            then_block,
            else_block,
            then_args: _,
            else_args,
            ..
        }) if *else_block == header && *then_block != header => (else_args.clone(), LatchArm::CondBrElse),
        _ => return false,
    };
    if back_args.len() != func.blocks[header].params.len() {
        return false;
    }
    // The induction variable: a header parameter stepped by a
    // constant in the latch (`i += 1`, `i -= 2`, either order).
    let mut iv: Option<(usize, Value, i64)> = None;
    for (i, &p) in func.blocks[header].params.iter().enumerate() {
        let back = back_args[i];
        let Some(inst) = (match &func.values[back].def {
            Def::Inst(inst) => Some(*inst),
            _ => None,
        }) else {
            continue;
        };
        let step = match &func.insts[inst].kind {
            InstKind::Add(a, b) if *a == p => int_const(func, *b).map(|(_, v)| v),
            InstKind::Add(a, b) if *b == p => int_const(func, *a).map(|(_, v)| v),
            InstKind::Sub(a, b) if *a == p => int_const(func, *b).map(|(_, v)| -v),
            _ => None,
        };
        if let Some(step) = step {
            // One IV at a time; the fixpoint revisits the loop.
            if iv.is_none() && step != 0 {
                iv = Some((i, p, i64::try_from(step).unwrap_or(0)));
            }
        }
    }
    let Some((iv_index, iv_value, step)) = iv else { return false };

    let in_loop = |v: Value| match value_block(func, v) {
        None => false,
        Some(b) => set.contains(&b),
    };
    // Collect address families over the IV from memory accesses.
    let mut families: Vec<Family> = Vec::new();
    let mut addrs: Vec<Value> = Vec::new();
    for &b in set {
        for &inst in &func.blocks[b].insts {
            let mut inst_addrs: Vec<Value> = Vec::new();
            match &func.insts[inst].kind {
                InstKind::Load { addr, .. } => inst_addrs.push(*addr),
                InstKind::Store { addr, .. } => inst_addrs.push(*addr),
                InstKind::AtomicLoad { addr } => inst_addrs.push(*addr),
                InstKind::AtomicStore { addr, .. } => inst_addrs.push(*addr),
                InstKind::AtomicCas { addr, .. } => inst_addrs.push(*addr),
                InstKind::AtomicRmw { addr, .. } => inst_addrs.push(*addr),
                InstKind::Memcpy { dst, src, .. } => {
                    inst_addrs.push(*dst);
                    inst_addrs.push(*src);
                }
                InstKind::Memset { dst, .. } => inst_addrs.push(*dst),
                _ => {}
            }
            for addr in inst_addrs {
                if !addrs.contains(&addr) {
                    addrs.push(addr);
                }
            }
        }
    }
    for addr in addrs {
        let Some(aff) = affine_of_with_inv(func, addr, iv_value, in_loop) else { continue };
        if aff.iv_coeff == 0 || (aff.root.is_none() && aff.root_int.is_none()) {
            continue;
        }
        // The address value must not escape the loop: uses outside
        // the loop keep referring to the recomputed chain, which the
        // phi cannot represent there.
        if uses_outside(func, addr, set) {
            continue;
        }
        let ty = func.values[addr].ty.clone();
        match families
            .iter_mut()
            .find(|f: &&mut Family| f.root == aff.root && f.root_int == aff.root_int && f.inv == aff.inv && f.coeff == aff.iv_coeff && f.ty == ty)
        {
            Some(f) => {
                f.base_off = f.base_off.min(aff.base_off);
                f.addrs.push((addr, aff.base_off));
            }
            None => families.push(Family {
                root: aff.root,
                root_int: aff.root_int,
                inv: aff.inv,
                base_off: aff.base_off,
                coeff: aff.iv_coeff,
                ty,
                addrs: vec![(addr, aff.base_off)],
            }),
        }
    }
    if families.is_empty() {
        return false;
    }

    // Entry edges: outside predecessors of the header. Their IV
    // arguments seed the pointer phis; anything unrecognized (switch
    // edges carry no arguments) bails the whole loop before any
    // mutation.
    let mut entries: Vec<Block> = Vec::new();
    for &pred in &dom.preds[header.index()] {
        if !set.contains(&pred) && !entries.contains(&pred) {
            entries.push(pred);
        }
    }
    if entries.is_empty() {
        return false;
    }
    for &pred in &entries {
        let nparams = func.blocks[header].params.len();
        let ok = match &func.blocks[pred].term {
            Some(Terminator::Br { dest, args }) => *dest == header && args.len() == nparams,
            Some(Terminator::CondBr {
                then_block,
                else_block,
                then_args,
                else_args,
                ..
            }) => (*then_block != header || then_args.len() == nparams) && (*else_block != header || else_args.len() == nparams),
            Some(Terminator::Invoke { normal, normal_args, .. }) => *normal == header && normal_args.len() == nparams,
            _ => false,
        };
        if !ok {
            return false;
        }
        // The family's base must dominate the entry block so the
        // init computation can be emitted there.
        for fam in &families {
            let base_ok = match (fam.root_int, fam.root) {
                (Some(v), _) => value_block(func, v).is_some_and(|b| dominates(func, dom, b, pred)),
                (None, Some(r)) => value_block(func, r).is_some_and(|b| dominates(func, dom, b, pred)),
                (None, None) => false,
            };
            if !base_ok {
                return false;
            }
            // Same for the invariant term (a row offset): the init
            // computation in `pred` must be able to name it. A pure
            // constant base needs none.
            if let Some(v) = fam.inv
                && !value_block(func, v).is_some_and(|b| dominates(func, dom, b, pred))
            {
                return false;
            }
        }
    }

    // ---- mutate ----
    let mut remap: HashMap<Value, Value> = HashMap::new();
    let mut new_params: Vec<Value> = Vec::new();
    for fam in &families {
        let idx = func.blocks[header].params.len() as u32;
        let q = func.values.push(ValueData {
            ty: fam.ty.clone(),
            def: Def::Param(header, idx),
        });
        func.blocks[header].params.push(q);
        new_params.push(q);
        for &(addr, off) in &fam.addrs {
            if off == fam.base_off {
                remap.insert(addr, q);
            } else {
                // Differing constant offset: `q + delta` computed at
                // the address's own site (right after its definition,
                // so every use still sees it). Integer adds reassociate
                // freely; the machine folder absorbs the constant
                // into the access displacement.
                let delta = push_const(func, 64, (off - fam.base_off) as i128);
                let adj = offset_value(func, addr, q, delta, &fam.ty);
                remap.insert(addr, adj);
            }
        }
    }
    // Entry-edge initializers, appended to each entry terminator.
    for &pred in &entries {
        append_inits(func, pred, header, iv_index, &families, &new_params);
    }
    // Back-edge bumps in the latch.
    let mut bumps: Vec<Value> = Vec::new();
    for (fam, &q) in families.iter().zip(&new_params) {
        let as_int = push_inst(func, latch, InstKind::PtrToInt(q), Ty::int(64), None);
        let stride_v = push_const(func, 64, (fam.coeff as i128) * (step as i128));
        let stride = push_inst(func, latch, InstKind::Add(as_int, stride_v), Ty::int(64), None);
        let bumped = push_inst(func, latch, InstKind::IntToPtr(stride), fam.ty.clone(), None);
        bumps.push(bumped);
    }
    // Latch terminator: original back args plus the bumps, on
    // whichever arm continues the loop. Bumps are pure arithmetic
    // appended to the latch block, so a rotated loop also computes
    // them on its final (exit) iteration -- dead there, harmless.
    match (&mut func.blocks[latch].term, latch_arm) {
        (Some(Terminator::Br { args, .. }), LatchArm::Br) => args.extend(bumps.iter().copied()),
        (Some(Terminator::CondBr { then_args, .. }), LatchArm::CondBrThen) => then_args.extend(bumps.iter().copied()),
        (Some(Terminator::CondBr { else_args, .. }), LatchArm::CondBrElse) => else_args.extend(bumps.iter().copied()),
        _ => unreachable!("latch terminator shape checked above"),
    }
    // Point the family's in-loop uses at the phis.
    func.remap_operands(&remap);
    true
}

/// Uses of `addr` in blocks outside `set` (instructions or terms).
fn uses_outside(func: &Function, addr: Value, set: &HashSet<Block>) -> bool {
    for (idx, block) in func.blocks.iter().enumerate() {
        let b = Block::from_usize(idx);
        if set.contains(&b) {
            continue;
        }
        for &inst in &block.insts {
            let mut found = false;
            func.insts[inst].kind.for_each_operand(&mut |v| found |= v == addr);
            if found {
                return true;
            }
        }
        if let Some(term) = &block.term {
            let mut found = false;
            term.for_each_operand(&mut |v| found |= v == addr);
            if found {
                return true;
            }
        }
    }
    false
}

fn push_const(func: &mut Function, bits: u32, value: i128) -> Value {
    func.push_const(Const::Int { bits, value })
}

fn push_inst(func: &mut Function, block: Block, kind: InstKind, ty: Ty, loc: Option<crate::debug::Location>) -> Value {
    let result = func.values.push(ValueData {
        ty,
        def: Def::Inst(Inst::from_usize(func.insts.len())),
    });
    let inst = func.insts.push(InstData {
        block,
        kind,
        result: Some(result),
        loc,
    });
    func.values[result].def = Def::Inst(inst);
    func.blocks[block].insts.push(inst);
    result
}

/// `ptrtoint(phi) + delta` as a pointer, inserted immediately after
/// `addr`'s defining instruction so all of `addr`'s uses (which the
/// definition dominates) see the adjusted value.
fn offset_value(func: &mut Function, addr: Value, phi: Value, delta: Value, ty: &Ty) -> Value {
    let Def::Inst(def_inst) = func.values[addr].def else {
        unreachable!("family addresses are defined by instructions");
    };
    let block = func.insts[def_inst].block;
    // Build the three instructions, then splice them in order.
    let as_int = func.values.push(ValueData {
        ty: Ty::int(64),
        def: Def::Inst(Inst::from_usize(func.insts.len())),
    });
    let i1 = func.insts.push(InstData {
        block,
        kind: InstKind::PtrToInt(phi),
        result: Some(as_int),
        loc: None,
    });
    func.values[as_int].def = Def::Inst(i1);
    let added = func.values.push(ValueData {
        ty: Ty::int(64),
        def: Def::Inst(Inst::from_usize(func.insts.len())),
    });
    let i2 = func.insts.push(InstData {
        block,
        kind: InstKind::Add(as_int, delta),
        result: Some(added),
        loc: None,
    });
    func.values[added].def = Def::Inst(i2);
    let ptr = func.values.push(ValueData {
        ty: ty.clone(),
        def: Def::Inst(Inst::from_usize(func.insts.len())),
    });
    let i3 = func.insts.push(InstData {
        block,
        kind: InstKind::IntToPtr(added),
        result: Some(ptr),
        loc: None,
    });
    func.values[ptr].def = Def::Inst(i3);
    let pos = func.blocks[block].insts.iter().position(|&i| i == def_inst).expect("defining inst is in its block");
    for (n, inst) in [i1, i2, i3].iter().enumerate() {
        func.blocks[block].insts.insert(pos + 1 + n, *inst);
    }
    ptr
}

/// Append phi initializers to every edge of `pred`'s terminator that
/// targets `header`, computing each arm's initializers from that
/// arm's own IV argument (arms can carry different IV values).
fn append_inits(func: &mut Function, pred: Block, header: Block, iv_index: usize, families: &[Family], new_params: &[Value]) {
    let arm_ivs: Vec<Option<Value>> = match &func.blocks[pred].term {
        Some(Terminator::Br { dest, args }) if *dest == header => vec![Some(args[iv_index])],
        Some(Terminator::CondBr {
            then_block,
            else_block,
            then_args,
            else_args,
            ..
        }) => vec![(then_block == &header).then(|| then_args[iv_index]), (else_block == &header).then(|| else_args[iv_index])],
        Some(Terminator::Invoke { normal, normal_args, .. }) if *normal == header => vec![Some(normal_args[iv_index])],
        _ => vec![],
    };
    let mut per_arm: Vec<Vec<Value>> = Vec::new();
    for iv in arm_ivs.iter().copied().flatten() {
        per_arm.push(families.iter().zip(new_params.iter()).map(|(fam, _)| init_value(func, pred, fam, iv)).collect());
    }
    let mut arm_iter = per_arm.into_iter();
    match &mut func.blocks[pred].term {
        Some(Terminator::Br { dest, args }) if *dest == header => {
            let inits = arm_iter.next().expect("one arm");
            args.extend(inits);
        }
        Some(Terminator::CondBr {
            then_block,
            else_block,
            then_args,
            else_args,
            ..
        }) => {
            if then_block == &header {
                let inits = arm_iter.next().expect("then arm");
                then_args.extend(inits);
            }
            if else_block == &header {
                let inits = arm_iter.next().expect("else arm");
                else_args.extend(inits);
            }
        }
        Some(Terminator::Invoke { normal, normal_args, .. }) if *normal == header => {
            let inits = arm_iter.next().expect("normal arm");
            normal_args.extend(inits);
        }
        _ => {}
    }
}

/// Compute one family's first-iteration address at the end of `pred`
/// given the IV value on this entry edge.
fn init_value(func: &mut Function, pred: Block, fam: &Family, init_iv: Value) -> Value {
    let iv_ty = func.values[init_iv].ty.clone();
    let base = match fam.root_int {
        Some(v) => v,
        None => {
            let root = fam.root.expect("family has a root");
            push_inst(func, pred, InstKind::PtrToInt(root), Ty::int(64), None)
        }
    };
    // Constant IV folds the whole offset.
    if let Some((_, c)) = int_const(func, init_iv) {
        let off = fam.base_off + (c * fam.coeff as i128) as i64;
        let mut addr = base;
        if let Some(inv) = fam.inv {
            addr = push_inst(func, pred, InstKind::Add(addr, inv), Ty::int(64), None);
        }
        if off != 0 {
            let off_v = push_const(func, 64, off as i128);
            addr = push_inst(func, pred, InstKind::Add(addr, off_v), Ty::int(64), None);
        }
        return push_inst(func, pred, InstKind::IntToPtr(addr), fam.ty.clone(), None);
    }
    // Widen the IV to 64 bits (`sext` for narrow signed types; the
    // IV's type here is the header parameter's, and entry values
    // share it).
    let iv64 = if iv_ty == Ty::int(64) {
        init_iv
    } else {
        let bits = match &iv_ty {
            Ty::Int { bits } => *bits,
            _ => 32,
        };
        let _ = bits;
        push_inst(func, pred, InstKind::Sext(init_iv), Ty::int(64), None)
    };
    let scaled = scale_value(func, pred, iv64, fam.coeff);
    let with_iv = push_inst(func, pred, InstKind::Add(scaled, base), Ty::int(64), None);
    let with_iv = match fam.inv {
        Some(inv) => push_inst(func, pred, InstKind::Add(with_iv, inv), Ty::int(64), None),
        None => with_iv,
    };
    let addr = if fam.base_off == 0 {
        with_iv
    } else {
        let off_v = push_const(func, 64, fam.base_off as i128);
        push_inst(func, pred, InstKind::Add(with_iv, off_v), Ty::int(64), None)
    };
    push_inst(func, pred, InstKind::IntToPtr(addr), fam.ty.clone(), None)
}

fn scale_value(func: &mut Function, block: Block, v: Value, coeff: i64) -> Value {
    match coeff {
        1 => v,
        -1 => push_inst(func, block, InstKind::Neg(v), Ty::int(64), None),
        c if c > 0 && (c as u64).is_power_of_two() => {
            let k = push_const(func, 64, c.trailing_zeros() as i128);
            push_inst(func, block, InstKind::Shl(v, k), Ty::int(64), None)
        }
        c => {
            let k = push_const(func, 64, c as i128);
            push_inst(func, block, InstKind::Mul(v, k), Ty::int(64), None)
        }
    }
}

#[cfg(test)]
mod tests;
