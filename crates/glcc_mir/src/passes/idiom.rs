//! Loop-idiom recognition: a unit-stride copy loop becomes a
//! `memcpy` call.
//!
//! `for (i = 0; i < n; i++) dst[i] = src[i]` vectorizes to a 16-byte
//! loop at best; libc's `memcpy` (wide vectors, unrolled, tuned
//! per-CPU) is several times faster. When the loop provably copies
//! between disjoint objects, replace it with the call — the same
//! trade GCC/Clang make with their loop-idiom recognizers.
//!
//! Deliberately narrow (v1): two-block top-tested loops with a
//! single i32/i64 induction parameter stepped by one, exactly one
//! load feeding one store (through bitcasts), unit stride in both
//! addresses, zero constant offsets, no invariant terms, and bases
//! resolving to distinct known objects (so the ranges cannot
//! overlap — `memcpy` forbids overlap where the loop would smear).
//! Anything else stays a loop for LoopVec and friends.
//!
//! Runs as a module pass early in `optimize_with`, before
//! LowerLibcMemory (so constant-length results can still lower to
//! `Memcpy` insts) and before LoopVec (which would otherwise claim
//! the loop first). Recognition needs the SSA induction form, so
//! the pass runs Mem2Reg itself; the rewrite needs a module-level
//! extern for `memcpy`.

use std::collections::HashSet;

use crate::ir::{Block, Const, Def, Extern, Function, IcmpPred, InstData, InstKind, Module, Terminator, Value, ValueData};
use crate::pass::ModulePass;
use crate::ty::{Signature, Ty};

use super::DomInfo;
use super::alias::{Object, resolve};
use super::int_const;
use super::licm;
use super::loopvec::affine::{Affine, affine_of_with_inv};

/// Replace qualifying copy loops with `memcpy` calls. Disabled
/// where a libc memcpy cannot be assumed (freestanding/kernel
/// targets, shader backends): see `OptConfig::memcpy_idiom`.
pub struct LoopIdiom {
    pub enabled: bool,
}

impl Default for LoopIdiom {
    fn default() -> Self {
        LoopIdiom { enabled: true }
    }
}

impl ModulePass for LoopIdiom {
    fn name(&self) -> &'static str {
        "loop-idiom"
    }

    fn run(&mut self, module: &mut Module) -> bool {
        if !self.enabled {
            return false;
        }
        // Recognition needs SSA induction variables; promote here
        // (the pipeline's own Mem2Reg runs later and is idempotent
        // over already-promoted slots).
        {
            use crate::pass::FunctionPass;
            let mut mem2reg = crate::passes::Mem2Reg;
            for func in module.funcs.iter_mut() {
                mem2reg.run(func);
            }
        }
        let mut changed = false;
        for _ in 0..16 {
            if !apply_one(module) {
                return changed;
            }
            changed = true;
        }
        changed
    }
}

struct Plan {
    header: Block,
    exit: Block,
    /// Index of the induction variable among the header params.
    /// Other params thread through unchanged (LICM-hoisted bases).
    iv_index: usize,
    /// Normalized continue predicate (`iv < bound`): Slt or Ult.
    pred: IcmpPred,
    bound: Value,
    src: Affine,
    dst: Affine,
    elem_size: i64,
    /// Exit-edge arguments of the header arm that leaves the loop.
    exit_args: Vec<Value>,
    entries: Vec<Block>,
}

fn apply_one(module: &mut Module) -> bool {
    let func_ids: Vec<_> = module.funcs.iter_enumerated().map(|(id, _)| id).collect();
    for func_id in func_ids {
        let plan = {
            let func = &module.funcs[func_id];
            let reachable = func.reachable_blocks();
            if func.blocks.is_empty() {
                continue;
            }
            let dom = DomInfo::compute(func, &reachable);
            let loops = licm::natural_loops(func, &dom);
            let mut found = None;
            for (header, set) in &loops {
                if reachable[header.index()]
                    && let Some(plan) = analyze(func, &dom, *header, set)
                {
                    found = Some(plan);
                    break;
                }
            }
            found
        };
        if let Some(plan) = plan {
            let memcpy = memcpy_extern(module);
            apply(&mut module.funcs[func_id], memcpy, &plan);
            return true;
        }
    }
    false
}

fn memcpy_extern(module: &mut Module) -> Extern {
    if let Some((id, _)) = module.externs.iter_enumerated().find(|(_, e)| e.name == "memcpy" || e.name == "__memcpy") {
        return id;
    }
    let sig = Signature::new(vec![Ty::ptr(Ty::int(8)), Ty::ptr(Ty::int(8)), Ty::int(64)], Ty::ptr(Ty::int(8)));
    module.push_extern("memcpy", sig)
}

/// The object an affine root names, seeing through a header param
/// to the (unanimous) value every entry edge passes for it.
fn root_object(func: &Function, header: Block, entries: &[Block], v: Value) -> Option<Object> {
    let v = match &func.values[v].def {
        Def::Param(b, idx) if *b == header => {
            let mut arg: Option<Value> = None;
            for &pred in entries {
                let a = edge_arg(func, pred, header, *idx as usize)?;
                match arg {
                    None => arg = Some(a),
                    Some(prev) if prev != a => return None,
                    _ => {}
                }
            }
            arg?
        }
        _ => v,
    };
    resolve(func, v).map(|(o, _)| o)
}

fn edge_arg(func: &Function, pred: Block, header: Block, idx: usize) -> Option<Value> {
    match &func.blocks[pred].term {
        Some(Terminator::Br { dest, args }) if *dest == header => args.get(idx).copied(),
        Some(Terminator::CondBr {
            then_block,
            else_block,
            then_args,
            else_args,
            ..
        }) => {
            let then_arg = (*then_block == header).then(|| then_args.get(idx).copied()).flatten();
            let else_arg = (*else_block == header).then(|| else_args.get(idx).copied()).flatten();
            match (then_arg, else_arg) {
                (Some(a), Some(b)) if a == b => Some(a),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                _ => None,
            }
        }
        Some(Terminator::Invoke { normal, normal_args, .. }) if *normal == header => normal_args.get(idx).copied(),
        _ => None,
    }
}

fn is_global_materialization(func: &Function, v: Value) -> bool {
    match &func.values[v].def {
        Def::Inst(i) => match &func.insts[*i].kind {
            InstKind::GlobalAddr { .. } => true,
            InstKind::PtrToInt(inner) | InstKind::Bitcast(inner) | InstKind::IntToPtr(inner) => is_global_materialization(func, *inner),
            _ => false,
        },
        _ => false,
    }
}

fn value_block(func: &Function, v: Value) -> Option<Block> {
    match &func.values[v].def {
        Def::Const(_) => None,
        Def::Param(b, _) => Some(*b),
        Def::Inst(i) => Some(func.insts[*i].block),
    }
}

fn analyze(func: &Function, dom: &DomInfo, header: Block, set: &HashSet<Block>) -> Option<Plan> {
    if set.len() > 3 || set.len() < 2 || header == func.entry || func.blocks[header].lpad.is_some() || func.blocks[header].params.is_empty() {
        return None;
    }
    // The back block branches to the header. In the two-block form
    // it is the body; in the three-block frontend form a pure latch
    // (the iv increment) sits between body and header.
    let mut back_block: Option<Block> = None;
    for &b in set {
        if b == header || func.blocks[b].lpad.is_some() {
            continue;
        }
        if matches!(&func.blocks[b].term, Some(Terminator::Br { dest, .. }) if *dest == header) {
            if back_block.is_some() {
                return None;
            }
            back_block = Some(b);
        }
    }
    let back_block = back_block?;
    let body = if set.len() == 2 {
        back_block
    } else {
        let rest: Vec<Block> = set.iter().copied().filter(|&b| b != header && b != back_block).collect();
        if rest.len() != 1 {
            return None;
        }
        let body = rest[0];
        // Body falls through to the latch with no arguments, and
        // the latch itself is pure (no memory traffic of its own).
        if func.blocks[body].lpad.is_some() || !func.blocks[body].params.is_empty() || !func.blocks[back_block].params.is_empty() {
            return None;
        }
        match &func.blocks[body].term {
            Some(Terminator::Br { dest, args }) if *dest == back_block && args.is_empty() => {}
            _ => return None,
        }
        if func.blocks[back_block].insts.iter().any(|&i| !func.insts[i].kind.is_pure()) {
            return None;
        }
        body
    };
    // Latch: the back block branches back; exactly one header param
    // (the iv) is stepped by one, the rest thread through unchanged.
    let Terminator::Br { dest, args: back_args } = func.blocks[back_block].term.clone().unwrap_or(Terminator::Unreachable) else {
        return None;
    };
    if dest != header || back_args.len() != func.blocks[header].params.len() {
        return None;
    }
    let mut iv_index: Option<usize> = None;
    for (i, &p) in func.blocks[header].params.iter().enumerate() {
        let back = back_args[i];
        if back == p {
            continue;
        }
        let Def::Inst(back_inst) = func.values[back].def else { return None };
        let step_ok = match &func.insts[back_inst].kind {
            InstKind::Add(a, b) => (*a == p && int_const(func, *b).is_some_and(|(_, v)| v == 1)) || (*b == p && int_const(func, *a).is_some_and(|(_, v)| v == 1)),
            _ => false,
        };
        if !step_ok || iv_index.is_some() {
            return None;
        }
        iv_index = Some(i);
    }
    let iv_index = iv_index?;
    let iv = func.blocks[header].params[iv_index];
    let Ty::Int { bits: iv_bits } = func.values[iv].ty else { return None };
    if iv_bits != 32 && iv_bits != 64 {
        return None;
    }
    // Header: pure insts ending in `icmp` of iv against a bound.
    if func.blocks[header].insts.iter().any(|&i| !func.insts[i].kind.is_pure()) {
        return None;
    }
    let Terminator::CondBr {
        cond,
        then_block,
        else_block,
        then_args,
        else_args,
    } = func.blocks[header].term.clone().unwrap_or(Terminator::Unreachable)
    else {
        return None;
    };
    let Def::Inst(cond_inst) = func.values[cond].def else { return None };
    let InstKind::Icmp { pred, lhs, rhs } = func.insts[cond_inst].kind else { return None };
    // Normalize to the continue condition `iv < bound` (Slt/Ult);
    // either arm may be the continue arm.
    let (pred, bound, exit_then) = match (pred, lhs == iv, rhs == iv, then_block == body, else_block == body) {
        (IcmpPred::Slt, true, false, true, false) => (IcmpPred::Slt, rhs, false),
        (IcmpPred::Sgt, false, true, true, false) => (IcmpPred::Slt, lhs, false),
        (IcmpPred::Sge, true, false, false, true) => (IcmpPred::Slt, rhs, true),
        (IcmpPred::Sle, false, true, false, true) => (IcmpPred::Slt, lhs, true),
        (IcmpPred::Ult, true, false, true, false) => (IcmpPred::Ult, rhs, false),
        (IcmpPred::Ugt, false, true, true, false) => (IcmpPred::Ult, lhs, false),
        (IcmpPred::Uge, true, false, false, true) => (IcmpPred::Ult, rhs, true),
        (IcmpPred::Ule, false, true, false, true) => (IcmpPred::Ult, lhs, true),
        _ => return None,
    };
    // Bound is loop-invariant and iv is not the bound.
    match value_block(func, bound) {
        None => {}
        Some(b) if b != header && !set.contains(&b) => {}
        _ => return None,
    }
    let (exit, exit_args) = if exit_then { (then_block, then_args.clone()) } else { (else_block, else_args.clone()) };
    if exit == body || set.contains(&exit) || exit_args.len() != func.blocks[exit].params.len() {
        return None;
    }
    // Exit arguments: the iv (replaced by bound/init at the rewrite),
    // another threaded header param (forwarded through the
    // preheader), or values defined outside the loop.
    for &a in &exit_args {
        let ok = a == iv
            || func.blocks[header].params.contains(&a)
            || match value_block(func, a) {
                None => true,
                Some(b) => !set.contains(&b),
            };
        if !ok {
            return None;
        }
    }
    // Body: exactly one plain load feeding one plain store, every
    // other instruction pure.
    let mut load: Option<(Value, Value)> = None; // (addr, result)
    let mut store: Option<(Value, Value)> = None; // (addr, val)
    for &inst in &func.blocks[body].insts {
        match &func.insts[inst].kind {
            InstKind::Load { addr, flags } => {
                if load.is_some() || flags.volatile {
                    return None;
                }
                load = Some((*addr, func.insts[inst].result?));
            }
            InstKind::Store { addr, val, flags } => {
                if store.is_some() || flags.volatile {
                    return None;
                }
                store = Some((*addr, *val));
            }
            kind if kind.is_pure() => {}
            _ => return None,
        }
    }
    let (src_addr, load_result) = load?;
    let (dst_addr, store_val) = store?;
    // The stored value is the loaded value, through bitcasts only;
    // nothing else in the loop may read the chain.
    let mut chain: HashSet<Value> = HashSet::from([load_result]);
    let mut cur = store_val;
    while cur != load_result {
        let Def::Inst(i) = func.values[cur].def else { return None };
        match func.insts[i].kind {
            InstKind::Bitcast(inner) => {
                chain.insert(cur);
                cur = inner;
            }
            _ => return None,
        }
    }
    let mut bad_use = false;
    for &b in set {
        for &inst in &func.blocks[b].insts {
            let is_chain_bitcast = matches!(func.insts[inst].kind, InstKind::Bitcast(_)) && func.insts[inst].result.is_some_and(|r| chain.contains(&r));
            func.insts[inst].kind.for_each_operand(&mut |v| {
                if chain.contains(&v) && !is_chain_bitcast {
                    // The store's value operand is the one legal sink.
                    let is_store_val = matches!(&func.insts[inst].kind, InstKind::Store { val, .. } if *val == v);
                    if !is_store_val {
                        bad_use = true;
                    }
                }
            });
        }
    }
    if bad_use {
        return None;
    }
    // Element shape: load/store addresses share one pointee type.
    let Ty::Ptr { pointee, .. } = func.values[src_addr].ty.clone() else { return None };
    if func.values[dst_addr].ty != func.values[src_addr].ty {
        return None;
    }
    let esz = pointee.size_bytes();
    if esz == 0 || func.values[load_result].ty.size_bytes() != esz || func.values[store_val].ty.size_bytes() != esz {
        return None;
    }
    // Global address materializations are loop-invariant even when
    // the frontend emits them inside the body (LICM would hoist
    // them later); affine analysis must see through them.
    let in_loop = |v: Value| matches!(value_block(func, v), Some(b) if set.contains(&b)) && !is_global_materialization(func, v);
    let src = affine_of_with_inv(func, src_addr, iv, in_loop);
    let dst = affine_of_with_inv(func, dst_addr, iv, in_loop);
    let src = src?;
    let dst = dst?;
    for aff in [&src, &dst] {
        if aff.iv_coeff != esz as i64 || aff.base_off != 0 || aff.inv.is_some() || (aff.root.is_none() && aff.root_int.is_none()) {
            return None;
        }
    }
    // Entry edges into the header must be ordinary arg-carrying
    // edges (the rewrite retargets them at the new preheader).
    let mut entries: Vec<Block> = Vec::new();
    for &pred in &dom.preds[header.index()] {
        if !set.contains(&pred) && !entries.contains(&pred) {
            entries.push(pred);
        }
    }
    if entries.is_empty() {
        return None;
    }
    // Entry predecessors must be unconditional branches: the
    // rewrite appends the call setup to the predecessor and ends
    // it with the guard branch, which a conditional or invoke
    // terminator cannot host.
    let nparams = func.blocks[header].params.len();
    for &pred in &entries {
        let ok = matches!(&func.blocks[pred].term, Some(Terminator::Br { dest, args }) if *dest == header && args.len() == nparams);
        if !ok {
            return None;
        }
    }
    // Disjointness: distinct known objects. Roots may be header
    // params (LICM-hoisted bases); resolve those through the entry
    // edges, whose arguments must all agree.
    let root_value = |aff: &Affine| aff.root_int.or(aff.root).expect("checked above");
    let src_obj = root_object(func, header, &entries, root_value(&src))?;
    let dst_obj = root_object(func, header, &entries, root_value(&dst))?;
    match (src_obj, dst_obj) {
        (Object::Known(_), Object::Known(_)) if src_obj.base_value() != dst_obj.base_value() => {}
        _ => return None,
    }
    Some(Plan {
        header,
        exit,
        iv_index,
        pred,
        bound,
        src,
        dst,
        elem_size: esz as i64,
        exit_args: exit_args.into_iter().collect(),
        entries,
    })
}

fn apply(func: &mut Function, memcpy: Extern, plan: &Plan) {
    let header_params: Vec<Value> = func.blocks[plan.header].params.clone();
    let iv = header_params[plan.iv_index];
    let iv_ty = func.values[iv].ty.clone();
    let iv_bits = match iv_ty {
        Ty::Int { bits } => bits,
        _ => unreachable!("analyze checked"),
    };
    let signed = plan.pred == IcmpPred::Slt;

    // The rewrite computes the call arguments at the end of each
    // entry predecessor and branches around the call when the loop
    // would not execute. No new parameterized blocks: the call
    // block per predecessor is parameterless, so later block
    // merging cannot strand arguments.
    let map_args = |edge_args: &[Value], iv_replacement: Value| -> smallvec::SmallVec<[Value; 4]> {
        plan.exit_args
            .iter()
            .map(|&a| {
                if a == iv {
                    iv_replacement
                } else if let Some(j) = header_params.iter().position(|&p| p == a) {
                    edge_args[j]
                } else {
                    a
                }
            })
            .collect()
    };

    for &pred in &plan.entries {
        let edge_args: Vec<Value> = match &func.blocks[pred].term {
            Some(Terminator::Br { args, .. }) => args.iter().copied().collect(),
            _ => unreachable!("analyze restricts entries to Br edges"),
        };
        let init = edge_args[plan.iv_index];
        let extend = |func: &mut Function, v: Value| -> Value {
            if iv_bits == 64 {
                v
            } else if signed {
                push_inst(func, pred, InstKind::Sext(v), Ty::int(64))
            } else {
                push_inst(func, pred, InstKind::Zext(v), Ty::int(64))
            }
        };
        let init64 = extend(func, init);
        let bound64 = extend(func, plan.bound);
        let len = push_inst(func, pred, InstKind::Sub(bound64, init64), Ty::int(64));
        let dst_base = base_int_in_entry(func, pred, &header_params, &edge_args, &plan.dst);
        let src_base = base_int_in_entry(func, pred, &header_params, &edge_args, &plan.src);
        let dst = affine_address(func, pred, dst_base, init64, plan.elem_size);
        let src = affine_address(func, pred, src_base, init64, plan.elem_size);
        let guard = push_inst(
            func,
            pred,
            InstKind::Icmp {
                pred: plan.pred,
                lhs: init,
                rhs: plan.bound,
            },
            Ty::Bool,
        );

        let do_call = func.push_block(vec![]);
        let ret_ty = Ty::ptr(Ty::int(8));
        let args = smallvec::smallvec![dst, src, len];
        let call_result = func.values.push(ValueData {
            ty: ret_ty,
            def: Def::Inst(crate::ir::Inst::from_usize(func.insts.len())),
        });
        let call_inst = func.insts.push(InstData {
            block: do_call,
            kind: InstKind::CallExtern { target: memcpy, args },
            result: Some(call_result),
            loc: None,
        });
        func.values[call_result].def = Def::Inst(call_inst);
        func.blocks[do_call].insts.push(call_inst);
        func.blocks[do_call].term = Some(Terminator::Br {
            dest: plan.exit,
            args: map_args(&edge_args, plan.bound),
        });
        func.blocks[pred].term = Some(Terminator::CondBr {
            cond: guard,
            then_block: do_call,
            else_block: plan.exit,
            then_args: smallvec::smallvec![],
            else_args: map_args(&edge_args, init),
        });
    }
}

/// The affine base as an i64 address, recomputed in an entry
/// predecessor. The root value itself may be materialized inside
/// the loop body (the frontend re-emits global addresses per
/// iteration), where the rewrite orphans it — so rebuild it here:
/// through the entry edge's argument for header params, a fresh
/// `GlobalAddr` for globals, or the (dominating) value as-is.
fn base_int_in_entry(func: &mut Function, block: Block, header_params: &[Value], edge_args: &[Value], aff: &Affine) -> Value {
    let (root_val, want_int) = match aff.root_int {
        Some(v) => (v, true),
        None => (aff.root.expect("analyze checked"), false),
    };
    if let Some(j) = header_params.iter().position(|&p| p == root_val) {
        let p = edge_args[j];
        return if want_int { p } else { push_inst(func, block, InstKind::PtrToInt(p), Ty::int(64)) };
    }
    if let Some((global, gty)) = global_addr_of(func, root_val) {
        let ga = push_inst(func, block, InstKind::GlobalAddr { global }, gty);
        return push_inst(func, block, InstKind::PtrToInt(ga), Ty::int(64));
    }
    if want_int {
        root_val
    } else {
        push_inst(func, block, InstKind::PtrToInt(root_val), Ty::int(64))
    }
}

fn global_addr_of(func: &Function, v: Value) -> Option<(crate::ir::Global, Ty)> {
    match &func.values[v].def {
        Def::Inst(i) => match &func.insts[*i].kind {
            InstKind::GlobalAddr { global } => Some((*global, func.values[v].ty.clone())),
            InstKind::PtrToInt(inner) | InstKind::Bitcast(inner) | InstKind::IntToPtr(inner) => global_addr_of(func, *inner),
            _ => None,
        },
        _ => None,
    }
}

/// `base + init * elem_size` as a pointer, computed in `block`.
fn affine_address(func: &mut Function, block: Block, base: Value, init64: Value, elem_size: i64) -> Value {
    let scaled = match elem_size {
        1 => init64,
        c if c > 0 && (c as u64).is_power_of_two() => {
            let k = push_const(func, 64, c.trailing_zeros() as i128);
            push_inst(func, block, InstKind::Shl(init64, k), Ty::int(64))
        }
        c => {
            let k = push_const(func, 64, c as i128);
            push_inst(func, block, InstKind::Mul(init64, k), Ty::int(64))
        }
    };
    let addr = push_inst(func, block, InstKind::Add(base, scaled), Ty::int(64));
    push_inst(func, block, InstKind::IntToPtr(addr), Ty::ptr(Ty::int(8)))
}

fn push_const(func: &mut Function, bits: u32, value: i128) -> Value {
    func.push_const(Const::Int { bits, value })
}

fn push_inst(func: &mut Function, block: Block, kind: InstKind, ty: Ty) -> Value {
    let result = func.values.push(ValueData {
        ty,
        def: Def::Inst(crate::ir::Inst::from_usize(func.insts.len())),
    });
    let inst = func.insts.push(InstData {
        block,
        kind,
        result: Some(result),
        loc: None,
    });
    func.values[result].def = Def::Inst(inst);
    func.blocks[block].insts.push(inst);
    result
}

#[cfg(test)]
mod tests;
