//! Loop-idiom recognition: a unit-stride copy loop becomes a
//! `memcpy` call, and a unit-stride fill loop (`dst[i] = c`) becomes
//! a `memset` call.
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
use super::memory::MemoryObject;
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
    /// `Some` for a fill loop (`dst[i] = fill`): the loop-invariant
    /// stored value, and `src` is `None`. `None` for a copy loop.
    fill: Option<Value>,
    /// Index of the induction variable among the header params.
    /// Other params thread through unchanged (LICM-hoisted bases).
    iv_index: usize,
    /// Index of a second stepped-by-one param addressing the
    /// destination (`dst[pos++] = src[i]`), if any.
    dst_iv_index: Option<usize>,
    /// The iv/cursor phis are read outside the loop (not only via
    /// exit args): `apply` remaps those reads to the phis' final
    /// values (single-entry loops only).
    remap_outside: bool,
    /// Normalized continue predicate (`iv < bound`): Slt or Ult.
    pred: IcmpPred,
    bound: Value,
    src: Option<Affine>,
    dst: Affine,
    elem_size: i64,
    /// Exit-edge arguments of the header arm that leaves the loop.
    exit_args: Vec<Value>,
    entries: Vec<Block>,
}

fn apply_one(module: &mut Module) -> bool {
    let realloc_externs: HashSet<crate::ir::Extern> = module
        .externs
        .iter_enumerated()
        .filter(|(_, e)| e.name == "realloc")
        .map(|(id, _)| id)
        .collect();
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
                    && let Some(plan) = analyze(func, &dom, *header, set, &realloc_externs)
                {
                    found = Some(plan);
                    break;
                }
            }
            found
        };
        if let Some(plan) = plan {
            let target = if plan.fill.is_some() { memset_extern(module) } else { memcpy_extern(module) };
            apply(&mut module.funcs[func_id], target, &plan);
            return true;
        }
    }
    false
}

fn memset_extern(module: &mut Module) -> Extern {
    if let Some((id, _)) = module.externs.iter_enumerated().find(|(_, e)| e.name == "memset" || e.name == "__memset") {
        return id;
    }
    let sig = Signature::new(vec![Ty::ptr(Ty::int(8)), Ty::int(32), Ty::int(64)], Ty::ptr(Ty::int(8)));
    module.push_extern("memset", sig)
}

fn memcpy_extern(module: &mut Module) -> Extern {
    if let Some((id, _)) = module.externs.iter_enumerated().find(|(_, e)| e.name == "memcpy" || e.name == "__memcpy") {
        return id;
    }
    let sig = Signature::new(vec![Ty::ptr(Ty::int(8)), Ty::ptr(Ty::int(8)), Ty::int(64)], Ty::ptr(Ty::int(8)));
    module.push_extern("memcpy", sig)
}

/// One possible allocation site (or opaque origin) behind a root.
#[derive(Clone, Copy, PartialEq, Eq)]
enum BaseKind {
    /// A specific stack/global allocation.
    Known,
    /// A malloc/realloc result: fresh storage at that call.
    Heap,
    /// Anything else (a parameter, a load): may alias anything.
    Opaque,
}

/// The set of possible bases behind `v`, expanding block params
/// (phis) to their incoming values. `None` when an incoming edge
/// carries no argument to expand through.
fn root_bases(func: &Function, v: Value, realloc_externs: &HashSet<crate::ir::Extern>) -> Option<Vec<(Value, BaseKind)>> {
    fn push(out: &mut Vec<(Value, BaseKind)>, item: (Value, BaseKind)) {
        if !out.contains(&item) {
            out.push(item);
        }
    }
    fn go(func: &Function, v: Value, stack: &mut Vec<Value>, out: &mut Vec<(Value, BaseKind)>, realloc_externs: &HashSet<crate::ir::Extern>) -> Option<()> {
        // `realloc(p)` storage is `p`'s storage or a fresh block:
        // both possible bases count for disjointness.
        let mut call_v = v;
        loop {
            match &func.values[call_v].def {
                Def::Inst(inst) if matches!(func.insts[*inst].kind, InstKind::Bitcast(_) | InstKind::PtrToInt(_) | InstKind::IntToPtr(_)) => {
                    let mut inner = call_v;
                    func.insts[*inst].kind.for_each_operand(&mut |o| inner = o);
                    if inner == call_v {
                        break;
                    }
                    call_v = inner;
                }
                _ => break,
            }
        }
        if let Def::Inst(inst) = func.values[call_v].def
            && let InstKind::CallExtern { target, args } = &func.insts[inst].kind
            && realloc_externs.contains(target)
            && !args.is_empty()
        {
            let old = args[0];
            go(func, old, stack, out, realloc_externs)?;
            push(out, (call_v, BaseKind::Heap));
            return Some(());
        }
        if let Some((obj, _)) = resolve(func, v) {
            let (base, kind) = match obj {
                Object::Known(MemoryObject::Heap(b)) => (b, BaseKind::Heap),
                Object::Known(_) => (obj.base_value(), BaseKind::Known),
                Object::Opaque(b) => (b, BaseKind::Opaque),
            };
            if kind == BaseKind::Opaque && matches!(func.values[base].def, Def::Param(..)) {
                return go_param(func, base, stack, out, realloc_externs);
            }
            push(out, (base, kind));
            return Some(());
        }
        if matches!(func.values[v].def, Def::Param(..)) {
            return go_param(func, v, stack, out, realloc_externs);
        }
        push(out, (v, BaseKind::Opaque));
        Some(())
    }
    fn go_param(func: &Function, p: Value, stack: &mut Vec<Value>, out: &mut Vec<(Value, BaseKind)>, realloc_externs: &HashSet<crate::ir::Extern>) -> Option<()> {
        let Def::Param(block, idx) = func.values[p].def else {
            push(out, (p, BaseKind::Opaque));
            return Some(());
        };
        if block == func.entry {
            push(out, (p, BaseKind::Opaque));
            return Some(());
        }
        if stack.contains(&p) {
            // Cycle back-edge: the least fixpoint contributes the
            // allocation sites reachable without it (a realloc phi
            // re-entering itself still yields {malloc, realloc}).
            return Some(());
        }
        stack.push(p);
        let mut any = false;
        for pred in func.blocks.iter() {
            let Some(term) = &pred.term else { continue };
            let mut edges: Vec<(Block, Option<&[Value]>)> = Vec::new();
            match term {
                Terminator::Br { dest, args } => edges.push((*dest, Some(args))),
                Terminator::CondBr { then_block, then_args, else_block, else_args, .. } => {
                    edges.push((*then_block, Some(then_args)));
                    edges.push((*else_block, Some(else_args)));
                }
                Terminator::Invoke { normal, normal_args, .. } => edges.push((*normal, Some(normal_args))),
                Terminator::Switch { cases, default, .. } => {
                    for (_, dest) in cases {
                        edges.push((*dest, None));
                    }
                    edges.push((*default, None));
                }
                _ => {}
            }
            for (dest, args) in edges {
                if dest != block {
                    continue;
                }
                any = true;
                let arg = args.and_then(|a| a.get(idx as usize).copied())?;
                go(func, arg, stack, out, realloc_externs)?;
            }
        }
        stack.pop();
        if !any {
            push(out, (p, BaseKind::Opaque));
        }
        Some(())
    }
    let mut out = Vec::new();
    go(func, v, &mut Vec::new(), &mut out, realloc_externs)?;
    if out.is_empty() {
        push(&mut out, (v, BaseKind::Opaque));
    }
    Some(out)
}

/// Whether two base sets prove disjoint ranges: no shared base, and
/// either every base on both sides is a specific allocation, or one
/// side consists solely of fresh heap allocations (which cannot
/// overlap a pointer that does not derive from them).
fn bases_disjoint(a: &[(Value, BaseKind)], b: &[(Value, BaseKind)]) -> bool {
    if a.iter().any(|(v, _)| b.iter().any(|(w, _)| v == w)) {
        return false;
    }
    let all_known = |s: &[(Value, BaseKind)]| s.iter().all(|(_, k)| *k != BaseKind::Opaque);
    let all_heap = |s: &[(Value, BaseKind)]| s.iter().all(|(_, k)| *k == BaseKind::Heap);
    (all_known(a) && all_known(b)) || all_heap(a) || all_heap(b)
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

fn analyze(func: &Function, dom: &DomInfo, header: Block, set: &HashSet<Block>, realloc_externs: &HashSet<crate::ir::Extern>) -> Option<Plan> {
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
    // Stepped params: the induction variable (identified by the
    // header compare below) plus at most one more that also steps
    // by one -- a destination cursor (`dst[pos++] = src[i]`), whose
    // final value is its init plus the trip count.
    let mut stepped: Vec<usize> = Vec::new();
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
        if !step_ok {
            return None;
        }
        stepped.push(i);
    }
    if stepped.len() > 2 {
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
    // The induction variable is the stepped param the compare tests.
    let iv_index = *stepped.iter().find(|&&i| func.blocks[header].params[i] == lhs || func.blocks[header].params[i] == rhs)?;
    let iv = func.blocks[header].params[iv_index];
    let Ty::Int { bits: iv_bits } = func.values[iv].ty else { return None };
    if iv_bits != 32 && iv_bits != 64 {
        return None;
    }
    let dst_iv_index = stepped.iter().copied().find(|&i| i != iv_index);
    if let Some(j) = dst_iv_index {
        match func.values[func.blocks[header].params[j]].ty {
            Ty::Int { bits } if bits == iv_bits => {}
            _ => return None,
        }
    }
    // Uses of the iv (and destination cursor) phis outside the loop
    // must flow through the exit edge's arguments, or -- with a
    // single entry edge -- be remapped by `apply` to the phi's
    // final value (bound / init+trip), selected on the guard for
    // the zero-trip path. Anything else would read the stale
    // first-iteration phi value after the rewrite.
    let mut outside_uses = false;
    for &phi in [Some(iv), dst_iv_index.map(|j| func.blocks[header].params[j])].iter().flatten() {
        for (bi, block) in func.blocks.iter().enumerate() {
            if set.contains(&crate::ir::Block::from_usize(bi)) {
                continue;
            }
            for &inst in &block.insts {
                func.insts[inst].kind.for_each_operand(&mut |o| outside_uses |= o == phi);
            }
            if let Some(term) = &block.term {
                term.for_each_operand(&mut |o| outside_uses |= o == phi);
            }
        }
    }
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
    let (dst_addr, store_val) = store?;
    // Copy loops store the loaded value (through bitcasts only);
    // fill loops store a loop-invariant byte and have no load.
    let fill = load.is_none();
    let esz;
    if let Some((src_addr, load_result)) = load {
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
    esz = pointee.size_bytes();
    if esz == 0 || func.values[load_result].ty.size_bytes() != esz || func.values[store_val].ty.size_bytes() != esz {
        return None;
    }
    } else {
        // Fill loop: byte stores of a loop-invariant `i8` (a
        // constant, a threaded header param, or a value defined
        // outside the loop). Wider elements stay a loop: `memset`
        // would need every byte of the stored value equal.
        let Ty::Ptr { pointee, .. } = func.values[dst_addr].ty.clone() else { return None };
        esz = pointee.size_bytes();
        if esz != 1 || func.values[store_val].ty != Ty::int(8) {
            return None;
        }
        let invariant = func.blocks[header].params.contains(&store_val)
            || match value_block(func, store_val) {
                None => true,
                Some(b) => !set.contains(&b),
            };
        if !invariant {
            return None;
        }
    }
    // Global address materializations are loop-invariant even when
    // the frontend emits them inside the body (LICM would hoist
    // them later); affine analysis must see through them.
    let in_loop = |v: Value| matches!(value_block(func, v), Some(b) if set.contains(&b)) && !is_global_materialization(func, v);
    let dst_iv = dst_iv_index.map_or(iv, |j| func.blocks[header].params[j]);
    let dst = affine_of_with_inv(func, dst_addr, dst_iv, in_loop)?;
    if dst.iv_coeff != esz as i64 || dst.base_off != 0 || dst.inv.is_some() || (dst.root.is_none() && dst.root_int.is_none()) {
        return None;
    }
    let src = match load {
        Some((src_addr, _)) => {
            let src = affine_of_with_inv(func, src_addr, iv, in_loop)?;
            if src.iv_coeff != esz as i64 || src.base_off != 0 || src.inv.is_some() || (src.root.is_none() && src.root_int.is_none()) {
                return None;
            }
            Some(src)
        }
        None => None,
    };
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
    // Disjointness (copy loops only): distinct known objects.
    // Roots may be header params (LICM-hoisted bases); resolve
    // those through the entry edges, whose arguments must all agree.
    if let Some(src) = &src {
        let root_value = |aff: &Affine| aff.root_int.or(aff.root).expect("checked above");
        // Disjointness over allocation-site sets (see `root_bases`).
        let (src_bases, dst_bases) = (root_bases(func, root_value(src), realloc_externs), root_bases(func, root_value(&dst), realloc_externs));
        let (Some(src_bases), Some(dst_bases)) = (&src_bases, &dst_bases) else {
            return None;
        };
        let disjoint = bases_disjoint(src_bases, dst_bases);
        if !disjoint {
            return None;
        }
    }
    // Phi final-value remapping (see `apply`) needs the single
    // entry's computed final values to dominate every outside use.
    if outside_uses && entries.len() != 1 {
        return None;
    }
    Some(Plan {
        header,
        exit,
        fill: fill.then_some(store_val),
        iv_index,
        dst_iv_index,
        remap_outside: outside_uses,
        pred,
        bound,
        src,
        dst,
        elem_size: esz as i64,
        exit_args: exit_args.into_iter().collect(),
        entries,
    })
}

fn apply(func: &mut Function, target: Extern, plan: &Plan) {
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
    let dst_iv = plan.dst_iv_index.map(|j| header_params[j]);
    let map_args = |edge_args: &[Value], iv_replacement: Value, dst_replacement: Option<Value>| -> smallvec::SmallVec<[Value; 4]> {
        plan.exit_args
            .iter()
            .map(|&a| {
                if a == iv {
                    iv_replacement
                } else if Some(a) == dst_iv {
                    dst_replacement.expect("cursor replacement supplied")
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
        // The induction variable counts elements; memcpy wants bytes.
        let len_elems = push_inst(func, pred, InstKind::Sub(bound64, init64), Ty::int(64));
        let len = if plan.elem_size == 1 {
            len_elems
        } else {
            let esz = push_const(func, 64, plan.elem_size as i128);
            push_inst(func, pred, InstKind::Mul(len_elems, esz), Ty::int(64))
        };
        // Destination cursor: addresses and exits from its own init.
        let dst_init = plan.dst_iv_index.map_or(init, |j| edge_args[j]);
        let dst_init64 = extend(func, dst_init);
        let dst_final = plan.dst_iv_index.map(|_| {
            let trip = push_inst(func, pred, InstKind::Sub(plan.bound, init), iv_ty.clone());
            push_inst(func, pred, InstKind::Add(dst_init, trip), iv_ty.clone())
        });
        let dst_base = base_int_in_entry(func, pred, &header_params, &edge_args, &plan.dst);
        let dst = affine_address(func, pred, dst_base, dst_init64, plan.elem_size);
        // Second argument: the source base for a copy, or the fill
        // byte (zero-extended to the `int` parameter) for a fill. A
        // fill value that is a header param threads through this
        // entry edge; anything else dominates the predecessor.
        let mid = match (plan.src.as_ref(), plan.fill) {
            (Some(src_aff), None) => {
                let src_base = base_int_in_entry(func, pred, &header_params, &edge_args, src_aff);
                affine_address(func, pred, src_base, init64, plan.elem_size)
            }
            (None, Some(fill)) => {
                let byte = match header_params.iter().position(|&p| p == fill) {
                    Some(j) => edge_args[j],
                    None => fill,
                };
                match func.values[byte].ty {
                    Ty::Int { bits: 32 } => byte,
                    Ty::Int { bits } if bits < 32 => push_inst(func, pred, InstKind::Zext(byte), Ty::int(32)),
                    _ => unreachable!("analyze checked the fill width"),
                }
            }
            _ => unreachable!("analyze sets exactly one of src/fill"),
        };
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
        if plan.remap_outside {
            // Phi final values for outside reads: bound/init+trip
            // when the loop ran, the inits when it did not.
            let iv_final = push_inst(
                func,
                pred,
                InstKind::Select {
                    cond: guard,
                    then_val: plan.bound,
                    else_val: init,
                },
                iv_ty.clone(),
            );
            let dst_final_sel = dst_final.map(|df| {
                push_inst(
                    func,
                    pred,
                    InstKind::Select {
                        cond: guard,
                        then_val: df,
                        else_val: dst_init,
                    },
                    iv_ty.clone(),
                )
            });
            let mut map: std::collections::HashMap<Value, Value> = [(iv, iv_final)].into_iter().collect();
            if let (Some(p), Some(df)) = (dst_iv, dst_final_sel) {
                map.insert(p, df);
            }
            func.remap_operands(&map);
        }

        let do_call = func.push_block(vec![]);
        let ret_ty = Ty::ptr(Ty::int(8));
        let args = smallvec::smallvec![dst, mid, len];
        let call_result = func.values.push(ValueData {
            ty: ret_ty,
            def: Def::Inst(crate::ir::Inst::from_usize(func.insts.len())),
        });
        let call_inst = func.insts.push(InstData {
            block: do_call,
            kind: InstKind::CallExtern { target, args },
            result: Some(call_result),
            loc: None,
        });
        func.values[call_result].def = Def::Inst(call_inst);
        func.blocks[do_call].insts.push(call_inst);
        func.blocks[do_call].term = Some(Terminator::Br {
            dest: plan.exit,
            args: map_args(&edge_args, plan.bound, dst_final),
        });
        func.blocks[pred].term = Some(Terminator::CondBr {
            cond: guard,
            then_block: do_call,
            else_block: plan.exit,
            then_args: smallvec::smallvec![],
            else_args: map_args(&edge_args, init, Some(dst_init)),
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
