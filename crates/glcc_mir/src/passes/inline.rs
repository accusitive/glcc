//! Function inlining.

use crate::ir::{Block, Def, InstKind, Module, Terminator, Value};
use crate::pass::ModulePass;

use super::{DomInfo, licm};

/// Inline direct calls.
///
/// Two tiers share one mechanism:
///
/// - Heuristic: small callees up to `max_insts` inline whether or not
///   they are marked `inline`. Calls inside a natural loop get the
///   larger `max_hot_insts` budget, and a callee with a single call
///   site gets `max_single_insts`: neither duplicates code, so the
///   usual size limit would under-inline them.
/// - Keyword: callees with `Function::inline` (the C `inline` hint
///   from the frontend) inline up to `max_inline_insts`, including
///   multi-block bodies via return-block rewiring through block
///   params. `Function::force_inline` (MSVC `__forceinline`) drops
///   the size budget entirely.
///
/// Refuses variadic callees, (mutually) recursive calls, frame-bound
/// `Va*` or `GetFramePointer` bodies, and arity/void mismatches.
#[derive(Debug, Clone)]
pub struct Inline {
    pub max_insts: usize,
    pub max_hot_insts: usize,
    pub max_single_insts: usize,
    pub max_inline_insts: usize,
    /// Restrict the single-call-site budget to internal callees.
    /// Inlining an external single-use callee duplicates its body
    /// (the standalone copy must stay), which only pays at speed
    /// levels; size levels set this so their budget cannot grow code.
    pub single_local_only: bool,
}

impl Default for Inline {
    fn default() -> Self {
        Inline::small()
    }
}

impl Inline {
    pub fn small() -> Self {
        Inline {
            max_insts: 128,
            max_hot_insts: 192,
            max_single_insts: 384,
            max_inline_insts: 256,
            single_local_only: false,
        }
    }

    /// `-O1` budgets: modest heuristic inlining, no hot allowance.
    pub fn one() -> Self {
        Inline {
            max_insts: 32,
            max_hot_insts: 48,
            max_single_insts: 96,
            max_inline_insts: 128,
            single_local_only: false,
        }
    }

    /// `-O3` budgets: roughly double `-O2` across the board.
    pub fn large() -> Self {
        Inline {
            max_insts: 128,
            max_hot_insts: 192,
            max_single_insts: 384,
            max_inline_insts: 512,
            single_local_only: false,
        }
    }

    /// `-Os` budgets: only tiny bodies duplicate across sites, and
    /// the single-call-site budget applies to internal callees whose
    /// standalone copy the dead-item sweep then removes.
    pub fn size() -> Self {
        Inline {
            max_insts: 12,
            max_hot_insts: 0,
            max_single_insts: 192,
            max_inline_insts: 64,
            single_local_only: true,
        }
    }

    /// `-Oz` budgets: tighter duplication budgets than `-Os`, but a
    /// larger single-use budget -- inlining an internal callee used
    /// once cannot grow the module (its copy is swept), so spending
    /// there is free at any size level.
    pub fn min_size() -> Self {
        Inline {
            max_insts: 8,
            max_hot_insts: 0,
            max_single_insts: 384,
            max_inline_insts: 32,
            single_local_only: true,
        }
    }

    /// Keyword-only inlining: no heuristic budget, so plain calls
    /// never inline while `inline`-marked callees still do. The
    /// driver uses this at `-O0`.
    pub fn inline_only() -> Self {
        Inline {
            max_insts: 0,
            max_hot_insts: 0,
            max_single_insts: 0,
            max_inline_insts: 256,
            single_local_only: false,
        }
    }
}

impl ModulePass for Inline {
    fn name(&self) -> &'static str {
        "inline"
    }

    fn run(&mut self, module: &mut Module) -> bool {
        // Inlining a callee can introduce its own call sites into the
        // caller; sweep again until no call can be inlined. Without
        // this, a `force_inline` helper reached only through another
        // callee's body survives, and its standalone copy must then
        // compile (kernel headers rely on such helpers never existing).
        let mut any = false;
        while self.run_once(module) {
            any = true;
        }
        any
    }
}

impl Inline {
    pub(super) fn run_once(&mut self, module: &mut Module) -> bool {
        let recursive = recursive_funcs(module);
        let mut changed = false;
        let mut call_counts = vec![0usize; module.funcs.len()];
        for func in module.funcs.iter() {
            for block in func.blocks.iter() {
                for inst in &block.insts {
                    if let InstKind::Call { callee, .. } = &func.insts[*inst].kind {
                        call_counts[callee.index()] += 1;
                    }
                }
            }
        }
        let func_ids: Vec<_> = (0..module.funcs.len()).map(crate::ir::Func::from_usize).collect();
        for caller_id in func_ids {
            // Collect call sites up front, then re-derive each site's
            // block/args/result at processing time: inlining one site
            // (especially multi-block, which splits the block) moves
            // later sites, so stored blocks go stale.
            let sites: Vec<crate::ir::Inst> = module.funcs[caller_id]
                .blocks
                .iter()
                .flat_map(|b| b.insts.clone())
                .filter(|inst| matches!(module.funcs[caller_id].insts[*inst].kind, InstKind::Call { .. }))
                .collect();
            if sites.is_empty() {
                continue;
            }
            let reachable = module.funcs[caller_id].reachable_blocks();
            let dom = DomInfo::compute(&module.funcs[caller_id], &reachable);
            let hot_blocks: std::collections::HashSet<Block> = licm::natural_loops(&module.funcs[caller_id], &dom).into_iter().flat_map(|(_, blocks)| blocks).collect();
            for site in sites {
                let (block, callee, args, result) = {
                    let caller = &module.funcs[caller_id];
                    if site.index() >= caller.insts.len() {
                        continue;
                    }
                    let data = &caller.insts[site];
                    // The site may have been removed by an earlier
                    // inlining in this same sweep.
                    if !caller.blocks[data.block].insts.contains(&site) {
                        continue;
                    }
                    match &data.kind {
                        InstKind::Call { callee, args } => (data.block, *callee, args.iter().copied().collect::<Vec<_>>(), data.result),
                        _ => continue,
                    }
                };
                if callee.index() >= module.funcs.len() || callee == caller_id {
                    continue;
                }
                // Any member of a recursive cycle is off limits. Checking
                // only the immediate caller lets a cycle (A calls B, B
                // calls A) be copied into a third caller forever: each
                // round duplicates the body and reintroduces the other
                // member's call.
                if recursive[callee.index()] {
                    continue;
                }
                // Hard opt-outs: `noinline` is honored as written, and
                // inlining a `setjmp` call site into this caller would
                // move the re-entry point with it without marking the
                // caller, whose promoted slots are then stale after
                // `longjmp`.
                // A weak definition is the fallback for a strong override
                // in another translation unit (the kernel's
                // `vmemmap_set_pmd`), so the call must stay symbolic.
                if module.funcs[callee].noinline || module.funcs[callee].returns_twice || module.funcs[callee].weak {
                    if std::env::var_os("GLCC_INLDBG").is_some() {
                        eprintln!("INLDBG skip noinline/rtw/weak {}", module.funcs[callee].name);
                    }
                    continue;
                }
                let marked = module.funcs[callee].inline;
                let total: usize = module.funcs[callee].blocks.iter().map(|b| b.insts.len()).sum();
                // `force_inline` (MSVC `__forceinline`) drops the
                // cost/benefit analysis: no size budget, only the
                // structural refusals above and in `callee_eligible`.
                let limit = if module.funcs[callee].force_inline {
                    usize::MAX
                } else if marked {
                    self.max_inline_insts
                } else if call_counts[callee.index()] == 1 && !(self.single_local_only && !module.funcs[callee].local) {
                    self.max_single_insts
                } else if hot_blocks.contains(&block) {
                    self.max_hot_insts
                } else {
                    self.max_insts
                };
                if total > limit {
                    if std::env::var_os("GLCC_INLDBG").is_some() {
                        eprintln!("INLDBG skip budget {} total {} limit {}", module.funcs[callee].name, total, limit);
                    }
                    continue;
                }
                let single_block = module.funcs[callee].blocks.len() == 1;
                if !callee_eligible(module, caller_id, callee, &args, result) {
                    if std::env::var_os("GLCC_INLDBG").is_some() {
                        eprintln!("INLDBG skip ineligible {} -> {}", module.funcs[caller_id].name, module.funcs[callee].name);
                    }
                    continue;
                }
                if single_block {
                    if inline_single_block(module, caller_id, site, block, callee, &args, result) {
                        changed = true;
                    } else if std::env::var_os("GLCC_INLDBG").is_some() {
                        eprintln!("INLDBG single failed {}", module.funcs[callee].name);
                    }
                } else if inline_multi_block(module, caller_id, site, callee, &args, result) {
                    changed = true;
                } else if std::env::var_os("GLCC_INLDBG").is_some() {
                    eprintln!("INLDBG multi failed {}", module.funcs[callee].name);
                }
            }
        }
        changed
    }
}

/// Whether a callee may inline into a caller at all (before the
/// single/multi-block split): no variadics, no frame-bound `Va*`
/// bodies, no direct or mutual recursion, matching arity, matching
/// voidness, every block terminated, and at least one `Return`.
fn callee_eligible(module: &Module, caller: crate::ir::Func, callee: crate::ir::Func, args: &[Value], result: Option<Value>) -> bool {
    let f = &module.funcs[callee];
    if f.sig.variadic {
        return false;
    }
    if f.blocks[f.entry].params.len() != args.len() {
        return false;
    }
    if f.blocks.is_empty() {
        return false;
    }
    let ret_void = f.sig.ret.is_void();
    if ret_void && result.is_some() {
        return false;
    }
    let mut saw_return = false;
    for block in f.blocks.iter() {
        match &block.term {
            Some(Terminator::Return { val }) => {
                saw_return = true;
                if val.is_some() == ret_void {
                    return false;
                }
            }
            // EH constructs are never inlined in v1 (the callee's landing
            // pads and unwind edges would need EH-aware reshaping).
            Some(Terminator::Invoke { .. }) | Some(Terminator::Resume { .. }) | Some(Terminator::BrOnCast { .. }) => return false,
            Some(Terminator::Br { .. }) | Some(Terminator::CondBr { .. }) | Some(Terminator::Switch { .. }) | Some(Terminator::Unreachable) => {}
            None => return false,
        }
    }
    if !saw_return {
        return false;
    }
    if f.insts.iter().any(|inst| {
        matches!(
            inst.kind,
            InstKind::VaStart { .. }
                | InstKind::VaArg { .. }
                | InstKind::VaEnd { .. }
                | InstKind::VaCopy { .. }
                // The frame pointer names the callee's own frame, so
                // inlining would re-parent it onto the caller.
                | InstKind::GetFramePointer
        )
    }) {
        return false;
    }
    if calls_into(f, callee) || calls_into(f, caller) {
        return false;
    }
    true
}

/// Mark every function that participates in a call cycle. A function is
/// recursive when it can reach itself through one or more calls, which
/// covers direct self-calls and mutual recursion of any length.
pub(super) fn recursive_funcs(module: &Module) -> Vec<bool> {
    let n = module.funcs.len();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (caller, func) in module.funcs.iter().enumerate() {
        for inst in &func.insts {
            if let InstKind::Call { callee, .. } = &inst.kind {
                let callee = callee.index();
                if callee < n {
                    adj[caller].push(callee);
                }
            }
        }
    }
    let mut radj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (caller, callees) in adj.iter().enumerate() {
        for &callee in callees {
            radj[callee].push(caller);
        }
    }

    // Kosaraju: finishing order on the call graph, then components on
    // the reversed graph. Both traversals are iterative because a long
    // call chain would otherwise risk the thread stack.
    let mut visited = vec![false; n];
    let mut order = Vec::with_capacity(n);
    for start in 0..n {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        let mut stack = vec![(start, 0usize)];
        while let Some(top) = stack.last_mut() {
            let caller = top.0;
            if top.1 < adj[caller].len() {
                let callee = adj[caller][top.1];
                top.1 += 1;
                if !visited[callee] {
                    visited[callee] = true;
                    stack.push((callee, 0));
                }
            } else {
                order.push(caller);
                stack.pop();
            }
        }
    }

    let mut component = vec![usize::MAX; n];
    let mut recursive = vec![false; n];
    let mut next_component = 0usize;
    for &start in order.iter().rev() {
        if component[start] != usize::MAX {
            continue;
        }
        component[start] = next_component;
        let mut members = Vec::new();
        let mut stack = vec![start];
        while let Some(func) = stack.pop() {
            members.push(func);
            for &caller in &radj[func] {
                if component[caller] == usize::MAX {
                    component[caller] = next_component;
                    stack.push(caller);
                }
            }
        }
        let cyclic = members.len() > 1 || adj[start].contains(&start);
        if cyclic {
            for &func in &members {
                recursive[func] = true;
            }
        }
        next_component += 1;
    }
    recursive
}

/// Splice a single-block, single-return callee into the call site.
fn inline_single_block(
    module: &mut Module,
    caller_id: crate::ir::Func,
    site: crate::ir::Inst,
    block: crate::ir::Block,
    callee: crate::ir::Func,
    args: &[Value],
    result: Option<Value>,
) -> bool {
    let (ret_val, callee_insts) = {
        let f = &module.funcs[callee];
        let Terminator::Return { val } = f.blocks[f.entry].term.clone().unwrap_or(Terminator::Unreachable) else {
            return false;
        };
        (val, f.blocks[f.entry].insts.clone())
    };
    if ret_val.is_none() && result.is_some() {
        return false;
    }
    let mut map = std::collections::HashMap::new();
    {
        let callee_func = &module.funcs[callee];
        for (i, param) in callee_func.blocks[callee_func.entry].params.clone().into_iter().enumerate() {
            if let Some(arg) = args.get(i) {
                map.insert(param, *arg);
            } else {
                return false;
            }
        }
    }
    let mut cloned: Vec<(crate::ir::Inst, crate::ir::Inst)> = Vec::new();
    let callee_snapshot = module.funcs[callee].clone();
    for src in callee_insts {
        let data = callee_snapshot.insts[src].clone();
        let caller = &mut module.funcs[caller_id];
        let new_result = data.result.map(|old| {
            let ty = callee_snapshot.values[old].ty.clone();
            let next_inst = crate::ir::Inst::from_usize(caller.insts.len());
            let fresh = caller.values.push(crate::ir::ValueData { ty, def: Def::Inst(next_inst) });
            map.insert(old, fresh);
            fresh
        });
        let new_inst = caller.insts.push(crate::ir::InstData {
            block,
            kind: data.kind,
            result: new_result,
            loc: data.loc,
        });
        if let Some(v) = new_result {
            caller.values[v].def = Def::Inst(new_inst);
        }
        cloned.push((src, new_inst));
    }
    // The clone order is not a def-before-use order: a use can precede the
    // definition of its operand. Remap operands once every callee value has
    // a mapping.
    for (src, new_inst) in &cloned {
        let caller = &mut module.funcs[caller_id];
        let kind = remap_operands_materialized(caller, &callee_snapshot, &mut map, &callee_snapshot.insts[*src].kind);
        caller.insts[*new_inst].kind = kind;
    }
    let returned = ret_val.map(|v| {
        let caller = &mut module.funcs[caller_id];
        materialize_operand(caller, &callee_snapshot, &mut map, v)
    });
    if let (Some(old_result), Some(inlined)) = (result, returned) {
        module.funcs[caller_id].replace_uses(old_result, inlined);
    }
    let call_pos = module.funcs[caller_id].blocks[block].insts.iter().position(|i| *i == site).unwrap_or(0);
    // The site may have moved under us; confirm it is still there.
    if !module.funcs[caller_id].blocks[block].insts.contains(&site) {
        return false;
    }
    module.funcs[caller_id].blocks[block].insts.retain(|i| *i != site);
    let block_insts = &mut module.funcs[caller_id].blocks[block].insts;
    let insert_at = call_pos.min(block_insts.len());
    for (offset, (_, fresh)) in cloned.iter().enumerate() {
        block_insts.insert(insert_at + offset, *fresh);
    }
    true
}

/// Inline a multi-block callee: split the call block into a pre-call
/// block and a post-call join, clone every callee block, and rewire
/// each cloned `Return` to the join (carrying the return value as a
/// block param when the call site keeps one).
fn inline_multi_block(module: &mut Module, caller_id: crate::ir::Func, site: crate::ir::Inst, callee: crate::ir::Func, args: &[Value], result: Option<Value>) -> bool {
    let snapshot = module.funcs[callee].clone();
    let entry_params = snapshot.blocks[snapshot.entry].params.clone();
    if entry_params.len() != args.len() {
        return false;
    }
    let ret_void = snapshot.sig.ret.is_void();
    if ret_void && result.is_some() {
        return false;
    }
    let need_post_param = result.is_some() && !ret_void;
    let ret_ty = result.map(|v| module.funcs[caller_id].values[v].ty.clone());
    // Resolve the live call block: earlier inlinings may have moved
    // this site.
    let call_block = module.funcs[caller_id].insts[site].block;
    let call_pos = match module.funcs[caller_id].blocks[call_block].insts.iter().position(|i| *i == site) {
        Some(pos) => pos,
        None => return false,
    };
    let suffix: Vec<crate::ir::Inst> = module.funcs[caller_id].blocks[call_block].insts[call_pos + 1..].to_vec();
    let orig_term = module.funcs[caller_id].blocks[call_block].term.clone();
    let caller = &mut module.funcs[caller_id];
    let post = if need_post_param {
        caller.push_block(vec![ret_ty.clone().expect("return type for valued call")])
    } else {
        caller.push_block(vec![])
    };
    let ret_param = caller.blocks[post].params.first().copied();
    for s in &suffix {
        caller.insts[*s].block = post;
    }
    caller.blocks[post].insts = suffix;
    caller.blocks[post].term = orig_term;
    caller.blocks[call_block].insts.truncate(call_pos);
    if let (Some(old), Some(rp)) = (result, ret_param) {
        caller.replace_uses(old, rp);
    }
    let mut map = std::collections::HashMap::new();
    for (param, arg) in entry_params.iter().zip(args.iter()) {
        map.insert(*param, *arg);
    }
    let mut block_map = std::collections::HashMap::new();
    for idx in 0..snapshot.blocks.len() {
        let old_b = crate::ir::Block::from_usize(idx);
        let new_b = if old_b == snapshot.entry {
            caller.push_block(vec![])
        } else {
            let tys: Vec<_> = snapshot.blocks[old_b].params.iter().map(|v| snapshot.values[*v].ty.clone()).collect();
            let nb = caller.push_block(tys);
            for (old_p, new_p) in snapshot.blocks[old_b].params.iter().zip(caller.blocks[nb].params.clone()) {
                map.insert(*old_p, new_p);
            }
            nb
        };
        block_map.insert(old_b, new_b);
    }
    let cloned_entry = block_map[&snapshot.entry];
    caller.blocks[call_block].term = Some(Terminator::Br {
        dest: cloned_entry,
        args: Default::default(),
    });
    let mut cloned: Vec<(crate::ir::Inst, crate::ir::Inst)> = Vec::new();
    for idx in 0..snapshot.blocks.len() {
        let old_b = crate::ir::Block::from_usize(idx);
        let new_b = block_map[&old_b];
        for src in snapshot.blocks[old_b].insts.clone() {
            let data = snapshot.insts[src].clone();
            let new_result = data.result.map(|old| {
                let ty = snapshot.values[old].ty.clone();
                let next = crate::ir::Inst::from_usize(caller.insts.len());
                let fresh = caller.values.push(crate::ir::ValueData { ty, def: Def::Inst(next) });
                map.insert(old, fresh);
                fresh
            });
            let fresh = caller.insts.push(crate::ir::InstData {
                block: new_b,
                kind: data.kind,
                result: new_result,
                loc: data.loc,
            });
            if let Some(v) = new_result {
                caller.values[v].def = Def::Inst(fresh);
            }
            caller.blocks[new_b].insts.push(fresh);
            cloned.push((src, fresh));
        }
    }
    // Blocks are cloned in arena order, which is not a def-before-use order:
    // earlier inlinings move a block's tail into a fresh successor block, so a
    // use can precede the definition of its operand here. Remap operands once
    // every callee value has a mapping.
    for (src, fresh) in cloned {
        let kind = remap_operands_materialized(caller, &snapshot, &mut map, &snapshot.insts[src].kind);
        caller.insts[fresh].kind = kind;
    }
    for idx in 0..snapshot.blocks.len() {
        let old_b = crate::ir::Block::from_usize(idx);
        let new_b = block_map[&old_b];
        let term = snapshot.blocks[old_b].term.clone();
        let next = match term {
            None => None,
            Some(Terminator::Return { val }) => {
                let mut out: smallvec::SmallVec<[Value; 4]> = smallvec::SmallVec::new();
                if need_post_param {
                    let v = val.expect("valued return for valued call");
                    out.push(materialize_operand(caller, &snapshot, &mut map, v));
                }
                Some(Terminator::Br { dest: post, args: out })
            }
            Some(Terminator::Br { dest, args }) => {
                let nd = block_map[&dest];
                let na = args.iter().map(|a| materialize_operand(caller, &snapshot, &mut map, *a)).collect();
                Some(Terminator::Br { dest: nd, args: na })
            }
            Some(Terminator::CondBr {
                cond,
                then_block,
                else_block,
                then_args,
                else_args,
            }) => {
                let nc = materialize_operand(caller, &snapshot, &mut map, cond);
                let nt = block_map[&then_block];
                let ne = block_map[&else_block];
                let nta = then_args.iter().map(|a| materialize_operand(caller, &snapshot, &mut map, *a)).collect();
                let nea = else_args.iter().map(|a| materialize_operand(caller, &snapshot, &mut map, *a)).collect();
                Some(Terminator::CondBr {
                    cond: nc,
                    then_block: nt,
                    else_block: ne,
                    then_args: nta,
                    else_args: nea,
                })
            }
            Some(Terminator::BrOnCast { val, heap, nullable, on_success, target, target_args, fallthrough, fallthrough_args }) => {
                let nv = materialize_operand(caller, &snapshot, &mut map, val);
                let nta = target_args.iter().map(|a| materialize_operand(caller, &snapshot, &mut map, *a)).collect();
                let nfa = fallthrough_args.iter().map(|a| materialize_operand(caller, &snapshot, &mut map, *a)).collect();
                Some(Terminator::BrOnCast {
                    val: nv,
                    heap: heap.clone(),
                    nullable,
                    on_success,
                    target: block_map[&target],
                    target_args: nta,
                    fallthrough: block_map[&fallthrough],
                    fallthrough_args: nfa,
                })
            }
            Some(Terminator::Switch { scrutinee, cases, default }) => {
                let ns = materialize_operand(caller, &snapshot, &mut map, scrutinee);
                let ncases = cases.iter().map(|(k, b)| (*k, block_map[b])).collect();
                Some(Terminator::Switch {
                    scrutinee: ns,
                    cases: ncases,
                    default: block_map[&default],
                })
            }
            Some(Terminator::Unreachable) => Some(Terminator::Unreachable),
            Some(Terminator::Invoke { .. }) | Some(Terminator::Resume { .. }) => {
                unreachable!("inlining rejects functions with EH constructs")
            }
        };
        caller.blocks[new_b].term = next;
    }
    true
}

fn calls_into(func: &crate::ir::Function, target: crate::ir::Func) -> bool {
    func.insts.iter().any(|inst| match &inst.kind {
        InstKind::Call { callee, .. } => *callee == target,
        _ => false,
    })
}

/// Map a callee operand into the caller, materializing constants fresh.
/// Value arenas are per-function, so reusing a callee index directly would
/// alias an unrelated caller value.
fn materialize_operand(caller: &mut crate::ir::Function, snapshot: &crate::ir::Function, map: &mut std::collections::HashMap<Value, Value>, v: Value) -> Value {
    if let Some(mapped) = map.get(&v) {
        return *mapped;
    }
    if v.index() >= snapshot.values.len() {
        return v;
    }
    match &snapshot.values[v].def {
        Def::Const(c) => {
            // Re-type the clone from the MIR value, not the constant:
            // `Const::Undef.ty()` is `Void` and would erase, e.g., the
            // scalar type of a Mem2Reg phi undef.
            let ty = snapshot.values[v].ty.clone();
            let fresh = caller.values.push(crate::ir::ValueData { ty, def: Def::Const(c.clone()) });
            map.insert(v, fresh);
            fresh
        }
        _ => panic!("callee value {} has no mapping during inlining", v.index()),
    }
}

fn remap_operands_materialized(caller: &mut crate::ir::Function, snapshot: &crate::ir::Function, map: &mut std::collections::HashMap<Value, Value>, kind: &InstKind) -> InstKind {
    match kind {
        InstKind::Add(a, b) => {
            let (aa, bb) = (*a, *b);
            let x = materialize_operand(caller, snapshot, map, aa);
            let y = materialize_operand(caller, snapshot, map, bb);
            InstKind::Add(x, y)
        }
        InstKind::Sub(a, b) => {
            let (aa, bb) = (*a, *b);
            let x = materialize_operand(caller, snapshot, map, aa);
            let y = materialize_operand(caller, snapshot, map, bb);
            InstKind::Sub(x, y)
        }
        InstKind::Mul(a, b) => {
            let (aa, bb) = (*a, *b);
            let x = materialize_operand(caller, snapshot, map, aa);
            let y = materialize_operand(caller, snapshot, map, bb);
            InstKind::Mul(x, y)
        }
        InstKind::Udiv(a, b) => {
            let (aa, bb) = (*a, *b);
            let x = materialize_operand(caller, snapshot, map, aa);
            let y = materialize_operand(caller, snapshot, map, bb);
            InstKind::Udiv(x, y)
        }
        InstKind::Sdiv(a, b) => {
            let (aa, bb) = (*a, *b);
            let x = materialize_operand(caller, snapshot, map, aa);
            let y = materialize_operand(caller, snapshot, map, bb);
            InstKind::Sdiv(x, y)
        }
        InstKind::Urem(a, b) => {
            let (aa, bb) = (*a, *b);
            let x = materialize_operand(caller, snapshot, map, aa);
            let y = materialize_operand(caller, snapshot, map, bb);
            InstKind::Urem(x, y)
        }
        InstKind::Srem(a, b) => {
            let (aa, bb) = (*a, *b);
            let x = materialize_operand(caller, snapshot, map, aa);
            let y = materialize_operand(caller, snapshot, map, bb);
            InstKind::Srem(x, y)
        }
        InstKind::And(a, b) => {
            let (aa, bb) = (*a, *b);
            let x = materialize_operand(caller, snapshot, map, aa);
            let y = materialize_operand(caller, snapshot, map, bb);
            InstKind::And(x, y)
        }
        InstKind::Or(a, b) => {
            let (aa, bb) = (*a, *b);
            let x = materialize_operand(caller, snapshot, map, aa);
            let y = materialize_operand(caller, snapshot, map, bb);
            InstKind::Or(x, y)
        }
        InstKind::Xor(a, b) => {
            let (aa, bb) = (*a, *b);
            let x = materialize_operand(caller, snapshot, map, aa);
            let y = materialize_operand(caller, snapshot, map, bb);
            InstKind::Xor(x, y)
        }
        InstKind::Shl(a, b) => {
            let (aa, bb) = (*a, *b);
            let x = materialize_operand(caller, snapshot, map, aa);
            let y = materialize_operand(caller, snapshot, map, bb);
            InstKind::Shl(x, y)
        }
        InstKind::LShr(a, b) => {
            let (aa, bb) = (*a, *b);
            let x = materialize_operand(caller, snapshot, map, aa);
            let y = materialize_operand(caller, snapshot, map, bb);
            InstKind::LShr(x, y)
        }
        InstKind::AShr(a, b) => {
            let (aa, bb) = (*a, *b);
            let x = materialize_operand(caller, snapshot, map, aa);
            let y = materialize_operand(caller, snapshot, map, bb);
            InstKind::AShr(x, y)
        }
        InstKind::Neg(a) => {
            let x = materialize_operand(caller, snapshot, map, *a);
            InstKind::Neg(x)
        }
        InstKind::Not(a) => {
            let x = materialize_operand(caller, snapshot, map, *a);
            InstKind::Not(x)
        }
        InstKind::FAdd(a, b) => {
            let (aa, bb) = (*a, *b);
            let x = materialize_operand(caller, snapshot, map, aa);
            let y = materialize_operand(caller, snapshot, map, bb);
            InstKind::FAdd(x, y)
        }
        InstKind::FSub(a, b) => {
            let (aa, bb) = (*a, *b);
            let x = materialize_operand(caller, snapshot, map, aa);
            let y = materialize_operand(caller, snapshot, map, bb);
            InstKind::FSub(x, y)
        }
        InstKind::FMul(a, b) => {
            let (aa, bb) = (*a, *b);
            let x = materialize_operand(caller, snapshot, map, aa);
            let y = materialize_operand(caller, snapshot, map, bb);
            InstKind::FMul(x, y)
        }
        InstKind::FDiv(a, b) => {
            let (aa, bb) = (*a, *b);
            let x = materialize_operand(caller, snapshot, map, aa);
            let y = materialize_operand(caller, snapshot, map, bb);
            InstKind::FDiv(x, y)
        }
        InstKind::FNeg(a) => {
            let x = materialize_operand(caller, snapshot, map, *a);
            InstKind::FNeg(x)
        }
        InstKind::Icmp { pred, lhs, rhs } => {
            let (l, r, p) = (*lhs, *rhs, *pred);
            let x = materialize_operand(caller, snapshot, map, l);
            let y = materialize_operand(caller, snapshot, map, r);
            InstKind::Icmp { pred: p, lhs: x, rhs: y }
        }
        InstKind::Fcmp { pred, lhs, rhs } => {
            let (l, r, p) = (*lhs, *rhs, *pred);
            let x = materialize_operand(caller, snapshot, map, l);
            let y = materialize_operand(caller, snapshot, map, r);
            InstKind::Fcmp { pred: p, lhs: x, rhs: y }
        }
        other => remap_simple_materialized(caller, snapshot, map, other),
    }
}

fn remap_simple_materialized(caller: &mut crate::ir::Function, snapshot: &crate::ir::Function, map: &mut std::collections::HashMap<Value, Value>, kind: &InstKind) -> InstKind {
    match kind {
        InstKind::Trunc(a) => {
            let x = materialize_operand(caller, snapshot, map, *a);
            InstKind::Trunc(x)
        }
        InstKind::Zext(a) => {
            let x = materialize_operand(caller, snapshot, map, *a);
            InstKind::Zext(x)
        }
        InstKind::Sext(a) => {
            let x = materialize_operand(caller, snapshot, map, *a);
            InstKind::Sext(x)
        }
        InstKind::Bitcast(a) => {
            let x = materialize_operand(caller, snapshot, map, *a);
            InstKind::Bitcast(x)
        }
        InstKind::SItoF(a) => {
            let x = materialize_operand(caller, snapshot, map, *a);
            InstKind::SItoF(x)
        }
        InstKind::UItoF(a) => {
            let x = materialize_operand(caller, snapshot, map, *a);
            InstKind::UItoF(x)
        }
        InstKind::SFtoI(a) => {
            let x = materialize_operand(caller, snapshot, map, *a);
            InstKind::SFtoI(x)
        }
        InstKind::UFtoI(a) => {
            let x = materialize_operand(caller, snapshot, map, *a);
            InstKind::UFtoI(x)
        }
        InstKind::Fptrunc(a) => {
            let x = materialize_operand(caller, snapshot, map, *a);
            InstKind::Fptrunc(x)
        }
        InstKind::Fpext(a) => {
            let x = materialize_operand(caller, snapshot, map, *a);
            InstKind::Fpext(x)
        }
        InstKind::PtrToInt(a) => {
            let x = materialize_operand(caller, snapshot, map, *a);
            InstKind::PtrToInt(x)
        }
        InstKind::IntToPtr(a) => {
            let x = materialize_operand(caller, snapshot, map, *a);
            InstKind::IntToPtr(x)
        }
        InstKind::Select { cond, then_val, else_val } => {
            let (c, t, e) = (*cond, *then_val, *else_val);
            let cc = materialize_operand(caller, snapshot, map, c);
            let tt = materialize_operand(caller, snapshot, map, t);
            let ee = materialize_operand(caller, snapshot, map, e);
            InstKind::Select {
                cond: cc,
                then_val: tt,
                else_val: ee,
            }
        }
        InstKind::Alloca { pointee, count } => InstKind::Alloca {
            pointee: pointee.clone(),
            count: *count,
        },
        InstKind::Load { addr, flags } => {
            let x = materialize_operand(caller, snapshot, map, *addr);
            InstKind::Load { addr: x, flags: *flags }
        }
        InstKind::Store { addr, val, flags } => {
            let (aa, vv) = (*addr, *val);
            let x = materialize_operand(caller, snapshot, map, aa);
            let y = materialize_operand(caller, snapshot, map, vv);
            InstKind::Store { addr: x, val: y, flags: *flags }
        }
        InstKind::GetElementPtr { base, indices } => {
            let bb = *base;
            let mut next: smallvec::SmallVec<[crate::ty::GepIndex; 4]> = smallvec::SmallVec::new();
            for idx in indices.iter() {
                match idx {
                    crate::ty::GepIndex::Index(v) => {
                        let m = materialize_operand(caller, snapshot, map, *v);
                        next.push(crate::ty::GepIndex::Index(m));
                    }
                    other => next.push(other.clone()),
                }
            }
            let b = materialize_operand(caller, snapshot, map, bb);
            InstKind::GetElementPtr { base: b, indices: next }
        }
        InstKind::ExtractValue { agg, index } => {
            let x = materialize_operand(caller, snapshot, map, *agg);
            InstKind::ExtractValue { agg: x, index: *index }
        }
        InstKind::InsertValue { agg, elem, index } => {
            let (aa, ee, ii) = (*agg, *elem, *index);
            let x = materialize_operand(caller, snapshot, map, aa);
            let y = materialize_operand(caller, snapshot, map, ee);
            InstKind::InsertValue { agg: x, elem: y, index: ii }
        }
        InstKind::Memcpy { dst, src, len } => {
            let (dd, ss, ll) = (*dst, *src, *len);
            let x = materialize_operand(caller, snapshot, map, dd);
            let y = materialize_operand(caller, snapshot, map, ss);
            InstKind::Memcpy { dst: x, src: y, len: ll }
        }
        InstKind::Memset { dst, byte, len } => {
            let (dd, bb, ll) = (*dst, *byte, *len);
            let x = materialize_operand(caller, snapshot, map, dd);
            InstKind::Memset { dst: x, byte: bb, len: ll }
        }
        InstKind::FuncAddr { func } => InstKind::FuncAddr { func: *func },
        InstKind::VaStart { ap } => {
            let x = materialize_operand(caller, snapshot, map, *ap);
            InstKind::VaStart { ap: x }
        }
        InstKind::VaArg { ap } => {
            let x = materialize_operand(caller, snapshot, map, *ap);
            InstKind::VaArg { ap: x }
        }
        InstKind::VaEnd { ap } => {
            let x = materialize_operand(caller, snapshot, map, *ap);
            InstKind::VaEnd { ap: x }
        }
        InstKind::VaCopy { dst, src } => {
            let (dd, ss) = (*dst, *src);
            let x = materialize_operand(caller, snapshot, map, dd);
            let y = materialize_operand(caller, snapshot, map, ss);
            InstKind::VaCopy { dst: x, src: y }
        }
        InstKind::GlobalAddr { global } => InstKind::GlobalAddr { global: *global },
        InstKind::Call { callee, args } => {
            let arg_vals: Vec<Value> = args.iter().copied().collect();
            let mut out: smallvec::SmallVec<[Value; 4]> = smallvec::SmallVec::new();
            for a in arg_vals {
                out.push(materialize_operand(caller, snapshot, map, a));
            }
            InstKind::Call { callee: *callee, args: out }
        }
        InstKind::CallExtern { target, args } => {
            let arg_vals: Vec<Value> = args.iter().copied().collect();
            let mut out: smallvec::SmallVec<[Value; 4]> = smallvec::SmallVec::new();
            for a in arg_vals {
                out.push(materialize_operand(caller, snapshot, map, a));
            }
            InstKind::CallExtern { target: *target, args: out }
        }
        InstKind::ExternAddr { target } => InstKind::ExternAddr { target: *target },
        InstKind::Ceil(a) => {
            let x = materialize_operand(caller, snapshot, map, *a);
            InstKind::Ceil(x)
        }
        InstKind::Floor(a) => {
            let x = materialize_operand(caller, snapshot, map, *a);
            InstKind::Floor(x)
        }
        InstKind::Sqrt(a) => {
            let x = materialize_operand(caller, snapshot, map, *a);
            InstKind::Sqrt(x)
        }
        InstKind::Clz(a) => {
            let x = materialize_operand(caller, snapshot, map, *a);
            InstKind::Clz(x)
        }
        InstKind::Ctz(a) => {
            let x = materialize_operand(caller, snapshot, map, *a);
            InstKind::Ctz(x)
        }
        InstKind::Popcnt(a) => {
            let x = materialize_operand(caller, snapshot, map, *a);
            InstKind::Popcnt(x)
        }
        InstKind::Bswap(a) => {
            let x = materialize_operand(caller, snapshot, map, *a);
            InstKind::Bswap(x)
        }
        InstKind::CallIndirect { callee, args, sig } => {
            let arg_vals: Vec<Value> = args.iter().copied().collect();
            let mut out: smallvec::SmallVec<[Value; 4]> = smallvec::SmallVec::new();
            for a in arg_vals {
                out.push(materialize_operand(caller, snapshot, map, a));
            }
            let addr = materialize_operand(caller, snapshot, map, *callee);
            InstKind::CallIndirect {
                callee: addr,
                args: out,
                sig: sig.clone(),
            }
        }
        InstKind::AtomicLoad { addr } => {
            let x = materialize_operand(caller, snapshot, map, *addr);
            InstKind::AtomicLoad { addr: x }
        }
        InstKind::AtomicStore { addr, val } => {
            let a = materialize_operand(caller, snapshot, map, *addr);
            let v = materialize_operand(caller, snapshot, map, *val);
            InstKind::AtomicStore { addr: a, val: v }
        }
        InstKind::AtomicRmw { op, addr, val } => {
            let a = materialize_operand(caller, snapshot, map, *addr);
            let v = materialize_operand(caller, snapshot, map, *val);
            InstKind::AtomicRmw { op: *op, addr: a, val: v }
        }
        InstKind::AtomicCas { addr, expected, replacement } => {
            let a = materialize_operand(caller, snapshot, map, *addr);
            let e = materialize_operand(caller, snapshot, map, *expected);
            let r = materialize_operand(caller, snapshot, map, *replacement);
            InstKind::AtomicCas {
                addr: a,
                expected: e,
                replacement: r,
            }
        }
        InstKind::AtomicFence => InstKind::AtomicFence,
        InstKind::InlineAsm { block } => {
            let mut block = block.clone();
            for operand in &mut block.operands {
                operand.value = materialize_operand(caller, snapshot, map, operand.value);
            }
            InstKind::InlineAsm { block }
        }
        InstKind::GetFramePointer => InstKind::GetFramePointer,
        // The vector ops: scalars and whole vectors remap like any
        // other operand; the lane index and shuffle mask are
        // immediates, and a sample's image/coord are plain values.
        InstKind::Splat(v) => {
            let x = materialize_operand(caller, snapshot, map, *v);
            InstKind::Splat(x)
        }
        InstKind::ExtractLane { vec, lane } => {
            let x = materialize_operand(caller, snapshot, map, *vec);
            InstKind::ExtractLane { vec: x, lane: *lane }
        }
        InstKind::ShuffleVector { lhs, rhs, lanes } => {
            let a = materialize_operand(caller, snapshot, map, *lhs);
            let b = materialize_operand(caller, snapshot, map, *rhs);
            InstKind::ShuffleVector {
                lhs: a,
                rhs: b,
                lanes: lanes.clone(),
            }
        }
        InstKind::Sssea { op, lhs, rhs, imm } => {
            let a = materialize_operand(caller, snapshot, map, *lhs);
            let b = rhs.map(|v| materialize_operand(caller, snapshot, map, v));
            InstKind::Sssea {
                op: *op,
                lhs: a,
                rhs: b,
                imm: *imm,
            }
        }
        InstKind::PackedInt { op, lhs, rhs, imm } => {
            let a = materialize_operand(caller, snapshot, map, *lhs);
            let b = rhs.map(|v| materialize_operand(caller, snapshot, map, v));
            InstKind::PackedInt {
                op: *op,
                lhs: a,
                rhs: b,
                imm: *imm,
            }
        }
        InstKind::Sse41 { op, lhs, rhs, aux, imm } => {
            let a = materialize_operand(caller, snapshot, map, *lhs);
            let b = rhs.map(|v| materialize_operand(caller, snapshot, map, v));
            let m = aux.map(|v| materialize_operand(caller, snapshot, map, v));
            InstKind::Sse41 {
                op: *op,
                lhs: a,
                rhs: b,
                aux: m,
                imm: *imm,
            }
        }
        InstKind::SampleImage { image, coord } => {
            let i = materialize_operand(caller, snapshot, map, *image);
            let c = materialize_operand(caller, snapshot, map, *coord);
            InstKind::SampleImage { image: i, coord: c }
        }
        InstKind::Min { a, b } | InstKind::Max { a, b } => {
            let x = materialize_operand(caller, snapshot, map, *a);
            let y = materialize_operand(caller, snapshot, map, *b);
            match kind {
                InstKind::Min { .. } => InstKind::Min { a: x, b: y },
                _ => InstKind::Max { a: x, b: y },
            }
        }
        InstKind::Umulh(a, b) | InstKind::Smulh(a, b) => {
            let (aa, bb) = (*a, *b);
            let x = materialize_operand(caller, snapshot, map, aa);
            let y = materialize_operand(caller, snapshot, map, bb);
            match kind {
                InstKind::Umulh(..) => InstKind::Umulh(x, y),
                _ => InstKind::Smulh(x, y),
            }
        }
        InstKind::Await { fut } => {
            let x = materialize_operand(caller, snapshot, map, *fut);
            InstKind::Await { fut: x }
        }
        InstKind::DynamicAlloca { size } => {
            let x = materialize_operand(caller, snapshot, map, *size);
            InstKind::DynamicAlloca { size: x }
        }
        InstKind::EhTypeId { typeinfo } => InstKind::EhTypeId { typeinfo: *typeinfo },
        InstKind::ReadRegister { reg } => InstKind::ReadRegister { reg: reg.clone() },
        InstKind::WriteRegister { reg, val } => InstKind::WriteRegister {
            reg: reg.clone(),
            val: materialize_operand(caller, snapshot, map, *val),
        },
        other => panic!("inline of {other:?} needs operand mapping"),
    }
}
