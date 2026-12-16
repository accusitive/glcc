//! CFG simplification: branch folding, block merging/threading,
//! if-conversion, and sinking pure instructions to their sole user.

use crate::ir::{Block, Def, Function, Inst, InstData, InstKind, Terminator, Value, ValueData, remap_inst, remap_term};
use crate::pass::FunctionPass;
use crate::ty::Ty;

use super::{DomInfo, collapse_chains, int_const};

/// Drop blocks unreachable from the entry and collapse branch chains.
#[derive(Default)]
pub struct SimplifyCfg;

impl FunctionPass for SimplifyCfg {
    fn name(&self) -> &'static str {
        "simplify-cfg"
    }

    fn run(&mut self, func: &mut Function) -> bool {
        let mut changed = false;
        changed |= fold_redundant_successors(func);
        // Dedicated loop preheaders are load-bearing for LICM/LoopVec:
        // threading or sinking them here would make InsertPreheaders
        // recreate them next sweep, and the pipeline fixpoint would
        // never settle.
        let keep = dedicated_preheaders(func);
        changed |= thread_trivial_blocks(func, &keep);
        changed |= merge_identical_blocks(func, &keep);
        // Threading and merging can make two arms identical; fold them in
        // the same run instead of waiting for another pipeline turn.
        changed |= fold_redundant_successors(func);
        let reachable = func.reachable_blocks();
        for (idx, live) in reachable.iter().enumerate() {
            if *live {
                continue;
            }
            let block = crate::ir::Block::from_usize(idx);
            let cleared = func.blocks[block].insts.is_empty() && matches!(func.blocks[block].term, Some(Terminator::Unreachable));
            if cleared {
                continue;
            }
            func.blocks[block].insts.clear();
            func.blocks[block].term = Some(Terminator::Unreachable);
            changed = true;
        }
        changed |= merge_single_pred_blocks(func, &keep);
        changed |= if_convert_diamonds(func, &keep);
        // The converted arm now shares its destination with the other
        // arm; fold the fork into selects in the same run.
        changed |= fold_redundant_successors(func);
        // If-conversion can leave a body block ending in a branch to
        // a single-predecessor latch (the loop increment block);
        // merge it now so the loop is in canonical two-block shape
        // for LoopVec in this same pipeline turn.
        changed |= merge_single_pred_blocks(func, &keep);
        changed |= sink_pure_instructions(func);
        // Loop rotation is a separate late pass (see RotateLoops):
        // running it here would reshape counted loops before the
        // vectorizer's reruns get to them.
        changed
    }
}

/// Blocks that are the dedicated preheader of a loop header: the
/// loop's sole outside predecessor, branching straight in (the shape
/// `InsertPreheaders` creates and recognizes). Trivial-block threading
/// and single-pred sinking must leave these alone or the preheader
/// pass recreates them every sweep and the pipeline never reaches a
/// fixpoint.
fn dedicated_preheaders(func: &Function) -> std::collections::HashSet<Block> {
    let mut keep = std::collections::HashSet::new();
    if func.blocks.len() < 3 {
        return keep;
    }
    let reachable = func.reachable_blocks();
    let dom = DomInfo::compute(func, &reachable);
    let loops = super::licm::natural_loops(func, &dom);
    let mut headers: Vec<Block> = Vec::new();
    for (header, _) in &loops {
        if reachable[header.index()] && !headers.contains(header) {
            headers.push(*header);
        }
    }
    for header in headers {
        if header == func.entry || func.blocks[header].lpad.is_some() {
            continue;
        }
        let mut set: std::collections::HashSet<Block> = std::collections::HashSet::new();
        for (h, blocks) in &loops {
            if *h == header {
                set.extend(blocks.iter().copied());
            }
        }
        let mut outside: Vec<Block> = Vec::new();
        for &block in &set {
            for &pred in &dom.preds[block.index()] {
                if !set.contains(&pred) && !outside.contains(&pred) {
                    outside.push(pred);
                }
            }
        }
        if outside.len() == 1
            && let Some(Terminator::Br { dest, .. }) = &func.blocks[outside[0]].term
            && *dest == header
        {
            keep.insert(outside[0]);
        }
    }
    keep
}

/// A value's defining block, for dominance checks on threaded edges.
fn value_block(func: &Function, value: Value) -> Option<Block> {
    match func.values[value].def {
        Def::Param(block, _) => Some(block),
        Def::Inst(inst) => Some(func.insts[inst].block),
        Def::Const(_) => None,
    }
}

/// Collapse a branch whose arms end at the same block: equal arguments
/// become one unconditional branch, differing ones become selects at the
/// fork.
fn fold_redundant_successors(func: &mut Function) -> bool {
    let mut changed = false;
    for idx in 0..func.blocks.len() {
        let block = Block::from_usize(idx);
        let Some(term) = func.blocks[block].term.clone() else {
            continue;
        };
        let replacement = match term {
            Terminator::CondBr {
                cond,
                then_block,
                else_block,
                then_args,
                else_args,
            } => {
                if let Some((_, value)) = int_const(func, cond) {
                    let (dest, args) = if value != 0 { (then_block, then_args) } else { (else_block, else_args) };
                    Some(Terminator::Br { dest, args })
                } else if then_block == else_block {
                    fold_fork(func, block, cond, then_block, then_args, else_args)
                } else {
                    None
                }
            }
            Terminator::Switch { cases, default, .. } => {
                if cases.iter().all(|(_, dest)| *dest == default) {
                    Some(Terminator::Br {
                        dest: default,
                        args: Default::default(),
                    })
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(term) = replacement {
            func.blocks[block].term = Some(term);
            changed = true;
        }
    }
    changed
}

/// Turn `brif c, dest(args), dest(args')` into `dest(select c, a, a')`
/// for every differing argument.
fn fold_fork(
    func: &mut Function,
    block: Block,
    cond: Value,
    dest: Block,
    then_args: smallvec::SmallVec<[Value; 4]>,
    else_args: smallvec::SmallVec<[Value; 4]>,
) -> Option<Terminator> {
    if then_args.len() != else_args.len() {
        return None;
    }
    if !matches!(func.values[cond].ty, Ty::Bool | Ty::Int { .. }) {
        return None;
    }
    let mut args = smallvec::SmallVec::new();
    for (then_val, else_val) in then_args.into_iter().zip(else_args) {
        if then_val == else_val {
            args.push(then_val);
            continue;
        }
        let ty = func.values[then_val].ty.clone();
        if !ty.is_scalar() || func.values[else_val].ty != ty {
            return None;
        }
        let result = func.values.push(ValueData {
            ty: ty.clone(),
            def: Def::Inst(Inst::from_usize(func.insts.len())),
        });
        let inst = func.insts.push(InstData {
            block,
            kind: InstKind::Select { cond, then_val, else_val },
            result: Some(result),
            loc: None,
        });
        func.values[result].def = Def::Inst(inst);
        func.blocks[block].insts.push(inst);
        args.push(result);
    }
    Some(Terminator::Br { dest, args })
}

/// Thread edges through empty trampoline blocks. A branch that only
/// forwards to another block (and whose arguments are available at the
/// predecessor) can be bypassed, retiring a block and exposing more
/// identical-arm folds.
fn thread_trivial_blocks(func: &mut Function, keep: &std::collections::HashSet<Block>) -> bool {
    let reachable = func.reachable_blocks();
    let dom = DomInfo::compute(func, &reachable);
    let entry = func.entry;
    let mut changed = false;
    for (idx, &is_reachable) in reachable.iter().enumerate() {
        let pred = Block::from_usize(idx);
        if !is_reachable {
            continue;
        }
        let Some(term) = func.blocks[pred].term.clone() else {
            continue;
        };
        let replacement = match term {
            Terminator::Br { dest, .. } => thread_edge(func, &dom, entry, pred, dest, keep).map(|(dest, args)| Terminator::Br { dest, args }),
            Terminator::CondBr {
                cond,
                then_block,
                else_block,
                then_args,
                else_args,
            } => {
                let then = thread_edge(func, &dom, entry, pred, then_block, keep);
                let otherwise = thread_edge(func, &dom, entry, pred, else_block, keep);
                if then.is_none() && otherwise.is_none() {
                    None
                } else {
                    let (then_block, then_args) = match then {
                        Some((dest, args)) => (dest, args),
                        None => (then_block, then_args),
                    };
                    let (else_block, else_args) = match otherwise {
                        Some((dest, args)) => (dest, args),
                        None => (else_block, else_args),
                    };
                    Some(Terminator::CondBr {
                        cond,
                        then_block,
                        then_args,
                        else_block,
                        else_args,
                    })
                }
            }
            _ => None,
        };
        if let Some(term) = replacement {
            func.blocks[pred].term = Some(term);
            changed = true;
        }
    }
    changed
}

fn thread_edge(
    func: &Function,
    dom: &DomInfo,
    entry: Block,
    pred: Block,
    target: Block,
    keep: &std::collections::HashSet<Block>,
) -> Option<(Block, smallvec::SmallVec<[Value; 4]>)> {
    if target == pred || target == entry || keep.contains(&target) {
        return None;
    }
    let block = &func.blocks[target];
    if !block.insts.is_empty() || !block.params.is_empty() {
        return None;
    }
    let Some(Terminator::Br { dest, args }) = &block.term else {
        return None;
    };
    if *dest == target || *dest == pred {
        return None;
    }
    for &arg in args.iter() {
        if let Some(def_block) = value_block(func, arg)
            && !dom.dominates(def_block, pred, entry)
        {
            return None;
        }
    }
    Some((*dest, args.clone()))
}

/// Merge structurally identical empty terminators (`ret 1`, `br b3`,
/// `unreachable`, ...) so branch fans that only differ in which copy of
/// the same tail they enter share one block.
fn merge_identical_blocks(func: &mut Function, keep: &std::collections::HashSet<Block>) -> bool {
    let reachable = func.reachable_blocks();
    let mut keeper: Vec<Option<Block>> = vec![None; func.blocks.len()];
    for index in 0..func.blocks.len() {
        let block = Block::from_usize(index);
        if block == func.entry || keep.contains(&block) || !reachable[index] {
            continue;
        }
        let data = &func.blocks[block];
        if !data.params.is_empty() || !data.insts.is_empty() {
            continue;
        }
        let Some(term) = &data.term else {
            continue;
        };
        for other in 0..index {
            let candidate = Block::from_usize(other);
            if candidate == func.entry || keep.contains(&candidate) || keeper[other].is_some() || !reachable[other] {
                continue;
            }
            let data = &func.blocks[candidate];
            if !data.params.is_empty() || !data.insts.is_empty() {
                continue;
            }
            if data.term.as_ref().is_some_and(|other| same_terminator(term, other)) {
                keeper[index] = Some(candidate);
                break;
            }
        }
    }
    if keeper.iter().all(Option::is_none) {
        return false;
    }
    for index in 0..func.blocks.len() {
        let block = Block::from_usize(index);
        let Some(term) = func.blocks[block].term.take() else {
            continue;
        };
        func.blocks[block].term = Some(remap_successors(&term, |succ| keeper[succ.index()].unwrap_or(succ)));
    }
    true
}

fn same_terminator(a: &Terminator, b: &Terminator) -> bool {
    match (a, b) {
        (Terminator::Br { dest: a, args: aa }, Terminator::Br { dest: b, args: ba }) => a == b && aa == ba,
        (
            Terminator::CondBr {
                cond: ac,
                then_block: at,
                else_block: ae,
                then_args: ata,
                else_args: aea,
            },
            Terminator::CondBr {
                cond: bc,
                then_block: bt,
                else_block: be,
                then_args: bta,
                else_args: bea,
            },
        ) => ac == bc && at == bt && ae == be && ata == bta && aea == bea,
        (
            Terminator::Switch {
                scrutinee: as_,
                cases: ac,
                default: ad,
            },
            Terminator::Switch {
                scrutinee: bs,
                cases: bc,
                default: bd,
            },
        ) => as_ == bs && ac == bc && ad == bd,
        (Terminator::Return { val: a }, Terminator::Return { val: b }) => a == b,
        (Terminator::Unreachable, Terminator::Unreachable) => true,
        _ => false,
    }
}

fn remap_successors(term: &Terminator, remap: impl Fn(Block) -> Block) -> Terminator {
    match term {
        Terminator::Br { dest, args } => Terminator::Br {
            dest: remap(*dest),
            args: args.clone(),
        },
        Terminator::CondBr {
            cond,
            then_block,
            else_block,
            then_args,
            else_args,
        } => Terminator::CondBr {
            cond: *cond,
            then_block: remap(*then_block),
            else_block: remap(*else_block),
            then_args: then_args.clone(),
            else_args: else_args.clone(),
        },
        Terminator::Switch { scrutinee, cases, default } => Terminator::Switch {
            scrutinee: *scrutinee,
            cases: cases.iter().map(|(value, dest)| (*value, remap(*dest))).collect(),
            default: remap(*default),
        },
        Terminator::Invoke {
            callee,
            args,
            sig,
            normal,
            normal_args,
            unwind,
        } => Terminator::Invoke {
            callee: *callee,
            args: args.clone(),
            sig: sig.clone(),
            normal: remap(*normal),
            normal_args: normal_args.clone(),
            unwind: remap(*unwind),
        },
        Terminator::BrOnCast { val, heap, nullable, on_success, target, target_args, fallthrough, fallthrough_args } => Terminator::BrOnCast {
            val: *val,
            heap: heap.clone(),
            nullable: *nullable,
            on_success: *on_success,
            target: remap(*target),
            target_args: target_args.clone(),
            fallthrough: remap(*fallthrough),
            fallthrough_args: fallthrough_args.clone(),
        },
        Terminator::Resume { exn, sel } => Terminator::Resume { exn: *exn, sel: *sel },
        Terminator::Return { val } => Terminator::Return { val: *val },
        Terminator::Unreachable => Terminator::Unreachable,
    }
}

/// Incoming-edge counts per block, one per branch arm.
fn predecessor_counts(func: &Function) -> Vec<usize> {
    let mut preds = vec![0usize; func.blocks.len()];
    for block in func.blocks.iter() {
        if let Some(term) = &block.term {
            for succ in term.successors() {
                preds[succ.index()] += 1;
            }
        }
    }
    preds
}

/// Sink a block into its only predecessor across an unconditional
/// branch: the predecessor takes over the target's body, params and
/// terminator, with the target's params replaced by the branch args.
/// Iterating this removes branches the folders have made redundant and
/// the trampoline blocks mem2reg leaves around dead edges.
fn merge_single_pred_blocks(func: &mut Function, keep: &std::collections::HashSet<Block>) -> bool {
    let mut changed = false;
    // Each merge rewrites uses of the destination's params. Collect the
    // substitutions and sweep once: remapping per merge is O(function
    // size) and quadratic when many blocks collapse.
    let mut redirect: std::collections::HashMap<Value, Value> = std::collections::HashMap::new();
    loop {
        let preds = predecessor_counts(func);
        let mut merged = false;
        for idx in 0..func.blocks.len() {
            let pred = Block::from_usize(idx);
            let Some(Terminator::Br { dest, args }) = func.blocks[pred].term.clone() else {
                continue;
            };
            // The entry must stay the entry, and a shared or
            // self-referencing target cannot be sunk.
            if dest == pred || dest == func.entry || keep.contains(&dest) || preds[dest.index()] != 1 {
                continue;
            }
            if func.blocks[dest].term.is_none() || func.blocks[dest].params.len() != args.len() {
                continue;
            }
            let params = func.blocks[dest].params.clone();
            redirect.extend(params.iter().copied().zip(args.iter().copied()));
            func.blocks[dest].params.clear();
            let insts = std::mem::take(&mut func.blocks[dest].insts);
            for inst in &insts {
                func.insts[*inst].block = pred;
            }
            func.blocks[pred].insts.extend(insts);
            func.blocks[pred].term = func.blocks[dest].term.take();
            func.blocks[dest].term = Some(Terminator::Unreachable);
            changed = true;
            merged = true;
        }
        if !merged {
            break;
        }
    }
    if !redirect.is_empty() {
        collapse_chains(&mut redirect);
        func.remap_operands(&redirect);
    }
    changed
}

/// If-convert one diamond per fork per round: a conditional edge into a
/// block that only computes pure values and then joins the other edge
/// becomes unconditional computation at the fork plus selects at the
/// join. Conversions in other forks do not invalidate the use map: they
/// only move or duplicate uses into their own fork, which can turn a
/// confined value into an escaping one but never the reverse.
fn if_convert_diamonds(func: &mut Function, keep: &std::collections::HashSet<Block>) -> bool {
    const MAX_SPECULATED_INSNS: usize = 8;
    let mut changed = false;
    let mut uses = SoleUse::compute(func);
    loop {
        let mut reachable = func.reachable_blocks();
        let mut preds = predecessor_counts(func);
        uses.recompute(func);
        let mut converted = false;
        for idx in 0..func.blocks.len() {
            let fork = Block::from_usize(idx);
            if !reachable[idx] {
                continue;
            }
            let Some(Terminator::CondBr {
                cond,
                then_block,
                else_block,
                then_args,
                else_args,
            }) = func.blocks[fork].term.clone()
            else {
                continue;
            };
            for (arm, incoming, other, other_args) in [
                (then_block, then_args.clone(), else_block, else_args.clone()),
                (else_block, else_args.clone(), then_block, then_args.clone()),
            ] {
                if arm == fork || arm == other || arm == func.entry || other == func.entry || keep.contains(&arm) {
                    continue;
                }
                if !reachable[arm.index()] || preds[arm.index()] != 1 {
                    continue;
                }
                if func.blocks[arm].insts.len() > MAX_SPECULATED_INSNS {
                    continue;
                }
                let Some(Terminator::Br { dest, args: outgoing }) = func.blocks[arm].term.clone() else {
                    continue;
                };
                if dest == arm || dest == fork || dest == func.entry || func.blocks[dest].term.is_none() {
                    continue;
                }
                let params = func.blocks[arm].params.clone();
                if params.len() != incoming.len() {
                    continue;
                }
                if func.blocks[dest].params.len() != outgoing.len() {
                    continue;
                }
                if dest == other && func.blocks[dest].params.len() != other_args.len() {
                    continue;
                }
                if func.blocks[arm].insts.iter().any(|inst| !func.insts[*inst].kind.is_pure()) {
                    continue;
                }
                let local_values: Vec<Value> = params
                    .iter()
                    .copied()
                    .chain(func.blocks[arm].insts.iter().filter_map(|inst| func.insts[*inst].result))
                    .collect();
                let escapes_arm = local_values.iter().any(|value| !uses.confined_to(*value, arm));
                if escapes_arm {
                    continue;
                }
                if dest == other {
                    let differing = outgoing.iter().zip(&other_args).find(|(a, b)| a != b);
                    if let Some((arm_arg, other_arg)) = differing {
                        let ty = &func.values[*arm_arg].ty;
                        if !ty.is_scalar() || func.values[*other_arg].ty != *ty {
                            continue;
                        }
                    }
                }

                let mut map = std::collections::HashMap::new();
                for (param, arg) in params.iter().copied().zip(incoming.iter().copied()) {
                    map.insert(param, arg);
                }
                let insts = func.blocks[arm].insts.clone();
                let mut cloned = Vec::with_capacity(insts.len());
                for inst in insts {
                    let data = func.insts[inst].clone();
                    let result = data.result.map(|old| {
                        let fresh = func.values.push(ValueData {
                            ty: func.values[old].ty.clone(),
                            def: Def::Inst(Inst::from_usize(func.insts.len())),
                        });
                        map.insert(old, fresh);
                        fresh
                    });
                    let kind = remap_inst(&data.kind, |value| map.get(&value).copied().unwrap_or(value));
                    let fresh = func.insts.push(InstData {
                        block: fork,
                        kind,
                        result,
                        loc: data.loc,
                    });
                    if let Some(value) = result {
                        func.values[value].def = Def::Inst(fresh);
                    }
                    cloned.push(fresh);
                }
                func.blocks[fork].insts.extend(cloned);
                let outgoing: smallvec::SmallVec<[Value; 4]> = outgoing.iter().map(|value| map.get(value).copied().unwrap_or(*value)).collect();
                func.blocks[fork].term = Some(Terminator::CondBr {
                    cond,
                    then_block: if arm == then_block { dest } else { then_block },
                    else_block: if arm == else_block { dest } else { else_block },
                    then_args: if arm == then_block { outgoing.clone() } else { then_args.clone() },
                    else_args: if arm == else_block { outgoing } else { else_args.clone() },
                });
                func.blocks[arm].insts.clear();
                func.blocks[arm].params.clear();
                func.blocks[arm].term = Some(Terminator::Unreachable);
                reachable[arm.index()] = false;
                preds[arm.index()] -= 1;
                preds[dest.index()] += 1;
                changed = true;
                converted = true;
                break;
            }
        }
        if !converted {
            break;
        }
    }
    changed
}

/// For every value, the one block all of its uses live in — `None` when
/// they are spread over several blocks or it has no uses. Terminator
/// operands count as uses in the branching block, where they are
/// evaluated.
///
/// Dense tables keyed by `Value` index: hashing dominated this scan
/// when it was a `HashMap`, and `SimplifyCfg` runs it once per fixpoint
/// round.
struct SoleUse {
    seen: Vec<bool>,
    block: Vec<Option<Block>>,
    total: Vec<u32>,
}

impl SoleUse {
    fn compute(func: &Function) -> Self {
        let mut uses = SoleUse {
            seen: Vec::new(),
            block: Vec::new(),
            total: Vec::new(),
        };
        uses.recompute(func);
        uses
    }

    fn recompute(&mut self, func: &Function) {
        self.seen.clear();
        self.seen.resize(func.values.len(), false);
        self.block.clear();
        self.block.resize(func.values.len(), None);
        self.total.clear();
        self.total.resize(func.values.len(), 0);
        for (idx, data) in func.blocks.iter().enumerate() {
            let here = Block::from_usize(idx);
            for inst in &data.insts {
                func.insts[*inst].kind.for_each_operand(&mut |v| self.note(v, here));
            }
            if let Some(term) = &data.term {
                term.for_each_operand(&mut |v| self.note(v, here));
            }
        }
    }

    fn note(&mut self, value: Value, block: Block) {
        let index = value.index();
        self.total[index] += 1;
        if !self.seen[index] {
            self.seen[index] = true;
            self.block[index] = Some(block);
        } else if self.block[index] != Some(block) {
            self.block[index] = None;
        }
    }

    /// Move every use made by `kind` from `from` to `to`. Operands are
    /// counted first so a duplicated operand (e.g. `add x, x`) moves
    /// atomically; relocating one occurrence at a time would look like a
    /// spread and lose the value's single user block.
    fn relocate_operands(&mut self, kind: &InstKind, from: Block, to: Block) {
        let mut pending: smallvec::SmallVec<[(Value, u32); 4]> = smallvec::SmallVec::new();
        kind.for_each_operand(&mut |value| {
            if let Some(entry) = pending.iter_mut().find(|(v, _)| *v == value) {
                entry.1 += 1;
            } else {
                pending.push((value, 1));
            }
        });
        for (value, count) in pending {
            self.relocate(value, from, to, count);
        }
    }

    /// Move one use of `value` from `from` to `to`.
    fn relocate(&mut self, value: Value, from: Block, to: Block, count: u32) {
        let index = value.index();
        debug_assert!(self.seen[index], "relocating a use that was never noted");
        if self.block[index] == Some(from) {
            // All uses were here, so they all move to `to` only when this
            // was every one of them; otherwise they are now spread.
            self.block[index] = if count == self.total[index] { Some(to) } else { None };
        }
    }

    /// The one block all uses live in; `None` when unused or spread.
    fn sole_block(&self, value: Value) -> Option<Block> {
        let index = value.index();
        if self.seen[index] { self.block[index] } else { None }
    }

    /// Whether every use is in `block` (also true when there are none).
    fn confined_to(&self, value: Value, block: Block) -> bool {
        let index = value.index();
        !self.seen[index] || self.block[index] == Some(block)
    }
}

/// Move pure instructions into the successor that holds every use: a
/// computation only one arm of a branch needs should not run on the
/// other. Only a target whose sole predecessor is the current block
/// qualifies, so the instruction cannot start running more often than
/// before (a loop body reached from several blocks is off limits).
fn sink_pure_instructions(func: &mut Function) -> bool {
    let mut changed = false;
    // Sinking moves instructions but never rewires edges, so the
    // predecessor counts stay valid across rounds. Uses move with their
    // instructions, so `relocate` keeps the map current instead of
    // rehashing every operand each round.
    let preds = predecessor_counts(func);
    let mut uses = SoleUse::compute(func);
    loop {
        let mut moved = false;
        for idx in 0..func.blocks.len() {
            let block = Block::from_usize(idx);
            let Some(term) = func.blocks[block].term.clone() else {
                continue;
            };
            let sinks: Vec<Block> = term.successors().into_iter().filter(|d| *d != block && *d != func.entry && preds[d.index()] == 1).collect();
            if sinks.is_empty() {
                continue;
            }
            let insts = std::mem::take(&mut func.blocks[block].insts);
            let mut kept: Vec<Inst> = Vec::with_capacity(insts.len());
            // Back to front, so a value whose only user just sank is
            // considered again on the next round.
            for inst in insts.into_iter().rev() {
                let dest = func.insts[inst].result.and_then(|result| uses.sole_block(result)).filter(|dest| sinks.contains(dest));
                match dest {
                    Some(dest) if func.insts[inst].kind.is_pure() => {
                        func.insts[inst].block = dest;
                        uses.relocate_operands(&func.insts[inst].kind, block, dest);
                        // Front insertion plus reverse iteration keeps
                        // the original order within `dest`.
                        func.blocks[dest].insts.insert(0, inst);
                        moved = true;
                    }
                    _ => kept.push(inst),
                }
            }
            kept.reverse();
            func.blocks[block].insts = kept;
        }
        if !moved {
            return changed;
        }
        changed = true;
    }
}

// ---------------------------------------------------------------------------
// Loop rotation
// ---------------------------------------------------------------------------

/// Loop rotation as a standalone late pass (see `optimize_with`):
/// bottom-testing counted loops reshapes them out of the form the
/// vectorizer recognizes, so this runs only after LoopVec's reruns
/// have settled.
#[derive(Default)]
pub struct RotateLoops;

impl FunctionPass for RotateLoops {
    fn name(&self) -> &'static str {
        "rotate-loops"
    }

    fn run(&mut self, func: &mut Function) -> bool {
        rotate_loops(func)
    }
}

/// Rotate top-tested two-block loops into bottom-tested ones.
///
/// The frontend's loop shape is `header: icmp; brif body, exit` with
/// the body branching back, so every iteration pays a jump back to
/// the header, the test, and the phi moves on the latch edge. When
/// the header computes nothing but the test, rotate: a fresh
/// preheader clones the test on the initial values and chooses
/// body/exit, the latch clones it on the back-edge values, and the
/// header block retires. Runs after LoopVec/LICM in the pipeline,
/// whose shapes it would disturb; it is idempotent because the
/// rotated loop's header is the old body, whose first instruction is
/// body computation, not a lone test.
fn rotate_loops(func: &mut Function) -> bool {
    let mut changed = false;
    // One rotation per dominator recomputation: rotating rewires
    // edges, which invalidates the predecessor lists other loops'
    // entry-edge redirects rely on.
    for _ in 0..128 {
        if !rotate_one(func) {
            return changed;
        }
        changed = true;
    }
    changed
}

fn rotate_one(func: &mut Function) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let reachable = func.reachable_blocks();
    let dom = DomInfo::compute(func, &reachable);
    let loops = super::licm::natural_loops(func, &dom);
    for (header, set) in &loops {
        if reachable[header.index()] && try_rotate(func, &dom, *header, set) {
            return true;
        }
    }
    false
}

fn try_rotate(func: &mut Function, dom: &DomInfo, header: Block, set: &std::collections::HashSet<Block>) -> bool {
    if header == func.entry || func.blocks[header].lpad.is_some() || set.len() != 2 {
        return false;
    }
    // Vector loops rotate too: the top-tested shape pays a taken
    // jump back to the header every iteration on top of the test.
    // (Rotation runs after the vectorizer's reruns have settled, so
    // the synthesized body parameters cannot disturb it.)
    let latch = *set.iter().find(|b| **b != header).unwrap();
    if func.blocks[latch].lpad.is_some() {
        return false;
    }
    let Terminator::CondBr {
        cond,
        then_block,
        else_block,
        then_args,
        else_args,
    } = func.blocks[header].term.clone().unwrap_or(Terminator::Unreachable)
    else {
        return false;
    };
    // The header's instructions are pure computations cloned into
    // both test sites: the loop test itself plus any exit-argument
    // arithmetic the header performs (accumulator adds, say).
    let header_insts: Vec<Inst> = func.blocks[header].insts.clone();
    if header_insts.is_empty() || header_insts.iter().any(|&i| !func.insts[i].kind.is_pure()) {
        return false;
    }
    let test_result = cond;
    let Some(test_pos) = header_insts.iter().position(|&i| func.insts[i].result == Some(test_result)) else {
        return false;
    };
    if !matches!(func.insts[header_insts[test_pos]].kind, InstKind::Icmp { .. }) {
        return false;
    }
    let header_defined: std::collections::HashSet<Value> = header_insts.iter().filter_map(|&i| func.insts[i].result).collect();
    let snapshot: Vec<(InstKind, Value, Ty)> = header_insts
        .iter()
        .map(|&i| {
            let r = func.insts[i].result.expect("pure header inst has a result");
            (func.insts[i].kind.clone(), r, func.values[r].ty.clone())
        })
        .collect();
    let (body_args, exit, exit_args) = if then_block == latch && else_block != latch && else_block != header {
        (then_args.clone(), else_block, else_args.clone())
    } else if else_block == latch && then_block != latch && then_block != header {
        (else_args.clone(), then_block, then_args.clone())
    } else {
        return false;
    };
    if func.blocks[exit].lpad.is_some() || exit == latch {
        return false;
    }
    let Terminator::Br { dest, args: back_args } = func.blocks[latch].term.clone().unwrap_or(Terminator::Unreachable) else {
        return false;
    };
    if dest != header {
        return false;
    }
    let params: Vec<Value> = func.blocks[header].params.clone();
    if back_args.len() != params.len() || body_args.len() != func.blocks[latch].params.len() || exit_args.len() != func.blocks[exit].params.len() {
        return false;
    }
    let param_index: std::collections::HashMap<Value, usize> = params.iter().enumerate().map(|(i, p)| (*p, i)).collect();
    // Values the cloned header instructions and arms may name: a
    // header parameter or header-defined value (remapped per clone
    // site), a constant, or anything defined outside the loop.
    let outside_ok = |v: Value| -> bool {
        if param_index.contains_key(&v) || header_defined.contains(&v) {
            return true;
        }
        match value_block(func, v) {
            None => true,
            Some(b) => !set.contains(&b),
        }
    };
    for (kind, _, _) in &snapshot {
        let mut bad = false;
        kind.for_each_operand(&mut |v| {
            if !outside_ok(v) {
                bad = true;
            }
        });
        if bad {
            return false;
        }
    }
    if body_args.iter().chain(&exit_args).any(|&v| !outside_ok(v)) {
        return false;
    }
    // Header-parameter uses in the body are remapped to body
    // parameters: ones the header edge already passes through use
    // those, and the rest get fresh body parameters (the body has no
    // other predecessors in a two-block loop, and both rotated edges
    // — preheader and latch — will supply them). Header-parameter
    // uses in the exit block get the same treatment when the header
    // is the exit's only predecessor (the usual counted-loop shape:
    // the exit block still reads the induction variable), so both
    // rotated edges pass them through as fresh exit parameters. Any
    // other out-of-header use — other blocks, or the test result
    // used anywhere but the header branch — bails.
    let mut body_remap: std::collections::HashMap<Value, Value> = std::collections::HashMap::new();
    for (j, &arg) in body_args.iter().enumerate() {
        if param_index.contains_key(&arg) {
            body_remap.entry(arg).or_insert(func.blocks[latch].params[j]);
        }
    }
    let needs_param: Vec<Value> = params.iter().copied().filter(|p| !body_remap.contains_key(p)).collect();
    let mut exit_only_from_header = false;
    {
        let mut seen = false;
        for (idx, block) in func.blocks.iter().enumerate() {
            if let Some(term) = &block.term {
                for succ in term.successors() {
                    if succ == exit {
                        seen = true;
                        if Block::from_usize(idx) != header {
                            exit_only_from_header = false;
                            break;
                        }
                        exit_only_from_header = true;
                    }
                }
            }
            if seen && !exit_only_from_header {
                break;
            }
        }
        exit_only_from_header = seen && exit_only_from_header;
    }
    let mut exit_used_params: std::collections::HashSet<Value> = std::collections::HashSet::new();
    for (idx, block) in func.blocks.iter().enumerate() {
        let b = Block::from_usize(idx);
        if b == header {
            continue;
        }
        let mut bad = false;
        let mut check = |v: Value, bad: &mut bool| {
            if header_defined.contains(&v) {
                *bad = true;
            }
            if param_index.contains_key(&v) {
                if b == latch {
                } else if b == exit && exit_only_from_header {
                    exit_used_params.insert(v);
                } else {
                    *bad = true;
                }
            }
        };
        for &inst in &block.insts {
            func.insts[inst].kind.for_each_operand(&mut |v| check(v, &mut bad));
        }
        if let Some(term) = &block.term {
            term.for_each_operand(&mut |v| check(v, &mut bad));
        }
        if bad {
            return false;
        }
    }

    // Synthesize body parameters for header values the edge does not
    // pass through, extending the edge arguments with the header
    // parameters themselves (the preheader clone maps them onward).
    let mut body_args = body_args;
    for &p in &needs_param {
        let idx = func.blocks[latch].params.len() as u32;
        let ty = func.values[p].ty.clone();
        let np = func.values.push(ValueData { ty, def: Def::Param(latch, idx) });
        func.blocks[latch].params.push(np);
        body_remap.insert(p, np);
        body_args.push(p);
    }

    // Synthesize exit parameters for the header values the exit block
    // reads directly, extending the exit edge arguments with the
    // header parameters themselves (finish_rotate maps them through
    // the preheader and latch clones like the other exit arguments).
    let mut exit_args = exit_args;
    let mut exit_remap: std::collections::HashMap<Value, Value> = std::collections::HashMap::new();
    for &p in &params {
        if exit_used_params.contains(&p) {
            let idx = func.blocks[exit].params.len() as u32;
            let ty = func.values[p].ty.clone();
            let np = func.values.push(ValueData { ty, def: Def::Param(exit, idx) });
            func.blocks[exit].params.push(np);
            exit_remap.insert(p, np);
            exit_args.push(p);
        }
    }
    if !exit_remap.is_empty() {
        for &inst in &func.blocks[exit].insts.clone() {
            let kind = remap_inst(&func.insts[inst].kind, |v| exit_remap.get(&v).copied().unwrap_or(v));
            func.insts[inst].kind = kind;
        }
        if let Some(term) = &func.blocks[exit].term.clone() {
            let term = remap_term(term, |v| exit_remap.get(&v).copied().unwrap_or(v));
            func.blocks[exit].term = Some(term);
        }
    }

    // Rewrite the body's direct header-parameter uses to the body
    // parameters that carry them.
    if !body_remap.is_empty() {
        for &inst in &func.blocks[latch].insts.clone() {
            let kind = remap_inst(&func.insts[inst].kind, |v| body_remap.get(&v).copied().unwrap_or(v));
            func.insts[inst].kind = kind;
        }
    }
    let back_args: Vec<Value> = back_args.iter().map(|v| body_remap.get(v).copied().unwrap_or(*v)).collect();
    finish_rotate(
        func,
        dom,
        header,
        latch,
        exit,
        &params,
        &param_index,
        &snapshot,
        test_result,
        &body_args,
        &exit_args,
        &back_args,
        then_block == latch,
    )
}

#[allow(clippy::too_many_arguments)]
fn finish_rotate(
    func: &mut Function,
    dom: &DomInfo,
    header: Block,
    latch: Block,
    exit: Block,
    params: &[Value],
    _param_index: &std::collections::HashMap<Value, usize>,
    snapshot: &[(InstKind, Value, Ty)],
    test_result: Value,
    body_args: &[Value],
    exit_args: &[Value],
    back_args: &[Value],
    continues_then: bool,
) -> bool {
    let set: std::collections::HashSet<Block> = [header, latch].into_iter().collect();
    let param_tys: Vec<Ty> = params.iter().map(|p| func.values[*p].ty.clone()).collect();
    let preheader = func.push_block(param_tys);
    let pre_params: Vec<Value> = func.blocks[preheader].params.clone();

    let clone_into = |func: &mut Function, block: Block, seed: &std::collections::HashMap<Value, Value>| {
        let mut map = seed.clone();
        for (kind, result, ty) in snapshot {
            let new_kind = remap_inst(kind, |v| map.get(&v).copied().unwrap_or(v));
            let new = push_mir_inst(func, block, new_kind, ty.clone());
            map.insert(*result, new);
        }
        map
    };
    let seed_pre: std::collections::HashMap<Value, Value> = params.iter().enumerate().map(|(i, p)| (*p, pre_params[i])).collect();
    let seed_back: std::collections::HashMap<Value, Value> = params.iter().enumerate().map(|(i, p)| (*p, back_args[i])).collect();
    let map_pre_map = clone_into(func, preheader, &seed_pre);
    let map_back_map = clone_into(func, latch, &seed_back);
    let map_pre = |v: Value| map_pre_map.get(&v).copied().unwrap_or(v);
    let map_back = |v: Value| map_back_map.get(&v).copied().unwrap_or(v);
    let to_small = |args: &[Value], f: &dyn Fn(Value) -> Value| args.iter().map(|&v| f(v)).collect::<smallvec::SmallVec<[Value; 4]>>();

    // Preheader: cloned header instructions, then the original arms.
    let (pre_then, pre_then_args, pre_else, pre_else_args) = if continues_then {
        (latch, to_small(body_args, &map_pre), exit, to_small(exit_args, &map_pre))
    } else {
        (exit, to_small(exit_args, &map_pre), latch, to_small(body_args, &map_pre))
    };
    func.blocks[preheader].term = Some(Terminator::CondBr {
        cond: map_pre_map[&test_result],
        then_block: pre_then,
        else_block: pre_else,
        then_args: pre_then_args,
        else_args: pre_else_args,
    });

    // Latch: cloned header instructions on the back-edge values, same arms.
    // The latch's own parameters correspond to `body_args` (extended
    // with synthesized parameters), not to the header's: the
    // self-edge re-supplies them mapped through the back-edge clone,
    // exactly like the preheader edge maps them through its clone.
    debug_assert_eq!(body_args.len(), func.blocks[latch].params.len());
    let (then_block, then_args, else_block, else_args) = if continues_then {
        (latch, to_small(body_args, &map_back), exit, to_small(exit_args, &map_back))
    } else {
        (exit, to_small(exit_args, &map_back), latch, to_small(body_args, &map_back))
    };
    func.blocks[latch].term = Some(Terminator::CondBr {
        cond: map_back_map[&test_result],
        then_block,
        else_block,
        then_args,
        else_args,
    });

    // Entry edges now land on the preheader.
    for &pred in &dom.preds[header.index()] {
        if !set.contains(&pred) {
            super::preheader::redirect_entry(func, pred, header, preheader);
        }
    }
    // The header block retires.
    func.blocks[header].insts.clear();
    func.blocks[header].term = Some(Terminator::Unreachable);
    true
}

fn push_mir_inst(func: &mut Function, block: Block, kind: InstKind, ty: Ty) -> Value {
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
    func.blocks[block].insts.push(inst);
    result
}

/// Sink pure computations that feed only one conditional arm's
/// arguments into a fresh block on that edge.
///
/// Loop rotation clones the header's exit-argument arithmetic
/// (the outer accumulator's `s += t`, say) into the latch, where
/// it then runs on every iteration although only the exit edge
/// consumes it. Splitting the exit edge and recomputing there
/// pays the arithmetic once per loop exit. Only values whose
/// sole use in the function is that one arm argument move, the
/// clones keep the original block order, and every operand is
/// already available on the edge (the new block is dominated by
/// the branching block).
#[derive(Default)]
pub struct SinkBranchArgs;

impl FunctionPass for SinkBranchArgs {
    fn name(&self) -> &'static str {
        "sink-branch-args"
    }

    fn run(&mut self, func: &mut Function) -> bool {
        let mut changed = false;
        // Sinking one edge cannot create new candidates on other
        // edges (the clones' only use is the fresh block's branch),
        // so one sweep per newly created block layer is enough;
        // the bound is a safety net.
        for _ in 0..16 {
            if !sink_one_round(func) {
                return changed;
            }
            changed = true;
        }
        changed
    }
}

fn sink_one_round(func: &mut Function) -> bool {
    // Use counts over block insts and terminators.
    let mut uses: Vec<u32> = vec![0; func.values.len()];
    for block in func.blocks.iter() {
        for &inst in &block.insts {
            func.insts[inst].kind.for_each_operand(&mut |v| uses[v.index()] += 1);
        }
        if let Some(term) = &block.term {
            term.for_each_operand(&mut |v| uses[v.index()] += 1);
        }
    }
    let mut changed = false;
    let nblocks = func.blocks.len();
    for idx in 0..nblocks {
        let block = Block::from_usize(idx);
        let Some(Terminator::CondBr {
            cond,
            then_block,
            else_block,
            then_args,
            else_args,
        }) = func.blocks[block].term.clone()
        else {
            continue;
        };
        if then_block == else_block {
            continue;
        }
        // Only the exit arm of a self-loop latch: the other arm
        // loops back to this block, so the sunk computation runs
        // once per loop exit instead of once per iteration.
        // Sinkable arms on ordinary branches would only reshuffle
        // block layout for no frequency win.
        let arms: [(bool, Block, &smallvec::SmallVec<[Value; 4]>); 2] = [(true, then_block, &then_args), (false, else_block, &else_args)];
        if !arms.iter().any(|(_, dest, _)| *dest == block) {
            continue;
        }
        for (is_then, dest, args) in arms {
            if dest == block {
                continue;
            }
            if dest == block || dest == func.entry || func.blocks[dest].lpad.is_some() || args.is_empty() {
                continue;
            }
            // Candidates: pure insts defined in `block` whose only
            // use anywhere is this arm's argument list.
            let mut candidate_insts: Vec<Inst> = Vec::new();
            let is_candidate = |func: &Function, v: Value| -> Option<Inst> {
                if uses[v.index()] != 1 {
                    return None;
                }
                let Def::Inst(inst) = func.values[v].def else { return None };
                if func.insts[inst].block != block || !func.insts[inst].kind.is_pure() {
                    return None;
                }
                Some(inst)
            };
            for &arg in args.iter() {
                if let Some(inst) = is_candidate(func, arg)
                    && !candidate_insts.contains(&inst)
                {
                    candidate_insts.push(inst);
                }
            }
            if candidate_insts.is_empty() {
                continue;
            }
            // A candidate may depend on another candidate defined
            // later in the block only through SSA back-references,
            // which cannot occur; block order is a valid schedule.
            let edge = func.push_block(vec![]);
            let mut map: std::collections::HashMap<Value, Value> = std::collections::HashMap::new();
            for &inst in &func.blocks[block].insts.clone() {
                if !candidate_insts.contains(&inst) {
                    continue;
                }
                let data = func.insts[inst].clone();
                let Some(old) = data.result else { continue };
                let kind = remap_inst(&data.kind, |v| map.get(&v).copied().unwrap_or(v));
                let new = push_mir_inst(func, edge, kind, func.values[old].ty.clone());
                // push_mir_inst stamps no loc; keep the original.
                let fresh = func.values[new].def.clone();
                if let Def::Inst(fresh_inst) = fresh {
                    func.insts[fresh_inst].loc = data.loc;
                }
                map.insert(old, new);
            }
            let new_args: smallvec::SmallVec<[Value; 4]> = args.iter().map(|&v| map.get(&v).copied().unwrap_or(v)).collect();
            func.blocks[edge].term = Some(Terminator::Br { dest, args: new_args });
            // The branching arm now enters the edge block with no
            // arguments (it has no parameters); every other value
            // it referenced still dominates the edge block.
            if let Some(Terminator::CondBr {
                then_block,
                else_block,
                then_args,
                else_args,
                ..
            }) = &mut func.blocks[block].term
            {
                if is_then {
                    *then_block = edge;
                    then_args.clear();
                } else {
                    *else_block = edge;
                    else_args.clear();
                }
                let _ = cond;
            }
            changed = true;
        }
    }
    changed
}

#[cfg(test)]
mod tests;
