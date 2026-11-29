//! CFG simplification: branch folding, block merging/threading,
//! if-conversion, and sinking pure instructions to their sole user.

use crate::ir::{Block, Def, Function, Inst, InstData, InstKind, Terminator, Value, ValueData, remap_inst};
use crate::pass::FunctionPass;
use crate::ty::Ty;

use super::{collapse_chains, int_const, DomInfo};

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
        changed |= thread_trivial_blocks(func);
        changed |= merge_identical_blocks(func);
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
        changed |= merge_single_pred_blocks(func);
        changed |= if_convert_diamonds(func);
        // The converted arm now shares its destination with the other
        // arm; fold the fork into selects in the same run.
        changed |= fold_redundant_successors(func);
        changed |= sink_pure_instructions(func);
        changed
    }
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
fn thread_trivial_blocks(func: &mut Function) -> bool {
    let reachable = func.reachable_blocks();
    let dom = DomInfo::compute(func, &reachable);
    let entry = func.entry;
    let mut changed = false;
    for idx in 0..func.blocks.len() {
        let pred = Block::from_usize(idx);
        if !reachable[idx] {
            continue;
        }
        let Some(term) = func.blocks[pred].term.clone() else {
            continue;
        };
        let replacement = match term {
            Terminator::Br { dest, .. } => thread_edge(func, &dom, entry, pred, dest).map(|(dest, args)| Terminator::Br { dest, args }),
            Terminator::CondBr {
                cond,
                then_block,
                else_block,
                then_args,
                else_args,
            } => {
                let then = thread_edge(func, &dom, entry, pred, then_block);
                let otherwise = thread_edge(func, &dom, entry, pred, else_block);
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

fn thread_edge(func: &Function, dom: &DomInfo, entry: Block, pred: Block, target: Block) -> Option<(Block, smallvec::SmallVec<[Value; 4]>)> {
    if target == pred || target == entry {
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
            && !dom.dominates(def_block, pred, entry) {
                return None;
            }
    }
    Some((*dest, args.clone()))
}

/// Merge structurally identical empty terminators (`ret 1`, `br b3`,
/// `unreachable`, ...) so branch fans that only differ in which copy of
/// the same tail they enter share one block.
fn merge_identical_blocks(func: &mut Function) -> bool {
    let reachable = func.reachable_blocks();
    let mut keeper: Vec<Option<Block>> = vec![None; func.blocks.len()];
    for index in 0..func.blocks.len() {
        let block = Block::from_usize(index);
        if block == func.entry || !reachable[index] {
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
            if candidate == func.entry || keeper[other].is_some() || !reachable[other] {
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
        Terminator::Invoke { callee, args, sig, normal, normal_args, unwind } => Terminator::Invoke {
            callee: *callee,
            args: args.clone(),
            sig: sig.clone(),
            normal: remap(*normal),
            normal_args: normal_args.clone(),
            unwind: remap(*unwind),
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
fn merge_single_pred_blocks(func: &mut Function) -> bool {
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
            if dest == pred || dest == func.entry || preds[dest.index()] != 1 {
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
fn if_convert_diamonds(func: &mut Function) -> bool {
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
                if arm == fork || arm == other || arm == func.entry || other == func.entry {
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
        self.total[index] -= count;
        if self.block[index] == Some(from) {
            // All uses were here, so the rest are now in `to` only when
            // these were the last ones.
            self.block[index] = if self.total[index] == 0 { Some(to) } else { None };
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
