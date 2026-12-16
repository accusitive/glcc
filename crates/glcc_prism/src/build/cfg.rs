//! CFG region reconstruction: the structurizer.
//!
//! MIR's reducible, goto-free control flow rebuilds into PrismIR
//! regions. Dominator back edges mark loop headers, a branch's join is
//! the earliest block every arm reaches without crossing an enclosing
//! stop, and every other edge is a break, continue, or return. The
//! values flowing across those edges materialize as the region
//! statements' phi lists.

use std::collections::{HashMap, HashSet};
use std::vec::Vec;

use smallvec::SmallVec;

use glcc_mir::ir::{Block, Def, InstKind, Terminator, Value};

use super::FnBuilder;
use super::helpers::{fcmp_code, icmp_code};
use super::lower::PVal;
use crate::ir::{Body, CmpCode, RegTy, Setp, Src, Stmt, VReg};

/// Why the structurizer stopped at a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StopKind {
    /// An `if` join in the current scope: arms record their edge args,
    /// no statement.
    Join,
    /// A loop header: the edge is a `continue` of that loop.
    Continue,
    /// A loop exit: the edge is a `break` of that loop.
    Break,
    /// Another `switch` case's body: reaching it is fallthrough,
    /// which prism does not support yet.
    CaseEntry,
}

/// What one structured walk produced.
pub(super) struct Walked {
    pub(super) body: Body,
    /// Stops reached from inside this subtree, with the edge args per
    /// incoming edge, in discovery order. Entries for the consuming
    /// scope are removed as they are consumed; entries for
    /// enclosing-scope stops propagate up.
    pub(super) exits: HashMap<Block, Vec<SmallVec<[VReg; 4]>>>,
}

/// One level of a `switch` chain: the body built so far (this case's
/// `setp` and `if`, with the deeper chain nested in the `if`'s else)
/// plus what the chain's fall-through contributes to the switch join.
struct ChainOut {
    body: Body,
    join_entry: Option<SmallVec<[VReg; 4]>>,
    exits: HashMap<Block, Vec<SmallVec<[VReg; 4]>>>,
}

impl FnBuilder<'_> {
    /// Walk one structured region starting at `block`, entered with
    /// `entry_args`. Returns the statements built and the stops the
    /// subtree reached.
    pub(super) fn walk(&mut self, start: Block, start_args: &[Value], env: &mut HashMap<Value, PVal>, stops: &HashMap<Block, StopKind>) -> Result<Walked, String> {
        self.walk_inner(start, start_args, env, stops, false)
    }

    /// Region entries (`entering`) skip the stop check: a loop's body
    /// walk starts at its own header, which is the `continue` target.
    fn walk_inner(&mut self, start: Block, start_args: &[Value], env: &mut HashMap<Value, PVal>, stops: &HashMap<Block, StopKind>, entering: bool) -> Result<Walked, String> {
        // An edge straight into a stop: record it (or emit its
        // statement) without entering the block.
        if !entering && let Some(kind) = stops.get(&start) {
            let mut body = Body::new();
            let args = self.edge_args(start_args, env, &mut body)?;
            return self.finish_stop(*kind, start, args, body, HashMap::new());
        }

        let mut body = Body::new();
        let mut exits: HashMap<Block, Vec<SmallVec<[VReg; 4]>>> = HashMap::new();
        let mut block = start;
        let mut entry_args: Vec<Value> = start_args.to_vec();
        let mut first = entering;
        loop {
            let natural = self.natural_loop(block);
            if !natural.is_empty() && !first {
                let built = self.build_loop(block, &entry_args, natural, env, stops)?;
                body.stmts.extend(built.body.stmts);
                merge_exits(&mut exits, built.exits);
                return Ok(Walked { body, exits });
            }
            first = false;
            if !self.visited.insert(block) {
                return Err("prism: control flow is not tree-structured (a block merged outside a join)".to_string());
            }
            // Single-predecessor block parameters rename directly.
            let params = self.func.blocks[block].params.clone();
            for (param, arg) in params.iter().zip(entry_args.iter()) {
                let value = self.pval_of(*arg, env)?;
                env.insert(*param, value);
            }
            let insts = self.func.blocks[block].insts.clone();
            for inst in insts {
                self.lower_inst(inst, env, &mut body)?;
            }
            let Some(term) = self.func.blocks[block].term.clone() else {
                return Err("prism: block without a terminator".to_string());
            };
            match term {
                Terminator::Return { val } => {
                    let outputs: Vec<RegTy> = self.interface.outputs.iter().map(|leaf| leaf.ty).collect();
                    let val = match val {
                        Some(v) => self.pval_of(v, env)?,
                        None => {
                            if outputs.is_empty() {
                                PVal::Agg(Vec::new())
                            } else {
                                return Err("prism: entry returned nothing but the interface has outputs".to_string());
                            }
                        }
                    };
                    let regs = self.flatten_regs(&val, &outputs, &mut body)?;
                    body.stmts.push(Stmt::Exit(regs));
                    return Ok(Walked { body, exits });
                }
                Terminator::Unreachable => return Ok(Walked { body, exits }),
                Terminator::BrOnCast { .. } => return Err("prism: WasmGC br_on_cast is only supported by the wasm backend".to_string()),
                Terminator::Br { dest, args } => match stops.get(&dest) {
                    Some(kind) => {
                        let args = self.edge_args(&args, env, &mut body)?;
                        return self.finish_stop(*kind, dest, args, body, exits);
                    }
                    None => {
                        block = dest;
                        entry_args = args.to_vec();
                    }
                },
                Terminator::CondBr {
                    cond,
                    then_block,
                    else_block,
                    then_args,
                    else_args,
                } => {
                    if then_block == else_block {
                        // Degenerate branch: one continuation.
                        match stops.get(&then_block) {
                            Some(kind) => {
                                let args = self.edge_args(&then_args, env, &mut body)?;
                                return self.finish_stop(*kind, then_block, args, body, exits);
                            }
                            None => {
                                block = then_block;
                                entry_args = then_args.to_vec();
                                continue;
                            }
                        }
                    }
                    let join = self.branch_join(block, &[then_block, else_block], stops);
                    let mut arm_stops = stops.clone();
                    let mut join_is_new = false;
                    if let Some(join) = join
                        && !stops.contains_key(&join)
                    {
                        arm_stops.insert(join, StopKind::Join);
                        join_is_new = true;
                    }
                    let pred = self.setp_for_cond(cond, env, &mut body)?;
                    let mut then_env = env.clone();
                    let mut else_env = env.clone();
                    let then_walk = self.walk(then_block, &then_args, &mut then_env, &arm_stops)?;
                    let else_walk = self.walk(else_block, &else_args, &mut else_env, &arm_stops)?;
                    let then_body = then_walk.body;
                    let els_body = else_walk.body;
                    let mut then_exits = then_walk.exits;
                    let mut else_exits = else_walk.exits;
                    if !join_is_new {
                        // The arms reconverge at an enclosing scope's
                        // stop (or never reconverge): their statements
                        // (including breaks and returns) still belong
                        // under this if.
                        body.stmts.push(Stmt::If {
                            pred,
                            then: then_body,
                            els: els_body,
                            results: Vec::new(),
                        });
                        merge_exits(&mut exits, then_exits);
                        merge_exits(&mut exits, else_exits);
                        return Ok(Walked { body, exits });
                    }
                    let join = join.expect("join known");
                    let then_entry = then_exits.remove(&join).ok_or("prism: branch join not reached from the then arm")?;
                    let else_entry = else_exits.remove(&join).ok_or("prism: branch join not reached from the else arm")?;
                    let (then_entry, else_entry) = (single_entry(then_entry)?, single_entry(else_entry)?);
                    let params = self.func.blocks[join].params.clone();
                    if params.len() != then_entry.len() || params.len() != else_entry.len() {
                        return Err("prism: join arity mismatch".to_string());
                    }
                    let mut results = Vec::with_capacity(params.len());
                    for (index, param) in params.iter().enumerate() {
                        let join_reg = self.push_reg(self.reg_ty(*param));
                        results.push((join_reg, then_entry[index], else_entry[index]));
                        env.insert(*param, PVal::V(join_reg));
                    }
                    body.stmts.push(Stmt::If {
                        pred,
                        then: then_body,
                        els: els_body,
                        results,
                    });
                    merge_exits(&mut exits, then_exits);
                    merge_exits(&mut exits, else_exits);
                    block = join;
                    entry_args.clear();
                }
                Terminator::Switch { scrutinee, cases, default } => {
                    if cases.is_empty() {
                        // `switch` with no cases is its default.
                        return self.walk(default, &[], env, stops).map(|walked| Walked {
                            body: {
                                let mut body = body;
                                body.stmts.extend(walked.body.stmts);
                                body
                            },
                            exits: walked.exits,
                        });
                    }
                    let join = self.branch_join(block, &cases.iter().map(|(_, b)| *b).chain([default]).collect::<Vec<_>>(), stops);
                    let mut arm_stops = stops.clone();
                    let mut join_is_new = false;
                    if let Some(join) = join
                        && !stops.contains_key(&join)
                    {
                        arm_stops.insert(join, StopKind::Join);
                        join_is_new = true;
                    }
                    // Every other case's body is off-limits (no
                    // fallthrough).
                    for (_, target) in &cases {
                        arm_stops.entry(*target).or_insert(StopKind::CaseEntry);
                    }
                    arm_stops.entry(default).or_insert(StopKind::CaseEntry);
                    let scrutinee = self.src_of(scrutinee, env)?;
                    let join_regs: Vec<VReg> = match (join_is_new, join) {
                        (true, Some(join)) => self.func.blocks[join].params.iter().map(|p| self.push_reg(self.reg_ty(*p))).collect(),
                        _ => Vec::new(),
                    };
                    let chain = self.switch_chain(&scrutinee, &cases, default, env, &arm_stops, join, &join_regs, false)?;
                    body.stmts.extend(chain.body.stmts);
                    if !join_is_new {
                        merge_exits(&mut exits, chain.exits);
                        return Ok(Walked { body, exits });
                    }
                    let join = join.expect("join known");
                    for (param, reg) in self.func.blocks[join].params.iter().zip(&join_regs) {
                        env.insert(*param, PVal::V(*reg));
                    }
                    merge_exits(&mut exits, chain.exits);
                    block = join;
                    entry_args.clear();
                }
                Terminator::Invoke { .. } | Terminator::Resume { .. } => {
                    return Err("prism: exception control flow in a shader".to_string());
                }
            }
        }
    }

    /// Record a stop edge: joins record their args; loop edges emit
    /// their statement.
    fn finish_stop(
        &mut self,
        kind: StopKind,
        block: Block,
        args: SmallVec<[VReg; 4]>,
        mut body: Body,
        mut exits: HashMap<Block, Vec<SmallVec<[VReg; 4]>>>,
    ) -> Result<Walked, String> {
        match kind {
            StopKind::Join => {
                exits.entry(block).or_default().push(args);
            }
            StopKind::Continue => body.stmts.push(Stmt::Continue(args)),
            StopKind::Break => body.stmts.push(Stmt::Break(args)),
            StopKind::CaseEntry => {
                return Err("prism: switch fallthrough is not supported; end each case with break".to_string());
            }
        }
        Ok(Walked { body, exits })
    }

    /// The nested `if`-chain of a `switch`: one `setp`+`if` per case,
    /// the default as the innermost else. Returns the chain body, the
    /// join args the chain's fall-through contributes (the default's
    /// edge args, when the join is in scope), and the outer stops the
    /// chain's arms hit.
    fn switch_chain(
        &mut self,
        scrutinee: &Src,
        cases: &[(i128, Block)],
        default: Block,
        env: &mut HashMap<Value, PVal>,
        arm_stops: &HashMap<Block, StopKind>,
        join: Option<Block>,
        join_regs: &[VReg],
        nested: bool,
    ) -> Result<ChainOut, String> {
        let Some(((value, target), rest)) = cases.split_first() else {
            let mut own_stops = arm_stops.clone();
            own_stops.remove(&default);
            let walk = self.walk(default, &[], env, &own_stops)?;
            let mut exits = walk.exits;
            let join_entry = match join {
                Some(join) => {
                    let entry = exits.remove(&join).ok_or("prism: switch default does not reach the switch join")?;
                    Some(single_entry(entry)?)
                }
                None => None,
            };
            return Ok(ChainOut {
                body: walk.body,
                join_entry,
                exits,
            });
        };
        let mut own_stops = arm_stops.clone();
        own_stops.remove(target);
        let then_walk = self.walk(*target, &[], env, &own_stops)?;
        let mut chain = self.switch_chain(scrutinee, rest, default, env, arm_stops, join, &[], true)?;
        let mut then_exits = then_walk.exits;
        let pred = self.push_reg(RegTy::Pred);
        let mut body = Body::new();
        body.stmts.push(Stmt::Setp(Setp {
            dst: pred,
            code: CmpCode::Eq,
            a: scrutinee.clone(),
            b: Src::ConstI32(*value as i32),
        }));
        let mut results = Vec::new();
        if let Some(join) = join {
            let then_entry = then_exits.remove(&join).ok_or("prism: switch case does not reach the switch join")?;
            let then_entry = single_entry(then_entry)?;
            let else_entry = chain.join_entry.clone().ok_or("prism: switch chain lost its join entry")?;
            if then_entry.len() != else_entry.len() {
                return Err("prism: switch join arity mismatch".to_string());
            }
            // The outermost `if` defines the canonical join registers the
            // surrounding MIR expects; each nested level needs its own
            // fresh phis (reusing the outer ones defines them twice).
            let level_regs: Vec<VReg> = if nested {
                then_entry
                    .iter()
                    .map(|value| {
                        let ty = self.program.reg_ty(*value);
                        self.push_reg(ty)
                    })
                    .collect()
            } else {
                if join_regs.len() != then_entry.len() {
                    return Err("prism: switch join arity mismatch".to_string());
                }
                join_regs.to_vec()
            };
            for (index, reg) in level_regs.iter().enumerate() {
                results.push((*reg, then_entry[index], else_entry[index]));
            }
            chain.join_entry = Some(level_regs.into_iter().collect());
        }
        body.stmts.push(Stmt::If {
            pred,
            then: then_walk.body,
            els: chain.body,
            results,
        });
        merge_exits(&mut chain.exits, then_exits);
        Ok(ChainOut {
            body,
            join_entry: chain.join_entry,
            exits: chain.exits,
        })
    }

    /// The join block of a multi-way branch: the first block both arm
    /// flows reach without crossing an enclosing stop, in dominance
    /// order. Arms that terminate (return/break) contribute nothing;
    /// when the surviving flows do not reconverge inside the scope,
    /// their blocks fold into the arms themselves.
    fn branch_join(&self, branch: Block, targets: &[Block], stops: &HashMap<Block, StopKind>) -> Option<Block> {
        let reachable = self.func.reachable_blocks();
        let mut common: Option<HashSet<Block>> = None;
        for target in targets {
            let reach = self.reach_restricted(*target, stops, &reachable);
            common = Some(match common {
                None => reach,
                Some(prev) => prev.intersection(&reach).copied().collect(),
            });
        }
        let common = common?;
        let rpo = glcc_mir::passes::reverse_postorder(self.func, &reachable);
        let mut rpo_index = vec![usize::MAX; self.func.blocks.len()];
        for (i, &b) in rpo.iter().enumerate() {
            rpo_index[b.index()] = i;
        }
        let mut candidates: Vec<Block> = common.into_iter().filter(|b| !stops.contains_key(b) && *b != branch).collect();
        candidates.sort_by_key(|b| rpo_index[b.index()]);
        // The join is the earliest candidate the other candidates all
        // flow into (the innermost convergence of nested joins).
        for (position, candidate) in candidates.iter().enumerate() {
            let reach = self.reach_restricted(*candidate, stops, &reachable);
            if candidates.iter().enumerate().all(|(other, b)| other == position || reach.contains(b)) {
                return Some(*candidate);
            }
        }
        None
    }

    /// Blocks reachable from `start` without crossing a stop: the
    /// region this arm's flow lives in.
    fn reach_restricted(&self, start: Block, stops: &HashMap<Block, StopKind>, reachable: &[bool]) -> HashSet<Block> {
        let mut seen: HashSet<Block> = HashSet::new();
        let mut work = vec![start];
        seen.insert(start);
        while let Some(block) = work.pop() {
            if block != start && stops.contains_key(&block) {
                continue;
            }
            if let Some(term) = &self.func.blocks[block].term {
                for succ in term.successors() {
                    if reachable[succ.index()] && seen.insert(succ) {
                        work.push(succ);
                    }
                }
            }
        }
        seen
    }

    /// The natural-loop block set of `block`, empty when `block` is
    /// not a loop header.
    fn natural_loop(&self, header: Block) -> Vec<Block> {
        let mut work: Vec<Block> = self.dom.preds[header.index()]
            .iter()
            .copied()
            .filter(|&pred| self.dom.dominates(header, pred, self.func.entry))
            .collect();
        if work.is_empty() {
            return Vec::new();
        }
        let mut set = vec![header];
        let mut seen: HashSet<Block> = HashSet::new();
        seen.insert(header);
        while let Some(block) = work.pop() {
            if !seen.insert(block) {
                continue;
            }
            set.push(block);
            for &pred in &self.dom.preds[block.index()] {
                work.push(pred);
            }
        }
        set
    }

    fn build_loop(&mut self, header: Block, entry_args: &[Value], natural: Vec<Block>, env: &mut HashMap<Value, PVal>, stops: &HashMap<Block, StopKind>) -> Result<Walked, String> {
        let loop_set: HashSet<Block> = natural.into_iter().collect();
        let mut exit_targets: Vec<Block> = Vec::new();
        for block in &loop_set {
            if let Some(term) = &self.func.blocks[*block].term {
                for succ in term.successors() {
                    if !loop_set.contains(&succ) && !exit_targets.contains(&succ) {
                        exit_targets.push(succ);
                    }
                }
            }
        }
        if exit_targets.len() > 1 {
            return Err("prism: loop exits to more than one block".to_string());
        }
        let exit = exit_targets.into_iter().next();

        let mut body = Body::new();
        let mut exits: HashMap<Block, Vec<SmallVec<[VReg; 4]>>> = HashMap::new();

        // Carried registers: the header's parameters, initialized from
        // the entry edge. The signature parameters of the original
        // entry (a `do`-while whose body starts there) pass through
        // unchanged — they are the interface, not loop state.
        let params = self.func.blocks[header].params.clone();
        let sig_params = if header == self.orig_entry { self.func.sig.params.len() } else { 0 };
        let mut carried = Vec::new();
        for (index, param) in params.iter().enumerate() {
            let arg = entry_args.get(index).ok_or("prism: loop entry arity mismatch")?;
            if index < sig_params {
                let value = self.pval_of(*arg, env)?;
                env.insert(*param, value);
                continue;
            }
            let ty = self.reg_ty(*param);
            let phi = self.push_reg(ty);
            let init = self.pval_of(*arg, env)?;
            let init = self.materialize(&init, ty, &mut body)?;
            carried.push((phi, init));
            env.insert(*param, PVal::V(phi));
        }

        let mut body_stops = stops.clone();
        body_stops.insert(header, StopKind::Continue);
        if let Some(exit) = exit {
            body_stops.insert(exit, StopKind::Break);
        }

        let body_walk = self.walk_inner(header, &[], env, &body_stops, true)?;
        for (block, entries) in body_walk.exits {
            if Some(block) == exit || block == header {
                // This loop's own break/continue edges: their
                // statements were emitted inside the body.
                continue;
            }
            exits.entry(block).or_default().extend(entries);
        }

        let results: Vec<VReg> = exit
            .map(|exit| self.func.blocks[exit].params.iter().map(|param| self.push_reg(self.reg_ty(*param))).collect())
            .unwrap_or_default();
        body.stmts.push(Stmt::Loop {
            carried,
            body: body_walk.body,
            results: results.clone(),
        });

        if let Some(exit) = exit {
            if stops.contains_key(&exit) {
                // The exit block belongs to an enclosing scope (an
                // `if` join or an outer stop): the loop's exit
                // registers are this subtree's contribution to it.
                exits.entry(exit).or_default().push(results.iter().copied().collect());
                return Ok(Walked { body, exits });
            }
            for (param, reg) in self.func.blocks[exit].params.iter().zip(&results) {
                env.insert(*param, PVal::V(*reg));
            }
            let continuation = self.walk(exit, &[], env, stops)?;
            body.stmts.extend(continuation.body.stmts);
            for (block, entries) in continuation.exits {
                exits.entry(block).or_default().extend(entries);
            }
        }
        Ok(Walked { body, exits })
    }

    /// Edge arguments materialized into registers.
    fn edge_args(&mut self, args: &[Value], env: &mut HashMap<Value, PVal>, body: &mut Body) -> Result<SmallVec<[VReg; 4]>, String> {
        let mut out = SmallVec::new();
        for arg in args {
            let val = self.pval_of(*arg, env)?;
            let ty = self.reg_ty(*arg);
            out.push(self.materialize(&val, ty, body)?);
        }
        Ok(out)
    }

    /// Predicate for a branch condition: a direct comparison lowers to
    /// `setp` with the comparison's own code; any other boolean (an
    /// `and`/`or`/`select` chain, a widened comparison) tests as
    /// `!= 0`.
    fn setp_for_cond(&mut self, cond: Value, env: &mut HashMap<Value, PVal>, body: &mut Body) -> Result<VReg, String> {
        let (code, a, b) = match self.def_kind(cond) {
            Some(InstKind::Icmp { pred, lhs, rhs }) => (icmp_code(pred), lhs, Some(rhs)),
            Some(InstKind::Fcmp { pred, lhs, rhs }) => (fcmp_code(pred), lhs, Some(rhs)),
            _ => (CmpCode::Ne, cond, None),
        };
        let a = self.src_of(a, env)?;
        let b = match b {
            Some(b) => self.src_of(b, env)?,
            None => Src::ConstI32(0),
        };
        let dst = self.push_reg(RegTy::Pred);
        body.stmts.push(Stmt::Setp(Setp { dst, code, a, b }));
        Ok(dst)
    }

    fn def_kind(&self, v: Value) -> Option<InstKind> {
        match &self.func.values[v].def {
            Def::Inst(id) => Some(self.func.insts[*id].kind.clone()),
            _ => None,
        }
    }
}

fn single_entry(entries: Vec<SmallVec<[VReg; 4]>>) -> Result<SmallVec<[VReg; 4]>, String> {
    if entries.len() != 1 {
        return Err("prism: a join has more than one incoming edge from one arm".to_string());
    }
    Ok(entries.into_iter().next().expect("one entry"))
}

fn merge_exits(exits: &mut HashMap<Block, Vec<SmallVec<[VReg; 4]>>>, walked: HashMap<Block, Vec<SmallVec<[VReg; 4]>>>) {
    for (block, entries) in walked {
        exits.entry(block).or_default().extend(entries);
    }
}
