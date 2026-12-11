//! Full unrolling for small counted loops.
//!
//! A natural loop can be replaced by straight-line code when its trip
//! count is known: the induction variable starts at a constant, the
//! latch updates it by a constant step, and the header compares it
//! against a constant. This pass emits one copy of the loop per
//! iteration plus a final header copy whose exit edge replaces the
//! loop. Constant propagation then folds the copies, so a loop like
//! `for (int i = 0; i < 2; i++) sum += 1;` becomes `sum += 2`.
//!
//! Only loops with one latch and one exit at the header are considered.
//! A `break`, a return, or any other edge leaving the loop keeps the
//! dynamic trip count, and loops above [`MAX_TRIP_COUNT`] stay rolled
//! so a large constant bound cannot blow up the function.

use std::collections::{HashMap, HashSet};

use smallvec::SmallVec;

use crate::ir::{Block, BlockData, Def, Function, IcmpPred, InstData, InstKind, Terminator, Value, ValueData, remap_inst};
use crate::pass::FunctionPass;

use super::licm::natural_loops;
use super::{DomInfo, eval_icmp, int_const};

/// Largest trip count expanded into straight-line code.
const MAX_TRIP_COUNT: usize = 8;

/// Largest loop body (in instructions) worth expanding. Big bodies are
/// left rolled even when the trip count is small.
const MAX_LOOP_INSTS: usize = 64;

/// Fully unroll counted natural loops, within the size budgets the
/// caller chose: loops with more than `max_trip_count` trips or more
/// than `max_loop_insts` instructions stay rolled.
#[derive(Clone, Copy)]
pub struct LoopUnroll {
    pub max_trip_count: usize,
    pub max_loop_insts: usize,
    /// Runtime-trip partial unroll factor (0 = off, else a power of
    /// two): counted loops whose trip count is not a known constant
    /// get a guarded unrolled main loop plus the original loop as
    /// the scalar remainder.
    pub partial_factor: usize,
}

impl Default for LoopUnroll {
    fn default() -> Self {
        LoopUnroll {
            max_trip_count: MAX_TRIP_COUNT,
            max_loop_insts: MAX_LOOP_INSTS,
            partial_factor: 4,
        }
    }
}

impl LoopUnroll {
    pub fn with_limits(max_trip_count: usize, max_loop_insts: usize) -> Self {
        LoopUnroll { max_trip_count, max_loop_insts, partial_factor: 4 }
    }
}

impl FunctionPass for LoopUnroll {
    fn name(&self) -> &'static str {
        "loop-unroll"
    }

    fn run(&mut self, func: &mut Function) -> bool {
        if func.blocks.is_empty() {
            return false;
        }
        let reachable = func.reachable_blocks();
        let dom = DomInfo::compute(func, &reachable);
        let mut loops = natural_loops(func, &dom);
        loops.retain(|(header, _)| reachable[header.index()]);
        // Inner loops first: unrolling an inner loop after duplicating an
        // outer one would expand the same body once per outer iteration.
        loops.sort_by_key(|(header, blocks)| (blocks.len(), header.index()));
        for (header, blocks) in loops {
            if let Some(counted) = analyze(func, &dom, header, &blocks, self.max_trip_count, self.max_loop_insts) {
                unroll(func, &counted);
                return true;
            }
            if self.partial_factor >= 2
                && let Some(runtime) = analyze_runtime(func, &dom, header, &blocks, self.max_loop_insts, self.partial_factor)
            {
                unroll_runtime(func, &runtime, runtime.factor);
                return true;
            }
        }
        false
    }
}

struct CountedLoop {
    header: Block,
    loop_blocks: Vec<Block>,
    preheader: Block,
    exit: Block,
    body: Block,
    body_args: SmallVec<[Value; 4]>,
    exit_args: SmallVec<[Value; 4]>,
    init_args: SmallVec<[Value; 4]>,
    order: Vec<Block>,
    trip_count: usize,
}

/// The shape both unrollers share: a single-exit counted loop.
struct LoopShape {
    header: Block,
    loop_blocks: Vec<Block>,
    preheader: Block,
    exit: Block,
    body: Block,
    body_args: SmallVec<[Value; 4]>,
    exit_args: SmallVec<[Value; 4]>,
    init_args: SmallVec<[Value; 4]>,
    back_args: SmallVec<[Value; 4]>,
    back_block: Block,
    order: Vec<Block>,
    pred: IcmpPred,
    lhs: Value,
    rhs: Value,
    cond_continues: bool,
}

fn analyze(func: &Function, dom: &DomInfo, header: Block, set: &HashSet<Block>, max_trip_count: usize, max_loop_insts: usize) -> Option<CountedLoop> {
    let shape = analyze_shape(func, dom, header, set, max_loop_insts)?;
    let header_params = &func.blocks[header].params;
    let trip_count = header_params
        .iter()
        .enumerate()
        .find_map(|(index, param)| trip_count(func, *param, shape.pred, shape.lhs, shape.rhs, shape.init_args[index], shape.back_args[index], shape.cond_continues, max_trip_count))
        .filter(|count| *count <= max_trip_count)?;
    Some(CountedLoop {
        header: shape.header,
        loop_blocks: shape.loop_blocks,
        preheader: shape.preheader,
        exit: shape.exit,
        body: shape.body,
        body_args: shape.body_args,
        exit_args: shape.exit_args,
        init_args: shape.init_args,
        order: shape.order,
        trip_count,
    })
}

fn analyze_shape(func: &Function, dom: &DomInfo, header: Block, set: &HashSet<Block>, max_loop_insts: usize) -> Option<LoopShape> {
    if set.len() < 2 || func.returns_twice {
        return None;
    }
    let preheader = preheader_of(func, dom, header, set)?;
    let Terminator::Br { dest, args: init_args } = func.blocks[preheader].term.clone()? else {
        return None;
    };
    if dest != header {
        return None;
    }

    let (body, body_args, exit, exit_args, cond_continues) = header_edges(func, header, set)?;
    let mut backedges = Vec::new();
    for &block in set {
        if block == header {
            continue;
        }
        let term = func.blocks[block].term.as_ref()?;
        match term {
            Terminator::Br { dest, args } => {
                if !set.contains(dest) {
                    // A break or an early return: the trip count is not
                    // determined by the header alone.
                    return None;
                }
                if *dest == header {
                    backedges.push((block, args.clone()));
                }
            }
            Terminator::CondBr { then_block, else_block, .. } => {
                if !set.contains(then_block) || !set.contains(else_block) || *then_block == header || *else_block == header {
                    return None;
                }
            }
            Terminator::Switch { cases, default, .. } => {
                if !set.contains(default) || *default == header || cases.iter().any(|(_, dest)| !set.contains(dest) || *dest == header) {
                    return None;
                }
            }
            // A call that can unwind runs arbitrary code per trip and
            // carries a second CFG edge; unrolling it is out of scope.
            Terminator::Invoke { .. } => return None,
            Terminator::Resume { .. } | Terminator::Return { .. } | Terminator::Unreachable => return None,
        }
    }
    if backedges.len() != 1 {
        return None;
    }
    let (back_block, back_args) = backedges.pop()?;

    let header_params = &func.blocks[header].params;
    if init_args.len() != header_params.len() || back_args.len() != header_params.len() {
        return None;
    }
    if set.iter().map(|block| func.blocks[*block].insts.len()).sum::<usize>() > max_loop_insts {
        return None;
    }

    let Terminator::CondBr { cond, .. } = func.blocks[header].term.as_ref()? else {
        return None;
    };
    let (pred, lhs, rhs) = icmp_of_cond(func, header, *cond)?;

    let order = loop_order(func, header, set)?;
    let mut loop_blocks: Vec<Block> = set.iter().copied().collect();
    loop_blocks.sort_by_key(|block| block.index());

    Some(LoopShape {
        header,
        loop_blocks,
        preheader,
        exit,
        body,
        body_args,
        exit_args,
        init_args,
        back_args,
        back_block,
        order,
        pred,
        lhs,
        rhs,
        cond_continues,
    })
}

/// Whether `param += arg` (or `-=`) over a load-only elementwise
/// tree is a reduction LoopVec would vectorize: the arg tree has
/// one element type (the param's, or a narrower int type under a
/// single widening root), built from loads of that type, pure
/// elementwise ops LoopVec packs, constants, and invariants.
fn loopvec_reducible(func: &Function, set: &HashSet<Block>, iv: Value, param: Value, arg: Value) -> bool {
    fn tree_ok(func: &Function, set: &HashSet<Block>, iv: Value, v: Value, elem: &Ty, depth: usize) -> bool {
        if depth > 16 {
            return false;
        }
        // Invariants and constants need no entry.
        let in_loop = match &func.values[v].def {
            Def::Const(_) => false,
            Def::Param(b, _) => set.contains(b),
            Def::Inst(inst) => set.contains(&func.insts[*inst].block),
        };
        if !in_loop {
            return true;
        }
        let Def::Inst(inst) = func.values[v].def else {
            return false;
        };
        match &func.insts[inst].kind {
            InstKind::Load { addr, .. } => {
                // LoopVec also needs the load unit-stride in the iv.
                func.values[v].ty == *elem
                    && super::loopvec::affine::affine_of(func, *addr, iv, |x| match &func.values[x].def {
                        Def::Const(_) => false,
                        Def::Param(b, _) => set.contains(b),
                        Def::Inst(i) => set.contains(&func.insts[*i].block),
                    })
                    .is_some_and(|a| a.iv_coeff == elem.size_bytes() as i64)
            }
            InstKind::Add(a, b) | InstKind::Sub(a, b) | InstKind::Mul(a, b) | InstKind::And(a, b) | InstKind::Or(a, b) | InstKind::Xor(a, b) | InstKind::Shl(a, b) | InstKind::FAdd(a, b) | InstKind::FSub(a, b) | InstKind::FMul(a, b) => {
                func.values[v].ty == *elem && tree_ok(func, set, iv, *a, elem, depth + 1) && tree_ok(func, set, iv, *b, elem, depth + 1)
            }
            _ => false,
        }
    }
    let param_ty = &func.values[param].ty;
    // Widening root: `param += (wide)elem_expr`.
    if let Def::Inst(inst) = func.values[arg].def
        && let InstKind::Sext(inner) | InstKind::Zext(inner) = &func.insts[inst].kind
        && matches!((param_ty, &func.values[*inner].ty), (Ty::Int { bits: pb }, Ty::Int { bits: ib }) if ib < pb)
    {
        return tree_ok(func, set, iv, *inner, &func.values[*inner].ty.clone(), 0);
    }
    func.values[arg].ty == *param_ty && tree_ok(func, set, iv, arg, param_ty, 0)
}

/// A counted loop for partial unrolling: the shared shape plus the
/// induction variable (stepped by one, tested `iv <s/u bound`).
struct RuntimeLoop {
    shape: LoopShape,
    iv_index: usize,
    pred: IcmpPred,
    bound: Value,
    /// Unroll factor for this loop (the pass's factor, reduced to
    /// 2 for larger bodies whose register pressure UF=4 exhausts).
    factor: usize,
}

fn negate_pred(pred: IcmpPred) -> Option<IcmpPred> {
    Some(match pred {
        IcmpPred::Ult => IcmpPred::Uge,
        IcmpPred::Uge => IcmpPred::Ult,
        IcmpPred::Slt => IcmpPred::Sge,
        IcmpPred::Sge => IcmpPred::Slt,
        _ => return None,
    })
}

fn analyze_runtime(func: &Function, dom: &DomInfo, header: Block, set: &HashSet<Block>, max_loop_insts: usize, factor: usize) -> Option<RuntimeLoop> {
    if !factor.is_power_of_two() || func.blocks[header].loopvec_remainder {
        return None;;
    }
    let shape = analyze_shape(func, dom, header, set, max_loop_insts)?;
    let total_insts: usize = shape.loop_blocks.iter().map(|b| func.blocks[*b].insts.len()).sum();
    let factor = if total_insts <= 24 { factor } else { factor.min(2) };
    if total_insts * factor > 256 {
        return None;;
    }
    // Vector loops are already unrolled by LoopVec; copying them
    // only adds register pressure.
    let has_vector = shape.loop_blocks.iter().flat_map(|b| func.blocks[*b].insts.iter()).filter_map(|&i| func.insts[i].result).any(|r| matches!(func.values[r].ty, Ty::Vector { .. }));
    if has_vector {
        return None;;
    }
    // Unrolling a loop containing a nested loop would duplicate the
    // inner loop body per copy; the inner loop is the better target.
    for &b in &shape.loop_blocks {
        if b == header {
            continue;
        }
        let Some(term) = &func.blocks[b].term else { continue };
        for succ in term.successors() {
            if succ != header && set.contains(&succ) && dom.dominates(succ, b, func.entry) {
                return None;;
            }
        }
    }
    let continue_pred = if shape.cond_continues { shape.pred } else { negate_pred(shape.pred)? };
    if !matches!(continue_pred, IcmpPred::Slt | IcmpPred::Ult) {
        return None;;
    }
    let header_params = &func.blocks[header].params;
    let iv_index = header_params.iter().position(|&p| p == shape.lhs)?;
    let iv = header_params[iv_index];
    if update_step(func, iv, shape.back_args[iv_index]) != Some(1) {
        return None;;
    }
    let Ty::Int { bits } = func.values[iv].ty else {
        return None;;
    };
    if bits != 32 && bits != 64 {
        return None;;
    }
    // Loops LoopVec can vectorize (a reduction over a load-only
    // elementwise tree, optionally widened at the root) must be
    // left for it: this pass runs in the same fixpoint rounds and
    // would otherwise claim them before the vectorizer's shape
    // settles (the sieve byte-count loop is the motivating case).
    for (pi, &param) in header_params.iter().enumerate() {
        if pi == iv_index {
            continue;
        }
        let back = shape.back_args[pi];
        let arg = match &func.values[back].def {
            Def::Inst(inst) => match &func.insts[*inst].kind {
                InstKind::Add(a, b) if *a == param => Some(*b),
                InstKind::Add(a, b) if *b == param => Some(*a),
                InstKind::Sub(a, b) if *a == param => Some(*b),
                _ => None,
            },
            _ => None,
        };
        if let Some(arg) = arg
            && loopvec_reducible(func, set, iv, param, arg)
        {
            return None;;
        }
    }
    // The bound must be defined outside the loop, and constant:
    // runtime-bound loops (library kernels over caller sizes) lose
    // from the extra copies' register pressure more often than they
    // gain, while constant-trip loops are the proven wins.
    match &func.values[shape.rhs].def {
        _ => {}
    }
    if int_const(func, shape.rhs).is_none() {
        return None;;
    }
    let bound = shape.rhs;

    Some(RuntimeLoop {
        shape,
        iv_index,
        pred: continue_pred,
        bound,
        factor,
    })
}


/// Appends one instruction to `block` and returns its result.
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

use crate::ty::Ty;

fn unroll_runtime(func: &mut Function, rt: &RuntimeLoop, factor: usize) {
    let shape = &rt.shape;
    let uf = factor;
    let log2 = uf.trailing_zeros();
    let original: HashMap<Block, BlockData> = shape.loop_blocks.iter().map(|b| (*b, func.blocks[*b].clone())).collect();
    let header = shape.header;
    let header_params = original[&header].params.clone();
    let nparams = header_params.len();
    let header_tys: Vec<Ty> = header_params.iter().map(|p| func.values[*p].ty.clone()).collect();
    let iv = header_params[rt.iv_index];
    let iv_ty = func.values[iv].ty.clone();
    let Ty::Int { bits: iv_bits } = iv_ty else { unreachable!("analyze checked") };
    let init = shape.init_args[rt.iv_index];
    let preheader = shape.preheader;

    // Trip arithmetic in the preheader: clamped iteration count,
    // then the main loop's iv limit (bound - (uf-1) when a full
    // group fits, else init so the main loop runs zero times).
    let main_limit = {
        let zero = func.push_const(crate::ir::Const::Int { bits: iv_bits, value: 0 });
        let start_is_zero = int_const(func, init).is_some_and(|(_, v)| v == 0);
        let nn = if start_is_zero {
            match rt.pred {
                IcmpPred::Slt => {
                    let pos = push_inst(
                        func,
                        preheader,
                        InstKind::Icmp {
                            pred: IcmpPred::Sgt,
                            lhs: rt.bound,
                            rhs: zero,
                        },
                        Ty::Bool,
                    );
                    push_inst(
                        func,
                        preheader,
                        InstKind::Select {
                            cond: pos,
                            then_val: rt.bound,
                            else_val: zero,
                        },
                        iv_ty.clone(),
                    )
                }
                _ => rt.bound,
            }
        } else {
            let guard_pred = if rt.pred == IcmpPred::Slt { IcmpPred::Sgt } else { IcmpPred::Ugt };
            let pos = push_inst(
                func,
                preheader,
                InstKind::Icmp {
                    pred: guard_pred,
                    lhs: rt.bound,
                    rhs: init,
                },
                Ty::Bool,
            );
            let diff = push_inst(func, preheader, InstKind::Sub(rt.bound, init), iv_ty.clone());
            push_inst(
                func,
                preheader,
                InstKind::Select {
                    cond: pos,
                    then_val: diff,
                    else_val: zero,
                },
                iv_ty.clone(),
            )
        };
        let uf_c = func.push_const(crate::ir::Const::Int {
            bits: iv_bits,
            value: uf as i128,
        });
        let enough = push_inst(
            func,
            preheader,
            InstKind::Icmp {
                pred: IcmpPred::Uge,
                lhs: nn,
                rhs: uf_c,
            },
            Ty::Bool,
        );
        let sub_amt = func.push_const(crate::ir::Const::Int {
            bits: iv_bits,
            value: (uf - 1) as i128,
        });
        let lim = push_inst(func, preheader, InstKind::Sub(rt.bound, sub_amt), iv_ty.clone());
        let limit = push_inst(
            func,
            preheader,
            InstKind::Select {
                cond: enough,
                then_val: lim,
                else_val: init,
            },
            iv_ty.clone(),
        );
        // The iv entry value, routed through a computed select when
        // the init is a constant: a constant edge argument into
        // the main header trips RA's parallel-move resolution
        // (its materialized register is overwritten by another
        // move before the consuming move runs).
        let entry_iv = if int_const(func, init).is_some() {
            let pos = push_inst(
                func,
                preheader,
                InstKind::Icmp {
                    pred: IcmpPred::Ugt,
                    lhs: nn,
                    rhs: zero,
                },
                Ty::Bool,
            );
            let back = push_inst(func, preheader, InstKind::Sub(rt.bound, nn), iv_ty.clone());
            push_inst(
                func,
                preheader,
                InstKind::Select {
                    cond: pos,
                    then_val: back,
                    else_val: init,
                },
                iv_ty.clone(),
            )
        } else {
            init
        };
        (limit, entry_iv)
    };
    let (main_limit, entry_iv) = main_limit;

    // Main header (same params as the original header) plus plain
    // header clones for the remaining copies.
    let main_header = func.push_block(header_tys.clone());
    let mut header_clones: Vec<Block> = vec![main_header];
    for _ in 1..uf {
        header_clones.push(func.push_block(header_tys.clone()));
    }
    let mh_iv_param = func.blocks[main_header].params[rt.iv_index];

    let mut block_maps: Vec<HashMap<Block, Block>> = Vec::with_capacity(uf);
    let mut value_maps: Vec<HashMap<Value, Value>> = Vec::with_capacity(uf);
    for iteration in 0..uf {
        let mut blocks = HashMap::new();
        blocks.insert(header, header_clones[iteration]);
        let mut values = HashMap::new();
        let new_params = func.blocks[header_clones[iteration]].params.clone();
        values.extend(header_params.iter().copied().zip(new_params));
        for &block in &shape.order {
            if block == header {
                continue;
            }
            let tys: Vec<Ty> = original[&block].params.iter().map(|p| func.values[*p].ty.clone()).collect();
            let clone = func.push_block(tys);
            blocks.insert(block, clone);
            let clone_params = func.blocks[clone].params.clone();
            values.extend(original[&block].params.iter().copied().zip(clone_params));
        }
        block_maps.push(blocks);
        value_maps.push(values);
    }

    for iteration in 0..uf {
        clone_insts(func, &original, &shape.order, &block_maps[iteration], &mut value_maps[iteration]);
    }

    // Main-loop test: iv against the precomputed limit.
    let test = push_inst(
        func,
        main_header,
        InstKind::Icmp {
            pred: rt.pred,
            lhs: mh_iv_param,
            rhs: main_limit,
        },
        Ty::Bool,
    );

    for iteration in 0..uf {
        let blocks = &block_maps[iteration];
        let values = &value_maps[iteration];
        let next_header = if iteration + 1 < uf { header_clones[iteration + 1] } else { main_header };
        for &block in &shape.order {
            if block == header {
                continue;
            }
            let term = original[&block].term.as_ref().expect("loop block terminated");
            let term = clone_term(term, blocks, values, header, next_header);
            func.blocks[blocks[&block]].term = Some(term);
        }
        let args = map_values(&shape.body_args, values);
        if iteration == 0 {
            func.blocks[header_clones[0]].term = Some(Terminator::CondBr {
                cond: test,
                then_block: blocks[&shape.body],
                else_block: header,
                then_args: args,
                else_args: func.blocks[main_header].params[..nparams].iter().copied().collect(),
            });
        } else {
            func.blocks[header_clones[iteration]].term = Some(Terminator::Br {
                dest: blocks[&shape.body],
                args,
            });
        }
    }

    let mut entry_args = shape.init_args.clone();
    entry_args[rt.iv_index] = entry_iv;
    func.blocks[preheader].term = Some(Terminator::Br {
        dest: main_header,
        args: entry_args,
    });
    // The original loop is now the remainder, and the main header
    // must not itself be reprocessed in later fixpoint rounds.
    func.blocks[header].loopvec_remainder = true;
    func.blocks[main_header].loopvec_remainder = true;
}

fn preheader_of(func: &Function, dom: &DomInfo, header: Block, set: &HashSet<Block>) -> Option<Block> {
    let mut outside: Vec<Block> = set.iter().flat_map(|block| dom.preds[block.index()].iter().copied()).collect();
    outside.retain(|block| !set.contains(block));
    outside.sort_by_key(|block| block.index());
    outside.dedup();
    if outside.len() != 1 {
        return None;
    }
    let preheader = outside[0];
    if !dom.dominates(preheader, header, func.entry) || func.blocks[preheader].term.is_none() {
        return None;
    }
    Some(preheader)
}

/// `(body block, its edge args, exit block, its edge args, continue-is-true)`.
type HeaderEdges = (Block, SmallVec<[Value; 4]>, Block, SmallVec<[Value; 4]>, bool);

/// The header's conditional branch split into its in-loop successor
/// (the body) and its out-of-loop successor (the exit), with the edge
/// arguments belonging to each. The final flag reports whether the
/// branch condition is true when control continues into the body; it is
/// false for a loop whose header condition is the exit test.
fn header_edges(func: &Function, header: Block, set: &HashSet<Block>) -> Option<HeaderEdges> {
    let Terminator::CondBr {
        then_block,
        else_block,
        then_args,
        else_args,
        ..
    } = func.blocks[header].term.clone()?
    else {
        return None;
    };
    match (set.contains(&then_block), set.contains(&else_block)) {
        (true, false) => Some((then_block, then_args, else_block, else_args, true)),
        (false, true) => Some((else_block, else_args, then_block, then_args, false)),
        _ => None,
    }
}

fn icmp_of_cond(func: &Function, header: Block, cond: Value) -> Option<(IcmpPred, Value, Value)> {
    let Def::Inst(inst) = func.values[cond].def else {
        return None;
    };
    if func.insts[inst].block != header {
        return None;
    }
    let InstKind::Icmp { pred, lhs, rhs } = func.insts[inst].kind else {
        return None;
    };
    Some((pred, lhs, rhs))
}

/// Trip count of a loop whose header compares `param` with a constant
/// and whose latch updates it by a constant step. `cond_continues`
/// says whether the header condition is the loop's continue test; when
/// it is the exit test (the body is the else-successor), the simulated
/// condition is negated. The simulation stops at the unroll cap, so a
/// non-terminating update is rejected.
fn trip_count(func: &Function, param: Value, pred: IcmpPred, lhs: Value, rhs: Value, init: Value, back: Value, cond_continues: bool, max_trip_count: usize) -> Option<usize> {
    let step = update_step(func, param, back)?;
    let (bits, mut iv) = int_const(func, init)?;
    let (_, bound) = if lhs == param {
        int_const(func, rhs)?
    } else if rhs == param {
        int_const(func, lhs)?
    } else {
        return None;
    };
    let mut count = 0usize;
    loop {
        let cond = if lhs == param {
            eval_icmp(pred, bits, iv, bound)
        } else {
            eval_icmp(pred, bits, bound, iv)
        };
        let continues = if cond_continues { cond } else { !cond };
        if !continues {
            return Some(count);
        }
        count += 1;
        if count > max_trip_count {
            return None;
        }
        iv = super::wrap(bits, iv.wrapping_add(step));
    }
}

fn update_step(func: &Function, param: Value, update: Value) -> Option<i128> {
    let Def::Inst(inst) = func.values[update].def else {
        return None;
    };
    match &func.insts[inst].kind {
        InstKind::Add(a, b) if *a == param => int_const(func, *b).map(|(_, value)| value),
        InstKind::Add(a, b) if *b == param => int_const(func, *a).map(|(_, value)| value),
        InstKind::Sub(a, b) if *a == param => int_const(func, *b).map(|(_, value)| -value),
        _ => None,
    }
}

/// Topological order of the loop's forward edges. The latch edge back
/// to the header is skipped; any other cycle means the loop is not
/// shaped like one counted loop and is rejected.
fn loop_order(func: &Function, header: Block, set: &HashSet<Block>) -> Option<Vec<Block>> {
    fn visit(func: &Function, block: Block, header: Block, set: &HashSet<Block>, state: &mut HashMap<Block, u8>, order: &mut Vec<Block>) -> Option<()> {
        match state.get(&block).copied().unwrap_or(0) {
            1 => return None,
            2 => return Some(()),
            _ => {}
        }
        state.insert(block, 1);
        order.push(block);
        if let Some(term) = &func.blocks[block].term {
            for succ in term.successors() {
                if succ == header || !set.contains(&succ) {
                    continue;
                }
                visit(func, succ, header, set, state, order)?;
            }
        }
        state.insert(block, 2);
        Some(())
    }

    let mut order = Vec::with_capacity(set.len());
    visit(func, header, header, set, &mut HashMap::new(), &mut order)?;
    (order.len() == set.len()).then_some(order)
}

fn unroll(func: &mut Function, counted: &CountedLoop) {
    let original: HashMap<Block, BlockData> = counted.loop_blocks.iter().map(|block| (*block, func.blocks[*block].clone())).collect();
    let header_params = original[&counted.header].params.clone();
    let header_tys: Vec<_> = header_params.iter().map(|p| func.values[*p].ty.clone()).collect();

    let mut header_clones = Vec::with_capacity(counted.trip_count + 1);
    for _ in 0..=counted.trip_count {
        header_clones.push(func.push_block(header_tys.clone()));
    }

    let mut block_maps: Vec<HashMap<Block, Block>> = Vec::with_capacity(counted.trip_count);
    let mut value_maps: Vec<HashMap<Value, Value>> = Vec::with_capacity(counted.trip_count);
    for iteration in 0..counted.trip_count {
        let mut blocks = HashMap::new();
        blocks.insert(counted.header, header_clones[iteration]);
        let mut values = HashMap::new();
        let new_params = func.blocks[header_clones[iteration]].params.clone();
        values.extend(header_params.iter().copied().zip(new_params));

        for &block in &counted.order {
            if block == counted.header {
                continue;
            }
            let tys = original[&block].params.iter().map(|p| func.values[*p].ty.clone()).collect();
            let clone = func.push_block(tys);
            blocks.insert(block, clone);
            let new_params = func.blocks[clone].params.clone();
            values.extend(original[&block].params.iter().copied().zip(new_params));
        }
        block_maps.push(blocks);
        value_maps.push(values);
    }

    for iteration in 0..counted.trip_count {
        clone_insts(func, &original, &counted.order, &block_maps[iteration], &mut value_maps[iteration]);
    }

    let mut tail_values: HashMap<Value, Value> = HashMap::new();
    let tail_params = func.blocks[header_clones[counted.trip_count]].params.clone();
    tail_values.extend(header_params.iter().copied().zip(tail_params));
    clone_block_insts(func, &original, counted.header, header_clones[counted.trip_count], &mut tail_values);

    for iteration in 0..counted.trip_count {
        let blocks = &block_maps[iteration];
        let values = &value_maps[iteration];
        for &block in &counted.order {
            if block == counted.header {
                continue;
            }
            let term = original[&block].term.as_ref().expect("loop block terminated");
            let term = clone_term(term, blocks, values, counted.header, header_clones[iteration + 1]);
            func.blocks[blocks[&block]].term = Some(term);
        }
        let args = map_values(&counted.body_args, values);
        func.blocks[header_clones[iteration]].term = Some(Terminator::Br {
            dest: blocks[&counted.body],
            args,
        });
    }

    let args = map_values(&counted.exit_args, &tail_values);
    func.blocks[header_clones[counted.trip_count]].term = Some(Terminator::Br { dest: counted.exit, args });
    func.blocks[counted.preheader].term = Some(Terminator::Br {
        dest: header_clones[0],
        args: counted.init_args.clone(),
    });

    let mut external = HashMap::new();
    for param in &header_params {
        if let Some(new) = tail_values.get(param) {
            external.insert(*param, *new);
        }
    }
    for &inst in &original[&counted.header].insts {
        if let Some(result) = func.insts[inst].result
            && let Some(new) = tail_values.get(&result)
        {
            external.insert(result, *new);
        }
    }
    if let Some(values) = value_maps.last() {
        for &block in &counted.loop_blocks {
            if block == counted.header {
                continue;
            }
            for param in &original[&block].params {
                if let Some(new) = values.get(param) {
                    external.insert(*param, *new);
                }
            }
            for &inst in &original[&block].insts {
                if let Some(result) = func.insts[inst].result
                    && let Some(new) = values.get(&result)
                {
                    external.insert(result, *new);
                }
            }
        }
    }

    for &block in &counted.loop_blocks {
        func.blocks[block].insts.clear();
        func.blocks[block].term = Some(Terminator::Unreachable);
    }
    func.remap_operands(&external);
}

fn clone_insts(func: &mut Function, original: &HashMap<Block, BlockData>, order: &[Block], blocks: &HashMap<Block, Block>, values: &mut HashMap<Value, Value>) {
    for &block in order {
        clone_block_insts(func, original, block, blocks[&block], values);
    }
}

fn clone_block_insts(func: &mut Function, original: &HashMap<Block, BlockData>, block: Block, clone: Block, values: &mut HashMap<Value, Value>) {
    for &old in &original[&block].insts {
        let data = &func.insts[old];
        let kind = remap_inst(&data.kind, |value| values.get(&value).copied().unwrap_or(value));
        let old_result = data.result;
        let loc = data.loc;
        let inst = func.insts.push(InstData {
            block: clone,
            kind,
            result: None,
            loc,
        });
        let result = old_result.map(|old_result| {
            let ty = func.values[old_result].ty.clone();
            let result = func.values.push(ValueData { ty, def: Def::Inst(inst) });
            values.insert(old_result, result);
            result
        });
        func.insts[inst].result = result;
        func.blocks[clone].insts.push(inst);
    }
}

fn clone_term(term: &Terminator, blocks: &HashMap<Block, Block>, values: &HashMap<Value, Value>, header: Block, next_header: Block) -> Terminator {
    let block = |dest: Block| {
        if dest == header { next_header } else { blocks[&dest] }
    };
    let value = |value: Value| values.get(&value).copied().unwrap_or(value);
    match term {
        Terminator::Br { dest, args } => Terminator::Br {
            dest: block(*dest),
            args: map_values(args, values),
        },
        Terminator::CondBr {
            cond,
            then_block,
            else_block,
            then_args,
            else_args,
        } => Terminator::CondBr {
            cond: value(*cond),
            then_block: block(*then_block),
            else_block: block(*else_block),
            then_args: map_values(then_args, values),
            else_args: map_values(else_args, values),
        },
        Terminator::Switch { scrutinee, cases, default } => Terminator::Switch {
            scrutinee: value(*scrutinee),
            cases: cases.iter().map(|(case, dest)| (*case, block(*dest))).collect(),
            default: block(*default),
        },
        Terminator::Invoke {
            callee,
            args,
            sig,
            normal,
            normal_args,
            unwind,
        } => Terminator::Invoke {
            callee: match callee {
                crate::ir::InvokeCallee::Func(f) => crate::ir::InvokeCallee::Func(*f),
                crate::ir::InvokeCallee::Extern(e) => crate::ir::InvokeCallee::Extern(*e),
                crate::ir::InvokeCallee::Indirect(v) => crate::ir::InvokeCallee::Indirect(value(*v)),
            },
            args: map_values(args, values),
            sig: sig.clone(),
            normal: block(*normal),
            normal_args: map_values(normal_args, values),
            unwind: block(*unwind),
        },
        Terminator::Resume { .. } | Terminator::Return { .. } | Terminator::Unreachable => {
            unreachable!("counted loops have no early exits")
        }
    }
}

fn map_values(values: &[Value], map: &HashMap<Value, Value>) -> SmallVec<[Value; 4]> {
    values.iter().map(|value| map.get(value).copied().unwrap_or(*value)).collect()
}

#[cfg(test)]
mod tests;
