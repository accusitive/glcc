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

use crate::ir::{Block, BlockData, Def, Function, IcmpPred, Inst, InstData, InstKind, Terminator, Value, ValueData, remap_inst};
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
    analyze_shape_inner(func, dom, header, set, max_loop_insts, false)
}

/// `allow_nested` skips the topological-order check (which rejects
/// loops containing inner loops) for interchange analysis.
fn analyze_shape_inner(func: &Function, dom: &DomInfo, header: Block, set: &HashSet<Block>, max_loop_insts: usize, allow_nested: bool) -> Option<LoopShape> {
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
            Terminator::BrOnCast { .. } => return None,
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

    let order = if allow_nested {
        let mut blocks: Vec<Block> = set.iter().copied().collect();
        blocks.sort_by_key(|b| b.index());
        blocks
    } else {
        loop_order(func, header, set)?
    };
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
            // LoopVec's DivConst trees: signed div/rem by a
            // positive i32 constant over a reducible dividend.
            InstKind::Sdiv(a, b) | InstKind::Srem(a, b) => {
                *elem == Ty::int(32)
                    && func.values[v].ty == *elem
                    && int_const(func, *b).is_some_and(|(_, d)| d > 0 && d <= i32::MAX as i128)
                    && (*a == iv || tree_ok(func, set, iv, *a, elem, depth + 1))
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
        return None;
    }
    let shape = analyze_shape(func, dom, header, set, max_loop_insts)?;
    let total_insts: usize = shape.loop_blocks.iter().map(|b| func.blocks[*b].insts.len()).sum();
    let factor = if total_insts <= 24 { factor } else { factor.min(2) };
    if total_insts * factor > 256 {
        return None;
    }
    // Vector loops are already unrolled by LoopVec; copying them
    // only adds register pressure.
    let has_vector = shape.loop_blocks.iter().flat_map(|b| func.blocks[*b].insts.iter()).filter_map(|&i| func.insts[i].result).any(|r| matches!(func.values[r].ty, Ty::Vector { .. }));
    if has_vector {
        return None;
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
                return None;
            }
        }
    }
    let continue_pred = if shape.cond_continues { shape.pred } else { negate_pred(shape.pred)? };
    if !matches!(continue_pred, IcmpPred::Slt | IcmpPred::Ult) {
        return None;
    }
    let header_params = &func.blocks[header].params;
    let iv_index = header_params.iter().position(|&p| p == shape.lhs)?;
    let iv = header_params[iv_index];
    if update_step(func, iv, shape.back_args[iv_index]) != Some(1) {
        return None;
    }
    let Ty::Int { bits } = func.values[iv].ty else {
        return None;
    };
    if bits != 32 && bits != 64 {
        return None;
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
            return None;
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
        return None;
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
        Terminator::BrOnCast { val, heap, nullable, on_success, target, target_args, fallthrough, fallthrough_args } => Terminator::BrOnCast {
            val: value(*val),
            heap: heap.clone(),
            nullable: *nullable,
            on_success: *on_success,
            target: block(*target),
            target_args: map_values(target_args, values),
            fallthrough: block(*fallthrough),
            fallthrough_args: map_values(fallthrough_args, values),
        },
        Terminator::Resume { .. } | Terminator::Return { .. } | Terminator::Unreachable => {
            unreachable!("counted loops have no early exits")
        }
    }
}

fn map_values(values: &[Value], map: &HashMap<Value, Value>) -> SmallVec<[Value; 4]> {
    values.iter().map(|value| map.get(value).copied().unwrap_or(*value)).collect()
}

/// Loop interchange for perfect nests whose innermost loop is a
/// floating-point reduction with a single exit store:
///
/// ```text
/// for i: for j: { acc = C0; for k: acc += tree(i,j,k); C[i][j] = acc }
/// ```
/// becomes
/// ```text
/// for i: { for j: C[i][j] = C0; for k: for j: C[i][j] += tree(i,j,k) }
/// ```
/// The inner loop then sweeps contiguous memory and LoopVec can
/// vectorize it. The per-element FP summation order over `k` is
/// preserved. Detection is deliberately narrow (canonical
/// three-block loops, single-block bodies, pure-plus-loads inner
/// body, one exit store); anything else stays rolled.
pub struct LoopInterchange;

impl FunctionPass for LoopInterchange {
    fn name(&self) -> &'static str {
        "loop-interchange"
    }

    fn run(&mut self, func: &mut Function) -> bool {
        if func.blocks.is_empty() {
            return false;
        }
        let mut changed = false;
        for _ in 0..8 {
            if !interchange_one(func) {
                return changed;
            }
            changed = true;
        }
        changed
    }
}

struct NestPlan {
    s2: LoopShape,
    s3: LoopShape,
    chain2: Vec<Block>,
    k_index: usize,
    j_index: usize,
    acc_index: usize,
    store_inst: Inst,
    acc_init: Value,
}

fn nest_value_block(func: &Function, v: Value) -> Option<Block> {
    match &func.values[v].def {
        Def::Const(_) => None,
        Def::Param(b, _) => Some(*b),
        Def::Inst(i) => Some(func.insts[*i].block),
    }
}

fn interchange_one(func: &mut Function) -> bool {
    let reachable = func.reachable_blocks();
    let dom = DomInfo::compute(func, &reachable);
    let loops = natural_loops(func, &dom);
    for (h2, set2) in &loops {
        if !reachable[h2.index()] {
            continue;
        }
        let Some(s2) = analyze_shape_inner(func, &dom, *h2, set2, 1_000_000, true) else {
            continue;
        };
        for (h3, set3) in &loops {
            if *h3 == *h2 || set3.len() >= set2.len() || !set3.is_subset(set2) {
                continue;
            }
            let nest_res = analyze_nest(func, &dom, &s2, set2, *h3, set3);
            if let Some(plan) = nest_res {
                apply_interchange(func, &plan);
                return true;
            }
        }
    }
    false
}

fn continue_pred_of(shape: &LoopShape) -> Option<IcmpPred> {
    let pred = if shape.cond_continues { shape.pred } else { negate_pred(shape.pred)? };
    matches!(pred, IcmpPred::Slt | IcmpPred::Ult).then_some(pred)
}

fn analyze_nest(func: &Function, dom: &DomInfo, s2: &LoopShape, set2: &HashSet<Block>, h3: Block, set3: &HashSet<Block>) -> Option<NestPlan> {
    let s3 = analyze_shape_inner(func, dom, h3, set3, 1_000_000, true)?;
    let h2 = s2.header;
    let h2_params = &func.blocks[h2].params;
    let h3_params = &func.blocks[h3].params;
    let j_index = h2_params.iter().position(|&p| p == s2.lhs)?;
    let k_index = h3_params.iter().position(|&p| p == s3.lhs)?;
    let j_param = h2_params[j_index];
    let k_param = h3_params[k_index];
    continue_pred_of(s2)?;
    continue_pred_of(&s3)?;
    if update_step(func, j_param, s2.back_args[j_index]) != Some(1) || update_step(func, k_param, s3.back_args[k_index]) != Some(1) {
        return None;
    }
    // Both bounds defined outside their loops.
    for (shape, set) in [(s2, set2), (&s3, set3)] {
        match &func.values[shape.rhs].def {
            Def::Inst(inst) if set.contains(&func.insts[*inst].block) => return None,
            Def::Param(b, _) if set.contains(b) => return None,
            _ => {}
        }
    }
    // The accumulator: a float param folded by one FAdd in the
    // latch, initialized from a float constant, read nowhere else
    // in the inner loop, body pure apart from loads.
    let mut acc_index = None;
    for (pi, &param) in h3_params.iter().enumerate() {
        if pi == k_index || !matches!(func.values[param].ty, Ty::Float(_)) {
            continue;
        }
        let back = s3.back_args[pi];
        let Def::Inst(fadd) = func.values[back].def else { continue };
        let (a, b) = match &func.insts[fadd].kind {
            InstKind::FAdd(a, b) => (*a, *b),
            _ => continue,
        };
        if a != param && b != param {
            continue;
        }
        let acc_init = s3.init_args[pi];
        if !matches!(func.values[acc_init].def, Def::Const(crate::ir::Const::Float { .. })) {
            continue;
        }
        let mut ok = true;
        for &block in &s3.loop_blocks {
            for &inst in &func.blocks[block].insts {
                let kind = &func.insts[inst].kind;
                if !kind.is_pure() && !matches!(kind, InstKind::Load { .. }) {
                    ok = false;
                    break;
                }
                if inst != fadd {
                    let mut uses_acc = false;
                    kind.for_each_operand(&mut |o| uses_acc |= o == param);
                    if uses_acc {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                break;
            }
        }
        if ok {
            acc_index = Some(pi);
            break;
        }
    }
    let acc_index = acc_index?;
    let acc_param = h3_params[acc_index];
    // Single-block bodies/latches, paramless latch blocks.
    if !func.blocks[s3.body].params.is_empty() || !func.blocks[s3.back_block].params.is_empty() || !func.blocks[s2.back_block].params.is_empty() {
        return None;
    }
    // The exit block's single store must store the accumulator.
    let x3 = s3.exit;
    let mut store_inst = None;
    for &inst in &func.blocks[x3].insts {
        match &func.insts[inst].kind {
            InstKind::Store { val, .. } => {
                if store_inst.is_some() {
                    return None;
                }
                store_inst = Some((inst, *val));
            }
            kind if kind.is_pure() => {}
            _ => return None,
        }
    }
    let (store_inst, store_val) = store_inst?;
    let acc_exit_ok = store_val == acc_param
        || s3
            .exit_args
            .iter()
            .position(|&a| a == acc_param)
            .is_some_and(|pos| func.blocks[x3].params.get(pos) == Some(&store_val));
    if !acc_exit_ok {
        return None;
    }
    // Address computations in the exit block must not read the
    // accumulator (in the new body it becomes the C load).
    for &inst in &func.blocks[x3].insts {
        if inst == store_inst {
            continue;
        }
        let mut bad = false;
        func.insts[inst].kind.for_each_operand(&mut |o| bad |= o == acc_param || o == store_val);
        if bad {
            return None;
        }
    }
    // Exit block branches to the middle latch.
    match &func.blocks[x3].term {
        Some(Terminator::Br { dest, .. }) if *dest == s2.back_block => {}
        _ => return None,
    }
    // Chain2 walk: s2.body ... s3.preheader, Br-only, pure insts,
    // paramless blocks; every s2\s3 block accounted for.
    let mut chain2: Vec<Block> = Vec::new();
    let mut cur = s2.body;
    loop {
        if cur == s3.preheader {
            break;
        }
        if !set2.contains(&cur) || set3.contains(&cur) || chain2.contains(&cur) || func.blocks[cur].params.len() > 0 {
            return None;
        }
        if func.blocks[cur].insts.iter().any(|&i| !func.insts[i].kind.is_pure()) {
            return None;
        }
        let Terminator::Br { dest, .. } = func.blocks[cur].term.as_ref()? else {
            return None;
        };
        chain2.push(cur);
        cur = *dest;
    }
    for &b in set2 {
        if set3.contains(&b) || b == h2 || b == s2.back_block || b == s2.exit || b == s3.preheader || b == s3.exit || chain2.contains(&b) {
            continue;
        }
        return None;
    }
    // Free-variable validation: every operand the clones will
    // reference must be mappable (header params), internal to the
    // cloned blocks, constant, or defined in a block dominating
    // the middle header (hence dominating the new loops).
    let dominates_h2 = |v: Value| -> bool {
        match nest_value_block(func, v) {
            None => true,
            Some(b) => dom.dominates(b, h2, func.entry),
        }
    };
    let chain_set: HashSet<Block> = chain2.iter().copied().chain([s3.preheader]).collect();
    let classify_ok = |v: Value, allow_j: bool, allow_chain: bool| -> bool {
        if matches!(func.values[v].def, Def::Const(_)) {
            return true;
        }
        if h3_params.contains(&v) || h2_params.contains(&v) {
            return allow_j || v != j_param;
        }
        if [h3, s3.body, s3.back_block, x3, s2.back_block].iter().any(|&b| nest_value_block(func, v) == Some(b)) {
            return true;
        }
        if allow_chain && nest_value_block(func, v).is_some_and(|b| chain_set.contains(&b)) {
            return true;
        }
        dominates_h2(v)
    };
    // Body / latch / exit-store operands (j excluded in the k latch).
    for &(block, allow_j) in &[(s3.body, true), (s3.back_block, false), (x3, true), (s2.back_block, true)] {
        for &inst in &func.blocks[block].insts {
            let mut bad = false;
            func.insts[inst].kind.for_each_operand(&mut |o| bad |= !classify_ok(o, allow_j, true));
            if bad {
                return None;
            }
        }
    }
    // Inner header insts: H2 params other than j are fine (they
    // dominate the new middle header); j itself is not available.
    for &inst in &func.blocks[h3].insts {
        let mut bad = false;
        func.insts[inst].kind.for_each_operand(&mut |o| bad |= !classify_ok(o, false, false));
        if bad {
            return None;
        }
    }
    // Threaded entry values and the k init must be available at
    // the zero loop / new middle header.
    for (pi, &init) in s3.init_args.iter().enumerate() {
        if pi == acc_index {
            continue;
        }
        if !classify_ok(init, true, pi != k_index) {
            return None;
        }
    }
    // Middle exit args must resolve at the new middle exit.
    for &a in &s2.exit_args {
        let ok = a == j_param || h2_params.contains(&a) || matches!(func.values[a].def, Def::Const(_)) || dominates_h2(a) || nest_value_block(func, a) == Some(h2);
        if !ok {
            return None;
        }
    }
    let acc_init = s3.init_args[acc_index];
    Some(NestPlan {
        s2: clone_shape(s2),
        s3,
        chain2,
        k_index,
        j_index,
        acc_index,
        store_inst,
        acc_init,
    })
}

fn clone_shape(s: &LoopShape) -> LoopShape {
    LoopShape {
        header: s.header,
        loop_blocks: s.loop_blocks.clone(),
        preheader: s.preheader,
        exit: s.exit,
        body: s.body,
        body_args: s.body_args.clone(),
        exit_args: s.exit_args.clone(),
        init_args: s.init_args.clone(),
        back_args: s.back_args.clone(),
        back_block: s.back_block,
        order: s.order.clone(),
        pred: s.pred,
        lhs: s.lhs,
        rhs: s.rhs,
        cond_continues: s.cond_continues,
    }
}

/// Clone selected insts of `block` into `clone`, skipping `skip`.
fn clone_some_insts(func: &mut Function, original: &HashMap<Block, BlockData>, block: Block, clone: Block, skip: Option<Inst>, values: &mut HashMap<Value, Value>) {
    for &old in &original[&block].insts {
        if Some(old) == skip {
            continue;
        }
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

fn push_store(func: &mut Function, block: Block, addr: Value, val: Value) {
    let inst = func.insts.push(InstData {
        block,
        kind: InstKind::Store {
            addr,
            val,
            flags: crate::ir::MemFlags::plain(),
        },
        result: None,
        loc: None,
    });
    func.blocks[block].insts.push(inst);
}

fn apply_interchange(func: &mut Function, plan: &NestPlan) {
    let s2 = &plan.s2;
    let s3 = &plan.s3;
    let h2 = s2.header;
    let h3 = s3.header;
    let x3 = s3.exit;
    let acc_init = plan.acc_init;
    // Snapshot every block we clone from.
    let mut originals: HashMap<Block, BlockData> = HashMap::new();
    for &b in plan.chain2.iter().chain([s3.preheader, h2, h3, s3.body, s3.back_block, x3, s2.back_block].iter()) {
        originals.entry(b).or_insert_with(|| func.blocks[b].clone());
    }
    let h2_params = originals[&h2].params.clone();
    let h3_params = originals[&h3].params.clone();
    let j_ty = func.values[s2.lhs].ty.clone();
    let k_ty = func.values[s3.lhs].ty.clone();
    let (store_addr_orig, _store_val_orig) = match &func.insts[plan.store_inst].kind {
        InstKind::Store { addr, val, .. } => (*addr, *val),
        _ => unreachable!("analyze checked"),
    };
    let elem_ty = match &func.values[store_addr_orig].ty {
        Ty::Ptr { pointee, .. } => (**pointee).clone(),
        other => panic!("store address is not a pointer: {other:?}"),
    };

    // New blocks: zero-loop body, swapped middle/inner headers and
    // bodies/latches.
    let zb_tys: Vec<Ty> = originals[&s2.body].params.iter().map(|p| func.values[*p].ty.clone()).collect();
    let zb = func.push_block(zb_tys);
    let h3p = func.push_block(vec![k_ty.clone()]);
    let h2p = func.push_block(vec![j_ty.clone()]);
    let b3p = func.push_block(vec![]);
    let l3p = func.push_block(vec![]);
    let l2p = func.push_block(vec![]);
    let k_new = func.blocks[h3p].params[0];
    let j_new = func.blocks[h2p].params[0];

    // Map builder for the exit store's address clones in a context
    // where the inner accumulator reads as the C load (body) or as
    // its init constant (zero loop, where it must not be read).
    let x3_param_map = |base: &HashMap<Value, Value>| -> HashMap<Value, Value> {
        let mut m = base.clone();
        for (i, &p) in originals[&x3].params.iter().enumerate() {
            let inc = s3.exit_args[i];
            let v = if inc == h3_params[plan.acc_index] {
                // Accumulator exit param: handled by caller via the
                // load result / init; placeholder replaced later.
                inc
            } else {
                m.get(&inc).copied().unwrap_or(inc)
            };
            m.insert(p, v);
        }
        m
    };

    // Chain prefix (middle-loop body up to the inner preheader):
    // cloned into each new block that needs its values, with the
    // context map supplying header-param substitutions.
    let prefix: Vec<Block> = plan.chain2.iter().copied().chain([s3.preheader]).collect();
    let clone_prefix = |func: &mut Function, originals: &HashMap<Block, BlockData>, target: Block, map: &mut HashMap<Value, Value>| {
        for &b in &prefix {
            clone_block_insts(func, originals, b, target, map);
        }
    };

    // --- Zero-loop body: clone exit addr insts, store the init.
    {
        let mut map: HashMap<Value, Value> = HashMap::new();
        clone_prefix(func, &originals, zb, &mut map);
        for (i, &p) in h3_params.iter().enumerate() {
            let v = map.get(&s3.init_args[i]).copied().unwrap_or(s3.init_args[i]);
            map.insert(p, v);
        }
        map = x3_param_map(&map);
        clone_some_insts(func, &originals, x3, zb, Some(plan.store_inst), &mut map);
        let addr = map[&store_addr_orig];
        push_store(func, zb, addr, acc_init);
        // Zero body loops through the original middle latch (j++).
        let _ = map.get(&s3.init_args[plan.k_index]);
        func.blocks[zb].term = Some(Terminator::Br {
            dest: s2.back_block,
            args: SmallVec::new(),
        });
    }

    // --- New middle header (old inner loop): cloned test with the
    // swapped-in induction variable, then the j-final select for
    // the middle exit edge.
    let h3_cond = {
        let mut map: HashMap<Value, Value> = HashMap::new();
        map.insert(h3_params[plan.k_index], k_new);
        map.insert(h3_params[plan.acc_index], acc_init);
        for (i, &p) in h3_params.iter().enumerate() {
            if i != plan.k_index && i != plan.acc_index {
                map.insert(p, s3.init_args[i]);
            }
        }
        clone_block_insts(func, &originals, h3, h3p, &mut map);
        let orig_cond = match &originals[&h3].term {
            Some(Terminator::CondBr { cond, .. }) => *cond,
            _ => unreachable!("analyze checked"),
        };
        map[&orig_cond]
    };
    let cont2 = continue_pred_of(s2).expect("analyze checked");
    let j_init = s2.init_args[plan.j_index];
    let j_final = {
        let gt = push_inst(
            func,
            h3p,
            InstKind::Icmp {
                pred: if cont2 == IcmpPred::Slt { IcmpPred::Sgt } else { IcmpPred::Ugt },
                lhs: s2.rhs,
                rhs: j_init,
            },
            Ty::Bool,
        );
        push_inst(
            func,
            h3p,
            InstKind::Select {
                cond: gt,
                then_val: s2.rhs,
                else_val: j_init,
            },
            j_ty.clone(),
        )
    };
    let exit2_args: SmallVec<[Value; 4]> = s2
        .exit_args
        .iter()
        .map(|&a| if a == h2_params[plan.j_index] { j_final } else { a })
        .collect();
    func.blocks[h3p].term = Some(Terminator::CondBr {
        cond: h3_cond,
        then_block: h2p,
        else_block: s2.exit,
        then_args: [j_init].into_iter().collect(),
        else_args: exit2_args,
    });

    // --- New inner header (old middle loop).
    let h2_cond = {
        let mut map: HashMap<Value, Value> = HashMap::new();
        map.insert(h2_params[plan.j_index], j_new);
        clone_block_insts(func, &originals, h2, h2p, &mut map);
        let orig_cond = match &originals[&h2].term {
            Some(Terminator::CondBr { cond, .. }) => *cond,
            _ => unreachable!("analyze checked"),
        };
        map[&orig_cond]
    };
    func.blocks[h2p].term = Some(Terminator::CondBr {
        cond: h2_cond,
        then_block: b3p,
        else_block: l3p,
        then_args: SmallVec::new(),
        else_args: SmallVec::new(),
    });

    // --- New inner body: C address clones, load, old body with
    // the accumulator reading the load, store back.
    {
        let mut map: HashMap<Value, Value> = HashMap::new();
        map.insert(h3_params[plan.k_index], k_new);
        map.insert(h2_params[plan.j_index], j_new);
        clone_prefix(func, &originals, b3p, &mut map);
        for (i, &p) in h3_params.iter().enumerate() {
            if i != plan.k_index && i != plan.acc_index {
                let v = map.get(&s3.init_args[i]).copied().unwrap_or(s3.init_args[i]);
                map.insert(p, v);
            }
        }
        map = x3_param_map(&map);
        clone_some_insts(func, &originals, x3, b3p, Some(plan.store_inst), &mut map);
        let addr = map[&store_addr_orig];
        let cload = push_inst(
            func,
            b3p,
            InstKind::Load {
                addr,
                flags: crate::ir::MemFlags::plain(),
            },
            elem_ty.clone(),
        );
        map.insert(h3_params[plan.acc_index], cload);
        // Accumulator exit param (if the exit block has params)
        // reads as the body's next acc.
        let acc_exit_param = s3.exit_args.iter().position(|&a| a == h3_params[plan.acc_index]).map(|pos| originals[&x3].params[pos]);
        clone_block_insts(func, &originals, s3.body, b3p, &mut map);
        let acc_next = map[&s3.back_args[plan.acc_index]];
        if let Some(p) = acc_exit_param {
            map.insert(p, acc_next);
        }
        push_store(func, b3p, addr, acc_next);
        func.blocks[b3p].term = Some(Terminator::Br {
            dest: l2p,
            args: SmallVec::new(),
        });
    }

    // --- New k latch (old inner latch, accumulator-free).
    {
        let mut map: HashMap<Value, Value> = HashMap::new();
        map.insert(h3_params[plan.k_index], k_new);
        map.insert(h2_params[plan.j_index], j_new);
        clone_prefix(func, &originals, l3p, &mut map);
        for (i, &p) in h3_params.iter().enumerate() {
            if i != plan.k_index && i != plan.acc_index {
                let v = map.get(&s3.init_args[i]).copied().unwrap_or(s3.init_args[i]);
                map.insert(p, v);
            }
        }
        clone_block_insts(func, &originals, s3.back_block, l3p, &mut map);
        let k_next = map[&s3.back_args[plan.k_index]];
        func.blocks[l3p].term = Some(Terminator::Br {
            dest: h3p,
            args: [k_next].into_iter().collect(),
        });
    }

    // --- New j latch (old middle latch).
    {
        let mut map: HashMap<Value, Value> = HashMap::new();
        map.insert(h2_params[plan.j_index], j_new);
        clone_prefix(func, &originals, l2p, &mut map);
        clone_block_insts(func, &originals, s2.back_block, l2p, &mut map);
        let j_next = map[&s2.back_args[plan.j_index]];
        func.blocks[l2p].term = Some(Terminator::Br {
            dest: h2p,
            args: [j_next].into_iter().collect(),
        });
    }

    // --- Redirect the middle header: body arm to the zero loop,
    // exit arm to the new middle (k) header.
    match &mut func.blocks[h2].term {
        Some(Terminator::CondBr { then_block, then_args, else_block, else_args, .. }) => {
            if s2.cond_continues {
                *then_block = zb;
                *else_block = h3p;
                *else_args = [s3.init_args[plan.k_index]].into_iter().collect();
            } else {
                *else_block = zb;
                *then_block = h3p;
                *then_args = [s3.init_args[plan.k_index]].into_iter().collect();
            }
            let _ = then_args;
        }
        _ => unreachable!("analyze checked"),
    }

    // Dead: chain blocks, old inner loop, old middle latch.
    for &b in plan.chain2.iter().chain([h3, s3.body, s3.back_block, x3].iter()) {
        func.blocks[b].insts.clear();
        func.blocks[b].term = Some(Terminator::Unreachable);
    }
}

#[cfg(test)]
mod tests;
