//! Loop vectorization: turn counted loops over memory into a vector
//! loop plus a scalar epilogue.
//!
//! The shape the pass accepts is the one the C frontends emit: a
//! preheader entering the header, a header whose only branch is the
//! `icmp` of the induction variable against a loop-invariant bound
//! (`i <u n` or `i <s n`, either orientation of the `brif`), and a latch
//! that adds one to the induction variable and jumps back. All body
//! computation must be elementwise ops over unit-stride loads of one
//! element type, loop-invariant values, and constants, feeding
//! unit-stride stores — anything else (calls, carried values beyond the
//! induction variable, backward dependences) keeps the loop scalar.
//!
//! The rewrite guards the vector loop the way correctness demands:
//! when loads and stores through pointer parameters cannot be proven
//! disjoint (`dst`/`src` may alias), one runtime range check routes to
//! the scalar loop instead. Constant-trip loops are left to
//! [`LoopUnroll`](super::LoopUnroll) + SLP, which run after this pass.

pub(crate) mod affine;

use std::collections::{HashMap, HashSet};

use smallvec::SmallVec;
use smallvec::smallvec;

use crate::ir::{Block, Def, Function, IcmpPred, Inst, InstData, InstKind, MemFlags, PackedIntOp, Sse41Op, Terminator, Value, ValueData, remap_inst};
use crate::pass::FunctionPass;
use crate::ty::{FloatKind, Ty};

use super::DomInfo;
use super::alias::{Object, resolve};
use super::int_const;
use super::vector::{ElemOp, elem_op, vector_lanes};

use affine::affine_of;

/// Largest loop body (in instructions) worth vectorizing.
const MAX_LOOP_INSTS: usize = 64;

/// Constant trips at or below this stay with [`LoopUnroll`](super::LoopUnroll).
const MAX_TRIP_COUNT: usize = 8;

/// Vectorize counted natural loops with runtime trip counts.
///
/// Floating-point reductions reassociate when vectorized (the
/// lanes sum partials, then combine), which changes results in
/// the last ulps: that is gated behind `fp_reassociate`
/// (`-O3`/`-Ofast`/`-ffast-math`), off by default.
#[derive(Default)]
pub struct LoopVec {
    pub fp_reassociate: bool,
}

impl LoopVec {
    pub fn new(fp_reassociate: bool) -> Self {
        Self { fp_reassociate }
    }
}

impl FunctionPass for LoopVec {
    fn name(&self) -> &'static str {
        "loop-vec"
    }

    fn run(&mut self, func: &mut Function) -> bool {
        if func.blocks.is_empty() {
            return false;
        }
        // Vectorize to a fixpoint within this invocation: `apply`
        // rewires the CFG, so dominators and the loop list are
        // recomputed after each success. (Relying on a later
        // pipeline rerun for the remaining loops breaks when an
        // intervening pass -- loop rotation, say -- reshapes a
        // not-yet-vectorized loop out of the counted form.)
        let mut changed = false;
        for _ in 0..64 {
            if !self.try_one(func) {
                return changed;
            }
            changed = true;
        }
        changed
    }
}

impl LoopVec {
    /// Vectorize the first loop (smallest first) that analyzes and
    /// plans; dominators are recomputed by the caller per success.
    fn try_one(&mut self, func: &mut Function) -> bool {
        let reachable = func.reachable_blocks();
        let dom = DomInfo::compute(func, &reachable);
        let mut loops = super::licm::natural_loops(func, &dom);
        loops.retain(|(header, _)| reachable[header.index()]);
        loops.sort_by_key(|(header, blocks)| (blocks.len(), header.index()));
        for (header, blocks) in loops {
            let Some(shape) = analyze(func, &dom, header, &blocks) else {
                continue;
            };
            let Some(plan) = plan(func, &shape, self.fp_reassociate) else {
                continue;
            };
            apply(func, plan);
            return true;
        }
        false
    }
}

/// One reduction carried in a header param: a chain of folds
/// `param = param (op1) arg1 (op2) arg2 ...` every iteration
/// (the frontend emits one fold per accumulation statement).
#[derive(Clone)]
struct Reduction {
    /// Header param slot of the accumulator.
    index: usize,
    folds: Vec<Fold>,
}

#[derive(Clone, Copy)]
struct Fold {
    /// `Add`/`Sub` (integer, exact in modular arithmetic) or
    /// `FAdd`/`FSub` (float: the lanes reassociate the sum, which
    /// matches what GCC/Clang do at `-O2`).
    op: ElemOp,
    /// The value folded in (a load, usually).
    arg: Value,
    /// A widening conversion between `arg` and the fold: the vector
    /// body extracts lanes, widens each one scalar-wise, and folds
    /// into a scalar accumulator of the param's type.
    /// widens uniformly.
    widen: Option<Widen>,
}

impl Reduction {
    fn widen(&self) -> Option<Widen> {
        let first = self.folds.first()?.widen?;
        self.folds.iter().all(|f| f.widen == Some(first)).then_some(first)
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Widen {
    Sext,
    Zext,
}

/// The counted-loop shape the pass transforms.
struct Shape {
    header: Block,
    latch: Block,
    preheader: Block,
    exit: Block,
    exit_args: SmallVec<[Value; 4]>,
    init_args: SmallVec<[Value; 4]>,
    /// Header param holding the induction variable, its index, and
    /// its width. The IV is not necessarily the first parameter:
    /// threaded outer-loop accumulators can precede it.
    iv: Value,
    iv_index: usize,
    iv_bits: u32,
    /// The induction variable's initial value on the entry edge (the
    /// vector loop counts iterations from zero and offsets addresses
    /// by this).
    start: Value,
    /// Continue predicate, normalized so the loop runs while it holds:
    /// `Ult` (`i <u n`) or `Slt` (`i <s n`), induction variable first.
    pred: IcmpPred,
    /// Loop-invariant bound the induction variable is compared against.
    bound: Value,
    /// Whether the header's branch-true arm is the latch (else it is the
    /// exit, and the raw predicate is the negation of `pred`).
    cond_continues: bool,
    /// The header icmp's original predicate, for the scalar clone.
    raw_pred: IcmpPred,
    /// The header's test inst, plus any pure insts beside it (exit-edge
    /// arithmetic the frontend or rotation cloned into the header).
    /// The scalar clone re-emits all of them in order.
    header_insts: Vec<Inst>,
    cond_inst: Inst,
    /// Integer accumulators folded every iteration, in param order.
    reductions: Vec<Reduction>,
    /// `(param index, source param index)` for params that thread
    /// through unchanged (source == own index) or copy an earlier
    /// param each iteration.
    copies: Vec<(usize, usize, Option<Widen>)>,
}

fn analyze(func: &Function, dom: &DomInfo, header: Block, set: &HashSet<Block>) -> Option<Shape> {
    if set.len() != 2 || func.returns_twice || func.blocks[header].loopvec_remainder {
        return None;
    }
    let latch = *set.iter().find(|block| **block != header)?;
    if !func.blocks[latch].params.is_empty() {
        return None;
    }
    let total_insts = set.iter().map(|block| func.blocks[*block].insts.len()).sum::<usize>();
    if total_insts > MAX_LOOP_INSTS {
        return None;
    }
    // The latch is one straight-line block jumping back.
    let Terminator::Br { dest, args: back_args } = func.blocks[latch].term.clone()? else {
        return None;
    };
    if dest != header {
        return None;
    }
    let preheader = preheader_of(func, dom, header, set)?;
    let Terminator::Br { dest, args: init_args } = func.blocks[preheader].term.clone()? else {
        return None;
    };
    if dest != header {
        return None;
    }

    let Terminator::CondBr {
        cond,
        then_block,
        else_block,
        then_args,
        else_args,
    } = func.blocks[header].term.clone()?
    else {
        return None;
    };
    let (body_args, exit, exit_args, cond_continues) = if then_block == latch && else_block != latch {
        (then_args, else_block, else_args, true)
    } else if else_block == latch && then_block != latch {
        (else_args, then_block, then_args, false)
    } else {
        return None;
    };
    if !body_args.is_empty() {
        return None;
    }
    // The header computes the loop test, possibly beside pure
    // exit-edge insts; its params are the induction variable plus
    // reduction accumulators.
    let header_insts = func.blocks[header].insts.clone();
    let params = &func.blocks[header].params;
    if header_insts.is_empty() || params.is_empty() || params.len() != init_args.len() || params.len() != back_args.len() {
        return None;
    }
    let cond_inst = match &func.values[cond].def {
        Def::Inst(inst) if func.insts[*inst].block == header && header_insts.contains(inst) => *inst,
        _ => return None,
    };
    // Values beside the test may feed only other header insts and the
    // exit edge: the vector loop never runs them, and the scalar clone
    // recomputes them. Anything the latch itself reads is a carried
    // dependence this shape does not model.
    for &extra in &header_insts {
        if extra == cond_inst {
            continue;
        }
        if !func.insts[extra].kind.is_pure() {
            return None;
        }
        let Some(result) = func.insts[extra].result else {
            return None;
        };
        for (bi, block) in func.blocks.iter().enumerate() {
            for &inst in &block.insts {
                if bi == header.index() || header_insts.contains(&inst) {
                    continue;
                }
                if func.insts[inst].kind.operands().contains(&result) {
                    return None;
                }
            }
            if bi != header.index() {
                if let Some(term) = &block.term {
                    if term.operands().contains(&result) {
                        return None;
                    }
                }
            }
        }
    }
    let InstKind::Icmp { pred, lhs, rhs } = func.insts[cond_inst].kind else {
        return None;
    };
    // The branch may test the continue condition or the exit condition;
    // normalize to the continue predicate.
    let continue_pred = if cond_continues { pred } else { negate(pred)? };

    let mut iv: Option<(Value, u32, usize)> = None;
    let mut reductions = Vec::new();
    // Header params that merely thread through unchanged, or copy
    // an earlier param each iteration (`idx = i`): recorded for the
    // exit-edge reconstruction in `apply`.
    let mut copies: Vec<(usize, usize, Option<Widen>)> = Vec::new();
    for (index, param) in params.iter().enumerate() {
        let is_iv = steps_by_one(func, *param, back_args[index]) && lhs == *param && rhs != *param && matches!(continue_pred, IcmpPred::Ult | IcmpPred::Slt);
        if is_iv {
            if iv.is_some() {
                return None;
            }
            // The bound must be defined outside the loop.
            if matches!(&func.values[rhs].def, Def::Inst(inst) if set.contains(&func.insts[*inst].block)) {
                return None;
            }
            // Small constant trips belong to LoopUnroll + SLP, which
            // fold them to straight-line code; a vector loop would
            // defeat constant folding.
            if let Some((_, v)) = int_const(func, rhs) {
                let start = int_const(func, init_args[index]).map_or(0, |(_, s)| s);
                let trip = match continue_pred {
                    IcmpPred::Ult => (v as u128).saturating_sub(start as u128),
                    _ => (v - start).max(0) as u128,
                };
                if trip <= MAX_TRIP_COUNT as u128 {
                    return None;
                }
            }
            let Ty::Int { bits } = func.values[*param].ty else {
                return None;
            };
            iv = Some((*param, bits, index));
        } else if back_args[index] == *param {
            copies.push((index, index, None));
        } else if let Some(src_index) = params.iter().position(|&p| p == back_args[index]) {
            // Copies may only track the induction variable: its
            // last-iteration value is reconstructible at the exit.
            copies.push((index, src_index, None));
        } else if let Def::Inst(inst) = func.values[back_args[index]].def
            && let Some((src_index, widen)) = (match &func.insts[inst].kind {
                InstKind::Sext(inner) => params.iter().position(|&p| p == *inner).map(|i| (i, Widen::Sext)),
                InstKind::Zext(inner) => params.iter().position(|&p| p == *inner).map(|i| (i, Widen::Zext)),
                _ => None,
            })
        {
            copies.push((index, src_index, Some(widen)));
        } else {
            reductions.push(reduction_shape(func, index, *param, back_args[index])?);
        }
    }
    let (iv, iv_bits, iv_index) = iv?;
    for &(idx, src, _) in &copies {
        if src != idx && src != iv_index {
            return None;
        }
    }
    let start = init_args[iv_index];
    Some(Shape {
        header,
        latch,
        preheader,
        exit,
        exit_args,
        init_args,
        iv,
        iv_index,
        iv_bits,
        start,
        pred: continue_pred,
        bound: rhs,
        cond_continues,
        raw_pred: pred,
        header_insts,
        cond_inst,
        reductions,
        copies,
    })
}

/// The reduction a header param must implement to be carried: `param
/// += arg` (either order) or `param -= arg`. Integer lanes reassociate
/// exactly in modular arithmetic; float lanes reassociate the sum.
fn reduction_shape(func: &Function, index: usize, param: Value, update: Value) -> Option<Reduction> {
    let is_float = matches!(func.values[param].ty, Ty::Float(_));
    if !is_float && !matches!(func.values[param].ty, Ty::Int { .. }) {
        return None;
    }
    // Walk the fold chain from the update back to the param,
    // collecting (op, arg) outermost-first.
    let mut rev: Vec<(ElemOp, Value)> = Vec::new();
    let mut cur = update;
    loop {
        let Def::Inst(inst) = func.values[cur].def else {
            return None;
        };
        let (op, arg, next) = match &func.insts[inst].kind {
            InstKind::Add(a, b) if *a == param => (ElemOp::Add, *b, *a),
            InstKind::Add(a, b) if *b == param => (ElemOp::Add, *a, *b),
            InstKind::Sub(a, b) if *a == param => (ElemOp::Sub, *b, *a),
            InstKind::FAdd(a, b) if is_float && *a == param => (ElemOp::FAdd, *b, *a),
            InstKind::FAdd(a, b) if is_float && *b == param => (ElemOp::FAdd, *a, *b),
            InstKind::FSub(a, b) if is_float && *a == param => (ElemOp::FSub, *b, *a),
            InstKind::Add(a, b) => {
                let (op, arg, next) = (ElemOp::Add, *b, *a);
                (op, arg, next)
            }
            InstKind::FAdd(a, b) if is_float => (ElemOp::FAdd, *b, *a),
            _ => return None,
        };
        rev.push((op, arg));
        if next == param {
            break;
        }
        cur = next;
        if rev.len() > 8 {
            return None;
        }
        // Intermediate links must themselves be the running value
        // of an Add/FAdd whose other operand is the next fold arg:
        // verified by the next loop iteration's patterns, plus a
        // definitional check that `cur` is an inst result.
        if !matches!(func.values[cur].def, Def::Inst(_)) {
            return None;
        }
    }
    rev.reverse();
    let mut folds: Vec<Fold> = rev.into_iter().map(|(op, arg)| Fold { op, arg, widen: None }).collect();
    // `param += (i64)elem_expr`: when every fold's argument is a
    // widening of one narrower type, strip the roots so the
    // vector body works at the element type and the accumulator
    // widens per lane. (InstCombine's squeeze puts selects in
    // `sext(select(...))` form, so one strip covers a whole
    // select tree.)
    if !is_float && !folds.is_empty() {
        let mut strip: Option<(Widen, Ty, Vec<Value>)> = None;
        let mut all = true;
        let mut inners: Vec<Value> = Vec::with_capacity(folds.len());
        for fold in &folds {
            let found = match func.values[fold.arg].def {
                Def::Inst(wi) => match &func.insts[wi].kind {
                    InstKind::Sext(v) => Some((*v, Widen::Sext)),
                    InstKind::Zext(v) => Some((*v, Widen::Zext)),
                    _ => None,
                },
                _ => None,
            };
            match found {
                Some((v, w)) => {
                    let ty = func.values[v].ty.clone();
                    match &strip {
                        None => strip = Some((w, ty, Vec::new())),
                        Some((sw, sty, _)) if *sw != w || *sty != ty => {
                            all = false;
                            break;
                        }
                        _ => {}
                    }
                    inners.push(v);
                }
                None => {
                    all = false;
                    break;
                }
            }
        }
        if all {
            if let Some((w, _, _)) = strip {
                for (fold, v) in folds.iter_mut().zip(inners) {
                    fold.arg = v;
                    fold.widen = Some(w);
                }
            }
        }
    }
    Some(Reduction { index, folds })
}

fn negate(pred: IcmpPred) -> Option<IcmpPred> {
    Some(match pred {
        IcmpPred::Ult => IcmpPred::Uge,
        IcmpPred::Uge => IcmpPred::Ult,
        IcmpPred::Slt => IcmpPred::Sge,
        IcmpPred::Sge => IcmpPred::Slt,
        _ => return None,
    })
}

fn steps_by_one(func: &Function, param: Value, update: Value) -> bool {
    let Def::Inst(inst) = func.values[update].def else { return false };
    match &func.insts[inst].kind {
        InstKind::Add(a, b) => (*a == param && int_const(func, *b).is_some_and(|(_, v)| v == 1)) || (*b == param && int_const(func, *a).is_some_and(|(_, v)| v == 1)),
        _ => false,
    }
}

/// Whether `value` is defined inside the loop: a loop-block param or an
/// inst residing in one.
fn loop_value(func: &Function, value: Value, header: Block, latch: Block) -> bool {
    match &func.values[value].def {
        Def::Const(_) => false,
        Def::Param(block, _) => *block == header || *block == latch,
        Def::Inst(inst) => {
            let block = func.insts[*inst].block;
            block == header || block == latch
        }
    }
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

// ---------------------------------------------------------------------------
// Plan: legality and the vector body's value trees
// ---------------------------------------------------------------------------

/// One memory access the plan vectorizes or reasons about.
struct Access {
    /// The object base pointer the access addresses within.
    root: Value,
    /// Invariant i64 base already carrying a symbolic object offset
    /// (row arithmetic); emission uses it directly. `None` means the
    /// base is `ptrtoint(root)`, materialized in the preheader.
    root_int: Option<Value>,
    /// Byte offset from the emission base (`root_int`, or the object
    /// base) to the access's lowest address.
    abs_off: i64,
    /// Byte offset from the object base to that address when it is a
    /// known constant; `None` when the base is symbolic.
    obj_off: Option<i64>,
    /// Bytes per element.
    elem_size: u64,
    /// True for a stride-0 load, whose range is one element instead of
    /// the whole trip.
    invariant: bool,
}

/// How one in-loop scalar value becomes a vector value.
enum VNode {
    /// Vector load for the unit-stride access at this plan index.
    VLoad(usize),
    /// Invariant-address load, read once and broadcast to all lanes.
    ILoad(usize),
    /// Elementwise op over the scalar operand values.
    Op(ElemOp, Value, Value),
    /// The induction variable itself: lanes are the per-element
    /// indices for this copy.
    IV,
    /// Integer elementwise op over induction-derived values.
    IOp(ElemOp, Value, Value),
    /// Signed int-to-float convert of an induction-derived tree.
    Sitof(Value),
    /// Vector compare producing a per-lane mask.
    Cmp(IcmpPred, Value, Value),
    /// Vector select on a compare mask.
    Select(Value, Value, Value),
    /// Widening convert of a narrower subtree (`Sext`/`Zext`).
    Widen { src: Value, kind: Widen },
    /// Division/remainder by a positive i32 constant (signed or
    /// unsigned), emitted as a vector multiply-by-reciprocal
    /// sequence.
    DivConst { src: Value, divisor: u32, signed: bool, remainder: bool },
}

struct Plan {
    shape: Shape,
    /// Vector element type and its lane count; every unit-stride access
    /// shares it.
    elem: Ty,
    lanes: u32,
    /// Vectorized stores in body order: address access plus the stored
    /// scalar value.
    stores: Vec<(Access, Value)>,
    /// Loads the trees consume: unit-stride or invariant.
    loads: Vec<Access>,
    /// In-loop scalar values mapped to how their vector form builds.
    trees: HashMap<Value, VNode>,
    /// Distinct invariant pointers the preheader must `ptrtoint` for
    /// address math.
    roots: Vec<Value>,
    /// (store, load) pairs whose disjointness only a runtime range
    /// check can establish, as indices into stores-then-loads.
    alias_pairs: Vec<(usize, usize)>,
    /// Whether FP reassociation was permitted for this plan
    /// (gates the `SItoF` split in emission).
    fp_reassociate: bool,
}

fn plan(func: &Function, shape: &Shape, fp_reassociate: bool) -> Option<Plan> {
    let in_loop = |v: Value| loop_value(func, v, shape.header, shape.latch);
    let mut stores: Vec<(Access, Value)> = Vec::new();
    let mut loads: Vec<Access> = Vec::new();
    let mut trees: HashMap<Value, VNode> = HashMap::new();
    let mut elem: Option<Ty> = None;
    for &inst in &func.blocks[shape.latch].insts {
        let InstKind::Store { addr, val, flags } = &func.insts[inst].kind else {
            continue;
        };
        if flags.volatile {
            return None;
        }
        let elem_ty = func.values[*val].ty.clone();
        let es = elem_ty.size_bytes();
        let aff = affine_of(func, *addr, shape.iv, in_loop)?;
        if aff.root.is_none() && aff.root_int.is_none() {
            return None;
        }
        if aff.iv_coeff != es as i64 || aff.base_off % es as i64 != 0 || es == 0 {
            return None;
        }
        // One element type per loop: all unit accesses share it.
        match &elem {
            Some(prev) if *prev != elem_ty => return None,
            Some(_) => {}
            None => {
                vector_lanes(&elem_ty)?;
                elem = Some(elem_ty.clone());
            }
        }
        let (root, root_int, abs, obj_off) = access_parts(func, &aff)?;
        let access = Access {
            root,
            root_int,
            abs_off: abs,
            obj_off,
            elem_size: es,
            invariant: false,
        };
        value_tree(func, shape, *val, &elem_ty, &in_loop, &mut loads, &mut trees)?;
        stores.push((access, *val));
    }
    // Reductions without stores anchor the element type themselves.
    let elem = match elem {
        Some(e) => e,
        None => {
            let red = shape.reductions.first()?;
            let fold = red.folds.first()?;
            let ty = func.values[fold.arg].ty.clone();
            vector_lanes(&ty)?;
            ty
        }
    };
    // Floating-point reduction folds reassociate under
    // vectorization; without permission to do so, keep the loop
    // scalar. (Elementwise float trees below are exact per lane.)
    if !fp_reassociate
        && shape.reductions.iter().any(|red| red.folds.iter().any(|f| matches!(f.op, ElemOp::FAdd | ElemOp::FSub)))
    {
        return None;
    }
    for red in &shape.reductions {
        for fold in &red.folds {
            // Widening folds carry the element type after stripping.
            if func.values[fold.arg].ty != elem {
                return None;
            }
            value_tree(func, shape, fold.arg, &elem, &in_loop, &mut loads, &mut trees)?;
        }
        // Multi-fold chains only when no widening is involved
        // (already guaranteed: widen is only set on single folds).
    }
    let lanes = vector_lanes(&elem)?;

    // A widening reduction folds per lane scalar-wise (extract,
    // extend, add per lane per fold). When a fold's tree contains
    // a compare or select, that scalar tail costs more than the
    // vector body saves (cond.c measured 0.155s vectorized vs
    // 0.127s scalar); keep such loops scalar.
    for red in &shape.reductions {
        if red.widen().is_none() {
            continue;
        }
        // The i32 -> i64 widening reduction accumulates in
        // `<2 x i64>` (two pmovsx halves), so its scalar tail is
        // only the exit reduction: compares/selects stay cheap.
        let vec_widen_shape = (elem == Ty::int(32) && lanes == 4 || elem == Ty::int(8) && lanes == 16)
            && func.values[func.blocks[shape.header].params[red.index]].ty == Ty::int(64);
        if vec_widen_shape {
            continue;
        }
        let mut stack: Vec<Value> = red.folds.iter().map(|f| f.arg).collect();
        let mut seen: HashSet<Value> = HashSet::new();
        let mut has_cmp_select = false;
        while let Some(v) = stack.pop() {
            if !seen.insert(v) {
                continue;
            }
            match trees.get(&v) {
                Some(VNode::Cmp(..)) | Some(VNode::Select(..)) => {
                    has_cmp_select = true;
                    break;
                }
                Some(VNode::Op(_, a, b)) | Some(VNode::IOp(_, a, b)) => {
                    stack.push(*a);
                    stack.push(*b);
                }
                Some(VNode::Sitof(src)) | Some(VNode::Widen { src, .. }) | Some(VNode::DivConst { src, .. }) => stack.push(*src),
                _ => {}
            }
        }
        if has_cmp_select {
            return None;
        }
    }

    // Insts outside the trees (address math feeding load addresses, the
    // induction update) simply don't reach the vector body; their uses
    // remap to the scalar clone. Anything with side effects must.
    for &inst in &func.blocks[shape.latch].insts {
        if func.insts[inst].result.is_some_and(|result| trees.contains_key(&result)) || matches!(&func.insts[inst].kind, InstKind::Store { .. }) {
            continue;
        }
        if !func.insts[inst].kind.is_pure() {
            return None;
        }
    }

    // Dependences between the accesses the vector body performs.
    let mut alias_pairs: Vec<(usize, usize)> = Vec::new();
    for (si, (s, _)) in stores.iter().enumerate() {
        for (li, l) in loads.iter().enumerate() {
            match relation(func, s, l) {
                Relation::Safe => {}
                Relation::Check => alias_pairs.push((si, stores.len() + li)),
                Relation::Bail => return None,
            }
        }
        for (other, (o, _)) in stores.iter().enumerate() {
            if other != si && !stores_compatible(func, s, o) {
                return None;
            }
        }
    }
    // Only classic roots need a preheader `ptrtoint`; symbolic bases
    // are already i64 values the preheader can name directly.
    let mut roots: Vec<Value> = Vec::new();
    for (access, _) in &stores {
        if access.root_int.is_none() {
            push_root(&mut roots, access.root);
        }
    }
    for access in &loads {
        if access.root_int.is_none() {
            push_root(&mut roots, access.root);
        }
    }
    Some(Plan {
        shape: Shape {
            header: shape.header,
            latch: shape.latch,
            preheader: shape.preheader,
            exit: shape.exit,
            exit_args: shape.exit_args.clone(),
            init_args: shape.init_args.clone(),
            iv: shape.iv,
            iv_index: shape.iv_index,
            iv_bits: shape.iv_bits,
            start: shape.start,
            pred: shape.pred,
            bound: shape.bound,
            cond_continues: shape.cond_continues,
            raw_pred: shape.raw_pred,
            header_insts: shape.header_insts.clone(),
            cond_inst: shape.cond_inst,
            reductions: shape.reductions.clone(),
            copies: shape.copies.clone(),
        },
        elem,
        lanes,
        stores,
        loads,
        trees,
        roots,
        alias_pairs,
        fp_reassociate,
    })
}

fn push_root(roots: &mut Vec<Value>, root: Value) {
    if !roots.contains(&root) {
        roots.push(root);
    }
}

/// Object base and offset of an access: the affine root may be a
/// derived address (`inttoptr(base + n)`, a GEP) that already carries an
/// offset, so decompose it first — emission adds `abs_off` to the base
/// pointer, and the offset baked into the root must not be added twice.
fn object_offset(func: &Function, root: Value, base_off: i64) -> Option<(Value, i64)> {
    let (object, off) = resolve(func, root)?;
    let off = i64::try_from(off?).ok()?;
    Some((object.base_value(), off.checked_add(base_off)?))
}

/// Decompose an affine form into an [`Access`] base: the object base
/// pointer value, an optional symbolic invariant i64 base, the offset
/// from the emission base, and the constant offset from the object
/// base when known. Classic roots decompose fully to constants;
/// symbolic bases keep their value and lose the constant offset.
fn access_parts(func: &Function, aff: &affine::Affine) -> Option<(Value, Option<Value>, i64, Option<i64>)> {
    if let Some(v) = aff.root_int {
        let (object, off) = resolve(func, v)?;
        let obj_off = off.and_then(|o| i64::try_from(o).ok()).and_then(|o| o.checked_add(aff.base_off));
        return Some((object.base_value(), Some(v), aff.base_off, obj_off));
    }
    let root = aff.root?;
    let (root, abs) = object_offset(func, root, aff.base_off)?;
    Some((root, None, abs, Some(abs)))
}

/// The vector form of one in-loop scalar value, memoized so shared
/// subexpressions build once. Constants and invariants need no entry.
fn value_tree(func: &Function, shape: &Shape, value: Value, elem: &Ty, in_loop: &impl Fn(Value) -> bool, loads: &mut Vec<Access>, trees: &mut HashMap<Value, VNode>) -> Option<()> {
    // Constants and invariants need no entry: emission broadcasts them
    // directly.
    if trees.contains_key(&value) || !in_loop(value) {
        return Some(());
    }
    // The induction variable as an elementwise operand: lanes are
    // the per-element indices (only when the IV type is the
    // element type; the int-tree path handles mismatches).
    if value == shape.iv && func.values[value].ty == *elem {
        trees.insert(value, VNode::IV);
        return Some(());
    }
    let node = build_tree(func, shape, value, elem, in_loop, loads, trees)?;
    trees.insert(value, node);
    Some(())
}

fn build_tree(
    func: &Function,
    shape: &Shape,
    value: Value,
    elem: &Ty,
    in_loop: &impl Fn(Value) -> bool,
    loads: &mut Vec<Access>,
    trees: &mut HashMap<Value, VNode>,
) -> Option<VNode> {
    let Def::Inst(inst) = func.values[value].def else {
        // The induction variable and anything else carried is off
        // limits; invariants and constants never reach here.
        return None;
    };
    if func.insts[inst].block != shape.latch {
        return None;
    }
    match &func.insts[inst].kind {
        InstKind::Load { addr, flags } => {
            if flags.volatile || func.values[value].ty != *elem {
                return None;
            }
            let aff = affine_of(func, *addr, shape.iv, in_loop)?;
            if aff.root.is_none() && aff.root_int.is_none() {
                return None;
            }
            let es = elem.size_bytes();
            if aff.iv_coeff == es as i64 && aff.base_off % es as i64 == 0 {
                let (root, root_int, abs, obj_off) = access_parts(func, &aff)?;
                loads.push(Access {
                    root,
                    root_int,
                    abs_off: abs,
                    obj_off,
                    elem_size: es,
                    invariant: false,
                });
                Some(VNode::VLoad(loads.len() - 1))
            } else if aff.iv_coeff == 0 {
                // Invariant address: read once per vector iteration.
                let (root, root_int, abs, obj_off) = access_parts(func, &aff)?;
                loads.push(Access {
                    root,
                    root_int,
                    abs_off: abs,
                    obj_off,
                    elem_size: es,
                    invariant: true,
                });
                Some(VNode::ILoad(loads.len() - 1))
            } else {
                None
            }
        }
        InstKind::Icmp { pred, lhs, rhs } => {
            // Compare operands must match the loop element type:
            // narrower compares build scaled subtrees whose lane
            // shuffles and spills cost more than the scalar loop
            // (measured on cond.c: 0.166s vectorized vs 0.127s
            // scalar, against 0.095s for GCC).
            let lhs_ty = func.values[*lhs].ty.clone();
            let rhs_ty = func.values[*rhs].ty.clone();
            if lhs_ty != rhs_ty || lhs_ty != *elem {
                return None;
            }
            value_tree(func, shape, *lhs, &lhs_ty, in_loop, loads, trees)?;
            value_tree(func, shape, *rhs, &rhs_ty, in_loop, loads, trees)?;
            Some(VNode::Cmp(*pred, *lhs, *rhs))
        }
        InstKind::Select { cond, then_val, else_val } => {
            if func.values[value].ty != *elem {
                return None;
            }
            value_tree(func, shape, *cond, elem, in_loop, loads, trees)?;
            value_tree(func, shape, *then_val, elem, in_loop, loads, trees)?;
            value_tree(func, shape, *else_val, elem, in_loop, loads, trees)?;
            Some(VNode::Select(*cond, *then_val, *else_val))
        }
        InstKind::Sext(src) | InstKind::Zext(src) => {
            if func.values[value].ty != *elem {
                return None;
            }
            let widen = if matches!(&func.insts[inst].kind, InstKind::Sext(_)) { Widen::Sext } else { Widen::Zext };
            let inner_ty = func.values[*src].ty.clone();
            let (ib, db) = match (&inner_ty, elem) {
                (Ty::Int { bits: ib }, Ty::Int { bits: db }) => (*ib, *db),
                _ => return None,
            };
            if ib >= db {
                return None;
            }
            // A widening whose subtree loads at the narrower type
            // sweeps scaled addresses and shuffles lanes; measured
            // slower than the scalar loop on cond.c. Invariant
            // subtrees (no new loads) stay allowed.
            let loads_before = loads.len();
            value_tree(func, shape, *src, &inner_ty, in_loop, loads, trees)?;
            if loads.len() != loads_before {
                return None;
            }
            Some(VNode::Widen { src: *src, kind: widen })
        }
        InstKind::Sdiv(a, b) | InstKind::Srem(a, b) => {
            let remainder = matches!(func.insts[inst].kind, InstKind::Srem(..));
            if func.values[value].ty != *elem || *elem != Ty::int(32) {
                return None;
            }
            let (_, d) = int_const(func, *b)?;
            if d <= 0 || d > i32::MAX as i128 {
                return None;
            }
            value_tree(func, shape, *a, elem, in_loop, loads, trees)?;
            Some(VNode::DivConst {
                src: *a,
                divisor: d as u32,
                signed: true,
                remainder,
            })
        }
        InstKind::Udiv(a, b) | InstKind::Urem(a, b) => {
            let remainder = matches!(func.insts[inst].kind, InstKind::Urem(..));
            if func.values[value].ty != *elem || *elem != Ty::int(32) {
                return None;
            }
            let (_, d) = int_const(func, *b)?;
            let divisor = (d as u128 & 0xffff_ffff) as u32;
            // Divisors at 2^31 and up need a shift of 32, whose
            // quotient is the carry out of the final u32 add; that
            // carry is not a lane op, so those stay scalar.
            if divisor == 0 || divisor >= 1 << 31 {
                return None;
            }
            value_tree(func, shape, *a, elem, in_loop, loads, trees)?;
            Some(VNode::DivConst {
                src: *a,
                divisor,
                signed: false,
                remainder,
            })
        }
        InstKind::SItoF(src) => {
            // Induction-derived integer tree converted per lane.
            // Only the shapes whose int vector is a full 128 bits
            // (`<2 x i64>` -> f64, `<4 x i32>` -> f32) are built.
            let src_ty = &func.values[*src].ty;
            let shape_ok = matches!(
                (elem, src_ty),
                (Ty::Float(FloatKind::F64), Ty::Int { bits: 64 })
                    | (Ty::Float(FloatKind::F64), Ty::Int { bits: 32 })
                    | (Ty::Float(FloatKind::F32), Ty::Int { bits: 32 })
            );
            if !shape_ok || func.values[value].ty != *elem {
                return None;
            }
            build_int_tree(func, shape, *src, src_ty, in_loop, trees)?;
            Some(VNode::Sitof(*src))
        }
        kind => {
            if func.values[value].ty != *elem {
                return None;
            }
            let op = elem_op(kind)?;
            let (a, b) = operands_of(kind, op)?;
            value_tree(func, shape, a, elem, in_loop, loads, trees)?;
            value_tree(func, shape, b, elem, in_loop, loads, trees)?;
            Some(VNode::Op(op, a, b))
        }
    }
}

/// Record the int-vector form of an induction-derived integer
/// expression (the operand of a `SItoF`): the induction variable,
/// integer binops over it, and invariants/constants (broadcast).
/// Anything else (loads, other conversions) rejects.
fn build_int_tree(func: &Function, shape: &Shape, value: Value, int_ty: &Ty, in_loop: &impl Fn(Value) -> bool, trees: &mut HashMap<Value, VNode>) -> Option<()> {
    if trees.contains_key(&value) {
        return Some(());
    }
    if !in_loop(value) {
        // Invariants broadcast at emit time; their type must be the
        // int element type for the splat to typecheck.
        return (func.values[value].ty == *int_ty).then_some(());
    }
    if value == shape.iv {
        trees.insert(value, VNode::IV);
        return Some(());
    }
    let Def::Inst(inst) = func.values[value].def else {
        return None;
    };
    if func.insts[inst].block != shape.latch || func.values[value].ty != *int_ty {
        return None;
    }
    let (op, a, b) = match &func.insts[inst].kind {
        InstKind::Add(a, b) => (ElemOp::Add, *a, *b),
        InstKind::Sub(a, b) => (ElemOp::Sub, *a, *b),
        InstKind::Mul(a, b) => (ElemOp::Mul, *a, *b),
        InstKind::And(a, b) => (ElemOp::And, *a, *b),
        InstKind::Or(a, b) => (ElemOp::Or, *a, *b),
        InstKind::Xor(a, b) => (ElemOp::Xor, *a, *b),
        InstKind::Shl(a, b) => (ElemOp::Shl, *a, *b),
        InstKind::LShr(a, b) => (ElemOp::LShr, *a, *b),
        InstKind::AShr(a, b) => (ElemOp::AShr, *a, *b),
        _ => return None,
    };
    build_int_tree(func, shape, a, int_ty, in_loop, trees)?;
    build_int_tree(func, shape, b, int_ty, in_loop, trees)?;
    trees.insert(value, VNode::IOp(op, a, b));
    Some(())
}

fn operands_of(kind: &InstKind, op: ElemOp) -> Option<(Value, Value)> {
    if elem_op(kind) != Some(op) {
        return None;
    }
    Some(match kind {
        InstKind::Add(a, b)
        | InstKind::Sub(a, b)
        | InstKind::Mul(a, b)
        | InstKind::And(a, b)
        | InstKind::Or(a, b)
        | InstKind::Xor(a, b)
        | InstKind::Shl(a, b)
        | InstKind::LShr(a, b)
        | InstKind::AShr(a, b)
        | InstKind::FAdd(a, b)
        | InstKind::FSub(a, b)
        | InstKind::FMul(a, b)
        | InstKind::FDiv(a, b) => (*a, *b),
        _ => unreachable!("elem_op matched a binary op"),
    })
}

/// How one store relates to one load of the vector body.
enum Relation {
    /// No overlap is possible.
    Safe,
    /// Overlap is possible; a runtime range check decides.
    Check,
    /// Overlap would change semantics in a way no check fixes.
    Bail,
}

fn object_of(func: &Function, access: &Access) -> Option<Object> {
    resolve(func, access.root).map(|(object, _)| object)
}

fn relation(func: &Function, s: &Access, l: &Access) -> Relation {
    let (Some(so), Some(lo)) = (object_of(func, s), object_of(func, l)) else {
        return Relation::Bail;
    };
    if so != lo {
        return match (&so, &lo) {
            // Distinct named objects never overlap; anything involving
            // an opaque root needs the runtime check.
            (Object::Known(_), Object::Known(_)) => Relation::Safe,
            _ => Relation::Check,
        };
    }
    if s.invariant && l.invariant {
        // The same fixed address rewritten every iteration: the
        // store-then-load order inside the body decides, and the vector
        // body always loads first.
        return Relation::Bail;
    }
    if s.invariant || l.invariant {
        // A fixed address against the sweeping range: the runtime check
        // compares one element against the whole trip.
        return Relation::Check;
    }
    // Same memory, both sweeping: a forward or zero distance keeps each
    // load ahead of the store that would clobber it; a backward one is
    // a carried dependence. The distance is constant when both offsets
    // from the object base are known, or when both accesses share one
    // symbolic base; otherwise only a runtime disjointness check (the
    // ranges are exact addresses) can decide.
    let d = match (s.obj_off, l.obj_off) {
        (Some(so), Some(lo)) => Some(lo - so),
        _ if s.root_int.is_some() && s.root_int == l.root_int => Some(l.abs_off - s.abs_off),
        _ => None,
    };
    match d {
        Some(d) if d >= 0 && d % s.elem_size as i64 == 0 => Relation::Safe,
        Some(_) => Relation::Bail,
        None => Relation::Check,
    }
}

/// Whether two stores in the loop can coexist: same address (the later
/// one wins, order preserved) or provably distinct objects. Overlapping
/// but different stores reorder ambiguously.
fn stores_compatible(func: &Function, a: &Access, b: &Access) -> bool {
    let (Some(ao), Some(bo)) = (object_of(func, a), object_of(func, b)) else {
        return false;
    };
    if ao != bo {
        return true;
    }
    match (a.obj_off, b.obj_off) {
        (Some(x), Some(y)) => x == y,
        _ => a.root_int.is_some() && a.root_int == b.root_int && a.abs_off == b.abs_off,
    }
}

// ---------------------------------------------------------------------------
// Transform
// ---------------------------------------------------------------------------

/// Appends instructions to one block during the rewrite.
struct Emit<'f> {
    func: &'f mut Function,
    block: Block,
}

impl Emit<'_> {
    fn push(&mut self, kind: InstKind, ty: Ty) -> Value {
        let result = self.func.values.push(ValueData {
            ty,
            def: Def::Inst(Inst::from_usize(self.func.insts.len())),
        });
        let inst = self.func.insts.push(InstData {
            block: self.block,
            kind,
            result: Some(result),
            loc: None,
        });
        self.func.values[result].def = Def::Inst(inst);
        self.func.blocks[self.block].insts.push(inst);
        result
    }

    fn push_unit(&mut self, kind: InstKind) {
        let inst = self.func.insts.push(InstData {
            block: self.block,
            kind,
            result: None,
            loc: None,
        });
        self.func.blocks[self.block].insts.push(inst);
    }

    fn iconst(&mut self, bits: u32, value: i128) -> Value {
        self.func.push_const(crate::ir::Const::Int { bits, value })
    }
}

fn apply(func: &mut Function, plan: Plan) {
    let Plan {
        shape:
            Shape {
                header,
                latch,
                preheader,
                exit,
                exit_args,
                init_args,
                iv,
                iv_index,
                iv_bits,
                start,
                pred,
                bound,
                cond_continues,
                raw_pred,
                header_insts,
                cond_inst,
                reductions,
                copies: param_copies,
            },
        elem,
        lanes,
        stores,
        loads,
        trees,
        roots,
        alias_pairs,
        fp_reassociate,
    } = plan;
    let original_latch = func.blocks[latch].clone();
    let iv_ty = func.values[iv].ty.clone();
    let log2 = lanes.trailing_zeros();
    let es64 = (lanes as u64) * elem.size_bytes();
    let vty = Ty::vector(elem.clone(), lanes);
    // Unroll the vector body by two when it stays small: halves the
    // loop overhead per element (compare, branch, index bump) for
    // one extra copy of the body. The scalar clone absorbs the
    // remainder below two vector steps, so correctness does not
    // depend on the trip count.
    let unroll2 = (trees.len() + loads.len() + stores.len()) * 2 <= 48;
    let copies: u64 = if unroll2 { 2 } else { 1 };

    // Preheader math: normalized trip count, vector trip count, pointer
    // bases, and the runtime alias check when disjointness is not
    // structural.
    let mut alias_ok: Option<Value> = None;
    let mut root_ints: HashMap<Value, Value> = HashMap::new();
    // The vector loop counts iterations from zero; a nonzero start
    // shifts every swept address by `start * es64` bytes and the
    // scalar clone resumes at `start + vec_trip * lanes`.
    let start_is_zero = int_const(func, start).is_some_and(|(_, v)| v == 0);
    let (vec_trip, shift, start_bytes) = {
        let mut pre = Emit { func, block: preheader };
        let zero = pre.iconst(iv_bits, 0);
        let nn = if start_is_zero {
            match pred {
                IcmpPred::Slt => {
                    let pos = pre.push(
                        InstKind::Icmp {
                            pred: IcmpPred::Sgt,
                            lhs: bound,
                            rhs: zero,
                        },
                        Ty::Bool,
                    );
                    pre.push(
                        InstKind::Select {
                            cond: pos,
                            then_val: bound,
                            else_val: zero,
                        },
                        iv_ty.clone(),
                    )
                }
                _ => bound,
            }
        } else {
            // Trip count, clamped so a loop that never runs (bound at
            // or behind the start) vectorizes to zero iterations.
            let guard_pred = if pred == IcmpPred::Slt { IcmpPred::Sgt } else { IcmpPred::Ugt };
            let pos = pre.push(
                InstKind::Icmp {
                    pred: guard_pred,
                    lhs: bound,
                    rhs: start,
                },
                Ty::Bool,
            );
            let diff = pre.push(InstKind::Sub(bound, start), iv_ty.clone());
            pre.push(
                InstKind::Select {
                    cond: pos,
                    then_val: diff,
                    else_val: zero,
                },
                iv_ty.clone(),
            )
        };
        let shift = pre.iconst(iv_bits, (log2 + unroll2 as u32) as i128);
        let vec_trip = pre.push(InstKind::LShr(nn, shift), iv_ty.clone());
        let nn64 = if iv_bits < 64 { pre.push(InstKind::Zext(nn), Ty::int(64)) } else { nn };
        let start_bytes = if start_is_zero {
            None
        } else {
            let s64 = if iv_bits < 64 {
                let widen = if pred == IcmpPred::Slt { InstKind::Sext(start) } else { InstKind::Zext(start) };
                pre.push(widen, Ty::int(64))
            } else {
                start
            };
            // The sweep itself multiplies the vector counter by
            // `es64`; the start is in elements.
            let es = pre.iconst(64, elem.size_bytes() as i128);
            Some(pre.push(InstKind::Mul(s64, es), Ty::int(64)))
        };
        for root in &roots {
            let int = pre.push(InstKind::PtrToInt(*root), Ty::int(64));
            root_ints.insert(*root, int);
        }
        for (si, li) in &alias_pairs {
            let s = pair_access(&stores, &loads, *si);
            let l = pair_access(&stores, &loads, *li);
            let s_start = base_addr(&mut pre, &root_ints, s);
            let s_start = if s.invariant {
                s_start
            } else if let Some(off) = start_bytes {
                plus(&mut pre, s_start, off)
            } else {
                s_start
            };
            let s_range = range(&mut pre, nn64, s);
            let s_end = plus(&mut pre, s_start, s_range);
            let l_start = base_addr(&mut pre, &root_ints, l);
            let l_start = if l.invariant {
                l_start
            } else if let Some(off) = start_bytes {
                plus(&mut pre, l_start, off)
            } else {
                l_start
            };
            let l_range = range(&mut pre, nn64, l);
            let l_end = plus(&mut pre, l_start, l_range);
            let ahead = pre.push(
                InstKind::Icmp {
                    pred: IcmpPred::Ule,
                    lhs: s_end,
                    rhs: l_start,
                },
                Ty::Bool,
            );
            let behind = pre.push(
                InstKind::Icmp {
                    pred: IcmpPred::Ule,
                    lhs: l_end,
                    rhs: s_start,
                },
                Ty::Bool,
            );
            let cond = pre.push(InstKind::Or(ahead, behind), Ty::Bool);
            alias_ok = Some(match alias_ok {
                Some(prev) => pre.push(InstKind::And(prev, cond), Ty::Bool),
                None => cond,
            });
        }
        (vec_trip, shift, start_bytes)
    };

    // New control flow: a guarded vector loop feeding the scalar clone.
    // Widening reductions carry a scalar accumulator of the param's
    // type; the rest carry one vector accumulator per reduction.
    // Widening reductions from i32 elements to an i64 accumulator
    // accumulate in `<2 x i64>`: each fold widens its low and high
    // halves (pmovsxdq) instead of extracting lanes scalar-wise.
    let widen64_ty = Ty::vector(Ty::int(64), 2);
    let vec_widen_flags: Vec<bool> = reductions
        .iter()
        .map(|red| {
            red.widen().is_some()
                && (elem == Ty::int(32) && lanes == 4 || elem == Ty::int(8) && lanes == 16)
                && func.values[func.blocks[header].params[red.index]].ty == Ty::int(64)
        })
        .collect();
    let acc_tys: Vec<Ty> = reductions
        .iter()
        .zip(&vec_widen_flags)
        .map(|(red, &vec_widen)| {
            if vec_widen {
                widen64_ty.clone()
            } else if red.widen().is_some() {
                func.values[func.blocks[header].params[red.index]].ty.clone()
            } else {
                vty.clone()
            }
        })
        .collect();
    let vec_header = func.push_block([iv_ty.clone()].into_iter().chain(acc_tys.clone()).collect());
    let vec_body = func.push_block(vec![]);
    let vec_exit = func.push_block(vec![]);
    let scalar_header = func.push_block(func.blocks[header].params.iter().map(|p| func.values[*p].ty.clone()).collect());
    func.blocks[scalar_header].loopvec_remainder = true;
    let scalar_latch = func.push_block(vec![]);
    let vec_i = func.blocks[vec_header].params[0];
    let acc_vecs: Vec<Value> = func.blocks[vec_header].params[1..].to_vec();
    let scalar_params = func.blocks[scalar_header].params.clone();
    let scalar_iv = scalar_params[iv_index];

    {
        let mut vh = Emit { func, block: vec_header };
        let more = vh.push(
            InstKind::Icmp {
                pred: IcmpPred::Ult,
                lhs: vec_i,
                rhs: vec_trip,
            },
            Ty::Bool,
        );
        vh.func.blocks[vec_header].term = Some(Terminator::CondBr {
            cond: more,
            then_block: vec_body,
            else_block: vec_exit,
            then_args: SmallVec::new(),
            else_args: SmallVec::new(),
        });
    }

    // Vector body: one or two copies of the tree values (loads
    // first, via memoized emission), the stores in body order, then
    // the induction bump. Copy k sweeps at `swept + k * es64` with a
    // fresh tree cache; reduction accumulators chain across copies
    // (exact for integer ops in modular arithmetic).
    {
        // Lane offsets are loop-invariant: build them once in the
        // preheader when any tree reads the induction variable.
        let iv_offsets = if trees.values().any(|n| matches!(n, VNode::IV)) {
            let iv_int_vty = int_vec_ty(iv_ty.clone(), lanes);
            let mut pre = Emit { func, block: preheader };
            Some(lane_offsets(&mut pre, &iv_int_vty, lanes))
        } else {
            None
        };
        let mut vb = Emit { func, block: vec_body };
        let vec_i64 = if iv_bits < 64 { vb.push(InstKind::Zext(vec_i), Ty::int(64)) } else { vec_i };
        let stride = vb.iconst(64, (es64 * copies) as i128);
        let swept = vb.push(InstKind::Mul(vec_i64, stride), Ty::int(64));
        let swept = match start_bytes {
            Some(off) => vb.push(InstKind::Add(swept, off), Ty::int(64)),
            None => swept,
        };
        let mut raccs: Vec<Value> = acc_vecs.clone();
        let iv_ctx = IvCtx {
            vec_i,
            start,
            lanes,
            copies,
            iv_bits,
            offsets: iv_offsets,
            fp_reassociate,
        };
        for copy in 0..copies {
            let swept_copy = if copy == 0 {
                swept
            } else {
                let off = vb.iconst(64, (es64 * copy) as i128);
                vb.push(InstKind::Add(swept, off), Ty::int(64))
            };
            let mut vectors: HashMap<Value, Value> = HashMap::new();
            let mut int_vectors: HashMap<Value, Value> = HashMap::new();
            for (access, val) in &stores {
                let vector = emit_tree(&mut vb, *val, &trees, &loads, elem.clone(), vty.clone(), &root_ints, swept_copy, &mut vectors, &iv_ctx, copy, &mut int_vectors);
                let addr = sweep_addr(&mut vb, &root_ints, access, swept_copy, elem.clone());
                vb.push_unit(InstKind::Store {
                    addr,
                    val: vector,
                    flags: MemFlags::plain(),
                });
            }
            for (i, red) in reductions.iter().enumerate() {
                match red.widen() {
                    Some(w) if vec_widen_flags[i] => {
                        let lo_ty = Ty::vector_shape(Ty::int(32), 2);
                        for fold in &red.folds {
                            let varg = emit_tree(&mut vb, fold.arg, &trees, &loads, elem.clone(), vty.clone(), &root_ints, swept_copy, &mut vectors, &iv_ctx, copy, &mut int_vectors);
                            // The fold's `<4 x i32>` groups: for i8
                            // elements, two widening stages
                            // (bytes -> words -> dwords) via pmovzx
                            // and byte shifts; for i32 elements the
                            // argument already is that group.
                            let groups: Vec<Value> = if elem == Ty::int(8) {
                                let signed = w == Widen::Sext;
                                let w8_ty = Ty::vector(Ty::int(16), 8);
                                let w4_ty = Ty::vector(Ty::int(32), 4);
                                let pmov = |vb: &mut Emit, src: Value, sb: u8, db: u8, ty: Ty| {
                                    vb.push(
                                        InstKind::Sse41 { op: Sse41Op::PmovExt { signed, src_bits: sb, dst_bits: db }, lhs: src, rhs: None, aux: None, imm: 0 },
                                        ty,
                                    )
                                };
                                let bshift = |vb: &mut Emit, src: Value, ty: Ty| {
                                    vb.push(
                                        InstKind::PackedInt { op: PackedIntOp::ByteShift { left: false }, lhs: src, rhs: None, imm: 8 },
                                        ty,
                                    )
                                };
                                let wlo = pmov(&mut vb, varg, 8, 16, w8_ty.clone());
                                let vhi = bshift(&mut vb, varg, vty.clone());
                                let whi = pmov(&mut vb, vhi, 8, 16, w8_ty.clone());
                                let wlo_hi = bshift(&mut vb, wlo, w8_ty.clone());
                                let whi_hi = bshift(&mut vb, whi, w8_ty.clone());
                                vec![
                                    pmov(&mut vb, wlo, 16, 32, w4_ty.clone()),
                                    pmov(&mut vb, wlo_hi, 16, 32, w4_ty.clone()),
                                    pmov(&mut vb, whi, 16, 32, w4_ty.clone()),
                                    pmov(&mut vb, whi_hi, 16, 32, w4_ty),
                                ]
                            } else {
                                vec![varg]
                            };
                            for group in groups {
                                let lo = vb.push(
                                    InstKind::ShuffleVector { lhs: group, rhs: group, lanes: smallvec![0, 1] },
                                    lo_ty.clone(),
                                );
                                let hi = vb.push(
                                    InstKind::ShuffleVector { lhs: group, rhs: group, lanes: smallvec![2, 3] },
                                    lo_ty.clone(),
                                );
                                for half in [lo, hi] {
                                    let wide = vb.push(
                                        match w {
                                            Widen::Sext => InstKind::Sext(half),
                                            Widen::Zext => InstKind::Zext(half),
                                        },
                                        widen64_ty.clone(),
                                    );
                                    raccs[i] = vb.push(fold.op.kind(raccs[i], wide), widen64_ty.clone());
                                }
                            }
                        }
                    }
                    Some(w) => {
                        let acc_ty = vb.func.values[raccs[i]].ty.clone();
                        let vargs: Vec<Value> = red.folds.iter().map(|fold| emit_tree(&mut vb, fold.arg, &trees, &loads, elem.clone(), vty.clone(), &root_ints, swept_copy, &mut vectors, &iv_ctx, copy, &mut int_vectors)).collect();
                        for lane in 0..lanes {
                            for (fold, &varg) in red.folds.iter().zip(&vargs) {
                                let part = vb.push(InstKind::ExtractLane { vec: varg, lane: lane as u8 }, elem.clone());
                                let widened = vb.push(
                                    match w {
                                        Widen::Sext => InstKind::Sext(part),
                                        Widen::Zext => InstKind::Zext(part),
                                    },
                                    acc_ty.clone(),
                                );
                                raccs[i] = vb.push(fold.op.kind(raccs[i], widened), acc_ty.clone());
                            }
                        }
                    }
                    None => {
                        for fold in &red.folds {
                            let varg = emit_tree(&mut vb, fold.arg, &trees, &loads, elem.clone(), vty.clone(), &root_ints, swept_copy, &mut vectors, &iv_ctx, copy, &mut int_vectors);
                            raccs[i] = vb.push(fold.op.kind(raccs[i], varg), vty.clone());
                        }
                    }
                }
            }
        }
        let one = vb.iconst(iv_bits, 1);
        let incr = vb.push(InstKind::Add(vec_i, one), iv_ty.clone());
        let mut back = smallvec![incr];
        back.extend(raccs);
        vb.func.blocks[vec_body].term = Some(Terminator::Br { dest: vec_header, args: back });
    }

    {
        let mut ve = Emit { func, block: vec_exit };
        let shifted = ve.push(InstKind::Shl(vec_trip, shift), iv_ty.clone());
        let start = if start_is_zero {
            shifted
        } else {
            ve.push(InstKind::Add(start, shifted), iv_ty.clone())
        };
        // init + sum of lanes: exact for integer add and subtract in
        // modular arithmetic, since each lane accumulates
        // `0 (op) arg[i] arg[i+lanes] ...`. Float lanes sum the same
        // way, reassociating the original accumulation order.
        // Finals are built per header param (iv, reductions,
        // threaded/copied params), then mapped through the exit
        // edge's original arguments.
        let header_params: Vec<Value> = ve.func.blocks[header].params.clone();
        let mut finals: Vec<Value> = vec![start; header_params.len()];
        if !reductions.is_empty() {
            let sum_op = if matches!(elem, Ty::Float(_)) { ElemOp::FAdd } else { ElemOp::Add };
            for ((red, acc), &vec_widen) in reductions.iter().zip(&acc_vecs).zip(&vec_widen_flags) {
                if vec_widen {
                    let lo = ve.push(InstKind::ExtractLane { vec: *acc, lane: 0 }, Ty::int(64));
                    let hi = ve.push(InstKind::ExtractLane { vec: *acc, lane: 1 }, Ty::int(64));
                    let total = ve.push(InstKind::Add(lo, hi), Ty::int(64));
                    let init = init_args[red.index];
                    finals[red.index] = ve.push(InstKind::Add(init, total), Ty::int(64));
                    continue;
                }
                if red.widen().is_some() {
                    // Scalar accumulator already holds the folded sum
                    // (negated for `Sub`, which `Add(init, acc)` undoes
                    // in modular arithmetic).
                    let init = init_args[red.index];
                    let acc_ty = ve.func.values[init].ty.clone();
                    finals[red.index] = ve.push(InstKind::Add(init, *acc), acc_ty);
                    continue;
                }
                let mut total = ve.push(InstKind::ExtractLane { vec: *acc, lane: 0 }, elem.clone());
                for lane in 1..lanes {
                    let part = ve.push(InstKind::ExtractLane { vec: *acc, lane: lane as u8 }, elem.clone());
                    total = ve.push(sum_op.kind(total, part), elem.clone());
                }
                let init = init_args[red.index];
                finals[red.index] = ve.push(sum_op.kind(init, total), elem.clone());
            }
        }
        for (idx, src, widen) in &param_copies {
            finals[*idx] = if *src == *idx {
                init_args[*idx]
            } else {
                // Copy of the induction variable: at the exit it
                // holds the source's value in the last executed
                // iteration (final_iv - 1), or the init value when
                // the vector loop ran zero iterations (the scalar
                // remainder then maintains it correctly itself).
                let one = ve.iconst(iv_bits, 1);
                let last_iv = ve.push(InstKind::Sub(finals[*src], one), iv_ty.clone());
                let widened = match widen {
                    None => last_iv,
                    Some(w) => {
                        let ty = ve.func.values[header_params[*idx]].ty.clone();
                        ve.push(
                            match w {
                                Widen::Sext => InstKind::Sext(last_iv),
                                Widen::Zext => InstKind::Zext(last_iv),
                            },
                            ty,
                        )
                    }
                };
                let zero = ve.iconst(iv_bits, 0);
                let ran = ve.push(
                    InstKind::Icmp {
                        pred: IcmpPred::Ugt,
                        lhs: vec_trip,
                        rhs: zero,
                    },
                    Ty::Bool,
                );
                ve.push(
                    InstKind::Select {
                        cond: ran,
                        then_val: widened,
                        else_val: init_args[*idx],
                    },
                    ve.func.values[header_params[*idx]].ty.clone(),
                )
            };
        }
        // The scalar clone takes every header param, so the vector
        // exit supplies each param's final value in param order.
        let exit_args_new: SmallVec<[Value; 4]> = finals.iter().copied().collect();
        ve.func.blocks[vec_exit].term = Some(Terminator::Br {
            dest: scalar_header,
            args: exit_args_new,
        });
    }

    // Preheader routes to the vector loop, falling back to the scalar
    // clone when the runtime alias check fires. Vector accumulators
    // start at zero; the epilogue adds the original init back.
    let mut acc_inits: Vec<Value> = Vec::new();
    if !reductions.is_empty() {
        let mut pre = Emit { func, block: preheader };
        let zero_elem = match &elem {
            Ty::Int { bits } => pre.iconst(*bits, 0),
            Ty::Float(kind) => pre.func.push_const(crate::ir::Const::Float { kind: *kind, bits: 0 }),
            _ => unreachable!("reductions are integer or float"),
        };
        for (red, &vec_widen) in reductions.iter().zip(&vec_widen_flags) {
            if vec_widen {
                let zero64 = pre.iconst(64, 0);
                acc_inits.push(pre.push(InstKind::Splat(zero64), widen64_ty.clone()));
            } else if red.widen().is_some() {
                let Ty::Int { bits } = pre.func.values[init_args[red.index]].ty.clone() else {
                    unreachable!("widening reduction param is integer")
                };
                acc_inits.push(pre.iconst(bits, 0));
            } else {
                acc_inits.push(pre.push(InstKind::Splat(zero_elem), vty.clone()));
            }
        }
    }
    let entry = func.push_const(crate::ir::Const::Int { bits: iv_bits, value: 0 });
    let mut vec_entry_args = smallvec![entry];
    vec_entry_args.extend(acc_inits.iter().copied());
    func.blocks[preheader].term = Some(match alias_ok {
        Some(ok) => Terminator::CondBr {
            cond: ok,
            then_block: vec_header,
            else_block: scalar_header,
            then_args: vec_entry_args,
            else_args: init_args.clone(),
        },
        None => Terminator::Br {
            dest: vec_header,
            args: vec_entry_args,
        },
    });

    // Scalar clone of the original loop, entered with the original init
    // args (alias-check failure) or the vector loop's leftovers.
    let mut map: HashMap<Value, Value> = HashMap::new();
    for (old, new) in func.blocks[header].params.iter().zip(&scalar_params) {
        map.insert(*old, *new);
    }
    for &old in &original_latch.insts {
        let data = &func.insts[old];
        let kind = remap_inst(&data.kind, |v| map.get(&v).copied().unwrap_or(v));
        let old_result = data.result;
        let loc = data.loc;
        let inst = func.insts.push(InstData {
            block: scalar_latch,
            kind,
            result: None,
            loc,
        });
        let result = old_result.map(|old_result| {
            let ty = func.values[old_result].ty.clone();
            let result = func.values.push(ValueData { ty, def: Def::Inst(inst) });
            map.insert(old_result, result);
            result
        });
        func.insts[inst].result = result;
        func.blocks[scalar_latch].insts.push(inst);
    }
    let backs = match &original_latch.term {
        Some(Terminator::Br { args, .. }) => args.clone(),
        _ => unreachable!("counted loop latch jumps back"),
    };
    let new_backs: SmallVec<[Value; 4]> = backs.iter().map(|v| map.get(v).copied().unwrap_or(*v)).collect();
    func.blocks[scalar_latch].term = Some(Terminator::Br {
        dest: scalar_header,
        args: new_backs,
    });
    {
        // Snapshot the header insts before emitting (Emit borrows func).
        let header_data: Vec<(InstKind, Option<Value>, Option<Ty>)> = header_insts
            .iter()
            .map(|&old| {
                let data = &func.insts[old];
                let kind = remap_inst(&data.kind, |v| map.get(&v).copied().unwrap_or(v));
                let ty = data.result.map(|r| func.values[r].ty.clone());
                (kind, data.result, ty)
            })
            .collect();
        let mut sh = Emit { func, block: scalar_header };
        // Re-emit the header insts in order: the test becomes the
        // clone's, and any pure exit-edge insts beside it recompute
        // from the mapped params just as the originals did.
        let mut cond = None;
        for (&old, (kind, old_result, ty)) in header_insts.iter().zip(header_data) {
            if old == cond_inst {
                let new_cond = sh.push(
                    InstKind::Icmp {
                        pred: raw_pred,
                        lhs: scalar_iv,
                        rhs: bound,
                    },
                    Ty::Bool,
                );
                if let Some(r) = old_result {
                    map.insert(r, new_cond);
                }
                cond = Some(new_cond);
                continue;
            }
            let Some(r) = old_result else { continue };
            let new_val = sh.push(kind, ty.expect("header inst has a result"));
            map.insert(r, new_val);
        }
        let cond = cond.expect("header test cloned");
        let mapped: SmallVec<[Value; 4]> = exit_args.iter().map(|v| map.get(v).copied().unwrap_or(*v)).collect();
        let term = if cond_continues {
            Terminator::CondBr {
                cond,
                then_block: scalar_latch,
                else_block: exit,
                then_args: SmallVec::new(),
                else_args: mapped,
            }
        } else {
            Terminator::CondBr {
                cond,
                then_block: exit,
                else_block: scalar_latch,
                then_args: mapped,
                else_args: SmallVec::new(),
            }
        };
        sh.func.blocks[scalar_header].term = Some(term);
    }

    // Uses outside the loop now see the clone's values.
    func.remap_operands(&map);
    for block in [header, latch] {
        func.blocks[block].insts.clear();
        func.blocks[block].term = Some(Terminator::Unreachable);
    }
}

/// The stores' and loads' access list indexed the way `alias_pairs`
/// refers to it.
fn pair_access<'a>(stores: &'a [(Access, Value)], loads: &'a [Access], index: usize) -> &'a Access {
    if index < stores.len() { &stores[index].0 } else { &loads[index - stores.len()] }
}

/// Range in bytes one access covers over the whole trip: one element
/// for invariant loads, the full sweep for unit-stride accesses.
fn range(pre: &mut Emit, nn64: Value, access: &Access) -> Value {
    if access.invariant {
        pre.iconst(64, access.elem_size as i128)
    } else {
        let bytes = pre.iconst(64, access.elem_size as i128);
        pre.push(InstKind::Mul(nn64, bytes), Ty::int(64))
    }
}

/// Emission-base address plus the access's constant offset, in
/// 64-bit address arithmetic. Symbolic bases are used as-is; classic
/// roots go through the preheader `ptrtoint` table.
fn base_addr(pre: &mut Emit, root_ints: &HashMap<Value, Value>, access: &Access) -> Value {
    let base = match access.root_int {
        Some(v) => Some(v),
        None => root_ints.get(&access.root).copied(),
    };
    let off_v = pre.iconst(64, access.abs_off as i128);
    match base {
        Some(int) => pre.push(InstKind::Add(int, off_v), Ty::int(64)),
        None => off_v,
    }
}

fn plus(pre: &mut Emit, base: Value, delta: Value) -> Value {
    pre.push(InstKind::Add(base, delta), Ty::int(64))
}

/// Emission of one scalar value's vector form, memoized in `vectors`.
/// The int vector type for `lanes` lanes of `elem`: the canonical
/// 128-bit shape when it fills a register, else the prism shape
/// (`<2 x i32>` for an i32 induction variable under f64 lanes --
/// its values only feed `SItoF`, never memory).
fn int_vec_ty(elem: Ty, lanes: u32) -> Ty {
    let bits = match &elem {
        Ty::Int { bits } => *bits,
        _ => unreachable!("int vector element"),
    };
    if bits * lanes == 128 {
        Ty::vector(elem, lanes)
    } else {
        Ty::vector_shape(elem, lanes)
    }
}

/// Rescale a byte sweep between element sizes (both powers of
/// two): subtree loads at a narrower element type sweep fewer
/// bytes per iteration.
/// Unsigned magic for division by `d >= 2` of values below 2^31
/// (the absolute value of an i32): the smallest shift `s` with
/// `M = ceil(2^(32+s)/d) < 2^32` and error term
/// `e = M*d - 2^(32+s) < 2^(s+1)`, which makes
/// `(u * M) >> (32+s) == u / d` exact on that range. Verified
/// exhaustively over the range for representative divisors.
fn unsigned_magic_abs(d: u32) -> (u32, u32) {
    debug_assert!(d >= 2);
    for s in 0..64u32 {
        let num: u128 = 1u128 << (32 + s);
        let m = (num + d as u128 - 1) / d as u128;
        if m >= (1u128 << 32) {
            continue;
        }
        let e = m * d as u128 - num;
        if e < (1u128 << (s + 1)) {
            return (m as u32, s);
        }
    }
    unreachable!("unsigned magic exists for every d >= 2")
}

/// Signed i32 division/remainder by a positive constant in
/// `<4 x i32>`: `|x|` by unsigned multiply-by-reciprocal
/// (pmuludq on the even/odd dword halves, shifted, packed back),
/// then the sign correction `(q ^ mask) - mask` with
/// `mask = x >> 31`. Remainder: `x - q*d`. Exact for every i32
/// input (the unsigned magic is proven on `u <= 2^31`).
fn emit_div_const(vb: &mut Emit, varg: Value, divisor: u32, signed: bool, remainder: bool, vty: Ty) -> Value {
    use crate::ir::PackedIntOp;
    let splat32 = |vb: &mut Emit, c: i128| {
        let cst = vb.iconst(32, c);
        vb.push(InstKind::Splat(cst), vty.clone())
    };
    if divisor == 1 {
        return if remainder { splat32(vb, 0) } else { varg };
    }
    if !signed {
        return emit_udiv_const(vb, varg, divisor, remainder, vty);
    }
    let (magic, shift) = unsigned_magic_abs(divisor);
    let sh31 = splat32(vb, 31);
    let mask = vb.push(InstKind::AShr(varg, sh31), vty.clone());
    let ax = {
        let x = vb.push(InstKind::Xor(varg, mask), vty.clone());
        vb.push(InstKind::Sub(x, mask), vty.clone())
    };
    let magic_splat = splat32(vb, magic as i128);
    let swapped = vb.push(
        InstKind::PackedInt { op: PackedIntOp::Shuf { mode: crate::ir::PackedShufMode::D }, lhs: ax, rhs: None, imm: 0xB1 },
        vty.clone(),
    );
    let wide_ty = Ty::vector(Ty::int(64), 2);
    let prod_even = vb.push(
        InstKind::PackedInt { op: PackedIntOp::MulLoDq, lhs: ax, rhs: Some(magic_splat), imm: 0 },
        wide_ty.clone(),
    );
    let prod_odd = vb.push(
        InstKind::PackedInt { op: PackedIntOp::MulLoDq, lhs: swapped, rhs: Some(magic_splat), imm: 0 },
        wide_ty.clone(),
    );
    let sh_splat = {
        let cst = vb.iconst(64, (32 + shift) as i128);
        vb.push(InstKind::Splat(cst), wide_ty.clone())
    };
    let q_even = vb.push(InstKind::LShr(prod_even, sh_splat), wide_ty.clone());
    let q_odd = vb.push(InstKind::LShr(prod_odd, sh_splat), wide_ty.clone());
    // Quotient lanes are < 2^31, so each i64 lane's high dword is
    // zero: viewing both halves as <4 x i32> and interleaving the
    // low dwords packs [q0, q1, q2, q3].
    let ev = vb.push(InstKind::Bitcast(q_even), vty.clone());
    let od = vb.push(InstKind::Bitcast(q_odd), vty.clone());
    let qu = vb.push(
        InstKind::ShuffleVector { lhs: ev, rhs: od, lanes: smallvec![0, 4, 2, 6] },
        vty.clone(),
    );
    let q = {
        let x = vb.push(InstKind::Xor(qu, mask), vty.clone());
        vb.push(InstKind::Sub(x, mask), vty.clone())
    };
    if remainder {
        let dsplat = splat32(vb, divisor as i128);
        let dq = vb.push(InstKind::Mul(q, dsplat), vty.clone());
        vb.push(InstKind::Sub(varg, dq), vty)
    } else {
        q
    }
}

/// Unsigned i32 division/remainder by a constant in `<4 x i32>`:
/// `q = (x + ((x*e) >> 32)) >> shift` (see `unsigned_magic`), with
/// the 32x32 products taken through `pmuludq` on the even/odd
/// dword halves like the signed form. Remainder: `x - q*d`.
fn emit_udiv_const(vb: &mut Emit, varg: Value, divisor: u32, remainder: bool, vty: Ty) -> Value {
    use crate::ir::PackedIntOp;
    let splat32 = |vb: &mut Emit, c: i128| {
        let cst = vb.iconst(32, c);
        vb.push(InstKind::Splat(cst), vty.clone())
    };
    if divisor.is_power_of_two() {
        let sh = splat32(vb, divisor.trailing_zeros() as i128);
        let q = vb.push(InstKind::LShr(varg, sh), vty.clone());
        return if remainder {
            let dsplat = splat32(vb, divisor as i128);
            let dq = vb.push(InstKind::Mul(q, dsplat), vty.clone());
            vb.push(InstKind::Sub(varg, dq), vty)
        } else {
            q
        };
    }
    // Non-power-of-two divisors always have a magic with
    // `0 < e < 2^32` (see `unsigned_magic`).
    let (e, shift) = super::unsigned_magic(divisor as u128, 32).expect("unsigned magic exists for every non-power-of-two divisor");
    let magic_splat = splat32(vb, e as i128);
    let swapped = vb.push(
        InstKind::PackedInt { op: PackedIntOp::Shuf { mode: crate::ir::PackedShufMode::D }, lhs: varg, rhs: None, imm: 0xB1 },
        vty.clone(),
    );
    let wide_ty = Ty::vector(Ty::int(64), 2);
    let prod_even = vb.push(
        InstKind::PackedInt { op: PackedIntOp::MulLoDq, lhs: varg, rhs: Some(magic_splat), imm: 0 },
        wide_ty.clone(),
    );
    let prod_odd = vb.push(
        InstKind::PackedInt { op: PackedIntOp::MulLoDq, lhs: swapped, rhs: Some(magic_splat), imm: 0 },
        wide_ty.clone(),
    );
    let sh32 = {
        let cst = vb.iconst(64, 32);
        vb.push(InstKind::Splat(cst), wide_ty.clone())
    };
    let hi_even = vb.push(InstKind::LShr(prod_even, sh32), wide_ty.clone());
    let hi_odd = vb.push(InstKind::LShr(prod_odd, sh32), wide_ty.clone());
    // The final add can carry out of u32 (`x + hi` for x near 2^32),
    // so it runs in i64 lanes: zero-extend the dividend's even/odd
    // dword pairs (pmovzxdq reads the low qword, hence the 0xB9
    // shuffle pairing the odd lanes first), add, shift, and pack
    // the low dwords back.
    let zext = |vb: &mut Emit, v: Value| {
        vb.push(
            InstKind::Sse41 {
                op: crate::ir::Sse41Op::PmovExt { signed: false, src_bits: 32, dst_bits: 64 },
                lhs: v,
                rhs: None,
                aux: None,
                imm: 0,
            },
            wide_ty.clone(),
        )
    };
    let odd_pair = vb.push(
        InstKind::PackedInt { op: PackedIntOp::Shuf { mode: crate::ir::PackedShufMode::D }, lhs: varg, rhs: None, imm: 0xDD },
        vty.clone(),
    );
    // The pmuludq products pair lanes [0,2] and [1,3], so the
    // zero-extensions pair the same way (pmovzxdq reads the low
    // qword: dwords [0,2] via imm 0x88, [1,3] via 0xDD).
    let even_pair = vb.push(
        InstKind::PackedInt { op: PackedIntOp::Shuf { mode: crate::ir::PackedShufMode::D }, lhs: varg, rhs: None, imm: 0x88 },
        vty.clone(),
    );
    let z_even = zext(vb, even_pair);
    let z_odd = zext(vb, odd_pair);
    let t_even = vb.push(InstKind::Add(z_even, hi_even), wide_ty.clone());
    let t_odd = vb.push(InstKind::Add(z_odd, hi_odd), wide_ty.clone());
    let sh_splat = {
        let cst = vb.iconst(64, shift as i128);
        vb.push(InstKind::Splat(cst), wide_ty.clone())
    };
    let q_even = vb.push(InstKind::LShr(t_even, sh_splat), wide_ty.clone());
    let q_odd = vb.push(InstKind::LShr(t_odd, sh_splat.clone()), wide_ty.clone());
    let ev = vb.push(InstKind::Bitcast(q_even), vty.clone());
    let od = vb.push(InstKind::Bitcast(q_odd), vty.clone());
    let q = vb.push(
        InstKind::ShuffleVector { lhs: ev, rhs: od, lanes: smallvec![0, 4, 2, 6] },
        vty.clone(),
    );
    if remainder {
        let dsplat = splat32(vb, divisor as i128);
        let dq = vb.push(InstKind::Mul(q, dsplat), vty.clone());
        vb.push(InstKind::Sub(varg, dq), vty)
    } else {
        q
    }
}

fn scale_swept(vb: &mut Emit, swept: Value, from_size: u64, to_size: u64) -> Value {
    if from_size == to_size {
        return swept;
    }
    let (shift, left) = if from_size > to_size {
        ((from_size / to_size).trailing_zeros(), false)
    } else {
        ((to_size / from_size).trailing_zeros(), true)
    };
    let c = vb.iconst(64, shift as i128);
    vb.push(
        if left { InstKind::Shl(swept, c) } else { InstKind::LShr(swept, c) },
        Ty::int(64),
    )
}

/// Scalar context for building induction-variable vectors: the
/// vector loop counter, the element index's starting value, and
/// the loop's lane/copy geometry.
struct IvCtx {
    vec_i: Value,
    start: Value,
    lanes: u32,
    copies: u64,
    iv_bits: u32,
    /// Lane-offset vector for `<lanes x iv_ty>`, computed once in
    /// the preheader when any tree uses the induction variable.
    offsets: Option<Value>,
    /// Whether the `SItoF` split (a reassociation) is permitted.
    fp_reassociate: bool,
}

fn emit_tree(
    vb: &mut Emit,
    value: Value,
    trees: &HashMap<Value, VNode>,
    loads: &[Access],
    elem: Ty,
    vty: Ty,
    root_ints: &HashMap<Value, Value>,
    swept: Value,
    vectors: &mut HashMap<Value, Value>,
    iv_ctx: &IvCtx,
    copy: u64,
    int_vectors: &mut HashMap<Value, Value>,
) -> Value {
    if let Some(built) = vectors.get(&value) {
        if vb.func.values[*built].ty == vty {
            return *built;
        }
    }
    let vector = match trees.get(&value) {
        Some(VNode::VLoad(index)) => {
            let addr = sweep_addr(vb, root_ints, &loads[*index], swept, elem.clone());
            vb.push(InstKind::Load { addr, flags: MemFlags::plain() }, vty.clone())
        }
        Some(VNode::ILoad(index)) => {
            let access = &loads[*index];
            let base = base_addr(vb, root_ints, access);
            let addr = vb.push(InstKind::IntToPtr(base), Ty::ptr(elem.clone()));
            let scalar = vb.push(InstKind::Load { addr, flags: MemFlags::plain() }, elem.clone());
            vb.push(InstKind::Splat(scalar), vty.clone())
        }
        Some(VNode::Op(op, a, b)) => {
            let va = emit_tree(vb, *a, trees, loads, elem.clone(), vty.clone(), root_ints, swept, vectors, iv_ctx, copy, int_vectors);
            let vbb = emit_tree(vb, *b, trees, loads, elem.clone(), vty.clone(), root_ints, swept, vectors, iv_ctx, copy, int_vectors);
            vb.push(op.kind(va, vbb), vty.clone())
        }
        Some(VNode::Cmp(pred, a, b)) => {
            let a_ty = vb.func.values[*a].ty.clone();
            let sub_swept = scale_swept(vb, swept, elem.size_bytes(), a_ty.size_bytes());
            let sub_vty = int_vec_ty(a_ty.clone(), iv_ctx.lanes);
            let va = emit_tree(vb, *a, trees, loads, a_ty.clone(), sub_vty.clone(), root_ints, sub_swept, vectors, iv_ctx, copy, int_vectors);
            let vb2 = emit_tree(vb, *b, trees, loads, a_ty, sub_vty, root_ints, sub_swept, vectors, iv_ctx, copy, int_vectors);
            let bool_vty = Ty::Vector {
                elem: Box::new(Ty::Bool),
                lanes: iv_ctx.lanes,
            };
            vb.push(
                InstKind::Icmp {
                    pred: *pred,
                    lhs: va,
                    rhs: vb2,
                },
                bool_vty,
            )
        }
        Some(VNode::Select(cond, a, b)) => {
            let vc = emit_tree(vb, *cond, trees, loads, elem.clone(), vty.clone(), root_ints, swept, vectors, iv_ctx, copy, int_vectors);
            let va = emit_tree(vb, *a, trees, loads, elem.clone(), vty.clone(), root_ints, swept, vectors, iv_ctx, copy, int_vectors);
            let vb2 = emit_tree(vb, *b, trees, loads, elem.clone(), vty.clone(), root_ints, swept, vectors, iv_ctx, copy, int_vectors);
            vb.push(
                InstKind::Select {
                    cond: vc,
                    then_val: va,
                    else_val: vb2,
                },
                vty.clone(),
            )
        }
        Some(VNode::Widen { src, kind }) => {
            let inner_ty = vb.func.values[*src].ty.clone();
            let sub_swept = scale_swept(vb, swept, elem.size_bytes(), inner_ty.size_bytes());
            let inner_vty = int_vec_ty(inner_ty.clone(), iv_ctx.lanes);
            let inner = emit_tree(vb, *src, trees, loads, inner_ty, inner_vty, root_ints, sub_swept, vectors, iv_ctx, copy, int_vectors);
            vb.push(
                match kind {
                    Widen::Sext => InstKind::Sext(inner),
                    Widen::Zext => InstKind::Zext(inner),
                },
                vty.clone(),
            )
        }
        Some(VNode::DivConst { src, divisor, signed, remainder }) => {
            let varg = emit_tree(vb, *src, trees, loads, elem.clone(), vty.clone(), root_ints, swept, vectors, iv_ctx, copy, int_vectors);
            emit_div_const(vb, varg, *divisor, *signed, *remainder, vty.clone())
        }
        Some(VNode::IV) => emit_tree_int(vb, value, trees, vty.clone(), iv_ctx, copy, int_vectors),
        Some(VNode::Sitof(src)) => {
            // `SItoF(iv + inv)` as `SItoF(iv) + SItoF(inv)`: one
            // vector convert instead of two, and the invariant
            // converts once scalar-wise. Like the float reductions
            // the split is gated to -O3/-ffast-math, it can
            // differ in the last ulp for indices past 2^53.
            let split = match &vb.func.values[*src].def {
                Def::Inst(inst) => match &vb.func.insts[*inst].kind {
                    InstKind::Add(a, b) => Some((ElemOp::FAdd, *a, *b)),
                    InstKind::Sub(a, b) => Some((ElemOp::FSub, *a, *b)),
                    _ => None,
                },
                _ => None,
            };
            let split = split.filter(|(_, a, b)| {
                if !iv_ctx.fp_reassociate {
                    return false;
                }
                let a_is_iv = matches!(trees.get(a), Some(VNode::IV));
                let b_is_iv = matches!(trees.get(b), Some(VNode::IV));
                (a_is_iv && !trees.contains_key(b)) || (b_is_iv && !trees.contains_key(a))
            });
            match split {
                Some((fop, a, b)) => {
                    let (iv_side, inv_side, flipped) = if matches!(trees.get(&a), Some(VNode::IV)) {
                        (a, b, false)
                    } else {
                        (b, a, true)
                    };
                    let int_elem = vb.func.values[iv_side].ty.clone();
                    let int_vty = int_vec_ty(int_elem, iv_ctx.lanes);
                    let iv_vec = emit_tree_int(vb, iv_side, trees, int_vty, iv_ctx, copy, int_vectors);
                    let f_iv = vb.push(InstKind::SItoF(iv_vec), vty.clone());
                    let inv_scalar = vb.push(InstKind::SItoF(inv_side), elem.clone());
                    let inv_vec = vb.push(InstKind::Splat(inv_scalar), vty.clone());
                    if flipped {
                        vb.push(fop.kind(inv_vec, f_iv), vty.clone())
                    } else {
                        vb.push(fop.kind(f_iv, inv_vec), vty.clone())
                    }
                }
                None => {
                    let int_elem = vb.func.values[*src].ty.clone();
                    let int_vty = int_vec_ty(int_elem, iv_ctx.lanes);
                    let iv_vec = emit_tree_int(vb, *src, trees, int_vty, iv_ctx, copy, int_vectors);
                    vb.push(InstKind::SItoF(iv_vec), vty.clone())
                }
            }
        }
        // Invariants and constants broadcast directly.
        None => vb.push(InstKind::Splat(value), vty.clone()),
        Some(_) => unreachable!("int-tree node in float tree"),
    };
    vectors.insert(value, vector);
    vector
}

/// Emission of one induction-derived integer value's vector form.
fn emit_tree_int(vb: &mut Emit, value: Value, trees: &HashMap<Value, VNode>, int_vty: Ty, iv_ctx: &IvCtx, copy: u64, int_vectors: &mut HashMap<Value, Value>) -> Value {
    if let Some(built) = int_vectors.get(&value) {
        return *built;
    }
    let vector = match trees.get(&value) {
        Some(VNode::IV) => {
            let iv_ty = Ty::int(iv_ctx.iv_bits);
            let step = vb.iconst(iv_ctx.iv_bits, (iv_ctx.lanes as u64 * iv_ctx.copies) as i128);
            let scaled = vb.push(InstKind::Mul(iv_ctx.vec_i, step), iv_ty.clone());
            let mut base = vb.push(InstKind::Add(iv_ctx.start, scaled), iv_ty.clone());
            if copy > 0 {
                let off = vb.iconst(iv_ctx.iv_bits, (copy * iv_ctx.lanes as u64) as i128);
                base = vb.push(InstKind::Add(base, off), iv_ty);
            }
            let splat = vb.push(InstKind::Splat(base), int_vty.clone());
            let offs = match iv_ctx.offsets {
                Some(o) if int_vty == int_vec_ty(Ty::int(iv_ctx.iv_bits), iv_ctx.lanes) => o,
                _ => lane_offsets(vb, &int_vty, iv_ctx.lanes),
            };
            vb.push(InstKind::Add(splat, offs), int_vty.clone())
        }
        Some(VNode::IOp(op, a, b)) => {
            let va = emit_tree_int(vb, *a, trees, int_vty.clone(), iv_ctx, copy, int_vectors);
            let vbb = emit_tree_int(vb, *b, trees, int_vty.clone(), iv_ctx, copy, int_vectors);
            vb.push(op.kind(va, vbb), int_vty.clone())
        }
        // Invariants and constants broadcast directly.
        None => vb.push(InstKind::Splat(value), int_vty.clone()),
        Some(_) => unreachable!("float-tree node in int tree"),
    };
    int_vectors.insert(value, vector);
    vector
}

/// The `[0, 1, ..., lanes)` constant vector, built by shuffling
/// splats (the only lane-constant forms the backend materializes).
fn lane_offsets(vb: &mut Emit, int_vty: &Ty, lanes: u32) -> Value {
    let Ty::Vector { elem, .. } = int_vty else { unreachable!("int vector type") };
    let bits = match **elem {
        Ty::Int { bits } => bits,
        _ => unreachable!("int vector element"),
    };
    let splat = |vb: &mut Emit, v: i128| {
        let c = vb.iconst(bits, v);
        vb.push(InstKind::Splat(c), int_vty.clone())
    };
    match lanes {
        2 => {
            let s0 = splat(vb, 0);
            let s1 = splat(vb, 1);
            vb.push(
                InstKind::ShuffleVector {
                    lhs: s0,
                    rhs: s1,
                    lanes: smallvec![0, 2],
                },
                int_vty.clone(),
            )
        }
        4 => {
            let s0 = splat(vb, 0);
            let s1 = splat(vb, 1);
            let s2 = splat(vb, 2);
            let s3 = splat(vb, 3);
            // Indices past lane 3 read the second operand: pair
            // each splat's lane 0 into the low positions.
            let lo = vb.push(
                InstKind::ShuffleVector {
                    lhs: s0,
                    rhs: s1,
                    lanes: smallvec![0, 4, 0, 4],
                },
                int_vty.clone(),
            );
            let hi = vb.push(
                InstKind::ShuffleVector {
                    lhs: s2,
                    rhs: s3,
                    lanes: smallvec![0, 4, 0, 4],
                },
                int_vty.clone(),
            );
            vb.push(
                InstKind::ShuffleVector {
                    lhs: lo,
                    rhs: hi,
                    lanes: smallvec![0, 1, 4, 5],
                },
                int_vty.clone(),
            )
        }
        _ => unreachable!("lane offsets only for 2/4 lanes"),
    }
}

/// The per-vector-iteration address of a unit-stride access:
/// `inttoptr(root + base_off + vec_i * lanes * elem_size)`.
fn sweep_addr(vb: &mut Emit, root_ints: &HashMap<Value, Value>, access: &Access, swept: Value, elem: Ty) -> Value {
    let base = base_addr(vb, root_ints, access);
    let total = plus(vb, base, swept);
    vb.push(InstKind::IntToPtr(total), Ty::ptr(elem))
}

#[cfg(test)]
mod tests;
