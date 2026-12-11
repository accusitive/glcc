//! Scalarize SSA aggregate values: rewrite `ExtractValue` reads to
//! the `InsertValue` sources that produced the field, and split
//! aggregate block parameters into one parameter per field when
//! every predecessor edge supplies each field from a known value.
//!
//! Backends lower aggregate values through memory slots, so an
//! insert/extract pair that survives to selection costs a store and
//! a load (plus full-slot copies for the surrounding inserts), even
//! when every field flows in registers in the IR. Aggregates that
//! escape (calls, returns, stores) keep their memory form; their
//! inserts simply stay live.

use std::collections::HashMap;

use crate::ir::{Block, Def, Function, InstKind, Terminator, Value, ValueData};
use crate::pass::FunctionPass;
use crate::ty::Ty;

/// One field's supply state.
#[derive(Clone, Copy, PartialEq)]
enum Supply {
    /// Not computed yet (fixpoint top).
    Unknown,
    /// Every definition reaching here supplies this value.
    Known(Value),
    /// Definitions disagree (or the value is opaque): never rewrite.
    Mixed,
}

fn meet(a: Supply, b: Supply) -> Supply {
    match (a, b) {
        (Supply::Unknown, x) | (x, Supply::Unknown) => x,
        (Supply::Known(x), Supply::Known(y)) if x == y => Supply::Known(x),
        _ => Supply::Mixed,
    }
}

fn field_count(func: &Function, v: Value) -> Option<usize> {
    match &func.values[v].ty {
        Ty::Struct { fields, .. } if fields.len() <= 32 => Some(fields.len()),
        _ => None,
    }
}

/// Incoming edge arguments per block index, one entry per predecessor
/// edge; `None` for an edge that carries no arguments (a switch arm
/// or an unwind edge).
type Preds = HashMap<usize, Vec<Option<Vec<Value>>>>;

fn predecessors(func: &Function) -> Preds {
    let mut preds: Preds = HashMap::new();
    for block in &func.blocks {
        let Some(term) = &block.term else { continue };
        let mut edges: Vec<(usize, Option<&[Value]>)> = Vec::new();
        match term {
            Terminator::Br { dest, args } => edges.push((dest.index(), Some(args))),
            Terminator::CondBr { then_block, then_args, else_block, else_args, .. } => {
                edges.push((then_block.index(), Some(then_args)));
                edges.push((else_block.index(), Some(else_args)));
            }
            Terminator::Invoke { normal, normal_args, unwind, .. } => {
                edges.push((normal.index(), Some(normal_args)));
                edges.push((unwind.index(), None));
            }
            Terminator::Switch { cases, default, .. } => {
                for (_, dest) in cases {
                    edges.push((dest.index(), None));
                }
                edges.push((default.index(), None));
            }
            _ => {}
        }
        for (dest, args) in edges {
            preds.entry(dest).or_default().push(args.map(|a| a.to_vec()));
        }
    }
    preds
}

/// Field supplies for every struct-typed value, by fixpoint: inserts
/// overlay their base, block params meet their predecessor supplies.
fn compute_supplies(func: &Function, preds: &Preds) -> HashMap<Value, Vec<Supply>> {
    let mut supplies: HashMap<Value, Vec<Supply>> = HashMap::new();
    for vi in 0..func.values.len() {
        let v = Value::from_usize(vi);
        if let Some(n) = field_count(func, v) {
            supplies.insert(v, vec![Supply::Unknown; n]);
        }
    }
    let base = |supplies: &HashMap<Value, Vec<Supply>>, v: Value| -> Vec<Supply> {
        supplies.get(&v).cloned().unwrap_or_else(|| vec![Supply::Mixed; field_count(func, v).unwrap_or(0)])
    };
    loop {
        let mut changed = false;
        for (bi, block) in func.blocks.iter().enumerate() {
            let Some(incoming) = preds.get(&bi) else { continue };
            for (pi, param) in block.params.iter().enumerate() {
                let Some(n) = supplies.get(param).map(|c| c.len()) else { continue };
                let mut next = vec![Supply::Unknown; n];
                let mut any = false;
                for pred in incoming {
                    any = true;
                    let cand = match pred {
                        Some(args) => match args.get(pi) {
                            Some(arg) => base(&supplies, *arg),
                            None => vec![Supply::Mixed; n],
                        },
                        None => vec![Supply::Mixed; n],
                    };
                    for i in 0..n {
                        next[i] = meet(next[i], cand.get(i).copied().unwrap_or(Supply::Mixed));
                    }
                }
                if any {
                    let cur = supplies.get_mut(param).expect("checked above");
                    if *cur != next {
                        *cur = next;
                        changed = true;
                    }
                }
            }
        }
        for inst in func.insts.iter() {
            let Some(result) = inst.result else { continue };
            if !supplies.contains_key(&result) {
                continue;
            }
            let next = match &inst.kind {
                InstKind::InsertValue { agg, elem, index } => {
                    let n = supplies[&result].len();
                    let mut fields = base(&supplies, *agg);
                    if fields.len() != n {
                        fields = vec![Supply::Mixed; n];
                    }
                    if (*index as usize) < n {
                        fields[*index as usize] = Supply::Known(*elem);
                    }
                    fields
                }
                _ => vec![Supply::Mixed; supplies[&result].len()],
            };
            let cur = supplies.get_mut(&result).expect("checked above");
            if *cur != next {
                *cur = next;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    supplies
}

/// Rewrites aggregate field reads to their supplying values.
#[derive(Default)]
pub struct ScalarizeAggregates;

impl FunctionPass for ScalarizeAggregates {
    fn name(&self) -> &'static str {
        "scalarize-aggregates"
    }

    fn run(&mut self, func: &mut Function) -> bool {
        let mut any_changed = false;
        // Split aggregate block params whose fields every predecessor
        // supplies known values for; one split per round, since the
        // supplies (and param indices) shift under a split.
        for _ in 0..64 {
            let preds = predecessors(func);
            let supplies = compute_supplies(func, &preds);
            if !split_one_param(func, &preds, &supplies) {
                break;
            }
            any_changed = true;
        }
        // Redirect reads of known-field aggregates.
        let preds = predecessors(func);
        let supplies = compute_supplies(func, &preds);
        let mut redirect: HashMap<Value, Value> = HashMap::new();
        for inst in func.insts.iter() {
            let (InstKind::ExtractValue { agg, index }, Some(result)) = (&inst.kind, inst.result) else {
                continue;
            };
            let Some(fields) = supplies.get(agg) else { continue };
            if let Some(Supply::Known(src)) = fields.get(*index as usize) {
                if func.values[*src].ty == func.values[result].ty && *src != result {
                    redirect.insert(result, *src);
                }
            }
        }
        if !redirect.is_empty() {
            any_changed = true;
            super::collapse_chains(&mut redirect);
            func.remap_operands(&redirect);
        }
        any_changed
    }
}

/// If some non-entry block has a struct param whose every field is
/// supplied by a known value on every predecessor edge, split it
/// into per-field params and redirect its extracts. Returns whether
/// a split happened.
fn split_one_param(func: &mut Function, preds: &Preds, supplies: &HashMap<Value, Vec<Supply>>) -> bool {
    for (bi, block) in func.blocks.iter().enumerate() {
        if bi == func.entry.index() {
            continue;
        }
        let Some(incoming) = preds.get(&bi) else { continue };
        if incoming.is_empty() {
            continue;
        }
        for (pi, &param) in block.params.iter().enumerate() {
            let Ty::Struct { fields, .. } = &func.values[param].ty else { continue };
            let fields = fields.clone();
            if fields.len() > 32 || fields.is_empty() {
                continue;
            }
            // The old param may feed nothing but extracts and the
            // incoming edges: any other use (an insert base, a store,
            // a call argument) would dangle once the param is gone.
            let mut only_extracts = true;
            for inst in func.insts.iter() {
                let is_extract_source = matches!(&inst.kind, InstKind::ExtractValue { agg, .. } if *agg == param);
                if is_extract_source {
                    continue;
                }
                let mut found = false;
                inst.kind.for_each_operand(&mut |o| found |= o == param);
                if found {
                    only_extracts = false;
                    break;
                }
            }
            if only_extracts {
                for block in func.blocks.iter() {
                    // Terminator uses other than this block's incoming
                    // edge slot at `pi` also dangle.
                    let Some(term) = &block.term else { continue };
                    let mut check = |args: &[Value], dest: Block| {
                        if dest.index() == bi {
                            for (ai, a) in args.iter().enumerate() {
                                if *a == param && ai != pi {
                                    only_extracts = false;
                                }
                            }
                        } else if args.iter().any(|a| *a == param) {
                            only_extracts = false;
                        }
                    };
                    match term {
                        Terminator::Br { dest, args } => check(args, *dest),
                        Terminator::CondBr { then_block, then_args, else_block, else_args, .. } => {
                            check(then_args, *then_block);
                            check(else_args, *else_block);
                        }
                        Terminator::Invoke { normal, normal_args, .. } => check(normal_args, *normal),
                        Terminator::Return { val: Some(v), .. } | Terminator::Resume { exn: v, .. } => {
                            if *v == param {
                                only_extracts = false;
                            }
                        }
                        _ => {}
                    }
                    if !only_extracts {
                        break;
                    }
                }
            }
            if !only_extracts {
                continue;
            }
            // Every predecessor must supply every field knownly.
            let mut per_pred: Vec<Vec<Value>> = Vec::with_capacity(incoming.len());
            let mut ok = true;
            for pred in incoming {
                let Some(args) = pred else {
                    ok = false;
                    break;
                };
                let Some(arg) = args.get(pi) else {
                    ok = false;
                    break;
                };
                let Some(sup) = supplies.get(arg) else {
                    ok = false;
                    break;
                };
                let mut row = Vec::with_capacity(fields.len());
                for s in sup.iter().take(fields.len()) {
                    match s {
                        Supply::Known(v) => row.push(*v),
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok || row.len() != fields.len() {
                    ok = false;
                    break;
                }
                per_pred.push(row);
            }
            if !ok {
                continue;
            }
            split_param(func, Block::from_usize(bi), pi, param, &fields, &per_pred);
            return true;
        }
    }
    false
}

/// Replaces the struct param at `pi` in `block` with one param per
/// field, splices the per-edge field values into predecessor edge
/// arguments, and redirects extracts of the old param.
fn split_param(func: &mut Function, block: Block, pi: usize, _param: Value, fields: &[Ty], per_pred: &[Vec<Value>]) {
    let n = fields.len();
    let old_params: Vec<Value> = func.blocks[block].params.clone();
    // New field params take the old param's slot; later params shift.
    let mut new_params: Vec<Value> = Vec::with_capacity(old_params.len() + n - 1);
    new_params.extend_from_slice(&old_params[..pi]);
    let mut field_params: Vec<Value> = Vec::with_capacity(n);
    for (i, fty) in fields.iter().enumerate() {
        let v = func.values.push(ValueData {
            ty: fty.clone(),
            def: Def::Param(block, (pi + i) as u32),
        });
        field_params.push(v);
        new_params.push(v);
    }
    new_params.extend_from_slice(&old_params[pi + 1..]);
    func.blocks[block].params = new_params;
    // Renumber the block's param definitions after the splice point.
    for (i, p) in func.blocks[block].params.iter().enumerate() {
        func.values[*p].def = Def::Param(block, i as u32);
    }
    // Splice per-edge field values into predecessor arguments.
    let mut rows = per_pred.iter();
    for pred_block in func.blocks.iter_mut() {
        let Some(term) = &mut pred_block.term else { continue };
        let mut splice = |dest: Block, args: &mut smallvec::SmallVec<[Value; 4]>| {
            if dest == block && args.len() > pi {
                if let Some(row) = rows.next() {
                    let mut new_args: Vec<Value> = args[..pi].to_vec();
                    new_args.extend(row.iter().copied());
                    new_args.extend_from_slice(&args[pi + 1..]);
                    *args = new_args.into_iter().collect();
                }
            }
        };
        match term {
            Terminator::Br { dest, args } => splice(*dest, args),
            Terminator::CondBr { then_block, then_args, else_block, else_args, .. } => {
                splice(*then_block, then_args);
                splice(*else_block, else_args);
            }
            Terminator::Invoke { normal, normal_args, .. } => splice(*normal, normal_args),
            _ => {}
        }
    }
    // Redirect extracts of the old param to the field params.
    let _ = _param;
    let old = old_params[pi];
    let mut redirect: HashMap<Value, Value> = HashMap::new();
    for inst in func.insts.iter() {
        let (InstKind::ExtractValue { agg, index }, Some(result)) = (&inst.kind, inst.result) else {
            continue;
        };
        if *agg == old {
            if let Some(fp) = field_params.get(*index as usize) {
                redirect.insert(result, *fp);
            }
        }
    }
    if !redirect.is_empty() {
        super::collapse_chains(&mut redirect);
        func.remap_operands(&redirect);
    }
}
