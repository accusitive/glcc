//! Constant folding at `-O0` that preserves slot homes.
//!
//! The optimized pipeline folds as a side effect of promoting every
//! slot (`Mem2Reg`/`SROA`), which at `-O0` would destroy the
//! frame-slot homes DWARF variables point at. This pass is the
//! `-O0`-only substitute for the foldings codegen correctness
//! forces: asm input operands whose constraint can take an
//! immediate (`i`/`n`) are evaluated backwards through pure
//! arithmetic and loads from non-escaping slots (relocatable
//! pointer operands get the same treatment for their offset
//! terms), and branches/switches on such loads fold to their one
//! reachable successor. Stores and slots themselves are left in
//! place, so variable homes and stepping are unchanged; loads on
//! folded chains simply stop feeding the folded use.
//!
//! It also retires blocks orphaned by folding a branch on a
//! constant (the kernel's `switch (sizeof …)` asm arms): such
//! blocks are unreachable, so clearing them cannot change execution,
//! and leaving them behind would make the backend lower asm it can
//! prove dead but not encode.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};

use crate::ir::{Block, Const, Def, Function, Inst, InstKind, Terminator, Value};
use crate::pass::FunctionPass;

use super::memory::{MemoryObject, address_info};
use super::{DomInfo, eval_icmp, fold_ashr_bits, fold_div_bits, fold_int2_bits, fold_neg_bits, fold_not_bits, fold_shift_bits, int_ty_bits, mask, wrap};

#[derive(Default)]
pub struct O0Fold;

struct SlotStore {
    stored: Value,
    block: Block,
    inst: Inst,
    /// Inline-asm blocks naming this slot (typically as an output
    /// buffer): writes through them count, but a load positioned
    /// before every such block still reads `stored`.
    asm_uses: Vec<(Block, Inst)>,
}

struct Ctx<'a> {
    func: &'a Function,
    dom: &'a DomInfo,
    reachable: &'a [bool],
    slots: HashMap<Value, Vec<SlotStore>>,
    /// Predecessor edges per block, with the branch-condition
    /// assumption each edge carries (see `build_preds`).
    preds: Vec<Vec<(Block, Option<(Value, i128)>)>>,
    /// Remaining evaluation steps. Backstop only: the predecessor
    /// walks below fan out over shared subgraphs, so without the
    /// memo tables (and this cap) a long diamond chain evaluates
    /// the same slot exponentially many times.
    budget: Cell<u64>,
    /// `eval_with` results by (value, assumptions). A cached `None`
    /// computed under a visiting-set cut is conservative, and a
    /// cached `Some` is a genuine derivation under the keyed
    /// assumptions, so results are safe to reuse across walks.
    cache: RefCell<HashMap<(Value, Vec<(Value, i128)>), Option<(u32, i128)>>>,
    /// `slot_at_block_end` results by (block, slot, load bits,
    /// assumptions); same soundness argument as `cache`.
    slot_cache: RefCell<HashMap<(Block, Value, Option<u32>, Vec<(Value, i128)>), Option<(u32, i128)>>>,
}

/// Total `eval`/`slot_at_block_end`/`materialize` steps one pass run
/// may take. Legitimate folds need orders of magnitude less; the cap
/// only bounds adversarial shapes.
const EVAL_BUDGET: u64 = 1_000_000;

fn assumptions_key(assumptions: &HashMap<Value, i128>) -> Vec<(Value, i128)> {
    let mut key: Vec<(Value, i128)> = assumptions.iter().map(|(k, v)| (*k, *v)).collect();
    key.sort_unstable();
    key
}

impl FunctionPass for O0Fold {
    fn name(&self) -> &'static str {
        "o0-fold"
    }

    fn run(&mut self, func: &mut Function) -> bool {
        if func.blocks.is_empty() {
            return false;
        }
        let reachable = func.reachable_blocks();
        let dom = DomInfo::compute(func, &reachable);
        let slots = single_store_slots(func, &reachable);
        let preds = build_preds(func, &reachable);
        let ctx = Ctx {
            func,
            dom: &dom,
            reachable: &reachable,
            slots,
            preds,
            budget: Cell::new(EVAL_BUDGET),
            cache: RefCell::new(HashMap::new()),
            slot_cache: RefCell::new(HashMap::new()),
        };

        let mut edits: Vec<(Inst, usize, Const)> = Vec::new();
        let mut sym_edits: HashMap<Value, (u32, i128)> = HashMap::new();
        let mut sym_value_edits: HashMap<Value, Value> = HashMap::new();
        for (idx, block) in func.blocks.iter().enumerate() {
            if !reachable[idx] {
                continue;
            }
            for &inst in &block.insts {
                let InstKind::InlineAsm { block: asm } = &func.insts[inst].kind else {
                    continue;
                };
                for (i, operand) in asm.operands.iter().enumerate().skip(asm.outputs as usize) {
                    if !allows_immediate(&operand.constraint) {
                        continue;
                    }
                    if let Some(bits) = int_ty_bits(&operand.ty) {
                        if let Some((_, value)) = ctx.eval(operand.value, 0, &mut HashSet::new()) {
                            edits.push((inst, i, Const::Int { bits, value: wrap(bits, value) }));
                        }
                    } else {
                        // Relocatable immediate (`&global.field`): the
                        // planner accepts `symbol + constant`, so fold
                        // the offset terms the same way.
                        let mut operand_edits: HashMap<Value, (u32, i128)> = HashMap::new();
                        let mut operand_value_edits: HashMap<Value, Value> = HashMap::new();
                        if ctx.materialize(operand.value, 0, &mut operand_edits, &mut operand_value_edits) {
                            sym_edits.extend(operand_edits);
                            sym_value_edits.extend(operand_value_edits);
                        }
                    }
                }
            }
        }
        // Branches on values this pass can evaluate through slots
        // fold the same way `ConstFold` folds branches on plain
        // constants; the orphaned arms are retired below.
        let mut term_edits: Vec<(Block, Terminator)> = Vec::new();
        for (idx, block) in func.blocks.iter().enumerate() {
            if !reachable[idx] {
                continue;
            }
            let here = Block::from_usize(idx);
            let folded = match &block.term {
                Some(Terminator::CondBr {
                    cond,
                    then_block,
                    then_args,
                    else_block,
                    else_args,
                    ..
                }) => match ctx.eval(*cond, 0, &mut HashSet::new()) {
                    Some((_, 0)) => Some(Terminator::Br {
                        dest: *else_block,
                        args: else_args.clone(),
                    }),
                    Some(_) => Some(Terminator::Br {
                        dest: *then_block,
                        args: then_args.clone(),
                    }),
                    None => None,
                },
                Some(Terminator::Switch { scrutinee, cases, default }) => match ctx.eval(*scrutinee, 0, &mut HashSet::new()) {
                    Some((bits, value)) => {
                        let m = mask(bits);
                        let v = (value as u128) & m;
                        let dest = cases.iter().find(|(k, _)| (*k as u128) & m == v).map(|(_, b)| *b).unwrap_or(*default);
                        Some(Terminator::Br {
                            dest,
                            args: Default::default(),
                        })
                    }
                    None => None,
                },
                _ => None,
            };
            if let Some(term) = folded {
                term_edits.push((here, term));
            }
        }

        let mut changed = !edits.is_empty();
        for (inst, operand_idx, c) in edits {
            let value = func.push_const(c);
            let InstKind::InlineAsm { block: asm } = &mut func.insts[inst].kind else {
                unreachable!()
            };
            asm.operands[operand_idx].value = value;
        }
        for (old, (bits, value)) in sym_edits {
            if matches!(func.values[old].def, Def::Const(_)) {
                continue;
            }
            let replacement = func.push_const(Const::Int { bits, value: wrap(bits, value) });
            func.replace_uses(old, replacement);
            changed = true;
        }
        for (old, new) in sym_value_edits {
            if old != new {
                func.replace_uses(old, new);
                changed = true;
            }
        }
        for (block, term) in term_edits {
            func.blocks[block].term = Some(term);
            changed = true;
        }

        let reachable = func.reachable_blocks();
        for (idx, live) in reachable.iter().enumerate() {
            if *live {
                continue;
            }
            let block = Block::from_usize(idx);
            let cleared = func.blocks[block].insts.is_empty() && matches!(func.blocks[block].term, Some(Terminator::Unreachable));
            if !cleared {
                func.blocks[block].insts.clear();
                func.blocks[block].term = Some(Terminator::Unreachable);
                changed = true;
            }
        }
        changed
    }
}

/// Whether the raw constraint text can take an immediate operand.
/// Outputs never fold (their value is an address), so callers only
/// ask about inputs.
fn allows_immediate(constraint: &str) -> bool {
    let letters: String = constraint.trim_start_matches(['=', '+', '&', '!']).chars().filter(|c| c.is_ascii_alphabetic()).collect();
    letters.contains('i') || letters.contains('n')
}

/// Slots never written through any site but plain stores: a load
/// reads a store's value once that store dominates it (and every
/// store agrees, for the multi-store case in `eval_load`).
fn single_store_slots(func: &Function, reachable: &[bool]) -> HashMap<Value, Vec<SlotStore>> {
    let mut stores: HashMap<Value, Vec<SlotStore>> = HashMap::new();
    let mut asm_uses: HashMap<Value, Vec<(Block, Inst)>> = HashMap::new();
    let mut dirty: HashSet<Value> = HashSet::new();
    let slot_of = |func: &Function, addr: Value| -> Option<Value> {
        match address_info(func, addr) {
            Some(info) if info.offset == Some(0) => match info.object {
                MemoryObject::Stack(slot) => Some(slot),
                _ => None,
            },
            _ => None,
        }
    };
    for (idx, block) in func.blocks.iter().enumerate() {
        if !reachable[idx] {
            continue;
        }
        let here = Block::from_usize(idx);
        for &inst in &block.insts {
            match &func.insts[inst].kind {
                InstKind::Store { addr, val, flags } => {
                    if let Some(slot) = slot_of(func, *addr) {
                        if flags.volatile {
                            dirty.insert(slot);
                        } else {
                            stores.entry(slot).or_default().push(SlotStore {
                                stored: *val,
                                block: here,
                                inst,
                                asm_uses: Vec::new(),
                            });
                        }
                    }
                }
                InstKind::AtomicStore { addr, .. }
                | InstKind::AtomicCas { addr, .. }
                | InstKind::AtomicRmw { addr, .. }
                | InstKind::Memcpy { dst: addr, .. }
                | InstKind::Memset { dst: addr, .. } => {
                    if let Some(slot) = slot_of(func, *addr) {
                        dirty.insert(slot);
                    }
                }
                InstKind::InlineAsm { block: asm } => {
                    for operand in &asm.operands {
                        if let Some(slot) = slot_of(func, operand.value) {
                            asm_uses.entry(slot).or_default().push((here, inst));
                        }
                    }
                }
                _ => {}
            }
        }
    }
    stores.retain(|slot, list| !list.is_empty() && !dirty.contains(slot));
    let local = locally_used_slots(func, reachable, &stores.keys().copied().collect::<HashSet<_>>());
    stores.retain(|slot, _| local.contains(slot));
    for (slot, uses) in asm_uses {
        if let Some(list) = stores.get_mut(&slot) {
            for store in list.iter_mut() {
                store.asm_uses = uses.clone();
            }
        }
    }
    stores
}

/// The candidate slots whose every use is a load/store address or
/// an inline-asm operand in a reachable block: their values never
/// escape to a call, a store, or any other untracked use. One scan
/// marks every slot with an untracked use.
fn locally_used_slots(func: &Function, reachable: &[bool], candidates: &HashSet<Value>) -> HashSet<Value> {
    let mut local: HashSet<Value> = candidates.iter().copied().collect();
    let mut mark = |v: Value| {
        if candidates.contains(&v) {
            local.remove(&v);
        }
    };
    for (idx, block) in func.blocks.iter().enumerate() {
        if !reachable[idx] {
            continue;
        }
        if let Some(term) = &block.term {
            term.for_each_operand(&mut |v| mark(v));
        }
        for &inst in &block.insts {
            match &func.insts[inst].kind {
                // Load/store addresses and asm operands name the
                // slot directly; a store naming it as the stored
                // value escapes it like any other untracked use.
                InstKind::Load { .. } | InstKind::InlineAsm { .. } => {}
                InstKind::Store { val, .. } => mark(*val),
                kind => kind.for_each_operand(&mut |v| mark(v)),
            }
        }
    }
    local
}

/// Predecessor edges per block with the branch-condition
/// assumption each edge carries, when the terminator is a
/// conditional branch or a switch on a known case.
fn build_preds(func: &Function, reachable: &[bool]) -> Vec<Vec<(Block, Option<(Value, i128)>)>> {
    let mut preds: Vec<Vec<(Block, Option<(Value, i128)>)>> = vec![Vec::new(); func.blocks.len()];
    for (idx, pred) in func.blocks.iter().enumerate() {
        if !reachable[idx] {
            continue;
        }
        let here = Block::from_usize(idx);
        let Some(term) = &pred.term else {
            continue;
        };
        match term {
            Terminator::Br { dest, .. } => preds[dest.index()].push((here, None)),
            Terminator::CondBr {
                cond,
                then_block,
                else_block,
                ..
            } => {
                preds[then_block.index()].push((here, Some((*cond, 1))));
                preds[else_block.index()].push((here, Some((*cond, 0))));
            }
            Terminator::Switch { scrutinee, cases, default } => {
                for (key, dest) in cases {
                    preds[dest.index()].push((here, Some((*scrutinee, *key))));
                }
                preds[default.index()].push((here, None));
            }
            Terminator::Invoke { normal, .. } => preds[normal.index()].push((here, None)),
            _ => {}
        }
    }
    preds
}

impl Ctx<'_> {
    /// Integer value of `v` when it is provably the same on every
    /// path that can reach its uses here, else `None`.
    fn eval(&self, v: Value, depth: u32, visiting: &mut HashSet<Value>) -> Option<(u32, i128)> {
        self.eval_with(v, depth, visiting, &HashMap::new())
    }

    /// As `eval`, with branch conditions assumed along the path
    /// being evaluated (edge assumptions from `slot_at_block_end`).
    fn spend(&self) -> bool {
        let left = self.budget.get();
        if left == 0 {
            return false;
        }
        self.budget.set(left - 1);
        true
    }

    fn eval_with(&self, v: Value, depth: u32, visiting: &mut HashSet<Value>, assumptions: &HashMap<Value, i128>) -> Option<(u32, i128)> {
        if depth > 64 || !visiting.insert(v) {
            return None;
        }
        if !self.spend() {
            visiting.remove(&v);
            return None;
        }
        let key = (v, assumptions_key(assumptions));
        if let Some(hit) = self.cache.borrow().get(&key).copied() {
            visiting.remove(&v);
            return hit;
        }
        let out = match assumptions.get(&v) {
            Some(value) => int_ty_bits(&self.func.values[v].ty).map(|bits| (bits, *value)),
            None => self.eval_inner(v, depth, visiting, assumptions),
        };
        self.cache.borrow_mut().insert(key, out);
        visiting.remove(&v);
        out
    }

    fn eval_inner(&self, v: Value, depth: u32, visiting: &mut HashSet<Value>, assumptions: &HashMap<Value, i128>) -> Option<(u32, i128)> {
        let func = self.func;
        let result_ty = &func.values[v].ty;
        let bits = int_ty_bits(result_ty)?;
        let mut ev = |value: Value| self.eval_with(value, depth + 1, visiting, assumptions);
        match &func.values[v].def {
            Def::Const(Const::Int { bits, value }) => Some((*bits, *value)),
            Def::Param(block, index) => self.eval_block_param(*block, *index, &mut ev),
            Def::Inst(inst) => match &func.insts[*inst].kind {
                InstKind::Add(a, b) => fold2(bits, *a, *b, &mut ev, |x, y| x.wrapping_add(y)),
                InstKind::Sub(a, b) => fold2(bits, *a, *b, &mut ev, |x, y| x.wrapping_sub(y)),
                // Absorbing operands fold without the other side
                // (`flags & S_DAX` with `S_DAX == 0` in this config):
                // the operations are pure, so an unknown operand
                // cannot trap or observe anything.
                InstKind::Mul(a, b) => absorbing(bits, ev(*a), ev(*b), 0, |x, y| x.wrapping_mul(y)),
                InstKind::And(a, b) => absorbing(bits, ev(*a), ev(*b), 0, |x, y| x & y),
                InstKind::Or(a, b) => absorbing(bits, ev(*a), ev(*b), wrap(bits, -1), |x, y| x | y),
                InstKind::Xor(a, b) => fold2(bits, *a, *b, &mut ev, |x, y| x ^ y),
                InstKind::Neg(a) => {
                    let (_, x) = ev(*a)?;
                    fold_neg_bits(bits, x).and_then(int_value)
                }
                InstKind::Not(a) => {
                    let (_, x) = ev(*a)?;
                    fold_not_bits(bits, x).and_then(int_value)
                }
                InstKind::Shl(a, b) => fold_shift(bits, *a, *b, &mut ev, |x, s| x.wrapping_shl(s)),
                InstKind::LShr(a, b) => fold_shift(bits, *a, *b, &mut ev, |x, s| x.wrapping_shr(s)),
                InstKind::AShr(a, b) => {
                    let (_, x) = ev(*a)?;
                    let (_, y) = ev(*b)?;
                    fold_ashr_bits(bits, x, y).and_then(int_value)
                }
                InstKind::Udiv(a, b) => fold_div(bits, *a, *b, &mut ev, false, false),
                InstKind::Sdiv(a, b) => fold_div(bits, *a, *b, &mut ev, true, false),
                InstKind::Urem(a, b) => fold_div(bits, *a, *b, &mut ev, false, true),
                InstKind::Srem(a, b) => fold_div(bits, *a, *b, &mut ev, true, true),
                InstKind::Zext(a) => {
                    let (source_bits, x) = ev(*a)?;
                    Some((bits, wrap(bits, ((x as u128) & mask(source_bits)) as i128)))
                }
                InstKind::Sext(a) => {
                    let (_, x) = ev(*a)?;
                    Some((bits, wrap(bits, x)))
                }
                InstKind::Trunc(a) => {
                    let (_, x) = ev(*a)?;
                    Some((bits, wrap(bits, x)))
                }
                InstKind::Bitcast(a) => {
                    let (source_bits, x) = ev(*a)?;
                    (source_bits == bits).then(|| (bits, wrap(bits, x)))
                }
                InstKind::Icmp { pred, lhs, rhs } => {
                    let (lb, x) = ev(*lhs)?;
                    let (_, y) = ev(*rhs)?;
                    Some((1, i128::from(eval_icmp(*pred, lb, x, y))))
                }
                InstKind::Select { cond, then_val, else_val } => {
                    let (_, c) = ev(*cond)?;
                    let chosen = if c != 0 { *then_val } else { *else_val };
                    let (_, x) = ev(chosen)?;
                    Some((bits, wrap(bits, x)))
                }
                InstKind::Load { addr, flags } => self.eval_load(bits, *addr, flags.volatile, *inst, depth, visiting, assumptions),
                _ => None,
            },
            Def::Const(_) => None,
        }
    }

    fn eval_load(&self, bits: u32, addr: Value, volatile: bool, load: Inst, depth: u32, visiting: &mut HashSet<Value>, assumptions: &HashMap<Value, i128>) -> Option<(u32, i128)> {
        if volatile {
            return None;
        }
        let slot = self.slot_of_addr(addr)?;
        self.slot_stores(load, addr)?;
        let load_ty = self.func.values[self.func.insts[load].result?].ty.clone();
        let (_, x) = self.eval_slot_at_load(load, slot, &load_ty, depth, visiting, assumptions)?;
        Some((bits, wrap(bits, x)))
    }

    /// The constant a slot provably holds at `load` on every path:
    /// the last store before the load in its block, or — flowing
    /// backwards over predecessor edges, with each edge's branch
    /// condition assumed — the value every predecessor path ends
    /// with. This folds the `a && b` / `a || b` result-slot shape
    /// (`store r, 0; if (a) store r, b-result; load r` joined after
    /// a branch on `a`) that a dominator-only check cannot see.
    fn eval_slot_at_load(&self, load: Inst, slot: Value, load_ty: &crate::ty::Ty, depth: u32, visiting: &mut HashSet<Value>, assumptions: &HashMap<Value, i128>) -> Option<(u32, i128)> {
        let func = self.func;
        let load_block = func.insts[load].block;
        let insts = &func.blocks[load_block].insts;
        let loaded_at = insts.iter().position(|i| *i == load)?;
        for inst in insts[..loaded_at].iter().rev() {
            if let InstKind::Store { addr, val, .. } = &func.insts[*inst].kind
                && self.slot_of_addr(*addr) == Some(slot)
            {
                if int_ty_bits(&func.values[*val].ty) != int_ty_bits(load_ty) {
                    return None;
                }
                return self.eval_stored_agreeing(*val, load_block, depth, visiting, assumptions);
            }
        }
        let mut result: Option<(u32, i128)> = None;
        for &(pred, edge) in self.preds_of(load_block) {
            let mut extended = assumptions.clone();
            if let Some((cond, value)) = edge {
                extended.insert(cond, value);
            }
            let value = self.slot_at_block_end(pred, slot, load_ty, depth + 1, visiting, &mut HashSet::new(), &extended)?;
            match result {
                None => result = Some(value),
                Some(prev) if prev == value => {}
                Some(_) => return None,
            }
        }
        result
    }

    /// Evaluate a stored value whose definition may sit behind
    /// any of `block`'s incoming edges: it must agree under the
    /// branch assumption of every predecessor edge (the stored
    /// value in the `a && b` shape is the condition itself, known
    /// false on the arm that stores it).
    fn eval_stored_agreeing(&self, stored: Value, block: Block, depth: u32, visiting: &mut HashSet<Value>, assumptions: &HashMap<Value, i128>) -> Option<(u32, i128)> {
        let preds = self.preds_of(block);
        if preds.is_empty() {
            return self.eval_with(stored, depth + 1, visiting, assumptions);
        }
        let mut result: Option<(u32, i128)> = None;
        for &(_, edge) in preds {
            let mut extended = assumptions.clone();
            if let Some((cond, value)) = edge {
                extended.insert(cond, value);
            }
            let value = self.eval_with(stored, depth + 1, visiting, &extended)?;
            match result {
                None => result = Some(value),
                Some(prev) if prev == value => {}
                Some(_) => return None,
            }
        }
        result
    }

    fn slot_at_block_end(&self, block: Block, slot: Value, load_ty: &crate::ty::Ty, depth: u32, visiting: &mut HashSet<Value>, visiting_blocks: &mut HashSet<Block>, assumptions: &HashMap<Value, i128>) -> Option<(u32, i128)> {
        if depth > 64 || !visiting_blocks.insert(block) {
            return None;
        }
        if !self.spend() {
            visiting_blocks.remove(&block);
            return None;
        }
        let key = (block, slot, int_ty_bits(load_ty), assumptions_key(assumptions));
        if let Some(hit) = self.slot_cache.borrow().get(&key).copied() {
            visiting_blocks.remove(&block);
            return hit;
        }
        let result = self.slot_at_block_end_inner(block, slot, load_ty, depth, visiting, visiting_blocks, assumptions);
        self.slot_cache.borrow_mut().insert(key, result);
        visiting_blocks.remove(&block);
        result
    }

    fn slot_at_block_end_inner(&self, block: Block, slot: Value, load_ty: &crate::ty::Ty, depth: u32, visiting: &mut HashSet<Value>, visiting_blocks: &mut HashSet<Block>, assumptions: &HashMap<Value, i128>) -> Option<(u32, i128)> {
        let func = self.func;
        for inst in func.blocks[block].insts.iter().rev() {
            if let InstKind::Store { addr, val, .. } = &func.insts[*inst].kind
                && self.slot_of_addr(*addr) == Some(slot)
            {
                if int_ty_bits(&func.values[*val].ty) != int_ty_bits(load_ty) {
                    return None;
                }
                return self.eval_stored_agreeing(*val, block, depth, visiting, assumptions);
            }
        }
        if block == func.entry {
            return None;
        }
        let mut result: Option<(u32, i128)> = None;
        for &(pred, edge) in self.preds_of(block) {
            let mut extended = assumptions.clone();
            if let Some((cond, value)) = edge {
                extended.insert(cond, value);
            }
            let value = self.slot_at_block_end(pred, slot, load_ty, depth + 1, visiting, visiting_blocks, &extended)?;
            match result {
                None => result = Some(value),
                Some(prev) if prev == value => {}
                Some(_) => return None,
            }
        }
        result
    }

    fn preds_of(&self, block: Block) -> &[(Block, Option<(Value, i128)>)] {
        &self.preds[block.index()]
    }

    fn slot_of_addr(&self, addr: Value) -> Option<Value> {
        let info = address_info(self.func, addr)?;
        if info.offset != Some(0) {
            return None;
        }
        match info.object {
            MemoryObject::Stack(slot) => Some(slot),
            _ => None,
        }
    }

    /// The value a load provably reads: the one value every store
    /// to its slot stores, when one of those stores dominates it.
    fn dominating_store(&self, load: Inst, addr: Value) -> Option<Value> {
        let stores = self.slot_stores(load, addr)?;
        let stored = stores.first()?.stored;
        (stores.iter().all(|store| store.stored == stored) && stores.iter().any(|store| self.store_dominates(store, load))).then_some(stored)
    }

    fn slot_stores(&self, load: Inst, addr: Value) -> Option<&Vec<SlotStore>> {
        let info = address_info(self.func, addr)?;
        if info.offset != Some(0) {
            return None;
        }
        let MemoryObject::Stack(slot) = info.object else {
            return None;
        };
        let stores = self.slots.get(&slot)?;
        // An asm block naming the slot (as its output buffer, say)
        // overwrites it: only a load positioned before every such
        // block in its own block still reads a stored value.
        let load_block = self.func.insts[load].block;
        let loaded_at = self.func.blocks[load_block].insts.iter().position(|i| *i == load)?;
        for (asm_block, asm_inst) in &stores.first()?.asm_uses {
            if *asm_block != load_block || self.func.blocks[load_block].insts.iter().position(|i| i == asm_inst)? <= loaded_at {
                return None;
            }
        }
        Some(stores)
    }

    fn store_dominates(&self, store: &SlotStore, load: Inst) -> bool {
        let func = self.func;
        let load_block = func.insts[load].block;
        if store.block == load_block {
            let insts = &func.blocks[load_block].insts;
            matches!((insts.iter().position(|i| *i == store.inst), insts.iter().position(|i| *i == load)), (Some(s), Some(l)) if s < l)
        } else {
            self.dom.dominates(store.block, load_block, func.entry)
        }
    }

    /// Fold every plain-integer term of a symbol-plus-offset chain
    /// to a constant, mirroring the shapes the backends' immediate
    /// recognizers walk (`ptrtoint`/`inttoptr`/`bitcast` casts,
    /// `add`/`sub`/`mul`, geps with constant indices). Edits are
    /// collected, not applied, so a chain that turns out not to be
    /// relocatable leaves no half-rewritten terms behind.
    fn materialize(&self, v: Value, depth: u32, edits: &mut HashMap<Value, (u32, i128)>, value_edits: &mut HashMap<Value, Value>) -> bool {
        if depth > 64 || !self.spend() {
            return false;
        }
        if matches!(self.func.values[v].def, Def::Const(_)) {
            return true;
        }
        if let Some(value) = self.eval(v, depth, &mut HashSet::new()) {
            edits.insert(v, value);
            return true;
        }
        let Def::Inst(inst) = self.func.values[v].def else {
            return false;
        };
        match &self.func.insts[inst].kind {
            InstKind::PtrToInt(inner)
            | InstKind::IntToPtr(inner)
            | InstKind::Bitcast(inner)
            | InstKind::Sext(inner)
            | InstKind::Zext(inner)
            | InstKind::Trunc(inner) => self.materialize(*inner, depth + 1, edits, value_edits),
            InstKind::Add(a, b) | InstKind::Sub(a, b) | InstKind::Mul(a, b) => {
                self.materialize(*a, depth + 1, edits, value_edits) && self.materialize(*b, depth + 1, edits, value_edits)
            }
            InstKind::GlobalAddr { .. } | InstKind::FuncAddr { .. } | InstKind::ExternAddr { .. } => true,
            InstKind::GetElementPtr { base, indices } => {
                if !self.materialize(*base, depth + 1, edits, value_edits) {
                    return false;
                }
                for index in indices {
                    if let crate::ty::GepIndex::Index(value) = index
                        && !self.materialize(*value, depth + 1, edits, value_edits)
                    {
                        return false;
                    }
                }
                true
            }
            // A load from a single-store slot names its stored
            // value; substitute it so the chain above the load
            // becomes recognizably relocatable. The store itself
            // stays for the debugger.
            InstKind::Load { addr, flags } if !flags.volatile => {
                let Some(stored) = self.dominating_store(inst, *addr) else {
                    return false;
                };
                if self.func.values[stored].ty != self.func.values[v].ty || !self.materialize(stored, depth + 1, edits, value_edits) {
                    return false;
                }
                value_edits.insert(v, stored);
                true
            }
            _ => false,
        }
    }

    /// A block parameter is constant when every reachable
    /// predecessor edge supplies the same constant. Entry-block
    /// parameters are function arguments: never constant here.
    fn eval_block_param(&self, block: Block, index: u32, ev: &mut dyn FnMut(Value) -> Option<(u32, i128)>) -> Option<(u32, i128)> {
        let func = self.func;
        if block == func.entry {
            return None;
        }
        let mut result: Option<(u32, i128)> = None;
        for (idx, pred) in func.blocks.iter().enumerate() {
            if !self.reachable[idx] {
                continue;
            }
            let Some(term) = &pred.term else {
                continue;
            };
            let args: &[Value] = match term {
                Terminator::Br { dest, args } if *dest == block => args,
                Terminator::CondBr { then_block, then_args, .. } if *then_block == block => then_args,
                Terminator::CondBr { else_block, else_args, .. } if *else_block == block => else_args,
                Terminator::Invoke { normal, normal_args, .. } if *normal == block => normal_args,
                _ => continue,
            };
            let value = ev(*args.get(index as usize)?)?;
            match result {
                None => result = Some(value),
                Some(prev) if prev == value => {}
                Some(_) => return None,
            }
        }
        result
    }
}

fn int_value(c: Const) -> Option<(u32, i128)> {
    match c {
        Const::Int { bits, value } => Some((bits, value)),
        _ => None,
    }
}

/// Fold a binary op when both sides evaluate, or when either side
/// is the absorbing constant `absorb` (`0` for `mul`/`and`, all-ones
/// for `or`): the result is then `absorb` regardless of the other.
fn absorbing(bits: u32, x: Option<(u32, i128)>, y: Option<(u32, i128)>, absorb: i128, f: impl Fn(i128, i128) -> i128) -> Option<(u32, i128)> {
    match (x, y) {
        (Some((_, absorbed)), _) | (_, Some((_, absorbed))) if absorbed == absorb => Some((bits, absorb)),
        (Some((_, x)), Some((_, y))) => fold_int2_bits(bits, x, y, f).and_then(int_value),
        _ => None,
    }
}

fn fold2(bits: u32, a: Value, b: Value, ev: &mut dyn FnMut(Value) -> Option<(u32, i128)>, f: impl Fn(i128, i128) -> i128) -> Option<(u32, i128)> {
    let (_, x) = ev(a)?;
    let (_, y) = ev(b)?;
    fold_int2_bits(bits, x, y, f).and_then(int_value)
}

fn fold_shift(bits: u32, a: Value, b: Value, ev: &mut dyn FnMut(Value) -> Option<(u32, i128)>, f: impl Fn(u128, u32) -> u128) -> Option<(u32, i128)> {
    let (_, x) = ev(a)?;
    let (_, y) = ev(b)?;
    fold_shift_bits(bits, x as u128, y, f).and_then(int_value)
}

fn fold_div(bits: u32, a: Value, b: Value, ev: &mut dyn FnMut(Value) -> Option<(u32, i128)>, signed: bool, is_rem: bool) -> Option<(u32, i128)> {
    let (_, x) = ev(a)?;
    let (_, y) = ev(b)?;
    fold_div_bits(bits, x, y, signed, is_rem).and_then(int_value)
}
