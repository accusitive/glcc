//! Promote scalar stack slots to SSA values.

use crate::ir::{Block, Def, Function, Inst, InstKind, Terminator, Value, ValueData};
use crate::pass::FunctionPass;
use crate::ty::Ty;

use super::memory::escaping_addresses_with;
use super::{collapse_chains, reverse_postorder, undef_value, DomInfo};

/// Promote scalar stack slots to SSA values across the whole CFG.
///
/// Lowering spills every parameter and local into an entry-block
/// `Alloca`, so even trivial functions are memory-bound. A slot is
/// promotable when it is a single scalar whose address never escapes
/// (`escaping_addresses`), is never touched by a volatile access, and
/// is only accessed from reachable blocks. Promotion is full SSA:
///
/// - dominance frontiers of the store blocks place phis (block
///   parameters) at every merge that sees several definitions;
/// - a dominator-tree walk renames loads to the current definition,
///   feeds every store into the dataflow, passes each edge's value to
///   the successor phis, and removes the slot's loads, stores, and
///   alloca once nothing references the address.
///
/// A load reached before any store reads `undef` (C UB; the backend
/// materializes it as zero), matching LLVM's mem2reg.
///
/// The entry block stays phi-free: entry params map to the function
/// signature, so a slot that would need a phi there stays in memory.
/// `Switch` arms carry no branch arguments, so a phi at a switch
/// target (a Duff-style fallthrough case is both a switch arm and a
/// fallthrough successor) is fed by splitting that arm through a
/// trampoline block whose unconditional branch carries the arguments:
/// the rename walk fills them from the switch block's end state,
/// exactly as on any other edge.
///
/// Slots are promoted in one batch: liveness, edge plumbing, and the
/// renaming walk each sweep the CFG once for all slots instead of once
/// per slot (SQLite's big functions have enough locals for that
/// difference to dominate the pass).
#[derive(Default)]
pub struct Mem2Reg;

impl FunctionPass for Mem2Reg {
    fn name(&self) -> &'static str {
        "mem2reg"
    }

    fn run(&mut self, func: &mut Function) -> bool {
        promote_slots(func)
    }
}

/// A store through a promotable slot.
struct SlotStore {
    block: Block,
    inst: Inst,
}

/// Whether a slot's content can live in SSA form: scalars, and the
/// first-class vectors prism lowers (`float2`/`float3`/`float4` ride
/// block params like any scalar).
fn promotable_ty(ty: &Ty) -> bool {
    ty.is_scalar() || matches!(ty, Ty::Vector { .. })
}

/// A promotable slot and its access sites in instruction order.
struct SlotSites {
    alloca: Inst,
    addr: Value,
    pointee: Ty,
    loads: Vec<Inst>,
    stores: Vec<SlotStore>,
}

fn promote_slots(func: &mut Function) -> bool {
    // A `setjmp` call site can be re-entered by `longjmp` with the
    // registers of the first return: any slot written between the two
    // would read stale. Leave every slot in memory.
    if func.returns_twice {
        return false;
    }
    let resident = func.resident_mask();
    // Every alloca from lowering is promoted on the first run; later
    // pipeline turns only hold orphaned ones in the arena. Check before
    // the remaining scans so those turns stay cheap.
    if !func
        .insts
        .iter_enumerated()
        .any(|(id, inst)| resident[id.index()] && matches!(&inst.kind, InstKind::Alloca { pointee, count } if *count == 1 && promotable_ty(pointee)))
    {
        return false;
    }
    let escaped = escaping_addresses_with(func, &resident);
    let reachable = func.reachable_blocks();

    // Map each candidate address to a dense slot index, then collect the
    // access sites for those addresses in one arena sweep. Indexing the
    // whole value arena would cost far more memory than the handful of
    // scalar slots each function actually has.
    let mut slot_of_addr = vec![u32::MAX; func.values.len()];
    let mut candidates: Vec<SlotSites> = Vec::new();
    for (id, inst) in func.insts.iter_enumerated() {
        if !resident[id.index()] {
            continue;
        }
        let InstKind::Alloca { pointee, count } = &inst.kind else {
            continue;
        };
        if *count != 1 || !promotable_ty(pointee) {
            continue;
        }
        let Some(addr) = inst.result else { continue };
        if escaped[addr.index()] {
            continue;
        }
        slot_of_addr[addr.index()] = candidates.len() as u32;
        candidates.push(SlotSites {
            alloca: id,
            addr,
            pointee: pointee.clone(),
            loads: Vec::new(),
            stores: Vec::new(),
        });
    }
    if candidates.is_empty() {
        return false;
    }

    let mut site_lists: Vec<Vec<Inst>> = vec![Vec::new(); candidates.len()];
    for (id, inst) in func.insts.iter_enumerated() {
        if !resident[id.index()] {
            continue;
        }
        let addr = match &inst.kind {
            InstKind::Load { addr, .. } | InstKind::Store { addr, .. } => *addr,
            _ => continue,
        };
        let slot = slot_of_addr[addr.index()];
        if slot != u32::MAX {
            site_lists[slot as usize].push(id);
        }
    }

    let mut promotable: Vec<SlotSites> = Vec::new();
    let mut unused: Vec<Inst> = Vec::new();
    for (mut slot, sites) in candidates.into_iter().zip(site_lists) {
        let mut ok = true;
        for site in sites {
            let data = &func.insts[site];
            if !reachable[data.block.index()] {
                ok = false;
                break;
            }
            match &data.kind {
                InstKind::Load { flags, .. } if !flags.volatile => match data.result {
                    Some(result) if func.values[result].ty == slot.pointee => {
                        slot.loads.push(site);
                    }
                    _ => {
                        ok = false;
                        break;
                    }
                },
                InstKind::Store { flags, .. } if !flags.volatile => {
                    slot.stores.push(SlotStore { block: data.block, inst: site });
                }
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            continue;
        }
        if slot.loads.is_empty() && slot.stores.is_empty() {
            unused.push(slot.alloca);
        } else {
            promotable.push(slot);
        }
    }

    if promotable.is_empty() && unused.is_empty() {
        return false;
    }

    let mut replace: std::collections::HashMap<Value, Value> = std::collections::HashMap::new();
    let mut dead: Vec<bool> = vec![false; func.insts.len()];
    let mut changed = false;
    if !promotable.is_empty() {
        // Promote busy slots first: the order is otherwise arbitrary,
        // and hot slots first measured slightly better.
        promotable.sort_by_key(|slot| (std::cmp::Reverse(slot.loads.len() + slot.stores.len()), slot.alloca.index()));
        let mut slot_of_addr = vec![u32::MAX; func.values.len()];
        for (index, slot) in promotable.iter().enumerate() {
            slot_of_addr[slot.addr.index()] = index as u32;
        }
        let mut reachable = reachable;
        let mut dom = DomInfo::compute(func, &reachable);
        let mut sw_targets = switch_targets(func);
        if let Some(split) = switch_phi_targets(func, &dom, &sw_targets, &promotable, &slot_of_addr, &reachable)
            && split_switch_edges(func, &split)
        {
            // The trampolines are new blocks: dominance, reachability,
            // and the switch-target set all describe the old CFG.
            reachable = func.reachable_blocks();
            dom = DomInfo::compute(func, &reachable);
            sw_targets = switch_targets(func);
        }
        let mut undef_cache: Vec<(Ty, Value)> = Vec::new();
        changed |= promote_batch(
            func,
            &dom,
            &reachable,
            &sw_targets,
            &promotable,
            &mut slot_of_addr,
            &mut replace,
            &mut dead,
            &mut undef_cache,
        );
    }

    // Drop the promoted loads/stores before remapping operands: they are
    // about to disappear, so rewriting their operands is wasted work.
    for &alloca in &unused {
        dead[alloca.index()] = true;
        changed = true;
    }
    if changed {
        for block in func.blocks.iter_mut() {
            block.insts.retain(|inst| !dead[inst.index()]);
        }
    }
    if !replace.is_empty() {
        collapse_chains(&mut replace);
        func.remap_operands(&replace);
    }
    changed
}

/// Promote every slot in `slots` that can take phis, then rename all of
/// their accesses in a single dominator-tree walk. Returns whether any
/// slot was promoted.
fn promote_batch(
    func: &mut Function,
    dom: &DomInfo,
    reachable: &[bool],
    switch_targets: &std::collections::HashSet<Block>,
    slots: &[SlotSites],
    slot_of_addr: &mut [u32],
    replace: &mut std::collections::HashMap<Value, Value>,
    dead: &mut [bool],
    undef_cache: &mut Vec<(Ty, Value)>,
) -> bool {
    let preds = predecessor_blocks(func);
    let live_in = if slots.iter().any(|slot| !slot.stores.is_empty()) {
        slot_live_in_all(func, slot_of_addr, slots.len(), reachable, &preds)
    } else {
        BitMatrix::new(func.blocks.len(), slots.len())
    };

    let mut phi_blocks: Vec<Vec<Block>> = vec![Vec::new(); slots.len()];
    let mut accepted = vec![false; slots.len()];
    for (index, slot) in slots.iter().enumerate() {
        let mut store_blocks: Vec<Block> = slot.stores.iter().map(|store| store.block).collect();
        store_blocks.sort_by_key(|block| block.index());
        store_blocks.dedup();
        match place_phis(func, dom, &store_blocks, switch_targets, &live_in, index) {
            Some(blocks) => {
                phi_blocks[index] = blocks;
                accepted[index] = true;
            }
            None => slot_of_addr[slot.addr.index()] = u32::MAX,
        }
    }
    if !accepted.iter().any(|&slot| slot) {
        return false;
    }

    // Phi blocks in slot order, so the params (and the edge arguments
    // that feed them) line up by construction.
    let mut phis_at: Vec<Vec<u32>> = vec![Vec::new(); func.blocks.len()];
    for (index, blocks) in phi_blocks.iter().enumerate() {
        if !accepted[index] {
            continue;
        }
        for &block in blocks {
            phis_at[block.index()].push(index as u32);
        }
    }

    let mut phi_index: Vec<Vec<(u32, usize)>> = vec![Vec::new(); func.blocks.len()];
    for block_index in 0..func.blocks.len() {
        if phis_at[block_index].is_empty() {
            continue;
        }
        let block = Block::from_usize(block_index);
        let mut entries = Vec::with_capacity(phis_at[block_index].len());
        let mut placeholders = Vec::with_capacity(phis_at[block_index].len());
        for &slot_index in &phis_at[block_index] {
            let slot = &slots[slot_index as usize];
            let index = func.blocks[block].params.len();
            let param = func.values.push(ValueData {
                ty: slot.pointee.clone(),
                def: Def::Param(block, index as u32),
            });
            func.blocks[block].params.push(param);
            entries.push((slot_index, index));
            placeholders.push(undef_value(func, &slot.pointee, undef_cache));
        }
        extend_incoming_edges(func, block, &preds[block_index], &placeholders);
        phi_index[block_index] = entries;
    }

    let mut current: Vec<Value> = Vec::with_capacity(slots.len());
    for (index, slot) in slots.iter().enumerate() {
        current.push(if accepted[index] {
            undef_value(func, &slot.pointee, undef_cache)
        } else {
            slot.addr
        });
    }
    rename_slots(func, dom, &slot_of_addr, &phi_index, &mut current, replace);

    for (index, slot) in slots.iter().enumerate() {
        if !accepted[index] {
            continue;
        }
        for &load in &slot.loads {
            dead[load.index()] = true;
        }
        for store in &slot.stores {
            dead[store.inst.index()] = true;
        }
        dead[slot.alloca.index()] = true;
    }
    true
}

/// Cytron's iterated dominance frontier: a block that merges definitions
/// of the slot gets a phi only when the slot is live-in there.
fn phi_blocks(dom: &DomInfo, store_blocks: &[Block], live_in: &BitMatrix, slot: usize) -> Vec<Block> {
    let mut placed: std::collections::HashSet<Block> = std::collections::HashSet::new();
    let mut work: Vec<Block> = store_blocks.to_vec();
    let mut phis = Vec::new();
    while let Some(block) = work.pop() {
        for &frontier in &dom.df[block.index()] {
            if !placed.insert(frontier) || !live_in.get(frontier.index(), slot) {
                continue;
            }
            phis.push(frontier);
            work.push(frontier);
        }
    }
    phis
}

/// [`phi_blocks`], refusing sites a phi cannot be fed at: the entry
/// block (its params are the function signature) and any remaining
/// `Switch` target. The caller splits the splittable switch edges
/// before this runs, so a surviving switch target here had params
/// already or is the entry.
fn place_phis(
    func: &Function,
    dom: &DomInfo,
    store_blocks: &[Block],
    switch_targets: &std::collections::HashSet<Block>,
    live_in: &BitMatrix,
    slot: usize,
) -> Option<Vec<Block>> {
    let phis = phi_blocks(dom, store_blocks, live_in, slot);
    if phis.iter().any(|frontier| *frontier == func.entry || switch_targets.contains(frontier)) {
        return None;
    }
    Some(phis)
}

/// The switch targets that need a phi for some slot in `slots`:
/// iterated-dominance-frontier blocks, live-in for the slot, that a
/// `Switch` also targets. Only a multi-predecessor target can need a
/// phi, and only a parameterless one can be reached through a
/// trampoline (a target that already has params cannot be a switch
/// arm's destination in well-formed IR). `None` when no edge needs
/// splitting, so the common switch shape pays one predecessor sweep
/// and no liveness pass.
fn switch_phi_targets(
    func: &Function,
    dom: &DomInfo,
    switch_targets: &std::collections::HashSet<Block>,
    slots: &[SlotSites],
    slot_of_addr: &[u32],
    reachable: &[bool],
) -> Option<std::collections::HashSet<Block>> {
    if switch_targets.is_empty() || !slots.iter().any(|slot| !slot.stores.is_empty()) {
        return None;
    }
    let preds = predecessor_blocks(func);
    let candidates: std::collections::HashSet<Block> = switch_targets
        .iter()
        .copied()
        .filter(|target| *target != func.entry && func.blocks[*target].params.is_empty() && func.blocks[*target].lpad.is_none() && preds[target.index()].len() > 1)
        .collect();
    if candidates.is_empty() {
        return None;
    }
    let live_in = slot_live_in_all(func, slot_of_addr, slots.len(), reachable, &preds);
    let mut targets = std::collections::HashSet::new();
    for (index, slot) in slots.iter().enumerate() {
        if slot.stores.is_empty() {
            continue;
        }
        let mut store_blocks: Vec<Block> = slot.stores.iter().map(|store| store.block).collect();
        store_blocks.sort_by_key(|block| block.index());
        store_blocks.dedup();
        for phi in phi_blocks(dom, &store_blocks, &live_in, index) {
            if candidates.contains(&phi) {
                targets.insert(phi);
            }
        }
    }
    (!targets.is_empty()).then_some(targets)
}

/// Route every `Switch` arm into `targets` through a shared trampoline
/// block per (switch block, target) pair: the arm lands on a
/// parameterless block whose unconditional branch to the target
/// carries the phi arguments [`promote_batch`] appends. One trampoline
/// per pair serves duplicate case values aimed at the same target.
fn split_switch_edges(func: &mut Function, targets: &std::collections::HashSet<Block>) -> bool {
    fn trampoline(func: &mut Function, made: &mut std::collections::HashMap<(Block, Block), Block>, from: Block, target: Block) -> Block {
        if let Some(&block) = made.get(&(from, target)) {
            return block;
        }
        let block = func.push_block(vec![]);
        func.blocks[block].term = Some(Terminator::Br {
            dest: target,
            args: Default::default(),
        });
        made.insert((from, target), block);
        block
    }

    let mut made: std::collections::HashMap<(Block, Block), Block> = std::collections::HashMap::new();
    let mut changed = false;
    for index in 0..func.blocks.len() {
        let block = Block::from_usize(index);
        let Some(term) = func.blocks[block].term.clone() else {
            continue;
        };
        let Terminator::Switch { scrutinee, cases, default } = term else {
            continue;
        };
        let mut cases = cases;
        let mut default = default;
        let mut routed = false;
        for (_, dest) in cases.iter_mut() {
            if targets.contains(dest) {
                *dest = trampoline(func, &mut made, block, *dest);
                routed = true;
            }
        }
        if targets.contains(&default) {
            default = trampoline(func, &mut made, block, default);
            routed = true;
        }
        if routed {
            changed = true;
            func.blocks[block].term = Some(Terminator::Switch {
                scrutinee,
                cases,
                default,
            });
        }
    }
    changed
}

/// Liveness of every slot's value at block entries: true when a block can
/// load the slot before any store on a path from its entry. Pruned SSA
/// only needs a phi where the value is live-in, which keeps variables
/// whose lifetimes stay inside one loop iteration out of the loop header.
///
/// A backward dataflow over one bit per (block, slot) solves all slots at
/// once; the worklist propagates only to predecessors whose result can
/// actually change.
fn slot_live_in_all(func: &Function, slot_of_addr: &[u32], slot_count: usize, reachable: &[bool], preds: &[Vec<Block>]) -> BitMatrix {
    let blocks = func.blocks.len();
    let mut uses = BitMatrix::new(blocks, slot_count);
    let mut defs = BitMatrix::new(blocks, slot_count);
    for (block_index, block) in func.blocks.iter_enumerated() {
        for &inst in &block.insts {
            match &func.insts[inst].kind {
                InstKind::Load { addr, .. } => {
                    let slot = slot_of_addr[addr.index()];
                    if slot != u32::MAX && !defs.get(block_index.index(), slot as usize) {
                        uses.set(block_index.index(), slot as usize);
                    }
                }
                InstKind::Store { addr, .. } => {
                    let slot = slot_of_addr[addr.index()];
                    if slot != u32::MAX {
                        defs.set(block_index.index(), slot as usize);
                    }
                }
                _ => {}
            }
        }
    }

    let mut live_in = BitMatrix::new(blocks, slot_count);
    let words = live_in.words;
    let mut out = vec![0u64; words];
    let mut queued = vec![false; blocks];
    let mut work: Vec<Block> = reverse_postorder(func, reachable);
    for &block in &work {
        queued[block.index()] = true;
    }
    while let Some(block) = work.pop() {
        queued[block.index()] = false;
        out.fill(0);
        if let Some(term) = &func.blocks[block].term {
            for succ in term.successors() {
                if !reachable[succ.index()] {
                    continue;
                }
                let base = succ.index() * words;
                for (word, o) in live_in.data[base..base + words].iter().zip(out.iter_mut()) {
                    *o |= word;
                }
            }
        }
        let base = block.index() * words;
        let mut changed = false;
        for word in 0..words {
            let value = uses.data[base + word] | (out[word] & !defs.data[base + word]);
            if live_in.data[base + word] != value {
                live_in.data[base + word] = value;
                changed = true;
            }
        }
        if !changed {
            continue;
        }
        for &pred in &preds[block.index()] {
            if reachable[pred.index()] && !queued[pred.index()] {
                queued[pred.index()] = true;
                work.push(pred);
            }
        }
    }
    live_in
}

/// Dense rows of 64 slots. Liveness is a bit per (block, slot), so one
/// pass over the dataflow settles every slot instead of allocating a
/// fresh block-sized vector per slot.
struct BitMatrix {
    words: usize,
    data: Vec<u64>,
}

impl BitMatrix {
    fn new(rows: usize, cols: usize) -> BitMatrix {
        let words = cols.div_ceil(64);
        BitMatrix {
            words,
            data: vec![0; rows * words],
        }
    }

    fn get(&self, row: usize, col: usize) -> bool {
        (self.data[row * self.words + col / 64] >> (col % 64)) & 1 != 0
    }

    fn set(&mut self, row: usize, col: usize) {
        self.data[row * self.words + col / 64] |= 1 << (col % 64);
    }
}

/// Each block once per successor block (duplicate arms of one terminator
/// collapse), including unreachable predecessors so their edges keep
/// arity when phis append arguments.
fn predecessor_blocks(func: &Function) -> Vec<Vec<Block>> {
    let mut preds = vec![Vec::new(); func.blocks.len()];
    for (block, data) in func.blocks.iter_enumerated() {
        if let Some(term) = &data.term {
            for succ in term.successors() {
                let list = &mut preds[succ.index()];
                if !list.contains(&block) {
                    list.push(block);
                }
            }
        }
    }
    preds
}

/// Rename loads to the definition current on the dominator-tree walk and
/// record each store's value for the edges below it. One walk handles
/// every slot; `current` holds the value each slot's address contains at
/// the point being visited, and `undo` restores the previous values when
/// the walk leaves a block.
fn rename_slots(
    func: &mut Function,
    dom: &DomInfo,
    slot_of_addr: &[u32],
    phi_index: &[Vec<(u32, usize)>],
    current: &mut [Value],
    replace: &mut std::collections::HashMap<Value, Value>,
) {
    enum Frame {
        Enter(Block),
        Exit(usize),
    }
    let mut work = vec![Frame::Enter(func.entry)];
    let mut undo: Vec<(u32, Value)> = Vec::new();
    while let Some(frame) = work.pop() {
        match frame {
            Frame::Enter(block) => {
                let mark = undo.len();
                for &(slot, param) in &phi_index[block.index()] {
                    let value = func.blocks[block].params[param];
                    undo.push((slot, current[slot as usize]));
                    current[slot as usize] = value;
                }
                for i in 0..func.blocks[block].insts.len() {
                    let inst = func.blocks[block].insts[i];
                    match &func.insts[inst].kind {
                        InstKind::Load { addr, .. } => {
                            let slot = slot_of_addr[addr.index()];
                            if slot != u32::MAX {
                                let result = func.insts[inst].result.expect("candidate load has a result");
                                replace.insert(result, current[slot as usize]);
                            }
                        }
                        InstKind::Store { addr, val, .. } => {
                            let slot = slot_of_addr[addr.index()];
                            if slot != u32::MAX {
                                undo.push((slot, current[slot as usize]));
                                current[slot as usize] = *val;
                            }
                        }
                        _ => {}
                    }
                }
                set_successor_args(func, block, phi_index, current);
                work.push(Frame::Exit(mark));
                for &child in dom.children[block.index()].iter().rev() {
                    work.push(Frame::Enter(child));
                }
            }
            Frame::Exit(mark) => {
                while undo.len() > mark {
                    let (slot, value) = undo.pop().unwrap();
                    current[slot as usize] = value;
                }
            }
        }
    }
}

/// Overwrite the argument each edge out of `block` passes to a
/// successor phi. `extend_incoming_edges` put placeholders at the same
/// indices on every edge, so edges the walk cannot see (unreachable
/// predecessors) stay arity-correct.
fn set_successor_args(func: &mut Function, block: Block, phi_index: &[Vec<(u32, usize)>], current: &[Value]) {
    fn set(args: &mut [Value], dest: Block, phi_index: &[Vec<(u32, usize)>], current: &[Value]) {
        for &(slot, index) in &phi_index[dest.index()] {
            if let Some(arg) = args.get_mut(index) {
                *arg = current[slot as usize];
            }
        }
    }
    let Some(term) = func.blocks[block].term.as_mut() else {
        return;
    };
    match term {
        Terminator::Br { dest, args } => set(args, *dest, phi_index, current),
        Terminator::CondBr {
            then_block,
            then_args,
            else_block,
            else_args,
            ..
        } => {
            set(then_args, *then_block, phi_index, current);
            set(else_args, *else_block, phi_index, current);
        }
        Terminator::Invoke { normal, normal_args, .. } => set(normal_args, *normal, phi_index, current),
        Terminator::Resume { .. } | Terminator::Switch { .. } | Terminator::Return { .. } | Terminator::Unreachable => {}
    }
}

/// Append this block's phi placeholders to every predecessor edge, so
/// adding params keeps br/condbr arity. `place_phis` never picks a
/// `Switch` target, whose arms carry no args.
fn extend_incoming_edges(func: &mut Function, target: Block, preds: &[Block], placeholders: &[Value]) {
    for &pred in preds {
        let Some(term) = func.blocks[pred].term.as_mut() else {
            continue;
        };
        match term {
            Terminator::Br { dest, args } => {
                if *dest == target {
                    args.extend(placeholders.iter().copied());
                }
            }
            Terminator::Invoke { normal, normal_args, .. } => {
                if *normal == target {
                    normal_args.extend(placeholders.iter().copied());
                }
            }
            Terminator::Resume { .. } => {}
            Terminator::CondBr {
                then_block,
                then_args,
                else_block,
                else_args,
                ..
            } => {
                if *then_block == target {
                    then_args.extend(placeholders.iter().copied());
                }
                if *else_block == target {
                    else_args.extend(placeholders.iter().copied());
                }
            }
            Terminator::Switch { .. } | Terminator::Return { .. } | Terminator::Unreachable => {}
        }
    }
}

/// Blocks targeted by a `Switch` terminator: params there cannot be
/// fed (switch arms carry no arguments) and the backend rejects them.
fn switch_targets(func: &Function) -> std::collections::HashSet<Block> {
    let mut targets = std::collections::HashSet::new();
    for block in func.blocks.iter() {
        if let Some(Terminator::Switch { cases, default, .. }) = &block.term {
            targets.insert(*default);
            for (_, dest) in cases {
                targets.insert(*dest);
            }
        }
    }
    targets
}
