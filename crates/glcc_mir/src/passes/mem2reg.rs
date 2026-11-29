//! Promote scalar stack slots to SSA values.

use crate::ir::{Block, Def, Function, Inst, InstKind, Terminator, Value};
use crate::pass::FunctionPass;
use crate::ty::Ty;

use super::{collapse_chains, escaping_addresses, undef_value, DomInfo};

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
/// The entry block and `Switch` targets stay phi-free: entry params
/// map to the function signature, and `Switch` carries no branch
/// arguments. A slot that would need a phi at one of those sites stays
/// in memory (a later `SimplifyCfg` usually removes the reason).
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
    let escaped = escaping_addresses(func);
    let reachable = func.reachable_blocks();

    // Index load/store sites by address once: the per-slot scan used
    // to be O(slots * insts).
    let mut sites: Vec<Vec<Inst>> = vec![Vec::new(); func.values.len()];
    for (id, inst) in func.insts.iter_enumerated() {
        if !resident[id.index()] {
            continue;
        }
        if let InstKind::Load { addr, .. } | InstKind::Store { addr, .. } = &inst.kind {
            sites[addr.index()].push(id);
        }
    }

    let mut promotable: Vec<SlotSites> = Vec::new();
    let mut unused: Vec<Inst> = Vec::new();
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
        let mut slot = SlotSites {
            alloca: id,
            addr,
            pointee: pointee.clone(),
            loads: Vec::new(),
            stores: Vec::new(),
        };
        let mut ok = true;
        for &site in &sites[addr.index()] {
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
            unused.push(id);
        } else {
            promotable.push(slot);
        }
    }

    if promotable.is_empty() && unused.is_empty() {
        return false;
    }

    let mut replace: std::collections::HashMap<Value, Value> = std::collections::HashMap::new();
    let mut dead: std::collections::HashSet<Inst> = std::collections::HashSet::new();
    let mut changed = false;
    if !promotable.is_empty() {
        // Promote busy slots first: the order is otherwise arbitrary,
        // and hot slots first measured slightly better.
        promotable.sort_by_key(|slot| (std::cmp::Reverse(slot.loads.len() + slot.stores.len()), slot.alloca.index()));
        let dom = DomInfo::compute(func, &reachable);
        let switch_targets = switch_targets(func);
        let mut undef_cache: Vec<(Ty, Value)> = Vec::new();
        for slot in &promotable {
            changed |= promote_slot(func, &dom, &switch_targets, slot, &mut replace, &mut dead, &mut undef_cache);
        }
    }

    if !replace.is_empty() {
        collapse_chains(&mut replace);
        func.remap_operands(&replace);
    }
    if !unused.is_empty() {
        dead.extend(unused.iter().copied());
        changed = true;
    }
    if !dead.is_empty() {
        for block in func.blocks.iter_mut() {
            block.insts.retain(|inst| !dead.contains(inst));
        }
    }
    changed
}

/// Promote one slot: place its phis, then rename its accesses.
fn promote_slot(
    func: &mut Function,
    dom: &DomInfo,
    switch_targets: &std::collections::HashSet<Block>,
    slot: &SlotSites,
    replace: &mut std::collections::HashMap<Value, Value>,
    dead: &mut std::collections::HashSet<Inst>,
    undef_cache: &mut Vec<(Ty, Value)>,
) -> bool {
    let mut store_blocks: Vec<Block> = slot.stores.iter().map(|store| store.block).collect();
    store_blocks.sort_by_key(|block| block.index());
    store_blocks.dedup();
    let Some(phi_blocks) = place_phis(func, dom, &store_blocks, switch_targets, slot) else {
        return false;
    };
    let undef = undef_value(func, &slot.pointee, undef_cache);
    let mut phi_index: std::collections::HashMap<Block, usize> = std::collections::HashMap::new();
    for &block in &phi_blocks {
        let index = func.blocks[block].params.len();
        let param = func.values.push(crate::ir::ValueData {
            ty: slot.pointee.clone(),
            def: Def::Param(block, index as u32),
        });
        func.blocks[block].params.push(param);
        phi_index.insert(block, index);
        extend_incoming_edges(func, block, undef);
    }

    rename_slot(func, dom, slot, &phi_index, undef, replace);
    for &load in &slot.loads {
        dead.insert(load);
    }
    for store in &slot.stores {
        dead.insert(store.inst);
    }
    dead.insert(slot.alloca);
    true
}

/// Cytron's iterated dominance frontier: a block that merges definitions
/// of the slot gets a phi only when the slot is live-in there. Returns
/// `None` when a phi would land somewhere unsupported (the entry block
/// or a `Switch` target), leaving the caller to keep the slot in memory.
fn place_phis(func: &Function, dom: &DomInfo, store_blocks: &[Block], switch_targets: &std::collections::HashSet<Block>, slot: &SlotSites) -> Option<Vec<Block>> {
    let live_in = slot_live_in(func, slot);
    let mut placed: std::collections::HashSet<Block> = std::collections::HashSet::new();
    let mut work: Vec<Block> = store_blocks.to_vec();
    let mut phis = Vec::new();
    while let Some(block) = work.pop() {
        for &frontier in &dom.df[block.index()] {
            if !placed.insert(frontier) || !live_in[frontier.index()] {
                continue;
            }
            if frontier == func.entry || switch_targets.contains(&frontier) {
                return None;
            }
            phis.push(frontier);
            work.push(frontier);
        }
    }
    Some(phis)
}

/// Liveness of one slot's value: true when a block can load the slot
/// before any store on a path from its entry. Pruned SSA only needs a
/// phi where the value is live-in, which keeps variables whose
/// lifetimes stay inside one loop iteration out of the loop header.
fn slot_live_in(func: &Function, slot: &SlotSites) -> Vec<bool> {
    let reachable = func.reachable_blocks();
    let mut live = vec![false; func.blocks.len()];
    let mut defines = vec![false; func.blocks.len()];
    for (index, block) in func.blocks.iter_enumerated() {
        if !reachable[index.index()] {
            continue;
        }
        let mut defined = false;
        for &inst in &block.insts {
            match &func.insts[inst].kind {
                InstKind::Load { addr, .. } if *addr == slot.addr => {
                    if !defined {
                        live[index.index()] = true;
                    }
                }
                InstKind::Store { addr, .. } if *addr == slot.addr => defined = true,
                _ => {}
            }
        }
        defines[index.index()] = defined;
    }
    let mut changed = true;
    while changed {
        changed = false;
        for (index, block) in func.blocks.iter_enumerated() {
            if !reachable[index.index()] || live[index.index()] || defines[index.index()] {
                continue;
            }
            let flows_out = block.term.as_ref().is_some_and(|term| term.successors().into_iter().any(|succ| live[succ.index()]));
            if flows_out {
                live[index.index()] = true;
                changed = true;
            }
        }
    }
    live
}

/// Rename loads to the definition current on the dominator-tree walk,
/// and record each store's value for the edges below it. The stack
/// starts at `undef` so every load has a value even if no store
/// reaches it.
fn rename_slot(
    func: &mut Function,
    dom: &DomInfo,
    slot: &SlotSites,
    phi_index: &std::collections::HashMap<Block, usize>,
    undef: Value,
    replace: &mut std::collections::HashMap<Value, Value>,
) {
    enum Frame {
        Enter(Block),
        Exit(usize),
    }
    let mut work = vec![Frame::Enter(func.entry)];
    let mut stack: Vec<Value> = vec![undef];
    while let Some(frame) = work.pop() {
        match frame {
            Frame::Enter(block) => {
                let mut pushed = 0;
                if let Some(&index) = phi_index.get(&block) {
                    stack.push(func.blocks[block].params[index]);
                    pushed += 1;
                }
                for i in 0..func.blocks[block].insts.len() {
                    let inst = func.blocks[block].insts[i];
                    match &func.insts[inst].kind {
                        InstKind::Load { addr, .. } if *addr == slot.addr => {
                            let result = func.insts[inst].result.expect("candidate load has a result");
                            replace.insert(result, *stack.last().unwrap());
                        }
                        InstKind::Store { addr, val, .. } if *addr == slot.addr => {
                            stack.push(*val);
                            pushed += 1;
                        }
                        _ => {}
                    }
                }
                let current = *stack.last().unwrap();
                set_successor_args(func, block, phi_index, current);
                work.push(Frame::Exit(pushed));
                for &child in dom.children[block.index()].iter().rev() {
                    work.push(Frame::Enter(child));
                }
            }
            Frame::Exit(pushed) => {
                for _ in 0..pushed {
                    stack.pop();
                }
            }
        }
    }
}

/// Overwrite the argument each edge out of `block` passes to a
/// successor phi. `extend_incoming_edges` put placeholders at the same
/// indices on every edge, so edges the walk cannot see (unreachable
/// predecessors) stay arity-correct.
fn set_successor_args(func: &mut Function, block: Block, phi_index: &std::collections::HashMap<Block, usize>, value: Value) {
    let Some(term) = func.blocks[block].term.as_mut() else {
        return;
    };
    match term {
        Terminator::Br { dest, args } => {
            if let Some(&index) = phi_index.get(dest)
                && let Some(arg) = args.get_mut(index) {
                    *arg = value;
                }
        }
        Terminator::CondBr {
            then_block,
            then_args,
            else_block,
            else_args,
            ..
        } => {
            if let Some(&index) = phi_index.get(then_block)
                && let Some(arg) = then_args.get_mut(index) {
                    *arg = value;
                }
            if let Some(&index) = phi_index.get(else_block)
                && let Some(arg) = else_args.get_mut(index) {
                    *arg = value;
                }
        }
        Terminator::Invoke { normal, normal_args, .. } => {
            if let Some(&index) = phi_index.get(normal)
                && let Some(arg) = normal_args.get_mut(index) {
                    *arg = value;
                }
        }
        Terminator::Resume { .. } | Terminator::Switch { .. } | Terminator::Return { .. } | Terminator::Unreachable => {}
    }
}

/// Append `placeholder` to every terminator argument list feeding
/// `target`, so adding one param keeps br/condbr arity. `place_phis`
/// never picks a `Switch` target, whose arms carry no args.
fn extend_incoming_edges(func: &mut Function, target: Block, placeholder: Value) {
    for idx in 0..func.blocks.len() {
        let block = Block::from_usize(idx);
        let Some(term) = func.blocks[block].term.as_mut() else {
            continue;
        };
        match term {
            Terminator::Br { dest, args } => {
                if *dest == target {
                    args.push(placeholder);
                }
            }
            Terminator::Invoke { normal, normal_args, .. } => {
                if *normal == target {
                    normal_args.push(placeholder);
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
                    then_args.push(placeholder);
                }
                if *else_block == target {
                    else_args.push(placeholder);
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
