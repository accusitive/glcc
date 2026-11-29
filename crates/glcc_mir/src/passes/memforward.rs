//! Aggregate copy/store/load forwarding.
//!
//! Aggregates have no Clif value, so lowering materializes them through
//! stack slots. These rewrites expose those copies to `Sroa` and
//! `Mem2Reg` by replacing whole-aggregate moves with scalar accesses.

use crate::ir::{Block, Def, Function, Inst, InstKind, MemFlags, Terminator, Value, ValueData};
use crate::pass::FunctionPass;
use crate::ty::{GepIndex, Ty};

use super::common::{collect_copy_leaves, extract_step, strip_pointer_bitcasts};
use super::{address_info, aggregate_leaves, make_unit, make_value, non_escaping_stack_slots, undef_value, zero_const_for, MemoryObject};

/// Collapse `store dst, load src` into one `Memcpy`.
///
/// Aggregates have no Clif value: lowering `load` copies into a fresh
/// stack slot, and the following `store` copies it out again. When the
/// load's only use is the immediately following store, copying straight
/// from the source to the destination is equivalent for the plain,
/// non-volatile accesses lowered this way, and avoids the temporary.
#[derive(Default)]
pub struct ForwardAggregateCopy;

impl FunctionPass for ForwardAggregateCopy {
    fn name(&self) -> &'static str {
        "forward-aggregate-copy"
    }

    fn run(&mut self, func: &mut Function) -> bool {
        let counts = func.count_resident_uses();
        let mut changed = false;
        for block_idx in 0..func.blocks.len() {
            let block = Block::from_usize(block_idx);
            let insts = func.blocks[block].insts.clone();
            let mut removed = Vec::new();
            for pair in insts.windows(2) {
                let (load_inst, store_inst) = (pair[0], pair[1]);
                let InstKind::Load { addr: src, flags: load_flags } = &func.insts[load_inst].kind else {
                    continue;
                };
                let InstKind::Store {
                    addr: dst,
                    val,
                    flags: store_flags,
                } = &func.insts[store_inst].kind
                else {
                    continue;
                };
                let Some(result) = func.insts[load_inst].result else {
                    continue;
                };
                if *val != result || counts.get(result.index()).copied().unwrap_or(0) != 1 {
                    continue;
                }
                if load_flags.volatile || store_flags.volatile {
                    continue;
                }
                let ty = &func.values[result].ty;
                if !ty.is_aggregate() {
                    continue;
                }
                let len = ty.size_bytes();
                func.insts[load_inst].kind = InstKind::Memcpy { dst: *dst, src: *src, len };
                func.insts[load_inst].result = None;
                removed.push(store_inst);
                changed = true;
            }
            if !removed.is_empty() {
                func.blocks[block].insts.retain(|inst| !removed.contains(inst));
            }
        }
        let non_escaping = non_escaping_stack_slots(func);
        changed |= expand_local_zero_memsets(func, &non_escaping);
        changed |= expand_local_aggregate_copies(func, &non_escaping);
        changed |= expand_local_scalar_copies(func, &non_escaping);
        changed |= expand_local_aggregate_stores(func, &non_escaping);
        changed |= expand_returned_aggregate_loads(func, &non_escaping);
        changed |= expand_aggregate_load_extracts(func, &non_escaping);
        changed
    }
}

/// Whether `addr` names a stack slot whose address never leaves the function.
fn is_non_escaping_local(func: &Function, non_escaping: &std::collections::HashSet<Value>, addr: Value) -> bool {
    matches!(
        address_info(func, addr).map(|info| info.object),
        Some(MemoryObject::Stack(root)) if non_escaping.contains(&root)
    )
}

/// Replace a zero-fill of a non-escaping local aggregate with scalar zero
/// stores, so `Sroa` can split the slot instead of refusing the `Memset`.
fn expand_local_zero_memsets(func: &mut Function, non_escaping: &std::collections::HashSet<Value>) -> bool {
    let mut changed = false;
    for block_idx in 0..func.blocks.len() {
        let block = Block::from_usize(block_idx);
        let insts = func.blocks[block].insts.clone();
        let mut expanded = false;
        let mut rebuilt = Vec::with_capacity(insts.len());
        for inst in insts {
            let memset = match &func.insts[inst].kind {
                InstKind::Memset { dst, byte: 0, len } => Some((*dst, *len)),
                _ => None,
            };
            let Some((dst, len)) = memset else {
                rebuilt.push(inst);
                continue;
            };
            let Ty::Ptr { pointee, bits } = func.values[dst].ty.clone() else {
                rebuilt.push(inst);
                continue;
            };
            if !pointee.is_aggregate() || pointee.size_bytes() != len {
                rebuilt.push(inst);
                continue;
            }
            if !is_non_escaping_local(func, non_escaping, dst) {
                rebuilt.push(inst);
                continue;
            }
            let Some(leaves) = aggregate_leaves(&pointee) else {
                rebuilt.push(inst);
                continue;
            };
            for (path, ty) in leaves {
                let (addr, addr_inst) = make_value(
                    func,
                    block,
                    InstKind::GetElementPtr {
                        base: dst,
                        indices: path.into_iter().collect(),
                    },
                    Ty::ptr_bits(ty.clone(), bits),
                );
                rebuilt.push(addr_inst);
                let zero = func.values.push(ValueData {
                    ty: ty.clone(),
                    def: Def::Const(zero_const_for(&ty)),
                });
                rebuilt.push(make_unit(
                    func,
                    block,
                    InstKind::Store {
                        addr,
                        val: zero,
                        flags: MemFlags::plain(),
                    },
                ));
            }
            expanded = true;
            changed = true;
        }
        if expanded {
            func.blocks[block].insts = rebuilt;
        }
    }
    changed
}

/// Turn `memcpy(&x, p, sizeof x)` for a scalar local into a load and
/// store. The copy is what keeps `x` address-taken: expanding it lets
/// `Sroa`/`Mem2Reg` promote the slot, and the load can then fold into
/// its single use.
fn expand_local_scalar_copies(func: &mut Function, non_escaping: &std::collections::HashSet<Value>) -> bool {
    let mut changed = false;
    for block_idx in 0..func.blocks.len() {
        let block = Block::from_usize(block_idx);
        let insts = func.blocks[block].insts.clone();
        let mut expanded = false;
        let mut rebuilt = Vec::with_capacity(insts.len());
        for inst in insts {
            let copy = match &func.insts[inst].kind {
                InstKind::Memcpy { dst, src, len } => Some((*dst, *src, *len)),
                _ => None,
            };
            let Some((dst, src, len)) = copy else {
                rebuilt.push(inst);
                continue;
            };
            let dst = strip_pointer_bitcasts(func, dst);
            let Ty::Ptr { pointee, .. } = &func.values[dst].ty else {
                rebuilt.push(inst);
                continue;
            };
            if !pointee.is_scalar() || pointee.size_bytes() != len {
                rebuilt.push(inst);
                continue;
            }
            if !is_non_escaping_local(func, non_escaping, dst) {
                rebuilt.push(inst);
                continue;
            }
            let ty = (**pointee).clone();
            let (val, load) = make_value(
                func,
                block,
                InstKind::Load {
                    addr: src,
                    flags: MemFlags::plain(),
                },
                ty,
            );
            rebuilt.push(load);
            rebuilt.push(make_unit(
                func,
                block,
                InstKind::Store {
                    addr: dst,
                    val,
                    flags: MemFlags::plain(),
                },
            ));
            expanded = true;
            changed = true;
        }
        if expanded {
            func.blocks[block].insts = rebuilt;
        }
    }
    changed
}

/// Rewrite a whole-aggregate copy between two disjoint local slots into
/// scalar field copies, exposing the copy to `Sroa` on the next pipeline
/// turn.
fn expand_local_aggregate_copies(func: &mut Function, non_escaping: &std::collections::HashSet<Value>) -> bool {
    let mut changed = false;
    for block_idx in 0..func.blocks.len() {
        let block = Block::from_usize(block_idx);
        let insts = func.blocks[block].insts.clone();
        let mut expanded = false;
        let mut rebuilt = Vec::with_capacity(insts.len());
        for inst in insts {
            let copy = match &func.insts[inst].kind {
                InstKind::Memcpy { dst, src, len } => Some((*dst, *src, *len)),
                _ => None,
            };
            let Some((dst, src, len)) = copy else {
                rebuilt.push(inst);
                continue;
            };
            let Some(leaves) = local_aggregate_copy_leaves(func, dst, src, len, non_escaping) else {
                rebuilt.push(inst);
                continue;
            };
            let Ty::Ptr { bits, .. } = func.values[dst].ty else {
                unreachable!("local copy destinations are pointers");
            };
            for (path, ty) in leaves {
                let (dst_ptr, dst_inst) = make_value(
                    func,
                    block,
                    InstKind::GetElementPtr {
                        base: dst,
                        indices: path.clone().into_iter().collect(),
                    },
                    Ty::ptr_bits(ty.clone(), bits),
                );
                rebuilt.push(dst_inst);
                let (src_ptr, src_inst) = make_value(
                    func,
                    block,
                    InstKind::GetElementPtr {
                        base: src,
                        indices: path.into_iter().collect(),
                    },
                    Ty::ptr_bits(ty.clone(), bits),
                );
                rebuilt.push(src_inst);
                let (value, load_inst) = make_value(
                    func,
                    block,
                    InstKind::Load {
                        addr: src_ptr,
                        flags: MemFlags::plain(),
                    },
                    ty.clone(),
                );
                rebuilt.push(load_inst);
                rebuilt.push(make_unit(
                    func,
                    block,
                    InstKind::Store {
                        addr: dst_ptr,
                        val: value,
                        flags: MemFlags::plain(),
                    },
                ));
            }
            expanded = true;
            changed = true;
        }
        if expanded {
            func.blocks[block].insts = rebuilt;
        }
    }
    changed
}

fn local_aggregate_copy_leaves(func: &Function, dst: Value, src: Value, len: u64, non_escaping: &std::collections::HashSet<Value>) -> Option<Vec<(Vec<GepIndex>, Ty)>> {
    let Ty::Ptr { pointee, .. } = &func.values[dst].ty else {
        return None;
    };
    if func.values[src].ty != func.values[dst].ty || pointee.size_bytes() != len {
        return None;
    }
    let (MemoryObject::Stack(dst_root), MemoryObject::Stack(src_root)) = (address_info(func, dst)?.object, address_info(func, src)?.object) else {
        return None;
    };
    if dst_root == src_root || !non_escaping.contains(&dst_root) || !non_escaping.contains(&src_root) {
        return None;
    }
    let mut leaves = Vec::new();
    collect_copy_leaves(pointee, &mut Vec::new(), &mut leaves, 16).then_some(leaves)
}

/// Split an aggregate store into its scalar fields. The source aggregate
/// value is read with `ExtractValue`, so a following `Sroa` sees only the
/// individual field stores.
fn expand_local_aggregate_stores(func: &mut Function, non_escaping: &std::collections::HashSet<Value>) -> bool {
    let mut changed = false;
    for block_idx in 0..func.blocks.len() {
        let block = Block::from_usize(block_idx);
        let insts = func.blocks[block].insts.clone();
        let mut expanded = false;
        let mut rebuilt = Vec::with_capacity(insts.len());
        for inst in insts {
            let store = match &func.insts[inst].kind {
                InstKind::Store { addr, val, flags } if !flags.volatile => Some((*addr, *val, *flags)),
                _ => None,
            };
            let Some((addr, val, flags)) = store else {
                rebuilt.push(inst);
                continue;
            };
            let Ty::Ptr { pointee, bits } = func.values[addr].ty.clone() else {
                rebuilt.push(inst);
                continue;
            };
            if func.values[val].ty != *pointee || !pointee.is_aggregate() {
                rebuilt.push(inst);
                continue;
            }
            if !is_non_escaping_local(func, non_escaping, addr) {
                rebuilt.push(inst);
                continue;
            }
            let Some(leaves) = aggregate_leaves(&pointee) else {
                rebuilt.push(inst);
                continue;
            };
            for (path, ty) in leaves {
                let Some(extracted) = extract_value_path(func, block, val, &path, &mut rebuilt) else {
                    unreachable!("validated aggregate path");
                };
                let (dst, dst_inst) = make_value(
                    func,
                    block,
                    InstKind::GetElementPtr {
                        base: addr,
                        indices: path.into_iter().collect(),
                    },
                    Ty::ptr_bits(ty, bits),
                );
                rebuilt.push(dst_inst);
                rebuilt.push(make_unit(func, block, InstKind::Store { addr: dst, val: extracted, flags }));
            }
            expanded = true;
            changed = true;
        }
        if expanded {
            func.blocks[block].insts = rebuilt;
        }
    }
    changed
}

fn extract_value_path(func: &mut Function, block: Block, aggregate: Value, path: &[GepIndex], rebuilt: &mut Vec<Inst>) -> Option<Value> {
    let mut value = aggregate;
    for step in path {
        let (index, ty) = match (&func.values[value].ty, step) {
            (Ty::Struct { fields, .. }, GepIndex::Field(index)) => (*index, fields.get(*index as usize)?.clone()),
            (Ty::Array { elem, len }, GepIndex::ConstIndex(index)) if *index < *len => (*index as u32, (**elem).clone()),
            _ => return None,
        };
        let (next, inst) = make_value(func, block, InstKind::ExtractValue { agg: value, index }, ty);
        rebuilt.push(inst);
        value = next;
    }
    Some(value)
}

/// Replace an aggregate load whose only use is the function's return with a
/// field-wise load and `InsertValue` chain. This lets `Sroa` scalarize the
/// source slot while still returning a value of the aggregate type.
fn expand_returned_aggregate_loads(func: &mut Function, non_escaping: &std::collections::HashSet<Value>) -> bool {
    let counts = func.count_resident_uses();
    let mut changed = false;
    for block_idx in 0..func.blocks.len() {
        let block = Block::from_usize(block_idx);
        let Some(Terminator::Return { val: Some(returned) }) = func.blocks[block].term else {
            continue;
        };
        let insts = func.blocks[block].insts.clone();
        let mut replacement = None;
        let mut rebuilt = Vec::with_capacity(insts.len());
        for inst in insts {
            let load = match &func.insts[inst].kind {
                InstKind::Load { addr, flags } if !flags.volatile => Some((*addr, *flags)),
                _ => None,
            };
            let Some((addr, flags)) = load else {
                rebuilt.push(inst);
                continue;
            };
            let Some(result) = func.insts[inst].result else {
                rebuilt.push(inst);
                continue;
            };
            let ty = func.values[result].ty.clone();
            if result != returned || counts.get(result.index()).copied().unwrap_or(0) != 1 || !ty.is_aggregate() {
                rebuilt.push(inst);
                continue;
            }
            if !is_non_escaping_local(func, non_escaping, addr) {
                rebuilt.push(inst);
                continue;
            }
            let Ty::Ptr { bits, .. } = func.values[addr].ty else {
                rebuilt.push(inst);
                continue;
            };
            let Some(leaves) = aggregate_leaves(&ty) else {
                rebuilt.push(inst);
                continue;
            };
            let mut undefs = Vec::new();
            let mut budget = leaves.len();
            let Some(aggregate) = build_aggregate_value(func, block, addr, &mut Vec::new(), &ty, bits, flags, &mut undefs, &mut budget, &mut rebuilt) else {
                rebuilt.push(inst);
                continue;
            };
            replacement = Some(aggregate);
            changed = true;
        }
        if replacement.is_some() {
            func.blocks[block].insts = rebuilt;
            func.blocks[block].term = Some(Terminator::Return { val: replacement });
        }
    }
    changed
}

#[allow(clippy::too_many_arguments)]
fn build_aggregate_value(
    func: &mut Function,
    block: Block,
    addr: Value,
    path: &mut Vec<GepIndex>,
    ty: &Ty,
    bits: u32,
    flags: MemFlags,
    undefs: &mut Vec<(Ty, Value)>,
    budget: &mut usize,
    rebuilt: &mut Vec<Inst>,
) -> Option<Value> {
    match ty {
        Ty::Bool | Ty::Int { .. } | Ty::Float(_) | Ty::Ptr { .. } => {
            if *budget == 0 {
                return None;
            }
            *budget -= 1;
            let (field, field_inst) = make_value(
                func,
                block,
                InstKind::GetElementPtr {
                    base: addr,
                    indices: path.clone().into_iter().collect(),
                },
                Ty::ptr_bits(ty.clone(), bits),
            );
            rebuilt.push(field_inst);
            let (loaded, load_inst) = make_value(func, block, InstKind::Load { addr: field, flags }, ty.clone());
            rebuilt.push(load_inst);
            Some(loaded)
        }
        Ty::Struct { fields, offsets, .. } => {
            if fields.len() != offsets.len() {
                return None;
            }
            let mut end = 0;
            let mut aggregate = undef_value(func, ty, undefs);
            for (index, (field, offset)) in fields.iter().zip(offsets).enumerate() {
                if *offset < end {
                    return None;
                }
                path.push(GepIndex::Field(index as u32));
                let value = build_aggregate_value(func, block, addr, path, field, bits, flags, undefs, budget, rebuilt)?;
                path.pop();
                let (next, insert) = make_value(
                    func,
                    block,
                    InstKind::InsertValue {
                        agg: aggregate,
                        elem: value,
                        index: index as u32,
                    },
                    ty.clone(),
                );
                rebuilt.push(insert);
                aggregate = next;
                end = offset.checked_add(field.size_bytes())?;
            }
            Some(aggregate)
        }
        Ty::Array { elem, len } => {
            let mut aggregate = undef_value(func, ty, undefs);
            for index in 0..*len {
                path.push(GepIndex::ConstIndex(index));
                let value = build_aggregate_value(func, block, addr, path, elem, bits, flags, undefs, budget, rebuilt)?;
                path.pop();
                let (next, insert) = make_value(
                    func,
                    block,
                    InstKind::InsertValue {
                        agg: aggregate,
                        elem: value,
                        index: index as u32,
                    },
                    ty.clone(),
                );
                rebuilt.push(insert);
                aggregate = next;
            }
            Some(aggregate)
        }
        _ => None,
    }
}

/// Replace an aggregate load consumed only by scalar `ExtractValue`s with
/// scalar loads at the same point, removing both the aggregate load and the
/// extraction. The source slot is then visible to `Sroa`.
fn expand_aggregate_load_extracts(func: &mut Function, non_escaping: &std::collections::HashSet<Value>) -> bool {
    use std::collections::{HashMap, HashSet};

    let resident = func.resident_mask();
    let counts = func.count_resident_uses();
    let mut term_values = HashSet::new();
    for block in func.blocks.iter() {
        if let Some(term) = &block.term {
            term.for_each_operand(&mut |value| {
                term_values.insert(value);
            });
        }
    }
    let mut by_aggregate: HashMap<Value, Vec<Inst>> = HashMap::new();
    for (id, inst) in func.insts.iter_enumerated() {
        if !resident[id.index()] {
            continue;
        }
        if let InstKind::ExtractValue { agg, .. } = &inst.kind {
            by_aggregate.entry(*agg).or_default().push(id);
        }
    }

    struct Extraction {
        inst: Inst,
        result: Value,
        step: GepIndex,
        ty: Ty,
    }
    let mut candidates: HashMap<Inst, (Value, u32, MemFlags, Vec<Extraction>)> = HashMap::new();
    let mut removed = HashSet::new();
    for (id, inst) in func.insts.iter_enumerated() {
        if !resident[id.index()] {
            continue;
        }
        let InstKind::Load { addr, flags } = &inst.kind else {
            continue;
        };
        if flags.volatile {
            continue;
        }
        if !is_non_escaping_local(func, non_escaping, *addr) {
            continue;
        }
        let Some(result) = inst.result else { continue };
        if counts.get(result.index()).copied().unwrap_or(0) == 0 || term_values.contains(&result) {
            continue;
        }
        let Some(uses) = by_aggregate.get(&result) else { continue };
        if uses.len() != counts[result.index()] as usize {
            continue;
        }
        let Ty::Ptr { pointee, bits } = &func.values[*addr].ty else {
            continue;
        };
        if **pointee != func.values[result].ty {
            continue;
        }
        let mut extractions = Vec::with_capacity(uses.len());
        let mut valid = true;
        for &use_inst in uses {
            let InstKind::ExtractValue { index, .. } = &func.insts[use_inst].kind else {
                valid = false;
                break;
            };
            let Some(extracted) = func.insts[use_inst].result else {
                valid = false;
                break;
            };
            let Some((step, ty)) = extract_step(&func.values[result].ty, *index) else {
                valid = false;
                break;
            };
            if !ty.is_scalar() {
                valid = false;
                break;
            }
            extractions.push(Extraction {
                inst: use_inst,
                result: extracted,
                step,
                ty,
            });
        }
        if valid {
            removed.extend(extractions.iter().map(|extraction| extraction.inst));
            candidates.insert(id, (*addr, *bits, *flags, extractions));
        }
    }
    if candidates.is_empty() {
        return false;
    }

    let mut replacements = Vec::new();
    for block_idx in 0..func.blocks.len() {
        let block = Block::from_usize(block_idx);
        let insts = func.blocks[block].insts.clone();
        let mut rebuilt = Vec::with_capacity(insts.len());
        for inst in insts {
            if removed.contains(&inst) {
                continue;
            }
            let Some((addr, bits, flags, extractions)) = candidates.get(&inst) else {
                rebuilt.push(inst);
                continue;
            };
            for extraction in extractions {
                let (field, field_inst) = make_value(
                    func,
                    block,
                    InstKind::GetElementPtr {
                        base: *addr,
                        indices: [extraction.step.clone()].into_iter().collect(),
                    },
                    Ty::ptr_bits(extraction.ty.clone(), *bits),
                );
                rebuilt.push(field_inst);
                let (loaded, load_inst) = make_value(func, block, InstKind::Load { addr: field, flags: *flags }, extraction.ty.clone());
                rebuilt.push(load_inst);
                replacements.push((extraction.result, loaded));
            }
        }
        func.blocks[block].insts = rebuilt;
    }
    for (old, new) in replacements {
        func.replace_uses(old, new);
    }
    true
}
