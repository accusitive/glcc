//! Memory identity, escape analysis, and byte-range overlap.
//!
//! [`address_info`] names the stack slot, global, or allocation an address
//! derives from plus a constant byte offset when the arithmetic is known.
//! Escape analysis decides which stack slots can be treated as private;
//! the range helpers answer may-alias questions for passes that reorder
//! or eliminate memory operations.

use crate::ir::{Def, Function, InstKind, Terminator, Value};
use crate::ty::Ty;

use super::int_const;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum MemoryObject {
    Stack(Value),
    Global(Value),
    /// A payload returned by an allocator extern. Distinct allocation
    /// sites name disjoint objects; offsets into one allocation still
    /// compare by byte position.
    Heap(Value),
}

#[derive(Clone, Copy)]
pub(crate) struct AddressInfo {
    pub(crate) object: MemoryObject,
    pub(crate) offset: Option<u64>,
}

fn add_offset(offset: Option<u64>, delta: Option<(u32, i128)>) -> Option<u64> {
    let offset = offset?;
    let delta = delta?.1;
    let result = offset as i128 + delta;
    (0..=u64::MAX as i128).contains(&result).then_some(result as u64)
}

fn sub_offset(offset: Option<u64>, delta: Option<(u32, i128)>) -> Option<u64> {
    let offset = offset?;
    let delta = delta?.1;
    let result = offset as i128 - delta;
    (0..=u64::MAX as i128).contains(&result).then_some(result as u64)
}

/// Track the stack, global, or allocation object a pointer or address
/// integer derives from, plus a constant byte offset when the arithmetic
/// is known. `PtrToInt`/`IntToPtr` are address algebra here; escape
/// analysis below is what decides whether a stack address actually
/// leaves the function.
pub(crate) fn address_info(func: &Function, value: Value) -> Option<AddressInfo> {
    let Def::Inst(inst) = func.values[value].def else {
        return None;
    };
    match &func.insts[inst].kind {
        InstKind::Alloca { .. } => Some(AddressInfo {
            object: MemoryObject::Stack(value),
            offset: Some(0),
        }),
        InstKind::CallExtern { target, .. } if func.extern_effect(*target).allocates && matches!(func.values[value].ty, Ty::Ptr { .. }) => Some(AddressInfo {
            object: MemoryObject::Heap(value),
            offset: Some(0),
        }),
        InstKind::Bitcast(inner) if matches!(func.values[value].ty, Ty::Ptr { .. }) && matches!(func.values[*inner].ty, Ty::Ptr { .. }) => address_info(func, *inner),
        InstKind::GlobalAddr { .. } => Some(AddressInfo {
            object: MemoryObject::Global(value),
            offset: Some(0),
        }),
        InstKind::GetElementPtr { base, indices } => {
            let mut info = address_info(func, *base)?;
            // Borrowed walk: the element type is only read for sizes
            // and field offsets, never owned.
            let mut ty: &Ty = match &func.values[*base].ty {
                Ty::Ptr { pointee, .. } => pointee,
                _ => return Some(info),
            };
            for index in indices.iter() {
                match index {
                    crate::ty::GepIndex::Field(field) => {
                        let Ty::Struct { fields, offsets, .. } = ty else {
                            info.offset = None;
                            continue;
                        };
                        let (Some(next), Some(field_offset)) = (fields.get(*field as usize), offsets.get(*field as usize)) else {
                            info.offset = None;
                            continue;
                        };
                        info.offset = info.offset.and_then(|off| off.checked_add(*field_offset));
                        ty = next;
                    }
                    crate::ty::GepIndex::ConstIndex(index) => {
                        let (step, next) = match ty {
                            Ty::Array { elem, .. } => (elem.size_bytes(), &**elem),
                            other => (other.size_bytes(), other),
                        };
                        info.offset = info.offset.and_then(|off| index.checked_mul(step).and_then(|delta| off.checked_add(delta)));
                        ty = next;
                    }
                    crate::ty::GepIndex::Index(index) => {
                        let (step, next) = match ty {
                            Ty::Array { elem, .. } => (elem.size_bytes(), &**elem),
                            other => (other.size_bytes(), other),
                        };
                        info.offset = match (info.offset, int_const(func, *index)) {
                            (Some(off), Some((_, index))) => u64::try_from(index).ok().and_then(|index| index.checked_mul(step)).and_then(|delta| off.checked_add(delta)),
                            _ => None,
                        };
                        ty = next;
                    }
                }
            }
            Some(info)
        }
        InstKind::Bitcast(inner) => address_info(func, *inner),
        InstKind::PtrToInt(inner) => {
            if matches!(func.values[value].ty, Ty::Int { bits: 64 }) {
                address_info(func, *inner)
            } else {
                None
            }
        }
        InstKind::IntToPtr(inner) => {
            if matches!(func.values[*inner].ty, Ty::Int { bits: 64 }) {
                address_info(func, *inner)
            } else {
                None
            }
        }
        InstKind::Add(a, b) => match (address_info(func, *a), address_info(func, *b)) {
            (Some(info), None) => Some(AddressInfo {
                offset: add_offset(info.offset, int_const(func, *b)),
                ..info
            }),
            (None, Some(info)) => Some(AddressInfo {
                offset: add_offset(info.offset, int_const(func, *a)),
                ..info
            }),
            _ => None,
        },
        InstKind::Sub(a, b) => match (address_info(func, *a), address_info(func, *b)) {
            (Some(info), None) => Some(AddressInfo {
                offset: sub_offset(info.offset, int_const(func, *b)),
                ..info
            }),
            _ => None,
        },
        _ => None,
    }
}

fn address_object(func: &Function, value: Value) -> Option<MemoryObject> {
    address_info(func, value).map(|info| info.object)
}

fn escape_root(func: &Function, value: Value, escaped: &mut std::collections::HashSet<Value>) {
    if let Some(MemoryObject::Stack(root)) = address_object(func, value) {
        escaped.insert(root);
    }
}

fn escape_value(func: &Function, value: Value, escaped: &mut std::collections::HashSet<Value>) {
    if !func.values[value].ty.is_aggregate() {
        escape_root(func, value, escaped);
    }
}

/// Stack slots whose address never leaves this function. Unknown
/// pointers cannot point at these slots, so a read through a parameter
/// need not be treated as aliasing them.
pub(crate) fn non_escaping_stack_slots(func: &Function) -> std::collections::HashSet<Value> {
    use std::collections::HashSet;

    let resident = func.resident_mask();
    let mut escaped = HashSet::new();
    for (id, inst) in func.insts.iter_enumerated() {
        if !resident[id.index()] {
            continue;
        }
        let result_ty = inst.result.map(|value| &func.values[value].ty);
        match &inst.kind {
            InstKind::Load { .. }
            | InstKind::Memcpy { .. }
            | InstKind::Memset { .. }
            | InstKind::AtomicLoad { .. }
            | InstKind::VaStart { .. }
            | InstKind::VaArg { .. }
            | InstKind::VaEnd { .. }
            | InstKind::VaCopy { .. }
            | InstKind::Alloca { .. }
            | InstKind::GlobalAddr { .. }
            | InstKind::FuncAddr { .. }
            | InstKind::ExternAddr { .. }
            | InstKind::GetFramePointer
            | InstKind::AtomicFence => {}
            InstKind::Store { val, .. } => escape_value(func, *val, &mut escaped),
            InstKind::GetElementPtr { .. } => {}
            InstKind::Bitcast(inner) => {
                let pointer_bitcast = result_ty.is_some_and(|ty| matches!(ty, Ty::Ptr { .. })) && matches!(func.values[*inner].ty, Ty::Ptr { .. });
                if !pointer_bitcast {
                    escape_root(func, *inner, &mut escaped);
                }
            }
            InstKind::PtrToInt(_) | InstKind::IntToPtr(_) => {}
            InstKind::Add(a, b) | InstKind::Sub(a, b) => {
                if address_info(func, *a).is_some() && address_info(func, *b).is_some() {
                    escape_root(func, *a, &mut escaped);
                    escape_root(func, *b, &mut escaped);
                }
            }
            InstKind::Icmp { .. } | InstKind::Fcmp { .. } => {}
            InstKind::Select { then_val, else_val, .. } => {
                escape_root(func, *then_val, &mut escaped);
                escape_root(func, *else_val, &mut escaped);
            }
            InstKind::ExtractValue { .. } => {}
            InstKind::InsertValue { elem, .. } => escape_value(func, *elem, &mut escaped),
            InstKind::AtomicStore { val, .. } | InstKind::AtomicRmw { val, .. } => {
                escape_value(func, *val, &mut escaped);
            }
            InstKind::AtomicCas { expected, replacement, .. } => {
                escape_value(func, *expected, &mut escaped);
                escape_value(func, *replacement, &mut escaped);
            }
            InstKind::Call { args, .. } | InstKind::CallExtern { args, .. } => {
                for &arg in args.iter() {
                    escape_root(func, arg, &mut escaped);
                }
            }
            InstKind::CallIndirect { callee, args, .. } => {
                escape_root(func, *callee, &mut escaped);
                for &arg in args.iter() {
                    escape_root(func, arg, &mut escaped);
                }
            }
            InstKind::Await { fut } => escape_root(func, *fut, &mut escaped),
            InstKind::InlineAsm { block } => {
                for operand in &block.operands {
                    escape_root(func, operand.value, &mut escaped);
                }
            }
            kind if kind.is_pure() => {
                kind.for_each_operand(&mut |value| escape_root(func, value, &mut escaped));
            }
            other => {
                other.for_each_operand(&mut |value| escape_root(func, value, &mut escaped));
            }
        }
    }
    for block in func.blocks.iter() {
        let Some(term) = &block.term else {
            continue;
        };
        match term {
            Terminator::Return { val: Some(val) } => escape_value(func, *val, &mut escaped),
            Terminator::Br { args, .. } => {
                for &arg in args.iter() {
                    escape_root(func, arg, &mut escaped);
                }
            }
            Terminator::CondBr { then_args, else_args, .. } => {
                for &arg in then_args.iter().chain(else_args.iter()) {
                    escape_root(func, arg, &mut escaped);
                }
            }
            Terminator::BrOnCast { val, target_args, fallthrough_args, .. } => {
                escape_value(func, *val, &mut escaped);
                for &arg in target_args.iter().chain(fallthrough_args.iter()) {
                    escape_root(func, arg, &mut escaped);
                }
            }
            Terminator::Invoke { args, normal_args, .. } => {
                for &arg in args.iter() {
                    escape_root(func, arg, &mut escaped);
                }
                for &arg in normal_args.iter() {
                    escape_root(func, arg, &mut escaped);
                }
            }
            Terminator::Resume { .. } | Terminator::Return { val: None } | Terminator::Switch { .. } | Terminator::Unreachable => {}
        }
    }

    func.insts
        .iter_enumerated()
        .filter_map(|(id, inst)| match (&inst.kind, inst.result) {
            (InstKind::Alloca { .. }, Some(slot)) if resident[id.index()] && !escaped.contains(&slot) => Some(slot),
            _ => None,
        })
        .collect()
}

pub(crate) fn range_contains(start: u64, len: u64, inner_start: u64, inner_len: u64) -> bool {
    let (Some(end), Some(inner_end)) = (start.checked_add(len), inner_start.checked_add(inner_len)) else {
        return false;
    };
    start <= inner_start && inner_end <= end
}

fn ranges_overlap(start: u64, len: u64, other_start: u64, other_len: u64) -> bool {
    if len == 0 || other_len == 0 {
        return false;
    }
    let (Some(end), Some(other_end)) = (start.checked_add(len), other_start.checked_add(other_len)) else {
        return true;
    };
    start < other_end && other_start < end
}

pub(crate) fn ranges_may_overlap(func: &Function, non_escaping: &std::collections::HashSet<Value>, a_addr: Value, a_len: u64, b_addr: Value, b_len: u64) -> bool {
    if a_len == 0 || b_len == 0 {
        return false;
    }
    if a_addr == b_addr {
        return true;
    }
    match (address_info(func, a_addr), address_info(func, b_addr)) {
        (Some(a), Some(b)) => {
            let may_alias = match (a.object, b.object) {
                (MemoryObject::Stack(a), MemoryObject::Stack(b)) => a == b,
                (MemoryObject::Heap(a), MemoryObject::Heap(b)) => a == b,
                (MemoryObject::Global(_), MemoryObject::Global(_)) => true,
                _ => false,
            };
            if !may_alias {
                return false;
            }
            match (a.offset, b.offset) {
                (Some(a), Some(b)) => ranges_overlap(a, a_len, b, b_len),
                _ => true,
            }
        }
        (
            Some(AddressInfo {
                object: MemoryObject::Stack(stack),
                ..
            }),
            None,
        )
        | (
            None,
            Some(AddressInfo {
                object: MemoryObject::Stack(stack),
                ..
            }),
        ) => !non_escaping.contains(&stack),
        _ => true,
    }
}

/// Addresses that escape into untracked uses: every value observed
/// as an operand anywhere except as a direct `Load`/`Store` address.
/// A slot whose address never escapes is only ever read and written
/// through known `Load`/`Store` sites, which is what makes it
/// promotable (see `Mem2Reg`) and what future store-sinking passes
/// reuse. Arena-orphaned instructions cannot execute, so they do not
/// count.
pub fn escaping_addresses(func: &Function) -> Vec<bool> {
    escaping_addresses_with(func, &func.resident_mask())
}

/// `escaping_addresses` when the caller already built `resident_mask`.
pub(crate) fn escaping_addresses_with(func: &Function, resident: &[bool]) -> Vec<bool> {
    let mut escaped = vec![false; func.values.len()];
    for (id, inst) in func.insts.iter_enumerated() {
        if !resident[id.index()] {
            continue;
        }
        match &inst.kind {
            InstKind::Load { .. } => {}
            InstKind::Store { val, .. } => escaped[val.index()] = true,
            other => other.for_each_operand(&mut |v| escaped[v.index()] = true),
        }
    }
    for block in func.blocks.iter() {
        if let Some(term) = &block.term {
            term.for_each_operand(&mut |v| escaped[v.index()] = true);
        }
    }
    escaped
}
