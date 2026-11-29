//! Type DIEs: one memoized DIE tree for the MIR debug type table.

use gimli::write::{AttributeValue, Unit, UnitEntryId};
use gimli::constants::*;
use glcc_mir::debug::{BaseEncoding, DebugType, DebugTypeId, MemberLocation, Qualifier};

use super::attrs::{set_byte_size, set_flag, set_name, set_type};

/// Wrap a DIE in a qualifier DIE (`const`/`volatile`/`restrict`).
fn wrap_qual(unit: &mut Unit, parent: UnitEntryId, qual: Qualifier, inner: UnitEntryId) -> UnitEntryId {
    let tag = match qual {
        Qualifier::Const => DW_TAG_const_type,
        Qualifier::Volatile => DW_TAG_volatile_type,
        Qualifier::Restrict => DW_TAG_restrict_type,
    };
    let id = unit.add(parent, tag);
    set_type(unit, id, Some(inner));
    id
}

/// Emit one base-type DIE.
fn base_die(unit: &mut Unit, parent: UnitEntryId, name: &str, encoding: DwAte, size: u64, bit_size: Option<u64>) -> UnitEntryId {
    let id = unit.add(parent, DW_TAG_base_type);
    set_name(unit, id, name);
    let entry = unit.get_mut(id);
    entry.set(DW_AT_encoding, AttributeValue::Encoding(encoding));
    entry.set(DW_AT_byte_size, AttributeValue::Udata(size));
    if let Some(bits) = bit_size {
        entry.set(DW_AT_bit_size, AttributeValue::Udata(bits));
    }
    id
}

/// DWARF base encoding of one MIR scalar encoding.
fn ate(encoding: BaseEncoding) -> DwAte {
    match encoding {
        BaseEncoding::Boolean => DW_ATE_boolean,
        BaseEncoding::Signed => DW_ATE_signed,
        BaseEncoding::Unsigned => DW_ATE_unsigned,
        BaseEncoding::SignedChar => DW_ATE_signed_char,
        BaseEncoding::UnsignedChar => DW_ATE_unsigned_char,
        BaseEncoding::Float => DW_ATE_float,
        BaseEncoding::ComplexFloat => DW_ATE_complex_float,
    }
}

/// Emit the DIE for one MIR type-table entry, memoized in `cache` by
/// table index (the table is already structurally deduplicated). Struct
/// and enum DIEs insert themselves before their members so pointers
/// back to the same type terminate.
pub(super) fn ty_die(unit: &mut Unit, root: UnitEntryId, cache: &mut [Option<UnitEntryId>], types: &[DebugType], id: DebugTypeId) -> Option<UnitEntryId> {
    let index = id as usize;
    if let Some(cached) = cache.get(index).copied().flatten() {
        return Some(cached);
    }
    let ty = types.get(index)?;
    let die = match ty {
        DebugType::Base { name, encoding, size, bit_size } => base_die(unit, root, name, ate(*encoding), *size, *bit_size),
        DebugType::Pointer { pointee } => {
            // LP64: every pointer is 8 bytes.
            let pointee_id = pointee.and_then(|p| ty_die(unit, root, cache, types, p));
            let id = unit.add(root, DW_TAG_pointer_type);
            set_byte_size(unit, id, 8);
            set_type(unit, id, pointee_id);
            id
        }
        DebugType::Qualified { qualifier, inner } => {
            let inner_id = ty_die(unit, root, cache, types, *inner)?;
            wrap_qual(unit, root, *qualifier, inner_id)
        }
        DebugType::Array { elem, count } => {
            let elem_id = ty_die(unit, root, cache, types, *elem)?;
            let id = unit.add(root, DW_TAG_array_type);
            set_type(unit, id, Some(elem_id));
            // Constant bounds become a subrange child (`upper_bound`
            // is `count - 1` in DWARF); VLAs and `[]` stay boundless.
            if let Some(count) = count {
                let sub = unit.add(id, DW_TAG_subrange_type);
                let entry = unit.get_mut(sub);
                entry.set(DW_AT_type, AttributeValue::UnitRef(elem_id));
                entry.set(DW_AT_upper_bound, AttributeValue::Udata(count - 1));
            }
            id
        }
        DebugType::Struct {
            name,
            is_union,
            size,
            declaration,
            members,
        } => {
            let tag = if *is_union { DW_TAG_union_type } else { DW_TAG_structure_type };
            let id = unit.add(root, tag);
            cache[index] = Some(id);
            if let Some(name) = name {
                set_name(unit, id, name);
            }
            if *declaration {
                set_flag(unit, id, DW_AT_declaration);
                return Some(id);
            }
            set_byte_size(unit, id, *size);
            for member in members {
                let mid = unit.add(id, DW_TAG_member);
                if let Some(name) = &member.name {
                    set_name(unit, mid, name);
                }
                let mty = ty_die(unit, root, cache, types, member.ty);
                set_type(unit, mid, mty);
                // Bit-fields locate by struct-relative bit offset alone
                // (like gcc); plain members by byte offset.
                let entry = unit.get_mut(mid);
                match member.location {
                    MemberLocation::Bit { offset, size } => {
                        entry.set(DW_AT_bit_size, AttributeValue::Udata(size));
                        entry.set(DW_AT_data_bit_offset, AttributeValue::Udata(offset));
                    }
                    MemberLocation::Byte(offset) => {
                        entry.set(DW_AT_data_member_location, AttributeValue::Udata(offset));
                    }
                }
            }
            return Some(id);
        }
        DebugType::Enum {
            name,
            repr,
            size,
            signed,
            declaration,
            enumerators,
        } => {
            let id = unit.add(root, DW_TAG_enumeration_type);
            cache[index] = Some(id);
            if let Some(name) = name {
                set_name(unit, id, name);
            }
            if *declaration {
                set_flag(unit, id, DW_AT_declaration);
                return Some(id);
            }
            let repr_id = ty_die(unit, root, cache, types, *repr);
            set_byte_size(unit, id, *size);
            set_type(unit, id, repr_id);
            for e in enumerators {
                let ed = unit.add(id, DW_TAG_enumerator);
                set_name(unit, ed, &e.name);
                let entry = unit.get_mut(ed);
                if *signed {
                    entry.set(DW_AT_const_value, AttributeValue::Sdata(e.value as i64));
                } else {
                    entry.set(DW_AT_const_value, AttributeValue::Udata(e.value as u64));
                }
            }
            return Some(id);
        }
        DebugType::Func { ret, params, variadic } => {
            let id = unit.add(root, DW_TAG_subroutine_type);
            let ret_id = ret.and_then(|r| ty_die(unit, root, cache, types, r));
            set_type(unit, id, ret_id);
            for param in params {
                let pid = unit.add(id, DW_TAG_formal_parameter);
                let pty = ty_die(unit, root, cache, types, *param);
                set_type(unit, pid, pty);
            }
            if *variadic {
                unit.add(id, DW_TAG_unspecified_parameters);
            }
            id
        }
    };
    cache[index] = Some(die);
    Some(die)
}
