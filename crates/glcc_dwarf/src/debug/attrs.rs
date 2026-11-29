//! Small helpers for the DIE attribute sequences that recur across the
//! type, variable, and subprogram writers.
//!
//! gimli keeps a DIE's attributes in insertion order and derives the
//! abbreviation table from that order, so these must be called in the
//! same sequence the raw `set` calls would appear in.

use gimli::write::{AttributeValue, FileId, Unit, UnitEntryId};
use gimli::constants::*;
use glcc_mir::debug::Location;

pub(super) fn set_name(unit: &mut Unit, id: UnitEntryId, name: &str) {
    unit.get_mut(id).set(DW_AT_name, AttributeValue::String(name.as_bytes().to_vec()));
}

pub(super) fn set_type(unit: &mut Unit, id: UnitEntryId, ty: Option<UnitEntryId>) {
    if let Some(ty) = ty {
        unit.get_mut(id).set(DW_AT_type, AttributeValue::UnitRef(ty));
    }
}

pub(super) fn set_byte_size(unit: &mut Unit, id: UnitEntryId, size: u64) {
    unit.get_mut(id).set(DW_AT_byte_size, AttributeValue::Udata(size));
}

pub(super) fn set_flag(unit: &mut Unit, id: UnitEntryId, attr: DwAt) {
    unit.get_mut(id).set(attr, AttributeValue::Flag(true));
}

/// `DW_AT_decl_file`/`DW_AT_decl_line` for an interned source location.
/// The file attribute is omitted when the file never made it into the
/// line table; the line still identifies the declaration.
pub(super) fn set_decl(unit: &mut Unit, id: UnitEntryId, decl: Option<Location>, file_ids: &[Option<FileId>]) {
    let Some(decl) = decl else { return };
    let entry = unit.get_mut(id);
    if let Some(Some(file)) = file_ids.get(decl.file as usize) {
        entry.set(DW_AT_decl_file, AttributeValue::FileIndex(Some(*file)));
    }
    entry.set(DW_AT_decl_line, AttributeValue::Udata(u64::from(decl.line)));
}
