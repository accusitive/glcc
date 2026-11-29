//! DWARF emission for the MIR compilation pipeline.
//!
//! Backends collect [`LoweredDebug`] while they define every function
//! and data object. [`build_sections`] turns those records into
//! `.debug_*` section bytes plus relocations, with symbol references
//! resolved by name. [`emit_with_debug`] is a convenience wrapper for
//! `object`-crate products (the Cranelift backend); the native backend
//! feeds the same sections to glasm.

mod debug;

pub use debug::{
    DebugOutputSection, DebugReloc, DebugRelocTarget, DwarfSections, FrameBase, FuncDebug, GlobalDebug, LoweredDebug, ScopeDebug, SrcLocRow, VarDebug, VarLoc, build_sections,
    emit_with_debug,
};
