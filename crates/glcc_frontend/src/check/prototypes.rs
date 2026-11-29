//! Implicit builtin prototypes are rows of the catalog in
//! [`super::builtins`]; this wrapper keeps the parser-facing entry
//! point next to the checker.

use alloc::vec::Vec;

use crate::parse::Ty;

/// Prototype of an implicit builtin, or `None` when `name` is not one.
pub(crate) fn builtin_prototype(name: &str) -> Option<(Ty, Vec<Ty>, bool)> {
    super::builtins::builtin_prototype(name)
}
