//! Variable, parameter, and lexical-block DIEs.

use gimli::constants::*;
use gimli::write::{Address, AttributeValue, Expression, FileId, Unit, UnitEntryId};
use glcc_mir as mir;
use glcc_mir::debug::{DebugType, DebugTypeId, Location};

use super::attrs::{set_decl, set_flag, set_name, set_type};
use super::types::ty_die;
use super::{FrameBase, FuncDebug, GlobalDebug, ScopeDebug, VarDebug, VarLoc};

/// One variable or parameter DIE. `loc: None` is a declaration with no
/// storage here (`extern`), emitted with `DW_AT_declaration` and no
/// location. Any `VarLoc` that resolves to no expression (e.g.
/// `OptimizedOut`) keeps the DIE but likewise gets no location, without
/// the declaration flag.
struct VarDie<'a> {
    name: Option<&'a str>,
    decl: Option<Location>,
    debug_ty: Option<DebugTypeId>,
    loc: Option<VarLoc>,
    external: bool,
}

impl VarDie<'_> {
    fn from_var(var: &VarDebug, external: bool) -> VarDie<'_> {
        VarDie {
            name: var.name.as_deref(),
            decl: var.decl,
            debug_ty: var.debug_ty,
            loc: Some(var.loc),
            external,
        }
    }
}

/// Where a DIE's types and file indices come from. Shared by every
/// variable emitted into one unit so the writers need only the DIE
/// parent and the mutable type cache.
#[derive(Clone, Copy)]
pub(super) struct DieCtx<'a> {
    pub(super) root: UnitEntryId,
    pub(super) file_ids: &'a [Option<FileId>],
    pub(super) types: &'a [DebugType],
    pub(super) data_sym: &'a dyn Fn(mir::Global) -> Option<usize>,
}

fn emit_var(unit: &mut Unit, parent: UnitEntryId, tag: DwTag, var: VarDie<'_>, ctx: &DieCtx<'_>, type_cache: &mut [Option<UnitEntryId>]) {
    let declaration = var.loc.is_none();
    let location = var.loc.and_then(|loc| location_expr(loc, ctx.data_sym));
    let die = unit.add(parent, tag);
    let ty = var.debug_ty.and_then(|id| ty_die(unit, ctx.root, type_cache, ctx.types, id));
    set_type(unit, die, ty);
    if let Some(name) = var.name {
        set_name(unit, die, name);
    }
    set_decl(unit, die, var.decl, ctx.file_ids);
    let entry = unit.get_mut(die);
    if let Some(expr) = location {
        entry.set(DW_AT_location, AttributeValue::Exprloc(expr));
    } else if declaration {
        entry.set(DW_AT_declaration, AttributeValue::Flag(true));
    }
    if var.external {
        entry.set(DW_AT_external, AttributeValue::Flag(true));
    }
}

/// Location expression for one variable home: `DW_OP_fbreg` into its
/// slot or `DW_OP_addr` of its data symbol. `None` (an optimized-out
/// home, or a data symbol that never got one) emits no `DW_AT_location`.
pub(super) fn location_expr(loc: VarLoc, data_sym: &dyn Fn(mir::Global) -> Option<usize>) -> Option<Expression> {
    let mut expr = Expression::new();
    match loc {
        VarLoc::Fbreg(off) => {
            expr.op_fbreg(off);
            Some(expr)
        }
        VarLoc::Static(global) => {
            let idx = data_sym(global)?;
            expr.op_addr(Address::Symbol { symbol: idx, addend: 0 });
            Some(expr)
        }
        VarLoc::OptimizedOut => None,
    }
}

/// `DW_AT_frame_base` expression for the anchor the backend selected.
fn frame_base_expr(frame_base: FrameBase) -> Expression {
    let mut expr = Expression::new();
    match frame_base {
        FrameBase::CallFrameCfa => expr.op(DW_OP_call_frame_cfa),
        FrameBase::Register { register, offset } => expr.op_breg(gimli::Register(register), offset),
    }
    expr
}

/// PC range of one scope: the extent of rows whose (start-only)
/// locations lie within the scope's location range. `None` when the
/// scope generated no code.
fn scope_range(scope: &ScopeDebug, rows: &[(u32, u32, Option<Location>)]) -> Option<(u32, u32)> {
    let mut start = u32::MAX;
    let mut end = 0u32;
    for (s, e, loc) in rows {
        let Some(loc) = loc else { continue };
        if loc.file != scope.start.file {
            continue;
        }
        if (loc.line, loc.column) >= (scope.start.line, scope.start.column) && (loc.line, loc.column) <= (scope.end.line, scope.end.column) {
            start = start.min(*s);
            end = end.max(*e);
        }
    }
    if end > start { Some((start, end)) } else { None }
}

struct ScopeCtx<'a> {
    die: DieCtx<'a>,
    rows: &'a [(u32, u32, Option<Location>)],
    sym_idx: usize,
}

/// Emit one scope level's children under `parent`: ranged scopes become
/// lexical-block DIEs, scopes that generated no code hoist their
/// variables and ranged descendants into `parent`.
fn emit_scopes(unit: &mut Unit, parent: UnitEntryId, type_cache: &mut [Option<UnitEntryId>], ctx: &ScopeCtx<'_>, scopes: &[ScopeDebug]) {
    for scope in scopes {
        let target = match scope_range(scope, ctx.rows) {
            Some((start, end)) => {
                let die = unit.add(parent, DW_TAG_lexical_block);
                let entry = unit.get_mut(die);
                entry.set(
                    DW_AT_low_pc,
                    AttributeValue::Address(Address::Symbol {
                        symbol: ctx.sym_idx,
                        addend: i64::from(start),
                    }),
                );
                entry.set(DW_AT_high_pc, AttributeValue::Udata(u64::from(end - start)));
                die
            }
            None => parent,
        };
        for var in &scope.vars {
            emit_var(unit, target, DW_TAG_variable, VarDie::from_var(var, false), &ctx.die, type_cache);
        }
        emit_scopes(unit, target, type_cache, ctx, &scope.children);
    }
}

/// `DW_TAG_variable` record for one file-scope object.
pub(super) fn emit_global(unit: &mut Unit, parent: UnitEntryId, global: &GlobalDebug, ctx: &DieCtx<'_>, type_cache: &mut [Option<UnitEntryId>]) {
    let var = VarDie {
        name: global.name.as_deref(),
        decl: global.decl,
        debug_ty: global.debug_ty,
        loc: global.data.map(VarLoc::Static),
        external: global.external,
    };
    emit_var(unit, parent, DW_TAG_variable, var, ctx, type_cache);
}

/// Emit a function's `DW_TAG_subprogram` DIE: identity, address range,
/// frame base, then parameters, locals, and lexical blocks.
pub(super) fn emit_subprogram(
    unit: &mut Unit,
    root: UnitEntryId,
    sym_idx: usize,
    func: &FuncDebug,
    frame_base: FrameBase,
    ctx: &DieCtx<'_>,
    rows: &[(u32, u32, Option<Location>)],
    type_cache: &mut [Option<UnitEntryId>],
) {
    let die = unit.add(root, DW_TAG_subprogram);
    set_name(unit, die, &func.name);
    set_decl(unit, die, func.decl, ctx.file_ids);
    {
        let entry = unit.get_mut(die);
        entry.set(DW_AT_low_pc, AttributeValue::Address(Address::Symbol { symbol: sym_idx, addend: 0 }));
        entry.set(DW_AT_high_pc, AttributeValue::Udata(u64::from(func.size)));
        entry.set(DW_AT_frame_base, AttributeValue::Exprloc(frame_base_expr(frame_base)));
    }
    if func.external {
        set_flag(unit, die, DW_AT_external);
    }
    // Parameters in order, then body-level variables, then nested
    // lexical blocks.
    for param in &func.params {
        emit_var(unit, die, DW_TAG_formal_parameter, VarDie::from_var(param, false), ctx, type_cache);
    }
    for var in &func.vars {
        emit_var(unit, die, DW_TAG_variable, VarDie::from_var(var, false), ctx, type_cache);
    }
    let scope_ctx = ScopeCtx { die: *ctx, rows, sym_idx };
    emit_scopes(unit, die, type_cache, &scope_ctx, &func.scopes);
}

#[cfg(test)]
mod tests {
    use glcc_mir as mir;
    use glcc_mir::debug::Location;

    use super::*;

    fn loc(line: u32) -> Location {
        Location { file: 0, line, column: 1 }
    }

    fn scope(start: Location, end: Location) -> ScopeDebug {
        ScopeDebug {
            start,
            end,
            vars: vec![],
            children: vec![],
        }
    }

    #[test]
    fn location_expressions_follow_the_home() {
        let no_symbol = |_: mir::Global| None;
        let symbol = |_: mir::Global| Some(3);
        assert!(location_expr(VarLoc::Fbreg(-8), &no_symbol).is_some());
        assert!(location_expr(VarLoc::Static(mir::Global::new(0)), &no_symbol).is_none());
        assert!(location_expr(VarLoc::Static(mir::Global::new(0)), &symbol).is_some());
        assert!(location_expr(VarLoc::OptimizedOut, &symbol).is_none());
    }

    #[test]
    fn scope_range_is_the_extent_of_covering_rows() {
        let rows = vec![(0, 4, Some(loc(5))), (4, 8, Some(loc(7))), (8, 12, Some(loc(20)))];
        assert_eq!(scope_range(&scope(loc(4), loc(8)), &rows), Some((0, 8)));
        assert_eq!(scope_range(&scope(loc(6), loc(6)), &rows), None);
        assert_eq!(scope_range(&scope(loc(30), loc(40)), &rows), None);
    }

    #[test]
    fn scope_range_ignores_other_files_and_empty_spans() {
        let other_file = Location { file: 1, line: 5, column: 1 };
        let rows = vec![(0, 4, Some(other_file)), (4, 4, Some(loc(5)))];
        assert_eq!(scope_range(&scope(loc(4), loc(8)), &rows), None);
    }
}
