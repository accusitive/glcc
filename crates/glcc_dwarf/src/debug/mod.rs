//! Lowered debug records and the DWARF writer.
//!
//! [`LoweredDebug`] is what a backend hands over once every function
//! and data object exists: interned source locations, one [`FuncDebug`]
//! per defined function (machine size, source map, frame-relative
//! variable homes), and module-level [`GlobalDebug`] records.
//! [`build_sections`] turns them, plus the MIR module's C-free file and
//! type tables, into `.debug_*` section bytes and relocations.
//!
//! The writer is split by concern: [`lines`] owns the line program and
//! file table, [`types`] the type DIE tree, [`vars`] variables and
//! lexical blocks, [`section`] the section/relocation plumbing, and
//! [`attrs`] the repeated DIE-attribute sequences.

use std::collections::HashMap;

use gimli::write::{AttributeValue, DwarfUnit, Sections};
use gimli::{Encoding, Format};
use glcc_mir as mir;
use glcc_mir::debug::Location;

mod attrs;
mod lines;
mod section;
mod types;
mod vars;

pub use section::{DebugOutputSection, DebugReloc, DebugRelocTarget, DwarfSections, emit_with_debug};

use section::DebugSection;
use vars::DieCtx;

/// One machine-code range of a function and the source location index
/// it maps to. Sorted by `start`; offsets are relative to the function
/// symbol, so they survive PIE and ASLR.
#[derive(Debug, Clone, Copy)]
pub struct SrcLocRow {
    pub start: u32,
    pub end: u32,
    /// Index into `LoweredDebug::locations`; 0 means "no location".
    pub loc: u32,
}

/// One defined function's debug record. `name` is both the source
/// spelling and the object symbol the line rows and `DW_AT_low_pc`
/// reference.
#[derive(Debug, Clone)]
pub struct FuncDebug {
    pub name: String,
    pub decl: Option<Location>,
    pub size: u32,
    pub srclocs: Vec<SrcLocRow>,
    /// Whether the function has external linkage (`DW_AT_external`).
    pub external: bool,
    /// Parameters in declaration order (`DW_TAG_formal_parameter`).
    pub params: Vec<VarDebug>,
    /// Body-level variables (whole-subprogram range).
    pub vars: Vec<VarDebug>,
    /// Nested lexical blocks; PC ranges are resolved at emission from
    /// the function's source map.
    pub scopes: Vec<ScopeDebug>,
}

/// One variable or parameter with a resolved home.
#[derive(Debug, Clone)]
pub struct VarDebug {
    pub name: Option<String>,
    pub decl: Option<Location>,
    pub debug_ty: Option<mir::debug::DebugTypeId>,
    pub loc: VarLoc,
}

/// Where a variable lives: a frame-base-relative offset for automatics
/// homed in explicit stack slots, a data symbol for globals and
/// block-scope statics, or nowhere describable.
#[derive(Debug, Clone, Copy)]
pub enum VarLoc {
    /// Offset from the frame base (`DW_OP_fbreg`): the CFA by default,
    /// or a frame-pointer register when the backend selects one.
    Fbreg(i64),
    /// Link-time address (`DW_OP_addr` against the data symbol).
    Static(mir::Global),
    /// The variable exists in the source but has no home in the emitted
    /// code: its slot was promoted and folded away, or its value lives
    /// only in registers. The DIE keeps the name and type but carries no
    /// location, which is how debuggers spell "optimized out" — and it
    /// keeps `ptype`/`print sizeof` working.
    OptimizedOut,
}

/// One lexical block before PC-range resolution.
#[derive(Debug, Clone)]
pub struct ScopeDebug {
    pub start: Location,
    pub end: Location,
    pub vars: Vec<VarDebug>,
    pub children: Vec<ScopeDebug>,
}

/// One module-level object.
#[derive(Debug, Clone)]
pub struct GlobalDebug {
    pub name: Option<String>,
    pub decl: Option<Location>,
    pub debug_ty: Option<mir::debug::DebugTypeId>,
    /// Link-time home; `None` for an `extern` declaration with no
    /// storage in this module, emitted as `DW_AT_declaration` without
    /// a location.
    pub data: Option<mir::Global>,
    pub external: bool,
}

/// How a backend anchors `DW_AT_frame_base`. `DW_OP_fbreg` offsets in
/// [`VarLoc::Fbreg`] are relative to this.
#[derive(Debug, Clone, Copy, Default)]
pub enum FrameBase {
    /// `DW_OP_call_frame_cfa`: the usual choice when unwind CFI exists.
    #[default]
    CallFrameCfa,
    /// `DW_OP_breg<register> <offset>`, for backends that keep a frame
    /// pointer but do not emit unwind tables (the native backend).
    Register { register: u16, offset: i64 },
}

/// Everything lowered during one module's code generation.
#[derive(Debug, Default)]
pub struct LoweredDebug {
    /// Location table; index 0 is the "no location" slot.
    locations: Vec<Option<Location>>,
    loc_index: HashMap<Location, u32>,
    /// Anchor for `DW_OP_fbreg` offsets. Defaults to the CFA.
    pub frame_base: FrameBase,
    pub funcs: Vec<FuncDebug>,
    pub globals: Vec<GlobalDebug>,
}

impl LoweredDebug {
    pub fn new() -> Self {
        Self {
            locations: vec![None],
            ..Default::default()
        }
    }

    /// Intern one source location, `None` becoming index 0 (the
    /// `SourceLoc::default()` Cranelift uses for "no location").
    pub fn intern_location(&mut self, loc: Option<Location>) -> u32 {
        let Some(loc) = loc else { return 0 };
        if let Some(&index) = self.loc_index.get(&loc) {
            return index;
        }
        let index = self.locations.len() as u32;
        self.locations.push(Some(loc));
        self.loc_index.insert(loc, index);
        index
    }

    /// The location behind one interned index, if any.
    pub fn location(&self, index: u32) -> Option<Location> {
        self.locations.get(index as usize).copied().flatten()
    }
}

/// gimli symbol indices for one unit: functions first (line rows and
/// subprogram addresses use these positions), then every referenced
/// data symbol appended on first use.
struct SymbolTable {
    names: Vec<String>,
    data: Vec<(mir::Global, usize)>,
}

impl SymbolTable {
    fn new(debug: &LoweredDebug, module: &mir::Module) -> Self {
        let mut table = SymbolTable {
            names: debug.funcs.iter().map(|f| f.name.clone()).collect(),
            data: Vec::new(),
        };
        // Pre-resolve every referenced data symbol (globals plus static
        // homes) so later lookups never mutate the symbol table.
        let mut referenced: Vec<mir::Global> = debug.globals.iter().filter_map(|g| g.data).collect();
        for func in &debug.funcs {
            for var in func.params.iter().chain(func.vars.iter()) {
                if let VarLoc::Static(global) = var.loc {
                    referenced.push(global);
                }
            }
            for block in &func.scopes {
                collect_scope_globals(block, &mut referenced);
            }
        }
        for global in referenced {
            table.intern_data(global, module);
        }
        table
    }

    /// gimli index for one data symbol, appending on first use.
    fn intern_data(&mut self, global: mir::Global, module: &mir::Module) -> Option<usize> {
        if let Some((_, idx)) = self.data.iter().find(|(g, _)| *g == global) {
            return Some(*idx);
        }
        let name = &module.globals.get(global)?.name;
        let idx = self.names.len();
        self.names.push(name.clone());
        self.data.push((global, idx));
        Some(idx)
    }

    fn data_index(&self, global: mir::Global) -> Option<usize> {
        self.data.iter().find(|(g, _)| *g == global).map(|(_, i)| *i)
    }

    fn names(&self) -> &[String] {
        &self.names
    }
}

fn collect_scope_globals(scope: &ScopeDebug, out: &mut Vec<mir::Global>) {
    for var in &scope.vars {
        if let VarLoc::Static(global) = var.loc {
            out.push(global);
        }
    }
    for child in &scope.children {
        collect_scope_globals(child, out);
    }
}

/// Compile unit name: the first function's source file, else the first
/// global's, else a placeholder.
fn cu_name(debug: &LoweredDebug, module: &mir::Module) -> String {
    debug
        .funcs
        .first()
        .and_then(|f| f.decl)
        .and_then(|loc| module.files.get(loc.file as usize))
        .or_else(|| debug.globals.first().and_then(|g| g.decl).and_then(|loc| module.files.get(loc.file as usize)))
        .map(|f| f.path.clone())
        .unwrap_or_else(|| "glcc".to_string())
}

/// Build `.debug_*` sections: line table, a compile unit with
/// subprograms (parameters, scoped variables), file-scope variables,
/// and the deduplicated type tree. Symbol references are reported by
/// name, so the result is independent of the object writer.
pub fn build_sections(debug: &LoweredDebug, module: &mir::Module) -> DwarfSections {
    if debug.funcs.is_empty() && debug.globals.is_empty() {
        return DwarfSections::default();
    }

    let symbols = SymbolTable::new(debug, module);
    let endian = gimli::RunTimeEndian::Little;
    let encoding = Encoding {
        format: Format::Dwarf32,
        version: 4,
        address_size: 8,
    };
    let comp_dir = lines::comp_dir_string();
    let mut file_ids: Vec<Option<gimli::write::FileId>> = vec![None; module.files.len()];
    let line_prog = lines::build_line_program(debug, module, encoding, &comp_dir, &mut file_ids);

    // DIE tree: compile unit, file-scope variables, one subprogram per
    // function (parameters, body variables, lexical blocks), and the
    // deduplicated type tree. The line program moves into the unit
    // after emission (file ids are just indices until then).
    let mut dwarf = DwarfUnit::new(encoding);
    let root = dwarf.unit.root();
    {
        use gimli::constants::*;
        let root_die = dwarf.unit.get_mut(root);
        root_die.set(DW_AT_name, AttributeValue::String(cu_name(debug, module).as_bytes().to_vec()));
        root_die.set(DW_AT_comp_dir, AttributeValue::String(comp_dir.as_bytes().to_vec()));
        root_die.set(DW_AT_producer, AttributeValue::String(b"glcc".to_vec()));
        root_die.set(DW_AT_language, AttributeValue::Language(DW_LANG_C));
    }
    // Shared type cache for the whole unit: identical table entries
    // reuse one DIE no matter which variable references them.
    let mut type_cache: Vec<Option<gimli::write::UnitEntryId>> = vec![None; module.debug_types.len()];
    // Data-symbol resolver for `DW_OP_addr` locations. Symbols were
    // pre-resolved above, so this never mutates.
    let data_sym = |global: mir::Global| symbols.data_index(global);
    let ctx = DieCtx {
        root,
        file_ids: &file_ids,
        types: &module.debug_types,
        data_sym: &data_sym,
    };
    for global in &debug.globals {
        vars::emit_global(&mut dwarf.unit, root, global, &ctx, &mut type_cache);
    }
    for (sym_idx, func) in debug.funcs.iter().enumerate() {
        let rows = lines::resolve_rows(debug, func);
        vars::emit_subprogram(&mut dwarf.unit, root, sym_idx, func, debug.frame_base, &ctx, &rows, &mut type_cache);
    }

    // The line program moves in last; file ids were plain indices until now.
    dwarf.unit.line_program = line_prog;

    let mut sections = Sections::new(DebugSection::new(endian));
    dwarf.write(&mut sections).expect("DWARF emission failed");
    section::assemble(sections, symbols.names())
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use gimli::read::AttributeValue as ReadAttr;
    use gimli::{LittleEndian, Reader, constants::*};
    use glcc_mir::debug::{BaseEncoding, DebugType, Location, Member, MemberLocation};

    use super::*;

    fn fixture() -> (LoweredDebug, mir::Module) {
        let mut module = mir::Module::new();
        module.files.push(mir::File { path: "src/main.c".into() });
        module.debug_types.push(DebugType::Base {
            name: "int".into(),
            encoding: BaseEncoding::Signed,
            size: 4,
            bit_size: None,
        });
        module.debug_types.push(DebugType::Pointer { pointee: Some(0) });
        module.debug_types.push(DebugType::Struct {
            name: Some("S".into()),
            is_union: false,
            size: 4,
            declaration: false,
            members: vec![Member {
                name: Some("a".into()),
                ty: 0,
                location: MemberLocation::Byte(0),
            }],
        });
        let global = module.push_global("g", mir::Ty::int(32), None);

        let mut debug = LoweredDebug::new();
        let open = Location { file: 0, line: 3, column: 1 };
        let close = Location { file: 0, line: 9, column: 5 };
        let open_row = debug.intern_location(Some(open));
        let close_row = debug.intern_location(Some(close));
        debug.funcs.push(FuncDebug {
            name: "main".into(),
            decl: Some(open),
            size: 16,
            srclocs: vec![
                SrcLocRow { start: 0, end: 8, loc: open_row },
                SrcLocRow {
                    start: 8,
                    end: 16,
                    loc: close_row,
                },
            ],
            external: true,
            params: vec![VarDebug {
                name: Some("argc".into()),
                decl: Some(open),
                debug_ty: Some(0),
                loc: VarLoc::Fbreg(-4),
            }],
            vars: vec![
                VarDebug {
                    name: Some("local".into()),
                    decl: Some(open),
                    debug_ty: Some(1),
                    loc: VarLoc::Fbreg(-16),
                },
                VarDebug {
                    name: Some("stat".into()),
                    decl: Some(close),
                    debug_ty: Some(0),
                    loc: VarLoc::Static(global),
                },
            ],
            scopes: vec![ScopeDebug {
                start: open,
                end: close,
                vars: vec![VarDebug {
                    name: Some("folded".into()),
                    decl: Some(close),
                    debug_ty: Some(2),
                    loc: VarLoc::OptimizedOut,
                }],
                children: vec![],
            }],
        });
        debug.globals.push(GlobalDebug {
            name: Some("g".into()),
            decl: Some(open),
            debug_ty: Some(0),
            data: Some(global),
            external: true,
        });
        (debug, module)
    }

    fn section<'a>(built: &'a DwarfSections, name: &str) -> &'a [u8] {
        built
            .sections
            .iter()
            .find(|section| section.name == name)
            .unwrap_or_else(|| panic!("missing {name}"))
            .data
            .as_slice()
    }

    struct Die {
        tag: DwTag,
        name: Option<String>,
        location: Option<Vec<u8>>,
        has_low_pc: bool,
        has_high_pc: bool,
        has_frame_base: bool,
        has_decl_file: bool,
        has_decl_line: bool,
        has_declaration: bool,
        has_external: bool,
        byte_size: Option<u64>,
        has_data_member_location: bool,
    }

    fn string(bytes: &gimli::EndianSlice<'_, LittleEndian>) -> String {
        String::from_utf8_lossy(&bytes.to_slice().unwrap()).into_owned()
    }

    fn dies(built: &DwarfSections) -> Vec<Die> {
        let debug_abbrev = gimli::DebugAbbrev::new(section(built, ".debug_abbrev"), LittleEndian);
        let debug_info = gimli::DebugInfo::new(section(built, ".debug_info"), LittleEndian);
        let mut out = Vec::new();
        let mut units = debug_info.units();
        while let Some(unit) = units.next().unwrap() {
            let abbrevs = unit.abbreviations(&debug_abbrev).unwrap();
            let mut cursor = unit.entries(&abbrevs);
            while let Some(entry) = cursor.next_dfs().unwrap() {
                let value = |at| entry.attr_value(at);
                out.push(Die {
                    tag: entry.tag(),
                    name: match value(DW_AT_name) {
                        Some(ReadAttr::String(bytes)) => Some(string(&bytes)),
                        _ => None,
                    },
                    location: match value(DW_AT_location) {
                        Some(ReadAttr::Exprloc(bytes)) => Some(bytes.0.to_slice().unwrap().into_owned()),
                        _ => None,
                    },
                    has_low_pc: value(DW_AT_low_pc).is_some(),
                    has_high_pc: value(DW_AT_high_pc).is_some(),
                    has_frame_base: value(DW_AT_frame_base).is_some(),
                    has_decl_file: value(DW_AT_decl_file).is_some(),
                    has_decl_line: value(DW_AT_decl_line).is_some(),
                    has_declaration: value(DW_AT_declaration).is_some(),
                    has_external: value(DW_AT_external).is_some(),
                    byte_size: match value(DW_AT_byte_size) {
                        Some(ReadAttr::Udata(size)) => Some(size),
                        _ => None,
                    },
                    has_data_member_location: value(DW_AT_data_member_location).is_some(),
                });
            }
        }
        out
    }

    fn find<'a>(dies: &'a [Die], tag: DwTag, name: &str) -> &'a Die {
        dies.iter()
            .find(|die| die.tag == tag && die.name.as_deref() == Some(name))
            .unwrap_or_else(|| panic!("missing {tag:?} {name}"))
    }

    #[test]
    fn empty_records_emit_no_sections() {
        let built = build_sections(&LoweredDebug::new(), &mir::Module::new());
        assert!(built.sections.is_empty());
        assert!(built.relocs.is_empty());
    }

    #[test]
    fn compile_unit_header_is_dwarf4() {
        let (debug, module) = fixture();
        let built = build_sections(&debug, &module);
        let debug_info = gimli::DebugInfo::new(section(&built, ".debug_info"), LittleEndian);
        let unit = debug_info.units().next().unwrap().unwrap();
        let encoding = unit.encoding();
        assert_eq!(encoding.version, 4);
        assert_eq!(encoding.address_size, 8);
        assert_eq!(encoding.format, Format::Dwarf32);

        let all = dies(&built);
        let cu = &all[0];
        assert_eq!(cu.tag, DW_TAG_compile_unit);
        assert_eq!(cu.name.as_deref(), Some("src/main.c"));
    }

    #[test]
    fn die_tree_keeps_types_variables_and_scopes() {
        let (debug, module) = fixture();
        let built = build_sections(&debug, &module);
        let all = dies(&built);

        let main = find(&all, DW_TAG_subprogram, "main");
        assert!(main.has_low_pc && main.has_high_pc && main.has_frame_base);
        assert!(main.has_external && main.has_decl_file && main.has_decl_line);

        let argc = find(&all, DW_TAG_formal_parameter, "argc");
        assert_eq!(argc.location.as_ref().map(|loc| loc[0]), Some(DW_OP_fbreg.0));
        assert!(argc.has_decl_file && argc.has_decl_line);

        let local = find(&all, DW_TAG_variable, "local");
        assert_eq!(local.location.as_ref().map(|loc| loc[0]), Some(DW_OP_fbreg.0));

        let stat = find(&all, DW_TAG_variable, "stat");
        assert_eq!(stat.location.as_ref().map(|loc| loc[0]), Some(DW_OP_addr.0));

        let global = find(&all, DW_TAG_variable, "g");
        assert_eq!(global.location.as_ref().map(|loc| loc[0]), Some(DW_OP_addr.0));
        assert!(global.has_external);

        let folded = find(&all, DW_TAG_variable, "folded");
        assert!(folded.location.is_none(), "optimized-out variable keeps its name/type but no location");
        assert!(!folded.has_declaration);

        let block = all.iter().find(|die| die.tag == DW_TAG_lexical_block).expect("lexical block");
        assert!(block.has_low_pc && block.has_high_pc);

        let structure = find(&all, DW_TAG_structure_type, "S");
        assert_eq!(structure.byte_size, Some(4));
        let member = find(&all, DW_TAG_member, "a");
        assert!(member.has_data_member_location);
    }

    #[test]
    fn line_table_covers_the_function() {
        let (debug, module) = fixture();
        let built = build_sections(&debug, &module);
        let program = gimli::DebugLine::new(section(&built, ".debug_line"), LittleEndian)
            .program(gimli::DebugLineOffset(0), 8, None, None)
            .unwrap();
        assert_eq!(program.header().version(), 4);
        assert_eq!(program.header().file_names().len(), 1);
        let (program, sequences) = program.sequences().unwrap();
        assert_eq!(sequences.len(), 1);
        assert_eq!((sequences[0].start, sequences[0].end), (0, 16));

        let mut rows = program.resume_from(&sequences[0]);
        let (_, prologue) = rows.next_row().unwrap().unwrap();
        assert_eq!(prologue.address(), 0);
        assert!(!prologue.is_stmt());
        assert_eq!(prologue.line(), NonZeroU64::new(3));

        let (_, first) = rows.next_row().unwrap().unwrap();
        assert_eq!(first.address(), 0);
        assert!(first.is_stmt());
        let (_, second) = rows.next_row().unwrap().unwrap();
        assert_eq!(second.address(), 8);
        assert_eq!(second.line(), NonZeroU64::new(9));
    }

    #[test]
    fn relocations_name_functions_and_data() {
        let (debug, module) = fixture();
        let built = build_sections(&debug, &module);
        let has_symbol = |name| built.relocs.iter().any(|reloc| matches!(&reloc.target, DebugRelocTarget::Symbol(sym) if sym == name));
        assert!(has_symbol("main"));
        assert!(has_symbol("g"));
        assert!(built.relocs.iter().any(|reloc| matches!(reloc.target, DebugRelocTarget::Section(".debug_abbrev"))));
    }

    #[test]
    fn build_is_deterministic() {
        let (debug, module) = fixture();
        let first = build_sections(&debug, &module);
        let second = build_sections(&debug, &module);
        assert_eq!(first.sections.len(), second.sections.len());
        for (a, b) in first.sections.iter().zip(&second.sections) {
            assert_eq!(a.name, b.name);
            assert_eq!(a.data, b.data);
            assert_eq!(a.align, b.align);
        }
        assert_eq!(first.relocs.len(), second.relocs.len());
        for (a, b) in first.relocs.iter().zip(&second.relocs) {
            assert_eq!((a.section, a.offset, a.size, a.addend), (b.section, b.offset, b.size, b.addend));
        }
    }
}
