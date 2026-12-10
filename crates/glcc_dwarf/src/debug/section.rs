//! `.debug_*` section output: the gimli writer, relocation translation,
//! and appending to an `object` product.

use std::collections::HashMap;

use gimli::SectionId;
use gimli::write::{EndianVec, RelocateWriter, Relocation, RelocationTarget, Sections};
use object::write::{Object, SectionKind};
use object::{RelocationEncoding, RelocationKind};

use super::build_sections;

#[derive(Clone)]
pub(super) struct DebugSection {
    writer: EndianVec<gimli::RunTimeEndian>,
    relocations: Vec<Relocation>,
}

impl DebugSection {
    pub(super) fn new(endian: gimli::RunTimeEndian) -> Self {
        Self {
            writer: EndianVec::new(endian),
            relocations: Vec::new(),
        }
    }
}

impl RelocateWriter for DebugSection {
    type Writer = EndianVec<gimli::RunTimeEndian>;

    fn writer(&self) -> &Self::Writer {
        &self.writer
    }

    fn writer_mut(&mut self) -> &mut Self::Writer {
        &mut self.writer
    }

    fn relocate(&mut self, relocation: Relocation) {
        self.relocations.push(relocation);
    }
}

/// One `.debug_*` section ready to be placed in an object file.
#[derive(Debug, Clone)]
pub struct DebugOutputSection {
    pub name: &'static str,
    pub data: Vec<u8>,
    pub align: u64,
}

/// Where one relocation field points. Symbols are named so backends
/// can resolve them in their own symbol tables.
#[derive(Debug, Clone)]
pub enum DebugRelocTarget {
    Symbol(String),
    /// Another debug section, by name (section-relative reference).
    Section(&'static str),
}

/// One relocation in a [`DebugOutputSection`].
#[derive(Debug, Clone)]
pub struct DebugReloc {
    /// Index into [`DwarfSections::sections`].
    pub section: usize,
    pub offset: u64,
    pub size: u8,
    pub addend: i64,
    pub target: DebugRelocTarget,
}

/// The generated `.debug_*` sections and their relocations.
#[derive(Debug, Default)]
pub struct DwarfSections {
    pub sections: Vec<DebugOutputSection>,
    pub relocs: Vec<DebugReloc>,
}

/// gimli sections in emission order, with their ELF names.
fn parts(sections: Sections<DebugSection>) -> [(SectionId, &'static str, DebugSection); 10] {
    [
        (SectionId::DebugAbbrev, ".debug_abbrev", sections.debug_abbrev.0),
        (SectionId::DebugInfo, ".debug_info", sections.debug_info.0),
        (SectionId::DebugLine, ".debug_line", sections.debug_line.0),
        (SectionId::DebugLineStr, ".debug_line_str", sections.debug_line_str.0),
        (SectionId::DebugRanges, ".debug_ranges", sections.debug_ranges.0),
        (SectionId::DebugRngLists, ".debug_rnglists", sections.debug_rnglists.0),
        (SectionId::DebugLoc, ".debug_loc", sections.debug_loc.0),
        (SectionId::DebugLocLists, ".debug_loclists", sections.debug_loclists.0),
        (SectionId::DebugStr, ".debug_str", sections.debug_str.0),
        (SectionId::DebugFrame, ".debug_frame", sections.debug_frame.0),
    ]
}

/// Copy gimli's sections into the backend-neutral output form, resolving
/// symbol relocations against `symbols`.
pub(super) fn assemble(sections: Sections<DebugSection>, symbols: &[String]) -> DwarfSections {
    let parts = parts(sections);

    // Create output sections for non-empty data first, so section
    // relocations always have a target to point at. Empty targets are
    // added lazily below.
    let mut out = DwarfSections::default();
    let mut map: HashMap<SectionId, usize> = HashMap::new();
    for (id, name, part) in &parts {
        if part.writer.slice().is_empty() {
            continue;
        }
        map.insert(*id, out.sections.len());
        out.sections.push(DebugOutputSection {
            name,
            data: part.writer.slice().to_vec(),
            align: 1,
        });
    }
    for (id, _name, part) in &parts {
        let Some(&section) = map.get(id) else {
            continue;
        };
        for reloc in &part.relocations {
            // References between debug sections (abbrev offsets, string
            // offsets, line-program offsets) are section-relative;
            // symbol references (function and data addresses) are named.
            let target = match reloc.target {
                RelocationTarget::Symbol(idx) => match symbols.get(idx) {
                    Some(name) => DebugRelocTarget::Symbol(name.clone()),
                    None => continue,
                },
                RelocationTarget::Section(target_id) => {
                    let section = *map.entry(target_id).or_insert_with(|| {
                        out.sections.push(DebugOutputSection {
                            name: target_id.name(),
                            data: Vec::new(),
                            align: 1,
                        });
                        out.sections.len() - 1
                    });
                    DebugRelocTarget::Section(out.sections[section].name)
                }
            };
            out.relocs.push(DebugReloc {
                section,
                offset: reloc.offset as u64,
                size: reloc.size,
                addend: reloc.addend,
                target,
            });
        }
    }
    out
}

/// Append [`build_sections`] output to an `object` product. This is the
/// Cranelift backend's path; the native backend adds the same sections
/// to its glasm module directly.
pub fn emit_with_debug(object: &mut Object, debug: &super::LoweredDebug, module: &glcc_mir::Module) {
    let built = build_sections(debug, module);
    append_debug_sections(object, &built);
}

fn append_debug_sections(object: &mut Object, built: &DwarfSections) {
    // Create object sections first, so section relocations always have
    // a section symbol to point at.
    let mut map: HashMap<&'static str, object::write::SectionId> = HashMap::new();
    for section in &built.sections {
        let obj_id = object.add_section(Vec::new(), section.name.as_bytes().to_vec(), SectionKind::Debug);
        object.append_section_data(obj_id, &section.data, section.align.max(1));
        map.insert(section.name, obj_id);
    }
    for reloc in &built.relocs {
        let Some(&obj_id) = built.sections.get(reloc.section).and_then(|section| map.get(section.name)) else {
            continue;
        };
        // References between debug sections are section-relative;
        // symbol references (function addresses) are absolute.
        //
        // COFF encodes those section-relative references as `SECREL`.
        // Wider absolute relocations would both encode the wrong value
        // and make MSVC's linker reject the object (LNK2017, "ADDR32
        // relocation ... invalid"). ELF keeps absolute references to
        // section symbols: non-allocated sections link at address zero,
        // so the value lands on the offset — and the ELF writer has no
        // `SECREL` equivalent.
        let coff = matches!(object.format(), object::BinaryFormat::Coff);
        let (target, kind) = match &reloc.target {
            DebugRelocTarget::Symbol(name) => match object.symbol_id(name.as_bytes()) {
                Some(sym) => (sym, RelocationKind::Absolute),
                None => continue,
            },
            DebugRelocTarget::Section(name) => {
                // Lazily create empty targets (e.g. an empty
                // `.debug_line_str` under DWARF-4): the relocation still
                // needs a section symbol.
                let obj_id = match map.get(name) {
                    Some(&obj_id) => obj_id,
                    None => {
                        let obj_id = object.add_section(Vec::new(), name.as_bytes().to_vec(), SectionKind::Debug);
                        map.insert(name, obj_id);
                        obj_id
                    }
                };
                let kind = if coff { RelocationKind::SectionOffset } else { RelocationKind::Absolute };
                (object.section_symbol(obj_id), kind)
            }
        };
        let flags = object::RelocationFlags::Generic {
            kind,
            encoding: RelocationEncoding::Generic,
            size: reloc.size * 8,
        };
        object
            .add_relocation(
                obj_id,
                object::write::Relocation {
                    offset: reloc.offset,
                    symbol: target,
                    addend: reloc.addend,
                    flags,
                },
            )
            .expect("debug relocation failed");
    }
}

#[cfg(test)]
mod tests {
    use glcc_mir as mir;
    use glcc_mir::debug::{BaseEncoding, DebugType, Location};
    use object::read::{Object as _, ObjectSection as _};
    use object::write::{Object, Symbol, SymbolSection};
    use object::{Architecture, BinaryFormat, Endianness, SymbolFlags, SymbolKind, SymbolScope};

    use super::*;
    use crate::debug::{FuncDebug, LoweredDebug, SrcLocRow, VarDebug, VarLoc};

    fn fixture() -> (LoweredDebug, mir::Module) {
        let mut module = mir::Module::new();
        module.files.push(mir::File { path: "main.c".into() });
        module.debug_types.push(DebugType::Base {
            name: "int".into(),
            encoding: BaseEncoding::Signed,
            size: 4,
            bit_size: None,
        });
        let mut debug = LoweredDebug::new();
        let at = Location { file: 0, line: 1, column: 1 };
        let row = debug.intern_location(Some(at));
        debug.funcs.push(FuncDebug {
            name: "main".into(),
            decl: Some(at),
            size: 2,
            srclocs: vec![SrcLocRow { start: 0, end: 2, loc: row }],
            external: true,
            params: vec![VarDebug {
                name: Some("x".into()),
                decl: Some(at),
                debug_ty: Some(0),
                loc: VarLoc::Fbreg(-4),
            }],
            vars: vec![],
            scopes: vec![],
        });
        (debug, module)
    }

    #[test]
    fn emit_with_debug_adds_every_section_to_the_object() {
        let (debug, module) = fixture();
        let built = build_sections(&debug, &module);

        let mut object = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
        let text = object.add_section(Vec::new(), b".text".to_vec(), SectionKind::Text);
        object.append_section_data(text, &[0x90, 0xc3], 1);
        object.add_symbol(Symbol {
            name: b"main".to_vec(),
            value: 0,
            size: 2,
            kind: SymbolKind::Text,
            scope: SymbolScope::Linkage,
            weak: false,
            section: SymbolSection::Section(text),
            flags: SymbolFlags::None,
        });

        emit_with_debug(&mut object, &debug, &module);

        let bytes = object.write().unwrap();
        let file = object::File::parse(&*bytes).unwrap();
        let names: Vec<String> = file.sections().filter_map(|section| section.name().ok()).map(str::to_string).collect();
        for section in &built.sections {
            assert!(names.iter().any(|name| name == section.name), "object is missing {}", section.name);
        }
        assert!(names.iter().any(|name| name == ".debug_info"));
        assert!(names.iter().any(|name| name == ".debug_abbrev"));
    }
}
