//! Win64 COFF relocatable output, built on the `object` crate's writer
//! the same way `elf` is. Only x86-64 is wired up: every other backend
//! target is Unix-only, and COFF debug sections need the paired
//! SECTION/SECREL relocations that the DWARF writer does not produce
//! yet.
//!
//! A relocation's `r_type` is its PE `IMAGE_REL_AMD64_*` value when the
//! producer sets one (the native backend does, so `.pdata` can ask for
//! `ADDR32NB`); `0` means "derive from the field's shape", which is what
//! the assembler frontends leave. COFF stores the implicit addend in the
//! field itself, so the writer patches it in and the relocation carries
//! none.

use crate::arch::Backend;
use crate::assemble::{Module, Target};
use crate::insn::SectionFlags;
use object::pe::{IMAGE_REL_AMD64_ADDR32, IMAGE_REL_AMD64_ADDR64, IMAGE_REL_AMD64_REL32, RelocationType};
use object::write::{Object, Relocation, Symbol, SymbolFlags, SymbolSection};
use object::{Architecture, BinaryFormat, Endianness, RelocationFlags, SectionKind, SymbolKind, SymbolScope};

/// Public entry: serialize a finished module as a COFF object.
pub fn write_module_coff(module: &Module, arch: crate::arch::Arch) -> Result<Vec<u8>, String> {
    write_coff(module, arch.backend().as_ref())
}

fn section_kind(flags: &SectionFlags) -> SectionKind {
    match flags {
        SectionFlags::Text | SectionFlags::Custom { exec: true, .. } => SectionKind::Text,
        // COFF has no TLS section kind the linker needs here: the
        // `.tls$` name plus initialized-data characteristics are what
        // MinGW/MSVC linkers build the TLS directory from, and a
        // zero-initialized template is just zero bytes.
        SectionFlags::TlsData | SectionFlags::TlsBss => SectionKind::Data,
        SectionFlags::Data | SectionFlags::Custom { nobits: false, .. } => SectionKind::Data,
        SectionFlags::Bss | SectionFlags::Custom { nobits: true, .. } => SectionKind::UninitializedData,
        SectionFlags::Rodata => SectionKind::ReadOnlyData,
        SectionFlags::Debug => SectionKind::Debug,
    }
}

/// The COFF relocation for one field. x86-64 COFF has no signed
/// 32-bit absolute form: `IMAGE_REL_AMD64_ADDR32` is used for both,
/// matching what the native backend needs (it never addresses above
/// 2 GB).
fn reloc_flags(reloc: &crate::assemble::Reloc) -> Result<RelocationFlags, String> {
    let typ = if reloc.r_type != 0 {
        RelocationType(reloc.r_type as u16)
    } else {
        match (reloc.pcrel, reloc.size) {
            (true, 4) => IMAGE_REL_AMD64_REL32,
            (false, 8) => IMAGE_REL_AMD64_ADDR64,
            (false, 4) => IMAGE_REL_AMD64_ADDR32,
            _ => {
                return Err(format!(
                    "COFF cannot encode a {}-byte {} relocation",
                    reloc.size,
                    if reloc.pcrel { "pc-relative" } else { "absolute" }
                ));
            }
        }
    };
    Ok(RelocationFlags::Coff { typ })
}

pub(crate) fn write_coff(module: &Module, backend: &dyn Backend) -> Result<Vec<u8>, String> {
    if backend.object_arch() != Architecture::X86_64 {
        return Err(format!("COFF output is only implemented for x86-64, not {:?}", backend.object_arch()));
    }
    let mut obj = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);

    let mut section_ids: Vec<_> = Vec::with_capacity(module.sections.len());
    for s in &module.sections {
        let id = obj.add_section(Vec::new(), s.name.as_bytes().to_vec(), section_kind(&s.flags));
        // COFF relocations fold their addend into the section bytes, so
        // the data has to be in place before any relocation is added.
        let section = obj.section_mut(id);
        if matches!(s.flags, SectionFlags::Bss | SectionFlags::Custom { nobits: true, .. }) {
            section.append_bss(s.data.len() as u64, s.align.max(1));
        } else {
            section.set_data(s.data.clone(), s.align.max(1));
        }
        section_ids.push(id);
    }

    // Local symbols (compiler labels, `.L` names) only need a symbol
    // table row when a relocation names them; COFF has no separate
    // local table.
    let mut needed_locals: Vec<usize> = Vec::new();
    for r in &module.relocs {
        if let Target::Symbol(i) = r.target {
            let sym = &module.symbols[i];
            if !(sym.global || sym.extern_) {
                needed_locals.push(i);
            }
        }
    }

    let mut symbol_ids = vec![None; module.symbols.len()];
    for (i, sym) in module.symbols.iter().enumerate() {
        if !(sym.global || sym.extern_) && !needed_locals.contains(&i) {
            continue;
        }
        let is_local = !(sym.global || sym.extern_);
        let scope = if sym.extern_ {
            SymbolScope::Unknown
        } else if is_local {
            SymbolScope::Compilation
        } else {
            SymbolScope::Linkage
        };
        let section = match (sym.extern_, sym.sect) {
            (true, _) => SymbolSection::Undefined,
            (false, Some(si)) => SymbolSection::Section(section_ids[si]),
            (false, None) if sym.defined => SymbolSection::Absolute,
            (false, None) => SymbolSection::Undefined,
        };
        let kind = match sym.sect.map(|si| &module.sections[si]) {
            Some(section) if matches!(section.flags, SectionFlags::Text) => SymbolKind::Text,
            Some(section) if matches!(section.flags, SectionFlags::TlsData | SectionFlags::TlsBss) => SymbolKind::Tls,
            Some(_) => SymbolKind::Data,
            None if sym.tls => SymbolKind::Tls,
            None => SymbolKind::Unknown,
        };
        let id = obj.add_symbol(Symbol {
            name: sym.name.as_bytes().to_vec(),
            value: sym.value as u64,
            size: 0,
            kind,
            scope,
            weak: sym.weak,
            section,
            flags: SymbolFlags::None,
        });
        symbol_ids[i] = Some(id);
    }

    for r in &module.relocs {
        let sym = match r.target {
            Target::Section(si) => obj.section_symbol(section_ids[si]),
            Target::Symbol(i) => symbol_ids[i].ok_or_else(|| format!("relocation against non-linking symbol {i}"))?,
            Target::Abs => {
                return Err("COFF has no null relocation symbol".into());
            }
        };
        obj.add_relocation(
            section_ids[r.section],
            Relocation {
                offset: r.offset as u64,
                symbol: sym,
                addend: r.addend,
                flags: reloc_flags(r)?,
            },
        )
        .map_err(|e| format!("bad relocation: {e}"))?;
    }

    let mut out = Vec::new();
    obj.emit(&mut out).map_err(|e| format!("COFF emission failed: {e}"))?;
    Ok(out)
}
