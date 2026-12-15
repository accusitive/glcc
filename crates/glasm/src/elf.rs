//! ELF64 relocatable output (reference: nasm's `output/outelf.c`), built
//! on the `object` crate's writer the same way cranelift-object is.

use crate::arch::Backend;
use crate::assemble::{Module, Target};
use crate::insn::SectionFlags;
use object::elf::{STB_GLOBAL, STB_WEAK};
use object::write::SectionId;
use object::write::{Object, Relocation, Symbol, SymbolFlags, SymbolSection};
use object::{Architecture, BinaryFormat, RelocationFlags, SectionKind, SymbolKind, SymbolScope};

/// Public entry: serialize a finished module for `arch`.
pub fn write_module_elf(module: &Module, arch: crate::arch::Arch) -> Result<Vec<u8>, String> {
    let backend = arch.backend();
    write_elf(module, backend.as_ref())
}

pub(crate) fn write_elf(module: &Module, backend: &dyn Backend) -> Result<Vec<u8>, String> {
    let mut obj = Object::new(BinaryFormat::Elf, backend.object_arch(), backend.endianness());
    if backend.e_flags().is_some() || backend.osabi() != object::elf::ELFOSABI_NONE {
        obj.flags = object::FileFlags::Elf {
            os_abi: backend.osabi(),
            abi_version: 0,
            e_flags: object::elf::FileFlags(backend.e_flags().unwrap_or(0)),
        };
    }

    let mut section_ids: Vec<SectionId> = Vec::with_capacity(module.sections.len());
    for s in &module.sections {
        let kind = match s.flags {
            SectionFlags::Text | SectionFlags::Custom { exec: true, .. } => SectionKind::Text,
            SectionFlags::TlsData => SectionKind::Tls,
            SectionFlags::TlsBss => SectionKind::UninitializedTls,
            SectionFlags::Data => SectionKind::Data,
            SectionFlags::Custom { nobits: false, .. } => SectionKind::Data,
            SectionFlags::Bss | SectionFlags::Custom { nobits: true, .. } => SectionKind::UninitializedData,
            SectionFlags::Rodata => SectionKind::ReadOnlyData,
            SectionFlags::Debug => SectionKind::Debug,
            SectionFlags::RiscvAttributes => SectionKind::Data,
        };
        let id = obj.add_section(Vec::new(), s.name.as_bytes().to_vec(), kind);
        section_ids.push(id);
    }

    // Local symbols are emitted only when a relocation references them
    // (RISC-V %pcrel_lo pairs target internal auipc labels).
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
        // Local relocation target: internal label (STB_LOCAL).
        let is_local = !(sym.global || sym.extern_);
        let scope = if sym.common.is_some() {
            SymbolScope::Linkage
        } else if sym.extern_ {
            SymbolScope::Unknown
        } else if is_local {
            SymbolScope::Compilation
        } else {
            SymbolScope::Linkage
        };
        let section = if sym.common.is_some() {
            SymbolSection::Common
        } else {
            match (sym.extern_, sym.sect) {
                (true, _) => SymbolSection::Undefined,
                (false, Some(si)) => SymbolSection::Section(section_ids[si]),
                // Defined with no section: an absolute symbol (.set of a
                // constant expression).
                (false, None) if sym.defined => SymbolSection::Absolute,
                (false, None) => SymbolSection::Undefined,
            }
        };
        // SHN_COMMON carries alignment in st_value and the block size
        // in st_size.
        let (value, size) = match sym.common {
            Some((csize, calign)) => (calign, csize),
            None => (sym.value as u64, 0),
        };
        let is_tls = sym.tls || matches!(sym.sect.map(|si| &module.sections[si].flags), Some(SectionFlags::TlsData | SectionFlags::TlsBss));
        let kind = match sym.sect.map(|si| &module.sections[si]) {
            Some(section) if section.name == ".opd" => {
                // ELFv1 PowerPC function symbols live in `.opd` but are
                // still STT_FUNC (the linker follows the descriptor).
                SymbolKind::Text
            }
            Some(section) => match section.flags {
                SectionFlags::Text => SymbolKind::Text,
                SectionFlags::TlsData | SectionFlags::TlsBss => SymbolKind::Tls,
                _ => SymbolKind::Data,
            },
            None if is_tls => SymbolKind::Tls,
            None => SymbolKind::Unknown,
        };
        // Explicit flags: the object crate maps Scope::Linkage to
        // STV_HIDDEN (its Cranelift heritage), but GNU as emits
        // STV_DEFAULT for plain globals, and NOTYPE types unless a
        // .type directive says otherwise.
        let bind = if is_local {
            object::elf::STB_LOCAL
        } else if sym.weak {
            STB_WEAK
        } else {
            STB_GLOBAL
        };
        let id = obj.add_symbol(Symbol {
            name: sym.name.as_bytes().to_vec(),
            value,
            size,
            kind,
            scope,
            weak: sym.weak,
            section,
            flags: SymbolFlags::Elf {
                st_info: bind | if is_tls { object::elf::STT_TLS } else { object::elf::STT_NOTYPE },
                st_other: object::elf::SymbolVisibility(sym.vis).into(),
            },
        });
        symbol_ids[i] = Some(id);
    }

    // Marker relocations (R_RISCV_RELAX) reference an absolute symbol;
    // the object crate cannot address the null symbol, so one shared
    // ABS symbol stands in for them.
    let abs_symbol = obj.add_symbol(Symbol {
        name: Vec::new(),
        value: 0,
        size: 0,
        kind: SymbolKind::Label,
        scope: SymbolScope::Compilation,
        weak: false,
        section: SymbolSection::Absolute,
        flags: SymbolFlags::None,
    });

    for r in &module.relocs {
        let sym = match r.target {
            Target::Section(si) => obj.section_symbol(section_ids[si]),
            Target::Symbol(i) => symbol_ids[i].ok_or_else(|| format!("relocation against non-linking symbol {i}"))?,
            Target::Abs => abs_symbol,
        };
        let r_type = if r.elf_type != 0 {
            r.elf_type
        } else {
            match r.r_type {
                0 => {
                    // x86: derived from shape (pcrel, size); the other
                    // backends set r_type explicitly during finalize.
                    if backend.object_arch() != Architecture::X86_64 {
                        return Err(format!("relocation missing r_type (pcrel={}, size={})", r.pcrel, r.size));
                    }
                    match (r.pcrel, r.size) {
                        (true, 4) => object::elf::R_X86_64_PC32.0,
                        (false, 8) => object::elf::R_X86_64_64.0,
                        (false, 4) => object::elf::R_X86_64_32S.0,
                        _ => return Err(format!("unsupported relocation (pcrel={}, size={})", r.pcrel, r.size)),
                    }
                }
                t => t,
            }
        };
        obj.add_relocation(
            section_ids[r.section],
            Relocation {
                offset: r.offset as u64,
                symbol: sym,
                addend: r.addend,
                flags: RelocationFlags::Elf {
                    r_type: object::elf::RelocationType(r_type),
                },
            },
        )
        .map_err(|e| format!("bad relocation: {e}"))?;
    }

    for (s, id) in module.sections.iter().zip(&section_ids) {
        let sid = obj.section_mut(*id);
        if matches!(s.flags, SectionFlags::Bss | SectionFlags::TlsBss | SectionFlags::Custom { nobits: true, .. }) {
            sid.append_bss(s.data.len() as u64, s.align.max(1));
        } else {
            sid.set_data(s.data.clone(), s.align.max(1));
        }
    }

    let mut out = Vec::new();
    obj.emit(&mut out).map_err(|e| format!("ELF emission failed: {e}"))?;
    if module.sections.iter().any(|s| s.flags == SectionFlags::RiscvAttributes) {
        patch_riscv_attributes_type(&mut out);
    }
    Ok(out)
}

/// The `object` writer has no SHT_RISCV_ATTRIBUTES kind, so the
/// `.riscv.attributes` section is emitted as plain data and its
/// section type patched to 0x70000003 after serialization.
fn patch_riscv_attributes_type(out: &mut [u8]) {
    if out.len() < 64 || &out[0..4] != b"\x7fELF" || out[4] != 2 {
        return;
    }
    let be = out[5] == 2;
    let rd16 = |o: usize| -> Option<usize> {
        let b = out.get(o..o + 2)?;
        Some(if be { u16::from_be_bytes([b[0], b[1]]) as usize } else { u16::from_le_bytes([b[0], b[1]]) as usize })
    };
    let rd32 = |o: usize| -> Option<usize> {
        let b = out.get(o..o + 4)?;
        Some(if be {
            u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as usize
        } else {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize
        })
    };
    let rd64 = |o: usize| -> Option<usize> {
        let b = out.get(o..o + 8)?;
        Some(if be {
            u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as usize
        } else {
            u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as usize
        })
    };
    let (Some(shoff), Some(shentsize)) = (rd64(40), rd16(58)) else { return };
    if shoff == 0 || shentsize < 64 {
        return;
    }
    let (Some(mut shnum), Some(mut shstrndx)) = (rd16(60), rd16(62)) else { return };
    if shnum == 0 {
        let Some(n) = rd64(shoff + 32) else { return };
        shnum = n;
    }
    if shstrndx == 0xffff {
        let Some(n) = rd32(shoff + 40) else { return };
        shstrndx = n;
    }
    let Some(shstr_off) = rd64(shoff + shstrndx * shentsize + 24) else { return };
    for i in 0..shnum {
        let sec = shoff + i * shentsize;
        let Some(name_off) = rd32(sec) else { return };
        let start = shstr_off + name_off;
        let Some(end) = out[start..].iter().position(|&c| c == 0).map(|p| start + p) else { return };
        if &out[start..end] == b".riscv.attributes" {
            let v: [u8; 4] = if be { 0x7000_0003u32.to_be_bytes() } else { 0x7000_0003u32.to_le_bytes() };
            if let Some(slot) = out.get_mut(sec + 4..sec + 8) {
                slot.copy_from_slice(&v);
            }
            // GNU as emits the section with no flags; the writer
            // above used SectionKind::Data (SHF_ALLOC|SHF_WRITE),
            // which makes linkers place it in the load image at
            // LMA 0, overlapping .text. Clear sh_flags too.
            if let Some(slot) = out.get_mut(sec + 8..sec + 16) {
                slot.copy_from_slice(&[0u8; 8]);
            }
            return;
        }
    }
}
