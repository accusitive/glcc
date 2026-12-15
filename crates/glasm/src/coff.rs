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
    match arch {
        crate::arch::Arch::Ppc64Xenon => write_coff_ppcbe(module),
        _ => write_coff(module, arch.backend().as_ref()),
    }
}

// ---------------------------------------------------------------------
// COFF PPCBE (Xbox 360 Xenon) writer. The `object` crate cannot emit
// machine 0x01F2, so this is a small hand-rolled writer: sections,
// a symbol table with section symbols (one aux entry each), and
// big-endian relocation entries sorted by offset (stable, so a PAIR
// follows its REFHI/REFLO at the same offset). Addends are folded
// into the section bytes per type: REFHI/REFLO take the adjusted
// high/low halves of the addend, REL24 the displaced field, and
// ADDR/ADDR64 the full little... big-endian value.

fn ppcbe_align_bits(align: u64) -> u32 {
    // IMAGE_SCN_ALIGN_* : (log2(align) + 1) << 20 for powers of two.
    let a = align.max(1);
    if a == 1 {
        return 0x0010_0000;
    }
    let log2 = 63 - a.leading_zeros();
    if (1u64 << log2) != a || log2 > 12 {
        return 0x0010_0000;
    }
    (log2 + 1) << 20
}

fn ppcbe_section_characteristics(name: &str, flags: &SectionFlags, align: u64) -> u32 {
    let ab = ppcbe_align_bits(align);
    if name == ".drectve" {
        return ab | 0x0000_0A00; // LNK_INFO | LNK_REMOVE
    }
    match flags {
        SectionFlags::Text | SectionFlags::Custom { exec: true, .. } => ab | 0x6000_0020,
        SectionFlags::Rodata => ab | 0x4000_0040,
        SectionFlags::Data | SectionFlags::Custom { nobits: false, .. } => ab | 0xC000_0040,
        SectionFlags::Bss | SectionFlags::Custom { nobits: true, .. } => ab | 0xC000_0080,
        SectionFlags::TlsData => ab | 0xC000_0040,
        SectionFlags::TlsBss => ab | 0xC000_0080,
        SectionFlags::Debug => ab | 0x4200_0040,
        SectionFlags::RiscvAttributes => ab | 0x4200_0040,
    }
}

fn write_coff_ppcbe(module: &Module) -> Result<Vec<u8>, String> {
    // Mutable section data: addends are patched in below.
    let mut datas: Vec<Vec<u8>> = module.sections.iter().map(|s| s.data.clone()).collect();

    // Which user symbols need a table row: every global/extern, plus
    // locals a relocation names.
    let mut needed = vec![false; module.symbols.len()];
    for (i, s) in module.symbols.iter().enumerate() {
        if s.global || s.extern_ {
            needed[i] = true;
        }
    }
    for r in &module.relocs {
        if let Target::Symbol(i) = r.target {
            needed[i] = true;
        }
    }

    // String table: 4-byte size prefix, then NUL-terminated names
    // longer than 8 bytes (section and symbol names alike).
    let mut strings: Vec<u8> = Vec::new();
    let str_offset = |name: &str, strings: &mut Vec<u8>| -> u32 {
        // Offsets are from the start of the string table (including
        // the 4-byte size field).
        let off = 4 + strings.len() as u32;
        strings.extend_from_slice(name.as_bytes());
        strings.push(0);
        off
    };
    // Section names use the "/<offset>" text form; symbol names
    // use the binary form (zeroes + u32 offset), matching `cl.exe`.
    let sect_name_field = |name: &str, strings: &mut Vec<u8>| -> [u8; 8] {
        let mut f = [0u8; 8];
        if name.len() <= 8 {
            f[..name.len()].copy_from_slice(name.as_bytes());
        } else {
            let off = str_offset(name, strings);
            let text = format!("/{off}");
            f[..text.len().min(8)].copy_from_slice(&text.as_bytes()[..text.len().min(8)]);
        }
        f
    };
    let sym_name_field = |name: &str, strings: &mut Vec<u8>| -> [u8; 8] {
        let mut f = [0u8; 8];
        if name.len() <= 8 {
            f[..name.len()].copy_from_slice(name.as_bytes());
        } else {
            let off = str_offset(name, strings);
            f[4..].copy_from_slice(&off.to_le_bytes());
        }
        f
    };

    // Symbol indices (counting aux entries). Section symbols first.
    let mut sym_index: Vec<Option<u32>> = vec![None; module.symbols.len()];
    let mut sect_sym_index: Vec<u32> = Vec::with_capacity(module.sections.len());
    let mut next_index: u32 = 0;
    for _ in &module.sections {
        sect_sym_index.push(next_index);
        next_index += 2; // symbol + aux entry
    }
    for (i, on) in needed.iter().enumerate() {
        if *on {
            sym_index[i] = Some(next_index);
            next_index += 1;
        }
    }

    // Patch addends into section data, in relocation order.
    for r in &module.relocs {
        let data = &mut datas[r.section];
        let off = r.offset as usize;
        let ty = r.r_type;
        let a = r.addend;
        let put16 = |data: &mut Vec<u8>, off: usize, v: u16| {
            if off + 2 <= data.len() {
                data[off..off + 2].copy_from_slice(&v.to_be_bytes());
            }
        };
        match ty {
            0x0012 => {} // PAIR: no field
            // REFHI/REFLO relocation addresses name the instruction;
            // the 16-bit field sits in its low halfword.
            0x0010 => put16(data, off + 2, (((a + 0x8000) >> 16) & 0xFFFF) as u16), // REFHI
            0x0011 => put16(data, off + 2, (a & 0xFFFF) as u16),                    // REFLO
            0x0006 => {
                // REL24: the linker adjusts the field by the change
                // in (symbol - instruction) between object and image,
                // so pre-patch it with the object-space displacement
                // (symbol value + addend - field address), exactly
                // as `cl.exe` does for its own branch relocations.
                if off + 4 <= data.len() {
                    let target_obj = match r.target {
                        Target::Symbol(i) => module.symbols[i].value + a,
                        Target::Section(_) | Target::Abs => a,
                    };
                    let disp = (target_obj - r.offset).wrapping_shr(2);
                    let mut w = u32::from_be_bytes(data[off..off + 4].try_into().unwrap());
                    w = (w & !0x03FF_FFFC) | (((disp as u32) & 0xFFFFFF) << 2);
                    data[off..off + 4].copy_from_slice(&w.to_be_bytes());
                }
            }
            0x0002 => {
                if off + 4 <= data.len() {
                    // ADDR (32-bit). Only overwrite when the field is
                    // not already carrying a partial value: codegen
                    // leaves data fields zeroed, so always write.
                    data[off..off + 4].copy_from_slice(&(a as i32).to_be_bytes());
                }
            }
            0x0001 => {
                if off + 8 <= data.len() {
                    data[off..off + 8].copy_from_slice(&a.to_be_bytes());
                }
            }
            _ => {
                if a != 0 {
                    match r.size {
                        4 if off + 4 <= data.len() => data[off..off + 4].copy_from_slice(&(a as i32).to_be_bytes()),
                        8 if off + 8 <= data.len() => data[off..off + 8].copy_from_slice(&a.to_be_bytes()),
                        2 => put16(data, off, (a & 0xFFFF) as u16),
                        _ => {}
                    }
                }
            }
        }
    }

    // Relocations grouped per section, stable-sorted by offset.
    let mut sect_relocs: Vec<Vec<(u32, u32, u16)>> = vec![Vec::new(); module.sections.len()];
    for r in &module.relocs {
        let sym = match r.target {
            Target::Section(si) => sect_sym_index[si],
            Target::Symbol(i) => sym_index[i].ok_or_else(|| format!("relocation against non-linking symbol {i}"))?,
            Target::Abs => 0,
        };
        sect_relocs[r.section].push((r.offset as u32, sym, r.r_type as u16));
    }
    for v in &mut sect_relocs {
        v.sort_by_key(|&(off, _, _)| off);
    }

    let nsects = module.sections.len() as u16;
    let header_size = 20usize;
    let sect_headers_size = 40 * module.sections.len();
    let mut out: Vec<u8> = vec![0; header_size + sect_headers_size];

    // Section data followed by its relocations.
    let mut sect_raw_ptrs: Vec<u32> = Vec::new();
    let mut sect_reloc_ptrs: Vec<u32> = Vec::new();
    let mut sect_names: Vec<[u8; 8]> = Vec::with_capacity(module.sections.len());
    for (i, s) in module.sections.iter().enumerate() {
        sect_names.push(sect_name_field(&s.name, &mut strings));
        let is_bss = matches!(s.flags, SectionFlags::Bss | SectionFlags::Custom { nobits: true, .. } | SectionFlags::TlsBss);
        if is_bss {
            sect_raw_ptrs.push(0);
        } else {
            while out.len() % 4 != 0 {
                out.push(0);
            }
            sect_raw_ptrs.push(out.len() as u32);
            out.extend_from_slice(&datas[i]);
        }
        if sect_relocs[i].is_empty() {
            sect_reloc_ptrs.push(0);
        } else {
            while out.len() % 2 != 0 {
                out.push(0);
            }
            sect_reloc_ptrs.push(out.len() as u32);
            for &(va, sym, ty) in &sect_relocs[i] {
                out.extend_from_slice(&va.to_le_bytes());
                out.extend_from_slice(&sym.to_le_bytes());
                out.extend_from_slice(&ty.to_le_bytes());
            }
        }
    }

    while out.len() % 4 != 0 {
        out.push(0);
    }
    let symtab_ptr = out.len() as u32;

    // Symbol table: section symbols (with aux), then user symbols.
    let mut symtab: Vec<u8> = Vec::new();
    let put_sym = |buf: &mut Vec<u8>, name: [u8; 8], value: u32, sect: i16, ty: u16, class: u8, naux: u8| {
        buf.extend_from_slice(&name);
        buf.extend_from_slice(&value.to_le_bytes());
        buf.extend_from_slice(&sect.to_le_bytes());
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.push(class);
        buf.push(naux);
    };
    for (i, s) in module.sections.iter().enumerate() {
        put_sym(&mut symtab, sect_names[i], 0, (i + 1) as i16, 0, 3, 1);
        // Aux section definition: length, #relocs, #lines, checksum, number, selection.
        let size = if matches!(s.flags, SectionFlags::Bss | SectionFlags::Custom { nobits: true, .. }) {
            s.data.len() as u32
        } else {
            datas[i].len() as u32
        };
        symtab.extend_from_slice(&size.to_le_bytes());
        symtab.extend_from_slice(&(sect_relocs[i].len() as u16).to_le_bytes());
        symtab.extend_from_slice(&0u16.to_le_bytes());
        symtab.extend_from_slice(&0u32.to_le_bytes());
        symtab.extend_from_slice(&((i + 1) as u16).to_le_bytes());
        symtab.push(0);
        symtab.extend_from_slice(&[0, 0, 0]);
    }
    for (i, s) in module.symbols.iter().enumerate() {
        if !needed[i] {
            continue;
        }
        let (sect_no, value): (i16, u32) = if s.extern_ || !s.defined {
            (0, 0)
        } else if let Some(si) = s.sect {
            ((si + 1) as i16, s.value as u32)
        } else {
            (-1, s.value as u32)
        };
        let ty: u16 = match s.sect.map(|si| &module.sections[si].flags) {
            Some(SectionFlags::Text) | Some(SectionFlags::Custom { exec: true, .. }) => 0x20,
            _ => 0,
        };
        let class: u8 = if s.global || s.extern_ { 2 } else { 3 };
        let nf = sym_name_field(&s.name, &mut strings);
        put_sym(&mut symtab, nf, value, sect_no, ty, class, 0);
    }
    out.extend_from_slice(&symtab);

    // String table (size includes its own 4 bytes).
    out.extend_from_slice(&((4 + strings.len()) as u32).to_le_bytes());
    out.extend_from_slice(&strings);

    // File header + section headers (little-endian COFF metadata;
    // only the section *contents* are big-endian).
    let put16 = |out: &mut [u8], at: usize, v: u16| out[at..at + 2].copy_from_slice(&v.to_le_bytes());
    let put32 = |out: &mut [u8], at: usize, v: u32| out[at..at + 4].copy_from_slice(&v.to_le_bytes());
    put16(&mut out, 0, 0x01F2); // IMAGE_FILE_MACHINE_POWERPCBE
    put16(&mut out, 2, nsects);
    put32(&mut out, 4, 0); // TimeDateStamp
    put32(&mut out, 8, symtab_ptr);
    put32(&mut out, 12, next_index);
    put16(&mut out, 16, 0); // SizeOfOptionalHeader
    put16(&mut out, 18, 0x0180); // BYTES_REVERSED | 32BIT_MACHINE
    for (i, s) in module.sections.iter().enumerate() {
        let base = header_size + 40 * i;
        out[base..base + 8].copy_from_slice(&sect_names[i]);
        // In COFF objects an uninitialized section carries its size
        // in SizeOfRawData with a null raw-data pointer (the
        // linker's convention, matched by `cl.exe` for `.bss`).
        let raw_size = datas[i].len() as u32;
        put32(&mut out, base + 8, 0); // VirtualSize (unused in .obj)
        put32(&mut out, base + 12, 0); // VirtualAddress
        put32(&mut out, base + 16, raw_size);
        put32(&mut out, base + 20, sect_raw_ptrs[i]);
        put32(&mut out, base + 24, sect_reloc_ptrs[i]);
        put32(&mut out, base + 28, 0); // line numbers
        put16(&mut out, base + 32, sect_relocs[i].len() as u16);
        put16(&mut out, base + 34, 0);
        put32(&mut out, base + 36, ppcbe_section_characteristics(&s.name, &s.flags, s.align));
    }
    Ok(out)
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
        SectionFlags::RiscvAttributes => SectionKind::Data,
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
