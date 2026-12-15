//! Itanium zero-cost EH metadata for the native backend: `.gcc_except_table`
//! LSDAs, `DW.ref` pointer slots, and `.eh_frame` CIE/FDEs, written by hand
//! onto the same `glasm` module as the code.
//!
//! The layout mirrors GCC's: a plain `zR` CIE describes ordinary frames and
//! a `zPLR` CIE carries `__gxx_personality_v0`. Every function gets an FDE
//! so libstdc++ exceptions can unwind through native frames, and each
//! function with a personality and live call sites gets an LSDA whose type
//! table matches its landing pads' clause order. Call-site ranges cover only
//! the byte before each return address (the byte the personality probes), so
//! a plain call preceding an invoke can never be attributed to its pad.

use std::collections::HashMap;

use glasm::assemble::{Module as AsmModule, Reloc, Section, Symbol, Target as RelocTarget};
use glasm::insn::SectionFlags;

use crate::isa::TargetIsa;
use crate::machine::RelocKind;

/// One function's encoded extent and unwind shape.
pub(crate) struct FuncFrame {
    /// Section holding the function (`.text`, or its
    /// `__attribute__((section(...)))` section).
    pub sect: usize,
    /// Function start offset within that section.
    pub start: u32,
    pub len: u32,
    /// Callee-saved registers in push order, as DWARF register numbers.
    pub saved: Vec<u8>,
    /// End offset of each prologue instruction, function-relative.
    pub prologue_ends: Vec<u32>,
    /// Bytes the prologue subtracts from rsp (after the callee-saved
    /// pushes), for the SEH `ALLOC` unwind code.
    pub stack_adjust: u32,
    /// The prologue pushes callee-saved registers without setting up
    /// a frame pointer, so the CFI stays rsp-relative throughout.
    pub no_frame_pointer: bool,
    pub eh: Option<FuncEh>,
}

pub(crate) struct FuncEh {
    /// Symbol index of the personality (an extern row created by the
    /// object layer).
    pub personality: usize,
    pub personality_name: String,
    /// Type table in clause order; `None` is a catch-all slot.
    pub type_table: Vec<Option<glcc_mir::Global>>,
    /// `(return address, landing pad, action chain)`: function-relative
    /// offsets, and the pad's 1-based type-table indexes (`0` is a
    /// cleanup), innermost first. A site without a pad has an empty chain.
    pub sites: Vec<(u32, u32, Vec<u32>)>,
    pub(crate) lsda: Option<u32>,
}

fn write_uleb(out: &mut Vec<u8>, mut value: u64) {
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

fn write_sleb(out: &mut Vec<u8>, mut value: i64) {
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        let sign = byte & 0x40 != 0;
        if (value == 0 && !sign) || (value == -1 && sign) {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

fn write_advance(out: &mut Vec<u8>, delta: u64) {
    match delta {
        0 => {}
        1..=0x3f => out.push(0x40 | delta as u8),
        0x40..=0xff => {
            out.push(0x02);
            out.push(delta as u8);
        }
        0x100..=0xffff => {
            out.push(0x03);
            out.extend_from_slice(&(delta as u16).to_le_bytes());
        }
        _ => {
            out.push(0x04);
            out.extend_from_slice(&(delta as u32).to_le_bytes());
        }
    }
}

/// Encode one action chain per entry of `chains` (filters innermost first;
/// `0` is a cleanup). Returns the table bytes and each chain's `cs_action`
/// value: its first record's offset plus one.
fn build_action_table(chains: &[Vec<u32>]) -> (Vec<u8>, Vec<u64>) {
    let mut out = Vec::new();
    let mut actions = Vec::with_capacity(chains.len());
    for filters in chains {
        let mut positions = vec![0usize; filters.len()];
        let mut next: Option<usize> = None;
        for index in (0..filters.len()).rev() {
            let pos = out.len();
            positions[index] = pos;
            write_sleb(&mut out, filters[index] as i64);
            let field = out.len() as i64;
            match next {
                Some(next) => write_sleb(&mut out, next as i64 - field),
                None => write_sleb(&mut out, 0),
            }
            next = Some(pos);
        }
        actions.push(positions.first().map_or(0, |&pos| pos as u64 + 1));
    }
    (out, actions)
}

/// The LSDA body. Returns the bytes and the offset of each 4-byte type-table
/// slot (to be filled with a pcrel pointer to a `DW.ref` slot).
fn build_lsda(sites: &[(u32, u32, Vec<u32>)], type_count: usize) -> (Vec<u8>, Vec<usize>) {
    let mut out = Vec::new();
    out.push(0xff); // LPStart: omit, function start
    out.push(0x9b); // TType: indirect|pcrel|sdata4
    let ttype_field = out.len();
    out.push(0x01); // call-site encoding: uleb128

    // Each call site names the action chain of its own landing pad: a pad
    // that only runs cleanups must not claim to handle a type here, or the
    // personality marks the frame as a handler and re-enters that pad.
    let mut chains: Vec<Vec<u32>> = Vec::new();
    let mut chain_of: Vec<Option<usize>> = Vec::with_capacity(sites.len());
    for (_, pad, chain) in sites {
        if *pad == 0 || chain.is_empty() {
            chain_of.push(None);
            continue;
        }
        let index = match chains.iter().position(|known| known == chain) {
            Some(index) => index,
            None => {
                chains.push(chain.clone());
                chains.len() - 1
            }
        };
        chain_of.push(Some(index));
    }
    let (actions, action_values) = build_action_table(&chains);

    let mut call_sites = Vec::new();
    let mut last = 0;
    for (site, &(ret, pad, _)) in sites.iter().enumerate() {
        let start = ret.saturating_sub(1);
        write_uleb(&mut call_sites, start as u64);
        write_uleb(&mut call_sites, (ret - start) as u64);
        write_uleb(&mut call_sites, pad as u64);
        let action = chain_of[site].map_or(0, |index| action_values[index]);
        write_uleb(&mut call_sites, action);
        last = ret;
    }
    if !sites.is_empty() {
        // Everything after the last call site (cleanup code, the
        // `_Unwind_Resume` call) has no landing pad.
        write_uleb(&mut call_sites, last as u64);
        write_uleb(&mut call_sites, 0x7fff_ffff);
        write_uleb(&mut call_sites, 0);
        write_uleb(&mut call_sites, 0);
    }

    let mut tail = Vec::new();
    write_uleb(&mut tail, call_sites.len() as u64);
    tail.extend_from_slice(&call_sites);
    tail.extend_from_slice(&actions);
    let mut slots = vec![0usize; type_count];
    for clause in (0..type_count).rev() {
        slots[clause] = tail.len();
        tail.extend_from_slice(&[0; 4]);
    }
    let mut ttype = Vec::new();
    write_uleb(&mut ttype, (tail.len() + 1) as u64); // + the encoding byte
    out.truncate(ttype_field);
    out.extend_from_slice(&ttype);
    out.push(0x01);
    let header = out.len();
    out.extend_from_slice(&tail);
    (out, slots.into_iter().map(|off| header + off).collect())
}

fn ensure_section(asm: &mut AsmModule, name: &str, flags: SectionFlags, align: u64) -> usize {
    let index = match asm.sections.iter().position(|s| s.name == name) {
        Some(index) => index,
        None => {
            asm.sections.push(Section {
                name: name.to_string(),
                flags,
                align,
                data: Vec::new(),
            });
            asm.sections.len() - 1
        }
    };
    asm.sections[index].align = asm.sections[index].align.max(align);
    index
}

/// An absolute-pointer slot (`DW.ref.<name>`) for an indirect pcrel-sdata4
/// reference: PIE links cannot carry direct pcrel relocations against
/// preemptible libstdc++ symbols, so readers dereference the slot instead.
fn dwref_slot(asm: &mut AsmModule, section: &mut Option<usize>, cache: &mut HashMap<String, usize>, isa: &'static dyn TargetIsa, name: &str, target: usize) -> usize {
    if let Some(&symbol) = cache.get(name) {
        return symbol;
    }
    let section = *section.get_or_insert_with(|| ensure_section(asm, ".data.rel.local", SectionFlags::Data, 8));
    let offset = asm.sections[section].data.len();
    asm.sections[section].data.extend_from_slice(&[0u8; 8]);
    let symbol = asm.symbols.len();
    asm.symbols.push(Symbol {
        name: format!("DW.ref.{name}"),
        defined: true,
        seen: true,
        extern_: false,
        global: false,
        local: false,
        weak: false,
        vis: 0,
        common: None,
        tls: false,
        size: 0,
        sect: Some(section),
        value: offset as i64,
        alias_of: None,
    });
    let (r_type, pcrel, size) = isa.reloc(RelocKind::Abs64);
    asm.relocs.push(Reloc {
        section,
        offset: offset as i64,
        size,
        pcrel,
        addend: 0,
        target: RelocTarget::Symbol(target),
        r_type,
        elf_type: 0,
    });
    cache.insert(name.to_string(), symbol);
    symbol
}

fn align_to(data: &mut Vec<u8>, align: usize) {
    let rem = data.len() % align;
    if rem != 0 {
        data.resize(data.len() + align - rem, 0);
    }
}

fn pcrel32(isa: &'static dyn TargetIsa) -> (u32, bool, u8) {
    isa.reloc(RelocKind::PcRel32)
}

fn patch_length(data: &mut [u8], start: usize) {
    let len = (data.len() - start - 4) as u32;
    data[start..start + 4].copy_from_slice(&len.to_le_bytes());
}

fn write_cie(data: &mut Vec<u8>, relocs: &mut Vec<Reloc>, section: usize, isa: &'static dyn TargetIsa, personality: Option<usize>) -> u32 {
    align_to(data, 8);
    let start = data.len();
    data.extend_from_slice(&[0; 4]); // length
    data.extend_from_slice(&[0; 4]); // CIE id
    data.push(1); // version
    let augmentation = if personality.is_some() { "zPLR" } else { "zR" };
    data.extend_from_slice(augmentation.as_bytes());
    data.push(0);
    write_uleb(data, 1); // code alignment
    write_sleb(data, -8); // data alignment
    write_uleb(data, 16); // return-address register

    let aug_len_at = data.len();
    data.push(0); // placeheld uleb augmentation length
    let aug_start = data.len();
    if let Some(symbol) = personality {
        data.push(0x9b); // indirect|pcrel|sdata4
        let (r_type, pcrel, size) = pcrel32(isa);
        relocs.push(Reloc {
            section,
            offset: data.len() as i64,
            size,
            pcrel,
            addend: 0,
            target: RelocTarget::Symbol(symbol),
            r_type,
            elf_type: 0,
        });
        data.extend_from_slice(&[0; 4]);
        data.push(0x1b); // LSDA: pcrel|sdata4
    }
    data.push(0x1b); // FDE address: pcrel|sdata4
    data[aug_len_at] = (data.len() - aug_start) as u8;

    data.extend_from_slice(&[0x0c, 0x07, 0x08]); // def_cfa rsp, 8
    data.push(0x90);
    write_uleb(data, 1); // offset of return address at CFA-8
    while (data.len() - start) % 8 != 0 {
        data.push(0);
    }
    patch_length(data, start);
    start as u32
}

pub(crate) fn emit(asm: &mut AsmModule, isa: &'static dyn TargetIsa, mir: &glcc_mir::Module, global_syms: &[Option<usize>], frames: &mut [FuncFrame]) -> Result<(), String> {
    if isa.name() != "x86_64" || frames.is_empty() {
        return Ok(());
    }
    if isa.coff() {
        // Windows uses SEH `.pdata`/`.xdata`, emitted below.
        return emit_seh(asm, isa, mir, global_syms, frames);
    }
    let _text_section = ensure_section(asm, ".text", SectionFlags::Text, 16);
    let lsda_section = ensure_section(asm, ".gcc_except_table", SectionFlags::Rodata, 4);
    let mut dwref_section: Option<usize> = None;
    let mut dwref_cache: HashMap<String, usize> = HashMap::new();

    // LSDAs first: an FDE needs the LSDA offset.
    for frame in frames.iter_mut() {
        let Some(eh) = &mut frame.eh else { continue };
        if eh.sites.is_empty() {
            continue;
        }
        let (bytes, slots) = build_lsda(&eh.sites, eh.type_table.len());
        align_to(&mut asm.sections[lsda_section].data, 4);
        let offset = asm.sections[lsda_section].data.len();
        asm.sections[lsda_section].data.extend_from_slice(&bytes);
        eh.lsda = Some(offset as u32);
        for (slot, entry) in slots.iter().zip(&eh.type_table) {
            let Some(global) = entry else { continue };
            let symbol = global_syms[global.index()].ok_or_else(|| format!("typeinfo {} has no symbol", mir.globals[*global].name))?;
            let name = &mir.globals[*global].name;
            let slot_symbol = dwref_slot(asm, &mut dwref_section, &mut dwref_cache, isa, name, symbol);
            let (r_type, pcrel, size) = pcrel32(isa);
            asm.relocs.push(Reloc {
                section: lsda_section,
                offset: (offset + slot) as i64,
                size,
                pcrel,
                addend: 0,
                target: RelocTarget::Symbol(slot_symbol),
                r_type,
                elf_type: 0,
            });
        }
    }

    // `.eh_frame`: plain CIE first, then one personality CIE per distinct
    // personality. Only functions with an LSDA use the latter.
    let eh_frame = ensure_section(asm, ".eh_frame", SectionFlags::Rodata, 8);
    let mut data = Vec::new();
    let mut relocs: Vec<Reloc> = Vec::new();
    let plain_cie = write_cie(&mut data, &mut relocs, eh_frame, isa, None);

    let mut personalities: Vec<(String, u32)> = Vec::new();
    for frame in frames.iter() {
        let Some(eh) = &frame.eh else { continue };
        if eh.sites.is_empty() || personalities.iter().any(|(name, _)| *name == eh.personality_name) {
            continue;
        }
        let slot = dwref_slot(asm, &mut dwref_section, &mut dwref_cache, isa, &eh.personality_name, eh.personality);
        let cie = write_cie(&mut data, &mut relocs, eh_frame, isa, Some(slot));
        personalities.push((eh.personality_name.clone(), cie));
    }

    for frame in frames.iter() {
        align_to(&mut data, 8);
        let start = data.len();
        data.extend_from_slice(&[0; 4]); // length
        let cie_field = data.len() as u32;
        let (cie, has_lsda) = match &frame.eh {
            Some(eh) if !eh.sites.is_empty() => {
                let (_, cie) = personalities.iter().find(|(name, _)| *name == eh.personality_name).ok_or("missing personality CIE")?;
                (*cie, true)
            }
            _ => (plain_cie, false),
        };
        data.extend_from_slice(&(cie_field - cie).to_le_bytes());
        let (r_type, pcrel, size) = pcrel32(isa);
        relocs.push(Reloc {
            section: eh_frame,
            offset: data.len() as i64,
            size,
            pcrel,
            addend: frame.start as i64,
            target: RelocTarget::Section(frame.sect),
            r_type,
            elf_type: 0,
        });
        data.extend_from_slice(&[0; 4]);
        data.extend_from_slice(&frame.len.to_le_bytes());
        if has_lsda {
            let lsda = frame.eh.as_ref().and_then(|eh| eh.lsda).ok_or("missing LSDA")?;
            write_uleb(&mut data, 4);
            relocs.push(Reloc {
                section: eh_frame,
                offset: data.len() as i64,
                size,
                pcrel,
                addend: lsda as i64,
                target: RelocTarget::Section(lsda_section),
                r_type,
                elf_type: 0,
            });
            data.extend_from_slice(&[0; 4]);
        } else {
            write_uleb(&mut data, 0);
        }

        let mut at = 0u32;
        for (index, &end) in frame.prologue_ends.iter().enumerate() {
            if end <= at {
                continue;
            }
            write_advance(&mut data, (end - at) as u64);
            at = end;
            if frame.no_frame_pointer {
                // CFA stays rsp-relative: each push advances the
                // byte offset by 8 and leaves the pushed register
                // that far (in factored units) below the CFA; a
                // trailing stack subtraction (the alignment pad)
                // advances it further with no register rule.
                data.push(0x0e); // def_cfa_offset (bytes)
                if let Some(&reg) = frame.saved.get(index) {
                    write_uleb(&mut data, (8 * (index + 2)) as u64);
                    data.push(0x80 | (reg & 0x3f));
                    write_uleb(&mut data, (index + 2) as u64);
                } else {
                    write_uleb(&mut data, (8 * (frame.saved.len() + 1) + frame.stack_adjust as usize) as u64);
                }
                continue;
            }
            match index {
                0 => {
                    data.push(0x0e); // def_cfa_offset (bytes)
                    write_uleb(&mut data, 16);
                    data.push(0x80 | 6); // offset rbp
                    write_uleb(&mut data, 2);
                }
                1 => {
                    data.push(0x0d); // def_cfa_register
                    write_uleb(&mut data, 6);
                }
                _ => {
                    if let Some(&reg) = frame.saved.get(index - 2) {
                        data.push(0x80 | (reg & 0x3f));
                        write_uleb(&mut data, (3 + index - 2) as u64);
                    }
                }
            }
        }
        while (data.len() - start) % 8 != 0 {
            data.push(0);
        }
        patch_length(&mut data, start);
    }

    asm.sections[eh_frame].data = data;
    asm.relocs.append(&mut relocs);
    Ok(())
}

/// Unwind opcodes (`UNWIND_CODE.UnwindOp`) used by the prologue shape
/// the x86-64 ABI emits: pushes and one stack allocation.
const UWOP_PUSH_NONVOL: u8 = 0;
const UWOP_ALLOC_LARGE: u8 = 1;
const UWOP_ALLOC_SMALL: u8 = 2;

/// Windows x64 exception handling: a `RUNTIME_FUNCTION` in `.pdata` per
/// function pointing at its `UNWIND_INFO` in `.xdata`. Functions with a
/// personality carry `UNW_FLAG_EHANDLER|UHANDLER`, the mingw
/// `__gxx_personality_seh0` dispatcher, and the same Itanium LSDA bytes
/// the ELF path builds (libgcc's `_GCC_specific_handler` feeds them to
/// `__gxx_personality_v0` unchanged).
fn emit_seh(asm: &mut AsmModule, isa: &'static dyn TargetIsa, mir: &glcc_mir::Module, global_syms: &[Option<usize>], frames: &mut [FuncFrame]) -> Result<(), String> {
    let _text_section = ensure_section(asm, ".text", SectionFlags::Text, 16);
    let pdata_section = ensure_section(asm, ".pdata", SectionFlags::Rodata, 4);
    let xdata_section = ensure_section(asm, ".xdata", SectionFlags::Rodata, 4);
    let mut dwref_section: Option<usize> = None;
    let mut dwref_cache: HashMap<String, usize> = HashMap::new();
    // Only a frame with an LSDA names the personality. Creating the
    // symbol eagerly would leave an undefined `__gxx_personality_seh0`
    // in every Win64 object, which the MSVC linker rejects.
    let mut personality: Option<usize> = None;

    let (rva_type, _, rva_size) = isa.reloc(RelocKind::Abs32NB);
    let (pcrel_type, pcrel, pcrel_size) = isa.reloc(RelocKind::PcRel32);

    let mut xdata: Vec<u8> = Vec::new();
    let mut xrelocs: Vec<Reloc> = Vec::new();
    let mut pdata: Vec<u8> = Vec::new();
    let mut prelocs: Vec<Reloc> = Vec::new();

    for frame in frames.iter_mut() {
        let has_eh = frame.eh.as_ref().is_some_and(|eh| !eh.sites.is_empty());

        // Unwind codes describe how to undo the prologue, ordered by
        // descending prologue offset. rbp is an ordinary pushed
        // nonvolatile here (the frame pointer is set from rsp, so no
        // `SET_FPREG` is needed: undoing the pushes and the allocation
        // reaches the caller's rsp).
        let mut codes: Vec<(u16, u8, u8, Vec<u16>)> = Vec::new();
        if frame.no_frame_pointer {
            for (i, &reg) in frame.saved.iter().enumerate() {
                if let Some(&end) = frame.prologue_ends.get(i) {
                    codes.push((end as u16, UWOP_PUSH_NONVOL, reg, Vec::new()));
                }
            }
        } else {
            if let Some(&end) = frame.prologue_ends.first() {
                codes.push((end as u16, UWOP_PUSH_NONVOL, 5, Vec::new()));
            }
            for (i, &reg) in frame.saved.iter().enumerate() {
                if let Some(&end) = frame.prologue_ends.get(i + 2) {
                    codes.push((end as u16, UWOP_PUSH_NONVOL, reg, Vec::new()));
                }
            }
        }
        if frame.stack_adjust > 0 {
            let end = frame.prologue_ends.last().copied().unwrap_or(0) as u16;
            let n = frame.stack_adjust;
            if n <= 128 && n % 8 == 0 {
                codes.push((end, UWOP_ALLOC_SMALL, (n / 8 - 1) as u8, Vec::new()));
            } else if n % 8 == 0 && n / 8 <= u16::MAX as u32 {
                codes.push((end, UWOP_ALLOC_LARGE, 0, vec![(n / 8) as u16]));
            } else {
                codes.push((end, UWOP_ALLOC_LARGE, 1, vec![(n & 0xffff) as u16, (n >> 16) as u16]));
            }
        }
        codes.sort_by_key(|a| std::cmp::Reverse(a.0));

        let mut code_bytes: Vec<u8> = Vec::new();
        // Slot count excludes the even-length padding: the unwinder
        // walks exactly this many `UNWIND_CODE` entries.
        let mut code_slots = 0usize;
        for (offset, op, info, extra) in &codes {
            code_bytes.push(*offset as u8);
            code_bytes.push((op & 0xf) | (info << 4));
            for slot in extra {
                code_bytes.extend_from_slice(&slot.to_le_bytes());
            }
            code_slots += 1 + extra.len();
        }
        if code_bytes.len() % 4 != 0 {
            code_bytes.extend_from_slice(&[0, 0]);
        }

        align_to(&mut xdata, 4);
        let info_off = xdata.len();
        let prologue_end = frame.prologue_ends.last().copied().unwrap_or(0).min(255) as u8;
        let flags: u8 = if has_eh { 3 } else { 0 }; // EHANDLER | UHANDLER
        xdata.push(1 | (flags << 3));
        xdata.push(prologue_end);
        xdata.push(code_slots as u8);
        xdata.push(0); // FrameRegister = 0: no SET_FPREG
        xdata.extend_from_slice(&code_bytes);

        if let Some(eh) = frame.eh.as_mut().filter(|_| has_eh) {
            let handler_off = xdata.len();
            xdata.extend_from_slice(&[0u8; 4]);
            let personality = *personality.get_or_insert_with(|| seh_personality_symbol(asm));
            xrelocs.push(Reloc {
                section: xdata_section,
                offset: handler_off as i64,
                size: rva_size,
                pcrel: false,
                addend: 0,
                target: RelocTarget::Symbol(personality),
                r_type: rva_type,
                elf_type: 0,
            });

            let (bytes, slots) = build_lsda(&eh.sites, eh.type_table.len());
            let lsda_off = xdata.len();
            xdata.extend_from_slice(&bytes);
            eh.lsda = Some(lsda_off as u32);
            for (slot, entry) in slots.iter().zip(&eh.type_table) {
                let Some(global) = entry else { continue };
                let symbol = global_syms[global.index()].ok_or_else(|| format!("typeinfo {} has no symbol", mir.globals[*global].name))?;
                let name = &mir.globals[*global].name;
                let slot_symbol = dwref_slot(asm, &mut dwref_section, &mut dwref_cache, isa, name, symbol);
                xrelocs.push(Reloc {
                    section: xdata_section,
                    offset: (lsda_off + slot) as i64,
                    size: pcrel_size,
                    pcrel,
                    addend: 0,
                    target: RelocTarget::Symbol(slot_symbol),
                    r_type: pcrel_type,
                    elf_type: 0,
                });
            }
        }

        let entry = pdata.len();
        pdata.extend_from_slice(&[0u8; 12]);
        for (field, target, addend) in [
            (0, frame.sect, frame.start as i64),
            (4, frame.sect, (frame.start + frame.len) as i64),
            (8, xdata_section, info_off as i64),
        ] {
            prelocs.push(Reloc {
                section: pdata_section,
                offset: (entry + field) as i64,
                size: rva_size,
                pcrel: false,
                addend,
                target: RelocTarget::Section(target),
                r_type: rva_type,
                elf_type: 0,
            });
        }
    }

    asm.sections[xdata_section].data = xdata;
    asm.relocs.append(&mut xrelocs);
    asm.sections[pdata_section].data = pdata;
    asm.relocs.append(&mut prelocs);
    Ok(())
}

/// The mingw C++ personality: libgcc's SEH dispatcher around
/// `__gxx_personality_v0`.
fn seh_personality_symbol(asm: &mut AsmModule) -> usize {
    if let Some(index) = asm.symbols.iter().position(|s| s.name == "__gxx_personality_seh0") {
        return index;
    }
    asm.symbols.push(Symbol {
        name: "__gxx_personality_seh0".to_string(),
        defined: false,
        seen: true,
        extern_: true,
        global: true,
        local: false,
        weak: false,
        vis: 0,
        common: None,
        tls: false,
        size: 0,
        sect: None,
        value: 0,
        alias_of: None,
    });
    asm.symbols.len() - 1
}
