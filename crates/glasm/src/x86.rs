//! x86-64 backend: encoding via the nasm-port tables, flat fixup
//! patching, and rel8 branch relaxation.

use crate::arch::{Backend, Insn};
use crate::assemble::{Fixup, Reloc, Target};
use crate::expr::RValue;
use object::{Architecture, Endianness};

pub struct X86Backend;

/// One GNU NOP of exactly `n` bytes (table from tc-i386's
/// `md_emit_nops`); `n` must be in 0..=11.
fn nop_chunk(n: i64) -> &'static [u8] {
    match n {
        0 => &[],
        1 => &[0x90],
        2 => &[0x66, 0x90],
        3 => &[0x0f, 0x1f, 0x00],
        4 => &[0x0f, 0x1f, 0x40, 0x00],
        5 => &[0x0f, 0x1f, 0x44, 0x00, 0x00],
        6 => &[0x66, 0x0f, 0x1f, 0x44, 0x00, 0x00],
        7 => &[0x0f, 0x1f, 0x80, 0x00, 0x00, 0x00, 0x00],
        8 => &[0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
        9 => &[0x66, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
        10 => &[0x66, 0x2e, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
        _ => &[0x66, 0x66, 0x2e, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
    }
}

/// GNU's `.nops` sequence: a short/long jump over the padding when it
/// reaches 88 bytes, then a short remainder chunk followed by
/// max-sized chunks. `max` is clamped to the 1..=11 table range.
fn gnu_nops(count: i64, max: i64) -> Vec<u8> {
    let max = max.clamp(1, 11);
    let mut out = Vec::new();
    let mut rest = count.max(0);
    if rest >= 88 {
        if rest - 2 <= 127 {
            out.push(0xeb);
            out.push((rest - 2) as u8);
            rest -= 2;
        } else {
            out.push(0xe9);
            out.extend_from_slice(&((rest - 5) as i32).to_le_bytes());
            rest -= 5;
        }
    }
    let rem = rest % max;
    if rem != 0 {
        out.extend_from_slice(nop_chunk(rem));
    }
    let mut left = rest - rem;
    while left > 0 {
        out.extend_from_slice(nop_chunk(max));
        left -= max;
    }
    out
}

impl Backend for X86Backend {
    fn encode(&self, insn: &Insn, ctx: &crate::expr::EvalCtx, _relax_state: u8) -> Result<crate::encoding::Encoded, String> {
        match insn {
            Insn::X86(i) => crate::table::encode(i, ctx),
            _ => Err("not an x86 instruction".into()),
        }
    }

    fn finalize_all(
        &self,
        sections: &mut [crate::assemble::Section],
        symbols: &mut Vec<crate::assemble::Symbol>,
        fixups: Vec<Fixup>,
        relocs: &mut Vec<Reloc>,
    ) -> Result<(), Vec<String>> {
        let mut errors = Vec::new();
        for f in &fixups {
            let data = &mut sections[f.section].data;
            if let Err(msgs) = self.finalize_one(data, f, symbols, relocs) {
                // Name the extern symbol when the error is about one.
                let msgs = msgs
                    .into_iter()
                    .map(|m| {
                        if let (crate::expr::RValue::ExternRef { sym, .. }, false) = (&f.val, false) {
                            m + &format!(" (symbol `{}`)", symbols[*sym].name)
                        } else {
                            m
                        }
                    })
                    .collect::<Vec<_>>();
                errors.extend(msgs);
            }
        }
        if errors.is_empty() { Ok(()) } else { Err(errors) }
    }

    fn relax_step(&self, fixup: &Fixup, delta: i64, state: u8) -> Option<u8> {
        if fixup.pcrel && fixup.size == 1 && !(-128..=127).contains(&delta) && state < 1 {
            Some(1)
        } else {
            None
        }
    }

    fn object_arch(&self) -> Architecture {
        Architecture::X86_64
    }

    fn endianness(&self) -> Endianness {
        Endianness::Little
    }

    fn text_fill(&self) -> &'static [u8] {
        &[0x90]
    }

    fn default_align_fill(&self) -> Option<u8> {
        Some(0x90)
    }

    fn align_pad(&self, pad: i64, after_insn: bool, _cur_off: i64) -> Vec<u8> {
        // GNU's text alignment: a lone 0x90 up front unless the
        // preceding item was an instruction, then `.nops` padding.
        if pad <= 0 {
            return Vec::new();
        }
        if after_insn {
            return gnu_nops(pad, 11);
        }
        let mut out = vec![0x90];
        out.extend(gnu_nops(pad - 1, 11));
        out
    }

    fn nops(&self, count: i64, max: i64) -> Result<Vec<u8>, String> {
        Ok(gnu_nops(count, max))
    }
}

/// Scan an instruction's prefix bytes (legacy, then REX2 `D5 xx`
/// or EVEX `62 ..`, then REX) returning
/// (has_rex2, has_rex, opcode byte, is_evex).
fn scan_insn_prefixes(data: &[u8], f: &Fixup) -> (bool, bool, u8, bool) {
    let start = (f.offset - f.at as i64).max(0) as usize;
    let mut i = start;
    while i < data.len() && matches!(data[i], 0xf0 | 0xf2 | 0xf3 | 0x2e | 0x36 | 0x3e | 0x26 | 0x64 | 0x65 | 0x66 | 0x67) {
        i += 1;
    }
    if i < data.len() && data[i] == 0x62 {
        // EVEX: opcode follows the four prefix bytes.
        let op = data.get(i + 4).copied().unwrap_or(0);
        return (false, false, op, true);
    }
    let mut rex2 = false;
    if i < data.len() && data[i] == 0xd5 {
        rex2 = true;
        i += 2;
    }
    let mut rex = false;
    if i < data.len() && (0x40..=0x4f).contains(&data[i]) {
        rex = true;
        i += 1;
    }
    (rex2, rex, data.get(i).copied().unwrap_or(0), false)
}

impl X86Backend {
    /// The ELF relocation type for one field, following GNU as: PLT32
    /// for branches to symbols, PC32 for other PC-relative fields,
    /// 32S only for instruction fields against undefined symbols
    /// (data fields and defined symbols take plain 32).
    /// ELF relocation type for an `@suffix` (@GOTPCRELX-style) field.
    fn x86_mod_type(&self, data: &[u8], f: &Fixup, kind: crate::expr::ModKind) -> u32 {
        use crate::expr::ModKind;
        use object::elf::*;
        match kind {
            ModKind::Size => {
                if f.size == 8 {
                    R_X86_64_SIZE64.0
                } else {
                    R_X86_64_SIZE32.0
                }
            }
            ModKind::Plt => R_X86_64_PLT32.0,
            ModKind::Gotpcrel => {
                if f.size == 8 {
                    // R_X86_64_GOTPC64 (28; the object crate's
                    // GOTPC64 constant is 29, GNU as emits 28).
                    return 28;
                }
                if f.size == 4 && f.pcrel {
                    // Relaxable rip-relative forms take the X types:
                    // REX2 selects CODE_4, a plain REX prefix selects
                    // REX_GOTPCRELX, bare forms GOTPCRELX.
                    let (rex2, rex, op, evex) = scan_insn_prefixes(data, f);
                    if op == 0x8b || op == 0xff || ((rex || rex2 || evex) && op == 0x03) {
                        return if evex {
                            R_X86_64_CODE_6_GOTPCRELX.0
                        } else if rex2 {
                            R_X86_64_CODE_4_GOTPCRELX.0
                        } else if rex {
                            R_X86_64_REX_GOTPCRELX.0
                        } else {
                            R_X86_64_GOTPCRELX.0
                        };
                    }
                }
                R_X86_64_GOTPCREL.0
            }
            ModKind::Got => {
                if f.size == 8 {
                    R_X86_64_GOT64.0
                } else {
                    R_X86_64_GOT32.0
                }
            }
            ModKind::Gotoff => R_X86_64_GOTOFF64.0,
            ModKind::Gotplt => R_X86_64_GOTPLT64.0,
            ModKind::TlsGd => R_X86_64_TLSGD.0,
            ModKind::TlsLd => R_X86_64_TLSLD.0,
            ModKind::TlsDesc => {
                let (rex2, _, _, evex) = scan_insn_prefixes(data, f);
                if evex {
                    R_X86_64_CODE_6_GOTPC32_TLSDESC.0
                } else if rex2 {
                    R_X86_64_CODE_4_GOTPC32_TLSDESC.0
                } else {
                    R_X86_64_GOTPC32_TLSDESC.0
                }
            }
            ModKind::TlsDescCall => R_X86_64_TLSDESC_CALL.0,
            ModKind::SLong32S => R_X86_64_32S.0,
            ModKind::TlsLe => {
                if f.size == 8 {
                    R_X86_64_TPOFF64.0
                } else {
                    R_X86_64_TPOFF32.0
                }
            }
            ModKind::TlsDm => {
                if f.size == 8 {
                    R_X86_64_DTPOFF64.0
                } else {
                    R_X86_64_DTPOFF32.0
                }
            }
            ModKind::Tpoff => {
                if f.size == 8 {
                    R_X86_64_TPOFF64.0
                } else {
                    R_X86_64_TPOFF32.0
                }
            }
            ModKind::Dtpoff => {
                if f.size == 8 {
                    R_X86_64_DTPOFF64.0
                } else {
                    R_X86_64_DTPOFF32.0
                }
            }
            ModKind::Gottpoff | ModKind::Gotntpoff | ModKind::Indntpoff => {
                let (rex2, _, _, evex) = scan_insn_prefixes(data, f);
                if evex {
                    R_X86_64_CODE_6_GOTTPOFF.0
                } else if rex2 {
                    R_X86_64_CODE_4_GOTTPOFF.0
                } else {
                    R_X86_64_GOTTPOFF.0
                }
            }
            _ => R_X86_64_32.0,
        }
    }

    fn reloc_type(&self, f: &Fixup, symbol_target: bool, undefined_target: bool, force_pcrel: bool, mod_type: Option<u32>) -> u32 {
        use object::elf::*;
        if let Some(t) = mod_type {
            return t;
        }
        if f.pcrel || force_pcrel {
            return match f.size {
                4 if f.layout == crate::encoding::FieldLayout::X86Branch && symbol_target => R_X86_64_PLT32.0,
                4 => R_X86_64_PC32.0,
                8 => R_X86_64_PC64.0,
                // 16-bit-mode rel8/rel16 branches to externs keep
                // their narrow PC8/PC16 relocations, like GNU as.
                2 => R_X86_64_PC16.0,
                1 => R_X86_64_PC8.0,
                _ => R_X86_64_PC32.0,
            };
        }
        match f.size {
            1 => R_X86_64_8.0,
            2 => R_X86_64_16.0,
            // The x86 encoder marks sign-extended fields (imm32 with
            // REX.W/push, disp32 in 64-bit addressing) for 32S;
            // other instruction fields (`.insn` raws) keep the
            // undefined-symbol rule.
            4 if f.field_kind != 0 => {
                if f.rel32s {
                    R_X86_64_32S.0
                } else {
                    R_X86_64_32.0
                }
            }
            4 if f.insn.is_some() && undefined_target => R_X86_64_32S.0,
            4 => R_X86_64_32.0,
            _ => R_X86_64_64.0,
        }
    }

    fn finalize_one(&self, data: &mut [u8], f: &Fixup, symbols: &[crate::assemble::Symbol], relocs: &mut Vec<Reloc>) -> Result<(), Vec<String>> {
        let pos = f.offset as usize;
        // Plain references to _GLOBAL_OFFSET_TABLE_ take the
        // GOTPC32/GOTPC64 relocation types in GNU as.
        let got_sym_type = {
            let sym_name = match &f.val {
                RValue::ExternRef { sym, .. } | RValue::RelDiffExtern { sym, .. } => Some(symbols[*sym].name.as_str()),
                RValue::SectVal { sym: Some(i), .. } | RValue::RelDiff { sym: Some(i), .. } => Some(symbols[*i].name.as_str()),
                _ => None,
            };
            if sym_name == Some("_GLOBAL_OFFSET_TABLE_") {
                Some(if f.size == 8 { 28 } else { 26 })
            } else {
                None
            }
        };
        // `@PLT` on a branch to a symbol defined in this object
        // resolves to a plain PC32 section reference (immediate
        // and data forms keep PLT32).
        let plt_defined = f.pcrel && matches!(&f.val, RValue::SectVal { .. });
        let mod_type = if let crate::encoding::FieldLayout::X86Mod(kind) = f.layout {
            if kind == crate::expr::ModKind::Plt && plt_defined {
                // `foo@PLT` to a symbol defined in this object
                // resolves to a plain PC32 section reference.
                None
            } else {
                // `.slong` diff expressions stay PC-relative (32S only
                // for plain references), and the GOT symbol type wins
                // over the `.slong` wrapper.
                if kind == crate::expr::ModKind::SLong32S && (matches!(f.val, RValue::RelDiff { .. } | RValue::RelDiffExtern { .. }) || got_sym_type.is_some()) {
                    got_sym_type
                } else {
                    Some(self.x86_mod_type(data, f, kind))
                }
            }
        } else {
            got_sym_type
        };
        // GOTPC32 instruction-immediate fields carry addend +2.
        let got_imm_adj: i64 = if mod_type == Some(26) && f.insn.is_some() && !f.pcrel { 2 } else { 0 };
        match &f.val {
            RValue::Const(v) => {
                if !fits_signed(*v, f.size) && !fits_unsigned(*v, f.size) {
                    return Err(vec![format!("value {v} does not fit in {} bytes", f.size)]);
                }
                patch(data, pos, *v, f.size);
                Ok(())
            }
            RValue::SectVal { sect: target, off, sym } => {
                if f.pcrel && *target == f.section {
                    let d = off - f.pcrel_base();
                    if f.size == 1 && !(-128..=127).contains(&d) {
                        // Relaxation should have handled this; leave the
                        // placeholder bytes alone.
                        return Ok(());
                    }
                    patch(data, pos, d, f.size);
                    Ok(())
                } else {
                    // Defined global/weak symbols are named directly
                    // (with the addend rebased past the symbol); locals
                    // fold into their section, like GNU as.
                    let named = sym.filter(|&i| symbols[i].global || symbols[i].extern_);
                    let (target, addend) = match named {
                        Some(i) => (Target::Symbol(i), f.reloc_addend(off - symbols[i].value) + got_imm_adj),
                        None => (Target::Section(*target), f.reloc_addend(*off) + got_imm_adj),
                    };
                    relocs.push(Reloc {
                        section: f.section,
                        offset: f.offset,
                        size: f.size,
                        pcrel: f.pcrel,
                        addend,
                        target,
                        r_type: 0,
                        elf_type: self.reloc_type(f, named.is_some(), false, false, mod_type),
                    });
                    Ok(())
                }
            }
            RValue::ExternRef { sym, off } => {
                let data_field = f.insn.is_none();
                relocs.push(Reloc {
                    section: f.section,
                    offset: f.offset,
                    size: f.size,
                    pcrel: f.pcrel,
                    addend: f.reloc_addend(*off) + got_imm_adj,
                    target: Target::Symbol(*sym),
                    // Data fields against externs take plain 32;
                    // instruction immediates take 32S.
                    r_type: 0,
                    elf_type: self.reloc_type(f, true, !data_field, false, mod_type),
                });
                Ok(())
            }
            // Cross-section `sym - .`: a PC-relative relocation
            // (R_X86_64_PC32/PC64 by field size) against the named
            // global symbol or the target section, like GNU as.
            RValue::RelDiff { sect, off, sym } => {
                let named = sym.filter(|&i| symbols[i].global || symbols[i].extern_);
                let (target, addend) = match named {
                    Some(i) => (Target::Symbol(i), off - symbols[i].value + f.at as i64),
                    None => (Target::Section(*sect), *off + f.at as i64),
                };
                relocs.push(Reloc {
                    section: f.section,
                    offset: f.offset,
                    size: f.size,
                    pcrel: true,
                    addend,
                    target,
                    r_type: 0,
                    // Difference expressions take PC32, not PLT32
                    // (PLT32 is only for plain symbol targets).
                    elf_type: self.reloc_type(f, false, false, true, mod_type),
                });
                Ok(())
            }
            RValue::RelDiffExtern { sym, off } => {
                relocs.push(Reloc {
                    section: f.section,
                    offset: f.offset,
                    size: f.size,
                    pcrel: true,
                    // The stored addend already folds in the place
                    // offset (insn start); advance it to the field.
                    addend: *off + f.at as i64,
                    target: Target::Symbol(*sym),
                    r_type: 0,
                    elf_type: self.reloc_type(f, false, false, true, mod_type),
                });
                Ok(())
            }
            RValue::AbsDiff { .. } => Err(vec!["cross-section difference is not supported in x86 data directives".into()]),
        }
    }
}

fn fits_signed(v: i64, size: u8) -> bool {
    match size {
        1 => (-128..=127).contains(&v),
        2 => (-0x8000..=0x7fff).contains(&v),
        4 => (-0x8000_0000..=0x7fff_ffff).contains(&v),
        _ => true,
    }
}

fn fits_unsigned(v: i64, size: u8) -> bool {
    match size {
        1 => (0..=255).contains(&v),
        2 => (0..=0xffff).contains(&v),
        4 => (0..=0xffff_ffff).contains(&v),
        _ => true,
    }
}

pub fn patch(data: &mut [u8], at: usize, v: i64, size: u8) {
    for i in 0..size as usize {
        data[at + i] = (v >> (i * 8)) as u8;
    }
}
