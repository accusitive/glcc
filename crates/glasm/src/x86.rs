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
                let msgs = msgs.into_iter().map(|m| {
                    if let (crate::expr::RValue::ExternRef { sym, .. }, false) = (&f.val, false) {
                        m + &format!(" (symbol `{}`)", symbols[*sym].name)
                    } else {
                        m
                    }
                }).collect::<Vec<_>>();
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

    fn align_pad(&self, pad: i64, after_insn: bool) -> Vec<u8> {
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

impl X86Backend {
    /// The ELF relocation type for one field, following GNU as: PLT32
    /// for branches to symbols, PC32 for other PC-relative fields,
    /// 32S only for instruction fields against undefined symbols
    /// (data fields and defined symbols take plain 32).
    fn reloc_type(&self, f: &Fixup, symbol_target: bool, undefined_target: bool, force_pcrel: bool) -> u32 {
        use object::elf::*;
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
                        Some(i) => (Target::Symbol(i), f.reloc_addend(off - symbols[i].value)),
                        None => (Target::Section(*target), f.reloc_addend(*off)),
                    };
                    relocs.push(Reloc {
                        section: f.section,
                        offset: f.offset,
                        size: f.size,
                        pcrel: f.pcrel,
                        addend,
                        target,
                        r_type: 0,
                        elf_type: self.reloc_type(f, named.is_some(), false, false),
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
                    addend: f.reloc_addend(*off),
                    target: Target::Symbol(*sym),
                    // Data fields against externs take plain 32;
                    // instruction immediates take 32S.
                    r_type: 0,
                        elf_type: self.reloc_type(f, true, !data_field, false),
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
                    elf_type: self.reloc_type(f, false, false, true),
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
                    elf_type: self.reloc_type(f, false, false, true),
                });
                Ok(())
            }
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
