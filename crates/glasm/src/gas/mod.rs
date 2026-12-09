//! GAS/AT&T syntax frontend (the `.s` dialect GNU `as` and glcc's own
//! generated asm use), translated onto the shared statement model.
//! x86_64 uses AT&T operand syntax (`%reg`/`$imm`/`disp(base,index,
//! scale)`); RISC-V and AArch64 have their own operand syntaxes with the
//! same lexer and directive handling.
//!
//! The stage split mirrors the work GNU as does per line: `preproc`
//! expands macros/conditionals textually, `lexer` turns a line into
//! tokens, `stmt` splits labels and assignments and dispatches to
//! `directive` or the architecture module (`x86`, `riscv`, `aarch64`)
//! for operands. `cursor` holds the token cursor every operand parser
//! shares.

pub(crate) mod cursor;
mod directive;
mod labels;
mod lexer;
mod preproc;
mod stmt;
mod x86;

pub use labels::NumLabels;
pub use lexer::GTok;
pub use stmt::RegAliases;
pub use x86::{gas_reg_number, is_rex_prefix, parse_intel_insn, parse_x86_insn};

use crate::arch::Arch;
use crate::assemble::{self, AsmError};
use crate::insn::Stmt;
use crate::parse::ParseError;
use lexer::split_statements;
use preproc::Preproc;
use stmt::{parse_line, scan_reg_aliases};

/// Lexing quirks per architecture: comment/immediate/register markers.
#[derive(Clone, Copy, PartialEq)]
pub enum LexMode {
    /// x86: `#` and `;` comments, `$` immediates, `%` registers.
    X86,
    /// RISC-V: `#` comments, `%hi(...)`-style modifiers (lexed as
    /// register tokens by the shared lexer).
    Riscv,
    /// AArch64: `//` comments, `#` immediates.
    A64,
}

impl LexMode {
    pub(crate) fn for_arch(arch: Arch) -> LexMode {
        match arch {
            Arch::X86_64 => LexMode::X86,
            Arch::Riscv32 | Arch::Riscv64 => LexMode::Riscv,
            Arch::Aarch64 => LexMode::A64,
            // PowerPC GAS: `#` comments, bare registers/immediates,
            // `%hi(sym)`-style modifiers lexed as register tokens —
            // the same lexer shape as RISC-V.
            Arch::Ppc64 | Arch::Ppc64Ps3 => LexMode::Riscv,
        }
    }
}

/// Assembles GAS-syntax source (any arch) into an ELF64 object.
pub fn assemble_to_elf(src: &str, arch: Arch) -> Result<Vec<u8>, Vec<AsmError>> {
    assemble_to_elf_with_defs(src, arch, &[])
}

/// Like `assemble_to_elf`, with `--defsym name=value` definitions
/// visible to the preprocessor conditionals.
pub fn assemble_to_elf_with_defs(src: &str, arch: Arch, defs: &[(String, i64)]) -> Result<Vec<u8>, Vec<AsmError>> {
    let module = assemble_module_with_defs(src, arch, defs)?;
    crate::elf::write_module_elf(&module, arch).map_err(|e| vec![AsmError { line: 0, msg: e }])
}

/// Assembles GAS-syntax source into a Win64 COFF object. The syntax is
/// the subset the Windows-target runtime asm uses: plain `.text`/`.data`
/// sections, `.globl`, alignment and data directives (COFF has no
/// `.type`/`.size`, and GAS's COFF dialect omits them too).
pub fn assemble_to_coff(src: &str, arch: Arch) -> Result<Vec<u8>, Vec<AsmError>> {
    let module = assemble_module_with_defs(src, arch, &[])?;
    crate::coff::write_module_coff(&module, arch).map_err(|e| vec![AsmError { line: 0, msg: e }])
}

fn assemble_module_with_defs(src: &str, arch: Arch, defs: &[(String, i64)]) -> Result<assemble::Module, Vec<AsmError>> {
    let stmts = parse_module_with_defs(src, arch, defs).map_err(|errs| errs.into_iter().map(|e| AsmError { line: e.line, msg: e.msg }).collect::<Vec<_>>())?;
    assemble::assemble(&stmts, arch)
}

pub fn parse_module(src: &str, arch: Arch) -> Result<Vec<Stmt>, Vec<ParseError>> {
    parse_module_with_defs(src, arch, &[])
}

pub fn parse_module_with_defs(src: &str, arch: Arch, defs: &[(String, i64)]) -> Result<Vec<Stmt>, Vec<ParseError>> {
    let src = lexer::strip_block_comments(src);
    let raw: Vec<&str> = src.lines().collect();
    let mode = LexMode::for_arch(arch);
    // Macros, conditionals, and `.rept`/`.irp` expand textually before
    // any statement parsing: bodies repeat per invocation and `.if`
    // sees the substituted arguments (GAS expands before assembling).
    let mut pp = Preproc::new(mode);
    for (name, value) in defs {
        pp.define(name, *value);
    }
    let expanded = match pp.run(&raw) {
        Ok(lines) => lines,
        Err(errors) => return Err(errors),
    };
    let expanded = if std::env::var_os("GLCC_NO_PREPROC").is_some() {
        raw.iter().enumerate().map(|(i, s)| (s.to_string(), (i + 1) as u32)).collect::<Vec<_>>()
    } else {
        expanded
    };
    let texts: Vec<&str> = expanded.iter().map(|(text, _)| text.as_str()).collect();
    let numlabels = NumLabels::scan(&texts);
    let aliases = scan_reg_aliases(&texts, mode);
    let mut stmts = Vec::new();
    let mut errors = Vec::new();
    let mut intel = false;
    let mut noprefix = false;
    let mut arch_name = String::new();
    let mut cur_bits: u8 = 64;
    let mut gcc16 = false;
    for (lineno, (text, src_line)) in expanded.iter().enumerate() {
        // GAS `;` separates statements on a line.
        for part in split_statements(text, mode) {
            // `--divide` comment lines (`/ ...`): a statement cannot
            // start with `/`, so treat it as a comment like GNU as
            // with --divide does.
            let trimmed = part.trim_start();
            if trimmed.starts_with("/ ") || trimmed.starts_with("//") {
                continue;
            }
            match parse_line(part, *src_line, lineno, &numlabels, arch, &aliases, intel, noprefix, &arch_name, cur_bits, gcc16) {
                Ok(mut ss) => {
                    for s in &mut ss {
                        match s {
                            Stmt::IntelSyntax(on, np, _) => {
                                intel = *on;
                                noprefix = *np;
                            }
                            Stmt::Arch(a, _) => arch_name = a.clone(),
                            Stmt::Bits(b, _) => {
                                cur_bits = *b;
                                gcc16 = false;
                            }
                            Stmt::BitsGcc16(b, _) => {
                                cur_bits = *b;
                                gcc16 = true;
                            }
                            Stmt::Insn(crate::arch::Insn::X86(ins)) => {
                                ins.bits = cur_bits;
                                ins.gcc16 = gcc16;
                            }
                            _ => {}
                        }
                    }
                    stmts.extend(ss);
                }
                Err(msg) => errors.push(ParseError { line: *src_line, msg }),
            }
        }
    }
    if errors.is_empty() {
        Ok(stmts)
    } else {
        if std::env::var_os("GLCC_DUMP_FAILED_ASM").is_some() {
            let _ = std::fs::write(
                "/tmp/glcc-pp-out.s",
                expanded.iter().map(|(text, line)| format!("{text} !line {line}\n")).collect::<String>(),
            );
        }
        Err(errors)
    }
}
