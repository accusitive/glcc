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
pub use stmt::{EquDefs, RegAliases};
pub use x86::{gas_reg_number, is_rex_prefix, parse_intel_insn, parse_x86_insn};

use crate::arch::Arch;
use crate::assemble::{self, AsmError};
use crate::expr::Expr;
use crate::insn::Stmt;
use crate::parse::ParseError;
use crate::regs;
use lexer::split_statements;
use preproc::Preproc;
use stmt::parse_line;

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
            Arch::Riscv32 | Arch::Riscv64 | Arch::Riscv64Soft => LexMode::Riscv,
            Arch::Aarch64 => LexMode::A64,
            // PowerPC GAS: `#` comments, bare registers/immediates,
            // `%hi(sym)`-style modifiers lexed as register tokens —
            // the same lexer shape as RISC-V.
            Arch::Ppc64 | Arch::Ppc64Ps3 | Arch::Ppc64Xenon => LexMode::Riscv,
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

/// One `.set`/`.equ` definition relevant to register aliases: a
/// direct register, or a chain link to another name (chains may be
/// defined in any order: `.equ z, y` before `.equ y, %st(1)`).
enum AliasDef {
    Reg(i32),
    Link(String),
}

fn record_alias(defs: &mut std::collections::HashMap<String, AliasDef>, name: &str, value: &Expr, arch: Arch) {
    let sym = match value {
        Expr::Sym(s) | Expr::QuotedSym(s) => s.as_str(),
        _ => {
            defs.remove(name);
            return;
        }
    };
    let bare = sym.strip_prefix('%').unwrap_or(sym);
    if let Some(r) = regs::lookup(bare) {
        defs.insert(name.to_string(), AliasDef::Reg(r as i32));
    } else if arch == Arch::Aarch64 {
        #[cfg(feature = "text-asm")]
        if let Some(packed) = crate::aarch64::alias_number(bare) {
            defs.insert(name.to_string(), AliasDef::Reg(packed));
            return;
        }
        defs.insert(name.to_string(), AliasDef::Link(bare.to_string()));
    } else {
        defs.insert(name.to_string(), AliasDef::Link(bare.to_string()));
    }
}

fn resolve_aliases(defs: &std::collections::HashMap<String, AliasDef>) -> RegAliases {
    let mut out = RegAliases::new();
    for name in defs.keys() {
        let mut cur: &str = name;
        let mut seen: Vec<&str> = Vec::new();
        let reg = loop {
            if seen.contains(&cur) {
                break None;
            }
            seen.push(cur);
            match defs.get(cur) {
                Some(AliasDef::Reg(r)) => break Some(*r),
                Some(AliasDef::Link(t)) => cur = t.as_str(),
                None => break None,
            }
        };
        if let Some(r) = reg {
            out.insert(name.clone(), r);
        }
    }
    out
}


/// Position-sensitive parse state for `parse_module_with_defs`:
/// register aliases, `.set` definitions, and syntax toggles evolve
/// as statements are absorbed, in stream order.
#[derive(Default)]
struct ParseLoopState {
    aliases: RegAliases,
    alias_defs: std::collections::HashMap<String, AliasDef>,
    equ_defs: EquDefs,
    intel: bool,
    noprefix: bool,
    arch_name: String,
    cur_bits: u8,
    gcc16: bool,
}

impl ParseLoopState {
    fn absorb(&mut self, ss: &mut [Stmt], arch: Arch) {
        for s in ss.iter_mut() {
            match s {
                Stmt::IntelSyntax(on, np, _) => {
                    self.intel = *on;
                    self.noprefix = *np;
                }
                Stmt::Arch(a, _) => self.arch_name = a.clone(),
                Stmt::Set { name, value, line } => {
                    record_alias(&mut self.alias_defs, name, value, arch);
                    self.aliases = resolve_aliases(&self.alias_defs);
                    self.equ_defs.insert(name.clone(), value.clone());
                    // An AArch64 register alias (`.req` /
                    // `.set name, xN`) must not reach the assembler as
                    // a symbol definition: the register name is not a
                    // symbol there.
                    #[cfg(feature = "text-asm")]
                    if arch == Arch::Aarch64 && matches!(value, Expr::Sym(s) if crate::aarch64::alias_number(s).is_some()) {
                        *s = Stmt::Ignored(*line);
                    }
                }
                Stmt::Bits(b, _) => {
                    self.cur_bits = *b;
                    self.gcc16 = false;
                }
                Stmt::BitsGcc16(b, _) => {
                    self.cur_bits = *b;
                    self.gcc16 = true;
                }
                Stmt::Insn(crate::arch::Insn::X86(ins)) => {
                    ins.bits = self.cur_bits;
                    ins.gcc16 = self.gcc16;
                }
                _ => {}
            }
        }
    }

    fn parse_part(&mut self, part: &str, src_line: u32, lineno: usize, numlabels: &NumLabels, arch: Arch, errors: &mut Vec<ParseError>) -> Vec<Stmt> {
        match parse_line(part, src_line, lineno, numlabels, arch, &self.aliases, &self.equ_defs, self.intel, self.noprefix, &self.arch_name, self.cur_bits, self.gcc16) {
            Ok(mut ss) => {
                self.absorb(&mut ss, arch);
                ss
            }
            Err(msg) => {
                errors.push(ParseError { line: src_line, msg });
                Vec::new()
            }
        }
    }
}

/// If `trimmed` is a `.rept` header part, the count expression text.
fn rept_header(trimmed: &str) -> Option<&str> {
    let rest = trimmed.strip_prefix(".rept")?;
    if rest.is_empty() || rest.starts_with(|c: char| c.is_whitespace()) {
        Some(rest.trim())
    } else {
        None
    }
}

fn is_endr_part(trimmed: &str) -> bool {
    trimmed == ".endr" || trimmed.strip_prefix(".endr").is_some_and(|r| r.starts_with(|c: char| c.is_whitespace()))
}

fn parse_rept_count(text: &str, mode: LexMode, lineno: usize, numlabels: &NumLabels) -> Result<Expr, String> {
    let g = lexer::lex_line(text, mode)?;
    let mut t = cursor::GToks { g: &g, pos: 0 };
    t.expr(lineno, numlabels)
}

/// Collect one deferred `.rept` block from the flat part stream
/// (`flat[*i]` is its header), consuming through the matching
/// `.endr`. Body parts are parsed (and absorbed) in stream order;
/// nested deferred blocks recurse.
fn collect_rept(flat: &[(String, u32, usize)], i: &mut usize, state: &mut ParseLoopState, arch: Arch, mode: LexMode, numlabels: &NumLabels, errors: &mut Vec<ParseError>) -> Option<Stmt> {
    let (part, src_line, lineno) = flat[*i].clone();
    let count_text = rept_header(part.trim_start())?.to_string();
    *i += 1;
    let count = match parse_rept_count(&count_text, mode, lineno, numlabels) {
        Ok(e) => e,
        Err(msg) => {
            errors.push(ParseError { line: src_line, msg });
            return None;
        }
    };
    let mut body: Vec<Stmt> = Vec::new();
    while *i < flat.len() {
        let (p, sl, ln) = flat[*i].clone();
        let t = p.trim_start();
        if is_endr_part(t) {
            *i += 1;
            return Some(Stmt::Rept { count, body, line: src_line });
        }
        if rept_header(t).is_some() {
            if let Some(inner) = collect_rept(flat, i, state, arch, mode, numlabels, errors) {
                body.push(inner);
            }
            continue;
        }
        if mode == LexMode::A64 && t.starts_with('#') {
            *i += 1;
            continue;
        }
        let ss = state.parse_part(&p, sl, ln, numlabels, arch, errors);
        body.extend(ss);
        *i += 1;
    }
    errors.push(ParseError {
        line: src_line,
        msg: "`.rept' without matching `.endr'".into(),
    });
    None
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
    let expanded = pp.run(&raw)?;
    let expanded = if std::env::var_os("GLCC_NO_PREPROC").is_some() {
        raw.iter().enumerate().map(|(i, s)| (s.to_string(), (i + 1) as u32)).collect::<Vec<_>>()
    } else {
        expanded
    };
    let texts: Vec<&str> = expanded.iter().map(|(text, _)| text.as_str()).collect();
    let numlabels = NumLabels::scan(&texts);
    // `.set`/`.equ` register aliases are position-sensitive: the map
    // evolves as definitions are encountered (a later `.equ r, xtrn`
    // must not rewrite an earlier `movl (r), %eax`).
    //
    // Statements are consumed from a flat part stream (`;`-split), so
    // a deferred `.rept` block (label-difference count, passed
    // through by the preprocessor) can group its body parts here.
    let mut flat: Vec<(String, u32, usize)> = Vec::new();
    for (lineno, (text, src_line)) in expanded.iter().enumerate() {
        for part in split_statements(text, mode) {
            flat.push((part.to_string(), *src_line, lineno));
        }
    }
    let mut state = ParseLoopState {
        cur_bits: 64,
        ..Default::default()
    };
    let mut stmts = Vec::new();
    let mut errors = Vec::new();
    let mut i = 0;
    while i < flat.len() {
        let (part, src_line, lineno) = flat[i].clone();
        let trimmed = part.trim_start();
        // A statement cannot start with `/`: it begins a comment to
        // end of line (`/aad;aam` assembles nothing), as with GNU as
        // --divide. Skip the rest of this source line.
        if trimmed.starts_with('/') {
            while i < flat.len() && flat[i].2 == lineno {
                i += 1;
            }
            continue;
        }
        // Preprocessed input carries `# <n> "file"` linemarkers. On
        // AArch64 a leading `#` would lex as an immediate, so drop
        // linemarker statements outright (GAS accepts them).
        if mode == LexMode::A64 && trimmed.starts_with('#') {
            i += 1;
            continue;
        }
        if rept_header(trimmed).is_some() {
            if let Some(s) = collect_rept(&flat, &mut i, &mut state, arch, mode, &numlabels, &mut errors) {
                stmts.push(s);
            }
            continue;
        }
        let ss = state.parse_part(&part, src_line, lineno, &numlabels, arch, &mut errors);
        stmts.extend(ss);
        i += 1;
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
