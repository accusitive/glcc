//! PowerPC64 backend (big-endian, ELFv1; also the PS3 CellOS Lv-2
//! ELF identity): fixed 32-bit instructions, core integer + FP set.
//!
//! The statement pipeline, expression evaluator and ELF writer are
//! shared; this module owns the GAS operand syntax (`r3`/`3`, bare
//! immediates, `disp(rA)` addressing, `%ha(sym)`/`sym@ha` modifiers)
//! and the encodings. Encoding constants were derived from the
//! PowerISA field layouts and cross-checked against LLVM's integrated
//! assembler (`llvm-mc -triple=powerpc64-unknown-linux-gnu`), which
//! the differential tests in `tests/ppc64_diff.rs` use as oracle.
//!
//! Relocation policy (matched against llvm-mc):
//! - same-section branches to local symbols resolve in place with
//!   no relocation; branches to globals/externs keep a REL24/REL14
//!   relocation (addend = section-relative target offset for
//!   defined globals, expression addend for externs),
//! - D-form symbol immediates always relocate (ADDR16 family) with
//!   a zero field; the DS form (ld/ldu/std/stdu/lwa) uses
//!   R_PPC64_ADDR16_DS for plain displacements,
//! - data fields relocate ABS16/32/64 and stay zero.
//!
//! Not yet supported: TOC relocations (`@toc`, `%toc(...)`), VMX,
//! paired/HLE forms, branch relaxation.

use crate::arch::Backend;
use crate::assemble::{Fixup, Reloc, Section, Symbol, Target};
use crate::common::{err_op, expect_ops, fits_signed};
use crate::encoding::{Encoded, FieldLayout, FixupReq};
use crate::expr::{EvalCtx, Expr, ModKind, RValue};
use crate::gas::cursor::{GToks, eval_expr_toks, numeric_ref_name};
use crate::gas::GTok;
use object::elf::{R_PPC64_ADDR16, R_PPC64_ADDR16_DS, R_PPC64_ADDR16_HA, R_PPC64_ADDR16_HI, R_PPC64_ADDR16_LO, R_PPC64_ADDR16_LO_DS, R_PPC64_ADDR32, R_PPC64_ADDR64, R_PPC64_DTPREL16, R_PPC64_DTPREL16_DS, R_PPC64_DTPREL16_HA, R_PPC64_DTPREL16_LO, R_PPC64_DTPREL16_LO_DS, R_PPC64_GOT16, R_PPC64_GOT16_DS, R_PPC64_GOT16_HA, R_PPC64_GOT16_LO, R_PPC64_GOT16_LO_DS, R_PPC64_GOT_TPREL16_DS, R_PPC64_REL14, R_PPC64_REL16, R_PPC64_REL24, R_PPC64_REL32, R_PPC64_REL64, R_PPC64_TOC16, R_PPC64_TOC16_DS, R_PPC64_TOC16_HA, R_PPC64_TOC16_LO, R_PPC64_TOC16_LO_DS, R_PPC64_TPREL16, R_PPC64_TPREL16_DS, R_PPC64_TPREL16_HA, R_PPC64_TPREL16_LO, R_PPC64_TPREL16_LO_DS};
use object::{Architecture, Endianness};

// ---------------------------------------------------------------------
// Operand model
// ---------------------------------------------------------------------

/// One PowerPC64 instruction.
#[derive(Clone, Debug)]
pub struct Insn {
    pub mnemonic: String,
    pub operands: Vec<Operand>,
    pub line: u32,
}

/// A PPC operand. Bare numeric registers (`3`) parse as immediates and
/// are accepted by `reg_of` in register positions (the encoder knows
/// the shape each mnemonic expects, so `addi 3,4,5` disambiguates by
/// position, like GNU as).
#[derive(Clone, Debug)]
pub enum Operand {
    Reg(u8),
    Imm(Expr),
    /// `disp(rA)`.
    Mem { base: u8, disp: Expr },
}

/// Register numbers from GAS spellings: `rN`/`fN`/`vN`/`crN`, `sp`
/// (r1), `toc` (r2). The number alone is kept; the encoder knows which
/// register file each operand position belongs to.
pub fn reg_number(name: &str) -> Option<u8> {
    let lower = name.to_ascii_lowercase();
    match lower.as_str() {
        "sp" => return Some(1),
        "toc" => return Some(2),
        _ => {}
    }
    for prefix in ["r", "f", "v", "cr"] {
        if let Some(rest) = lower.strip_prefix(prefix)
            && !rest.is_empty()
            && rest.bytes().all(|b| b.is_ascii_digit())
            && let Ok(n) = rest.parse::<u8>()
            && n < 32
        {
            return Some(n);
        }
    }
    None
}

pub fn parse_insn(g: &[GTok], line_no: u32, lineno: usize, numlabels: &crate::gas::NumLabels) -> Result<crate::insn::Stmt, String> {
    let mut t = GToks { g, pos: 0 };
    let GTok::Ident(mn) = t.bump().ok_or("expected instruction")? else {
        return Err("expected instruction".into());
    };
    let mnemonic = mn.to_ascii_lowercase();
    let mut operands = Vec::new();
    if t.pos < t.g.len() {
        loop {
            operands.push(parse_operand(&mut t, lineno, numlabels)?);
            if !t.eat_punct(",") {
                break;
            }
        }
    }
    if t.pos != t.g.len() {
        return Err("junk after instruction operands".into());
    }
    Ok(crate::insn::Stmt::Insn(crate::arch::Insn::Ppc64(Insn {
        mnemonic,
        operands,
        line: line_no,
    })))
}

fn modifier(kind_name: &str) -> Result<Option<ModKind>, String> {
    Ok(Some(match kind_name {
        "ha" => ModKind::Ha,
        "l" | "lo" => ModKind::Lo,
        "hi" | "h" | "high" => ModKind::Hi,
        other => return Err(format!("unknown relocation modifier `{other}'")),
    }))
}

/// Combines a chained `@a@b` suffix sequence into one modifier kind
/// (`@toc@l`, `@got@tprel`, `@tprel@ha`, ...), as GNU as does.
fn combine_mods(names: &[String]) -> Result<ModKind, String> {
    let ns: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
    Ok(match ns.as_slice() {
        ["ha"] => ModKind::Ha,
        ["l"] | ["lo"] => ModKind::Lo,
        ["h"] | ["hi"] => ModKind::Hi,
        ["toc"] => ModKind::Toc,
        ["toc", "l"] | ["toc", "lo"] => ModKind::TocLo,
        ["toc", "ha"] => ModKind::TocHa,
        ["got"] => ModKind::Got,
        ["got", "l"] | ["got", "lo"] => ModKind::GotLo,
        ["got", "ha"] => ModKind::GotHa,
        ["got", "tprel"] => ModKind::GotTprel,
        ["tprel"] => ModKind::Tprel,
        ["tprel", "l"] | ["tprel", "lo"] => ModKind::TprelLo,
        ["tprel", "ha"] => ModKind::TprelHa,
        ["dtprel"] => ModKind::Dtprel,
        ["dtprel", "l"] | ["dtprel", "lo"] => ModKind::DtprelLo,
        ["dtprel", "ha"] => ModKind::DtprelHa,
        other => return Err(format!("unknown relocation modifier sequence `@{}`", other.join("@"))),
    })
}

fn parse_operand(t: &mut GToks, lineno: usize, numlabels: &crate::gas::NumLabels) -> Result<Operand, String> {
    // `%ha(sym)`-style modifiers lex as register tokens.
    if let Some(GTok::Reg(name)) = t.peek().cloned()
        && matches!(t.g.get(t.pos + 1), Some(GTok::Punct("(")))
    {
        let kind = modifier(&name)?;
        t.bump();
        t.bump();
        let inner = collect_expr(t, lineno, numlabels, &mut false)?;
        if !t.eat_punct(")") {
            return Err("expected `)' after relocation modifier".into());
        }
        return Ok(Operand::Imm(Expr::Mod { kind: kind.expect("modifier"), inner: Box::new(inner) }));
    }
    // A bare register name that ends the operand.
    if let Some(GTok::Ident(name)) = t.peek()
        && let Some(n) = reg_number(name)
        && matches!(t.g.get(t.pos + 1), None | Some(GTok::Punct(",")))
    {
        t.bump();
        return Ok(Operand::Reg(n));
    }
    let mut saw_paren = false;
    let expr = collect_expr(t, lineno, numlabels, &mut saw_paren)?;
    if t.eat_punct("(") {
        // Memory operand: the parenthesised token is the base register.
        let base = parse_reg_token(t)?;
        if !t.eat_punct(")") {
            return Err("expected `)' after base register".into());
        }
        return Ok(Operand::Mem { base, disp: expr });
    }
    Ok(Operand::Imm(expr))
}

/// Whether the `(` at the cursor opens a memory operand:
/// `(reg)` or `(reg,` follows.
fn is_mem_paren(t: &GToks) -> bool {
    let reg_like = match t.g.get(t.pos + 1) {
        Some(GTok::Ident(name)) => reg_number(name).is_some(),
        Some(GTok::Reg(name)) => reg_number(name).is_some(),
        Some(GTok::Int(v)) => (0..=31).contains(v),
        _ => false,
    };
    reg_like && matches!(t.g.get(t.pos + 2), Some(GTok::Punct(")")) | Some(GTok::Punct(",")))
}

fn parse_reg_token(t: &mut GToks) -> Result<u8, String> {
    match t.bump().cloned() {
        Some(GTok::Ident(name)) => reg_number(&name).ok_or_else(|| format!("unknown register `{name}'")),
        Some(GTok::Reg(name)) => reg_number(&name).ok_or_else(|| format!("unknown register `%{name}'")),
        Some(GTok::Int(v)) if (0..=31).contains(&v) => Ok(v as u8),
        other => Err(format!("expected base register, got {other:?}")),
    }
}

/// Collects an expression up to `,`, `(` (memory) or `@mod`. A leading
/// `@mod` suffix wraps the expression in a relocation modifier.
fn collect_expr(t: &mut GToks, lineno: usize, numlabels: &crate::gas::NumLabels, _saw_paren: &mut bool) -> Result<Expr, String> {
    let mut toks = Vec::new();
    let mut at_names: Vec<String> = Vec::new();
    let mut depth = 0i32;
    while let Some(tok) = t.peek() {
        match tok {
            GTok::Punct(",") if depth == 0 => break,
            // `(reg)` / `(reg,...)` at depth 0 is a memory operand;
            // any other parenthesis is expression grouping.
            GTok::Punct("(") if depth == 0 && is_mem_paren(t) => break,
            GTok::Punct("(") => {
                depth += 1;
                toks.push(crate::parse::Tok::Punct("("));
                t.bump();
            }
            GTok::Punct(")") if depth == 0 => break,
            GTok::Punct(")") => {
                depth -= 1;
                toks.push(crate::parse::Tok::Punct(")"));
                t.bump();
            }
            GTok::Ident(name) if name.starts_with('@') => {
                // Chained relocation modifiers (`@toc@l`): record and
                // keep collecting, so `sym@toc@l+16` folds the
                // addend into the relocated expression.
                at_names.push(name[1..].to_string());
                t.bump();
            }
            GTok::Reg(name) => {
                // `%r3`-style register inside a displacement: treat a
                // known register name as its number token.
                match reg_number(name) {
                    Some(n) => {
                        toks.push(crate::parse::Tok::Int(n as i64));
                        t.bump();
                    }
                    None => break,
                }
            }
            GTok::Ident(name) if name == "." => {
                toks.push(crate::parse::Tok::Punct("$"));
                t.bump();
            }
            GTok::Ident(name) => {
                toks.push(crate::parse::Tok::Ident(name.clone()));
                t.bump();
            }
            GTok::Int(v) => {
                toks.push(crate::parse::Tok::Int(*v));
                t.bump();
            }
            GTok::NumRef(d, fwd) => {
                toks.push(crate::parse::Tok::Ident(numeric_ref_name(numlabels, lineno, *d, *fwd)?));
                t.bump();
            }
            GTok::Star => {
                toks.push(crate::parse::Tok::Punct("*"));
                t.bump();
            }
            GTok::Punct(p) => {
                toks.push(crate::parse::Tok::Punct(p));
                t.bump();
            }
            GTok::Imm => {
                t.bump();
            }
            GTok::BigInt(_) | GTok::Str(_) => break,
        }
    }
    let at_mod = if at_names.is_empty() { None } else { Some(combine_mods(&at_names)?) };
    let inner = if toks.is_empty() { Expr::Int(0) } else { eval_expr_toks(toks)? };
    Ok(match at_mod {
        Some(kind) => Expr::Mod { kind, inner: Box::new(inner) },
        None => inner,
    })
}

// ---------------------------------------------------------------------
// Encoding
// ---------------------------------------------------------------------

struct Enc {
    bytes: Vec<u8>,
    fixups: Vec<FixupReq>,
}

impl Enc {
    fn push(&mut self, word: u32) {
        self.bytes.extend_from_slice(&word.to_be_bytes());
    }
    fn fixup(&mut self, val: RValue, pcrel: bool, layout: FieldLayout) {
        self.fixups.push(FixupReq { at: 0, size: 4, val, pcrel, rel_base: 0, layout });
    }
}

/// D-form: opcode[31:26], RT[25:21], RA[20:16], imm16[15:0].
fn d_form(op: u32, rt: u8, ra: u8, imm16: u32) -> u32 {
    (op << 26) | ((rt as u32) << 21) | ((ra as u32) << 16) | (imm16 & 0xffff)
}

/// X-form: opcode 31, fields at 25:21 / 20:16 / 15:11, XO[10:1], Rc[0].
fn x_form(xo: u32, f21: u8, f16: u8, f11: u8, rc: bool) -> u32 {
    (31 << 26) | ((f21 as u32) << 21) | ((f16 as u32) << 16) | ((f11 as u32) << 11) | (xo << 1) | (rc as u32)
}

fn reg_of(op: &Operand, mn: &str) -> Result<u8, String> {
    match op {
        Operand::Reg(n) => Ok(*n),
        Operand::Imm(Expr::Int(n)) if (0..=31).contains(n) => Ok(*n as u8),
        _ => Err(err_op(mn)),
    }
}

fn imm_const(e: &Expr, ctx: &EvalCtx, mn: &str) -> Result<i64, String> {
    match e.eval(ctx)? {
        RValue::Const(c) => Ok(c),
        _ => Err(format!("`{mn}': immediate must be constant")),
    }
}

fn fits_s16(c: i64) -> bool {
    (-32768..=65535).contains(&c)
}

/// D-form imm16 field for `expr` (signed, unsigned or %-modified).
/// `ds` selects the DS-form displacement encoding/relocation.
fn d_imm(enc: &mut Enc, expr: &Expr, ctx: &EvalCtx, mn: &str, ds: bool) -> Result<u32, String> {
    let (kind, val) = expr.eval_mod(ctx)?;
    match val {
        RValue::Const(c) => {
            let field = match kind {
                Some(ModKind::Lo) | Some(ModKind::TocLo) | Some(ModKind::GotLo) | Some(ModKind::TprelLo) | Some(ModKind::DtprelLo) => c & 0xffff,
                Some(ModKind::Ha) | Some(ModKind::TocHa) | Some(ModKind::GotHa) | Some(ModKind::TprelHa) | Some(ModKind::DtprelHa) => (c.wrapping_add(0x8000) >> 16) & 0xffff,
                Some(ModKind::Hi) => (c >> 16) & 0xffff,
                Some(ModKind::Toc) | Some(ModKind::Got) | Some(ModKind::GotTprel) | Some(ModKind::Tprel) | Some(ModKind::Dtprel) => c & 0xffff,
                Some(other) => return Err(format!("`{mn}': relocation modifier {other:?} is not valid here")),
                None => {
                    if !fits_s16(c) {
                        return Err(format!("`{mn}': immediate {c} out of range"));
                    }
                    if ds && c & 3 != 0 {
                        return Err(format!("`{mn}': displacement {c} out of range for DS-form"));
                    }
                    c & 0xffff
                }
            };
            Ok(if ds { (field & 0xfffc) as u32 } else { field as u32 })
        }
        v => {
            // TOC/GOT/TLS kinds map to their own relocation types
            // (through the generic PpcImm16 layout); Ha forms have
            // no DS variant in GNU as.
            let toc_layout = match (kind, ds) {
                (Some(ModKind::Toc), true) => Some(FieldLayout::PpcImm16(R_PPC64_TOC16_DS.0)),
                (Some(ModKind::Toc), false) => Some(FieldLayout::PpcImm16(R_PPC64_TOC16.0)),
                (Some(ModKind::TocLo), true) => Some(FieldLayout::PpcImm16(R_PPC64_TOC16_LO_DS.0)),
                (Some(ModKind::TocLo), false) => Some(FieldLayout::PpcImm16(R_PPC64_TOC16_LO.0)),
                (Some(ModKind::TocHa), false) => Some(FieldLayout::PpcImm16(R_PPC64_TOC16_HA.0)),
                (Some(ModKind::Got), true) => Some(FieldLayout::PpcImm16(R_PPC64_GOT16_DS.0)),
                (Some(ModKind::Got), false) => Some(FieldLayout::PpcImm16(R_PPC64_GOT16.0)),
                (Some(ModKind::GotLo), true) => Some(FieldLayout::PpcImm16(R_PPC64_GOT16_LO_DS.0)),
                (Some(ModKind::GotLo), false) => Some(FieldLayout::PpcImm16(R_PPC64_GOT16_LO.0)),
                (Some(ModKind::GotHa), false) => Some(FieldLayout::PpcImm16(R_PPC64_GOT16_HA.0)),
                (Some(ModKind::GotTprel), _) => Some(FieldLayout::PpcImm16(R_PPC64_GOT_TPREL16_DS.0)),
                (Some(ModKind::Tprel), true) => Some(FieldLayout::PpcImm16(R_PPC64_TPREL16_DS.0)),
                (Some(ModKind::Tprel), false) => Some(FieldLayout::PpcImm16(R_PPC64_TPREL16.0)),
                (Some(ModKind::TprelLo), true) => Some(FieldLayout::PpcImm16(R_PPC64_TPREL16_LO_DS.0)),
                (Some(ModKind::TprelLo), false) => Some(FieldLayout::PpcImm16(R_PPC64_TPREL16_LO.0)),
                (Some(ModKind::TprelHa), false) => Some(FieldLayout::PpcImm16(R_PPC64_TPREL16_HA.0)),
                (Some(ModKind::Dtprel), true) => Some(FieldLayout::PpcImm16(R_PPC64_DTPREL16_DS.0)),
                (Some(ModKind::Dtprel), false) => Some(FieldLayout::PpcImm16(R_PPC64_DTPREL16.0)),
                (Some(ModKind::DtprelLo), true) => Some(FieldLayout::PpcImm16(R_PPC64_DTPREL16_LO_DS.0)),
                (Some(ModKind::DtprelLo), false) => Some(FieldLayout::PpcImm16(R_PPC64_DTPREL16_LO.0)),
                (Some(ModKind::DtprelHa), false) => Some(FieldLayout::PpcImm16(R_PPC64_DTPREL16_HA.0)),
                (Some(ModKind::Lo), true) => Some(FieldLayout::PpcImm16(R_PPC64_ADDR16_LO_DS.0)),
                _ => None,
            };
            if let Some(layout) = toc_layout {
                enc.fixup(v, false, layout);
                return Ok(0);
            }
            let layout = match (kind, ds) {
                (Some(ModKind::Lo), false) => FieldLayout::PpcAddr16Lo,
                (Some(ModKind::Ha), false) => FieldLayout::PpcAddr16Ha,
                (Some(ModKind::Hi), false) => FieldLayout::PpcAddr16Hi,
                (None, true) => FieldLayout::PpcAddr16Ds,
                (None, false) => FieldLayout::PpcAddr16,
                (Some(_), _) => return Err(format!("`{mn}': relocation modifier is not valid here")),
            };
            enc.fixup(v, false, layout);
            Ok(0)
        }
    }
}

/// Branch target field (REL24/REL14 layouts), `word` carries the rest.
fn branch_word(enc: &mut Enc, mut word: u32, expr: &Expr, ctx: &EvalCtx, mn: &str, bits: u32, layout: FieldLayout) {
    let _ = (bits, mn);
    match expr.eval(ctx) {
        Ok(RValue::Const(c)) => {
            let delta = c - ctx.cur_off;
            word |= (((delta >> 2) as u32) & if bits == 24 { 0xffffff } else { 0x3fff }) << 2;
            enc.push(word);
        }
        Ok(v) => {
            enc.fixup(v, true, layout);
            enc.push(word);
        }
        Err(_) => enc.push(word),
    }
}

/// MD-form rotate: SH[4:0] at [15:11] with SH[5] in the XO low bit,
/// MB[4:0] at [10:6] with MB[5] at bit 5, XO at [4:1], Rc at [0].
fn md_form(enc: &mut Enc, xo: u32, s: u8, d: u8, sh: u32, mb: u32, rc: bool) {
    let xo_eff = xo | ((sh >> 5) & 1);
    enc.push((30 << 26) | ((s as u32) << 21) | ((d as u32) << 16) | ((sh & 31) << 11) | (((mb & 31) as u32) << 6) | (((mb >> 5) & 1) << 5) | ((xo_eff as u32) << 1) | (rc as u32));
}

fn encode_one(enc: &mut Enc, insn: &Insn, ctx: &EvalCtx) -> Result<(), String> {
    let full = insn.mnemonic.as_str();
    let (mn, rc) = match full.strip_suffix('.') {
        Some(base) => (base, true),
        None => (full, false),
    };
    let ops = &insn.operands;

    // Pseudo / special mnemonics first.
    match mn {
        "nop" => {
            expect_ops(ops, 0, full)?;
            enc.push(0x6000_0000); // ori 0,0,0
            return Ok(());
        }
        "blr" | "blrl" | "bclr" | "bclrl" => {
            let lk = mn.ends_with('l');
            let (bo, bi) = match mn {
                "blr" | "blrl" => (20, 0),
                _ => {
                    expect_ops(ops, 2, full)?;
                    (imm_const(expr_of(&ops[0], full)?, ctx, full)? as u32, imm_const(expr_of(&ops[1], full)?, ctx, full)? as u32)
                }
            };
            enc.push((19 << 26) | (bo << 21) | (bi << 16) | (16 << 1) | (lk as u32));
            return Ok(());
        }
        "bctr" | "bctrl" => {
            expect_ops(ops, 0, full)?;
            enc.push((19 << 26) | (20 << 21) | (528 << 1) | ((mn == "bctrl") as u32));
            return Ok(());
        }
        "bcctr" | "bcctrl" => {
            expect_ops(ops, 2, full)?;
            let bo = imm_const(expr_of(&ops[0], full)?, ctx, full)? as u32;
            let bi = imm_const(expr_of(&ops[1], full)?, ctx, full)? as u32;
            enc.push((19 << 26) | (bo << 21) | (bi << 16) | (528 << 1) | (mn == "bcctrl") as u32);
            return Ok(());
        }
        "sync" | "hwsync" | "lwsync" => {
            // `sync n` / `lwsync`: the level rides at bits 23..21.
            let lvl: u32 = match (mn, ops.len()) {
                ("lwsync", 0) => 1,
                ("sync", 0) | ("hwsync", 0) => 0,
                ("sync", 1) => {
                    let n = imm_const(expr_of(&ops[0], full)?, ctx, full)?;
                    if !(0..=3).contains(&n) {
                        return Err(format!("`{full}': sync level {n} out of range"));
                    }
                    n as u32
                }
                _ => return Err(err_op(full)),
            };
            enc.push(0x7c00_04ac | (lvl << 21));
            return Ok(());
        }
        "eieio" => {
            expect_ops(ops, 0, full)?;
            enc.push(0x7c00_06ac);
            return Ok(());
        }
        "isync" => {
            expect_ops(ops, 0, full)?;
            enc.push(0x4c00_012c);
            return Ok(());
        }
        "mr" => {
            expect_ops(ops, 2, full)?;
            let d = reg_of(&ops[0], full)?;
            let s = reg_of(&ops[1], full)?;
            enc.push(x_form(444, s, d, s, rc)); // or RA,RS,RS
            return Ok(());
        }
        "not" => {
            expect_ops(ops, 2, full)?;
            let d = reg_of(&ops[0], full)?;
            let s = reg_of(&ops[1], full)?;
            enc.push(x_form(124, s, d, s, rc)); // nor RA,RS,RS
            return Ok(());
        }
        "neg" => {
            expect_ops(ops, 2, full)?;
            let d = reg_of(&ops[0], full)?;
            let s = reg_of(&ops[1], full)?;
            enc.push(x_form(104, d, s, 0, rc)); // neg: subf RT,RS,r0 form
            return Ok(());
        }
        "li" => {
            expect_ops(ops, 2, full)?;
            let rt = reg_of(&ops[0], full)?;
            let f = d_imm(enc, expr_of(&ops[1], full)?, ctx, full, false)?;
            enc.push(d_form(14, rt, 0, f));
            return Ok(());
        }
        "lis" => {
            expect_ops(ops, 2, full)?;
            let rt = reg_of(&ops[0], full)?;
            let f = d_imm(enc, expr_of(&ops[1], full)?, ctx, full, false)?;
            enc.push(d_form(15, rt, 0, f));
            return Ok(());
        }
        "la" => {
            expect_ops(ops, 2, full)?;
            let rt = reg_of(&ops[0], full)?;
            match &ops[1] {
                Operand::Mem { base, disp } => {
                    let f = d_imm(enc, disp, ctx, full, false)?;
                    enc.push(d_form(14, rt, *base, f));
                }
                _ => {
                    let f = d_imm(enc, expr_of(&ops[1], full)?, ctx, full, false)?;
                    enc.push(d_form(14, rt, 0, f));
                }
            }
            return Ok(());
        }
        "b" | "bl" | "ba" | "bla" => {
            expect_ops(ops, 1, full)?;
            let lk = mn == "bl" || mn == "bla";
            let aa = mn == "ba" || mn == "bla";
            let e = expr_of(&ops[0], full)?;
            branch_word(enc, (18 << 26) | ((aa as u32) << 1) | (lk as u32), e, ctx, full, 24, FieldLayout::PpcRel24);
            return Ok(());
        }
        "bc" | "bcl" => {
            expect_ops(ops, 3, full)?;
            let bo = imm_const(expr_of(&ops[0], full)?, ctx, full)? as u32;
            let bi = imm_const(expr_of(&ops[1], full)?, ctx, full)? as u32;
            let e = expr_of(&ops[2], full)?;
            branch_word(enc, (16 << 26) | (bo << 21) | (bi << 16) | ((mn == "bcl") as u32), e, ctx, full, 14, FieldLayout::PpcRel14);
            return Ok(());
        }
        "bt" | "bf" => {
            expect_ops(ops, 2, full)?;
            let bi = imm_const(expr_of(&ops[0], full)?, ctx, full)? as u32;
            let bo = if mn == "bt" { 4 } else { 0 };
            branch_word(enc, (16 << 26) | (bo << 21) | (bi << 16), expr_of(&ops[1], full)?, ctx, full, 14, FieldLayout::PpcRel14);
            return Ok(());
        }
        "beq" | "bne" | "blt" | "bge" | "bgt" | "ble" | "bso" | "bns" | "bun" | "bnu" | "bdnz" | "bdz" | "beql" | "bnel" | "bltl" | "bgel" | "bgtl" | "blel" | "bsol" | "bnsl" | "bunl" | "bnul" | "bdnzl" | "bdzl" => {
            // A trailing `l` is the branch-likely (LK) hint.
            let (base_mn, lk) = match mn.strip_suffix('l') {
                Some(b) if matches!(b, "beq" | "bne" | "blt" | "bge" | "bgt" | "ble" | "bso" | "bns" | "bun" | "bnu" | "bdnz" | "bdz") => (b, true),
                _ => (mn, false),
            };
            let (bo, bit) = match base_mn {
                "beq" => (12, 2),
                "bne" => (4, 2),
                "blt" => (12, 0),
                "bge" => (4, 0),
                "bgt" => (12, 1),
                "ble" => (4, 1),
                "bso" | "bnu" => (12, 3),
                "bns" | "bun" => (4, 3),
                "bdnz" => (16, 0),
                "bdz" => (18, 0),
                _ => unreachable!(),
            };
            let (cr, target) = match ops.len() {
                1 => (0, &ops[0]),
                2 => (reg_of(&ops[0], full)?, &ops[1]),
                _ => return Err(err_op(full)),
            };
            let bi = (cr as u32) * 4 + bit as u32;
            branch_word(enc, (16 << 26) | (bo << 21) | (bi << 16) | (lk as u32), expr_of(target, full)?, ctx, full, 14, FieldLayout::PpcRel14);
            return Ok(());
        }
        "mfcr" => {
            expect_ops(ops, 1, full)?;
            enc.push(x_form(19, reg_of(&ops[0], full)?, 0, 0, false));
            return Ok(());
        }
        "mcrf" => {
            expect_ops(ops, 2, full)?;
            let bfd = reg_of(&ops[0], full)? as u32;
            let bfs = reg_of(&ops[1], full)? as u32;
            enc.push((19 << 26) | (bfd << 23) | (bfs << 18));
            return Ok(());
        }
        "mfmsr" => {
            expect_ops(ops, 1, full)?;
            enc.push(x_form(83, reg_of(&ops[0], full)?, 0, 0, false));
            return Ok(());
        }
        "mtmsr" => {
            expect_ops(ops, 1, full)?;
            enc.push(x_form(146, reg_of(&ops[0], full)?, 0, 0, false));
            return Ok(());
        }
        "mtcr" => {
            expect_ops(ops, 1, full)?;
            enc.push((31 << 26) | ((reg_of(&ops[0], full)? as u32) << 21) | (0xffu32 << 12) | (144 << 1));
            return Ok(());
        }
        "mtcrf" => {
            expect_ops(ops, 2, full)?;
            let crm = imm_const(expr_of(&ops[0], full)?, ctx, full)?;
            let rs = reg_of(&ops[1], full)?;
            enc.push((31 << 26) | ((rs as u32) << 21) | (((crm as u32) & 0xff) << 12) | (144 << 1));
            return Ok(());
        }
        _ => {}
    }

    // SPR aliases and generic spr moves.
    // SPR field split: spr[4:0] at [20:16], spr[9:5] at [15:11].
    let spr_word = |r: u8, spr: u32, is_mt: bool| (31 << 26) | ((r as u32) << 21) | (((spr & 31) as u32) << 16) | ((((spr >> 5) & 31) as u32) << 11) | (((if is_mt { 467 } else { 339 }) as u32) << 1);
    if let Some(spr) = spr_alias(mn) {
        let is_mt = mn.starts_with("mt");
        expect_ops(ops, 1, full)?;
        let r = reg_of(&ops[0], full)?;
        enc.push(spr_word(r, spr, is_mt));
        return Ok(());
    }
    match mn {
        "mfspr" => {
            expect_ops(ops, 2, full)?;
            let r = reg_of(&ops[0], full)?;
            let spr = spr_num(expr_of(&ops[1], full)?, ctx, full)?;
            enc.push(spr_word(r, spr, false));
            return Ok(());
        }
        "mtspr" => {
            expect_ops(ops, 2, full)?;
            let spr = spr_num(expr_of(&ops[0], full)?, ctx, full)?;
            let r = reg_of(&ops[1], full)?;
            enc.push(spr_word(r, spr, true));
            return Ok(());
        }
        _ => {}
    }

    match mn {
        // ---- D-form arithmetic immediate ----
        "addi" | "addis" | "addic" | "mulli" | "subi" | "subis" => {
            expect_ops(ops, 3, full)?;
            let rt = reg_of(&ops[0], full)?;
            let ra = reg_of(&ops[1], full)?;
            let expr = expr_of(&ops[2], full)?;
            let op = match mn {
                "addi" | "subi" => 14,
                "addis" | "subis" => 15,
                "addic" => 13,
                _ => 7,
            };
            let f = if mn.starts_with("sub") {
                match expr.eval(ctx)? {
                    RValue::Const(c) => {
                        if !fits_s16(-c) {
                            return Err(format!("`{full}': immediate {} out of range", -c));
                        }
                        (-c & 0xffff) as u32
                    }
                    _ => return Err(format!("`{full}': symbolic immediate")),
                }
            } else {
                d_imm(enc, expr, ctx, full, false)?
            };
            enc.push(d_form(op, rt, ra, f));
        }
        "andi" | "andis" | "ori" | "oris" | "xori" | "xoris" => {
            expect_ops(ops, 3, full)?;
            let rt = reg_of(&ops[0], full)?;
            let ra = reg_of(&ops[1], full)?;
            let f = d_imm(enc, expr_of(&ops[2], full)?, ctx, full, false)?;
            let op = match mn {
                "andi" => 28,
                "andis" => 29,
                "ori" => 24,
                "oris" => 25,
                "xori" => 26,
                _ => 27,
            };
            // Logical immediates encode the source in the RT field
            // and the destination in the RA field.
            enc.push(d_form(op, ra, rt, f));
        }
        // ---- Compare immediate ----
        "cmpwi" | "cmpdi" | "cmplwi" | "cmpldi" => {
            let wide = mn.contains('d');
            let (cr, ra_op, imm_op) = match ops.len() {
                2 => (0, &ops[0], &ops[1]),
                3 => (reg_of(&ops[0], full)?, &ops[1], &ops[2]),
                _ => return Err(err_op(full)),
            };
            let ra = reg_of(ra_op, full)?;
            let f = d_imm(enc, expr_of(imm_op, full)?, ctx, full, false)?;
            let op = if mn.starts_with("cmpl") { 10 } else { 11 };
            enc.push((op << 26) | ((cr as u32) << 23) | ((wide as u32) << 21) | ((ra as u32) << 16) | f);
        }
        // ---- Compare register ----
        "cmpw" | "cmpd" | "cmplw" | "cmpld" | "cmp" | "cmpl" => {
            let wide = mn.ends_with('d');
            let logical = mn.starts_with("cmpl");
            let (cr, ra_op, rb_op) = match ops.len() {
                2 => (0, &ops[0], &ops[1]),
                3 => (reg_of(&ops[0], full)?, &ops[1], &ops[2]),
                _ => return Err(err_op(full)),
            };
            let ra = reg_of(ra_op, full)?;
            let rb = reg_of(rb_op, full)?;
            let xo = if logical { 32 } else { 0 };
            enc.push((31 << 26) | ((cr as u32) << 23) | ((wide as u32) << 21) | ((ra as u32) << 16) | ((rb as u32) << 11) | (xo << 1));
        }
        // ---- X-form arithmetic (dest in RT field) ----
        "add" | "subf" | "addc" | "subfc" | "adde" | "subfe" | "mullw" | "mulld" | "divw" | "divwu" | "divd" | "divdu" | "mulhw" | "mulhwu" | "mulhd" | "mulhdu" | "addco" | "addeo" | "subfco" | "subfeo" => {
            expect_ops(ops, 3, full)?;
            let d = reg_of(&ops[0], full)?;
            let a = reg_of(&ops[1], full)?;
            let b = reg_of(&ops[2], full)?;
            let xo = match mn {
                "add" => 266,
                "subf" => 40,
                "addc" => 10,
                "subfc" => 8,
                "adde" => 138,
                "subfe" => 136,
                "addco" => 10 | 512,
                "addeo" => 138 | 512,
                "subfco" => 8 | 512,
                "subfeo" => 136 | 512,
                "mullw" => 235,
                "mulld" => 233,
                "divw" => 491,
                "divwu" => 459,
                "divd" => 489,
                "divdu" => 457,
                "mulhw" => 75,
                "mulhwu" => 11,
                "mulhd" => 73,
                _ => 9,
            };
            enc.push(x_form(xo, d, a, b, rc));
        }
        "addze" | "addme" | "subfze" | "subfme" | "addzeo" | "addmeo" | "subfzeo" | "subfmeo" => {
            expect_ops(ops, 2, full)?;
            let d = reg_of(&ops[0], full)?;
            let a = reg_of(&ops[1], full)?;
            let xo = match mn {
                "addze" => 202,
                "addme" => 234,
                "subfze" => 200,
                "subfme" => 232,
                "addzeo" => 202 | 512,
                "addmeo" => 234 | 512,
                "subfzeo" => 200 | 512,
                _ => 232 | 512,
            };
            enc.push(x_form(xo, d, a, 0, rc));
        }
        // ---- X-form logic (dest in RA field) ----
        "and" | "or" | "xor" | "nand" | "nor" | "eqv" | "andc" | "orc" => {
            expect_ops(ops, 3, full)?;
            let d = reg_of(&ops[0], full)?;
            let s = reg_of(&ops[1], full)?;
            let b = reg_of(&ops[2], full)?;
            let xo = match mn {
                "and" => 28,
                "or" => 444,
                "xor" => 316,
                "nand" => 476,
                "nor" => 124,
                "eqv" => 284,
                "andc" => 60,
                _ => 412,
            };
            enc.push(x_form(xo, s, d, b, rc));
        }
        // ---- X-form shifts (dest in RA field) ----
        "slw" | "srw" | "sraw" | "sld" | "srd" | "srad" => {
            expect_ops(ops, 3, full)?;
            let d = reg_of(&ops[0], full)?;
            let s = reg_of(&ops[1], full)?;
            let b = reg_of(&ops[2], full)?;
            let xo = match mn {
                "slw" => 24,
                "srw" => 536,
                "sraw" => 792,
                "sld" => 27,
                "srd" => 539,
                _ => 794,
            };
            enc.push(x_form(xo, s, d, b, rc));
        }
        // ---- XS-form unary (dest in RA field) ----
        "extsb" | "extsh" | "extsw" | "cntlzw" | "cntlzd" | "popcntb" | "popcntd" => {
            expect_ops(ops, 2, full)?;
            let d = reg_of(&ops[0], full)?;
            let s = reg_of(&ops[1], full)?;
            let xo = match mn {
                "extsb" => 954,
                "extsh" => 922,
                "extsw" => 986,
                "cntlzw" => 26,
                "cntlzd" => 58,
                "popcntb" => 122,
                _ => 506,
            };
            enc.push(x_form(xo, s, d, 0, rc));
        }
        // ---- Rotate M-form ----
        "rlwinm" | "rlwimi" | "rlwnm" => {
            expect_ops(ops, 5, full)?;
            let d = reg_of(&ops[0], full)?;
            let s = reg_of(&ops[1], full)?;
            let sh = imm_const(expr_of(&ops[2], full)?, ctx, full)? as u32 & 31;
            let mb = imm_const(expr_of(&ops[3], full)?, ctx, full)? as u32 & 31;
            let me = imm_const(expr_of(&ops[4], full)?, ctx, full)? as u32 & 31;
            let op = match mn {
                "rlwinm" => 21,
                "rlwimi" => 20,
                _ => 23,
            };
            enc.push((op << 26) | ((s as u32) << 21) | ((d as u32) << 16) | (sh << 11) | (mb << 6) | (me << 1) | (rc as u32));
        }
        "slwi" | "srwi" | "clrlwi" | "clrrwi" | "rotlwi" | "rotrwi" => {
            expect_ops(ops, 3, full)?;
            let d = reg_of(&ops[0], full)?;
            let s = reg_of(&ops[1], full)?;
            let n = imm_const(expr_of(&ops[2], full)?, ctx, full)?;
            if !(0..32).contains(&n) {
                return Err(format!("`{full}': shift amount {n} out of range"));
            }
            let n = n as u32;
            let (sh, mb, me) = match mn {
                "slwi" => (n, 0, 31 - n),
                "srwi" => ((32 - n) & 31, n, 31),
                "clrlwi" => (0, n, 31),
                "clrrwi" => (0, 0, 31 - n),
                "rotlwi" => (n, 0, 31),
                _ => ((32 - n) & 31, 0, 31),
            };
            enc.push((21 << 26) | ((s as u32) << 21) | ((d as u32) << 16) | (sh << 11) | (mb << 6) | (me << 1) | (rc as u32));
        }
        "inslwi" => {
            expect_ops(ops, 4, full)?;
            let d = reg_of(&ops[0], full)?;
            let s = reg_of(&ops[1], full)?;
            let n = imm_const(expr_of(&ops[2], full)?, ctx, full)? as u32;
            let b = imm_const(expr_of(&ops[3], full)?, ctx, full)? as u32;
            let sh = (32 - b) & 31;
            let me = (b + n - 1) & 31;
            enc.push((20 << 26) | ((s as u32) << 21) | ((d as u32) << 16) | (sh << 11) | ((b & 31) << 6) | (me << 1) | (rc as u32));
        }
        // ---- Rotate MD-form (64-bit) ----
        "rldicl" | "rldicr" | "rldimi" | "rldcl" | "rldcr" => {
            expect_ops(ops, 4, full)?;
            let d = reg_of(&ops[0], full)?;
            let s = reg_of(&ops[1], full)?;
            let sh = imm_const(expr_of(&ops[2], full)?, ctx, full)? as u32 & 63;
            let mb = imm_const(expr_of(&ops[3], full)?, ctx, full)? as u32 & 63;
            let xo = match mn {
                "rldicl" => 0,
                "rldicr" => 2,
                "rldimi" => 6,
                "rldcl" => 8,
                _ => 9,
            };
            md_form(enc, xo, s, d, sh, mb, rc);
        }
        "sldi" | "srdi" | "clrldi" | "clrrdi" => {
            expect_ops(ops, 3, full)?;
            let d = reg_of(&ops[0], full)?;
            let s = reg_of(&ops[1], full)?;
            let n = imm_const(expr_of(&ops[2], full)?, ctx, full)?;
            if !(0..64).contains(&n) {
                return Err(format!("`{full}': shift amount {n} out of range"));
            }
            let n = n as u32;
            let (xo, sh, mb) = match mn {
                "sldi" => (2, n, 63 - n),
                "srdi" => (0, (64 - n) & 63, n),
                "clrldi" => (0, 0, n),
                _ => (2, 0, 63 - n),
            };
            // srdi's rotate amount is 64-n; keep its bit 5 for n=0
            // (sh=64 encodes as sh=0 with the XO bit clear).
            let sh = if mn == "srdi" && n == 0 { 64 } else { sh };
            md_form(enc, xo, s, d, sh, mb, rc);
        }
        "srawi" | "sradi" => {
            expect_ops(ops, 3, full)?;
            let d = reg_of(&ops[0], full)?;
            let s = reg_of(&ops[1], full)?;
            let sh = imm_const(expr_of(&ops[2], full)?, ctx, full)? as u32 & 31;
            let xo = if mn == "srawi" { 824 } else { 826 };
            enc.push(x_form(xo, s, d, sh as u8, rc));
        }
        // ---- Loads/stores, D-form ----
        "lbz" | "lbzu" | "lhz" | "lhzu" | "lha" | "lhau" | "lwz" | "lwzu" | "stb" | "stbu" | "sth" | "sthu" | "stw" | "stwu" | "lfs" | "lfsu" | "lfd" | "lfdu" | "stfs" | "stfsu" | "stfd" | "stfdu" => {
            expect_ops(ops, 2, full)?;
            let rt = reg_of(&ops[0], full)?;
            let Operand::Mem { base, disp } = &ops[1] else {
                return Err(err_op(full));
            };
            let op = match mn {
                "lbz" => 34,
                "lbzu" => 35,
                "lhz" => 40,
                "lhzu" => 41,
                "lha" => 42,
                "lhau" => 43,
                "lwz" => 32,
                "lwzu" => 33,
                "stb" => 38,
                "stbu" => 39,
                "sth" => 44,
                "sthu" => 45,
                "stw" => 36,
                "stwu" => 37,
                "lfs" => 48,
                "lfsu" => 49,
                "lfd" => 50,
                "lfdu" => 51,
                "stfs" => 52,
                "stfsu" => 53,
                "stfd" => 54,
                _ => 55,
            };
            let f = d_imm(enc, disp, ctx, full, false)?;
            enc.push(d_form(op, rt, *base, f));
        }
        // ---- Loads/stores, DS-form ----
        "ld" | "ldu" | "std" | "stdu" | "lwa" => {
            expect_ops(ops, 2, full)?;
            let rt = reg_of(&ops[0], full)?;
            let Operand::Mem { base, disp } = &ops[1] else {
                return Err(err_op(full));
            };
            let (op, sub) = match mn {
                "ld" => (58, 0),
                "ldu" => (58, 1),
                "std" => (62, 0),
                "stdu" => (62, 1),
                _ => (58, 2),
            };
            let f = d_imm(enc, disp, ctx, full, true)?;
            enc.push(d_form(op, rt, *base, (f | sub) & 0xffff));
        }
        // ---- Loads/stores, X-form (indexed) ----
        "lbzx" | "lbzux" | "lhzx" | "lhzux" | "lhax" | "lhaux" | "lwzx" | "lwzux" | "lwax" | "lwaux" | "ldx" | "ldux" | "stbx" | "stbux" | "sthx" | "sthux" | "stwx" | "stwux" | "stdx" | "stdux" | "lfsx" | "lfsux" | "lfdx" | "lfdux" | "stfsx" | "stfsux" | "stfdx" | "stfdux" | "lwarx" | "ldarx" | "stwcx" | "stdcx" => {
            expect_ops(ops, 3, full)?;
            let rt = reg_of(&ops[0], full)?;
            let ra = reg_of(&ops[1], full)?;
            let rb = reg_of(&ops[2], full)?;
            let xo = match mn {
                "lbzx" => 87,
                "lbzux" => 119,
                "lhzx" => 279,
                "lhzux" => 311,
                "lhax" => 343,
                "lhaux" => 375,
                "lwzx" => 23,
                "lwzux" => 55,
                "lwax" => 341,
                "lwaux" => 373,
                "ldx" => 21,
                "ldux" => 53,
                "stbx" => 215,
                "stbux" => 247,
                "sthx" => 407,
                "sthux" => 439,
                "stwx" => 151,
                "stwux" => 183,
                "stdx" => 149,
                "stdux" => 181,
                "lfsx" => 535,
                "lfsux" => 567,
                "lfdx" => 599,
                "lfdux" => 631,
                "stfsx" => 663,
                "stfsux" => 695,
                "stfdx" => 727,
                "stfdux" => 759,
                "lwarx" => 20,
                "ldarx" => 84,
                "stwcx" => 150,
                _ => 214,
            };
            enc.push(x_form(xo, rt, ra, rb, rc));
        }
        "dcbst" | "dcbf" => {
            expect_ops(ops, 2, full)?;
            let ra = reg_of(&ops[0], full)?;
            let rb = reg_of(&ops[1], full)?;
            let xo = if mn == "dcbst" { 54 } else { 86 };
            enc.push(x_form(xo, 0, ra, rb, false));
        }
        "dcbt" | "dcbtst" | "dcbz" => {
            expect_ops(ops, 2, full)?;
            let ra = reg_of(&ops[0], full)?;
            let rb = reg_of(&ops[1], full)?;
            let xo = match mn {
                "dcbt" => 278,
                "dcbtst" => 246,
                _ => 1014,
            };
            enc.push(x_form(xo, 0, ra, rb, false));
        }
        "trap" => {
            expect_ops(ops, 0, full)?;
            enc.push(0x7fe0_0008);
        }
        "tw" | "td" => {
            expect_ops(ops, 3, full)?;
            let to = reg_of(&ops[0], full)?;
            let ra = reg_of(&ops[1], full)?;
            let rb = reg_of(&ops[2], full)?;
            let xo = if mn == "tw" { 4 } else { 68 };
            enc.push(x_form(xo, to, ra, rb, false));
        }
        "twi" | "tdi" => {
            expect_ops(ops, 3, full)?;
            let to = reg_of(&ops[0], full)?;
            let ra = reg_of(&ops[1], full)?;
            let f = d_imm(enc, expr_of(&ops[2], full)?, ctx, full, false)?;
            let op = if mn == "twi" { 3 } else { 2 };
            enc.push(d_form(op, to, ra, f));
        }
        "sc" => {
            let lev = match ops.len() {
                0 => 0,
                1 => imm_const(expr_of(&ops[0], full)?, ctx, full)? as u32,
                _ => return Err(err_op(full)),
            };
            enc.push((17 << 26) | (lev << 5) | 2);
        }
        "rfid" => {
            expect_ops(ops, 0, full)?;
            enc.push(0x4c00_0024);
        }
        "lmw" | "stmw" => {
            expect_ops(ops, 2, full)?;
            let rt = reg_of(&ops[0], full)?;
            let Operand::Mem { base, disp } = &ops[1] else {
                return Err(err_op(full));
            };
            let f = d_imm(enc, disp, ctx, full, false)?;
            enc.push(d_form(if mn == "lmw" { 46 } else { 47 }, rt, *base, f));
        }
        // ---- CR logical (XL-form) ----
        "crand" | "cror" | "crxor" | "crnand" | "crnor" | "creqv" | "crandc" | "crorc" => {
            expect_ops(ops, 3, full)?;
            let bd = reg_of(&ops[0], full)?;
            let ba = reg_of(&ops[1], full)?;
            let bb = reg_of(&ops[2], full)?;
            let xo = match mn {
                "crand" => 257,
                "cror" => 449,
                "crxor" => 193,
                "crnand" => 225,
                "crnor" => 33,
                "creqv" => 289,
                "crandc" => 129,
                _ => 417,
            };
            enc.push((19 << 26) | ((bd as u32) << 21) | ((ba as u32) << 16) | ((bb as u32) << 11) | (xo << 1));
        }
        // ---- FP A-form, 3 operands ----
        "fadd" | "fsub" | "fdiv" | "fadds" | "fsubs" | "fdivs" => {
            expect_ops(ops, 3, full)?;
            let frt = reg_of(&ops[0], full)?;
            let fra = reg_of(&ops[1], full)?;
            let frb = reg_of(&ops[2], full)?;
            let single = mn.ends_with('s');
            let op = if single { 59 } else { 63 };
            let xo = match mn.trim_end_matches('s') {
                "fadd" => 21,
                "fsub" => 20,
                _ => 18,
            };
            enc.push((op << 26) | ((frt as u32) << 21) | ((fra as u32) << 16) | ((frb as u32) << 11) | (xo << 1) | (rc as u32));
        }
        "fmul" | "fmuls" => {
            expect_ops(ops, 3, full)?;
            let frt = reg_of(&ops[0], full)?;
            let fra = reg_of(&ops[1], full)?;
            let frb = reg_of(&ops[2], full)?;
            let op = if mn == "fmuls" { 59 } else { 63 };
            enc.push((op << 26) | ((frt as u32) << 21) | ((fra as u32) << 16) | ((frb as u32) << 6) | (25 << 1) | (rc as u32));
        }
        // ---- FP A-form, 4 operands ----
        "fmadd" | "fmsub" | "fnmadd" | "fnmsub" | "fmadds" | "fmsubs" | "fnmadds" | "fnmsubs" => {
            expect_ops(ops, 4, full)?;
            let frt = reg_of(&ops[0], full)?;
            let fra = reg_of(&ops[1], full)?;
            let frb = reg_of(&ops[2], full)?;
            let frc = reg_of(&ops[3], full)?;
            let single = mn.ends_with('s');
            let op = if single { 59 } else { 63 };
            let base = mn.trim_end_matches('s');
            let xo = match base {
                "fmadd" => 29,
                "fmsub" => 28,
                "fnmadd" => 31,
                _ => 30,
            };
            enc.push((op << 26) | ((frt as u32) << 21) | ((fra as u32) << 16) | ((frc as u32) << 11) | ((frb as u32) << 6) | (xo << 1) | (rc as u32));
        }
        // ---- FP B-form, 2 operands ----
        "fmr" | "fabs" | "fneg" | "frsp" | "fres" | "frsqrte" | "frsqrtes" | "fctiwz" | "fcfid" | "mffs" => {
            let (frt, frb) = match mn {
                "mffs" => {
                    expect_ops(ops, 1, full)?;
                    (reg_of(&ops[0], full)?, 0)
                }
                _ => {
                    expect_ops(ops, 2, full)?;
                    (reg_of(&ops[0], full)?, reg_of(&ops[1], full)?)
                }
            };
            let (op, xo) = match mn {
                "fmr" => (63, 72),
                "fabs" => (63, 264),
                "fneg" => (63, 40),
                "frsp" => (63, 12),
                "fres" => (59, 24),
                "frsqrte" => (63, 26),
                "frsqrtes" => (59, 26),
                "fctiwz" => (63, 15),
                "fcfid" => (63, 846),
                _ => (63, 583),
            };
            enc.push((op << 26) | ((frt as u32) << 21) | ((frb as u32) << 11) | ((xo as u32) << 1) | (rc as u32));
        }
        "fsel" => {
            expect_ops(ops, 4, full)?;
            let frt = reg_of(&ops[0], full)?;
            let fra = reg_of(&ops[1], full)?;
            let frb = reg_of(&ops[2], full)?;
            let frc = reg_of(&ops[3], full)?;
            enc.push((63 << 26) | ((frt as u32) << 21) | ((fra as u32) << 16) | ((frc as u32) << 11) | ((frb as u32) << 6) | (23 << 1) | (rc as u32));
        }
        "fcmpu" | "fcmpo" => {
            let (bf, fra_op, frb_op) = match ops.len() {
                2 => (0, &ops[0], &ops[1]),
                3 => (reg_of(&ops[0], full)?, &ops[1], &ops[2]),
                _ => return Err(err_op(full)),
            };
            let fra = reg_of(fra_op, full)?;
            let frb = reg_of(frb_op, full)?;
            let xo = if mn == "fcmpo" { 32 } else { 0 };
            enc.push((63 << 26) | ((bf as u32) << 23) | ((fra as u32) << 16) | ((frb as u32) << 11) | (xo << 1));
        }
        _ => return Err(format!("unknown or unsupported instruction `{full}'")),
    }
    Ok(())
}

fn expr_of<'a>(op: &'a Operand, mn: &str) -> Result<&'a Expr, String> {
    match op {
        Operand::Imm(e) => Ok(e),
        Operand::Reg(n) => Err(format!("`{mn}': register {n} where an immediate was expected")),
        Operand::Mem { .. } => Err(err_op(mn)),
    }
}

/// SPR numbers for the mfspr/mtspr aliases (`lr`, `ctr`, `xer`).
fn spr_alias(mn: &str) -> Option<u32> {
    Some(match mn {
        "mflr" | "mtlr" => 8,
        "mfctr" | "mtctr" => 9,
        "mfxer" | "mtxer" => 1,
        _ => return None,
    })
}

fn spr_num(e: &Expr, ctx: &EvalCtx, mn: &str) -> Result<u32, String> {
    if let Expr::Sym(name) = e {
        return Ok(match name.to_ascii_lowercase().as_str() {
            "lr" => 8,
            "ctr" => 9,
            "xer" => 1,
            "srr0" => 26,
            "srr1" => 27,
            "msr" => return Err(format!("`{mn}': use mfmsr/mtmsr for the machine state register")),
            "tcr" => 340,
            "tbst" => 268,
            _ => return Err(format!("`{mn}': unknown spr `{name}'")),
        });
    }
    Ok(imm_const(e, ctx, mn)? as u32)
}

pub struct Ppc64Backend;

impl Backend for Ppc64Backend {
    fn encode(&self, insn: &crate::arch::Insn, ctx: &EvalCtx, _relax_state: u8) -> Result<Encoded, String> {
        let crate::arch::Insn::Ppc64(p) = insn else {
            return Err("not a PowerPC64 instruction".into());
        };
        let mut enc = Enc { bytes: Vec::new(), fixups: Vec::new() };
        encode_one(&mut enc, p, ctx)?;
        Ok(Encoded { bytes: enc.bytes, fixups: enc.fixups })
    }

    fn finalize_all(&self, sections: &mut [Section], symbols: &mut Vec<Symbol>, fixups: Vec<Fixup>, relocs: &mut Vec<Reloc>) -> Result<(), Vec<String>> {
        let sect_names: Vec<String> = sections.iter().map(|s| s.name.clone()).collect();
        let mut errors = Vec::new();
        for f in &fixups {
            if let Err(msgs) = finalize_fixup(&mut sections[f.section].data, f, symbols, relocs, &sect_names) {
                errors.extend(msgs);
            }
        }
        if errors.is_empty() { Ok(()) } else { Err(errors) }
    }

    fn relax_step(&self, _fixup: &Fixup, _delta: i64, _state: u8) -> Option<u8> {
        None
    }

    fn object_arch(&self) -> Architecture {
        Architecture::PowerPc64
    }

    fn endianness(&self) -> Endianness {
        Endianness::Big
    }

    fn e_flags(&self) -> Option<u32> {
        Some(1) // EF_PPC64_ABI: ELFv1 function descriptors.
    }

    fn text_fill(&self) -> &'static [u8] {
        &[0x60, 0x00, 0x00, 0x00]
    }
}

pub struct Ppc64Ps3Backend;

impl Backend for Ppc64Ps3Backend {
    fn encode(&self, insn: &crate::arch::Insn, ctx: &EvalCtx, relax_state: u8) -> Result<Encoded, String> {
        Ppc64Backend.encode(insn, ctx, relax_state)
    }

    fn finalize_all(&self, sections: &mut [Section], symbols: &mut Vec<Symbol>, fixups: Vec<Fixup>, relocs: &mut Vec<Reloc>) -> Result<(), Vec<String>> {
        Ppc64Backend.finalize_all(sections, symbols, fixups, relocs)
    }

    fn relax_step(&self, fixup: &Fixup, delta: i64, state: u8) -> Option<u8> {
        Ppc64Backend.relax_step(fixup, delta, state)
    }

    fn object_arch(&self) -> Architecture {
        Architecture::PowerPc64
    }

    fn endianness(&self) -> Endianness {
        Endianness::Big
    }

    fn e_flags(&self) -> Option<u32> {
        Some(0x0100_0000) // Sony ppu-lv2 objects.
    }

    fn osabi(&self) -> object::elf::OsAbi {
        object::elf::OsAbi(0x66) // ELFOSABI_CELL_LV2.
    }

    fn text_fill(&self) -> &'static [u8] {
        &[0x60, 0x00, 0x00, 0x00]
    }
}

// ---------------------------------------------------------------------
// Finalization
// ---------------------------------------------------------------------

fn finalize_fixup(data: &mut [u8], f: &Fixup, symbols: &[Symbol], relocs: &mut Vec<Reloc>, sect_names: &[String]) -> Result<(), Vec<String>> {
    match f.layout {
        FieldLayout::Flat => match &f.val {
            RValue::Const(_) => Ok(()),
            v => {
                // `- .` forms are PC-relative (REL32 and friends);
                // plain symbol fields are absolute.
                let rel_diff = matches!(v, RValue::RelDiff { .. } | RValue::RelDiffExtern { .. });
                let r_type = match (rel_diff, f.size) {
                    (true, 2) => R_PPC64_REL16.0,
                    (true, 4) => R_PPC64_REL32.0,
                    (true, 8) => R_PPC64_REL64.0,
                    (false, 2) => R_PPC64_ADDR16.0,
                    (false, 4) => R_PPC64_ADDR32.0,
                    (false, 8) => R_PPC64_ADDR64.0,
                    _ => return Err(vec!["unsupported data relocation size".into()]),
                };
                push_reloc(relocs, f, v, symbols, false, r_type, sect_names);
                Ok(())
            }
        },
        FieldLayout::PpcRel24 | FieldLayout::PpcRel14 => {
            let bits = if f.layout == FieldLayout::PpcRel24 { 24 } else { 14 };
            match &f.val {
                RValue::Const(_) => Ok(()),
                v => {
                    // Same-section local targets resolve in place.
                    if let RValue::SectVal { sect, off, sym } = v
                        && *sect == f.section
                        && sym.map_or(true, |si| !(symbols[si].global || symbols[si].extern_))
                    {
                        let delta = *off - f.pcrel_base();
                        if delta & 3 != 0 || !fits_signed(delta >> 2, bits) {
                            return Err(vec![format!("branch displacement {delta} out of range")]);
                        }
                        let mask = if bits == 24 { 0x00ff_ffff } else { 0x3fff };
                        patch_bits(data, f.offset, mask << 2, ((delta >> 2) as u32 & mask) << 2);
                        return Ok(());
                    }
                    let r_type = if bits == 24 { R_PPC64_REL24.0 } else { R_PPC64_REL14.0 };
                    push_reloc(relocs, f, v, symbols, true, r_type, sect_names);
                    Ok(())
                }
            }
        }
        FieldLayout::PpcAddr16 => addr16_finalize(data, f, symbols, relocs, R_PPC64_ADDR16.0, sect_names),
        FieldLayout::PpcAddr16Lo => addr16_finalize(data, f, symbols, relocs, R_PPC64_ADDR16_LO.0, sect_names),
        FieldLayout::PpcAddr16Ha => addr16_finalize(data, f, symbols, relocs, R_PPC64_ADDR16_HA.0, sect_names),
        FieldLayout::PpcAddr16Hi => addr16_finalize(data, f, symbols, relocs, R_PPC64_ADDR16_HI.0, sect_names),
        FieldLayout::PpcAddr16Ds => addr16_finalize(data, f, symbols, relocs, R_PPC64_ADDR16_DS.0, sect_names),
        FieldLayout::PpcImm16(r_type) => addr16_finalize(data, f, symbols, relocs, r_type, sect_names),
        _ => Err(vec!["internal error: unexpected fixup layout".into()]),
    }
}

fn addr16_finalize(_data: &mut [u8], f: &Fixup, symbols: &[Symbol], relocs: &mut Vec<Reloc>, r_type: u32, sect_names: &[String]) -> Result<(), Vec<String>> {
    match &f.val {
        RValue::Const(_) => Ok(()),
        v => {
            // PPC16 relocations point at the low-halfword field
            // (instruction offset + 2), not the instruction start.
            push_reloc_at(relocs, f, v, symbols, false, r_type, f.offset + 2, sect_names);
            Ok(())
        }
    }
}

fn patch_bits(data: &mut [u8], off: i64, mask: u32, val: u32) {
    let pos = off as usize;
    let w = u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap());
    let w = (w & !mask) | (val & mask);
    data[pos..pos + 4].copy_from_slice(&w.to_be_bytes());
}

/// Relocation target/addend the way GNU as (and llvm-mc) emit them.
/// Branch fields against a defined global carry the section-relative
/// target offset as addend; absolute fields carry the addend past
/// the symbol.
fn push_reloc(relocs: &mut Vec<Reloc>, f: &Fixup, val: &RValue, symbols: &[Symbol], branch: bool, r_type: u32, sect_names: &[String]) {
    push_reloc_at(relocs, f, val, symbols, branch, r_type, f.offset, sect_names)
}

fn push_reloc_at(relocs: &mut Vec<Reloc>, f: &Fixup, val: &RValue, symbols: &[Symbol], branch: bool, r_type: u32, offset: i64, sect_names: &[String]) {
    let (target, addend) = match val {
        RValue::ExternRef { sym, off } => (Target::Symbol(*sym), *off),
        RValue::SectVal { sect, off, sym } => match sym {
            Some(si) if symbols[*si].global || symbols[*si].extern_ => {
                let _ = branch;
                (Target::Symbol(*si), *off - symbols[*si].value)
            }
            _ => (Target::Section(*sect), *off),
        },
        RValue::RelDiff { sect, off, sym } => match sym {
            Some(si) if symbols[*si].global || symbols[*si].extern_ => (Target::Symbol(*si), *off - symbols[*si].value),
            _ => (Target::Section(*sect), *off),
        },
        RValue::RelDiffExtern { sym, off } => (Target::Symbol(*sym), *off),
        RValue::Const(_) => return,
    };
    // A bare section name in an expression (`.text@l`) refers to
    // the section itself, not an auto-externed symbol of that name.
    let (target, addend) = match target {
        Target::Symbol(si) if symbols[si].extern_ && !symbols[si].defined => match sect_names.iter().position(|n| *n == symbols[si].name) {
            Some(si_sect) => (Target::Section(si_sect), addend),
            None => (target, addend),
        },
        _ => (target, addend),
    };
    relocs.push(Reloc {
        section: f.section,
        offset,
        size: f.size,
        pcrel: f.pcrel,
        addend,
        target,
        r_type,
        elf_type: 0,
    });
}
