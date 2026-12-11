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
#[cfg(feature = "text-asm")]
use crate::gas::GTok;
#[cfg(feature = "text-asm")]
use crate::gas::cursor::{GToks, eval_expr_toks, numeric_ref_name};
use object::elf::{
    R_PPC64_ADDR16, R_PPC64_ADDR16_DS, R_PPC64_ADDR16_HA, R_PPC64_ADDR16_HI, R_PPC64_ADDR16_LO, R_PPC64_ADDR16_LO_DS, R_PPC64_ADDR32, R_PPC64_ADDR64, R_PPC64_DTPREL16,
    R_PPC64_DTPREL16_DS, R_PPC64_DTPREL16_HA, R_PPC64_DTPREL16_LO, R_PPC64_DTPREL16_LO_DS, R_PPC64_GOT_TPREL16_DS, R_PPC64_GOT16, R_PPC64_GOT16_DS, R_PPC64_GOT16_HA,
    R_PPC64_GOT16_LO, R_PPC64_GOT16_LO_DS, R_PPC64_REL14, R_PPC64_REL16, R_PPC64_REL24, R_PPC64_REL32, R_PPC64_REL64, R_PPC64_TOC16, R_PPC64_TOC16_DS, R_PPC64_TOC16_HA,
    R_PPC64_TOC16_LO, R_PPC64_TOC16_LO_DS, R_PPC64_TPREL16, R_PPC64_TPREL16_DS, R_PPC64_TPREL16_HA, R_PPC64_TPREL16_LO, R_PPC64_TPREL16_LO_DS,
};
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
    Mem {
        base: u8,
        disp: Expr,
    },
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
    if let Some(rest) = lower.strip_prefix("vs")
        && !rest.is_empty()
        && rest.bytes().all(|b| b.is_ascii_digit())
        && let Ok(n) = rest.parse::<u8>()
        && n < 64
    {
        return Some(n);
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

#[cfg(feature = "text-asm")]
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
            // GAS tolerates a trailing comma (`vmr 24,9,`).
            if t.pos >= t.g.len() {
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

#[cfg(feature = "text-asm")]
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
#[cfg(feature = "text-asm")]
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

#[cfg(feature = "text-asm")]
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
        return Ok(Operand::Imm(Expr::Mod {
            kind: kind.expect("modifier"),
            inner: Box::new(inner),
        }));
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
#[cfg(feature = "text-asm")]
fn is_mem_paren(t: &GToks) -> bool {
    let reg_like = match t.g.get(t.pos + 1) {
        Some(GTok::Ident(name)) => reg_number(name).is_some(),
        Some(GTok::Reg(name)) => reg_number(name).is_some(),
        Some(GTok::Int(v)) => (0..=31).contains(v),
        _ => false,
    };
    reg_like && matches!(t.g.get(t.pos + 2), Some(GTok::Punct(")")) | Some(GTok::Punct(",")))
}

#[cfg(feature = "text-asm")]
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
#[cfg(feature = "text-asm")]
fn collect_expr(t: &mut GToks, lineno: usize, numlabels: &crate::gas::NumLabels, _saw_paren: &mut bool) -> Result<Expr, String> {
    let mut toks = Vec::new();
    let mut at_names: Vec<String> = Vec::new();
    let mut depth = 0i32;
    while let Some(tok) = t.peek() {
        match tok {
            GTok::Punct(",") if depth == 0 => break,
            GTok::Float(_) | GTok::FloatBits(..) => break,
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
        self.fixups.push(FixupReq {
            at: 0,
            size: 4,
            val,
            pcrel,
            field_kind: 0,
            rel32s: false,
            rel_base: 0,
            layout,
        });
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
    enc.push((30 << 26) | ((s as u32) << 21) | ((d as u32) << 16) | ((sh & 31) << 11) | ((mb & 31) << 6) | (((mb >> 5) & 1) << 5) | (xo_eff << 1) | (rc as u32));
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
        "beq" | "bne" | "blt" | "bge" | "bgt" | "ble" | "bso" | "bns" | "bun" | "bnu" | "bdnz" | "bdz" | "beql" | "bnel" | "bltl" | "bgel" | "bgtl" | "blel" | "bsol" | "bnsl"
        | "bunl" | "bnul" | "bdnzl" | "bdzl" => {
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
            branch_word(
                enc,
                (16 << 26) | (bo << 21) | (bi << 16) | (lk as u32),
                expr_of(target, full)?,
                ctx,
                full,
                14,
                FieldLayout::PpcRel14,
            );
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
    let spr_word =
        |r: u8, spr: u32, is_mt: bool| (31 << 26) | ((r as u32) << 21) | ((spr & 31) << 16) | (((spr >> 5) & 31) << 11) | (((if is_mt { 467 } else { 339 }) as u32) << 1);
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
        "add" | "subf" | "addc" | "subfc" | "adde" | "subfe" | "mullw" | "mulld" | "divw" | "divwu" | "divd" | "divdu" | "mulhw" | "mulhwu" | "mulhd" | "mulhdu" | "addco"
        | "addeo" | "subfco" | "subfeo" => {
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
        "lbz" | "lbzu" | "lhz" | "lhzu" | "lha" | "lhau" | "lwz" | "lwzu" | "stb" | "stbu" | "sth" | "sthu" | "stw" | "stwu" | "lfs" | "lfsu" | "lfd" | "lfdu" | "stfs"
        | "stfsu" | "stfd" | "stfdu" => {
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
        "lbzx" | "lbzux" | "lhzx" | "lhzux" | "lhax" | "lhaux" | "lwzx" | "lwzux" | "lwax" | "lwaux" | "ldx" | "ldux" | "stbx" | "stbux" | "sthx" | "sthux" | "stwx" | "stwux"
        | "stdx" | "stdux" | "lfsx" | "lfsux" | "lfdx" | "lfdux" | "stfsx" | "stfsux" | "stfdx" | "stfdux" | "lwarx" | "ldarx" | "stwcx" | "stdcx" => {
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
        // ---- VMX stream ops / VSX D-form scalar loads (manual) ----
        "dst" | "dstt" | "dstst" | "dststt" => {
            expect_ops(ops, 3, full)?;
            let ra = reg_of(&ops[0], full)?;
            let rb = reg_of(&ops[1], full)?;
            let strm = reg_of(&ops[2], full)?;
            let (xo, a) = match mn {
                "dst" => (342, 0),
                "dstt" => (342, 1),
                "dstst" => (374, 0),
                _ => (374, 1),
            };
            enc.push(x_form(xo, strm, ra, rb, false) | (a << 25));
        }
        "dss" => {
            expect_ops(ops, 1, full)?;
            enc.push(x_form(822, reg_of(&ops[0], full)?, 0, 0, false));
        }
        "dssall" => {
            expect_ops(ops, 0, full)?;
            enc.push(x_form(822, 0, 0, 0, false) | (1 << 25));
        }
        "lxsd" | "lxssp" | "stxsd" | "stxssp" => {
            expect_ops(ops, 2, full)?;
            let rt = reg5(&ops[0], full)? as u8;
            let Operand::Mem { base, disp } = &ops[1] else {
                return Err(err_op(full));
            };
            let (op, sub) = match mn {
                "lxsd" => (57, 2),
                "lxssp" => (57, 3),
                "stxsd" => (61, 2),
                _ => (61, 3),
            };
            let f = d_imm(enc, disp, ctx, full, true)?;
            enc.push(d_form(op, rt, *base, (f | sub) & 0xffff));
        }
        "lxv" | "stxv" => {
            expect_ops(ops, 2, full)?;
            let v = reg6(&ops[0], full)?;
            let Operand::Mem { base, disp } = &ops[1] else {
                return Err(err_op(full));
            };
            let c = imm_const(disp, ctx, full)?;
            if c % 16 != 0 || !(-2048..=2032).contains(&c) {
                return Err(format!("`{full}': displacement {c} out of range for DQ-form"));
            }
            let xop = if mn == "lxv" { 1 } else { 5 };
            let word = (61 << 26) | ((v & 31) << 21) | ((v & 32) >> 2) | ((*base as u32) << 16) | ((((c >> 4) as u32) & 0xfff) << 4) | xop;
            enc.push(word);
        }
        "lxvp" | "stxvp" => {
            // DQXP-form paired load/store (Power10 VSX-32B): DQ
            // displacement at [15:4], XOP at [2:0].
            expect_ops(ops, 2, full)?;
            let v = reg6(&ops[0], full)?;
            let Operand::Mem { base, disp } = &ops[1] else {
                return Err(err_op(full));
            };
            let c = imm_const(disp, ctx, full)?;
            if c % 16 != 0 || !(-32768..=32752).contains(&c) {
                return Err(format!("`{full}': displacement {c} out of range for DQ-form"));
            }
            let xop = if mn == "lxvp" { 0 } else { 1 };
            let word = (6 << 26) | ((v & 30) << 21) | ((v & 32) << 16) | ((*base as u32) << 16) | ((((c >> 4) as u32) & 0xfff) << 4) | xop;
            enc.push(word);
        }
        "xsrqpi" | "xsrqpix" | "xsrqpxp" => {
            expect_ops(ops, 4, full)?;
            let r = imm_const(expr_of(&ops[0], full)?, ctx, full)? as u32 & 1;
            let vd = reg6(&ops[1], full)?;
            let vb = reg6(&ops[2], full)?;
            let rmc = imm_const(expr_of(&ops[3], full)?, ctx, full)? as u32 & 3;
            let (xop, rcbit) = match mn {
                "xsrqpi" => (5, 0),
                "xsrqpix" => (5, 1),
                _ => (37, 0),
            };
            let word = (63 << 26) | (xop << 1) | rcbit | (r << 16) | (vd << 21) | (vb << 11) | (rmc << 9);
            enc.push(word);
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
        _ => match encode_vec(enc, mn, rc, ops, ctx, full) {
            Some(r) => r?,
            None => return Err(format!("unknown or unsupported instruction `{full}'")),
        },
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
        "mfvrsave" | "mtvrsave" => 256,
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
        let mut enc = Enc {
            bytes: Vec::new(),
            fixups: Vec::new(),
        };
        encode_one(&mut enc, p, ctx)?;
        Ok(Encoded {
            bytes: enc.bytes,
            fixups: enc.fixups,
        })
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
// VMX/VSX table (generated from binutils 2.47 opcodes/ppc-opc.c
// VMX/VSX entries; verified differentially against GNU as).
// Each entry: base word (opcode + XO bits, Rc cleared), Rc bit
// position for `.`-suffixed forms, and the operand field list.
// ---------------------------------------------------------------------

#[derive(Clone, Copy)]
enum VField {
    R21,
    R16,
    R11,
    R6,
    Xt6,
    Xs6,
    S16,
    S11,
    S6,
    P21,
    Vab,
    Sab,
    Bf,
    Imm5,
    Imm4,
    Imm7,
    Imm3,
    Imm2,
    Imm8,
    Imm11,
    Dm,
    Dcmxs,
    Dmex,
    Ps,
    Shb,
    St19,
}

#[derive(Clone, Copy, PartialEq)]
enum RcBit {
    None,
    Bit0,
    Bit10,
}

fn reg5(op: &Operand, mn: &str) -> Result<u32, String> {
    match op {
        Operand::Reg(n) if *n < 32 => Ok(*n as u32),
        Operand::Imm(Expr::Int(n)) if (0..32).contains(n) => Ok(*n as u32),
        _ => Err(err_op(mn)),
    }
}

fn reg6(op: &Operand, mn: &str) -> Result<u32, String> {
    match op {
        Operand::Reg(n) => Ok(*n as u32),
        Operand::Imm(Expr::Int(n)) if (0..64).contains(n) => Ok(*n as u32),
        _ => Err(err_op(mn)),
    }
}

fn vec_field(f: VField, op: &Operand, ctx: &EvalCtx, mn: &str) -> Result<u32, String> {
    Ok(match f {
        VField::R21 => reg5(op, mn)? << 21,
        VField::R16 => reg5(op, mn)? << 16,
        VField::R11 => reg5(op, mn)? << 11,
        VField::R6 => reg5(op, mn)? << 6,
        // XT6: bit 5 lands at word bit 0 (insert_xt6).
        VField::Xt6 => {
            let v = reg6(op, mn)?;
            ((v & 31) << 21) | ((v & 32) >> 5)
        }
        // XS6 shares XT6's split (insert_xt6): bit 5 at word bit 0.
        VField::Xs6 => {
            let v = reg6(op, mn)?;
            ((v & 31) << 21) | ((v & 32) >> 5)
        }
        VField::S16 => {
            let v = reg6(op, mn)?;
            ((v & 31) << 16) | ((v & 32) >> 3)
        }
        VField::S11 => {
            let v = reg6(op, mn)?;
            ((v & 31) << 11) | ((v & 32) >> 4)
        }
        VField::S6 => {
            let v = reg6(op, mn)?;
            ((v & 31) << 6) | ((v & 32) >> 2)
        }
        VField::P21 => {
            let v = reg6(op, mn)?;
            ((v & 30) << 21) | ((v & 32) << 16)
        }
        VField::Vab => {
            let v = reg5(op, mn)?;
            (v << 16) | (v << 11)
        }
        VField::Sab => {
            let v = reg6(op, mn)?;
            (((v & 31) << 16) | ((v & 32) >> 3)) | (((v & 31) << 11) | ((v & 32) >> 4))
        }
        VField::Bf => {
            let v = match op {
                Operand::Reg(n) if *n < 8 => *n as u32,
                Operand::Imm(Expr::Int(n)) if (0..8).contains(n) => *n as u32,
                _ => return Err(err_op(mn)),
            };
            v << 23
        }
        VField::Imm5 => ((imm_const(expr_of(op, mn)?, ctx, mn)? as u32) & 31) << 16,
        VField::Imm4 => ((imm_const(expr_of(op, mn)?, ctx, mn)? as u32) & 15) << 16,
        VField::Imm3 => ((imm_const(expr_of(op, mn)?, ctx, mn)? as u32) & 7) << 16,
        VField::Imm2 => ((imm_const(expr_of(op, mn)?, ctx, mn)? as u32) & 3) << 16,
        VField::Imm7 => ((imm_const(expr_of(op, mn)?, ctx, mn)? as u32) & 127) << 16,
        // DCMXS split: low 5 bits at [20:16], bit 5 at 2, bit 6 at 6.
        VField::Dcmxs => {
            let v = imm_const(expr_of(op, mn)?, ctx, mn)? as u32;
            ((v & 31) << 16) | ((v & 32) >> 3) | (v & 64)
        }
        VField::Imm8 => ((imm_const(expr_of(op, mn)?, ctx, mn)? as u32) & 255) << 11,
        VField::Imm11 => ((imm_const(expr_of(op, mn)?, ctx, mn)? as u32) & 31) << 11,
        VField::Dm => ((imm_const(expr_of(op, mn)?, ctx, mn)? as u32) & 3) << 8,
        // DMEX (insert_dm): 0 -> DM 0, 1 -> DM 3.
        VField::Dmex => {
            let v = imm_const(expr_of(op, mn)?, ctx, mn)?;
            if v != 0 && v != 1 {
                return Err(format!("`{mn}': invalid constant {v}"));
            }
            ((v as u32) * 3) << 8
        }
        VField::Ps => ((imm_const(expr_of(op, mn)?, ctx, mn)? as u32) & 1) << 9,
        VField::Shb => ((imm_const(expr_of(op, mn)?, ctx, mn)? as u32) & 15) << 6,
        VField::St19 => ((imm_const(expr_of(op, mn)?, ctx, mn)? as u32) & 1) << 19,
    })
}

fn encode_vec(enc: &mut Enc, mn: &str, rc: bool, ops: &[Operand], ctx: &EvalCtx, full: &str) -> Option<Result<(), String>> {
    let (base, rcbit, fields): (u32, RcBit, &[VField]) = match mn {
        "bcdadd" => (0x10000400, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11, VField::Ps]),
        "bcdcfn" => (0x10070580, RcBit::Bit0, &[VField::R21, VField::R11, VField::Ps]),
        "bcdcfsq" => (0x10020580, RcBit::Bit0, &[VField::R21, VField::R11, VField::Ps]),
        "bcdcfz" => (0x10060580, RcBit::Bit0, &[VField::R21, VField::R11, VField::Ps]),
        "bcdcpsgn" => (0x10000340, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "bcdctn" => (0x10050580, RcBit::Bit0, &[VField::R21, VField::R11]),
        "bcdctsq" => (0x10000580, RcBit::Bit0, &[VField::R21, VField::R11]),
        "bcdctz" => (0x10040580, RcBit::Bit0, &[VField::R21, VField::R11, VField::Ps]),
        "bcds" => (0x100004c0, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11, VField::Ps]),
        "bcdsetsgn" => (0x101f0580, RcBit::Bit0, &[VField::R21, VField::R11, VField::Ps]),
        "bcdsr" => (0x100005c0, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11, VField::Ps]),
        "bcdsub" => (0x10000440, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11, VField::Ps]),
        "bcdtrunc" => (0x10000500, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11, VField::Ps]),
        "bcdus" => (0x10000480, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "bcdutrunc" => (0x10000540, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "fmrgew" => (0xfc00078c, RcBit::None, &[VField::R21, VField::R16, VField::R11]),
        "fmrgow" => (0xfc00068c, RcBit::None, &[VField::R21, VField::R16, VField::R11]),
        "lvebx" => (0x7c00000e, RcBit::None, &[VField::R21, VField::R16, VField::R11]),
        "lvehx" => (0x7c00004e, RcBit::None, &[VField::R21, VField::R16, VField::R11]),
        "lvewx" => (0x7c00008e, RcBit::None, &[VField::R21, VField::R16, VField::R11]),
        "lvsl" => (0x7c00000c, RcBit::None, &[VField::R21, VField::R16, VField::R11]),
        "lvsr" => (0x7c00004c, RcBit::None, &[VField::R21, VField::R16, VField::R11]),
        "lvx" => (0x7c0000ce, RcBit::None, &[VField::R21, VField::R16, VField::R11]),
        "lvxl" => (0x7c0002ce, RcBit::None, &[VField::R21, VField::R16, VField::R11]),
        "lxsdx" => (0x7c000498, RcBit::None, &[VField::Xt6, VField::R16, VField::R11]),
        "lxsibzx" => (0x7c00061a, RcBit::None, &[VField::Xt6, VField::R16, VField::R11]),
        "lxsihzx" => (0x7c00065a, RcBit::None, &[VField::Xt6, VField::R16, VField::R11]),
        "lxsiwax" => (0x7c000098, RcBit::None, &[VField::Xt6, VField::R16, VField::R11]),
        "lxsiwzx" => (0x7c000018, RcBit::None, &[VField::Xt6, VField::R16, VField::R11]),
        "lxsspx" => (0x7c000418, RcBit::None, &[VField::Xt6, VField::R16, VField::R11]),
        "lxvb16x" => (0x7c0006d8, RcBit::None, &[VField::Xt6, VField::R16, VField::R11]),
        "lxvd2x" => (0x7c000698, RcBit::None, &[VField::Xt6, VField::R16, VField::R11]),
        "lxvdsx" => (0x7c000298, RcBit::None, &[VField::Xt6, VField::R16, VField::R11]),
        "lxvh8x" => (0x7c000658, RcBit::None, &[VField::Xt6, VField::R16, VField::R11]),
        "lxvl" => (0x7c00021a, RcBit::None, &[VField::Xt6, VField::R16, VField::R11]),
        "lxvll" => (0x7c00025a, RcBit::None, &[VField::Xt6, VField::R16, VField::R11]),
        "lxvprl" => (0x7c00049a, RcBit::None, &[VField::P21, VField::R16, VField::R11]),
        "lxvprll" => (0x7c0004da, RcBit::None, &[VField::P21, VField::R16, VField::R11]),
        "lxvrl" => (0x7c00041a, RcBit::None, &[VField::Xt6, VField::R16, VField::R11]),
        "lxvrll" => (0x7c00045a, RcBit::None, &[VField::Xt6, VField::R16, VField::R11]),
        "lxvw4x" => (0x7c000618, RcBit::None, &[VField::Xt6, VField::R16, VField::R11]),
        "lxvwsx" => (0x7c0002d8, RcBit::None, &[VField::Xt6, VField::R16, VField::R11]),
        "lxvx" => (0x7c000218, RcBit::None, &[VField::Xt6, VField::R16, VField::R11]),
        "mffprd" => (0x7c000066, RcBit::None, &[VField::R16, VField::R21]),
        "mffprwz" => (0x7c0000e6, RcBit::None, &[VField::R16, VField::R21]),
        "mfvrd" => (0x7c000067, RcBit::None, &[VField::R16, VField::R21]),
        "mfvrwz" => (0x7c0000e7, RcBit::None, &[VField::R16, VField::R21]),
        "mfvscr" => (0x10000604, RcBit::Bit0, &[VField::R21]),
        "mfvsrd" => (0x7c000066, RcBit::None, &[VField::R16, VField::Xs6]),
        "mfvsrld" => (0x7c000266, RcBit::None, &[VField::R16, VField::Xs6]),
        "mfvsrwz" => (0x7c0000e6, RcBit::None, &[VField::R16, VField::Xs6]),
        "mtfprd" => (0x7c000166, RcBit::None, &[VField::R21, VField::R16]),
        "mtfprwa" => (0x7c0001a6, RcBit::None, &[VField::R21, VField::R16]),
        "mtfprwz" => (0x7c0001e6, RcBit::None, &[VField::R21, VField::R16]),
        "mtvrd" => (0x7c000167, RcBit::None, &[VField::R21, VField::R16]),
        "mtvrwa" => (0x7c0001a7, RcBit::None, &[VField::R21, VField::R16]),
        "mtvrwz" => (0x7c0001e7, RcBit::None, &[VField::R21, VField::R16]),
        "mtvscr" => (0x10000644, RcBit::Bit0, &[VField::R11]),
        "mtvsrd" => (0x7c000166, RcBit::None, &[VField::Xt6, VField::R16]),
        "mtvsrdd" => (0x7c000366, RcBit::None, &[VField::Xt6, VField::R16, VField::R11]),
        "mtvsrwa" => (0x7c0001a6, RcBit::None, &[VField::Xt6, VField::R16]),
        "mtvsrws" => (0x7c000326, RcBit::None, &[VField::Xt6, VField::R16]),
        "mtvsrwz" => (0x7c0001e6, RcBit::None, &[VField::Xt6, VField::R16]),
        "stvebx" => (0x7c00010e, RcBit::None, &[VField::R21, VField::R16, VField::R11]),
        "stvehx" => (0x7c00014e, RcBit::None, &[VField::R21, VField::R16, VField::R11]),
        "stvewx" => (0x7c00018e, RcBit::None, &[VField::R21, VField::R16, VField::R11]),
        "stvx" => (0x7c0001ce, RcBit::None, &[VField::R21, VField::R16, VField::R11]),
        "stvxl" => (0x7c0003ce, RcBit::None, &[VField::R21, VField::R16, VField::R11]),
        "stxsdx" => (0x7c000598, RcBit::None, &[VField::Xs6, VField::R16, VField::R11]),
        "stxsibx" => (0x7c00071a, RcBit::None, &[VField::Xs6, VField::R16, VField::R11]),
        "stxsihx" => (0x7c00075a, RcBit::None, &[VField::Xs6, VField::R16, VField::R11]),
        "stxsiwx" => (0x7c000118, RcBit::None, &[VField::Xs6, VField::R16, VField::R11]),
        "stxsspx" => (0x7c000518, RcBit::None, &[VField::Xs6, VField::R16, VField::R11]),
        "stxvb16x" => (0x7c0007d8, RcBit::None, &[VField::Xs6, VField::R16, VField::R11]),
        "stxvd2x" => (0x7c000798, RcBit::None, &[VField::Xs6, VField::R16, VField::R11]),
        "stxvh8x" => (0x7c000758, RcBit::None, &[VField::Xs6, VField::R16, VField::R11]),
        "stxvl" => (0x7c00031a, RcBit::None, &[VField::Xs6, VField::R16, VField::R11]),
        "stxvll" => (0x7c00035a, RcBit::None, &[VField::Xs6, VField::R16, VField::R11]),
        "stxvprl" => (0x7c00059a, RcBit::None, &[VField::P21, VField::R16, VField::R11]),
        "stxvprll" => (0x7c0005da, RcBit::None, &[VField::P21, VField::R16, VField::R11]),
        "stxvrl" => (0x7c00051a, RcBit::None, &[VField::Xs6, VField::R16, VField::R11]),
        "stxvrll" => (0x7c00055a, RcBit::None, &[VField::Xs6, VField::R16, VField::R11]),
        "stxvw4x" => (0x7c000718, RcBit::None, &[VField::Xs6, VField::R16, VField::R11]),
        "stxvx" => (0x7c000318, RcBit::None, &[VField::Xs6, VField::R16, VField::R11]),
        "vabsdub" => (0x10000403, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vabsduh" => (0x10000443, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vabsduw" => (0x10000483, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vaddcuq" => (0x10000140, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vaddcuw" => (0x10000180, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vaddecuq" => (0x1000003d, RcBit::None, &[VField::R21, VField::R16, VField::R11, VField::R6]),
        "vaddeuqm" => (0x1000003c, RcBit::None, &[VField::R21, VField::R16, VField::R11, VField::R6]),
        "vaddfp" => (0x1000000a, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vaddsbs" => (0x10000300, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vaddshs" => (0x10000340, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vaddsws" => (0x10000380, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vaddubm" => (0x10000000, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vaddubs" => (0x10000200, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vaddudm" => (0x100000c0, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vadduhm" => (0x10000040, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vadduhs" => (0x10000240, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vadduqm" => (0x10000100, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vadduwm" => (0x10000080, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vadduws" => (0x10000280, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vand" => (0x10000404, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vandc" => (0x10000444, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vavgsb" => (0x10000502, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vavgsh" => (0x10000542, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vavgsw" => (0x10000582, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vavgub" => (0x10000402, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vavguh" => (0x10000442, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vavguw" => (0x10000482, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vbpermd" => (0x100005cc, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vbpermq" => (0x1000054c, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vcfpsxws" => (0x100003ca, RcBit::Bit0, &[VField::R21, VField::R11, VField::Imm5]),
        "vcfpuxws" => (0x1000038a, RcBit::Bit0, &[VField::R21, VField::R11, VField::Imm5]),
        "vcfsx" => (0x1000034a, RcBit::Bit0, &[VField::R21, VField::R11, VField::Imm5]),
        "vcfux" => (0x1000030a, RcBit::Bit0, &[VField::R21, VField::R11, VField::Imm5]),
        "vcipher" => (0x10000508, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vcipherlast" => (0x10000509, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vclzb" => (0x10000702, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vclzd" => (0x100007c2, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vclzh" => (0x10000742, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vclzlsbb" => (0x10000602, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vclzw" => (0x10000782, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vcmpbfp" => (0x100003c6, RcBit::Bit10, &[VField::R21, VField::R16, VField::R11]),
        "vcmpeqfp" => (0x100000c6, RcBit::Bit10, &[VField::R21, VField::R16, VField::R11]),
        "vcmpequb" => (0x10000006, RcBit::Bit10, &[VField::R21, VField::R16, VField::R11]),
        "vcmpequd" => (0x100000c7, RcBit::Bit10, &[VField::R21, VField::R16, VField::R11]),
        "vcmpequh" => (0x10000046, RcBit::Bit10, &[VField::R21, VField::R16, VField::R11]),
        "vcmpequw" => (0x10000086, RcBit::Bit10, &[VField::R21, VField::R16, VField::R11]),
        "vcmpgefp" => (0x100001c6, RcBit::Bit10, &[VField::R21, VField::R16, VField::R11]),
        "vcmpgtfp" => (0x100002c6, RcBit::Bit10, &[VField::R21, VField::R16, VField::R11]),
        "vcmpgtsb" => (0x10000306, RcBit::Bit10, &[VField::R21, VField::R16, VField::R11]),
        "vcmpgtsd" => (0x100003c7, RcBit::Bit10, &[VField::R21, VField::R16, VField::R11]),
        "vcmpgtsh" => (0x10000346, RcBit::Bit10, &[VField::R21, VField::R16, VField::R11]),
        "vcmpgtsw" => (0x10000386, RcBit::Bit10, &[VField::R21, VField::R16, VField::R11]),
        "vcmpgtub" => (0x10000206, RcBit::Bit10, &[VField::R21, VField::R16, VField::R11]),
        "vcmpgtud" => (0x100002c7, RcBit::Bit10, &[VField::R21, VField::R16, VField::R11]),
        "vcmpgtuh" => (0x10000246, RcBit::Bit10, &[VField::R21, VField::R16, VField::R11]),
        "vcmpgtuw" => (0x10000286, RcBit::Bit10, &[VField::R21, VField::R16, VField::R11]),
        "vcmpneb" => (0x10000007, RcBit::Bit10, &[VField::R21, VField::R16, VField::R11]),
        "vcmpneh" => (0x10000047, RcBit::Bit10, &[VField::R21, VField::R16, VField::R11]),
        "vcmpnew" => (0x10000087, RcBit::Bit10, &[VField::R21, VField::R16, VField::R11]),
        "vcmpnezb" => (0x10000107, RcBit::Bit10, &[VField::R21, VField::R16, VField::R11]),
        "vcmpnezh" => (0x10000147, RcBit::Bit10, &[VField::R21, VField::R16, VField::R11]),
        "vcmpnezw" => (0x10000187, RcBit::Bit10, &[VField::R21, VField::R16, VField::R11]),
        "vcsxwfp" => (0x1000034a, RcBit::Bit0, &[VField::R21, VField::R11, VField::Imm5]),
        "vctsxs" => (0x100003ca, RcBit::Bit0, &[VField::R21, VField::R11, VField::Imm5]),
        "vctuxs" => (0x1000038a, RcBit::Bit0, &[VField::R21, VField::R11, VField::Imm5]),
        "vctzb" => (0x101c0602, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vctzd" => (0x101f0602, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vctzh" => (0x101d0602, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vctzlsbb" => (0x10010602, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vctzw" => (0x101e0602, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vcuxwfp" => (0x1000030a, RcBit::Bit0, &[VField::R21, VField::R11, VField::Imm5]),
        "veqv" => (0x10000684, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vexptefp" => (0x1000018a, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vextractd" => (0x100002cd, RcBit::Bit0, &[VField::R21, VField::R11, VField::Imm4]),
        "vextractub" => (0x1000020d, RcBit::Bit0, &[VField::R21, VField::R11, VField::Imm4]),
        "vextractuh" => (0x1000024d, RcBit::Bit0, &[VField::R21, VField::R11, VField::Imm4]),
        "vextractuw" => (0x1000028d, RcBit::Bit0, &[VField::R21, VField::R11, VField::Imm4]),
        "vextsb2d" => (0x10180602, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vextsb2w" => (0x10100602, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vextsh2d" => (0x10190602, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vextsh2w" => (0x10110602, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vextsw2d" => (0x101a0602, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vextublx" => (0x1000060d, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vextubrx" => (0x1000070d, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vextuhlx" => (0x1000064d, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vextuhrx" => (0x1000074d, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vextuwlx" => (0x1000068d, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vextuwrx" => (0x1000078d, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vgbbd" => (0x1000050c, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vinsertb" => (0x1000030d, RcBit::Bit0, &[VField::R21, VField::R11, VField::Imm4]),
        "vinsertd" => (0x100003cd, RcBit::Bit0, &[VField::R21, VField::R11, VField::Imm4]),
        "vinserth" => (0x1000034d, RcBit::Bit0, &[VField::R21, VField::R11, VField::Imm4]),
        "vinsertw" => (0x1000038d, RcBit::Bit0, &[VField::R21, VField::R11, VField::Imm4]),
        "vlogefp" => (0x100001ca, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vmaddfp" => (0x1000002e, RcBit::None, &[VField::R21, VField::R16, VField::R6, VField::R11]),
        "vmaxfp" => (0x1000040a, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vmaxsb" => (0x10000102, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vmaxsd" => (0x100001c2, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vmaxsh" => (0x10000142, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vmaxsw" => (0x10000182, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vmaxub" => (0x10000002, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vmaxud" => (0x100000c2, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vmaxuh" => (0x10000042, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vmaxuw" => (0x10000082, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vmhaddshs" => (0x10000020, RcBit::None, &[VField::R21, VField::R16, VField::R11, VField::R6]),
        "vmhraddshs" => (0x10000021, RcBit::None, &[VField::R21, VField::R16, VField::R11, VField::R6]),
        "vminfp" => (0x1000044a, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vminsb" => (0x10000302, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vminsd" => (0x100003c2, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vminsh" => (0x10000342, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vminsw" => (0x10000382, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vminub" => (0x10000202, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vminud" => (0x100002c2, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vminuh" => (0x10000242, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vminuw" => (0x10000282, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vmladduhm" => (0x10000022, RcBit::None, &[VField::R21, VField::R16, VField::R11, VField::R6]),
        "vmr" => (0x10000484, RcBit::Bit0, &[VField::R21, VField::Vab]),
        "vmrgew" => (0x1000078c, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vmrghb" => (0x1000000c, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vmrghh" => (0x1000004c, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vmrghw" => (0x1000008c, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vmrglb" => (0x1000010c, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vmrglh" => (0x1000014c, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vmrglw" => (0x1000018c, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vmrgow" => (0x1000068c, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vmsummbm" => (0x10000025, RcBit::None, &[VField::R21, VField::R16, VField::R11, VField::R6]),
        "vmsumshm" => (0x10000028, RcBit::None, &[VField::R21, VField::R16, VField::R11, VField::R6]),
        "vmsumshs" => (0x10000029, RcBit::None, &[VField::R21, VField::R16, VField::R11, VField::R6]),
        "vmsumubm" => (0x10000024, RcBit::None, &[VField::R21, VField::R16, VField::R11, VField::R6]),
        "vmsumudm" => (0x10000023, RcBit::None, &[VField::R21, VField::R16, VField::R11, VField::R6]),
        "vmsumuhm" => (0x10000026, RcBit::None, &[VField::R21, VField::R16, VField::R11, VField::R6]),
        "vmsumuhs" => (0x10000027, RcBit::None, &[VField::R21, VField::R16, VField::R11, VField::R6]),
        "vmul10cuq" => (0x10000001, RcBit::Bit0, &[VField::R21, VField::R16]),
        "vmul10ecuq" => (0x10000041, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vmul10euq" => (0x10000241, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vmul10uq" => (0x10000201, RcBit::Bit0, &[VField::R21, VField::R16]),
        "vmulesb" => (0x10000308, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vmulesh" => (0x10000348, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vmulesw" => (0x10000388, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vmuleub" => (0x10000208, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vmuleuh" => (0x10000248, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vmuleuw" => (0x10000288, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vmulosb" => (0x10000108, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vmulosh" => (0x10000148, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vmulosw" => (0x10000188, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vmuloub" => (0x10000008, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vmulouh" => (0x10000048, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vmulouw" => (0x10000088, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vmuluwm" => (0x10000089, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vnand" => (0x10000584, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vncipher" => (0x10000548, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vncipherlast" => (0x10000549, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vnegd" => (0x10070602, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vnegw" => (0x10060602, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vnmsubfp" => (0x1000002f, RcBit::None, &[VField::R21, VField::R16, VField::R6, VField::R11]),
        "vnor" => (0x10000504, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vnot" => (0x10000504, RcBit::Bit0, &[VField::R21, VField::Vab]),
        "vor" => (0x10000484, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vorc" => (0x10000544, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vperm" => (0x1000002b, RcBit::None, &[VField::R21, VField::R16, VField::R11, VField::R6]),
        "vpermr" => (0x1000003b, RcBit::None, &[VField::R21, VField::R16, VField::R11, VField::R6]),
        "vpermxor" => (0x1000002d, RcBit::None, &[VField::R21, VField::R16, VField::R11, VField::R6]),
        "vpkpx" => (0x1000030e, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vpksdss" => (0x100005ce, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vpksdus" => (0x1000054e, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vpkshss" => (0x1000018e, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vpkshus" => (0x1000010e, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vpkswss" => (0x100001ce, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vpkswus" => (0x1000014e, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vpkudum" => (0x1000044e, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vpkudus" => (0x100004ce, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vpkuhum" => (0x1000000e, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vpkuhus" => (0x1000008e, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vpkuwum" => (0x1000004e, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vpkuwus" => (0x100000ce, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vpmsumb" => (0x10000408, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vpmsumd" => (0x100004c8, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vpmsumh" => (0x10000448, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vpmsumw" => (0x10000488, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vpopcntb" => (0x10000703, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vpopcntd" => (0x100007c3, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vpopcnth" => (0x10000743, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vpopcntw" => (0x10000783, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vprtybd" => (0x10090602, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vprtybq" => (0x100a0602, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vprtybw" => (0x10080602, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vrefp" => (0x1000010a, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vrfim" => (0x100002ca, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vrfin" => (0x1000020a, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vrfip" => (0x1000028a, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vrfiz" => (0x1000024a, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vrlb" => (0x10000004, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vrld" => (0x100000c4, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vrldmi" => (0x100000c5, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vrldnm" => (0x100001c5, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vrlh" => (0x10000044, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vrlw" => (0x10000084, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vrlwmi" => (0x10000085, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vrlwnm" => (0x10000185, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vrsqrtefp" => (0x1000014a, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vsbox" => (0x100005c8, RcBit::Bit0, &[VField::R21, VField::R16]),
        "vsel" => (0x1000002a, RcBit::None, &[VField::R21, VField::R16, VField::R11, VField::R6]),
        "vshasigmad" => (0x100006c2, RcBit::Bit0, &[VField::R21, VField::R16, VField::St19, VField::Imm11]),
        "vshasigmaw" => (0x10000682, RcBit::Bit0, &[VField::R21, VField::R16, VField::St19, VField::Imm11]),
        "vsl" => (0x100001c4, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vslb" => (0x10000104, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vsld" => (0x100005c4, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vsldoi" => (0x1000002c, RcBit::None, &[VField::R21, VField::R16, VField::R11, VField::Shb]),
        "vslh" => (0x10000144, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vslo" => (0x1000040c, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vslv" => (0x10000744, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vslw" => (0x10000184, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vspltb" => (0x1000020c, RcBit::Bit0, &[VField::R21, VField::R11, VField::Imm4]),
        "vsplth" => (0x1000024c, RcBit::Bit0, &[VField::R21, VField::R11, VField::Imm3]),
        "vspltisb" => (0x1000030c, RcBit::Bit0, &[VField::R21, VField::Imm5]),
        "vspltish" => (0x1000034c, RcBit::Bit0, &[VField::R21, VField::Imm5]),
        "vspltisw" => (0x1000038c, RcBit::Bit0, &[VField::R21, VField::Imm5]),
        "vspltw" => (0x1000028c, RcBit::Bit0, &[VField::R21, VField::R11, VField::Imm2]),
        "vsr" => (0x100002c4, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vsrab" => (0x10000304, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vsrad" => (0x100003c4, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vsrah" => (0x10000344, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vsraw" => (0x10000384, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vsrb" => (0x10000204, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vsrd" => (0x100006c4, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vsrh" => (0x10000244, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vsro" => (0x1000044c, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vsrv" => (0x10000704, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vsrw" => (0x10000284, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vsubcuq" => (0x10000540, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vsubcuw" => (0x10000580, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vsubecuq" => (0x1000003f, RcBit::None, &[VField::R21, VField::R16, VField::R11, VField::R6]),
        "vsubeuqm" => (0x1000003e, RcBit::None, &[VField::R21, VField::R16, VField::R11, VField::R6]),
        "vsubfp" => (0x1000004a, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vsubsbs" => (0x10000700, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vsubshs" => (0x10000740, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vsubsws" => (0x10000780, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vsububm" => (0x10000400, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vsububs" => (0x10000600, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vsubudm" => (0x100004c0, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vsubuhm" => (0x10000440, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vsubuhs" => (0x10000640, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vsubuqm" => (0x10000500, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vsubuwm" => (0x10000480, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vsubuws" => (0x10000680, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vsum2sws" => (0x10000688, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vsum4sbs" => (0x10000708, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vsum4shs" => (0x10000648, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vsum4ubs" => (0x10000608, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vsumsws" => (0x10000788, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "vupkhpx" => (0x1000034e, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vupkhsb" => (0x1000020e, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vupkhsh" => (0x1000024e, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vupkhsw" => (0x1000064e, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vupklpx" => (0x100003ce, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vupklsb" => (0x1000028e, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vupklsh" => (0x100002ce, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vupklsw" => (0x100006ce, RcBit::Bit0, &[VField::R21, VField::R11]),
        "vxor" => (0x100004c4, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "xsabsdp" => (0xf0000564, RcBit::None, &[VField::Xt6, VField::S11]),
        "xsabsqp" => (0xfc000648, RcBit::None, &[VField::R21, VField::R11]),
        "xsadddp" => (0xf0000100, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xsaddqp" => (0xfc000008, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "xsaddqpo" => (0xfc000009, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "xsaddsp" => (0xf0000000, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xscmpeqdp" => (0xf0000018, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xscmpexpdp" => (0xf00001d8, RcBit::None, &[VField::Bf, VField::S16, VField::S11]),
        "xscmpexpqp" => (0xfc000148, RcBit::None, &[VField::Bf, VField::R16, VField::R11]),
        "xscmpgedp" => (0xf0000098, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xscmpgtdp" => (0xf0000058, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xscmpodp" => (0xf0000158, RcBit::None, &[VField::Bf, VField::S16, VField::S11]),
        "xscmpoqp" => (0xfc000108, RcBit::None, &[VField::Bf, VField::R16, VField::R11]),
        "xscmpudp" => (0xf0000118, RcBit::None, &[VField::Bf, VField::S16, VField::S11]),
        "xscmpuqp" => (0xfc000508, RcBit::None, &[VField::Bf, VField::R16, VField::R11]),
        "xscpsgndp" => (0xf0000580, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xscpsgnqp" => (0xfc0000c8, RcBit::None, &[VField::R21, VField::R16, VField::R11]),
        "xscvdphp" => (0xf011056c, RcBit::None, &[VField::Xt6, VField::S11]),
        "xscvdpqp" => (0xfc160688, RcBit::None, &[VField::R21, VField::R11]),
        "xscvdpsp" => (0xf0000424, RcBit::None, &[VField::Xt6, VField::S11]),
        "xscvdpspn" => (0xf000042c, RcBit::None, &[VField::Xt6, VField::S11]),
        "xscvdpsxds" => (0xf0000560, RcBit::None, &[VField::Xt6, VField::S11]),
        "xscvdpsxws" => (0xf0000160, RcBit::None, &[VField::Xt6, VField::S11]),
        "xscvdpuxds" => (0xf0000520, RcBit::None, &[VField::Xt6, VField::S11]),
        "xscvdpuxws" => (0xf0000120, RcBit::None, &[VField::Xt6, VField::S11]),
        "xscvhpdp" => (0xf010056c, RcBit::None, &[VField::Xt6, VField::S11]),
        "xscvqpdp" => (0xfc140688, RcBit::Bit0, &[VField::R21, VField::R11]),
        "xscvqpdpo" => (0xfc140689, RcBit::Bit0, &[VField::R21, VField::R11]),
        "xscvqpsdz" => (0xfc190688, RcBit::None, &[VField::R21, VField::R11]),
        "xscvqpswz" => (0xfc090688, RcBit::None, &[VField::R21, VField::R11]),
        "xscvqpudz" => (0xfc110688, RcBit::None, &[VField::R21, VField::R11]),
        "xscvqpuwz" => (0xfc010688, RcBit::None, &[VField::R21, VField::R11]),
        "xscvsdqp" => (0xfc0a0688, RcBit::None, &[VField::R21, VField::R11]),
        "xscvspdp" => (0xf0000524, RcBit::None, &[VField::Xt6, VField::S11]),
        "xscvspdpn" => (0xf000052c, RcBit::None, &[VField::Xt6, VField::S11]),
        "xscvsxddp" => (0xf00005e0, RcBit::None, &[VField::Xt6, VField::S11]),
        "xscvsxdsp" => (0xf00004e0, RcBit::None, &[VField::Xt6, VField::S11]),
        "xscvudqp" => (0xfc020688, RcBit::None, &[VField::R21, VField::R11]),
        "xscvuxddp" => (0xf00005a0, RcBit::None, &[VField::Xt6, VField::S11]),
        "xscvuxdsp" => (0xf00004a0, RcBit::None, &[VField::Xt6, VField::S11]),
        "xsdivdp" => (0xf00001c0, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xsdivqp" => (0xfc000448, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "xsdivqpo" => (0xfc000449, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "xsdivsp" => (0xf00000c0, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xsiexpdp" => (0xf000072c, RcBit::None, &[VField::Xt6, VField::R16, VField::R11]),
        "xsiexpqp" => (0xfc0006c8, RcBit::None, &[VField::R21, VField::R16, VField::R11]),
        "xsmaddadp" => (0xf0000108, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xsmaddasp" => (0xf0000008, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xsmaddmdp" => (0xf0000148, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xsmaddmsp" => (0xf0000048, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xsmaddqp" => (0xfc000308, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "xsmaddqpo" => (0xfc000309, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "xsmaxcdp" => (0xf0000400, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xsmaxdp" => (0xf0000500, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xsmaxjdp" => (0xf0000480, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xsmincdp" => (0xf0000440, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xsmindp" => (0xf0000540, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xsminjdp" => (0xf00004c0, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xsmsubadp" => (0xf0000188, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xsmsubasp" => (0xf0000088, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xsmsubmdp" => (0xf00001c8, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xsmsubmsp" => (0xf00000c8, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xsmsubqp" => (0xfc000348, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "xsmsubqpo" => (0xfc000349, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "xsmuldp" => (0xf0000180, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xsmulqp" => (0xfc000048, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "xsmulqpo" => (0xfc000049, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "xsmulsp" => (0xf0000080, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xsnabsdp" => (0xf00005a4, RcBit::None, &[VField::Xt6, VField::S11]),
        "xsnabsqp" => (0xfc080648, RcBit::None, &[VField::R21, VField::R11]),
        "xsnegdp" => (0xf00005e4, RcBit::None, &[VField::Xt6, VField::S11]),
        "xsnegqp" => (0xfc100648, RcBit::None, &[VField::R21, VField::R11]),
        "xsnmaddadp" => (0xf0000508, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xsnmaddasp" => (0xf0000408, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xsnmaddmdp" => (0xf0000548, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xsnmaddmsp" => (0xf0000448, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xsnmaddqp" => (0xfc000388, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "xsnmaddqpo" => (0xfc000389, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "xsnmsubadp" => (0xf0000588, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xsnmsubasp" => (0xf0000488, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xsnmsubmdp" => (0xf00005c8, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xsnmsubmsp" => (0xf00004c8, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xsnmsubqp" => (0xfc0003c8, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "xsnmsubqpo" => (0xfc0003c9, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "xsrdpi" => (0xf0000124, RcBit::None, &[VField::Xt6, VField::S11]),
        "xsrdpic" => (0xf00001ac, RcBit::None, &[VField::Xt6, VField::S11]),
        "xsrdpim" => (0xf00001e4, RcBit::None, &[VField::Xt6, VField::S11]),
        "xsrdpip" => (0xf00001a4, RcBit::None, &[VField::Xt6, VField::S11]),
        "xsrdpiz" => (0xf0000164, RcBit::None, &[VField::Xt6, VField::S11]),
        "xsredp" => (0xf0000168, RcBit::None, &[VField::Xt6, VField::S11]),
        "xsresp" => (0xf0000068, RcBit::None, &[VField::Xt6, VField::S11]),
        "xsrsp" => (0xf0000464, RcBit::None, &[VField::Xt6, VField::S11]),
        "xsrsqrtedp" => (0xf0000128, RcBit::None, &[VField::Xt6, VField::S11]),
        "xsrsqrtesp" => (0xf0000028, RcBit::None, &[VField::Xt6, VField::S11]),
        "xssqrtdp" => (0xf000012c, RcBit::None, &[VField::Xt6, VField::S11]),
        "xssqrtqp" => (0xfc1b0648, RcBit::Bit0, &[VField::R21, VField::R11]),
        "xssqrtqpo" => (0xfc1b0649, RcBit::Bit0, &[VField::R21, VField::R11]),
        "xssqrtsp" => (0xf000002c, RcBit::None, &[VField::Xt6, VField::S11]),
        "xssubdp" => (0xf0000140, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xssubqp" => (0xfc000408, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "xssubqpo" => (0xfc000409, RcBit::Bit0, &[VField::R21, VField::R16, VField::R11]),
        "xssubsp" => (0xf0000040, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xstdivdp" => (0xf00001e8, RcBit::None, &[VField::Bf, VField::S16, VField::S11]),
        "xstsqrtdp" => (0xf00001a8, RcBit::None, &[VField::Bf, VField::S11]),
        "xststdcdp" => (0xf00005a8, RcBit::None, &[VField::Bf, VField::S11, VField::Imm7]),
        "xststdcqp" => (0xfc000588, RcBit::None, &[VField::Bf, VField::R11, VField::Imm7]),
        "xststdcsp" => (0xf00004a8, RcBit::None, &[VField::Bf, VField::S11, VField::Imm7]),
        "xsxexpdp" => (0xf000056c, RcBit::None, &[VField::R21, VField::S11]),
        "xsxexpqp" => (0xfc020648, RcBit::None, &[VField::R21, VField::R11]),
        "xsxsigdp" => (0xf001056c, RcBit::None, &[VField::R21, VField::S11]),
        "xsxsigqp" => (0xfc120648, RcBit::None, &[VField::R21, VField::R11]),
        "xvabsdp" => (0xf0000764, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvabssp" => (0xf0000664, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvadddp" => (0xf0000300, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvaddsp" => (0xf0000200, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvadduhm" => (0xf0000458, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvadduwm" => (0xf0000418, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvcmpeqdp" => (0xf0000318, RcBit::Bit10, &[VField::Xt6, VField::S16, VField::S11]),
        "xvcmpeqsp" => (0xf0000218, RcBit::Bit10, &[VField::Xt6, VField::S16, VField::S11]),
        "xvcmpgedp" => (0xf0000398, RcBit::Bit10, &[VField::Xt6, VField::S16, VField::S11]),
        "xvcmpgesp" => (0xf0000298, RcBit::Bit10, &[VField::Xt6, VField::S16, VField::S11]),
        "xvcmpgtdp" => (0xf0000358, RcBit::Bit10, &[VField::Xt6, VField::S16, VField::S11]),
        "xvcmpgtsp" => (0xf0000258, RcBit::Bit10, &[VField::Xt6, VField::S16, VField::S11]),
        "xvcpsgndp" => (0xf0000780, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvcpsgnsp" => (0xf0000680, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvcvbf16spn" => (0xf010076c, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvcvdpsp" => (0xf0000624, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvcvdpsxds" => (0xf0000760, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvcvdpsxws" => (0xf0000360, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvcvdpuxds" => (0xf0000720, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvcvdpuxws" => (0xf0000320, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvcvhpsp" => (0xf018076c, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvcvspbf16" => (0xf011076c, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvcvspdp" => (0xf0000724, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvcvsphp" => (0xf019076c, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvcvspsxds" => (0xf0000660, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvcvspsxws" => (0xf0000260, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvcvspuxds" => (0xf0000620, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvcvspuxws" => (0xf0000220, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvcvsxddp" => (0xf00007e0, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvcvsxdsp" => (0xf00006e0, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvcvsxwdp" => (0xf00003e0, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvcvsxwsp" => (0xf00002e0, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvcvuxddp" => (0xf00007a0, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvcvuxdsp" => (0xf00006a0, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvcvuxwdp" => (0xf00003a0, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvcvuxwsp" => (0xf00002a0, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvdivdp" => (0xf00003c0, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvdivsp" => (0xf00002c0, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xviexpdp" => (0xf00007c0, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xviexpsp" => (0xf00006c0, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvmaddadp" => (0xf0000308, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvmaddasp" => (0xf0000208, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvmaddmdp" => (0xf0000348, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvmaddmsp" => (0xf0000248, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvmaxdp" => (0xf0000700, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvmaxsp" => (0xf0000600, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvmindp" => (0xf0000740, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvminsp" => (0xf0000640, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvmovdp" => (0xf0000780, RcBit::None, &[VField::Xt6, VField::Sab]),
        "xvmovsp" => (0xf0000680, RcBit::None, &[VField::Xt6, VField::Sab]),
        "xvmsubadp" => (0xf0000388, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvmsubasp" => (0xf0000288, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvmsubmdp" => (0xf00003c8, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvmsubmsp" => (0xf00002c8, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvmuldp" => (0xf0000380, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvmulhsh" => (0xf00005d8, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvmulhsw" => (0xf0000598, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvmulhuh" => (0xf00003d0, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvmulhuw" => (0xf0000390, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvmulsp" => (0xf0000280, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvmuluhm" => (0xf0000558, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvmuluwm" => (0xf0000518, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvnabsdp" => (0xf00007a4, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvnabssp" => (0xf00006a4, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvnegdp" => (0xf00007e4, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvnegsp" => (0xf00006e4, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvnmaddadp" => (0xf0000708, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvnmaddasp" => (0xf0000608, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvnmaddmdp" => (0xf0000748, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvnmaddmsp" => (0xf0000648, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvnmsubadp" => (0xf0000788, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvnmsubasp" => (0xf0000688, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvnmsubmdp" => (0xf00007c8, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvnmsubmsp" => (0xf00006c8, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvrdpi" => (0xf0000324, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvrdpic" => (0xf00003ac, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvrdpim" => (0xf00003e4, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvrdpip" => (0xf00003a4, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvrdpiz" => (0xf0000364, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvredp" => (0xf0000368, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvresp" => (0xf0000268, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvrlw" => (0xf00005c0, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvrspi" => (0xf0000224, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvrspic" => (0xf00002ac, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvrspim" => (0xf00002e4, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvrspip" => (0xf00002a4, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvrspiz" => (0xf0000264, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvrsqrtedp" => (0xf0000328, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvrsqrtesp" => (0xf0000228, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvsqrtdp" => (0xf000032c, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvsqrtsp" => (0xf000022c, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvsubdp" => (0xf0000340, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvsubsp" => (0xf0000240, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvsubuhm" => (0xf00004d8, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvsubuwm" => (0xf0000498, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xvtdivdp" => (0xf00003e8, RcBit::None, &[VField::Bf, VField::S16, VField::S11]),
        "xvtdivsp" => (0xf00002e8, RcBit::None, &[VField::Bf, VField::S16, VField::S11]),
        "xvtsqrtdp" => (0xf00003a8, RcBit::None, &[VField::Bf, VField::S11]),
        "xvtsqrtsp" => (0xf00002a8, RcBit::None, &[VField::Bf, VField::S11]),
        "xvtstdcdp" => (0xf00007a8, RcBit::None, &[VField::Xt6, VField::S11, VField::Dcmxs]),
        "xvtstdcsp" => (0xf00006a8, RcBit::None, &[VField::Xt6, VField::S11, VField::Dcmxs]),
        "xvxexpdp" => (0xf000076c, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvxexpsp" => (0xf008076c, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvxsigdp" => (0xf001076c, RcBit::None, &[VField::Xt6, VField::S11]),
        "xvxsigsp" => (0xf009076c, RcBit::None, &[VField::Xt6, VField::S11]),
        "xxbrd" => (0xf017076c, RcBit::None, &[VField::Xt6, VField::S11]),
        "xxbrh" => (0xf007076c, RcBit::None, &[VField::Xt6, VField::S11]),
        "xxbrq" => (0xf01f076c, RcBit::None, &[VField::Xt6, VField::S11]),
        "xxbrw" => (0xf00f076c, RcBit::None, &[VField::Xt6, VField::S11]),
        "xxextractuw" => (0xf0000294, RcBit::None, &[VField::Xt6, VField::S11, VField::Imm4]),
        "xxinsertw" => (0xf00002d4, RcBit::None, &[VField::Xt6, VField::S11, VField::Imm4]),
        "xxland" => (0xf0000410, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xxlandc" => (0xf0000450, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xxleqv" => (0xf00005d0, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xxlnand" => (0xf0000590, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xxlnor" => (0xf0000510, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xxlnot" => (0xf0000510, RcBit::None, &[VField::Xt6, VField::Sab]),
        "xxlor" => (0xf0000490, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xxlorc" => (0xf0000550, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xxlxor" => (0xf00004d0, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xxmr" => (0xf0000490, RcBit::None, &[VField::Xt6, VField::Sab]),
        "xxmrghd" => (0xf0000050, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xxmrghw" => (0xf0000090, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xxmrgld" => (0xf0000350, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xxmrglw" => (0xf0000190, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xxperm" => (0xf00000d0, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xxpermdi" => (0xf0000050, RcBit::None, &[VField::Xt6, VField::S16, VField::S11, VField::Dm]),
        "xxpermr" => (0xf00001d0, RcBit::None, &[VField::Xt6, VField::S16, VField::S11]),
        "xxsel" => (0xf0000030, RcBit::None, &[VField::Xt6, VField::S16, VField::S11, VField::S6]),
        "xxsldwi" => (0xf0000010, RcBit::None, &[VField::Xt6, VField::S16, VField::S11, VField::Dm]),
        "xxspltd" => (0xf0000050, RcBit::None, &[VField::Xt6, VField::Sab, VField::Dmex]),
        "xxspltib" => (0xf00002d0, RcBit::None, &[VField::Xt6, VField::Imm8]),
        "xxspltw" => (0xf0000290, RcBit::None, &[VField::Xt6, VField::S11, VField::Imm2]),
        "xxswapd" => (0xf0000250, RcBit::None, &[VField::Xt6, VField::Sab]),
        _ => return None,
    };
    if ops.len() != fields.len() {
        return Some(Err(err_op(full)));
    }
    if rc && rcbit == RcBit::None {
        return Some(Err(format!("`{full}': instruction has no Rc form")));
    }
    let mut word = base;
    if rc {
        word |= match rcbit {
            RcBit::Bit0 => 1,
            RcBit::Bit10 => 1 << 10,
            RcBit::None => 0,
        };
    }
    for (f, op) in fields.iter().zip(ops.iter()) {
        match vec_field(*f, op, ctx, full) {
            Ok(bits) => word |= bits,
            Err(e) => return Some(Err(e)),
        }
    }
    enc.push(word);
    Some(Ok(()))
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
                        && sym.is_none_or(|si| !(symbols[si].global || symbols[si].extern_))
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
        RValue::AbsDiff { .. } => panic!("glcc glasm: cross-section difference has no single relocation on ppc64"),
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
