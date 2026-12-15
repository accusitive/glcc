//! RISC-V backend (RV32/RV64, IMA + C + Zicsr + Zifencei): fixed 32-bit
//! instructions in R/I/S/B/U/J formats plus the compressed C extension,
//! with %hi/%lo/%pcrel_hi/%pcrel_lo relocation modifiers.
//!
//! Behaviors matched against GNU as (binutils 2.45):
//! - automatic compression of user-written instructions (addi -> c.addi),
//! - the `li` load_const recursion (gas/config/tc-riscv.c) with its
//!   compressed forms (c.li/c.lui/c.addiw/c.slli),
//! - `la`/load-address expansion (auipc + %pcrel_lo pair),
//! - branch relaxation (compressed -> 4-byte -> inverted + `jal zero`),
//! - relocation tables (HI20/PCREL_HI20/LO12_I/PCREL_LO12_I/CALL_PLT
//!   carry a trailing R_RISCV_RELAX; the lo fixup references an internal
//!   symbol placed at the auipc).

use crate::arch::Backend;
use crate::assemble::{Fixup, Reloc, Section, Symbol, Target};
use crate::common::{err_op, fits_signed, sign_extend as sext};
use crate::encoding::{Encoded, FieldLayout, FixupReq};
use crate::expr::{EvalCtx, Expr, ModKind, RValue};
#[cfg(feature = "text-asm")]
use crate::gas::GTok;
#[cfg(feature = "text-asm")]
use crate::gas::cursor::{GToks, eval_expr_toks, numeric_ref_name};
use object::{Architecture, Endianness};
use std::collections::HashMap;

// ---------------------------------------------------------------------
// Registers
// ---------------------------------------------------------------------

/// Integer register names (numeric + ABI). FP registers are not
/// supported yet.
const GPR_NAMES: &[&str] = &[
    "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11",
    "t3", "t4", "t5", "t6",
];

/// Floating-point register names (f0-f31, fa0-fa7, ft0-ft11, fs0-fs11).
pub fn freg(name: &str) -> Option<u8> {
    let lower = name.to_ascii_lowercase();
    let digits = |s: &str| -> Option<u8> {
        if s.is_empty() || !s.chars().all(|c| c.is_ascii_digit()) {
            return None;
        }
        s.parse().ok()
    };
    if let Some(rest) = lower.strip_prefix("fa") {
        return digits(rest).filter(|n| *n < 8).map(|n| 10 + n);
    }
    if let Some(rest) = lower.strip_prefix("ft") {
        return digits(rest).and_then(|n| match n {
            0..=7 => Some(n),
            8..=11 => Some(20 + n),
            _ => None,
        });
    }
    if let Some(rest) = lower.strip_prefix("fs") {
        return digits(rest).and_then(|n| match n {
            0 | 1 => Some(8 + n),
            2..=11 => Some(16 + n),
            _ => None,
        });
    }
    lower.strip_prefix('f').and_then(digits).filter(|n| *n < 32)
}

pub fn gpr(name: &str) -> Option<u8> {
    let lower = name.to_ascii_lowercase();
    if let Some(rest) = lower.strip_prefix('x') {
        return rest.parse::<u8>().ok().filter(|n| *n < 32);
    }
    if lower == "fp" {
        return Some(8);
    }
    GPR_NAMES.iter().position(|n| *n == lower).map(|i| i as u8)
}

// ---------------------------------------------------------------------
// Statement model
// ---------------------------------------------------------------------

/// One RISC-V instruction: mnemonic plus already-parsed operands.
#[derive(Clone, Debug)]
pub struct Insn {
    pub mnemonic: String,
    pub operands: Vec<Operand>,
    pub line: u32,
}

/// A RISC-V operand: bare register names (`a0`, `t2`, `x31`), immediates
/// (possibly carrying %hi/%lo-style modifiers in the expression), or
/// `disp(reg)` memory forms. CSR names parse as symbols and are
/// interpreted by the encoder by operand position.
#[derive(Clone, Debug)]
pub enum Operand {
    Reg(u8),
    /// Floating-point register (f0-f31 encoding number).
    FReg(u8),
    Imm(Expr),
    /// `disp(reg)`; the bare `(reg)` form has `disp: Expr::Int(0)`.
    Mem {
        base: u8,
        disp: Expr,
    },
}

impl Operand {
    fn as_expr(&self) -> Option<&Expr> {
        match self {
            Operand::Imm(e) => Some(e),
            Operand::Mem { disp, .. } => Some(disp),
            Operand::Reg(_) | Operand::FReg(_) => None,
        }
    }
}

#[cfg(feature = "text-asm")]
pub fn parse_insn(g: &[crate::gas::GTok], line_no: u32, lineno: usize, numlabels: &crate::gas::NumLabels) -> Result<crate::insn::Stmt, String> {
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
    Ok(crate::insn::Stmt::Insn(crate::arch::Insn::Riscv(Insn {
        mnemonic,
        operands,
        line: line_no,
    })))
}

#[cfg(feature = "text-asm")]
fn parse_operand(t: &mut GToks, lineno: usize, numlabels: &crate::gas::NumLabels) -> Result<Operand, String> {
    match t.peek() {
        Some(GTok::Reg(name)) => {
            // %hi(sym)-style modifiers lex as register tokens.
            if matches!(
                name.as_str(),
                "hi" | "lo" | "pcrel_hi" | "pcrel_lo" | "got_pcrel_hi" | "tlsdesc_hi" | "tlsdesc_load_lo" | "tlsdesc_add_lo" | "tlsdesc_call"
            ) && t.g.get(t.pos + 1) == Some(&GTok::Punct("("))
            {
                let name = name.clone();
                t.bump();
                t.bump(); // consume the `('
                let disp = parse_modifier(&name, t, lineno, numlabels)?;
                if t.eat_punct("(") {
                    let base = parse_reg_operand(t)?;
                    if !t.eat_punct(")") {
                        return Err("expected `)'".into());
                    }
                    return Ok(Operand::Mem { base, disp });
                }
                return Ok(Operand::Imm(disp));
            }
            let name = name.clone();
            t.bump();
            freg(&name)
                .map(Operand::FReg)
                .or_else(|| gpr(&name).map(Operand::Reg))
                .ok_or_else(|| format!("unknown register `%{name}'"))
        }
        Some(GTok::Punct("("))
            if matches!(t.g.get(t.pos + 1), Some(GTok::Reg(n)) if gpr(n).is_some() || freg(n).is_some())
                || matches!(t.g.get(t.pos + 1), Some(GTok::Ident(n)) if gpr(n).is_some()) =>
        {
            // Bare (reg) memory operand (atomics). A `(` that does
            // not introduce a register is a grouping parenthesis and
            // falls through to the expression arm below.
            t.bump();
            let base = parse_reg_operand(t)?;
            if !t.eat_punct(")") {
                return Err("expected `)'".into());
            }
            Ok(Operand::Mem { base, disp: Expr::Int(0) })
        }
        Some(GTok::Ident(name)) if gpr(name).is_some() || freg(name).is_some() => {
            // Bare register name (a0, t2, x31...). Register names shadow
            // symbols in operand position, like GNU as.
            if let Some(fr) = freg(name) {
                t.bump();
                return Ok(Operand::FReg(fr));
            }
            let reg = gpr(name).unwrap();
            t.bump();
            Ok(Operand::Reg(reg))
        }
        _ => {
            let disp = t.rv_expr(lineno, numlabels)?;
            if t.eat_punct("(") {
                let base = parse_reg_operand(t)?;
                if !t.eat_punct(")") {
                    return Err("expected `)'".into());
                }
                Ok(Operand::Mem { base, disp })
            } else {
                Ok(Operand::Imm(disp))
            }
        }
    }
}

#[cfg(feature = "text-asm")]
fn parse_reg_operand(t: &mut GToks) -> Result<u8, String> {
    match t.bump() {
        Some(GTok::Reg(name)) => gpr(name).ok_or_else(|| format!("unknown register `%{name}'")),
        Some(GTok::Ident(name)) => gpr(name).ok_or_else(|| format!("unknown register `{name}'")),
        _ => Err("expected register".into()),
    }
}

/// `%hi(sym)` — the `%name` was lexed as a Reg token and the `(` already
/// consumed by the caller; the inner expression and `)` follow.
#[cfg(feature = "text-asm")]
fn parse_modifier(name: &str, t: &mut GToks, lineno: usize, numlabels: &crate::gas::NumLabels) -> Result<Expr, String> {
    let kind = match name {
        "hi" => ModKind::Hi,
        "lo" => ModKind::Lo,
        "pcrel_hi" => ModKind::PcrelHi,
        "pcrel_lo" => ModKind::PcrelLo,
        "got_pcrel_hi" => ModKind::GotPcrelHi,
        "tlsdesc_hi" => ModKind::TlsDescHi,
        "tlsdesc_load_lo" => ModKind::TlsDescLoadLo,
        "tlsdesc_add_lo" => ModKind::TlsDescAddLo,
        "tlsdesc_call" => ModKind::TlsDescCall,
        _ => return Err(format!("unknown relocation modifier `%{name}'")),
    };
    let inner = t.rv_expr(lineno, numlabels)?;
    if !t.eat_punct(")") {
        return Err("expected `)' after relocation modifier".into());
    }
    Ok(Expr::Mod { kind, inner: Box::new(inner) })
}

#[cfg(feature = "text-asm")]
impl GToks<'_> {
    /// RISC-V expression up to the next `(`, `)` or `,` (parens are
    /// register/memory syntax, not grouping).
    fn rv_expr(&mut self, lineno: usize, numlabels: &crate::gas::NumLabels) -> Result<Expr, String> {
        let mut toks = Vec::new();
        let mut depth = 0usize;
        while let Some(tok) = self.peek() {
            match tok {
                GTok::Punct("(") => {
                    // A `(` opens a grouping at expression start or
                    // right after an operator; after a value token it
                    // is the memory-operand parenthesis.
                    let grouping = toks.is_empty()
                        || matches!(toks.last(), Some(crate::parse::Tok::Punct(p)) if *p != ")");
                    if depth > 0 || grouping {
                        toks.push(crate::parse::Tok::Punct("("));
                        depth += 1;
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                GTok::Punct(")") => {
                    if depth > 0 {
                        toks.push(crate::parse::Tok::Punct(")"));
                        depth -= 1;
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                GTok::Punct(",") if depth == 0 => break,
                GTok::Punct(p) => {
                    toks.push(crate::parse::Tok::Punct(p));
                    self.pos += 1;
                }
                GTok::Star => {
                    toks.push(crate::parse::Tok::Punct("*"));
                    self.pos += 1;
                }
                GTok::Reg(_) => break,
                GTok::BigInt(_) | GTok::Float(_) | GTok::FloatBits(..) => break,
                GTok::Ident(n) => {
                    toks.push(crate::parse::Tok::Ident(n.clone()));
                    self.pos += 1;
                }
                GTok::Int(v) => {
                    toks.push(crate::parse::Tok::Int(*v));
                    self.pos += 1;
                }
                GTok::NumRef(d, fwd) => {
                    toks.push(crate::parse::Tok::Ident(numeric_ref_name(numlabels, lineno, *d, *fwd)?));
                    self.pos += 1;
                }
                GTok::Imm | GTok::Str(_) => break,
            }
        }
        if toks.is_empty() {
            return Err("expected expression".into());
        }
        eval_expr_toks(toks)
    }
}

// ---------------------------------------------------------------------
// Encoding: format constructors
// ---------------------------------------------------------------------

const OPC_OP_IMM: u32 = 0x13;
const OPC_OP: u32 = 0x33;
const OPC_LOAD: u32 = 0x03;
const OPC_STORE: u32 = 0x23;
const OPC_BRANCH: u32 = 0x63;
const OPC_LUI: u32 = 0x37;
const OPC_AUIPC: u32 = 0x17;
const OPC_JAL: u32 = 0x6f;
const OPC_JALR: u32 = 0x67;
const OPC_SYSTEM: u32 = 0x73;
const OPC_MISC_MEM: u32 = 0x0f;
const OPC_AMO: u32 = 0x2f;
const OPC_FP_LOAD: u32 = 0x07;
const OPC_FP_STORE: u32 = 0x27;
const OPC_FP_OP: u32 = 0x53;
const OPC_C0: u32 = 0;
const OPC_C1: u32 = 1;
const OPC_C2: u32 = 2;

fn enc_r(funct7: u32, rs2: u8, rs1: u8, funct3: u32, rd: u8, opc: u32) -> u32 {
    (funct7 << 25) | ((rs2 as u32) << 20) | ((rs1 as u32) << 15) | (funct3 << 12) | ((rd as u32) << 7) | opc
}

fn enc_i(imm12: i64, rs1: u8, funct3: u32, rd: u8, opc: u32) -> u32 {
    (((imm12 as u32) & 0xfff) << 20) | ((rs1 as u32) << 15) | (funct3 << 12) | ((rd as u32) << 7) | opc
}

fn enc_s(imm12: i64, rs2: u8, rs1: u8, funct3: u32, opc: u32) -> u32 {
    let imm = imm12 as u32;
    (((imm >> 5) & 0x7f) << 25) | ((rs2 as u32) << 20) | ((rs1 as u32) << 15) | (funct3 << 12) | ((imm & 0x1f) << 7) | opc
}

fn enc_b(imm13: i64, rs2: u8, rs1: u8, funct3: u32, opc: u32) -> u32 {
    let imm = imm13 as u32;
    (((imm >> 12) & 1) << 31)
        | (((imm >> 5) & 0x3f) << 25)
        | ((rs2 as u32) << 20)
        | ((rs1 as u32) << 15)
        | (funct3 << 12)
        | (((imm >> 1) & 0xf) << 8)
        | (((imm >> 11) & 1) << 7)
        | opc
}

fn enc_u(imm20: i64, rd: u8, opc: u32) -> u32 {
    (((imm20 as u32) & 0xfffff) << 12) | ((rd as u32) << 7) | opc
}

fn enc_j(imm21: i64, rd: u8, opc: u32) -> u32 {
    let imm = imm21 as u32;
    (((imm >> 20) & 1) << 31) | (((imm >> 1) & 0x3ff) << 21) | (((imm >> 11) & 1) << 20) | (((imm >> 12) & 0xff) << 12) | ((rd as u32) << 7) | opc
}

// RVC formats.

/// CI with a plain 6-bit signed immediate.
fn enc_ci(funct3: u32, rd_rs1: u8, imm6: i64) -> u32 {
    let imm = imm6 as u32;
    (funct3 << 13) | ((imm >> 5 & 1) << 12) | ((rd_rs1 as u32) << 7) | ((imm & 0x1f) << 2) | OPC_C1
}

/// CI on opcode C2 with a pre-spread field.
fn enc_ci2(funct3: u32, rd_rs1: u8, field: u32) -> u32 {
    (funct3 << 13) | ((rd_rs1 as u32) << 7) | (field & 0x1fff) | OPC_C2
}

fn enc_css(funct3: u32, rs2: u8, field: u32) -> u32 {
    (funct3 << 13) | ((rs2 as u32) << 2) | (field & 0x1fe0) | OPC_C2
}

fn enc_ciw(funct3: u32, rd_p: u8, field: u32) -> u32 {
    (funct3 << 13) | ((rd_p as u32) << 2) | (field & 0x1fe0) | OPC_C0
}

fn enc_cl(funct3: u32, rd_p: u8, field: u32, rs1_p: u8) -> u32 {
    (funct3 << 13) | ((rs1_p as u32) << 7) | (field & 0x1c60) | ((rd_p as u32) << 2) | OPC_C0
}

fn enc_cs(funct3: u32, rs2_p: u8, field: u32, rs1_p: u8) -> u32 {
    (funct3 << 13) | ((rs1_p as u32) << 7) | (field & 0x1c60) | ((rs2_p as u32) << 2) | OPC_C0
}

fn enc_cb(funct3: u32, rs1_p: u8, imm9: i64) -> u32 {
    let imm = imm9 as u32;
    (funct3 << 13)
        | (((imm >> 8) & 1) << 12)
        | (((imm >> 3) & 3) << 10)
        | ((rs1_p as u32) << 7)
        | (((imm >> 6) & 3) << 5)
        | (((imm >> 1) & 3) << 3)
        | (((imm >> 5) & 1) << 2)
        | OPC_C1
}

fn enc_cj(funct3: u32, imm12: i64) -> u32 {
    let imm = imm12 as u32;
    (funct3 << 13)
        | (((imm >> 11) & 1) << 12)
        | (((imm >> 4) & 1) << 11)
        | (((imm >> 8) & 3) << 9)
        | (((imm >> 10) & 1) << 8)
        | (((imm >> 6) & 1) << 7)
        | (((imm >> 7) & 1) << 6)
        | (((imm >> 1) & 7) << 3)
        | (((imm >> 5) & 1) << 2)
        | OPC_C1
}

/// CR: c.jr (funct4 8, bit12=0), c.jalr (9), c.mv (8, rs2), c.add (9).
fn enc_cr(funct4: u32, bit12: bool, rd: u8, rs2: u8) -> u32 {
    (funct4 << 12) | ((bit12 as u32) << 12) | ((rd as u32) << 7) | ((rs2 as u32) << 2) | OPC_C2
}

/// Compressed-register set for the `*p` forms: x8-x15.
fn rvc_reg(n: u8) -> Option<u8> {
    match n {
        8..=15 => Some(n - 8),
        _ => None,
    }
}

/// Compressed-register set for c.mv/c.add/c.jr: x1-x15.
fn is_rvc_wide(n: u8) -> bool {
    (1..=15).contains(&n)
}

// ---------------------------------------------------------------------
// Encoding: driver
// ---------------------------------------------------------------------

/// Relocation type numbers (ELF R_RISCV_*).
const R_RISCV_BRANCH: u32 = 16;
const R_RISCV_JAL: u32 = 17;
const R_RISCV_RVC_BRANCH: u32 = 44;
const R_RISCV_RVC_JAL: u32 = 45;
const R_RISCV_CALL_PLT: u32 = 19;
const R_RISCV_PCREL_HI20: u32 = 23;
const R_RISCV_GOT_HI20: u32 = 20;
const R_RISCV_TLSDESC_HI20: u32 = 62;
const R_RISCV_TLSDESC_LOAD_LO12: u32 = 63;
const R_RISCV_TLSDESC_ADD_LO12: u32 = 64;
const R_RISCV_TLSDESC_CALL: u32 = 65;
const R_RISCV_PCREL_LO12_I: u32 = 24;
const R_RISCV_PCREL_LO12_S: u32 = 25;
const R_RISCV_HI20: u32 = 26;
const R_RISCV_LO12_I: u32 = 27;
const R_RISCV_LO12_S: u32 = 28;
const R_RISCV_RELAX: u32 = 51;
const R_RISCV_32: u32 = 1;
const R_RISCV_64: u32 = 2;
const R_RISCV_32_PCREL: u32 = 57;
const R_RISCV_ADD32: u32 = 35;
const R_RISCV_SUB32: u32 = 39;
const R_RISCV_ADD64: u32 = 36;
const R_RISCV_SUB64: u32 = 40;

/// gas RISCV_CONST_HIGH_PART: hi such that hi + sext12(lo) == v.
fn high_part(v: i64) -> i64 {
    (v + 0x800) & !0xfff
}

struct Enc {
    bytes: Vec<u8>,
    fixups: Vec<FixupReq>,
    norvc: bool,
}

impl Enc {
    fn push(&mut self, word: u32) {
        self.bytes.extend_from_slice(&word.to_le_bytes());
    }

    fn push_c(&mut self, word: u32) {
        self.bytes.extend_from_slice(&word.to_le_bytes()[..2]);
    }

    fn fixup(&mut self, at: usize, size: u8, val: RValue, pcrel: bool, layout: FieldLayout) {
        self.fixups.push(FixupReq {
            at,
            size,
            val,
            pcrel,
            field_kind: 0,
            rel32s: false,
            rel_base: 0,
            layout,
        });
    }
}

/// Evaluated immediate: constant, or a fixup to resolve later.
enum Imm {
    Const(i64),
    Fix(RValue),
    /// `%pcrel_lo(label)`: the label's address marks the auipc whose
    /// HI20 fixup the finalize pass pairs with.
    PcrelLo(RValue),
    /// `%got_pcrel_hi(sym)` / `%tlsdesc_hi(sym)` (auipc operand).
    GotHi(RValue),
    TlsDescHi(RValue),
    /// `%tlsdesc_load_lo` / `%tlsdesc_add_lo` / `%tlsdesc_call`.
    TlsLo(ModKind, RValue),
}

pub struct RiscvBackend {
    pub arch: crate::arch::Arch,
    /// Soft-float ELF flags (EF_RISCV_FLOAT_ABI_SOFT): the object
    /// merges with `-mabi=lp64` kernel objects.
    pub soft_float: bool,
}

impl RiscvBackend {
    fn rv64(&self) -> bool {
        self.arch == crate::arch::Arch::Riscv64
    }
}

impl Backend for RiscvBackend {
    fn encode(&self, insn: &crate::arch::Insn, ctx: &EvalCtx, relax_state: u8) -> Result<Encoded, String> {
        let crate::arch::Insn::Riscv(rv) = insn else {
            return Err("not a RISC-V instruction".into());
        };
        let mut enc = Enc {
            bytes: Vec::new(),
            fixups: Vec::new(),
            norvc: ctx.norvc,
        };
        encode_one(&mut enc, rv, ctx, relax_state, self.rv64())?;
        Ok(Encoded {
            bytes: enc.bytes,
            fixups: enc.fixups,
        })
    }

    fn finalize_all(&self, sections: &mut [Section], symbols: &mut Vec<Symbol>, fixups: Vec<Fixup>, relocs: &mut Vec<Reloc>) -> Result<(), Vec<String>> {
        // Pair %pcrel_lo fixups with the PCREL_HI20 fixup at the auipc.
        let mut hi_targets: HashMap<(usize, i64), RValue> = HashMap::new();
        for f in &fixups {
            if f.layout == FieldLayout::RvPcrelHi20 || f.layout == FieldLayout::RvGotHi20 || f.layout == FieldLayout::RvLaGotHi20 {
                let start = f.offset - f.at as i64;
                hi_targets.insert((f.section, start), f.val);
            }
        }

        // RELAX markers reference a nameless undefined symbol, like
        // GNU as's null-symbol relocs.
        let relax_sym = symbols.len();
        symbols.push(Symbol {
            name: String::new(),
            defined: false,
            seen: true,
            extern_: false,
            global: false,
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

        let mut errors = Vec::new();
        for f in &fixups {
            let data = &mut sections[f.section].data;
            if let Err(msgs) = finalize_fixup(data, f, &hi_targets, symbols, relocs, relax_sym) {
                errors.extend(msgs);
            }
        }
        if errors.is_empty() { Ok(()) } else { Err(errors) }
    }

    fn relax_step(&self, fixup: &Fixup, delta: i64, state: u8) -> Option<u8> {
        if !fixup.pcrel {
            return None;
        }
        match (fixup.layout, fixup.size) {
            // c.beqz/c.bnez/c.j: GNU as relaxes when the displacement
            // leaves (val + reach/2) < reach, i.e. the half-window.
            (FieldLayout::RvBranch, 2) => {
                if !(-128..=127).contains(&delta) && state < 1 {
                    Some(1)
                } else {
                    None
                }
            }
            (FieldLayout::RvBranch, _) => {
                if !(-4096..=4094).contains(&delta) && state < 2 {
                    Some(2)
                } else {
                    None
                }
            }
            (FieldLayout::RvJal, 2) => {
                if !(-1024..=1022).contains(&delta) && state < 1 {
                    Some(1)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn object_arch(&self) -> Architecture {
        match self.arch {
            crate::arch::Arch::Riscv32 => Architecture::Riscv32,
            _ => Architecture::Riscv64,
        }
    }

    fn endianness(&self) -> Endianness {
        Endianness::Little
    }

    fn e_flags(&self) -> Option<u32> {
        // EF_RISCV_RVC (0x1) plus the float ABI: DOUBLE (0x4) for
        // LP64D objects (the link editor rejects them against libc
        // otherwise), SOFT (0x0) for `-mabi=lp64` kernel objects.
        Some(if self.soft_float { 0x1 } else { 0x5 })
    }

    fn text_fill(&self) -> &'static [u8] {
        &[0]
    }
}

/// Whether an instruction uses the privileged spec (drives the
/// automatic priv_spec attribute tags, like GNU as).
fn riscv_is_priv_insn(mn: &str) -> bool {
    mn.starts_with("csr") || matches!(mn, "mret" | "sret" | "wfi" | "sfence.vma" | "fence.i")
}

/// Canonical GNU form of an `.attribute arch` string: expands the
/// `g` shorthand and missing version suffixes, and adds the implied
/// z-extensions. Already-versioned strings pass through unchanged.
fn riscv_expand_arch(s: &str) -> String {
    let (bits, rest) = if let Some(r) = s.strip_prefix("rv128") {
        (128, r)
    } else if let Some(r) = s.strip_prefix("rv64") {
        (64, r)
    } else if let Some(r) = s.strip_prefix("rv32") {
        (32, r)
    } else {
        return s.to_string();
    };
    let segs: Vec<&str> = rest.split('_').collect();
    if segs.iter().any(|seg| seg.chars().any(|c| c.is_ascii_digit())) {
        return s.to_string();
    }
    let mut letters: Vec<char> = Vec::new();
    for c in segs.first().copied().unwrap_or("").chars() {
        if c == 'g' {
            letters.extend(['i', 'm', 'a', 'f', 'd']);
        } else {
            letters.push(c);
        }
    }
    let ver = |c: char| match c {
        'i' => "2p0",
        'e' => "1p9",
        _ => "2p0",
    };
    let mut out = format!("rv{bits}");
    for (i, c) in letters.iter().enumerate() {
        out.push_str(&format!("{}{}{}", if i == 0 { "" } else { "_" }, c, ver(*c)));
    }
    let has = |c: char| letters.contains(&c);
    let mut implied: Vec<&str> = Vec::new();
    if has('m') {
        implied.push("zmmul1p0");
    }
    if has('a') {
        implied.push("zaamo1p0");
        implied.push("zalrsc1p0");
    }
    if has('c') {
        implied.push("zca1p0");
        if has('d') {
            implied.push("zcd1p0");
        }
    }
    for z in implied {
        out.push('_');
        out.push_str(z);
    }
    for seg in segs.iter().skip(1) {
        if seg.is_empty() {
            continue;
        }
        out.push('_');
        if seg.starts_with('z') {
            let v = if matches!(*seg, "zicsr" | "zifencei" | "zicntr") { "2p0" } else { "1p0" };
            out.push_str(&format!("{seg}{v}"));
        } else {
            out.push_str(seg);
        }
    }
    out
}

fn riscv_uleb128(mut v: u64, out: &mut Vec<u8>) {
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
}

/// Builds the `.riscv.attributes` section payload (GNU attribute
/// format) from the file's `.attribute` directives, the default
/// arch tag, and automatic priv-spec tags when privileged
/// instructions are used.
pub fn riscv_attributes_blob(stmts: &[crate::insn::Stmt], bits: u32) -> Vec<u8> {
    use crate::insn::{AttrVal, Stmt};
    let mut tags: std::collections::BTreeMap<u32, AttrVal> = std::collections::BTreeMap::new();
    fn collect(stmts: &[Stmt], tags: &mut std::collections::BTreeMap<u32, AttrVal>, priv_used: &mut bool) {
        for s in stmts {
            match s {
                Stmt::RiscvAttribute { tag, value, .. } => {
                    tags.insert(*tag, value.clone());
                }
                Stmt::Insn(crate::arch::Insn::Riscv(insn)) => {
                    if riscv_is_priv_insn(&insn.mnemonic) {
                        *priv_used = true;
                    }
                }
                Stmt::Rept { body, .. } => collect(body, tags, priv_used),
                Stmt::Times { inner, .. } => collect(std::slice::from_ref(inner.as_ref()), tags, priv_used),
                _ => {}
            }
        }
    }
    let mut priv_used = false;
    collect(stmts, &mut tags, &mut priv_used);
    tags.entry(5).or_insert_with(|| AttrVal::Str(riscv_expand_arch(&format!("rv{bits}imafd"))));
    if priv_used {
        tags.entry(8).or_insert(AttrVal::Int(1));
        tags.entry(10).or_insert(AttrVal::Int(11));
    }
    if let Some(AttrVal::Str(a)) = tags.get_mut(&5) {
        *a = riscv_expand_arch(a);
    }
    let mut tag_bytes: Vec<u8> = Vec::new();
    for (tag, value) in &tags {
        riscv_uleb128(*tag as u64, &mut tag_bytes);
        match value {
            AttrVal::Str(s) => {
                tag_bytes.extend_from_slice(s.as_bytes());
                tag_bytes.push(0);
            }
            AttrVal::Int(v) => riscv_uleb128(*v as u64, &mut tag_bytes),
        }
    }
    // GNU layout: 'A' | u32 total-1 | "riscv\0" | 0x01 |
    // u32 inner_len | tags, where inner_len counts from the 0x01
    // byte to the end of the section.
    let total = 5 + 6 + 1 + 4 + tag_bytes.len();
    let mut blob: Vec<u8> = Vec::with_capacity(total);
    blob.push(b'A');
    blob.extend_from_slice(&((total - 1) as u32).to_le_bytes());
    blob.extend_from_slice(b"riscv\0");
    blob.push(0x01);
    blob.extend_from_slice(&((total - 11) as u32).to_le_bytes());
    blob.extend_from_slice(&tag_bytes);
    blob
}

fn encode_one(enc: &mut Enc, insn: &Insn, ctx: &EvalCtx, relax_state: u8, rv64: bool) -> Result<(), String> {
    let mn = insn.mnemonic.as_str();
    let ops = &insn.operands;

    // Atomic ordering suffixes: lr.w.aqrl / amoadd.d.rl.
    let (mn, aq, rl) = split_ordering(mn);

    match mn {
        // -------------------------------------------------------------
        // Pseudo-instructions and multi-instruction expansions.
        // -------------------------------------------------------------
        "nop" => {
            expect_ops(ops, 0, mn)?;
            emit_addi(enc, 0, 0, Imm::Const(0), ctx)?;
        }
        "ret" => {
            expect_ops(ops, 0, mn)?;
            emit_jalr(enc, 0, 1, Imm::Const(0), ctx)?;
        }
        "mv" | "move" => {
            let (rd, rs) = two_regs(ops, mn)?;
            emit_addi(enc, rd, rs, Imm::Const(0), ctx)?;
        }
        "not" => {
            let (rd, rs) = two_regs(ops, mn)?;
            enc.push(enc_i(-1, rs, 0x4, rd, OPC_OP_IMM));
        }
        "neg" => {
            let (rd, rs) = two_regs(ops, mn)?;
            enc.push(enc_r(0x20, rs, 0, 0x0, rd, OPC_OP));
        }
        "negw" => {
            let (rd, rs) = two_regs(ops, mn)?;
            enc.push(enc_r(0x20, rs, 0, 0x0, rd, OPC_OP + 8));
        }
        "seqz" => {
            let (rd, rs) = two_regs(ops, mn)?;
            enc.push(enc_r(0, 1, rs, 0x3, rd, OPC_OP_IMM));
        }
        "snez" => {
            let (rd, rs) = two_regs(ops, mn)?;
            enc.push(enc_r(0, rs, 0, 0x3, rd, OPC_OP));
        }
        "sltz" => {
            let (rd, rs) = two_regs(ops, mn)?;
            enc.push(enc_r(0, 0, rs, 0x2, rd, OPC_OP));
        }
        "sgtz" => {
            let (rd, rs) = two_regs(ops, mn)?;
            enc.push(enc_r(0, rs, 0, 0x2, rd, OPC_OP));
        }
        "li" => {
            let rd = one_reg(ops, mn)?;
            let imm = match &ops[1] {
                Operand::Imm(e) => imm_val(e, ctx)?,
                _ => return Err(err_op(mn)),
            };
            let c = imm_const(&imm, mn)?;
            // Values in addi's range are plain `addi rd, zero, imm`
            // (compressing to c.li); larger ones go through load_const.
            if fits_signed(c, 12) {
                emit_addi(enc, rd, 0, Imm::Const(c), ctx)?;
            } else {
                load_const(enc, rd, c, ctx, rv64)?;
            }
        }
        "la" | "lla" | "lga" => {
            let rd = one_reg(ops, mn)?;
            let expr = match &ops[1] {
                Operand::Imm(e) => e,
                _ => return Err(err_op(mn)),
            };
            let val = expr.eval(ctx)?;
            // `lga` always goes via the GOT; `la` does under `.option
            // pic`; `lla` always stays PC-relative. Absolute constants
            // go through the `li` expansion (except GOT pairs, whose
            // hi reloc GNU as still emits for absolute symbols).
            let got = mn == "lga" || (mn == "la" && ctx.pic);
            if let RValue::Const(c) = val {
                if !got {
                    load_const(enc, rd, c, ctx, rv64)?;
                    return Ok(());
                }
            }
            let val = if got { got_symbol_val(expr, val, ctx) } else { val };
            let here = ctx.cur_off;
            let layout = if got { FieldLayout::RvLaGotHi20 } else { FieldLayout::RvPcrelHi20 };
            emit_auipc(enc, rd, val, layout, ctx)?;
            emit_pcrel_lo(enc, rd, rd, here, ctx.cur_sect, got)?;
        }
        "j" => {
            expect_ops(ops, 1, mn)?;
            let target = branch_target(ops[0].as_expr().unwrap(), ctx)?;
            emit_jal(enc, 0, target, ctx, relax_state)?;
        }
        "jr" => {
            expect_ops(ops, 1, mn)?;
            let Operand::Reg(rs) = &ops[0] else { return Err(err_op(mn)) };
            emit_jalr(enc, 0, *rs, Imm::Const(0), ctx)?;
        }
        "jalr" => {
            // jalr rs | jalr rd, rs | jalr rd, imm(rs) | jalr rd, rs, imm
            match ops.as_slice() {
                [Operand::Reg(rs)] => emit_jalr(enc, 1, *rs, Imm::Const(0), ctx)?,
                [Operand::Reg(rd), Operand::Reg(rs)] => emit_jalr(enc, *rd, *rs, Imm::Const(0), ctx)?,
                [Operand::Reg(rd), Operand::Mem { base, disp }] => {
                    let imm = imm_val(&disp.clone(), ctx)?;
                    emit_jalr(enc, *rd, *base, imm, ctx)?
                }
                [Operand::Reg(rd), Operand::Reg(rs), Operand::Imm(e)] => {
                    let imm = imm_val(e, ctx)?;
                    emit_jalr(enc, *rd, *rs, imm, ctx)?
                }
                _ => return Err(err_op(mn)),
            }
        }
        "call" => {
            expect_ops(ops, 1, mn)?;
            let val = match &ops[0] {
                Operand::Imm(e) => e.eval(ctx)?,
                _ => return Err(err_op(mn)),
            };
            // auipc+jalr covered by one R_RISCV_CALL_PLT; no separate
            // PCREL_HI20 fixup (GNU as emits none here).
            enc.push(enc_u(0, 1, OPC_AUIPC));
            emit_call_jalr(enc, 1, 1, val)?;
        }
        "tail" => {
            expect_ops(ops, 1, mn)?;
            let val = match &ops[0] {
                Operand::Imm(e) => e.eval(ctx)?,
                _ => return Err(err_op(mn)),
            };
            enc.push(enc_u(0, 6, OPC_AUIPC));
            emit_call_jalr(enc, 0, 6, val)?;
        }
        "beqz" | "bnez" | "blez" | "bgez" | "bltz" | "bgtz" => {
            let rs = one_reg(ops, mn)?;
            let target = branch_target(ops[1].as_expr().unwrap(), ctx)?;
            // beqz/bnez/bltz/bgez compare rs against x0 (`bge rs, x0`
            // and friends); blez/bgtz flip the operands.
            let funct3 = match mn {
                "beqz" => 0,
                "bnez" => 1,
                "blez" | "bgez" => 5,
                _ => 4,
            };
            let (rs1, rs2) = if mn == "blez" || mn == "bgtz" { (0, rs) } else { (rs, 0) };
            emit_branch(enc, funct3, rs1, rs2, target, ctx, relax_state)?;
        }
        "bgt" | "ble" | "bgtu" | "bleu" => {
            expect_ops(ops, 3, mn)?;
            let (Operand::Reg(rs2), Operand::Reg(rs1)) = (&ops[0], &ops[1]) else {
                return Err(err_op(mn));
            };
            let (rs2, rs1) = (*rs2, *rs1);
            let target = branch_target(ops[2].as_expr().unwrap(), ctx)?;
            let funct3 = match mn {
                "bgt" => 4,
                "ble" => 5,
                "bgtu" => 6,
                _ => 7,
            };
            emit_branch(enc, funct3, rs1, rs2, target, ctx, relax_state)?;
        }

        // -------------------------------------------------------------
        // Loads and stores.
        // -------------------------------------------------------------
        "lw" | "lh" | "lb" | "lwu" | "lhu" | "lbu" | "ld" => {
            let funct3 = load_funct3(mn, rv64)?;
            let rd = rd_of(ops)?;
            emit_load(enc, rd, &ops[1], funct3, ctx)?;
        }
        "sw" | "sh" | "sb" | "sd" => {
            let funct3 = store_funct3(mn)?;
            emit_store(enc, ops, funct3, ctx)?;
        }

        // -------------------------------------------------------------
        // Real instructions.
        // -------------------------------------------------------------
        "sll" | "srl" | "sra" => {
            // GAS accepts the shift-immediate forms under the
            // register mnemonics (kernel fp_access macros use them).
            if matches!(ops[2], Operand::Imm(_)) {
                let (rd, rs1) = two_regs(ops, mn)?;
                let v = match &ops[2] { Operand::Imm(e) => imm_const(&imm_val(e, ctx)?, mn)?, _ => return Err(err_op(mn)) };
                let max = if rv64 { 64 } else { 32 };
                if !(0..max).contains(&v) {
                    return Err(format!("{mn}: shift amount {v} out of range"));
                }
                let (f7, f3) = match mn {
                    "sll" => (0x00, 0x1),
                    "srl" => (0x00, 0x5),
                    _ => (0x20, 0x5),
                };
                enc.push(enc_r(f7, v as u8, rs1, f3, rd, OPC_OP_IMM));
                return Ok(());
            }
            let (rd, rs1, rs2) = three_regs(ops, mn)?;
            let (f7, f3, opc) = op_fields(mn)?;
            enc.push(enc_r(f7, rs2, rs1, f3, rd, opc));
            compress_rtype(enc, mn, rd, rs1, rs2);
        }
        "add" | "sub" => {
            // GAS accepts an immediate third operand (addi form).
            if matches!(ops[2], Operand::Imm(_)) {
                let (rd, rs1) = two_regs(ops, mn)?;
                let v = match &ops[2] { Operand::Imm(e) => imm_const(&imm_val(e, ctx)?, mn)?, _ => return Err(err_op(mn)) };
                let imm = if mn == "add" { v } else { -v };
                if !fits_signed(imm, 12) {
                    return Err(format!("{mn}: immediate {imm} out of range"));
                }
                enc.push(enc_i(imm, rs1, 0, rd, OPC_OP_IMM));
                return Ok(());
            }
            let (rd, rs1, rs2) = three_regs(ops, mn)?;
            let (f7, f3, opc) = op_fields(mn)?;
            enc.push(enc_r(f7, rs2, rs1, f3, rd, opc));
            compress_rtype(enc, mn, rd, rs1, rs2);
        }
        "slt" | "sltu" | "xor" | "or" | "and" | "addw" | "subw" | "sllw" | "srlw" | "sraw" => {
            let (rd, rs1, rs2) = three_regs(ops, mn)?;
            let (f7, f3, opc) = op_fields(mn)?;
            enc.push(enc_r(f7, rs2, rs1, f3, rd, opc));
            compress_rtype(enc, mn, rd, rs1, rs2);
        }
        "addi" | "slti" | "sltiu" | "ori" | "andi" => {
            let (rd, rs1) = two_regs(ops, mn)?;
            let imm = match &ops[2] {
                Operand::Imm(e) => imm_val(e, ctx)?,
                _ => return Err(err_op(mn)),
            };
            match mn {
                "addi" => emit_addi(enc, rd, rs1, imm, ctx)?,
                "slti" => enc.push(enc_i(imm_const(&imm, mn)?, rs1, 0x2, rd, OPC_OP_IMM)),
                "sltiu" => enc.push(enc_i(imm_const(&imm, mn)?, rs1, 0x3, rd, OPC_OP_IMM)),
                "ori" => enc.push(enc_i(imm_const(&imm, mn)?, rs1, 0x6, rd, OPC_OP_IMM)),
                "andi" => emit_andi(enc, rd, rs1, imm, ctx)?,
                _ => unreachable!(),
            }
        }
        "addiw" => {
            let (rd, rs1) = two_regs(ops, mn)?;
            let imm = match &ops[2] {
                Operand::Imm(e) => imm_val(e, ctx)?,
                _ => return Err(err_op(mn)),
            };
            match &imm {
                Imm::Const(c) if !enc.norvc && rs1 == 0 && rd != 0 && fits_signed(*c, 6) => {
                    enc.push_c(enc_ci(1, rd, *c)); // c.addiw == c.li slot? no
                }
                Imm::PcrelLo(_) => return Err("%pcrel_lo is not an addiw immediate".into()),
                _ => emit_i(enc, rd, rs1, imm, 0x0, OPC_OP_IMM + 8)?,
            }
        }
        "xori" => {
            let (rd, rs1) = two_regs(ops, mn)?;
            let imm = match &ops[2] {
                Operand::Imm(e) => imm_val(e, ctx)?,
                _ => return Err(err_op(mn)),
            };
            emit_i(enc, rd, rs1, imm, 0x4, OPC_OP_IMM)?;
        }
        "slli" | "srli" | "srai" | "slliw" | "srliw" | "sraiw" => {
            let (rd, rs1) = two_regs(ops, mn)?;
            let shamt = match &ops[2] {
                Operand::Imm(Expr::Int(v)) => *v,
                _ => return Err(format!("{mn}: shift amount must be constant")),
            };
            let (f7, f3, opc) = shift_fields(mn, rv64)?;
            if !(0..64).contains(&shamt) || (mn.ends_with('w') && shamt >= 32) {
                return Err(format!("{mn}: shift amount {shamt} out of range"));
            }
            enc.push(enc_r(f7, shamt as u8, rs1, f3, rd, opc));
            // c.slli / c.srli / c.srai compression (rd/rs1 == same reg).
            if rd == rs1 && rd != 0 && shamt > 0 && shamt < 32 {
                match mn {
                    "slli" => {
                        let c = ((shamt as u32) << 2) | ((rd as u32) << 7) | OPC_C2;
                        replace_with_compressed(enc, c);
                    }
                    "srli" | "srai" => {
                        if let (Some(_), Some(rp)) = (rvc_reg(rd), rvc_reg(rs1)) {
                            // CB format: funct3=100, bit12 = imm[5],
                            // bits[11:10] = 00 (srli) / 01 (srai),
                            // [9:7] = rs1', [6:2] = imm[4:0].
                            let funct3 = 4u32;
                            let funct2 = if mn == "srai" { 1u32 } else { 0u32 };
                            let c = (funct3 << 13)
                                | (((shamt as u32) >> 5 & 1) << 12)
                                | (funct2 << 10)
                                | ((rp as u32) << 7)
                                | (((shamt as u32) & 0x1f) << 2)
                                | OPC_C1;
                            replace_with_compressed(enc, c);
                        }
                    }
                    _ => {}
                }
            }
        }
        "lui" => {
            expect_ops(ops, 2, mn)?;
            let rd = rd_of(ops)?;
            let Operand::Imm(e) = &ops[1] else { return Err(err_op(mn)) };
            let (kind, val) = e.eval_mod(ctx)?;
            emit_lui(enc, rd, val, matches!(kind, Some(ModKind::PcrelHi)))?;
        }
        "auipc" => {
            expect_ops(ops, 2, mn)?;
            let rd = rd_of(ops)?;
            let Operand::Imm(e) = &ops[1] else { return Err(err_op(mn)) };
            let (kind, val) = e.eval_mod(ctx)?;
            let layout = match kind {
                Some(ModKind::GotPcrelHi) => FieldLayout::RvGotHi20,
                Some(ModKind::TlsDescHi) => FieldLayout::RvTlsDescHi20,
                _ => FieldLayout::RvPcrelHi20,
            };
            let val = if layout == FieldLayout::RvPcrelHi20 { val } else { got_symbol_val(e, val, ctx) };
            emit_auipc(enc, rd, val, layout, ctx)?;
        }
        "jal" => match ops.as_slice() {
            [Operand::Imm(e)] => {
                let target = branch_target(e, ctx)?;
                emit_jal(enc, 1, target, ctx, relax_state)?;
            }
            [Operand::Reg(rd), Operand::Imm(e)] => {
                let target = branch_target(e, ctx)?;
                emit_jal(enc, *rd, target, ctx, relax_state)?;
            }
            _ => return Err(err_op(mn)),
        },
        "beq" | "bne" | "blt" | "bge" | "bltu" | "bgeu" => {
            let (rs1, rs2) = two_regs(ops, mn)?;
            let target = branch_target(ops[2].as_expr().unwrap(), ctx)?;
            let funct3 = match mn {
                "beq" => 0,
                "bne" => 1,
                "blt" => 4,
                "bge" => 5,
                "bltu" => 6,
                _ => 7,
            };
            emit_branch(enc, funct3, rs1, rs2, target, ctx, relax_state)?;
        }
        "fence" => {
            let (pred, succ) = match ops.as_slice() {
                [] => (0xfu32, 0xfu32),
                [Operand::Imm(p), Operand::Imm(s)] => (fence_mask(p)?, fence_mask(s)?),
                _ => return Err("fence operands must be constant masks".into()),
            };
            enc.push((pred << 24) | (succ << 20) | OPC_MISC_MEM);
        }
        "fence.i" => {
            enc.push(0x0000_100f);
        }
        "fence.tso" => {
            expect_ops(ops, 0, mn)?;
            enc.push(0x8330_000f);
        }
        "pause" => {
            expect_ops(ops, 0, mn)?;
            enc.push(0x0100_000f);
        }
        "ecall" => {
            expect_ops(ops, 0, mn)?;
            enc.push(enc_r(0, 0, 0, 0, 0, OPC_SYSTEM));
        }
        "ebreak" => {
            expect_ops(ops, 0, mn)?;
            if enc.norvc {
                enc.push(0x0010_0073);
            } else {
                enc.push_c(0x9002); // c.ebreak
            }
        }
        "csrrw" | "csrrs" | "csrrc" | "csrrwi" | "csrrsi" | "csrrci" | "csrr" | "csrw" | "csrs" | "csrc" | "csrwi" | "csrsi" | "csrcsi" | "csrci" | "rdcycle" | "rdtime" | "rdinstret" | "rdcycleh" | "rdtimeh"
        | "rdinstreth" | "frrm" | "frflags" | "fsrmi" | "fsflagsi" | "fsrm" | "fsflags" => {
            encode_csr(enc, mn, ops)?;
        }
        "sfence.vma" => {
            // sfence.vma rs1, rs2 (either may be omitted -> x0).
            let mut rs1 = 0u8;
            let mut rs2 = 0u8;
            match ops.as_slice() {
                [] => {}
                [Operand::Reg(a)] => rs1 = *a,
                [Operand::Reg(a), Operand::Reg(b)] => {
                    rs1 = *a;
                    rs2 = *b;
                }
                _ => return Err(err_op(mn)),
            }
            enc.push(enc_r(0x09, rs2, rs1, 0, 0, OPC_SYSTEM));
        }
        "wfi" => {
            expect_ops(ops, 0, mn)?;
            enc.push(0x10500073);
        }
        "c.li" => {
            let rd = one_reg(ops, mn)?;
            let v = match &ops[1] {
                Operand::Imm(e) => imm_const(&imm_val(e, ctx)?, mn)?,
                _ => return Err(err_op(mn)),
            };
            if !fits_signed(v, 6) {
                return Err(format!("c.li: immediate {v} out of range"));
            }
            enc.push_c(enc_ci(2, rd, v));
        }
        "c.lui" => {
            let rd = one_reg(ops, mn)?;
            let v = match &ops[1] {
                Operand::Imm(e) => imm_const(&imm_val(e, ctx)?, mn)?,
                _ => return Err(err_op(mn)),
            };
            if rd == 2 || !fits_signed(v, 6) || v == 0 {
                return Err(format!("c.lui: immediate {v} out of range"));
            }
            enc.push_c(enc_ci(3, rd, v));
        }
        "c.addi" => {
            let rd = one_reg(ops, mn)?;
            let v = match &ops[1] {
                Operand::Imm(e) => imm_const(&imm_val(e, ctx)?, mn)?,
                _ => return Err(err_op(mn)),
            };
            if rd == 0 || !fits_signed(v, 6) {
                return Err(format!("c.addi: immediate {v} out of range"));
            }
            enc.push_c(enc_ci(0, rd, v));
        }
        "c.addiw" => {
            let rd = one_reg(ops, mn)?;
            let v = match &ops[1] {
                Operand::Imm(e) => imm_const(&imm_val(e, ctx)?, mn)?,
                _ => return Err(err_op(mn)),
            };
            if rd == 0 || !fits_signed(v, 6) {
                return Err(format!("c.addiw: immediate {v} out of range"));
            }
            enc.push_c(enc_ci(1, rd, v));
        }
        "c.slli" | "c.slli64" => {
            let rd = match ops.first() {
                Some(Operand::Reg(r)) => *r,
                _ => return Err(err_op(mn)),
            };
            // The `64` spellings take an optional amount (default 0,
            // a hint encoding).
            let v = match ops.get(1) {
                Some(Operand::Imm(e)) => imm_const(&imm_val(e, ctx)?, mn)?,
                None if mn.ends_with("64") => 0,
                _ => return Err(err_op(mn)),
            };
            if !(0..64).contains(&v) {
                return Err(format!("{mn}: shift amount {v} out of range"));
            }
            enc.push_c(((v as u32 & 0x20) << 7) | ((rd as u32) << 7) | (((v as u32) & 0x1f) << 2) | 0x2);
        }
        "c.srli" | "c.srai" | "c.srli64" | "c.srai64" | "c.andi" => {
            let rd = match ops.first() {
                Some(Operand::Reg(r)) => *r,
                _ => return Err(err_op(mn)),
            };
            let rp = rvc_reg(rd).ok_or_else(|| format!("{mn}: register must be in x8-x15"))?;
            let v = match ops.get(1) {
                Some(Operand::Imm(e)) => imm_const(&imm_val(e, ctx)?, mn)?,
                None if mn.ends_with("64") => 0,
                _ => return Err(err_op(mn)),
            };
            let (funct2, ok) = match mn {
                "c.andi" => (2u32, fits_signed(v, 6)),
                _ => {
                    let funct2 = if mn.starts_with("c.srai") { 1 } else { 0 };
                    (funct2, (0..64).contains(&v))
                }
            };
            if !ok {
                return Err(format!("{mn}: immediate {v} out of range"));
            }
            enc.push_c((4 << 13) | (((v as u32 >> 5) & 1) << 12) | (funct2 << 10) | ((rp as u32) << 7) | (((v as u32) & 0x1f) << 2) | 0x1);
        }
        "c.nop" => {
            expect_ops(ops, 0, mn)?;
            enc.push_c(0x0001);
        }
        "c.mv" => {
            let (rd, rs) = two_regs(ops, mn)?;
            enc.push_c(enc_cr(8, false, rd, rs));
        }
        "c.add" => {
            let (rd, rs) = two_regs(ops, mn)?;
            enc.push_c(enc_cr(9, false, rd, rs));
        }
        "c.jr" => {
            let rs = one_reg(ops, mn)?;
            enc.push_c(enc_cr(8, false, rs, 0));
        }
        "c.jalr" => {
            let rs = one_reg(ops, mn)?;
            enc.push_c(enc_cr(9, false, rs, 0));
        }
        "c.j" => {
            expect_ops(ops, 1, mn)?;
            let target = branch_target(ops[0].as_expr().unwrap(), ctx)?;
            emit_jal(enc, 0, target, ctx, relax_state)?;
        }
        "c.jal" => {
            expect_ops(ops, 1, mn)?;
            let target = branch_target(ops[0].as_expr().unwrap(), ctx)?;
            emit_jal(enc, 1, target, ctx, relax_state)?;
        }
        "c.beqz" | "c.bnez" => {
            let rs = one_reg(ops, mn)?;
            let target = branch_target(ops[1].as_expr().unwrap(), ctx)?;
            let funct3 = if mn == "c.beqz" { 0 } else { 1 };
            let (rs1, rs2) = (rs, 0);
            emit_branch(enc, funct3, rs1, rs2, target, ctx, relax_state)?;
        }
        "mul" | "mulh" | "mulhsu" | "mulhu" | "div" | "divu" | "rem" | "remu" | "mulw" | "divw" | "divuw" | "remw" | "remuw" => {
            let (rd, rs1, rs2) = three_regs(ops, mn)?;
            let (f3, opc) = match mn {
                "mul" | "mulw" => (0, if mn.ends_with('w') { OPC_OP + 8 } else { OPC_OP }),
                "mulh" => (1, OPC_OP),
                "mulhsu" => (2, OPC_OP),
                "mulhu" => (3, OPC_OP),
                "div" | "divw" => (4, if mn.ends_with('w') { OPC_OP + 8 } else { OPC_OP }),
                "divu" | "divuw" => (5, if mn.ends_with('w') { OPC_OP + 8 } else { OPC_OP }),
                "rem" | "remw" => (6, if mn.ends_with('w') { OPC_OP + 8 } else { OPC_OP }),
                _ => (7, if mn.ends_with('w') { OPC_OP + 8 } else { OPC_OP }),
            };
            enc.push(enc_r(1, rs2, rs1, f3, rd, opc));
        }
        "sret" => {
            expect_ops(ops, 0, mn)?;
            enc.push(0x10200073);
        }
        "mret" => {
            expect_ops(ops, 0, mn)?;
            enc.push(0x30200073);
        }
        // -- Floating point (F/D): kernel fpu.S and soft helpers. --
        _ if is_fp_mnemonic(mn) => {
            encode_fp_op(enc, mn, ops, ctx)?;
        }
        "frcsr" => {
            expect_ops(ops, 1, mn)?;
            let Operand::Reg(rd) = &ops[0] else { return Err(err_op(mn)) };
            let rd = *rd;
            enc.push((3 << 20) | (2 << 12) | ((rd as u32) << 7) | OPC_SYSTEM);
        }
        "fscsr" => {
            let (rd, rs) = match ops.as_slice() {
                [Operand::Reg(rs)] => (0u8, *rs),
                [Operand::Reg(rd), Operand::Reg(rs)] => (*rd, *rs),
                _ => return Err(err_op(mn)),
            };
            enc.push((3 << 20) | (1 << 12) | ((rs as u32) << 15) | ((rd as u32) << 7) | OPC_SYSTEM);
        }
        // Zba/Zbb/Zbs (kernel lib alternatives use these forms).
        "sh1add" | "sh2add" | "sh3add" | "sh1add.uw" | "sh2add.uw" | "sh3add.uw" => {
            let (rd, rs1, rs2) = three_regs(ops, mn)?;
            let f3 = match mn { "sh1add" | "sh1add.uw" => 2, "sh2add" | "sh2add.uw" => 4, _ => 6 };
            let opc = if mn.ends_with(".uw") { OPC_OP + 8 } else { OPC_OP };
            enc.push(enc_r(0x10, rs2, rs1, f3, rd, opc));
        }
        "pack" | "packh" | "packw" => {
            let (rd, rs1, rs2) = three_regs(ops, mn)?;
            let (f3, opc) = match mn {
                "pack" => (4, OPC_OP),
                "packh" => (7, OPC_OP),
                _ => (4, OPC_OP + 8),
            };
            enc.push(enc_r(0x04, rs2, rs1, f3, rd, opc));
        }
        "brev8" => {
            let (rd, rs) = two_regs(ops, mn)?;
            enc.push(enc_r(0x34, 7, rs, 5, rd, OPC_OP_IMM));
        }
        "clmul" | "clmulr" | "clmulh" => {
            let (rd, rs1, rs2) = three_regs(ops, mn)?;
            let f3 = match mn { "clmul" => 1, "clmulr" => 2, _ => 3 };
            enc.push(enc_r(0x05, rs2, rs1, f3, rd, OPC_OP));
        }
        "add.uw" => {
            let (rd, rs1, rs2) = three_regs(ops, mn)?;
            enc.push(enc_r(0x04, rs2, rs1, 0, rd, OPC_OP + 8));
        }
        "zext.w" => {
            let (rd, rs) = two_regs(ops, mn)?;
            enc.push(enc_r(0x04, 0, rs, 0, rd, OPC_OP + 8));
        }
        "slli.uw" => {
            let (rd, rs1) = two_regs(ops, mn)?;
            let v = match &ops[2] { Operand::Imm(e) => imm_const(&imm_val(e, ctx)?, mn)?, _ => return Err(err_op(mn)) };
            if !(0..32).contains(&v) {
                return Err(format!("{mn}: shift amount {v} out of range"));
            }
            enc.push(enc_r(0x04, v as u8, rs1, 1, rd, OPC_OP_IMM + 8));
        }
        "andn" | "orn" | "xnor" => {
            let (rd, rs1, rs2) = three_regs(ops, mn)?;
            let f3 = match mn { "andn" => 7, "orn" => 6, _ => 4 };
            enc.push(enc_r(0x20, rs2, rs1, f3, rd, OPC_OP));
        }
        "clz" | "ctz" | "cpop" | "clzw" | "ctzw" | "cpopw" => {
            let (rd, rs) = two_regs(ops, mn)?;
            let rs2f = match mn { "clz" | "clzw" => 0, "ctz" | "ctzw" => 1, _ => 2 };
            let opc = if mn.ends_with('w') { OPC_OP_IMM + 8 } else { OPC_OP_IMM };
            enc.push(enc_r(0x30, rs2f, rs, 1, rd, opc));
        }
        "rev8" => {
            let (rd, rs) = two_regs(ops, mn)?;
            let opc = if rv64 { OPC_OP_IMM } else { OPC_OP };
            enc.push(enc_r(0x35, 24, rs, 5, rd, opc));
        }
        "rol" | "ror" | "rolw" | "rorw" => {
            // GAS also accepts the immediate form under these names.
            if matches!(ops.get(2), Some(Operand::Imm(_))) {
                let (rd, rs1) = two_regs(ops, mn)?;
                let v = match &ops[2] {
                    Operand::Imm(e) => imm_const(&imm_val(e, ctx)?, mn)?,
                    _ => return Err(err_op(mn)),
                };
                let max = if mn.ends_with('w') { 32 } else { 64 };
                if !(0..max).contains(&v) {
                    return Err(format!("{mn}: shift amount {v} out of range"));
                }
                let f3 = if mn.starts_with("rol") { 1 } else { 5 };
                let opc = if mn.ends_with('w') { OPC_OP_IMM + 8 } else { OPC_OP_IMM };
                enc.push(enc_r(0x30, v as u8, rs1, f3, rd, opc));
                return Ok(());
            }
            let (rd, rs1, rs2) = three_regs(ops, mn)?;
            let f3 = if mn.starts_with("rol") { 1 } else { 5 };
            let opc = if mn.ends_with('w') { OPC_OP + 8 } else { OPC_OP };
            enc.push(enc_r(0x30, rs2, rs1, f3, rd, opc));
        }
        "rori" | "roriw" => {
            let (rd, rs1) = two_regs(ops, mn)?;
            let v = match &ops[2] { Operand::Imm(e) => imm_const(&imm_val(e, ctx)?, mn)?, _ => return Err(err_op(mn)) };
            let max = if mn.ends_with('w') { 32 } else { 64 };
            if !(0..max).contains(&v) {
                return Err(format!("{mn}: shift amount {v} out of range"));
            }
            let opc = if mn.ends_with('w') { OPC_OP_IMM + 8 } else { OPC_OP_IMM };
            enc.push(enc_r(0x30, v as u8, rs1, 5, rd, opc));
        }
        "orc.b" => {
            let (rd, rs) = two_regs(ops, mn)?;
            enc.push(enc_r(0x14, 7, rs, 5, rd, OPC_OP_IMM));
        }
        "zext.b" => {
            let (rd, rs) = two_regs(ops, mn)?;
            enc.push(enc_i(0xff, rs, 0x7, rd, OPC_OP_IMM));
        }
        "zext.h" => {
            let (rd, rs) = two_regs(ops, mn)?;
            enc.push(enc_r(0x04, 0, rs, 4, rd, OPC_OP + 8));
        }
        "sext.b" | "sext.h" => {
            let (rd, rs) = two_regs(ops, mn)?;
            let rs2f = if mn == "sext.b" { 4 } else { 5 };
            enc.push(enc_r(0x30, rs2f, rs, 1, rd, OPC_OP_IMM));
        }
        "sext.w" => {
            let (rd, rs) = two_regs(ops, mn)?;
            enc.push(enc_i(0, rs, 0, rd, OPC_OP_IMM + 8));
        }
        "min" | "max" | "minu" | "maxu" => {
            let (rd, rs1, rs2) = three_regs(ops, mn)?;
            let f3 = match mn { "min" => 4, "minu" => 5, "max" => 6, _ => 7 };
            enc.push(enc_r(0x05, rs2, rs1, f3, rd, OPC_OP));
        }
        "bset" | "bclr" | "binv" | "bext" => {
            // GAS also accepts the immediate form under these names.
            if matches!(ops.get(2), Some(Operand::Imm(_))) {
                let (rd, rs1) = two_regs(ops, mn)?;
                let v = match &ops[2] {
                    Operand::Imm(e) => imm_const(&imm_val(e, ctx)?, mn)?,
                    _ => return Err(err_op(mn)),
                };
                if !(0..64).contains(&v) {
                    return Err(format!("{mn}: bit index {v} out of range"));
                }
                let (f7, f3) = match mn { "bset" => (0x14, 1), "bclr" => (0x24, 1), "binv" => (0x34, 1), _ => (0x24, 5) };
                enc.push(enc_r(f7, v as u8, rs1, f3, rd, OPC_OP_IMM));
                return Ok(());
            }
            let (rd, rs1, rs2) = three_regs(ops, mn)?;
            let (f7, f3) = match mn { "bset" => (0x14, 1), "bclr" => (0x24, 1), "binv" => (0x34, 1), _ => (0x24, 5) };
            enc.push(enc_r(f7, rs2, rs1, f3, rd, OPC_OP));
        }
        "bseti" | "bclri" | "binvi" | "bexti" => {
            let (rd, rs1) = two_regs(ops, mn)?;
            let v = match &ops[2] { Operand::Imm(e) => imm_const(&imm_val(e, ctx)?, mn)?, _ => return Err(err_op(mn)) };
            if !(0..64).contains(&v) {
                return Err(format!("{mn}: bit index {v} out of range"));
            }
            let (f7, f3) = match mn { "bseti" => (0x14, 1), "bclri" => (0x24, 1), "binvi" => (0x34, 1), _ => (0x24, 5) };
            enc.push(enc_r(f7, v as u8, rs1, f3, rd, OPC_OP_IMM));
        }
        _ => {
            let amo = amo_fields(mn);
            match amo {
                Some((funct5, width)) => encode_amo(enc, funct5, width, aq, rl, ops.as_slice(), mn)?,
                None => return Err(format!("unknown or unsupported instruction `{mn}'")),
            }
        }
    }
    Ok(())
}

fn fp_fmt_of(s: &str) -> Option<u32> {
    match s {
        "s" => Some(0),
        "d" => Some(1),
        "h" => Some(2),
        "q" => Some(3),
        _ => None,
    }
}

fn is_fp_mnemonic(mn: &str) -> bool {
    let base = mn.split('.').next().unwrap_or(mn);
    matches!(
        base,
        "flw" | "fld" | "flh" | "flq" | "fsw" | "fsd" | "fsh" | "fsq" | "fmv" | "fadd" | "fsub" | "fmul" | "fdiv" | "fsqrt" | "fneg" | "fabs" | "fmin"
            | "fmax" | "fsgnj" | "fsgnjn" | "fsgnjx" | "feq" | "flt" | "fle" | "fge" | "fgt" | "fclass" | "fcvt" | "fmadd" | "fmsub" | "fnmadd" | "fnmsub"
    )
}

/// The first `n` operands as FP registers plus the optional trailing
/// rounding-mode operand (name or 0..7; absent = dyn = 7).
fn fp_operands(ops: &[Operand], mn: &str, n: usize) -> Result<(Vec<u8>, u32), String> {
    if ops.len() < n || ops.len() > n + 1 {
        return Err(err_op(mn));
    }
    let mut regs = Vec::new();
    for op in &ops[..n] {
        match op {
            Operand::FReg(r) => regs.push(*r),
            _ => return Err(format!("`{mn}': operands must be floating-point registers")),
        }
    }
    let rm = match ops.get(n) {
        None => 7,
        Some(Operand::Imm(Expr::Sym(name))) => match name.as_str() {
            "rne" => 0,
            "rtz" => 1,
            "rdn" => 2,
            "rup" => 3,
            "rmm" => 4,
            "dyn" => 7,
            _ => return Err(format!("{mn}: unknown rounding mode `{name}'")),
        },
        Some(Operand::Imm(Expr::Int(v))) if (0..=7).contains(v) => *v as u32,
        _ => return Err(err_op(mn)),
    };
    Ok((regs, rm))
}

fn encode_fp_op(enc: &mut Enc, mn: &str, ops: &[Operand], ctx: &EvalCtx) -> Result<(), String> {
    let parts: Vec<&str> = mn.split('.').collect();
    let base = parts[0];
    let fmt = |i: usize| -> Result<u32, String> { parts.get(i).and_then(|s| fp_fmt_of(s)).ok_or_else(|| err_op(mn)) };
    match base {
        "flw" | "fld" | "flh" | "flq" => {
            let rd = match ops[0] {
                Operand::FReg(r) => r,
                _ => return Err(err_op(mn)),
            };
            let f3 = match base {
                "flh" => 1,
                "flw" => 2,
                "fld" => 3,
                _ => 4,
            };
            match &ops[1] {
                Operand::Mem { base, disp } => {
                    let c = match disp.eval(ctx)? {
                        RValue::Const(c) => c,
                        _ => return Err(format!("{mn}: displacement must be constant")),
                    };
                    if !fits_signed(c, 12) {
                        return Err(format!("{mn}: displacement {c} out of range"));
                    }
                    enc.push(enc_i(c, *base, f3, rd, OPC_FP_LOAD));
                }
                Operand::Imm(e) => {
                    let temp = match ops.get(2) {
                        Some(Operand::Reg(r)) => *r,
                        _ => return Err(err_op(mn)),
                    };
                    let val = e.eval(ctx)?;
                    let here = ctx.cur_off;
                    emit_auipc(enc, temp, val, FieldLayout::RvPcrelHi20, ctx)?;
                    enc.push(enc_i(0, temp, f3, rd, OPC_FP_LOAD));
                    let lo = RValue::SectVal {
                        sect: ctx.cur_sect,
                        off: here,
                        sym: None,
                    };
                    enc.fixup(4, 4, lo, false, FieldLayout::RvPcrelLo12I);
                }
                _ => return Err(err_op(mn)),
            }
        }
        "fsw" | "fsd" | "fsh" | "fsq" => {
            let rs2 = match ops[0] {
                Operand::FReg(r) => r,
                _ => return Err(err_op(mn)),
            };
            let f3 = match base {
                "fsh" => 1,
                "fsw" => 2,
                "fsd" => 3,
                _ => 4,
            };
            match &ops[1] {
                Operand::Mem { base, disp } => {
                    let c = match disp.eval(ctx)? {
                        RValue::Const(c) => c,
                        _ => return Err(format!("{mn}: displacement must be constant")),
                    };
                    if !fits_signed(c, 12) {
                        return Err(format!("{mn}: displacement {c} out of range"));
                    }
                    enc.push(enc_s(c, rs2, *base, f3, OPC_FP_STORE));
                }
                Operand::Imm(e) => {
                    let temp = match ops.get(2) {
                        Some(Operand::Reg(r)) => *r,
                        _ => return Err(err_op(mn)),
                    };
                    let val = e.eval(ctx)?;
                    let here = ctx.cur_off;
                    emit_auipc(enc, temp, val, FieldLayout::RvPcrelHi20, ctx)?;
                    enc.push(enc_s(0, rs2, temp, f3, OPC_FP_STORE));
                    let lo = RValue::SectVal {
                        sect: ctx.cur_sect,
                        off: here,
                        sym: None,
                    };
                    enc.fixup(4, 4, lo, false, FieldLayout::RvPcrelLo12S);
                }
                _ => return Err(err_op(mn)),
            }
        }
        "fmv" => {
            // `w` in fmv.x.w/fmv.w.x is the single-precision fmt.
            let fmv_fmt = |s: &str| -> Option<u32> {
                match s {
                    "w" | "s" => Some(0),
                    "d" => Some(1),
                    "h" => Some(2),
                    "q" => Some(3),
                    _ => None,
                }
            };
            if parts.len() == 3 && parts[2] == "x" {
                let rd = match ops[0] {
                    Operand::FReg(r) => r,
                    _ => return Err(err_op(mn)),
                };
                let Operand::Reg(rs) = &ops[1] else { return Err(err_op(mn)) };
                let f = fmv_fmt(parts[1]).ok_or_else(|| err_op(mn))?;
                enc.push(enc_r(0x78 | f, 0, *rs, 0, rd, OPC_FP_OP));
            } else if parts.len() == 3 && parts[1] == "x" {
                let Operand::Reg(rd) = &ops[0] else { return Err(err_op(mn)) };
                let rs = match ops[1] {
                    Operand::FReg(r) => r,
                    _ => return Err(err_op(mn)),
                };
                let f = fmv_fmt(parts[2]).ok_or_else(|| err_op(mn))?;
                enc.push(enc_r(0x70 | f, 0, rs, 0, *rd, OPC_FP_OP));
            } else {
                let (rd, rs) = two_fregs(ops, mn)?;
                enc.push(enc_r(0x10 | fmt(1)?, rs, rs, 0, rd, OPC_FP_OP));
            }
        }
        "fadd" | "fsub" | "fmul" | "fdiv" => {
            let (regs, rm) = fp_operands(ops, mn, 3)?;
            let op = match base {
                "fadd" => 0,
                "fsub" => 1,
                "fmul" => 2,
                _ => 3,
            };
            enc.push(enc_r((op << 2) | fmt(1)?, regs[2], regs[1], rm, regs[0], OPC_FP_OP));
        }
        "fsqrt" => {
            let (regs, rm) = fp_operands(ops, mn, 2)?;
            enc.push(enc_r(0x2c | fmt(1)?, 0, regs[1], rm, regs[0], OPC_FP_OP));
        }
        "fneg" | "fabs" => {
            let (rd, rs) = two_fregs(ops, mn)?;
            if base == "fneg" {
                enc.push(enc_r(0x10 | fmt(1)?, rs, rs, 1, rd, OPC_FP_OP));
            } else {
                enc.push(enc_r(0x10 | fmt(1)?, rs, rs, 2, rd, OPC_FP_OP));
            }
        }
        "fsgnj" | "fsgnjn" | "fsgnjx" => {
            let (regs, _) = fp_operands(ops, mn, 3)?;
            let f3 = match base {
                "fsgnj" => 0,
                "fsgnjn" => 1,
                _ => 2,
            };
            enc.push(enc_r(0x10 | fmt(1)?, regs[2], regs[1], f3, regs[0], OPC_FP_OP));
        }
        "fmin" | "fmax" => {
            let (regs, _) = fp_operands(ops, mn, 3)?;
            let f3 = if base == "fmax" { 1 } else { 0 };
            enc.push(enc_r(0x14 | fmt(1)?, regs[2], regs[1], f3, regs[0], OPC_FP_OP));
        }
        "feq" | "flt" | "fle" | "fge" | "fgt" => {
            let Operand::Reg(rd) = &ops[0] else { return Err(err_op(mn)) };
            let (mut rs1, mut rs2) = match (&ops[1], &ops[2]) {
                (Operand::FReg(a), Operand::FReg(b)) => (*a, *b),
                _ => return Err(err_op(mn)),
            };
            if base == "fge" || base == "fgt" {
                std::mem::swap(&mut rs1, &mut rs2);
            }
            let f3 = match base {
                "feq" => 2,
                "flt" | "fgt" => 1,
                _ => 0,
            };
            enc.push(enc_r(0x50 | fmt(1)?, rs2, rs1, f3, *rd, OPC_FP_OP));
        }
        "fclass" => {
            let Operand::Reg(rd) = &ops[0] else { return Err(err_op(mn)) };
            let rs = match ops[1] {
                Operand::FReg(r) => r,
                _ => return Err(err_op(mn)),
            };
            enc.push(enc_r(0x70 | fmt(1)?, 0, rs, 1, *rd, OPC_FP_OP));
        }
        "fmadd" | "fmsub" | "fnmadd" | "fnmsub" => {
            let (regs, rm) = fp_operands(ops, mn, 4)?;
            let opc = match base {
                "fmadd" => 0x43,
                "fmsub" => 0x47,
                "fnmadd" => 0x4f,
                _ => 0x4b,
            };
            let word = ((regs[3] as u32) << 27)
                | (fmt(1)? << 25)
                | ((regs[2] as u32) << 20)
                | ((regs[1] as u32) << 15)
                | (rm << 12)
                | ((regs[0] as u32) << 7)
                | opc;
            enc.push(word);
        }
        "fcvt" => {
            let dst = parts[1];
            let src = parts[2];
            let int_ty = |s: &str| -> Result<u32, String> {
                Ok(match s {
                    "w" => 0,
                    "wu" => 1,
                    "l" => 2,
                    "lu" => 3,
                    _ => return Err(err_op(mn)),
                })
            };
            if let (Some(df), Some(sf)) = (fp_fmt_of(dst), fp_fmt_of(src)) {
                let (rd, rs) = two_fregs(ops, mn)?;
                // Narrowing to half rounds (rm operand allowed);
                // widening to double is exact (rm field fixed 0).
                let rm = if dst == "h" && src != "h" { fp_operands(ops, mn, 2)?.1 } else { 0 };
                enc.push(enc_r(0x20 | df, sf as u8, rs, rm, rd, OPC_FP_OP));
            } else if let Some(df) = fp_fmt_of(dst) {
                let rd = match ops[0] {
                    Operand::FReg(r) => r,
                    _ => return Err(err_op(mn)),
                };
                let Operand::Reg(rs) = &ops[1] else { return Err(err_op(mn)) };
                let rm = match ops.get(2) {
                    None => 7,
                    Some(op) => fp_rm_only(std::slice::from_ref(op), mn)?,
                };
                enc.push(enc_r(0x68 | df, int_ty(src)? as u8, *rs, rm, rd, OPC_FP_OP));
            } else if let Some(sf) = fp_fmt_of(src) {
                let Operand::Reg(rd) = &ops[0] else { return Err(err_op(mn)) };
                let rs = match ops[1] {
                    Operand::FReg(r) => r,
                    _ => return Err(err_op(mn)),
                };
                let rm = match ops.get(2) {
                    None => 7,
                    Some(op) => {
                        let dummy = [op.clone()];
                        fp_rm_only(&dummy, mn)?
                    }
                };
                enc.push(enc_r(0x60 | sf, int_ty(dst)? as u8, rs, rm, *rd, OPC_FP_OP));
            } else {
                return Err(err_op(mn));
            }
        }
        _ => return Err(format!("unknown or unsupported instruction `{mn}'")),
    }
    Ok(())
}

fn fp_rm_only(ops: &[Operand], mn: &str) -> Result<u32, String> {
    match ops.first() {
        Some(Operand::Imm(Expr::Sym(name))) => match name.as_str() {
            "rne" => Ok(0),
            "rtz" => Ok(1),
            "rdn" => Ok(2),
            "rup" => Ok(3),
            "rmm" => Ok(4),
            "dyn" => Ok(7),
            _ => Err(format!("{mn}: unknown rounding mode `{name}'")),
        },
        Some(Operand::Imm(Expr::Int(v))) if (0..=7).contains(v) => Ok(*v as u32),
        _ => Err(err_op(mn)),
    }
}

/// c.mv/c.add/c.sub/c.xor/c.or/c.and/c.subw/c.addw compression for the
/// 3-register forms.
fn compress_rtype(enc: &mut Enc, mn: &str, rd: u8, rs1: u8, rs2: u8) {
    if !is_rvc_wide(rd) || rd == 0 {
        return;
    }
    let fields = ((rd as u32) << 7) | ((rs2 as u32) << 2);
    // The c.sub/xor/or/and/subw/addw forms use 3-bit compressed
    // register fields: both registers must be in x8-x15 (masking
    // wider registers would silently change the register).
    let p_form = |base: u32| -> Option<u32> {
        let (rdp, rs2p) = (rvc_reg(rd)?, rvc_reg(rs2)?);
        Some(base | ((rdp as u32) << 7) | ((rs2p as u32) << 2))
    };
    let word = match mn {
        "add" if rs1 == 0 && rs2 != 0 => Some(0x8002 | fields), // c.mv
        "add" if rs1 == rd => Some(0x9002 | fields),            // c.add
        "sub" if rs1 == rd => p_form(0x8c01),
        "xor" if rs1 == rd => p_form(0x8c21),
        "or" if rs1 == rd => p_form(0x8c41),
        "and" if rs1 == rd => p_form(0x8c61),
        "subw" if rs1 == rd => p_form(0x9c01),
        "addw" if rs1 == rd => p_form(0x9c21),
        _ => None,
    };
    if let Some(w) = word {
        replace_with_compressed(enc, w);
    }
}

/// Replaces the trailing 4-byte word with a 2-byte compressed form.
fn replace_with_compressed(enc: &mut Enc, word: u32) {
    if enc.norvc {
        return;
    }
    let n = enc.bytes.len();
    if n < 4 {
        return;
    }
    enc.bytes.truncate(n - 4);
    enc.push_c(word);
}

fn split_ordering(mn: &str) -> (&str, bool, bool) {
    let mut aq = false;
    let mut rl = false;
    let mut rest = mn;
    for suffix in [".aqrl", ".aq", ".rl"] {
        if let Some(r) = rest.strip_suffix(suffix) {
            rest = r;
            match suffix {
                ".aqrl" => {
                    aq = true;
                    rl = true;
                }
                ".aq" => aq = true,
                _ => rl = true,
            }
            break;
        }
    }
    (rest, aq, rl)
}

fn amo_fields(mn: &str) -> Option<(u32, u32)> {
    let (base, width) = if let Some(b) = mn.strip_suffix(".d") {
        (b, 3u32)
    } else {
        (mn.strip_suffix(".w").unwrap_or(mn), 2u32)
    };
    let funct5 = match base {
        "lr" => 0x02,
        "sc" => 0x03,
        "amoswap" => 0x01,
        "amoadd" => 0x00,
        "amoxor" => 0x04,
        "amoand" => 0x0c,
        "amoor" => 0x08,
        "amomin" => 0x10,
        "amomax" => 0x14,
        "amominu" => 0x18,
        "amomaxu" => 0x1c,
        _ => return None,
    };
    Some((funct5, width))
}

fn encode_amo(enc: &mut Enc, funct5: u32, width: u32, aq: bool, rl: bool, ops: &[Operand], mn: &str) -> Result<(), String> {
    let opc = OPC_AMO;
    let f7 = (funct5 << 2) | ((aq as u32) << 1) | rl as u32;
    match ops {
        [Operand::Reg(rd), Operand::Mem { base, .. }] if funct5 == 0x02 => {
            enc.push(enc_r(f7, 0, *base, width, *rd, opc));
        }
        [Operand::Reg(rd), Operand::Reg(rs2), Operand::Mem { base, .. }] => {
            enc.push(enc_r(f7, *rs2, *base, width, *rd, opc));
        }
        _ => return Err(format!("`{mn}': bad operand forms")),
    }
    Ok(())
}

fn op_fields(mn: &str) -> Result<(u32, u32, u32), String> {
    Ok(match mn {
        "add" => (0x00, 0x0, OPC_OP),
        "sub" => (0x20, 0x0, OPC_OP),
        "sll" => (0x00, 0x1, OPC_OP),
        "slt" => (0x00, 0x2, OPC_OP),
        "sltu" => (0x00, 0x3, OPC_OP),
        "xor" => (0x00, 0x4, OPC_OP),
        "srl" => (0x00, 0x5, OPC_OP),
        "sra" => (0x20, 0x5, OPC_OP),
        "or" => (0x00, 0x6, OPC_OP),
        "and" => (0x00, 0x7, OPC_OP),
        "addw" => (0x00, 0x0, OPC_OP + 8),
        "subw" => (0x20, 0x0, OPC_OP + 8),
        "sllw" => (0x00, 0x1, OPC_OP + 8),
        "srlw" => (0x00, 0x5, OPC_OP + 8),
        "sraw" => (0x20, 0x5, OPC_OP + 8),
        _ => return Err("unreachable op_fields".into()),
    })
}

fn shift_fields(mn: &str, rv64: bool) -> Result<(u32, u32, u32), String> {
    Ok(match mn {
        "slli" => (0x00, 0x1, OPC_OP_IMM),
        "srli" => (0x00, 0x5, OPC_OP_IMM),
        "srai" => (0x20, 0x5, OPC_OP_IMM),
        "slliw" if rv64 => (0x00, 0x1, OPC_OP_IMM + 8),
        "srliw" if rv64 => (0x00, 0x5, OPC_OP_IMM + 8),
        "sraiw" if rv64 => (0x20, 0x5, OPC_OP_IMM + 8),
        _ => return Err(format!("{mn} requires RV64")),
    })
}

fn load_funct3(mn: &str, rv64: bool) -> Result<u32, String> {
    Ok(match mn {
        "lb" => 0,
        "lh" => 1,
        "lw" => 2,
        "ld" if rv64 => 3,
        "lbu" => 4,
        "lhu" => 5,
        "lwu" if rv64 => 6,
        _ => return Err(format!("{mn} not available on this ISA")),
    })
}

fn store_funct3(mn: &str) -> Result<u32, String> {
    Ok(match mn {
        "sb" => 0,
        "sh" => 1,
        "sw" => 2,
        "sd" => 3,
        _ => return Err("unreachable store_funct3".into()),
    })
}

/// CSR instructions, including the canonical aliases:
/// csrr rd, csr / csrw csr, rd / csrwi csr, uimm / ...
/// `fence` mask letters: i=8, o=4, r=2, w=1; plain integers too.
fn fence_mask(e: &Expr) -> Result<u32, String> {
    match e {
        Expr::Int(v) => Ok(*v as u32),
        Expr::Sym(name) => {
            let mut mask = 0u32;
            for c in name.bytes() {
                let bit = match c {
                    b'i' => 8,
                    b'o' => 4,
                    b'r' => 2,
                    b'w' => 1,
                    _ => return Err(format!("bad fence mask `{name}'")),
                };
                mask |= bit;
            }
            if mask == 0 {
                return Err(format!("bad fence mask `{name}'"));
            }
            Ok(mask)
        }
        _ => Err("fence operands must be constant masks".into()),
    }
}

fn encode_csr(enc: &mut Enc, mn: &str, ops: &[Operand]) -> Result<(), String> {
    // Counter/FP-rounding pseudos expand to plain csrrs/csrrsi forms.
    let pseudo: Option<(u32, bool)> = match mn {
        "rdcycle" => Some((0xc00, false)),
        "rdtime" => Some((0xc01, false)),
        "rdinstret" => Some((0xc02, false)),
        "rdcycleh" => Some((0xc80, false)),
        "rdtimeh" => Some((0xc81, false)),
        "rdinstreth" => Some((0xc82, false)),
        "frrm" => Some((0x002, false)),
        "frflags" => Some((0x001, false)),
        "fsrmi" => Some((0x002, true)),
        "fsflagsi" => Some((0x001, true)),
        _ => None,
    };
    if let Some((csr, imm_form)) = pseudo {
        // `fsrmi uimm` (no destination) writes x0.
        let rd = if imm_form && ops.len() == 1 { 0u8 } else { rd_of(ops)? };
        let word = if imm_form {
            let zop = if ops.len() == 1 { &ops[0] } else { &ops[1] };
            let Operand::Imm(Expr::Int(z)) = zop else { return Err(err_op(mn)) };
            if !(0..=31).contains(z) {
                return Err(format!("{mn}: zimm {z} out of range"));
            }
            enc_r(0, 0, *z as u8, 5, rd, OPC_SYSTEM)
        } else {
            enc_r(0, 0, 0, 2, rd, OPC_SYSTEM)
        };
        enc.push((word & !(0xfff << 20)) | (csr << 20));
        return Ok(());
    }
    if mn == "fsrm" || mn == "fsflags" {
        let csr = if mn == "fsrm" { 0x002 } else { 0x001 };
        let (rd, rs) = if ops.len() == 2 {
            (rd_of(ops)?, match &ops[1] {
                Operand::Reg(r) => *r,
                _ => return Err(err_op(mn)),
            })
        } else {
            expect_ops(ops, 1, mn)?;
            (0, match &ops[0] {
                Operand::Reg(r) => *r,
                _ => return Err(err_op(mn)),
            })
        };
        enc.push((csr << 20) | ((rs as u32) << 15) | (1 << 12) | ((rd as u32) << 7) | OPC_SYSTEM);
        return Ok(());
    }
    // Normalize aliases to (base, rd_arg_pos, rs_arg_pos, imm_form).
    let base_rd_rs: (&str, Option<usize>, Option<usize>) = match mn {
        "csrr" => ("csrrs", Some(0), None),
        "csrw" => ("csrrw", None, Some(1)),
        "csrs" => ("csrrs", None, Some(1)),
        "csrc" => ("csrrc", None, Some(1)),
        "csrwi" => ("csrrwi", None, Some(1)),
        "csrsi" => ("csrrsi", None, Some(1)),
        "csrcsi" => ("csrrci", None, Some(1)),
        "csrci" => ("csrrci", None, Some(1)),
        _ => (mn, Some(0), Some(2)),
    };
    let (base, rd, rs) = base_rd_rs;
    let (f3, imm_form) = match base {
        "csrrw" => (1u32, false),
        "csrrs" => (2, false),
        "csrrc" => (3, false),
        "csrrwi" => (5, true),
        "csrrsi" => (6, true),
        "csrrci" => (7, true),
        _ => return Err("unreachable csr base".into()),
    };
    let csr = match (rd, rs) {
        (Some(_), _) => csr_num(&ops[1])?,
        (None, Some(_)) => csr_num(&ops[0])?,
        _ => unreachable!(),
    };
    let zimm = |z: &i64| -> Result<u8, String> {
        if (0..=31).contains(z) {
            Ok(*z as u8)
        } else {
            Err(format!("{mn}: zimm {z} out of range"))
        }
    };
    // An immediate operand selects the `i` form (GAS accepts it for
    // the register mnemonics; GCC's `rK` constraints render both).
    let word = match (rd, rs) {
        (Some(_), Some(_)) => match &ops[2] {
            Operand::Reg(r) if !imm_form => enc_r(0, 0, *r, f3, rd_of(ops)?, OPC_SYSTEM),
            Operand::Imm(Expr::Int(z)) => enc_r(0, 0, zimm(z)?, if imm_form { f3 } else { f3 + 4 }, rd_of(ops)?, OPC_SYSTEM),
            _ => return Err(err_op(base)),
        },
        (Some(_), None) => enc_r(0, 0, 0, f3, rd_of(ops)?, OPC_SYSTEM),
        (None, Some(_)) => match &ops[1] {
            Operand::Reg(r) if !imm_form => enc_r(0, 0, *r, f3, 0, OPC_SYSTEM),
            Operand::Imm(Expr::Int(z)) => enc_r(0, 0, zimm(z)?, if imm_form { f3 } else { f3 + 4 }, 0, OPC_SYSTEM),
            _ => return Err(err_op(base)),
        },
        _ => unreachable!(),
    };
    enc.push((word & !(0xfff << 20)) | ((csr & 0xfff) << 20));
    Ok(())
}

// ---------------------------------------------------------------------
// Operand helpers
// ---------------------------------------------------------------------

fn expect_ops_min(ops: &[Operand], n: usize, mn: &str) -> Result<(), String> {
    crate::common::expect_ops_min(ops, n, mn)
}

fn expect_ops(ops: &[Operand], n: usize, mn: &str) -> Result<(), String> {
    crate::common::expect_ops(ops, n, mn)
}

fn one_reg(ops: &[Operand], mn: &str) -> Result<u8, String> {
    expect_ops_min(ops, 2, mn)?;
    match &ops[0] {
        Operand::Reg(r) => Ok(*r),
        _ => Err(format!("`{mn}': first operand must be a register")),
    }
}

fn two_regs(ops: &[Operand], mn: &str) -> Result<(u8, u8), String> {
    expect_ops_min(ops, 2, mn)?;
    match (&ops[0], &ops[1]) {
        (Operand::Reg(a), Operand::Reg(b)) => Ok((*a, *b)),
        _ => Err(format!("`{mn}': operands must be registers")),
    }
}

fn three_regs(ops: &[Operand], mn: &str) -> Result<(u8, u8, u8), String> {
    expect_ops(ops, 3, mn)?;
    match (&ops[0], &ops[1], &ops[2]) {
        (Operand::Reg(a), Operand::Reg(b), Operand::Reg(c)) => Ok((*a, *b, *c)),
        _ => Err(format!("`{mn}': operands must be registers")),
    }
}

fn two_fregs(ops: &[Operand], mn: &str) -> Result<(u8, u8), String> {
    expect_ops_min(ops, 2, mn)?;
    match (&ops[0], &ops[1]) {
        (Operand::FReg(a), Operand::FReg(b)) => Ok((*a, *b)),
        _ => Err(format!("`{mn}': operands must be floating-point registers")),
    }
}

fn three_fregs(ops: &[Operand], mn: &str) -> Result<(u8, u8, u8), String> {
    match ops {
        [Operand::FReg(a), Operand::FReg(b), Operand::FReg(c)] => Ok((*a, *b, *c)),
        [Operand::FReg(a), Operand::FReg(b)] => Ok((*a, *b, *b)),
        _ => Err(format!("`{mn}': operands must be floating-point registers")),
    }
}

fn rd_of(ops: &[Operand]) -> Result<u8, String> {
    match &ops[0] {
        Operand::Reg(r) => Ok(*r),
        _ => Err("first operand must be a register".into()),
    }
}

fn imm_val(e: &Expr, ctx: &EvalCtx) -> Result<Imm, String> {
    let (kind, val) = e.eval_mod(ctx)?;
    Ok(match (kind, val) {
        (None, RValue::Const(c)) => Imm::Const(c),
        (Some(ModKind::PcrelLo), val) => Imm::PcrelLo(val),
        (Some(ModKind::GotPcrelHi), val) => Imm::GotHi(val),
        (Some(ModKind::TlsDescHi), val) => Imm::TlsDescHi(val),
        (Some(k @ (ModKind::TlsDescLoadLo | ModKind::TlsDescAddLo | ModKind::TlsDescCall)), val) => Imm::TlsLo(k, val),
        (_kind, val) => Imm::Fix(val),
    })
}

fn imm_const(imm: &Imm, mn: &str) -> Result<i64, String> {
    match imm {
        Imm::Const(c) => Ok(*c),
        Imm::Fix(_) | Imm::PcrelLo(_) | Imm::GotHi(_) | Imm::TlsDescHi(_) | Imm::TlsLo(_, _) => Err(format!("`{mn}': immediate must be constant")),
    }
}

fn branch_target(e: &Expr, ctx: &EvalCtx) -> Result<Imm, String> {
    match e.eval(ctx)? {
        RValue::Const(c) => Ok(Imm::Const(c)),
        v => Ok(Imm::Fix(v)),
    }
}

/// CSR operand: name or number.
fn csr_num(op: &Operand) -> Result<u32, String> {
    match op {
        Operand::Imm(Expr::Int(v)) => {
            if !(0..=0xfff).contains(v) {
                return Err(format!("CSR number {v} out of range"));
            }
            Ok(*v as u32)
        }
        Operand::Imm(Expr::Sym(name)) => csr_by_name(name).ok_or_else(|| format!("unknown CSR `{name}'")),
        _ => Err("expected CSR name or number".into()),
    }
}

/// Common CSR names (subset of riscv-opc.h's DECLARE_CSR list).
fn csr_by_name(name: &str) -> Option<u32> {
    // Generated counter ranges: hpmcounterN (0xc03..=0xc1f),
    // mhpmcounterN (0xb03..=0xb1f), and their high halves.
    for (prefix, base) in [("hpmcounter", 0xc00u32), ("mhpmcounter", 0xb00u32)] {
        if let Some(rest) = name.strip_prefix(prefix) {
            let (num, hi) = match rest.strip_suffix('h') {
                Some(d) => (d, 0x80u32),
                None => (rest, 0u32),
            };
            if let Ok(n) = num.parse::<u32>()
                && (3..=31).contains(&n)
            {
                return Some(base + hi + n);
            }
        }
    }
    Some(match name {
        "ustatus" => 0x000,
        "uie" => 0x004,
        "utvec" => 0x005,
        "uscratch" => 0x040,
        "uepc" => 0x041,
        "ucause" => 0x042,
        "utval" => 0x043,
        "uip" => 0x044,
        "fflags" => 0x001,
        "frm" => 0x002,
        "fcsr" => 0x003,
        "cycle" => 0xc00,
        "time" => 0xc01,
        "instret" => 0xc02,
        "cycleh" => 0xc80,
        "timeh" => 0xc81,
        "instreth" => 0xc82,
        "sstatus" => 0x100,
        "sie" => 0x104,
        "stvec" => 0x105,
        "sscratch" => 0x140,
        "sepc" => 0x141,
        "scause" => 0x142,
        "stval" => 0x143,
        "sip" => 0x144,
        "senvcfg" => 0x10a,
        "scounteren" => 0x106,
        "stimecmp" => 0x14d,
        "vstart" => 0x008,
        "vxsat" => 0x009,
        "vxrm" => 0x00a,
        "vcsr" => 0x00f,
        "seed" => 0x015,
        "jvt" => 0x017,
        "satp" => 0x180,
        "mstatus" => 0x300,
        "misa" => 0x301,
        "medeleg" => 0x302,
        "mideleg" => 0x303,
        "mie" => 0x304,
        "mtvec" => 0x305,
        "mcounteren" => 0x306,
        "mscratch" => 0x340,
        "mepc" => 0x341,
        "mcause" => 0x342,
        "mtval" => 0x343,
        "mip" => 0x344,
        "menvcfg" => 0x30a,
        "mcycle" => 0xb00,
        "minstret" => 0xb02,
        "mcountinhibit" => 0x320,
        "mconfigptr" => 0xf15,
        "tselect" => 0x7a0,
        "tdata1" => 0x7a1,
        "tdata2" => 0x7a2,
        "tdata3" => 0x7a3,
        "dcsr" => 0x7b0,
        "dpc" => 0x7b1,
        "dscratch0" => 0x7b2,
        "dscratch1" => 0x7b3,
        "mvendorid" => 0xf11,
        "marchid" => 0xf12,
        "mimpid" => 0xf13,
        "mhartid" => 0xf14,
        "dscratch" => 0x7b2,
        "etrigger" => 0x7a1,
        "hcontext" => 0x6a8,
        "hcounteren" => 0x606,
        "hedeleg" => 0x602,
        "hedelegh" => 0x612,
        "henvcfg" => 0x60a,
        "henvcfgh" => 0x61a,
        "hgatp" => 0x680,
        "hgeie" => 0x607,
        "hgeip" => 0xe12,
        "hideleg" => 0x603,
        "hidelegh" => 0x613,
        "hie" => 0x604,
        "hip" => 0x644,
        "hstateen0" => 0x60c,
        "hstateen0h" => 0x61c,
        "hstateen1" => 0x60d,
        "hstateen1h" => 0x61d,
        "hstateen2" => 0x60e,
        "hstateen2h" => 0x61e,
        "hstateen3" => 0x60f,
        "hstateen3h" => 0x61f,
        "hstatus" => 0x600,
        "htimedelta" => 0x605,
        "htimedeltah" => 0x615,
        "htinst" => 0x64a,
        "htval" => 0x643,
        "hvictl" => 0x609,
        "hvien" => 0x608,
        "hvienh" => 0x618,
        "hvip" => 0x645,
        "hviph" => 0x655,
        "hviprio1" => 0x646,
        "hviprio1h" => 0x656,
        "hviprio2" => 0x647,
        "hviprio2h" => 0x657,
        "icount" => 0x7a1,
        "itrigger" => 0x7a1,
        "mcontext" => 0x7a8,
        "mcontrol" => 0x7a1,
        "mcontrol6" => 0x7a1,
        "mctrctl" => 0x34e,
        "mcyclecfg" => 0x321,
        "mcyclecfgh" => 0x721,
        "mcycleh" => 0xb80,
        "medelegh" => 0x312,
        "menvcfgh" => 0x31a,
        "mhpmevent10" => 0x32a,
        "mhpmevent10h" => 0x72a,
        "mhpmevent11" => 0x32b,
        "mhpmevent11h" => 0x72b,
        "mhpmevent12" => 0x32c,
        "mhpmevent12h" => 0x72c,
        "mhpmevent13" => 0x32d,
        "mhpmevent13h" => 0x72d,
        "mhpmevent14" => 0x32e,
        "mhpmevent14h" => 0x72e,
        "mhpmevent15" => 0x32f,
        "mhpmevent15h" => 0x72f,
        "mhpmevent16" => 0x330,
        "mhpmevent16h" => 0x730,
        "mhpmevent17" => 0x331,
        "mhpmevent17h" => 0x731,
        "mhpmevent18" => 0x332,
        "mhpmevent18h" => 0x732,
        "mhpmevent19" => 0x333,
        "mhpmevent19h" => 0x733,
        "mhpmevent20" => 0x334,
        "mhpmevent20h" => 0x734,
        "mhpmevent21" => 0x335,
        "mhpmevent21h" => 0x735,
        "mhpmevent22" => 0x336,
        "mhpmevent22h" => 0x736,
        "mhpmevent23" => 0x337,
        "mhpmevent23h" => 0x737,
        "mhpmevent24" => 0x338,
        "mhpmevent24h" => 0x738,
        "mhpmevent25" => 0x339,
        "mhpmevent25h" => 0x739,
        "mhpmevent26" => 0x33a,
        "mhpmevent26h" => 0x73a,
        "mhpmevent27" => 0x33b,
        "mhpmevent27h" => 0x73b,
        "mhpmevent28" => 0x33c,
        "mhpmevent28h" => 0x73c,
        "mhpmevent29" => 0x33d,
        "mhpmevent29h" => 0x73d,
        "mhpmevent3" => 0x323,
        "mhpmevent30" => 0x33e,
        "mhpmevent30h" => 0x73e,
        "mhpmevent31" => 0x33f,
        "mhpmevent31h" => 0x73f,
        "mhpmevent3h" => 0x723,
        "mhpmevent4" => 0x324,
        "mhpmevent4h" => 0x724,
        "mhpmevent5" => 0x325,
        "mhpmevent5h" => 0x725,
        "mhpmevent6" => 0x326,
        "mhpmevent6h" => 0x726,
        "mhpmevent7" => 0x327,
        "mhpmevent7h" => 0x727,
        "mhpmevent8" => 0x328,
        "mhpmevent8h" => 0x728,
        "mhpmevent9" => 0x329,
        "mhpmevent9h" => 0x729,
        "midelegh" => 0x313,
        "mieh" => 0x314,
        "minstretcfg" => 0x322,
        "minstretcfgh" => 0x722,
        "minstreth" => 0xb82,
        "miph" => 0x354,
        "mireg" => 0x351,
        "mireg2" => 0x352,
        "mireg3" => 0x353,
        "mireg4" => 0x355,
        "mireg5" => 0x356,
        "mireg6" => 0x357,
        "miselect" => 0x350,
        "mncause" => 0x742,
        "mnepc" => 0x741,
        "mnscratch" => 0x740,
        "mnstatus" => 0x744,
        "mscontext" => 0x7aa,
        "mseccfg" => 0x747,
        "mseccfgh" => 0x757,
        "mstateen0" => 0x30c,
        "mstateen0h" => 0x31c,
        "mstateen1" => 0x30d,
        "mstateen1h" => 0x31d,
        "mstateen2" => 0x30e,
        "mstateen2h" => 0x31e,
        "mstateen3" => 0x30f,
        "mstateen3h" => 0x31f,
        "mstatush" => 0x310,
        "mtinst" => 0x34a,
        "mtopei" => 0x35c,
        "mtopi" => 0xfb0,
        "mtval2" => 0x34b,
        "mvien" => 0x308,
        "mvienh" => 0x318,
        "mvip" => 0x309,
        "mviph" => 0x319,
        "pmpaddr0" => 0x3b0,
        "pmpaddr1" => 0x3b1,
        "pmpaddr10" => 0x3ba,
        "pmpaddr11" => 0x3bb,
        "pmpaddr12" => 0x3bc,
        "pmpaddr13" => 0x3bd,
        "pmpaddr14" => 0x3be,
        "pmpaddr15" => 0x3bf,
        "pmpaddr16" => 0x3c0,
        "pmpaddr17" => 0x3c1,
        "pmpaddr18" => 0x3c2,
        "pmpaddr19" => 0x3c3,
        "pmpaddr2" => 0x3b2,
        "pmpaddr20" => 0x3c4,
        "pmpaddr21" => 0x3c5,
        "pmpaddr22" => 0x3c6,
        "pmpaddr23" => 0x3c7,
        "pmpaddr24" => 0x3c8,
        "pmpaddr25" => 0x3c9,
        "pmpaddr26" => 0x3ca,
        "pmpaddr27" => 0x3cb,
        "pmpaddr28" => 0x3cc,
        "pmpaddr29" => 0x3cd,
        "pmpaddr3" => 0x3b3,
        "pmpaddr30" => 0x3ce,
        "pmpaddr31" => 0x3cf,
        "pmpaddr32" => 0x3d0,
        "pmpaddr33" => 0x3d1,
        "pmpaddr34" => 0x3d2,
        "pmpaddr35" => 0x3d3,
        "pmpaddr36" => 0x3d4,
        "pmpaddr37" => 0x3d5,
        "pmpaddr38" => 0x3d6,
        "pmpaddr39" => 0x3d7,
        "pmpaddr4" => 0x3b4,
        "pmpaddr40" => 0x3d8,
        "pmpaddr41" => 0x3d9,
        "pmpaddr42" => 0x3da,
        "pmpaddr43" => 0x3db,
        "pmpaddr44" => 0x3dc,
        "pmpaddr45" => 0x3dd,
        "pmpaddr46" => 0x3de,
        "pmpaddr47" => 0x3df,
        "pmpaddr48" => 0x3e0,
        "pmpaddr49" => 0x3e1,
        "pmpaddr5" => 0x3b5,
        "pmpaddr50" => 0x3e2,
        "pmpaddr51" => 0x3e3,
        "pmpaddr52" => 0x3e4,
        "pmpaddr53" => 0x3e5,
        "pmpaddr54" => 0x3e6,
        "pmpaddr55" => 0x3e7,
        "pmpaddr56" => 0x3e8,
        "pmpaddr57" => 0x3e9,
        "pmpaddr58" => 0x3ea,
        "pmpaddr59" => 0x3eb,
        "pmpaddr6" => 0x3b6,
        "pmpaddr60" => 0x3ec,
        "pmpaddr61" => 0x3ed,
        "pmpaddr62" => 0x3ee,
        "pmpaddr63" => 0x3ef,
        "pmpaddr7" => 0x3b7,
        "pmpaddr8" => 0x3b8,
        "pmpaddr9" => 0x3b9,
        "pmpcfg0" => 0x3a0,
        "pmpcfg1" => 0x3a1,
        "pmpcfg10" => 0x3aa,
        "pmpcfg11" => 0x3ab,
        "pmpcfg12" => 0x3ac,
        "pmpcfg13" => 0x3ad,
        "pmpcfg14" => 0x3ae,
        "pmpcfg15" => 0x3af,
        "pmpcfg2" => 0x3a2,
        "pmpcfg3" => 0x3a3,
        "pmpcfg4" => 0x3a4,
        "pmpcfg5" => 0x3a5,
        "pmpcfg6" => 0x3a6,
        "pmpcfg7" => 0x3a7,
        "pmpcfg8" => 0x3a8,
        "pmpcfg9" => 0x3a9,
        "scontext" => 0x5a8,
        "scountinhibit" => 0x120,
        "scountovf" => 0xda0,
        "sctrctl" => 0x14e,
        "sctrdepth" => 0x15f,
        "sctrstatus" => 0x14f,
        "sedeleg" => 0x102,
        "sideleg" => 0x103,
        "sieh" => 0x114,
        "siph" => 0x154,
        "sireg" => 0x151,
        "sireg2" => 0x152,
        "sireg3" => 0x153,
        "sireg4" => 0x155,
        "sireg5" => 0x156,
        "sireg6" => 0x157,
        "siselect" => 0x150,
        "srmcfg" => 0x181,
        "ssp" => 0x11,
        "sstateen0" => 0x10c,
        "sstateen1" => 0x10d,
        "sstateen2" => 0x10e,
        "sstateen3" => 0x10f,
        "stimecmph" => 0x15d,
        "stopei" => 0x15c,
        "stopi" => 0xdb0,
        "tcontrol" => 0x7a5,
        "textra32" => 0x7a3,
        "textra64" => 0x7a3,
        "tinfo" => 0x7a4,
        "tmexttrigger" => 0x7a1,
        "vl" => 0xc20,
        "vlenb" => 0xc22,
        "vsatp" => 0x280,
        "vscause" => 0x242,
        "vsctrctl" => 0x24e,
        "vsepc" => 0x241,
        "vsie" => 0x204,
        "vsieh" => 0x214,
        "vsip" => 0x244,
        "vsiph" => 0x254,
        "vsireg" => 0x251,
        "vsireg2" => 0x252,
        "vsireg3" => 0x253,
        "vsireg4" => 0x255,
        "vsireg5" => 0x256,
        "vsireg6" => 0x257,
        "vsiselect" => 0x250,
        "vsscratch" => 0x240,
        "vsstatus" => 0x200,
        "vstimecmp" => 0x24d,
        "vstimecmph" => 0x25d,
        "vstopei" => 0x25c,
        "vstopi" => 0xeb0,
        "vstval" => 0x243,
        "vstvec" => 0x205,
        "vtype" => 0xc21,
        "medelegh" => 0x312,
        _ => return None,
    })
}

// ---------------------------------------------------------------------
// Emitters (with automatic compression)
// ---------------------------------------------------------------------

/// addi rd, rs, imm with c.li / c.mv / c.addi / c.addi16sp / c.addi4spn
/// / c.nop compression.
fn emit_addi(enc: &mut Enc, rd: u8, rs1: u8, imm: Imm, _ctx: &EvalCtx) -> Result<(), String> {
    if !enc.norvc && let Imm::Const(c) = &imm {
        if rs1 == 0 && rd != 0 && fits_signed(*c, 6) {
            enc.push_c(enc_ci(2, rd, *c)); // c.li
            return Ok(());
        }
        if *c == 0 && rd != 0 && rs1 != 0 && is_rvc_wide(rs1) {
            enc.push_c(enc_cr(8, false, rd, rs1)); // c.mv
            return Ok(());
        }
        if rd == rs1 && rd != 0 && *c != 0 && fits_signed(*c, 6) {
            enc.push_c(enc_ci(0, rd, *c)); // c.addi
            return Ok(());
        }
        if rd == 0 && rs1 == 0 && *c == 0 {
            enc.push_c(0x0001); // c.nop
            return Ok(());
        }
        if rd == rs1 && rd == 2 && *c != 0 && *c % 16 == 0 && *c >= -512 && *c <= 496 {
            // c.addi16sp: nzimm[9] at bit 12, nzimm[8:4] scattered
            // over bits [4],[3],[5],[2],[6] (verified vs llvm-mc).
            let imm = *c as u32;
            let field = (((imm >> 9) & 1) << 12)
                | (((imm >> 4) & 1) << 6)
                | (((imm >> 5) & 1) << 2)
                | (((imm >> 6) & 1) << 5)
                | (((imm >> 7) & 1) << 3)
                | (((imm >> 8) & 1) << 4);
            enc.push_c((3 << 13) | ((2 as u32) << 7) | (field & 0x1fff) | OPC_C1);
            return Ok(());
        }
        if rs1 == 2
            && rd != 0
            && rd != 2
            && *c > 0
            && *c < 256
            && *c % 4 == 0
            && let Some(rp) = rvc_reg(rd)
        {
            // c.addi4spn
            let imm = *c as u32;
            let field = (((imm >> 4) & 3) << 11) | (((imm >> 6) & 0xf) << 7) | (((imm >> 2) & 1) << 6) | (((imm >> 3) & 1) << 5);
            enc.push_c(enc_ciw(0, rp, field));
            return Ok(());
        }
    }
    emit_i(enc, rd, rs1, imm, 0x0, OPC_OP_IMM)
}

/// andi with c.andi compression (CB format, *p regs).
fn emit_andi(enc: &mut Enc, rd: u8, rs1: u8, imm: Imm, _ctx: &EvalCtx) -> Result<(), String> {
    if !enc.norvc && let Imm::Const(c) = &imm
        && rd == rs1
        && fits_signed(*c, 6)
        && let Some(rp) = rvc_reg(rd)
    {
        // c.andi: CI with the andi funct2 tag at [11:10].
        let imm = *c as u32 & 0x3f;
        enc.push_c((4 << 13) | (0b10 << 10) | (((imm >> 5) & 1) << 12) | ((rp as u32) << 7) | ((imm & 0x1f) << 2) | OPC_C1);
        return Ok(());
    }
    emit_i(enc, rd, rs1, imm, 0x7, OPC_OP_IMM)
}

/// Generic I-type emit with a possible %lo fixup in the immediate.
fn emit_i(enc: &mut Enc, rd: u8, rs1: u8, imm: Imm, funct3: u32, opc: u32) -> Result<(), String> {
    match imm {
        Imm::Const(c) => {
            if !fits_signed(c, 12) {
                return Err(format!("immediate {c} does not fit in 12 bits"));
            }
            enc.push(enc_i(c, rs1, funct3, rd, opc));
        }
        Imm::PcrelLo(val) => {
            let RValue::SectVal { .. } = &val else {
                return Err("%pcrel_lo label must reference an auipc".into());
            };
            let word = enc_i(0, rs1, funct3, rd, opc);
            enc.push(word);
            enc.fixup(enc.bytes.len() - 4, 4, val, false, FieldLayout::RvPcrelLo12I);
        }
        Imm::Fix(val) => {
            let word = enc_i(0, rs1, funct3, rd, opc);
            enc.push(word);
            enc.fixup(enc.bytes.len() - 4, 4, val, false, FieldLayout::RvLo12I);
        }
        Imm::TlsLo(kind, val) => {
            let layout = match (kind, opc) {
                (ModKind::TlsDescAddLo, OPC_OP_IMM) => FieldLayout::RvTlsDescAdd12,
                (ModKind::TlsDescCall, OPC_JALR) => FieldLayout::RvTlsDescCall,
                _ => return Err("tlsdesc relocation modifier is not valid here".into()),
            };
            let word = enc_i(0, rs1, funct3, rd, opc);
            enc.push(word);
            enc.fixup(enc.bytes.len() - 4, 4, val, false, layout);
        }
        Imm::GotHi(_) | Imm::TlsDescHi(_) => {
            return Err("got/tlsdesc hi relocation modifier is not an immediate".into());
        }
    }
    Ok(())
}

fn emit_lui(enc: &mut Enc, rd: u8, val: RValue, pcrel: bool) -> Result<(), String> {
    match val {
        RValue::Const(c) => {
            // `lui`'s immediate is the 20-bit field itself (the loaded
            // value is sext20(c) << 12); c.lui covers sext-6 fields.
            let field = sext(c & 0xfffff, 20);
            let z = field & 0x3f;
            if !enc.norvc && rd != 0 && rd != 2 && z != 0 && sext(z, 6) == field {
                enc.push_c(enc_ci(3, rd, z));
            } else {
                enc.push(enc_u(field & 0xfffff, rd, OPC_LUI));
            }
        }
        v => {
            let word = enc_u(0, rd, OPC_LUI);
            enc.push(word);
            enc.fixup(enc.bytes.len() - 4, 4, v, pcrel, FieldLayout::RvHi20);
        }
    }
    Ok(())
}

/// For GOT/TLSDesc hi forms, an absolute `.set` symbol still needs
/// its relocation: recover the symbol reference the constant-folded
/// value lost.
fn got_symbol_val(e: &Expr, val: RValue, ctx: &EvalCtx) -> RValue {
    if !matches!(val, RValue::Const(_)) {
        return val;
    }
    let e = match e {
        Expr::Mod { inner, .. } => inner.as_ref(),
        other => other,
    };
    if let Expr::Sym(name) = e
        && let Some(sv) = ctx.syms.lookup(name)
        && sv.defined
        && sv.sect.is_none()
    {
        return RValue::ExternRef { sym: sv.index, off: sv.value };
    }
    val
}

fn emit_auipc(enc: &mut Enc, rd: u8, val: RValue, layout: FieldLayout, _ctx: &EvalCtx) -> Result<(), String> {
    match val {
        RValue::Const(c) if layout == FieldLayout::RvPcrelHi20 || layout == FieldLayout::RvHi20 => {
            enc.push(enc_u(c >> 12, rd, OPC_AUIPC));
        }
        RValue::Const(_) => {
            // GOT/TLSDesc hi forms keep a fixup even for absolute
            // constants so the %pcrel_lo pairing still resolves.
            let word = enc_u(0, rd, OPC_AUIPC);
            enc.push(word);
            enc.fixup(enc.bytes.len() - 4, 4, val, true, layout);
        }
        v => {
            let word = enc_u(0, rd, OPC_AUIPC);
            enc.push(word);
            enc.fixup(enc.bytes.len() - 4, 4, v, true, layout);
        }
    }
    Ok(())
}

/// The `addi rd, rd, %pcrel_lo(label)` half of a pcrel pair. The fixup's
/// value marks the auipc address; finalize pairs it with the HI20 fixup
/// there and emits R_RISCV_PCREL_LO12_I against an internal symbol.
fn emit_pcrel_lo(enc: &mut Enc, rd: u8, rs1: u8, auipc_off: i64, sect: usize, load: bool) -> Result<(), String> {
    // GOT pairs load the address from the GOT entry (`ld rd, lo(rd)`);
    // PC-relative pairs materialize it with `addi rd, rd, lo`.
    let word = if load { enc_i(0, rs1, 0x3, rd, OPC_LOAD) } else { enc_i(0, rs1, 0x0, rd, OPC_OP_IMM) };
    enc.bytes.extend_from_slice(&word.to_le_bytes());
    let val = RValue::SectVal { sect, off: auipc_off, sym: None };
    let layout = FieldLayout::RvPcrelLo12I;
    enc.fixup(enc.bytes.len() - 4, 4, val, false, layout);
    Ok(())
}

/// call/tail's jalr half: R_RISCV_CALL_PLT covers both words.
fn emit_call_jalr(enc: &mut Enc, rd: u8, rs1: u8, val: RValue) -> Result<(), String> {
    let word = enc_i(0, rs1, 0x0, rd, OPC_JALR);
    enc.push(word);
    enc.fixup(enc.bytes.len() - 8, 8, val, false, FieldLayout::RvCall);
    Ok(())
}

fn emit_jalr(enc: &mut Enc, rd: u8, rs1: u8, imm: Imm, _ctx: &EvalCtx) -> Result<(), String> {
    match &imm {
        Imm::Const(0) if !enc.norvc && rd == 0 && is_rvc_wide(rs1) => {
            enc.push_c(enc_cr(8, false, rs1, 0)); // c.jr rs
            return Ok(());
        }
        Imm::Const(0) if !enc.norvc && rd == 1 && is_rvc_wide(rs1) => {
            enc.push_c(enc_cr(9, false, rs1, 0)); // c.jalr rs
            return Ok(());
        }
        Imm::PcrelLo(_) => return Err("%pcrel_lo is not a jalr immediate".into()),
        _ => {}
    }
    emit_i(enc, rd, rs1, imm, 0x0, OPC_JALR)
}

fn emit_jal(enc: &mut Enc, rd: u8, target: Imm, ctx: &EvalCtx, relax_state: u8) -> Result<(), String> {
    // j -> c.j when rd == 0 and the displacement fits the CJ window.
    if !enc.norvc && rd == 0 && relax_state == 0 {
        match &target {
            Imm::Const(t) => {
                let d = *t - ctx.cur_off;
                if (d & 1) == 0 && fits_signed(d, 12) {
                    enc.push_c(enc_cj(5, d));
                    return Ok(());
                }
            }
            Imm::Fix(_) => {
                let word = enc_cj(5, 0);
                enc.bytes.extend_from_slice(&word.to_le_bytes()[..2]);
                enc.fixup(0, 2, branch_val(&target), true, FieldLayout::RvJal);
                return Ok(());
            }
            Imm::PcrelLo(_) | Imm::GotHi(_) | Imm::TlsDescHi(_) | Imm::TlsLo(_, _) => {}
        }
    }
    match target {
        Imm::Const(t) => {
            let d = t - ctx.cur_off;
            if (d & 1) != 0 || !fits_signed(d, 21) {
                return Err(format!("jal target {t} out of range or misaligned"));
            }
            enc.push(enc_j(d, rd, OPC_JAL));
        }
        Imm::Fix(val) => {
            let word = enc_j(0, rd, OPC_JAL);
            enc.push(word);
            enc.fixup(0, 4, val, true, FieldLayout::RvJal);
        }
        Imm::PcrelLo(_) => return Err("%pcrel_lo is not a jump target".into()),
        Imm::GotHi(_) | Imm::TlsDescHi(_) | Imm::TlsLo(_, _) => return Err("got/tlsdesc modifier is not a jump target".into()),
    }
    Ok(())
}

/// Branch emission with compression and relaxation:
/// - state 0 + beqz/bnez shape + compressed reg + in range: c.beqz/c.bnez,
/// - state < 2: B-type with a fixup (estimate patched, reloc emitted),
/// - state 2: inverted branch over `jal zero, target`.
fn emit_branch(enc: &mut Enc, funct3: u32, rs1: u8, rs2: u8, target: Imm, ctx: &EvalCtx, relax_state: u8) -> Result<(), String> {
    // Compressed forms exist only for beqz/bnez.
    if !enc.norvc && relax_state == 0 && funct3 <= 1 && rs2 == 0 {
        let c_funct = if funct3 == 0 { 6 } else { 7 };
        if let Some(rp) = rvc_reg(rs1) {
            match &target {
                Imm::Const(t) => {
                    let d = *t - ctx.cur_off;
                    if (d & 1) == 0 && fits_signed(d, 9) {
                        enc.push_c(enc_cb(c_funct, rp, d));
                        return Ok(());
                    }
                }
                Imm::Fix(_) => {
                    let word = enc_cb(c_funct, rp, 0);
                    enc.bytes.extend_from_slice(&word.to_le_bytes()[..2]);
                    enc.fixup(0, 2, branch_val(&target), true, FieldLayout::RvBranch);
                    return Ok(());
                }
                Imm::PcrelLo(_) | Imm::GotHi(_) | Imm::TlsDescHi(_) | Imm::TlsLo(_, _) => {}
            }
        }
    }
    if relax_state == 2 {
        // Far sequence. A branch with a compressed form inverts it over
        // a 4-byte `jal zero, target` (6 bytes total, like GNU as);
        // otherwise the inverted B-type opens the 8-byte form.
        let head: usize = if !enc.norvc && funct3 <= 1 && rs2 == 0 && rvc_reg(rs1).is_some() {
            let rp = rvc_reg(rs1).unwrap();
            let c_funct = if funct3 == 0 { 7 } else { 6 };
            enc.push_c(enc_cb(c_funct, rp, 6));
            2
        } else {
            enc.push(enc_b(8, rs2, rs1, funct3 ^ 1, OPC_BRANCH));
            4
        };
        match target {
            Imm::Const(t) => {
                let d = t - (ctx.cur_off + head as i64 + 4);
                if (d & 1) != 0 || !fits_signed(d, 21) {
                    return Err(format!("branch target {t} out of range"));
                }
                enc.push(enc_j(d, 0, OPC_JAL));
            }
            Imm::Fix(val) => {
                let word = enc_j(0, 0, OPC_JAL);
                enc.bytes.extend_from_slice(&word.to_le_bytes());
                enc.fixups.push(FixupReq {
                    at: head,
                    size: 4,
                    val,
                    pcrel: true,
                    field_kind: 0,
                    rel32s: false,
                    rel_base: head as u32,
                    layout: FieldLayout::RvJal,
                });
            }
            Imm::PcrelLo(_) => return Err("%pcrel_lo is not a branch target".into()),
        Imm::GotHi(_) | Imm::TlsDescHi(_) | Imm::TlsLo(_, _) => return Err("got/tlsdesc modifier is not a branch target".into()),
            Imm::GotHi(_) | Imm::TlsDescHi(_) | Imm::TlsLo(_, _) => return Err("got/tlsdesc modifier is not a branch target".into()),
        }
        return Ok(());
    }
    match target {
        Imm::Const(t) => {
            let d = t - ctx.cur_off;
            if (d & 1) != 0 || !fits_signed(d, 13) {
                return Err(format!("branch target {t} out of range or misaligned"));
            }
            enc.push(enc_b(d, rs2, rs1, funct3, OPC_BRANCH));
        }
        Imm::Fix(val) => {
            let word = enc_b(0, rs2, rs1, funct3, OPC_BRANCH);
            enc.push(word);
            enc.fixup(0, 4, val, true, FieldLayout::RvBranch);
        }
        Imm::PcrelLo(_) => return Err("%pcrel_lo is not a branch target".into()),
        Imm::GotHi(_) | Imm::TlsDescHi(_) | Imm::TlsLo(_, _) => return Err("got/tlsdesc modifier is not a branch target".into()),
    }
    Ok(())
}

fn branch_val(target: &Imm) -> RValue {
    match target {
        Imm::Fix(v) => *v,
        Imm::Const(c) => RValue::Const(*c),
        Imm::PcrelLo(_) | Imm::GotHi(_) | Imm::TlsDescHi(_) | Imm::TlsLo(_, _) => unreachable!("checked by the encoders"),
    }
}

/// Loads: `lw rd, imm(rs)` direct (with c.* compression); `lw rd, sym`
/// expands to auipc rd, %pcrel_hi(sym); lw rd, %pcrel_lo(here)(rd).
fn emit_load(enc: &mut Enc, rd: u8, op: &Operand, funct3: u32, ctx: &EvalCtx) -> Result<(), String> {
    match op {
        Operand::FReg(_) => return Err("load: floating-point register operand".into()),
        Operand::Mem { base, disp } => {
            match disp.eval_mod(ctx)? {
                (None, RValue::Const(c)) => {
                    if !fits_signed(c, 12) {
                        return Err(format!("load offset {c} out of range"));
                    }
                    enc.push(enc_i(c, *base, funct3, rd, OPC_LOAD));
                    compress_load(enc, rd, *base, c, funct3);
                }
                (Some(ModKind::Lo), v) => {
                    let word = enc_i(0, *base, funct3, rd, OPC_LOAD);
                    enc.bytes.extend_from_slice(&word.to_le_bytes());
                    enc.fixup(0, 4, v, false, FieldLayout::RvLo12I);
                }
                (Some(ModKind::PcrelLo), v) => {
                    let RValue::SectVal { .. } = &v else {
                        return Err("%pcrel_lo label must reference an auipc".into());
                    };
                    let word = enc_i(0, *base, funct3, rd, OPC_LOAD);
                    enc.bytes.extend_from_slice(&word.to_le_bytes());
                    enc.fixup(0, 4, v, false, FieldLayout::RvPcrelLo12I);
                }
                (Some(ModKind::TlsDescLoadLo), v) => {
                    let word = enc_i(0, *base, funct3, rd, OPC_LOAD);
                    enc.bytes.extend_from_slice(&word.to_le_bytes());
                    enc.fixup(0, 4, v, false, FieldLayout::RvTlsDescLoad12);
                }
                _ => return Err("load offset must be constant or %lo".into()),
            }
            Ok(())
        }
        Operand::Imm(e) => {
            // `lw rd, symbol` address-formation pseudo.
            let val = e.eval(ctx)?;
            let here = ctx.cur_off;
            emit_auipc(enc, rd, val, FieldLayout::RvPcrelHi20, ctx)?;
            let word = enc_i(0, rd, funct3, rd, OPC_LOAD);
            enc.push(word);
            let lo = RValue::SectVal {
                sect: ctx.cur_sect,
                off: here,
                sym: None,
            };
            enc.fixup(4, 4, lo, false, FieldLayout::RvPcrelLo12I);
            Ok(())
        }
        Operand::Reg(_) => Err("load needs a memory operand".into()),
    }
}

/// c.lwsp/c.ldsp/c.lw/c.ld compression for plain loads.
fn compress_load(enc: &mut Enc, rd: u8, base: u8, disp: i64, funct3: u32) {
    if rd == 0 {
        return;
    }
    match (funct3, base) {
        (2, 2) => {
            // c.lwsp: uimm[5]@[12], uimm[4:2]@[6:4], uimm[7:6]@[3:2].
            if disp >= 0 && (disp & 3) == 0 && disp < 256 {
                let u = disp as u32;
                let field = (((u >> 5) & 1) << 12) | (((u >> 2) & 7) << 4) | (((u >> 6) & 3) << 2);
                replace_with_compressed(enc, enc_ci2(2, rd, field));
            }
        }
        (3, 2) => {
            // c.ldsp: uimm[5]@[12], uimm[4:3]@[6:5], uimm[8:6]@[4:2].
            if disp >= 0 && (disp & 7) == 0 && disp < 512 {
                let u = disp as u32;
                let field = (((u >> 5) & 1) << 12) | (((u >> 3) & 3) << 5) | (((u >> 6) & 7) << 2);
                replace_with_compressed(enc, enc_ci2(3, rd, field));
            }
        }
        (2, 8..=15) => {
            // c.lw: uimm[5:3]@[12:10], uimm[2]@[6], uimm[6]@[5].
            if let (Some(rdp), Some(rs1p)) = (rvc_reg(rd), rvc_reg(base))
                && disp >= 0
                && (disp & 3) == 0
                && disp < 128
            {
                let u = disp as u32;
                let field = (((u >> 3) & 7) << 10) | (((u >> 2) & 1) << 6) | (((u >> 6) & 1) << 5);
                replace_with_compressed(enc, enc_cl(2, rdp, field, rs1p));
            }
        }
        (3, 8..=15) => {
            // c.ld: uimm[5:3]@[12:10], uimm[7:6]@[6:5].
            if let (Some(rdp), Some(rs1p)) = (rvc_reg(rd), rvc_reg(base))
                && disp >= 0
                && (disp & 7) == 0
                && disp < 256
            {
                let u = disp as u32;
                let field = (((u >> 3) & 7) << 10) | (((u >> 6) & 3) << 5);
                replace_with_compressed(enc, enc_cl(3, rdp, field, rs1p));
            }
        }
        _ => {}
    }
}

/// Stores: `sw rs2, imm(rs1)`; `sw rs2, sym, rt` expands via auipc rt.
fn emit_store(enc: &mut Enc, ops: &[Operand], funct3: u32, ctx: &EvalCtx) -> Result<(), String> {
    let Operand::Reg(rs2) = ops[0] else {
        return Err("store: first operand must be a register".into());
    };
    match &ops[1] {
        Operand::FReg(_) => return Err("store: floating-point register operand".into()),
        Operand::Mem { base, disp } => {
            match disp.eval_mod(ctx)? {
                (None, RValue::Const(c)) => {
                    if !fits_signed(c, 12) {
                        return Err(format!("store offset {c} out of range"));
                    }
                    enc.push(enc_s(c, rs2, *base, funct3, OPC_STORE));
                    compress_store(enc, rs2, *base, c, funct3);
                }
                (Some(ModKind::Lo), v) => {
                    let word = enc_s(0, rs2, *base, funct3, OPC_STORE);
                    enc.bytes.extend_from_slice(&word.to_le_bytes());
                    enc.fixup(0, 4, v, false, FieldLayout::RvLo12S);
                }
                (Some(ModKind::PcrelLo), v) => {
                    let RValue::SectVal { .. } = &v else {
                        return Err("%pcrel_lo label must reference an auipc".into());
                    };
                    let word = enc_s(0, rs2, *base, funct3, OPC_STORE);
                    enc.bytes.extend_from_slice(&word.to_le_bytes());
                    enc.fixup(0, 4, v, false, FieldLayout::RvPcrelLo12S);
                }
                _ => return Err("store offset must be constant or %lo".into()),
            }
            Ok(())
        }
        Operand::Imm(e) => {
            // `sw rs2, symbol[, rt]`: auipc rt, %pcrel_hi; sw rs2, %pcrel_lo(rt).
            let rt = match ops.get(2) {
                Some(Operand::Reg(r)) => *r,
                _ => {
                    if rs2 != 6 && rs2 != 0 {
                        6 // t1
                    } else {
                        5 // t0, keeps rs2 usable as the store source
                    }
                }
            };
            let val = e.eval(ctx)?;
            let here = ctx.cur_off;
            emit_auipc(enc, rt, val, FieldLayout::RvPcrelHi20, ctx)?;
            let word = enc_s(0, rs2, rt, funct3, OPC_STORE);
            enc.bytes.extend_from_slice(&word.to_le_bytes());
            enc.fixup(
                4,
                4,
                RValue::SectVal {
                    sect: ctx.cur_sect,
                    off: here,
                    sym: None,
                },
                false,
                FieldLayout::RvPcrelLo12S,
            );
            Ok(())
        }
        Operand::Reg(_) => Err("store needs a memory operand".into()),
    }
}

/// c.swsp/c.sdsp/c.sw/c.sd compression.
fn compress_store(enc: &mut Enc, rs2: u8, base: u8, disp: i64, funct3: u32) {
    match (funct3, base) {
        (2, 2) => {
            // c.swsp: uimm[5:2]@[12:9], uimm[7:6]@[8:7].
            if disp >= 0 && (disp & 3) == 0 && disp < 256 {
                let u = disp as u32;
                let field = (((u >> 2) & 0xf) << 9) | (((u >> 6) & 3) << 7);
                replace_with_compressed(enc, enc_css(6, rs2, field));
            }
        }
        (3, 2) => {
            // c.sdsp: uimm[5:3]@[12:10], uimm[8:6]@[9:7].
            if disp >= 0 && (disp & 7) == 0 && disp < 512 {
                let u = disp as u32;
                let field = (((u >> 3) & 7) << 10) | (((u >> 6) & 7) << 7);
                replace_with_compressed(enc, enc_css(7, rs2, field));
            }
        }
        (2, 8..=15) => {
            // c.sw: same field layout as c.lw.
            if let (Some(rsp), Some(rs1p)) = (rvc_reg(rs2), rvc_reg(base))
                && disp >= 0
                && (disp & 3) == 0
                && disp < 128
            {
                let u = disp as u32;
                let field = (((u >> 3) & 7) << 10) | (((u >> 2) & 1) << 6) | (((u >> 6) & 1) << 5);
                replace_with_compressed(enc, enc_cs(6, rsp, field, rs1p));
            }
        }
        (3, 8..=15) => {
            // c.sd: same field layout as c.ld.
            if let (Some(rsp), Some(rs1p)) = (rvc_reg(rs2), rvc_reg(base))
                && disp >= 0
                && (disp & 7) == 0
                && disp < 256
            {
                let u = disp as u32;
                let field = (((u >> 3) & 7) << 10) | (((u >> 6) & 3) << 5);
                replace_with_compressed(enc, enc_cs(7, rsp, field, rs1p));
            }
        }
        _ => {}
    }
}

// ---------------------------------------------------------------------
// li: the load_const recursion (gas/config/tc-riscv.c)
// ---------------------------------------------------------------------

fn load_const(enc: &mut Enc, reg: u8, value: i64, ctx: &EvalCtx, rv64: bool) -> Result<(), String> {
    // GNU as's load_const: split off the sign-extended low 12 bits, then
    // either lui+addiw the rest or recurse through slli chunks. RV32
    // constants truncate to 32 bits first.
    let value = if rv64 { value } else { value as i32 as i64 };
    let lower = sext(value, 12);
    let upper = value - lower;

    if rv64 && !is_sext_32bit(value) {
        let mut shift = 12u32;
        while (upper >> shift) & 1 == 0 {
            shift += 1;
        }
        let up = upper >> shift;
        load_const(enc, reg, up, ctx, rv64)?;
        enc.push(enc_r(0, (shift & 0x3f) as u8, reg, 0x1, reg, OPC_OP_IMM));
        if reg != 0 {
            let c = ((shift >> 5) << 12) | ((rd_field(reg)) << 7) | ((shift & 0x1f) << 2) | OPC_C2;
            replace_with_compressed(enc, c);
        }
        if lower != 0 {
            emit_addi(enc, reg, reg, Imm::Const(lower), ctx)?;
        }
    } else {
        if upper != 0 {
            emit_lui(enc, reg, RValue::Const((upper >> 12) & 0xfffff), false)?;
        }
        if lower != 0 || upper == 0 {
            let rs1 = if upper != 0 { reg } else { 0 };
            if rv64 {
                if rs1 == 0 {
                    // GAS keeps `addiw reg, zero, imm` uncompressed.
                    emit_i(enc, reg, 0, Imm::Const(lower), 0x0, OPC_OP_IMM + 8)?;
                } else if !enc.norvc && reg != 0 && fits_signed(lower, 6) {
                    enc.push_c(enc_ci(1, reg, lower)); // c.addiw
                } else {
                    emit_i(enc, reg, rs1, Imm::Const(lower), 0x0, OPC_OP_IMM + 8)?;
                }
            } else if rs1 == 0 {
                // GAS keeps load_const's x0-form addi uncompressed.
                emit_i(enc, reg, 0, Imm::Const(lower), 0x0, OPC_OP_IMM)?;
            } else {
                emit_addi(enc, reg, rs1, Imm::Const(lower), ctx)?;
            }
        }
    }
    Ok(())
}

fn rd_field(reg: u8) -> u32 {
    (reg as u32) & 0x1f
}

fn is_sext_32bit(v: i64) -> bool {
    (v & !0x7fff_ffff) == 0 || (v & !0x7fff_ffff) == !0x7fff_ffff
}

// ---------------------------------------------------------------------
// Finalization: fixup patching and relocation emission
// ---------------------------------------------------------------------

fn finalize_fixup(
    data: &mut [u8],
    f: &Fixup,
    hi_targets: &HashMap<(usize, i64), RValue>,
    symbols: &mut Vec<Symbol>,
    relocs: &mut Vec<Reloc>,
    relax_sym: usize,
) -> Result<(), Vec<String>> {
    match f.layout {
        FieldLayout::RvCall => {
            // call/tail: R_RISCV_CALL_PLT over both words + RELAX, with
            // GNU as's hi20 estimate pre-patched into the auipc.
            match &f.val {
                RValue::Const(_) => Err(vec!["call/tail target must be a symbol".into()]),
                v => {
                    let delta = sym_off(v) - f.offset;
                    let hi = ((delta + 0x800) >> 12) & 0xfffff;
                    patch_word(data, f.offset as usize, |w| {
                        let rd = ((w >> 7) & 0x1f) as u8;
                        enc_u(hi, rd, OPC_AUIPC)
                    });
                    let addend = push_reloc(relocs, symbols, f, v, R_RISCV_CALL_PLT);
                    push_relax(relocs, f, relax_sym, addend);
                    Ok(())
                }
            }
        }
        FieldLayout::RvBranch => {
            let width_bits = if f.size == 2 { 9 } else { 13 };
            match resolve_delta(f) {
                Some(d) if (d & 1) == 0 && fits_signed(d, width_bits) => {
                    patch_branch(data, f, d)?;
                    // GNU as keeps the relocation with the estimate
                    // pre-patched in the word.
                    if !matches!(f.val, RValue::Const(_)) {
                        let r_type = if f.size == 2 { R_RISCV_RVC_BRANCH } else { R_RISCV_BRANCH };
                        push_reloc(relocs, symbols, f, &f.val, r_type);
                    }
                    Ok(())
                }
                Some(d) => Err(vec![format!("branch displacement {d} out of range")]),
                None => {
                    // Unknown target (extern / other section): patch in
                    // GNU as's estimate, leave the relocation behind.
                    let est = est_delta(f);
                    patch_branch(data, f, est)?;
                    let r_type = if f.size == 2 { R_RISCV_RVC_BRANCH } else { R_RISCV_BRANCH };
                    push_reloc(relocs, symbols, f, &f.val, r_type);
                    Ok(())
                }
            }
        }
        FieldLayout::RvJal => {
            let width_bits = if f.size == 2 { 12 } else { 21 };
            match resolve_delta(f) {
                Some(d) if (d & 1) == 0 && fits_signed(d, width_bits) => {
                    if f.size == 2 {
                        let w = enc_cj(5, d);
                        data[f.offset as usize..f.offset as usize + 2].copy_from_slice(&w.to_le_bytes()[..2]);
                    } else {
                        patch_word(data, f.offset as usize, |w| {
                            let rd = ((w >> 7) & 0x1f) as u8;
                            enc_j(d, rd, OPC_JAL)
                        });
                    }
                    if !matches!(f.val, RValue::Const(_)) {
                        let r_type = if f.size == 2 { R_RISCV_RVC_JAL } else { R_RISCV_JAL };
                        push_reloc(relocs, symbols, f, &f.val, r_type);
                    }
                    Ok(())
                }
                Some(d) => Err(vec![format!("jal displacement {d} out of range")]),
                None => {
                    let est = est_delta(f);
                    if f.size == 2 {
                        let w = enc_cj(5, est);
                        data[f.offset as usize..f.offset as usize + 2].copy_from_slice(&w.to_le_bytes()[..2]);
                    } else {
                        patch_word(data, f.offset as usize, |w| {
                            let rd = ((w >> 7) & 0x1f) as u8;
                            enc_j(est, rd, OPC_JAL)
                        });
                    }
                    let r_type = if f.size == 2 { R_RISCV_RVC_JAL } else { R_RISCV_JAL };
                    push_reloc(relocs, symbols, f, &f.val, r_type);
                    Ok(())
                }
            }
        }
        FieldLayout::RvPcrelHi20 | FieldLayout::RvHi20 => match &f.val {
            RValue::Const(c) => {
                let imm20 = ((high_part(*c) >> 12) & 0xfffff) as u32;
                patch_word(data, f.offset as usize, |w| {
                    let rd = (w >> 7) & 0x1f;
                    let opc = w & 0x7f;
                    enc_u(imm20 as i64, rd as u8, opc)
                });
                Ok(())
            }
            v => {
                let rtype = if f.layout == FieldLayout::RvPcrelHi20 { R_RISCV_PCREL_HI20 } else { R_RISCV_HI20 };
                let addend = push_reloc(relocs, symbols, f, v, rtype);
                push_relax(relocs, f, relax_sym, addend);
                Ok(())
            }
        },
        FieldLayout::RvGotHi20 | FieldLayout::RvLaGotHi20 | FieldLayout::RvTlsDescHi20 => match &f.val {
            RValue::Const(c) => {
                let imm20 = ((high_part(*c) >> 12) & 0xfffff) as u32;
                patch_word(data, f.offset as usize, |w| {
                    let rd = (w >> 7) & 0x1f;
                    let opc = w & 0x7f;
                    enc_u(imm20 as i64, rd as u8, opc)
                });
                Ok(())
            }
            v => {
                let rtype = if f.layout == FieldLayout::RvTlsDescHi20 { R_RISCV_TLSDESC_HI20 } else { R_RISCV_GOT_HI20 };
                let addend = push_reloc(relocs, symbols, f, v, rtype);
                // User-written %got_pcrel_hi carries no RELAX marker;
                // la-generated GOT pairs and TLSDesc hi do.
                if f.layout != FieldLayout::RvGotHi20 {
                    push_relax(relocs, f, relax_sym, addend);
                }
                Ok(())
            }
        },
        FieldLayout::RvTlsDescLoad12 | FieldLayout::RvTlsDescAdd12 | FieldLayout::RvTlsDescCall => {
            // The imm12 estimate stays zero; the linker fills it from
            // the descriptor address at the named label.
            let rtype = match f.layout {
                FieldLayout::RvTlsDescLoad12 => R_RISCV_TLSDESC_LOAD_LO12,
                FieldLayout::RvTlsDescAdd12 => R_RISCV_TLSDESC_ADD_LO12,
                _ => R_RISCV_TLSDESC_CALL,
            };
            let addend = push_reloc(relocs, symbols, f, &f.val, rtype);
            push_relax(relocs, f, relax_sym, addend);
            Ok(())
        }
        FieldLayout::RvLo12I | FieldLayout::RvLo12S => finalize_lo12(data, f, symbols, relocs, relax_sym),
        FieldLayout::RvPcrelLo12I | FieldLayout::RvPcrelLo12S => {
            let RValue::SectVal { sect, off, sym } = &f.val else {
                return Err(vec!["internal error: bad pcrel_lo marker".into()]);
            };
            let Some(hi_val) = hi_targets.get(&(*sect, *off)) else {
                return Err(vec!["internal error: missing %pcrel_hi pair".into()]);
            };
            // lo = sign-adjusted low 12 bits of (hi_target - auipc_pc).
            // GNU as fills the estimate only when the hi target is a
            // local symbol in the same section; global and unresolved
            // (extern / other-section) targets keep zero.
            let hi_global = matches!(hi_val, RValue::SectVal { sym: Some(i), .. } if symbols.get(*i).is_some_and(|s| s.global || s.weak));
            let lo = if hi_global {
                0
            } else {
                match hi_val {
                    RValue::SectVal { sect: hs, .. } if *hs == f.section => {
                        let delta = sym_off(hi_val) - off;
                        ((delta + 0x800) & 0xfff) - 0x800
                    }
                    _ => 0,
                }
            };
            let is_i = f.layout == FieldLayout::RvPcrelLo12I;
            patch_lo12(data, f, lo, is_i)?;
            // R_RISCV_PCREL_LO12_I/S against the label the operand
            // named; `la`-style internal pairs have no such symbol and
            // get one placed at the auipc (GNU as's `.L0 `).
            let target = match sym {
                Some(i) => *i,
                None => intern_at(symbols, *sect, *off),
            };
            relocs.push(Reloc {
                section: f.section,
                offset: f.offset,
                size: f.size,
                pcrel: f.pcrel,
                addend: 0,
                target: Target::Symbol(target),
                r_type: if is_i { R_RISCV_PCREL_LO12_I } else { R_RISCV_PCREL_LO12_S },
                elf_type: 0,
            });
            push_relax(relocs, f, relax_sym, 0);
            Ok(())
        }
        FieldLayout::Flat => {
            match &f.val {
                RValue::Const(_) => Ok(()),
                RValue::AbsDiff { pos, neg } => {
                    // ADD/SUB relocation pair (GNU as's shape for
                    // cross-section differences in data directives).
                    let (add_ty, sub_ty) = match f.size {
                        4 => (R_RISCV_ADD32, R_RISCV_SUB32),
                        8 => (R_RISCV_ADD64, R_RISCV_SUB64),
                        _ => return Err(vec!["unsupported data relocation size".into()]),
                    };
                    let term = |t: &crate::expr::AbsTerm| -> (Target, i64) {
                        match (t.sect, t.sym) {
                            (Some(sect), _) => (Target::Section(sect), t.off),
                            (None, Some(i)) => {
                                let base = symbols.get(i).map(|s| s.value).unwrap_or(0);
                                (Target::Symbol(i), t.off - base)
                            }
                            (None, None) => (Target::Section(f.section), t.off),
                        }
                    };
                    let (pt, pa) = term(pos);
                    let (nt, na) = term(neg);
                    relocs.push(Reloc {
                        section: f.section,
                        offset: f.offset,
                        size: f.size,
                        pcrel: f.pcrel,
                        addend: pa,
                        target: pt,
                        r_type: add_ty,
                        elf_type: 0,
                    });
                    relocs.push(Reloc {
                        section: f.section,
                        offset: f.offset,
                        size: f.size,
                        pcrel: f.pcrel,
                        addend: na,
                        target: nt,
                        r_type: sub_ty,
                        elf_type: 0,
                    });
                    Ok(())
                }
                v => {
                    // Same-section targets resolve in place and keep
                    // their relocation; others stay zero.
                    if let RValue::SectVal { sect, .. } = v
                        && *sect == f.section
                    {
                        let val = sym_off(v);
                        let pos = f.offset as usize;
                        for i in 0..f.size as usize {
                            data[pos + i] = (val >> (i * 8)) as u8;
                        }
                    }
                    // 64-bit differences have no single PC-relative
                    // relocation: emit an ADD64/SUB64 pair (the
                    // subtrahend term is the place itself for the
                    // RelDiff forms).
                    if f.size == 8 && matches!(v, RValue::RelDiff { .. } | RValue::RelDiffExtern { .. }) {
                        push_reloc(relocs, symbols, f, v, R_RISCV_ADD64);
                        relocs.push(Reloc {
                            section: f.section,
                            offset: f.offset,
                            size: f.size,
                            pcrel: f.pcrel,
                            addend: f.offset,
                            target: Target::Section(f.section),
                            r_type: R_RISCV_SUB64,
                            elf_type: 0,
                        });
                        return Ok(());
                    }
                    let r_type = match (f.size, v) {
                        (4, RValue::RelDiff { .. } | RValue::RelDiffExtern { .. }) => R_RISCV_32_PCREL,
                        (4, _) => R_RISCV_32,
                        (8, _) => R_RISCV_64,
                        _ => return Err(vec!["unsupported data relocation size".into()]),
                    };
                    push_reloc(relocs, symbols, f, v, r_type);
                    Ok(())
                }
            }
        }
        _ => Err(vec!["internal error: unexpected fixup layout".into()]),
    }
}

fn finalize_lo12(data: &mut [u8], f: &Fixup, symbols: &mut [Symbol], relocs: &mut Vec<Reloc>, relax_sym: usize) -> Result<(), Vec<String>> {
    let is_i = f.layout == FieldLayout::RvLo12I;
    match &f.val {
        RValue::Const(c) => {
            patch_lo12(data, f, *c & 0xfff, is_i)?;
            Ok(())
        }
        v => {
            let rtype = if is_i { R_RISCV_LO12_I } else { R_RISCV_LO12_S };
            // GNU as pre-patches the field with its estimate.
            let est = sym_off(v) & 0xfff;
            patch_lo12(data, f, est, is_i)?;
            let addend = push_reloc(relocs, symbols, f, v, rtype);
            push_relax(relocs, f, relax_sym, addend);
            Ok(())
        }
    }
}

fn patch_lo12(data: &mut [u8], f: &Fixup, imm: i64, is_i: bool) -> Result<(), Vec<String>> {
    let pos = f.offset as usize;
    if is_i {
        patch_word(data, pos, |w| (w & !(0xfff << 20)) | (((imm as u32) & 0xfff) << 20));
    } else {
        patch_word(data, pos, |w| {
            let funct3 = (w >> 12) & 0x7;
            let rs2 = ((w >> 20) & 0x1f) as u8;
            let rs1 = ((w >> 15) & 0x1f) as u8;
            enc_s(imm, rs2, rs1, funct3, OPC_STORE)
        });
    }
    Ok(())
}

fn patch_branch(data: &mut [u8], f: &Fixup, d: i64) -> Result<(), Vec<String>> {
    let pos = f.offset as usize;
    if f.size == 2 {
        let (funct, rs1p) = {
            let lo = u16::from_le_bytes([data[pos], data[pos + 1]]);
            ((lo >> 13) & 0x7, ((lo >> 7) & 0x7) as u8)
        };
        let w = enc_cb(funct as u32, rs1p, d);
        data[pos..pos + 2].copy_from_slice(&w.to_le_bytes()[..2]);
    } else {
        patch_word(data, pos, |w| {
            let funct3 = (w >> 12) & 0x7;
            let rs2 = ((w >> 20) & 0x1f) as u8;
            let rs1 = ((w >> 15) & 0x1f) as u8;
            enc_b(d, rs2, rs1, funct3, OPC_BRANCH)
        });
    }
    Ok(())
}

fn patch_word(data: &mut [u8], at: usize, f: impl FnOnce(u32) -> u32) {
    let w = u32::from_le_bytes(data[at..at + 4].try_into().unwrap());
    data[at..at + 4].copy_from_slice(&f(w).to_le_bytes());
}

/// The displacement for pcrel fixups when it can be resolved statically.
fn resolve_delta(f: &Fixup) -> Option<i64> {
    if !f.pcrel {
        return None;
    }
    match &f.val {
        RValue::Const(c) => Some(*c),
        RValue::SectVal { sect, off, .. } if *sect == f.section => Some(off - f.pcrel_base()),
        _ => None,
    }
}

/// GNU as's in-place estimate for an unresolved pc-relative target:
/// the symbol value (0 for externs) relative to the field's base.
fn est_delta(f: &Fixup) -> i64 {
    match &f.val {
        RValue::ExternRef { off, .. } | RValue::SectVal { off, .. } | RValue::RelDiff { off, .. } | RValue::RelDiffExtern { off, .. } => off - f.pcrel_base(),
        RValue::AbsDiff { pos, neg } => (pos.off - neg.off) - f.pcrel_base(),
        RValue::Const(_) => 0,
    }
}

fn sym_off(v: &RValue) -> i64 {
    match v {
        RValue::Const(c) => *c,
        RValue::SectVal { off, .. } | RValue::RelDiff { off, .. } | RValue::RelDiffExtern { off, .. } => *off,
        RValue::ExternRef { off, .. } => *off,
        RValue::AbsDiff { pos, neg } => pos.off - neg.off,
    }
}

/// Interns a backend-synthesized local symbol at (sect, off), reusing
/// one if it already exists.
fn intern_at(symbols: &mut Vec<Symbol>, sect: usize, off: i64) -> usize {
    if let Some(i) = symbols.iter().position(|s| s.name == ".L0 " && s.sect == Some(sect) && s.value == off) {
        return i;
    }
    symbols.push(Symbol {
        name: ".L0 ".into(),
        defined: true,
        seen: true,
        extern_: false,
        local: false,
        global: false,
        weak: false,
        vis: 0,
        common: None,
        tls: false,
        size: 0,
        sect: Some(sect),
        value: off,
        alias_of: None,
    });
    symbols.len() - 1
}

/// Emits a relocation for `val` the way GNU as does: against the
/// referenced symbol (addend = value offset past it), falling back to
/// the section for unnamed section offsets. Returns the addend so
/// companion RELAX markers can carry it.
fn push_reloc(relocs: &mut Vec<Reloc>, symbols: &[Symbol], f: &Fixup, val: &RValue, r_type: u32) -> i64 {
    let (target, addend) = match val {
        RValue::ExternRef { sym, off } => {
            let base = symbols.get(*sym).map(|s| s.value).unwrap_or(0);
            (Target::Symbol(*sym), *off - base)
        }
        RValue::SectVal { off, sym: Some(i), .. } => {
            let base = symbols.get(*i).map(|s| s.value).unwrap_or(0);
            (Target::Symbol(*i), *off - base)
        }
        RValue::SectVal { sect, off, sym: None } => (Target::Section(*sect), *off),
        RValue::RelDiff { sect, off, .. } => (Target::Section(*sect), *off),
        RValue::RelDiffExtern { sym, off } => (Target::Symbol(*sym), *off),
        RValue::AbsDiff { .. } => panic!("glcc glasm: AbsDiff handled by the Flat finalizer pair emitter"),
        RValue::Const(_) => return 0,
    };
    relocs.push(Reloc {
        section: f.section,
        offset: f.offset,
        size: f.size,
        pcrel: f.pcrel,
        addend,
        target,
        r_type,
        elf_type: 0,
    });
    addend
}

fn push_relax(relocs: &mut Vec<Reloc>, f: &Fixup, relax_sym: usize, addend: i64) {
    relocs.push(Reloc {
        section: f.section,
        offset: f.offset,
        size: 0,
        pcrel: false,
        addend,
        target: Target::Symbol(relax_sym),
        r_type: R_RISCV_RELAX,
        elf_type: 0,
    });
}
