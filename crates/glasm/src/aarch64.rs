//! AArch64 backend: fixed 32-bit instructions, core integer set.
//!
//! Behaviors matched against GNU as (binutils 2.44, native aarch64):
//! - `mov rd, #imm` immediate selection: movz, then movn, then a
//!   logical immediate (orr/orn); immediates needing more than one
//!   instruction are rejected, like gas,
//! - auto-ldur/stur: `ldr [x, #off]` uses the scaled imm12 form only
//!   when 0 <= off < 4096*size and off % size == 0, the unscaled imm9
//!   form otherwise,
//! - relocation policy: same-section branches resolve in place with no
//!   relocation; everything else (externs, other sections, adrp) keeps
//!   an unpatched field and relocates against the section for local
//!   symbols,
//! - relocation types: JUMP26/CALL26/CONDBR19/TSTBR14 for branches,
//!   ADR_PREL_LO21/ADR_PREL_PG_HI21 (+ GOT_PAGE) for adr/adrp,
//!   ADD_ABS_LO12_NC for `add :lo12:`, LDSTn_ABS_LO12_NC for scaled
//!   `ldr/str :lo12:`, ABS32/ABS64 for data.
//!
//! Not yet supported: literal pools (`ldr =expr`), branch relaxation
//! (out-of-range displacements error), FP/SIMD.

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
    R_AARCH64_ABS32, R_AARCH64_ABS64, R_AARCH64_ADD_ABS_LO12_NC, R_AARCH64_ADR_GOT_PAGE, R_AARCH64_ADR_PREL_LO21, R_AARCH64_ADR_PREL_PG_HI21, R_AARCH64_CALL26, R_AARCH64_CONDBR19,
    R_AARCH64_JUMP26, R_AARCH64_LD64_GOT_LO12_NC, R_AARCH64_LDST8_ABS_LO12_NC, R_AARCH64_LDST16_ABS_LO12_NC, R_AARCH64_LDST32_ABS_LO12_NC, R_AARCH64_LDST64_ABS_LO12_NC,
    R_AARCH64_LD_PREL_LO19, R_AARCH64_MOVW_SABS_G1, R_AARCH64_MOVW_SABS_G2, R_AARCH64_MOVW_UABS_G0, R_AARCH64_MOVW_UABS_G0_NC, R_AARCH64_MOVW_UABS_G1,
    R_AARCH64_MOVW_UABS_G1_NC,
    R_AARCH64_MOVW_UABS_G2, R_AARCH64_MOVW_UABS_G2_NC, R_AARCH64_MOVW_UABS_G3, R_AARCH64_PREL32, R_AARCH64_PREL64, R_AARCH64_TSTBR14,
};
use object::{Architecture, Endianness};

// ---------------------------------------------------------------------
// Operand model
// ---------------------------------------------------------------------

/// One AArch64 instruction.
#[derive(Clone, Debug)]
pub struct Insn {
    pub mnemonic: String,
    pub operands: Vec<Operand>,
    pub line: u32,
}

/// Register 31: in add/sub (imm) and mov it is sp, in everything else
/// xzr/wzr; the parser tags which spelling was used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegKind {
    Plain,
    Sp,
    Zr,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reg {
    pub num: u8,
    pub wide: bool,
    pub kind: RegKind,
}

impl Reg {
    /// Register field value (sp and xzr both encode as 31).
    fn field(self) -> u8 {
        self.num
    }
    fn plain(num: u8, wide: bool) -> Reg {
        Reg { num, wide, kind: RegKind::Plain }
    }
}

/// Shift/extend suffix on a register operand: `x1, lsl #3`,
/// `w2, sxtw #1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShiftKind {
    Lsl,
    Lsr,
    Asr,
    Ror,
    Uxtw,
    Sxtw,
    Uxtx,
    Sxtx,
    Uxtb,
    Uxth,
    Sxtb,
    Sxth,
}

impl ShiftKind {
    fn from_name(name: &str) -> Option<ShiftKind> {
        Some(match name {
            "lsl" => ShiftKind::Lsl,
            "lsr" => ShiftKind::Lsr,
            "asr" => ShiftKind::Asr,
            "ror" => ShiftKind::Ror,
            "uxtw" => ShiftKind::Uxtw,
            "sxtw" => ShiftKind::Sxtw,
            "uxtx" => ShiftKind::Uxtx,
            "sxtx" => ShiftKind::Sxtx,
            "uxtb" => ShiftKind::Uxtb,
            "uxth" => ShiftKind::Uxth,
            "sxtb" => ShiftKind::Sxtb,
            "sxth" => ShiftKind::Sxth,
            _ => return None,
        })
    }

    fn is_extend(self) -> bool {
        matches!(
            self,
            ShiftKind::Uxtb | ShiftKind::Uxth | ShiftKind::Uxtw | ShiftKind::Sxtb | ShiftKind::Sxth | ShiftKind::Sxtw | ShiftKind::Uxtx | ShiftKind::Sxtx
        )
    }

    /// The 2-bit shift field of the shifted-register group, or the
    /// 3-bit option field of the extended-register group.
    fn field(self) -> u32 {
        match self {
            ShiftKind::Lsl => 0b00,
            ShiftKind::Lsr => 0b01,
            ShiftKind::Asr => 0b10,
            ShiftKind::Ror => 0b11,
            ShiftKind::Uxtb => 0b000,
            ShiftKind::Uxth => 0b001,
            ShiftKind::Uxtw => 0b010,
            ShiftKind::Uxtx => 0b011,
            ShiftKind::Sxtb => 0b100,
            ShiftKind::Sxth => 0b101,
            ShiftKind::Sxtw => 0b110,
            ShiftKind::Sxtx => 0b111,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemMode {
    Offset,
    PreIndex,
    PostIndex,
}

#[derive(Clone, Debug)]
pub enum MemOff {
    /// Displacement expression (possibly `:lo12:`-modified).
    Expr(Expr),
    /// Register index with extend/shift suffix: `[x1, x2, lsl #3]`.
    /// The amount is `None` when no `#n` was written (GNU as sets the
    /// S bit from whether the amount was written, even for `#0`).
    RegIndex(Reg, ShiftKind, Option<i64>),
}

/// A load/store operand.
#[derive(Clone, Debug)]
pub struct MemOp {
    pub base: Reg,
    pub off: Option<MemOff>,
    pub mode: MemMode,
}

#[derive(Clone, Debug)]
pub enum Operand {
    Reg(Reg),
    /// Immediate with an optional `lsl #n` suffix (add/sub imm12, the
    /// movz/movk family).
    Imm {
        expr: Expr,
        lsl: Option<Expr>,
    },
    /// Register with a shift/extend suffix.
    Shifted {
        reg: Reg,
        kind: ShiftKind,
        amount: Expr,
    },
    /// FP/SIMD scalar register (`s0`/`d0`/`q0`): number and log2
    /// of the access size in bytes (2/3/4).
    VecReg(u8, u8),
    /// Literal-pool operand (`ldr x8, =expr`): the address rides in
    /// an 8-byte pool entry appended to the section at assembly time.
    LitPool(Expr),
    Mem(MemOp),
}

#[cfg(feature = "text-asm")]
pub fn parse_insn(g: &[GTok], line_no: u32, lineno: usize, numlabels: &crate::gas::NumLabels, aliases: &crate::gas::RegAliases) -> Result<crate::insn::Stmt, String> {
    let mut t = GToks { g, pos: 0 };
    let GTok::Ident(mn) = t.bump().ok_or("expected instruction")? else {
        return Err("expected instruction".into());
    };
    let mnemonic = mn.to_ascii_lowercase();
    let mut operands = Vec::new();
    if t.pos < t.g.len() {
        loop {
            operands.push(parse_operand(&mut t, lineno, numlabels, aliases)?);
            if !t.eat_punct(",") {
                break;
            }
            // `, lsl #3` / `, sxtw` style suffixes are terminal.
            if let Some(kind) = t.peek_shift() {
                if matches!(operands.last(), Some(Operand::Imm { .. })) {
                    if kind != ShiftKind::Lsl {
                        return Err(format!("`{kind:?}' suffix is not valid on immediates"));
                    }
                    t.bump();
                    let lsl = t.a64_expr(lineno, numlabels)?;
                    match operands.last_mut() {
                        Some(Operand::Imm { lsl: slot, .. }) => *slot = Some(lsl),
                        _ => unreachable!(),
                    }
                    break;
                }
                let reg = match operands.last() {
                    Some(Operand::Reg(r)) => *r,
                    _ => return Err(format!("`{kind:?}' suffix needs a register operand")),
                };
                t.bump();
                let amount = if t.peek_is_imm_or_expr() {
                    t.a64_expr(lineno, numlabels)?
                } else if kind.is_extend() {
                    Expr::Int(0)
                } else {
                    return Err("expected shift amount".into());
                };
                *operands.last_mut().unwrap() = Operand::Shifted { reg, kind, amount };
                break;
            }
            if t.peek_is_lsl() {
                // `lsl #n` on an immediate (movz/movk/movn, add/sub imm).
                t.bump();
                let lsl = t.a64_expr(lineno, numlabels)?;
                match operands.last_mut() {
                    Some(Operand::Imm { lsl: slot, .. }) => *slot = Some(lsl),
                    _ => return Err("`lsl' suffix is only valid on immediates".into()),
                }
                break;
            }
        }
    }
    if t.pos != t.g.len() {
        return Err("junk after instruction operands".into());
    }
    Ok(crate::insn::Stmt::Insn(crate::arch::Insn::Aarch64(Insn {
        mnemonic,
        operands,
        line: line_no,
    })))
}

/// Register names: x/w0..30, fp/lr, sp/wsp, xzr/wzr. Bare register
/// names shadow symbols in operand position, like GNU as.
#[cfg(feature = "text-asm")]
fn reg(name: &str) -> Option<Reg> {
    let lower = name.to_ascii_lowercase();
    if let Some(rest) = lower.strip_prefix('x') {
        if let Ok(n) = rest.parse::<u8>() {
            return (n <= 30).then_some(Reg::plain(n, true));
        }
        if rest == "zr" {
            return Some(Reg {
                num: 31,
                wide: true,
                kind: RegKind::Zr,
            });
        }
        return None;
    }
    if let Some(rest) = lower.strip_prefix('w') {
        if let Ok(n) = rest.parse::<u8>() {
            return (n <= 30).then_some(Reg::plain(n, false));
        }
        if rest == "sp" {
            return Some(Reg {
                num: 31,
                wide: false,
                kind: RegKind::Sp,
            });
        }
        if rest == "zr" {
            return Some(Reg {
                num: 31,
                wide: false,
                kind: RegKind::Zr,
            });
        }
        return None;
    }
    match lower.as_str() {
        "sp" => Some(Reg {
            num: 31,
            wide: true,
            kind: RegKind::Sp,
        }),
        "wsp" => Some(Reg {
            num: 31,
            wide: false,
            kind: RegKind::Sp,
        }),
        "fp" => Some(Reg::plain(29, true)),
        "lr" => Some(Reg::plain(30, true)),
        _ => None,
    }
}

/// Packed register-alias encoding for the shared `RegAliases` map:
/// register number in bits[7:0], `wide` at bit 8, `RegKind` at
/// bits[17:16] (Plain=0, Sp=1, Zr=2). Only the AArch64 operand
/// parser interprets the packed form.
#[cfg(feature = "text-asm")]
pub(crate) fn alias_number(name: &str) -> Option<i32> {
    let r = reg(name)?;
    let kind = match r.kind {
        RegKind::Plain => 0,
        RegKind::Sp => 1,
        RegKind::Zr => 2,
    };
    Some(r.num as i32 | ((r.wide as i32) << 8) | (kind << 16))
}

#[cfg(feature = "text-asm")]
fn reg_or_alias(name: &str, aliases: &crate::gas::RegAliases) -> Option<Reg> {
    if let Some(r) = reg(name) {
        return Some(r);
    }
    let v = *aliases.get(name)?;
    Some(Reg {
        num: (v & 0xff) as u8,
        wide: (v >> 8) & 1 == 1,
        kind: match (v >> 16) & 3 {
            1 => RegKind::Sp,
            2 => RegKind::Zr,
            _ => RegKind::Plain,
        },
    })
}

/// FP/SIMD scalar register spelling (`s0`..`s31`, `d0`.., `q0`..)
/// to (number, log2 access size in bytes).
#[cfg(feature = "text-asm")]
fn vec_reg(name: &str) -> Option<(u8, u8)> {
    let (prefix, digits) = name.split_at(1.min(name.len()));
    if digits.is_empty() || !digits.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let n: u8 = digits.parse().ok()?;
    if n > 31 {
        return None;
    }
    match prefix {
        "b" => Some((n, 0)),
        "h" => Some((n, 1)),
        "s" => Some((n, 2)),
        "d" => Some((n, 3)),
        "q" => Some((n, 4)),
        _ => None,
    }
}

#[cfg(feature = "text-asm")]
fn parse_operand(t: &mut GToks, lineno: usize, numlabels: &crate::gas::NumLabels, aliases: &crate::gas::RegAliases) -> Result<Operand, String> {
    // Literal-pool form (`=expr`, optionally `#=expr`).
    {
        let mut probe = t.pos;
        if matches!(t.g.get(probe), Some(GTok::Imm)) {
            probe += 1;
        }
        if matches!(t.g.get(probe), Some(GTok::Punct("="))) {
            t.pos = probe + 1;
            let (expr, _) = t.expr_opt(lineno, numlabels)?;
            return Ok(Operand::LitPool(expr));
        }
    }
    match t.peek() {
        Some(GTok::Punct("[")) => parse_mem(t, lineno, numlabels, aliases).map(Operand::Mem),
        Some(GTok::Ident(n)) => {
            if let Some(r) = reg_or_alias(n, aliases) {
                // Bare register names shadow symbols in operand position.
                t.bump();
                Ok(Operand::Reg(r))
            } else if let Some(v) = vec_reg(n) {
                t.bump();
                Ok(Operand::VecReg(v.0, v.1))
            } else {
                let (expr, _had_hash) = t.expr_opt(lineno, numlabels)?;
                Ok(Operand::Imm { expr, lsl: None })
            }
        }
        _ => {
            let (expr, _had_hash) = t.expr_opt(lineno, numlabels)?;
            Ok(Operand::Imm { expr, lsl: None })
        }
    }
}

/// `[base]`, `[base, off]`, `[base, off]!`, `[base], off`,
/// `[base, reg, lsl #3]`.
#[cfg(feature = "text-asm")]
fn parse_mem(t: &mut GToks, lineno: usize, numlabels: &crate::gas::NumLabels, aliases: &crate::gas::RegAliases) -> Result<MemOp, String> {
    if !t.eat_punct("[") {
        return Err("expected `['".into());
    }
    let base = match t.bump() {
        Some(GTok::Ident(n)) => reg_or_alias(n, aliases).ok_or_else(|| format!("unknown register `{n}'"))?,
        _ => return Err("expected base register".into()),
    };
    let mut off = None;
    if t.eat_punct(",") {
        off = Some(parse_mem_off(t, lineno, numlabels, aliases)?);
    }
    if !t.eat_punct("]") {
        return Err("expected `]'".into());
    }
    if t.eat_punct("!") {
        // `[x0]!` is pre-index with a zero offset (GNU as accepts it).
        let off = off.or(Some(MemOff::Expr(Expr::Int(0))));
        return Ok(MemOp {
            base,
            off,
            mode: MemMode::PreIndex,
        });
    }
    if t.eat_punct(",") {
        let post = t.a64_expr(lineno, numlabels)?;
        return Ok(MemOp {
            base,
            off: Some(MemOff::Expr(post)),
            mode: MemMode::PostIndex,
        });
    }
    Ok(MemOp { base, off, mode: MemMode::Offset })
}

#[cfg(feature = "text-asm")]
fn parse_mem_off(t: &mut GToks, lineno: usize, numlabels: &crate::gas::NumLabels, aliases: &crate::gas::RegAliases) -> Result<MemOff, String> {
    // `:lo12:`-style modifiers lex as `:` `name` `:`.
    if let Some(GTok::Punct(":")) = t.peek() {
        let e = t.a64_expr(lineno, numlabels)?;
        return Ok(MemOff::Expr(e));
    }
    if let Some(GTok::Ident(n)) = t.peek()
        && reg_or_alias(n, aliases).is_some()
    {
        let r = reg_or_alias(n, aliases).unwrap();
        t.bump();
        let mut kind = ShiftKind::Lsl;
        let mut amount = None;
        if t.eat_punct(",") {
            let Some(GTok::Ident(sk)) = t.bump() else {
                return Err("expected shift/extend suffix".into());
            };
            kind = ShiftKind::from_name(&sk.to_ascii_lowercase()).ok_or_else(|| format!("unknown shift `{sk}'"))?;
            if t.peek_is_imm_or_expr() {
                let e = t.a64_expr(lineno, numlabels)?;
                amount = Some(match e {
                    Expr::Int(v) => v,
                    _ => return Err("register index shift amount must be constant".into()),
                });
            }
        }
        return Ok(MemOff::RegIndex(r, kind, amount));
    }
    let e = t.a64_expr(lineno, numlabels)?;
    Ok(MemOff::Expr(e))
}

// ---------------------------------------------------------------------
// Operand expressions (the token cursor itself lives in gas::cursor):
// `#` immediates, `:mod:` prefixes, `[`/`]` memory syntax.
// ---------------------------------------------------------------------

#[cfg(feature = "text-asm")]
impl GToks<'_> {
    fn peek_shift(&self) -> Option<ShiftKind> {
        if let Some(GTok::Ident(n)) = self.peek()
            && let Some(k) = ShiftKind::from_name(&n.to_ascii_lowercase())
        {
            return Some(k);
        }
        None
    }

    fn peek_is_lsl(&self) -> bool {
        matches!(self.peek(), Some(GTok::Ident(n)) if n.eq_ignore_ascii_case("lsl"))
    }

    fn peek_is_imm_or_expr(&self) -> bool {
        matches!(self.peek(), Some(GTok::Imm) | Some(GTok::Int(_)) | Some(GTok::Ident(_)))
    }

    /// Expression up to the next `,`, `]` or register; `#` immediate
    /// markers are transparent; a leading `:mod:` becomes Expr::Mod.
    fn a64_expr(&mut self, lineno: usize, numlabels: &crate::gas::NumLabels) -> Result<Expr, String> {
        let (e, _) = self.expr_opt(lineno, numlabels)?;
        Ok(e)
    }

    fn expr_opt(&mut self, lineno: usize, numlabels: &crate::gas::NumLabels) -> Result<(Expr, bool), String> {
        let mut had_hash = false;
        if matches!(self.peek(), Some(GTok::Imm)) {
            had_hash = true;
            self.pos += 1;
        }
        let mut toks = Vec::new();
        // `:lo12:`-style modifiers.
        if matches!(self.peek(), Some(GTok::Punct(":"))) {
            self.pos += 1;
            let Some(GTok::Ident(name)) = self.bump() else {
                return Err("expected relocation modifier after `:'".into());
            };
            let kind = match name.as_str() {
                "lo12" => ModKind::Lo12,
                "got" => ModKind::Got,
                "got_lo12" => ModKind::GotLo12,
                "abs_g0_nc" => ModKind::AbsG0Nc,
                "abs_g1_nc" => ModKind::AbsG1Nc,
                "abs_g2_nc" => ModKind::AbsG2Nc,
                "abs_g3" => ModKind::AbsG3,
                "abs_g0" => ModKind::AbsG0,
                "abs_g1" => ModKind::AbsG1,
                "abs_g2" => ModKind::AbsG2,
                "abs_g1_s" => ModKind::AbsG1S,
                "abs_g2_s" => ModKind::AbsG2S,
                _ => return Err(format!("unknown relocation modifier `:{name}:'")),
            };
            if !self.eat_punct(":") {
                return Err("expected `:' after relocation modifier".into());
            }
            let mut inner_toks = Vec::new();
            self.collect_expr_toks(&mut inner_toks, lineno, numlabels)?;
            let inner = eval_expr_toks(inner_toks)?;
            return Ok((Expr::Mod { kind, inner: Box::new(inner) }, had_hash));
        }
        self.collect_expr_toks(&mut toks, lineno, numlabels)?;
        Ok((eval_expr_toks(toks)?, had_hash))
    }

    fn collect_expr_toks(&mut self, toks: &mut Vec<crate::parse::Tok>, lineno: usize, numlabels: &crate::gas::NumLabels) -> Result<(), String> {
        while let Some(tok) = self.peek() {
            match tok {
                GTok::Punct(",") | GTok::Punct("]") => break,
                GTok::BigInt(_) | GTok::Float(_) | GTok::FloatBits(..) => break,
                GTok::Reg(_) => break,
                GTok::Ident(n) => {
                    // GAS's `.` (current location) maps onto `$`, as
                    // in the shared statement-expression path.
                    if n == "." {
                        toks.push(crate::parse::Tok::Punct("$"));
                    } else {
                        toks.push(crate::parse::Tok::Ident(n.clone()));
                    }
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
                GTok::Punct(p) => {
                    toks.push(crate::parse::Tok::Punct(p));
                    self.pos += 1;
                }
                GTok::Imm => {
                    self.pos += 1;
                }
                GTok::Star => {
                    toks.push(crate::parse::Tok::Punct("*"));
                    self.pos += 1;
                }
                GTok::Str(_) => break,
            }
        }
        if toks.is_empty() {
            return Err("expected expression".into());
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------
// Encoding: format constructors
// ---------------------------------------------------------------------

fn sf(wide: bool) -> u32 {
    if wide { 1 << 31 } else { 0 }
}

/// Arithmetic (imm / shifted-reg / extended-reg) group bases.
fn arith_base(wide: bool, is_sub: bool, sets_flags: bool) -> u32 {
    let mut w = sf(wide) | 0b01011 << 24;
    if is_sub {
        w |= 1 << 30;
    }
    if sets_flags {
        w |= 1 << 29;
    }
    w
}

/// ADD/SUB (immediate): sh[22], imm12[21:10].
fn add_imm_word(wide: bool, is_sub: bool, sets_flags: bool, sh: u32, imm: u32, rn: u8, rd: u8) -> u32 {
    let mut w = sf(wide) | 0b100010 << 23;
    if is_sub {
        w |= 1 << 30;
    }
    if sets_flags {
        w |= 1 << 29;
    }
    w | sh << 22 | imm << 10 | (rn as u32) << 5 | rd as u32
}

/// ADD/SUB (shifted register): shift[23:22], N[21]=0.
/// ADD/SUB (extended register): N[21]=1, option[15:13], imm3[12:10].
fn arith_reg_word(wide: bool, is_sub: bool, sets_flags: bool, shift_field: u32, is_extend: bool, rm: u8, amount: u32, rn: u8, rd: u8) -> u32 {
    let base = arith_base(wide, is_sub, sets_flags);
    if is_extend {
        base | 1 << 21 | shift_field << 13 | (amount & 7) << 10 | (rm as u32) << 16 | (rn as u32) << 5 | rd as u32
    } else {
        base | shift_field << 22 | amount << 10 | (rm as u32) << 16 | (rn as u32) << 5 | rd as u32
    }
}

/// Logical (shifted register): opc at [30:29], N at [21].
fn logical_reg_word(wide: bool, opc: u32, n: bool, shift: u32, rm: u8, imm6: u32, rn: u8, rd: u8) -> u32 {
    sf(wide) | opc << 29 | 0b01010 << 24 | shift << 22 | (n as u32) << 21 | (rm as u32) << 16 | imm6 << 10 | (rn as u32) << 5 | rd as u32
}

/// Logical (immediate): opc[30:29], N[22], immr[21:16], imms[15:10].
fn logical_imm_word(wide: bool, opc: u32, n: u32, immr: u32, imms: u32, rn: u8, rd: u8) -> u32 {
    sf(wide) | opc << 29 | 0b100100 << 23 | n << 22 | immr << 16 | imms << 10 | (rn as u32) << 5 | rd as u32
}

/// Move wide: opc at [30:29] (movn=00, movz=10, movk=11), hw[22:21].
fn movw_word(wide: bool, opc: u32, hw: u32, imm16: u32, rd: u8) -> u32 {
    sf(wide) | opc << 29 | 0b100101 << 23 | hw << 21 | imm16 << 5 | rd as u32
}

const NOP: u32 = 0xd503201f;

struct Enc {
    bytes: Vec<u8>,
    fixups: Vec<FixupReq>,
}

impl Enc {
    fn push(&mut self, word: u32) {
        self.bytes.extend_from_slice(&word.to_le_bytes());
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

pub struct A64Backend;

impl Backend for A64Backend {
    fn encode(&self, insn: &crate::arch::Insn, ctx: &EvalCtx, _relax_state: u8) -> Result<Encoded, String> {
        let crate::arch::Insn::Aarch64(a) = insn else {
            return Err("not an AArch64 instruction".into());
        };
        let mut enc = Enc {
            bytes: Vec::new(),
            fixups: Vec::new(),
        };
        encode_one(&mut enc, a, ctx)?;
        Ok(Encoded {
            bytes: enc.bytes,
            fixups: enc.fixups,
        })
    }

    fn finalize_all(&self, sections: &mut [Section], symbols: &mut Vec<Symbol>, fixups: Vec<Fixup>, relocs: &mut Vec<Reloc>) -> Result<(), Vec<String>> {
        let mut errors = Vec::new();
        for f in &fixups {
            if let Err(msgs) = finalize_fixup(&mut sections[f.section].data, f, symbols, relocs) {
                errors.extend(msgs);
            }
        }
        if errors.is_empty() { Ok(()) } else { Err(errors) }
    }

    fn relax_step(&self, _fixup: &Fixup, _delta: i64, _state: u8) -> Option<u8> {
        None
    }

    fn object_arch(&self) -> Architecture {
        Architecture::Aarch64
    }

    fn endianness(&self) -> Endianness {
        Endianness::Little
    }

    fn text_fill(&self) -> &'static [u8] {
        &[0x1f, 0x20, 0x03, 0xd5] // nop
    }

    fn align_pad(&self, pad: i64, after_insn: bool, cur_off: i64) -> Vec<u8> {
        // GNU as: right after an instruction the pad is all NOPs;
        // after data the partial first instruction slot is zeros
        // and only whole slots are NOPs.
        let pad = pad.max(0) as usize;
        let pat = self.text_fill();
        if after_insn {
            let base = cur_off.rem_euclid(4) as usize;
            return (0..pad).map(|i| pat[(base + i) % pat.len()]).collect();
        }
        let mut out = vec![0u8; pad];
        let first = (4 - cur_off.rem_euclid(4) as usize) % 4;
        let mut slot = first;
        while slot + 4 <= pad {
            out[slot..slot + 4].copy_from_slice(pat);
            slot += 4;
        }
        out
    }
}

fn encode_one(enc: &mut Enc, insn: &Insn, ctx: &EvalCtx) -> Result<(), String> {
    let mn = insn.mnemonic.as_str();
    let ops = &insn.operands;

    // Dot-less conditional-branch aliases (`bne`, `beq`, ...): GNU as
    // accepts them alongside `b.ne`.
    if mn.len() > 1
        && mn.starts_with('b')
        && let Some(cond) = cond_code(&mn[1..])
    {
        expect_ops(ops, 1, mn)?;
        return emit_branch(enc, ops, Some(cond), false, ctx);
    }

    // b.cond / other dotted suffixes.
    if let Some(cond_name) = mn.strip_prefix("b.") {
        let cond = cond_code(cond_name).ok_or_else(|| format!("unknown condition `{cond_name}'"))?;
        expect_ops(ops, 1, mn)?;
        return emit_branch(enc, ops, Some(cond), false, ctx);
    }

    match mn {
        "nop" => {
            expect_ops(ops, 0, mn)?;
            enc.push(NOP);
        }
        "add" | "adds" | "sub" | "subs" => {
            let is_sub = mn == "sub" || mn == "subs";
            let sets_flags = mn.starts_with("adds") || mn.starts_with("subs");
            arith(enc, mn, ops, ctx, is_sub, sets_flags, 0)?;
        }
        "cmp" => arith(enc, mn, ops, ctx, true, true, 31)?,
        "cmn" => arith(enc, mn, ops, ctx, false, true, 31)?,
        "neg" | "negs" => {
            expect_ops(ops, 2, mn)?;
            let rd = reg_of(&ops[0], mn)?;
            let is_sub = true;
            let sets_flags = mn == "negs";
            match (&ops[1], &ops[0]) {
                (Operand::Shifted { reg, kind, amount }, _) => {
                    enc.push(arith_reg_word(
                        rd.wide,
                        is_sub,
                        sets_flags,
                        shift_field(*kind)?,
                        kind.is_extend(),
                        reg.field(),
                        amount_const(amount, mn)? as u32,
                        31,
                        rd.field(),
                    ));
                }
                (Operand::Reg(rm), _) => {
                    enc.push(arith_reg_word(rd.wide, is_sub, sets_flags, 0, false, rm.field(), 0, 31, rd.field()));
                }
                _ => return Err(err_op(mn)),
            }
        }
        "mov" => mov(enc, mn, ops, ctx)?,
        "movz" | "movk" | "movn" => {
            expect_ops(ops, 2, mn)?;
            let rd = reg_of(&ops[0], mn)?;
            let (expr, lsl) = match &ops[1] {
                Operand::Imm { expr, lsl } => (expr, lsl),
                _ => return Err(err_op(mn)),
            };
            let (kind, val) = expr.eval_mod(ctx)?;
            let hw = match lsl {
                Some(e) => {
                    let sh = imm_const(e, ctx, mn)?;
                    if sh % 16 != 0 || sh >= if rd.wide { 64 } else { 32 } {
                        return Err(format!("{mn}: `lsl' amount {sh} out of range"));
                    }
                    sh / 16
                }
                None => 0,
            };
            let opc = match mn {
                "movn" => 0b00,
                "movz" => 0b10,
                _ => 0b11,
            };
            if let Some(layout) = kind.and_then(movw_abs_layout) {
                let FieldLayout::A64MovwAbs { group, .. } = layout else { unreachable!() };
                let hw = if lsl.is_some() { hw } else { group as i64 };
                match val {
                    RValue::Const(c) => {
                        let imm16 = ((c >> (16 * group as i64)) & 0xffff) as u32;
                        enc.push(movw_word(rd.wide, opc, hw as u32, imm16, rd.field()));
                    }
                    v => {
                        enc.push(movw_word(rd.wide, opc, hw as u32, 0, rd.field()));
                        enc.fixup(0, 4, v, false, layout);
                    }
                }
            } else if kind.is_some() {
                return Err(format!("{mn}: unsupported relocation modifier"));
            } else {
                let imm = match val {
                    RValue::Const(c) => c,
                    _ => return Err(format!("{mn}: immediate must be constant")),
                };
                if !(0..=0xffff).contains(&imm) {
                    return Err(format!("{mn}: immediate {imm} out of range"));
                }
                enc.push(movw_word(rd.wide, opc, hw as u32, imm as u32, rd.field()));
            }
        }
        "mvn" => {
            expect_ops(ops, 2, mn)?;
            let rd = reg_of(&ops[0], mn)?;
            match &ops[1] {
                Operand::Reg(r) => {
                    enc.push(logical_reg_word(rd.wide, 0b01, true, 0, r.field(), 0, 31, rd.field()));
                }
                Operand::Shifted { reg, kind, amount } => {
                    if kind.is_extend() {
                        return Err(format!("{mn}: extends are not valid on mov"));
                    }
                    enc.push(logical_reg_word(
                        rd.wide,
                        0b01,
                        true,
                        shift_field(*kind)?,
                        reg.field(),
                        amount_const(amount, mn)? as u32,
                        31,
                        rd.field(),
                    ));
                }
                Operand::Imm { expr, lsl } => {
                    let c = imm_const_val(expr, lsl.as_ref(), ctx, mn)?;
                    let (n, immr, imms) = encode_logical_imm(c as u64, rd.wide).ok_or_else(|| format!("{mn}: invalid logical immediate {c:#x}"))?;
                    enc.push(logical_imm_word(rd.wide, 0b01, n, immr, imms, 31, rd.field()));
                }
                _ => return Err(err_op(mn)),
            }
        }
        "and" | "orr" | "eor" | "ands" | "bic" | "bics" | "orn" | "eon" => {
            let (opc, n) = match mn {
                "and" => (0b00, false),
                "orr" => (0b01, false),
                "eor" => (0b10, false),
                "ands" => (0b11, false),
                "bic" => (0b00, true),
                "orn" => (0b01, true),
                "eon" => (0b10, true),
                "bics" => (0b11, true),
                _ => unreachable!(),
            };
            expect_ops(ops, 3, mn)?;
            let rd = reg_of(&ops[0], mn)?;
            let rn = reg_of(&ops[1], mn)?;
            match &ops[2] {
                Operand::Reg(r) => {
                    enc.push(logical_reg_word(rd.wide, opc, n, 0, r.field(), 0, rn.field(), rd.field()));
                }
                Operand::Shifted { reg, kind, amount } => {
                    if kind.is_extend() {
                        return Err(format!("{mn}: extends are not valid on logical operations"));
                    }
                    enc.push(logical_reg_word(
                        rd.wide,
                        opc,
                        n,
                        shift_field(*kind)?,
                        reg.field(),
                        amount_const(amount, mn)? as u32,
                        rn.field(),
                        rd.field(),
                    ));
                }
                Operand::Imm { expr, lsl } => {
                    // `bic` immediate is ANDN: the logical-immediate
                    // encoding of the inverted operand under opc=AND
                    // (verified against GNU as). `orn`/`eon` have no
                    // immediate form.
                    if n && opc != 0b00 {
                        return Err(format!("{mn} has no immediate form"));
                    }
                    if lsl.is_some() {
                        return Err(format!("{mn}: immediate does not take an `lsl' suffix"));
                    }
                    let c = imm_const_val(expr, None, ctx, mn)?;
                    let bits = if n { !(c as u64) } else { c as u64 };
                    let (n32, immr, imms) = encode_logical_imm(bits, rd.wide).ok_or_else(|| format!("{mn}: invalid logical immediate {c:#x}"))?;
                    enc.push(logical_imm_word(rd.wide, opc, n32, immr, imms, rn.field(), rd.field()));
                }
                _ => return Err(err_op(mn)),
            }
        }
        "tst" => {
            expect_ops(ops, 2, mn)?;
            let rn = reg_of(&ops[0], mn)?;
            match &ops[1] {
                Operand::Reg(r) => {
                    enc.push(logical_reg_word(rn.wide, 0b11, false, 0, r.field(), 0, rn.field(), 31));
                }
                Operand::Shifted { reg, kind, amount } => {
                    enc.push(logical_reg_word(
                        rn.wide,
                        0b11,
                        false,
                        shift_field(*kind)?,
                        reg.field(),
                        amount_const(amount, mn)? as u32,
                        rn.field(),
                        31,
                    ));
                }
                Operand::Imm { expr, lsl } => {
                    let c = imm_const_val(expr, lsl.as_ref(), ctx, mn)?;
                    let (n, immr, imms) = encode_logical_imm(c as u64, rn.wide).ok_or_else(|| format!("{mn}: invalid logical immediate {c:#x}"))?;
                    enc.push(logical_imm_word(rn.wide, 0b11, n, immr, imms, rn.field(), 31));
                }
                _ => return Err(err_op(mn)),
            }
        }
        "lsl" | "lsr" | "asr" | "ror" | "lslv" | "lsrv" | "asrv" | "rorv" => shift_alias(enc, mn, ops, ctx)?,
        "extr" => {
            expect_ops(ops, 4, mn)?;
            let rd = reg_of(&ops[0], mn)?;
            let rn = reg_of(&ops[1], mn)?;
            let rm = reg_of(&ops[2], mn)?;
            if rd.wide != rn.wide || rd.wide != rm.wide {
                return Err(format!("{mn}: operand widths differ"));
            }
            let imms = match &ops[3] {
                Operand::Imm { expr, lsl: None } => imm_const_val(expr, None, ctx, mn)?,
                _ => return Err(err_op(mn)),
            };
            let width = if rd.wide { 64 } else { 32 };
            if imms < 0 || imms >= width {
                return Err(format!("{mn}: rotation {imms} out of range"));
            }
            enc.push(sf(rd.wide) | 0b100111 << 23 | (rd.wide as u32) << 22 | (rm.field() as u32) << 16 | (imms as u32) << 10 | (rn.field() as u32) << 5 | rd.field() as u32);
        }
        "sxtb" | "sxth" | "sxtw" | "uxtb" | "uxth" | "uxtw" => extend_alias(enc, mn, ops)?,
        "mul" | "mneg" | "madd" | "msub" | "sdiv" | "udiv" | "smaddl" | "smsubl" | "smull" | "smnegl" | "umaddl" | "umsubl" | "umull" | "umnegl" => arith3(enc, mn, ops)?,
        "cset" | "csetm" | "cinc" | "cinv" | "cneg" => cond_alias(enc, mn, ops)?,
        "csel" | "csinc" | "csinv" | "csneg" => cond_sel(enc, mn, ops)?,
        "ldr" | "ldrb" | "ldrh" | "ldrsb" | "ldrsh" | "ldrsw" | "str" | "strb" | "strh" | "ldur" | "stur" | "ldurb" | "sturb" | "ldurh" | "sturh" | "ldursb" | "ldursh"
        | "ldursw" => ldst(enc, mn, ops, ctx, insn.line)?,
        "ldp" | "stp" | "ldnp" | "stnp" | "ldpsw" => ldp_stp(enc, mn, ops, ctx)?,
        "adr" | "adrp" => adr(enc, mn, ops, ctx)?,
        "b" | "bl" => {
            expect_ops(ops, 1, mn)?;
            emit_branch(enc, ops, None, mn == "bl", ctx)?;
        }
        "br" | "blr" | "ret" => {
            if mn == "ret" && ops.len() > 1 {
                return Err(err_op(mn));
            }
            if mn != "ret" {
                expect_ops(ops, 1, mn)?;
            }
            let rn = match ops.first() {
                Some(Operand::Reg(r)) => r.field(),
                None if mn == "ret" => 30,
                _ => return Err(err_op(mn)),
            };
            enc.push(
                match mn {
                    "br" => 0xd61f0000,
                    "blr" => 0xd63f0000,
                    _ => 0xd65f0000,
                } | (rn as u32) << 5,
            );
        }
        "cbz" | "cbnz" => {
            expect_ops(ops, 2, mn)?;
            let rt = reg_of(&ops[0], mn)?;
            let mut word = if rt.wide { 0xb4000000 } else { 0x34000000 };
            if mn == "cbnz" {
                word |= 1 << 24;
            }
            emit_imm19(enc, word, rt.field(), &ops[1], ctx)?;
        }
        "tbz" | "tbnz" => {
            expect_ops(ops, 3, mn)?;
            let rt = reg_of(&ops[0], mn)?;
            let bit = match &ops[1] {
                Operand::Imm { expr, lsl: None } => imm_const_val(expr, None, ctx, mn)?,
                _ => return Err(err_op(mn)),
            };
            let max = if rt.wide { 63 } else { 31 };
            if bit < 0 || bit > max {
                return Err(format!("{mn}: bit {bit} out of range"));
            }
            let mut word = (0x36000000u32) | (((bit >> 5) as u32) << 31) | (((bit & 31) as u32) << 19);
            if mn == "tbnz" {
                word |= 1 << 24;
            }
            emit_imm14(enc, word, rt.field(), &ops[2], ctx)?;
        }
        "crc32b" | "crc32h" | "crc32w" | "crc32x" | "crc32cb" | "crc32ch" | "crc32cw" | "crc32cx" => {
            expect_ops(ops, 3, mn)?;
            let rd = reg_of(&ops[0], mn)?;
            let rn = reg_of(&ops[1], mn)?;
            let rm = reg_of(&ops[2], mn)?;
            let (sz_enc, cast, wide): (u32, u32, bool) = match mn {
                "crc32b" => (16, 0, false),
                "crc32h" => (17, 0, false),
                "crc32w" => (18, 0, false),
                "crc32x" => (19, 0, true),
                "crc32cb" => (16, 1, false),
                "crc32ch" => (17, 1, false),
                "crc32cw" => (18, 1, false),
                _ => (19, 1, true),
            };
            if rd.wide || rn.wide {
                return Err(format!("{mn}: destination and accumulator must be w registers"));
            }
            if rm.wide != wide {
                return Err(format!("{mn}: data register width mismatch"));
            }
            enc.push(
                ((wide as u32) << 31)
                    | 0x1ac04000
                    | cast << 12
                    | sz_enc << 10
                    | (rm.field() as u32) << 16
                    | (rn.field() as u32) << 5
                    | rd.field() as u32,
            );
        }
        "bfc" => {
            expect_ops(ops, 3, mn)?;
            let rd = reg_of(&ops[0], mn)?;
            let imm_of = |op: &Operand| -> Result<i64, String> {
                match op {
                    Operand::Imm { expr, lsl: None } => imm_const_val(expr, None, ctx, mn),
                    _ => Err(err_op(mn)),
                }
            };
            let width = if rd.wide { 64 } else { 32 };
            let (lsb, w) = (imm_of(&ops[1])?, imm_of(&ops[2])?);
            if lsb < 0 || w < 1 || lsb + w > width {
                return Err(format!("{mn}: bitfield out of range"));
            }
            let immr = (width - lsb) % width;
            enc.push(bitfield_word(rd.wide, 0b01, rd.wide, immr as u32, (w - 1) as u32, 31, rd.field()));
        }
        "ubfm" | "sbfm" | "bfm" | "ubfx" | "sbfx" | "bfi" | "bfxil" | "sbfiz" | "ubfiz" => {
            expect_ops(ops, 4, mn)?;
            let rd = reg_of(&ops[0], mn)?;
            let rn = reg_of(&ops[1], mn)?;
            if rd.wide != rn.wide {
                return Err(format!("{mn}: operand widths differ"));
            }
            let imm_of = |op: &Operand| -> Result<i64, String> {
                match op {
                    Operand::Imm { expr, lsl: None } => imm_const_val(expr, None, ctx, mn),
                    _ => Err(err_op(mn)),
                }
            };
            let width = if rd.wide { 64 } else { 32 };
            let (a, b) = (imm_of(&ops[2])?, imm_of(&ops[3])?);
            let signed = mn.starts_with('s');
            // Aliases in (immr, imms) terms: ubfx/sbfx take
            // (lsb, width); bfi/bfxil take (lsb, width) with immr
            // negated for bfi.
            let (immr, imms) = match mn {
                "ubfm" | "sbfm" | "bfm" => (a, b),
                "ubfx" | "sbfx" | "bfxil" => {
                    if a < 0 || b < 1 || a + b > width {
                        return Err(format!("{mn}: bitfield out of range"));
                    }
                    (a, a + b - 1)
                }
                _ => {
                    // bfi: UBFM with immr = -lsb, imms = width-1
                    // (verified against GNU as: `bfi x0, x1, #8, #4`
                    // encodes immr=56, imms=3).
                    if a < 0 || b < 1 || a + b > width {
                        return Err(format!("{mn}: bitfield out of range"));
                    }
                    ((width - a) % width, b - 1)
                }
            };
            if immr < 0 || immr >= width || imms < 0 || imms >= width {
                return Err(format!("{mn}: bitfield parameters out of range"));
            }
            // BFI/BFXIL/BFM carry opc=01 (UBFM is 10, SBFM is 00).
            let opc2 = match mn {
                "bfi" | "bfxil" | "bfm" => 0b01,
                _ if signed => 0b00,
                _ => 0b10,
            };
            enc.push(bitfield_word(rd.wide, opc2, rd.wide, immr as u32, imms as u32, rn.field(), rd.field()));
        }
        "dmb" | "dsb" | "isb" => barrier(enc, mn, ops, ctx)?,
        "ldxr" | "ldxrb" | "ldxrh" | "ldaxr" | "ldaxrb" | "ldaxrh" | "ldarb" | "ldarh" | "ldar" | "stxr" | "stxrb" | "stxrh" | "stlxr" | "stlxrb" | "stlxrh" | "stlrb" | "stlrh" | "stlr" | "stxp"
        | "stlxp" | "ldxp" | "ldaxp" | "ldaprb" | "ldaprh" | "ldapr" | "stllr" | "stllrb" | "stllrh" | "ldlar" | "ldlarb" | "ldlarh" => ldstx(enc, mn, ops)?,
        "svc" | "hvc" | "smc" | "brk" | "hlt" | "dcps1" | "dcps2" | "dcps3" => {
            if mn.starts_with("dcps") && ops.is_empty() {
                let base = match mn {
                    "dcps1" => 0xd4a00001,
                    "dcps2" => 0xd4a00002,
                    _ => 0xd4a00003,
                };
                enc.push(base);
                return Ok(());
            }
            expect_ops(ops, 1, mn)?;
            let base = match mn {
                "svc" => 0xd4000001,
                "hvc" => 0xd4000002,
                "smc" => 0xd4000003,
                "brk" => 0xd4200000,
                "hlt" => 0xd4400000,
                "dcps1" => 0xd4a00001,
                "dcps2" => 0xd4a00002,
                _ => 0xd4a00003,
            };
            let imm = match &ops[0] {
                Operand::Imm { expr, lsl: None } => imm_const_val(expr, None, ctx, mn)?,
                _ => return Err(err_op(mn)),
            };
            if !(0..=0xffff).contains(&imm) {
                return Err(format!("{mn}: immediate {imm} out of range"));
            }
            enc.push(base | (imm as u32) << 5);
        }
        "hint" => {
            expect_ops(ops, 1, mn)?;
            let imm = match &ops[0] {
                Operand::Imm { expr, lsl: None } => imm_const_val(expr, None, ctx, mn)?,
                _ => return Err(err_op(mn)),
            };
            if !(0..=127).contains(&imm) {
                return Err(format!("{mn}: immediate {imm} out of range"));
            }
            enc.push(0xd503201f | (imm as u32) << 5);
        }
        "yield" | "wfe" | "wfi" | "sev" | "sevl" | "dgh" | "xpaclri" | "paciasp" | "pacibsp" | "autiasp" | "autibsp" | "esb" | "csdb" | "clearbhb" | "clrbhb" | "pacia1716"
        | "pacib1716" | "autia1716" | "autib1716" | "paciaz" | "pacibz" | "autiaz" | "autibz" => {
            expect_ops(ops, 0, mn)?;
            let imm = match mn {
                "yield" => 1,
                "wfe" => 2,
                "wfi" => 3,
                "sev" => 4,
                "sevl" => 5,
                "dgh" => 6,
                "xpaclri" => 7,
                "pacia1716" => 8,
                "pacib1716" => 10,
                "autia1716" => 12,
                "autib1716" => 14,
                "esb" => 16,
                "csdb" => 20,
                "clearbhb" | "clrbhb" => 22,
                "paciasp" => 25,
                "pacibsp" => 27,
                "autiasp" => 29,
                "paciaz" => 24,
                "pacibz" => 26,
                "autiaz" => 28,
                "autibz" => 30,
                _ => 31,
            };
            enc.push(0xd503201f | imm << 5);
        }
        "sb" | "ssbb" | "pssbb" => {
            expect_ops(ops, 0, mn)?;
            enc.push(match mn {
                "sb" => 0xd50330ff,
                "ssbb" => 0xd503309f,
                _ => 0xd503349f,
            });
        }
        "psb" | "tsb" => {
            // `psb csync` / `tsb csync`: the operand name is ignored.
            if ops.len() > 1 {
                return Err(err_op(mn));
            }
            enc.push(0xd503201f | (if mn == "psb" { 17 } else { 18 }) << 5);
        }
        "wfet" | "wfit" => {
            expect_ops(ops, 1, mn)?;
            let rn = reg_of(&ops[0], mn)?;
            if !rn.wide {
                return Err(format!("{mn}: operand must be an x register"));
            }
            enc.push((if mn == "wfet" { 0xd5031000 } else { 0xd5031020 }) | rn.field() as u32);
        }
        "udf" => {
            let imm = match ops.first() {
                None => 0,
                Some(Operand::Imm { expr, lsl: None }) => imm_const_val(expr, None, ctx, mn)?,
                _ => return Err(err_op(mn)),
            };
            if ops.len() > 1 || !(0..=0xffff).contains(&imm) {
                return Err(format!("{mn}: immediate {imm} out of range"));
            }
            enc.push(imm as u32);
        }
        "bti" => {
            let target = match ops.first() {
                None => 0,
                Some(Operand::Imm { expr: Expr::Sym(name), lsl: None }) => match name.to_ascii_lowercase().as_str() {
                    "r" => 0,
                    "c" => 1,
                    "j" => 2,
                    "jc" => 3,
                    _ => return Err(format!("{mn}: operand must be BTI targets `c', `j' or `jc'")),
                },
                _ => return Err(err_op(mn)),
            };
            if ops.len() > 1 {
                return Err(err_op(mn));
            }
            enc.push(0xd503241f | target << 6);
        }
        "eret" | "drps" => {
            expect_ops(ops, 0, mn)?;
            enc.push(if mn == "eret" { 0xd69f03e0 } else { 0xd6bf03e0 });
        }
        "pacia" | "pacib" | "pacda" | "pacdb" | "autia" | "autib" | "autda" | "autdb" | "paciza" | "pacizb" | "pacdza" | "pacdzb" | "autiza" | "autizb" | "autdza" | "autdzb"
        | "xpaci" | "xpacd" => {
            let (rd, rn_field, opc) = if ops.len() == 2 {
                let opc = match mn {
                    "pacia" => 0,
                    "pacib" => 1,
                    "pacda" => 2,
                    "pacdb" => 3,
                    "autia" => 4,
                    "autib" => 5,
                    "autda" => 6,
                    _ => 7,
                };
                (reg_of(&ops[0], mn)?, reg_of(&ops[1], mn)?.field(), opc)
            } else {
                expect_ops(ops, 1, mn)?;
                let opc = match mn {
                    "paciza" => 8,
                    "pacizb" => 9,
                    "pacdza" => 10,
                    "pacdzb" => 11,
                    "autiza" => 12,
                    "autizb" => 13,
                    "autdza" => 14,
                    "autdzb" => 15,
                    "xpaci" => 16,
                    _ => 17,
                };
                (reg_of(&ops[0], mn)?, 31u8, opc)
            };
            if !rd.wide {
                return Err(format!("{mn}: destination must be an x register"));
            }
            enc.push(0xdac10000 | opc << 10 | (rn_field as u32) << 5 | rd.field() as u32);
        }
        "pacga" => {
            expect_ops(ops, 3, mn)?;
            let rd = reg_of(&ops[0], mn)?;
            let rn = reg_of(&ops[1], mn)?;
            let rm = reg_of(&ops[2], mn)?;
            if !rd.wide || !rn.wide || !rm.wide {
                return Err(format!("{mn}: operands must be x registers"));
            }
            enc.push(0x9ac03000 | (rm.field() as u32) << 16 | (rn.field() as u32) << 5 | rd.field() as u32);
        }
        "braa" | "brab" | "blraa" | "blrab" | "braaz" | "brabz" | "blraaz" | "blrabz" => {
            let link = mn.starts_with("blr");
            let b_bit = mn.ends_with('b') || mn.ends_with("bz");
            let (rn, rm_field) = if ops.len() == 2 {
                (reg_of(&ops[0], mn)?, reg_of(&ops[1], mn)?.field())
            } else {
                expect_ops(ops, 1, mn)?;
                (reg_of(&ops[0], mn)?, 31u8)
            };
            if !rn.wide {
                return Err(format!("{mn}: operand must be an x register"));
            }
            let base = match (link, rm_field == 31 && ops.len() == 1) {
                (false, false) => 0xd71f0000,
                (true, false) => 0xd73f0000,
                (false, true) => 0xd61f0000,
                (true, true) => 0xd63f0000,
            };
            let opc = if b_bit { 3 } else { 2 };
            enc.push(base | opc << 10 | (rn.field() as u32) << 5 | rm_field as u32);
        }
        "retaa" | "retab" | "eretaa" | "eretab" => {
            if ops.len() > 1 {
                return Err(err_op(mn));
            }
            let rn = match ops.first() {
                None => 31u8,
                Some(Operand::Reg(r)) => r.field(),
                _ => return Err(err_op(mn)),
            };
            let base = match mn {
                "retaa" => 0xd65f0bff,
                "retab" => 0xd65f0fff,
                "eretaa" => 0xd69f0bff,
                _ => 0xd69f0fff,
            };
            enc.push((base & !0x3e0) | (rn as u32) << 5);
        }
        "ldraa" | "ldrab" => {
            expect_ops(ops, 2, mn)?;
            let rt = reg_of(&ops[0], mn)?;
            let Operand::Mem(mem) = &ops[1] else { return Err(err_op(mn)) };
            if !rt.wide {
                return Err(format!("{mn}: destination must be an x register"));
            }
            if mem.mode == MemMode::PostIndex {
                return Err(err_op(mn));
            }
            let imm = match &mem.off {
                None => 0,
                Some(MemOff::Expr(e)) => imm_const(e, ctx, mn)?,
                Some(MemOff::RegIndex(_, _, _)) => return Err(err_op(mn)),
            };
            if imm % 8 != 0 {
                return Err(format!("{mn}: offset {imm} out of range"));
            }
            // GNU as truncates the scaled offset to an imm10 without
            // a range check (`[x8,#4088]` and `[x8,#-4096]` alias the
            // imm9 extremes); the 11-bit field at bits22:12 is the
            // sign-extended imm10 with bit21 set, bit10 fixed 1.
            let imm10 = ((imm / 8) & 0x3ff) as u32;
            let field11 = if imm10 & 0x200 != 0 { imm10 | 0x400 } else { imm10 } | 0x200;
            let w = (mem.mode == MemMode::PreIndex) as u32;
            let m = if mn == "ldrab" { 1 << 23 } else { 0 };
            enc.push(0xf8000000 | m | field11 << 12 | w << 11 | 1 << 10 | (mem.base.field() as u32) << 5 | rt.field() as u32);
        }
        "clrex" => {
            let imm = match ops.first() {
                None => 15,
                Some(Operand::Imm { expr, lsl: None }) => imm_const_val(expr, None, ctx, mn)?,
                _ => return Err(err_op(mn)),
            };
            if ops.len() > 1 || !(0..=15).contains(&imm) {
                return Err(format!("{mn}: immediate {imm} out of range"));
            }
            enc.push(0xd503305f | (imm as u32) << 8);
        }
        "rev" | "rev16" | "rbit" | "clz" | "cls" | "rev32" | "rev64" => {
            expect_ops(ops, 2, mn)?;
            let rd = reg_of(&ops[0], mn)?;
            let rn = reg_of(&ops[1], mn)?;
            let opc2 = match mn {
                "rbit" => 0b000,
                "rev16" => 0b001,
                "rev32" => 0b010,
                "rev" => {
                    if rd.wide {
                        0b011
                    } else {
                        0b010
                    }
                }
                "rev64" => 0b011,
                "clz" => 0b100,
                _ => 0b101,
            };
            if mn == "rev64" && !rd.wide {
                return Err(format!("{mn}: destination must be an x register"));
            }
            let base = if rd.wide { 0xdac00000 } else { 0x5ac00000 };
            enc.push(base | opc2 << 10 | (rn.field() as u32) << 5 | rd.field() as u32);
        }
        "adc" | "adcs" | "sbc" | "sbcs" | "ngc" | "ngcs" => {
            let (rd, rn, rm) = if mn == "ngc" || mn == "ngcs" {
                expect_ops(ops, 2, mn)?;
                (reg_of(&ops[0], mn)?, 31u8, reg_of(&ops[1], mn)?)
            } else {
                expect_ops(ops, 3, mn)?;
                (reg_of(&ops[0], mn)?, reg_of(&ops[1], mn)?.field(), reg_of(&ops[2], mn)?)
            };
            let base = match mn {
                "adc" => {
                    if rd.wide {
                        0x9a000000
                    } else {
                        0x1a000000
                    }
                }
                "adcs" => {
                    if rd.wide {
                        0xba000000
                    } else {
                        0x3a000000
                    }
                }
                "sbc" | "ngc" => {
                    if rd.wide {
                        0xda000000
                    } else {
                        0x5a000000
                    }
                }
                "ngcs" => {
                    if rd.wide {
                        0xfa000000
                    } else {
                        0x7a000000
                    }
                }
                _ => {
                    if rd.wide {
                        0xfa000000
                    } else {
                        0x7a000000
                    }
                }
            };
            enc.push(base | (rm.field() as u32) << 16 | (rn as u32) << 5 | rd.field() as u32);
        }
        "ccmp" | "ccmn" => cond_cmp(enc, mn, ops, ctx)?,
        "prfm" => prfm(enc, ops, ctx)?,
        "mrs" | "msr" => {
            expect_ops(ops, 2, mn)?;
            if mn == "mrs" {
                let rt = reg_of(&ops[0], mn)?;
                let name = sym_of(&ops[1]).ok_or_else(|| err_op(mn))?;
                let w = sysreg_mrs_word(&name).ok_or_else(|| format!("unknown system register `{name}'"))?;
                enc.push(w | rt.field() as u32);
            } else {
                let name = sym_of(&ops[0]).ok_or_else(|| err_op(mn))?;
                match &ops[1] {
                    Operand::Reg(rt) => {
                        let w = sysreg_mrs_word(&name).ok_or_else(|| format!("unknown system register `{name}'"))?;
                        enc.push((w & !0x200000) | rt.field() as u32);
                    }
                    Operand::Imm { expr, lsl: None } => {
                        let base = pstate_imm_word(&name).ok_or_else(|| err_op(mn))?;
                        let imm = imm_const_val(expr, None, ctx, mn)?;
                        if !(0..=15).contains(&imm) {
                            return Err(format!("{mn}: immediate {imm} out of range"));
                        }
                        enc.push(base | (imm as u32) << 8);
                    }
                    _ => return Err(err_op(mn)),
                }
            }
        }
        "dc" | "ic" | "at" | "tlbi" => sys_op(enc, mn, ops)?,
        "sys" | "sysl" => sys_generic(enc, mn, ops, ctx)?,
        "ldtr" | "ldtrb" | "ldtrh" | "ldtrsb" | "ldtrsh" | "ldtrsw" | "sttr" | "sttrb" | "sttrh" => ldst(enc, mn, ops, ctx, insn.line)?,
        _ => return Err(format!("unknown or unsupported instruction `{mn}'")),
    }
    Ok(())
}

// Named system registers and system-operation names. Words are
// the encoding with Rt=0, extracted from GNU as (binutils 2.44)
// output for the names the Linux arm64 tree uses; the generic
// `s<op0>_<op1>_c<CRn>_c<CRm>_<op2>` form is computed instead.
static SYSREG_NAMES: &[(&str, u32)] = &[
    ("actlr_el1", 0xd5381020),
    ("amair_el1", 0xd538a300),
    ("clidr_el1", 0xd5390020),
    ("cntfrq_el0", 0xd53be000),
    ("cnthctl_el2", 0xd53ce100),
    ("cntkctl_el1", 0xd538e100),
    ("cntp_ctl_el0", 0xd53be220),
    ("cntp_cval_el0", 0xd53be240),
    ("cntp_tval_el0", 0xd53be200),
    ("cntpct_el0", 0xd53be020),
    ("cntps_cval_el1", 0xd53fe240),
    ("cntv_ctl_el0", 0xd53be320),
    ("cntv_cval_el0", 0xd53be340),
    ("cntv_tval_el0", 0xd53be300),
    ("cntvct_el0", 0xd53be040),
    ("cntvoff_el2", 0xd53ce060),
    ("contextidr_el1", 0xd538d020),
    ("cpacr_el1", 0xd5381040),
    ("cptr_el2", 0xd53c1140),
    ("ctr_el0", 0xd53b0020),
    ("currentel", 0xd5384240),
    ("dacr32_el2", 0xd53c3000),
    ("daif", 0xd53b4220),
    ("dbgauthstatus_el1", 0xd5307ec0),
    ("dbgdtrrx_el0", 0xd5330500),
    ("dbgvcr32_el2", 0xd5340700),
    ("dczid_el0", 0xd53b00e0),
    ("elr_el1", 0xd5384020),
    ("elr_el2", 0xd53c4020),
    ("esr_el1", 0xd5385200),
    ("esr_el2", 0xd53c5200),
    ("far_el1", 0xd5386000),
    ("far_el2", 0xd53c6000),
    ("fpcr", 0xd53b4400),
    ("fpexc32_el2", 0xd53c5300),
    ("fpsr", 0xd53b4420),
    ("hcr_el2", 0xd53c1100),
    ("hpfar_el2", 0xd53c6080),
    ("hstr_el2", 0xd53c1160),
    ("id_aa64dfr0_el1", 0xd5380500),
    ("id_aa64dfr1_el1", 0xd5380520),
    ("id_aa64mmfr0_el1", 0xd5380700),
    ("id_aa64mmfr1_el1", 0xd5380720),
    ("id_aa64pfr0_el1", 0xd5380400),
    ("id_aa64pfr1_el1", 0xd5380420),
    ("ifsr32_el2", 0xd53c5020),
    ("isr_el1", 0xd538c100),
    ("mair_el1", 0xd538a200),
    ("mair_el2", 0xd53ca200),
    ("mdccint_el1", 0xd5300200),
    ("mdccsr_el0", 0xd5330100),
    ("mdcr_el2", 0xd53c1120),
    ("mdscr_el1", 0xd5300240),
    ("midr_el1", 0xd5380000),
    ("mpidr_el1", 0xd53800a0),
    ("nzcv", 0xd53b4200),
    ("osdlr_el1", 0xd5301380),
    ("oslar_el1", 0xd5301080),
    ("oslsr_el1", 0xd5301180),
    ("par_el1", 0xd5387400),
    ("pmccfiltr_el0", 0xd53befe0),
    ("pmccntr_el0", 0xd53b9d00),
    ("pmceid0_el0", 0xd53b9cc0),
    ("pmceid1_el0", 0xd53b9ce0),
    ("pmcr_el0", 0xd53b9c00),
    ("pmovsclr_el0", 0xd53b9c60),
    ("pmuserenr_el0", 0xd53b9e00),
    ("s0_3_c1_c0_0", 0xd5231000),
    ("s0_3_c1_c0_1", 0xd5231020),
    ("sctlr_el1", 0xd5381000),
    ("sctlr_el2", 0xd53c1000),
    ("sp_el0", 0xd5384100),
    ("sp_el1", 0xd53c4100),
    ("spsel", 0xd5384200),
    ("spsr_abt", 0xd53c4320),
    ("spsr_el1", 0xd5384000),
    ("spsr_el2", 0xd53c4000),
    ("spsr_fiq", 0xd53c4360),
    ("spsr_irq", 0xd53c4300),
    ("spsr_und", 0xd53c4340),
    ("tcr_el1", 0xd5382040),
    ("tcr_el2", 0xd53c2040),
    ("tpidr_el0", 0xd53bd040),
    ("tpidr_el1", 0xd538d080),
    ("tpidr_el2", 0xd53cd040),
    ("tpidrro_el0", 0xd53bd060),
    ("ttbr0_el1", 0xd5382000),
    ("ttbr0_el2", 0xd53c2000),
    ("ttbr1_el1", 0xd5382020),
    ("vbar_el1", 0xd538c000),
    ("vbar_el2", 0xd53cc000),
    ("vmpidr_el2", 0xd53c00a0),
    ("vpidr_el2", 0xd53c0000),
    ("vtcr_el2", 0xd53c2140),
    ("vttbr_el2", 0xd53c2100),
];
static DC_OPS: &[(&str, u32)] = &[
    ("cisw", 0xd5087e40),
    ("civac", 0xd50b7e20),
    ("csw", 0xd5087a40),
    ("cvac", 0xd50b7a20),
    ("cvau", 0xd50b7b20),
    ("isw", 0xd5087640),
    ("ivac", 0xd5087620),
    ("zva", 0xd50b7420),
];
static IC_OPS: &[(&str, u32)] = &[
    ("iallu", 0xd5087500),
    ("ialluis", 0xd5087100),
    ("ivau", 0xd50b7520),
];
static AT_OPS: &[(&str, u32)] = &[
    ("s12e0r", 0xd50c78c0),
    ("s12e0w", 0xd50c78e0),
    ("s12e1r", 0xd50c7880),
    ("s12e1w", 0xd50c78a0),
    ("s1e0r", 0xd5087840),
    ("s1e0w", 0xd5087860),
    ("s1e1r", 0xd5087800),
    ("s1e1w", 0xd5087820),
    ("s1e2r", 0xd50c7800),
    ("s1e2w", 0xd50c7820),
    ("s1e3r", 0xd50e7800),
    ("s1e3w", 0xd50e7820),
];
static TLBI_OPS: &[(&str, u32)] = &[
    ("alle1", 0xd50c8780),
    ("alle1is", 0xd50c8380),
    ("alle2", 0xd50c8700),
    ("alle2is", 0xd50c8300),
    ("aside1", 0xd5088740),
    ("aside1is", 0xd5088340),
    ("rvaae1is", 0xd5088260),
    ("rvaale1", 0xd50886e0),
    ("rvaale1is", 0xd50882e0),
    ("rvae1is", 0xd5088220),
    ("rvale1", 0xd50886a0),
    ("rvale1is", 0xd50882a0),
    ("rvale2is", 0xd50c82a0),
    ("vaae1", 0xd5088760),
    ("vaae1is", 0xd5088360),
    ("vaale1", 0xd50887e0),
    ("vaale1is", 0xd50883e0),
    ("vae1", 0xd5088720),
    ("vae1is", 0xd5088320),
    ("vae2", 0xd50c8720),
    ("vae2is", 0xd50c8320),
    ("vale1", 0xd50887a0),
    ("vale1is", 0xd50883a0),
    ("vale2", 0xd50c87a0),
    ("vale2is", 0xd50c83a0),
    ("vmalle1", 0xd5088700),
    ("vmalle1is", 0xd5088300),
    ("vmalls12e1", 0xd50c87c0),
    ("vmalls12e1is", 0xd50c83c0),
];

/// MRS-form word (Rt=0) for a system register name: the named table,
/// or the generic `s<op0>_<op1>_c<CRn>_c<CRm>_<op2>` encoding
/// (verified against GNU as for op0 in 0..4).
fn sysreg_mrs_word(name: &str) -> Option<u32> {
    let lower = name.to_ascii_lowercase();
    if let Ok(i) = SYSREG_NAMES.binary_search_by(|(n, _)| (*n).cmp(lower.as_str())) {
        return Some(SYSREG_NAMES[i].1);
    }
    let parts: Vec<&str> = lower.split('_').collect();
    if parts.len() != 5 {
        return None;
    }
    let op0: u32 = parts[0].strip_prefix('s')?.parse().ok()?;
    let op1: u32 = parts[1].parse().ok()?;
    let crn: u32 = parts[2].strip_prefix('c')?.parse().ok()?;
    let crm: u32 = parts[3].strip_prefix('c')?.parse().ok()?;
    let op2: u32 = parts[4].parse().ok()?;
    if op0 > 3 || op1 > 7 || crn > 15 || crm > 15 || op2 > 7 {
        return None;
    }
    let field = ((op0 & 1) << 14) | (op1 << 11) | (crn << 7) | (crm << 3) | op2;
    Some((if op0 >= 2 { 0xd5300000 } else { 0xd5200000 }) | field << 5)
}

/// MSR-immediate base word (imm3=0) for a PSTATE field name; the
/// immediate occupies bits[10:8] (verified against GNU as).
fn pstate_imm_word(name: &str) -> Option<u32> {
    Some(match name.to_ascii_lowercase().as_str() {
        "daifset" => 0xd50340df,
        "daifclr" => 0xd50340ff,
        "spsel" => 0xd50040bf,
        "pan" => 0xd500409f,
        "uao" => 0xd500407f,
        "dit" => 0xd503405f,
        "ssbs" => 0xd503403f,
        "tco" => 0xd503409f,
        _ => return None,
    })
}

fn sym_of(op: &Operand) -> Option<String> {
    match op {
        Operand::Imm { expr: Expr::Sym(name), lsl: None } => Some(name.clone()),
        _ => None,
    }
}

fn sys_op(enc: &mut Enc, mn: &str, ops: &[Operand]) -> Result<(), String> {
    let table = match mn {
        "dc" => DC_OPS,
        "ic" => IC_OPS,
        "at" => AT_OPS,
        _ => TLBI_OPS,
    };
    if ops.is_empty() || ops.len() > 2 {
        return Err(err_op(mn));
    }
    let name = sym_of(&ops[0]).ok_or_else(|| err_op(mn))?;
    let lower = name.to_ascii_lowercase();
    let base = table
        .binary_search_by(|(n, _)| (*n).cmp(lower.as_str()))
        .map(|i| table[i].1)
        .map_err(|_| format!("unknown or missing operation name at operand 1 -- `{mn} {name}'"))?;
    let rt = match ops.get(1) {
        None => 31,
        Some(Operand::Reg(r)) => r.field() as u32,
        Some(_) => return Err(err_op(mn)),
    };
    enc.push(base | rt);
    Ok(())
}

fn sys_generic(enc: &mut Enc, mn: &str, ops: &[Operand], ctx: &EvalCtx) -> Result<(), String> {
    // `sys #op1, c<CRn>, c<CRm>, #op2{, Xt}` /
    // `sysl Xt, #op1, c<CRn>, c<CRm>, #op2`.
    let (rt, base_ops): (u32, &[Operand]) = if mn == "sysl" {
        expect_ops(ops, 5, mn)?;
        (reg_of(&ops[0], mn)?.field() as u32, &ops[1..])
    } else {
        if ops.len() != 4 && ops.len() != 5 {
            return Err(err_op(mn));
        }
        let rt = match ops.get(4) {
            None => 31,
            Some(Operand::Reg(r)) => r.field() as u32,
            Some(_) => return Err(err_op(mn)),
        };
        (rt, &ops[..4])
    };
    let imm_of = |op: &Operand| -> Result<i64, String> {
        match op {
            Operand::Imm { expr, lsl: None } => imm_const_val(expr, None, ctx, mn),
            _ => Err(err_op(mn)),
        }
    };
    let cr_of = |op: &Operand| -> Result<u32, String> {
        let name = sym_of(op).ok_or_else(|| err_op(mn))?;
        name.to_ascii_lowercase()
            .strip_prefix('c')
            .and_then(|d| d.parse::<u32>().ok())
            .filter(|v| *v <= 15)
            .ok_or_else(|| format!("{mn}: `{name}' is not a CRn/CRm operand"))
    };
    let (op1, crn, crm, op2) = (imm_of(&base_ops[0])?, cr_of(&base_ops[1])?, cr_of(&base_ops[2])?, imm_of(&base_ops[3])?);
    if !(0..=7).contains(&op1) || !(0..=7).contains(&op2) {
        return Err(format!("{mn}: op1/op2 out of range"));
    }
    let base = if mn == "sysl" { 0xd5280000 } else { 0xd5080000 };
    enc.push(base | (op1 as u32) << 16 | crn << 12 | crm << 8 | (op2 as u32) << 5 | rt);
    Ok(())
}

// ---------------------------------------------------------------------
// Per-family encoders
// ---------------------------------------------------------------------

/// add/sub/adds/subs/cmp/cmn with immediate, plain-register and
/// shifted/extended-register second operands. `fixed_rd` substitutes
/// a fixed destination (xzr for cmp/cmn/neg).
fn arith(enc: &mut Enc, mn: &str, ops: &[Operand], ctx: &EvalCtx, is_sub: bool, sets_flags: bool, fixed_rd: u8) -> Result<(), String> {
    let (rd, rn_op, arg_op) = match fixed_rd {
        0 => {
            expect_ops(ops, 3, mn)?;
            (reg_of(&ops[0], mn)?, &ops[1], &ops[2])
        }
        _ => {
            expect_ops(ops, 2, mn)?;
            let wide = reg_of(&ops[0], mn)?.wide;
            (Reg { num: 31, wide, kind: RegKind::Zr }, &ops[0], &ops[1])
        }
    };
    let rn = reg_of(rn_op, mn)?;
    if rn.wide != rd.wide {
        return Err(format!("{mn}: operand widths differ"));
    }
    match arg_op {
        Operand::Imm { expr, lsl } => {
            let imm = match expr.eval_mod(ctx)? {
                (None, RValue::Const(c)) => c,
                (Some(ModKind::Lo12), v) => {
                    let word = add_imm_word(rn.wide, is_sub, sets_flags, 0, 0, rn.field(), rd.field());
                    enc.push(word);
                    enc.fixup(0, 4, v, false, FieldLayout::A64Imm12);
                    return Ok(());
                }
                (kind, _) => return Err(format!("{mn}: immediate must be constant{}", if kind.is_some() { " (only :lo12: is allowed)" } else { "" })),
            };
            let (imm12, sh) = match lsl {
                Some(e) => {
                    let sh = imm_const(e, ctx, mn)?;
                    if sh != 0 && sh != 12 {
                        return Err(format!("{mn}: `lsl' amount must be 0 or 12"));
                    }
                    (imm, (sh != 0) as u32)
                }
                // GNU as picks the shifted imm12 form for values that
                // only fit as `imm12 << 12` (`add sp, x, #16384`).
                None if imm > 0xfff && imm % 4096 == 0 && imm / 4096 <= 0xfff => (imm / 4096, 1),
                None => (imm, 0),
            };
            // Negative immediates flip add<->sub (and cmp<->cmn), as
            // GNU as encodes them (`add x, #-1` is `sub x, #1`).
            let (is_sub, imm12, sh) = if imm12 == i64::MIN {
                return Err(format!("{mn}: immediate {imm12} out of range"));
            } else if imm12 < 0 {
                let mag = -imm12;
                if sh == 0 && mag > 0xfff && mag % 4096 == 0 && mag / 4096 <= 0xfff {
                    (!is_sub, mag / 4096, 1)
                } else {
                    (!is_sub, mag, sh)
                }
            } else {
                (is_sub, imm12, sh)
            };
            if !(0..=0xfff).contains(&imm12) {
                return Err(format!("{mn}: immediate {imm12} out of range"));
            }
            enc.push(add_imm_word(rn.wide, is_sub, sets_flags, sh, imm12 as u32, rn.field(), rd.field()));
        }
        Operand::Reg(r) => {
            if r.wide != rn.wide {
                return Err(format!("{mn}: operand widths differ"));
            }
            if r.kind == RegKind::Sp {
                return Err(format!("{mn}: unexpected register in the immediate operand"));
            }
            // With sp as Rn/Rd the shifted form would read/write xzr;
            // GNU as uses the extended-register form (Rn/Rd 31 is sp).
            let sp_form = rn.kind == RegKind::Sp || rd.kind == RegKind::Sp;
            let option = if rn.wide { 0b011 } else { 0b010 };
            enc.push(arith_reg_word(rn.wide, is_sub, sets_flags, if sp_form { option } else { 0 }, sp_form, r.field(), 0, rn.field(), rd.field()));
        }
        Operand::Shifted { reg, kind, amount } => {
            if reg.kind == RegKind::Sp {
                return Err(format!("{mn}: unexpected register in the immediate operand"));
            }
            let is_extend = kind.is_extend();
            let amount = amount_const(amount, mn)?;
            if is_extend {
                // GNU as accepts either w/x spelling of Rm in extended
                // forms (`add x0,x1,x2,uxtb`): only the register
                // number is encoded.
                if amount > 4 {
                    return Err(format!("{mn}: extend amount {amount} out of range"));
                }
            } else {
                if reg.wide != rn.wide {
                    return Err(format!("{mn}: operand widths differ"));
                }
                if *kind == ShiftKind::Ror {
                    return Err(format!("{mn}: ror is not valid on {mn}"));
                }
                let max = if rn.wide { 63 } else { 31 };
                if amount > max {
                    return Err(format!("{mn}: shift amount {amount} out of range"));
                }
            }
            // With sp as Rn/Rd (or an explicit extend) the encoding is
            // extended-register: only lsl amounts 0..4 (the imm3
            // extension shift) are available, other shifts are not.
            let sp_form = !is_extend && (rn.kind == RegKind::Sp || rd.kind == RegKind::Sp);
            if sp_form && (*kind != ShiftKind::Lsl || amount > 4) {
                return Err(format!("{mn}: extend operator expected"));
            }
            let option = if rn.wide { 0b011 } else { 0b010 };
            enc.push(arith_reg_word(
                rn.wide,
                is_sub,
                sets_flags,
                if sp_form { option } else { shift_field(*kind)? },
                is_extend || sp_form,
                reg.field(),
                amount as u32,
                rn.field(),
                rd.field(),
            ));
        }
        _ => return Err(err_op(mn)),
    }
    Ok(())
}

/// The `mov` family: register moves (sp forms become add #0), and the
/// immediate selection cascade.
fn mov(enc: &mut Enc, mn: &str, ops: &[Operand], ctx: &EvalCtx) -> Result<(), String> {
    expect_ops(ops, 2, mn)?;
    let rd = reg_of(&ops[0], mn)?;
    match &ops[1] {
        Operand::Reg(r) => {
            if r.wide != rd.wide {
                return Err(format!("{mn}: operand widths differ"));
            }
            match (r.kind, rd.kind) {
                (RegKind::Plain, RegKind::Plain) | (RegKind::Plain, RegKind::Zr) | (RegKind::Zr, RegKind::Plain) | (RegKind::Zr, RegKind::Zr) => {
                    enc.push(logical_reg_word(rd.wide, 0b01, false, 0, r.field(), 0, 31, rd.field()));
                }
                (RegKind::Sp, _) | (_, RegKind::Sp) => {
                    // mov x0, sp / mov sp, x0 -> add rd, sp, #0.
                    enc.push(add_imm_word(rd.wide, false, false, 0, 0, r.field(), rd.field()));
                }
            }
        }
        Operand::Shifted { reg, kind, amount } => {
            if kind.is_extend() {
                return Err(format!("{mn}: extends are not valid on mov"));
            }
            enc.push(logical_reg_word(
                rd.wide,
                0b01,
                false,
                shift_field(*kind)?,
                reg.field(),
                amount_const(amount, mn)? as u32,
                31,
                rd.field(),
            ));
        }
        Operand::Imm { expr, lsl } => return mov_imm(enc, mn, rd, expr, lsl.clone(), ctx),
        _ => return Err(err_op(mn)),
    }
    Ok(())
}

/// mov rd, #imm: movz, then movn, then a logical immediate, then a
/// movz+movk chain — matching GNU as's selection.
/// MOVW `:abs_g*:` modifier to its finalize layout (ELF type +
/// 16-bit group), or None for non-MOVW modifiers.
fn movw_abs_layout(kind: ModKind) -> Option<FieldLayout> {
    let (r_type, group) = match kind {
        ModKind::AbsG0Nc => (R_AARCH64_MOVW_UABS_G0_NC.0, 0),
        ModKind::AbsG1Nc => (R_AARCH64_MOVW_UABS_G1_NC.0, 1),
        ModKind::AbsG2Nc => (R_AARCH64_MOVW_UABS_G2_NC.0, 2),
        ModKind::AbsG3 => (R_AARCH64_MOVW_UABS_G3.0, 3),
        ModKind::AbsG0 => (R_AARCH64_MOVW_UABS_G0.0, 0),
        ModKind::AbsG1 => (R_AARCH64_MOVW_UABS_G1.0, 1),
        ModKind::AbsG2 => (R_AARCH64_MOVW_UABS_G2.0, 2),
        ModKind::AbsG1S => (R_AARCH64_MOVW_SABS_G1.0, 1),
        ModKind::AbsG2S => (R_AARCH64_MOVW_SABS_G2.0, 2),
        _ => return None,
    };
    Some(FieldLayout::A64MovwAbs { r_type, group })
}

fn mov_imm(enc: &mut Enc, mn: &str, rd: Reg, expr: &Expr, lsl: Option<Expr>, ctx: &EvalCtx) -> Result<(), String> {
    // `:abs_g*:` modifier: MOVZ of the addressed 16-bit group.
    let (kind, val) = expr.eval_mod(ctx)?;
    if let Some(layout) = kind.and_then(movw_abs_layout) {
        if lsl.is_some() {
            return Err(format!("{mn}: `:abs_g*:' does not take an `lsl' suffix"));
        }
        let FieldLayout::A64MovwAbs { group, .. } = layout else { unreachable!() };
        match val {
            RValue::Const(c) => {
                let imm16 = ((c >> (16 * group as i64)) & 0xffff) as u32;
                enc.push(movw_word(rd.wide, 0b10, group as u32, imm16, rd.field()));
            }
            v => {
                enc.push(movw_word(rd.wide, 0b10, group as u32, 0, rd.field()));
                enc.fixup(0, 4, v, false, layout);
            }
        }
        return Ok(());
    }
    if kind.is_some() {
        return Err(format!("{mn}: immediate must be constant"));
    }
    let c = match val {
        RValue::Const(c) => c,
        _ => return Err(format!("{mn}: immediate must be constant")),
    };
    let width = if rd.wide { 64 } else { 32 };
    let mask = if rd.wide { u64::MAX } else { 0xffff_ffff };
    let v = if c < 0 { (c as u64).wrapping_neg().wrapping_neg() } else { c as u64 };
    let v = v & mask;
    // Explicit `lsl #n` pins the movz/movn field and shift.
    if let Some(e) = lsl {
        let sh = imm_const(&e, ctx, mn)?;
        if sh % 16 != 0 || sh >= width {
            return Err(format!("{mn}: `lsl' amount {sh} out of range"));
        }
        let hw = sh / 16;
        if v > 0xffff {
            return Err(format!("{mn}: immediate {v:#x} does not fit in 16 bits"));
        }
        enc.push(movw_word(rd.wide, 0b10, hw as u32, v as u32, rd.field()));
        return Ok(());
    }
    // movz: value is a 16-bit field at some shift.
    if let Some(hw) = movw_hw(v, width as u64) {
        enc.push(movw_word(rd.wide, 0b10, hw, (v >> (hw * 16)) as u32, rd.field()));
        return Ok(());
    }
    // movn: complement is a 16-bit field at some shift.
    let nv = !v & mask;
    if let Some(hw) = movw_hw(nv, width as u64) {
        enc.push(movw_word(rd.wide, 0b00, hw, (nv >> (hw * 16)) as u32, rd.field()));
        return Ok(());
    }
    // Logical immediate (orr rd, xzr, #imm).
    if let Some((n, immr, imms)) = encode_logical_imm(v, rd.wide) {
        enc.push(logical_imm_word(rd.wide, 0b01, n, immr, imms, 31, rd.field()));
        return Ok(());
    }
    Err(format!("{mn}: immediate cannot be moved by a single instruction"))
}

fn movw_hw(v: u64, width: u64) -> Option<u32> {
    if v == 0 {
        return Some(0);
    }
    for hw in 0..(width / 16) {
        if v & !(0xffffu64 << (hw * 16)) == 0 {
            return Some(hw as u32);
        }
    }
    None
}

fn shift_alias(enc: &mut Enc, mn: &str, ops: &[Operand], ctx: &EvalCtx) -> Result<(), String> {
    expect_ops(ops, 3, mn)?;
    let rd = reg_of(&ops[0], mn)?;
    let rn = reg_of(&ops[1], mn)?;
    if rd.wide != rn.wide {
        return Err(format!("{mn}: operand widths differ"));
    }
    // Variable form (`lsl rd, rn, rm`): the lslv/lsrv/asrv/rorv group.
    if let Operand::Reg(rm) = &ops[2] {
        let opc2 = match mn {
            "lsl" | "lslv" => 0b00,
            "lsr" | "lsrv" => 0b01,
            "asr" | "asrv" => 0b10,
            _ => 0b11,
        };
        let base = if rd.wide { 0x9ac02000 } else { 0x1ac02000 };
        enc.push(base | opc2 << 10 | (rm.field() as u32) << 16 | (rn.field() as u32) << 5 | rd.field() as u32);
        return Ok(());
    }
    let n = imm_const(
        &match &ops[2] {
            Operand::Imm { expr, lsl: None } => expr.clone(),
            _ => return Err(err_op(mn)),
        },
        ctx,
        mn,
    )?;
    let width = if rd.wide { 64 } else { 32 };
    if n < 0 || n >= width {
        return Err(format!("{mn}: shift amount {n} out of range"));
    }
    match mn {
        "lsl" => {
            // ubfm rd, rn, width-n, width-1-n
            let immr = ((width - n) % width) as u32;
            enc.push(bitfield_word(rd.wide, 0b10, rd.wide, immr, width as u32 - 1 - n as u32, rn.field(), rd.field()));
        }
        "lsr" => {
            enc.push(bitfield_word(rd.wide, 0b10, rd.wide, n as u32, width as u32 - 1, rn.field(), rd.field()));
        }
        "asr" => {
            enc.push(bitfield_word(rd.wide, 0b00, rd.wide, n as u32, width as u32 - 1, rn.field(), rd.field()));
        }
        "ror" => {
            // extr rd, rn, rn, #n (N = 1 for x registers)
            let word = sf(rd.wide) | 0b100111 << 23 | (rd.wide as u32) << 22 | (rn.field() as u32) << 16 | (n as u32) << 10 | (rn.field() as u32) << 5 | rd.field() as u32;
            enc.push(word);
        }
        _ => unreachable!(),
    }
    Ok(())
}

/// Bitfield group: opc[30:29] (sbfm=00, bfm=01, ubfm=10), N[22],
/// immr[21:16], imms[15:10].
fn bitfield_word(wide: bool, opc: u32, n: bool, immr: u32, imms: u32, rn: u8, rd: u8) -> u32 {
    sf(wide) | opc << 29 | 0b100110 << 23 | (n as u32) << 22 | immr << 16 | imms << 10 | (rn as u32) << 5 | rd as u32
}

fn extend_alias(enc: &mut Enc, mn: &str, ops: &[Operand]) -> Result<(), String> {
    expect_ops(ops, 2, mn)?;
    let rd = reg_of(&ops[0], mn)?;
    let rn = reg_of(&ops[1], mn)?;
    // sxtb/sxth/sxtw/uxtb/uxth/uxtw are sbfm/ubfm with imms = width-1
    // of the *source* class and immr = 0.
    let (opc, imms) = match mn {
        "sxtb" => (0b00, 7),
        "sxth" => (0b00, 15),
        "sxtw" => (0b00, 31),
        "uxtb" => (0b10, 7),
        "uxth" => (0b10, 15),
        "uxtw" => (0b10, 31),
        _ => unreachable!(),
    };
    if mn == "uxtw" {
        if rn.wide {
            return Err(format!("{mn}: source must be a w register"));
        }
        // uxtw is a plain 32-bit move even for an x destination
        // (writing the W register zeroes the upper half).
        enc.push(logical_reg_word(false, 0b01, false, 0, rn.field(), 0, 31, rd.field()));
        return Ok(());
    }
    if mn == "sxtw" {
        if rn.wide {
            return Err(format!("{mn}: source must be a w register"));
        }
        enc.push(bitfield_word(rd.wide, opc, rd.wide, 0, imms, rn.field(), rd.field()));
    } else {
        if rn.wide {
            return Err(format!("{mn}: source must be a w register"));
        }
        if mn == "uxtb" || mn == "uxth" {
            // UXTB/UXTH only have the W form.
            enc.push(bitfield_word(false, opc, false, 0, imms, rn.field(), rd.field()));
        } else {
            enc.push(bitfield_word(rd.wide, opc, rd.wide, 0, imms, rn.field(), rd.field()));
        }
    }
    Ok(())
}

fn arith3(enc: &mut Enc, mn: &str, ops: &[Operand]) -> Result<(), String> {
    let rd = reg_of(&ops[0], mn)?;
    let sf_bit = if rd.wide { 0x80000000 } else { 0 };
    match (mn, ops) {
        ("mul" | "mneg" | "madd" | "msub", _) => {
            // MADD family: op bits at [23:21] = 000 with the sub flag
            // at bit 15; mul/mneg set Ra = xzr.
            let (is_sub, ra, rn, rm) = match (mn, &ops[1..]) {
                ("mul" | "mneg", [Operand::Reg(rn), Operand::Reg(rm)]) => (mn == "mneg", 31u32, rn.field(), rm.field()),
                ("madd" | "msub", [Operand::Reg(rn), Operand::Reg(rm), Operand::Reg(ra)]) => (mn == "msub", ra.field() as u32, rn.field(), rm.field()),
                _ => return Err(err_op(mn)),
            };
            enc.push(sf_bit | 0x1b000000 | ((is_sub as u32) << 15) | (rm as u32) << 16 | ra << 10 | (rn as u32) << 5 | rd.field() as u32);
        }
        ("smaddl" | "smsubl" | "smull" | "smnegl" | "umaddl" | "umsubl" | "umull" | "umnegl", _) => {
            // Long multiply-add: 64-bit Rd/Ra, 32-bit Rn/Rm.
            if !rd.wide {
                return Err(format!("{mn}: destination must be an x register"));
            }
            let u = mn.starts_with('u') as u32;
            let is_sub = mn.contains("msub") || mn.contains("mneg");
            let ra_only_zr = mn.ends_with("ull") || mn.ends_with("negl");
            let (rn, rm, ra) = match (ra_only_zr, &ops[1..]) {
                (true, [Operand::Reg(rn), Operand::Reg(rm)]) => (rn.field(), rm.field(), 31u32),
                (false, [Operand::Reg(rn), Operand::Reg(rm), Operand::Reg(ra)]) => (rn.field(), rm.field(), ra.field() as u32),
                _ => return Err(err_op(mn)),
            };
            enc.push(0x9b200000 | u << 21 | (is_sub as u32) << 15 | (rm as u32) << 16 | ra << 10 | (rn as u32) << 5 | rd.field() as u32);
        }
        ("sdiv" | "udiv", [_, Operand::Reg(rn), Operand::Reg(rm)]) => {
            let lo = if mn == "sdiv" { 0xc00 } else { 0x800 };
            enc.push(sf_bit | 0x1ac00000 | lo | (rm.field() as u32) << 16 | (rn.field() as u32) << 5 | rd.field() as u32);
        }
        _ => return Err(err_op(mn)),
    }
    Ok(())
}

fn cond_code(name: &str) -> Option<u32> {
    Some(match name {
        "eq" | "none" => 0,
        "ne" | "any" => 1,
        "cs" | "hs" | "nlast" => 2,
        "cc" | "lo" | "last" | "ul" => 3,
        "mi" | "first" => 4,
        "pl" | "nfrst" => 5,
        "vs" => 6,
        "vc" => 7,
        "hi" | "pmore" => 8,
        "ls" | "plast" => 9,
        "ge" | "tcont" => 10,
        "lt" | "tstop" => 11,
        "gt" => 12,
        "le" => 13,
        "al" => 14,
        "nv" => 15,
        _ => return None,
    })
}

fn invert_cond(cond: u32) -> u32 {
    cond ^ 1
}

fn cond_alias(enc: &mut Enc, mn: &str, ops: &[Operand]) -> Result<(), String> {
    let (op, use_rn) = match mn {
        // cset/csetm = csinc/csinv with Rm = Rn = xzr.
        "cset" => {
            expect_ops(ops, 2, mn)?;
            (0b01, false)
        }
        "csetm" => {
            expect_ops(ops, 2, mn)?;
            (0b10, false)
        }
        "cinc" | "cinv" | "cneg" => {
            expect_ops(ops, 3, mn)?;
            (
                match mn {
                    "cinc" => 0b01,
                    "cinv" => 0b10,
                    _ => 0b11,
                },
                true,
            )
        }
        _ => unreachable!(),
    };
    let rd = reg_of(&ops[0], mn)?;
    let rn = if use_rn {
        let r = reg_of(&ops[1], mn)?;
        if r.wide != rd.wide {
            return Err(format!("{mn}: operand widths differ"));
        }
        r
    } else {
        Reg {
            num: 31,
            wide: rd.wide,
            kind: RegKind::Zr,
        }
    };
    let cond_name = match ops.last() {
        Some(Operand::Imm { expr: Expr::Sym(name), lsl: None }) if cond_code(name).is_some() => name.as_str(),
        _ => return Err(err_op(mn)),
    };
    let cond = invert_cond(cond_code(cond_name).unwrap());
    let rm = if use_rn { rn.field() } else { 31 };
    enc.push(cond_sel_word(rd.wide, op, rm, cond, rn.field(), rd.field()));
    Ok(())
}

fn cond_sel(enc: &mut Enc, mn: &str, ops: &[Operand]) -> Result<(), String> {
    expect_ops(ops, 4, mn)?;
    let rd = reg_of(&ops[0], mn)?;
    let rn = reg_of(&ops[1], mn)?;
    let rm = reg_of(&ops[2], mn)?;
    if rd.wide != rn.wide || rd.wide != rm.wide {
        return Err(format!("{mn}: operand widths differ"));
    }
    let cond_name = match &ops[3] {
        Operand::Imm { expr: Expr::Sym(name), lsl: None } if cond_code(name).is_some() => name.as_str(),
        _ => return Err(err_op(mn)),
    };
    let cond = cond_code(cond_name).unwrap();
    let op = match mn {
        "csel" => 0b00,
        "csinc" => 0b01,
        "csinv" => 0b10,
        "csneg" => 0b11,
        _ => unreachable!(),
    };
    enc.push(cond_sel_word(rd.wide, op, rm.field(), cond, rn.field(), rd.field()));
    Ok(())
}

/// Conditional select group: the 2-bit op is split across bit 30
/// (csinv/csneg) and bit 10 (csinc/csneg).
fn cond_sel_word(wide: bool, op: u32, rm: u8, cond: u32, rn: u8, rd: u8) -> u32 {
    sf(wide) | (op >> 1) << 30 | 0b110101 << 23 | (op & 1) << 10 | (rm as u32) << 16 | cond << 12 | (rn as u32) << 5 | rd as u32
}

/// Loads/stores. `ldur/stur`-family mnemonics force the unscaled form;
/// plain `ldr/str` auto-select scaled vs unscaled like GNU as.
/// FP/SIMD scalar load/store (`ldr`/`str`/`ldur`/`stur` with an
/// `s`/`d`/`q` register): the GPR encoding with V=1, where the
/// 128-bit form moves size bits to 00 and opc to 3 (load) / 2
/// (store) with imm12 scaled by 16.
fn fp_ldst(enc: &mut Enc, mn: &str, rt: u8, szlog: u8, op: &Operand, ctx: &EvalCtx, line: u32) -> Result<(), String> {
    if !matches!(mn, "ldr" | "str" | "ldur" | "stur") {
        return Err(err_op(mn));
    }
    let (size_bits, opc_load): (u32, u32) = match szlog {
        0 => (0, 1),
        1 => (1, 1),
        2 => (2, 1),
        3 => (3, 1),
        _ => (0, 3),
    };
    let opc = if mn.starts_with("ld") { opc_load } else { opc_load - 1 };
    if mn == "ldr" && szlog < 2 && matches!(op, Operand::Imm { .. } | Operand::LitPool(_)) {
        return Err(format!("{mn}: literal form is not available for b/h registers"));
    }
    if mn == "ldr" && matches!(op, Operand::Imm { .. }) {
        let base = match szlog {
            2 => 0x1c000000,
            3 => 0x5c000000,
            _ => 0x9c000000,
        };
        return emit_ldr19(enc, base, rt, op, ctx);
    }
    if mn == "ldr" {
        if let Operand::LitPool(expr) = op {
            let base = match szlog {
                2 => 0x1c000000,
                3 => 0x5c000000,
                _ => 0x9c000000,
            };
            let pool_op = Operand::Imm {
                expr: Expr::Sym(pool_sym_name(line, expr)),
                lsl: None,
            };
            return emit_ldr19(enc, base, rt, &pool_op, ctx);
        }
    }
    let Operand::Mem(mem) = op else {
        return Err(format!("{mn}: needs a memory operand"));
    };
    let scale = 1i64 << szlog;
    let scaled_word = |imm12: u32| -> u32 { size_bits << 30 | 0b111 << 27 | 1 << 26 | 1 << 24 | opc << 22 | imm12 << 10 | (mem.base.field() as u32) << 5 | rt as u32 };
    let unscaled_word = |imm9: u32, bit10: u32| -> u32 { size_bits << 30 | 0b111 << 27 | 1 << 26 | opc << 22 | (imm9 & 0x1ff) << 12 | bit10 << 10 | (mem.base.field() as u32) << 5 | rt as u32 };
    match (&mem.off, mem.mode) {
        (Some(MemOff::Expr(e)), MemMode::Offset) => {
            let c = imm_const(e, ctx, mn)?;
            if mn.contains("ur") {
                if !(-256..=255).contains(&c) {
                    return Err(format!("{mn}: offset {c} out of range"));
                }
                enc.push(unscaled_word(c as u32, 0));
            } else if c >= 0 && c < 4096 * scale && c % scale == 0 {
                enc.push(scaled_word((c / scale) as u32));
            } else if (-256..=255).contains(&c) {
                enc.push(unscaled_word(c as u32, 0));
            } else {
                return Err(format!("{mn}: offset {c} out of range"));
            }
        }
        (Some(MemOff::Expr(e)), MemMode::PreIndex | MemMode::PostIndex) => {
            let c = imm_const(e, ctx, mn)?;
            if !(-256..=255).contains(&c) {
                return Err(format!("{mn}: offset {c} out of range"));
            }
            enc.push(unscaled_word(c as u32, if mem.mode == MemMode::PreIndex { 3 } else { 1 }));
        }
        (Some(MemOff::RegIndex(rm, kind, amount)), MemMode::Offset) => {
            let explicit = amount.is_some();
            let amount = amount.unwrap_or(0);
            if rm.wide != matches!(kind, ShiftKind::Lsl | ShiftKind::Uxtx | ShiftKind::Sxtx) {
                return Err(format!("{mn}: index register width does not match the extend type"));
            }
            if amount != 0 && amount != szlog as i64 {
                return Err(format!("{mn}: index shift must be 0 or {szlog}"));
            }
            let opt = match kind {
                ShiftKind::Lsl | ShiftKind::Uxtx => 0b011,
                ShiftKind::Uxtw => 0b010,
                ShiftKind::Sxtw => 0b110,
                ShiftKind::Sxtx => 0b111,
                _ => return Err(format!("{mn}: invalid index extend type")),
            };
            let s_bit = (explicit && amount == szlog as i64) as u32;
            enc.push(size_bits << 30 | 0b111 << 27 | 1 << 26 | opc << 22 | 1 << 21 | (rm.field() as u32) << 16 | opt << 13 | s_bit << 12 | 0b10 << 10 | (mem.base.field() as u32) << 5 | rt as u32);
        }
        (None, MemMode::Offset) => {
            if mn.contains("ur") {
                enc.push(unscaled_word(0, 0));
            } else {
                enc.push(scaled_word(0));
            }
        }
        _ => return Err(err_op(mn)),
    }
    Ok(())
}

/// Synthetic symbol naming a literal-pool entry: unique per
/// (source line, expression), so the encoder's fixup and the
/// assembler's appended entry agree across passes.
pub(crate) fn pool_sym_name(line: u32, expr: &Expr) -> String {
    let mut hash: u64 = 0xcbf29ce484222325;
    for b in format!("{expr:?}").bytes() {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!(".Lglccpool{line}_{hash:x}")
}

fn ldst(enc: &mut Enc, mn: &str, ops: &[Operand], ctx: &EvalCtx, line: u32) -> Result<(), String> {
    let force_unscaled = mn.contains("ur");
    // Unprivileged forms (`ldtr`/`sttr`): the unscaled encoding with
    // bits[11:10] = 0b10, offset form only.
    let unpriv = mn.starts_with("ldtr") || mn.starts_with("sttr");
    let base_mn = match mn {
        "ldur" => "ldr",
        "stur" => "str",
        "ldurb" => "ldrb",
        "sturb" => "strb",
        "ldurh" => "ldrh",
        "sturh" => "strh",
        "ldursb" => "ldrsb",
        "ldursh" => "ldrsh",
        "ldursw" => "ldrsw",
        "ldtr" => "ldr",
        "ldtrb" => "ldrb",
        "ldtrh" => "ldrh",
        "ldtrsb" => "ldrsb",
        "ldtrsh" => "ldrsh",
        "ldtrsw" => "ldrsw",
        "sttr" => "str",
        "sttrb" => "strb",
        "sttrh" => "strh",
        _ => mn,
    };
    let is_load = base_mn.starts_with("ld");
    expect_ops(ops, 2, mn)?;
    if let Operand::VecReg(n, sz) = ops[0] {
        return fp_ldst(enc, mn, n, sz, &ops[1], ctx, line);
    }
    if let Operand::LitPool(expr) = &ops[1] {
        if mn != "ldr" {
            return Err(err_op(mn));
        }
        let rt = reg_of(&ops[0], mn)?;
        let base = if rt.wide { 0x58000000 } else { 0x18000000 };
        let pool_op = Operand::Imm {
            expr: Expr::Sym(pool_sym_name(line, expr)),
            lsl: None,
        };
        return emit_ldr19(enc, base, rt.field(), &pool_op, ctx);
    }
    let rt = reg_of(&ops[0], mn)?;
    // Literal form: `ldr rt, label` is PC-relative imm19, not memory.
    // A bare `sp` operand names the label (register names only shadow
    // symbols outside literal position in GNU as).
    if matches!(mn, "ldr" | "ldrsw") && matches!(&ops[1], Operand::Reg(r) if r.kind == RegKind::Sp) {
        let name = if matches!(&ops[1], Operand::Reg(r) if r.wide) { "sp" } else { "wsp" };
        let lit = Operand::Imm {
            expr: Expr::Sym(name.to_string()),
            lsl: None,
        };
        let base = match mn {
            "ldrsw" => 0x98000000,
            _ if rt.wide => 0x58000000,
            _ => 0x18000000,
        };
        return emit_ldr19(enc, base, rt.field(), &lit, ctx);
    }
    if matches!(mn, "ldr" | "ldrsw") && matches!(&ops[1], Operand::Imm { .. }) {
        if mn == "ldrsw" && !rt.wide {
            return Err("ldrsw needs an x register".into());
        }
        let base = match mn {
            "ldrsw" => 0x98000000,
            _ if rt.wide => 0x58000000,
            _ => 0x18000000,
        };
        return emit_ldr19(enc, base, rt.field(), &ops[1], ctx);
    }
    let Operand::Mem(mem) = &ops[1] else {
        return Err(format!("{mn}: needs a memory operand"));
    };
    // size (log2) and opc for the load/store group.
    let (size_log2, opc) = match base_mn {
        "strb" => (0, 0),
        "ldrb" => (0, 1),
        "strh" => (1, 0),
        "ldrh" => (1, 1),
        "str" => {
            if rt.wide {
                (3, 0)
            } else {
                (2, 0)
            }
        }
        "ldr" => {
            if rt.wide {
                (3, 1)
            } else {
                (2, 1)
            }
        }
        "ldrsb" => {
            if rt.wide {
                (0, 2)
            } else {
                (0, 3)
            }
        }
        "ldrsh" => {
            if rt.wide {
                (1, 2)
            } else {
                (1, 3)
            }
        }
        "ldrsw" => (2, 2),
        _ => return Err(format!("unreachable ldst `{mn}'")),
    };
    if base_mn == "ldrsw" && !rt.wide {
        return Err("ldrsw needs an x register".into());
    }
    if !is_load && base_mn != "str" && base_mn != "strb" && base_mn != "strh" {
        return Err(format!("unreachable ldst `{mn}'"));
    }
    let size = 1u64 << size_log2;

    let scaled_word = |imm12: u32| -> u32 { (size_log2 as u32) << 30 | 0b111 << 27 | 1 << 24 | opc << 22 | imm12 << 10 | (mem.base.field() as u32) << 5 | rt.field() as u32 };
    let unscaled_word = |imm9: u32, bit10: u32| -> u32 {
        (size_log2 as u32) << 30 | 0b111 << 27 | opc << 22 | (imm9 & 0x1ff) << 12 | bit10 << 10 | (mem.base.field() as u32) << 5 | rt.field() as u32
    };

    match (&mem.off, mem.mode) {
        (Some(MemOff::Expr(e)), MemMode::Offset) => {
            let (kind, val) = e.eval_mod(ctx)?;
            match (kind, val) {
                (None, RValue::Const(c)) => {
                    if unpriv {
                        if !(-256..=255).contains(&c) {
                            return Err(format!("{mn}: offset {c} out of range"));
                        }
                        enc.push(unscaled_word(c as u32, 2));
                    } else if force_unscaled {
                        if !(-256..=255).contains(&c) {
                            return Err(format!("{mn}: offset {c} out of range"));
                        }
                        enc.push(unscaled_word(c as u32, 0));
                    } else if c >= 0 && (c as u64) < 4096 * size && c % (size as i64) == 0 {
                        enc.push(scaled_word((c as u64 / size) as u32));
                    } else if (-256..=255).contains(&c) {
                        enc.push(unscaled_word(c as u32, 0));
                    } else {
                        return Err(format!("{mn}: offset {c} out of range"));
                    }
                }
                (Some(ModKind::Lo12), v) => {
                    if force_unscaled || unpriv {
                        return Err(err_op(mn));
                    }
                    enc.push(scaled_word(0));
                    enc.fixup(0, 4, v, false, FieldLayout::A64LdstImm12);
                }
                (Some(ModKind::GotLo12), v) => {
                    enc.push(scaled_word(0));
                    enc.fixup(0, 4, v, false, FieldLayout::A64GotLo12);
                }
                _ => return Err(format!("{mn}: offset must be constant or :lo12:")),
            }
        }
        (Some(MemOff::Expr(e)), MemMode::PreIndex | MemMode::PostIndex) => {
            if unpriv {
                return Err(err_op(mn));
            }
            let c = imm_const(e, ctx, mn)?;
            if !(-256..=255).contains(&c) {
                return Err(format!("{mn}: offset {c} out of range"));
            }
            enc.push(unscaled_word(c as u32, if mem.mode == MemMode::PreIndex { 3 } else { 1 }));
        }
        (Some(MemOff::RegIndex(rm, kind, amount)), MemMode::Offset) => {
            let explicit = amount.is_some();
            let amount = amount.unwrap_or(0);
            if rm.wide != matches!(kind, ShiftKind::Lsl | ShiftKind::Uxtx | ShiftKind::Sxtx) {
                return Err(format!("{mn}: index register width does not match the extend type"));
            }
            if amount != 0 && amount != size_log2 as i64 {
                return Err(format!("{mn}: index shift must be 0 or {size_log2}"));
            }
            let opt = match kind {
                ShiftKind::Lsl | ShiftKind::Uxtx => 0b011,
                ShiftKind::Uxtw => 0b010,
                ShiftKind::Sxtw => 0b110,
                ShiftKind::Sxtx => 0b111,
                _ => return Err(format!("{mn}: invalid index extend type")),
            };
            let s = (explicit && amount == size_log2 as i64) as u32;
            enc.push(
                (size_log2 as u32) << 30
                    | 0b111 << 27
                    | opc << 22
                    | 1 << 21
                    | (rm.field() as u32) << 16
                    | opt << 13
                    | s << 12
                    | 0b10 << 10
                    | (mem.base.field() as u32) << 5
                    | rt.field() as u32,
            );
        }
        (None, MemMode::Offset) => {
            if unpriv {
                enc.push(unscaled_word(0, 2));
            } else if force_unscaled {
                enc.push(unscaled_word(0, 0));
            } else {
                enc.push(scaled_word(0));
            }
        }
        _ => return Err(err_op(mn)),
    }
    Ok(())
}

fn ldp_stp(enc: &mut Enc, mn: &str, ops: &[Operand], ctx: &EvalCtx) -> Result<(), String> {
    expect_ops(ops, 3, mn)?;
    let Operand::Mem(mem) = &ops[2] else {
        return Err(format!("{mn}: needs a memory operand"));
    };
    if matches!(mem.off, Some(MemOff::RegIndex(..))) {
        return Err(format!("{mn}: register-index addressing is not supported"));
    }
    let non_temp = mn.ends_with("np");
    if non_temp && mem.mode != MemMode::Offset {
        return Err(err_op(mn));
    }
    let gpr_base = match (mn, mem.mode) {
        ("ldp", MemMode::Offset) => 0xa9400000,
        ("stp", MemMode::Offset) => 0xa9000000,
        ("ldp", MemMode::PostIndex) => 0xa8c00000,
        ("stp", MemMode::PostIndex) => 0xa8800000,
        ("ldp", MemMode::PreIndex) => 0xa9c00000,
        ("stp", MemMode::PreIndex) => 0xa9800000,
        ("ldnp", _) => 0xa8400000,
        ("stnp", _) => 0xa8000000,
        ("ldpsw", MemMode::Offset) => 0x69400000,
        ("ldpsw", MemMode::PostIndex) => 0x68c00000,
        ("ldpsw", MemMode::PreIndex) => 0x69c00000,
        _ => unreachable!(),
    };
    let (rt1f, rt2f, step, mut word): (u32, u32, i64, u32) = match (&ops[0], &ops[1]) {
        (Operand::Reg(r1), Operand::Reg(r2)) => {
            if r1.wide != r2.wide {
                return Err(format!("{mn}: operand widths differ"));
            }
            let mut w = gpr_base;
            if mn == "ldpsw" && !r1.wide {
                return Err(format!("{mn}: destination must be an x register"));
            }
            if !r1.wide {
                w &= !0x80000000;
            }
            (r1.field() as u32, r2.field() as u32, if r1.wide && mn != "ldpsw" { 8 } else { 4 }, w)
        }
        (Operand::VecReg(n1, sz1), Operand::VecReg(n2, sz2)) => {
            if sz1 != sz2 {
                return Err(format!("{mn}: operand sizes differ"));
            }
            // FP pair: size class (S=0, D=1, Q=2) in bits[31:30]
            // with V=1, over the GPR base's mode/opc bits.
            let w = (gpr_base & 0x3bff_ffff) | (((*sz1 - 2) as u32) << 30) | (1 << 26);
            (*n1 as u32, *n2 as u32, 1i64 << *sz1, w)
        }
        _ => return Err(format!("`{mn}': operand must be a register")),
    };
    word |= rt2f << 10 | (mem.base.field() as u32) << 5 | rt1f;
    match &mem.off {
        None => enc.push(word),
        Some(MemOff::Expr(e)) => {
            let c = imm_const(e, ctx, mn)?;
            let imm7 = c / step;
            if c % step != 0 || !(-64..=63).contains(&imm7) {
                return Err(format!("{mn}: offset {c} out of range"));
            }
            enc.push(word | ((imm7 as u32 & 0x7f) << 15));
        }
        _ => return Err(err_op(mn)),
    }
    Ok(())
}

fn adr(enc: &mut Enc, mn: &str, ops: &[Operand], ctx: &EvalCtx) -> Result<(), String> {
    expect_ops(ops, 2, mn)?;
    let rd = reg_of(&ops[0], mn)?;
    let (kind, val) = match &ops[1] {
        Operand::Imm { expr, lsl: None } => expr.eval_mod(ctx)?,
        _ => return Err(err_op(mn)),
    };
    if mn == "adr" && kind.is_some() {
        return Err("adr does not take relocation modifiers".into());
    }
    if mn == "adrp" && matches!(kind, Some(ModKind::Lo12) | Some(ModKind::GotLo12)) {
        return Err("adrp does not take :lo12:/got_lo12:".into());
    }
    let base = if mn == "adrp" { 0x90000000 } else { 0x10000000 };
    match val {
        RValue::Const(c) => {
            let pc = ctx.cur_off;
            let d = if mn == "adrp" { ((c & !0xfff) >> 12).wrapping_sub((pc & !0xfff) >> 12) } else { c - pc };
            if !fits_signed(d, 21) {
                return Err(format!("{mn}: target {c:#x} out of range"));
            }
            enc.push(base | (rd.field() as u32) | ((d as u32 & 3) << 29) | (((d >> 2) as u32 & 0x7ffff) << 5));
        }
        v => {
            enc.push(base | rd.field() as u32);
            let layout = match kind {
                Some(ModKind::Got) => FieldLayout::A64GotPage,
                _ if mn == "adrp" => FieldLayout::A64AdrpImm21,
                _ => FieldLayout::A64Imm21,
            };
            enc.fixup(0, 4, v, true, layout);
        }
    }
    Ok(())
}

/// b / bl / b.cond. External and other-section targets always get a
/// relocation; same-section targets are patched in place with the
/// estimate and keep their relocation (GNU as behavior).
fn emit_branch(enc: &mut Enc, ops: &[Operand], cond: Option<u32>, link: bool, ctx: &EvalCtx) -> Result<(), String> {
    expect_ops(ops, 1, "b")?;
    let target = match &ops[0] {
        Operand::Imm { expr, lsl: None } => expr,
        _ => return Err("branch target must be an address".into()),
    };
    let base = match cond {
        Some(c) => 0x54000000 | c,
        None => {
            if link {
                0x94000000
            } else {
                0x14000000
            }
        }
    };
    let layout = if cond.is_some() { FieldLayout::A64Imm19 } else { FieldLayout::A64Imm26 };
    let field_bits = if cond.is_some() { 19 } else { 26 };
    match target.eval(ctx)? {
        RValue::Const(c) => {
            let d = c - ctx.cur_off;
            if d & 3 != 0 || !fits_signed(d >> 2, field_bits) {
                return Err(format!("branch target {c:#x} out of range or misaligned"));
            }
            let field = ((d >> 2) as u32) & if cond.is_some() { 0x7ffff } else { 0x3ffffff };
            enc.push(base | field << if cond.is_some() { 5 } else { 0 });
        }
        v => {
            enc.push(base);
            enc.fixup(0, 4, v, true, layout);
        }
    }
    Ok(())
}

fn emit_imm19(enc: &mut Enc, word: u32, rt: u8, target_op: &Operand, ctx: &EvalCtx) -> Result<(), String> {
    emit_imm_branch(enc, word, rt, target_op, ctx, 19, FieldLayout::A64Imm19)
}

fn emit_ldr19(enc: &mut Enc, word: u32, rt: u8, target_op: &Operand, ctx: &EvalCtx) -> Result<(), String> {
    emit_imm_branch(enc, word, rt, target_op, ctx, 19, FieldLayout::A64Ldr19)
}

fn emit_imm14(enc: &mut Enc, word: u32, rt: u8, target_op: &Operand, ctx: &EvalCtx) -> Result<(), String> {
    emit_imm_branch(enc, word, rt, target_op, ctx, 14, FieldLayout::A64Imm14)
}

/// Emit a compare-and-branch with an `imm19`/`imm14` PC-relative field
/// at bit 5, scaled by four.
fn emit_imm_branch(enc: &mut Enc, word: u32, rt: u8, target_op: &Operand, ctx: &EvalCtx, bits: u32, layout: FieldLayout) -> Result<(), String> {
    let target = match target_op {
        Operand::Imm { expr, lsl: None } => expr,
        _ => return Err("branch target must be an address".into()),
    };
    let word = word | rt as u32;
    match target.eval(ctx)? {
        RValue::Const(c) => {
            let d = c - ctx.cur_off;
            if d & 3 != 0 || !fits_signed(d >> 2, bits) {
                return Err(format!("branch target {c:#x} out of range or misaligned"));
            }
            let field = (d as u32 >> 2) & ((1u32 << bits) - 1);
            enc.push(word | field << 5);
        }
        v => {
            enc.push(word);
            enc.fixup(0, 4, v, true, layout);
        }
    }
    Ok(())
}

fn barrier(enc: &mut Enc, mn: &str, ops: &[Operand], ctx: &EvalCtx) -> Result<(), String> {
    if ops.len() > 1 {
        return Err(err_op(mn));
    }
    let base = match mn {
        "dmb" => 0xd50330bf,
        "dsb" => 0xd503309f,
        _ => 0xd50330df,
    };
    // DSB nXS variants (Armv8.7): fixed words, also spelled
    // numerically as #16/#20/#24/#28.
    let nxs_word = |name: &str| -> Option<u32> {
        Some(match name {
            "oshnxs" => 0xd503323f,
            "nshnxs" => 0xd503363f,
            "ishnxs" => 0xd5033a3f,
            "synxs" => 0xd5033e3f,
            _ => return None,
        })
    };
    match ops.first() {
        None => enc.push(base | 0xf << 8),
        Some(Operand::Imm { expr: Expr::Sym(name), lsl: None }) => {
            if let Some(w) = nxs_word(name) {
                if mn != "dsb" {
                    return Err(format!("{mn}: nxs barrier option `{name}' is not accepted"));
                }
                enc.push(w);
                return Ok(());
            }
            if mn == "isb" && name != "sy" {
                return Err("isb takes only `sy'".into());
            }
            let code: u32 = match name.as_str() {
                "sy" => 0xf,
                "st" => 0xe,
                "ld" => 0xd,
                "ish" => 0xb,
                "ishst" => 0xa,
                "ishld" => 0x9,
                "nsh" => 0x7,
                "nshst" => 0x6,
                "nshld" => 0x5,
                "osh" => 0x3,
                "oshst" => 0x2,
                "oshld" => 0x1,
                _ => return Err(format!("unknown barrier option `{name}'")),
            };
            enc.push(base | code << 8);
        }
        Some(Operand::Imm { expr, lsl: None }) => {
            let v = imm_const_val(expr, None, ctx, mn)?;
            if mn == "dsb" && matches!(v, 16 | 20 | 24 | 28) {
                enc.push(0xd503323f + ((v - 16) / 4) as u32 * 0x400);
            } else if (0..=15).contains(&v) {
                enc.push(base | (v as u32) << 8);
            } else {
                return Err(format!("{mn}: immediate {v} out of range"));
            }
        }
        _ => return Err(err_op(mn)),
    }
    Ok(())
}

/// ccmp/ccmn: register form (`ccmp rn, rm, #nzcv, cond`) and
/// immediate form (`ccmp rn, #imm5, #nzcv, cond`).
fn cond_cmp(enc: &mut Enc, mn: &str, ops: &[Operand], ctx: &EvalCtx) -> Result<(), String> {
    expect_ops(ops, 4, mn)?;
    let rn = reg_of(&ops[0], mn)?;
    let cond = match &ops[3] {
        Operand::Imm { expr: Expr::Sym(name), lsl: None } => cond_code(name).ok_or_else(|| format!("unknown condition `{name}'"))?,
        _ => return Err(err_op(mn)),
    };
    let nzcv = match &ops[2] {
        Operand::Imm { expr, lsl: None } => imm_const_val(expr, None, ctx, mn)?,
        _ => return Err(err_op(mn)),
    };
    if !(0..=15).contains(&nzcv) {
        return Err(format!("{mn}: condition flags #nzcv {nzcv} out of range"));
    }
    let base = match (mn, rn.wide) {
        ("ccmp", true) => 0xfa400000,
        ("ccmp", false) => 0x7a400000,
        (_, true) => 0xba400000,
        _ => 0x3a400000,
    };
    enc.push(match &ops[1] {
        Operand::Reg(rm) => base | (rm.field() as u32) << 16 | cond << 12 | (rn.field() as u32) << 5 | nzcv as u32,
        Operand::Imm { expr, lsl: None } => {
            let imm5 = imm_const_val(expr, None, ctx, mn)?;
            if !(0..=31).contains(&imm5) {
                return Err(format!("{mn}: immediate {imm5} out of range"));
            }
            base | (imm5 as u32) << 16 | cond << 12 | 1 << 11 | (rn.field() as u32) << 5 | nzcv as u32
        }
        _ => return Err(err_op(mn)),
    });
    Ok(())
}

/// prfm: the Rt field carries the prefetch operation (imm5).
fn prfm(enc: &mut Enc, ops: &[Operand], ctx: &EvalCtx) -> Result<(), String> {
    let mn = "prfm";
    expect_ops(ops, 2, mn)?;
    let imm5: u32 = match &ops[0] {
        Operand::Imm { expr: Expr::Sym(name), lsl: None } => prfop(name).ok_or_else(|| format!("unknown prefetch operation `{name}'"))?,
        Operand::Imm { expr, lsl: None } => {
            let v = imm_const_val(expr, None, ctx, mn)?;
            if !(0..=31).contains(&v) {
                return Err(format!("{mn}: prefetch operation {v} out of range"));
            }
            v as u32
        }
        _ => return Err(err_op(mn)),
    };
    // Literal form: `prfm prfop, label`.
    if matches!(&ops[1], Operand::Imm { .. }) {
        return emit_ldr19(enc, 0xd8000000, imm5 as u8, &ops[1], ctx);
    }
    let Operand::Mem(mem) = &ops[1] else {
        return Err(format!("{mn}: needs a memory operand"));
    };
    // Size field is 3 (8-byte access scaling); opc[23:22] = 2.
    let scaled_word = |imm12: u32| -> u32 { 3 << 30 | 0b111 << 27 | 1 << 24 | 2 << 22 | imm12 << 10 | (mem.base.field() as u32) << 5 | imm5 };
    let unscaled_word = |imm9: u32| -> u32 { 3 << 30 | 0b111 << 27 | 2 << 22 | (imm9 & 0x1ff) << 12 | (mem.base.field() as u32) << 5 | imm5 };
    match (&mem.off, mem.mode) {
        (Some(MemOff::Expr(e)), MemMode::Offset) => {
            let c = imm_const(e, ctx, mn)?;
            if c >= 0 && c < 4096 * 8 && c % 8 == 0 {
                enc.push(scaled_word((c / 8) as u32));
            } else if (-256..=255).contains(&c) {
                enc.push(unscaled_word(c as u32));
            } else {
                return Err(format!("{mn}: offset {c} out of range"));
            }
        }
        (Some(MemOff::RegIndex(rm, kind, amount)), MemMode::Offset) => {
            let explicit = amount.is_some();
            let amount = amount.unwrap_or(0);
            if rm.wide != matches!(kind, ShiftKind::Lsl | ShiftKind::Uxtx | ShiftKind::Sxtx) {
                return Err(format!("{mn}: index register width does not match the extend type"));
            }
            if amount != 0 && amount != 3 {
                return Err(format!("{mn}: index shift must be 0 or 3"));
            }
            let opt = match kind {
                ShiftKind::Lsl | ShiftKind::Uxtx => 0b011,
                ShiftKind::Uxtw => 0b010,
                ShiftKind::Sxtw => 0b110,
                ShiftKind::Sxtx => 0b111,
                _ => return Err(format!("{mn}: invalid index extend type")),
            };
            let s = (explicit && amount == 3) as u32;
            enc.push(3 << 30 | 0b111 << 27 | 2 << 22 | 1 << 21 | (rm.field() as u32) << 16 | opt << 13 | s << 12 | 0b10 << 10 | (mem.base.field() as u32) << 5 | imm5);
        }
        (None, MemMode::Offset) => enc.push(scaled_word(0)),
        _ => return Err(err_op(mn)),
    }
    Ok(())
}

/// Prefetch-operation names to their imm5 field:
/// `type[4:3] | (level-1)[2:1] | stream`.
fn prfop(name: &str) -> Option<u32> {
    let (ty, rest) = name.strip_prefix("pld").map(|r| (0, r)).or_else(|| name.strip_prefix("pli").map(|r| (1, r))).or_else(|| name.strip_prefix("pst").map(|r| (2, r)))?;
    let (level, stream) = match rest {
        "l1keep" => (1, 0),
        "l1strm" => (1, 1),
        "l2keep" => (2, 0),
        "l2strm" => (2, 1),
        "l3keep" => (3, 0),
        "l3strm" => (3, 1),
        "slckeep" => (4, 0),
        "slcstrm" => (4, 1),
        _ => return None,
    };
    Some(ty << 3 | (level - 1) << 1 | stream)
}

fn ldstx(enc: &mut Enc, mn: &str, ops: &[Operand]) -> Result<(), String> {
    // Pair exclusives: size<<30 | 0x08200000 | L<<22 | Rs<<16 |
    // o0<<15 | Rt2<<10 | Rn<<5 | Rt (Rs=31 on loads).
    if matches!(mn, "stxp" | "stlxp" | "ldxp" | "ldaxp") {
        let plain_base = |op: &Operand| match op {
            Operand::Mem(MemOp {
                base,
                off: None | Some(MemOff::Expr(Expr::Int(0))),
                mode: MemMode::Offset,
            }) => Some(*base),
            _ => None,
        };
        let load = mn.starts_with("ld");
        let (rs, rt, rt2, mem_op) = if load {
            match ops {
                [Operand::Reg(a), Operand::Reg(b), m] => (31u8, *a, *b, m),
                _ => return Err(err_op(mn)),
            }
        } else {
            match ops {
                [Operand::Reg(s), Operand::Reg(a), Operand::Reg(b), m] => {
                    if s.wide {
                        return Err("stxp status register must be a w register".into());
                    }
                    (s.field(), *a, *b, m)
                }
                _ => return Err(err_op(mn)),
            }
        };
        let Some(base) = plain_base(mem_op) else { return Err(err_op(mn)) };
        if rt.wide != rt2.wide {
            return Err(format!("{mn}: operand widths differ"));
        }
        let size_log2 = if rt.wide { 3 } else { 2 };
        enc.push(
            size_log2 << 30
                | 0x08200000
                | (load as u32) << 22
                | (rs as u32) << 16
                | ((mn.contains("lxp") || mn.contains("axp")) as u32) << 15
                | (rt2.field() as u32) << 10
                | (base.field() as u32) << 5
                | rt.field() as u32,
        );
        return Ok(());
    }
    // (family remainder with size bits cleared, sized?)
    let (rem, sized): (u32, Option<u32>) = match mn {
        "ldxr" => (0x085f7c00, None),
        "ldxrb" => (0x085f7c00, Some(0)),
        "ldxrh" => (0x085f7c00, Some(1)),
        "ldaxr" => (0x085ffc00, None),
        "ldaxrb" => (0x085ffc00, Some(0)),
        "ldaxrh" => (0x085ffc00, Some(1)),
        "ldarb" => (0x08dffc00, Some(0)),
        "ldarh" | "ldar" => (0x08dffc00, if mn == "ldarh" { Some(1) } else { None }),
        "stxr" => (0x08007c00, None),
        "stxrb" => (0x08007c00, Some(0)),
        "stxrh" => (0x08007c00, Some(1)),
        "stlxr" => (0x0800fc00, None),
        "stlxrb" => (0x0800fc00, Some(0)),
        "stlxrh" => (0x0800fc00, Some(1)),
        "stlrb" => (0x089ffc00, Some(0)),
        "stlrh" | "stlr" => (0x089ffc00, if mn == "stlrh" { Some(1) } else { None }),
        "ldaprb" => (0x38bfc000, Some(0)),
        "ldaprh" | "ldapr" => (0x38bfc000, if mn == "ldaprh" { Some(1) } else { None }),
        "stllrb" => (0x089f7c00, Some(0)),
        "stllrh" | "stllr" => (0x089f7c00, if mn == "stllrh" { Some(1) } else { None }),
        "ldlarb" => (0x08df7c00, Some(0)),
        "ldlarh" | "ldlar" => (0x08df7c00, if mn == "ldlarh" { Some(1) } else { None }),
        _ => return Err(err_op(mn)),
    };
    let plain_mem = |op: &Operand| match op {
        Operand::Mem(MemOp {
            base,
            off: None | Some(MemOff::Expr(Expr::Int(0))),
            mode: MemMode::Offset,
        }) => Some(*base),
        _ => None,
    };
    match ops {
        [Operand::Reg(rt), mem_op] if mn.starts_with("ld") || mn.starts_with("stlr") || mn.starts_with("stllr") => {
            let Some(base) = plain_mem(mem_op) else { return Err(err_op(mn)) };
            // Unsuffixed forms take size from the data register width;
            // the `b`/`h` forms are sized (w registers only, and for
            // `ldar`/`stlr` that is also GNU's rule).
            let size_log2 = sized.unwrap_or(if rt.wide { 3 } else { 2 });
            if sized.is_some() && rt.wide {
                return Err(format!("`{mn}': operand must be a w register"));
            }
            enc.push(size_log2 << 30 | rem | (base.field() as u32) << 5 | rt.field() as u32);
        }
        [Operand::Reg(rs), Operand::Reg(rt), mem_op] if mn.starts_with("stxr") || mn.starts_with("stlxr") => {
            let Some(base) = plain_mem(mem_op) else { return Err(err_op(mn)) };
            if rs.wide {
                return Err("stxr status register must be a w register".into());
            }
            if sized.is_some() && rt.wide {
                return Err(format!("`{mn}': operand must be a w register"));
            }
            let size_log2 = sized.unwrap_or(if rt.wide { 3 } else { 2 });
            enc.push(size_log2 << 30 | rem | (rs.field() as u32) << 16 | (base.field() as u32) << 5 | rt.field() as u32);
        }
        _ => return Err(err_op(mn)),
    }
    Ok(())
}

// ---------------------------------------------------------------------
// Finalization: fixup patching and relocation emission
// ---------------------------------------------------------------------

fn finalize_fixup(data: &mut [u8], f: &Fixup, symbols: &[Symbol], relocs: &mut Vec<Reloc>) -> Result<(), Vec<String>> {
    match f.layout {
        FieldLayout::Flat => {
            match &f.val {
                RValue::Const(_) => Ok(()),
                v => {
                    // GNU as leaves the field zero and carries the
                    // value in the relocation addend, even for
                    // same-section targets.
                    // Cross-section `sym - .` is PC-relative (PREL32/64),
                    // like GNU as; plain symbol references are absolute.
                    let r_type = match (f.size, v) {
                        (4, RValue::RelDiff { .. } | RValue::RelDiffExtern { .. }) => R_AARCH64_PREL32.0,
                        (8, RValue::RelDiff { .. } | RValue::RelDiffExtern { .. }) => R_AARCH64_PREL64.0,
                        (4, _) => R_AARCH64_ABS32.0,
                        (8, _) => R_AARCH64_ABS64.0,
                        _ => return Err(vec!["unsupported data relocation size".into()]),
                    };
                    push_reloc(relocs, f, symbols, v, r_type);
                    Ok(())
                }
            }
        }
        FieldLayout::A64Imm26 => {
            let r_type = if word_bit(data, f.offset, 31) { R_AARCH64_CALL26.0 } else { R_AARCH64_JUMP26.0 };
            pcrel_finalize(data, f, symbols, relocs, r_type, |d| (d >> 2) as u32 & 0x3ffffff, 0x3ffffff, 26)
        }
        FieldLayout::A64Imm19 => {
            let r_type = R_AARCH64_CONDBR19.0;
            pcrel_finalize(data, f, symbols, relocs, r_type, |d| ((d >> 2) as u32 & 0x7ffff) << 5, 0x00ffffe0, 19)
        }
        FieldLayout::A64Ldr19 => {
            pcrel_finalize(data, f, symbols, relocs, R_AARCH64_LD_PREL_LO19.0, |d| ((d >> 2) as u32 & 0x7ffff) << 5, 0x00ffffe0, 19)
        }
        FieldLayout::A64Imm14 => pcrel_finalize(data, f, symbols, relocs, R_AARCH64_TSTBR14.0, |d| ((d >> 2) as u32 & 0x3fff) << 5, 0x0007ffe0, 14),
        FieldLayout::A64Imm21 => {
            // adr resolves same-section targets in place (no reloc).
            pcrel_finalize(
                data,
                f,
                symbols,
                relocs,
                R_AARCH64_ADR_PREL_LO21.0,
                |d| ((d & 3) as u32) << 29 | (((d >> 2) as u32) & 0x7ffff) << 5,
                0x60ffffe0,
                21,
            )
        }
        FieldLayout::A64AdrpImm21 => {
            // adrp's page result depends on the section's final
            // address, so even same-section targets keep a reloc and
            // an unpatched field.
            match &f.val {
                RValue::Const(_) => Ok(()),
                v => {
                    push_reloc(relocs, f, symbols, v, R_AARCH64_ADR_PREL_PG_HI21.0);
                    Ok(())
                }
            }
        }
        FieldLayout::A64GotPage => match &f.val {
            RValue::Const(_) => Ok(()),
            v => {
                push_reloc(relocs, f, symbols, v, R_AARCH64_ADR_GOT_PAGE.0);
                Ok(())
            }
        },
        FieldLayout::A64GotLo12 => match &f.val {
            RValue::Const(_) => Ok(()),
            v => {
                push_reloc(relocs, f, symbols, v, R_AARCH64_LD64_GOT_LO12_NC.0);
                Ok(())
            }
        },
        FieldLayout::A64Imm12 => match &f.val {
            RValue::Const(_) => Ok(()),
            v => {
                if let RValue::SectVal { sect, .. } = v
                    && *sect == f.section
                {
                    patch_bits(data, f.offset, 0x003ffc00, 10, (sym_off(v) & 0xfff) as u32);
                }
                push_reloc(relocs, f, symbols, v, R_AARCH64_ADD_ABS_LO12_NC.0);
                Ok(())
            }
        },
        FieldLayout::A64LdstImm12 => match &f.val {
            RValue::Const(_) => Ok(()),
            v => {
                let scale = (word_field(data, f.offset, 31, 30) as u64).min(3);
                let r_type = match scale {
                    0 => R_AARCH64_LDST8_ABS_LO12_NC.0,
                    1 => R_AARCH64_LDST16_ABS_LO12_NC.0,
                    2 => R_AARCH64_LDST32_ABS_LO12_NC.0,
                    _ => R_AARCH64_LDST64_ABS_LO12_NC.0,
                };
                if let RValue::SectVal { sect, .. } = v
                    && *sect == f.section
                {
                    patch_bits(data, f.offset, 0x003ffc00, 10, ((sym_off(v) & 0xfff) >> scale) as u32);
                }
                push_reloc(relocs, f, symbols, v, r_type);
                Ok(())
            }
        },
        FieldLayout::A64MovwAbs { r_type, group } => match &f.val {
            RValue::Const(_) => Ok(()),
            v => {
                if let RValue::SectVal { sect, .. } = v
                    && *sect == f.section
                {
                    patch_bits(data, f.offset, 0x001fffe0, 5, ((sym_off(v) >> (16 * group as i64)) & 0xffff) as u32);
                }
                push_reloc(relocs, f, symbols, v, r_type);
                Ok(())
            }
        },
        FieldLayout::A64Imm16 => Ok(()),
        _ => Err(vec!["internal error: unexpected fixup layout".into()]),
    }
}

/// Resolves a PC-relative field: same-section targets are patched with
/// the real displacement (and keep their relocation), others keep GNU
/// as's estimate. `delta` is the branch distance.
fn pcrel_finalize(data: &mut [u8], f: &Fixup, symbols: &[Symbol], relocs: &mut Vec<Reloc>, r_type: u32, spread: impl Fn(i64) -> u32, mask: u32, bits: u32) -> Result<(), Vec<String>> {
    match &f.val {
        RValue::Const(_) => Ok(()),
        v => {
            // Same-section branches to local targets resolve
            // statically — GNU as patches the field and emits no
            // relocation. Global targets keep a relocation (the
            // symbol may be interposed). Anything else stays at
            // zero with a relocation; the linker computes the value.
            let global_target = matches!(v, RValue::SectVal { sym: Some(i), .. } if symbols.get(*i).is_some_and(|s| s.global));
            if let RValue::SectVal { sect, off, .. } = v
                && *sect == f.section
                && !global_target
            {
                let d = *off - f.pcrel_base();
                if !fits_signed(d >> 2, bits) {
                    return Err(vec![format!("branch displacement {d} out of range")]);
                }
                patch_bits(data, f.offset, mask, 0, spread(d));
                return Ok(());
            }
            push_reloc(relocs, f, symbols, v, r_type);
            Ok(())
        }
    }
}

fn word_bit(data: &[u8], off: i64, bit: u32) -> bool {
    (word_at(data, off) >> bit) & 1 == 1
}

fn word_at(data: &[u8], off: i64) -> u32 {
    u32::from_le_bytes(data[off as usize..off as usize + 4].try_into().unwrap())
}

fn word_field(data: &[u8], off: i64, hi: u32, lo: u32) -> u32 {
    (word_at(data, off) >> lo) & ((1u32 << (hi - lo + 1)) - 1)
}

fn patch_bits(data: &mut [u8], off: i64, mask: u32, shift: u32, val: u32) {
    let pos = off as usize;
    let w = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap());
    let w = (w & !mask) | (val << shift & mask);
    data[pos..pos + 4].copy_from_slice(&w.to_le_bytes());
}

/// GNU as's in-place estimate for an unresolved pc-relative target.
fn sym_off(v: &RValue) -> i64 {
    match v {
        RValue::Const(c) => *c,
        RValue::SectVal { off, .. } | RValue::RelDiff { off, .. } | RValue::RelDiffExtern { off, .. } => *off,
        RValue::AbsDiff { .. } => 0,
        RValue::ExternRef { off, .. } => *off,
    }
}

/// Emits a relocation for `val` the way GNU as does: against the
/// referenced symbol (addend = value offset past it), falling back to
/// the section for unnamed section offsets.
fn push_reloc(relocs: &mut Vec<Reloc>, f: &Fixup, symbols: &[Symbol], val: &RValue, r_type: u32) {
    let (target, addend) = match val {
        RValue::ExternRef { sym, off } => (Target::Symbol(*sym), *off),
        // Local symbols relocate against the section, like GNU as;
        // global/weak defined symbols keep their name.
        RValue::SectVal { sect, off, sym } => match sym {
            Some(i) if symbols.get(*i).is_some_and(|s| s.global || s.weak) => {
                (Target::Symbol(*i), off - symbols[*i].value)
            }
            _ => (Target::Section(*sect), *off),
        },
        RValue::RelDiff { sect, off, .. } => (Target::Section(*sect), *off),
        RValue::RelDiffExtern { sym, off } => (Target::Symbol(*sym), *off),
        RValue::AbsDiff { .. } => panic!("glcc glasm: cross-section difference has no single relocation on aarch64"),
        RValue::Const(_) => return,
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
}

// ---------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------

fn reg_of(op: &Operand, mn: &str) -> Result<Reg, String> {
    match op {
        Operand::Reg(r) => Ok(*r),
        _ => Err(format!("`{mn}': operand must be a register")),
    }
}

fn imm_const(e: &Expr, ctx: &EvalCtx, mn: &str) -> Result<i64, String> {
    match e.eval(ctx)? {
        RValue::Const(c) => Ok(c),
        _ => Err(format!("`{mn}': immediate must be constant")),
    }
}

fn imm_const_val(e: &Expr, lsl: Option<&Expr>, ctx: &EvalCtx, mn: &str) -> Result<i64, String> {
    if lsl.is_some() {
        return Err(format!("`{mn}': this immediate does not take an `lsl' suffix"));
    }
    imm_const(e, ctx, mn)
}

fn amount_const(e: &Expr, mn: &str) -> Result<i64, String> {
    match e {
        Expr::Int(v) => Ok(*v),
        _ => Err(format!("`{mn}': shift amount must be constant")),
    }
}

fn shift_field(kind: ShiftKind) -> Result<u32, String> {
    Ok(kind.field())
}

/// GNU as's logical-immediate encoding: the value must repeat with
/// period esize, and the esize-bit pattern must be a rotation of a run
/// of ones. The largest esize wins (gas tries register width down).
pub fn encode_logical_imm(v: u64, is64: bool) -> Option<(u32, u32, u32)> {
    let (width, mut esize) = if is64 { (64u32, 64u64) } else { (32, 32) };
    let mask = if is64 { u64::MAX } else { 0xffff_ffff };
    let v = v & mask;
    if v == 0 || v == mask {
        return None;
    }
    while esize >= 2 {
        let emask = if esize >= 64 { u64::MAX } else { (1u64 << esize) - 1 };
        let p = v & emask;
        let mut rep = true;
        let mut shift = esize;
        while shift < width as u64 {
            if (v >> shift) & emask != p {
                rep = false;
                break;
            }
            shift += esize;
        }
        if rep {
            for r in 0..esize {
                let rot = if esize >= 64 { p.rotate_left(r as u32) } else { (p << r | p >> (esize - r)) & emask };
                if rot != 0 && rot != emask && (rot + 1).is_power_of_two() {
                    let s = 63 - rot.leading_zeros();
                    let n = (is64 && esize == 64) as u32;
                    let len = esize.trailing_zeros();
                    let imms = s | ((0x3fu32 << (len + 1)) & 0x3f);
                    return Some((n, r as u32, imms));
                }
            }
        }
        esize /= 2;
    }
    None
}
