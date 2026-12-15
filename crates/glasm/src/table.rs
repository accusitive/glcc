//! Table-driven instruction matching and encoding, ported from nasm's
//! `asm/assemble.c` (find_match/matches/jmp_match/calcsize/gencode and
//! process_ea) over the generated instruction tables in `insns_gen`.

use crate::encoding::{Encoded, FixupReq};
use crate::expr::{EvalCtx, Expr, ModKind, RValue};
use crate::insn::{Operand, X86Insn, eaf, op};
use crate::insns_gen::{self, Template, if_};
use std::cell::Cell;

// REX bits (nasm.h).
#[allow(non_upper_case_globals)]
const REX_B: u32 = 0x01;
const REX_X: u32 = 0x02;
const REX_R: u32 = 0x04;
const REX_W: u32 = 0x08;
const REX_L: u32 = 0x20;
const REX_P: u32 = 0x40;
const REX_H: u32 = 0x80;
const REX_NH: u32 = 0x0200;
const REX_B1: u32 = 0x1000;
const REX_X1: u32 = 0x2000;
const REX_R1: u32 = 0x4000;
const REX_NW: u32 = 0x8000;
const REX_BV: u32 = 0x10000;
const REX_XV: u32 = 0x20000;
const REX_RV: u32 = 0x40000;
const REX_MASK: u32 = 0x4f;
#[allow(non_upper_case_globals)]
const REX_rB: u32 = REX_B | REX_B1 | REX_BV | REX_H | REX_P;
#[allow(non_upper_case_globals)]
const REX_rX: u32 = REX_X | REX_X1 | REX_XV | REX_H | REX_P;
#[allow(non_upper_case_globals)]
const REX_rR: u32 = REX_R | REX_R1 | REX_RV | REX_H | REX_P;

// iflag masks (bit indices from insns_gen::if_).
const IF_TSMASK: u32 = (1 << 18) - (1 << 10); // IF_SB .. IF_SZ
const IF_SMASK: u32 = (1 << 23) - (1 << 10); // IF_SB .. IF_SX
const IF_ARMASK: u32 = (1 << 10) - (1 << 5); // IF_AR0 .. IF_AR4
const IF_SMMASK: u32 = (1 << 5) - 1; // IF_SM0 .. IF_SM4
const IFM_OSIZE: u32 = 1 << if_::OSIZE;
const IFM_ASIZE: u32 = 1 << if_::ASIZE;
fn itemp_has(t: &Template, bit: u32) -> bool {
    t.f[(bit >> 5) as usize] & (1 << (bit & 31)) != 0
}

fn itemp_smask(t: &Template) -> u32 {
    t.f[0] & IF_SMASK
}

fn itemp_arx(t: &Template) -> u32 {
    (t.f[0] & IF_ARMASK) >> if_::AR0
}

fn itemp_smx(t: &Template) -> u32 {
    (t.f[0] & IF_SMMASK) >> if_::SM0
}

fn mode_to_op(bits: u8) -> u64 {
    (bits as u64) << (32 - 3)
}

// Prefix states (subset of nasm's `enum prefixes`).
const P_NONE: i32 = 0;
const P_A16: i32 = 1;
const P_A32: i32 = 2;
const P_A64: i32 = 3;
const P_ASP: i32 = 4;
const P_LOCK: i32 = 5;
const P_O16: i32 = 6;
const P_O32: i32 = 7;
const P_O64: i32 = 8;
const P_OSP: i32 = 9;
const P_REP: i32 = 10;
const P_REPE: i32 = 11;
const P_REPNE: i32 = 12;
const P_REPNZ: i32 = 13;
const P_REPZ: i32 = 14;
const P_WAIT: i32 = 15;
const P_XACQUIRE: i32 = 16;
const P_XRELEASE: i32 = 17;
const P_BND: i32 = 18;
const P_NOBND: i32 = 19;
const P_REX: i32 = 20;
const P_REX2: i32 = 21;
const P_EVEX: i32 = 22;
const P_VEX: i32 = 23;
const P_VEX3: i32 = 24;
const P_VEX2: i32 = 25;
const P_NF: i32 = 26;
const P_ZU: i32 = 27;
// Segment overrides (nasm keeps them in the PPS_SEG prefix slot).
const P_CS: i32 = 28;
const P_DS: i32 = 29;
const P_ES: i32 = 30;
const P_SS: i32 = 31;
const P_FS: i32 = 32;
const P_GS: i32 = 33;

const PFE_NULL: i32 = -1;
const PFE_ERR: i32 = -2;
const PFE_WHAT: i32 = -3;
const PFE_MULTI: i32 = -4;

fn prefix_byte(pfx: i32, bits: u8, _gcc16: bool) -> i32 {
    match pfx {
        P_WAIT => 0x9b,
        P_LOCK => 0xf0,
        P_REPNE | P_REPNZ | P_XACQUIRE | P_BND => 0xf2,
        P_REPE | P_REPZ | P_REP | P_XRELEASE => 0xf3,
        P_A16 => {
            if bits == 64 {
                PFE_ERR
            } else if bits == 32 {
                0x67
            } else {
                PFE_NULL
            }
        }
        P_A32 => {
            if bits != 32 {
                0x67
            } else {
                PFE_NULL
            }
        }
        P_ASP => 0x67,
        P_O16 => {
            if bits != 16 {
                0x66
            } else {
                PFE_NULL
            }
        }
        P_O32 => {
            if bits == 16 {
                0x66
            } else {
                PFE_NULL
            }
        }
        P_O64 => {
            if bits == 64 {
                PFE_NULL
            } else {
                PFE_ERR
            }
        }
        P_OSP => 0x66,
        P_REX | P_VEX | P_EVEX | P_VEX3 | P_VEX2 | P_REX2 => PFE_MULTI,
        P_CS => 0x2e,
        P_DS => 0x3e,
        P_ES => 0x26,
        P_SS => 0x36,
        P_FS => 0x64,
        P_GS => 0x65,
        P_NF | P_NOBND | P_ZU | P_NONE => PFE_NULL,
        _ => PFE_WHAT,
    }
}

/// An evaluated operand value: absolute, section-relative or external.
#[derive(Clone, Copy, Debug, Default)]
pub struct Val {
    pub value: i64,
    /// Section index the value is relative to; None means absolute.
    pub segment: Option<usize>,
    /// Symbol index for extern references.
    pub extern_sym: Option<usize>,
    /// A forward reference that wasn't resolvable this pass (nasm's
    /// OPFLAG_UNKNOWN).
    pub unknown: bool,
    /// Plain absolute constant.
    pub known: bool,
    /// A cross-section difference (`ext - .`): to_rvalue restores
    /// the RelDiff/RelDiffExtern form instead of a plain reference.
    pub diff: bool,
    /// An `@suffix` relocation modifier on the source expression.
    pub mod_kind: Option<ModKind>,
    /// Defining symbol for section-relative values, if any (used
    /// by the finalizer's @PLT defined-global check; to_rvalue
    /// still emits section references like GNU as).
    pub sym: Option<usize>,
}

impl Val {
    fn from_rvalue(rv: &RValue) -> Val {
        match rv {
            RValue::Const(v) => Val {
                value: *v,
                known: true,
                ..Default::default()
            },
            RValue::SectVal { sect, off, sym } => Val {
                value: *off,
                segment: Some(*sect),
                sym: *sym,
                ..Default::default()
            },
            RValue::ExternRef { sym, off } => Val {
                value: *off,
                extern_sym: Some(*sym),
                ..Default::default()
            },
            RValue::RelDiff { sect, off, .. } => Val {
                value: *off,
                segment: Some(*sect),
                diff: true,
                ..Default::default()
            },
            RValue::AbsDiff { .. } => Val {
                value: 0,
                known: false,
                ..Default::default()
            },
            RValue::RelDiffExtern { sym, off } => Val {
                value: *off,
                extern_sym: Some(*sym),
                diff: true,
                ..Default::default()
            },
        }
    }

    fn to_rvalue(self) -> RValue {
        if self.diff {
            if let Some(sym) = self.extern_sym {
                return RValue::RelDiffExtern { sym, off: self.value };
            }
            if let Some(sect) = self.segment {
                return RValue::RelDiff { sect, off: self.value, sym: None };
            }
        }
        if let Some(sym) = self.extern_sym {
            RValue::ExternRef { sym, off: self.value }
        } else if let Some(sect) = self.segment {
            RValue::SectVal {
                sect,
                off: self.value,
                sym: self.sym,
            }
        } else {
            RValue::Const(self.value)
        }
    }
}

/// The evaluated form of an `Operand` — nasm's `struct operand`.
#[derive(Clone, Debug)]
struct NOperand {
    ty: u64,
    basereg: i32,
    indexreg: i32,
    scale: u8,
    eaflags: u32,
    /// Immediate or displacement value (nasm's single `offset` field).
    off: Val,
    /// The operand's `@suffix` relocation modifier, if any.
    mod_kind: Option<ModKind>,
    /// EVEX decorators (copied from the source operand).
    mask: i32,
    zero: bool,
    bcast: bool,
    bcast_n: u32,
    round: i8,
    sae: bool,
}

#[derive(Default, Clone)]
struct Ea {
    modrm: u8,
    sib: u8,
    sib_present: bool,
    bytes: u32,
    disp8: i8,
    disp8_ok: bool,
    rip: bool,
    rex: u32,
}

/// Prefix state captured by a VEX/XOP or EVEX bytecode (`\240`..`\270`).
#[derive(Clone, Copy)]
struct VexState {
    evex: bool,
    /// Operand whose register fills vvvv (None = 0).
    vvvv_op: Option<usize>,
    /// VEX: the tmm byte (tt|mmmmm). EVEX: unused (map lives in p[0]).
    cm: u8,
    /// VEX: the wlp template byte.
    wlp: u8,
    /// EVEX: the three XOR template bytes p1 p2 p3.
    p: [u8; 3],
    /// EVEX tuple type (the `\3tt` byte minus 0300).
    tuple: u8,
    /// Template carries IF_WW: W comes from the REX.W machinery.
    ww: bool,
}

impl VexState {
    /// The W bit: from REX.W for WW templates, else the template byte.
    fn w(&self, rex: u32) -> bool {
        if self.ww {
            rex & REX_W != 0
        } else if self.evex {
            self.p[1] & 0x80 != 0
        } else {
            self.wlp & 0x80 != 0
        }
    }
    /// Compressed-displacement shift for this tuple (nasm disp8.h).
    fn disp8_shift(&self, bcast: bool, rex: u32) -> u32 {
        if !self.evex {
            return 0;
        }
        let w = self.w(rex) as u32;
        let ll = ((self.p[2] >> 5) & 3) as u32;
        match self.tuple {
            1 => {
                if bcast {
                    2 + w
                } else {
                    ll + 4
                }
            } // fv
            2 => {
                if bcast {
                    2 + w
                } else {
                    ll + 3
                }
            } // hv
            3 => ll + 4,  // fvm
            4 => 0,       // t1s8
            5 => 1,       // t1s16
            7 => 2,       // t1f32
            8 => 3,       // t1f64
            15 => 4,      // m128
            6 => 2 + w,   // t1s
            9 => 3 + w,   // t2
            10 => 4 + w,  // t4
            11 => 5 + w,  // t8
            12 => ll + 3, // hvm
            13 => ll + 2, // qvm
            14 => ll + 1, // ovm
            16 => {
                if ll == 0 {
                    3
                } else {
                    ll + 4
                }
            } // dup
            _ => 0,
        }
    }
}

/// nasm's `struct insn` subset.
struct InsState {
    bits: u8,
    op_size: u8,
    addr_size: u8,
    rex: u32,
    /// Computed prefix states, indexed by prefix slot.
    prefixes: [i32; 9],
    /// Prefix requirements from the encoding (SSE-style extensions).
    need_pfx: [i32; 9],
    ea: Ea,
    ops: Vec<NOperand>,
    loc_sect: usize,
    loc_off: i64,
    /// Legacy map number from the 0355-0357 bytecodes (0 = none).
    vex_cm: u8,
    /// REX2 (APX) prefix requested by `\350`/`\351` bytecodes.
    rex2: bool,
    /// VEX/XOP/EVEX prefix state from the `\240`..`\270` bytecodes.
    vex: Option<VexState>,
    /// GAS-dialect template preference (GNU canonical forms over
    /// NASM's shorter aliases: cdqe-as-movsxd, B8-r imm32).
    gnu_pref: bool,
    /// `{load}` (1) / `{store}` (-1) direction forcer, 0 = none.
    force_dir: i8,
    /// Explicit user operand-size prefix (P_O16/P_O32/P_O64), which
    /// template size bytecodes must not overwrite.
    user_osize: i32,
    /// APX `{nf}`: set the NF bit in a promoted EVEX prefix.
    apx_nf: bool,
    /// APX ZU (`imulzu`): set the ND/ZU bit in a promoted EVEX prefix.
    apx_zu: bool,
    /// `.arch` names an AVX10 generation: prefer EVEX encodings.
    prefer_evex: bool,
    /// `{noimm8s}`: demote imm8-sign-extended templates.
    noimm8s: bool,
    /// `.code16gcc` mode (32-bit operand/address defaults).
    gcc16: bool,
}

// Prefix slots, in emit order.
const PPS_WAIT: usize = 0;
const PPS_SEG: usize = 1;
const PPS_ASIZE: usize = 2;
const PPS_LOCK: usize = 3;
const PPS_OSIZE: usize = 4;
const PPS_REP: usize = 5;
#[allow(dead_code)]
const PPS_REX: usize = 6;
#[allow(dead_code)]
const PPS_NF: usize = 7;
#[allow(dead_code)]
const PPS_ZU: usize = 8;

// match_result ranking: errors low, MOK_* above all; a higher rank wins.
const MERR_INVALOP: i32 = 0;
const MERR_OPSIZEINVAL: i32 = 1;
const MERR_OPSIZEMISSING: i32 = 2;
#[allow(dead_code)]
const MERR_OPSIZEMISMATCH: i32 = 3;
const MERR_BADMODE: i32 = 13;
#[allow(dead_code)]
const MERR_ENCMISMATCH: i32 = 15;
const MERR_REGSETSIZE: i32 = 18;
const MERR_REGSET: i32 = 19;
#[allow(dead_code)]
const MERR_WRONGIMM: i32 = 20;
const MOK_FIRST: i32 = 21;
const MOK_GOOD: i32 = 30;
/// A match that only succeeded via the memory-operand REGISTER
/// relaxation; accepted only when no exact template matches.
const MRELAXED: i32 = -50;

fn regflag(o: &NOperand) -> u64 {
    if o.basereg < 0 {
        return 0;
    }
    insns_gen::REGS[o.basereg as usize].flags
}

fn regval(o: &NOperand) -> i32 {
    if o.ty & op::IMMEDIATE != 0 {
        return o.off.value as i32;
    }
    if o.basereg < 0 {
        return 0;
    }
    insns_gen::REGS[o.basereg as usize].val
}

fn is_register(id: i32) -> bool {
    id >= 0
}

fn rexflags(val: i32, flags: u64, mask: u32) -> u32 {
    if val < 0 || flags & op::REGISTER == 0 {
        return 0;
    }
    let mut rex = 0u32;
    if val & 8 != 0 {
        rex |= REX_B | REX_X | REX_R;
    }
    if val & 16 != 0 {
        rex |= REX_B1 | REX_X1 | REX_R1;
    }
    if flags & op::REG_CLASS_VECTOR != 0 {
        rex |= REX_BV | REX_XV | REX_RV;
    } else if flags & (op::REG_GPR | op::BITS8) == (op::REG_GPR | op::BITS8) {
        if op::REG_HIGH & !flags == 0 {
            // AH, CH, DH, BH: REX forbidden.
            rex |= REX_H;
        } else if val >= 4 {
            // SPL, BPL, SIL, DIL, or extended: prefix required.
            rex |= REX_P;
        }
    }
    rex & mask
}

fn op_rexflags(o: &NOperand, mask: u32) -> u32 {
    if !is_register(o.basereg) {
        return 0;
    }
    rexflags(regval(o), regflag(o), mask)
}

/// Evaluates one operand, computing opflags the way nasm's parser does.
fn eval_operand(o: &Operand, ctx: &EvalCtx) -> Result<NOperand, String> {
    let unknown = Cell::new(false);
    let mut sub = EvalCtx {
        cur_sect: ctx.cur_sect,
        cur_off: ctx.cur_off,
        syms: ctx.syms,
        optimistic: ctx.optimistic,
        unknown_hit: Some(&unknown),
        norvc: ctx.norvc,
        pic: false,
    };
    let eval_expr = |e: &Expr, ctx: &mut EvalCtx| -> Result<Val, String> {
        unknown.set(false);
        let (rewritten, size_reloc) = crate::expr::rewrite_size(e, |name| {
            ctx.syms.lookup(name).map(|sv| {
                if !sv.extern_ && !sv.global {
                    Some(sv.size)
                } else {
                    None
                }
            })
        });
        let (kind, stripped) = rewritten.strip_mod();
        let rv = stripped.eval(ctx)?;
        let mut v = Val::from_rvalue(&rv);
        v.mod_kind = if size_reloc { Some(crate::expr::ModKind::Size) } else { kind };
        v.unknown = unknown.get();
        Ok(v)
    };

    // Memory operands carry the GEN_OPTYPE(3) bit (op::MEMORY = 8|REGMEM);
    // registers are REGMEM|REGISTER without it.
    if o.imm.is_none() && o.disp.is_none() {
        // Register operand: no offset value involved.
        return Ok(NOperand {
            ty: o.ty,
            basereg: o.basereg,
            indexreg: o.indexreg,
            scale: o.scale,
            eaflags: o.eaflags,
            off: Val::default(),
            mod_kind: None,
            mask: o.mask,
            zero: o.zero,
            bcast: o.bcast,
            bcast_n: o.bcast_n,
            round: o.round,
            sae: o.sae,
        });
    }
    let is_mem = o.disp.is_some() && o.ty & (op::MEMORY & !op::REGMEM) != 0;
    if is_mem {
        let d = o.disp.as_ref().ok_or("memory operand without displacement")?;
        let off = eval_expr(d, &mut sub)?;
        let mut ty = o.ty;
        if off.known {
            ty |= op::IMM_KNOWN;
        }
        Ok(NOperand {
            ty,
            basereg: o.basereg,
            indexreg: o.indexreg,
            scale: o.scale,
            eaflags: o.eaflags,
            mod_kind: off.mod_kind,
            off,
            mask: o.mask,
            zero: o.zero,
            bcast: o.bcast,
            bcast_n: o.bcast_n,
            round: o.round,
            sae: o.sae,
        })
    } else {
        let imm = o.imm.as_ref().ok_or("expected immediate operand")?;
        let v = eval_expr(imm, &mut sub)?;
        let mut ty = o.ty | op::IMM_NORMAL;
        if v.known {
            // Immediate subclass flags, as nasm's parser computes them.
            ty |= op::IMM_KNOWN;
            if v.value == 1 {
                ty |= op::UNITY;
            }
            if (-128..=127).contains(&v.value) {
                ty |= op::SBYTEWORD | op::SBYTEDWORD;
            }
            if (-0x8000_0000..=0x7fff_ffff).contains(&v.value) {
                ty |= op::SDWORD;
            }
            if (0..=0xffff_ffff).contains(&v.value) {
                ty |= op::UDWORD;
            }
        }
        Ok(NOperand {
            ty,
            basereg: o.basereg,
            indexreg: o.indexreg,
            scale: o.scale,
            eaflags: o.eaflags,
            mod_kind: v.mod_kind,
            off: v,
            mask: o.mask,
            zero: o.zero,
            bcast: o.bcast,
            bcast_n: o.bcast_n,
            round: o.round,
            sae: o.sae,
        })
    }
}

// ---------------------------------------------------------------------
// Effective address computation (port of process_ea)
// ---------------------------------------------------------------------

fn process_ea(input: &mut NOperand, rfield: i32, rflags: u64, ins: &mut InsState) -> Result<(), String> {
    ins.ea = Ea::default();
    let ea = &mut ins.ea;
    ea.rex |= rexflags(rfield, rflags, REX_rR);

    if input.ty & op::REGISTER != 0 {
        // Direct register operand.
        if !is_register(input.basereg) {
            return Err("invalid register operand".into());
        }
        if regflag(input) & op::REG_EA != op::REG_EA {
            return Err("invalid register in r/m position".into());
        }
        ea.rex |= op_rexflags(input, REX_rB);
        ea.sib_present = false;
        ea.bytes = 0;
        ea.modrm = (3 << 6) | ((rfield as u8 & 7) << 3) | (regval(input) as u8 & 7);
        return Ok(());
    }

    if input.basereg == -1 && (input.indexreg == -1 || input.scale == 0) {
        if ins.addr_size == 16 && input.eaflags & eaf::REL == 0 {
            // 16-bit absolute: mod00 rm110 disp16.
            ea.sib_present = false;
            ea.bytes = 2;
            ea.modrm = ((rfield as u8 & 7) << 3) | 6;
            ea.rip = false;
            return Ok(());
        }
        // Pure offset: RIP-relative or absolute.
        if ins.bits == 64 && input.ty & op::IMMEDIATE != 0 && input.eaflags & eaf::ABS == 0 && input.eaflags & eaf::REL != 0 {
            input.ty |= op::IP_REL;
        }
        // SIB-form absolute in 64-bit mode (even under addr32);
        // plain disp32 (mod00 rm101) in 32-bit addressing.
        if input.eaflags & eaf::SIB != 0 || (ins.bits == 64 && input.eaflags & eaf::REL == 0 && input.ty & (op::IP_REL & !op::MEMORY) == 0) {
            // SIB-form absolute address (modrm rm=4, sib base=101).
            ea.sib_present = true;
            // Keep an explicit scale (`-30(,%riz,2)`): the SIB byte
            // carries it even though the index register is absent.
            let ss = if input.scale == 0 { 0 } else { input.scale.trailing_zeros() };
            ea.sib = ((ss as u8) << 6) | (4 << 3) | 5;
            ea.bytes = 4;
            ea.modrm = ((rfield as u8 & 7) << 3) | 4;
            ea.rip = false;
        } else {
            ea.sib_present = false;
            ea.bytes = 4;
            ea.modrm = ((rfield as u8 & 7) << 3) | 5;
            ea.rip = ins.bits == 64 && (ins.addr_size == 64 || input.eaflags & eaf::REL != 0);
        }
        return Ok(());
    }

    // Indirection.
    let mut i = input.indexreg;
    let s = input.scale;
    if s == 0 {
        i = -1;
    }
    // An external symbol is not an absolute displacement: it needs a
    // relocation even when it has a base register (`sym(%rdx)').
    let known = !input.off.unknown && input.off.segment.is_none() && input.off.extern_sym.is_none();
    let o = input.off.value;
    // EVEX compressed displacement: scale by the tuple size. The
    // rounding/sae decorator on the destination also sets EVEX.b.
    let dest_rounds = ins.ops.first().is_some_and(|d| d.round >= 0 || d.sae);
    let shift = match &ins.vex {
        Some(v) => v.disp8_shift(input.bcast || dest_rounds, ins.rex),
        None => 0,
    };
    if std::env::var_os("GLASM_DEBUG_SHIFT").is_some() {
        eprintln!("SHIFT {shift} vex={:?}", ins.vex.as_ref().map(|v| (v.evex, v.tuple, v.p)));
    }

    let (mut it, mut ix) = if is_register(i) {
        (insns_gen::REGS[i as usize].val, insns_gen::REGS[i as usize].flags)
    } else {
        (-1, 0u64)
    };
    let (mut bt, mut bx) = if is_register(input.basereg) {
        (insns_gen::REGS[input.basereg as usize].val, insns_gen::REGS[input.basereg as usize].flags)
    } else {
        (-1, 0u64)
    };

    let reg16 = |flags: u64| flags & op::BITS16 != 0 && flags & op::BITS32 == 0;
    if ins.addr_size == 16 && (bt == -1 || reg16(bx)) && (it == -1 || reg16(ix)) {
        // 16-bit addressing: bx/bp with si/di, or a single
        // bx/bp/si/di register; no scale, no SIB.
        if ix & op::REG_CLASS_VECTOR != 0 || bx & op::REG_CLASS_VECTOR != 0 {
            return Err("invalid effective address: 16-bit addressing only".into());
        }
        if it != -1 && s != 1 {
            return Err("invalid effective address: 16-bit addressing has no scale".into());
        }
        // Intel syntax writes the pair in either order (`[si+bx]`);
        // canonicalize to bx/bp base + si/di index.
        if matches!(bt, 6 | 7) && matches!(it, 3 | 5) {
            std::mem::swap(&mut bt, &mut it);
            std::mem::swap(&mut bx, &mut ix);
        }
        let rm: u8 = match (bt, it) {
            (3, 6) => 0,
            (3, 7) => 1,
            (5, 6) => 2,
            (5, 7) => 3,
            (6, -1) => 4,
            (7, -1) => 5,
            (5, -1) => 6,
            (3, -1) => 7,
            _ => return Err("invalid effective address: bad 16-bit register combination".into()),
        };
        let bp_alone = rm == 6;
        let mod_ = memory_mod(
            input.eaflags,
            o,
            known,
            !bp_alone,
            ea,
            shift,
            true,
            ins.prefixes[PPS_NF] == P_NF,
            ins.prefixes[PPS_ZU] == P_ZU,
        );
        ea.sib_present = false;
        ea.bytes = match mod_ {
            0 => 0,
            1 => 1,
            _ => 2,
        };
        ea.modrm = (mod_ << 6) | ((rfield as u8 & 7) << 3) | rm;
        ea.rip = false;
        return Ok(());
    }

    // Long mode: only 64-bit registers may take part (32-bit ones
    // under a 32-bit address-size prefix).
    let bad_reg = |flags: u64| {
        if ins.addr_size == 32 || (ins.addr_size == 16 && flags & op::BITS32 != 0) {
            flags & (op::BITS32 | op::BITS64 | op::REG_CLASS_VECTOR) == 0
        } else if ins.addr_size == 16 {
            flags & (op::BITS16 | op::REG_CLASS_VECTOR) == 0
        } else {
            flags & (op::BITS64 | op::REG_CLASS_VECTOR) == 0
        }
    };
    if (it != -1 && bad_reg(ix)) || (bt != -1 && bad_reg(bx)) {
        return Err(if ins.addr_size == 32 {
            "invalid effective address: 16-bit register in 32-bit addressing".into()
        } else {
            "invalid effective address: 64-bit addressing only".into()
        });
    }

    if bt == -1 && s == 1 && it != -1 && input.eaflags & (eaf::SIB | eaf::MIB) == 0 {
        // Make single reg base.
        bt = it;
        bx = ix;
        it = -1;
        ix = 0;
    }
    if it != -1 && it == 4 && ix & op::REG_CLASS_GPR != 0 {
        if s == 1 {
            // Swap ESP into base if scale is 1.
            std::mem::swap(&mut it, &mut bt);
            std::mem::swap(&mut ix, &mut bx);
        } else {
            return Err("invalid effective address: ESP cannot be scaled index".into());
        }
    }
    if it != -1 && !matches!(s, 1 | 2 | 4 | 8) {
        return Err("invalid effective address".into());
    }

    if it == -1 && bt != -1 && (bt & 7) != 4 && input.eaflags & eaf::SIB == 0 {
        // No SIB needed.
        let rm = bt & 7;
        let mod_ = memory_mod(
            input.eaflags,
            o,
            known,
            rm != 5,
            ea,
            shift,
            ins.addr_size == 16,
            ins.prefixes[PPS_NF] == P_NF,
            ins.prefixes[PPS_ZU] == P_ZU,
        );
        ea.sib_present = false;
        ea.bytes = if mod_ == 2 { 4 } else { mod_ as u32 };
        ea.modrm = (mod_ << 6) | ((rfield as u8 & 7) << 3) | rm as u8;
    } else {
        let (scale, index) = if it == -1 {
            // No index register: an explicit %eiz/%riz (eaf::SIB set
            // by the parser) keeps its scale bits; a bare scale-only
            // form (`(%esp,2)`) drops them.
            let sc = if input.eaflags & eaf::SIB != 0 {
                match s {
                    1 => 0u8,
                    2 => 1,
                    4 => 2,
                    8 => 3,
                    _ => 0,
                }
            } else {
                0u8
            };
            (sc, 4u8)
        } else {
            let sc = match s {
                1 => 0u8,
                2 => 1,
                4 => 2,
                8 => 3,
                _ => unreachable!(),
            };
            (sc, (it & 7) as u8)
        };
        let (base, mod_) = if bt == -1 {
            (5u8, 0u8)
        } else {
            let base = (bt & 7) as u8;
            let mod_ = memory_mod(
                input.eaflags,
                o,
                known,
                base != 5,
                ea,
                shift,
                ins.addr_size == 16,
                ins.prefixes[PPS_NF] == P_NF,
                ins.prefixes[PPS_ZU] == P_ZU,
            );
            (base, mod_)
        };
        ea.sib_present = true;
        ea.bytes = if bt == -1 || mod_ == 2 { 4 } else { mod_ as u32 };
        ea.modrm = (mod_ << 6) | ((rfield as u8 & 7) << 3) | 4;
        ea.sib = (scale << 6) | (index << 3) | base;
    }
    ea.rex |= rexflags(it, ix, REX_rX);
    ea.rex |= rexflags(bt, bx, REX_rB);
    Ok(())
}

/// Selects the ModRM mod for a memory operand with displacement and
/// records the disp8 bookkeeping (nasm's `memory_mod`).
fn memory_mod(eaflags: u32, o: i64, known: bool, zerook: bool, ea: &mut Ea, shift: u32, addr16: bool, force_disp8: bool, force_disp32: bool) -> u8 {
    ea.disp8 = (o >> shift) as i8;
    // A displacement like 0xffffffff truncates to -1 for disp8
    // purposes when the original value is the sign/zero extension
    // of its low bits (`-0xffffffff` does not qualify); the
    // truncation width follows the addressing size (16 in addr16).
    let (trunc, zero_ext) = if addr16 {
        (o as i16 as i64, o == (o as i16 as u16) as i64)
    } else {
        (o as i32 as i64, o == (o as i32) as u32 as i64)
    };
    ea.disp8_ok = known && (((ea.disp8 as i64) << shift) == o || (shift == 0 && trunc == ea.disp8 as i64 && (o == trunc || zero_ext)));
    if eaflags & eaf::WORDOFFS != 0 {
        return 2;
    }
    if eaflags & eaf::BYTEOFFS != 0 {
        return 1;
    }
    if !known {
        return 2;
    }
    // `{disp8}` forces the one-byte form when it fits (even for a
    // zero displacement); `{disp32}` forces the four-byte form.
    if force_disp32 && !addr16 {
        return 2;
    }
    if force_disp8 && ea.disp8_ok {
        return 1;
    }
    if o == 0 && zerook {
        return 0;
    }
    if ea.disp8_ok { 1 } else { 2 }
}

// ---------------------------------------------------------------------
// calcsize / gencode: the bytecode interpreter
// ---------------------------------------------------------------------

struct Encoder {
    bytes: Vec<u8>,
    fixups: Vec<FixupReq>,
    /// Total instruction length from calcsize; needed for rel8 checks.
    inslen: i64,
    rex_done: bool,
}

impl Encoder {
    fn raw(&mut self, b: u8) {
        self.bytes.push(b);
    }
    fn field_layout(&mut self, val: &Val, size: u8, pcrel: bool, layout: crate::encoding::FieldLayout, field_kind: u8) {
        // x86 PC-relative displacements are relative to max(field end,
        // estimated instruction end); `inslen` is only an estimate and
        // can come out shorter than the emitted bytes, hence the max
        // (nasm clamps its tail adjustment at zero the same way).
        let rel_base = (self.bytes.len() as i64 + size as i64).max(self.inslen).max(0) as u32;
        self.fixups.push(FixupReq {
            at: self.bytes.len(),
            size,
            val: val.to_rvalue(),
            pcrel,
            field_kind,
            rel32s: false,
            rel_base,
            layout,
        });
        self.bytes.extend(std::iter::repeat_n(0, size as usize));
    }
    fn bytes_field(&mut self, v: i64, size: u8) {
        for i in 0..size as u16 {
            self.bytes.push((v >> (i * 8)) as u8);
        }
    }
}

fn out_imm(enc: &mut Encoder, o: &NOperand, size: u8, field_kind: u8) {
    if o.off.known && o.off.segment.is_none() && o.off.extern_sym.is_none() {
        enc.bytes_field(o.off.value, size);
    } else {
        let layout = o.mod_kind.map(crate::encoding::FieldLayout::X86Mod).unwrap_or(crate::encoding::FieldLayout::Flat);
        enc.field_layout(&o.off, size, false, layout, field_kind);
    }
}

/// Relative field: the fixup machinery patches same-section references
/// statically and emits PC-relative relocations otherwise.
fn out_rel(enc: &mut Encoder, o: &NOperand, size: u8) {
    let layout = o.mod_kind.map(crate::encoding::FieldLayout::X86Mod).unwrap_or(crate::encoding::FieldLayout::Flat);
    enc.field_layout(&o.off, size, true, layout, 0);
}

/// Branch displacement field (marked so the finalizer picks PLT32 for
/// symbol targets, like GNU as).
fn out_branch(enc: &mut Encoder, o: &NOperand, size: u8) {
    let layout = o.mod_kind.map(crate::encoding::FieldLayout::X86Mod).unwrap_or(crate::encoding::FieldLayout::X86Branch);
    enc.field_layout(&o.off, size, true, layout, 0);
}

/// Emit the VEX/XOP or EVEX prefix bytes (nasm gencode).
fn emit_vex_bytes(bytes: &mut Vec<u8>, ins: &InsState, v: &VexState) {
    let vvvv: i32 = v.vvvv_op.and_then(|i| ins.ops.get(i)).map(regval).unwrap_or(0);
    let rex = ins.rex;
    let w = v.w(rex);
    if v.evex {
        let mut p0 = v.p[0];
        if rex & REX_R != 0 {
            p0 ^= 0x80;
        }
        if rex & REX_X != 0 {
            p0 ^= 0x40;
        }
        if rex & REX_B != 0 {
            p0 ^= 0x20;
        }
        if rex & REX_R1 != 0 {
            p0 ^= 0x10;
        }
        if rex & REX_B1 != 0 {
            p0 ^= if rex & REX_BV != 0 { 0x40 } else { 0x08 };
        }
        let mut p1 = v.p[1] ^ (((vvvv & 0xF) as u8) << 3);
        if w {
            p1 |= 0x80;
        } else {
            p1 &= 0x7f;
        }
        let mut p2 = v.p[2] ^ ((((vvvv >> 4) & 1) as u8) << 3);
        if let Some(dest) = ins.ops.first() {
            if dest.mask >= 0 {
                p2 ^= (insns_gen::REGS[dest.mask as usize].val as u8) & 7;
            }
            if dest.zero {
                p2 ^= 0x80;
            }
            if dest.round >= 0 {
                p2 = (p2 & !0x60) | (((dest.round as u8) & 3) << 5) | 0x10;
            } else if dest.sae {
                // SAE without rounding: LL is cleared (RCIG encoding).
                p2 = (p2 & !0x60) | 0x10;
            }
        }
        if ins.ops.iter().any(|o| o.bcast) {
            p2 |= 0x10;
        }
        if rex & REX_X1 != 0 {
            if rex & REX_XV != 0 {
                p2 ^= 0x08;
            } else {
                p1 ^= 0x04;
            }
        }
        bytes.extend_from_slice(&[0x62, p0, p1, p2]);
    } else {
        let vvvv_inv = (((!vvvv) & 0xF) as u8) << 3;
        let rex_bxw = rex & (REX_B | REX_X) != 0 || w;
        if v.cm != 1 || rex_bxw || ins.prefixes[PPS_REX] == P_VEX3 {
            let b0 = if v.cm >> 6 != 0 { 0x8f } else { 0xc4 };
            let mut b1 = v.cm & 31;
            if rex & REX_R == 0 {
                b1 |= 0x80;
            }
            if rex & REX_X == 0 {
                b1 |= 0x40;
            }
            if rex & REX_B == 0 {
                b1 |= 0x20;
            }
            let b2 = (if w { 0x80 } else { 0 }) | vvvv_inv | (v.wlp & 7);
            bytes.extend_from_slice(&[b0, b1, b2]);
        } else {
            let mut b1 = vvvv_inv | (v.wlp & 7);
            if rex & REX_R == 0 {
                b1 |= 0x80;
            }
            bytes.extend_from_slice(&[0xc5, b1]);
        }
    }
}

fn emit_rex(enc: &mut Encoder, ins: &InsState) {
    if enc.rex_done {
        return;
    }
    enc.rex_done = true;
    if let Some(v) = &ins.vex {
        emit_vex_bytes(&mut enc.bytes, ins, v);
        return;
    }
    let rex = ins.rex & (REX_MASK | REX_L);
    if ins.rex2 {
        // APX REX2: D5 followed by the extension byte (R4/X4/B4 in
        // bits 6/5/4, W/R/X/B in bits 3..0).
        let r = ins.rex;
        let mut b2 = ((r & REX_R1 != 0) as u8) << 6
            | ((r & REX_X1 != 0) as u8) << 5
            | ((r & REX_B1 != 0) as u8) << 4
            | ((r & REX_W != 0) as u8) << 3
            | ((r & REX_R != 0) as u8) << 2
            | ((r & REX_X != 0) as u8) << 1
            | ((r & REX_B != 0) as u8);
        // A map escape is consumed by the REX2 prefix (bit 7).
        if ins.vex_cm != 0 {
            b2 |= 0x80;
        }
        enc.raw(0xd5);
        enc.raw(b2);
    } else if rex == (REX_L | REX_R) {
        enc.raw(0xf0);
    } else if rex & REX_P != 0 {
        enc.raw(rex as u8);
    }
    // A lone REX_L (the `\334` bytecode in the CR-move templates)
    // needs no REX byte, but the legacy map escape still follows.
    if ins.vex_cm != 0 {
        if !ins.rex2 {
            enc.raw(0x0f);
        }
        if ins.vex_cm > 1 {
            // Map 2 = 0F 38, map 3 = 0F 3A.
            enc.raw(0x34 + (ins.vex_cm << 1));
        }
    }
}

/// One interpreter pass; `enc == None` sizes (calcsize), `Some` emits
/// (gencode). Returns the instruction length. Bytecode values are the
/// octal codes from `x86/bytecode.txt`.
fn walk(ins: &mut InsState, temp: &Template, mut enc: Option<&mut Encoder>) -> Result<i64, String> {
    // APX: a legacy encoding with a register 16..31 synthesizes a
    // REX2 prefix (the NASM templates carry no REX2 bytecode).
    if template_enc(temp) == 0
        && ins
            .ops
            .iter()
            .any(|o| [o.basereg, o.indexreg].iter().any(|&r| r >= 0 && crate::insns_gen::REGS[r as usize].val >= 16))
    {
        ins.rex2 = true;
    }
    let codes = &insns_gen::BYTECODES[temp.code_off as usize..];
    let mut length: i64 = 0;
    let mut pos = 0usize;
    let mut opex = 0u8;

    while pos < codes.len() && codes[pos] != 0 {
        let c = codes[pos];
        pos += 1;
        let op1 = ((c & 3) as usize) + (((opex & 1) as usize) << 2);
        let op2 = (((c >> 3) & 3) as usize) + (((opex & 2) as usize) << 1);
        opex = 0;

        macro_rules! opof {
            ($n:expr) => {
                match ins.ops.get($n) {
                    Some(o) => o,
                    None => return Err(format!("missing operand {} for encoding", $n)),
                }
            };
        }

        match c {
            // \1..\4: literal bytes.
            1..=4 => {
                let n = c as usize;
                if let Some(e) = &mut enc {
                    emit_rex(e, ins);
                    for k in 0..n {
                        e.raw(codes[pos + k]);
                    }
                }
                pos += n;
                length += n as i64;
            }
            // \5..\7: operand-number escape.
            5..=7 => {
                opex = c;
            }
            // \10..\13: byte + register value.
            8..=11 => {
                let o = opof!(op1);
                ins.rex |= op_rexflags(o, REX_rB);
                if let Some(e) = &mut enc {
                    emit_rex(e, ins);
                    let rv = regval(o) as u8;
                    e.raw(codes[pos].wrapping_add(rv & 7));
                }
                pos += 1;
                length += 1;
            }
            // \14..\17: MIB index register.
            12..=15 => {
                if itemp_has(temp, if_::MIB) {
                    return Err("MIB encodings are not supported".into());
                }
            }
            // \20..\23: ib; \24..\27: ib,u.
            16..=23 => {
                length += 1;
                if let Some(e) = &mut enc {
                    let o = opof!(op1);
                    out_imm(e, o, 1, 1);
                }
            }
            // \30..\33: iw.
            24..=27 => {
                length += 2;
                if let Some(e) = &mut enc {
                    let o = opof!(op1);
                    out_imm(e, o, 2, 1);
                }
            }
            // \34..\37: iw/id by operand size.
            28..=31 => {
                let o = opof!(op1);
                let size = if o.ty & (op::BITS16 | op::BITS32 | op::BITS64) != 0 {
                    if o.ty & op::BITS16 != 0 { 2 } else { 4 }
                } else if ins.op_size == 16 {
                    2
                } else {
                    4
                };
                length += size as i64;
                if let Some(e) = &mut enc {
                    out_imm(e, o, size, 1);
                }
            }
            // \40..\43: id.
            32..=35 => {
                length += 4;
                if let Some(e) = &mut enc {
                    let o = opof!(op1);
                    out_imm(e, o, 4, 1);
                }
            }
            // \44..\47: address-size immediate.
            36..=39 => {
                let size = ins.addr_size >> 3;
                length += size as i64;
                if let Some(e) = &mut enc {
                    let o = opof!(op1);
                    out_imm(e, o, size, 1);
                }
            }
            // \50..\53: rel8.
            40..=43 => {
                length += 1;
                if let Some(e) = &mut enc {
                    let o = opof!(op1);
                    if o.off.known && o.off.segment == Some(ins.loc_sect) {
                        let delta = o.off.value - (ins.loc_off + e.inslen);
                        if !(-128..=127).contains(&delta) {
                            return Err("short jump is out of range".into());
                        }
                    }
                    out_branch(e, o, 1);
                }
            }
            // \54..\57: iq.
            44..=47 => {
                length += 8;
                if let Some(e) = &mut enc {
                    let o = opof!(op1);
                    out_imm(e, o, 8, 1);
                }
            }
            // \60..\63: rel16.
            48..=51 => {
                length += 2;
                if let Some(e) = &mut enc {
                    let o = opof!(op1);
                    out_branch(e, o, 2);
                }
            }
            // \64..\67: rel by operand size.
            52..=55 => {
                let o = opof!(op1);
                let size = if o.ty & (op::BITS16 | op::BITS32 | op::BITS64) != 0 {
                    if o.ty & op::BITS16 != 0 { 2 } else { 4 }
                } else if ins.op_size == 16 {
                    2
                } else {
                    4
                };
                length += size as i64;
                if let Some(e) = &mut enc {
                    out_branch(e, o, size);
                }
            }
            // \70..\73: rel32.
            56..=59 => {
                length += 4;
                if let Some(e) = &mut enc {
                    let o = opof!(op1);
                    out_branch(e, o, 4);
                }
            }
            // \74..\77: far segment:offset.
            60..=63 => {
                return Err("far calls/jumps are not supported".into());
            }
            // \171: /r with reg field from the operand in the next byte.
            0o171 => {
                let cb = codes[pos];
                pos += 1;
                let op2 = (op2 & !3) | (((cb >> 3) & 3) as usize);
                let o = opof!(op2);
                ins.rex |= op_rexflags(o, REX_rR);
                length += 1;
                if let Some(e) = &mut enc {
                    emit_rex(e, ins);
                    let r = regval(o) as u8;
                    e.raw((cb & !0o70) | ((r & 7) << 3));
                }
            }
            // \172, \173: /is4 with immediate operand.
            0o172 | 0o173 => {
                pos += 1;
                length += 1;
            }
            // \174..\177: /is4 with register in bits 7..4.
            0o174..=0o177 => {
                length += 1;
                if let Some(e) = &mut enc {
                    let o = opof!(op1);
                    let r = regval(o) as u8;
                    e.raw((r << 4) | ((r & 0x10) >> 1));
                }
            }
            // \240..\243, \250: EVEX (vvvv from operand op1, or 0 for \250).
            0xa0..=0xa3 | 0xa8 => {
                let p = [codes[pos], codes[pos + 1], codes[pos + 2]];
                let tuple = codes[pos + 3].wrapping_sub(0xc0);
                pos += 4;
                ins.vex = Some(VexState {
                    evex: true,
                    vvvv_op: if c == 0xa8 { None } else { Some(op1) },
                    cm: 0,
                    wlp: 0,
                    p,
                    tuple,
                    ww: itemp_has(temp, if_::WW),
                });
                if ins.apx_nf
                    && let Some(v) = &mut ins.vex
                {
                    v.p[2] |= 0x04;
                }
                if ins.apx_zu
                    && let Some(v) = &mut ins.vex
                {
                    v.p[2] |= 0x10;
                }
                if itemp_has(temp, if_::DFV)
                    && let Some(v) = &mut ins.vex
                {
                    // The leading FOURBITS immediate operand
                    // carries the DFV mask in the vvvv field.
                    let dfv = (ins.ops.get(op1).map(|o| o.off.value).unwrap_or(0) & 0xF) as u8;
                    v.p[1] = (v.p[1] & !0x78) | (dfv << 3);
                    v.vvvv_op = None;
                }
            }
            // \254..\257: id,s; \264..\267: id,u.
            0xac..=0xaf | 0xb4..=0xb7 => {
                length += 4;
                if let Some(e) = &mut enc {
                    let o = opof!(op1);
                    out_imm(e, o, 4, 1);
                }
            }
            // \260..\263, \270: VEX/XOP (vvvv from operand op1, or 0 for \270).
            0xb0..=0xb3 | 0xb8 => {
                let cm = codes[pos];
                let wlp = codes[pos + 1];
                pos += 2;
                ins.vex = Some(VexState {
                    evex: false,
                    vvvv_op: if c == 0xb8 { None } else { Some(op1) },
                    cm,
                    wlp,
                    p: [0; 3],
                    tuple: 0,
                    ww: itemp_has(temp, if_::WW),
                });
            }
            // \271..\273: HLE markers.
            0xb9..=0xbb => {}
            // \274..\277: ib,s.
            0xbc..=0xbf => {
                length += 1;
                if let Some(e) = &mut enc {
                    let o = opof!(op1);
                    if o.off.known {
                        e.bytes_field(o.off.value, 1);
                    } else {
                        out_imm(e, o, 1, 1);
                    }
                }
            }
            // \300..\303: hint-NOP byte.
            0xc0..=0xc3 => {
                length += 1;
                if let Some(e) = &mut enc {
                    let o = opof!(op1);
                    emit_rex(e, ins);
                    if o.off.known {
                        e.bytes_field(o.off.value, 1);
                    } else {
                        out_imm(e, o, 1, 1);
                    }
                }
            }
            // \304..\307: ib XOR modifier.
            0xc4..=0xc7 => {
                length += 1;
                let modifier = codes[pos + 1];
                pos += 2;
                if let Some(e) = &mut enc {
                    let o = opof!(op1);
                    emit_rex(e, ins);
                    if o.off.known {
                        e.raw((o.off.value as u8) ^ modifier);
                    } else {
                        return Err("immediate must be constant here".into());
                    }
                }
            }
            // \310: a16.
            0xc8 => {
                ins.addr_size = 16;
                if ins.prefixes[PPS_ASIZE] == P_NONE {
                    ins.prefixes[PPS_ASIZE] = P_A16;
                }
            }
            // \311: a32.
            0xc9 => {
                ins.addr_size = 32;
                if ins.prefixes[PPS_ASIZE] == P_NONE {
                    ins.prefixes[PPS_ASIZE] = P_A32;
                }
            }
            // \312: disassembler-only.
            0xca => {}
            // \313: a64.
            0xcb => {
                ins.addr_size = 64;
            }
            // \314..\317: disassembler-only.
            0xcc..=0xcf => {}
            // \320: o16; \321: o32.
            0xd0 => {
                ins.op_size = 16;
                if !matches!(ins.user_osize, P_O16 | P_O32 | P_O64) && ins.prefixes[PPS_OSIZE] != P_OSP {
                    ins.prefixes[PPS_OSIZE] = P_O16;
                }
            }
            0xd1 => {
                if ins.rex & REX_NW != 0 {
                    return Err("instruction not valid with 32-bit operand size".into());
                }
                ins.op_size = 32;
                if !matches!(ins.user_osize, P_O16 | P_O32 | P_O64) && ins.prefixes[PPS_OSIZE] != P_OSP {
                    ins.prefixes[PPS_OSIZE] = P_O32;
                }
            }
            // \322: odf — no-op.
            0xd2 => {}
            // \323: o64nw (nw + o64); \324: o64.
            0xd3 | 0xd4 => {
                if c == 0xd3 {
                    ins.rex |= REX_NW;
                }
                ins.op_size = 64;
                if ins.prefixes[PPS_OSIZE] == P_OSP {
                    if ins.rex & REX_NW == 0 {
                        ins.rex |= REX_W;
                    }
                } else if !matches!(ins.user_osize, P_O16 | P_O32 | P_O64) {
                    ins.prefixes[PPS_OSIZE] = P_O64;
                }
            }
            // \325: nohi.
            0xd5 => {
                ins.rex |= REX_NH;
            }
            // \326: nof3 — no-op.
            0xd6 => {}
            // \327: nw.
            0xd7 => {
                if ins.bits == 64 {
                    ins.rex |= REX_NW;
                    if ins.op_size == 32 {
                        ins.op_size = 64;
                    }
                }
            }
            // \330: osz — default or user-specified operand size.
            0xd8 => match ins.prefixes[PPS_OSIZE] {
                P_NONE => match ins.op_size {
                    16 => ins.prefixes[PPS_OSIZE] = P_O16,
                    32 => ins.prefixes[PPS_OSIZE] = P_O32,
                    64 => ins.prefixes[PPS_OSIZE] = P_O64,
                    _ => unreachable!(),
                },
                P_OSP => {
                    ins.prefixes[PPS_OSIZE] = if ins.bits == 16 { P_O32 } else { P_O16 };
                }
                _ => {}
            },
            // \331..\333: norep / f2 / f3.
            0xd9..=0xdb => {
                ins.need_pfx[PPS_REP] = match c {
                    0xd9 => PFE_NULL,
                    0xda => 0xf2,
                    _ => 0xf3,
                };
            }
            // \334: rex.l (ignored in 64-bit mode); \335-\337: no-ops.
            0xdc..=0xdf => {
                if c == 0xdc {
                    ins.rex |= REX_L;
                }
            }
            // \340: resb — handled by directives; \343: osd (unused).
            0xe0 | 0xe3 => {
                return Err("RESx pseudo-instructions are handled by directives".into());
            }
            // \341: wait.
            0xe1 => {
                if ins.prefixes[PPS_WAIT] == P_NONE {
                    ins.prefixes[PPS_WAIT] = P_WAIT;
                }
            }
            // \342: osm — o-size matching the assembly mode (64 here).
            0xe2 => {
                ins.op_size = ins.bits;
                if !matches!(ins.user_osize, P_O16 | P_O32 | P_O64) && ins.prefixes[PPS_OSIZE] != P_OSP {
                    ins.prefixes[PPS_OSIZE] = match ins.bits {
                        16 => P_O16,
                        32 => P_O32,
                        _ => P_O64,
                    };
                }
            }
            // \344..\347: REX[2].B/X/R/W as opcode extension.
            0xe4..=0xe7 => {
                let bit = match c & 3 {
                    0 => REX_B,
                    1 => REX_X,
                    2 => REX_R,
                    _ => REX_W,
                };
                ins.rex |= REX_P | bit;
            }
            // \350..\351: REX2 (APX register-extension prefix).
            0xe8 | 0xe9 => {
                ins.rex2 = true;
            }
            // \355..\357: legacy map number.
            0xed..=0xef => {
                ins.vex_cm = c & 3;
            }
            // \360: np; \361: 66 + np.
            0xf0 => {
                ins.need_pfx[PPS_REP] = PFE_NULL;
                ins.need_pfx[PPS_OSIZE] = PFE_NULL;
            }
            0xf1 => {
                ins.need_pfx[PPS_REP] = PFE_NULL;
                ins.need_pfx[PPS_OSIZE] = 0x66;
            }
            // \364/\365: !osp / !asp.
            0xf4 => {
                ins.need_pfx[PPS_OSIZE] = PFE_NULL;
            }
            0xf5 => {
                ins.need_pfx[PPS_ASIZE] = PFE_NULL;
            }
            // \366: osp (66 as opcode extension); \367: asp (67).
            0xf6 => {
                ins.need_pfx[PPS_OSIZE] = 0x66;
            }
            0xf7 => {
                ins.need_pfx[PPS_ASIZE] = 0x67;
            }
            // \370/\371: jcc8 / jmp8 markers.
            0xf8 | 0xf9 => {}
            // \373: jlen.
            0xfb => {
                length += 1;
                if let Some(e) = &mut enc {
                    e.raw(if ins.bits == 16 { 3 } else { 5 });
                }
            }
            // \374..\376: VSIB (EA type marker only; the SIB index
            // register carries the vector class through process_ea).
            0xfc..=0xfe => {}
            // \1ab (0100..0177) and \2ab (0200..0237): ModRM forms.
            c if (0o100..=0o177).contains(&c) || (0o200..=0o237).contains(&c) => {
                let mut o = match ins.ops.get(op2) {
                    Some(o) => o.clone(),
                    None => return Err(format!("missing operand {} for EA", op2)),
                };
                let (rfield, rflags) = if c <= 0o177 {
                    let opx = opof!(op1);
                    (regval(opx), regflag(opx))
                } else {
                    ((c & 7) as i32, 0)
                };
                // MIB (MPX/AMX) memory operands keep their SIB byte
                // whenever an index register is present; the AMX
                // tile forms carry a SIB byte unconditionally (the
                // index field holds the stride register or none).
                if itemp_has(temp, if_::MIB) {
                    o.eaflags |= eaf::MIB;
                    if insns_gen::MNEMONICS[temp.opcode as usize].starts_with("tile") {
                        o.eaflags |= eaf::SIB;
                    }
                    // MIB operands need 32-bit addressing even in
                    // 16-bit code (16-bit address forms are invalid).
                    if ins.bits == 16 && ins.prefixes[PPS_ASIZE] == P_NONE && o.ty & (op::MEMORY & !op::REGMEM) != 0 {
                        ins.addr_size = 32;
                        ins.prefixes[PPS_ASIZE] = P_A32;
                    }
                } else if ins.bits == 16
                    && ins.prefixes[PPS_ASIZE] == P_NONE
                    && o.ty & (op::MEMORY & !op::REGMEM) != 0
                    && insns_gen::MNEMONICS[temp.opcode as usize].starts_with("bnd")
                {
                    // The remaining MPX forms (bndmov/bndcl/...) are
                    // not MIB templates but likewise reject 16-bit
                    // addressing in GAS.
                    ins.addr_size = 32;
                    ins.prefixes[PPS_ASIZE] = P_A32;
                }
                if itemp_has(temp, if_::SIB) {
                    o.eaflags |= eaf::SIB;
                }
                process_ea(&mut o, rfield, rflags, ins)?;
                // `@tlscall`: the displacement field vanishes (mod 0)
                // and the TLSDESC_CALL relocation sits on the whole
                // instruction instead.
                let tlscall = o.mod_kind == Some(crate::expr::ModKind::TlsDescCall);
                if tlscall {
                    ins.ea.bytes = 0;
                    ins.ea.sib_present = false;
                    ins.ea.modrm &= 0x3f;
                }
                ins.rex |= ins.ea.rex;
                length += 1 + i64::from(ins.ea.sib_present) + ins.ea.bytes as i64;
                if let Some(e) = &mut enc {
                    emit_rex(e, ins);
                    e.raw(ins.ea.modrm);
                    if tlscall {
                        e.fixups.push(FixupReq {
                            at: 0,
                            size: 0,
                            val: o.off.to_rvalue(),
                            pcrel: false,
                            field_kind: 0,
                            rel32s: false,
                            rel_base: 0,
                            layout: crate::encoding::FieldLayout::X86Mod(crate::expr::ModKind::TlsDescCall),
                        });
                    }
                    if ins.ea.sib_present {
                        e.raw(ins.ea.sib);
                    }
                    let opy = opof!(op2);
                    match ins.ea.bytes {
                        0 => {}
                        1 => {
                            e.raw(ins.ea.disp8 as u8);
                        }
                        n => {
                            if ins.ea.rip {
                                out_rel(e, opy, n as u8);
                            } else {
                                out_imm(e, opy, n as u8, 2);
                            }
                        }
                    }
                }
            }
            _ => {
                return Err(format!("unsupported bytecode \\{:o} in instruction encoding", c));
            }
        }
    }

    if ins.rex & REX_NH != 0 {
        if ins.rex & REX_H != 0 && ins.prefixes[PPS_REX] != P_REX {
            return Err("instruction cannot use high registers".into());
        }
        if ins.prefixes[PPS_REX] != P_REX {
            ins.rex &= !REX_P; // Don't force REX due to the high-reg flag
        }
    }

    if ins.prefixes[PPS_OSIZE] == P_O64 && ins.rex & REX_NW == 0 {
        ins.rex |= REX_W;
    }

    if let Some(v) = ins.vex {
        // VEX/EVEX prefix length (nasm calcsize): EVEX is 4 bytes;
        // VEX needs the 3-byte form unless map 0F with no B/X/W.
        if ins.rex & REX_H != 0 {
            return Err("cannot use high byte register in this instruction".into());
        }
        if v.evex {
            length += 4;
        } else {
            let w = v.w(ins.rex);
            let rex_bxw = ins.rex & (REX_B | REX_X) != 0 || w;
            if v.cm != 1 || rex_bxw || ins.prefixes[PPS_REX] == P_VEX3 {
                length += 3;
            } else {
                length += 2;
            }
        }
    } else if ins.rex2 {
        // REX2 replaces the REX byte with a two-byte prefix.
        ins.rex &= !REX_L;
        ins.rex |= REX_P;
        length += 2;
    } else if ins.rex & REX_MASK != 0 {
        // A REX prefix is required whenever any REX bit is set. A
        // lone forced REX with a high register is simply dropped
        // (GAS `{rex} mov %al,%ah` encodes without the prefix).
        if ins.rex & REX_H != 0 && ins.rex & (REX_W | REX_R | REX_X | REX_B) == 0 {
            ins.rex &= !REX_P;
        } else {
            if ins.rex & REX_H != 0 {
                return Err("cannot use high byte register in this instruction".into());
            }
            ins.rex &= !REX_L;
            ins.rex |= REX_P;
            length += 1;
        }
    }

    Ok(length)
}

fn emit_prefixes(bytes: &mut Vec<u8>, ins: &InsState) {
    let mut buf: Vec<(usize, u8)> = Vec::new();
    for j in 0..9 {
        // 0x66/0xF2/0xF3 live inside VEX/EVEX prefixes.
        if ins.vex.is_some() && (j == PPS_OSIZE || j == PPS_REP) {
            continue;
        }
        let pfx = ins.prefixes[j];
        // In .code16gcc the 32-bit operand size is the default, so a
        // template-forced `osp` 66 (no explicit user prefix) is
        // not emitted.
        if ins.gcc16 && j == PPS_OSIZE && pfx == P_NONE {
            continue;
        }
        let r = ins.need_pfx[j];
        let mut c = prefix_byte(pfx, ins.bits, ins.gcc16);
        // A template `np`/`!asp` requirement must not cancel an
        // explicit user prefix byte (GAS `data16 ldmxcsr` keeps 66).
        if r != 0 && r != c && !(r == PFE_NULL && c > 0) && !((r <= 0 || r == PFE_NULL) && c <= 0) {
            match pfx {
                P_NONE | P_O16 | P_O32 | P_O64 | P_A16 | P_A32 | P_A64 => c = r,
                _ => {}
            }
        }
        if c >= 0 {
            buf.push((j, c as u8));
        }
    }
    // HLE: `xacquire`/`xrelease` (F2/F3) precede the LOCK prefix,
    // after any operand-size prefix: order ... 66, F2/F3, F0.
    if matches!(ins.prefixes[PPS_REP], P_XACQUIRE | P_XRELEASE) {
        buf.sort_by_key(|(j, _)| if *j == PPS_LOCK { 6 } else { *j });
    }
    bytes.extend(buf.iter().map(|(_, b)| *b));
}

// ---------------------------------------------------------------------
// Matching (port of matches/jmp_match/find_match)
// ---------------------------------------------------------------------

impl InsState {
    fn clone_state(&self) -> InsState {
        InsState {
            bits: self.bits,
            op_size: self.op_size,
            addr_size: self.addr_size,
            rex: self.rex,
            prefixes: self.prefixes,
            need_pfx: [0; 9],
            ea: Ea::default(),
            ops: self.ops.clone(),
            loc_sect: self.loc_sect,
            loc_off: self.loc_off,
            vex_cm: 0,
            rex2: false,
            vex: None,
            gnu_pref: self.gnu_pref,
            force_dir: self.force_dir,
            user_osize: self.user_osize,
            apx_nf: self.apx_nf,
            apx_zu: self.apx_zu,
            prefer_evex: self.prefer_evex,
            noimm8s: self.noimm8s,
            gcc16: self.gcc16,
        }
    }
}

/// Encoding class of a template from its bytecode: 0 legacy, 1 VEX/XOP,
/// 2 EVEX (the first prefix bytecode wins; literals are skipped over).
fn template_enc(temp: &Template) -> u8 {
    let codes = &insns_gen::BYTECODES[temp.code_off as usize..];
    let mut pos = 0usize;
    while pos < codes.len() {
        let c = codes[pos];
        pos += 1;
        match c {
            0 => break,
            1..=4 => pos += c as usize,
            0xa0..=0xa3 | 0xa8 => return 2,
            0xb0..=0xb3 | 0xb8 => return 1,
            0xc4..=0xc7 => pos += 2,
            0o171..=0o173 => pos += 1,
            8..=11 => pos += 1,
            _ => {}
        }
    }
    0
}

fn calcsize_speculative(ins: &InsState, temp: &Template) -> Option<i64> {
    let mut tmp = ins.clone_state();
    walk(&mut tmp, temp, None).ok()
}

fn jmp_match(ins: &InsState, temp: &Template, mnemonic: &str) -> i32 {
    let op0 = &ins.ops[0];
    if op0.ty & op::STRICT != 0 {
        return MERR_INVALOP;
    }
    // `{disp8}`/`{disp32}` forcers (carried in the NF/ZU prefix slots).
    let first = insns_gen::BYTECODES[temp.code_off as usize];
    let is_short = first == 0xf8 || first == 0xf9;
    if ins.prefixes[PPS_ZU] == P_ZU && is_short {
        return MERR_INVALOP;
    }
    if ins.prefixes[PPS_NF] == P_NF && !is_short {
        return MERR_INVALOP;
    }
    // Extern / cross-section targets need a 32-bit displacement
    // (rel8/rel16 cannot take a PC32 relocation).
    let cross = (ins.bits != 16 || mnemonic == "call") && (op0.off.extern_sym.is_some() || (op0.off.segment.is_some() && op0.off.segment != Some(ins.loc_sect)));
    if cross {
        let tsize = temp.opd[0] & op::SIZE_MASK & !(op::NEAR | op::FAR | op::SHORT | op::ABS);
        if is_short || (tsize != op::BITS32 && tsize != op::BITS64) {
            return MERR_INVALOP;
        }
        return MOK_GOOD;
    }
    if op0.off.unknown {
        // Be optimistic in pass 1.
        return MOK_GOOD;
    }
    // An explicitly sized branch operand (`calll`/`callw`) pins
    // the displacement form.
    {
        let tsize = temp.opd[0] & op::SIZE_MASK & !(op::NEAR | op::FAR | op::SHORT | op::ABS);
        let osize = op0.ty & op::SIZE_MASK;
        if tsize == op::BITS16 && osize == op::BITS32 {
            return MERR_INVALOP;
        }
        if tsize == op::BITS32 && osize == op::BITS16 {
            return MERR_INVALOP;
        }
    }
    if op0.off.segment != Some(ins.loc_sect) {
        // Cross-section / extern target: in 16-bit code the rel16
        // form carries it (rel32 only for gcc16 calls); rel8 cannot.
        if ins.bits == 16 {
            let tsize = temp.opd[0] & op::SIZE_MASK & !(op::NEAR | op::FAR | op::SHORT | op::ABS);
            if is_short || tsize == op::BITS8 {
                return MERR_INVALOP;
            }
            if tsize == op::BITS32 && !(ins.gcc16 && mnemonic == "call") {
                return MOK_GOOD - 1;
            }
            if tsize == op::BITS16 && ins.gcc16 && mnemonic == "call" {
                return MOK_GOOD - 1;
            }
            return MOK_GOOD;
        }
        // Cross-segment jump.
        return MERR_INVALOP;
    }
    let mut delta = op0.off.value - ins.loc_off;
    if !(-128 + 2..=127 + 15).contains(&delta) {
        return MERR_INVALOP;
    } else if !(-128 + 15..=127 + 2).contains(&delta) {
        // Borderline: calculate the exact instruction size.
        let Some(isize) = calcsize_speculative(ins, temp) else {
            return MERR_INVALOP;
        };
        delta -= isize;
        if delta != delta as i8 as i64 {
            return MERR_INVALOP;
        }
    }
    MOK_GOOD
}

/// Whether the template's bytecode contains an unconditional
/// o32 (`\321`) size prefix.
fn template_has_o32(temp: &Template) -> bool {
    let codes = &insns_gen::BYTECODES[temp.code_off as usize..];
    let mut pos = 0usize;
    while pos < codes.len() {
        let c = codes[pos];
        pos += 1;
        match c {
            0 => break,
            1..=4 => pos += c as usize,
            8..=11 => pos += 1,
            0xa0..=0xa3 | 0xa8 => pos += 4,
            0xb0..=0xb3 | 0xb8 => pos += 2,
            0xc4..=0xc7 => pos += 2,
            0o171..=0o173 => pos += 1,
            0xd1 => return true,
            _ => {}
        }
    }
    false
}

/// Whether operand `idx` is used as the r/m operand of a ModRM
/// bytecode in this template (vs. a `+r` byte or the reg field).
fn template_uses_rm(temp: &Template, idx: usize) -> bool {
    let codes = &insns_gen::BYTECODES[temp.code_off as usize..];
    let mut pos = 0usize;
    let mut opex = 0u8;
    while pos < codes.len() {
        let c = codes[pos];
        pos += 1;
        let op1 = (c & 3) as usize + ((opex & 1) as usize) * 4;
        let op2 = ((c >> 3) & 3) as usize + ((opex & 2) as usize) * 2;
        opex = 0;
        match c {
            0 => break,
            1..=4 => pos += c as usize,
            5..=7 => opex = c,
            8..=11 => {
                if op1 == idx {
                    return false;
                }
                pos += 1;
            }
            0xa0..=0xa3 | 0xa8 => pos += 4,
            0xb0..=0xb3 | 0xb8 => pos += 2,
            0xc4..=0xc7 => pos += 2,
            0o171..=0o173 => pos += 1,
            // \174..\177: /is4 imm8 pack byte, not a ModRM form.
            0o174..=0o177 => {}
            0x40..=0x9f => {
                if op2 == idx {
                    return true;
                }
                if op1 == idx {
                    return false;
                }
            }
            _ => {}
        }
    }
    false
}

fn matches(temp: &Template, ins: &InsState, mnemonic: &str) -> i32 {
    let oprs = ins.ops.len();
    if temp.operands as usize != oprs {
        return MERR_INVALOP;
    }
    // Extern / cross-section branch targets need a 32-bit
    // displacement form (rel8/rel16 cannot take a PC32 relocation).
    let cross_branch = (ins.bits != 16 || mnemonic == "call")
        && oprs >= 1
        && ins.ops[0].ty & op::IMMEDIATE != 0
        && (ins.ops[0].off.extern_sym.is_some() || (ins.ops[0].off.segment.is_some() && ins.ops[0].off.segment != Some(ins.loc_sect)));
    if cross_branch {
        let t0 = temp.opd[0];
        if t0 & (op::NEAR | op::SHORT) != 0 {
            let tsize = t0 & op::SIZE_MASK & !(op::NEAR | op::FAR | op::SHORT | op::ABS);
            if tsize != op::BITS32 && tsize != op::BITS64 {
                return MERR_INVALOP;
            }
        }
    }
    // Decorators ({k}, {z}, broadcast, rounding) are only permitted
    // on templates the table marks decorated (deco[0]=1, collapsed
    // at generation time).
    let templ_deco = temp.deco.iter().any(|&d| d != 0);
    let any_deco = ins.ops.iter().any(|o| o.mask >= 0 || o.zero || o.bcast || o.round >= 0 || o.sae);
    if any_deco && !templ_deco {
        return MERR_ENCMISMATCH;
    }

    let mut relaxed = false;
    let jsize_mask = op::NEAR | op::FAR | op::SHORT | op::ABS;
    let msize_mask = op::SIZE_MASK & !jsize_mask;

    let mut isize_ = [0u64; 5];
    let mut itype = [0u64; 5];
    let mut unsized_mem = [false; 5];
    let mut any_sized = false;
    for i in 0..oprs {
        let o = &ins.ops[i];
        let ttype = temp.opd[i];
        // Register flag words carry a multi-bit size mask (the
        // sizes the register is usable at); only a single-bit
        // size counts as sized here.
        let raw_size = o.ty & msize_mask;
        isize_[i] = if raw_size.is_power_of_two() { raw_size } else { 0 };
        unsized_mem[i] = o.ty & op::MEMORY != 0 && o.ty & op::REGISTER == 0 && isize_[i] == 0;
        any_sized |= isize_[i] != 0;
        itype[i] = o.ty - isize_[i];
        if o.ty & !ttype & (op::COLON | op::TO) != 0 {
            return MERR_INVALOP;
        }
        // Register-number constraints from the template operand type
        // (RN_L16 templates have no encoding for registers 16..31;
        // other legacy templates synthesize REX2 in walk()).
        if ttype & op::RN_L16 != 0 {
            let hi = [o.basereg, o.indexreg]
                .iter()
                .filter(|&&r| r >= 0)
                .map(|&r| insns_gen::REGS[r as usize].val)
                .max()
                .unwrap_or(0);
            if hi >= 16 {
                return MERR_REGSET;
            }
        }
        if is_register(o.basereg) && o.indexreg < 0 && o.ty & !op::REGMEM & op::MEMORY == 0 {
            let v = insns_gen::REGS[o.basereg as usize].val;
            if ttype & (op::RN_ZERO & !op::RN_L16) != 0 && v != 0 {
                return MERR_REGSET;
            }
            if ttype & (op::RN_NZERO & !op::RN_L16) != 0 && v == 0 {
                return MERR_REGSET;
            }
        }
    }

    // Long-mode flags: NOLONG templates are invalid in 64-bit
    // mode; LONG templates are only valid there. Relaxable branch
    // templates are decided by jmp_match alone (their displacement
    // size is not operand-size matching).
    if ins.bits == 64 {
        if itemp_has(temp, if_::NOLONG) {
            return MERR_BADMODE;
        }
    } else if itemp_has(temp, if_::LONG) {
        return MERR_BADMODE;
    }
    if itemp_has(temp, if_::JMP_RELAX) {
        return jmp_match(ins, temp, mnemonic);
    }
    // Non-relaxable short branch templates: reject when a known
    // displacement cannot fit the 8-bit field (the finalizer would
    // otherwise error instead of widening).
    {
        if oprs >= 1 && temp.opd[0] & msize_mask == op::BITS8 && temp.opd[0] & (op::NEAR | op::SHORT | op::ABS) != 0 {
            let op0 = &ins.ops[0];
            if op0.off.known && op0.off.extern_sym.is_none() && (op0.off.segment.is_none() || op0.off.segment == Some(ins.loc_sect)) {
                let mut delta = op0.off.value - ins.loc_off;
                if !(-128 + 2..=127 + 15).contains(&delta) {
                    return MERR_INVALOP;
                } else if !(-128 + 15..=127 + 2).contains(&delta) {
                    let Some(isize) = calcsize_speculative(ins, temp) else {
                        return MERR_INVALOP;
                    };
                    delta -= isize;
                    if delta != delta as i8 as i64 {
                        return MERR_INVALOP;
                    }
                }
            }
        }
    }

    let mut op_size = ins.op_size;
    // Far-pointer sizes come from the template (o32/o64), not the
    // natural word size.
    if ins.bits == 64 && itemp_has(temp, if_::NWSIZE) && op_size == 32 && temp.opd.iter().all(|t| t & op::FAR == 0) {
        op_size = 64;
    }
    let opsize = mode_to_op(op_size);

    let if_anysize = itemp_has(temp, if_::ANYSIZE);
    let if_sx = itemp_has(temp, if_::SX);

    for i in 0..oprs {
        let ttype = temp.opd[i];

        if ttype & (op::NEAR | op::SHORT) != 0 {
            if isize_[i] == op::BITS8 {
                itype[i] |= op::SHORT;
                isize_[i] = 0;
            }
            if itype[i] & op::SHORT != 0 {
                itype[i] &= !op::NEAR;
            }
            if itype[i] & (op::FAR | op::SHORT) == 0 {
                itype[i] |= ttype & op::NEAR;
            }
            if ttype & (op::NEAR | op::SHORT) == (op::NEAR | op::SHORT) && itype[i] & (op::FAR | op::ABS) == 0 {
                itype[i] |= op::NEAR | op::SHORT;
            }
        }

        // Coerce explicitly sized immediates into extending patterns.
        if itype[i] & ttype & op::IMMEDIATE != 0 {
            if isize_[i] == op::BITS8 && ttype & op::BYTEEXTMASK != 0 {
                isize_[i] = ttype & msize_mask;
                itype[i] |= op::BYTEEXTMASK;
            } else if isize_[i] == op::BITS32 && ttype & op::DWORDEXTMASK != 0 {
                isize_[i] = ttype & msize_mask;
            }
            if !itemp_has(temp, if_::SDWORD) {
                itype[i] |= op::SDWORD;
            }
        }

        // A memory operand may fill a REGISTER|REGMEM template slot
        // whose bytecode is a ModRM form (vsm3msg1's only template is
        // reg-typed but encodes r/m); NASM's table lacks the mem
        // variant GNU as accepts.
        let itype_eff = if itype[i] & op::MEMORY != 0 && itype[i] & op::REGISTER == 0 && template_uses_rm(temp, i) {
            if ttype & op::REGISTER != 0 {
                relaxed = true;
            }
            itype[i] | op::REGISTER
        } else {
            itype[i]
        };
        // A register operand likewise fills a plain-MEMORY r/m
        // slot on a directional template (some generated
        // templates type the slot MEMORY without register classes).
        let mem_bit_ok = if i > 0 && template_enc(temp) == 0 && itype[i] & op::REGISTER != 0 && template_uses_rm(temp, i) && template_dir(temp) != 0 && ttype & 0x3FF00 == 0 {
            8
        } else {
            0
        };
        if ttype & !itype_eff & !(msize_mask | op::REGSET_MASK | mem_bit_ok) != 0 {
            return MERR_INVALOP;
        }
        if !ttype & itype[i] & op::REGSET_MASK != 0 {
            return if ttype & op::REGSET_MASK != 0 { MERR_REGSETSIZE } else { MERR_REGSET };
        }
    }

    let arflag = itemp_smask(temp);
    let mut arsize: u64 = ((arflag & IF_TSMASK) as u64) << (32 - 10);
    if arflag & IFM_OSIZE != 0 {
        arsize = opsize;
    } else if arflag & IFM_ASIZE != 0 {
        arsize = mode_to_op(ins.addr_size);
    }
    let armask = itemp_arx(temp);
    let smmask = itemp_smx(temp);

    if !if_sx {
        for i in 0..oprs {
            let bit = 1usize << i;
            if isize_[i] == 0 {
                if itype[i] & op::REGISTER != 0 && (temp.opd[i] & msize_mask) != 0 {
                    isize_[i] = temp.opd[i] & msize_mask;
                } else if armask & bit as u32 != 0 {
                    isize_[i] = arsize;
                }
            }
        }
    }

    let mut smsize = msize_mask;
    let mut sm_missing = false;
    if smmask != 0 {
        let mut nosizemask = 0u32;
        for i in 0..oprs {
            let bit = 1u32 << i;
            if isize_[i] != 0 {
                if smmask & bit != 0 {
                    smsize &= isize_[i];
                }
            } else if temp.opd[i] & msize_mask != 0 && itype[i] & op::REGISTER == 0 {
                nosizemask |= bit;
            }
        }
        sm_missing = smmask & !nosizemask == 0;
    }

    // GAS unsized memory operands take the operand size of a sized
    // GPR operand, else the mode's (`add $1, (%bx)` in .code16 is
    // the 83 /0 imm8s form, not 80; crc32 to %eax takes the F1 form).
    let expected_size = ins.ops[..oprs]
        .iter()
        .find_map(|o| {
            // A shift-count %cl (always 8-bit) does not size the
            // memory operand; the mode size does.
            let is_cl = o.basereg >= 0 && o.ty & op::REGISTER != 0 && o.ty & msize_mask == op::BITS8 && crate::insns_gen::REGS[o.basereg as usize].val == 1;
            (!is_cl && o.ty & op::REG_CLASS_GPR != 0 && o.ty & op::REG_CLASS_VECTOR == 0 && o.ty & op::REGISTER != 0 && o.ty & msize_mask != 0).then_some(o.ty & msize_mask)
        })
        .filter(|s| s.is_power_of_two())
        .unwrap_or(
            if matches!(
                mnemonic,
                "fiadd" | "fisub" | "fisubr" | "fimul" | "ficom" | "ficomp" | "fidiv" | "fidivr" | "fild" | "fist" | "fistp" | "fisttp"
            ) {
                // GAS defaults unsuffixed x87 integer memory operands
                // to word size.
                op::BITS16
            } else {
                opsize
            },
        );
    let _ = any_sized;

    for i in 0..oprs {
        let tsize = temp.opd[i] & msize_mask;
        let type_ = itype[i];
        let has_ar = (armask >> i) & 1 != 0;
        let has_sm = (smmask >> i) & 1 != 0;
        let is_reg = type_ & op::REGISTER != 0;
        // A broadcast memory operand's element size times the
        // broadcast factor is the tuple the template must match.
        let raw_isize = ins.ops[i].ty & msize_mask;
        let elem_bytes: u64 = match raw_isize {
            x if x == op::BITS8 => 1,
            x if x == op::BITS16 => 2,
            x if x == op::BITS32 => 4,
            x if x == op::BITS64 => 8,
            x if x == op::BITS80 => 10,
            x if x == op::BITS128 => 16,
            x if x == op::BITS256 => 32,
            x if x == op::BITS512 => 64,
            _ => 0,
        };
        let tuple_bit = match elem_bytes * ins.ops[i].bcast_n as u64 {
            1 => op::BITS8,
            2 => op::BITS16,
            4 => op::BITS32,
            8 => op::BITS64,
            16 => op::BITS128,
            32 => op::BITS256,
            64 => op::BITS512,
            _ => 0,
        };
        let bcast_tuple_ok = ins.ops[i].bcast_n > 0 && tuple_bit != 0 && tsize == tuple_bit;

        if tsize != 0 {
            if isize_[i] != tsize {
                if has_ar {
                    if if_anysize || (ins.gcc16 && temp.opd[i] & (op::NEAR | op::SHORT) != 0) {
                        // accepted regardless (gcc16 branch operands
                        // keep their template displacement size)
                    } else if if_sx && !is_reg && !bcast_tuple_ok {
                        return MERR_OPSIZEINVAL;
                    }
                }
                if isize_[i] != 0 {
                    // Cross-section/extern branch targets accept the
                    // 32-bit displacement template regardless of the
                    // addressing-mode size fill above.
                    let cross_branch_ok = cross_branch && i == 0 && temp.opd[i] & (op::NEAR | op::SHORT) != 0 && matches!(tsize, x if x == op::BITS32 || x == op::BITS64);
                    let gcc16_branch_ok = ins.gcc16 && i == 0 && temp.opd[i] & (op::NEAR | op::SHORT) != 0 && tsize == op::BITS16;
                    // A GPR register operand may fill a vector-sized
                    // r/m slot (vmovw/movd family).
                    let gpr_vec_ok = cross_branch_ok
                        || gcc16_branch_ok
                        || (mnemonic == "movsxd" && tsize == op::BITS32 && isize_[i] == op::BITS16)
                        || is_reg && type_ & op::REG_CLASS_GPR != 0 && matches!(tsize, x if x == op::BITS128 || x == op::BITS256 || x == op::BITS512);
                    // An unsized memory operand whose template size
                    // matches the expected size is accepted here
                    // despite an arsize-mask mismatch (RAO-INT).
                    if !gpr_vec_ok && !bcast_tuple_ok && !(unsized_mem[i] && tsize == expected_size) {
                        return if is_reg { MERR_INVALOP } else { MERR_OPSIZEINVAL };
                    }
                }
            }
            if has_sm {
                smsize &= tsize;
            }
        } else if if_sx && has_ar && isize_[i] != 0 {
            return MERR_OPSIZEINVAL;
        }

        if op::REG_HIGH & !type_ == 0 && is_register(ins.ops[i].basereg) {
            // High registers cannot combine with REX, which is always
            // available in 64-bit mode.
            return MERR_INVALOP;
        }
    }

    if smmask != 0 && (smsize == 0 || !smsize.is_power_of_two() || (if_sx && sm_missing)) {
        return MERR_OPSIZEMISSING;
    }

    // nasm gates templates on the selected CPU generation; the
    // integrated assembler has no `-cpu` option, so assemble any
    // encoding the table knows (GNU as does the same by default).

    // EVEX decorators ({k}, {z}, broadcast, rounding) require an EVEX
    // template; without them VEX/legacy forms win over EVEX ones. An
    // explicit {vex}/{evex}/{rex} forcer pins the encoding class.
    let want_evex = ins.ops.iter().any(|o| o.mask >= 0 || o.zero || o.bcast || o.round >= 0 || o.sae);
    let enc = template_enc(temp);
    let result = match ins.prefixes[PPS_REX] {
        p if p == P_EVEX => {
            if enc == 2 {
                MOK_GOOD
            } else {
                MERR_ENCMISMATCH
            }
        }
        p if p == P_VEX || p == P_VEX2 || p == P_VEX3 => {
            if enc == 1 {
                MOK_GOOD
            } else {
                MERR_ENCMISMATCH
            }
        }
        p if p == P_REX => {
            if enc == 0 {
                MOK_GOOD
            } else {
                MERR_ENCMISMATCH
            }
        }
        _ => match (want_evex, enc) {
            (true, 2) => MOK_GOOD,
            (true, _) => MERR_ENCMISMATCH,
            (false, 2) => MOK_GOOD - 1,
            (false, _) => MOK_GOOD,
        },
    };
    // GAS dialect: GNU prefers canonical forms over NASM's shorter
    // aliases (movsxd-as-cdqe 0x98, mov B8+r imm32 sign-extension).
    let result = if ins.gnu_pref && result >= MOK_FIRST && gnu_demote(temp, ins) {
        result - 1
    } else {
        result
    };
    // GAS 64-bit absolute operands take the SIB disp32 form, not moffs.
    let result = if ins.gnu_pref && ins.bits == 64 && result >= MOK_FIRST && temp.opd.iter().any(|t| t & (op::MEM_OFFS & !op::MEMORY) != 0) {
        result - 1
    } else {
        result
    };
    // `{noimm8s}`: demote imm8-sign-extended imm templates (83
    // forms) below their imm32 (81) counterparts.
    let result = if ins.noimm8s
        && result >= MOK_FIRST
        && temp.opd[..oprs].iter().any(|t| {
            let byteext = t & (op::SBYTEWORD | op::SBYTEDWORD) & !op::IMMEDIATE;
            let dwoext = t & (op::SDWORD | op::UDWORD) & !op::IMMEDIATE;
            byteext != 0 && dwoext == 0
        }) {
        result - 1
    } else {
        result
    };
    let result = if ins.gnu_pref
        && result >= MOK_FIRST
        && (0..oprs).any(|i| {
            let tsize = temp.opd[i] & msize_mask;
            unsized_mem[i] && tsize.is_power_of_two() && tsize != expected_size
        }) {
        result - 1
    } else {
        result
    };
    // Outside 16-bit code, far same-section branches prefer the
    // rel32 form over rel16 when the displacement needs it.
    let result = if ins.gnu_pref
        && result >= MOK_FIRST
        && ins.bits != 16
        && oprs >= 1
        && temp.opd[0] & (op::NEAR | op::SHORT | op::ABS) != 0
        && temp.opd[0] & msize_mask == op::BITS16
        && ins.ops[0].off.known
        && ins.ops[0].off.extern_sym.is_none()
        && (ins.ops[0].off.segment.is_none() || ins.ops[0].off.segment == Some(ins.loc_sect))
        && !(-128 + 2..=127 + 15).contains(&(ins.ops[0].off.value - ins.loc_off))
    {
        result - 1
    } else {
        result
    };
    // In 16-bit code, branches take the rel16 form (rel32 only for
    // gcc16 calls, whose rel32 form carries the 66 prefix);
    // cross-section targets skip rel8 (needs a PC16 relocation).
    let result = if ins.gnu_pref && result >= MOK_FIRST && ins.bits == 16 && oprs >= 1 {
        let tsize = temp.opd[0] & msize_mask;
        let branchy = temp.opd[0] & (op::NEAR | op::SHORT | op::ABS) != 0;
        let demote = branchy
            && ((ins.gcc16 && mnemonic == "call" && tsize == op::BITS16)
                || (!(ins.gcc16 && mnemonic == "call") && tsize == op::BITS32)
                || (tsize == op::BITS8 && ins.ops[0].off.segment.is_some() && ins.ops[0].off.segment != Some(ins.loc_sect)));
        if demote { result - 1 } else { result }
    } else {
        result
    };
    // Templates with the NF bit preset in their EVEX P2 byte are
    // the {nf} variants; demote them when NF was not written.
    let result = if !ins.apx_nf && result >= MOK_FIRST && template_evex_p2_bit(temp, 0x04) {
        result - 1
    } else {
        result
    };
    // Four-operand forms (VPPERM, FMA4): when the fourth operand
    // is a register, GAS uses the third operand as r/m, not the
    // fourth (the fourth packs into imm8); demote templates that
    // take r/m from operand 3 in that case.
    let result = if ins.gnu_pref && result >= MOK_FIRST && oprs >= 4 && ins.ops[3].ty & op::REGISTER != 0 && template_uses_rm(temp, 3) {
        result - 1
    } else {
        result
    };
    // GAS plain xchg takes the store-direction template even
    // though the table lists the load direction first.
    let result = if ins.gnu_pref && mnemonic == "xchg" && result >= MOK_FIRST && template_dir(temp) == 1 {
        result - 1
    } else {
        result
    };
    // Broadcast pd2dq conversions: the EVEX LL field follows the
    // broadcast tuple (dest LL + log2(N) - 1 for the 2:1 element
    // ratio), so demote templates with a different preset LL.
    let result = if ins.gnu_pref
        && result >= MOK_FIRST
        && matches!(mnemonic, "vcvttpd2dqs" | "vcvtpd2dqs" | "vcvttpd2udqs" | "vcvtpd2udqs")
        && let Some(bop) = ins.ops.iter().find(|o| o.bcast_n > 0)
        && is_register(ins.ops[0].basereg)
    {
        let dest_ll: i32 = if insns_gen::REGS[ins.ops[0].basereg as usize].flags & op::REG_CLASS_RM_ZMM != 0 {
            2
        } else if insns_gen::REGS[ins.ops[0].basereg as usize].flags & op::REG_CLASS_RM_YMM != 0 {
            1
        } else {
            0
        };
        let want_ll = (dest_ll + bop.bcast_n.trailing_zeros() as i32 - 1).clamp(0, 2) as u8;
        match template_evex_preset_p2(temp) {
            Some(p2) if (p2 >> 5) & 3 != want_ll => result - 1,
            _ => result,
        }
    } else {
        result
    };
    // GAS plain EVEX ALU forms take the store-direction template
    // (Ev,Gv) over the load direction the table lists first.
    let result = if ins.gnu_pref
        && result >= MOK_FIRST
        && template_enc(temp) == 2
        && template_dir(temp) == 1
        && matches!(mnemonic, "adc" | "add" | "and" | "cmp" | "or" | "sbb" | "sub" | "test" | "xor")
    {
        result - 1
    } else {
        result
    };
    // `{load}`/`{store}` (and the `.s` suffix) prefer the ModRM
    // direction of bidirectional forms without forbidding the other.
    let result = if ins.force_dir.abs() == 1 && result >= MOK_FIRST {
        let dir = template_dir(temp);
        if dir != 0 && dir != ins.force_dir { result - 1 } else { result }
    } else {
        result
    };
    if relaxed && result >= MOK_FIRST {
        return MRELAXED;
    }
    result
}

/// The EVEX map field (mm) of a genuine EVEX template, from its
/// first EVEX bytecode's preset byte; 0 when not EVEX.
fn template_evex_map(temp: &Template) -> u8 {
    let codes = &insns_gen::BYTECODES[temp.code_off as usize..];
    let mut pos = 0usize;
    while pos < codes.len() {
        let c = codes[pos];
        pos += 1;
        match c {
            0 => break,
            1..=4 => pos += c as usize,
            0xa0..=0xa3 | 0xa8 => return codes[pos] & 7,
            0xb0..=0xb3 | 0xb8 => pos += 2,
            0xc4..=0xc7 => pos += 2,
            8..=11 => pos += 1,
            0o171..=0o173 => pos += 1,
            _ => {}
        }
    }
    0
}

/// APX-promoted EVEX map for a legacy template: 4 = one-byte opcode,
/// 5 = 0F, 6 = 0F38, 7 = 0F3A (from its first literal opcode bytes).
fn promoted_map(temp: &Template) -> u8 {
    let codes = &insns_gen::BYTECODES[temp.code_off as usize..];
    let mut lits: Vec<u8> = Vec::new();
    let mut pos = 0usize;
    while pos < codes.len() && lits.len() < 2 {
        let c = codes[pos];
        pos += 1;
        match c {
            0 => break,
            1..=4 => {
                for _ in 0..c {
                    if pos < codes.len() {
                        let lit = codes[pos];
                        pos += 1;
                        // Legacy prefix literals (66/F2/F3/F0/67) do
                        // not count toward the opcode map.
                        if !matches!(lit, 0x66 | 0xf2 | 0xf3 | 0xf0 | 0x67) {
                            lits.push(lit);
                        }
                    }
                }
            }
            0xa0..=0xa3 | 0xa8 => pos += 4,
            0xb0..=0xb3 | 0xb8 => pos += 2,
            0xc4..=0xc7 => pos += 2,
            8..=11 => pos += 1,
            0o171..=0o173 => pos += 1,
            _ => {}
        }
    }
    match lits.first() {
        Some(0x0f) => match lits.get(1) {
            Some(0x38) => 6,
            Some(0x3a) => 7,
            _ => 5,
        },
        _ => 4,
    }
}

/// Load (1) vs store (-1) direction of a template from its first
/// ModRM bytecode (`op1` = reg-field operand, `op2` = r/m operand):
/// Whether the template's preset EVEX P2 byte carries bit `mask`.
fn template_evex_preset_p2(temp: &Template) -> Option<u8> {
    let codes = &insns_gen::BYTECODES[temp.code_off as usize..];
    let mut pos = 0usize;
    while pos < codes.len() {
        let c = codes[pos];
        pos += 1;
        match c {
            0 => break,
            1..=4 => pos += c as usize,
            8..=11 => pos += 1,
            0xa0..=0xa3 | 0xa8 => return Some(codes[pos + 2]),
            0xb0..=0xb3 | 0xb8 => pos += 2,
            0xc4..=0xc7 => pos += 2,
            0o171..=0o173 => pos += 1,
            _ => {}
        }
    }
    None
}

fn template_evex_p2_bit(temp: &Template, mask: u8) -> bool {
    template_evex_preset_p2(temp).is_some_and(|p| p & mask != 0)
}

fn template_dir(temp: &Template) -> i8 {
    let codes = &insns_gen::BYTECODES[temp.code_off as usize..];
    let mut pos = 0usize;
    let mut opex = 0u8;
    while pos < codes.len() {
        let c = codes[pos];
        pos += 1;
        let op1 = (c & 3) as i32 + ((opex & 1) as i32) * 4;
        let op2 = ((c >> 3) & 3) as i32 + ((opex & 2) as i32) * 2;
        opex = 0;
        match c {
            0 => break,
            1..=4 => pos += c as usize,
            5..=7 => opex = c,
            8..=11 => pos += 1,
            0xa0..=0xa3 | 0xa8 => pos += 4,
            0xb0..=0xb3 | 0xb8 => pos += 2,
            0xc4..=0xc7 => pos += 2,
            0o171..=0o173 => pos += 1,
            0x40..=0x7f => {
                if op1 == 0 {
                    return 1;
                }
                if op2 == 0 {
                    return -1;
                }
                // EVEX templates with a leading vvvv/dummy operand
                // (DFV, NDD) take direction from the reg/rm order.
                if itemp_has(temp, if_::DFV) || template_evex_p2_bit(temp, 0x10) {
                    return if op1 < op2 { 1 } else { -1 };
                }
                return 0;
            }
            0x80..=0x9f => return 0,
            _ => {}
        }
    }
    0
}

/// Whether a template is one of the NASM-shortcut forms GNU as avoids:
/// a lone 0x98/0x99 opcode (cdqe/cqo alias of movsxd/movsq), or a
/// `B8+r` imm32 move (zero-extends; GNU uses C7 /0 for 64-bit regs).
fn gnu_demote(temp: &Template, ins: &InsState) -> bool {
    let codes = &insns_gen::BYTECODES[temp.code_off as usize..];
    let mut pos = 0usize;
    let mut first_lit: Option<u8> = None;
    let mut saw_modrm = false;
    let mut plus_r_b8 = false;
    let mut b8_iq = false;
    while pos < codes.len() {
        let c = codes[pos];
        pos += 1;
        match c {
            0 => break,
            1..=4 => {
                let n = c as usize;
                if first_lit.is_none() && n >= 1 {
                    first_lit = Some(codes[pos]);
                }
                pos += n;
            }
            8..=11 => {
                plus_r_b8 = codes.get(pos).is_some_and(|b| (0xB8..=0xBF).contains(b));
                pos += 1;
            }
            173..=183 => {
                if plus_r_b8 {
                    return true;
                }
                saw_modrm = true;
            }
            44..=47 => {
                if plus_r_b8 {
                    b8_iq = true;
                }
            }
            64..=191 => saw_modrm = true,
            _ => {}
        }
    }
    if b8_iq {
        // A relocatable immediate takes C7 imm32 in GNU as, not movabs
        // (except @SIZE, whose 64-bit field must stay).
        return ins.ops.iter().any(|o| {
            o.ty & op::IMMEDIATE != 0
                && o.mod_kind != Some(crate::expr::ModKind::Size)
                && (o.off.unknown || o.off.extern_sym.is_some() || o.off.segment.is_some())
        });
    }
    matches!(first_lit, Some(0x98) | Some(0x99)) && !saw_modrm
}

/// Highest CPU feature index (64+) a template requires, 0 if none.
fn feature_level(temp: &Template) -> u32 {
    let mut lvl = 0u32;
    for (w, word) in temp.f.iter().enumerate().skip(2).take(4) {
        let mut bits = *word;
        if w == 2 {
            bits &= !0x3; // VEX/EVEX pseudo-features at 64/65.
        }
        if bits != 0 {
            lvl = lvl.max((w as u32) * 32 + (31 - bits.leading_zeros()));
        }
    }
    lvl
}

fn find_match(ins: &InsState, opcode: usize, allow_relaxed: bool) -> Option<&'static Template> {
    let list: &'static [Template] = insns_gen::INSTRUCTIONS[opcode];
    let mut best: Option<(usize, i32)> = None;
    // GAS dialect: among VEX/EVEX candidates the encoding requiring
    // the oldest ISA extension wins (vpaddd=VEX/AVX2 over EVEX/
    // AVX512VL, vpdpbusd=EVEX/AVX512VNNI over VEX/AVX-VNNI).
    let mut vec_best: Option<(usize, i32, u32)> = None;
    let mut relaxed_best: Option<usize> = None;
    // `.s` swap: the first matching directional template defines the
    // default direction; prefer the opposite direction when present.
    let mut default_dir: i8 = 0;
    let mut swap_vec_best: Option<(usize, i32, u32)> = None;
    let mut swap_best: Option<(usize, i32)> = None;
    for (i, temp) in list.iter().enumerate() {
        let m = matches(temp, ins, insns_gen::MNEMONICS[opcode]);
        if std::env::var_os("GLASM_DEBUG_MATCH").is_some() {
            eprintln!("tpl{i} m={m} opd={:?} f01={:?}", &temp.opd[..2], &temp.f[..2]);
        }
        if m == MRELAXED && relaxed_best.is_none() {
            relaxed_best = Some(i);
        }
        if ins.force_dir == 2 && m >= MOK_FIRST {
            let tdir = template_dir(temp);
            if tdir != 0 {
                if default_dir == 0 {
                    default_dir = tdir;
                } else if tdir != default_dir {
                    if template_enc(temp) >= 1 && !(template_enc(temp) == 2 && template_evex_map(temp) >= 4) {
                        let level = feature_level(temp);
                        let better = match swap_vec_best {
                            None => true,
                            Some((_, br, bl)) => level < bl || (level == bl && m > br),
                        };
                        if better {
                            swap_vec_best = Some((i, m, level));
                        }
                    }
                    if m > swap_best.map_or(-1, |(_, b)| b) {
                        swap_best = Some((i, m));
                    }
                }
            }
        }
        if ins.gnu_pref && m >= MOK_FIRST && template_enc(temp) >= 1 && !(template_enc(temp) == 2 && template_evex_map(temp) >= 4) {
            let level = feature_level(temp);
            let better = match vec_best {
                None => true,
                // Under an AVX10 `.arch`, GAS prefers the newest
                // (EVEX) encoding; otherwise the oldest.
                Some((ci, br, bl)) if ins.prefer_evex => {
                    template_enc(temp) > template_enc(&list[ci]) || (template_enc(temp) == template_enc(&list[ci]) && (level > bl || (level == bl && m > br)))
                }
                Some((_, br, bl)) => level < bl || (level == bl && m > br),
            };
            if better {
                vec_best = Some((i, m, level));
            }
        }
        if m > best.map_or(-1, |(_, b)| b) {
            best = Some((i, m));
            if m == MOK_GOOD && !ins.gnu_pref {
                break;
            }
        }
    }
    if ins.force_dir == 2 {
        if ins.gnu_pref
            && let Some((i, _, _)) = swap_vec_best
        {
            return Some(&list[i]);
        }
        if let Some((i, m)) = swap_best
            && m >= MOK_FIRST
        {
            return Some(&list[i]);
        }
    }
    if ins.gnu_pref
        && let Some((i, _, _)) = vec_best
    {
        return Some(&list[i]);
    }
    let (i, m) = match best {
        Some(b) => b,
        None => return if allow_relaxed { relaxed_best.map(|ri| &list[ri]) } else { None },
    };
    if m >= MOK_FIRST {
        Some(&list[i])
    } else if allow_relaxed {
        relaxed_best.map(|ri| &list[ri])
    } else {
        None
    }
}

// ---------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------

/// REX bits (W/R/X/B positions) named by a GAS `rex*` prefix word.
fn rex_prefix_bits(word: &str) -> u32 {
    let mut bits = 0;
    if word == "rex64" {
        bits |= REX_W;
    } else if word == "rexx" {
        bits |= REX_R;
    } else if word == "rexy" {
        bits |= REX_X;
    } else if word == "rexz" {
        bits |= REX_B;
    } else if let Some(suffix) = word.strip_prefix("rex.") {
        for c in suffix.chars() {
            bits |= match c {
                'w' => REX_W,
                'r' => REX_R,
                'x' => REX_X,
                _ => REX_B,
            };
        }
    }
    bits
}

/// Encode one instruction via the nasm tables.
pub fn encode(insn: &X86Insn, ctx: &EvalCtx) -> Result<Encoded, String> {
    let mut ops = Vec::with_capacity(insn.operands.len());
    for o in &insn.operands {
        ops.push(eval_operand(o, ctx)?);
    }
    let mut prefixes = [P_NONE; 9];
    let mut force_rex: u32 = 0;
    let mut gnu_pref = false;
    let mut force_dir: i8 = 0;
    let mut apx_nf = false;
    let mut apx_zu = false;
    let mut prefer_evex = false;
    let mut noimm8s = false;
    let mut suppress_osize = false;
    for p in &insn.prefixes {
        match p.as_str() {
            "gnu_pref" => gnu_pref = true,
            "force_load" => force_dir = 1,
            "force_store" => force_dir = -1,
            "force_swap" => force_dir = 2,
            "force_nf" => apx_nf = true,
            "force_zu" => apx_zu = true,
            "prefer_evex" => prefer_evex = true,
            "force_noimm8s" => noimm8s = true,
            "force_nooptimize" => {}
            // Suppress the operand-size prefix byte (GAS drops it
            // for unsuffixed crc32 memory forms in .code16).
            "no_osize" => suppress_osize = true,
            "force_disp8" => prefixes[PPS_NF] = P_NF,
            "force_disp32" => prefixes[PPS_ZU] = P_ZU,
            "lock" => prefixes[PPS_LOCK] = P_LOCK,
            "rep" => prefixes[PPS_REP] = P_REP,
            "repe" | "repz" => prefixes[PPS_REP] = P_REPE,
            "repne" | "repnz" => prefixes[PPS_REP] = P_REPNE,
            "bnd" => prefixes[PPS_REP] = P_BND,
            "xacquire" => prefixes[PPS_REP] = P_XACQUIRE,
            "xrelease" => prefixes[PPS_REP] = P_XRELEASE,
            // GAS `notrack` is the DS segment-override prefix (0x3e).
            "notrack" => prefixes[PPS_SEG] = P_DS,
            "es" => prefixes[PPS_SEG] = P_ES,
            "cs" => prefixes[PPS_SEG] = P_CS,
            "ss" => prefixes[PPS_SEG] = P_SS,
            "ds" => prefixes[PPS_SEG] = P_DS,
            "fs" => prefixes[PPS_SEG] = P_FS,
            "gs" => prefixes[PPS_SEG] = P_GS,
            // Branch hints: ,pt is the DS prefix, ,pn the CS prefix.
            "hint_pt" => prefixes[PPS_SEG] = P_DS,
            "hint_pn" => prefixes[PPS_SEG] = P_CS,
            "data16" => prefixes[PPS_OSIZE] = P_O16,
            "data32" => prefixes[PPS_OSIZE] = P_O32,
            "addr32" => prefixes[PPS_ASIZE] = P_A32,
            "addr16" => prefixes[PPS_ASIZE] = P_A16,
            w if crate::gas::is_rex_prefix(w) => {
                force_rex |= REX_P | rex_prefix_bits(w);
            }
            "force_vex" => prefixes[PPS_REX] = P_VEX,
            "force_vex2" => prefixes[PPS_REX] = P_VEX2,
            "force_vex3" => prefixes[PPS_REX] = P_VEX3,
            "force_evex" => prefixes[PPS_REX] = P_EVEX,
            "force_rex" => {
                prefixes[PPS_REX] = P_REX;
                force_rex |= REX_P;
            }
            "force_rex2" => prefixes[PPS_REX] = P_REX2,
            _ => return Err(format!("prefix `{p}' is not supported")),
        }
    }
    // A `%seg:` override on any memory operand rides in the SEG slot.
    for o in &insn.operands {
        if o.seg < 0 {
            continue;
        }
        // GNU as drops a segment override that matches the default
        // segment for the addressing mode (SS for SP/BP-based
        // operands, DS otherwise).
        if gnu_pref {
            let seg_val = insns_gen::REGS[o.seg as usize].val;
            let default_seg = if o.basereg >= 0 && matches!(insns_gen::REGS[o.basereg as usize].val, 4 | 5) { 2 } else { 3 };
            if seg_val == default_seg {
                continue;
            }
        }
        let p = match insns_gen::REGS[o.seg as usize].val {
            0 => P_ES,
            1 => P_CS,
            2 => P_SS,
            3 => P_DS,
            4 => P_FS,
            5 => P_GS,
            v => return Err(format!("cannot override with segment register {v}")),
        };
        if prefixes[PPS_SEG] != P_NONE && prefixes[PPS_SEG] != p {
            return Err("conflicting segment overrides".into());
        }
        prefixes[PPS_SEG] = p;
    }
    let addr_size = match prefixes[PPS_ASIZE] {
        P_A32 => 32,
        P_A16 => 16,
        _ => insn.bits,
    };
    let ins = InsState {
        bits: insn.bits,
        op_size: if insn.bits == 16 { 16 } else { 32 },
        addr_size,
        rex: force_rex,
        prefixes,
        need_pfx: [0; 9],
        ea: Ea::default(),
        ops,
        loc_sect: ctx.cur_sect,
        loc_off: ctx.cur_off,
        vex_cm: 0,
        rex2: false,
        vex: None,
        gnu_pref,
        force_dir,
        user_osize: prefixes[PPS_OSIZE],
        apx_nf,
        apx_zu,
        prefer_evex,
        noimm8s,
        gcc16: insn.gcc16,
    };

    let mut promoted_evex = false;
    let temp = match find_match(&ins, insn.opcode, false) {
        Some(t) => t,
        None => {
            // GAS size-suffix alias whose full spelling is also a table
            // mnemonic (addq, integer movq): retry the stripped base.
            let name = insns_gen::MNEMONICS[insn.opcode];
            let retry = name
                .strip_suffix(['b', 'w', 'l', 'q', 'd'])
                .filter(|b| !b.is_empty())
                .and_then(crate::parse::opcode_index)
                .filter(|&i| i != insn.opcode);
            match retry.and_then(|bi| find_match(&ins, bi, false)) {
                Some(t) => t,
                None => {
                    // APX-promoted EVEX: `{evex}` on a legacy-only form
                    // (GNU as encodes it with an EVEX prefix, map 4-7).
                    if ins.prefixes[PPS_REX] == P_EVEX {
                        let mut probe = ins.clone_state();
                        probe.prefixes[PPS_REX] = P_NONE;
                        match find_match(&probe, insn.opcode, false).or_else(|| retry.and_then(|bi| find_match(&probe, bi, false))) {
                            Some(t) => {
                                promoted_evex = true;
                                t
                            }
                            None => match find_match(&ins, insn.opcode, true).or_else(|| retry.and_then(|bi| find_match(&ins, bi, true))) {
                                Some(t) => t,
                                None => return Err(format!("no valid encoding for `{}` with these operands", insns_gen::MNEMONICS[insn.opcode])),
                            },
                        }
                    } else {
                        match find_match(&ins, insn.opcode, true).or_else(|| retry.and_then(|bi| find_match(&ins, bi, true))) {
                            Some(t) => t,
                            None => return Err(format!("no valid encoding for `{}` with these operands", insns_gen::MNEMONICS[insn.opcode])),
                        }
                    }
                }
            }
        }
    };

    // Size the instruction first (computes rex, prefixes, EA).
    let mut sized = ins.clone_state();
    if promoted_evex {
        let dest_reg = ins
            .ops
            .first()
            .is_some_and(|o| o.ty & op::REGISTER != 0 && is_register(o.basereg) && o.indexreg < 0 && o.ty & !op::REGMEM & op::MEMORY == 0);
        // Promoted cmp/test encode DFV-style (empty DFV field,
        // SCC preset in P2) instead of NDD.
        let cmp_test = matches!(insns_gen::MNEMONICS[insn.opcode], "cmp" | "test");
        sized.vex = Some(VexState {
            evex: true,
            vvvv_op: None,
            cm: 0,
            wlp: 0,
            p: [
                0xf0 | promoted_map(temp),
                if dest_reg && !cmp_test { 0x7c } else { 0x04 },
                if cmp_test {
                    0x0a
                } else if apx_nf {
                    0x0c
                } else {
                    0x08
                },
            ],
            tuple: 0,
            ww: true,
        });
    }
    let inslen = walk(&mut sized, temp, None)?;
    if apx_nf && let Some(v) = &mut sized.vex {
        v.p[2] |= 0x04;
    }
    if apx_zu && let Some(v) = &mut sized.vex {
        v.p[2] |= 0x10;
    }
    if promoted_evex {
        let pp = if sized.need_pfx[PPS_OSIZE] == 0x66 || sized.prefixes[PPS_OSIZE] == P_O16 {
            1
        } else if sized.need_pfx[PPS_REP] == 0xf2 {
            3
        } else if sized.need_pfx[PPS_REP] == 0xf3 {
            2
        } else {
            0
        };
        if let Some(v) = &mut sized.vex {
            v.p[1] |= pp;
        }
    }

    if suppress_osize {
        sized.prefixes[PPS_OSIZE] = P_NONE;
        sized.need_pfx[PPS_OSIZE] = 0;
    }
    // GAS prefixes a bare `ret` with 66 in .code16gcc (its operand
    // size defaults to 32 there); the ret template has no size
    // bytecode of its own.
    if insn.gcc16 && sized.bits == 16 && insns_gen::MNEMONICS[insn.opcode] == "ret" && insn.operands.is_empty() {
        sized.prefixes[PPS_OSIZE] = P_O32;
    }
    // In .code16gcc, an osz-default operand-size prefix is not
    // emitted (the 32-bit size is the mode default); templates
    // with an unconditional o32 bytecode (rel32 call) keep theirs.
    if insn.gcc16
        && sized.bits == 16
        && sized.prefixes[PPS_OSIZE] == P_O32
        && sized.user_osize == P_NONE
        && insns_gen::MNEMONICS[insn.opcode] != "ret"
        && ((temp.opd[0] & op::FAR != 0 && insn.operands.iter().any(|o| o.basereg >= 0 || o.indexreg >= 0)) || !template_has_o32(temp))
    {
        sized.prefixes[PPS_OSIZE] = P_NONE;
        sized.need_pfx[PPS_OSIZE] = 0;
    }

    // Emit.
    let mut enc = Encoder {
        bytes: Vec::new(),
        fixups: Vec::new(),
        inslen,
        rex_done: false,
    };
    emit_prefixes(&mut enc.bytes, &sized);
    walk(&mut sized, temp, Some(&mut enc))?;

    // R_X86_64_32S selection (GNU as): in 64-bit addressing, ModRM
    // disp32 fields take 32S unless the instruction is lea without
    // REX.W; immediate32 fields take 32S only when sign-extended
    // to 64 bits (REX.W, or push). Data fields stay plain 32.
    if sized.bits == 64 && sized.addr_size == 64 {
        let rex_w = sized.rex & REX_W != 0;
        let mn_name = insns_gen::MNEMONICS[insn.opcode];
        for f in &mut enc.fixups {
            if f.size == 4 && !f.pcrel {
                f.rel32s = match f.field_kind {
                    2 => mn_name != "lea" || rex_w,
                    1 => rex_w || mn_name == "push",
                    _ => false,
                };
            }
        }
    }

    Ok(Encoded {
        bytes: enc.bytes,
        fixups: enc.fixups,
    })
}
