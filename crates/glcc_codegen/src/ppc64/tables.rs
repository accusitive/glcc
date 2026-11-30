//! PowerPC64 opcode and register tables. Selection is fully hook-driven
//! (`select_custom`), so the declarative pattern table is empty.

use std::sync::LazyLock;

use crate::isa::{Constraint, OpFlags, OpSpec, OpcodeTable, PRegInfo, RegInfo, SlotKind, SlotSpec};
use crate::machine::{OpId, PReg, RegClass};
use crate::sel::PatternTable;

use super::regs;

#[repr(u32)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Op {
    // -- integer ----------------------------------------------------------
    /// `mr dst, src`.
    MovRR,
    /// Materialize an immediate (li, lis+addi, or the 64-bit sequence).
    Const64,
    /// Address formation from a base/index/scale/displacement, or
    /// `lis/addi` for a symbol.
    Lea,
    Load,
    Store,
    AddRR,
    SubRR,
    AndRR,
    OrRR,
    EorRR,
    MulRR,
    /// High halves of a 64x64 widening multiply.
    MulhU,
    MulhS,
    AddI,
    SubI,
    MulI,
    Neg,
    Not,
    ShlRR,
    LshrRR,
    AshrRR,
    ShlI,
    LshrI,
    AsrI,
    /// Signed / unsigned comparison, width picks word or doubleword.
    Cmp,
    Cmpl,
    CmpI,
    CmplI,
    /// Compare against zero (bool test), word form.
    Tst,
    /// Materialize a CR0 bit as 0/1.
    Cset,
    /// Branchless select using a CR0 bit (mask in scratch registers).
    Sel,
    /// CR bit combinators (operands are immediate BI numbers).
    Cror,
    Crand,
    Crnor,
    Sxtb,
    Sxth,
    Sxtw,
    /// `clrldi dst, src, n` — zero-extend by clearing the top n bits.
    Zrldi,
    /// `bc cond, targets[0]; b targets[1]`.
    BCond,
    Bl,
    Blr,
    /// `sync`.
    Sync,
    // -- float ------------------------------------------------------------
    FLoad,
    FStore,
    FMovRR,
    FAddRR,
    FSubRR,
    FMulRR,
    FDivRR,
    FNeg,
    FSqrt,
    /// `fcmpu cr0, a, b`.
    FCmp,
    /// `frsp dst, src` (f64 -> f32).
    Frsp,
    /// Integer -> float; imm is the source width in bits.
    Scvtf,
    Ucvtf,
    /// Float -> integer; imm is the source width in bits.
    Fcvtzs,
    Fcvtzus,
    GprToVec,
    VecToGpr,
    // -- move register / frame -------------------------------------------
    Mfcr,
    MfLr,
    MtLr,
    Bswap,
}

pub const OP_COUNT: u32 = Op::Bswap as u32 + 1;

pub fn op_of(id: OpId) -> Op {
    debug_assert!((16..16 + OP_COUNT).contains(&id.0), "not a ppc64 opcode: {:?}", id);
    unsafe { std::mem::transmute::<u32, Op>(id.0 - 16) }
}

pub fn op_id(op: Op) -> OpId {
    OpId(op as u32 + 16)
}

const G: RegClass = RegClass::Gpr;
const V: RegClass = RegClass::Vec;

const fn reg(def: bool, constraint: Constraint) -> SlotSpec {
    SlotSpec {
        kind: SlotKind::Reg(G),
        def,
        constraint,
    }
}
const fn vreg(def: bool, constraint: Constraint) -> SlotSpec {
    SlotSpec {
        kind: SlotKind::Reg(V),
        def,
        constraint,
    }
}
const fn imm(constraint: Constraint) -> SlotSpec {
    SlotSpec {
        kind: SlotKind::Imm,
        def: false,
        constraint,
    }
}
const fn mem() -> SlotSpec {
    SlotSpec {
        kind: SlotKind::Mem,
        def: false,
        constraint: Constraint::Any,
    }
}
const fn sym() -> SlotSpec {
    SlotSpec {
        kind: SlotKind::Sym,
        def: false,
        constraint: Constraint::Any,
    }
}

fn rg(constraint: Constraint) -> SlotSpec {
    reg(false, constraint)
}
fn rd() -> SlotSpec {
    reg(true, Constraint::Reg)
}
fn vd() -> SlotSpec {
    vreg(true, Constraint::Reg)
}
fn vs() -> SlotSpec {
    vreg(false, Constraint::Reg)
}
fn alu3_g() -> Vec<SlotSpec> {
    vec![rd(), rg(Constraint::Reg), rg(Constraint::Reg)]
}
fn alu3_v() -> Vec<SlotSpec> {
    vec![vd(), vs(), vs()]
}
fn un_g() -> Vec<SlotSpec> {
    vec![rd(), rg(Constraint::Reg)]
}
fn un_v() -> Vec<SlotSpec> {
    vec![vd(), vs()]
}
fn alu_i() -> Vec<SlotSpec> {
    vec![rd(), rg(Constraint::Reg), imm(Constraint::Any)]
}
fn cmp2() -> Vec<SlotSpec> {
    vec![rg(Constraint::Reg), rg(Constraint::Reg)]
}
fn cmp_i() -> Vec<SlotSpec> {
    vec![rg(Constraint::Reg), imm(Constraint::ImmRange(-32768, 32767))]
}

fn spec(name: &'static str, slots: Vec<SlotSpec>, flags: OpFlags) -> OpSpec {
    OpSpec { name, slots, flags }
}
fn plain(name: &'static str, slots: Vec<SlotSpec>) -> OpSpec {
    spec(name, slots, OpFlags::default())
}
fn branchy(name: &'static str, slots: Vec<SlotSpec>) -> OpSpec {
    spec(
        name,
        slots,
        OpFlags {
            branch: true,
            ..Default::default()
        },
    )
}
fn call(name: &'static str, slots: Vec<SlotSpec>) -> OpSpec {
    spec(
        name,
        slots,
        OpFlags {
            call: true,
            clobbers: regs::ALL_CALLER_SAVED,
            ..Default::default()
        },
    )
}

pub static OPCODES: LazyLock<OpcodeTable> = LazyLock::new(|| {
    let mut ops: Vec<OpSpec> = (0..16)
        .map(|_| OpSpec {
            name: "pseudo",
            slots: Vec::new(),
            flags: OpFlags::default(),
        })
        .collect();
    ops.extend(vec![
        plain("mr", un_g()),                                                                                 // MovRR
        plain("const", vec![rd(), imm(Constraint::Any)]),                                                    // Const64
        plain("lea", vec![rd(), mem()]),                                                                     // Lea
        plain("load", vec![rd(), mem()]),                                                                    // Load
        plain("store", vec![rg(Constraint::Reg), mem()]),                                                    // Store
        plain("add", alu3_g()),                                                                              // AddRR
        plain("subf", alu3_g()),                                                                             // SubRR
        plain("and", alu3_g()),                                                                              // AndRR
        plain("or", alu3_g()),                                                                               // OrRR
        plain("xor", alu3_g()),                                                                              // EorRR
        plain("mulld", alu3_g()),                                                                            // MulRR
        plain("mulhdu", alu3_g()),                                                                           // MulhU
        plain("mulhd", alu3_g()),                                                                            // MulhS
        plain("addi", alu_i()),                                                                              // AddI
        plain("subi", alu_i()),                                                                              // SubI
        plain("muli", alu_i()),                                                                              // MulI
        plain("neg", un_g()),                                                                                // Neg
        plain("not", un_g()),                                                                                // Not
        plain("sld", alu3_g()),                                                                              // ShlRR
        plain("srd", alu3_g()),                                                                              // LshrRR
        plain("srad", alu3_g()),                                                                             // AshrRR
        plain("sldi", vec![rd(), rg(Constraint::Reg), imm(Constraint::ImmRange(0, 63))]),                    // ShlI
        plain("srdi", vec![rd(), rg(Constraint::Reg), imm(Constraint::ImmRange(0, 63))]),                    // LshrI
        plain("sradi", vec![rd(), rg(Constraint::Reg), imm(Constraint::ImmRange(0, 63))]),                   // AsrI
        plain("cmp", cmp2()),                                                                                // Cmp
        plain("cmpl", cmp2()),                                                                               // Cmpl
        plain("cmpi", cmp_i()),                                                                              // CmpI
        plain("cmpli", cmp_i()),                                                                             // CmplI
        plain("tst", vec![rg(Constraint::Reg)]),                                                             // Tst
        plain("cset", vec![rd(), imm(Constraint::ImmRange(0, 3))]),                                          // Cset
        plain("sel", vec![rd(), rg(Constraint::Reg), rg(Constraint::Reg), imm(Constraint::ImmRange(0, 3))]), // Sel
        plain("cror", vec![imm(Constraint::Any), imm(Constraint::Any), imm(Constraint::Any)]),               // Cror
        plain("crand", vec![imm(Constraint::Any), imm(Constraint::Any), imm(Constraint::Any)]),              // Crand
        plain("crnor", vec![imm(Constraint::Any), imm(Constraint::Any), imm(Constraint::Any)]),              // Crnor
        plain("extsb", un_g()),                                                                              // Sxtb
        plain("extsh", un_g()),                                                                              // Sxth
        plain("extsw", un_g()),                                                                              // Sxtw
        plain("clrldi", vec![rd(), rg(Constraint::Reg), imm(Constraint::ImmRange(0, 63))]),                  // Zrldi
        branchy("bcond", vec![imm(Constraint::ImmRange(0, 31))]),                                            // BCond
        call("bl", vec![sym()]),                                                                             // Bl
        call("blr", vec![rg(Constraint::Reg)]),                                                              // Blr
        plain("sync", Vec::new()),                                                                           // Sync
        plain("lfs/lfd", vec![vd(), mem()]),                                                                 // FLoad
        plain("stfs/stfd", vec![vs(), mem()]),                                                               // FStore
        plain("fmr", un_v()),                                                                                // FMovRR
        plain("fadd", alu3_v()),                                                                             // FAddRR
        plain("fsub", alu3_v()),                                                                             // FSubRR
        plain("fmul", alu3_v()),                                                                             // FMulRR
        plain("fdiv", alu3_v()),                                                                             // FDivRR
        plain("fneg", un_v()),                                                                               // FNeg
        plain("fsqrt", un_v()),                                                                              // FSqrt
        plain("fcmpu", vec![vs(), vs()]),                                                                    // FCmp
        plain("frsp", un_v()),                                                                               // Frsp
        plain("scvtf", vec![vd(), rg(Constraint::Reg), imm(Constraint::Any)]),                               // Scvtf
        plain("ucvtf", vec![vd(), rg(Constraint::Reg), imm(Constraint::Any)]),                               // Ucvtf
        plain("fcvtzs", vec![rd(), vs(), imm(Constraint::Any)]),                                             // Fcvtzs
        plain("fcvtzu", vec![rd(), vs(), imm(Constraint::Any)]),                                             // Fcvtzus
        plain("g2v", vec![vd(), rg(Constraint::Reg)]),                                                       // GprToVec
        plain("v2g", vec![rd(), vs()]),                                                                      // VecToGpr
        plain("mfcr", vec![rd()]),                                                                           // Mfcr
        plain("mflr", vec![rd()]),                                                                           // MfLr
        plain("mtlr", vec![rg(Constraint::Reg)]),                                                            // MtLr
        plain("bswap", un_g()),                                                                              // Bswap
    ]);
    assert_eq!(ops.len() as u32, 16 + OP_COUNT, "opcode table out of sync with the Op enum");
    OpcodeTable { ops }
});

pub static REGINFO: LazyLock<RegInfo> = LazyLock::new(|| {
    let mut pregs: Vec<PRegInfo> = (0..32u8)
        .map(|hw| PRegInfo {
            preg: PReg::gpr(hw),
            name: GPR_NAMES[hw as usize],
            // r0/r1/r2/r11/r12/r13/r31 are reserved: scratch, stack,
            // TOC, scratch, thread pointer, frame pointer.
            allocatable: matches!(hw, 3..=10 | 14..=30),
            callee_saved: (14..=30).contains(&hw),
        })
        .collect();
    pregs.extend((0..32u8).map(|hw| PRegInfo {
        preg: PReg::vec(hw),
        name: FPR_NAMES[hw as usize],
        // f0 is the encoder's conversion/scratch FPR.
        allocatable: hw != 0,
        callee_saved: (14..=31).contains(&hw),
    }));
    let gpr: Vec<PReg> = pregs.iter().filter(|p| p.allocatable && p.preg.class == RegClass::Gpr).map(|p| p.preg).collect();
    let fpr: Vec<PReg> = pregs.iter().filter(|p| p.allocatable && p.preg.class == RegClass::Vec).map(|p| p.preg).collect();
    RegInfo {
        pregs,
        preferred: [gpr, fpr],
        non_preferred: [Vec::new(), Vec::new()],
        scratch: [Some(PReg::gpr(regs::SCRATCH)), Some(PReg::vec(0)), None],
        stack_ptr: PReg::gpr(regs::SP),
        frame_ptr: PReg::gpr(regs::R31),
    }
});

const GPR_NAMES: [&str; 32] = [
    "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15", "r16", "r17", "r18", "r19", "r20", "r21", "r22", "r23", "r24", "r25",
    "r26", "r27", "r28", "r29", "r30", "r31",
];

const FPR_NAMES: [&str; 32] = [
    "f0", "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "f10", "f11", "f12", "f13", "f14", "f15", "f16", "f17", "f18", "f19", "f20", "f21", "f22", "f23", "f24", "f25",
    "f26", "f27", "f28", "f29", "f30", "f31",
];

pub static PATTERNS: LazyLock<PatternTable> = LazyLock::new(|| PatternTable { patterns: &[] });
