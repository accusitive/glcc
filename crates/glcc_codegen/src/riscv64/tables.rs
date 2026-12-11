//! RISC-V target tables: registers, opcodes, selection patterns.
//! Selection is fully hook-driven (`select_custom`), so the pattern
//! table is empty; encodings are built directly in `enc.rs` from the
//! operand list (fixed 32-bit words, no recipe layer).

use std::sync::LazyLock;

use crate::isa::{Constraint, OpFlags, OpSpec, OpcodeTable, PRegInfo, RegInfo, SlotKind, SlotSpec};
use crate::machine::{OpId, PReg, RegClass};
use crate::sel::PatternTable;

use super::regs;

#[repr(u32)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Op {
    // -- integer ----------------------------------------------------------
    /// `addi dst, src, 0`.
    MovRR,
    /// Materialize a 64-bit immediate (li expansion in the encoder).
    /// Slots: [def gpr, imm]. Width W32 materializes the zero-extended
    /// low 32 bits.
    Const64,
    /// Address computation: auipc+addi for symbols, base+index+disp
    /// arithmetic otherwise. Slots: [def, mem].
    Lea,
    /// GOT address: `auipc dst, %got_hi20; ld dst, %pcrel_lo(dst)`.
    LeaGot,
    /// Initial-exec TLS: GOT-TPREL load plus `tp`. Slots: [def, mem].
    LeaTlsIe,
    /// `lb/lh/lw/ld/lbu/lhu/lwu` family (width picks the access;
    /// sign-extending forms zero/sign per `I` semantics — plain Load
    /// zero-extends narrow accesses like `lbu`, and sign extension is
    /// an explicit MIR Sext except through LoadS). Slots: [def, mem].
    Load,
    /// Sign-extending load (`lb/lh/lw`): slots [def, mem].
    LoadS,
    /// `sb/sh/sw/sd`. Slots: [use, mem].
    Store,
    /// Three-operand register ALU: `add/sub/and/or/xor/mul` (the W
    /// forms at width W32 where they exist).
    AddRR,
    SubRR,
    AndRR,
    OrRR,
    EorRR,
    MulRR,
    /// `addi dst, a, #imm12` (selection only emits fitting immediates).
    AddI,
    /// `addi dst, a, #-imm12` via a positive magnitude slot.
    SubI,
    /// Multiply by a constant: the constant rides the encoder's scratch.
    MulI,
    /// Immediate logic: `andi/ori/xori dst, a, #imm12`.
    AndI,
    OrI,
    EorI,
    /// `sdiv/udiv/rem/remu` (W forms at width W32).
    SdivRR,
    UdivRR,
    Srem,
    Urem,
    /// `mulh dst, a, b` / `mulhu dst, a, b`.
    SmulhRR,
    UmulhRR,
    /// `sub dst, zero, src` (subw at W32).
    Neg,
    /// `xori dst, src, -1`.
    Not,
    /// Variable shifts: `sll/srl/sra` (W forms at W32).
    ShlRR,
    LshrRR,
    AsrRR,
    /// Shift by immediate: `slli/srli/srai` (W forms at W32).
    ShlI,
    LshrI,
    AsrI,
    /// `slt/sltu dst, a, b`: compare materialization (RISC-V has no
    /// flags register, so compares produce values directly).
    SltRR,
    SltuRR,
    /// `slti/sltiu dst, a, #imm12`.
    SltiI,
    SltiuI,
    /// Sign/zero extension from byte/half/word: `slli`+`srai` pairs
    /// (sext) or `slli`+`srli` pairs (zext) in the encoder.
    Sxtb,
    Sxth,
    Sxtw,
    Uxtb,
    Uxth,
    /// Conditional branch: `b<pred> a, b, +8; jal zero, else; jal zero,
    /// then` — the imm slot carries the IcmpPred; branch targets are
    /// [then, else].
    BrCond,
    /// Direct call: `auipc ra, hi; jalr ra, ra, lo` (CALL_PLT pair).
    Bl,
    /// Indirect call through the pinned callee register: `jalr ra, rs`.
    Blr,
    /// `fence rw, rw`.
    Fence,
    // -- float ------------------------------------------------------------
    /// `fmv.s/fmv.d dst, src`.
    FMovRR,
    /// `flw/fld`. Slots: [def vec, mem].
    FLoad,
    /// `fsw/fsd`. Slots: [use vec, mem].
    FStore,
    /// `fadd.s/d` etc.
    FAddRR,
    FSubRR,
    FMulRR,
    FDivRR,
    /// `fsgnjn.s/d dst, src, src`.
    FNeg,
    /// `fsqrt.s/d dst, src`.
    FSqrt,
    /// `feq.s/d dst(gpr), a, b` (and flt/fle by encoding variant in
    /// the imm slot: 0=eq, 1=lt, 2=le).
    FCmpGpr,
    /// `fcvt.d.s` / `fcvt.s.d`.
    FCvtSD,
    FCvtDS,
    /// `fcvt.s/d.w(/wu)`: width = source width, imm = dest is double.
    Scvtf,
    Ucvtf,
    /// `fcvt.w(/wu).s/d`: width = dest width, imm = source is double.
    Fcvtzs,
    Fcvtzu,
    /// `fmv.s.x/fmv.d.x` / `fmv.x.s/fmv.x.d`.
    GprToVec,
    VecToGpr,
    // -- frame ------------------------------------------------------------
    /// Indirect jump through an embedded table of 32-bit offsets
    /// relative to the table base. Operand: the index register.
    JmpTable,
    /// `mv dst, tp` (thread pointer).
    MrsTp,
    /// Compare-and-swap expanded by the encoder into an
    /// `lr.w/d`+`sc.w/d` retry loop. Slots: [def old, expected,
    /// replacement, mem]; the memory operand is a plain register base.
    Cas,
}

pub const OP_COUNT: u32 = Op::Cas as u32 + 1;

/// Translate a framework OpId into this table's opcode enum.
pub fn op_of(id: OpId) -> Op {
    debug_assert!((16..16 + OP_COUNT).contains(&id.0), "not a riscv64 opcode: {:?}", id);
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
const fn mem_slot() -> SlotSpec {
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

fn alu3_g() -> Vec<SlotSpec> {
    vec![reg(true, Constraint::Reg), reg(false, Constraint::Reg), reg(false, Constraint::Reg)]
}
fn alu3_v() -> Vec<SlotSpec> {
    vec![vreg(true, Constraint::Reg), vreg(false, Constraint::Reg), vreg(false, Constraint::Reg)]
}
fn un_g() -> Vec<SlotSpec> {
    vec![reg(true, Constraint::Reg), reg(false, Constraint::Reg)]
}
fn un_v() -> Vec<SlotSpec> {
    vec![vreg(true, Constraint::Reg), vreg(false, Constraint::Reg)]
}
fn alu_i() -> Vec<SlotSpec> {
    vec![reg(true, Constraint::Reg), reg(false, Constraint::Reg), imm(Constraint::Any)]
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
        plain("mov", un_g()),                                                                 // MovRR
        plain("const", vec![reg(true, Constraint::Reg), imm(Constraint::Any)]),             // Const64
        plain("lea", vec![reg(true, Constraint::Reg), mem_slot()]),                         // Lea
        plain("lea.got", vec![reg(true, Constraint::Reg), mem_slot()]),                     // LeaGot
        plain("lea.tlsie", vec![reg(true, Constraint::Reg), mem_slot()]),                   // LeaTlsIe
        plain("load", vec![reg(true, Constraint::Reg), mem_slot()]),                        // Load
        plain("loads", vec![reg(true, Constraint::Reg), mem_slot()]),                       // LoadS
        plain("store", vec![reg(false, Constraint::Reg), mem_slot()]),                      // Store
        plain("add", alu3_g()),                                                             // AddRR
        plain("sub", alu3_g()),                                                             // SubRR
        plain("and", alu3_g()),                                                             // AndRR
        plain("or", alu3_g()),                                                              // OrRR
        plain("eor", alu3_g()),                                                             // EorRR
        plain("mul", alu3_g()),                                                             // MulRR
        plain("add.i", alu_i()),                                                            // AddI
        plain("sub.i", alu_i()),                                                            // SubI
        plain("mul.i", vec![reg(true, Constraint::Reg), reg(false, Constraint::Reg), imm(Constraint::Any)]), // MulI
        plain("and.i", alu_i()),                                                            // AndI
        plain("ori", alu_i()),                                                              // OrI -- placeholder name fixed below
        plain("eor.i", alu_i()),                                                            // EorI
        plain("sdiv", alu3_g()),                                                            // SdivRR
        plain("udiv", alu3_g()),                                                            // UdivRR
        plain("srem", alu3_g()),                                                            // Srem
        plain("urem", alu3_g()),                                                            // Urem
        plain("mulh", alu3_g()),                                                            // SmulhRR
        plain("mulhu", alu3_g()),                                                           // UmulhRR
        plain("neg", un_g()),                                                               // Neg
        plain("not", un_g()),                                                               // Not
        plain("sll", alu3_g()),                                                             // ShlRR
        plain("srl", alu3_g()),                                                             // LshrRR
        plain("sra", alu3_g()),                                                             // AsrRR
        plain("slli", vec![reg(true, Constraint::Reg), reg(false, Constraint::Reg), imm(Constraint::ImmRange(0, 63))]), // ShlI
        plain("srli", vec![reg(true, Constraint::Reg), reg(false, Constraint::Reg), imm(Constraint::ImmRange(0, 63))]), // LshrI
        plain("srai", vec![reg(true, Constraint::Reg), reg(false, Constraint::Reg), imm(Constraint::ImmRange(0, 63))]), // AsrI
        plain("slt", alu3_g()),                                                             // SltRR
        plain("sltu", alu3_g()),                                                            // SltuRR
        plain("slti", alu_i()),                                                             // SltiI
        plain("sltiu", alu_i()),                                                            // SltiuI
        plain("sxtb", un_g()),                                                              // Sxtb
        plain("sxth", un_g()),                                                              // Sxth
        plain("sxtw", un_g()),                                                              // Sxtw
        plain("uxtb", un_g()),                                                              // Uxtb
        plain("uxth", un_g()),                                                              // Uxth
        branchy(
            "brcond",
            vec![reg(false, Constraint::Reg), reg(false, Constraint::Reg), imm(Constraint::Any)],
        ), // BrCond
        call("call", vec![sym()]),                                                          // Bl
        call("jalr", vec![reg(false, Constraint::Reg)]),                                    // Blr
        plain("fence", Vec::new()),                                                         // Fence
        plain("fmov", un_v()),                                                              // FMovRR
        plain("fld", vec![vreg(true, Constraint::Reg), mem_slot()]),                        // FLoad
        plain("fst", vec![vreg(false, Constraint::Reg), mem_slot()]),                       // FStore
        plain("fadd", alu3_v()),                                                            // FAddRR
        plain("fsub", alu3_v()),                                                            // FSubRR
        plain("fmul", alu3_v()),                                                            // FMulRR
        plain("fdiv", alu3_v()),                                                            // FDivRR
        plain("fneg", un_v()),                                                              // FNeg
        plain("fsqrt", un_v()),                                                             // FSqrt
        plain(
            "fcmpgpr",
            vec![reg(true, Constraint::Reg), vreg(false, Constraint::Reg), vreg(false, Constraint::Reg), imm(Constraint::Any)],
        ), // FCmpGpr
        plain("fcvt.sd", vec![vreg(true, Constraint::Reg), vreg(false, Constraint::Reg)]), // FCvtSD
        plain("fcvt.ds", vec![vreg(true, Constraint::Reg), vreg(false, Constraint::Reg)]), // FCvtDS
        plain("scvtf", vec![vreg(true, Constraint::Reg), reg(false, Constraint::Reg), imm(Constraint::Any)]), // Scvtf
        plain("ucvtf", vec![vreg(true, Constraint::Reg), reg(false, Constraint::Reg), imm(Constraint::Any)]), // Ucvtf
        plain("fcvtzs", vec![reg(true, Constraint::Reg), vreg(false, Constraint::Reg), imm(Constraint::Any)]), // Fcvtzs
        plain("fcvtzu", vec![reg(true, Constraint::Reg), vreg(false, Constraint::Reg), imm(Constraint::Any)]), // Fcvtzu
        plain("fmov.g2v", vec![vreg(true, Constraint::Reg), reg(false, Constraint::Reg)]), // GprToVec
        plain("fmov.v2g", vec![reg(true, Constraint::Reg), vreg(false, Constraint::Reg)]), // VecToGpr
        branchy("jmp.table", vec![reg(false, Constraint::Reg)]),                            // JmpTable
        plain("mv.tp", vec![reg(true, Constraint::Reg)]),                                   // MrsTp
        plain(
            "cas",
            vec![reg(true, Constraint::Reg), reg(false, Constraint::Reg), reg(false, Constraint::Reg), mem_slot()],
        ), // Cas
    ]);
    assert_eq!(ops.len() as u32, 16 + OP_COUNT, "opcode table out of sync with the Op enum");
    OpcodeTable { ops }
});

pub static REGINFO: LazyLock<RegInfo> = LazyLock::new(|| {
    let mut pregs: Vec<PRegInfo> = (0..32u8)
        .map(|hw| PRegInfo {
            preg: PReg::gpr(hw),
            name: GPR_NAMES[hw as usize],
            // x0 (zero), x1 (ra), x2 (sp), x3 (gp), x4 (tp), x8 (fp)
            // and x30/x31 (encoder scratches) are reserved.
            allocatable: !(0..=4).contains(&hw) && hw != 8 && hw != regs::IP0 && hw != regs::IP1,
            // s0 is the frame pointer: reserved (never allocated, and
            // not counted as a used callee-saved register just
            // because the prologue/epilogue reference it).
            callee_saved: matches!(hw, 9 | 18..=27),
        })
        .collect();
    pregs.extend((0..32u8).map(|hw| PRegInfo {
        preg: PReg::vec(hw),
        name: Box::leak(format!("f{hw}").into_boxed_str()),
        // f31 is the vector-class encoder scratch.
        allocatable: hw != 31,
        callee_saved: matches!(hw, 8 | 9 | 18..=27),
    }));
    let allocatable: Vec<PReg> = pregs.iter().filter(|p| p.allocatable && p.preg.class == RegClass::Gpr).map(|p| p.preg).collect();
    let vec_allocatable: Vec<PReg> = (0..32u8).filter(|&hw| hw != 31).map(PReg::vec).collect();
    RegInfo {
        pregs,
        preferred: [allocatable, vec_allocatable, Vec::new()],
        non_preferred: [Vec::new(), Vec::new(), Vec::new()],
        scratch: [Some(PReg::gpr(regs::IP1)), Some(PReg::vec(31)), None],
        stack_ptr: PReg::gpr(regs::SP),
        frame_ptr: PReg::gpr(regs::FP),
    }
});

const GPR_NAMES: [&str; 32] = [
    "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11",
    "t3", "t4", "t5", "t6",
];

/// Hook-driven selection: the pattern table is empty.
pub static PATTERNS: LazyLock<PatternTable> = LazyLock::new(|| PatternTable { patterns: &[] });
