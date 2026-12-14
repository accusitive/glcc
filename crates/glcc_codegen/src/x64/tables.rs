//! x86-64 target tables: registers, opcodes, selection patterns, and
//! encoding recipes. Codegen behavior lives here as data wherever
//! possible — adding an instruction is three table rows (opcode spec,
//! encoding, patterns), not new control flow.

use std::sync::LazyLock;

use glcc_mir::{InstKind, Value};

use crate::isa::{Constraint, OpFlags, OpSpec, OpcodeTable, PRegInfo, RegInfo, SlotKind, SlotSpec};
use crate::machine::{OpId, PReg, RegClass};
use crate::sel::{Emit, EmitWidth, Pattern, PatternTable, Shape, SlotSel};

use super::enc::{Dir, Enc};
use super::regs;

#[repr(u32)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Op {
    MovRR,
    MovRI,
    MovRI64,
    Lea,
    Load,
    Store,
    AddRR,
    SubRR,
    AndRR,
    OrRR,
    XorRR,
    AddI,
    SubI,
    AndI,
    OrI,
    XorI,
    CmpRR,
    CmpI,
    TestRR,
    Jcc,
    Call,
    CallRm,
    Setcc,
    Cmov,
    Movzx8,
    Movzx16,
    Movsx8,
    Movsx16,
    Movsxd,
    ImulRR,
    ImulI,
    Neg,
    Not,
    ShlI,
    ShrI,
    SarI,
    ShlCl,
    ShrCl,
    SarCl,
    Push,
    Pop,
    Ud2,
    Mfence,
    Bswap,
    DivQU,
    DivQS,
    RemQU,
    RemQS,
    Cqo,
    XorRdx,
    MovssL,
    MovssS,
    MovsdL,
    MovsdS,
    AddSS,
    AddSD,
    SubSS,
    SubSD,
    MulSS,
    MulSD,
    DivSS,
    DivSD,
    UcomisS,
    UcomisD,
    SqrtSS,
    SqrtSD,
    CvtSi2ss,
    CvtSi2sd,
    CvtSS2si,
    CvtSD2si,
    CvtSS2sd,
    CvtSD2ss,
    MovqG2X,
    MovqX2G,
    MulQU,
    MulQS,
    /// Indirect jump through an embedded table of block-relative
    /// 32-bit offsets. Operand: the zero-based index register.
    JmpTable,
    Bsf,
    Bsr,
    Popcnt,
    MovSym32S,
    Cmpxchg,
    /// Unaligned 16-byte vector load/store. F80/F128 live whole in one
    /// XMM register, so a load or store must move all 16 bytes (the
    /// scalar movss/movsd forms touch only the low lane).
    MovupsL,
    MovupsS,
    /// SIMD vector arithmetic. Every value fills one XMM register;
    /// the opcode selects the lane shape.
    AddPS,
    AddPD,
    SubPS,
    SubPD,
    MulPS,
    MulPD,
    DivPS,
    DivPD,
    PAddB,
    PAddW,
    PAddD,
    PAddQ,
    PSubB,
    PSubW,
    PSubD,
    PSubQ,
    PAnd,
    POr,
    PXor,
    PMulLW,
    PMulUDQ,
    /// SSSE3 packed-integer operations (0F38/0F3A escapes), selected
    /// from MIR `Sssea` instructions.
    PShufB,
    PSignB,
    PSignW,
    PSignD,
    PAbsB,
    PAbsW,
    PAbsD,
    PHAddW,
    PHAddD,
    PHAddSW,
    PHSubW,
    PHSubD,
    PHSubSW,
    PMaddUBSW,
    PMulHRSW,
    PAlignR,
    /// SSE2 packed-integer operations selected from MIR
    /// `PackedInt` instructions, and the SSE3 float shuffles
    /// selected from MIR `Sssea` float forms.
    PAddSB,
    PAddSW,
    PAddUSB,
    PAddUSW,
    PSubSB,
    PSubSW,
    PSubUSB,
    PSubUSW,
    PMinUB,
    PMinSW,
    PMaxUB,
    PMaxSW,
    PAvgB,
    PAvgW,
    PPackSSWB,
    PPackSSDW,
    PPackUSWB,
    PMulHW,
    PMulHUW,
    PMaddWD,
    PSadBW,
    PUnpckHBW,
    PUnpckHWD,
    PUnpckHDQ,
    PUnpckHQDQ,
    PShufLW,
    PShufHW,
    PSllDQ,
    PSrlDQ,
    HAddPS,
    HAddPD,
    HSubPS,
    HSubPD,
    AddSubPS,
    AddSubPD,
    MovShDup,
    MovSLDup,
    /// SSE4.1 operations selected from MIR `Sse41` instructions,
    /// plus the SSE4.1 forms of the packed-integer families
    /// selected from MIR `PackedInt` instructions.
    PTest,
    RoundPS,
    RoundPD,
    RoundSS,
    RoundSD,
    PBlendW,
    BlendPS,
    BlendPD,
    PBlendVB,
    BlendVPS,
    BlendVPD,
    DpPS,
    DpPD,
    InsertPS,
    PhMinPosUW,
    PmovSXBW,
    PmovSXBD,
    PmovSXBQ,
    PmovSXWD,
    PmovSXWQ,
    PmovSXDQ,
    PmovZXBW,
    PmovZXBD,
    PmovZXBQ,
    PmovZXWD,
    PmovZXWQ,
    PmovZXDQ,
    PMulDq,
    PPackUSWD,
    PMinSB,
    PMaxSB,
    PMinUW,
    PMaxUW,
    PMinSD,
    PMaxSD,
    PMinUD,
    PMaxUD,
    MpsAdBW,
    AesEnc,
    AesDec,
    AesEncLast,
    AesDecLast,
    AesImc,
    AesKeyGenAssist,
    PcmpIstrM,
    PcmpEstrM,
    PcmpIstrI,
    PcmpEstrI,
    /// Broadcast lane 0 of the source into all four 32-bit lanes.
    PShufD,
    /// In-place lane interleaves used to broadcast a scalar.
    PUnpckLBW,
    PUnpckLWD,
    PUnpckLDQ,
    PUnpckLQDQ,
    /// Shift each lane left by an immediate.
    PSllWImm,
    PSllDImm,
    PSllQImm,
    /// Shift each lane left by the matching lane of another vector.
    PSllW,
    PSllD,
    PSllQ,
    /// Shift each lane right (logical/arithmetic) by an immediate.
    PSrlWImm,
    PSrlDImm,
    PSrlQImm,
    PSraWImm,
    PSraDImm,
    PSraQImm,
    /// Shift each lane right by the matching lane of another vector.
    PSrlW,
    PSrlD,
    PSrlQ,
    PSraW,
    PSraD,
    PSraQ,
    /// Compare packed integer lanes for equality (`pcmpeqd`), used to
    /// materialize an all-ones mask.
    PCmpEqD,
    /// Packed integer compares (`pcmpeqb/w`, `pcmpgtb/w/d/q`):
    /// per-lane 0/-1 masks for the vector selector's compares.
    PCmpEqB,
    PCmpEqW,
    PCmpGtB,
    PCmpGtW,
    PCmpGtD,
    PCmpGtQ,
    /// Packed float comparison with a predicate immediate (`cmpps` /
    /// `cmppd`), producing a 0/-1 lane mask.
    CmpPS,
    CmpPD,
    /// `xor r, r`: zero a register in two bytes instead of a five-byte
    /// `mov r, 0`.
    XorSelf,
    /// `xchg r/m, r`: implicitly locked, returns the old memory value
    /// in the register operand (the result vreg is tied to it).
    Xchg,
    /// `mov r, gs:0x58`: the Windows TEB `ThreadLocalStoragePointer`.
    MovGs58,
    /// `mov r, fs:0`: the ELF thread pointer.
    MovFs0,
    /// Rotate left by an immediate (`rol`), used for the 16-bit
    /// byte swap `BSWAP r16` cannot express.
    RolI,
    /// `setcc` tied to a zeroing source operand: the result must
    /// share the register an `xor r, r` just cleared, so the
    /// byte write leaves a clean 0/1 in the whole register. The
    /// middle operand is that (already dead) source; the encoder
    /// ignores it, exactly like a two-address ALU form's tied use.
    SetccZ,
    /// `cdq`: sign-extend EAX into EDX for a 32-bit divide (the
    /// 32-bit sibling of `Cqo`, without the REX.W prefix).
    Cdq,
    /// Scalar float min/max (`minss`/`minsd`/`maxss`/`maxsd`).
    MinSS,
    MinSD,
    MaxSS,
    MaxSD,
    /// Rotate right by an immediate / left or right by `%cl`.
    RorI,
    RolCl,
    RorCl,
    /// Packed XOR with a pool sign mask: scalar `fneg` (`xorpd`/`xorps`
    /// with the 0x8000... constant), FMul-free and single-instruction.
    XorPS,
    XorPD,
    /// Read-modify-write ALU on memory: `op %reg, (%addr)`, the fused
    /// form of `store addr, binop(load addr, other)` (e.g. `*p += x`).
    AddRM,
    SubRM,
    AndRM,
    OrRM,
    XorRM,
    /// Read-modify-write ALU with an immediate: `op $imm, (%addr)`.
    AddIM,
    SubIM,
    AndIM,
    OrIM,
    XorIM,
    /// Read-modify-write shifts by an immediate on memory.
    ShlIM,
    ShrIM,
    SarIM,
    /// Packed AND with a pool mask: scalar `fabs` (`andps`/`andpd`
    /// with the 0x7fff... constant).
    AndPS,
    AndPD,
    /// Store an immediate to memory: `mov $imm, (%addr)`.
    MovIM,
    /// Direct jump to a symbol (`jmp sym`): a tail call whose call
    /// was rewritten after frame expansion, so the epilogue already
    /// ran before it. Encodes like `Call` with the E9 opcode.
    JmpSym,
}

pub const OP_COUNT: u32 = Op::JmpSym as u32 + 1;

/// Translate a framework OpId into this table's opcode enum.
pub fn op_of(id: OpId) -> Op {
    debug_assert!((16..16 + OP_COUNT).contains(&id.0), "not an x64 opcode: {:?}", id);
    unsafe { std::mem::transmute::<u32, Op>(id.0 - 16) }
}

pub fn op_id(op: Op) -> OpId {
    OpId(op as u32 + 16)
}

const G: RegClass = RegClass::Gpr;

const fn reg(def: bool, constraint: Constraint) -> SlotSpec {
    SlotSpec {
        kind: SlotKind::Reg(G),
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

const V: RegClass = RegClass::Vec;

const fn vreg(def: bool, constraint: Constraint) -> SlotSpec {
    SlotSpec {
        kind: SlotKind::Reg(V),
        def,
        constraint,
    }
}
const fn vslot() -> SlotSpec {
    SlotSpec {
        kind: SlotKind::Reg(V),
        def: false,
        constraint: Constraint::Reg,
    }
}

/// SSE two-operand arithmetic: `op dst, src` with `src` forced into
/// `dst`, same discipline as the integer ALU family.
fn f2addr() -> Vec<SlotSpec> {
    vec![vreg(true, Constraint::Reuse(1)), vreg(false, Constraint::Reg), vreg(false, Constraint::Reg)]
}

const fn sym() -> SlotSpec {
    SlotSpec {
        kind: SlotKind::Sym,
        def: false,
        constraint: Constraint::Any,
    }
}

/// ALU two-operand register form: `op dst, b` with `a` forced into the
/// same register as `dst` (x86's destructive encoding).
fn alu_rr() -> Vec<SlotSpec> {
    vec![reg(true, Constraint::Reuse(1)), reg(false, Constraint::Reg), reg(false, Constraint::Reg)]
}

/// Shift by %cl: the count operand must sit in RCX, which only the
/// allocator can arrange — the encoder hardcodes the CL register.
fn alu_cl() -> Vec<SlotSpec> {
    vec![
        reg(true, Constraint::Reuse(1)),
        reg(false, Constraint::Reg),
        reg(false, Constraint::Fixed(PReg::gpr(super::regs::RCX))),
    ]
}

/// ALU immediate form: `op dst, imm`, same reuse discipline.
fn alu_i() -> Vec<SlotSpec> {
    vec![
        reg(true, Constraint::Reuse(1)),
        reg(false, Constraint::Reg),
        imm(Constraint::ImmRange(i32::MIN as i64, i32::MAX as i64)),
    ]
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

fn no_slots(name: &'static str) -> OpSpec {
    plain(name, Vec::new())
}

pub static OPCODES: LazyLock<OpcodeTable> = LazyLock::new(|| {
    const I32: Constraint = Constraint::ImmRange(i32::MIN as i64, i32::MAX as i64);
    // The framework's pseudo-op range occupies OpIds 0..16; target
    // opcodes start at 16, so the table is padded to match.
    let mut ops: Vec<OpSpec> = (0..16)
        .map(|_| OpSpec {
            name: "pseudo",
            slots: Vec::new(),
            flags: OpFlags::default(),
        })
        .collect();
    ops.extend(vec![
        plain("mov", vec![reg(true, Constraint::Reuse(1)), reg(false, Constraint::Reg)]), // MovRR
        plain("mov.i", vec![reg(true, Constraint::Reg), imm(I32)]),                       // MovRI
        plain("mov.i64", vec![reg(true, Constraint::Reg), imm(Constraint::Any)]),         // MovRI64
        plain("lea", vec![reg(true, Constraint::Reg), mem_slot()]),                       // Lea
        plain("load", vec![reg(true, Constraint::Reg), mem_slot()]),                      // Load
        plain("store", vec![reg(false, Constraint::Reg), mem_slot()]),                    // Store
        plain("add", alu_rr()),                                                           // AddRR
        plain("sub", alu_rr()),                                                           // SubRR
        plain("and", alu_rr()),                                                           // AndRR
        plain("or", alu_rr()),                                                            // OrRR
        plain("xor", alu_rr()),                                                           // XorRR
        plain("add.i", alu_i()),                                                          // AddI
        plain("sub.i", alu_i()),                                                          // SubI
        plain("and.i", alu_i()),                                                          // AndI
        plain("or.i", alu_i()),                                                           // OrI
        plain("xor.i", alu_i()),                                                          // XorI
        plain("cmp", vec![reg(false, Constraint::Reg), reg(false, Constraint::Reg)]),     // CmpRR
        plain("cmp.i", vec![reg(false, Constraint::Reg), imm(I32)]),                      // CmpI
        plain("test", vec![reg(false, Constraint::Reg), reg(false, Constraint::Reg)]),    // TestRR
        branchy("jcc", vec![imm(Constraint::Any)]),                                       // Jcc
        call("call", vec![sym()]),                                                        // Call
        call("call.rm", vec![reg(false, Constraint::Reg)]),                               // CallRm
        plain("setcc", vec![reg(true, Constraint::Reg), imm(Constraint::Any)]),           // Setcc
        // Conditional move: `cmovcc dst, then` executes in the false
        // value's register, so the definition is tied (Reuse) to the
        // false-path operand: dst = cond ? then : false_path. One
        // definition, no pre-MOVE — a MOVE would define the same vreg
        // twice, which regalloc2 rejects.
        plain(
            "cmov",
            vec![
                reg(true, Constraint::Reuse(1)),
                reg(false, Constraint::Reg),
                reg(false, Constraint::Reg),
                imm(Constraint::Any),
            ],
        ), // Cmov
        plain("movzx8", vec![reg(true, Constraint::Reg), reg(false, Constraint::Reg)]),  // Movzx8
        plain("movzx16", vec![reg(true, Constraint::Reg), reg(false, Constraint::Reg)]), // Movzx16
        plain("movsx8", vec![reg(true, Constraint::Reg), reg(false, Constraint::Reg)]),  // Movsx8
        plain("movsx16", vec![reg(true, Constraint::Reg), reg(false, Constraint::Reg)]), // Movsx16
        plain("movsxd", vec![reg(true, Constraint::Reg), reg(false, Constraint::Reg)]),  // Movsxd
        plain("imul", alu_rr()),                                                         // ImulRR
        plain("imul.i", vec![reg(true, Constraint::Reg), reg(false, Constraint::Reg), imm(I32)]), // ImulI
        plain("neg", vec![reg(true, Constraint::Reuse(1)), reg(false, Constraint::Reg)]), // Neg
        plain("not", vec![reg(true, Constraint::Reuse(1)), reg(false, Constraint::Reg)]), // Not
        plain("shl.i", alu_i()),                                                         // ShlI
        plain("shr.i", alu_i()),                                                         // ShrI
        plain("sar.i", alu_i()),                                                         // SarI
        plain("shl.cl", alu_cl()),                                                       // ShlCl
        plain("shr.cl", alu_cl()),                                                       // ShrCl
        plain("sar.cl", alu_cl()),                                                       // SarCl
        plain("push", vec![reg(false, Constraint::Reg)]),                                // Push
        plain("pop", vec![reg(true, Constraint::Reg)]),                                  // Pop
        no_slots("ud2"),                                                                 // Ud2
        no_slots("mfence"),                                                              // Mfence
        plain("bswap", vec![reg(true, Constraint::Reuse(1)), reg(false, Constraint::Reg)]), // Bswap
        // Divide: the setup instruction (Cqo/XorRdx) defines the
        // high-half scratch in RDX and pins the dividend in RAX; the
        // divide holds both with an early fixed use while writing the
        // result (RAX quotient / RDX remainder) at the late point.
        // The trailing slot is the half the divide writes but this
        // form does not return (remainder for div, quotient for
        // rem): a throwaway def so the allocator reloads anything
        // living in that register across the instruction.
        spec(
            "div.q",
            vec![
                reg(true, Constraint::Fixed(PReg::gpr(regs::RAX))),
                reg(false, Constraint::Fixed(PReg::gpr(regs::RDX))),
                reg(false, Constraint::Fixed(PReg::gpr(regs::RAX))),
                reg(false, Constraint::Reg),
                reg(true, Constraint::Fixed(PReg::gpr(regs::RDX))),
            ],
            OpFlags::default(),
        ), // DivQU
        spec(
            "div.s",
            vec![
                reg(true, Constraint::Fixed(PReg::gpr(regs::RAX))),
                reg(false, Constraint::Fixed(PReg::gpr(regs::RDX))),
                reg(false, Constraint::Fixed(PReg::gpr(regs::RAX))),
                reg(false, Constraint::Reg),
                reg(true, Constraint::Fixed(PReg::gpr(regs::RDX))),
            ],
            OpFlags::default(),
        ), // DivQS
        spec(
            "rem.q",
            vec![
                reg(true, Constraint::Fixed(PReg::gpr(regs::RDX))),
                reg(false, Constraint::Fixed(PReg::gpr(regs::RDX))),
                reg(false, Constraint::Fixed(PReg::gpr(regs::RAX))),
                reg(false, Constraint::Reg),
                reg(true, Constraint::Fixed(PReg::gpr(regs::RAX))),
            ],
            OpFlags::default(),
        ), // RemQU
        spec(
            "rem.s",
            vec![
                reg(true, Constraint::Fixed(PReg::gpr(regs::RDX))),
                reg(false, Constraint::Fixed(PReg::gpr(regs::RDX))),
                reg(false, Constraint::Fixed(PReg::gpr(regs::RAX))),
                reg(false, Constraint::Reg),
                reg(true, Constraint::Fixed(PReg::gpr(regs::RAX))),
            ],
            OpFlags::default(),
        ), // RemQS
        spec(
            "cqo",
            vec![reg(true, Constraint::Fixed(PReg::gpr(regs::RDX))), reg(false, Constraint::Fixed(PReg::gpr(regs::RAX)))],
            OpFlags::default(),
        ), // Cqo: scratch <- sext(rax)
        spec("xor.rdx", vec![reg(true, Constraint::Fixed(PReg::gpr(regs::RDX)))], OpFlags::default()), // XorRdx: scratch <- 0
        // SSE scalar float family. Load forms (F3/F2 0F 10) also cover
        // register-to-register moves; store forms write memory.
        plain("movss.l", vec![vreg(true, Constraint::Reg), vslot()]),                       // MovssL
        plain("movss.s", vec![vreg(false, Constraint::Reg), vslot()]),                      // MovssS
        plain("movsd.l", vec![vreg(true, Constraint::Reg), vslot()]),                       // MovsdL
        plain("movsd.s", vec![vreg(false, Constraint::Reg), vslot()]),                      // MovsdS
        plain("add.ss", f2addr()),                                                          // AddSS
        plain("add.sd", f2addr()),                                                          // AddSD
        plain("sub.ss", f2addr()),                                                          // SubSS
        plain("sub.sd", f2addr()),                                                          // SubSD
        plain("mul.ss", f2addr()),                                                          // MulSS
        plain("mul.sd", f2addr()),                                                          // MulSD
        plain("div.ss", f2addr()),                                                          // DivSS
        plain("div.sd", f2addr()),                                                          // DivSD
        plain("ucomis.s", vec![vreg(false, Constraint::Reg), vslot()]),                     // UcomisS
        plain("ucomis.d", vec![vreg(false, Constraint::Reg), vslot()]),                     // UcomisD
        plain("sqrt.ss", vec![vreg(true, Constraint::Reg), vslot()]),                       // SqrtSS
        plain("sqrt.sd", vec![vreg(true, Constraint::Reg), vslot()]),                       // SqrtSD
        plain("cvt.si2ss", vec![vreg(true, Constraint::Reg), reg(false, Constraint::Reg)]), // CvtSi2ss
        plain("cvt.si2sd", vec![vreg(true, Constraint::Reg), reg(false, Constraint::Reg)]), // CvtSi2sd
        plain("cvt.ss2si", vec![reg(true, Constraint::Reg), vslot()]),                      // CvtSS2si
        plain("cvt.sd2si", vec![reg(true, Constraint::Reg), vslot()]),                      // CvtSD2si
        plain("cvt.ss2sd", vec![vreg(true, Constraint::Reg), vslot()]),                     // CvtSS2sd
        plain("cvt.sd2ss", vec![vreg(true, Constraint::Reg), vslot()]),                     // CvtSD2ss
        plain("movq.g2x", vec![vreg(true, Constraint::Reg), reg(false, Constraint::Reg)]),  // MovqG2X
        plain("movq.x2g", vec![reg(true, Constraint::Reg), vslot()]),                       // MovqX2G
        // Widening multiply high half: RDX:RAX = RAX * rm. The result
        // is the implicit RDX definition; RAX and the rm operand are
        // ordinary uses (printed only through the rm slot).
        // The low half in RAX is dead, but declaring it as a def keeps
        // a live dividend from being allocated there across the mul.
        spec(
            "mulh.q",
            vec![
                reg(true, Constraint::Fixed(PReg::gpr(regs::RDX))),
                reg(false, Constraint::Fixed(PReg::gpr(regs::RAX))),
                reg(false, Constraint::Reg),
                reg(true, Constraint::Fixed(PReg::gpr(regs::RAX))),
            ],
            OpFlags::default(),
        ), // MulQU
        spec(
            "mulh.s",
            vec![
                reg(true, Constraint::Fixed(PReg::gpr(regs::RDX))),
                reg(false, Constraint::Fixed(PReg::gpr(regs::RAX))),
                reg(false, Constraint::Reg),
                reg(true, Constraint::Fixed(PReg::gpr(regs::RAX))),
            ],
            OpFlags::default(),
        ), // MulQS
        branchy("jmp.table", vec![reg(false, Constraint::Reg)]),                        // JmpTable
        plain("bsf", vec![reg(true, Constraint::Reg), reg(false, Constraint::Reg)]),    // Bsf
        plain("bsr", vec![reg(true, Constraint::Reg), reg(false, Constraint::Reg)]),    // Bsr
        plain("popcnt", vec![reg(true, Constraint::Reg), reg(false, Constraint::Reg)]), // Popcnt
        plain("mov.sym32s", vec![reg(true, Constraint::Reg), sym()]),                   // MovSym32S
        // CMPXCHG compares RAX with the memory operand and stores the
        // replacement only on equality; RAX ends up holding the old
        // value either way, so it is both the expected input and the
        // result output. LOCK makes the read-modify-write atomic.
        plain(
            "cmpxchg",
            vec![
                reg(true, Constraint::Fixed(PReg::gpr(regs::RAX))),
                reg(false, Constraint::Fixed(PReg::gpr(regs::RAX))),
                reg(false, Constraint::Reg),
                mem_slot(),
            ],
        ), // Cmpxchg
        plain("movups.l", vec![vreg(true, Constraint::Reg), vslot()]),                                    // MovupsL
        plain("movups.s", vec![vreg(false, Constraint::Reg), vslot()]),                                   // MovupsS
        plain("addps", f2addr()),                                                                         // AddPS
        plain("addpd", f2addr()),                                                                         // AddPD
        plain("subps", f2addr()),                                                                         // SubPS
        plain("subpd", f2addr()),                                                                         // SubPD
        plain("mulps", f2addr()),                                                                         // MulPS
        plain("mulpd", f2addr()),                                                                         // MulPD
        plain("divps", f2addr()),                                                                         // DivPS
        plain("divpd", f2addr()),                                                                         // DivPD
        plain("paddb", f2addr()),                                                                         // PAddB
        plain("paddw", f2addr()),                                                                         // PAddW
        plain("paddd", f2addr()),                                                                         // PAddD
        plain("paddq", f2addr()),                                                                         // PAddQ
        plain("psubb", f2addr()),                                                                         // PSubB
        plain("psubw", f2addr()),                                                                         // PSubW
        plain("psubd", f2addr()),                                                                         // PSubD
        plain("psubq", f2addr()),                                                                         // PSubQ
        plain("pand", f2addr()),                                                                          // PAnd
        plain("por", f2addr()),                                                                           // POr
        plain("pxor", f2addr()),                                                                          // PXor
        plain("pmullw", f2addr()),                                                                        // PMulLW
        plain("pmuludq", f2addr()),                                                                       // PMulUDQ
        plain("pshufb", f2addr()),                                                                        // PShufB
        plain("psignb", f2addr()),                                                                        // PSignB
        plain("psignw", f2addr()),                                                                        // PSignW
        plain("psignd", f2addr()),                                                                        // PSignD
        plain("pabsb", vec![vreg(true, Constraint::Reg), vslot()]),                                       // PAbsB
        plain("pabsw", vec![vreg(true, Constraint::Reg), vslot()]),                                       // PAbsW
        plain("pabsd", vec![vreg(true, Constraint::Reg), vslot()]),                                       // PAbsD
        plain("phaddw", f2addr()),                                                                        // PHAddW
        plain("phaddd", f2addr()),                                                                        // PHAddD
        plain("phaddsw", f2addr()),                                                                       // PHAddSW
        plain("phsubw", f2addr()),                                                                        // PHSubW
        plain("phsubd", f2addr()),                                                                        // PHSubD
        plain("phsubsw", f2addr()),                                                                       // PHSubSW
        plain("pmaddubsw", f2addr()),                                                                     // PMaddUBSW
        plain("pmulhrsw", f2addr()),                                                                      // PMulHRSW
        plain("palignr", vec![vreg(true, Constraint::Reuse(1)), vslot(), vslot(), imm(Constraint::Any)]), // PAlignR
        plain("paddsb", f2addr()),                                                                        // PAddSB
        plain("paddsw", f2addr()),                                                                        // PAddSW
        plain("paddusb", f2addr()),                                                                       // PAddUSB
        plain("paddusw", f2addr()),                                                                       // PAddUSW
        plain("psubsb", f2addr()),                                                                        // PSubSB
        plain("psubsw", f2addr()),                                                                        // PSubSW
        plain("psubusb", f2addr()),                                                                       // PSubUSB
        plain("psubusw", f2addr()),                                                                       // PSubUSW
        plain("pminub", f2addr()),                                                                        // PMinUB
        plain("pminsw", f2addr()),                                                                        // PMinSW
        plain("pmaxub", f2addr()),                                                                        // PMaxUB
        plain("pmaxsw", f2addr()),                                                                        // PMaxSW
        plain("pavgb", f2addr()),                                                                         // PAvgB
        plain("pavgw", f2addr()),                                                                         // PAvgW
        plain("packsswb", f2addr()),                                                                      // PPackSSWB
        plain("packssdw", f2addr()),                                                                      // PPackSSDW
        plain("packuswb", f2addr()),                                                                      // PPackUSWB
        plain("pmulhw", f2addr()),                                                                        // PMulHW
        plain("pmulhuw", f2addr()),                                                                       // PMulHUW
        plain("pmaddwd", f2addr()),                                                                       // PMaddWD
        plain("psadbw", f2addr()),                                                                        // PSadBW
        plain("punpckhbw", f2addr()),                                                                     // PUnpckHBW
        plain("punpckhwd", f2addr()),                                                                     // PUnpckHWD
        plain("punpckhdq", f2addr()),                                                                     // PUnpckHDQ
        plain("punpckhqdq", f2addr()),                                                                    // PUnpckHQDQ
        plain("pshuflw", vec![vreg(true, Constraint::Reg), vslot(), imm(Constraint::Any)]),               // PShufLW
        plain("pshufhw", vec![vreg(true, Constraint::Reg), vslot(), imm(Constraint::Any)]),               // PShufHW
        plain("pslldq", vec![vreg(true, Constraint::Reuse(1)), vslot(), imm(Constraint::Any)]),           // PSllDQ
        plain("psrldq", vec![vreg(true, Constraint::Reuse(1)), vslot(), imm(Constraint::Any)]),           // PSrlDQ
        plain("haddps", f2addr()),                                                                        // HAddPS
        plain("haddpd", f2addr()),                                                                        // HAddPD
        plain("hsubps", f2addr()),                                                                        // HSubPS
        plain("hsubpd", f2addr()),                                                                        // HSubPD
        plain("addsubps", f2addr()),                                                                      // AddSubPS
        plain("addsubpd", f2addr()),                                                                      // AddSubPD
        plain("movshdup", vec![vreg(true, Constraint::Reg), vslot()]),                                    // MovShDup
        plain("movsldup", vec![vreg(true, Constraint::Reg), vslot()]),                                    // MovSLDup
        plain("ptest", vec![vslot(), vslot()]),                                                           // PTest
        plain("roundps", vec![vreg(true, Constraint::Reg), vslot(), imm(Constraint::Any)]),               // RoundPS
        plain("roundpd", vec![vreg(true, Constraint::Reg), vslot(), imm(Constraint::Any)]),               // RoundPD
        plain("roundss", vec![vreg(true, Constraint::Reuse(1)), vslot(), vslot(), imm(Constraint::Any)]), // RoundSS
        plain("roundsd", vec![vreg(true, Constraint::Reuse(1)), vslot(), vslot(), imm(Constraint::Any)]), // RoundSD
        plain("pblendw", vec![vreg(true, Constraint::Reuse(1)), vslot(), vslot(), imm(Constraint::Any)]), // PBlendW
        plain("blendps", vec![vreg(true, Constraint::Reuse(1)), vslot(), vslot(), imm(Constraint::Any)]), // BlendPS
        plain("blendpd", vec![vreg(true, Constraint::Reuse(1)), vslot(), vslot(), imm(Constraint::Any)]), // BlendPD
        plain(
            "pblendvb",
            vec![vreg(true, Constraint::Reuse(1)), vslot(), vslot(), vreg(false, Constraint::Fixed(PReg::vec(0)))],
        ), // PBlendVB
        plain(
            "blendvps",
            vec![vreg(true, Constraint::Reuse(1)), vslot(), vslot(), vreg(false, Constraint::Fixed(PReg::vec(0)))],
        ), // BlendVPS
        plain(
            "blendvpd",
            vec![vreg(true, Constraint::Reuse(1)), vslot(), vslot(), vreg(false, Constraint::Fixed(PReg::vec(0)))],
        ), // BlendVPD
        plain("dpps", vec![vreg(true, Constraint::Reuse(1)), vslot(), vslot(), imm(Constraint::Any)]),    // DpPS
        plain("dppd", vec![vreg(true, Constraint::Reuse(1)), vslot(), vslot(), imm(Constraint::Any)]),    // DpPD
        plain("insertps", vec![vreg(true, Constraint::Reuse(1)), vslot(), vslot(), imm(Constraint::Any)]), // InsertPS
        plain("phminposuw", vec![vreg(true, Constraint::Reg), vslot()]),                                  // PhMinPosUW
        plain("pmovsxbw", vec![vreg(true, Constraint::Reg), vslot()]),                                    // PmovSXBW
        plain("pmovsxbd", vec![vreg(true, Constraint::Reg), vslot()]),                                    // PmovSXBD
        plain("pmovsxbq", vec![vreg(true, Constraint::Reg), vslot()]),                                    // PmovSXBQ
        plain("pmovsxwd", vec![vreg(true, Constraint::Reg), vslot()]),                                    // PmovSXWD
        plain("pmovsxwq", vec![vreg(true, Constraint::Reg), vslot()]),                                    // PmovSXWQ
        plain("pmovsxdq", vec![vreg(true, Constraint::Reg), vslot()]),                                    // PmovSXDQ
        plain("pmovzxbw", vec![vreg(true, Constraint::Reg), vslot()]),                                    // PmovZXBW
        plain("pmovzxbd", vec![vreg(true, Constraint::Reg), vslot()]),                                    // PmovZXBD
        plain("pmovzxbq", vec![vreg(true, Constraint::Reg), vslot()]),                                    // PmovZXBQ
        plain("pmovzxwd", vec![vreg(true, Constraint::Reg), vslot()]),                                    // PmovZXWD
        plain("pmovzxwq", vec![vreg(true, Constraint::Reg), vslot()]),                                    // PmovZXWQ
        plain("pmovzxdq", vec![vreg(true, Constraint::Reg), vslot()]),                                    // PmovZXDQ
        plain("pmuldq", f2addr()),                                                                        // PMulDq
        plain("packusdw", f2addr()),                                                                      // PPackUSWD
        plain("pminsb", f2addr()),                                                                        // PMinSB
        plain("pmaxsb", f2addr()),                                                                        // PMaxSB
        plain("pminuw", f2addr()),                                                                        // PMinUW
        plain("pmaxuw", f2addr()),                                                                        // PMaxUW
        plain("pminsd", f2addr()),                                                                        // PMinSD
        plain("pmaxsd", f2addr()),                                                                        // PMaxSD
        plain("pminud", f2addr()),                                                                        // PMinUD
        plain("pmaxud", f2addr()),                                                                        // PMaxUD
        plain("mpsadbw", vec![vreg(true, Constraint::Reuse(1)), vslot(), vslot(), imm(Constraint::Any)]), // MpsAdBW
        plain("aesenc", f2addr()),                                                                        // AesEnc
        plain("aesdec", f2addr()),                                                                        // AesDec
        plain("aesenclast", f2addr()),                                                                    // AesEncLast
        plain("aesdeclast", f2addr()),                                                                    // AesDecLast
        plain("aesimc", vec![vreg(true, Constraint::Reg), vslot()]),                                      // AesImc
        plain("aeskeygenassist", vec![vreg(true, Constraint::Reg), vslot(), imm(Constraint::Any)]),       // AesKeyGenAssist
        plain("pcmpistrm", vec![vreg(true, Constraint::Fixed(PReg::vec(0))), vslot(), vslot(), imm(Constraint::Any)]), // PcmpIstrM
        plain(
            "pcmpestrm",
            vec![
                vreg(true, Constraint::Fixed(PReg::vec(0))),
                vslot(),
                vslot(),
                reg(false, Constraint::Fixed(PReg::gpr(regs::RAX))),
                reg(false, Constraint::Fixed(PReg::gpr(regs::RDX))),
                imm(Constraint::Any),
            ],
        ), // PcmpEstrM
        plain(
            "pcmpistri",
            vec![vreg(true, Constraint::Fixed(PReg::gpr(regs::RCX))), vslot(), vslot(), imm(Constraint::Any)],
        ), // PcmpIstrI
        plain(
            "pcmpestri",
            vec![
                vreg(true, Constraint::Fixed(PReg::gpr(regs::RCX))),
                vslot(),
                vslot(),
                reg(false, Constraint::Fixed(PReg::gpr(regs::RAX))),
                reg(false, Constraint::Fixed(PReg::gpr(regs::RDX))),
                imm(Constraint::Any),
            ],
        ), // PcmpEstrI
        plain("pshufd", vec![vreg(true, Constraint::Reg), vslot(), imm(Constraint::Any)]),                // PShufD
        plain("punpcklbw", f2addr()),                                                                     // PUnpckLBW
        plain("punpcklwd", f2addr()),                                                                     // PUnpckLWD
        plain("punpckldq", f2addr()),                                                                     // PUnpckLDQ
        plain("punpcklqdq", f2addr()),                                                                    // PUnpckLQDQ
        plain("psllw.i", vec![vreg(true, Constraint::Reuse(1)), vslot(), imm(Constraint::Any)]),          // PSllWImm
        plain("pslld.i", vec![vreg(true, Constraint::Reuse(1)), vslot(), imm(Constraint::Any)]),          // PSllDImm
        plain("psllq.i", vec![vreg(true, Constraint::Reuse(1)), vslot(), imm(Constraint::Any)]),          // PSllQImm
        plain("psllw", f2addr()),                                                                         // PSllW
        plain("pslld", f2addr()),                                                                         // PSllD
        plain("psllq", f2addr()),                                                                         // PSllQ
        plain("psrlw.i", vec![vreg(true, Constraint::Reuse(1)), vslot(), imm(Constraint::Any)]),          // PSrlWImm
        plain("psrld.i", vec![vreg(true, Constraint::Reuse(1)), vslot(), imm(Constraint::Any)]),          // PSrlDImm
        plain("psrlq.i", vec![vreg(true, Constraint::Reuse(1)), vslot(), imm(Constraint::Any)]),          // PSrlQImm
        plain("psraw.i", vec![vreg(true, Constraint::Reuse(1)), vslot(), imm(Constraint::Any)]),          // PSraWImm
        plain("psrad.i", vec![vreg(true, Constraint::Reuse(1)), vslot(), imm(Constraint::Any)]),          // PSraDImm
        plain("psraq.i", vec![vreg(true, Constraint::Reuse(1)), vslot(), imm(Constraint::Any)]),          // PSraQImm
        plain("psrlw", f2addr()),                                                                         // PSrlW
        plain("psrld", f2addr()),                                                                         // PSrlD
        plain("psrlq", f2addr()),                                                                         // PSrlQ
        plain("psraw", f2addr()),                                                                         // PSraW
        plain("psrad", f2addr()),                                                                         // PSraD
        plain("psraq", f2addr()),                                                                         // PSraQ
        plain("pcmpeqd", f2addr()),                                                                       // PCmpEqD
        plain("pcmpeqb", f2addr()),                                                                       // PCmpEqB
        plain("pcmpeqw", f2addr()),                                                                       // PCmpEqW
        plain("pcmpgtb", f2addr()),                                                                       // PCmpGtB
        plain("pcmpgtw", f2addr()),                                                                       // PCmpGtW
        plain("pcmpgtd", f2addr()),                                                                       // PCmpGtD
        plain("pcmpgtq", f2addr()),                                                                       // PCmpGtQ
        plain("cmpps", vec![vreg(true, Constraint::Reuse(1)), vslot(), vslot(), imm(Constraint::Any)]),   // CmpPS
        plain("cmppd", vec![vreg(true, Constraint::Reuse(1)), vslot(), vslot(), imm(Constraint::Any)]),   // CmpPD
        plain("xor.self", vec![reg(true, Constraint::Reg)]),                                              // XorSelf
        // XCHG with a memory operand is implicitly locked; the LOCK
        // prefix stated explicitly is harmless and keeps one shape.
        plain("xchg", vec![reg(true, Constraint::Reuse(1)), reg(false, Constraint::Reg), mem_slot()]), // Xchg
        plain("mov.gs58", vec![reg(true, Constraint::Reg)]),                                           // MovGs58
        plain("mov.fs0", vec![reg(true, Constraint::Reg)]),                                            // MovFs0
        plain("rol.i", alu_i()),                                                                       // RolI
        plain("setcc.z", vec![reg(true, Constraint::Reuse(1)), reg(false, Constraint::Reg), imm(Constraint::Any)]), // SetccZ
        spec(
            "cdq",
            vec![reg(true, Constraint::Fixed(PReg::gpr(regs::RDX))), reg(false, Constraint::Fixed(PReg::gpr(regs::RAX)))],
            OpFlags::default(),
        ), // Cdq: scratch <- sext(eax)
        plain("min.ss", f2addr()),                                                                       // MinSS
        plain("min.sd", f2addr()),                                                                       // MinSD
        plain("max.ss", f2addr()),                                                                       // MaxSS
        plain("max.sd", f2addr()),                                                                       // MaxSD
        plain("ror.i", alu_i()),                                                                       // RorI
        plain("rol.cl", alu_cl()),                                                                     // RolCl
        plain("ror.cl", alu_cl()),                                                                     // RorCl
        plain("xorps", vec![vreg(true, Constraint::Reuse(1)), vreg(false, Constraint::Reg), mem_slot()]), // XorPS
        plain("xorpd", vec![vreg(true, Constraint::Reuse(1)), vreg(false, Constraint::Reg), mem_slot()]), // XorPD
        plain("add.m", vec![mem_slot(), reg(false, Constraint::Reg)]),                                      // AddRM
        plain("sub.m", vec![mem_slot(), reg(false, Constraint::Reg)]),                                      // SubRM
        plain("and.m", vec![mem_slot(), reg(false, Constraint::Reg)]),                                      // AndRM
        plain("or.m", vec![mem_slot(), reg(false, Constraint::Reg)]),                                       // OrRM
        plain("xor.m", vec![mem_slot(), reg(false, Constraint::Reg)]),                                      // XorRM
        plain("add.mi", vec![mem_slot(), imm(Constraint::ImmRange(i32::MIN as i64, i32::MAX as i64))]),     // AddIM
        plain("sub.mi", vec![mem_slot(), imm(Constraint::ImmRange(i32::MIN as i64, i32::MAX as i64))]),     // SubIM
        plain("and.mi", vec![mem_slot(), imm(Constraint::ImmRange(i32::MIN as i64, i32::MAX as i64))]),     // AndIM
        plain("or.mi", vec![mem_slot(), imm(Constraint::ImmRange(i32::MIN as i64, i32::MAX as i64))]),       // OrIM
        plain("xor.mi", vec![mem_slot(), imm(Constraint::ImmRange(i32::MIN as i64, i32::MAX as i64))]),     // XorIM
        plain("shl.mi", vec![mem_slot(), imm(Constraint::ImmRange(0, u8::MAX as i64))]),                    // ShlIM
        plain("shr.mi", vec![mem_slot(), imm(Constraint::ImmRange(0, u8::MAX as i64))]),                    // ShrIM
        plain("sar.mi", vec![mem_slot(), imm(Constraint::ImmRange(0, u8::MAX as i64))]),                    // SarIM
        plain("andps", vec![vreg(true, Constraint::Reuse(1)), vreg(false, Constraint::Reg), mem_slot()]), // AndPS
        plain("andpd", vec![vreg(true, Constraint::Reuse(1)), vreg(false, Constraint::Reg), mem_slot()]), // AndPD
        plain("mov.mi", vec![mem_slot(), imm(Constraint::ImmRange(i32::MIN as i64, i32::MAX as i64))]), // MovIM
        plain("jmp.sym", vec![sym()]),                                                                      // JmpSym
    ]);
    assert_eq!(ops.len() as u32, 16 + OP_COUNT, "opcode table out of sync with the Op enum");
    OpcodeTable { ops }
});

pub static REGINFO: LazyLock<RegInfo> = LazyLock::new(|| build_reginfo(|hw| matches!(hw, 3 | 12..=15), 15));

/// Win64 register file: `rdi`/`rsi` are nonvolatile there, and `xmm6`-`xmm15`
/// are callee-saved, so allocation stays inside `xmm0`-`xmm5` instead of
/// teaching the prologue to spill vector state.
pub static REGINFO_WIN64: LazyLock<RegInfo> = LazyLock::new(|| build_reginfo(|hw| matches!(hw, 3 | 6 | 7 | 12..=15), 5));

fn build_reginfo(gpr_callee_saved: fn(u8) -> bool, vec_scratch: u8) -> RegInfo {
    let names = ["rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"];
    let xmm_names = [
        "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15",
    ];
    let mut pregs: Vec<PRegInfo> = names
        .iter()
        .enumerate()
        .map(|(hw, name)| PRegInfo {
            preg: PReg::gpr(hw as u8),
            name,
            // RSP/RBP are reserved; R11 is the allocator's scratch.
            // Callee-saved registers are allocatable: the prologue
            // saves exactly the ones a function uses.
            // r11 is the allocator's move-cycle scratch; r10 pins the
            // indirect-call callee so argument moves cannot clobber it.
            allocatable: !matches!(hw, 4 | 5 | 10 | 11),
            callee_saved: gpr_callee_saved(hw as u8),
        })
        .collect();
    pregs.extend((0..16).map(|hw| PRegInfo {
        preg: PReg::vec(hw),
        name: xmm_names[hw as usize],
        // The vector-class scratch is excluded from allocation.
        allocatable: hw < vec_scratch,
        callee_saved: false,
    }));
    let allocatable: Vec<PReg> = pregs.iter().filter(|p| p.allocatable && p.preg.class == RegClass::Gpr).map(|p| p.preg).collect();
    let vec_allocatable: Vec<PReg> = (0..vec_scratch).map(PReg::vec).collect();
    // regalloc2's preferred set is tried before the non-preferred one, so
    // keep the volatile registers there: a value that does not cross a
    // call should not cost a push/pop pair.
    let (caller_saved, callee_saved): (Vec<PReg>, Vec<PReg>) = allocatable.iter().copied().partition(|p| !pregs[p.hw as usize].callee_saved);
    RegInfo {
        pregs,
        preferred: [caller_saved, vec_allocatable, Vec::new()],
        non_preferred: [callee_saved, Vec::new(), Vec::new()],
        scratch: [Some(PReg::gpr(regs::R11)), Some(PReg::vec(vec_scratch)), None],
        stack_ptr: PReg::gpr(regs::RSP),
        frame_ptr: PReg::gpr(regs::RBP),
    }
}

// -- Selection patterns ---------------------------------------------------

/// Two-operand ALU register op: `op dst, b` with a pinned into dst.
fn alu(op: Op) -> Vec<Emit> {
    vec![Emit {
        op: op_id(op),
        width: EmitWidth::Result,
        slots: vec![SlotSel::Result, SlotSel::Opnd(0), SlotSel::Opnd(1)],
    }]
}

/// Two-operand ALU immediate op with operand 1's constant as imm.
fn alu_imm(op: Op) -> Vec<Emit> {
    vec![Emit {
        op: op_id(op),
        width: EmitWidth::Result,
        slots: vec![SlotSel::Result, SlotSel::Opnd(0), SlotSel::OpndImm(1)],
    }]
}

fn dummy() -> Value {
    Value::new(0)
}

const I32: Shape = Shape::ConstIn(i32::MIN as i64, i32::MAX as i64);

pub static PATTERNS: LazyLock<PatternTable> = LazyLock::new(|| {
    let mut p: Vec<Pattern> = Vec::new();
    // The ALU family: immediate forms first, then the register form.
    let alu_kinds = [
        (InstKind::Add(dummy(), dummy()), Op::AddRR, Op::AddI),
        (InstKind::Sub(dummy(), dummy()), Op::SubRR, Op::SubI),
        (InstKind::And(dummy(), dummy()), Op::AndRR, Op::AndI),
        (InstKind::Or(dummy(), dummy()), Op::OrRR, Op::OrI),
        (InstKind::Xor(dummy(), dummy()), Op::XorRR, Op::XorI),
        (InstKind::Shl(dummy(), dummy()), Op::ShlCl, Op::ShlI),
        (InstKind::LShr(dummy(), dummy()), Op::ShrCl, Op::ShrI),
        (InstKind::AShr(dummy(), dummy()), Op::SarCl, Op::SarI),
    ];
    for (kind, rr, ri) in alu_kinds {
        p.push(Pattern {
            kind: kind.clone(),
            res_max: Some(64),
            lhs: Shape::Any,
            rhs: Shape::ConstIn(0, 255),
            emit: alu_imm(ri),
        });
        p.push(Pattern {
            kind: kind.clone(),
            res_max: Some(64),
            lhs: Shape::Any,
            rhs: I32,
            emit: alu_imm(ri),
        });
        p.push(Pattern {
            kind,
            res_max: Some(64),
            lhs: Shape::Any,
            rhs: Shape::Any,
            emit: alu(rr),
        });
    }
    // Multiplication by a constant uses the three-operand imul form;
    // otherwise the destructive two-operand one.
    p.push(Pattern {
        kind: InstKind::Mul(dummy(), dummy()),
        res_max: Some(64),
        lhs: Shape::Any,
        rhs: I32,
        emit: vec![Emit {
            op: op_id(Op::ImulI),
            width: EmitWidth::Result,
            slots: vec![SlotSel::Result, SlotSel::Opnd(0), SlotSel::OpndImm(1)],
        }],
    });
    p.push(Pattern {
        kind: InstKind::Mul(dummy(), dummy()),
        res_max: Some(64),
        lhs: Shape::Any,
        rhs: Shape::Any,
        emit: vec![Emit {
            op: op_id(Op::ImulRR),
            width: EmitWidth::Result,
            slots: vec![SlotSel::Result, SlotSel::Opnd(0), SlotSel::Opnd(1)],
        }],
    });
    p.push(Pattern {
        kind: InstKind::Load {
            addr: dummy(),
            flags: Default::default(),
        },
        res_max: Some(64),
        lhs: Shape::Any,
        rhs: Shape::Any,
        emit: vec![Emit {
            op: op_id(Op::Load),
            width: EmitWidth::Result,
            slots: vec![SlotSel::Result, SlotSel::MemOf(0)],
        }],
    });
    p.push(Pattern {
        kind: InstKind::Store {
            addr: dummy(),
            val: dummy(),
            flags: Default::default(),
        },
        res_max: None,
        lhs: Shape::Any,
        rhs: Shape::Any,
        emit: vec![Emit {
            op: op_id(Op::Store),
            width: EmitWidth::OfOpnd(1),
            slots: vec![SlotSel::Opnd(1), SlotSel::MemOf(0)],
        }],
    });
    p.push(Pattern {
        kind: InstKind::Neg(dummy()),
        res_max: Some(64),
        lhs: Shape::Any,
        rhs: Shape::Any,
        emit: vec![Emit {
            op: op_id(Op::Neg),
            width: EmitWidth::Result,
            slots: vec![SlotSel::Result, SlotSel::Opnd(0)],
        }],
    });
    p.push(Pattern {
        kind: InstKind::Bswap(dummy()),
        res_max: Some(64),
        lhs: Shape::Any,
        rhs: Shape::Any,
        emit: vec![Emit {
            op: op_id(Op::Bswap),
            width: EmitWidth::Result,
            slots: vec![SlotSel::Result, SlotSel::Opnd(0)],
        }],
    });
    p.push(Pattern {
        kind: InstKind::Not(dummy()),
        res_max: Some(64),
        lhs: Shape::Any,
        rhs: Shape::Any,
        emit: vec![Emit {
            op: op_id(Op::Not),
            width: EmitWidth::Result,
            slots: vec![SlotSel::Result, SlotSel::Opnd(0)],
        }],
    });
    PatternTable { patterns: p.leak() }
});

// -- Encoding recipes, parallel to OPCODES --------------------------------

pub static ENCODINGS: LazyLock<Vec<Enc>> = LazyLock::new(|| {
    vec![
        Enc::Rm {
            opc: 0x89,
            opc8: 0x88,
            dir: Dir::ToRm,
            reg_slot: 1,
            rm_slot: 0,
        }, // MovRR
        Enc::GrpI {
            opc: 0xC7,
            opc8: 0xC6,
            digit: 0,
            rm_slot: 0,
            imm_slot: 1,
        }, // MovRI
        Enc::PlusRI {
            opc: 0xB8,
            reg_slot: 0,
            imm_slot: 1,
        }, // MovRI64
        Enc::Rm {
            opc: 0x8D,
            opc8: 0x8D,
            dir: Dir::ToReg,
            reg_slot: 0,
            rm_slot: 1,
        }, // Lea
        Enc::Rm {
            opc: 0x8B,
            opc8: 0x8A,
            dir: Dir::ToReg,
            reg_slot: 0,
            rm_slot: 1,
        }, // Load
        Enc::Rm {
            opc: 0x89,
            opc8: 0x88,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 1,
        }, // Store
        Enc::Rm {
            opc: 0x03,
            opc8: 0x02,
            dir: Dir::ToReg,
            reg_slot: 0,
            rm_slot: 2,
        }, // AddRR
        Enc::Rm {
            opc: 0x2B,
            opc8: 0x2A,
            dir: Dir::ToReg,
            reg_slot: 0,
            rm_slot: 2,
        }, // SubRR
        Enc::Rm {
            opc: 0x23,
            opc8: 0x22,
            dir: Dir::ToReg,
            reg_slot: 0,
            rm_slot: 2,
        }, // AndRR
        Enc::Rm {
            opc: 0x0B,
            opc8: 0x0A,
            dir: Dir::ToReg,
            reg_slot: 0,
            rm_slot: 2,
        }, // OrRR
        Enc::Rm {
            opc: 0x33,
            opc8: 0x32,
            dir: Dir::ToReg,
            reg_slot: 0,
            rm_slot: 2,
        }, // XorRR
        Enc::GrpI {
            opc: 0x81,
            opc8: 0x80,
            digit: 0,
            rm_slot: 0,
            imm_slot: 2,
        }, // AddI
        Enc::GrpI {
            opc: 0x81,
            opc8: 0x80,
            digit: 5,
            rm_slot: 0,
            imm_slot: 2,
        }, // SubI
        Enc::GrpI {
            opc: 0x81,
            opc8: 0x80,
            digit: 4,
            rm_slot: 0,
            imm_slot: 2,
        }, // AndI
        Enc::GrpI {
            opc: 0x81,
            opc8: 0x80,
            digit: 1,
            rm_slot: 0,
            imm_slot: 2,
        }, // OrI
        Enc::GrpI {
            opc: 0x81,
            opc8: 0x80,
            digit: 6,
            rm_slot: 0,
            imm_slot: 2,
        }, // XorI
        Enc::Rm {
            opc: 0x3B,
            opc8: 0x3A,
            dir: Dir::ToReg,
            reg_slot: 0,
            rm_slot: 1,
        }, // CmpRR
        Enc::GrpI {
            opc: 0x81,
            opc8: 0x80,
            digit: 7,
            rm_slot: 0,
            imm_slot: 1,
        }, // CmpI
        Enc::Rm {
            opc: 0x85,
            opc8: 0x84,
            dir: Dir::ToRm,
            reg_slot: 1,
            rm_slot: 0,
        }, // TestRR
        Enc::Jcc,                             // Jcc
        Enc::Rel32 { call: true },            // Call
        Enc::CallRm,                          // CallRm
        Enc::Setcc,                           // Setcc
        Enc::Cmov { rm_slot: 2, cc_slot: 3 }, // Cmov
        Enc::Rm2 {
            opc: 0xB6,
            dir: Dir::ToReg,
            reg_slot: 0,
            rm_slot: 1,
        }, // Movzx8
        Enc::Rm2 {
            opc: 0xB7,
            dir: Dir::ToReg,
            reg_slot: 0,
            rm_slot: 1,
        }, // Movzx16
        Enc::Rm2 {
            opc: 0xBE,
            dir: Dir::ToReg,
            reg_slot: 0,
            rm_slot: 1,
        }, // Movsx8
        Enc::Rm2 {
            opc: 0xBF,
            dir: Dir::ToReg,
            reg_slot: 0,
            rm_slot: 1,
        }, // Movsx16
        Enc::Rm {
            opc: 0x63,
            opc8: 0x63,
            dir: Dir::ToReg,
            reg_slot: 0,
            rm_slot: 1,
        }, // Movsxd
        Enc::Rm2 {
            opc: 0xAF,
            dir: Dir::ToReg,
            reg_slot: 0,
            rm_slot: 2,
        }, // ImulRR (rm = b)
        Enc::RmI {
            opc: 0x69,
            opc8: 0x6B,
            dir: Dir::ToReg,
            reg_slot: 0,
            rm_slot: 1,
            imm_slot: 2,
        }, // ImulI
        Enc::Grp0 {
            opc: 0xF7,
            opc8: 0xF6,
            digit: 3,
            rm_slot: 0,
        }, // Neg
        Enc::Grp0 {
            opc: 0xF7,
            opc8: 0xF6,
            digit: 2,
            rm_slot: 0,
        }, // Not
        Enc::ShiftI {
            digit: 4,
            rm_slot: 0,
            imm_slot: 2,
        }, // ShlI
        Enc::ShiftI {
            digit: 5,
            rm_slot: 0,
            imm_slot: 2,
        }, // ShrI
        Enc::ShiftI {
            digit: 7,
            rm_slot: 0,
            imm_slot: 2,
        }, // SarI
        Enc::Grp0 {
            opc: 0xD3,
            opc8: 0xD2,
            digit: 4,
            rm_slot: 0,
        }, // ShlCl
        Enc::Grp0 {
            opc: 0xD3,
            opc8: 0xD2,
            digit: 5,
            rm_slot: 0,
        }, // ShrCl
        Enc::Grp0 {
            opc: 0xD3,
            opc8: 0xD2,
            digit: 7,
            rm_slot: 0,
        }, // SarCl
        Enc::PlusR { opc: 0x50, reg_slot: 0 }, // Push
        Enc::PlusR { opc: 0x58, reg_slot: 0 }, // Pop
        Enc::Fixed(&[0x0F, 0x0B]),            // Ud2
        Enc::Fixed(&[0x0F, 0xAE, 0xF0]),      // Mfence
        Enc::PlusR2 { opc: 0xC8, reg_slot: 0 }, // Bswap
        Enc::Grp0 {
            opc: 0xF7,
            opc8: 0xF6,
            digit: 6,
            rm_slot: 3,
        }, // DivQU
        Enc::Grp0 {
            opc: 0xF7,
            opc8: 0xF6,
            digit: 7,
            rm_slot: 3,
        }, // DivQS
        Enc::Grp0 {
            opc: 0xF7,
            opc8: 0xF6,
            digit: 6,
            rm_slot: 3,
        }, // RemQU
        Enc::Grp0 {
            opc: 0xF7,
            opc8: 0xF6,
            digit: 7,
            rm_slot: 3,
        }, // RemQS
        Enc::Fixed(&[0x48, 0x99]),            // Cqo (cqo)
        Enc::Rm {
            opc: 0x31,
            opc8: 0x30,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 0,
        }, // XorRdx (rm = the rdx-resident scratch)
        Enc::Sse {
            prefix: 0xF3,
            opc: 0x10,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 1,
        }, // MovssL (reg-to-reg rides the load form)
        Enc::Sse {
            prefix: 0xF3,
            opc: 0x11,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 1,
        }, // MovssS
        Enc::Sse {
            prefix: 0xF2,
            opc: 0x10,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 1,
        }, // MovsdL
        Enc::Sse {
            prefix: 0xF2,
            opc: 0x11,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 1,
        }, // MovsdS
        Enc::Sse {
            prefix: 0xF3,
            opc: 0x58,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // AddSS
        Enc::Sse {
            prefix: 0xF2,
            opc: 0x58,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // AddSD
        Enc::Sse {
            prefix: 0xF3,
            opc: 0x5C,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // SubSS
        Enc::Sse {
            prefix: 0xF2,
            opc: 0x5C,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // SubSD
        Enc::Sse {
            prefix: 0xF3,
            opc: 0x59,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // MulSS
        Enc::Sse {
            prefix: 0xF2,
            opc: 0x59,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // MulSD
        Enc::Sse {
            prefix: 0xF3,
            opc: 0x5E,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // DivSS
        Enc::Sse {
            prefix: 0xF2,
            opc: 0x5E,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // DivSD
        Enc::Sse {
            prefix: 0x00,
            opc: 0x2E,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 1,
        }, // UcomisS
        Enc::Sse {
            prefix: 0x66,
            opc: 0x2E,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 1,
        }, // UcomisD
        Enc::Sse {
            prefix: 0xF3,
            opc: 0x51,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 1,
        }, // SqrtSS
        Enc::Sse {
            prefix: 0xF2,
            opc: 0x51,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 1,
        }, // SqrtSD
        Enc::Sse {
            prefix: 0xF3,
            opc: 0x2A,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 1,
        }, // CvtSi2ss
        Enc::Sse {
            prefix: 0xF2,
            opc: 0x2A,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 1,
        }, // CvtSi2sd
        Enc::Sse {
            prefix: 0xF3,
            opc: 0x2C,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 1,
        }, // CvtSS2si
        Enc::Sse {
            prefix: 0xF2,
            opc: 0x2C,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 1,
        }, // CvtSD2si
        Enc::Sse {
            prefix: 0xF3,
            opc: 0x5A,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 1,
        }, // CvtSS2sd
        Enc::Sse {
            prefix: 0xF2,
            opc: 0x5A,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 1,
        }, // CvtSD2ss
        Enc::Sse {
            prefix: 0x66,
            opc: 0x6E,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 1,
        }, // MovqG2X (REX.W via width)
        // 66 0F 7E /r: REG field is the XMM source, RM the GPR
        // destination — the reverse of the 0x6E form above.
        Enc::Sse {
            prefix: 0x66,
            opc: 0x7E,
            dir: Dir::ToRm,
            reg_slot: 1,
            rm_slot: 0,
        }, // MovqX2G
        Enc::Grp0 {
            opc: 0xF7,
            opc8: 0xF6,
            digit: 4,
            rm_slot: 2,
        }, // MulQU
        Enc::Grp0 {
            opc: 0xF7,
            opc8: 0xF6,
            digit: 5,
            rm_slot: 2,
        }, // MulQS
        Enc::Fixed(&[]), // JmpTable (custom)
        Enc::Rm2 {
            opc: 0xBC,
            dir: Dir::ToReg,
            reg_slot: 0,
            rm_slot: 1,
        }, // Bsf
        Enc::Rm2 {
            opc: 0xBD,
            dir: Dir::ToReg,
            reg_slot: 0,
            rm_slot: 1,
        }, // Bsr
        Enc::Sse {
            prefix: 0xF3,
            opc: 0xB8,
            dir: Dir::ToReg,
            reg_slot: 0,
            rm_slot: 1,
        }, // Popcnt
        Enc::GrpSym32S {
            opc: 0xC7,
            digit: 0,
            rm_slot: 0,
            sym_slot: 1,
        }, // MovSym32S
        Enc::LockRm {
            opc: 0xB1,
            opc8: 0xB0,
            dir: Dir::ToRm,
            reg_slot: 2,
            rm_slot: 3,
        }, // Cmpxchg
        Enc::Sse {
            prefix: 0x00,
            opc: 0x10,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 1,
        }, // MovupsL
        Enc::Sse {
            prefix: 0x00,
            opc: 0x11,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 1,
        }, // MovupsS
        Enc::Sse {
            prefix: 0x00,
            opc: 0x58,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // AddPS
        Enc::Sse {
            prefix: 0x66,
            opc: 0x58,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // AddPD
        Enc::Sse {
            prefix: 0x00,
            opc: 0x5C,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // SubPS
        Enc::Sse {
            prefix: 0x66,
            opc: 0x5C,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // SubPD
        Enc::Sse {
            prefix: 0x00,
            opc: 0x59,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // MulPS
        Enc::Sse {
            prefix: 0x66,
            opc: 0x59,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // MulPD
        Enc::Sse {
            prefix: 0x00,
            opc: 0x5E,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // DivPS
        Enc::Sse {
            prefix: 0x66,
            opc: 0x5E,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // DivPD
        Enc::Sse {
            prefix: 0x66,
            opc: 0xFC,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PAddB
        Enc::Sse {
            prefix: 0x66,
            opc: 0xFD,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PAddW
        Enc::Sse {
            prefix: 0x66,
            opc: 0xFE,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PAddD
        Enc::Sse {
            prefix: 0x66,
            opc: 0xD4,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PAddQ
        Enc::Sse {
            prefix: 0x66,
            opc: 0xF8,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PSubB
        Enc::Sse {
            prefix: 0x66,
            opc: 0xF9,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PSubW
        Enc::Sse {
            prefix: 0x66,
            opc: 0xFA,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PSubD
        Enc::Sse {
            prefix: 0x66,
            opc: 0xFB,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PSubQ
        Enc::Sse {
            prefix: 0x66,
            opc: 0xDB,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PAnd
        Enc::Sse {
            prefix: 0x66,
            opc: 0xEB,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // POr
        Enc::Sse {
            prefix: 0x66,
            opc: 0xEF,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PXor
        Enc::Sse {
            prefix: 0x66,
            opc: 0xD5,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PMulLW
        Enc::Sse {
            prefix: 0x66,
            opc: 0xF4,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PMulUDQ
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x00,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PShufB
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x08,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PSignB
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x09,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PSignW
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x0A,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PSignD
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x1C,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 1,
        }, // PAbsB
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x1D,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 1,
        }, // PAbsW
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x1E,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 1,
        }, // PAbsD
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x01,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PHAddW
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x02,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PHAddD
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x03,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PHAddSW
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x05,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PHSubW
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x06,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PHSubD
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x07,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PHSubSW
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x04,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PMaddUBSW
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x0B,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PMulHRSW
        Enc::Sse3Imm {
            prefix: 0x66,
            escape: 0x3A,
            opc: 0x0F,
            reg_slot: 0,
            rm_slot: 2,
            imm_slot: 3,
        }, // PAlignR
        Enc::Sse {
            prefix: 0x66,
            opc: 0xEC,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PAddSB
        Enc::Sse {
            prefix: 0x66,
            opc: 0xED,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PAddSW
        Enc::Sse {
            prefix: 0x66,
            opc: 0xDC,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PAddUSB
        Enc::Sse {
            prefix: 0x66,
            opc: 0xDD,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PAddUSW
        Enc::Sse {
            prefix: 0x66,
            opc: 0xE8,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PSubSB
        Enc::Sse {
            prefix: 0x66,
            opc: 0xE9,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PSubSW
        Enc::Sse {
            prefix: 0x66,
            opc: 0xD8,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PSubUSB
        Enc::Sse {
            prefix: 0x66,
            opc: 0xD9,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PSubUSW
        Enc::Sse {
            prefix: 0x66,
            opc: 0xDA,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PMinUB
        Enc::Sse {
            prefix: 0x66,
            opc: 0xEA,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PMinSW
        Enc::Sse {
            prefix: 0x66,
            opc: 0xDE,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PMaxUB
        Enc::Sse {
            prefix: 0x66,
            opc: 0xEE,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PMaxSW
        Enc::Sse {
            prefix: 0x66,
            opc: 0xE0,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PAvgB
        Enc::Sse {
            prefix: 0x66,
            opc: 0xE3,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PAvgW
        Enc::Sse {
            prefix: 0x66,
            opc: 0x63,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PPackSSWB
        Enc::Sse {
            prefix: 0x66,
            opc: 0x6B,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PPackSSDW
        Enc::Sse {
            prefix: 0x66,
            opc: 0x67,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PPackUSWB
        Enc::Sse {
            prefix: 0x66,
            opc: 0xE5,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PMulHW
        Enc::Sse {
            prefix: 0x66,
            opc: 0xE4,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PMulHUW
        Enc::Sse {
            prefix: 0x66,
            opc: 0xF5,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PMaddWD
        Enc::Sse {
            prefix: 0x66,
            opc: 0xF6,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PSadBW
        Enc::Sse {
            prefix: 0x66,
            opc: 0x68,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PUnpckHBW
        Enc::Sse {
            prefix: 0x66,
            opc: 0x69,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PUnpckHWD
        Enc::Sse {
            prefix: 0x66,
            opc: 0x6A,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PUnpckHDQ
        Enc::Sse {
            prefix: 0x66,
            opc: 0x6D,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PUnpckHQDQ
        Enc::SseImm {
            prefix: 0xF2,
            opc: 0x70,
            reg_slot: 0,
            rm_slot: 1,
            imm_slot: 2,
        }, // PShufLW
        Enc::SseImm {
            prefix: 0xF3,
            opc: 0x70,
            reg_slot: 0,
            rm_slot: 1,
            imm_slot: 2,
        }, // PShufHW
        Enc::SseGrpI {
            prefix: 0x66,
            opc: 0x73,
            digit: 7,
            rm_slot: 1,
            imm_slot: 2,
        }, // PSllDQ
        Enc::SseGrpI {
            prefix: 0x66,
            opc: 0x73,
            digit: 3,
            rm_slot: 1,
            imm_slot: 2,
        }, // PSrlDQ
        Enc::Sse {
            prefix: 0xF2,
            opc: 0x7C,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // HAddPS
        Enc::Sse {
            prefix: 0x66,
            opc: 0x7C,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // HAddPD
        Enc::Sse {
            prefix: 0xF2,
            opc: 0x7D,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // HSubPS
        Enc::Sse {
            prefix: 0x66,
            opc: 0x7D,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // HSubPD
        Enc::Sse {
            prefix: 0xF2,
            opc: 0xD0,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // AddSubPS
        Enc::Sse {
            prefix: 0x66,
            opc: 0xD0,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // AddSubPD
        Enc::Sse {
            prefix: 0xF3,
            opc: 0x16,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 1,
        }, // MovShDup
        Enc::Sse {
            prefix: 0xF3,
            opc: 0x12,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 1,
        }, // MovSLDup
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x17,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 1,
        }, // PTest
        Enc::Sse3Imm {
            prefix: 0x66,
            escape: 0x3A,
            opc: 0x08,
            reg_slot: 0,
            rm_slot: 1,
            imm_slot: 2,
        }, // RoundPS
        Enc::Sse3Imm {
            prefix: 0x66,
            escape: 0x3A,
            opc: 0x09,
            reg_slot: 0,
            rm_slot: 1,
            imm_slot: 2,
        }, // RoundPD
        Enc::Sse3Imm {
            prefix: 0x66,
            escape: 0x3A,
            opc: 0x0A,
            reg_slot: 0,
            rm_slot: 2,
            imm_slot: 3,
        }, // RoundSS
        Enc::Sse3Imm {
            prefix: 0x66,
            escape: 0x3A,
            opc: 0x0B,
            reg_slot: 0,
            rm_slot: 2,
            imm_slot: 3,
        }, // RoundSD
        Enc::Sse3Imm {
            prefix: 0x66,
            escape: 0x3A,
            opc: 0x0E,
            reg_slot: 0,
            rm_slot: 2,
            imm_slot: 3,
        }, // PBlendW
        Enc::Sse3Imm {
            prefix: 0x66,
            escape: 0x3A,
            opc: 0x0C,
            reg_slot: 0,
            rm_slot: 2,
            imm_slot: 3,
        }, // BlendPS
        Enc::Sse3Imm {
            prefix: 0x66,
            escape: 0x3A,
            opc: 0x0D,
            reg_slot: 0,
            rm_slot: 2,
            imm_slot: 3,
        }, // BlendPD
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x10,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PBlendVB
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x14,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // BlendVPS
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x15,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // BlendVPD
        Enc::Sse3Imm {
            prefix: 0x66,
            escape: 0x3A,
            opc: 0x40,
            reg_slot: 0,
            rm_slot: 2,
            imm_slot: 3,
        }, // DpPS
        Enc::Sse3Imm {
            prefix: 0x66,
            escape: 0x3A,
            opc: 0x41,
            reg_slot: 0,
            rm_slot: 2,
            imm_slot: 3,
        }, // DpPD
        Enc::Sse3Imm {
            prefix: 0x66,
            escape: 0x3A,
            opc: 0x21,
            reg_slot: 0,
            rm_slot: 2,
            imm_slot: 3,
        }, // InsertPS
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x41,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 1,
        }, // PhMinPosUW
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x20,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 1,
        }, // PmovSXBW
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x21,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 1,
        }, // PmovSXBD
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x22,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 1,
        }, // PmovSXBQ
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x23,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 1,
        }, // PmovSXWD
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x24,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 1,
        }, // PmovSXWQ
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x25,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 1,
        }, // PmovSXDQ
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x30,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 1,
        }, // PmovZXBW
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x31,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 1,
        }, // PmovZXBD
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x32,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 1,
        }, // PmovZXBQ
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x33,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 1,
        }, // PmovZXWD
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x34,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 1,
        }, // PmovZXWQ
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x35,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 1,
        }, // PmovZXDQ
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x28,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PMulDq
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x2B,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PPackUSWD
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x38,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PMinSB
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x3C,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PMaxSB
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x3A,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PMinUW
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x3E,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PMaxUW
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x39,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PMinSD
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x3D,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PMaxSD
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x3B,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PMinUD
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0x3F,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PMaxUD
        Enc::Sse3Imm {
            prefix: 0x66,
            escape: 0x3A,
            opc: 0x42,
            reg_slot: 0,
            rm_slot: 2,
            imm_slot: 3,
        }, // MpsAdBW
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0xDC,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // AesEnc
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0xDE,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // AesDec
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0xDD,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // AesEncLast
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0xDF,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // AesDecLast
        Enc::Sse3 {
            prefix: 0x66,
            escape: 0x38,
            opc: 0xDB,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 1,
        }, // AesImc
        Enc::Sse3Imm {
            prefix: 0x66,
            escape: 0x3A,
            opc: 0xDF,
            reg_slot: 0,
            rm_slot: 1,
            imm_slot: 2,
        }, // AesKeyGenAssist
        Enc::Sse3Imm {
            prefix: 0x66,
            escape: 0x3A,
            opc: 0x62,
            reg_slot: 1,
            rm_slot: 2,
            imm_slot: 3,
        }, // PcmpIstrM
        Enc::Sse3Imm {
            prefix: 0x66,
            escape: 0x3A,
            opc: 0x60,
            reg_slot: 1,
            rm_slot: 2,
            imm_slot: 5,
        }, // PcmpEstrM
        Enc::Sse3Imm {
            prefix: 0x66,
            escape: 0x3A,
            opc: 0x63,
            reg_slot: 1,
            rm_slot: 2,
            imm_slot: 3,
        }, // PcmpIstrI
        Enc::Sse3Imm {
            prefix: 0x66,
            escape: 0x3A,
            opc: 0x61,
            reg_slot: 1,
            rm_slot: 2,
            imm_slot: 5,
        }, // PcmpEstrI
        Enc::SseImm {
            prefix: 0x66,
            opc: 0x70,
            reg_slot: 0,
            rm_slot: 1,
            imm_slot: 2,
        }, // PShufD
        Enc::Sse {
            prefix: 0x66,
            opc: 0x60,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PUnpckLBW
        Enc::Sse {
            prefix: 0x66,
            opc: 0x61,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PUnpckLWD
        Enc::Sse {
            prefix: 0x66,
            opc: 0x62,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PUnpckLDQ
        Enc::Sse {
            prefix: 0x66,
            opc: 0x6C,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PUnpckLQDQ
        Enc::SseGrpI {
            prefix: 0x66,
            opc: 0x71,
            digit: 6,
            rm_slot: 1,
            imm_slot: 2,
        }, // PSllWImm
        Enc::SseGrpI {
            prefix: 0x66,
            opc: 0x72,
            digit: 6,
            rm_slot: 1,
            imm_slot: 2,
        }, // PSllDImm
        Enc::SseGrpI {
            prefix: 0x66,
            opc: 0x73,
            digit: 6,
            rm_slot: 1,
            imm_slot: 2,
        }, // PSllQImm
        Enc::Sse {
            prefix: 0x66,
            opc: 0xF1,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PSllW
        Enc::Sse {
            prefix: 0x66,
            opc: 0xF2,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PSllD
        Enc::Sse {
            prefix: 0x66,
            opc: 0xF3,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PSllQ
        Enc::SseGrpI {
            prefix: 0x66,
            opc: 0x71,
            digit: 2,
            rm_slot: 1,
            imm_slot: 2,
        }, // PSrlWImm
        Enc::SseGrpI {
            prefix: 0x66,
            opc: 0x72,
            digit: 2,
            rm_slot: 1,
            imm_slot: 2,
        }, // PSrlDImm
        Enc::SseGrpI {
            prefix: 0x66,
            opc: 0x73,
            digit: 2,
            rm_slot: 1,
            imm_slot: 2,
        }, // PSrlQImm
        Enc::SseGrpI {
            prefix: 0x66,
            opc: 0x71,
            digit: 4,
            rm_slot: 1,
            imm_slot: 2,
        }, // PSraWImm
        Enc::SseGrpI {
            prefix: 0x66,
            opc: 0x72,
            digit: 4,
            rm_slot: 1,
            imm_slot: 2,
        }, // PSraDImm
        Enc::SseGrpI {
            prefix: 0x66,
            opc: 0x73,
            digit: 4,
            rm_slot: 1,
            imm_slot: 2,
        }, // PSraQImm
        Enc::Sse {
            prefix: 0x66,
            opc: 0xD1,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PSrlW
        Enc::Sse {
            prefix: 0x66,
            opc: 0xD2,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PSrlD
        Enc::Sse {
            prefix: 0x66,
            opc: 0xD3,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PSrlQ
        Enc::Sse {
            prefix: 0x66,
            opc: 0xE1,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PSraW
        Enc::Sse {
            prefix: 0x66,
            opc: 0xE2,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PSraD
        Enc::Sse {
            prefix: 0x66,
            opc: 0xE3,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PSraQ
        Enc::Sse {
            prefix: 0x66,
            opc: 0x76,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PCmpEqD
        Enc::Sse {
            prefix: 0x66,
            opc: 0x74,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PCmpEqB
        Enc::Sse {
            prefix: 0x66,
            opc: 0x75,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PCmpEqW
        Enc::Sse {
            prefix: 0x66,
            opc: 0x64,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PCmpGtB
        Enc::Sse {
            prefix: 0x66,
            opc: 0x65,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PCmpGtW
        Enc::Sse {
            prefix: 0x66,
            opc: 0x66,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PCmpGtD
        Enc::Sse {
            prefix: 0x66,
            opc: 0x37,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // PCmpGtQ
        Enc::SseImm {
            prefix: 0x00,
            opc: 0xC2,
            reg_slot: 0,
            rm_slot: 2,
            imm_slot: 3,
        }, // CmpPS
        Enc::SseImm {
            prefix: 0x66,
            opc: 0xC2,
            reg_slot: 0,
            rm_slot: 2,
            imm_slot: 3,
        }, // CmpPD
        Enc::Rm {
            opc: 0x31,
            opc8: 0x30,
            dir: Dir::ToReg,
            reg_slot: 0,
            rm_slot: 0,
        }, // XorSelf
        Enc::LockRmPlain {
            opc: 0x87,
            opc8: 0x86,
            dir: Dir::ToRm,
            reg_slot: 1,
            rm_slot: 2,
        }, // Xchg
        Enc::SegSelf {
            seg: 0x65,
            disp: 0x58,
            reg_slot: 0,
        }, // MovGs58
        Enc::SegSelf { seg: 0x64, disp: 0, reg_slot: 0 }, // MovFs0
        Enc::ShiftI {
            digit: 0,
            rm_slot: 0,
            imm_slot: 2,
        }, // RolI
        Enc::Setcc, // SetccZ (cc immediate located by operand scan)
        Enc::Fixed(&[0x99]), // Cdq (cdq)
        Enc::Sse {
            prefix: 0xF3,
            opc: 0x5D,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // MinSS
        Enc::Sse {
            prefix: 0xF2,
            opc: 0x5D,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // MinSD
        Enc::Sse {
            prefix: 0xF3,
            opc: 0x5F,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // MaxSS
        Enc::Sse {
            prefix: 0xF2,
            opc: 0x5F,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // MaxSD
        Enc::ShiftI {
            digit: 1,
            rm_slot: 0,
            imm_slot: 2,
        }, // RorI
        Enc::Grp0 {
            opc: 0xD3,
            opc8: 0xD2,
            digit: 0,
            rm_slot: 0,
        }, // RolCl
        Enc::Grp0 {
            opc: 0xD3,
            opc8: 0xD2,
            digit: 1,
            rm_slot: 0,
        }, // RorCl
        Enc::Sse {
            prefix: 0x00,
            opc: 0x57,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // XorPS
        Enc::Sse {
            prefix: 0x66,
            opc: 0x57,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // XorPD
        Enc::Rm {
            opc: 0x01,
            opc8: 0x00,
            dir: Dir::ToRm,
            reg_slot: 1,
            rm_slot: 0,
        }, // AddRM
        Enc::Rm {
            opc: 0x29,
            opc8: 0x28,
            dir: Dir::ToRm,
            reg_slot: 1,
            rm_slot: 0,
        }, // SubRM
        Enc::Rm {
            opc: 0x21,
            opc8: 0x20,
            dir: Dir::ToRm,
            reg_slot: 1,
            rm_slot: 0,
        }, // AndRM
        Enc::Rm {
            opc: 0x09,
            opc8: 0x08,
            dir: Dir::ToRm,
            reg_slot: 1,
            rm_slot: 0,
        }, // OrRM
        Enc::Rm {
            opc: 0x31,
            opc8: 0x30,
            dir: Dir::ToRm,
            reg_slot: 1,
            rm_slot: 0,
        }, // XorRM
        Enc::GrpI {
            opc: 0x81,
            opc8: 0x80,
            digit: 0,
            rm_slot: 0,
            imm_slot: 1,
        }, // AddIM
        Enc::GrpI {
            opc: 0x81,
            opc8: 0x80,
            digit: 5,
            rm_slot: 0,
            imm_slot: 1,
        }, // SubIM
        Enc::GrpI {
            opc: 0x81,
            opc8: 0x80,
            digit: 4,
            rm_slot: 0,
            imm_slot: 1,
        }, // AndIM
        Enc::GrpI {
            opc: 0x81,
            opc8: 0x80,
            digit: 1,
            rm_slot: 0,
            imm_slot: 1,
        }, // OrIM
        Enc::GrpI {
            opc: 0x81,
            opc8: 0x80,
            digit: 6,
            rm_slot: 0,
            imm_slot: 1,
        }, // XorIM
        Enc::ShiftI {
            digit: 4,
            rm_slot: 0,
            imm_slot: 1,
        }, // ShlIM
        Enc::ShiftI {
            digit: 5,
            rm_slot: 0,
            imm_slot: 1,
        }, // ShrIM
        Enc::ShiftI {
            digit: 7,
            rm_slot: 0,
            imm_slot: 1,
        }, // SarIM
        Enc::Sse {
            prefix: 0x00,
            opc: 0x54,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // AndPS
        Enc::Sse {
            prefix: 0x66,
            opc: 0x54,
            dir: Dir::ToRm,
            reg_slot: 0,
            rm_slot: 2,
        }, // AndPD
        Enc::GrpI {
            opc: 0xC7,
            opc8: 0xC6,
            digit: 0,
            rm_slot: 0,
            imm_slot: 1,
        }, // MovIM
        Enc::Rel32 { call: false }, // JmpSym
    ]
});
