//! Machine-level IR: the shape every target lowers MIR into and encodes
//! from. The IR is deliberately small — one instruction record with an
//! opcode id plus an operand list — because everything downstream
//! (register allocation, scheduling, encoding) is driven by per-target
//! tables keyed on the opcode id, not by IR variants.
//!
//! Register values use the regalloc2 vocabulary: virtual registers
//! ([`VReg`]) before allocation, physical registers ([`PReg`]) after.
//! Exotic targets that do not allocate registers (stack machines, VMs)
//! still use `VReg`s as local slots and skip the RA pass; nothing in the
//! pipeline below selection assumes physical registers exist.

use glcc_mir::{Extern, Func, Global, Location};
use smallvec::SmallVec;

/// Identifies a machine instruction within a target's opcode table. The
/// framework owns a reserved range for its pseudo instructions; target
/// opcodes start above it.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct OpId(pub u32);

impl OpId {
    /// Framework pseudo-instructions, shared by every target. These
    /// never encode directly; targets expand them against their own
    /// register and frame models.
    pub const MOVE: OpId = OpId(0);
    pub const SPILL: OpId = OpId(1);
    pub const RELOAD: OpId = OpId(2);
    /// Return from the function; its register operand (when present)
    /// is constrained to the ABI return register.
    pub const RET: OpId = OpId(3);
    /// Unconditional jump, used by the framework's critical-edge
    /// splitting; targets encode it as a plain jump.
    pub const JMP: OpId = OpId(4);
    /// Trap (unreachable); ends a block like [`OpId::RET`].
    pub const UNREACHABLE: OpId = OpId(5);
    /// Inline asm block; the template and operand protocol live in
    /// [`MInst::asm`]. Targets render it post-RA with the assigned
    /// physical registers and splice the assembled bytes into `.text`.
    pub const ASM: OpId = OpId(6);
    /// Encodes to nothing. Separates runs of MOVEs that are separate
    /// parallel move sets (entry pins from block-argument copies).
    pub const NOP: OpId = OpId(7);

    pub fn is_pseudo(self) -> bool {
        self.0 < 16
    }
}

/// Register class of a value. Targets with more classes extend the
/// per-target register tables, not this enum: it names only what the
/// framework itself must distinguish (the allocator's class sets and
/// spill sizes). `Vmx` is PowerPC AltiveVec/VMX on PPC64, whose
/// 128-bit vector registers are a separate file from the FP registers
/// that otherwise share the `Vec` class.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RegClass {
    Gpr,
    Vec,
    Vmx,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct VReg(pub u32);

/// A physical register. `hw` is the target's hardware encoding number
/// (x86-64: the ModRM `reg` field value, 0..16), not a dense index.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PReg {
    pub hw: u8,
    pub class: RegClass,
}

impl PReg {
    pub const fn gpr(hw: u8) -> Self {
        PReg { hw, class: RegClass::Gpr }
    }
    pub const fn vec(hw: u8) -> Self {
        PReg { hw, class: RegClass::Vec }
    }
    pub const fn vmx(hw: u8) -> Self {
        PReg { hw, class: RegClass::Vmx }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Reg {
    /// Virtual register (pre-allocation).
    V(VReg),
    /// Physical register (post-allocation, or ABI-fixed).
    P(PReg),
    /// A frame slot (alloca); resolved to a frame-pointer-relative
    /// address post-RA. Only meaningful as a memory base.
    FI(u32),
    /// A register-allocator spill slot (post-allocation).
    Spill(u32),
}

impl Reg {
    pub fn vreg(self) -> Option<VReg> {
        match self {
            Reg::V(v) => Some(v),
            _ => None,
        }
    }

    pub fn preg(self) -> Option<PReg> {
        match self {
            Reg::P(p) => Some(p),
            _ => None,
        }
    }
}

/// Operand width in bits, carried per instruction rather than per
/// opcode variant so one table row covers a whole width family. Ignored
/// by widthless opcodes (`call`, `ret`, branches).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Width {
    W8,
    W16,
    W32,
    W64,
    /// 128-bit carrier, for wide-float (F80/F128) values that ride a
    /// full vector register. Only the encodings that move 16 bytes
    /// (wide loads/stores, register copies) interpret it; arithmetic
    /// stays at W32/W64 on targets whose wide floats are libcalls.
    W128,
}

impl Width {
    pub fn bytes(self) -> u32 {
        match self {
            Width::W8 => 1,
            Width::W16 => 2,
            Width::W32 => 4,
            Width::W64 => 8,
            Width::W128 => 16,
        }
    }
}

/// What a symbol reference points at. Resolved to an object-file symbol
/// at emission.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SymTarget {
    Func(Func),
    Extern(Extern),
    Global(Global),
    /// A named symbol outside the module's tables (runtime libcalls
    /// like `memcpy`); resolved to an extern at emission.
    Named(&'static str),
}

/// Relocation shape of a symbol field. Targets translate these to
/// format-specific types at emission.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RelocKind {
    Abs64,
    /// 32-bit absolute field (`.long sym - .` without pcrel... plain
    /// `R_X86_64_32` data references).
    Abs32,
    /// 32-bit absolute field sign-extended to 64 bits (`R_X86_64_32S`;
    /// x86-64 `push $label` and similar code immediates).
    Abs32S,
    /// 32-bit image-relative field (`IMAGE_REL_AMD64_ADDR32NB`): the
    /// PE `.pdata`/`.xdata` metadata addresses frames by RVA, not VA.
    /// Not representable in ELF, where it is only used on Windows.
    Abs32NB,
    /// 32-bit RIP-relative field (x86-64 `lea`, direct calls want
    /// [`RelocKind::Plt32`]).
    PcRel32,
    /// 32-bit RIP-relative call/branch to a possibly-interposed symbol.
    Plt32,
    /// 32-bit RIP-relative field naming a TLS symbol's initial-exec
    /// GOT slot (ELF `R_X86_64_GOTTPOFF`): loading it yields the
    /// symbol's thread-pointer offset.
    GotTpOff,
    /// 32-bit RIP-relative field naming a symbol's GOT slot (ELF
    /// `R_X86_64_GOTPCREL`): loading it yields the symbol's address,
    /// for external data in position-independent code.
    GotPcRel,
    /// 32-bit section-relative field (COFF `IMAGE_REL_AMD64_SECREL`):
    /// the offset of a symbol within its section, as Windows native
    /// TLS addressing needs it.
    SecRel32,
    /// AArch64 `adrp` field: page-of(S+A) minus page-of(field), written
    /// into the split immhi:immlo bits.
    PagePc,
    /// AArch64 low-12 addend: (S+A) & 0xFFF, ORed into the instruction's
    /// imm12 field (the `add` of an adrp/add pair).
    Lo12,
    /// AArch64 26-bit PC-relative call/branch field (b/bl), in units of
    /// instructions.
    Call26,
    /// AArch64 conditional-branch imm19 field (`b.cond`/`cbz`/`cbnz`
    /// in inline-asm fragments), in units of instructions.
    A64CondBr19,
    /// AArch64 test-branch imm14 field (`tbz`/`tbnz` in fragments).
    A64TstBr14,
    /// AArch64 `adr` imm21 field (`R_AARCH64_ADR_PREL_LO21`).
    A64AdrPrelLo21,
    /// AArch64 load/store unsigned-offset imm12 of a symbol
    /// (`R_AARCH64_LDST{8,16,32,64}_ABS_LO12_NC` in fragments), by
    /// access size.
    A64Ldst8Lo12,
    A64Ldst16Lo12,
    A64Ldst32Lo12,
    A64Ldst64Lo12,
    /// AArch64 GOT-indirect pair: page-of(GOT entry) for the `adrp`,
    /// then a 64-bit load of the entry.
    GotPage,
    /// AArch64 GOT-indirect pair: low 12 bits of the GOT entry address
    /// in the load's offset field.
    GotLo12,
    /// PowerPC64 `lis sym@ha`: the high-adjusted half of a 32-bit
    /// absolute address, in the instruction's low halfword.
    PpcAddrHi,
    /// PowerPC64 `addi sym@l`: the low half of a 32-bit absolute
    /// address, in the instruction's low halfword.
    PpcAddrLo,
    /// AArch64 `adrp` page-of-GOT-TPOFF-entry field
    /// (`R_AARCH64_TLSIE_ADR_GOTTPREL_PAGE21`).
    TlsIePage,
    /// AArch64 `ldr` low-12 of a GOT-TPOFF entry
    /// (`R_AARCH64_TLSIE_LD64_GOTTPREL_LO12_NC`).
    TlsIeLo12,
    /// PowerPC64 `sym@toc@ha`: high-adjusted half of `S+A-TOC`, in
    /// the instruction's low halfword (inline-asm fragments).
    PpcTocHa,
    /// PowerPC64 `sym@toc@l`: low half of `S+A-TOC`.
    PpcTocLo,
    /// PowerPC64 `sym@toc@l` in a DS-form instruction (`R_PPC64_TOC16_LO_DS`).
    PpcTocLoDs,
    /// PowerPC64 `sym@toc`: unaudjusted low half of `S+A-TOC`.
    PpcToc,
    /// PowerPC64 `sym@got@ha`: high-adjusted half of the GOT entry
    /// offset from TOC (the linker synthesizes the entry).
    PpcGotHa,
    /// PowerPC64 `sym@got@l`: low half of the GOT entry offset.
    PpcGotLo,
    /// PowerPC64 `sym@got@l` in a DS-form instruction.
    PpcGotLoDs,
    /// PowerPC64 `sym@got`: unaudjusted low half of the GOT entry offset.
    PpcGot,
    /// PowerPC64 `sym@got` in a DS-form instruction.
    PpcGotDs,
    /// RISC-V `auipc rd, %pcrel_hi(sym)`: ((S+A)-P) hi20 field.
    RvPcrelHi20,
    /// RISC-V `%pcrel_lo` 12-bit field of the addi/ld paired with the
    /// auipc at `field - 4` (the object layer rewrites the target to
    /// the text section with that addend so the linker pairs them).
    RvPcrelLo12I,
    /// RISC-V GOT entry hi20 (`auipc rd, %got_hi20(sym)`).
    RvGotHi20,
    /// RISC-V initial-exec TLS GOT hi20.
    RvTlsGotHi20,
    /// RISC-V `auipc`+`jalr` call pair (`R_RISCV_CALL_PLT`, 8 bytes).
    RvCallPlt,
    /// RISC-V `jal` imm21 field (`R_RISCV_JAL`).
    RvJal,
    /// RISC-V conditional branch imm13 field (`R_RISCV_BRANCH`).
    RvBranch,
    /// RISC-V `lui` hi20 of an absolute address (`R_RISCV_HI20`).
    RvHi20,
    /// RISC-V low-12 of an absolute address in an I-type (`R_RISCV_LO12_I`).
    RvLo12I,
    /// RISC-V low-12 of an absolute address in an S-type (`R_RISCV_LO12_S`).
    RvLo12S,
    /// RISC-V compressed branch field (`R_RISCV_RVC_BRANCH`, 2 bytes).
    RvRvcBranch,
    /// RISC-V compressed jump field (`R_RISCV_RVC_JUMP`, 2 bytes).
    RvRvcJal,
    /// RISC-V 32-bit PC-relative data field (`R_RISCV_32_PCREL`).
    Rv32Pcrel,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct SymOperand {
    pub target: SymTarget,
    pub reloc: RelocKind,
    pub addend: i64,
}

#[derive(Clone, PartialEq, Debug)]
pub struct MemOperand {
    /// `None` base means RIP-relative on x86-64 and PC-relative base on
    /// other ISAs; `sym` then names the referenced symbol.
    pub base: Option<Reg>,
    pub index: Option<Reg>,
    /// log2 of the stride; an index with scale 0 is meaningless and
    /// unused.
    pub scale: u8,
    pub disp: i64,
    pub sym: Option<SymOperand>,
}

/// A value produced by a pure address computation (`base + disp`,
/// optionally with a scaled index). The peephole pass folds these into
/// their memory consumers so `p->field` loads and stores address the
/// field directly.
#[derive(Clone, Copy, Debug)]
pub struct AddrExpr {
    pub dst: VReg,
    pub base: Reg,
    pub index: Option<Reg>,
    pub scale: u8,
    pub disp: i64,
}

#[derive(Clone, PartialEq, Debug)]
pub enum Operand {
    Reg(Reg),
    Imm(i64),
    FrameIndex(u32),
    Mem(MemOperand),
    Sym(SymOperand),
    /// A virtual register pinned to a physical register for this
    /// instruction (call arguments/results): the allocator inserts the
    /// moves, resolving overlaps between fixed targets.
    FixedReg(Reg, PReg),
}

impl Operand {
    pub fn reg(self) -> Option<Reg> {
        match self {
            Operand::Reg(r) => Some(r),
            _ => None,
        }
    }

    pub fn imm(self) -> Option<i64> {
        match self {
            Operand::Imm(i) => Some(i),
            _ => None,
        }
    }

    /// The virtual register of a register-ish operand.
    pub fn vreg(self) -> Option<VReg> {
        match self {
            Operand::Reg(Reg::V(v)) | Operand::FixedReg(Reg::V(v), _) => Some(v),
            _ => None,
        }
    }
}

/// Control-flow payload of a block-ending instruction. Operands carry
/// the condition/inputs the encoding needs; this carries where control
/// goes and the per-edge arguments (vregs of the successor's block
/// params).
#[derive(Clone, Debug)]
pub struct BranchInfo {
    pub targets: SmallVec<[BlockId; 2]>,
    pub args: Vec<SmallVec<[VReg; 4]>>,
}

#[derive(Clone, Debug)]
pub struct MInst {
    pub op: OpId,
    pub width: Width,
    pub ops: SmallVec<[Operand; 4]>,
    /// For call instructions: the ABI register of each register-class
    /// argument, in operand order. The argument moves themselves are
    /// inserted post-RA (see `ra::allocate`).
    pub call_args: Option<SmallVec<[PReg; 8]>>,
    /// For [`OpId::ASM`]: the template and its operand protocol.
    pub asm: Option<Box<AsmBlob>>,
    /// For a target's indirect jump-table terminator: the block each
    /// table entry selects. Byte offsets are relative to the table
    /// base, which sits in the instruction's own encoding.
    pub jump_table: Option<Box<JumpTable>>,
    /// The block that physically follows this one, when the branch may
    /// fall through to it. Encoders drop the edge's explicit jump.
    pub fallthrough: Option<BlockId>,
    pub branch: Option<BranchInfo>,
    /// Unwind-entry block for this call: a forwarding block that jumps
    /// to the landing pad (possibly shared). The object layer records
    /// the call's return address and this block's address in the
    /// function's LSDA; the unwinder enters the block directly, not
    /// through a branch instruction.
    pub eh_unwind: Option<BlockId>,
    /// Source position of the MIR instruction this came from. Clone and
    /// ordinary register moves carry it along; prologue/epilogue and
    /// allocator-inserted moves leave it empty.
    pub loc: Option<Location>,
}

/// One inline-asm operand slot, in GCC numbering order (`%0`, `%1`, ...).
/// RA operands for the slot live in `MInst.ops` at the same index for
/// Reg/Mem/Sel slots (Imm slots carry no RA operand).
#[derive(Clone, Debug)]
pub struct AsmSlot {
    pub kind: AsmSlotKind,
    pub width: Width,
    /// Register class of this slot's RA operands (the class a spilled
    /// operand must round-trip through a scratch register of).
    pub class: RegClass,
    /// Reads the operand register before the template (inputs, ties,
    /// `+` outputs).
    pub is_use: bool,
    /// Written by the template (outputs, the goto selector).
    pub is_def: bool,
    /// An output written before the inputs are consumed (`&`); the
    /// allocator must not overlap it with an input register.
    pub early: bool,
    /// A named-constraint pin (`"a"` is rax).
    pub pin: Option<PReg>,
    /// A tied input: no RA operand of its own; it renders the target
    /// slot's register, whose def carries the `Reuse`/`Fixed` tie.
    pub rides: Option<usize>,
    /// The `[name]` spelling, for `%[name]` template references.
    pub name: Option<String>,
}

#[derive(Clone, Debug)]
pub enum AsmSlotKind {
    /// A register operand rendered as the width-named AT&T register
    /// (`%al`, `%ax`, `%eax`, `%rax` per `width`/`modifier`).
    Reg,
    /// A memory operand: the RA operand holds the address; rendered
    /// as `(%reg)`.
    Mem,
    /// An immediate rendered with target syntax (`$N` on x86-64).
    Imm(i64),
    /// A symbolic immediate (`"i" (&global)`): rendered as the symbol
    /// name (+ byte addend), so the assembler's relocation pass ties it
    /// to the module table. GCC calls this a relocatable constant.
    SymImm { sym: String, addend: i64 },
    /// The `asm goto` selector, referenced via `%l[name]` stubs.
    Sel,
}

/// A relocation the assembled asm fragment needs: the glasm symbol
/// name, resolved against the module's tables at selection time.
#[derive(Clone, Debug)]
pub struct AsmSymReloc {
    /// Byte offset within the assembled fragment.
    pub offset: u32,
    pub size: u8,
    pub pcrel: bool,
    pub addend: i64,
    /// `Some((section, offset))`: targets a fragment-local label at
    /// that position; the caller synthesizes a local symbol.
    pub local: Option<(String, i64)>,
    pub sym: String,
}

/// A non-`.text` section an inline-asm block wrote, with its symbol
/// relocations already resolved to module targets.
#[derive(Clone, Debug)]
pub struct AsmSideSection {
    pub name: String,
    pub write: bool,
    pub exec: bool,
    pub nobits: bool,
    pub data: Vec<u8>,
    pub relocs: Vec<(AsmSymReloc, SymOperand)>,
    pub symbols: Vec<AsmSideSymbol>,
}

#[derive(Clone, Debug)]
pub struct AsmSideSymbol {
    pub name: String,
    pub value: i64,
    pub global: bool,
    pub weak: bool,
}

pub struct AsmBlob {
    /// The decoded template (frontend escapes already processed).
    pub template: String,
    pub slots: Vec<AsmSlot>,
    /// Registers the template may clobber beyond its operand defs:
    /// named clobbers plus literal register mentions detected in the
    /// template. Canonical (width-max) pregs.
    pub clobbers: Vec<PReg>,
    /// `asm goto` label names, in selector order.
    pub labels: Vec<String>,
    /// Per-site number substituted for `%=`.
    pub unique: u32,
    pub is_basic: bool,
    pub is_goto: bool,
    /// Symbol relocations the fragment needs, resolved to module
    /// targets (empty when the template references no symbols).
    pub sym_relocs: Vec<(AsmSymReloc, SymOperand)>,
    /// Side sections the fragment's `.pushsection` wrote.
    pub side_sections: Vec<AsmSideSection>,
    /// Symbols the fragment defines in `.text` (inline asm labels).
    pub text_symbols: Vec<AsmSideSymbol>,
    /// The enclosing function's name: fragment-local label relocations
    /// retarget to it (the fragment's text lands inside its body).
    pub func_name: String,
}

impl Clone for AsmBlob {
    fn clone(&self) -> AsmBlob {
        AsmBlob {
            template: self.template.clone(),
            slots: self.slots.clone(),
            clobbers: self.clobbers.clone(),
            labels: self.labels.clone(),
            unique: self.unique,
            is_basic: self.is_basic,
            is_goto: self.is_goto,
            sym_relocs: self.sym_relocs.clone(),
            side_sections: self.side_sections.clone(),
            text_symbols: self.text_symbols.clone(),
            func_name: self.func_name.clone(),
        }
    }
}

impl std::fmt::Debug for AsmBlob {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AsmBlob").field("template", &self.template).field("func", &self.func_name).finish()
    }
}

impl AsmBlob {
    /// How many RA operand entries a slot contributes to `MInst.ops`:
    /// a read-modify-write slot (use+def) has two — the value read
    /// before the template and the output it defines (tied by `Reuse`
    /// or a shared pin); other Reg/Mem/Sel slots have one; Imm and
    /// tied-input slots have none.
    pub fn ops_of(&self, slot: &AsmSlot) -> usize {
        match slot.kind {
            AsmSlotKind::Imm(_) | AsmSlotKind::SymImm { .. } => 0,
            _ if slot.rides.is_some() => 0,
            _ if slot.is_use && slot.is_def => 2,
            _ => 1,
        }
    }
}

#[derive(Clone, Debug)]
pub struct JumpTable {
    pub entries: Vec<BlockId>,
}

impl MInst {
    pub fn new(op: OpId, width: Width, ops: impl Into<SmallVec<[Operand; 4]>>) -> Self {
        MInst {
            op,
            width,
            ops: ops.into(),
            branch: None,
            call_args: None,
            asm: None,
            jump_table: None,
            fallthrough: None,
            eh_unwind: None,
            loc: None,
        }
    }
}

pub type BlockId = u32;

#[derive(Debug, Default)]
pub struct MBlock {
    /// Value edge inputs, in order. Every edge into the block passes the
    /// same count; the register allocator resolves the moves.
    pub params: Vec<VReg>,
    pub insts: Vec<MInst>,
    pub succs: SmallVec<[BlockId; 2]>,
    /// Unwind-only successors: forwarding blocks that lead to landing
    /// pads. They are real CFG edges for liveness — a value used in a
    /// landing pad is live across the call that can transfer there — but
    /// no branch instruction encodes them.
    pub unwind_succs: SmallVec<[BlockId; 2]>,
    /// LSDA action chain for a landing-pad entry block: 1-based type-table
    /// indexes (`0` is a cleanup action), innermost first. Empty for
    /// ordinary blocks and for forwarding blocks that inherit a pad's
    /// chain (the unwind trampoline is the entry the LSDA names).
    pub eh_filters: SmallVec<[u32; 4]>,
}

/// One stack slot of the frame. Allocation-order indices are
/// [`FrameIndex`]s referenced from operands; `offset` (filled by frame
/// layout) is the slot's distance below the frame pointer.
#[derive(Clone, Copy, Debug)]
pub struct Slot {
    pub size: u32,
    pub align: u32,
    pub offset: u32,
}

#[derive(Debug, Default)]
pub struct FrameInfo {
    pub slots: Vec<Slot>,
    /// Filled post-RA: total bytes to subtract from the stack pointer.
    pub frame_size: u32,
    /// Index in `slots` where the allocator's spill slots begin (they
    /// are appended after the user's allocas).
    pub spill_start: u32,
    /// Callee-saved registers the prologue pushes (set by the ABI).
    pub saved_callee: u32,
    /// Bytes the callee-saved area occupies below the frame pointer
    /// (including the saved frame-pointer slot), as laid out by the
    /// target's `save_area_bytes`. The encoder's scratch slot sits
    /// directly below it.
    pub saved_callee_bytes: u32,
    /// The same registers in push order, for the unwind CFI. Set by the
    /// target's prologue emission.
    pub saved_regs: Vec<PReg>,
    /// Number of instructions the prologue prepended to the entry block.
    /// The object layer uses it to advance the CFI past each push.
    pub prologue_len: u32,
    /// Bytes the prologue subtracts from the stack pointer beyond the
    /// callee-saved pushes, including alignment padding. Windows SEH
    /// unwind codes describe this as the frame's `ALLOC`.
    pub stack_adjust: u32,
    /// Outgoing argument area (shadow store plus stack-passed arguments)
    /// reserved at the bottom of the frame. Win64 keeps `rsp` fixed
    /// inside the body, so call sites cannot adjust it: the unwind
    /// metadata only describes the prologue.
    pub outgoing_args: u32,
    /// The function needs no prologue or epilogue at all: no slots, no
    /// callee-saved registers, no calls, and no frame-pointer reference.
    pub frameless: bool,
    /// The prologue saves callee-saved registers without establishing
    /// a frame pointer: no slots, no outgoing area, and no
    /// frame-pointer reference anywhere in the body (x86-64 only).
    pub no_frame_pointer: bool,
}

/// A machine function: blocks of instructions with virtual registers.
/// One block per MIR block, in MIR order; branches carry their targets
/// as operands and block params are resolved by the allocator.
#[derive(Debug)]
pub struct MFunction {
    pub name: String,
    pub local: bool,
    pub weak: bool,
    pub blocks: Vec<MBlock>,
    pub frame: FrameInfo,
    /// Total virtual registers allocated for this function.
    pub num_vregs: u32,
    /// Register class of each vreg (parallel to the vreg numbering).
    pub vreg_class: Vec<RegClass>,
    /// MIR values homed in frame slots (allocas and spilled params),
    /// with the frame index selection assigned. Used to resolve debug
    /// variable locations after frame layout.
    pub value_slots: Vec<(glcc_mir::Value, u32)>,
    /// Itanium personality, when the function has landing pads.
    pub personality: Option<glcc_mir::Extern>,
    /// Type table in landing-pad clause order: a `None` entry is a
    /// catch-all slot. Cleanup clauses are not type-table entries.
    pub eh_type_table: Vec<Option<glcc_mir::Global>>,
    /// External data symbols whose address this function materializes.
    /// Windows objects reference them through a local pointer slot: a
    /// DLL import has no link-time address, and COFF has no
    /// pc-relative form for one. Each entry is the local slot's symbol
    /// name plus the external global it points at.
    pub refptrs: Vec<(String, glcc_mir::Global)>,
}
