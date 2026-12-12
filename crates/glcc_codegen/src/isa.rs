//! Target description: the tables every target fills in and the trait
//! the framework drives. Everything that varies between ISAs lives in
//! data here where possible; code lives behind small trait methods only
//! where data cannot express it.

use crate::machine::{MFunction, MInst, OpId, PReg, RegClass, Width};

/// Static description of every physical register the target names.
/// The position in `pregs` is the allocator's preg index; `hw` carries
/// the hardware encoding number.
pub struct RegInfo {
    pub pregs: Vec<PRegInfo>,
    /// Allocatable registers by class, most-preferred first. Feeds the
    /// allocator's `MachineEnv`.
    pub preferred: [Vec<PReg>; 3],
    pub non_preferred: [Vec<PReg>; 3],
    /// Dedicated scratch per class, excluded from the allocatable sets
    /// (regalloc2 uses it to resolve cyclic moves).
    pub scratch: [Option<PReg>; 3],
    pub stack_ptr: PReg,
    pub frame_ptr: PReg,
}

pub struct PRegInfo {
    pub preg: PReg,
    pub name: &'static str,
    pub allocatable: bool,
    pub callee_saved: bool,
}

impl RegInfo {
    pub fn preg_index(&self, preg: PReg) -> usize {
        self.pregs.iter().position(|p| p.preg == preg).expect("preg in RegInfo")
    }

    pub fn info(&self, preg: PReg) -> &PRegInfo {
        &self.pregs[self.preg_index(preg)]
    }
}

/// One operand slot of a machine instruction: what the framework (the
/// allocator, the scheduler, the printer) needs to know about it.
/// `def` operands come first in `slots`; encoders index into the
/// instruction's operand list positionally.
#[derive(Clone, Copy, Debug)]
pub struct SlotSpec {
    pub kind: SlotKind,
    pub def: bool,
    pub constraint: Constraint,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SlotKind {
    Reg(RegClass),
    Imm,
    /// A memory reference (`MemOperand`) used in place of a register.
    Mem,
    FrameIndex,
    Sym,
}

#[derive(Clone, Copy, Debug)]
pub enum Constraint {
    Any,
    /// Must be a register.
    Reg,
    Fixed(PReg),
    /// Def only: must share a register with the use in slot `n` of the
    /// same instruction (x86 two-operand forms).
    Reuse(u8),
    /// Immediate must fit in the inclusive range; encoders may pick a
    /// shorter form within it.
    ImmRange(i64, i64),
}

/// Per-opcode facts beyond the operand slots.
#[derive(Clone, Copy, Default)]
pub struct OpFlags {
    /// Three-operand in the IR but two-operand in the encoding: slot 0
    /// (the def) carries a `Constraint::Reuse` pointing at slot 1.
    pub two_addr: bool,
    /// Ends its block and must be the last instruction (branches,
    /// returns). The allocator treats branch operands specially.
    pub branch: bool,
    /// Clobbers all caller-saved registers (`clobbers` lists them).
    pub call: bool,
    pub clobbers: &'static [PReg],
}

/// The target's opcode table. Index = `OpId.0`; target opcodes occupy
/// the range above the framework's reserved pseudo range.
pub struct OpcodeTable {
    pub ops: Vec<OpSpec>,
}

pub struct OpSpec {
    pub name: &'static str,
    pub slots: Vec<SlotSpec>,
    pub flags: OpFlags,
}

impl OpcodeTable {
    pub fn spec(&self, op: OpId) -> &OpSpec {
        &self.ops[op.0 as usize]
    }
}

/// Encoding output: bytes for one instruction plus pending relocation
/// fields and intra-function branch references. Offsets are relative to
/// the start of the instruction; the object layer turns requests into
/// direct patches (targets within this object) or ELF relocations.
pub struct EncOut {
    pub bytes: Vec<u8>,
    pub relocs: Vec<RelocReq>,
    /// (byte offset of the rel32 field, target block) for branches.
    pub block_refs: Vec<(u32, BlockId)>,
    /// For an instruction that carries a jump table in its own bytes:
    /// the table's byte offset and the (offset, target block) of each
    /// 32-bit entry, which the object layer patches relative to the
    /// table base.
    pub table_base: Option<u32>,
    pub table_refs: Vec<(u32, BlockId)>,
    /// Non-`.text` sections the instruction's inline-asm fragment
    /// wrote, relocations resolved against the module tables.
    pub sides: Vec<crate::machine::AsmSideSection>,
    /// Symbols the inline-asm fragment defines in its text.
    pub text_symbols: Vec<crate::machine::AsmSideSymbol>,
}

impl EncOut {
    pub fn new() -> Self {
        EncOut {
            bytes: Vec::new(),
            relocs: Vec::new(),
            block_refs: Vec::new(),
            table_base: None,
            table_refs: Vec::new(),
            sides: Vec::new(),
            text_symbols: Vec::new(),
        }
    }
}

impl Default for EncOut {
    fn default() -> Self {
        Self::new()
    }
}

/// A field that needs a symbol address at link time (or at emission
/// time, for intra-object targets).
#[derive(Clone, Debug)]
pub struct RelocReq {
    /// Byte offset of the field within the instruction (for inline
    /// asm blobs, within the whole fragment).
    pub at: u32,
    pub size: u8,
    pub pcrel: bool,
    /// Link-time addend of the relocation (`-4` for a rel32 field, so
    /// the resolved value measures from the field's end).
    pub addend: i64,
    /// Inline-asm fragment-local target `(section, offset)`, if any.
    pub local: Option<(String, i64)>,
    pub sym: crate::machine::SymOperand,
}

pub type BlockId = u32;

/// Items the target's `select_custom` hook can be asked to lower.
pub enum SelItem {
    Inst(glcc_mir::Inst),
    /// The block's terminator.
    Term(glcc_mir::Block),
    /// Function entry: lay out ABI parameters.
    Entry,
}

/// One target. The framework runs the pipeline through this trait; a
/// new backend (including a stack machine or VM) implements exactly
/// these methods.
pub trait TargetIsa: Sync {
    fn name(&self) -> &'static str;
    fn reginfo(&self) -> &'static RegInfo;
    fn opcodes(&self) -> &'static OpcodeTable;
    /// Ordered first-match-wins selection patterns for single
    /// MIR instructions.
    fn patterns(&self) -> &'static crate::sel::PatternTable;
    fn abi(&self) -> &'static dyn AbiImpl;

    /// Minimum function alignment the object writer may pad to at
    /// size optimization levels. Fixed-width ISAs need their
    /// instruction size here (4); x86-64 packs to 1.
    fn min_func_align(&self) -> u64 {
        1
    }

    /// Escape hatch for shapes the pattern table cannot express
    /// (calls, control flow, complex address computation). Returns
    /// false to let the pattern table try.
    fn select_custom(&self, sel: &mut crate::sel::FuncSel, mir: &glcc_mir::Function, item: SelItem) -> bool;

    /// Called before selecting a block's instructions. Landing pads use
    /// it to move the unwinder's payload registers into the params the
    /// block's uses were preassigned to.
    fn block_start(&self, _sel: &mut crate::sel::FuncSel, _mir: &glcc_mir::Function, _block: glcc_mir::Block) {}

    /// Opcode that materializes an integer immediate into a register.
    /// The framework's constant handling emits through it; `value`
    /// lets targets pick a narrower form when possible.
    fn const_move_op(&self, value: i64) -> OpId;

    /// Opcode that zeroes a register in place, given only its
    /// destination slot (x86-64 `xor r, r`). Selecting it over
    /// [`Self::const_move_op`] for a zero constant saves the immediate
    /// bytes; targets without a shorter zeroing form return `None`.
    fn zero_reg_op(&self) -> Option<OpId> {
        None
    }

    /// Opcode that stores a register into memory. The framework uses it
    /// to initialize the frame slot behind an aggregate constant.
    fn store_op(&self) -> OpId;

    /// Move a GPR's low bits into a vector register (x86-64 `movq`):
    /// float constants materialize their bit pattern in a GPR first,
    /// since SSE has no immediate form.
    fn gpr_to_vec_op(&self) -> OpId;

    /// Opcode that computes an address into a register from a memory
    /// operand (x86-64: `lea`).
    fn lea_op(&self) -> OpId;

    /// Opcode that reads a value from memory (x86-64: `load`).
    fn load_op(&self) -> Option<OpId> {
        None
    }

    /// Whether `op` is a plain load of a value into a register, the
    /// shape the load-fold peephole recognizes. Targets whose loads
    /// split by class (x86-64 GP `load` vs SSE `movss`/`movsd`/
    /// `movups`) override to name them all.
    fn is_load_op(&self, op: OpId) -> bool {
        self.load_op() == Some(op)
    }

    /// Opcode that loads a 16-byte F80/F128 value from memory into a
    /// vector register (x86-64: `movups`). Wide-float constants have no
    /// immediate form, so the framework fills a frame image and reads it
    /// back through this. Targets without wide-float support leave it
    /// `None` and reject the constant.
    fn wide_float_load_op(&self) -> Option<OpId> {
        None
    }

    /// Operand index that this instruction's encoding reads directly
    /// from an `r/m` field, when it is a use and may hold a `Mem`
    /// operand in place of a register. The load-fold peephole rewrites
    /// a load's single consumer through this slot, so `load; add`
    /// becomes one `add mem, reg`.
    fn memory_source_slot(&self, _inst: &crate::machine::MInst) -> Option<usize> {
        None
    }

    /// Width of the memory read when [`memory_source_slot`] folds a
    /// load into `inst`. Extending moves read a narrower source than
    /// their destination, so they override this; everything else reads
    /// at the instruction's own width.
    fn memory_source_width(&self, inst: &MInst) -> Width {
        inst.width
    }

    /// A machine instruction that recomputes `inst`'s result from
    /// constants, symbols, or the frame alone — never from a register
    /// whose value may have been clobbered. The allocator may re-emit
    /// it at a spill reload instead of loading the value back.
    fn rematerialize(&self, _inst: &MInst) -> Option<MInst> {
        None
    }

    /// Whether `op` materializes a register from constants, symbols,
    /// or the frame alone (mov-immediate, lea): pure and
    /// flag-neutral, with a single register destination. The
    /// post-RA dead-move pass removes these when their destination
    /// is dead, alongside plain copies and spill reloads.
    fn is_pure_materialize_op(&self, _op: OpId) -> bool {
        false
    }

    /// Whether `op` is a plain load (no side effects beyond the
    /// destination register): the post-RA dead-move pass may drop
    /// it when its destination is dead, e.g. a load folded into a
    /// consumer's memory operand at selection time.
    fn is_dead_load_op(&self, _op: OpId) -> bool {
        false
    }

    /// Whether an `icmp` whose only use extends its boolean result
    /// (`zext`/`sext`) may be fused into that extension, skipping the
    /// standalone `setcc` definition. Targets whose extension hook
    /// re-emits the compare into a zeroed destination opt in.
    fn fuse_icmp_into_extend(&self) -> bool {
        false
    }

    /// Whether a load feeding the left operand of a register
    /// compare may be fused into the compare's memory operand
    /// (the load's definition is then skipped). Targets whose
    /// compare hook emits the memory form opt in.
    fn fuse_cmp_load_operand(&self) -> bool {
        false
    }

    /// Whether a load whose only use extends it (`zext`/`sext`) may
    /// be fused into the extension (the load's definition is then
    /// skipped and the extension hook re-emits it, widened).
    fn fuse_load_into_extend(&self) -> bool {
        false
    }

    /// Whether `store addr, binop(load addr, other)` may collapse
    /// into one read-modify-write instruction on memory (the load
    /// and binop definitions are then skipped, and the store hook
    /// re-emits the fused shape).
    fn fuse_store_op(&self) -> bool {
        false
    }

    /// Whether the `fabs` bitcast chain (bitcast, and with the sign
    /// mask, xor, bitcast back) may collapse into one masked AND
    /// (the integer chain's definitions are then skipped).
    fn fuse_fabs(&self) -> bool {
        false
    }

    /// Whether an `fcmp` feeding a min/max-shaped float `select`
    /// may be fused into the select (its definition is skipped).
    fn fuse_fcmp_minmax(&self) -> bool {
        false
    }

    /// Whether an `fcmp` with this predicate feeding only
    /// branches/selects may be fused into its consumer (re-emitted
    /// there as one compare whose flags a single condition code
    /// reads). Only predicates with a single-code reading qualify.
    fn fuse_fcmp_branch_pred(&self, _pred: glcc_mir::FcmpPred) -> bool {
        false
    }

    /// Soft-float variadic ABI (`-mabi=lp64` on AArch64): variadic
    /// floating-point arguments pass in GP registers and there is
    /// no FP register save area.
    fn soft_float_variadic(&self) -> bool {
        false
    }

    /// Whether a `neg`/`add-one` feeding only a conditional select
    /// against its operand may be fused into the select (one
    /// conditional-negate/increment instruction).
    fn fuse_neg_add_select(&self) -> bool {
        false
    }

    /// Load ops for pool-resident float constants (F32, F64):
    /// materializing a float constant becomes one pool load
    /// instead of an immediate move plus a GPR-to-vector copy.
    fn float_pool_load_ops(&self) -> Option<(OpId, OpId)> {
        None
    }

    /// The address expression an instruction computes, when it is a
    /// pure `base + disp (+ scaled index)` form that a memory consumer
    /// can absorb. `None` for everything else.
    fn addr_expr(&self, _inst: &crate::machine::MInst) -> Option<crate::machine::AddrExpr> {
        None
    }

    /// Operands of a register-register address add (`dst = lhs + rhs`),
    /// for the peephole that turns `lhs + (rhs << k)` into one `lea`
    /// with a scaled index. `None` when the target has no such form.
    fn address_add(&self, _inst: &crate::machine::MInst) -> Option<(crate::machine::VReg, crate::machine::VReg, crate::machine::VReg)> {
        None
    }

    /// `(destination, source, scale)` when `inst` computes `source *
    /// scale` for a scale a memory index can encode (`x << k` or
    /// `x * 2^k`). `None` otherwise.
    fn scaled_index(&self, _inst: &crate::machine::MInst) -> Option<(crate::machine::VReg, crate::machine::VReg, u8)> {
        None
    }

    /// Whether `inst` is a plain register-to-register copy whose
    /// operands the allocator ties to one register, so a copy between
    /// the same pair encodes as a no-op the peephole may delete.
    fn is_reg_copy(&self, _inst: &crate::machine::MInst) -> bool {
        false
    }

    /// The destination register of an instruction whose flags are
    /// exactly those `test dst, dst` would set (bitwise AND/OR/XOR:
    /// ZF/SF from the result, CF/OF cleared). A following self-test of
    /// the same register is then redundant.
    fn self_test_flags(&self, _inst: &crate::machine::MInst) -> Option<crate::machine::Reg> {
        None
    }

    /// The register a `test r, r` instruction tests, when both operands
    /// are the same register.
    fn self_test_reg(&self, _inst: &crate::machine::MInst) -> Option<crate::machine::Reg> {
        None
    }

    /// Encode one post-RA instruction. `preds`/context come from the
    /// object layer: block label offsets are resolved there.
    fn encode_inst(&self, f: &MFunction, inst: &crate::machine::MInst, out: &mut EncOut);

    /// Patch an intra-function branch/call field after the block
    /// offsets are known. `delta` is `target_off - field_off - 4`: the
    /// value a rel32 field at `at` measures from its own end (targets
    /// recording a whole-instruction field — aarch64 imm26 — divide by
    /// 4 and shift into place).
    fn patch_branch_field(&self, text: &mut [u8], at: u32, delta: i64) {
        let at = at as usize;
        text[at..at + 4].copy_from_slice(&(delta as i32).to_le_bytes());
    }

    /// Relocation parameters for a symbol field of `kind` in this
    /// target's object format: (type, pcrel, field size in bytes). The
    /// type is an ELF `r_type` for ELF and a PE `IMAGE_REL_*` value for
    /// COFF.
    fn reloc(&self, kind: crate::machine::RelocKind) -> (u32, bool, u8);

    /// Relocation types for data images: (64-bit pointer, 32-bit
    /// pointer), in this target's object format.
    fn data_relocs(&self) -> (u32, u32);

    /// Whether this target emits a COFF (Windows) object rather than
    /// ELF. The object layer selects its writer and metadata layout
    /// (.ctors/.pdata/.xdata vs .init_array/.eh_frame) from this.
    fn coff(&self) -> bool {
        false
    }

    /// The glasm backend that writes this target's object.
    fn asm_arch(&self) -> glasm::Arch;

    /// Byte order for instruction words and data images.
    fn big_endian(&self) -> bool {
        false
    }

    /// Whether callable symbols are ELFv1 function descriptors (big-
    /// endian PowerPC64) rather than code addresses.
    fn function_descriptors(&self) -> bool {
        false
    }

    /// Descriptor entry size in bytes when `function_descriptors`
    /// holds (24 for Linux ELFv1, 8 for PS3's two-word descriptor).
    fn descriptor_bytes(&self) -> u32 {
        24
    }

    /// PlayStation 3 (CellOS Lv-2) flavor of this ISA. Only the
    /// PowerPC64 backend has one today; ppc64 selection code branches
    /// on it for ILP32 slot placement and descriptor handling.
    fn ps3(&self) -> bool {
        false
    }

    /// Xbox 360 (Xenon) flavor of this ISA: the PowerPC64 backend's
    /// MSVC-ABI flavor (COFF objects, 16-byte linkage area, plain
    /// code-address function pointers, hardware division).
    fn xenon(&self) -> bool {
        false
    }

    /// Companion relocation type a `kind` field needs in COFF PPCBE
    /// (the REFHI/REFLO `PAIR` markers), or `None` when the object
    /// format needs no companion.
    fn pair_reloc(&self, _kind: crate::machine::RelocKind) -> Option<u32> {
        None
    }

    /// Pointer width in bytes for data images (4 on the ILP32
    /// console flavors, 8 elsewhere).
    fn pointer_bytes(&self) -> u8 {
        8
    }

    /// Extra bytes the frame layout must reserve above the ordinary
    /// slots, for target-private scratch storage (not callee saves).
    fn extra_frame_bytes(&self) -> u32 {
        0
    }

    /// Register class holding `Ty::Vector` values (the `Vec` class
    /// almost everywhere; PPC64 splits its VMX file out as `Vmx`).
    fn vector_class(&self) -> RegClass {
        RegClass::Vec
    }

    /// Bytes of callee-saved storage the prologue lays out below the
    /// frame pointer, beyond the saved frame-pointer slot itself.
    /// The default is 8 bytes per saved register.
    fn save_area_bytes(&self, _f: &MFunction, saved_callee: u32) -> u32 {
        8 * saved_callee
    }

    /// Whether this ISA runs register allocation. Stack machines and
    /// VMs return false: their ISel output is already final.
    fn needs_ra(&self) -> bool {
        true
    }

    /// Cycles until `op`'s result is usable by a dependent
    /// instruction (the scheduler's latency model). Default 1.
    fn op_latency(&self, _op: OpId) -> u8 {
        1
    }

    /// Whether `op` reads or writes machine state beyond its listed
    /// register operands that scheduling must not reorder across:
    /// the flags register (a flag consumer must not drift from its
    /// setter), implicit register writes (push/pop adjust rsp,
    /// unlisted in their operands), and the like. The default is
    /// conservative — everything barriers, nothing moves — for
    /// targets that have not classified their opcodes.
    fn op_accesses_flags(&self, _op: OpId) -> bool {
        true
    }

    /// Whether `op` accesses memory (load or store). The scheduler
    /// keeps memory operations in relative order. `lea`-shaped ops
    /// with a memory *operand* do not count: they never touch memory.
    fn is_memory_op(&self, _op: OpId) -> bool {
        false
    }
}

/// Calling convention: how a MIR signature maps onto registers, stack
/// and frame layout. Split out of [`TargetIsa`] so calling conventions
/// (SysV vs Win64) can vary within one ISA later.
pub trait AbiImpl: Sync {
    /// Where the return value goes. Memory means the caller passes a
    /// hidden out-pointer in the first argument register.
    fn ret_loc(&self, ty: &glcc_mir::Ty) -> RetLoc;
    /// Where a parameter of type `ty` goes, given how many integer-
    /// and floating-point-class argument registers earlier parameters
    /// already consumed (SysV tracks the two budgets independently).
    fn param_loc(&self, gp_used: usize, fp_used: usize, ty: &glcc_mir::Ty) -> ParamLoc;
    /// Registers the calling convention gives the callee (integer
    /// class, in argument order).
    fn arg_regs(&self) -> &'static [PReg];
    /// Floating-point argument registers, in argument order.
    fn vec_arg_regs(&self) -> &'static [PReg];
    fn ret_reg(&self) -> PReg;
    /// Return register for a `Vmx`-class (128-bit vector) result.
    /// Defaults to the float/vector return register; PPC64 overrides
    /// it (v2, while scalar floats return in f1).
    fn vmx_ret_reg(&self) -> PReg {
        self.vec_ret_reg()
    }
    /// Floating-point return register.
    fn vec_ret_reg(&self) -> PReg;
    /// Registers a call may destroy (caller-saved, all classes).
    fn caller_saved(&self) -> &'static [PReg];

    /// Insert the function prologue into the entry block (post-RA:
    /// physical registers and the final frame size are known).
    fn emit_prologue(&self, f: &mut crate::machine::MFunction);
    /// Insert an epilogue before every return instruction.
    fn insert_epilogues(&self, f: &mut crate::machine::MFunction);

    /// Whether this convention lets a function with no frame contents
    /// skip the prologue and epilogue entirely (see `frame::expand`).
    fn frameless_leaf(&self) -> bool {
        false
    }

    /// Bytes of outgoing argument space the caller reserves below `rsp`
    /// before a call, ahead of any stack-passed arguments. Win64's
    /// 32-byte shadow store; zero on SysV.
    fn shadow_space(&self) -> i64 {
        0
    }

    /// Register that carries a memory-class return's hidden out-pointer.
    fn sret_reg(&self) -> PReg {
        self.arg_regs()[0]
    }

    /// Offset from the frame pointer of the first stack-passed argument
    /// inside a callee: the return address, plus any shadow space the
    /// caller reserved.
    fn incoming_stack_base(&self) -> i64 {
        16
    }

    /// Whether a variadic definition spills the argument registers into
    /// a windowed save area that `va_start` walks (SysV). Win64 instead
    /// points `va_list` straight at the caller's argument area.
    fn va_register_save_area(&self) -> bool {
        true
    }

    /// Whether a by-value aggregate of this type travels as a pointer to
    /// a caller-made copy rather than as its own bits. Win64 passes
    /// aggregates wider than one eightbyte this way; they still consume
    /// a single argument position.
    fn aggregate_by_ref(&self, _ty: &glcc_mir::Ty) -> bool {
        false
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RetLoc {
    Void,
    Reg(PReg),
    /// Small by-value aggregate returned in up to four piece registers
    /// (x86-64 rax/rdx or xmm0/xmm1; AAPCS64 HFAs up to four V regs).
    Regs([PReg; 8], u8),
    /// Returned through a hidden pointer; the pointer comes back in the
    /// first argument register.
    Memory,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamLoc {
    Reg(PReg),
    /// By-value aggregate pieces in argument order (class per piece
    /// from the classification; up to four — AAPCS64 HFA upper bound).
    Regs([PReg; 8], u8),
    Stack,
}
