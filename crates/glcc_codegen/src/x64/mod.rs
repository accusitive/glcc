//! x86-64 target: SysV ABI (Linux ELF), table-driven selection with
//! hooks for the shapes patterns cannot express (calls, control flow,
//! address computation, fusion).

pub mod abi;
pub mod enc;
pub mod regs;
pub mod tables;

mod arith;
#[cfg(feature = "inline-asm")]
mod asm;
mod call;
mod cond;
mod entry;
mod float;
mod mem;
mod select;
mod term;
mod vaarg;
mod vector;

use glcc_mir::Function;

use crate::isa::{EncOut, SelItem, TargetIsa};
use crate::machine::{AddrExpr, MFunction, MInst, OpId, Operand, PReg, Reg, VReg, Width};
use crate::sel::FuncSel;

use tables::{Op, op_id, op_of};

#[cfg(feature = "inline-asm")]
pub use asm::FRAG_LOCAL;

pub struct X64 {
    /// Windows x64 (COFF) rather than SysV (ELF): selects the calling
    /// convention and its register file.
    win64: bool,
}

pub static X64_ISA: X64 = X64 { win64: false };

pub static X64_WIN64_ISA: X64 = X64 { win64: true };

impl TargetIsa for X64 {
    fn name(&self) -> &'static str {
        "x86_64"
    }

    fn reginfo(&self) -> &'static crate::isa::RegInfo {
        if self.win64 { &tables::REGINFO_WIN64 } else { &tables::REGINFO }
    }

    fn opcodes(&self) -> &'static crate::isa::OpcodeTable {
        &tables::OPCODES
    }

    fn patterns(&self) -> &'static crate::sel::PatternTable {
        &tables::PATTERNS
    }

    fn abi(&self) -> &'static dyn crate::isa::AbiImpl {
        if self.win64 { &abi::Win64 } else { &abi::SysV }
    }

    fn const_move_op(&self, value: i64) -> OpId {
        if (-2147483648i64..=2147483647).contains(&value) {
            op_id(Op::MovRI)
        } else {
            op_id(Op::MovRI64)
        }
    }

    fn zero_reg_op(&self) -> Option<OpId> {
        Some(op_id(Op::XorSelf))
    }

    fn store_op(&self) -> OpId {
        op_id(Op::Store)
    }

    fn gpr_to_vec_op(&self) -> OpId {
        op_id(Op::MovqG2X)
    }

    fn lea_op(&self) -> OpId {
        op_id(Op::Lea)
    }

    fn select_custom(&self, sel: &mut FuncSel, mir: &Function, item: SelItem) -> bool {
        match item {
            SelItem::Entry => entry::entry(sel, mir),
            SelItem::Inst(inst) => select::inst_hook(sel, mir, inst),
            SelItem::Term(block) => term::term_hook(sel, mir, block),
        }
    }

    fn block_start(&self, sel: &mut FuncSel, mir: &Function, block: glcc_mir::Block) {
        let data = &mir.blocks[block];
        if data.lpad.is_none() {
            return;
        }
        // The unwinder hands a landing pad (exception_object, selector)
        // in rax/rdx. Move them into the params the block's uses were
        // preassigned to; the pad is not reached through a branch, so
        // these moves are its only definitions.
        for (i, &param) in data.params.iter().enumerate().take(2) {
            let dst = sel.value_vreg(mir, param);
            let src = if i == 0 { regs::RAX } else { regs::RDX };
            sel.emit(MInst::new(
                OpId::MOVE,
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::P(PReg::gpr(src)))],
            ));
        }
    }

    fn addr_expr(&self, inst: &MInst) -> Option<AddrExpr> {
        if inst.op.is_pseudo() {
            return None;
        }
        match op_of(inst.op) {
            Op::Lea => {
                let [Operand::Reg(Reg::V(dst)), Operand::Mem(m)] = &inst.ops[..] else { return None };
                let base = m.base.filter(|_| m.sym.is_none())?;
                Some(AddrExpr {
                    dst: *dst,
                    base,
                    index: m.index,
                    scale: m.scale,
                    disp: m.disp,
                })
            }
            Op::AddI | Op::SubI if inst.width == Width::W64 => {
                let [Operand::Reg(Reg::V(dst)), Operand::Reg(base), Operand::Imm(imm)] = &inst.ops[..] else {
                    return None;
                };
                let disp = if op_of(inst.op) == Op::AddI { *imm } else { -*imm };
                Some(AddrExpr {
                    dst: *dst,
                    base: *base,
                    index: None,
                    scale: 0,
                    disp,
                })
            }
            // `add a, b` is `a + b`: a memory consumer can take `a` as
            // the base and `b` as an index at scale 1, which removes the
            // add and the copy its destructive form forces.
            Op::AddRR if inst.width == Width::W64 => {
                let [Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(a)), Operand::Reg(Reg::V(b))] = &inst.ops[..] else {
                    return None;
                };
                Some(AddrExpr {
                    dst: *dst,
                    base: Reg::V(*a),
                    index: Some(Reg::V(*b)),
                    scale: 0,
                    disp: 0,
                })
            }
            _ => None,
        }
    }

    fn address_add(&self, inst: &MInst) -> Option<(VReg, VReg, VReg)> {
        if inst.op.is_pseudo() || op_of(inst.op) != Op::AddRR || inst.width != Width::W64 {
            return None;
        }
        let [Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(a)), Operand::Reg(Reg::V(b))] = &inst.ops[..] else {
            return None;
        };
        Some((*dst, *a, *b))
    }

    fn scaled_index(&self, inst: &MInst) -> Option<(VReg, VReg, u8)> {
        if inst.op.is_pseudo() || inst.width != Width::W64 {
            return None;
        }
        // `MemOperand::scale` is the ModRM shift count, not the factor.
        let shift = |k: i64| (1..=3).contains(&k).then_some(k as u8);
        match (op_of(inst.op), &inst.ops[..]) {
            (Op::ShlI, [Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src)), Operand::Imm(k)]) => Some((*dst, *src, shift(*k)?)),
            (Op::ImulI, [Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src)), Operand::Imm(k)]) => {
                let shift = match *k {
                    2 => 1,
                    4 => 2,
                    8 => 3,
                    _ => return None,
                };
                Some((*dst, *src, shift))
            }
            _ => None,
        }
    }

    fn is_reg_copy(&self, inst: &MInst) -> bool {
        !inst.op.is_pseudo() && op_of(inst.op) == Op::MovRR
    }

    fn self_test_flags(&self, inst: &MInst) -> Option<crate::machine::Reg> {
        if inst.op.is_pseudo() {
            return None;
        }
        match op_of(inst.op) {
            Op::AndRR | Op::OrRR | Op::XorRR | Op::AndI | Op::OrI | Op::XorI => match inst.ops.first() {
                Some(Operand::Reg(reg)) => Some(*reg),
                _ => None,
            },
            _ => None,
        }
    }

    fn self_test_reg(&self, inst: &MInst) -> Option<crate::machine::Reg> {
        if inst.op.is_pseudo() || op_of(inst.op) != Op::TestRR {
            return None;
        }
        match &inst.ops[..] {
            [Operand::Reg(a), Operand::Reg(b)] if a == b => Some(*a),
            _ => None,
        }
    }

    fn load_op(&self) -> Option<OpId> {
        Some(op_id(Op::Load))
    }

    fn is_load_op(&self, op: OpId) -> bool {
        !op.is_pseudo() && matches!(op_of(op), Op::Load | Op::MovssL | Op::MovsdL | Op::MovupsL)
    }

    fn wide_float_load_op(&self) -> Option<OpId> {
        Some(op_id(Op::MovupsL))
    }

    fn memory_source_slot(&self, inst: &MInst) -> Option<usize> {
        if inst.op.is_pseudo() {
            return None;
        }
        match op_of(inst.op) {
            // `op r/m, imm` (CMP) reads the first operand from memory.
            Op::CmpI => Some(0),
            // `op r, r/m` forms write the register field and read the
            // second operand from the r/m field. The scalar SSE binops
            // share the encoding shape (`Sse reg_slot 0, rm_slot 2`),
            // so a load feeding their right operand folds the same
            // way: `mulsd (%rax), %xmm0` instead of a separate load.
            // The packed (PS/PD, integer vector) forms are excluded:
            // their memory operand must be 16-byte aligned (#GP
            // otherwise), and a computed address cannot prove that
            // here -- the unaligned `movups` load they replace could.
            Op::AddRR | Op::SubRR | Op::AndRR | Op::OrRR | Op::XorRR | Op::ImulRR => Some(2),
            Op::AddSS | Op::AddSD | Op::SubSS | Op::SubSD | Op::MulSS | Op::MulSD | Op::DivSS | Op::DivSD | Op::MinSS | Op::MinSD | Op::MaxSS | Op::MaxSD => Some(2),
            // Unary SSE forms read their only source from the r/m
            // field (`sqrtss (%rax), %xmm0`, `ucomisd (%rax), %xmm0`).
            Op::SqrtSS | Op::SqrtSD | Op::CvtSi2ss | Op::CvtSi2sd | Op::CvtSS2si | Op::CvtSD2si | Op::CvtSS2sd | Op::CvtSD2ss => Some(1),
            Op::UcomisS | Op::UcomisD => Some(1),
            // The extending moves (`movsx`/`movzx`/`movsxd`) read their
            // source from the same r/m field, so a load can fold into
            // them: `movslq (%rax), %rcx`.
            Op::Movzx8 | Op::Movzx16 | Op::Movsx8 | Op::Movsx16 | Op::Movsxd => Some(1),
            Op::CmpRR => Some(1),
            // TEST is commutative: `test r/m, r` reads memory first.
            Op::TestRR => Some(0),
            // Register-destination bit ops read their source from the
            // r/m field (`popcnt (%rax), %ecx`, `bsf (%rax), %ecx`).
            // (BSWAP is register-only and stays unfolded.)
            Op::Bsf | Op::Bsr | Op::Popcnt => Some(1),
            // `imul r, r/m, imm` reads its multiplicand from r/m.
            Op::ImulI => Some(1),
            _ => None,
        }
    }

    fn memory_source_width(&self, inst: &MInst) -> Width {
        if !inst.op.is_pseudo() {
            return match op_of(inst.op) {
                Op::Movzx8 | Op::Movsx8 => Width::W8,
                Op::Movzx16 | Op::Movsx16 => Width::W16,
                Op::Movsxd => Width::W32,
                // Scalar SSE ops carry a dummy W32 width (a W64 would
                // only add a spurious REX.W); the folded load's size
                // follows precision instead.
                Op::AddSS | Op::SubSS | Op::MulSS | Op::DivSS | Op::SqrtSS | Op::UcomisS | Op::CvtSS2si | Op::CvtSS2sd | Op::MinSS | Op::MaxSS => Width::W32,
                Op::AddSD | Op::SubSD | Op::MulSD | Op::DivSD | Op::SqrtSD | Op::UcomisD | Op::CvtSD2si | Op::CvtSD2ss | Op::MinSD | Op::MaxSD => Width::W64,
                _ => inst.width,
            };
        }
        inst.width
    }

    fn is_pure_materialize_op(&self, op: OpId) -> bool {
        !op.is_pseudo() && matches!(op_of(op), Op::MovRI | Op::MovRI64 | Op::Lea)
    }

    fn is_dead_load_op(&self, op: OpId) -> bool {
        !op.is_pseudo() && matches!(op_of(op), Op::Load | Op::MovupsL | Op::MovssL | Op::MovsdL)
    }

    fn fuse_icmp_into_extend(&self) -> bool {
        true
    }

    fn fuse_cmp_load_operand(&self) -> bool {
        true
    }

    fn fuse_store_op(&self) -> bool {
        true
    }

    fn fuse_fabs(&self) -> bool {
        true
    }

    fn fuse_load_into_extend(&self) -> bool {
        true
    }

    fn fuse_fcmp_minmax(&self) -> bool {
        true
    }

    fn fuse_fcmp_branch_pred(&self, pred: glcc_mir::FcmpPred) -> bool {
        matches!(pred, glcc_mir::FcmpPred::Lt | glcc_mir::FcmpPred::Le | glcc_mir::FcmpPred::Gt | glcc_mir::FcmpPred::Ge)
    }

    fn float_pool_load_ops(&self) -> Option<(crate::machine::OpId, crate::machine::OpId)> {
        Some((op_id(Op::MovssL), op_id(Op::MovsdL)))
    }

    /// Generic x86-64 latencies (Skylake/Zen-class): L1 loads ~4,
    /// FP mul ~4, add ~3-4, div/sqrt in the teens, integer div in
    /// the twenties. Only the scheduler's critical-path priorities
    /// consume these; exactness does not matter.
    fn op_latency(&self, op: OpId) -> u8 {
        if op.is_pseudo() {
            return 1;
        }
        match op_of(op) {
            Op::Load | Op::MovssL | Op::MovsdL | Op::MovupsL => 4,
            Op::Movzx8 | Op::Movzx16 | Op::Movsx8 | Op::Movsx16 | Op::Movsxd => 3,
            Op::AddSS | Op::AddSD | Op::AddPS | Op::AddPD | Op::SubSS | Op::SubSD | Op::SubPS | Op::SubPD => 3,
            Op::MulSS | Op::MulSD | Op::MulPS | Op::MulPD => 4,
            Op::DivSS | Op::DivSD | Op::DivPS | Op::DivPD => 12,
            Op::SqrtSS | Op::SqrtSD => 12,
            Op::CvtSi2ss | Op::CvtSi2sd | Op::CvtSS2si | Op::CvtSD2si | Op::CvtSS2sd | Op::CvtSD2ss => 3,
            Op::ImulRR | Op::ImulI | Op::MulQU | Op::MulQS => 3,
            Op::DivQU | Op::DivQS | Op::RemQU | Op::RemQS => 24,
            Op::Bsf | Op::Bsr => 3,
            _ => 1,
        }
    }

    /// GP arithmetic/logic/shift/compare ops write flags; conditional
    /// branches, setcc and cmov read them; `ucomis` writes them.
    /// Everything else (FP arithmetic, moves, loads/stores, packed
    /// SIMD) leaves flags alone.
    fn op_accesses_flags(&self, op: OpId) -> bool {
        if op.is_pseudo() {
            return false;
        }
        matches!(
            op_of(op),
            Op::AddRR
                | Op::SubRR
                | Op::AndRR
                | Op::OrRR
                | Op::XorRR
                | Op::AddI
                | Op::SubI
                | Op::AndI
                | Op::OrI
                | Op::XorI
                | Op::CmpRR
                | Op::CmpI
                | Op::TestRR
                | Op::ImulRR
                | Op::ImulI
                | Op::Neg
                | Op::Not
                | Op::ShlI
                | Op::ShrI
                | Op::SarI
                | Op::RolI
                | Op::ShlCl
                | Op::ShrCl
                | Op::SarCl
                | Op::MulQU
                | Op::MulQS
                | Op::DivQU
                | Op::DivQS
                | Op::RemQU
                | Op::RemQS
                | Op::XorSelf
                | Op::Bsf
                | Op::Bsr
                | Op::Cmpxchg
                | Op::UcomisS
                | Op::UcomisD
                | Op::Jcc
                | Op::Setcc
                | Op::SetccZ
                | Op::Cmov
                // Push/pop adjust rsp (implicit, not in their operand
                // lists), so the scheduler keeps them fixed.
                | Op::Push
                | Op::Pop
        )
    }

    fn is_memory_op(&self, op: OpId) -> bool {
        if op.is_pseudo() {
            return false;
        }
        matches!(
            op_of(op),
            Op::Load
                | Op::Store
                | Op::MovssL
                | Op::MovssS
                | Op::MovsdL
                | Op::MovsdS
                | Op::MovupsL
                | Op::MovupsS
                | Op::Cmpxchg
                | Op::Xchg
                | Op::Push
                | Op::Pop
                | Op::MovGs58
                | Op::MovFs0
        )
    }

    fn rematerialize(&self, inst: &MInst) -> Option<MInst> {
        // A scalar float constant load from the constant pool is a
        // pure function of the link-time layout, like `mov imm`:
        // rematerialize it instead of reloading a spill slot.
        if inst.op == op_id(Op::MovsdL) || inst.op == op_id(Op::MovssL) {
            let [Operand::Reg(Reg::V(_)), src] = &inst.ops[..] else { return None };
            let Operand::Mem(m) = src else { return None };
            if m.base.is_some() || m.index.is_some() || m.sym.is_none() {
                return None;
            }
            let mut out = MInst::new(inst.op, inst.width, smallvec::smallvec![inst.ops[0].clone(), src.clone()]);
            out.loc = inst.loc;
            return Some(out);
        }
        if inst.op != op_id(Op::MovRI) && inst.op != op_id(Op::MovRI64) && inst.op != op_id(Op::Lea) {
            return None;
        }
        let [Operand::Reg(Reg::V(_)), src] = &inst.ops[..] else { return None };
        // A symbol or frame address is a pure function of the link-time
        // layout and the frame pointer. A register base would only be
        // usable if that register still held it at the reload point.
        if inst.op == op_id(Op::Lea) {
            let Operand::Mem(m) = src else { return None };
            if m.index.is_some() || !matches!(m.base, None | Some(Reg::FI(_))) || (m.base.is_none() && m.sym.is_none()) {
                return None;
            }
        }
        let mut out = MInst::new(inst.op, inst.width, smallvec::smallvec![inst.ops[0].clone(), src.clone()]);
        out.loc = inst.loc;
        Some(out)
    }

    fn encode_inst(&self, f: &MFunction, inst: &crate::machine::MInst, out: &mut EncOut) {
        enc::encode(f, inst, out);
    }

    fn reloc(&self, kind: crate::machine::RelocKind) -> (u32, bool, u8) {
        use crate::machine::RelocKind as K;
        if self.win64 {
            // PE `IMAGE_REL_AMD64_*`: COFF has no sign-extended absolute
            // form, so `Abs32S` shares `ADDR32` (the backend never
            // addresses above 2 GB).
            return match kind {
                K::PcRel32 | K::Plt32 => (object::pe::IMAGE_REL_AMD64_REL32.0.into(), true, 4),
                K::Abs64 => (object::pe::IMAGE_REL_AMD64_ADDR64.0.into(), false, 8),
                K::Abs32 | K::Abs32S => (object::pe::IMAGE_REL_AMD64_ADDR32.0.into(), false, 4),
                K::Abs32NB => (object::pe::IMAGE_REL_AMD64_ADDR32NB.0.into(), false, 4),
                K::SecRel32 => (object::pe::IMAGE_REL_AMD64_SECREL.0.into(), false, 4),
                _ => panic!("glcc native backend: x86-64 cannot emit {kind:?} relocation fields"),
            };
        }
        match kind {
            K::PcRel32 => (object::elf::R_X86_64_PC32.0, true, 4),
            K::Plt32 => (object::elf::R_X86_64_PLT32.0, true, 4),
            K::GotTpOff => (object::elf::R_X86_64_GOTTPOFF.0, true, 4),
            K::GotPcRel => (object::elf::R_X86_64_GOTPCREL.0, true, 4),
            K::Abs64 => (object::elf::R_X86_64_64.0, false, 8),
            K::Abs32 => (object::elf::R_X86_64_32.0, false, 4),
            K::Abs32S => (object::elf::R_X86_64_32S.0, false, 4),
            _ => panic!("glcc native backend: x86-64 cannot emit {kind:?} relocation fields"),
        }
    }

    fn data_relocs(&self) -> (u32, u32) {
        if self.win64 {
            (object::pe::IMAGE_REL_AMD64_ADDR64.0.into(), object::pe::IMAGE_REL_AMD64_ADDR32.0.into())
        } else {
            (object::elf::R_X86_64_64.0, object::elf::R_X86_64_32.0)
        }
    }

    fn coff(&self) -> bool {
        self.win64
    }

    fn asm_arch(&self) -> glasm::Arch {
        glasm::Arch::X86_64
    }
}
