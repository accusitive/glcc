//! aarch64 target: AAPCS64 (Linux ELF), fully hook-driven selection.
//! Design notes relative to the x86-64 backend:
//!
//! * Small integers live in the low bits of 32-bit registers with
//!   garbage upper halves (matching x86-64's narrow-op invariant). But
//!   AArch64 has no sub-32-bit compare/divide, so every consumer that
//!   interprets bits beyond the narrow width canonicalizes its inputs
//!   first: signed ops (sdiv/srem/asr, signed compares) sign-extend,
//!   unsigned and equality ops zero-extend.
//! * Three-operand ALU means no `Reuse` constraints: csel/cset define
//!   fresh registers instead of x86's cmov-over-the-false-path dance.
//! * Conditional branches encode as `b.!cond skip; b target; skip:`,
//!   keeping every branch field a patchable imm26.
//! * Composites over 16 bytes cross calls by reference: the call hook
//!   copies the bytes into a stack temporary and passes its address.
//! * `long double` is F128 here; its arithmetic and conversions ride
//!   the vendored `__glcc_*tf*` soft-float helpers in q registers.

pub mod abi;
pub mod enc;
pub mod regs;
pub mod tables;

mod arith;
mod asm;
mod call;
mod cond;
mod entry;
mod float;
mod helpers;
mod mem;
mod select;
mod term;
mod vaarg;

use glcc_mir::Function;

use crate::isa::{EncOut, SelItem, TargetIsa};
use crate::machine::{AddrExpr, MFunction, MInst, OpId, Operand, Reg, Width};
use crate::sel::FuncSel;

use tables::{Op, op_id, op_of};

pub struct A64 {
    soft_float_variadic: bool,
}

pub static A64_ISA: A64 = A64 { soft_float_variadic: false };
pub static A64_SOFT_ISA: A64 = A64 { soft_float_variadic: true };

impl TargetIsa for A64 {
    fn name(&self) -> &'static str {
        "aarch64"
    }

    fn min_func_align(&self) -> u64 {
        4
    }

    fn reginfo(&self) -> &'static crate::isa::RegInfo {
        &tables::REGINFO
    }

    fn opcodes(&self) -> &'static crate::isa::OpcodeTable {
        &tables::OPCODES
    }

    fn patterns(&self) -> &'static crate::sel::PatternTable {
        &tables::PATTERNS
    }

    fn abi(&self) -> &'static dyn crate::isa::AbiImpl {
        &abi::Aapcs64
    }

    fn const_move_op(&self, _value: i64) -> OpId {
        op_id(Op::Const64)
    }

    fn is_pure_materialize_op(&self, op: OpId) -> bool {
        // Logical immediates are flag-neutral single definitions, so
        // a dead one (e.g. an AND folded into a `tst`) is removable.
        !op.is_pseudo() && matches!(op_of(op), Op::Const64 | Op::AndI | Op::OrI | Op::EorI)
    }

    fn fuse_load_into_extend(&self) -> bool {
        true
    }

    fn soft_float_variadic(&self) -> bool {
        self.soft_float_variadic
    }

    fn fuse_fcmp_branch_pred(&self, pred: glcc_mir::FcmpPred) -> bool {
        matches!(pred, glcc_mir::FcmpPred::Lt | glcc_mir::FcmpPred::Gt | glcc_mir::FcmpPred::Ge | glcc_mir::FcmpPred::Uno | glcc_mir::FcmpPred::Ord)
    }

    fn fuse_neg_add_select(&self) -> bool {
        true
    }

    fn store_op(&self) -> OpId {
        op_id(Op::Store)
    }

    fn gpr_to_vec_op(&self) -> OpId {
        op_id(Op::GprToVec)
    }

    fn lea_op(&self) -> OpId {
        op_id(Op::Lea)
    }

    fn wide_float_load_op(&self) -> Option<OpId> {
        Some(op_id(Op::FLoadQ))
    }

    fn select_custom(&self, sel: &mut FuncSel, mir: &Function, item: SelItem) -> bool {
        match item {
            SelItem::Entry => entry::entry(sel, mir),
            SelItem::Inst(inst) => select::inst_hook(sel, mir, inst),
            SelItem::Term(block) => term::term_hook(sel, mir, block),
        }
    }

    fn address_add(&self, inst: &MInst) -> Option<(crate::machine::VReg, crate::machine::VReg, crate::machine::VReg)> {
        if inst.op.is_pseudo() || op_of(inst.op) != Op::AddRR || inst.width != Width::W64 {
            return None;
        }
        let [Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(a)), Operand::Reg(Reg::V(b))] = &inst.ops[..] else {
            return None;
        };
        Some((*dst, *a, *b))
    }

    fn scaled_index(&self, inst: &MInst) -> Option<(crate::machine::VReg, crate::machine::VReg, u8)> {
        if inst.op.is_pseudo() || inst.width != Width::W64 {
            return None;
        }
        match (op_of(inst.op), &inst.ops[..]) {
            (Op::ShlI, [Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src)), Operand::Imm(k)]) if (0..=63).contains(k) => Some((*dst, *src, *k as u8)),
            _ => None,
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
            Op::AddRR if inst.width == Width::W64 => {
                let [Operand::Reg(Reg::V(dst)), Operand::Reg(a), Operand::Reg(b)] = &inst.ops[..] else {
                    return None;
                };
                Some(AddrExpr {
                    dst: *dst,
                    base: *a,
                    index: Some(*b),
                    scale: 0,
                    disp: 0,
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
            _ => None,
        }
    }

    fn encode_inst(&self, f: &MFunction, inst: &crate::machine::MInst, out: &mut EncOut) {
        enc::encode(f, inst, out);
    }

    /// Branch fields hold imm26 at bits [25:0] in instruction units;
    /// the framework's `delta` measures to the field end (+4), so the
    /// instruction distance is (delta + 4) / 4.
    fn patch_branch_field(&self, text: &mut [u8], at: u32, delta: i64) {
        let at = at as usize;
        let mut w = u32::from_le_bytes(text[at..at + 4].try_into().unwrap());
        let imm26 = (((delta + 4) >> 2) as u32) & 0x3FF_FFFF;
        w = (w & 0xFC00_0000) | imm26;
        text[at..at + 4].copy_from_slice(&w.to_le_bytes());
    }

    fn reloc(&self, kind: crate::machine::RelocKind) -> (u32, bool, u8) {
        use crate::machine::RelocKind as K;
        match kind {
            K::PagePc => (object::elf::R_AARCH64_ADR_PREL_PG_HI21.0, true, 4),
            K::Lo12 => (object::elf::R_AARCH64_ADD_ABS_LO12_NC.0, false, 4),
            K::Call26 => (object::elf::R_AARCH64_CALL26.0, true, 4),
            K::GotPage => (object::elf::R_AARCH64_ADR_GOT_PAGE.0, true, 4),
            K::GotLo12 => (object::elf::R_AARCH64_LD64_GOT_LO12_NC.0, false, 4),
            K::TlsIePage => (object::elf::R_AARCH64_TLSIE_ADR_GOTTPREL_PAGE21.0, true, 4),
            K::TlsIeLo12 => (object::elf::R_AARCH64_TLSIE_LD64_GOTTPREL_LO12_NC.0, false, 4),
            K::PcRel32 => (object::elf::R_AARCH64_PREL32.0, true, 4),
            K::Plt32 => (object::elf::R_AARCH64_JUMP26.0, true, 4),
            K::A64CondBr19 => (object::elf::R_AARCH64_CONDBR19.0, true, 4),
            K::A64TstBr14 => (object::elf::R_AARCH64_TSTBR14.0, true, 4),
            K::A64AdrPrelLo21 => (object::elf::R_AARCH64_ADR_PREL_LO21.0, true, 4),
            K::A64Ldst8Lo12 => (object::elf::R_AARCH64_LDST8_ABS_LO12_NC.0, false, 4),
            K::A64Ldst16Lo12 => (object::elf::R_AARCH64_LDST16_ABS_LO12_NC.0, false, 4),
            K::A64Ldst32Lo12 => (object::elf::R_AARCH64_LDST32_ABS_LO12_NC.0, false, 4),
            K::A64Ldst64Lo12 => (object::elf::R_AARCH64_LDST64_ABS_LO12_NC.0, false, 4),
            K::Abs64 => (object::elf::R_AARCH64_ABS64.0, false, 8),
            K::Abs32 => (object::elf::R_AARCH64_ABS32.0, false, 4),
            K::PpcAddrHi | K::PpcAddrLo | K::PpcTocHa | K::PpcTocLo | K::PpcTocLoDs | K::PpcToc | K::PpcGotHa | K::PpcGotLo | K::PpcGotLoDs | K::PpcGot | K::PpcGotDs | K::RvPcrelHi20 | K::RvPcrelLo12I | K::RvGotHi20 | K::RvTlsGotHi20 | K::RvCallPlt | K::RvJal | K::RvBranch | K::RvHi20 | K::RvLo12I | K::RvLo12S | K::RvRvcBranch | K::RvRvcJal | K::Rv32Pcrel => {
                unreachable!("PowerPC relocation on aarch64")
            }
            K::Abs32S | K::Abs32NB => panic!("glcc native backend: aarch64 has no sign-extended or image-relative 32-bit absolute relocation"),
            K::GotTpOff | K::SecRel32 | K::GotPcRel => panic!("glcc native backend: x86-64-only relocation on aarch64"),
        }
    }

    fn data_relocs(&self) -> (u32, u32) {
        (object::elf::R_AARCH64_ABS64.0, object::elf::R_AARCH64_ABS32.0)
    }

    fn asm_arch(&self) -> glasm::Arch {
        glasm::Arch::Aarch64
    }
}
