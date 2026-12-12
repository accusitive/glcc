//! riscv64 target: RISC-V psABI (LP64D, RV64GC), fully hook-driven
//! selection. Design notes relative to aarch64:
//!
//! * There is no flags register: compares materialize 0/1 values
//!   with slt/sltu, and conditional branches compare register pairs
//!   directly (inverted-branch-over-jal form for long ranges).
//! * No conditional move: `select` lowers to branch blocks.
//! * Memory operands are base+imm12 only; the encoder expands
//!   indexed and large-displacement addressing into t5/t6.
//! * Variadic FP arguments pass in GP registers (psABI), so the
//!   register save area is GP-only and `va_list` is one pointer.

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

pub struct Riscv64 {
    soft_float: bool,
}

pub static RISCV64_ISA: Riscv64 = Riscv64 { soft_float: false };
pub static RISCV64_SOFT_ISA: Riscv64 = Riscv64 { soft_float: true };

impl TargetIsa for Riscv64 {
    fn name(&self) -> &'static str {
        "riscv64"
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
        &abi::Riscv64
    }

    fn const_move_op(&self, _value: i64) -> OpId {
        op_id(Op::Const64)
    }

    fn is_pure_materialize_op(&self, op: OpId) -> bool {
        !op.is_pseudo() && matches!(op_of(op), Op::Const64)
    }

    fn fuse_load_into_extend(&self) -> bool {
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
            Op::AddI if inst.width == Width::W64 => {
                let [Operand::Reg(Reg::V(dst)), Operand::Reg(base), Operand::Imm(imm)] = &inst.ops[..] else {
                    return None;
                };
                Some(AddrExpr {
                    dst: *dst,
                    base: *base,
                    index: None,
                    scale: 0,
                    disp: *imm,
                })
            }
            _ => None,
        }
    }

    fn encode_inst(&self, f: &MFunction, inst: &crate::machine::MInst, out: &mut EncOut) {
        enc::encode(f, inst, out);
    }

    /// Patch a B-type/J-type branch field, or an auipc+jalr call pair
    /// (direct calls to same-section definitions). `delta` measures
    /// from the field's instruction start plus 4, so the true
    /// PC-relative distance is `delta + 4`.
    fn patch_branch_field(&self, text: &mut [u8], at: u32, delta: i64) {
        let at = at as usize;
        let rd = |w: u32| (w >> 7) & 31;
        let w = u32::from_le_bytes(text[at..at + 4].try_into().unwrap());
        let off = delta + 4;
        if w & 0x7f == 0x17 {
            // auipc rd, %pcrel_hi ; jalr rd, rd, %pcrel_lo
            let hi = ((off + 0x800) >> 12) as u32;
            let lo = off - ((hi as i64) << 12);
            let auipc = ((hi & 0xfffff) << 12) | (rd(w) << 7) | 0x17;
            text[at..at + 4].copy_from_slice(&auipc.to_le_bytes());
            let w2 = u32::from_le_bytes(text[at + 4..at + 8].try_into().unwrap());
            debug_assert_eq!(w2 & 0x7f, 0x67, "riscv64: auipc not followed by jalr in call patch");
            let jalr = (((lo as u32) & 0xfff) << 20) | (w2 & 0xfffff) | 0x67;
            text[at + 4..at + 8].copy_from_slice(&jalr.to_le_bytes());
        } else if w & 0x7f == 0x63 {
            // B-type: scatter off[12:1].
            let imm = off as u32;
            let mut nw = w & 0x01ff_f07f;
            nw |= (((imm >> 12) & 1) << 31) | (((imm >> 5) & 0x3f) << 25) | (((imm >> 1) & 0xf) << 8) | (((imm >> 11) & 1) << 7);
            text[at..at + 4].copy_from_slice(&nw.to_le_bytes());
        } else if w & 0x7f == 0x6f {
            // J-type: scatter off[20:1].
            let imm = off as u32;
            let mut nw = w & 0x0000_0fff;
            nw |= (((imm >> 20) & 1) << 31) | (((imm >> 1) & 0x3ff) << 21) | (((imm >> 11) & 1) << 20) | (((imm >> 12) & 0xff) << 12);
            text[at..at + 4].copy_from_slice(&nw.to_le_bytes());
        } else {
            panic!("glcc native backend: riscv64 branch patch at unknown opcode {:#x}", w & 0x7f);
        }
    }

    fn reloc(&self, kind: crate::machine::RelocKind) -> (u32, bool, u8) {
        use crate::machine::RelocKind as K;
        match kind {
            K::RvPcrelHi20 => (23, true, 4),
            K::RvPcrelLo12I => (24, false, 4),
            K::RvGotHi20 => (20, true, 4),
            K::RvTlsGotHi20 => (21, true, 4),
            K::RvCallPlt => (19, true, 8),
            K::RvJal => (17, true, 4),
            K::RvBranch => (16, true, 4),
            K::RvHi20 => (26, false, 4),
            K::RvLo12I => (27, false, 4),
            K::RvLo12S => (28, false, 4),
            K::RvRvcBranch => (44, true, 2),
            K::RvRvcJal => (45, true, 2),
            K::Rv32Pcrel => (57, true, 4),
            K::Plt32 => (19, true, 8),
            K::Abs64 => (2, false, 8),
            K::Abs32 => (1, false, 4),
            _ => panic!("glcc native backend: relocation {kind:?} is not supported on riscv64"),
        }
    }

    fn data_relocs(&self) -> (u32, u32) {
        (2, 1)
    }

    fn asm_arch(&self) -> glasm::Arch {
        if self.soft_float {
            glasm::Arch::Riscv64Soft
        } else {
            glasm::Arch::Riscv64
        }
    }
}
