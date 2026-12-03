//! x86-64 target: SysV ABI (Linux ELF), table-driven selection with
//! hooks for the shapes patterns cannot express (calls, control flow,
//! address computation, fusion).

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
mod mem;
mod select;
mod term;
mod vaarg;

use glcc_mir::Function;

use crate::isa::{EncOut, SelItem, TargetIsa};
use crate::machine::{AddrExpr, MFunction, MInst, OpId, Operand, PReg, Reg, Width};
use crate::sel::FuncSel;

use tables::{Op, op_id, op_of};

pub use asm::FRAG_LOCAL;

pub struct X64;

pub static X64_ISA: X64 = X64;

impl TargetIsa for X64 {
    fn name(&self) -> &'static str {
        "x86_64"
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
        &abi::SysV
    }

    fn const_move_op(&self, value: i64) -> OpId {
        if (-2147483648i64..=2147483647).contains(&value) {
            op_id(Op::MovRI)
        } else {
            op_id(Op::MovRI64)
        }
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
                Some(AddrExpr { dst: *dst, base, index: m.index, scale: m.scale, disp: m.disp })
            }
            Op::AddI | Op::SubI if inst.width == Width::W64 => {
                let [Operand::Reg(Reg::V(dst)), Operand::Reg(base), Operand::Imm(imm)] = &inst.ops[..] else {
                    return None;
                };
                let disp = if op_of(inst.op) == Op::AddI { *imm } else { -*imm };
                Some(AddrExpr { dst: *dst, base: *base, index: None, scale: 0, disp })
            }
            _ => None,
        }
    }

    fn encode_inst(&self, f: &MFunction, inst: &crate::machine::MInst, out: &mut EncOut) {
        enc::encode(f, inst, out);
    }

    fn elf_reloc(&self, kind: crate::machine::RelocKind) -> (u32, bool, u8) {
        use crate::machine::RelocKind as K;
        match kind {
            K::PcRel32 => (object::elf::R_X86_64_PC32.0, true, 4),
            K::Plt32 => (object::elf::R_X86_64_PLT32.0, true, 4),
            K::Abs64 => (object::elf::R_X86_64_64.0, false, 8),
            K::Abs32 => (object::elf::R_X86_64_32.0, false, 4),
            K::Abs32S => (object::elf::R_X86_64_32S.0, false, 4),
            _ => panic!("glcc native backend: x86-64 cannot emit {kind:?} relocation fields"),
        }
    }

    fn elf_data_relocs(&self) -> (u32, u32) {
        (object::elf::R_X86_64_64.0, object::elf::R_X86_64_32.0)
    }

    fn asm_arch(&self) -> glasm::Arch {
        glasm::Arch::X86_64
    }
}
