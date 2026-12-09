//! Big-endian PowerPC64 (PS3-era PowerPC 2.02 + AltiVec), ELFv1 Linux.
//!
//! Design notes:
//!
//! * Instructions are big-endian fixed-width words. Arithmetic uses
//!   64-bit forms for both word and doubleword operations (PowerPC has
//!   no implicit zero extension), so narrow consumers canonicalize
//!   their inputs with `exts*` or `clrldi` first.
//! * Integer division is not in the PowerPC 2.02 ISA; selection emits
//!   calls to the libgcc `__divdi3`/`__udivdi3`/`__moddi3`/`__umoddi3`
//!   helpers, exactly as GCC does for this target.
//! * Function symbols are ELFv1 descriptors in `.opd`; direct
//!   intra-object calls are patched straight to the code, and indirect
//!   calls load the descriptor's entry/TOC/environment words.
//! * `long double` is IBM double-double on this ABI. The frontend models
//!   it as F128 for size/layout; its arithmetic is rejected loudly.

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
mod vmx;

use glcc_mir::Function;

use crate::isa::{EncOut, SelItem, TargetIsa};
use crate::machine::{MFunction, OpId};
use crate::sel::FuncSel;

use tables::{Op, op_id};

pub struct Ppc64 {
    pub(crate) ps3: bool,
}

pub static PPC64_ISA: Ppc64 = Ppc64 { ps3: false };
pub static PPC64_PS3_ISA: Ppc64 = Ppc64 { ps3: true };

impl TargetIsa for Ppc64 {
    fn name(&self) -> &'static str {
        "ppc64"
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
        &abi::Ppc64Abi
    }

    fn const_move_op(&self, _value: i64) -> OpId {
        op_id(Op::Const64)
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

    fn encode_inst(&self, f: &MFunction, inst: &crate::machine::MInst, out: &mut EncOut) {
        enc::encode(f, inst, out, self.ps3);
    }

    /// Branch fields are byte displacements in bits 2..25 of the
    /// big-endian word; `delta + 4` is the distance from the
    /// instruction start.
    fn patch_branch_field(&self, text: &mut [u8], at: u32, delta: i64) {
        let at = at as usize;
        let mut w = u32::from_be_bytes(text[at..at + 4].try_into().unwrap());
        let disp = (delta + 4) as u32 & 0x03FF_FFFC;
        w = (w & !0x03FF_FFFC) | disp;
        text[at..at + 4].copy_from_slice(&w.to_be_bytes());
    }

    fn reloc(&self, kind: crate::machine::RelocKind) -> (u32, bool, u8) {
        use crate::machine::RelocKind as K;
        match kind {
            K::PcRel32 => (object::elf::R_PPC64_REL32.0, true, 4),
            K::Plt32 | K::Call26 => (object::elf::R_PPC64_REL24.0, true, 4),
            K::Abs64 => (object::elf::R_PPC64_ADDR64.0, false, 8),
            K::Abs32 => (object::elf::R_PPC64_ADDR32.0, false, 4),
            K::PpcAddrHi => (object::elf::R_PPC64_ADDR16_HA.0, false, 2),
            K::PpcAddrLo => (object::elf::R_PPC64_ADDR16_LO.0, false, 2),
            K::PpcTocHa => (object::elf::R_PPC64_TOC16_HA.0, false, 2),
            K::PpcTocLo => (object::elf::R_PPC64_TOC16_LO.0, false, 2),
            K::PpcTocLoDs => (object::elf::R_PPC64_TOC16_LO_DS.0, false, 2),
            K::PpcToc => (object::elf::R_PPC64_TOC16.0, false, 2),
            K::PpcGotHa => (object::elf::R_PPC64_GOT16_HA.0, false, 2),
            K::PpcGotLo => (object::elf::R_PPC64_GOT16_LO.0, false, 2),
            K::PpcGotLoDs => (object::elf::R_PPC64_GOT16_LO_DS.0, false, 2),
            K::PpcGot => (object::elf::R_PPC64_GOT16.0, false, 2),
            K::PpcGotDs => (object::elf::R_PPC64_GOT16_DS.0, false, 2),
            other => panic!("glcc native backend: ppc64 cannot emit {other:?} relocation fields"),
        }
    }

    fn data_relocs(&self) -> (u32, u32) {
        (object::elf::R_PPC64_ADDR64.0, object::elf::R_PPC64_ADDR32.0)
    }

    fn asm_arch(&self) -> glasm::Arch {
        if self.ps3 {
            glasm::Arch::Ppc64Ps3
        } else {
            glasm::Arch::Ppc64
        }
    }

    fn descriptor_bytes(&self) -> u32 {
        if self.ps3 {
            8
        } else {
            24
        }
    }

    fn ps3(&self) -> bool {
        self.ps3
    }

    fn vector_class(&self) -> crate::machine::RegClass {
        crate::machine::RegClass::Vmx
    }

    fn save_area_bytes(&self, f: &MFunction, _saved_callee: u32) -> u32 {
        abi::save_layout(&abi::used_callee_saved(f)).0
    }

    fn big_endian(&self) -> bool {
        true
    }

    fn function_descriptors(&self) -> bool {
        true
    }

    fn extra_frame_bytes(&self) -> u32 {
        // One 8-byte slot for the encoder's GPR<->FPR scratch.
        8
    }
}
