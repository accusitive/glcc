//! Inline-asm selection for riscv64: not yet implemented (the
//! planner lives in `crate::asm` per-arch; see `plan_aarch64`).

use glcc_mir::{Function, Inst};

use crate::machine::MInst;
use crate::sel::FuncSel;

pub(super) fn select_asm(_sel: &mut FuncSel, _mir: &Function, _inst: Inst) {
    panic!("glcc native backend: inline asm is not yet supported on riscv64");
}

#[cfg(feature = "inline-asm")]
pub(super) fn encode_asm(_inst: &MInst, _out: &mut crate::isa::EncOut) {
    panic!("glcc native backend: inline asm is not yet supported on riscv64");
}
