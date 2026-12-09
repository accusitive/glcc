//! PowerPC64 register numbers and the ELFv1 (big-endian) ABI sets.
//!
//! r0 carries a value in arithmetic but is treated as zero in `addi`
//! and as "no base" in loads/stores, so it is reserved as an encoder
//! scratch. r1 is the stack pointer, r2 the TOC pointer (unused here but
//! preserved for foreign callers), r11/r12 are scratch, r13 the thread
//! pointer, and r31 our frame pointer.

use crate::machine::PReg;

pub const R0: u8 = 0;
pub const SP: u8 = 1;
pub const TOC: u8 = 2;
pub const R11: u8 = 11;
pub const R12: u8 = 12;
pub const R13: u8 = 13;
pub const R31: u8 = 31;

/// Encoder scratch (address formation, big displacements, CR masks).
pub const SCRATCH: u8 = R11;
/// Indirect-call descriptor/entry scratch, also the callee pin.
pub const CALL_SCRATCH: u8 = R12;

/// Integer argument registers, in order.
pub const ARG_REGS: &[PReg] = &[
    PReg::gpr(3),
    PReg::gpr(4),
    PReg::gpr(5),
    PReg::gpr(6),
    PReg::gpr(7),
    PReg::gpr(8),
    PReg::gpr(9),
    PReg::gpr(10),
];

/// VMX argument registers, in order (v2-v13; return in v2).
pub const VMX_ARG_REGS: &[PReg] = &[
    PReg::vmx(2),
    PReg::vmx(3),
    PReg::vmx(4),
    PReg::vmx(5),
    PReg::vmx(6),
    PReg::vmx(7),
    PReg::vmx(8),
    PReg::vmx(9),
    PReg::vmx(10),
    PReg::vmx(11),
    PReg::vmx(12),
    PReg::vmx(13),
];

/// VMX return register.
pub const VMX_RET: PReg = PReg::vmx(2);

/// Floating-point argument registers, in order.
pub const VEC_ARG_REGS: &[PReg] = &[
    PReg::vec(1),
    PReg::vec(2),
    PReg::vec(3),
    PReg::vec(4),
    PReg::vec(5),
    PReg::vec(6),
    PReg::vec(7),
    PReg::vec(8),
    PReg::vec(9),
    PReg::vec(10),
    PReg::vec(11),
    PReg::vec(12),
    PReg::vec(13),
];

/// Caller-clobbered GPRs (r0 is scratch, r13 is the thread pointer and
/// not ours to clobber through allocation).
pub const CALLER_SAVED_GPR: &[PReg] = &[
    PReg::gpr(3),
    PReg::gpr(4),
    PReg::gpr(5),
    PReg::gpr(6),
    PReg::gpr(7),
    PReg::gpr(8),
    PReg::gpr(9),
    PReg::gpr(10),
    PReg::gpr(11),
    PReg::gpr(12),
];

/// Caller-clobbered FPRs f0-f13.
pub const CALLER_SAVED_FPR: &[PReg] = &[
    PReg::vec(0),
    PReg::vec(1),
    PReg::vec(2),
    PReg::vec(3),
    PReg::vec(4),
    PReg::vec(5),
    PReg::vec(6),
    PReg::vec(7),
    PReg::vec(8),
    PReg::vec(9),
    PReg::vec(10),
    PReg::vec(11),
    PReg::vec(12),
    PReg::vec(13),
];

pub const ALL_CALLER_SAVED: &[PReg] = &[
    PReg::gpr(3),
    PReg::gpr(4),
    PReg::gpr(5),
    PReg::gpr(6),
    PReg::gpr(7),
    PReg::gpr(8),
    PReg::gpr(9),
    PReg::gpr(10),
    PReg::gpr(11),
    PReg::gpr(12),
    PReg::vec(0),
    PReg::vec(1),
    PReg::vec(2),
    PReg::vec(3),
    PReg::vec(4),
    PReg::vec(5),
    PReg::vec(6),
    PReg::vec(7),
    PReg::vec(8),
    PReg::vec(9),
    PReg::vec(10),
    PReg::vec(11),
    PReg::vec(12),
    PReg::vec(13),
    PReg::vmx(0),
    PReg::vmx(1),
    PReg::vmx(2),
    PReg::vmx(3),
    PReg::vmx(4),
    PReg::vmx(5),
    PReg::vmx(6),
    PReg::vmx(7),
    PReg::vmx(8),
    PReg::vmx(9),
    PReg::vmx(10),
    PReg::vmx(11),
    PReg::vmx(12),
    PReg::vmx(13),
    PReg::vmx(14),
    PReg::vmx(15),
    PReg::vmx(16),
    PReg::vmx(17),
    PReg::vmx(18),
    PReg::vmx(19),
];

/// Caller-clobbered VMX registers (v0 is encoder scratch).
pub const CALLER_SAVED_VMX: &[PReg] = &[
    PReg::vmx(1),
    PReg::vmx(2),
    PReg::vmx(3),
    PReg::vmx(4),
    PReg::vmx(5),
    PReg::vmx(6),
    PReg::vmx(7),
    PReg::vmx(8),
    PReg::vmx(9),
    PReg::vmx(10),
    PReg::vmx(11),
    PReg::vmx(12),
    PReg::vmx(13),
    PReg::vmx(14),
    PReg::vmx(15),
    PReg::vmx(16),
    PReg::vmx(17),
    PReg::vmx(18),
    PReg::vmx(19),
];

/// Callee-saved registers in save order: r14-r30, f14-f31, then v20-v31.
pub const CALLEE_SAVED: &[PReg] = &[
    PReg::gpr(14),
    PReg::gpr(15),
    PReg::gpr(16),
    PReg::gpr(17),
    PReg::gpr(18),
    PReg::gpr(19),
    PReg::gpr(20),
    PReg::gpr(21),
    PReg::gpr(22),
    PReg::gpr(23),
    PReg::gpr(24),
    PReg::gpr(25),
    PReg::gpr(26),
    PReg::gpr(27),
    PReg::gpr(28),
    PReg::gpr(29),
    PReg::gpr(30),
    PReg::vec(14),
    PReg::vec(15),
    PReg::vec(16),
    PReg::vec(17),
    PReg::vec(18),
    PReg::vec(19),
    PReg::vec(20),
    PReg::vec(21),
    PReg::vec(22),
    PReg::vec(23),
    PReg::vec(24),
    PReg::vec(25),
    PReg::vec(26),
    PReg::vec(27),
    PReg::vec(28),
    PReg::vec(29),
    PReg::vec(30),
    PReg::vec(31),
    PReg::vmx(20),
    PReg::vmx(21),
    PReg::vmx(22),
    PReg::vmx(23),
    PReg::vmx(24),
    PReg::vmx(25),
    PReg::vmx(26),
    PReg::vmx(27),
    PReg::vmx(28),
    PReg::vmx(29),
    PReg::vmx(30),
    PReg::vmx(31),
];
