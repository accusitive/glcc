//! RISC-V register numbers (hardware encoding order) and psABI sets.

use crate::machine::PReg;

pub const ZERO: u8 = 0;
pub const RA: u8 = 1;
pub const SP: u8 = 2;
pub const GP: u8 = 3;
pub const TP: u8 = 4;
/// Frame pointer (s0).
pub const FP: u8 = 8;
pub const S1: u8 = 9;
/// First argument register (a0).
pub const A0: u8 = 10;
/// Encoder scratch (t6): non-allocatable, expanded sequences may
/// clobber it between an instruction's own reads.
pub const IP0: u8 = 31;
/// Second encoder scratch (t5) and the allocator's move-cycle scratch.
pub const IP1: u8 = 30;
pub const T5: u8 = 30;
pub const T6: u8 = 31;

/// RISC-V psABI integer argument registers (a0..a7).
pub const ARG_REGS: &[PReg] = &[
    PReg::gpr(10),
    PReg::gpr(11),
    PReg::gpr(12),
    PReg::gpr(13),
    PReg::gpr(14),
    PReg::gpr(15),
    PReg::gpr(16),
    PReg::gpr(17),
];

/// RISC-V psABI floating-point argument registers (fa0..fa7 = f10..f17).
pub const VEC_ARG_REGS: &[PReg] = &[
    PReg::vec(10),
    PReg::vec(11),
    PReg::vec(12),
    PReg::vec(13),
    PReg::vec(14),
    PReg::vec(15),
    PReg::vec(16),
    PReg::vec(17),
];

/// Caller-clobbered integer registers: ra, t0-t2, a0-a7, t3-t6
/// (t5/t6 are the encoder scratches and stay non-allocatable; ra is
/// reserved for the link address).
pub const CALLER_SAVED: &[PReg] = &[
    PReg::gpr(1),
    PReg::gpr(5),
    PReg::gpr(6),
    PReg::gpr(7),
    PReg::gpr(10),
    PReg::gpr(11),
    PReg::gpr(12),
    PReg::gpr(13),
    PReg::gpr(14),
    PReg::gpr(15),
    PReg::gpr(16),
    PReg::gpr(17),
    PReg::gpr(28),
    PReg::gpr(29),
    PReg::gpr(30),
    PReg::gpr(31),
];

/// Caller-clobbered FP registers: ft0-ft11 (f0-f7, f28-f31) and
/// fa0-fa7 (f10-f17). f31 is the vector encoder scratch.
pub const VEC_CALLER_SAVED: &[PReg] = &[
    PReg::vec(0),
    PReg::vec(1),
    PReg::vec(2),
    PReg::vec(3),
    PReg::vec(4),
    PReg::vec(5),
    PReg::vec(6),
    PReg::vec(7),
    PReg::vec(10),
    PReg::vec(11),
    PReg::vec(12),
    PReg::vec(13),
    PReg::vec(14),
    PReg::vec(15),
    PReg::vec(16),
    PReg::vec(17),
    PReg::vec(28),
    PReg::vec(29),
    PReg::vec(30),
    PReg::vec(31),
];

/// Every caller-clobbered register across classes: the call clobber set.
pub const ALL_CALLER_SAVED: &[PReg] = &[
    PReg::gpr(1),
    PReg::gpr(5),
    PReg::gpr(6),
    PReg::gpr(7),
    PReg::gpr(10),
    PReg::gpr(11),
    PReg::gpr(12),
    PReg::gpr(13),
    PReg::gpr(14),
    PReg::gpr(15),
    PReg::gpr(16),
    PReg::gpr(17),
    PReg::gpr(28),
    PReg::gpr(29),
    PReg::gpr(30),
    PReg::gpr(31),
    PReg::vec(0),
    PReg::vec(1),
    PReg::vec(2),
    PReg::vec(3),
    PReg::vec(4),
    PReg::vec(5),
    PReg::vec(6),
    PReg::vec(7),
    PReg::vec(10),
    PReg::vec(11),
    PReg::vec(12),
    PReg::vec(13),
    PReg::vec(14),
    PReg::vec(15),
    PReg::vec(16),
    PReg::vec(17),
    PReg::vec(28),
    PReg::vec(29),
    PReg::vec(30),
    PReg::vec(31),
];

/// Callee-saved registers in save order: s0-s11 (x8, x9, x18-x27)
/// then fs0-fs11 (f8, f9, f18-f27).
pub const CALLEE_SAVED: &[PReg] = &[
    PReg::gpr(8),
    PReg::gpr(9),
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
    PReg::vec(8),
    PReg::vec(9),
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
];
