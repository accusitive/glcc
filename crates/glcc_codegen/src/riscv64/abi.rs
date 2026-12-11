//! RISC-V psABI (LP64D): integer arguments in a0-a7, floating-point
//! in fa0-fa7, return in a0/fa0. Aggregates of at most 16 bytes cross
//! in GP register chunks; larger aggregates cross by reference (the
//! caller copies, the pointer rides a GP register) and return through
//! a hidden out-pointer in a0.
//!
//! Frame layout: the frame pointer (s0) anchors an 80-byte header
//! above it — [saved s0][saved ra] at FP+0/FP+8, a 64-byte GP
//! register save area at FP+16..FP+80 ending exactly where
//! stack-passed arguments begin (FP+80), so a variadic callee's
//! `va_list` cursor walks registers then overflow arguments
//! contiguously (the GCC psABI layout). Callee-saved registers and
//! slots live below FP as on aarch64.

use glcc_mir::Ty;

use crate::isa::{AbiImpl, ParamLoc, RetLoc};
use crate::machine::{MFunction, MInst, Operand, PReg, Reg, Width};

use super::helpers::check_no_quad;
use super::regs;
use super::tables::{Op, op_id};

pub struct Riscv64;

impl AbiImpl for Riscv64 {
    fn ret_loc(&self, ty: &Ty) -> RetLoc {
        match ty {
            Ty::Void => RetLoc::Void,
            Ty::Int { bits } | Ty::Ptr { bits, .. } if *bits <= 64 => RetLoc::Reg(PReg::gpr(regs::A0)),
            Ty::Bool => RetLoc::Reg(PReg::gpr(regs::A0)),
            Ty::WideInt { .. } => {
                let mut pregs = [PReg::gpr(regs::A0); 8];
                pregs[1] = PReg::gpr(regs::A0 + 1);
                RetLoc::Regs(pregs, 2)
            }
            Ty::Float(_) => {
                check_no_quad(ty);
                RetLoc::Reg(PReg::vec(10))
            }
            Ty::Struct { .. } if ty.size_bytes() <= 16 => {
                let n = ty.size_bytes().div_ceil(8).max(1) as usize;
                let mut pregs = [PReg::gpr(regs::A0); 8];
                for (i, preg) in pregs.iter_mut().enumerate().take(n) {
                    *preg = PReg::gpr(regs::A0 + i as u8);
                }
                RetLoc::Regs(pregs, n as u8)
            }
            Ty::Struct { .. } => RetLoc::Memory,
            _ => panic!("glcc native backend: return type {ty:?} not yet supported on riscv64"),
        }
    }

    fn param_loc(&self, gp_used: usize, fp_used: usize, ty: &Ty) -> ParamLoc {
        fn gp_slot(gp_used: usize) -> ParamLoc {
            if gp_used < regs::ARG_REGS.len() {
                ParamLoc::Reg(regs::ARG_REGS[gp_used])
            } else {
                ParamLoc::Stack
            }
        }
        match ty {
            Ty::Int { bits } | Ty::Ptr { bits, .. } if *bits <= 64 => gp_slot(gp_used),
            Ty::Bool => gp_slot(gp_used),
            Ty::Float(_) => {
                check_no_quad(ty);
                if fp_used < regs::VEC_ARG_REGS.len() {
                    ParamLoc::Reg(regs::VEC_ARG_REGS[fp_used])
                } else {
                    ParamLoc::Stack
                }
            }
            Ty::BuiltinVaList { .. } | Ty::Array { .. } => gp_slot(gp_used),
            Ty::WideInt { .. } => {
                if gp_used + 1 < regs::ARG_REGS.len() && gp_used % 2 == 0 {
                    ParamLoc::Regs(
                        [
                            regs::ARG_REGS[gp_used],
                            regs::ARG_REGS[gp_used + 1],
                            regs::ARG_REGS[0],
                            regs::ARG_REGS[0],
                            regs::ARG_REGS[0],
                            regs::ARG_REGS[0],
                            regs::ARG_REGS[0],
                            regs::ARG_REGS[0]
                        ],
                        2,
                    )
                } else if gp_used + 1 < regs::ARG_REGS.len() {
                    // Odd start: consume one register as padding.
                    ParamLoc::Regs(
                        [
                            regs::ARG_REGS[gp_used + 1],
                            regs::ARG_REGS[gp_used + 2],
                            regs::ARG_REGS[0],
                            regs::ARG_REGS[0],
                            regs::ARG_REGS[0],
                            regs::ARG_REGS[0],
                            regs::ARG_REGS[0],
                            regs::ARG_REGS[0]
                        ],
                        2,
                    )
                } else {
                    ParamLoc::Stack
                }
            }
            Ty::Struct { .. } if ty.size_bytes() <= 16 => {
                let chunks = ty.size_bytes().div_ceil(8).max(1) as usize;
                if gp_used + chunks > regs::ARG_REGS.len() {
                    return ParamLoc::Stack;
                }
                let mut pregs = [regs::ARG_REGS[0]; 8];
                pregs[..chunks].copy_from_slice(&regs::ARG_REGS[gp_used..(chunks + gp_used)]);
                ParamLoc::Regs(pregs, chunks as u8)
            }
            // Larger composites cross by reference: one GP slot holds
            // the pointer; the caller makes the copy (the call hook).
            Ty::Struct { .. } => gp_slot(gp_used),
            _ => panic!("glcc native backend: parameter type {ty:?} not yet supported on riscv64"),
        }
    }

    fn arg_regs(&self) -> &'static [PReg] {
        regs::ARG_REGS
    }

    fn vec_arg_regs(&self) -> &'static [PReg] {
        regs::VEC_ARG_REGS
    }

    fn ret_reg(&self) -> PReg {
        PReg::gpr(regs::A0)
    }

    fn vec_ret_reg(&self) -> PReg {
        PReg::vec(10)
    }

    fn caller_saved(&self) -> &'static [PReg] {
        regs::ALL_CALLER_SAVED
    }

    fn sret_reg(&self) -> PReg {
        PReg::gpr(regs::A0)
    }

    fn incoming_stack_base(&self) -> i64 {
        80
    }

    fn va_register_save_area(&self) -> bool {
        // The variadic entry prelude spills GP registers itself
        // (entry.rs); no framework save area.
        false
    }

    fn emit_prologue(&self, f: &mut MFunction) {
        let saved = used_callee_saved(f);
        let entry = &mut f.blocks[0];
        let mut pre: Vec<MInst> = Vec::new();
        let sp = PReg::gpr(regs::SP);
        let fp = PReg::gpr(regs::FP);
        let ra = PReg::gpr(regs::RA);
        // Reserve the 80-byte header: the fp/ra pair at its bottom
        // (s0 points at it), the GP variadic save area above it at
        // [s0+16, s0+80), ending exactly where stack-passed
        // arguments begin. The entry prelude fills the save area.
        sp_adjust(&mut pre, sp, sp, -80);
        pre.push(MInst::new(op_id(Op::Store), Width::W64, vec![Operand::Reg(Reg::P(fp)), Operand::Mem(sp_mem(0))]));
        pre.push(MInst::new(op_id(Op::Store), Width::W64, vec![Operand::Reg(Reg::P(ra)), Operand::Mem(sp_mem(8))]));
        pre.push(add_i(fp, sp, 0));
        sp_adjust(&mut pre, sp, sp, -(f.frame.frame_size as i64));
        for (i, preg) in saved.iter().enumerate() {
            let mem = crate::machine::MemOperand {
                base: Some(Reg::P(fp)),
                index: None,
                scale: 0,
                disp: -8 * (i as i64 + 1),
                sym: None,
            };
            let op = if preg.class == crate::machine::RegClass::Vec { Op::FStore } else { Op::Store };
            pre.push(MInst::new(op_id(op), Width::W64, vec![Operand::Reg(Reg::P(*preg)), Operand::Mem(mem)]));
        }
        entry.insts.splice(0..0, pre);
    }

    fn insert_epilogues(&self, f: &mut MFunction) {
        let saved = used_callee_saved(f);
        let sp = PReg::gpr(regs::SP);
        let fp = PReg::gpr(regs::FP);
        for block in &mut f.blocks {
            for i in 0..block.insts.len() {
                if block.insts[i].op != crate::machine::OpId::RET {
                    continue;
                }
                let mut restore: Vec<MInst> = Vec::new();
                for (k, preg) in saved.iter().enumerate().rev() {
                    let mem = crate::machine::MemOperand {
                        base: Some(Reg::P(fp)),
                        index: None,
                        scale: 0,
                        disp: -8 * (k as i64 + 1),
                        sym: None,
                    };
                    let op = if preg.class == crate::machine::RegClass::Vec { Op::FLoad } else { Op::Load };
                    restore.push(MInst::new(op_id(op), Width::W64, vec![Operand::Reg(Reg::P(*preg)), Operand::Mem(mem)]));
                }
                restore.push(add_i(sp, fp, 0));
                // ra first: loading s0 destroys the FP base the
                // second load still needs.
                restore.push(MInst::new(
                    op_id(Op::Load),
                    Width::W64,
                    vec![Operand::Reg(Reg::P(PReg::gpr(regs::RA))), Operand::Mem(fp_mem(8))],
                ));
                restore.push(MInst::new(
                    op_id(Op::Load),
                    Width::W64,
                    vec![Operand::Reg(Reg::P(fp)), Operand::Mem(fp_mem(0))],
                ));
                sp_adjust(&mut restore, sp, sp, 80);
                block.insts.splice(i..i, restore);
                break;
            }
        }
    }
}

/// Stack adjustment in imm12 chunks.
pub(crate) fn sp_adjust(insts: &mut Vec<MInst>, d: PReg, mut a: PReg, imm: i64) {
    let mut remaining = imm;
    while remaining > 2047 {
        insts.push(add_i(d, a, 2047));
        a = d;
        remaining -= 2047;
    }
    while remaining < -2047 {
        insts.push(add_i(d, a, -2047));
        a = d;
        remaining += 2047;
    }
    if remaining != 0 {
        insts.push(add_i(d, a, remaining));
    }
}

pub(crate) fn add_i(d: PReg, a: PReg, imm: i64) -> MInst {
    MInst::new(
        op_id(Op::AddI),
        Width::W64,
        vec![Operand::Reg(Reg::P(d)), Operand::Reg(Reg::P(a)), Operand::Imm(imm)],
    )
}

pub(crate) fn sub_i(d: PReg, a: PReg, imm: i64) -> MInst {
    MInst::new(
        op_id(Op::SubI),
        Width::W64,
        vec![Operand::Reg(Reg::P(d)), Operand::Reg(Reg::P(a)), Operand::Imm(imm)],
    )
}

fn sp_mem(disp: i64) -> crate::machine::MemOperand {
    crate::machine::MemOperand {
        base: Some(Reg::P(PReg::gpr(regs::SP))),
        index: None,
        scale: 0,
        disp,
        sym: None,
    }
}

fn fp_mem(disp: i64) -> crate::machine::MemOperand {
    crate::machine::MemOperand {
        base: Some(Reg::P(PReg::gpr(regs::FP))),
        index: None,
        scale: 0,
        disp,
        sym: None,
    }
}

fn used_callee_saved(f: &MFunction) -> Vec<PReg> {
    let mut used = std::collections::HashSet::<(u8, u8)>::new();
    for b in &f.blocks {
        for inst in &b.insts {
            for op in &inst.ops {
                match op {
                    Operand::Reg(Reg::P(p)) | Operand::FixedReg(Reg::P(p), _) => {
                        if super::tables::REGINFO.info(*p).callee_saved {
                            used.insert((p.hw, p.class as u8));
                        }
                    }
                    Operand::Mem(m) => {
                        for r in [m.base, m.index] {
                            if let Some(Reg::P(p)) = r
                                && super::tables::REGINFO.info(p).callee_saved
                            {
                                used.insert((p.hw, p.class as u8));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    regs::CALLEE_SAVED.iter().copied().filter(|p| used.contains(&(p.hw, p.class as u8))).collect()
}

/// Whether `ty` is an aggregate crossing by reference (>16 bytes).
pub(crate) fn by_reference(ty: &Ty) -> bool {
    matches!(ty, Ty::Struct { .. }) && ty.size_bytes() > 16
}
