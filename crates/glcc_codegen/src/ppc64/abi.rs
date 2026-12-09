//! PowerPC64 ELFv1 (big-endian) calling convention.
//!
//! Scalar integers ride r3-r10 and floats f1-f13 independently; stack
//! arguments start at 112(entry SP). Aggregates are passed by value in
//! consecutive GPRs (up to four doublewords) and returned through a
//! hidden pointer in r3. Variadic arguments use the old-style
//! contiguous parameter area, where every argument (including floats)
//! occupies one doubleword slot and floats are also copied into FPRs.

use glcc_mir::Ty;

use crate::isa::{AbiImpl, ParamLoc, RetLoc};
use crate::machine::{MFunction, MInst, Operand, PReg, Reg, Width};

use super::regs;
use super::{Flavor, tables::{Op, op_id}};

pub struct Ppc64Abi {
    pub(crate) flavor: Flavor,
}

pub static PPC64_ABI: Ppc64Abi = Ppc64Abi { flavor: Flavor::Linux };
pub static PPC64_PS3_ABI: Ppc64Abi = Ppc64Abi { flavor: Flavor::Ps3 };
pub static PPC64_XENON_ABI: Ppc64Abi = Ppc64Abi { flavor: Flavor::Xenon };

impl AbiImpl for Ppc64Abi {
    fn ret_loc(&self, ty: &Ty) -> RetLoc {
        match ty {
            Ty::Void => RetLoc::Void,
            Ty::Int { bits } | Ty::Ptr { bits, .. } if *bits <= 64 => RetLoc::Reg(PReg::gpr(3)),
            Ty::Bool => RetLoc::Reg(PReg::gpr(3)),
            Ty::Float(_) => {
                if matches!(ty, Ty::Float(glcc_mir::FloatKind::F80 | glcc_mir::FloatKind::F128)) {
                    panic!("glcc native backend: {ty:?} return is not yet supported on ppc64");
                }
                RetLoc::Reg(PReg::vec(1))
            }
            Ty::Vector { .. } => RetLoc::Reg(regs::VMX_RET),
            // MSVC's Xenon ABI returns power-of-two-sized aggregates
            // of up to 8 bytes in r3 (verified against `cl.exe`
            // probes: sizes 1/2/4/8 in-register, 3/5/6/9+ through a
            // hidden pointer).
            Ty::Struct { .. } | Ty::Array { .. } | Ty::WideInt { .. }
                if self.flavor == Flavor::Xenon && matches!(ty.size_bytes(), 1 | 2 | 4 | 8) =>
            {
                RetLoc::Reg(PReg::gpr(3))
            }
            // ELFv1 returns every aggregate (including homogeneous
            // float aggregates) through a caller-provided buffer.
            Ty::Struct { .. } | Ty::Array { .. } | Ty::WideInt { .. } => RetLoc::Memory,
            _ => panic!("glcc native backend: return type {ty:?} not yet supported"),
        }
    }

    // `slot` is the parameter's index in the unified parameter
    // area (counting every earlier parameter, floats included):
    // GP register r3+slot carries slot < 8, while FPRs f1.. are
    // assigned by their own counter (`fp_used`).
    fn param_loc(&self, slot: usize, fp_used: usize, ty: &Ty) -> ParamLoc {
        let gp_used = slot;
        match ty {
            Ty::Int { bits } | Ty::Ptr { bits, .. } if *bits <= 64 => {
                if gp_used < regs::ARG_REGS.len() {
                    ParamLoc::Reg(regs::ARG_REGS[gp_used])
                } else {
                    ParamLoc::Stack
                }
            }
            Ty::Bool => self.param_loc(gp_used, fp_used, &Ty::Int { bits: 8 }),
            Ty::Float(_) => {
                if matches!(ty, Ty::Float(glcc_mir::FloatKind::F80 | glcc_mir::FloatKind::F128)) {
                    panic!("glcc native backend: {ty:?} parameter is not yet supported on ppc64");
                }
                if fp_used < regs::VEC_ARG_REGS.len() {
                    ParamLoc::Reg(regs::VEC_ARG_REGS[fp_used])
                } else {
                    ParamLoc::Stack
                }
            }
            Ty::Vector { .. } => {
                // `fp_used` carries the vector counter for vector
                // parameters (the trait has two budgets; PPC64 sees
                // three register files). Callers pass accordingly.
                if fp_used < regs::VMX_ARG_REGS.len() {
                    ParamLoc::Reg(regs::VMX_ARG_REGS[fp_used])
                } else {
                    ParamLoc::Stack
                }
            }
            Ty::BuiltinVaList { .. } | Ty::Array { .. } => {
                if gp_used < regs::ARG_REGS.len() {
                    ParamLoc::Reg(regs::ARG_REGS[gp_used])
                } else {
                    ParamLoc::Stack
                }
            }
            // Aggregates go in consecutive GPRs (r3+slot..) for as
            // many doubleword chunks as slots remain (up to eight);
            // any remaining chunks continue in the stack slots.
            // Callers must check for a partial `Regs` result
            // (n < chunks) and spill the rest.
            Ty::Struct { .. } | Ty::WideInt { .. } => {
                let chunks = ty.size_bytes().div_ceil(8) as usize;
                if chunks == 0 {
                    return ParamLoc::Regs([regs::ARG_REGS[0]; 8], 0);
                }
                let avail = regs::ARG_REGS.len().saturating_sub(gp_used);
                // Xenon's small power-of-two aggregates ride in one
                // GP register (right-justified), like scalars.
                if self.flavor == Flavor::Xenon && matches!(ty.size_bytes(), 1 | 2 | 4 | 8) {
                    return if avail == 0 {
                        ParamLoc::Stack
                    } else {
                        ParamLoc::Regs([regs::ARG_REGS[gp_used]; 8], 1)
                    };
                }
                if avail == 0 {
                    ParamLoc::Stack
                } else {
                    let n = chunks.min(avail);
                    let mut pregs = [regs::ARG_REGS[0]; 8];
                    for i in 0..n {
                        pregs[i] = regs::ARG_REGS[gp_used + i];
                    }
                    ParamLoc::Regs(pregs, n as u8)
                }
            }
            _ => panic!("glcc native backend: parameter type {ty:?} not yet supported"),
        }
    }

    fn arg_regs(&self) -> &'static [PReg] {
        regs::ARG_REGS
    }

    fn vec_arg_regs(&self) -> &'static [PReg] {
        regs::VEC_ARG_REGS
    }

    fn ret_reg(&self) -> PReg {
        PReg::gpr(3)
    }

    fn vec_ret_reg(&self) -> PReg {
        PReg::vec(1)
    }

    fn vmx_ret_reg(&self) -> PReg {
        regs::VMX_RET
    }

    fn caller_saved(&self) -> &'static [PReg] {
        regs::ALL_CALLER_SAVED
    }

    fn emit_prologue(&self, f: &mut MFunction) {
        let saved = used_callee_saved(f);
        let sp = PReg::gpr(regs::SP);
        let fp = PReg::gpr(regs::R31);
        // fp is the caller's SP (the frame's top edge); the frame grows
        // below it. Sixteen extra bytes at the bottom hold the back
        // chain and keep the SP 16-byte aligned.
        let total = f.frame.frame_size as i64 + 16;
        let mut pre = Vec::new();
        pre.push(MInst::new(op_id(Op::MfLr), Width::W64, vec![Operand::Reg(Reg::P(PReg::gpr(regs::R0)))]));
        pre.push(MInst::new(
            crate::machine::OpId::MOVE,
            Width::W64,
            vec![Operand::Reg(Reg::P(PReg::gpr(regs::CALL_SCRATCH))), Operand::Reg(Reg::P(fp))],
        ));
        pre.push(MInst::new(crate::machine::OpId::MOVE, Width::W64, vec![Operand::Reg(Reg::P(fp)), Operand::Reg(Reg::P(sp))]));
        pre.push(add_i(sp, sp, -total));
        // ELFv1: the caller's linkage area is at fp+0..fp+47, so LR
        // is saved at fp+16. Xenon (MSVC): LR is saved at fp-8,
        // before the frame allocation, and the old frame pointer
        // sits below it at fp-16.
        let xenon = self.flavor == Flavor::Xenon;
        pre.push(store_preg(regs::R0, fp, if xenon { -8 } else { 16 }));
        pre.push(store_preg(regs::R31, sp, 0));
        // r2 is the ELFv1 TOC pointer and nonvolatile; calls through
        // the PLT (or an ELFv1 descriptor) replace it. We do not use a
        // TOC, but our caller might, so park it in the bottom pad.
        pre.push(store_preg(regs::TOC, sp, 8));
        // Old r31 lives in the gap just below fp (below LR on Xenon).
        pre.push(store_preg(regs::CALL_SCRATCH, fp, if xenon { -16 } else { -8 }));
        for (preg, disp) in save_layout(&saved, xenon).1 {
            let (op, width) = match preg.class {
                crate::machine::RegClass::Vmx => (Op::VStore, Width::W128),
                crate::machine::RegClass::Vec => (Op::FStore, Width::W64),
                crate::machine::RegClass::Gpr => (Op::Store, Width::W64),
            };
            pre.push(MInst::new(op_id(op), width, vec![Operand::Reg(Reg::P(preg)), Operand::Mem(fp_mem(fp, disp))]));
        }
        f.blocks[0].insts.splice(0..0, pre);
    }

    fn insert_epilogues(&self, f: &mut MFunction) {
        let saved = used_callee_saved(f);
        let xenon = self.flavor == Flavor::Xenon;
        let sp = PReg::gpr(regs::SP);
        let fp = PReg::gpr(regs::R31);
        for block in &mut f.blocks {
            for i in 0..block.insts.len() {
                if block.insts[i].op != crate::machine::OpId::RET {
                    continue;
                }
                let mut restore: Vec<MInst> = Vec::new();
                for (preg, disp) in save_layout(&saved, xenon).1.iter().rev() {
                    let (op, width) = match preg.class {
                        crate::machine::RegClass::Vmx => (Op::VLoad, Width::W128),
                        crate::machine::RegClass::Vec => (Op::FLoad, Width::W64),
                        crate::machine::RegClass::Gpr => (Op::Load, Width::W64),
                    };
                    restore.push(MInst::new(op_id(op), width, vec![Operand::Reg(Reg::P(*preg)), Operand::Mem(fp_mem(fp, *disp))]));
                }
                // LR and the old fp live in the linkage/gap area
                // (below fp on Xenon, see the prologue).
                restore.push(MInst::new(
                    op_id(Op::Load),
                    Width::W64,
                    vec![Operand::Reg(Reg::P(PReg::gpr(regs::R0))), Operand::Mem(fp_mem(fp, if xenon { -8 } else { 16 }))],
                ));
                restore.push(MInst::new(
                    op_id(Op::Load),
                    Width::W64,
                    vec![Operand::Reg(Reg::P(PReg::gpr(regs::CALL_SCRATCH))), Operand::Mem(fp_mem(fp, if xenon { -16 } else { -8 }))],
                ));
                restore.push(MInst::new(
                    op_id(Op::Load),
                    Width::W64,
                    vec![Operand::Reg(Reg::P(PReg::gpr(regs::TOC))), Operand::Mem(fp_mem(sp, 8))],
                ));
                restore.push(MInst::new(op_id(Op::MtLr), Width::W64, vec![Operand::Reg(Reg::P(PReg::gpr(regs::R0)))]));
                restore.push(MInst::new(crate::machine::OpId::MOVE, Width::W64, vec![Operand::Reg(Reg::P(sp)), Operand::Reg(Reg::P(fp))]));
                restore.push(MInst::new(
                    crate::machine::OpId::MOVE,
                    Width::W64,
                    vec![Operand::Reg(Reg::P(fp)), Operand::Reg(Reg::P(PReg::gpr(regs::CALL_SCRATCH)))],
                ));
                block.insts.splice(i..i, restore);
                break;
            }
        }
    }
}

pub(crate) fn fp_mem(base: PReg, disp: i64) -> crate::machine::MemOperand {
    crate::machine::MemOperand {
        base: Some(Reg::P(base)),
        index: None,
        scale: 0,
        disp,
        sym: None,
    }
}

fn store_preg(src: u8, base: PReg, disp: i64) -> MInst {
    MInst::new(op_id(Op::Store), Width::W64, vec![Operand::Reg(Reg::P(PReg::gpr(src))), Operand::Mem(fp_mem(base, disp))])
}

fn add_i(d: PReg, a: PReg, imm: i64) -> MInst {
    MInst::new(op_id(Op::AddI), Width::W64, vec![Operand::Reg(Reg::P(d)), Operand::Reg(Reg::P(a)), Operand::Imm(imm)])
}

/// Layout of the callee-saved store area below the frame pointer:
/// `(save_area_bytes, [(preg, disp)])` with displacements from `fp`
/// (old r31 lives at fp-8). VMX registers get 16-byte slots; the
/// rest 8-byte slots, each aligned to its size. Xenon starts the
/// saves at fp-24, below its saved-LR (fp-8) and old-fp (fp-16)
/// slots; the returned byte count excludes those two slots (the
/// frame layout reserves them via `extra_frame_bytes`).
pub(crate) fn save_layout(saved: &[PReg], xenon: bool) -> (u32, Vec<(PReg, i64)>) {
    let start: i64 = if xenon { 24 } else { 16 };
    let mut off: i64 = start;
    let mut slots = Vec::with_capacity(saved.len());
    for preg in saved {
        let size: i64 = if preg.class == crate::machine::RegClass::Vmx { 16 } else { 8 };
        off = (off + size - 1) / size * size;
        slots.push((*preg, -off));
        off += size;
    }
    ((off - start) as u32, slots)
}

pub(crate) fn used_callee_saved(f: &MFunction) -> Vec<PReg> {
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

/// Number of 8-byte slots an aggregate occupies in the old-style
/// parameter area.
pub(crate) fn aggregate_slots(ty: &Ty) -> usize {
    ty.size_bytes().div_ceil(8) as usize
}

/// Base displacement (from the caller's SP) of parameter slot
/// `slot` in the unified parameter area: slots start right after
/// the linkage area (48 bytes on ELFv1, 16 on Xenon) and count
/// every argument in declaration order, integer and float alike,
/// so a stack-passed argument's slot depends on its position, not
/// on how many registers of its class were available (verified
/// against ppu-lv2-gcc, clang's ELFv1 output for a 14th `double`
/// at SP+152, and XDK `cl.exe` output where the 10th integer
/// argument lands at SP+92).
pub(crate) fn param_slot_disp(slot: usize, xenon: bool) -> i64 {
    (if xenon { 16 } else { 48 }) + 8 * slot as i64
}

/// Displacement of a scalar argument in its slot: values narrower
/// than a doubleword sit in the slot's low bytes (big-endian), so
/// a 4-byte `long` on PS3 lives at slot+4 while a Linux 8-byte
/// `long` fills the slot.
pub(crate) fn scalar_slot_disp(slot: usize, size_bytes: u64, xenon: bool) -> i64 {
    param_slot_disp(slot, xenon) + (8 - size_bytes.min(8)) as i64
}

/// Round `slot` up to the parameter's alignment in slot units
/// (16-byte-aligned vectors and aggregates start on even slots).
pub(crate) fn param_slot_pad(slot: usize, ty: &Ty) -> usize {
    let a = (glcc_mir::ty::ty_align(ty) / 8).max(1) as usize;
    slot.div_ceil(a) * a
}
