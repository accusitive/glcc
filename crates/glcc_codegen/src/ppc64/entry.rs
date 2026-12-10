use glcc_mir::{FloatKind, Function, Ty, Value};

use crate::isa::{ParamLoc, RetLoc};
use crate::machine::{MInst, OpId, Operand, PReg, Reg, VReg, Width};
use crate::sel::{FuncSel, value_width};

use super::abi;
use super::mem::copy_bytes;
use super::regs;
use super::tables::{Op, op_id};

enum Deferred {
    StorePiece {
        src: VReg,
        class: crate::machine::RegClass,
        slot: u32,
        off: i64,
        shift_bits: i64,
    },
    LoadScalar {
        dst: VReg,
        ty: Ty,
        disp: i64,
    },
    CopyStack {
        slot: u32,
        disp: i64,
        off: i64,
        len: u64,
        align: u64,
    },
    VariadicAggregate {
        slot: u32,
        start: i64,
        chunks: usize,
    },
}

pub(super) fn entry(sel: &mut FuncSel, mir: &Function) -> bool {
    let sret = matches!(sel.isa.abi().ret_loc(&mir.sig.ret), RetLoc::Memory);
    let params: Vec<Value> = mir.blocks[mir.entry].params.clone();
    if sret {
        let vr = sel.alloc_vreg();
        sel.emit(MInst::new(
            OpId::MOVE,
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(vr)), Operand::Reg(Reg::P(PReg::gpr(3)))],
        ));
        sel.sret_loc = Some(vr);
    }

    let mut deferred = Vec::new();
    let mut gp_pins: Vec<(usize, VReg)> = Vec::new();
    if mir.sig.variadic {
        // Spill r3-r10 into the caller-provided parameter area at fp+48
        // so the pointer-based va_list can walk every slot.
        for k in 0..regs::ARG_REGS.len() {
            let vr = sel.alloc_vreg();
            sel.emit(MInst::new(
                OpId::MOVE,
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(vr)), Operand::Reg(Reg::P(regs::ARG_REGS[k]))],
            ));
            gp_pins.push((k, vr));
        }
        let mut final_slot = variadic_params(sel, mir, &params, sret, &mut deferred);
        // Functions fetching vector `va_arg`s start the anonymous
        // area on a 16-byte boundary (even slot); scalar-only
        // variadics keep the unrounded slot (see ppu-lv2-gcc dumps
        // for f1/vsum in docs/ps3.md).
        let fetches_vector = mir
            .insts
            .iter()
            .any(|i| matches!(&i.kind, glcc_mir::InstKind::VaArg { .. }) && i.result.is_some_and(|r| super::vmx::is_vector(&mir.values[r].ty)));
        if fetches_vector {
            final_slot = final_slot.div_ceil(2) * 2;
        }
        sel.va_overflow_disp = abi::param_slot_disp(final_slot, sel.isa.xenon());
    } else {
        ordinary_params(sel, mir, &params, sret, &mut deferred);
    }

    // The pins above are one parallel move set. Stores and stack loads
    // only run after it has resolved to the final registers.
    sel.emit(MInst::new(OpId::NOP, Width::W64, smallvec::smallvec![]));
    for (k, vr) in gp_pins {
        sel.emit(MInst::new(
            op_id(Op::Store),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(vr)), Operand::Mem(mem(regs::R31, abi::param_slot_disp(k, sel.isa.xenon()))),],
        ));
    }
    for item in deferred {
        match item {
            Deferred::StorePiece {
                src,
                class,
                slot,
                off,
                shift_bits,
            } => {
                let dst = crate::machine::MemOperand {
                    base: Some(Reg::FI(slot)),
                    index: None,
                    scale: 0,
                    disp: off,
                    sym: None,
                };
                // A ≤8-byte aggregate arrives right-justified in its
                // register; shift it to the high bytes so the home
                // slot holds the plain memory image field loads read.
                let src = if shift_bits > 0 {
                    let tmp = sel.alloc_vreg_class(class);
                    sel.emit(MInst::new(
                        op_id(Op::ShlI),
                        Width::W64,
                        smallvec::smallvec![Operand::Reg(Reg::V(tmp)), Operand::Reg(Reg::V(src)), Operand::Imm(shift_bits)],
                    ));
                    tmp
                } else {
                    src
                };
                let (op, width) = if class == crate::machine::RegClass::Vec {
                    (Op::FStore, Width::W64)
                } else {
                    (Op::Store, Width::W64)
                };
                sel.emit(MInst::new(op_id(op), width, smallvec::smallvec![Operand::Reg(Reg::V(src)), Operand::Mem(dst)]));
            }
            Deferred::LoadScalar { dst, ty, disp } => {
                let is_float = matches!(ty, Ty::Float(_));
                let (op, width) = if super::vmx::is_vector(&ty) {
                    (Op::VLoad, Width::W128)
                } else if is_float {
                    (Op::FLoad, if matches!(ty, Ty::Float(FloatKind::F64)) { Width::W64 } else { Width::W32 })
                } else {
                    (Op::Load, value_width(&ty))
                };
                sel.emit(MInst::new(
                    op_id(op),
                    width,
                    smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(mem(regs::R31, disp))],
                ));
            }
            Deferred::CopyStack { slot, disp, off, len, align } => {
                let src = mem(regs::R31, disp);
                let dst = crate::machine::MemOperand {
                    base: Some(Reg::FI(slot)),
                    index: None,
                    scale: 0,
                    disp: off,
                    sym: None,
                };
                copy_bytes(sel, &dst, &src, len, align);
            }
            Deferred::VariadicAggregate { slot, start, chunks } => {
                for c in 0..chunks {
                    let tmp = sel.alloc_vreg();
                    let disp = start + 8 * c as i64;
                    sel.emit(MInst::new(
                        op_id(Op::Load),
                        Width::W64,
                        smallvec::smallvec![Operand::Reg(Reg::V(tmp)), Operand::Mem(mem(regs::R31, disp))],
                    ));
                    let dst = crate::machine::MemOperand {
                        base: Some(Reg::FI(slot)),
                        index: None,
                        scale: 0,
                        disp: 8 * c as i64,
                        sym: None,
                    };
                    sel.emit(MInst::new(op_id(Op::Store), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(tmp)), Operand::Mem(dst)]));
                }
            }
        }
    }
    true
}

fn mem(base: u8, disp: i64) -> crate::machine::MemOperand {
    crate::machine::MemOperand {
        base: Some(Reg::P(PReg::gpr(base))),
        index: None,
        scale: 0,
        disp,
        sym: None,
    }
}

fn piece_shift_bits(total: u64) -> i64 {
    if total <= 8 { (8 - total) as i64 * 8 } else { 0 }
}

fn ordinary_params(sel: &mut FuncSel, mir: &Function, params: &[Value], sret: bool, deferred: &mut Vec<Deferred>) {
    let mut stack: Vec<(Value, Ty, i64)> = Vec::new();
    let mut fp = 0usize;
    let mut vmx = 0usize;
    let mut slot = sret as usize;
    for &p in params {
        let ty = mir.values[p].ty.clone();
        slot = abi::param_slot_pad(slot, &ty);
        let budget = if super::vmx::is_vector(&ty) { vmx } else { fp };
        match sel.isa.abi().param_loc(slot, budget, &ty) {
            ParamLoc::Stack => {
                let disp = if ty.is_aggregate() {
                    abi::param_slot_disp(slot, sel.isa.xenon())
                } else {
                    abi::scalar_slot_disp(slot, ty.size_bytes(), sel.isa.xenon())
                };
                stack.push((p, ty.clone(), disp));
                slot += if super::vmx::is_vector(&ty) {
                    2
                } else if ty.is_aggregate() {
                    abi::aggregate_slots(&ty).max(1)
                } else {
                    1
                };
            }
            ParamLoc::Reg(preg) => {
                match preg.class {
                    crate::machine::RegClass::Vec => fp += 1,
                    crate::machine::RegClass::Vmx => vmx += 1,
                    crate::machine::RegClass::Gpr => {}
                }
                slot += if super::vmx::is_vector(&ty) { 2 } else { 1 };
            }
            ParamLoc::Regs(pregs, n) => {
                for preg in pregs.iter().take(n as usize) {
                    if preg.class == crate::machine::RegClass::Vec {
                        fp += 1;
                    }
                }
                slot += abi::aggregate_slots(&ty);
            }
        }
    }

    fp = 0;
    vmx = 0;
    slot = sret as usize;
    for &p in params {
        let ty = mir.values[p].ty.clone();
        slot = abi::param_slot_pad(slot, &ty);
        let budget = if super::vmx::is_vector(&ty) { vmx } else { fp };
        match sel.isa.abi().param_loc(slot, budget, &ty) {
            ParamLoc::Reg(preg) => {
                let vr = sel.value_vreg(mir, p);
                sel.emit(MInst::new(
                    OpId::MOVE,
                    Width::W64,
                    smallvec::smallvec![Operand::Reg(Reg::V(vr)), Operand::Reg(Reg::P(preg))],
                ));
                match preg.class {
                    crate::machine::RegClass::Vec => fp += 1,
                    crate::machine::RegClass::Vmx => vmx += 1,
                    crate::machine::RegClass::Gpr => {}
                }
                slot += if super::vmx::is_vector(&ty) { 2 } else { 1 };
            }
            ParamLoc::Regs(pregs, n) => {
                // Pieces are moved a whole doubleword at a time, so the
                // home slot is rounded up to keep the last store inside.
                let size = ty.size_bytes().next_multiple_of(8).max(8) as u32;
                let home = sel.slot(size, glcc_mir::ty::ty_align(&ty).max(1).max(8) as u32);
                sel.set_slot(p, home);
                for (i, preg) in pregs.iter().take(n as usize).enumerate() {
                    let tmp = sel.alloc_vreg_class(preg.class);
                    sel.emit(MInst::new(
                        OpId::MOVE,
                        Width::W64,
                        smallvec::smallvec![Operand::Reg(Reg::V(tmp)), Operand::Reg(Reg::P(*preg))],
                    ));
                    deferred.push(Deferred::StorePiece {
                        src: tmp,
                        class: preg.class,
                        slot: home,
                        off: 8 * i as i64,
                        shift_bits: piece_shift_bits(ty.size_bytes()),
                    });
                    if preg.class == crate::machine::RegClass::Vec {
                        fp += 1;
                    }
                }
                let chunks = abi::aggregate_slots(&ty);
                if (n as usize) < chunks {
                    deferred.push(Deferred::CopyStack {
                        slot: home,
                        disp: abi::param_slot_disp(slot + n as usize, sel.isa.xenon()),
                        off: 8 * n as i64,
                        len: ty.size_bytes() - 8 * n as u64,
                        align: glcc_mir::ty::ty_align(&ty).max(1).max(8) as u64,
                    });
                }
                slot += chunks;
            }
            ParamLoc::Stack => {}
        }
    }

    for (p, ty, disp) in stack {
        if ty.is_aggregate() {
            let slot = sel.slot(ty.size_bytes().max(1) as u32, glcc_mir::ty::ty_align(&ty).max(1).max(8) as u32);
            sel.set_slot(p, slot);
            deferred.push(Deferred::CopyStack {
                slot,
                disp,
                off: 0,
                len: ty.size_bytes(),
                align: glcc_mir::ty::ty_align(&ty).max(1).max(8) as u64,
            });
        } else {
            let vr = sel.value_vreg(mir, p);
            deferred.push(Deferred::LoadScalar { dst: vr, ty, disp });
        }
    }
}

/// Old-style variadic parameters occupy contiguous doubleword slots;
/// floats also arrive in FPRs, but va_arg reads the slot copy.
fn variadic_params(sel: &mut FuncSel, mir: &Function, params: &[Value], sret: bool, deferred: &mut Vec<Deferred>) -> usize {
    let mut slot = sret as usize;
    let mut fp = 0usize;
    let mut vmx = 0usize;
    for &p in params {
        let ty = mir.values[p].ty.clone();
        slot = abi::param_slot_pad(slot, &ty);
        if super::vmx::is_vector(&ty) {
            let vr = sel.value_vreg(mir, p);
            if vmx < regs::VMX_ARG_REGS.len() {
                let preg = regs::VMX_ARG_REGS[vmx];
                vmx += 1;
                sel.emit(MInst::new(
                    OpId::MOVE,
                    Width::W128,
                    smallvec::smallvec![Operand::Reg(Reg::V(vr)), Operand::Reg(Reg::P(preg))],
                ));
            } else {
                deferred.push(Deferred::LoadScalar {
                    dst: vr,
                    ty: ty.clone(),
                    disp: abi::param_slot_disp(slot, sel.isa.xenon()),
                });
            }
            slot += 2;
            continue;
        }
        let chunks = abi::aggregate_slots(&ty).max(1);
        if ty.is_aggregate() {
            let start = abi::param_slot_disp(slot, sel.isa.xenon());
            let slot_idx = sel.slot(ty.size_bytes().next_multiple_of(8).max(8) as u32, glcc_mir::ty::ty_align(&ty).max(1).max(8) as u32);
            sel.set_slot(p, slot_idx);
            let in_regs = if slot < 8 { (8 - slot).min(chunks) } else { 0 };
            if in_regs > 0 {
                for c in 0..in_regs {
                    let tmp = sel.alloc_vreg();
                    sel.emit(MInst::new(
                        OpId::MOVE,
                        Width::W64,
                        smallvec::smallvec![Operand::Reg(Reg::V(tmp)), Operand::Reg(Reg::P(PReg::gpr(3 + (slot + c) as u8)))],
                    ));
                    deferred.push(Deferred::StorePiece {
                        src: tmp,
                        class: crate::machine::RegClass::Gpr,
                        slot: slot_idx,
                        off: 8 * c as i64,
                        shift_bits: piece_shift_bits(ty.size_bytes()),
                    });
                }
            }
            if in_regs == 0 {
                deferred.push(Deferred::VariadicAggregate { slot: slot_idx, start, chunks });
            } else if in_regs < chunks {
                deferred.push(Deferred::CopyStack {
                    slot: slot_idx,
                    disp: abi::param_slot_disp(slot + in_regs, sel.isa.xenon()),
                    off: 8 * in_regs as i64,
                    len: ty.size_bytes() - 8 * in_regs as u64,
                    align: glcc_mir::ty::ty_align(&ty).max(1).max(8) as u64,
                });
            }
            slot += chunks;
            continue;
        }

        let is_float = matches!(ty, Ty::Float(_));
        let vr = sel.value_vreg(mir, p);
        if slot < 8 && (!is_float || fp < regs::VEC_ARG_REGS.len()) {
            let preg = if is_float {
                let p = regs::VEC_ARG_REGS[fp];
                fp += 1;
                p
            } else {
                PReg::gpr(3 + slot as u8)
            };
            sel.emit(MInst::new(
                OpId::MOVE,
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(vr)), Operand::Reg(Reg::P(preg))],
            ));
        } else {
            deferred.push(Deferred::LoadScalar {
                dst: vr,
                ty: ty.clone(),
                disp: abi::scalar_slot_disp(slot, ty.size_bytes(), sel.isa.xenon()),
            });
        }
        slot += 1;
    }
    slot
}
