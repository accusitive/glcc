use glcc_mir::{FloatKind, Function, Ty, Value};

use crate::isa::{ParamLoc, RetLoc};
use crate::machine::{MInst, OpId, Operand, PReg, Reg, VReg, Width};
use crate::sel::{FuncSel, value_width};

use super::abi;
use super::mem::copy_bytes;
use super::regs;
use super::tables::{Op, op_id};

enum Deferred {
    StorePiece { src: VReg, class: crate::machine::RegClass, slot: u32, off: i64 },
    LoadScalar { dst: VReg, ty: Ty, disp: i64 },
    CopyStack { slot: u32, disp: i64, len: u64, align: u64 },
    VariadicAggregate { slot: u32, start: i64, chunks: usize },
}

pub(super) fn entry(sel: &mut FuncSel, mir: &Function) -> bool {
    let sret = matches!(sel.isa.abi().ret_loc(&mir.sig.ret), RetLoc::Memory);
    let params: Vec<Value> = mir.blocks[mir.entry].params.clone();
    let named = params.len();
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
        sel.va_overflow_disp = (48 + 8 * ((sret as usize) + named)) as i64;
        variadic_params(sel, mir, &params, sret, &mut deferred);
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
            smallvec::smallvec![Operand::Reg(Reg::V(vr)), Operand::Mem(mem(regs::R31, (48 + 8 * k) as i64)),],
        ));
    }
    for item in deferred {
        match item {
            Deferred::StorePiece { src, class, slot, off } => {
                let dst = crate::machine::MemOperand {
                    base: Some(Reg::FI(slot)),
                    index: None,
                    scale: 0,
                    disp: off,
                    sym: None,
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
                let (op, width) = if is_float {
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
            Deferred::CopyStack { slot, disp, len, align } => {
                let src = mem(regs::R31, disp);
                let dst = crate::machine::MemOperand {
                    base: Some(Reg::FI(slot)),
                    index: None,
                    scale: 0,
                    disp: 0,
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

fn ordinary_params(sel: &mut FuncSel, mir: &Function, params: &[Value], sret: bool, deferred: &mut Vec<Deferred>) {
    let mut stack_off = 0i64;
    let mut stack: Vec<(Value, Ty, i64)> = Vec::new();
    let mut gp = sret as usize;
    let mut fp = 0usize;
    for &p in params {
        let ty = mir.values[p].ty.clone();
        match sel.isa.abi().param_loc(gp, fp, &ty) {
            ParamLoc::Stack => {
                let align = glcc_mir::ty::ty_align(&ty).max(1).max(8) as i64;
                stack_off = (stack_off + align - 1) / align * align;
                let rounded = ty.size_bytes().next_multiple_of(8) as i64;
                stack.push((p, ty, stack_off));
                stack_off += rounded;
            }
            ParamLoc::Reg(preg) => match preg.class {
                crate::machine::RegClass::Gpr => gp += 1,
                crate::machine::RegClass::Vec => fp += 1,
            },
            ParamLoc::Regs(pregs, n) => {
                for preg in pregs.iter().take(n as usize) {
                    match preg.class {
                        crate::machine::RegClass::Gpr => gp += 1,
                        crate::machine::RegClass::Vec => fp += 1,
                    }
                }
            }
        }
    }

    gp = sret as usize;
    fp = 0;
    for &p in params {
        let ty = mir.values[p].ty.clone();
        match sel.isa.abi().param_loc(gp, fp, &ty) {
            ParamLoc::Reg(preg) => {
                let vr = sel.value_vreg(mir, p);
                sel.emit(MInst::new(
                    OpId::MOVE,
                    Width::W64,
                    smallvec::smallvec![Operand::Reg(Reg::V(vr)), Operand::Reg(Reg::P(preg))],
                ));
                match preg.class {
                    crate::machine::RegClass::Gpr => gp += 1,
                    crate::machine::RegClass::Vec => fp += 1,
                }
            }
            ParamLoc::Regs(pregs, n) => {
                // Pieces are moved a whole doubleword at a time, so the
                // home slot is rounded up to keep the last store inside.
                let size = ty.size_bytes().next_multiple_of(8).max(8) as u32;
                let slot = sel.slot(size, glcc_mir::ty::ty_align(&ty).max(1).max(8) as u32);
                sel.set_slot(p, slot);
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
                        slot,
                        off: 8 * i as i64,
                    });
                    match preg.class {
                        crate::machine::RegClass::Gpr => gp += 1,
                        crate::machine::RegClass::Vec => fp += 1,
                    }
                }
            }
            ParamLoc::Stack => {}
        }
    }

    for (p, ty, off) in stack {
        let disp = 112 + off;
        if ty.is_aggregate() {
            let slot = sel.slot(ty.size_bytes().max(1) as u32, glcc_mir::ty::ty_align(&ty).max(1).max(8) as u32);
            sel.set_slot(p, slot);
            deferred.push(Deferred::CopyStack {
                slot,
                disp,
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
fn variadic_params(sel: &mut FuncSel, mir: &Function, params: &[Value], sret: bool, deferred: &mut Vec<Deferred>) {
    let mut slot = sret as usize;
    let mut fp = 0usize;
    for &p in params {
        let ty = mir.values[p].ty.clone();
        let chunks = abi::aggregate_slots(&ty).max(1);
        if ty.is_aggregate() {
            let start = slot_stack_off(slot);
            let slot_idx = sel.slot(ty.size_bytes().next_multiple_of(8).max(8) as u32, glcc_mir::ty::ty_align(&ty).max(1).max(8) as u32);
            sel.set_slot(p, slot_idx);
            if slot + chunks <= 8 {
                for c in 0..chunks {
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
                    });
                }
            } else {
                deferred.push(Deferred::VariadicAggregate { slot: slot_idx, start, chunks });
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
                ty,
                disp: slot_stack_off(slot),
            });
        }
        slot += 1;
    }
}

fn slot_stack_off(slot: usize) -> i64 {
    112 + 8 * slot.saturating_sub(8) as i64
}
