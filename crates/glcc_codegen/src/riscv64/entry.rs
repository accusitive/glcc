use glcc_mir::{Function, Ty, Value};

use crate::isa::{ParamLoc, RetLoc};
use crate::machine::{MInst, OpId, Operand, PReg, Reg, Width};
use crate::sel::{FuncSel, value_width};

use super::helpers::float_width;
use super::mem::copy_bytes;
use super::regs;
use super::tables::{Op, op_id};

/// Entry prelude: pin register parameters out of the ABI registers
/// (one parallel move set), copy stack parameters home, and — for
/// variadic definitions — spill a0-a7 into the save area at
/// FP+16..FP+80 that `va_start` cursors walk.
/// Number of leading GP-register chunks for a boundary aggregate
/// (first chunks in registers, the rest on the stack), when the
/// aggregate does not fit in the remaining GP registers.
fn split_reg_chunks(gp: usize, ty: &glcc_mir::Ty) -> Option<usize> {
    if !matches!(ty, Ty::Struct { .. }) || ty.size_bytes() > 16 || gp >= regs::ARG_REGS.len() {
        return None;
    }
    let chunks = ty.size_bytes().div_ceil(8).max(1) as usize;
    if gp + chunks > regs::ARG_REGS.len() {
        Some(regs::ARG_REGS.len() - gp)
    } else {
        None
    }
}

pub(super) fn entry(sel: &mut FuncSel, mir: &Function) -> bool {
    let base = sel.isa.abi().incoming_stack_base();
    // Memory-class returns take the hidden out-pointer in a0, which
    // consumes the first GP argument slot.
    let gp_init = if matches!(sel.isa.abi().ret_loc(&mir.sig.ret), RetLoc::Memory) { 1usize } else { 0usize };
    if gp_init == 1 {
        let vr = sel.alloc_vreg();
        sel.emit(MInst::new(
            OpId::MOVE,
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(vr)), Operand::Reg(Reg::P(sel.isa.abi().sret_reg()))],
        ));
        sel.sret_loc = Some(vr);
    }
    // Pre-pass: stack offsets in signature order.
    // (param, type, stack offset, byte offset within the value, byte length)
    let mut stack_params: Vec<(Value, glcc_mir::Ty, i64, i64, u64)> = Vec::new();
    let (mut gp, mut fp) = (gp_init, 0usize);
    let (gp_init_saved, fp_init_saved) = (gp, fp);
    let mut stack_off = 0i64;
    for &p in mir.blocks[mir.entry].params.iter() {
        let ty = mir.values[p].ty.clone();
        if let Some(reg_chunks) = split_reg_chunks(gp, &ty) {
            let align = glcc_mir::ty::ty_align(&ty).max(1).max(8) as i64;
            stack_off = (stack_off + align - 1) / align * align;
            let tail = ty.size_bytes() - (reg_chunks as u64) * 8;
            stack_params.push((p, ty.clone(), stack_off, (reg_chunks as i64) * 8, tail));
            stack_off += tail.next_multiple_of(8) as i64;
            gp = regs::ARG_REGS.len();
            continue;
        }
        match sel.isa.abi().param_loc(gp, fp, &ty) {
            ParamLoc::Stack => {
                let align = glcc_mir::ty::ty_align(&ty).max(1).max(8) as i64;
                stack_off = (stack_off + align - 1) / align * align;
                stack_params.push((p, ty.clone(), stack_off, 0, ty.size_bytes()));
                stack_off += ty.size_bytes().next_multiple_of(8) as i64;
            }
            ParamLoc::Reg(preg) => match preg.class {
                crate::machine::RegClass::Gpr => gp += 1,
                crate::machine::RegClass::Vec | crate::machine::RegClass::Vmx => fp += 1,
            },
            ParamLoc::Regs(pregs, n) => {
                for preg in pregs.iter().take(n as usize) {
                    match preg.class {
                        crate::machine::RegClass::Gpr => gp = regs::ARG_REGS.iter().position(|r| r.hw == preg.hw).map(|i| i + 1).unwrap_or(gp + 1),
                        crate::machine::RegClass::Vec | crate::machine::RegClass::Vmx => fp += 1,
                    }
                }
            }
        }
    }
    (gp, fp) = (gp_init_saved, fp_init_saved);
    let _ = (gp_init_saved, fp_init_saved);

    // Pin pass.
    let mut piece_stores: Vec<(crate::machine::VReg, u32, u64)> = Vec::new();
    let mut gp_named = gp; // slots consumed incl. the sret slot
    for &p in mir.blocks[mir.entry].params.iter() {
        let ty = mir.values[p].ty.clone();
        if let Some(reg_chunks) = split_reg_chunks(gp, &ty) {
            let slot = sel.slot(ty.size_bytes().next_multiple_of(8).max(1) as u32, glcc_mir::ty::ty_align(&ty).max(1).max(8) as u32);
            sel.set_slot(p, slot);
            for i in 0..reg_chunks {
                let pv = sel.alloc_vreg_class(crate::machine::RegClass::Gpr);
                sel.emit(MInst::new(
                    OpId::MOVE,
                    Width::W64,
                    smallvec::smallvec![Operand::Reg(Reg::V(pv)), Operand::Reg(Reg::P(regs::ARG_REGS[gp]))],
                ));
                piece_stores.push((pv, slot, (i as u64) * 8));
                gp += 1;
            }
            gp_named = gp;
            continue;
        }
        match sel.isa.abi().param_loc(gp, fp, &ty) {
            ParamLoc::Reg(preg) => {
                let vr = sel.value_vreg(mir, p);
                sel.emit(MInst::new(
                    OpId::MOVE,
                    Width::W64,
                    smallvec::smallvec![Operand::Reg(Reg::V(vr)), Operand::Reg(Reg::P(preg))],
                ));
                match preg.class {
                    crate::machine::RegClass::Gpr => gp_named += 1,
                    crate::machine::RegClass::Vec | crate::machine::RegClass::Vmx => fp += 1,
                }
                if preg.class == crate::machine::RegClass::Gpr {
                    gp += 1;
                }
            }
            ParamLoc::Regs(pregs, n) => {
                let slot = sel.slot(ty.size_bytes().next_multiple_of(8).max(1) as u32, glcc_mir::ty::ty_align(&ty).max(1).max(8) as u32);
                sel.set_slot(p, slot);
                for (i, preg) in pregs.iter().take(n as usize).enumerate() {
                    let pv = sel.alloc_vreg_class(preg.class);
                    sel.emit(MInst::new(
                        OpId::MOVE,
                        Width::W64,
                        smallvec::smallvec![Operand::Reg(Reg::V(pv)), Operand::Reg(Reg::P(*preg))],
                    ));
                    piece_stores.push((pv, slot, i as u64 * 8));
                    match preg.class {
                        crate::machine::RegClass::Gpr => {
                            gp = regs::ARG_REGS.iter().position(|r| r.hw == preg.hw).map(|x| x + 1).unwrap_or(gp + 1);
                            gp_named = gp;
                        }
                        crate::machine::RegClass::Vec | crate::machine::RegClass::Vmx => fp += 1,
                    }
                }
            }
            ParamLoc::Stack => {}
        }
    }
    // Variadic tail pins: the anonymous a-regs join the same parallel
    // move set so the allocator resolves the whole file at once.
    let mut tail_gp: Vec<(usize, crate::machine::VReg)> = Vec::new();
    let mut tail_fp: Vec<(usize, crate::machine::VReg)> = Vec::new();
    if mir.sig.variadic {
        for k in gp_named..regs::ARG_REGS.len() {
            let vr = sel.alloc_vreg();
            sel.emit(MInst::new(
                OpId::MOVE,
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(vr)), Operand::Reg(Reg::P(regs::ARG_REGS[k]))],
            ));
            tail_gp.push((k, vr));
        }
        // FP argument registers carry no variadic values on RISC-V
        // (psABI passes varargs in GP registers), so there is no FP
        // tail to pin or spill.
    }
    sel.emit(MInst::new(OpId::NOP, Width::W64, smallvec::smallvec![]));
    let _ = tail_fp;
    for (pv, slot, off) in piece_stores {
        let dst = crate::machine::MemOperand {
            base: Some(Reg::FI(slot)),
            index: None,
            scale: 0,
            disp: off as i64,
            sym: None,
        };
        sel.emit(MInst::new(op_id(Op::Store), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(pv)), Operand::Mem(dst)]));
    }
    for (p, ty, off, byte_off, byte_len) in stack_params {
        if ty.is_aggregate() {
            let slot = sel.slot(ty.size_bytes().max(1) as u32, glcc_mir::ty::ty_align(&ty).max(1) as u32);
            sel.set_slot(p, slot);
            let src = crate::machine::MemOperand {
                base: Some(Reg::P(PReg::gpr(regs::FP))),
                index: None,
                scale: 0,
                disp: base + off + byte_off,
                sym: None,
            };
            let dst = crate::machine::MemOperand {
                base: Some(Reg::FI(slot)),
                index: None,
                scale: 0,
                disp: byte_off,
                sym: None,
            };
            copy_bytes(sel, &dst, &src, byte_len, glcc_mir::ty::ty_align(&ty).max(1).max(8) as u64);
        } else {
            let vr = sel.value_vreg(mir, p);
            let is_float = matches!(ty, Ty::Float(_));
            let (op, width) = if is_float { (Op::FLoad, float_width(mir, p)) } else { (Op::Load, value_width(&ty)) };
            sel.emit(MInst::new(
                op_id(op),
                width,
                smallvec::smallvec![
                    Operand::Reg(Reg::V(vr)),
                    Operand::Mem(crate::machine::MemOperand {
                        base: Some(Reg::P(PReg::gpr(regs::FP))),
                        index: None,
                        scale: 0,
                        disp: base + off,
                        sym: None
                    }),
                ],
            ));
        }
    }
    if mir.sig.variadic {
        // Spill every GP argument register into the save area at
        // FP+16+k*8. Named registers were pinned above; re-read them
        // from their pinned vregs (the NOP keeps the parallel move
        // set separate from these stores).
        // (The pinned vregs are the param vregs; collect them again
        // in slot order.)
        let mut saves: Vec<(usize, crate::machine::VReg)> = Vec::new();
        let mut g = gp_init;
        let mut f = 0usize;
        for &p in mir.blocks[mir.entry].params.iter() {
            let ty = mir.values[p].ty.clone();
            if split_reg_chunks(g, &ty).is_some() {
                g = regs::ARG_REGS.len();
                continue;
            }
            match sel.isa.abi().param_loc(g, f, &ty) {
                ParamLoc::Reg(preg) => {
                    if preg.class == crate::machine::RegClass::Gpr {
                        let idx = regs::ARG_REGS.iter().position(|r| r.hw == preg.hw).unwrap_or(g);
                        saves.push((idx, sel.value_vreg(mir, p)));
                        g += 1;
                    } else {
                        f += 1;
                    }
                }
                ParamLoc::Regs(pregs, n) => {
                    for preg in pregs.iter().take(n as usize) {
                        if preg.class == crate::machine::RegClass::Gpr {
                            g = regs::ARG_REGS.iter().position(|r| r.hw == preg.hw).map(|x| x + 1).unwrap_or(g + 1);
                        } else {
                            f += 1;
                        }
                    }
                }
                ParamLoc::Stack => {}
            }
        }
        // The sret slot (a0) when present holds the hidden pointer,
        // not a named argument; it still occupies save slot 0, which
        // va_arg never reads (the cursor starts past it).
        for (k, vr) in saves.iter().chain(tail_gp.iter()) {
            let mem = crate::machine::MemOperand {
                base: Some(Reg::P(PReg::gpr(regs::FP))),
                index: None,
                scale: 0,
                disp: 16 + (*k as i64) * 8,
                sym: None,
            };
            sel.emit(MInst::new(op_id(Op::Store), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(*vr)), Operand::Mem(mem)]));
        }
        sel.va_gp_off = 16 + gp_named as i64 * 8;
    }
    true
}
