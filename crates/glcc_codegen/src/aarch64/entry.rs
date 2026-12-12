use glcc_mir::{Function, Ty, Value};

use crate::isa::{ParamLoc, RetLoc};
use crate::machine::{MInst, OpId, Operand, PReg, Reg, Width};
use crate::sel::{FuncSel, value_width};

use super::helpers::{float_width, piece_stride};
use super::mem::copy_bytes;
use super::regs;
use super::tables::{Op, op_id};

pub(super) fn entry(sel: &mut FuncSel, mir: &Function) -> bool {
    // AAPCS64 variadic definitions spill every register-passed argument
    // into a 192-byte save area (GP at +0, stride 8; VR at +64, stride
    // 16) and seed a 32-byte va_list tag:
    // {__stack, __gr_top, __vr_top, __gr_offs, __vr_offs} with
    // descending signed offsets — negative means registers remain.
    let mut save_slot = 0u32;
    let mut gp_off = 0i64;
    let mut fp_off = 0i64;
    let mut named_stack_bytes = 0i64;
    if mir.sig.variadic {
        save_slot = sel.slot(192, 16);
        sel.va_save_slot = Some(save_slot);
        sel.va_overflow_disp = 16;
    }
    let entry_params: Vec<Value> = mir.blocks[mir.entry].params.clone();
    let mut gp = 0usize;
    let mut fp = 0usize;
    let mut stack_off = 0i64;
    // Memory-class returns take a hidden out-pointer in x8, which does
    // NOT consume one of the x0-x7 argument slots.
    if matches!(sel.isa.abi().ret_loc(&mir.sig.ret), RetLoc::Memory) {
        let vr = sel.alloc_vreg();
        sel.emit(MInst::new(
            OpId::MOVE,
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(vr)), Operand::Reg(Reg::P(PReg::gpr(regs::X8)))],
        ));
        sel.sret_loc = Some(vr);
    }
    // Pre-pass: stack offsets in signature order.
    let mut stack_params: Vec<(Value, glcc_mir::Ty, i64)> = Vec::new();
    let (gp_init, fp_init) = (gp, fp);
    for &p in entry_params.iter() {
        let ty = mir.values[p].ty.clone();
        match sel.isa.abi().param_loc(gp, fp, &ty) {
            ParamLoc::Stack => {
                let align = glcc_mir::ty::ty_align(&ty).max(1).max(8) as i64;
                stack_off = (stack_off + align - 1) / align * align;
                named_stack_bytes = stack_off + ty.size_bytes().next_multiple_of(8) as i64;
                let rounded = ty.size_bytes().next_multiple_of(8) as i64;
                stack_params.push((p, ty, stack_off));
                stack_off += rounded;
            }
            ParamLoc::Reg(preg) => match preg.class {
                crate::machine::RegClass::Gpr => gp += 1,
                crate::machine::RegClass::Vec | crate::machine::RegClass::Vmx => fp += 1,
            },
            ParamLoc::Regs(pregs, n) => {
                for preg in pregs.iter().take(n as usize) {
                    match preg.class {
                        crate::machine::RegClass::Gpr => gp = preg.hw as usize + 1,
                        crate::machine::RegClass::Vec | crate::machine::RegClass::Vmx => fp = preg.hw as usize + 1,
                    }
                }
            }
        }
    }
    gp = gp_init;
    fp = fp_init;
    if mir.sig.variadic {
        sel.va_overflow_disp = 16 + named_stack_bytes;
    }
    // Pin pass: every register-classed parameter moves out of its ABI
    // register as one contiguous run (the allocator resolves it as a
    // parallel set; physical operands are invisible to it).
    let mut piece_stores: Vec<(crate::machine::VReg, crate::machine::RegClass, u64, u32, u64, bool)> = Vec::new();
    let mut gp_save: Vec<(i64, crate::machine::VReg)> = Vec::new();
    let mut fp_save: Vec<(i64, crate::machine::VReg)> = Vec::new();
    for &p in entry_params.iter() {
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
                    crate::machine::RegClass::Gpr => {
                        if mir.sig.variadic {
                            gp_save.push((gp as i64, vr));
                        }
                        gp_off += 8;
                        gp += 1;
                    }
                    crate::machine::RegClass::Vec | crate::machine::RegClass::Vmx => {
                        if mir.sig.variadic {
                            fp_save.push((fp_off, vr));
                        }
                        fp_off += 16;
                        fp += 1;
                    }
                }
            }
            ParamLoc::Regs(pregs, n) => {
                // Small composite in registers: home slot + per-piece
                // pins, stored after the whole pin run. HFA pieces sit
                // at member stride/width; integer chunks at 8 bytes.
                let slot = sel.slot(ty.size_bytes().next_multiple_of(8).max(1) as u32, glcc_mir::ty::ty_align(&ty).max(1).max(8) as u32);
                sel.set_slot(p, slot);
                let stride = piece_stride(&ty);
                for (i, preg) in pregs.iter().take(n as usize).enumerate() {
                    let pv = sel.alloc_vreg_class(preg.class);
                    sel.emit(MInst::new(
                        OpId::MOVE,
                        Width::W64,
                        smallvec::smallvec![Operand::Reg(Reg::V(pv)), Operand::Reg(Reg::P(*preg))],
                    ));
                    piece_stores.push((pv, preg.class, stride, slot, i as u64 * stride, preg.class == crate::machine::RegClass::Vec));
                    match preg.class {
                        crate::machine::RegClass::Gpr => {
                            gp = preg.hw as usize + 1;
                            gp_off += 8;
                        }
                        crate::machine::RegClass::Vec | crate::machine::RegClass::Vmx => {
                            fp = preg.hw as usize + 1;
                            fp_off += 16;
                        }
                    }
                }
            }
            ParamLoc::Stack => {}
        }
    }
    // The variadic tail may arrive in any of the argument registers:
    // pin the whole file (named plus anonymous pads) together with the
    // named pins so the entry moves resolve as one parallel set. Slots
    // for registers the caller did not use hold garbage; va_arg never
    // reads past the offsets it tracks.
    let named_gp = (gp_off / 8) as usize;
    let named_fp = (fp_off / 16) as usize;
    let mut tail_gp: Vec<(usize, crate::machine::VReg)> = Vec::new();
    let mut tail_fp: Vec<(usize, crate::machine::VReg)> = Vec::new();
    if mir.sig.variadic {
        for k in named_gp..regs::ARG_REGS.len() {
            let vr = sel.alloc_vreg();
            sel.emit(MInst::new(
                OpId::MOVE,
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(vr)), Operand::Reg(Reg::P(regs::ARG_REGS[k]))],
            ));
            tail_gp.push((k, vr));
        }
        // Soft-float variadics never place unnamed arguments in FP
        // registers, and reading them would trap before FPEN is
        // enabled (early kernel boot): leave the FP tail unpinned.
        for k in named_fp..regs::VEC_ARG_REGS.len() {
            if sel.isa.soft_float_variadic() {
                break;
            }
            let vr = sel.alloc_vreg_class(crate::machine::RegClass::Vec);
            sel.emit(MInst::new(
                OpId::MOVE,
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(vr)), Operand::Reg(Reg::P(regs::VEC_ARG_REGS[k]))],
            ));
            tail_fp.push((k, vr));
        }
    }
    // The pins are one parallel move set; the stores below and any
    // block-argument copies at the entry block's branch are later and
    // must not be merged into it by the post-RA resolver.
    sel.emit(MInst::new(OpId::NOP, Width::W64, smallvec::smallvec![]));
    for (pv, class, stride, slot, off, _float) in piece_stores {
        let dst = crate::machine::MemOperand {
            base: Some(Reg::FI(slot)),
            index: None,
            scale: 0,
            disp: off as i64,
            sym: None,
        };
        // HFA members store at member width; integer chunks whole.
        let (op, width) = match class {
            crate::machine::RegClass::Vec if stride == 4 => (Op::FStore, Width::W32),
            crate::machine::RegClass::Vec if stride == 16 => (Op::FStore, Width::W128),
            crate::machine::RegClass::Vec | crate::machine::RegClass::Vmx => (Op::FStore, Width::W64),
            _ => (Op::Store, Width::W64),
        };
        sel.emit(MInst::new(op_id(op), width, smallvec::smallvec![Operand::Reg(Reg::V(pv)), Operand::Mem(dst)]));
    }
    for (p, ty, off) in stack_params {
        // The caller stored this argument at x29+16+off (after the
        // frame-pointer/link pair). Copy it into the parameter's home.
        if ty.is_aggregate() {
            let slot = sel.slot(ty.size_bytes().max(1) as u32, glcc_mir::ty::ty_align(&ty).max(1) as u32);
            sel.set_slot(p, slot);
            let src = crate::machine::MemOperand {
                base: Some(Reg::P(PReg::gpr(regs::X29))),
                index: None,
                scale: 0,
                disp: 16 + off,
                sym: None,
            };
            let dst = crate::machine::MemOperand {
                base: Some(Reg::FI(slot)),
                index: None,
                scale: 0,
                disp: 0,
                sym: None,
            };
            copy_bytes(sel, &dst, &src, ty.size_bytes(), glcc_mir::ty::ty_align(&ty).max(1).max(8) as u64);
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
                        base: Some(Reg::P(PReg::gpr(regs::X29))),
                        index: None,
                        scale: 0,
                        disp: 16 + off,
                        sym: None
                    }),
                ],
            ));
        }
    }
    if mir.sig.variadic {
        // Spill every pinned register's value into the save area.
        for (k, vr) in gp_save.iter() {
            spill_save_area(sel, save_slot, k * 8, *vr, false);
        }
        for (k, vr) in tail_gp.iter() {
            spill_save_area(sel, save_slot, (*k * 8) as i64, *vr, false);
        }
        // FP registers spill when the body consumes FP varargs, or
        // when the va_list escapes (passed to a callee, stored, or
        // copied): the consumer reads FP arguments from this frame's
        // save area (sqlite3_str_appendf forwarding to vappendf).
        // An unconditional spill traps in kernel printk-family calls
        // made before FP is enabled.
        let mut ap_vals: Vec<Value> = Vec::new();
        let mut needs_fp_spill = false;
        for inst in &mir.insts {
            match &inst.kind {
                glcc_mir::InstKind::VaStart { ap } => ap_vals.push(*ap),
                glcc_mir::InstKind::VaArg { ap } => {
                    ap_vals.push(*ap);
                    if matches!(inst.result.map(|r| &mir.values[r].ty), Some(Ty::Float(_))) {
                        needs_fp_spill = true;
                    }
                }
                _ => {}
            }
        }
        if !needs_fp_spill && !ap_vals.is_empty() {
            needs_fp_spill = mir.insts.iter().any(|inst| match &inst.kind {
                glcc_mir::InstKind::Call { args, .. } | glcc_mir::InstKind::CallExtern { args, .. } | glcc_mir::InstKind::CallIndirect { args, .. } => args.iter().any(|a| ap_vals.contains(a)),
                glcc_mir::InstKind::VaCopy { src, .. } => ap_vals.contains(src),
                glcc_mir::InstKind::Store { val, .. } => ap_vals.contains(val),
                _ => false,
            });
        }
        // Soft-float variadics pass FP arguments in GP registers
        // (already spilled by the GP tail above): never store the
        // FP register file.
        if needs_fp_spill && !sel.isa.soft_float_variadic() {
            for (at, vr) in fp_save.iter() {
                spill_save_area(sel, save_slot, 64 + *at, *vr, true);
            }
            for (k, vr) in tail_fp.iter() {
                spill_save_area(sel, save_slot, 64 + (*k as i64) * 16, *vr, true);
            }
        }
        // Descending signed cursors: negative means registers remain.
        sel.va_gp_off = (named_gp as i64 - 8) * 8;
        sel.va_fp_off = (named_fp as i64 - 8) * 16;
    }
    true
}

/// Byte stride of one register-classed aggregate piece: HFAs step at
/// member width, integer chunks at 8.
fn spill_save_area(sel: &mut FuncSel, save_slot: u32, disp: i64, vr: crate::machine::VReg, float: bool) {
    // FP slots are 16 bytes wide in the save area: store the whole
    // register so quad arguments survive; S/D readers only take
    // their low lanes back out.
    let (op, width) = if float { (Op::FStore, Width::W128) } else { (Op::Store, Width::W64) };
    sel.emit(MInst::new(
        op_id(op),
        width,
        smallvec::smallvec![
            Operand::Reg(Reg::V(vr)),
            Operand::Mem(crate::machine::MemOperand {
                base: Some(Reg::FI(save_slot)),
                index: None,
                scale: 0,
                disp,
                sym: None
            }),
        ],
    ));
}

// -- instructions ----------------------------------------------------------
