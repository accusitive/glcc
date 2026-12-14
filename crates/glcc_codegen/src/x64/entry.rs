use glcc_mir::{Function, Value};

use crate::isa::{ParamLoc, RetLoc};
use crate::machine::{MInst, OpId, Operand, PReg, Reg, Width};
use crate::sel::{FuncSel, is_f64, value_width};

use super::mem::copy_bytes;
use super::regs;
use super::tables::{Op, op_id};

fn no_sse() -> bool {
    std::env::var_os("GLCC_NO_SSE").is_some_and(|v| v == "1")
}

pub(super) fn entry(sel: &mut FuncSel, mir: &Function) -> bool {
    let save_area = sel.isa.abi().va_register_save_area();
    if mir.sig.variadic && !save_area {
        // Win64 `va_list` walks the caller's 32-byte shadow space, so
        // a variadic callee must copy the four argument registers
        // there before anything else can clobber them.
        for (k, preg) in regs::WIN64_ARG_REGS.iter().enumerate() {
            sel.emit(MInst::new(
                op_id(Op::Store),
                Width::W64,
                smallvec::smallvec![
                    Operand::Reg(Reg::P(*preg)),
                    Operand::Mem(crate::machine::MemOperand {
                        base: Some(Reg::P(PReg::gpr(regs::RBP))),
                        index: None,
                        scale: 0,
                        disp: 16 + 8 * k as i64,
                        sym: None,
                    }),
                ],
            ));
        }
    }
    // SysV variadic definitions spill every register-passed named
    // argument into a 176-byte save area (GP at +0, stride 8; FP at
    // +48, stride 16) and point the overflow cursor past the stack-
    // passed named arguments. va_list is {i32 gp_off, i32 fp_off, ptr
    // overflow, ptr reg_save_area}.
    let mut save_slot = 0u32;
    let mut gp_off = 0i64;
    let mut fp_off = 48i64;
    let mut gp_save: Vec<(i64, crate::machine::VReg, bool)> = Vec::new();
    let mut fp_save: Vec<(i64, crate::machine::VReg)> = Vec::new();
    let incoming = sel.isa.abi().incoming_stack_base();
    // SysV walks a register save window; Win64's `va_list` is a pointer
    // into the caller's argument area (see the variadic epilogue below).
    if mir.sig.variadic && save_area {
        save_slot = sel.slot(176, 16);
        sel.va_save_slot = Some(save_slot);
        sel.va_overflow_disp = 16;
    }
    let entry_params: Vec<Value> = mir.blocks[mir.entry].params.clone();
    let mut gp = 0;
    let mut fp = 0;
    let mut stack_off = 0i64;
    // Memory-class aggregate returns take a hidden out-pointer in the
    // first integer argument register.
    if matches!(sel.isa.abi().ret_loc(&mir.sig.ret), RetLoc::Memory) {
        let sret_reg = sel.isa.abi().sret_reg();
        let vr = sel.alloc_vreg();
        sel.emit(MInst::new(
            OpId::MOVE,
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(vr)), Operand::Reg(Reg::P(sret_reg))],
        ));
        sel.sret_loc = Some(vr);
        gp = 1;
    }
    // Stack-argument homing copies bytes through scratch registers; a
    // register-classed parameter still living in its ABI register must
    // be pinned first, or the allocator may hand the scratch one of
    // those registers. So: pin every register param, then home the
    // stack ones (offsets computed in signature order either way).
    let mut stack_params: Vec<(Value, glcc_mir::Ty, i64)> = Vec::new();
    let (gp_init, fp_init) = (gp, fp);
    for &p in entry_params.iter() {
        let ty = mir.values[p].ty.clone();
        match sel.isa.abi().param_loc(gp, fp, &ty) {
            ParamLoc::Stack => {
                // A by-value aggregate the convention passes by
                // reference occupies a single pointer slot on the stack.
                let by_ref = sel.isa.abi().aggregate_by_ref(&ty);
                let align = if by_ref { 8 } else { super::abi::stack_arg_align(&ty) };
                stack_off = (stack_off + align - 1) / align * align;
                if mir.sig.variadic {
                    sel.va_overflow_disp = incoming + stack_off + ty.size_bytes().next_multiple_of(8) as i64;
                }
                let rounded = if by_ref { 8 } else { ty.size_bytes().next_multiple_of(8) as i64 };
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
                        crate::machine::RegClass::Gpr => gp += 1,
                        crate::machine::RegClass::Vec | crate::machine::RegClass::Vmx => fp += 1,
                    }
                }
            }
        }
    }
    // Restart the register counters for the pin pass: the pre-pass
    // above left them at their final values.
    gp = gp_init;
    fp = fp_init;
    // Register-classed struct pieces: pinned below, stored into the
    // parameter's home slot after every pin is emitted. The pin moves
    // must form one contiguous leading run so the allocator's
    // parallel-move resolution orders them before any of them may
    // clobber a sibling's source register — a direct store from the
    // ABI register would race with a later pin allocated into it
    // (physical operands are invisible to the register allocator).
    let mut piece_stores: Vec<(crate::machine::VReg, crate::machine::RegClass, u64, u32, i64)> = Vec::new();
    // Vector-only struct parameters: pinned whole in one XMM register,
    // then stored into the parameter's 16-byte home.
    let mut vec_param_stores: Vec<(crate::machine::VReg, u32)> = Vec::new();
    // By-reference aggregate parameters: the pinned argument register
    // holds the address of the caller's copy, which is copied into the
    // parameter's home once every pin is in place.
    let mut by_ref_stores: Vec<(crate::machine::VReg, u32, glcc_mir::Ty)> = Vec::new();
    // By-reference vector parameters keep their value in an xmm
    // register, like every other vector, so the load through the
    // caller's pointer fills that register instead of a home slot.
    let mut by_ref_vecs: Vec<(crate::machine::VReg, Value)> = Vec::new();
    for &p in entry_params.iter() {
        let ty = mir.values[p].ty.clone();
        match sel.isa.abi().param_loc(gp, fp, &ty) {
            ParamLoc::Reg(preg) if sel.isa.abi().aggregate_by_ref(&ty) => {
                let ptr = sel.alloc_vreg();
                sel.emit(MInst::new(
                    OpId::MOVE,
                    Width::W64,
                    smallvec::smallvec![Operand::Reg(Reg::V(ptr)), Operand::Reg(Reg::P(preg))],
                ));
                if matches!(ty, glcc_mir::Ty::Vector { .. }) {
                    by_ref_vecs.push((ptr, p));
                } else {
                    let slot = sel.slot(ty.size_bytes().max(1) as u32, glcc_mir::ty::ty_align(&ty).max(1) as u32);
                    sel.set_slot(p, slot);
                    by_ref_stores.push((ptr, slot, ty));
                }
                match preg.class {
                    crate::machine::RegClass::Gpr => gp += 1,
                    crate::machine::RegClass::Vec | crate::machine::RegClass::Vmx => fp += 1,
                }
            }
            ParamLoc::Reg(preg) if preg.class == crate::machine::RegClass::Vec && ty.is_aggregate() => {
                // A struct that is one vector arrives wholly in one XMM
                // register and lives in memory as the parameter's home.
                let pv = sel.alloc_vreg_class(crate::machine::RegClass::Vec);
                sel.emit(MInst::new(
                    OpId::MOVE,
                    Width::W64,
                    smallvec::smallvec![Operand::Reg(Reg::V(pv)), Operand::Reg(Reg::P(preg))],
                ));
                let slot = sel.slot(16, 16);
                sel.set_slot(p, slot);
                vec_param_stores.push((pv, slot));
                fp += 1;
            }
            ParamLoc::Reg(preg) => {
                let vr = sel.value_vreg(mir, p);
                // Pins stay 64-bit wide: narrower pins would break
                // copy forwarding into the (64-bit) call-arg uses
                // and defeat entry coalescing.
                sel.emit(MInst::new(
                    OpId::MOVE,
                    Width::W64,
                    smallvec::smallvec![Operand::Reg(Reg::V(vr)), Operand::Reg(Reg::P(preg))],
                ));
                match preg.class {
                    crate::machine::RegClass::Gpr => {
                        if mir.sig.variadic && save_area {
                            gp_save.push((gp as i64, vr, false));
                        }
                        gp_off += 8;
                        gp += 1;
                    }
                    crate::machine::RegClass::Vec | crate::machine::RegClass::Vmx => {
                        if mir.sig.variadic && save_area && !no_sse() {
                            fp_save.push((fp_off, vr));
                        }
                        fp_off += 16;
                        fp += 1;
                    }
                }
            }
            ParamLoc::Regs(pregs, n) => {
                // Pin each piece out of its ABI register; its address
                // home slot is filled in after the pin run. The slot is
                // rounded to the full eightbyte: pieces move as whole
                // 64-bit units, so partial-tail bytes (garbage in the
                // register past the struct's size) must not spill into
                // a neighboring slot.
                let slot = sel.slot(ty.size_bytes().next_multiple_of(8).max(1) as u32, glcc_mir::ty::ty_align(&ty).max(1).max(8) as u32);
                sel.set_slot(p, slot);
                for (i, preg) in pregs.iter().take(n as usize).enumerate() {
                    let piece_bytes = (ty.size_bytes() - (i as u64) * 8).min(8);
                    let pv = sel.alloc_vreg_class(if preg.class == crate::machine::RegClass::Vec {
                        crate::machine::RegClass::Vec
                    } else {
                        crate::machine::RegClass::Gpr
                    });
                    sel.emit(MInst::new(
                        OpId::MOVE,
                        Width::W64,
                        smallvec::smallvec![Operand::Reg(Reg::V(pv)), Operand::Reg(Reg::P(*preg))],
                    ));
                    piece_stores.push((pv, preg.class, piece_bytes, slot, i as i64));
                    match preg.class {
                        crate::machine::RegClass::Gpr => gp += 1,
                        crate::machine::RegClass::Vec | crate::machine::RegClass::Vmx => fp += 1,
                    }
                }
            }
            ParamLoc::Stack => {
                // Deferred to the homing pass below: its scratch must
                // not run before the register pins are in place.
            }
        }
    }
    // The variadic tail may arrive in any of the argument registers:
    // pin the whole register file (named arguments plus anonymous pads)
    // together with the named pins so the entry moves resolve as one
    // parallel set. Slots for registers the caller did not use hold
    // garbage; va_arg never reads past the offsets it tracks.
    let mut tail_gp: Vec<(usize, crate::machine::VReg)> = Vec::new();
    let mut tail_fp: Vec<(usize, crate::machine::VReg)> = Vec::new();
    if mir.sig.variadic && save_area {
        for k in (gp_off / 8) as usize..regs::ARG_REGS.len() {
            let vr = sel.alloc_vreg();
            sel.emit(MInst::new(
                OpId::MOVE,
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(vr)), Operand::Reg(Reg::P(regs::ARG_REGS[k]))],
            ));
            tail_gp.push((k, vr));
        }
        for k in if no_sse() { 0 } else { ((fp_off - 48) / 16) as usize }..if no_sse() { 0 } else { regs::VEC_ARG_REGS.len() } {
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
    for (ptr, p) in by_ref_vecs {
        let vr = sel.value_vreg(mir, p);
        let src = crate::machine::MemOperand {
            base: Some(Reg::V(ptr)),
            index: None,
            scale: 0,
            disp: 0,
            sym: None,
        };
        sel.emit(MInst::new(op_id(Op::MovupsL), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(vr)), Operand::Mem(src)]));
    }
    for (ptr, slot, ty) in by_ref_stores {
        let src = crate::machine::MemOperand {
            base: Some(Reg::V(ptr)),
            index: None,
            scale: 0,
            disp: 0,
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
    }
    for (pv, class, piece_bytes, slot, i) in piece_stores {
        let dst = crate::machine::MemOperand {
            base: Some(Reg::FI(slot)),
            index: None,
            scale: 0,
            disp: i * 8,
            sym: None,
        };
        match class {
            crate::machine::RegClass::Vec | crate::machine::RegClass::Vmx => {
                let op = if piece_bytes >= 8 { Op::MovsdS } else { Op::MovssS };
                sel.emit(MInst::new(op_id(op), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(pv)), Operand::Mem(dst)]));
            }
            _ => {
                // Whole eightbyte: the pin holds the full register, and
                // body reads of the parameter only touch the struct's
                // own bytes.
                sel.emit(MInst::new(op_id(Op::Store), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(pv)), Operand::Mem(dst)]));
            }
        }
    }
    for (pv, slot) in vec_param_stores {
        let dst = crate::machine::MemOperand {
            base: Some(Reg::FI(slot)),
            index: None,
            scale: 0,
            disp: 0,
            sym: None,
        };
        sel.emit(MInst::new(op_id(Op::MovupsS), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(pv)), Operand::Mem(dst)]));
    }
    for (p, ty, off) in stack_params {
        // The caller stored this argument at rbp+incoming+off (after its
        // return address and saved frame pointer). Copy it into the
        // parameter's home here.
        if sel.isa.abi().aggregate_by_ref(&ty) {
            let ptr = sel.alloc_vreg();
            sel.emit(MInst::new(
                op_id(Op::Load),
                Width::W64,
                smallvec::smallvec![
                    Operand::Reg(Reg::V(ptr)),
                    Operand::Mem(crate::machine::MemOperand {
                        base: Some(Reg::P(PReg::gpr(regs::RBP))),
                        index: None,
                        scale: 0,
                        disp: incoming + off,
                        sym: None,
                    }),
                ],
            ));
            if matches!(ty, glcc_mir::Ty::Vector { .. }) {
                let vr = sel.value_vreg(mir, p);
                let src = crate::machine::MemOperand {
                    base: Some(Reg::V(ptr)),
                    index: None,
                    scale: 0,
                    disp: 0,
                    sym: None,
                };
                sel.emit(MInst::new(op_id(Op::MovupsL), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(vr)), Operand::Mem(src)]));
            } else {
                let slot = sel.slot(ty.size_bytes().max(1) as u32, glcc_mir::ty::ty_align(&ty).max(1) as u32);
                sel.set_slot(p, slot);
                let src = crate::machine::MemOperand {
                    base: Some(Reg::V(ptr)),
                    index: None,
                    scale: 0,
                    disp: 0,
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
            }
        } else if matches!(ty, glcc_mir::Ty::Vector { .. }) {
            // A stack-passed vector still lives in a register value:
            // move all 16 bytes into its home vreg.
            let vr = sel.value_vreg(mir, p);
            sel.emit(MInst::new(
                op_id(Op::MovupsL),
                Width::W64,
                smallvec::smallvec![
                    Operand::Reg(Reg::V(vr)),
                    Operand::Mem(crate::machine::MemOperand {
                        base: Some(Reg::P(PReg::gpr(regs::RBP))),
                        index: None,
                        scale: 0,
                        disp: incoming + off,
                        sym: None,
                    }),
                ],
            ));
        } else if ty.is_aggregate() {
            let slot = sel.slot(ty.size_bytes().max(1) as u32, glcc_mir::ty::ty_align(&ty).max(1) as u32);
            sel.set_slot(p, slot);
            let src = crate::machine::MemOperand {
                base: Some(Reg::P(PReg::gpr(regs::RBP))),
                index: None,
                scale: 0,
                disp: incoming + off,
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
            let is_float = matches!(ty, glcc_mir::Ty::Float(_));
            let (op, width) = if is_float {
                let op = if crate::sel::is_wide_float(&ty) {
                    Op::MovupsL
                } else if is_f64(mir, p) {
                    Op::MovsdL
                } else {
                    Op::MovssL
                };
                (op, Width::W64)
            } else {
                (Op::Load, value_width(&ty))
            };
            sel.emit(MInst::new(
                op_id(op),
                width,
                smallvec::smallvec![
                    Operand::Reg(Reg::V(vr)),
                    Operand::Mem(crate::machine::MemOperand {
                        base: Some(Reg::P(PReg::gpr(regs::RBP))),
                        index: None,
                        scale: 0,
                        disp: incoming + off,
                        sym: None,
                    }),
                ],
            ));
        }
    }
    if mir.sig.variadic {
        if save_area {
            // Spill every pinned register's value into the save area.
            for (k, vr, float) in gp_save.iter() {
                spill_save_area(sel, save_slot, k * 8, *vr, *float);
            }
            for (k, vr) in tail_gp.iter() {
                spill_save_area(sel, save_slot, (*k * 8) as i64, *vr, false);
            }
            for (disp, vr) in fp_save.iter().filter(|_| !no_sse()) {
                spill_save_area(sel, save_slot, *disp, *vr, true);
            }
            for (k, vr) in tail_fp.iter() {
                spill_save_area(sel, save_slot, 48 + (*k as i64) * 16, *vr, true);
            }
            sel.va_gp_off = gp_off.min(48);
            sel.va_fp_off = fp_off.min(176);
        } else {
            // Win64: named register arguments sit in the caller's
            // shadow space (rbp + 16, one slot per argument position);
            // once all four are used, the first variadic argument
            // starts the stack arguments. `va_list` is a pointer to
            // that address, so this is its initial value.
            let position = gp + fp;
            sel.va_overflow_disp = if position < regs::WIN64_ARG_REGS.len() {
                16 + 8 * position as i64
            } else {
                incoming + stack_off
            };
        }
    }
    true
}

/// Spill one entry parameter into the va register save area. FP
/// slots are 16 bytes: F32/F64 readers load only their own low
/// bytes, but an F128 (or 16-byte vector) argument needs the whole
/// slot stored, so FP spills are always full-width moves.
fn spill_save_area(sel: &mut FuncSel, save_slot: u32, disp: i64, vr: crate::machine::VReg, float: bool) {
    let (op, width) = if float { (Op::MovupsS, Width::W64) } else { (Op::Store, Width::W64) };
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
