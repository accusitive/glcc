use glcc_mir::{FloatKind, Function, Inst, Ty, Value};

use crate::isa::{ParamLoc, RetLoc};
use crate::machine::{MInst, Operand, PReg, Reg, SymOperand, SymTarget, Width};
use crate::sel::{FuncSel, ValLoc, value_width};

use super::abi;
use super::helpers::piece_stride;
use super::mem::copy_bytes;
use super::regs;
use super::tables::{Op, op_id};

enum CallTarget {
    Direct(SymTarget),
    Indirect(Value),
}

/// Memory operand holding an aggregate argument's bytes. Aggregate
/// values live in slots, but a scalar-bits argument (a constant the
/// producer decomposed into a raw integer/float value) is register-
/// resident: spill it into a fresh slot, zero-filling the tail, so
/// piece loads read real bytes instead of dereferencing the bits.
fn arg_mem(sel: &mut FuncSel, mir: &Function, arg: Value, ty: &Ty) -> crate::machine::MemOperand {
    let arg_ty = mir.values[arg].ty.clone();
    if arg_ty.is_aggregate() {
        return sel.mem_of(mir, arg);
    }
    let size = ty.size_bytes().max(arg_ty.size_bytes()).max(1);
    let slot = sel.slot(size as u32, 8);
    let mem = crate::machine::MemOperand {
        base: Some(Reg::FI(slot)),
        index: None,
        scale: 0,
        disp: 0,
        sym: None,
    };
    let v = sel.value_vreg(mir, arg);
    let (op, width) = match &arg_ty {
        Ty::Float(FloatKind::F128) => (Op::FStore, Width::W128),
        Ty::Float(FloatKind::F64) => (Op::FStore, Width::W64),
        Ty::Float(_) => (Op::FStore, Width::W32),
        Ty::Vector { .. } => (Op::FStore, Width::W128),
        _ => (Op::Store, value_width(&arg_ty)),
    };
    sel.emit(MInst::new(op_id(op), width, smallvec::smallvec![Operand::Reg(Reg::V(v)), Operand::Mem(mem.clone())]));
    let arg_bytes = arg_ty.size_bytes();
    if ty.size_bytes() > arg_bytes {
        let zero = sel.alloc_vreg();
        sel.emit(MInst::new(sel.isa.const_move_op(0), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(zero)), Operand::Imm(0)]));
        for off in arg_bytes..ty.size_bytes() {
            sel.emit(MInst::new(
                op_id(Op::Store),
                Width::W8,
                smallvec::smallvec![
                    Operand::Reg(Reg::V(zero)),
                    Operand::Mem(crate::machine::MemOperand {
                        disp: off as i64,
                        ..mem.clone()
                    })
                ],
            ));
        }
    }
    mem
}

/// Emit the call instruction with arguments/results as fixed-register
/// operands: the allocator inserts the argument moves itself and
/// resolves overlaps between the fixed targets.
fn emit_call_inst(sel: &mut FuncSel, mir: &Function, result: Option<Value>, target: CallTarget, args: &[Value], sig: &glcc_mir::Signature) {
    let mut ops: smallvec::SmallVec<[Operand; 4]> = smallvec::SmallVec::new();
    let mut ret_pieces: Option<(smallvec::SmallVec<[crate::machine::VReg; 2]>, u64)> = None;
    if let Some(res) = result {
        match sel.isa.abi().ret_loc(&sig.ret) {
            RetLoc::Void => {}
            RetLoc::Reg(preg) => {
                // The call defines the result value's vreg directly,
                // pinned to the ABI return register. The vreg may
                // already exist (uses selected before this def — MIR
                // block order is not dominance order), in which case
                // it is reused rather than replaced: replacing it
                // would orphan the earlier uses' vreg.
                let pin = match sel.value_loc(mir, res) {
                    ValLoc::Reg(vr) => vr,
                    ValLoc::Slot(_) => sel.alloc_vreg_class(preg.class),
                };
                sel.set_reg(res, pin);
                ops.push(Operand::FixedReg(Reg::V(pin), preg));
            }
            RetLoc::Regs(pregs, n) => {
                let mut temps = smallvec::SmallVec::<[crate::machine::VReg; 2]>::new();
                for preg in pregs.iter().take(n as usize) {
                    let tmp = sel.alloc_vreg_class(preg.class);
                    ops.push(Operand::FixedReg(Reg::V(tmp), *preg));
                    temps.push(tmp);
                }
                ret_pieces = Some((temps, n as u64));
            }
            RetLoc::Memory => {}
        }
    }
    let mut target_preg = None;
    match target {
        CallTarget::Direct(sym) => {
            ops.push(Operand::Sym(SymOperand {
                target: sym,
                reloc: crate::machine::RelocKind::Plt32,
                addend: 0,
            }));
        }
        CallTarget::Indirect(v) => {
            // The callee stays an ordinary call operand; the allocator
            // moves it into the dedicated non-allocatable pin register
            // along with the argument moves, after any reloads and
            // address setup. (A separate MOVE emitted here could be
            // clobbered by the encoder's x16 scratch for a deep spill
            // displacement in the argument setup.)
            ops.push(Operand::Reg(Reg::V(sel.value_vreg(mir, v))));
            target_preg = Some(PReg::gpr(regs::IP0));
        }
    }
    let mut gp = 0usize;
    let mut fp = 0usize;
    let mut reg_args: smallvec::SmallVec<[PReg; 8]> = smallvec::SmallVec::new();
    reg_args.extend(target_preg);
    let mut stack: Vec<(Value, i64, glcc_mir::Ty)> = Vec::new();
    let mut stack_off = 0i64;
    let mut sret_slot: Option<u32> = None;
    if let Some(res) = result
        && matches!(sel.isa.abi().ret_loc(&sig.ret), RetLoc::Memory)
    {
        let ty = mir.values[res].ty.clone();
        let slot = sel.slot(ty.size_bytes().max(1) as u32, glcc_mir::ty::ty_align(&ty).max(1) as u32);
        let addr_vr = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::Lea),
            Width::W64,
            smallvec::smallvec![
                Operand::Reg(Reg::V(addr_vr)),
                Operand::Mem(crate::machine::MemOperand {
                    base: Some(Reg::FI(slot)),
                    index: None,
                    scale: 0,
                    disp: 0,
                    sym: None
                })
            ],
        ));
        // x8 is the indirect-result register and does not come out
        // of the x0-x7 pool.
        ops.push(Operand::FixedReg(Reg::V(addr_vr), PReg::gpr(regs::X8)));
        sel.set_slot(res, slot);
        sret_slot = Some(slot);
    }
    for (idx, arg) in args.iter().enumerate() {
        let ty = sig.params.get(idx).unwrap_or(&mir.values[*arg].ty).clone();
        // Soft-float variadics (`-mabi=lp64`): unnamed FP arguments
        // ride GP registers (both scalar floats and HFA pieces),
        // matching what the soft entry/va_arg paths consume.
        let soft_var = sel.isa.soft_float_variadic() && sig.variadic && idx >= sig.params.len();
        if soft_var {
            let stack_loc = |stack_off: &mut i64, stack: &mut Vec<(Value, i64, glcc_mir::Ty)>| {
                let align = glcc_mir::ty::ty_align(&ty).max(1).max(8) as i64;
                *stack_off = (*stack_off + align - 1) / align * align;
                let slot = *stack_off;
                *stack_off += ty.size_bytes().next_multiple_of(8) as i64;
                stack.push((*arg, slot, ty.clone()));
            };
            match &ty {
                Ty::Float(FloatKind::F32 | FloatKind::F64) if gp < regs::ARG_REGS.len() => {
                    let preg = regs::ARG_REGS[gp];
                    gp += 1;
                    let width = if matches!(ty, Ty::Float(FloatKind::F64)) { Width::W64 } else { Width::W32 };
                    let tmp = sel.alloc_vreg();
                    let src_vr = sel.value_vreg(mir, *arg);
                    sel.emit(MInst::new(
                        op_id(Op::VecToGpr),
                        width,
                        smallvec::smallvec![Operand::Reg(Reg::V(tmp)), Operand::Reg(Reg::V(src_vr))],
                    ));
                    reg_args.push(preg);
                    ops.push(Operand::Reg(Reg::V(tmp)));
                    continue;
                }
                Ty::Float(FloatKind::F128) => {
                    let start = gp.next_multiple_of(2);
                    if start + 1 < regs::ARG_REGS.len() {
                        // Spill the quad to a slot, load both GP halves.
                        let slot = sel.slot(16, 16);
                        let src_vr = sel.value_vreg(mir, *arg);
                        sel.emit(MInst::new(
                            op_id(Op::FStore),
                            Width::W128,
                            smallvec::smallvec![
                                Operand::Reg(Reg::V(src_vr)),
                                Operand::Mem(crate::machine::MemOperand {
                                    base: Some(Reg::FI(slot)),
                                    index: None,
                                    scale: 0,
                                    disp: 0,
                                    sym: None
                                })
                            ],
                        ));
                        for half in 0..2 {
                            let preg = regs::ARG_REGS[start + half];
                            let tmp = sel.alloc_vreg();
                            sel.emit(MInst::new(
                                op_id(Op::Load),
                                Width::W64,
                                smallvec::smallvec![
                                    Operand::Reg(Reg::V(tmp)),
                                    Operand::Mem(crate::machine::MemOperand {
                                        base: Some(Reg::FI(slot)),
                                        index: None,
                                        scale: 0,
                                        disp: (half * 8) as i64,
                                        sym: None
                                    })
                                ],
                            ));
                            ops.push(Operand::FixedReg(Reg::V(tmp), preg));
                        }
                        gp = start + 2;
                    } else {
                        stack_loc(&mut stack_off, &mut stack);
                    }
                    continue;
                }
                Ty::Struct { .. } if abi::hfa_pieces(&ty).is_some() => {
                    let chunks = ty.size_bytes().div_ceil(8) as usize;
                    let start = if glcc_mir::ty::ty_align(&ty) == 16 && chunks > 1 { gp.next_multiple_of(2) } else { gp };
                    if start + chunks <= regs::ARG_REGS.len() {
                        let addr = arg_mem(sel, mir, *arg, &ty);
                        for i in 0..chunks {
                            let preg = regs::ARG_REGS[start + i];
                            let tmp = sel.alloc_vreg();
                            sel.emit(MInst::new(
                                op_id(Op::Load),
                                Width::W64,
                                smallvec::smallvec![
                                    Operand::Reg(Reg::V(tmp)),
                                    Operand::Mem(crate::machine::MemOperand { disp: addr.disp + (i as i64) * 8, ..addr.clone() })
                                ],
                            ));
                            ops.push(Operand::FixedReg(Reg::V(tmp), preg));
                        }
                        gp = start + chunks;
                    } else {
                        stack_loc(&mut stack_off, &mut stack);
                    }
                    continue;
                }
                _ => {}
            }
        }
        match sel.isa.abi().param_loc(gp, fp, &ty) {
            ParamLoc::Reg(preg) => {
                match preg.class {
                    crate::machine::RegClass::Gpr => gp += 1,
                    crate::machine::RegClass::Vec | crate::machine::RegClass::Vmx => fp += 1,
                }
                reg_args.push(preg);
                if abi::by_reference(&ty) {
                    // Large composite: the caller copies it into a stack
                    // temporary and passes the address.
                    let slot = sel.slot(ty.size_bytes().max(1) as u32, glcc_mir::ty::ty_align(&ty).max(1).max(8) as u32);
                    let addr_vr = sel.alloc_vreg();
                    sel.emit(MInst::new(
                        op_id(Op::Lea),
                        Width::W64,
                        smallvec::smallvec![
                            Operand::Reg(Reg::V(addr_vr)),
                            Operand::Mem(crate::machine::MemOperand {
                                base: Some(Reg::FI(slot)),
                                index: None,
                                scale: 0,
                                disp: 0,
                                sym: None
                            })
                        ],
                    ));
                    let src = arg_mem(sel, mir, *arg, &ty);
                    let dst = crate::machine::MemOperand {
                        base: Some(Reg::FI(slot)),
                        index: None,
                        scale: 0,
                        disp: 0,
                        sym: None,
                    };
                    copy_bytes(sel, &dst, &src, ty.size_bytes(), glcc_mir::ty::ty_align(&ty).max(1).max(8) as u64);
                    ops.push(Operand::Reg(Reg::V(addr_vr)));
                } else {
                    ops.push(Operand::Reg(Reg::V(sel.value_vreg(mir, *arg))));
                }
            }
            ParamLoc::Regs(pregs, n) => {
                // Load each piece from the aggregate's address into a
                // temp pinned to its piece register. HFA pieces sit at
                // member stride; integer chunks at 8 bytes.
                let addr = arg_mem(sel, mir, *arg, &ty);
                let stride = piece_stride(&ty);
                for (i, preg) in pregs.iter().take(n as usize).enumerate() {
                    let off = addr.disp + (i as i64) * stride as i64;
                    let tmp = sel.alloc_vreg_class(preg.class);
                    if preg.class == crate::machine::RegClass::Vec {
                        let width = if stride >= 16 {
                            Width::W128
                        } else if stride >= 8 {
                            Width::W64
                        } else {
                            Width::W32
                        };
                        sel.emit(MInst::new(
                            op_id(Op::FLoad),
                            width,
                            smallvec::smallvec![Operand::Reg(Reg::V(tmp)), Operand::Mem(crate::machine::MemOperand { disp: off, ..addr.clone() })],
                        ));
                    } else {
                        sel.emit(MInst::new(
                            op_id(Op::Load),
                            Width::W64,
                            smallvec::smallvec![Operand::Reg(Reg::V(tmp)), Operand::Mem(crate::machine::MemOperand { disp: off, ..addr.clone() })],
                        ));
                    }
                    match preg.class {
                        crate::machine::RegClass::Gpr => gp = preg.hw as usize + 1,
                        crate::machine::RegClass::Vec | crate::machine::RegClass::Vmx => fp = preg.hw as usize + 1,
                    }
                    ops.push(Operand::FixedReg(Reg::V(tmp), *preg));
                }
            }
            ParamLoc::Stack => {
                let align = glcc_mir::ty::ty_align(&ty).max(1).max(8) as i64;
                stack_off = (stack_off + align - 1) / align * align;
                let slot = stack_off;
                stack_off += ty.size_bytes().next_multiple_of(8) as i64;
                stack.push((*arg, slot, ty.clone()));
            }
        }
    }
    let stack_bytes = if stack.is_empty() {
        0
    } else {
        let total = (stack_off as u64).next_multiple_of(16) as i64;
        let sp = PReg::gpr(regs::SP);
        let mut pre = Vec::new();
        abi::sp_adjust(&mut pre, sp, sp, -total);
        for inst in pre {
            sel.emit(inst);
        }
        for (arg, off, ty) in stack.iter() {
            if ty.is_aggregate() {
                let src = arg_mem(sel, mir, *arg, &ty);
                let dst = crate::machine::MemOperand {
                    base: Some(Reg::P(sp)),
                    index: None,
                    scale: 0,
                    disp: *off,
                    sym: None,
                };
                copy_bytes(sel, &dst, &src, ty.size_bytes(), glcc_mir::ty::ty_align(ty).max(1).max(8) as u64);
                continue;
            }
            let v = sel.value_vreg(mir, *arg);
            if matches!(ty, Ty::Float(_)) {
                let width = match ty {
                    Ty::Float(FloatKind::F128) => Width::W128,
                    Ty::Float(FloatKind::F64) => Width::W64,
                    _ => Width::W32,
                };
                sel.emit(MInst::new(
                    op_id(Op::FStore),
                    width,
                    smallvec::smallvec![
                        Operand::Reg(Reg::V(v)),
                        Operand::Mem(crate::machine::MemOperand {
                            base: Some(Reg::P(sp)),
                            index: None,
                            scale: 0,
                            disp: *off,
                            sym: None
                        })
                    ],
                ));
            } else {
                sel.emit(MInst::new(
                    op_id(Op::Store),
                    value_width(ty),
                    smallvec::smallvec![
                        Operand::Reg(Reg::V(v)),
                        Operand::Mem(crate::machine::MemOperand {
                            base: Some(Reg::P(sp)),
                            index: None,
                            scale: 0,
                            disp: *off,
                            sym: None
                        })
                    ],
                ));
            }
        }
        total
    };
    let op = match target {
        CallTarget::Direct(_) => Op::Bl,
        CallTarget::Indirect(_) => Op::Blr,
    };
    let mut call_inst = MInst::new(op_id(op), Width::W64, ops);
    call_inst.call_args = Some(reg_args);
    sel.emit(call_inst);
    let _ = sret_slot;
    if let (Some(res), Some((temps, n))) = (result, ret_pieces) {
        // Unpack the returned pieces into the result's home slot.
        let ty = mir.values[res].ty.clone();
        let slot = sel.slot(ty.size_bytes().next_multiple_of(8).max(1) as u32, glcc_mir::ty::ty_align(&ty).max(1).max(8) as u32);
        sel.set_slot(res, slot);
        let stride = piece_stride(&ty);
        for (i, tmp) in temps.iter().enumerate().take(n as usize) {
            let dst = crate::machine::MemOperand {
                base: Some(Reg::FI(slot)),
                index: None,
                scale: 0,
                disp: (i as i64) * stride as i64,
                sym: None,
            };
            let is_vec = matches!(sel.isa.abi().ret_loc(&sig.ret), RetLoc::Regs(p, _) if p[i].class == crate::machine::RegClass::Vec);
            if is_vec {
                let width = if stride >= 16 {
                    Width::W128
                } else if stride >= 8 {
                    Width::W64
                } else {
                    Width::W32
                };
                sel.emit(MInst::new(op_id(Op::FStore), width, smallvec::smallvec![Operand::Reg(Reg::V(*tmp)), Operand::Mem(dst)]));
            } else {
                sel.emit(MInst::new(op_id(Op::Store), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(*tmp)), Operand::Mem(dst)]));
            }
        }
    }
    if stack_bytes > 0 {
        let sp = PReg::gpr(regs::SP);
        let mut post = Vec::new();
        abi::sp_adjust(&mut post, sp, sp, stack_bytes);
        for inst in post {
            sel.emit(inst);
        }
    }
}

pub(super) fn call(sel: &mut FuncSel, mir: &Function, inst: Inst, callee: glcc_mir::InvokeCallee, args: &[Value], sig: Option<glcc_mir::Signature>) {
    let sig = match (&callee, sig) {
        (glcc_mir::InvokeCallee::Func(f), _) => sel.module.funcs[*f].sig.clone(),
        (glcc_mir::InvokeCallee::Extern(e), _) => sel.module.externs[*e].sig.clone(),
        (glcc_mir::InvokeCallee::Indirect(_), Some(s)) => s,
        (glcc_mir::InvokeCallee::Indirect(_), None) => panic!("glcc native backend: indirect call without signature"),
    };
    let target = match callee {
        glcc_mir::InvokeCallee::Func(f) => CallTarget::Direct(SymTarget::Func(f)),
        glcc_mir::InvokeCallee::Extern(e) => CallTarget::Direct(SymTarget::Extern(e)),
        glcc_mir::InvokeCallee::Indirect(v) => CallTarget::Indirect(v),
    };
    emit_call_inst(sel, mir, mir.insts[inst].result, target, args, &sig);
}
