use glcc_mir::{FloatKind, Function, Inst, Ty, Value};

use crate::isa::{ParamLoc, RetLoc};
use crate::machine::{BlockId, MInst, OpId, Operand, PReg, Reg, SymOperand, SymTarget, Width};
use crate::sel::{FuncSel, ValLoc, value_width};

use super::mem::{copy_bytes, memset_inline};
use super::regs;
use super::tables::{Op, op_id};

enum CallTarget {
    Direct(SymTarget),
    Indirect(Value),
}

/// Emit the call instruction with arguments/results as fixed-register
/// operands: the allocator inserts the argument moves itself and
/// resolves overlaps between the fixed targets (sequential moves into
/// argument registers can clobber an argument not yet moved).
///
/// `fresh` makes a register result land in a new vreg instead of the
/// result value's own one, and returns that vreg. An invoke needs this:
/// its result value is the normal block's parameter, so the parameter's
/// vreg must be defined by the branch's argument move, not here.
///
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
    let (op, width) = if crate::sel::is_wide_float(&arg_ty) || matches!(arg_ty, Ty::Vector { .. }) {
        (Op::MovupsS, Width::W64)
    } else {
        match &arg_ty {
            Ty::Float(FloatKind::F64) => (Op::MovsdS, Width::W64),
            Ty::Float(_) => (Op::MovssS, Width::W32),
            _ => (Op::Store, value_width(&arg_ty)),
        }
    };
    sel.emit(MInst::new(op_id(op), width, smallvec::smallvec![Operand::Reg(Reg::V(v)), Operand::Mem(mem.clone())]));
    let arg_bytes = arg_ty.size_bytes();
    if ty.size_bytes() > arg_bytes {
        let tail = crate::machine::MemOperand {
            disp: arg_bytes as i64,
            ..mem.clone()
        };
        memset_inline(sel, &tail, 0, ty.size_bytes() - arg_bytes);
    }
    mem
}

/// Copy a by-reference argument into a fresh frame temporary and return
/// the vreg holding that copy's address. The callee may write through
/// the pointer, so the caller's own object must not be exposed.
fn by_ref_temp(sel: &mut FuncSel, mir: &Function, arg: Value, ty: &glcc_mir::Ty) -> crate::machine::VReg {
    let align = glcc_mir::ty::ty_align(ty).max(1).max(8);
    let slot = sel.slot(ty.size_bytes().max(1) as u32, align as u32);
    let dst = crate::machine::MemOperand {
        base: Some(Reg::FI(slot)),
        index: None,
        scale: 0,
        disp: 0,
        sym: None,
    };
    if matches!(ty, glcc_mir::Ty::Vector { .. }) {
        // A vector lives whole in an xmm value register, so the
        // temporary is written from that register rather than
        // byte-copied from a home slot.
        let v = sel.value_vreg(mir, arg);
        sel.emit(MInst::new(
            op_id(Op::MovupsS),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(v)), Operand::Mem(dst.clone())],
        ));
    } else {
        let src = arg_mem(sel, mir, arg, ty);
        copy_bytes(sel, &dst, &src, ty.size_bytes(), align);
    }
    let addr = sel.alloc_vreg();
    sel.emit(MInst::new(op_id(Op::Lea), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(addr)), Operand::Mem(dst)]));
    addr
}

/// Emit the call instruction with arguments/results as fixed-register
/// operands: the allocator inserts the argument moves itself and
/// resolves overlaps between the fixed targets (sequential moves into
/// argument registers can clobber an argument not yet moved).
///
/// `fresh` makes a register result land in a new vreg instead of the
/// result value's own one, and returns that vreg. An invoke needs this:
/// its result value is the normal block's parameter, so the parameter's
/// vreg must be defined by the branch's argument move, not here.
fn emit_call_inst(
    sel: &mut FuncSel,
    mir: &Function,
    result: Option<Value>,
    target: CallTarget,
    args: &[Value],
    sig: &glcc_mir::Signature,
    fresh: bool,
) -> (usize, Option<crate::machine::VReg>) {
    let mut ops: smallvec::SmallVec<[Operand; 4]> = smallvec::SmallVec::new();
    // Fresh register result vreg, when the caller asked for one.
    let mut pin_out: Option<crate::machine::VReg> = None;
    // Aggregate returns: piece temps defined by the call, unpacked
    // into a fresh home slot afterwards.
    let mut ret_pieces: Option<(smallvec::SmallVec<[crate::machine::VReg; 2]>, u64)> = None;
    // A struct that is one vector comes back whole in one XMM register.
    let mut ret_vec: Option<crate::machine::VReg> = None;
    // Every argument rides a fresh single-use pin vreg: a MIR value
    // reused across calls would otherwise carry fixed constraints to
    // several different registers, which the allocator resolves
    // poorly. Results are the same: the call defines a fresh vreg that
    // becomes the result value's register.
    if let Some(res) = result {
        match sel.isa.abi().ret_loc(&sig.ret) {
            RetLoc::Void => {}
            RetLoc::Reg(preg) => {
                if mir.values[res].ty.is_aggregate() {
                    // Vector-only struct: the call defines one XMM, which
                    // is unpacked into the result's home slot below.
                    debug_assert_eq!(preg.class, crate::machine::RegClass::Vec);
                    let tmp = sel.alloc_vreg_class(crate::machine::RegClass::Vec);
                    ops.push(Operand::FixedReg(Reg::V(tmp), preg));
                    ret_vec = Some(tmp);
                } else {
                    // The call defines the result value's vreg directly,
                    // pinned to the ABI return register. The vreg may
                    // already exist (uses selected before this def — MIR
                    // block order is not dominance order), in which case
                    // it is reused rather than replaced: replacing it
                    // would orphan the earlier uses' vreg.
                    let pin = if fresh {
                        sel.alloc_vreg_class(if preg.class == crate::machine::RegClass::Vec {
                            crate::machine::RegClass::Vec
                        } else {
                            crate::machine::RegClass::Gpr
                        })
                    } else {
                        match sel.value_loc(mir, res) {
                            ValLoc::Reg(vr) => vr,
                            ValLoc::Slot(_) => sel.alloc_vreg_class(match preg.class {
                                crate::machine::RegClass::Vec | crate::machine::RegClass::Vmx => crate::machine::RegClass::Vec,
                                _ => crate::machine::RegClass::Gpr,
                            }),
                        }
                    };
                    if !fresh {
                        sel.set_reg(res, pin);
                    } else {
                        pin_out = Some(pin);
                    }
                    ops.push(Operand::FixedReg(Reg::V(pin), preg));
                }
            }
            RetLoc::Regs(pregs, n) => {
                let mut temps = smallvec::SmallVec::<[crate::machine::VReg; 2]>::new();
                for preg in pregs.iter().take(n as usize) {
                    let tmp = sel.alloc_vreg_class(if preg.class == crate::machine::RegClass::Vec {
                        crate::machine::RegClass::Vec
                    } else {
                        crate::machine::RegClass::Gpr
                    });
                    ops.push(Operand::FixedReg(Reg::V(tmp), *preg));
                    temps.push(tmp);
                }
                ret_pieces = Some((temps, n as u64));
            }
            // Memory-class returns were handled by the sret slot above.
            RetLoc::Memory => {}
        }
    }
    match target {
        CallTarget::Direct(sym) => {
            ops.push(Operand::Sym(SymOperand {
                target: sym,
                reloc: crate::machine::RelocKind::Plt32,
                addend: 0,
            }));
        }
        CallTarget::Indirect(v) => {
            // The callee pointer moves through the dedicated pin
            // register (excluded from allocation): an ordinary call
            // operand would let the allocator place it in an argument
            // register, which this call's own argument moves clobber.
            let vr = sel.value_vreg(mir, v);
            sel.emit(MInst::new(
                OpId::MOVE,
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::P(PReg::gpr(regs::R10))), Operand::Reg(Reg::V(vr))],
            ));
            ops.push(Operand::Reg(Reg::P(PReg::gpr(regs::R10))));
        }
    }
    let mut gp = 0;
    let mut fp = 0;
    let mut reg_args: smallvec::SmallVec<[PReg; 8]> = smallvec::SmallVec::new();
    // (value, byte offset in the outgoing area, type)
    let mut stack: Vec<(Value, i64, glcc_mir::Ty)> = Vec::new();
    let mut stack_off = 0i64;
    // Memory-class returns: the caller's result slot address rides as
    // the hidden first argument (pushed after the target so the
    // allocator sees a use, not a def).
    if let Some(res) = result
        && matches!(sel.isa.abi().ret_loc(&sig.ret), RetLoc::Memory)
    {
        let sret_reg = sel.isa.abi().sret_reg();
        let ty = mir.values[res].ty.clone();
        let slot = sel.ensure_slot(res, ty.size_bytes().max(1) as u32, glcc_mir::ty::ty_align(&ty).max(1) as u32);
        let addr = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::Lea),
            Width::W64,
            smallvec::smallvec![
                Operand::Reg(Reg::V(addr)),
                Operand::Mem(crate::machine::MemOperand {
                    base: Some(Reg::FI(slot)),
                    index: None,
                    scale: 0,
                    disp: 0,
                    sym: None
                })
            ],
        ));
        ops.push(Operand::FixedReg(Reg::V(addr), sret_reg));
        gp = 1;
    }
    // The enumeration index is the parameter position for the signature
    // lookup, distinct from the register counters: a stack-passed
    // argument consumes a parameter position but no register (SysV),
    // while the hidden sret pointer occupies register position 0.
    for (idx, arg) in args.iter().enumerate() {
        let ty = sig.params.get(idx).unwrap_or(&mir.values[*arg].ty).clone();
        match sel.isa.abi().param_loc(gp, fp, &ty) {
            ParamLoc::Reg(preg) if sel.isa.abi().aggregate_by_ref(&ty) => {
                // The convention passes this aggregate by reference: the
                // argument register carries the address of a caller-made
                // copy.
                let addr = by_ref_temp(sel, mir, *arg, &ty);
                match preg.class {
                    crate::machine::RegClass::Gpr => gp += 1,
                    crate::machine::RegClass::Vec | crate::machine::RegClass::Vmx => fp += 1,
                }
                // A pinned operand: no post-RA argument move is needed,
                // so it does not join `call_args`.
                ops.push(Operand::FixedReg(Reg::V(addr), preg));
            }
            ParamLoc::Reg(preg) => {
                let position = gp + fp;
                match preg.class {
                    crate::machine::RegClass::Gpr => gp += 1,
                    crate::machine::RegClass::Vec | crate::machine::RegClass::Vmx => fp += 1,
                }
                if ty.is_aggregate() && preg.class == crate::machine::RegClass::Vec {
                    // A struct that is one vector rides whole in one
                    // XMM register; load its 16 bytes from its address.
                    // Other aggregates reaching a single-register slot
                    // (decayed arrays) pass their address instead,
                    // through `value_vreg` below.
                    let addr = arg_mem(sel, mir, *arg, &ty);
                    let v = sel.alloc_vreg_class(crate::machine::RegClass::Vec);
                    sel.emit(MInst::new(op_id(Op::MovupsL), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(v)), Operand::Mem(addr)]));
                    reg_args.push(preg);
                    ops.push(Operand::Reg(Reg::V(v)));
                } else {
                    let v = sel.value_vreg(mir, *arg);
                    reg_args.push(preg);
                    ops.push(Operand::Reg(Reg::V(v)));
                    // Win64 duplicates a variadic call's floating-point
                    // arguments into their positional integer register so
                    // the callee's `va_list` (a pointer into the shadow
                    // space) can read them.
                    if sig.variadic && preg.class == crate::machine::RegClass::Vec && sel.isa.abi().shadow_space() > 0 {
                        let gpr = sel.isa.abi().arg_regs()[position];
                        let g = sel.alloc_vreg();
                        sel.emit(MInst::new(
                            op_id(Op::MovqX2G),
                            Width::W64,
                            smallvec::smallvec![Operand::Reg(Reg::V(g)), Operand::Reg(Reg::V(v))],
                        ));
                        reg_args.push(gpr);
                        ops.push(Operand::Reg(Reg::V(g)));
                    }
                }
            }
            ParamLoc::Regs(pregs, n) => {
                // Load each eightbyte piece from the aggregate's
                // address into a temp, pinned to its piece register.
                let addr = arg_mem(sel, mir, *arg, &ty);
                for (i, preg) in pregs.iter().take(n as usize).enumerate() {
                    let piece_bytes = (ty.size_bytes() - (i as u64) * 8).min(8);
                    let tmp = sel.alloc_vreg_class(if preg.class == crate::machine::RegClass::Vec {
                        crate::machine::RegClass::Vec
                    } else {
                        crate::machine::RegClass::Gpr
                    });
                    match preg.class {
                        crate::machine::RegClass::Vec | crate::machine::RegClass::Vmx => {
                            let op = if piece_bytes >= 8 { Op::MovsdL } else { Op::MovssL };
                            sel.emit(MInst::new(
                                op_id(op),
                                Width::W64,
                                smallvec::smallvec![
                                    Operand::Reg(Reg::V(tmp)),
                                    Operand::Mem(crate::machine::MemOperand {
                                        disp: addr.disp + (i as i64) * 8,
                                        ..addr.clone()
                                    })
                                ],
                            ));
                        }
                        _ => {
                            // Whole eightbyte; bytes past the struct's
                            // size are garbage on both sides and never
                            // consumed.
                            sel.emit(MInst::new(
                                op_id(Op::Load),
                                Width::W64,
                                smallvec::smallvec![
                                    Operand::Reg(Reg::V(tmp)),
                                    Operand::Mem(crate::machine::MemOperand {
                                        disp: addr.disp + (i as i64) * 8,
                                        ..addr.clone()
                                    })
                                ],
                            ));
                        }
                    }
                    match preg.class {
                        crate::machine::RegClass::Gpr => gp += 1,
                        crate::machine::RegClass::Vec | crate::machine::RegClass::Vmx => fp += 1,
                    }
                    ops.push(Operand::FixedReg(Reg::V(tmp), *preg));
                }
            }
            ParamLoc::Stack => {
                // Stack arguments consume no register slot; the
                // parameter index advanced above.
                let by_ref = sel.isa.abi().aggregate_by_ref(&ty);
                let align = if by_ref { 8 } else { super::abi::stack_arg_align(&ty) };
                stack_off = (stack_off + align - 1) / align * align;
                let slot = stack_off;
                stack_off += if by_ref { 8 } else { ty.size_bytes().next_multiple_of(8) as i64 };
                stack.push((*arg, slot, ty.clone()));
            }
        }
    }
    // Win64 reserves a 32-byte shadow store below rsp on every call, and
    // stack-passed arguments follow it. It keeps rsp fixed inside the
    // body (the unwind metadata only describes the prologue), so that
    // whole area is part of the frame and the prologue allocates it.
    // SysV has no shadow, and reserves the outgoing area around each
    // call instead.
    let shadow = sel.isa.abi().shadow_space();
    let stack_bytes = if shadow > 0 {
        let total = ((shadow + stack_off) as u64).next_multiple_of(16) as u32;
        sel.f.frame.outgoing_args = sel.f.frame.outgoing_args.max(total);
        0
    } else if stack.is_empty() {
        0
    } else {
        let total = (stack_off as u64).next_multiple_of(16) as i64;
        sel.emit(MInst::new(
            op_id(Op::SubI),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::P(PReg::gpr(regs::RSP))), Operand::Reg(Reg::P(PReg::gpr(regs::RSP))), Operand::Imm(total)],
        ));
        total
    };
    if shadow > 0 || !stack.is_empty() {
        for (arg, off, ty) in stack.iter() {
            if sel.isa.abi().aggregate_by_ref(ty) {
                // By-reference aggregate: the outgoing slot holds the
                // address of a caller-made copy.
                let addr = by_ref_temp(sel, mir, *arg, ty);
                sel.emit(MInst::new(
                    op_id(Op::Store),
                    Width::W64,
                    smallvec::smallvec![
                        Operand::Reg(Reg::V(addr)),
                        Operand::Mem(crate::machine::MemOperand {
                            base: Some(Reg::P(PReg::gpr(regs::RSP))),
                            index: None,
                            scale: 0,
                            disp: shadow + *off,
                            sym: None,
                        }),
                    ],
                ));
                continue;
            }
            if ty.is_aggregate() {
                // By-value aggregate: copy the bytes into the slot.
                let src = arg_mem(sel, mir, *arg, &ty);
                let dst = crate::machine::MemOperand {
                    base: Some(Reg::P(PReg::gpr(regs::RSP))),
                    index: None,
                    scale: 0,
                    disp: shadow + *off,
                    sym: None,
                };
                copy_bytes(sel, &dst, &src, ty.size_bytes(), glcc_mir::ty::ty_align(ty).max(1).max(8) as u64);
                continue;
            }
            if matches!(ty, glcc_mir::Ty::Vector { .. }) {
                let v = sel.value_vreg(mir, *arg);
                let dst = crate::machine::MemOperand {
                    base: Some(Reg::P(PReg::gpr(regs::RSP))),
                    index: None,
                    scale: 0,
                    disp: shadow + *off,
                    sym: None,
                };
                sel.emit(MInst::new(op_id(Op::MovupsS), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(v)), Operand::Mem(dst)]));
                continue;
            }
            let v = sel.value_vreg(mir, *arg);
            let (store_op, width) = if matches!(ty, glcc_mir::Ty::Float(_)) {
                let op = if crate::sel::is_wide_float(ty) {
                    Op::MovupsS
                } else if matches!(ty, glcc_mir::Ty::Float(glcc_mir::FloatKind::F64)) {
                    Op::MovsdS
                } else {
                    Op::MovssS
                };
                (op, Width::W64)
            } else {
                (Op::Store, value_width(ty))
            };
            sel.emit(MInst::new(
                op_id(store_op),
                width,
                smallvec::smallvec![
                    Operand::Reg(Reg::V(v)),
                    Operand::Mem(crate::machine::MemOperand {
                        base: Some(Reg::P(PReg::gpr(regs::RSP))),
                        index: None,
                        scale: 0,
                        disp: shadow + *off,
                        sym: None,
                    }),
                ],
            ));
        }
    }
    if sig.variadic && shadow == 0 {
        // SysV: %al holds the number of vector registers used. The
        // count is pinned in %rax for the call; a fixed early use
        // under a fixed late def of the same register is the
        // combination regalloc2 supports. Win64 passes no such count.
        let zero = sel.alloc_vreg();
        sel.emit(MInst::new(
            sel.isa.const_move_op(fp as i64),
            Width::W32,
            smallvec::smallvec![Operand::Reg(Reg::V(zero)), Operand::Imm(fp as i64)],
        ));
        ops.push(Operand::FixedReg(Reg::V(zero), PReg::gpr(regs::RAX)));
    }
    let op = match target {
        CallTarget::Direct(_) => Op::Call,
        CallTarget::Indirect(_) => Op::CallRm,
    };
    let mut call_inst = MInst::new(op_id(op), Width::W64, ops);
    call_inst.call_args = Some(reg_args);
    let call_index = sel.f.blocks[sel.cur_block() as usize].insts.len();
    sel.emit(call_inst);
    if let (Some(res), Some((temps, n))) = (result, ret_pieces) {
        // Unpack the returned pieces into the result's home slot,
        // rounded to whole eightbytes: the pieces carry full registers
        // (their tails are garbage past the struct's size, never read).
        let ty = mir.values[res].ty.clone();
        let slot = sel.ensure_slot(res, ty.size_bytes().next_multiple_of(8).max(1) as u32, glcc_mir::ty::ty_align(&ty).max(1).max(8) as u32);
        let pregs = match sel.isa.abi().ret_loc(&sig.ret) {
            RetLoc::Regs(p, _) => p,
            _ => unreachable!(),
        };
        for (i, tmp) in temps.iter().enumerate().take(n as usize) {
            let bytes = (ty.size_bytes() - (i as u64) * 8).min(8);
            let dst = crate::machine::MemOperand {
                base: Some(Reg::FI(slot)),
                index: None,
                scale: 0,
                disp: (i as i64) * 8,
                sym: None,
            };
            match pregs[i].class {
                crate::machine::RegClass::Vec | crate::machine::RegClass::Vmx => {
                    let op = if bytes >= 8 { Op::MovsdS } else { Op::MovssS };
                    sel.emit(MInst::new(op_id(op), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(*tmp)), Operand::Mem(dst)]));
                }
                _ => {
                    sel.emit(MInst::new(op_id(Op::Store), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(*tmp)), Operand::Mem(dst)]));
                }
            }
        }
    }
    if let (Some(res), Some(tmp)) = (result, ret_vec) {
        let ty = mir.values[res].ty.clone();
        let slot = sel.ensure_slot(res, ty.size_bytes().max(1) as u32, 16);
        let dst = crate::machine::MemOperand {
            base: Some(Reg::FI(slot)),
            index: None,
            scale: 0,
            disp: 0,
            sym: None,
        };
        sel.emit(MInst::new(
            op_id(Op::MovupsS),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(tmp)), Operand::Mem(dst)],
        ));
    }
    if stack_bytes > 0 {
        sel.emit(MInst::new(
            op_id(Op::AddI),
            Width::W64,
            smallvec::smallvec![
                Operand::Reg(Reg::P(PReg::gpr(regs::RSP))),
                Operand::Reg(Reg::P(PReg::gpr(regs::RSP))),
                Operand::Imm(stack_bytes)
            ],
        ));
    }
    (call_index, pin_out)
}

fn call_signature(sel: &FuncSel, callee: glcc_mir::InvokeCallee, sig: Option<glcc_mir::Signature>) -> glcc_mir::Signature {
    match (&callee, sig) {
        (glcc_mir::InvokeCallee::Func(f), _) => sel.module.funcs[*f].sig.clone(),
        (glcc_mir::InvokeCallee::Extern(e), _) => sel.module.externs[*e].sig.clone(),
        (glcc_mir::InvokeCallee::Indirect(_), Some(s)) => s,
        (glcc_mir::InvokeCallee::Indirect(_), None) => panic!("glcc native backend: indirect call without signature"),
    }
}

fn call_target(callee: glcc_mir::InvokeCallee) -> CallTarget {
    match callee {
        glcc_mir::InvokeCallee::Func(f) => CallTarget::Direct(SymTarget::Func(f)),
        glcc_mir::InvokeCallee::Extern(e) => CallTarget::Direct(SymTarget::Extern(e)),
        glcc_mir::InvokeCallee::Indirect(v) => CallTarget::Indirect(v),
    }
}

pub(super) fn call(sel: &mut FuncSel, mir: &Function, inst: Inst, callee: glcc_mir::InvokeCallee, args: &[Value], sig: Option<glcc_mir::Signature>) {
    let sig = call_signature(sel, callee, sig);
    emit_call_inst(sel, mir, mir.insts[inst].result, call_target(callee), args, &sig, false);
}

/// Lower an invoke: the call itself, a branch to its normal edge, and an
/// unwind-only edge to a trampoline that jumps to the landing pad. The
/// unwinder enters the trampoline (its address is the LSDA call-site
/// pad), so no branch instruction reaches it; the object layer records
/// the call's return address in the function's LSDA.
pub(super) fn invoke(
    sel: &mut FuncSel,
    mir: &Function,
    callee: glcc_mir::InvokeCallee,
    args: &[Value],
    sig: &glcc_mir::Signature,
    normal: glcc_mir::Block,
    normal_args: &[Value],
    unwind: glcc_mir::Block,
) {
    // The call's result is the normal block's first parameter (a MIR
    // invoke carries no result value of its own), so the call must not
    // define that parameter's vreg: the branch below does, through the
    // parameter move. The call writes a fresh vreg it passes along.
    let result = if sig.ret.is_void() { None } else { Some(mir.blocks[normal].params[0]) };
    let (call_index, call_dest) = emit_call_inst(sel, mir, result, call_target(callee), args, sig, true);
    let cur = sel.cur_block();
    let mut branch_args: Vec<crate::machine::VReg> = Vec::with_capacity(1 + normal_args.len());
    if let Some(result) = result {
        branch_args.push(match call_dest {
            Some(dest) => dest,
            None => sel.value_vreg(mir, result),
        });
    }
    for &arg in normal_args {
        branch_args.push(sel.value_vreg(mir, arg));
    }

    // The unwinder jumps straight into the landing pad, which is not a
    // CFG edge. Give each invoke its own forwarding block so the pad
    // never has two predecessors reachable from a multi-successor
    // block: the allocator rejects such a critical edge, and the pad
    // itself has no branch arguments (the payload arrives in
    // rax/rdx).
    let pad = unwind.index() as BlockId;
    let tramp = sel.new_block();
    // The LSDA names the trampoline as the call site's landing pad, so it
    // carries the pad's action chain rather than the pad block's own
    // (never-encoded) entry.
    sel.f.blocks[tramp as usize].eh_filters = sel.f.blocks[pad as usize].eh_filters.clone();
    sel.set_cur(tramp);
    sel.emit_branch(MInst::new(OpId::JMP, Width::W64, smallvec::smallvec![]), &[pad], &[&[]]);
    sel.set_cur(cur);

    sel.f.blocks[cur as usize].insts[call_index].eh_unwind = Some(tramp);
    sel.add_unwind_edge(tramp);

    sel.emit_branch(MInst::new(OpId::JMP, Width::W64, smallvec::smallvec![]), &[normal.index() as BlockId], &[&branch_args]);
}
