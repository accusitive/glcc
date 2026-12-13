use glcc_mir::{FloatKind, Function, Inst, Ty, Value};

use crate::isa::{ParamLoc, RetLoc};
use crate::machine::{MInst, Operand, PReg, Reg, SymOperand, SymTarget, Width};
use crate::sel::{FuncSel, ValLoc, value_width};

use super::abi;
use super::helpers::{check_no_quad, float_width};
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
    let (op, width) = if matches!(arg_ty, Ty::Vector { .. }) {
        (Op::VStore, Width::W128)
    } else {
        match &arg_ty {
            Ty::Float(_) => {
                check_no_quad(&arg_ty);
                (Op::FStore, float_width(mir, arg))
            }
            _ => (Op::Store, value_width(&arg_ty)),
        }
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

enum StackArg {
    Scalar(Value, Ty, i64),
    /// Whole or partial aggregate image at `disp`, copied from
    /// `src_off` for `len` bytes of the source object.
    Aggregate(Value, Ty, i64, i64, u64),
    /// A VMX vector already homed in frame slot 0 of `len` bytes at
    /// `src_off`, copied to `disp` in the outgoing area.
    Homed(u32, i64, u64),
}

/// Load one doubleword piece of an aggregate argument. The last piece
/// of a non-multiple-of-8 aggregate is loaded byte-exactly into a
/// zeroed temporary, so reads never run past the object.
pub(super) fn load_chunk(sel: &mut FuncSel, addr: &crate::machine::MemOperand, total: u64, i: usize) -> crate::machine::VReg {
    let off = 8 * i as i64;
    if total.saturating_sub(8 * i as u64) >= 8 {
        let tmp = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::Load),
            Width::W64,
            smallvec::smallvec![
                Operand::Reg(Reg::V(tmp)),
                Operand::Mem(crate::machine::MemOperand {
                    disp: addr.disp + off,
                    ..addr.clone()
                }),
            ],
        ));
        return tmp;
    }
    let slot = sel.slot(8, 8);
    let zero = sel.alloc_vreg();
    sel.emit(MInst::new(
        sel.isa.const_move_op(0),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(zero)), Operand::Imm(0)],
    ));
    // An aggregate of at most one doubleword is right-justified in
    // its register (low bits); larger aggregates pack each
    // doubleword chunk big-endian, so the final partial chunk sits
    // in the high bytes.
    let within = if total <= 8 { (8 - total) as i64 } else { 0 };
    let dst_slot = crate::machine::MemOperand {
        base: Some(Reg::FI(slot)),
        index: None,
        scale: 0,
        disp: within,
        sym: None,
    };
    let zero_slot = crate::machine::MemOperand { disp: 0, ..dst_slot.clone() };
    sel.emit(MInst::new(
        op_id(Op::Store),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(zero)), Operand::Mem(zero_slot.clone())],
    ));
    let src = crate::machine::MemOperand {
        disp: addr.disp + off,
        ..addr.clone()
    };
    let len = total - 8 * i as u64;
    copy_bytes(sel, &dst_slot, &src, len, 1);
    let tmp = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::Load),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(tmp)), Operand::Mem(zero_slot)],
    ));
    tmp
}

fn emit_call_inst(sel: &mut FuncSel, mir: &Function, result: Option<Value>, target: CallTarget, args: &[Value], sig: &glcc_mir::Signature) {
    let mut ops: smallvec::SmallVec<[Operand; 4]> = smallvec::SmallVec::new();
    let sret = matches!(sel.isa.abi().ret_loc(&sig.ret), RetLoc::Memory);

    // Xenon small aggregates arrive right-justified in r3 but are
    // slot-backed values in MIR; materialize them after the call.
    let mut agg_post: Option<(crate::machine::VReg, u32, Ty)> = None;
    if let Some(res) = result {
        check_no_quad(&sig.ret);
        match sel.isa.abi().ret_loc(&sig.ret) {
            RetLoc::Void => {}
            RetLoc::Reg(preg) => {
                let pin = match sel.value_loc(mir, res) {
                    ValLoc::Reg(vr) => vr,
                    ValLoc::Slot(_) => sel.alloc_vreg_class(preg.class),
                };
                let ty = mir.values[res].ty.clone();
                if ty.is_aggregate() {
                    let slot = sel.slot(ty.size_bytes().next_multiple_of(8).max(8) as u32, glcc_mir::ty::ty_align(&ty).max(1).max(8) as u32);
                    sel.set_slot(res, slot);
                    agg_post = Some((pin, slot, ty));
                } else {
                    sel.set_reg(res, pin);
                }
                ops.push(Operand::FixedReg(Reg::V(pin), preg));
            }
            RetLoc::Regs(pregs, n) => {
                for preg in pregs.iter().take(n as usize) {
                    let tmp = sel.alloc_vreg_class(preg.class);
                    ops.push(Operand::FixedReg(Reg::V(tmp), *preg));
                }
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
            ops.push(Operand::Reg(Reg::V(sel.value_vreg(mir, v))));
            target_preg = Some(PReg::gpr(regs::CALL_SCRATCH));
        }
    }

    let mut fp = 0usize;
    let mut vmx = 0usize;
    let mut reg_args: smallvec::SmallVec<[PReg; 8]> = smallvec::SmallVec::new();
    reg_args.extend(target_preg);
    let mut stack: Vec<StackArg> = Vec::new();
    let mut stack_end = 0i64;

    if sret {
        let ty = match result {
            Some(res) => mir.values[res].ty.clone(),
            None => sig.ret.clone(),
        };
        let slot = sel.slot(ty.size_bytes().max(1) as u32, glcc_mir::ty::ty_align(&ty).max(1).max(8) as u32);
        if let Some(res) = result {
            sel.set_slot(res, slot);
        }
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
                }),
            ],
        ));
        // The hidden pointer is a fixed use, not a plain call argument:
        // its pin already puts it in r3, and call_args tracks only the
        // plain register operands the post-RA move pass rewrites.
        ops.push(Operand::FixedReg(Reg::V(addr), PReg::gpr(3)));
    }

    if sig.variadic {
        let mut slot = sret as usize;
        for (idx, arg) in args.iter().enumerate() {
            let ty = sig.params.get(idx).cloned().unwrap_or_else(|| mir.values[*arg].ty.clone());
            check_no_quad(&ty);
            slot = abi::param_slot_pad(slot, &ty);
            if super::vmx::is_vector(&ty) {
                let vr = sel.value_vreg(mir, *arg);
                if vmx < regs::VMX_ARG_REGS.len() {
                    ops.push(Operand::Reg(Reg::V(vr)));
                    reg_args.push(regs::VMX_ARG_REGS[vmx]);
                    vmx += 1;
                }
                let home = super::vmx::vec_slot(sel);
                super::vmx::store_vec(sel, vr, home);
                let addr = crate::machine::MemOperand {
                    base: Some(Reg::FI(home)),
                    index: None,
                    scale: 0,
                    disp: 0,
                    sym: None,
                };
                let in_regs = if slot < 8 { (8 - slot).min(2) } else { 0 };
                for c in 0..in_regs {
                    let tmp = load_chunk(sel, &addr, 16, c);
                    ops.push(Operand::Reg(Reg::V(tmp)));
                    reg_args.push(PReg::gpr(3 + (slot + c) as u8));
                }
                if in_regs < 2 {
                    let disp = abi::param_slot_disp(slot + in_regs, sel.isa.xenon());
                    stack.push(StackArg::Homed(home, disp, 16 - 8 * in_regs as u64));
                    stack_end = stack_end.max(abi::param_slot_disp(slot + 2, sel.isa.xenon()));
                }
                slot += 2;
                continue;
            }
            if ty.is_aggregate() {
                let chunks = abi::aggregate_slots(&ty).max(1);
                let total = ty.size_bytes();
                let in_regs = if slot < 8 { (8 - slot).min(chunks) } else { 0 };
                if in_regs > 0 {
                    let addr = arg_mem(sel, mir, *arg, &ty);
                    for c in 0..in_regs {
                        let tmp = load_chunk(sel, &addr, total, c);
                        ops.push(Operand::Reg(Reg::V(tmp)));
                        reg_args.push(PReg::gpr(3 + (slot + c) as u8));
                    }
                }
                if in_regs < chunks {
                    let disp = abi::param_slot_disp(slot + in_regs, sel.isa.xenon());
                    let src_off = 8 * in_regs as i64;
                    let len = total - src_off as u64;
                    stack.push(StackArg::Aggregate(*arg, ty.clone(), disp, src_off, len));
                    stack_end = stack_end.max(abi::param_slot_disp(slot + chunks, sel.isa.xenon()));
                }
                slot += chunks;
                continue;
            }

            if matches!(ty, Ty::Float(_)) {
                // The slot holds the bit pattern; the FPR copy serves
                // named float parameters.
                let bits = sel.alloc_vreg();
                let w = float_width(mir, *arg);
                let arg_v = sel.value_vreg(mir, *arg);
                sel.emit(MInst::new(
                    op_id(Op::VecToGpr),
                    w,
                    smallvec::smallvec![Operand::Reg(Reg::V(bits)), Operand::Reg(Reg::V(arg_v))],
                ));
                if slot < 8 {
                    ops.push(Operand::Reg(Reg::V(bits)));
                    reg_args.push(PReg::gpr(3 + slot as u8));
                } else {
                    let disp = abi::scalar_slot_disp(slot, ty.size_bytes(), sel.isa.xenon());
                    stack.push(StackArg::Scalar(*arg, ty.clone(), disp));
                    stack_end = stack_end.max(abi::param_slot_disp(slot, sel.isa.xenon()) + 8);
                }
                if fp < regs::VEC_ARG_REGS.len() {
                    ops.push(Operand::Reg(Reg::V(sel.value_vreg(mir, *arg))));
                    reg_args.push(regs::VEC_ARG_REGS[fp]);
                    fp += 1;
                }
            } else {
                let v = sel.value_vreg(mir, *arg);
                if slot < 8 {
                    ops.push(Operand::Reg(Reg::V(v)));
                    reg_args.push(PReg::gpr(3 + slot as u8));
                } else {
                    let disp = abi::scalar_slot_disp(slot, ty.size_bytes(), sel.isa.xenon());
                    stack.push(StackArg::Scalar(*arg, ty.clone(), disp));
                    stack_end = stack_end.max(abi::param_slot_disp(slot, sel.isa.xenon()) + 8);
                }
            }
            slot += 1;
        }
    } else {
        let mut slot = sret as usize;
        for (idx, arg) in args.iter().enumerate() {
            let ty = sig.params.get(idx).cloned().unwrap_or_else(|| mir.values[*arg].ty.clone());
            check_no_quad(&ty);
            slot = abi::param_slot_pad(slot, &ty);
            // GP registers are assigned by unified slot (r3+slot),
            // while FPRs and VMX registers use their own counters;
            // param_loc's budgets are the slot index and, for
            // vector parameters, the VMX counter.
            let budget = if super::vmx::is_vector(&ty) { vmx } else { fp };
            match sel.isa.abi().param_loc(slot, budget, &ty) {
                ParamLoc::Reg(preg) => {
                    match preg.class {
                        crate::machine::RegClass::Vec => fp += 1,
                        crate::machine::RegClass::Vmx => vmx += 1,
                        crate::machine::RegClass::Gpr => {}
                    }
                    ops.push(Operand::Reg(Reg::V(sel.value_vreg(mir, *arg))));
                    reg_args.push(preg);
                    slot += if super::vmx::is_vector(&ty) { 2 } else { 1 };
                }
                ParamLoc::Regs(pregs, n) => {
                    let addr = arg_mem(sel, mir, *arg, &ty);
                    let total = ty.size_bytes();
                    let chunks = abi::aggregate_slots(&ty);
                    for (i, preg) in pregs.iter().take(n as usize).enumerate() {
                        let tmp = load_chunk(sel, &addr, total, i);
                        ops.push(Operand::Reg(Reg::V(tmp)));
                        reg_args.push(*preg);
                        if preg.class == crate::machine::RegClass::Vec {
                            fp += 1;
                        }
                    }
                    if (n as usize) < chunks {
                        let disp = abi::param_slot_disp(slot + n as usize, sel.isa.xenon());
                        let src_off = 8 * n as i64;
                        stack.push(StackArg::Aggregate(*arg, ty.clone(), disp, src_off, total - src_off as u64));
                        stack_end = stack_end.max(abi::param_slot_disp(slot + chunks, sel.isa.xenon()));
                    }
                    slot += chunks;
                }
                ParamLoc::Stack => {
                    if super::vmx::is_vector(&ty) {
                        let vr = sel.value_vreg(mir, *arg);
                        let home = super::vmx::vec_slot(sel);
                        super::vmx::store_vec(sel, vr, home);
                        let disp = abi::param_slot_disp(slot, sel.isa.xenon());
                        stack.push(StackArg::Homed(home, disp, 16));
                        stack_end = stack_end.max(abi::param_slot_disp(slot + 2, sel.isa.xenon()));
                        slot += 2;
                    } else if ty.is_aggregate() {
                        let disp = abi::param_slot_disp(slot, sel.isa.xenon());
                        stack.push(StackArg::Aggregate(*arg, ty.clone(), disp, 0, ty.size_bytes()));
                        stack_end = stack_end.max(disp + ty.size_bytes().next_multiple_of(8) as i64);
                        slot += abi::aggregate_slots(&ty).max(1);
                    } else {
                        let disp = abi::scalar_slot_disp(slot, ty.size_bytes(), sel.isa.xenon());
                        stack.push(StackArg::Scalar(*arg, ty.clone(), disp));
                        stack_end = stack_end.max(abi::param_slot_disp(slot, sel.isa.xenon()) + 8);
                        slot += 1;
                    }
                }
            }
        }
    }

    // Every callee stores its LR in its linkage area, and variadic
    // callees additionally spill registers into the unified
    // parameter area (callerSP+48 on ELFv1, callerSP+16 on Xenon,
    // where the LR save is below the SP instead). Reserve the
    // whole temporary area (at least the eight register slots) for
    // every call so the callee never writes into our own frame.
    let min_need = abi::param_slot_disp(8, sel.isa.xenon());
    let need = (stack_end.max(min_need) + 15) / 16 * 16;
    let sp = PReg::gpr(regs::SP);
    if need > 0 {
        sel.emit(MInst::new(
            op_id(Op::SubI),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::P(sp)), Operand::Reg(Reg::P(sp)), Operand::Imm(need)],
        ));
    }
    for item in &stack {
        match item {
            StackArg::Scalar(v, ty, off) => {
                let disp = *off;
                let v = sel.value_vreg(mir, *v);
                if matches!(ty, Ty::Float(_)) {
                    let width = if matches!(ty, Ty::Float(FloatKind::F64)) { Width::W64 } else { Width::W32 };
                    sel.emit(MInst::new(
                        op_id(Op::FStore),
                        width,
                        smallvec::smallvec![
                            Operand::Reg(Reg::V(v)),
                            Operand::Mem(crate::machine::MemOperand {
                                base: Some(Reg::P(sp)),
                                index: None,
                                scale: 0,
                                disp,
                                sym: None
                            }),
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
                                disp,
                                sym: None
                            }),
                        ],
                    ));
                }
            }
            StackArg::Aggregate(v, ty, off, src_off, len) => {
                let mut src = arg_mem(sel, mir, *v, ty);
                src.disp += *src_off;
                let dst = crate::machine::MemOperand {
                    base: Some(Reg::P(sp)),
                    index: None,
                    scale: 0,
                    disp: *off,
                    sym: None,
                };
                copy_bytes(sel, &dst, &src, *len, glcc_mir::ty::ty_align(ty).max(1).max(8) as u64);
            }
            StackArg::Homed(slot, off, len) => {
                let src = crate::machine::MemOperand {
                    base: Some(Reg::FI(*slot)),
                    index: None,
                    scale: 0,
                    disp: 0,
                    sym: None,
                };
                let dst = crate::machine::MemOperand {
                    base: Some(Reg::P(sp)),
                    index: None,
                    scale: 0,
                    disp: *off,
                    sym: None,
                };
                copy_bytes(sel, &dst, &src, *len, 8);
            }
        }
    }

    let op = match target {
        CallTarget::Direct(_) => Op::Bl,
        CallTarget::Indirect(_) => Op::Blr,
    };
    let mut call_inst = MInst::new(op_id(op), Width::W64, ops);
    call_inst.call_args = Some(reg_args);
    sel.emit(call_inst);

    if let Some((pin, slot, ty)) = agg_post {
        let size = ty.size_bytes();
        let src = if size < 8 {
            let shifted = sel.alloc_vreg();
            sel.emit(MInst::new(
                op_id(Op::ShlI),
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(shifted)), Operand::Reg(Reg::V(pin)), Operand::Imm((8 - size) as i64 * 8)],
            ));
            shifted
        } else {
            pin
        };
        sel.emit(MInst::new(
            op_id(Op::Store),
            Width::W64,
            smallvec::smallvec![
                Operand::Reg(Reg::V(src)),
                Operand::Mem(crate::machine::MemOperand {
                    base: Some(Reg::FI(slot)),
                    index: None,
                    scale: 0,
                    disp: 0,
                    sym: None
                }),
            ],
        ));
    }

    if need > 0 {
        sel.emit(MInst::new(
            op_id(Op::AddI),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::P(sp)), Operand::Reg(Reg::P(sp)), Operand::Imm(need)],
        ));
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
