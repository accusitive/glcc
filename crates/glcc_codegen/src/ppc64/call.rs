use glcc_mir::{FloatKind, Function, Inst, Ty, Value};

use crate::isa::{ParamLoc, RetLoc};
use crate::machine::{MInst, Operand, PReg, Reg, SymOperand, SymTarget, Width};
use crate::sel::{FuncSel, ValLoc};

use super::abi;
use super::helpers::{check_no_quad, float_width};
use super::mem::copy_bytes;
use super::regs;
use super::tables::{Op, op_id};

enum CallTarget {
    Direct(SymTarget),
    Indirect(Value),
}

enum StackArg {
    Scalar(Value, Ty, i64),
    Aggregate(Value, Ty, i64),
}

/// Load one doubleword piece of an aggregate argument. The last piece
/// of a non-multiple-of-8 aggregate is loaded byte-exactly into a
/// zeroed temporary, so reads never run past the object.
fn load_chunk(sel: &mut FuncSel, addr: &crate::machine::MemOperand, total: u64, i: usize) -> crate::machine::VReg {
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
    let dst_slot = crate::machine::MemOperand {
        base: Some(Reg::FI(slot)),
        index: None,
        scale: 0,
        disp: 0,
        sym: None,
    };
    sel.emit(MInst::new(
        op_id(Op::Store),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(zero)), Operand::Mem(dst_slot.clone())],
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
        smallvec::smallvec![Operand::Reg(Reg::V(tmp)), Operand::Mem(dst_slot)],
    ));
    tmp
}

fn emit_call_inst(sel: &mut FuncSel, mir: &Function, result: Option<Value>, target: CallTarget, args: &[Value], sig: &glcc_mir::Signature) {
    let mut ops: smallvec::SmallVec<[Operand; 4]> = smallvec::SmallVec::new();
    let sret = matches!(sel.isa.abi().ret_loc(&sig.ret), RetLoc::Memory);

    if let Some(res) = result {
        check_no_quad(&sig.ret);
        match sel.isa.abi().ret_loc(&sig.ret) {
            RetLoc::Void => {}
            RetLoc::Reg(preg) => {
                let pin = match sel.value_loc(mir, res) {
                    ValLoc::Reg(vr) => vr,
                    ValLoc::Slot(_) => sel.alloc_vreg_class(preg.class),
                };
                sel.set_reg(res, pin);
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

    let mut gp = sret as usize;
    let mut fp = 0usize;
    let mut reg_args: smallvec::SmallVec<[PReg; 8]> = smallvec::SmallVec::new();
    reg_args.extend(target_preg);
    let mut stack: Vec<StackArg> = Vec::new();
    let mut stack_bytes = 0i64;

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
        gp = 1;
    }

    if sig.variadic {
        let mut slot = sret as usize;
        let mut idx = 0usize;
        for arg in args.iter() {
            let ty = sig.params.get(idx).cloned().unwrap_or_else(|| mir.values[*arg].ty.clone());
            idx += 1;
            check_no_quad(&ty);
            if ty.is_aggregate() {
                let chunks = abi::aggregate_slots(&ty).max(1);
                if slot + chunks <= 8 {
                    let addr = sel.mem_of(mir, *arg);
                    let total = ty.size_bytes();
                    for c in 0..chunks {
                        let tmp = load_chunk(sel, &addr, total, c);
                        ops.push(Operand::Reg(Reg::V(tmp)));
                        reg_args.push(PReg::gpr(3 + (slot + c) as u8));
                    }
                } else {
                    let off = 8 * slot.saturating_sub(8) as i64;
                    stack.push(StackArg::Aggregate(*arg, ty.clone(), off));
                    stack_bytes = stack_bytes.max(off + ty.size_bytes().next_multiple_of(8) as i64);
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
                    let off = 8 * slot.saturating_sub(8) as i64;
                    stack.push(StackArg::Scalar(*arg, ty.clone(), off));
                    stack_bytes = stack_bytes.max(off + 8);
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
                    let off = 8 * slot.saturating_sub(8) as i64;
                    stack.push(StackArg::Scalar(*arg, ty.clone(), off));
                    stack_bytes = stack_bytes.max(off + 8);
                }
            }
            slot += 1;
        }
    } else {
        let mut idx = 0usize;
        for arg in args.iter() {
            let ty = sig.params.get(idx).cloned().unwrap_or_else(|| mir.values[*arg].ty.clone());
            idx += 1;
            check_no_quad(&ty);
            match sel.isa.abi().param_loc(gp, fp, &ty) {
                ParamLoc::Reg(preg) => {
                    match preg.class {
                        crate::machine::RegClass::Gpr => gp += 1,
                        crate::machine::RegClass::Vec => fp += 1,
                    }
                    ops.push(Operand::Reg(Reg::V(sel.value_vreg(mir, *arg))));
                    reg_args.push(preg);
                }
                ParamLoc::Regs(pregs, n) => {
                    let addr = sel.mem_of(mir, *arg);
                    let total = ty.size_bytes();
                    for (i, preg) in pregs.iter().take(n as usize).enumerate() {
                        let tmp = load_chunk(sel, &addr, total, i);
                        ops.push(Operand::Reg(Reg::V(tmp)));
                        reg_args.push(*preg);
                        match preg.class {
                            crate::machine::RegClass::Gpr => gp += 1,
                            crate::machine::RegClass::Vec => fp += 1,
                        }
                    }
                }
                ParamLoc::Stack => {
                    let align = glcc_mir::ty::ty_align(&ty).max(1).max(8) as i64;
                    stack_bytes = (stack_bytes + align - 1) / align * align;
                    let off = stack_bytes;
                    stack_bytes += ty.size_bytes().next_multiple_of(8) as i64;
                    if ty.is_aggregate() {
                        stack.push(StackArg::Aggregate(*arg, ty.clone(), off));
                    } else {
                        stack.push(StackArg::Scalar(*arg, ty.clone(), off));
                    }
                }
            }
        }
    }

    // Every callee stores its LR at callerSP+16, and variadic callees
    // additionally spill registers to callerSP+48; stack arguments
    // start at callerSP+112. Reserve the whole temporary area for every
    // call so the callee never writes into our own frame.
    let need = (112 + stack_bytes + 15) / 16 * 16;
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
                let disp = 112 + *off;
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
                        Width::W64,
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
            StackArg::Aggregate(v, ty, off) => {
                let src = sel.mem_of(mir, *v);
                let dst = crate::machine::MemOperand {
                    base: Some(Reg::P(sp)),
                    index: None,
                    scale: 0,
                    disp: 112 + *off,
                    sym: None,
                };
                copy_bytes(sel, &dst, &src, ty.size_bytes(), glcc_mir::ty::ty_align(ty).max(1).max(8) as u64);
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
