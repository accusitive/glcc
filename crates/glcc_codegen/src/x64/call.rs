use glcc_mir::{Function, Inst, Value};

use crate::isa::{ParamLoc, RetLoc};
use crate::machine::{MInst, OpId, Operand, PReg, Reg, SymOperand, SymTarget, Width};
use crate::sel::{FuncSel, ValLoc, value_width};

use super::mem::copy_bytes;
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
fn emit_call_inst(sel: &mut FuncSel, mir: &Function, result: Option<Value>, target: CallTarget, args: &[Value], sig: &glcc_mir::Signature) {
    let mut ops: smallvec::SmallVec<[Operand; 4]> = smallvec::SmallVec::new();
    // Aggregate returns: piece temps defined by the call, unpacked
    // into a fresh home slot afterwards.
    let mut ret_pieces: Option<(smallvec::SmallVec<[crate::machine::VReg; 2]>, u64)> = None;
    // Every argument rides a fresh single-use pin vreg: a MIR value
    // reused across calls would otherwise carry fixed constraints to
    // several different registers, which the allocator resolves
    // poorly. Results are the same: the call defines a fresh vreg that
    // becomes the result value's register.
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
                    ValLoc::Slot(_) => sel.alloc_vreg_class(match preg.class {
                        crate::machine::RegClass::Vec => crate::machine::RegClass::Vec,
                        _ => crate::machine::RegClass::Gpr,
                    }),
                };
                sel.set_reg(res, pin);
                ops.push(Operand::FixedReg(Reg::V(pin), preg));
            }
            RetLoc::Regs(pregs, n) => {
                let mut temps = smallvec::SmallVec::<[crate::machine::VReg; 2]>::new();
                for preg in pregs.iter().take(n as usize) {
                    let tmp = sel.alloc_vreg_class(if preg.class == crate::machine::RegClass::Vec { crate::machine::RegClass::Vec } else { crate::machine::RegClass::Gpr });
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
            ops.push(Operand::Sym(SymOperand { target: sym, reloc: crate::machine::RelocKind::Plt32, addend: 0 }));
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
    // Parameter index for the signature lookup: distinct from the
    // register counters, because a stack-passed argument consumes a
    // parameter position but no register (SysV).
    let mut idx = 0usize;
    let mut reg_args: smallvec::SmallVec<[PReg; 8]> = smallvec::SmallVec::new();
    // (value, byte offset in the outgoing area, type)
    let mut stack: Vec<(Value, i64, glcc_mir::Ty)> = Vec::new();
    let mut stack_off = 0i64;
    // Memory-class returns: the caller's result slot address rides as
    // the hidden first argument (pushed after the target so the
    // allocator sees a use, not a def).
    if let Some(res) = result {
        if matches!(sel.isa.abi().ret_loc(&sig.ret), RetLoc::Memory) {
            let ty = mir.values[res].ty.clone();
            let slot = sel.slot(ty.size_bytes().max(1) as u32, glcc_mir::ty::ty_align(&ty).max(1) as u32);
            let addr = sel.alloc_vreg();
            sel.emit(MInst::new(
                op_id(Op::Lea),
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(addr)), Operand::Mem(crate::machine::MemOperand { base: Some(Reg::FI(slot)), index: None, scale: 0, disp: 0, sym: None })],
            ));
            ops.push(Operand::FixedReg(Reg::V(addr), PReg::gpr(regs::RDI)));
            sel.set_slot(res, slot);
            gp = 1;
        }
    }
    for arg in args.iter() {
        // The hidden sret pointer occupies parameter position 0.
        let ty = sig.params.get(idx).unwrap_or(&mir.values[*arg].ty).clone();
        idx += 1;
        match sel.isa.abi().param_loc(gp, fp, &ty) {
            ParamLoc::Reg(preg) => {
                match preg.class {
                    crate::machine::RegClass::Gpr => gp += 1,
                    crate::machine::RegClass::Vec => fp += 1,
                }
                reg_args.push(preg);
                ops.push(Operand::Reg(Reg::V(sel.value_vreg(mir, *arg))));
            }
            ParamLoc::Regs(pregs, n) => {
                // Load each eightbyte piece from the aggregate's
                // address into a temp, pinned to its piece register.
                let addr = sel.mem_of(mir, *arg);
                for (i, preg) in pregs.iter().take(n as usize).enumerate() {
                    let piece_bytes = (ty.size_bytes() - (i as u64) * 8).min(8);
                    let tmp = sel.alloc_vreg_class(if preg.class == crate::machine::RegClass::Vec {
                        crate::machine::RegClass::Vec
                    } else {
                        crate::machine::RegClass::Gpr
                    });
                    match preg.class {
                        crate::machine::RegClass::Vec => {
                            let op = if piece_bytes >= 8 { Op::MovsdL } else { Op::MovssL };
                            sel.emit(MInst::new(op_id(op), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(tmp)), Operand::Mem(crate::machine::MemOperand { disp: addr.disp + (i as i64) * 8, ..addr.clone() })]));
                        }
                        _ => {
                            // Whole eightbyte; bytes past the struct's
                            // size are garbage on both sides and never
                            // consumed.
                            sel.emit(MInst::new(op_id(Op::Load), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(tmp)), Operand::Mem(crate::machine::MemOperand { disp: addr.disp + (i as i64) * 8, ..addr.clone() })]));
                        }
                    }
                    match preg.class {
                        crate::machine::RegClass::Gpr => gp += 1,
                        crate::machine::RegClass::Vec => fp += 1,
                    }
                    ops.push(Operand::FixedReg(Reg::V(tmp), *preg));
                }
            }
            ParamLoc::Stack => {
                // Stack arguments consume no register slot; the
                // parameter index advanced above.
                let align = glcc_mir::ty::ty_align(&ty).max(1).max(8) as i64;
                stack_off = (stack_off + align - 1) / align * align;
                let slot = stack_off;
                stack_off += ty.size_bytes().next_multiple_of(8) as i64;
                stack.push((*arg, slot, ty.clone()));
            }
        }
    }
    // Stack arguments: reserve (16-aligned) scratch below rsp, store
    // each argument at [rsp + off] (first stack argument lowest), and
    // pop it all after the call. The callee reads them at rbp+16+.
    let stack_bytes = if stack.is_empty() {
        0
    } else {
        let total = (stack_off as u64).next_multiple_of(16) as i64;
        sel.emit(MInst::new(
            op_id(Op::SubI),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::P(PReg::gpr(regs::RSP))), Operand::Reg(Reg::P(PReg::gpr(regs::RSP))), Operand::Imm(total)],
        ));
        for (arg, off, ty) in stack.iter() {
            if ty.is_aggregate() {
                // By-value aggregate: copy the bytes into the slot.
                let src = sel.mem_of(mir, *arg);
                let dst = crate::machine::MemOperand {
                    base: Some(Reg::P(PReg::gpr(regs::RSP))),
                    index: None,
                    scale: 0,
                    disp: *off,
                    sym: None,
                };
                copy_bytes(sel, &dst, &src, ty.size_bytes(), glcc_mir::ty::ty_align(ty).max(1).max(8) as u64);
                continue;
            }
            let v = sel.value_vreg(mir, *arg);
            let (store_op, width) = if matches!(ty, glcc_mir::Ty::Float(_)) {
                (if matches!(ty, glcc_mir::Ty::Float(glcc_mir::FloatKind::F64)) { Op::MovsdS } else { Op::MovssS }, Width::W64)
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
                        disp: *off,
                        sym: None,
                    }),
                ],
            ));
        }
        total
    };
    if sig.variadic {
        // SysV: %al holds the number of vector registers used. The
        // count is pinned in %rax for the call; a fixed early use
        // under a fixed late def of the same register is the
        // combination regalloc2 supports.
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
    sel.emit(call_inst);
    if let (Some(res), Some((temps, n))) = (result, ret_pieces) {
        // Unpack the returned pieces into the result's home slot,
        // rounded to whole eightbytes: the pieces carry full registers
        // (their tails are garbage past the struct's size, never read).
        let ty = mir.values[res].ty.clone();
        let slot = sel.slot(ty.size_bytes().next_multiple_of(8).max(1) as u32, glcc_mir::ty::ty_align(&ty).max(1).max(8) as u32);
        sel.set_slot(res, slot);
        let pregs = match sel.isa.abi().ret_loc(&sig.ret) {
            RetLoc::Regs(p, _) => p,
            _ => unreachable!(),
        };
        for (i, tmp) in temps.iter().enumerate().take(n as usize) {
            let bytes = (ty.size_bytes() - (i as u64) * 8).min(8);
            let dst = crate::machine::MemOperand { base: Some(Reg::FI(slot)), index: None, scale: 0, disp: (i as i64) * 8, sym: None };
            match pregs[i].class {
                crate::machine::RegClass::Vec => {
                    let op = if bytes >= 8 { Op::MovsdS } else { Op::MovssS };
                    sel.emit(MInst::new(op_id(op), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(*tmp)), Operand::Mem(dst)]));
                }
                _ => {
                    sel.emit(MInst::new(op_id(Op::Store), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(*tmp)), Operand::Mem(dst)]));
                }
            }
        }
    }
    if stack_bytes > 0 {
        sel.emit(MInst::new(
            op_id(Op::AddI),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::P(PReg::gpr(regs::RSP))), Operand::Reg(Reg::P(PReg::gpr(regs::RSP))), Operand::Imm(stack_bytes)],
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
