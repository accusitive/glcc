use glcc_mir::{Function, Inst, InstKind, Value};

use crate::machine::{MInst, Operand, PReg, Reg, SymOperand, SymTarget, Width};
use crate::sel::{FuncSel, ValLoc, gep_layout, result_vreg};

use super::helpers::adjust_sp;
use super::tables::{Op, op_id};

/// Address of a function/global/extern. The 32-bit `lis/addi` pair is
/// enough for the PS3-era address space and stays link-time relocatable
/// through `R_PPC64_ADDR16_HA`/`LO`.
pub(super) fn addr(sel: &mut FuncSel, mir: &Function, inst: Inst, target: SymTarget) {
    let dst = result_vreg(sel, mir, inst);
    if let SymTarget::Global(g) = target {
        if sel.module.globals[g.index()].tls {
            panic!("glcc native backend: thread-local storage is not yet supported on ppc64");
        }
    }
    let mem = crate::machine::MemOperand {
        base: None,
        index: None,
        scale: 0,
        disp: 0,
        sym: Some(SymOperand {
            target,
            reloc: crate::machine::RelocKind::PpcAddrHi,
            addend: 0,
        }),
    };
    sel.emit(MInst::new(op_id(Op::Lea), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(mem)]));
}

pub(super) fn gep(sel: &mut FuncSel, mir: &Function, inst: Inst) {
    let InstKind::GetElementPtr { base, indices } = mir.insts[inst].kind.clone() else {
        unreachable!()
    };
    let (disp, dyn_terms) = gep_layout(mir, base, &indices);
    let dst = result_vreg(sel, mir, inst);
    let base_reg = match sel.value_loc(mir, base) {
        ValLoc::Slot(s) => Reg::FI(s),
        ValLoc::Reg(vr) => Reg::V(vr),
    };

    // PowerPC has no scaled addressing, but the Lea encoder shifts a
    // single index register by `scale`. Keep one power-of-two term as
    // that index and fold the rest into register additions.
    let mut index: Option<(crate::machine::VReg, u8)> = None;
    for (v, size) in dyn_terms {
        let vr = sel.value_vreg(mir, v);
        if index.is_none() && (size == 1 || (size.is_power_of_two() && size <= 8)) {
            index = Some((vr, size.ilog2() as u8));
            continue;
        }
        let scaled = if size == 1 {
            vr
        } else {
            let tmp = sel.alloc_vreg_note("gep tmp");
            sel.emit(MInst::new(
                op_id(Op::MulI),
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(tmp)), Operand::Reg(Reg::V(vr)), Operand::Imm(size as i64)],
            ));
            tmp
        };
        index = Some(match index {
            None => (scaled, 0),
            Some((prev, _)) => {
                let sum = sel.alloc_vreg_note("gep sum");
                sel.emit(MInst::new(
                    op_id(Op::AddRR),
                    Width::W64,
                    smallvec::smallvec![Operand::Reg(Reg::V(sum)), Operand::Reg(Reg::V(prev)), Operand::Reg(Reg::V(scaled))],
                ));
                (sum, 0)
            }
        });
    }

    let (index, scale) = index.map(|(v, s)| (Some(v), s)).unwrap_or((None, 0));
    let mem = crate::machine::MemOperand {
        base: Some(base_reg),
        index: index.map(Reg::V),
        scale,
        disp,
        sym: None,
    };
    sel.emit(MInst::new(op_id(Op::Lea), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(mem)]));
}

pub(super) fn mem_intrinsic(sel: &mut FuncSel, mir: &Function, inst: Inst, name: &'static str, args: &[Value], extra: Option<(i64, i64)>) {
    let arg_regs = sel.isa.abi().arg_regs();
    let mut ops: smallvec::SmallVec<[Operand; 4]> = smallvec::SmallVec::new();
    if let Some(res) = mir.insts[inst].result {
        ops.push(Operand::FixedReg(Reg::V(sel.value_vreg(mir, res)), sel.isa.abi().ret_reg()));
    }
    ops.push(Operand::Sym(SymOperand {
        target: SymTarget::Named(name),
        reloc: crate::machine::RelocKind::Plt32,
        addend: 0,
    }));

    let mut pregs: smallvec::SmallVec<[PReg; 8]> = smallvec::SmallVec::new();
    for (i, arg) in args.iter().enumerate() {
        ops.push(Operand::Reg(Reg::V(sel.value_vreg(mir, *arg))));
        pregs.push(arg_regs[i]);
    }
    if let Some((len, byte)) = extra {
        let imm_arg = |sel: &mut FuncSel, ops: &mut smallvec::SmallVec<[Operand; 4]>, pregs: &mut smallvec::SmallVec<[PReg; 8]>, slot: usize, v: i64, width: Width| {
            let vr = sel.alloc_vreg();
            sel.emit(MInst::new(sel.isa.const_move_op(v), width, smallvec::smallvec![Operand::Reg(Reg::V(vr)), Operand::Imm(v)]));
            ops.push(Operand::Reg(Reg::V(vr)));
            pregs.push(arg_regs[slot]);
        };
        if name == "memset" {
            imm_arg(sel, &mut ops, &mut pregs, 1, byte, Width::W32);
        }
        imm_arg(sel, &mut ops, &mut pregs, 2, len, Width::W64);
    }
    let mut call = MInst::new(op_id(Op::Bl), Width::W64, ops);
    call.call_args = Some(pregs);
    adjust_sp(sel, -112);
    sel.emit(call);
    adjust_sp(sel, 112);
}

pub(super) fn copy_bytes(sel: &mut FuncSel, dst: &crate::machine::MemOperand, src: &crate::machine::MemOperand, len: u64, align: u64) {
    let unit = align.min(8).max(1);
    let mut off = 0i64;
    while (off as u64) < len {
        let width = match unit {
            8 => Width::W64,
            4 => Width::W32,
            2 => Width::W16,
            _ => Width::W8,
        };
        let tmp = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::Load),
            width,
            smallvec::smallvec![
                Operand::Reg(Reg::V(tmp)),
                Operand::Mem(crate::machine::MemOperand {
                    disp: src.disp + off,
                    ..src.clone()
                })
            ],
        ));
        sel.emit(MInst::new(
            op_id(Op::Store),
            width,
            smallvec::smallvec![
                Operand::Reg(Reg::V(tmp)),
                Operand::Mem(crate::machine::MemOperand {
                    disp: dst.disp + off,
                    ..dst.clone()
                })
            ],
        ));
        off += unit as i64;
    }
}
