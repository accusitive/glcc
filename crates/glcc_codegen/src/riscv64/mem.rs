use glcc_mir::{Function, Inst, InstKind, Value};

use crate::machine::{MInst, Operand, PReg, Reg, SymOperand, SymTarget, Width};
use crate::sel::{FuncSel, ValLoc, gep_layout, result_vreg};

use super::tables::{Op, op_id};

/// Address of a function/global/extern via an auipc+addi
/// PC-relative pair (medany), or through the GOT for preemptible
/// symbols when building PIC.
pub(super) fn addr(sel: &mut FuncSel, mir: &Function, inst: Inst, target: SymTarget) {
    let dst = result_vreg(sel, mir, inst);
    // Thread-local globals: load the initial-exec GOT thread-pointer
    // offset and add this thread's pointer (`mrs tpidr_el0`).
    if let SymTarget::Global(g) = target
        && sel.module.globals[g.index()].tls
    {
        let offset = sel.alloc_vreg();
        let mem = crate::machine::MemOperand {
            base: None,
            index: None,
            scale: 0,
            disp: 0,
            sym: Some(SymOperand {
                target,
                reloc: crate::machine::RelocKind::TlsIePage,
                addend: 0,
            }),
        };
        sel.emit(MInst::new(
            op_id(Op::LeaTlsIe),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(offset)), Operand::Mem(mem)],
        ));
        let tp = sel.alloc_vreg();
        sel.emit(MInst::new(op_id(Op::MrsTp), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(tp))]));
        sel.emit(MInst::new(
            op_id(Op::AddRR),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(offset)), Operand::Reg(Reg::V(tp))],
        ));
        return;
    }
    // GOT-indirect addressing is only for PIC: without it the
    // linker resolves the PC-relative pair directly (medany), which
    // the kernel's pre-MMU code depends on — a GOT slot holds the
    // link-time VA, unusable before the MMU is on.
    let preemptible = sel.pic
        && match target {
            SymTarget::Global(g) => sel.module.globals[g.index()].external && !sel.module.globals[g.index()].hidden,
            SymTarget::Extern(e) => !sel.module.externs[e.index()].hidden,
            SymTarget::Func(_) | SymTarget::Named(_) => false,
        };
    let mem = crate::machine::MemOperand {
        base: None,
        index: None,
        scale: 0,
        disp: 0,
        sym: Some(SymOperand {
            target,
            reloc: crate::machine::RelocKind::PcRel32,
            addend: 0,
        }),
    };
    let op = if preemptible { Op::LeaGot } else { Op::Lea };
    sel.emit(MInst::new(op_id(op), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(mem)]));
}

/// Address computation: constant steps fold into a displacement,
/// dynamic steps become an index register (scaled when the element
/// size is a power of two, multiplied into a temp otherwise). GEP
/// indexes arrive 64-bit-clean from lowering.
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

    // Reduce dynamic terms to one index register. A leading
    // power-of-two-sized term rides the Lea's shifted-register scale;
    // anything else is multiplied into a temp and summed.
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

/// memcpy/memset lowered as libcalls against the platform libc. The
/// length (and memset byte) are constants here, materialized into
/// fresh vregs. Arguments ride the call's `call_args` pins: the
/// post-RA move run resolves them as one parallel set.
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
    sel.emit(call);
}

/// Copy `len` bytes between two memory operands, chunked to the
/// narrower of the two sides' natural alignment (packed aggregates
/// force byte chunks).
pub(super) fn copy_bytes(sel: &mut FuncSel, dst: &crate::machine::MemOperand, src: &crate::machine::MemOperand, len: u64, align: u64) {
    let unit = align.clamp(1, 8);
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
