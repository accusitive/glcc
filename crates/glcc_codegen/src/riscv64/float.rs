use glcc_mir::{FcmpPred, Function, Inst, Ty, Value};

use crate::machine::{MInst, Operand, Reg, Width};
use crate::sel::{FuncSel, result_vreg};

use super::helpers::{check_no_quad, float_width};
use super::tables::{Op, op_id};

/// FCmpGpr imm variants.
pub(super) const CMP_EQ: i64 = 0;
pub(super) const CMP_LT: i64 = 1;
pub(super) const CMP_LE: i64 = 2;

fn emit_cmp(sel: &mut FuncSel, width: Width, dst: crate::machine::VReg, a: crate::machine::VReg, b: crate::machine::VReg, which: i64) {
    sel.emit(MInst::new(
        op_id(Op::FCmpGpr),
        width,
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(a)), Operand::Reg(Reg::V(b)), Operand::Imm(which)],
    ));
}

/// Materialize an Fcmp as a clean 0/1 boolean. RISC-V FP compares
/// write GPRs directly (`feq/flt/fle`): NaN makes eq/lt/le all false,
/// which gives the ordered predicates; Ne/Uno invert.
pub(super) fn fcmp_bool(sel: &mut FuncSel, mir: &Function, inst: Inst) -> crate::machine::VReg {
    let kind = mir.insts[inst].kind.clone();
    let glcc_mir::InstKind::Fcmp { pred, lhs, rhs } = kind else { unreachable!() };
    check_no_quad(&mir.values[lhs].ty);
    let width = float_width(mir, lhs);
    let a = sel.value_vreg(mir, lhs);
    let b = sel.value_vreg(mir, rhs);
    let dst = sel.alloc_vreg();
    match pred {
        FcmpPred::Eq => emit_cmp(sel, width, dst, a, b, CMP_EQ),
        FcmpPred::Lt => emit_cmp(sel, width, dst, a, b, CMP_LT),
        FcmpPred::Le => emit_cmp(sel, width, dst, a, b, CMP_LE),
        FcmpPred::Gt => emit_cmp(sel, width, dst, b, a, CMP_LT),
        FcmpPred::Ge => emit_cmp(sel, width, dst, b, a, CMP_LE),
        FcmpPred::Ne => {
            let t = sel.alloc_vreg();
            emit_cmp(sel, width, t, a, b, CMP_EQ);
            sel.emit(MInst::new(
                op_id(Op::EorI),
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(t)), Operand::Imm(1)],
            ));
        }
        FcmpPred::Ord | FcmpPred::Uno => {
            // ordered = eq | lt(a,b) | lt(b,a)
            let t1 = sel.alloc_vreg();
            emit_cmp(sel, width, t1, a, b, CMP_EQ);
            let t2 = sel.alloc_vreg();
            emit_cmp(sel, width, t2, a, b, CMP_LT);
            let t3 = sel.alloc_vreg();
            emit_cmp(sel, width, t3, b, a, CMP_LT);
            let o1 = sel.alloc_vreg();
            sel.emit(MInst::new(
                op_id(Op::OrRR),
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(o1)), Operand::Reg(Reg::V(t1)), Operand::Reg(Reg::V(t2))],
            ));
            let ord = sel.alloc_vreg();
            sel.emit(MInst::new(
                op_id(Op::OrRR),
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(ord)), Operand::Reg(Reg::V(o1)), Operand::Reg(Reg::V(t3))],
            ));
            if pred == FcmpPred::Ord {
                sel.emit(MInst::new(
                    op_id(Op::MovRR),
                    Width::W64,
                    smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(ord))],
                ));
            } else {
                sel.emit(MInst::new(
                    op_id(Op::EorI),
                    Width::W64,
                    smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(ord)), Operand::Imm(1)],
                ));
            }
        }
    }
    dst
}

pub(super) fn fcmp(sel: &mut FuncSel, mir: &Function, inst: Inst) {
    let dst = result_vreg(sel, mir, inst);
    let b = fcmp_bool(sel, mir, inst);
    sel.emit(MInst::new(
        op_id(Op::MovRR),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(b))],
    ));
}

pub(super) fn is_quad_ty(ty: &Ty) -> bool {
    matches!(ty, Ty::Float(glcc_mir::FloatKind::F128))
}
