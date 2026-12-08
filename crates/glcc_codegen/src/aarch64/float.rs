use glcc_mir::{Def, Function, Inst, InstKind, Value};

use crate::machine::{MInst, Operand, Reg, Width};
use crate::sel::{FuncSel, result_vreg};

use super::enc;
use super::helpers::{check_no_quad, float_width};
use super::tables::{Op, op_id};

pub(super) fn fusable_fcmp(sel: &mut FuncSel, mir: &Function, cond: Value) -> Option<(glcc_mir::FcmpPred, Value, Value)> {
    let Def::Inst(cmp_inst) = mir.values[cond].def else { return None };
    let InstKind::Fcmp { pred, .. } = mir.insts[cmp_inst].kind else { return None };
    if sel.use_count(cond) != 1 {
        return None;
    }
    sel.mark_fused(cond);
    let mut ops: Vec<Value> = Vec::new();
    mir.insts[cmp_inst].kind.for_each_operand(&mut |v| ops.push(v));
    Some((pred, ops[0], ops[1]))
}

/// Fcmp predicates expressible as one condition code. eq/ne/le need
/// flag pairs (NaN handling), so they materialize bools instead.
pub(super) fn single_cond_fcmp(pred: glcc_mir::FcmpPred) -> Option<u8> {
    use glcc_mir::FcmpPred::*;
    match pred {
        Lt => Some(enc::cc::MI),
        Gt => Some(enc::cc::GT),
        Ge => Some(enc::cc::GE),
        Uno => Some(enc::cc::VS),
        Ord => Some(enc::cc::VC),
        _ => None,
    }
}

// -- float ------------------------------------------------------------------

/// Floating compare: fcmp sets NZCV with unordered = {Z=1, C=1, V=1}.
/// eq/ne/le need a flag pair (NaN handling); lt/gt/ge/uno/ord are
/// single conditions. Cset chain produces the 0/1 byte.
pub(super) fn fcmp(sel: &mut FuncSel, mir: &Function, inst: Inst) {
    let InstKind::Fcmp { pred, .. } = mir.insts[inst].kind else { unreachable!() };
    let mut ops: Vec<Value> = Vec::new();
    mir.insts[inst].kind.for_each_operand(&mut |v| ops.push(v));
    let (a, b) = (ops[0], ops[1]);
    check_no_quad(&mir.values[a].ty);
    let width = float_width(mir, a);
    let a = sel.value_vreg(mir, a);
    let b = sel.value_vreg(mir, b);
    sel.emit(MInst::new(op_id(Op::FCmp), width, smallvec::smallvec![Operand::Reg(Reg::V(a)), Operand::Reg(Reg::V(b))]));
    let dst = result_vreg(sel, mir, inst);
    use glcc_mir::FcmpPred::*;
    let (cc1, cc2): (u8, Option<u8>) = match pred {
        Eq => (enc::cc::EQ, Some(enc::cc::VC)), // eq & !unordered
        Ne => (enc::cc::NE, Some(enc::cc::VS)), // ne | unordered
        Lt => (enc::cc::MI, None),
        Le => (enc::cc::LS, Some(enc::cc::VC)), // ls & !unordered
        Gt => (enc::cc::GT, None),
        Ge => (enc::cc::GE, None),
        Uno => (enc::cc::VS, None),
        Ord => (enc::cc::VC, None),
    };
    if let Some(cc2) = cc2 {
        let t1 = sel.alloc_vreg();
        sel.emit(MInst::new(op_id(Op::Cset), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(t1)), Operand::Imm(cc1 as i64)]));
        let t2 = sel.alloc_vreg();
        sel.emit(MInst::new(op_id(Op::Cset), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(t2)), Operand::Imm(cc2 as i64)]));
        let logic = if pred == Ne { Op::OrRR } else { Op::AndRR };
        sel.emit(MInst::new(
            op_id(logic),
            Width::W32,
            smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(t1)), Operand::Reg(Reg::V(t2))],
        ));
        return;
    }
    sel.emit(MInst::new(op_id(Op::Cset), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Imm(cc1 as i64)]));
}
