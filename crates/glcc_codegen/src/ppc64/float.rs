use glcc_mir::{Def, Function, Inst, InstKind, Value};

use crate::machine::{MInst, Operand, Reg, Width};
use crate::sel::{FuncSel, result_dest, store_result};

use super::cond::{EQ, GT, LT, UN};
use super::helpers::float_width;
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

fn cr(op: Op, bt: u8, a: u8, b: u8, sel: &mut FuncSel) {
    sel.emit(MInst::new(
        op_id(op),
        Width::W64,
        smallvec::smallvec![Operand::Imm(bt as i64), Operand::Imm(a as i64), Operand::Imm(b as i64)],
    ));
}

/// CR0 bit for a float predicate after `fcmpu` (LT/GT/EQ/UN).
pub(super) fn cond_bit(sel: &mut FuncSel, pred: glcc_mir::FcmpPred) -> u8 {
    use glcc_mir::FcmpPred::*;
    match pred {
        Eq => {
            // EQ & !UN
            cr(Op::Crnor, LT, UN, UN, sel);
            cr(Op::Crand, LT, LT, EQ, sel);
            LT
        }
        Ne => {
            // !EQ (true for unordered as well)
            cr(Op::Crnor, LT, EQ, EQ, sel);
            LT
        }
        Lt => LT,
        Le => {
            cr(Op::Cror, LT, LT, EQ, sel);
            LT
        }
        Gt => GT,
        Ge => {
            cr(Op::Cror, LT, GT, EQ, sel);
            LT
        }
        Uno => UN,
        Ord => {
            cr(Op::Crnor, LT, UN, UN, sel);
            LT
        }
    }
}

pub(super) fn fcmp(sel: &mut FuncSel, mir: &Function, inst: Inst) {
    let InstKind::Fcmp { pred, .. } = mir.insts[inst].kind else { unreachable!() };
    let mut ops: Vec<Value> = Vec::new();
    mir.insts[inst].kind.for_each_operand(&mut |v| ops.push(v));
    let (a, b) = (ops[0], ops[1]);
    let width = float_width(mir, a);
    let a = sel.value_vreg(mir, a);
    let b = sel.value_vreg(mir, b);
    sel.emit(MInst::new(op_id(Op::FCmp), width, smallvec::smallvec![Operand::Reg(Reg::V(a)), Operand::Reg(Reg::V(b))]));
    let bit = cond_bit(sel, pred);
    let (dst, slot) = result_dest(sel, mir, inst);
    sel.emit(MInst::new(
        op_id(Op::Cset),
        Width::W32,
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Imm(bit as i64)],
    ));
    store_result(sel, slot, dst, Width::W8);
}
