use glcc_mir::{Function, Inst, InstKind, Value};

use crate::machine::{MInst, Operand, Reg, Width};
use crate::sel::{FuncSel, is_f64, result_vreg, single_operand, single_value};

use super::tables::{Op, op_id};

// -- float helpers ---------------------------------------------------------

pub(super) fn widen_sse(op: Op, double: bool) -> Op {
    match (op, double) {
        (Op::AddSS, true) => Op::AddSD,
        (Op::SubSS, true) => Op::SubSD,
        (Op::MulSS, true) => Op::MulSD,
        (Op::DivSS, true) => Op::DivSD,
        (o, _) => o,
    }
}

/// Negation: subtract the operand from -0.0 (no xorps constant pool
/// yet, so the sign bit comes from a materialized constant).
pub(super) fn fneg(sel: &mut FuncSel, mir: &Function, inst: Inst) -> bool {
    let src_v = single_value(mir, inst);
    let dst = result_vreg(sel, mir, inst);
    let src = single_operand(sel, mir, inst);
    let double = is_f64(mir, src_v);
    let bits: i64 = if double { 0x8000_0000_0000_0000u64 as i64 } else { 0x8000_0000u64 as i64 };
    let gpr = sel.alloc_vreg();
    sel.emit(MInst::new(sel.isa.const_move_op(bits), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(gpr)), Operand::Imm(bits)]));
    let neg0 = sel.alloc_vreg_class(crate::machine::RegClass::Vec);
    sel.emit(MInst::new(op_id(Op::MovqG2X), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(neg0)), Operand::Reg(Reg::V(gpr))]));
    let op = if double { Op::SubSD } else { Op::SubSS };
    sel.emit(MInst::new(op_id(op), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(neg0)), Operand::Reg(Reg::V(src))]));
    true
}

/// Floating compare: ucomis sets ZF/PF/CF (all three on unordered), so
/// the ordered predicates AND with setnp and Ne ORs with setp.
pub(super) fn fcmp(sel: &mut FuncSel, mir: &Function, inst: Inst) {
    let InstKind::Fcmp { pred, .. } = mir.insts[inst].kind else { unreachable!() };
    let mut ops: Vec<Value> = Vec::new();
    mir.insts[inst].kind.for_each_operand(&mut |v| ops.push(v));
    let (a, b) = (ops[0], ops[1]);
    let op = if is_f64(mir, a) { Op::UcomisD } else { Op::UcomisS };
    let a = sel.value_vreg(mir, a);
    let b = sel.value_vreg(mir, b);
    sel.emit(MInst::new(op_id(op), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(a)), Operand::Reg(Reg::V(b))]));
    let dst = result_vreg(sel, mir, inst);
    let (cc1, cc2): (u8, u8) = match pred {
        glcc_mir::FcmpPred::Eq => (0x4, 0xB),  // e & np
        glcc_mir::FcmpPred::Ne => (0x5, 0xA),  // ne | p
        glcc_mir::FcmpPred::Lt => (0x2, 0xB),  // b & np
        glcc_mir::FcmpPred::Le => (0x6, 0xB),  // be & np
        glcc_mir::FcmpPred::Gt => (0x7, 0xB),  // a & np
        glcc_mir::FcmpPred::Ge => (0x3, 0xB),  // ae & np
        glcc_mir::FcmpPred::Uno => (0xA, u8::MAX), // p
        glcc_mir::FcmpPred::Ord => (0xB, u8::MAX), // np
    };
    if cc2 == u8::MAX {
        sel.emit(MInst::new(op_id(Op::Setcc), Width::W8, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Imm(cc1 as i64)]));
        return;
    }
    let t1 = sel.alloc_vreg();
    sel.emit(MInst::new(op_id(Op::Setcc), Width::W8, smallvec::smallvec![Operand::Reg(Reg::V(t1)), Operand::Imm(cc1 as i64)]));
    let t2 = sel.alloc_vreg();
    sel.emit(MInst::new(op_id(Op::Setcc), Width::W8, smallvec::smallvec![Operand::Reg(Reg::V(t2)), Operand::Imm(cc2 as i64)]));
    let logic = if cc1 == 0x5 { Op::OrRR } else { Op::AndRR };
    sel.emit(MInst::new(op_id(logic), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(t1)), Operand::Reg(Reg::V(t2))]));
}

pub(super) fn load_float(sel: &mut FuncSel, mir: &Function, inst: Inst) {
    let InstKind::Load { addr, .. } = mir.insts[inst].kind else { unreachable!() };
    let dst = result_vreg(sel, mir, inst);
    let op = if is_f64(mir, mir.insts[inst].result.expect("load has a result")) { Op::MovsdL } else { Op::MovssL };
    let mem = sel.mem_of(mir, addr);
    sel.emit(MInst::new(op_id(op), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(mem)]));
}

pub(super) fn store_float(sel: &mut FuncSel, mir: &Function, addr: Value, val: Value) {
    let op = if is_f64(mir, val) { Op::MovsdS } else { Op::MovssS };
    let v = sel.value_vreg(mir, val);
    let mem = sel.mem_of(mir, addr);
    sel.emit(MInst::new(op_id(op), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(v)), Operand::Mem(mem)]));
}
