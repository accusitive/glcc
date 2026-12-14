use glcc_mir::{Def, FloatKind, Function, Inst, InstKind, Ty, Value};

use crate::machine::{MInst, MemOperand, Operand, PReg, Reg, SymOperand, SymTarget, VReg, Width};
use crate::sel::{FuncSel, result_dest, result_vreg, scalar_bits_of, single_operand, single_value, store_result};

use super::cond::cond_cc;
use super::enc;
use super::helpers::{canonicalize, float_width};
use super::tables::{Op, op_id};

pub(super) fn fusable_fcmp(sel: &mut FuncSel, mir: &Function, cond: Value) -> Option<(glcc_mir::FcmpPred, Value, Value)> {
    let Def::Inst(cmp_inst) = mir.values[cond].def else { return None };
    let InstKind::Fcmp { pred, .. } = mir.insts[cmp_inst].kind else { return None };
    // Quad compares are libcalls: they materialize a bool instead of
    // fusing into the consumer's condition codes.
    let mut ops: Vec<Value> = Vec::new();
    mir.insts[cmp_inst].kind.for_each_operand(&mut |v| ops.push(v));
    if is_quad_ty(&mir.values[ops[0]].ty) {
        return None;
    }
    if sel.use_count(cond) != 1 {
        return None;
    }
    sel.mark_fused(cond);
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
    if is_quad_ty(&mir.values[a].ty) {
        quad_fcmp(sel, mir, inst, pred, a, b);
        return;
    }
    check_no_f80(&mir.values[a].ty);
    let width = float_width(mir, a);
    let a = sel.value_vreg(mir, a);
    let b = sel.value_vreg(mir, b);
    sel.emit(MInst::new(op_id(Op::FCmp), width, smallvec::smallvec![Operand::Reg(Reg::V(a)), Operand::Reg(Reg::V(b))]));
    let (dst, slot) = result_dest(sel, mir, inst);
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
        sel.emit(MInst::new(
            op_id(Op::Cset),
            Width::W32,
            smallvec::smallvec![Operand::Reg(Reg::V(t1)), Operand::Imm(cc1 as i64)],
        ));
        let t2 = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::Cset),
            Width::W32,
            smallvec::smallvec![Operand::Reg(Reg::V(t2)), Operand::Imm(cc2 as i64)],
        ));
        let logic = if pred == Ne { Op::OrRR } else { Op::AndRR };
        sel.emit(MInst::new(
            op_id(logic),
            Width::W32,
            smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(t1)), Operand::Reg(Reg::V(t2))],
        ));
        store_result(sel, slot, dst, Width::W8);
        return;
    }
    sel.emit(MInst::new(
        op_id(Op::Cset),
        Width::W32,
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Imm(cc1 as i64)],
    ));
    store_result(sel, slot, dst, Width::W8);
}

// -- quad (F128) libcalls ---------------------------------------------------
//
// AArch64 has no 128-bit scalar FP arithmetic, so every quad operation
// rides the vendored soft-float helpers (`__glcc_*tf*`, staged into
// glccrt.o; see build.rs) in their register convention: quad operands
// in q0/q1, the result in q0, integer results in x0. The names match
// the x86-64 native backend's, which uses the same one-register shape.

pub(super) fn is_quad_ty(ty: &Ty) -> bool {
    matches!(ty, Ty::Float(FloatKind::F128))
}

/// F80 never appears on this target (long double is F128); panic
/// loudly if it somehow does instead of truncating to a 32-bit op.
pub(super) fn check_no_f80(ty: &Ty) {
    if matches!(ty, Ty::Float(FloatKind::F80)) {
        panic!("glcc native backend: {ty:?} is not supported on aarch64");
    }
}

fn slot_mem(slot: u32, disp: i64) -> MemOperand {
    MemOperand {
        base: Some(Reg::FI(slot)),
        index: None,
        scale: 0,
        disp,
        sym: None,
    }
}

fn spill_quad(sel: &mut FuncSel, v: VReg) -> u32 {
    let slot = sel.slot(16, 16);
    sel.emit(MInst::new(
        op_id(Op::FStore),
        Width::W128,
        smallvec::smallvec![Operand::Reg(Reg::V(v)), Operand::Mem(slot_mem(slot, 0))],
    ));
    slot
}

fn load_quad(sel: &mut FuncSel, dst: VReg, slot: u32) {
    sel.emit(MInst::new(
        op_id(Op::FLoad),
        Width::W128,
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(slot_mem(slot, 0))],
    ));
}

fn slot_addr(sel: &mut FuncSel, slot: u32) -> VReg {
    let vr = sel.alloc_vreg();
    sel.emit(MInst::new(
        sel.isa.lea_op(),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(vr)), Operand::Mem(slot_mem(slot, 0))],
    ));
    vr
}

/// Emit a helper call: `result` pins the returned value to a fixed
/// register; `args` ride the call's `call_args` pins, resolved by the
/// allocator as one parallel move set before the call.
fn call_helper(sel: &mut FuncSel, name: &'static str, result: Option<(VReg, PReg)>, args: &[(VReg, PReg)]) {
    let mut ops: smallvec::SmallVec<[Operand; 4]> = smallvec::SmallVec::new();
    if let Some((dst, preg)) = result {
        ops.push(Operand::FixedReg(Reg::V(dst), preg));
    }
    ops.push(Operand::Sym(SymOperand {
        target: SymTarget::Named(name),
        reloc: crate::machine::RelocKind::Plt32,
        addend: 0,
    }));
    let mut pregs: smallvec::SmallVec<[PReg; 8]> = smallvec::SmallVec::new();
    for (v, preg) in args {
        ops.push(Operand::Reg(Reg::V(*v)));
        pregs.push(*preg);
    }
    let mut call = MInst::new(op_id(Op::Bl), Width::W64, ops);
    call.call_args = Some(pregs);
    sel.emit(call);
}

/// `a op b` on quads through `__glcc_{add,sub,mul,div}tf3`.
pub(super) fn quad_binop(sel: &mut FuncSel, mir: &Function, inst: Inst) {
    let (a, b) = match &mir.insts[inst].kind {
        InstKind::FAdd(a, b) | InstKind::FSub(a, b) | InstKind::FMul(a, b) | InstKind::FDiv(a, b) => (*a, *b),
        _ => unreachable!(),
    };
    let name = match &mir.insts[inst].kind {
        InstKind::FAdd(..) => "__glcc_addtf3",
        InstKind::FSub(..) => "__glcc_subtf3",
        InstKind::FMul(..) => "__glcc_multf3",
        InstKind::FDiv(..) => "__glcc_divtf3",
        _ => unreachable!(),
    };
    let dst = result_vreg(sel, mir, inst);
    let av = sel.value_vreg(mir, a);
    let bv = sel.value_vreg(mir, b);
    let vargs = sel.isa.abi().vec_arg_regs();
    let vret = sel.isa.abi().vec_ret_reg();
    call_helper(sel, name, Some((dst, vret)), &[(av, vargs[0]), (bv, vargs[1])]);
}

/// One-argument quad helpers that return a quad: `sqrtl`, `ceill`,
/// `floorl` from libm (the CPU has no quad sqrt/round either).
pub(super) fn quad_unop(sel: &mut FuncSel, mir: &Function, inst: Inst, name: &'static str) {
    let src = single_operand(sel, mir, inst);
    let dst = result_vreg(sel, mir, inst);
    let vargs = sel.isa.abi().vec_arg_regs();
    let vret = sel.isa.abi().vec_ret_reg();
    call_helper(sel, name, Some((dst, vret)), &[(src, vargs[0])]);
}

/// Quad negation: flip the sign bit, which lives in the high 64-bit
/// half of the little-endian image, through a spill slot.
pub(super) fn quad_fneg(sel: &mut FuncSel, mir: &Function, inst: Inst) {
    let dst = result_vreg(sel, mir, inst);
    let src = single_operand(sel, mir, inst);
    let slot = spill_quad(sel, src);
    let hi = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::Load),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(hi)), Operand::Mem(slot_mem(slot, 8))],
    ));
    let sign = sel.alloc_vreg();
    let bits = 0x8000_0000_0000_0000u64 as i64;
    sel.emit(MInst::new(
        sel.isa.const_move_op(bits),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(sign)), Operand::Imm(bits)],
    ));
    let flipped = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::EorRR),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(flipped)), Operand::Reg(Reg::V(hi)), Operand::Reg(Reg::V(sign))],
    ));
    sel.emit(MInst::new(
        op_id(Op::Store),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(flipped)), Operand::Mem(slot_mem(slot, 8))],
    ));
    load_quad(sel, dst, slot);
}

/// Quad compare through the vendored bodies. `__glcc_letf2` answers
/// 0/-1/+1 with unordered as +1, `__glcc_getf2` differs only in its
/// unordered result (-1), and `__glcc_unordtf2` is the NaN test;
/// comparing the integer result against zero picks the predicate.
fn quad_fcmp(sel: &mut FuncSel, mir: &Function, inst: Inst, pred: glcc_mir::FcmpPred, a: Value, b: Value) {
    use glcc_mir::FcmpPred;
    let cc = match pred {
        FcmpPred::Eq => (enc::cc::EQ, "__glcc_letf2"),
        FcmpPred::Ne => (enc::cc::NE, "__glcc_letf2"),
        FcmpPred::Lt => (enc::cc::MI, "__glcc_letf2"),
        FcmpPred::Le => (enc::cc::LE, "__glcc_letf2"),
        FcmpPred::Gt => (enc::cc::GT, "__glcc_getf2"),
        FcmpPred::Ge => (enc::cc::GE, "__glcc_getf2"),
        FcmpPred::Uno => (enc::cc::NE, "__glcc_unordtf2"),
        FcmpPred::Ord => (enc::cc::EQ, "__glcc_unordtf2"),
    };
    let av = sel.value_vreg(mir, a);
    let bv = sel.value_vreg(mir, b);
    let vargs = sel.isa.abi().vec_arg_regs();
    let cmp = sel.alloc_vreg();
    call_helper(sel, cc.1, Some((cmp, sel.isa.abi().ret_reg())), &[(av, vargs[0]), (bv, vargs[1])]);
    sel.emit(MInst::new(op_id(Op::CmpI), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(cmp)), Operand::Imm(0)]));
    let (dst, slot) = result_dest(sel, mir, inst);
    sel.emit(MInst::new(
        op_id(Op::Cset),
        Width::W32,
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Imm(cc.0 as i64)],
    ));
    store_result(sel, slot, dst, Width::W8);
}

/// Integer/float conversions involving a quad, through the vendored
/// `__glcc_*tf*` entries. 128-bit integer conversions (either way)
/// ride the out-pointer wrappers in `rt/glccrt.c` (one host libcall
/// each, correctly rounded), with the integer crossing as a register
/// pair after the out pointer.
pub(super) fn quad_conv(sel: &mut FuncSel, mir: &Function, inst: Inst) {
    let kind = &mir.insts[inst].kind;
    let dst = result_vreg(sel, mir, inst);
    let src_v = single_value(mir, inst);
    let res = mir.insts[inst].result.expect("cast has a result");
    let src_ty = mir.values[src_v].ty.clone();
    let dst_ty = mir.values[res].ty.clone();
    let gargs = sel.isa.abi().arg_regs();
    let vargs = sel.isa.abi().vec_arg_regs();
    let vret = sel.isa.abi().vec_ret_reg();
    let gret = sel.isa.abi().ret_reg();
    match kind {
        InstKind::SItoF(_) | InstKind::UItoF(_) => {
            let unsigned = matches!(kind, InstKind::UItoF(_));
            let bits = scalar_bits_of(mir, src_v);
            if bits > 64 {
                let src = sel.value_vreg(mir, src_v);
                let slot = spill_quad(sel, src);
                let lo = sel.alloc_vreg();
                sel.emit(MInst::new(op_id(Op::Load), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(lo)), Operand::Mem(slot_mem(slot, 0))]));
                let hi = sel.alloc_vreg();
                sel.emit(MInst::new(op_id(Op::Load), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(hi)), Operand::Mem(slot_mem(slot, 8))]));
                let out = sel.slot(16, 16);
                let out_addr = slot_addr(sel, out);
                let name = if unsigned { "__glccrt_f128_from_u128" } else { "__glccrt_f128_from_i128" };
                call_helper(sel, name, None, &[(out_addr, gargs[0]), (lo, gargs[1]), (hi, gargs[2])]);
                load_quad(sel, dst, out);
                return;
            }
            let name = match (bits <= 32, unsigned) {
                (true, false) => "__glcc_floatsitf",
                (true, true) => "__glcc_floatunsitf",
                (false, false) => "__glcc_floatditf",
                _ => "__glcc_floatunditf",
            };
            let src = canonicalize(sel, mir, src_v, !unsigned);
            call_helper(sel, name, Some((dst, vret)), &[(src, gargs[0])]);
        }
        InstKind::SFtoI(_) | InstKind::UFtoI(_) => {
            let unsigned = matches!(kind, InstKind::UFtoI(_));
            let bits = scalar_bits_of(mir, res);
            if bits > 64 {
                let src_vr = sel.value_vreg(mir, src_v);
                let src_slot = spill_quad(sel, src_vr);
                let out = sel.slot(16, 16);
                let name = if unsigned { "__glccrt_f128_to_u128" } else { "__glccrt_f128_to_i128" };
                let out_addr = slot_addr(sel, out);
                let in_addr = slot_addr(sel, src_slot);
                call_helper(sel, name, None, &[(out_addr, gargs[0]), (in_addr, gargs[1])]);
                load_quad(sel, dst, out);
                return;
            }
            let name = match (bits <= 32, unsigned) {
                (true, false) => "__glcc_fixtfsi",
                (true, true) => "__glcc_fixunstfsi",
                (false, false) => "__glcc_fixtfdi",
                _ => "__glcc_fixunstfdi",
            };
            let src = sel.value_vreg(mir, src_v);
            call_helper(sel, name, Some((dst, gret)), &[(src, vargs[0])]);
        }
        InstKind::Fpext(_) | InstKind::Fptrunc(_) => {
            let (from, to) = match (&src_ty, &dst_ty) {
                (glcc_mir::Ty::Float(a), glcc_mir::Ty::Float(b)) => (*a, *b),
                _ => panic!("glcc native backend: float conversion between {src_ty:?} and {dst_ty:?}"),
            };
            let src = sel.value_vreg(mir, src_v);
            let name = match (from, to) {
                (FloatKind::F32, FloatKind::F128) => "__glcc_extendsftf2",
                (FloatKind::F64, FloatKind::F128) => "__glcc_extenddftf2",
                (FloatKind::F128, FloatKind::F32) => "__glcc_trunctfsf2",
                (FloatKind::F128, FloatKind::F64) => "__glcc_trunctfdf2",
                _ => panic!("glcc native backend: quad float conversion between {from:?} and {to:?}"),
            };
            call_helper(sel, name, Some((dst, vret)), &[(src, vargs[0])]);
        }
        _ => unreachable!(),
    }
}

/// Quad select: there is no fcsel for 128-bit values, so both arms
/// spill and the chosen 64-bit halves are picked with csel.
pub(super) fn quad_select(sel: &mut FuncSel, mir: &Function, inst: Inst, then_vr: VReg, else_vr: VReg) {
    let InstKind::Select { cond, .. } = mir.insts[inst].kind else { unreachable!() };
    let dst = result_vreg(sel, mir, inst);
    let cc = cond_cc(sel, mir, cond);
    let then_slot = spill_quad(sel, then_vr);
    let else_slot = spill_quad(sel, else_vr);
    let out_slot = sel.slot(16, 16);
    for disp in [0i64, 8] {
        let t = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::Load),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(t)), Operand::Mem(slot_mem(then_slot, disp))],
        ));
        let e = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::Load),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(e)), Operand::Mem(slot_mem(else_slot, disp))],
        ));
        let chosen = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::Csel),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(chosen)), Operand::Reg(Reg::V(t)), Operand::Reg(Reg::V(e)), Operand::Imm(cc as i64)],
        ));
        sel.emit(MInst::new(
            op_id(Op::Store),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(chosen)), Operand::Mem(slot_mem(out_slot, disp))],
        ));
    }
    load_quad(sel, dst, out_slot);
}
