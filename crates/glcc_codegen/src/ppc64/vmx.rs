//! VMX vector selection helpers: native AltiveVec ops where the Cell
//! VMX has them, and slot scalarization (store to a 16-byte frame
//! slot, operate lane-wise with scalar ops, reload) where it does
//! not (float division, 64-bit lanes, narrowing/widening converts).

use glcc_mir::{FloatKind, Function, Inst, InstKind, Ty, Value};

use crate::machine::{MInst, Operand, Reg, Width};
use crate::sel::{FuncSel, ValLoc, result_dest, store_result, value_width};

use super::tables::{Op, op_id};

pub(super) fn is_vector(ty: &Ty) -> bool {
    matches!(ty, Ty::Vector { .. })
}

pub(super) fn elem_of(ty: &Ty) -> (Ty, u32) {
    match ty {
        Ty::Vector { elem, lanes } => ((**elem).clone(), *lanes),
        other => panic!("glcc native backend: expected vector type, got {other:?}"),
    }
}

pub(super) fn elem_width(elem: &Ty) -> Width {
    match elem.size_bytes() {
        1 => Width::W8,
        2 => Width::W16,
        4 => Width::W32,
        8 => Width::W64,
        n => panic!("glcc native backend: vector element of {n} bytes"),
    }
}

fn slot_mem(slot: u32, disp: i64) -> crate::machine::MemOperand {
    crate::machine::MemOperand {
        base: Some(Reg::FI(slot)),
        index: None,
        scale: 0,
        disp,
        sym: None,
    }
}

pub(super) fn vec_slot(sel: &mut FuncSel) -> u32 {
    sel.slot(16, 16)
}

pub(super) fn store_vec(sel: &mut FuncSel, vreg: crate::machine::VReg, slot: u32) {
    sel.emit(MInst::new(
        op_id(Op::VStore),
        Width::W128,
        smallvec::smallvec![Operand::Reg(Reg::V(vreg)), Operand::Mem(slot_mem(slot, 0))],
    ));
}

pub(super) fn load_vec_dst(sel: &mut FuncSel, dst: crate::machine::VReg, slot: u32) {
    sel.emit(MInst::new(
        op_id(Op::VLoad),
        Width::W128,
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(slot_mem(slot, 0))],
    ));
}

pub(super) fn load_vec(sel: &mut FuncSel, slot: u32) -> crate::machine::VReg {
    let dst = sel.alloc_vreg_class(crate::machine::RegClass::Vmx);
    load_vec_dst(sel, dst, slot);
    dst
}

fn lane_vreg(sel: &mut FuncSel, elem: &Ty) -> crate::machine::VReg {
    if matches!(elem, Ty::Float(_)) {
        sel.alloc_vreg_class(crate::machine::RegClass::Vec)
    } else {
        sel.alloc_vreg()
    }
}

pub(super) fn lane_load(sel: &mut FuncSel, slot: u32, lane: u32, elem: &Ty) -> crate::machine::VReg {
    let dst = lane_vreg(sel, elem);
    let mem = slot_mem(slot, (lane as u64 * elem.size_bytes()) as i64);
    if matches!(elem, Ty::Float(_)) {
        let width = if matches!(elem, Ty::Float(FloatKind::F64)) { Width::W64 } else { Width::W32 };
        sel.emit(MInst::new(op_id(Op::FLoad), width, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(mem)]));
    } else {
        sel.emit(MInst::new(
            op_id(Op::Load),
            value_width(elem),
            smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(mem)],
        ));
    }
    dst
}

pub(super) fn lane_store(sel: &mut FuncSel, slot: u32, lane: u32, elem: &Ty, vreg: crate::machine::VReg) {
    let mem = slot_mem(slot, (lane as u64 * elem.size_bytes()) as i64);
    if matches!(elem, Ty::Float(_)) {
        let width = if matches!(elem, Ty::Float(FloatKind::F64)) { Width::W64 } else { Width::W32 };
        sel.emit(MInst::new(op_id(Op::FStore), width, smallvec::smallvec![Operand::Reg(Reg::V(vreg)), Operand::Mem(mem)]));
    } else {
        sel.emit(MInst::new(
            op_id(Op::Store),
            value_width(elem),
            smallvec::smallvec![Operand::Reg(Reg::V(vreg)), Operand::Mem(mem)],
        ));
    }
}

/// Run `f` per lane over two vector operands homed in slots, storing
/// each lane result into `dst_slot`.
pub(super) fn scalarize_binary<F>(sel: &mut FuncSel, a_slot: u32, b_slot: u32, dst_slot: u32, elem: &Ty, lanes: u32, mut f: F)
where
    F: FnMut(&mut FuncSel, crate::machine::VReg, crate::machine::VReg) -> crate::machine::VReg,
{
    for lane in 0..lanes {
        let av = lane_load(sel, a_slot, lane, elem);
        let bv = lane_load(sel, b_slot, lane, elem);
        let r = f(sel, av, bv);
        lane_store(sel, dst_slot, lane, elem, r);
    }
}

/// Run `f` per lane over one vector operand homed in a slot;
/// lanes load as `src_elem` and store as `dst_elem`.
pub(super) fn scalarize_unary<F>(sel: &mut FuncSel, a_slot: u32, dst_slot: u32, src_elem: &Ty, dst_elem: &Ty, lanes: u32, mut f: F)
where
    F: FnMut(&mut FuncSel, crate::machine::VReg) -> crate::machine::VReg,
{
    for lane in 0..lanes {
        let av = lane_load(sel, a_slot, lane, src_elem);
        let r = f(sel, av);
        lane_store(sel, dst_slot, lane, dst_elem, r);
    }
}

/// Store both operands to slots and scalarize a binary vector op
/// into `dst` (a Vmx-class vreg).
pub(super) fn scalarize_binary_into<F>(sel: &mut FuncSel, dst: crate::machine::VReg, a: Value, b: Value, mir: &Function, elem: &Ty, lanes: u32, f: F)
where
    F: FnMut(&mut FuncSel, crate::machine::VReg, crate::machine::VReg) -> crate::machine::VReg,
{
    let av = sel.value_vreg(mir, a);
    let bv = sel.value_vreg(mir, b);
    let (sa, sb, sd) = (vec_slot(sel), vec_slot(sel), vec_slot(sel));
    store_vec(sel, av, sa);
    store_vec(sel, bv, sb);
    scalarize_binary(sel, sa, sb, sd, elem, lanes, f);
    load_vec_dst(sel, dst, sd);
}

pub(super) fn scalarize_unary_into<F>(sel: &mut FuncSel, dst: crate::machine::VReg, a: Value, mir: &Function, src_elem: &Ty, dst_elem: &Ty, lanes: u32, f: F)
where
    F: FnMut(&mut FuncSel, crate::machine::VReg) -> crate::machine::VReg,
{
    let av = sel.value_vreg(mir, a);
    let (sa, sd) = (vec_slot(sel), vec_slot(sel));
    store_vec(sel, av, sa);
    scalarize_unary(sel, sa, sd, src_elem, dst_elem, lanes, f);
    load_vec_dst(sel, dst, sd);
}

/// Destination for a vector inst: the preassigned register, or a
/// fresh VMX temp paired with the result slot when slot-homed (an
/// aggregate wrapper around the vector type); `store_vec_result`
/// writes the temp's 16 bytes into that slot afterwards.
pub(super) fn vec_dst(sel: &mut FuncSel, mir: &Function, inst: Inst) -> (crate::machine::VReg, Option<u32>) {
    let res = mir.insts[inst].result.expect("vector inst has a result");
    match sel.value_loc(mir, res) {
        ValLoc::Slot(slot) => (sel.alloc_vreg_class(crate::machine::RegClass::Vmx), Some(slot)),
        ValLoc::Reg(vr) => (vr, None),
    }
}

pub(super) fn store_vec_result(sel: &mut FuncSel, slot: Option<u32>, dst: crate::machine::VReg) {
    if let Some(slot) = slot {
        store_vec(sel, dst, slot);
    }
}

pub(super) fn emit3(sel: &mut FuncSel, op: Op, width: Width, dst: crate::machine::VReg, a: crate::machine::VReg, b: crate::machine::VReg) {
    sel.emit(MInst::new(
        op_id(op),
        width,
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(a)), Operand::Reg(Reg::V(b))],
    ));
}

fn operands(mir: &Function, inst: Inst) -> Vec<Value> {
    let mut ops = Vec::new();
    mir.insts[inst].kind.for_each_operand(&mut |v| ops.push(v));
    ops
}

/// Integer vector Add/Sub/And/Or/Xor/Mul. Add/sub/and/or/xor have
/// native VMX forms by element size; multiply (and 64-bit lanes)
/// scalarize lane-wise.
pub(super) fn int_binop(sel: &mut FuncSel, mir: &Function, inst: Inst) {
    let (dst, slot) = vec_dst(sel, mir, inst);
    let res_ty = mir.values[mir.insts[inst].result.expect("vector binop result")].ty.clone();
    let (elem, lanes) = elem_of(&res_ty);
    let width = elem_width(&elem);
    let ops = operands(mir, inst);
    let (a, b) = (ops[0], ops[1]);
    let av = sel.value_vreg(mir, a);
    let bv = sel.value_vreg(mir, b);
    let scalar_op = |sel: &mut FuncSel, x: crate::machine::VReg, y: crate::machine::VReg| -> crate::machine::VReg {
        let r = sel.alloc_vreg();
        let op = match &mir.insts[inst].kind {
            InstKind::Add(..) => Op::AddRR,
            InstKind::Sub(..) => Op::SubRR,
            InstKind::Mul(..) => Op::MulRR,
            InstKind::And(..) => Op::AndRR,
            InstKind::Or(..) => Op::OrRR,
            InstKind::Xor(..) => Op::EorRR,
            _ => unreachable!(),
        };
        sel.emit(MInst::new(
            op_id(op),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(r)), Operand::Reg(Reg::V(x)), Operand::Reg(Reg::V(y))],
        ));
        r
    };
    match &mir.insts[inst].kind {
        InstKind::Add(..) if width != Width::W64 => emit3(sel, Op::VAddI, width, dst, av, bv),
        InstKind::Sub(..) if width != Width::W64 => emit3(sel, Op::VSubI, width, dst, av, bv),
        InstKind::And(..) => emit3(sel, Op::VAnd, width, dst, av, bv),
        InstKind::Or(..) => emit3(sel, Op::VMovRR, width, dst, av, bv),
        InstKind::Xor(..) => emit3(sel, Op::VXor, width, dst, av, bv),
        _ => scalarize_binary_into(sel, dst, a, b, mir, &elem, lanes, scalar_op),
    }
    store_vec_result(sel, slot, dst);
}

/// Float vector FAdd/FSub/FMul/FDiv/FNeg. Native VMX float ops are
/// single-precision; double lanes and division scalarize.
pub(super) fn float_binop(sel: &mut FuncSel, mir: &Function, inst: Inst) {
    let (dst, slot) = vec_dst(sel, mir, inst);
    let ops = operands(mir, inst);
    let (elem, lanes) = elem_of(&mir.values[ops[0]].ty);
    let is_f64 = matches!(elem, Ty::Float(FloatKind::F64));
    let width = elem_width(&elem);
    if !is_f64 && !matches!(mir.insts[inst].kind, InstKind::FDiv(..)) {
        let av = sel.value_vreg(mir, ops[0]);
        let bv = sel.value_vreg(mir, ops[1]);
        let op = match &mir.insts[inst].kind {
            InstKind::FAdd(..) => Op::VFAdd,
            InstKind::FSub(..) => Op::VFSub,
            _ => Op::VFMul,
        };
        emit3(sel, op, width, dst, av, bv);
        store_vec_result(sel, slot, dst);
        return;
    }
    let lane_op = match &mir.insts[inst].kind {
        InstKind::FAdd(..) => Op::FAddRR,
        InstKind::FSub(..) => Op::FSubRR,
        InstKind::FMul(..) => Op::FMulRR,
        _ => Op::FDivRR,
    };
    scalarize_binary_into(sel, dst, ops[0], ops[1], mir, &elem, lanes, |sel, x, y| {
        let r = sel.alloc_vreg_class(crate::machine::RegClass::Vec);
        sel.emit(MInst::new(
            op_id(lane_op),
            width,
            smallvec::smallvec![Operand::Reg(Reg::V(r)), Operand::Reg(Reg::V(x)), Operand::Reg(Reg::V(y))],
        ));
        r
    });
    store_vec_result(sel, slot, dst);
}

/// Vector Neg/Not: scalarize lane-wise (int neg is also a
/// `vsub*` from zero, but lane-wise is uniform).
pub(super) fn unary_op(sel: &mut FuncSel, mir: &Function, inst: Inst) {
    let (dst, slot) = vec_dst(sel, mir, inst);
    let ops = operands(mir, inst);
    let (elem, lanes) = elem_of(&mir.values[ops[0]].ty);
    match &mir.insts[inst].kind {
        InstKind::Neg(_) | InstKind::FNeg(_) => {
            if matches!(elem, Ty::Float(_)) {
                let width = elem_width(&elem);
                scalarize_unary_into(sel, dst, ops[0], mir, &elem, &elem, lanes, |sel, x| {
                    let r = sel.alloc_vreg_class(crate::machine::RegClass::Vec);
                    sel.emit(MInst::new(op_id(Op::FNeg), width, smallvec::smallvec![Operand::Reg(Reg::V(r)), Operand::Reg(Reg::V(x))]));
                    r
                });
            } else {
                scalarize_unary_into(sel, dst, ops[0], mir, &elem, &elem, lanes, |sel, x| {
                    let r = sel.alloc_vreg();
                    sel.emit(MInst::new(
                        op_id(Op::Neg),
                        Width::W64,
                        smallvec::smallvec![Operand::Reg(Reg::V(r)), Operand::Reg(Reg::V(x))],
                    ));
                    r
                });
            }
        }
        InstKind::Not(_) => {
            scalarize_unary_into(sel, dst, ops[0], mir, &elem, &elem, lanes, |sel, x| {
                let r = sel.alloc_vreg();
                sel.emit(MInst::new(
                    op_id(Op::Not),
                    Width::W64,
                    smallvec::smallvec![Operand::Reg(Reg::V(r)), Operand::Reg(Reg::V(x))],
                ));
                r
            });
        }
        _ => unreachable!(),
    }
    store_vec_result(sel, slot, dst);
}

/// Vector shifts. Native `vsl*/vsr*` when the count is a vector of
/// ≤32-bit lanes; a scalar count is splatted first. 64-bit lanes
/// scalarize.
pub(super) fn shift_op(sel: &mut FuncSel, mir: &Function, inst: Inst) {
    let (dst, slot) = vec_dst(sel, mir, inst);
    let ops = operands(mir, inst);
    let (elem, lanes) = elem_of(&mir.values[ops[0]].ty);
    let width = elem_width(&elem);
    let native = match &mir.insts[inst].kind {
        InstKind::Shl(..) => Op::VShl,
        InstKind::LShr(..) => Op::VSrl,
        _ => Op::VSra,
    };
    let lane_op = match &mir.insts[inst].kind {
        InstKind::Shl(..) => Op::ShlRR,
        InstKind::LShr(..) => Op::LshrRR,
        _ => Op::AshrRR,
    };
    if width != Width::W64 {
        let av = sel.value_vreg(mir, ops[0]);
        let bv = if is_vector(&mir.values[ops[1]].ty) {
            sel.value_vreg(mir, ops[1])
        } else {
            // Splat the scalar count through a slot (`vsplt*` reads
            // a vector register, not a GPR).
            let sd = vec_slot(sel);
            let cv = sel.value_vreg(mir, ops[1]);
            for lane in 0..lanes {
                lane_store(sel, sd, lane, &elem, cv);
            }
            load_vec(sel, sd)
        };
        emit3(sel, native, width, dst, av, bv);
        store_vec_result(sel, slot, dst);
        return;
    }
    let scalar_cnt = !is_vector(&mir.values[ops[1]].ty);
    let cnt_v = if scalar_cnt { Some(sel.value_vreg(mir, ops[1])) } else { None };
    let (sa, sb, sd) = (vec_slot(sel), vec_slot(sel), vec_slot(sel));
    let v = sel.value_vreg(mir, ops[0]);
    store_vec(sel, v, sa);
    if !scalar_cnt {
        let v = sel.value_vreg(mir, ops[1]);
        store_vec(sel, v, sb);
    }
    for lane in 0..lanes {
        let av = lane_load(sel, sa, lane, &elem);
        let bv = match cnt_v {
            Some(c) => c,
            None => lane_load(sel, sb, lane, &elem),
        };
        let r = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(lane_op),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(r)), Operand::Reg(Reg::V(av)), Operand::Reg(Reg::V(bv))],
        ));
        lane_store(sel, sd, lane, &elem, r);
    }
    load_vec_dst(sel, dst, sd);
    store_vec_result(sel, slot, dst);
}

fn invert_mask(sel: &mut FuncSel, dst: crate::machine::VReg, src: crate::machine::VReg, width: Width) {
    let ones = sel.alloc_vreg_class(crate::machine::RegClass::Vmx);
    sel.emit(MInst::new(op_id(Op::VSplatI), width, smallvec::smallvec![Operand::Reg(Reg::V(ones)), Operand::Imm(-1)]));
    emit3(sel, Op::VXor, width, dst, src, ones);
}

/// Integer vector compare producing a vector mask. Native when the
/// result lanes match the operand lane size; otherwise (result
/// lanes are 32-bit ints, operands narrower) scalarize per lane.
pub(super) fn vec_icmp(sel: &mut FuncSel, mir: &Function, inst: Inst, pred: glcc_mir::IcmpPred) {
    use glcc_mir::IcmpPred::*;
    let (dst, slot) = vec_dst(sel, mir, inst);
    let ops = operands(mir, inst);
    let (elem, lanes) = elem_of(&mir.values[ops[0]].ty);
    let res_ty = mir.values[mir.insts[inst].result.expect("icmp result")].ty.clone();
    let (_, res_lanes) = elem_of(&res_ty);
    debug_assert_eq!(res_lanes, lanes);
    let res_elem = elem_of(&res_ty).0;
    let width = elem_width(&elem);
    if elem.size_bytes() == res_elem.size_bytes() && width != Width::W64 {
        let av = sel.value_vreg(mir, ops[0]);
        let bv = sel.value_vreg(mir, ops[1]);
        let (op, swap, invert) = match pred {
            Eq => (Op::VCmpEq, false, false),
            Ne => (Op::VCmpEq, false, true),
            Slt | Ult => {
                if matches!(pred, Slt) {
                    (Op::VCmpGtS, true, false)
                } else {
                    (Op::VCmpGtU, true, false)
                }
            }
            Sgt => (Op::VCmpGtS, false, false),
            Ugt => (Op::VCmpGtU, false, false),
            Sle => (Op::VCmpGtS, true, true),
            Ule => (Op::VCmpGtU, true, true),
            Sge => (Op::VCmpGtS, false, true),
            Uge => (Op::VCmpGtU, false, true),
        };
        let (x, y) = if swap { (bv, av) } else { (av, bv) };
        if invert {
            let tmp = sel.alloc_vreg_class(crate::machine::RegClass::Vmx);
            emit3(sel, op, width, tmp, x, y);
            invert_mask(sel, dst, tmp, width);
        } else {
            emit3(sel, op, width, dst, x, y);
        }
        store_vec_result(sel, slot, dst);
        return;
    }
    let signed = matches!(pred, Slt | Sle | Sgt | Sge);
    let (sa, sb, sd) = (vec_slot(sel), vec_slot(sel), vec_slot(sel));
    let v = sel.value_vreg(mir, ops[0]);
    store_vec(sel, v, sa);
    let v = sel.value_vreg(mir, ops[1]);
    store_vec(sel, v, sb);
    for lane in 0..lanes {
        let mut av = lane_load(sel, sa, lane, &elem);
        let mut bv = lane_load(sel, sb, lane, &elem);
        if signed && elem.size_bytes() < 4 {
            let ext = if elem.size_bytes() == 1 { Op::Sxtb } else { Op::Sxth };
            for v in [&mut av, &mut bv] {
                let r = sel.alloc_vreg();
                sel.emit(MInst::new(op_id(ext), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(r)), Operand::Reg(Reg::V(*v))]));
                *v = r;
            }
        }
        let cmp_op = if signed { Op::Cmp } else { Op::Cmpl };
        sel.emit(MInst::new(
            op_id(cmp_op),
            Width::W32,
            smallvec::smallvec![Operand::Reg(Reg::V(av)), Operand::Reg(Reg::V(bv))],
        ));
        let cror = |sel: &mut FuncSel, ba: i64, bb: i64| {
            sel.emit(MInst::new(
                op_id(Op::Cror),
                Width::W64,
                smallvec::smallvec![Operand::Imm(0), Operand::Imm(ba), Operand::Imm(bb)],
            ));
        };
        let bit = match pred {
            Eq => crate::ppc64::cond::EQ,
            Ne => {
                cror(sel, 0, 1);
                crate::ppc64::cond::LT
            }
            Sle | Ule => {
                cror(sel, 0, 2);
                crate::ppc64::cond::LT
            }
            Ult | Slt => crate::ppc64::cond::LT,
            Ugt | Sgt => crate::ppc64::cond::GT,
            Uge | Sge => {
                cror(sel, 1, 2);
                crate::ppc64::cond::LT
            }
        };
        let mask = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::Cset),
            Width::W32,
            smallvec::smallvec![Operand::Reg(Reg::V(mask)), Operand::Imm(bit as i64)],
        ));
        let neg = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::Neg),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(neg)), Operand::Reg(Reg::V(mask))],
        ));
        lane_store(sel, sd, lane, &res_elem, neg);
    }
    load_vec_dst(sel, dst, sd);
    store_vec_result(sel, slot, dst);
}

/// Float vector compare producing a vector mask (F32 native;
/// F64 scalarized through scalar FCmp per lane).
pub(super) fn vec_fcmp(sel: &mut FuncSel, mir: &Function, inst: Inst, pred: glcc_mir::FcmpPred) {
    use glcc_mir::FcmpPred::*;
    let (dst, slot) = vec_dst(sel, mir, inst);
    let ops = operands(mir, inst);
    let (elem, lanes) = elem_of(&mir.values[ops[0]].ty);
    let res_elem = elem_of(&mir.values[mir.insts[inst].result.expect("fcmp result")].ty).0;
    if matches!(elem, Ty::Float(FloatKind::F32)) {
        let av = sel.value_vreg(mir, ops[0]);
        let bv = sel.value_vreg(mir, ops[1]);
        let w = Width::W32;
        let gt = |sel: &mut FuncSel, d: crate::machine::VReg, x: crate::machine::VReg, y: crate::machine::VReg| emit3(sel, Op::VCmpGtF, w, d, x, y);
        match pred {
            Eq => emit3(sel, Op::VCmpEqF, w, dst, av, bv),
            Ne => {
                let t = sel.alloc_vreg_class(crate::machine::RegClass::Vmx);
                emit3(sel, Op::VCmpEqF, w, t, av, bv);
                invert_mask(sel, dst, t, w);
            }
            Gt => gt(sel, dst, av, bv),
            Lt => gt(sel, dst, bv, av),
            Ge => {
                let t = sel.alloc_vreg_class(crate::machine::RegClass::Vmx);
                gt(sel, t, av, bv);
                invert_mask(sel, dst, t, w);
            }
            Le => {
                let t = sel.alloc_vreg_class(crate::machine::RegClass::Vmx);
                gt(sel, t, bv, av);
                invert_mask(sel, dst, t, w);
            }
            Uno | Ord => {
                let (lt, gt_, eq) = (
                    sel.alloc_vreg_class(crate::machine::RegClass::Vmx),
                    sel.alloc_vreg_class(crate::machine::RegClass::Vmx),
                    sel.alloc_vreg_class(crate::machine::RegClass::Vmx),
                );
                gt(sel, lt, bv, av);
                gt(sel, gt_, av, bv);
                emit3(sel, Op::VCmpEqF, w, eq, av, bv);
                let any = sel.alloc_vreg_class(crate::machine::RegClass::Vmx);
                emit3(sel, Op::VMovRR, w, any, lt, gt_);
                let any2 = sel.alloc_vreg_class(crate::machine::RegClass::Vmx);
                emit3(sel, Op::VMovRR, w, any2, any, eq);
                if matches!(pred, Uno) {
                    invert_mask(sel, dst, any2, w);
                } else {
                    emit3(sel, Op::VMovRR, w, dst, any2, any2);
                }
            }
        }
        store_vec_result(sel, slot, dst);
        return;
    }
    let (sa, sb, sd) = (vec_slot(sel), vec_slot(sel), vec_slot(sel));
    let v = sel.value_vreg(mir, ops[0]);
    store_vec(sel, v, sa);
    let v = sel.value_vreg(mir, ops[1]);
    store_vec(sel, v, sb);
    for lane in 0..lanes {
        let av = lane_load(sel, sa, lane, &elem);
        let bv = lane_load(sel, sb, lane, &elem);
        sel.emit(MInst::new(
            op_id(Op::FCmp),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(av)), Operand::Reg(Reg::V(bv))],
        ));
        let bit = super::float::cond_bit(sel, pred);
        let mask = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::Cset),
            Width::W32,
            smallvec::smallvec![Operand::Reg(Reg::V(mask)), Operand::Imm(bit as i64)],
        ));
        let neg = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::Neg),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(neg)), Operand::Reg(Reg::V(mask))],
        ));
        lane_store(sel, sd, lane, &res_elem, neg);
    }
    load_vec_dst(sel, dst, sd);
    store_vec_result(sel, slot, dst);
}

/// MIR Splat: broadcast a scalar to all lanes.
pub(super) fn splat(sel: &mut FuncSel, mir: &Function, inst: Inst, scalar: Value) {
    let (dst, slot) = vec_dst(sel, mir, inst);
    let (elem, lanes) = elem_of(&mir.values[mir.insts[inst].result.expect("splat result")].ty);
    // `vsplt*` splat a vector-register lane, not a GPR, so scalar
    // splats go through a slot (the immediate forms are separate).
    let sd = vec_slot(sel);
    let sv = sel.value_vreg(mir, scalar);
    for lane in 0..lanes {
        lane_store(sel, sd, lane, &elem, sv);
    }
    load_vec_dst(sel, dst, sd);
    store_vec_result(sel, slot, dst);
}

/// MIR ExtractLane.
pub(super) fn extract_lane(sel: &mut FuncSel, mir: &Function, inst: Inst, vec: Value, lane: u8) {
    let ops = operands(mir, inst);
    debug_assert_eq!(ops[0], vec);
    let (elem, _) = elem_of(&mir.values[vec].ty);
    let sa = vec_slot(sel);
    let v = sel.value_vreg(mir, vec);
    store_vec(sel, v, sa);
    let is_float_lane = matches!(elem, Ty::Float(_));
    let (dst, dst_slot) = if is_float_lane {
        let res = mir.insts[inst].result.expect("extractlane has a result");
        match sel.value_loc(mir, res) {
            ValLoc::Slot(slot) => (sel.alloc_vreg_class(crate::machine::RegClass::Vec), Some(slot)),
            ValLoc::Reg(vr) => (vr, None),
        }
    } else {
        result_dest(sel, mir, inst)
    };
    let mem = slot_mem(sa, lane as i64 * elem.size_bytes() as i64);
    if is_float_lane {
        let width = if matches!(elem, Ty::Float(FloatKind::F64)) { Width::W64 } else { Width::W32 };
        sel.emit(MInst::new(op_id(Op::FLoad), width, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(mem)]));
        if let Some(slot) = dst_slot {
            sel.emit(MInst::new(op_id(Op::FStore), width, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(slot_mem(slot, 0))]));
        }
    } else {
        sel.emit(MInst::new(
            op_id(Op::Load),
            value_width(&elem),
            smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(mem)],
        ));
        store_result(sel, dst_slot, dst, value_width(&elem));
    }
}

/// MIR ShuffleVector via slots (lane indices may cross elements).
pub(super) fn shuffle(sel: &mut FuncSel, mir: &Function, inst: Inst, lhs: Value, rhs: Value, lanes: &[u8]) {
    let (dst, slot) = vec_dst(sel, mir, inst);
    let (elem, _) = elem_of(&mir.values[lhs].ty);
    let lhs_lanes = elem_of(&mir.values[lhs].ty).1;
    let (sl, sr, sd) = (vec_slot(sel), vec_slot(sel), vec_slot(sel));
    let v = sel.value_vreg(mir, lhs);
    store_vec(sel, v, sl);
    let v = sel.value_vreg(mir, rhs);
    store_vec(sel, v, sr);
    for (i, &idx) in lanes.iter().enumerate() {
        let (slot, lane) = if (idx as u32) < lhs_lanes { (sl, idx as u32) } else { (sr, idx as u32 - lhs_lanes) };
        let v = lane_load(sel, slot, lane, &elem);
        lane_store(sel, sd, i as u32, &elem, v);
    }
    load_vec_dst(sel, dst, sd);
    store_vec_result(sel, slot, dst);
}

/// Vector ternary with a scalar condition (MIR Select lowering
/// rejects vector conditions, so vec_sel scalarizes in the
/// frontend lowering instead; this covers `cond ? vec : vec`).
pub(super) fn vec_select(sel: &mut FuncSel, mir: &Function, inst: Inst, cond: Value, then_v: Value, else_v: Value) {
    let (dst, slot) = vec_dst(sel, mir, inst);
    let (elem, lanes) = elem_of(&mir.values[then_v].ty);
    let bit = super::cond::cond_cc(sel, mir, cond);
    let (st, se, sd) = (vec_slot(sel), vec_slot(sel), vec_slot(sel));
    let v = sel.value_vreg(mir, then_v);
    store_vec(sel, v, st);
    let v = sel.value_vreg(mir, else_v);
    store_vec(sel, v, se);
    for lane in 0..lanes {
        let mut tv = lane_load(sel, st, lane, &elem);
        let ev = lane_load(sel, se, lane, &elem);
        let r = lane_vreg(sel, &elem);
        if matches!(elem, Ty::Float(_)) {
            // The branchless select works on GPRs; route FPR lanes
            // through the int file like the scalar float select.
            let w = elem_width(&elem);
            let tg = sel.alloc_vreg();
            let eg = sel.alloc_vreg();
            sel.emit(MInst::new(op_id(Op::VecToGpr), w, smallvec::smallvec![Operand::Reg(Reg::V(tg)), Operand::Reg(Reg::V(tv))]));
            sel.emit(MInst::new(op_id(Op::VecToGpr), w, smallvec::smallvec![Operand::Reg(Reg::V(eg)), Operand::Reg(Reg::V(ev))]));
            let rg = sel.alloc_vreg();
            sel.emit(MInst::new(
                op_id(Op::Sel),
                Width::W64,
                smallvec::smallvec![Operand::Reg(Reg::V(rg)), Operand::Reg(Reg::V(tg)), Operand::Reg(Reg::V(eg)), Operand::Imm(bit as i64)],
            ));
            sel.emit(MInst::new(op_id(Op::GprToVec), w, smallvec::smallvec![Operand::Reg(Reg::V(r)), Operand::Reg(Reg::V(rg))]));
            tv = r;
            lane_store(sel, sd, lane, &elem, tv);
            continue;
        }
        sel.emit(MInst::new(
            op_id(Op::Sel),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(r)), Operand::Reg(Reg::V(tv)), Operand::Reg(Reg::V(ev)), Operand::Imm(bit as i64)],
        ));
        lane_store(sel, sd, lane, &elem, r);
    }
    load_vec_dst(sel, dst, sd);
    store_vec_result(sel, slot, dst);
}

/// Vector converts (SItoF/UItoF/SFtoI/UFtoI and lane trunc/ext
/// shapes): scalarize per lane with the scalar convert ops.
pub(super) fn convert(sel: &mut FuncSel, mir: &Function, inst: Inst, src: Value) {
    let (dst, slot) = vec_dst(sel, mir, inst);
    let src_ty = mir.values[src].ty.clone();
    let res_ty = mir.values[mir.insts[inst].result.expect("convert result")].ty.clone();
    let (src_elem, lanes) = elem_of(&src_ty);
    let (dst_elem, _) = elem_of(&res_ty);
    let kind = &mir.insts[inst].kind;
    scalarize_unary_into(sel, dst, src, mir, &src_elem, &dst_elem, lanes, |sel, x| {
        let (op, width, imm): (Op, Width, Option<i64>) = match kind {
            InstKind::SItoF(_) | InstKind::UItoF(_) => {
                let op = if matches!(kind, InstKind::SItoF(_)) { Op::Scvtf } else { Op::Ucvtf };
                let w = if matches!(dst_elem, Ty::Float(FloatKind::F32)) { Width::W32 } else { Width::W64 };
                (op, w, Some((src_elem.size_bytes() * 8) as i64))
            }
            InstKind::SFtoI(_) | InstKind::UFtoI(_) => {
                let op = if matches!(kind, InstKind::SFtoI(_)) { Op::Fcvtzs } else { Op::Fcvtzus };
                let w = if dst_elem.size_bytes() <= 4 { Width::W32 } else { Width::W64 };
                let bits = if matches!(src_elem, Ty::Float(FloatKind::F64)) { 64 } else { 32 };
                (op, w, Some(bits))
            }
            InstKind::Trunc(_) | InstKind::Zext(_) => {
                let rclass = if matches!(dst_elem, Ty::Float(_)) {
                    crate::machine::RegClass::Vec
                } else {
                    crate::machine::RegClass::Gpr
                };
                let r = sel.alloc_vreg_class(rclass);
                sel.emit(MInst::new(
                    op_id(Op::MovRR),
                    Width::W64,
                    smallvec::smallvec![Operand::Reg(Reg::V(r)), Operand::Reg(Reg::V(x))],
                ));
                return r;
            }
            InstKind::Sext(_) => {
                let op = match src_elem.size_bytes() {
                    1 => Op::Sxtb,
                    2 => Op::Sxth,
                    _ => Op::Sxtw,
                };
                (op, Width::W64, None)
            }
            InstKind::Fptrunc(_) => (Op::Frsp, Width::W64, None),
            InstKind::Fpext(_) => (Op::FMovRR, Width::W64, None),
            _ => unreachable!(),
        };
        let rclass = if matches!(dst_elem, Ty::Float(_)) {
            crate::machine::RegClass::Vec
        } else {
            crate::machine::RegClass::Gpr
        };
        let r = sel.alloc_vreg_class(rclass);
        let mut ops = smallvec::smallvec![Operand::Reg(Reg::V(r)), Operand::Reg(Reg::V(x))];
        if let Some(i) = imm {
            ops.push(Operand::Imm(i));
        }
        sel.emit(MInst::new(op_id(op), width, ops));
        r
    });
    store_vec_result(sel, slot, dst);
}
