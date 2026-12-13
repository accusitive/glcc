//! 128-bit SIMD selection. MIR vectors only exist as SSA values (the
//! vectorizer never stores them in memory), so each one lives whole in
//! an xmm register and Load/Store move all 16 bytes.
//!
//! The baseline x86-64 ISA is SSE2. Everything the vectorizer emits has
//! an SSE2 form except byte shifts and 8/64-bit lane multiplies, which
//! fall back to per-lane scalar code through a stack image.

use glcc_mir::{Const, Def, FloatKind, Function, Inst, InstKind, PackedIntOp, PackedPackKind, PackedShufMode, Sse41Op, SsseaOp, Ty, Value};

use crate::machine::{MInst, MemOperand, Operand, Reg, RegClass, VReg, Width};
use crate::sel::{FuncSel, ValLoc, result_dest, single_value, store_result};

use super::tables::{Op, op_id};

/// Width carried by vector instructions: the 32-bit form adds no
/// operand-size or REX.W prefix, and SSE encodes the real 128-bit
/// operation in its opcode.
const VW: Width = Width::W32;

/// A vector value's element type and lane count.
fn vector_ty(ty: &Ty) -> Option<(&Ty, u32)> {
    match ty {
        Ty::Vector { elem, lanes } => Some((elem, *lanes)),
        _ => None,
    }
}

/// Element/lane info of a vector result type, unwrapping an aggregate
/// wrapper (a struct/array whose first field is the vector) when the
/// result is slot-homed under one.
fn result_vector_ty(ty: &Ty) -> Option<(&Ty, u32)> {
    match vector_ty(ty) {
        Some(v) => Some(v),
        None => match ty {
            Ty::Struct { fields, .. } => fields.first().and_then(vector_ty),
            Ty::Array { elem, .. } => vector_ty(elem),
            _ => None,
        },
    }
}

fn lane_bytes(elem: &Ty) -> i64 {
    elem.size_bytes() as i64
}

fn int_width(bits: u32) -> Width {
    match bits {
        8 => Width::W8,
        16 => Width::W16,
        32 => Width::W32,
        _ => Width::W64,
    }
}

fn is_float(ty: &Ty) -> bool {
    matches!(ty, Ty::Float(_))
}

fn is_f64(ty: &Ty) -> bool {
    matches!(ty, Ty::Float(FloatKind::F64))
}

fn int_bits(ty: &Ty) -> Option<u32> {
    match ty {
        Ty::Int { bits } => Some(*bits),
        _ => None,
    }
}

fn alloc_vec(sel: &mut FuncSel) -> VReg {
    sel.alloc_vreg_class(RegClass::Vec)
}

fn move_vec(sel: &mut FuncSel, dst: VReg, src: VReg) {
    sel.emit(MInst::new(
        op_id(Op::MovupsL),
        VW,
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src))],
    ));
}

/// Register holding a vector value. A vector parameter the convention
/// passes by reference lives in a home slot, not a register, so load it
/// whole into a fresh xmm register.
fn vec_reg(sel: &mut FuncSel, mir: &Function, v: Value) -> VReg {
    if let ValLoc::Slot(slot) = sel.value_loc(mir, v) {
        let vr = alloc_vec(sel);
        load_vec(sel, vr, slot, 0);
        return vr;
    }
    sel.value_vreg(mir, v)
}

fn emit2(sel: &mut FuncSel, op: Op, dst: VReg, a: VReg, b: VReg) {
    sel.emit(MInst::new(
        op_id(op),
        VW,
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(a)), Operand::Reg(Reg::V(b))],
    ));
}

fn emit_imm_op(sel: &mut FuncSel, op: Op, dst: VReg, src: VReg, imm: i64) {
    sel.emit(MInst::new(
        op_id(op),
        VW,
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src)), Operand::Imm(imm)],
    ));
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

/// Copy a vector into a fresh 16-byte frame slot so individual lanes can
/// be read as scalars.
fn spill_vec(sel: &mut FuncSel, v: VReg) -> u32 {
    let slot = sel.slot(16, 16);
    sel.emit(MInst::new(
        op_id(Op::MovupsS),
        VW,
        smallvec::smallvec![Operand::Reg(Reg::V(v)), Operand::Mem(slot_mem(slot, 0))],
    ));
    slot
}

fn load_vec(sel: &mut FuncSel, dst: VReg, slot: u32, disp: i64) {
    sel.emit(MInst::new(
        op_id(Op::MovupsL),
        VW,
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(slot_mem(slot, disp))],
    ));
}

/// Destination for a vector arm: the preassigned register, or a fresh
/// Vec temp paired with the result slot when the result is slot-homed
/// (an aggregate wrapper around the vector type). `result_vreg` would
/// materialize the slot address into a Gpr vreg the SSE instruction
/// then redefines; `store_vec_result` writes the temp's 16 bytes into
/// the slot afterwards instead.
fn vec_dest(sel: &mut FuncSel, mir: &Function, inst: Inst) -> (VReg, Option<u32>) {
    let res = mir.insts[inst].result.expect("vector instruction has a result");
    match sel.value_loc(mir, res) {
        ValLoc::Slot(slot) => (alloc_vec(sel), Some(slot)),
        ValLoc::Reg(vr) => (vr, None),
    }
}

fn store_vec_result(sel: &mut FuncSel, slot: Option<u32>, dst: VReg) {
    if let Some(slot) = slot {
        sel.emit(MInst::new(
            op_id(Op::MovupsS),
            VW,
            smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(slot_mem(slot, 0))],
        ));
    }
}

/// Load one lane from a stack image as a scalar.
fn load_lane(sel: &mut FuncSel, elem: &Ty, slot: u32, disp: i64) -> VReg {
    if is_float(elem) {
        let dst = alloc_vec(sel);
        let op = if is_f64(elem) { Op::MovsdL } else { Op::MovssL };
        sel.emit(MInst::new(
            op_id(op),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(slot_mem(slot, disp))],
        ));
        dst
    } else {
        let bits = int_bits(elem).unwrap_or(32);
        let dst = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::Load),
            int_width(bits),
            smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(slot_mem(slot, disp))],
        ));
        dst
    }
}

fn store_lane(sel: &mut FuncSel, elem: &Ty, slot: u32, disp: i64, src: VReg) {
    if is_float(elem) {
        let op = if is_f64(elem) { Op::MovsdS } else { Op::MovssS };
        sel.emit(MInst::new(
            op_id(op),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(src)), Operand::Mem(slot_mem(slot, disp))],
        ));
    } else {
        let bits = int_bits(elem).unwrap_or(32);
        sel.emit(MInst::new(
            op_id(Op::Store),
            int_width(bits),
            smallvec::smallvec![Operand::Reg(Reg::V(src)), Operand::Mem(slot_mem(slot, disp))],
        ));
    }
}

/// Whether this instruction produces or consumes a vector value. Such
/// instructions bypass the scalar pattern table.
pub(super) fn handles(mir: &Function, inst: Inst) -> bool {
    // Calls keep the generic selection path: the ABI now classifies
    // vector parameters and returns, so their moves are not per-op.
    if matches!(
        mir.insts[inst].kind,
        InstKind::Call { .. }
            | InstKind::CallExtern { .. }
            | InstKind::CallIndirect { .. }
            // Aggregate moves stay on the generic path, which knows the
            // field offsets and the aggregate's home slot; a vector field
            // is just another field there.
            | InstKind::InsertValue { .. }
            | InstKind::ExtractValue { .. }
    ) {
        return false;
    }
    if mir.insts[inst].result.is_some_and(|r| result_vector_ty(&mir.values[r].ty).is_some()) {
        return true;
    }
    let mut found = false;
    mir.insts[inst].kind.for_each_operand(&mut |v| found |= vector_ty(&mir.values[v].ty).is_some());
    found
}

/// Lower one vector instruction. Panics for shapes the vectorizer cannot
/// produce.
pub(super) fn select(sel: &mut FuncSel, mir: &Function, inst: Inst) -> bool {
    match &mir.insts[inst].kind {
        InstKind::Load { addr, .. } => {
            let res = mir.insts[inst].result.expect("vector load has a result");
            let is_vec = vector_ty(&mir.values[res].ty).is_some() || mir.values[res].ty.is_aggregate();
            let (dst, slot) = if is_vec { vec_dest(sel, mir, inst) } else { result_dest(sel, mir, inst) };
            let mem = sel.mem_of(mir, *addr);
            let op = if is_vec { Op::MovupsL } else { Op::Load };
            let width = if op == Op::MovupsL { VW } else { crate::sel::value_width(&mir.values[res].ty) };
            sel.emit(MInst::new(op_id(op), width, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(mem)]));
            if is_vec {
                store_vec_result(sel, slot, dst);
            } else {
                store_result(sel, slot, dst, width);
            }
        }
        InstKind::Store { addr, val, .. } => {
            let src = vec_reg(sel, mir, *val);
            let mem = sel.mem_of(mir, *addr);
            let op = if vector_ty(&mir.values[*val].ty).is_some() { Op::MovupsS } else { Op::Store };
            let width = if op == Op::MovupsS { VW } else { crate::sel::value_width(&mir.values[*val].ty) };
            sel.emit(MInst::new(op_id(op), width, smallvec::smallvec![Operand::Reg(Reg::V(src)), Operand::Mem(mem)]));
        }
        InstKind::Splat(v) => splat(sel, mir, inst, *v),
        InstKind::ExtractLane { vec, lane } => extract_lane(sel, mir, inst, *vec, *lane),
        InstKind::Sssea { op, lhs, rhs, imm } => ssse3_op(sel, mir, inst, *op, *lhs, *rhs, *imm),
        InstKind::PackedInt { op, lhs, rhs, imm } => packed_int_op(sel, mir, inst, *op, *lhs, *rhs, *imm),
        InstKind::Sse41 { op, lhs, rhs, aux, imm } => sse41_op(sel, mir, inst, *op, *lhs, *rhs, *aux, *imm),
        InstKind::ShuffleVector { lhs, rhs, lanes } => shuffle(sel, mir, inst, *lhs, *rhs, lanes),
        InstKind::Add(a, b) | InstKind::Sub(a, b) | InstKind::And(a, b) | InstKind::Or(a, b) | InstKind::Xor(a, b) => {
            let op = match &mir.insts[inst].kind {
                InstKind::Add(..) => Elem::Add,
                InstKind::Sub(..) => Elem::Sub,
                InstKind::And(..) => Elem::And,
                InstKind::Or(..) => Elem::Or,
                InstKind::Xor(..) => Elem::Xor,
                _ => unreachable!(),
            };
            integer_binop(sel, mir, inst, op, *a, *b);
        }
        InstKind::SItoF(src) => sitof_vec(sel, mir, inst, *src),
        InstKind::Sext(src) => widen_vec(sel, mir, inst, *src, true),
        InstKind::Zext(src) => widen_vec(sel, mir, inst, *src, false),
        InstKind::Select { cond, then_val, else_val } => {
            // Blend: (a & mask) | (b & ~mask) as b ^ ((a ^ b) & mask),
            // with the compare's full-width per-lane mask.
            let (dst, slot) = vec_dest(sel, mir, inst);
            let mask = vec_reg(sel, mir, *cond);
            let av = vec_reg(sel, mir, *then_val);
            let bv = vec_reg(sel, mir, *else_val);
            let t = alloc_vec(sel);
            emit2(sel, Op::PXor, t, av, bv);
            let t2 = alloc_vec(sel);
            emit2(sel, Op::PAnd, t2, t, mask);
            emit2(sel, Op::PXor, dst, bv, t2);
            store_vec_result(sel, slot, dst);
        }
        InstKind::Shl(a, b) | InstKind::LShr(a, b) | InstKind::AShr(a, b) => shift(sel, mir, inst, *a, *b),
        InstKind::Mul(a, b) => multiply(sel, mir, inst, *a, *b),
        InstKind::Icmp { pred, lhs, rhs } => int_icmp(sel, mir, inst, *pred, *lhs, *rhs),
        InstKind::Fcmp { pred, lhs, rhs } => float_cmp(sel, mir, inst, *pred, *lhs, *rhs),
        InstKind::FNeg(v) => float_neg(sel, mir, inst, *v),
        InstKind::FAdd(a, b) | InstKind::FSub(a, b) | InstKind::FMul(a, b) | InstKind::FDiv(a, b) => {
            let op = match &mir.insts[inst].kind {
                InstKind::FAdd(..) => Elem::FAdd,
                InstKind::FSub(..) => Elem::FSub,
                InstKind::FMul(..) => Elem::FMul,
                InstKind::FDiv(..) => Elem::FDiv,
                _ => unreachable!(),
            };
            float_binop(sel, mir, inst, op, *a, *b);
        }
        InstKind::Bitcast(_) => {
            let src = single_value(mir, inst);
            let (dst, slot) = vec_dest(sel, mir, inst);
            // A vector-to-vector bitcast is a 128-bit move, with an
            // aggregate wrapper on either side reading or writing the
            // wrapper's slot instead; a scalar-to-vector one would
            // need a lane arrangement this module cannot infer.
            let src_ty = &mir.values[src].ty;
            let dst_ty = &mir.values[mir.insts[inst].result.expect("bitcast has a result")].ty;
            if (vector_ty(src_ty).is_none() && !src_ty.is_aggregate()) || (vector_ty(dst_ty).is_none() && !dst_ty.is_aggregate()) {
                panic!("glcc native backend: vector bitcast from {:?} to {:?} in function {}", src_ty, dst_ty, mir.name);
            }
            let src_v = vec_reg(sel, mir, src);
            move_vec(sel, dst, src_v);
            store_vec_result(sel, slot, dst);
        }
        other => panic!("glcc native backend: vector lowering for {other:?} in function {}", mir.name),
    }
    true
}

#[derive(Clone, Copy)]
enum Elem {
    Add,
    Sub,
    And,
    Or,
    Xor,
    FAdd,
    FSub,
    FMul,
    FDiv,
}

fn float_op(op: Elem, elem: &Ty) -> Op {
    let double = is_f64(elem);
    match (op, double) {
        (Elem::FAdd, false) => Op::AddPS,
        (Elem::FAdd, true) => Op::AddPD,
        (Elem::FSub, false) => Op::SubPS,
        (Elem::FSub, true) => Op::SubPD,
        (Elem::FMul, false) => Op::MulPS,
        (Elem::FMul, true) => Op::MulPD,
        (Elem::FDiv, false) => Op::DivPS,
        (Elem::FDiv, true) => Op::DivPD,
        _ => unreachable!("not a float op"),
    }
}

fn float_binop(sel: &mut FuncSel, mir: &Function, inst: Inst, op: Elem, a: Value, b: Value) {
    // Commutative: prefer a loaded left operand so the two-address
    // destination needs no copy (see `is_load_value` in select.rs),
    // and never tie the destination to an int-to-float conversion
    // result when the other operand is available (see
    // `is_convert_value` there; the packed chains serialize the
    // same way on Zen3).
    let (a, b) = if matches!(op, Elem::FAdd | Elem::FMul)
        && ((!super::select::is_load_value(mir, a) && super::select::is_load_value(mir, b))
            || (super::select::is_convert_value(mir, a) && !super::select::is_convert_value(mir, b)))
    {
        (b, a)
    } else {
        (a, b)
    };
    let (elem, _) = vector_ty(&mir.values[a].ty).expect("float vector operand");
    let (dst, slot) = vec_dest(sel, mir, inst);
    let av = vec_reg(sel, mir, a);
    let bv = vec_reg(sel, mir, b);
    emit2(sel, float_op(op, elem), dst, av, bv);
    store_vec_result(sel, slot, dst);
}

fn integer_binop(sel: &mut FuncSel, mir: &Function, inst: Inst, op: Elem, a: Value, b: Value) {
    // Commutative add: prefer a loaded left operand (see `float_binop`).
    let (a, b) = if matches!(op, Elem::Add) && !super::select::is_load_value(mir, a) && super::select::is_load_value(mir, b) {
        (b, a)
    } else {
        (a, b)
    };
    let (elem, _) = vector_ty(&mir.values[a].ty).expect("integer vector operand");
    let av = vec_reg(sel, mir, a);
    let op = match op {
        Elem::Add if is_float(elem) => return float_binop(sel, mir, inst, Elem::FAdd, a, b),
        Elem::Sub if is_float(elem) => return float_binop(sel, mir, inst, Elem::FSub, a, b),
        _ => match (op, int_bits(elem).expect("integer vector lane")) {
            (Elem::Add, 8) => Op::PAddB,
            (Elem::Add, 16) => Op::PAddW,
            (Elem::Add, 32) => Op::PAddD,
            (Elem::Add, 64) => Op::PAddQ,
            (Elem::Sub, 8) => Op::PSubB,
            (Elem::Sub, 16) => Op::PSubW,
            (Elem::Sub, 32) => Op::PSubD,
            (Elem::Sub, 64) => Op::PSubQ,
            (Elem::And, _) => Op::PAnd,
            (Elem::Or, _) => Op::POr,
            (Elem::Xor, _) => Op::PXor,
            _ => unreachable!("not an integer vector op"),
        },
    };
    let bv = vec_reg(sel, mir, b);
    let (dst, slot) = vec_dest(sel, mir, inst);
    emit2(sel, op, dst, av, bv);
    store_vec_result(sel, slot, dst);
}

/// One SSSE3 instruction over 128-bit vectors: a destructive
/// two-operand form (or the unary absolute-value forms, and
/// `palignr` with its immediate) onto the result register.
fn ssse3_op(sel: &mut FuncSel, mir: &Function, inst: Inst, op: SsseaOp, lhs: Value, rhs: Option<Value>, imm: u32) {
    use SsseaOp::*;
    let (dst, slot) = vec_dest(sel, mir, inst);
    let av = vec_reg(sel, mir, lhs);
    match op {
        FloatHAdd { ps } => {
            let bv = vec_reg(sel, mir, rhs.expect("haddps rhs"));
            emit2(sel, if ps { Op::HAddPS } else { Op::HAddPD }, dst, av, bv);
            store_vec_result(sel, slot, dst);
            return;
        }
        FloatHSub { ps } => {
            let bv = vec_reg(sel, mir, rhs.expect("hsubps rhs"));
            emit2(sel, if ps { Op::HSubPS } else { Op::HSubPD }, dst, av, bv);
            store_vec_result(sel, slot, dst);
            return;
        }
        FloatAddSub { ps } => {
            let bv = vec_reg(sel, mir, rhs.expect("addsubps rhs"));
            emit2(sel, if ps { Op::AddSubPS } else { Op::AddSubPD }, dst, av, bv);
            store_vec_result(sel, slot, dst);
            return;
        }
        MovDup { high } => {
            let mop = if high { Op::MovShDup } else { Op::MovSLDup };
            sel.emit(MInst::new(op_id(mop), VW, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(av))]));
            store_vec_result(sel, slot, dst);
            return;
        }
        _ => {}
    }
    let (elem, _) = vector_ty(&mir.values[lhs].ty).expect("sssea lhs vector");
    let bits = int_bits(elem).expect("sssea integer lanes");
    match op {
        Abs => {
            let mop = match bits {
                8 => Op::PAbsB,
                16 => Op::PAbsW,
                _ => Op::PAbsD,
            };
            sel.emit(MInst::new(op_id(mop), VW, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(av))]));
        }
        AlignR => {
            // The MIR immediate is the builtin's bit count; the
            // instruction's imm8 counts bytes.
            let bv = vec_reg(sel, mir, rhs.expect("palignr rhs"));
            sel.emit(MInst::new(
                op_id(Op::PAlignR),
                VW,
                smallvec::smallvec![
                    Operand::Reg(Reg::V(dst)),
                    Operand::Reg(Reg::V(av)),
                    Operand::Reg(Reg::V(bv)),
                    Operand::Imm(i64::from(imm / 8)),
                ],
            ));
        }
        _ => {
            let bv = vec_reg(sel, mir, rhs.expect("sssea rhs"));
            let mop = match (op, bits) {
                (ShufB, _) => Op::PShufB,
                (HAdd, 16) => Op::PHAddW,
                (HAdd, _) => Op::PHAddD,
                (HAddSat, _) => Op::PHAddSW,
                (HSub, 16) => Op::PHSubW,
                (HSub, _) => Op::PHSubD,
                (HSubSat, _) => Op::PHSubSW,
                (MaddUbs, _) => Op::PMaddUBSW,
                (MulHrs, _) => Op::PMulHRSW,
                (Sign, 8) => Op::PSignB,
                (Sign, 16) => Op::PSignW,
                (Sign, _) => Op::PSignD,
                _ => unreachable!("sssea operation {op:?} at {bits} bits"),
            };
            emit2(sel, mop, dst, av, bv);
        }
    }
    store_vec_result(sel, slot, dst);
}

/// One SSE2 packed-integer instruction over 128-bit vectors:
/// destructive two-operand forms, the immediate shuffle/byte-shift
/// forms, and `pmuludq` as its even/odd dword sequence.
fn packed_int_op(sel: &mut FuncSel, mir: &Function, inst: Inst, op: PackedIntOp, lhs: Value, rhs: Option<Value>, imm: u32) {
    use PackedIntOp::*;
    let (elem, _) = vector_ty(&mir.values[lhs].ty).expect("packed lhs vector");
    let bits = int_bits(elem).expect("packed integer lanes");
    let (dst, slot) = vec_dest(sel, mir, inst);
    let av = vec_reg(sel, mir, lhs);
    match op {
        ByteShift { left } => {
            let mop = if left { Op::PSllDQ } else { Op::PSrlDQ };
            emit_imm_op(sel, mop, dst, av, i64::from(imm));
        }
        Shuf { mode } => {
            let mop = match mode {
                PackedShufMode::D => Op::PShufD,
                PackedShufMode::LowW => Op::PShufLW,
                PackedShufMode::HighW => Op::PShufHW,
            };
            emit_imm_op(sel, mop, dst, av, i64::from(imm));
        }
        MulLoDq => {
            // pmuludq already produces the two 64-bit products.
            let bv = vec_reg(sel, mir, rhs.expect("pmuludq rhs"));
            emit2(sel, Op::PMulUDQ, dst, av, bv);
        }
        _ => {
            let bv = vec_reg(sel, mir, rhs.expect("packed rhs"));
            let mop = match (op, bits) {
                (SatAdd { unsigned: false }, 8) => Op::PAddSB,
                (SatAdd { unsigned: false }, _) => Op::PAddSW,
                (SatAdd { unsigned: true }, 8) => Op::PAddUSB,
                (SatAdd { unsigned: true }, _) => Op::PAddUSW,
                (SatSub { unsigned: false }, 8) => Op::PSubSB,
                (SatSub { unsigned: false }, _) => Op::PSubSW,
                (SatSub { unsigned: true }, 8) => Op::PSubUSB,
                (SatSub { unsigned: true }, _) => Op::PSubUSW,
                (MinMax { min: true, signed: true }, 8) => Op::PMinSB,
                (MinMax { min: true, signed: true }, 16) => Op::PMinSW,
                (MinMax { min: true, signed: true }, _) => Op::PMinSD,
                (MinMax { min: true, signed: false }, 8) => Op::PMinUB,
                (MinMax { min: true, signed: false }, 16) => Op::PMinUW,
                (MinMax { min: true, signed: false }, _) => Op::PMinUD,
                (MinMax { min: false, signed: true }, 8) => Op::PMaxSB,
                (MinMax { min: false, signed: true }, 16) => Op::PMaxSW,
                (MinMax { min: false, signed: true }, _) => Op::PMaxSD,
                (MinMax { min: false, signed: false }, 8) => Op::PMaxUB,
                (MinMax { min: false, signed: false }, 16) => Op::PMaxUW,
                (MinMax { min: false, signed: false }, _) => Op::PMaxUD,
                (Avg, 8) => Op::PAvgB,
                (Avg, _) => Op::PAvgW,
                (Pack { kind: PackedPackKind::SignedByte }, _) => Op::PPackSSWB,
                (Pack { kind: PackedPackKind::SignedWord }, _) => Op::PPackSSDW,
                (
                    Pack {
                        kind: PackedPackKind::UnsignedByte,
                    },
                    _,
                ) => Op::PPackUSWB,
                (
                    Pack {
                        kind: PackedPackKind::UnsignedWord,
                    },
                    _,
                ) => Op::PPackUSWD,
                (MulDq, _) => Op::PMulDq,
                (MulHi { signed: true }, _) => Op::PMulHW,
                (MulHi { signed: false }, _) => Op::PMulHUW,
                (Madd, _) => Op::PMaddWD,
                (Sad, _) => Op::PSadBW,
                (Unpck { high: true }, 8) => Op::PUnpckHBW,
                (Unpck { high: false }, 8) => Op::PUnpckLBW,
                (Unpck { high: true }, 16) => Op::PUnpckHWD,
                (Unpck { high: false }, 16) => Op::PUnpckLWD,
                (Unpck { high: true }, 32) => Op::PUnpckHDQ,
                (Unpck { high: false }, 32) => Op::PUnpckLDQ,
                (Unpck { high: true }, _) => Op::PUnpckHQDQ,
                (Unpck { high: false }, _) => Op::PUnpckLQDQ,
                _ => unreachable!("packed operation {op:?} at {bits} bits"),
            };
            emit2(sel, mop, dst, av, bv);
        }
    }
    store_vec_result(sel, slot, dst);
}

/// One SSE4.1 instruction over 128-bit vectors: destructive
/// two-operand forms, the immediate forms, the unary
/// extend/minpos forms, and `ptest` read back through `setcc`.
/// The blend-variable mask operand is pinned to `xmm0` by its
/// operand spec.
/// Store-back for `sse41_op`: vector results move 16 bytes to the
/// slot; the scalar flag results (`ptest`, `pcmpstr` flag forms)
/// store one byte.
fn store_sse41_result(sel: &mut FuncSel, slot: Option<u32>, scalar: bool, dst: VReg) {
    if scalar {
        store_result(sel, slot, dst, Width::W8);
    } else {
        store_vec_result(sel, slot, dst);
    }
}

fn sse41_op(sel: &mut FuncSel, mir: &Function, inst: Inst, op: Sse41Op, lhs: Value, rhs: Option<Value>, aux: Option<Value>, imm: u32) {
    use Sse41Op::*;
    let scalar_result = matches!(op, TestZ | TestC | TestNzC) || matches!(op, PcmpStr { m_form: false, flag, .. } if flag != 0);
    let (dst, slot) = if scalar_result { result_dest(sel, mir, inst) } else { vec_dest(sel, mir, inst) };
    let av = vec_reg(sel, mir, lhs);
    match op {
        TestZ | TestC | TestNzC => {
            let bv = vec_reg(sel, mir, rhs.expect("ptest rhs"));
            // Hardware CF is `(~reg & rm) == 0` with lhs in the reg
            // field: testc reads CF directly, testnzc reads !CF.
            sel.emit(MInst::new(op_id(Op::PTest), VW, smallvec::smallvec![Operand::Reg(Reg::V(av)), Operand::Reg(Reg::V(bv))]));
            let mut byte = sel.alloc_vreg();
            if matches!(op, TestNzC) {
                // !ZF && !CF.
                let cf_byte = sel.alloc_vreg();
                sel.emit(MInst::new(
                    op_id(Op::Setcc),
                    Width::W8,
                    smallvec::smallvec![Operand::Reg(Reg::V(cf_byte)), Operand::Imm(0x3)],
                ));
                sel.emit(MInst::new(op_id(Op::Setcc), Width::W8, smallvec::smallvec![Operand::Reg(Reg::V(byte)), Operand::Imm(0x5)]));
                let both = sel.alloc_vreg();
                sel.emit(MInst::new(
                    op_id(Op::AndRR),
                    Width::W8,
                    smallvec::smallvec![Operand::Reg(Reg::V(both)), Operand::Reg(Reg::V(byte)), Operand::Reg(Reg::V(cf_byte))],
                ));
                byte = both;
            } else {
                // ZF for testz, CF for testc.
                let cc = if matches!(op, TestZ) { 0x4 } else { 0x2 };
                sel.emit(MInst::new(op_id(Op::Setcc), Width::W8, smallvec::smallvec![Operand::Reg(Reg::V(byte)), Operand::Imm(cc)]));
            }
            sel.emit(MInst::new(
                op_id(Op::Movzx8),
                Width::W32,
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(byte))],
            ));
            store_sse41_result(sel, slot, scalar_result, dst);
            return;
        }
        RoundPs | RoundPd => {
            let mop = if matches!(op, RoundPs) { Op::RoundPS } else { Op::RoundPD };
            emit_imm_op(sel, mop, dst, av, i64::from(imm));
            store_sse41_result(sel, slot, scalar_result, dst);
            return;
        }
        RoundSs | RoundSd => {
            let bv = vec_reg(sel, mir, rhs.expect("roundss rhs"));
            let mop = if matches!(op, RoundSs) { Op::RoundSS } else { Op::RoundSD };
            sel.emit(MInst::new(
                op_id(mop),
                VW,
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(av)), Operand::Reg(Reg::V(bv)), Operand::Imm(i64::from(imm))],
            ));
            store_sse41_result(sel, slot, scalar_result, dst);
            return;
        }
        MinPosU16 => {
            sel.emit(MInst::new(
                op_id(Op::PhMinPosUW),
                VW,
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(av))],
            ));
            store_sse41_result(sel, slot, scalar_result, dst);
            return;
        }
        PmovExt { signed, src_bits, dst_bits } => {
            let mop = match (signed, src_bits, dst_bits) {
                (true, 8, 16) => Op::PmovSXBW,
                (true, 8, 32) => Op::PmovSXBD,
                (true, 8, 64) => Op::PmovSXBQ,
                (true, 16, 32) => Op::PmovSXWD,
                (true, 16, 64) => Op::PmovSXWQ,
                (true, 32, 64) => Op::PmovSXDQ,
                (false, 8, 16) => Op::PmovZXBW,
                (false, 8, 32) => Op::PmovZXBD,
                (false, 8, 64) => Op::PmovZXBQ,
                (false, 16, 32) => Op::PmovZXWD,
                (false, 16, 64) => Op::PmovZXWQ,
                (false, 32, 64) => Op::PmovZXDQ,
                _ => unreachable!("pmovext {signed} {src_bits}->{dst_bits}"),
            };
            sel.emit(MInst::new(op_id(mop), VW, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(av))]));
            store_sse41_result(sel, slot, scalar_result, dst);
            return;
        }
        AesEnc | AesDec | AesEncLast | AesDecLast => {
            let bv = vec_reg(sel, mir, rhs.expect("aes rhs"));
            let mop = match op {
                AesEnc => Op::AesEnc,
                AesDec => Op::AesDec,
                AesEncLast => Op::AesEncLast,
                _ => Op::AesDecLast,
            };
            emit2(sel, mop, dst, av, bv);
            store_sse41_result(sel, slot, scalar_result, dst);
            return;
        }
        AesImc => {
            sel.emit(MInst::new(op_id(Op::AesImc), VW, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(av))]));
            store_sse41_result(sel, slot, scalar_result, dst);
            return;
        }
        AesKeyGenAssist => {
            emit_imm_op(sel, Op::AesKeyGenAssist, dst, av, i64::from(imm));
            store_sse41_result(sel, slot, scalar_result, dst);
            return;
        }
        PcmpStr { estr, m_form, flag } => {
            let bv = vec_reg(sel, mir, rhs.expect("pcmpstr rhs"));
            // Explicit lengths ride in RAX/RDX (pinned by the
            // operand specs); spill the packed pair to read them.
            let lens: Option<(VReg, VReg)> = if estr {
                let auxv = vec_reg(sel, mir, aux.expect("pcmpestr lengths"));
                let slot = spill_vec(sel, auxv);
                let la = load_lane(sel, &Ty::int(64), slot, 0);
                let lb = load_lane(sel, &Ty::int(64), slot, 8);
                Some((la, lb))
            } else {
                None
            };
            let mut ops: smallvec::SmallVec<[Operand; 6]> = smallvec::smallvec![Operand::Reg(Reg::V(av)), Operand::Reg(Reg::V(bv))];
            if let Some((la, lb)) = lens {
                ops.push(Operand::Reg(Reg::V(la)));
                ops.push(Operand::Reg(Reg::V(lb)));
            }
            ops.push(Operand::Imm(i64::from(imm)));
            if m_form {
                let mop = if estr { Op::PcmpEstrM } else { Op::PcmpIstrM };
                let mut all = smallvec::smallvec![Operand::Reg(Reg::V(dst))];
                all.extend(ops);
                sel.emit(MInst::new(op_id(mop), VW, all));
                store_sse41_result(sel, slot, scalar_result, dst);
                return;
            }
            let mop = if estr { Op::PcmpEstrI } else { Op::PcmpIstrI };
            if flag == 0 {
                let mut all = smallvec::smallvec![Operand::Reg(Reg::V(dst))];
                all.extend(ops);
                sel.emit(MInst::new(op_id(mop), VW, all));
                store_sse41_result(sel, slot, scalar_result, dst);
                return;
            }
            // Flag spellings: run the instruction into a scratch
            // ECX (pinned by the spec), then read the flags.
            let scratch = sel.alloc_vreg();
            let mut all = smallvec::smallvec![Operand::Reg(Reg::V(scratch))];
            all.extend(ops);
            sel.emit(MInst::new(op_id(mop), VW, all));
            let mut byte = sel.alloc_vreg();
            let setcc = |sel: &mut FuncSel, dst_v: VReg, cc: i64| {
                sel.emit(MInst::new(op_id(Op::Setcc), Width::W8, smallvec::smallvec![Operand::Reg(Reg::V(dst_v)), Operand::Imm(cc)]));
            };
            match flag {
                1 => {
                    // Neither CF nor ZF.
                    let cf_byte = sel.alloc_vreg();
                    setcc(sel, cf_byte, 0x3);
                    setcc(sel, byte, 0x5);
                    let both = sel.alloc_vreg();
                    sel.emit(MInst::new(
                        op_id(Op::AndRR),
                        Width::W8,
                        smallvec::smallvec![Operand::Reg(Reg::V(both)), Operand::Reg(Reg::V(byte)), Operand::Reg(Reg::V(cf_byte))],
                    ));
                    byte = both;
                }
                2 => setcc(sel, byte, 0x2),
                3 => setcc(sel, byte, 0x0),
                4 => setcc(sel, byte, 0x8),
                _ => setcc(sel, byte, 0x4),
            }
            sel.emit(MInst::new(
                op_id(Op::Movzx8),
                Width::W32,
                smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(byte))],
            ));
            store_sse41_result(sel, slot, scalar_result, dst);
            return;
        }
        _ => {}
    }
    let bv = vec_reg(sel, mir, rhs.expect("sse41 rhs"));
    if op.takes_aux() {
        let mv = vec_reg(sel, mir, aux.expect("blendv mask"));
        let mop = match op {
            BlendVarB => Op::PBlendVB,
            BlendVarPs => Op::BlendVPS,
            _ => Op::BlendVPD,
        };
        sel.emit(MInst::new(
            op_id(mop),
            VW,
            smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(av)), Operand::Reg(Reg::V(bv)), Operand::Reg(Reg::V(mv))],
        ));
        store_sse41_result(sel, slot, scalar_result, dst);
        return;
    }
    let mop = match op {
        BlendImmW => Op::PBlendW,
        BlendImmPs => Op::BlendPS,
        BlendImmPd => Op::BlendPD,
        DpPs => Op::DpPS,
        DpPd => Op::DpPD,
        InsertPs => Op::InsertPS,
        MpsAdBw => Op::MpsAdBW,
        _ => unreachable!("sse41 operation {op:?}"),
    };
    sel.emit(MInst::new(
        op_id(mop),
        VW,
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(av)), Operand::Reg(Reg::V(bv)), Operand::Imm(i64::from(imm))],
    ));
    store_sse41_result(sel, slot, scalar_result, dst);
}

fn splat(sel: &mut FuncSel, mir: &Function, inst: Inst, src: Value) {
    let (dst, slot) = vec_dest(sel, mir, inst);
    let (elem, _) = result_vector_ty(&mir.values[mir.insts[inst].result.expect("splat has a result")].ty).expect("splat result vector");
    let src_v = sel.value_vreg(mir, src);
    match elem {
        Ty::Float(k) if *k == FloatKind::F32 => {
            emit_imm_op(sel, Op::PShufD, dst, src_v, 0);
        }
        Ty::Float(_) => {
            let tmp = alloc_vec(sel);
            move_vec(sel, tmp, src_v);
            emit2(sel, Op::PUnpckLQDQ, dst, tmp, tmp);
        }
        Ty::Int { bits } => match *bits {
            64 => {
                let tmp = alloc_vec(sel);
                sel.emit(MInst::new(
                    op_id(Op::MovqG2X),
                    Width::W64,
                    smallvec::smallvec![Operand::Reg(Reg::V(tmp)), Operand::Reg(Reg::V(src_v))],
                ));
                emit2(sel, Op::PUnpckLQDQ, dst, tmp, tmp);
            }
            _ => {
                // movd gives lane 0 (and zeros); interleave it upward to
                // fill the register, then broadcast the dword.
                let mut cur = alloc_vec(sel);
                sel.emit(MInst::new(
                    op_id(Op::MovqG2X),
                    Width::W32,
                    smallvec::smallvec![Operand::Reg(Reg::V(cur)), Operand::Reg(Reg::V(src_v))],
                ));
                let steps: &[Op] = match bits {
                    8 => &[Op::PUnpckLBW, Op::PUnpckLWD, Op::PUnpckLDQ],
                    16 => &[Op::PUnpckLWD, Op::PUnpckLDQ],
                    _ => &[],
                };
                for op in steps {
                    let next = alloc_vec(sel);
                    emit2(sel, *op, next, cur, cur);
                    cur = next;
                }
                emit_imm_op(sel, Op::PShufD, dst, cur, 0);
            }
        },
        other => panic!("glcc native backend: splat of {other:?}"),
    }
    store_vec_result(sel, slot, dst);
}

/// Vector `SItoF`: convert each lane with the scalar cvt and pack
/// the scalar results. SSE2 has no 64-bit-lane convert; the scalar
/// sequence covers every shape the vectorizer produces. Lanes are
/// reached by byte-shifting a copy (no stack spill).
fn sitof_vec(sel: &mut FuncSel, mir: &Function, inst: Inst, src: Value) {
    let (selem, slanes) = vector_ty(&mir.values[src].ty).expect("sitof vector operand");
    let result = mir.insts[inst].result.expect("sitof result");
    let (delem, _) = result_vector_ty(&mir.values[result].ty).expect("sitof result type");
    let (dst, slot) = vec_dest(sel, mir, inst);
    let sv = vec_reg(sel, mir, src);
    let to_f64 = is_f64(delem);
    let bits = int_bits(selem).expect("sitof source lanes are integers");
    let lane_bytes = lane_bytes(selem);
    let mut lane_vals: Vec<VReg> = Vec::new();
    for lane in 0..slanes {
        let shifted = if lane == 0 {
            sv
        } else {
            let t = alloc_vec(sel);
            move_vec(sel, t, sv);
            emit_imm_op(sel, Op::PSrlDQ, t, t, lane as i64 * lane_bytes);
            t
        };
        let g = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::MovqX2G),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(g)), Operand::Reg(Reg::V(shifted))],
        ));
        let f = alloc_vec(sel);
        let op = if to_f64 { Op::CvtSi2sd } else { Op::CvtSi2ss };
        let w = if bits <= 32 { Width::W32 } else { Width::W64 };
        sel.emit(MInst::new(op_id(op), w, smallvec::smallvec![Operand::Reg(Reg::V(f)), Operand::Reg(Reg::V(g))]));
        lane_vals.push(f);
    }
    match slanes {
        1 => move_vec(sel, dst, lane_vals[0]),
        2 => emit2(sel, Op::PUnpckLQDQ, dst, lane_vals[0], lane_vals[1]),
        4 => {
            let t01 = alloc_vec(sel);
            emit2(sel, Op::PUnpckLDQ, t01, lane_vals[0], lane_vals[1]);
            let t23 = alloc_vec(sel);
            emit2(sel, Op::PUnpckLDQ, t23, lane_vals[2], lane_vals[3]);
            emit2(sel, Op::PUnpckLQDQ, dst, t01, t23);
        }
        _ => panic!("glcc native backend: vector sitof with {slanes} lanes in function {}", mir.name),
    }
    store_vec_result(sel, slot, dst);
}

/// Vector `Sext`/`Zext`: extend each lane scalar-wise and pack.
/// Loads already zero-extend narrow lanes, so only signed
/// extension needs an explicit movsx.
fn widen_vec(sel: &mut FuncSel, mir: &Function, inst: Inst, src: Value, signed: bool) {
    let (selem, slanes) = vector_ty(&mir.values[src].ty).expect("widen vector operand");
    let result = mir.insts[inst].result.expect("widen result");
    let (delem, _) = result_vector_ty(&mir.values[result].ty).expect("widen result type");
    let (dst, slot) = vec_dest(sel, mir, inst);
    let sv = vec_reg(sel, mir, src);
    // Packed widening when the source lanes exactly fill the
    // pmovsx/zx input: one instruction instead of a scalar unpack.
    let pmov = match (signed, int_bits(selem).expect("widen source lanes are integers"), int_bits(delem).expect("widen dest lanes are integers"), slanes) {
        (true, 8, 16, 8) => Some(Op::PmovSXBW),
        (true, 8, 32, 4) => Some(Op::PmovSXBD),
        (true, 8, 64, 2) => Some(Op::PmovSXBQ),
        (true, 16, 32, 4) => Some(Op::PmovSXWD),
        (true, 16, 64, 2) => Some(Op::PmovSXWQ),
        (true, 32, 64, 2) => Some(Op::PmovSXDQ),
        (false, 8, 16, 8) => Some(Op::PmovZXBW),
        (false, 8, 32, 4) => Some(Op::PmovZXBD),
        (false, 8, 64, 2) => Some(Op::PmovZXBQ),
        (false, 16, 32, 4) => Some(Op::PmovZXWD),
        (false, 16, 64, 2) => Some(Op::PmovZXWQ),
        (false, 32, 64, 2) => Some(Op::PmovZXDQ),
        _ => None,
    };
    if let Some(mop) = pmov {
        sel.emit(MInst::new(op_id(mop), VW, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(sv))]));
        store_vec_result(sel, slot, dst);
        return;
    }
    let spill = spill_vec(sel, sv);
    let sbits = int_bits(selem).expect("widen source lanes are integers");
    let dbits = int_bits(delem).expect("widen dest lanes are integers");
    let mut lane_vals: Vec<VReg> = Vec::new();
    for lane in 0..slanes {
        let g = load_lane(sel, selem, spill, lane as i64 * lane_bytes(selem));
        let g = if signed && sbits < 64 {
            let gx = sel.alloc_vreg();
            let op = match sbits {
                0..=8 => Op::Movsx8,
                9..=16 => Op::Movsx16,
                _ => Op::Movsxd,
            };
            let w = if dbits <= 32 { Width::W32 } else { Width::W64 };
            sel.emit(MInst::new(op_id(op), w, smallvec::smallvec![Operand::Reg(Reg::V(gx)), Operand::Reg(Reg::V(g))]));
            gx
        } else {
            g
        };
        let f = alloc_vec(sel);
        sel.emit(MInst::new(
            op_id(Op::MovqG2X),
            if dbits <= 32 { Width::W32 } else { Width::W64 },
            smallvec::smallvec![Operand::Reg(Reg::V(f)), Operand::Reg(Reg::V(g))],
        ));
        lane_vals.push(f);
    }
    match slanes {
        1 => move_vec(sel, dst, lane_vals[0]),
        2 => emit2(sel, Op::PUnpckLQDQ, dst, lane_vals[0], lane_vals[1]),
        4 => {
            let t01 = alloc_vec(sel);
            emit2(sel, Op::PUnpckLDQ, t01, lane_vals[0], lane_vals[1]);
            let t23 = alloc_vec(sel);
            emit2(sel, Op::PUnpckLDQ, t23, lane_vals[2], lane_vals[3]);
            emit2(sel, Op::PUnpckLQDQ, dst, t01, t23);
        }
        _ => panic!("glcc native backend: vector widen with {slanes} lanes in function {}", mir.name),
    }
    store_vec_result(sel, slot, dst);
}

fn extract_lane(sel: &mut FuncSel, mir: &Function, inst: Inst, vec: Value, lane: u8) {
    let (elem, _) = vector_ty(&mir.values[vec].ty).expect("extractlane vector operand");
    let src = vec_reg(sel, mir, vec);
    let is_float_lane = is_float(elem);
    let (dst, dst_slot) = if is_float_lane { vec_dest(sel, mir, inst) } else { result_dest(sel, mir, inst) };
    let slot = spill_vec(sel, src);
    let tmp = load_lane(sel, elem, slot, lane as i64 * lane_bytes(elem));
    if is_float_lane {
        move_vec(sel, dst, tmp);
        if let Some(slot) = dst_slot {
            let (op, width) = if is_f64(elem) { (Op::MovsdS, Width::W64) } else { (Op::MovssS, Width::W32) };
            sel.emit(MInst::new(op_id(op), width, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(slot_mem(slot, 0))]));
        }
    } else {
        let width = crate::sel::value_width(&mir.values[mir.insts[inst].result.unwrap()].ty);
        sel.emit(MInst::new(
            op_id(Op::MovRR),
            width,
            smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(tmp))],
        ));
        store_result(sel, dst_slot, dst, width);
    }
}

/// Constant scalar a vector value broadcasts, if it is a `Splat`.
fn splat_const(mir: &Function, v: Value) -> Option<i64> {
    let Def::Inst(inst) = mir.values[v].def else { return None };
    let InstKind::Splat(src) = mir.insts[inst].kind else { return None };
    match &mir.values[src].def {
        Def::Const(Const::Int { value, .. }) => i64::try_from(*value).ok(),
        _ => None,
    }
}

/// Whether every lane of `v` broadcasts one scalar (`Splat`).
fn is_splat(mir: &Function, v: Value) -> bool {
    matches!(mir.values[v].def, Def::Inst(inst) if matches!(mir.insts[inst].kind, InstKind::Splat(_)))
}

fn shift(sel: &mut FuncSel, mir: &Function, inst: Inst, a: Value, b: Value) {
    let (elem, _) = vector_ty(&mir.values[a].ty).expect("shift vector operand");
    let bits = int_bits(elem).expect("integer vector shift");
    let av = vec_reg(sel, mir, a);
    // A register shift count must be uniform across lanes for the packed
    // form; a non-splat count (and byte lanes, which have no SSE2 shift)
    // go lane by lane.
    if bits == 8 || !is_splat(mir, b) {
        scalar_shift(sel, mir, inst, a, b);
        return;
    }
    let (imm_op, var_op) = match (&mir.insts[inst].kind, bits) {
        (InstKind::Shl(..), 16) => (Op::PSllWImm, Op::PSllW),
        (InstKind::Shl(..), 32) => (Op::PSllDImm, Op::PSllD),
        (InstKind::Shl(..), _) => (Op::PSllQImm, Op::PSllQ),
        (InstKind::LShr(..), 16) => (Op::PSrlWImm, Op::PSrlW),
        (InstKind::LShr(..), 32) => (Op::PSrlDImm, Op::PSrlD),
        (InstKind::LShr(..), _) => (Op::PSrlQImm, Op::PSrlQ),
        (InstKind::AShr(..), 16) => (Op::PSraWImm, Op::PSraW),
        (InstKind::AShr(..), 32) => (Op::PSraDImm, Op::PSraD),
        (_, _) => (Op::PSraQImm, Op::PSraQ),
    };
    let (dst, slot) = vec_dest(sel, mir, inst);
    if let Some(count) = splat_const(mir, b) {
        emit_imm_op(sel, imm_op, dst, av, count);
    } else {
        let bv = vec_reg(sel, mir, b);
        emit2(sel, var_op, dst, av, bv);
    }
    store_vec_result(sel, slot, dst);
}

/// Apply the shift count lane by lane through a stack image.
fn scalar_shift(sel: &mut FuncSel, mir: &Function, inst: Inst, a: Value, b: Value) {
    let (elem, lanes) = vector_ty(&mir.values[a].ty).expect("shift vector operand");
    let bits = int_bits(elem).expect("integer vector shift");
    let (dst, slot) = vec_dest(sel, mir, inst);
    let av = vec_reg(sel, mir, a);
    let a_slot = spill_vec(sel, av);
    let b_scalar = match mir.values[b].def {
        Def::Inst(si) => match mir.insts[si].kind {
            InstKind::Splat(src) => Some(sel.value_vreg(mir, src)),
            _ => None,
        },
        _ => None,
    };
    let b_slot = if b_scalar.is_none() {
        let bv = vec_reg(sel, mir, b);
        Some(spill_vec(sel, bv))
    } else {
        None
    };
    // Left-shifting a lane only moves bits upward within the 32- or
    // 64-bit register, so garbage above the lane width cannot reach the
    // stored low bits.
    let width = if bits == 64 { Width::W64 } else { Width::W32 };
    let out = sel.slot(16, 16);
    for i in 0..lanes {
        let off = i as i64 * lane_bytes(elem);
        let src = load_lane(sel, elem, a_slot, off);
        let count = b_scalar.unwrap_or_else(|| {
            let slot = b_slot.expect("non-splat shift count spilled");
            load_lane(sel, elem, slot, off)
        });
        let shifted = sel.alloc_vreg();
        let cl_op = match &mir.insts[inst].kind {
            InstKind::LShr(..) => Op::ShrCl,
            InstKind::AShr(..) => Op::SarCl,
            _ => Op::ShlCl,
        };
        sel.emit(MInst::new(
            op_id(cl_op),
            width,
            smallvec::smallvec![Operand::Reg(Reg::V(shifted)), Operand::Reg(Reg::V(src)), Operand::Reg(Reg::V(count)),],
        ));
        store_lane(sel, elem, out, off, shifted);
    }
    load_vec(sel, dst, out, 0);
    store_vec_result(sel, slot, dst);
}

fn multiply(sel: &mut FuncSel, mir: &Function, inst: Inst, a: Value, b: Value) {
    let (elem, _) = vector_ty(&mir.values[a].ty).expect("multiply vector operand");
    if is_float(elem) {
        float_binop(sel, mir, inst, Elem::FMul, a, b);
        return;
    }
    let bits = int_bits(elem).expect("integer vector multiply");
    let av = vec_reg(sel, mir, a);
    let bv = vec_reg(sel, mir, b);
    match bits {
        16 => {
            let (dst, slot) = vec_dest(sel, mir, inst);
            emit2(sel, Op::PMulLW, dst, av, bv);
            store_vec_result(sel, slot, dst);
        }
        // pmuludq multiplies the low 32 bits of each 64-bit lane, so
        // even and odd dwords are handled separately and re-interleaved.
        32 => {
            let a_swap = alloc_vec(sel);
            let b_swap = alloc_vec(sel);
            let even = alloc_vec(sel);
            let odd = alloc_vec(sel);
            let even_lo = alloc_vec(sel);
            let odd_lo = alloc_vec(sel);
            emit_imm_op(sel, Op::PShufD, a_swap, av, 0xB1);
            emit_imm_op(sel, Op::PShufD, b_swap, bv, 0xB1);
            emit2(sel, Op::PMulUDQ, even, av, bv);
            emit2(sel, Op::PMulUDQ, odd, a_swap, b_swap);
            emit_imm_op(sel, Op::PShufD, even_lo, even, 0x08);
            emit_imm_op(sel, Op::PShufD, odd_lo, odd, 0x08);
            let (dst, slot) = vec_dest(sel, mir, inst);
            emit2(sel, Op::PUnpckLDQ, dst, even_lo, odd_lo);
            store_vec_result(sel, slot, dst);
        }
        _ => scalar_multiply(sel, mir, inst, elem, lanes_of(mir, a), a, b),
    }
}

fn lanes_of(mir: &Function, v: Value) -> u32 {
    vector_ty(&mir.values[v].ty).expect("vector").1
}

fn scalar_multiply(sel: &mut FuncSel, mir: &Function, inst: Inst, elem: &Ty, lanes: u32, a: Value, b: Value) {
    let av = vec_reg(sel, mir, a);
    let bv = vec_reg(sel, mir, b);
    let a_slot = spill_vec(sel, av);
    let b_slot = spill_vec(sel, bv);
    let out = sel.slot(16, 16);
    let bits = int_bits(elem).unwrap_or(32);
    for i in 0..lanes {
        let off = i as i64 * lane_bytes(elem);
        let mut x = load_lane(sel, elem, a_slot, off);
        let mut y = load_lane(sel, elem, b_slot, off);
        if bits < 32 {
            // The low half of the product depends only on the low lane
            // bits, so widening the operands and keeping the low byte
            // or word is exact.
            let (xw, yw) = (sel.alloc_vreg(), sel.alloc_vreg());
            let (op_x, op_y) = if bits == 8 { (Op::Movzx8, Op::Movzx8) } else { (Op::Movzx16, Op::Movzx16) };
            sel.emit(MInst::new(op_id(op_x), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(xw)), Operand::Reg(Reg::V(x))]));
            sel.emit(MInst::new(op_id(op_y), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(yw)), Operand::Reg(Reg::V(y))]));
            x = xw;
            y = yw;
        }
        let width = if bits <= 32 { Width::W32 } else { Width::W64 };
        let product = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::ImulRR),
            width,
            smallvec::smallvec![Operand::Reg(Reg::V(product)), Operand::Reg(Reg::V(x)), Operand::Reg(Reg::V(y))],
        ));
        store_lane(sel, elem, out, off, product);
    }
    let (dst, slot) = vec_dest(sel, mir, inst);
    load_vec(sel, dst, out, 0);
    store_vec_result(sel, slot, dst);
}

/// Materialize an all-ones vector by comparing a copy of `seed` with
/// itself.
fn all_ones(sel: &mut FuncSel, seed: VReg) -> VReg {
    let tmp = alloc_vec(sel);
    move_vec(sel, tmp, seed);
    let ones = alloc_vec(sel);
    emit2(sel, Op::PCmpEqD, ones, tmp, tmp);
    ones
}

fn emit_cmp_packed(sel: &mut FuncSel, op: Op, dst: VReg, a: VReg, b: VReg, imm: i64) {
    sel.emit(MInst::new(
        op_id(op),
        VW,
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(a)), Operand::Reg(Reg::V(b)), Operand::Imm(imm),],
    ));
}

/// Integer vector compare: a lane mask of 0/-1. x86-64 has no packed
/// 8- or 64-bit compare pair we can use uniformly, so this walks the
/// lanes through a stack image and reuses the scalar condition codes.
fn int_icmp(sel: &mut FuncSel, mir: &Function, inst: Inst, pred: glcc_mir::IcmpPred, lhs: Value, rhs: Value) {
    use glcc_mir::IcmpPred;
    let (elem, lanes) = vector_ty(&mir.values[lhs].ty).expect("icmp vector operand");
    let bits = int_bits(elem).expect("integer vector compare");
    let signed = matches!(pred, IcmpPred::Slt | IcmpPred::Sle | IcmpPred::Sgt | IcmpPred::Sge);
    let cc = super::cond::icc(pred) as i64;
    let av = vec_reg(sel, mir, lhs);
    let bv = vec_reg(sel, mir, rhs);
    // Packed compares for sub-64-bit lanes: one instruction per
    // compare (unsigned orderings keep the scalar path below).
    if bits < 64 {
        let (eq_op, gt_op) = match bits {
            8 => (Op::PCmpEqB, Op::PCmpGtB),
            16 => (Op::PCmpEqW, Op::PCmpGtW),
            _ => (Op::PCmpEqD, Op::PCmpGtD),
        };
        let (dst, slot) = vec_dest(sel, mir, inst);
        // Ge/Le are gt-or-eq (2 insns) and Ne is gt either way
        // (3 insns), all cheaper than complementing a mask with a
        // materialized all-ones vector.
        match pred {
            IcmpPred::Eq => emit2(sel, eq_op, dst, av, bv),
            IcmpPred::Ne => {
                let t = alloc_vec(sel);
                emit2(sel, gt_op, t, av, bv);
                let u = alloc_vec(sel);
                emit2(sel, gt_op, u, bv, av);
                emit2(sel, Op::POr, dst, t, u);
            }
            IcmpPred::Sgt => emit2(sel, gt_op, dst, av, bv),
            IcmpPred::Slt => emit2(sel, gt_op, dst, bv, av),
            IcmpPred::Sge | IcmpPred::Sle => {
                let t = alloc_vec(sel);
                if pred == IcmpPred::Sge {
                    emit2(sel, gt_op, t, av, bv);
                } else {
                    emit2(sel, gt_op, t, bv, av);
                }
                let e = alloc_vec(sel);
                emit2(sel, eq_op, e, av, bv);
                emit2(sel, Op::POr, dst, t, e);
            }
            _ => {}
        }
        if matches!(pred, IcmpPred::Eq | IcmpPred::Ne | IcmpPred::Sgt | IcmpPred::Slt | IcmpPred::Sge | IcmpPred::Sle) {
            store_vec_result(sel, slot, dst);
            return;
        }
    }
    let a_slot = spill_vec(sel, av);
    let b_slot = spill_vec(sel, bv);
    let out = sel.slot(16, 16);
    let cmp_width = if bits == 64 { Width::W64 } else { Width::W32 };
    for i in 0..lanes {
        let off = i as i64 * lane_bytes(elem);
        let mut x = load_lane(sel, elem, a_slot, off);
        let mut y = load_lane(sel, elem, b_slot, off);
        if bits < 32 {
            let (xw, yw) = (sel.alloc_vreg(), sel.alloc_vreg());
            let op = match (signed, bits) {
                (true, 8) => Op::Movsx8,
                (true, _) => Op::Movsx16,
                (false, 8) => Op::Movzx8,
                (false, _) => Op::Movzx16,
            };
            sel.emit(MInst::new(op_id(op), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(xw)), Operand::Reg(Reg::V(x))]));
            sel.emit(MInst::new(op_id(op), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(yw)), Operand::Reg(Reg::V(y))]));
            x = xw;
            y = yw;
        }
        sel.emit(MInst::new(
            op_id(Op::CmpRR),
            cmp_width,
            smallvec::smallvec![Operand::Reg(Reg::V(x)), Operand::Reg(Reg::V(y))],
        ));
        let byte = sel.alloc_vreg();
        sel.emit(MInst::new(op_id(Op::Setcc), Width::W8, smallvec::smallvec![Operand::Reg(Reg::V(byte)), Operand::Imm(cc)]));
        let wide = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::Movzx8),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(wide)), Operand::Reg(Reg::V(byte))],
        ));
        let mask = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::Neg),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(mask)), Operand::Reg(Reg::V(wide))],
        ));
        store_lane(sel, elem, out, off, mask);
    }
    let (dst, slot) = vec_dest(sel, mir, inst);
    load_vec(sel, dst, out, 0);
    store_vec_result(sel, slot, dst);
}

/// Float vector compare: `cmpps`/`cmppd` with a predicate immediate.
/// Swapping the operands turns `>`/`>=` into the ordered `<`/`<=`
/// forms (there is no ordered greater predicate).
fn float_cmp(sel: &mut FuncSel, mir: &Function, inst: Inst, pred: glcc_mir::FcmpPred, lhs: Value, rhs: Value) {
    use glcc_mir::FcmpPred;
    let (elem, _) = vector_ty(&mir.values[lhs].ty).expect("fcmp vector operand");
    let double = is_f64(elem);
    let (imm, swapped) = match pred {
        FcmpPred::Eq => (0, false),
        FcmpPred::Lt => (1, false),
        FcmpPred::Le => (2, false),
        FcmpPred::Uno => (3, false),
        FcmpPred::Ne => (4, false),
        FcmpPred::Gt => (1, true),
        FcmpPred::Ge => (2, true),
        FcmpPred::Ord => (7, false),
    };
    let (a, b) = if swapped { (rhs, lhs) } else { (lhs, rhs) };
    let op = if double { Op::CmpPD } else { Op::CmpPS };
    let av = vec_reg(sel, mir, a);
    let bv = vec_reg(sel, mir, b);
    let (dst, slot) = vec_dest(sel, mir, inst);
    emit_cmp_packed(sel, op, dst, av, bv, imm);
    store_vec_result(sel, slot, dst);
}

/// Float vector negation flips the sign bit of every lane.
fn float_neg(sel: &mut FuncSel, mir: &Function, inst: Inst, v: Value) {
    let (elem, _) = vector_ty(&mir.values[v].ty).expect("fneg vector operand");
    let src = vec_reg(sel, mir, v);
    let ones = all_ones(sel, src);
    let sign = alloc_vec(sel);
    let (op, shift) = if is_f64(elem) { (Op::PSllQImm, 63) } else { (Op::PSllDImm, 31) };
    emit_imm_op(sel, op, sign, ones, shift);
    let (dst, slot) = vec_dest(sel, mir, inst);
    emit2(sel, Op::PXor, dst, src, sign);
    store_vec_result(sel, slot, dst);
}

fn shuffle(sel: &mut FuncSel, mir: &Function, inst: Inst, lhs: Value, rhs: Value, lanes: &[u8]) {
    let (elem, lhs_lanes) = vector_ty(&mir.values[lhs].ty).expect("shufflevector lhs");
    // Same-source i32 swizzle is one pshufd.
    if lhs == rhs
        && matches!(elem, Ty::Int { bits: 32 })
        && lhs_lanes == 4
        && !lanes.is_empty()
        && lanes.len() <= 4
        && lanes.iter().all(|&i| i < 4)
    {
        let (dst, slot) = vec_dest(sel, mir, inst);
        let src = vec_reg(sel, mir, lhs);
        let mut imm: i64 = 0;
        for i in 0..4 {
            let pick = if i < lanes.len() { lanes[i] as i64 } else { 0 };
            imm |= pick << (2 * i);
        }
        emit_imm_op(sel, Op::PShufD, dst, src, imm);
        store_vec_result(sel, slot, dst);
        return;
    }
    let rhs_lanes = vector_ty(&mir.values[rhs].ty).expect("shufflevector rhs").1;
    // Two-source i32 swizzle with even result lanes from the left
    // operand and odd lanes from the right: two pshufd plus a
    // punpckldq interleave.
    if matches!(elem, Ty::Int { bits: 32 })
        && lhs_lanes == 4
        && rhs_lanes == 4
        && lanes.len() == 4
        && lanes[0] < 4
        && lanes[2] < 4
        && lanes[1] >= 4
        && lanes[3] >= 4
    {
        let (dst, slot) = vec_dest(sel, mir, inst);
        let lv = vec_reg(sel, mir, lhs);
        let rv = vec_reg(sel, mir, rhs);
        let ev = alloc_vec(sel);
        emit_imm_op(sel, Op::PShufD, ev, lv, lanes[0] as i64 | (lanes[2] as i64) << 2);
        let od = alloc_vec(sel);
        emit_imm_op(sel, Op::PShufD, od, rv, (lanes[1] - 4) as i64 | ((lanes[3] - 4) as i64) << 2);
        emit2(sel, Op::PUnpckLDQ, dst, ev, od);
        store_vec_result(sel, slot, dst);
        return;
    }
    let (dst, slot) = vec_dest(sel, mir, inst);
    let lhs_v = vec_reg(sel, mir, lhs);
    let rhs_v = vec_reg(sel, mir, rhs);
    let lhs_slot = spill_vec(sel, lhs_v);
    let rhs_slot = spill_vec(sel, rhs_v);
    let out = sel.slot(16, 16);
    for (i, &index) in lanes.iter().enumerate() {
        let (slot, lane) = if u32::from(index) < lhs_lanes {
            (lhs_slot, index)
        } else {
            // LLVM puts indices past the inputs in the poison domain;
            // none of our producers emit them, so take lane 0 of the
            // rhs rather than fail on undefined IR.
            (rhs_slot, index.wrapping_sub(lhs_lanes as u8) % rhs_lanes as u8)
        };
        let value = load_lane(sel, elem, slot, i64::from(lane) * lane_bytes(elem));
        store_lane(sel, elem, out, i as i64 * lane_bytes(elem), value);
    }
    load_vec(sel, dst, out, 0);
    store_vec_result(sel, slot, dst);
}
