use glcc_mir::{Function, Inst, InstKind, Value};

use crate::machine::{MInst, MemOperand, Operand, PReg, Reg, SymOperand, SymTarget, VReg, Width};
use crate::sel::{FuncSel, is_f64, is_wide_float, result_dest, result_vreg, single_operand, single_value, store_result};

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

fn is_f80(mir: &Function, v: Value) -> bool {
    matches!(mir.values[v].ty, glcc_mir::Ty::Float(glcc_mir::FloatKind::F80))
}

/// A RIP-relative memory operand naming a float-pool entry.
fn pool_mem(name: &'static str) -> MemOperand {
    MemOperand {
        base: None,
        index: None,
        scale: 0,
        disp: 0,
        sym: Some(SymOperand {
            target: SymTarget::Named(name),
            reloc: crate::machine::RelocKind::PcRel32,
            addend: 0,
        }),
    }
}

fn slot_mem(slot: u32) -> MemOperand {
    MemOperand {
        base: Some(Reg::FI(slot)),
        index: None,
        scale: 0,
        disp: 0,
        sym: None,
    }
}

/// Spill a wide-float value into a fresh 16-byte frame slot, returning
/// the slot. F80/F128 have no immediate or register-only addressing, so
/// every pointer-taking helper call goes through one of these.
fn spill_wide(sel: &mut FuncSel, v: VReg) -> u32 {
    let slot = sel.slot(16, 16);
    sel.emit(MInst::new(
        op_id(Op::MovupsS),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(v)), Operand::Mem(slot_mem(slot))],
    ));
    slot
}

fn load_wide(sel: &mut FuncSel, dst: VReg, slot: u32) {
    sel.emit(MInst::new(
        op_id(Op::MovupsL),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(slot_mem(slot))],
    ));
}

fn slot_addr(sel: &mut FuncSel, slot: u32) -> VReg {
    let vr = sel.alloc_vreg();
    sel.emit(MInst::new(
        sel.isa.lea_op(),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(vr)), Operand::Mem(slot_mem(slot))],
    ));
    vr
}

/// Emit a runtime helper call. `result` pins the returned value to a
/// fixed register (a def before the target symbol); `args` ride the
/// call's `call_args` pins, which the allocator resolves as one
/// parallel move set immediately before the call.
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
    let mut call = MInst::new(op_id(Op::Call), Width::W64, ops);
    call.call_args = Some(pregs);
    sel.emit(call);
}

/// `void helper(out *, const in *)`-shaped F80 helper: the result is
/// written through a frame slot, so the destination vreg is filled with
/// a 16-byte load afterwards.
fn call_f80_out(sel: &mut FuncSel, name: &'static str, dst: VReg, inputs: &[VReg]) {
    let arg_regs = sel.isa.abi().arg_regs();
    let out = sel.slot(16, 16);
    let out_addr = slot_addr(sel, out);
    let mut args = vec![(out_addr, arg_regs[0])];
    for (i, v) in inputs.iter().enumerate() {
        let slot = spill_wide(sel, *v);
        let addr = slot_addr(sel, slot);
        args.push((addr, arg_regs[i + 1]));
    }
    call_helper(sel, name, None, &args);
    load_wide(sel, dst, out);
}

/// Negation. F80 takes the x87 helper; F128 flips the sign bit, which
/// lives in the high 64-bit half of its little-endian image.
pub(super) fn fneg(sel: &mut FuncSel, mir: &Function, inst: Inst) -> bool {
    let src_v = single_value(mir, inst);
    let dst = result_vreg(sel, mir, inst);
    let src = single_operand(sel, mir, inst);
    if is_f80(mir, src_v) {
        call_f80_out(sel, "__glccrt_f80_neg", dst, &[src]);
        return true;
    }
    if is_wide_float(&mir.values[src_v].ty) {
        let slot = spill_wide(sel, src);
        let hi = sel.alloc_vreg();
        sel.emit(MInst::new(
            op_id(Op::Load),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(hi)), Operand::Mem(MemOperand { disp: 8, ..slot_mem(slot) })],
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
            op_id(Op::XorRR),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(flipped)), Operand::Reg(Reg::V(hi)), Operand::Reg(Reg::V(sign))],
        ));
        sel.emit(MInst::new(
            op_id(Op::Store),
            Width::W64,
            smallvec::smallvec![Operand::Reg(Reg::V(flipped)), Operand::Mem(MemOperand { disp: 8, ..slot_mem(slot) })],
        ));
        load_wide(sel, dst, slot);
        return true;
    }
    let double = is_f64(mir, src_v);
    // One packed XOR against the pooled sign mask (which is always
    // present when the target has a float pool); the GPR bit-twiddle
    // below is the no-pool fallback.
    let (op, mask_bits) = if double { (Op::XorPD, 0x8000_0000_0000_0000u64) } else { (Op::XorPS, 0x8000_0000u64) };
    if let Some(name) = sel.float_pool.get(&(mask_bits, double)) {
        sel.emit(MInst::new(
            op_id(op),
            crate::machine::Width::W32,
            smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src)), Operand::Mem(pool_mem(name))],
        ));
        return true;
    }
    let bits: i64 = if double { 0x8000_0000_0000_0000u64 as i64 } else { 0x8000_0000u64 as i64 };
    let gpr = sel.alloc_vreg();
    sel.emit(MInst::new(
        sel.isa.const_move_op(bits),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(gpr)), Operand::Imm(bits)],
    ));
    let neg0 = sel.alloc_vreg_class(crate::machine::RegClass::Vec);
    sel.emit(MInst::new(
        op_id(Op::MovqG2X),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(neg0)), Operand::Reg(Reg::V(gpr))],
    ));
    let op = if double { Op::SubSD } else { Op::SubSS };
    sel.emit(MInst::new(
        op_id(op),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(neg0)), Operand::Reg(Reg::V(src))],
    ));
    true
}

/// `fabs` as one packed AND against the pooled abs mask. Called from
/// the bitcast hook when the lowering's integer chain matches
/// [`crate::sel::fabs_shape`]; the chain's definitions were marked
/// fused and are skipped.
pub(super) fn fabs(sel: &mut FuncSel, mir: &Function, inst: Inst) -> bool {
    let Some(shape) = crate::sel::fabs_shape(mir, inst) else { return false };
    let (op, mask_bits) = if shape.is_f64 { (Op::AndPD, 0x7FFF_FFFF_FFFF_FFFFu64) } else { (Op::AndPS, 0x7FFF_FFFFu64) };
    let Some(name) = sel.float_pool.get(&(mask_bits, shape.is_f64)).copied() else { return false };
    let dst = result_vreg(sel, mir, inst);
    let src = sel.value_vreg(mir, shape.orig);
    sel.emit(MInst::new(
        op_id(op),
        Width::W32,
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(src)), Operand::Mem(pool_mem(name))],
    ));
    true
}

/// Unsigned float-to-int. There is no unsigned cvtt on x86-64, and the
/// signed one returns the indefinite 0x8000... for inputs >= 2^63.
/// For 32-bit destinations a 64-bit signed convert is exact over the
/// whole valid range (< 2^32), so convert wide and truncate. For
/// 64-bit destinations, branchlessly select: convert directly, and
/// also convert `x - 2^63` (exact by Sterbenz for x >= 2^63, where
/// the direct convert is the indefinite value with its sign bit set);
/// when the direct result is negative, take the biased result with
/// its sign bit set by the OR. The 2^63 bias rides the float pool.
pub(super) fn uf_to_i(sel: &mut FuncSel, dst: VReg, src: VReg, f64src: bool, dst_bits: u32) {
    let cvt = if f64src { Op::CvtSD2si } else { Op::CvtSS2si };
    if dst_bits <= 32 {
        let c = sel.alloc_vreg();
        sel.emit(MInst::new(op_id(cvt), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(c)), Operand::Reg(Reg::V(src))]));
        sel.emit(MInst::new(crate::machine::OpId::MOVE, Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(c))]));
        return;
    }
    let bias_bits = if f64src { 0x43E0_0000_0000_0000 } else { 0x5F00_0000 };
    let bias = sel
        .float_pool
        .get(&(bias_bits, f64src))
        .copied()
        .expect("glcc native backend: conversion bias missing from the float pool");
    let direct = sel.alloc_vreg();
    sel.emit(MInst::new(op_id(cvt), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(direct)), Operand::Reg(Reg::V(src))]));
    let mask = sel.alloc_vreg();
    sel.emit(MInst::new(op_id(Op::SarI), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(mask)), Operand::Reg(Reg::V(direct)), Operand::Imm(63)]));
    let t = sel.alloc_vreg_class(crate::machine::RegClass::Vec);
    let sub = if f64src { Op::SubSD } else { Op::SubSS };
    sel.emit(MInst::new(
        op_id(sub),
        Width::W32,
        smallvec::smallvec![Operand::Reg(Reg::V(t)), Operand::Reg(Reg::V(src)), Operand::Mem(pool_mem(bias))],
    ));
    let biased = sel.alloc_vreg();
    sel.emit(MInst::new(op_id(cvt), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(biased)), Operand::Reg(Reg::V(t))]));
    let masked = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::AndRR),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(masked)), Operand::Reg(Reg::V(biased)), Operand::Reg(Reg::V(mask))],
    ));
    sel.emit(MInst::new(
        op_id(Op::OrRR),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(masked)), Operand::Reg(Reg::V(direct))],
    ));
}

/// `FAdd`/`FSub`/`FMul`/`FDiv` on F80/F128. F128 rides the vendored
/// soft-float `__glcc_*tf3` libcalls, whose one-XMM-in/one-XMM-out shape
/// is exactly the SysV convention the native backend already uses. F80
/// has no SSE arithmetic at all, so it goes through the x87 helpers.
pub(super) fn wide_float_binop(sel: &mut FuncSel, mir: &Function, inst: Inst) -> bool {
    let (a, b) = match &mir.insts[inst].kind {
        InstKind::FAdd(a, b) | InstKind::FSub(a, b) | InstKind::FMul(a, b) | InstKind::FDiv(a, b) => (*a, *b),
        _ => unreachable!(),
    };
    let dst = result_vreg(sel, mir, inst);
    let av = sel.value_vreg(mir, a);
    let bv = sel.value_vreg(mir, b);
    let f80 = is_f80(mir, a);
    let name = match (&mir.insts[inst].kind, f80) {
        (InstKind::FAdd(..), false) => "__glcc_addtf3",
        (InstKind::FSub(..), false) => "__glcc_subtf3",
        (InstKind::FMul(..), false) => "__glcc_multf3",
        (InstKind::FDiv(..), false) => "__glcc_divtf3",
        (InstKind::FAdd(..), true) => "__glccrt_f80_add",
        (InstKind::FSub(..), true) => "__glccrt_f80_sub",
        (InstKind::FMul(..), true) => "__glccrt_f80_mul",
        (InstKind::FDiv(..), true) => "__glccrt_f80_div",
        _ => unreachable!(),
    };
    if f80 {
        call_f80_out(sel, name, dst, &[av, bv]);
    } else {
        let arg_regs = sel.isa.abi().vec_arg_regs();
        let ret = sel.isa.abi().vec_ret_reg();
        call_helper(sel, name, Some((dst, ret)), &[(av, arg_regs[0]), (bv, arg_regs[1])]);
    }
    true
}

/// Split a 128-bit integer vreg into its register halves through a
/// spill slot: the `__glccrt_*_from_*128` wrappers take `(out, lo, hi)`.
fn call_from_i128(sel: &mut FuncSel, name: &'static str, dst: VReg, src: VReg) {
    let slot = spill_wide(sel, src);
    let lo = sel.alloc_vreg();
    sel.emit(MInst::new(op_id(Op::Load), Width::W64, smallvec::smallvec![Operand::Reg(Reg::V(lo)), Operand::Mem(slot_mem(slot))]));
    let hi = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::Load),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(hi)), Operand::Mem(MemOperand { disp: 8, ..slot_mem(slot) })],
    ));
    let out = sel.slot(16, 16);
    let out_addr = slot_addr(sel, out);
    let g = sel.isa.abi().arg_regs();
    call_helper(sel, name, None, &[(out_addr, g[0]), (lo, g[1]), (hi, g[2])]);
    load_wide(sel, dst, out);
}

/// `Sqrt`/`Ceil`/`Floor` on F80: the x87 helpers cover all three. F128
/// rides libm's `*f128` entries (correctly rounded/`sqrt`, exact
/// `ceil`/`floor`; the Linux link always carries `-lm`), in the same
/// one-XMM-in/out shape as the quad arithmetic. Windows has no
/// `*f128` CRT entries, so the panic stays there.
pub(super) fn wide_float_unop(sel: &mut FuncSel, mir: &Function, inst: Inst) -> bool {
    let src_v = single_value(mir, inst);
    let dst = result_vreg(sel, mir, inst);
    let src = sel.value_vreg(mir, src_v);
    if !is_f80(mir, src_v) {
        if sel.isa.coff() {
            panic!("glcc native backend: f128 sqrt/ceil/floor has no runtime helper yet");
        }
        let name = match &mir.insts[inst].kind {
            InstKind::Sqrt(_) => "sqrtf128",
            InstKind::Ceil(_) => "ceilf128",
            InstKind::Floor(_) => "floorf128",
            _ => unreachable!(),
        };
        let vargs = sel.isa.abi().vec_arg_regs();
        let vret = sel.isa.abi().vec_ret_reg();
        call_helper(sel, name, Some((dst, vret)), &[(src, vargs[0])]);
        return true;
    }
    let name = match &mir.insts[inst].kind {
        InstKind::Sqrt(_) => "__glccrt_f80_sqrt",
        InstKind::Ceil(_) => "__glccrt_f80_ceil",
        InstKind::Floor(_) => "__glccrt_f80_floor",
        _ => unreachable!(),
    };
    call_f80_out(sel, name, dst, &[src]);
    true
}

/// `Fcmp` on F80 or F128. F80 goes through the `fucomip` helpers, which
/// return 0/1 in eax, with `Uno`/`Ord` derived from `ne` against itself
/// (true only for NaN), mirroring the Cranelift lowering. F128 uses the
/// vendored comparison bodies (see `f128_fcmp`).
pub(super) fn wide_float_fcmp(sel: &mut FuncSel, mir: &Function, inst: Inst) -> bool {
    let InstKind::Fcmp { pred, .. } = &mir.insts[inst].kind else { unreachable!() };
    let pred = *pred;
    let mut operands: Vec<Value> = Vec::new();
    mir.insts[inst].kind.for_each_operand(&mut |v| operands.push(v));
    let (a, b) = (operands[0], operands[1]);
    let (dst, slot) = result_dest(sel, mir, inst);
    let av = sel.value_vreg(mir, a);
    let bv = sel.value_vreg(mir, b);
    if !is_f80(mir, a) {
        f128_fcmp(sel, pred, av, bv, dst);
        store_result(sel, slot, dst, Width::W8);
        return true;
    }
    let arg_regs = sel.isa.abi().arg_regs();
    let ret = sel.isa.abi().ret_reg();
    let cmp = |sel: &mut FuncSel, name: &'static str, x: VReg, y: VReg, out: VReg| {
        let xs = spill_wide(sel, x);
        let xa = slot_addr(sel, xs);
        let ys = spill_wide(sel, y);
        let ya = slot_addr(sel, ys);
        call_helper(sel, name, Some((out, ret)), &[(xa, arg_regs[0]), (ya, arg_regs[1])]);
    };
    match pred {
        glcc_mir::FcmpPred::Uno | glcc_mir::FcmpPred::Ord => {
            let a_nan = sel.alloc_vreg();
            cmp(sel, "__glccrt_f80_ne", av, av, a_nan);
            let b_nan = sel.alloc_vreg();
            cmp(sel, "__glccrt_f80_ne", bv, bv, b_nan);
            let unordered = sel.alloc_vreg();
            sel.emit(MInst::new(
                op_id(Op::OrRR),
                Width::W32,
                smallvec::smallvec![Operand::Reg(Reg::V(unordered)), Operand::Reg(Reg::V(a_nan)), Operand::Reg(Reg::V(b_nan))],
            ));
            if matches!(pred, glcc_mir::FcmpPred::Uno) {
                sel.emit(MInst::new(
                    op_id(Op::MovRR),
                    Width::W32,
                    smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(unordered))],
                ));
            } else {
                let one = sel.alloc_vreg();
                sel.emit(MInst::new(
                    sel.isa.const_move_op(1),
                    Width::W32,
                    smallvec::smallvec![Operand::Reg(Reg::V(one)), Operand::Imm(1)],
                ));
                sel.emit(MInst::new(
                    op_id(Op::XorRR),
                    Width::W32,
                    smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(unordered)), Operand::Reg(Reg::V(one))],
                ));
            }
        }
        _ => {
            let name = match pred {
                glcc_mir::FcmpPred::Eq => "__glccrt_f80_eq",
                glcc_mir::FcmpPred::Ne => "__glccrt_f80_ne",
                glcc_mir::FcmpPred::Lt => "__glccrt_f80_lt",
                glcc_mir::FcmpPred::Le => "__glccrt_f80_le",
                glcc_mir::FcmpPred::Gt => "__glccrt_f80_gt",
                glcc_mir::FcmpPred::Ge => "__glccrt_f80_ge",
                glcc_mir::FcmpPred::Uno | glcc_mir::FcmpPred::Ord => unreachable!(),
            };
            cmp(sel, name, av, bv, dst);
        }
    }
    store_result(sel, slot, dst, Width::W8);
    true
}

/// F128 comparison through the vendored bodies. `__glcc_letf2` answers
/// 0 for equality and a negative/positive result otherwise,
/// `__glcc_getf2` differs only in its unordered result, and
/// `__glcc_unordtf2` is the NaN test. All three take and return their
/// values in registers, so nothing round-trips through the frame.
fn f128_fcmp(sel: &mut FuncSel, pred: glcc_mir::FcmpPred, av: VReg, bv: VReg, dst: VReg) {
    use glcc_mir::FcmpPred;
    // Condition codes: e 4, ne 5, l C, le E, g F, ge D.
    let (name, cc) = match pred {
        FcmpPred::Eq => ("__glcc_letf2", 0x4),
        FcmpPred::Ne => ("__glcc_letf2", 0x5),
        FcmpPred::Lt => ("__glcc_letf2", 0xC),
        FcmpPred::Le => ("__glcc_letf2", 0xE),
        FcmpPred::Gt => ("__glcc_getf2", 0xF),
        FcmpPred::Ge => ("__glcc_getf2", 0xD),
        FcmpPred::Uno => ("__glcc_unordtf2", 0x5),
        FcmpPred::Ord => ("__glcc_unordtf2", 0x4),
    };
    let vec_args = sel.isa.abi().vec_arg_regs();
    let ret = sel.isa.abi().ret_reg();
    let cmp = sel.alloc_vreg();
    call_helper(sel, name, Some((cmp, ret)), &[(av, vec_args[0]), (bv, vec_args[1])]);
    sel.emit(MInst::new(
        op_id(Op::TestRR),
        Width::W64,
        smallvec::smallvec![Operand::Reg(Reg::V(cmp)), Operand::Reg(Reg::V(cmp))],
    ));
    sel.emit(MInst::new(
        op_id(Op::Setcc),
        Width::W8,
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Imm(cc as i64)],
    ));
}

/// Integer/float conversion involving a wide float. F80 rides the
/// pointer-taking `__glccrt_f80_*` helpers; F128 rides the vendored
/// compiler-rt entries, which pass and return their value in one XMM
/// register exactly like the arithmetic helpers. The 128-bit-integer
/// and F80<->F128 conversions ride the out-pointer wrappers in
/// `rt/glccrt.c` (single compiler-rt rounding each); those wrappers
/// are ELF-only, so COFF keeps the panic.
pub(super) fn wide_float_conv(sel: &mut FuncSel, mir: &Function, inst: Inst) -> bool {
    use glcc_mir::FloatKind;
    let kind = &mir.insts[inst].kind;
    let dst = result_vreg(sel, mir, inst);
    let src_v = single_value(mir, inst);
    let src = sel.value_vreg(mir, src_v);
    let res = mir.insts[inst].result.expect("cast has a result");
    let src_ty = mir.values[src_v].ty.clone();
    let dst_ty = mir.values[res].ty.clone();
    match kind {
        InstKind::SItoF(_) | InstKind::UItoF(_) => {
            let unsigned = matches!(kind, InstKind::UItoF(_));
            let bits = crate::sel::scalar_bits_of(mir, src_v);
            if bits > 64 {
                if sel.isa.coff() {
                    panic!("glcc native backend: 128-bit integer to a wide float is not supported yet");
                }
                let name = match (&dst_ty, unsigned) {
                    (glcc_mir::Ty::Float(FloatKind::F80), false) => "__glccrt_f80_from_i128",
                    (glcc_mir::Ty::Float(FloatKind::F80), true) => "__glccrt_f80_from_u128",
                    (_, false) => "__glccrt_f128_from_i128",
                    (_, true) => "__glccrt_f128_from_u128",
                };
                call_from_i128(sel, name, dst, src);
                return true;
            }
            if dst_ty == glcc_mir::Ty::Float(FloatKind::F80) {
                let name = match (bits <= 32, unsigned) {
                    (true, false) => "__glccrt_f80_from_i32",
                    (true, true) => "__glccrt_f80_from_u32",
                    (false, false) => "__glccrt_f80_from_i64",
                    (false, true) => "__glccrt_f80_from_u64",
                };
                let out = sel.slot(16, 16);
                let out_addr = slot_addr(sel, out);
                let g = sel.isa.abi().arg_regs();
                call_helper(sel, name, None, &[(out_addr, g[0]), (src, g[1])]);
                load_wide(sel, dst, out);
            } else {
                let name = match (bits <= 32, unsigned) {
                    (true, false) => "__glcc_floatsitf",
                    (true, true) => "__glcc_floatunsitf",
                    (false, false) => "__glcc_floatditf",
                    (false, true) => "__glcc_floatunditf",
                };
                let g = sel.isa.abi().arg_regs();
                let vret = sel.isa.abi().vec_ret_reg();
                call_helper(sel, name, Some((dst, vret)), &[(src, g[0])]);
            }
        }
        InstKind::SFtoI(_) | InstKind::UFtoI(_) => {
            let unsigned = matches!(kind, InstKind::UFtoI(_));
            let bits = crate::sel::scalar_bits_of(mir, res);
            if bits > 64 {
                if sel.isa.coff() {
                    panic!("glcc native backend: wide float to a 128-bit integer is not supported yet");
                }
                let name = match (src_ty == glcc_mir::Ty::Float(FloatKind::F80), unsigned) {
                    (true, false) => "__glccrt_f80_to_i128",
                    (true, true) => "__glccrt_f80_to_u128",
                    (false, false) => "__glccrt_f128_to_i128",
                    (false, true) => "__glccrt_f128_to_u128",
                };
                call_f80_out(sel, name, dst, &[src]);
                return true;
            }
            let ret = sel.isa.abi().ret_reg();
            if src_ty == glcc_mir::Ty::Float(FloatKind::F80) {
                let name = match (bits <= 32, unsigned) {
                    (true, false) => "__glccrt_f80_to_i32",
                    (true, true) => "__glccrt_f80_to_u32",
                    (false, false) => "__glccrt_f80_to_i64",
                    (false, true) => "__glccrt_f80_to_u64",
                };
                let slot = spill_wide(sel, src);
                let addr = slot_addr(sel, slot);
                let g = sel.isa.abi().arg_regs();
                call_helper(sel, name, Some((dst, ret)), &[(addr, g[0])]);
            } else {
                let name = match (bits <= 32, unsigned) {
                    (true, false) => "__glcc_fixtfsi",
                    (true, true) => "__glcc_fixunstfsi",
                    (false, false) => "__glcc_fixtfdi",
                    (false, true) => "__glcc_fixunstfdi",
                };
                let varg = sel.isa.abi().vec_arg_regs();
                call_helper(sel, name, Some((dst, ret)), &[(src, varg[0])]);
            }
        }
        InstKind::Fpext(_) | InstKind::Fptrunc(_) => {
            let (from, to) = match (&src_ty, &dst_ty) {
                (glcc_mir::Ty::Float(a), glcc_mir::Ty::Float(b)) => (*a, *b),
                _ => panic!("glcc native backend: float conversion between {src_ty:?} and {dst_ty:?}"),
            };
            let g = sel.isa.abi().arg_regs();
            let varg = sel.isa.abi().vec_arg_regs();
            let vret = sel.isa.abi().vec_ret_reg();
            match (from, to) {
                (FloatKind::F32, FloatKind::F80) | (FloatKind::F64, FloatKind::F80) => {
                    let name = if from == FloatKind::F32 { "__glccrt_f80_from_f32" } else { "__glccrt_f80_from_f64" };
                    let out = sel.slot(16, 16);
                    let out_addr = slot_addr(sel, out);
                    call_helper(sel, name, None, &[(out_addr, g[0]), (src, varg[0])]);
                    load_wide(sel, dst, out);
                }
                (FloatKind::F80, FloatKind::F32) | (FloatKind::F80, FloatKind::F64) => {
                    let name = if to == FloatKind::F32 { "__glccrt_f80_to_f32" } else { "__glccrt_f80_to_f64" };
                    let slot = spill_wide(sel, src);
                    let addr = slot_addr(sel, slot);
                    call_helper(sel, name, Some((dst, vret)), &[(addr, g[0])]);
                }
                (FloatKind::F32, FloatKind::F128) | (FloatKind::F64, FloatKind::F128) => {
                    let name = if from == FloatKind::F32 { "__glcc_extendsftf2" } else { "__glcc_extenddftf2" };
                    call_helper(sel, name, Some((dst, vret)), &[(src, varg[0])]);
                }
                (FloatKind::F128, FloatKind::F32) | (FloatKind::F128, FloatKind::F64) => {
                    let name = if to == FloatKind::F32 { "__glcc_trunctfsf2" } else { "__glcc_trunctfdf2" };
                    call_helper(sel, name, Some((dst, vret)), &[(src, varg[0])]);
                }
                (FloatKind::F80, FloatKind::F128) | (FloatKind::F128, FloatKind::F80) => {
                    if sel.isa.coff() {
                        panic!("glcc native backend: conversion between f80 and f128 is not supported yet");
                    }
                    let name = if from == FloatKind::F80 { "__glccrt_f80_to_f128" } else { "__glccrt_f128_to_f80" };
                    call_f80_out(sel, name, dst, &[src]);
                }
                _ => unreachable!("f32/f64 conversions keep the SSE path"),
            }
        }
        _ => unreachable!(),
    }
    true
}

/// Floating compare: ucomis sets ZF/PF/CF (all three on unordered), so
/// the ordered predicates AND with setnp and Ne ORs with setp.
pub(super) fn fcmp(sel: &mut FuncSel, mir: &Function, inst: Inst) {
    let InstKind::Fcmp { pred, .. } = mir.insts[inst].kind else { unreachable!() };
    let mut ops: Vec<Value> = Vec::new();
    mir.insts[inst].kind.for_each_operand(&mut |v| ops.push(v));
    let (a_val, b_val) = (ops[0], ops[1]);
    let op = if is_f64(mir, a_val) { Op::UcomisD } else { Op::UcomisS };
    // Ordered predicates are one `setcc` when the operand order
    // makes the unordered flags (CF=ZF=PF=1) read false: `a<b` is
    // `b>a` (`seta`), `a<=b` is `b>=a` (`setae`), and dually for
    // `>`/`>=` unswapped. Equality needs the pair form below.
    if let Some(cc) = match pred {
        glcc_mir::FcmpPred::Lt | glcc_mir::FcmpPred::Gt => Some(0x7),
        glcc_mir::FcmpPred::Le | glcc_mir::FcmpPred::Ge => Some(0x3),
        _ => None,
    } {
        let (x, y) = if matches!(pred, glcc_mir::FcmpPred::Lt | glcc_mir::FcmpPred::Le) {
            (b_val, a_val)
        } else {
            (a_val, b_val)
        };
        let x = sel.value_vreg(mir, x);
        let y = sel.value_vreg(mir, y);
        sel.emit(MInst::new(op_id(op), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(x)), Operand::Reg(Reg::V(y))]));
        let (dst, slot) = result_dest(sel, mir, inst);
        sel.emit(MInst::new(op_id(Op::Setcc), Width::W8, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Imm(cc as i64)]));
        store_result(sel, slot, dst, Width::W8);
        return;
    }
    let a = sel.value_vreg(mir, a_val);
    let b = sel.value_vreg(mir, b_val);
    sel.emit(MInst::new(op_id(op), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(a)), Operand::Reg(Reg::V(b))]));
    let (dst, slot) = result_dest(sel, mir, inst);
    let (cc1, cc2): (u8, u8) = match pred {
        glcc_mir::FcmpPred::Eq => (0x4, 0xB),      // e & np
        glcc_mir::FcmpPred::Ne => (0x5, 0xA),      // ne | p
        glcc_mir::FcmpPred::Lt => (0x2, 0xB),      // b & np
        glcc_mir::FcmpPred::Le => (0x6, 0xB),      // be & np
        glcc_mir::FcmpPred::Gt => (0x7, 0xB),      // a & np
        glcc_mir::FcmpPred::Ge => (0x3, 0xB),      // ae & np
        glcc_mir::FcmpPred::Uno => (0xA, u8::MAX), // p
        glcc_mir::FcmpPred::Ord => (0xB, u8::MAX), // np
    };
    if cc2 == u8::MAX {
        sel.emit(MInst::new(
            op_id(Op::Setcc),
            Width::W8,
            smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Imm(cc1 as i64)],
        ));
        store_result(sel, slot, dst, Width::W8);
        return;
    }
    let t1 = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::Setcc),
        Width::W8,
        smallvec::smallvec![Operand::Reg(Reg::V(t1)), Operand::Imm(cc1 as i64)],
    ));
    let t2 = sel.alloc_vreg();
    sel.emit(MInst::new(
        op_id(Op::Setcc),
        Width::W8,
        smallvec::smallvec![Operand::Reg(Reg::V(t2)), Operand::Imm(cc2 as i64)],
    ));
    let logic = if cc1 == 0x5 { Op::OrRR } else { Op::AndRR };
    sel.emit(MInst::new(
        op_id(logic),
        Width::W32,
        smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Reg(Reg::V(t1)), Operand::Reg(Reg::V(t2))],
    ));
    store_result(sel, slot, dst, Width::W8);
}

/// Emit an ordered `fcmp` for a fused branch/select and return the
/// single condition code that reads it (see `fcmp` for the operand
/// swing that makes the unordered flags read false).
pub(super) fn fcmp_cc(sel: &mut FuncSel, mir: &Function, inst: Inst, pred: glcc_mir::FcmpPred) -> u8 {
    let mut ops: Vec<Value> = Vec::new();
    mir.insts[inst].kind.for_each_operand(&mut |v| ops.push(v));
    let (a_val, b_val) = (ops[0], ops[1]);
    let op = if is_f64(mir, a_val) { Op::UcomisD } else { Op::UcomisS };
    let (x_val, y_val, cc) = match pred {
        glcc_mir::FcmpPred::Lt => (b_val, a_val, 0x7),
        glcc_mir::FcmpPred::Le => (b_val, a_val, 0x3),
        glcc_mir::FcmpPred::Gt => (a_val, b_val, 0x7),
        glcc_mir::FcmpPred::Ge => (a_val, b_val, 0x3),
        _ => unreachable!("fcmp_cc on unordered-capable predicate"),
    };
    let x = sel.value_vreg(mir, x_val);
    let y = sel.value_vreg(mir, y_val);
    sel.emit(MInst::new(op_id(op), Width::W32, smallvec::smallvec![Operand::Reg(Reg::V(x)), Operand::Reg(Reg::V(y))]));
    cc
}

pub(super) fn load_float(sel: &mut FuncSel, mir: &Function, inst: Inst) {
    let InstKind::Load { addr, .. } = mir.insts[inst].kind else { unreachable!() };
    let dst = result_vreg(sel, mir, inst);
    let res = mir.insts[inst].result.expect("load has a result");
    let op = if is_wide_float(&mir.values[res].ty) {
        Op::MovupsL
    } else if is_f64(mir, res) {
        Op::MovsdL
    } else {
        Op::MovssL
    };
    let mem = sel.mem_of(mir, addr);
    let width = if matches!(op, Op::MovssL) { Width::W32 } else { Width::W64 };
    sel.emit(MInst::new(op_id(op), width, smallvec::smallvec![Operand::Reg(Reg::V(dst)), Operand::Mem(mem)]));
}

pub(super) fn store_float(sel: &mut FuncSel, mir: &Function, addr: Value, val: Value) {
    let op = if is_wide_float(&mir.values[val].ty) {
        Op::MovupsS
    } else if is_f64(mir, val) {
        Op::MovsdS
    } else {
        Op::MovssS
    };
    let v = sel.value_vreg(mir, val);
    let mem = sel.mem_of(mir, addr);
    let width = if matches!(op, Op::MovssS) { Width::W32 } else { Width::W64 };
    sel.emit(MInst::new(op_id(op), width, smallvec::smallvec![Operand::Reg(Reg::V(v)), Operand::Mem(mem)]));
}
