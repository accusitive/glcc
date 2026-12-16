//! Per-instruction lowering.
//!
//! [`Body::emit_inst`] is a thin dispatcher: it attaches the MIR source
//! location to the pending Clif instruction and binds the result, then
//! routes each [`mir::InstKind`] to the category module that lowers it.
//! The families are split so each file holds one coherent slice of the
//! instruction set:
//!
//! - `int`: integer arithmetic, bitwise ops, compares, selects, casts.
//! - `float`: F32/F64 plus the F80/F128 helper paths, compares, and
//!   conversions.
//! - `memory`: loads/stores, GEP, aggregate extract/insert,
//!   memcpy/memset, and symbol addresses.
//! - `vector`: splat and lane extraction.
//! - `atomic`: atomic loads/stores/RMW/CAS and fences.
//! - `varargs`: `va_start`/`va_arg`/`va_copy`.
//! - `calls`: direct, extern, and indirect calls.
//! - `asm`: inline-assembly blocks (native instruction or out-of-line
//!   wrapper).
//! - `term`: terminators plus the block-switch and branch-argument
//!   helpers they use.
//!
//! The aggregate convention is uniform across all of them: an
//! aggregate-typed MIR value denotes the address of a stack slot.

use std::collections::HashMap;

use cranelift_codegen::ir::InstBuilder;
use cranelift_codegen::ir::SourceLoc;
use cranelift_codegen::ir::Value as ClifValue;
use cranelift_codegen::ir::types;
use cranelift_frontend::FunctionBuilder;
use cranelift_module::{FuncId, Module};

use glcc_mir as mir;

use super::*;
use crate::abi::SigLayout;

mod asm;
mod atomic;
mod calls;
mod float;
mod int;
mod memory;
mod term;
mod varargs;
mod vector;

use float::{FloatBinOp, FloatUnOp};
use int::{IntBinOp, IntUnOp};
#[cfg(test)]
pub(crate) use term::dense_switch_span;

impl<'m> Body<'m> {
    pub(crate) fn emit_inst<M: Module>(
        &mut self,
        builder: &mut FunctionBuilder,
        clif: &mut M,
        func_ids: &HashMap<mir::Func, FuncId>,
        extern_ids: &HashMap<mir::Extern, FuncId>,
        data_ids: &HashMap<mir::Global, cranelift_module::DataId>,
        tls_data: &std::collections::HashSet<mir::Global>,
        rt: &Rt,
        layouts: &HashMap<mir::Func, SigLayout>,
        extern_layouts: &HashMap<mir::Extern, SigLayout>,
        inst: mir::Inst,
        wrappers: &mut Wrappers,
    ) {
        let data = self.func.insts[inst].clone();
        if let Some(debug) = self.debug.as_deref_mut() {
            builder.set_srcloc(SourceLoc::new(debug.intern_location(data.loc)));
        }
        let result_ty = data.result.map(|v| self.func.values[v].ty.clone());
        let lowered: Option<ClifValue> = match data.kind {
            mir::InstKind::WasmGcStructNew { .. } | mir::InstKind::WasmGcStructNewDefault { .. } | mir::InstKind::WasmGcStructGet { .. } | mir::InstKind::WasmGcStructGetS { .. } | mir::InstKind::WasmGcStructGetU { .. } | mir::InstKind::WasmGcStructSet { .. } | mir::InstKind::WasmGcArrayNew { .. } | mir::InstKind::WasmGcArrayNewDefault { .. } | mir::InstKind::WasmGcArrayNewFixed { .. } | mir::InstKind::WasmGcArrayLen { .. } | mir::InstKind::WasmGcArrayGet { .. } | mir::InstKind::WasmGcArrayGetS { .. } | mir::InstKind::WasmGcArrayGetU { .. } | mir::InstKind::WasmGcArraySet { .. } | mir::InstKind::WasmGcRefNull { .. } | mir::InstKind::WasmGcRefIsNull { .. } | mir::InstKind::WasmGcRefTest { .. } | mir::InstKind::WasmGcRefCast { .. } | mir::InstKind::WasmGcArrayFill { .. } | mir::InstKind::WasmGcArrayCopy { .. } | mir::InstKind::WasmGcRefFunc { .. } | mir::InstKind::WasmGcRefI31 { .. } | mir::InstKind::WasmGcI31GetS { .. } | mir::InstKind::WasmGcI31GetU { .. } | mir::InstKind::WasmGcAnyConvertExtern { .. } | mir::InstKind::WasmGcExternConvertAny { .. } | mir::InstKind::WasmGcArrayInitData { .. } | mir::InstKind::WasmGcArrayInitElem { .. } => panic!("WasmGC types/instructions are only supported by the wasm backend"),
            mir::InstKind::Add(a, b) => Some(self.emit_int_binop(builder, IntBinOp::Add, a, b)),
            mir::InstKind::Sub(a, b) => Some(self.emit_int_binop(builder, IntBinOp::Sub, a, b)),
            mir::InstKind::Mul(a, b) => Some(self.emit_int_binop(builder, IntBinOp::Mul, a, b)),
            mir::InstKind::Umulh(a, b) => Some(self.emit_int_binop(builder, IntBinOp::Umulh, a, b)),
            mir::InstKind::Smulh(a, b) => Some(self.emit_int_binop(builder, IntBinOp::Smulh, a, b)),
            mir::InstKind::Udiv(a, b) => Some(self.emit_int_binop(builder, IntBinOp::Udiv, a, b)),
            mir::InstKind::Sdiv(a, b) => Some(self.emit_int_binop(builder, IntBinOp::Sdiv, a, b)),
            mir::InstKind::Urem(a, b) => Some(self.emit_int_binop(builder, IntBinOp::Urem, a, b)),
            mir::InstKind::Srem(a, b) => Some(self.emit_int_binop(builder, IntBinOp::Srem, a, b)),
            mir::InstKind::And(a, b) => Some(self.emit_int_binop(builder, IntBinOp::And, a, b)),
            mir::InstKind::Or(a, b) => Some(self.emit_int_binop(builder, IntBinOp::Or, a, b)),
            mir::InstKind::Xor(a, b) => Some(self.emit_int_binop(builder, IntBinOp::Xor, a, b)),
            mir::InstKind::Shl(a, b) => Some(self.emit_int_binop(builder, IntBinOp::Shl, a, b)),
            mir::InstKind::LShr(a, b) => Some(self.emit_int_binop(builder, IntBinOp::Lshr, a, b)),
            mir::InstKind::AShr(a, b) => Some(self.emit_int_binop(builder, IntBinOp::Ashr, a, b)),
            mir::InstKind::Neg(a) => Some(self.emit_int_unop(builder, IntUnOp::Neg, a)),
            mir::InstKind::Not(a) => Some(self.emit_int_unop(builder, IntUnOp::Not, a)),
            mir::InstKind::Clz(a) => Some(self.emit_int_unop(builder, IntUnOp::Clz, a)),
            mir::InstKind::Ctz(a) => Some(self.emit_int_unop(builder, IntUnOp::Ctz, a)),
            mir::InstKind::Popcnt(a) => Some(self.emit_int_unop(builder, IntUnOp::Popcnt, a)),
            mir::InstKind::Bswap(a) => Some(self.emit_int_unop(builder, IntUnOp::Bswap, a)),
            mir::InstKind::Icmp { pred, lhs, rhs } => Some(self.emit_icmp(builder, pred, lhs, rhs)),
            mir::InstKind::Select { cond, then_val, else_val } => Some(self.emit_select(builder, cond, then_val, else_val)),
            mir::InstKind::Trunc(a) => Some(self.emit_int_cast(builder, IntConvert::Trunc, a, &result_ty)),
            mir::InstKind::Zext(a) => Some(self.emit_int_cast(builder, IntConvert::Zext, a, &result_ty)),
            mir::InstKind::Sext(a) => Some(self.emit_int_cast(builder, IntConvert::Sext, a, &result_ty)),
            mir::InstKind::Bitcast(a) => Some(self.emit_bitcast(builder, a, &result_ty)),
            mir::InstKind::PtrToInt(a) | mir::InstKind::IntToPtr(a) => Some(self.emit_ptr_int_cast(builder, a, &result_ty)),
            mir::InstKind::EhTypeId { typeinfo } => {
                let mut found = None;
                let mut index = 0u64;
                for block in self.func.blocks.iter() {
                    let Some(clauses) = &block.lpad else { continue };
                    for clause in clauses {
                        index += 1;
                        if let mir::LpadClause::Catch(g) = clause
                            && *g == typeinfo
                        {
                            found = Some(index);
                        }
                    }
                }
                let selector = found.unwrap_or_else(|| panic!("eh.typeid for a typeinfo this function never catches"));
                Some(builder.ins().iconst(types::I32, selector as i64))
            }
            mir::InstKind::FAdd(a, b) => Some(self.emit_float_binop(builder, clif, rt, FloatBinOp::Add, a, b)),
            mir::InstKind::FSub(a, b) => Some(self.emit_float_binop(builder, clif, rt, FloatBinOp::Sub, a, b)),
            mir::InstKind::FMul(a, b) => Some(self.emit_float_binop(builder, clif, rt, FloatBinOp::Mul, a, b)),
            mir::InstKind::FDiv(a, b) => Some(self.emit_float_binop(builder, clif, rt, FloatBinOp::Div, a, b)),
            mir::InstKind::FNeg(a) => Some(self.emit_float_unop(builder, clif, rt, FloatUnOp::Neg, a)),
            mir::InstKind::Ceil(a) => Some(self.emit_float_unop(builder, clif, rt, FloatUnOp::Ceil, a)),
            mir::InstKind::Floor(a) => Some(self.emit_float_unop(builder, clif, rt, FloatUnOp::Floor, a)),
            mir::InstKind::Sqrt(a) => Some(self.emit_float_unop(builder, clif, rt, FloatUnOp::Sqrt, a)),
            mir::InstKind::Fcmp { pred, lhs, rhs } => Some(self.emit_fcmp(builder, clif, rt, pred, lhs, rhs)),
            mir::InstKind::SItoF(a) => Some(self.emit_int_to_float(builder, clif, rt, false, a, &result_ty)),
            mir::InstKind::UItoF(a) => Some(self.emit_int_to_float(builder, clif, rt, true, a, &result_ty)),
            mir::InstKind::SFtoI(a) => Some(self.emit_float_to_int(builder, clif, rt, false, a, &result_ty)),
            mir::InstKind::UFtoI(a) => Some(self.emit_float_to_int(builder, clif, rt, true, a, &result_ty)),
            mir::InstKind::Fptrunc(a) => Some(self.emit_fptrunc(builder, clif, rt, a, &result_ty)),
            mir::InstKind::Fpext(a) => Some(self.emit_fpext(builder, clif, rt, a, &result_ty)),
            mir::InstKind::Alloca { pointee, count } => Some(self.emit_alloca(builder, &pointee, count, data.result)),
            // Only produced when the caller opted into stack alloca for a
            // backend that encodes it (native); Cranelift builds keep the
            // heap lowering in glcc_lower_mir, which never emits this.
            mir::InstKind::DynamicAlloca { .. } => panic!("DynamicAlloca reached the Cranelift backend; heap alloca lowering lives in glcc_lower_mir"),
            mir::InstKind::Load { addr, flags } => Some(self.emit_load(builder, addr, &flags, &result_ty)),
            mir::InstKind::Store { addr, val, flags } => {
                self.emit_store(builder, addr, val, &flags);
                None
            }
            mir::InstKind::GetElementPtr { base, indices } => Some(self.emit_gep(builder, base, &indices, &result_ty)),
            mir::InstKind::ExtractValue { agg, index } => Some(self.emit_extract_value(builder, agg, index)),
            mir::InstKind::InsertValue { agg, elem, index } => Some(self.emit_insert_value(builder, agg, elem, index)),
            mir::InstKind::Splat(a) => Some(self.emit_splat(builder, a, &result_ty)),
            mir::InstKind::ExtractLane { vec, lane } => Some(self.emit_extract_lane(builder, vec, lane, &result_ty)),
            mir::InstKind::Sssea { op, lhs, rhs, imm } => Some(self.emit_sssea(builder, op, lhs, rhs, imm, &result_ty)),
            mir::InstKind::PackedInt { op, lhs, rhs, imm } => Some(self.emit_packed_int(builder, op, lhs, rhs, imm, &result_ty)),
            mir::InstKind::Sse41 { op, lhs, rhs, aux, imm } => Some(self.emit_sse41(builder, op, lhs, rhs, aux, imm, &result_ty)),
            mir::InstKind::Memcpy { dst, src, len } => {
                self.emit_memcpy_inst(builder, dst, src, len);
                None
            }
            mir::InstKind::Memset { dst, byte, len } => {
                self.emit_memset(builder, dst, byte, len);
                None
            }
            mir::InstKind::GlobalAddr { global } => Some(self.emit_global_addr(builder, clif, global, data_ids, tls_data)),
            mir::InstKind::FuncAddr { func } => Some(self.emit_func_addr(builder, clif, func, func_ids)),
            mir::InstKind::ExternAddr { target } => Some(self.emit_extern_addr(builder, clif, target, extern_ids)),
            mir::InstKind::Call { callee, args } => self.emit_call_inst(
                builder,
                clif,
                func_ids,
                extern_ids,
                data_ids,
                rt,
                layouts,
                extern_layouts,
                callee,
                &args,
                &result_ty,
                data.result,
            ),
            mir::InstKind::CallExtern { target, args } => self.emit_call_extern_inst(
                builder,
                clif,
                func_ids,
                extern_ids,
                data_ids,
                rt,
                layouts,
                extern_layouts,
                target,
                &args,
                &result_ty,
                data.result,
            ),
            mir::InstKind::CallIndirect { callee, args, sig } => self.emit_call_indirect_inst(
                builder,
                clif,
                func_ids,
                extern_ids,
                data_ids,
                rt,
                layouts,
                extern_layouts,
                callee,
                &args,
                &sig,
                &result_ty,
                data.result,
            ),
            // The coroutine pass rewrites every `await` to a poll loop
            // before Clif lowering; one here means the pass was skipped.
            mir::InstKind::Await { .. } => panic!("`await` instruction survived coroutine lowering"),
            mir::InstKind::ShuffleVector { lhs, rhs, lanes } => Some(self.emit_shuffle_vector(builder, lhs, rhs, lanes.as_slice(), &result_ty)),
            // prism shader operations: only the prism backend consumes
            // them, so the CPU backends never see one.
            mir::InstKind::SampleImage { .. } => panic!("`sampleimage` reached the CPU backend"),
            mir::InstKind::Min { .. } | mir::InstKind::Max { .. } => panic!("prism `min`/`max` reached the CPU backend"),
            mir::InstKind::VaStart { ap } => {
                self.emit_va_start(builder, ap);
                None
            }
            mir::InstKind::VaArg { ap } => self.emit_va_arg(builder, ap, &result_ty),
            mir::InstKind::VaEnd { .. } => None,
            mir::InstKind::VaCopy { dst, src } => {
                self.emit_va_copy(builder, dst, src);
                None
            }
            mir::InstKind::AtomicLoad { addr } => Some(self.emit_atomic_load(builder, addr, &result_ty)),
            mir::InstKind::AtomicStore { addr, val } => {
                self.emit_atomic_store(builder, addr, val);
                None
            }
            mir::InstKind::AtomicRmw { op, addr, val } => Some(self.emit_atomic_rmw(builder, op, addr, val, &result_ty)),
            mir::InstKind::AtomicCas { addr, expected, replacement } => Some(self.emit_atomic_cas(builder, addr, expected, replacement, &result_ty)),
            mir::InstKind::AtomicFence => {
                builder.ins().fence();
                None
            }
            mir::InstKind::InlineAsm { block } => self.emit_inline_asm(builder, clif, &block, wrappers),
            mir::InstKind::GetFramePointer => Some(builder.ins().get_frame_pointer(result_clif(&result_ty))),
            mir::InstKind::ReadRegister { reg } => panic!("glcc cranelift backend: register variable read of `{reg}` is not supported"),
            mir::InstKind::WriteRegister { reg, .. } => panic!("glcc cranelift backend: register variable write to `{reg}` is not supported"),
        };
        match (data.result, lowered) {
            (Some(mir_value), Some(clif_value)) => {
                self.values.insert(mir_value, clif_value);
            }
            (None, None) => {}
            (Some(_), None) => panic!("instruction dropped its result value"),
            (None, Some(_)) => panic!("resultless instruction produced a value"),
        }
    }
}
