//! Atomic memory operations. Orders are not carried by MIR: every
//! operation lowers sequentially consistent, like the legacy backend.
//! Aggregate atomics copy under fences; scalar ones use the Clif
//! atomics, with 32/64-bit floats carried through an integer bitcast.

use cranelift_codegen::ir::Value as ClifValue;
use cranelift_codegen::ir::{AtomicRmwOp, InstBuilder, MemFlagsData};
use cranelift_frontend::FunctionBuilder;

use glcc_mir as mir;

use crate::ty::clif_ty;
use super::super::*;

fn atomic_rmw_op(op: mir::AtomicRmwOp) -> AtomicRmwOp {
    match op {
        mir::AtomicRmwOp::Add => AtomicRmwOp::Add,
        mir::AtomicRmwOp::Sub => AtomicRmwOp::Sub,
        mir::AtomicRmwOp::And => AtomicRmwOp::And,
        mir::AtomicRmwOp::Nand => AtomicRmwOp::Nand,
        mir::AtomicRmwOp::Or => AtomicRmwOp::Or,
        mir::AtomicRmwOp::Xor => AtomicRmwOp::Xor,
        mir::AtomicRmwOp::Xchg => AtomicRmwOp::Xchg,
        mir::AtomicRmwOp::Umin => AtomicRmwOp::Umin,
        mir::AtomicRmwOp::Umax => AtomicRmwOp::Umax,
        mir::AtomicRmwOp::Smin => AtomicRmwOp::Smin,
        mir::AtomicRmwOp::Smax => AtomicRmwOp::Smax,
    }
}

impl<'m> Body<'m> {
    pub(super) fn emit_atomic_load(&mut self, builder: &mut FunctionBuilder, addr: mir::Value, result_ty: &Option<mir::Ty>) -> ClifValue {
        let a = self.addr_operand(builder, addr);
        let Some(mir_ty) = result_ty.clone() else {
            panic!("atomic load needs a result type");
        };
        if mir_ty.is_aggregate() {
            self.emit_copy_to_slot(builder, &mir_ty, a, true)
        } else {
            let ty = result_clif(result_ty);
            atomic_load_value(builder, ty, a)
        }
    }

    pub(super) fn emit_atomic_store(&mut self, builder: &mut FunctionBuilder, addr: mir::Value, val: mir::Value) {
        let a = self.addr_operand(builder, addr);
        let v = self.operand(builder, val);
        let mir_ty = self.func.values[val].ty.clone();
        if mir_ty.is_aggregate() {
            self.emit_transfer(builder, a, v, mir_ty.size_bytes(), true);
        } else {
            let ty = clif_ty(&mir_ty).unwrap_or_else(|| panic!("atomic store of non-scalar type {mir_ty:?}"));
            atomic_store_value(builder, ty, v, a);
        }
    }

    pub(super) fn emit_atomic_rmw(
        &mut self,
        builder: &mut FunctionBuilder,
        op: mir::AtomicRmwOp,
        addr: mir::Value,
        val: mir::Value,
        result_ty: &Option<mir::Ty>,
    ) -> ClifValue {
        let ty = result_clif(result_ty);
        let a = self.addr_operand(builder, addr);
        let v = self.operand(builder, val);
        builder.ins().atomic_rmw(ty, MemFlagsData::new(), atomic_rmw_op(op), a, v)
    }

    pub(super) fn emit_atomic_cas(
        &mut self,
        builder: &mut FunctionBuilder,
        addr: mir::Value,
        expected: mir::Value,
        replacement: mir::Value,
        result_ty: &Option<mir::Ty>,
    ) -> ClifValue {
        // The result type is implied by the operands; still validate it
        // is scalar, like the other result-bearing arms.
        let _ = result_clif(result_ty);
        let a = self.addr_operand(builder, addr);
        let e = self.operand(builder, expected);
        let r = self.operand(builder, replacement);
        builder.ins().atomic_cas(MemFlagsData::new(), a, e, r)
    }
}
