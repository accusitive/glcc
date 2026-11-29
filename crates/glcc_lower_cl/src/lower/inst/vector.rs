//! Vector construction and lane access. Vector values stay in vector
//! Clif types (see [`crate::ty::clif_ty`]); element-wise arithmetic and
//! compares reuse the integer/float arms unchanged.

use cranelift_codegen::ir::Value as ClifValue;
use cranelift_codegen::ir::InstBuilder;
use cranelift_frontend::FunctionBuilder;

use glcc_mir as mir;

use crate::ty::clif_ty;
use super::super::*;

impl<'m> Body<'m> {
    pub(super) fn emit_splat(&mut self, builder: &mut FunctionBuilder, a: mir::Value, result_ty: &Option<mir::Ty>) -> ClifValue {
        let scalar = self.operand(builder, a);
        let ty = result_clif(result_ty);
        builder.ins().splat(ty, scalar)
    }

    pub(super) fn emit_extract_lane(
        &mut self,
        builder: &mut FunctionBuilder,
        vec: mir::Value,
        lane: u8,
        result_ty: &Option<mir::Ty>,
    ) -> ClifValue {
        let v = self.operand(builder, vec);
        // The lane result must be a scalar Clif type; keep the validity
        // check even though `extractlane` derives its type from `v`.
        clif_ty(result_ty.as_ref().expect("extractlane needs a result type")).expect("extractlane result is a scalar");
        builder.ins().extractlane(v, lane)
    }
}
