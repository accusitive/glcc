//! `va_list` instructions. The target-specific cursor mechanics live in
//! [`crate::abi`]; this module only resolves the enclosing function's
//! prelude state and binds the requested value type.

use cranelift_codegen::ir::Value as ClifValue;
use cranelift_frontend::FunctionBuilder;

use glcc_mir as mir;

use super::super::*;
use crate::abi::{self, Arch};

impl<'m> Body<'m> {
    pub(super) fn emit_va_start(&mut self, builder: &mut FunctionBuilder, ap: mir::Value) {
        let ap_addr = self.addr_operand(builder, ap);
        let va = self.va.expect("va_start outside a variadic function");
        abi::emit_va_start(self.target, builder, ap_addr, &va, &self.layout);
    }

    pub(super) fn emit_va_arg(&mut self, builder: &mut FunctionBuilder, ap: mir::Value, result_ty: &Option<mir::Ty>) -> Option<ClifValue> {
        let ap_addr = self.addr_operand(builder, ap);
        let Some(mir_ty) = result_ty.clone() else {
            panic!("va_arg needs a result type");
        };
        // A `va_list` parameter read in a non-variadic function has no
        // prelude of its own: x86-64 and AAPCS64 keep all cursor state in
        // the object itself, so those lower against a dummy context
        // (untouched on these targets). RISC-V folds the caller's spill
        // layout into the walk, which no object carries.
        let (ctx, layout) = match self.va {
            Some(va) => (va, self.layout.clone()),
            None => {
                if self.target.arch == Arch::Riscv64 {
                    panic!("va_arg outside a variadic function on RISC-V");
                }
                (
                    abi::VaCtx {
                        save_base: ap_addr,
                        overflow: ap_addr,
                    },
                    self.layout.clone(),
                )
            }
        };
        match abi::emit_va_arg(self.target, builder, ap_addr, &ctx, &layout, &mir_ty) {
            // Sub-word varargs are promoted by the caller and read back
            // through a register-width cover type (`int_cover`); narrow
            // the carrier to the MIR value type so later operations
            // (comparisons against narrow constants, stores) agree.
            abi::VaArgValue::Scalar(v) => Some(narrow_to_declared(builder, v, &mir_ty)),
            abi::VaArgValue::Addr(a) => Some(a),
        }
    }

    pub(super) fn emit_va_copy(&mut self, builder: &mut FunctionBuilder, dst: mir::Value, src: mir::Value) {
        let d = self.addr_operand(builder, dst);
        let s = self.addr_operand(builder, src);
        abi::emit_va_copy(self.target, builder, d, s);
    }
}
