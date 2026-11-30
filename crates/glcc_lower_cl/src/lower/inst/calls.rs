//! Call instructions. All three forms (module function, foreign import,
//! indirect code address) share [`emit_call`], which maps the MIR
//! arguments onto the callee's ABI slots and handles aggregate returns,
//! variadic tails, and the x86-64 `%al` trampoline.

use std::collections::HashMap;

use cranelift_codegen::ir::Value as ClifValue;
use cranelift_frontend::FunctionBuilder;
use cranelift_module::{FuncId, Module};

use glcc_mir as mir;

use crate::abi::{self, SigLayout};
use super::super::*;

impl<'m> Body<'m> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_call_inst<M: Module>(
        &mut self,
        builder: &mut FunctionBuilder,
        clif: &mut M,
        func_ids: &HashMap<mir::Func, FuncId>,
        extern_ids: &HashMap<mir::Extern, FuncId>,
        data_ids: &HashMap<mir::Global, cranelift_module::DataId>,
        rt: &Rt,
        layouts: &HashMap<mir::Func, SigLayout>,
        extern_layouts: &HashMap<mir::Extern, SigLayout>,
        callee: mir::Func,
        args: &[mir::Value],
        result_ty: &Option<mir::Ty>,
        result: Option<mir::Value>,
    ) -> Option<ClifValue> {
        let callee_layout = layouts[&callee].clone();
        emit_call(
            self,
            builder,
            clif,
            func_ids,
            extern_ids,
            data_ids,
            rt,
            layouts,
            extern_layouts,
            CallTarget::Internal(callee),
            &callee_layout,
            args,
            result_ty,
            result,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_call_extern_inst<M: Module>(
        &mut self,
        builder: &mut FunctionBuilder,
        clif: &mut M,
        func_ids: &HashMap<mir::Func, FuncId>,
        extern_ids: &HashMap<mir::Extern, FuncId>,
        data_ids: &HashMap<mir::Global, cranelift_module::DataId>,
        rt: &Rt,
        layouts: &HashMap<mir::Func, SigLayout>,
        extern_layouts: &HashMap<mir::Extern, SigLayout>,
        target: mir::Extern,
        args: &[mir::Value],
        result_ty: &Option<mir::Ty>,
        result: Option<mir::Value>,
    ) -> Option<ClifValue> {
        let layout = extern_layouts[&target].clone();
        emit_call(
            self,
            builder,
            clif,
            func_ids,
            extern_ids,
            data_ids,
            rt,
            layouts,
            extern_layouts,
            CallTarget::External(target),
            &layout,
            args,
            result_ty,
            result,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_call_indirect_inst<M: Module>(
        &mut self,
        builder: &mut FunctionBuilder,
        clif: &mut M,
        func_ids: &HashMap<mir::Func, FuncId>,
        extern_ids: &HashMap<mir::Extern, FuncId>,
        data_ids: &HashMap<mir::Global, cranelift_module::DataId>,
        rt: &Rt,
        layouts: &HashMap<mir::Func, SigLayout>,
        extern_layouts: &HashMap<mir::Extern, SigLayout>,
        callee: mir::Value,
        args: &[mir::Value],
        sig: &mir::Signature,
        result_ty: &Option<mir::Ty>,
        result: Option<mir::Value>,
    ) -> Option<ClifValue> {
        let layout = abi::layout_sig_sret(self.target, &sig.params, &sig.ret, sig.variadic, sig.sret);
        let addr = self.addr_operand(builder, callee);
        emit_call(
            self,
            builder,
            clif,
            func_ids,
            extern_ids,
            data_ids,
            rt,
            layouts,
            extern_layouts,
            CallTarget::Indirect { addr, variadic: sig.variadic },
            &layout,
            args,
            result_ty,
            result,
            None,
            None,
        )
    }
}
