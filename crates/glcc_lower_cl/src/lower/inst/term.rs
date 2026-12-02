//! Terminators and the block helpers they share with the body driver:
//! branch-argument lowering, condition truthiness, and the guarded block
//! switch that avoids re-entering an already-filled Clif block.
//!
//! `CondBr` and `Switch` transcribe MIR CFG edges directly; `Invoke` uses
//! `try_call` with the normal edge carrying call results and the unwind
//! edge the exception payload.

use std::collections::HashMap;

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::immediates::Offset32;
use cranelift_codegen::ir::types;
use cranelift_codegen::ir::Value as ClifValue;
use cranelift_codegen::ir::{Block as ClifBlock, BlockArg, BlockCall, FuncRef, InstBuilder, TrapCode};
use cranelift_frontend::{FunctionBuilder, Switch};
use cranelift_module::{FuncId, Linkage, Module};

use glcc_mir as mir;

use crate::abi::{self, SigLayout};
use crate::memflags;
use crate::ty::clif_ty;
use super::super::*;

/// Whether a switch table is dense enough that filling its holes with
/// the default target is cheaper than letting the switch helper split
/// it into one table per contiguous run.
pub(crate) fn dense_switch_span(base: i128, max: i128, count: usize) -> bool {
    let span = (max - base) as u128 + 1;
    span <= 4096 && span <= (count as u128).saturating_mul(2) + 8
}

impl<'m> Body<'m> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_term<M: Module>(
        &mut self,
        builder: &mut FunctionBuilder,
        clif: &mut M,
        func_ids: &HashMap<mir::Func, FuncId>,
        extern_ids: &HashMap<mir::Extern, FuncId>,
        rt: &Rt,
        layouts: &HashMap<mir::Func, SigLayout>,
        extern_layouts: &HashMap<mir::Extern, SigLayout>,
        term: mir::Terminator,
    ) {
        match term {
            mir::Terminator::Br { dest, args } => {
                let target = self.blocks[&dest];
                let lowered = self.lower_branch_args(builder, dest, &args);
                builder.ins().jump(target, &lowered);
            }
            mir::Terminator::CondBr {
                cond,
                then_block,
                else_block,
                then_args,
                else_args,
            } => {
                let test = self.cond_value(builder, cond);
                let then_target = self.blocks[&then_block];
                let else_target = self.blocks[&else_block];
                let then_lowered = self.lower_branch_args(builder, then_block, &then_args);
                let else_lowered = self.lower_branch_args(builder, else_block, &else_args);
                builder.ins().brif(test, then_target, &then_lowered, else_target, &else_lowered);
            }
            mir::Terminator::Switch { scrutinee, cases, default } => {
                let scrut = self.operand(builder, scrutinee);
                let mir_ty = self.func.values[scrutinee].ty.clone();
                let width = match clif_ty(&mir_ty) {
                    Some(t) if t.is_int() && t.bytes() <= 8 => t,
                    _ => panic!("switch scrutinee must fit in 64 bits"),
                };
                let default_target = self.blocks[&default];
                if !self.func.blocks[default].params.is_empty() {
                    panic!("switch target takes block params");
                }
                if cases.is_empty() {
                    builder.ins().jump(default_target, &[]);
                    return;
                }
                for (_, dest) in &cases {
                    if !self.func.blocks[*dest].params.is_empty() {
                        panic!("switch target takes block params");
                    }
                }
                // Non-negative cases map directly onto Cranelift's switch
                // helper, which uses jump tables for dense runs and a binary
                // search over sparse ones. Negative or high-bit cases keep
                // the compare chain below.
                let max_case = match width.bits() {
                    64 => i64::MAX as i128,
                    bits => (1i128 << (bits - 1)) - 1,
                };
                if cases.iter().all(|(value, _)| *value >= 0 && *value <= max_case) {
                    let base = cases.iter().map(|(value, _)| *value).min().expect("non-empty cases");
                    let max = cases.iter().map(|(value, _)| *value).max().expect("non-empty cases");
                    let mut entries: Vec<(i128, ClifBlock)> = cases.iter().map(|(value, dest)| (*value, self.blocks[dest])).collect();
                    entries.sort_by_key(|(value, _)| *value);
                    // Cranelift's Switch splits the table at holes. When the
                    // cases cover nearly the whole span, filling the holes
                    // with the default keeps the dispatch to one range check
                    // and one table lookup.
                    let dense = dense_switch_span(base, max, entries.len());
                    let mut switch = Switch::new();
                    if dense {
                        let mut next = base;
                        for (value, dest) in entries {
                            while next < value {
                                switch.set_entry((next - base) as u128, default_target);
                                next += 1;
                            }
                            switch.set_entry((value - base) as u128, dest);
                            next = value + 1;
                        }
                        while next <= max {
                            switch.set_entry((next - base) as u128, default_target);
                            next += 1;
                        }
                    } else {
                        for (value, dest) in entries {
                            switch.set_entry((value - base) as u128, dest);
                        }
                    }
                    let index = if base == 0 {
                        scrut
                    } else {
                        let delta = builder.ins().iconst(width, base as i64);
                        builder.ins().isub(scrut, delta)
                    };
                    switch.emit(builder, index, default_target);
                    // The helper creates and switches to its own dispatch
                    // blocks, so the next source block must force a switch.
                    self.current = None;
                    return;
                }
                // If-else chain: one test block per case, falling through to
                // the next test and finally the default.
                let mut tests = Vec::new();
                for _ in 0..cases.len() {
                    tests.push(builder.create_block());
                }
                builder.ins().jump(tests[0], &[]);
                self.switch_to( &mut *builder, tests[0]);
                for (i, (value, dest)) in cases.into_iter().enumerate() {
                    self.switch_to( &mut *builder, tests[i]);
                    let target = self.blocks[&dest];
                    let probe = builder.ins().iconst(width, value as i64);
                    let same = builder.ins().icmp(IntCC::Equal, scrut, probe);
                    let otherwise = if i + 1 < tests.len() { tests[i + 1] } else { default_target };
                    builder.ins().brif(same, target, &[], otherwise, &[]);
                }
            }
            mir::Terminator::Resume { exn, .. } => {
                if !self.target.call_conv().supports_exceptions() {
                    // No invoke can reach a landing pad on this target, so
                    // this block is unreachable; do not reference the Itanium
                    // unwinder, which Windows linkers do not have.
                    let _ = exn;
                    builder.ins().trap(TrapCode::user(1).expect("nonzero trap code"));
                    self.current = None;
                    return;
                }
                // `_Unwind_Resume` never returns; keep the selector unreferenced.
                let exn_clif = self.operand(builder, exn);
                let mut sig = cranelift_codegen::ir::Signature::new(self.target.call_conv());
                sig.params.push(cranelift_codegen::ir::AbiParam::new(types::I64));
                let func_id = clif
                    .declare_function("_Unwind_Resume", Linkage::Import, &sig)
                    .unwrap_or_else(|e| panic!("cannot declare _Unwind_Resume: {e:?}"));
                let funcref: FuncRef = clif.declare_func_in_func(func_id, builder.func);
                builder.ins().call(funcref, &[exn_clif]);
                builder.ins().trap(TrapCode::user(1).expect("nonzero trap code"));
                self.current = None;
                return;
            }
            mir::Terminator::Invoke { callee, args, sig, normal, normal_args, unwind } => {
                let normal_target = self.blocks[&normal];
                let unwind_target = self.blocks[&unwind];
                let (target, callee_layout) = match callee {
                    mir::InvokeCallee::Func(f) => (CallTarget::Internal(f), layouts[&f].clone()),
                    mir::InvokeCallee::Extern(e) => (CallTarget::External(e), extern_layouts[&e].clone()),
                    mir::InvokeCallee::Indirect(v) => {
                        let addr = self.addr_operand(builder, v);
                        let layout = abi::layout_sig_sret(self.target, &sig.params, &sig.ret, sig.variadic, sig.sret);
                        (CallTarget::Indirect { addr, variadic: sig.variadic }, layout)
                    }
                };
                // The normal edge passes the call's results first, then the
                // extra branch arguments.
                let mir_ret = if sig.ret.is_void() { None } else { Some(sig.ret.clone()) };
                let returns = usize::from(mir_ret.is_some());
                assert_eq!(
                    self.func.blocks[normal].params.len(),
                    returns + normal_args.len(),
                    "invoke normal edge arity mismatch"
                );
                let extra_args: Vec<ClifValue> =
                    normal_args.iter().map(|a| self.operand(builder, *a)).collect();
                let result_val = mir_ret.as_ref().map(|_| self.func.blocks[normal].params[0]);
                if !self.target.call_conv().supports_exceptions() {
                    // This calling convention (Windows fastcall) has no
                    // exceptional return edge, so a cleanup path cannot be a
                    // `try_call`. Call normally and jump to the normal edge;
                    // the unwind block stays unreachable, exactly as it does
                    // in the native backend, which has no EH support at all.
                    let mapped = emit_call(
                        self,
                        builder,
                        clif,
                        func_ids,
                        extern_ids,
                        &HashMap::new(),
                        rt,
                        layouts,
                        extern_layouts,
                        target,
                        &callee_layout,
                        &args,
                        &mir_ret,
                        result_val,
                        None,
                        None,
                    );
                    let mut jump_args = Vec::new();
                    if let Some(v) = mapped {
                        jump_args.push(BlockArg::Value(v));
                    }
                    jump_args.extend(extra_args.iter().map(|v| BlockArg::Value(*v)));
                    builder.ins().jump(normal_target, &jump_args);
                    self.current = None;
                    return;
                }
                // try_call's normal edge carries the raw ABI return pieces.
                // The MIR destination wants either a scalar of the declared
                // width (`bool` returns in the platform's 32-bit slot on
                // aarch64) or an *address* for an aggregate. Direct edges are
                // used only when the raw piece already is the wanted value;
                // everything else goes through a small trampoline that maps
                // the pieces exactly like an ordinary call result.
                let mut sret_override: Option<ClifValue> = None;
                let mut trampoline: Option<(ClifBlock, Vec<ClifValue>, Option<mir::Value>, Vec<ClifValue>)> = None;
                let (normal_call_target, edge_args) = match &callee_layout.ret {
                    abi::RetLoc::Sret => {
                        let size = sig.ret.size_bytes();
                        let slot = stack_slot(
                            builder,
                            &mir::Ty::Array {
                                elem: Box::new(mir::Ty::int(8)),
                                len: size,
                            },
                        );
                        let addr = builder.ins().stack_addr(types::I64, slot, 0);
                        sret_override = Some(addr);
                        let mut args = Vec::new();
                        if mir_ret.is_some() {
                            args.push(BlockArg::Value(addr));
                        }
                        args.extend(extra_args.iter().map(|v| BlockArg::Value(*v)));
                        (normal_target, args)
                    }
                    abi::RetLoc::Void => {
                        if mir_ret.is_some() {
                            let raw_block = builder.create_block();
                            trampoline = Some((raw_block, Vec::new(), result_val, extra_args));
                            (raw_block, Vec::new())
                        } else {
                            let args = extra_args.iter().map(|v| BlockArg::Value(*v)).collect();
                            (normal_target, args)
                        }
                    }
                    abi::RetLoc::Regs(pieces) => {
                        let direct = match &mir_ret {
                            Some(ty) => {
                                !ty.is_aggregate()
                                    && pieces.len() == 1
                                    && clif_ty(ty) == Some(pieces[0].1)
                            }
                            None => false,
                        };
                        if direct {
                            let mut args = vec![BlockArg::TryCallRet(0)];
                            args.extend(extra_args.iter().map(|v| BlockArg::Value(*v)));
                            (normal_target, args)
                        } else {
                            let raw_block = builder.create_block();
                            let mut raw_params = Vec::with_capacity(pieces.len());
                            for (_, ty) in pieces {
                                raw_params.push(builder.append_block_param(raw_block, *ty));
                            }
                            let edge = (0..raw_params.len() as u32)
                                .map(BlockArg::TryCallRet)
                                .collect();
                            trampoline = Some((raw_block, raw_params, result_val, extra_args));
                            (raw_block, edge)
                        }
                    }
                };
                let payload = self
                    .target
                    .call_conv()
                    .exception_payload_types(types::I64)
                    .len();
                let exn_args: Vec<BlockArg> = (0..payload as u32).map(|i| BlockArg::TryCallExn(i)).collect();
                let normal_call = BlockCall::new(normal_call_target, edge_args, &mut builder.func.dfg.value_lists);
                let unwind_call = BlockCall::new(unwind_target, exn_args, &mut builder.func.dfg.value_lists);
                let try_targets = Some(super::super::call::TryTargets { normal: normal_call, unwind: unwind_call });
                let ret_ty = sig.ret.clone();
                emit_call(
                    self,
                    builder,
                    clif,
                    func_ids,
                    extern_ids,
                    &HashMap::new(),
                    rt,
                    layouts,
                    extern_layouts,
                    target,
                    &callee_layout,
                    &args,
                    &Some(ret_ty),
                    None,
                    try_targets,
                    sret_override,
                );
                if let Some((raw_block, raw_params, result_val, extra)) = trampoline {
                    builder.switch_to_block(raw_block);
                    let mapped = self.map_call_results_values(
                        builder,
                        raw_params,
                        &callee_layout.ret,
                        None,
                        result_val,
                    );
                    let mut jump_args = Vec::with_capacity(1 + extra.len());
                    if result_val.is_some()
                        && let Some(v) = mapped
                    {
                        jump_args.push(BlockArg::Value(v));
                    }
                    jump_args.extend(extra.into_iter().map(BlockArg::Value));
                    builder.ins().jump(normal_target, &jump_args);
                }
                // try_call is a terminator: the next source block must force
                // a block switch.
                self.current = None;
                return;
            }
            mir::Terminator::Return { val } => {
                // Clone the piece list first: loading the value below
                // reborrows the self. Multi-piece returns (aggregates and
                // 128-bit scalar pairs) need piece handling either way.
                let ret_pieces = match &self.layout.ret {
                    abi::RetLoc::Regs(pieces) if val.is_some() && (self.func.sig.ret.is_aggregate() || pieces.len() > 1) => Some(pieces.clone()),
                    _ => None,
                };
                match &self.layout.ret {
                    abi::RetLoc::Sret => {
                        let slot = self.sret.expect("aggregate return needs an out-pointer");
                        let addr = self.operand(builder, val.expect("aggregate return needs a value"));
                        self.emit_copy(builder, slot, addr, self.func.sig.ret.size_bytes());
                        builder.ins().return_(&[]);
                    }
                    abi::RetLoc::Regs(_) if ret_pieces.is_some() => {
                        let pieces = ret_pieces.unwrap();
                        // Multi-piece scalars split one value; aggregates
                        // load each piece from the slot.
                        if pieces.len() > 1 && !self.func.sig.ret.is_aggregate() {
                            let v = self.operand(builder, val.unwrap());
                            let from = builder.func.dfg.value_type(v);
                            let outs = split_value(builder, v, from, pieces.len());
                            builder.ins().return_(&outs);
                        } else {
                            let addr = self.operand(builder, val.unwrap());
                            let mut outs = Vec::with_capacity(pieces.len());
                            for (off, ty) in pieces {
                                outs.push(builder.ins().load(ty, memflags::notrap(), addr, Offset32::new(off as i32)));
                            }
                            builder.ins().return_(&outs);
                        }
                    }
                    _ => {
                        // A zero-sized aggregate return crosses as nothing;
                        // its value is an address that is simply dropped.
                        if matches!(self.layout.ret, abi::RetLoc::Void) {
                            builder.ins().return_(&[]);
                        } else if let Some(v) = val {
                            let x = self.operand(builder, v);
                            // Non-x86 sub-int returns use W-register
                            // slots: widen the produced value to the slot
                            // width.
                            let from = builder.func.dfg.value_type(x);
                            let x = match &self.layout.ret {
                                abi::RetLoc::Regs(pieces) if pieces.len() == 1 && !from.is_float() && !pieces[0].1.is_float() => resize_int(builder, x, from, pieces[0].1),
                                _ => x,
                            };
                            builder.ins().return_(&[x]);
                        } else {
                            builder.ins().return_(&[]);
                        }
                    }
                }
            }
            mir::Terminator::Unreachable => {
                builder.ins().trap(TrapCode::user(1).expect("nonzero trap code"));
            }
        }
    }

    pub(crate) fn lower_branch_args(&mut self, builder: &mut FunctionBuilder, dest: mir::Block, args: &[mir::Value]) -> Vec<BlockArg> {
        let params = &self.func.blocks[dest].params;
        if params.len() != args.len() {
            panic!("branch arity mismatch");
        }
        args.iter().map(|a| BlockArg::Value(self.operand(builder, *a))).collect()
    }

    /// Any integer condition as an I8 test: nonzero is true.
    pub(crate) fn cond_value(&mut self, builder: &mut FunctionBuilder, cond: mir::Value) -> ClifValue {
        let x = self.operand(builder, cond);
        match &self.func.values[cond].ty {
            mir::Ty::Bool | mir::Ty::Int { bits: 1 } => x,
            mir::Ty::Int { .. } => builder.ins().icmp_imm_u(IntCC::NotEqual, x, 0),
            _ => panic!("branch condition must be an integer"),
        }
    }

    /// Switch the builder only when the target differs: re-switching the
    /// current block trips the builder's filled-check when setup code
    /// already emitted there.
    pub(crate) fn switch_to(&mut self, builder: &mut FunctionBuilder, target: ClifBlock) {
        if self.current != Some(target) {
            builder.switch_to_block(target);
            self.current = Some(target);
        }
    }
}
