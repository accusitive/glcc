//! Memory and aggregate lowering.
//!
//! Aggregate-typed values are stack-slot addresses throughout, so this
//! module owns the slot conventions: `Alloca` hands out a slot, aggregate
//! `Load`/`Store` copy through one, and `ExtractValue`/`InsertValue` walk
//! the layout baked into the MIR type. Volatile accesses go through the
//! fenced/atomic paths in [`super::super::mem`].

use cranelift_codegen::ir::immediates::Offset32;
use cranelift_codegen::ir::types;
use cranelift_codegen::ir::Value as ClifValue;
use cranelift_codegen::ir::InstBuilder;
use cranelift_frontend::FunctionBuilder;
use cranelift_module::{FuncId, Module};

use glcc_mir as mir;

use crate::memflags;
use crate::ty::clif_ty;
use super::super::*;

/// Byte offset and element type of one aggregate position: struct field
/// or array element by index.
pub(crate) fn field_offset(ty: &mir::Ty, index: u32) -> (u64, mir::Ty) {
    match ty {
        mir::Ty::Struct { fields, .. } => {
            let offsets = mir::struct_field_offsets(ty);
            let slot = index as usize;
            if slot >= fields.len() {
                panic!("extract step out of range");
            }
            (offsets[slot], fields[slot].clone())
        }
        mir::Ty::Array { elem, .. } => (u64::from(index) * elem.size_bytes(), elem.as_ref().clone()),
        mir::Ty::WideInt { .. } => {
            if index >= ty.limb_count() {
                panic!("limb index out of range");
            }
            (u64::from(index) * u64::from(mir::ty::LIMB_BITS / 8), ty.limb_ty(index))
        }
        _ => panic!("extract step into scalar"),
    }
}

impl<'m> Body<'m> {
    pub(super) fn emit_alloca(
        &mut self,
        builder: &mut FunctionBuilder,
        pointee: &mir::Ty,
        count: u64,
        result: Option<mir::Value>,
    ) -> ClifValue {
        let size = pointee.size_bytes().checked_mul(count).expect("alloca size overflow");
        let slot = stack_slot(
            builder,
            &mir::Ty::Array {
                elem: Box::new(mir::Ty::int(8)),
                len: size,
            },
        );
        if let Some(result) = result {
            self.slots.insert(result, slot);
        }
        builder.ins().stack_addr(types::I64, slot, 0)
    }

    pub(super) fn emit_load(
        &mut self,
        builder: &mut FunctionBuilder,
        addr: mir::Value,
        flags: &mir::MemFlags,
        result_ty: &Option<mir::Ty>,
    ) -> ClifValue {
        // This Cranelift has no volatile memory flag: a plain Clif load is
        // fair game for alias analysis (RLE, forwarding). Volatile MIR
        // accesses lower to atomic ops instead, which the analysis never
        // rewrites; see `volatile_load`.
        let x = self.addr_operand(builder, addr);
        let Some(mir_ty) = result_ty.clone() else {
            panic!("load needs a result type");
        };
        if mir_ty.is_aggregate() {
            self.emit_copy_to_slot(builder, &mir_ty, x, flags.volatile)
        } else {
            let ty = clif_ty(&mir_ty).unwrap_or_else(|| panic!("load of non-scalar type {mir_ty:?}"));
            if flags.volatile {
                volatile_load(builder, ty, x)
            } else {
                builder.ins().load(ty, memflags::notrap(), x, Offset32::new(0))
            }
        }
    }

    pub(super) fn emit_store(
        &mut self,
        builder: &mut FunctionBuilder,
        addr: mir::Value,
        val: mir::Value,
        flags: &mir::MemFlags,
    ) {
        let dst = self.addr_operand(builder, addr);
        let src = self.operand(builder, val);
        let mir_ty = self.func.values[val].ty.clone();
        if mir_ty.is_aggregate() {
            self.emit_transfer(builder, dst, src, mir_ty.size_bytes(), flags.volatile);
        } else {
            let ty = clif_ty(&mir_ty).unwrap_or_else(|| panic!("store of non-scalar type {mir_ty:?}"));
            if flags.volatile {
                volatile_store(builder, ty, src, dst);
            } else {
                builder.ins().store(memflags::notrap(), src, dst, Offset32::new(0));
            }
        }
    }

    pub(super) fn emit_gep(
        &mut self,
        builder: &mut FunctionBuilder,
        base: mir::Value,
        indices: &[mir::GepIndex],
        result_ty: &Option<mir::Ty>,
    ) -> ClifValue {
        let base_addr = self.addr_operand(builder, base);
        let mir::Ty::Ptr { pointee, .. } = self.func.values[base].ty.clone() else {
            panic!("gep base is not a pointer");
        };
        let addr = self.gep_addr(builder, base_addr, &pointee, indices);
        // A `__ptr32` result keeps its narrow width in the value.
        let want = result_clif(result_ty);
        let got = builder.func.dfg.value_type(addr);
        if got == want { addr } else { builder.ins().ireduce(want, addr) }
    }

    /// Address arithmetic for one GEP: constant steps fold to one
    /// displacement, dynamic array indices scale and accumulate.
    pub(crate) fn gep_addr(
        &mut self,
        builder: &mut FunctionBuilder,
        base: ClifValue,
        pointee: &mir::Ty,
        indices: &[mir::GepIndex],
    ) -> ClifValue {
        let mut ty = pointee.clone();
        let mut fixed: i64 = 0;
        let mut dynamic: Vec<ClifValue> = Vec::new();
        for index in indices {
            match index {
                mir::GepIndex::Field(i) => {
                    let mir::Ty::Struct { fields, .. } = &ty else {
                        panic!("field step into non-struct");
                    };
                    let offsets = mir::struct_field_offsets(&ty);
                    let slot = *i as usize;
                    if slot >= fields.len() {
                        panic!("field step out of range");
                    }
                    fixed += offsets[slot] as i64;
                    ty = fields[slot].clone();
                }
                mir::GepIndex::ConstIndex(k) => match &ty {
                    mir::Ty::Array { elem, .. } => {
                        fixed += (*k * elem.size_bytes()) as i64;
                        ty = elem.as_ref().clone();
                    }
                    // Element step over a pointed-to scalar: `p++` scales
                    // by the pointee size, not by bytes.
                    mir::Ty::Int { .. } | mir::Ty::Float(_) | mir::Ty::Bool | mir::Ty::Ptr { .. } | mir::Ty::WideInt { .. } => {
                        fixed += (*k * ty.size_bytes()) as i64;
                    }
                    _ => panic!("constant step into aggregate"),
                },
                mir::GepIndex::Index(v) => {
                    let (scale, next) = match &ty {
                        mir::Ty::Array { elem, .. } => (elem.size_bytes(), elem.as_ref().clone()),
                        // Pointer arithmetic over a single element.
                        mir::Ty::Int { .. } | mir::Ty::Float(_) | mir::Ty::Bool | mir::Ty::Ptr { .. } | mir::Ty::WideInt { .. } => (ty.size_bytes(), ty.clone()),
                        _ => panic!("dynamic step into aggregate"),
                    };
                    let idx = self.operand(builder, *v);
                    // C indices are signed (`p[-1]` walks backwards), so
                    // narrow values sign-extend like GCC's `movslq`. (MIR
                    // integers carry no signedness; an unsigned index above
                    // 2^31 would mis-step, but such indices don't occur
                    // while negative ones are common.)
                    let wide = match clif_ty(&self.func.values[*v].ty) {
                        Some(t) if t.bytes() < 8 => builder.ins().sextend(types::I64, idx),
                        Some(t) if t.bytes() == 8 => idx,
                        _ => panic!("dynamic gep index must fit in 64 bits"),
                    };
                    let scaled = if scale == 1 { wide } else { builder.ins().imul_imm_u(wide, scale as i64) };
                    dynamic.push(scaled);
                    ty = next;
                }
            }
        }
        let mut addr = base;
        if fixed != 0 {
            addr = builder.ins().iadd_imm_u(addr, fixed);
        }
        for scaled in dynamic {
            addr = builder.ins().iadd(addr, scaled);
        }
        addr
    }

    pub(super) fn emit_extract_value(&mut self, builder: &mut FunctionBuilder, agg: mir::Value, index: u32) -> ClifValue {
        let addr = self.operand(builder, agg);
        let mir_ty = self.func.values[agg].ty.clone();
        let (off, elem) = field_offset(&mir_ty, index);
        match clif_ty(&elem) {
            Some(ty) => {
                let addr = if off == 0 { addr } else { builder.ins().iadd_imm_u(addr, off as i64) };
                atomic_load_value(builder, ty, addr)
            }
            // Nested aggregates address into the base slot.
            None => if off == 0 { addr } else { builder.ins().iadd_imm_u(addr, off as i64) },
        }
    }

    pub(super) fn emit_insert_value(&mut self, builder: &mut FunctionBuilder, agg: mir::Value, elem: mir::Value, index: u32) -> ClifValue {
        let base = self.operand(builder, agg);
        let val = self.operand(builder, elem);
        let mir_ty = self.func.values[agg].ty.clone();
        let (off, elem_ty) = field_offset(&mir_ty, index);
        let slot = stack_slot(builder, &mir_ty);
        let dst = builder.ins().stack_addr(types::I64, slot, 0);
        if !self.is_undef(agg) {
            self.emit_copy(builder, dst, base, mir_ty.size_bytes());
        }
        if elem_ty.is_aggregate() {
            self.emit_memcpy_offset(builder, dst, off, val, elem_ty.size_bytes());
        } else {
            builder.ins().store(memflags::notrap(), val, dst, Offset32::new(off as i32));
        }
        dst
    }

    pub(super) fn emit_memcpy_inst(&mut self, builder: &mut FunctionBuilder, dst: mir::Value, src: mir::Value, len: u64) {
        let d = self.addr_operand(builder, dst);
        let s = self.addr_operand(builder, src);
        self.emit_copy(builder, d, s, len);
    }

    pub(super) fn emit_memset(&mut self, builder: &mut FunctionBuilder, dst: mir::Value, byte: u8, len: u64) {
        let d = self.addr_operand(builder, dst);
        // Splat the byte across 8-byte stores, then mop up the tail.
        let splat = (byte as u64).wrapping_mul(0x0101010101010101);
        let wide = builder.ins().iconst(types::I64, splat as i64);
        let words = len / 8;
        for i in 0..words {
            builder.ins().store(memflags::notrap(), wide, d, Offset32::new((i * 8) as i32));
        }
        let fill = builder.ins().iconst(types::I8, byte as i64);
        for i in (words * 8)..len {
            builder.ins().store(memflags::notrap(), fill, d, Offset32::new(i as i32));
        }
    }

    pub(super) fn emit_global_addr<M: Module>(
        &mut self,
        builder: &mut FunctionBuilder,
        clif: &mut M,
        global: mir::Global,
        data_ids: &std::collections::HashMap<mir::Global, cranelift_module::DataId>,
        tls_data: &std::collections::HashSet<mir::Global>,
    ) -> ClifValue {
        let id = data_ids[&global];
        let gv = clif.declare_data_in_func(id, builder.func);
        // Thread-local storage addresses through the TLS descriptor
        // (`elf_gd` model, like the foreign-variadic trampoline); plain
        // globals use the absolute symbol value.
        if tls_data.contains(&global) {
            builder.ins().tls_value(types::I64, gv)
        } else {
            builder.ins().symbol_value(types::I64, gv)
        }
    }

    pub(super) fn emit_func_addr<M: Module>(
        &mut self,
        builder: &mut FunctionBuilder,
        clif: &mut M,
        func: mir::Func,
        func_ids: &std::collections::HashMap<mir::Func, FuncId>,
    ) -> ClifValue {
        let id = func_ids[&func];
        let funcref = clif.declare_func_in_func(id, builder.func);
        builder.ins().func_addr(types::I64, funcref)
    }

    pub(super) fn emit_extern_addr<M: Module>(
        &mut self,
        builder: &mut FunctionBuilder,
        clif: &mut M,
        target: mir::Extern,
        extern_ids: &std::collections::HashMap<mir::Extern, FuncId>,
    ) -> ClifValue {
        let id = extern_ids[&target];
        let funcref = clif.declare_func_in_func(id, builder.func);
        builder.ins().func_addr(types::I64, funcref)
    }
}
