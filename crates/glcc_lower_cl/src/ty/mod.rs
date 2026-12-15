use cranelift_codegen::ir::types::{self, Type};
use cranelift_codegen::ir::{AbiParam, Signature};

use glcc_mir as mir;

/// Scalar MIR type to Clif type. Aggregates have no Clif type: they cross
/// as addressed memory (see [`LoweredSig`]), so this returns
/// `None` for them and callers handle the memory path.
pub fn clif_ty(ty: &mir::Ty) -> Option<Type> {
    match ty {
        mir::Ty::Void => None,
        mir::Ty::WasmGcStruct { .. } | mir::Ty::WasmGcArray { .. } | mir::Ty::WasmGcRef { .. } => panic!("WasmGC types/instructions are only supported by the wasm backend"),
        mir::Ty::Bool => Some(types::I8),
        mir::Ty::Int { bits } => Some(match bits {
            0..=8 => types::I8,
            9..=16 => types::I16,
            17..=32 => types::I32,
            33..=64 => types::I64,
            _ => types::I128,
        }),
        mir::Ty::Float(kind) => Some(match kind {
            mir::FloatKind::F16 => types::I16,
            mir::FloatKind::F32 => types::F32,
            mir::FloatKind::F64 => types::F64,
            mir::FloatKind::F80 | mir::FloatKind::F128 => types::F128,
        }),
        // Addresses are 64 bits unless MSVC's `__ptr32` narrowed them.
        mir::Ty::Ptr { bits, .. } => Some(if *bits <= 32 { types::I32 } else { types::I64 }),
        // MSVC's `va_list` is a plain 8-byte pointer and loads and
        // stores like one. SysV's array-of-tag `va_list` never crosses
        // as a value (only its address does).
        mir::Ty::BuiltinVaList { size, .. } if *size == 8 => Some(types::I64),
        mir::Ty::BuiltinVaList { .. } => panic!("va_list has no value type"),
        mir::Ty::Vector { elem, lanes } => Some(match (elem.as_ref(), *lanes) {
            (mir::Ty::Int { bits: 8 }, 16) => types::I8X16,
            (mir::Ty::Int { bits: 16 }, 8) => types::I16X8,
            (mir::Ty::Int { bits: 32 }, 4) => types::I32X4,
            (mir::Ty::Int { bits: 64 }, 2) => types::I64X2,
            (mir::Ty::Float(mir::FloatKind::F32), 4) => types::F32X4,
            (mir::Ty::Float(mir::FloatKind::F64), 2) => types::F64X2,
            _ => panic!("vector {elem:?} x {lanes} has no Clif lowering"),
        }),
        mir::Ty::Array { .. } | mir::Ty::Struct { .. } | mir::Ty::WideInt { .. } => None,
    }
}

/// How aggregates cross the Clif boundary. There is deliberately no ABI
/// cleverness here: aggregates always travel by address. Scalar params and
/// returns map directly; an aggregate return becomes a hidden caller-
/// provided out-pointer prepended to the params.
pub struct LoweredSig {
    pub sig: Signature,
    /// Clif param index of each MIR param (`None` never occurs: every MIR
    /// param, scalar or aggregate, takes exactly one Clif slot).
    pub param_slots: Vec<usize>,
    /// Some when the MIR return is an aggregate: index of the hidden
    /// out-pointer param holding it.
    pub sret_slot: Option<usize>,
    /// Clif type of a scalar MIR return, if any.
    pub scalar_ret: Option<Type>,
}

pub fn lower_sig(sig: &mir::Signature) -> LoweredSig {
    if sig.variadic {
        panic!("variadic MIR functions have no Clif lowering");
    }
    let mut out = Signature::new(cranelift_codegen::isa::CallConv::SystemV);
    let mut param_slots = Vec::with_capacity(sig.params.len());
    let mut sret_slot = None;
    if sig.ret.is_aggregate() {
        sret_slot = Some(out.params.len());
        out.params.push(AbiParam::new(types::I64));
    }
    for param in &sig.params {
        param_slots.push(out.params.len());
        match clif_ty(param) {
            Some(ty) => out.params.push(AbiParam::new(ty)),
            // Aggregate params arrive as a pointer to caller memory.
            None => out.params.push(AbiParam::new(types::I64)),
        }
    }
    let scalar_ret = if sig.ret.is_void() || sig.ret.is_aggregate() {
        None
    } else {
        Some(clif_ty(&sig.ret).expect("scalar MIR return has a Clif type"))
    };
    if let Some(ty) = scalar_ret {
        out.returns.push(AbiParam::new(ty));
    }
    LoweredSig {
        sig: out,
        param_slots,
        sret_slot,
        scalar_ret,
    }
}

#[cfg(test)]
mod tests;
