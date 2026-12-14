//! MIR/frontend types → shokado types.
//!
//! MIR integers are signless, so every MIR integer canonicalizes to
//! a signed shokado integer; unsigned operations convert to the
//! unsigned twin around the op (see `lower`). `Ty::Bool` is shokado
//! `b32`. Structs keep their field order; a uniform object's type
//! (and everything nested in it) carries the std140 layout the
//! constant binding implies (bound structs themselves store no
//! layout — the verifier wants the layout on the buffer type).

use std::format;
use std::vec::Vec;

use glcc_mir::Ty as MirTy;

use crate::interface::{RegTy, Scalar};
use crate::sys::{Skd, Type};

/// Cache keyed by (mir type, bound): the same structural type must
/// intern to the same shokado type within one module build.
pub struct TypeCache {
    entries: Vec<(MirTy, bool, Type)>,
    /// Nominal struct names must be unique module-wide (the
    /// verifier rejects duplicates), so each distinct struct shape
    /// gets a fresh name.
    struct_counter: u32,
}

impl TypeCache {
    pub fn new() -> TypeCache {
        TypeCache { entries: Vec::new(), struct_counter: 0 }
    }

    pub fn mir_ty(&mut self, skd: &mut Skd, ty: &MirTy, bound: bool) -> Result<Type, String> {
        if let Some((_, _, t)) = self.entries.iter().find(|(t, b, _)| t == ty && *b == bound) {
            return Ok(*t);
        }
        let out = self.mir_ty_uncached(skd, ty, bound)?;
        self.entries.push((ty.clone(), bound, out));
        Ok(out)
    }

    fn mir_ty_uncached(&mut self, skd: &mut Skd, ty: &MirTy, bound: bool) -> Result<Type, String> {
        match ty {
            MirTy::Void => Ok(skd.void()),
            MirTy::Bool => skd.scalar("bool", 32),
            MirTy::Int { bits } => skd.scalar("sint", *bits),
            MirTy::Float(glcc_mir::ty::FloatKind::F32) => skd.scalar("float", 32),
            MirTy::Float(glcc_mir::ty::FloatKind::F64) => skd.scalar("float", 64),
            MirTy::Float(kind) => Err(format!("prism: no shokado type for float kind {kind:?}")),
            MirTy::Vector { elem, lanes } => {
                let elem_ty = self.mir_ty_uncached(skd, elem, bound)?;
                skd.vector(elem_ty, *lanes)
            }
            MirTy::Array { elem, len } => {
                if *len > 1_000_000 {
                    return Err("prism: array type too large".to_string());
                }
                let elem_ty = self.mir_ty_uncached(skd, elem, bound)?;
                skd.array(elem_ty, *len)
            }
            MirTy::Struct { fields, .. } => {
                let mut field_tys = Vec::with_capacity(fields.len());
                for f in fields {
                    field_tys.push(self.mir_ty_uncached(skd, f, bound)?);
                }
                let names: Vec<String> = fields.iter().enumerate().map(|(i, _)| format!("f{i}")).collect();
                let name_refs: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
                self.struct_counter += 1;
                let struct_name = format!("{}{}", if bound { "Bound" } else { "Agg" }, self.struct_counter);
                skd.struct_ty(
                    &struct_name,
                    &field_tys,
                    &name_refs,
                    if bound { "std140" } else { "none" },
                    false,
                )
            }
            MirTy::WideInt { .. } | MirTy::Ptr { .. } | MirTy::BuiltinVaList { .. } => {
                Err(format!("prism: no shokado type for {ty:?}"))
            }
        }
    }

    /// Unsigned twin of an integer (or vector-of-integer) type.
    pub fn mir_ty_unsigned(&mut self, skd: &mut Skd, ty: &MirTy) -> Result<Type, String> {
        match ty {
            MirTy::Int { bits } => skd.scalar("uint", *bits),
            MirTy::Vector { elem, lanes } => {
                let e = self.mir_ty_unsigned(skd, elem)?;
                skd.vector(e, *lanes)
            }
            _ => self.mir_ty(skd, ty, false),
        }
    }

    /// Signed twin (the canonical form) of an integer type.
    pub fn mir_ty_signed(&mut self, skd: &mut Skd, ty: &MirTy) -> Result<Type, String> {
        self.mir_ty(skd, ty, false)
    }
}

/// Shokado type of an interface leaf.
pub fn leaf_type(skd: &mut Skd, ty: RegTy) -> Result<Type, String> {
    match ty {
        RegTy::Scalar(s) => scalar_type(skd, s),
        RegTy::Vector { elem, lanes } => {
            let e = scalar_type(skd, elem)?;
            skd.vector(e, lanes as u32)
        }
    }
}

fn scalar_type(skd: &mut Skd, s: Scalar) -> Result<Type, String> {
    match s {
        Scalar::F32 => skd.scalar("float", 32),
        Scalar::Int { bits } => skd.scalar("sint", bits as u32),
    }
}

/// Flatten a MIR type to its scalar/vector leaves (structs and
/// arrays recurse in field/element order).
pub fn flatten_ty(ty: &MirTy, out: &mut Vec<MirTy>) -> Result<(), String> {
    match ty {
        MirTy::Struct { fields, .. } => {
            for f in fields {
                flatten_ty(f, out)?;
            }
            Ok(())
        }
        MirTy::Array { elem, len } => {
            if *len > 4096 {
                return Err("prism: aggregate too large to flatten".to_string());
            }
            for _ in 0..*len {
                flatten_ty(elem, out)?;
            }
            Ok(())
        }
        _ => {
            out.push(ty.clone());
            Ok(())
        }
    }
}

pub fn leaves_of(ty: &MirTy) -> Result<Vec<MirTy>, String> {
    let mut v = Vec::new();
    flatten_ty(ty, &mut v)?;
    Ok(v)
}

pub fn is_float_ty(ty: &MirTy) -> bool {
    match ty {
        MirTy::Float(_) => true,
        MirTy::Vector { elem, .. } => is_float_ty(elem),
        _ => false,
    }
}

pub fn is_bool_ty(ty: &MirTy) -> bool {
    matches!(ty, MirTy::Bool)
}
