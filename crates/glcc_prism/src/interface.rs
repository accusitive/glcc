//! The shader interface: entry point, interface leaves, uniforms,
//! samplers — built from the validated [`Sema`](glcc_frontend::sema::Sema).
//!
//! Entry points take and return interface structs whose leaves carry
//! `[[prism::semantic(NAME)]]`; inputs flatten to one leaf per
//! semantic in declaration order and outputs likewise. Semantics map
//! to shokado bindings ([`leaf_input_binding`] /
//! [`leaf_output_binding`]): vertex inputs are attributes numbered in
//! declaration order, varyings are locations from the shared
//! semantic table, `POSITION` outputs are the position builtin,
//! fragment `COLORn` outputs are color bindings, and a fragment
//! `POSITION` input is the frag-coord context parameter.
//!
//! Uniforms and samplers are file-scope globals by name; their
//! shokado types come from the prepared MIR globals at lowering
//! time (shokado owns std140 layout for constant bindings).
//! Samplers get binding slots in declaration order.

use std::format;
use std::string::{String, ToString};
use std::vec::Vec;

use glcc_frontend::lexer::Interner;
use glcc_frontend::parse::{PrismStage, Ty};
use glcc_frontend::sema::{BindingKind, DeclId, Sema, StructId};

use crate::sys::Binding;

/// One scalar kind an interface leaf can carry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scalar {
    F32,
    Int { bits: u8 },
}

impl Scalar {
    pub fn i32() -> Scalar {
        Scalar::Int { bits: 32 }
    }
}

/// Leaf register type: scalar or 2/3/4-lane vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegTy {
    Scalar(Scalar),
    Vector { elem: Scalar, lanes: u8 },
}

/// One flattened interface leaf.
#[derive(Debug, Clone)]
pub struct InterfaceLeaf {
    pub semantic: String,
    pub ty: RegTy,
    /// Fragment `POSITION` inputs ride the frag-coord context
    /// parameter instead of a regular signature parameter.
    pub context: bool,
}

/// A host-set uniform object (a file-scope `[[prism::uniform]]`).
#[derive(Debug, Clone)]
pub struct UniformVar {
    pub name: String,
}

/// A host-bound combined texture+sampler.
#[derive(Debug, Clone)]
pub struct SamplerVar {
    pub name: String,
}

/// The interface of one shader program.
#[derive(Debug, Clone)]
pub struct Interface {
    pub stage: Stage,
    pub entry: String,
    pub inputs: Vec<InterfaceLeaf>,
    pub outputs: Vec<InterfaceLeaf>,
    pub uniforms: Vec<UniformVar>,
    pub samplers: Vec<SamplerVar>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Vertex,
    Fragment,
}

impl Stage {
    pub fn shokado_name(self) -> &'static str {
        match self {
            Stage::Vertex => "Vertex",
            Stage::Fragment => "Fragment",
        }
    }
}

impl Interface {
    pub fn uniform_by_name(&self, name: &str) -> Option<u32> {
        self.uniforms.iter().position(|u| u.name == name).map(|i| i as u32)
    }

    pub fn sampler_by_name(&self, name: &str) -> Option<u32> {
        self.samplers.iter().position(|s| s.name == name).map(|i| i as u32)
    }
}

/// Build the interface of the (single) entry point of a validated
/// prism translation unit.
pub fn build(sema: &Sema, interner: &Interner) -> Result<Interface, String> {
    let (name, stage, param_tys, ret_ty) = find_entry(sema, interner)?;
    let stage = match stage {
        PrismStage::Vertex => Stage::Vertex,
        PrismStage::Fragment => Stage::Fragment,
    };
    let mut interface = Interface {
        stage,
        entry: name,
        inputs: Vec::new(),
        outputs: Vec::new(),
        uniforms: Vec::new(),
        samplers: Vec::new(),
    };
    for param in &param_tys {
        flatten_interface(sema, interner, param, &mut interface.inputs)?;
    }
    flatten_interface(sema, interner, &ret_ty, &mut interface.outputs)?;
    for leaf in &mut interface.inputs {
        leaf.context = stage == Stage::Fragment && is_position_semantic(&leaf.semantic);
        if leaf.context
            && !matches!(leaf.ty, RegTy::Vector { elem: Scalar::F32, lanes: 4 })
        {
            return Err("prism: fragment input POSITION must be a float4".to_string());
        }
    }
    collect_resources(sema, interner, &mut interface)?;
    Ok(interface)
}

fn find_entry(sema: &Sema, interner: &Interner) -> Result<(String, PrismStage, Vec<Ty>, Ty), String> {
    let mut found: Option<(String, PrismStage, Vec<Ty>, Ty)> = None;
    for (id, attrs) in &sema.prism_attrs {
        let Some(stage) = attrs.stage else { continue };
        let binding = &sema.decls[id.0 as usize];
        if binding.kind != BindingKind::Func {
            return Err("prism entry point attributes must be on functions".to_string());
        }
        let name = name_of(sema, interner, id.0);
        if found.is_some() {
            return Err(format!(
                "multiple prism entry points ('{}' and '{}'): one entry point per shader",
                found.as_ref().unwrap().0,
                name
            ));
        }
        let Ty::Func { ret, params, .. } = binding.ty.unqualified() else {
            return Err(format!("'{name}' is not a function"));
        };
        found = Some((
            name,
            stage,
            params.iter().map(|p| p.unqualified().clone()).collect(),
            ret.unqualified().clone(),
        ));
    }
    found.ok_or_else(|| "no prism entry point: a shader needs [[prism::vertex]] or [[prism::fragment]]".to_string())
}

fn name_of(sema: &Sema, interner: &Interner, decl: u32) -> String {
    sema.decls[decl as usize]
        .name
        .map(|n| interner.resolve(n).unwrap_or("?").to_string())
        .unwrap_or_else(|| "?".to_string())
}

fn flatten_interface(sema: &Sema, interner: &Interner, ty: &Ty, out: &mut Vec<InterfaceLeaf>) -> Result<(), String> {
    match ty.unqualified() {
        Ty::Void => Ok(()),
        Ty::Struct(id) => flatten_struct(sema, interner, *id, out),
        _ => Err("interface types must be structs".to_string()),
    }
}

fn flatten_struct(sema: &Sema, interner: &Interner, id: StructId, out: &mut Vec<InterfaceLeaf>) -> Result<(), String> {
    let def = &sema.structs[id.0 as usize];
    for member in &def.members {
        match member.ty.unqualified() {
            Ty::Struct(inner) if member.name.is_none() => flatten_struct(sema, interner, *inner, out)?,
            _ => {
                let semantic = member
                    .prism
                    .semantic
                    .map(|s| interner.resolve(s).unwrap_or("?").to_string())
                    .ok_or_else(|| "interface member without a semantic".to_string())?;
                out.push(InterfaceLeaf {
                    semantic,
                    ty: interface_reg_ty(&member.ty)?,
                    context: false,
                });
            }
        }
    }
    Ok(())
}

fn interface_reg_ty(ty: &Ty) -> Result<RegTy, String> {
    if let Ty::Vector { elem, len } = ty.unqualified() {
        if *len < 2 || *len > 4 {
            return Err("interface vectors are 2/3/4 lanes".to_string());
        }
        return Ok(RegTy::Vector {
            elem: leaf_scalar(elem)?,
            lanes: *len as u8,
        });
    }
    Ok(RegTy::Scalar(leaf_scalar(ty)?))
}

fn leaf_scalar(ty: &Ty) -> Result<Scalar, String> {
    Ok(match ty.unqualified() {
        Ty::Float => Scalar::F32,
        Ty::Bool | Ty::Char | Ty::SignedChar => Scalar::Int { bits: 32 },
        Ty::UnsignedChar => Scalar::Int { bits: 32 },
        Ty::Short => Scalar::Int { bits: 32 },
        Ty::UnsignedShort => Scalar::Int { bits: 32 },
        Ty::Int | Ty::UnsignedInt => Scalar::i32(),
        Ty::BitInt { width, .. } if *width <= 32 => Scalar::i32(),
        _ => return Err("unsupported interface leaf type".to_string()),
    })
}

fn collect_resources(sema: &Sema, interner: &Interner, interface: &mut Interface) -> Result<(), String> {
    for (index, binding) in sema.decls.iter().enumerate() {
        let attrs = match sema.prism_attrs.get(&DeclId(index as u32)) {
            Some(attrs) => *attrs,
            None => continue,
        };
        if attrs.stage.is_some() || !attrs.uniform {
            continue;
        }
        if binding.kind != BindingKind::Var {
            return Err("[[prism::uniform]] must mark a file-scope object".to_string());
        }
        interface.uniforms.push(UniformVar { name: name_of(sema, interner, index as u32) });
    }
    for decl in sema.decls.iter() {
        if decl.kind != BindingKind::Var || !(decl.tentative || decl.defined) {
            continue;
        }
        if !sema.is_prism_sampler_ty(&decl.ty, interner) {
            continue;
        }
        let name = decl
            .name
            .map(|n| interner.resolve(n).unwrap_or("?").to_string())
            .unwrap_or_else(|| "?".to_string());
        interface.samplers.push(SamplerVar { name });
    }
    Ok(())
}

/// Split a semantic into its upper-cased name and trailing number
/// (`TEXCOORD12` → `("TEXCOORD", 12)`).
pub fn parse_semantic(semantic: &str) -> (String, u32) {
    let trimmed = semantic.trim();
    let split = trimmed.trim_end_matches(|c: char| c.is_ascii_digit()).len();
    let (name, digits) = trimmed.split_at(split);
    (name.to_ascii_uppercase(), digits.parse().unwrap_or(0))
}

pub fn is_position_semantic(semantic: &str) -> bool {
    matches!(parse_semantic(semantic).0.as_str(), "POSITION" | "VPOS" | "SV_POSITION")
}

fn varying_location(semantic: &str) -> Result<u32, String> {
    let (name, index) = parse_semantic(semantic);
    let location = match name.as_str() {
        "TEXCOORD" if index < 8 => index,
        "COLOR" if index < 8 => 8 + index,
        "NORMAL" => 16,
        "TANGENT" => 17,
        "BINORMAL" => 18,
        "BLENDWEIGHT" => 19,
        "BLENDINDICES" => 20,
        "PSIZE" => 21,
        "FOG" => 22,
        "DEPTH" => 23,
        _ => {
            return Err(format!(
                "prism: unsupported varying semantic '{semantic}' (known: TEXCOORDn, COLORn, NORMAL, TANGENT, BINORMAL, BLENDWEIGHT, BLENDINDICES, PSIZE, FOG, DEPTH)"
            ));
        }
    };
    Ok(location)
}

/// Shokado binding of one regular (non-context) input leaf.
pub fn leaf_input_binding(stage: Stage, index: u32, leaf: &InterfaceLeaf) -> Result<Binding, String> {
    Ok(match stage {
        // Vertex attributes are laid out by declaration order: the
        // host's input layout is order-based, as in HLSL.
        Stage::Vertex => Binding::kind("attribute", index),
        Stage::Fragment => Binding::kind("location", varying_location(&leaf.semantic)?).flat_if_int(leaf),
    })
}

/// Shokado binding of one output leaf.
pub fn leaf_output_binding(stage: Stage, leaf: &InterfaceLeaf) -> Result<Binding, String> {
    let (name, index) = parse_semantic(&leaf.semantic);
    Ok(match stage {
        Stage::Vertex => match name.as_str() {
            "POSITION" | "SV_POSITION" => {
                if !matches!(leaf.ty, RegTy::Vector { elem: Scalar::F32, lanes: 4 }) {
                    return Err("prism: vertex output POSITION must be a float4".to_string());
                }
                Binding::builtin("position")
            }
            _ => Binding::kind("location", varying_location(&leaf.semantic)?).flat_if_int(leaf),
        },
        Stage::Fragment => match name.as_str() {
            "COLOR" if index < 8 => Binding::kind("color", index),
            "SV_TARGET" if index < 8 => Binding::kind("color", index),
            "DEPTH" if matches!(leaf.ty, RegTy::Scalar(Scalar::F32)) => Binding::builtin("depth"),
            _ => {
                return Err(format!(
                    "prism: fragment output semantic '{}' is not COLORn or DEPTH",
                    leaf.semantic
                ));
            }
        },
    })
}

trait FlatIfInt {
    fn flat_if_int(self, leaf: &InterfaceLeaf) -> Binding;
}

impl FlatIfInt for Binding {
    fn flat_if_int(self, leaf: &InterfaceLeaf) -> Binding {
        // Non-float varyings are flat by default in shokado's model.
        match leaf.ty {
            RegTy::Scalar(Scalar::Int { .. }) | RegTy::Vector { elem: Scalar::Int { .. }, .. } => {
                self.flat()
            }
            _ => self,
        }
    }
}
