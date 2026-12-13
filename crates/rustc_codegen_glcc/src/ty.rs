//! rustc layout -> glcc_mir type mapping.
//!
//! The mapping is layout-driven (not syntax-driven): scalars come from
//! `BackendRepr::Scalar`, pairs from `ScalarPair`, and everything else
//! from the layout's field shape. Field offsets are the layout's, so
//! the glcc type carries the exact rustc layout; backends then do
//! their usual ABI classification on it.
//!
//! Multi-variant enums are mapped to a synthetic struct: field 0 is
//! the tag (for `Direct` tag encodings), followed by every variant's
//! fields in variant order, each at its layout offset (variants
//! overlap, which glcc's offset-carrying structs allow). `mir.rs`
//! uses the same deterministic numbering (see [`enum_field_index`])
//! to address payload fields, so no side table is needed. `Niche`
//! tag encodings (e.g. `Option<&T>`) are rejected for now.

use rustc_abi::{
    BackendRepr, FieldIdx, FieldsShape, Float, Integer, Primitive, Scalar, TagEncoding,
    VariantIdx, Variants,
};

/// The primitive of a layout scalar (uninit scalars do not occur for
/// layout purposes; fall back to a byte).
fn prim_of(scalar: Scalar) -> Primitive {
    match scalar {
        Scalar::Initialized { value, .. } | Scalar::Union { value } => value,
    }
}
use rustc_middle::ty::layout::TyAndLayout;
use rustc_middle::ty::{self, Ty, TyCtxt};

use glcc_mir::{FloatKind, Ty as GTy};

use crate::ctx::Ctx;

/// Scalar primitive -> glcc type. `bool`/`char` are handled by the
/// caller (their layouts are plain `i8`/`i32` scalars).
pub fn scalar_ty(prim: Primitive) -> GTy {
    match prim {
        Primitive::Int(integer, _signed) => GTy::Int {
            bits: match integer {
                Integer::I8 => 8,
                Integer::I16 => 16,
                Integer::I32 => 32,
                Integer::I64 => 64,
                Integer::I128 => 128,
            },
        },
        Primitive::Float(f) => GTy::Float(match f {
            Float::F16 | Float::F16B => FloatKind::F16,
            Float::F32 => FloatKind::F32,
            Float::F64 => FloatKind::F64,
            Float::F128 | Float::PpcF128 => FloatKind::F128,
        }),
        Primitive::Pointer(_) => GTy::ptr(GTy::Void),
    }
}

/// Bits of an integer/pointer primitive.
pub fn scalar_bits(prim: Primitive) -> u32 {
    match prim {
        Primitive::Int(integer, _) => match integer {
            Integer::I8 => 8,
            Integer::I16 => 16,
            Integer::I32 => 32,
            Integer::I64 => 64,
            Integer::I128 => 128,
        },
        Primitive::Float(f) => match f {
            Float::F16 | Float::F16B => 16,
            Float::F32 => 32,
            Float::F64 => 64,
            Float::F128 | Float::PpcF128 => 128,
        },
        Primitive::Pointer(_) => 64,
    }
}

/// Whether a rustc type is a zero-sized type.
pub fn is_zst<'tcx>(ctx: &Ctx<'tcx>, ty: Ty<'tcx>) -> bool {
    ctx.layout_of(ty).map(|l| l.is_zst()).unwrap_or(false)
}

/// Intermediate layout result used while mapping (avoids threading
/// `Result` through every recursive field).
pub(crate) type TResult<T> = Result<T, String>;

/// Map a rustc type (via its layout) to a glcc type.
pub fn glcc_ty<'tcx>(ctx: &Ctx<'tcx>, ty: Ty<'tcx>) -> TResult<GTy> {
    if let Some(cached) = ctx.ty_cache.borrow().get(&ty) {
        return Ok(cached.clone());
    }
    {
        let mut depth = ctx.ty_depth.borrow_mut();
        *depth += 1;
        ctx.ty_stack.borrow_mut().push(format!("{ty}"));
        if *depth > 40 {
            let st = ctx.ty_stack.borrow();
            return Err(format!("type mapping recursion too deep:
{}", st.join("\n  ")));
        }
    }
    let layout = ctx.layout_of(ty)?;
    let mapped = map_layout(ctx, ty, &layout);
    {
        let mut depth = ctx.ty_depth.borrow_mut();
        *depth -= 1;
        ctx.ty_stack.borrow_mut().pop();
    }
    let mapped = mapped?;
    ctx.ty_cache.borrow_mut().insert(ty, mapped.clone());
    Ok(mapped)
}

/// Types whose MIR places project ADT/tuple fields even though
/// their layout repr is Scalar/ScalarPair/SimdVector (single-field
/// wrappers like `NonNull<T>`, tuples with ZST fields, transparent
/// SIMD wrappers like hashbrown's `Group`): these must map by
/// fields, not by repr.
fn has_projectable_fields<'tcx>(ty: Ty<'tcx>, layout: &TyAndLayout<'tcx>) -> bool {
    match &layout.fields {
        FieldsShape::Arbitrary { .. } | FieldsShape::Union(_) => {
            matches!(ty.kind(), ty::Adt(..) | ty::Tuple(_) | ty::Closure(..))
        }
        FieldsShape::Primitive => match ty.kind() {
            ty::Adt(def, _) => {
                !def.is_enum() && def.non_enum_variant().fields.len() == 1
            }
            ty::Tuple(fields) => fields.len() == 1,
            ty::Closure(..) => true,
            _ => false,
        },
        FieldsShape::Array { .. } => false,
    }
}

fn map_layout<'tcx>(ctx: &Ctx<'tcx>, ty: Ty<'tcx>, layout: &TyAndLayout<'tcx>) -> TResult<GTy> {
    // `bool` and `char` keep their dedicated glcc representations.
    if ty.is_bool() {
        return Ok(GTy::Bool);
    }
    if ty.is_char() {
        return Ok(GTy::Int { bits: 32 });
    }
    if matches!(layout.variants, Variants::Multiple { .. }) {
        return map_enum(ctx, ty, layout);
    }
    if matches!(ty.kind(), ty::Dynamic(..)) {
        // `dyn Trait` pointees are never loaded whole; the pair
        // shape only serves GEP stepping (which does not occur).
        return Ok(GTy::Struct {
            fields: vec![GTy::ptr(GTy::Void), GTy::ptr(GTy::Void)],
            offsets: vec![0, 8],
            size: 16,
        });
    }
    match layout.backend_repr {
        BackendRepr::Scalar(scalar) => {
            // Single-field wrappers and tuples with ZST fields
            // (e.g. `((), i32)`, `ManuallyDrop<T>`) have a scalar
            // repr but MIR still projects their ADT fields; map
            // the real fields so projections typecheck.
            if has_projectable_fields(ty, layout) {
                map_memory(ctx, ty, layout)
            } else {
                Ok(match prim_of(scalar) {
                    Primitive::Pointer(_) => GTy::ptr(GTy::Void),
                    other => scalar_ty(other),
                })
            }
        }
        BackendRepr::ScalarPair { a, b, b_offset } => {
            // Multi-variant enums with a scalar-pair repr still need
            // the synthetic enum struct so payload projections line
            // up; only route non-enums through the pair shortcut.
            if matches!(layout.variants, Variants::Multiple { .. }) {
                map_enum(ctx, ty, layout)
            } else if has_projectable_fields(ty, layout) {
                // ADTs/tuples with a scalar-pair repr: MIR field
                // projections use ADT field indices (which may skip
                // ZST fields or reorder), so map the real fields.
                // (Fat-pointer types also have Arbitrary-shaped
                // layouts, but their "fields" are synthetic and
                // self-referential — those take the pair shortcut.)
                map_memory(ctx, ty, layout)
            } else {
                Ok(GTy::Struct {
                    fields: vec![scalar_ty(prim_of(a)), scalar_ty(prim_of(b))],
                    offsets: vec![0, b_offset.bytes()],
                    size: layout.size.bytes(),
                })
            }
        }
        BackendRepr::SimdVector { element, count } => {
            if has_projectable_fields(ty, layout) {
                return map_memory(ctx, ty, layout);
            }
            let lanes = count.as_u32();
            let elem = scalar_ty(prim_of(element));
            // glcc vectors are exactly 128 bits; anything else is a
            // hard error rather than a silent mis-lowering.
            if elem.size_bytes() * lanes as u64 == 16 {
                Ok(GTy::Vector { elem: Box::new(elem), lanes })
            } else {
                Err(format!("unsupported SIMD vector shape for glcc: {ty} ({lanes} lanes)"))
            }
        }
        BackendRepr::SimdScalableVector { .. } => {
            Err(format!("unsupported scalable SIMD type for glcc: {ty}"))
        }
        BackendRepr::Memory { sized } => {
            // Unsized ADTs (a struct with a slice tail, e.g. the
            // array iterator's PolymorphicIter<[T]>) are never
            // loaded whole — only projected into — so mapping their
            // fields (with the layout's lower-bound size) is sound.
            // Truly unsized non-ADT types (dyn, slices handled
            // above) still fail here.
            if !sized
                && !matches!(ty.kind(), ty::Slice(_) | ty::Str | ty::Adt(..) | ty::Tuple(_))
            {
                return Err(format!("unsupported unsized type for glcc: {ty}"));
            }
            map_memory(ctx, ty, layout)
        }
    }
}

fn map_memory<'tcx>(ctx: &Ctx<'tcx>, ty: Ty<'tcx>, layout: &TyAndLayout<'tcx>) -> TResult<GTy> {
    if matches!(layout.variants, Variants::Multiple { .. }) {
        return map_enum(ctx, ty, layout);
    }
    if matches!(ty.kind(), ty::Dynamic(..)) {
        // `dyn Trait` pointees are never loaded whole; the pair
        // shape only serves GEP stepping (which does not occur).
        return Ok(GTy::Struct {
            fields: vec![GTy::ptr(GTy::Void), GTy::ptr(GTy::Void)],
            offsets: vec![0, 8],
            size: 16,
        });
    }
    match &layout.fields {
        FieldsShape::Primitive => {
            // Single-field wrappers (e.g. `NonNull<T>`) whose layout
            // is a bare scalar: still one projectable field at 0.
            let single = match ty.kind() {
                ty::Adt(def, _) => {
                    !def.is_enum() && def.non_enum_variant().fields.len() == 1
                }
                ty::Tuple(fields) => fields.len() == 1,
                ty::Closure(..) => true,
                _ => false,
            };
            if single {
                let fl = ctx.field_layout(layout, 0)?;
                let fty = glcc_ty(ctx, fl.ty)?;
                Ok(GTy::Struct {
                    fields: vec![fty],
                    offsets: vec![0],
                    size: layout.size.bytes(),
                })
            } else {
                Ok(GTy::Struct {
                    fields: vec![],
                    offsets: vec![],
                    size: layout.size.bytes(),
                })
            }
        }
        FieldsShape::Union(count) => {
            let mut fields = Vec::with_capacity(count.get());
            for i in 0..count.get() {
                let fl = ctx.field_layout(layout, i)?;
                fields.push(glcc_ty(ctx, fl.ty)?);
            }
            Ok(GTy::Struct {
                fields,
                offsets: vec![0; count.get()],
                size: layout.size.bytes(),
            })
        }
        FieldsShape::Array { stride: _, count } => {
            // Slices/strings arrive here with a huge count; the
            // element shape is what matters for projections, and
            // unsized loads of the slice itself never happen (fat
            // pointers are ScalarPair). Use the real count for
            // arrays, 0 for slices.
            let elem_layout = ctx.field_layout(layout, 0)?;
            let elem = glcc_ty(ctx, elem_layout.ty)?;
            let len = if matches!(ty.kind(), ty::Slice(_) | ty::Str) { 0 } else { *count };
            // str elements are u8.
            let elem = if matches!(ty.kind(), ty::Str) { GTy::Int { bits: 8 } } else { elem };
            Ok(GTy::Array { elem: Box::new(elem), len })
        }
        FieldsShape::Arbitrary { offsets, .. } => {
            let mut fields = Vec::with_capacity(offsets.len());
            let mut offs = Vec::with_capacity(offsets.len());
            for i in 0..offsets.len() {
                let fl = ctx.field_layout(layout, i)?;
                fields.push(glcc_ty(ctx, fl.ty)?);
                offs.push(offsets[FieldIdx::from_usize(i)].bytes());
            }
            Ok(GTy::Struct { fields, offsets: offs, size: layout.size.bytes() })
        }
    }
}

/// Synthetic glcc struct for a multi-variant enum (see module docs).
/// Direct encodings get a leading tag field; niche encodings have no
/// separate tag field (the tag lives inside the untagged variant's
/// niche field, which is one of the payload fields below).
fn map_enum<'tcx>(ctx: &Ctx<'tcx>, ty: Ty<'tcx>, layout: &TyAndLayout<'tcx>) -> TResult<GTy> {
    let Variants::Multiple { tag, tag_encoding, tag_field, variants } = &layout.variants else {
        unreachable!("map_enum on non-multiple layout");
    };
    let (def_id, args) = match ty.kind() {
        ty::Adt(def, args) => (def.did(), *args),
        _ => return Err(format!("multi-variant layout for non-ADT type {ty}")),
    };
    let _ = def_id;
    let tcx = ctx.tcx;
    let (mut fields, mut offsets) = match tag_encoding {
        TagEncoding::Direct => (
            vec![scalar_ty(prim_of(*tag))],
            vec![layout.fields.offset(tag_field.index()).bytes()],
        ),
        TagEncoding::Niche { .. } => (Vec::new(), Vec::new()),
    };
    for (v, variant) in variants.iter_enumerated() {
        let field_count = variant.field_offsets.len();
        for f in 0..field_count {
            let field_ty = {
                let adt_def = match ty.kind() {
                    ty::Adt(def, _) => *def,
                    _ => unreachable!(),
                };
                adt_def.variant(v).fields[FieldIdx::from_usize(f)].ty(tcx, args).skip_norm_wip()
            };
            let fl = ctx.layout_of(field_ty)?;
            fields.push(glcc_ty(ctx, fl.ty)?);
            offsets.push(variant.field_offsets[FieldIdx::from_usize(f)].bytes());
        }
    }
    Ok(GTy::Struct { fields, offsets, size: layout.size.bytes() })
}

/// Synthetic field index of a variant payload field (see module docs).
/// For non-enum places this is just the field index.
pub fn enum_field_index<'tcx>(
    layout: &TyAndLayout<'tcx>,
    variant: Option<VariantIdx>,
    field: usize,
) -> usize {
    match (&layout.variants, variant) {
        (Variants::Multiple { variants, tag_encoding, .. }, Some(variant)) => {
            // Direct encodings reserve field 0 for the tag.
            let mut idx = if matches!(tag_encoding, TagEncoding::Direct) { 1 } else { 0 };
            for (v, var) in variants.iter_enumerated() {
                if v == variant {
                    return idx + field;
                }
                idx += var.field_offsets.len();
            }
            unreachable!("variant {variant:?} not in layout")
        }
        _ => field,
    }
}

/// Where an enum's tag lives in its synthetic glcc struct.
#[derive(Debug, Clone, Copy)]
pub enum TagInfo {
    /// Tag in its own synthetic field 0 (Direct encoding).
    Direct { prim: Primitive, synth: usize },
    /// Tag inside the untagged variant's niche field (Niche encoding):
    /// variants in `niche_start..=niche_end` store
    /// `niche_start_value + (variant - niche_start)` there.
    Niche {
        prim: Primitive,
        synth: usize,
        untagged: VariantIdx,
        niche_start: VariantIdx,
        niche_end: VariantIdx,
        niche_start_value: u128,
    },
}

/// Tag location of a multi-variant enum layout, if any.
pub fn enum_tag<'tcx>(layout: &TyAndLayout<'tcx>) -> Option<TagInfo> {
    match &layout.variants {
        Variants::Multiple { tag, tag_encoding: TagEncoding::Direct, .. } => {
            Some(TagInfo::Direct { prim: prim_of(*tag), synth: 0 })
        }
        Variants::Multiple {
            tag,
            tag_encoding:
                TagEncoding::Niche { untagged_variant, niche_variants, niche_start },
            tag_field,
            variants,
        } => {
            let mut synth = tag_field.index();
            for (v, var) in variants.iter_enumerated() {
                if v == *untagged_variant {
                    break;
                }
                synth += var.field_offsets.len();
            }
            Some(TagInfo::Niche {
                prim: prim_of(*tag),
                synth,
                untagged: *untagged_variant,
                niche_start: niche_variants.start,
                niche_end: VariantIdx::from_usize(niche_variants.start.index() + niche_variants.clone().into_iter().count() - 1),
                niche_start_value: *niche_start,
            })
        }
        _ => None,
    }
}

/// Discriminant value for a variant (the value stored in the tag).
pub fn discriminant_value<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>, variant: VariantIdx) -> i128 {
    ty.discriminant_for_variant(tcx, variant).map(|d| d.val as i128).unwrap_or(0)
}

/// Truncate/extend an i128 discriminant to a tag width, sign-extended
/// back to i128 (matching glcc's canonical constants).
pub fn trunc_i128(value: i128, bits: u32) -> i128 {
    if bits >= 128 {
        return value;
    }
    if bits <= 1 {
        return (value as u128 & 1) as i128;
    }
    let truncated = value as u128 & ((1u128 << bits) - 1);
    let shift = 128 - bits;
    ((truncated << shift) as i128) >> shift
}
