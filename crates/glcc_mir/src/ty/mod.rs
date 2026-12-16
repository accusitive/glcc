use smallvec::SmallVec;

/// Scalar float kinds. Integer sign lives on the operation, not the type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FloatKind {
    /// IEEE binary16 (`_Float16`). No backend lowers it directly: the
    /// `LegalizeFloat16` pass rewrites its operations into runtime
    /// calls and its values into 16-bit integers before codegen.
    F16,
    F32,
    F64,
    /// 80-bit extended carrier (x86-64 `long double`), held as 16 bytes.
    F80,
    /// IEEE-754 quadruple (aarch64/riscv64 `long double`, `__float128`).
    F128,
}

/// Width of one limb in a [`Ty::WideInt`]. Also the largest integer the
/// backend lowers natively (with [`MAX_SCALAR_INT_BITS`]).
pub const LIMB_BITS: u32 = 64;

/// Integers wider than this stay [`Ty::Int`]: Cranelift handles them as
/// scalar `i128` values. Anything wider is legalized to [`Ty::WideInt`].
pub const MAX_SCALAR_INT_BITS: u32 = 128;

/// Middle IR type. Scalars mirror Cranelift 1:1; aggregates are structural
/// so optimizations see through them instead of opaque byte blobs.
///
/// Structs carry their C layout: `offsets` is the byte offset of each
/// field and `size` the padded total, both from the frontend layout.
/// Field indices stay 1:1 with members (no explicit pad fields), so
/// every `Field(i)` step keeps meaning member `i` while sizes, strides,
/// and offsets agree with C.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Ty {
    Void,
    Bool,
    Int {
        bits: u32,
    },
    /// An integer wider than [`MAX_SCALAR_INT_BITS`], after
    /// legalization. It is an aggregate: its in-memory and SSA
    /// representation is a little-endian sequence of [`LIMB_BITS`]-bit
    /// limbs, so every arithmetic operation has been rewritten to limb
    /// operations by the legalization pass. `bits` keeps the integer's
    /// storage width (a multiple of 8), so sizes and pointer arithmetic
    /// match the pre-legalization [`Ty::Int`] exactly.
    WideInt {
        bits: u32,
    },
    Float(FloatKind),
    /// Code or data address. `pointee` is structural, not a runtime check.
    /// `bits` is the pointer's own width (MSVC `__ptr32`/`__ptr64`); on
    /// every supported target the ordinary width is 64.
    Ptr {
        pointee: Box<Ty>,
        bits: u32,
    },
    /// C `va_list`: opaque at MIR level, sized per target at lowering.
    /// Only addressable, never loaded by value; manipulated through
    /// the `Va*` instructions.
    BuiltinVaList {
        size: u64,
        align: u64,
    },
    /// A SIMD vector of scalar lanes, first-class in SSA: it lives in a
    /// register, not memory, so it is neither scalar nor aggregate. Only
    /// the 128-bit shapes [`Ty::vector`] accepts exist; produced by the
    /// vectorizer, never by a frontend.
    Vector {
        elem: Box<Ty>,
        lanes: u32,
    },
    Array {
        elem: Box<Ty>,
        len: u64,
    },
    Struct {
        fields: Vec<Ty>,
        offsets: Vec<u64>,
        size: u64,
    },
    /// WasmGC struct heap type: the layout of a GC-managed object.
    /// Never a value type by itself — objects are referenced
    /// through [`Ty::WasmGcRef`]. Only the wasm backend can
    /// materialize it (per the `WasmGc` naming: native targets
    /// have no GC heap, and their backends panic on it).
    WasmGcStruct {
        /// Nominal identity: 0 is anonymous (structural identity);
        /// positive ids distinguish layout-identical types (e.g.
        /// distinct Java classes), which matters for ref.test.
        id: u32,
        fields: Vec<Ty>,
    },
    /// WasmGC array heap type; see [`Ty::WasmGcStruct`].
    WasmGcArray {
        id: u32,
        elem: Box<Ty>,
    },
    /// WasmGC reference: a (possibly null) reference to a heap
    /// object of `heap` kind. The only GC type that flows as an
    /// SSA value.
    WasmGcRef {
        heap: WasmGcHeapTy,
        nullable: bool,
    },
}

/// Heap kind of a [`Ty::WasmGcRef`]. Abstract kinds use the
/// WebAssembly GC spec's negative codes; `StructOf`/`ArrayOf`
/// carry the concrete heap type (structural identity — the wasm
/// backend deduplicates them into type-section indices).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum WasmGcHeapTy {
    Func,
    Extern,
    Any,
    Eq,
    I31,
    Array,
    Struct,
    None,
    NoFunc,
    NoExtern,
    StructOf(Box<Ty>),
    ArrayOf(Box<Ty>),
}

impl Ty {
    pub fn int(bits: u32) -> Self {
        Ty::Int { bits }
    }

    pub fn ptr(pointee: Ty) -> Self {
        Ty::Ptr {
            pointee: Box::new(pointee),
            bits: 64,
        }
    }

    pub fn ptr_bits(pointee: Ty, bits: u32) -> Self {
        Ty::Ptr { pointee: Box::new(pointee), bits }
    }

    /// Anonymous WasmGC struct heap type (id 0, structural).
    pub fn wasm_gc_struct(fields: Vec<Ty>) -> Self {
        Ty::WasmGcStruct { id: 0, fields }
    }

    /// Nominal WasmGC struct heap type: `id` distinguishes it
    /// from layout-identical types.
    pub fn wasm_gc_struct_named(id: u32, fields: Vec<Ty>) -> Self {
        Ty::WasmGcStruct { id, fields }
    }

    /// Anonymous WasmGC array heap type over `elem`.
    pub fn wasm_gc_array(elem: Ty) -> Self {
        Ty::WasmGcArray { id: 0, elem: Box::new(elem) }
    }

    /// Nominal WasmGC array heap type over `elem`.
    pub fn wasm_gc_array_named(id: u32, elem: Ty) -> Self {
        Ty::WasmGcArray { id, elem: Box::new(elem) }
    }

    /// Non-null WasmGC reference to `heap`.
    pub fn wasm_gc_ref(heap: WasmGcHeapTy) -> Self {
        Ty::WasmGcRef { heap, nullable: false }
    }

    /// Nullable WasmGC reference to `heap`.
    pub fn wasm_gc_ref_null(heap: WasmGcHeapTy) -> Self {
        Ty::WasmGcRef { heap, nullable: true }
    }

    /// Total width in bits of every [`Ty::Vector`] (one xmm register).
    pub const VECTOR_BITS: u32 = 128;

    /// A SIMD vector of `lanes` `elem` lanes. Only the shapes the backend
    /// lowers natively are accepted: an integer or `f32`/`f64` element and
    /// a lane count filling exactly one 128-bit vector.
    pub fn vector(elem: Ty, lanes: u32) -> Self {
        let lane_bits = match &elem {
            Ty::Int { bits } => *bits,
            Ty::Float(FloatKind::F32) => 32,
            Ty::Float(FloatKind::F64) => 64,
            other => panic!("vector lane type {other:?} is not an integer or f32/f64"),
        };
        if lanes == 0 || !lanes.is_power_of_two() || lane_bits * lanes != Self::VECTOR_BITS {
            panic!("{lanes} x {lane_bits} vector lanes do not fill a 128-bit vector");
        }
        Ty::Vector { elem: Box::new(elem), lanes }
    }

    /// A prism vector shape: f32 or i32 lanes, two/three/four of them.
    /// The vectorizer's 128-bit invariant ([`Ty::vector`]) does not
    /// apply here: prism lowers first-class `float2`/`float3`/`float4`
    /// types, which SPIR-V models natively and the shader ISAs pack
    /// into 4-wide registers.
    pub fn vector_shape(elem: Ty, lanes: u32) -> Self {
        match (&elem, lanes) {
            (Ty::Float(FloatKind::F32), 2..=4) | (Ty::Int { bits: 32 }, 2..=4) => {}
            _ => panic!("prism vector shapes are 2/3/4 lanes of f32 or i32, got {lanes} x {elem:?}"),
        }
        Ty::Vector { elem: Box::new(elem), lanes }
    }

    /// Element type and lane count of a vector, or `None`.
    pub fn as_vector(&self) -> Option<(&Ty, u32)> {
        match self {
            Ty::Vector { elem, lanes } => Some((elem, *lanes)),
            _ => None,
        }
    }

    /// Width in bits of a pointer type, `None` for anything else.
    pub fn ptr_width(&self) -> Option<u32> {
        match self {
            Ty::Ptr { bits, .. } => Some(*bits),
            _ => None,
        }
    }

    pub fn is_void(&self) -> bool {
        matches!(self, Ty::Void)
    }

    pub fn is_aggregate(&self) -> bool {
        matches!(self, Ty::Array { .. } | Ty::Struct { .. } | Ty::WideInt { .. })
    }

    pub fn is_wide_int(&self) -> bool {
        matches!(self, Ty::WideInt { .. })
    }

    /// Number of [`LIMB_BITS`]-sized limbs in a wide integer.
    pub fn limb_count(&self) -> u32 {
        match self {
            Ty::WideInt { bits } => (*bits).div_ceil(LIMB_BITS),
            _ => panic!("limb count of a non-wide integer"),
        }
    }

    /// Type of limb `index`: a full-width limb everywhere but a
    /// trailing partial one, which holds the remaining
    /// `bits % LIMB_BITS` bits. A width that divides evenly gives every
    /// limb a full width.
    pub fn limb_ty(&self, index: u32) -> Ty {
        let Ty::WideInt { bits } = self else {
            panic!("limb type of a non-wide integer");
        };
        let remaining = bits - index * LIMB_BITS;
        Ty::Int { bits: remaining.min(LIMB_BITS) }
    }

    pub fn is_scalar(&self) -> bool {
        matches!(self, Ty::Bool | Ty::Int { .. } | Ty::Float(_) | Ty::Ptr { .. })
    }

    /// Byte size under LP64 (signed `char`), matching the frontend target
    /// assumptions. Structs pack without padding here; lowering inserts
    /// alignment padding when computing field offsets.
    pub fn size_bytes(&self) -> u64 {
        match self {
            Ty::Void => 0,
            Ty::Bool => 1,
            Ty::Int { bits } => ((*bits).max(8) / 8) as u64,
            Ty::WideInt { bits } => ((*bits).max(8) / 8) as u64,
            Ty::Float(k) => match k {
                FloatKind::F16 => 2,
                FloatKind::F32 => 4,
                FloatKind::F64 => 8,
                FloatKind::F80 | FloatKind::F128 => 16,
            },
            Ty::Ptr { bits, .. } => (*bits as u64).max(8) / 8,
            Ty::BuiltinVaList { size, .. } => *size,
            Ty::Vector { elem, lanes } => elem.size_bytes() * (*lanes as u64),
            Ty::Array { elem, len } => elem.size_bytes() * len,
            Ty::Struct { size, .. } => *size,
            // GC heap types are never sized as values; report a
            // layout-flavored size so stray size queries stay
            // total (the wasm backend rejects them as values).
            Ty::WasmGcStruct { fields, .. } => fields.iter().map(|f| f.size_bytes()).sum(),
            Ty::WasmGcArray { elem, .. } => elem.size_bytes(),
            Ty::WasmGcRef { .. } => 8,
        }
    }
}

/// Function signature: parameter types plus return, with C variadics noted
/// so the inliner refuses them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Signature {
    pub params: Vec<Ty>,
    pub ret: Ty,
    pub variadic: bool,
    /// The first parameter is the hidden out-pointer of a by-value
    /// aggregate return (EDG spells it explicitly when the class has a
    /// copy constructor). It travels in the ABI's struct-return
    /// location (x8 on AAPCS64, the first GP register elsewhere).
    pub sret: bool,
}

impl Signature {
    pub fn new(params: Vec<Ty>, ret: Ty) -> Self {
        Signature {
            params,
            ret,
            variadic: false,
            sret: false,
        }
    }

    /// One step of a GEP through this type: field selection into structs,
    /// constant or value indexing into arrays (bounds are unchecked here,
    /// verified at lowering). A constant or dynamic step over a pointed-
    /// to scalar is pointer arithmetic over a single element.
    pub fn gep_step(ty: &Ty, index: &GepIndex) -> Option<Ty> {
        match (ty, index) {
            (Ty::Struct { fields, .. }, GepIndex::Field(i)) => fields.get(*i as usize).cloned(),
            (Ty::Array { elem, .. }, GepIndex::Index(_) | GepIndex::ConstIndex(_)) => Some(elem.as_ref().clone()),
            (Ty::Int { .. } | Ty::Float(_) | Ty::Bool | Ty::Ptr { .. }, GepIndex::ConstIndex(_)) => Some(ty.clone()),
            (Ty::Int { .. } | Ty::Float(_) | Ty::Bool | Ty::Ptr { .. }, GepIndex::Index(_)) => Some(ty.clone()),
            (Ty::WideInt { .. }, GepIndex::ConstIndex(_) | GepIndex::Index(_)) => Some(ty.clone()),
            _ => None,
        }
    }
}

/// One GEP navigation step over an aggregate.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum GepIndex {
    Field(u32),
    Index(super::ir::Value),
    ConstIndex(u64),
}

/// Byte offset of each field under its C layout, stored on the type
/// by lowering from the frontend layout.
pub fn struct_field_offsets(ty: &Ty) -> Vec<u64> {
    match ty {
        Ty::Struct { offsets, .. } => offsets.clone(),
        _ => panic!("field offsets of non-struct"),
    }
}

/// Dense field layout from member types alone: per-field natural
/// alignment, no trailing padding. Only for contexts with no frontend
/// layout (demos, tests, and the incomplete-struct fallback in type
/// lowering); production paths use the stored C layout above.
pub fn dense_field_offsets(fields: &[Ty]) -> Vec<u64> {
    let mut offsets = Vec::with_capacity(fields.len());
    let mut off = 0u64;
    for f in fields {
        let align = ty_align(f).max(1);
        off = off.next_multiple_of(align);
        offsets.push(off);
        off += f.size_bytes();
    }
    offsets
}

/// Natural alignment mirror used for field layout: primitives by
/// width (capped at 16), pointers at 8, aggregates by their strictest
/// member. Shared with lowering so structural sizes agree.
pub fn ty_align(ty: &Ty) -> u64 {
    match ty {
        Ty::Void | Ty::Bool => 1,
        Ty::Int { bits } => ((*bits).max(8) / 8).min(16) as u64,
        // `_BitInt` storage only aligns to 8 past the first 8-byte unit,
        // even when the object spans several of them (clang does the
        // same), so a wide value never demands 16-byte alignment.
        Ty::WideInt { bits } => ((*bits).max(8) / 8).min(8) as u64,
        Ty::Float(k) => match k {
            FloatKind::F16 => 2,
            FloatKind::F32 => 4,
            FloatKind::F64 => 8,
            // Quad and x87 extended both align to 16 bytes.
            FloatKind::F128 | FloatKind::F80 => 16,
        },
        Ty::Ptr { bits, .. } => ((*bits as u64).max(8) / 8).min(16),
        Ty::WasmGcStruct { fields, .. } => fields.iter().map(ty_align).max().unwrap_or(1),
        Ty::WasmGcArray { elem, .. } => ty_align(elem),
        Ty::WasmGcRef { .. } => 8,
        Ty::BuiltinVaList { align, .. } => *align,
        // A vector is a C object when a struct or array contains one,
        // and it keeps its full-width (capped at 16-byte) alignment, as
        // the GNU vector extension specifies.
        Ty::Vector { elem, lanes } => (elem.size_bytes() * (*lanes as u64)).clamp(1, 16),
        Ty::Array { elem, .. } => ty_align(elem),
        Ty::Struct { fields, .. } => fields.iter().map(ty_align).max().unwrap_or(1),
    }
}

/// Flat operand list for display and use-counting.
pub fn gep_index_operands(idx: &[GepIndex]) -> SmallVec<[super::ir::Value; 4]> {
    idx.iter()
        .filter_map(|i| match i {
            GepIndex::Index(v) => Some(*v),
            _ => None,
        })
        .collect()
}

#[cfg(test)]
mod tests;
