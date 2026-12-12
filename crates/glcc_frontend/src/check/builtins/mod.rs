//! The declarative catalog of compiler builtins.
//!
//! Every builtin the compiler knows by name lives here as one
//! [`BuiltinSpec`] row: the canonical spelling plus aliases, an optional
//! fixed prototype, a [`Guard`] controlling when the builtin applies,
//! and a [`BuiltinClass`] tag naming what the frontend or the lowerer
//! does with it. The parser's implicit-prototype table, the checker's
//! inline handlers, and `glcc_lower_mir`'s call lowering all dispatch
//! through [`builtin_spec`] / [`builtin_class`] instead of matching raw
//! name strings.
//!
//! Rows are compile-time data. Names that follow a systematic grammar
//! (the typed overflow family, Clang's `__builtin_elementwise_*`, the
//! `_InterlockedCompareExchange*` prefixes, and the x86
//! `__builtin_ia32_*` intrinsics) are recognized by [`builtin_class`]
//! from their spelling; the x86 intrinsic table lives in the `ia32`
//! submodule.

use alloc::{boxed::Box, vec::Vec};

use super::*;

pub(super) mod ia32;

/// A const-constructible type description. `Ty` owns boxes and vectors,
/// so it cannot sit in a `static`; rows describe types with this and
/// materialize them through [`TySpec::ty`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TySpec {
    Void,
    Bool,
    Char,
    SignedChar,
    UnsignedChar,
    Short,
    UnsignedShort,
    Int,
    UnsignedInt,
    Long,
    UnsignedLong,
    LongLong,
    UnsignedLongLong,
    Int128,
    UnsignedInt128,
    Float,
    Double,
    LongDouble,
    Float128,
    BuiltinVaList,
    /// An unqualified pointer to the given type.
    Ptr(&'static TySpec),
    /// A pointer to a `const`-qualified pointee (`const void *`).
    ConstPtr(&'static TySpec),
    Complex(&'static TySpec),
    Vector(&'static TySpec, u32),
}

impl TySpec {
    /// Materialize the parsed type this spec describes.
    pub fn ty(&self) -> Ty {
        match self {
            TySpec::Void => Ty::Void,
            TySpec::Bool => Ty::Bool,
            TySpec::Char => Ty::Char,
            TySpec::SignedChar => Ty::SignedChar,
            TySpec::UnsignedChar => Ty::UnsignedChar,
            TySpec::Short => Ty::Short,
            TySpec::UnsignedShort => Ty::UnsignedShort,
            TySpec::Int => Ty::Int,
            TySpec::UnsignedInt => Ty::UnsignedInt,
            TySpec::Long => Ty::Long,
            TySpec::UnsignedLong => Ty::UnsignedLong,
            TySpec::LongLong => Ty::LongLong,
            TySpec::UnsignedLongLong => Ty::UnsignedLongLong,
            TySpec::Int128 => Ty::Int128,
            TySpec::UnsignedInt128 => Ty::UnsignedInt128,
            TySpec::Float => Ty::Float,
            TySpec::Double => Ty::Double,
            TySpec::LongDouble => Ty::LongDouble,
            TySpec::Float128 => Ty::Float128,
            TySpec::BuiltinVaList => Ty::BuiltinVaList,
            TySpec::Ptr(to) => Ty::Pointer {
                qualifiers: TypeQualifiers::empty(),
                size: PtrSize::Default,
                pointee: Box::new(to.ty()),
            },
            TySpec::ConstPtr(to) => Ty::Pointer {
                qualifiers: TypeQualifiers::empty(),
                size: PtrSize::Default,
                pointee: Box::new(Ty::qualified(TypeQualifiers::CONST, to.ty())),
            },
            TySpec::Complex(inner) => Ty::Complex(Box::new(inner.ty())),
            TySpec::Vector(elem, len) => Ty::Vector {
                elem: Box::new(elem.ty()),
                len: *len,
            },
        }
    }
}

/// A fixed prototype: return type, parameter types, and the variadic
/// flag. The implicit declaration is always prototyped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Proto {
    pub ret: TySpec,
    pub params: &'static [TySpec],
    pub variadic: bool,
}

impl Proto {
    /// Materialize the prototype the way the checker's implicit
    /// declarations expect it.
    pub fn instantiate(&self) -> (Ty, Vec<Ty>, bool) {
        (self.ret.ty(), self.params.iter().map(TySpec::ty).collect(), self.variadic)
    }
}

/// When a builtin applies. A same-named user declaration with the wrong
/// shape disables the builtin, like GCC.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Guard {
    /// Always applies to a function call.
    Always,
    /// Only in prism mode (`-fprism`).
    Prism,
    /// Only when the callee is a function with exactly this many
    /// parameters.
    Arity(usize),
    /// Prism mode and exactly this many parameters.
    PrismArity(usize),
}

impl Guard {
    /// Whether the guard passes. `arity` is the callee's parameter count
    /// (or `None` when the callee's type is not a function type).
    pub fn allows(self, prism: bool, arity: Option<usize>) -> bool {
        match self {
            Guard::Always => true,
            Guard::Prism => prism,
            Guard::Arity(n) => arity == Some(n),
            Guard::PrismArity(n) => prism && arity == Some(n),
        }
    }
}

/// Which floating-point classification a `FpClass` node computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FpPredicate {
    IsNan,
    /// `__builtin_isinf`: `1` for either infinity, like the `isinf`
    /// macro.
    IsInf,
    /// `__builtin_isinf_sign`: `1` for `+inf`, `-1` for `-inf`, `0`
    /// otherwise (what `<math.h>`'s `isinf` macro expands to).
    IsInfSign,
    /// `__builtin_isfinite`: `1` for anything but NaN and infinities.
    IsFinite,
    /// `__builtin_isnormal`: `1` for finite nonzero values that are not
    /// subnormal.
    IsNormal,
    /// `__builtin_signbit`: the sign bit, so `-0.0` counts.
    SignBit,
}

/// Which two-operand floating-point comparison a `FpCmp` node
/// computes. All are ordered comparisons (false on NaN operands)
/// except `IsUnordered`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FpCmpPred {
    IsUnordered,
    IsLessGreater,
    IsLess,
    IsGreater,
    IsLessEqual,
    IsGreaterEqual,
}

/// Which GCC overflow builtin an `Overflow` node computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverflowOp {
    Add,
    Sub,
    Mul,
}

/// A single-instruction lowering performed by `glcc_lower_mir`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScalarKind {
    Abs,
    Clz,
    Ctz,
    Ffs,
    Clrsb,
    Parity,
    Popcnt,
    Copysign,
    Bswap,
    Ceil,
    Floor,
    Trap,
    Sync,
    /// prism (`-fprism`) lane-wise float minimum.
    Min,
    /// prism (`-fprism`) lane-wise float maximum.
    Max,
    /// prism (`-fprism`) square root (declared by prism.h as `sqrtf`).
    Sqrt,
}

/// A `va_*` builtin lowered to a dedicated MIR operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VaKind {
    Start,
    End,
    Copy,
    /// MSVC's `vadefs.h` spells `va_start` as `__va_start(&ap, x)`:
    /// the list is passed by pointer.
    MsvcStart,
}

/// A `<complex.h>` accessor lowered directly off the components.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComplexKind {
    Real,
    Imag,
    Conj,
    Abs,
}

/// A NaN/infinity constructor folded to a constant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FpConstKind {
    Nan,
    Inf,
}

/// A prism shader builtin expanded to vector operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrismKind {
    Splat,
    Min,
    Max,
    Abs,
    Mul4x4,
}

/// Which `__builtin_elementwise_*` operation a call names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElementwiseKind {
    AddSat,
    SubSat,
    Min,
    Max,
    Sqrt,
}

/// A builtin the checker expands into its own node instead of checking
/// like a declared function call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckedKind {
    Await,
    /// `__builtin_clzg`/`__builtin_ctzg`; `ctz` picks the direction.
    Clz {
        ctz: bool,
    },
    Rotate {
        left: bool,
    },
    ConstantP,
    ObjectSize,
    FpClass(FpPredicate),
    FpCmp(FpCmpPred),
    FpClassify,
    ClassifyType,
    ChooseExpr,
    Shuffle,
    ShuffleVector,
    ConvertVector,
    NontemporalStore,
    Elementwise(ElementwiseKind),
    Prefetch,
    Alloca,
    FrameAddress {
        returns_address: bool,
    },
    /// `__builtin_extract_return_addr`: identity on x86 (no return
    /// address signing); retypes the operand like a cast.
    ExtractReturnAddr,
    Overflow {
        op: OverflowOp,
        typed: Option<TySpec>,
    },
    /// A PowerPC AltiVec `__builtin_vec_*` intrinsic (see `AltivecOp`).
    Altivec(AltivecOp),
}

/// Which AltiVec operation a `__builtin_vec_*` call names. The
/// checker (`gnu.rs`) validates shapes and folds constant lanes /
/// selectors into the node's aux list; the lowerer maps each op to
/// MIR vector operations (native VMX forms where they exist).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AltivecOp {
    Add,
    Sub,
    Madd,
    Nmsub,
    And,
    Andc,
    Or,
    Xor,
    Nor,
    Abs,
    Min,
    Max,
    /// Scalar splat (`vec_splats` on a scalar, `vec_splat` 1-arg).
    Splat,
    /// Splat lane `aux[0]` of a vector to all lanes.
    SplatVec,
    /// `vec_promote(scalar, lane)`: scalar at one lane, zeros else.
    Promote,
    /// `vec_extract(v, lane)`.
    Extract,
    /// `vec_insert(scalar, v, lane)`.
    Insert,
    /// `vec_perm(a, b, sel)`: aux carries the 16 selector bytes.
    Perm,
    /// `vec_sel(a, b, mask)`.
    Sel,
    /// `vec_sld(a, b, n)`: aux carries the 16 selector bytes.
    Sld,
    MergeH,
    MergeL,
    CmpGt,
    CmpGe,
    CmpEq,
    /// `vec_ctf`: integer vector to float (round-nearest inherent).
    CtF,
    /// `vec_cts`: float to signed int, round-to-nearest-even.
    CtS,
    /// `vec_ctu`: float to unsigned int, round-to-nearest-even.
    CtU,
    Ceil,
    Floor,
    Round,
    Trunc,
    /// `vec_sl(v, scalar count)`.
    Sl,
    /// `vec_sr(v, scalar count)`.
    Sr,
    /// `vec_sll(v, vector count)`.
    Sll,
    /// `vec_srl(v, vector count)`.
    Srl,
    /// `vec_sra(v, vector count)`.
    Sra,
    /// `vec_lvsl(addr)`.
    Lvsl,
    /// `vec_lvsr(addr)`.
    Lvsr,
    /// `vec_ld(offset, ptr)`: unaligned 16-byte load.
    Ld,
    /// `vec_st(v, offset, ptr)`: unaligned 16-byte store.
    St,
    /// `__builtin_altivec_vspltis{b,h,w}(imm)`: immediate splat;
    /// aux carries the signed immediate.
    SplatI,
}

/// What a builtin is, independent of its spelling. The frontend and the
/// lowerer both switch on this.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuiltinClass {
    /// The checker builds a dedicated node; lowerers consume the node.
    Checked(CheckedKind),
    /// `glcc_lower_mir` emits one machine operation.
    Scalar(ScalarKind),
    /// `glcc_lower_mir` emits a dedicated `va_*` MIR operation.
    Va(VaKind),
    /// `glcc_lower_mir` reads the complex components directly.
    Complex(ComplexKind),
    /// `glcc_lower_mir` folds to a floating-point constant.
    FpConst(FpConstKind),
    /// `glcc_lower_mir` expands a prism shader operation.
    Prism(PrismKind),
    /// A byte-order reversal; the checker expands it and the lowerer
    /// still recognizes the spelling as a scalar byte swap.
    Bswap { bits: u16 },
    /// MSVC's `_InterlockedCompareExchange*` family.
    MsvcInterlockedCmpxchg,
    /// A GCC x86 `__builtin_ia32_*` intrinsic, looked up in `ia32`.
    Ia32,
}

/// One row of the catalog.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuiltinSpec {
    /// Canonical spelling, also used in diagnostics where one spelling
    /// stands for a family.
    pub name: &'static str,
    /// Other spellings with the same prototype, guard, and class.
    pub aliases: &'static [&'static str],
    pub class: BuiltinClass,
    pub guard: Guard,
    /// The implicit prototype, when the spelling is one GCC declares
    /// implicitly. Names that only exist as header declarations (or are
    /// checked inline) leave this `None` so the parser does not declare
    /// them behind the user's back.
    pub prototype: Option<Proto>,
}

const fn row(name: &'static str, aliases: &'static [&'static str], class: BuiltinClass, guard: Guard) -> BuiltinSpec {
    BuiltinSpec {
        name,
        aliases,
        class,
        guard,
        prototype: None,
    }
}

#[allow(clippy::too_many_arguments)]
const fn proto(name: &'static str, aliases: &'static [&'static str], class: BuiltinClass, guard: Guard, ret: TySpec, params: &'static [TySpec], variadic: bool) -> BuiltinSpec {
    BuiltinSpec {
        name,
        aliases,
        class,
        guard,
        prototype: Some(Proto { ret, params, variadic }),
    }
}

/// The catalog. Add a builtin by adding one row here, then (only if it
/// needs new behavior) extend the matching class dispatcher.
#[rustfmt::skip]
pub static BUILTINS: &[BuiltinSpec] = &[
    // ---- <stdarg.h> and MSVC's spelling ----
    proto("__builtin_va_start", &["__builtin_c23_va_start"], BuiltinClass::Va(VaKind::Start), Guard::Always, TySpec::Void, &[TySpec::BuiltinVaList], true),
    proto("__builtin_va_end", &[], BuiltinClass::Va(VaKind::End), Guard::Always, TySpec::Void, &[TySpec::BuiltinVaList], false),
    proto("__builtin_va_copy", &[], BuiltinClass::Va(VaKind::Copy), Guard::Always, TySpec::Void, &[TySpec::BuiltinVaList, TySpec::BuiltinVaList], false),
    row("__va_start", &[], BuiltinClass::Va(VaKind::MsvcStart), Guard::Always),
    // ---- type queries ----
    proto("__builtin_object_size", &["__builtin_dynamic_object_size"], BuiltinClass::Checked(CheckedKind::ObjectSize), Guard::Always, TySpec::UnsignedLong, &[TySpec::Ptr(&TySpec::Void), TySpec::Int], false),
    row("__builtin_constant_p", &[], BuiltinClass::Checked(CheckedKind::ConstantP), Guard::Always),
    row("__builtin_classify_type", &[], BuiltinClass::Checked(CheckedKind::ClassifyType), Guard::Always),
    // ---- bit counts, parity, and sign-bit counts ----
    proto("__builtin_clz", &[], BuiltinClass::Scalar(ScalarKind::Clz), Guard::Always, TySpec::Int, &[TySpec::UnsignedInt], false),
    proto("__builtin_clzl", &[], BuiltinClass::Scalar(ScalarKind::Clz), Guard::Always, TySpec::Int, &[TySpec::UnsignedLong], false),
    proto("__builtin_clzll", &[], BuiltinClass::Scalar(ScalarKind::Clz), Guard::Always, TySpec::Int, &[TySpec::UnsignedLongLong], false),
    proto("__builtin_ctz", &[], BuiltinClass::Scalar(ScalarKind::Ctz), Guard::Always, TySpec::Int, &[TySpec::UnsignedInt], false),
    proto("__builtin_ctzl", &[], BuiltinClass::Scalar(ScalarKind::Ctz), Guard::Always, TySpec::Int, &[TySpec::UnsignedLong], false),
    proto("__builtin_ctzll", &[], BuiltinClass::Scalar(ScalarKind::Ctz), Guard::Always, TySpec::Int, &[TySpec::UnsignedLongLong], false),
    proto("__builtin_ffs", &[], BuiltinClass::Scalar(ScalarKind::Ffs), Guard::Always, TySpec::Int, &[TySpec::UnsignedInt], false),
    proto("__builtin_ffsl", &[], BuiltinClass::Scalar(ScalarKind::Ffs), Guard::Always, TySpec::Int, &[TySpec::UnsignedLong], false),
    proto("__builtin_ffsll", &[], BuiltinClass::Scalar(ScalarKind::Ffs), Guard::Always, TySpec::Int, &[TySpec::UnsignedLongLong], false),
    proto("__builtin_popcount", &[], BuiltinClass::Scalar(ScalarKind::Popcnt), Guard::Always, TySpec::Int, &[TySpec::UnsignedInt], false),
    proto("__builtin_popcountl", &[], BuiltinClass::Scalar(ScalarKind::Popcnt), Guard::Always, TySpec::Int, &[TySpec::UnsignedLong], false),
    proto("__builtin_popcountll", &[], BuiltinClass::Scalar(ScalarKind::Popcnt), Guard::Always, TySpec::Int, &[TySpec::UnsignedLongLong], false),
    proto("__builtin_clrsb", &[], BuiltinClass::Scalar(ScalarKind::Clrsb), Guard::Always, TySpec::Int, &[TySpec::Int], false),
    proto("__builtin_clrsbl", &[], BuiltinClass::Scalar(ScalarKind::Clrsb), Guard::Always, TySpec::Int, &[TySpec::Long], false),
    proto("__builtin_clrsbll", &[], BuiltinClass::Scalar(ScalarKind::Clrsb), Guard::Always, TySpec::Int, &[TySpec::LongLong], false),
    proto("__builtin_parity", &[], BuiltinClass::Scalar(ScalarKind::Parity), Guard::Always, TySpec::Int, &[TySpec::UnsignedInt], false),
    proto("__builtin_parityl", &[], BuiltinClass::Scalar(ScalarKind::Parity), Guard::Always, TySpec::Int, &[TySpec::UnsignedLong], false),
    proto("__builtin_parityll", &[], BuiltinClass::Scalar(ScalarKind::Parity), Guard::Always, TySpec::Int, &[TySpec::UnsignedLongLong], false),
    // ---- type-generic bit operations the checker expands ----
    row("__builtin_clzg", &[], BuiltinClass::Checked(CheckedKind::Clz { ctz: false }), Guard::Always),
    row("__builtin_ctzg", &[], BuiltinClass::Checked(CheckedKind::Clz { ctz: true }), Guard::Always),
    row("__builtin_stdc_rotate_left", &[], BuiltinClass::Checked(CheckedKind::Rotate { left: true }), Guard::Always),
    row("__builtin_stdc_rotate_right", &[], BuiltinClass::Checked(CheckedKind::Rotate { left: false }), Guard::Always),
    // ---- byte swaps ----
    proto("__builtin_bswap16", &[], BuiltinClass::Bswap { bits: 16 }, Guard::Always, TySpec::UnsignedShort, &[TySpec::UnsignedShort], false),
    proto("__builtin_bswap32", &[], BuiltinClass::Bswap { bits: 32 }, Guard::Always, TySpec::UnsignedInt, &[TySpec::UnsignedInt], false),
    proto("__builtin_bswap64", &[], BuiltinClass::Bswap { bits: 64 }, Guard::Always, TySpec::UnsignedLongLong, &[TySpec::UnsignedLongLong], false),
    row("_byteswap_ushort", &["_byteswap_ulong", "_byteswap_uint64"], BuiltinClass::Scalar(ScalarKind::Bswap), Guard::Always),
    // ---- copysign ----
    proto("__builtin_copysign", &[], BuiltinClass::Scalar(ScalarKind::Copysign), Guard::Arity(2), TySpec::Double, &[TySpec::Double, TySpec::Double], false),
    proto("__builtin_copysignf", &[], BuiltinClass::Scalar(ScalarKind::Copysign), Guard::Arity(2), TySpec::Float, &[TySpec::Float, TySpec::Float], false),
    proto("__builtin_copysignl", &[], BuiltinClass::Scalar(ScalarKind::Copysign), Guard::Arity(2), TySpec::LongDouble, &[TySpec::LongDouble, TySpec::LongDouble], false),
    row("copysign", &["copysignf", "copysignl"], BuiltinClass::Scalar(ScalarKind::Copysign), Guard::Arity(2)),
    // ---- NaN and infinity constructors ----
    proto("__builtin_inff", &["__builtin_huge_valf"], BuiltinClass::FpConst(FpConstKind::Inf), Guard::Always, TySpec::Float, &[], false),
    proto("__builtin_inf", &["__builtin_huge_val"], BuiltinClass::FpConst(FpConstKind::Inf), Guard::Always, TySpec::Double, &[], false),
    proto("__builtin_infl", &["__builtin_huge_vall"], BuiltinClass::FpConst(FpConstKind::Inf), Guard::Always, TySpec::LongDouble, &[], false),
    proto("__builtin_nanf", &[], BuiltinClass::FpConst(FpConstKind::Nan), Guard::Always, TySpec::Float, &[TySpec::Ptr(&TySpec::Char)], false),
    proto("__builtin_nan", &[], BuiltinClass::FpConst(FpConstKind::Nan), Guard::Always, TySpec::Double, &[TySpec::Ptr(&TySpec::Char)], false),
    proto("__builtin_nanl", &[], BuiltinClass::FpConst(FpConstKind::Nan), Guard::Always, TySpec::LongDouble, &[TySpec::Ptr(&TySpec::Char)], false),
    // ---- float rounding ----
    proto("__builtin_floor", &[], BuiltinClass::Scalar(ScalarKind::Floor), Guard::Always, TySpec::Double, &[TySpec::Double], false),
    proto("__builtin_floorf", &[], BuiltinClass::Scalar(ScalarKind::Floor), Guard::Arity(1), TySpec::Float, &[TySpec::Float], false),
    proto("__builtin_floorl", &[], BuiltinClass::Scalar(ScalarKind::Floor), Guard::Always, TySpec::LongDouble, &[TySpec::LongDouble], false),
    proto("__builtin_ceil", &[], BuiltinClass::Scalar(ScalarKind::Ceil), Guard::Always, TySpec::Double, &[TySpec::Double], false),
    proto("__builtin_ceilf", &[], BuiltinClass::Scalar(ScalarKind::Ceil), Guard::Arity(1), TySpec::Float, &[TySpec::Float], false),
    proto("__builtin_ceill", &[], BuiltinClass::Scalar(ScalarKind::Ceil), Guard::Always, TySpec::LongDouble, &[TySpec::LongDouble], false),
    row("floor", &["floorf", "floorl"], BuiltinClass::Scalar(ScalarKind::Floor), Guard::Arity(1)),
    row("ceil", &["ceilf", "ceill"], BuiltinClass::Scalar(ScalarKind::Ceil), Guard::Arity(1)),
    // ---- absolute value ----
    proto("__builtin_abs", &[], BuiltinClass::Scalar(ScalarKind::Abs), Guard::Arity(1), TySpec::Int, &[TySpec::Int], false),
    proto("__builtin_labs", &[], BuiltinClass::Scalar(ScalarKind::Abs), Guard::Arity(1), TySpec::Long, &[TySpec::Long], false),
    proto("__builtin_llabs", &[], BuiltinClass::Scalar(ScalarKind::Abs), Guard::Arity(1), TySpec::LongLong, &[TySpec::LongLong], false),
    proto("__builtin_fabs", &[], BuiltinClass::Scalar(ScalarKind::Abs), Guard::Arity(1), TySpec::Double, &[TySpec::Double], false),
    proto("__builtin_fabsf", &[], BuiltinClass::Scalar(ScalarKind::Abs), Guard::Arity(1), TySpec::Float, &[TySpec::Float], false),
    proto("__builtin_fabsl", &[], BuiltinClass::Scalar(ScalarKind::Abs), Guard::Arity(1), TySpec::LongDouble, &[TySpec::LongDouble], false),
    row("abs", &[], BuiltinClass::Scalar(ScalarKind::Abs), Guard::Arity(1)),
    row("labs", &[], BuiltinClass::Scalar(ScalarKind::Abs), Guard::Arity(1)),
    row("llabs", &[], BuiltinClass::Scalar(ScalarKind::Abs), Guard::Arity(1)),
    row("fabs", &["fabsf", "fabsl"], BuiltinClass::Scalar(ScalarKind::Abs), Guard::Arity(1)),
    // ---- traps and fences ----
    proto("__builtin_trap", &[], BuiltinClass::Scalar(ScalarKind::Trap), Guard::Always, TySpec::Int, &[], false),
    row("_ReadWriteBarrier", &[], BuiltinClass::Scalar(ScalarKind::Sync), Guard::Always),
    // ---- complex accessors ----
    proto("__builtin_conjf", &[], BuiltinClass::Complex(ComplexKind::Conj), Guard::Always, TySpec::Complex(&TySpec::Float), &[TySpec::Complex(&TySpec::Float)], false),
    proto("__builtin_conj", &[], BuiltinClass::Complex(ComplexKind::Conj), Guard::Always, TySpec::Complex(&TySpec::Double), &[TySpec::Complex(&TySpec::Double)], false),
    proto("__builtin_conjl", &[], BuiltinClass::Complex(ComplexKind::Conj), Guard::Always, TySpec::Complex(&TySpec::LongDouble), &[TySpec::Complex(&TySpec::LongDouble)], false),
    proto("__builtin_crealf", &[], BuiltinClass::Complex(ComplexKind::Real), Guard::Always, TySpec::Float, &[TySpec::Complex(&TySpec::Float)], false),
    proto("__builtin_creal", &[], BuiltinClass::Complex(ComplexKind::Real), Guard::Always, TySpec::Double, &[TySpec::Complex(&TySpec::Double)], false),
    proto("__builtin_creall", &[], BuiltinClass::Complex(ComplexKind::Real), Guard::Always, TySpec::LongDouble, &[TySpec::Complex(&TySpec::LongDouble)], false),
    proto("__builtin_cimagf", &[], BuiltinClass::Complex(ComplexKind::Imag), Guard::Always, TySpec::Float, &[TySpec::Complex(&TySpec::Float)], false),
    proto("__builtin_cimag", &[], BuiltinClass::Complex(ComplexKind::Imag), Guard::Always, TySpec::Double, &[TySpec::Complex(&TySpec::Double)], false),
    proto("__builtin_cimagl", &[], BuiltinClass::Complex(ComplexKind::Imag), Guard::Always, TySpec::LongDouble, &[TySpec::Complex(&TySpec::LongDouble)], false),
    proto("__builtin_cabsf", &[], BuiltinClass::Complex(ComplexKind::Abs), Guard::Always, TySpec::Float, &[TySpec::Complex(&TySpec::Float)], false),
    proto("__builtin_cabs", &[], BuiltinClass::Complex(ComplexKind::Abs), Guard::Always, TySpec::Double, &[TySpec::Complex(&TySpec::Double)], false),
    proto("__builtin_cabsl", &[], BuiltinClass::Complex(ComplexKind::Abs), Guard::Always, TySpec::LongDouble, &[TySpec::Complex(&TySpec::LongDouble)], false),
    row("conj", &["conjf", "conjl"], BuiltinClass::Complex(ComplexKind::Conj), Guard::Always),
    row("creal", &["crealf", "creall"], BuiltinClass::Complex(ComplexKind::Real), Guard::Always),
    row("cimag", &["cimagf", "cimagl"], BuiltinClass::Complex(ComplexKind::Imag), Guard::Always),
    row("cabs", &["cabsf", "cabsl"], BuiltinClass::Complex(ComplexKind::Abs), Guard::Always),
    // ---- floating-point classifiers ----
    row("__builtin_isnan", &["__builtin_isnanf", "__builtin_isnanl"], BuiltinClass::Checked(CheckedKind::FpClass(FpPredicate::IsNan)), Guard::Always),
    row("__builtin_isinf", &["__builtin_isinff", "__builtin_isinfl"], BuiltinClass::Checked(CheckedKind::FpClass(FpPredicate::IsInf)), Guard::Always),
    row("__builtin_isinf_sign", &[], BuiltinClass::Checked(CheckedKind::FpClass(FpPredicate::IsInfSign)), Guard::Always),
    row("__builtin_isfinite", &[], BuiltinClass::Checked(CheckedKind::FpClass(FpPredicate::IsFinite)), Guard::Always),
    row("__builtin_isnormal", &[], BuiltinClass::Checked(CheckedKind::FpClass(FpPredicate::IsNormal)), Guard::Always),
    row("__builtin_signbit", &["__builtin_signbitf", "__builtin_signbitl"], BuiltinClass::Checked(CheckedKind::FpClass(FpPredicate::SignBit)), Guard::Always),
    row("__builtin_fpclassify", &[], BuiltinClass::Checked(CheckedKind::FpClassify), Guard::Always),
    row("__builtin_isunordered", &["__builtin_isunorderedf", "__builtin_isunorderedl"], BuiltinClass::Checked(CheckedKind::FpCmp(FpCmpPred::IsUnordered)), Guard::Always),
    row("__builtin_islessgreater", &["__builtin_islessgreaterf", "__builtin_islessgreaterl"], BuiltinClass::Checked(CheckedKind::FpCmp(FpCmpPred::IsLessGreater)), Guard::Always),
    row("__builtin_isless", &["__builtin_islessf", "__builtin_islessl"], BuiltinClass::Checked(CheckedKind::FpCmp(FpCmpPred::IsLess)), Guard::Always),
    row("__builtin_isgreater", &["__builtin_isgreaterf", "__builtin_isgreaterl"], BuiltinClass::Checked(CheckedKind::FpCmp(FpCmpPred::IsGreater)), Guard::Always),
    row("__builtin_islessequal", &["__builtin_islessequalf", "__builtin_islessequall"], BuiltinClass::Checked(CheckedKind::FpCmp(FpCmpPred::IsLessEqual)), Guard::Always),
    row("__builtin_isgreaterequal", &["__builtin_isgreaterequalf", "__builtin_isgreaterequall"], BuiltinClass::Checked(CheckedKind::FpCmp(FpCmpPred::IsGreaterEqual)), Guard::Always),
    // ---- expression-shaped builtins ----
    row("__builtin_choose_expr", &[], BuiltinClass::Checked(CheckedKind::ChooseExpr), Guard::Always),
    row("__builtin_shuffle", &[], BuiltinClass::Checked(CheckedKind::Shuffle), Guard::Always),
    row("__builtin_shufflevector", &[], BuiltinClass::Checked(CheckedKind::ShuffleVector), Guard::Always),
    // PowerPC AltiVec intrinsics (`<altivec.h>` spellings). The
    // checker rejects them off-target; see `check_altivec_builtin`.
    row("__builtin_vec_add", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::Add)), Guard::Always),
    row("__builtin_vec_sub", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::Sub)), Guard::Always),
    row("__builtin_vec_madd", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::Madd)), Guard::Always),
    row("__builtin_vec_nmsub", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::Nmsub)), Guard::Always),
    row("__builtin_vec_and", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::And)), Guard::Always),
    row("__builtin_vec_andc", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::Andc)), Guard::Always),
    row("__builtin_vec_or", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::Or)), Guard::Always),
    row("__builtin_vec_xor", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::Xor)), Guard::Always),
    row("__builtin_vec_nor", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::Nor)), Guard::Always),
    row("__builtin_vec_abs", &["__builtin_vec_abss"], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::Abs)), Guard::Always),
    row("__builtin_vec_min", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::Min)), Guard::Always),
    row("__builtin_vec_max", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::Max)), Guard::Always),
    row("__builtin_vec_splat", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::SplatVec)), Guard::Always),
    row("__builtin_vec_splats", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::Splat)), Guard::Always),
    row("__builtin_vec_promote", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::Promote)), Guard::Always),
    row("__builtin_vec_extract", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::Extract)), Guard::Always),
    row("__builtin_vec_insert", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::Insert)), Guard::Always),
    row("__builtin_vec_perm", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::Perm)), Guard::Always),
    row("__builtin_vec_sel", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::Sel)), Guard::Always),
    row("__builtin_vec_sld", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::Sld)), Guard::Always),
    row("__builtin_vec_mergeh", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::MergeH)), Guard::Always),
    row("__builtin_vec_mergel", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::MergeL)), Guard::Always),
    row("__builtin_vec_unpackh", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::MergeH)), Guard::Always),
    row("__builtin_vec_unpackl", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::MergeL)), Guard::Always),
    row("__builtin_vec_cmpgt", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::CmpGt)), Guard::Always),
    row("__builtin_vec_cmpge", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::CmpGe)), Guard::Always),
    row("__builtin_vec_cmpeq", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::CmpEq)), Guard::Always),
    row("__builtin_vec_ctf", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::CtF)), Guard::Always),
    row("__builtin_vec_cts", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::CtS)), Guard::Always),
    row("__builtin_vec_ctu", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::CtU)), Guard::Always),
    row("__builtin_vec_ceil", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::Ceil)), Guard::Always),
    row("__builtin_vec_floor", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::Floor)), Guard::Always),
    row("__builtin_vec_round", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::Round)), Guard::Always),
    row("__builtin_vec_trunc", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::Trunc)), Guard::Always),
    row("__builtin_vec_sl", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::Sl)), Guard::Always),
    row("__builtin_vec_sr", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::Sr)), Guard::Always),
    row("__builtin_vec_sll", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::Sll)), Guard::Always),
    row("__builtin_vec_srl", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::Srl)), Guard::Always),
    row("__builtin_vec_sra", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::Sra)), Guard::Always),
    row("__builtin_vec_lvsl", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::Lvsl)), Guard::Always),
    row("__builtin_vec_lvsr", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::Lvsr)), Guard::Always),
    row("__builtin_vec_ld", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::Ld)), Guard::Always),
    row("__builtin_vec_st", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::St)), Guard::Always),
    row("__builtin_altivec_vspltisb", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::SplatI)), Guard::Always),
    row("__builtin_altivec_vspltish", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::SplatI)), Guard::Always),
    row("__builtin_altivec_vspltisw", &[], BuiltinClass::Checked(CheckedKind::Altivec(AltivecOp::SplatI)), Guard::Always),
    row("__builtin_convertvector", &[], BuiltinClass::Checked(CheckedKind::ConvertVector), Guard::Always),
    row("__builtin_nontemporal_store", &[], BuiltinClass::Checked(CheckedKind::NontemporalStore), Guard::Always),
    row("__builtin_prefetch", &[], BuiltinClass::Checked(CheckedKind::Prefetch), Guard::Always),
    row("alloca", &["__builtin_alloca"], BuiltinClass::Checked(CheckedKind::Alloca), Guard::Always),
    row("__builtin_await", &[], BuiltinClass::Checked(CheckedKind::Await), Guard::Always),
    row("__builtin_frame_address", &[], BuiltinClass::Checked(CheckedKind::FrameAddress { returns_address: false }), Guard::Always),
    row("__builtin_return_address", &[], BuiltinClass::Checked(CheckedKind::FrameAddress { returns_address: true }), Guard::Always),
    row("__builtin_extract_return_addr", &[], BuiltinClass::Checked(CheckedKind::ExtractReturnAddr), Guard::Always),
    // ---- overflow: the generic spellings; typed ones are generated ----
    row("__builtin_add_overflow", &[], BuiltinClass::Checked(CheckedKind::Overflow { op: OverflowOp::Add, typed: None }), Guard::Always),
    row("__builtin_sub_overflow", &[], BuiltinClass::Checked(CheckedKind::Overflow { op: OverflowOp::Sub, typed: None }), Guard::Always),
    row("__builtin_mul_overflow", &[], BuiltinClass::Checked(CheckedKind::Overflow { op: OverflowOp::Mul, typed: None }), Guard::Always),
    // ---- prism (`-fprism`) shader builtins ----
    row("min", &[], BuiltinClass::Scalar(ScalarKind::Min), Guard::PrismArity(2)),
    row("max", &[], BuiltinClass::Scalar(ScalarKind::Max), Guard::PrismArity(2)),
    row("sqrt", &["sqrtf", "sqrtl"], BuiltinClass::Scalar(ScalarKind::Sqrt), Guard::PrismArity(1)),
    proto("__builtin_sqrt", &[], BuiltinClass::Scalar(ScalarKind::Sqrt), Guard::Arity(1), TySpec::Double, &[TySpec::Double], false),
    proto("__builtin_sqrtf", &[], BuiltinClass::Scalar(ScalarKind::Sqrt), Guard::Arity(1), TySpec::Float, &[TySpec::Float], false),
    proto("__builtin_sqrtl", &[], BuiltinClass::Scalar(ScalarKind::Sqrt), Guard::Arity(1), TySpec::LongDouble, &[TySpec::LongDouble], false),
    row("splat2", &["splat3", "splat4"], BuiltinClass::Prism(PrismKind::Splat), Guard::Always),
    row("min2", &["min3", "min4"], BuiltinClass::Prism(PrismKind::Min), Guard::Always),
    row("max2", &["max3", "max4"], BuiltinClass::Prism(PrismKind::Max), Guard::Always),
    row("abs2", &["abs3", "abs4"], BuiltinClass::Prism(PrismKind::Abs), Guard::Always),
    row("mul4x4", &[], BuiltinClass::Prism(PrismKind::Mul4x4), Guard::Always),
];

/// The row whose canonical name or alias is `name`.
pub fn builtin_spec(name: &str) -> Option<&'static BuiltinSpec> {
    BUILTINS.iter().find(|spec| spec.name == name || spec.aliases.contains(&name))
}

/// The implicit prototype for `name`, when the catalog carries one.
pub fn builtin_prototype(name: &str) -> Option<(Ty, Vec<Ty>, bool)> {
    builtin_spec(name).and_then(|spec| spec.prototype.as_ref()).map(Proto::instantiate)
}

/// The class of `name`, including the spelling families that are
/// recognized by grammar rather than by a table row.
pub fn builtin_class(name: &str) -> Option<BuiltinClass> {
    if let Some(spec) = builtin_spec(name) {
        return Some(spec.class);
    }
    if name.starts_with("__builtin_ia32_") {
        return Some(BuiltinClass::Ia32);
    }
    if name.starts_with("_InterlockedCompareExchange") {
        return Some(BuiltinClass::MsvcInterlockedCmpxchg);
    }
    if let Some((op, operand)) = typed_overflow(name) {
        return Some(BuiltinClass::Checked(CheckedKind::Overflow { op, typed: Some(operand) }));
    }
    elementwise(name).map(|kind| BuiltinClass::Checked(CheckedKind::Elementwise(kind)))
}

/// The GCC typed overflow builtins (`__builtin_sadd_overflow`,
/// `__builtin_umulll_overflow`, ...):
/// `[su](add|sub|mul)(l|ll)?_overflow`. Each is the generic builtin with
/// its operand type pinned.
fn typed_overflow(name: &str) -> Option<(OverflowOp, TySpec)> {
    let rest = name.strip_prefix("__builtin_")?;
    let (signed, rest) = match rest.as_bytes().first()? {
        b's' => (true, &rest[1..]),
        b'u' => (false, &rest[1..]),
        _ => return None,
    };
    let (op, rest) = if let Some(rest) = rest.strip_prefix("add") {
        (OverflowOp::Add, rest)
    } else if let Some(rest) = rest.strip_prefix("sub") {
        (OverflowOp::Sub, rest)
    } else {
        let rest = rest.strip_prefix("mul")?;
        (OverflowOp::Mul, rest)
    };
    let width = rest.strip_suffix("_overflow")?;
    let ty = match (signed, width) {
        (true, "") => TySpec::Int,
        (true, "l") => TySpec::Long,
        (true, "ll") => TySpec::LongLong,
        (false, "") => TySpec::UnsignedInt,
        (false, "l") => TySpec::UnsignedLong,
        (false, "ll") => TySpec::UnsignedLongLong,
        _ => return None,
    };
    Some((op, ty))
}

/// Clang's `__builtin_elementwise_*` family.
fn elementwise(name: &str) -> Option<ElementwiseKind> {
    Some(match name.strip_prefix("__builtin_elementwise_")? {
        "add_sat" => ElementwiseKind::AddSat,
        "sub_sat" => ElementwiseKind::SubSat,
        "min" => ElementwiseKind::Min,
        "max" => ElementwiseKind::Max,
        "sqrt" => ElementwiseKind::Sqrt,
        _ => return None,
    })
}

impl<'a> Sema<'a> {
    /// Run the checker's inline handler for a catalog class, or `None`
    /// when the class is lowered later (a normal call or a scalar
    /// expansion). The `Some(Err)` case is a real diagnostic from the
    /// handler.
    pub(super) fn check_catalog_builtin(
        &self,
        class: BuiltinClass,
        name: &str,
        args: &[Expr<'a>],
        interner: &Interner,
        span: Span,
    ) -> Option<Result<CheckedExpr<'a>, CompileError>> {
        use BuiltinClass::{Bswap, Checked, Ia32, MsvcInterlockedCmpxchg};
        use CheckedKind::*;
        let result = match class {
            Bswap { bits } => self.check_bswap(name, u32::from(bits), args, interner, span),
            Checked(Await) => self.check_await(args, interner, span),
            Checked(Clz { ctz }) => self.check_clzg(args, interner, span, ctz),
            Checked(Rotate { left }) => self.check_rotate(args, interner, span, left),
            Checked(ConstantP) => self.check_constant_p(args, interner, span),
            Checked(ObjectSize) => self.check_object_size(args, interner, span),
            Checked(FpClass(op)) => self.check_fp_class(args, interner, span, op, fp_class_name(op)),
            Checked(FpCmp(op)) => self.check_fp_cmp(args, interner, span, op, fp_cmp_name(op)),
            Checked(FpClassify) => self.check_fpclassify(args, interner, span),
            Checked(ClassifyType) => self.check_classify_type(args, interner, span),
            Checked(ChooseExpr) => self.check_choose_expr(args, interner, span),
            Checked(Shuffle) => self.check_shuffle(args, interner, span),
            Checked(Altivec(op)) => self.check_altivec_builtin(op, name, args, interner, span),
            Checked(ShuffleVector) => self.check_shufflevector(args, interner, span),
            Checked(ConvertVector) => self.check_convertvector(args, interner, span),
            Checked(NontemporalStore) => self.check_nontemporal_store(args, interner, span),
            Checked(Elementwise(kind)) => self.check_elementwise(name, kind, args, interner, span),
            Checked(Prefetch) => self.check_prefetch(args, interner, span),
            Checked(Alloca) => self.check_alloca(args, interner, span),
            Checked(FrameAddress { returns_address }) => self.check_frame_address(args, interner, span, returns_address),
            Checked(ExtractReturnAddr) => self.check_extract_return_addr(args, interner, span),
            Checked(Overflow { op, typed }) => self.check_overflow(op, args, interner, span, typed.map(|ty| ty.ty())),
            Ia32 => {
                return Some(match self.check_ia32(name, args, interner, span) {
                    Some(result) => result,
                    None => Err(CompileError::new(format!("unsupported builtin `{name}`"), span).with_code(DiagCode::UnsupportedAtomicBuiltin)),
                });
            }
            MsvcInterlockedCmpxchg => self.check_interlocked_cmpxchg(args, interner, span, name),
            // Lowered later from the checked call; the frontend treats
            // these as ordinary declared functions.
            BuiltinClass::Scalar(_) | BuiltinClass::Va(_) | BuiltinClass::Complex(_) | BuiltinClass::FpConst(_) | BuiltinClass::Prism(_) => {
                return None;
            }
        };
        Some(result)
    }
}

/// The canonical spelling used in the classifier diagnostics, so an
/// alias (`__builtin_isnanf`) reports like its family name.
fn fp_cmp_name(op: FpCmpPred) -> &'static str {
    match op {
        FpCmpPred::IsUnordered => "__builtin_isunordered",
        FpCmpPred::IsLessGreater => "__builtin_islessgreater",
        FpCmpPred::IsLess => "__builtin_isless",
        FpCmpPred::IsGreater => "__builtin_isgreater",
        FpCmpPred::IsLessEqual => "__builtin_islessequal",
        FpCmpPred::IsGreaterEqual => "__builtin_isgreaterequal",
    }
}

fn fp_class_name(op: FpPredicate) -> &'static str {
    match op {
        FpPredicate::IsNan => "__builtin_isnan",
        FpPredicate::IsInf => "__builtin_isinf",
        FpPredicate::IsInfSign => "__builtin_isinf_sign",
        FpPredicate::IsFinite => "__builtin_isfinite",
        FpPredicate::IsNormal => "__builtin_isnormal",
        FpPredicate::SignBit => "__builtin_signbit",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn proto_of(name: &str) -> (Ty, Vec<Ty>, bool) {
        builtin_prototype(name).unwrap_or_else(|| panic!("no prototype for {name}"))
    }

    #[test]
    fn va_start_prototype_is_variadic_va_list() {
        let (ret, params, variadic) = proto_of("__builtin_va_start");
        assert_eq!(ret, Ty::Void);
        assert_eq!(params, vec![Ty::BuiltinVaList]);
        assert!(variadic);
        // The C23 spelling is an alias of the same row.
        assert_eq!(proto_of("__builtin_c23_va_start"), (ret, params, variadic));
    }

    #[test]
    fn clz_family_pins_widths() {
        assert_eq!(proto_of("__builtin_clz"), (Ty::Int, vec![Ty::UnsignedInt], false));
        assert_eq!(proto_of("__builtin_clzl"), (Ty::Int, vec![Ty::UnsignedLong], false));
        assert_eq!(proto_of("__builtin_clzll"), (Ty::Int, vec![Ty::UnsignedLongLong], false));
        assert_eq!(builtin_class("__builtin_clzll"), Some(BuiltinClass::Scalar(ScalarKind::Clz)));
    }

    #[test]
    fn bswap_prototype_and_class() {
        assert_eq!(proto_of("__builtin_bswap32"), (Ty::UnsignedInt, vec![Ty::UnsignedInt], false));
        assert_eq!(builtin_class("__builtin_bswap32"), Some(BuiltinClass::Bswap { bits: 32 }));
        assert_eq!(builtin_class("_byteswap_ulong"), Some(BuiltinClass::Scalar(ScalarKind::Bswap)));
    }

    #[test]
    fn copysign_rows_share_the_class_but_lower_aliases_do_not_declare() {
        let (ret, params, variadic) = proto_of("__builtin_copysignl");
        assert_eq!(ret, Ty::LongDouble);
        assert_eq!(params, vec![Ty::LongDouble, Ty::LongDouble]);
        assert!(!variadic);
        assert_eq!(builtin_class("copysign"), Some(BuiltinClass::Scalar(ScalarKind::Copysign)));
        // Header spellings are recognized for lowering but must not be
        // implicitly declared.
        assert!(builtin_prototype("copysign").is_none());
        assert!(builtin_prototype("abs").is_none());
        assert!(builtin_prototype("__builtin_abs").is_some());
    }

    #[test]
    fn pointer_prototypes_materialize() {
        let object_size = proto_of("__builtin_object_size");
        let (ret, params, variadic) = &object_size;
        assert_eq!(*ret, Ty::UnsignedLong);
        assert_eq!(params.len(), 2);
        assert!(matches!(params[0], Ty::Pointer { .. }));
        assert_eq!(params[1], Ty::Int);
        assert!(!variadic);
        assert_eq!(proto_of("__builtin_dynamic_object_size"), object_size);
    }

    #[test]
    fn nan_prototypes_pin_result_width() {
        assert_eq!(proto_of("__builtin_nan").0, Ty::Double);
        assert_eq!(proto_of("__builtin_nanf").0, Ty::Float);
        assert_eq!(proto_of("__builtin_nanl").0, Ty::LongDouble);
    }

    #[test]
    fn prism_builtins_are_prism_only() {
        assert_eq!(builtin_spec("min").unwrap().guard, Guard::PrismArity(2));
        assert_eq!(builtin_spec("sqrt").unwrap().guard, Guard::PrismArity(1));
        assert!(!Guard::PrismArity(2).allows(false, Some(2)));
        assert!(Guard::PrismArity(2).allows(true, Some(2)));
        assert!(!Guard::PrismArity(2).allows(true, Some(1)));
        assert!(Guard::Arity(1).allows(false, Some(1)));
        assert!(!Guard::Arity(1).allows(false, Some(2)));
    }

    #[test]
    fn generated_families_classify() {
        assert_eq!(
            builtin_class("__builtin_saddl_overflow"),
            Some(BuiltinClass::Checked(CheckedKind::Overflow {
                op: OverflowOp::Add,
                typed: Some(TySpec::Long)
            }))
        );
        assert_eq!(
            builtin_class("__builtin_umulll_overflow"),
            Some(BuiltinClass::Checked(CheckedKind::Overflow {
                op: OverflowOp::Mul,
                typed: Some(TySpec::UnsignedLongLong)
            }))
        );
        assert_eq!(
            builtin_class("__builtin_elementwise_max"),
            Some(BuiltinClass::Checked(CheckedKind::Elementwise(ElementwiseKind::Max)))
        );
        assert_eq!(builtin_class("_InterlockedCompareExchange64"), Some(BuiltinClass::MsvcInterlockedCmpxchg));
        assert_eq!(builtin_class("__builtin_ia32_bsrsi"), Some(BuiltinClass::Ia32));
    }

    #[test]
    fn catalog_spellings_are_unique() {
        for (index, spec) in BUILTINS.iter().enumerate() {
            for other in &BUILTINS[index + 1..] {
                assert_ne!(spec.name, other.name, "duplicate canonical builtin name");
                for alias in spec.aliases {
                    assert_ne!(*alias, other.name, "alias collides with a canonical name: {alias}");
                    assert!(!other.aliases.contains(alias), "alias appears twice: {alias}");
                }
            }
        }
    }

    #[test]
    fn ia32_table_rows_resolve() {
        let row = ia32::lookup("bsrsi").expect("bsrsi row");
        assert_eq!(row.ret.ty(), Ty::Int);
        assert_eq!(row.params.len(), 1);
        let row = ia32::lookup("addcarryx_u64").expect("addcarryx_u64 row");
        assert_eq!(row.params.len(), 4);
        assert!(ia32::lookup("definitely_not_an_intrinsic").is_none());
    }
}
