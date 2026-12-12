//! Expression checking: annotate `parse::Expr<'a>` with types.
//!
//! [`Sema::check_expr`] elaborates a parsed expression into a
//! [`CheckedExpr<'a>`], inserting [`CheckedExprKind::Convert`] nodes wherever
//! C requires an implicit conversion (the `Promote` analogue this design
//! is adapted from). Binary operators meet in
//! [`Sema::usual_arithmetic_conversions`], which needs operand types from
//! checking just as checking needs it for operator result types.
//!
//! Scope note: annotation only. Integer literal types come from their
//! values (see `crate::eval`); `sizeof` folds through `crate::layout`
//! where sizes are known. String lengths evaluate escape-aware (see
//! `crate::eval::string_length`), so `sizeof("ab")` and `char s[]`
//! completion fold. Target facts (per-target sizes, `size_t`,
//! plain-`char` signedness) come from `Sema::target`; the few
//! target-free helpers default to LP64. Brace-list initializers
//! check member-by-member and need no layout, only member types
//! and positions.
//!
//! Checking is split by role: `convert` holds the usual arithmetic
//! conversions and the implicit conversions of assignment, `init` the
//! initializer and designator rules, `expr` the expression dispatcher
//! with the `sizeof`-family operand checks, `op` unary/binary/assignment
//! and conditional expressions, and `postfix` calls, subscripts,
//! members, `_Generic`, `offsetof`, and casts. The type predicates,
//! lvalue rules, and asm-constraint helpers shared across those modules
//! live here.

use alloc::vec::Vec;
use alloc::{boxed::Box, format, vec};

use string_interner::symbol::SymbolU32;

use crate::{
    diag::{DiagCode, did_you_mean},
    lexer::{CharPrefix, FloatSuffix, Interner},
    parse::{ArrayBound, AssignOp, BinaryOp, BlockItem, Designator, Expr, GenericAssoc, InitItem, Initializer, PtrSize, StdAttributes, Ty, TypeQualifiers, UnaryOp},
    sema::{Binding, BindingKind, DeclId, Member, Sema, StructId, types_compatible},
    span::{CompileError, HasSpan, Span},
    target::{Arch, Os},
};

mod atomic;
pub(crate) mod builtins;
mod convert;
mod expr;
mod gnu;
mod ia32;
mod init;
mod msvc;
mod op;
mod postfix;
mod prism;
mod prototypes;
mod sync;

pub use atomic::{AtomicOp, RmwOp};
pub use builtins::{
    AltivecOp, BuiltinClass, BuiltinSpec, CheckedKind, ComplexKind, ElementwiseKind, FpCmpPred, FpConstKind, FpPredicate, Guard, OverflowOp, PrismKind, Proto, ScalarKind, TySpec, VaKind,
    builtin_class, builtin_spec,
};
pub use ia32::{BlendKind, CmpPred, ComiPred, CvtfTy, Ia32Op, PcmpFlagSel, PsBitOp, PtestKind, SsOp, Vec128BinOp, Vec128PackKind, Vec128ShiftDir, Vec128ShufMode};
pub(crate) use prototypes::builtin_prototype;

/// An expression annotated with its type. Conversion nodes make implicit
/// conversions explicit so later phases never re-derive them.
//
// Note: derived equality includes spans, so only span-erased trees (see
// `erased`) may be compared — in practice just array bounds in `Ty`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckedExpr<'a> {
    pub ty: Ty,
    pub span: Span,
    pub kind: CheckedExprKind<'a>,
}

impl HasSpan for CheckedExpr<'_> {
    fn span(&self) -> Span {
        self.span
    }
}

/// How a source pointee converts to a target pointee by assignment
/// (see `Sema::ptr_assign_compatible`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PointeeConversion {
    /// Incompatible.
    No,
    /// Compatible, qualifiers added at most at the outermost level.
    Yes,
    /// Compatible, but qualifiers added deeper (a GCC warning).
    Warns,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CheckedExprKind<'a> {
    /// A fully resolved variable or function: just its binding.
    Ident(crate::sema::DeclId),
    Int(crate::lexer::IntLiteral),
    Float(crate::lexer::FloatLiteral),
    Char(crate::lexer::CharLiteral),
    Str(&'a [crate::lexer::StringLiteral]),
    Unary(UnaryOp, &'a CheckedExpr<'a>),
    Binary(BinaryOp, &'a CheckedExpr<'a>, &'a CheckedExpr<'a>),
    Assign(AssignOp, &'a CheckedExpr<'a>, &'a CheckedExpr<'a>),
    /// `lhs op= rhs` with `op` other than `=`: the lvalue evaluates
    /// once (its address), its current value converts to `op_ty`,
    /// combines with the `rhs` (converted to `rhs_ty`), and the result
    /// converts back to the lvalue's type (C17 §6.5.16.2). Keeping the
    /// operands separate is what allows the single evaluation:
    /// rewriting to `lhs = lhs op rhs` would re-run the lvalue's side
    /// effects.
    CompoundAssign {
        op: AssignOp,
        lhs: &'a CheckedExpr<'a>,
        rhs: &'a CheckedExpr<'a>,
        /// Boxed to keep the variant small: unboxed types would make
        /// it the largest variant and grow every checker frame.
        op_ty: Box<Ty>,
        rhs_ty: Box<Ty>,
    },
    Ternary {
        cond: &'a CheckedExpr<'a>,
        then: &'a CheckedExpr<'a>,
        els: &'a CheckedExpr<'a>,
    },
    /// GNU `x ?: y`: the condition's value is the result when nonzero
    /// (evaluated once — the lowering keeps it in a slot), `els`
    /// otherwise.
    Elvis {
        cond: &'a CheckedExpr<'a>,
        els: &'a CheckedExpr<'a>,
    },
    Call {
        func: &'a CheckedExpr<'a>,
        args: &'a [CheckedExpr<'a>],
    },
    /// `__builtin_await(handle)` (glcc extension): suspend until the
    /// awaited future completes, yielding its result. The operand is a
    /// value of some `_Future(T)` handle type; this node's type is `T`.
    Await(&'a CheckedExpr<'a>),
    /// A GCC atomic builtin call (`__atomic_load_n`, `__atomic_store_n`):
    /// the operation plus all checked operands (pointer first), since
    /// no declared function stands behind it.
    Atomic {
        op: AtomicOp,
        args: &'a [CheckedExpr<'a>],
    },
    /// A GCC x86 `__builtin_ia32_*` builtin (see `ia32::Ia32Op`).
    Ia32 {
        op: Ia32Op,
        args: &'a [CheckedExpr<'a>],
    },
    /// A GCC overflow builtin (`__builtin_mul_overflow` and friends):
    /// the operation, both operands, and the pointer receiving the
    /// wrapped result. The pointed-to type fixes the result's width
    /// and signedness; the operands keep their own types.
    Overflow {
        op: OverflowOp,
        lhs: &'a CheckedExpr<'a>,
        rhs: &'a CheckedExpr<'a>,
        res: &'a CheckedExpr<'a>,
        /// The pointed-to type the result converts to.
        res_ty: Ty,
    },
    /// `alloca`/`__builtin_alloca`: the requested byte count (already
    /// converted to `size_t`). The result is `void *`.
    Alloca {
        size: &'a CheckedExpr<'a>,
    },
    /// `__builtin_frame_address`/`__builtin_return_address`: the frame
    /// or return address of the `level`-th enclosing frame, as
    /// `void *`. The level is a constant (GCC requires one); lowering
    /// walks the frame-pointer chain.
    FrameAddress {
        level: u64,
        returns_address: bool,
    },
    /// A type-generic bit count (`__builtin_clzg`, `__builtin_ctzg`):
    /// the operand keeps its own width (no promotion), with an
    /// optional zero-fallback value (already converted to `int`).
    Clz {
        ctz: bool,
        arg: &'a CheckedExpr<'a>,
        fallback: Option<&'a CheckedExpr<'a>>,
    },
    /// A byte-order reversal (`__builtin_bswap16/32/64`): the operand
    /// is already converted to the prototype's parameter type, and
    /// `bits` is that width. Constant operands fold in `eval_const`.
    Bswap {
        arg: &'a CheckedExpr<'a>,
        bits: u32,
    },
    /// A type-generic C23/C2y rotate
    /// (`__builtin_stdc_rotate_left`/`_right`): the value keeps its
    /// declared unsigned width, and `bits` is that width (a bit-field's
    /// declared width or a `_BitInt`'s precision). The count keeps its
    /// own integer type so a wide count is reduced modulo `bits` without
    /// truncation.
    Rotate {
        left: bool,
        arg: &'a CheckedExpr<'a>,
        count: &'a CheckedExpr<'a>,
        bits: u32,
    },
    /// A folded `__builtin_constant_p(arg)`: whether `arg` is a
    /// compile-time constant. The argument is checked but discarded
    /// (GCC never evaluates it, side effects included), so only the
    /// folded 0/1 remains.
    ConstantP(bool),
    /// A folded `__builtin_object_size(ptr, type)`: object sizes are
    /// not tracked, so the result is GCC's unknown constant — all of
    /// memory for types 0/1 (`(size_t)-1`), nothing for types 2/3
    /// (`0`). The pointer is checked but not evaluated.
    ObjectSize(bool),
    /// A folded `__builtin_classify_type(arg)`: GCC's type-class code
    /// for the argument's type. The argument is checked but discarded
    /// (GCC never evaluates it), so only the folded code remains.
    ClassifyType(u8),
    /// A floating-point classification (`__builtin_isnan`,
    /// `__builtin_isinf`, ..., `__builtin_signbit`): single evaluation,
    /// unlike an `x != x` desugaring. The operand keeps its own type;
    /// integers never reach here (they fold to `ConstantP(false)` at
    /// check time).
    FpClass {
        op: FpPredicate,
        arg: &'a CheckedExpr<'a>,
    },
    /// A two-operand floating-point comparison builtin
    /// (`__builtin_isunordered`, `__builtin_islessgreater`, ...):
    /// operands already carry their usual-arithmetic-conversion
    /// common type.
    FpCmp {
        op: FpCmpPred,
        lhs: &'a CheckedExpr<'a>,
        rhs: &'a CheckedExpr<'a>,
    },
    /// `__builtin_fpclassify(nan, inf, normal, subnormal, zero, x)`: the
    /// `int` code for `x`'s category, supplied by the caller (the
    /// `<math.h>` macro passes `FP_NAN`...`FP_ZERO`). Single evaluation
    /// of `x`; the codes evaluate in order (they are constants in
    /// practice).
    FpClassify {
        codes: [&'a CheckedExpr<'a>; 5],
        arg: &'a CheckedExpr<'a>,
    },
    Subscript {
        base: &'a CheckedExpr<'a>,
        index: &'a CheckedExpr<'a>,
    },
    /// GNU `__builtin_shuffle(v, mask)` / `(v0, v1, mask)`: lane `i`
    /// of the result is lane `mask[i]` of `v` (indices below the lane
    /// count) or of `v1` (above it). The last argument is the mask; it
    /// is an integer vector whose lane width matches the operands'.
    Shuffle {
        args: &'a [CheckedExpr<'a>],
    },
    /// Clang `__builtin_shufflevector(v0[, v1], idx...)`: lane `i` of
    /// the result is lane `idx[i]` of the concatenated operands;
    /// `-1` and out-of-range indices are undef, like clang's poison.
    /// The index list is variadic and constant, so the operands alone
    /// are carried (one or two vectors).
    ShuffleVector {
        args: &'a [CheckedExpr<'a>],
        indices: &'a [i128],
    },
    Member {
        base: &'a CheckedExpr<'a>,
        /// Path of member indices from the base struct: a direct field
        /// is one element; fields promoting through anonymous
        /// struct/union members append one index per level crossed.
        /// Codegen maps this through layout to an offset.
        path: &'a [usize],
        arrow: bool,
        /// Total byte offset of the member from the base object, summing
        /// each anonymous level's offset the way `codegen` lowers them.
        /// (Anonymous nesting means `path` alone no longer suffices:
        /// the last index is relative to its enclosing struct.)
        offset: u64,
        /// `(bit index within the unit, width)` when the final member
        /// is a bit-field. Loads/stores must mask, not treat it as a
        /// plain scalar lvalue.
        bitfield: Option<(u32, u32)>,
        /// The member's declared type, before promotion of the field's
        /// value type (bit-fields promote on use). Layout/store relies
        /// on the declared width: a `char` bit-field must extract from
        /// a 1-byte unit, not a promoted 32-bit one.
        decl_ty: Ty,
    },
    Cast {
        ty: Ty,
        expr: &'a CheckedExpr<'a>,
    },
    Generic {
        ctrl: &'a CheckedExpr<'a>,
        /// Index of the selected association in `assocs`.
        index: usize,
        assocs: &'a [(Option<Ty>, CheckedExpr<'a>)],
    },
    /// `_Generic` whose controlling operand is a type-name (C2y).
    GenericTy {
        ty: Ty,
        index: usize,
        assocs: &'a [(Option<Ty>, CheckedExpr<'a>)],
    },
    /// C2y static assertion in expression position: type void, no
    /// runtime effect.
    StaticAssert,
    VaArg {
        ap: &'a CheckedExpr<'a>,
        ty: Ty,
    },
    StmtExpr {
        items: &'a [BlockItem<'a>],
    },
    /// A folded `offsetof`: the byte offset with the struct type kept
    /// for fidelity.
    Offsetof {
        ty: Ty,
        offset: u64,
    },
    CompoundLiteral {
        ty: Ty,
        init: &'a Initializer<'a>,
        storage: crate::parse::CompoundStorage,
    },
    Convert {
        expr: &'a CheckedExpr<'a>,
        ty: Ty,
    },
    SizeofExpr(&'a CheckedExpr<'a>),
    SizeofTy(Ty),
    CountofExpr(&'a CheckedExpr<'a>),
    CountofTy(Ty),
    AlignofExpr(&'a CheckedExpr<'a>),
    AlignofTy(Ty),
    /// GNU label address `&&label`: typed `void *`; the label it names
    /// is validated with the function's `goto`s and dispatched on at
    /// lowering.
    LabelAddr(SymbolU32),
    /// prism swizzle read (`v.xyzw`, `-fprism`): the base is a vector,
    /// `lanes` are source lane indices (result width = `lanes.len()`).
    /// A read-only rvalue; lowering becomes a MIR `ShuffleVector`.
    Swizzle {
        base: &'a CheckedExpr<'a>,
        lanes: &'a [u8],
    },
    /// prism swizzle store (`v.xy = e`, `-fprism`): the whole base
    /// lvalue is read once, the assigned lanes replace theirs via a
    /// shuffle, and the vector is stored back. `lanes` are the
    /// destination lane indices; the rhs type is the swizzle's.
    SwizzleStore {
        base: &'a CheckedExpr<'a>,
        lanes: &'a [u8],
        rhs: &'a CheckedExpr<'a>,
    },
    /// prism `tex2D(sampler, coord)` (`-fprism`): the sampler is a
    /// file-scope resource (never a flowing value), so the call node
    /// names the resource binding directly.
    PrismSample {
        global: DeclId,
        coord: &'a CheckedExpr<'a>,
    },
    /// prism scalar-to-vector splat (`-fprism`): `expr` (a scalar) is
    /// broadcast to this node's vector type (`v.xy = 1.0f`).
    Splat {
        expr: &'a CheckedExpr<'a>,
    },
    /// A PowerPC AltiVec builtin (`__builtin_vec_*`): the operation
    /// plus its checked operands. `aux` carries folded constants
    /// (selector bytes for perm/sld, a lane index, an immediate).
    Altivec {
        op: crate::check::builtins::AltivecOp,
        args: &'a [CheckedExpr<'a>],
        aux: Option<&'a [u32]>,
    },
}

// ---- small type predicates (free functions; no Sema state needed) ----

/// Integer conversion rank (C17 §6.3.1.1p1), or `None` for non-integers.
pub(crate) fn int_rank(ty: &Ty) -> Option<u8> {
    Some(match ty.unqualified() {
        Ty::Bool => 0,
        Ty::Char | Ty::SignedChar | Ty::UnsignedChar => 1,
        Ty::Short | Ty::UnsignedShort => 2,
        Ty::Int | Ty::UnsignedInt | Ty::Enum(_) => 3,
        Ty::Long | Ty::UnsignedLong => 4,
        Ty::LongLong | Ty::UnsignedLongLong => 5,
        Ty::Int128 | Ty::UnsignedInt128 => 6,
        Ty::BitInt { width, .. } => match width {
            0..=8 => 1,
            9..=16 => 2,
            _ => 3,
        },
        _ => return None,
    })
}

/// Whether an integer type is signed. Plain `char` follows the target
/// (`char_signed`; implementation-defined per C17 §6.2.5p15): callers
/// pass `sema.target.char_signed` where the `Sema` counts.
pub(crate) fn is_signed_int_in(ty: &Ty, char_signed: bool) -> Option<bool> {
    Some(match ty.unqualified() {
        Ty::Bool | Ty::UnsignedChar | Ty::UnsignedShort | Ty::UnsignedInt | Ty::UnsignedLong | Ty::UnsignedLongLong | Ty::UnsignedInt128 => false,
        Ty::Short | Ty::Int | Ty::Long | Ty::LongLong | Ty::Int128 => true,
        Ty::SignedChar => true,
        Ty::Char => char_signed,
        Ty::Enum(_) => true,
        Ty::BitInt { signed, .. } => *signed,
        _ => return None,
    })
}

/// The bit-field precision of an expression, if any: gcc performs an
/// operation on bit-fields in the precision of the widest operand, so
/// `unsigned long long b : 40` keeps 40 bits through `b << 32` and
/// `b.u33 + b.u33` wraps at 33. A non-bit-field operand contributes
/// the width of its (promoted) type: `b - 8` wraps at 40 bits because
/// `int` is narrower, while `b - 8ull` computes at 64. Only fields
/// wider than 32 bits carry a reduced precision — a narrower field
/// promotes to `int`, whose 32 bits are already the common width.
/// Shifts take the left operand's.
pub fn bitfield_precision<'a>(expr: &CheckedExpr<'a>, target: &crate::target::Target) -> Option<u32> {
    use crate::parse::{BinaryOp, UnaryOp};
    match &expr.kind {
        CheckedExprKind::Member { bitfield: Some((_, width)), .. } if *width > 32 => Some(*width),
        CheckedExprKind::Unary(UnaryOp::Neg | UnaryOp::BitNot | UnaryOp::PreInc | UnaryOp::PreDec | UnaryOp::PostInc | UnaryOp::PostDec, operand) => {
            bitfield_precision(operand, target)
        }
        CheckedExprKind::Binary(op, lhs, rhs) => match op {
            BinaryOp::Shl | BinaryOp::Shr => bitfield_precision(lhs, target),
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Rem | BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor => {
                Some(operand_precision(lhs, target)?.max(operand_precision(rhs, target)?))
            }
            _ => None,
        },
        CheckedExprKind::Assign(_, lhs, _) => bitfield_precision(lhs, target),
        CheckedExprKind::CompoundAssign { lhs, .. } => bitfield_precision(lhs, target),
        // The usual arithmetic conversions wrap operands in `Convert`
        // nodes; the reduced precision rides along (an explicit `Cast`
        // is a separate node and resets it).
        CheckedExprKind::Convert { expr, .. } => bitfield_precision(expr, target),
        _ => None,
    }
}

/// An integer operand's arithmetic precision: a bit-field's declared
/// width, or the width of its type after the integer promotions. The
/// usual arithmetic conversions wrap operands in `Convert` nodes;
/// those do not widen the contribution, but a conversion that *is* an
/// integer promotion does (a `char` operand counts as `int`).
fn operand_precision<'a>(expr: &CheckedExpr<'a>, target: &crate::target::Target) -> Option<u32> {
    let int_rank = |ty: &Ty| int_rank(ty).unwrap_or(u8::MAX);
    let mut cur = expr;
    let mut promoted = false;
    while let CheckedExprKind::Convert { expr: inner, ty } = &cur.kind {
        if matches!(ty.unqualified(), Ty::Int | Ty::UnsignedInt) && int_rank(&inner.ty) < int_rank(&Ty::Int) {
            promoted = true;
        }
        cur = inner;
    }
    if !is_integer(&cur.ty) {
        return None;
    }
    if let Some(bits) = bitfield_precision(cur, target) {
        return Some(bits);
    }
    if promoted {
        return int_type_size(&Ty::Int, target).map(|bytes| bytes * 8);
    }
    int_type_size(&cur.ty, target).map(|bytes| bytes * 8)
}

/// Byte size of an integer type under `target`. Only `long` varies
/// between the supported ABIs (LP64 vs Windows LLP64); the rest of the
/// table is shared. Plain `char` signedness is the other per-target
/// difference here, handled by `is_signed_int_in` instead.
pub(crate) fn int_type_size(ty: &Ty, target: &crate::target::Target) -> Option<u32> {
    let size: u64 = match ty.unqualified() {
        Ty::Bool => target.bool_size,
        Ty::Char | Ty::SignedChar | Ty::UnsignedChar => target.char_size,
        Ty::Short | Ty::UnsignedShort => target.short_size,
        Ty::Int | Ty::UnsignedInt => target.int_size,
        Ty::Long | Ty::UnsignedLong => target.long_size,
        Ty::LongLong | Ty::UnsignedLongLong => target.long_long_size,
        Ty::Int128 | Ty::UnsignedInt128 => target.int128_size,
        Ty::BitInt { width, .. } => crate::layout::bitint_size(*width),
        Ty::Enum(_) => target.enum_size,
        _ => return None,
    };
    Some(size as u32)
}

pub fn is_integer(ty: &Ty) -> bool {
    int_rank(ty).is_some()
}

/// Whether `ty` is an unsigned integer type suitable for a rotate:
/// standard unsigned types and unsigned bit-precise types, excluding
/// `_Bool` (GCC rejects its boolean type).
fn is_unsigned_integer(ty: &Ty) -> bool {
    matches!(
        ty.unqualified(),
        Ty::UnsignedChar | Ty::UnsignedShort | Ty::UnsignedInt | Ty::UnsignedLong | Ty::UnsignedLongLong | Ty::UnsignedInt128
    ) || matches!(ty.unqualified(), Ty::BitInt { signed: false, .. })
}

fn is_real_float(ty: &Ty) -> bool {
    matches!(ty.unqualified(), Ty::Float | Ty::Double | Ty::LongDouble | Ty::Float128 | Ty::Float16)
}

pub fn is_complex(ty: &Ty) -> bool {
    matches!(ty.unqualified(), Ty::Complex(_))
}

/// Whether `ty` is a GNU vector type (`vector_size`).
pub fn is_vector(ty: &Ty) -> bool {
    matches!(ty.unqualified(), Ty::Vector { .. })
}

/// The corresponding real type: complex maps to its component, anything
/// else maps to itself.
pub(crate) fn corresponding_real(ty: &Ty) -> Ty {
    match ty.unqualified() {
        Ty::Complex(inner) => inner.as_ref().clone(),
        other => other.clone(),
    }
}

fn complex_of(real: Ty) -> Ty {
    Ty::Complex(Box::new(real))
}

fn is_arithmetic(ty: &Ty) -> bool {
    is_integer(ty) || is_real_float(ty) || is_complex(ty)
}

fn is_scalar(ty: &Ty) -> bool {
    is_arithmetic(ty) || matches!(ty.unqualified(), Ty::Pointer { .. } | Ty::Nullptr)
}

fn is_void_ptr(ty: &Ty) -> bool {
    matches!(ty.unqualified(), Ty::Pointer { pointee, .. } if pointee.unqualified() == &Ty::Void)
}

/// Qualifiers on what a pointer points to (`const` in `const int *`);
/// empty for unqualified pointees. Only the outermost pointee level
/// matters for the `void *` composite below.
fn pointer_pointee_quals(ty: &Ty) -> TypeQualifiers {
    let mut pointee = ty;
    while let Ty::Qualified { inner, .. } = pointee {
        pointee = inner;
    }
    if let Ty::Pointer { pointee, .. } = pointee {
        match &**pointee {
            Ty::Qualified { quals, .. } => *quals,
            _ => TypeQualifiers::empty(),
        }
    } else {
        TypeQualifiers::empty()
    }
}

/// Composite of a `void *`-involved ternary (C17 §6.5.15): `void *`
/// with the union of both pointees' qualifiers, so
/// `cond ? void_ptr : const_int_ptr` is `const void *` like GCC.
/// Outer pointer qualifiers drop (rvalues), matching GCC.
fn void_ptr_composite(a: &Ty, b: &Ty) -> Ty {
    let quals = pointer_pointee_quals(a) | pointer_pointee_quals(b);
    Ty::Pointer {
        qualifiers: TypeQualifiers::empty(),
        size: PtrSize::Default,
        pointee: Box::new(Ty::qualified(quals, Ty::Void)),
    }
}

/// The unsigned counterpart of a signed integer type.
fn corresponding_unsigned(ty: &Ty) -> Ty {
    match ty.unqualified() {
        Ty::Char | Ty::SignedChar => Ty::UnsignedChar,
        Ty::Short => Ty::UnsignedShort,
        Ty::Int => Ty::UnsignedInt,
        Ty::Long => Ty::UnsignedLong,
        Ty::LongLong => Ty::UnsignedLongLong,
        Ty::Int128 => Ty::UnsignedInt128,
        Ty::BitInt { width, .. } => Ty::BitInt { width: *width, signed: false },
        other => panic!("not a signed integer type: {other:?}"),
    }
}

/// Resolving a field through anonymous members: found with its member
/// path, missing, or present in several anonymous members at once.
enum FieldHit {
    Found(Vec<usize>),
    Miss,
    Ambiguous,
}

/// Whether a checked expression may appear left of `=` or under `&`:
/// variables (never functions, typedefs, or enumeration constants),
/// dereferences, subscripts, and members of lvalues (conversions look
/// through to their operand).
pub fn is_lvalue<'a>(expr: &CheckedExpr<'a>, decls: &[Binding]) -> bool {
    match &expr.kind {
        CheckedExprKind::Ident(id) => decls
            .get(id.0 as usize)
            .is_some_and(|binding| !matches!(binding.kind, BindingKind::Func | BindingKind::EnumConst { .. })),
        CheckedExprKind::Unary(crate::parse::UnaryOp::Deref, _) => true,
        // A complex part of an lvalue is itself an lvalue
        // (`__real__ x = 1.0`), like a struct member of one.
        CheckedExprKind::Unary(crate::parse::UnaryOp::Real, inner) | CheckedExprKind::Unary(crate::parse::UnaryOp::Imag, inner) => is_lvalue(inner, decls),
        // Array/pointer subscripts are lvalues, and so are vector
        // lanes (clang's intrinsic headers assign `__a[0] += __b[0]`;
        // GCC keeps them rvalues, but the lvalue reading is a strict
        // superset of the programs it accepts).
        CheckedExprKind::Subscript { .. } => true,
        // Compound<'a> literals are lvalues (C17 §6.5.2.5p5).
        CheckedExprKind::CompoundLiteral { .. } => true,
        CheckedExprKind::Member { base, arrow, .. } => *arrow || is_lvalue(base, decls),
        CheckedExprKind::Convert { expr, .. } => is_lvalue(expr, decls),
        _ => false,
    }
}

/// Whether `expr` designates a bit-field: a `Member` whose final field
/// carries a width. Conversions wrap the value without changing what it
/// designates, so they look through (like [`is_lvalue`]).
pub fn designates_bitfield<'a>(expr: &CheckedExpr<'a>) -> bool {
    match &expr.kind {
        CheckedExprKind::Member { bitfield, .. } => bitfield.is_some(),
        CheckedExprKind::Convert { expr, .. } => designates_bitfield(expr),
        _ => false,
    }
}

/// What a constraint letter selects: how operand lowering treats it
/// (an address, a value, a pinned register) or why it cannot.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LetterClass {
    /// A general-purpose register; `named` pins one (`"a"` is `rax`).
    Register(Option<&'static str>),
    /// A register with a high-byte form (x86-64 `"Q"`).
    HighByte,
    /// A memory operand: the operand's address goes to the template in
    /// a scratch register.
    Memory,
    /// An immediate integer constant, substituted textually.
    Immediate,
    /// A letter this machine has but this frontend cannot honor; the
    /// string names what it selects.
    Unsupported(&'static str),
}

/// The letters of a constraint body, as tokens: single characters,
/// except that an AArch64 `U`-prefixed form takes its lowercase suffix
/// with it (`Ump`, `Ush`, ...).
pub fn constraint_letters(body: &str) -> Vec<&str> {
    let mut letters = Vec::new();
    let mut rest = body;
    while let Some(first) = rest.chars().next() {
        let len = if first == 'U' {
            // `U` plus its lowercase suffix (`Ump`, `Ush`, ...).
            1 + rest[1..].find(|c: char| !c.is_ascii_lowercase()).unwrap_or(rest.len() - 1)
        } else {
            first.len_utf8()
        };
        letters.push(&rest[..len]);
        rest = &rest[len..];
    }
    letters
}

/// The class of one constraint letter on `arch`, or `None` when the
/// machine has no such letter. Machine letters are
/// architecture-specific: `"Q"` is a high-byte register on x86-64, a
/// base-register memory operand on AArch64, and no letter on RISC-V.
pub fn constraint_letter(arch: Arch, letter: &str) -> Option<LetterClass> {
    use Arch::*;
    let class = match (arch, letter) {
        // Registers.
        (_, "r" | "q" | "g" | "X") => LetterClass::Register(None),
        (X86_64, "Q") => LetterClass::HighByte,
        (X86_64, "a" | "A") => LetterClass::Register(Some("rax")),
        (X86_64, "b") => LetterClass::Register(Some("rbx")),
        (X86_64, "c") => LetterClass::Register(Some("rcx")),
        (X86_64, "d") => LetterClass::Register(Some("rdx")),
        (X86_64, "S") => LetterClass::Register(Some("rsi")),
        (X86_64, "D") => LetterClass::Register(Some("rdi")),
        // AArch64 `Uci`/`Ucj` (registers 8-11 and 12-15, for SVE ZA
        // indexing): any register does for plain uses.
        (Aarch64, "Uci" | "Ucj") => LetterClass::Register(None),
        // Memory.
        (_, "m" | "o") => LetterClass::Memory,
        (Aarch64, "Q") => LetterClass::Memory,
        (Aarch64, _) if letter.starts_with('U') => LetterClass::Memory,
        (Riscv64, "A") => LetterClass::Memory,
        // Immediates.
        (_, "i" | "n" | "s" | "I" | "J" | "K" | "L" | "M" | "N") => LetterClass::Immediate,
        (X86_64 | Aarch64, "Z") => LetterClass::Immediate,
        (X86_64, "e") => LetterClass::Immediate,
        // Letters these targets have that this frontend cannot honor.
        (Aarch64 | Riscv64, "S") => LetterClass::Unsupported("a symbolic address"),
        (Aarch64, "k") => LetterClass::Unsupported("the stack pointer"),
        (Aarch64, "w" | "x" | "y") => LetterClass::Unsupported("a floating-point or SIMD register"),
        // PowerPC64: `f` is an FPR, `v` a VMX register; `w` (VSX) and
        // `b` (a condition-register bit) have no native-backend class.
        (Ppc64, "f" | "v") => LetterClass::Register(None),
        (Ppc64, "w") => LetterClass::Unsupported("a VSX register"),
        (Ppc64, "b") => LetterClass::Unsupported("a condition-register bit"),
        (Aarch64, "Upl" | "Upa") => LetterClass::Unsupported("an SVE predicate register"),
        (_, "f") => LetterClass::Unsupported("a floating-point register"),
        _ => return None,
    };
    Some(class)
}

/// Whether an asm constraint's only alternative is memory: it names a
/// memory class and no register class, so the operand is an addressable
/// object's address, not a value. (A `"rm"` operand may take the
/// register alternative instead, and a matching constraint like `"0"`
/// inherits its target's kind.)
pub fn memory_only_constraint(constraint: &str, arch: Arch) -> bool {
    let body = constraint.trim_start_matches(['=', '+', '&']);
    let is_tie = !body.is_empty() && body.chars().all(|c| c.is_ascii_digit());
    let mut memory = false;
    let mut register = false;
    for letter in constraint_letters(body) {
        match constraint_letter(arch, letter) {
            Some(LetterClass::Memory) => memory = true,
            Some(LetterClass::Register(_) | LetterClass::HighByte) => register = true,
            _ => {}
        }
    }
    !is_tie && memory && !register
}

/// Whether an asm constraint names an immediate class (`i`, `n`, `s`
/// or a range letter). The operand may still have a register or memory
/// alternative (`"Ir"`): lowering then folds a constant expression so
/// the wrapper can substitute it, and the wrapper falls back to the
/// other alternative for anything else.
pub fn has_immediate_constraint(constraint: &str, arch: Arch) -> bool {
    let body = constraint.trim_start_matches(['=', '+', '&']);
    constraint_letters(body)
        .iter()
        .any(|letter| constraint_letter(arch, letter) == Some(LetterClass::Immediate))
}
