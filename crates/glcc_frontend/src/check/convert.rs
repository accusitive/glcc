//! Usual arithmetic conversions (C17 §6.3.1.8), implicit conversions,
//! and the lvalue, decay and null-pointer rules shared by checking.

use super::*;

impl<'a> Sema<'a> {
    // ---- usual arithmetic conversions (C17 §6.3.1.8) ----

    /// Promote a sub-`int` integer operand to `int` (or to `unsigned int`
    /// when `int` cannot represent every value — unreachable with
    /// the fixed widths of every supported target, kept for
    /// narrower-`int` targets). Non-integers
    /// (floats, pointers, structs) pass through untouched. Enums
    /// promote to their representation: plain `int` for ordinary
    /// enums, wider for sentinel values like `DW_CIE_ID_32`.
    pub fn integer_promote(&self, expr: CheckedExpr<'a>) -> CheckedExpr<'a> {
        // Complex over a sub-`int` component promotes component-wise
        // (`__complex__ char` computes as `__complex__ int`), mirroring
        // the scalar rule below.
        if let Ty::Complex(inner) = expr.ty.unqualified() {
            if let Some(rank) = int_rank(inner)
                && rank < int_rank(&Ty::Int).expect("Int has a rank")
            {
                let int_size = int_type_size(&Ty::Int, &self.target).expect("Int has a size");
                let target = if int_type_size(inner, &self.target).expect("rank implies size") < int_size {
                    Ty::Int
                } else {
                    Ty::UnsignedInt
                };
                return self.convert(expr, Ty::Complex(Box::new(target)));
            }
            return expr;
        }
        if let Ty::Enum(id) = expr.ty.unqualified() {
            let repr = self.enums[id.0 as usize].repr.clone();
            if repr == Ty::Int {
                return expr;
            }
            return self.convert(expr, repr);
        }
        // C23 bit-precise integers do not undergo the integer
        // promotions; their width is already known and UAC compares it
        // directly against the standard operand.
        if matches!(expr.ty.unqualified(), Ty::BitInt { .. }) {
            return expr;
        }
        let Some(rank) = int_rank(&expr.ty) else {
            return expr;
        };
        if rank >= int_rank(&Ty::Int).expect("Int has a rank") {
            return expr;
        }
        let int_size = int_type_size(&Ty::Int, &self.target).expect("Int has a size");
        let target = if int_type_size(&expr.ty, &self.target).expect("rank implies size") < int_size {
            Ty::Int
        } else {
            Ty::UnsignedInt
        };
        self.convert(expr, target)
    }

    /// Wrap `expr` in a conversion to `ty`, or return it unchanged when
    /// it already has that type.
    pub fn convert(&self, expr: CheckedExpr<'a>, ty: Ty) -> CheckedExpr<'a> {
        if expr.ty == ty {
            return expr;
        }
        let span = expr.span;
        CheckedExpr {
            ty: ty.clone(),
            span,
            kind: CheckedExprKind::Convert { expr: self.alloc(expr), ty },
        }
    }

    /// Default argument promotions for unprototyped/variadic call
    /// arguments: decay plus integer promotions plus `float` → `double`.
    pub(super) fn default_arg_promote(&self, expr: CheckedExpr<'a>) -> CheckedExpr<'a> {
        let expr = self.decay_checked(expr);
        let expr = self.integer_promote(expr);
        if expr.ty == Ty::Float { self.convert(expr, Ty::Double) } else { expr }
    }

    /// The common type of two promoted integer operands, following C17
    /// §6.3.1.8 rank/signedness/size rules. Anything non-integer falls
    /// back to the left side (callers only invoke this on arithmetic
    /// operands). Operands are always integer-promoted first (see
    /// `usual_arithmetic_conversions`), so sub-`int` types — the only
    /// ones whose signedness varies by target — never reach here;
    /// `target` is threaded anyway so the rules cannot drift.
    fn uac_integer_common(left: &Ty, right: &Ty, target: &crate::target::Target) -> Ty {
        if left == right {
            return left.clone();
        }
        let (Some(left_rank), Some(right_rank)) = (int_rank(left), int_rank(right)) else {
            return left.clone();
        };
        let left_signed = is_signed_int_in(left, target.char_signed).expect("rank implies signedness");
        let right_signed = is_signed_int_in(right, target.char_signed).expect("rank implies signedness");
        let left_bitint = matches!(left.unqualified(), Ty::BitInt { .. });
        let right_bitint = matches!(right.unqualified(), Ty::BitInt { .. });
        if left_bitint || right_bitint {
            // Standard operands have already been promoted, so these are
            // int/unsigned/long/... widths. A bit-precise operand keeps
            // its declared precision.
            let precision = |ty: &Ty| match ty.unqualified() {
                Ty::BitInt { width, .. } => u64::from(*width),
                other => u64::from(int_type_size(other, target).expect("rank implies size") * 8),
            };
            let (left_bits, right_bits) = (precision(left), precision(right));
            if left_bits != right_bits {
                return if left_bits > right_bits { left.clone() } else { right.clone() };
            }
            // Equal precision: a standard type outranks a bit-precise
            // one, and an unsigned type wins over a signed one.
            if left_signed == right_signed {
                return if left_bitint && !right_bitint { right.clone() } else { left.clone() };
            }
            return match (left_bitint, right_bitint) {
                (true, false) if right_signed => corresponding_unsigned(right),
                (true, false) => right.clone(),
                (false, true) if left_signed => corresponding_unsigned(left),
                (false, true) => left.clone(),
                _ => {
                    if left_signed {
                        corresponding_unsigned(left)
                    } else {
                        left.clone()
                    }
                }
            };
        }
        // Same signedness: the greater rank wins.
        if left_signed == right_signed {
            if left_rank >= right_rank {
                return left.clone();
            }
            return right.clone();
        }
        // Unsigned with rank at least the other's: the unsigned type wins.
        if !left_signed && left_rank >= right_rank {
            return left.clone();
        }
        if !right_signed && right_rank >= left_rank {
            return right.clone();
        }
        // Signed that can represent every value of the unsigned side wins.
        // For bit-precise integers the value width, not the padded storage
        // width, decides representability.
        let precision = |ty: &Ty| match ty.unqualified() {
            Ty::BitInt { width, .. } => u64::from(*width),
            other => u64::from(int_type_size(other, target).expect("rank implies size") * 8),
        };
        let left_size = precision(left);
        let right_size = precision(right);
        if left_signed && left_size > right_size {
            return left.clone();
        }
        if right_signed && right_size > left_size {
            return right.clone();
        }
        // Otherwise both convert to the unsigned counterpart of the signed type.
        if left_signed { corresponding_unsigned(left) } else { corresponding_unsigned(right) }
    }

    /// The common type of two arithmetic operands: the float/complex
    /// ladder first (so a `float`/`float` pair yields `float` rather
    /// than the left side), then the integer rules. LP64 default for
    /// target-free callers (unit tests); production paths use
    /// [`Sema::uac_common_type_in`] with the compilation target.
    pub fn uac_common_type(left: &Ty, right: &Ty) -> Ty {
        Self::uac_common_type_in(left, right, &crate::target::Target::LP64)
    }

    /// Target-parameterized [`Sema::uac_common_type`].
    pub fn uac_common_type_in(left: &Ty, right: &Ty, target: &crate::target::Target) -> Ty {
        let (left, right) = (left.unqualified(), right.unqualified());
        let complex = is_complex(left) || is_complex(right);
        let l = corresponding_real(left);
        let r = corresponding_real(right);
        let real = if l == Ty::Float128 || r == Ty::Float128 {
            Ty::Float128
        } else if l == Ty::LongDouble || r == Ty::LongDouble {
            Ty::LongDouble
        } else if l == Ty::Double || r == Ty::Double {
            Ty::Double
        } else if l == Ty::Float || r == Ty::Float {
            Ty::Float
        } else if l == Ty::Float16 || r == Ty::Float16 {
            // `_Float16` outranks every integer but sits below
            // `float`, so `half + 1` computes in half (`half + 1.0f`
            // in float).
            Ty::Float16
        } else {
            let common = Self::uac_integer_common(&l, &r, target);
            return if complex { complex_of(common) } else { common };
        };
        if complex { complex_of(real) } else { real }
    }

    /// Promote both operands, convert each to their common type, and
    /// return the pair plus that type.
    pub fn usual_arithmetic_conversions(&self, left: CheckedExpr<'a>, right: CheckedExpr<'a>) -> (CheckedExpr<'a>, CheckedExpr<'a>, Ty) {
        let left = self.integer_promote(left);
        let right = self.integer_promote(right);
        let common = Self::uac_common_type_in(&left.ty, &right.ty, &self.target);
        let left = self.convert(left, common.clone());
        let right = self.convert(right, common.clone());
        (left, right, common)
    }

    // ---- conversions at use sites ----

    /// The function type a designator is called through: identical to
    /// its declared type except that an async function's result is its
    /// `_Future(T)` handle. Every value-level use of the designator
    /// (decay under `&`, calls, assignment to pointers) sees this type,
    /// so calling an async function — directly or through a pointer —
    /// always yields the handle to await.
    pub(super) fn as_callable_ty(&self, ty: Ty, kind: &CheckedExprKind) -> Ty {
        let CheckedExprKind::Ident(id) = kind else {
            return ty;
        };
        if !self.decls[id.0 as usize].is_async {
            return ty;
        }
        let Ty::Func {
            ret,
            params,
            variadic,
            prototyped,
        } = ty
        else {
            return ty;
        };
        let handle = self.future_handle_of(&ret).expect("async function without a registered future handle");
        Ty::Func {
            ret: Box::new(handle),
            params,
            variadic,
            prototyped,
        }
    }

    /// Array-to-pointer and function-to-pointer decay (C17 §6.3.2.1p3/4),
    /// plus lvalue conversion's qualifier drop: a value's top-level
    /// qualifiers vanish when read (`const int` reads as `int`).
    /// Applied at use sites — never to `sizeof`/`&` operands, which see
    /// the un-decayed type. Qualification on array elements survives on
    /// the pointee (`const int[3]` decays to `const int *`); a
    /// qualifier on the array itself has no decayed form and drops.
    pub(super) fn decay_checked(&self, expr: CheckedExpr<'a>) -> CheckedExpr<'a> {
        let CheckedExpr { ty, span, kind } = expr;
        let expr = CheckedExpr {
            ty: ty.unqualified().clone(),
            span,
            kind,
        };
        let ty = match &expr.ty {
            Ty::Array { elem, quals, .. } => Ty::Pointer {
                qualifiers: *quals,
                size: PtrSize::Default,
                pointee: elem.clone(),
            },
            Ty::Func { .. } => Ty::Pointer {
                qualifiers: TypeQualifiers::empty(),
                size: PtrSize::Default,
                pointee: Box::new(self.as_callable_ty(expr.ty.clone(), &expr.kind)),
            },
            _ => return expr,
        };
        let CheckedExpr { span, kind, .. } = expr;
        // A `_Generic`'s value is its selected arm's value: decay that
        // arm alongside the node so both carry one type.
        let kind = match kind {
            CheckedExprKind::Generic { ctrl, index, assocs } => {
                let assocs = self.decay_generic_assoc(assocs, index);
                CheckedExprKind::Generic { ctrl, index, assocs }
            }
            CheckedExprKind::GenericTy { ty, index, assocs } => {
                let assocs = self.decay_generic_assoc(assocs, index);
                CheckedExprKind::GenericTy { ty, index, assocs }
            }
            kind => kind,
        };
        CheckedExpr { ty, span, kind }
    }

    /// Rebuild a `_Generic` association slice with the selected arm
    /// decayed alongside the node (arena slices are immutable).
    fn decay_generic_assoc(&self, assocs: &'a [(Option<Ty>, CheckedExpr<'a>)], index: usize) -> &'a [(Option<Ty>, CheckedExpr<'a>)] {
        let mut rebuilt = assocs.to_vec();
        if let Some((_, arm)) = rebuilt.get_mut(index) {
            *arm = self.decay_checked(arm.clone());
        }
        self.alloc_slice(rebuilt)
    }

    /// C23 `auto x = init`: the deduced type is the initializer's type
    /// after lvalue conversion (arrays and functions decay).
    pub(crate) fn auto_deduced_type(&self, init: &CheckedExpr<'a>) -> Ty {
        self.decay_checked(init.clone()).ty
    }

    /// Whether a checked expression may appear left of `=` or under `&`:
    /// variables (never functions, typedefs, or enumeration constants),
    /// dereferences, subscripts, and members of lvalues (conversions look
    /// through to their operand).
    pub(super) fn is_lvalue(&self, expr: &CheckedExpr<'a>) -> bool {
        is_lvalue(expr, &self.decls)
    }

    /// Whether `expr` designates a bit-field: a `Member` whose final
    /// field carries a width. Conversions wrap the value without
    /// changing what it designates, so they look through (like
    /// `is_lvalue`).
    pub(super) fn designates_bitfield(expr: &CheckedExpr<'a>) -> bool {
        designates_bitfield(expr)
    }

    /// Record the declaration whose address `&expr` takes: the `Ident`
    /// at the base of the operand's lvalue (`&x` marks `x`, `&s.f`
    /// and `&a[i]` mark `s`/`a`). `&*p` marks nothing (it is just
    /// `p`), and compound literals have no declaration to mark.
    /// Callers check validity first; non-lvalue shapes are ignored.
    pub(super) fn note_address_taken(&self, expr: &CheckedExpr<'a>) {
        match &expr.kind {
            CheckedExprKind::Ident(id) => self.mark_address_taken(*id),
            CheckedExprKind::Unary(crate::parse::UnaryOp::Real, inner) | CheckedExprKind::Unary(crate::parse::UnaryOp::Imag, inner) => self.note_address_taken(inner),
            CheckedExprKind::Member { base, .. } => self.note_address_taken(base),
            CheckedExprKind::Subscript { base, .. } => self.note_address_taken(base),
            CheckedExprKind::Convert { expr, .. } => self.note_address_taken(expr),
            _ => {}
        }
    }

    /// A null pointer constant is any integer constant expression with
    /// value zero (C17 §6.3.2.3p1): `0`, `0L`, `(0)`, `'\0'`, and folded
    /// forms like `1 - 1` all qualify — as does any of those cast to
    /// unqualified `void *` (`(void *)0`). A cast to a qualified
    /// `void *` does not count, matching GCC.
    pub(super) fn is_null_pointer_constant(&self, expr: &CheckedExpr<'a>, interner: &Interner) -> bool {
        if matches!(expr.ty.unqualified(), Ty::Nullptr) {
            return true;
        }
        if matches!(&expr.ty, Ty::Pointer { pointee, .. } if pointee.as_ref() == &Ty::Void)
            && let CheckedExprKind::Cast { expr, .. } | CheckedExprKind::Convert { expr, .. } = &expr.kind
        {
            return self.is_null_pointer_constant(expr, interner);
        }
        matches!(crate::eval::eval_const(expr, self, interner), Some(crate::eval::Value::Int(0)))
    }

    /// Convert `expr` as if by assignment to `target`: arithmetic to
    /// arithmetic, pointers to compatible (or `void *`) pointers, and
    /// null constants to pointers. Arrays and functions decay first
    /// (C17 §6.3.2.1), so string literals, array values, and function
    /// designators convert to their pointer types. One level of added
    /// pointer qualifiers is allowed (`char **` converts to
    /// `char *const *`, as `execvp` needs); anything else fails.
    pub(super) fn convert_for_assignment(&self, target: &Ty, expr: CheckedExpr<'a>, interner: &Interner) -> Result<CheckedExpr<'a>, CompileError> {
        let expr = self.decay_checked(expr);
        // An opaque intrinsic's result type is a guess (see
        // `Ia32Op::OpaqueIntrinsic`): assignment retypes it to the
        // target, and lowering rejects the call if it is reached.
        if matches!(expr.kind, CheckedExprKind::Ia32 { op: Ia32Op::OpaqueIntrinsic, .. }) {
            let CheckedExpr { span, kind, .. } = expr;
            return Ok(CheckedExpr { ty: target.clone(), span, kind });
        }
        // Top-level qualifiers on the source rvalue are meaningless
        // (the value is copied): a `const char *const` member of a
        // const object converts to `const char *`, like GCC. (The
        // target keeps its qualifiers for the result type; dropping a
        // qualifier *below* the top level still fails below.)
        let CheckedExpr { ty, span, kind } = expr;
        let expr = CheckedExpr {
            ty: ty.unqualified().clone(),
            span,
            kind,
        };
        // The same holds for a source pointer's own qualifier set
        // (`char *const` converts like `char *`); only qualifiers at
        // or below the pointee participate in compatibility.
        let expr = match expr.ty {
            Ty::Pointer { pointee, size, .. } => {
                let (span, kind) = (expr.span, expr.kind);
                CheckedExpr {
                    ty: Ty::Pointer {
                        qualifiers: TypeQualifiers::empty(),
                        size,
                        pointee,
                    },
                    span,
                    kind,
                }
            }
            _ => expr,
        };
        if expr.ty == *target {
            return Ok(expr);
        }
        // Same struct ignoring top-level qualifiers: the value is
        // copied, so adding `const` to the target (or copying from
        // a qualified source, already stripped above) is fine. Kept
        // as a retype rather than a `Convert` node, which has no
        // lowering for aggregates. Pointers keep their own
        // qualifier-addition rules below.
        if matches!(expr.ty.unqualified(), Ty::Struct(_)) && expr.ty.unqualified() == target.unqualified() {
            let CheckedExpr { span, kind, .. } = expr;
            return Ok(CheckedExpr { ty: target.clone(), span, kind });
        }
        // Same-shaped GNU vector, ignoring top-level qualifiers: like
        // the struct case, a value copy with no `Convert` lowering for
        // the aggregate shape (the MIR value moves bit-exact).
        if matches!(expr.ty.unqualified(), Ty::Vector { .. }) && expr.ty.unqualified() == target.unqualified() {
            let CheckedExpr { span, kind, .. } = expr;
            return Ok(CheckedExpr { ty: target.clone(), span, kind });
        }
        // Same-size GNU vectors of different spellings retype too
        // (GCC: vectors of the same overall size assign; clang's
        // intrinsic headers return `__v4si`-class values as
        // `__m128i`).
        if matches!(expr.ty.unqualified(), Ty::Vector { .. })
            && matches!(target.unqualified(), Ty::Vector { .. })
            && self.type_size(&expr.ty, interner) == self.type_size(target, interner)
        {
            let CheckedExpr { span, kind, .. } = expr;
            return Ok(CheckedExpr { ty: target.clone(), span, kind });
        }
        let span = expr.span;
        if matches!(target.unqualified(), Ty::Nullptr) {
            let from_same = matches!(expr.ty.unqualified(), Ty::Nullptr);
            let from_null = from_same
                || (is_integer(&expr.ty) && matches!(crate::eval::eval_const(&expr, self, interner), Some(crate::eval::Value::Int(0))))
                || (is_void_ptr(&expr.ty) && self.is_null_pointer_constant(&expr, interner));
            if !from_null {
                return Err(CompileError::new("conversion to `nullptr_t` requires `nullptr` or a null pointer constant", span));
            }
            if from_same {
                let CheckedExpr { span, kind, .. } = expr;
                return Ok(CheckedExpr { ty: target.clone(), span, kind });
            }
            return Ok(self.convert(expr, target.clone()));
        }
        if matches!(expr.ty.unqualified(), Ty::Nullptr) {
            if matches!(target.unqualified(), Ty::Pointer { .. } | Ty::Bool) {
                return Ok(self.convert(expr, target.clone()));
            }
            return Err(CompileError::new("cannot convert `nullptr_t` to a non-pointer type", span));
        }
        if is_arithmetic(&expr.ty) && is_arithmetic(target) {
            return Ok(self.convert(expr, target.clone()));
        }
        if let (Ty::Pointer { .. }, Ty::Pointer { .. }) = (target, &expr.ty) {
            if self.ptr_assign_compatible(target, &expr.ty, span) || is_void_ptr(target) || is_void_ptr(&expr.ty) {
                return Ok(self.convert(expr, target.clone()));
            }
            // Mismatched pointees (`float *` from `int *`), dropped
            // qualifiers, and object/function pointer mixes are only
            // diagnosed by GCC and clang (`-Wincompatible-pointer-types`,
            // `-Wdiscarded-qualifiers`), and `-w` silences them: every
            // pointer is one machine word, so the bits move untouched.
            self.warnings.borrow_mut().push(CompileError::warning("incompatible pointer types in assignment", span));
            return Ok(self.convert(expr, target.clone()));
        }
        // Windows `va_list` is a plain `char *` (MSVC's own headers
        // define it so, and the backend models it the same way): the
        // builtin spelling and pointers interconvert freely there.
        // Retyped rather than converted — like the struct case above,
        // so lvalue uses (`va_start(ap, x)`) keep their place.
        if self.target.os == Os::Windows && matches!((target, &expr.ty), (Ty::BuiltinVaList, Ty::Pointer { .. }) | (Ty::Pointer { .. }, Ty::BuiltinVaList)) {
            let CheckedExpr { span, kind, .. } = expr;
            return Ok(CheckedExpr { ty: target.clone(), span, kind });
        }
        if matches!(target, Ty::Pointer { .. }) && self.is_null_pointer_constant(&expr, interner) {
            return Ok(self.convert(expr, target.clone()));
        }
        // GCC accepts integer/pointer mixes with a warning
        // (`-Wint-conversion`, disabled in the torture suite): a
        // runtime address is just its bits, which the backend moves
        // untouched (integers and pointers share one representation).
        if matches!(target, Ty::Pointer { .. }) && is_integer(&expr.ty) {
            self.warnings
                .borrow_mut()
                .push(CompileError::new("assignment makes pointer from integer without a cast", span));
            return Ok(self.convert(expr, target.clone()));
        }
        if is_integer(target) && matches!(&expr.ty, Ty::Pointer { .. }) {
            self.warnings
                .borrow_mut()
                .push(CompileError::new("assignment makes integer from pointer without a cast", span));
            return Ok(self.convert(expr, target.clone()));
        }
        Err(CompileError::new("incompatible types in assignment", span))
    }

    /// Whether `source` converts to `target` by assignment (C17
    /// §6.5.16.1p1): pointers whose pointed-to types are compatible,
    /// where the target may add qualifiers. Adding `const` (or
    /// `volatile`) to the immediate pointee is silent (`char *`
    /// converts to `const char *`, as `execvp` needs); adding
    /// qualifiers deeper (`char **` to `const char **`) is a GCC
    /// warning, recorded for the parser to render. Dropping a
    /// qualifier or mismatched pointees stay incompatible. (Base
    /// qualifiers like `const char` live in `Ty::Qualified`, so they
    /// reach this check; only pointer-owned qualifiers like `*const`
    /// compare as sets.)
    fn ptr_assign_compatible(&self, target: &Ty, source: &Ty, span: Span) -> bool {
        match self.ptr_compat_kind(target, source) {
            PointeeConversion::No => false,
            PointeeConversion::Yes => true,
            PointeeConversion::Warns => {
                self.warnings.borrow_mut().push(CompileError::warning("assignment from incompatible pointer type", span));
                true
            }
        }
    }

    /// Pointee compatibility without diagnosing: the pure query behind
    /// `ptr_assign_compatible` (which adds the warning). Ternary
    /// composition needs both directions silently to prefer an exact
    /// (`Yes`) fit over a warning one.
    pub(super) fn ptr_compat_kind(&self, target: &Ty, source: &Ty) -> PointeeConversion {
        let (Ty::Pointer { qualifiers: qt, pointee: pt, .. }, Ty::Pointer { qualifiers: qs, pointee: ps, .. }) = (target, source) else {
            return PointeeConversion::No;
        };
        if !qs.iter().all(|q| qt.contains(q)) {
            return PointeeConversion::No;
        }
        self.pointee_conversion(pt, ps, 0)
    }

    /// Whether an enum and its representation integer type meet as
    /// pointees. C17 §6.7.2.2p4 makes `enum e` compatible with the
    /// integer type that holds its values, so `int *` and `enum e *`
    /// (for a `int`-represented enum) mix silently, like GCC. Two
    /// enums stay distinct types even with equal representations.
    pub(super) fn enum_repr_pair(&self, t: &Ty, s: &Ty) -> bool {
        match (t.unqualified(), s.unqualified()) {
            (Ty::Enum(id), other) | (other, Ty::Enum(id)) => !matches!(other, Ty::Enum(_)) && *other == self.enums[id.0 as usize].repr,
            _ => false,
        }
    }

    /// How a source pointee converts to a target pointee: qualifiers
    /// may only be added, and silently only at the outermost level.
    fn pointee_conversion(&self, target: &Ty, source: &Ty, depth: usize) -> PointeeConversion {
        match (target, source) {
            (Ty::Pointer { qualifiers: qt, pointee: pt, .. }, Ty::Pointer { qualifiers: qs, pointee: ps, .. }) => {
                if !qs.iter().all(|q| qt.contains(q)) {
                    return PointeeConversion::No;
                }
                self.pointee_conversion(pt, ps, depth + 1)
            }
            // Arrays convert element-wise when their bounds agree (an
            // absent bound combines with anything, like `types_compatible`):
            // `const char (*)[4]` from `char (*)[4]` is silent, matching
            // the `const char *` from `char *` rule, so element qualifiers
            // added here count as the outermost level.
            (Ty::Array { elem: et, quals: qt, bound: bt }, Ty::Array { elem: es, quals: qs, bound: bs }) => {
                if !qs.iter().all(|q| qt.contains(q)) {
                    return PointeeConversion::No;
                }
                if !Self::array_bounds_assign_compatible(bt, bs) {
                    return PointeeConversion::No;
                }
                self.pointee_conversion(et, es, depth)
            }
            (Ty::Qualified { quals: qt, inner: it }, Ty::Qualified { quals: qs, inner: is }) => {
                if !qs.iter().all(|q| qt.contains(q)) {
                    return PointeeConversion::No;
                }
                self.pointee_conversion(it, is, depth + 1)
            }
            // The target adds qualifiers: silent at the outermost
            // level (`const char *` from `char *`), a warning deeper
            // (`const char **` from `char **`, like GCC).
            (Ty::Qualified { inner, .. }, s) => match self.pointee_conversion(inner, s, depth + 1) {
                PointeeConversion::No => PointeeConversion::No,
                _ if depth == 0 => PointeeConversion::Yes,
                _ => PointeeConversion::Warns,
            },
            // The source is qualified where the target is not: dropping
            // qualifiers (`const char *` to `char *`) is a GCC warning,
            // accepted like the suite (built with `-w`) expects.
            (_, Ty::Qualified { .. }) => PointeeConversion::Warns,
            (t, s) => {
                if types_compatible(t, s) || self.enum_repr_pair(t, s) {
                    PointeeConversion::Yes
                } else if Self::signedness_only_pair(t, s, &self.target) {
                    // Pointee types differing only in signedness
                    // (`long *` from `unsigned long *`): a GCC warning,
                    // bit-identical underneath.
                    PointeeConversion::Warns
                } else {
                    PointeeConversion::No
                }
            }
        }
    }

    /// Whether two array bounds agree for pointer assignment (mirrors
    /// `types_compatible`'s bound rule): an absent bound combines with
    /// anything, otherwise both extents must match — except a VLA,
    /// which matches any bound (C17 §6.7.6.2p6; see
    /// `sema::bounds_compatible`).
    fn array_bounds_assign_compatible(a: &Option<ArrayBound>, b: &Option<ArrayBound>) -> bool {
        match (a, b) {
            (None, _) | (_, None) => true,
            (Some(ArrayBound::Star), _) | (_, Some(ArrayBound::Star)) => true,
            (Some(ArrayBound::Vla(_)), _) | (_, Some(ArrayBound::Vla(_))) => true,
            (Some(ArrayBound::Fixed(x)), Some(ArrayBound::Fixed(y))) => x == y,
        }
    }

    /// Whether two integer types differ only in signedness (`int`
    /// vs `unsigned`, `char` vs `unsigned char`): same size, same
    /// rank, opposite signedness. `_Bool` and enums are not sign pairs
    /// (kept strict). The rank guard keeps same-sized-but-unrelated
    /// pairs like `long`/`unsigned int` under LLP64 out. Plain `char`
    /// follows `char_signed` (unsigned on AArch64/RISC-V, so there
    /// `char` pairs with `unsigned char`, not `signed char`).
    fn signedness_only_pair(t: &Ty, s: &Ty, target: &crate::target::Target) -> bool {
        if matches!(t.unqualified(), Ty::Bool | Ty::Enum(_)) || matches!(s.unqualified(), Ty::Bool | Ty::Enum(_)) {
            return false;
        }
        let (Some(t_sign), Some(s_sign)) = (is_signed_int_in(t, target.char_signed), is_signed_int_in(s, target.char_signed)) else {
            return false;
        };
        t_sign != s_sign && int_rank(t) == int_rank(s) && int_type_size(t, target) == int_type_size(s, target)
    }

    /// The diagnostic for writing a `const`-qualified object: names
    /// the variable when the target is one (like GCC's
    /// "assignment of read-only variable 'x'"), else the location.
    pub(super) fn readonly_error(&self, expr: &CheckedExpr<'a>, interner: &Interner) -> CompileError {
        match &expr.kind {
            CheckedExprKind::Ident(id) => {
                let text = self.decls.get(id.0 as usize).and_then(|b| b.name).and_then(|n| interner.resolve(n)).unwrap_or("?");
                CompileError::new(format!("assignment of read-only variable '{text}'"), expr.span)
            }
            _ => CompileError::new("assignment of read-only location", expr.span),
        }
    }

    /// Check a condition expression: valid and scalar (C17 §6.8.4.1,
    /// §6.8.5.2). Callers discard the tree; the diagnostics are the
    /// point.
    pub fn check_condition(&self, expr: &Expr<'a>, interner: &Interner) -> Result<CheckedExpr<'a>, CompileError> {
        let checked = self.decay_checked(self.check_expr(expr, interner)?);
        if !is_scalar(&checked.ty) {
            return Err(CompileError::new("condition must have scalar type", checked.span));
        }
        Ok(checked)
    }

    /// Check an expression that must have integer type: `switch`
    /// controlling expressions and `case` labels (C17 §6.8.1p1,
    /// §6.8.4.2). `what` names the position for the message.
    pub fn check_integer_expr(&self, expr: &Expr<'a>, interner: &Interner, what: &str) -> Result<CheckedExpr<'a>, CompileError> {
        let checked = self.check_expr(expr, interner)?;
        if !is_integer(&checked.ty) {
            return Err(CompileError::new(format!("{what} must have integer type"), checked.span));
        }
        Ok(checked)
    }
}
