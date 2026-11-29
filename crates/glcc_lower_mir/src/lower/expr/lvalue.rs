use super::super::*;

impl<'s, 'i> Lowerer<'s, 'i> {
    /// Whether `va_list` behaves as GCC's array-of-one-tag (value is
    /// the tag's address, never a load). MSVC's `va_list` is a plain
    /// pointer: its value is the cursor it holds.
    pub(crate) fn va_list_is_array(&self) -> bool {
        !matches!(self.sema.target.os, fe::target::Os::Windows)
    }

    /// Whether an expression denotes array storage decayed to a
    /// pointer (its value is its address, never a load): array idents,
    /// members, and rows, through assignment-inserted conversions. The
    /// checker decays some nodes to pointers (same kind, new type),
    /// so declared types — not node types — decide array-backed
    /// bases. MIR twin of the legacy backend's `expr_denotes_array`.
    pub(crate) fn expr_denotes_array(&self, e: &fe::check::CheckedExpr) -> bool {
        // A `va_list` names its tag object the way an array names its
        // storage: the value is the address, never a load — whether it
        // arrives as an ident, a member, or an element. Where the ABI
        // spells `va_list` as a plain pointer (Win64), its value is a
        // load instead.
        match e.ty.unqualified() {
            fe::parse::Ty::Array { .. } => return true,
            fe::parse::Ty::BuiltinVaList => return self.va_list_is_array(),
            _ => {}
        }
        match &e.kind {
            fe::check::CheckedExprKind::Cast { expr, .. } | fe::check::CheckedExprKind::Convert { expr, .. } => self.expr_denotes_array(expr),
            // A decayed array literal (`(int[]){1, 2}` as an `int *`):
            // the kind keeps the pre-decay array type while the node
            // carries the pointer, so the object is the address.
            fe::check::CheckedExprKind::CompoundLiteral { ty, .. } => {
                matches!(ty.unqualified(), fe::parse::Ty::Array { .. })
            }
            fe::check::CheckedExprKind::Subscript { base, .. } => match self.subscript_step_ty(base) {
                Some(t) => match t.unqualified() {
                    fe::parse::Ty::Array { .. } => true,
                    fe::parse::Ty::BuiltinVaList => self.va_list_is_array(),
                    _ => false,
                },
                // `(p - 1)[i]`, `f()[i]`: the base is a pointer-valued
                // expression whose step no declaration names. A
                // pointer-to-array base still addresses the row — the
                // decayed node's value is the row's address, never a
                // load.
                None => matches!(
                    base.ty.unqualified(),
                    fe::parse::Ty::Pointer { pointee, .. } if matches!(pointee.unqualified(), fe::parse::Ty::Array { .. })
                ),
            },
            // Dereference to an object type (`*app` for a `va_list`,
            // `*p` for an array): the value is the address. The
            // checker decays array-typed dereferences to pointers in
            // subscript and assignment positions (same `kind`, new
            // `ty`), so the operand's pointee must be consulted.
            fe::check::CheckedExprKind::Unary(fe::parse::UnaryOp::Deref, ptr) => {
                matches!(ptr.ty.unqualified(), fe::parse::Ty::Pointer { pointee, .. }
                    if matches!(pointee.unqualified(), fe::parse::Ty::Array { .. })
                        || (matches!(pointee.unqualified(), fe::parse::Ty::BuiltinVaList) && self.va_list_is_array()))
            }
            _ => self.subscript_base_is_array(e),
        }
    }

    /// Element type a subscript steps over, before decay: for `m[i]`
    /// of `int m[2][3]` that's the row `int[3]`, even though the
    /// checker decayed the node itself to `int *`. `None` when the
    /// base is not array-backed (plain pointers step by the node's
    /// own pointee type).
    pub(crate) fn subscript_step_ty(&self, base: &fe::check::CheckedExpr) -> Option<fe::parse::Ty> {
        let ty = match &base.kind {
            fe::check::CheckedExprKind::Ident(id) => self.sema.decls[id.0 as usize].ty.clone(),
            fe::check::CheckedExprKind::Member { base: inner, path, .. } => self.member_path_ty(inner, path)?,
            // `m[i][j]`: step over elements of `m[i]`'s row.
            fe::check::CheckedExprKind::Subscript { base: inner, .. } => {
                let row = self.subscript_step_ty(inner)?;
                return match row.unqualified() {
                    fe::parse::Ty::Array { elem, .. } => Some(elem.as_ref().clone()),
                    _ => None,
                };
            }
            // `(*p)[i]`: the checker decayed `*p` from array to
            // pointer-to-element (same `kind`, new `ty`), so the
            // declaration cannot name the step. The decayed pointer
            // itself does.
            fe::check::CheckedExprKind::Unary(fe::parse::UnaryOp::Deref, _) => {
                return match base.ty.unqualified() {
                    fe::parse::Ty::Pointer { pointee, .. } => Some(pointee.as_ref().clone()),
                    fe::parse::Ty::Array { elem, .. } => Some(elem.as_ref().clone()),
                    _ => None,
                };
            }
            _ => return None,
        };
        match ty.unqualified() {
            fe::parse::Ty::Array { elem, .. } => Some(elem.as_ref().clone()),
            // A pointer operand steps over its pointee: `pp[i]` moves
            // by `sizeof *pp`, same as `arr[i]` moves by the element.
            fe::parse::Ty::Pointer { pointee, .. } => Some(pointee.as_ref().clone()),
            _ => None,
        }
    }

    /// Whether a subscript's base denotes an array object, so `b[i]`
    /// steps over array storage rather than a loaded pointer.
    pub(crate) fn subscript_base_is_array(&self, e: &fe::check::CheckedExpr) -> bool {
        let va_array = self.va_list_is_array();
        match &e.kind {
            // `arr[i]`: the slot holds the elements themselves. A
            // `va_list` ident behaves the same way where the ABI models
            // it as an array: its value is the tag object's address,
            // never a load.
            fe::check::CheckedExprKind::Ident(id) => match self.sema.decls[id.0 as usize].ty.unqualified() {
                fe::parse::Ty::Array { .. } => true,
                fe::parse::Ty::BuiltinVaList => va_array,
                _ => false,
            },
            fe::check::CheckedExprKind::Member { base: inner, path, .. } => match self.member_path_ty(inner, path).as_ref().map(|t| t.unqualified()) {
                Some(fe::parse::Ty::Array { .. }) => true,
                Some(fe::parse::Ty::BuiltinVaList) => va_array,
                _ => false,
            },
            // `a[i][j]`: the row itself is address-backed iff its own
            // base denotes an array object — recurse, since the
            // checker decays the row to a pointer (same `kind`, new
            // `ty`), which a type test cannot see through. A loaded
            // pointer row (`pp[i][j]`) recurses to `false`.
            fe::check::CheckedExprKind::Subscript { base: inner, .. } => self.subscript_base_is_array(inner),
            _ => false,
        }
    }

    /// Declared type at the end of a member path, for array-storage
    /// questions: walks struct definitions from the base, so checker
    /// decay along the way cannot hide an array member.
    pub(crate) fn member_path_ty(&self, inner: &fe::check::CheckedExpr, path: &[usize]) -> Option<fe::parse::Ty> {
        let mut ty: fe::parse::Ty = match inner.ty.unqualified() {
            fe::parse::Ty::Struct(id) => fe::parse::Ty::Struct(*id),
            fe::parse::Ty::Pointer { pointee, .. } => (**pointee).unqualified().clone(),
            _ => return None,
        };
        for &index in path {
            let fe::parse::Ty::Struct(cur) = ty.unqualified() else {
                return None;
            };
            ty = self.sema.structs[cur.0 as usize].members[index].ty.clone();
        }
        Some(ty)
    }
}
