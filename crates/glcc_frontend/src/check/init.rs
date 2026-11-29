//! Initializer checking: scalar conversions, brace lists with C brace
//! elision, designators, and the array/VLA rules they need.

use super::*;

impl<'a> Sema<'a> {
    /// Check an initializer against its object's type, returning the
    /// checked form: scalar expressions convert as if by assignment;
    /// brace lists check member-by-member in declaration order (offsets
    /// need no layout — only member types and positions).
    pub fn check_initializer(&self, target: &Ty, init: &Initializer<'a>, interner: &Interner) -> Result<Initializer<'a>, CompileError> {
        match init {
            // Values arrive already checked (parsers check inline, where
            // scopes are live); here they only convert to the target.
            Initializer::Expr(expr) => {
                // `char s[] = "abc";` — a string literal initializes an
                // array of its own character type directly (C17
                // §6.7.9p14), with or without braces (the braced form
                // lands in `check_array_init` instead).
                if let Ty::Array { elem, bound, .. } = target.unqualified()
                    && matches!(expr.ty.unqualified(), Ty::Array { .. })
                        && let CheckedExprKind::Str(parts) = &expr.kind {
                            let lit_elem = self.string_elem_ty(parts);
                            if lit_elem.is_some_and(|lit| Self::string_elem_matches(elem, &lit)) {
                                // Same overlong-literal warning the
                                // braced path gets; only the fit check
                                // differs.
                                self.check_string_fit(parts, bound, expr.span(), interner);
                                return Ok(Initializer::Expr(expr.clone()));
                            }
                        }
                // A scalar against a struct/union (`.m = 0` for a mutex,
                // `= 5` for a one-member struct) initializes the first
                // member recursively — the elided-braces rule applied
                // to a designated target. Strings are excluded (a
                // struct never initializes from one), as are
                // struct-valued expressions (whole-struct assignment
                // converts directly).
                if matches!(target.unqualified(), Ty::Struct(_)) && is_scalar(&expr.ty) && !matches!(&expr.kind, CheckedExprKind::Str(_)) {
                    let single = vec![InitItem {
                        designators: &[],
                        init: self.alloc(Initializer::Expr(expr.clone())),
                        span: expr.span(),
                    }];
                    let span = expr.span();
                    return self.check_initializer(
                        target,
                        &Initializer::List {
                            items: self.alloc_slice(single),
                            span,
                        },
                        interner,
                    );
                }
                let converted = self.convert_for_assignment(target, expr.clone(), interner)?;
                Ok(Initializer::Expr(converted))
            }
            Initializer::List { items, span } => {
                let items = self.check_init_list(target, items, interner)?;
                // `char s[] = { "abc" };` — the braces are redundant
                // around a string literal initializing the character
                // array itself (C17 §6.7.9p14); collapse to the bare
                // form so sizing and lowering share one shape. The
                // element must match, or the item was already consumed
                // by the element (`char x[2][3] = { "ab" }`).
                if let Ty::Array { elem, .. } = target.unqualified()
                    && let [item] = items.as_slice()
                        && item.designators.is_empty()
                            && let Initializer::Expr(expr) = item.init
                                && let CheckedExprKind::Str(parts) = &expr.kind
                                    && self.string_elem_ty(parts).is_some_and(|lit| Self::string_elem_matches(elem, &lit)) {
                                        return Ok(Initializer::Expr(expr.clone()));
                                    }
                Ok(Initializer::List {
                    items: self.alloc_slice(items),
                    span: *span,
                })
            }
        }
    }

    /// Check a brace-enclosed list against `target`, resolving each item
    /// to the member or element type its designators (or position) select.
    fn check_init_list(&self, target: &Ty, items: &[InitItem<'a>], interner: &Interner) -> Result<Vec<InitItem<'a>>, CompileError> {
        // Qualification on the object itself never changes the
        // initializer shape (`const struct S s = {...}` initializes
        // like `struct S`).
        match target.unqualified() {
            Ty::Struct(id) => self.check_struct_init(*id, items, interner),
            Ty::Array { .. } => self.check_array_init(target.unqualified(), items, interner),
            // GNU vector initializer: at most one scalar item per lane
            // in order (GCC zero-fills the missing tail); designators
            // have no vector form.
            Ty::Vector { elem, len } => {
                let len = *len as usize;
                if items.len() > len {
                    return Err(CompileError::new("excess elements in vector initializer", items[len].span));
                }
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    if !item.designators.is_empty() {
                        return Err(CompileError::new("designator in vector initializer", item.span));
                    }
                    let checked = self.check_initializer(elem, item.init, interner)?;
                    out.push(InitItem {
                        designators: &[],
                        init: self.alloc(checked),
                        span: item.span,
                    });
                }
                Ok(out)
            }
            _ if is_scalar(target) => {
                // Redundant braces around a scalar are legal (`int x =
                // {{1}}`), but only for a single bare item.
                let [item] = items else {
                    return Err(CompileError::new(
                        "excess elements in scalar initializer",
                        items.get(1).map(|item| item.span).unwrap_or_default(),
                    ));
                };
                if !item.designators.is_empty() {
                    return Err(CompileError::new("designator in scalar initializer", item.span));
                }
                let checked = self.check_initializer(target, item.init, interner)?;
                Ok(vec![InitItem {
                    designators: &[],
                    init: self.alloc(checked),
                    span: item.span,
                }])
            }
            _ => Err(CompileError::new(
                "invalid initializer for type",
                items.first().map(|item| item.span).unwrap_or_default(),
            )),
        }
    }

    /// Check a brace list against a struct or union type. Bare items
    /// fill positionally with C brace elision: the cursor is a member
    /// path that descends into anonymous struct members, so `{1, 2}`
    /// for `{ struct { int a, b; }; int c; }` initializes `a` then
    /// `b`; an anonymous union is not transparent (`{1, 2}` for
    /// `{ union { int a, b; }; int c; }` is `a` then `c`, matching
    /// GCC).
    /// Designators (`.field`, possibly chained like `.a.b`, and `[i]`
    /// into member arrays) resolve to a member whose type checks the
    /// item; afterwards the cursor continues after the outermost
    /// designated member. Unions reject a second *bare* item, but
    /// designated items may repeat. Array designator positions stay
    /// loose (checked integer-typed, not tracked).
    fn check_struct_init(&self, id: StructId, items: &[InitItem<'a>], interner: &Interner) -> Result<Vec<InitItem<'a>>, CompileError> {
        let def = &self.structs[id.0 as usize];
        if !def.complete {
            return Err(CompileError::new(
                "initializer for incomplete type",
                items.first().map(|item| item.span).unwrap_or_default(),
            ));
        }
        let is_union = def.is_union;
        let mut cursor: Vec<usize> = Vec::new();
        self.normalize_cursor(id, &mut cursor);
        let mut bare = 0u32;
        let mut checked = Vec::with_capacity(items.len());
        let mut i = 0;
        while i < items.len() {
            let item = &items[i];
            if item.designators.is_empty() {
                if is_union {
                    if bare > 0 {
                        return Err(CompileError::new("excess elements in union initializer", item.span));
                    }
                    bare += 1;
                }
                // A braced list initializes the outermost anonymous
                // aggregate itself (`{{"a", "b"}}` fills the anonymous
                // member's fields), not its first leaf: climb past the
                // transparent descent below. Scalars keep leaf
                // behavior (brace elision into the first member).
                if matches!(item.init, Initializer::List { .. }) {
                    while cursor.len() > 1 {
                        cursor.pop();
                    }
                }
                let Some(member) = self.member_at(id, &cursor) else {
                    return Err(CompileError::new("too many initializers for struct", item.span));
                };
                let member_ty = member.ty.clone();
                // Brace elision (C17 §6.7.9p20): a bare scalar where a
                // subaggregate sits consumes this and following bare
                // scalars into that member (`{'X', 8, 9}` for `{char;
                // int[2];}`). The gathered run is checked as one
                // braced list, exactly like explicit braces.
                if self.needs_elision(&member_ty, item.init) {
                    let j = self.elision_span(&member_ty, items, i);
                    if j > i {
                        let sub = items[i..j].to_vec();
                        let span = sub.first().map(|it| it.span).unwrap_or(item.span).merge(sub.last().map(|it| it.span).unwrap_or(item.span));
                        let init = self.check_initializer(
                            &member_ty,
                            &Initializer::List {
                                items: self.alloc_slice(sub),
                                span,
                            },
                            interner,
                        )?;
                        let designators = self.alloc_slice(self.cursor_designators(id, &cursor, item.span));
                        self.advance_cursor(id, &mut cursor);
                        checked.push(InitItem {
                            designators,
                            init: self.alloc(init),
                            span: item.span,
                        });
                        i = j;
                        continue;
                    }
                }
                let init = self.check_initializer(&member_ty, item.init, interner)?;
                let designators = self.alloc_slice(self.cursor_designators(id, &cursor, item.span));
                self.advance_cursor(id, &mut cursor);
                checked.push(InitItem {
                    designators,
                    init: self.alloc(init),
                    span: item.span,
                });
                i += 1;
            } else {
                let (target_ty, outer, expanded) = self.resolve_designation(id, item.designators, interner)?;
                let init = self.check_initializer(&target_ty, item.init, interner)?;
                cursor = vec![outer + 1];
                self.normalize_cursor(id, &mut cursor);
                checked.push(InitItem {
                    designators: self.alloc_slice(expanded),
                    init: self.alloc(init),
                    span: item.span,
                });
                i += 1;
            }
        }
        Ok(checked)
    }

    /// Whether a bare item elides into an aggregate member/element: a
    /// scalar expression where an array or struct sits. Nested lists
    /// recurse normally, and a string literal initializes a character
    /// array directly (no elision).
    fn needs_elision(&self, member_ty: &Ty, init: &Initializer<'a>) -> bool {
        let Initializer::Expr(expr) = init else {
            return false;
        };
        match member_ty.unqualified() {
            Ty::Array { elem, .. } => {
                if let CheckedExprKind::Str(parts) = &expr.kind
                    && let Some(lit_elem) = self.string_elem_ty(parts) {
                        return !Self::string_elem_matches(elem, &lit_elem);
                    }
                true
            }
            // A struct-valued expression of the member's own type
            // initializes the whole member (C17 §6.7.9p13), not the
            // first scalar of an elided run; anything else elides.
            Ty::Struct(_) => expr.ty.unqualified() != member_ty.unqualified(),
            _ => false,
        }
    }

    /// Scalar slots inside a type: what one elided run may fill. `None`
    /// is unbounded (`[]`, or containing one): the run takes every
    /// following bare item.
    /// How many items `items[i..]` fill of `ty` under brace elision:
    /// each scalar takes one bare item, a string literal fills a whole
    /// character array, and aggregates recurse member by member — a
    /// union takes only its first member's share. Stops at designators
    /// and braced items. The result is where the next member's items
    /// begin.
    fn elision_span(&self, ty: &Ty, items: &[InitItem<'a>], i: usize) -> usize {
        let mut j = i;
        match ty.unqualified() {
            Ty::Array { elem, bound, .. } => {
                if self.string_item(items, j).is_some_and(|lit| Self::string_elem_matches(elem, &lit)) {
                    return j + 1;
                }
                match bound {
                    Some(ArrayBound::Fixed(n)) => {
                        for _ in 0..*n {
                            let next = self.elision_span(elem, items, j);
                            if next == j {
                                break;
                            }
                            j = next;
                        }
                    }
                    // Unbounded (`[]` or a flexible member): every
                    // following bare item is an element.
                    _ => {
                        while Self::bare_item(items, j) {
                            j += 1;
                        }
                    }
                }
            }
            Ty::Struct(id) => {
                let Some(def) = self.structs.get(id.0 as usize) else {
                    return j;
                };
                let members = if def.is_union { &def.members[..def.members.len().min(1)] } else { &def.members };
                for member in members {
                    let next = self.elision_span(&member.ty, items, j);
                    if next == j {
                        break;
                    }
                    j = next;
                }
            }
            _ => {
                if Self::bare_item(items, j) {
                    j += 1;
                }
            }
        }
        j
    }

    /// Whether `items[j]` is a bare expression item: brace elision
    /// feeds only un-designated expression items to a member.
    fn bare_item(items: &[InitItem<'a>], j: usize) -> bool {
        items.get(j).is_some_and(|item| item.designators.is_empty() && matches!(item.init, Initializer::Expr(_)))
    }

    /// Element type of a string literal under the selected dialect
    /// (C23 makes UTF-8 literals arrays of `unsigned char`).
    pub(super) fn string_elem_ty(&self, parts: &[crate::lexer::StringLiteral]) -> Option<Ty> {
        crate::eval::string_elem_ty_std(parts, self.target.wchar(), self.lang.standard_includes(crate::lang::Std::C23))
    }

    /// Element type of the bare string-literal item at `items[j]`, if
    /// any: a string fills a whole character array as one item.
    fn string_item(&self, items: &[InitItem<'a>], j: usize) -> Option<Ty> {
        let item = items.get(j)?;
        if !item.designators.is_empty() {
            return None;
        }
        let Initializer::Expr(expr) = item.init else {
            return None;
        };
        let CheckedExprKind::Str(parts) = &expr.kind else {
            return None;
        };
        self.string_elem_ty(parts)
    }

    /// The member at a cursor path, walking nested structs. `None` when
    /// the path runs past the end (or through a missing definition).
    fn member_at(&self, mut id: StructId, cursor: &[usize]) -> Option<&Member> {
        let mut found = None;
        for &index in cursor {
            let member = self.structs.get(id.0 as usize)?.members.get(index)?;
            if let Ty::Struct(next) = member.ty.unqualified() {
                id = *next;
            }
            found = Some(member);
        }
        found
    }

    /// Explicit member path for a positional item at `cursor`. The
    /// backend addresses members positionally and does not descend
    /// anonymous aggregates on its own, so bare items that land inside
    /// one carry those hops as designators. Plain root members stay
    /// bare: their position still covers them, and positional items
    /// skip unnamed bit-fields.
    fn cursor_designators(&self, root: StructId, cursor: &[usize], span: Span) -> Vec<Designator<'a>> {
        if let [index] = cursor
            && self.structs[root.0 as usize]
                .members
                .get(*index)
                .is_some_and(|member| member.name.is_some() || member.bitfield.is_some())
        {
            return Vec::new();
        }
        let mut designators = Vec::with_capacity(cursor.len());
        let mut id = root;
        for (depth, &index) in cursor.iter().enumerate() {
            let Some(member) = self.structs[id.0 as usize].members.get(index) else {
                break;
            };
            if depth + 1 == cursor.len() {
                designators.push(match member.name {
                    Some(name) => Designator::Field { name, span },
                    None => Designator::AnonField { index: index as u32, span },
                });
            } else {
                designators.push(Designator::AnonField { index: index as u32, span });
                let Ty::Struct(next) = member.ty.unqualified() else {
                    break;
                };
                id = *next;
            }
        }
        designators
    }

    /// Descend a cursor into anonymous *struct* members (which bare
    /// items initialize transparently); an anonymous union is not
    /// transparent — its initializer covers the first member only —
    /// so the cursor stops at it. An empty cursor starts at the first
    /// member; out-of-range and incomplete stops stay put for the
    /// caller to diagnose; a local visited set guards pathological
    /// recursive types.
    fn normalize_cursor(&self, id: StructId, cursor: &mut Vec<usize>) {
        if cursor.is_empty() {
            cursor.push(0);
        }
        let mut visiting = Vec::new();
        loop {
            let Some(member) = self.member_at(id, cursor) else {
                break;
            };
            if member.name.is_some() {
                break;
            }
            let Ty::Struct(inner) = member.ty.unqualified() else {
                break;
            };
            if visiting.contains(inner) {
                break;
            }
            if !self.structs.get(inner.0 as usize).is_some_and(|d| d.complete && !d.is_union) {
                break;
            }
            visiting.push(*inner);
            cursor.push(0);
        }
    }

    /// Advance a (valid, normalized) cursor past its member, carrying
    /// past exhausted levels; running past the top level parks at
    /// `[member count]`, which reads as past-the-end.
    fn advance_cursor(&self, root: StructId, cursor: &mut Vec<usize>) {
        if let Some(last) = cursor.last_mut() {
            *last += 1;
        } else {
            cursor.push(0);
            return;
        }
        loop {
            let parent_len = cursor.len() - 1;
            let count = self.level_count(root, &cursor[..parent_len]);
            match count {
                Some(n) if cursor[parent_len] < n => break,
                _ => {
                    cursor.pop();
                    if let Some(parent) = cursor.last_mut() {
                        *parent += 1;
                    } else {
                        cursor.push(self.structs.get(root.0 as usize).map(|d| d.members.len()).unwrap_or(0));
                        return;
                    }
                }
            }
        }
        self.normalize_cursor(root, cursor);
    }

    /// Member count at the struct reached by walking `prefix` from
    /// `root` (cursor paths cross only structs, so anything else is a
    /// broken path).
    fn level_count(&self, root: StructId, prefix: &[usize]) -> Option<usize> {
        let mut id = root;
        for &index in prefix {
            let member = self.structs.get(id.0 as usize)?.members.get(index)?;
            let Ty::Struct(next) = member.ty.unqualified() else {
                return None;
            };
            id = *next;
        }
        Some(self.structs.get(id.0 as usize)?.members.len())
    }

    /// Resolve a struct-initializer item's designators to the
    /// initialized type plus the outermost member index (where a
    /// following bare item continues).
    fn resolve_designation(&self, id: StructId, designators: &[Designator<'a>], interner: &Interner) -> Result<(Ty, usize, Vec<Designator<'a>>), CompileError> {
        let (target, Some(outer), expanded) = self.walk_designation(Ty::Struct(id), designators, interner)? else {
            unreachable!("a designation always resolves an outermost member")
        };
        Ok((target, outer, expanded))
    }

    /// Walk a designator chain from `start` to the designated type.
    /// `.field` searches the current struct, descending through
    /// anonymous members; `[i]` selects into an array (checked
    /// integer-typed, like array initializers). Also returns the
    /// outermost member index of the first `.field` hop (`None` for
    /// array starts, where no member continues), and the chain with
    /// anonymous-member hops made explicit: the backend addresses
    /// members positionally and never searches by name.
    fn walk_designation(&self, start: Ty, designators: &[Designator<'a>], interner: &Interner) -> Result<(Ty, Option<usize>, Vec<Designator<'a>>), CompileError> {
        let mut target = start;
        let mut outer: Option<usize> = None;
        let mut expanded: Vec<Designator<'a>> = Vec::with_capacity(designators.len());
        let mut visiting = Vec::new();
        for designator in designators {
            match (designator, target.unqualified()) {
                (Designator::Field { name, span }, Ty::Struct(cid)) => {
                    let path = match self.find_field(*cid, *name, &mut visiting) {
                        FieldHit::Found(path) => self.alloc_slice(path),
                        FieldHit::Miss => return Err(self.no_member_error(*cid, *name, *span, interner)),
                        FieldHit::Ambiguous => {
                            let text = interner.resolve(*name).unwrap_or("?");
                            return Err(CompileError::new(format!("ambiguous member '{text}' (found in several anonymous members)"), *span).with_code(DiagCode::AmbiguousMember));
                        }
                    };
                    if outer.is_none() {
                        outer = Some(path[0]);
                    }
                    // Hops through anonymous members become explicit
                    // member indices: the backend addresses members
                    // positionally and never searches by name.
                    for &index in &path[..path.len() - 1] {
                        expanded.push(Designator::AnonField { index: index as u32, span: *span });
                    }
                    expanded.push(Designator::Field { name: *name, span: *span });
                    for &index in path {
                        let Ty::Struct(cur) = target.unqualified() else {
                            unreachable!("designator path crosses only structs")
                        };
                        target = self.structs[cur.0 as usize].members[index].ty.clone();
                    }
                }
                (Designator::AnonField { index, span }, Ty::Struct(cid)) => {
                    if outer.is_none() {
                        outer = Some(*index as usize);
                    }
                    let Some(member) = self.structs[cid.0 as usize].members.get(*index as usize) else {
                        return Err(CompileError::new("no such member", *span));
                    };
                    target = member.ty.clone();
                    expanded.push(designator.clone());
                }
                (Designator::Field { span, .. } | Designator::AnonField { span, .. }, Ty::Array { .. }) => {
                    return Err(CompileError::new("field designator in array initializer", *span));
                }
                (Designator::Field { name, .. }, _) => {
                    let text = interner.resolve(*name).unwrap_or("?");
                    return Err(CompileError::new(format!("no member named '{text}'"), designator.span()).with_code(DiagCode::NoSuchMember));
                }
                (Designator::AnonField { span, .. }, _) => {
                    return Err(CompileError::new("field designator for non-struct type", *span));
                }
                (Designator::Index { index, span }, Ty::Array { elem, .. }) => {
                    if !is_integer(&index.ty) {
                        return Err(CompileError::new("array designator must have integer type", *span));
                    }
                    target = elem.as_ref().clone();
                    expanded.push(designator.clone());
                }
                (Designator::Index { span, .. }, Ty::Struct(_)) => {
                    return Err(CompileError::new("array designator in struct initializer", *span));
                }
                (Designator::Index { span, .. }, _) => {
                    return Err(CompileError::new("array designator for non-array type", *span));
                }
            }
        }
        Ok((target, outer, expanded))
    }

    /// Whether a type is variably modified (C17 §6.7.6p3): an array
    /// with a `[*]` bound or a bound that is not a non-negative
    /// integer constant, or (recursively) containing one. Function
    /// types stop the search: prototypes may be variably modified
    /// (`void f(int n, int a[n]);` is fine at file scope).
    pub(crate) fn is_variably_modified(&self, ty: &Ty, interner: &Interner) -> bool {
        match ty {
            Ty::Array {
                bound: Some(ArrayBound::Star) | Some(ArrayBound::Vla(_)),
                ..
            } => true,
            Ty::Array { elem, .. } => self.is_variably_modified(elem, interner),
            Ty::Pointer { pointee, .. } => self.is_variably_modified(pointee, interner),
            Ty::Qualified { inner, .. } => self.is_variably_modified(inner, interner),
            Ty::Func { .. } => false,
            _ => false,
        }
    }

    /// Whether a type is itself a variable length array type
    /// (C17 §6.7.6.2p3): an array with a `[*]`/non-constant bound, or
    /// an array whose element type is one. Pointers stop the search:
    /// a pointer to a VLA is variably modified but not a VLA, so
    /// having static storage is fine for it (C17 §6.7.6.2p2).
    pub(crate) fn is_vla_type(&self, ty: &Ty, interner: &Interner) -> bool {
        match ty {
            Ty::Array {
                bound: Some(ArrayBound::Star) | Some(ArrayBound::Vla(_)),
                ..
            } => true,
            Ty::Array { elem, .. } => self.is_vla_type(elem, interner),
            Ty::Qualified { inner, .. } => self.is_vla_type(inner, interner),
            _ => false,
        }
    }

    /// Check a brace list against an array type. Positional items fill in
    /// order; `[i]` designators select positions. Indices fold here: an
    /// index past the bound is a constraint violation, while plain
    /// excess elements are a GCC/clang warning (an error only under
    /// `-pedantic-errors`), recorded for the parser to render. When an
    /// index does not fold, positions are untrackable and excess checks
    /// are skipped. A single string literal initializes a character
    /// array (C17 §6.7.9p14) with fit validated through `string_length`
    /// (an overlong literal warns, like GCC). A variable-length array
    /// cannot be initialized — except with an empty brace list, which
    /// GCC accepts.
    fn check_array_init(&self, target: &Ty, items: &[InitItem<'a>], interner: &Interner) -> Result<Vec<InitItem<'a>>, CompileError> {
        let Ty::Array { elem, bound, .. } = target else {
            unreachable!("array initializer needs an array type")
        };
        if let [item] = items
            && item.designators.is_empty() && matches!(item.init, Initializer::Expr (expr) if matches!(expr.ty.unqualified(), Ty::Array { .. }))
                && let Initializer::Expr(expr) = item.init
                    && let CheckedExprKind::Str(parts) = &expr.kind {
                        let lit_elem = self.string_elem_ty(parts);
                        if lit_elem.is_some_and(|lit| Self::string_elem_matches(elem, &lit)) {
                            self.check_string_fit(parts, bound, item.span, interner);
                            return Ok(vec![item.clone()]);
                        }
                    }
        if !items.is_empty() && self.is_variably_modified(target, interner) {
            return Err(CompileError::new(
                "variable-sized object may not be initialized",
                items.first().map(|item| item.span).unwrap_or_default(),
            ));
        }
        // A known bound limits positions; `[]`, `[*]`, and VLAs impose
        // none.
        let count = match bound {
            Some(ArrayBound::Fixed(n)) => Some(*n),
            _ => None,
        };
        let mut checked = Vec::with_capacity(items.len());
        let mut next: u64 = 0;
        let mut trackable = true;
        let mut i = 0;
        while i < items.len() {
            let item = &items[i];
            let mut pos = next;
            let mut designated = false;
            let mut target = elem.as_ref().clone();
            let mut designators = item.designators.to_vec();
            if let Some((first, rest)) = item.designators.split_first() {
                let Designator::Index { index, span } = first else {
                    return Err(CompileError::new("field designator in array initializer", first.span()));
                };
                if !is_integer(&index.ty) {
                    return Err(CompileError::new("array designator must have integer type", *span));
                }
                designated = true;
                match crate::eval::eval_const(index, self, interner) {
                    Some(crate::eval::Value::Int(n)) if n >= 0 => {
                        pos = u64::try_from(n).unwrap_or(u64::MAX);
                    }
                    _ => trackable = false,
                }
                // The first index selects into this array; deeper
                // designators (`[i].field`, `[i][j]`) belong to the
                // element and resolve (and check the value) there.
                if !rest.is_empty() {
                    let (ty, _, expanded) = self.walk_designation(target, rest, interner)?;
                    target = ty;
                    designators = Vec::with_capacity(1 + expanded.len());
                    designators.push(first.clone());
                    designators.extend(expanded);
                }
            }
            if trackable {
                if let Some(n) = count
                    && pos >= n {
                        if designated {
                            return Err(CompileError::new("array index in initializer exceeds array bounds", item.span));
                        }
                        // Plain excess is a warning under both GCC and
                        // clang (an error only with `-pedantic-errors`).
                        // Drop the element rather than carrying it: the
                        // backend lowers items by offset with no bound of
                        // its own, so keeping it writes past the object.
                        self.warnings.borrow_mut().push(CompileError::warning("excess elements in array initializer", item.span));
                        i += 1;
                        continue;
                    }
                next = pos.saturating_add(1);
            }
            // Brace elision into an aggregate element (`struct P a[] =
            // {1, 2, ...}`): gather this and following bare scalars as
            // one element's braced list, consuming a single position.
            if item.designators.is_empty() && self.needs_elision(elem, item.init) {
                let j = self.elision_span(elem, items, i);
                if j > i {
                    let sub = items[i..j].to_vec();
                    let span = sub.first().map(|it| it.span).unwrap_or(item.span).merge(sub.last().map(|it| it.span).unwrap_or(item.span));
                    let init = self.check_initializer(
                        elem,
                        &Initializer::List {
                            items: self.alloc_slice(sub),
                            span,
                        },
                        interner,
                    )?;
                    checked.push(InitItem {
                        designators: &[],
                        init: self.alloc(init),
                        span: item.span,
                    });
                    i = j;
                    continue;
                }
            }
            let init = self.check_initializer(&target, item.init, interner)?;
            checked.push(InitItem {
                designators: self.alloc_slice(designators),
                init: self.alloc(init),
                span: item.span,
            });
            i += 1;
        }
        Ok(checked)
    }

    /// Whether a string literal with element type `lit_elem`
    /// initializes an array of `target_elem` directly: the same
    /// element type, or any two narrow character types
    /// (`unsigned char s[] = "x"`).
    fn string_elem_matches(target_elem: &Ty, lit_elem: &Ty) -> bool {
        let narrow = |t: &Ty| matches!(t.unqualified(), Ty::Char | Ty::SignedChar | Ty::UnsignedChar);
        (narrow(target_elem) && narrow(lit_elem)) || target_elem.unqualified() == lit_elem.unqualified()
    }

    /// Validate a string literal against a character array bound (C17
    /// §6.7.9p14): the bytes must fit, dropping the NUL when exactly
    /// full. An overlong literal is a GCC warning, recorded for the
    /// parser to render; an unknown length or bound skips silently.
    fn check_string_fit(&self, parts: &[crate::lexer::StringLiteral], bound: &Option<ArrayBound>, span: Span, interner: &Interner) {
        let Some(len) = crate::eval::string_length(parts, interner) else {
            return;
        };
        let Some(ArrayBound::Fixed(n)) = bound else {
            return;
        };
        let n = *n;
        if len > n {
            self.warnings
                .borrow_mut()
                .push(CompileError::new("initializer-string for array of characters is too long", span));
        }
    }

    /// Complete a compound literal's array of unknown size from its
    /// initializer (C17 §6.5.2.5p3), like `complete_array_bound` does
    /// for a declaration's `[]`: `(int[]){1, 2}` is `int[3]`, and
    /// `(char[]){"ab"}` is `char[3]` (NUL included). Only the
    /// outermost dimension completes, and only when every designator
    /// folds; anything else keeps the incomplete type for the caller
    /// to reject.
    pub(crate) fn complete_compound_ty(&self, ty: &Ty, init: &Initializer<'a>, interner: &Interner) -> Ty {
        let Ty::Array { elem, quals, bound: None } = ty else {
            return ty.clone();
        };
        // `(char[]){"ab"}`: the single string form sizes with its NUL.
        // The braced shape collapses to the bare `Expr<'a>` one at check
        // time (see `check_initializer`), so accept either.
        let string = match init {
            Initializer::Expr(expr) => Some(expr),
            Initializer::List { items, .. } => match items {
                [item] if item.designators.is_empty() => match item.init {
                    Initializer::Expr(expr) => Some(expr),
                    _ => None,
                },
                _ => None,
            },
        };
        if let Some(expr) = string
            && let CheckedExprKind::Str(parts) = &expr.kind {
                let lit_elem = self.string_elem_ty(parts);
                if lit_elem.is_some_and(|lit| Self::string_elem_matches(elem, &lit)) {
                    match crate::eval::string_length(parts, interner) {
                        Some(len) => {
                            return Ty::Array {
                                elem: elem.clone(),
                                quals: *quals,
                                bound: Some(ArrayBound::Fixed(len.saturating_add(1))),
                            };
                        }
                        None => return ty.clone(),
                    }
                }
            }
        let Initializer::List { items, .. } = init else {
            return ty.clone();
        };
        // Mirror `complete_array_bound`'s tracking: bare items fill in
        // order, `[i]` selects; anything untrackable leaves the type
        // incomplete.
        let mut next: u64 = 0;
        let mut max: u64 = 0;
        for item in items.iter() {
            let mut pos = next;
            let mut designated = false;
            for designator in item.designators {
                match designator {
                    Designator::Index { index, .. } if !designated => {
                        designated = true;
                        match crate::eval::eval_const(index, self, interner) {
                            Some(crate::eval::Value::Int(n)) if n >= 0 => {
                                pos = u64::try_from(n).unwrap_or(u64::MAX);
                            }
                            _ => return ty.clone(),
                        }
                    }
                    Designator::Index { .. } => {}
                    Designator::Field { .. } | Designator::AnonField { .. } => return ty.clone(),
                }
            }
            max = max.max(pos.saturating_add(1));
            next = pos.saturating_add(1);
        }
        Ty::Array {
            elem: elem.clone(),
            quals: *quals,
            bound: Some(ArrayBound::Fixed(max)),
        }
    }
}
