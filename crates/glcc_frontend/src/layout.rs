//! Struct/union layout and type sizes (`sizeof`).
//!
//! All queries read `Sema::target`, so sizes follow the target being
//! compiled for. Anything unknown — incomplete types, `[]` bounds,
//! variable-length bounds, opaque builtins, recursive types — yields
//! `None` rather than a guess.
//!
//! Bit-field layout follows the target ABI, verified field-by-field
//! against GCC 15 (x86-64 Linux) and mingw-w64 GCC 16 / cl 19
//! (`offsetof` where observable, sizes and alignments throughout).
//!
//! Non-Windows targets use the x86-64 GCC model: a nonzero width packs
//! into the remaining bits of the type-aligned block containing the
//! cursor, moving to the next block when it would not fit. `:0` aligns
//! the cursor to its type; unnamed widths consume space but contribute
//! no alignment; named bit-fields contribute their type's alignment.
//!
//! Windows targets use the Microsoft model the mingw/MSVC toolchains
//! follow: a bit-field occupies a storage unit as wide as its declared
//! type, aligned to that type's alignment, and the unit starts at the
//! first position past the previous member (or past the previous unit)
//! that satisfies that alignment. Adjacent bit-fields share a unit only
//! while their type shapes agree and the field fits; a type change or an
//! overflow opens a fresh unit, so the member after the last bit-field
//! starts past the whole unit, not at its last used bit. `:0` closes the
//! open unit without moving the cursor; every nonzero width, named or
//! not, contributes its type's alignment to the aggregate.
//!
//! A full-width bit-field behaves like a regular member in both models.

use alloc::vec::Vec;
use core::cell::RefCell;

use crate::{
    check::CheckedExpr,
    eval::{Value, eval_const},
    lexer::Interner,
    parse::{ArrayBound, PtrSize, Ty},
    sema::{Member, Sema, StructDef, StructId},
};

use string_interner::symbol::SymbolU32;

use crate::target::{Os, Target};

/// Byte width of a pointer, honoring MSVC's `__ptr32`/`__ptr64`. On the
/// targets glcc supports the default is always 8, so `__ptr64` is the
/// identity there.
fn pointer_size_bytes(t: &Target, size: PtrSize) -> u64 {
    match size {
        PtrSize::Default => t.pointer_size,
        PtrSize::Ptr32 => 4,
        PtrSize::Ptr64 => 8,
    }
}

/// Layout of one named member: the byte offset of its storage (for a
/// bit-field, of the storage unit holding its first bit) and, for
/// bit-fields, the bit index of that first bit within the byte at
/// `offset` (from the low bit on little-endian targets).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemberLayout {
    pub name: SymbolU32,
    pub offset: u64,
    pub bit: Option<u32>,
}

/// Layout of a struct or union: total size, required alignment, one
/// entry per named member in declaration order, and every member
/// slot's byte offset for designator walks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructLayout {
    pub size: u64,
    pub align: u64,
    pub members: Vec<MemberLayout>,
    /// Byte offset of every member in declaration order (parallel to
    /// the definition's `members`, including anonymous members and
    /// unnamed bit-fields, which get no `members` entry of their own).
    /// Used to walk designator paths that cross anonymous members.
    pub member_offsets: Vec<u64>,
}

/// An open run of same-shaped bit-fields sharing one type-sized
/// storage unit.
struct BitFieldRun {
    /// Bit offset of the unit from the struct start.
    start: u128,
    /// Bits of the unit already handed out.
    used: u128,
    /// Unit width in bits (the declared type's size).
    type_bits: u128,
    /// Unit alignment in bits (the declared type's effective alignment).
    align_bits: u128,
}

/// RAII guard for the layout recursion stack: recursive types (invalid
/// C, rejected by the parser, but still constructible below it) must
/// yield `None`, not hang.
struct VisitGuard<'a> {
    visiting: &'a RefCell<Vec<StructId>>,
    id: StructId,
}

impl<'a> VisitGuard<'a> {
    fn enter(sema: &'a Sema, id: StructId) -> Option<Self> {
        let mut visiting = sema.visiting.borrow_mut();
        if visiting.contains(&id) {
            return None;
        }
        visiting.push(id);
        drop(visiting);
        Some(Self { visiting: &sema.visiting, id })
    }
}

impl Drop for VisitGuard<'_> {
    fn drop(&mut self) {
        let mut visiting = self.visiting.borrow_mut();
        debug_assert_eq!(visiting.last(), Some(&self.id));
        visiting.pop();
    }
}

/// Storage size in bytes of a `_BitInt(width)`, matching clang: powers
/// of two up to 8 bytes, then whole 8-byte units.
pub fn bitint_size(width: u32) -> u64 {
    let bytes = u64::from(width).div_ceil(8);
    if bytes <= 8 { bytes.next_power_of_two() } else { bytes.div_ceil(8) * 8 }
}

/// Alignment of a `_BitInt(width)`. Above 8 bytes it stays 8, like
/// clang's x86-64 layout.
pub fn bitint_align(width: u32) -> u64 {
    bitint_size(width).min(8)
}

fn align_up(pos: u64, align: u64) -> Option<u64> {
    debug_assert!(align > 0);
    let extra = (align - pos % align) % align;
    pos.checked_add(extra)
}

/// Bit-position variant of `align_up` (the struct cursor counts bits,
/// which overflows `u64` for objects near the address-space limit).
fn align_up_bits(pos: u128, align: u128) -> Option<u128> {
    debug_assert!(align > 0);
    let extra = (align - pos % align) % align;
    pos.checked_add(extra)
}

impl<'a> Sema<'a> {
    /// Whether a value of this type can exist: primitives (opaque
    /// builtins included) and pointers always can; structs, unions,
    /// and enums need completed definitions; arrays need complete
    /// elements. `void` and function types never can. Qualification is
    /// transparent throughout.
    pub fn is_complete(&self, ty: &Ty) -> bool {
        match ty.unqualified() {
            Ty::Void | Ty::Func { .. } => false,
            Ty::Struct(id) => self.structs.get(id.0 as usize).is_some_and(|d| d.complete),
            Ty::Enum(id) => self.enums.get(id.0 as usize).is_some_and(|d| d.complete),
            Ty::Array { elem, .. } => self.is_complete(elem),
            _ => true,
        }
    }

    /// Size in bytes, or `None` when unknowable (see the module docs).
    /// Qualification never changes the size.
    pub fn type_size(&self, ty: &Ty, interner: &Interner) -> Option<u64> {
        let t = &self.target;
        match ty.unqualified() {
            // `unqualified` strips every layer, so this never matches;
            // the arm exists only for exhaustiveness.
            Ty::Qualified { .. } => unreachable!("unqualified type is never qualified"),
            Ty::Void | Ty::Func { .. } => None,
            Ty::Bool => Some(t.bool_size),
            Ty::Char | Ty::SignedChar | Ty::UnsignedChar => Some(t.char_size),
            Ty::Short | Ty::UnsignedShort => Some(t.short_size),
            Ty::Int | Ty::UnsignedInt => Some(t.int_size),
            Ty::Long | Ty::UnsignedLong => Some(t.long_size),
            Ty::LongLong | Ty::UnsignedLongLong => Some(t.long_long_size),
            Ty::Int128 | Ty::UnsignedInt128 => Some(t.int128_size),
            Ty::BitInt { width, .. } => Some(bitint_size(*width)),
            Ty::Nullptr => Some(t.pointer_size),
            Ty::Float => Some(t.float_size),
            Ty::Double => Some(t.double_size),
            Ty::LongDouble => Some(t.long_double_size),
            Ty::Float16 => Some(2),
            Ty::Complex(inner) => self.type_size(inner, interner)?.checked_mul(2),
            Ty::Vector { elem, len } => self.type_size(elem, interner)?.checked_mul(*len as u64),
            Ty::Pointer { size, .. } => Some(pointer_size_bytes(t, *size)),
            Ty::Enum(id) => {
                let repr = self.enums.get(id.0 as usize).filter(|d| d.complete).map(|d| d.repr.clone())?;
                self.type_size(&repr, interner)
            }
            Ty::Struct(id) => Some(self.struct_layout(*id, interner)?.size),
            Ty::Array { elem, .. } => {
                let elem = self.type_size(elem, interner)?;
                let n = self.array_count(ty)?;
                elem.checked_mul(n)
            }
            Ty::BuiltinVaList => Some(t.va_list_size),
            Ty::Float128 => Some(16),
        }
    }

    /// Required alignment in bytes, or `None` when unknowable. Arrays
    /// (even `[]`) align like their elements. Qualification never
    /// changes the alignment.
    pub fn type_align(&self, ty: &Ty, interner: &Interner) -> Option<u64> {
        let t = &self.target;
        match ty.unqualified() {
            // `unqualified` strips every layer, so this never matches;
            // the arm exists only for exhaustiveness.
            Ty::Qualified { .. } => unreachable!("unqualified type is never qualified"),
            Ty::Void | Ty::Func { .. } => None,
            Ty::Bool => Some(t.bool_align),
            Ty::Char | Ty::SignedChar | Ty::UnsignedChar => Some(t.char_align),
            Ty::Short | Ty::UnsignedShort => Some(t.short_align),
            Ty::Int | Ty::UnsignedInt => Some(t.int_align),
            Ty::Long | Ty::UnsignedLong => Some(t.long_align),
            Ty::LongLong | Ty::UnsignedLongLong => Some(t.long_long_align),
            Ty::Int128 | Ty::UnsignedInt128 => Some(t.int128_align),
            Ty::BitInt { width, .. } => Some(bitint_align(*width)),
            Ty::Nullptr => Some(t.pointer_align),
            Ty::Float => Some(t.float_align),
            Ty::Double => Some(t.double_align),
            Ty::LongDouble => Some(t.long_double_align),
            Ty::Float16 => Some(2),
            Ty::Complex(inner) => self.type_align(inner, interner),
            // GCC aligns a vector at its total size (up to 16: SSE
            // wants natural `movaps` alignment; 8-byte MMX vectors get
            // 8). Larger shapes are unsupported (see `apply_vector_size`).
            Ty::Vector { .. } => self.type_size(ty, interner).map(|s| s.min(16)),
            Ty::Pointer { size, .. } => Some(pointer_size_bytes(t, *size)),
            Ty::Enum(id) => {
                let repr = self.enums.get(id.0 as usize).filter(|d| d.complete).map(|d| d.repr.clone())?;
                self.type_align(&repr, interner)
            }
            Ty::Struct(id) => Some(self.struct_layout(*id, interner)?.align),
            Ty::Array { elem, .. } => self.type_align(elem, interner),
            Ty::BuiltinVaList => Some(t.va_list_align),
            Ty::Float128 => Some(16),
        }
    }

    /// Element count of an array type. `[]`, `[*]`, and VLA bounds
    /// yield `None` (the last is a variable-length array, whose size is
    /// a runtime value, not a layout fact).
    fn array_count(&self, ty: &Ty) -> Option<u64> {
        let Ty::Array {
            bound: Some(ArrayBound::Fixed(n)),
            ..
        } = ty
        else {
            return None;
        };
        Some(*n)
    }

    /// Folded bit-field width in bits, or `None` for a non-constant
    /// width. Parse-time validation rejects negative, over-wide, and
    /// named zero widths, so layout treats those as unknowable too.
    pub fn bit_width(&self, width: &CheckedExpr, type_bits: u64, interner: &Interner) -> Option<u64> {
        match eval_const(width, self, interner)? {
            Value::Int(n) if n >= 0 && (n as u64) <= type_bits => u64::try_from(n).ok(),
            _ => None,
        }
    }

    /// Full layout of a struct or union, or `None` for incomplete,
    /// recursive, or otherwise unlayable definitions. Successful
    /// results memoize in the definition (layouts are pure in it);
    /// failures never cache, so recursive types keep yielding `None`.
    pub fn struct_layout(&self, id: StructId, interner: &Interner) -> Option<StructLayout> {
        if let Some(cached) = self.structs.get(id.0 as usize).and_then(|d| d.layout_cache.borrow().clone()) {
            return Some(cached);
        }
        let layout = self.compute_layout(id, interner)?;
        self.structs[id.0 as usize].layout_cache.replace(Some(layout.clone()));
        Some(layout)
    }

    /// Uncached layout computation; see `struct_layout`.
    fn compute_layout(&self, id: StructId, interner: &Interner) -> Option<StructLayout> {
        let def = self.structs.get(id.0 as usize).filter(|d| d.complete)?;
        let _guard = VisitGuard::enter(self, id)?;
        if def.is_union {
            return self.union_layout(def, interner);
        }
        // Bit position from the struct start; byte offsets derive from
        // it, so bit-fields and members share one cursor. The cursor is
        // `u128`: an object can be as large as 2^63 bytes (GCC's cap),
        // whose bit count overflows `u64`.
        let mut pos: u128 = 0;
        let mut struct_align: u64 = 1;
        let mut members = Vec::new();
        let mut member_offsets = Vec::new();
        // Open Microsoft-model bit-field unit: consecutive same-shaped
        // fields pack into one type-sized block until it fills up. GCC
        // layout tracks the position directly and never opens a run.
        let mut run: Option<BitFieldRun> = None;
        for member in &def.members {
            let (size, natural) = self.member_extent(member, interner)?;
            let align = Self::member_align(def.packed, def.pack, member, natural);
            match &member.bitfield {
                None => {
                    if let Some(open) = run.take() {
                        pos = open.start.checked_add(open.type_bits)?;
                    }
                    let at = align_up(u64::try_from(pos.div_ceil(8)).ok()?, align)?;
                    // Anonymous members reserve their nested type's
                    // full extent (alignment and tail padding included)
                    // but contribute no entry of their own.
                    if let Some(name) = member.name {
                        members.push(MemberLayout { name, offset: at, bit: None });
                    }
                    member_offsets.push(at);
                    pos = u128::from(at).checked_mul(8)?.checked_add(u128::from(size).checked_mul(8)?)?;
                    struct_align = struct_align.max(align);
                }
                Some(width) => {
                    let type_bits = u128::from(size.checked_mul(8)?);
                    let align_bits = u128::from(align).checked_mul(8)?;
                    let w = u128::from(*width);
                    if self.target.os == Os::Windows {
                        if w == 0 {
                            // `:0` only closes the open unit; a following
                            // ordinary member aligns by its own rules.
                            if let Some(open) = run.take() {
                                pos = open.start.checked_add(open.type_bits)?;
                            }
                            member_offsets.push(u64::try_from(pos.div_ceil(8)).ok()?);
                            continue;
                        }
                        let (unit, at) = match run {
                            Some(open)
                                if open.type_bits == type_bits
                                    && open.align_bits == align_bits
                                    && open.used + w <= type_bits =>
                            {
                                (open.start, open.start + open.used)
                            }
                            open => {
                                let base = match open {
                                    Some(open) => open.start + open.type_bits,
                                    None => pos,
                                };
                                let unit = align_up_bits(base, align_bits)?;
                                (unit, unit)
                            }
                        };
                        run = Some(BitFieldRun { start: unit, used: at - unit + w, type_bits, align_bits });
                        // Only named widths get an entry; unnamed ones just
                        // consume space. Every slot records its unit offset
                        // for designator walks.
                        member_offsets.push(u64::try_from(unit / 8).ok()?);
                        if let Some(name) = member.name {
                            let bit = if self.target.little_endian {
                                (at - unit) as u32
                            } else {
                                // Big-endian numbers bits from the unit's
                                // high end; only the layout shape is
                                // modeled, not exact BE bit order.
                                ((type_bits - (at - unit) - w) % type_bits) as u32
                            };
                            members.push(MemberLayout {
                                name,
                                offset: u64::try_from(unit / 8).ok()?,
                                bit: Some(bit),
                            });
                        }
                        struct_align = struct_align.max(align);
                        continue;
                    }

                    // GCC model: pack into the type-aligned block that
                    // contains the cursor, or start the next block when
                    // the field would cross this one's end.
                    if w == 0 {
                        pos = align_up_bits(pos, type_bits)?;
                        member_offsets.push(u64::try_from(pos.div_ceil(8)).ok()?);
                        continue;
                    }
                    let mut block = pos / type_bits * type_bits;
                    if type_bits - (pos - block) < w {
                        block = block.checked_add(type_bits)?;
                    }
                    let at = block.max(pos);
                    let unit = at / type_bits * type_bits;
                    member_offsets.push(u64::try_from(unit / 8).ok()?);
                    if let Some(name) = member.name {
                        let bit = if self.target.little_endian {
                            (at - unit) as u32
                        } else {
                            ((type_bits - (at - unit) - w) % type_bits) as u32
                        };
                        members.push(MemberLayout {
                            name,
                            offset: u64::try_from(unit / 8).ok()?,
                            bit: Some(bit),
                        });
                        struct_align = struct_align.max(align);
                    }
                    pos = at.checked_add(w)?;
                }
            }
        }
        if let Some(open) = run {
            pos = open.start.checked_add(open.type_bits)?;
        }
        if let Some(n) = def.align_override {
            struct_align = struct_align.max(n);
        }
        Some(StructLayout {
            size: align_up(u64::try_from(pos.div_ceil(8)).ok()?, struct_align)?,
            align: struct_align,
            members,
            member_offsets,
        })
    }

    /// Byte size and natural alignment of one member. A flexible array
    /// member (`T name[]`, no bound) contributes no size but still
    /// aligns like its element (C99 §6.7.2.1p16: `sizeof` ignores it);
    /// bound-less arrays elsewhere in the list get the same tolerant
    /// treatment.
    fn member_extent(&self, member: &Member, interner: &Interner) -> Option<(u64, u64)> {
        match &member.ty {
            Ty::Array { elem, bound, .. } if bound.is_none() => Some((0, self.type_align(elem, interner)?)),
            _ => Some((self.type_size(&member.ty, interner)?, self.type_align(&member.ty, interner)?)),
        }
    }

    /// Effective alignment of a member: the natural type alignment,
    /// dropped to 1 by `packed` (on the struct or the member), capped
    /// by the `#pragma pack` limit in effect at the definition, then
    /// raised by a member `aligned(n)` (a minimum, like GCC; explicit
    /// alignment wins over `pack`, as in MSVC).
    fn member_align(def_packed: bool, def_pack: Option<u64>, member: &Member, natural: u64) -> u64 {
        let mut align = if def_packed || member.packed { 1 } else { natural };
        if let Some(n) = def_pack {
            align = align.min(n);
        }
        if let Some(n) = member.align_override {
            align = align.max(n);
        }
        align
    }

    /// Union layout: every member starts at bit zero. Under the Microsoft
    /// model a bit-field contributes its whole storage unit and its
    /// alignment; under the GCC model a named bit-field adds its type's
    /// alignment (the final rounding brings it up to the full unit) and an
    /// unnamed one adds only the bytes its bits need, with no alignment.
    /// `:0` contributes nothing. `packed`/`aligned` apply as in structs.
    fn union_layout(&self, def: &StructDef, interner: &Interner) -> Option<StructLayout> {
        let mut size: u64 = 0;
        let mut align: u64 = 1;
        let mut members = Vec::new();
        let mut member_offsets = Vec::new();
        for member in &def.members {
            let (msize, natural) = self.member_extent(member, interner)?;
            let malign = Self::member_align(def.packed, def.pack, member, natural);
            // Every union member starts at zero, entry or not.
            member_offsets.push(0);
            match &member.bitfield {
                None => {
                    size = size.max(msize);
                    align = align.max(malign);
                    if let Some(name) = member.name {
                        members.push(MemberLayout { name, offset: 0, bit: None });
                    }
                }
                Some(width) => {
                    let w = *width;
                    if w == 0 {
                        continue;
                    }
                    if self.target.os == Os::Windows {
                        size = size.max(msize);
                        align = align.max(malign);
                    } else {
                        size = size.max(w.div_ceil(8));
                        if member.name.is_some() {
                            align = align.max(malign);
                        }
                    }
                    if let Some(name) = member.name {
                        members.push(MemberLayout { name, offset: 0, bit: Some(0) });
                    }
                }
            }
        }
        if let Some(n) = def.align_override {
            align = align.max(n);
        }
        Some(StructLayout {
            size: align_up(size, align)?,
            align,
            members,
            member_offsets,
        })
    }
}
