//! Expression AST and evaluator, modeled on nasm's `eval.c` semantics:
//! a value is a constant, or (section, offset) with a constant addend.

/// Relocation modifiers. RISC-V uses the `%name(expr)` form, AArch64
/// the `:name:expr` form; the encoder decides the fixup layout from
/// the modifier, the evaluator never sees one (backends unwrap before
/// evaluating).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModKind {
    Hi,
    Lo,
    /// PowerPC `%ha(sym)` / `sym@ha`: high half adjusted so the
    /// matching `%lo` half sign-extends correctly.
    Ha,
    /// PowerPC64 `sym@toc` and friends (chained suffixes combine
    /// into one kind: `@toc`, `@toc@l`, `@toc@ha`, `@got`,
    /// `@got@tprel`, `@tprel`, `@dtprel`, ...).
    Toc,
    TocLo,
    TocHa,
    GotLo,
    GotHa,
    GotTprel,
    Tprel,
    TprelLo,
    TprelHa,
    Dtprel,
    DtprelLo,
    DtprelHa,
    PcrelHi,
    PcrelLo,
    /// x86 `@SIZE` (symbol size via `.size` / common size).
    Size,
    /// RISC-V `%got_pcrel_hi(sym)`.
    GotPcrelHi,
    /// RISC-V `%tlsdesc_hi(sym)` / `%tlsdesc_load_lo` / `%tlsdesc_add_lo`.
    TlsDescHi,
    TlsDescLoadLo,
    TlsDescAddLo,
    /// `:lo12:sym` — low 12 bits of the absolute address.
    Lo12,
    /// `:got:sym` — GOT page (adrp).
    Got,
    /// `:got_lo12:sym` — GOT entry offset (ldr).
    GotLo12,
    /// `:abs_g0_nc:sym` — MOVW bits[15:0] of S+A, unchecked.
    AbsG0Nc,
    /// `:abs_g1_nc:sym` — MOVW bits[31:16], unchecked.
    AbsG1Nc,
    AbsG2Nc,
    /// `:abs_g3:sym` — MOVW bits[63:48].
    AbsG3,
    /// `:abs_g0:sym` / `:abs_g1:sym` / `:abs_g2:sym` — checked MOVW groups.
    AbsG0,
    AbsG1,
    AbsG2,
    /// `:abs_g1_s:sym` / `:abs_g2_s:sym` — signed MOVW groups.
    AbsG1S,
    AbsG2S,
    // x86-64 `@suffix` relocation modifiers (`foo@plt`, ...).
    Plt,
    Gotpcrel,
    Gotoff,
    Gotplt,
    TlsGd,
    TlsLd,
    TlsDesc,
    TlsDescCall,
    TlsLe,
    TlsDm,
    Tpoff,
    Dtpoff,
    Gottpoff,
    Gotntpoff,
    Indntpoff,
    /// Internal: `.slong` data fields take R_X86_64_32S.
    SLong32S,
}

/// Rewrites `@SIZE` subexpressions: foldable (local) symbols become
/// their `.size` constant; non-foldable ones lose the modifier
/// (the caller then applies the SIZE relocation kind to the whole
/// expression). Returns the rewritten expression and whether any
/// unfolded `@SIZE` remains.
pub fn rewrite_size<F: FnMut(&str) -> Option<Option<i64>>>(e: &Expr, mut lookup: F) -> (Expr, bool) {
    fn go<F: FnMut(&str) -> Option<Option<i64>>>(e: &Expr, lookup: &mut F, reloc: &mut bool) -> Expr {
        match e {
            Expr::Mod {
                kind: ModKind::Size,
                inner,
            } => {
                if let Expr::Sym(name) = inner.as_ref() {
                    match lookup(name) {
                        Some(Some(sz)) => Expr::Int(sz),
                        _ => {
                            *reloc = true;
                            (**inner).clone()
                        }
                    }
                } else {
                    *reloc = true;
                    go(inner, lookup, reloc)
                }
            }
            Expr::Mod { kind, inner } => Expr::Mod {
                kind: *kind,
                inner: Box::new(go(inner, lookup, reloc)),
            },
            Expr::Add(a, b) => Expr::Add(Box::new(go(a, lookup, reloc)), Box::new(go(b, lookup, reloc))),
            Expr::Sub(a, b) => Expr::Sub(Box::new(go(a, lookup, reloc)), Box::new(go(b, lookup, reloc))),
            Expr::Mul(a, b) => Expr::Mul(Box::new(go(a, lookup, reloc)), Box::new(go(b, lookup, reloc))),
            Expr::Div(a, b) => Expr::Div(Box::new(go(a, lookup, reloc)), Box::new(go(b, lookup, reloc))),
            Expr::Shl(a, b) => Expr::Shl(Box::new(go(a, lookup, reloc)), Box::new(go(b, lookup, reloc))),
            Expr::Shr(a, b) => Expr::Shr(Box::new(go(a, lookup, reloc)), Box::new(go(b, lookup, reloc))),
            Expr::And(a, b) => Expr::And(Box::new(go(a, lookup, reloc)), Box::new(go(b, lookup, reloc))),
            Expr::Or(a, b) => Expr::Or(Box::new(go(a, lookup, reloc)), Box::new(go(b, lookup, reloc))),
            Expr::Xor(a, b) => Expr::Xor(Box::new(go(a, lookup, reloc)), Box::new(go(b, lookup, reloc))),
            Expr::Neg(a) => Expr::Neg(Box::new(go(a, lookup, reloc))),
            Expr::BitNot(a) => Expr::BitNot(Box::new(go(a, lookup, reloc))),
            Expr::Cmp { op, l, r } => Expr::Cmp {
                op: *op,
                l: Box::new(go(l, lookup, reloc)),
                r: Box::new(go(r, lookup, reloc)),
            },
            Expr::LogAnd(a, b) => Expr::LogAnd(Box::new(go(a, lookup, reloc)), Box::new(go(b, lookup, reloc))),
            Expr::LogOr(a, b) => Expr::LogOr(Box::new(go(a, lookup, reloc)), Box::new(go(b, lookup, reloc))),
            other => other.clone(),
        }
    }
    let mut reloc = false;
    let out = go(e, &mut lookup, &mut reloc);
    (out, reloc)
}

#[derive(Clone, Debug)]
pub enum Expr {
    Int(i64),
    /// Symbol reference; `$` and `$$` are `Here`/`SectStart`.
    Sym(String),
    /// Quoted GAS symbol reference (`"%eax"`): the literal name,
    /// never a register-number alias.
    QuotedSym(String),
    Here,
    SectStart,
    /// `%hi(sym)`-style relocation modifier.
    Mod {
        kind: ModKind,
        inner: Box<Expr>,
    },
    Add(Box<Expr>, Box<Expr>),
    Sub(Box<Expr>, Box<Expr>),
    Mul(Box<Expr>, Box<Expr>),
    Div(Box<Expr>, Box<Expr>),
    Shl(Box<Expr>, Box<Expr>),
    Shr(Box<Expr>, Box<Expr>),
    And(Box<Expr>, Box<Expr>),
    Or(Box<Expr>, Box<Expr>),
    Xor(Box<Expr>, Box<Expr>),
    Neg(Box<Expr>),
    BitNot(Box<Expr>),
    /// Comparison and logical operators, C-precedence (GAS `.if`
    /// expressions and `.skip` guards). Constant-only: comparing
    /// relocatable values is meaningless here.
    Cmp {
        op: CmpOp,
        l: Box<Expr>,
        r: Box<Expr>,
    },
    LogAnd(Box<Expr>, Box<Expr>),
    LogOr(Box<Expr>, Box<Expr>),
}

#[derive(Clone, Copy, Debug)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl CmpOp {
    fn apply(self, x: i64, y: i64) -> bool {
        match self {
            CmpOp::Eq => x == y,
            CmpOp::Ne => x != y,
            CmpOp::Lt => x < y,
            CmpOp::Le => x <= y,
            CmpOp::Gt => x > y,
            CmpOp::Ge => x >= y,
        }
    }
}

/// One side of an [`RValue::AbsDiff`]: a section-relative value
/// (`sect` set) or an external symbol reference (`sym` set), plus
/// its constant offset.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AbsTerm {
    pub sect: Option<usize>,
    pub sym: Option<usize>,
    pub off: i64,
}

impl AbsTerm {
    fn of(v: &RValue) -> AbsTerm {
        match v {
            RValue::SectVal { sect, off, sym } => AbsTerm {
                sect: Some(*sect),
                sym: *sym,
                off: *off,
            },
            RValue::ExternRef { sym, off } => AbsTerm {
                sect: None,
                sym: Some(*sym),
                off: *off,
            },
            other => unreachable!("AbsDiff term from {other:?}"),
        }
    }
}

/// The fully-resolved shape of an expression value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RValue {
    Const(i64),
    /// Offset into a section of this module (a local or global label).
    /// `sym` is the module symbol table index of the label the
    /// expression referenced, when the value came straight from one
    /// (relocations target the named symbol, not the section).
    SectVal {
        sect: usize,
        off: i64,
        sym: Option<usize>,
    },
    /// Reference to an external symbol plus addend; needs a relocation.
    ExternRef {
        sym: usize,
        off: i64,
    },
    /// Cross-section `sym - .` (kernel asm writes `.long label - .`
    /// inside side sections like `.smp_locks`). Not a value: it becomes
    /// a PC-relative relocation against the target's section/symbol
    /// with the target's own offset as addend (the place address the
    /// PC-relative form subtracts stands in for the `.`).
    RelDiff {
        sect: usize,
        off: i64,
        sym: Option<usize>,
    },
    /// Same shape with an external target.
    RelDiffExtern {
        sym: usize,
        off: i64,
    },
    /// Difference of two relocatable terms that no single PC-relative
    /// relocation can express (extern - extern, local - extern,
    /// cross-section with the subtrahend outside the place section):
    /// finalizes as an ADD/SUB relocation pair against the two terms.
    AbsDiff { pos: AbsTerm, neg: AbsTerm },
}

/// What symbol lookup feeds the evaluator.
pub trait SymLookup {
    /// None: symbol is not known at all. `Symbol::defined == false` covers
    /// forward references during early passes.
    fn lookup(&self, name: &str) -> Option<SymbolVal>;
    /// Lookup for quoted symbol names: the literal name only, with
    /// no register-number fallback for `%reg` spellings.
    fn lookup_bare(&self, name: &str) -> Option<SymbolVal> {
        self.lookup(name)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SymbolVal {
    /// Index of this symbol in the module's symbol table.
    pub index: usize,
    pub defined: bool,
    /// Defined in any earlier pass (estimate available).
    pub seen: bool,
    pub extern_: bool,
    /// Index into the module's section table; None for absolute symbols.
    pub sect: Option<usize>,
    pub value: i64,
    /// `.size` directive value (0 when unset).
    pub size: i64,
    /// Global or weak binding (SIZE relocations are not folded).
    pub global: bool,
}

pub struct EvalCtx<'a> {
    pub cur_sect: usize,
    pub cur_off: i64,
    pub syms: &'a dyn SymLookup,
    /// During early passes forward references are unknown; treat them as
    /// zero so sizes can be estimated, and let the pass loop re-encode
    /// once real values are known.
    pub optimistic: bool,
    /// Set when evaluation hit an undefined (not merely forward) symbol
    /// in optimistic mode; nasm's OPFLAG_UNKNOWN.
    pub unknown_hit: Option<&'a std::cell::Cell<bool>>,
    /// RISC-V `.option norvc` is in effect: plain instructions must
    /// not be compressed.
    pub norvc: bool,
    /// RISC-V `.option pic` is in effect: `la` expands via the GOT.
    pub pic: bool,
}

impl Expr {
    /// Evaluates, unwrapping a single top-level relocation modifier
    /// (returned alongside the value so encoders can pick the layout).
    /// Remove every Mod node from the tree, returning the first
    /// modifier found (later ones are redundant): the relocated
    /// value is the same expression without its `@suffix`es.
    pub fn strip_mod(&self) -> (Option<ModKind>, Expr) {
        match self {
            Expr::Mod { kind, inner } => {
                // The modifier nearest the symbol wins (an outer
                // `.slong` wrapper loses to an inner `@got`).
                let (ik, stripped) = inner.strip_mod();
                (ik.or(Some(*kind)), stripped)
            }
            Expr::Add(a, b) => {
                let (ka, a) = a.strip_mod();
                let (kb, b) = b.strip_mod();
                (ka.or(kb), Expr::Add(Box::new(a), Box::new(b)))
            }
            Expr::Sub(a, b) => {
                let (ka, a) = a.strip_mod();
                let (kb, b) = b.strip_mod();
                (ka.or(kb), Expr::Sub(Box::new(a), Box::new(b)))
            }
            Expr::Mul(a, b) => {
                let (ka, a) = a.strip_mod();
                let (kb, b) = b.strip_mod();
                (ka.or(kb), Expr::Mul(Box::new(a), Box::new(b)))
            }
            Expr::Div(a, b) => {
                let (ka, a) = a.strip_mod();
                let (kb, b) = b.strip_mod();
                (ka.or(kb), Expr::Div(Box::new(a), Box::new(b)))
            }
            Expr::Shl(a, b) => {
                let (ka, a) = a.strip_mod();
                let (kb, b) = b.strip_mod();
                (ka.or(kb), Expr::Shl(Box::new(a), Box::new(b)))
            }
            Expr::Shr(a, b) => {
                let (ka, a) = a.strip_mod();
                let (kb, b) = b.strip_mod();
                (ka.or(kb), Expr::Shr(Box::new(a), Box::new(b)))
            }
            Expr::And(a, b) => {
                let (ka, a) = a.strip_mod();
                let (kb, b) = b.strip_mod();
                (ka.or(kb), Expr::And(Box::new(a), Box::new(b)))
            }
            Expr::Or(a, b) => {
                let (ka, a) = a.strip_mod();
                let (kb, b) = b.strip_mod();
                (ka.or(kb), Expr::Or(Box::new(a), Box::new(b)))
            }
            Expr::Xor(a, b) => {
                let (ka, a) = a.strip_mod();
                let (kb, b) = b.strip_mod();
                (ka.or(kb), Expr::Xor(Box::new(a), Box::new(b)))
            }
            Expr::Neg(a) => {
                let (k, a) = a.strip_mod();
                (k, Expr::Neg(Box::new(a)))
            }
            Expr::BitNot(a) => {
                let (k, a) = a.strip_mod();
                (k, Expr::BitNot(Box::new(a)))
            }
            Expr::Cmp { op, l, r } => {
                let (kl, l) = l.strip_mod();
                let (kr, r) = r.strip_mod();
                (
                    kl.or(kr),
                    Expr::Cmp {
                        op: *op,
                        l: Box::new(l),
                        r: Box::new(r),
                    },
                )
            }
            Expr::LogAnd(a, b) => {
                let (ka, a) = a.strip_mod();
                let (kb, b) = b.strip_mod();
                (ka.or(kb), Expr::LogAnd(Box::new(a), Box::new(b)))
            }
            Expr::LogOr(a, b) => {
                let (ka, a) = a.strip_mod();
                let (kb, b) = b.strip_mod();
                (ka.or(kb), Expr::LogOr(Box::new(a), Box::new(b)))
            }
            other => (None, other.clone()),
        }
    }

    pub fn eval_mod(&self, ctx: &EvalCtx) -> Result<(Option<ModKind>, RValue), String> {
        match self {
            Expr::Mod { kind, inner } => Ok((Some(*kind), inner.eval(ctx)?)),
            other => Ok((None, other.eval(ctx)?)),
        }
    }

    fn eval_sym(name: &str, ctx: &EvalCtx, bare: bool) -> Result<RValue, String> {
        let found = if bare { ctx.syms.lookup_bare(name) } else { ctx.syms.lookup(name) };
        let sym = found.ok_or_else(|| format!("undefined symbol `{name}'"))?;
        if sym.extern_ {
            Ok(RValue::ExternRef { sym: sym.index, off: sym.value })
        } else if sym.defined {
            match sym.sect {
                Some(sect) => Ok(RValue::SectVal {
                    sect,
                    off: sym.value,
                    sym: Some(sym.index),
                }),
                None => Ok(RValue::Const(sym.value)),
            }
        } else if ctx.optimistic {
            // Forward reference: fall back to the previous pass's
            // value as an estimate; the pass loop re-encodes until
            // estimates and real values agree.
            if !sym.seen
                && let Some(flag) = ctx.unknown_hit
            {
                flag.set(true);
            }
            match sym.sect {
                Some(sect) => Ok(RValue::SectVal {
                    sect,
                    off: sym.value,
                    sym: Some(sym.index),
                }),
                None => Ok(RValue::Const(sym.value)),
            }
        } else {
            Err(format!("undefined symbol `{name}'"))
        }
    }

    pub fn eval(&self, ctx: &EvalCtx) -> Result<RValue, String> {
        match self {
            Expr::Int(i) => Ok(RValue::Const(*i)),
            Expr::Mod { .. } => Err("relocation modifier is only valid in an instruction operand".into()),
            Expr::Here => Ok(RValue::SectVal {
                sect: ctx.cur_sect,
                off: ctx.cur_off,
                sym: None,
            }),
            Expr::SectStart => Ok(RValue::SectVal {
                sect: ctx.cur_sect,
                off: 0,
                sym: None,
            }),
            Expr::Sym(name) => Self::eval_sym(name, ctx, false),
            Expr::QuotedSym(name) => Self::eval_sym(name, ctx, true),
            Expr::Add(a, b) => {
                let (a, b) = (a.eval(ctx)?, b.eval(ctx)?);
                match (a, b) {
                    (RValue::Const(x), y) | (y, RValue::Const(x)) => Ok(add_const(y, x)),
                    _ => Err("cannot add two relocatable values".into()),
                }
            }
            Expr::Sub(a, b) => {
                let (a, b) = (a.eval(ctx)?, b.eval(ctx)?);
                match (a, b) {
                    (RValue::Const(x), RValue::Const(y)) => Ok(RValue::Const(x - y)),
                    (a, RValue::Const(y)) => Ok(add_const(a, -y)),
                    (RValue::SectVal { sect: s1, off: o1, .. }, RValue::SectVal { sect: s2, off: o2, .. }) if s1 == s2 => Ok(RValue::Const(o1 - o2)),
                    (a @ RValue::SectVal { sect: s1, off: o1, sym }, b @ RValue::SectVal { sect: s2, off: o2, .. }) if s1 != s2 && s2 == ctx.cur_sect => {
                        // Mirroring RelDiffExtern: when the subtracted
                        // side is in the current section, fold both
                        // offsets and the place offset into the
                        // addend so S + A - P lands right.
                        let _ = (o2, &a, &b);
                        Ok(RValue::RelDiff { sect: s1, off: o1 - o2 + ctx.cur_off, sym })
                    }
                    (a @ RValue::SectVal { .. }, b @ RValue::SectVal { .. }) => Ok(RValue::AbsDiff {
                        pos: AbsTerm::of(&a),
                        neg: AbsTerm::of(&b),
                    }),
                    (a @ RValue::SectVal { .. }, b @ RValue::ExternRef { .. }) => Ok(RValue::AbsDiff {
                        pos: AbsTerm::of(&a),
                        neg: AbsTerm::of(&b),
                    }),
                    (a @ RValue::ExternRef { .. }, b @ RValue::ExternRef { .. }) => Ok(RValue::AbsDiff {
                        pos: AbsTerm::of(&a),
                        neg: AbsTerm::of(&b),
                    }),
                    (RValue::ExternRef { sym, off }, b @ RValue::SectVal { sect, off: soff, .. }) if sect == ctx.cur_sect => {
                        // `ext - label` in this section: the REL32
                        // addend is (ext addend) - (label offset) +
                        // (place offset), so S + A - P lands right.
                        // For `ext - .` this collapses to the ext
                        // addend alone.
                        let _ = &b;
                        Ok(RValue::RelDiffExtern { sym, off: off - soff + ctx.cur_off })
                    }
                    (a @ RValue::ExternRef { .. }, b @ RValue::SectVal { .. }) => Ok(RValue::AbsDiff {
                        pos: AbsTerm::of(&a),
                        neg: AbsTerm::of(&b),
                    }),
                    (RValue::Const(x), RValue::SectVal { sect, off, sym }) => Ok(RValue::SectVal { sect, off: x - off, sym }),
                    (RValue::Const(x), RValue::ExternRef { sym, off }) => Ok(RValue::ExternRef { sym, off: x - off }),
                    _ => Err("cannot subtract these values".into()),
                }
            }
            Expr::Mul(a, b) => binary(ctx, a, b, |x, y| x * y),
            Expr::Div(a, b) => binary(ctx, a, b, |x, y| x / y),
            Expr::Shl(a, b) => binary(ctx, a, b, |x, y| {
                if (0..64).contains(&y) {
                    ((x as u64) << y) as i64
                } else {
                    0
                }
            }),
            // GAS arithmetic is unsigned 64-bit: `>>` is logical, and
            // an out-of-range shift count yields 0 (the kernel's
            // GENMASK idiom relies on both).
            Expr::Shr(a, b) => binary(ctx, a, b, |x, y| {
                if (0..64).contains(&y) {
                    ((x as u64) >> y) as i64
                } else {
                    0
                }
            }),
            Expr::And(a, b) => binary(ctx, a, b, |x, y| x & y),
            Expr::Or(a, b) => binary(ctx, a, b, |x, y| x | y),
            Expr::Xor(a, b) => binary(ctx, a, b, |x, y| x ^ y),
            Expr::Cmp { op, l, r } => {
                let (a, b) = (l.eval(ctx)?, r.eval(ctx)?);
                match (a, b) {
                    // GNU as booleans are -1/0, not 1/0; kernel padding guards
                    // (`.skip -((rlen - slen) > 0) * ...`) depend on it.
                    (RValue::Const(x), RValue::Const(y)) => Ok(RValue::Const(if op.apply(x, y) { -1 } else { 0 })),
                    _ => Err("comparison needs constant operands".into()),
                }
            }
            Expr::LogAnd(a, b) => {
                let (x, y) = (a.eval(ctx)?, b.eval(ctx)?);
                match (x, y) {
                    (RValue::Const(x), RValue::Const(y)) => Ok(RValue::Const(if x != 0 && y != 0 { -1 } else { 0 })),
                    _ => Err("&& needs constant operands".into()),
                }
            }
            Expr::LogOr(a, b) => {
                let (x, y) = (a.eval(ctx)?, b.eval(ctx)?);
                match (x, y) {
                    (RValue::Const(x), RValue::Const(y)) => Ok(RValue::Const(if x != 0 || y != 0 { -1 } else { 0 })),
                    _ => Err("|| needs constant operands".into()),
                }
            }
            Expr::Neg(a) => match a.eval(ctx)? {
                RValue::Const(x) => Ok(RValue::Const(-x)),
                RValue::SectVal { sect, off, sym } => Ok(RValue::SectVal { sect, off: -off, sym }),
                // `-(a - b)` reads as `b - a`: the place stands in for
                // the other side, so the relocation flips target.
                RValue::RelDiff { .. } | RValue::RelDiffExtern { .. } => Err("cannot negate a cross-section difference".into()),
                RValue::ExternRef { sym, off } => Ok(RValue::ExternRef { sym, off: -off }),
                RValue::AbsDiff { pos, neg } => Ok(RValue::AbsDiff { pos: neg, neg: pos }),
            },
            Expr::BitNot(a) => match a.eval(ctx)? {
                RValue::Const(x) => Ok(RValue::Const(!x)),
                _ => Err("cannot complement a relocatable value".into()),
            },
        }
    }
}

impl RValue {
    pub fn as_const(&self) -> Option<i64> {
        match self {
            RValue::Const(c) => Some(*c),
            _ => None,
        }
    }

    pub fn is_const(&self) -> bool {
        self.as_const().is_some()
    }
}

fn add_const(v: RValue, c: i64) -> RValue {
    match v {
        RValue::Const(x) => RValue::Const(x + c),
        RValue::SectVal { sect, off, sym } => RValue::SectVal { sect, off: off + c, sym },
        RValue::RelDiff { sect, off, sym } => RValue::RelDiff { sect, off: off + c, sym },
        RValue::RelDiffExtern { sym, off } => RValue::RelDiffExtern { sym, off: off + c },
        RValue::ExternRef { sym, off } => RValue::ExternRef { sym, off: off + c },
        RValue::AbsDiff { pos, neg } => RValue::AbsDiff {
            pos: AbsTerm { off: pos.off + c, ..pos },
            neg,
        },
    }
}

fn binary(ctx: &EvalCtx, a: &Expr, b: &Expr, f: impl Fn(i64, i64) -> i64) -> Result<RValue, String> {
    match (a.eval(ctx)?, b.eval(ctx)?) {
        (RValue::Const(x), RValue::Const(y)) => Ok(RValue::Const(f(x, y))),
        _ => Err("operation needs constant operands".into()),
    }
}
