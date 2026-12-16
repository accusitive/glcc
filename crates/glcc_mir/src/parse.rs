//! MIR text parser (format v1, grammar in `docs/edg-mir-backend.md`).
//!
//! Line-oriented, explicitly typed, and designed for extension: a small
//! lexer turns each line into words and punctuation, a cursor walks it,
//! and per-line dispatch handles module items, labels, and instructions.
//! Later revisions (va/atomic/inline-asm ops) extend the instruction
//! dispatch and the module-item set without touching the core.

use std::collections::{HashMap, HashSet};
use std::fmt;

use smallvec::SmallVec;

use crate::builder::ModuleBuilder;
use crate::ir::{
    AsmBlock, AsmOperand, Block, Const, DataReloc, Def, Extern, FcmpPred, Func, Global, IcmpPred, Inst, InstData, InstKind, InvokeCallee, LpadClause, MemFlags, Module, Terminator,
    Value, ValueData,
};
use crate::ty::{FloatKind, GepIndex, Signature, Ty, WasmGcHeapTy, ty_align};

/// Parse failure: the 1-based source line it was detected on plus a
/// plain message. Never panics on malformed input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirParseError {
    pub line: u32,
    pub message: String,
}

impl fmt::Display for MirParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "line {}: {}", self.line, self.message)
    }
}

impl std::error::Error for MirParseError {}

pub fn parse_module(text: &str) -> Result<Module, MirParseError> {
    let mut lines = Vec::new();
    for (i, raw) in text.lines().enumerate() {
        let line = strip_comment(raw);
        if line.trim().is_empty() {
            continue;
        }
        lines.push((i as u32 + 1, lex(line)));
    }

    let mut builder = ModuleBuilder::new();
    let mut names = Names::default();
    let mut func_order: Vec<(Func, u32)> = Vec::new();
    let mut func_by_line: HashMap<u32, Func> = HashMap::new();

    for (line_no, toks) in &lines {
        let Tok::Word(word) = &toks[0] else {
            return Err(MirParseError {
                line: *line_no,
                message: "expected a directive or instruction".into(),
            });
        };
        if !word.starts_with('.') {
            continue;
        }
        let mut c = Cursor {
            toks,
            pos: 1,
            line: *line_no,
            depth: 0,
        };
        match word.as_str() {
            ".func" => {
                let id = parse_func_decl(&mut builder, &mut names, &mut c)?;
                func_order.push((id, *line_no));
                func_by_line.insert(*line_no, id);
            }
            ".extern" => parse_extern_decl(&mut builder, &mut names, &mut c)?,
            ".dataextern" => parse_dataextern_decl(&mut builder, &mut names, &mut c)?,
            ".global" => parse_global_decl(&mut builder, &mut names, &mut c)?,
            ".init" => parse_init_decl(&mut builder, &mut names, &mut c)?,
            // Body directives and instructions are handled in pass two.
            ".params" => {}
            other => return Err(c.err(format!("unknown directive `{other}`"))),
        }
    }

    let mut fctx: Option<FnCtx> = None;
    for (line_no, toks) in &lines {
        let Tok::Word(first) = &toks[0] else {
            return Err(MirParseError {
                line: *line_no,
                message: "expected a directive or instruction".into(),
            });
        };
        match first.as_str() {
            ".func" => {
                if let Some(ctx) = fctx.take() {
                    close_function(&mut builder.module, ctx)?;
                }
                let id = func_by_line[line_no];
                fctx = Some(FnCtx::new(&builder.module, id, *line_no));
            }
            ".extern" | ".dataextern" | ".global" | ".init" => {}
            ".params" => {
                let Some(ctx) = fctx.as_mut() else {
                    return Err(MirParseError {
                        line: *line_no,
                        message: ".params outside of a function".into(),
                    });
                };
                let mut c = Cursor {
                    toks: &toks[1..],
                    pos: 0,
                    line: *line_no,
                    depth: 0,
                };
                parse_params(&mut builder.module, ctx, &mut c)?;
            }
            _ => {
                let Some(ctx) = fctx.as_mut() else {
                    return Err(MirParseError {
                        line: *line_no,
                        message: format!("`{first}` outside of a function"),
                    });
                };
                let is_label_line = parse_label(first).is_some() && matches!(toks.get(1), Some(Tok::Punct(':')) | Some(Tok::Punct('(')));
                if is_label_line {
                    let mut c = Cursor {
                        toks: &toks[1..],
                        pos: 0,
                        line: *line_no,
                        depth: 0,
                    };
                    parse_label_line(&mut builder.module, ctx, first, &names, &mut c)?;
                } else {
                    let mut c = Cursor {
                        toks,
                        pos: 0,
                        line: *line_no,
                        depth: 0,
                    };
                    parse_inst(&mut builder.module, ctx, &names, &mut c)?;
                }
            }
        }
    }
    if let Some(ctx) = fctx.take() {
        close_function(&mut builder.module, ctx)?;
    }
    resolve_data_relocs(&mut builder.module, &names)?;

    for (id, line) in &func_order {
        let errors = crate::verify::verify_func(&builder.module.funcs[*id]);
        if let Some(message) = errors.into_iter().next() {
            return Err(MirParseError { line: *line, message });
        }
    }
    Ok(builder.finish())
}

/// Deferred relocations (forward references in global initializers)
/// become ordinary Func/FuncExtern/Global relocations once every
/// declaration in the file is known.
fn resolve_data_relocs(module: &mut Module, names: &Names) -> Result<(), MirParseError> {
    let resolve = |reloc: &mut DataReloc| -> Result<(), (u32, String)> {
        let DataReloc::Deferred { name, addend, line } = reloc else {
            return Ok(());
        };
        let (name, addend, line) = (std::mem::take(name), *addend, *line);
        if let Some(&target) = names.funcs.get(name.as_str()) {
            *reloc = DataReloc::Func { target };
        } else if let Some(&target) = names.externs.get(name.as_str()) {
            *reloc = DataReloc::FuncExtern { target };
        } else if let Some(&target) = names.globals.get(name.as_str()) {
            *reloc = DataReloc::Global { target, addend };
        } else {
            return Err((line, format!("unknown relocation symbol @{name}")));
        }
        Ok(())
    };
    for global in module.globals.iter_mut() {
        for (_, reloc) in global.relocs.iter_mut() {
            resolve(reloc).map_err(|(line, message)| MirParseError { line, message })?;
        }
        for (_, reloc) in global.relocs32.iter_mut() {
            resolve(reloc).map_err(|(line, message)| MirParseError { line, message })?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Lexer
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
enum Tok {
    Word(String),
    /// A double-quoted string literal (inline-asm template, constraint,
    /// name, clobber, or label), with escapes already decoded.
    Str(String),
    Punct(char),
}

const PUNCT: &str = "(){}[]<>,:=";

/// Cut a `#` comment, ignoring `#` bytes inside a double-quoted string.
fn strip_comment(line: &str) -> &str {
    let mut in_str = false;
    let mut escaped = false;
    for (i, ch) in line.char_indices() {
        if in_str {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_str = false;
            }
        } else if ch == '"' {
            in_str = true;
        } else if ch == '#' {
            return &line[..i];
        }
    }
    line
}

fn lex(line: &str) -> Vec<Tok> {
    let mut toks = Vec::new();
    let mut chars = line.chars().peekable();
    while let Some(&c) = chars.peek() {
        if c.is_whitespace() {
            chars.next();
            continue;
        }
        if c == '"' {
            chars.next();
            toks.push(Tok::Str(lex_string(&mut chars)));
            continue;
        }
        if PUNCT.contains(c) {
            chars.next();
            toks.push(Tok::Punct(c));
            continue;
        }
        let mut word = String::new();
        while let Some(&c) = chars.peek() {
            if c.is_whitespace() || PUNCT.contains(c) {
                if c == '>' && word == "-" {
                    word.push('>');
                    chars.next();
                }
                break;
            }
            word.push(c);
            chars.next();
        }
        toks.push(Tok::Word(word));
    }
    toks
}

fn lex_string(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) -> String {
    let mut out = String::new();
    while let Some(c) = chars.next() {
        match c {
            '"' => break,
            '\\' => match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('0') => out.push('\0'),
                Some('x') => {
                    let hi = chars.next().and_then(|c| c.to_digit(16));
                    let lo = chars.next().and_then(|c| c.to_digit(16));
                    match (hi, lo) {
                        (Some(hi), Some(lo)) => out.push(char::from((hi * 16 + lo) as u8)),
                        _ => out.push('x'),
                    }
                }
                Some(other) => out.push(other),
                None => break,
            },
            other => out.push(other),
        }
    }
    out
}

struct Cursor<'t> {
    toks: &'t [Tok],
    pos: usize,
    line: u32,
    depth: u32,
}

impl<'t> Cursor<'t> {
    fn err(&self, message: impl Into<String>) -> MirParseError {
        MirParseError {
            line: self.line,
            message: message.into(),
        }
    }

    fn done(&self) -> bool {
        self.pos >= self.toks.len()
    }

    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn next(&mut self) -> Option<Tok> {
        let tok = self.toks.get(self.pos).cloned();
        if tok.is_some() {
            self.pos += 1;
        }
        tok
    }

    fn peek_word(&self) -> Option<&str> {
        match self.peek() {
            Some(Tok::Word(w)) => Some(w),
            _ => None,
        }
    }

    fn word(&mut self) -> Result<String, MirParseError> {
        match self.next() {
            Some(Tok::Word(w)) => Ok(w),
            Some(Tok::Str(s)) => Err(self.err(format!("expected a token, found string \"{s}\""))),
            Some(Tok::Punct(p)) => Err(self.err(format!("expected a token, found `{p}`"))),
            None => Err(self.err("unexpected end of line")),
        }
    }

    fn string(&mut self) -> Result<String, MirParseError> {
        match self.next() {
            Some(Tok::Str(s)) => Ok(s),
            Some(Tok::Word(w)) => Err(self.err(format!("expected a quoted string, found `{w}`"))),
            Some(Tok::Punct(p)) => Err(self.err(format!("expected a quoted string, found `{p}`"))),
            None => Err(self.err("expected a quoted string, found end of line")),
        }
    }

    fn eat_word(&mut self, word: &str) -> bool {
        if self.peek_word() == Some(word) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expect_word(&mut self, word: &str) -> Result<(), MirParseError> {
        if self.eat_word(word) { Ok(()) } else { Err(self.err(format!("expected `{word}`"))) }
    }

    fn eat_punct(&mut self, p: char) -> bool {
        if self.peek() == Some(&Tok::Punct(p)) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expect_punct(&mut self, p: char) -> Result<(), MirParseError> {
        if self.eat_punct(p) { Ok(()) } else { Err(self.err(format!("expected `{p}`"))) }
    }
}

fn expect_done(c: &Cursor) -> Result<(), MirParseError> {
    match c.peek() {
        Some(Tok::Word(w)) => Err(c.err(format!("unexpected trailing input starting at `{w}`"))),
        Some(Tok::Str(s)) => Err(c.err(format!("unexpected trailing input starting at string \"{s}\""))),
        Some(Tok::Punct(p)) => Err(c.err(format!("unexpected trailing input starting at `{p}`"))),
        None => Ok(()),
    }
}

fn symbol(word: &str) -> Option<&str> {
    word.strip_prefix('@').filter(|s| !s.is_empty())
}

fn value_num(word: &str) -> Option<u32> {
    let rest = word.strip_prefix('%')?;
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    rest.parse().ok()
}

fn parse_label(word: &str) -> Option<u32> {
    let rest = word.strip_prefix('b')?;
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    rest.parse().ok()
}

fn is_digits(word: &str) -> bool {
    !word.is_empty() && word.bytes().all(|b| b.is_ascii_digit())
}

fn parse_i128_lit(word: &str) -> Option<i128> {
    let (negative, rest) = match word.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, word),
    };
    let value = match rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X")) {
        Some(hex) if is_hex(hex) => i128::from_str_radix(hex, 16).ok()?,
        Some(_) => return None,
        None if is_digits(rest) => rest.parse().ok()?,
        None => return None,
    };
    Some(if negative { -value } else { value })
}

fn parse_u64_lit(word: &str) -> Option<u64> {
    let value = parse_i128_lit(word)?;
    u64::try_from(value).ok()
}

fn is_hex(word: &str) -> bool {
    !word.is_empty() && word.bytes().all(|b| b.is_ascii_hexdigit())
}

fn parse_hex_bytes(word: &str) -> Result<Vec<u8>, String> {
    if word.len() % 2 != 0 {
        return Err("bytes literal must have an even number of hex digits".into());
    }
    if !is_hex(word) {
        return Err("bytes literal must be hexadecimal".into());
    }
    (0..word.len() / 2)
        .map(|i| u8::from_str_radix(&word[i * 2..i * 2 + 2], 16))
        .collect::<Result<Vec<u8>, _>>()
        .map_err(|_| "invalid hex byte".into())
}

/// `f64:0x3ff0...` at the cursor: `word` must name a float kind and be
/// followed by `:` and a hex bit pattern. Returns `None` when `word` is
/// not a float kind (the caller falls through to other interpretations).
fn parse_float_const(c: &mut Cursor, word: &str) -> Result<Option<(FloatKind, u128)>, MirParseError> {
    let kind = match word {
        "f16" => FloatKind::F16,
        "f32" => FloatKind::F32,
        "f64" => FloatKind::F64,
        "f80" => FloatKind::F80,
        "f128" => FloatKind::F128,
        _ => return Ok(None),
    };
    if c.peek() != Some(&Tok::Punct(':')) {
        return Ok(None);
    }
    c.expect_punct(':')?;
    let hex = c.word()?;
    let hex = hex.strip_prefix("0x").unwrap_or(&hex);
    let max_digits = match kind {
        FloatKind::F16 => 4,
        FloatKind::F32 => 8,
        FloatKind::F64 => 16,
        FloatKind::F80 | FloatKind::F128 => 32,
    };
    if hex.len() > max_digits || !is_hex(hex) {
        return Err(c.err(format!("bad {word} bit pattern `{hex}`")));
    }
    let bits = u128::from_str_radix(hex, 16).map_err(|_| c.err(format!("bad {word} bit pattern `{hex}`")))?;
    Ok(Some((kind, bits)))
}

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

fn int_ty_from_word(word: &str) -> Option<Ty> {
    let rest = word.strip_prefix('i')?;
    if !is_digits(rest) {
        return None;
    }
    let bits: u32 = rest.parse().ok()?;
    if bits == 0 {
        return None;
    }
    Some(if bits > crate::ty::MAX_SCALAR_INT_BITS {
        Ty::WideInt { bits }
    } else {
        Ty::Int { bits }
    })
}

fn parse_ty(c: &mut Cursor) -> Result<Ty, MirParseError> {
    c.depth += 1;
    if c.depth > 100 {
        return Err(c.err("type nesting too deep"));
    }
    let ty = parse_ty_inner(c);
    c.depth -= 1;
    ty
}

fn parse_ty_inner(c: &mut Cursor) -> Result<Ty, MirParseError> {
    if c.eat_punct('[') {
        let len_word = c.word()?;
        let len = parse_u64_lit(&len_word).ok_or_else(|| c.err(format!("bad array length `{len_word}`")))?;
        c.expect_word("x")?;
        let elem = parse_ty(c)?;
        c.expect_punct(']')?;
        return Ok(Ty::Array { elem: Box::new(elem), len });
    }
    let word = c.word()?;
    parse_ty_word(c, &word)
}

fn parse_ty_word(c: &mut Cursor, word: &str) -> Result<Ty, MirParseError> {
    match word {
        "void" => return Ok(Ty::Void),
        "bool" => return Ok(Ty::Bool),
        "f16" => return Ok(Ty::Float(FloatKind::F16)),
        "f32" => return Ok(Ty::Float(FloatKind::F32)),
        "f64" => return Ok(Ty::Float(FloatKind::F64)),
        "f80" => return Ok(Ty::Float(FloatKind::F80)),
        "f128" => return Ok(Ty::Float(FloatKind::F128)),
        "ptr" => {
            if c.eat_punct('(') {
                let pointee = parse_ty(c)?;
                c.expect_punct(')')?;
                return Ok(Ty::ptr(pointee));
            }
            c.expect_punct('<')?;
            let digits = match c.peek() {
                Some(Tok::Word(w)) if is_digits(w) => w.clone(),
                _ => String::new(),
            };
            if !digits.is_empty() {
                if !c.peek_ahead_is(1, '>') {
                    return Err(c.err("ptr needs a pointee: ptr<T> or ptr<bits>(T)"));
                }
                c.next();
                c.expect_punct('>')?;
                c.expect_punct('(')?;
                let pointee = parse_ty(c)?;
                c.expect_punct(')')?;
                let bits: u32 = digits.parse().map_err(|_| c.err(format!("bad pointer width `{digits}`")))?;
                return Ok(Ty::ptr_bits(pointee, bits));
            }
            let pointee = parse_ty(c)?;
            c.expect_punct('>')?;
            return Ok(Ty::ptr(pointee));
        }
        "struct" => {
            c.expect_punct('<')?;
            let size_word = c.word()?;
            let size = parse_u64_lit(&size_word).ok_or_else(|| c.err(format!("bad struct size `{size_word}`")))?;
            c.expect_punct('>')?;
            c.expect_punct('{')?;
            let mut fields = Vec::new();
            let mut offsets = Vec::new();
            loop {
                if c.eat_punct('}') {
                    break;
                }
                let off_word = c.word()?;
                let off = parse_u64_lit(&off_word).ok_or_else(|| c.err(format!("bad field offset `{off_word}`")))?;
                c.expect_punct(':')?;
                fields.push(parse_ty(c)?);
                offsets.push(off);
                if !c.eat_punct(',') {
                    c.expect_punct('}')?;
                    break;
                }
            }
            return Ok(Ty::Struct { fields, offsets, size });
        }
        _ => {}
    }
    if word == "wasm.gc.ref" || word == "wasm.gc.ref.null" {
        let nullable = word == "wasm.gc.ref.null";
        c.expect_punct('(')?;
        let heap = parse_gc_heap(c)?;
        c.expect_punct(')')?;
        return Ok(Ty::WasmGcRef { heap, nullable });
    }
    if let Some(rest) = word.strip_prefix("wasm.gc.struct") {
        let id = gc_id_suffix(c, rest, word)?;
        c.expect_punct('<')?;
        let mut fields = Vec::new();
        loop {
            if c.eat_punct('>') {
                break;
            }
            fields.push(parse_ty(c)?);
            if c.eat_punct('>') {
                break;
            }
            c.expect_punct(',')?;
        }
        return Ok(Ty::WasmGcStruct { id, fields });
    }
    if let Some(rest) = word.strip_prefix("wasm.gc.array") {
        let id = gc_id_suffix(c, rest, word)?;
        c.expect_punct('<')?;
        let elem = parse_ty(c)?;
        c.expect_punct('>')?;
        return Ok(Ty::WasmGcArray { id, elem: Box::new(elem) });
    }
    if let Some(ty) = vector_ty_from_word(word) {
        return Ok(ty);
    }
    if let Some(ty) = int_ty_from_word(word) {
        return Ok(ty);
    }
    Err(c.err(format!("unknown type `{word}`")))
}

impl<'t> Cursor<'t> {
    fn peek_ahead_is(&self, offset: usize, p: char) -> bool {
        self.toks.get(self.pos + offset) == Some(&Tok::Punct(p))
    }
}

/// Optional `@<id>` nominal-identity suffix on a GC heap type word
/// (`wasm.gc.struct@7`); absent means the anonymous id 0. (`#` would
/// start a comment in MIR text.)
fn gc_id_suffix(c: &Cursor, rest: &str, word: &str) -> Result<u32, MirParseError> {
    if rest.is_empty() {
        return Ok(0);
    }
    if let Some(digits) = rest.strip_prefix('@') {
        return digits.parse::<u32>().map_err(|_| c.err(format!("bad GC type id in `{word}`")));
    }
    Err(c.err(format!("unknown type `{word}`")))
}

/// A GC heap type as printed by `heap_str`: an abstract heap name
/// (`func`, `any`, ...) or a concrete `wasm.gc.struct<...>` /
/// `wasm.gc.array<...>` type.
fn parse_gc_heap(c: &mut Cursor) -> Result<WasmGcHeapTy, MirParseError> {
    use WasmGcHeapTy as H;
    let peeked = match c.peek() {
        Some(Tok::Word(w)) => w.clone(),
        _ => String::new(),
    };
    let abstract_heap = match peeked.as_str() {
        "func" => Some(H::Func),
        "extern" => Some(H::Extern),
        "any" => Some(H::Any),
        "eq" => Some(H::Eq),
        "i31" => Some(H::I31),
        "array" => Some(H::Array),
        "struct" => Some(H::Struct),
        "none" => Some(H::None),
        "nofunc" => Some(H::NoFunc),
        "noextern" => Some(H::NoExtern),
        _ => None,
    };
    if let Some(heap) = abstract_heap {
        c.word()?;
        return Ok(heap);
    }
    let t = parse_ty(c)?;
    match t {
        Ty::WasmGcStruct { .. } => Ok(H::StructOf(Box::new(t))),
        Ty::WasmGcArray { .. } => Ok(H::ArrayOf(Box::new(t))),
        _ => Err(c.err(format!("GC ref heap must be a struct/array type, got {t:?}"))),
    }
}

/// `v<lanes>x<lanety>`: a SIMD vector type as displayed by the printer.
fn vector_ty_from_word(word: &str) -> Option<Ty> {
    let rest = word.strip_prefix('v')?;
    let (lanes, lane) = rest.split_once('x')?;
    let lanes: u32 = lanes.parse().ok()?;
    let elem = match lane {
        "f32" => Ty::Float(FloatKind::F32),
        "f64" => Ty::Float(FloatKind::F64),
        other => int_ty_from_word(other)?,
    };
    Some(Ty::vector(elem, lanes))
}

fn parse_sig(c: &mut Cursor) -> Result<Signature, MirParseError> {
    c.expect_word("sig")?;
    c.expect_punct('=')?;
    c.expect_punct('(')?;
    let mut params = Vec::new();
    let mut variadic = false;
    // `sret T` marks the hidden out-pointer of an aggregate return.
    let sret = c.eat_word("sret");
    loop {
        if c.eat_punct(')') {
            break;
        }
        if c.eat_word("...") {
            variadic = true;
            c.expect_punct(')')?;
            break;
        }
        params.push(parse_ty(c)?);
        if !c.eat_punct(',') {
            c.expect_punct(')')?;
            break;
        }
    }
    if sret && params.is_empty() {
        return Err(c.err("sret parameter list is empty"));
    }
    c.expect_word("->")?;
    let ret = parse_ty(c)?;
    Ok(Signature { params, ret, variadic, sret })
}

// ---------------------------------------------------------------------------
// Module items
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Names {
    funcs: HashMap<String, Func>,
    externs: HashMap<String, Extern>,
    globals: HashMap<String, Global>,
}

fn parse_func_decl(builder: &mut ModuleBuilder, names: &mut Names, c: &mut Cursor) -> Result<Func, MirParseError> {
    let word = c.word()?;
    let name = symbol(&word).ok_or_else(|| c.err(format!("expected @name after .func, found `{word}`")))?;
    let mut local = false;
    let mut weak = false;
    let mut inline = false;
    let mut force_inline = false;
    let mut personality: Option<Extern> = None;
    let mut section: Option<String> = None;
    loop {
        let flag = c.peek_word().map(str::to_string);
        match flag.as_deref() {
            Some("local") => {
                c.next();
                local = true;
            }
            Some("weak") => {
                c.next();
                weak = true;
            }
            Some("inline") => {
                c.next();
                inline = true;
            }
            Some("force_inline") => {
                c.next();
                inline = true;
                force_inline = true;
            }
            Some("sig") => break,
            Some(other) => return Err(c.err(format!("unexpected `.func` flag `{other}`"))),
            None => return Err(c.err(".func is missing sig=")),
        }
    }
    let sig = parse_sig(c)?;
    if c.eat_word("section") {
        c.expect_punct('=')?;
        section = Some(c.string()?);
    }
    if c.eat_word("personality") {
        c.expect_punct('=')?;
        let word = c.word()?;
        let pname = symbol(&word).ok_or_else(|| c.err(format!("expected @name after personality=, found `{word}`")))?;
        personality = Some(*names.externs.get(pname).ok_or_else(|| c.err(format!("unknown personality @{pname} (missing .extern)")))?);
    }
    expect_done(c)?;
    if names.funcs.contains_key(name) {
        return Err(c.err(format!("duplicate function @{name}")));
    }
    let (id, _) = builder.declare(name, sig);
    let func = builder.func_mut(id);
    func.local = local;
    func.weak = weak;
    func.inline = inline;
    func.force_inline = force_inline;
    func.section = section;
    func.personality = personality;
    names.funcs.insert(name.to_string(), id);
    Ok(id)
}

fn parse_extern_decl(builder: &mut ModuleBuilder, names: &mut Names, c: &mut Cursor) -> Result<(), MirParseError> {
    let word = c.word()?;
    let name = symbol(&word).ok_or_else(|| c.err(format!("expected @name after .extern, found `{word}`")))?;
    let mut sig: Option<Signature> = None;
    let mut weak = false;
    while !c.done() {
        let item = c.peek_word().map(str::to_string);
        match item.as_deref() {
            Some("sig") => sig = Some(parse_sig(c)?),
            Some("weak") => {
                c.next();
                weak = true;
            }
            Some(other) => return Err(c.err(format!("unexpected `.extern` item `{other}`"))),
            None => return Err(c.err(format!("unexpected token after .extern @{}", name))),
        }
    }
    let sig = sig.ok_or_else(|| c.err(".extern is missing sig="))?;
    expect_done(c)?;
    if names.externs.contains_key(name) {
        return Err(c.err(format!("duplicate extern @{name}")));
    }
    let id = builder.module.push_extern(name, sig);
    builder.module.externs[id].weak = weak;
    names.externs.insert(name.to_string(), id);
    Ok(())
}

/// `.init @name`: register a function defined in this file as a
/// pre-`main` constructor. The target must already be declared
/// (single-pass resolution, like reloc symbols); a function may be
/// registered at most once. List order is the emission order.
fn parse_init_decl(builder: &mut ModuleBuilder, names: &mut Names, c: &mut Cursor) -> Result<(), MirParseError> {
    let word = c.word()?;
    let name = symbol(&word).ok_or_else(|| c.err(format!("expected @name after .init, found `{word}`")))?;
    expect_done(c)?;
    let Some(&func) = names.funcs.get(name) else {
        if names.externs.contains_key(name) {
            return Err(c.err(format!(".init target @{name} is an .extern; it must be a function defined in this file")));
        }
        return Err(c.err(format!("unknown .init target @{name} (missing .func)")));
    };
    let sig = &builder.module.funcs[func].sig;
    if !sig.params.is_empty() || !sig.ret.is_void() {
        return Err(c.err(format!(".init target @{name} must take no parameters and return void")));
    }
    if builder.module.init_funcs.contains(&func) {
        return Err(c.err(format!("duplicate .init entry @{name}")));
    }
    builder.module.init_funcs.push(func);
    Ok(())
}

fn parse_dataextern_decl(builder: &mut ModuleBuilder, names: &mut Names, c: &mut Cursor) -> Result<(), MirParseError> {
    let word = c.word()?;
    let name = symbol(&word).ok_or_else(|| c.err(format!("expected @name after .dataextern, found `{word}`")))?;
    c.expect_word("ty")?;
    c.expect_punct('=')?;
    let ty = parse_ty(c)?;
    let tls = if c.peek_word() == Some("tls") {
        c.next();
        true
    } else {
        false
    };
    expect_done(c)?;
    if names.globals.contains_key(name) {
        return Err(c.err(format!("duplicate data symbol @{name}")));
    }
    let id = builder.module.push_data_extern(name, ty);
    builder.module.globals[id].tls = tls;
    names.globals.insert(name.to_string(), id);
    Ok(())
}

fn parse_global_decl(builder: &mut ModuleBuilder, names: &mut Names, c: &mut Cursor) -> Result<(), MirParseError> {
    let word = c.word()?;
    let name = symbol(&word).ok_or_else(|| c.err(format!("expected @name after .global, found `{word}`")))?;
    let mut local = false;
    let mut weak = false;
    let mut hidden = false;
    let mut tls = false;
    let mut writable = true;
    let mut align: Option<u64> = None;
    let mut ty: Option<Ty> = None;
    let mut init: Option<Option<Const>> = None;
    let mut relocs: Vec<(u64, DataReloc)> = Vec::new();
    while !c.done() {
        let item = c.peek_word().map(str::to_string);
        match item.as_deref() {
            Some("local") => {
                c.next();
                local = true;
            }
            Some("weak") => {
                c.next();
                weak = true;
            }
            Some("hidden") => {
                c.next();
                hidden = true;
            }
            Some("tls") => {
                c.next();
                tls = true;
            }
            Some("const") => {
                c.next();
                writable = false;
            }
            Some("align") => {
                c.next();
                c.expect_punct('=')?;
                let word = c.word()?;
                align = Some(parse_u64_lit(&word).ok_or_else(|| c.err(format!("bad alignment `{word}`")))?);
            }
            Some("ty") => {
                c.next();
                c.expect_punct('=')?;
                ty = Some(parse_ty(c)?);
            }
            Some("init") => {
                c.next();
                c.expect_punct('=')?;
                let ty = ty.as_ref().ok_or_else(|| c.err(".global init= needs ty= first"))?;
                init = Some(parse_global_init(c, ty, names, &mut relocs)?);
            }
            Some(other) => return Err(c.err(format!("unexpected `.global` item `{other}`"))),
            None => return Err(c.err(format!("unexpected token after .global @{}", name))),
        }
    }
    let ty = ty.ok_or_else(|| c.err(format!(".global @{name} is missing ty=")))?;
    let init = init.ok_or_else(|| c.err(format!(".global @{name} is missing init=")))?;
    expect_done(c)?;
    if names.globals.contains_key(name) {
        return Err(c.err(format!("duplicate data symbol @{name}")));
    }
    let id = builder.module.push_global(name, ty, init);
    let global = &mut builder.module.globals[id];
    global.local = local;
    global.weak = weak;
    global.hidden = hidden;
    global.tls = tls;
    global.writable = writable;
    // Every definition needs a `set_align`; without an explicit
    // `align=`, the type's natural alignment is the only sound choice
    // (both backends otherwise default to byte alignment). Text
    // producers use `align=` only to override, e.g. for an
    // over-aligned object whose MIR type does not carry the attribute.
    global.align = Some(align.unwrap_or_else(|| ty_align(&global.ty)));
    global.relocs = relocs;
    names.globals.insert(name.to_string(), id);
    Ok(())
}

fn parse_global_init(c: &mut Cursor, ty: &Ty, names: &Names, relocs: &mut Vec<(u64, DataReloc)>) -> Result<Option<Const>, MirParseError> {
    if c.eat_word("undef") {
        return Ok(None);
    }
    if c.eat_word("zeroinit") {
        return Ok(Some(Const::Zero));
    }
    if c.eat_punct('[') {
        let size = ty.size_bytes();
        if size > 1 << 32 {
            return Err(c.err("aggregate initializer exceeds 4 GiB"));
        }
        let mut image = vec![0u8; size as usize];
        parse_aggregate_init(c, ty, &mut image, 0, names, relocs)?;
        return Ok(Some(Const::Bytes(image)));
    }
    Ok(Some(parse_scalar_init(c, ty, names, relocs, 0)?))
}

/// `reloc @sym` or `reloc @sym+<offset>` (no whitespace before the
/// addend, per the emitter). The symbol kind picks the relocation
/// flavor: .func → Func, .extern → FuncExtern, .global/.dataextern →
/// Global with the addend.
fn parse_reloc(names: &Names, c: &mut Cursor) -> Result<DataReloc, MirParseError> {
    let word = c.word().map_err(|_| c.err("reloc needs a @symbol"))?;
    let body = symbol(&word).ok_or_else(|| c.err(format!("expected @symbol after reloc, found `{word}`")))?;
    let (name, addend) = match body.split_once('+') {
        Some((name, off)) => {
            let offset = parse_u64_lit(off).ok_or_else(|| c.err(format!("bad relocation addend `+{off}`")))?;
            let addend = i64::try_from(offset).map_err(|_| c.err(format!("relocation addend `+{off}` out of range")))?;
            (name, addend)
        }
        None => (body, 0i64),
    };
    if let Some(&target) = names.funcs.get(name) {
        return Ok(DataReloc::Func { target });
    }
    if let Some(&target) = names.externs.get(name) {
        return Ok(DataReloc::FuncExtern { target });
    }
    if let Some(&target) = names.globals.get(name) {
        return Ok(DataReloc::Global { target, addend });
    }
    // Not declared yet: a forward reference (the emitter may order a
    // global's users before its definition). Deferred until the whole
    // file has been parsed.
    Ok(DataReloc::Deferred {
        name: name.to_string(),
        addend,
        line: c.line,
    })
}

/// Relocations may only patch pointer-width slots (`long` covers C's
/// `(long)&obj` spelling), matching where glcc_lower_mir emits them.
fn check_reloc_type(c: &Cursor, ty: &Ty) -> Result<(), MirParseError> {
    match ty {
        Ty::Ptr { .. } | Ty::Int { bits: 64 } => Ok(()),
        _ => Err(c.err(format!("reloc initializer for non-pointer type {ty:?}"))),
    }
}

fn parse_scalar_init(c: &mut Cursor, ty: &Ty, names: &Names, relocs: &mut Vec<(u64, DataReloc)>, off: u64) -> Result<Const, MirParseError> {
    let word = c.word()?;
    if word == "reloc" {
        let reloc = parse_reloc(names, c)?;
        check_reloc_type(c, ty)?;
        let size = ty.size_bytes() as usize;
        relocs.push((off, reloc));
        return Ok(Const::Bytes(vec![0u8; size]));
    }
    if word == "null" {
        if !matches!(ty, Ty::Ptr { .. }) {
            return Err(c.err("null initializer for a non-pointer"));
        }
        return Ok(Const::Null);
    }
    if word == "bytes" {
        c.expect_punct('<')?;
        let hex = c.word()?;
        c.expect_punct('>')?;
        return Ok(Const::Bytes(parse_hex_bytes(&hex).map_err(|e| c.err(e))?));
    }
    if let Some((kind, bits)) = parse_float_const(c, &word)? {
        match ty {
            Ty::Float(k) if *k == kind => {}
            _ => return Err(c.err(format!("float initializer kind does not match type {ty:?}"))),
        }
        return Ok(Const::Float { kind, bits });
    }
    if let Some(value) = parse_i128_lit(&word) {
        let bits = match ty {
            Ty::Int { bits } | Ty::WideInt { bits } => *bits,
            Ty::Bool => 1,
            Ty::Ptr { bits, .. } => *bits,
            _ => return Err(c.err(format!("integer initializer for non-scalar type {ty:?}"))),
        };
        return Ok(Const::Int { bits, value }.canonical());
    }
    Err(c.err(format!("expected an initializer constant, found `{word}`")))
}

/// Fill a dense aggregate image from a `[c0, c1, ...]` list; elements
/// land at the type's own offsets (struct) or strides (array), C's
/// remainder rule covers omitted elements with zero bytes. `base` is
/// where this aggregate starts in the enclosing image, so a nested `[`
/// initializer writes at its own element offset rather than at 0.
fn parse_aggregate_init(c: &mut Cursor, ty: &Ty, image: &mut [u8], base: u64, names: &Names, relocs: &mut Vec<(u64, DataReloc)>) -> Result<(), MirParseError> {
    c.depth += 1;
    if c.depth > 100 {
        return Err(c.err("initializer nesting too deep"));
    }
    let result = parse_aggregate_init_inner(c, ty, image, base, names, relocs);
    c.depth -= 1;
    result
}

fn parse_aggregate_init_inner(c: &mut Cursor, ty: &Ty, image: &mut [u8], base: u64, names: &Names, relocs: &mut Vec<(u64, DataReloc)>) -> Result<(), MirParseError> {
    let mut index = 0u64;
    loop {
        if c.eat_punct(']') {
            return Ok(());
        }
        let (off, elem) = match ty {
            Ty::Array { elem, len } => {
                if index >= *len {
                    return Err(c.err("more initializers than array elements"));
                }
                (index * elem.size_bytes(), elem.as_ref().clone())
            }
            Ty::Struct { fields, offsets, .. } => {
                if index as usize >= fields.len() {
                    return Err(c.err("more initializers than struct fields"));
                }
                (offsets[index as usize], fields[index as usize].clone())
            }
            _ => return Err(c.err("aggregate initializer for a non-aggregate type")),
        };
        write_init_element(c, &elem, image, base + off, names, relocs)?;
        index += 1;
        if !c.eat_punct(',') {
            c.expect_punct(']')?;
            return Ok(());
        }
    }
}

fn write_init_element(c: &mut Cursor, ty: &Ty, image: &mut [u8], off: u64, names: &Names, relocs: &mut Vec<(u64, DataReloc)>) -> Result<(), MirParseError> {
    if c.eat_punct('[') {
        return parse_aggregate_init(c, ty, image, off, names, relocs);
    }
    if c.eat_word("zeroinit") || c.eat_word("undef") || c.eat_word("null") {
        return Ok(());
    }
    if c.eat_word("reloc") {
        let reloc = parse_reloc(names, c)?;
        check_reloc_type(c, ty)?;
        relocs.push((off, reloc));
        return Ok(());
    }
    let size = ty.size_bytes() as usize;
    let end = off as usize + size;
    if end > image.len() {
        return Err(c.err("initializer does not fit the global's type"));
    }
    let word = c.word()?;
    if word == "bytes" {
        c.expect_punct('<')?;
        let hex = c.word()?;
        c.expect_punct('>')?;
        let bytes = parse_hex_bytes(&hex).map_err(|e| c.err(e))?;
        if bytes.len() != size {
            return Err(c.err("bytes literal length does not match the element size"));
        }
        image[off as usize..end].copy_from_slice(&bytes);
        return Ok(());
    }
    if let Some((kind, bits)) = parse_float_const(c, &word)? {
        match ty {
            Ty::Float(k) if *k == kind => {}
            _ => return Err(c.err(format!("float initializer kind does not match type {ty:?}"))),
        }
        image[off as usize..end].copy_from_slice(&bits.to_le_bytes()[..size]);
        return Ok(());
    }
    if let Some(value) = parse_i128_lit(&word) {
        image[off as usize..end].copy_from_slice(&(value as u128).to_le_bytes()[..size]);
        return Ok(());
    }
    Err(c.err(format!("expected an initializer constant, found `{word}`")))
}

// ---------------------------------------------------------------------------
// Function bodies
// ---------------------------------------------------------------------------

struct FnCtx {
    func: Func,
    /// Every `%n` mentioned in the function, bound to its arena value.
    values: HashMap<u32, Value>,
    /// The `%n` that have a definition (param or instruction result).
    defined: HashSet<u32>,
    /// First-use line of every `%n`, for use-without-definition errors.
    use_lines: HashMap<u32, u32>,
    /// Arena values created by a forward reference and not yet defined.
    unresolved: HashSet<Value>,
    /// Block params typed from a pending branch argument, awaiting the
    /// argument's definition to learn their type.
    ty_deps: HashMap<Value, Vec<(Block, u32)>>,
    /// Label number to arena block.
    blocks: HashMap<u32, Block>,
    /// Labels that appeared as a label line.
    labeled: HashSet<u32>,
    block_line: HashMap<Block, u32>,
    cur: Option<Block>,
    last_inst_line: Option<u32>,
}

impl FnCtx {
    fn new(module: &Module, func: Func, line: u32) -> Self {
        let entry = module.funcs[func].entry;
        let mut block_line = HashMap::new();
        block_line.insert(entry, line);
        FnCtx {
            func,
            values: HashMap::new(),
            defined: HashSet::new(),
            use_lines: HashMap::new(),
            unresolved: HashSet::new(),
            ty_deps: HashMap::new(),
            blocks: HashMap::from([(0, entry)]),
            labeled: HashSet::new(),
            block_line,
            cur: Some(entry),
            last_inst_line: None,
        }
    }
}

fn close_function(module: &mut Module, ctx: FnCtx) -> Result<(), MirParseError> {
    let entry = module.funcs[ctx.func].entry;
    for (&label, &b) in &ctx.blocks {
        if module.funcs[ctx.func].blocks[b].term.is_none() {
            let line = if Some(b) == ctx.cur {
                ctx.last_inst_line.unwrap_or(ctx.block_line[&b])
            } else {
                ctx.block_line[&b]
            };
            return Err(MirParseError {
                line,
                message: format!("block b{label} has no terminator"),
            });
        }
        if b != entry && !ctx.labeled.contains(&label) {
            return Err(MirParseError {
                line: ctx.block_line[&b],
                message: format!("block b{label} is referenced but never labeled"),
            });
        }
    }
    let mut unbound: Vec<(u32, u32)> = ctx.values.iter().filter(|(n, _)| !ctx.defined.contains(n)).map(|(n, _)| (*n, ctx.use_lines[n])).collect();
    unbound.sort_unstable();
    if let Some((n, line)) = unbound.first() {
        return Err(MirParseError {
            line: *line,
            message: format!("%{n} is used but never defined"),
        });
    }
    Ok(())
}

fn value_ref(module: &mut Module, ctx: &mut FnCtx, n: u32, line: u32) -> Result<Value, MirParseError> {
    ctx.use_lines.entry(n).or_insert(line);
    if let Some(&v) = ctx.values.get(&n) {
        return Ok(v);
    }
    let v = module.funcs[ctx.func].values.push(ValueData {
        ty: Ty::Void,
        def: Def::Const(Const::Null),
    });
    ctx.values.insert(n, v);
    ctx.unresolved.insert(v);
    Ok(v)
}

fn define_value(module: &mut Module, ctx: &mut FnCtx, n: u32, ty: Ty, def: Def, line: u32) -> Result<Value, MirParseError> {
    if ctx.defined.contains(&n) {
        return Err(MirParseError {
            line,
            message: format!("double definition of %{n}"),
        });
    }
    let v = match ctx.values.get(&n) {
        Some(&v) => v,
        None => {
            let v = module.funcs[ctx.func].values.push(ValueData {
                ty: Ty::Void,
                def: Def::Const(Const::Null),
            });
            ctx.values.insert(n, v);
            v
        }
    };
    module.funcs[ctx.func].values[v] = ValueData { ty: ty.clone(), def };
    ctx.defined.insert(n);
    ctx.unresolved.remove(&v);
    if let Some(deps) = ctx.ty_deps.remove(&v) {
        for (b, i) in deps {
            let param = module.funcs[ctx.func].blocks[b].params[i as usize];
            module.funcs[ctx.func].values[param].ty = ty.clone();
        }
    }
    Ok(v)
}

/// The arena block for a label, materializing it (with the branch's
/// argument types as param types) on first reference. Arity is checked
/// once the params exist; an argument whose type is still pending skips
/// the type check and defers the param's type via `ty_deps`.
fn block_ref(module: &mut Module, ctx: &mut FnCtx, label: u32, args: &[Value], line: u32) -> Result<Block, MirParseError> {
    if let Some(&b) = ctx.blocks.get(&label) {
        let func = &mut module.funcs[ctx.func];
        if args.len() != func.blocks[b].params.len() {
            return Err(MirParseError {
                line,
                message: format!("branch to b{label} passes {} arguments but the block takes {}", args.len(), func.blocks[b].params.len()),
            });
        }
        for (i, &a) in args.iter().enumerate() {
            let arg_ty = &func.values[a].ty;
            let param_ty = &func.values[func.blocks[b].params[i]].ty;
            if !matches!(arg_ty, Ty::Void) && arg_ty != param_ty {
                let arg_ty = arg_ty.clone();
                let param_ty = param_ty.clone();
                return Err(MirParseError {
                    line,
                    message: format!("branch argument {} to b{label} has type {arg_ty:?} but the block param is {param_ty:?}", i + 1),
                });
            }
        }
        return Ok(b);
    }
    let func = &mut module.funcs[ctx.func];
    let tys: Vec<Ty> = args.iter().map(|&a| func.values[a].ty.clone()).collect();
    let b = func.push_block(tys);
    for (i, &a) in args.iter().enumerate() {
        if ctx.unresolved.contains(&a) {
            ctx.ty_deps.entry(a).or_default().push((b, i as u32));
        }
    }
    ctx.blocks.insert(label, b);
    ctx.block_line.insert(b, line);
    Ok(b)
}

fn parse_label_line(module: &mut Module, ctx: &mut FnCtx, word: &str, names: &Names, c: &mut Cursor) -> Result<(), MirParseError> {
    let line = c.line;
    let label = parse_label(word).expect("label checked by caller");
    let mut decls: Vec<(u32, Ty)> = Vec::new();
    let mut declares_params = false;
    if c.eat_punct('(') {
        declares_params = true;
        if !c.eat_punct(')') {
            loop {
                let param = c.word()?;
                let n = value_num(&param).ok_or_else(|| c.err(format!("expected %n block parameter, found `{param}`")))?;
                c.expect_punct(':')?;
                let ty = parse_ty(c)?;
                decls.push((n, ty));
                if !c.eat_punct(',') {
                    c.expect_punct(')')?;
                    break;
                }
            }
        }
    }
    let mut lpad: Option<SmallVec<[LpadClause; 4]>> = None;
    if c.eat_word(".lpad") {
        c.expect_punct('[')?;
        let mut clauses = SmallVec::new();
        loop {
            if c.eat_punct(']') {
                break;
            }
            let word = c.word()?;
            match word.as_str() {
                "catchall" => clauses.push(LpadClause::CatchAll),
                "cleanup" => clauses.push(LpadClause::Cleanup),
                "catch" => {
                    let word = c.word()?;
                    let gname = symbol(&word).ok_or_else(|| c.err(format!("expected @name after catch, found `{word}`")))?;
                    let global = *names
                        .globals
                        .get(gname)
                        .ok_or_else(|| c.err(format!("catch of unknown typeinfo @{gname} (missing .dataextern)")))?;
                    clauses.push(LpadClause::Catch(global));
                }
                other => return Err(c.err(format!("unknown .lpad clause `{other}`"))),
            }
            if !c.eat_punct(',') {
                c.expect_punct(']')?;
                break;
            }
        }
        lpad = Some(clauses);
    }
    c.expect_punct(':')?;
    expect_done(c)?;

    if ctx.labeled.contains(&label) {
        return Err(c.err(format!("duplicate label b{label}")));
    }
    if let Some(cur) = ctx.cur
        && ctx.blocks.get(&label) != Some(&cur)
        && module.funcs[ctx.func].blocks[cur].term.is_none()
    {
        let at = ctx.last_inst_line.unwrap_or(ctx.block_line[&cur]);
        return Err(MirParseError {
            line: at,
            message: format!("block b{label} starts while the previous block has no terminator"),
        });
    }
    let b = match ctx.blocks.get(&label) {
        Some(&b) => b,
        None => {
            let tys: Vec<Ty> = decls.iter().map(|(_, ty)| ty.clone()).collect();
            let b = module.funcs[ctx.func].push_block(tys);
            ctx.blocks.insert(label, b);
            ctx.block_line.insert(b, line);
            b
        }
    };
    if let Some(clauses) = lpad {
        module.funcs[ctx.func].blocks[b].lpad = Some(clauses);
    }
    let nparams = module.funcs[ctx.func].blocks[b].params.len();
    if declares_params && nparams != decls.len() {
        return Err(c.err(format!("block b{label} takes {nparams} branch arguments but its label declares {}", decls.len())));
    }
    for (i, (n, ty)) in decls.into_iter().enumerate() {
        let existing = module.funcs[ctx.func].values[module.funcs[ctx.func].blocks[b].params[i]].ty.clone();
        if !matches!(existing, Ty::Void) && existing != ty {
            return Err(c.err(format!("block b{label} param {} is {existing:?} per an earlier branch argument but declared {ty:?}", i + 1)));
        }
        let v = define_value(module, ctx, n, ty, Def::Param(b, i as u32), line)?;
        module.funcs[ctx.func].blocks[b].params[i] = v;
    }
    ctx.labeled.insert(label);
    ctx.cur = Some(b);
    ctx.last_inst_line = None;
    Ok(())
}

fn parse_params(module: &mut Module, ctx: &mut FnCtx, c: &mut Cursor) -> Result<(), MirParseError> {
    let line = c.line;
    let entry = module.funcs[ctx.func].entry;
    if ctx.cur != Some(entry) {
        return Err(c.err(".params must precede any other block"));
    }
    let mut index = module.funcs[ctx.func].blocks[entry].params.len() as u32;
    while !c.done() {
        let word = c.word()?;
        let n = value_num(&word).ok_or_else(|| c.err(format!("expected a %n parameter, found `{word}`")))?;
        c.expect_punct(':')?;
        let ty = parse_ty(c)?;
        let v = define_value(module, ctx, n, ty, Def::Param(entry, index), line)?;
        module.funcs[ctx.func].blocks[entry].params.push(v);
        index += 1;
        if !c.eat_punct(',') {
            break;
        }
    }
    expect_done(c)
}

// ---------------------------------------------------------------------------
// Instructions
// ---------------------------------------------------------------------------

/// An operand as written: a value reference or a constant awaiting its
/// context type.
enum RawOperand {
    Val(Value),
    Int(i128),
    Float { kind: FloatKind, bits: u128 },
    Null,
    Undef,
    Zero,
    Bytes(Vec<u8>),
}

fn parse_operand(module: &mut Module, ctx: &mut FnCtx, c: &mut Cursor) -> Result<RawOperand, MirParseError> {
    let word = c.word()?;
    if let Some(n) = value_num(&word) {
        return Ok(RawOperand::Val(value_ref(module, ctx, n, c.line)?));
    }
    match word.as_str() {
        "null" => return Ok(RawOperand::Null),
        "undef" => return Ok(RawOperand::Undef),
        "zeroinit" => return Ok(RawOperand::Zero),
        "bytes" => {
            c.expect_punct('<')?;
            let hex = c.word()?;
            c.expect_punct('>')?;
            return Ok(RawOperand::Bytes(parse_hex_bytes(&hex).map_err(|e| c.err(e))?));
        }
        _ => {}
    }
    if let Some((kind, bits)) = parse_float_const(c, &word)? {
        return Ok(RawOperand::Float { kind, bits });
    }
    if let Some(value) = parse_i128_lit(&word) {
        return Ok(RawOperand::Int(value));
    }
    Err(c.err(format!("expected an operand, found `{word}`")))
}

fn materialize(module: &mut Module, ctx: &FnCtx, raw: RawOperand, expected: Option<&Ty>, line: u32) -> Result<Value, MirParseError> {
    let err = |message: String| MirParseError { line, message };
    let func = &mut module.funcs[ctx.func];
    Ok(match raw {
        RawOperand::Val(v) => v,
        RawOperand::Int(value) => {
            let ty = expected.ok_or_else(|| err("integer constant has no type from context".into()))?;
            let bits = match ty {
                Ty::Int { bits } | Ty::WideInt { bits } => *bits,
                // An absolute address spelled as an integer constant.
                Ty::Ptr { bits, .. } => *bits,
                Ty::Bool => {
                    if value != 0 && value != 1 {
                        return Err(err("boolean constant must be 0 or 1".to_string()));
                    }
                    1
                }
                _ => return Err(err(format!("integer constant used where {ty:?} is expected"))),
            };
            let konst = Const::Int { bits, value }.canonical();
            func.values.push(ValueData {
                ty: ty.clone(),
                def: Def::Const(konst),
            })
        }
        RawOperand::Float { kind, bits } => {
            match expected {
                Some(Ty::Float(k)) if *k == kind => {}
                Some(other) => return Err(err(format!("float constant used where {other:?} is expected"))),
                None => {}
            }
            func.values.push(ValueData {
                ty: Ty::Float(kind),
                def: Def::Const(Const::Float { kind, bits }),
            })
        }
        RawOperand::Null => {
            let ty = match expected {
                Some(ty @ Ty::Ptr { .. }) => ty.clone(),
                Some(other) => return Err(err(format!("null used where {other:?} is expected"))),
                None => Ty::ptr(Ty::Void),
            };
            func.values.push(ValueData { ty, def: Def::Const(Const::Null) })
        }
        RawOperand::Undef => {
            let ty = expected.ok_or_else(|| err("undef operand has no type from context".into()))?;
            func.values.push(ValueData {
                ty: ty.clone(),
                def: Def::Const(Const::Undef),
            })
        }
        RawOperand::Zero => {
            let ty = expected.ok_or_else(|| err("zeroinit operand has no type from context".into()))?;
            func.values.push(ValueData {
                ty: ty.clone(),
                def: Def::Const(Const::Zero),
            })
        }
        RawOperand::Bytes(bytes) => {
            let ty = expected.ok_or_else(|| err("bytes operand has no type from context".into()))?;
            func.values.push(ValueData {
                ty: ty.clone(),
                def: Def::Const(Const::Bytes(bytes)),
            })
        }
    })
}

fn raw_val_ty(module: &Module, ctx: &FnCtx, raw: &RawOperand) -> Option<Ty> {
    match raw {
        RawOperand::Val(v) => Some(module.funcs[ctx.func].values[*v].ty.clone()),
        _ => None,
    }
}

fn need_val_operand(module: &mut Module, ctx: &mut FnCtx, c: &mut Cursor, what: &str) -> Result<Value, MirParseError> {
    match parse_operand(module, ctx, c)? {
        RawOperand::Val(v) => Ok(v),
        _ => Err(c.err(format!("{what} must be a value reference"))),
    }
}

fn pointee_ty(module: &Module, ctx: &FnCtx, addr: Value) -> Option<Ty> {
    match &module.funcs[ctx.func].values[addr].ty {
        Ty::Ptr { pointee, .. } => Some(pointee.as_ref().clone()),
        _ => None,
    }
}

fn elem_ty_of(module: &Module, ctx: &FnCtx, agg: Value, index: u32) -> Option<Ty> {
    match &module.funcs[ctx.func].values[agg].ty {
        Ty::Struct { fields, .. } => fields.get(index as usize).cloned(),
        Ty::Array { elem, .. } => Some(elem.as_ref().clone()),
        _ => None,
    }
}

fn need_result(result: Option<(u32, Ty)>, op: &str, line: u32) -> Result<(u32, Ty), MirParseError> {
    result.ok_or_else(|| MirParseError {
        line,
        message: format!("{op} needs a result: %n:ty = {op} ..."),
    })
}

fn no_result(result: &Option<(u32, Ty)>, op: &str, line: u32) -> Result<(), MirParseError> {
    if result.is_some() {
        Err(MirParseError {
            line,
            message: format!("{op} does not produce a value"),
        })
    } else {
        Ok(())
    }
}

fn push_inst(module: &mut Module, ctx: &FnCtx, block: Block, kind: InstKind, result: Option<Value>) -> Inst {
    let func = &mut module.funcs[ctx.func];
    let id = Inst::from_usize(func.insts.len());
    func.insts.push(InstData { block, kind, result, loc: None });
    func.blocks[block].insts.push(id);
    id
}

fn emit_value(module: &mut Module, ctx: &mut FnCtx, block: Block, kind: InstKind, n: u32, ty: Ty, line: u32) -> Result<Value, MirParseError> {
    let v = define_value(module, ctx, n, ty, Def::Const(Const::Null), line)?;
    let inst = push_inst(module, ctx, block, kind, Some(v));
    module.funcs[ctx.func].values[v].def = Def::Inst(inst);
    Ok(v)
}

fn binop_op(op: &str) -> Option<fn(Value, Value) -> InstKind> {
    Some(match op {
        "add" => InstKind::Add,
        "sub" => InstKind::Sub,
        "mul" => InstKind::Mul,
        "umulh" => InstKind::Umulh,
        "smulh" => InstKind::Smulh,
        "udiv" => InstKind::Udiv,
        "sdiv" => InstKind::Sdiv,
        "urem" => InstKind::Urem,
        "srem" => InstKind::Srem,
        "and" => InstKind::And,
        "or" => InstKind::Or,
        "xor" => InstKind::Xor,
        "shl" => InstKind::Shl,
        "lshr" => InstKind::LShr,
        "ashr" => InstKind::AShr,
        "fadd" => InstKind::FAdd,
        "fsub" => InstKind::FSub,
        "fmul" => InstKind::FMul,
        "fdiv" => InstKind::FDiv,
        _ => return None,
    })
}

fn unary_op(op: &str) -> Option<fn(Value) -> InstKind> {
    Some(match op {
        "neg" => InstKind::Neg,
        "not" => InstKind::Not,
        "clz" => InstKind::Clz,
        "ctz" => InstKind::Ctz,
        "popcnt" => InstKind::Popcnt,
        "bswap" => InstKind::Bswap,
        "sqrt" => InstKind::Sqrt,
        "ceil" => InstKind::Ceil,
        "floor" => InstKind::Floor,
        "fneg" => InstKind::FNeg,
        _ => return None,
    })
}

fn cast_op(op: &str) -> Option<fn(Value) -> InstKind> {
    Some(match op {
        "trunc" => InstKind::Trunc,
        "zext" => InstKind::Zext,
        "sext" => InstKind::Sext,
        "bitcast" => InstKind::Bitcast,
        "sitof" => InstKind::SItoF,
        "uitof" => InstKind::UItoF,
        "sftoi" => InstKind::SFtoI,
        "uftoi" => InstKind::UFtoI,
        "fptrunc" => InstKind::Fptrunc,
        "fpext" => InstKind::Fpext,
        "ptrtoint" => InstKind::PtrToInt,
        "inttoptr" => InstKind::IntToPtr,
        _ => return None,
    })
}

fn icmp_pred(word: &str) -> Option<IcmpPred> {
    Some(match word {
        "eq" => IcmpPred::Eq,
        "ne" => IcmpPred::Ne,
        "ult" => IcmpPred::Ult,
        "ule" => IcmpPred::Ule,
        "ugt" => IcmpPred::Ugt,
        "uge" => IcmpPred::Uge,
        "slt" => IcmpPred::Slt,
        "sle" => IcmpPred::Sle,
        "sgt" => IcmpPred::Sgt,
        "sge" => IcmpPred::Sge,
        _ => return None,
    })
}

fn fcmp_pred(word: &str) -> Option<FcmpPred> {
    Some(match word {
        "eq" => FcmpPred::Eq,
        "ne" => FcmpPred::Ne,
        "lt" => FcmpPred::Lt,
        "le" => FcmpPred::Le,
        "gt" => FcmpPred::Gt,
        "ge" => FcmpPred::Ge,
        "ord" => FcmpPred::Ord,
        "uno" => FcmpPred::Uno,
        _ => return None,
    })
}

fn parse_result_annotation(c: &mut Cursor) -> Result<Option<(u32, Ty)>, MirParseError> {
    let is_value = matches!(c.peek(), Some(Tok::Word(w)) if w.starts_with('%'));
    if !is_value {
        return Ok(None);
    }
    let word = c.word()?;
    let n = value_num(&word).ok_or_else(|| c.err(format!("bad result binding `{word}`")))?;
    c.expect_punct(':')?;
    let ty = parse_ty(c)?;
    c.expect_punct('=')?;
    Ok(Some((n, ty)))
}

/// `b<N>` optionally followed by `(%a, %b)`; the arguments are plain
/// value references and their count must match the target's params.
/// Like `parse_branch_target`, but the first argument is the
/// tested reference: the target param takes the refined type
/// (`refined`) instead of the argument's own (supertype) type.
fn parse_branch_target_refined(module: &mut Module, ctx: &mut FnCtx, c: &mut Cursor, refined: &Ty) -> Result<(Block, SmallVec<[Value; 4]>), MirParseError> {
    let word = c.word()?;
    let label = parse_label(&word).ok_or_else(|| c.err(format!("expected a block label, found `{word}`")))?;
    let mut args: SmallVec<[Value; 4]> = SmallVec::new();
    if c.eat_punct('(') && !c.eat_punct(')') {
        loop {
            let word = c.word()?;
            let n = value_num(&word).ok_or_else(|| c.err(format!("branch argument `{word}` must be a value reference")))?;
            args.push(value_ref(module, ctx, n, c.line)?);
            if !c.eat_punct(',') {
                c.expect_punct(')')?;
                break;
            }
        }
    }
    if let Some(&b) = ctx.blocks.get(&label) {
        let func = &mut module.funcs[ctx.func];
        if args.len() != func.blocks[b].params.len() {
            return Err(c.err(format!("branch to b{label} passes {} arguments but the block takes {}", args.len(), func.blocks[b].params.len())));
        }
        for (i, &a) in args.iter().enumerate().skip(1) {
            let arg_ty = &func.values[a].ty;
            let param_ty = &func.values[func.blocks[b].params[i]].ty;
            if !matches!(arg_ty, Ty::Void) && arg_ty != param_ty {
                let arg_ty = arg_ty.clone();
                let param_ty = param_ty.clone();
                return Err(c.err(format!("branch argument {} to b{label} has type {arg_ty:?} but the block param is {param_ty:?}", i + 1)));
            }
        }
        return Ok((b, args));
    }
    let func = &mut module.funcs[ctx.func];
    let mut tys: Vec<Ty> = args.iter().map(|&a| func.values[a].ty.clone()).collect();
    if let Some(first) = tys.first_mut() {
        *first = refined.clone();
    }
    let b = func.push_block(tys);
    for (i, &a) in args.iter().enumerate() {
        if ctx.unresolved.contains(&a) {
            ctx.ty_deps.entry(a).or_default().push((b, i as u32));
        }
    }
    ctx.blocks.insert(label, b);
    ctx.block_line.insert(b, c.line);
    Ok((b, args))
}

fn parse_branch_target(module: &mut Module, ctx: &mut FnCtx, c: &mut Cursor) -> Result<(Block, SmallVec<[Value; 4]>), MirParseError> {
    let word = c.word()?;
    let label = parse_label(&word).ok_or_else(|| c.err(format!("expected a block label, found `{word}`")))?;
    let mut args = SmallVec::new();
    if c.eat_punct('(') && !c.eat_punct(')') {
        loop {
            let word = c.word()?;
            let n = value_num(&word).ok_or_else(|| c.err(format!("branch argument `{word}` must be a value reference")))?;
            args.push(value_ref(module, ctx, n, c.line)?);
            if !c.eat_punct(',') {
                c.expect_punct(')')?;
                break;
            }
        }
    }
    let block = block_ref(module, ctx, label, &args, c.line)?;
    Ok((block, args))
}

/// Pre-create a referenced block's params for an edge whose arguments
/// are not plain value references (invoke results, lpad payload). A
/// fresh block gets placeholder params; one that already has params
/// (from its label or another edge) must match the count.
fn reserve_edge_params(module: &mut Module, ctx: &FnCtx, block: Block, tys: &[Ty], line: u32) -> Result<(), MirParseError> {
    let func = &mut module.funcs[ctx.func];
    let have = func.blocks[block].params.len();
    if have == 0 {
        for (i, ty) in tys.iter().enumerate() {
            let v = func.values.push(ValueData {
                ty: ty.clone(),
                def: Def::Param(block, i as u32),
            });
            func.blocks[block].params.push(v);
        }
        return Ok(());
    }
    if have != tys.len() {
        return Err(MirParseError {
            line,
            message: format!("block b{} takes {have} params but this edge supplies {}", block.index(), tys.len()),
        });
    }
    Ok(())
}

fn parse_term(module: &mut Module, ctx: &mut FnCtx, names: &Names, c: &mut Cursor, op: &str) -> Result<Terminator, MirParseError> {
    match op {
        "br" => {
            let (dest, args) = parse_branch_target(module, ctx, c)?;
            Ok(Terminator::Br { dest, args })
        }
        "brif" => {
            let cond = need_val_operand(module, ctx, c, "brif condition")?;
            let (then_block, then_args) = parse_branch_target(module, ctx, c)?;
            let (else_block, else_args) = parse_branch_target(module, ctx, c)?;
            Ok(Terminator::CondBr {
                cond,
                then_block,
                else_block,
                then_args,
                else_args,
            })
        }
        "br_on_cast" | "br_on_cast.null" | "br_on_cast_fail" | "br_on_cast_fail.null" => {
            let on_success = op == "br_on_cast" || op == "br_on_cast.null";
            let nullable = op.ends_with(".null");
            let val = need_val_operand(module, ctx, c, "br_on_cast operand")?;
            let heap = parse_gc_heap(c)?;
            let refined = Ty::WasmGcRef { heap: heap.clone(), nullable };
            let (target, target_args) = parse_branch_target_refined(module, ctx, c, &refined)?;
            let (fallthrough, fallthrough_args) = parse_branch_target(module, ctx, c)?;
            Ok(Terminator::BrOnCast {
                val,
                heap,
                nullable,
                on_success,
                target,
                target_args,
                fallthrough,
                fallthrough_args,
            })
        }
        "switch" => {
            let scrutinee = need_val_operand(module, ctx, c, "switch scrutinee")?;
            c.expect_punct('[')?;
            let mut cases: Vec<(i128, Block)> = Vec::new();
            loop {
                if c.eat_punct(']') {
                    break;
                }
                let word = c.word()?;
                let value = parse_i128_lit(&word).ok_or_else(|| c.err(format!("bad switch case `{word}`")))?;
                c.expect_punct(':')?;
                let word = c.word()?;
                let label = parse_label(&word).ok_or_else(|| c.err(format!("expected a block label, found `{word}`")))?;
                let block = block_ref(module, ctx, label, &[], c.line)?;
                cases.push((value, block));
                if !c.eat_punct(',') {
                    c.expect_punct(']')?;
                    break;
                }
            }
            c.expect_word("default")?;
            let word = c.word()?;
            let label = parse_label(&word).ok_or_else(|| c.err(format!("expected a block label, found `{word}`")))?;
            let default = block_ref(module, ctx, label, &[], c.line)?;
            Ok(Terminator::Switch { scrutinee, cases, default })
        }
        "ret" => {
            let ret = module.funcs[ctx.func].sig.ret.clone();
            // `display` spells the empty return `ret void`; accept both
            // that and the bare `ret` the bridge emits.
            if c.done() || (ret.is_void() && c.eat_word("void")) {
                if !ret.is_void() {
                    return Err(c.err("missing return value"));
                }
                Ok(Terminator::Return { val: None })
            } else {
                if ret.is_void() {
                    return Err(c.err("void function cannot return a value"));
                }
                let raw = parse_operand(module, ctx, c)?;
                let val = materialize(module, ctx, raw, Some(&ret), c.line)?;
                Ok(Terminator::Return { val: Some(val) })
            }
        }
        "resume" => {
            let exn = need_val_operand(module, ctx, c, "resume exception")?;
            c.expect_punct(',')?;
            let sel = need_val_operand(module, ctx, c, "resume selector")?;
            expect_done(c)?;
            Ok(Terminator::Resume { exn, sel })
        }
        "invoke" | "invoke.ext" | "invoke.ind" => {
            let callee = match op {
                "invoke" => {
                    let word = c.word()?;
                    let name = symbol(&word).ok_or_else(|| c.err(format!("expected @name, found `{word}`")))?;
                    let f = *names.funcs.get(name).ok_or_else(|| c.err(format!("invoke of unknown function @{name} (missing .func)")))?;
                    InvokeCallee::Func(f)
                }
                "invoke.ext" => {
                    let word = c.word()?;
                    let name = symbol(&word).ok_or_else(|| c.err(format!("expected @name, found `{word}`")))?;
                    let e = *names
                        .externs
                        .get(name)
                        .ok_or_else(|| c.err(format!("invoke of unknown extern @{name} (missing .extern)")))?;
                    InvokeCallee::Extern(e)
                }
                _ => InvokeCallee::Indirect(need_val_operand(module, ctx, c, "invoke.ind callee")?),
            };
            let sig = parse_sig(c)?;
            // The `to` keyword follows the argument list directly when
            // the call takes no arguments; a comma only introduces args.
            let args = if c.peek_word() == Some("to") {
                Default::default()
            } else {
                if !c.done() {
                    c.expect_punct(',')?;
                }
                parse_call_args(module, ctx, c)?
            };
            c.expect_word("to")?;
            let (normal, _normal_args) = parse_branch_target(module, ctx, c)?;
            // The normal edge carries the call's results as the first
            // block params; reserve them now so the label line (or a
            // later branch) sees the arity.
            let result_tys: Vec<Ty> = if sig.ret.is_void() { Vec::new() } else { vec![sig.ret.clone()] };
            reserve_edge_params(module, ctx, normal, &result_tys, c.line)?;
            c.expect_word("unwind")?;
            let word = c.word()?;
            let label = parse_label(&word).ok_or_else(|| c.err(format!("expected a block label after unwind, found `{word}`")))?;
            // Landing pads are shared by several invokes; their payload
            // params are declared on the label line (types are
            // target-dependent), so this edge neither supplies nor
            // re-checks arguments.
            let unwind = match ctx.blocks.get(&label) {
                Some(&b) => b,
                None => {
                    let b = module.funcs[ctx.func].push_block(vec![Ty::Void, Ty::Void]);
                    ctx.blocks.insert(label, b);
                    ctx.block_line.insert(b, c.line);
                    b
                }
            };
            reserve_edge_params(module, ctx, unwind, &[Ty::Void, Ty::Void], c.line)?;
            expect_done(c)?;
            Ok(Terminator::Invoke {
                callee,
                args,
                sig,
                normal,
                normal_args: Default::default(),
                unwind,
            })
        }
        "unreachable" => Ok(Terminator::Unreachable),
        _ => unreachable!("terminator op checked by caller"),
    }
}

fn parse_call_args(module: &mut Module, ctx: &mut FnCtx, c: &mut Cursor) -> Result<SmallVec<[Value; 4]>, MirParseError> {
    let mut args = SmallVec::new();
    while !c.done() {
        let arg_ty = parse_ty(c)?;
        let raw = parse_operand(module, ctx, c)?;
        args.push(materialize(module, ctx, raw, Some(&arg_ty), c.line)?);
        if !c.eat_punct(',') {
            break;
        }
    }
    Ok(args)
}

/// `["a", "b"]`: a bracketed list of quoted strings (clobbers, labels).
fn parse_string_list(c: &mut Cursor) -> Result<Vec<String>, MirParseError> {
    c.expect_punct('[')?;
    let mut items = Vec::new();
    loop {
        if c.eat_punct(']') {
            break;
        }
        items.push(c.string()?);
        if c.eat_punct(',') {
            continue;
        }
        c.expect_punct(']')?;
        break;
    }
    Ok(items)
}

/// Parses one `wasm.gc.*` instruction (operands space-separated,
/// matching the display format; bracket lists keep commas).
fn parse_gc_inst(module: &mut Module, ctx: &mut FnCtx, result: Option<(u32, Ty)>, op: &str, cur: Block, c: &mut Cursor, line: u32) -> Result<(), MirParseError> {
    fn field_index(c: &mut Cursor) -> Result<u32, MirParseError> {
        let w = c.word()?;
        let n = parse_u64_lit(&w).ok_or_else(|| c.err(format!("bad GC field index `{w}`")))?;
        u32::try_from(n).map_err(|_| c.err(format!("GC field index `{w}` out of range")))
    }
    fn gc_id(c: &mut Cursor) -> Result<u32, MirParseError> {
        match c.peek_word() {
            Some(w) if w.starts_with('@') => {
                let w = c.word()?;
                w[1..].parse::<u32>().map_err(|_| c.err(format!("bad GC type id `{w}`")))
            }
            _ => Ok(0),
        }
    }
    fn func_word(c: &mut Cursor) -> Result<Func, MirParseError> {
        let w = c.word()?;
        let idx: usize = w.strip_prefix('f').and_then(|d| d.parse().ok()).ok_or_else(|| c.err(format!("bad function name `{w}`")))?;
        Ok(Func::from_usize(idx))
    }
    fn val_list(module: &mut Module, ctx: &mut FnCtx, c: &mut Cursor, what: &str) -> Result<Vec<Value>, MirParseError> {
        c.expect_punct('[')?;
        let mut args = Vec::new();
        loop {
            if c.eat_punct(']') {
                break;
            }
            args.push(need_val_operand(module, ctx, c, what)?);
            if !c.eat_punct(',') {
                c.expect_punct(']')?;
                break;
            }
        }
        Ok(args)
    }
    match op {
        "wasm.gc.struct.new" => {
            let (n, ty) = need_result(result, op, line)?;
            let sty = parse_ty(c)?;
            let args = val_list(module, ctx, c, "struct.new argument")?;
            emit_value(module, ctx, cur, InstKind::WasmGcStructNew { ty: sty, args: args.into_iter().collect() }, n, ty, line)?;
        }
        "wasm.gc.struct.new_default" => {
            let (n, ty) = need_result(result, op, line)?;
            let sty = parse_ty(c)?;
            emit_value(module, ctx, cur, InstKind::WasmGcStructNewDefault { ty: sty }, n, ty, line)?;
        }
        "wasm.gc.struct.get" | "wasm.gc.struct.get_s" | "wasm.gc.struct.get_u" => {
            let (n, ty) = need_result(result, op, line)?;
            let obj = need_val_operand(module, ctx, c, "struct.get object")?;
            let field = field_index(c)?;
            let kind = match op {
                "wasm.gc.struct.get_s" => InstKind::WasmGcStructGetS { obj, field },
                "wasm.gc.struct.get_u" => InstKind::WasmGcStructGetU { obj, field },
                _ => InstKind::WasmGcStructGet { obj, field },
            };
            emit_value(module, ctx, cur, kind, n, ty, line)?;
        }
        "wasm.gc.struct.set" => {
            no_result(&result, op, line)?;
            let obj = need_val_operand(module, ctx, c, "struct.set object")?;
            let field = field_index(c)?;
            let val = need_val_operand(module, ctx, c, "struct.set value")?;
            push_inst(module, ctx, cur, InstKind::WasmGcStructSet { obj, field, val }, None);
        }
        "wasm.gc.array.new" => {
            let (n, ty) = need_result(result, op, line)?;
            let id = gc_id(c)?;
            let elem = parse_ty(c)?;
            let init = need_val_operand(module, ctx, c, "array.new init")?;
            let len = need_val_operand(module, ctx, c, "array.new len")?;
            emit_value(module, ctx, cur, InstKind::WasmGcArrayNew { id, elem, init, len }, n, ty, line)?;
        }
        "wasm.gc.array.new_default" => {
            let (n, ty) = need_result(result, op, line)?;
            let id = gc_id(c)?;
            let elem = parse_ty(c)?;
            let len = need_val_operand(module, ctx, c, "array.new_default len")?;
            emit_value(module, ctx, cur, InstKind::WasmGcArrayNewDefault { id, elem, len }, n, ty, line)?;
        }
        "wasm.gc.array.new_fixed" => {
            let (n, ty) = need_result(result, op, line)?;
            let id = gc_id(c)?;
            let elem = parse_ty(c)?;
            let args = val_list(module, ctx, c, "array.new_fixed element")?;
            emit_value(module, ctx, cur, InstKind::WasmGcArrayNewFixed { id, elem, args: args.into_iter().collect() }, n, ty, line)?;
        }
        "wasm.gc.array.len" => {
            let (n, ty) = need_result(result, op, line)?;
            let arr = need_val_operand(module, ctx, c, "array.len array")?;
            emit_value(module, ctx, cur, InstKind::WasmGcArrayLen { arr }, n, ty, line)?;
        }
        "wasm.gc.array.get" | "wasm.gc.array.get_s" | "wasm.gc.array.get_u" => {
            let (n, ty) = need_result(result, op, line)?;
            let arr = need_val_operand(module, ctx, c, "array.get array")?;
            let idx = need_val_operand(module, ctx, c, "array.get index")?;
            let kind = match op {
                "wasm.gc.array.get_s" => InstKind::WasmGcArrayGetS { arr, idx },
                "wasm.gc.array.get_u" => InstKind::WasmGcArrayGetU { arr, idx },
                _ => InstKind::WasmGcArrayGet { arr, idx },
            };
            emit_value(module, ctx, cur, kind, n, ty, line)?;
        }
        "wasm.gc.array.set" => {
            no_result(&result, op, line)?;
            let arr = need_val_operand(module, ctx, c, "array.set array")?;
            let idx = need_val_operand(module, ctx, c, "array.set index")?;
            let val = need_val_operand(module, ctx, c, "array.set value")?;
            push_inst(module, ctx, cur, InstKind::WasmGcArraySet { arr, idx, val }, None);
        }
        "wasm.gc.array.fill" => {
            no_result(&result, op, line)?;
            let arr = need_val_operand(module, ctx, c, "array.fill array")?;
            let off = need_val_operand(module, ctx, c, "array.fill offset")?;
            let val = need_val_operand(module, ctx, c, "array.fill value")?;
            let len = need_val_operand(module, ctx, c, "array.fill len")?;
            push_inst(module, ctx, cur, InstKind::WasmGcArrayFill { arr, off, val, len }, None);
        }
        "wasm.gc.array.copy" => {
            no_result(&result, op, line)?;
            let dst = need_val_operand(module, ctx, c, "array.copy dst")?;
            let dst_off = need_val_operand(module, ctx, c, "array.copy dst offset")?;
            let src = need_val_operand(module, ctx, c, "array.copy src")?;
            let src_off = need_val_operand(module, ctx, c, "array.copy src offset")?;
            let len = need_val_operand(module, ctx, c, "array.copy len")?;
            push_inst(module, ctx, cur, InstKind::WasmGcArrayCopy { dst, dst_off, src, src_off, len }, None);
        }
        "wasm.gc.array.init_data" => {
            no_result(&result, op, line)?;
            let arr = need_val_operand(module, ctx, c, "array.init_data array")?;
            let off = need_val_operand(module, ctx, c, "array.init_data offset")?;
            let src_off = need_val_operand(module, ctx, c, "array.init_data src offset")?;
            let len = need_val_operand(module, ctx, c, "array.init_data len")?;
            c.expect_punct('[')?;
            let mut data = Vec::new();
            loop {
                if c.eat_punct(']') {
                    break;
                }
                let w = c.word()?;
                let b = parse_u64_lit(&w).filter(|n| *n <= 255).ok_or_else(|| c.err(format!("bad init_data byte `{w}`")))?;
                data.push(b as u8);
                if !c.eat_punct(',') {
                    c.expect_punct(']')?;
                    break;
                }
            }
            push_inst(module, ctx, cur, InstKind::WasmGcArrayInitData { arr, off, src_off, len, data }, None);
        }
        "wasm.gc.array.init_elem" => {
            no_result(&result, op, line)?;
            let arr = need_val_operand(module, ctx, c, "array.init_elem array")?;
            let off = need_val_operand(module, ctx, c, "array.init_elem offset")?;
            let src_off = need_val_operand(module, ctx, c, "array.init_elem src offset")?;
            let len = need_val_operand(module, ctx, c, "array.init_elem len")?;
            c.expect_punct('[')?;
            let mut elems = Vec::new();
            loop {
                if c.eat_punct(']') {
                    break;
                }
                elems.push(func_word(c)?);
                if !c.eat_punct(',') {
                    c.expect_punct(']')?;
                    break;
                }
            }
            push_inst(module, ctx, cur, InstKind::WasmGcArrayInitElem { arr, off, src_off, len, elems }, None);
        }
        "wasm.gc.ref.null" => {
            let (n, ty) = need_result(result, op, line)?;
            let heap = parse_gc_heap(c)?;
            emit_value(module, ctx, cur, InstKind::WasmGcRefNull { heap }, n, ty, line)?;
        }
        "wasm.gc.ref.is_null" => {
            let (n, ty) = need_result(result, op, line)?;
            let val = need_val_operand(module, ctx, c, "ref.is_null operand")?;
            emit_value(module, ctx, cur, InstKind::WasmGcRefIsNull { val }, n, ty, line)?;
        }
        "wasm.gc.ref.test" | "wasm.gc.ref.test.null" => {
            let (n, ty) = need_result(result, op, line)?;
            let nullable = op.ends_with(".null");
            let val = need_val_operand(module, ctx, c, "ref.test operand")?;
            let heap = parse_gc_heap(c)?;
            emit_value(module, ctx, cur, InstKind::WasmGcRefTest { val, heap, nullable }, n, ty, line)?;
        }
        "wasm.gc.ref.cast" | "wasm.gc.ref.cast.null" => {
            let (n, ty) = need_result(result, op, line)?;
            let nullable = op.ends_with(".null");
            let val = need_val_operand(module, ctx, c, "ref.cast operand")?;
            let heap = parse_gc_heap(c)?;
            emit_value(module, ctx, cur, InstKind::WasmGcRefCast { val, heap, nullable }, n, ty, line)?;
        }
        "wasm.gc.ref.func" => {
            let (n, ty) = need_result(result, op, line)?;
            let func = func_word(c)?;
            emit_value(module, ctx, cur, InstKind::WasmGcRefFunc { func }, n, ty, line)?;
        }
        "wasm.gc.ref.i31" => {
            let (n, ty) = need_result(result, op, line)?;
            let val = need_val_operand(module, ctx, c, "ref.i31 operand")?;
            emit_value(module, ctx, cur, InstKind::WasmGcRefI31 { val }, n, ty, line)?;
        }
        "wasm.gc.i31.get_s" | "wasm.gc.i31.get_u" => {
            let (n, ty) = need_result(result, op, line)?;
            let val = need_val_operand(module, ctx, c, "i31.get operand")?;
            let kind = if op == "wasm.gc.i31.get_s" { InstKind::WasmGcI31GetS { val } } else { InstKind::WasmGcI31GetU { val } };
            emit_value(module, ctx, cur, kind, n, ty, line)?;
        }
        "wasm.gc.any.convert_extern" => {
            let (n, ty) = need_result(result, op, line)?;
            let val = need_val_operand(module, ctx, c, "any.convert_extern operand")?;
            emit_value(module, ctx, cur, InstKind::WasmGcAnyConvertExtern { val }, n, ty, line)?;
        }
        "wasm.gc.extern.convert_any" => {
            let (n, ty) = need_result(result, op, line)?;
            let val = need_val_operand(module, ctx, c, "extern.convert_any operand")?;
            emit_value(module, ctx, cur, InstKind::WasmGcExternConvertAny { val }, n, ty, line)?;
        }
        _ => return Err(c.err(format!("unknown GC instruction `{op}`"))),
    }
    Ok(())
}

fn parse_inst(module: &mut Module, ctx: &mut FnCtx, names: &Names, c: &mut Cursor) -> Result<(), MirParseError> {
    let line = c.line;
    let result = parse_result_annotation(c)?;
    let op = c.word()?;
    let cur = ctx.cur.expect("functions always start inside the entry block");

    ctx.last_inst_line = Some(line);

    if matches!(
        op.as_str(),
        "br" | "brif" | "br_on_cast" | "br_on_cast.null" | "br_on_cast_fail" | "br_on_cast_fail.null" | "switch" | "ret" | "unreachable" | "resume" | "invoke" | "invoke.ext" | "invoke.ind"
    ) {
        no_result(&result, &op, line)?;
        let term = parse_term(module, ctx, names, c, &op)?;
        let func = &mut module.funcs[ctx.func];
        if func.blocks[cur].term.is_some() {
            return Err(c.err("block already has a terminator"));
        }
        func.blocks[cur].term = Some(term);
        expect_done(c)?;
        return Ok(());
    }
    if module.funcs[ctx.func].blocks[cur].term.is_some() {
        return Err(c.err("instruction after the block terminator"));
    }

    if let Some(mk) = binop_op(&op) {
        let (n, ty) = need_result(result, &op, line)?;
        let a = parse_operand(module, ctx, c)?;
        c.expect_punct(',')?;
        let b = parse_operand(module, ctx, c)?;
        let av = materialize(module, ctx, a, Some(&ty), line)?;
        let bv = materialize(module, ctx, b, Some(&ty), line)?;
        emit_value(module, ctx, cur, mk(av, bv), n, ty, line)?;
        expect_done(c)?;
        return Ok(());
    }
    if let Some(mk) = unary_op(&op) {
        let (n, ty) = need_result(result, &op, line)?;
        let raw = parse_operand(module, ctx, c)?;
        let v = materialize(module, ctx, raw, Some(&ty), line)?;
        emit_value(module, ctx, cur, mk(v), n, ty, line)?;
        expect_done(c)?;
        return Ok(());
    }
    if let Some(rest) = op.strip_prefix("icmp.") {
        let pred = icmp_pred(rest).ok_or_else(|| c.err(format!("unknown icmp predicate `{rest}`")))?;
        let (n, ty) = need_result(result, &op, line)?;
        let a = parse_operand(module, ctx, c)?;
        c.expect_punct(',')?;
        let b = parse_operand(module, ctx, c)?;
        let exp_a = raw_val_ty(module, ctx, &b);
        let exp_b = raw_val_ty(module, ctx, &a);
        let av = materialize(module, ctx, a, exp_a.as_ref(), line)?;
        let bv = materialize(module, ctx, b, exp_b.as_ref(), line)?;
        emit_value(module, ctx, cur, InstKind::Icmp { pred, lhs: av, rhs: bv }, n, ty, line)?;
        expect_done(c)?;
        return Ok(());
    }
    if let Some(rest) = op.strip_prefix("fcmp.") {
        let pred = fcmp_pred(rest).ok_or_else(|| c.err(format!("unknown fcmp predicate `{rest}`")))?;
        let (n, ty) = need_result(result, &op, line)?;
        let a = parse_operand(module, ctx, c)?;
        c.expect_punct(',')?;
        let b = parse_operand(module, ctx, c)?;
        let exp_a = raw_val_ty(module, ctx, &b);
        let exp_b = raw_val_ty(module, ctx, &a);
        let av = materialize(module, ctx, a, exp_a.as_ref(), line)?;
        let bv = materialize(module, ctx, b, exp_b.as_ref(), line)?;
        emit_value(module, ctx, cur, InstKind::Fcmp { pred, lhs: av, rhs: bv }, n, ty, line)?;
        expect_done(c)?;
        return Ok(());
    }
    if let Some(rest) = op.strip_prefix("sssea.") {
        let sop = crate::ir::SsseaOp::from_name(rest).ok_or_else(|| c.err(format!("unknown sssea operation `{rest}`")))?;
        let (n, ty) = need_result(result, &op, line)?;
        let lhs = need_val_operand(module, ctx, c, "sssea lhs")?;
        let (rhs, imm) = match sop {
            crate::ir::SsseaOp::Abs => (None, 0),
            crate::ir::SsseaOp::Sign => {
                c.expect_punct(',')?;
                (Some(need_val_operand(module, ctx, c, "sssea rhs")?), 0)
            }
            crate::ir::SsseaOp::AlignR => {
                c.expect_punct(',')?;
                let rhs = need_val_operand(module, ctx, c, "sssea rhs")?;
                c.expect_punct(',')?;
                let word = c.word()?;
                let imm = parse_u64_lit(&word).ok_or_else(|| c.err(format!("bad sssea alignr count `{word}`")))?;
                let imm = u32::try_from(imm).map_err(|_| c.err(format!("sssea alignr count `{word}` out of range")))?;
                (Some(rhs), imm)
            }
            _ => {
                c.expect_punct(',')?;
                (Some(need_val_operand(module, ctx, c, "sssea rhs")?), 0)
            }
        };
        emit_value(module, ctx, cur, InstKind::Sssea { op: sop, lhs, rhs, imm }, n, ty, line)?;
        expect_done(c)?;
        return Ok(());
    }
    if let Some(rest) = op.strip_prefix("packed.") {
        let pop = crate::ir::PackedIntOp::from_name(rest).ok_or_else(|| c.err(format!("unknown packed operation `{rest}`")))?;
        let (n, ty) = need_result(result, &op, line)?;
        let lhs = need_val_operand(module, ctx, c, "packed lhs")?;
        let parse_imm = |c: &mut Cursor| -> Result<u32, MirParseError> {
            let word = c.word()?;
            let imm = parse_u64_lit(&word).ok_or_else(|| c.err(format!("bad packed immediate `{word}`")))?;
            u32::try_from(imm).map_err(|_| c.err(format!("packed immediate `{word}` out of range")))
        };
        let (rhs, imm) = match pop {
            crate::ir::PackedIntOp::ByteShift { .. } => {
                c.expect_punct(',')?;
                (None, parse_imm(c)?)
            }
            crate::ir::PackedIntOp::Shuf { .. } => {
                c.expect_punct(',')?;
                (None, parse_imm(c)?)
            }
            _ => {
                c.expect_punct(',')?;
                (Some(need_val_operand(module, ctx, c, "packed rhs")?), 0)
            }
        };
        emit_value(module, ctx, cur, InstKind::PackedInt { op: pop, lhs, rhs, imm }, n, ty, line)?;
        expect_done(c)?;
        return Ok(());
    }
    if let Some(rest) = op.strip_prefix("sse41.") {
        let sop = crate::ir::Sse41Op::from_name(rest).ok_or_else(|| c.err(format!("unknown sse41 operation `{rest}`")))?;
        let (n, ty) = need_result(result, &op, line)?;
        let lhs = need_val_operand(module, ctx, c, "sse41 lhs")?;
        let parse_imm = |c: &mut Cursor| -> Result<u32, MirParseError> {
            let word = c.word()?;
            let imm = parse_u64_lit(&word).ok_or_else(|| c.err(format!("bad sse41 immediate `{word}`")))?;
            u32::try_from(imm).map_err(|_| c.err(format!("sse41 immediate `{word}` out of range")))
        };
        let (rhs, aux, imm) = if sop.takes_aux() {
            c.expect_punct(',')?;
            let rhs = need_val_operand(module, ctx, c, "sse41 rhs")?;
            c.expect_punct(',')?;
            let aux = need_val_operand(module, ctx, c, "sse41 aux")?;
            let imm = if sop.takes_imm() {
                c.expect_punct(',')?;
                parse_imm(c)?
            } else {
                0
            };
            (Some(rhs), Some(aux), imm)
        } else if sop.takes_rhs() {
            c.expect_punct(',')?;
            let rhs = need_val_operand(module, ctx, c, "sse41 rhs")?;
            let imm = if sop.takes_imm() {
                c.expect_punct(',')?;
                parse_imm(c)?
            } else {
                0
            };
            (Some(rhs), None, imm)
        } else if sop.takes_imm() {
            c.expect_punct(',')?;
            (None, None, parse_imm(c)?)
        } else {
            (None, None, 0)
        };
        emit_value(module, ctx, cur, InstKind::Sse41 { op: sop, lhs, rhs, aux, imm }, n, ty, line)?;
        expect_done(c)?;
        return Ok(());
    }
    if let Some(mk) = cast_op(&op) {
        let (n, ty) = need_result(result, &op, line)?;
        let v = need_val_operand(module, ctx, c, "cast operand")?;
        emit_value(module, ctx, cur, mk(v), n, ty, line)?;
        expect_done(c)?;
        return Ok(());
    }
    if op.starts_with("wasm.gc.") {
        parse_gc_inst(module, ctx, result, &op, cur, c, line)?;
        expect_done(c)?;
        return Ok(());
    }

    match op.as_str() {
        "inline.asm" => {
            let template = c.string()?;
            c.expect_word("out")?;
            c.expect_punct('=')?;
            let word = c.word()?;
            let outputs = parse_u64_lit(&word).ok_or_else(|| c.err(format!("bad inline.asm output count `{word}`")))?;
            let outputs = u32::try_from(outputs).map_err(|_| c.err(format!("inline.asm output count `{word}` out of range")))?;
            c.expect_word("ops")?;
            c.expect_punct('=')?;
            c.expect_punct('[')?;
            let mut operands = Vec::new();
            loop {
                if c.eat_punct(']') {
                    break;
                }
                let constraint = c.string()?;
                let ty = parse_ty(c)?;
                let raw = parse_operand(module, ctx, c)?;
                let value = materialize(module, ctx, raw, Some(&ty), line)?;
                let mut tie = None;
                let mut name = None;
                loop {
                    if c.eat_word("tie") {
                        c.expect_punct('=')?;
                        let word = c.word()?;
                        let n = parse_u64_lit(&word).ok_or_else(|| c.err(format!("bad inline.asm tie index `{word}`")))?;
                        tie = Some(u32::try_from(n).map_err(|_| c.err(format!("inline.asm tie index `{word}` out of range")))?);
                    } else if c.eat_word("name") {
                        c.expect_punct('=')?;
                        name = Some(c.string()?);
                    } else {
                        break;
                    }
                }
                operands.push(AsmOperand { value, constraint, ty, tie, name });
                if c.eat_punct(',') {
                    continue;
                }
                c.expect_punct(']')?;
                break;
            }
            c.expect_word("clobbers")?;
            c.expect_punct('=')?;
            let clobbers = parse_string_list(c)?;
            c.expect_word("labels")?;
            c.expect_punct('=')?;
            let labels = parse_string_list(c)?;
            let mut is_volatile = false;
            let mut is_basic = false;
            loop {
                if c.eat_word("volatile") {
                    is_volatile = true;
                } else if c.eat_word("basic") {
                    is_basic = true;
                } else {
                    break;
                }
            }
            if outputs as usize > operands.len() {
                return Err(c.err(format!("inline.asm declares {outputs} outputs but has only {} operands", operands.len())));
            }
            let block = AsmBlock {
                template,
                operands,
                outputs,
                clobbers,
                labels,
                is_volatile,
                is_basic,
            };
            let kind = InstKind::InlineAsm { block: Box::new(block) };
            if let Some((n, ty)) = result {
                emit_value(module, ctx, cur, kind, n, ty, line)?;
            } else {
                push_inst(module, ctx, cur, kind, None);
            }
        }
        "select" => {
            let (n, ty) = need_result(result, &op, line)?;
            let cond = need_val_operand(module, ctx, c, "select condition")?;
            c.expect_punct(',')?;
            let a = parse_operand(module, ctx, c)?;
            c.expect_punct(',')?;
            let b = parse_operand(module, ctx, c)?;
            let av = materialize(module, ctx, a, Some(&ty), line)?;
            let bv = materialize(module, ctx, b, Some(&ty), line)?;
            emit_value(module, ctx, cur, InstKind::Select { cond, then_val: av, else_val: bv }, n, ty, line)?;
        }
        "alloca" => {
            let (n, ty) = need_result(result, &op, line)?;
            let pointee = parse_ty(c)?;
            let count = if c.eat_word("x") {
                c.expect_punct('<')?;
                let word = c.word()?;
                let count = parse_u64_lit(&word).ok_or_else(|| c.err(format!("bad alloca count `{word}`")))?;
                c.expect_punct('>')?;
                count
            } else {
                1
            };
            emit_value(module, ctx, cur, InstKind::Alloca { pointee, count }, n, ty, line)?;
        }
        "alloca.dyn" => {
            let (n, ty) = need_result(result, &op, line)?;
            let size = need_val_operand(module, ctx, c, "alloca.dyn size")?;
            emit_value(module, ctx, cur, InstKind::DynamicAlloca { size }, n, ty, line)?;
        }
        "load" => {
            let (n, ty) = need_result(result, &op, line)?;
            let mut flags = MemFlags::plain();
            if c.eat_word("volatile") {
                flags.volatile = true;
            }
            let addr = need_val_operand(module, ctx, c, "load address")?;
            emit_value(module, ctx, cur, InstKind::Load { addr, flags }, n, ty, line)?;
        }
        "store" => {
            no_result(&result, &op, line)?;
            let mut flags = MemFlags::plain();
            if c.eat_word("volatile") {
                flags.volatile = true;
            }
            let addr = need_val_operand(module, ctx, c, "store address")?;
            c.expect_punct(',')?;
            let expected = pointee_ty(module, ctx, addr);
            let raw = parse_operand(module, ctx, c)?;
            let val = materialize(module, ctx, raw, expected.as_ref(), line)?;
            push_inst(module, ctx, cur, InstKind::Store { addr, val, flags }, None);
        }
        "gep" => {
            let (n, ty) = need_result(result, &op, line)?;
            let base = need_val_operand(module, ctx, c, "gep base")?;
            let mut indices: Vec<GepIndex> = Vec::new();
            while !c.done() {
                c.eat_punct(',');
                if c.eat_word("field") {
                    let word = c.word()?;
                    let index = parse_u64_lit(&word).ok_or_else(|| c.err(format!("bad field index `{word}`")))?;
                    let index = u32::try_from(index).map_err(|_| c.err(format!("field index `{word}` out of range")))?;
                    indices.push(GepIndex::Field(index));
                } else if c.eat_word("index") {
                    let v = need_val_operand(module, ctx, c, "gep index")?;
                    indices.push(GepIndex::Index(v));
                } else {
                    let word = c.word()?;
                    let index = parse_u64_lit(&word).ok_or_else(|| c.err(format!("bad GEP step `{word}`")))?;
                    indices.push(GepIndex::ConstIndex(index));
                }
            }
            if indices.is_empty() {
                return Err(c.err("gep needs at least one step"));
            }
            emit_value(module, ctx, cur, InstKind::GetElementPtr { base, indices: indices.into() }, n, ty, line)?;
        }
        "extract" => {
            let (n, ty) = need_result(result, &op, line)?;
            let agg = need_val_operand(module, ctx, c, "extract aggregate")?;
            c.expect_punct(',')?;
            let word = c.word()?;
            let index = parse_u64_lit(&word).ok_or_else(|| c.err(format!("bad extract index `{word}`")))?;
            let index = u32::try_from(index).map_err(|_| c.err(format!("extract index `{word}` out of range")))?;
            emit_value(module, ctx, cur, InstKind::ExtractValue { agg, index }, n, ty, line)?;
        }
        "insert" => {
            let (n, ty) = need_result(result, &op, line)?;
            let agg = need_val_operand(module, ctx, c, "insert aggregate")?;
            c.expect_punct(',')?;
            let raw = parse_operand(module, ctx, c)?;
            c.expect_punct(',')?;
            let word = c.word()?;
            let index = parse_u64_lit(&word).ok_or_else(|| c.err(format!("bad insert index `{word}`")))?;
            let index = u32::try_from(index).map_err(|_| c.err(format!("insert index `{word}` out of range")))?;
            let expected = elem_ty_of(module, ctx, agg, index);
            let elem = materialize(module, ctx, raw, expected.as_ref(), line)?;
            emit_value(module, ctx, cur, InstKind::InsertValue { agg, elem, index }, n, ty, line)?;
        }
        "splat" => {
            let (n, ty) = need_result(result, &op, line)?;
            let raw = parse_operand(module, ctx, c)?;
            let expected = ty.as_vector().map(|(elem, _)| elem.clone());
            let v = materialize(module, ctx, raw, expected.as_ref(), line)?;
            emit_value(module, ctx, cur, InstKind::Splat(v), n, ty, line)?;
        }
        "extractlane" => {
            let (n, ty) = need_result(result, &op, line)?;
            let vec = need_val_operand(module, ctx, c, "extractlane vector")?;
            c.expect_punct(',')?;
            let word = c.word()?;
            let lane = parse_u64_lit(&word).ok_or_else(|| c.err(format!("bad extractlane index `{word}`")))?;
            let lane = u8::try_from(lane).map_err(|_| c.err(format!("extractlane index `{word}` out of range")))?;
            emit_value(module, ctx, cur, InstKind::ExtractLane { vec, lane }, n, ty, line)?;
        }
        "shufflevector" => {
            let (n, ty) = need_result(result, &op, line)?;
            let lhs = need_val_operand(module, ctx, c, "shufflevector lhs")?;
            c.expect_punct(',')?;
            let rhs = need_val_operand(module, ctx, c, "shufflevector rhs")?;
            c.expect_punct('[')?;
            let mut lanes = SmallVec::new();
            loop {
                let word = c.word()?;
                let lane = parse_u64_lit(&word).ok_or_else(|| c.err(format!("bad shufflevector lane `{word}`")))?;
                let lane = u8::try_from(lane).map_err(|_| c.err(format!("shufflevector lane `{word}` out of range")))?;
                lanes.push(lane);
                if c.eat_punct(',') {
                    continue;
                }
                c.expect_punct(']')?;
                break;
            }
            emit_value(module, ctx, cur, InstKind::ShuffleVector { lhs, rhs, lanes }, n, ty, line)?;
        }
        "sampleimage" => {
            let (n, ty) = need_result(result, &op, line)?;
            let image = need_val_operand(module, ctx, c, "sampleimage image")?;
            c.expect_punct(',')?;
            let coord = need_val_operand(module, ctx, c, "sampleimage coordinate")?;
            emit_value(module, ctx, cur, InstKind::SampleImage { image, coord }, n, ty, line)?;
        }
        "min" | "max" => {
            let (n, ty) = need_result(result, &op, line)?;
            let a = need_val_operand(module, ctx, c, "min/max lhs")?;
            c.expect_punct(',')?;
            let b = need_val_operand(module, ctx, c, "min/max rhs")?;
            let kind = if op == "min" { InstKind::Min { a, b } } else { InstKind::Max { a, b } };
            emit_value(module, ctx, cur, kind, n, ty, line)?;
        }
        "memcpy" => {
            no_result(&result, &op, line)?;
            let dst = need_val_operand(module, ctx, c, "memcpy destination")?;
            c.expect_punct(',')?;
            let src = need_val_operand(module, ctx, c, "memcpy source")?;
            c.expect_punct(',')?;
            c.expect_word("len")?;
            c.expect_punct('=')?;
            let word = c.word()?;
            let len = parse_u64_lit(&word).ok_or_else(|| c.err(format!("bad memcpy length `{word}`")))?;
            push_inst(module, ctx, cur, InstKind::Memcpy { dst, src, len }, None);
        }
        "memset" => {
            no_result(&result, &op, line)?;
            let dst = need_val_operand(module, ctx, c, "memset destination")?;
            c.expect_punct(',')?;
            c.expect_word("byte")?;
            c.expect_punct('=')?;
            let word = c.word()?;
            let byte = parse_u64_lit(&word).ok_or_else(|| c.err(format!("bad memset byte `{word}`")))?;
            if byte > 0xff {
                return Err(c.err(format!("memset byte `{word}` out of range")));
            }
            c.expect_punct(',')?;
            c.expect_word("len")?;
            c.expect_punct('=')?;
            let word = c.word()?;
            let len = parse_u64_lit(&word).ok_or_else(|| c.err(format!("bad memset length `{word}`")))?;
            push_inst(module, ctx, cur, InstKind::Memset { dst, byte: byte as u8, len }, None);
        }
        "vastart" => {
            no_result(&result, &op, line)?;
            let ap = need_val_operand(module, ctx, c, "va_start list")?;
            push_inst(module, ctx, cur, InstKind::VaStart { ap }, None);
        }
        "vaarg" => {
            let (n, ty) = need_result(result, &op, line)?;
            let ap = need_val_operand(module, ctx, c, "va_arg list")?;
            emit_value(module, ctx, cur, InstKind::VaArg { ap }, n, ty, line)?;
        }
        "vaend" => {
            no_result(&result, &op, line)?;
            let ap = need_val_operand(module, ctx, c, "va_end list")?;
            push_inst(module, ctx, cur, InstKind::VaEnd { ap }, None);
        }
        "vacopy" => {
            no_result(&result, &op, line)?;
            let dst = need_val_operand(module, ctx, c, "va_copy destination")?;
            let src = need_val_operand(module, ctx, c, "va_copy source")?;
            push_inst(module, ctx, cur, InstKind::VaCopy { dst, src }, None);
        }
        "globaladdr" => {
            let (n, ty) = need_result(result, &op, line)?;
            let word = c.word()?;
            let name = symbol(&word).ok_or_else(|| c.err(format!("expected @name, found `{word}`")))?;
            let global = *names.globals.get(name).ok_or_else(|| c.err(format!("unknown global @{name}")))?;
            emit_value(module, ctx, cur, InstKind::GlobalAddr { global }, n, ty, line)?;
        }
        "funcaddr" => {
            let (n, ty) = need_result(result, &op, line)?;
            let word = c.word()?;
            let name = symbol(&word).ok_or_else(|| c.err(format!("expected @name, found `{word}`")))?;
            let func = *names.funcs.get(name).ok_or_else(|| c.err(format!("unknown function @{name} (missing .func)")))?;
            emit_value(module, ctx, cur, InstKind::FuncAddr { func }, n, ty, line)?;
        }
        "externaddr" => {
            let (n, ty) = need_result(result, &op, line)?;
            let word = c.word()?;
            let name = symbol(&word).ok_or_else(|| c.err(format!("expected @name, found `{word}`")))?;
            let target = *names.externs.get(name).ok_or_else(|| c.err(format!("unknown extern @{name}")))?;
            emit_value(module, ctx, cur, InstKind::ExternAddr { target }, n, ty, line)?;
        }
        "call" | "call.ext" | "call.ind" => {
            enum Callee {
                Func(Func),
                Ext(crate::ir::Extern),
                Ind(Value, Signature),
            }
            let (callee, ret) = match op.as_str() {
                "call" => {
                    let word = c.word()?;
                    let name = symbol(&word).ok_or_else(|| c.err(format!("expected @name, found `{word}`")))?;
                    let callee = *names.funcs.get(name).ok_or_else(|| c.err(format!("call to unknown function @{name} (missing .func)")))?;
                    let ret = module.funcs[callee].sig.ret.clone();
                    (Callee::Func(callee), ret)
                }
                "call.ext" => {
                    let word = c.word()?;
                    let name = symbol(&word).ok_or_else(|| c.err(format!("expected @name, found `{word}`")))?;
                    let target = *names.externs.get(name).ok_or_else(|| c.err(format!("call to unknown extern @{name} (missing .extern)")))?;
                    let ret = module.externs[target].sig.ret.clone();
                    (Callee::Ext(target), ret)
                }
                _ => {
                    let sig = parse_sig(c)?;
                    let fnptr = need_val_operand(module, ctx, c, "call.ind callee")?;
                    if !c.done() {
                        c.expect_punct(',')?;
                    }
                    let ret = sig.ret.clone();
                    (Callee::Ind(fnptr, sig), ret)
                }
            };
            let args = parse_call_args(module, ctx, c)?;
            let kind = match callee {
                Callee::Func(callee) => InstKind::Call { callee, args },
                Callee::Ext(target) => InstKind::CallExtern { target, args },
                Callee::Ind(callee, sig) => InstKind::CallIndirect { callee, args, sig },
            };
            if let Some((n, ty)) = result {
                if ret.is_void() {
                    return Err(c.err(format!("{op} to a void function cannot produce a value")));
                }
                emit_value(module, ctx, cur, kind, n, ty, line)?;
            } else {
                push_inst(module, ctx, cur, kind, None);
            }
        }
        "eh.typeid" => {
            let (n, ty) = need_result(result, &op, line)?;
            let word = c.word()?;
            let gname = symbol(&word).ok_or_else(|| c.err(format!("expected @name after eh.typeid, found `{word}`")))?;
            let typeinfo = *names
                .globals
                .get(gname)
                .ok_or_else(|| c.err(format!("eh.typeid of unknown typeinfo @{gname} (missing .dataextern)")))?;
            emit_value(module, ctx, cur, InstKind::EhTypeId { typeinfo }, n, ty, line)?;
        }
        "read.register" => {
            let (n, ty) = need_result(result, &op, line)?;
            let reg = c.string()?;
            emit_value(module, ctx, cur, InstKind::ReadRegister { reg }, n, ty, line)?;
        }
        "write.register" => {
            no_result(&result, &op, line)?;
            let reg = c.string()?;
            c.expect_punct(',')?;
            let val = need_val_operand(module, ctx, c, "write.register value")?;
            push_inst(module, ctx, cur, InstKind::WriteRegister { reg, val }, None);
        }
        _ => return Err(c.err(format!("unknown instruction `{op}`"))),
    }
    expect_done(c)?;
    Ok(())
}
