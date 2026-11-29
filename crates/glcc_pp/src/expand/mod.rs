//! Token-stream macro expansion: object- and
//! function-like calls with prescan, `#`/`##` substitution,
//! blue-paint recursion guard, `defined` handling in conditions, and
//! `#if` evaluation through `glcc_frontend` (`parse` + `check` +
//! `eval_const`).
//!
//! Deviations from a by-the-book expansion, all deliberate: diagnostics are [`PpError`]
//! (never panics/`todo!()`); `#if` folds via glcc's own consteval (no
//! duplicated evaluator); `#include` recurses through the driver's file
//! layer (markers, `#pragma once`, search paths); clang `__has_*`
//! builtins and `__LINE__`/`__FILE__` expand here; paint is a threaded
//! name set, so no `Begin/FinishExpandingMacro` queue markers and no
//! `BlueIdentifier` kind are needed.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use glcc_frontend::lexer::{Interner, PpToken, PpWs, Punctuator};
use string_interner::symbol::SymbolU32;

use crate::classify::{has_attribute, has_builtin, has_c_attribute, is_has_builtin_name, is_keyword, is_location_name};
use crate::macros::parse_parameters;
use crate::prepend::PrependingPeekableIterator;
use crate::substitute::{ArgMap, ArgumentSubstitution, MacroArgument, render_raw, render_tok};
use crate::text::{quoted_display, show_tok, unescape_header, unescape_string_body};
use crate::tree::{ControlLine, TokenTree};
use crate::{PpError, err};

mod directives;

/// One working token: a preprocessing token plus the source line
/// (restamped to the use site through expansions), the definition-site
/// file display (never restamped, for `__FILE__`), whether it came from
/// a macro expansion (rendering drops expansion newlines and pads like
/// `clang -E` at expansion edges), and whether `line` is already
/// effective (relocated tokens skip normalization, so `#line` bases
/// never apply twice).
#[derive(Debug, Clone)]
pub struct Tok {
    pub tok: PpToken,
    pub line: u64,
    pub file: SymbolU32,
    pub expanded: bool,
    pub lined: bool,
    /// clang `Token::LeadingSpace`: whitespace or a comment precedes.
    pub space: bool,
    /// clang `Token::StartOfLine`: nothing but whitespace/comments since
    /// the last newline. Expansion output carries the macro name's flag.
    pub sol: bool,
    /// 1-based column of the token's expansion site.
    pub col: u64,
    /// Line where the token's expansion range ends (clang
    /// `SourceManager::getExpansionRange`): the closing `)` of a
    /// function-like invocation, else the token's own line. `__LINE__`
    /// reads it.
    pub end_line: u64,
    /// Physical spelling `(region, byte offset, byte length)` for clang's
    /// `AvoidConcat` adjacency shortcut; `None` when synthesized.
    pub spell: Option<(SymbolU32, u64, u64)>,
    /// clang `Token::DisableExpand`: already-blue-painted output token.
    pub noexpand: bool,
}

impl Tok {
    /// A source token: adopts the lexer's lexical flags and spelling span.
    pub fn from_pp(t: &glcc_frontend::lexer::PpTok, file: SymbolU32, expanded: bool, lined: bool) -> Self {
        Tok {
            tok: t.tok,
            line: t.line,
            file,
            expanded,
            lined,
            space: t.space,
            sol: t.sol,
            col: t.col + 1,
            end_line: t.line,
            spell: Some((file, t.off, t.len)),
            noexpand: false,
        }
    }
}

#[derive(Debug, Default)]
struct EmbedParams {
    limit: Option<Vec<Tok>>,
    prefix: Option<Vec<Tok>>,
    suffix: Option<Vec<Tok>>,
    if_empty: Option<Vec<Tok>>,
}

#[derive(Debug, Clone)]
pub enum MacroDef {
    Object(Vec<Tok>),
    Func {
        params: Vec<String>,
        variadic: bool,
        named_variadic: bool,
        body: Vec<Tok>,
    },
}

pub fn tok_is_ws(t: &Tok) -> bool {
    matches!(t.tok, PpToken::Ws(_))
}

/// clang `TokenConcatenation` info bits.
const ACI_CUSTOM: u32 = 1;
const ACI_CUSTOM_FIRSTCHAR: u32 = 2;
const ACI_AVOID_EQUAL: u32 = 4;

/// The slicing of clang's token kinds that `AvoidConcat` cares about (C
/// mode: literals and C++-only punctuators carry no info).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConcatKind {
    Ident,
    Number,
    Period,
    Amp,
    Plus,
    Minus,
    Slash,
    Less,
    Greater,
    Pipe,
    Percent,
    Colon,
    Hash,
    Arrow,
    Star,
    Exclaim,
    Caret,
    Equal,
    LessLess,
    GreaterGreater,
    Other,
}

fn concat_kind(t: &Tok) -> ConcatKind {
    match t.tok {
        PpToken::Ident(_) => ConcatKind::Ident,
        PpToken::PpNumber(_) => ConcatKind::Number,
        PpToken::Directive => ConcatKind::Hash,
        PpToken::Punct(p) => match p {
            Punctuator::Dot => ConcatKind::Period,
            Punctuator::Amp => ConcatKind::Amp,
            Punctuator::Plus => ConcatKind::Plus,
            Punctuator::Minus => ConcatKind::Minus,
            Punctuator::Slash => ConcatKind::Slash,
            Punctuator::Less => ConcatKind::Less,
            Punctuator::Greater => ConcatKind::Greater,
            Punctuator::Pipe => ConcatKind::Pipe,
            Punctuator::Percent => ConcatKind::Percent,
            Punctuator::Colon => ConcatKind::Colon,
            Punctuator::Hash => ConcatKind::Hash,
            Punctuator::Arrow => ConcatKind::Arrow,
            Punctuator::Star => ConcatKind::Star,
            Punctuator::Bang => ConcatKind::Exclaim,
            Punctuator::Caret => ConcatKind::Caret,
            Punctuator::Assign => ConcatKind::Equal,
            Punctuator::LessLess => ConcatKind::LessLess,
            Punctuator::GreaterGreater => ConcatKind::GreaterGreater,
            _ => ConcatKind::Other,
        },
        _ => ConcatKind::Other,
    }
}

fn concat_info(kind: ConcatKind) -> u32 {
    match kind {
        ConcatKind::Ident => ACI_CUSTOM,
        ConcatKind::Number | ConcatKind::Period | ConcatKind::Colon | ConcatKind::Hash | ConcatKind::Arrow => ACI_CUSTOM_FIRSTCHAR,
        ConcatKind::Amp | ConcatKind::Plus | ConcatKind::Minus | ConcatKind::Slash | ConcatKind::Less | ConcatKind::Greater | ConcatKind::Pipe | ConcatKind::Percent => {
            ACI_CUSTOM_FIRSTCHAR | ACI_AVOID_EQUAL
        }
        ConcatKind::Star | ConcatKind::Exclaim | ConcatKind::Caret | ConcatKind::Equal | ConcatKind::LessLess | ConcatKind::GreaterGreater => ACI_AVOID_EQUAL,
        ConcatKind::Other => 0,
    }
}

pub struct Expander<'a, 'b> {
    pub interner: &'a mut Interner,
    pub trees: PrependingPeekableIterator<std::vec::IntoIter<TokenTree>>,
    pub output: Vec<Tok>,
    /// Shared so argument prescans and `#if` conditions can borrow the
    /// table instead of deep-cloning it (thousands of definitions make
    /// cloning per macro argument quadratic); directives mutate through
    /// `Rc::make_mut`, which no live borrower can see.
    pub macros: Rc<HashMap<SymbolU32, MacroDef>>,
    pub expanding: HashSet<SymbolU32>,
    /// Inside an `#if`/`#elif` condition: `defined` and `__has_*` apply.
    pub respect_defined: bool,
    /// Current file: display symbol, filesystem path, and where it was
    /// found (for `#include_next`).
    pub file_display: SymbolU32,
    pub file_path: std::path::PathBuf,
    pub file_found: crate::FoundKind,
    /// Main input file's display, for `__BASE_FILE__` (includes share it).
    pub base_display: SymbolU32,
    /// `__COUNTER__`'s next value.
    pub counter: u32,
    /// Dynamic builtins the source `#undef`ed: they stop expanding and
    /// report undefined to `defined`/`#ifdef`, like clang.
    pub undef_builtins: HashSet<String>,
    /// Lazily computed local `__DATE__`/`__TIME__`.
    pub date_time: Option<(String, String)>,
    /// `__TIMESTAMP__` per current file.
    pub timestamps: HashMap<std::path::PathBuf, String>,
    /// `#pragma push_macro` stacks, innermost last.
    pub pushed_macros: HashMap<String, Vec<Option<MacroDef>>>,
    /// `#line` adjustment added to token lines (0 normally) plus an
    /// optional display rename.
    pub line_base: i64,
    pub display_override: Option<SymbolU32>,
    /// Target + `-std` for `#if` consteval.
    pub target: Option<glcc_frontend::target::Target>,
    pub std_flag: Option<String>,
    /// Recursion depth guard (pathological self-feeding macros).
    pub depth: u32,
    /// Driver file layer (search paths, markers, `#pragma once` set).
    pub files: &'b mut crate::Ctx,
    /// Output rendering state: clang's boundary pad + linemarker resync
    /// apply as tokens stream out (markers and content interleave).
    pub mark_n: i64,
    pub mark_emit: usize,
    pub fresh: bool,
    /// Previous emitted token: (from expansion, is pp-number, last char).
    /// Padding fires iff exactly one side of a boundary comes from macro
    /// expansion and the token shapes match (`11 +1` but `mem0.mutex`).
    pub prev: Option<(bool, bool, char)>,
    /// Render output tokens inline to the file layer (main runs) or
    /// buffer them (argument/condition sub-runs).
    pub emit_inline: bool,
    /// Active expansion regions: `(macro, queue length below the region)`.
    /// Pulling past a region re-enables its macro, as clang pops the
    /// macro's `TokenLexer` when it is exhausted.
    pub frames: Vec<(SymbolU32, usize)>,
    /// clang-faithful `-E` rendering state (used when `linemarkers`):
    /// current output line and whether tokens/directives were emitted on
    /// it, the last two printed tokens (for `AvoidConcat`), and a
    /// deferred start-of-line from a skipped `#pragma` eod.
    pub r_cur_line: u64,
    pub r_tokens_on_line: bool,
    pub r_directive_on_line: bool,
    pub r_pending_sol: bool,
    pub r_prev: Option<Tok>,
    pub r_prevprev: Option<Tok>,
    /// An empty expansion propagates its name's `StartOfLine`/`LeadingSpace`
    /// to the next token of the stream (clang
    /// `PropagateLineStartLeadingSpaceInfo`).
    pub carry: Option<(bool, bool)>,
}

impl<'a, 'b> Expander<'a, 'b> {
    pub fn display(&self) -> String {
        let sym = self.display_override.unwrap_or(self.file_display);
        self.interner.resolve(sym).unwrap_or("").to_string()
    }

    pub fn loc(&self, line: u64) -> String {
        format!("{}:{line}", self.display())
    }

    /// Effective (display) line: callers pass raw token lines exactly
    /// once (normalized at `expand_tok` entry), so this is used only
    /// for freshly computed numbers.
    pub fn eff_raw(&self, line: u64) -> u64 {
        (line as i64 + self.line_base).max(1) as u64
    }

    pub fn spelling(&self, sym: SymbolU32) -> String {
        self.interner.resolve(sym).unwrap_or("").to_string()
    }

    /// Strict C99-family mode (`-std=c99`/`c11`/... without GNU
    /// extensions), where `, ## __VA_ARGS__` keeps its comma in macros
    /// with fewer than two named parameters.
    fn strict_c99(&self) -> bool {
        let Some(name) = self.std_flag.as_deref().and_then(|s| s.strip_prefix("-std=")) else {
            return false;
        };
        name.starts_with('c') && !name.starts_with("c++") && !matches!(name, "c89" | "c90")
    }

    pub fn expand(&mut self) -> Result<(), PpError> {
        while let Some(tt) = self.trees.next() {
            self.expand_tree(tt)?;
        }
        Ok(())
    }

    /// Emit one output token with linemarker resyncs and clang's
    /// boundary pad. Newlines from macro expansions vanish (like
    /// `clang -E`); source newlines flush the line.
    ///
    /// Padding rule (probed from `clang -E` over 16 cases): at a boundary
    /// where exactly one side comes from macro expansion, pad iff the
    /// previous token is a pp-number and the next starts with `+`/`-`/`.`,
    /// or the adjoining characters are `(+, -, +, -)`. Identifiers never
    /// trigger it (`mem0.mutex`, `foo+1` stay tight).
    fn emit_out(&mut self, t: &Tok) -> Result<(), PpError> {
        if self.files.opts.linemarkers {
            self.render_clang(t);
            return Ok(());
        }
        if matches!(t.tok, PpToken::Ws(PpWs::Newline)) {
            if t.expanded {
                return Ok(());
            }
            self.files.out.push('\n');
            self.mark_emit += 1;
            self.fresh = true;
            self.prev = None;
            return Ok(());
        }
        if self.fresh {
            let orig = t.line as i64;
            if self.files.opts.linemarkers && orig != self.mark_n + self.mark_emit as i64 {
                let disp = self.interner.resolve(t.file).unwrap_or("").to_string();
                self.files.out.push_str(&crate::marker(orig, &disp));
                self.mark_n = orig;
                self.mark_emit = 0;
            }
            self.fresh = false;
        }
        let chunk = render_tok(t, self.interner);
        if chunk.is_empty() {
            return Ok(());
        }
        let first = chunk.chars().next().unwrap();
        if let Some((pe, pp, a)) = self.prev {
            let edge = t.expanded != pe;
            if edge && ((pp && (first == '+' || first == '-' || first == '.')) || ((a == '+' || a == '-') && (first == '+' || first == '-'))) {
                self.files.out.push(' ');
            }
        }
        self.files.out.push_str(&chunk);
        self.prev = Some((t.expanded, matches!(t.tok, PpToken::PpNumber(_)), chunk.chars().next_back().unwrap()));
        Ok(())
    }

    /// clang `-E` rendering (`PrintPreprocessedOutput.cpp`): move to each
    /// token's line, insert clang's `AvoidConcat` whitespace, and indent
    /// the first token of a line to its expansion column.
    fn render_clang(&mut self, t: &Tok) {
        if matches!(t.tok, PpToken::Ws(_)) {
            return;
        }
        let chunk = render_tok(t, self.interner);
        if chunk.is_empty() {
            return;
        }
        let sol = t.sol || self.r_pending_sol;
        self.handle_ws_before(t, false, !sol);
        self.r_pending_sol = false;
        self.files.out.push_str(&chunk);
        self.r_tokens_on_line = true;
        self.r_prevprev = self.r_prev.take();
        self.r_prev = Some(t.clone());
    }

    fn handle_ws_before(&mut self, t: &Tok, require_space: bool, require_same_line: bool) {
        // EmittedDirectiveOnThisLine takes priority over RequireSameLine.
        if (!require_same_line || self.r_directive_on_line) && self.move_to_line_tok(t, self.r_directive_on_line) {
            // Indent the first token on a line to its source column, with
            // clang's empty-macro-argument and `#`-at-column-1 quirks.
            let mut col = t.col;
            if col == 1 && t.space {
                col = 2;
            }
            if col <= 1 && matches!(t.tok, PpToken::Directive | PpToken::Punct(Punctuator::Hash)) {
                self.files.out.push(' ');
            }
            while col > 1 {
                self.files.out.push(' ');
                col -= 1;
            }
        } else if require_space || t.space || ((self.r_tokens_on_line || self.r_directive_on_line) && self.avoid_concat(self.r_prevprev.as_ref(), self.r_prev.as_ref(), t)) {
            self.files.out.push(' ');
        }
    }

    fn move_to_line_tok(&mut self, t: &Tok, require_start_of_line: bool) -> bool {
        // A token at the start of the file needs its column adjusted even
        // when no newline is written.
        let first_in_file = t.sol && t.line == 1;
        self.move_to_line(t.line, require_start_of_line) || first_in_file
    }

    /// clang `MoveToLine`: get to `target` with literal newlines when it is
    /// within reach, else with a fresh linemarker. Returns whether a new
    /// line (or marker) was started.
    fn move_to_line(&mut self, target: u64, require_start_of_line: bool) -> bool {
        let mut started = false;
        if (require_start_of_line && self.r_tokens_on_line) || self.r_directive_on_line {
            self.files.out.push('\n');
            started = true;
            self.r_cur_line += 1;
            self.r_tokens_on_line = false;
            self.r_directive_on_line = false;
        }
        if target == self.r_cur_line {
            // Already there.
        } else if !started && target == self.r_cur_line + 1 {
            self.files.out.push('\n');
            started = true;
        } else if target > self.r_cur_line && target - self.r_cur_line <= 8 {
            for _ in self.r_cur_line..target {
                self.files.out.push('\n');
            }
            started = true;
        } else {
            self.write_line_info(target);
            started = true;
        }
        if started {
            self.r_tokens_on_line = false;
            self.r_directive_on_line = false;
        }
        self.r_cur_line = target;
        started
    }

    /// clang `WriteLineInfo`: a marker naming the *current* display file.
    fn write_line_info(&mut self, line: u64) {
        self.start_new_line_if_needed();
        let disp = self.display();
        self.files.out.push_str(&crate::marker(line as i64, &disp));
    }

    /// clang `WriteLineInfo` with a file-change suffix (` 1` enter, ` 2`
    /// exit): used by the include enter/exit markers.
    fn write_line_info_flag(&mut self, line: u64, display: &str, flag: u8) {
        self.start_new_line_if_needed();
        self.files.out.push_str(&crate::marker_flag(line as i64, display, flag));
    }

    fn start_new_line_if_needed(&mut self) {
        if self.r_tokens_on_line || self.r_directive_on_line {
            self.files.out.push('\n');
            self.r_tokens_on_line = false;
            self.r_directive_on_line = false;
        }
    }

    /// clang `TokenConcatenation::AvoidConcat`: whether printing `cur`
    /// right after `prev` would lex as a single token.
    fn avoid_concat(&self, prevprev: Option<&Tok>, prev: Option<&Tok>, cur: &Tok) -> bool {
        let Some(prev) = prev else {
            return false;
        };
        // Directly adjacent in one buffer: nothing to keep apart.
        if let (Some((preg, poff, plen)), Some((creg, coff, _))) = (prev.spell, cur.spell)
            && preg == creg && poff + plen == coff {
                return false;
            }
        let kind = concat_kind(prev);
        let mut info = concat_info(kind);
        if info == 0 {
            return false;
        }
        if info & ACI_AVOID_EQUAL != 0 {
            if matches!(cur.tok, PpToken::Punct(Punctuator::Assign) | PpToken::Punct(Punctuator::EqEq)) {
                return true;
            }
            info &= !ACI_AVOID_EQUAL;
        }
        if info == 0 {
            return false;
        }
        let first = if info & ACI_CUSTOM != 0 {
            None
        } else {
            render_tok(cur, self.interner).chars().next()
        };
        let first_is = |c: char| first == Some(c);
        match kind {
            ConcatKind::Ident => {
                if matches!(cur.tok, PpToken::PpNumber(_)) {
                    return !first_is('.');
                }
                if matches!(cur.tok, PpToken::Ident(_)) {
                    return true;
                }
                if !matches!(cur.tok, PpToken::Str(_) | PpToken::Char(_)) {
                    return false;
                }
                // `L`, `u`, `U` followed by a string/char literal paste.
                matches!(render_tok(prev, self.interner).as_str(), "L" | "u" | "U")
            }
            ConcatKind::Number => first.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.' || c == '+' || c == '-' || c == '$'),
            ConcatKind::Period => (first_is('.') && prevprev.is_some_and(|p| concat_kind(p) == ConcatKind::Period)) || first.is_some_and(|c| c.is_ascii_digit()),
            ConcatKind::Amp => first_is('&'),
            ConcatKind::Plus => first_is('+'),
            ConcatKind::Minus => first_is('-') || first_is('>'),
            ConcatKind::Slash => first_is('*') || first_is('/'),
            ConcatKind::Less => first_is('<') || first_is(':') || first_is('%'),
            ConcatKind::Greater => first_is('>'),
            ConcatKind::Pipe => first_is('|'),
            ConcatKind::Percent => first_is('>') || first_is(':'),
            ConcatKind::Colon => first_is('>'),
            ConcatKind::Hash => first_is('#') || first_is('@') || first_is('%'),
            // `->*`, `<=>` and the rest are C++ only, so no avoidance.
            ConcatKind::Arrow
            | ConcatKind::Star
            | ConcatKind::Exclaim
            | ConcatKind::Caret
            | ConcatKind::Equal
            | ConcatKind::LessLess
            | ConcatKind::GreaterGreater
            | ConcatKind::Other => false,
        }
    }

    fn expand_tree(&mut self, tt: TokenTree) -> Result<(), PpError> {
        match tt {
            TokenTree::Token(t) => {
                if self.emit_inline {
                    let out = self.expand_tok(t)?;
                    for o in &out {
                        self.emit_out(o)?;
                    }
                } else {
                    let out = self.expand_tok(t)?;
                    self.output.extend(out);
                }
            }
            TokenTree::Directive(control) => self.handle_control(control)?,
            TokenTree::IfDef { macro_name, body, opposition } => {
                let hit = self.is_defined_name(&macro_name);
                let trees = if hit { body } else { vec![*opposition] };
                self.trees.prepend_extend(trees.into_iter());
            }
            TokenTree::IfNDef { macro_name, body, opposition } => {
                let hit = self.is_defined_name(&macro_name);
                let trees = if hit { vec![*opposition] } else { body };
                self.trees.prepend_extend(trees.into_iter());
            }
            TokenTree::If { condition, body, opposition } => {
                let take = self.eval_condition(&condition)?;
                let trees = if take { body } else { vec![*opposition] };
                self.trees.prepend_extend(trees.into_iter());
            }
            TokenTree::Elif { condition, body, opposition } => {
                let take = self.eval_condition(&condition)?;
                let trees = if take { body } else { vec![*opposition] };
                self.trees.prepend_extend(trees.into_iter());
            }
            TokenTree::ElifDef { macro_name, body, opposition } => {
                let hit = self.is_defined_name(&macro_name);
                let trees = if hit { body } else { vec![*opposition] };
                self.trees.prepend_extend(trees.into_iter());
            }
            TokenTree::ElifNDef { macro_name, body, opposition } => {
                let hit = self.is_defined_name(&macro_name);
                let trees = if hit { vec![*opposition] } else { body };
                self.trees.prepend_extend(trees.into_iter());
            }
            TokenTree::Else { body } => {
                self.trees.prepend_extend(body.into_iter());
            }
            TokenTree::Endif => {}
        }
        Ok(())
    }

    /// Fresh tokens carry raw source lines; the first expander to see
    /// one rewrites `line`/`end_line` to display numbering. Relocated
    /// and synthesized tokens already carry effective lines.
    fn eff_tok(&self, mut t: Tok) -> Tok {
        if !t.lined {
            t.line = self.eff_raw(t.line);
            t.end_line = self.eff_raw(t.end_line);
            t.lined = true;
        }
        t
    }

    /// Expand one token to output tokens, handling identifiers and
    /// leaf passthrough; everything downstream uses display lines.
    fn expand_tok(&mut self, t: Tok) -> Result<Vec<Tok>, PpError> {
        let mut t = self.eff_tok(t);
        // Whitespace is not a preprocessor token: it never consumes a
        // pending propagation.
        if matches!(t.tok, PpToken::Ws(_)) {
            return Ok(vec![t]);
        }
        // C11 6.10.6 `_Pragma`: handled where the operator is lexed (clang
        // `Preprocessor::Lex`), so `_Pragma` produced by macro expansion
        // runs its directive too.
        if let PpToken::Ident(sym) = t.tok
            && self.spelling(sym) == "_Pragma"
                && let Some(out) = self.expand_pragma_operator(&t)? {
                    return Ok(out);
                }
        // A pending empty-macro propagation reaches the next token: a
        // `TokenLexer` token ORs the flags in, while a fresh file token
        // takes its own whitespace/newline flags from the source layout
        // (clang `PropagateLineStartLeadingSpaceInfo` + the lexers).
        if let Some((csol, cspace)) = self.carry.take() {
            if t.expanded {
                t.sol |= csol;
                t.space |= cspace;
            } else {
                let tight = !t.space && !t.sol;
                t.sol |= csol;
                if tight {
                    t.space = cspace;
                }
            }
        }
        let PpToken::Ident(sym) = t.tok else {
            return Ok(vec![t]);
        };
        let name = self.spelling(sym);
        if self.respect_defined && name == "defined" {
            return self.expand_defined(&t);
        }
        if self.respect_defined && is_has_builtin_name(&name) {
            return self.expand_has_builtin(&t, &name);
        }
        // Dynamic builtins expand unless the source `#undef`ed them or a
        // macro of the same name shadows them (clang's `MacroInfo`).
        if is_location_name(&name) && !self.macros.contains_key(&sym) && !self.undef_builtins.contains(&name) {
            return Ok(vec![self.expand_dynamic(&t, &name)?]);
        }
        // C99 6.10.3.4p2: a macro that is being expanded (or was painted
        // by an earlier scan) never expands again; clang sets
        // `DisableExpand` on the token so later rescans leave it alone.
        if t.noexpand || self.expanding.contains(&sym) {
            if self.macros.contains_key(&sym) {
                t.noexpand = true;
            }
            return Ok(vec![t]);
        }
        match self.macros.get(&sym).cloned() {
            None => Ok(vec![t]),
            Some(MacroDef::Object(body)) => self.splice(sym, &body, &t),
            Some(MacroDef::Func {
                params,
                variadic,
                named_variadic,
                body,
            }) => self.expand_call(&t, &name, &params, variadic, named_variadic, &body),
        }
    }

    /// clang's dynamic builtin macros (`__LINE__`, `__FILE__`, ...):
    /// each expands in place, keeping the token flags.
    fn expand_dynamic(&mut self, t: &Tok, name: &str) -> Result<Tok, PpError> {
        let tok = match name {
            "__LINE__" => PpToken::PpNumber(self.interner.get_or_intern(t.end_line.to_string())),
            "__FILE__" => {
                let lit = quoted_display(&self.display());
                PpToken::Str(self.interner.get_or_intern(lit))
            }
            "__BASE_FILE__" => {
                let disp = self.interner.resolve(self.base_display).unwrap_or("").to_string();
                let lit = quoted_display(&disp);
                PpToken::Str(self.interner.get_or_intern(lit))
            }
            "__COUNTER__" => {
                let n = self.counter;
                self.counter += 1;
                PpToken::PpNumber(self.interner.get_or_intern(n.to_string()))
            }
            "__INCLUDE_LEVEL__" => {
                let level = self.files.depth.to_string();
                PpToken::PpNumber(self.interner.get_or_intern(level))
            }
            "__DATE__" | "__TIME__" => {
                let (date, time) = self.date_time_pair();
                let lit = quoted_display(if name == "__DATE__" { &date } else { &time });
                PpToken::Str(self.interner.get_or_intern(lit))
            }
            "__TIMESTAMP__" => {
                let ts = self.file_timestamp();
                let lit = quoted_display(&ts);
                PpToken::Str(self.interner.get_or_intern(lit))
            }
            _ => return Err(err(format!("{}: macro '{name}' is not supported by native pp yet", self.loc(t.line)))),
        };
        Ok(Tok {
            tok,
            line: t.line,
            file: t.file,
            expanded: true,
            lined: true,
            space: t.space,
            sol: t.sol,
            col: t.col,
            end_line: t.end_line,
            spell: None,
            noexpand: false,
        })
    }

    /// Local `__DATE__`/`__TIME__`, fixed at first use for the run.
    fn date_time_pair(&mut self) -> (String, String) {
        if self.date_time.is_none() {
            self.date_time = Some(crate::timefmt::date_time(std::time::SystemTime::now()));
        }
        self.date_time.clone().unwrap_or_default()
    }

    /// `__TIMESTAMP__` of the current file, cached per path.
    fn file_timestamp(&mut self) -> String {
        if let Some(v) = self.timestamps.get(&self.file_path) {
            return v.clone();
        }
        let v = crate::timefmt::file_timestamp(&self.file_path);
        self.timestamps.insert(self.file_path.clone(), v.clone());
        v
    }

    /// Splice a replacement list for rescan: substitute `#`/`##`
    /// (clang's `TokenLexer` handles both for every macro), restamp
    /// locations to the use site (clang expansion locs), and drain
    /// exactly that region, with blue paint held throughout. Every
    /// body token counts as expansion output, so `emit_out` pads where
    /// the replacement meets untouched source text.
    fn splice(&mut self, sym: SymbolU32, body: &[Tok], name: &Tok) -> Result<Vec<Tok>, PpError> {
        self.expanding.insert(sym);
        self.bump_depth(name.line)?;
        let (substituted, pending) = {
            let sub = ArgumentSubstitution {
                replacements: body.to_vec(),
                pos: 0,
                map: ArgMap::new(),
                extras: Vec::new(),
                is_variadic: false,
                named_variadic: None,
                variadic_elided: false,
                function_like: false,
                interner: &mut *self.interner,
                glue_chain: Vec::new(),
                glue_open: false,
                strict_c99: false,
                num_params: 0,
                next_space: false,
                prev_hashhash: false,
                seen_body_token: false,
                stringify_next: false,
                stringify_toks: Vec::new(),
            };
            sub.run()?
        };
        let mut out = Vec::new();
        let first = substituted.iter().position(|t| !tok_is_ws(t));
        for (i, s) in substituted.into_iter().enumerate() {
            let mut tok = s;
            tok.line = name.line;
            tok.col = name.col;
            tok.end_line = name.end_line;
            tok.lined = true;
            tok.expanded = true;
            // clang `TokenLexer::Lex`: the first emitted token takes the
            // macro name's `StartOfLine`/`LeadingSpace`. Whitespace from
            // an elided `__VA_OPT__` must not claim it.
            if Some(i) == first {
                tok.sol = name.sol;
                tok.space = name.space;
            }
            out.push(TokenTree::Token(tok));
        }
        self.drain_expansion(out, name, Some(sym), pending)
    }

    /// Drain one expansion's prepared tokens (paint already held) and
    /// re-enable the macro afterwards. An expansion that produces no
    /// output (or ends with an unconsumed pending space) propagates the
    /// macro's eof-token flags to the next token of this stream.
    fn drain_expansion(&mut self, trees: Vec<TokenTree>, name: &Tok, sym: Option<SymbolU32>, pending: bool) -> Result<Vec<Tok>, PpError> {
        let mut out = Vec::new();
        if !trees.is_empty() {
            let stop_at = self.trees.remaining();
            if let Some(sym) = sym {
                self.frames.push((sym, stop_at));
            }
            self.trees.prepend_extend(trees.into_iter());
            self.drain_into(stop_at, &mut out)?;
        }
        // clang `TokenLexer::Lex` at eof: `StartOfLine = AtStartOfLine`
        // (the macro name's, unless a token already consumed it) and
        // `LeadingSpace = HasLeadingSpace || NextTokGetsSpace`; a nested
        // empty expansion's propagation composes first.
        let (csol, cspace) = self.carry.take().unwrap_or(if out.is_empty() { (name.sol, name.space) } else { (false, false) });
        if csol || cspace || pending {
            self.carry = Some((csol, cspace || pending));
        }
        if let Some(sym) = sym {
            if matches!(self.frames.last(), Some(&(top, _)) if top == sym) {
                self.frames.pop();
            }
            self.expanding.remove(&sym);
        }
        self.depth -= 1;
        Ok(out)
    }

    /// clang pops an exhausted macro's `TokenLexer` (re-enabling the macro)
    /// as soon as the next token is requested. `frames` mirrors that:
    /// pulling past the innermost tracked region end re-enables its macro.
    fn sync_frames(&mut self) {
        while let Some(&(sym, stop_at)) = self.frames.last() {
            if self.trees.remaining() <= stop_at {
                self.frames.pop();
                self.expanding.remove(&sym);
            } else {
                break;
            }
        }
    }

    /// Expand exactly the prepended region (plus anything it prepends
    /// in turn) into `out`. Anything else in the stream is untouched.
    fn drain_into(&mut self, stop_at: usize, out: &mut Vec<Tok>) -> Result<(), PpError> {
        while self.trees.remaining() > stop_at {
            self.sync_frames();
            match self.trees.next() {
                None => break,
                Some(TokenTree::Token(t)) => {
                    let mut v = self.expand_tok(t)?;
                    out.append(&mut v);
                }
                Some(_) => {
                    return Err(err(format!("{}: internal error: unexpected tree in macro expansion", self.display())));
                }
            }
        }
        Ok(())
    }

    fn bump_depth(&mut self, line: u64) -> Result<(), PpError> {
        self.depth += 1;
        if self.depth > 256 {
            return Err(err(format!("{}: macro expansion too deep", self.loc(line))));
        }
        Ok(())
    }

    /// `defined X` / `defined(X)` inside conditions: consumes the
    /// operand from the tree queue.
    fn expand_defined(&mut self, t: &Tok) -> Result<Vec<Tok>, PpError> {
        let loc = self.loc(t.line);
        // Skip whitespace (never newlines here in practice, but harmless).
        let mut operand = None;
        for tree in self.trees.by_ref() {
            match tree {
                TokenTree::Token(t) if matches!(t.tok, PpToken::Ws(_)) => continue,
                other => {
                    operand = Some(other);
                    break;
                }
            }
        }
        let one = self.interner.get_or_intern("1");
        let zero = self.interner.get_or_intern("0");
        let num = |hit: bool| Tok {
            tok: PpToken::PpNumber(if hit { one } else { zero }),
            line: t.line,
            file: t.file,
            expanded: true,
            lined: true,
            space: t.space,
            sol: t.sol,
            col: t.col,
            end_line: t.end_line,
            spell: None,
            noexpand: false,
        };
        match operand {
            Some(TokenTree::Token(o)) if matches!(o.tok, PpToken::Ident(_)) => {
                let name = self.name_of(&o);
                let hit = self.is_defined_name(&name);
                Ok(vec![num(hit)])
            }
            Some(TokenTree::Token(o)) if matches!(o.tok, PpToken::Punct(Punctuator::LParen)) => {
                // Collect to the matching `)`; exactly one ident inside.
                let mut inner = Vec::new();
                let mut depth = 0u32;
                let mut closed = false;
                for tree in self.trees.by_ref() {
                    match tree {
                        TokenTree::Token(x) if matches!(x.tok, PpToken::Punct(Punctuator::LParen)) => {
                            depth += 1;
                            inner.push(x);
                        }
                        TokenTree::Token(x) if matches!(x.tok, PpToken::Punct(Punctuator::RParen)) => {
                            if depth == 0 {
                                closed = true;
                                break;
                            }
                            depth -= 1;
                            inner.push(x);
                        }
                        TokenTree::Token(x) => inner.push(x),
                        _ => {
                            return Err(err(format!("{loc}: 'defined(' expects an identifier, not tree content")));
                        }
                    }
                }
                if !closed {
                    return Err(err(format!("{loc}: 'defined(' without ')'")));
                }
                let words: Vec<Tok> = inner.into_iter().filter(|x| !matches!(x.tok, PpToken::Ws(_))).collect();
                let [only] = words.as_slice() else {
                    return Err(err(format!("{loc}: 'defined(...)' takes exactly one identifier")));
                };
                let PpToken::Ident(_) = only.tok else {
                    return Err(err(format!("{loc}: 'defined(...)' takes exactly one identifier")));
                };
                let name = self.name_of(only);
                let hit = self.is_defined_name(&name);
                Ok(vec![num(hit)])
            }
            _ => Err(err(format!("{loc}: 'defined' must be followed by an identifier, optionally parenthesized"))),
        }
    }

    fn name_of(&self, t: &Tok) -> String {
        match t.tok {
            PpToken::Ident(sym) => self.spelling(sym),
            _ => String::new(),
        }
    }

    fn is_defined_name(&mut self, name: &str) -> bool {
        let sym = self.interner.get_or_intern(name);
        self.macros.contains_key(&sym) || is_has_builtin_name(name) || (is_location_name(name) && !self.undef_builtins.contains(name))
    }

    /// Clang `__has_*` inside conditions: `__has_include[_next]` consults
    /// header search, features use the probed tables, attributes and
    /// builtins are claimed.
    fn expand_has_builtin(&mut self, t: &Tok, name: &str) -> Result<Vec<Tok>, PpError> {
        let loc = self.loc(t.line);
        // Collect the parenthesized argument from the tree queue.
        let mut arg_toks = Vec::new();
        let mut depth = 0u32;
        let mut opened = false;
        let mut closed = false;
        for tree in self.trees.by_ref() {
            match tree {
                TokenTree::Token(x) if matches!(x.tok, PpToken::Ws(_)) && !opened => continue,
                TokenTree::Token(x) if matches!(x.tok, PpToken::Punct(Punctuator::LParen)) && !opened => {
                    opened = true;
                }
                _ if !opened => {
                    return Err(err(format!("{loc}: '{name}' must be followed by '(...)'")));
                }
                TokenTree::Token(x) if matches!(x.tok, PpToken::Punct(Punctuator::LParen)) => {
                    depth += 1;
                    arg_toks.push(x);
                }
                TokenTree::Token(x) if matches!(x.tok, PpToken::Punct(Punctuator::RParen)) => {
                    if depth == 0 {
                        closed = true;
                        break;
                    }
                    depth -= 1;
                    arg_toks.push(x);
                }
                TokenTree::Token(x) => arg_toks.push(x),
                _ => return Err(err(format!("{loc}: '{name}' takes parenthesized arguments"))),
            }
        }
        if !opened || !closed {
            return Err(err(format!("{loc}: '{name}' must be followed by '(...)'")));
        }
        let value = match name {
            "__has_include" | "__has_include_next" => i64::from(self.eval_has_include(&arg_toks, name == "__has_include_next", &loc)?),
            "__has_feature" | "__has_extension" => {
                let arg = render_raw(&arg_toks, self.interner);
                i64::from(crate::has_feature(name, arg.trim(), self.std_flag.as_deref()))
            }
            // Never building modules in a native preprocessing run.
            "__building_module" => 0,
            "__has_builtin" => i64::from(has_builtin(render_raw(&arg_toks, self.interner).trim())),
            "__has_attribute" | "__has_declspec_attribute" => i64::from(has_attribute(render_raw(&arg_toks, self.interner).trim())),
            "__has_c_attribute" => i64::from(has_c_attribute(render_raw(&arg_toks, self.interner).trim())),
            // C++ attributes are not part of C23; keep this false rather
            // than claiming the C spellings through the C++ probe.
            "__has_cpp_attribute" => 0,
            // No `-W` names are modeled.
            "__has_warning" => 0,
            "__has_embed" => self.eval_has_embed(&arg_toks, &loc)?,
            _ => 0,
        };
        let sym = self.interner.get_or_intern(value.to_string());
        Ok(vec![Tok {
            tok: PpToken::PpNumber(sym),
            line: t.line,
            file: t.file,
            expanded: true,
            lined: true,
            space: t.space,
            sol: t.sol,
            col: t.col,
            end_line: t.end_line,
            spell: None,
            noexpand: false,
        }])
    }

    fn eval_has_include(&mut self, arg_toks: &[Tok], next: bool, loc: &str) -> Result<bool, PpError> {
        // Expand any macros in the argument first (already-expanded
        // stream, but be thorough), then expect `"..."` / `<...>`.
        let mut expanded = Vec::new();
        for a in arg_toks {
            expanded.extend(self.expand_tok(a.clone())?);
        }
        let flat: Vec<&Tok> = expanded.iter().filter(|t| !matches!(t.tok, PpToken::Ws(_))).collect();
        let (header, quoted) = match flat.as_slice() {
            [t] if matches!(t.tok, PpToken::Str(_)) => {
                let raw = render_raw(std::slice::from_ref(t), self.interner);
                let body = raw.strip_prefix('"').and_then(|s| s.strip_suffix('"')).unwrap_or(&raw);
                (body.to_string(), true)
            }
            [l, rest @ ..] if matches!(l.tok, PpToken::Punct(Punctuator::Less)) => {
                // To the matching `>`.
                let mut depth = 0u32;
                let mut end = None;
                for (i, x) in rest.iter().enumerate() {
                    match x.tok {
                        PpToken::Punct(Punctuator::Less) => depth += 1,
                        PpToken::Punct(Punctuator::Greater) if depth == 0 => {
                            end = Some(i);
                            break;
                        }
                        PpToken::Punct(Punctuator::Greater) => depth -= 1,
                        _ => {}
                    }
                }
                let Some(end) = end else {
                    return Ok(false);
                };
                (render_raw(&rest[..end].iter().map(|t| (*t).clone()).collect::<Vec<_>>(), self.interner), false)
            }
            _ => return Ok(false),
        };
        let dir = self.file_path.parent().map(std::path::Path::to_path_buf).unwrap_or_else(|| std::path::PathBuf::from("."));
        let after = next.then_some(self.file_found);
        Ok(self.files.resolve_header(&header, quoted, after, &dir, loc).is_ok())
    }

    /// Expand one function-like call: collect balanced args, prescan,
    /// substitute, rescan.
    fn expand_call(&mut self, t: &Tok, name: &str, params: &[String], variadic: bool, named_variadic: bool, body: &[Tok]) -> Result<Vec<Tok>, PpError> {
        // The `(` may follow on later lines; skip whitespace (never a
        // directive: that aborts the call and leaves it literal).
        let mut depth = 0u32;
        let mut arg_toks: Vec<Tok> = Vec::new();
        let mut closed = false;
        let mut rparen: Option<Tok> = None;
        let mut saw_open = false;
        // Whitespace skipped while looking for the `(`: restored
        // verbatim when this turns out not to be a call.
        let mut skipped: Vec<TokenTree> = Vec::new();
        loop {
            self.sync_frames();
            let Some(tree) = self.trees.next() else {
                break;
            };
            match tree {
                TokenTree::Token(x) if !saw_open && matches!(x.tok, PpToken::Ws(_)) => {
                    skipped.push(TokenTree::Token(x));
                    continue;
                }
                TokenTree::Token(x) if !saw_open && matches!(x.tok, PpToken::Punct(Punctuator::LParen)) => {
                    saw_open = true;
                }
                _ if !saw_open => {
                    // Not a call: put everything back, emit the name.
                    skipped.push(tree);
                    self.trees.prepend_extend(skipped.into_iter());
                    return Ok(vec![t.clone()]);
                }
                TokenTree::Token(x) if matches!(x.tok, PpToken::Directive) => {
                    // A directive ends the would-be call: leave literal
                    // (put the directive back for normal handling).
                    skipped.push(TokenTree::Token(x));
                    self.trees.prepend_extend(skipped.into_iter());
                    return Ok(vec![t.clone()]);
                }
                TokenTree::Token(x) if matches!(x.tok, PpToken::Punct(Punctuator::LParen)) => {
                    depth += 1;
                    arg_toks.push(x);
                }
                TokenTree::Token(x) if matches!(x.tok, PpToken::Punct(Punctuator::RParen)) => {
                    if depth == 0 {
                        closed = true;
                        rparen = Some(self.eff_tok(x));
                        break;
                    }
                    depth -= 1;
                    arg_toks.push(x);
                }
                TokenTree::Token(mut x) => {
                    // clang `readMacroCallArgumentList`: an identifier
                    // naming a macro that is disabled right now (its
                    // expansion is in progress) is painted
                    // `DisableExpand`, so re-enabling while this list is
                    // read does not let it expand later (C99 6.10.3.4p2,
                    // PR3927).
                    if let PpToken::Ident(sym) = x.tok
                        && self.macros.contains_key(&sym) && self.expanding.contains(&sym) {
                            x.noexpand = true;
                        }
                    arg_toks.push(x);
                }
                other => {
                    // clang `readMacroCallArgumentList` processes
                    // directives found while reading an argument list
                    // (PR4438/PR5163): splice conditionals and run
                    // control lines, then keep collecting.
                    self.expand_tree(other)?;
                }
            }
        }
        if !saw_open {
            self.trees.prepend_extend(skipped.into_iter());
            return Ok(vec![t.clone()]);
        }
        if !closed {
            // Unbalanced: put the consumed tokens back, leave literal.
            let mut back = skipped;
            back.extend(arg_toks.into_iter().map(TokenTree::Token));
            self.trees.prepend_extend(back.into_iter());
            return Ok(vec![t.clone()]);
        }
        // Call arguments split on top-level commas; only parens nest.
        let mut pieces = crate::macros::split_call_args(&arg_toks);
        // `F()` is an empty argument list: zero args for a parameterless
        // macro, one empty argument otherwise (matching clang, including
        // `G( )`).
        let empty_list = pieces.len() == 1 && pieces[0].iter().all(|x| matches!(x.tok, PpToken::Ws(_)));
        if empty_list {
            if !variadic && params.is_empty() {
                pieces.clear();
            } else {
                pieces = vec![&[] as &[Tok]];
            }
        }
        // The named parameters take the leading pieces; a variadic macro
        // keeps the rest (including interior commas) as one pack
        // (clang `ReadMacroCallArgumentList`).
        let fixed = if named_variadic { params.len() - 1 } else { params.len() };
        let actuals = if empty_list { 0 } else { pieces.len() };
        if !variadic {
            if pieces.len() != params.len() {
                return Err(err(format!("{}: macro '{name}' needs {} arguments, got {}", self.loc(t.line), params.len(), pieces.len())));
            }
        } else if actuals < fixed && !(empty_list && fixed <= 1) {
            // clang allows a missing variadic pack, not missing named
            // parameters.
            return Err(err(format!(
                "{}: macro '{name}' needs at least {} arguments, got {}",
                self.loc(t.line),
                fixed,
                pieces.len()
            )));
        }
        // The pack was elided entirely (rather than passed empty):
        // GNU `, ## __VA_ARGS__` swallows the comma only then.
        let variadic_elided = variadic && actuals <= fixed;
        // Prescan without the invoking macro painted (C17 6.10.3.1):
        // each argument expands as its own stream, so nested calls
        // expand inside-out.
        let mut map: ArgMap = HashMap::new();
        for (i, p) in params.iter().enumerate().take(fixed) {
            let raw: Vec<Tok> = trim_tokens(pieces[i]).iter().cloned().collect();
            let cooked = self.expand_arg(raw.clone())?;
            map.insert(
                p.clone(),
                MacroArgument {
                    unexpanded: raw,
                    expanded: cooked,
                },
            );
        }
        let mut extras = Vec::new();
        for piece in pieces.iter().skip(fixed) {
            let raw: Vec<Tok> = trim_tokens(piece).iter().cloned().collect();
            let cooked = self.expand_arg(raw.clone())?;
            extras.push(MacroArgument {
                unexpanded: raw,
                expanded: cooked,
            });
        }
        if named_variadic && !params.is_empty() {
            // GNU `name...`: the pack substitutes as the comma-joined
            // pieces (clang keeps them as one token run).
            let mut raw = Vec::new();
            let mut cooked = Vec::new();
            for (i, extra) in extras.iter().enumerate() {
                if i > 0 {
                    let sep = Tok {
                        tok: PpToken::Punct(Punctuator::Comma),
                        line: t.line,
                        file: t.file,
                        expanded: true,
                        lined: true,
                        space: false,
                        sol: false,
                        col: t.col,
                        end_line: t.end_line,
                        spell: None,
                        noexpand: false,
                    };
                    raw.push(sep.clone());
                    cooked.push(sep);
                }
                raw.extend(extra.unexpanded.iter().cloned());
                cooked.extend(extra.expanded.iter().cloned());
            }
            map.insert(
                params[fixed].clone(),
                MacroArgument {
                    unexpanded: raw,
                    expanded: cooked,
                },
            );
        }
        let PpToken::Ident(sym) = t.tok else {
            return Err(err(format!("{}: internal error: call site is not an identifier", self.loc(t.line))));
        };
        self.expanding.insert(sym);
        self.bump_depth(t.line)?;
        let strict_c99 = self.strict_c99();
        let num_params = params.len() + usize::from(variadic && !named_variadic);
        let (substituted, pending) = {
            let (body_owned, map_owned, extras_owned) = (body.to_vec(), map, extras);
            let sub = ArgumentSubstitution {
                replacements: body_owned,
                pos: 0,
                map: map_owned,
                extras: extras_owned,
                is_variadic: variadic,
                named_variadic: if named_variadic { params.last().cloned() } else { None },
                variadic_elided,
                function_like: true,
                interner: &mut *self.interner,
                glue_chain: Vec::new(),
                glue_open: false,
                strict_c99,
                num_params,
                next_space: false,
                prev_hashhash: false,
                seen_body_token: false,
                stringify_next: false,
                stringify_toks: Vec::new(),
            };
            sub.run()?
        };
        let mut out = Vec::new();
        // clang `HandleMacroExpandedIdentifier`: the expansion range ends
        // at the `)` for a function-like macro, and `__LINE__` resolves
        // through the range's end.
        let end_line = rparen.map_or(t.end_line, |r| r.end_line);
        let first = substituted.iter().position(|t| !tok_is_ws(t));
        for (i, s) in substituted.into_iter().enumerate() {
            let mut tok = s;
            tok.line = t.line;
            tok.col = t.col;
            tok.end_line = end_line;
            tok.lined = true;
            tok.expanded = true;
            // clang `TokenLexer::Lex`: the first emitted token takes the
            // macro name's `StartOfLine`/`LeadingSpace`. Whitespace from
            // an elided `__VA_OPT__` must not claim it.
            if Some(i) == first {
                tok.sol = t.sol;
                tok.space = t.space;
            }
            out.push(TokenTree::Token(tok));
        }
        self.drain_expansion(out, t, Some(sym), pending)
    }

    /// Prescan one argument as its own stream with shared macros and
    /// paint. Output tokens are marked expanded
    /// (interior newlines drop at render, like `clang -E`).
    fn expand_arg(&mut self, arg: Vec<Tok>) -> Result<Vec<Tok>, PpError> {
        let mut sub = Expander {
            interner: &mut *self.interner,
            trees: PrependingPeekableIterator::new(arg.into_iter().map(TokenTree::Token).collect::<Vec<_>>().into_iter()),
            output: Vec::new(),
            macros: Rc::clone(&self.macros),
            expanding: self.expanding.clone(),
            respect_defined: self.respect_defined,
            file_display: self.file_display,
            file_path: self.file_path.clone(),
            file_found: self.file_found,
            base_display: self.base_display,
            counter: self.counter,
            undef_builtins: self.undef_builtins.clone(),
            date_time: self.date_time.clone(),
            timestamps: HashMap::new(),
            pushed_macros: HashMap::new(),
            line_base: self.line_base,
            display_override: self.display_override,
            target: self.target,
            std_flag: self.std_flag.clone(),
            depth: self.depth,
            files: &mut *self.files,
            mark_n: 1,
            mark_emit: 0,
            fresh: true,
            prev: None,
            emit_inline: false,
            frames: self.frames.clone(),
            r_cur_line: 1,
            r_tokens_on_line: false,
            r_directive_on_line: false,
            r_pending_sol: false,
            r_prev: None,
            r_prevprev: None,
            carry: None,
        };
        sub.expand()?;
        self.counter = sub.counter;
        if self.date_time.is_none() {
            self.date_time = sub.date_time.clone();
        }
        let mut out = std::mem::take(&mut sub.output);
        drop(sub);
        for t in &mut out {
            t.expanded = true;
        }
        Ok(out)
    }

    /// Evaluate an `#if`/`#elif` condition: expand with a sub-expander
    /// (`respect_defined`, shared macros), then fold through
    /// `glcc_frontend` consteval. Unfoldable garbage selects `#else`.
    fn eval_condition(&mut self, condition: &[Tok]) -> Result<bool, PpError> {
        if std::env::var_os("GLCC_PP_DEBUG").is_some() {
            let raw = condition.iter().map(|t| show_tok(t, self.interner)).collect::<Vec<_>>().join("");
            eprintln!("DBG raw condition in {}: {}", self.display(), raw.trim());
        }
        let mut sub = Expander {
            interner: &mut *self.interner,
            trees: PrependingPeekableIterator::new(condition.iter().cloned().map(TokenTree::Token).collect::<Vec<_>>().into_iter()),
            output: Vec::new(),
            macros: Rc::clone(&self.macros),
            expanding: HashSet::new(),
            respect_defined: true,
            file_display: self.file_display,
            file_path: self.file_path.clone(),
            file_found: self.file_found,
            base_display: self.base_display,
            counter: self.counter,
            undef_builtins: self.undef_builtins.clone(),
            date_time: self.date_time.clone(),
            timestamps: HashMap::new(),
            pushed_macros: HashMap::new(),
            line_base: self.line_base,
            display_override: self.display_override,
            target: self.target,
            std_flag: self.std_flag.clone(),
            depth: 0,
            files: &mut *self.files,
            mark_n: 1,
            mark_emit: 0,
            fresh: true,
            prev: None,
            emit_inline: false,
            frames: Vec::new(),
            r_cur_line: 1,
            r_tokens_on_line: false,
            r_directive_on_line: false,
            r_pending_sol: false,
            r_prev: None,
            r_prevprev: None,
            carry: None,
        };
        sub.expand()?;
        self.counter = sub.counter;
        if self.date_time.is_none() {
            self.date_time = sub.date_time.clone();
        }
        let output = std::mem::take(&mut sub.output);
        drop(sub);
        let text = Self::render_condition(&output, self.interner);
        let verdict = eval_frontend_text(&text, self.target);
        if std::env::var_os("GLCC_PP_DEBUG").is_some() {
            eprintln!("DBG verdict [{}] = {} in {}", text.trim(), verdict, self.display());
        }
        Ok(verdict)
    }

    /// Render expanded condition tokens to text: leftover identifiers
    /// count as `0` (C17 6.10.1p4); keywords and literals verbatim.
    fn render_condition(toks: &[Tok], interner: &Interner) -> String {
        let mut s = String::new();
        for t in toks {
            match t.tok {
                PpToken::Ident(sym) => {
                    let w = interner.resolve(sym).unwrap_or("");
                    if is_keyword(w) {
                        s.push_str(w);
                    } else {
                        s.push('0');
                    }
                }
                PpToken::PpNumber(sym) | PpToken::Str(sym) | PpToken::Char(sym) => {
                    s.push_str(interner.resolve(sym).unwrap_or(""));
                    s.push(' ');
                }
                PpToken::Punct(p) => {
                    s.push_str(p.as_str());
                    s.push(' ');
                }
                PpToken::Ws(_) => s.push(' '),
                PpToken::Directive => s.push('#'),
                PpToken::Other(c) => s.push(c),
            }
        }
        s
    }

}

/// Trim leading/trailing whitespace tokens (for call arguments).
fn trim_tokens(tokens: &[Tok]) -> &[Tok] {
    let mut start = 0;
    let mut end = tokens.len();
    while start < end && matches!(tokens[start].tok, PpToken::Ws(_)) {
        start += 1;
    }
    while end > start && matches!(tokens[end - 1].tok, PpToken::Ws(_)) {
        end -= 1;
    }
    &tokens[start..end]
}

/// One `#if` attempt through the real frontend: parse a single
/// expression, check, and constant-fold. `None` means "not foldable
/// here" (callers take `#else`); panics are caught.
fn eval_frontend_text(text: &str, target: Option<glcc_frontend::target::Target>) -> bool {
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        use glcc_frontend::eval::{eval_const, truthy};
        use glcc_frontend::lexer::{Interner, Lexer};
        use glcc_frontend::parse::Parser;
        use glcc_frontend::sema::Sema;
        let target = target.unwrap_or_else(glcc_frontend::target::Target::native);
        let mut interner = Interner::new();
        let arena = glcc_frontend::bumpalo::Bump::new();
        let mut sema = Sema::with_target(target, &arena);
        let tokens = Lexer::new(text, &mut interner).lex_all();
        let mut parser = Parser::new(text, tokens, &arena, &mut sema, &mut interner);
        let parsed = parser.parse_expression();
        let checked = sema.check_expr(&parsed, &interner).ok()?;
        eval_const(&checked, &sema, &interner).map(|v| truthy(&v))
    }));
    outcome.unwrap_or(None).unwrap_or(false)
}
