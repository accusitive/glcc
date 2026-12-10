//! Directive execution: `#define`/`#undef`, conditionals already
//! resolved by the tree layer, `#pragma` (including the clang `-E`
//! echo callbacks), `#line`, `#include` recursion, and `#embed`.
//!
//! These handlers run after grouping; expansion itself lives in the
//! parent module.

use glcc_frontend::lexer::Lexer;

use super::*;

/// `#pragma` handler result: leftover tokens plus the end-of-line
/// location when the handler did not consume it.
type PragmaOutcome = (Vec<Tok>, Option<(u64, u64)>);

impl<'a, 'b> Expander<'a, 'b> {
    pub(super) fn handle_control(&mut self, control: ControlLine) -> Result<(), PpError> {
        match control {
            ControlLine::DefineObject { macro_name, replacement } => {
                let sym = self.interner.get_or_intern(macro_name);
                Rc::make_mut(&mut self.macros).insert(sym, MacroDef::Object(replacement));
            }
            ControlLine::DefineFunction {
                macro_name,
                parameters,
                replacement,
            } => {
                let loc = self.loc(parameters.first().map(|t| t.line).unwrap_or(0));
                let parsed = parse_parameters(&parameters, &loc, &*self.interner)?;
                let sym = self.interner.get_or_intern(macro_name);
                Rc::make_mut(&mut self.macros).insert(
                    sym,
                    MacroDef::Func {
                        params: parsed.parameters,
                        variadic: parsed.variadic,
                        named_variadic: parsed.named_variadic,
                        body: replacement,
                    },
                );
            }
            ControlLine::Undefine(name) => {
                let sym = self.interner.get_or_intern(name.clone());
                Rc::make_mut(&mut self.macros).remove(&sym);
                if is_location_name(&name) {
                    self.undef_builtins.insert(name);
                }
            }
            ControlLine::Error(message) => {
                let text = message.iter().map(|t| show_tok(t, self.interner)).collect::<Vec<_>>().join("");
                let line = message.first().map(|t| self.eff_raw(t.line)).unwrap_or(0);
                return Err(err(format!("{}: #error{}", self.loc(line), text.trim())));
            }
            ControlLine::Warning(message) => {
                let text = message.iter().map(|t| show_tok(t, self.interner)).collect::<Vec<_>>().join("");
                let line = message.first().map(|t| self.eff_raw(t.line)).unwrap_or(0);
                self.files.warnings.push(crate::PpWarning {
                    loc: self.loc(line),
                    message: text.trim().to_string(),
                });
            }
            ControlLine::Unknown { name, line } => {
                let line = self.eff_raw(line);
                return Err(err(format!("{}: unknown directive '#{name}'", self.loc(line))));
            }
            ControlLine::Embed(tail) => self.handle_embed(&tail)?,
            ControlLine::PragmaOnce => {
                self.files.record_once(&self.file_path);
            }
            ControlLine::PragmaOther { tokens, line } => {
                let line = self.eff_raw(line);
                let tokens: Vec<Tok> = tokens
                    .into_iter()
                    .map(|mut t| {
                        t.line = self.eff_raw(t.line);
                        t.lined = true;
                        t
                    })
                    .collect();
                let (leftovers, eod) = self.handle_pragma_line(&tokens, line)?;
                for t in leftovers {
                    self.emit_out(&t)?;
                }
                if let Some((line, col)) = eod {
                    self.emit_eod_artifact(line, col);
                }
            }
            ControlLine::Line(tail) => {
                self.apply_line(&tail)?;
            }
            ControlLine::AsmComment { toks } => {
                let first = toks.first();
                let line = first.map(|t| t.line).unwrap_or(0);
                let hash = Tok {
                    tok: PpToken::Directive,
                    line,
                    file: first.map(|t| t.file).unwrap_or(self.file_display),
                    expanded: false,
                    lined: false,
                    space: false,
                    sol: true,
                    col: 1,
                    end_line: line,
                    spell: None,
                    noexpand: false,
                };
                let line_toks = std::iter::once(hash).chain(toks).collect::<Vec<Tok>>();
                if self.emit_inline {
                    for t in &line_toks {
                        self.emit_out(t)?;
                    }
                } else {
                    self.output.extend(line_toks);
                }
            }
            ControlLine::Include { header, verbatim, next, .. } => {
                self.handle_include(&header, verbatim, next)?;
            }
            ControlLine::Empty | ControlLine::EndIf => {}
            ControlLine::IfDef { .. }
            | ControlLine::IfNDef { .. }
            | ControlLine::If { .. }
            | ControlLine::Elif { .. }
            | ControlLine::ElifDef { .. }
            | ControlLine::ElifNDef { .. }
            | ControlLine::Else => {
                // Built by the tree layer into If-nodes; never observed here.
            }
        }
        Ok(())
    }

    /// Reproduce clang's `-E` handling of one `#pragma` line: the
    /// callbacks and unknown-pragma handlers installed by
    /// `PrintPreprocessedOutput.cpp`. Returns tokens the handler left in
    /// the stream (printed like ordinary source) and the directive's
    /// end-of-line location when the handler did not consume it.
    fn handle_pragma_line(&mut self, toks: &[Tok], line: u64) -> Result<PragmaOutcome, PpError> {
        let mut leftovers = Vec::new();
        let mut eod = None;
        let echo = self.emit_inline && self.files.opts.linemarkers;
        let Some(first) = toks.first().cloned() else {
            // Bare `#pragma`: the root null handler gets the eod.
            if echo {
                self.echo_pragma("#pragma", line, &[]);
            }
            return Ok((leftovers, eod));
        };
        match self.name_of(&first).as_str() {
            "GCC" | "clang" => {
                let ns = self.name_of(&first);
                let prefix = if ns == "GCC" { "#pragma GCC" } else { "#pragma clang" };
                let rest = &toks[1..];
                match rest.first().map(|t| self.name_of(t)) {
                    None => {
                        if echo {
                            self.echo_pragma(prefix, line, &[]);
                        }
                    }
                    Some(op) => match op.as_str() {
                        "diagnostic" => {
                            if echo {
                                self.echo_pragma_diagnostic(&ns, rest, line);
                            }
                        }
                        "assume_nonnull" if ns == "clang" => {
                            if echo {
                                self.echo_assume_nonnull(rest, line);
                            }
                        }
                        "__debug" if ns == "clang" => {
                            if let Some(cmd_tok) = rest.get(1) {
                                let cmd = self.name_of(cmd_tok);
                                if !cmd.is_empty() {
                                    if echo {
                                        self.echo_line(line, &format!("#pragma clang __debug {cmd}"));
                                    }
                                    // `captured` reads the eod itself; the
                                    // other commands leave the rest of the
                                    // line (and its eod) to the stream.
                                    if cmd != "captured" {
                                        leftovers.extend(rest[2..].iter().cloned());
                                        if self.files.opts.linemarkers {
                                            eod = Some((line, self.pragma_eod_col(toks)));
                                        }
                                    }
                                }
                            }
                        }
                        // Handlers with no printing callback.
                        "poison" | "system_header" | "dependency" | "__set_pp_state" => {}
                        _ => {
                            if echo {
                                self.echo_pragma(prefix, line, rest);
                            }
                        }
                    },
                }
            }
            "omp" => {
                if echo {
                    // `#pragma omp` tokens are macro-expanded.
                    let mut expanded = Vec::new();
                    for t in &toks[1..] {
                        expanded.extend(self.expand_tok(t.clone())?);
                    }
                    let flat: Vec<Tok> = expanded.into_iter().filter(|t| !matches!(t.tok, PpToken::Ws(_))).collect();
                    self.echo_pragma("#pragma omp", line, &flat);
                }
            }
            // Consumed silently: clang's handlers have no printing
            // callback, unlike the unknown-pragma fallback below.
            "push_macro" => self.pragma_push_macro(toks),
            "pop_macro" => self.pragma_pop_macro(toks),
            _ => {
                if echo {
                    self.echo_pragma("#pragma", line, toks);
                }
            }
        }
        Ok((leftovers, eod))
    }

    /// `#pragma push_macro("name")`: save the current definition (or the
    /// undefined state) for a later `pop_macro`.
    fn pragma_push_macro(&mut self, toks: &[Tok]) {
        let Some(name) = self.pragma_macro_name(toks) else {
            return;
        };
        let sym = self.interner.get_or_intern(name.clone());
        let def = self.macros.get(&sym).cloned();
        self.pushed_macros.entry(name).or_default().push(def);
    }

    /// `#pragma pop_macro("name")`: restore the definition pushed
    /// before, removing the macro if it was undefined then.
    fn pragma_pop_macro(&mut self, toks: &[Tok]) {
        let Some(name) = self.pragma_macro_name(toks) else {
            return;
        };
        let Some(stack) = self.pushed_macros.get_mut(&name) else {
            return;
        };
        let Some(def) = stack.pop() else {
            return;
        };
        let sym = self.interner.get_or_intern(name);
        match def {
            Some(d) => {
                Rc::make_mut(&mut self.macros).insert(sym, d);
            }
            None => {
                Rc::make_mut(&mut self.macros).remove(&sym);
            }
        }
    }

    /// The `("name")` operand of `push_macro`/`pop_macro`: a string
    /// literal or bare identifier, never macro-expanded.
    fn pragma_macro_name(&self, toks: &[Tok]) -> Option<String> {
        let flat: Vec<&Tok> = toks.iter().filter(|t| !matches!(t.tok, PpToken::Ws(_))).collect();
        let [_, open, operand, close, ..] = flat.as_slice() else {
            return None;
        };
        if !matches!(open.tok, PpToken::Punct(Punctuator::LParen)) || !matches!(close.tok, PpToken::Punct(Punctuator::RParen)) {
            return None;
        }
        match &operand.tok {
            PpToken::Str(sym) => Some(unescape_string_body(&self.spelling(*sym))),
            PpToken::Ident(sym) => Some(self.spelling(*sym)),
            _ => None,
        }
    }

    /// clang `UnknownPragmaHandler`: move to the directive's line, write
    /// the namespace prefix, then every remaining token separated by the
    /// usual single-space / `AvoidConcat` rules.
    fn echo_pragma(&mut self, prefix: &str, line: u64, toks: &[Tok]) {
        let target = toks.first().map(|t| t.line).unwrap_or(line);
        self.move_to_line(target, true);
        self.files.out.push_str(prefix);
        self.r_tokens_on_line = true;
        let mut first = true;
        for t in toks {
            self.handle_ws_before(t, first, true);
            first = false;
            self.files.out.push_str(&render_tok(t, self.interner));
            self.r_tokens_on_line = true;
            self.r_prevprev = self.r_prev.take();
            self.r_prev = Some(t.clone());
        }
        self.r_directive_on_line = true;
    }

    /// A directive callback that prints one normalized line
    /// (`PragmaDebug`, `PragmaDiagnostic*`, `PragmaAssumeNonNullBegin`,
    /// `PragmaMessage`, ...).
    fn echo_line(&mut self, line: u64, text: &str) {
        self.move_to_line(line, true);
        self.files.out.push_str(text);
        self.r_directive_on_line = true;
    }

    /// clang `MoveToLine` with an invalid location (`PragmaAssumeNonNullEnd`
    /// resets the active region): the target collapses to the current
    /// line, which still ends the line in progress and re-syncs with a
    /// marker when the line number moved backwards.
    fn move_to_line_invalid(&mut self) {
        let target = self.r_cur_line;
        self.move_to_line(target, true);
    }

    /// `#pragma GCC|clang diagnostic ...` (`PragmaDiagnostic*`): the
    /// callback rebuilds the directive from the parsed severity and
    /// option name.
    fn echo_pragma_diagnostic(&mut self, ns: &str, rest: &[Tok], line: u64) {
        // `rest` starts at the `diagnostic` token.
        let Some(op) = rest.get(1) else {
            return;
        };
        let op_name = self.name_of(op);
        if matches!(op_name.as_str(), "push" | "pop") {
            if rest.len() == 2 {
                self.echo_line(line, &format!("#pragma {ns} diagnostic {op_name}"));
            }
            return;
        }
        if !matches!(op_name.as_str(), "ignored" | "warning" | "error" | "fatal") {
            return;
        }
        let Some(opt) = rest.get(2) else {
            return;
        };
        let Some(body) = self.string_literal_body(opt) else {
            return;
        };
        if !(body.starts_with("-W") || body.starts_with("-R")) {
            return;
        }
        self.echo_line(line, &format!("#pragma {ns} diagnostic {op_name} \"{body}\""));
    }

    /// `#pragma clang assume_nonnull begin|end` (`PragmaAssumeNonNull*`).
    fn echo_assume_nonnull(&mut self, rest: &[Tok], line: u64) {
        match rest.get(1).map(|t| self.name_of(t)).as_deref() {
            Some("begin") => self.echo_line(line, "#pragma clang assume_nonnull begin"),
            Some("end") => {
                self.move_to_line_invalid();
                self.files.out.push_str("#pragma clang assume_nonnull end");
                self.r_directive_on_line = true;
            }
            _ => {}
        }
    }

    /// The print loop's `tok::eod` case: the end-of-directive token prints
    /// nothing but still moves to its line (a marker when the directive's
    /// line is already behind) and indents to its column.
    fn emit_eod_artifact(&mut self, line: u64, col: u64) {
        let eod = Tok {
            tok: PpToken::Ws(PpWs::Space),
            line,
            file: self.file_display,
            expanded: false,
            lined: true,
            space: false,
            sol: false,
            col,
            end_line: line,
            spell: None,
            noexpand: false,
        };
        let sol = self.r_pending_sol;
        self.handle_ws_before(&eod, false, !sol);
        self.r_pending_sol = true;
    }

    /// Column just past the last token of a directive: where the lexer
    /// puts the end-of-directive token.
    fn pragma_eod_col(&self, toks: &[Tok]) -> u64 {
        toks.last().map(|t| t.col + render_tok(t, self.interner).chars().count() as u64).unwrap_or(0)
    }

    /// Decoded body of a string-literal token. Only the `\"`/`\\` escapes
    /// `_Pragma` destringizing and diagnostic rewriting undo are handled;
    /// other escapes rarely appear in directives.
    fn string_literal_body(&self, t: &Tok) -> Option<String> {
        let PpToken::Str(sym) = t.tok else {
            return None;
        };
        Some(unescape_string_body(&self.spelling(sym)))
    }

    /// C11 6.10.6 `_Pragma`: consume the `( "..." )` operand, destringize
    /// and lex the body, then run it like a `#pragma` line whose tokens
    /// sit at the invocation site. Returns `None`, with the scanned trees
    /// restored, when the operand shape does not match.
    pub(super) fn expand_pragma_operator(&mut self, site: &Tok) -> Result<Option<Vec<Tok>>, PpError> {
        if !self.emit_inline {
            return Ok(None);
        }
        let mut scanned: Vec<TokenTree> = Vec::new();
        let mut step = 0u8;
        let mut string: Option<SymbolU32> = None;
        let mut matched = false;
        loop {
            self.sync_frames();
            let Some(tt) = self.trees.next() else {
                break;
            };
            let TokenTree::Token(x) = &tt else {
                scanned.push(tt);
                break;
            };
            if matches!(x.tok, PpToken::Ws(_)) {
                scanned.push(tt);
                continue;
            }
            match (step, &x.tok) {
                (0, PpToken::Punct(Punctuator::LParen)) => step = 1,
                (1, PpToken::Str(sym)) => {
                    string = Some(*sym);
                    step = 2;
                }
                (2, PpToken::Punct(Punctuator::RParen)) => {
                    scanned.push(tt);
                    matched = true;
                    break;
                }
                _ => {
                    scanned.push(tt);
                    break;
                }
            }
            scanned.push(tt);
        }
        let Some(sym) = string.filter(|_| matched) else {
            self.trees.prepend_extend(scanned.into_iter());
            return Ok(None);
        };
        let text = unescape_string_body(&self.spelling(sym));
        let toks = self.lex_pragma_text(&text, site);
        let (leftovers, eod) = self.handle_pragma_line(&toks, site.line)?;
        if leftovers.is_empty() {
            if let Some((line, col)) = eod {
                self.emit_eod_artifact(line, col);
            }
        } else {
            self.trees.prepend_extend(leftovers.into_iter().map(TokenTree::Token));
        }
        Ok(Some(Vec::new()))
    }

    /// Lex a destringized `_Pragma` body at the invocation site (clang
    /// `Lexer::Create_PragmaLexer`).
    fn lex_pragma_text(&mut self, text: &str, site: &Tok) -> Vec<Tok> {
        let (line, file, col) = (site.line, site.file, site.col);
        let interner = &mut *self.interner;
        Lexer::new(text, interner)
            .lex_pp_all()
            .into_iter()
            .filter(|t| !matches!(t.tok, PpToken::Ws(_)))
            .map(|t| Tok {
                tok: t.tok,
                line,
                file,
                expanded: false,
                lined: true,
                space: t.space,
                sol: false,
                col,
                end_line: line,
                spell: None,
                noexpand: false,
            })
            .collect()
    }

    /// `#line n` / `#line n "file"`: the *next* source line reports as
    /// `n` (optionally under another display name). Operands are
    /// macro-expanded first (C11 6.10.4).
    fn apply_line(&mut self, tail: &[Tok]) -> Result<(), PpError> {
        let loc = self.loc(tail.first().map(|t| self.eff_raw(t.line)).unwrap_or(0));
        let mut expanded = Vec::new();
        for t in tail {
            expanded.extend(self.expand_tok(t.clone())?);
        }
        let flat: Vec<&Tok> = expanded.iter().filter(|t| !matches!(t.tok, PpToken::Ws(_))).collect();
        let Some(num_tok) = flat.first() else {
            return Err(err(format!("{loc}: malformed #line")));
        };
        let PpToken::PpNumber(sym) = num_tok.tok else {
            return Err(err(format!("{loc}: malformed #line")));
        };
        let n: i64 = self.spelling(sym).parse().map_err(|_| err(format!("{loc}: malformed #line")))?;
        if let Some(file_tok) = flat.get(1) {
            let PpToken::Str(sym) = file_tok.tok else {
                return Err(err(format!("{loc}: malformed #line")));
            };
            let raw = self.spelling(sym);
            let body = raw.strip_prefix('"').and_then(|s| s.strip_suffix('"')).unwrap_or(&raw);
            self.display_override = Some(self.interner.get_or_intern(unescape_header(body)));
        }
        // GNU linemarkers may carry integer flags after the file name
        // (1 = enter, 2 = return, 3 = system, 4 = extern C). They
        // describe an include stack this preprocessor does not rebuild
        // from preprocessed input, so drop them.
        for flag in flat.iter().skip(2) {
            if !matches!(flag.tok, PpToken::PpNumber(_)) {
                return Err(err(format!("{loc}: malformed #line")));
            }
        }
        // `num_tok.line` carries an effective line; back out the current
        // base so the *next* raw line reports `n`.
        let raw = num_tok.line as i64 - self.line_base;
        self.line_base = n - raw - 1;
        Ok(())
    }

    /// `#include` / `#include_next`: expand non-verbatim headers, resolve,
    /// and recurse with enter/return markers.
    fn handle_include(&mut self, header: &[Tok], verbatim: bool, next: bool) -> Result<(), PpError> {
        let site_line = header.first().map(|t| self.eff_raw(t.line)).unwrap_or(0);
        let loc = self.loc(site_line);
        let (name, is_quoted) = if verbatim {
            self.parse_header_name(header, &loc)?
        } else {
            // Expand first; the result must take header-name form.
            // One sequence expansion, not per-token: a function-like
            // macro in the operand needs its `(...)` arguments
            // (`#include TRACE_INCLUDE(TRACE_SYSTEM)`).
            let expanded = self.expand_arg(header.to_vec())?;
            let flat: Vec<Tok> = expanded.into_iter().filter(|t| !matches!(t.tok, PpToken::Ws(_))).collect();
            self.parse_header_name(&flat, &loc)?
        };
        let dir = self.file_path.parent().map(std::path::Path::to_path_buf).unwrap_or_else(|| std::path::PathBuf::from("."));
        let after = next.then_some(self.file_found);
        let (target, found) = self.files.resolve_header(&name, is_quoted, after, &dir, &loc)?;
        if self.include_file(&target, found, site_line)? && self.files.opts.linemarkers {
            // clang `FileChanged(ExitFile)`: back to the line after the
            // `#include`, named by a ` 2` marker.
            let disp = self.display();
            let next_line = site_line + 1;
            self.r_cur_line = next_line;
            self.write_line_info_flag(next_line, &disp, 2);
            self.mark_n = next_line as i64 - 1;
            self.mark_emit = 0;
        }
        Ok(())
    }

    /// Split an `#embed`/`__has_embed` tail into its header and the
    /// named-parameter tokens that follow it.
    fn split_embed_tail(&self, tail: &[Tok], loc: &str) -> Result<(Vec<Tok>, Vec<Tok>), PpError> {
        let mut start = 0;
        while start < tail.len() && tok_is_ws(&tail[start]) {
            start += 1;
        }
        let Some(first) = tail.get(start) else {
            return Err(err(format!("{loc}: #embed is missing a resource name")));
        };
        let end = match first.tok {
            PpToken::Str(_) => start + 1,
            PpToken::Punct(Punctuator::Less) => {
                let mut depth = 0u32;
                let mut found = None;
                for (i, t) in tail.iter().enumerate().skip(start) {
                    match t.tok {
                        PpToken::Punct(Punctuator::Less) => depth += 1,
                        PpToken::Punct(Punctuator::Greater) => {
                            depth -= 1;
                            if depth == 0 {
                                found = Some(i + 1);
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                found.ok_or_else(|| err(format!("{loc}: malformed #embed (missing '>')")))?
            }
            _ => start + 1,
        };
        Ok((tail[start..end].to_vec(), tail[end..].to_vec()))
    }

    /// Parse `limit(...)`, `prefix(...)`, `suffix(...)`, and
    /// `if_empty(...)` after an `#embed` header. Vendor parameters
    /// (names beginning `__`) are accepted and ignored.
    fn parse_embed_params(&self, toks: &[Tok], loc: &str) -> Result<EmbedParams, PpError> {
        let mut params = EmbedParams::default();
        let mut i = 0;
        while i < toks.len() {
            if tok_is_ws(&toks[i]) {
                i += 1;
                continue;
            }
            let name = match toks[i].tok {
                PpToken::Ident(sym) => self.spelling(sym),
                _ => return Err(err(format!("{loc}: malformed #embed parameter"))),
            };
            i += 1;
            while i < toks.len() && tok_is_ws(&toks[i]) {
                i += 1;
            }
            if !matches!(toks.get(i).map(|t| &t.tok), Some(PpToken::Punct(Punctuator::LParen))) {
                return Err(err(format!("{loc}: #embed parameter '{name}' needs '(...)'")));
            }
            i += 1;
            let mut depth = 0u32;
            let mut inner = Vec::new();
            let mut closed = false;
            while i < toks.len() {
                let t = &toks[i];
                i += 1;
                match t.tok {
                    PpToken::Punct(Punctuator::LParen) => {
                        depth += 1;
                        inner.push(t.clone());
                    }
                    PpToken::Punct(Punctuator::RParen) => {
                        if depth == 0 {
                            closed = true;
                            break;
                        }
                        depth -= 1;
                        inner.push(t.clone());
                    }
                    _ => inner.push(t.clone()),
                }
            }
            if !closed {
                return Err(err(format!("{loc}: unterminated #embed parameter '{name}'")));
            }
            let slot = match name.as_str() {
                "limit" => &mut params.limit,
                "prefix" => &mut params.prefix,
                "suffix" => &mut params.suffix,
                "if_empty" => &mut params.if_empty,
                vendor if vendor.starts_with("__") => continue,
                other => return Err(err(format!("{loc}: unknown #embed parameter '{other}'"))),
            };
            if slot.replace(inner).is_some() {
                return Err(err(format!("{loc}: duplicate #embed parameter '{name}'")));
            }
        }
        Ok(params)
    }

    /// Resolve and read an embed resource. `None` means the file was not
    /// found (or could not be read), which `__has_embed` reports and
    /// `#embed` turns into an error.
    fn embed_file(&mut self, header: &[Tok], loc: &str) -> Result<(String, bool, Option<Vec<u8>>), PpError> {
        let (name, quoted) = self.embed_header(header, loc)?;
        let dir = self.file_path.parent().map(std::path::Path::to_path_buf).unwrap_or_else(|| std::path::PathBuf::from("."));
        let data = self
            .files
            .resolve_header(&name, quoted, None, &dir, loc)
            .ok()
            .and_then(|(target, _)| self.files.read_header_bytes(&target).ok());
        Ok((name, quoted, data))
    }

    /// The resource header, expanded when it came from a macro.
    fn embed_header(&mut self, header: &[Tok], loc: &str) -> Result<(String, bool), PpError> {
        let verbatim = header
            .iter()
            .find(|t| !tok_is_ws(t))
            .is_some_and(|t| matches!(t.tok, PpToken::Str(_) | PpToken::Punct(Punctuator::Less)));
        if verbatim {
            return self.parse_header_name(header, loc);
        }
        let expanded = self.expand_arg(header.to_vec())?;
        let flat: Vec<Tok> = expanded.into_iter().filter(|t| !tok_is_ws(t)).collect();
        self.parse_header_name(&flat, loc)
    }

    /// Evaluate an `#embed` `limit(...)` argument (default: unlimited).
    fn embed_limit(&mut self, params: &EmbedParams, loc: &str) -> Result<usize, PpError> {
        let Some(tokens) = &params.limit else {
            return Ok(usize::MAX);
        };
        let text = render_raw(&self.expand_arg(tokens.clone())?, self.interner);
        let Some(value) = eval_frontend_int(&text, self.target) else {
            return Err(err(format!("{loc}: #embed limit is not an integer constant")));
        };
        if value < 0 {
            return Err(err(format!("{loc}: #embed limit is negative")));
        }
        Ok(usize::try_from(value).unwrap_or(usize::MAX))
    }

    /// Synthesize the comma-separated decimal byte list for `#embed`.
    fn embed_bytes(&mut self, bytes: &[u8], line: u64) -> Vec<Tok> {
        let mut out = Vec::with_capacity(bytes.len().saturating_mul(2));
        for (i, byte) in bytes.iter().enumerate() {
            if i > 0 {
                out.push(self.embed_tok(PpToken::Punct(Punctuator::Comma), line, false));
            }
            let sym = self.interner.get_or_intern(byte.to_string());
            out.push(self.embed_tok(PpToken::PpNumber(sym), line, i > 0));
        }
        out
    }

    fn embed_tok(&self, tok: PpToken, line: u64, space: bool) -> Tok {
        Tok {
            tok,
            line,
            file: self.file_display,
            expanded: true,
            lined: true,
            space,
            sol: false,
            col: 1,
            end_line: line,
            spell: None,
            noexpand: true,
        }
    }

    fn emit_embed_tokens(&mut self, tokens: Vec<Tok>) -> Result<(), PpError> {
        let expanded = self.expand_arg(tokens)?;
        if self.emit_inline {
            for t in &expanded {
                self.emit_out(t)?;
            }
        } else {
            self.output.extend(expanded);
        }
        Ok(())
    }

    fn handle_embed(&mut self, tail: &[Tok]) -> Result<(), PpError> {
        let raw_line = tail.first().map(|t| t.line).unwrap_or(0);
        let loc = self.loc(self.eff_raw(raw_line));
        let line = self.eff_raw(raw_line);
        let (header, param_toks) = self.split_embed_tail(tail, &loc)?;
        let (name, _, data) = self.embed_file(&header, &loc)?;
        let Some(data) = data else {
            return Err(err(format!("{loc}: #embed '{name}' not found")));
        };
        let params = self.parse_embed_params(&param_toks, &loc)?;
        let limit = self.embed_limit(&params, &loc)?;
        let n = limit.min(data.len());
        let tokens = if n == 0 {
            params.if_empty.unwrap_or_default()
        } else {
            let mut out = params.prefix.unwrap_or_default();
            out.extend(self.embed_bytes(&data[..n], line));
            out.extend(params.suffix.unwrap_or_default());
            out
        };
        self.emit_embed_tokens(tokens)
    }

    pub(super) fn eval_has_embed(&mut self, args: &[Tok], loc: &str) -> Result<i64, PpError> {
        let (header, param_toks) = self.split_embed_tail(args, loc)?;
        let (_, _, data) = self.embed_file(&header, loc)?;
        let Some(data) = data else {
            return Ok(0);
        };
        let params = self.parse_embed_params(&param_toks, loc)?;
        let limit = self.embed_limit(&params, loc)?;
        Ok(if limit.min(data.len()) == 0 { 2 } else { 1 })
    }

    /// Parse a header operand (`"..."` / `<...>`), either verbatim or
    /// already macro-expanded, to (name, quoted).
    fn parse_header_name(&self, header: &[Tok], loc: &str) -> Result<(String, bool), PpError> {
        let flat: Vec<&Tok> = header.iter().filter(|t| !matches!(t.tok, PpToken::Ws(_))).collect();
        match flat.as_slice() {
            [t] => match t.tok {
                PpToken::Str(sym) => {
                    let raw = self.spelling(sym);
                    let body = raw.strip_prefix('"').and_then(|s| s.strip_suffix('"')).unwrap_or(&raw);
                    // C17 6.10.2: a header name is not a string literal, so
                    // `\` stays literal (Windows paths); only `#line` (and
                    // linemarkers) process escapes.
                    Ok((body.to_string(), true))
                }
                _ => Err(err(format!("{loc}: malformed #include (expected \"...\" or <...>)"))),
            },
            [l, rest @ ..] if matches!(l.tok, PpToken::Punct(Punctuator::Less)) => {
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
                    return Err(err(format!("{loc}: malformed #include (missing '>')")));
                };
                if rest[end + 1..].iter().any(|x| !matches!(x.tok, PpToken::Ws(_))) {
                    return Err(err(format!("{loc}: malformed #include (trailing tokens)")));
                }
                let mut name = String::new();
                for x in &rest[..end] {
                    name.push_str(&show_tok(x, self.interner));
                }
                Ok((name, false))
            }
            _ => Err(err(format!("{loc}: malformed #include (expected \"...\" or <...>)"))),
        }
    }

    /// Read, lex, group, and expand an included file with an enter
    /// marker. Returns whether anything was emitted (a `#pragma once`
    /// skip emits nothing). Shares the macro table and paint set.
    fn include_file(&mut self, path: &std::path::Path, found: crate::FoundKind, site_line: u64) -> Result<bool, PpError> {
        if self.files.depth >= 32 {
            return Err(err(format!("{}: #include nested too deeply", path.display())));
        }
        let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        if self.files.once.contains(&canon) {
            return Ok(false);
        }
        let text = self
            .files
            .read_header(path)
            .map_err(|_| err(format!("{}: cannot read '{}'", self.display(), path.display())))?;
        let text = crate::translate_source(&text, &self.files.opts);
        let display = self.interner.get_or_intern(path.display().to_string());
        if self.files.opts.linemarkers {
            // clang `FileChanged(EnterFile)`: skip ahead to the `#include`
            // line (newlines when close, a marker otherwise), then name
            // the new file and jump to its line 1.
            self.move_to_line(site_line, false);
            self.write_line_info_flag(1, &path.display().to_string(), 1);
            self.r_cur_line = 1;
        }
        self.mark_n = 1;
        self.mark_emit = 0;
        // Save the file frame; the child shares macros and paint.
        // Name the included file for diagnostics raised while lexing,
        // grouping, or expanding it.
        let save_display = std::mem::replace(&mut self.file_display, display);
        let save_path = std::mem::replace(&mut self.file_path, path.to_path_buf());
        let save_found = std::mem::replace(&mut self.file_found, found);
        let save_base = self.line_base;
        let save_override = self.display_override.take();
        self.line_base = 0;
        self.files.depth += 1;
        let r = self.run_tokens(text.as_ref(), display);
        self.files.depth -= 1;
        self.file_display = save_display;
        self.file_path = save_path;
        self.file_found = save_found;
        self.line_base = save_base;
        self.display_override = save_override;
        r.map(|()| true)
    }

    /// Lex + group + expand a source text in the current file frame,
    /// stopping where the prepended trees run out (the parent stream
    /// resumes after).
    fn run_tokens(&mut self, text: &str, display: SymbolU32) -> Result<(), PpError> {
        use glcc_frontend::lexer::Lexer;
        let mut lexer = Lexer::new(text, self.interner);
        lexer.dollars_in_idents = !self.files.opts.assembler;
        let toks: Vec<Tok> = lexer.lex_pp_all().into_iter().map(|t| Tok::from_pp(&t, display, false, false)).collect();
        let disp = self.display();
        let trees = crate::tree::collect_trees(toks, &disp, &*self.interner, self.files.opts.assembler)?;
        let stop_at = self.trees.remaining();
        self.trees.prepend_extend(trees.into_iter());
        while self.trees.remaining() > stop_at {
            match self.trees.next() {
                None => break,
                Some(tt) => self.expand_tree(tt)?,
            }
        }
        Ok(())
    }
}

/// Fold an integer constant expression through the frontend, for
/// contexts such as `#embed limit(...)`.
fn eval_frontend_int(text: &str, target: Option<glcc_frontend::target::Target>) -> Option<i128> {
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        use glcc_frontend::eval::{Value, eval_const};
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
        match eval_const(&checked, &sema, &interner)? {
            Value::Int(v) => Some(v),
            _ => None,
        }
    }));
    outcome.unwrap_or(None)
}
