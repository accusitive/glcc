//! Macro expansion, conditionals, and `.rept`/`.irp` — the textual
//! preprocessing stage that runs before statement parsing.

use super::cursor::GToks;
use super::labels::NumLabels;
use super::lexer::{lex_line, split_statements};
use super::{LexMode, gas_reg_number};
use crate::expr::{EvalCtx, RValue, SymLookup, SymbolVal};
use crate::parse::ParseError;
use std::collections::HashMap;

// ---------------------------------------------------------------------
// Macro + conditional preprocessor (.macro/.rept/.irp/.if)
// ---------------------------------------------------------------------

/// One `.macro` definition: formal parameters (with optional defaults,
/// raw text) and the raw body lines.
#[derive(Clone)]
struct GasMacro {
    params: Vec<(String, Option<String>)>,
    /// The last parameter is `:vararg`: it captures the remaining
    /// arguments joined by commas.
    vararg: bool,
    body: Vec<String>,
}

/// An expanded line: text plus the 1-based source line it came from
/// (for diagnostics and numeric-label reporting).
pub(crate) type PPLine = (String, u32);

enum PPStop {
    /// `.exitm`: stop the enclosing macro body / `.rept` loop,
    /// keeping the lines emitted before the directive.
    Exit(Vec<PPLine>),
    Fatal(u32, String),
}

type PPResult<T> = Result<T, PPStop>;

type CollectedMacro = (String, Vec<(String, Option<String>)>, bool, Vec<String>, usize);

fn fatal(line: u32, msg: impl Into<String>) -> PPStop {
    PPStop::Fatal(line, msg.into())
}

pub(crate) struct Preproc {
    mode: LexMode,
    macros: HashMap<String, GasMacro>,
    /// Values of `.set`/`sym =` definitions, for `.if` evaluation.
    syms: HashMap<String, i64>,
    counter: u64,
    /// A bare instruction prefix (`lock`/`rep` alone before its
    /// instruction — `lock; addl ...` or `lock` on its own line).
    pending_prefix: Option<String>,
}

/// Fold `.`/`$$` to 0 for preprocessor constant evaluation (the
/// preproc model has no location counter; `.equiv x, . > 1` in a
/// fresh section reads as 0).
fn fold_here(e: crate::expr::Expr) -> crate::expr::Expr {
    use crate::expr::Expr;
    match e {
        Expr::Here | Expr::SectStart => Expr::Int(0),
        Expr::Mod { kind, inner } => Expr::Mod {
            kind,
            inner: Box::new(fold_here(*inner)),
        },
        Expr::Add(a, b) => Expr::Add(Box::new(fold_here(*a)), Box::new(fold_here(*b))),
        Expr::Sub(a, b) => Expr::Sub(Box::new(fold_here(*a)), Box::new(fold_here(*b))),
        Expr::Mul(a, b) => Expr::Mul(Box::new(fold_here(*a)), Box::new(fold_here(*b))),
        Expr::Div(a, b) => Expr::Div(Box::new(fold_here(*a)), Box::new(fold_here(*b))),
        Expr::Shl(a, b) => Expr::Shl(Box::new(fold_here(*a)), Box::new(fold_here(*b))),
        Expr::Shr(a, b) => Expr::Shr(Box::new(fold_here(*a)), Box::new(fold_here(*b))),
        Expr::And(a, b) => Expr::And(Box::new(fold_here(*a)), Box::new(fold_here(*b))),
        Expr::Or(a, b) => Expr::Or(Box::new(fold_here(*a)), Box::new(fold_here(*b))),
        Expr::Xor(a, b) => Expr::Xor(Box::new(fold_here(*a)), Box::new(fold_here(*b))),
        Expr::Neg(a) => Expr::Neg(Box::new(fold_here(*a))),
        Expr::BitNot(a) => Expr::BitNot(Box::new(fold_here(*a))),
        Expr::Cmp { op, l, r } => Expr::Cmp {
            op,
            l: Box::new(fold_here(*l)),
            r: Box::new(fold_here(*r)),
        },
        Expr::LogAnd(a, b) => Expr::LogAnd(Box::new(fold_here(*a)), Box::new(fold_here(*b))),
        Expr::LogOr(a, b) => Expr::LogOr(Box::new(fold_here(*a)), Box::new(fold_here(*b))),
        other => other,
    }
}

impl Preproc {
    /// Seeds a `--defsym` definition (visible to `.ifdef`/`.if`).
    pub(crate) fn define(&mut self, name: &str, value: i64) {
        self.syms.insert(name.to_string(), value);
    }

    pub(crate) fn new(mode: LexMode) -> Preproc {
        Preproc {
            mode,
            macros: HashMap::new(),
            syms: HashMap::new(),
            counter: 0,
            pending_prefix: None,
        }
    }

    pub(crate) fn run(&mut self, raw: &[&str]) -> Result<Vec<PPLine>, Vec<ParseError>> {
        // Join backslash-continuations first: a continued line behaves
        // as one logical line (GAS), and macro machinery expects it.
        let mut joined: Vec<(String, u32)> = Vec::with_capacity(raw.len());
        let mut pending: Option<(String, u32)> = None;
        for (i, text) in raw.iter().enumerate() {
            let line = (i + 1) as u32;
            let text = text.trim_end();
            let (base, base_line) = match pending.take() {
                Some((b, l)) => (b, l),
                None => (String::new(), line),
            };
            if let Some(stripped) = text.strip_suffix('\\') {
                pending = Some((format!("{base}{} ", stripped), base_line));
            } else {
                joined.push((format!("{base}{text}"), base_line));
            }
        }
        if let Some((b, l)) = pending {
            joined.push((b, l));
        }
        let lines = joined;
        match self.process(lines, 0) {
            Ok(out) => Ok(out),
            Err(PPStop::Exit(lines)) => Ok(lines),
            Err(PPStop::Fatal(line, msg)) => {
                if std::env::var_os("GLCC_DUMP_FAILED_ASM").is_some()
                    && let Ok(existing) = std::fs::read_to_string("/tmp/glcc-failed.s")
                {
                    let _ = std::fs::write(
                        "/tmp/glcc-pp-out.s",
                        format!(
                            "{msg}
--- at line {line} of:
{existing}"
                        ),
                    );
                }
                Err(vec![ParseError { line, msg }])
            }
        }
    }

    fn process(&mut self, mut lines: Vec<PPLine>, depth: usize) -> PPResult<Vec<PPLine>> {
        if depth > 512 {
            let (_, line) = lines.first().cloned().unwrap_or_default();
            return Err(fatal(line, "macro/conditional nesting too deep"));
        }
        let mut out = Vec::new();
        // Conditional frames: (active, ever-taken). `active` already
        // accounts for outer frames, so a false outer frame pins
        // everything inside off.
        let mut conds: Vec<(bool, bool)> = Vec::new();
        let mut i = 0;
        while i < lines.len() {
            let (text, line) = lines[i].clone();
            let code = strip_line_comment(&text, self.mode);
            let active = conds.iter().all(|(a, _)| *a);
            let word = first_word(&code);
            if !active {
                match word.as_deref() {
                    Some("if" | "ifdef" | "ifndef" | "ifb" | "ifnb" | "ifc" | "ifnc" | "ifeq" | "ifne" | "iflt" | "ifle" | "ifgt" | "ifge") => conds.push((false, true)),
                    Some("else") => {
                        let parent_active = conds[..conds.len().saturating_sub(1)].iter().all(|(a, _)| *a);
                        if let Some(frame) = conds.last_mut()
                            && parent_active
                            && !frame.1
                        {
                            *frame = (true, true);
                        }
                    }
                    Some("elseif" | "elif") => {
                        // Outer frames active and nothing taken yet: the
                        // arm is still eligible, so its condition must
                        // be evaluated even though the region reads as
                        // inactive (the `.if` itself was not taken).
                        let parent_active = conds[..conds.len().saturating_sub(1)].iter().all(|(a, _)| *a);
                        if parent_active
                            && let Some(frame) = conds.last_mut()
                            && !frame.1
                        {
                            let taken = self.eval_cond("if", code.trim()[word.unwrap().len() + 1..].trim(), line)?;
                            *frame = (taken, taken);
                        }
                    }
                    Some("endif") => {
                        conds.pop();
                    }
                    // Skip whole definitions and blocks as units so a
                    // stray `.endm`/`.endr` inside them cannot unbalance
                    // the nesting.
                    Some("macro") => {
                        i = self.skip_block(&lines, i, ".macro", ".endm");
                        continue;
                    }
                    Some("rept" | "irp" | "irpc") => {
                        i = self.skip_block(&lines, i, "", ".endr");
                        continue;
                    }
                    _ => {}
                }
                i += 1;
                continue;
            }
            match word.as_deref() {
                Some(name)
                    if matches!(
                        name,
                        "if" | "ifdef" | "ifndef" | "ifb" | "ifnb" | "ifc" | "ifnc" | "ifeq" | "ifne" | "iflt" | "ifle" | "ifgt" | "ifge"
                    ) =>
                {
                    let taken = self.eval_cond(name, code.trim()[name.len() + 1..].trim(), line)?;
                    conds.push((taken, taken));
                    i += 1;
                }
                Some("else") => {
                    if let Some(frame) = conds.last_mut() {
                        // Outer frames already fold into `active` above:
                        // a frame is only reached while every outer one
                        // is on, so reactivation depends on `taken`.
                        let taken = frame.1;
                        *frame = (!taken, true);
                    }
                    i += 1;
                }
                Some(name @ ("elseif" | "elif")) => {
                    if let Some(frame) = conds.last_mut() {
                        if frame.1 {
                            *frame = (false, true);
                        } else {
                            let taken = self.eval_cond("if", code.trim()[name.len() + 1..].trim(), line)?;
                            *frame = (taken, taken);
                        }
                    }
                    i += 1;
                }
                Some("endif") => {
                    conds.pop();
                    i += 1;
                }
                Some("exitm") => return Err(PPStop::Exit(std::mem::take(&mut out))),
                Some("macro") => {
                    let (name, params, vararg, body, end) = self.collect_macro(&lines, i, line)?;
                    self.macros.insert(name, GasMacro { params, vararg, body });
                    i = end;
                }
                Some("purgem") => {
                    let name = code.trim()[".purgem".len()..].trim();
                    self.macros.remove(name);
                    i += 1;
                }
                Some("include") => {
                    let path = include_path(&code, line)?;
                    let text = std::fs::read_to_string(&path).map_err(|e| fatal(line, format!("cannot read `.include' file `{path}': {e}")))?;
                    let text = super::lexer::strip_block_comments(&text);
                    let included: Vec<PPLine> = text.lines().map(|l| (l.to_string(), line)).collect();
                    match self.process(included, depth + 1) {
                        Ok(lines) => out.extend(lines),
                        Err(PPStop::Exit(lines)) => out.extend(lines),
                        Err(e) => return Err(e),
                    }
                    i += 1;
                }
                Some("endm") => {
                    // A stray `.endm` outside a definition: ignore, like
                    // an unmatched directive would at least not crash.
                    i += 1;
                }
                Some("rept") => {
                    let (count_text, body, end, queued) = self.rept_block(&lines, i, &code, line)?;
                    let count = match self.eval_expr(&count_text, line) {
                        Ok(c) => c,
                        Err(e) => {
                            // A count mentioning numeric labels
                            // (`(662b-661b) / 4`, the alternative-pad
                            // idiom) is only assemblable once label
                            // offsets exist: pass the block through
                            // verbatim for the statement parser, which
                            // defers it to assembly time (Stmt::Rept).
                            if count_has_numref(&count_text, self.mode) {
                                out.extend(lines[i..end].iter().cloned());
                                out.extend(queued);
                                i = end;
                                continue;
                            }
                            return Err(e);
                        }
                    };
                    let mut reps = Vec::new();
                    for _ in 0..count.max(0) {
                        let rep: Vec<PPLine> = body.iter().map(|(text, l)| (text.clone(), *l)).collect();
                        match self.process(rep, depth + 1) {
                            Ok(lines) => reps.extend(lines),
                            Err(PPStop::Exit(lines)) => {
                                reps.extend(lines);
                                break;
                            }
                            Err(e) => return Err(e),
                        }
                    }
                    out.extend(reps);
                    i = end;
                    if !queued.is_empty() {
                        // Statements after a same-line `.endr` rejoin the
                        // stream right after the block.
                        let at = i.min(lines.len());
                        lines.splice(at..at, queued);
                    }
                }
                Some("irp" | "irpc") => {
                    let (header, body, end, queued) = self.irp_block(&lines, i, &code, &word.unwrap(), line)?;
                    let (sym, items) = self.parse_irp(&header, line)?;
                    let mut reps = Vec::new();
                    for item in items {
                        let rep: Vec<PPLine> = body.iter().map(|(text, l)| (substitute(text, &[(sym.clone(), item.clone())], self.counter), *l)).collect();
                        match self.process(rep, depth + 1) {
                            Ok(lines) => reps.extend(lines),
                            Err(PPStop::Exit(lines)) => {
                                reps.extend(lines);
                                break;
                            }
                            Err(e) => return Err(e),
                        }
                    }
                    out.extend(reps);
                    i = end;
                    if !queued.is_empty() {
                        let at = i.min(lines.len());
                        lines.splice(at..at, queued);
                    }
                }
                Some("endr") => {
                    i += 1;
                }
                _ => {
                    // GAS splits statements on top-level `;` before
                    // anything else: a macro call followed by more
                    // statements must not swallow them as arguments.
                    let mut stmts = split_statements(&code, self.mode);
                    // A statement starting with `/` comments out the
                    // rest of the line (`/aad;aam`): drop it and the
                    // statements after it before splitting.
                    if self.mode == LexMode::X86
                        && let Some(end) = stmts.iter().position(|s| s.trim_start().starts_with('/'))
                    {
                        stmts.truncate(end);
                        if stmts.is_empty() {
                            i += 1;
                            continue;
                        }
                    }
                    if stmts.len() > 1 {
                        let rest: Vec<PPLine> = stmts[1..].iter().map(|s| (s.to_string(), line)).collect();
                        let mut first_stmts: Vec<PPLine> = vec![(stmts[0].to_string(), line)];
                        first_stmts.extend(rest);
                        let expanded = self.process(first_stmts, depth)?;
                        out.extend(expanded);
                        i += 1;
                        continue;
                    }
                    let (labels, rest) = split_leading_labels(&code);
                    let rest = rest.trim_start();
                    // A bare prefix statement (`lock; addl` splits into
                    // `lock` + `addl ...`) defers to the next
                    // instruction, even across directives.
                    if !rest.is_empty() && is_bare_prefix(rest) {
                        self.pending_prefix = Some(rest.to_string());
                        i += 1;
                        continue;
                    }
                    // The invocation name ends at whitespace or an
                    // argument-opening paren (`MACRO(a, b)`).
                    let first_len = rest
                        .char_indices()
                        .take_while(|(_, c)| c.is_ascii_alphanumeric() || *c == '_' || *c == '$' || *c == '.')
                        .map(|(k, _)| k)
                        .last()
                        .map(|k| k + 1)
                        .unwrap_or(0);
                    let first = &rest[..first_len];
                    if let Some(def) = self.macros.get(first).cloned() {
                        for label in labels {
                            out.push((format!("{label}:"), line));
                        }
                        // `MACRO(a, b)` parenthesizes the arguments;
                        // `MACRO a, b` leaves them bare.
                        let tail = rest[first_len..].trim();
                        // Parenthesized form (`MACRO(a, b)`) only when
                        // the group spans the whole tail: a leading
                        // `(expr) | more, ...` is a bare argument list
                        // whose first field starts with a paren group
                        // (`update_early_cpu_boot_status (2) | (1 << 8), x0, x1`).
                        let arg_text = match paren_group(tail) {
                            Some((inside, off)) if tail[off..].trim().is_empty() => inside.to_string(),
                            _ => tail.to_string(),
                        };
                        let expanded = self.expand(&def, &arg_text, line, depth)?;
                        out.extend(expanded);
                        i += 1;
                        continue;
                    }
                    if std::env::var_os("GLCC_AS_TRACE").is_some() {
                        eprintln!("AS[{line}]: {code}");
                    }
                    if let Some((name, value)) = assignment(&code).or_else(|| set_directive(&code)) {
                        self.record_set(name, value, line)?;
                    }
                    // Attach a deferred prefix to this statement.
                    let text = if let Some(prefix) = self.pending_prefix.take()
                        && !rest.starts_with('.')
                        && !self.macros.contains_key(rest.split([' ', '\t', '(']).next().unwrap_or(""))
                    {
                        format!("{prefix} {text}")
                    } else {
                        text
                    };
                    if labels.is_empty() {
                        // Pass the untouched line through: the statement
                        // parser handles its own comments and labels.
                        out.push((text, line));
                    } else {
                        // Labels were split off for macro matching; emit
                        // them ahead of the (label-less) remainder.
                        for label in labels {
                            out.push((format!("{label}:"), line));
                        }
                        if !rest.is_empty() {
                            out.push((rest.to_string(), line));
                        }
                    }
                    i += 1;
                }
            }
        }
        Ok(out)
    }

    /// Skip to the line after the matching closer, counting nested
    /// openers. `open` is empty when any `.rept`/`.irp`/`.irpc` opens.
    fn skip_block(&self, lines: &[PPLine], start: usize, open: &str, close: &str) -> usize {
        let mut depth = 1;
        let mut i = start + 1;
        while i < lines.len() {
            let word = first_word(&strip_line_comment(&lines[i].0, self.mode)).unwrap_or_default();
            let is_open = if open.is_empty() {
                matches!(word.as_str(), "rept" | "irp" | "irpc")
            } else {
                word == open.trim_start_matches('.')
            };
            if is_open {
                depth += 1;
            } else if word == close.trim_start_matches('.') {
                depth -= 1;
                if depth == 0 {
                    return i + 1;
                }
            }
            i += 1;
        }
        lines.len()
    }

    /// Collect a `.macro` definition: parameters from the header, body
    /// through the matching `.endm`.
    fn collect_macro(&mut self, lines: &[PPLine], start: usize, line: u32) -> PPResult<CollectedMacro> {
        let header = strip_line_comment(&lines[start].0, self.mode);
        let header = header.trim()[".macro".len()..].trim();
        let mut parts = header.splitn(2, [' ', '\t']);
        // GAS allows a comma after the macro name (`.macro name, p1, p2`).
        let name = parts.next().unwrap_or("").trim().trim_end_matches(',').to_string();
        if name.is_empty() {
            return Err(fatal(line, "`.macro' needs a name"));
        }
        let mut params = Vec::new();
        let mut vararg = false;
        if let Some(rest) = parts.next() {
            for param in split_args(rest) {
                if param.is_empty() {
                    continue;
                }
                // `:req`/`:vararg`/`:green` qualifiers qualify the name
                // (`type:req` binds `	ype`); split at the colon.
                let (param, is_vararg) = match param.strip_suffix(":vararg") {
                    Some(p) => (p.to_string(), true),
                    None => (param.split(':').next().unwrap_or(&param).trim().to_string(), false),
                };
                if is_vararg {
                    vararg = true;
                }
                match param.split_once('=') {
                    Some((name, default)) => params.push((name.trim().to_string(), Some(default.trim().to_string()))),
                    None => params.push((param.trim().to_string(), None)),
                }
            }
        }
        let (body, end) = collect_block(lines, start + 1, ".macro", ".endm", self.mode)?;
        let body: Vec<String> = body.into_iter().map(|(text, _)| text).collect();
        Ok((name, params, vararg, body, end))
    }

    fn expand(&mut self, def: &GasMacro, arg_text: &str, line: u32, depth: usize) -> PPResult<Vec<PPLine>> {
        self.counter += 1;
        // GNU as strips one layer of enclosing double quotes from
        // macro arguments (`ALTERNATIVE "jmp x", ""` substitutes
        // unquoted); directive arguments keep their quotes.
        let args: Vec<String> = split_args(arg_text).into_iter().map(|a| unquote(&a)).collect();
        // Bind keyword arguments first, then positionals to the rest.
        let mut values: Vec<Option<String>> = vec![None; def.params.len()];
        let mut positional = Vec::new();
        for arg in &args {
            if let Some((name, value)) = arg.split_once('=')
                && let Some(slot) = def.params.iter().position(|(p, _)| p == name.trim())
            {
                values[slot] = Some(value.trim().to_string());
                continue;
            }
            positional.push(arg.clone());
        }
        let nparams = values.len();
        let fixed = if def.vararg && nparams > 0 { nparams - 1 } else { nparams };
        // Vararg macros without keyword arguments: split the first
        // fields on whitespace or commas (GAS separates the first
        // arguments either way), and take the raw remainder as the
        // tail. split_args' operator-aware whitespace rule would
        // merge `lea -1` into one field.
        let use_splitter = def.vararg && nparams > 0 && positional.len() == args.len();
        if use_splitter {
            let (fields, tail) = split_first_args(arg_text, fixed);
            for (slot, f) in fields.iter().take(fixed).enumerate() {
                if values[slot].is_none() {
                    values[slot] = Some(unquote(f));
                }
            }
            values[nparams - 1] = Some(tail);
        } else {
            let mut pos = positional.into_iter();
            for value in values.iter_mut().take(fixed) {
                if let Some(arg) = pos.next() {
                    *value = Some(arg);
                }
            }
            let rest: Vec<String> = pos.collect();
            if def.vararg && nparams > 0 {
                if !rest.is_empty() {
                    if values[nparams - 1].is_none() {
                        // The vararg tail is the raw remaining text (its
                        // internal spacing and commas are preserved).
                        values[nparams - 1] = Some(vararg_remainder(arg_text, fixed));
                    } else {
                        return Err(fatal(line, format!("too many macro arguments ({} given, {} expected)", args.len(), def.params.len())));
                    }
                }
            } else if !rest.is_empty() {
                return Err(fatal(line, format!("too many macro arguments ({} given, {} expected)", args.len(), def.params.len())));
            }
        }
        // An unbound parameter without a default is empty (GAS);
        // leaving it raw would leak `\param` into the output.
        let bindings: Vec<(String, String)> = def
            .params
            .iter()
            .zip(values)
            .map(|((name, default), value)| (name.clone(), value.or_else(|| default.clone()).unwrap_or_default()))
            .collect();
        let body: Vec<PPLine> = def.body.iter().map(|text| (substitute(text, &bindings, self.counter), line)).collect();
        match self.process(body, depth + 1) {
            Ok(lines) => Ok(lines),
            Err(PPStop::Exit(lines)) => Ok(lines),
            Err(e) => Err(e),
        }
    }

    fn parse_irp(&self, header: &str, line: u32) -> PPResult<(String, Vec<String>)> {
        let mut parts = split_args(header).into_iter();
        let sym = parts.next().unwrap_or_default();
        if sym.is_empty() {
            return Err(fatal(line, "`.irp' needs a symbol name"));
        }
        Ok((sym, parts.map(|p| unquote(&p)).collect()))
    }

    /// Evaluate a `.if`-family condition. `.ifc`/`.ifnc` compare two
    /// (unquoted) strings; everything else is a numeric expression.
    fn eval_cond(&mut self, name: &str, rest: &str, line: u32) -> PPResult<bool> {
        let result = match name {
            "ifc" => {
                let mut parts = split_args(rest).into_iter();
                let (a, b) = (parts.next().unwrap_or_default(), parts.next().unwrap_or_default());
                unquote(&a) == unquote(&b)
            }
            "ifnc" => {
                let mut parts = split_args(rest).into_iter();
                let (a, b) = (parts.next().unwrap_or_default(), parts.next().unwrap_or_default());
                unquote(&a) != unquote(&b)
            }
            "ifdef" => {
                let sym = rest.trim();
                !sym.is_empty() && self.syms.contains_key(sym)
            }
            "ifndef" => {
                let sym = rest.trim();
                sym.is_empty() || !self.syms.contains_key(sym)
            }
            "ifeq" | "ifne" | "iflt" | "ifle" | "ifgt" | "ifge" => {
                let mut parts = split_args(rest).into_iter();
                let a = self.eval_expr(parts.next().unwrap_or_default().trim(), line)?;
                // One-argument form compares against zero.
                let b = match parts.next() {
                    Some(second) => self.eval_expr(second.trim(), line)?,
                    None => 0,
                };
                match name {
                    "ifeq" => a == b,
                    "ifne" => a != b,
                    "iflt" => a < b,
                    "ifle" => a <= b,
                    "ifgt" => a > b,
                    _ => a >= b,
                }
            }
            "ifb" => split_args(rest).into_iter().next().map(|a| a.trim().is_empty()).unwrap_or(true),
            "ifnb" => !split_args(rest).into_iter().next().map(|a| a.trim().is_empty()).unwrap_or(true),
            _ => self.eval_expr(rest, line)? != 0,
        };
        Ok(result)
    }

    /// Evaluate a constant expression over the preprocessor's own
    /// `.set` symbols (register names count as their GAS numbers).
    fn eval_expr(&self, text: &str, line: u32) -> PPResult<i64> {
        if text.is_empty() {
            return Err(fatal(line, "expected an expression"));
        }
        let g = lex_line(text, self.mode).map_err(|msg| fatal(line, msg))?;
        let mut t = GToks { g: &g, pos: 0 };
        let expr = t.expr(line as usize, &NumLabels::empty()).map_err(|msg| fatal(line, msg))?;
        let expr = fold_here(expr);
        let syms = PPSyms(&self.syms);
        let ctx = EvalCtx {
            cur_sect: 0,
            cur_off: 0,
            syms: &syms,
            optimistic: false,
            unknown_hit: None,
            norvc: false,
            pic: false,
        };
        match expr.eval(&ctx).map_err(|msg| fatal(line, msg))? {
            RValue::Const(v) => Ok(v),
            // `.` reads as offset 0 in the preprocessor's model
            // (`.equiv is_64bit, . > 1` in a fresh section).
            RValue::SectVal { off, .. } => Ok(off),
            _ => Err(fatal(line, "conditional expression is not constant")),
        }
    }

    fn record_set(&mut self, name: &str, value: &str, line: u32) -> PPResult<()> {
        if let Ok(v) = self.eval_expr(value, line) {
            self.syms.insert(name.to_string(), v);
        }
        Ok(())
    }

    /// `.rept` block layout: either a same-line body
    /// (`.rept n ; stmts ; .endr ; tail`, common from macro
    /// expansions) or the usual line-wise block. Returns (count
    /// expression, body, index to resume at, statements after a
    /// same-line `.endr` to re-queue).
    fn rept_block(&self, lines: &[PPLine], i: usize, code: &str, line: u32) -> PPResult<(String, Vec<PPLine>, usize, Vec<PPLine>)> {
        let stmts = split_statements(code, self.mode);
        if let Some(ep) = stmts.iter().position(|s| first_word(s).as_deref() == Some("endr")) {
            let count_text = stmts[0].trim()[".rept".len()..].trim().to_string();
            let body = stmts[1..ep].iter().filter(|s| !s.trim().is_empty()).map(|s| (s.to_string(), line)).collect();
            let after = stmts[ep + 1..].iter().filter(|s| !s.trim().is_empty()).map(|s| (s.to_string(), line)).collect();
            Ok((count_text, body, i + 1, after))
        } else {
            let (body, end) = collect_block(lines, i + 1, "", ".endr", self.mode)?;
            let count_text = code.trim()[".rept".len()..].trim().to_string();
            Ok((count_text, body, end, Vec::new()))
        }
    }

    /// `.irp`/`.irpc` block layout, same split as `rept_block`.
    fn irp_block(&self, lines: &[PPLine], i: usize, code: &str, word: &str, line: u32) -> PPResult<(String, Vec<PPLine>, usize, Vec<PPLine>)> {
        let wlen = word.len() + 1; // the mnemonic plus its leading dot
        let stmts = split_statements(code, self.mode);
        if let Some(ep) = stmts.iter().position(|s| first_word(s).as_deref() == Some("endr")) {
            let header = stmts[0].trim()[wlen..].trim().to_string();
            let body = stmts[1..ep].iter().filter(|s| !s.trim().is_empty()).map(|s| (s.to_string(), line)).collect();
            let after = stmts[ep + 1..].iter().filter(|s| !s.trim().is_empty()).map(|s| (s.to_string(), line)).collect();
            Ok((header, body, i + 1, after))
        } else {
            let (body, end) = collect_block(lines, i + 1, "", ".endr", self.mode)?;
            let header = code.trim()[wlen..].trim().to_string();
            Ok((header, body, end, Vec::new()))
        }
    }
}

/// Symbol table adapter for `.if` evaluation: the preprocessor's
/// `.set` values, plus x86 register names at their GAS numbers (`.if
/// \base == %rsp` compares register codes).
struct PPSyms<'a>(&'a HashMap<String, i64>);

impl SymLookup for PPSyms<'_> {
    fn lookup(&self, name: &str) -> Option<SymbolVal> {
        if let Some(v) = self.0.get(name) {
            return Some(SymbolVal {
                index: 0,
                defined: true,
                seen: true,
                extern_: false,
                sect: None,
                value: *v,
                size: 0,
                global: false,
            });
        }
        let reg = name.strip_prefix('%').unwrap_or(name);
        let value = gas_reg_number(reg).or_else(|| crate::regs::lookup(reg).map(|r| crate::regs::info(r).val as i64))?;
        Some(SymbolVal {
            index: 0,
            defined: true,
            seen: true,
            extern_: false,
            sect: None,
            value,
            size: 0,
            global: false,
        })
    }
}

/// Remove a line's comment tail (`#` in x86 mode), keeping quoted
/// strings intact byte-for-byte. `;` is a statement separator on x86,
/// not a comment, and stays in the code.
fn strip_line_comment(line: &str, mode: LexMode) -> String {
    let bytes = line.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        if c == b'"' || c == b'\'' {
            let quote = c;
            let start = i;
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    i += 2;
                    continue;
                }
                if bytes[i] == quote {
                    i += 1;
                    break;
                }
                i += 1;
            }
            out.push_str(&line[start..i.min(line.len())]);
            continue;
        }
        if c == b';' && mode != LexMode::X86 {
            break;
        }
        if c == b'#' && mode != LexMode::A64 {
            break;
        }
        if mode == LexMode::A64 && c == b'/' && bytes.get(i + 1) == Some(&b'/') {
            break;
        }
        let ch = line[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// The first directive word of a line (without the leading dot), when
/// the line opens with one.
/// The quoted path of a `.include "file"` line.
fn include_path(code: &str, line: u32) -> PPResult<String> {
    let mut chars = code.char_indices();
    let start = chars.find(|(_, c)| *c == '"').map(|(i, _)| i + 1);
    let Some(_start) = start else {
        return Err(fatal(line, "expected a quoted file name for `.include'"));
    };
    let mut path = String::new();
    let mut escaped = false;
    for (_, c) in chars {
        if escaped {
            path.push(c);
            escaped = false;
        } else if c == '\\' {
            escaped = true;
        } else if c == '"' {
            return Ok(path);
        } else {
            path.push(c);
        }
    }
    Err(fatal(line, "unterminated `.include' file name"))
}

/// Whether an expression text mentions a numeric label reference
/// (`662b`): such `.rept` counts cannot evaluate in the preprocessor
/// (label offsets do not exist yet) and defer to assembly time.
fn count_has_numref(text: &str, mode: LexMode) -> bool {
    match lex_line(text, mode) {
        Ok(toks) => toks.iter().any(|t| matches!(t, super::GTok::NumRef(..))),
        Err(_) => false,
    }
}

fn first_word(code: &str) -> Option<String> {
    let trimmed = code.trim_start();
    if !trimmed.starts_with('.') {
        return None;
    }
    let end = trimmed.find(|c: char| c.is_whitespace()).unwrap_or(trimmed.len());
    Some(trimmed[1..end].trim_end().to_string())
}

/// Splits the first `fixed` macro invocation fields on top-level
/// commas OR whitespace (GAS separates the first arguments either
/// way: `addr16 lea -1, %eax` has fields `lea`, `-1`), returning
/// the fields and the raw remaining tail.
fn split_first_args(text: &str, fixed: usize) -> (Vec<String>, String) {
    if fixed == 0 {
        return (Vec::new(), text.trim().to_string());
    }
    let mut fields = Vec::new();
    let mut depth = 0i32;
    let mut in_q: Option<char> = None;
    let mut esc = false;
    let mut cur_start = 0usize;
    let mut i = 0usize;
    let bytes = text.as_bytes();
    while i < bytes.len() {
        let c = bytes[i] as char;
        if esc {
            esc = false;
            i += 1;
            continue;
        }
        if c == '\\' {
            esc = true;
            i += 1;
            continue;
        }
        if let Some(q) = in_q {
            if c == q {
                in_q = None;
            }
            i += 1;
            continue;
        }
        match c {
            '"' | '\'' => in_q = Some(c),
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            ',' | ' ' | '\t' if depth == 0 => {
                let field = text[cur_start..i].trim().to_string();
                if !field.is_empty() || c == ',' {
                    fields.push(field);
                }
                if fields.len() == fixed {
                    let mut rest = text[i..].trim_start();
                    if let Some(stripped) = rest.strip_prefix(',') {
                        rest = stripped.trim_start();
                    }
                    return (fields, rest.to_string());
                }
                // Skip the separator itself, then any whitespace run.
                if (bytes[i] as char) == ',' {
                    i += 1;
                }
                while i < bytes.len() && matches!(bytes[i] as char, ' ' | '\t') {
                    i += 1;
                }
                cur_start = i;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    let field = text[cur_start..].trim().to_string();
    if !field.is_empty() {
        fields.push(field);
    }
    (fields, String::new())
}

/// The raw text after the first `fixed` top-level comma-separated
/// fields of a macro invocation (the `:vararg` tail).
fn vararg_remainder(text: &str, fixed: usize) -> String {
    if fixed == 0 {
        return text.trim().to_string();
    }
    // Locate the end of the `fixed`-th argument using the same
    // separator rules as split_args (commas and separating
    // whitespace at depth 0), then take the raw remainder.
    let chars: Vec<char> = text.chars().collect();
    let is_op = |c: char| matches!(c, '|' | '&' | '^' | '+' | '-' | '*' | '/' | '%' | '<' | '>' | '!' | '=' | '?' | ':' | '~');
    let mut sep = vec![false; chars.len()];
    let mut depth = 0u32;
    let mut in_str = false;
    let mut quote = ' ';
    for i in 0..chars.len() {
        let c = chars[i];
        if in_str {
            if c == quote {
                in_str = false;
            }
            continue;
        }
        match c {
            '"' | '\'' => {
                in_str = true;
                quote = c;
            }
            '(' | '[' => depth += 1,
            ')' | ']' => depth = depth.saturating_sub(1),
            c if depth == 0 && (c == ' ' || c == '\t') => {
                let prev = chars[..i].iter().rposition(|c| *c != ' ' && *c != '\t').map(|j| chars[j]);
                let next = chars[i + 1..].iter().find(|c| **c != ' ' && **c != '\t').copied();
                sep[i] = !prev.is_some_and(is_op) && !next.is_some_and(is_op);
            }
            _ => {}
        }
    }
    let byte_at = |ci: usize| -> usize { text.char_indices().nth(ci).map(|(b, _)| b).unwrap_or(text.len()) };
    let mut depth = 0u32;
    let mut in_str = false;
    let mut quote = ' ';
    let mut cur_nonempty = false;
    let mut completed = 0usize;
    for (i, c) in chars.iter().enumerate() {
        if in_str {
            if *c == quote {
                in_str = false;
            }
            continue;
        }
        match c {
            '"' | '\'' => {
                in_str = true;
                quote = *c;
                cur_nonempty = true;
            }
            '(' | '[' => {
                depth += 1;
                cur_nonempty = true;
            }
            ')' | ']' => {
                depth = depth.saturating_sub(1);
                cur_nonempty = true;
            }
            ',' if depth == 0 => {
                completed += 1;
                cur_nonempty = false;
                if completed == fixed {
                    let rest = text[byte_at(i)..].trim_start();
                    return rest.strip_prefix(',').unwrap_or(rest).trim_start().to_string();
                }
            }
            _c if depth == 0 && sep[i] => {
                if cur_nonempty {
                    completed += 1;
                    cur_nonempty = false;
                    if completed == fixed {
                        return text[byte_at(i)..].trim_start().to_string();
                    }
                }
            }
            c if !c.is_whitespace() => {
                cur_nonempty = true;
            }
            _ => {}
        }
    }
    text.trim().to_string()
}

/// Split macro arguments on commas and on separating whitespace, outside
/// quotes and bracketing punctuation. Whitespace adjacent to an
/// expression operator is part of the argument (GAS keeps
/// `type=(1 | 2) | 3` together while `movzbl (%rax)` has two words).
fn split_args(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let is_op = |c: char| matches!(c, '|' | '&' | '^' | '+' | '-' | '*' | '/' | '%' | '<' | '>' | '!' | '=' | '?' | ':' | '~');
    let mut sep = vec![false; chars.len()];
    let mut depth = 0u32;
    let mut in_str = false;
    let mut quote = ' ';
    for i in 0..chars.len() {
        let c = chars[i];
        if in_str {
            if c == quote {
                in_str = false;
            }
            continue;
        }
        match c {
            '"' | '\'' => {
                in_str = true;
                quote = c;
            }
            '(' | '[' => depth += 1,
            ')' | ']' => depth = depth.saturating_sub(1),
            c if depth == 0 && (c == ' ' || c == '\t') => {
                let prev = chars[..i].iter().rposition(|c| *c != ' ' && *c != '\t').map(|j| chars[j]);
                let next = chars[i + 1..].iter().find(|c| **c != ' ' && **c != '\t').copied();
                sep[i] = !prev.is_some_and(is_op) && !next.is_some_and(is_op);
            }
            _ => {}
        }
    }
    let mut args = Vec::new();
    let mut cur = String::new();
    let mut depth = 0u32;
    let mut in_str = false;
    let mut quote = ' ';
    for (i, c) in chars.into_iter().enumerate() {
        if in_str {
            cur.push(c);
            if c == quote {
                in_str = false;
            }
            continue;
        }
        match c {
            '"' | '\'' => {
                in_str = true;
                quote = c;
                cur.push(c);
            }
            '(' | '[' => {
                depth += 1;
                cur.push(c);
            }
            ')' | ']' => {
                depth = depth.saturating_sub(1);
                cur.push(c);
            }
            ',' if depth == 0 => {
                args.push(cur.trim().to_string());
                cur.clear();
            }
            _c if depth == 0 && sep[i] => {
                if !cur.trim().is_empty() {
                    args.push(cur.trim().to_string());
                    cur.clear();
                }
            }
            c => cur.push(c),
        }
    }
    if !cur.trim().is_empty() {
        args.push(cur.trim().to_string());
    }
    args
}

/// A parenthesized group at the start of `text`: the contents and the
/// offset just past the closing paren.
fn paren_group(text: &str) -> Option<(&str, usize)> {
    if !text.starts_with('(') {
        return None;
    }
    let bytes = text.as_bytes();
    let mut depth = 0u32;
    let mut i = 0;
    let mut in_str = false;
    let mut quote = ' ';
    while i < bytes.len() {
        let c = bytes[i] as char;
        if in_str {
            if c == quote {
                in_str = false;
            }
        } else {
            match c {
                '"' | '\'' => {
                    in_str = true;
                    quote = c;
                }
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some((&text[1..i], i + 1));
                    }
                }
                _ => {}
            }
        }
        i += 1;
    }
    None
}

/// Strip one layer of surrounding quotes (`.ifc` operands).
fn unquote(text: &str) -> String {
    let text = text.trim();
    if text.len() >= 2 && (text.starts_with('"') && text.ends_with('"') || text.starts_with('\'') && text.ends_with('\'')) {
        text[1..text.len() - 1].to_string()
    } else {
        text.to_string()
    }
}

/// Expand `\param`, `\@` (invocation counter), and `\()` in a macro
/// body line. Longest parameter name wins, and a name must end at a
/// non-identifier boundary.
fn substitute(text: &str, bindings: &[(String, String)], counter: u64) -> String {
    if !text.contains('\\') {
        return text.to_string();
    }
    let mut names: Vec<&(String, String)> = bindings.iter().collect();
    names.sort_by_key(|a| std::cmp::Reverse(a.0.len()));
    let mut out = String::with_capacity(text.len());
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != b'\\' {
            out.push(text[i..].chars().next().unwrap());
            i += text[i..].chars().next().unwrap().len_utf8();
            continue;
        }
        if i + 1 < bytes.len() && bytes[i + 1] == b'(' {
            // `\(` ... `)` paste group: delimiters are eaten, the
            // content is emitted verbatim.
            i += 2;
            let mut depth = 1i32;
            while i < bytes.len() && depth > 0 {
                if bytes[i] == b'\\' && i + 1 < bytes.len() && bytes[i + 1] == b'(' {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'(' {
                    depth += 1;
                    out.push('(');
                    i += 1;
                } else if bytes[i] == b')' {
                    depth -= 1;
                    if depth > 0 {
                        out.push(')');
                    }
                    i += 1;
                } else {
                    let c = text[i..].chars().next().unwrap();
                    out.push(c);
                    i += c.len_utf8();
                }
            }
            continue;
        }
        if i + 1 < bytes.len() && bytes[i + 1] == b'@' {
            out.push_str(&counter.to_string());
            i += 2;
            continue;
        }
        // `\ name`: whitespace between the backslash and a parameter
        // name is eaten and the parameter still substitutes (the
        // C-preprocessor-inserted-space idiom `*\ callee`).
        let after_ws = text[i + 1..].chars().take_while(|c| *c == ' ' || *c == '\t').map(|c| c.len_utf8()).sum::<usize>();
        let rest = &text[i + 1 + after_ws..];
        let name_len = rest
            .char_indices()
            .take_while(|(_, c)| c.is_ascii_alphanumeric() || *c == '_')
            .map(|(k, _)| k)
            .last()
            .map(|k| k + 1)
            .unwrap_or(0);
        let candidate = &rest[..name_len];
        if let Some((_, value)) = names.iter().find(|(name, _)| name.as_str() == candidate) {
            out.push_str(value);
            i += 1 + after_ws + name_len;
        } else if name_len == 0 && i + 1 < bytes.len() {
            // A backslash before a non-alphanumeric quotes it
            // literally (`\ `, `\)`, `\\`).
            let c = text[i + 1..].chars().next().unwrap();
            out.push(c);
            i += 1 + c.len_utf8();
        } else {
            out.push('\\');
            i += 1;
        }
    }
    out
}

/// Split leading `label:` pairs off a line, textually (idents and
/// numeric labels; `%gs:`-style prefixes never match).
fn split_leading_labels(code: &str) -> (Vec<String>, &str) {
    let mut labels = Vec::new();
    let mut rest = code;
    loop {
        let trimmed = rest.trim_start();
        let end = trimmed
            .char_indices()
            .take_while(|(_, c)| c.is_ascii_alphanumeric() || *c == '_' || *c == '.' || *c == '$')
            .map(|(k, _)| k)
            .last()
            .map(|k| k + 1)
            .unwrap_or(0);
        if end == 0 {
            break;
        }
        let name = &trimmed[..end];
        if !name.bytes().all(|c| c.is_ascii_digit()) && !name.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_' || c == '.') {
            break;
        }
        let after = trimmed[end..].trim_start();
        if !after.starts_with(':') {
            break;
        }
        labels.push(name.to_string());
        rest = &after[1..];
    }
    (labels, rest)
}

/// Whether the statement is a lone instruction prefix.
fn is_bare_prefix(stmt: &str) -> bool {
    matches!(
        stmt.trim_end_matches([';', ' ', '\t']),
        "lock" | "rep" | "repe" | "repz" | "repne" | "repnz" | "bnd" | "xacquire" | "xrelease"
    )
}

/// `sym = expr` assignment (the `.set` alias), recognized textually
/// after label stripping.
fn assignment(code: &str) -> Option<(&str, &str)> {
    let (labels, rest) = split_leading_labels(code);
    let _ = labels;
    let rest = rest.trim_start();
    let end = rest
        .char_indices()
        .take_while(|(_, c)| c.is_ascii_alphanumeric() || *c == '_' || *c == '.' || *c == '$')
        .map(|(k, _)| k)
        .last()
        .map(|k| k + 1)
        .unwrap_or(0);
    if end == 0 {
        return None;
    }
    let name = &rest[..end];
    let after = rest[end..].trim_start();
    let value = after.strip_prefix('=')?.trim_start();
    if value.is_empty() {
        return None;
    }
    Some((name, value))
}

/// `.set sym, expr` / `.equ sym, expr`: the same symbol definition as
/// `sym = expr`, which GAS also allows to be redefined.
fn set_directive(code: &str) -> Option<(&str, &str)> {
    let (_, rest) = split_leading_labels(code);
    let rest = rest.trim_start();
    let rest = rest
        .strip_prefix(".equiv")
        .or_else(|| rest.strip_prefix(".eqv"))
        .or_else(|| rest.strip_prefix(".equ"))
        .or_else(|| rest.strip_prefix(".set"))?;
    if !rest.starts_with([' ', '\t']) {
        return None;
    }
    let rest = rest.trim_start();
    let end = rest
        .char_indices()
        .take_while(|(_, c)| c.is_ascii_alphanumeric() || *c == '_' || *c == '.' || *c == '$')
        .map(|(k, _)| k)
        .last()
        .map(|k| k + 1)
        .unwrap_or(0);
    if end == 0 {
        return None;
    }
    let name = &rest[..end];
    let value = rest[end..].trim_start().strip_prefix(',')?.trim_start();
    if value.is_empty() {
        return None;
    }
    Some((name, value))
}

/// Collect the lines between `open`'s matching `close`, counting
/// nested opens. `open` empty means any `.rept`/`.irp`/`.irpc`.
fn collect_block(lines: &[PPLine], start: usize, open: &str, close: &str, mode: LexMode) -> PPResult<(Vec<PPLine>, usize)> {
    let mut depth = 1u32;
    let mut body = Vec::new();
    let mut i = start;
    while i < lines.len() {
        let word = first_word(&strip_line_comment(&lines[i].0, mode)).unwrap_or_default();
        let is_open = if open.is_empty() {
            matches!(word.as_str(), "rept" | "irp" | "irpc")
        } else {
            word == open.trim_start_matches('.')
        };
        if is_open {
            depth += 1;
        } else if word == close.trim_start_matches('.') {
            depth -= 1;
            if depth == 0 {
                return Ok((body, i + 1));
            }
        }
        body.push(lines[i].clone());
        i += 1;
    }
    let (_, line) = lines.last().cloned().unwrap_or_default();
    Err(fatal(line, format!("missing `.{}`", close.trim_start_matches('.'))))
}
