//! Token spelling and C-string/header escaping helpers shared by the
//! expander, diagnostics, and `#pragma`/`#line` handling.

use glcc_frontend::lexer::{Interner, PpToken};

use crate::expand::Tok;

/// Human rendering of one token for diagnostics.
pub(crate) fn show_tok(t: &Tok, interner: &Interner) -> String {
    match t.tok {
        PpToken::Ident(sym) | PpToken::PpNumber(sym) | PpToken::Str(sym) | PpToken::Char(sym) => interner.resolve(sym).unwrap_or("?").to_string(),
        PpToken::Punct(p) => p.as_str().to_string(),
        PpToken::Ws(_) => " ".to_string(),
        PpToken::Directive => "#".to_string(),
        PpToken::Other(c) => c.to_string(),
    }
}

/// Body of a string literal with its quotes stripped: `\"` becomes `"`
/// and `\\` becomes `\` (C11 6.10.6 destringizing); other escapes are
/// kept verbatim.
pub(crate) fn unescape_string_body(raw: &str) -> String {
    let body = raw.strip_prefix('"').and_then(|s| s.strip_suffix('"')).unwrap_or(raw);
    let mut out = String::new();
    let mut chars = body.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

pub(crate) fn quoted_display(display: &str) -> String {
    let mut s = String::with_capacity(display.len() + 2);
    s.push('"');
    for c in display.chars() {
        if c == '\\' {
            s.push_str("\\\\");
        } else if c == '"' {
            s.push_str("\\\"");
        } else {
            s.push(c);
        }
    }
    s.push('"');
    s
}

pub(crate) fn unescape_header(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars();
    while let Some(c) = it.next() {
        if c == '\\' {
            if let Some(e) = it.next() {
                out.push(e);
            }
        } else {
            out.push(c);
        }
    }
    out
}
