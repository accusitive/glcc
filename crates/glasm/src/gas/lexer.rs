//! Line lexer and the token type shared by every GAS architecture.

use super::LexMode;

// ---------------------------------------------------------------------
// Lexer
// ---------------------------------------------------------------------

/// GAS accepts C-style `/* ... */` block comments, which span lines and
/// so cannot be handled by the per-line lexer. Strip them before
/// splitting into lines, keeping newlines so line numbers survive.
/// Quoted strings are left untouched; `//` is only a comment in AArch64
/// mode (on x86 it is division) and stays with the line lexer.
pub(crate) fn strip_block_comments(src: &str) -> String {
    if !src.contains("/*") {
        return src.to_string();
    }
    let mut out = String::with_capacity(src.len());
    let mut chars = src.chars().peekable();
    #[derive(PartialEq)]
    enum S {
        Code,
        Block,
        Str(char),
    }
    let mut state = S::Code;
    while let Some(c) = chars.next() {
        match state {
            S::Code => {
                if c == '/' && chars.peek() == Some(&'*') {
                    chars.next();
                    state = S::Block;
                    out.push(' ');
                } else if c == '"' || c == '\'' {
                    state = S::Str(c);
                    out.push(c);
                } else {
                    out.push(c);
                }
            }
            S::Block => {
                if c == '*' && chars.peek() == Some(&'/') {
                    chars.next();
                    state = S::Code;
                } else if c == '\n' {
                    out.push('\n');
                }
            }
            S::Str(q) => {
                out.push(c);
                if c == '\\' && chars.peek().is_some() {
                    out.push(chars.next().unwrap());
                } else if c == q {
                    state = S::Code;
                }
            }
        }
    }
    out
}

#[derive(Clone, Debug, PartialEq)]
pub enum GTok {
    Ident(String),
    Int(i64),
    /// A floating-point literal (only `.float`/`.double`/`.tfloat`
    /// data directives accept it).
    Float(f64),
    /// A `0x:` hex bit pattern for float data directives: the value
    /// and its written digit count (the pattern is left-aligned to
    /// the directive's width).
    FloatBits(u128, u8),
    /// A literal wider than 64 bits (only `.octa` accepts it).
    BigInt(u128),
    /// Numeric local label reference: `1b` / `1f`.
    NumRef(u32, bool),
    Str(Vec<u8>),
    Reg(String),
    Punct(&'static str),
    /// `$` immediate marker.
    Imm,
    Star,
}

pub(crate) fn lex_line(line: &str, mode: LexMode) -> Result<Vec<GTok>, String> {
    let b = line.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        match c {
            b';' => break, // statement separator (already split, but be safe)
            b'#' => match mode {
                LexMode::A64 => {
                    out.push(GTok::Imm);
                    i += 1;
                }
                _ => break, // comment
            },
            b'/' if b.get(i + 1) == Some(&b'/') => break,
            b'$' => {
                if mode != LexMode::X86 {
                    return Err("unexpected character `$'".to_string());
                }
                out.push(GTok::Imm);
                i += 1;
            }
            b'%' => {
                if mode == LexMode::A64 {
                    // AArch64 has no `%` registers; `%ident` appears in
                    // ignored directives (`.type foo,%function`).
                    i += 1;
                    let start = i;
                    while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                        i += 1;
                    }
                    if start == i {
                        return Err("unexpected character `%'".to_string());
                    }
                    out.push(GTok::Ident(line[start..i].to_string()));
                    continue;
                }
                i += 1;
                // GAS skips whitespace between `%` and the register name
                // (kernel macros expand to `x (%rip)` with a space).
                while i < b.len() && (b[i] == b' ' || b[i] == b'\t') {
                    i += 1;
                }
                let start = i;
                while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                    i += 1;
                }
                if start == i {
                    return Err("expected register name after `%'".into());
                }
                let mut name = line[start..i].to_ascii_lowercase();
                // %st(N) / %st — x87 stack registers.
                if name == "st" {
                    let save = i;
                    if i < b.len() && b[i] == b'(' {
                        let close = line[i..].find(')').ok_or("unclosed %st(")?;
                        let n = &line[i + 1..i + close];
                        name = format!("st{n}");
                        i += close + 1;
                    } else {
                        i = save;
                        name = "st0".into();
                    }
                }
                out.push(GTok::Reg(name));
            }
            b'"' | b'\'' => {
                let (bytes, len) = lex_string(line, i)?;
                out.push(GTok::Str(bytes));
                i += len;
            }
            b'0'..=b'9' => {
                let start = i;
                while i < b.len() {
                    // An exponent sign belongs to the number
                    // (`1.5e-3`); a lone `-` still separates. Hex/binary
                    // literals have no exponent: `0x0ffffe-4` is two
                    // tokens, not one number.
                    let hexish = matches!(b.get(start + 1), Some(b'x' | b'X' | b'b' | b'B'));
                    if (b[i] == b'+' || b[i] == b'-') && i > start && !hexish && matches!(b[i - 1], b'e' | b'E') {
                        i += 1;
                        continue;
                    }
                    if b[i].is_ascii_alphanumeric() || b[i] == b'.' {
                        i += 1;
                        continue;
                    }
                    break;
                }
                let text = &line[start..i];
                // `0x:HEX` float bit-pattern literal (also `0h:`/`0b:`).
                if matches!(text, "0x" | "0X" | "0h" | "0H" | "0b" | "0B") && b.get(i) == Some(&b':') {
                    let hstart = i + 1;
                    let mut j = hstart;
                    while j < b.len() && b[j].is_ascii_hexdigit() {
                        j += 1;
                    }
                    let hex = &line[hstart..j];
                    if !hex.is_empty() {
                        let v = u128::from_str_radix(hex, 16).unwrap_or(0);
                        out.push(GTok::FloatBits(v, hex.len() as u8));
                        i = j;
                        continue;
                    }
                }
                // `1b`/`1f` (and `42b`/`42f`) numeric local label
                // references; GNU as allows any number of digits.
                if let Some(rest) = text.strip_suffix(['b', 'f'])
                    && !rest.is_empty()
                    && rest.bytes().all(|c| c.is_ascii_digit())
                    && let Ok(digit) = rest.parse::<u32>()
                {
                    out.push(GTok::NumRef(digit, text.ends_with('f')));
                    continue;
                }
                if text.starts_with("1to") && text.len() > 3 && text[3..].bytes().all(|b| b.is_ascii_digit()) {
                    out.push(GTok::Ident(text.to_string()));
                    continue;
                }
                if let Some(v) = gas_parse_number(text) {
                    out.push(GTok::Int(v));
                } else if !text.starts_with("0x")
                    && (text.contains('.') || text.bytes().any(|c| c == b'e' || c == b'E'))
                    && let Ok(v) = text.parse::<f64>()
                {
                    out.push(GTok::Float(v));
                } else {
                    // A literal wider than 64 bits: only `.octa`
                    // consumes it (BigInt carries the raw value).
                    let v = gas_parse_wide_number(text).ok_or_else(|| format!("invalid number `{text}'"))?;
                    out.push(GTok::BigInt(v));
                }
            }
            b'{' => {
                out.push(GTok::Punct("{"));
                i += 1;
            }
            b'}' => {
                out.push(GTok::Punct("}"));
                i += 1;
            }
            b'(' => {
                out.push(GTok::Punct("("));
                i += 1;
            }
            b')' => {
                out.push(GTok::Punct(")"));
                i += 1;
            }
            b'[' | b']' => {
                out.push(GTok::Punct(if c == b'[' { "[" } else { "]" }));
                i += 1;
            }
            b',' => {
                out.push(GTok::Punct(","));
                i += 1;
            }
            b'*' => {
                out.push(GTok::Star);
                i += 1;
            }
            b'+' | b'-' | b'/' | b'|' | b'&' | b'^' | b'~' | b'!' | b'<' | b'>' | b':' | b'=' => {
                // Two-character operators (`==`, `!=`, `<=`, `>=`, `&&`,
                // `||`) matter for `.if`/`.skip` expressions.
                let two: Option<&'static str> = match c {
                    b'<' if b.get(i + 1) == Some(&b'>') => Some("!="),
                    b'=' if b.get(i + 1) == Some(&b'=') => Some("=="),
                    b'!' if b.get(i + 1) == Some(&b'=') => Some("!="),
                    b'<' if b.get(i + 1) == Some(&b'=') => Some("<="),
                    b'>' if b.get(i + 1) == Some(&b'=') => Some(">="),
                    b'&' if b.get(i + 1) == Some(&b'&') => Some("&&"),
                    b'|' if b.get(i + 1) == Some(&b'|') => Some("||"),
                    _ => None,
                };
                if let Some(p) = two {
                    out.push(GTok::Punct(p));
                    i += 2;
                    continue;
                }
                if c == b'<' && i + 1 < b.len() && b[i + 1] == b'<' {
                    out.push(GTok::Punct("<<"));
                    i += 2;
                    continue;
                }
                if c == b'>' && i + 1 < b.len() && b[i + 1] == b'>' {
                    out.push(GTok::Punct(">>"));
                    i += 2;
                    continue;
                }
                if c == b'/' && i + 1 < b.len() && b[i + 1] == b'/' {
                    // GAS treats `//` as an operator; keep it simple.
                    out.push(GTok::Punct("/"));
                    i += 2;
                    continue;
                }
                let p: &'static str = match c {
                    b'+' => "+",
                    b'-' => "-",
                    b'/' => "/",
                    b'|' => "|",
                    b'&' => "&",
                    b'^' => "^",
                    b'~' => "~",
                    b'!' => "!",
                    b'<' => "<",
                    b'>' => ">",
                    b':' => ":",
                    b'=' => "=",
                    _ => unreachable!(),
                };
                out.push(GTok::Punct(p));
                i += 1;
            }
            _ if is_ident_start(c) || c == b'@' => {
                // Leading-dot float literals (`.0001`, `.5e2`).
                if c == b'.' && b.get(i + 1).is_some_and(|d| d.is_ascii_digit()) {
                    let start = i;
                    i += 1;
                    while i < b.len() {
                        if (b[i] == b'+' || b[i] == b'-') && matches!(b[i - 1], b'e' | b'E') {
                            i += 1;
                            continue;
                        }
                        if b[i].is_ascii_alphanumeric() || b[i] == b'.' {
                            i += 1;
                            continue;
                        }
                        break;
                    }
                    let text = &line[start..i];
                    match text.parse::<f64>() {
                        Ok(v) => out.push(GTok::Float(v)),
                        Err(_) => out.push(GTok::Ident(text.to_string())),
                    }
                    continue;
                }
                let start = i;
                i += 1;
                while i < b.len()
                    && (b[i].is_ascii_alphanumeric() || b[i] == b'_' || b[i] == b'.' || (mode == LexMode::Riscv && b[i] == b'$'))
                {
                    i += 1;
                }
                out.push(GTok::Ident(line[start..i].to_string()));
            }
            _ => return Err(format!("unexpected character `{}'", c as char)),
        }
    }
    Ok(out)
}

fn is_ident_start(c: u8) -> bool {
    c.is_ascii_alphabetic() || c == b'_' || c == b'.'
}

fn gas_parse_number(text: &str) -> Option<i64> {
    let (radix, digits) = gas_number_radix(text);
    // Wrap like GNU as: 0xfffffffffffff7ff is -2049.
    u64::from_str_radix(digits, radix).ok().map(|v| v as i64)
}

/// A literal wider than 64 bits (`.octa 0x...`); digits only.
fn gas_parse_wide_number(text: &str) -> Option<u128> {
    let (radix, digits) = gas_number_radix(text);
    u128::from_str_radix(digits, radix).ok()
}

fn gas_number_radix(text: &str) -> (u32, &str) {
    if let Some(h) = text.strip_prefix("0x").or(text.strip_prefix("0X")) {
        (16, h)
    } else if let Some(h) = text.strip_prefix("0b").or(text.strip_prefix("0B")) {
        (2, h)
    } else if let Some(h) = text.strip_prefix("0o").or(text.strip_prefix("0O")) {
        (8, h)
    } else if text.len() > 1 && text.starts_with('0') {
        (8, &text[1..])
    } else {
        (10, text)
    }
}

/// Lexes a quoted string starting at `at`, handling GAS backslash
/// escapes. Returns the bytes and total length consumed.
fn lex_string(line: &str, at: usize) -> Result<(Vec<u8>, usize), String> {
    let b = line.as_bytes();
    let quote = b[at];
    let mut i = at + 1;
    let mut out = Vec::new();
    while i < b.len() && b[i] != quote {
        if b[i] == b'\\' && i + 1 < b.len() {
            i += 1;
            let c = b[i];
            match c {
                b'n' => out.push(b'\n'),
                b't' => out.push(b'\t'),
                b'r' => out.push(b'\r'),
                b'0' => out.push(0),
                b'\\' => out.push(b'\\'),
                b'"' => out.push(b'"'),
                b'\'' => out.push(b'\''),
                b'a' => out.push(7),
                b'b' => out.push(8),
                b'f' => out.push(12),
                b'v' => out.push(11),
                b'x' => {
                    let mut v = 0u32;
                    let mut n = 0;
                    while n < 2 && i + 1 + n < b.len() && (b[i + 1 + n] as char).is_ascii_hexdigit() {
                        v = v * 16 + (b[i + 1 + n] as char).to_digit(16).unwrap();
                        n += 1;
                    }
                    if n == 0 {
                        return Err("invalid \\x escape".into());
                    }
                    out.push(v as u8);
                    i += n;
                }
                other => out.push(other),
            }
            i += 1;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    if i >= b.len() {
        return Err("unterminated string".into());
    }
    Ok((out, i - at + 1))
}

/// Splits on `;` outside string literals and comments. `;` inside a
/// `#`/`//` comment is comment text (GAS: `movl %eax,%ebx # a; b`), so
/// the scan stops at the comment start for the active dialect.
pub(crate) fn split_statements(line: &str, mode: LexMode) -> Vec<&str> {
    let b = line.as_bytes();
    let mut parts = Vec::new();
    let mut start = 0;
    let mut i = 0;
    // Parens group macro-call arguments: a `;` inside them (from a
    // substituted argument that itself carried statements) stays put.
    let mut depth = 0u32;
    while i < b.len() {
        match b[i] {
            b'#' if mode != LexMode::A64 => break,
            b'/' if b.get(i + 1) == Some(&b'/') => break,
            b'(' | b'[' => depth += 1,
            b')' | b']' => depth = depth.saturating_sub(1),
            b'"' | b'\'' => {
                i += 1;
                while i < b.len() && b[i] != b'"' && b[i] != b'\'' {
                    if b[i] == b'\\' {
                        i += 1;
                    }
                    i += 1;
                }
            }
            b';' if depth == 0 => {
                parts.push(&line[start..i]);
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    parts.push(&line[start..]);
    parts
}
