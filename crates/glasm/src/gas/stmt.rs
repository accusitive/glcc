//! Statement parsing: labels, assignments, directives, and the
//! token cursor the operand parsers share.

use super::GTok;
use super::LexMode;
use super::cursor::{GToks, eval_expr_toks, numeric_ref_name};
use super::directive::parse_directive;
use super::labels::NumLabels;
use super::lexer::lex_line;
use super::x86::{is_far_mnemonic, parse_ljmp};
use crate::arch::Arch;
use crate::expr::Expr;
use crate::insn::{DataItem, Stmt};
use crate::parse::Tok;

/// `.set name, %reg` register aliases (GAS lets an aliased name stand
/// in for the register in any operand position).
pub type RegAliases = std::collections::HashMap<String, i32>;

/// Current `.set`/`.equ` definitions (position-sensitive), for
/// Intel-mode constant immediates and bracket expansions.
pub type EquDefs = std::collections::HashMap<String, Expr>;

pub(crate) fn parse_line(
    line: &str,
    line_no: u32,
    lineno: usize,
    numlabels: &NumLabels,
    arch: Arch,
    aliases: &RegAliases,
    equ_defs: &EquDefs,
    intel: bool,
    noprefix: bool,
    arch_name: &str,
    bits: u8,
    gcc16: bool,
) -> Result<Vec<Stmt>, String> {
    let g = lex_line(line, LexMode::for_arch(arch))?;
    let mut i = 0;
    let mut out = Vec::new();

    // Labels: `name:` and numeric `N:`.
    loop {
        match g.get(i) {
            Some(GTok::Ident(name)) if g.get(i + 1) == Some(&GTok::Punct(":")) => {
                out.push(Stmt::Label(name.clone(), line_no));
                i += 2;
            }
            Some(GTok::Int(digit)) if *digit >= 0 && u32::try_from(*digit).is_ok() && g.get(i + 1) == Some(&GTok::Punct(":")) => {
                let name = numlabels.def_on_line(lineno, *digit as u32).ok_or("internal: numeric label not scanned")?.to_string();
                out.push(Stmt::Label(name, line_no));
                i += 2;
            }
            _ => break,
        }
    }

    if i >= g.len() {
        return Ok(out);
    }

    // `symbol = expression` assignment (the `.set` alias).
    if let (Some(GTok::Ident(name)), Some(GTok::Punct("="))) = (g.get(i), g.get(i + 1)) {
        let mut t = GToks { g: &g, pos: i + 2 };
        let value = t.expr(lineno, numlabels)?;
        out.push(Stmt::Set {
            name: name.clone(),
            value,
            line: line_no,
        });
        return Ok(out);
    }

    // `name .req reg` (ARM GAS register alias form).
    if let (Some(GTok::Ident(name)), Some(GTok::Ident(dir))) = (g.get(i), g.get(i + 1))
        && dir == ".req"
    {
        let regname = match g.get(i + 2) {
            Some(GTok::Ident(r)) => r.clone(),
            Some(GTok::Reg(r)) => r.clone(),
            _ => return Err("expected register after `.req'".into()),
        };
        out.push(Stmt::Set {
            name: name.clone(),
            value: Expr::Sym(regname),
            line: line_no,
        });
        return Ok(out);
    }

    match &g[i] {
        GTok::Ident(word) if word.starts_with('.') => {
            out.push(parse_directive(&g[i..], line_no, lineno, numlabels, arch, intel, bits)?);
        }
        GTok::Ident(word) if !intel && is_far_mnemonic(word) => {
            out.extend(parse_ljmp(&g[i..], line_no, lineno, numlabels, bits, gcc16, noprefix, arch_name, equ_defs)?);
        }
        _ => {
            if intel && arch == Arch::X86_64 {
                out.push(super::parse_intel_insn(&g[i..], line_no, lineno, numlabels, aliases, equ_defs, bits, gcc16, arch_name)?);
            } else {
                out.push(crate::arch::parse_gas_insn(
                    arch,
                    &g[i..],
                    line_no,
                    lineno,
                    numlabels,
                    aliases,
                    noprefix,
                    arch_name,
                    bits,
                    equ_defs,
                )?);
            }
        }
    }
    Ok(out)
}

/// Wrapper over GAS tokens for operand/directive parsing.
impl GToks<'_> {
    pub(crate) fn strings(&mut self) -> Result<Vec<DataItem>, String> {
        let mut out = Vec::new();
        loop {
            match self.bump() {
                Some(GTok::Str(bytes)) => out.push(DataItem::Str(bytes.clone())),
                _ => return Err("expected string literal".into()),
            }
            if !self.eat_punct(",") {
                break;
            }
        }
        Ok(out)
    }

    /// Parses an expression in GAS syntax into the shared Expr AST.
    pub(crate) fn expr(&mut self, lineno: usize, numlabels: &NumLabels) -> Result<Expr, String> {
        self.expr_ex(lineno, numlabels, true)
    }

    /// `parens` off keeps `(` out of the expression (memory operands:
    /// `disp(base,index,scale)`), on treats parens as grouping
    /// (directive arguments).
    pub(crate) fn expr_ex(&mut self, lineno: usize, numlabels: &NumLabels, parens: bool) -> Result<Expr, String> {
        let depth_of = |g: &[GTok], start: usize| -> usize {
            // Consume tokens that belong to an expression: idents, ints,
            // numeric label refs, and arithmetic punctuation.
            // Parentheses are memory-operand syntax, not grouping:
            // displacement expressions run until one or a comma.
            let mut end = start;
            while end < g.len() {
                match &g[end] {
                    GTok::Ident(_)
                    | GTok::Str(_)
                    | GTok::Int(_)
                    | GTok::NumRef(..)
                    // Registers appear in `.if` comparisons
                    // (`.if \base == %rsp`); they resolve to their GAS
                    // numbers in the preprocessor's symbol lookup.
                    | GTok::Reg(_)
                    // `*` lexes as Star; mid-expression it is
                    // multiplication (the leading indirect position is
                    // consumed before expr runs).
                    | GTok::Star
                    | GTok::Punct("+")
                    | GTok::Punct("-")
                    | GTok::Punct("*")
                    | GTok::Punct("/")
                    | GTok::Punct("|")
                    | GTok::Punct("&")
                    | GTok::Punct("^")
                    | GTok::Punct("~")
                    | GTok::Punct("!")
                    | GTok::Punct("<")
                    | GTok::Punct("<=")
                    | GTok::Punct(">")
                    | GTok::Punct(">=")
                    | GTok::Punct("==")
                    | GTok::Punct("!=")
                    | GTok::Punct("=")
                    | GTok::Punct("&&")
                    | GTok::Punct("||")
                    | GTok::Punct("<<")
                    | GTok::Punct(">>") => end += 1,
                    // Parens are memory-operand syntax in displacement
                    // expressions (`disp(base)`); in directive
                    // expressions they group. The guard binds the whole
                    // arm, so this pair must stay on its own.
                    GTok::Punct("(") | GTok::Punct(")") if parens => end += 1,
                    _ => break,
                }
            }
            end
        };
        let end = depth_of(self.g, self.pos);
        let slice: Vec<GTok> = self.g[self.pos..end].to_vec();
        self.pos = end;
        self.expr_toks(&slice, lineno, numlabels)
    }

    /// One balanced `( ... )` group at `pos`, parsed as a grouped
    /// expression (`(pcpu_hot + 16)(%rip)`).
    pub(crate) fn paren_group(&mut self, lineno: usize, numlabels: &NumLabels) -> Result<Expr, String> {
        if !matches!(self.g.get(self.pos), Some(GTok::Punct("("))) {
            return Err("expected `('".into());
        }
        let start = self.pos;
        let mut depth = 0usize;
        let mut end = start;
        while end < self.g.len() {
            match &self.g[end] {
                GTok::Punct("(") => depth += 1,
                GTok::Punct(")") => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                _ => {}
            }
            end += 1;
        }
        if depth != 0 {
            return Err("unbalanced `('".into());
        }
        let inner: Vec<GTok> = self.g[start + 1..end].to_vec();
        self.pos = end + 1;
        self.expr_toks(&inner, lineno, numlabels)
    }

    /// One balanced `[ ... ]` group at `pos`, parsed as a grouped
    /// displacement (`[+1](%eax)` in AT&T syntax).
    pub(crate) fn bracket_group(&mut self, lineno: usize, numlabels: &NumLabels) -> Result<Expr, String> {
        if !matches!(self.g.get(self.pos), Some(GTok::Punct("["))) {
            return Err("expected `['".into());
        }
        let start = self.pos;
        let mut depth = 0usize;
        let mut end = start;
        while end < self.g.len() {
            match &self.g[end] {
                GTok::Punct("[") => depth += 1,
                GTok::Punct("]") => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                _ => {}
            }
            end += 1;
        }
        if depth != 0 {
            return Err("unbalanced `['".into());
        }
        let inner: Vec<GTok> = self.g[start + 1..end].to_vec();
        self.pos = end + 1;
        self.expr_toks(&inner, lineno, numlabels)
    }

    fn expr_toks(&self, slice: &[GTok], lineno: usize, numlabels: &NumLabels) -> Result<Expr, String> {
        let mut toks = Vec::new();
        for t in slice {
            match t {
                GTok::Punct("(") => toks.push(Tok::Punct("(")),
                GTok::Punct(")") => toks.push(Tok::Punct(")")),
                GTok::Star => toks.push(Tok::Punct("*")),
                GTok::Punct(p) => toks.push(Tok::Punct(p)),
                // GAS's `.` (current location) maps onto the nasm-side `$`.
                GTok::Ident(n) if n == "." => toks.push(Tok::Punct("$")),
                // Register operands appear in `.if` comparisons
                // (`.if \base == %rsp`); they resolve to their GAS
                // numbers in the preprocessor's symbol lookup.
                GTok::Reg(name) => toks.push(Tok::Ident(format!("%{name}"))),
                // A quoted string in an expression is a literal
                // symbol name (`mov "%eax", %eax` is a load from the
                // symbol `%eax`, not the register).
                GTok::Str(bytes) => toks.push(Tok::Quoted(String::from_utf8_lossy(bytes).into_owned())),
                GTok::Ident(n) => toks.push(Tok::Ident(n.clone())),
                GTok::Int(v) => toks.push(Tok::Int(*v)),
                GTok::NumRef(d, fwd) => {
                    toks.push(Tok::Ident(numeric_ref_name(numlabels, lineno, *d, *fwd)?));
                }
                _ => break,
            }
        }
        if toks.is_empty() {
            return Ok(Expr::Int(0));
        }
        eval_expr_toks(toks)
    }
}
