//! Token cursor shared by the x86, RISC-V, and AArch64 operand parsers,
//! plus the expression-token plumbing they all need.

use super::GTok;
use super::labels::NumLabels;
use crate::expr::Expr;
use crate::parse::{self, Tok, Toks};

/// Cursor over one instruction's tokens.
pub(crate) struct GToks<'a> {
    pub(crate) g: &'a [GTok],
    pub(crate) pos: usize,
}

impl GToks<'_> {
    pub(crate) fn bump(&mut self) -> Option<&GTok> {
        let t = self.g.get(self.pos);
        if t.is_some() {
            self.pos += 1;
        }
        t
    }

    pub(crate) fn peek(&self) -> Option<&GTok> {
        self.g.get(self.pos)
    }

    pub(crate) fn eat_punct(&mut self, p: &str) -> bool {
        if matches!(self.peek(), Some(GTok::Punct(q)) if *q == p) {
            self.pos += 1;
            true
        } else {
            false
        }
    }
}

/// Name of the numeric label `digit` refers to from `lineno` in the
/// chosen direction (`1b` backwards, `1f` forwards).
pub(crate) fn numeric_ref_name(numlabels: &NumLabels, lineno: usize, digit: u32, forward: bool) -> Result<String, String> {
    let found = if forward {
        numlabels.next_at(lineno + 1, digit)
    } else {
        numlabels.last_before(lineno, digit)
    };
    found.ok_or_else(|| format!("no `{digit}' label defined in that direction"))
}

/// Parse a token slice as a constant expression.
pub(crate) fn eval_expr_toks(toks: Vec<Tok>) -> Result<Expr, String> {
    let mut t = Toks::new(toks);
    parse::parse_expr(&mut t, 0)
}
