//! Numeric local labels (`1:`, `1b`, `1f`): scanning and resolution.

// ---------------------------------------------------------------------
// Numeric local labels (1:, 1b/1f)
// ---------------------------------------------------------------------

fn numeric_label_name(digit: u32, seq: usize) -> String {
    // GNU as's internal numeric-label names: instance counts are
    // 1-based per digit, and relocations against them use this name.
    format!(".L{digit}\u{2}{}", seq + 1)
}

/// Maps (line index, direction) to the numeric label's unique name.
pub struct NumLabels {
    /// Per line: names of `N:` definitions made on that line.
    defs: Vec<Vec<(u32, String)>>,
}

impl NumLabels {
    pub(crate) fn empty() -> NumLabels {
        NumLabels { defs: Vec::new() }
    }

    pub(crate) fn scan(lines: &[&str]) -> NumLabels {
        let mut defs = Vec::with_capacity(lines.len());
        for line in lines {
            let mut here = Vec::new();
            // Labels only occur before the statement; scan leading
            // `digits+:` groups (multi-digit numbers included).
            let mut rest = line.trim_start();
            loop {
                let digits_len = rest.bytes().take_while(|c| c.is_ascii_digit()).count();
                if digits_len == 0 || rest.as_bytes().get(digits_len) != Some(&b':') {
                    break;
                }
                let digit: u32 = rest[..digits_len].parse().unwrap();
                here.push((digit, String::new()));
                rest = rest[digits_len + 1..].trim_start();
            }
            defs.push(here);
        }
        // Assign unique names in document order.
        let mut seqs: Vec<(u32, usize)> = Vec::new();
        for here in &mut defs {
            for (digit, name) in here {
                let seq = match seqs.iter_mut().find(|(d, _)| d == digit) {
                    Some((_, seq)) => {
                        let value = *seq;
                        *seq += 1;
                        value
                    }
                    None => {
                        seqs.push((*digit, 1));
                        0
                    }
                };
                *name = numeric_label_name(*digit, seq);
            }
        }
        NumLabels { defs }
    }

    pub(crate) fn def_on_line(&self, line: usize, digit: u32) -> Option<&str> {
        self.defs.get(line)?.iter().find(|(d, _)| *d == digit).map(|(_, n)| n.as_str())
    }

    /// Most recent definition strictly before `line`.
    pub(crate) fn last_before(&self, line: usize, digit: u32) -> Option<String> {
        for (l, defs) in self.defs.iter().enumerate().rev() {
            if l >= line {
                continue;
            }
            if let Some((_, n)) = defs.iter().find(|(d, _)| *d == digit) {
                return Some(n.clone());
            }
        }
        None
    }

    /// First definition at or after `line`.
    pub(crate) fn next_at(&self, line: usize, digit: u32) -> Option<String> {
        for (_l, defs) in self.defs.iter().enumerate().skip(line) {
            if let Some((_, n)) = defs.iter().find(|(d, _)| *d == digit) {
                return Some(n.clone());
            }
        }
        None
    }
}
