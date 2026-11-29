//! Stdout comparison and PASS/FAIL/XFAIL/SKIP bookkeeping.

/// Compare a case's captured stdout with the bytes the matrix expects.
pub fn diff_stdout(expected: &str, actual: &str) -> Result<(), String> {
    if expected == actual {
        Ok(())
    } else {
        Err(format!("stdout mismatch:\n  expected: {expected:?}\n  actual:   {actual:?}"))
    }
}

/// Running totals for one prober invocation.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Totals {
    pub passed: usize,
    pub failed: usize,
    pub xfailed: usize,
    pub skipped: usize,
}

impl Totals {
    /// Record a case result and print its one-line verdict.
    ///
    /// `expected_fail` means the case is a tracked divergence: a failure
    /// is an XFAIL (green), and a pass is an XPASS (red) so a fixed gap
    /// cannot hide.
    pub fn record(&mut self, id: &str, result: Result<(), String>, expected_fail: bool) {
        match (result, expected_fail) {
            (Ok(()), true) => {
                println!("XPASS {id}: unexpectedly passed, update the expectation");
                self.failed += 1;
            }
            (Ok(()), false) => {
                println!("PASS {id}");
                self.passed += 1;
            }
            (Err(_), true) => {
                println!("XFAIL {id}: tracked divergence");
                self.xfailed += 1;
            }
            (Err(error), false) => {
                println!("FAIL {id}: {error}");
                self.failed += 1;
            }
        }
    }

    /// Record a case whose toolchain is unavailable.
    pub fn skip(&mut self, id: &str, tool: &str) {
        println!("SKIP {id}: {tool} not found");
        self.skipped += 1;
    }

    /// Print the summary line.
    pub fn summary(&self) {
        let mut line = format!("{} passed, {} failed, {} xfailed", self.passed, self.failed, self.xfailed);
        if self.skipped > 0 {
            line.push_str(&format!(", {} skipped", self.skipped));
        }
        println!("{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_stdout_passes() {
        assert_eq!(diff_stdout("hello\n", "hello\n"), Ok(()));
    }

    #[test]
    fn mismatch_reports_both_sides() {
        let error = diff_stdout("expected\n", "actual\n").unwrap_err();
        assert!(error.contains("\"expected\\n\""), "{error}");
        assert!(error.contains("\"actual\\n\""), "{error}");
    }

    #[test]
    fn tracked_failures_stay_green() {
        let mut totals = Totals::default();
        totals.record("case", Err("boom".to_string()), true);
        assert_eq!(totals.xfailed, 1);
        assert_eq!(totals.failed, 0);
    }

    #[test]
    fn unexpected_pass_fails_the_run() {
        let mut totals = Totals::default();
        totals.record("case", Ok(()), true);
        assert_eq!(totals.failed, 1);
    }
}
