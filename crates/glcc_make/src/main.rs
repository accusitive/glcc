//! `glccmake`: a GNU make-compatible makefile runner.
//!
//! The command driver lives in the library so the parser and evaluator
//! can be tested without spawning processes. This binary is a thin
//! wrapper around [`glcc_make::main`].

fn main() {
    std::process::exit(glcc_make::main());
}
