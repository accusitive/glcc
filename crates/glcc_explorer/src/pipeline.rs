//! Source → MIR: preprocess, parse/check, lower, and optimize.
//!
//! This is the explorer's half of the driver pipeline; [`crate::prepare`]
//! joins it to the object backend. Diagnostics are collected, never
//! rendered to stderr, because both the CLI and the browser page present
//! them themselves.

use std::ffi::OsStr;
use std::process::Command;

use glcc_frontend::lang::Std;
use glcc_frontend::lexer::{Interner, Lexer};
use glcc_frontend::parse::Parser;
use glcc_frontend::sema::Sema;
use glcc_frontend::target::Target as FrontendTarget;

use crate::Options;
use crate::util::{panic_message, temp_file};

/// A front-end failure with whatever MIR was produced before it.
pub(crate) struct MirFailure {
    pub(crate) errors: Vec<String>,
    /// Pre-optimization dump; empty when parsing failed.
    pub(crate) partial_mir: String,
    pub(crate) diagnostics: String,
}

/// Preprocess `source` when [`Options::preprocess`] is on and the text
/// actually has preprocessor lines; otherwise pass it through untouched.
pub(crate) fn preprocess(source: &str, opts: &Options, target: FrontendTarget) -> Result<String, String> {
    if !(opts.preprocess && needs_preprocess(source)) {
        return Ok(source.to_string());
    }
    run_preprocessor(source, target, &opts.cpp_args, use_native_pp(opts), opts.std_flag())
}

fn needs_preprocess(source: &str) -> bool {
    source.lines().any(|l| l.trim_start().starts_with('#'))
}

/// clang-compatible binary for the non-native path (`GLCC_PP` names a
/// clang build; the native `glcc_pp` is preferred, see [`use_native_pp`]).
fn preprocessor_binary() -> String {
    std::env::var("GLCC_PP").unwrap_or_else(|_| "clang".to_string())
}

/// Whether the native `glcc_pp` handles this compile:
/// `Options::pp_native` wins when set; otherwise unset, empty, or
/// `native` values of `GLCC_PP` mean the native path, and clang-only
/// flags fall back to clang. Mirrors the driver's `use_native_pp`.
fn use_native_pp(opts: &Options) -> bool {
    match opts.pp_native {
        Some(v) => v,
        None => {
            native_pp_default(std::env::var_os("GLCC_PP").as_deref()) && pp_flags_native_compatible(&opts.cpp_args)
        }
    }
}

/// `GLCC_PP` resolution when `Options::pp_native` is unset: unset,
/// empty, or `native` means `glcc_pp`; anything else (typically a clang
/// path) selects the `clang -E` path.
fn native_pp_default(env: Option<&OsStr>) -> bool {
    match env {
        None => true,
        Some(v) => v.is_empty() || v == OsStr::new("native"),
    }
}

/// Preprocessor-output modes the native pp does not implement: those
/// compiles keep the `clang -E` path.
fn pp_flags_native_compatible(args: &[String]) -> bool {
    const INCOMPATIBLE: [&str; 5] = ["-dD", "-dN", "-H", "-C", "-CC"];
    !args.iter().any(|a| INCOMPATIBLE.iter().any(|f| a == f))
}

fn run_preprocessor(source: &str, target: FrontendTarget, extra: &[String], native: bool, std: Option<&str>) -> Result<String, String> {
    if native {
        let cpp: Vec<std::ffi::OsString> = extra.iter().map(std::ffi::OsString::from).collect();
        let mut popts = glcc_pp::cpp_flags_to_opts(&cpp, "input.c");
        popts.linemarkers = true;
        popts.target = Some(target);
        popts.std = std.map(str::to_string);
        popts.predefined = glcc_pp::predefines(&target, std);
        if !popts.no_std_includes {
            popts.include_paths.extend(glcc_pp::include_paths(&target));
            // Filesystem-less builds (wasm) have no system headers at
            // all; on native hosts the embedded set only fills gaps
            // the host search misses.
            popts.embedded_headers = true;
        }
        return glcc_pp::preprocess(source, "input.c", &popts).map_err(|e| e.to_string());
    }
    let path = temp_file("glcc-explorer-pp-", ".c")?;
    std::fs::write(&path, source).map_err(|e| format!("cannot write temp source: {e}"))?;
    let mut cmd = Command::new(preprocessor_binary());
    cmd.arg("-E");
    if !target.is_native() {
        cmd.arg(format!("--target={}", target.triple()));
    }
    for a in extra {
        cmd.arg(a);
    }
    if let Some(flag) = std {
        cmd.arg(flag);
    }
    cmd.arg(&path);
    let out = cmd.output().map_err(|e| format!("cannot run preprocessor: {e}"))?;
    let _ = std::fs::remove_file(&path);
    if !out.status.success() {
        return Err(format!("preprocessing failed:\n{}", String::from_utf8_lossy(&out.stderr).trim_end()));
    }
    Ok(glcc_frontend::decode_source(&out.stdout))
}

/// Parse, check, lower to MIR, split coroutines, and verify.
///
/// Returns the post-split module plus the pre-split MIR dumps (plain and
/// annotated), so the raw panels can still show `await`.
pub(crate) fn lower_to_mir(
    source: &str,
    target: FrontendTarget,
    async_enabled: bool,
    std: Option<Std>,
) -> Result<(glcc_mir::Module, String, String, String), MirFailure> {
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
        || -> Result<(glcc_mir::Module, String, String, String), (Vec<String>, String)> {
            let mut interner = Interner::new();
            let arena = glcc_frontend::bumpalo::Bump::new();
            let mut sema = Sema::with_target(target, &arena);
            sema.async_enabled = async_enabled;
            if let Some(std) = std {
                sema.lang.std = std;
            }
            let tokens = Lexer::new(source, &mut interner).lex_all();
            let mut parser = Parser::new(source, tokens, &arena, &mut sema, &mut interner);
            // The explorer reports diagnostics through `Output::errors` and
            // `Output::diagnostics`, not codespan's stderr rendering.
            parser.emit_human = false;
            let tu = parser.parse_translation_unit();
            let diagnostics = parser.diagnostics_json();
            if parser.has_errors() {
                let errors = parser.diagnostics().into_iter().filter(|d| d.is_error()).map(|d| d.message).collect();
                return Err((errors, diagnostics));
            }
            drop(parser);
            let mut module = glcc_lower_mir::lower_translation_unit(&sema, &interner, &tu);
            let text = glcc_mir::display::dump_module(&module);
            let text_full = glcc_mir::display::dump_module_full(&module);
            // Driver-equivalent ordering: coroutines become start/resume
            // pairs before any other pass and regardless of the opt level
            // (`await` has no lowering of its own); the dumps above stay
            // pre-split so the raw panels show the awaits.
            glcc_mir::pass::PassManager::new().add_module_pass(glcc_mir::coroutine::LowerCoroutines).run(&mut module);
            Ok((module, text, text_full, diagnostics))
        },
    ));
    match outcome {
        Ok(Ok((module, text, text_full, diagnostics))) => {
            let verify = glcc_mir::verify::verify_module(&module);
            if verify.is_empty() {
                Ok((module, text, text_full, diagnostics))
            } else {
                Err(MirFailure {
                    errors: verify,
                    partial_mir: text,
                    diagnostics: String::new(),
                })
            }
        }
        Ok(Err((errors, diagnostics))) => Err(MirFailure {
            errors,
            partial_mir: String::new(),
            diagnostics,
        }),
        Err(payload) => Err(MirFailure {
            errors: vec![format!("frontend error: {}", panic_message(payload.as_ref()))],
            partial_mir: String::new(),
            diagnostics: String::new(),
        }),
    }
}

/// The shared MIR pipeline, so the explorer always matches the driver.
/// At `-O0` only the mandatory wide-integer legalization runs, so the
/// optimized view matches the raw dump apart from it.
pub(crate) fn optimize(module: &mut glcc_mir::Module, opt: glcc_mir::OptLevel) {
    glcc_mir::optimize(module, opt);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;

    #[test]
    fn native_pp_env_resolution() {
        assert!(native_pp_default(None));
        assert!(native_pp_default(Some(OsStr::new(""))));
        assert!(native_pp_default(Some(OsStr::new("native"))));
        assert!(!native_pp_default(Some(OsStr::new("clang"))));
        assert!(!native_pp_default(Some(OsStr::new("/usr/bin/clang-19"))));
    }

    #[test]
    fn clang_only_output_modes_force_the_clang_path() {
        assert!(pp_flags_native_compatible(&[]));
        assert!(pp_flags_native_compatible(&["-Iinc".into(), "-DFOO=1".into()]));
        for flag in ["-dD", "-dN", "-H", "-C", "-CC"] {
            assert!(!pp_flags_native_compatible(&[flag.to_string()]), "{flag} must select clang");
        }
    }

    #[test]
    fn preprocessor_lines_are_detected() {
        assert!(needs_preprocess("#define X 1\nint x = X;\n"));
        assert!(needs_preprocess("  #include <stddef.h>\n"));
        assert!(!needs_preprocess("int x = 1; // # not a directive\n"));
    }
}
