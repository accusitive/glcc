//! `glcc_explorer`: Godbolt-style inspector for the glcc pipeline.
//!
//! Give it C source, get back the MIR dump and disassembled machine code.
//! The library owns the compile (`compile`); the `glcc-explorer` binary
//! serves a three-panel page (source / MIR / assembly) over a std-only
//! HTTP server so this crate adds no new dependencies.
//!
//! Internally the stages live in `pipeline` (source → verified MIR),
//! `object` (MIR → object via `glcc_backend`), `disasm` (the server-side
//! objdump fallback; the browser uses `disasm.js` and Capstone), and
//! `json` (server/wasm payloads). This module is the facade that ties
//! them together and keeps the public paths stable.

use std::io::Write;

use glcc_frontend::lang::Std;
use glcc_frontend::target::Target as FrontendTarget;

mod disasm;
mod json;
mod object;
mod pipeline;
mod util;

#[cfg(target_arch = "wasm32")]
mod wasm;

pub use disasm::disassemble;
pub use json::{escape_json, output_json};

/// Optimization selector, re-exported from `glcc_mir` so the explorer
/// and every other consumer share one definition.
pub use glcc_mir::OptLevel;

/// Which in-tree code generator turns MIR into an object.
///
/// Mirrors the driver's `-fbackend=<name>` for the backends this
/// crate links. Cranelift is the production backend and the default;
/// the native backend is the in-repo machine-code path (x86-64,
/// AArch64, and ppc64 Linux, plus x86-64 Windows; not RISC-V, and
/// Cranelift has no ppc64). The wasm backend emits a WebAssembly
/// module for the wasm32 target, which the browser page then
/// instantiates and runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Backend {
    #[default]
    Cranelift,
    Native,
    Wasm,
}

impl Backend {
    /// The `-fbackend=` spelling, also used by the CLI and wasm flag.
    pub const fn name(self) -> &'static str {
        match self {
            Backend::Cranelift => "cranelift",
            Backend::Native => "native",
            Backend::Wasm => "wasm",
        }
    }

    /// Parse a `-fbackend=`/`--backend=` value.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "cranelift" => Some(Backend::Cranelift),
            "native" => Some(Backend::Native),
            "wasm" => Some(Backend::Wasm),
            _ => None,
        }
    }
}

/// What to compile and how.
#[derive(Debug, Clone, Default)]
pub struct Options {
    pub opt: OptLevel,
    pub target: Option<FrontendTarget>,
    /// Which code generator to run. Defaults to Cranelift, matching the
    /// driver's preference when both backends are available.
    pub backend: Backend,
    /// Run the preprocessor first when the source has preprocessor
    /// lines. On by default; disable for pure-language inputs or
    /// offline use.
    pub preprocess: bool,
    /// Which preprocessor to run: None prefers the native `glcc_pp`
    /// (falling back per `GLCC_PP`).
    pub pp_native: Option<bool>,
    /// Extra flags forwarded to `clang -E` (e.g. `-Iinc -DFOO=1`).
    pub cpp_args: Vec<String>,
    /// `-fglcc-async`: `__attribute__((async))` becomes a stackless
    /// coroutine, and `_Future(T)`/`__builtin_await` become usable.
    /// Off by default, exactly like the driver flag.
    pub async_enabled: bool,
    /// `-std=`: which C dialect the parser gates constructs on and the
    /// preprocessor reports in `__STDC_VERSION__`. `None` keeps the
    /// permissive default (C17 with every extension family), exactly
    /// like the driver without `-std=`.
    pub std: Option<Std>,
}

impl Options {
    pub fn target_or_native(&self) -> FrontendTarget {
        self.target.unwrap_or_else(FrontendTarget::native)
    }

    /// The `-std=` spelling for [`Options::std`], for the preprocessor.
    pub fn std_flag(&self) -> Option<&'static str> {
        self.std.map(Std::flag)
    }
}

/// One compile: MIR text, assembly text, and any diagnostics.
///
/// `mir` is the post-pass (optimized) dump and matches the generated
/// assembly; `mir_raw` is the pre-pass dump straight from lowering.
/// The `_full` variants annotate every located instruction with its
/// source position, like the driver's `--emit-full-mir`. With
/// `-fglcc-async` the raw dump still carries `await` instructions:
/// the coroutine split into start/resume pairs happens between the two
/// views, before optimization, as in the driver.
#[derive(Debug, Clone)]
pub struct Output {
    pub success: bool,
    pub mir: String,
    pub mir_raw: String,
    pub mir_full: String,
    pub mir_raw_full: String,
    pub asm: String,
    pub errors: Vec<String>,
    /// Machine-readable diagnostics (the frontend's JSON object:
    /// `{"diagnostics":[...]}`), for the editor integration. Empty
    /// string when the failure happened before the frontend ran.
    pub diagnostics: String,
    pub object_len: usize,
    /// Emitted object (relocatable ELF) bytes. Empty when codegen did
    /// not run; the wasm page parses these for in-browser disassembly.
    pub object: Vec<u8>,
}

impl Output {
    /// The common failure shape: no output panels, `errors` filled in.
    fn failed(errors: Vec<String>) -> Output {
        Output {
            success: false,
            mir: String::new(),
            mir_raw: String::new(),
            mir_full: String::new(),
            mir_raw_full: String::new(),
            asm: String::new(),
            errors,
            diagnostics: String::new(),
            object_len: 0,
            object: Vec::new(),
        }
    }
}

/// Front-end + MIR + codegen output before any disassembly: the wasm
/// build's half of [`compile`].
#[derive(Debug, Clone)]
pub struct Prepared {
    pub mir: String,
    pub mir_raw: String,
    pub mir_full: String,
    pub mir_raw_full: String,
    pub object: Vec<u8>,
    pub errors: Vec<String>,
    pub diagnostics: String,
}

/// Compile C source to MIR + object bytes. Never panics: frontend and
/// backend panics are caught and reported in `errors`.
///
/// On failure the `Output` carries whatever was produced before the
/// failing stage (partial MIR, earlier errors).
pub fn prepare(source: &str, opts: &Options) -> Result<Prepared, Output> {
    let target = opts.target_or_native();

    let text = match pipeline::preprocess(source, opts, target) {
        Ok(text) => text,
        Err(e) => return Err(Output::failed(vec![e])),
    };

    let (mut module, mir_raw, mir_raw_full, diagnostics) = match pipeline::lower_to_mir(&text, target, opts.async_enabled, opts.std) {
        Ok(v) => v,
        Err(e) => {
            return Err(Output {
                mir: e.partial_mir.clone(),
                mir_raw: e.partial_mir,
                diagnostics: e.diagnostics,
                ..Output::failed(e.errors)
            });
        }
    };
    pipeline::optimize(&mut module, opts.opt);
    let mir = glcc_mir::display::dump_module(&module);
    let mir_full = glcc_mir::display::dump_module_full(&module);

    let object = match object::emit(&module, opts.backend, target, opts.opt) {
        Ok(object) => object,
        Err(e) => {
            return Err(Output {
                mir,
                mir_raw,
                mir_full,
                mir_raw_full,
                errors: vec![e],
                diagnostics,
                ..Output::failed(Vec::new())
            });
        }
    };

    Ok(Prepared {
        mir,
        mir_raw,
        mir_full,
        mir_raw_full,
        object,
        errors: Vec::new(),
        diagnostics,
    })
}

/// Compile C source to MIR + assembly. Never panics: frontend and
/// backend panics are caught and reported in `errors`.
pub fn compile(source: &str, opts: &Options) -> Output {
    match prepare(source, opts) {
        Ok(p) => Output {
            success: p.errors.is_empty(),
            asm: disassemble(&p.object),
            mir: p.mir,
            mir_raw: p.mir_raw,
            mir_full: p.mir_full,
            mir_raw_full: p.mir_raw_full,
            errors: p.errors,
            diagnostics: p.diagnostics,
            object_len: p.object.len(),
            object: p.object,
        },
        Err(o) => o,
    }
}

/// [`prepare`] wrapped as an [`Output`], with the assembly panel left
/// empty: the wasm page disassembles the returned object in the browser.
pub fn compile_object(source: &str, opts: &Options) -> Output {
    match prepare(source, opts) {
        Ok(p) => Output {
            success: p.errors.is_empty(),
            mir: p.mir,
            mir_raw: p.mir_raw,
            mir_full: p.mir_full,
            mir_raw_full: p.mir_raw_full,
            asm: String::new(),
            errors: p.errors,
            diagnostics: p.diagnostics,
            object_len: p.object.len(),
            object: p.object,
        },
        Err(o) => o,
    }
}

/// Target code used across the wasm ABI (`glcc_compile` argument):
/// 0 = x86_64, 1 = aarch64, 2 = riscv64, 3 = ppc64 (big-endian
/// PowerPC64 Linux; the native backend only, Cranelift has no ppc64),
/// 4 = wasm32 (the wasm backend only).
pub fn target_from_code(code: u32) -> FrontendTarget {
    match code {
        1 => FrontendTarget::AARCH64,
        2 => FrontendTarget::RISCV64,
        3 => FrontendTarget::PPC64,
        4 => FrontendTarget::WASM32,
        _ => FrontendTarget::X86_64,
    }
}

/// Backend carried in `glcc_compile`'s `flags`: bit 5 = wasm,
/// bit 4 = native, neither = Cranelift.
pub fn backend_from_flag(flags: u32) -> Backend {
    if flags & (1 << 5) != 0 {
        Backend::Wasm
    } else if flags & (1 << 4) != 0 {
        Backend::Native
    } else {
        Backend::Cranelift
    }
}

/// Optimization code used across the wasm ABI: 0 = -O0, 1 = -O2,
/// 2 = -Oz, 3 = -O1, 4 = -Os, 5 = -O3.
pub fn opt_from_code(code: u32) -> OptLevel {
    match code {
        1 => OptLevel::Speed,
        2 => OptLevel::MinSize,
        3 => OptLevel::One,
        4 => OptLevel::Size,
        5 => OptLevel::Aggressive,
        _ => OptLevel::None,
    }
}

/// Standard code carried in bits 1..=3 of `glcc_compile`'s `flags`:
/// 0 = default (no `-std=`), 1 = c89, 2 = c99, 3 = c11, 4 = c17,
/// 5 = c23, 6 = c2y. The GNU variants are spelled through `-std=` on
/// the CLI; the page only needs the ISO levels.
pub fn std_from_code(code: u32) -> Option<Std> {
    match code {
        1 => Some(Std::C89),
        2 => Some(Std::C99),
        3 => Some(Std::C11),
        4 => Some(Std::C17),
        5 => Some(Std::C23),
        6 => Some(Std::C2y),
        _ => None,
    }
}

/// Write helper for the server's static page.
#[allow(dead_code)]
pub fn write_all(mut w: impl Write, bytes: &[u8]) -> std::io::Result<()> {
    w.write_all(bytes)
}

#[cfg(test)]
#[path = "tests/lib.rs"]
mod tests;
