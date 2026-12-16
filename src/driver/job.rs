//! The parsed option model: `Job`, its option enums, the frontend
//! dialect options derived from them, and link-line queries.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use glcc_frontend::lang::{LangOpts, Std};
use glcc_frontend::target::{Env, Os, Target};
use glcc_mir::OptLevel;

use super::backend::Backend;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    /// Compile and link (default).
    Link,
    /// `-c`: objects only.
    Compile,
    /// `-E`: preprocessed source to stdout (or `-o`).
    Preprocess,
    /// `-M`/`-MM`: dependency rules.
    Deps,
    /// `-fsyntax-only`: check only.
    SyntaxOnly,
    /// `--emit-mir`: print MIR to stdout (or `-o`).
    EmitMir,
    /// `--emit-full-mir`: like `EmitMir`, with the source location of
    /// every located instruction annotated.
    EmitFullMir,
    /// `--emit-isa`: prism IR text (the shader IR's canonical form).
    EmitIsa,
    /// `--emit-spirv`: SPIR-V binary.
    EmitSpirv,
    /// `--emit-rsx`: RSX (PS3) program text.
    EmitRsx,
    /// `--emit-xenos`: Xenos (Xbox 360) microcode text.
    EmitXenos,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flavor {
    /// `glcc`: C sources, no C++ support.
    C,
    /// `glcpp`: C++ sources via EDG's front end (like g++, `.c` also
    /// compiles as C++).
    Cpp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lang {
    C,
    Preprocessed,
    Assembler,
    /// C++ source translated to C by EDG before glcc's C compilation.
    Cpp,
    /// C source translated to C by EDG's C frontend (`--edg-c`).
    EdgC,
}

/// A compilable input: `.c`/`.i`/`.s`/`.S`, or anything under `-x`.
#[derive(Debug, Clone)]
pub struct Input {
    pub path: OsString,
    pub lang: Lang,
}

/// One link-line entry, in original argv order: objects substitute
/// for their source positions, flags forward where they stood.
#[derive(Debug, Clone)]
pub enum OrderItem {
    Input(usize),
    LinkArg(OsString),
}

#[derive(Debug)]
pub struct Job {
    pub action: Action,
    /// which front end this invocation targets
    pub flavor: Flavor,
    /// EDG checkout root (the submodule dir); `Cpp` needs this.
    pub edg_root: Option<PathBuf>,
    pub deps_sys_excluded: bool,
    /// `-MD` (Some(false)) / `-MMD` (Some(true)); orthogonal to action.
    pub depgen: Option<bool>,
    pub dep_file: Option<OsString>,   // `-MF`
    pub dep_target: Option<OsString>, // `-MT`
    pub dep_phony: bool,              // `-MP`
    pub dep_extra: Vec<OsString>,     // `-MQ t`, `-MG`, forwarded
    pub inputs: Vec<Input>,
    pub order: Vec<OrderItem>,
    pub output: Option<OsString>,
    /// Flags forwarded to `clang -E` (and `cc -c` for `.S`), in order.
    pub cpp: Vec<OsString>,
    /// Raw front-end arguments (includes, defines, sysroot) for cpfe.
    pub fe_args: Vec<OsString>,
    /// Libraries always appended to the final link line.
    pub link_libs: Vec<OsString>,
    /// `-Wa,` pieces, reassembled for assembler invocations.
    pub as_args: Vec<OsString>,
    pub verbose: bool,
    pub dry_run: bool, // `-###`
    pub shared: bool,
    /// `--edg-c`: route C inputs through EDG's C frontend (glcpp only).
    pub force_edg_c: bool,
    pub use_ld: Option<OsString>, // `-fuse-ld=X`
    pub relocatable: bool,        // `-r`
    /// DWARF emission, on by default like `gcc -g` workflows expect:
    /// `-g0` disables, any other `-g*` (re)enables.
    pub debug: bool,
    /// Optimization level, default `-O0` (Cranelift `none`): any `-O*`
    /// selects codegen, last wins like gcc.
    pub opt_level: OptLevel,
    /// Cranelift `is_pic`: on by default so objects can go into the
    /// PIE/shared links the system driver produces. `-fno-pic` and
    /// `-fno-pie` select direct addressing; the PIC/PIE spelling
    /// variants share one switch, last wins.
    pub pic: bool,
    /// `-mcmodel=kernel`: 32-bit sign-extended absolute global addresses.
    pub kernel_code_model: bool,
    /// `--wasm-import-memory`: wasm modules import `env.memory`
    /// instead of defining linear memory (shared-memory linking).
    pub wasm_import_memory: bool,
    /// `--wasm-import-globals`: wasm modules import the shared
    /// stack-pointer/heap globals instead of defining them.
    pub wasm_import_globals: bool,
    /// `--wasm-import-table`: wasm modules import `env.table`
    /// instead of defining the function table.
    pub wasm_import_table: bool,
    /// `--wasm-data-base=N`: wasm data layout base offset
    /// (0 = the backend default).
    pub wasm_data_base: u64,
    /// `-mno-sse*`: no SSE instructions may be emitted (the early-boot
    /// kernel runs before CR4.OSFXSR is set). Gates the MIR
    /// vectorizers; also seeded from `GLCC_NO_SSE=1`.
    pub no_sse: bool,
    /// `-fintegrated-as` / `-integrated-as`: assemble raw `.s` inputs and
    /// generated asm text with the built-in glasm assembler instead of
    /// spawning `as` (x86-64 ELF targets only). Default off like gcc.
    pub integrated_as: bool,
    /// Code generator: `-fbackend=cranelift|native`; the build's default
    /// is Cranelift when the `cranelift` feature is compiled in, else the
    /// native machine-code backend (x86-64/aarch64/ppc64 Linux ELF).
    pub backend: Backend,
    /// Whether `backend` came from `-fbackend=` rather than the build's
    /// default, which is chosen after the target is known.
    pub backend_explicit: bool,
    /// Keep intermediate files (`-save-temps[=cwd|=obj]`): `<stem>.i`
    /// preprocessed C for every C input, plus `<stem>.int.c` raw
    /// EDG-lowered C for C++ inputs.
    pub save_temps: SaveTemps,
    /// Compilation target (`--target=`; native by default): selects the
    /// preprocessor triple, the frontend's sizes, and the backend's ISA.
    pub target: Target,
    /// `--pp=native` (Some(true)) / `--pp=clang` (Some(false)); None
    /// prefers `glcc_pp` (see `use_native_pp`).
    pub pp_native: Option<bool>,
    /// `-std=`/`-ansi`: the language level the frontend parses (and
    /// the preprocessor sees, via the unchanged forwarding). `None`
    /// keeps the permissive default level.
    pub lang_std: Option<Std>,
    /// `-std=c++NN` (C++ flavor): the EDG dialect switch (`--c++NN`).
    /// `None` leaves EDG's default (C++17 for the scraped GCC version).
    pub cxx_std: Option<OsString>,
    /// `-f[no-]concepts` / `-f[no-]concepts-ts` (C++ flavor): enable
    /// concepts in any dialect, including C++14/17 where EDG does not
    /// turn them on automatically. `None` leaves EDG's default (on for
    /// C++20, off before it).
    pub concepts: Option<bool>,
    /// `-f[no-]coroutines` (C++ flavor): enable coroutine keywords
    /// before C++20. The MIR bridge does not lower coroutine statements,
    /// so this only gets them through the EDG front end.
    pub coroutines: Option<bool>,
    /// `-f[no-]aligned-new` (C++ flavor): EDG's own switch for the
    /// C++17 aligned allocation operators, also available before C++17
    /// when g++ accepts the flag.
    pub aligned_new: Option<bool>,
    /// `-f[no-]char8_t` (C++ flavor): EDG's own switch for the C++20
    /// `char8_t` type, also available before C++20 when g++ accepts it.
    pub char8_t: Option<bool>,
    /// `-f[no-]sized-deallocation` (C++ flavor): g++ enables sized
    /// `operator delete` from C++14 on and allows opting in (or out)
    /// earlier. EDG has no switch for this, so only the feature-test
    /// macro is adjusted to match g++.
    pub sized_deallocation: Option<bool>,
    /// `-f[no-]unsigned-bitfields`: signedness of plain `int` bit
    /// fields. EDG spells these `--unsigned_bit_fields` and
    /// `--signed_bit_fields`.
    pub unsigned_bitfields: Option<bool>,
    /// `-f[no-]contracts` (C++ flavor): recorded so it can be reported
    /// as unsupported. This EDG release has no contract support, so the
    /// flag is never forwarded to cpfe.
    pub contracts: Option<bool>,
    /// `-f[no-]gnu-extensions`: GNU-family spellings. `None` keeps the
    /// fully-permissive default (`true`).
    pub ext_gnu: Option<bool>,
    /// `-f[no-]ms-extensions`: MSVC-family spellings (`__declspec`,
    /// calling conventions, `__intN`).
    pub ext_ms: Option<bool>,
    /// `-f[no-]clang-extensions`: clang-family spellings
    /// (`_Float32`/`_Float64`).
    pub ext_clang: Option<bool>,
    /// `-pedantic-errors`: standard constraint violations are fatal.
    pub pedantic_errors: bool,
    /// `-ffast-math` / `-fno-fast-math` (last wins): permit
    /// floating-point reassociation in the MIR pipeline.
    pub fast_math: bool,
    /// `-f[no-]instrument-functions`: `__cyg_profile_func_*` hooks
    /// at every non-excluded function entry/exit.
    pub instrument_functions: bool,
    /// `-fno-builtin` / `-fno-builtin-<name>` (and the `-fbuiltin`
    /// re-enable forms): plain spellings whose builtin treatment
    /// is disabled; `"*"` means every plain name.
    pub no_builtin: Vec<String>,
    /// `-fshort-wchar` / `-fno-short-wchar` (last wins): make
    /// `wchar_t` 2 bytes (the kernel builds with this).
    pub short_wchar: bool,
    /// `-mabi=lp64` (soft-float RISC-V objects) vs `-mabi=lp64d`:
    /// last wins. Only the native RISC-V backend reads it today.
    pub riscv_soft_float: bool,
    /// `-mabi=lp64` on AArch64: soft-float variadic ABI (the kernel
    /// build). Last `-mabi=` wins, like `riscv_soft_float`.
    pub aarch64_soft_float: bool,
    /// `-fglcc-async`: enables the async extension (`__attribute__((async))`,
    /// `_Future(T)`, `__builtin_await`). Off by default so no existing
    /// code can accidentally compile as coroutines.
    pub async_enabled: bool,
    /// `-fprism`: compile as the prism shader dialect (see
    /// `crates/glcc_prism` and `docs/prism.md`). Output goes through
    /// the `--emit-*` shader actions, not the object/link pipeline.
    pub prism: bool,
    /// `--error-format=json|human`: how frontend diagnostics are
    /// reported. `human` (the default) renders them through codespan to
    /// stderr; `json` prints the machine-readable form for editors.
    pub error_format: ErrorFormat,
    pub warnings: Vec<String>,
}

/// Diagnostic rendering selected by `--error-format`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ErrorFormat {
    /// codespan-rendered diagnostics on stderr (the default).
    #[default]
    Human,
    /// One JSON object with a `diagnostics` array, for editor integration.
    Json,
}

impl ErrorFormat {
    pub(crate) fn parse(text: &str) -> Result<Self, String> {
        match text {
            "human" => Ok(ErrorFormat::Human),
            "json" => Ok(ErrorFormat::Json),
            _ => Err("invalid argument to '--error-format' (expected 'human' or 'json')".to_string()),
        }
    }
}

/// Where `-save-temps` files go: `Off` discards them (the default),
/// `Cwd` writes them to the working directory (plain `-save-temps`
/// and `-save-temps=cwd`), `Obj` beside each `-c` object output
/// (`-save-temps=obj`; without persistent objects, e.g. link flow,
/// this falls back to the working directory).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SaveTemps {
    #[default]
    Off,
    Cwd,
    Obj,
}

/// The frontend's dialect options for one job: `-std=`/`-ansi` and the
/// `-f[no-]{gnu,ms,clang}-extensions` toggles on top of the permissive
/// default. (The glcc async extension is gated separately by
/// `Job::async_enabled` / `-fglcc-async`.)
pub fn language(job: &Job) -> LangOpts {
    let mut lang = LangOpts::default();
    if let Some(std) = job.lang_std {
        lang.std = std;
    }
    if let Some(gnu) = job.ext_gnu {
        lang.gnu = gnu;
    }
    if let Some(ms) = job.ext_ms {
        lang.ms = ms;
    }
    if let Some(clang) = job.ext_clang {
        lang.clang = clang;
    }
    lang.strict = job.pedantic_errors;
    lang.fast_math = job.fast_math;
    lang.instrument_functions = job.instrument_functions;
    lang.prism = job.prism;
    lang.no_builtin = job.no_builtin.clone();
    lang
}

impl Default for Job {
    fn default() -> Self {
        Job {
            action: Action::Link,
            flavor: Flavor::C,
            edg_root: None,
            deps_sys_excluded: false,
            depgen: None,
            dep_file: None,
            dep_target: None,
            dep_phony: false,
            dep_extra: Vec::new(),
            inputs: Vec::new(),
            order: Vec::new(),
            output: None,
            cpp: Vec::new(),
            fe_args: Vec::new(),
            link_libs: Vec::new(),
            as_args: Vec::new(),
            verbose: false,
            dry_run: false,
            shared: false,
            force_edg_c: false,
            use_ld: None,
            relocatable: false,
            debug: true,
            opt_level: OptLevel::None,
            pic: true,
            kernel_code_model: false,
            wasm_import_memory: false,
            wasm_import_globals: false,
            wasm_import_table: false,
            wasm_data_base: 0,
            no_sse: std::env::var_os("GLCC_NO_SSE").is_some_and(|v| v == "1"),
            integrated_as: false,
            backend: Backend::Native,
            backend_explicit: false,
            save_temps: SaveTemps::Off,
            target: Target::native(),
            lang_std: None,
            cxx_std: None,
            concepts: None,
            coroutines: None,
            aligned_new: None,
            char8_t: None,
            sized_deallocation: None,
            unsigned_bitfields: None,
            contracts: None,
            ext_gnu: None,
            ext_ms: None,
            ext_clang: None,
            pedantic_errors: false,
            fast_math: false,
            instrument_functions: false,
            no_builtin: Vec::new(),
            short_wchar: false,
            riscv_soft_float: false,
            aarch64_soft_float: false,
            pp_native: None,
            async_enabled: false,
            prism: false,
            error_format: ErrorFormat::Human,
            warnings: Vec::new(),
        }
    }
}

/// The extra runtime libraries a flavor always links when producing
/// executables (on top of the user's `-l` list and system defaults).
/// `Cpp` mirrors g++/clang++, which append `-lstdc++ -lm`. The MSVC
/// Windows target never reaches here for `Cpp`: argument parsing
/// declines it.
pub(crate) fn default_link_libs(flavor: Flavor, target: Target) -> Vec<OsString> {
    match flavor {
        Flavor::C => Vec::new(),
        // mingw's gcc specs already append `-lgcc -lgcc_eh -lmingwex
        // -lmsvcrt` and `-lpthread`, and the math functions come from the
        // CRT, so only the C++ runtime needs naming. An explicit `-lgcc_s`
        // would force the shared libgcc and defeat `-static`/`-static-libgcc`.
        Flavor::Cpp if target.os == Os::Windows && target.env == Env::Gnu => vec![OsString::from("-lstdc++")],
        Flavor::Cpp => vec![OsString::from("-lstdc++"), OsString::from("-lm"), OsString::from("-lgcc_s"), OsString::from("-lpthread")],
    }
}

impl Job {
    pub(crate) fn warn(&mut self, msg: impl Into<String>) {
        self.warnings.push(msg.into());
    }

    /// `--target=<triple>` forwarding for clang/cc invocations: empty
    /// when building native, so native command lines are byte-identical
    /// to before. Cross linking additionally needs a matching
    /// `GLCC_CC` (a native `cc` cannot link foreign objects).
    pub(crate) fn target_args(&self) -> Vec<OsString> {
        if self.target.is_native() {
            Vec::new()
        } else {
            vec![OsString::from(format!("--target={}", self.target.triple()))]
        }
    }

    /// Record a compilable input, tracking its link-line position.
    pub(crate) fn push_compilable(&mut self, path: OsString, lang: Lang) {
        let idx = self.inputs.len();
        self.inputs.push(Input { path, lang });
        self.order.push(OrderItem::Input(idx));
    }
}

/// Warn about linker inputs under an action that never links.
pub(crate) fn warn_unused_link_inputs(job: &Job, action: &str) {
    for item in &job.order {
        if let OrderItem::LinkArg(a) = item {
            eprintln!("glcc: warning: '{}': linker input file unused because {} not done", Path::new(a).display(), action);
        }
    }
}

pub(crate) fn has_compilable(job: &Job) -> bool {
    job.order.iter().any(|item| matches!(item, OrderItem::Input(_)))
}
