//! EDG (C++) front-end plumbing: the `EdgOps` hooks `glcpp` installs,
//! cpfe discovery and invocation, and the generated-C / MIR handoff.

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use glcc_frontend::decode_source;
use glcc_frontend::target::{Arch, LongDoubleKind, Os, Target};

use super::env::home_dir;
use super::job::{Action, Input, Job, Lang};
use super::process::{fail, stem_of, Ctx, Outcome, TempDir};

/// Which EDG language mode translates an input: C++ (`--c++`) or
/// C (`--c`, under `--edg-c`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EdgMode {
    Cxx,
    C,
}

pub(crate) fn edg_mode(lang: Lang) -> EdgMode {
    match lang {
        Lang::EdgC => EdgMode::C,
        _ => EdgMode::Cxx,
    }
}

/// Shared cpfe invocation: language mode, host version scrapes, and the
/// user's `-I`/`-D`/`-U` flags, plus caller `extra` options.
fn cpfe_argv(
    job: &Job,
    input_path: &OsStr,
    mode: EdgMode,
    scratch: &Path,
    extra: &[OsString],
) -> Outcome<Vec<OsString>> {
    let root = job.edg_root.as_ref().ok_or_else(|| fail("edg root not configured (set GLCPP_EDG)"))?;
    let scrape = edg_scrape(root).ok_or_else(|| fail(format!("cannot scrape gcc for EDG at {}", root.display())))?;
    let mut fe: Vec<OsString> = vec![OsString::from("cpfe")];
    let includes = match mode {
        EdgMode::Cxx => {
            fe.push(OsString::from("--c++"));
            if let Some(std) = &job.cxx_std {
                fe.push(std.clone());
            }
            fe.extend(cxx_feature_args(job));
            let predefs = write_cxx_predef_fixups(scratch, job)?;
            fe.push(OsString::from(format!("--preinclude_macros={}", predefs.display())));
            &scrape.cxx_includes
        }
        // `-tused` is C++-only (template instantiation); C mode
        // translates straight through.
        EdgMode::C => {
            fe.push(OsString::from("--c"));
            &scrape.c_includes
        }
    };
    fe.push(OsString::from(format!("--gnu_version={}", scrape.version)));
    // EDG's macro/ABI configuration: the build default is the legacy
    // x86_64 Linux target, which predefines __x86_64__ even on an
    // aarch64 host (and selects x86-specific header branches). Map the
    // driver's target to EDG's configuration name.
    if let Some(name) = edg_target_name(job.target) {
        fe.push(OsString::from(format!("--target={name}")));
    }
    if job.target.long_double == LongDoubleKind::F128 {
        // EDG's aarch64/riscv64 predefined macros carry x87-derived long
        // double precision (64-bit mantissa, 18 digits). AAPCS64 and the
        // RISC-V psABI use IEEE binary128.
        for def in [
            "-D__LDBL_MANT_DIG__=113",
            "-D__LDBL_DIG__=33",
            "-D__LDBL_EPSILON__=1.92592994438723585305597794258492732e-34L",
            "-D__LDBL_DENORM_MIN__=6.47517511943802511092443895822764655e-4966L",
        ] {
            fe.push(OsString::from(def));
        }
    }
    fe.push(OsString::from("-D_POSIX_SOURCE"));
    fe.push(OsString::from("-D__CHAR_BIT__=8"));
    for d in includes.split(':') {
        if !d.is_empty() {
            fe.push(OsString::from(format!("--sys_include={d}")));
        }
    }
    fe.extend(extra.iter().cloned());
    fe.extend(job.fe_args.iter().cloned());
    let canon = Path::new(input_path)
        .canonicalize()
        .map_err(|e| fail(format!("cannot locate '{}': {e}", Path::new(input_path).display())))?;
    fe.push(canon.into_os_string());
    set_edg_env(root, &scrape);
    Ok(fe)
}

const PREDEFS_FILE: &str = "glcc-cxx-predefs.h";

/// Feature-test macros that g++ defines but EDG's predefined-macro set
/// omits (or reports differently). They are applied through cpfe's
/// `--preinclude_macros`, which runs after the built-in predefines, so
/// user code sees the same macros it would with g++ without an extra
/// include. (Only the fixup file's own line marker reaches `-E` output;
/// `strip_predef_fixups` removes it.)
const CXX_PREDEF_FIXUPS: &str = "\
#ifndef __cpp_binary_literals
#define __cpp_binary_literals 201304L
#endif
#ifndef __cpp_hex_float
#define __cpp_hex_float 201603L
#endif
#ifndef __cpp_runtime_arrays
#define __cpp_runtime_arrays 198712L
#endif
#ifndef __cpp_threadsafe_static_init
#define __cpp_threadsafe_static_init 200806L
#endif
#if __cplusplus >= 201703L
#undef __cpp_unicode_characters
#define __cpp_unicode_characters 201411L
#ifndef __cpp_template_auto
#define __cpp_template_auto 201606L
#endif
#endif
/* EDG announces std::float16_t/std::float32_t support, but its bfloat16
   type is not the `__BFLT16_DIG__` builtin libstdc++ expects, which makes
   <type_traits> reference a missing __gnu_cxx::__bfloat16_t. */
#undef __STDCPP_BFLOAT16_T__
";

/// Write the per-TU macro fixups and return the file cpfe should preinclude.
fn write_cxx_predef_fixups(dir: &Path, job: &Job) -> Outcome<PathBuf> {
    let mut text = String::from(CXX_PREDEF_FIXUPS);
    match job.sized_deallocation {
        Some(true) => text.push_str("#ifndef __cpp_sized_deallocation\n#define __cpp_sized_deallocation 201309L\n#endif\n"),
        Some(false) => text.push_str("#undef __cpp_sized_deallocation\n"),
        None => {}
    }
    if job.char8_t == Some(true) {
        text.push_str("#ifndef __cpp_char8_t\n#define __cpp_char8_t 202207L\n#endif\n");
    }
    let path = dir.join(PREDEFS_FILE);
    std::fs::write(&path, text).map_err(|e| fail(format!("cannot write {}: {e}", path.display())))?;
    Ok(path)
}

/// `--preinclude_macros` emits a line marker for its own file before the
/// preprocessor starts suppressing output. Hide that implementation detail
/// from `-E` consumers.
fn strip_predef_fixups(text: &str, path: &Path) -> String {
    let needle = path.to_string_lossy();
    let mut out: Vec<&str> = Vec::new();
    for line in text.lines() {
        if line.contains(needle.as_ref()) {
            continue;
        }
        if line.starts_with("# ") && out.last() == Some(&line) {
            continue;
        }
        out.push(line);
    }
    let mut stripped = out.join("\n");
    stripped.push('\n');
    stripped
}

/// The cpfe dialect switches for C++ language features selected by the
/// driver's `-f` flags. Concepts are a first-class EDG option; coroutines
/// live in EDG's generic flag table, so they use `--set_flag`/`--clear_flag`.
pub(crate) fn cxx_feature_args(job: &Job) -> Vec<OsString> {
    let mut args = Vec::new();
    if let Some(enable) = job.concepts {
        args.push(OsString::from(if enable { "--concepts" } else { "--no_concepts" }));
    }
    if let Some(enable) = job.aligned_new {
        args.push(OsString::from(if enable { "--aligned_new" } else { "--no_aligned_new" }));
    }
    if let Some(enable) = job.char8_t {
        args.push(OsString::from(if enable { "--char8_t" } else { "--no_char8_t" }));
    }
    if let Some(enable) = job.unsigned_bitfields {
        args.push(OsString::from(if enable { "--unsigned_bit_fields" } else { "--signed_bit_fields" }));
    }
    if let Some(enable) = job.coroutines {
        args.push(OsString::from(if enable {
            "--set_flag=coroutines"
        } else {
            "--clear_flag=coroutines"
        }));
        if enable && !cxx20_or_later(job) {
            // EDG suppresses __cpp_impl_coroutine before C++20 even when
            // coroutines are enabled, which makes libstdc++'s <coroutine>
            // reject -fcoroutines. g++ defines it in every dialect.
            args.push(OsString::from("-D__cpp_impl_coroutine=201902L"));
        }
    }
    args
}

fn cxx20_or_later(job: &Job) -> bool {
    matches!(
        job.cxx_std.as_deref().and_then(OsStr::to_str),
        Some("--c++20" | "--c++23" | "--c++26")
    )
}

/// The EDG target configuration matching a frontend target. EDG knows
/// these names from the `TARGET_CONFIGURATION_n` defines in its macro
/// configuration; `linux_x86_64` is its legacy default.
fn edg_target_name(target: Target) -> Option<&'static str> {
    match (target.arch, target.os) {
        (Arch::X86_64, Os::Linux) => Some("linux_x86_64"),
        (Arch::Aarch64, Os::Linux) => Some("linux_aarch64"),
        (Arch::Riscv64, Os::Linux) => Some("linux_riscv64"),
        (Arch::X86_64, Os::Windows) => Some("win64"),
        _ => None,
    }
}

/// Which cpfe backend runs after translation. `cgen` is the legacy
/// pipeline (generated C re-parsed by the C frontend); `mir` is the
/// direct IL → MIR emitter, whose text `glcc_mir::parse` consumes.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum EdgBackend {
    Cgen,
    Mir,
}

pub(crate) fn edg_backend() -> EdgBackend {
    // The direct MIR emitter is the default; `GLCPP_EDG_BACKEND=cgen`
    // falls back to the legacy generated-C pipeline for debugging.
    if std::env::var_os("GLCPP_EDG_BACKEND").is_some_and(|v| v == "cgen") {
        EdgBackend::Cgen
    } else {
        EdgBackend::Mir
    }
}

/// Run cpfe on an EDG input (`Lang::Cpp` or `Lang::EdgC`); returns the
/// generated file's path (`.int.c` for the cgen backend, `.mir` text for
/// the mir backend). cpfe runs with `tu_dir` as cwd so its `<source>.ti`
/// instantiation file lands there rather than in the user's directory.
pub(crate) fn fe_translate(ctx: &Ctx, job: &Job, input: &Input, idx: usize, scratch: &TempDir, gen_c_out: Option<&Path>) -> Outcome<PathBuf> {
    let tu_dir = scratch.path().join(format!("tu{idx}"));
    std::fs::create_dir_all(&tu_dir).map_err(|e| fail(format!("cannot create {}: {e}", tu_dir.display())))?;
    let stem = stem_of(&input.path);
    let stem_s = stem.to_string_lossy().into_owned();
    let suffix = match edg_backend() {
        EdgBackend::Cgen => "int.c",
        EdgBackend::Mir => "mir",
    };
    let gen_c = match gen_c_out {
        Some(p) => p.to_path_buf(),
        None => tu_dir.join(format!("{stem_s}.{suffix}")),
    };

    let mode = edg_mode(input.lang);
    let mut extra = Vec::new();
    if mode == EdgMode::Cxx {
        extra.push(OsString::from("-tused"));
    }
    if gen_c_out.is_some() || job.action != Action::SyntaxOnly {
        extra.push(OsString::from(format!("--gen_c_file_name={}", gen_c.display())));
    }
    let fe = cpfe_argv(job, &input.path, mode, &tu_dir, &extra)?;

    if ctx.verbose || ctx.dry_run {
        eprintln!("+ cpfe {}", fe.iter().map(|a| a.to_string_lossy().into_owned()).collect::<Vec<_>>().join(" "));
    }
    if ctx.dry_run {
        return Ok(gen_c);
    }

    let prev = std::env::current_dir().map_err(|e| fail(format!("cannot get cwd: {e}")))?;
    if let Err(e) = std::env::set_current_dir(&tu_dir) {
        return Err(fail(format!("cannot cd to {}: {e}", tu_dir.display())));
    }
    let rc = edg_frontend(&fe)?;
    let _ = std::env::set_current_dir(&prev);
    if rc != 0 {
        return Err(fail(format!("EDG front end failed for '{}'", Path::new(&input.path).display())));
    }

    Ok(gen_c)
}

#[derive(Clone)]
struct EdpScrape {
    version: String,
    cxx_includes: String,
    c_includes: String,
}

/// EDG front-end entry points glcpp installs at startup. GLCC never
/// registers these, so C++ inputs only work through the glcpp crate that
/// links edg-sys.
pub struct EdgOps {
    pub frontend: fn(&[OsString]) -> i32,
    pub frontend_capture: fn(&[OsString]) -> (i32, Vec<u8>),
    /// Directory holding the staged `libC.a` (baked in by glcpp's build
    /// script from edg-sys metadata). `None` under glcc, which never
    /// links the C++ runtime.
    pub libc_dir: Option<PathBuf>,
}

static EDG_OPS: OnceLock<EdgOps> = OnceLock::new();

pub fn install_edg_ops(ops: EdgOps) {
    let _ = EDG_OPS.set(ops);
}

fn edg_ops() -> Outcome<&'static EdgOps> {
    EDG_OPS.get().ok_or_else(|| fail("C++ sources require glcpp (EDG is not linked into glcc)"))
}

fn edg_frontend(args: &[OsString]) -> Outcome<i32> {
    Ok((edg_ops()?.frontend)(args))
}

pub(crate) fn edg_frontend_capture(args: &[OsString]) -> Outcome<(i32, Vec<u8>)> {
    Ok((edg_ops()?.frontend_capture)(args))
}

fn edg_scrape(root: &Path) -> Option<EdpScrape> {
    static CACHE: OnceLock<Option<EdpScrape>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            fn run(root: &Path, lang: &str) -> Option<String> {
                let out = Command::new("python3")
                    .arg(root.join("dev_tools/bin/edg-scrape-compiler"))
                    .arg("gcc")
                    .arg("--lang")
                    .arg(lang)
                    .arg("includes")
                    .output()
                    .ok()?;
                if out.status.success() { String::from_utf8(out.stdout).ok() } else { None }
            }
            let cxx = run(root, "c++")?;
            let c = run(root, "c")?;
            let version = Command::new("python3")
                .arg(root.join("dev_tools/bin/edg-scrape-compiler"))
                .arg("gcc")
                .arg("version")
                .output()
                .ok()
                .and_then(|o| String::from_utf8(o.stdout).ok())?;
            Some(EdpScrape {
                version: version.trim().to_string(),
                cxx_includes: cxx.trim().to_string(),
                c_includes: c.trim().to_string(),
            })
        })
        .as_ref()
        .cloned()
}

pub(crate) fn resolve_edg_root() -> Option<PathBuf> {
    if let Ok(v) = std::env::var("GLCPP_EDG")
        && !v.is_empty() {
            return Some(PathBuf::from(v));
        }
    let from_manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("edg");
    if from_manifest.is_dir() {
        return Some(from_manifest);
    }
    None
}

/// Directory holding `libC.a` for the C++ link: the baked-in staged
/// path wins, then `$GLCPP_LIB_DIR`, then the install location.
pub(crate) fn resolve_libc_dir() -> Option<PathBuf> {
    if let Some(dir) = EDG_OPS.get().and_then(|ops| ops.libc_dir.as_ref())
        && dir.join("libC.a").is_file() {
            return Some(dir.clone());
        }
    if let Ok(v) = std::env::var("GLCPP_LIB_DIR")
        && !v.is_empty() {
            let dir = PathBuf::from(v);
            if dir.join("libC.a").is_file() {
                return Some(dir);
            }
        }
    if let Some(home) = home_dir() {
        let dir = home.join(".local/lib/glcc");
        if dir.join("libC.a").is_file() {
            return Some(dir);
        }
    }
    None
}

fn set_edg_env(root: &Path, scrape: &EdpScrape) {
    // EDG sniffs its runtime environment around cpfe: base includes and
    // the scraped includes of the host compiler pick the standard library
    // header locations. Single-threaded driver -> unsafe set_var is sound.
    unsafe {
        std::env::set_var("EDG_BASE", root.join("bases/docker/dev-env/gcc"));
        std::env::set_var("EDG_USE_SYSTEM_HEADERS", "1");
        std::env::set_var("EDG_GCC_INCL_SCRAPE", &scrape.cxx_includes);
        std::env::set_var("EDG_GCC_CINCL_SCRAPE", &scrape.c_includes);
        std::env::set_var("EDG_GCC_VER_SCRAPE", &scrape.version);
    }
}

/// `glcpp -E`: route EDG inputs through the EDG front end, not clang.
pub(crate) fn cpp_preprocess_text(job: &Job, input: &Input) -> Outcome<String> {
    let scratch = TempDir::create().map_err(|e| fail(format!("cannot create temporary directory: {e}")))?;
    let predefs = scratch.path().join(PREDEFS_FILE);
    let fe = cpfe_argv(job, &input.path, edg_mode(input.lang), scratch.path(), &[OsString::from("--preprocess")])?;
    let (rc, bytes) = edg_frontend_capture(&fe)?;
    if rc != 0 {
        return Err(fail(format!("EDG front end failed for '{}'", Path::new(&input.path).display())));
    }
    let text = decode_source(&bytes);
    Ok(if edg_mode(input.lang) == EdgMode::Cxx {
        strip_predef_fixups(&text, &predefs)
    } else {
        text
    })
}

