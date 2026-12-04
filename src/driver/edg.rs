//! EDG (C++) front-end plumbing: the `EdgOps` hooks `glcpp` installs,
//! cpfe discovery and invocation, and the generated-C / MIR handoff.

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use glcc_frontend::decode_source;
use glcc_frontend::target::{Arch, Env, LongDoubleKind, Os, Target};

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
    let platform = edg_platform(root, job.target);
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
            &platform.cxx_includes
        }
        // `-tused` is C++-only (template instantiation); C mode
        // translates straight through.
        EdgMode::C => {
            fe.push(OsString::from("--c"));
            &platform.c_includes
        }
    };
    fe.push(OsString::from(format!("--gnu_version={}", platform.version)));
    // EDG's macro/ABI configuration: the build default is the legacy
    // x86_64 Linux target, which predefines __x86_64__ even on an
    // aarch64 host (and selects x86-specific header branches). Map the
    // driver's target to EDG's configuration name.
    if let Some(name) = edg_target_name(job.target) {
        fe.push(OsString::from(format!("--target={name}")));
    }
    if job.target.os == Os::Windows {
        fe.extend(MINGW_PREDEFINES.iter().map(OsString::from));
        // mingw-w64 on x86-64 uses the Microsoft `va_list` model (a plain
        // `char *`), but EDG's x86-64 GNU configuration predefines the SysV
        // array-of-struct `__builtin_va_list`. Ask for the Microsoft model,
        // then disable the language extensions that switch also implies:
        // only the va_list type should change, not GNU parsing rules.
        fe.push(OsString::from("--ms_compatibility"));
        fe.push(OsString::from("--no_ms_extensions"));
    } else {
        fe.push(OsString::from("-D_POSIX_SOURCE"));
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
    // EDG finds its predefined-macro tables under `$EDG_BASE`, but the
    // in-process front end cannot rely on the environment: Windows'
    // `SetEnvironmentVariable` does not update the CRT copy `getenv` reads,
    // so a variable set by this process is invisible to EDG's statically
    // linked C runtime. The command-line option is authoritative.
    fe.push(OsString::from(format!("--edg_base_dir={}", edg_base(root).display())));
    for d in includes {
        if !d.as_os_str().is_empty() {
            fe.push(OsString::from(format!("--sys_include={}", d.display())));
        }
    }
    fe.extend(extra.iter().cloned());
    fe.extend(job.fe_args.iter().cloned());
    let canon = Path::new(input_path)
        .canonicalize()
        .map_err(|e| fail(format!("cannot locate '{}': {e}", Path::new(input_path).display())))?;
    fe.push(canon.into_os_string());
    Ok(fe)
}

/// EDG's macro tables live in the checkout's `EDG_BASE` tree.
fn edg_base(root: &Path) -> PathBuf {
    root.join("bases/docker/dev-env/gcc")
}

/// The platform macros mingw-w64's headers and libstdc++ expect from gcc,
/// which EDG's `win64` configuration does not define: its Windows macros
/// belong to the Microsoft emulation mode (`--microsoft`), which a mingw
/// target is not. `g++ -dM -E` on the same target lists them with these
/// values; the `__*_TYPE__` spellings are what libstdc++'s `<bits/c++config.h>`
/// and mingw-w64's `<corecrt.h>` typedef their own names from.
const MINGW_PREDEFINES: &[&str] = &[
    "-D_WIN32",
    "-D_WIN64",
    "-D__WIN32__",
    "-D__WINNT__",
    "-D__WINNT",
    "-DWINNT",
    "-D__MINGW32__",
    "-D__MINGW64__",
    "-D__MSVCRT__",
    "-D_REENTRANT",
    // EDG's `win64` configuration only carries the Microsoft spellings
    // (`_M_AMD64`). mingw-w64's headers branch on gcc's GNU ones instead:
    // `<setjmp.h>` errors out with "Unknown platform" unless `__x86_64__`
    // is defined. Same set the C preprocessor path predefines.
    "-D__x86_64",
    "-D__x86_64__",
    "-D__amd64",
    "-D__amd64__",
    "-D__MMX__",
    "-D__SSE__",
    "-D__SSE2__",
    "-D__SSE_MATH__",
    "-D__SSE2_MATH__",
    "-D__FXSR__",
    "-D__SEG_FS",
    "-D__SEG_GS",
    "-D__WCHAR_MAX__=0xffff",
    "-D__WCHAR_UNSIGNED__",
    // `_mingw.h` otherwise falls back to `typedef int __int128`, which EDG
    // rejects (it has no `int __int128` spelling).
    "-D__SIZEOF_INT128__=16",
    "-D__SIZE_TYPE__=long long unsigned int",
    "-D__PTRDIFF_TYPE__=long long int",
    "-D__INTPTR_TYPE__=long long int",
    "-D__UINTPTR_TYPE__=long long unsigned int",
    "-D__INTMAX_TYPE__=long long int",
    "-D__UINTMAX_TYPE__=long long unsigned int",
    "-D__SIG_ATOMIC_TYPE__=int",
    "-D__WCHAR_TYPE__=short unsigned int",
    "-D__WINT_TYPE__=short unsigned int",
    "-D__CHAR8_TYPE__=unsigned char",
    "-D__CHAR32_TYPE__=unsigned int",
    "-D__INT8_TYPE__=signed char",
    "-D__INT16_TYPE__=short int",
    "-D__INT32_TYPE__=int",
    "-D__INT64_TYPE__=long long int",
    "-D__UINT8_TYPE__=unsigned char",
    "-D__UINT16_TYPE__=short unsigned int",
    "-D__UINT32_TYPE__=unsigned int",
    "-D__UINT64_TYPE__=long long unsigned int",
    "-D__INT_LEAST8_TYPE__=signed char",
    "-D__INT_LEAST16_TYPE__=short int",
    "-D__INT_LEAST32_TYPE__=int",
    "-D__INT_LEAST64_TYPE__=long long int",
    "-D__UINT_LEAST8_TYPE__=unsigned char",
    "-D__UINT_LEAST16_TYPE__=short unsigned int",
    "-D__UINT_LEAST32_TYPE__=unsigned int",
    "-D__UINT_LEAST64_TYPE__=long long unsigned int",
    "-D__INT_FAST8_TYPE__=signed char",
    "-D__INT_FAST16_TYPE__=short int",
    "-D__INT_FAST32_TYPE__=int",
    "-D__INT_FAST64_TYPE__=long long int",
    "-D__UINT_FAST8_TYPE__=unsigned char",
    "-D__UINT_FAST16_TYPE__=short unsigned int",
    "-D__UINT_FAST32_TYPE__=unsigned int",
    "-D__UINT_FAST64_TYPE__=long long unsigned int",
    // EDG's `win64` configuration ships no GNU-mode predefined-macro table
    // (only the Microsoft one), so gcc's limit/size/atomic-constant macros
    // are absent. libstdc++ reads them from `<limits>`, `<bits/atomicity.h>`,
    // `<bits/ios_base.h>`, and friends. Values are `g++ -dM` on this target
    // (LLP64), except `long double`, which glcc models as `double` here.
    "-D__SIZEOF_SHORT__=2",
    "-D__SIZEOF_INT__=4",
    "-D__SIZEOF_LONG__=4",
    "-D__SIZEOF_LONG_LONG__=8",
    "-D__SIZEOF_POINTER__=8",
    "-D__SIZEOF_SIZE_T__=8",
    "-D__SIZEOF_PTRDIFF_T__=8",
    "-D__SIZEOF_WCHAR_T__=2",
    "-D__SIZEOF_WINT_T__=2",
    "-D__SIZEOF_FLOAT__=4",
    "-D__SIZEOF_DOUBLE__=8",
    "-D__SIZEOF_LONG_DOUBLE__=8",
    "-D__SCHAR_MAX__=0x7f",
    "-D__SHRT_MAX__=0x7fff",
    "-D__INT_MAX__=0x7fffffff",
    "-D__LONG_MAX__=0x7fffffffL",
    "-D__LONG_LONG_MAX__=0x7fffffffffffffffLL",
    "-D__WINT_MAX__=0xffff",
    "-D__SIZE_MAX__=0xffffffffffffffffULL",
    "-D__PTRDIFF_MAX__=0x7fffffffffffffffLL",
    "-D__INTMAX_MAX__=0x7fffffffffffffffLL",
    "-D__UINTMAX_MAX__=0xffffffffffffffffULL",
    "-D__INTPTR_MAX__=0x7fffffffffffffffLL",
    "-D__UINTPTR_MAX__=0xffffffffffffffffULL",
    "-D__SIG_ATOMIC_MAX__=0x7fffffff",
    "-D__SIG_ATOMIC_MIN__=(-__SIG_ATOMIC_MAX__ - 1)",
    "-D__ATOMIC_RELAXED=0",
    "-D__ATOMIC_CONSUME=1",
    "-D__ATOMIC_ACQUIRE=2",
    "-D__ATOMIC_RELEASE=3",
    "-D__ATOMIC_ACQ_REL=4",
    "-D__ATOMIC_SEQ_CST=5",
    "-D__GCC_ATOMIC_TEST_AND_SET_TRUEVAL=1",
    "-D__GCC_ATOMIC_BOOL_LOCK_FREE=2",
    "-D__GCC_ATOMIC_CHAR_LOCK_FREE=2",
    "-D__GCC_ATOMIC_CHAR8_T_LOCK_FREE=2",
    "-D__GCC_ATOMIC_CHAR16_T_LOCK_FREE=2",
    "-D__GCC_ATOMIC_CHAR32_T_LOCK_FREE=2",
    "-D__GCC_ATOMIC_WCHAR_T_LOCK_FREE=2",
    "-D__GCC_ATOMIC_SHORT_LOCK_FREE=2",
    "-D__GCC_ATOMIC_INT_LOCK_FREE=2",
    "-D__GCC_ATOMIC_LONG_LOCK_FREE=2",
    "-D__GCC_ATOMIC_LLONG_LOCK_FREE=2",
    "-D__GCC_ATOMIC_POINTER_LOCK_FREE=2",
    "-D__GCC_HAVE_SYNC_COMPARE_AND_SWAP_1=1",
    "-D__GCC_HAVE_SYNC_COMPARE_AND_SWAP_2=1",
    "-D__GCC_HAVE_SYNC_COMPARE_AND_SWAP_4=1",
    "-D__GCC_HAVE_SYNC_COMPARE_AND_SWAP_8=1",
    "-D__GCC_HAVE_SYNC_COMPARE_AND_SWAP_16=1",
    // EDG's `win64` configuration ships no GNU-mode predefined-macro table
    // (only the Microsoft one), so the `__FLT_*__`/`__DBL_*__`/`__LDBL_*__`
    // limits that libstdc++ computes `<limits>` from are absent. These are
    // g++'s x86-64 values; `long double` is `double` on this target, so the
    // `__LDBL_*__` set repeats the `__DBL_*__` one.
    "-D__FLT_RADIX__=2",
    "-D__FLT_EVAL_METHOD__=0",
    "-D__DECIMAL_DIG__=17",
    "-D__FLT_MANT_DIG__=24",
    "-D__FLT_DIG__=6",
    "-D__FLT_MIN_EXP__=(-125)",
    "-D__FLT_MAX_EXP__=128",
    "-D__FLT_MIN_10_EXP__=(-37)",
    "-D__FLT_MAX_10_EXP__=38",
    "-D__FLT_MAX__=3.40282346638528859811704183484516925e+38F",
    "-D__FLT_MIN__=1.17549435082228750796873653722224568e-38F",
    "-D__FLT_EPSILON__=1.19209289550781250000000000000000000e-7F",
    "-D__FLT_DENORM_MIN__=1.40129846432481707092372958328991613e-45F",
    "-D__FLT_HAS_DENORM__=1",
    "-D__FLT_HAS_INFINITY__=1",
    "-D__FLT_HAS_QUIET_NAN__=1",
    "-D__DBL_MANT_DIG__=53",
    "-D__DBL_DIG__=15",
    "-D__DBL_MIN_EXP__=(-1021)",
    "-D__DBL_MAX_EXP__=1024",
    "-D__DBL_MIN_10_EXP__=(-307)",
    "-D__DBL_MAX_10_EXP__=308",
    "-D__DBL_MAX__=1.79769313486231570814527423731704357e+308",
    "-D__DBL_MIN__=2.22507385850720138309023271733240406e-308",
    "-D__DBL_EPSILON__=2.22044604925031308084726333618164062e-16",
    "-D__DBL_DENORM_MIN__=4.94065645841246544176568792868221372e-324",
    "-D__DBL_HAS_DENORM__=1",
    "-D__DBL_HAS_INFINITY__=1",
    "-D__DBL_HAS_QUIET_NAN__=1",
    "-D__LDBL_MANT_DIG__=53",
    "-D__LDBL_DIG__=15",
    "-D__LDBL_MIN_EXP__=(-1021)",
    "-D__LDBL_MAX_EXP__=1024",
    "-D__LDBL_MIN_10_EXP__=(-307)",
    "-D__LDBL_MAX_10_EXP__=308",
    "-D__LDBL_MAX__=1.79769313486231570814527423731704357e+308L",
    "-D__LDBL_MIN__=2.22507385850720138309023271733240406e-308L",
    "-D__LDBL_EPSILON__=2.22044604925031308084726333618164062e-16L",
    "-D__LDBL_DENORM_MIN__=4.94065645841246544176568792868221372e-324L",
    "-D__LDBL_HAS_DENORM__=1",
    "-D__LDBL_HAS_INFINITY__=1",
    "-D__LDBL_HAS_QUIET_NAN__=1",
    // x86-64 has one calling convention: gcc's `__cdecl`/`__stdcall`
    // keywords have no effect, and EDG's GNU mode does not lex them.
    "-D__cdecl=",
    "-D__stdcall=",
    "-D__fastcall=",
    "-D__thiscall=",
    "-D__vectorcall=",
    // mingw-w64 marks imported declarations `__declspec(dllimport)`, which
    // EDG only lexes in Microsoft mode; the attribute is meaningless for a
    // statically linked program.
    "-D__declspec(x)=",
];

/// `edg-scrape-compiler` joins directories with `:`, which also separates a
/// Windows drive from its path (`C:\...`), so a lone drive letter is glued
/// back onto the fragment that follows it. Each fragment is trimmed because
/// Python on Windows writes CRLF line endings into the list.
pub(crate) fn include_dirs(list: &str) -> Vec<String> {
    let mut dirs: Vec<String> = Vec::new();
    for part in list.split(':').map(str::trim) {
        if let Some(last) = dirs.last_mut()
            && last.len() == 1
            && last.as_bytes()[0].is_ascii_alphabetic()
        {
            last.push(':');
            last.push_str(part);
        } else if !part.is_empty() {
            dirs.push(part.to_string());
        }
    }
    dirs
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

/// The platform EDG should mimic for a target: the GNU version that drives
/// its `--gnu_version` predefines, and the `#include <...>` search. mingw-w64
/// answers both from its own cross compiler; other targets take the host
/// gcc/clang scrape.
struct EdgPlatform {
    version: String,
    cxx_includes: Vec<PathBuf>,
    c_includes: Vec<PathBuf>,
}

fn edg_platform(root: &Path, target: Target) -> EdgPlatform {
    if target.os == Os::Windows
        && target.env == Env::Gnu
        && let Some(dirs) = glcc_toolchain::mingw_dirs(target.triple())
    {
        return EdgPlatform {
            version: dirs.gnu_version.clone(),
            cxx_includes: dirs.cxx_includes.clone(),
            c_includes: dirs.includes.clone(),
        };
    }
    let scrape = edg_scrape(root);
    EdgPlatform {
        version: scrape.version.clone(),
        cxx_includes: include_dirs(&scrape.cxx_includes).into_iter().map(PathBuf::from).collect(),
        c_includes: include_dirs(&scrape.c_includes).into_iter().map(PathBuf::from).collect(),
    }
}

#[derive(Clone)]
struct EdpScrape {
    version: String,
    cxx_includes: String,
    c_includes: String,
}

/// A Python 3 interpreter for EDG's build tools: `$PYTHON`, then the usual
/// spellings, ending with the Windows launcher.
fn python_command() -> Option<(OsString, Vec<OsString>)> {
    fn works(exe: &OsStr, prefix: &[&str]) -> bool {
        Command::new(exe)
            .args(prefix)
            .arg("--version")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    }
    if let Some(exe) = std::env::var_os("PYTHON")
        && works(&exe, &[])
    {
        return Some((exe, Vec::new()));
    }
    for (exe, prefix) in [("python3", &[][..]), ("python", &[]), ("py", &["-3"])] {
        if works(OsStr::new(exe), prefix) {
            return Some((OsString::from(exe), prefix.iter().map(OsString::from).collect()));
        }
    }
    None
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

/// Standard-library include directories, as reported by the host compiler
/// EDG is configured to mimic. `$GLCPP_HOST_CC` overrides the compiler;
/// otherwise [`glcc_toolchain::find_host_cxx`] probes the usual GNU-compatible
/// drivers (`g++`, `clang++`, `c++`, ...). When none is installed (a Windows
/// host without one), the list is empty and only the target's own predefines
/// are visible -- enough to compile code that does not include the C++
/// standard library.
fn edg_scrape(root: &Path) -> EdpScrape {
    static CACHE: OnceLock<EdpScrape> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            let tool = root.join("dev_tools/bin/edg-scrape-compiler");
            let host_cc = glcc_toolchain::find_host_cxx();
            let run = |lang: &str, sub: &str| -> Option<String> {
                let (python, prefix) = python_command()?;
                let cc = host_cc.as_deref()?;
                let mut cmd = Command::new(python);
                cmd.args(prefix).arg(&tool).arg("gcc").arg("--compiler-path").arg(cc);
                if let Some(bin) = cc.parent().filter(|dir| !dir.as_os_str().is_empty())
                    && let Some(path) = glcc_toolchain::prepend_to_path(bin)
                {
                    cmd.env("PATH", path);
                }
                let out = cmd.arg("--lang").arg(lang).arg(sub).output().ok()?;
                if out.status.success() {
                    String::from_utf8(out.stdout).ok()
                } else {
                    None
                }
            };
            let cxx = run("c++", "includes");
            let c = run("c", "includes");
            let version = run("c++", "version");
            if cxx.is_none() || c.is_none() || version.is_none() {
                match &host_cc {
                    None => eprintln!(
                        "glcpp: warning: no host C++ compiler found (tried {}); \
                         the C++ standard headers will not be found (set GLCPP_HOST_CC)",
                        glcc_toolchain::HOST_CXX_CANDIDATES.join(", ")
                    ),
                    Some(cc) => eprintln!(
                        "glcpp: warning: cannot scrape {} for EDG system includes; \
                         the C++ standard headers will not be found (set GLCPP_HOST_CC to another compiler)",
                        cc.display()
                    ),
                }
            }
            // gcc 13.2 is the dialect EDG's linux-gcc configuration defaults
            // to; the version only feeds `--gnu_version` predefines.
            EdpScrape {
                version: version.map(|v| v.trim().to_string()).unwrap_or_else(|| "130200".to_string()),
                cxx_includes: cxx.map(|v| v.trim().to_string()).unwrap_or_default(),
                c_includes: c.map(|v| v.trim().to_string()).unwrap_or_default(),
            }
        })
        .clone()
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

