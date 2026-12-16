//! Argument classification: the hand-rolled argv scan, the `-x`
//! language state machine, response-file expansion, and the `Job` it
//! produces.

use std::ffi::{OsStr, OsString};
use std::path::Path;

use glcc_frontend::lang::Std;
use glcc_frontend::target::Target;
use glcc_mir::OptLevel;

use super::backend::{Backend, default_backend};

/// Parse a `--target` value: only the exact Rust triples are accepted.
fn parse_target(value: &str) -> Result<Target, String> {
    Target::from_rust_triple(value).ok_or_else(|| {
        let triples: Vec<&str> = Target::SUPPORTED.iter().map(|t| t.rust_triple()).collect();
        format!("unsupported target '{value}' (expected a Rust triple: {})", triples.join(", "))
    })
}
use super::job::{Action, ErrorFormat, Flavor, Job, Lang, OrderItem, SaveTemps, default_link_libs};

/// Parse a `--wasm-data-base` value: decimal or 0x-prefixed hex.
fn parse_data_base(value: &str) -> Result<u64, String> {
    let parsed = if let Some(hex) = value.strip_prefix("0x") {
        u64::from_str_radix(hex, 16)
    } else {
        value.parse::<u64>()
    };
    parsed.map_err(|_| format!("invalid argument to '--wasm-data-base' (expected a byte offset): '{value}'"))
}

/// Split `arg` after an ASCII `prefix`: the attached remainder, or
/// the next argv element. Errors when neither exists.
fn attached_or_next(args: &[OsString], pos: &mut usize, prefix_len: usize, flag: &str) -> Result<OsString, String> {
    let raw = args[*pos].as_encoded_bytes();
    if raw.len() > prefix_len {
        return Ok(strip_prefix(&args[*pos], prefix_len));
    }
    *pos += 1;
    args.get(*pos).cloned().ok_or_else(|| format!("missing argument to '{flag}'"))
}

#[cfg(unix)]
fn strip_prefix(arg: &OsStr, n: usize) -> OsString {
    use std::os::unix::ffi::{OsStrExt, OsStringExt};
    OsString::from_vec(arg.as_bytes()[n..].to_vec())
}

#[cfg(not(unix))]
fn strip_prefix(arg: &OsStr, n: usize) -> OsString {
    OsString::from(arg.to_string_lossy()[n..].to_string())
}

/// Value-taking flags. Order matters only where one flag prefixes
/// another (`-iwithprefixbefore` before `-iwithprefix`): an attached
/// remainder (`-oout`) resolves exactly like the separate spelling
/// (`-o out`), and both spellings end up in `handle_valued`.
const VALUED_FLAGS: &[&str] = &[
    "-Xlinker",
    "-Xpreprocessor",
    "-iwithprefixbefore",
    "-include",
    "-imacros",
    "-isystem",
    "-idirafter",
    "-iquote",
    "-iwithprefix",
    "-iprefix",
    "-MF",
    "-MT",
    "-MQ",
    "-o",
    "-x",
    "-e",
    "-u",
    "-z",
    "-T",
    "-l",
    "-L",
    "-I",
    "-D",
    "-U",
];

/// Which valued flag `s` names, if any: bare or attached.
fn split_valued(s: &str) -> Option<&'static str> {
    VALUED_FLAGS.iter().find(|f| s == **f || s.starts_with(**f)).copied()
}

/// Apply one valued flag with its already-resolved value.
fn handle_valued(job: &mut Job, lang: &mut Option<Lang>, flag: &str, val: OsString) -> Result<(), String> {
    match flag {
        "-o" => job.output = Some(val),
        "-x" => *lang = parse_lang(&val, job.flavor)?,
        "-e" | "-u" | "-z" | "-T" => {
            job.order.push(OrderItem::LinkArg(OsString::from(flag)));
            job.order.push(OrderItem::LinkArg(val));
        }
        "-Xlinker" => {
            job.order.push(OrderItem::LinkArg(OsString::from("-Xlinker")));
            job.order.push(OrderItem::LinkArg(val));
        }
        "-Xpreprocessor" => job.cpp.push(val),
        "-MF" => job.dep_file = Some(val),
        "-MT" => job.dep_target = Some(val),
        "-MQ" => {
            job.dep_extra.push(OsString::from("-MQ"));
            job.dep_extra.push(val);
        }
        "-include" | "-imacros" | "-isystem" | "-idirafter" | "-iquote" | "-iprefix" | "-iwithprefix" | "-iwithprefixbefore" => {
            job.cpp.push(OsString::from(flag));
            job.cpp.push(val);
        }
        "-l" | "-L" => {
            let mut joined = OsString::from(flag);
            joined.push(val);
            job.order.push(OrderItem::LinkArg(joined));
        }
        "-I" | "-D" | "-U" => {
            // `-I` values forwarded to cpfe must be absolute: the
            // front end is invoked with a scratch cwd so the `.ti`
            // it writes to cwd stays out of the user's directory.
            let val = if flag == "-I" {
                Path::new(&val).canonicalize().map(|p| p.as_os_str().to_os_string()).unwrap_or(val)
            } else {
                val
            };
            let mut joined = OsString::from(flag);
            joined.push(&val);
            job.cpp.push(joined.clone());
            job.fe_args.push(joined);
        }
        _ => unreachable!("splitter only yields valued flags"),
    }
    Ok(())
}

/// Classify a path by extension. C++ spellings are rejected outright
/// for the C flavor (there is no C++ frontend); in the Cpp flavor they
/// route to EDG and plain `.c` compiles as C++ (like g++), or as C
/// through EDG's C frontend under `--edg-c`.
fn classify_extension(path: &OsStr, flavor: Flavor, force_edg_c: bool) -> Result<FileKind, String> {
    let name = Path::new(path).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let ext = Path::new(path).extension().map(|e| e.to_string_lossy().into_owned()).unwrap_or_default();
    match ext.as_str() {
        "c" => Ok(FileKind::Source(match (flavor, force_edg_c) {
            (Flavor::C, _) => Lang::C,
            (Flavor::Cpp, true) => Lang::EdgC,
            // g++ compiles `.c` as C++.
            (Flavor::Cpp, false) => Lang::Cpp,
        })),
        "i" => Ok(FileKind::Source(match (flavor, force_edg_c) {
            (Flavor::Cpp, true) => Lang::EdgC,
            _ => Lang::Preprocessed,
        })),
        "s" | "S" => Ok(FileKind::Source(Lang::Assembler)),
        "o" | "obj" | "lo" => Ok(FileKind::LinkObject),
        "a" => Ok(FileKind::LinkArchive),
        "so" => Ok(FileKind::LinkShared),
        "C" | "cc" | "cpp" | "cxx" | "c++" | "CPP" | "cp" | "ii" | "hh" | "hpp" | "hxx" | "h" => match flavor {
            Flavor::C => Err(format!("C++ input '{}' is not supported", Path::new(path).display())),
            Flavor::Cpp => Ok(FileKind::Source(Lang::Cpp)),
        },
        _ if name.contains(".so.") => Ok(FileKind::LinkShared),
        _ => Err(format!("unrecognized file extension for '{}'; use -x to specify its language", Path::new(path).display())),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FileKind {
    Source(Lang),
    LinkObject,
    LinkArchive,
    LinkShared,
}

fn push_path(job: &mut Job, path: OsString, forced: Option<Lang>) -> Result<(), String> {
    if let Some(lang) = forced {
        // `-x c` names the C language; under `--edg-c` that means
        // EDG's C frontend rather than the native pipeline.
        let lang = match (lang, job.flavor, job.force_edg_c) {
            (Lang::C, Flavor::Cpp, true) => Lang::EdgC,
            _ => lang,
        };
        job.push_compilable(path, lang);
        return Ok(());
    }
    match classify_extension(&path, job.flavor, job.force_edg_c)? {
        FileKind::Source(lang) => job.push_compilable(path, lang),
        FileKind::LinkObject | FileKind::LinkArchive | FileKind::LinkShared => job.order.push(OrderItem::LinkArg(path)),
    }
    Ok(())
}

/// Parse one `-x` language name.
fn parse_lang(name: &OsStr, flavor: Flavor) -> Result<Option<Lang>, String> {
    match name.to_str() {
        Some("c") => Ok(Some(Lang::C)),
        Some("cpp-output") => Ok(Some(Lang::Preprocessed)),
        Some("assembler") => Ok(Some(Lang::Assembler)),
        Some("none") => Ok(None),
        Some("c++") => match flavor {
            Flavor::C => Err("C++ input is not supported".into()),
            Flavor::Cpp => Ok(Some(Lang::Cpp)),
        },
        Some("c-header" | "c++-header") => Err("precompiled headers are not supported".into()),
        _ => Err(format!("language not recognized: '{}'", name.to_string_lossy())),
    }
}

/// Parse argv (already response-file-expanded) into a `Job`.
/// Unknown `-...` options warn and are dropped; `-o` is last-wins;
/// the last of `-c`/`-E`/`-M`/`-MM`/`-fsyntax-only`/`--emit-mir`/
/// `--emit-full-mir` picks the action.
pub fn parse_args(args: &[OsString]) -> Result<Job, String> {
    parse_args_flavor(args, Flavor::C)
}

pub fn parse_args_flavor(args: &[OsString], flavor: Flavor) -> Result<Job, String> {
    let mut job = Job { flavor, ..Job::default() };
    // `--edg-c` is position-independent (like `-o`'s last-wins, not
    // like `-x`'s running state): pre-scan so a `.c` before the flag
    // classifies the same as one after it. Stops at `--`, where
    // everything after is a filename.
    job.force_edg_c = args.iter().take_while(|a| a.as_os_str() != "--").any(|a| a.as_os_str() == "--edg-c");
    if job.force_edg_c && flavor == Flavor::C {
        return Err("--edg-c requires glcpp (EDG is not linked into glcc)".into());
    }
    let mut lang: Option<Lang> = None;
    let mut end_opts = false;
    let mut pos = 0;
    while pos < args.len() {
        let arg = &args[pos];
        if end_opts {
            push_path(&mut job, arg.clone(), lang)?;
            pos += 1;
            continue;
        }
        if arg == "--" {
            end_opts = true;
            pos += 1;
            continue;
        }
        let raw = arg.as_encoded_bytes();
        if raw == b"-" {
            return Err("reading from standard input is not supported; pass a file".into());
        }
        if !(raw.len() > 1 && raw[0] == b'-') {
            push_path(&mut job, arg.clone(), lang)?;
            pos += 1;
            continue;
        }
        let s = arg.to_string_lossy();
        match s.as_ref() {
            "-c" => job.action = Action::Compile,
            "-E" => job.action = Action::Preprocess,
            "-S" => return Err("-S (assembly output) is not supported by glcc".into()),
            "-M" => {
                job.action = Action::Deps;
                job.deps_sys_excluded = false;
            }
            "-MM" => {
                job.action = Action::Deps;
                job.deps_sys_excluded = true;
            }
            "-MD" => job.depgen = Some(false),
            "-MMD" => job.depgen = Some(true),
            "-MP" => job.dep_phony = true,
            "-MG" => job.dep_extra.push(OsString::from("-MG")),
            "-fsyntax-only" => job.action = Action::SyntaxOnly,
            "--emit-mir" => job.action = Action::EmitMir,
            "--emit-full-mir" => job.action = Action::EmitFullMir,
            "--emit-isa" => job.action = Action::EmitIsa,
            "--emit-spirv" => job.action = Action::EmitSpirv,
            "--emit-rsx" => job.action = Action::EmitRsx,
            "--emit-xenos" => job.action = Action::EmitXenos,
            // Accepted by the pre-scan above (which also rejects it
            // for the C flavor); nothing position-dependent to do here.
            "--edg-c" => {}
            "-v" | "--verbose" => job.verbose = true,
            "-###" | "--dry-run" => {
                job.dry_run = true;
                job.verbose = true;
            }
            "-static" => job.order.push(OrderItem::LinkArg(arg.clone())),
            "-shared" => {
                job.shared = true;
                job.order.push(OrderItem::LinkArg(arg.clone()));
            }
            "-static-pie" | "-pie" | "-no-pie" | "-nopie" | "-pthread" | "-pthreads" | "-s" | "-r" | "--relocatable" | "-nostdlib" | "-nostartfiles" | "-nodefaultlibs"
            | "-static-libgcc" | "-shared-libgcc" | "-static-libstdc++" => {
                if s.as_ref() == "-r" || s.as_ref() == "--relocatable" {
                    job.relocatable = true;
                }
                job.order.push(OrderItem::LinkArg(arg.clone()));
            }
            "-undef" | "-nostdinc" | "-nostdinc++" | "-H" | "-C" | "-CC" | "-P" | "-dM" | "-dD" | "-dN" | "-trigraphs" | "-no-trigraphs" => job.cpp.push(arg.clone()),
            "-pedantic" | "-w" | "-pipe" | "-time" | "-Q" => {}
            "-pedantic-errors" => job.pedantic_errors = true,
            "-ffast-math" => job.fast_math = true,
            "-fno-fast-math" => job.fast_math = false,
            "-finstrument-functions" => job.instrument_functions = true,
            "-fno-instrument-functions" => job.instrument_functions = false,
            "-fshort-wchar" => job.short_wchar = true,
            "-fno-short-wchar" => job.short_wchar = false,
            "-o" | "-x" | "-e" | "-u" | "-z" | "-T" | "-Xlinker" | "-Xpreprocessor" | "-MF" | "-MT" | "-MQ" | "-include" | "-imacros" | "-isystem" | "-idirafter" | "-iquote"
            | "-l" | "-L" | "-I" | "-D" | "-U" => {
                let flag = s.into_owned();
                let val = attached_or_next(args, &mut pos, flag.len(), &flag)?;
                handle_valued(&mut job, &mut lang, &flag, val)?;
            }
            _ => {
                // `-f[no-]builtin[<name>]`: disable (or re-enable)
                // builtin treatment of plain spellings, last wins.
                if s == "-fno-builtin" {
                    if !job.no_builtin.iter().any(|n| n == "*") {
                        job.no_builtin.push("*".to_string());
                    }
                } else if let Some(name) = s.strip_prefix("-fno-builtin-") {
                    if !job.no_builtin.iter().any(|n| n == name) {
                        job.no_builtin.push(name.to_string());
                    }
                } else if s == "-fbuiltin" {
                    job.no_builtin.clear();
                } else if let Some(name) = s.strip_prefix("-fbuiltin-") {
                    job.no_builtin.retain(|n| n != name);
                } else if s == "-save-temps" || s == "-save-temps=cwd" {
                    job.save_temps = SaveTemps::Cwd;
                } else if s == "-save-temps=obj" {
                    job.save_temps = SaveTemps::Obj;
                } else if s.starts_with("-save-temps") {
                    return Err("invalid argument to '-save-temps' (expected 'cwd' or 'obj')".into());
                } else if let Some(flag) = split_valued(&s) {
                    handle_valued(&mut job, &mut lang, flag, strip_prefix(arg, flag.len()))?;
                } else if let Some(rest) = s.strip_prefix("--sysroot=") {
                    job.cpp.push(OsString::from(format!("--sysroot={rest}")));
                    job.order.push(OrderItem::LinkArg(OsString::from(format!("--sysroot={rest}"))));
                } else if s.starts_with("--param") {
                    // Nothing to tune, but a separate-spelling value must
                    // still be consumed so it is not read as an input file.
                    if !s.contains('=') {
                        let _ = attached_or_next(args, &mut pos, s.len(), "--param")?;
                    }
                } else if let Some(rest) = s.strip_prefix("--target=") {
                    job.target = parse_target(rest)?;
                } else if s == "--target" {
                    let val = attached_or_next(args, &mut pos, s.len(), "--target")?;
                    job.target = parse_target(&val.to_string_lossy())?;
                } else if s == "--pp" {
                    let val = attached_or_next(args, &mut pos, s.len(), "--pp")?;
                    let text = val.to_string_lossy().into_owned();
                    match text.as_str() {
                        "native" => job.pp_native = Some(true),
                        "clang" => job.pp_native = Some(false),
                        _ => return Err("invalid argument to '--pp' (expected 'native' or 'clang')".to_string()),
                    }
                } else if let Some(rest) = s.strip_prefix("--pp=") {
                    match rest {
                        "native" => job.pp_native = Some(true),
                        "clang" => job.pp_native = Some(false),
                        _ => return Err("invalid argument to '--pp' (expected 'native' or 'clang')".to_string()),
                    }
                } else if let Some(rest) = s.strip_prefix("--wasm-data-base=") {
                    job.wasm_data_base = parse_data_base(rest)?;
                } else if s == "--wasm-data-base" {
                    let val = attached_or_next(args, &mut pos, s.len(), "--wasm-data-base")?;
                    job.wasm_data_base = parse_data_base(&val.to_string_lossy())?;
                } else if s == "--error-format" {
                    let val = attached_or_next(args, &mut pos, s.len(), "--error-format")?;
                    job.error_format = ErrorFormat::parse(&val.to_string_lossy())?;
                } else if let Some(rest) = s.strip_prefix("--error-format=") {
                    job.error_format = ErrorFormat::parse(rest)?;
                } else if s.starts_with("-std=") || s == "-ansi" {
                    if s == "-ansi" {
                        if flavor == Flavor::Cpp {
                            // `g++ -ansi` selects C++98.
                            job.cxx_std = Some(OsString::from("--c++03"));
                        } else {
                            // `-ansi` means C90, like gcc.
                            job.lang_std = Some(Std::C89);
                        }
                    } else {
                        let value = s.strip_prefix("-std=").expect("checked prefix");
                        match Std::parse(value) {
                            Some(std) => job.lang_std = Some(std),
                            None if flavor == Flavor::Cpp => match cxx_std_flag(value) {
                                Some(flag) => job.cxx_std = Some(OsString::from(flag)),
                                None => return Err(format!("invalid argument to '-std=' (unrecognized standard '{value}')")),
                            },
                            None => return Err(format!("invalid argument to '-std=' (unrecognized standard '{value}')")),
                        }
                    }
                    // The preprocessor still sees the C flag itself
                    // (`__STDC_VERSION__`, its include search); the C++
                    // dialect is forwarded to cpfe through `cxx_std`.
                    if flavor == Flavor::C {
                        job.cpp.push(arg.clone());
                    }
                } else if s == "--wasm-import-memory" {
                    job.wasm_import_memory = true;
                } else if s == "--wasm-import-globals" {
                    job.wasm_import_globals = true;
                } else if s == "--wasm-import-table" {
                    job.wasm_import_table = true;
                } else if s == "-mcmodel=kernel" {
                    job.kernel_code_model = true;
                } else if s.starts_with("-mcmodel=") {
                    job.kernel_code_model = false;
                } else if s.starts_with("-mno-sse") || s.starts_with("-mno-avx") {
                    job.no_sse = true;
                } else if s.starts_with("-msse") || s.starts_with("-mavx") {
                    job.no_sse = false;
                } else if s == "-O0" {
                    job.opt_level = OptLevel::None;
                } else if s == "-Os" {
                    job.opt_level = OptLevel::Size;
                } else if s == "-Oz" {
                    job.opt_level = OptLevel::MinSize;
                } else if s == "-O2" {
                    job.opt_level = OptLevel::Speed;
                } else if s.starts_with("-O") || s == "-G" {
                    // `-O3`/`-Ofast`: aggressive. Bare `-O`, `-O1`,
                    // and `-Og`: One. Anything else starting with
                    // `-O` (spurious spellings) stays One, as before.
                    // Last `-O*` wins.
                    job.opt_level = if s == "-O3" || s == "-Ofast" { OptLevel::Aggressive } else { OptLevel::One };
                } else if s.starts_with("-g") {
                    // Debug knobs: `-g` (any level but `-g0`) emits
                    // DWARF; `-g0` disables it again (last wins, like gcc).
                    job.debug = s != "-g0";
                } else if let Some(rest) = s.strip_prefix("-Wl,") {
                    // Before `-W` below: `-Wl,...` starts with `-W`.
                    let _ = rest;
                    job.order.push(OrderItem::LinkArg(arg.clone()));
                } else if let Some(rest) = s.strip_prefix("-Wa,") {
                    if !rest.is_empty() {
                        job.as_args.push(OsString::from(rest));
                    }
                } else if let Some(rest) = s.strip_prefix("-Wp,") {
                    // `-Wp,-MD,foo.d` sets depfile generation like
                    // `-MD -MF foo.d`; anything else forwards comma-split.
                    let parts: Vec<&str> = rest.split(',').collect();
                    match parts.as_slice() {
                        ["-MD", file] | ["-MMD", file] => {
                            job.depgen = Some(parts[0] == "-MMD");
                            job.dep_file = Some(OsString::from(*file));
                        }
                        _ => {
                            for p in parts {
                                job.cpp.push(OsString::from(p));
                            }
                        }
                    }
                } else if s.starts_with("-W") {
                    // Diagnostics we never emit need no configuration.
                } else if let Some(rest) = s.strip_prefix("-fuse-ld=") {
                    job.use_ld = Some(OsString::from(rest));
                    job.order.push(OrderItem::LinkArg(arg.clone()));
                } else if s.starts_with("-flto") {
                    job.warn("link-time optimization is not supported; continuing without it");
                } else if s.starts_with("-fsanitize") {
                    job.warn(format!("sanitizers are not supported; ignoring '{s}'"));
                } else if s.starts_with("-fprofile") || s == "-ftest-coverage" || s == "--coverage" {
                    job.warn(format!("coverage/profiling instrumentation is not supported; ignoring '{s}'"));
                } else if s == "-pg" || s == "-p" {
                    job.warn(format!("profiling instrumentation is not supported; ignoring '{s}'"));
                } else if s == "-fglcc-async" {
                    job.async_enabled = true;
                } else if flavor == Flavor::Cpp && (s == "-fconcepts" || s == "-fconcepts-ts") {
                    job.concepts = Some(true);
                } else if flavor == Flavor::Cpp && (s == "-fno-concepts" || s == "-fno-concepts-ts") {
                    job.concepts = Some(false);
                } else if flavor == Flavor::Cpp && s.starts_with("-fconcepts-diagnostics-depth") {
                    // EDG has no equivalent depth knob; it does not change
                    // whether concepts are accepted.
                } else if flavor == Flavor::Cpp && s == "-fcoroutines" {
                    job.coroutines = Some(true);
                } else if flavor == Flavor::Cpp && s == "-fno-coroutines" {
                    job.coroutines = Some(false);
                } else if matches!(s.as_ref(), "-funsigned-bitfields" | "-fno-signed-bitfields") {
                    job.unsigned_bitfields = Some(true);
                } else if matches!(s.as_ref(), "-fsigned-bitfields" | "-fno-unsigned-bitfields") {
                    job.unsigned_bitfields = Some(false);
                } else if flavor == Flavor::Cpp && (s == "-faligned-new" || s == "-fno-aligned-new") {
                    job.aligned_new = Some(s == "-faligned-new");
                } else if flavor == Flavor::Cpp && (s == "-fchar8_t" || s == "-fno-char8_t") {
                    job.char8_t = Some(s == "-fchar8_t");
                } else if flavor == Flavor::Cpp && (s == "-fsized-deallocation" || s == "-fno-sized-deallocation") {
                    job.sized_deallocation = Some(s == "-fsized-deallocation");
                } else if flavor == Flavor::Cpp && (s == "-fcontracts" || s == "-fno-contracts" || s.starts_with("-fcontract-")) {
                    // Accepted so GCC test options do not become hard
                    // errors, but this EDG release has no contract support
                    // to forward it to (see `cxx_feature_args`).
                    job.contracts = Some(!s.starts_with("-fno-"));
                } else if s == "-fprism" {
                    job.prism = true;
                } else if s == "-fno-prism" {
                    job.prism = false;
                } else if s == "-fgnu-extensions" {
                    job.ext_gnu = Some(true);
                } else if s == "-fno-gnu-extensions" {
                    job.ext_gnu = Some(false);
                } else if s == "-fms-extensions" {
                    job.ext_ms = Some(true);
                } else if s == "-fno-ms-extensions" {
                    job.ext_ms = Some(false);
                } else if s == "-fclang-extensions" {
                    job.ext_clang = Some(true);
                } else if s == "-fno-clang-extensions" {
                    job.ext_clang = Some(false);
                } else if matches!(s.as_ref(), "-fpic" | "-fPIC" | "-fpie" | "-fPIE") {
                    // Cranelift has one PIC mode: PIE is PIC without
                    // symbol preemption, which this backend does not
                    // model separately.
                    job.pic = true;
                    // Also lets clang -E define __PIC__/__PIE__ to match.
                    job.cpp.push(arg.clone());
                } else if matches!(s.as_ref(), "-fno-pic" | "-fno-PIC" | "-fno-pie" | "-fno-PIE") {
                    job.pic = false;
                    job.cpp.push(arg.clone());
                } else if matches!(s.as_ref(), "-fintegrated-as" | "-integrated-as" | "-fasm") {
                    job.integrated_as = true;
                } else if matches!(s.as_ref(), "-fno-integrated-as" | "-fno-asm") {
                    job.integrated_as = false;
                } else if let Some(rest) = s.strip_prefix("-fbackend=") {
                    let Some(backend) = Backend::from_name(rest) else {
                        // Distinguish a backend this build omitted from a
                        // name nothing implements: the former is fixable
                        // with a feature flag.
                        if matches!(rest, "cranelift" | "native") {
                            return Err(format!(
                                "the '{rest}' backend is not enabled in this build (enabled backends: {}); rebuild with --features {rest}",
                                Backend::enabled_names()
                            ));
                        }
                        return Err(format!("unknown backend '{rest}' (available: {})", Backend::enabled_names()));
                    };
                    job.backend = backend;
                    job.backend_explicit = true;
                } else if s.starts_with("-f") {
                    // Spelling and machine-independent codegen flags:
                    // nothing to configure.
                } else if s == "-mwindows" || s == "-mconsole" {
                    // MinGW's subsystem selector: the link driver's specs
                    // add the matching PE subsystem and GUI libraries.
                    job.order.push(OrderItem::LinkArg(arg.clone()));
                } else if s == "-m32" || s == "-mx32" {
                    return Err("32-bit targets are not supported; glcc always builds LP64".into());
                } else if s.starts_with("-m") {
                    // `-mabi=lp64` selects soft-float RISC-V objects
                    // (the kernel build); `lp64d`/`ilp32d` select the
                    // default hard-float objects.
                    if let Some(v) = s.strip_prefix("-mabi=") {
                        match v {
                            "lp64" | "ilp32" => {
                                job.riscv_soft_float = true;
                                job.aarch64_soft_float = true;
                            }
                            "lp64d" | "ilp32d" | "lp64f" | "ilp32f" => {
                                job.riscv_soft_float = false;
                                job.aarch64_soft_float = false;
                            }
                            _ => {}
                        }
                    }
                    // `-m64`, `-march=`, `-mtune=`: the target is
                    // fixed native 64-bit.
                } else if s == "-B" || s.starts_with("-B") || s.starts_with("-V") || s.starts_with("-specs") {
                    // Linker search paths, version selection, specs
                    // files: nothing to honor.
                } else {
                    job.warn(format!("unrecognized option '{s}'; ignoring"));
                }
            }
        }
        pos += 1;
    }
    // The C++ front end has no MSVC-ABI support: decline that target
    // outright instead of compiling it with the mingw-w64 EDG settings
    // and an MSVC link. C compilation keeps the target.
    if flavor == Flavor::Cpp && job.target == Target::WINDOWS_X86_64 {
        return Err("C++ compilation for the MSVC ABI (x86_64-pc-windows-msvc) is not supported; use --target=x86_64-pc-windows-gnu".into());
    }
    if !job.backend_explicit {
        job.backend = default_backend(&job.target);
    }
    // The flavor's implicit runtime libraries depend on the target, so
    // they are added once the target is known, ahead of any user `-l`.
    job.link_libs.splice(0..0, default_link_libs(job.flavor, job.target));
    if job.prism {
        // `prism.h` refuses to compile outside the dialect; both
        // preprocessor paths need the define (the clang path takes it
        // as a forwarded argument, the native one as a predefine).
        job.cpp.push(OsString::from("-D__GLCC_PRISM__=1"));
    }
    if job.contracts == Some(true) {
        job.warn("contracts are not supported by this EDG front end; ignoring '-fcontracts'");
    }
    if job.short_wchar {
        job.target.wchar_size = 2;
    }
    Ok(job)
}

/// Map a C++ `-std=` value to EDG's dialect switch. `g++` accepts the
/// standard, pre-standard, and GNU spellings; EDG names its switches by
/// release year (`--c++03`, `--c++11`, ...).
fn cxx_std_flag(value: &str) -> Option<&'static str> {
    let base = value.strip_prefix("gnu++").or_else(|| value.strip_prefix("c++"))?;
    match base {
        "98" | "03" => Some("--c++03"),
        "0x" | "11" => Some("--c++11"),
        "1y" | "14" => Some("--c++14"),
        "1z" | "17" => Some("--c++17"),
        "2a" | "20" => Some("--c++20"),
        "2b" | "23" => Some("--c++23"),
        "2c" | "26" => Some("--c++26"),
        _ => None,
    }
}

/// Split response-file text like gcc: whitespace-separated,
/// honoring single/double quotes and backslash escapes.
pub(crate) fn split_response(text: &str) -> Vec<OsString> {
    let mut out = Vec::new();
    let mut cur = OsString::new();
    let mut quote: Option<char> = None;
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        match (quote, c) {
            (None, '\'') | (None, '"') => quote = Some(c),
            (Some(q), c) if c == q => quote = None,
            (None, c) if c.is_whitespace() => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            (_, '\\') => {
                if let Some(e) = chars.next() {
                    cur.push(e.to_string());
                }
            }
            _ => cur.push(c.to_string()),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Expand `@file` arguments in place (depth-capped against cycles).
pub fn expand_response_files(args: Vec<OsString>, read: &dyn Fn(&Path) -> std::io::Result<String>) -> Result<Vec<OsString>, String> {
    fn expand(args: Vec<OsString>, read: &dyn Fn(&Path) -> std::io::Result<String>, depth: usize, out: &mut Vec<OsString>) -> Result<(), String> {
        if depth > 16 {
            return Err("response files nested too deeply".into());
        }
        for arg in args {
            let raw = arg.as_encoded_bytes();
            if raw.starts_with(b"@") && raw.len() > 1 {
                let name = strip_prefix(&arg, 1);
                let path = Path::new(&name);
                let text = read(path).map_err(|e| format!("cannot read response file '{}': {e}", path.display()))?;
                expand(split_response(&text), read, depth + 1, out)?;
            } else {
                out.push(arg);
            }
        }
        Ok(())
    }
    let mut out = Vec::with_capacity(args.len());
    expand(args, read, 0, &mut out)?;
    Ok(out)
}
