//! Driver entry point: standalone queries, help/version, and dispatch
//! from `Action` to the compile/preprocess/link pipelines.

use std::ffi::OsString;
use std::process::Command;

use glcc_frontend::target::{Env, Os, Target};

use super::args::{expand_response_files, parse_args_flavor};
use super::compile::{do_compile, do_emit_mir, do_emit_shader, do_syntax_only};
use super::edg::{resolve_edg_root, resolve_libc_dir};
use super::env::link_driver;
use super::job::{Action, Flavor};
use super::link::do_link;
use super::preprocess::{do_deps, do_preprocess, run_depgen};
use super::process::{Ctx, Fail};

fn driver_name(f: Flavor) -> &'static str {
    match f {
        Flavor::C => "glcc",
        Flavor::Cpp => "glcpp",
    }
}

fn print_help(flavor: Flavor) {
    let prog = driver_name(flavor);
    let cpp = flavor == Flavor::Cpp;
    let intro = if cpp {
        "C++ driver: EDG front end, glcc backends, system link driver."
    } else {
        "C driver with a gcc-compatible command line."
    };
    let lang_x_cpp = if cpp { ", c++" } else { "" };
    let cpp_feature_help = if cpp {
        "\
  --edg-c             compile C inputs (.c, -x c, .i) with EDG's C
                      front end instead of the native one
  -f[no-]concepts, -f[no-]concepts-ts, -f[no-]coroutines,
  -f[no-]aligned-new, -f[no-]char8_t, -f[no-]sized-deallocation,
  -f[no-]signed-bitfields, -f[no-]unsigned-bitfields
                      forwarded to EDG
  -f[no-]contracts    accepted, with a warning: EDG has no contracts
"
    } else {
        ""
    };
    let cpp_input_error = if cpp { "" } else { "  C++ inputs          use glcpp instead\n" };
    let cpp_env_help = if cpp {
        "\
  GLCPP_EDG     EDG checkout root
  GLCPP_LIB_DIR directory containing libC.a
"
    } else {
        ""
    };
    print!(
        "\
Usage: {prog} [options] file...

{intro} 64-bit only.

Actions (last one wins):
  -c                  compile only: <stem>.o per input
                      (with -o: single input only)
  -E                  preprocess only: stdout, or -o file
  -M, -MM             dependency rule: stdout, or -o file
                      (-MM leaves out system headers)
  -MD, -MMD           also write a .d file (with -c or linking);
                      -MF file, -MT/-MQ target, -MP, -MG as in gcc
  -fsyntax-only       parse and check only
  --emit-mir          print MIR instead of compiling (stdout or -o);
                      the -O level still applies
  --emit-full-mir     --emit-mir with a source location per instruction
  -S                  not supported
  (default)           compile and link: a.out, or -o file
                      (-o x.a archives, -o x.so links shared)

  -o file             output file (attached: -ofile)
  -x lang             language of following inputs: c, cpp-output,
                      assembler, none{lang_x_cpp}
  -save-temps[=cwd|=obj]
                      keep <stem>.i, plus EDG output for C++
                      inputs. =obj: beside the -c object; linking
                      has no objects, so =obj means cwd there
  -v, --verbose       echo commands before running them
  -###, --dry-run     echo commands, run nothing
  -dumpmachine        print the --target triple
  -dumpversion, -print-search-dirs, -print-file-name=...
                      answered via the system driver
  --                  rest are files, even if they start with -
  @file               read options from a response file

Preprocessing (built-in glcc_pp by default):
  -I, -D, -U          include path / define / undefine,
                      attached or separate
  -include, -imacros, -isystem, -idirafter, -iquote, -iprefix,
  -iwithprefix, -iwithprefixbefore
                      attached or separate
  -nostdinc, -nostdinc++, -undef, -P, -dM, -dD, -dN, -H, -C, -CC,
  -trigraphs, -no-trigraphs
  -Wp,a,b             preprocessor flags, comma-split
  -Xpreprocessor arg  preprocessor flag
  --pp=native|clang   preprocessor to use (separate spelling works
                      too). Default: native, unless
                      GLCC_PP names a program, or -dD/-dN/-H/-C/-CC
                      is given (those use clang unless --pp=native)

Language:
  -std=<std>, -ansi   C: c89..c2y, gnu89..gnu2y (default gnu17;
                      -ansi is c89). glcpp forwards c++98..c++26
                      and gnu++ spellings to EDG (-ansi is c++98)
  -f[no-]gnu-extensions
  -f[no-]ms-extensions
  -f[no-]clang-extensions
                      vendor spellings (__asm__, __declspec,
                      _Float32, ...); all on by default
  -pedantic-errors    standard violations are errors
  --error-format=human|json
                      codespan diagnostics (default), or one JSON
                      object with a diagnostics array. Separate
                      spelling works too
{cpp_feature_help}
Code generation:
  -O0                 no optimization (default)
  -O, -O1, -Og        optimize, without unrolling or vectorizing code
  -O2                 optimize for speed (unroll + vectorize)
  -O3, -Ofast         optimize for speed, aggressively
  -Os, -Oz            optimize for size (last -O* wins for all)
  -g                  debug info (default); -g0 disables it.
                      Any other -g* enables it; last -g* wins
  -fpic/-fPIC/-fpie/-fPIE, -fno-pic/-fno-PIC/-fno-pie/-fno-PIE
                      PIC addressing, on by default. Last wins.
                      No effect with the native backend
  -mcmodel=kernel     kernel addressing; another -mcmodel= undoes it
  -fbackend=<name>    cranelift or native, if compiled into this
                      build. Default: first built-in backend that
                      supports the target (cranelift if built in,
                      else native)
  -fintegrated-as     assemble with the built-in glasm assembler
                      (x86_64/aarch64 targets). -fno-integrated-as,
                      the default, uses an external assembler
  -fglcc-async        __attribute__((async)) functions,
                      _Future(T), __builtin_await
  -fprism             Prism shader dialect. Output goes through
                      --emit-isa, --emit-spirv, --emit-rsx or
                      --emit-xenos; those flags require -fprism,
                      and -fprism cannot be combined with -c/link

Linking (forwarded to the link driver unless noted):
  -L, -l              library path / library, attached or separate
  -Wl,a,b             linker flags, comma-split
  -Wa,a,b             assembler flags, comma-split
  -Xlinker arg        linker flag
  -e, -u, -z, -T      entry symbol, undefined symbol, linker flag,
                      linker script (each takes an argument)
  -shared, -r, --relocatable
  -static, -pie, -no-pie, -nopie, -static-pie, -s, -pthread,
  -pthreads, -nostdlib, -nostartfiles, -nodefaultlibs,
  -static-libgcc, -shared-libgcc, -static-libstdc++
  --sysroot=<dir>     also passed to the preprocessor
  -fuse-ld=<ld>       linker selection. Default: mold if installed,
                      else the system default (gcc-shaped links)
  -mwindows, -mconsole

Targets:
  --target=<triple>   also `--target <triple>`. Exactly a Rust
                      triple: x86_64-unknown-linux-gnu,
                      aarch64-unknown-linux-gnu,
                      riscv64gc-unknown-linux-gnu,
                      powerpc64-unknown-linux-gnu (big-endian),
                      powerpc64-unknown-ps3 (big-endian, ILP32),
                      x86_64-pc-windows-msvc, or
                      x86_64-pc-windows-gnu. Short names and
                      other spellings are rejected. Host target
                      by default. C++ compilation declines the
                      MSVC triple; use x86_64-pc-windows-gnu
                      there. Sets type sizes and forwards
                      --target= to clang and the link driver
                      where needed.
                      Cross linking needs GLCC_CC naming a driver
                      for the target. Backend gaps: cranelift has
                      no ppc64, native has no riscv64.

Accepted and ignored:
  -W*, -pedantic, -w, -pipe, -time, -Q, --param..., -B..., -V...,
  -specs..., -m64 and other -m... not listed above, other -f...
Warned and ignored:
  -flto*, -fsanitize*, -fprofile*, -ftest-coverage, --coverage,
  -pg, -p, unrecognized options
Errors:
  -m32, -mx32         LP64 only
  -x c-header / c++-header
                      no precompiled headers
  bad values for -std=, --target=, --pp=, --error-format=,
  -fbackend=, -save-temps=
{cpp_input_error}  - as input          stdin is not read; name a file

Environment:
  GLCC_PP     preprocessor program for the clang path. Unset,
              empty or \"native\" keeps glcc_pp (see --pp)
  GLCC_CC     link driver (default cc; the discovered mingw gcc
              for mingw targets)
  GLCC_LD     MSVC linker for Windows-target links on a Windows
              host (default link.exe; e.g. lld-link)
  GLCC_AR     MSVC librarian for -o x.a (default lib.exe)
  GLCC_AS     assembler for .s inputs and generated asm
  GLCC_RT     runtime file to link instead of the staged one
              (glccrt.o, or glccrt-win64.lib/-mingw.a)
  GLCC_INCLUDE  directory with glcc's own headers (tgmath.h)
{cpp_env_help}
Examples:
  glcc -O2 -Iinc -DFOO=1 -c foo.c -o foo.o
  glcc foo.o bar.o -Llib -lfoo -o prog
  make CC=glcc CFLAGS='-O2 -Wall'
"
    );
}

fn print_version(flavor: Flavor) {
    println!(
        "{} {} ({} backend; GCC-compatible command driver)",
        driver_name(flavor),
        env!("CARGO_PKG_VERSION"),
        if cfg!(feature = "cranelift") { "Cranelift" } else { "native" }
    );
}

/// Run `cc <flag>` and print its stdout (for -print-search-dirs and
/// friends, where the system driver's answer is the compatible one).
/// `-dumpmachine` answers with the triple being compiled for, not the
/// host's.
fn delegate_cc(flag: &str, target: Target) -> i32 {
    if flag == "-dumpmachine" {
        println!("{}", target.triple());
        return 0;
    }
    match Command::new(link_driver(&target)).arg(flag).output() {
        Ok(out) if out.status.success() => {
            print!("{}", String::from_utf8_lossy(&out.stdout));
            0
        }
        _ => {
            if flag == "-dumpversion" {
                println!("{}", env!("CARGO_PKG_VERSION"));
                return 0;
            }
            eprintln!("glcc: error: cannot query system driver for '{flag}'");
            1
        }
    }
}

/// Standalone queries, honored wherever they appear before `--`.
/// Returns `Some(code)` when the driver should exit immediately.
fn prescan(argv: &[OsString], flavor: Flavor) -> Option<i32> {
    let target = argv_target(argv);
    for a in argv {
        if a == "--" {
            break;
        }
        if a == "--help" {
            print_help(flavor);
            return Some(0);
        }
        if a == "--version" {
            print_version(flavor);
            return Some(0);
        }
        if a == "-dumpmachine" || a == "-dumpversion" {
            return Some(delegate_cc(a.to_str().unwrap(), target));
        }
        if a == "-print-search-dirs" {
            return Some(delegate_cc("-print-search-dirs", target));
        }
        if a.to_string_lossy().starts_with("-print-file-name=") {
            return Some(delegate_cc(&a.to_string_lossy(), target));
        }
    }
    None
}

/// The `--target=` selection in `argv` (stopping at `--`), or native
/// when absent or unparsable (parse errors surface later in `run`).
fn argv_target(argv: &[OsString]) -> Target {
    let mut target = Target::native();
    let mut it = argv.iter();
    while let Some(a) = it.next() {
        if a == "--" {
            break;
        }
        let s = a.to_string_lossy();
        if let Some(rest) = s.strip_prefix("--target=") {
            if let Some(t) = Target::from_rust_triple(rest) {
                target = t;
            }
        } else if s == "--target"
            && let Some(next) = it.next()
            && let Some(t) = Target::from_rust_triple(&next.to_string_lossy())
        {
            target = t;
        }
    }
    target
}

/// Make the mingw-w64 toolchain's `bin` visible to child processes. Windows
/// resolves a process's DLLs through `PATH`, not beside the executable, so
/// the cross driver's `cc1`/`as`/`ld` fail to start unless their directory
/// is on it. Appended, not prepended: host tools keep their precedence for
/// every other target. `PATH` is process-global and this runs before any
/// child is spawned.
fn ensure_mingw_path(target: &Target) {
    if target.os != Os::Windows || target.env != Env::Gnu {
        return;
    }
    if let Some(dirs) = glcc_toolchain::mingw_dirs(target.triple())
        && let Some(path) = dirs.env_path()
    {
        // SAFETY: the driver spawns its children only after this point.
        unsafe { std::env::set_var("PATH", path) };
    }
}

/// Driver entry point: argument vector without `argv[0]`; returns the
/// process exit code.
pub fn run(argv: Vec<OsString>, flavor: Flavor) -> i32 {
    if flavor != Flavor::Cpp {
        return run_inner(argv, flavor);
    }
    // EDG recurses once per nested template argument, initializer, and
    // expression level; pathological inputs (g++.dg/parse/stack1.C)
    // exceed the default 8 MiB main-thread stack. A roomier thread leaves
    // the per-frame stack cost of ordinary compilations unchanged.
    const STACK_SIZE: usize = 64 * 1024 * 1024;
    std::thread::Builder::new()
        .stack_size(STACK_SIZE)
        .spawn(move || run_inner(argv, flavor))
        .expect("spawn compiler thread")
        .join()
        .unwrap_or(101)
}

fn run_inner(argv: Vec<OsString>, flavor: Flavor) -> i32 {
    if let Some(code) = prescan(&argv, flavor) {
        return code;
    }
    let expanded = match expand_response_files(argv, &|p| std::fs::read_to_string(p)) {
        Ok(v) => v,
        Err(m) => {
            eprintln!("glcc: error: {m}");
            return 1;
        }
    };
    let mut job = match parse_args_flavor(&expanded, flavor) {
        Ok(j) => j,
        Err(m) => {
            eprintln!("glcc: error: {m}");
            return 1;
        }
    };
    if flavor == Flavor::Cpp && job.edg_root.is_none() {
        job.edg_root = resolve_edg_root();
    }
    ensure_mingw_path(&job.target);
    // EDG's `libC.a` is built for ELF only. mingw-w64 gets its C++
    // runtime from libstdc++/libsupc++, which implement the same
    // Itanium ABI EDG targets. (The MSVC target never reaches here for
    // C++: argument parsing declines it.)
    if flavor == Flavor::Cpp && job.target.os == Os::Linux {
        // EDG's runtime provides exception handling, RTTI, and friends.
        // Append it after the default C++ libraries: libstdc++ also
        // implements the standard `__cxa_vec_*` array new/delete ABI
        // (8-byte cookie and Itanium exception cleanup), while EDG's
        // copy is built for its variant-cookie runtime and breaks
        // `new[]`/`delete[]`. Keeping it last lets the standard
        // implementations win and still resolves EDG-only symbols.
        match resolve_libc_dir() {
            Some(dir) => {
                job.link_libs.push(OsString::from(format!("-L{}", dir.display())));
                job.link_libs.push(OsString::from("-lC"));
            }
            None if job.action == Action::Link => {
                eprintln!("glcpp: warning: libC.a not found (set GLCPP_LIB_DIR); C++ exception handling will fail to link");
            }
            None => {}
        }
    }
    for w in &job.warnings {
        eprintln!("glcc: warning: {w}");
    }
    if job.inputs.is_empty() && job.order.is_empty() {
        eprintln!("glcc: error: no input files");
        return 1;
    }
    let ctx = Ctx {
        verbose: job.verbose,
        dry_run: job.dry_run,
    };
    if job.prism && matches!(job.action, Action::Link | Action::Compile) {
        eprintln!("glcc: error: prism sources do not produce objects; use --emit-isa, --emit-spirv, --emit-rsx, or --emit-xenos");
        return 1;
    }
    let outcome = match job.action {
        Action::Preprocess => do_preprocess(&ctx, &job),
        Action::Deps => do_deps(&ctx, &job),
        Action::SyntaxOnly => do_syntax_only(&ctx, &job),
        Action::EmitMir => do_emit_mir(&ctx, &job, false),
        Action::EmitFullMir => do_emit_mir(&ctx, &job, true),
        Action::EmitIsa => do_emit_shader(&ctx, &job, glcc_prism::ShaderTarget::Isa),
        Action::EmitSpirv => do_emit_shader(&ctx, &job, glcc_prism::ShaderTarget::Spirv),
        Action::EmitRsx => do_emit_shader(&ctx, &job, glcc_prism::ShaderTarget::Rsx),
        Action::EmitXenos => do_emit_shader(&ctx, &job, glcc_prism::ShaderTarget::Xenos),
        Action::Compile => do_compile(&ctx, &job, None).and_then(|(produced, _)| {
            if job.depgen.is_some() {
                // `-MT` defaults to the real outputs here.
                let units: Vec<(OsString, Option<OsString>)> = produced.iter().map(|(p, o)| (p.clone(), Some(o.as_os_str().to_os_string()))).collect();
                run_depgen(&ctx, &job, &units)
            } else {
                Ok(())
            }
        }),
        Action::Link => do_link(&ctx, &job),
    };
    match outcome {
        Ok(()) => 0,
        Err(Fail::Msg(m)) => {
            eprintln!("glcc: error: {m}");
            1
        }
        Err(Fail::Quiet) => 1,
    }
}
