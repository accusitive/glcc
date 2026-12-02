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
    let edg_c_help = match flavor {
        Flavor::C => "",
        Flavor::Cpp => "  --edg-c            compile C inputs (.c, -x c, .i) with EDG's C\n                     frontend instead of the C++ frontend\n",
    };
    print!(
        "\
Usage: {prog} [options] file...
Drop-in GCC-style driver: preprocesses C++ to C (EDG cpfe, for glcpp), preprocesses C with clang,
compiles with the Cranelift or native backend, and links via the system driver with mold.

Actions (last of -c/-E/-M/-MM/-fsyntax-only/--emit-mir/--emit-full-mir wins):
  -c                 compile only; one .o per input (<stem>.o, or -o for one)
  -E                 preprocess to stdout (or -o); stops before compiling
  -M/-MM             dependency rules to stdout (or -o); -MM skips system headers
  -MD/-MMD           with -c/link: also write <stem>.d (-MF/-MT/-MP/-MG apply)
  -fsyntax-only      parse and check only; no output
  --emit-mir         print the MIR of each C input to stdout (or -o) and
                     stop; `-O*` selects how much of the pipeline runs
                     first, so `-O0 --emit-mir` prints the raw lowering
  --emit-full-mir    like --emit-mir, but every located instruction gets
                     a `; file:line:column` suffix with the source position
                     DWARF line info is generated from (much larger output)
  -S                 not supported (assembly listing)
  (default)          compile and link an executable (a.out, or -o)
  -save-temps[=cwd|=obj]
                     keep intermediates: <stem>.i (preprocessed C as the
                     frontend parses it) for C inputs, plus <stem>.int.c
                     (raw EDG-lowered C) for C++ inputs; in cwd, or beside
                     each -c object with =obj (link flow has no persistent
                     objects, so =obj falls back to cwd)
{edg_c_help}
Output detection (link step):
  -o FILE            output path; *.a archives via ar, *.so links shared
  -shared            link a shared object
  -r                 relocatable (partial) link
  -static, -pie, -no-pie, -static-pie, -s, -nostdlib, -nostartfiles,
  -nodefaultlibs     forwarded to the link, like gcc

Preprocessor (native glcc_pp by default; clang -E fallback):
  -I/-D/-U (joined or separate), -include/-imacros/-isystem/-idirafter/
  -iquote/-iprefix/-iwithprefix, -nostdinc, -undef, -std=, -ansi,
  -Wp,... (comma-split), -Xpreprocessor
  --pp=native|--pp=clang selects glcc_pp or clang -E per invocation;
  clang keeps -dM/-dD/-dN/-H/-C/-CC/-trigraphs jobs and GLCC_PP values
  that name another binary
Link (forwarded in argv order):
  -L/-l (joined or separate), -Wl,..., -Xlinker, -e/-u/-z/-T,
  --sysroot=, -fuse-ld= (default: mold when installed), -pthread
Codegen (last -O* wins, like gcc; default -O0):
  -fbackend=cranelift|native
                     code generator: Cranelift when the build has it
                     (default), else the in-repo native backend
                     (x86-64/aarch64/ppc64 Linux ELF). Each backend can
                     be compiled out with cargo features; selecting one
                     that is not built in is an error.
  -O0                no optimization, best debug fidelity
  -O1/-O2/-O3/-Og/-Ofast/bare -O  optimized (Cranelift `speed`)
  -Os/-Oz            optimize for size (Cranelift `speed_and_size`)
  -fno-pic/-fno-pie  direct addressing instead of PIC (default); useful for
                     freestanding or fixed-address images. -fpic/-fPIC and
                     -fpie/-fPIE re-enable PIC; last flag wins.
Extensions (glcc-specific):
  -fglcc-async       stackless coroutines: `__attribute__((async))` functions
                     return a `_Future(T)` handle, `__builtin_await` suspends
                     on one; needs the `glcc_async` runtime (frame hooks are
                     weak, see docs/async-abi.md)
  --error-format=human|json
                     frontend diagnostics: codespan on stderr (default), or
                     one JSON object with 1-based line/column and byte
                     offsets, for editors (Monaco and friends)
Language level:
  -std=<std>, -ansi  set the version the frontend parses (e.g. `-std=c11`
                     requires `_Static_assert`, C89 rejects it); the same
                     gcc/clang spellings are also forwarded to the
                     preprocessor (`__STDC_VERSION__`, include search).
                     Default: permissive C17.
  -f[no-]gnu-extensions
  -f[no-]ms-extensions
  -f[no-]clang-extensions
                     gate the parser's vendor spellings (GNU: `__asm__`,
                     `__attribute__`, `__int128`; MSVC: `__declspec`,
                     `__cdecl`, `__intN`; clang: `_Float32`/`_Float64`).
                     All on by default.
Target (native by default):
  --target=T         compile for T: x86_64, aarch64, riscv64, ppc64, or
                     x86_64-windows (short names or triples, e.g.
                     aarch64-linux-gnu, powerpc64-linux-gnu, or
                     x86_64-w64-mingw32); forwards
                     --target= to clang and the link driver, and selects
                     the frontend sizes and the Cranelift ISA. Cross
                     linking needs a matching GLCC_CC. x86_64-windows
                     picks the MSVC ABI and COFF objects; on a Windows
                     host the final link drives link.exe (run from a
                     Developer Command Prompt for its library paths).
Debug (on by default; last -g* wins):
  -g (any level but -g0)  DWARF line info and subprograms
  -g0                  no debuginfo (still emits .eh_frame)
Accepted and ignored: -W*, -f* (except as handled above or below),
  -m64/-march=...,
  -pedantic, -w, -pipe, --param=, -B, -specs=
Warned and ignored: -flto*, -fsanitize*, -fprofile*, --coverage,
  -pg, unknown -... options
Errors: -m32/-mx32 (LP64 only), -x c-header (no PCH), C++ inputs
Environment: GLCC_PP (native preprocessor by default; 'clang' or a
  clang path selects clang -E, overridable per-invocation with
  --pp=native|--pp=clang), GLCC_CC (default cc; point at
  a cross compiler when using --target= for a foreign architecture;
  set it to keep the gcc-shaped link even on the Windows target),
  GLCC_LD (linker for the Windows target; default link.exe, e.g.
  lld-link), GLCC_AR (librarian for the Windows target; default
  lib.exe),
  GLCC_AS (assembler for .s and generated asm; default as, or the
  target's <triple>-as when installed for --target=; .S stays on GLCC_CC),
  -fintegrated-as / -fno-integrated-as: use the built-in glasm
  assembler (x86-64 ELF) instead of spawning `as` for .s inputs and
  generated asm text; default off, like gcc
  GLCC_RT (runtime override for either target: glccrt.o, default
  ~/.local/lib/glcc/glccrt.o then /usr/lib/glcc/glccrt.o; or
  glccrt-win64.lib, default ~/.local/lib/glcc/glccrt-win64.lib)
  GLCPP_EDG (glcpp only: path to the edgcpp/compiler submodule;
  default is the edg/ dir beside the glcc crate)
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
            if let Some(t) = Target::from_name(rest) {
                target = t;
            }
        } else if s == "--target"
            && let Some(next) = it.next()
            && let Some(t) = Target::from_name(&next.to_string_lossy())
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
    // EDG's `libC.a` is built for ELF only. MSVC gets its C++ runtime from
    // the CRT `link.exe` links, and mingw-w64 from libstdc++/libsupc++,
    // which implement the same Itanium ABI EDG targets.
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
