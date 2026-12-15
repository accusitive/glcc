//! Link and archive steps: GCC-shaped link lines, MSVC `link.exe`
//! translation, artifact selection, and the final driver invocation.

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::process::Command;

use glcc_frontend::target::{Env, Os};

use super::compile::do_compile;
use super::env::{
    find_glcc_runtime, link_driver, link_driver_implies_target, mold_available, msvc_librarian, msvc_link, msvc_linker, quad_runtime_needs_libm, wants_glcc_runtime,
    xenon_libpaths, xenon_link,
};
use super::job::{Job, Lang, OrderItem};
use super::preprocess::run_depgen;
use super::process::{Ctx, Fail, Outcome, TempDir, fail, fmt_cmd, run_cmd, stem_of};

/// `link.exe` command line for one final link. The MSVC CRT supplies
/// startup (`mainCRTStartup` calls `main`) and the C library, and the
/// Win32 import libraries cover common API calls (`user32` holds e.g.
/// `CharUpperW`); glcc's own codegen may still need helpers the CRT does
/// not provide (builtin setjmp/longjmp, inline quad arithmetic), which
/// the staged Win64 runtime library supplies, appended last.
fn msvc_link_command(job: &Job, objects: &dyn Fn(usize) -> OsString, out: &OsStr, asm_objects: &[PathBuf]) -> (OsString, Vec<OsString>) {
    // Library search paths: `LIB` when a Developer Command Prompt set
    // it, else the discovered MSVC + Windows SDK layout.
    let libpaths = if std::env::var_os("LIB").is_some() {
        Vec::new()
    } else {
        glcc_pp::msvc_dirs().map(|dirs| dirs.libs.clone()).unwrap_or_default()
    };
    let (linker, mut args) = msvc_link_command_with(job, objects, out, asm_objects, msvc_linker(), &libpaths);
    // The runtime stays out of `_with` (whose tests are hermetic);
    // discovery is environment-sensitive, like the linker and LIB paths.
    if wants_glcc_runtime(job) {
        match find_glcc_runtime("glccrt-win64.lib") {
            Some(rt) => args.push(rt.into_os_string()),
            None => eprintln!("glcc: warning: no glccrt-win64.lib (run `cargo build` to stage it, or set GLCC_RT); builtin setjmp/longjmp and quad arithmetic will not link"),
        }
    }
    (linker, args)
}

/// `link.exe` command line for a Xenon final link. The objects'
/// `.drectve` sections already name the XDK default libraries;
/// the explicit libraries below cover objects built without one,
/// in the same order blue's construct rules use. `imagexex.exe`
/// turns the resulting `.exe` into the runnable `.xex`.
fn xenon_link_command(job: &Job, objects: &dyn Fn(usize) -> OsString, out: &OsStr, asm_objects: &[PathBuf]) -> (OsString, Vec<OsString>) {
    let mut args: Vec<OsString> = vec![
        OsString::from("/nologo"),
        OsString::from("/DEBUG:NONE"),
        OsString::from("/NODEFAULTLIB:OLDNAMES.lib"),
        OsString::from(format!("/OUT:{}", Path::new(out).display())),
        OsString::from("/MACHINE:PPCBE"),
        OsString::from("/SUBSYSTEM:XBOX"),
    ];
    for dir in xenon_libpaths() {
        args.push(OsString::from(format!("/LIBPATH:{}", dir.display())));
    }
    let mut items = job.order.iter();
    while let Some(item) = items.next() {
        match item {
            OrderItem::Input(i) => args.push(objects(*i)),
            OrderItem::LinkArg(a) if a == "-e" || a == "-u" => {
                let prefix = if a == "-e" { "/entry:" } else { "/include:" };
                if let Some(OrderItem::LinkArg(val)) = items.next() {
                    args.push(OsString::from(format!("{prefix}{}", val.to_string_lossy())));
                }
            }
            OrderItem::LinkArg(a) => push_msvc_link_arg(&mut args, a),
        }
    }
    for obj in asm_objects {
        args.push(obj.as_os_str().to_os_string());
    }
    for l in &job.link_libs {
        push_msvc_link_arg(&mut args, l);
    }
    if wants_glcc_runtime(job) {
        for lib in ["libcMT.lib", "xapilib.lib", "xboxkrnl.lib"] {
            args.push(OsString::from(lib));
        }
    }
    (msvc_linker(), args)
}

pub(crate) fn msvc_link_command_with(
    job: &Job,
    objects: &dyn Fn(usize) -> OsString,
    out: &OsStr,
    asm_objects: &[PathBuf],
    linker: OsString,
    libpaths: &[PathBuf],
) -> (OsString, Vec<OsString>) {
    let mut args: Vec<OsString> = vec![OsString::from("/nologo")];
    if job.shared {
        args.push(OsString::from("/dll"));
    }
    args.push(OsString::from(format!("/out:{}", Path::new(out).display())));
    let gui = job.shared || job.order.iter().any(|item| matches!(item, OrderItem::LinkArg(a) if a == "-mwindows"));
    args.push(OsString::from(if gui { "/subsystem:windows" } else { "/subsystem:console" }));
    let mut items = job.order.iter();
    while let Some(item) = items.next() {
        match item {
            OrderItem::Input(i) => args.push(objects(*i)),
            OrderItem::LinkArg(a) if a == "-e" || a == "-u" => {
                let prefix = if a == "-e" { "/entry:" } else { "/include:" };
                if let Some(OrderItem::LinkArg(val)) = items.next() {
                    args.push(OsString::from(format!("{prefix}{}", val.to_string_lossy())));
                }
            }
            OrderItem::LinkArg(a) => push_msvc_link_arg(&mut args, a),
        }
    }
    for obj in asm_objects {
        args.push(obj.as_os_str().to_os_string());
    }
    for l in &job.link_libs {
        push_msvc_link_arg(&mut args, l);
    }
    for dir in libpaths {
        args.push(OsString::from(format!("/libpath:{}", dir.display())));
    }
    if wants_glcc_runtime(job) {
        args.push(OsString::from("libcmt.lib"));
        args.push(OsString::from("kernel32.lib"));
        args.push(OsString::from("user32.lib"));
    }
    (linker, args)
}

/// GCC-shaped link flag → `link.exe` spelling. `-lfoo` names
/// `foo.lib` (`-l:foo.lib` is passed through exactly), `-Ldir` adds a
/// library search path, and flags the CRT already provides or that
/// only exist on ELF drop out; anything else passes through verbatim.
fn push_msvc_link_arg(args: &mut Vec<OsString>, a: &OsStr) {
    const GCC_ONLY: [&str; 23] = [
        "-static",
        "-static-pie",
        "-pie",
        "-no-pie",
        "-nopie",
        "-pthread",
        "-pthreads",
        "-s",
        "-shared",
        "-nostdlib",
        "-nostartfiles",
        "-nodefaultlibs",
        "-static-libgcc",
        "-shared-libgcc",
        "-static-libstdc++",
        "-lm",
        "-lpthread",
        "-lrt",
        "-ldl",
        "-lc",
        "-lgcc_s",
        "-mwindows",
        "-mconsole",
    ];
    let s = a.to_string_lossy();
    if GCC_ONLY.contains(&s.as_ref()) {
        return;
    }
    if let Some(lib) = s.strip_prefix("-l") {
        args.push(OsString::from(match lib.strip_prefix(':') {
            Some(exact) => exact.to_string(),
            None => format!("{lib}.lib"),
        }));
    } else if let Some(dir) = s.strip_prefix("-L") {
        args.push(OsString::from(format!("/libpath:{dir}")));
    } else if let Some(pieces) = s.strip_prefix("-Wl,") {
        for piece in pieces.split(',') {
            push_msvc_link_arg(args, OsStr::new(piece));
        }
    } else {
        args.push(a.to_os_string());
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Artifact {
    Archive,
    Shared,
    Executable,
    Relocatable,
}

/// What the link step produces: `-r` and `-shared` say it
/// directly, otherwise the `-o` name decides (`.a` archives via
/// `ar`, `.so` links shared), defaulting to an executable.
pub(crate) fn decide_artifact(job: &Job) -> std::result::Result<Artifact, String> {
    if job.relocatable {
        return Ok(Artifact::Relocatable);
    }
    if job.shared {
        if let Some(o) = &job.output
            && o.as_encoded_bytes().ends_with(b".a")
        {
            return Err("cannot combine -shared with '.a' output".into());
        }
        return Ok(Artifact::Shared);
    }
    if let Some(o) = &job.output {
        let raw = o.as_encoded_bytes();
        if raw.ends_with(b".a") {
            return Ok(Artifact::Archive);
        }
        if raw.ends_with(b".so") || raw.windows(4).any(|w| w == b".so.") {
            return Ok(Artifact::Shared);
        }
    }
    Ok(Artifact::Executable)
}

/// Link command. A plain-object runtime goes right after `-o <out>`, so
/// it precedes anything that might reference its symbols and its
/// definitions win over the C library's; an archive runtime is appended
/// after the objects instead, since archives are scanned in
/// command-line order. `use_mold` is decided by the caller.
pub(crate) fn link_command(
    job: &Job,
    objects: &dyn Fn(usize) -> OsString,
    out: &OsStr,
    use_mold: bool,
    runtime: Option<&OsStr>,
    asm_objects: &[PathBuf],
) -> (OsString, Vec<OsString>) {
    let mut args = Vec::new();
    if !link_driver_implies_target(&job.target) {
        args.extend(job.target_args());
    }
    if use_mold {
        args.push(OsString::from("-fuse-ld=mold"));
    }
    args.push(OsString::from("-o"));
    args.push(out.to_os_string());
    // A plain object is always loaded, so it goes first and its
    // definitions win over the C library's. An archive is scanned in
    // command-line order instead, so it has to follow the objects that
    // reference it.
    let is_archive = |rt: &OsStr| Path::new(rt).extension().and_then(|e| e.to_str()) == Some("a");
    let mut libm_added = false;
    if let Some(rt) = runtime.filter(|rt| !is_archive(rt)) {
        args.push(rt.to_os_string());
        if quad_runtime_needs_libm(job.target.arch) {
            args.push(OsString::from("-lm"));
            libm_added = true;
        }
    }
    for item in &job.order {
        match item {
            OrderItem::Input(i) => args.push(objects(*i)),
            OrderItem::LinkArg(a) => args.push(a.clone()),
        }
    }
    for obj in asm_objects {
        args.push(obj.as_os_str().to_os_string());
    }
    if let Some(rt) = runtime.filter(|rt| is_archive(rt)) {
        args.push(rt.to_os_string());
    }
    for l in &job.link_libs {
        args.push(l.clone());
    }
    // Linux links carry libm by default (glibc splits the math
    // functions out of libc; user code and the staged runtime
    // reference them without an explicit `-lm`).
    if !libm_added && runtime.is_some() && job.target.os == Os::Linux {
        args.push(OsString::from("-lm"));
    }
    (link_driver(&job.target), args)
}

fn is_object_arg(arg: &OsStr) -> bool {
    matches!(Path::new(arg).extension().and_then(|e| e.to_str()), Some("o" | "obj" | "lo"))
}

pub(crate) fn do_link(ctx: &Ctx, job: &Job) -> Outcome<()> {
    let scratch = TempDir::create().map_err(|e| fail(format!("cannot create temporary directory: {e}")))?;
    let (produced, asm_objects) = do_compile(ctx, job, Some(&scratch))?;
    if job.depgen.is_some() {
        // `-MT` defaults to the would-be `-c` name, not the temp object.
        let units: Vec<(OsString, Option<OsString>)> = produced
            .iter()
            .filter(|(p, _)| job.inputs.iter().find(|input| &input.path == p).is_none_or(|input| input.lang != Lang::Assembler))
            .map(|(p, _)| {
                let mut o = stem_of(p);
                o.push(".o");
                (p.clone(), Some(o))
            })
            .collect();
        run_depgen(ctx, job, &units)?;
    }
    if ctx.dry_run {
        return Ok(());
    }
    let artifact = decide_artifact(job).map_err(Fail::Msg)?;
    let out: OsString = job.output.clone().unwrap_or_else(|| match (artifact, job.target.os) {
        (Artifact::Executable, glcc_frontend::target::Os::Windows) => OsString::from("a.exe"),
        (Artifact::Executable, glcc_frontend::target::Os::Xenon) => OsString::from("a.exe"),
        (_, glcc_frontend::target::Os::Wasm) => OsString::from("a.wasm"),
        _ => OsString::from("a.out"),
    });
    // The wasm backend's object is already a final module
    // (`\0asm`): there is no host linker step for it. Copy the
    // single produced module to the output instead of invoking
    // the system linker. Multi-unit wasm links would need a
    // module linker this backend does not have.
    if produced
        .first()
        .is_some_and(|(_, path)| std::fs::read(path).is_ok_and(|bytes| bytes.starts_with(b"\x00asm")))
    {
        if artifact == Artifact::Archive {
            return Err(fail("cannot archive WebAssembly modules"));
        }
        if produced.len() != 1 {
            return Err(fail("the wasm backend emits one module per translation unit; compile a single source file"));
        }
        std::fs::copy(&produced[0].1, &out).map_err(|e| fail(format!("cannot write '{}': {e}", Path::new(&out).display())))?;
        return Ok(());
    }
    match artifact {
        Artifact::Archive => do_archive(ctx, job, &produced, &asm_objects, &out),
        Artifact::Shared | Artifact::Executable | Artifact::Relocatable => do_cc_link(ctx, job, &produced, &asm_objects, &out),
    }
}

/// Bundle objects with `ar` (`-o *.a`), or MSVC's `lib.exe` for the
/// Windows target.
fn do_archive(ctx: &Ctx, job: &Job, produced: &[(OsString, PathBuf)], asm_objects: &[PathBuf], out: &OsStr) -> Outcome<()> {
    let mut objs: Vec<OsString> = produced.iter().map(|(_, o)| o.as_os_str().to_os_string()).collect();
    objs.extend(asm_objects.iter().map(|o| o.as_os_str().to_os_string()));
    for item in &job.order {
        if let OrderItem::LinkArg(a) = item {
            if is_object_arg(a) {
                objs.push(a.clone());
            } else {
                eprintln!("glcc: warning: '{}': not an object file; skipped while creating archive", Path::new(a).display());
            }
        }
    }
    if objs.is_empty() {
        return Err(fail("no object files for archive"));
    }
    if msvc_link(job) || xenon_link(job) {
        let mut args = vec![OsString::from("/nologo"), OsString::from(format!("/out:{}", Path::new(out).display()))];
        args.extend(objs);
        if ctx.verbose {
            eprintln!("+ {}", fmt_cmd(&msvc_librarian(), &args));
        }
        if ctx.dry_run {
            return Ok(());
        }
        let status = Command::new(msvc_librarian())
            .args(&args)
            .status()
            .map_err(|e| fail(format!("cannot run '{}': {e}", msvc_librarian().to_string_lossy())))?;
        if !status.success() {
            return Err(fail("creating archive failed"));
        }
        return Ok(());
    }
    let mut args = vec![OsString::from("crus"), out.to_os_string()];
    args.extend(objs);
    if ctx.verbose {
        eprintln!("+ {}", fmt_cmd(OsStr::new("ar"), &args));
    }
    if ctx.dry_run {
        return Ok(());
    }
    let status = Command::new("ar").args(&args).status().map_err(|e| fail(format!("cannot run 'ar': {e}")))?;
    if !status.success() {
        return Err(fail("creating archive failed"));
    }
    Ok(())
}

/// Shared objects, executables, and `-r` partial links: the system
/// driver supplies crt files and default libraries, mold selected
/// unless overridden or missing.
fn do_cc_link(ctx: &Ctx, job: &Job, produced: &[(OsString, PathBuf)], asm_objects: &[PathBuf], out: &OsStr) -> Outcome<()> {
    let by_index: std::collections::HashMap<usize, OsString> = produced
        .iter()
        .filter_map(|(p, o)| job.inputs.iter().position(|input| &input.path == p).map(|i| (i, o.as_os_str().to_os_string())))
        .collect();
    let (prog, args) = if xenon_link(job) {
        if job.relocatable {
            return Err(fail("-r partial links are not supported for the Xenon target yet"));
        }
        xenon_link_command(job, &|i| by_index[&i].clone(), out, asm_objects)
    } else if msvc_link(job) {
        if job.relocatable {
            return Err(fail("-r partial links are not supported for the Windows target yet"));
        }
        msvc_link_command(job, &|i| by_index[&i].clone(), out, asm_objects)
    } else if job.target.os == Os::Windows && job.target.env == Env::Gnu {
        // mingw-w64: the cross gcc driver supplies the mingw crt and
        // default libraries like any gcc-shaped link. mold is
        // ELF-only, so PE links always go to the driver's own linker.
        let runtime = if wants_glcc_runtime(job) { find_glcc_runtime("glccrt-mingw.a") } else { None };
        if runtime.is_none() && wants_glcc_runtime(job) {
            eprintln!("glcc: warning: no glccrt-mingw.a (run `cargo build` to stage it, or set GLCC_RT); builtin setjmp/longjmp and quad arithmetic will not link");
        }
        let runtime_arg = runtime.as_ref().map(|p| p.as_os_str().to_os_string());
        link_command(job, &|i| by_index[&i].clone(), out, false, runtime_arg.as_deref(), asm_objects)
    } else {
        let mut use_mold = false;
        if job.use_ld.is_none() && job.target.os != glcc_frontend::target::Os::Ps3 && job.target.os != glcc_frontend::target::Os::Xenon {
            if mold_available() {
                use_mold = true;
            } else {
                eprintln!("glcc: warning: mold not found in PATH; linking with the default linker");
            }
        }
        // PS3 links go through the Sony/PSL1GHT gcc driver, which
        // supplies its own runtime; the staged glccrt.o is a host-arch
        // object and must not reach it.
        let runtime = if job.target.os == glcc_frontend::target::Os::Ps3 || job.target.os == glcc_frontend::target::Os::Xenon {
            None
        } else if wants_glcc_runtime(job) {
            find_glcc_runtime("glccrt.o")
        } else {
            None
        };
        let runtime_arg = runtime.as_ref().map(|p| p.as_os_str().to_os_string());
        link_command(job, &|i| by_index[&i].clone(), out, use_mold, runtime_arg.as_deref(), asm_objects)
    };
    let out = run_cmd(ctx, &prog, &args).map_err(|e| fail(format!("cannot run linker driver: {e}")))?.unwrap();
    if !out.status.success() {
        // `run_cmd` captures rather than inherits stderr, so echo what
        // the linker said: undefined symbols and missing libraries are
        // the only explanation of a failed link. MSVC's `link.exe`
        // prints diagnostics to stdout instead of stderr.
        let stderr = String::from_utf8_lossy(&out.stderr);
        let stderr = stderr.trim_end();
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stdout = stdout.trim_end();
        let msg = match (stderr.is_empty(), stdout.is_empty()) {
            (true, true) => return Err(fail("link failed")),
            (false, true) => stderr.to_string(),
            (true, false) => stdout.to_string(),
            (false, false) => format!("{stderr}\n{stdout}"),
        };
        return Err(fail(format!("link failed:\n{msg}")));
    }
    Ok(())
}
