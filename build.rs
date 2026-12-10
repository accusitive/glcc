// Build script: stage a glcc runtime like install.sh does, so a fresh
// `cargo build` already gives the driver a runtime to link with.
//
// Two layouts, by host:
//   - ELF hosts (Linux and the BSDs): `~/.local/lib/glcc/glccrt.o`, the
//     SysV runtime with the vendored soft-float quad helpers (entries
//     renamed `__glcc_*`, see rt/softfloat/glcc-fe.c) relocatably linked
//     in; needs `cc` and `ld`.
//   - x86-64 Windows hosts: `~/.local/lib/glcc/glccrt-win64.lib`, the
//     Win64 flavor. glcc itself compiles rt/glccrt.c (its naked
//     setjmp/longjmp bodies are assembled in place) and the quad
//     soft-float subset for the Windows target (`$GLCC`, else the binary
//     a previous `cargo build` left behind), and MSVC's lib.exe combines
//     the objects. The mingw-w64 flavor (`glccrt-mingw.a`) is staged the
//     same way with the mingw `ar` when that install is present.
//
// Missing tools warn rather than fail: the compiler binary is useful
// without a runtime, and on hosts with neither layout it still builds.
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const CC_FLAGS: [&str; 6] = ["-c", "-Os", "-fPIC", "-ftls-model=initial-exec", "-fno-asynchronous-unwind-tables", "-fno-stack-protector"];

/// The two Windows runtime flavors: MSVC's COFF library and the
/// mingw-w64 archive. Each is compiled by glcc for its own triple.
const WIN64_TARGET: &str = "x86_64-pc-windows-msvc";
const MINGW_TARGET: &str = "x86_64-w64-mingw32";
/// The mingw-w64 flavor's Rust triple, for glcc's `--target`; the
/// binutils spelling above still names the installed mingw tools.
const MINGW_RUST_TARGET: &str = "x86_64-pc-windows-gnu";

/// `__glcc_*` renames keeping the vendored soft-float off the toolchain
/// runtime's names, as install.sh does. Every entry the backends can
/// lower a quad operation to is renamed, so neither a glcc object nor
/// the runtime ever depends on (or shadows) a toolchain's copy.
const RENAMES: [&str; 23] = [
    "-D__addtf3=__glcc_addtf3",
    "-D__subtf3=__glcc_subtf3",
    "-D__multf3=__glcc_multf3",
    "-D__divtf3=__glcc_divtf3",
    "-D__extendxftf2=__glcc_extendxftf2",
    "-D__trunctfxf2=__glcc_trunctfxf2",
    "-D__floattixf=__glcc_floattixf",
    "-D__floatuntixf=__glcc_floatuntixf",
    "-D__fixxfti=__glcc_fixxfti",
    "-D__fixunsxfti=__glcc_fixunsxfti",
    "-D__clzti2=__glcc_clzti2",
    "-D__extenddftf2=__glcc_extenddftf2",
    "-D__extendsftf2=__glcc_extendsftf2",
    "-D__trunctfdf2=__glcc_trunctfdf2",
    "-D__trunctfsf2=__glcc_trunctfsf2",
    "-D__floatsitf=__glcc_floatsitf",
    "-D__floatunsitf=__glcc_floatunsitf",
    "-D__floatditf=__glcc_floatditf",
    "-D__floatunditf=__glcc_floatunditf",
    "-D__fixtfsi=__glcc_fixtfsi",
    "-D__fixunstfsi=__glcc_fixunstfsi",
    "-D__fixtfdi=__glcc_fixtfdi",
    "-D__fixunstfdi=__glcc_fixunstfdi",
];

/// The quad subset the Windows runtimes carry. `long double` is a
/// double there, so the x87 TUs stay out and `glcc-fe-win.c` replaces
/// the x87 `glcc-fe.c`; the rest is what the native backend's F128
/// lowering calls.
const QUAD_TUS: [&str; 19] = [
    "addtf3",
    "subtf3",
    "multf3",
    "divtf3",
    "extenddftf2",
    "extendsftf2",
    "trunctfdf2",
    "trunctfsf2",
    "floatsitf",
    "floatunsitf",
    "floatditf",
    "floatunditf",
    "fixtfsi",
    "fixunstfsi",
    "fixtfdi",
    "fixunstfdi",
    "clzti2",
    "glcc-quad-cmp",
    "glcc-fe-win",
];

/// `QUAD_TUS` renames; the two glcc-authored TUs already spell their
/// entries `__glcc_*`.
const QUAD_RENAMES: [&str; 17] = [
    "-D__addtf3=__glcc_addtf3",
    "-D__subtf3=__glcc_subtf3",
    "-D__multf3=__glcc_multf3",
    "-D__divtf3=__glcc_divtf3",
    "-D__extenddftf2=__glcc_extenddftf2",
    "-D__extendsftf2=__glcc_extendsftf2",
    "-D__trunctfdf2=__glcc_trunctfdf2",
    "-D__trunctfsf2=__glcc_trunctfsf2",
    "-D__floatsitf=__glcc_floatsitf",
    "-D__floatunsitf=__glcc_floatunsitf",
    "-D__floatditf=__glcc_floatditf",
    "-D__floatunditf=__glcc_floatunditf",
    "-D__fixtfsi=__glcc_fixtfsi",
    "-D__fixunstfsi=__glcc_fixunstfsi",
    "-D__fixtfdi=__glcc_fixtfdi",
    "-D__fixunstfdi=__glcc_fixunstfdi",
    "-D__clzti2=__glcc_clzti2",
];

fn main() {
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("manifest dir"));
    println!("cargo:rerun-if-changed=rt/glccrt.c");
    println!("cargo:rerun-if-changed=include");
    // `$GLCC` selects the binary the runtimes are staged with; watching
    // it re-runs staging when that selection changes.
    println!("cargo:rerun-if-env-changed=GLCC");
    if cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) {
        println!("cargo:rerun-if-changed=rt/softfloat");
    }
    stage_headers(&root);
    if host_uses_elf() {
        stage_elf(&root);
    } else if cfg!(all(windows, target_arch = "x86_64")) {
        stage_windows(&root);
    } else {
        println!("cargo:warning=runtime staging is implemented for ELF and x86-64 Windows hosts; skipping on this platform");
    }
    stage_mingw(&root);
}

/// glcc-owned standard headers (`tgmath.h`) shadow the toolchain copies
/// in the driver's include search. Stage them next to the runtime so an
/// installed compiler finds them without access to the source tree.
fn stage_headers(root: &Path) {
    let src = root.join("include");
    let Ok(entries) = std::fs::read_dir(&src) else {
        return;
    };
    let dst = home_dir().join(".local/lib/glcc/include");
    if let Err(e) = std::fs::create_dir_all(&dst) {
        panic!("cannot create {}: {e}", dst.display());
    }
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().is_some_and(|ext| ext == "h") {
            let out = dst.join(path.file_name().expect("header has a file name"));
            if let Err(e) = std::fs::copy(&path, &out) {
                panic!("cannot stage {}: {e}", out.display());
            }
        }
    }
}

fn stage_elf(root: &Path) {
    let Some(cc) = find_tool("CC", "cc") else {
        println!("cargo:warning=no C compiler (cc); skipping glccrt.o staging");
        return;
    };
    let ld = if cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) {
        match find_tool("", "ld") {
            Some(ld) => Some(ld),
            None => {
                println!("cargo:warning=no linker (ld) for soft-float staging; skipping glccrt.o");
                return;
            }
        }
    } else {
        None
    };
    let dst_dir = home_dir().join(".local/lib/glcc");
    if !dst_dir.exists()
        && let Err(e) = std::fs::create_dir_all(&dst_dir)
    {
        panic!("cannot create {}: {e}", dst_dir.display());
    }
    let out = dst_dir.join("glccrt.o");
    if is_fresh(&out, root) {
        return;
    }
    compile(&cc, &root.join("rt/glccrt.c"), &out);
    if let Some(ld) = &ld {
        combine_softfloat(&cc, ld, root, &out);
    }
}

/// The Win64 runtime: rt/glccrt.c's `_WIN32` C/naked-asm block plus the
/// parts of the vendored soft-float the Windows target can reach
/// (`__glcc_*` quad arithmetic; the x87/`long double` TUs are SysV-only
/// and glcc-fe-win.c replaces the x87 glcc-fe.c), combined into one
/// library. Everything is built by glcc itself: the native backend now
/// encodes naked inline asm in place, so no clang and no Cranelift are
/// needed.
fn stage_windows(root: &Path) {
    let out = home_dir().join(".local/lib/glcc/glccrt-win64.lib");
    if is_fresh(&out, root) {
        return;
    }
    let Some(glcc) = find_glcc(root) else {
        println!("cargo:warning=glcc not found ($GLCC unset, no binary under target/); run `cargo build` again to stage glccrt-win64.lib");
        return;
    };
    if !glcc_can_stage_runtime(&glcc, root, WIN64_TARGET) {
        println!(
            "cargo:warning=glcc at {} cannot compile the Win64 runtime yet (stale binary or \
             unsupported target); run `cargo build` again to stage glccrt-win64.lib",
            glcc.display()
        );
        println!("cargo:rerun-if-changed={}", glcc.display());
        return;
    }
    let lib_exe = glcc_toolchain::msvc_dirs()
        .and_then(|d| d.bin.as_ref())
        .map(|bin| bin.join("lib.exe"))
        .filter(|lib| lib.is_file());
    let Some(lib_exe) = lib_exe else {
        println!("cargo:warning=MSVC lib.exe not found; skipping glccrt-win64.lib staging");
        return;
    };
    let dst_dir = out.parent().expect("staged lib has a parent");
    if !dst_dir.exists()
        && let Err(e) = std::fs::create_dir_all(dst_dir)
    {
        panic!("cannot create {}: {e}", dst_dir.display());
    }
    let objdir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR")).join("win64-runtime");
    std::fs::create_dir_all(&objdir).expect("cannot create Win64 runtime objdir");

    let rt_obj = objdir.join("glccrt-win64.obj");
    let args: Vec<OsString> = vec![
        "-c".into(),
        format!("--target={WIN64_TARGET}").into(),
        "-fbackend=native".into(),
        "-fintegrated-as".into(),
        root.join("rt/glccrt.c").into(),
        "-o".into(),
        rt_obj.clone().into(),
    ];
    run(&glcc, &args, "glcc compile of rt/glccrt.c");

    // glcc needs no clang predefines beyond `__clang__`: rt/softfloat
    // keys the 128-bit integer types off `_MSC_VER && !__clang__`
    // (int_types.h), and glcc predefines `_MSC_VER` for this target
    // without `__clang__`, so without the define every quad TU compiles
    // to an empty object.
    let softfloat = root.join("rt/softfloat");
    let mut objects = vec![rt_obj];
    for tu in QUAD_TUS {
        let obj = objdir.join(format!("{tu}.obj"));
        let mut args: Vec<OsString> = vec![
            format!("--target={WIN64_TARGET}").into(),
            "-c".into(),
            "-Os".into(),
            format!("-I{}", softfloat.display()).into(),
        ];
        args.push("-D__clang__=1".into());
        args.push("-U__clang_major__".into());
        args.push("-D__SIZEOF_FLOAT128__=16".into());
        args.extend(QUAD_RENAMES.map(OsString::from));
        args.push(softfloat.join(format!("{tu}.c")).into());
        args.push("-o".into());
        args.push(obj.clone().into());
        run(&glcc, &args, &format!("glcc compile of {tu}.c"));
        objects.push(obj);
    }

    let mut args: Vec<OsString> = vec!["/nologo".into(), format!("/out:{}", out.display()).into()];
    args.extend(objects.iter().map(|o| o.as_os_str().to_os_string()));
    run(&lib_exe, &args, "lib.exe combining the Win64 runtime");
}

/// The mingw-w64 runtime for `--target=x86_64-pc-windows-gnu`: rt/glccrt.c's
/// `_WIN32` setjmp block plus the soft-float subset, archived with the
/// cross binutils. Everything comes from the discovered mingw-w64 install;
/// the staging is skipped silently when it is absent (most hosts have no
/// mingw-w64), and the driver warns at link time if a mingw job needs the
/// runtime and it is missing.
fn stage_mingw(root: &Path) {
    let out = home_dir().join(".local/lib/glcc/glccrt-mingw.a");
    let Some(dirs) = glcc_toolchain::mingw_dirs(MINGW_TARGET) else {
        return;
    };
    // The mingw tools locate their DLLs, `as`, and `ld` through `PATH`
    // (Windows does not search a tool's own directory for its children's
    // dependencies); the build script is a standalone process, so setting
    // it here only affects the tools staged below.
    if let Some(path) = dirs.env_path() {
        // SAFETY: the build script is single-threaded at this point.
        unsafe { std::env::set_var("PATH", path) };
    }
    let Some(glcc) = find_glcc(root) else {
        return;
    };
    if !glcc_can_stage_runtime(&glcc, root, MINGW_RUST_TARGET) {
        println!(
            "cargo:warning=glcc at {} cannot compile the mingw runtime yet (stale binary or \
             unsupported target); run `cargo build` again to stage glccrt-mingw.a",
            glcc.display()
        );
        println!("cargo:rerun-if-changed={}", glcc.display());
        return;
    }
    // MSYS2 ships the gcc wrapper `ar.exe` (and `ar.exe`), a POSIX cross
    // install the triple-named one.
    let Some(ar) = ["x86_64-w64-mingw32-ar", "x86_64-w64-mingw32-gcc-ar", "ar"]
        .into_iter()
        .map(|name| dirs.bin.join(format!("{name}.exe")))
        .find(|candidate| candidate.is_file())
    else {
        return;
    };
    if is_fresh(&out, root) {
        return;
    }
    let dst_dir = out.parent().expect("staged archive has a parent");
    if !dst_dir.exists()
        && let Err(e) = std::fs::create_dir_all(dst_dir)
    {
        panic!("cannot create {}: {e}", dst_dir.display());
    }
    let objdir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR")).join("mingw-runtime");
    std::fs::create_dir_all(&objdir).expect("cannot create mingw runtime objdir");

    let rt_obj = objdir.join("glccrt-mingw.obj");
    let args: Vec<OsString> = vec![
        "-c".into(),
        format!("--target={MINGW_RUST_TARGET}").into(),
        "-fbackend=native".into(),
        "-fintegrated-as".into(),
        root.join("rt/glccrt.c").into(),
        "-o".into(),
        rt_obj.clone().into(),
    ];
    run(&glcc, &args, "glcc compile of rt/glccrt.c for mingw");

    // Same subset and renames as the Win64 library (see stage_windows;
    // the `__clang__` note there applies here too).
    let softfloat = root.join("rt/softfloat");
    let mut objects = vec![rt_obj];
    for tu in QUAD_TUS {
        let obj = objdir.join(format!("{tu}.obj"));
        let mut args: Vec<OsString> = vec![
            format!("--target={MINGW_RUST_TARGET}").into(),
            "-c".into(),
            "-Os".into(),
            format!("-I{}", softfloat.display()).into(),
        ];
        args.push("-D__clang__=1".into());
        args.push("-U__clang_major__".into());
        args.push("-D__SIZEOF_FLOAT128__=16".into());
        args.extend(QUAD_RENAMES.map(OsString::from));
        args.push(softfloat.join(format!("{tu}.c")).into());
        args.push("-o".into());
        args.push(obj.clone().into());
        run(&glcc, &args, &format!("glcc compile of {tu}.c for mingw"));
        objects.push(obj);
    }

    let mut args: Vec<OsString> = vec![OsString::from("rcs"), out.clone().into_os_string()];
    args.extend(objects.iter().map(|o| o.as_os_str().to_os_string()));
    run(&ar, &args, "x86_64-w64-mingw32-ar archiving the mingw runtime");
}

/// The glcc binary to compile the soft-float subset with: `$GLCC`, else
/// the one a previous `cargo build` left in `target/<profile>/`.
/// Compiling it is a bootstrap knot — glcc is needed to build itself a
/// runtime — so the first build passes over with a warning and the next
/// one stages.
fn find_glcc(root: &Path) -> Option<PathBuf> {
    if let Some(v) = std::env::var_os("GLCC")
        && !v.is_empty()
    {
        return Some(PathBuf::from(v));
    }
    let target = std::env::var_os("CARGO_TARGET_DIR").map_or_else(|| root.join("target"), PathBuf::from);
    let profile = std::env::var("PROFILE").unwrap_or_else(|_| "debug".into());
    let exe = target.join(profile).join(format!("glcc{}", std::env::consts::EXE_SUFFIX));
    exe.is_file().then_some(exe)
}

/// Whether `glcc` can compile the runtime for `target` with the native
/// backend. A build script runs before the compiler it belongs to is
/// linked, so the binary under `target/<profile>` is whatever the
/// previous build left behind; it can predate the backend or its
/// support for this target, and staging must then wait for the build
/// that replaces it instead of failing. The probe performs the same
/// compile the staging below does: `-fsyntax-only` stops before code
/// generation and so never asks the backend about the target.
fn glcc_can_stage_runtime(glcc: &Path, root: &Path, target: &str) -> bool {
    let probe = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR")).join(format!("runtime-probe-{target}.obj"));
    let target_flag = format!("--target={target}");
    let ok = Command::new(glcc)
        .args(["-c", "-fbackend=native", "-fintegrated-as", target_flag.as_str()])
        .arg(root.join("rt/glccrt.c"))
        .arg("-o")
        .arg(&probe)
        .output()
        .is_ok_and(|out| out.status.success());
    let _ = std::fs::remove_file(&probe);
    ok
}

/// Run a tool to completion; build-script staging fails loudly.
fn run(prog: &Path, args: &[OsString], what: &str) {
    let status = Command::new(prog)
        .args(args)
        .spawn()
        .unwrap_or_else(|e| panic!("cannot run {}: {e}", prog.display()))
        .wait()
        .expect("tool exited abnormally");
    if !status.success() {
        panic!("{what} failed");
    }
}

/// Whether this host's native objects use ELF (Linux, FreeBSD, ...), the
/// only format `rt/glccrt.c` currently targets. PE/COFF and Mach-O hosts
/// need their own runtime; the check keeps that a missing runtime rather
/// than a broken build.
fn host_uses_elf() -> bool {
    cfg!(any(
        target_os = "linux",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "dragonfly",
    ))
}

/// `$key` when set and non-empty, else `name` if it runs on PATH.
fn find_tool(key: &str, name: &str) -> Option<OsString> {
    if !key.is_empty()
        && let Some(v) = std::env::var_os(key)
        && !v.is_empty()
    {
        return Some(v);
    }
    Command::new(name)
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
        .then(|| OsString::from(name))
}

/// The user's home directory: `HOME`, then `USERPROFILE` (Windows), so
/// the staged runtime lands in the same place the driver looks for it.
fn home_dir() -> PathBuf {
    for key in ["HOME", "USERPROFILE"] {
        if let Some(v) = std::env::var_os(key)
            && !v.is_empty()
        {
            return PathBuf::from(v);
        }
    }
    PathBuf::from(".")
}

/// Whether the staged object is at least as new as every source it is
/// built from, so `cargo build` does not shell out on every run.
fn is_fresh(out: &Path, root: &Path) -> bool {
    let Ok(out_time) = std::fs::metadata(out).and_then(|m| m.modified()) else {
        return false;
    };
    let runtime = std::fs::metadata(root.join("rt/glccrt.c")).and_then(|m| m.modified());
    if !runtime.is_ok_and(|t| t <= out_time) {
        return false;
    }
    if !cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) {
        return true;
    }
    let Ok(entries) = std::fs::read_dir(root.join("rt/softfloat")) else {
        return false;
    };
    entries
        .flatten()
        .all(|e| std::fs::metadata(e.path()).and_then(|m| m.modified()).is_ok_and(|t| t <= out_time))
}

fn compile(cc: &OsString, src: &Path, out: &Path) {
    let status = Command::new(cc)
        .args(CC_FLAGS)
        .arg(src)
        .arg("-o")
        .arg(out)
        .spawn()
        .unwrap_or_else(|e| panic!("cannot run {}: {e}", cc.to_string_lossy()))
        .wait()
        .expect("cc exited abnormally");
    if !status.success() {
        panic!("cc failed to produce {}", out.display());
    }
}

/// Vendored soft-float, one object per TU and relocatably linked behind
/// the asm runtime; entries are renamed `__glcc_*` so they never
/// collide with (or depend on) toolchain runtimes.
fn combine_softfloat(cc: &OsString, ld: &OsString, root: &Path, out: &Path) {
    // AArch64 hosts stage only the quad subset (no x87 TUs); the
    // native backend's F128 lowering calls these `__glcc_*tf*` entries.
    const AARCH64_TUS: [&str; 19] = [
        "addtf3",
        "subtf3",
        "multf3",
        "divtf3",
        "extenddftf2",
        "extendsftf2",
        "trunctfdf2",
        "trunctfsf2",
        "floatsitf",
        "floatunsitf",
        "floatditf",
        "floatunditf",
        "fixtfsi",
        "fixunstfsi",
        "fixtfdi",
        "fixunstfdi",
        "clzti2",
        "glcc-quad-cmp",
        "glcc-fe",
    ];
    const TUS: [&str; 25] = [
        "addtf3",
        "subtf3",
        "multf3",
        "divtf3",
        "extenddftf2",
        "extendsftf2",
        "trunctfdf2",
        "trunctfsf2",
        "extendxftf2",
        "trunctfxf2",
        "floatsitf",
        "floatunsitf",
        "floatditf",
        "floatunditf",
        "fixtfsi",
        "fixunstfsi",
        "fixtfdi",
        "fixunstfdi",
        "floattixf",
        "floatuntixf",
        "fixxfti",
        "fixunsxfti",
        "clzti2",
        "glcc-quad-cmp",
        "glcc-fe",
    ];
    let dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR")).join("softfloat");
    std::fs::create_dir_all(&dir).expect("cannot create softfloat objdir");
    let mut objects = Vec::new();
    let tus: &[&str] = if cfg!(target_arch = "aarch64") { &AARCH64_TUS } else { &TUS };
    for tu in tus {
        let obj = dir.join(format!("{tu}.o"));
        let status = Command::new(cc)
            .args(CC_FLAGS)
            .arg(format!("-I{}", root.join("rt/softfloat").display()))
            .args(RENAMES)
            .arg(root.join("rt/softfloat").join(format!("{tu}.c")))
            .arg("-o")
            .arg(&obj)
            .spawn()
            .unwrap_or_else(|e| panic!("cannot run {}: {e}", cc.to_string_lossy()))
            .wait()
            .expect("cc exited abnormally");
        if !status.success() {
            panic!("cc failed to produce {}", obj.display());
        }
        objects.push(obj);
    }
    let combined = out.with_file_name("glccrt-combined.o");
    let status = Command::new(ld)
        .arg("-r")
        .arg("-o")
        .arg(&combined)
        .arg(out)
        .args(&objects)
        .spawn()
        .unwrap_or_else(|e| panic!("cannot run {}: {e}", ld.to_string_lossy()))
        .wait()
        .expect("ld exited abnormally");
    if !status.success() {
        panic!("ld failed to combine {}", out.display());
    }
    if let Err(e) = std::fs::rename(&combined, out) {
        panic!("cannot move {} into place: {e}", combined.display());
    }
}
