//! Host toolchain, runtime, and header discovery: which `cc`/assembler
//! to spawn, where the staged glcc runtime and headers live, and how
//! the MSVC build tools are located.

use std::ffi::OsString;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use glcc_frontend::target::{Arch, Env, Os, Target};

use super::job::{Job, OrderItem};

/// Preprocessor binary (`clang` unless `GLCC_PP` overrides); only used
/// when the native preprocessor is not in effect.
pub(crate) fn preprocessor() -> OsString {
    std::env::var_os("GLCC_PP").unwrap_or_else(|| glcc_pp::find_clang().map(PathBuf::into_os_string).unwrap_or_else(|| OsString::from("clang")))
}

/// Link-driver binary: the cross gcc driver for mingw targets, `cc`
/// otherwise (`GLCC_CC` overrides in both cases). The driver supplies
/// crt files and default libraries, so linking looks like gcc's.
pub(crate) fn link_driver(target: &Target) -> OsString {
    if let Some(cc) = std::env::var_os("GLCC_CC")
        && !cc.is_empty() {
            return cc;
        }
    if matches!(target.os, Os::Windows) && target.env == Env::Gnu {
        // Prefer the discovered install's absolute path: a native MSYS2
        // toolchain is rarely on `PATH`, and Windows DLL resolution for
        // its subprocesses goes through the `bin` directory we append.
        if let Some(dirs) = glcc_toolchain::mingw_dirs(target.triple()) {
            return dirs.gcc.clone().into_os_string();
        }
        // binutils' canonical triple names the installed cross tools
        return OsString::from(format!("{}-gcc", target.triple()));
    }
    if target.os == Os::Ps3 {
        // The PS3 link driver (Sony `ppu-lv2-gcc` via $GLCC_CC, or a
        // PSL1GHT-style `powerpc64-ps3-elf-gcc`) supplies crt0 and the
        // CellOS Lv-2 libraries; the host `cc` cannot link PS3 objects.
        return OsString::from(format!("{}-gcc", target.triple()));
    }
    OsString::from("cc")
}

/// Whether the link/assembler driver is the triple-named cross gcc:
/// its name already selects the target, and GCC has no `--target=`
/// flag to forward, so command lines skip [`Job::target_args`].
pub(crate) fn link_driver_implies_target(target: &Target) -> bool {
    if matches!(target.os, Os::Windows) && target.env == Env::Gnu {
        return true;
    }
    if target.os == Os::Ps3 {
        // The PS3 gcc driver is target-specific by construction;
        // forwarding our invented --target triple to it would break
        // the link (Sony's driver rejects it).
        return true;
    }
    // A GLCC_CC prefixed with the target triple names the same kind of
    // cross driver (`GLCC_CC=x86_64-linux-gnu-gcc` for
    // `--target=x86_64-unknown-linux-gnu`):
    // its name selects the target, and GCC has no `--target=` flag.
    std::env::var_os("GLCC_CC").is_some_and(|cc| {
        cc.to_string_lossy().starts_with(&format!("{}-", target.triple()))
    })
}

/// Whether the final link drives MSVC's `link.exe`: an MSVC-flavor
/// Windows target on a Windows host, unless `GLCC_CC` names a
/// gcc-shaped driver. Object inputs are COFF either way.
pub(crate) fn msvc_link(job: &Job) -> bool {
    cfg!(windows) && job.target.os == Os::Windows && job.target.env == Env::Msvc && std::env::var_os("GLCC_CC").is_none()
}

/// Whether the final link is a Xenon link: XDK `link.exe`
/// (`/MACHINE:PPCBE /SUBSYSTEM:XBOX`) produces the `.exe` that
/// `imagexex.exe` turns into a `.xex`. The linker binary comes from
/// `$GLCC_LD` (a wrapper script can exec it under wine), else a
/// bare `link.exe` on `PATH`.
pub(crate) fn xenon_link(job: &Job) -> bool {
    job.target.os == Os::Xenon
}

/// XDK library directories for the Xenon link: `$GLCC_XDK_LIB`
/// (split on `:`/`;`) when set, else the conventional locations
/// (the crosskit VM's extracted XDK and a blue-style vendored tree),
/// kept only when they exist.
pub(crate) fn xenon_libpaths() -> Vec<PathBuf> {
    if let Some(v) = std::env::var_os("GLCC_XDK_LIB") {
        let v = v.to_string_lossy();
        let dirs: Vec<PathBuf> = v.split([':', ';']).filter(|s| !s.is_empty()).map(PathBuf::from).collect();
        if !dirs.is_empty() {
            return dirs;
        }
    }
    [
        "/home/xrunner/XDK/lib/xbox",
        "/home/xrunner/vc/lib",
        "tools/crosskit/build/XDK/lib/xbox",
        "tools/crosskit/build/vstree/Program Files/Microsoft Visual Studio 10.0/VC/lib",
    ]
    .iter()
    .map(PathBuf::from)
    .filter(|p| p.is_dir())
    .collect()
}

/// MSVC linker binary; `GLCC_LD` overrides (e.g. `lld-link`), the same
/// knob `-fuse-ld` feeds on the gcc-shaped path.
pub(crate) fn msvc_linker() -> OsString {
    std::env::var_os("GLCC_LD").unwrap_or_else(|| msvc_tool("link"))
}

/// The MSVC librarian, for `-o *.a` bundles.
pub(crate) fn msvc_librarian() -> OsString {
    std::env::var_os("GLCC_AR").unwrap_or_else(|| msvc_tool("lib"))
}

/// An MSVC build tool by base name: the full path from the discovered
/// toolchain `bin` directory when one is found (the tools are not on
/// `PATH` outside a Developer Command Prompt), else the bare name.
fn msvc_tool(name: &str) -> OsString {
    if let Some(bin) = glcc_pp::msvc_dirs().and_then(|dirs| dirs.bin.as_ref()) {
        let cand = bin.join(format!("{name}.exe"));
        if cand.is_file() {
            return cand.into_os_string();
        }
    }
    OsString::from(format!("{name}.exe"))
}

/// Where the staged glcc runtime lives, by flavor file name (`glccrt.o`
/// on ELF hosts, `glccrt-win64.lib` on Windows): `$GLCC_RT` names the
/// file directly when set, otherwise `~/.local/lib/glcc/<name>` first,
/// then `/usr/lib/glcc/<name>`, where an ELF host's `make install`
/// puts it.
pub(crate) fn glcc_runtime_candidates(name: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(rt) = std::env::var_os("GLCC_RT")
        && !rt.is_empty() {
            out.push(PathBuf::from(rt));
        }
    if let Some(home) = home_dir() {
        out.push(home.join(".local/lib/glcc").join(name));
    }
    out.push(PathBuf::from("/usr/lib/glcc").join(name));
    out
}

/// Directories holding glcc-owned standard headers. `$GLCC_INCLUDE`
/// names one directly; otherwise the staged runtime directory and the
/// system install location are tried.
fn glcc_include_candidates() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(dir) = std::env::var_os("GLCC_INCLUDE")
        && !dir.is_empty() {
            out.push(PathBuf::from(dir));
        }
    if let Some(home) = home_dir() {
        out.push(home.join(".local/lib/glcc/include"));
    }
    out.push(PathBuf::from("/usr/lib/glcc/include"));
    out
}

/// First staged header directory containing glcc's `tgmath.h`.
pub(crate) fn find_glcc_include_dir() -> Option<PathBuf> {
    glcc_include_candidates().into_iter().find(|dir| dir.join("tgmath.h").is_file())
}

/// The user's home directory: `HOME`, then `USERPROFILE` (Windows), so
/// the staged runtime is found on every host.
pub(crate) fn home_dir() -> Option<PathBuf> {
    for key in ["HOME", "USERPROFILE"] {
        if let Some(v) = std::env::var_os(key)
            && !v.is_empty() {
                return Some(PathBuf::from(v));
            }
    }
    None
}

/// First candidate that exists on disk, if any.
pub(crate) fn find_glcc_runtime(name: &str) -> Option<PathBuf> {
    glcc_runtime_candidates(name).into_iter().find(|p| p.is_file())
}

/// Whether the link should pull the glcc runtime (`glccrt.o` on ELF
/// hosts, `glccrt-win64.lib` on Windows): never under
/// `-nostdlib`/`-nostartfiles`, like the system crt files.
pub(crate) fn wants_glcc_runtime(job: &Job) -> bool {
    !job.order.iter().any(|item| match item {
        OrderItem::LinkArg(a) => a == "-nostdlib" || a == "-nostartfiles",
        OrderItem::Input(_) => false,
    })
}

/// Whether the staged runtime reaches libm at link time: the aarch64
/// and riscv64 quad trampolines branch to the toolchain's `sqrtl`
/// (`rt/glccrt.c`), while the x86-64 soft-float combine is
/// self-contained.
pub(crate) fn quad_runtime_needs_libm(arch: Arch) -> bool {
    matches!(arch, Arch::Aarch64 | Arch::Riscv64)
}

/// Whether `name` is an executable on PATH (probed with `--version`).
pub(crate) fn tool_available(name: &str) -> bool {
    Command::new(name)
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

pub(crate) fn mold_available() -> bool {
    tool_available("mold")
}

