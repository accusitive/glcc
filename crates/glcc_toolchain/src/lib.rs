//! Host toolchain discovery: where clang, the Visual Studio / Windows SDK
//! layout, and the mingw-w64 cross toolchain live on this machine.
//!
//! The preprocessor seeds its predefines and include paths from clang, the
//! driver needs `link.exe`, `lib.exe`, and the MSVC library directories for
//! Windows-target links, and the build script stages the Win64 runtime with
//! them. None is on `PATH` outside a Developer Command Prompt, so callers
//! look here instead of relying on the environment. The mingw-w64 probe
//! exists for `--target=x86_64-w64-mingw32`, whose headers, libraries and
//! C++ runtime come from that toolchain rather than from MSVC. Nothing here
//! runs on ELF hosts beyond the `clang` probe.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

/// The clang binary: `clang` on `PATH` when it responds, else the usual
/// install locations (Visual Studio's LLVM component, standalone LLVM).
/// Callers layer `GLCC_PP` on top; this is only the default.
pub fn find_clang() -> Option<PathBuf> {
    static CACHE: OnceLock<Option<PathBuf>> = OnceLock::new();
    CACHE.get_or_init(find_clang_uncached).clone()
}

/// GNU-compatible C++ drivers probed for the host platform EDG mimics, in
/// preference order. GCC first because EDG's `--gnu_version` and warning
/// baseline are GCC's; clang and generic drivers follow for hosts that only
/// have those.
pub const HOST_CXX_CANDIDATES: &[&str] = &["g++", "clang++", "c++", "gcc", "clang", "cc"];

/// The host C++ compiler EDG should model: `GLCPP_HOST_CC` when set, else the
/// first installed candidate from [`HOST_CXX_CANDIDATES`]. `None` when the
/// host has no GNU-compatible driver.
pub fn find_host_cxx() -> Option<PathBuf> {
    static CACHE: OnceLock<Option<PathBuf>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            if let Some(cc) = std::env::var_os("GLCPP_HOST_CC").filter(|cc| !cc.is_empty()) {
                return Some(PathBuf::from(cc));
            }
            HOST_CXX_CANDIDATES.iter().find_map(|name| {
                let path = find_program(name)?;
                runs(&path).then_some(path)
            })
        })
        .clone()
}

/// This process's `PATH` with `dir` prepended. Compiler drivers keep their
/// helper executables (`cc1plus`, `as`) next to themselves, and Windows
/// finds them through `PATH` even when the driver itself was located in a
/// known install tree rather than on `PATH`.
pub fn prepend_to_path(dir: &Path) -> Option<std::ffi::OsString> {
    let mut entries = vec![dir.to_path_buf()];
    if let Some(path) = std::env::var_os("PATH") {
        entries.extend(std::env::split_paths(&path));
    }
    std::env::join_paths(entries).ok()
}

fn runs(prog: &Path) -> bool {
    Command::new(prog)
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

#[cfg(not(windows))]
fn find_clang_uncached() -> Option<PathBuf> {
    runs(Path::new("clang")).then(|| PathBuf::from("clang"))
}

#[cfg(windows)]
fn find_clang_uncached() -> Option<PathBuf> {
    if runs(Path::new("clang")) {
        return Some(PathBuf::from("clang"));
    }
    let env = Env::current();
    first_existing(clang_candidates(&visual_studio_roots(&env), &env))
}

/// Install locations for clang when it is not on `PATH`, in probe order:
/// Visual Studio's bundled LLVM (the x64 host binary first) in each install
/// root, then standalone LLVM under each Program Files directory.
#[cfg(any(windows, test))]
fn clang_candidates(vs_roots: &[PathBuf], env: &Env) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for vs in vs_roots {
        for suffix in [r"VC\Tools\Llvm\x64\bin\clang.exe", r"VC\Tools\Llvm\bin\clang.exe"] {
            out.push(vs.join(suffix));
        }
    }
    for root in ["ProgramFiles", "ProgramFiles(x86)"] {
        if let Some(dir) = env.path(root) {
            out.push(dir.join(r"LLVM\bin\clang.exe"));
        }
    }
    out
}

/// A mingw-w64 cross toolchain: the C compiler driver, the `bin` directory
/// (Windows finds the driver's own DLLs through `PATH`, not next to the
/// calling executable), the GNU version it reports, and the C and C++ system
/// include search.
#[derive(Debug, Clone)]
pub struct MingwDirs {
    pub gcc: PathBuf,
    pub bin: PathBuf,
    /// `MMmmpp` (GCC's `__GNUC__` encoding): `16.2.0` is `160200`.
    pub gnu_version: String,
    pub includes: Vec<PathBuf>,
    pub cxx_includes: Vec<PathBuf>,
}

impl MingwDirs {
    /// This process's environment with the toolchain's `bin` appended to
    /// `PATH`. Appending rather than prepending keeps the host's `gcc`/`cc`
    /// first for other targets while still letting the mingw driver's
    /// subprocesses (and its headers, through `Command`) resolve.
    pub fn env_path(&self) -> Option<std::ffi::OsString> {
        append_path(std::env::var_os("PATH").as_deref(), &self.bin)
    }
}

/// Locate the mingw-w64 toolchain for `triple` (e.g. `x86_64-w64-mingw32`):
/// the `<triple>-gcc` driver on `PATH` or in a well-known install, plus the
/// include paths that driver reports.
pub fn mingw_dirs(triple: &str) -> Option<&'static MingwDirs> {
    static CACHE: OnceLock<Option<(String, MingwDirs)>> = OnceLock::new();
    let cached = CACHE.get_or_init(|| find_mingw_dirs(triple).map(|dirs| (triple.to_string(), dirs)));
    let (cached_triple, dirs) = cached.as_ref()?;
    (cached_triple == triple).then_some(dirs)
}

fn find_mingw_dirs(triple: &str) -> Option<MingwDirs> {
    let driver = find_program(&format!("{triple}-gcc"))?;
    let bin = driver.parent()?.to_path_buf();
    let path = append_path(std::env::var_os("PATH").as_deref(), &bin);
    let search = |lang: &str| gcc_include_dirs(&driver, path.as_deref(), lang);
    Some(MingwDirs {
        includes: search("c"),
        cxx_includes: search("c++"),
        gnu_version: gcc_gnu_version(&driver, path.as_deref()),
        gcc: driver,
        bin,
    })
}

/// `--gnu_version` for EDG: `16.2.0` becomes GCC's `160200` encoding. An
/// unparseable version falls back to the 13.2 the Linux configuration
/// assumes.
fn gcc_gnu_version(gcc: &Path, path: Option<&std::ffi::OsStr>) -> String {
    const FALLBACK: &str = "130200";
    let mut cmd = Command::new(gcc);
    cmd.arg("-dumpfullversion");
    if let Some(path) = path {
        cmd.env("PATH", path);
    }
    let Ok(output) = cmd.output() else {
        return FALLBACK.to_string();
    };
    let text = String::from_utf8_lossy(&output.stdout);
    let mut parts = text.trim().split('.');
    let mut num = |fallback: u32| parts.next().and_then(|p| p.parse().ok()).unwrap_or(fallback);
    format!("{:02}{:02}{:02}", num(13), num(2), num(0))
}

/// The executable named `name` for the current host: every `PATH` entry in
/// order, then — on Windows — the mingw-w64 installs MSYS2 and the usual
/// standalone distributions use.
fn find_program(name: &str) -> Option<PathBuf> {
    let exe = if cfg!(windows) { format!("{name}.exe") } else { String::from(name) };
    let from_path = || {
        std::env::split_paths(&std::env::var_os("PATH")?)
            .map(|dir| dir.join(&exe))
            .find(|candidate| candidate.is_file())
    };
    if let Some(found) = from_path() {
        return Some(found);
    }
    if !cfg!(windows) {
        return None;
    }
    // A `ucrt64`/`clang64` install puts its own `gcc.exe` on `PATH` but
    // keeps the triple-prefixed driver beside it.
    let host_path = std::env::var_os("PATH")?;
    let dirs = std::env::split_paths(&host_path)
        .filter(|dir| dir.join("gcc.exe").is_file() || dir.join("cc.exe").is_file());
    let mut candidates: Vec<PathBuf> = dirs.collect();
    candidates.extend(mingw_prefixes().into_iter().map(|prefix| prefix.join("bin")));
    candidates.into_iter().map(|dir| dir.join(&exe)).find(|candidate| candidate.is_file())
}

/// Configured (`GLCC_MINGW_BIN`) and default mingw-w64 install prefixes.
#[cfg(windows)]
fn mingw_prefixes() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(bin) = std::env::var_os("GLCC_MINGW_BIN")
        && !bin.is_empty() {
            let bin = PathBuf::from(bin);
            out.push(bin.parent().map_or_else(|| bin.clone(), Path::to_path_buf));
        }
    let drive = std::env::var_os("SystemDrive").map_or_else(|| String::from("C:"), |v| v.to_string_lossy().into_owned());
    let root = PathBuf::from(format!("{drive}\\"));
    for name in ["mingw64", "ucrt64", "clang64", "clangarm64"] {
        out.push(root.join("msys64").join(name));
    }
    out.push(root.join("mingw64"));
    if let Some(programdata) = std::env::var_os("ProgramData") {
        out.push(PathBuf::from(programdata).join("mingw64"));
    }
    for root in ["ProgramFiles", "ProgramFiles(x86)"] {
        if let Some(dir) = std::env::var_os(root).filter(|v| !v.is_empty()) {
            out.push(PathBuf::from(dir).join("mingw64"));
        }
    }
    out
}

#[cfg(not(windows))]
fn mingw_prefixes() -> Vec<PathBuf> {
    Vec::new()
}

/// The `#include <...>` search of `gcc` for `lang` (`c` or `c++`), parsed
/// from its `-v` preamble. Empty when the driver does not run.
fn gcc_include_dirs(gcc: &Path, path: Option<&std::ffi::OsStr>, lang: &str) -> Vec<PathBuf> {
    let mut cmd = Command::new(gcc);
    cmd.args(["-E", &format!("-x{lang}"), "-v", "-"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    if let Some(path) = path {
        cmd.env("PATH", path);
    }
    let Ok(output) = cmd.output() else {
        return Vec::new();
    };
    let mut dirs = Vec::new();
    let mut in_list = false;
    for line in String::from_utf8_lossy(&output.stderr).lines() {
        if line.starts_with("#include <...> search starts here:") {
            in_list = true;
        } else if line.starts_with("End of search list.") {
            break;
        } else if in_list && !line.trim().is_empty() {
            dirs.push(lexical_normalize(Path::new(line.trim())));
        }
    }
    dirs.retain(|dir| dir.is_dir());
    dirs
}

/// `path` with a `dir` appended, keeping any existing `PATH` order. `None`
/// when the two cannot be joined (a non-Unicode path element).
fn append_path(path: Option<&std::ffi::OsStr>, dir: &Path) -> Option<std::ffi::OsString> {
    let mut entries: Vec<PathBuf> = match path {
        Some(path) => std::env::split_paths(path).collect(),
        None => Vec::new(),
    };
    if !entries.iter().any(|entry| entry == dir) {
        entries.push(dir.to_path_buf());
    }
    std::env::join_paths(entries).ok()
}

/// Remove `.` components and resolve `..` lexically (the paths gcc prints
/// mix `bin/../lib` with absolute prefixes); no filesystem access.
fn lexical_normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                out.pop();
            }
            other => out.push(other),
        }
    }
    out
}

/// The MSVC include directories, library directories, and host `bin`
/// directory (where `link.exe`/`lib.exe` live), in compiler search order.
pub struct MsvcDirs {
    pub bin: Option<PathBuf>,
    pub includes: Vec<PathBuf>,
    pub libs: Vec<PathBuf>,
}

/// Discover the MSVC toolchain and Windows SDK layout. `None` when the
/// host has neither (non-Windows hosts always yield `None`).
pub fn msvc_dirs() -> Option<&'static MsvcDirs> {
    static CACHE: OnceLock<Option<MsvcDirs>> = OnceLock::new();
    CACHE.get_or_init(find_msvc_dirs).as_ref()
}

#[cfg(not(windows))]
fn find_msvc_dirs() -> Option<MsvcDirs> {
    None
}

#[cfg(windows)]
fn find_msvc_dirs() -> Option<MsvcDirs> {
    let env = Env::current();
    let vc_tools = find_vc_tools(&env);
    let sdk = find_windows_sdk(&env);
    msvc_dirs_from(vc_tools.as_deref(), sdk.as_ref(), std::env::consts::ARCH)
}

/// Assemble the compiler search order from a discovered MSVC toolchain root
/// and SDK layout, keeping only directories that exist.
#[cfg(any(windows, test))]
fn msvc_dirs_from(vc_tools: Option<&Path>, sdk: Option<&WindowsSdk>, host_arch: &str) -> Option<MsvcDirs> {
    if vc_tools.is_none() && sdk.is_none() {
        return None;
    }
    let mut bin = None;
    let mut includes = Vec::new();
    let mut libs = Vec::new();
    if let Some(vc) = vc_tools {
        includes.push(vc.join("include"));
        libs.push(vc.join("lib").join("x64"));
        bin = host_bin_dir(vc, host_arch);
    }
    if let Some(sdk) = sdk {
        for part in ["ucrt", "shared", "um"] {
            includes.push(sdk.includes.join(part));
        }
        for part in ["ucrt", "um"] {
            libs.push(sdk.libs.join(part).join("x64"));
        }
    }
    includes.retain(|d| d.is_dir());
    libs.retain(|d| d.is_dir());
    Some(MsvcDirs { bin, includes, libs })
}

/// `VC\Tools\MSVC\<version>`: `VCToolsInstallDir` when a Developer Command
/// Prompt set it, else the newest version found across the Visual Studio
/// install roots.
#[cfg(any(windows, test))]
fn find_vc_tools(env: &Env) -> Option<PathBuf> {
    if let Some(dir) = env.path("VCToolsInstallDir") {
        if dir.is_dir() {
            return Some(dir);
        }
    }
    let roots = visual_studio_roots(env).into_iter().map(|vs| vs.join(r"VC\Tools\MSVC"));
    newest_version_dir(roots, |_| true)
}

/// The newest Windows 10/11 SDK, or the one `WindowsSdkDir` +
/// `WindowsSDKVersion` name (Developer Command Prompt).
#[cfg(any(windows, test))]
struct WindowsSdk {
    includes: PathBuf,
    libs: PathBuf,
}

#[cfg(any(windows, test))]
fn find_windows_sdk(env: &Env) -> Option<WindowsSdk> {
    if let Some(dir) = env.path("WindowsSdkDir") {
        if let Some(version) = env.get("WindowsSDKVersion") {
            let version = version.to_string_lossy();
            let version = version.trim_end_matches('\\');
            let includes = dir.join("Include").join(version);
            let libs = dir.join("Lib").join(version);
            if includes.is_dir() && libs.is_dir() {
                return Some(WindowsSdk { includes, libs });
            }
        }
    }
    for root in ["ProgramFiles(x86)", "ProgramFiles"] {
        let Some(pf) = env.path(root) else {
            continue;
        };
        let root = pf.join(r"Windows Kits\10");
        let lib_root = root.join("Lib");
        let include_roots = [root.join("Include")];
        let Some(includes) = newest_version_dir(include_roots, |path| path.file_name().is_some_and(|name| lib_root.join(name).is_dir())) else {
            continue;
        };
        let libs = lib_root.join(includes.file_name()?);
        return Some(WindowsSdk { includes, libs });
    }
    None
}

/// The numerically newest version-named subdirectory across `dirs` that
/// `usable` accepts. Ties keep the first directory seen.
#[cfg(any(windows, test))]
fn newest_version_dir(dirs: impl IntoIterator<Item = PathBuf>, usable: impl Fn(&Path) -> bool) -> Option<PathBuf> {
    let mut best: Option<(Vec<u32>, PathBuf)> = None;
    for dir in dirs {
        let Ok(entries) = std::fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_dir() || !usable(&path) {
                continue;
            }
            let Some(version) = parse_version(&entry.file_name().to_string_lossy()) else {
                continue;
            };
            if best.as_ref().is_none_or(|(b, _)| version > *b) {
                best = Some((version, path));
            }
        }
    }
    best.map(|(_, path)| path)
}

/// The `bin` directory holding the x64-build host tools for a `VC\Tools\
/// MSVC\<version>` directory, e.g. `bin\Hostx64\x64` for a 64-bit host.
#[cfg(any(windows, test))]
fn host_bin_dir(vc: &Path, host_arch: &str) -> Option<PathBuf> {
    let host = match host_arch {
        "x86" => "Hostx86",
        "aarch64" => "Hostarm64",
        _ => "Hostx64",
    };
    first_dir([vc.join("bin").join(host).join("x64")])
}

/// Visual Studio install roots: `vswhere` (any product, any edition),
/// then the well-known install directories.
#[cfg(any(windows, test))]
fn visual_studio_roots(env: &Env) -> Vec<PathBuf> {
    let mut out = vswhere_roots(env);
    out.extend(vs_install_dirs(env));
    out
}

/// Install roots reported by `vswhere`, in Program Files probe order.
#[cfg(any(windows, test))]
fn vswhere_roots(env: &Env) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for root in ["ProgramFiles(x86)", "ProgramFiles"] {
        let Some(pf) = env.path(root) else {
            continue;
        };
        let vswhere = pf.join(r"Microsoft Visual Studio\Installer\vswhere.exe");
        let args = ["-latest", "-products", "*", "-property", "installationPath"];
        let Ok(outp) = Command::new(&vswhere).args(args).output() else {
            continue;
        };
        if outp.status.success() {
            let path = String::from_utf8_lossy(&outp.stdout).trim().to_string();
            if !path.is_empty() {
                out.push(PathBuf::from(path));
            }
        }
    }
    out
}

/// Well-known Visual Studio install directories under `ProgramFiles`.
#[cfg(any(windows, test))]
fn vs_install_dirs(env: &Env) -> Vec<PathBuf> {
    let Some(pf) = env.path("ProgramFiles") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for year in ["2022", "2019"] {
        for edition in ["Enterprise", "Professional", "Community", "BuildTools", "Preview"] {
            out.push(pf.join("Microsoft Visual Studio").join(year).join(edition));
        }
    }
    out
}

/// First candidate that is an existing file, preserving probe order.
#[cfg(any(windows, test))]
fn first_existing(candidates: impl IntoIterator<Item = PathBuf>) -> Option<PathBuf> {
    candidates.into_iter().find(|path| path.is_file())
}

/// First candidate that is an existing directory, preserving probe order.
#[cfg(any(windows, test))]
fn first_dir(candidates: impl IntoIterator<Item = PathBuf>) -> Option<PathBuf> {
    candidates.into_iter().find(|path| path.is_dir())
}

/// Parse a dotted version directory name (`14.34.31933`, `10.0.22621.0`)
/// for newest-wins selection; `None` for names that are not versions.
#[cfg(any(windows, test))]
fn parse_version(name: &str) -> Option<Vec<u32>> {
    if name.is_empty() {
        return None;
    }
    name.split('.').map(|part| part.parse().ok()).collect()
}

/// Environment view used by the path builders. Production reads the process
/// environment on demand (preserving its Windows lookup semantics); tests
/// inject a map so candidate selection runs without a Windows host.
#[cfg(any(windows, test))]
enum Env {
    #[cfg(windows)]
    Process,
    #[cfg(test)]
    Map(std::collections::BTreeMap<std::ffi::OsString, std::ffi::OsString>),
}

#[cfg(any(windows, test))]
impl Env {
    #[cfg(windows)]
    fn current() -> Self {
        Self::Process
    }

    fn get(&self, key: &str) -> Option<std::ffi::OsString> {
        match self {
            #[cfg(windows)]
            Self::Process => std::env::var_os(key),
            #[cfg(test)]
            Self::Map(vars) => vars.get(std::ffi::OsStr::new(key)).cloned(),
        }
    }

    fn path(&self, key: &str) -> Option<PathBuf> {
        self.get(key).map(PathBuf::from)
    }

    #[cfg(test)]
    fn insert(&mut self, key: &str, value: impl Into<std::ffi::OsString>) {
        match self {
            #[cfg(windows)]
            Self::Process => unreachable!("tests inject a map"),
            #[cfg(test)]
            Self::Map(vars) => {
                vars.insert(key.into(), value.into());
            }
        }
    }
}

#[cfg(test)]
impl Default for Env {
    fn default() -> Self {
        Self::Map(std::collections::BTreeMap::new())
    }
}

#[cfg(test)]
mod tests;
