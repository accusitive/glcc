//! Host toolchain discovery: where clang and the Visual Studio / Windows
//! SDK layout live on this machine.
//!
//! The preprocessor seeds its predefines and include paths from clang, the
//! driver needs `link.exe`, `lib.exe`, and the MSVC library directories for
//! Windows-target links, and the build script stages the Win64 runtime with
//! them. None is on `PATH` outside a Developer Command Prompt, so callers
//! look here instead of relying on the environment. Nothing here runs on
//! ELF hosts beyond the `clang` probe.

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
