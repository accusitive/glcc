use super::*;

use std::ffi::OsStr;
use std::sync::atomic::{AtomicUsize, Ordering};

#[test]
fn versions_order_numerically_not_lexically() {
    assert!(parse_version("10.0.22621.0") > parse_version("10.0.19041.0"));
    assert!(parse_version("14.34.31933") > parse_version("14.9.31933"));
    assert!(parse_version("2022") > parse_version("2019"));
    assert_eq!(parse_version("not-a-version"), None);
    assert_eq!(parse_version(""), None);
}

fn env<K, V>(vars: impl IntoIterator<Item = (K, V)>) -> Env
where
    K: AsRef<OsStr>,
    V: AsRef<OsStr>,
{
    Env::Map(vars.into_iter().map(|(key, value)| (key.as_ref().to_os_string(), value.as_ref().to_os_string())).collect())
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let serial = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("glcc_toolchain_{tag}_{}_{serial}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn dir(&self, rel: &str) -> PathBuf {
        let path = self.0.join(rel);
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    fn dir_join(&self, parts: &[&str]) -> PathBuf {
        let path = parts.iter().fold(self.0.clone(), |path, part| path.join(part));
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    fn file(&self, rel: &str) -> PathBuf {
        let path = self.0.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"").unwrap();
        path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn first_existing_preserves_probe_order() {
    let tmp = TempDir::new("first_existing");
    let first = tmp.file("first");
    let second = tmp.file("second");
    let missing = tmp.path().join("missing");

    assert_eq!(first_existing([missing.clone(), first.clone(), second.clone()]), Some(first));
    assert_eq!(first_existing([second.clone(), missing, second.clone()]), Some(second));
    assert_eq!(first_existing([]), None);
}

#[test]
fn first_dir_preserves_probe_order() {
    let tmp = TempDir::new("first_dir");
    let first = tmp.dir("first");
    let second = tmp.dir("second");
    let file = tmp.file("file");
    let missing = tmp.path().join("missing");

    assert_eq!(first_dir([file, first.clone(), second.clone()]), Some(first));
    assert_eq!(first_dir([second.clone(), missing]), Some(second));
    assert_eq!(first_dir([]), None);
}

#[test]
fn clang_candidates_follow_probe_order() {
    let env = env([("ProgramFiles", r"C:\PF"), ("ProgramFiles(x86)", r"C:\PF86")]);
    let roots = [PathBuf::from(r"C:\VS1"), PathBuf::from(r"C:\VS2")];

    let expected = [
        Path::new(r"C:\VS1").join(r"VC\Tools\Llvm\x64\bin\clang.exe"),
        Path::new(r"C:\VS1").join(r"VC\Tools\Llvm\bin\clang.exe"),
        Path::new(r"C:\VS2").join(r"VC\Tools\Llvm\x64\bin\clang.exe"),
        Path::new(r"C:\VS2").join(r"VC\Tools\Llvm\bin\clang.exe"),
        Path::new(r"C:\PF").join(r"LLVM\bin\clang.exe"),
        Path::new(r"C:\PF86").join(r"LLVM\bin\clang.exe"),
    ];

    assert_eq!(clang_candidates(&roots, &env), expected);
}

#[test]
fn clang_candidates_skip_missing_program_files() {
    let only_program_files = env([("ProgramFiles", r"C:\PF")]);
    assert_eq!(clang_candidates(&[], &only_program_files), [Path::new(r"C:\PF").join(r"LLVM\bin\clang.exe")]);

    assert!(clang_candidates(&[], &Env::default()).is_empty());
}

#[test]
fn vs_install_dirs_require_program_files_and_keep_year_order() {
    let dirs = vs_install_dirs(&env([("ProgramFiles", r"C:\PF")]));
    let expected: Vec<PathBuf> = ["2022", "2019"]
        .into_iter()
        .flat_map(|year| {
            ["Enterprise", "Professional", "Community", "BuildTools", "Preview"].map(move |edition| Path::new(r"C:\PF").join("Microsoft Visual Studio").join(year).join(edition))
        })
        .collect();
    assert_eq!(dirs, expected);

    assert!(vs_install_dirs(&env([("ProgramFiles(x86)", r"C:\PF86")])).is_empty());
}

#[test]
fn newest_version_dir_compares_across_roots() {
    let tmp = TempDir::new("versions");
    let old = tmp.dir("root1/14.9.31933");
    let new = tmp.dir("root2/14.34.31933");
    tmp.dir("root2/not-a-version");

    let roots = [tmp.path().join("root1"), tmp.path().join("root2")];
    assert_ne!(old, new);
    assert_eq!(newest_version_dir(roots, |_| true), Some(new));
    assert_eq!(newest_version_dir([tmp.path().join("missing")], |_| true), None);
    assert_eq!(newest_version_dir([tmp.path().join("root1")], |_| false), None);
}

#[test]
fn find_vc_tools_uses_environment_override_and_stays_none_without_roots() {
    let tmp = TempDir::new("vc_tools");
    let vc = tmp.dir("VC/Tools/MSVC/14.34.31933");

    assert_eq!(find_vc_tools(&env([("VCToolsInstallDir", vc.as_path())])), Some(vc.clone()));
    assert_eq!(find_vc_tools(&env([("VCToolsInstallDir", tmp.path().join("missing"))])), None);
    assert_eq!(find_vc_tools(&Env::default()), None);
}

#[test]
fn find_vc_tools_selects_newest_version_from_fake_install() {
    let tmp = TempDir::new("vc_install");
    let old = tmp.dir_join(&["Microsoft Visual Studio", "2022", "Community", r"VC\Tools\MSVC", "14.9.31933"]);
    let new = tmp.dir_join(&["Microsoft Visual Studio", "2022", "Community", r"VC\Tools\MSVC", "14.34.31933"]);

    assert_ne!(old, new);
    assert_eq!(find_vc_tools(&env([("ProgramFiles", tmp.path())])), Some(new));
}

#[test]
fn windows_sdk_uses_named_version_before_newest() {
    let tmp = TempDir::new("sdk_named");
    let sdk = tmp.dir("sdk");
    let named_includes = tmp.dir(r"sdk/Include/10.0.19041.0");
    let named_libs = tmp.dir(r"sdk/Lib/10.0.19041.0");
    tmp.dir(r"sdk/Include/10.0.22621.0");
    tmp.dir(r"sdk/Lib/10.0.22621.0");

    let mut vars = env([("WindowsSdkDir", sdk.as_path())]);
    vars.insert("WindowsSDKVersion", r"10.0.19041.0\");

    let sdk = find_windows_sdk(&vars).unwrap();
    assert_eq!(sdk.includes, named_includes);
    assert_eq!(sdk.libs, named_libs);
}

#[test]
fn windows_sdk_picks_newest_complete_version() {
    let tmp = TempDir::new("sdk_newest");
    let old_includes = tmp.dir_join(&[r"Windows Kits\10", "Include", "10.0.19041.0"]);
    let old_libs = tmp.dir_join(&[r"Windows Kits\10", "Lib", "10.0.19041.0"]);
    let new_includes = tmp.dir_join(&[r"Windows Kits\10", "Include", "10.0.22621.0"]);
    let new_libs = tmp.dir_join(&[r"Windows Kits\10", "Lib", "10.0.22621.0"]);
    tmp.dir_join(&[r"Windows Kits\10", "Include", "10.0.99999.0"]);

    let sdk = find_windows_sdk(&env([("ProgramFiles(x86)", tmp.path())])).unwrap();
    assert_eq!(sdk.includes, new_includes);
    assert_eq!(sdk.libs, new_libs);
    assert_ne!(sdk.includes, old_includes);
    assert_ne!(sdk.libs, old_libs);

    assert!(find_windows_sdk(&Env::default()).is_none());
}

#[test]
fn msvc_dirs_from_builds_compiler_search_order() {
    let tmp = TempDir::new("msvc_order");
    let vc = tmp.dir("vc");
    let vc_include = tmp.dir("vc/include");
    let vc_lib = tmp.dir("vc/lib/x64");
    let vc_bin = tmp.dir("vc/bin/Hostx64/x64");
    let sdk_includes = tmp.dir("sdk/Include/10.0.22621.0");
    let sdk_libs = tmp.dir("sdk/Lib/10.0.22621.0");
    let ucrt_include = tmp.dir("sdk/Include/10.0.22621.0/ucrt");
    let shared_include = tmp.dir("sdk/Include/10.0.22621.0/shared");
    let um_include = tmp.dir("sdk/Include/10.0.22621.0/um");
    let ucrt_lib = tmp.dir("sdk/Lib/10.0.22621.0/ucrt/x64");
    let um_lib = tmp.dir("sdk/Lib/10.0.22621.0/um/x64");
    let sdk = WindowsSdk {
        includes: sdk_includes,
        libs: sdk_libs,
    };

    let dirs = msvc_dirs_from(Some(&vc), Some(&sdk), "x86_64").unwrap();
    assert_eq!(dirs.bin, Some(vc_bin));
    assert_eq!(dirs.includes, [vc_include, ucrt_include, shared_include, um_include]);
    assert_eq!(dirs.libs, [vc_lib, ucrt_lib, um_lib]);
}

#[test]
fn msvc_dirs_from_filters_missing_directories() {
    let tmp = TempDir::new("msvc_filter");
    let vc = tmp.dir("vc");
    let vc_include = tmp.dir("vc/include");

    let dirs = msvc_dirs_from(Some(&vc), None, "x86_64").unwrap();
    assert_eq!(dirs.bin, None);
    assert_eq!(dirs.includes, [vc_include]);
    assert!(dirs.libs.is_empty());

    assert!(msvc_dirs_from(None, None, "x86_64").is_none());
}

#[test]
fn host_bin_dir_maps_host_architecture() {
    let tmp = TempDir::new("host_bin");
    let vc = tmp.dir("vc");
    let x64 = tmp.dir("vc/bin/Hostx64/x64");
    let x86 = tmp.dir("vc/bin/Hostx86/x64");
    let arm64 = tmp.dir("vc/bin/Hostarm64/x64");

    assert_eq!(host_bin_dir(&vc, "x86"), Some(x86));
    assert_eq!(host_bin_dir(&vc, "aarch64"), Some(arm64));
    assert_eq!(host_bin_dir(&vc, "x86_64"), Some(x64.clone()));
    assert_eq!(host_bin_dir(&vc, "unknown"), Some(x64));
}
