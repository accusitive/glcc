// Build script: bake the staged EDG C++ runtime location into glcpp.
// edg-sys publishes `cargo:libc_dir` metadata (Cargo exposes it as
// `DEP_EDG_LIBC_DIR` since edg-sys sets `links = "edg"`); `rustc-env`
// makes it visible to `env!` in this crate, which forwards it to the
// driver via `EdgOps`.
//
// A stage2 build (GLCPP_EDG_STAGE2_DIR set by tools/stage2.bash) links
// EDG front-end and bridge objects that an earlier glcpp compiled.
// Those objects call the glcc runtime's wide-float helpers
// (`__glcc_*tf3`, `__glccrt_f80_*`) instead of inlining the
// conversions the way a host C++ compiler does, so the staged runtime
// object must be linked into the glcpp binary itself. rustc-link-arg
// only applies to this package's own targets, hence it is emitted
// here rather than by edg-sys (whose archives this binary links).

use std::path::PathBuf;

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

/// The glcc runtime staged by the root build script, in the flavor
/// matching this build's target: `glccrt.o` (ELF), `glccrt-win64.lib`
/// (MSVC), or `glccrt-mingw.a` (mingw).
fn staged_glccrt() -> PathBuf {
    let dir = home_dir().join(".local/lib/glcc");
    let target = std::env::var("TARGET").unwrap_or_default();
    if target.contains("windows-msvc") {
        dir.join("glccrt-win64.lib")
    } else if target.contains("windows") {
        dir.join("glccrt-mingw.a")
    } else {
        dir.join("glccrt.o")
    }
}

fn main() {
    // The script still runs when only the workspace is selected and the
    // EDG-backed binary is skipped; only `cxx` builds need the runtime dir.
    if std::env::var_os("CARGO_FEATURE_CXX").is_none() {
        println!("cargo:rerun-if-changed=build.rs");
        return;
    }
    // edg-sys sets `links = "edg"`, so its `cargo:libc_dir` metadata
    // arrives as `DEP_EDG_LIBC_DIR`. It is absent on hosts where the
    // EDG runtime cannot be built (non-x86; see edg-sys/build.rs) --
    // the driver already warns and links against libstdc++ only.
    if let Ok(dir) = std::env::var("DEP_EDG_LIBC_DIR")
        && !dir.is_empty()
    {
        println!("cargo:rustc-env=GLCPP_LIBC_DIR={dir}");
    }
    // Stage2 (self-hosted) build: link the staged glcc runtime into
    // this binary so the glcpp-compiled EDG/bridge objects resolve
    // their wide-float helper calls.
    println!("cargo:rerun-if-env-changed=GLCPP_EDG_STAGE2_DIR");
    println!("cargo:rerun-if-env-changed=GLCPP_EDG_STAGE2_BRIDGE_DIR");
    if std::env::var_os("GLCPP_EDG_STAGE2_DIR").is_some()
        || std::env::var_os("GLCPP_EDG_STAGE2_BRIDGE_DIR").is_some()
    {
        let glccrt = staged_glccrt();
        assert!(
            glccrt.exists(),
            "missing staged glcc runtime {} (run `cargo build` first so the root build script stages it)",
            glccrt.display()
        );
        println!("cargo:rerun-if-changed={}", glccrt.display());
        println!("cargo:rustc-link-arg={}", glccrt.display());
    }
}
