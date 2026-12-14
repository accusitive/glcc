//! Compile the vendored shokado library (`vendor/shokado`, see the
//! note there) plus this crate's shim into a static archive.

use std::path::PathBuf;

fn main() {
    let crate_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let shokado_src = crate_dir.join("../../vendor/shokado/src/lib/shokado");
    println!("cargo:rerun-if-changed={}", shokado_src.display());
    println!(
        "cargo:rerun-if-changed={}",
        crate_dir.join("native/shokado_shim.c").display()
    );

    let mut sources: Vec<PathBuf> = std::fs::read_dir(&shokado_src)
        .expect("vendor/shokado/src/lib/shokado must exist (vendored shokado)")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "c"))
        .collect();
    sources.sort();
    sources.push(crate_dir.join("native/shokado_shim.c"));

    cc::Build::new()
        .flag("-std=c11")
        .flag("-O2")
        .include(&shokado_src)
        .include(crate_dir.join("native"))
        .files(&sources)
        .compile("glcc_shokado");
}
