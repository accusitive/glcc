// build.rs (edg-sys) -- Build EDG (C-gen backend) as a static
// library plus a small C++ bridge exposing a stable C ABI, and stage
// EDG's C++ runtime (`libC.a`) for glcpp's link step.
//
//  1. Resolve EDG macro defines with `edg-cmakedef` for `linux-gcc/base` +
//     `linux-gcc/cpfe`, overriding only MAKE_FRONT_END_CALLABLE so the front
//     end can be invoked in-process (edg_main returns instead of exit()ing).
//  2. Generate `cmake_defines.h` + `err_codes.h`/`err_data.h` into OUT_DIR.
//  3. Compile all `edg/src/*.c` as C++14 (as EDG's own build does) plus the
//     bridge into `libedg_frontend.a` via the `cc` crate.
//  4. Configure EDG's cmake once and build `edg-cpp-rt-linux_x86_64`
//     (cpfe compiles its own runtime), staging `libC.a` into OUT_DIR and
//     publishing `cargo:libc_dir` metadata for glcpp.
//
// The host C++ compiler comes from the `cc` crate (cl on MSVC, g++/clang++
// elsewhere), so the build works with whatever toolchain cargo is already
// using. The macro configuration stays the `linux-gcc` one on every host: it
// is the configuration the rest of glcpp is tuned for, and the runtime
// `--target=<name>` switch (see `driver::edg`) picks the actual target's
// type sizes. Only the few knobs that describe the *host compiler* are
// re-pointed below when that compiler is MSVC.
//
// Generated files are written only when their content changes, and the
// cmake build reruns only when `edg/lib_src` is newer than the staged
// archive, so warm `cargo build` runs relink in seconds.

use std::collections::BTreeMap;
use std::env;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// C++/CLI and C++/CX need the MSVC metadata headers and EDG's MSIL
/// machinery; they stay off on every host that cannot supply them.
const CPPCLI_DEFINES: &[&str] = &[
    "CPPCLI_ENABLING_POSSIBLE",
    "CPPCX_ENABLING_POSSIBLE",
    "READ_CPPCLI_PORTABLE_ASSEMBLIES",
    "WRITE_CPPCLI_PORTABLE_ASSEMBLIES",
    "ALLOW_CPPCLI_AND_CPPCX_WITH_LOWERING",
];

fn run(cmd: &mut Command) {
    let status = cmd.status().expect("failed to spawn command");
    assert!(status.success(), "command failed: {cmd:?}");
}

/// `EDG_GCC_VER_SCRAPE` for the host GNU compiler, in EDG's `major * 10000`
/// spelling. EDG's eccp config uses it to decide whether to pass
/// GCC-14-only warning flags: a 13.x `gcc` rejects
/// `-Wno-error=return-mismatch`, while 14+ needs the flags because it
/// made those warnings errors by default. The config defaults the value
/// to 140000, which is wrong in both directions on a different host.
///
/// The compiler is `GLCPP_HOST_CC` when set, else the first installed
/// candidate from [`glcc_toolchain::HOST_CXX_CANDIDATES`]. A clang host
/// reports clang's version, not a GCC release, so it keeps EDG's baseline.
fn host_gcc_scrape_version() -> Option<String> {
    let cc = glcc_toolchain::find_host_cxx()?;
    let banner = Command::new(&cc).arg("--version").output().ok()?;
    let banner = String::from_utf8_lossy(&banner.stdout);
    if banner.to_ascii_lowercase().contains("clang") {
        return None;
    }
    let out = Command::new(&cc).arg("-dumpversion").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8(out.stdout).ok()?;
    let major = text.trim().split('.').next()?.parse::<u32>().ok()?;
    Some((major * 10000).to_string())
}

fn write_if_changed(path: &Path, content: &[u8]) -> bool {
    match fs::read(path) {
        Ok(existing) if existing == content => false,
        _ => {
            fs::write(path, content).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
            true
        }
    }
}

fn mtime(path: &Path) -> Option<std::time::SystemTime> {
    fs::metadata(path).and_then(|m| m.modified()).ok()
}

/// A Python 3 interpreter for EDG's build tools (`edg-cmakedef`).
/// `PYTHON` wins; otherwise probe the usual spellings, ending with the
/// Windows launcher (`py -3`), which is the only one present in many
/// Windows environments.
struct Python {
    exe: OsString,
    prefix: Vec<OsString>,
}

impl Python {
    fn find() -> Python {
        if let Some(exe) = env::var_os("PYTHON") {
            let py = Python { exe, prefix: Vec::new() };
            assert!(py.works(), "$PYTHON ({}) is not a working Python 3", py.exe.to_string_lossy());
            return py;
        }
        let candidates: [(&str, &[&str]); 3] = [("python3", &[]), ("python", &[]), ("py", &["-3"])];
        for (exe, prefix) in candidates {
            let py = Python {
                exe: OsString::from(exe),
                prefix: prefix.iter().map(OsString::from).collect(),
            };
            if py.works() {
                return py;
            }
        }
        panic!("no Python 3 interpreter found (tried python3, python, py -3; set PYTHON)");
    }

    fn works(&self) -> bool {
        let mut cmd = Command::new(&self.exe);
        cmd.args(&self.prefix).arg("--version").stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
        cmd.status().is_ok_and(|s| s.success())
    }

    fn command(&self, script: &Path) -> Command {
        let mut cmd = Command::new(&self.exe);
        cmd.args(&self.prefix).arg(script);
        cmd
    }
}

fn cmakedef_values(python: &Python, macro_root: &Path, tool: &Path, target: &str) -> BTreeMap<String, Option<String>> {
    let out = python
        .command(tool)
        .arg(macro_root)
        .arg(target)
        .arg("print-values")
        .output()
        .expect("failed to run edg-cmakedef");
    assert!(out.status.success(), "edg-cmakedef failed for {target}: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8(out.stdout).expect("non-utf8 cmakedef output");
    let mut map = BTreeMap::new();
    for line in stdout.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            map.insert(k.to_string(), Some(v.to_string()));
        } else {
            map.insert(line.to_string(), None);
        }
    }
    map
}

/// The EDG sources are ordinary C++14 with GCC-style flags in EDG's own
/// build. Map the switches that select the same configuration onto their
/// MSVC spellings; `/bigobj` is required by `sys_predef.c`, whose nibble
/// tables alone exceed MSVC's default section count.
fn configure(build: &mut cc::Build, msvc: bool) -> &mut cc::Build {
    build.cpp(true).std("c++14").opt_level(2).debug(false).warnings(false);
    // `lang_feat.h` derives `GNU_X86_ASM_EXTENSIONS_ALLOWED` from the *host*
    // compiler's `__x86_64` macro, which MSVC spells `_M_X64`. Without it the
    // front end rejects gcc's x86 asm constraint letters (`"c"`, `"a"`, ...)
    // that mingw-w64 headers use, so a gcc host and an MSVC host would parse
    // the same headers differently. Pin it to what a gcc host gets.
    if matches!(env::var("CARGO_CFG_TARGET_ARCH").as_deref(), Ok("x86_64") | Ok("x86")) {
        build.define("GNU_X86_ASM_EXTENSIONS_ALLOWED", "1");
    }
    if msvc {
        // EDG's sources are `.c` files holding C++ (`-x c++` upstream); cl
        // would otherwise compile them as C. `/TP` is a translation-unit-wide
        // switch, which is exactly what every TU needs here.
        build.flag("/TP").flag("/GR-").flag("/EHs-c-").flag("/bigobj");
    } else {
        build.flag("-fno-exceptions").flag("-fno-rtti").flag("-fno-unwind-tables");
        if cfg!(windows) {
            // EDG's EDG_WIN32 branch assumes MSVC and never includes
            // <math.h>; mingw-w64 needs it for the host float helpers.
            build.flag("-include").flag("math.h");
        }
    }
    build
}

/// The cmake define set is also written to `cmake_defines.h`, which EDG's
/// `defines.h` includes under `#ifndef` guards. Passing the ~1300 of them on
/// the command line is convenient for GNU-style tools, but a Windows host
/// caps the command line at 32k characters (MSVC and mingw alike), so there
/// the header alone supplies them (and any explicit `-D` still wins over it).
/// Defines that must reach the compiler command line even when the rest come
/// from the generated header: cargo's `cc` fingerprint only tracks the command
/// line, so a change confined to the header would leave stale objects behind.
/// These three steer the win64 target configuration (see the override below).
const CMDLINE_DEFINES: &[&str] = &[
    "TARG_MICROSOFT_BIT_FIELD_ALLOCATION_win64",
    "TARG_UNNAMED_BIT_FIELD_AFFECTS_STRUCT_ALIGNMENT_win64",
    "TARG_ZERO_WIDTH_BIT_FIELD_ALIGNMENT_win64",
];

fn apply_definitions(build: &mut cc::Build, defs: &BTreeMap<String, Option<String>>, use_header: bool) {
    for (k, v) in defs {
        if !use_header || CMDLINE_DEFINES.contains(&k.as_str()) {
            build.define(k, Some(v.as_deref().unwrap_or("1")));
        }
    }
}

fn main() {
    // Nothing links the front end without `cxx`: skip the heavy steps
    // (EDG's 70+ TUs, the runtime cmake build) instead of compiling them
    // into a build tree no one uses. Enabling the feature changes this
    // script's fingerprint, so the real build still happens on demand.
    if env::var_os("CARGO_FEATURE_CXX").is_none() {
        println!("cargo:rerun-if-changed=build.rs");
        return;
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    // Workspace layout: glcc/crates/edg-sys -> glcc/ holds `edg/`.
    let workspace_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("edg-sys must live in crates/ at the glcc root")
        .to_path_buf();
    let compiler_src = workspace_root.join("edg/src");
    let macro_root = workspace_root.join("edg/cmake/macro-conf");
    let bridge_dir = manifest_dir.join("bridge");

    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=bridge/edg.cpp");
    println!("cargo:rerun-if-changed=bridge/mir_gen_be.cpp");
    println!("cargo:rerun-if-changed={}", compiler_src.display());
    println!("cargo:rerun-if-changed={}", macro_root.display());
    println!("cargo:rerun-if-changed={}", workspace_root.join("edg/util/mk_errinfo.c").display());

    // The host C++ compiler decides the defines: EDG's source is compiled
    // by it, so its dialect features (128-bit floats, C++/CLI metadata
    // headers) must match what the macro configuration claims.
    let msvc = {
        let mut probe = cc::Build::new();
        probe.cpp(true);
        probe.get_compiler().is_like_msvc()
    };
    let windows_host = cfg!(windows);
    let windows_target = env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows");
    // A Windows-hosted compiler cannot take EDG's ~1300 defines on the
    // command line (32k character limit), so they come from the generated
    // header instead. The same applies to a mingw-hosted build.
    let use_header = msvc || windows_host;
    // A stage2 build links the front end that a previous glcpp compiled
    // (tools/stage2.bash) instead of compiling edg/src with the host C++
    // compiler. The archive holds the front end and the C-generating back
    // end. `GLCPP_EDG_STAGE2_BRIDGE_DIR` additionally supplies the bridge
    // archive that the same glcpp compiled; without it the bridge is
    // compiled here by the host compiler.
    let stage2_dir = env::var_os("GLCPP_EDG_STAGE2_DIR").map(PathBuf::from);
    let stage2_bridge_dir = env::var_os("GLCPP_EDG_STAGE2_BRIDGE_DIR").map(PathBuf::from);
    if let Some(dir) = &stage2_dir {
        println!("cargo:rerun-if-env-changed=GLCPP_EDG_STAGE2_DIR");
        println!("cargo:rerun-if-changed={}", dir.join("libglcc_edg_stage2.a").display());
        assert!(
            !msvc,
            "GLCPP_EDG_STAGE2_DIR={} needs a mingw target: glcpp compiles the stage2 objects with the Itanium C++ ABI",
            dir.display()
        );
    }
    if let Some(dir) = &stage2_bridge_dir {
        let archive = dir.join("libglcc_edg_bridge_stage2.a");
        println!("cargo:rerun-if-env-changed=GLCPP_EDG_STAGE2_BRIDGE_DIR");
        println!("cargo:rerun-if-changed={}", archive.display());
        assert!(
            archive.exists(),
            "missing stage2 bridge archive {} (build it with tools/stage2.bash link)",
            archive.display()
        );
        assert!(
            stage2_dir.is_some(),
            "GLCPP_EDG_STAGE2_BRIDGE_DIR needs GLCPP_EDG_STAGE2_DIR: the stage2 bridge is linked with the stage2 front end"
        );
        assert!(
            !msvc,
            "GLCPP_EDG_STAGE2_BRIDGE_DIR={} needs a mingw target: glcpp compiles the bridge with the Itanium C++ ABI",
            dir.display()
        );
    }
    let python = Python::find();

    // ---- 1. Macro defines -------------------------------------------------
    let tool = workspace_root.join("edg/dev_tools/bin/edg-cmakedef");
    let mut defs = BTreeMap::<String, Option<String>>::new();
    defs.extend(cmakedef_values(&python, &macro_root, &tool, "linux-gcc/base.cmakedef"));
    defs.extend(cmakedef_values(&python, &macro_root, &tool, "linux-gcc/cpfe.cmakedef"));

    // libquadmath only ships with gcc on x86. Everywhere else turn it off
    // and emulate the float128 conversions instead (APPROXIMATE_QUADMATH;
    // a_host_fp_value is `_Float128` there per targ_def.h, which gcc
    // supports on aarch64). defines_linux.h would auto-enable the
    // emulation, but only under CONFIG_FOR_GPP_HEADER_COMPATIBILITY,
    // which defines.h forces to 0 in the cmake build -- hence explicit.
    // Long double is x87 80-bit extended only on x86; on aarch64 (and
    // riscv64) it is IEEE binary128, and the x87 configuration miscompiles
    // every long double value.
    if !matches!(env::var("CARGO_CFG_TARGET_ARCH").as_deref(), Ok("x86_64") | Ok("x86")) {
        defs.insert("USE_QUADMATH_LIBRARY".to_string(), Some("0".to_string()));
        defs.insert("APPROXIMATE_QUADMATH".to_string(), Some("1".to_string()));
        defs.insert("FP_LONG_DOUBLE_IS_80BIT_EXTENDED".to_string(), Some("0".to_string()));
        defs.insert("FP_LONG_DOUBLE_IS_BINARY128".to_string(), Some("1".to_string()));
        // The linux-gcc cmakedef chain bakes x86-64 values into the
        // UNSUFFIXED TARG_ defaults, which beat defines_linux.h's
        // per-arch auto-detection (#ifndef guards). On aarch64 the setjmp
        // buffer EDG's EH lowering allocates must match glibc's 312-byte
        // jmp_buf -- 25 x86-64 elements overflow it and corrupt the
        // stack. (wchar_t is also unsigned here unlike the baked-in
        // ik_int; fixing that needs a patched $EDG_BASE predefined-macro
        // file, since __WCHAR_TYPE__ comes from there, so it is left
        // divergent from native g++ for now.)
        if env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("aarch64") {
            defs.insert("TARG_JMP_BUF_NUM_ELEMENTS".to_string(), Some("39".to_string()));
            defs.insert("TARG_JMP_BUF_ELEMENT_INT_KIND".to_string(), Some("((an_integer_kind)ik_long_long)".to_string()));
            // EDG's linux_aarch64 target configuration claims a 64-bit
            // long-double mantissa (the x87 shape). AAPCS64 long double
            // is IEEE binary128, so conversions of negated literals went
            // through the x87 path and kept only the low 10 bytes.
            defs.insert("TARG_LDBL_MANT_DIG_linux_aarch64".to_string(), Some("113".to_string()));
        }
    }

    // MSVC is the odd host compiler: no __float128, no libquadmath, no
    // C++/CLI metadata headers, and `long double` is a 64-bit double. The
    // linux-gcc chain assumes gcc in all four respects, so re-point exactly
    // those knobs. (The win64 target -- what glcpp builds on Windows --
    // also uses a 64-bit long double, so a double host value is exact.)
    if msvc {
        defs.insert("USE_FLOAT128_FOR_HOST_FP_VALUE".to_string(), Some("0".to_string()));
        defs.insert("USE_QUADMATH_LIBRARY".to_string(), Some("0".to_string()));
        defs.insert("APPROXIMATE_QUADMATH".to_string(), Some("0".to_string()));
        // Without a 128-bit host float __float128 cannot be represented, so
        // the target type has to stay switched off.
        defs.insert("FLOAT128_ENABLING_POSSIBLE".to_string(), Some("0".to_string()));
        // EDG's documented flag for hosts whose long double has the same
        // size as double (it names the Microsoft compiler): fixed-point
        // folding beyond 53 mantissa bits becomes inexact.
        defs.insert("ALLOW_HOST_FP_TOO_SMALL_FOR_LARGEST_FIXED_POINT_TYPE".to_string(), Some("1".to_string()));
        // C++/CLI needs <metahost.h>, EDG's ms_metadata tables, and the
        // MSIL reading/lowering paths that this build does not enable.
        for k in CPPCLI_DEFINES {
            defs.insert((*k).to_string(), Some("0".to_string()));
        }
    }
    if windows_target && !msvc {
        // mingw-w64 has no C++/CLI metadata headers either, and EDG's
        // native multibyte path is written against the MSVC CRT.
        for k in CPPCLI_DEFINES {
            defs.insert((*k).to_string(), Some("0".to_string()));
        }
        defs.insert("NATIVE_MULTIBYTE_CHARS_SUPPORTED_WITH_UNICODE".to_string(), Some("0".to_string()));
    }

    // EDG's win64 target configuration carries the 32-bit Microsoft
    // bit-field rules, but x64 (MSVC 19 and mingw's g++ agree) packs a run
    // into a type-sized container that is padded out before the next
    // member, lets unnamed widths affect the aggregate's alignment, and
    // gives `:0` the declared type's alignment. The win32 configuration
    // already has those values, and matching it also makes layouts of
    // EDG's own IL structs agree between a glcpp-compiled front end and a
    // host-compiled bridge (the stage2 bootstrap depends on that).
    defs.insert("TARG_MICROSOFT_BIT_FIELD_ALLOCATION_win64".to_string(), Some("1".to_string()));
    defs.insert("TARG_UNNAMED_BIT_FIELD_AFFECTS_STRUCT_ALIGNMENT_win64".to_string(), Some("1".to_string()));
    defs.insert("TARG_ZERO_WIDTH_BIT_FIELD_ALIGNMENT_win64".to_string(), Some("(-1)".to_string()));

    //In-process front end: EDG_MAIN returns the status and cleans up IL
    //instead of calling exit(). The C-gen back end, IL lowering, and
    //fixed-point/ifunc lowering defaults from the import chain stay as-is.
    defs.insert("MAKE_FRONT_END_CALLABLE".to_string(), Some("1".to_string()));

    //The `linux-gcc` flavor above imports EDG's debug configuration, which
    //enables EXPENSIVE_CHECKING: cpfe re-validates scope members and pragma
    //lists on nearly every scope pop (~75% of its run time on large C++ TUs
    //like mrustc's codegen_mmir.cpp). The checks are validation-only and do
    //not affect the generated C, so match EDG's release configuration here.
    defs.insert("EXPENSIVE_CHECKING".to_string(), Some("0".to_string()));

    //The MIR back end implements Itanium zero-cost EH itself: keep the
    //structured try/throw IL (no setjmp lowering, no cleanup tables) and
    //walk the preserved object-lifetime information for cleanups. The
    //C-generating back end cannot handle that form, so it re-enables the
    //portable lowering below via its own -D (see cgen_build).
    defs.insert("DO_FULL_PORTABLE_EH_LOWERING".to_string(), Some("FALSE".to_string()));
    //EDG's minimal inliner requires the portable setjmp EH lowering
    //(`inline.c` has a #error otherwise) and the MIR back end does its
    //own inlining on MIR, so turn the front-end inliner off for the
    //zero-cost IL. The C-generating back end keeps it (see cgen_build).
    defs.insert("MINIMAL_INLINING".to_string(), Some("0".to_string()));

    // ---- 2a. cmake_defines.h ----------------------------------------------
    let mut cmake_defines = String::from("// Generated by edg-sys build.rs; do not edit.\n#pragma once\n");
    for (k, v) in &defs {
        cmake_defines.push_str(&format!("#ifndef {k}\n"));
        match v {
            Some(val) => cmake_defines.push_str(&format!("#define {k} {val}\n")),
            None => cmake_defines.push_str(&format!("#define {k} 1\n")),
        }
        cmake_defines.push_str(&format!("#endif /* {k} */\n"));
    }
    write_if_changed(&out_dir.join("cmake_defines.h"), cmake_defines.as_bytes());

    // ---- 2b. err_codes.h / err_data.h via mk_errinfo ------------------------
    let err_inputs = [
        compiler_src.join("error_msg.txt"),
        compiler_src.join("error_tag.txt"),
        workspace_root.join("edg/util/mk_errinfo.c"),
    ];
    let err_outputs = [out_dir.join("err_codes.h"), out_dir.join("err_data.h")];
    let regen_needed = err_outputs.iter().any(|o| !o.exists()) || {
        let newest_input = err_inputs.iter().filter_map(|p| mtime(p)).max();
        let oldest_output = err_outputs.iter().filter_map(|p| mtime(p)).min();
        match (newest_input, oldest_output) {
            (Some(i), Some(o)) => i > o,
            _ => true,
        }
    };
    if regen_needed {
        let mk_errinfo = build_mk_errinfo(&out_dir, &compiler_src, msvc, &defs);
        let tmp_codes = out_dir.join("err_codes.h.tmp");
        let tmp_data = out_dir.join("err_data.h.tmp");
        run(Command::new(&mk_errinfo)
            .arg(compiler_src.join("error_msg.txt"))
            .arg(compiler_src.join("error_tag.txt"))
            .arg(&tmp_codes)
            .arg(&tmp_data));
        for (tmp, dst) in [(&tmp_codes, &err_outputs[0]), (&tmp_data, &err_outputs[1])] {
            let content = fs::read(tmp).unwrap();
            write_if_changed(dst, &content);
            let _ = fs::remove_file(tmp);
        }
    }

    // ---- 3. Compile EDG front end into libedg.a ------------------------------
    let core: &[&str] = &[
        "attribute.c",
        "cfe.c",
        "class_decl.c",
        "cmd_line.c",
        "const_ints.c",
        "cp_gen_be.c",
        "debug.c",
        "decl_inits.c",
        "decl_spec.c",
        "declarator.c",
        "decls.c",
        "def_arg.c",
        "disambig.c",
        "error.c",
        "expr.c",
        "exprutil.c",
        "extasm.c",
        "fe_init.c",
        "fe_wrapup.c",
        "fixed_pt.c",
        "float_pt.c",
        "floating.c",
        "folding.c",
        "func_def.c",
        "host_envir.c",
        "ifc_modules.c",
        "il.c",
        "il_alloc.c",
        "il_display.c",
        "il_read.c",
        "il_to_str.c",
        "il_walk.c",
        "il_write.c",
        "inline.c",
        "interpret.c",
        "layout.c",
        "lexical.c",
        "literals.c",
        "lookup.c",
        "lower_c99.c",
        "lower_eh.c",
        "lower_il.c",
        "lower_init.c",
        "lower_name.c",
        "macro.c",
        "mem_manage.c",
        "modules.c",
        "ms_attrib.c",
        "overload.c",
        "pch.c",
        "pragma.c",
        "preproc.c",
        "scope_stk.c",
        "src_seq.c",
        "statements.c",
        "symbol_ref.c",
        "symbol_tbl.c",
        "sys_predef.c",
        "target.c",
        "templates.c",
        "trans_copy.c",
        "trans_corresp.c",
        "trans_unit.c",
        "types.c",
    ];
    let optional: &[&str] = &[
        "cfe_daemon.c",
        "ifc_map_functions.c",
        "ifc_map_functions_acc.c",
        "ifc_map_functions_dbg.c",
        "ifc_map_functions_mut.c",
        "ifc_map_functions_val.c",
        "ifc_modules_read.c",
        "ifc_modules_templ.c",
        "ifc_modules_write.c",
        "unicode_name_fsm.c",
    ];

    // EDG itself runs at -O2 without debuginfo regardless of the cargo
    // profile: it is third-party code (nobody debugs EDG internals through
    // our build), it runs on every glcpp invocation, and `-g` on 70+ TUs is
    // what ballooned the binary (~190MB, almost all `.debug_*` sections).
    if stage2_dir.is_none() {
        let mut build = cc::Build::new();
        configure(&mut build, msvc);
        apply_definitions(&mut build, &defs, use_header);
        build.include(&compiler_src).include(&out_dir).define("USE_CMAKE_DEFINES", None);
        for f in core {
            let p = compiler_src.join(f);
            assert!(p.exists(), "missing EDG source: {}", p.display());
            build.file(p);
        }
        for f in optional {
            let p = compiler_src.join(f);
            if p.exists() {
                build.file(p);
            }
        }
        build.file(bridge_dir.join("edg.cpp"));
        build.file(bridge_dir.join("mir_gen_be.cpp"));
        build.compile("edg_frontend");

        // The legacy C-generating back end compiles separately with its
        // `back_end` symbol renamed, so both back ends can link into one
        // binary and a dispatcher (in mir_gen_be.cpp) picks between them
        // at run time via GLCPP_EDG_BACKEND. It still builds, but the IL
        // lowering it shares with the MIR path now runs in zero-cost EH
        // mode, which c_gen_be does not accept; the cgen path is therefore
        // not functional until a second portable-mode front end exists.
        let mut cgen_build = cc::Build::new();
        configure(&mut cgen_build, msvc);
        cgen_build
            .include(&compiler_src)
            .include(&out_dir)
            .define("USE_CMAKE_DEFINES", None)
            .define("back_end", Some("c_gen_be_back_end"));
        if !use_header {
            for (k, v) in &defs {
                // The C-generating back end requires the portable setjmp
                // lowering (`c_gen_be.c` has a #error otherwise) and its
                // own inliner; override the MIR-side flips.
                if k == "DO_FULL_PORTABLE_EH_LOWERING" || k == "MINIMAL_INLINING" {
                    continue;
                }
                cgen_build.define(k, Some(v.as_deref().unwrap_or("1")));
            }
        }
        cgen_build.define("DO_FULL_PORTABLE_EH_LOWERING", Some("TRUE"));
        cgen_build.define("MINIMAL_INLINING", Some("TRUE"));
        cgen_build.file(compiler_src.join("c_gen_be.c"));
        cgen_build.compile("edg_c_gen_be");
    } else {
        // The stage2 archive supplies EDG itself. The bridge comes from the
        // second stage2 archive when `GLCPP_EDG_STAGE2_BRIDGE_DIR` is set;
        // otherwise the host C++ compiler builds it here so the C ABI the
        // Rust driver calls into is the one this target expects.
        if stage2_bridge_dir.is_none() {
            let mut bridge = cc::Build::new();
            configure(&mut bridge, msvc);
            apply_definitions(&mut bridge, &defs, use_header);
            bridge.include(&compiler_src).include(&out_dir).define("USE_CMAKE_DEFINES", None);
            bridge.file(bridge_dir.join("edg.cpp"));
            bridge.file(bridge_dir.join("mir_gen_be.cpp"));
            bridge.compile("edg_bridge");
        }
    }

    // ---- 4. EDG C++ runtime (libC.a) --------------------------------------
    // Exception handling, RTTI, `new`/`delete`, and friends live here
    // (`edg/lib_src`). The archive is staged into OUT_DIR and its path
    // published as `cargo:libc_dir` metadata for glcpp's build script
    // (which bakes it into the driver); `rustc-link-search` propagates
    // to every downstream link automatically.
    let lib_src = workspace_root.join("edg/lib_src");
    println!("cargo:rerun-if-changed={}", lib_src.display());
    let x86_linux = env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") && matches!(env::var("CARGO_CFG_TARGET_ARCH").as_deref(), Ok("x86_64") | Ok("x86"));
    if x86_linux {
        // cpfe self-hosts its runtime (EDG compiles lib_src with itself),
        // so drive EDG's cmake target: configure once with the same preset
        // the checkout documents, then build only the host runtime.
        let edg_build = workspace_root.join("edg/build/gcc");
        println!("cargo:rerun-if-env-changed=EDG_GCC_VER_SCRAPE");
        println!("cargo:rerun-if-env-changed=GLCPP_HOST_CC");
        let gcc_version = env::var("EDG_GCC_VER_SCRAPE").ok().or_else(host_gcc_scrape_version);
        if !edg_build.join("CMakeCache.txt").exists() {
            // EDG_BASE explicitly: EDG's host-defaults detection only knows
            // x86_64/amd64 Linux hosts, but the base itself (edg_eccp_config
            // plus per-target include/lib trees) is arch-independent.
            let edg_base = workspace_root.join("edg/bases/docker/dev-env/gcc");
            let mut configure = Command::new("cmake");
            configure
                .arg("--preset")
                .arg("linux-gcc-debug")
                .arg(format!("-DEDG_BASE={}", edg_base.display()))
                .current_dir(workspace_root.join("edg"));
            if let Some(v) = &gcc_version {
                configure.env("EDG_GCC_VER_SCRAPE", v);
            }
            run(&mut configure);
        }
        let built = edg_build.join("lib_linux_x86_64/libC.a");
        let staged = out_dir.join("libC.a");
        let newest_input = newest_mtime(&lib_src);
        let staged_fresh = staged.exists() && mtime(&staged).is_some_and(|o| newest_input.is_none_or(|i| o >= i)) && built.exists();
        if !staged_fresh {
            let jobs = std::thread::available_parallelism().map(|n| n.get().to_string()).unwrap_or_else(|_| "4".to_string());
            let mut build = Command::new("cmake");
            build.arg("--build").arg(&edg_build).arg("--target").arg("edg-cpp-rt-linux_x86_64").arg("-j").arg(jobs);
            if let Some(v) = &gcc_version {
                build.env("EDG_GCC_VER_SCRAPE", v);
            }
            run(&mut build);
            fs::copy(&built, &staged).unwrap_or_else(|e| panic!("copy {} -> {}: {e}", built.display(), staged.display()));
        }
        println!("cargo:libc_dir={}", out_dir.display());
    } else if windows_target {
        // EDG's runtime is Itanium-ABI C++ built against EDG's own headers
        // and only the driver's Linux C++ link line appends it. On Windows
        // compiled C++ programs use the MSVC runtime (MSVC host) or
        // libstdc++/libsupc++ (mingw), which implement the same ABI.
    } else {
        // Outside x86 Linux, cpfe's own runtime build emits generated C with
        // the GNU `__float80`/`__float128` keywords (gcc has those only on
        // x86), so compile the same lib_src sources with the host C++
        // compiler instead. lib_src is ordinary C++ -- the pieces that
        // clash with the libstdc++ headers glcpp links anyway (placement
        // new/delete, std::exception/-bad_alloc/-type_info) are skipped;
        // c99_complex.c needs the complex f80/f128 helpers those keywords
        // buy and is skipped for the same reason.
        build_runtime_with_host_cc(&out_dir, &lib_src, &workspace_root, msvc);
        println!("cargo:libc_dir={}", out_dir.display());
    }

    // The bridge archive goes before the front end archive: the driver
    // references the bridge's C entry points, and the bridge references
    // EDG, so a single-pass static link resolves them in that order.
    if let Some(dir) = &stage2_bridge_dir {
        println!("cargo:rustc-link-search=native={}", dir.display());
        println!("cargo:rustc-link-lib=static=glcc_edg_bridge_stage2");
    }
    if let Some(dir) = &stage2_dir {
        // The archive holds EDG's front end and the C-generating back end,
        // compiled by an earlier glcpp.
        println!("cargo:rustc-link-search=native={}", dir.display());
        println!("cargo:rustc-link-lib=static=glcc_edg_stage2");
    } else {
        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-lib=static=edg_frontend");
        println!("cargo:rustc-link-lib=static=edg_c_gen_be");
    }
    // The C++ bridge (std::string/std::vector) needs the host C++ runtime;
    // on MSVC that is `msvcprt`, the dynamic CRT flavour cargo's own objects
    // are compiled against. A stage2 archive built by glcpp targets mingw
    // and uses its libstdc++ even when the driver itself is MSVC.
    println!("cargo:rustc-link-lib={}", if msvc { "msvcprt" } else { "stdc++" });
}

/// Compile `edg/util/mk_errinfo.c` into a host executable. `cc` has no
/// "build me a program" entry point, so compile the one TU to an object and
/// link it with the same compiler it selected.
fn build_mk_errinfo(out_dir: &Path, compiler_src: &Path, msvc: bool, defs: &BTreeMap<String, Option<String>>) -> PathBuf {
    let mut build = cc::Build::new();
    configure(&mut build, msvc);
    apply_definitions(&mut build, defs, msvc || cfg!(windows));
    build.include(compiler_src).include(out_dir).define("USE_CMAKE_DEFINES", None);
    build.file(compiler_src.parent().unwrap().join("util/mk_errinfo.c"));
    let objects = build.compile_intermediates();

    let bin_dir = out_dir.join("bin");
    fs::create_dir_all(&bin_dir).unwrap();
    let exe = bin_dir.join(if msvc { "mk_errinfo.exe" } else { "mk_errinfo" });

    // Link with a bare compiler invocation: the compile flags (notably `/TP`,
    // which would make cl read the object as C++ source) do not belong here.
    let mut linker = cc::Build::new();
    linker.cpp(true);
    let mut cmd = linker.get_compiler().to_command();
    for object in &objects {
        cmd.arg(object);
    }
    if msvc {
        cmd.arg(format!("/Fe:{}", exe.display()));
    } else {
        cmd.arg("-o").arg(&exe);
    }
    run(&mut cmd);
    exe
}

/// Compile `edg/lib_src` with the host C++ compiler into `libC.a`.
/// The `-D` set mirrors what cpfe predefines for a `--building_runtime`
/// compile (captured via `cpfe --list_macros` against the cmake_defines
/// this script generates); keep in sync with the EDG checkout.
fn build_runtime_with_host_cc(out_dir: &Path, lib_src: &Path, workspace_root: &Path, msvc: bool) {
    const SOURCES: &[&str] = &[
        "array_del",
        "array_del_aligned",
        "array_new",
        "array_new_aligned",
        "array_nodel",
        "array_nodel_aligned",
        "array_nonew",
        "array_nonew_aligned",
        "del_virt",
        "delete",
        "delete_aligned",
        "delnothrow",
        "delnothrow_aligned",
        "dtor_list",
        "edg_exit",
        "eh_util",
        "error",
        "exit",
        "guard",
        "main",
        "memzero",
        "munch_ctors",
        "munch_dtors",
        "new",
        "new_aligned",
        "newhandler",
        "newnothrow",
        "newnothrow_aligned",
        "pure_virt",
        "rtti",
        "set_new",
        "sized_array_del",
        "sized_array_del_aligned",
        "sized_del",
        "sized_del_aligned",
        "static_init",
        "stdexcept",
        "thread_dtor",
        "throw",
        "vars",
        "vec_cctor",
        "vec_newdel",
        "vla_alloc",
    ];
    const PREDEFINES: &[(&str, &str)] = &[
        ("__EDG_RUNTIME_USES_NAMESPACES", "1"),
        ("__EDG_IA64_ABI", "1"),
        ("__EDG_IA64_ABI_VARIANT_CTORS_AND_DTORS_RETURN_THIS", "1"),
        ("__EDG_IA64_ABI_USE_INT_STATIC_INIT_GUARD", "1"),
        ("__EDG_TYPE_TRAITS_ENABLED", "1"),
        ("__EDG_CONSTEXPR_ENABLED__", "1"),
        ("__EDG__", "1"),
        ("__EDG_VERSION__", "700"),
        ("__EDG_SIZE_TYPE__", "unsigned long"),
        ("__EDG_PTRDIFF_TYPE__", "long"),
        // aarch64 glibc jmp_buf is 312 bytes (see the TARG_ overrides in
        // main()); 25 x86-64 elements would overflow it.
        ("__EDG_JMP_BUF_ELEMENT_TYPE", "long long"),
        ("__EDG_JMP_BUF_NUM_ELEMENTS", "39"),
        ("__EDG_DELTA_TYPE", "long"),
        ("__EDG_IA64_VTABLE_ENTRY_TYPE", "long"),
        ("__EDG_VIRTUAL_FUNCTION_INDEX_TYPE", "short"),
        ("__EDG_VAR_HANDLE_TYPE", "unsigned short"),
        ("__EDG_REGION_NUMBER_TYPE", "unsigned short"),
        ("__EDG_ETS_FLAG_TYPE", "unsigned int"),
        ("__EDG_NULL_EH_REGION_NUMBER", "65535"),
        ("__EDG_LOWER_VARIABLE_LENGTH_ARRAYS", "0"),
        ("__EDG_IA64_ABI_USE_VARIANT_ARRAY_COOKIES", "1"),
        ("__EDG_ABI_COMPATIBILITY_VERSION", "99999"),
        ("__EDG_ABI_CHANGES_FOR_RTTI", "1"),
        ("__EDG_ABI_CHANGES_FOR_ARRAY_NEW_AND_DELETE", "1"),
        ("__EDG_ABI_CHANGES_FOR_PLACEMENT_DELETE", "1"),
        ("__EDG_BSD", "0"),
        ("__EDG_SYSV", "0"),
        ("__EDG_ANSIC", "1"),
        ("__EDG_CPP11_IL_EXTENSIONS_SUPPORTED", "1"),
        ("__EDG_HOST_HAS_FLOAT16_TYPE", "1"),
        ("__EDG_FLOAT80_ENABLING_POSSIBLE", "1"),
        ("__EDG_FLOAT128_ENABLING_POSSIBLE", "1"),
        ("__EDG_INT128_EXTENSIONS_ALLOWED", "1"),
        ("__EDG_BFLOAT16_ENABLING_POSSIBLE", "0"),
    ];
    let mut build = cc::Build::new();
    configure(&mut build, msvc);
    if !msvc {
        build.flag("-fPIC");
    }
    // The runtime implements the Itanium ABI's type_info/typeid and
    // exception entry points itself: `throw.c` and `rtti.c` use `typeid`,
    // and `rtti.c` throws `bad_cast`/`bad_typeid`. Unlike the front end
    // and bridge it must be compiled with RTTI, exceptions, and unwind
    // tables.
    if msvc {
        build.flag("/GR").flag("/EHsc");
    } else {
        build.flag("-frtti").flag("-fexceptions").flag("-funwind-tables");
    }
    build
        .include(lib_src)
        .include(workspace_root.join("edg/include_c++"))
        .include(workspace_root.join("edg/include_c99"))
        .define("CHECKING", Some("1"))
        .define("DEBUG", Some("1"));
    for (k, v) in PREDEFINES {
        build.define(k, Some(*v));
    }
    // eh_util.c defines std::uncaught_exception with a different return
    // type than the libstdc++ header declaration; the libstdc++ one is
    // what glcpp programs see, so compile this file without the copy.
    let scratch = out_dir.join("edg-rt");
    fs::create_dir_all(&scratch).unwrap();
    let eh_util = fs::read_to_string(lib_src.join("eh_util.c")).unwrap();
    let patched = eh_util.replace(
        "__bool uncaught_exception() THROW_NOTHING()\n/*\nReturn TRUE if an exception is in the process of being thrown.\n*/\n{\n  return uncaught_exceptions() > 0;\n}  /* uncaught_exception */",
        "",
    );
    assert_ne!(eh_util, patched, "eh_util.c changed upstream; update the uncaught_exception patch");
    let eh_util_path = scratch.join("eh_util.c");
    write_if_changed(&eh_util_path, patched.as_bytes());
    for s in SOURCES {
        build.file(if *s == "eh_util" { eh_util_path.clone() } else { lib_src.join(format!("{s}.c")) });
    }
    build.compile("C");
}

/// Newest mtime under `dir` (for staleness checks), or `None` if the tree
/// cannot be walked.
fn newest_mtime(dir: &Path) -> Option<std::time::SystemTime> {
    let mut newest = mtime(dir)?;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(entries) = fs::read_dir(&d) else { continue };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if let Some(t) = mtime(&path) {
                if t > newest {
                    newest = t;
                }
            }
        }
    }
    Some(newest)
}
