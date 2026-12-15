//! Integrated-assembler plumbing: glasm for `-fintegrated-as`, external
//! `as`/link-driver fallbacks, and merging per-TU asm objects.

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};

use glcc_frontend::target::{Arch, Os, Target};

use super::env::{link_driver, link_driver_implies_target, tool_available};
use super::job::Job;
use super::process::{Ctx, Outcome, fail, run_cmd};

/// Assembles GAS-syntax text with the built-in glasm assembler
/// (`-fintegrated-as`) into the object format `target` uses: ELF on
/// Linux, COFF on Windows. Anything else returns an error so the caller
/// can fall back to the external assembler.
pub(crate) fn assemble_in_process(input: &OsStr, output: &Path, target: Target, riscv_soft_float: bool) -> Result<(), String> {
    let arch = integrated_as_arch(target, riscv_soft_float).ok_or_else(|| format!("glasm has no assembler for {}", target.triple()))?;
    let src = std::fs::read_to_string(input).map_err(|e| format!("cannot read '{}': {e}", Path::new(input).display()))?;
    #[cfg(feature = "inline-asm")]
    let assembled = if target.os == Os::Windows || target.os == Os::Xenon {
        glasm::gas::assemble_to_coff(&src, arch)
    } else {
        glasm::gas::assemble_to_elf(&src, arch)
    };
    #[cfg(not(feature = "inline-asm"))]
    let assembled: Result<Vec<u8>, Vec<glasm::AsmError>> = Err(vec![glasm::AsmError {
        line: 0,
        msg: "the integrated assembler is disabled in this build (glcc `inline-asm` feature)".to_string(),
    }]);
    let bytes = assembled.map_err(|errs| errs.iter().map(|e| format!("line {}: {}", e.line, e.msg)).collect::<Vec<_>>().join("\n"))?;
    std::fs::write(output, bytes).map_err(|e| format!("cannot write '{}': {e}", output.display()))
}

/// The glasm architecture for a target, if the integrated assembler
/// supports it. glasm is host-portable (the `object` crate carries
/// per-arch endianness), so this works for cross targets too.
pub(crate) fn integrated_as_arch(target: Target, riscv_soft_float: bool) -> Option<glasm::Arch> {
    match target.arch {
        Arch::X86_64 => Some(glasm::Arch::X86_64),
        Arch::Aarch64 => Some(glasm::Arch::Aarch64),
        Arch::Riscv64 if riscv_soft_float => Some(glasm::Arch::Riscv64Soft),
        Arch::Riscv64 => Some(glasm::Arch::Riscv64),
        Arch::Ppc64 => Some(match target.os {
            Os::Ps3 => glasm::Arch::Ppc64Ps3,
            Os::Xenon => glasm::Arch::Ppc64Xenon,
            _ => glasm::Arch::Ppc64,
        }),
        // glasm assembles machine code; WebAssembly text is a
        // different format entirely (the `wasm` backend emits the
        // binary directly).
        Arch::Wasm32 => None,
    }
}

/// Whether `-fintegrated-as` can serve this job: glasm emits ELF64 for
/// Linux targets and x86-64 COFF for Windows targets.
pub(crate) fn integrated_as_ok(job: &Job) -> bool {
    let format_ok = match job.target.os {
        Os::Linux | Os::Ps3 => true,
        Os::Xenon => job.target.arch == Arch::Ppc64,
        Os::Windows => job.target.arch == Arch::X86_64,
        Os::Wasm => false,
    };
    job.integrated_as && cfg!(feature = "inline-asm") && format_ok && integrated_as_arch(job.target, job.riscv_soft_float).is_some()
}

/// Dedicated assembler for raw `.s` input and glcc's generated asm
/// text: `$GLCC_AS` when set, the host `as` natively, otherwise the
/// target's `<triple>-as` if the cross binutils are installed. `None`
/// falls back to the link driver, which also handles `.S` (whose
/// preprocessing step needs a full driver).
fn assembler_for(job: &Job) -> Option<OsString> {
    if let Some(as_) = std::env::var_os("GLCC_AS")
        && !as_.is_empty()
    {
        return Some(as_);
    }
    if job.target.is_native() {
        return tool_available("as").then(|| OsString::from("as"));
    }
    let cross = format!("{}-as", job.target.triple());
    tool_available(&cross).then(|| OsString::from(cross))
}

/// Assemble one `.s`/`.S`: raw `.s` goes straight to the assembler,
/// `.S` to the link driver, whose preprocessor runs first.
pub(crate) fn assemble_cmd(job: &Job, input: &OsStr, output: &Path) -> (OsString, Vec<OsString>) {
    let preprocessed = Path::new(input).extension().is_some_and(|e| e == "S");
    if !preprocessed && integrated_as_ok(job) {
        // Handled in-process by the caller before reaching here; the
        // fallback keeps the signature honest for diagnostics.
        return (OsString::from("glasm-integrated"), Vec::new());
    }
    if !preprocessed && let Some(prog) = assembler_for(job) {
        let mut args = Vec::new();
        for p in &job.as_args {
            // `-Wa,a,b` arrives comma-joined; the assembler wants
            // the options as separate arguments.
            for flag in p.to_string_lossy().split(',') {
                args.push(OsString::from(flag));
            }
        }
        args.push(OsString::from("-o"));
        args.push(output.as_os_str().to_os_string());
        args.push(input.to_os_string());
        return (prog, args);
    }
    let mut args = vec![OsString::from("-c")];
    if !link_driver_implies_target(&job.target) {
        args.extend(job.target_args());
    }
    if preprocessed {
        args.extend(job.cpp.iter().cloned());
    }
    for p in &job.as_args {
        args.push(OsString::from(format!("-Wa,{}", p.to_string_lossy())));
    }
    args.push(OsString::from("-o"));
    args.push(output.as_os_str().to_os_string());
    args.push(input.to_os_string());
    (link_driver(&job.target), args)
}

/// Write per-TU assembler text as `<stem>.s` in `dir`, assemble it to
/// `<stem>.o` there, and return the object path.
pub(crate) fn assemble_asm_text(ctx: &Ctx, job: &Job, text: &str, stem: &str, dir: &Path) -> Outcome<PathBuf> {
    let s_path = dir.join(format!("{stem}.s"));
    let o_path = dir.join(format!("{stem}.o"));
    if std::env::var_os("GLCC_ASMDBG").is_some() {
        eprintln!("ASMDBG {stem} len={} integrated={}", text.len(), integrated_as_ok(job));
    }
    std::fs::write(&s_path, text).map_err(|e| fail(format!("cannot write '{}': {e}", s_path.display())))?;
    if integrated_as_ok(job) {
        assemble_in_process(s_path.as_os_str(), &o_path, job.target, job.riscv_soft_float).map_err(|e| fail(format!("assembling '{}' failed:\n{e}", s_path.display())))?;
        if let Some(dir) = std::env::var_os("GLCC_ASMOBJ_DUMP") {
            let _ = std::fs::copy(&o_path, std::path::Path::new(&dir).join(format!("{stem}.o")));
        }
        return Ok(o_path);
    }
    let (prog, args) = assemble_cmd(job, s_path.as_os_str(), &o_path);
    let out = run_cmd(ctx, &prog, &args).map_err(|e| fail(format!("cannot run assembler driver: {e}")))?.unwrap();
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        let err = err.trim_end();
        if err.is_empty() {
            return Err(fail(format!("assembling '{}' failed", s_path.display())));
        }
        return Err(fail(format!("assembling '{}' failed:\n{err}", s_path.display())));
    }
    Ok(o_path)
}

/// Make labels this asm text defines but the MIR object references
/// globally visible. glasm elides unreferenced local symbols, so a
/// primary-object reference would otherwise have nothing to bind to
/// (the kernel's `int3_magic` label).
pub(crate) fn globalize_asm_labels(primary: &[u8], text: &str) -> String {
    use object::{Object, ObjectSymbol};
    let Ok(file) = object::File::parse(primary) else { return text.to_string() };
    let undefined: std::collections::HashSet<&str> = file.symbols().filter(|sym| sym.is_undefined()).filter_map(|sym| sym.name().ok()).collect();
    if undefined.is_empty() {
        return text.to_string();
    }
    let mut globals = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        let Some(name) = line.strip_suffix(':') else { continue };
        if !name.is_empty() && undefined.contains(name) && name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '$')) {
            globals.push(name.to_string());
        }
    }
    if globals.is_empty() {
        return text.to_string();
    }
    globals.sort();
    globals.dedup();
    let mut out = String::new();
    for name in globals {
        out.push_str(".globl ");
        out.push_str(&name);
        out.push('\n');
    }
    out.push_str(text);
    out
}

/// Symbols the extra (file-scope asm) object needs that the primary
/// object defines with local binding. Such references cannot cross an
/// `ld -r` boundary until the primary symbol is globalized.
fn asm_missing_local_symbols(primary: &Path, extra: &Path) -> Vec<String> {
    use object::{Object, ObjectSymbol};
    let Ok(primary_data) = std::fs::read(primary) else { return Vec::new() };
    let Ok(extra_data) = std::fs::read(extra) else { return Vec::new() };
    let Ok(primary) = object::File::parse(&*primary_data) else { return Vec::new() };
    let Ok(extra) = object::File::parse(&*extra_data) else { return Vec::new() };
    let locals: std::collections::HashSet<String> = primary
        .symbols()
        .filter(|sym| sym.is_definition() && sym.is_local())
        .filter_map(|sym| sym.name().ok().map(str::to_string))
        .collect();
    let mut out: Vec<String> = extra
        .symbols()
        .filter(|sym| sym.is_undefined())
        .filter_map(|sym| sym.name().ok().map(str::to_string))
        .filter(|name| locals.contains(name))
        .collect();
    out.sort();
    out.dedup();
    out
}

/// Symbols the primary (MIR) object needs that the extra asm defines
/// with local binding (inline asm labels such as `int3_magic`).
fn asm_missing_extra_local_symbols(primary: &Path, extra: &Path) -> Vec<String> {
    use object::{Object, ObjectSymbol};
    let Ok(primary_data) = std::fs::read(primary) else { return Vec::new() };
    let Ok(extra_data) = std::fs::read(extra) else { return Vec::new() };
    let Ok(primary) = object::File::parse(&*primary_data) else { return Vec::new() };
    let Ok(extra) = object::File::parse(&*extra_data) else { return Vec::new() };
    let locals: std::collections::HashSet<String> = extra
        .symbols()
        .filter(|sym| sym.is_definition() && sym.is_local())
        .filter_map(|sym| sym.name().ok().map(str::to_string))
        .collect();
    let mut out: Vec<String> = primary
        .symbols()
        .filter(|sym| sym.is_undefined())
        .filter_map(|sym| sym.name().ok().map(str::to_string))
        .filter(|name| locals.contains(name))
        .collect();
    out.sort();
    out.dedup();
    out
}

fn target_binutils(target: &Target, tool: &str) -> OsString {
    if target.is_native() {
        OsString::from(tool)
    } else {
        OsString::from(format!("{}-{tool}", target.triple()))
    }
}

/// Relocatably merge `extra` into `primary` so `-c` still yields one
/// object file.
pub(crate) fn merge_objects(ctx: &Ctx, job: &Job, primary: &Path, extra: &Path) -> Outcome<()> {
    let name = primary.file_name().unwrap_or_default().to_string_lossy().into_owned();
    let tmp = primary.with_file_name(format!("{name}.glcc-merge-{}", std::process::id()));
    let mut globalized = asm_missing_local_symbols(primary, extra);
    let extra_globalized = asm_missing_extra_local_symbols(primary, extra);
    let global_primary = primary.with_file_name(format!("{name}.glcc-global-{}", std::process::id()));
    let global_extra = extra.with_file_name(format!("{name}.glcc-extra-global-{}", std::process::id()));
    let primary_input = if globalized.is_empty() {
        primary.to_path_buf()
    } else {
        let mut args = Vec::new();
        for sym in &globalized {
            args.push(OsString::from(format!("--globalize-symbol={sym}")));
        }
        args.push(primary.as_os_str().to_os_string());
        args.push(global_primary.as_os_str().to_os_string());
        let out = run_cmd(ctx, &target_binutils(&job.target, "objcopy"), &args)
            .map_err(|e| fail(format!("cannot run objcopy: {e}")))?
            .unwrap();
        if !out.status.success() {
            let _ = std::fs::remove_file(&global_primary);
            let _ = std::fs::remove_file(&global_extra);
            let err = String::from_utf8_lossy(&out.stderr);
            return Err(fail(format!("globalizing asm-referenced symbols failed:\n{}", err.trim_end())));
        }
        global_primary.clone()
    };
    let extra_input = if extra_globalized.is_empty() {
        extra.to_path_buf()
    } else {
        let mut args = Vec::new();
        for sym in &extra_globalized {
            args.push(OsString::from(format!("--globalize-symbol={sym}")));
        }
        args.push(extra.as_os_str().to_os_string());
        args.push(global_extra.as_os_str().to_os_string());
        let out = run_cmd(ctx, &target_binutils(&job.target, "objcopy"), &args)
            .map_err(|e| fail(format!("cannot run objcopy: {e}")))?
            .unwrap();
        if !out.status.success() {
            let _ = std::fs::remove_file(&global_primary);
            let _ = std::fs::remove_file(&global_extra);
            let err = String::from_utf8_lossy(&out.stderr);
            return Err(fail(format!("globalizing extra asm symbols failed:\n{}", err.trim_end())));
        }
        global_extra.clone()
    };
    globalized.extend(extra_globalized);
    let mut args = vec![OsString::from("-r"), OsString::from("-o"), tmp.as_os_str().to_os_string()];
    if !link_driver_implies_target(&job.target) {
        args.extend(job.target_args());
    }
    args.push(primary_input.as_os_str().to_os_string());
    args.push(extra_input.as_os_str().to_os_string());
    let prog = link_driver(&job.target);
    let out = run_cmd(ctx, &prog, &args).map_err(|e| fail(format!("cannot run linker driver: {e}")))?.unwrap();
    if !out.status.success() {
        let _ = std::fs::remove_file(&tmp);
        let _ = std::fs::remove_file(&global_primary);
        let err = String::from_utf8_lossy(&out.stderr);
        let err = err.trim_end();
        if err.is_empty() {
            return Err(fail(format!("relocatable link of '{}' failed", primary.display())));
        }
        return Err(fail(format!("relocatable link of '{}' failed:\n{err}", primary.display())));
    }
    if !globalized.is_empty() {
        let mut localize = Vec::new();
        for name in &globalized {
            localize.push(OsString::from(format!("--localize-symbol={name}")));
        }
        localize.push(tmp.as_os_str().to_os_string());
        let out = run_cmd(ctx, &target_binutils(&job.target, "objcopy"), &localize)
            .map_err(|e| fail(format!("cannot run objcopy: {e}")))?
            .unwrap();
        if !out.status.success() {
            let _ = std::fs::remove_file(&tmp);
            let err = String::from_utf8_lossy(&out.stderr);
            return Err(fail(format!("localizing merged symbols failed:\n{}", err.trim_end())));
        }
    }
    let _ = std::fs::remove_file(&global_primary);
    let _ = std::fs::remove_file(&global_extra);
    let result = std::fs::rename(&tmp, primary).map_err(|e| fail(format!("cannot replace '{}': {e}", primary.display())));
    if result.is_ok()
        && let Some(dir) = std::env::var_os("GLCC_ASMOBJ_DUMP")
    {
        let _ = std::fs::copy(primary, std::path::Path::new(&dir).join("merged.o"));
    }
    result
}
