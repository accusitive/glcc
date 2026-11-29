//! Integrated-assembler plumbing: glasm for `-fintegrated-as`, external
//! `as`/link-driver fallbacks, and merging per-TU asm objects.

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};

use glcc_frontend::target::{Arch, Os, Target};

use super::env::{link_driver, link_driver_implies_target, tool_available};
use super::job::Job;
use super::process::{fail, run_cmd, Ctx, Outcome};

/// Assembles GAS-syntax text with the built-in glasm assembler
/// (`-fintegrated-as`). Only native ELF targets are supported;
/// anything else returns an error so the caller can fall back to the
/// external assembler.
pub(crate) fn assemble_in_process(input: &OsStr, output: &Path, arch: glasm::Arch) -> Result<(), String> {
    let src = std::fs::read_to_string(input)
        .map_err(|e| format!("cannot read '{}': {e}", Path::new(input).display()))?;
    let bytes = glasm::gas::assemble_to_elf(&src, arch).map_err(|errs| {
        errs.iter()
            .map(|e| format!("line {}: {}", e.line, e.msg))
            .collect::<Vec<_>>()
            .join("\n")
    })?;
    std::fs::write(output, bytes)
        .map_err(|e| format!("cannot write '{}': {e}", output.display()))
}

/// The glasm architecture for a target, if the integrated assembler
/// supports it. glasm is host-portable (the `object` crate carries
/// per-arch endianness), so this works for cross targets too.
pub(crate) fn integrated_as_arch(target: Target) -> Option<glasm::Arch> {
    match target.arch {
        Arch::X86_64 => Some(glasm::Arch::X86_64),
        Arch::Aarch64 => Some(glasm::Arch::Aarch64),
        _ => None,
    }
}

/// Whether `-fintegrated-as` can serve this job: glasm emits ELF64
/// objects, so Linux targets only.
pub(crate) fn integrated_as_ok(job: &Job) -> bool {
    job.integrated_as && job.target.os == Os::Linux && integrated_as_arch(job.target).is_some()
}

/// Dedicated assembler for raw `.s` input and glcc's generated asm
/// text: `$GLCC_AS` when set, the host `as` natively, otherwise the
/// target's `<triple>-as` if the cross binutils are installed. `None`
/// falls back to the link driver, which also handles `.S` (whose
/// preprocessing step needs a full driver).
fn assembler_for(job: &Job) -> Option<OsString> {
    if let Some(as_) = std::env::var_os("GLCC_AS")
        && !as_.is_empty() {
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
    if !preprocessed
        && let Some(prog) = assembler_for(job) {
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
    std::fs::write(&s_path, text).map_err(|e| fail(format!("cannot write '{}': {e}", s_path.display())))?;
    if integrated_as_ok(job) {
        return assemble_in_process(s_path.as_os_str(), &o_path, integrated_as_arch(job.target).expect("checked by integrated_as_ok"))
            .map_err(|e| fail(format!("assembling '{}' failed:\n{e}", s_path.display())))
            .map(|_| o_path);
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

/// Relocatably merge `extra` into `primary` so `-c` still yields one
/// object file.
pub(crate) fn merge_objects(ctx: &Ctx, job: &Job, primary: &Path, extra: &Path) -> Outcome<()> {
    let name = primary.file_name().unwrap_or_default().to_string_lossy().into_owned();
    let tmp = primary.with_file_name(format!("{name}.glcc-merge-{}", std::process::id()));
    let mut args = vec![OsString::from("-r"), OsString::from("-o"), tmp.as_os_str().to_os_string()];
    if !link_driver_implies_target(&job.target) {
        args.extend(job.target_args());
    }
    args.push(primary.as_os_str().to_os_string());
    args.push(extra.as_os_str().to_os_string());
    let prog = link_driver(&job.target);
    let out = run_cmd(ctx, &prog, &args).map_err(|e| fail(format!("cannot run linker driver: {e}")))?.unwrap();
    if !out.status.success() {
        let _ = std::fs::remove_file(&tmp);
        let err = String::from_utf8_lossy(&out.stderr);
        let err = err.trim_end();
        if err.is_empty() {
            return Err(fail(format!("relocatable link of '{}' failed", primary.display())));
        }
        return Err(fail(format!("relocatable link of '{}' failed:\n{err}", primary.display())));
    }
    std::fs::rename(&tmp, primary).map_err(|e| fail(format!("cannot replace '{}': {e}", primary.display())))
}

