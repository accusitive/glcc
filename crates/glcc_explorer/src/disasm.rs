//! The server-side assembly path: disassemble emitted object bytes with the
//! host's objdump, falling back to `llvm-objdump` for non-host architectures.
//!
//! The browser page uses `disasm.js` and Capstone's wasm build instead; this
//! module remains for the CLI and as the `/disasm` fallback for object
//! formats the browser parser does not handle.

use std::path::Path;
use std::process::Command;

use crate::util::temp_file;

/// Disassemble object bytes via `objdump`, falling back to
/// `llvm-objdump` (GNU binutils is usually host-target-only, so an
/// aarch64, riscv64, or ppc64 object needs LLVM's multi-target objdump).
/// A missing disassembler becomes the asm panel text instead of an
/// error, so the wasm page still shows MIR and diagnostics.
pub fn disassemble(object: &[u8]) -> String {
    let path = match temp_file("glcc-explorer-obj-", ".o") {
        Ok(p) => p,
        Err(e) => return format!("cannot stage object for disassembly: {e}"),
    };
    if let Err(e) = std::fs::write(&path, object) {
        return format!("cannot write temp object: {e}");
    }
    let attempts: [(&str, &[&str]); 6] = [
        ("objdump", &["-d", "-M", "intel", "--no-show-raw-insn", "-t"]),
        ("llvm-objdump", &["-d", "--no-show-raw-insn", "--x86-asm-syntax=intel", "-t"]),
        ("objdump", &["-d", "--no-show-raw-insn"]),
        ("llvm-objdump", &["-d", "--no-show-raw-insn"]),
        ("objdump", &["-d"]),
        ("llvm-objdump", &["-d"]),
    ];
    let mut failures = String::new();
    let mut result = None;
    for (bin, args) in attempts {
        match run_disassembler(bin, args, &path) {
            Ok(text) => {
                result = Some(text);
                break;
            }
            Err(e) => failures = e,
        }
    }
    let _ = std::fs::remove_file(&path);
    match result {
        Some(text) => text,
        None if failures.is_empty() => "objdump not found; install binutils to see assembly".to_string(),
        None => failures,
    }
}

/// Run one disassembler attempt. `Err` reports the tool's message so
/// the caller can try the next one and surface the last failure.
fn run_disassembler(bin: &str, args: &[&str], path: &Path) -> Result<String, String> {
    let out = match Command::new(bin).args(args).arg(path).output() {
        Ok(out) => out,
        Err(e) => return Err(format!("{bin} failed:\n{e}")),
    };
    let stdout = String::from_utf8_lossy(&out.stdout);
    if out.status.success() && !stdout.contains("can't disassemble") {
        Ok(stdout.into_owned())
    } else {
        let stderr = String::from_utf8_lossy(&out.stderr);
        Err(format!("{bin} failed:\n{}", if stderr.trim().is_empty() { stdout.trim() } else { stderr.trim() }))
    }
}
