//! Machines, toolchain detection, and process execution.
//!
//! One place owns the mapping from a matrix machine to its frontend
//! target, host/cross toolchain, and emulator, plus the small wrappers
//! that turn a failed spawn into a diagnostic string.

use std::path::{Path, PathBuf};
use std::process::Command;

use glcc_backend::Target;

/// A machine the prober can generate and run code for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Machine {
    X86_64,
    Aarch64,
    Riscv64,
}

impl Machine {
    /// Short name used by `--target=` and case ids.
    pub fn name(self) -> &'static str {
        match self {
            Machine::X86_64 => "x86_64",
            Machine::Aarch64 => "aarch64",
            Machine::Riscv64 => "riscv64",
        }
    }

    /// Frontend/backend target describing this machine's ABI.
    pub fn target(self) -> Target {
        match self {
            Machine::X86_64 => Target::X86_64,
            Machine::Aarch64 => Target::AARCH64,
            Machine::Riscv64 => Target::RISCV64,
        }
    }

    /// Whether this machine is the host: it links with `cc` and runs
    /// without an emulator.
    pub fn is_host(self) -> bool {
        self.target().is_native()
    }

    /// `zig cc` target triple used to link cross-arch harnesses, or
    /// `None` on the host machine (which links with plain `cc`).
    fn zig_triple(self) -> Option<&'static str> {
        if self.is_host() {
            return None;
        }
        match self {
            Machine::X86_64 => Some("x86_64-linux-musl"),
            Machine::Aarch64 => Some("aarch64-linux-musl"),
            Machine::Riscv64 => Some("riscv64-linux-musl"),
        }
    }

    /// qemu-user binary that executes this machine's binaries, or
    /// `None` when they run natively.
    fn emulator(self) -> Option<&'static str> {
        if self.is_host() {
            return None;
        }
        match self {
            Machine::X86_64 => Some("qemu-x86_64"),
            Machine::Aarch64 => Some("qemu-aarch64"),
            Machine::Riscv64 => Some("qemu-riscv64"),
        }
    }
}

/// The first external tool `machine` needs but this host lacks, if any.
///
/// The host machine needs `cc`; cross machines need `zig` to link and
/// the matching `qemu-*` to run. Missing toolchains make a case SKIP
/// rather than fail, so the prober stays usable on minimal hosts.
pub fn missing_tool(machine: Machine) -> Option<&'static str> {
    if machine.is_host() {
        return (!tool_in_path("cc")).then_some("cc");
    }
    if !tool_in_path("zig") {
        return Some("zig");
    }
    machine.emulator().filter(|emulator| !tool_in_path(emulator))
}

fn tool_in_path(name: &str) -> bool {
    let Some(path) = std::env::var_os("PATH") else {
        return false;
    };
    std::env::split_paths(&path).any(|dir| dir.join(name).is_file())
}

/// Link `harness` and `object` into `exe`, using the host `cc` or a
/// `zig cc` cross driver.
pub fn link(harness: &Path, object: &Path, machine: Machine, needs_glccrt: bool, exe: &Path, workdir: &Path) -> Result<(), String> {
    let (program, mut args) = match machine.zig_triple() {
        None => ("cc".to_string(), Vec::new()),
        Some(triple) => ("zig".to_string(), vec!["cc".to_string(), "-target".to_string(), triple.to_string()]),
    };
    args.push(harness.display().to_string());
    args.push(object.display().to_string());
    if needs_glccrt && machine == Machine::X86_64 {
        args.push(glccrt_object(workdir)?.display().to_string());
    }
    args.push("-o".to_string());
    args.push(exe.display().to_string());
    status(&program, &args)
}

/// Run a linked binary natively or under qemu-user and capture stdout.
pub fn execute(exe: &Path, machine: Machine) -> Result<String, String> {
    let exe = exe.display().to_string();
    match machine.emulator() {
        Some(emulator) => capture(emulator, &[exe]),
        None => capture(&exe, &[]),
    }
}

/// Compile the x86-64 variadic trampoline runtime once per run.
fn glccrt_object(workdir: &Path) -> Result<PathBuf, String> {
    let out = workdir.join("glccrt.o");
    if out.exists() {
        return Ok(out);
    }
    let src = ["rt/glccrt.c", "../rt/glccrt.c", "../../rt/glccrt.c"]
        .iter()
        .map(PathBuf::from)
        .find(|path| path.exists())
        .ok_or("rt/glccrt.c not found (run from the workspace or crate root)")?;
    status(
        "cc",
        &[
            "-c".to_string(),
            "-Os".to_string(),
            "-fPIC".to_string(),
            "-ftls-model=initial-exec".to_string(),
            "-fno-asynchronous-unwind-tables".to_string(),
            "-fno-stack-protector".to_string(),
            src.display().to_string(),
            "-o".to_string(),
            out.display().to_string(),
        ],
    )?;
    Ok(out)
}

fn status(program: &str, args: &[String]) -> Result<(), String> {
    let status = Command::new(program).args(args).status().map_err(|error| spawn_error(program, &error))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("{program} exited {status}"))
    }
}

fn capture(program: &str, args: &[String]) -> Result<String, String> {
    let output = Command::new(program).args(args).output().map_err(|error| spawn_error(program, &error))?;
    if !output.status.success() {
        return Err(format!("{program} exited {}", output.status));
    }
    String::from_utf8(output.stdout).map_err(|error| format!("{program} produced non-UTF-8 stdout: {error}"))
}

fn spawn_error(program: &str, error: &std::io::Error) -> String {
    format!("spawn {program}: {error}")
}
