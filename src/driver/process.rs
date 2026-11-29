//! Subprocess execution, scratch directories, and shared output helpers:
//! the driver's error type, command echoing, temporary files, and the
//! `emit_output`/`emit_stdout` sinks.

use std::ffi::{OsStr, OsString};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use super::job::{Job, SaveTemps};

/// Driver failure: a message for the user, or silence (a frontend
/// diagnostic or the panic hook already said everything).
pub enum Fail {
    Msg(String),
    Quiet,
}

pub(crate) type Outcome<T> = std::result::Result<T, Fail>;

pub(crate) fn fail(msg: impl Into<String>) -> Fail {
    Fail::Msg(msg.into())
}

pub(crate) struct Ctx {
    pub(crate) verbose: bool,
    pub(crate) dry_run: bool,
}

pub(crate) fn quote_arg(arg: &OsStr) -> String {
    let s = arg.to_string_lossy();
    if s.is_empty()
        || s.chars()
            .any(|c| matches!(c, ' ' | '\t' | '"' | '\'' | '\\' | '$' | '`' | '!' | '(' | ')' | '&' | ';' | '<' | '>' | '|' | '*'))
    {
        format!("'{}'", s.replace('\'', "'\\''"))
    } else {
        s.into_owned()
    }
}

pub(crate) fn fmt_cmd(prog: &OsStr, args: &[OsString]) -> String {
    let mut out = quote_arg(prog);
    for a in args {
        out.push(' ');
        out.push_str(&quote_arg(a));
    }
    out
}

/// Run a subcommand, echoing it first under `-v`/`-###`.
/// `Ok(None)` means dry run: printed only.
pub(crate) fn run_cmd(ctx: &Ctx, prog: &OsStr, args: &[OsString]) -> std::io::Result<Option<std::process::Output>> {
    if ctx.verbose || ctx.dry_run {
        eprintln!("+ {}", fmt_cmd(prog, args));
    }
    if ctx.dry_run {
        return Ok(None);
    }
    Command::new(prog).args(args).output().map(Some)
}

/// A private scratch dir for this invocation's temporaries,
/// removed on drop (best effort).
pub(crate) struct TempDir {
    path: PathBuf,
}

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

impl TempDir {
    pub(crate) fn create() -> std::io::Result<TempDir> {
        let base = std::env::temp_dir();
        for _ in 0..100 {
            let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = base.join(format!("glcc-{}-{n}", std::process::id()));
            match std::fs::create_dir(&dir) {
                Ok(()) => return Ok(TempDir { path: dir }),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
        Err(std::io::Error::new(std::io::ErrorKind::AlreadyExists, "cannot create temporary directory"))
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

pub(crate) fn stem_of(path: &OsStr) -> OsString {
    Path::new(path).file_stem().map(|s| s.to_os_string()).unwrap_or_else(|| OsString::from("a"))
}

/// Directory for one input's `-save-temps` files: the working
/// directory, or (under `-save-temps=obj` with `-c`) beside the
/// object file. `None` when temps are off. Same-stem inputs in
/// different directories overwrite each other, like gcc.
pub(crate) fn temps_dir(job: &Job, obj_out: Option<&Path>) -> Option<PathBuf> {
    match job.save_temps {
        SaveTemps::Off => None,
        SaveTemps::Cwd => Some(PathBuf::from(".")),
        SaveTemps::Obj => Some(
            obj_out
                .and_then(|o| o.parent())
                .filter(|p| !p.as_os_str().is_empty())
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from(".")),
        ),
    }
}

/// Write one `-save-temps` file (best effort: an unwritable temp
/// must not fail the build).
pub(crate) fn save_temp_file(dir: &Path, name: &str, bytes: &[u8]) {
    let path = dir.join(name);
    if let Err(e) = std::fs::write(&path, bytes) {
        eprintln!("glcc: warning: cannot write '{}': {e}", path.display());
    }
}

pub(crate) fn emit_output(path: &OsStr, bytes: &[u8]) -> Outcome<()> {
    std::fs::write(path, bytes).map_err(|e| fail(format!("cannot write '{}': {e}", Path::new(path).display())))
}

pub(crate) fn emit_stdout(bytes: &[u8]) -> Outcome<()> {
    std::io::stdout().write_all(bytes).map_err(|e| fail(format!("cannot write to stdout: {e}")))
}

