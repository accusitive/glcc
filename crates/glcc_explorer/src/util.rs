//! Small helpers shared by the pipeline, codegen, and disassembly.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

/// Recover the message from a caught panic payload.
pub(crate) fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else if let Some(s) = payload.downcast_ref::<&str>() {
        s.to_string()
    } else {
        "unknown panic".to_string()
    }
}

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// A unique path in the system temp directory; the file is not created.
pub(crate) fn temp_file(prefix: &str, suffix: &str) -> Result<PathBuf, String> {
    let base = std::env::temp_dir();
    for _ in 0..100 {
        let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let name = format!("{prefix}{}-{}{suffix}", std::process::id(), n);
        let path = base.join(name);
        if !path.exists() {
            return Ok(path);
        }
    }
    Err("cannot pick a temp file name".to_string())
}
