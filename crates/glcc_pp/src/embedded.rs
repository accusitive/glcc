//! Embedded minimal headers for filesystem-less consumers (the wasm
//! explorer): declaration-only hosted headers plus glcc's own
//! freestanding set from `include/`, served as a fallback after the
//! real include paths. The native driver never enables them, so
//! shipped compiles keep the host's full headers (e.g. a real
//! `<stdio.h>` with a complete `FILE`).
//!
//! These assume the Linux LP64 ABIs glcc targets (signed `char`,
//! `time_t`/`clock_t` as `long`); widths that vary come from the
//! target-derived predefined macros. Sizes stay small: the set is
//! ~40 KB of text inside the wasm module.

use std::path::{Path, PathBuf};

/// Directory name of the synthetic paths embedded headers resolve
/// to; it appears in linemarkers so diagnostics name the source.
pub(crate) const EMBEDDED_DIR: &str = "__glcc_embedded__";

/// The header text for an exact `#include` name, when embedded.
pub(crate) fn lookup(name: &str) -> Option<&'static str> {
    Some(match name {
        // Hosted declarations written for this set.
        "assert.h" => include_str!("../embedded_headers/assert.h"),
        "complex.h" => include_str!("../embedded_headers/complex.h"),
        "ctype.h" => include_str!("../embedded_headers/ctype.h"),
        "errno.h" => include_str!("../embedded_headers/errno.h"),
        "limits.h" => include_str!("../embedded_headers/limits.h"),
        "math.h" => include_str!("../embedded_headers/math.h"),
        "signal.h" => include_str!("../embedded_headers/signal.h"),
        "stdio.h" => include_str!("../embedded_headers/stdio.h"),
        "stdlib.h" => include_str!("../embedded_headers/stdlib.h"),
        "string.h" => include_str!("../embedded_headers/string.h"),
        "time.h" => include_str!("../embedded_headers/time.h"),
        // glcc's own freestanding set, shared with the staged
        // `~/.local/lib/glcc/include` copy so the two cannot drift.
        "float.h" => include_str!("../../../include/float.h"),
        "iso646.h" => include_str!("../../../include/iso646.h"),
        "stdalign.h" => include_str!("../../../include/stdalign.h"),
        "stdarg.h" => include_str!("../../../include/stdarg.h"),
        "stdbool.h" => include_str!("../../../include/stdbool.h"),
        "stdcountof.h" => include_str!("../../../include/stdcountof.h"),
        "stddef.h" => include_str!("../../../include/stddef.h"),
        "stdint.h" => include_str!("../../../include/stdint.h"),
        "stdnoreturn.h" => include_str!("../../../include/stdnoreturn.h"),
        // tgmath.h dispatches to <math.h>/<complex.h> above.
        "tgmath.h" => include_str!("../../../include/tgmath.h"),
        _ => return None,
    })
}

/// The synthetic path an embedded header resolves to. Built with a
/// literal `/` rather than `Path::join` so linemarkers read the same
/// on Windows (where `join` would substitute `\`).
pub(crate) fn path(name: &str) -> PathBuf {
    PathBuf::from(format!("{EMBEDDED_DIR}/{name}"))
}

/// Whether `path` names an embedded header, and its lookup name.
pub(crate) fn lookup_path(path: &Path) -> Option<&str> {
    if path.parent() == Some(Path::new(EMBEDDED_DIR)) {
        path.file_name().and_then(|n| n.to_str())
    } else {
        None
    }
}

/// Read a file by path, serving embedded headers from the table.
pub(crate) fn read(path: &Path) -> std::io::Result<String> {
    if let Some(name) = lookup_path(path)
        && let Some(text) = lookup(name)
    {
        return Ok(text.to_string());
    }
    std::fs::read_to_string(path)
}

/// [`read`] for `#embed` byte resources.
pub(crate) fn read_bytes(path: &Path) -> std::io::Result<Vec<u8>> {
    if let Some(name) = lookup_path(path)
        && let Some(text) = lookup(name)
    {
        return Ok(text.as_bytes().to_vec());
    }
    std::fs::read(path)
}
