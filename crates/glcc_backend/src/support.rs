//! Predicates and phrasing shared by the in-tree adapters.
//!
//! The adapters are otherwise independent modules; this holds only the
//! checks whose meaning must not drift between a backend's `supports` and
//! its `emit`, and the error wording the driver relies on.

/// Whether `target` is a Linux target (the only OS the native and
/// template adapters emit).
#[cfg(any(feature = "native", feature = "template"))]
pub(crate) fn is_linux(target: &crate::Target) -> bool {
    target.os == glcc_frontend::target::Os::Linux
}

/// Whether any function carries an exception-handling personality and
/// therefore needs unwind edges.
#[cfg(any(feature = "native", feature = "cranelift"))]
pub(crate) fn has_personality(module: &glcc_mir::Module) -> bool {
    module.funcs.iter().any(|func| func.personality.is_some())
}

/// The shared phrasing for a construct a backend does not implement.
/// The driver prefixes `<backend> backend: `, so it starts lowercase.
#[cfg(any(feature = "native", feature = "template"))]
pub(crate) fn unsupported(what: &str) -> crate::BackendError {
    format!("does not support {what} yet")
}
