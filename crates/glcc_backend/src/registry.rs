//! Backend selection by name, decoupled from the driver's flags.

use crate::{MirBackend, Target};

/// The set of backends a tool build offers.
///
/// The driver, tests, and embedders all need the same two operations:
/// resolve `-fbackend=cranelift` to a backend, and pick a sensible
/// default for a target. Keeping that mapping in a value — rather than
/// in a `match` over a driver enum — is what lets a new backend ship
/// without touching the driver: it registers itself, and every caller
/// sees it.
///
/// Registration order is preference order. [`default_for`](Self::default_for)
/// returns the first backend that supports the target, so registering
/// Cranelift before native reproduces the driver's "production backend
/// when available, otherwise native" policy.
#[derive(Default)]
pub struct Registry {
    backends: Vec<&'static dyn MirBackend>,
}

impl Registry {
    /// An empty registry.
    pub const fn new() -> Self {
        Registry { backends: Vec::new() }
    }

    /// A registry with every adapter this crate was built with.
    ///
    /// `cranelift` is registered before `native` (matching the driver's
    /// historical default preference); with only one feature enabled it
    /// contains just that adapter, and with neither it is empty.
    pub fn with_builtins() -> Self {
        let mut registry = Self::new();
        #[cfg(feature = "cranelift")]
        registry.register(&crate::cranelift::CraneliftBackend);
        #[cfg(feature = "native")]
        registry.register(&crate::native::NativeBackend);
        // WebAssembly supports only `wasm32-unknown-unknown`, which
        // no other adapter handles, so its position cannot shadow
        // a machine-code default.
        #[cfg(feature = "wasm")]
        registry.register(&crate::wasm::WasmBackend);
        // Last, so it is never the default for a target another backend
        // already handles.
        #[cfg(feature = "template")]
        registry.register(&crate::template::TemplateBackend);
        registry
    }

    /// Install `backend`. Its [`name`](MirBackend::name) becomes
    /// resolvable by [`find`](Self::find).
    ///
    /// Names are the command-line spelling of a backend, so duplicates
    /// are a programming error and panic.
    pub fn register(&mut self, backend: &'static dyn MirBackend) {
        assert!(self.find(backend.name()).is_none(), "backend '{}' registered twice", backend.name());
        self.backends.push(backend);
    }

    /// The backend named `name`, if installed.
    pub fn find(&self, name: &str) -> Option<&'static dyn MirBackend> {
        self.backends.iter().copied().find(|backend| backend.name() == name)
    }

    /// Installed backends in registration (preference) order.
    pub fn iter(&self) -> impl Iterator<Item = &'static dyn MirBackend> + '_ {
        self.backends.iter().copied()
    }

    /// The preferred backend for `target`: the first registered one that
    /// [`supports`](MirBackend::supports) it.
    ///
    /// `None` means no installed backend can emit for this target; the
    /// driver turns that into a diagnostic listing
    /// [`iter`](Self::iter)'s names.
    pub fn default_for(&self, target: &Target) -> Option<&'static dyn MirBackend> {
        self.iter().find(|backend| backend.supports(target))
    }

    /// Whether no backends are installed.
    pub fn is_empty(&self) -> bool {
        self.backends.is_empty()
    }

    /// Number of installed backends.
    pub fn len(&self) -> usize {
        self.backends.len()
    }
}
