//! Backend selection and object emission.
//!
//! The actual "MIR → object" work lives behind
//! [`glcc_backend::MirBackend`]. This module only keeps the process-wide
//! [`Registry`], resolves `-fbackend=` names against it, and turns a
//! backend error into the driver's diagnostic style. Adding a code
//! generator therefore means implementing the trait and registering the
//! value in [`registry`] — no changes to the compilation pipeline.

use std::sync::OnceLock;

use glcc_backend::{EmitOptions, Emitted, Registry};
use glcc_frontend::target::Target;
use glcc_mir::OptLevel;

/// Which code generator lowers MIR to machine code.
///
/// This is a name, not an enum: any backend in the [`Registry`] can be
/// selected with `-fbackend=<name>`. The two in-tree names are available
/// as constants so code and tests can compare without parsing strings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Backend(&'static str);

#[allow(non_upper_case_globals)] // `Backend::Cranelift`/`Native` are the public spelling
impl Backend {
    /// The Cranelift backend (production; needs the `cranelift` feature).
    pub const Cranelift: Backend = Backend("cranelift");
    /// The in-repo native machine-code backend (default in this build).
    pub const Native: Backend = Backend("native");
    /// The WebAssembly backend (wasm32 target only).
    pub const Wasm: Backend = Backend("wasm");

    /// The backend's `-fbackend=` name.
    pub const fn name(self) -> &'static str {
        self.0
    }

    /// A named backend that is compiled into this build, if any.
    pub fn from_name(name: &str) -> Option<Self> {
        registry().find(name).map(Self::from_dyn)
    }

    fn from_dyn(backend: &'static dyn glcc_backend::MirBackend) -> Self {
        Backend(backend.name())
    }

    /// Whether this build compiled in the backend.
    pub fn is_enabled(self) -> bool {
        registry().find(self.name()).is_some()
    }

    /// Comma-separated list of compiled-in backends, for diagnostics.
    pub fn enabled_names() -> String {
        let names: Vec<&str> = registry().iter().map(|backend| backend.name()).collect();
        if names.is_empty() { "none".to_string() } else { names.join(", ") }
    }
}

/// The backends this driver offers.
///
/// Registration order is preference order: [`Registry::default_for`]
/// picks the first backend that supports the target. A niche backend
/// registers here (one line) after being added as a dependency; the
/// rest of the driver never needs to know its name.
pub(crate) fn registry() -> &'static Registry {
    static REGISTRY: OnceLock<Registry> = OnceLock::new();
    REGISTRY.get_or_init(|| {
        let mut registry = Registry::with_builtins();
        // Register optional / third-party backends here:
        // registry.register(&my_backend::MyBackend);
        let _ = &mut registry;
        registry
    })
}

/// Default code generator for `target`: the first registered backend
/// that supports it (Cranelift when this build has it), else native so
/// the user gets a useful target-gap diagnostic instead of a silent
/// fallback.
pub(crate) fn default_backend(target: &Target) -> Backend {
    registry().default_for(target).map(Backend::from_dyn).unwrap_or(Backend::Native)
}

/// Remedy for native-backend target gaps, depending on what this build has.
fn cranelift_hint() -> &'static str {
    if Backend::Cranelift.is_enabled() {
        "; try -fbackend=cranelift for this target"
    } else {
        "; rebuild with --features cranelift for this target"
    }
}

/// The remedy named when the selected backend refuses the target:
/// the wasm backend's only target is wasm32, so say that instead
/// of suggesting Cranelift.
fn unsupported_hint(backend: Backend) -> String {
    if backend == Backend::Wasm {
        "; use --target=wasm32-unknown-unknown".to_string()
    } else {
        cranelift_hint().to_string()
    }
}

/// Lower a finished MIR module to object bytes through the selected
/// backend. `asm_text` is the translation unit's file-scope assembly.
/// Backends that opt in via `takes_asm_prefix` receive it in
/// `EmitOptions` and own its fate (Cranelift returns it prefixed to
/// `Emitted::asm` for the caller to assemble separately; the native
/// backend merges it into the object itself). For backends that don't
/// opt in, the caller assembles it ahead of their `Emitted::asm`.
///
/// Shared by the C path (frontend-lowered MIR) and the EDG C++ path (MIR
/// parsed from cpfe's emitter output).
pub(crate) fn emit_object(
    mir_module: glcc_mir::Module,
    asm_text: String,
    target: Target,
    debug: bool,
    pic: bool,
    kernel_code_model: bool,
    riscv_soft_float: bool,
    aarch64_soft_float: bool,
    opt_level: OptLevel,
    backend: Backend,
    wasm_import_memory: bool,
    wasm_import_globals: bool,
    wasm_import_table: bool,
    wasm_data_base: u64,
) -> std::result::Result<(Vec<u8>, String), ()> {
    let Some(mir_backend) = registry().find(backend.name()) else {
        eprintln!("glcc: error: the '{}' backend is not enabled in this build", backend.name());
        return Err(());
    };
    if !mir_backend.supports(&target) {
        eprintln!("glcc: error: the {} backend does not yet support this target{}", backend.name(), unsupported_hint(backend));
        return Err(());
    }
    let takes_asm = mir_backend.takes_asm_prefix();
    let options = EmitOptions {
        target,
        debug,
        pic,
        kernel_code_model,
        riscv_soft_float,
        aarch64_soft_float,
        opt_level,
        wasm_import_memory,
        wasm_import_globals,
        wasm_import_table,
        wasm_data_base,
        asm_text: if takes_asm { asm_text.clone() } else { String::new() },
    };
    match mir_backend.emit(&mir_module, &options) {
        Ok(Emitted { object, asm: generated }) => {
            let asm = if takes_asm { generated } else { format!("{asm_text}{generated}") };
            Ok((object, asm))
        }
        Err(error) => {
            eprintln!("glcc: error: {} backend: {error}", backend.name());
            Err(())
        }
    }
}
