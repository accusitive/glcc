//! MIR → object, through the shared Cranelift backend adapter.
//!
//! The explorer used to drive `glcc_lower_cl` itself; `glcc_backend` now
//! owns that pipeline (EH, `.init_array`, `__ptr32` relocations, DWARF),
//! so this module only builds [`EmitOptions`] and contains the panic.

use glcc_backend::{CraneliftBackend, EmitOptions, MirBackend};
use glcc_frontend::target::Target as FrontendTarget;

use crate::util::panic_message;

/// Emit a relocatable object for inspection. Never panics: backend
/// panics become the same `codegen error: ...` string as before.
///
/// `pic` is always on (the explorer only inspects objects, it never
/// links them), matching the old hand-rolled pipeline.
pub(crate) fn emit(module: &glcc_mir::Module, target: FrontendTarget, opt: glcc_mir::OptLevel) -> Result<Vec<u8>, String> {
    let options = EmitOptions {
        target: backend_target(target),
        debug: false,
        pic: true,
        opt_level: opt,
        kernel_code_model: false,
    };
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| CraneliftBackend::new().emit(module, &options)));
    match outcome {
        Ok(Ok(emitted)) => Ok(emitted.object),
        Ok(Err(error)) => Err(format!("codegen error: {error}")),
        Err(payload) => Err(format!("codegen error: {}", panic_message(payload.as_ref()))),
    }
}

/// `CraneliftBackend` asks `cranelift_native` for the ISA when the
/// requested target equals the host's. Inside wasm the host triple is
/// wasm32, which has no Cranelift ISA, so push the target off
/// [`FrontendTarget::native`] to take the explicit-triple path instead.
/// The backend reads only `arch`/`os`/`env` for that choice, and Linux
/// ignores `env`, so the emitted object is unchanged.
#[cfg(target_arch = "wasm32")]
fn backend_target(target: FrontendTarget) -> FrontendTarget {
    if target.is_native() {
        FrontendTarget {
            env: glcc_frontend::target::Env::Gnu,
            ..target
        }
    } else {
        target
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn backend_target(target: FrontendTarget) -> FrontendTarget {
    target
}
