//! MIR → object, through the shared backend adapters.
//!
//! The explorer used to drive `glcc_lower_cl` itself; `glcc_backend` now
//! owns that pipeline (EH, `.init_array`, `__ptr32` relocations, DWARF),
//! so this module only selects an adapter, builds [`EmitOptions`], and
//! contains the panic.

use glcc_backend::{CraneliftBackend, EmitOptions, MirBackend, NativeBackend, WasmBackend};
use glcc_frontend::target::Target as FrontendTarget;

use crate::Backend;
use crate::util::panic_message;

/// Emit a relocatable object for inspection. Never panics: backend
/// panics become the same `codegen error: ...` string as before.
///
/// `pic` is always on (the explorer only inspects objects, it never
/// links them), matching the old hand-rolled pipeline. The native
/// backend ignores it.
pub(crate) fn emit(module: &glcc_mir::Module, backend: Backend, target: FrontendTarget, opt: glcc_mir::OptLevel) -> Result<Vec<u8>, String> {
    let target = match backend {
        Backend::Cranelift => cranelift_target(target),
        Backend::Native | Backend::Wasm => target,
    };
    let options = EmitOptions {
        target,
        debug: false,
        pic: true,
        opt_level: opt,
        kernel_code_model: false,
        riscv_soft_float: false,
        aarch64_soft_float: false,
        wasm_import_memory: false,
        wasm_import_globals: false,
        wasm_import_table: false,
        wasm_data_base: 0,
        asm_text: String::new(),
    };
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_backend(backend, module, &options)));
    match outcome {
        Ok(Ok(object)) => Ok(object),
        Ok(Err(error)) => Err(format!("codegen error: {error}")),
        Err(payload) => Err(format!("codegen error: {}", panic_message(payload.as_ref()))),
    }
}

fn run_backend(backend: Backend, module: &glcc_mir::Module, options: &EmitOptions) -> Result<Vec<u8>, String> {
    let emitted = match backend {
        Backend::Cranelift => CraneliftBackend::new().emit(module, options),
        Backend::Native => NativeBackend::new().emit(module, options),
        Backend::Wasm => WasmBackend::new().emit(module, options),
    };
    emitted.map(|emitted| emitted.object)
}

/// `CraneliftBackend` asks `cranelift_native` for the ISA when the
/// requested target equals the host's. Inside wasm the host triple is
/// wasm32, which has no Cranelift ISA, so push the target off
/// [`FrontendTarget::native`] to take the explicit-triple path instead.
/// The backend reads only `arch`/`os`/`env` for that choice, and Linux
/// ignores `env`, so the emitted object is unchanged.
#[cfg(target_arch = "wasm32")]
fn cranelift_target(target: FrontendTarget) -> FrontendTarget {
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
fn cranelift_target(target: FrontendTarget) -> FrontendTarget {
    target
}
