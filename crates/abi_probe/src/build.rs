//! C -> MIR -> backend object through the real pipeline.
//!
//! The frontend and shared MIR lowering are unchanged; the object is
//! produced by `glcc_backend`'s Cranelift adapter, which carries the
//! driver's `.eh_frame`, `.init_array`, Win64 unwind, and `__ptr32`
//! patchups instead of this crate re-implementing them.

use std::path::Path;

use glcc_backend::{CraneliftBackend, EmitOptions, MirBackend, OptLevel, Target};

/// Lower `src` for `target` and write the relocatable object to
/// `object_path`.
pub fn build_module_object(src: &str, target: Target, object_path: &Path) -> Result<(), String> {
    let module = lower_to_mir(src, target)?;
    let errors = glcc_mir::verify::verify_module(&module);
    if !errors.is_empty() {
        return Err(format!("MIR verify errors: {errors:?}"));
    }
    let options = EmitOptions {
        target,
        debug: false,
        pic: true,
        opt_level: OptLevel::None,
        kernel_code_model: false,
        aarch64_soft_float: false,
        riscv_soft_float: false,
        wasm_import_memory: false,
        wasm_import_globals: false,
        wasm_import_table: false,
        wasm_data_base: 0,
        asm_text: String::new(),
    };
    let emitted = CraneliftBackend::new().emit(&module, &options)?;
    if !emitted.asm.is_empty() {
        return Err("backend emitted out-of-line assembly, which the prober does not assemble".to_string());
    }
    std::fs::write(object_path, emitted.object).map_err(|error| format!("write {}: {error}", object_path.display()))
}

fn lower_to_mir(src: &str, target: Target) -> Result<glcc_mir::Module, String> {
    let mut interner = glcc_frontend::lexer::Interner::new();
    let arena = glcc_frontend::bumpalo::Bump::new();
    let mut sema = glcc_frontend::sema::Sema::with_target(target, &arena);
    let tokens = glcc_frontend::lexer::Lexer::new(src, &mut interner).lex_all();
    let mut parser = glcc_frontend::parse::Parser::new(src, tokens, &arena, &mut sema, &mut interner);
    let tu = parser.parse_translation_unit();
    Ok(glcc_lower_mir::lower_translation_unit(&sema, &interner, &tu))
}
