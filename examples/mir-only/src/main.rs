//! MIR only: generate a module with the `glcc_mir` builder, verify
//! and optimize it, emit an object through the `glcc_backend` native
//! adapter, and link that object into a runnable program.
//!
//! Usage: mir-only [object-file] [binary]
//! (defaults: `build/main.o`, `build/prog`)
//!
//! The generated `main` returns `40 + 2`, left unfolded for the
//! optimizer to fold: the program's exit status is 42, which the
//! Makefile's `run` target checks.
//!
//! No C frontend is involved at all, and because this package selects
//! `glcc_backend` without the `inline-asm` feature, the native
//! backend is linked without glasm's text assemblers and their
//! generated instruction tables. See `docs/embedding.md`.

use std::path::Path;
use std::process::{Command, ExitCode};

use glcc_backend::{EmitOptions, MirBackend, NativeBackend};
use glcc_mir::{FunctionBuilder, ModuleBuilder, OptLevel, Signature, Ty, optimize};
use glcc_mir::display::dump_module;
use glcc_mir::verify::verify_module;

fn build_module() -> glcc_mir::Module {
    let mut builder = ModuleBuilder::new();
    let (main, entry) = builder.declare("main", Signature::new(vec![], Ty::int(32)));
    {
        let mut func = FunctionBuilder::new(builder.func_mut(main), entry);
        let i32_ty = Ty::int(32);
        // 40 + 2, left unfolded for the optimizer to fold.
        let forty = func.iconst(32, 40);
        let two = func.iconst(32, 2);
        let answer = func.add(i32_ty.clone(), forty, two);
        func.ret(Some(answer));
    }
    builder.finish()
}

fn check(module: &glcc_mir::Module, stage: &str) -> Result<(), String> {
    let errors = verify_module(module);
    if errors.is_empty() {
        Ok(())
    } else {
        Err(format!("MIR verification failed ({stage}):\n{}", errors.join("\n")))
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (object_path, binary_path) = match args.as_slice() {
        [] => ("build/main.o".to_string(), "build/prog".to_string()),
        [object] => (object.clone(), "build/prog".to_string()),
        [object, binary] => (object.clone(), binary.clone()),
        _ => {
            eprintln!("usage: mir-only [object-file] [binary]");
            return ExitCode::FAILURE;
        }
    };

    // 1. Generate MIR programmatically.
    let mut module = build_module();
    if let Err(message) = check(&module, "generated") {
        eprintln!("mir-only: {message}");
        return ExitCode::FAILURE;
    }
    println!("--- generated MIR ---\n{}", dump_module(&module));

    // 2. Optimize in place, then re-verify.
    let report = optimize(&mut module, OptLevel::Speed);
    if let Err(message) = check(&module, "optimized") {
        eprintln!("mir-only: {message}");
        return ExitCode::FAILURE;
    }
    let changed: Vec<&str> = report.iter().filter(|(_, did)| *did).map(|(name, _)| *name).collect();
    println!("--- optimized MIR (passes that changed it: {}) ---\n{}", changed.join(", "), dump_module(&module));

    // 3. Emit an object for the host target through the backend
    // interface, then link it with the host C linker into a program.
    let backend = NativeBackend::new();
    let options = EmitOptions::default();
    let emitted = match backend.emit(&module, &options) {
        Ok(emitted) => emitted,
        Err(error) => {
            eprintln!("mir-only: native backend: {error}");
            return ExitCode::FAILURE;
        }
    };
    if !emitted.asm.is_empty() {
        eprintln!("mir-only: unexpected assembler text from the native backend");
        return ExitCode::FAILURE;
    }
    for path in [Path::new(&object_path), Path::new(&binary_path)] {
        if let Some(dir) = path.parent()
            && !dir.as_os_str().is_empty()
        {
            let _ = std::fs::create_dir_all(dir);
        }
    }
    if let Err(error) = std::fs::write(&object_path, &emitted.object) {
        eprintln!("mir-only: cannot write `{object_path}': {error}");
        return ExitCode::FAILURE;
    }

    let cc = std::env::var_os("CC").unwrap_or_else(|| "cc".into());
    let status = Command::new(&cc).args([&object_path, "-o", &binary_path]).status();
    match status {
        Ok(status) if status.success() => {
            println!("wrote {object_path} and linked {binary_path}");
            ExitCode::SUCCESS
        }
        Ok(status) => {
            eprintln!("mir-only: linker exited with {status}");
            ExitCode::FAILURE
        }
        Err(error) => {
            eprintln!("mir-only: cannot run the linker: {error}");
            ExitCode::FAILURE
        }
    }
}
