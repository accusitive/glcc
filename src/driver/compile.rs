//! Frontend compilation: parse/check, MIR lowering and verification,
//! object emission, plus the `--emit-mir` and `--emit-*` shader actions
//! and the C/C++ per-input compile loop.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use glcc_frontend::decode_source;
use glcc_frontend::lang::LangOpts;
use glcc_frontend::lexer::{Interner, Lexer};
use glcc_frontend::parse::Parser;
use glcc_frontend::sema::Sema;
use glcc_frontend::span::take_diagnostic_emitted;
use glcc_frontend::target::Target;
use glcc_mir::OptLevel;

use super::asm::{assemble_asm_text, assemble_cmd, assemble_in_process, integrated_as_ok, merge_objects};
use super::backend::{Backend, emit_object};
use super::edg::{EdgBackend, edg_backend, fe_translate};
use super::job::{Action, ErrorFormat, Flavor, Input, Job, Lang, OrderItem, has_compilable, language, warn_unused_link_inputs};
use super::preprocess::{preprocess_cmd, run_preprocess};
use super::process::{Ctx, Fail, Outcome, TempDir, emit_output, emit_stdout, fail, fmt_cmd, run_cmd, save_temp_file, stem_of, temps_dir};

/// `do_compile` results: (source, object) pairs and any side outputs.
type CompileOutputs = (Vec<(OsString, PathBuf)>, Vec<PathBuf>);

/// Frontend and optimization pipeline: preprocessed C in, verified
/// MIR plus the per-TU assembler text out. Frontend diagnostics are
/// accumulated by the parser and reported (codespan or JSON, per
/// `error_format`) before returning `Err`; a later codegen/verification
/// panic is caught by the callers and reported as `Quiet`.
/// Lex, parse, and check one translation unit. The driver owns the
/// interner, the lexer output, and the sema: the lexer fills
/// spellings, the parser borrows all of it, and `(sema, interner)`
/// thread on into MIR lowering. Prism mode additionally runs the
/// prism profile validation while the parser — which renders the
/// diagnostics — is still alive.
fn parse_source<'a>(
    src: &str,
    arena: &'a glcc_frontend::bumpalo::Bump,
    flavor: Flavor,
    target: Target,
    async_enabled: bool,
    lang: LangOpts,
    error_format: ErrorFormat,
) -> std::result::Result<(Sema<'a>, Interner, glcc_frontend::parse::TranslationUnit), ()> {
    let mut interner = Interner::new();
    let mut sema = Sema::with_target(target, arena);
    let prism = lang.prism;
    sema.lang = lang;
    sema.async_enabled = async_enabled;
    // C++ `inline` has vague linkage: EDG lowers every C++ inline
    // function to a GNU89 `extern inline` definition, which must
    // emit weak or multi-TU links fail on duplicates. Plain C
    // keeps GNU89 strong-standalone semantics.
    sema.weak_extern_inline = flavor == Flavor::Cpp;
    let tokens = Lexer::new(src, &mut interner).lex_all();
    let mut parser = Parser::new(src, tokens, arena, &mut sema, &mut interner);
    // `json` consumers render `Parser::diagnostics_json` themselves.
    parser.emit_human = error_format == ErrorFormat::Human;
    let tu = parser.parse_translation_unit();
    if prism {
        parser.prism_validate(&tu);
    }
    let has_errors = parser.has_errors();
    if error_format == ErrorFormat::Json && (!parser.diagnostics().is_empty()) {
        // Warnings are useful even when compilation succeeds.
        eprintln!("{}", parser.diagnostics_json());
    }
    if has_errors {
        return Err(());
    }
    drop(parser);
    Ok((sema, interner, tu))
}

pub(crate) fn lower_source_to_mir(
    src: &str,
    flavor: Flavor,
    target: Target,
    opt_level: OptLevel,
    async_enabled: bool,
    lang: LangOpts,
    error_format: ErrorFormat,
    backend: Backend,
    memcpy_idiom: bool,
    no_sse: bool,
) -> std::result::Result<(glcc_mir::Module, String), ()> {
    let arena = glcc_frontend::bumpalo::Bump::new();
    let fast_math = lang.fast_math;
    let lang_for_config_instrument = lang.instrument_functions;
    let (sema, interner, tu) = parse_source(src, &arena, flavor, target, async_enabled, lang, error_format)?;
    // The native x86-64 backend encodes inline asm in place, so a naked
    // body becomes an ordinary MIR function there. Cranelift (and the
    // other native targets, whose asm planner is not written yet) cannot,
    // so their naked definitions stay in the per-TU `.s`.
    let naked_in_place = backend == Backend::Native && target.arch == glcc_frontend::target::Arch::X86_64;
    // Stack alloca needs an rbp-anchored frame whose epilogue restores
    // rsp from rbp (native x86-64 SysV); other targets keep the heap
    // lowering until their frame/EH handling covers dynamic rsp.
    let stack_alloca = naked_in_place && target.os == glcc_frontend::target::Os::Linux;
    // File-scope asm becomes assembler text for the per-TU `.s`
    // pipeline: neither object format carries raw text.
    let mut asm_text = String::new();
    for (template, _) in &sema.toplevel_asm {
        asm_text.push_str(template);
        asm_text.push('\n');
    }
    if !naked_in_place {
        asm_text.push_str(&glcc_lower_mir::naked_asm_text(&sema, &interner, &tu));
    }
    if let Some(path) = std::env::var_os("GLCC_TOPASM_DUMP") {
        let _ = std::fs::write(path, &asm_text);
    }
    let mut mir_module = glcc_lower_mir::lower_translation_unit_with(&sema, &interner, &tu, glcc_lower_mir::LowerOptions { naked_in_place, stack_alloca });
    // Coroutines become start/resume pairs before any optimization,
    // and regardless of the opt level: `await` has no lowering of
    // its own, and the pass is inert without `-fglcc-async` (no
    // function carries a coroutine flag then).
    glcc_mir::pass::PassManager::new()
        .add_module_pass(glcc_mir::coroutine::LowerCoroutines)
        .run(&mut mir_module);
    // The canonical pipeline shared with every other consumer. It always
    // runs wide-integer legalization; at `-O0` that is the only pass
    // (best debug fidelity). The native backend's x86-64 selection
    // lowers vectors; the other native targets still reject them, and
    // Cranelift carries vectors and `i128` natively.
    let mut config = match backend {
        Backend::Native if target.arch == glcc_frontend::target::Arch::X86_64 => glcc_mir::OptConfig::native_with_vectors(),
        Backend::Native => glcc_mir::OptConfig::native(),
        // The wasm backend rejects packed/vector values the
        // vectorizers mint (scalarizing them is backend work it
        // does not do), so keep the MIR scalar for wasm.
        Backend::Wasm => glcc_mir::OptConfig { vectorize: false, ..glcc_mir::OptConfig::default() },
        _ => glcc_mir::OptConfig::default(),
    };
    config.memcpy_idiom = memcpy_idiom;
    config.fp_reassociate = fast_math;
    config.instrument_functions = lang_for_config_instrument;
    // SSE is unavailable where -mno-sse* says so (early-boot code runs
    // before CR4.OSFXSR exists): the vectorizers must not mint
    // `Ty::Vector` values the x86-64 selection would emit as xmm ops.
    if no_sse {
        config.vectorize = false;
    }
    glcc_mir::optimize_with(&mut mir_module, opt_level, config);
    let errors = glcc_mir::verify::verify_module(&mir_module);
    if !errors.is_empty() {
        for e in &errors {
            eprintln!("glcc: mir error: {e}");
        }
        if std::env::var_os("GLCC_SKIP_VERIFY").is_none() {
            panic!("mir verification failed");
        }
    }
    Ok((mir_module, asm_text))
}

/// Compile one preprocessed TU to object bytes through the new
/// pipeline: frontend check, MIR lowering and verification, then
/// Clif lowering to a native (or `--target=`) object. Frontend
/// diagnostics are reported by `lower_source_to_mir`; any panic here
/// (codegen or MIR verification) is `Quiet`: the panic hook or the
/// rendered diagnostic already spoke.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn compile_source(
    src: &str,
    flavor: Flavor,
    target: Target,
    debug: bool,
    pic: bool,
    opt_level: OptLevel,
    async_enabled: bool,
    lang: LangOpts,
    error_format: ErrorFormat,
    backend: Backend,
) -> std::result::Result<(Vec<u8>, String), ()> {
    let no_sse = std::env::var_os("GLCC_NO_SSE").is_some_and(|v| v == "1");
    compile_source_with_model(src, flavor, target, debug, pic, false, false, false, no_sse, opt_level, async_enabled, lang, error_format, backend, false, false, false, 0)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compile_source_with_model(
    src: &str,
    flavor: Flavor,
    target: Target,
    debug: bool,
    pic: bool,
    kernel_code_model: bool,
    riscv_soft_float: bool,
    aarch64_soft_float: bool,
    no_sse: bool,
    opt_level: OptLevel,
    async_enabled: bool,
    lang: LangOpts,
    error_format: ErrorFormat,
    backend: Backend,
    wasm_import_memory: bool,
    wasm_import_globals: bool,
    wasm_import_table: bool,
    wasm_data_base: u64,
) -> std::result::Result<(Vec<u8>, String), ()> {
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // The copy-loop idiom introduces a libc memcpy call the
        // source never had; freestanding/kernel builds (kernel code
        // model, PS3) may have no memcpy to link against.
        let memcpy_idiom = !kernel_code_model && target.os != glcc_frontend::target::Os::Ps3;
        let (mir_module, asm_text) = lower_source_to_mir(src, flavor, target, opt_level, async_enabled, lang, error_format, backend, memcpy_idiom, no_sse)?;
        emit_object(mir_module, asm_text, target, debug, pic, kernel_code_model, riscv_soft_float, aarch64_soft_float, opt_level, backend, wasm_import_memory, wasm_import_globals, wasm_import_table, wasm_data_base)
    }));
    match outcome {
        Ok(Ok(compiled)) => Ok(compiled),
        Ok(Err(())) => Err(()),
        Err(_) => Err(()),
    }
}

/// MIR text for `--emit-mir`/`--emit-full-mir`, sharing
/// `compile_source`'s panic handling: the frontend speaks for itself,
/// so a caught panic becomes `Quiet` instead of double-reporting.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dump_mir_source(
    src: &str,
    flavor: Flavor,
    target: Target,
    opt_level: OptLevel,
    async_enabled: bool,
    lang: LangOpts,
    error_format: ErrorFormat,
    backend: Backend,
    full: bool,
) -> std::result::Result<String, ()> {
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let (module, _) = lower_source_to_mir(
            src,
            flavor,
            target,
            opt_level,
            async_enabled,
            lang,
            error_format,
            backend,
            true,
            std::env::var_os("GLCC_NO_SSE").is_some_and(|v| v == "1"),
        )?;
        Ok::<String, ()>(if full {
            glcc_mir::display::dump_module_full(&module)
        } else {
            glcc_mir::display::dump_module(&module)
        })
    }));
    match outcome {
        Ok(Ok(text)) => Ok(text),
        Ok(Err(())) => Err(()),
        Err(_) => Err(()),
    }
}

/// Dump the MIR for an EDG-produced `.mir` file: parse, run the shared
/// pipeline, and print through display like the C `--emit-mir` path.
fn dump_mir_edg(mir_path: &Path, job: &Job, full: bool) -> std::result::Result<String, ()> {
    let mir_text = match std::fs::read_to_string(mir_path) {
        Ok(text) => text,
        Err(e) => {
            eprintln!("glcc: cannot read '{}': {e}", mir_path.display());
            return Err(());
        }
    };
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut module = match glcc_mir::parse_module(&mir_text) {
            Ok(module) => module,
            Err(e) => {
                eprintln!("glcc: cannot parse MIR for '{}': line {}: {}", mir_path.display(), e.line, e.message);
                panic!("mir parse failed");
            }
        };
        glcc_mir::optimize(&mut module, job.opt_level);
        let errors = glcc_mir::verify::verify_module(&module);
        if !errors.is_empty() {
            for e in &errors {
                eprintln!("glcc: mir error: {e}");
            }
            panic!("mir verification failed");
        }
        if full {
            glcc_mir::display::dump_module_full(&module)
        } else {
            glcc_mir::display::dump_module(&module)
        }
    }));
    match outcome {
        Ok(text) => Ok(text),
        Err(_) => Err(()),
    }
}

/// One prism input through the shader pipeline: parse + profile
/// validation, MIR lowering, the shared optimize pipeline, then the
/// selected shader target. Like `dump_mir_source`, the frontend
/// speaks for itself, so a caught panic becomes `Quiet`; backend
/// errors (e.g. "out of temporary registers") print here and ride
/// the same Quiet path.
fn emit_shader_source(
    src: &str,
    flavor: Flavor,
    target: Target,
    opt_level: OptLevel,
    lang: LangOpts,
    error_format: ErrorFormat,
    shader_target: glcc_prism::ShaderTarget,
) -> std::result::Result<Vec<u8>, ()> {
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let arena = glcc_frontend::bumpalo::Bump::new();
        let (sema, interner, tu) = parse_source(src, &arena, flavor, target, false, lang, error_format)?;
        let mut mir_module = glcc_lower_mir::lower_translation_unit(&sema, &interner, &tu);
        // The vector-generating passes stay off: prism's own vector
        // types are the whole story, and targets want stable IR. Its
        // generated code carries native 128-bit scalars, so keep the
        // 128-bit legalization threshold.
        glcc_mir::optimize_with(
            &mut mir_module,
            opt_level,
            glcc_mir::OptConfig {
                vectorize: false,
                memcpy_idiom: false,
                ..Default::default()
            },
        );
        let errors = glcc_mir::verify::verify_module(&mir_module);
        if !errors.is_empty() {
            for e in &errors {
                eprintln!("glcc: mir error: {e}");
            }
            panic!("mir verification failed");
        }
        match glcc_prism::emit(&mir_module, &sema, &interner, shader_target) {
            Ok(bytes) => Ok(bytes),
            Err(msg) => {
                eprintln!("glcc: error: {msg}");
                glcc_frontend::span::mark_diagnostic_emitted();
                Err(())
            }
        }
    }));
    match outcome {
        Ok(Ok(bytes)) => Ok(bytes),
        Ok(Err(())) => Err(()),
        Err(_) => Err(()),
    }
}

/// Parse and check only (`-fsyntax-only`).
fn check_source(src: &str, target: Target, async_enabled: bool, lang: LangOpts, error_format: ErrorFormat) -> std::result::Result<(), ()> {
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut interner = Interner::new();
        let arena = glcc_frontend::bumpalo::Bump::new();
        let mut sema = Sema::with_target(target, &arena);
        sema.lang = lang;
        sema.async_enabled = async_enabled;
        let tokens = Lexer::new(src, &mut interner).lex_all();
        let mut parser = Parser::new(src, tokens, &arena, &mut sema, &mut interner);
        parser.emit_human = error_format == ErrorFormat::Human;
        let _ = parser.parse_translation_unit();
        let has_errors = parser.has_errors();
        if error_format == ErrorFormat::Json && !parser.diagnostics().is_empty() {
            eprintln!("{}", parser.diagnostics_json());
        }
        if has_errors {
            return Err(());
        }
        Ok(())
    }));
    match outcome {
        Ok(Ok(())) => Ok(()),
        Ok(Err(())) => Err(()),
        Err(_) => Err(()),
    }
}

/// Output paths for `-c`: one `-o` for a single compilable input,
/// else `<stem>.o` per input in the working directory.
pub(crate) fn compile_outputs(job: &Job) -> std::result::Result<Vec<PathBuf>, String> {
    let compilable: Vec<usize> = job
        .order
        .iter()
        .filter_map(|item| match item {
            OrderItem::Input(i) => Some(*i),
            OrderItem::LinkArg(_) => None,
        })
        .collect();
    if compilable.len() == 1 {
        if let Some(o) = &job.output {
            return Ok(vec![PathBuf::from(o)]);
        }
    } else if job.output.is_some() {
        return Err("cannot specify -o with -c with multiple files".into());
    }
    Ok(compilable
        .iter()
        .map(|i| {
            let mut stem = stem_of(&job.inputs[*i].path);
            stem.push(".o");
            PathBuf::from(stem)
        })
        .collect())
}

/// Compile an EDG input (`Lang::Cpp` or `Lang::EdgC`) via cpfe, then
/// glcc's pipeline. cpfe runs with `tu_dir` as cwd so its
/// `<source>.ti` instantiation file lands there rather than in the
/// user's directory, beside the `.int.c` and the resulting `.o`
/// (prelink locates `.ti` files by object stem).
fn compile_edg_input(ctx: &Ctx, job: &Job, input: &Input, idx: usize, out: &Path, scratch: &TempDir, obj_out: Option<&Path>) -> Outcome<String> {
    if edg_backend() == EdgBackend::Mir {
        return compile_edg_input_mir(ctx, job, input, idx, out, scratch, obj_out);
    }
    let gen_c = fe_translate(ctx, job, input, idx, scratch, None)?;
    // cpfe's `<stem>.ti` instantiation file stays inside the scratch
    // dir (it is only consumed by edg_prelink, which this pipeline
    // does not run), so the user's directory sees just the `.o`.
    let gen_c_os = gen_c.into_os_string();
    let bytes = run_preprocess(ctx, job, &gen_c_os)?;
    let c = decode_source(&bytes);
    // `-save-temps`: the raw EDG output plus exactly what the C
    // frontend parses, written before compiling so they survive
    // frontend errors too.
    if let Some(dir) = temps_dir(job, obj_out) {
        let stem = stem_of(&input.path).to_string_lossy().into_owned();
        match std::fs::read(&gen_c_os) {
            Ok(raw) => save_temp_file(&dir, &format!("{stem}.int.c"), &raw),
            Err(e) => eprintln!("glcc: warning: cannot read '{}': {e}", gen_c_os.display()),
        }
        save_temp_file(&dir, &format!("{stem}.i"), &bytes);
    }
    let (bytes, asm_text) = compile_source_with_model(
        &c,
        job.flavor,
        job.target,
        job.debug,
        job.pic,
        job.kernel_code_model,
        job.riscv_soft_float,
        job.aarch64_soft_float,
        job.no_sse,
        job.opt_level,
        job.async_enabled,
        language(job),
        job.error_format,
        job.backend,
        job.wasm_import_memory,
        job.wasm_import_globals,
        job.wasm_import_table,
        job.wasm_data_base,
    )
    .map_err(|()| {
        take_diagnostic_emitted();
        Fail::Quiet
    })?;
    std::fs::write(out, &bytes).map_err(|e| fail(format!("cannot write '{}': {e}", out.display())))?;

    Ok(asm_text)
}

/// C++ path without the generated-C round trip: cpfe's mir backend
/// writes MIR text, `glcc_mir::parse` builds the module, and the
/// shared optimize/Clif tail turns it into an object.
fn compile_edg_input_mir(ctx: &Ctx, job: &Job, input: &Input, idx: usize, out: &Path, scratch: &TempDir, obj_out: Option<&Path>) -> Outcome<String> {
    let mir_path = fe_translate(ctx, job, input, idx, scratch, None)?;
    let mir_text = std::fs::read_to_string(&mir_path).map_err(|e| fail(format!("cannot read '{}': {e}", mir_path.display())))?;
    if let Some(dir) = temps_dir(job, obj_out) {
        let stem = stem_of(&input.path).to_string_lossy().into_owned();
        save_temp_file(&dir, &format!("{stem}.mir"), mir_text.as_bytes());
    }
    let (bytes, asm_text) = compile_mir_source(&mir_text, job).map_err(|()| {
        take_diagnostic_emitted();
        Fail::Quiet
    })?;
    std::fs::write(out, &bytes).map_err(|e| fail(format!("cannot write '{}': {e}", out.display())))?;

    Ok(asm_text)
}

/// Parse cpfe's MIR text, run the shared pass pipeline, and emit object
/// bytes. Same panic containment contract as `compile_source`: parse or
/// verification failures are backend bugs, so they panic after printing
/// a line-numbered diagnostic.
fn compile_mir_source(mir_text: &str, job: &Job) -> std::result::Result<(Vec<u8>, String), ()> {
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut mir_module = match glcc_mir::parse_module(mir_text) {
            Ok(module) => module,
            Err(e) => {
                eprintln!("glcc: mir parse error at line {}: {}", e.line, e.message);
                panic!("mir parse failed");
            }
        };
        glcc_mir::optimize(&mut mir_module, job.opt_level);
        let errors = glcc_mir::verify::verify_module(&mir_module);
        if !errors.is_empty() {
            for e in &errors {
                eprintln!("glcc: mir error: {e}");
            }
            panic!("mir verification failed");
        }
        emit_object(mir_module, String::new(), job.target, job.debug, job.pic, job.kernel_code_model, job.riscv_soft_float, job.aarch64_soft_float, job.opt_level, job.backend, job.wasm_import_memory, job.wasm_import_globals, job.wasm_import_table, job.wasm_data_base)
    }));
    match outcome {
        Ok(Ok(compiled)) => Ok(compiled),
        Ok(Err(())) => Err(()),
        Err(_) => Err(()),
    }
}

/// Compile one input to object bytes and per-TU assembler text (C via
/// the in-process pipeline, preprocessed input read straight off disk).
fn compile_input_to_bytes(ctx: &Ctx, job: &Job, input: &Input, obj_out: Option<&Path>) -> Outcome<(Vec<u8>, String)> {
    let text = match input.lang {
        Lang::C => {
            let bytes = run_preprocess(ctx, job, &input.path)?;
            // `-save-temps`: keep a copy of exactly what the frontend
            // parses, written before compiling so it survives errors.
            if let Some(dir) = temps_dir(job, obj_out) {
                let stem = stem_of(&input.path).to_string_lossy().into_owned();
                save_temp_file(&dir, &format!("{stem}.i"), &bytes);
            }
            decode_source(&bytes)
        }
        Lang::Preprocessed => {
            let bytes = std::fs::read(&input.path).map_err(|e| fail(format!("cannot read '{}': {e}", Path::new(&input.path).display())))?;
            decode_source(&bytes)
        }
        Lang::Assembler => unreachable!("assembler inputs are assembled, not compiled"),
        Lang::Cpp | Lang::EdgC => unreachable!("EDG inputs are handled by compile_edg_input"),
    };
    compile_source_with_model(
        &text,
        job.flavor,
        job.target,
        job.debug,
        job.pic,
        job.kernel_code_model,
        job.riscv_soft_float,
        job.aarch64_soft_float,
        job.no_sse,
        job.opt_level,
        job.async_enabled,
        language(job),
        job.error_format,
        job.backend,
        job.wasm_import_memory,
        job.wasm_import_globals,
        job.wasm_import_table,
        job.wasm_data_base,
    )
    .map_err(|()| {
        // Drain the flag so a caught diagnostic never silences a
        // later, unrelated panic in the hook.
        take_diagnostic_emitted();
        Fail::Quiet
    })
}

pub(crate) fn do_syntax_only(ctx: &Ctx, job: &Job) -> Outcome<()> {
    if !has_compilable(job) {
        warn_unused_link_inputs(job, "checking");
        return Ok(());
    }
    for item in &job.order {
        let OrderItem::Input(i) = item else { continue };
        let input = &job.inputs[*i];
        match input.lang {
            Lang::Assembler => eprintln!("glcc: warning: '{}': assembler input skipped for -fsyntax-only", Path::new(&input.path).display()),
            Lang::C | Lang::Preprocessed => {
                let text = match input.lang {
                    Lang::C => {
                        let bytes = run_preprocess(ctx, job, &input.path)?;
                        if let Some(dir) = temps_dir(job, None) {
                            let stem = stem_of(&input.path).to_string_lossy().into_owned();
                            save_temp_file(&dir, &format!("{stem}.i"), &bytes);
                        }
                        decode_source(&bytes)
                    }
                    _ => {
                        let bytes = std::fs::read(&input.path).map_err(|e| fail(format!("cannot read '{}': {e}", Path::new(&input.path).display())))?;
                        decode_source(&bytes)
                    }
                };
                if ctx.dry_run {
                    continue;
                }
                check_source(&text, job.target, job.async_enabled, language(job), job.error_format).map_err(|()| Fail::Quiet)?;
            }
            Lang::Cpp | Lang::EdgC => {
                if ctx.dry_run {
                    eprintln!("+ cpfe [options] --gen_c_file_name=... {}", input.path.display());
                } else {
                    let scratch = match TempDir::create() {
                        Ok(s) => s,
                        Err(e) => return Err(fail(format!("cannot create temporary directory: {e}"))),
                    };
                    // `-save-temps`: land the lowered C directly in the
                    // temps dir instead of the throwaway scratch dir.
                    let gen_c_out = temps_dir(job, None).and_then(|dir| {
                        let stem = stem_of(&input.path).to_string_lossy().into_owned();
                        std::env::current_dir().ok().map(|cwd| cwd.join(dir).join(format!("{stem}.int.c")))
                    });
                    fe_translate(ctx, job, input, *i, &scratch, gen_c_out.as_deref())?;
                }
            }
        }
    }
    Ok(())
}

/// `--emit-mir`/`--emit-full-mir`: print each C input's MIR to stdout
/// (or `-o`), after the `-O*` pipeline. `-O0` runs no passes, so it
/// prints the raw lowering. `full` adds the per-instruction source
/// locations debug info is built from.
pub(crate) fn do_emit_mir(ctx: &Ctx, job: &Job, full: bool) -> Outcome<()> {
    let flag = if full { "--emit-full-mir" } else { "--emit-mir" };
    if !has_compilable(job) {
        warn_unused_link_inputs(job, "MIR emission");
        return Ok(());
    }
    let mut combined = String::new();
    for item in &job.order {
        let OrderItem::Input(i) = item else { continue };
        let input = &job.inputs[*i];
        let mir = match input.lang {
            Lang::Assembler => {
                eprintln!("glcc: warning: '{}': assembler input skipped for {flag}", Path::new(&input.path).display());
                continue;
            }
            Lang::Cpp | Lang::EdgC => {
                // EDG path: cpfe's mir backend translates, then the same
                // parse/optimize pipeline the compile path runs feeds
                // display. A scratch dir hosts the `.ti`/`.mir` files.
                let scratch = TempDir::create().map_err(|e| fail(format!("cannot create temporary directory: {e}")))?;
                let mir_path = fe_translate(ctx, job, input, *i, &scratch, None)?;
                if ctx.dry_run {
                    continue;
                }
                dump_mir_edg(&mir_path, job, full).map_err(|()| {
                    take_diagnostic_emitted();
                    Fail::Quiet
                })?
            }
            Lang::C | Lang::Preprocessed => {
                let text = match input.lang {
                    Lang::C => {
                        let bytes = run_preprocess(ctx, job, &input.path)?;
                        if let Some(dir) = temps_dir(job, None) {
                            let stem = stem_of(&input.path).to_string_lossy().into_owned();
                            save_temp_file(&dir, &format!("{stem}.i"), &bytes);
                        }
                        decode_source(&bytes)
                    }
                    _ => {
                        let bytes = std::fs::read(&input.path).map_err(|e| fail(format!("cannot read '{}': {e}", Path::new(&input.path).display())))?;
                        decode_source(&bytes)
                    }
                };
                if ctx.dry_run {
                    continue;
                }
                dump_mir_source(
                    &text,
                    job.flavor,
                    job.target,
                    job.opt_level,
                    job.async_enabled,
                    language(job),
                    job.error_format,
                    job.backend,
                    full,
                )
                .map_err(|()| {
                    take_diagnostic_emitted();
                    Fail::Quiet
                })?
            }
        };
        combined.push_str(&mir);
    }
    match &job.output {
        Some(o) => emit_output(o, combined.as_bytes()),
        None => emit_stdout(combined.as_bytes()),
    }
}

/// Output paths for the `--emit-*` shader actions: one `-o` for a
/// single compilable input, else `<stem>.<ext>` per input in the
/// working directory.
fn shader_outputs(job: &Job, target: glcc_prism::ShaderTarget) -> std::result::Result<Vec<PathBuf>, String> {
    let ext = match target {
        glcc_prism::ShaderTarget::Isa => "isa",
        glcc_prism::ShaderTarget::Spirv => "spv",
        glcc_prism::ShaderTarget::Rsx => "rsx",
        glcc_prism::ShaderTarget::Xenos => "xenos",
    };
    let compilable: Vec<usize> = job
        .order
        .iter()
        .filter_map(|item| match item {
            OrderItem::Input(i) => Some(*i),
            OrderItem::LinkArg(_) => None,
        })
        .collect();
    if compilable.len() == 1 {
        if let Some(o) = &job.output {
            return Ok(vec![PathBuf::from(o)]);
        }
    } else if job.output.is_some() {
        return Err("cannot specify -o with multiple input files".into());
    }
    Ok(compilable
        .iter()
        .map(|i| {
            let mut stem = stem_of(&job.inputs[*i].path);
            stem.push(format!(".{ext}"));
            PathBuf::from(stem)
        })
        .collect())
}

/// `--emit-isa`/`--emit-spirv`/`--emit-rsx`/`--emit-xenos`: run every
/// prism input through the shader pipeline and write the target's
/// artifact. The ISA form is the shared shader IR's canonical text;
/// the other targets lower from the same IR.
pub(crate) fn do_emit_shader(ctx: &Ctx, job: &Job, target: glcc_prism::ShaderTarget) -> Outcome<()> {
    if !job.prism {
        return Err(fail(format!("{} requires -fprism", target.flag())));
    }
    if !has_compilable(job) {
        warn_unused_link_inputs(job, "shader emission");
        return Ok(());
    }
    let outputs = shader_outputs(job, target).map_err(fail)?;
    let mut out_iter = outputs.into_iter();
    for item in &job.order {
        let OrderItem::Input(i) = item else { continue };
        let input = &job.inputs[*i];
        let out = out_iter.next().expect("one output per compilable input");
        let text = match input.lang {
            Lang::Assembler => {
                eprintln!("glcc: warning: '{}': assembler input skipped for {}", Path::new(&input.path).display(), target.flag());
                continue;
            }
            Lang::Cpp | Lang::EdgC => {
                return Err(fail(format!("'{}': prism shaders must be C sources", Path::new(&input.path).display())));
            }
            Lang::C => {
                let bytes = run_preprocess(ctx, job, &input.path)?;
                if let Some(dir) = temps_dir(job, None) {
                    let stem = stem_of(&input.path).to_string_lossy().into_owned();
                    save_temp_file(&dir, &format!("{stem}.i"), &bytes);
                }
                decode_source(&bytes)
            }
            Lang::Preprocessed => {
                let bytes = std::fs::read(&input.path).map_err(|e| fail(format!("cannot read '{}': {e}", Path::new(&input.path).display())))?;
                decode_source(&bytes)
            }
        };
        if ctx.dry_run {
            continue;
        }
        let bytes = emit_shader_source(&text, job.flavor, job.target, job.opt_level, language(job), job.error_format, target).map_err(|()| {
            take_diagnostic_emitted();
            Fail::Quiet
        })?;
        emit_output(out.as_os_str(), &bytes)?;
    }
    Ok(())
}

/// Compile every input, pairing each with its object path: the
/// `-c` outputs for `Compile`, temp objects (or temp assembled
/// objects) otherwise. Returns `(source, object)` pairs in order.
pub(crate) fn do_compile(ctx: &Ctx, job: &Job, scratch: Option<&TempDir>) -> Outcome<CompileOutputs> {
    // `-c` has no persistent scratch of its own: create one when a
    // compiled input may need space for its assembler text (EDG always
    // does; C does when file-scope asm is present).
    let owned: Option<TempDir> = if scratch.is_none() && job.inputs.iter().any(|i| !matches!(i.lang, Lang::Assembler)) {
        Some(TempDir::create().map_err(|e| fail(format!("cannot create temporary directory: {e}")))?)
    } else {
        None
    };
    let scratch: Option<&TempDir> = scratch.or(owned.as_ref());
    let fixed: Option<Vec<PathBuf>> = match job.action {
        Action::Compile => Some(compile_outputs(job).map_err(Fail::Msg)?),
        _ => None,
    };
    let mut fixed = fixed.map(|v| v.into_iter());
    let mut pairs: Vec<(OsString, PathBuf)> = Vec::new();
    for item in &job.order {
        if let OrderItem::Input(i) = item {
            let input = &job.inputs[*i];
            let out = match (&mut fixed, input.lang) {
                (Some(outs), _) => outs.next().unwrap(),
                (None, Lang::Cpp | Lang::EdgC) => {
                    let dir = scratch.expect("EDG compile needs scratch space");
                    let mut name = stem_of(&input.path);
                    name.push(".o");
                    let d = dir.path().join(format!("tu{i}"));
                    d.join(name)
                }
                (None, _) => {
                    let dir = scratch.expect("link flow needs scratch space");
                    let mut name = stem_of(&input.path);
                    match input.lang {
                        Lang::Assembler => name.push(".o"),
                        _ => name.push(format!("-{i}.o")),
                    }
                    dir.path().join(name)
                }
            };
            pairs.push((input.path.clone(), out));
        } else if let OrderItem::LinkArg(a) = item
            && job.action == Action::Compile
        {
            eprintln!("glcc: warning: '{}': linker input file unused because linking not done", Path::new(a).display());
        }
    }
    if ctx.dry_run {
        for item in &job.order {
            if let OrderItem::Input(i) = item {
                let input = &job.inputs[*i];
                let out = pairs.iter().find(|(p, _)| p == &input.path).unwrap().1.clone();
                match input.lang {
                    Lang::Assembler => {
                        let (prog, args) = assemble_cmd(job, &input.path, &out);
                        eprintln!("+ {}", fmt_cmd(&prog, &args));
                    }
                    Lang::Cpp | Lang::EdgC => {
                        eprintln!("+ cpfe [options] --gen_c_file_name=... {}", input.path.to_string_lossy());
                    }
                    _ => {
                        let (prog, args) = preprocess_cmd(job, &input.path);
                        eprintln!("+ {}", fmt_cmd(&prog, &args));
                    }
                }
            }
        }
        return Ok((Vec::new(), Vec::new()));
    }
    let mut produced: Vec<(OsString, PathBuf)> = Vec::new();
    // Objects from the per-TU assembler text (file-scope asm today,
    // inline-asm wrappers later): linked alongside the primary object,
    // or relocatably merged into it under `-c`.
    let mut asm_objects: Vec<PathBuf> = Vec::new();
    for item in &job.order {
        if let OrderItem::Input(i) = item {
            let input = &job.inputs[*i];
            let out = pairs.iter().find(|(p, _)| p == &input.path).unwrap().1.clone();
            match input.lang {
                Lang::Assembler => {
                    if integrated_as_ok(job) {
                        // `.S` is assembler-with-cpp: preprocess first,
                        // then hand the text to glasm (raw `.s` goes
                        // straight through). The pp's `# <n> "file"`
                        // linemarkers are comments to the x86 lexer.
                        let needs_pp = Path::new(&input.path).extension().is_some_and(|e| e == "S");
                        let (asm_path, temp) = if needs_pp {
                            let bytes = run_preprocess(ctx, job, &input.path)?;
                            let dir = TempDir::create().map_err(|e| fail(format!("cannot create temporary directory: {e}")))?;
                            let path = dir.path().join(format!("{}.s", stem_of(&input.path).to_string_lossy()));
                            std::fs::write(&path, &bytes).map_err(|e| fail(format!("cannot write '{}': {e}", path.display())))?;
                            (PathBuf::from(&path), Some(dir))
                        } else {
                            (PathBuf::from(&input.path), None)
                        };
                        assemble_in_process(asm_path.as_os_str(), &out, job.target, job.riscv_soft_float)
                            .inspect_err(|_| {
                                if std::env::var_os("GLCC_DUMP_FAILED_ASM").is_some() {
                                    let _ = std::fs::copy(&asm_path, "/tmp/glcc-failed.s");
                                }
                            })
                            .map_err(|e| {
                                let context = std::fs::read_to_string(&asm_path)
                                    .ok()
                                    .and_then(|text| {
                                        e.split_once("line ")
                                            .and_then(|(_, rest)| rest.split_once(':'))
                                            .and_then(|(n, _)| n.trim().parse::<usize>().ok())
                                            .and_then(|n| text.lines().nth(n.saturating_sub(1)).map(|l| format!("| {l}")))
                                    })
                                    .unwrap_or_default();
                                fail(format!("assembling '{}' failed:\n{e}\n{context}", Path::new(&input.path).display()))
                            })?;
                        drop(temp);
                        produced.push((input.path.clone(), out));
                        continue;
                    }
                    let (prog, args) = assemble_cmd(job, &input.path, &out);
                    let out = run_cmd(ctx, &prog, &args).map_err(|e| fail(format!("cannot run assembler driver: {e}")))?.unwrap();
                    if !out.status.success() {
                        let err = String::from_utf8_lossy(&out.stderr);
                        let err = err.trim_end();
                        if err.is_empty() {
                            return Err(fail(format!("assembling '{}' failed", Path::new(&input.path).display())));
                        }
                        return Err(fail(format!("assembling '{}' failed:\n{}", Path::new(&input.path).display(), err)));
                    }
                }
                _ => {
                    // `-save-temps=obj` anchors temps beside the object
                    // file, which only exists persistently under `-c`;
                    // in link flow the objects are ephemeral, so temps
                    // fall back to the working directory.
                    let obj_for_temps = (job.action == Action::Compile).then_some(out.as_path());
                    let asm_text = match input.lang {
                        Lang::Cpp | Lang::EdgC => {
                            let scratch_ref = scratch.ok_or_else(|| fail("missing scratch for EDG compile"))?;
                            compile_edg_input(ctx, job, input, *i, &out, scratch_ref, obj_for_temps)?
                        }
                        _ => {
                            let (bytes, asm_text) = compile_input_to_bytes(ctx, job, input, obj_for_temps)?;
                            emit_output(out.as_os_str(), &bytes)?;
                            asm_text
                        }
                    };
                    if !asm_text.trim().is_empty() {
                        let dir = scratch.ok_or_else(|| fail("missing scratch for assembler text"))?;
                        let stem = stem_of(&input.path).to_string_lossy().into_owned();
                        let primary = std::fs::read(&out).unwrap_or_default();
                        let asm_text = super::asm::globalize_asm_labels(&primary, &asm_text);
                        let extra = assemble_asm_text(ctx, job, &asm_text, &format!("{stem}-{i}-asm"), dir.path())?;
                        if let Some(tdir) = temps_dir(job, obj_for_temps) {
                            save_temp_file(&tdir, &format!("{stem}-asm.s"), asm_text.as_bytes());
                        }
                        if job.action == Action::Compile {
                            merge_objects(ctx, job, &out, &extra)?;
                        } else {
                            asm_objects.push(extra);
                        }
                    }
                }
            }
            produced.push((input.path.clone(), out));
        }
    }
    Ok((produced, asm_objects))
}
