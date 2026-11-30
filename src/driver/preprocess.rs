//! Preprocessing and dependency generation: native `glcc_pp` versus
//! `clang -E` selection, `-M`/`-MD` depfiles, and the `-E` action.

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};

use glcc_frontend::decode_source;
use glcc_frontend::target::Os;

use super::edg::cpp_preprocess_text;
use super::env::{find_glcc_include_dir, preprocessor};
use super::job::{has_compilable, warn_unused_link_inputs, Job, Lang, OrderItem};
use super::process::{emit_output, emit_stdout, fail, fmt_cmd, run_cmd, stem_of, Ctx, Outcome};

/// Whether the native `glcc_pp` preprocessor is in effect for `job`:
/// `--pp=native|clang` wins when given. Otherwise the native
/// preprocessor is the default, unless `GLCC_PP` names another binary
/// or the job asks for a clang-only preprocessor mode.
pub(crate) fn use_native_pp(job: &Job) -> bool {
    match job.pp_native {
        Some(v) => v,
        None => native_pp_default(std::env::var_os("GLCC_PP").as_deref()) && pp_flags_native_compatible(&job.cpp),
    }
}

/// `GLCC_PP` resolution when `--pp=` is absent: unset, empty, or
/// `native` means `glcc_pp`; anything else (typically a clang path)
/// selects the `clang -E` path.
pub(crate) fn native_pp_default(env: Option<&OsStr>) -> bool {
    match env {
        None => true,
        Some(v) => v.is_empty() || v == OsStr::new("native"),
    }
}

/// Preprocessor-output modes the native pp does not implement: those
/// jobs keep the `clang -E` path (`-P` is handled by the caller).
pub(crate) fn pp_flags_native_compatible(cpp: &[OsString]) -> bool {
    const INCOMPATIBLE: [&str; 5] = ["-dD", "-dN", "-H", "-C", "-CC"];
    !cpp.iter().any(|a| INCOMPATIBLE.iter().any(|f| a.as_os_str() == OsStr::new(f)))
}

/// Preprocess one file: `clang -E [--target=T] <cpp...> <input>`, stdout captured.
pub(crate) fn preprocess_cmd(job: &Job, input: &OsStr) -> (OsString, Vec<OsString>) {
    let mut args = vec![OsString::from("-E")];
    args.extend(job.target_args());
    args.extend(job.cpp.iter().cloned());
    if let Some(dir) = find_glcc_include_dir() {
        args.push(OsString::from("-I"));
        args.push(dir.into_os_string());
    }
    args.push(input.to_os_string());
    (preprocessor(), args)
}

/// Last `-std=`/`-ansi` in the preprocessor flags, for the native
/// predefine seed (`-std` changes `__STDC_VERSION__` and friends).
fn pp_std_flag(job: &Job) -> Option<String> {
    let mut found = None;
    for a in &job.cpp {
        let s = a.to_string_lossy();
        if s.starts_with("-std=") || s == "-ansi" {
            found = Some(s.into_owned());
        }
    }
    found
}

/// Build native-preprocessor options for one input, shared by
/// preprocessing and dependency generation. The second value marks
/// where the system include directories begin in `include_paths`
/// (entries before it came from `-I`/`-iquote`), for `-MM` filtering.
fn native_pp_opts(job: &Job, input: &OsStr) -> Outcome<(glcc_pp::PpOptions, usize)> {
    let mut opts = glcc_pp::cpp_flags_to_opts(&job.cpp, &input.to_string_lossy());
    opts.dump_macros = job.cpp.iter().any(|a| a == "-dM");
    // `-dM` output is a plain macro listing: no linemarkers.
    opts.linemarkers = !opts.dump_macros && !job.cpp.iter().any(|a| a == "-P");
    // `.S` is assembler-with-cpp: GAS comments (`# ...`) pass through.
    opts.assembler = Path::new(input).extension().is_some_and(|e| e == "S");
    opts.target = Some(job.target);
    let std = pp_std_flag(job);
    opts.std = std.clone();
    // GCC drops all builtins under `-undef`; otherwise seed the
    // native preprocessor with exactly what `clang -E` predefines.
    if !job.cpp.iter().any(|a| a == "-undef") {
        let mut predefined = glcc_pp::predefines(&job.target, std.as_deref());
        if opts.assembler {
            // GNU cpp defines `__ASSEMBLER__` for `-x assembler-with-cpp`
            // input; kernel headers guard C content with it.
            predefined.push(("__ASSEMBLER__".to_string(), "1".to_string()));
        }
        if job.prism {
            predefined.push(("__GLCC_PRISM__".to_string(), "1".to_string()));
        }
        if !job.pic {
            predefined.retain(|(name, _)| !matches!(name.as_str(), "__PIC__" | "__pic__" | "__PIE__" | "__pie__"));
        }
        opts.predefined = predefined;
    }
    // The default system search (resource headers, libc) comes from
    // the same clang seed; `-nostdinc` keeps only the `-I` paths.
    let sys_start = opts.include_paths.len();
    if !opts.no_std_includes {
        let native = glcc_pp::include_paths(&job.target);
        if job.target.os == Os::Windows {
            opts.clang_resource_dir = glcc_pp::clang_resource_dir(&native);
        }
        if let Some(dir) = find_glcc_include_dir() {
            opts.include_paths.push(dir);
        }
        opts.include_paths.extend(native);
    }
    Ok((opts, sys_start))
}

/// Generate one depfile rule (gcc `-M` shape, lines wrapped at ~72
/// columns) by running the native preprocessor over `input`.
/// `-MM` drops system headers; `-MP` appends phony targets.
fn native_depfile(job: &Job, input: &OsStr, target: &OsStr) -> Outcome<String> {
    let (opts, sys_start) = native_pp_opts(job, input)?;
    let bytes = std::fs::read(input).map_err(|e| fail(format!("cannot read '{}': {e}", Path::new(input).display())))?;
    let text = decode_source(&bytes);
    let (_, warnings, deps) = glcc_pp::preprocess_with_all(&text, &input.to_string_lossy(), &opts)
        .map_err(|e| fail(format!("preprocessing '{}' failed:\n{e}", Path::new(input).display())))?;
    for warning in warnings {
        eprintln!("{warning}");
    }
    let sys_dirs = &opts.include_paths[sys_start..];
    let deps: Vec<String> = deps
        .iter()
        .filter(|d| {
            if job.deps_sys_excluded && sys_dirs.iter().any(|s| d.starts_with(s)) {
                return false;
            }
            true
        })
        .map(|d| d.display().to_string().replace(' ', "\\ "))
        .collect();
    let mut out = format!("{}:", target.to_string_lossy());
    let mut col = out.len();
    for dep in &deps {
        if col + 1 + dep.len() > 72 {
            out.push_str(" \\\n ");
            col = 1;
        }
        out.push(' ');
        out.push_str(dep);
        col += 1 + dep.len();
    }
    out.push('\n');
    if job.dep_phony {
        for dep in &deps {
            out.push_str(dep);
            out.push_str(":\n\n");
        }
    }
    Ok(out)
}

pub(crate) fn run_preprocess(ctx: &Ctx, job: &Job, input: &OsStr) -> Outcome<Vec<u8>> {
    if use_native_pp(job) {
        if ctx.dry_run {
            return Ok(Vec::new());
        }
        let bytes = std::fs::read(input).map_err(|e| fail(format!("cannot read '{}': {e}", Path::new(input).display())))?;
        let text = decode_source(&bytes);
        let (opts, _) = native_pp_opts(job, input)?;
        let (text, warnings) =
            glcc_pp::preprocess_with_warnings(&text, &input.to_string_lossy(), &opts).map_err(|e| fail(format!("preprocessing '{}' failed:\n{e}", Path::new(input).display())))?;
        for warning in warnings {
            eprintln!("{warning}");
        }
        return Ok(text.into_bytes());
    }
    let (prog, args) = preprocess_cmd(job, input);
    let out = run_cmd(ctx, &prog, &args).map_err(|e| fail(format!("cannot run preprocessor '{}': {e}", prog.to_string_lossy())))?;
    let Some(out) = out else {
        return Ok(Vec::new());
    };
    if !out.status.success() {
        return Err(fail(format!(
            "preprocessing '{}' failed:\n{}",
            Path::new(input).display(),
            String::from_utf8_lossy(&out.stderr).trim_end()
        )));
    }
    Ok(out.stdout)
}

/// Dependency generation over compilable inputs:
/// `clang -M|-MM [--target=T] <cpp...> <dep-extra...> [-MP] [-MF f] [-MT t] <inputs...>`.
fn deps_cmd(job: &Job, style_mm: bool, inputs: &[OsString]) -> (OsString, Vec<OsString>) {
    let mut args = vec![OsString::from(if style_mm { "-MM" } else { "-M" })];
    args.extend(job.target_args());
    args.extend(job.cpp.iter().cloned());
    args.extend(job.dep_extra.iter().cloned());
    if job.dep_phony {
        args.push(OsString::from("-MP"));
    }
    if let Some(f) = &job.dep_file {
        args.push(OsString::from("-MF"));
        args.push(f.clone());
    }
    if let Some(t) = &job.dep_target {
        args.push(OsString::from("-MT"));
        args.push(t.clone());
    }
    args.extend(inputs.iter().cloned());
    (preprocessor(), args)
}

/// Side-effect `-MD`/`-MMD` pass after a successful compile: one
/// clang invocation per input (or a single shared one when `-MF`
/// names the file for several inputs).
pub(crate) fn run_depgen(ctx: &Ctx, job: &Job, units: &[(OsString, Option<OsString>)]) -> Outcome<()> {
    if use_native_pp(job) {
        if ctx.dry_run {
            return Ok(());
        }
        for (input, obj) in units {
            let target = match (&job.dep_target, obj) {
                (Some(t), _) => t.clone(),
                (None, Some(o)) => o.clone(),
                (None, None) => {
                    let mut o = stem_of(input);
                    o.push(".o");
                    o
                }
            };
            let content = native_depfile(job, input, &target)?;
            let dest = match (&job.dep_file, units.len()) {
                (Some(f), 1) => PathBuf::from(f),
                _ => {
                    let mut d = stem_of(input);
                    d.push(".d");
                    PathBuf::from(d)
                }
            };
            std::fs::write(&dest, content).map_err(|e| fail(format!("cannot write '{}': {e}", dest.display())))?;
        }
        return Ok(());
    }
    let flag = if job.depgen == Some(true) { "-MMD" } else { "-MD" };
    // `-E`: dependencies only — without it clang would link.
    if job.dep_file.is_some() && units.len() > 1 {
        let mut args = vec![OsString::from(flag), OsString::from("-E")];
        args.extend(job.target_args());
        args.extend(job.cpp.iter().cloned());
        args.extend(job.dep_extra.iter().cloned());
        if job.dep_phony {
            args.push(OsString::from("-MP"));
        }
        args.push(OsString::from("-MF"));
        args.push(job.dep_file.clone().unwrap());
        if let Some(t) = &job.dep_target {
            args.push(OsString::from("-MT"));
            args.push(t.clone());
        }
        for (input, _) in units {
            args.push(input.clone());
        }
        let prog = preprocessor();
        let out = run_cmd(ctx, &prog, &args).map_err(|e| fail(format!("cannot run preprocessor: {e}")))?;
        if let Some(out) = out
            && !out.status.success() {
                return Err(fail(format!("dependency generation failed:\n{}", String::from_utf8_lossy(&out.stderr).trim_end())));
            }
        return Ok(());
    }
    for (input, obj) in units {
        let mut args = vec![OsString::from(flag), OsString::from("-E")];
        args.extend(job.target_args());
        args.extend(job.cpp.iter().cloned());
        args.extend(job.dep_extra.iter().cloned());
        if job.dep_phony {
            args.push(OsString::from("-MP"));
        }
        match (&job.dep_file, units.len()) {
            (Some(f), 1) => {
                args.push(OsString::from("-MF"));
                args.push(f.clone());
            }
            _ => {
                let mut d = stem_of(input);
                d.push(".d");
                args.push(OsString::from("-MF"));
                args.push(d);
            }
        }
        match (&job.dep_target, obj) {
            (Some(t), _) => {
                args.push(OsString::from("-MT"));
                args.push(t.clone());
            }
            (None, Some(o)) => {
                args.push(OsString::from("-MT"));
                args.push(o.clone());
            }
            (None, None) => {
                let mut o = stem_of(input);
                o.push(".o");
                args.push(OsString::from("-MT"));
                args.push(o);
            }
        }
        args.push(input.clone());
        let prog = preprocessor();
        let out = run_cmd(ctx, &prog, &args).map_err(|e| fail(format!("cannot run preprocessor: {e}")))?;
        if let Some(out) = out
            && !out.status.success() {
                return Err(fail(format!("dependency generation failed:\n{}", String::from_utf8_lossy(&out.stderr).trim_end())));
            }
    }
    Ok(())
}

pub(crate) fn do_preprocess(ctx: &Ctx, job: &Job) -> Outcome<()> {
    if !has_compilable(job) {
        warn_unused_link_inputs(job, "preprocessing");
        return Ok(());
    }
    if ctx.dry_run {
        for item in &job.order {
            if let OrderItem::Input(i) = item {
                match job.inputs[*i].lang {
                    Lang::Cpp | Lang::EdgC => eprintln!("+ cpfe --preprocess {}", job.inputs[*i].path.display()),
                    _ if use_native_pp(job) => eprintln!("+ glcc_pp {}", job.inputs[*i].path.display()),
                    _ => {
                        let (prog, args) = preprocess_cmd(job, &job.inputs[*i].path);
                        eprintln!("+ {}", fmt_cmd(&prog, &args));
                    }
                }
            }
        }
        return Ok(());
    }
    let mut combined = Vec::new();
    for item in &job.order {
        if let OrderItem::Input(i) = item {
            let input = &job.inputs[*i];
            match input.lang {
                Lang::Cpp | Lang::EdgC => {
                    let text = cpp_preprocess_text(job, input)?;
                    combined.extend(text.into_bytes())
                },
                _ => combined.extend(run_preprocess(ctx, job, &input.path)?),
            }
        }
    }
    match &job.output {
        Some(o) => emit_output(o, &combined)?,
        None => emit_stdout(&combined)?,
    }
    if job.depgen.is_some() {
        let units: Vec<(OsString, Option<OsString>)> = job
            .order
            .iter()
            .filter_map(|item| match item {
                OrderItem::Input(i) => Some((job.inputs[*i].path.clone(), None)),
                OrderItem::LinkArg(_) => None,
            })
            .collect();
        run_depgen(ctx, job, &units)?;
    }
    Ok(())
}

pub(crate) fn do_deps(ctx: &Ctx, job: &Job) -> Outcome<()> {
    let inputs: Vec<OsString> = job
        .order
        .iter()
        .filter_map(|item| match item {
            OrderItem::Input(i) => {
                if matches!(job.inputs[*i].lang, Lang::Cpp | Lang::EdgC) {
                    None
                } else {
                    Some(job.inputs[*i].path.clone())
                }
            }
            OrderItem::LinkArg(_) => None,
        })
        .collect();
    if job.inputs.iter().any(|i| matches!(i.lang, Lang::Cpp | Lang::EdgC)) {
        eprintln!("glcc: warning: -M/-MM do not trace EDG inputs yet; listing C inputs only");
    }

    if inputs.is_empty() {
        warn_unused_link_inputs(job, "dependency generation");
        return Ok(());
    }
    if use_native_pp(job) {
        if ctx.dry_run {
            return Ok(());
        }
        let mut combined = String::new();
        for input in &inputs {
            let target = job.dep_target.clone().unwrap_or_else(|| {
                let mut o = stem_of(input);
                o.push(".o");
                o
            });
            combined.push_str(&native_depfile(job, input, &target)?);
        }
        if let Some(f) = &job.dep_file {
            std::fs::write(f, &combined).map_err(|e| fail(format!("cannot write '{}': {e}", Path::new(f).display())))?;
        }
        match (&job.dep_file, &job.output) {
            (None, Some(o)) => emit_output(o, combined.as_bytes())?,
            _ => emit_stdout(combined.as_bytes())?,
        }
        return Ok(());
    }
    let (prog, args) = deps_cmd(job, job.deps_sys_excluded, &inputs);
    let out = run_cmd(ctx, &prog, &args).map_err(|e| fail(format!("cannot run preprocessor: {e}")))?;
    let Some(out) = out else { return Ok(()) };
    if !out.status.success() {
        return Err(fail(format!("dependency generation failed:\n{}", String::from_utf8_lossy(&out.stderr).trim_end())));
    }
    // `-o` names the depfile when `-MF` didn't.
    match (&job.dep_file, &job.output) {
        (None, Some(o)) => emit_output(o, &out.stdout),
        _ => emit_stdout(&out.stdout),
    }
}

