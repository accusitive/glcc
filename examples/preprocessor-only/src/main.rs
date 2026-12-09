//! Preprocessor only: embed `glcc_pp` and expand a C source file.
//!
//! Usage: preprocessor-only <input.c> [output.i]
//!
//! With no output path the expanded text goes to stdout. `sample.c`
//! next to this package is the demo input (`make` runs it).
//!
//! The whole compiler is not involved: this binary links `glcc_pp`
//! and its dependencies (the frontend lexer/target types it is built
//! on, the toolchain discovery helper) — no parser, no MIR, no
//! backends, no assembler tables. See `docs/embedding.md`.

use std::path::PathBuf;
use std::process::ExitCode;

use glcc_pp::{PpOptions, preprocess_with_warnings};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (input, output) = match args.as_slice() {
        [] => ("sample.c".to_string(), None),
        [input] => (input.clone(), None),
        [input, output] => (input.clone(), Some(output.clone())),
        _ => {
            eprintln!("usage: preprocessor-only <input.c> [output.i]");
            return ExitCode::FAILURE;
        }
    };

    let source = match std::fs::read_to_string(&input) {
        Ok(source) => source,
        Err(error) => {
            eprintln!("preprocessor-only: cannot read `{input}': {error}");
            return ExitCode::FAILURE;
        }
    };

    let mut opts = PpOptions {
        filename: input.clone(),
        // `# <n> "file"` linemarkers, as the driver emits: the output
        // could be fed straight to the frontend.
        linemarkers: true,
        ..PpOptions::default()
    };
    // Quoted includes resolve relative to the input file's directory.
    if let Some(dir) = PathBuf::from(&input).parent()
        && !dir.as_os_str().is_empty()
    {
        opts.include_paths = vec![dir.to_path_buf()];
    }

    match preprocess_with_warnings(&source, &input, &opts) {
        Ok((text, warnings)) => {
            for warning in &warnings {
                eprintln!("{warning}");
            }
            match output {
                Some(path) => match std::fs::write(&path, &text) {
                    Ok(()) => ExitCode::SUCCESS,
                    Err(error) => {
                        eprintln!("preprocessor-only: cannot write `{path}': {error}");
                        ExitCode::FAILURE
                    }
                },
                None => {
                    print!("{text}");
                    ExitCode::SUCCESS
                }
            }
        }
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
