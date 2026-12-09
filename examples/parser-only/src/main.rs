//! Preprocessor + parser only: embed `glcc_pp` and `glcc_frontend`,
//! parse a C source file, and do something trivial with the checked
//! IR the parser produces (the `Sema`).
//!
//! Usage: parser-only <input.c>
//!
//! The demo walks the semantic declarations and bodies: it lists
//! every defined function with its parameter count and the number of
//! top-level items in its body block. No MIR lowering and no backend
//! are linked — this is the whole pipeline up to a checked AST.
//! See `docs/embedding.md`.

use std::process::ExitCode;

use glcc_frontend::bumpalo::Bump;
use glcc_frontend::lexer::{Interner, Lexer};
use glcc_frontend::parse::Parser;
use glcc_frontend::sema::{BindingKind, DeclId, Sema};
use glcc_frontend::target::Target;
use glcc_pp::{PpOptions, preprocess};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let input = match args.as_slice() {
        [] => "sample.c".to_string(),
        [input] => input.clone(),
        _ => {
            eprintln!("usage: parser-only <input.c>");
            return ExitCode::FAILURE;
        }
    };
    let source = match std::fs::read_to_string(&input) {
        Ok(source) => source,
        Err(error) => {
            eprintln!("parser-only: cannot read `{input}': {error}");
            return ExitCode::FAILURE;
        }
    };

    // 1. Preprocess (linemarkers on, so spans map back to the input).
    let opts = PpOptions {
        filename: input.clone(),
        linemarkers: true,
        ..PpOptions::default()
    };
    let expanded = match preprocess(&source, &input, &opts) {
        Ok(text) => text,
        Err(error) => {
            eprintln!("{error}");
            return ExitCode::FAILURE;
        }
    };

    // 2. Lex, parse, and check in one fused pass — the same entry
    // points the driver uses. The parser owns diagnostics; they are
    // printed (codespan) as they are found.
    let arena = Bump::new();
    let mut interner = Interner::new();
    let mut sema = Sema::with_target(Target::native(), &arena);
    let tokens = Lexer::new(&expanded, &mut interner).lex_all();
    let mut parser = Parser::new(&expanded, tokens, &arena, &mut sema, &mut interner);
    let _tu = parser.parse_translation_unit();
    if parser.has_errors() {
        return ExitCode::FAILURE;
    }
    drop(parser);

    // 3. Trivial work on the checked IR: summarize the declarations.
    let mut functions = 0;
    let mut variables = 0;
    for (index, binding) in sema.decls.iter().enumerate() {
        match binding.kind {
            BindingKind::Var => variables += 1,
            BindingKind::Func => {
                let Some(body) = sema.bodies.get(&DeclId(index as u32)) else { continue };
                functions += 1;
                let name = binding.name.and_then(|sym| interner.resolve(sym)).unwrap_or("<anonymous>");
                println!(
                    "function {name}: {} parameter(s), {} top-level body item(s)",
                    body.params.len(),
                    body.block.items.len()
                );
            }
            _ => {}
        }
    }
    println!("{}: {} defined function(s), {} variable(s) checked OK", input, functions, variables);
    ExitCode::SUCCESS
}
