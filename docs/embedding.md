# Embedding glcc crates without the whole pipeline

glcc is a stack of small crates. If you only need one stage — the
preprocessor, say, or your own MIR generator — depend on that crate
(rather than on the `glcc` driver) and turn off the features that pull
in code you will never run. This page lists what each feature buys,
what it costs, and where you can cut.

Worked examples live in `examples/`:

| Example | Embeds | Shows |
|---|---|---|
| `preprocessor-only/` | `glcc_pp` | `#include`/`#define` expansion of a C file |
| `parser-only/` | `glcc_pp` + `glcc_frontend` | lex/parse/check a file, then a trivial walk over the checked IR (`Sema`) |
| `brainfuck/` | nothing (std only) | transpile brainfuck to C, then let the `glcc` *driver binary* compile it |
| `mir-only/` | `glcc_mir` + `glcc_backend` (native, no inline asm) | build MIR by hand, `verify_module`, `optimize`, emit an object, link it |

Each example is its own tiny cargo package (detached from the
workspace) with a `Makefile` (`make`, `make run`, `make clean`).

## The size lever that matters most: assembly text

`glasm_data` is ~2.8 MB of generated nasm instruction tables
(`crates/glasm_data/src/insns_gen.rs`). They are only needed to
*assemble text*. glasm's object model (sections/symbols/pre-encoded
bytes → ELF/COFF) does not need them. The feature chain is:

```
glasm/text-asm          default        text assemblers (gas/parse/table)
└─ glcc_codegen/inline-asm  default    MIR asm blocks + file-scope asm
   └─ glcc_backend/inline-asm  default    (forwards to glcc_codegen)
      └─ glcc/inline-asm     default    (forwards + driver integrated-as)
```

Turn it off when your input can never contain asm (inline `asm(...)`,
file-scope `asm(...)`, `.s` inputs assembled in-process):

```toml
# You generate MIR yourself and know it has no asm blocks:
glcc_backend = { path = "crates/glcc_backend", default-features = false,
                 features = ["native"] }   # no "inline-asm"
```

With the feature off:

- MIR containing an asm block is rejected by the native backend
  (`glcc_codegen`) instead of being assembled;
- non-empty file-scope asm text is rejected likewise;
- the driver (if you build it that way) reports `-fintegrated-as` as
  unavailable and falls back to the external assembler for `.s`
  files;
- `cargo tree -i glasm_data` no longer finds the tables in your
  dependency graph (only the small register table is compiled in).

Caveats, honestly:

- The *frontend still parses* asm statements and MIR lowering still
  produces asm blocks; rejection happens at codegen. If you feed real
  C through the full pipeline with the feature off, asm-containing
  files fail late, at the backend — that is the trade for the smaller
  binary.
- The Cranelift backend path (`glcc_lower_cl`) is not yet gated: its
  out-of-line asm wrappers are assembly text the driver assembles
  (in-process with the feature on, externally with it off). Gating
  that crate is future work; until then don't expect
  `--no-default-features` on a Cranelift build to shrink by the full
  table size if the driver still assembles wrapper asm in-process.

## Other features, by crate

- **`glcc` (driver).** `default = ["native", "inline-asm"]`.
  `native` / `cranelift` / `template` select which `MirBackend`
  adapters are registered (see [backend-guide.md](backend-guide.md));
  at least one backend must be enabled for the driver to emit code.
  Building the driver with `--no-default-features --features native`
  gives the smallest full compiler: frontend + MIR + native backend,
  no Cranelift, no assembler tables.
- **`glcc_backend`.** Same adapter features, independently usable:
  `default = ["native", "inline-asm"]`; `default-features = false`
  with `features = ["native"]` is the embedder's minimal MIR→object
  setup (the `mir-only` example).
- **`glcc_codegen`.** `inline-asm` (above) is its only feature.
- **`glasm`.** `text-asm` (above). Its `glasm` binary is only built
  with the feature on.
- **`glcc_frontend`.** `std` (default): diagnostic rendering and
  thread-locals. `--no-default-features` makes it `no_std` + `alloc`
  — hash maps use `hashbrown`, diagnostics still panic with the plain
  message but are not rendered. For wasm/embedded frontends.
- **`glcc_explorer`.** `server` (default) enables the CLI/HTTP
  binary; the library builds for wasm32 without it.
- **`edg-sys` / `glcc_cxx`.** `cxx` builds the EDG C++ front end;
  off by default so plain builds skip ~70 C++ translation units.
- **`glcc_pp`, `glcc_mir`, `glcc_lower_mir`, `glcc_dwarf`,
  `glcc_prism`, `glcc_toolchain`, `glcc_make`.** No features; they
  are already the small crates their names suggest (`glcc_make` has
  no dependencies at all).

## Checking your own graph

```bash
cargo tree -i glasm_data            # who pulls in the asm tables?
cargo tree --no-default-features --features native -i glasm_data
# (error: package ID `glasm_data` did not match — it's gone)
cargo build -p glcc_codegen --no-default-features   # compiles clean
```

If a crate you depend on re-enables a feature transitively (Cargo
features are additive across the graph), pin the cut at *your*
workspace's dependency declarations and check with `cargo tree`.
