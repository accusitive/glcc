# Examples

Runnable demos, one directory per example. These are not unit tests and
are not part of `cargo test`: each builds with `make`, cleans with
`make clean`, and leaves everything in its gitignored `build/`.

| directory | what it shows |
|---|---|
| `hello/` | a C hello world compiled with glcc |
| `kernel/` | a riscv64 bare-metal kernel: M→S→U-mode, Sv39 paging, traps, syscalls, and an unprivileged user program under qemu |
| `inline-asm/` | glcc's inline asm: register operands, fixed registers, memory operands, `asm goto` |
| `ssse3/` | SSSE3 intrinsics from `<tmmintrin.h>`: `_mm_maddubs_epi16` |
| `triangle/` | a C++/SDL2 OpenGL triangle compiled with glcpp |
| `prism/` | prism shader dialect: C shaders compiled to the shader IR's ISA text with `-fprism --emit-isa` |
| `async/` | the `-fglcc-async` extension: a basic demo, twin infinite loops, and a multithreaded executor |
| `preprocessor-only/` | embedding `glcc_pp` alone from Rust: expands a C file (standalone cargo package) |
| `parser-only/` | embedding `glcc_pp` + `glcc_frontend`: parse/check a C file and summarize the `Sema` IR |
| `brainfuck/` | a std-only Rust transpiler: brainfuck → C, then the `glcc` driver compiles it to a binary |
| `mir-only/` | generating MIR with `glcc_mir`, verifying/optimizing it, and emitting+linking a binary via `glcc_backend` (no inline-asm feature) |
| `wasm/` | the WebAssembly backend: C compiled to a `.wasm` module (`--target=wasm32-unknown-unknown -fbackend=wasm`), instantiated and called by `run.mjs` under node (the explorer page does the same dance in the browser) |

The last four are Rust embedding demos (see `docs/embedding.md`):
each is a standalone cargo package with its own `Makefile`
(`make`, `make run`, `make clean`, products in `build/`).

Each Makefile prefers the tool from the repo's build tree (`cargo build`)
and falls back to `glcc` or `glcpp` on `PATH`.

When GNU make is not installed, build the in-tree runner with
`cargo build -p glcc_make` and use `target/debug/glccmake path/to/Makefile
[target]` in place of `make` or `make <target>`.
