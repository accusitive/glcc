# Examples

Runnable demos, one directory per example. These are not unit tests and
are not part of `cargo test`: each builds with `make`, cleans with
`make clean`, and leaves everything in its gitignored `build/`.

| directory | what it shows |
|---|---|
| `hello/` | a C hello world compiled with glcc |
| `kernel/` | a riscv64 bare-metal kernel: M→S→U-mode, Sv39 paging, traps, syscalls, and an unprivileged user program under qemu |
| `inline-asm/` | glcc's inline asm: register operands, fixed registers, memory operands, `asm goto` |
| `triangle/` | a C++/SDL2 OpenGL triangle compiled with glcpp |
| `prism/` | prism shader dialect: C shaders compiled to the shader IR's ISA text with `-fprism --emit-isa` |
| `async/` | the `-fglcc-async` extension: a basic demo, twin infinite loops, and a multithreaded executor |

Each Makefile prefers the tool from the repo's build tree (`cargo build`)
and falls back to `glcc` or `glcpp` on `PATH`.

When GNU make is not installed, build the in-tree runner with
`cargo build -p glcc_make` and use `target/debug/glccmake path/to/Makefile
[target]` in place of `make` or `make <target>`.
