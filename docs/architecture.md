# glcc architecture — start here

glcc is a C compiler written in Rust, with an experimental C++ front end
(`glcpp`, backed by a vendored EDG). It is not production quality; it is
tested heavily against external suites instead. This document is the shortest path from
"what is this tree?" to "I know where to change it."

Related reading:

- [docs/README.md](README.md) — the full documentation index and reading order.
- [docs/backend-guide.md](backend-guide.md) — how to add a code generator.
- [../AGENTS.md](../AGENTS.md) — repo conventions before editing code.

## What glcc is

A GCC-shaped driver (`glcc`) over a shared compiler pipeline, plus a native
backend that does not use Cranelift. The driver supports these targets:

| Target | `--target=` spelling | ABI / data model | Cranelift | native |
|---|---|---|---|---|
| x86-64 Linux | `x86_64-unknown-linux-gnu` | System V, LP64 | yes | yes |
| x86-64 Windows | `x86_64-pc-windows-msvc`, `x86_64-pc-windows-gnu` | Microsoft x64, LLP64 | yes | mingw (`-gnu`) |
| AArch64 Linux | `aarch64-unknown-linux-gnu` | AAPCS64, LP64 | yes | yes |
| RISC-V 64 Linux | `riscv64gc-unknown-linux-gnu` | LP64D (psABI) | yes | no |
| PowerPC64 Linux | `powerpc64-unknown-linux-gnu` | ELFv1, big-endian, PS3-era 2.02 + AltiVec | no | yes |

`--target=` takes exactly these Rust triples; no short names or
aliases. C++ compilation declines `x86_64-pc-windows-msvc` (use
`x86_64-pc-windows-gnu`).

The C++ path needs the `edg/` submodule and the `cxx` feature. The native
backend is the small default (no Cranelift dependency); Cranelift is the
production backend and the only one that currently emits RISC-V and
F80/F128 code. The native backend also emits Windows x86-64 COFF objects
against the mingw-w64 toolchain (Win64 calling convention, Itanium-style
SEH through `__gxx_personality_seh0`; the MSVC flavor stays Cranelift-only)
and big-endian PowerPC64 ELFv1 objects (PS3-era PowerPC 2.02 + AltiVec;
integer division goes through the libgcc `__divdi3` family).

## The pipeline

```
 source.c / source.cpp / .mir
        │
        │  C: glcc_pp (native, default) or `clang -E`
        │  C++: EDG cpfe → MIR text (default) or generated C
        ▼
 glcc_frontend: Lexer → Parser + checker
        │   AST in a bumpalo arena; checked during parse
        │   errors accumulate in Parser::diagnostics
        ▼
 Sema { decls, structs, enums, bodies, inits, target, ... }
        │   glcc_lower_mir::lower_translation_unit
        ▼
 glcc_mir::Module  (SSA with first-class aggregate types)
        │   LowerCoroutines → optimize(level) → verify_module
        ▼
 verified glcc_mir::Module
        ├─ glcc_backend::MirBackend
        │    ├─ CraneliftBackend → glcc_lower_cl → Cranelift → object
        │    ├─ NativeBackend    → glcc_codegen → glasm → ELF / COFF
        │    └─ TemplateBackend  → glasm → ELF (x86-64 SysV subset)
        ├─ glcc_prism::emit → PrismIR → .isa / SPIR-V (RSX, Xenos planned)
        └─ direct consumers: glcc_explorer
        ▼
 driver (src/driver/): object bytes + per-TU assembler text
        │   Win64 .pdata/.xdata, __ptr32 relocations, DWARF
        ▼
 host link driver (cc / mingw gcc / MSVC link.exe) + glccrt
        ▼
 executable, shared object, or archive
```

Notes:

- **C preprocessing** is in-process by default (`glcc_pp`); `--pp=clang` or
  `GLCC_PP` selects `clang -E`. Both paths emit line markers the lexer maps
  back to original files.
- **Parsing and checking are fused.** `Parser` writes entities into `Sema`
  as it parses; there is no separate checked-AST pass between them.
- **MIR is the language boundary.** C and C++ (via EDG's MIR text) lower to
  `glcc_mir::Module`. The driver's pipeline optimizes and verifies the module
  before any code generator sees it.
- **C++ has two paths.** By default EDG's `mir_gen_be` emits MIR text, which
  `glcc_mir::parse_module` consumes; `GLCPP_EDG_BACKEND=cgen` keeps the
  legacy generated-C path for debugging.
- **Prism is not an object backend.** `-fprism` compiles a C shader subset
  through the same frontend and MIR pipeline, then `glcc_prism` consumes the
  MIR directly and emits shader artifacts. See
  [../prism-plan.md](../prism-plan.md).

## Crates

| Group | Crate | Role |
|---|---|---|
| Front end | `glcc_frontend` | Lexer, fused parser/checker, `Sema`, constant evaluation, target layout, diagnostics. The builtin catalog lives in `src/check/builtins/`. |
| Front end | `glcc_pp` | Native C preprocessor: macro expansion, include search, clang-matching predefines; differential-tested against `clang -E`. |
| Front end | `glcc_cxx` | The `glcpp` binary. With `--features cxx` it installs `EdgOps` into the root driver and runs it in `Flavor::Cpp`. |
| Front end | `edg-sys` | Raw FFI to EDG's `cpfe`, plus `bridge/mir_gen_be.cpp`, which walks EDG IL and emits MIR text. Only active under `cxx`. |
| Middle | `glcc_lower_mir` | Checked `Sema` → MIR. Deliberately `-O0` shaped: params and locals live in memory slots; `Mem2Reg` promotes later. |
| Middle | `glcc_mir` | Language-agnostic SSA IR with aggregate types, the optimization pass suite, coroutine lowering, verifier, debug records, and text parse/print. |
| Backends | `glcc_backend` | The `MirBackend` trait, `EmitOptions`, `Emitted`, and `Registry`; adapters for Cranelift and the native backend, plus Win64 unwind emission and a feature-gated `template` reference backend (integer-only x86-64). |
| Backends | `glcc_lower_cl` | MIR → Cranelift CLIF. Owns the target/ABI logic (`abi/`), F80/F128 software support (`quad/`), inline asm, `.eh_frame`, and `.init_array`. |
| Backends | `glcc_codegen` | The Cranelift-free native backend: MIR → machine IR → selection → regalloc2 → frame layout → encoding → ELF. x86-64, AArch64, and big-endian PowerPC64 Linux. Itanium zero-cost EH (`.eh_frame`, `.gcc_except_table`, `DW.ref` slots) on x86-64 Linux. |
| Backends | `glcc_dwarf` | Backend-neutral DWARF emission from `LoweredDebug` records via gimli; used by both object backends. |
| Backends | `glasm`, `glasm_data` | Native assembler ported from nasm. Full x86-64, hand-written AArch64 and RISC-V encoders, GAS/AT&T front end, ELF output (PowerPC64 ELF output only; its GAS frontend is not implemented). `glasm_data` holds the committed generated instruction table. |
| Consumers | `glcc` (root) | The driver binary and its integration tests. `src/driver.rs` is a facade over `src/driver/{args,job,env,preprocess,compile,backend,asm,link,edg,process,run,tests}.rs`. |
| Consumers | `glcc_prism` | Shader backend: MIR (plus `Sema` for the shader interface) → PrismIR → `.isa` text and SPIR-V today; RSX and Xenos are planned. Never links an executable. |
| Consumers | `glcc_explorer` | Godbolt-style inspector: source → MIR + assembly, CLI/HTTP/wasm32. Consumes MIR directly. |
| Consumers | `abi_probe` | ABI conformance prober: compiles cases with glcc, harnesses with the host compiler, runs under qemu-user, diffs output. |
| Consumers | `glcc_make` | GNU make-compatible makefile runner (`glccmake`): parser, expander, implicit-rule resolver, and recipe runner used by the examples and the GNU make compatibility suite. |
| Support | `glcc_toolchain` | Host tool discovery: clang, MSVC/Windows SDK layout; used by preprocessing and driver build steps. |

## Three stable interfaces

### 1. The checked `Sema`

`glcc_frontend::sema::Sema` is the frontend's output. It owns the entities
that later phases address by ID:

- `decls: Vec<Binding>` — variables, functions, typedefs, tags.
- `structs: Vec<StructDef>`, `enums: Vec<EnumDef>`.
- `bodies: HashMap<DeclId, FuncBody>` — checked function bodies.
- `inits: HashMap<DeclId, Initializer>` — checked object initializers.
- `target: Target` — every size, alignment, and representation decision.

Expressions in `Sema` are checked `CheckedExpr` trees with explicit `Convert`
nodes for every implicit conversion, so later phases never re-derive
conversions. `glcc_lower_mir` and `glcc_prism` both consume this form.

### 2. The language-agnostic `glcc_mir::Module`

`glcc_mir::Module` is the compiler's stable middle. It holds:

- `funcs: IndexVec<Func, Function>` — SSA functions with blocks, block
  parameters, instructions, and terminators.
- `globals`, `externs` — definitions and declarations with linkage and types.
- `init_funcs` — constructors that an object backend must place in
  `.init_array` (or the target equivalent).
- `files`, `debug_types`, and per-function debug records.

The module is verified (`glcc_mir::verify::verify_module`) after the
lowering/optimization pipeline. It can be optimized with
`glcc_mir::optimize` / `optimize_with`, printed with
`glcc_mir::display::dump_module`, and parsed back from text with
`glcc_mir::parse_module`.

### 3. `glcc_backend::MirBackend`

`glcc_backend::MirBackend` is the "MIR → object file" contract. It is
object-safe, stateless (`emit(&self)`), and selected by name from a
`Registry`. The driver's `src/driver/backend.rs` resolves
`-fbackend=<name>`, checks `supports`, builds `EmitOptions`, and calls
`emit`. See [docs/backend-guide.md](backend-guide.md) for the full contract.

Not every MIR consumer is a `MirBackend`: `glcc_prism` and `glcc_explorer`
consume MIR directly because they do not produce linkable objects. That
distinction is intentional.

## Invariants a newcomer must internalize

1. **Frontend `Ty` is spanless and target-independent.** It is a pure
   semantic type: nominally keyed (`Struct(StructId)`, `Enum(EnumId)`), with
   no source positions. Sizes, alignments, and `sizeof` come from
   `Sema::target`.
2. **MIR `Ty` has layout baked in.** `mir::Ty::Struct` is structural:
   field offsets, sizes, and integer widths are final when lowering produces
   MIR. A backend must not consult the frontend `Target` for layout.
3. **MIR aggregates are first-class.** Structs and arrays exist as SSA
   values (`InsertValue`, `ExtractValue`, aggregate loads/stores/calls).
   Backends may lower them however they like; the Cranelift convention is
   that every aggregate value is the address of a stack slot, and aggregate
   returns use a hidden caller out-pointer.
4. **IDs index `Sema`.** `DeclId` indexes `decls`; `StructId`/`EnumId` index
   `structs`/`enums`. A forward-declared and a completed `struct S` share one
   `StructId`. `bodies` and `inits` are keyed by `DeclId` and hold the
   checked forms.
5. **Target identity is split.** The frontend has `Target { Arch, Os, Env }`
   constants; the Cranelift backend has its own `Target` in
   `glcc_lower_cl/src/abi/mod.rs`; the native backend has `glcc_codegen`'s
   `Arch`. Keep them in sync when adding a target. `glcc_backend` re-exports
   the frontend `Target` so backend authors only handle one type.
6. **Errors flow outward, then panic with a stable message.** Frontend
   errors are `Result<T, CompileError>`, rendered through codespan and
   re-raised with a stable prefix that `#[should_panic]` tests match.
   Backends return `Result<_, BackendError>` (a `String`); the driver renders
   `glcc: error: <backend>: <message>`. Panics are backend bugs, not
   diagnostics.
7. **The driver orchestrates; it does not define semantics.** A new backend
   or pass should not require driver surgery. If it does, check whether the
   `Registry` or the pass list is the right extension point first.

## Where do I change X?

| Goal | Start here | Also touch / notes |
|---|---|---|
| Add a C language feature | `glcc_frontend/src/parse.rs` (AST + declarations) | `src/check/` (especially `check/mod.rs`), `src/eval.rs`, `src/layout.rs`; then `glcc_lower_mir` and a backend if codegen is needed. Update `docs/c-standard-audit.md`. |
| Add a builtin or intrinsic | Add one row to `BUILTINS` in `glcc_frontend/src/check/builtins/mod.rs` | x86 spellings go in `builtins/ia32.rs`. Reuse an existing `BuiltinClass` if possible. Implicit prototypes are served by `check/prototypes.rs`; new checking goes in `check_catalog_builtin` (`builtins/mod.rs`) or `check/gnu.rs`; lowering goes in `glcc_lower_mir/src/lower/builtin.rs` (or `fp.rs`, `ia32.rs`). |
| Add a MIR pass | `glcc_mir/src/passes/` | Implement `FunctionPass` or `ModulePass`; register it in `glcc_mir/src/optimize/mod.rs`'s pipeline. Add tests in the pass module. |
| Add a code generator | `crates/glcc_backend/src/template.rs` (worked example) and `lib.rs` (`MirBackend`) | Adapter module, Cargo feature, and registration in `Registry::with_builtins` (or `src/driver/backend.rs`'s `registry()`). Read [docs/backend-guide.md](backend-guide.md). |
| Add a target | `glcc_frontend/src/target/mod.rs` (`Target` constant) | `glcc_lower_cl/src/abi/mod.rs` (calling convention, va_list), `glcc_codegen/src/` (native `Arch`), `glasm` if the integrated assembler should support it, `rt/glccrt.c`, and `src/driver/{env,link}.rs`. |
| Touch the driver | `src/driver/args.rs` (flag parsing), `job.rs` (option model), `run.rs` (dispatch) | `compile.rs` for the pipeline, `backend.rs` for backend selection, `asm.rs` for assembler text, `link.rs` for link lines. Keep `src/driver.rs`'s re-exports stable. |
| Add an x86-64 instruction (native) | `crates/glcc_codegen/src/x64/tables.rs` | Three rows: `Op`, `OPCODES`/`ENCODINGS`, `PATTERNS`; selection fallback in `x64/mod.rs`'s `select_custom`. Add a golden/encoding test. |
| Add an AArch64 instruction (native) | `crates/glcc_codegen/src/aarch64/tables.rs` | Opcode/slot row, encoding in `aarch64/enc.rs`, AAPCS64 placement in `aarch64/abi.rs`, selection in `aarch64/mod.rs`. Golden tests pin encodings to GNU as. |
| Add a prism target | `crates/glcc_prism/src/` (`ir.rs`, `isa.rs`, `spirv.rs`) | Driver action in `src/driver/{job,args,run,compile}.rs`; document profile constraints in `prism-plan.md`. |
| Change the C runtime or headers | `rt/glccrt.c`, `rt/glcc_async.c/h`, `include/` | Root `build.rs` stages them; `./install.sh` installs under `~/.local/lib/glcc`. |

## First-hour tour

Build the default (native) compiler, then optionally add Cranelift:

```sh
cargo build
cargo build --features cranelift       # production backend, RISC-V/EH
```

The C++ front end is opt-in and needs the EDG submodule:

```sh
git submodule update --init edg
cargo build --workspace --features cxx
```

Compile and run a hello world with the build-tree binary:

```sh
cat > /tmp/hello.c <<'EOF'
#include <stdio.h>
int main(void) { printf("hello, glcc\n"); return 0; }
EOF
./target/debug/glcc /tmp/hello.c -o /tmp/hello
/tmp/hello
```

Run targeted tests while you work. Per-crate tests live inside the crates:

```sh
cargo test -p glcc_frontend
cargo test -p glcc_mir
cargo test -p glcc_backend
cargo test -p glcc                 # driver integration tests
cargo test --workspace --features glcc/cranelift
```

Inspect MIR. `-O0` shows the raw lowering; `-O2` shows the pipeline after
optimization:

```sh
./target/debug/glcc -O0 --emit-mir /tmp/hello.c
./target/debug/glcc -O2 --emit-mir /tmp/hello.c
./target/debug/glcc -O2 --emit-full-mir /tmp/hello.c   # source locations per instruction
```

See a non-CPU target. Prism compiles a shader subset to its own IR and SPIR-V:

```sh
make -C examples/prism show
./target/debug/glcc -fprism -O1 --emit-isa examples/prism/vs.c -o /tmp/vs.isa
./target/debug/glcc -fprism -O1 --emit-spirv examples/prism/vs.c -o /tmp/vs.spv
```

Run the runnable demos (they prefer the build tree and fall back to an
installed `glcc`):

```sh
make -C examples/hello run
```

For the broader test suites (c-testsuite, SQLite, C++, torture), see
`tools/` and [docs/ci-plan.md](ci-plan.md). For the "where do I start
reading?" answer, see [docs/README.md](README.md).
