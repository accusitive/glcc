# AGENTS.md — working conventions & orientation guide for glcc

glcc is a C compiler written in Rust ("George Lewis's C Compiler"), with an
experimental C++ front end (glcpp, backed by a vendored EDG). Targets:
x86-64 Linux (SysV), x86-64 Windows (GNU/MinGW + MSVC), aarch64 Linux,
riscv64 Linux. Backend is a forked Cranelift
(`accusitive/wasmtime`, branch `inline-asm-prototype`), plus an optional
in-repo "native" machine-code backend. Not production quality — heavily
tested against external suites instead.

## Part 1 — Working conventions (unchanged)

### Comments
- Do not leave "chain of thought" comments, do not leave superfluous comments on code that is clear. when possible, rewrite code to be self documenting via clearer control flow, variable names, etc instead of leaving a comment. For truly complex scenarios where a comment is needed, be as clear/concise as possible while being technically accurate. Assume a human will be the main audience of the comemnt.

### Tests
- Tests that current fail but should work eventually are allowed and encouraged. Testing is not just for regressions, but also helps immensesly for building features.

### Verify constantly

- Run `cargo build` after every edit and run the tests pertinent to the
  change before finishing (the owning package, e.g. `cargo test -p
  glcc_frontend` or `cargo test -p glcc_make`). Small steps,
  always green. (Past mishaps came from batching too many edits between
  compiles.) CI runs the full workspace suite, so there is no need to
  run it locally.

  Building the C++ front end (crate `glcc_cxx`, binary `glcpp`) and
  with it EDG is opt-in via `--features cxx`:
  `cargo build -p glcc_cxx --features cxx` (or `cargo build --workspace
  --features cxx`). Plain workspace builds skip it.

### Error handling

- Parser/sema errors flow as `Result<T, CompileError>` internally, then
  emit via codespan (`Parser::emit` / `unwrap_diag`) and panic with the
  plain message. Keep panic-message prefixes stable: `#[should_panic]`
  tests match on substrings.
- Every AST struct carries a `span: Span` field, queried via `HasSpan`.
  Semantic keys (`Ty`, `DeclId`, `StructId`) stay spanless; their owners
  (`Binding`, `StructDef`) hold the spans. Enum nodes are covered by
  their parent struct's span.

### Architecture

- `parse.rs` produces owned AST; `Sema` owns entities (`decls`,
  `structs`, `bodies`, `inits`) keyed by ID. New cross-cutting passes
  (like `check.rs`) go in as `impl Sema` in their own module.
- `Ty` is a pure semantic type: no source positions inside (bounds are
  span-erased on lowering). Target assumptions (LP64, signed `char`)
  must be marked with comments where used.

### Boundaries

- Never run broad filesystem searches (no `find /`, no registry-wide
  greps). Stay inside the repo and `~/.cargo` for crate sources.
- In general, searches for compiler-related code should be contained to `crates`, we have a lot of c++ submodules that slows down rg
- `examples/` holds runnable demos, not tests: keep `make` and `make
  clean` working in every example (see `examples/README.md`).
- Be VERY careful and considerate when using git stashes. when possible avoid it entirely.

## Part 2 — Orientation guide

### 2.1 Repo layout at a glance

```
Cargo.toml          workspace root; package `glcc` is the driver binary
build.rs            stages runtime (glccrt) + headers into ~/.local/lib/glcc
src/                the glcc driver: `src/driver.rs` is a thin facade
                    re-exporting `src/driver/` (args, job, env, preprocess,
                    compile, backend, asm, link, edg, process, run, tests)
crates/             all pipeline crates (see 2.3)
tests/              external suite runners (c-testsuite, C++/EDG, sqlite, torture)
examples/           runnable demos with Makefiles (NOT cargo tests)
docs/               design docs (async ABI, EH plan, inline asm, EDG backend, ...)
rt/                 C runtime source (glccrt.c, glcc_async.c/h, softfloat/)
include/            glcc-owned std headers (stdarg.h, stddef.h, tgmath.h, ...)
tools/              shell test runners + build scripts (ctestsuite.bash, ...)
edg/                git submodule: EDG C++ front end (for glcpp)
nasm/               git submodule: reference source for the glasm tables
```

Submodule notes: `edg/` must be initialized to build glcpp
(`git submodule update --init edg`). `nasm/` is only needed to regenerate
the assembler tables (`tools/build-glasm-data.bash`); the generated
`crates/glasm_data/src/insns_gen.rs` is committed so normal builds never
need nasm.

### 2.2 The compilation pipeline

```
source.c
  │  1. Preprocess: glcc_pp (native, in-process, default)
  │     or `clang -E` (--pp=clang / GLCC_PP). Output: text with `# <n> "file"`
  │     linemarkers that the lexer maps back to original files.
  ▼
glcc_frontend: Lexer → Parser (parser+checker FUSED)
  │     AST allocated in a bumpalo arena; declarations checked during parse;
  │     errors accumulate in Parser::diagnostics (cap 10).
  │     Result: Sema { decls: Vec<Binding>, structs: Vec<StructDef>,
  │                    enums, bodies: HashMap<DeclId, FuncBody>,
  │                    inits: HashMap<DeclId, Initializer>, ... }
  │     Expressions live as checked `CheckedExpr` trees (explicit Convert
  │     nodes for every implicit conversion).
  ▼
glcc_lower_mir: CheckedExpr/Sema → glcc_mir (SSA IR with aggregate types)
  │     -O0 discipline: every param/local in a memory slot; Mem2Reg promotes
  │     later. Then glcc_mir::optimize(module, level) + verify_module.
  ▼
┌─ BACKEND A (production, `-fbackend=cranelift`; the `cranelift` feature):
│    glcc_lower_cl: MIR → Cranelift CLIF → object (cranelift-object)
│      + own .eh_frame emission (ehframe.rs), .init_array (initarray.rs),
│      quad-precision (F80/F128) software support (quad/),
│      inline asm via the wasmtime fork's `inline_asm` instruction
│      (asm_native.rs) or out-of-line wrapper functions (asm/mod.rs).
│    glcc_dwarf: LoweredDebug → DWARF (.debug_*) via gimli, appended to
│      the cranelift-object product.
│      (Both backends feed the same writer; native adds the sections to
│      its glasm module and anchors `DW_OP_fbreg` at the frame pointer.)
│
└─ BACKEND B (`-fbackend=native`, x86-64 Linux + Windows (MSVC and
     mingw), aarch64/ppc64/riscv64 Linux; the `native` feature, on by default):
     glcc_codegen: MIR → machine IR (machine.rs) → instruction selection
       (sel/, declarative Pattern tables) → regalloc2 register allocation
       (ra.rs) → frame layout (frame.rs) → x86-64 encoding (x64/)
       → ELF (or COFF on Windows) via glasm. No Cranelift involved.
       x86-64 carries F80/F128 as 16-byte Vec values and routes
       arithmetic/compare/conversion to helper libcalls
       (`__glcc_*tf3`, `__glccrt_f80_*`); aarch64/ppc64/riscv64 reject them.
       Inline asm lowers in place (asm/ planner + OpId::ASM pseudo-inst,
       template rendered post-RA and assembled by glasm; see
       docs/inline-asm.md).
  ▼
driver (src/driver/): object bytes + per-TU asm text (file-scope/naked
  asm, assembled in-process by glasm with -fintegrated-as) + Win64
  .pdata/.xdata (glcc_backend::winunwind) + __ptr32 narrow reloc patching
  → link via host cc / mingw gcc / MSVC link.exe, appending glccrt.
  `src/driver/backend.rs` resolves -fbackend=<name> through
  `glcc_backend::Registry`; the compilation pipeline itself is
  backend-agnostic.
```

Key IR convention: in MIR, aggregates are first-class (`Ty::Struct` with
layout baked in). In the Cranelift backend, every aggregate-typed value
lowers to the *address* of a stack slot; aggregate returns use a hidden
caller out-pointer.

### 2.3 Crate map

**Front end**

| Crate | What it is |
|---|---|
| `glcc_frontend` | The core: lexer, parser, sema, const eval, layout, `Target`, `LangOpts`, diagnostics. `no_std`-capable. Modules: `lexer.rs`, `span.rs`, `parse.rs` (~9.4k lines), `sema.rs`, `check/` (mod, atomic, sync, gnu, ia32, msvc, prototypes, plus the declarative `builtins/` catalog), `eval.rs`, `layout.rs`, `lang/`, `target/`, `ext/`, `diag/`, `dump.rs`. |
| `glcc_pp` | Native C preprocessor. `preprocess(source, filename, opts)`; expansion in `expand.rs` (blue paint rescan), `substitute.rs`, `tree.rs`; clang-matching predefines (`predefine.rs`) and include paths computed per-target. Corpus-tested against `clang -E`. |
| `glcc_cxx` | The `glcpp` binary (C++ flavor). Tiny main.rs; with `--features cxx` it installs `EdgOps` (FFI into EDG) into the root driver and runs `driver::run(args, Flavor::Cpp)`. |
| `edg-sys` | Raw FFI (`glcpp_edg_frontend*`) + build.rs that compiles the EDG front end into a static lib and stages its C++ runtime (`libC.a`). Only active under the `cxx` feature. `bridge/mir_gen_be.cpp` walks EDG IL and emits MIR text directly. |

**Middle / backends**

| Crate | What it is |
|---|---|
| `glcc_mir` | The middle IR: SSA with aggregate types, `FunctionBuilder`, `PassManager`, the pass suite in `passes/` (Mem2Reg, Sroa, Sccp, InstCombine, Inline, LoopUnroll/Vec, Slp, Licm, ...), coroutine lowering (`LowerCoroutines`), text parse/print (round-trip), verifier, debug records. |
| `glcc_lower_mir` | C → MIR lowering over `Sema`. `lower_translation_unit`; per-topic modules (expr, addr, data, init, atomic, complex, fp, vector, vla). Unimplemented features `todo!()` loudly. |
| `glcc_lower_cl` | MIR → Cranelift (production backend). `lower_module*` entry points; `abi/mod.rs` is the target/ABI brain (Arch/Os/Env, SysV vs WindowsFastcall, eightbyte classification, per-target va_list); `quad/` F128/F80 support; `asm/` + `asm_native.rs` inline asm; `ehframe.rs`; `initarray.rs`. Targets: x86-64 Linux/Win, aarch64, riscv64. |
| `glcc_codegen` | The native backend (Cranelift-free): MIR → machine IR → sel → regalloc2 → frame → encode → ELF (or COFF on Windows). Targets: x86-64 SysV, x86-64 Win64 (COFF, `-gnu` only; `x64/abi.rs` `Win64`), aarch64 Linux (AAPCS64; integer + F32/F64, `src/aarch64/`), and big-endian ppc64 Linux plus PS3 CellOS Lv-2 (ELFv1 descriptors; the PS3 flavor is ILP32 with 8-byte descriptors — see `docs/ps3.md`; integer + F32/F64, `src/ppc64/`). riscv64 Linux is RV64GC/LP64D psABI (`src/riscv64/`; compares materialize via `slt`, no conditional move or scaled addressing, `auipc`+`jalr` calls; soft-float `-mabi=lp64` objects accepted via `Arch::Riscv64Soft`; boots the tinyconfig kernel via `tools/kernel-test.bash --arch=riscv64`). Adding an x86-64 instruction = three table rows in `x64/tables.rs` (`Op`, `OPCODES`/`ENCODINGS`, `PATTERNS`); aarch64 is hook-driven (`aarch64/mod.rs`) with the opcode/slot table in `aarch64/tables.rs`. `-g` emits DWARF (`debug.rs`, shared `glcc_dwarf` writer) with frame-pointer-based variable homes (ELF only; COFF drops it). Itanium zero-cost EH (`.eh_frame`, `.gcc_except_table`, `DW.ref`) on x86-64 Linux and SEH (`.pdata`/`.xdata` wrapping the same LSDA, `__gxx_personality_seh0`) on Windows x86-64 (`eh.rs`); aarch64/ppc64 reject personalities. Win64 prologues probe every page of a frame larger than 4 KiB (Windows grows the stack only when the guard page is touched; one large `sub rsp` skips it). |
| `glcc_dwarf` | Backend-neutral DWARF emission from `LoweredDebug` records via gimli: `build_sections` returns section bytes plus by-name relocations; `emit_with_debug` appends them to an `object` product (Cranelift), while the native backend feeds them to glasm. |
| `glcc_backend` | The backend interface: object-safe `MirBackend`, `EmitOptions`, `Emitted`, and `Registry`; adapters for Cranelift (`cranelift.rs`), the native backend (`native.rs`), and the WebAssembly backend (`wasm.rs`, `-fbackend=wasm` for `wasm32-unknown-unknown`; Cranelift panics on that target), Win64 unwind emission (`winunwind.rs`), and the feature-gated `template` reference backend (`template.rs`, integer-only x86-64 SysV). The driver selects by name, so `-fbackend=<name>` is open to any registered backend; see `docs/backend-guide.md`. |
| `glasm` + `glasm_data` | Native assembler ported from nasm (x86-64 full; hand-written RV32/64, AArch64 and big-endian PowerPC64 core-integer/FP encoders), GAS/AT&T frontend (`gas.rs`), ELF output via the `object` crate and Win64 COFF (`coff.rs`). `glasm_data` holds the generated ~26k-line instruction table (committed) so it recompiles rarely. The RISC-V, AArch64 and PowerPC64 backends are differential-tested against GNU as / llvm-mc (`tests/riscv_diff.rs`, `tests/aarch64_diff.rs`, `tests/ppc64_diff.rs`); the aarch64, ppc64, and riscv64 backends drive `-fintegrated-as` for their targets. |
| `glcc_toolchain` | Host tool discovery: `find_clang()`, MSVC/Windows SDK layout (cfg(windows) gated). |

**Consumers / side projects**

| Crate | What it is |
|---|---|
| `glcc` (root) | Driver binary. Hand-rolled argv classifier (NOT clap — link order matters), actions: link/-c/-E/-M/-fsyntax-only/--emit-mir/--emit-full-mir plus prism's `--emit-isa`/`--emit-spirv`/`--emit-rsx`/`--emit-xenos`. Flags: `--target=`, `-std=`, `-O`, `-g`, `-fbackend=<name>`, `-fintegrated-as`, `-fglcc-async`, `-fprism`, `--pp=`, `--error-format=json`, `-###`. Code generators are cargo features: `native` (default) and `cranelift` (production, off by default); `-fbackend=<name>` resolves through `glcc_backend::Registry` and rejects a name this build does not contain. C++ path via `EdgOps` (enables `cranelift`). Links via host cc/mingw/MSVC + glccrt. 62 unit tests in `src/driver/tests.rs`. |
| `glcc_prism` | Shader backend: consumes optimized MIR (plus `Sema` for the shader interface) and emits PrismIR text and SPIR-V today; RSX and Xenos are planned. Not a `MirBackend` and never linked; selected by `-fprism` + `--emit-*`. |
| `glcc_explorer` | Godbolt-style inspector: C source → MIR + asm panels. CLI + HTTP server (feature `server`) + wasm32 cdylib (`tools/build-wasm.sh`) running the full pipeline in the browser. |
| `abi_probe` | ABI conformance prober ("executable specification" of the C ABI): compiles cases with glcc, harnesses with cc/zig, runs under qemu-user, diffs stdout. `cargo run -p abi_probe`. |
| `glcc_make` | GNU make-compatible makefile runner (`glccmake`), used to drive the repo and its examples without GNU make. Tested against GNU make's external suite via `tools/gnumake-tests.bash`. |

Dependency flow:

```
glcc_toolchain ─► glcc_pp ─► glcc_frontend ─► glcc_lower_mir ─► glcc_mir
                                                                   │
                 ┌─────────────────────────────────────────────────┤
                 ▼                                                 ▼
         glcc_backend::Registry                       glcc_prism, glcc_explorer
         ├─ CraneliftBackend ─► glcc_lower_cl ─► glcc_dwarf
         └─ NativeBackend ─► glcc_codegen ─► glasm
```

### 2.4 Key types & invariants to internalize

- **`Ty` (frontend)** vs **`mir::Ty`**: frontend `Ty` is target-independent
  and spanless (nominally keyed: `Struct(StructId)`, `Enum(EnumId)`); sizes
  come from `Sema::target`. `mir::Ty::Struct` is structural — C layout baked
  in at lowering time (`glcc_lower_mir/src/ty.rs`).
- **IDs**: `DeclId(u32)` indexes `sema.decls`; `StructId`/`EnumId` index
  `sema.structs`/`enums`. Forward-declared and completed `struct S` share
  one `StructId`. `Sema::bodies`/`inits` are keyed by `DeclId` and hold the
  *checked* forms.
- **Spans** are lexer line/col (NOT byte offsets); `byte_range`/`Parser::span_str`
  render them. `Sema::orig_lines` maps linemarker lines for DWARF.
- **Error flow**: `Result<T, CompileError>` → codespan emit → panic with
  stable message prefix (`#[should_panic]` tests depend on the substrings).
- **Targets**: eight frontend constants (`Target::X86_64`, `AARCH64`, `PS3`,
  `XENON`, `RISCV64`, `WINDOWS_X86_64`, `WINDOWS_X86_64_GNU`, `WASM32`); the Cranelift backend
  has its own `Target {Arch, Os, Env}` in `glcc_lower_cl/src/abi/mod.rs`
  and the native backend has `glcc_codegen`'s `Arch` — keep these in sync
  when adding a target.
- **`MirBackend`**: the "MIR → object" boundary
  (`crates/glcc_backend/src/lib.rs`). Implementations are stateless
  `Send + Sync` values registered in a `Registry`; the driver resolves
  `-fbackend=<name>` without matching on an enum. MIR consumers that do not
  produce linkable objects (`glcc_prism`, `glcc_explorer`)
  bypass this trait deliberately. New backends: `docs/backend-guide.md`.
- **Floats**: F32/F64 everywhere; `long double` is F80 on x86-64, F128 on
  aarch64/riscv64. The Cranelift backend carries F80/F128 as Clif `F128`
  with software support (`glcc_lower_cl/src/quad/` + `rt/softfloat/` +
  x87 asm in `rt/glccrt.c`); the native backend does the same on x86-64
  and aarch64 (16-byte Vec values, arithmetic/compare/conversion via
  `__glcc_*tf3`, `__glccrt_f80_*`, and the `__glccrt_*_i128`/`f128`
  wrappers in `rt/glccrt.c`). All F80/F128↔i128 and F80↔F128
  conversions are single-rounding (compiler-rt/libm) on SysV;
  Windows COFF still lacks the wrappers (scalar i128↔F128 panics
  there; the C path goes through the pass's exact limb helpers).
  Integer↔float conversion for wide integers is exact
  round-to-nearest-even in `glcc_mir`'s wide-int legalization
  (synthesized `__glcc_wide_to_*` helpers; no F64 accumulation).
  On ppc64 the native backend still rejects wide floats, and on
  riscv64 it rejects F128 entirely.
- **Runtime**: `rt/glccrt.c` (x87 f80, variadic trampolines, setjmp,
  quad trampolines) is compiled by root `build.rs` into
  `~/.local/lib/glcc/glccrt.o` (and `glccrt-win64.lib` / `glccrt-mingw.a`
  on Windows hosts; those two are compiled by glcc itself with
  `-fbackend=native -fintegrated-as`, so staging them needs neither
  Cranelift nor clang). The driver appends it unless `-nostdlib`. Headers
  in `include/` are staged next to it and shadow toolchain headers.
- **Inline asm**: two paths in glcc_lower_cl — blocks fitting the fork's
  `inline_asm` Clif instruction (x86-64, `asm_native.rs`) vs out-of-line
  wrapper functions emitted as assembler text (`asm/mod.rs`). The
  wasmtime fork (`accusitive/wasmtime`, branch `inline-asm-prototype`)
  exists specifically for this instruction.

### 2.5 How to build & test

```bash
cargo build                          # everything except EDG/C++; native backend only
cargo build --features cranelift     # + the production Cranelift backend
cargo build --workspace --features cxx   # + glcpp/EDG (needs edg/ submodule)
cargo test -p glcc_frontend          # per-crate tests live INSIDE each crate
cargo test --workspace --features glcc/cranelift   # includes Cranelift-backed tests
cargo run -p abi_probe               # ABI conformance matrix (needs zig, qemu-*)
./install.sh                         # stage runtime + headers (+ EDG libC.a)
```

External suites (shell-driven, not cargo):

- `tools/ctestsuite.bash` — c-testsuite (879 tests in `tests/single-exec/`),
  native x86-64 plus aarch64/riscv64 cross via `tools/zig-cc` + qemu-user.
  Current known failures tracked in `ctestsuite-failures.txt`.
- `tools/kernel-test.bash [--arch=x86_64|arm64]` — build the tinyconfig
  kernel with the native backend, boot it under QEMU to the freestanding
  PID 1 in `tests/kernel/` (raw-syscall checks: write, getpid, uname,
  open/read, pipe, mmap, brk, clock, fork/wait4, execve), and verify the
  `KERNEL-TEST-OK` marker. Needs `qemu-system-x86`/`qemu-system-arm`.
  Both arches are required in CI. Known anomaly left
  unasserted: monotonic `tv_sec` from `ktime_get_ts64` is garbage
  (its `wall_to_monotonic` copy reloads from the wrong stack slot)
  while realtime and `tv_nsec` are sane.
- `tools/kselftest.bash [--arch=arm64] [--targets="core pidfd ..."]` —
  upstream kselftest (`tools/testing/selftests` in the kernel tree):
  builds a curated binaries-only subset (core, membarrier, pidfd,
  sigaltstack, kcmp, ipc, mincore, size, timers subset, vDSO) as
  static cross-gcc binaries against a `--kselftest`-config glcc
  kernel (procfs/sysfs/tmpfs, futex/posix-timers, namespaces, SysVIPC,
  NET/UNIX, ...), packs them into an initramfs whose PID 1
  (`tests/kselftest/runner.c`) mounts the filesystems and execs each
  test runner.sh-style (exit 0 pass / 4 SKIP / other fail), and checks
  the `KSFT-RESULT` lines. Three tests are XFAIL — they expose live
  glcc kernel bugs (posix-timer signal delivery, pidfd poll on exec,
  mincore page-table-walk Oops) — and an XFAIL turning into a pass
  fails the suite so the list stays current. `vdso_test_correctness`
  is excluded outright: under the `ktime_get_ts64` bug it flips
  pass/fail between boots.
  `./x.py test kselftest` drives it (arm64 default; `--arch=x86_64`
  runs the same suite on the x86_64 kernel, 21 pass / 0 skip with the
  same XFAILs); both CI legs are required.
- `tests/cpp/run.sh` — EDG C++ end-to-end (~40 programs, output diffed
  against g++ when available; `xfail.txt`, XPASS detection).
- `tools/torture.bash` / `tests/run-llvm-cxx.sh` — gcc-c-torture / LLVM
  C++ suites (need the LLVM test-suite submodule in `tests/llvm-test-suite/`).
- `tools/gxx-testsuite.bash` — GCC's C++ testsuite (`g++.dg`). The suite is
  GPLv3+ and never vendored: `tools/gcc-testsuite-fetch.bash` downloads a
  checksum-verified release into `target/gcc-testsuite/`. Runs `dg-do
  run`/`compile` tests, evaluates target selectors and `-std=`, and skips
  directives it cannot reproduce (`dg-final`, warning matching, plugin/LTO/
  modules) plus subdirectories that ship their own `.exp` harness. `--list`
  previews selection; `--allow FILE` suppresses known failures
  (`gxx-testsuite-failures.txt` is generated, not committed).
- `tools/gas-testsuite.bash` — binutils' assembler testsuite (`gas/`) run
  differentially against glasm: each `*.s` is assembled by GNU `as` and by
  glasm (flags from the sibling `.d` `#as:` line go to GNU `as` only) and
  every section's bytes plus relocation tables must match. The suite is
  GPLv3+ and never vendored: the script downloads a binutils release into
  `target/binutils-testsuite/` (extracting only `gas/testsuite`) like
  `gcc-testsuite-fetch.bash`; `tools/gas-testsuite-allowlist.txt` tracks
  known glasm gaps (regenerate with `--gen-allowlist`;
  `gas-testsuite-failures.txt` is generated, not committed). Not the
  DejaGnu harness: `*.S` files, tests GNU `as` rejects (error cases and
  `.exp`-flagged tests), and 32-bit objects are skipped.
- `tests/sqlite/` — build SQLite amalgamation with glcc and run veryquick.
- `tools/pp-diff.bash` — differential preprocessor test vs `clang -E`.
- `tools/stage2.bash` — stage2 bootstrap probe: compiles EDG's own sources
  (`edg/src`, plus `edg/lib_src` minus the files the host runtime build also
  skips) with `glcpp` instead of the host C++ compiler. `frontend` mode is
  the useful one: every failure there is a glcpp/C++/native-backend bug.
  `bridge` mode compiles `crates/edg-sys/bridge/*.cpp`, the glue glcpp
  itself is built from. `runtime` compiles `edg/lib_src`, `link` compiles
  and archives the stage2 front end and bridge, then links a `glcpp-stage2`
  from both (`GLCPP_EDG_STAGE2_DIR` + `GLCPP_EDG_STAGE2_BRIDGE_DIR`);
  `STAGE2_HOST_BRIDGE=1` keeps the bridge on the host C++ compiler. `all`
  runs the three compile modes. On Windows the stage2 objects use the Itanium
  C++ ABI, so the link needs the `x86_64-pc-windows-gnu` Rust target, not
  the host MSVC one. Pointing `GLCPP` at the resulting binary repeats the
  `link` mode as stage3; stage2 and stage3 then agree object for object and
  `tools/stage2-compare.bash` checks that, which is the bootstrap fixpoint
  check (`docs/edg-mir-backend.md`).
- `./x.py` — the x.py-style driver over the build and test commands above:
  `build`, `check`, `test [suite ...]`, `bootstrap`, `install`, `fmt`,
  `clippy`, and `clean`. `./x.py bootstrap` runs stage1 -> stage2 -> stage3
  and the object comparison (`--stage 4` adds the Linux extra check,
  `--smoke` runs the C++ corpus with each stage). `./x.py test --cranelift`
  runs the workspace tests in both backend configurations, matching CI.

Testing conventions:

- Frontend/backend unit tests are `#[cfg(test)]` modules inside crate
  sources (e.g. `glcc_frontend/src/tests/mod.rs` is ~11k lines);
  `crates/glcc_backend/src/tests.rs` pins the backend interface (registry,
  options, and adapter smoke tests).
- `#[should_panic]` matches on message substrings — keep prefixes stable.
- Failing-but-should-pass tests are welcome (encode desired behavior).

### 2.6 Working patterns for common tasks

- **New C feature in the frontend**: usually touches
  `glcc_frontend/src/parse.rs` (AST + declaration parsing),
  `check/mod.rs` (or one of its family submodules), `eval.rs` (const
  folding), then `glcc_lower_mir` (lowering) and
  `glcc_lower_cl`/`glcc_codegen` if it needs codegen support. Update
  `docs/c-standard-audit.md` if it changes conformance.
- **New builtin**: add one row to the `BUILTINS` catalog
  (`glcc_frontend/src/check/builtins/mod.rs`); x86
  `__builtin_ia32_*` spellings go in `builtins/ia32.rs`. Reuse an existing
  `BuiltinClass` where possible. Implicit prototypes are served by
  `check/prototypes.rs`; new checking goes in `check_catalog_builtin`
  (`builtins/mod.rs`) or `check/gnu.rs`; lowering goes in
  `glcc_lower_mir/src/lower/builtin.rs` (see also `fp.rs`, `ia32.rs`).
- **New backend**: start from `crates/glcc_backend/src/template.rs` (the
  feature-gated `TemplateBackend` worked example), implement
  `glcc_backend::MirBackend` in an adapter module, add a
  feature/dependency in `crates/glcc_backend/Cargo.toml`, and register the
  value in `Registry::with_builtins`. A backend in a separate crate
  registers in `src/driver/backend.rs`'s `registry()`. Follow
  `docs/backend-guide.md`; the pipeline needs no changes.
- **New aarch64 feature in the native backend**: `crates/glcc_codegen/src/aarch64/` — opcode/slot rows in `tables.rs`, encoding in `enc.rs` (fixed 32-bit words; golden tests pin them to GNU as output), AAPCS64 in `abi.rs`, selection in `mod.rs`. Narrow (sub-32-bit) values keep garbage upper halves; signed uses canonicalize with sxtb/uxtb at the use site.
- **New x86-64 instruction in the native backend**: three table rows in
  `crates/glcc_codegen/src/x64/tables.rs` (`Op` enum + `OPCODES`/slots +
  `ENCODINGS` recipe); pattern selection in `PATTERNS` or `select_custom`
  in `x64/mod.rs`.
- **New MIR pass**: `glcc_mir/src/passes/`, register in
  `glcc_mir/src/optimize/mod.rs`'s `optimize()` pipeline; implement
  `FunctionPass`/`ModulePass`.
- **New target**: frontend `Target` constant (`glcc_frontend/src/target/`),
  `glcc_lower_cl::abi` (`Arch`/`Os`/`Env`, call conv, va_list), the
  `glcc_codegen` `Arch` for the native backend, glasm backend if the
  integrated assembler should work, runtime support in `rt/glccrt.c`, and
  driver link logic in `src/driver/{env,link}.rs`. Register the target's
  backend support through `MirBackend::supports`.
- **Wasm**: only `glcc_explorer` builds for wasm32 (`tools/build-wasm.sh`);
  the driver has no wasm codegen target. `[profile.wasm]` in the root
  Cargo.toml (panic=abort, small binary).

### 2.7 Design docs worth reading before related work

- `docs/architecture.md` — start here: pipeline, crate map, stable
  interfaces, invariants, and the "where do I change X?" cookbook.
- `docs/backend-guide.md` — the `MirBackend` contract, registry/`-fbackend=`
  resolution, MIR guarantees, text output via glasm, and a skeleton backend.
- `docs/embedding.md` — embedding a single crate: feature flags that gate
  backends and the assembler tables (`glasm/text-asm` →
  `glcc_codegen/inline-asm` → `glcc_backend`/`glcc`), plus the Rust
  embedding examples under `examples/`.
- `docs/README.md` — the full documentation index and reading order.
- `docs/async-abi.md` — the `-fglcc-async` stackless coroutine ABI
  (`__attribute__((async))`, `_Future(T)`, `__builtin_await`; lowering in
  `glcc_mir/src/coroutine/`, runtime in `rt/glcc_async.c`).
- `docs/edg-mir-backend.md` — how EDG IL lowers to MIR text
  (`edg-sys/bridge/mir_gen_be.cpp`), replacing the generated-C round trip.
- `docs/eh-plan.md` — Itanium zero-cost EH design
  (implemented in `glcc_lower_cl/src/ehframe.rs`).
- `docs/inline-asm*.md` — inline asm design, implementation plan, and a
  catalogue of what the gcc-c-torture asm tests need.
- `docs/c-standard-audit.md` — ISO C conformance status (C99–C2y).
- `docs/ci-plan.md` — what CI runs (Linux x86-64/AArch64, Windows) and why.
- `docs/kernel-bringup.md`, `docs/kernel-blockers.md` — state of the native
  backend against a real Linux kernel build.
- `docs/prism-plan.md` — the prism shader language/backend design (PrismIR,
  SPIR-V/RSX/Xenos) and remaining phases; `glcc_prism` is the model for a
  non-object MIR consumer.
- `docs/vector-size-plan.md`, `docs/xmm-native-asm-plan.md` — current
  work plans (GNU vector extensions; xmm constraints in native inline asm).
- `docs/plans/` — archived session plans and handoffs.
- `examples/README.md` — the demo Makefile conventions.
