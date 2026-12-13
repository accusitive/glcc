# rustc_codegen_glcc

`crates/rustc_codegen_glcc` is a rustc codegen backend — the same
role `rustc_codegen_cranelift` plays for Cranelift — that lowers
rustc's monomorphized MIR to glcc's MIR (`glcc_mir`), optimizes and
verifies it with the shared pipeline, and emits objects through
glcc's native backend (`glcc_backend::NativeBackend` →
`glcc_codegen` → `glasm`).

```
rustc (nightly, rustc_private)
  │  -Zcodegen-backend=librustc_codegen_glcc.so
  ▼
rustc_codegen_glcc: rustc MIR ──► glcc_mir ──► glcc_mir::optimize ──► verify
  │
  ▼  glcc_backend::NativeBackend::emit
object (.o) ──► rustc's default linker step (link_binary)
```

## Building and using

The crate is **not** a member of the glcc workspace (it has its own
empty `[workspace]` table and is listed in the root `exclude`):
`rustc_private` crates can only be built with the nightly toolchain
whose libraries they dlopen into, exactly like
`rustc_codegen_cranelift`. There are no `rustc_*` Cargo
dependencies — with `#![feature(rustc_private)]` rustc supplies the
sysroot crates as implicit externs.

```bash
cd crates/rustc_codegen_glcc
cargo build                        # needs a nightly rustc active
rustc -Zcodegen-backend=$PWD/target/debug/librustc_codegen_glcc.so \
    --crate-type cdylib -C panic=abort lib.rs
```

The backend reports itself as `"glcc"`. Supported targets today:
x86_64/aarch64/riscv64 Linux (`Target::X86_64`/`AARCH64`/`RISCV64`
in glcc terms); anything else is rejected up front.

## How translation works

Unlike `rustc_codegen_cranelift`, this backend does not implement
`rustc_codegen_ssa`'s builder traits (`BuilderMethods`, …). It
implements only `CodegenBackend` (`name`/`init`/`target_cpu`/
`codegen_crate`/`join_codegen`) and walks rustc MIR itself
(`src/mir.rs`), which keeps the moving surface small while the
supported subset grows:

- **Types** (`src/ty.rs`): layout-driven mapping from rustc
  `TyAndLayout` to `glcc_mir::Ty`. Scalars/pairs come from
  `BackendRepr`; aggregates from the layout's field shape with the
  layout's own offsets. Multi-variant enums become a synthetic
  struct: field 0 is the tag for `Direct` encodings; for `Niche`
  encodings (e.g. `Option<&T>`) there is no tag field and the tag
  lives inside the untagged variant's niche field — variant fields
  are appended per variant at their layout offsets, and
  `mir.rs` computes the same synthetic indices for projections,
  `SetDiscriminant`, and `Discriminant`.
- **Locals**: every rustc local gets a memory slot (`Alloca`) in
  the glcc entry block; parameters are homed into slots on entry.
  This is glcc's existing `-O0` discipline, so `glcc_mir::optimize`
  (Mem2Reg etc.) promotes locals back to SSA afterwards — the
  translator builds no phis and every rustc basic block maps 1:1
  to a glcc block.
- **Places**: projections (`Deref`/`Field`/`Index`/`ConstantIndex`/
  `Downcast`/…) evaluate to addresses; fat-pointer derefs extract
  field 0, and unsized references are materialized as
  `{address, metadata}` pairs with metadata tracked through
  projections (`Placed::meta`).
- **Constants/allocations**: `ConstValue`s and allocation graphs
  (`tcx.global_alloc`, provenance relocations) become glcc
  globals with `DataReloc`s, mirroring cg_cl's `constant.rs`.
- **Calls**: direct, indirect, and extern calls go through the
  rustc `FnAbi` mapped to a glcc `Signature` (ZST args drop out;
  aggregate placement/returns are glcc's backend's job, including
  hidden-pointer returns). `#[track_caller]`'s implicit
  `&Location` argument is dummy-filled.
- **Codegen units** are ignored: the whole crate is emitted as one
  glcc module/object (`CompiledModules` with a single entry), and
  `join_codegen` hands it to the default `link_binary`.

Unsupported constructs fail with a
`rustc_codegen_glcc: unsupported: …` fatal naming the construct
rather than silently mis-lowering.

## Debugging hooks

- `GLCC_DUMP_MIR=1` — dump pre-optimization glcc MIR to stderr
  (and the optimized module when verification fails).
- `GLCC_OPT=off|0|1|2` — override the glcc optimization level
  (the default maps rustc's `-Copt-level` onto glcc's).

## Status

Working end-to-end today (see the smoke test below): a `#![no_std]`
cdylib with scalars, floats, structs/tuples, enums (Direct and
niche), arrays/slices and slice iteration, statics, string
literals, function pointers, recursion, linked lists, and checked
arithmetic at both `-O0` and `-O2`.

**std binaries work** (with `-C link-arg=-no-pie` — see gaps):
synthesized `main` shim calling `std::rt::lang_start`, libc-backed
allocator shim (`__rust_alloc` & friends under their real mangled
names), `panic=unwind` via landing pads (`Invoke`/`Resume`,
`rust_eh_personality`, `catch_unwind` intrinsic with a catch-all
pad), `dyn Trait` (vtable allocation/unsizing incl. supertrait
upcasts, virtual calls), closures as values, TLS statics, atomics,
the portable-SIMD intrinsic family, and rlibs usable downstream.

Known gaps, roughly in the order they will bite:

- **PIE executables**: objects carry absolute data relocations
  (vtables/statics), which rust-lld rejects in PIE links. Until
  glasm emits PIC data relocations (RELATIVE/GOT), pass
  `-C link-arg=-no-pie` for executables (cdylibs are unaffected).
- **Panic messages**: `Assert` failures go to an `unreachable`
  block (bounds/overflow checks become UB on failure, like the
  precondition-check helpers we elide), and panics originating in
  our code unwind through our frames but the panic *payloads*
  (messages/locations) are produced by std's machinery as usual.
  `UnwindTerminate` lowers to `abort` rather than
  `panic_abort`'s message path.
- **Closures/coroutines**: closure values and Fn* shims are
  supported; coroutine bodies (`Yield`, async) are rejected.
  Coroutine lowering is out of scope.
- **Inline asm**: rejected (glcc has two inline-asm paths for C;
  the Rust one needs `asm!` operand/planner work).
- **i128 arithmetic**: the translator lowers it (sign/carry
  overflow logic, widening below 64 bits), but the native backend
  currently rejects several 128-bit scalar shapes; those surface
  as a clean `backend failed: …` fatal (emit is wrapped in
  `catch_unwind` at the `MirBackend` boundary).
- **LTO/incremental/debuginfo**: LTO is warned about and ignored;
  incremental work products are empty; DWARF is not emitted
  (the `debug` emit option is passed through but glcc MIR debug
  records are not populated from rustc MIR yet).

## Testing

```bash
crates/rustc_codegen_glcc/tests/smoke/run.sh
```

builds the backend, compiles the no_std cdylib in
`tests/smoke/lib.rs` at `-Copt-level=0` and `2`, links the C
harness in `tests/smoke/main.c` against it, and checks ~35
exported functions. The crate the script compiles must be built
with a rustc whose version matches the backend dylib (same
toolchain), which is why this lives outside the workspace build.

`tests/std_smoke/run.sh` does the same for a `std` binary
(`tests/std_smoke/main.rs`: dyn dispatch, closures, `HashMap`,
iterators, `Box<dyn Iterator>`) at `-O0`/`-O2` ×
`panic=abort`/`unwind`, requiring exit code 0.
