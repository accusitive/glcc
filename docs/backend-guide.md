# Writing a glcc backend

This is the practical guide to adding a code generator to glcc. It assumes
you have read [docs/architecture.md](architecture.md) and know that MIR
(`glcc_mir::Module`) is the language-independent input.

The short version: implement `glcc_backend::MirBackend`, register the value,
and `-fbackend=<name>` can select it. The rest of this document is the
contract and the sharp edges.

## The boundary

```
glcc_mir::Module ──► MirBackend::emit(EmitOptions) ──► Emitted { object, asm }
```

`glcc_backend` defines the trait, the option/result types, and a `Registry`.
The in-tree adapters are:

- `CraneliftBackend` (`crates/glcc_backend/src/cranelift.rs`, feature
  `cranelift`) — MIR → `glcc_lower_cl` → Cranelift → object, with the
  driver's historical `.eh_frame`, `.init_array`, Win64 unwind, and
  `__ptr32` patchups.
- `NativeBackend` (`crates/glcc_backend/src/native.rs`, feature `native`) —
  MIR → `glcc_codegen` → ELF.
- `TemplateBackend` (`crates/glcc_backend/src/template.rs`, feature
  `template`) — the integer-only x86-64 System V reference backend. It is
  the worked example: slot-based codegen, SysV integer calling convention,
  text assembled through `glasm`, and clear errors for everything outside
  its subset. Off by default; `-fbackend=template` when enabled.
- `WasmBackend` (`crates/glcc_backend/src/wasm.rs`, feature `wasm`, on
  by default) — MIR → WebAssembly binary module for the
  `wasm32-unknown-unknown` ILP32 target: one linear memory (globals,
  then a down-growing stack, then a bump heap), wasm's own calling
  convention with aggregates by pointer, a state-dispatch lowering
  of MIR block parameters, elementwise vectors over frame slots,
  `.init_array` constructors run from a start function, and
  synthesized `malloc`/`calloc`/`realloc`/`free` (free-list heap),
  WasmGC heap types (`Ty::WasmGcStruct`/`WasmGcArray`/`WasmGcRef`
  with `WasmGc*` instructions; other backends panic on them),
  and `strlen`/`memcpy`-family helpers. With
  `EmitOptions::wasm_import_memory`/`wasm_import_globals`/
  `wasm_import_table`/`wasm_data_base` (driver flags
  `--wasm-import-memory`, `--wasm-import-globals`,
  `--wasm-import-table`, `--wasm-data-base=N`) a module instead
  imports `env.memory`, the function table, and the stack/heap
  globals and lays its data out at the given base, so separately
  compiled modules can share one memory/stack/heap/table when
  instantiated in dependency order by the host (see the
  `gc_link_demo_modules` and `link_demo_shared_table` tests in
  `wasm.rs` for runnable two-module demos: generate both modules
  with `GLCC_GC_DEMO_DIR` set, then instantiate the runtime first
  and wire its exports into the app's imports).
  GC types carry a nominal identity (`id` field, 0 = anonymous):
  distinct ids keep layout-identical heap types apart for
  `ref.test`/`ref.cast`, the operations a JVM-style JIT needs for
  `instanceof`/`checkcast`. `array.init_data`/`array.init_elem`
  bulk-initialize arrays from passive segments. Pattern-match
  branches use the `BrOnCast` terminator (`br_on_cast`/
  `br_on_cast_fail`; the target edge's first argument is the
  tested reference, refined to the tested heap type), lowered by
  the wasm backend to `ref.test` + dispatch branch; the native
  and Cranelift backends panic on it. GC types and instructions
  round-trip through MIR text (`wasm.gc.struct@7<i32,i64>`,
  `wasm.gc.array.new @3 i32 %init %len`, ...; `@` because `#`
  starts a comment), and the MIR verifier checks `struct.new`
  arity, struct field bounds, and heap-type sanity.
  The object is already a final module (no linker step; the driver
  copies it to `-o`). Cranelift has no WebAssembly lowering and
  panics on this target; the explorer page instantiates its output
  with `WebAssembly.instantiate` and calls the exports in-browser.

No adapter is privileged by the interface. A new backend is another
`MirBackend` value.

## The trait contract

From `crates/glcc_backend/src/lib.rs`:

```rust
pub trait MirBackend: Send + Sync {
    fn name(&self) -> &'static str;
    fn supports(&self, target: &Target) -> bool;
    fn emit(&self, module: &Module, options: &EmitOptions) -> Result<Emitted, BackendError>;
    fn takes_asm_prefix(&self) -> bool { false }
}
```

| Method / type | Contract |
|---|---|
| `name()` | Stable spelling used by `-fbackend=` and `Registry::find`. Registering the same name twice panics. |
| `supports()` | Pre-flight answer: can this backend emit an object for `Target`? Must agree with `emit`, which must reject the same unsupported targets with an error. Do not return `true` and then panic. |
| `emit()` | Lower every function, global, and declaration the module defines, with the requested linkage and symbol names, and return a complete object image. `&self` and `Send + Sync`: a backend is stateless across calls or synchronizes its own caches. |
| `takes_asm_prefix()` | Opt-in for the translation unit's file-scope/naked assembler text. If `true`, the driver passes that text in front of the `Emitted::asm` the backend returns. Object-only backends leave it `false`; the driver keeps file-scope asm on its separate `.s` path. |
| `BackendError` | A `String`, already phrased for the user. The driver renders `glcc: error: <name> backend: <message>`. Start with a lowercase clause and omit the backend prefix. |

Panics are bugs, not diagnostics. Malformed MIR should have failed
`glcc_mir::verify::verify_module` before reaching a backend; an unsupported
construct should be `Err`. (The in-tree adapters mirror historical driver
behavior and panic on impossible internal states; that is compatibility, not
the contract.)

## `EmitOptions` and `Emitted`

```rust
pub struct EmitOptions {
    pub target: Target,       // glcc_frontend::target::Target, re-exported
    pub debug: bool,          // emit DWARF / debug metadata
    pub pic: bool,            // position-independent code
    pub opt_level: OptLevel,  // backend machine-level tuning
}

pub struct Emitted {
    pub object: Vec<u8>,      // complete ELF or COFF image
    pub asm: String,          // GAS/AT&T text, or empty
}

pub type BackendError = String;
```

- `EmitOptions::new(target)` gives debug/PIC off and `OptLevel::None`;
  `Default` uses the host target.
- MIR is already optimized by the driver. `opt_level` selects the backend's
  own machine-level tuning, not whether to run the shared MIR passes.
- A backend with no PIC mode may ignore `pic`, but must document that it
  does. The native adapter does so.
- Debug metadata may be ignored legally; honoring it is requested by
  `debug`.
- `object` must be a complete object image. `asm` is optional supplementary
  GAS/AT&T text, not a replacement for the object.

## Selection and registration

The driver never matches on a backend enum. The path is:

1. `src/driver/args.rs` parses `-fbackend=<name>` and calls
   `Backend::from_name`.
2. `Backend::from_name` looks the name up in the process-wide `Registry`
   (`src/driver/backend.rs`, a `OnceLock`).
3. `registry()` starts from `Registry::with_builtins()`
   (`crates/glcc_backend/src/registry.rs`) and is the place to add a
   third-party backend with one `registry.register(&MyBackend);` line.
4. `Registry::with_builtins()` registers `CraneliftBackend` first (when the
   `cranelift` feature is on), then `NativeBackend` (when `native` is on),
   then `WasmBackend` (when `wasm` is on; it supports only the wasm32
   target, so it never shadows a machine-code default), then
   `TemplateBackend` (when `template` is on). Registration order is
   preference order: `default_for(target)` returns the first backend that
   supports the target, and the template backend is deliberately last so it
   never becomes the default.
5. If the user did not pass `-fbackend=`, `src/driver/args.rs` picks
   `default_backend(target)` from the registry. If nothing supports the
   target, the driver falls back to the native name so the user gets a
   target-gap diagnostic instead of silence.
6. `src/driver/backend.rs::emit_object` checks `supports`, builds
   `EmitOptions`, calls `emit`, and assembles the result. It also carries two
   native-only legacy guards (ELF-only and no EH) in addition to the
   adapter's own checks.

An unknown name produces `unknown backend '<name>' (available: ...)`. The
special "this build omitted it" hint is currently limited to the two in-tree
names `cranelift` and `native`; other feature-gated names (including
`template`) report as unknown when their feature is off, and appear in the
available list when it is on.

To add an in-tree backend:

1. Implement `MirBackend` in a new `crates/glcc_backend/src/<name>.rs`.
2. Gate it in `crates/glcc_backend/src/lib.rs`:
   ```rust
   #[cfg(feature = "<name>")]
   pub mod <name>;
   #[cfg(feature = "<name>")]
   pub use <name>::MyBackend;
   ```
3. Add the optional dependency and feature in
   `crates/glcc_backend/Cargo.toml`.
4. Register the adapter in `Registry::with_builtins`. If it belongs in a
   separate crate, add the dependency and register it in
   `src/driver/backend.rs`'s `registry()` instead.

No compilation-pipeline changes are required either way.

## What MIR guarantees — and what it does not

A module handed to `emit`:

- **has passed the verifier** (`glcc_mir::verify::verify_module`) after
  lowering and optimization: typed SSA, one terminator per block, block
  parameters matching predecessor branch arguments;
- **carries final layout**: `glcc_mir::Ty` values have C sizes, alignments,
  field offsets, and integer widths baked in at lowering time. Do not consult
  the frontend `Target` for layout — only for ABI and data-model choices;
- **may contain first-class aggregates**: `Alloca`, `InsertValue`,
  `ExtractValue`, aggregate loads/stores/calls. Lower them as you like, or
  reject modules you cannot represent;
- **may be optimized or not**: `-O0` modules are valid input. The driver has
  already run `glcc_mir::optimize` / `optimize_with`; a standalone consumer
  can run it itself;
- **may carry debug metadata**: `Module::files`, per-instruction locations,
  function/global debug records. Ignoring it is legal; `debug` requests it;
- **may use EH and constructors**: `Function::personality`, landing pads,
  `invoke`/`resume`, and `Module::init_funcs`;
- **may contain inline asm**: MIR carries it as `InstKind::InlineAsm`
  with an `AsmBlock` payload. File-scope/naked asm is *outside* MIR and
  reaches a backend only through `takes_asm_prefix`/the driver's separate
  asm path;
- **is language-agnostic**: C and C++ all lower to it. Do not assume C
  semantics that the IR does not state.

A backend must therefore:

- lower every function, global, and declaration the module defines, with the
  linkage and symbol names MIR asks for (the host toolchain links the
  result);
- implement the calling convention, aggregate passing, `va_list`, and
  floating-point representation of `options.target`;
- return the complete object image in `Emitted::object`, plus any generated
  GAS/AT&T text in `Emitted::asm` (empty when none);
- reject constructs it cannot implement instead of silently dropping them.

### What to reject

Return `Err` (and make `supports` agree where the limitation is target-wide)
for at least:

| Situation | Why |
|---|---|
| Target arch/OS not implemented | `supports` must be honest; `emit` must repeat the check. |
| `Function::personality.is_some()` or landing pads/`invoke`/`resume` when EH is unsupported | Dropping unwind edges produces broken control flow. The native adapter accepts EH on x86-64 Linux (`.eh_frame`/LSDA) and Windows mingw (SEH `.pdata`/`.xdata`), and rejects it on its other arches. |
| Non-empty `Module::init_funcs` when `.init_array` (or target equivalent) is unsupported | Constructors would silently never run. |
| `InstKind::InlineAsm` when inline asm is unsupported | The asm would be lost. |
| F80/F128 values when the backend has no representation | Returning a wrong-sized value is worse than an error. |
| Aggregates, varargs, or TLS the backend cannot lower | Reject explicitly; do not emit a half-correct object. |

Ignoring `debug` or `pic` is allowed; silently ignoring EH, constructors, or
inline asm is not.

## Text-emitting backends and `glasm`

The simplest early backend can emit GAS/AT&T text and let the driver
assemble it:

1. Return the text in `Emitted::asm` (and still return a valid object in
   `Emitted::object`; a text-only backend can assemble its own text with
   `glasm` and return the resulting object).
2. The driver writes `<stem>-<i>-asm.s` in its scratch directory and calls
   `src/driver/asm.rs::assemble_asm_text`.
3. With `-fintegrated-as` on a Linux x86-64/AArch64 target, that path uses
   `glasm::gas::assemble_to_elf(&text, arch)` in-process. Otherwise it runs
   `$GLCC_AS`, the host `as`, a target-prefixed `<triple>-as`, or finally
   the link driver.
4. Under `-c`, the extra object is folded into the primary object with a
   relocatable link (`cc -r`); in link flow it joins the link inputs.

`glasm` provides:

- `glasm::gas::assemble_to_elf(src, arch)` — GAS/AT&T front end for x86-64,
  AArch64, RISC-V, and PowerPC64 (object output only), producing ELF64.
  This is the path the driver uses.
- `glasm::assemble_to_elf64(src)` — NASM/Intel-syntax x86-64 convenience
  entry point.
- A native assembler used by the native backend for inline asm and the
  integrated assembler. It is ELF-only; the driver's
  `integrated_as_arch` currently accepts x86-64 and AArch64 Linux.

`takes_asm_prefix()` matters if your backend wants file-scope/naked asm
prepended to its own output. Cranelift opts in; object-only backends leave it
off.

## Minimal skeleton

Put this in `crates/glcc_backend/src/my.rs` (replace `my_codegen` with your
translator):

```rust
use glcc_frontend::target::{Arch, Os};
use glcc_mir::Module;

use crate::{BackendError, EmitOptions, Emitted, MirBackend, Target};

pub struct MyBackend;

impl MyBackend {
    pub const fn new() -> Self {
        MyBackend
    }
}

impl MirBackend for MyBackend {
    fn name(&self) -> &'static str {
        "my-backend"
    }

    fn supports(&self, target: &Target) -> bool {
        target.os == Os::Linux && matches!(target.arch, Arch::X86_64)
    }

    fn emit(&self, module: &Module, options: &EmitOptions) -> Result<Emitted, BackendError> {
        if !self.supports(&options.target) {
            return Err("only supports x86-64 Linux ELF".into());
        }
        if module.funcs.iter().any(|func| func.personality.is_some()) {
            return Err("does not support exception handling yet".into());
        }
        if !module.init_funcs.is_empty() {
            return Err("does not emit constructors yet".into());
        }
        let object = my_codegen::translate(module, options)
            .map_err(|error| format!("code generation failed: {error}"))?;
        Ok(Emitted::new(object, String::new()))
    }
}
```

Then add the feature/module/re-export as described under registration. A
text-emitting version replaces the `translate` call with text generation and
either assembles via `glasm` or returns the text in `Emitted::asm` alongside
a valid object.

The feature-gated `TemplateBackend` is the worked example to copy:
`crates/glcc_backend/src/template.rs`. It shows the full path for a small
backend — MIR values in stack slots, instruction selection, SysV integer
argument registers, globals, text generation, `glasm` assembly, explicit
rejection of unsupported constructs, and link-and-run tests. Its module docs
list the supported subset and how to grow it. Build it with
`cargo build --features template`; on an x86-64 Linux target, select it with
`-fbackend=template` (its `supports` rejects every other target).

`crates/glcc_backend/src/native.rs` remains the model for an adapter that
wraps an existing in-repo code generator: target checks, the MIR dump hook,
and the adapter-to-codegen boundary.

## Afternoon-backend checklist

Start with a deliberately narrow slice; widen only after it links and runs.

1. **Decode MIR.** Walk functions, blocks, block parameters, instructions,
   and terminators. Read `glcc_mir::Ty` and use the baked-in layout. Do not
   re-layout records.
2. **Select and emit.** Choose an instruction per MIR op, handle constants,
   globals, symbol references, and relocations. Reuse `glasm` if a textual
   assembler is enough.
3. **ABI.** Implement the calling convention and data model for one target
   first (x86-64 SysV is the common starting point): argument placement,
   returns, aggregate passing/returning, `va_list`, stack alignment, and
   floating-point classes. Reject other targets.
4. **Obligations.** Emit `.init_array` entries for `init_funcs`, unwind/EH
   metadata if you claim it, and DWARF if `debug` is honored. Reject what you
   do not implement.
5. **Wire it up.** Feature, module, re-export, registration; then
   `./target/debug/glcc -fbackend=my-backend hello.c -o hello`.
6. **Test.**
   - Unit: `cargo test -p glcc_backend`; add cases to
     `crates/glcc_backend/src/tests.rs` (the registry/options/adapter tests
     and the trivial MIR module are reusable).
   - End-to-end: return-a-constant, integer arithmetic, calls, a struct by
     value, a variadic call, a global with a relocation, and `main` linking
     against glccrt.
   - Differential: compile the same file with the host `cc -S` or run it and
     compare results; `cargo run -p abi_probe` covers the ABI matrix when
     zig/qemu are installed.
   - Negative: unsupported target, EH module, and `init_funcs` must produce
     clean errors.

A useful development loop is `--emit-mir` (the driver's module dump) plus the
native adapter's `GLCC_NATIVE_MIR_DUMP`/`GLCC_NATIVE_DUMP` environment hooks
if you are modeling your backend on it.

## Non-object consumers: prism is the other model

`glcc_prism` consumes MIR directly and is the reference for a radically
different target. Its entry point is:

```rust
pub fn emit(
    module: &glcc_mir::Module,
    sema: &glcc_frontend::sema::Sema,
    interner: &glcc_frontend::lexer::Interner,
    target: ShaderTarget,
) -> Result<Vec<u8>, String>
```

The pipeline is `MIR → PrismIR → .isa text / SPIR-V` today, with RSX and
Xenos program text planned. There is no object file, no linker, and no
calling convention. Prism needs `Sema` and the interner because the shader
interface (entry points, semantics, uniforms, samplers) is frontend
information that MIR does not carry.

Do not force this through `MirBackend`: the trait is specifically
"MIR → object bytes", and its `emit` receives only a `Module` and
`EmitOptions`. `glcc_explorer` is in the same category: a direct MIR
consumer that produces something other than linkable objects.

Use prism as the model when your target is a GPU, an interpreter, a
bytecode format, or any output that is not a relocatable object.
