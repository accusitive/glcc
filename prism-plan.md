# prism-plan.md — glcc_prism: a C-subset shader language on glcc

Status: **the backend is shokado** (`cargo test -p glcc_prism` passes;
`examples/prism` builds `.sll`/`.sbc`/`.spv`, and the `.sbc` files validate
with the vendored `skd-val`). The earlier home-grown PrismIR backend
(PrismIR data model, `.isa` text, hand-rolled SPIR-V writer, structurizer
to a region tree) was **deleted wholesale** and replaced by a direct
MIR → shokado IR lowering. Sections 1–2 below record the frontend/MIR
surface that survived; §3 describes the current backend.

Related docs: `AGENTS.md` (repo conventions — read first), `include/prism.h`
(the user surface), `vendor/shokado/VENDORED.md` (the vendored backend).

## 1. What prism is

Prism is a C subset for shader programs, compiled through the existing glcc
pipeline (`glcc_frontend` → `glcc_lower_mir` → `glcc_mir`) into shader backends.
The shader IR is **shokado IR** (vendored at `vendor/shokado` — see
`vendor/shokado/VENDORED.md`):

```
MIR ──► shokado IR ──┬── .sll text         (--emit-shokado)
                     ├── .sbc bytecode     (--emit-sbc)
                     └── SPIR-V binary     (--emit-spirv, shokado's generator)
```

Downstream targets (GLSL/DXIL/AIR/SPIR-V versions) are shokado's
business: feed the `.sbc` to the vendored tools (`skd-llc`).

Design principles (user-approved, do not relitigate):

1. **New backend crate** (`crates/glcc_prism`), not native-backend architectures:
   the CPU backends are ELF-terminating, regalloc2-coupled, stack-frame-coupled.
   Shokado IR is SSA with structured control flow (if/loop blocks, phis at
   joins), which the structurizing walk in `lower.rs` targets directly.
2. **Shokado is the shader backend; prism is a frontend for it.** Physical
   registers, scheduling, and target packing live in shokado (and its
   generators). PrismIR-era concerns (DX9 swizzle sources, write masks,
   c-register packing, std140 tables) are gone: uniforms are constant
   bindings in declaration order, semantics map to shokado bindings
   (attribute/location/color/builtin/context), and shokado lays buffers out.
3. **The frontend profile is unchanged.** Compiler support = the prism
   checker, MIR ops (swizzles, `SampleImage`, `Min`/`Max`), and the
   prep pipeline (force-inline + promote to SSA). No PrismIR, no fusion
   peepholes (mad/dp4 recovery) — shokado's optimizer owns those now.
4. **Minimal language surface**: compiler support = `[[prism::*]]` attributes,
   swizzles, `tex2D`, and the profile checker. Everything else lives in
   `#include <prism.h>` (macros over swizzles/calls).
5. Entry points return output structs; inputs are value params (structs).
   `[[prism::vertex]]`/`[[prism::fragment]]` mark entry points;
   `[[prism::semantic(NAME)]]` attaches hardware bindings;
   `[[prism::uniform]]` marks host-set uniforms; `sampler2D` globals are
   host-bound resources.
6. Uniform layout: one shokado `constant` binding per uniform object, in
   declaration order; the SKD type mirrors the C type and shokado applies
   std140. Samplers are a `texture` + `sampler` global pair joined by
   shokado's `sampled` op.
7. F32-only, ≤32-bit ints (era fidelity; doubles/64-bit ints are profile
   errors — see the checker).

## 2. Current state — what Phases A + B already put in the tree

Everything below exists, builds, and is tested (whole workspace green). Do not
re-do; do not rename without updating the call sites listed.

### 2.1 Driver (`src/driver.rs`)

- `LangOpts.prism: bool` (`crates/glcc_frontend/src/lang/mod.rs`), set by
  `-fprism` / `-fno-prism` via `Job.prism` and `language()`.
- `Action::{EmitShokado, EmitSbc, EmitSpirv}` + flags `--emit-shokado`,
  `--emit-sbc`, `--emit-spirv` (last wins, like `--emit-mir`).
- `glcc_prism::ShaderTarget { Shokado, Sbc, Spirv }` and
  `glcc_prism::emit(&Module, &Sema, &Interner, ShaderTarget) -> Result<Vec<u8>, String>`
  — the backend entry point.
- `parse_source(src, arena, flavor, target, async_enabled, lang, error_format)`
  — extracted from `lower_source_to_mir`, returns `(Sema, Interner, TranslationUnit)`;
  runs `parser.prism_validate(&tu)` when `lang.prism` (while the parser can still
  render spans). `lower_source_to_mir` now calls it.
- `emit_shader_source(...)` (prism pipeline: parse → validate → lower →
  `optimize_with(..., OptConfig { vectorize: false })` → verify → `glcc_prism::emit`)
  and `do_emit_shader(ctx, job, target)` + `shader_outputs(job, target)`
  (output naming: `-o` for a single input, else `<stem>.sll|sbc|spv` in cwd).
- `run()` rejects `-fprism` with Link/Compile actions; `--emit-*` without
  `-fprism` errors with a hint.
- `__GLCC_PRISM__=1` predefine: pushed into `job.cpp` (clang -E path) and into
  the native pp's `predefined` (native_pp_opts). prism.h `#error`s without it.
- `glcc_prism` is a workspace member and a non-optional dependency of the root
  `glcc` package (no cargo feature needed — pure Rust, no heavy deps).

### 2.2 Frontend (`crates/glcc_frontend`)

- Attributes: `parse::PrismStage { Vertex, Fragment }`, `parse::PrismAttributes
  { stage, semantic: Option<SymbolU32>, uniform: bool }`. `parse_std_attributes`
  takes `&mut PrismAttributes` and handles the `prism` namespace (payload
  parsing for `semantic(NAME)`; previously payloads were skipped).
  `GnuAttributes.prism` + merge; `Member.prism` field;
  `Sema.prism_attrs: HashMap<DeclId, PrismAttributes>` recorded where
  `std_attrs` is recorded (function definitions and plain declarations only).
- `[[...]]` parses at any `-std` when prism mode is on (`peek_std_attributes`).
- `apply_vector_size` accepts **12-byte** vectors under prism (two sites: the
  power-of-two check in the GNU attribute parser and the range check in
  `apply_vector_size`). Plain C behavior unchanged.
- `check/prism.rs` (new):
  - `Sema::prism_validate(&tu, interner) -> Vec<CompileError>` — whole-Sema
    profile walk: pointers anywhere (decl types, struct members, casts,
    address-of, deref, arrow, pointer subscript), 64-bit ints, double/long
    double/__float128/_Complex/va_list, VLA, tls, goto/computed goto/asm,
    variadics, recursion (call-graph cycle over `sema.bodies`), calls to
    undefined non-allowlisted functions (allowlist: `__builtin_` prefix +
    `PRISM_SCALAR_BUILTINS`), sampler rules (file scope only, no copy/pass/
    return/assign/initialize), entry points (≥1, defined, external linkage,
    struct in/outs whose scalar/vector leaves all carry semantics).
  - `Sema::is_prism_sampler_ty(&Ty, &Interner)` — matches the reserved tag
    `__prism_sampler2d`.
  - `parse_swizzle(&str) -> Option<Vec<u8>>` (xyzw + rgba aliases, 1–4 lanes).
  - `Sema::swizzle_node` (single-lane swizzle reads as the scalar element type!),
    `Sema::check_swizzle_store` (compound assign rejected; scalar rhs splats),
    `Sema::check_tex2d` (arg0 must name a file-scope sampler; coord must be
    float2), `Sema::callee_is_defined`.
- `check/mod.rs`: new `CheckedExprKind` variants —
  - `Swizzle { base, lanes: &[u8] }` (rvalue read),
  - `SwizzleStore { base, lanes, rhs }` (whole-vector read-shuffle-store),
  - `PrismSample { global: DeclId, coord }` (tex2D; NOT a Call node),
  - `Splat { expr }` (scalar → vector broadcast).
  Intercept points: prism-gated swizzle intercept in `check_member` (before
  `find_field`; vector base only, so struct fields named `x` still work);
  swizzle-store rewrite in `check_assign` (before the lvalue check); `tex2D`
  arm in the check_call builtin ladder (skipped when a user-defined `tex2D`
  exists). All four variants also have arms in `eval.rs` (never constant),
  `dump.rs`, `parse.rs` `check_flow_expr`, and `sema.rs` `remap_expr_ident`.
- `Parser::prism_validate(&tu)` renders the walk's diagnostics (no latch).

### 2.3 prism.h (`include/prism.h`)

- Typedefs: float2/3/4, int2/3/4, uint2/3/4 via `vector_size`; `float4x4` =
  struct of 4 `float4` columns; `sampler2D` = complete opaque struct
  `__prism_sampler2d { unsigned int __prism_opaque[2]; }`.
- Builtin prototypes: `tex2D`, scalar `min`/`max`/`sqrtf`, `splat2/3/4`,
  `min2/3/4`, `max2/3/4`, `abs2/3/4`, `mul4x4`.
- Macros (swizzles + calls only): `dot2/3/4`, `length2/3/4`, `normalize2/3/4`,
  `distance2/3/4`, `lerp2/3/4`, `clamp2/3/4`, `saturate_f`, and type-generic
  `dot`/`length`/`normalize`/`distance`/`saturate`/`clamp`/`vmin`/`vmax`/`mul`
  via `__builtin_choose_expr` + `__builtin_types_compatible_p`.
- **Load-bearing constraint**: `__builtin_choose_expr` checks only the selected
  branch (see `check_choose_expr`), *but compound literals are checked eagerly
  at parse time* (found via backtrace: `parse_postfix_expression` →
  `checked_expr` on the CompoundLiteral node). Therefore **no macro reachable
  from a dispatch may build a compound literal** — hence the per-width
  constructors are compiler builtins, not `(float2){...}` macros. Keep this
  invariant when extending prism.h (documented in the header comment).

### 2.4 MIR (`crates/glcc_mir`)

- New `InstKind` (all pure; wired into `for_each_operand`, `is_pure`,
  `remap_inst`, display, parse, verify):
  - `ShuffleVector { lhs: Value, rhs: Value, lanes: SmallVec<[u8; 8]> }` —
    result = `Ty::Vector{elem, lanes.len()}`; lhs must be a Vector; rhs may be
    a Vector (any lane count) **or a scalar** (acts as a 1-lane vector that
    every `≥ lhs.lanes` index selects — that is how `v.xy = 1.0f` is one
    instruction); index `< lhs.lanes` selects lhs, else `rhs` lane
    `i - lhs.lanes`. Text: `%3:v4xf32 = shufflevector %0, %1 [0,1,4]`
    (comma between operands, bracketed lane list). Verified lane bounds.
  - `SampleImage { image: Value, coord: Value }` — `image` is defined by a
    `GlobalAddr` of a resource global (this is why existing liveness/operand
    walkers need no changes). `is_pure() == true`, so CSE/LICM hoist samples
    (legal: shaders cannot write textures). Text: `sampleimage %i, %c`.
  - `Min { a, b }` / `Max { a, b }` — lane-wise float min/max (scalar or
    vector). Text: `min %a, %b`.
- `Ty::vector_shape(elem, lanes)` — f32/i32 × 2/3/4 (prism shapes). `Ty::vector`
  keeps the 128-bit invariant for the vectorizer. **Never call `Ty::vector` for
  prism shapes** (it panics on non-power-of-two lanes).
- Non-exhaustive InstKind matches that consume modules needed guards:
  `glcc_lower_cl/src/lower/inst.rs` panics if prism ops reach a CPU backend
  (correct: prism modules never route there).

### 2.5 Lowering (`crates/glcc_lower_mir`)

- `ty.rs` `lower_ty`: prism mode maps 8/12/16-byte f32/i32 vectors to
  first-class `Ty::vector_shape` (plain C keeps 16-byte-only first-class).
- `lower/vector.rs`: `VecShape.first_class` = the *vector's own* MIR type is a
  `Ty::Vector` (beware: keyed on the vector, not the element — this exact bug
  was caught by the existing 16-byte JIT tests). Dispatch is `!first_class`
  for the bit-pun image paths.
- `lower/expr.rs` new arms (before the `todo!` catch-all):
  - `Swizzle` — single lane → `ExtractLane`; multi → `ShuffleVector(v, v, lanes)`.
  - `SwizzleStore` — place base, load whole vector, mask = (dest lanes →
    `base_lanes + j`, others → `i`), shuffle with rhs, store back; value is
    the combined vector.
  - `PrismSample` — `GlobalAddr{globals[global]}` + `SampleImage`.
  - `Splat` — `InstKind::Splat`.
  - `ShuffleVector` arm has a first-class fast path (out-of-range mask lanes
    clamp to 0; the bit-pun slot path remains for plain-C shapes).
- `lower/builtin.rs`: `lower_prism_builtin(...)` (called from the Call lowering
  when `sema.lang.prism`; user-defined names fall through to normal calls):
  `splat2/3/4` → Splat; `min2..4`/`max2..4` → Min/Max on vectors; `abs2..4` →
  `Max(v, FNeg(v))`; `mul4x4` → per-column `ExtractValue` + dot trees
  (`ExtractLane`/`FMul`/`FAdd` — the dp4-fusion fuel) composed via splats +
  shuffle chain (`[0,5]` → v2, `[0,1,4]` → v3, `[0,1,2,4]` → v4).
  `ScalarBuiltin::{Min, Max, Sqrt}` map plain names `min`/`max`/`sqrt`/`sqrtf`
  under prism.

### 2.6 Tests currently in place

- `crates/glcc_frontend/src/tests/mod.rs`: `prism_errors`/`prism_ok`/
  `prism_rejects` helpers + `PRISM_INTERFACE`/`PRISM_SAMPLER` fixtures + 17
  tests (pointer/goto/recursion/extern/double/variadic/VLA/asm rejections,
  sampler abuse, entry-point presence + semantics, tex2D argument validation,
  swizzle range/member errors, swizzle-store scalar splat success, compound
  swizzle rejection, valid fragment shader, 12-byte vector prism-only).
- `crates/glcc_mir/tests/parse.rs`: 4 tests — new-op parse + verify,
  dump spellings, lane-bounds rejection, scalar-rhs rule.
- `crates/glcc_prism` tests compile C shaders end-to-end to shokado IR
  (verified by shokado inside `emit`); `examples/prism` builds all three
  output forms.

## 3. The shokado backend — current state

`crates/glcc_prism` is now small: `interface.rs` (semantics → bindings,
uniform/sampler collection), `prep.rs` (force-inline everything, SROA +
Mem2Reg + const-fold/CSE/DCE, profile assertions), `types.rs` (MIR types
→ SKD types; MIR ints canonicalize to signed, unsigned twin on demand),
`lower.rs` (the structurizing emitter), `sys.rs` (FFI), `native/shokado_shim.c`
(the C shim; everything SKD-shaped lives there), and `build.rs` (compiles
`vendor/shokado/src/lib/shokado/*.c` + the shim with `cc`).

Key decisions, all forced by shokado's verifier (learned the hard way):

- **Structured emission in one walk.** Loops/if joins become SKD blocks
  with phis: loop-head phis are pre-sized from the MIR continue-edge count
  and patched (`skd_ir_store_operand`) as continue edges are emitted;
  exit phis take one operand per break; if-join phis take
  `[then, else]` with `NONE` for a non-yielding arm.
- **Join finding** reuses the old stop-restricted reachability +
  dominator back-edge loop detection, and loops still reject multiple
  exit blocks. One old-code difference matters in SKD: when a nested if
  has no local join, arm values defined in nested scopes are lifted
  through fresh phis in the enclosing frame (`lift_join_edges`) —
  SKD scopes values by region, PrismIR registers were global.
- **Loop-live values**: header params used after the loop, and values
  defined in the body used after it (`do { k *= 0.5 } while (...)` then
  use `k`), ride extra exit-phi slots appended after the exit params.
- **Aggregates** flow as leaf shapes: interface structs are flattened
  sig params, uniform loads load the whole bound struct and extract,
  struct values reconstruct at return. No DX9 src-swizzle folding;
  `ExtractLane`/`ShuffleVector` become extract+construct chains.
- **Semantics → bindings** (`interface.rs`): VS inputs are `attribute`
  in declaration order; varyings use the shared location table
  (TEXCOORDn→n, COLORn→8+n, NORMAL→16, …); VS `POSITION` outputs are
  the `position` builtin; FS `COLORn` are `color` bindings, `DEPTH` the
  `depth` builtin; an FS `POSITION` input is the frag-coord context
  parameter (sig `contexts = 1`, read as a plain param value).
- **Types**: bound (uniform) structs carry std140 layout and no BOUND
  flag (the verifier wants layout on the buffer type, and bound types
  store none); nominal struct names are unique per shape (verifier
  requirement); image texels are scalars (f32), with layer/sample count
  args present as u32 zeros; fn `stages` is `1 << stage` (the opcode
  table stores stage masks pre-shifted).
- **Rendering**: `skd_ir_print` (`.sll`), `skd_ir_image_write` (`.sbc`),
  `skd_gen` SPIR-V (`--emit-spirv`). Verification (`skd_ir_verify`)
  always runs before rendering; error text comes from shokado's
  diagnostic reporter, captured by the shim.

Salvaged from the deleted backend: `prep.rs` (verbatim), the
structurizer algorithm (rewritten as an emitter), the interface
flattening and semantic table, and the MIR groundwork (vector-slot
promotion, SROA aggregate splitting, `GlobalConstProp` reassembly).
Deleted: `ir.rs` PrismIR, `isa.rs` text printer/parser, `spirv.rs`
hand-rolled SPIR-V writer, `validate.rs`, the fusion passes, RSX/Xenos
stubs, and the `--emit-isa`/`--emit-rsx`/`--emit-xenos` flags.

## 4. Remaining work / stretch items

- Switch fallthrough (still rejected), multi-exit loops (still an error),
  `SampleImage` at non-f32x2 coords is checker-guaranteed.
- FS `POSITION` inputs via context params are wired but only lightly
  tested; vertex texture fetch uses `samplelod` with lod 0.
- Optional: run shokado's optimizer (`skd_opt`) in-process before
  rendering; wire `examples/prism` `make check` to a vendored `skd-val`
  build when available.
- `docs/prism.md` (language profile reference) still to write.

## 5. Verification expectations

- `cargo build` after every edit; `cargo test -p glcc_prism`;
  `cargo test -p glcc_frontend` (prism checker tests);
  `cargo build` (root `glcc`) after driver changes.
- End-to-end: `make -C examples/prism` (`.sll`/`.sbc`/`.spv`),
  `skd-val` from the vendored tools over the `.sbc` files,
  `spirv-val` when available.
- Headers stage via root `build.rs` into `~/.local/lib/glcc/include`;
  `include/prism.h` is unchanged by the backend rewrite.

## 6. Gotchas learned the hard way (do not rediscover)

1. Compound literals are checked eagerly at parse time — they cannot ride
   inside `__builtin_choose_expr` dispatch branches (see §2.3).
2. `Ty::vector` enforces the 128-bit invariant; prism shapes must use
   `Ty::vector_shape`. A stray `Ty::vector(..., 2)` panics at runtime.
3. `VecShape::first_class` keys on the *vector's* MIR type, not the element's.
4. A file-scope `sampler2D x;` is a *tentative definition* (`defined == true`),
   so sampler-initializer checks must look at `sema.inits`, not `defined`.
5. Single-lane swizzle reads (`v.x`) are scalars in the FE; multi-lane are
   vectors. Swizzle stores use the MIR shuffle's scalar-rhs rule.
6. Shokado verifier specifics: nominal type names unique module-wide;
   bound structs store no layout (buffer types carry std140);
   image texels are scalars with present count args; fn `stages` is
   `1 << stage`; phi operand counts are exact per edge kind
   (loop head = continues+1, loop exit = breaks, if join = 2 with
   `NONE` for untaken arms); values defined in a region die at its
   boundary — lift through phis.
7. prism modules never reach `glcc_lower_cl`/`glcc_codegen` — the CPU backends
   panic on prism ops by design (guards in `lower_cl/src/lower/inst.rs`).
8. Tests that lex sources directly (no preprocessor) cannot use
   function-like macros from the prelude (`mul(...)`) — call the builtin
   (`mul4x4(...)`) directly.
9. AGENTS.md conventions apply: small steps, build after every edit, tests
   inside the owning crate, no broad filesystem searches, `#[should_panic]`
   substrings are API.
