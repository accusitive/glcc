# Exception handling for glcc_mir (plan)

Working plan for the MIR exception story. Written to be resumable after a
context loss: exact files, types, crate anchors, and acceptance tests. The
design mirrors LLVM IR's Itanium-EH subset where possible; the one place we
cannot mirror LLVM freely is codegen, because we lower to Cranelift — but
Cranelift 0.136 turns out to cover the hard part (see "Verified Cranelift
capabilities").

**Status:** S0, P0, P1, P2 done (2026-11-03, aarch64 host); P3 (EDG
zero-cost mode) done (2026-11-29). See "S0 outcome" below. P0/P1/P2
landed as: MIR `Terminator::Invoke`/`Resume`/`EhTypeId`/`personality`/
`.lpad` (glcc_mir, with parse/display/verify), `try_call` lowering
(glcc_lower_cl), and `.eh_frame`+LSDA emission (`glcc_lower_cl::ehframe`,
wired into the driver and the `eh_e2e` integration test, which unwinds a
libstdc++-thrown exception into a Cranelift landing pad end to end).

P3 landed in the EDG emitter (`crates/edg-sys/bridge/mir_gen_be.cpp`):
the front end runs with `DO_FULL_PORTABLE_EH_LOWERING=FALSE` (and
`GENERATE_EH_TABLES=FALSE`), try/throw survive as structured IL, and the
emitter produces per-invoke landing pads with function-wide catch type
tables, `__cxa_*` calls, cleanup-state-driven destructor chains (including
across nested frames), internal-try `new` cleanup, and rethrow via
`__cxa_rethrow`. `tests/cpp/exceptions.cpp`, `exceptions_cleanup.cpp`,
`exceptions_class.cpp`, and `std_vector.cpp` pass; the LSDA now emits
proper action chains, catch-all null type slots, and GCC-style `DW.ref`
indirection so PIE links work. `tests/cpp/xfail.txt` has no EH entries.
Known remaining P4 work: `noexcept` → terminate, function-try-blocks,
uncaught-exception teardown details, and aarch64-specific cleanup-shaped
code once the native backend handles avoid-Cranelift cases.

## How to resume

1. Read this file's status header and the phase list; continue at the first
   unchecked phase.
2. `cargo build`, then the owning package's tests
   (`cargo test -p glcc_mir`, `cargo test -p glcc_lower_cl`) and
   `sh tests/cpp/run.sh` for end-to-end.
3. Build after every edit; small steps, always green (AGENTS.md).

## Goal and requirements

Exceptions must round-trip the Itanium C++ ABI, because glcc-compiled C++
interops with libstdc++ in both directions:

- our frames can throw and catch (tests/cpp/exceptions.cpp),
- exceptions thrown by libstdc++ code (e.g. `std::bad_alloc` from
  `operator new`) unwind *through* our frames and can be caught in them
  (`std_vector.cpp` compiles `std::vector` code whose allocation is wrapped
  in an internal try block today),
- cleanups (destructors) run during unwind in our frames.

Concretely that means: `.eh_frame` FDEs for our functions, LSDAs
(`.gcc_except_table`) describing call sites → landing pads, and the
standard personality (`__gxx_personality_v0`) referenced from the CIE
augmentation. The unwinder (`libgcc_s`) does the stack walk; we never
implement one.

Explicitly out of scope: Windows (SEH/funclets — the existing "no story
yet" note stands; the MSVC-ABI side is scoped separately in
[msvc-eh-scoping.md](msvc-eh-scoping.md)), exception
specifications/filters (`throw(int)` is gone in C++17; `noexcept` lowers to
a catch-all that calls `std::terminate`), coroutine/async interplay.

## S0 outcome (2026-11-02, aarch64)

Proven end to end by `crates/glcc_lower_cl/examples/eh_spike.rs`
(`cargo run -p glcc_lower_cl --example eh_spike`; keep it until P2 makes it
redundant): a CLIF `try_call` under `SystemV` compiled via cranelift-object,
with the unwinder walking *into* our frame and catching there, and unwinding
*through* a plain Cranelift frame. Decisions this settles:

- **CIE strategy: option 2** (emit our own `.eh_frame`). Byte surgery is
  unnecessary: set `ObjectBuilder::unwind_info(false)`, then after
  `module.finish()` append to the returned `Object`: a `.eh_frame` built with
  gimli's write API — `CommonInformationEntry` carries `personality`,
  `lsda_encoding`, `fde_address_encoding` natively, and FDEs come from
  `CompiledCode::create_unwind_info(..)` → `systemv::UnwindInfo::to_fde(..)`
  plus `fde.lsda`. Two CIEs: plain (zR) for non-EH functions, personality
  (zPLR) for EH ones. Relocations are collected through a custom
  `RelocateWriter` and translated like cranelift-object's
  `translate_eh_pe` (absptr → Absolute, pcrel sdata4 → Relative).
- **Payload types**: `exception_payload_types()` is two *word-sized* values
  (`I64, I64` on aarch64) — the selector is I64, not I32; the landing-pad
  block params must match, and `ireduce` for the i32 selector.
- **LSDA encoding gotchas** (each cost debugging time; encode exactly like
  gcc): LPStart-omit is `0xff` (not `0x00`, which is absptr); the call-site
  encoding byte is `0x01` (uleb128 — NOT pcrel, the unwinder adds its own
  read position for pcrel); the TType uleb points *past the end* of the type
  table (entry N is read at `base - N*size`); action records are sleb pairs.
  gcc-style call-site records cover `[prev_ret, this_ret)` with the first
  record starting at 0, and the personality looks up `ret_addr - 1`.
- ld canonicalizes an absptr personality to indirect-pcrel-sdata4 + a data
  slot on its own; `-no-pie` links are the simplest test setup (copy relocs
  for `_ZTIi` work, and type_info matching is name-based so the copy is
  harmless).

## Verified Cranelift capabilities (anchors, 2026-11)

Cranelift is crates.io `0.136.x` (workspace Cargo.toml:18). Everything
below was checked in the vendored registry source
(`~/.cargo/registry/src/*/cranelift-{codegen,cranelift-frontend}-0.136.5`):

- `try_call` / `try_call_indirect` exist as branch/call instructions with an
  `exception_table` entity (`cranelift-codegen-meta/src/shared/instructions.rs`,
  the `try_call` definition). Semantics are LLVM-`invoke`-shaped: normal
  return → first target with return values as block args; exceptional return
  → the handler matching the thrown tag, with payload values as block args.
- `CallConv::supports_exceptions()` returns true for `SystemV` (among
  others) and `exception_payload_types()` is **two** word-sized values
  (`cranelift-codegen/src/isa/call_conv.rs:96,109`). Both native backends
  implement it with the exact Itanium landing-pad registers:
  `exception_payload_regs` is `rax`/`rdx` on x86-64
  (`isa/x64/abi.rs:979`) and `x0`/`x1` on aarch64
  (`isa/aarch64/abi.rs:1302`); all three ISAs (x64, aarch64, riscv64)
  have `try_call` lowering rules. No Cranelift fork is needed for the
  CLIF layer.
- Per-callsite unwind metadata survives compilation:
  `MachBufferFinalized.call_sites: &[MachCallSite]` where each
  `MachCallSite` has `ret_addr: CodeOffset` and
  `exception_handlers: &[FinalizedMachExceptionHandler]` with
  `Tag(ExceptionTag, CodeOffset)` / `Default(CodeOffset)` entries
  (`cranelift-codegen/src/machinst/buffer.rs:2243,2056`). That is the raw
  material for synthesizing the LSDA: call-site ranges from consecutive
  `ret_addr`s, landing-pad offsets from the handler records. Tags are our
  entities (`glcc_lower_cl` creates the `ExceptionTable`), so we never need
  Cranelift to explain them.
- "Actual unwinding is outside the purview of the core Cranelift compiler"
  (the `try_call` docs) — `.eh_frame`/LSDA emission and the personality are
  ours. Cranelift-object writes `.eh_frame` from its unwind info (the
  `unwind` feature is already enabled, `crates/glcc_lower_cl/Cargo.toml:13`;
  `isa/unwind/systemv.rs` exists), but its CIE does not carry a personality
  augmentation — see "CIE/FDE personality" below.
- `cranelift-frontend` exposes `try_call` directly
  (`cranelift-frontend/src/frontend.rs:2008`).

## Design: MIR mirrors LLVM's Itanium subset

The LLVM-EH pieces that matter for Itanium zero-cost EH are `personality`,
`invoke`, `landingpad` (clauses), `resume`, and `llvm.eh.typeid.for`. MIR
mirrors them as follows.

### IR (`crates/glcc_mir/src/ir/mod.rs`)

- `Func` gains `personality: Option<Func>` (an extern reference, e.g.
  `@__gxx_personality_v0`). C functions and `-fno-exceptions` code leave it
  unset; the C frontend never emits EH ops, so this is C++-only.
- `Terminator::Invoke { callee, kind (internal/extern/indirect), sig, args,
  normal: Block, normal_args, unwind: Block }` — a call that can unwind is
  a terminator with two CFG edges, exactly like LLVM. Plain `Call` keeps
  its meaning (no unwind edge: the callee does not throw — C code, or a
  `noexcept` leaf we trust). Every call emitted inside a live EH scope must
  be an `Invoke`.
- Landing pads are ordinary blocks with two block params — `(ptr(void), i32)`
  (exception object, selector) — distinguished by a per-block `lpad` flag
  carrying the clause list: `clauses: SmallVec<[LpadClause; 4]>` where
  `LpadClause = Catch(Func/typeinfo global) | CatchAll | Cleanup`, in source
  order. Clause order defines the function's type table (LLVM: the
  `landingpad` clause list is the type table; `llvm.eh.typeid.for` indexes
  it). The block's two params receive the unwinder's payload registers via
  the `try_call` catch-target mechanism.
- `Terminator::Resume { exn: Value, sel: Value }` — LLVM `resume`.
- `InstKind::EhTypeId { typeinfo } -> i32` — `llvm.eh.typeid.for`: the
  selector constant for a typeinfo, i.e. its 1-based position in this
  function's type table (0 is reserved for cleanup). Lowered to a constant.

### MIR text (`crates/glcc_mir/src/parse.rs`, `display/`)

```
.func @f sig=(i32) -> i32 personality=@__gxx_personality_v0

b0():
  ...
  %5:i32 = invoke.ext @g sig=(i32) -> i32, i32 %1 to b_norm unwind b_lpad
  ...
b_norm():
  ...
b_lpad(%exn:ptr(void), %sel:i32) .lpad [catch @_ZTIi, catch @_ZTIPKc, cleanup]:
  %tid:i32 = eh.typeid @_ZTIi
  %c:bool = icmp.eq %sel, %tid
  brif %c b_catch_int b_cleanup
b_catch_int():
  %obj:ptr(void) = call.ext @__cxa_begin_catch ptr(void) %exn
  ...                                   # copy out, then
  %ignored:ptr(void) = call.ext @__cxa_end_catch
  ret ...
b_cleanup():
  call.ext @__cxa_end_catch
  resume %exn, %sel
```

- `invoke` / `invoke.ext` / `invoke.ind` mirror the three existing call
  spellings; `to b_norm unwind b_lpad` mirrors LLVM's `to label ... unwind
  label`.
- The `.lpad [...]` clause list is a directive-line variant on the block
  label; a block with `.lpad` must have exactly the two payload params and
  may only be targeted by an `unwind` edge.
- `catch @_ZTIi` references a typeinfo symbol declared with `.dataextern`
  (the emitter declares them; at link time they come from libstdc++/the
  runtime). `catchall` spells the `catch(...)` clause.

### Verifier (`crates/glcc_mir/src/verify/mod.rs`)

- New roots: the set of `.lpad` blocks joins the entry block as dominance
  roots — a landing pad's params are definitions; values defined in a
  landing pad dominate its EH subtree only (LLVM has the same rule via
  EH-pad dominance; the simple reverse-postorder fill in
  `crates/glcc_lower_cl/src/lower/body.rs:block_fill_order` must add the
  lpad roots, which also fixes the "uses value from non-dominating inst"
  Cranelift panics seen with the setjmp shape).
- `invoke`'s `unwind` target must be a `.lpad` block; `Resume` is legal only
  inside an EH subtree of a function with a personality; `EhTypeId`'s
  typeinfo must appear in some `.lpad` clause list of the same function.
- `.lpad` blocks: exactly 2 params, `ptr(void)` + `i32`, and must be
  single-use as `unwind` targets (no normal branch into them).

### Optimizer (`crates/glcc_mir/src/passes/`, `optimize/`)

v1 rules, deliberately conservative:

- Treat `Invoke` as a memory barrier with side effects everywhere
  `Call` already is; additionally no pass may move code between an
  `Invoke` and its `normal` edge target.
- `DeadModuleItems` roots extend to: personality-referenced functions,
  `__cxa_*`/`_Unwind_Resume` externs, everything reachable from `.lpad`
  blocks (they are roots like `init_funcs`).
- No inlining across `Invoke` in v1 (inlining a callee with cleanups
  requires the LLVM "EH prep" normalization; defer).
- `sccp`/`licm`/`sroa` treat `.lpad` blocks as roots too (nothing to
  hoist/sink across them anyway since they are unwind-only).

## EDG side: switch to the zero-cost IL

Today cpfe runs with `DO_FULL_PORTABLE_EH_LOWERING=TRUE`
(`edg/src/targ_def.h:5030`): EH is fully lowered to the portable setjmp
form — `__curr_eh_stack_entry` bookkeeping globals, `_setjmp` calls,
`__internal_rethrow`, per-TU `__dso_handle`/EH bookkeeping data symbols.
That is why the emitted MIR contains all of it (and why `std_vector`
crashes on aarch64: the shape is unsupported there).

Switch to `DO_FULL_PORTABLE_EH_LOWERING=FALSE` (i.e.
`GENERATE_EH_TABLES=FALSE`) in `edg-sys/build.rs`'s define set. The IL the
backend sees then keeps the structured shape
(`edg/src/il_def.h:15834` `stmk_try_block`, `a_try_supplement` with
guarded statement + `a_handler` list, `a_handler.typeinfo_var` guarded on
`DO_IL_LOWERING && !DO_FULL_PORTABLE_EH_LOWERING` at `il_def.h:16336`,
throw as an expression/statement, object lifetimes for cleanups). Note
`c_gen_be` requires portable mode — acceptable: it is only the
`GLCPP_EDG_BACKEND=cgen` debugging path; keep cgen on portable mode by
leaving the define flip mir-backend-only (dispatch on the existing
backend switch before setting defines, or document that cgen + EH is
broken).

`mir_gen_be` (`crates/edg-sys/bridge/mir_gen_be.cpp`) gains:

- `stmk_try_block` walking: emit the guarded statement with a cleanup/catch
  scope pushed; each call emitted inside the scope becomes an `invoke`
  whose `unwind` targets the scope's landing pad.
- One landing pad per try block (merged: identical clause sets share one
  `.lpad` block), body: clause dispatch on `%sel` vs `eh.typeid` of each
  `handler.typeinfo_var`, then `__cxa_begin_catch` + catch-parameter init
  (the `a_handler.dynamic_init` copy) + handler body + `__cxa_end_catch`.
  The cleanup path runs enclosing destructor chains (the object-lifetime
  walk `mir_gen_be` already does for normal scope exits) and ends in
  `Resume`.
- `throw`: `__cxa_allocate_exception` + copy-construct + `__cxa_throw`
  (noreturn; the IL's throw expression carries the typeinfo variable and
  copy routine — same pieces the portable lowering uses to call
  `__throw`). `throw;` (rethrow) → `Resume` of the current `%exn`.
- The setjmp machinery disappears from the output: no `__curr_eh_stack_entry`
  stores, no `_setjmp`, no `__internal_rethrow` (which is what breaks
  libstdc++-only linking on non-x86 today).

`-fno-exceptions`: no `stmk_try_block` appears; nothing changes. If an EH
construct appears in a function anyway (throw inside noexcept, etc.) the
emitter keeps its current contract: fail with a clear diagnostic, never
emit wrong code.

## Lowering and object emission (`crates/glcc_lower_cl`)

- `Invoke` → cranelift `try_call` / `try_call_indirect` with a
  `SystemV`-convention callee; the `unwind` block becomes the catch target
  with the two payload block args; the `normal` edge is the first target.
- `.lpad` blocks lower as normal blocks (their two params are the payload
  block args); `Resume` → `call.ext @_Unwind_Resume(ptr %exn)` (noreturn) +
  `unreachable`; `EhTypeId` → the precomputed selector constant.
- **Variadic calls inside an EH scope** (`Invoke` of a variadic extern or
  an indirect variadic `Invoke`) still go through the `%al` trampoline.
  The runtime declaration (`__glccrt_va_target` / `__glccrt_jmp_va`) is
  decided by a module scan in `lower/rt.rs`, so that scan must consider
  `Terminator::Invoke` as well as `CallExtern`/`CallIndirect`: a
  personality turns every call in its function into an invoke, and
  missing them makes `emit_call` panic on the undeclared slot.
- Exception tables: one `Default(lpad)` entry per function (or per
  clause-set group) — catch-vs-cleanup dispatch happens in MIR via the
  selector, exactly like gcc-style lowering, so Cranelift's tag machinery
  stays trivial.
- **LSDA synthesis**: after compiling a function with a personality, walk
  `CompiledCode`'s `buffer.call_sites`: each `MachCallSite` with a
  non-empty `exception_handlers` contributes a call-site record whose range
  is `[previous ret_addr, this ret_addr)` (the standard conservative
  encoding) and whose landing-pad offset comes from the `Default` handler;
  the type table comes from the function's `.lpad` clause lists (typeinfo
  symbol order), the action table from clause adjacency. Emit as
  `.gcc_except_table.<func>` + an `@_GCC_except_table<n>` symbol. This is a
  new module next to the existing object patchup code in
  `crates/glcc_lower_cl/src/lower/mod.rs` (which already post-processes
  `ObjectProduct` for narrow relocations, `.init_array`, and DWARF).
- **CIE/FDE personality**: the FDE's CIE must carry the `P` (personality)
  and `L` (LSDA encoding) augmentation or `_Unwind_RaiseException` will not
  consult the LSDA. Two options, decide in S0:
  1. Post-process the `.eh_frame` Cranelift wrote: inject a supplementary
     CIE with `P`/`L` augmentation and repoint EH functions' FDEs at it
     (byte surgery precedented by the winunwind/narrow-reloc work), or
  2. Suppress Cranelift's `.eh_frame` for personality functions and emit
     our own CIE+FDE pairs from the same `MachineUnwindInfo` (CFA rule +
     saved-register list Cranelift already reports).
- Non-EH functions (all C code) keep Cranelift's plain FDEs — the unwinder
  needs only the CFA rule to unwind through them.

## Runtime pieces

Provided by libstdc++/libgcc_s, nothing to write: `__cxa_throw`,
`__cxa_allocate_exception`, `__cxa_free_exception`, `__cxa_begin_catch`,
`__cxa_end_catch`, `__cxa_rethrow` (unused once rethrow is a `Resume`),
`_Unwind_Resume`, `__gxx_personality_v0`, typeinfo symbols. EDG's
`libC.a` keeps `operator new`/arrays/RTTI helpers; its setjmp EH machinery
(`throw.o` etc.) simply stops being referenced.

## P3 outcome (2026-11-29)

P3 is landed. The notes below are kept as the design record; the actual
implementation also needed `MINIMAL_INLINING=0` for the EDG front end
(its inliner requires portable EH lowering), per-invoke landing pads,
function-wide canonical catch type tables with catch-all last, and
GCC-style `DW.ref` indirect personality/typeinfo slots for PIE.

The three build-mode moves were in `crates/edg-sys/build.rs`:

1. Insert `defs.insert("DO_FULL_PORTABLE_EH_LOWERING", Some("FALSE"))`
   right before the *frontend* `cc::Build` consumes `defs` (so
   `cmake_defines.h`, written after, carries it to mir_gen_be).
2. cgen must stay portable: before the `cgen_build` define loop, add
   `cgen_build.define("DO_FULL_PORTABLE_EH_LOWERING", Some("TRUE"))`
   (the `-D` beats cmake_defines.h's `#ifndef` guard).
3. The flip must land in the same commit as the `mir_gen_be` emitter
   below: with the portable lowering off, every C++ construct EDG
   lowers with an internal try block (operator new expressions!)
   surfaces as `stmk_try_block` in the IL, and today's
   `unsupported("try block")` would reject files that compile fine now
   (e.g. `std_vector` on x86).

`mir_gen_be.cpp` then needs (see the "EDG side" section above for the IL
shapes): `stmk_try_block` walking (guarded scope push, per-call invoke
conversion, one merged landing pad per try block),
`a_handler.typeinfo_var` dispatch through `eh.typeid`,
`__cxa_begin_catch`/`__cxa_end_catch` around the handler body, the
cleanup path reusing the existing object-lifetime walk, and `throw` via
`__cxa_allocate_exception` + copy + `__cxa_throw`. Acceptance:
`sh tests/cpp/run.sh` with `exceptions*.cpp`, `eh_call_sites.cpp`, and
`std_vector` green (no `__internal_rethrow`). The e2e shape to imitate is
`crates/glcc_lower_cl/tests/eh_e2e.rs` (its MIR text is exactly what the
emitter must produce, minus cleanup pads). Reached on 2026-12-02: the
corpus is green on the default backend and, except for the native
backend's F80 `longdouble` gap, on `-fbackend=native` too.

## Native backend outcome (2026-12-02)

The Cranelift-free backend emits the same Itanium metadata on x86-64
Linux (`crates/glcc_codegen/src/eh.rs`): `.gcc_except_table` LSDAs with
the call-site/action/type-table encoding above, GCC-style `DW.ref`
indirect slots, and a hand-written `.eh_frame` (plain `zR` CIE plus a
`zPLR` personality CIE) whose CFI advances through the pushes of the
frame-pointer prologue. libstdc++ exceptions unwind through native
frames, and a native `invoke`'s landing pad receives
`(exception_object, selector)` in `rax`/`rdx` (`TargetIsa::block_start`).
Functions without a personality get a plain FDE and no LSDA, so they cost
nothing until the unwinder walks them. Every
call in a function with a personality is listed in its LSDA: the
personality calls `std::terminate` for an IP outside the table
(`eh_personality.cc`, "If ip is not present in the table, call
terminate"). Unwind edges ride `MBlock::unwind_succs`, so unwind entries
survive dead-block pruning and register allocation without being CFG
predecessors of the code the invoke branches to. Each invoke reaches its
pad through a one-instruction forwarding block (`jmp pad`) that the
unwinder enters directly: sharing a pad between invokes would otherwise
make the unwind edge critical, which regalloc2 rejects, and the pad's
payload happens to arrive in `rax`/`rdx`, so the forwarding block has no
arguments to pass. Every call site's LSDA action chain is the chain of the
pad it names (1-based type-table indexes, `0` for cleanup), not the
function-wide list: a cleanup-only pad must not report a handler during the
search phase, or the unwinder selects that frame as the handler and its
`_Unwind_Resume` re-enters the pad forever. The EDG bridge spells the
handlers active at each call site in the pad's `.lpad` list; the canonical
pad keeps the function-wide table because both backends index selectors by
its order (its own call site therefore still carries the full chain).
An invoke's result is the normal edge's first block parameter, so the call
writes a fresh vreg and the edge's parameter move is the parameter's only
definition (`x64/call.rs`); defining the parameter vreg at the call would
give it two definitions and regalloc2's SSA check rejects the function (a
`try`-block call to a value-returning function is the common trigger).
Proven by `crates/glcc_codegen/tests/eh_e2e.rs` (native catch, C++ catch of
a native `throw`, transit through plain frames, declined type matches,
cleanup + `_Unwind_Resume`, multi-entry type tables, catch-all, selector
switches over shared pads, a throw from inside a catch handler, a
value-returning invoke inside a landing pad, locals and 16-byte alignment
inside a pad) and by `tests/cpp/exceptions*.cpp`, `eh_call_sites.cpp` and
the rest of that corpus through `glcpp -fbackend=native` at `-O0` and
`-O2`. AArch64 and PowerPC64 still reject EH.

## Phases

- **S0 — spike (do first).** Hand-written CLIF (not through MIR): a
  function with `try_call` under `SystemV`, compiled via cranelift-object,
  plus a hand-written LSDA + CIE augmentation; call it from a libstdc++-
  throwing frame and catch. Proves the unwinding path end to end
  (`.eh_frame` augmentation approach, option 1 vs 2 above, and the
  LSDA-from-`call_sites` encoding — the payload registers themselves are
  already verified, see the anchors above). Timebox this; it de-risks
  everything.
- **P0 — MIR plumbing.** `ir/mod.rs` (`Terminator::Invoke`, `Resume`,
  `EhTypeId`, `Func::personality`, lpad flag + clauses), `parse.rs`,
  `display/`, `verify/mod.rs`, optimizer guards. Text round-trip tests in
  `glcc_mir`. `cargo test -p glcc_mir` green.
- **P1 — lower_cl lowering.** `Invoke`/`Resume`/`EhTypeId`/`.lpad` → CLIF
  `try_call` etc. + `block_fill_order` lpad roots. Lowering works with
  *no* unwind metadata yet (throwing into our frames still fails; normal
  paths and MIR-level selector dispatch are testable via the MIR API).
  `cargo test -p glcc_lower_cl` green.
- **P2 — unwind metadata.** LSDA synthesis + CIE/FDE personality.
  Acceptance: `glcpp tests/cpp/exceptions.cpp -o ex && ./ex` prints the
  g++-matching line with the *setjmp* EDG mode still in place is NOT
  required — P2 can be tested with a hand-written MIR function that calls
  `__cxa_throw` (libstdc++) and catches in an `.lpad`.
- **P3 — EDG zero-cost mode.** Define flip + `mir_gen_be` EH emission as
  above. Acceptance: `sh tests/cpp/run.sh` — `exceptions` leaves xfail;
  `std_vector` stops needing `__internal_rethrow` (removes the last
  non-x86 libC.a dependency).
- **P4 — polish.** `noexcept` → terminate, function-try-blocks,
  rethrow ordering, optimizer EH-awareness beyond the barriers, and the
  aarch64 re-check of everything above (the plan is written target-neutral
  but only x86-64 has working EH-shaped code today).

## Risks / open decisions

- `try_call` under `SystemV` on x86-64/aarch64: `supports_exceptions()`
  says yes, but the backends' payload-register handling for native ABIs is
  the least-exercised path in Cranelift — that is exactly what S0 exists to
  prove before any MIR work lands.
- CIE augmentation strategy (post-process vs own FDEs) — decide in S0.
- If a target ABI ever lacks two payload registers for `SystemV`, the
  fallback is the Cranelift fork the old doc assumed; keep that door noted
  but don't build it ahead of need.
- Interaction with JIT paths: JIT-registered code needs the same FDE
  registration (`__register_frame`); out of scope until a JIT consumer
  needs exception handling.
