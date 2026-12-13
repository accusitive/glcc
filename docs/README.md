# glcc documentation

This is the index. It is not a design document; start with
[architecture.md](architecture.md), which explains the pipeline, the crate
map, the stable interfaces, and where to change things.

## Reading order for a new contributor

1. [architecture.md](architecture.md) — pipeline, crates, invariants, first-hour
   commands.
2. [../AGENTS.md](../AGENTS.md) — repo conventions and the build/test rules.
3. [c-standard-audit.md](c-standard-audit.md) — what the C front end currently
   supports, by standard.
4. [ci-plan.md](ci-plan.md) — what CI runs and why.

If you are writing a code generator, read [backend-guide.md](backend-guide.md)
after the architecture doc. If you are touching the runtime or the language
extensions, read [async-abi.md](async-abi.md), [eh-plan.md](eh-plan.md), or
the inline-asm notes as appropriate.

## Orientation

| Document | What it is |
|---|---|
| [architecture.md](architecture.md) | The "start here" tour: what glcc is, the pipeline, every crate, the three stable interfaces, invariants, a "where do I change X?" cookbook, and a first-hour walkthrough. |
| [README.md](README.md) | This index; groups every document and gives a reading order. |
| [../AGENTS.md](../AGENTS.md) | Working conventions: comments, tests, error handling, boundaries, build/test commands, and the crate map in compact form. |
| [../README.md](../README.md) | Project front page, build/install instructions, and the author's notes. |

## Backends and code generation

| Document | What it is |
|---|---|
| [backend-guide.md](backend-guide.md) | How to add a code generator: the `MirBackend` contract, `EmitOptions`/`Emitted`, registry/`-fbackend=` resolution, MIR guarantees and rejection duties, text output via `glasm`, the feature-gated `TemplateBackend` worked example, a minimal skeleton, and an afternoon-backend checklist. |
| [embedding.md](embedding.md) | Embedding a single crate (preprocessor, frontend, MIR, one backend) without the whole pipeline: the feature flags that gate the assembler tables and backends, how to turn inline asm off, and worked examples under `examples/`. |
| [rustc-codegen-glcc.md](rustc-codegen-glcc.md) | The `rustc_codegen_glcc` backend: rustc MIR lowered to glcc MIR and emitted with the native backend as a `-Zcodegen-backend` dylib (standalone crate, not a workspace member): translation strategy, status, and known gaps. |
| [edg-mir-backend.md](edg-mir-backend.md) | The C++ path: EDG `cpfe` IL → MIR text via `mir_gen_be`, replacing the generated-C round trip (the legacy path remains as `GLCPP_EDG_BACKEND=cgen`). |
| [inline-asm.md](inline-asm.md) | Inline-asm design for bare-metal code: the native `inline_asm` instruction path vs out-of-line wrapper asm, constraints, and target coverage. |
| [inline-asm-plan.md](inline-asm-plan.md) | Implementation plan and status for inline asm (P0–P2), with exact files and acceptance tests. |
| [inline-asm-catalogue.md](inline-asm-catalogue.md) | What the failing gcc-c-torture asm tests actually need; most use empty asm as a semantic annotation. |

## Language and runtime design

| Document | What it is |
|---|---|
| [async-abi.md](async-abi.md) | The `-fglcc-async` stackless-coroutine ABI: `__attribute__((async))`, `_Future(T)`, `__builtin_await`, frame/waker hand-off, and the runtime. |
| [eh-plan.md](eh-plan.md) | Itanium zero-cost exception-handling design for MIR and its Cranelift implementation, plus what remains. |
| [c-standard-audit.md](c-standard-audit.md) | ISO C conformance audit from C99 through C2y, with per-feature status and known gaps. |
| [prism-plan.md](prism-plan.md) | Prism, the C-subset shader language: PrismIR design, targets (ISA text, SPIR-V, RSX, Xenos), and the remaining phases. Note that it references a future `docs/prism.md`, which does not exist yet. |

## Testing and CI

| Document | What it is |
|---|---|
| [ci-plan.md](ci-plan.md) | What CI runs (Linux x86-64/AArch64, Windows), what it deliberately does not run, and the rationale. |
| [explorer-disasm.md](explorer-disasm.md) | How the browser explorer disassembles objects without a server: the ELF parser, the pinned Capstone wasm build, and the rebuild/fetch steps. |
| [gnumake.md](gnumake.md) | `glccmake`, the in-tree GNU make-compatible runner, and how its GPL test suite is fetched and run without vendoring it. |
| [../examples/README.md](../examples/README.md) | The runnable demos and their Makefile conventions (not cargo tests). |

## Project plans and status

| Document | What it is |
|---|---|
| [kernel-bringup.md](kernel-bringup.md) | Status of building linux-6.12.30 with the native backend and integrated assembler: what works, what the shim works around, and which gaps are real. |
| [ps3.md](ps3.md) | The PlayStation 3 (CellOS Lv-2) target: ILP32-on-ELF64 data model, unified parameter slots, descriptor and linking rules, how to build/package/run under RPCS3, and known limitations. |
| [xenon.md](xenon.md) | The Xbox 360 (Xenon) target: ILP32-on-COFF-PPCBE data model, MSVC calling convention (16-byte linkage, small-aggregate registers, hardware division), object/linking rules, how to build/package/run under Xenia Canary, and known limitations. |
| [kernel-blockers.md](kernel-blockers.md) | Per-blocker writeups from the kernel build (symptom, root cause, fix sketch, verification). |
| [vector-size-plan.md](vector-size-plan.md) | Plan for GNU `vector_size` types, aimed at unblocking SSE headers on mingw. |
| [xmm-native-asm-plan.md](xmm-native-asm-plan.md) | Plan for xmm-class operands in the native inline-asm path. |
| [HANDOFF-native-x64.md](HANDOFF-native-x64.md) | Working state and known gaps for the native x86-64 backend. |
| [HANDOFF-native-aarch64.md](HANDOFF-native-aarch64.md) | Working state and known gaps for the native AArch64 backend. |

## Where things live

- Design docs: `docs/` (this directory).
- Plans and handoffs: `prism-plan.md`, `vector-size-plan.md`,
  `xmm-native-asm-plan.md`, `HANDOFF-native-*.md` (this directory), plus
  archived session plans under `plans/`.
- Executable demos: `examples/`; see [../examples/README.md](../examples/README.md).
- External test runners: `tools/` and `tests/`.
