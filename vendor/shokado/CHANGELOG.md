# Changelog

## 0.1.1-alpha

### Language & Targets
- **Immediates (push constants)**: added `[[immediate]]` support across GLSL, SPIR-V, AIR, and DXIL, including textures, images, and samplers inside immediates.
- **Storage image formats**: added `[[image(n), format(...)]]` end-to-end across GLSL/GLSL ES, SPIR-V (`StorageImageExtendedFormats`, `ReadWithoutFormat`, `WriteWithoutFormat`), AIR, and DXIL, with per-API support checks.
- **Shader Model 6.10 & compute features**: added SM 6.10 DXIL support, simdgroup IDs and counts, workgroup memory limits, `[[invariant]]` outputs, and per-sample interpolation as a second `[[interpolate(...)]]` argument.
- **Dynamic ranges in `for ... in`**: `for x in a..<b` and `for x in a..=b` now work with runtime bounds (signed, unsigned, negative, 8/16/32/64-bit, and empty) without materializing an array, and `const for` supports `const`-generic range bounds. Ranges are now restricted to domains, keyed initializers, spreads, and `for ... in` rather than standalone array values.
- **Bindless & resource joins**: allowed layered images in bindless descriptor heaps, joined textures and samplers from any mix of bound, stored, and heap parts on SPIR-V and DXIL (cloning callees per join), and fixed `const if` on features involving resources.
- **Driver compatibility**: set depth `1` on compared images and split stage IDs where drivers match across stages.

### C Library, CLI & Tooling
- **Cleaner C API**: split `bto_parse` (self-contained `BTOAST`) from `bto_compile` (`SKDIRModule`), moved `skd_opt` after `skd_link`, standardized `(options, output, ctx)` parameter order with `SKDContext*` last, introduced `SKDClosure`/`SKDConstClosure` and one-shot output initialization, and embedded `SKDVMOptions` inside `SKDEvalOptions`.
- **Internal-only VM**: moved the VM out of `SKD_GEN_TARGETS` and removed `--target=vm` / `--gen=vm` from `skd-llc` and `bto-c` (VM bytecode is only trusted when built in-process).
- **CLI & host**: unified the tools onto one shared host driver, option parser, and file handler, buffered `bto-c --gen` output, and reported write/close failures on outputs and profiles.
- **Zed editor support**: added a Bento language extension for Zed.

### Performance, Memory & Binary Size
- **IR type system rewrite**: simpler, faster, lower-memory type representation with derived type facts computed once at intern time and function summaries cached on the module.
- **Eliminated quadratic and exponential blowups**:
  - Nested ternaries and `if` blocks now emit linear PHIs instead of O(N^2) dead `undef` carries (`mem2reg` liveness intervals and direct PHI emission in `bto_build_conditional`).
  - `for x in D` and `const for x in D` over sparse domains and enums now step through a shared constant run table (`[array; R]T` or `[array; R]u32x2`/`u64x2`) instead of per-loop O(R) select chains.
  - Large runtime array/table initializers and range spreads (>128 bytes) emit a fill loop instead of per-element inserts or `@folded` globals.
  - Linker global deduplication hashes globals by content and chains duplicate symbol names instead of linear probing.
  - Fixed algorithmic blowups across CSE scopes, non-uniform analysis, `using module` imports, domain range lookups (binary search), DXIL row checks, workgroup scans, and LSP line-start indexing.
- **Smaller binaries**:
  - Packed `SKD_VM_TABLE` and `SKD_VM_KERNELS` to per-family slot counts, folded alias rows, and packed `CONVERT` slots (~150 KB off main binaries, ~4,370 fewer PIE relocations).
  - Decoupled `skd_vm_loader` from `SKD_GEN_TARGETS`, dropping unused GPU backends from `skd-link` and `bto-lsp` (~418 KB off each).
  - Replaced fixed rule arrays and runtime indexing in `skd_opt_algebra` and `skd_lower_arith` with 4-byte nodes and packed static streams in `.rodata` (~120 KB off).
- **Tighter passes**: single-pass `sema_check_items`, `skd_opt_ifconv` moved before `skd_opt_algebra` (dropping duplicate empty-`if` PHI lowering), and shared pass/flow/walker helpers across IR, sema, build, and generators.

### Correctness, Verification & Hardening
- **Table-driven verifier & reader**: drove opcode typing and IR verification from tables, tightened image reader checks, verified features, template instances, bindings, untaken edges, and unsized values, and kept `skd-strip` file tables intact across links.
- **Poison-driven sema & recursion guards**: reworked semantic analysis to propagate poison cleanly without cascading crashes, refused `const fn` evaluation depending on failed functions, bounded parser and sema recursion depth, and gave `skd_context_execute` its own stack so OOM is never ignored.
- **Codegen & optimizer fixes**:
  - Fixed invalid algebra rewrites emitting scalar `fneg`/`ineg`/`bnot`/`fcanonicalize` for vector results (`normalize` and mixed vector/scalar arithmetic).
  - Fixed `skd_opt_invert` hoisting loop tests with side-used computations, missed FMA contractions, `mem2reg` stack overflow on loops with many breaks/continues, and dead PHI slot aliasing in the VM.
  - Fixed GLSL scalar-shifted-by-vector splats, DXIL PSV0 semantic index listing, AIR bitcasts, SPIR-V >65535-word instruction refusal, saturating integer limits, integer-width constant folding, and `lower_ranges_mask` infinite loop.
  - Added 2 GiB type size cap, endless-loop detection, zero-sized table refusal, and stricter radix/float literal parsing.
