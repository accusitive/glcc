# Custom Codegen Backend for GLCC (`glcc_codegen`)

## Context

GLCC currently has exactly one machine-code backend: `glcc_lower_cl` (MIR → Cranelift → object). You want an in-repo custom backend for x86_64 and riscv64, architected so instruction selection and scheduling are table/data-driven and trivial to extend, and so exotic targets (stack machines like wasm, bytecode VMs) fit the same framework. The cranelift path stays and remains the default; the new backend is selected by a driver flag, which also gives us a golden reference for differential testing.

## New crate: `crates/glcc_codegen`

Depends on `glcc_mir`, `regalloc2` (allocator Cranelift itself uses — battle-tested spilling/move-elision/reuse constraints), and `glasm` (reuses the arch-neutral `assemble::{Module, Section, Symbol, Reloc}` object model + `elf::write_module_elf` writer + `FieldLayout` fixup machinery — backend emits objects directly, no text roundtrip). Risk note: if the wasmtime fork's cranelift pins an incompatible `regalloc2` version, align versions or pin the fork's regalloc2 too.

```
src/
  lib.rs       pub emit_module(mir_module, &TargetSpec) -> CodegenOutput {object_bytes, asm_text}
  machine.rs   Machine IR: MInst {op: OpId, ops: SmallVec<[Operand;4]>}, MFunction/MBlock,
               Operand = VReg | PReg | Imm(i64) | FrameIndex(u32) | MemOperand{base,index,scale,disp}
               | SymRef{sym, addend, reloc_kind}. VReg/PReg/RegClass model regalloc2's vocabulary.
  isa.rs       TargetIsa trait — THE extension point:
                 reginfo() -> &RegInfo (classes, pregs, names, allocatable/callee-saved sets)
                 opcodes() -> &OpcodeTable (OpId -> operand spec: def/use slots, per-slot kinds,
                             allows-mem flags, two_addr flag, encoding recipe id, imm constraints)
                 select() / abi() / encode() / sched_model()
                 config(): {needs_ra: bool}  // stack machines/VMs set false, skip RA entirely
  sel/         Generic ISel driver: ordered declarative Pattern table
               ({match: MirPattern — InstKind + operand-shape predicates (const ranges, widths,
               operand-is-def)} -> [EmitSpec templates]) + two-window matcher for
               fused shapes (icmp+CondBr -> Cmp;Jcc, Select -> Cmov) + per-arch
               select_custom() escape hatch for calls/va_arg/wide ops.
               MIR block params/branch args become explicit edge copies at ISel time
               (vreg per param); regalloc2 move elision coalesces them.
  ra.rs        regalloc2 adapter: build operand lists with constraints
               (Any / Fixed(preg) / Reuse(prev slot)) from OpcodeTable; x86 two-address
               ops are declared in the table, ISel emits generic 3-operand form.
  frame.rs     Post-RA: frame-index resolution, prologue/epilogue expansion
               (frame size known only after RA), callee-saved spill placement — driven by AbiImpl.
  sched.rs     SchedModel table (opcode -> latency/ports, trivial defaults) + post-RA list
               scheduler, off by default. Placeholder hook in milestone 1; real scheduler in M3.
  printer.rs   Asm text printer (debugging + explorer).
  object.rs    MFunction -> glasm assemble::Module -> ELF. Symbols from MIR funcs/globals/externs;
               explicit r_types (R_X86_64_PC32/PLT32/64, ...); relocations via Reloc records.
  x64/         mod.rs (TargetIsa impl), abi.rs (SysV classification ported from
               glcc_lower_cl/src/abi/mod.rs x86 parts, minus cranelift), enc.rs (encoding
               recipes: classic ALU base-opcode grid as parametrized recipes, ModRM/REX
               handling), tables.rs (opcode + pattern tables).
  rv64/        Milestone 2 — proves the abstraction.
```

Encoding is data-driven: each OpId maps to ordered `Encoding` recipes (e.g. imm8 form before imm32), recipes are small structs (prefix/opcode bytes/ModRM template/imm width/fixup slot), instantiated against RegInfo. Relocs and fixups flow straight into the glasm `Module`.

## Pipeline (arch-neutral driver, per-arch data)

MIR (post-optimize, verified) → ABI signature layout (params → reg/stack pieces, ret slots, va_list) → ISel → regalloc2 → frame/prologue/epilogue → (optional sched) → encode → glasm Module → ELF.

Exotic-target honesty: nothing in the pipeline assumes registers beyond what `RegInfo`/`OpcodeTable` declare; a stack-machine ISA declares one trivial class (or `needs_ra: false`), ISel emits stack ops, the encoder emits bytecode. Designed for but not implemented in these milestones.

## Scope decisions for milestone 1 (x86_64, Linux ELF)

- Integer subset first: all MIR int ops, casts, compares (+fused br/select), memory (alloca/load/store/gep), calls (direct/indirect/variadic/externs), aggregates via the same hidden-pointer convention `glcc_lower_cl` uses, globals + relocs (incl. narrow `__ptr32` via reloc records), switch (comparison chain; jump tables later), SysV va_list (port `emit_prelude`/`emit_va_arg` logic).
- Deferred, with clean early errors ("native backend: X not yet supported"): floats/vectors, atomics, TLS, PIC, EH (Itanium port of `FuncEh`), inline asm, Windows/COFF (glasm emits ELF only), F80 (match whatever strategy glcc_lower_cl uses today).

## Driver integration

`-fbackend=cranelift|native` (default cranelift). New `emit_object_native` in `src/driver.rs` as a sibling of `emit_object` (driver.rs:1349), called from `compile_source`/`compile_mir_source`; takes the same MIR module + `Target` mapping. Native asserts supported target, else stable error message.

## Milestones (small steps, always green, `cargo build` after every edit per AGENTS.md)

- **M0 — framework seam**: crate skeleton, machine IR, TargetIsa, pass pipeline, opcode/encoding table infra, regalloc2 adapter, driver flag, asm printer. End state: `int main(){return 42;}` compiles via `-fbackend=native`, links, runs. Passes are individual `impl` steps over MFunction so a future scheduler/plug-in pass slots in without touching selection.
- **M1 — x86_64 integer correctness**: full integer subset above; exec-test harness (`tests/exec.rs`: MIR text → `parse_module` → `optimize` → native emit → link with cc → run, exit-code assertions, modeled on `jit_run_main`); GNU-as differential tests for encoders (modeled on `glasm/tests/riscv_diff.rs`); ctestsuite (`tools/ctestsuite.bash`) growing pass rate vs cranelift on same inputs.
- **M2 — riscv64**: `rv64/` TargetIsa + LP64D ABI port + encoder; same exec tests under qemu (abi_probe model); ctestsuite riscv64. Fix any framework APIs that turned out x86-centric.
- **M3 — scheduling + fusion**: real SchedModel-driven post-RA list scheduler (off by default); table-driven memory-operand folding pass (`allows-mem` flags in OpcodeTable); jump tables; branch layout.
- **M4 — completeness**: floats (SSE), vectors, atomics, TLS, PIC, EH/eh_frame, inline asm (route through the existing out-of-line wrapper text path), long double strategy, Windows/COFF if/when glasm gains a COFF writer.

## Verification

- Every milestone: `cargo build` + `cargo test -p glcc_codegen` (encoder diff tests, exec tests).
- M0/M1: driver smoke `glcc -fbackend=native` on small programs, run + diff output vs cranelift-built binaries; ctestsuite with `-fbackend=native`.
- Differential: same ctestsuite/torture inputs through both backends, compare exit/stdout and asm quality.
- Full workspace tests stay green (cranelift path untouched).

## Key files to reuse/port

- ABI classification: `crates/glcc_lower_cl/src/abi/mod.rs` (x86 SysV parts → `x64/abi.rs`; riscv LP64D parts → `rv64/abi.rs` later).
- Object emission: `crates/glasm/src/assemble.rs` (Module/Reloc/Fixup), `crates/glasm/src/elf.rs` (writer), `crates/glasm/src/encoding.rs` (FieldLayout).
- Test patterns: `jit_run_main` (`crates/glcc_lower_mir/src/lower/tests.rs:1009`), `crates/glasm/tests/riscv_diff.rs`, `tools/ctestsuite.bash`, `crates/abi_probe`.
- Driver seams: `emit_object` (`src/driver.rs:1349`), `compile_mir_source` (`src/driver.rs:2250`).