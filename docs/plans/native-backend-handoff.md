# Handoff: glcc native codegen backend (`glcc_codegen`) — next steps

**Read this first.** Everything below reflects the exact state of the worktree
(uncommitted; branch `master`, plus an unrelated untracked file `i` the user
had before this work — leave it alone).

## Mission (user-approved plan)

Custom machine-code backend for GLCC to sit beside (not replace) the
cranelift backend (`glcc_lower_cl`). x86_64 first, riscv64 second. Chosen by
`-fbackend=native` (default remains cranelift). Architecture requirements
from the user:
- instruction selection + scheduling **table/data-driven**, trivial to extend
- easy to add exotic targets later (stack machines / VMs) — `TargetIsa`
  config has `needs_ra()`, framework pseudos, pass pipeline are arch-neutral
- correctness/robustness first; user picked **regalloc2** for RA and
  **x86_64-first** ordering via explicit questions.

Full approved plan was presented via ExitPlanMode; milestones:
M0 framework seam ✅ → M1 x86_64 integer correctness (we are here, ~90%)
→ M2 riscv64 → M3 scheduling + memory-operand fusion + jump tables
→ M4 floats/vectors/atomics/TLS/PIC/EH/inline-asm.

## Current state (verified end of session)

- `cargo build` workspace: **green**. `crates/glcc_codegen` is registered in
  workspace + root Cargo.toml deps.
- ctestsuite x86_64 (`CFLAGS_EXTRA="-fbackend=native" ./tools/ctestsuite.bash
  --targets=x86_64`): **210/220 pass** — 0 RUN_FAIL, 0 OUTPUT_FAIL,
  0 timeout; the only 10 failures are COMPILE_FAIL, all confirmed planned
  M4 gaps (2026-11-08 session): 4× float/double (00113/00123/00119/00174/
  00175), variadic *definition* (00140), stack call args (00170),
  aggregate param `{char[1]}` (00204), WideInt/aggregate load "scalar
  width 0" (00195), aggregate/empty-struct load (00216). **M1 goal
  "220 minus planned gaps" is met.**
- Manual checks pass: `int main(){return 42;}`, add/fib recursion,
  printf("hello %d\n", 6*7), puts, write(2), string literals, .rodata,
  .bss, .data, init_array, direct+PLT calls, div/idiv.

## Architecture (what exists)

`crates/glcc_codegen/src/`:
- `machine.rs` — Machine IR: `MInst {op: OpId, width: Width, ops: SmallVec<[Operand;4]>, branch: Option<BranchInfo>}`,
  `Operand = Reg(V/P/FI/Spill) | Imm | FrameIndex | Mem{base,index,scale,disp,sym} | Sym | FixedReg(Reg, PReg)`,
  `MFunction/MBlock{params,insts,succs}`, `FrameInfo{slots[{size,align,offset}],frame_size,spill_start}`.
  Framework pseudos OpId 0..16: MOVE, SPILL, RELOAD, RET, JMP, UNREACHABLE.
- `isa.rs` — `TargetIsa` trait (reginfo/opcodes/patterns/abi/select_custom/
  const_move_op/lea_op/encode_inst/needs_ra), `RegInfo` (pregs, preferred/
  non-preferred, **scratch**), `OpcodeTable{ops: Vec<OpSpec>}` (OpSpec:
  name, slots: Vec<SlotSpec>, flags{two_addr,branch,call,clobbers}),
  `AbiImpl` (ret_loc/param_loc/arg_regs/ret_reg/caller_saved/emit_prologue/
  insert_epilogues), `EncOut{bytes,relocs,block_refs}` + `RelocReq{at,size,
  pcrel,addend,sym}`.
- `sel/mod.rs` — ISel driver + declarative `PatternTable` (Pattern{kind:
  InstKind, res_max, lhs/rhs: Shape, emit: Vec<Emit>}, SlotSel::{Result,
  Opnd, OpndImm, Imm, MemOf}). `FuncSel` — value→ValLoc(Reg|Slot) map,
  const materialization per block, `emit/emit_branch/new_block/set_cur/
  slot/set_reg/mark_fused`. **Critical-edge splitting** + **dead-block
  pruning** (both required by regalloc2) live here.
- `ra.rs` — regalloc2 adapter. `collect_operands` derives RA operands from
  OpSpec slots; special-cases MOVE/RET/pseudos and **call-flagged ops**
  (dynamic operands: FixedReg before target = def Late, after = use Early,
  indirect callee = Reg use; call clobbers exclude result-def pregs).
  `allocate()` runs regalloc2, rebuilds blocks from plans; edits placed
  After(branch) are moved **before** the branch; MOVE from physical reg =
  plain Any def (do NOT pin — pinning put values in rax across calls).
  Reuse-constraint defs must be `OperandPos::Late` (regalloc2 asserts).
- `frame.rs` — slot offsets **grow downward**: slot spans
  `[rbp-offset, rbp-offset+size)`; `offset = align_up(cursor, align) + size`.
  Resolves `Reg::FI` bases → rbp-relative, then prologue/epilogue.
- `sched.rs` — SchedModel data table stub (program order; real scheduler = M3).
- `object.rs` — per-function TextBuilder (encode, patch intra-fn branches +
  direct calls to strong local defs, else ELF relocs R_X86_64_PC32/PLT32/
  64/32); globals→.data/.rodata/.bss (skip `external` as definitions!),
  DataReloc→Reloc, `.init_array`. Emits via `glasm::assemble::Module` +
  `glasm::elf::write_module_elf(Arch::X86_64)`.
- `printer.rs` — debug asm dump (GLCC_NATIVE_DUMP prints before/after RA).
- `x64/` — `tables.rs` (**OpId space = 16 + enum index; OPCODES table is
  padded to match — keep OP_COUNT = last enum variant + 1**), selection
  patterns, `ENCODINGS` recipes; `enc.rs` (REX/ModRM/SIB/imm encoder;
  **REX gotchas**: byte ops with hw 4..8 need REX-with-no-bits (force8),
  incl. Movzx8/Movsx8 sources and 8-bit mem ops; two-byte opcodes 0F...
  must come AFTER the REX — `emit_rm` takes `&[u8]` opcode slices);
  `abi.rs` (SysV scalars only); `mod.rs` (X64_ISA, hooks: Entry param
  pinning, Alloca→lea at definition site (entry block; do NOT lazily
  materialize — breaks dominance), GEP (const folding + scale/imul),
  calls via `emit_call_inst` with FixedReg operands, icmp/select/casts,
  divide (Cqo/XorRdx setup insts modeling RDX, fixed-def/early-use
  pattern), switch = cmp/jcc chain, terminators).

Driver: `src/driver.rs` — `Backend{Cranelift,Native}` on Job, `-fbackend=`
parse, `emit_object_native()` dispatches; native returns empty asm_text
(printer output is debug-only, goes to stderr under GLCC_NATIVE_DUMP).

## In-flight / immediately next

(The 2026-11-08 session cleared all RUN/OUTPUT/TIMEOUT failures: 192 → 210.
Four root causes, all fixed — see "Bugs fixed 2026-11-08" below.)

1. **Next up per M1 finish: add `crates/glcc_codegen/tests/exec.rs`** —
   MIR text → `parse_module` → `optimize` → `emit_module` → write .o to
   tempdir → link with cc → run → assert exit/stdout (model:
   `jit_run_main` in `crates/glcc_lower_mir/src/lower/tests.rs:1009`;
   MIR text format in `docs/edg-mir-backend.md`). Also encoder diff
   tests vs GNU as (model: `crates/glasm/tests/riscv_diff.rs`).
2. Remaining 10 COMPILE_FAIL are all planned M4 gaps: floats (F32/F64
   params + float loads), aggregate params (Struct), stack call args,
   variadic function *definitions*, WideInt/aggregate loads
   (`unsupported scalar width 0`, `cannot select Load`).

### Bugs fixed 2026-11-08 (keep in mind as bug-pattern examples)

- **CallRm encoded operand 0, not the callee.** Call instructions have
  dynamic operands (result FixedReg first), so the callee cannot live
  at a fixed slot; `Enc::CallRm` now picks the one plain `Reg` operand.
- **icmp/switch/test compared at W64 regardless of operand width.** A
  negative i32 in a register (zero-extended by the load) compared at
  W64 reads garbage upper bits → `i >= 0` always true. `icmp_width()`
  now sizes CmpRR from the MIR operand type; TestRR on a bool is W8;
  switch CmpI uses the scrutinee width.
- **Switch chain used cc `0xE` for equality** — that is JLE; equality
  is cc 0x4 (`icc(IcmpPred::Eq)`). Made every case branch take the
  default instead of its case.
- **Entry param pins ran as a broken parallel move.** regalloc2 assigns
  each pin vreg freely, so pin b's dst preg can be pin c's src preg and
  the sequential MOVEs clobber it (3-arg calls got arg3 = arg2).
  `resolve_entry_pins` in ra.rs now reorders the entry block's leading
  reg←reg MOVE run as the parallel move it semantically is, cycles via
  the scratch preg.
- **GEP scaled array indexing by the whole array size.** `gep %arr [i]`
  on `ptr([i32 x 10])` stepped by 40 not 4; `step_size()` matches the
  cranelift `gep_addr` semantics (array step = elem size).

## Known sharp edges (do not re-trip)

- regalloc2: blocks must all be reachable + end in branch/ret (prune dead
  blocks; UNREACHABLE pseudo counts as ret); no entry liveins (entry params
  = pinning MOVEs only, no machine block params on entry); Reuse defs Late;
  fixed def + clobber of same preg is illegal (call clobbers exclude the
  result preg — handled dynamically in Adapter::new); an inst cannot use a
  vreg it also defines (no self-xor for the variadic %al zero — use mov v,0);
  scratch must be reserved in RegInfo.scratch (r11 on x64, removed from
  allocatable) or regalloc2 steals callee-saved regs.
- Two-operand x86 ops: ISel emits 3-slot generic form [dst,a,b], spec has
  Reuse(1) on dst; **every real operand must have a slot** (ImulRR bug:
  missing third slot made regalloc2 drop the operand silently → wrong code).
- Call instructions (Call/CallRm) have **dynamic operand lists** (result
  FixedReg, callee Sym/Reg, variadic %al pin, arg FixedRegs) — the encoder
  cannot use fixed slots; CallRm finds the plain `Reg` operand, direct
  Call finds the `Sym`. New call-shape code must not assume slot order.
- **Compare/branch/select/switch widths must come from the MIR operand
  type** (`value_width`), never hardcoded W64: 32-bit values in registers
  are zero-extended, so W64 compares read garbage upper bits.
- Entry pinning MOVEs are a parallel move — `resolve_entry_pins` reorders
  them post-RA; if you touch entry param handling, keep that invariant.
- Frame slots overlap bug pattern: any "wrong value in memory" symptom —
  check slot offsets for overlap first.
- String/global symbols: pre-create ALL symbols before function encoding
  (functions reference globals defined later); external globals must not
  be emitted as definitions (stdout interposition bug — libc got a zeroed
  .bss `stdout`).
- `assemble::Module` symbols: glasm elf.rs suppresses non-referenced local
  symbols; fine.
- `i` untracked file at repo root is the user's; don't touch. Never
  `git stash` (user has a precious stash; see memory).
- Don't commit unless asked; user commits themselves. Small steps, `cargo
  build` after every edit (AGENTS.md). Don't run broad `find /` searches.

## Next milestones (after RUN/OUTPUT fails are green)

- **M1 finish**: ctestsuite 220/220 minus planned-gap tests; then add
  `crates/glcc_codegen/tests/exec.rs`: MIR text → `parse_module` →
  `optimize` → `emit_module` → write .o to tempdir → link with cc → run →
  assert exit/stdout (model: `jit_run_main` in
  `crates/glcc_lower_mir/src/lower/tests.rs:1009`; MIR text format in
  `docs/edg-mir-backend.md`). Also encoder diff tests vs GNU as (model:
  `crates/glasm/tests/riscv_diff.rs`).
- **M2 riscv64**: `rv64/` TargetIsa (LP64D ABI port from
  `glcc_lower_cl/src/abi/mod.rs` riscv parts; encoder can model on
  `crates/glasm/src/riscv.rs` reloc/fixup machinery); exec tests under
  qemu (`crates/abi_probe` pattern); add `Arch::Riscv64` to
  glcc_codegen::Arch + driver mapping + glasm::Arch::Riscv64 in object.rs.
- **M3**: post-RA list scheduler driven by SchedModel; memory-operand
  folding (allows-mem in OpSpec); jump tables for switch; remove the
  else-jump after conditional branches when layout already falls through
  (branch layout pass).
- **M4**: SSE floats, aggregate ABI (port eightbyte voting from
  glcc_lower_cl::abi), atomics, TLS, PIC, EH (Itanium, port FuncEh),
  inline asm (out-of-line wrapper text path), variadic definitions
  (register-save-area va_list).

## Debug env vars (in code, cheap to keep)

- `GLCC_NATIVE_DUMP` — before/after-RA machine IR of every function.
- `GLCC_RA_DEBUG` — unreferenced-vreg scan in the RA adapter.
- `GLCC_RA_DEBUG2` — per-inst regalloc2 operand dump.
- Consider removing/ad gating these when M1 closes.

## Testing quick reference

```
cargo build
echo 'int main(){return 42;}' > /tmp/a.c && ./target/debug/glcc -fbackend=native -o /tmp/a /tmp/a.c && /tmp/a; echo $?
CFLAGS_EXTRA="-fbackend=native" ./tools/ctestsuite.bash --targets=x86_64 -j 16
cargo test -p glcc_codegen   # (no tests yet — exec.rs is next)
cargo test --workspace       # cranelift path untouched, should stay green
```
