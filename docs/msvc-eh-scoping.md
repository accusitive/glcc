# MSVC ABI exception handling on the native backend — scoping

**Status:** scoping/analysis only; no code changes. Written 2026-12-05.

**Question:** what does it take to make the native backend (`glcc_codegen`, no
Cranelift) produce correct MSVC-ABI exception handling for
`x86_64-pc-windows-msvc`?

## 0. Bottom line

Two independent deliverables hide behind that question.

1. **C SEH** (`__try`/`__except`/`__finally`) on MSVC Windows. This is
   self-contained: a front-end surface, a small amount of MIR/region
   metadata, `_SCOPE_TABLE` emission, `__C_specific_handler`, and funclets.
   It does **not** need EDG, C++ RTTI, or the MSVC C++ standard library. It
   is achievable now.
2. **C++ MSVC EH** (`throw`/`catch`, cleanups, `_CxxThrowException`,
   `__CxxFrameHandler3|4`, `_ThrowInfo`/`_TypeDescriptor`, funclets). The
   backend half is a large but well-understood codegen project. The
   front-end half is **currently blocked**: the vendored EDG is configured
   for the Itanium C++ ABI (`__EDG_IA64_ABI=1`, `IA64_ABI=1`,
   `DO_IL_LOWERING=1`) with only Microsoft *record layout* overrides. It
   cannot emit MSVC name mangling, MSVC vtables, MSVC RTTI, or MSVC EH.
   `edg/src/targ_def.h` explicitly rejects the Microsoft pointer-to-member
   representation in IL-lowering builds.

The important consequence: **MSVC C++ EH is not independently useful.** An
object that uses MSVC EH but the Itanium C++ ABI cannot interoperate with
`msvcprt`/MSVC-compiled C++ (different symbol names, vtables, `type_info`,
`std::` types). If the goal is interop with the MSVC world, MSVC EH is one
slice of a much larger "MSVC C++ ABI" project, gated on the C++ front end.
If the goal is only "C code on Windows can catch SEH faults and run
`__finally`", track 1 delivers it without that dependency.

Recommendation:

- **Do track 1 (C SEH) now.** It is independently valuable, exercises the
  funclet/unwind/COFF machinery that track 2 also needs, and is testable
  end-to-end on a Windows CI runner with the MSVC CRT.
- **Spike track 2's backend** against hand-written MIR (metadata bytes,
  funclets, throw/catch runtime) so the codegen design is settled, but **do
  not commit to user-visible C++ MSVC EH** until the front-end ABI question
  is answered.
- **Treat the EDG ABI decision as a gate**, not a background task. Options
  and their costs are in §G8.

| Track | Needs | Rough effort | User-visible payoff |
|---|---|---|---|
| C SEH | front-end syntax, region metadata, `_SCOPE_TABLE`, `__C_specific_handler`, funclets, x64 unwind | 4–6 weeks | `__try/__except/__finally` in C on MSVC |
| C++ MSVC EH (backend) | everything in C SEH plus `FuncInfo`, state machine, catch objects, `_CxxThrowException`, RTTI | 2–4 months | none until the front end can emit the MSVC C++ ABI |
| C++ MSVC ABI (front end) | EDG MSVC-ABI configuration or a different front end; mangling, vtables, RTTI, `std` interop | unknown, potentially months | makes the backend work usable |

Effort figures are order-of-magnitude, not commitments.

## 1. Scope and non-goals

**In scope**

- `x86_64-pc-windows-msvc` (`Target::WINDOWS_X86_64`, `Env::Msvc`).
- Native backend only: `glcc_codegen` + `glasm` COFF + driver.
- C++ exception handling: `throw`, `try`/`catch`, cleanups, rethrow,
  `catch(...)`, `noexcept`, nested EH, exceptions crossing frames.
- C structured exception handling: `__try`, `__except`, `__finally`,
  `__leave`, filter expressions, `GetExceptionInformation`/
  `GetExceptionCode`, hardware exceptions.
- MSVC metadata: `.pdata`, `.xdata`, `UNWIND_INFO`, `FuncInfo`,
  `_ThrowInfo`, `_TypeDescriptor`, MSVC RTTI, `SCOPE_TABLE`.
- Driver/runtime: backend target gating, MSVC CRT/C++ runtime link line,
  `/EHsc`-equivalent defaults.

**Out of scope (for this document)**

- Cranelift (explicitly ignored).
- 32-bit x86 (`_except_handler3`/`4`, FS-chain registration,
  `EHRegistrationNode`). x64 only.
- ARM64 Windows. Same conceptual model, different unwind codes and funclet
  registers; not designed here.
- `/EHa` asynchronous EH, C++/CLI, WinRT, SJLJ, and SEH continuation
  semantics beyond the documented `__except` model.
- Reconfiguring or replacing EDG in this document; §G8 frames the decision.

## 2. Current state

### 2.1 MIR models Itanium EH

`glcc_mir` has a deliberately Itanium-shaped EH surface:

- `Function::personality: Option<Extern>` (`crates/glcc_mir/src/ir/mod.rs:887`).
- `Terminator::Invoke { callee, args, sig, normal, normal_args, unwind }`
  (`ir/mod.rs:724`): a call whose exceptional edge lands in a `.lpad` block
  with the unwinder's two payload values as block params.
- `BlockData::lpad: Option<SmallVec<[LpadClause; 2]>>`;
  `LpadClause::{Catch(Global), CatchAll, Cleanup}` (`ir/mod.rs:830`). The
  clause list is the function's type table; `InstKind::EhTypeId` indexes it
  (`ir/mod.rs:470`).
- `Terminator::Resume { exn, sel }` (`ir/mod.rs:738`), lowered to
  `_Unwind_Resume`.

Landing pads are ordinary CFG blocks. The native backend turns each invoke
into a call plus a forwarding trampoline that the unwinder enters
(`crates/glcc_codegen/src/x64/call.rs:391-441`); the selection layer records
the type table, filters, and unwind-only edges
(`crates/glcc_codegen/src/sel/mod.rs:153-201`, `442-449`).

This model is a good match for Itanium LSDA and a poor match for MSVC. MSVC
has no "landing pad" reached directly by the unwinder: the personality calls
an out-of-line **funclet** with the parent frame pointer, and catch/cleanup
bodies are separate code regions with their own `.pdata` entries. There is
also no `Invoke`-only notion of a call site: the MSVC IP-to-state map covers
the whole function body, not just calls, and C SEH scope tables cover whole
IP ranges.

### 2.2 Native backend EH emission

`crates/glcc_codegen/src/eh.rs` emits Itanium metadata by hand:

- ELF: `.eh_frame` CIE/FDEs and `.gcc_except_table` LSDAs; a `zPLR` CIE
  carries `__gxx_personality_v0` (`eh.rs:263-451`).
- Win64: `emit_seh` (`eh.rs:468-608`) writes `.pdata` `RUNTIME_FUNCTION`s
  and `.xdata` `UNWIND_INFO`. Functions with a personality get
  `UNW_FLAG_EHANDLER|UHANDLER`, the handler RVA points at
  `__gxx_personality_seh0`, and the Itanium LSDA bytes follow the unwind
  codes in `.xdata`.
- The unwind codes cover only `UWOP_PUSH_NONVOL` and
  `UWOP_ALLOC_SMALL|LARGE`; `FrameRegister = 0` (no `SET_FPREG`).
  `FuncFrame` (`eh.rs:22`) carries `start`, `len`, `saved`, `prologue_ends`,
  `stack_adjust`, and `eh`; `FuncEh` (`eh.rs:36`) carries the personality
  symbol, type table, call-site list, and LSDA offset.
- This is the **mingw** model: Itanium LSDA wrapped in SEH. It is correct
  for mingw-w64 (libgcc's `__gxx_personality_seh0`), but it is not the MSVC
  model and cannot be linked against `msvcprt`.

`crates/glcc_codegen/src/object.rs:208-234` builds the `FuncFrame`/`FuncEh`
from the selected function and calls `crate::eh::emit` at `object.rs:251`.

### 2.3 Win64 frame and unwind

`crates/glcc_codegen/src/x64/abi.rs`:

- `Win64` ABI (`abi.rs:23`, `158`).
- `prologue` (`abi.rs:266`) pushes `rbp`, sets `rbp = rsp`, pushes
  callee-saved registers, then subtracts the frame; Windows frames larger
  than 4 KiB are probed page by page (`probe_frame`, `abi.rs:316`).
- `epilogues` (`abi.rs:347`) restores `rsp`, pops the callee-saved
  registers, restores `rbp`, then `ret`.

A frame pointer already exists, which is useful: MSVC's `dispFrame` and
`dispCatchObj` are frame-relative. But the unwind info does not describe
`rbp` as a frame register, and there is no notion of a funclet entry, a
parent frame pointer, or a `catchret`.

### 2.4 COFF writer

`crates/glasm/src/coff.rs` writes COFF via the `object` crate. Relocations
are either an explicit `r_type` or derived from `(pcrel, size)`:

- `(true, 4)` → `IMAGE_REL_AMD64_REL32`; `(false, 8)` → `ADDR64`;
  `(false, 4)` → `ADDR32` (`coff.rs:40-52`).
- `RelocKind::Abs32NB` maps to `IMAGE_REL_AMD64_ADDR32NB`
  (`crates/glcc_codegen/src/x64/mod.rs:153`), exactly what `.pdata`/`.xdata`
  need.
- `.pdata`/`.xdata` are emitted as `SectionFlags::Rodata`, 4-byte aligned
  (`eh.rs:476-477`), and the COFF writer maps `ReadOnlyData` to the right
  section kind (`coff.rs:26-32`).

What is missing is not the relocation machinery; it is the *content*:
`RUNTIME_FUNCTION` for funclets, `UNWIND_INFO` with a handler RVA, and the
language-specific handler data (`FuncInfo`, `SCOPE_TABLE`, `_ThrowInfo`).

### 2.5 Driver and link

- `NativeBackend::supports` accepts `(Windows, x86-64)` only when
  `target.env == Env::Gnu` (`crates/glcc_backend/src/native.rs:45-53`).
  MSVC Windows is rejected before codegen.
- `msvc_link_command_with` adds `libcmt.lib`, `kernel32.lib`, `user32.lib`
  when the glcc runtime is wanted (`src/driver/link.rs:83`). It does not add
  `vcruntime.lib`, `msvcprt.lib`, or any C++ runtime.
- `default_link_libs` returns an empty list for `Flavor::Cpp` + Windows +
  `Env::Msvc` (`src/driver/job.rs:319-327`), on the assumption that
  `link.exe`'s CRT carries the C++ runtime.
- `src/driver/run.rs:302-323` appends EDG's `libC.a` only on Linux. On
  Windows, the C++ runtime is whatever the host toolchain provides; for
  MSVC that would need to be `msvcprt`/`vcruntime`.

### 2.6 Front end

- The C front end has no `__try`/`__except`/`__finally` syntax; a search
  over `crates/glcc_frontend`, `crates/glcc_lower_mir`, and `crates/glcc_mir`
  finds no SEH handling.
- The C++ front end is EDG. `crates/edg-sys/build.rs:742` unconditionally
  predefines `__EDG_IA64_ABI=1`; `edg/src/defines.h:1839` defaults
  `IA64_ABI` to `1`; `DO_IL_LOWERING=1` is in
  `edg/cmake/macro-conf/default/cpfe.cmakedef:5`. The Windows build only
  overrides Microsoft *bit-field/record layout* (`build.rs:372-378`), which
  is the mingw layout, not the MSVC C++ ABI.
- `edg/src/targ_def.h:2783` makes the constraint explicit:
  `TARG_MICROSOFT_PTR_TO_MEMBER_SIZING && DO_IL_LOWERING` is a compile
  error. The Microsoft pointer-to-member representation is incompatible
  with the IL-lowering path this bridge uses.
- `crates/edg-sys/bridge/mir_gen_be.cpp` lowers to Itanium EH:
  `__cxa_throw` (`:6440`), `__cxa_begin_catch` (`:5876`),
  `__cxa_end_catch` (`:3831`), `__cxa_rethrow` (`:6384`), personality
  `__gxx_personality_v0` (`:7480`).

## 3. What MSVC x64 EH actually requires

### 3.1 Unwind layer

Every function (and every funclet) needs an entry in `.pdata`:

```
RUNTIME_FUNCTION { u32 BeginAddress; u32 EndAddress; u32 UnwindInfoAddress; }
```

`BeginAddress`/`EndAddress`/`UnwindInfoAddress` are RVAs
(`IMAGE_REL_AMD64_ADDR32NB`). `.pdata` must be sorted by `BeginAddress`.

`UNWIND_INFO`:

```
u8  Version:3, Flags:5;
u8  SizeOfProlog;
u8  CountOfCodes;
u8  FrameRegister:4, FrameOffset:4;
UNWIND_CODE Codes[];          // 2 bytes each, padded to a 4-byte multiple
// if Flags & (UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER):
u32 ExceptionHandler;         // RVA of the personality / handler
// language-specific handler data follows (for MSVC: FuncInfo or SCOPE_TABLE)
```

Flags: `UNW_FLAG_NHANDLER=0`, `EHANDLER=1`, `UHANDLER=2`, `CHAININFO=4`. The
current emitter already produces `1 | (flags << 3)`, `SizeOfProlog`,
`CountOfCodes`, and `PUSH_NONVOL`/`ALLOC` codes. For EH functions it will
additionally need:

- a correct `FrameRegister`/`FrameOffset` (`SET_FPREG`) or a documented
  `dispFrame` that lets a funclet recover the parent frame base from the
  establisher frame;
- `UWOP_SAVE_NONVOL`/`UWOP_SAVE_NONVOL_FAR` if callee-saved registers are
  moved rather than pushed (not needed for the current push-based prologue,
  but funclets and future regalloc may change that);
- one `RUNTIME_FUNCTION` per funclet, each with its own prologue
  description.

### 3.2 C++ `FuncInfo` (FH3)

For `__CxxFrameHandler3`, the `UNWIND_INFO` handler RVA points at a
`FuncInfo`. On x64 the fields are image-relative 32-bit displacements
(`_EH_RELATIVE_FUNCINFO`):

```c
struct FuncInfo {
    unsigned magicNumber : 29;   // 0x19930522
    unsigned bbtFlags    : 3;
    int      maxState;           // highest state + 1; unwind map length
    int      dispUnwindMap;      // RVA of UnwindMapEntry[maxState]
    unsigned nTryBlocks;
    int      dispTryBlockMap;    // RVA of TryBlockMapEntry[nTryBlocks]
    unsigned nIPMapEntries;
    int      dispIPtoStateMap;   // RVA of IPToStateMapEntry[nIPMapEntries]
    int      dispUwindHelp;      // unwind helper displacement (x64)
    int      dispESTypeList;     // exception-spec list, 0 if unused
    int      EHFlags;            // 1 = synchronous only; 4 = noexcept(true)
};
```

`UnwindMapEntry { int toState; int action; }` (action = RVA of a cleanup
funclet). `TryBlockMapEntry { int tryLow, tryHigh, catchHigh, nCatches; int
dispHandlerArray; }`. `HandlerType { u32 adjectives; int dispType; int
dispCatchObj; int dispOfHandler; int dispFrame; }`. `IPToStateMapEntry { u32
Ip; int State; }`.

Semantics that matter:

- State `-1` is the blank state (nothing to unwind). States are dense and
  non-negative; `maxState` is one past the highest.
- `tryLow..tryHigh` is the inclusive range of states inside the `try` block;
  `catchHigh` is one past the last catch state. The runtime maps the faulting
  IP to a state via the IP-to-state table, walks the unwind map from that
  state down to `tryLow` running cleanup funclets, then selects a handler
  from the try-block map.
- `dispFrame` is the displacement from the establisher frame to the
  function's frame base; `dispCatchObj` is the catch object's offset from
  that base. Both must be stable constants for a given function (no dynamic
  stack allocation that moves the base, or the base must be the frame
  pointer).
- `EHFlags & 1` means synchronous exceptions only; `EHFlags & 4` marks
  `noexcept(true)` so the runtime can terminate instead of continuing to
  unwind.

FH4 (`__CxxFrameHandler4`) is a newer, compressed format (no magic number; a
header byte plus variable-length records) and is the default for modern
MSVC. **Target FH3 first**: it is documented, stable, and still supported by
the current `vcruntime`; FH4 can be a later compatibility/size optimization.

### 3.3 Funclets

MSVC outlines catch and cleanup bodies into **funclets**: code regions
inside the same logical function, but with their own entry point, their own
stack frame for outgoing calls, and their own `.pdata`/`UNWIND_INFO`.

- A catch funclet is called with `RCX = catch object`, `RDX = establisher
  frame` (the parent's frame pointer / parent-frame base). A cleanup funclet
  is called with `RDX = establisher frame` (no catch object).
- The funclet recovers the parent's locals from the establisher frame plus
  `dispFrame`; it must not assume the parent's `rsp`.
- Catch funclets themselves carry `UNW_FLAG_EHANDLER` and point at the
  parent's `FuncInfo` (so a `try` inside a `catch` can throw); cleanup
  funclets do not carry a handler.
- `catchret`/`cleanupret` are not ordinary `ret`: they restore the parent's
  stack pointer and transfer control to the parent's continuation block,
  bypassing the personality's call frame.
- The parent function's `TryBlockMapEntry.dispHandlerArray` points at
  `HandlerType`s whose `dispOfHandler` is the funclet entry RVA;
  `UnwindMapEntry.action` is a cleanup funclet RVA.

The current native backend has no concept of a second entry point in a
function, no parent-frame argument, and no non-standard return. This is the
largest codegen gap.

### 3.4 Throw side and RTTI

MSVC throws with:

```c
void _CxxThrowException(void *pExceptionObject, _ThrowInfo *pThrowInfo);
```

`_ThrowInfo` (image-relative on x64):

```c
struct _ThrowInfo {
    u32 attributes;                 // TI_IsConst/Volatile/Unaligned/Pure/WinRT
    int pmfnUnwind;                 // RVA of the destructor for the thrown object
    int pForwardCompat;             // usually 0
    int pCatchableTypeArray;        // RVA of _CatchableTypeArray
};
struct _CatchableTypeArray { int nCatchableTypes; int arrayOfCatchableTypes[]; };
struct _CatchableType {
    u32 properties;                 // CT_IsSimpleType/ByReferenceOnly/HasVirtualBase/...
    int pType;                      // RVA of _TypeDescriptor
    PMD thisDisplacement;           // { int mdisp, pdisp, vdisp; }
    int sizeOrOffset;               // object size, or offset for by-reference-only
    int copyFunction;               // RVA of the copy constructor, or 0
};
struct _TypeDescriptor {
    void *pVFTable;                 // MSVC RTTI vftable
    void *spare;
    char  name[];                   // decorated type name
};
```

Catch matching uses `_TypeDescriptor` identity/hierarchy and the
`_CatchableType` list; `catch(...)` is `HT_IsStdDotDot` with a null type.
Rethrow, `std::current_exception`, `std::exception_ptr`, and
`std::uncaught_exceptions` all go through the MSVC runtime.

MSVC RTTI is a different layout from Itanium:
`RTTICompleteObjectLocator`, `RTTIClassHierarchyDescriptor`,
`RTTIBaseClassArray`, `RTTIBaseClassDescriptor`; `type_info` has MSVC's
layout and `raw_name()`/`name()` behavior; `dynamic_cast`/`typeid` use
`__RTDynamicCast`/`__RTtypeid`. If glcc's C++ objects use Itanium RTTI, they
cannot be caught by MSVC code and vice versa. This is the second front-end
gate.

### 3.5 C structured exception handling

C `__try`/`__except`/`__finally` on x64 uses the C personality
`__C_specific_handler` with a `SCOPE_TABLE` as the handler data:

```c
struct SCOPE_TABLE {
    u32 Count;
    struct {
        u32 BeginAddress;   // RVA, inclusive
        u32 EndAddress;     // RVA, exclusive
        u32 HandlerAddress; // filter/finally funclet RVA, or 1 for catch-all
        u32 JumpTarget;     // __except body RVA, or 0 for __finally
    } ScopeRecord[Count];
};
```

- `__except`: `HandlerAddress` is the filter funclet (or `1` for
  `__except(EXCEPTION_EXECUTE_HANDLER)`); `JumpTarget` is the `__except`
  body. The filter funclet receives `RCX = EXCEPTION_POINTERS*`, `RDX =
  establisher frame`, and returns `EXCEPTION_EXECUTE_HANDLER (1)`,
  `EXCEPTION_CONTINUE_SEARCH (0)`, or `EXCEPTION_CONTINUE_EXECUTION (-1)`.
- `__finally`: `HandlerAddress` is the finally funclet, `JumpTarget = 0`.
  The runtime invokes it on both the normal and exceptional paths.
- `__leave` jumps to the end of the `__try` region (the compiler emits the
  jump; no runtime table entry is needed for it).
- The table is IP-range based, so it covers faults anywhere in the `try`
  body, not just calls. This is why C SEH needs explicit region boundaries
  in MIR, not just `Invoke` sites.
- `GetExceptionInformation()`/`GetExceptionCode()` read the filter's
  argument; `__exception_code`/`__exception_info`/`__abnormal_termination`
  are macros over the same state.

This is a much smaller surface than C++ EH: no `FuncInfo`, no state machine,
no RTTI, no `_ThrowInfo`, no catch objects. It is the right first target.

### 3.6 Itanium vs MSVC at a glance

| Concern | Current (Itanium, mingw) | MSVC x64 |
|---|---|---|
| Personality | `__gxx_personality_v0` / `__gxx_personality_seh0` | `__CxxFrameHandler3` (or FH4) / `__C_specific_handler` |
| Metadata | `.eh_frame` + `.gcc_except_table` LSDA | `.pdata` + `.xdata`: `UNWIND_INFO` + `FuncInfo`/`SCOPE_TABLE` |
| Call-site description | LSDA call-site table (call ranges) | IP-to-state map (whole body) / scope-table IP ranges |
| Handler body | inline landing-pad block | out-of-line funclet (separate `.pdata`) |
| Parent frame | unwinder-provided context | `RDX` establisher frame + `dispFrame` |
| Catch object | landing-pad payload | `RCX` catch object + `dispCatchObj` |
| Cleanup | `Cleanup` clause in the pad | `UnwindMapEntry.action` funclet |
| Type info | Itanium `std::type_info` | MSVC `_TypeDescriptor` + RTTI |
| Throw | `__cxa_throw` | `_CxxThrowException` |
| C SEH | not modeled | `__C_specific_handler` + `SCOPE_TABLE` |
| Interop | libstdc++/libsupc++ | `msvcprt`/`vcruntime` |

## 4. Gap analysis

### G1 — Target gating and driver

`NativeBackend::supports` rejects MSVC Windows (`native.rs:45-53`). The
driver's MSVC link line adds only `libcmt.lib`, `kernel32.lib`,
`user32.lib` (`link.rs:83`); `default_link_libs` is empty for C++ MSVC
(`job.rs:319-327`); `run.rs` only adds EDG's `libC.a` on Linux
(`run.rs:302-323`). Enabling the target also means:

- selecting the right CRT flavor (`/MT` `libcmt` vs `/MD` `msvcrt`/
  `msvcrtd`) and the matching C++ runtime (`msvcprt`/`msvcprtd`);
- linking `vcruntime.lib` (or the import lib) for `__C_specific_handler`,
  `_CxxThrowException`, `__CxxFrameHandler3|4`, `__RTtypeid`,
  `__RTDynamicCast`;
- defining the target's preprocessor ABI macros (`_MSC_VER`, `_M_X64`,
  `_CPPUNWIND`, `_EXCEPTIONS`, `_HAS_EXCEPTIONS`) consistently with the
  chosen mode;
- `-EHsc`/`-EHs-`/`-EHc-`/`-EHa` flag plumbing and the `EHFlags`/`noexcept`
  behavior;
- `/GS` and `__security_cookie` if stack protection is enabled (a
  `GSHandlerCheck` chained unwind handler; can be deferred by not emitting
  `/GS` initially).

### G2 — MIR cannot express the MSVC model

The existing `Invoke`/`.lpad`/`Resume` model is call-site-oriented. MSVC
needs:

- **state numbers** attached to regions/blocks (for the IP-to-state map and
  unwind map);
- **structured try/catch/cleanup regions** with ordering and nesting (for
  `TryBlockMapEntry` and `UnwindMapEntry`);
- **funclet bodies** that are not ordinary CFG blocks reached by a
  trampoline (they are separate entry points with a parent-frame argument
  and a `catchret`/`cleanupret` terminator);
- **C SEH regions** with explicit begin/end IP ranges (for `SCOPE_TABLE`),
  including filter expressions and `__finally` bodies;
- a **catch object** concept (allocation in the parent frame, copy
  construction, `dispCatchObj`).

There are three plausible designs:

1. **Target-neutral EH pads in MIR** (LLVM-like `CatchSwitch`/`CatchPad`/
   `CleanupPad`/`CleanupReturn`/`CatchReturn`). Cleanest long-term, lowers to
   either LSDA or MSVC. Cost: new terminators, verifier, parser/printer,
   pass interactions, and a rewrite of the EDG emitter's EH shape. This is
   the right design if MSVC C++ is a committed goal.
2. **Backend-local MSVC outlining** from the existing `Invoke`/`.lpad` CFG.
   Avoids MIR churn but requires reconstructing structured regions and
   handler order from a CFG with landing pads, and still needs region/state
   annotations. Fragile for nested cleanups.
3. **A small, explicit SEH/EH-region annotation layer** on blocks
   (`eh_scope`, `eh_state`, region table on `Function`) plus backend
   outlining. Least invasive, enough for C SEH, and a stepping stone to (1).

Recommendation: (3) for C SEH now; (1) if/when C++ MSVC becomes committed.
Do not build (2).

### G3 — No MSVC metadata emitter

`eh.rs` emits only LSDA/`.eh_frame`/mingw `.pdata`. Missing:

- `FuncInfo`, `UnwindMapEntry`, `TryBlockMapEntry`, `HandlerType`,
  `IPToStateMapEntry`;
- `SCOPE_TABLE`;
- `_ThrowInfo`, `_CatchableTypeArray`, `_CatchableType`, `_TypeDescriptor`;
- MSVC RTTI structures and `type_info`;
- image-relative relocations against `.text`/`.xdata`/`.rdata` symbols (the
  `ADDR32NB` machinery exists; the emitters do not);
- alignment/section placement for the metadata (4-byte alignment,
  `.xdata`/`.rdata`/`.pdata` separation, `$cppxdata$`/`$stateUnwindMap$`/
  `$tryMap$`/`$ip2state$` symbol conventions if debugger-friendly names are
  wanted).

### G4 — No funclet codegen

The native backend has one entry point per MIR function. MSVC needs:

- outlining catch/cleanup/SEH-handler bodies into separate COFF functions
  (symbols, alignment, `.pdata`, `UNWIND_INFO`);
- passing/holding the parent frame pointer (`RDX`), computing the parent
  frame base from `dispFrame`;
- catch object allocation/copy (`dispCatchObj`,
  `_CatchableType.copyFunction`);
- `catchret`/`cleanupret` semantics (restore parent `rsp`, jump to
  continuation);
- register allocation across the parent/funclet boundary (funclets share
  parent locals; the current `ra.rs` allocates one function at a time);
- correct handling of callee-saved registers and stack alignment in
  funclets (they need a small outgoing-call frame, not the parent's full
  frame);
- `__security_cookie`/`/GS` interactions if enabled.

### G5 — Prologue/unwind info is not EH-complete

`emit_seh` writes `FrameRegister = 0` and only `PUSH_NONVOL`/`ALLOC`. For
MSVC EH:

- the parent frame base must be recoverable from the establisher frame
  (`dispFrame`) or via `SET_FPREG`;
- funclets need their own prologue descriptions (and likely
  `UWOP_SAVE_NONVOL` if they move rather than push);
- the prologue must not move `rsp` in ways the unwind codes cannot describe
  (the current probe loop emits multiple `sub rsp`/`cmp` pairs; each needs
  an unwind code or a single `ALLOC_LARGE` description);
- `SizeOfProlog` must cover every prologue instruction that the unwinder
  needs to undo.

### G6 — No throw/catch runtime or RTTI

The current C++ runtime is Itanium (`__cxa_*`, `__gxx_personality_v0`,
Itanium `type_info`). MSVC needs `_CxxThrowException`,
`__CxxFrameHandler3|4`, `__C_specific_handler`, `__RTtypeid`,
`__RTDynamicCast`, `__std_terminate`, and the MSVC `std::` runtime. The
driver does not link any of it on MSVC C++ (`job.rs:319-327`). The EDG bridge
emits `__cxa_*` calls (`mir_gen_be.cpp:3831`, `5876`, `6384`, `6440`), which
are the wrong ABI for `msvcprt`.

### G7 — C SEH front end

The C front end has no `__try`/`__except`/`__finally`/`__leave`, no
`GetExceptionInformation`/`GetExceptionCode`, no filter-expression typing,
and no region/scope model. This is a front-end feature (lexer keywords,
parser, sema, lowering) plus the backend metadata/funclets above. It is
independent of EDG.

### G8 — EDG cannot emit the MSVC C++ ABI (the major gate)

As established in §2.6:

- `__EDG_IA64_ABI=1` is unconditional (`build.rs:742`);
- `IA64_ABI` defaults to 1 (`defines.h:1839`);
- `DO_IL_LOWERING=1` (`cpfe.cmakedef:5`);
- Microsoft pointer-to-member sizing is incompatible with IL lowering
  (`targ_def.h:2783`);
- the Windows build only overrides record layout (`build.rs:372-378`),
  i.e. mingw's "Microsoft layout, Itanium ABI" combination.

Therefore the vendored EDG cannot produce MSVC name mangling, MSVC vtables,
MSVC RTTI, or MSVC EH in this configuration. Options:

1. **Reconfigure/build EDG for the MSVC C++ ABI** (if the EDG version and
   license support it): change the cmakedef chain from `linux-gcc` to the
   Microsoft ABI configuration, enable `TARG_MICROSOFT_PTR_TO_MEMBER_SIZING`,
   and make the bridge emit MSVC-ABI IL/MIR. This is the smallest conceptual
   change but depends on EDG's configurable ABI support and is a significant
   validation effort (mangling, vtables, RTTI, thunks, `std` interop).
2. **Keep EDG Itanium and implement the MSVC ABI in the bridge/lowering**
   (mangling, vtables, RTTI, EH). This is effectively reimplementing the
   MSVC C++ ABI on top of EDG's IL; very large and easy to get subtly wrong.
3. **Use a different C++ front end for MSVC targets** (e.g. clang-cl). Out
   of scope for this project's premise, but it is the fallback if (1) is not
   supported.

Until one of these is chosen, C++ MSVC EH can only be validated against
hand-written MIR/machine IR, not end-to-end `glcpp` C++.

### G9 — No MSVC test/CI coverage

`tests/cpp/run.sh` diffs against g++/clang on the host (Linux-oriented);
`tests/cpp/win64_layout.cpp` checks layout only. There is no Windows CI job
that compiles with `cl.exe` and compares unwind behavior, no
`.pdata`/`.xdata` dumper, and no `__try`/`__except` corpus. The C SEH track
needs a `tests/seh/` corpus and a Windows runner; the C++ track needs a
differential `cl.exe` harness and object-level validation (`dumpbin
/unwindinfo`, `RtlVirtualUnwind`).

### G10 — Optional: `/GS` and security cookies

If `/GS` is enabled, functions with buffers need a `GSHandlerCheck` (or
`GSHandlerCheck_EH`) chained unwind handler and a `__security_cookie` check.
This can be deferred by not emitting `/GS` initially, but the link/runtime
path should leave room for it.

## 5. Tracks and dependency graph

```
Track A (C SEH)                     Track B (C++ MSVC EH)
  front-end __try/__except/__finally   MIR EH-pad redesign (or annotations)
  region/scope metadata                FuncInfo/state machine emitter
  SCOPE_TABLE + __C_specific_handler   funclets (catch/cleanup, catch objects)
  funclets (filter/finally)            _CxxThrowException + _ThrowInfo
  x64 unwind completeness              MSVC RTTI + std interop
        │                                    │
        └──────── shared: COFF, .pdata, ─────┘
                  UNWIND_INFO, funclet
                  codegen, Windows CI
```

Track A is a strict subset of the machinery Track B needs (metadata,
funclets, unwind info, COFF, CI), except for the C++-specific state
machine/RTTI. Doing A first de-risks B.

## 6. Phased plan

Each phase lists the goal, the work, the code anchors, the exit criteria, and
a rough effort. Phases P4–P7 are backend-only and can be validated with
hand-written MIR; they are not user-visible until P8.

### P0 — Enable the MSVC target and prove non-EH codegen (1–2 days)

**Goal:** `glcc --target=x86_64-pc-windows-msvc hello.c` produces a working
`.exe` with no EH.

**Work:**
- Relax `NativeBackend::supports` for `(Windows, x86-64, Env::Msvc)`
  (`native.rs:45-53`); make sure `codegen_arch` and `glasm`'s COFF path
  accept the target.
- Keep the existing `msvc_link_command_with` (`link.rs:45-93`); confirm
  `libcmt.lib`/`kernel32.lib`/`user32.lib` are enough for C.
- Add a Windows CI smoke job (or extend the existing one) that builds and
  runs a C program with `Env::Msvc`.
- Confirm `.pdata` emission is still valid when there is no personality
  (`emit_seh` already handles `has_eh = false`).

**Exit:** `int main(void){return 0;}` and a `printf` program compile, link,
and run on MSVC. No EH yet.

### P1 — C SEH surface and MIR region model (1–2 weeks)

**Goal:** parse and represent `__try`/`__except`/`__finally`/`__leave` in C,
and carry explicit region boundaries into MIR.

**Work:**
- Lexer/parser/sema in `crates/glcc_frontend` for the MSVC keywords and the
  filter expression (`__except(expr)`),
  `GetExceptionInformation`/`GetExceptionCode`,
  `__exception_code`/`__exception_info`/`__abnormal_termination`, `__leave`.
- Lowering in `crates/glcc_lower_mir`: represent each SEH region with a
  scope id, try-body block range, filter block, handler block, and finally
  block. Use `Invoke`/`.lpad` for calls that may fault inside the try body
  (or a dedicated terminator if that proves cleaner).
- Add per-block `seh_scope: Option<ScopeId>` (or an equivalent annotation)
  that survives optimization, so the backend can compute IP ranges after
  layout.
- Add `Function::seh_scopes` (or a side table) with the region tree and
  handler/filter/finally block ids.
- Verify: `cargo test -p glcc_frontend`, `cargo test -p glcc_lower_mir`,
  `cargo test -p glcc_mir`.

**Exit:** MIR dumps show the SEH regions; a non-Windows target can ignore
them (or reject them clearly).

### P2 — C SEH metadata and funclets (1–2 weeks)

**Goal:** emit `SCOPE_TABLE` + `__C_specific_handler`, with
filter/handler/finally funclets.

**Work:**
- Extend `glcc_codegen`'s frame/unwind model to allow multiple entry points
  per MIR function (funclet entries), each with its own
  `FuncFrame`/`RUNTIME_FUNCTION`.
- Emit `UNWIND_INFO` with `UNW_FLAG_EHANDLER` and the handler RVA pointing at
  a `SCOPE_TABLE` (the table follows the unwind codes in `.xdata`).
- Emit `SCOPE_TABLE` entries from the per-block scope ids and the final block
  layout (contiguous ranges; split into multiple entries if the try body is
  non-contiguous).
- Outlining: filter funclet `(EXCEPTION_POINTERS* in RCX, establisher in
  RDX) -> int`; finally funclet `(establisher in RDX)`; `__except` body
  funclet. The parent frame base comes from `dispFrame`/establisher.
- `__leave` lowers to a jump to the region end.
- Add `__C_specific_handler` as an extern (the driver/link line must resolve
  it; `vcruntime.lib` or `ntdll.lib`).
- Golden tests: a metadata dumper that parses `.pdata`/`.xdata` and checks
  the scope table; compare against `cl.exe` output for the same source.

**Exit:** `__try/__except`, `__try/__finally`, nested regions, and `__leave`
run correctly on Windows; hardware exceptions (e.g. null dereference) reach
`__except`; the tables validate under `RtlVirtualUnwind`.

### P3 — C SEH hardening (1–2 weeks)

**Goal:** the C SEH corner cases that real code uses.

**Work:**
- Filter return values: `EXCEPTION_EXECUTE_HANDLER`,
  `EXCEPTION_CONTINUE_SEARCH`, `EXCEPTION_CONTINUE_EXECUTION`.
- `GetExceptionInformation`/`GetExceptionCode` lifetime and aliasing rules.
- `__finally` on normal, `return`, `break`, `goto`, and exceptional paths;
  `__leave` interactions.
- `__try` in inline functions, nested functions, and loops.
- Mixed `__try` + `__except` + `__finally` in one function.
- Optional: `/GS` compatibility (or explicitly disable it).
- Corpus: `tests/seh/` with C programs; Windows CI.

**Exit:** corpus passes on MSVC; no regressions in mingw/ELF.

### P4 — C++ MIR EH-pad design spike (1–2 weeks)

**Goal:** settle the MIR representation for MSVC C++ EH before writing the
emitter.

**Work:**
- Prototype the LLVM-like pad model (`CatchSwitch`/`CatchPad`/`CleanupPad`/
  `CleanupReturn`/`CatchReturn`) or the annotation model on a small MIR
  corpus.
- Decide how the EDG bridge would produce it (if the front end stays
  Itanium-shaped, a lowering pass maps `Invoke`/`.lpad` to pads).
- Write hand-built MIR for: `try { throw; } catch (T) {}`,
  `try { f(); } catch (...) {}`, a cleanup, a rethrow, and a nested try.
- Verify the MIR round-trips (`glcc_mir` parse/print) and the verifier
  accepts it.

**Exit:** a written design note and a MIR corpus that the backend can target.
No user-visible change.

### P5 — C++ metadata emitter (2–4 weeks)

**Goal:** emit `FuncInfo` (FH3), `UnwindMap`, `TryBlockMap`, `HandlerType`,
`IPToStateMap`, and the handler RVA.

**Work:**
- State numbering: assign dense states to try/catch/cleanup regions; build
  the unwind map (state → `toState` + cleanup funclet) and try-block map
  (`tryLow`/`tryHigh`/`catchHigh`/handlers).
- IP-to-state table from per-block states after layout (including funclet
  base states, per LLVM's `computeIP2StateTable` model).
- `HandlerType.dispType` → `_TypeDescriptor`; `dispCatchObj`/`dispFrame`
  from the frame layout; `dispOfHandler` → catch funclet.
- `FuncInfo` fields and `EHFlags` (`1` for synchronous; `4` for
  `noexcept(true)`).
- `$cppxdata$`/`$stateUnwindMap$`/`$tryMap$`/`$ip2state$` symbol names if
  debugger compatibility matters; otherwise local labels are enough for
  relocations.
- Golden tests: compare the emitted `FuncInfo` bytes/fields with `cl.exe`
  for the same function (normalize symbol names).

**Exit:** a hand-built MIR function with a try/catch produces a `.xdata`
`FuncInfo` that a standalone validator (or `dumpbin`) parses;
`RtlVirtualUnwind` walks it.

### P6 — C++ funclet codegen (3–5 weeks)

**Goal:** catch/cleanup funclets with parent-frame access, catch objects, and
`catchret`/`cleanupret`.

**Work:**
- Extend the frame model: funclets have their own small outgoing-call frame
  and their own `.pdata`/`UNWIND_INFO`; they recover the parent frame base
  from `RDX` + `dispFrame`.
- Catch object: allocate in the parent frame, copy via
  `_CatchableType.copyFunction` (the runtime does the copy; the funclet just
  receives `RCX`), and make `dispCatchObj` point at it.
- `catchret`/`cleanupret`: restore the parent `rsp` and jump to the
  continuation (not a normal `ret`).
- Nested EH inside a catch funclet (catch funclets carry
  `UNW_FLAG_EHANDLER` + parent `FuncInfo`); cleanup funclets do not.
- Register allocation: keep parent locals in the parent frame; funclets only
  allocate their own temporaries; handle callee-saved registers correctly.
- `dispFrame` must be a constant; if the function has dynamic stack
  allocation, either pin a frame pointer or reject the case initially.

**Exit:** hand-built MIR for `try/catch`, cleanup, rethrow, and nested try
runs correctly under the MSVC runtime; `RtlVirtualUnwind` validates every
funclet's unwind info.

### P7 — Throw side, RTTI, and `std` interop (3–6 weeks)

**Goal:** real `throw`/`catch` with MSVC types and the MSVC standard library.

**Work:**
- `_CxxThrowException` lowering with
  `_ThrowInfo`/`_CatchableTypeArray`/`_CatchableType`/`_TypeDescriptor`.
- Type descriptor emission for catchable types; copy constructors;
  `CT_IsSimpleType`/`ByReferenceOnly`/`HasVirtualBase`.
- MSVC RTTI: `RTTICompleteObjectLocator`,
  `RTTIClassHierarchyDescriptor`, `RTTIBaseClassArray`,
  `RTTIBaseClassDescriptor`; `type_info`; `__RTtypeid`/`__RTDynamicCast`.
- `catch(...)`, rethrow (`throw;`), `std::current_exception`/
  `exception_ptr`, `std::uncaught_exceptions`, `std::terminate`/`noexcept`.
- `std::exception`/`std::bad_alloc` interop with `msvcprt`; exceptions
  crossing glcc↔MSVC frames.
- Link `msvcprt`/`vcruntime` (G1) and validate the runtime symbol set.

**Exit:** a C++ program using `throw`/`catch`, base/derived catches,
`catch(...)`, cleanup, rethrow, and `std::vector`/`std::string` allocation
failure runs correctly; exceptions cross a DLL boundary both ways.

### P8 — Front-end ABI (gating; unknown)

**Goal:** make `glcpp` emit the MSVC C++ ABI so P5–P7 are reachable from
source.

**Work:** choose one of §G8's options. If EDG can be reconfigured for the
MSVC ABI, do that and validate mangling/vtables/RTTI/EH; otherwise the
backend work is stranded and the project should decide whether to (a) keep
Itanium C++ + mingw EH on Windows, (b) invest in a new front end, or (c) use
clang-cl for MSVC targets.

**Exit:** `glcpp --target=x86_64-pc-windows-msvc` compiles the existing
`tests/cpp` corpus and links against `msvcprt`.

### P9 — Interop, hardening, CI (2–4 weeks)

**Goal:** production-grade confidence.

**Work:**
- Differential tests vs `cl.exe` (behavior and unwind tables).
- `RtlVirtualUnwind` validation over every function/funclet in a binary.
- Debugger smoke tests (WinDbg/Visual Studio) for catch/cleanup/`__finally`.
- `/GS`, `/EHsc`, `/EHa` (or explicit rejection), `noexcept`,
  `std::terminate`.
- Fuzz the metadata parser/validator.
- Windows CI matrix (static/dynamic CRT, Debug/Release).

**Exit:** the C SEH and C++ corpora pass in CI; known limitations documented.

## 7. Design decisions and open questions

1. **MIR representation (biggest design fork).** Target-neutral EH pads
   (LLVM-like) vs block annotations + backend outlining. Recommendation:
   annotations for C SEH, pads if C++ MSVC is committed. Decide before P5.
2. **Funclet representation.** Separate MIR functions vs machine-level
   outlining. Separate MIR functions make regalloc/frame handling simpler
   (each funclet is a function with a parent pointer), but require the front
   end/lowering to produce them and the metadata emitter to reference them.
   Machine-level outlining keeps MIR unchanged but is harder to get right.
   Recommendation: separate MIR functions for C++ funclets; a lightweight
   machine-level entry for C SEH if the region model is simple.
3. **Frame base and `dispFrame`/`dispCatchObj`.** Confirm the exact
   establisher-frame semantics (RSP at entry vs after return-address pop)
   against the CRT/LLVM and pin `dispFrame` to a constant. Decide whether to
   emit `SET_FPREG` (frame register) or rely on `dispFrame`; the current
   prologue already keeps `rbp`, so `dispFrame` is likely enough, but
   funclets need the parent base.
4. **FH3 vs FH4.** FH3 first (documented, magic `0x19930522`); FH4 later.
   Confirm the target `vcruntime` exports `__CxxFrameHandler3` (it does for
   compatibility).
5. **MSVC RTTI: implement vs delegate.** If the front end stays Itanium,
   MSVC RTTI is meaningless. If the front end is reconfigured, RTTI should
   come from the front end (type descriptors, vftables) and the backend only
   emits references. Avoid duplicating RTTI construction in the backend.
6. **C SEH in C++.** MSVC allows `__try` in C++ with restrictions (no object
   unwinding across `__try` without `/EHa`); decide whether to support it in
   C++ or only in C initially.
7. **`/EHsc` vs `/EHa`.** Start with `/EHsc` (synchronous C++ + SEH), reject
   `/EHa` explicitly. `EHFlags & 1` reflects this.
8. **`/GS` and security cookies.** Defer; do not emit `/GS` until the
   `GSHandlerCheck` chained handler is implemented.
9. **Static vs dynamic CRT.** `libcmt` (`/MT`) vs `msvcrt` (`/MD`); the C++
   runtime must match (`msvcprt` vs `msvcprtd`). The driver should expose the
   choice and pick matching defaults.
10. **Symbol naming for funclets.** MSVC uses
    `?catch$N@?0?<parent>@4HA`/`?dtor$N@?0?...` for debugger friendliness;
    any local symbol works for relocations. Decide whether to match for
    tooling.
11. **`.pdata` sorting and section flags.** The linker requires sorted
    `.pdata`; ensure the emitter sorts by `BeginAddress` across functions and
    funclets, and that `.pdata`/`.xdata` are read-only initialized data with
    the right alignment.
12. **COMDAT/`/Gy`.** If functions are COMDATs, metadata must be COMDAT too;
    not needed for a first pass.
13. **x64 only.** ARM64 Windows has the same conceptual model but different
    unwind codes and funclet registers; do not generalize the x64 emitter
    prematurely.
14. **Debug info.** `-g` currently emits DWARF; MSVC tooling expects
    PDB/CodeView. Out of scope, but note the mismatch.

## 8. Test strategy

**Object-level (fast, no runtime)**

- A `.pdata`/`.xdata` dumper (parse `RUNTIME_FUNCTION`, `UNWIND_INFO`,
  `FuncInfo`, `SCOPE_TABLE`, `_ThrowInfo`) as a test helper.
- Golden tests: compile the same function with `cl.exe` (or use checked-in
  reference objects) and compare normalized metadata.
- `RtlVirtualUnwind` harness: walk every function/funclet and assert the
  unwind info is well-formed and reaches the caller.

**Execution (Windows CI)**

- C SEH corpus: `__try/__except`, filters, `__finally`, `__leave`, nested,
  hardware exceptions, `return`/`goto` out of `__try`.
- C++ corpus: throw/catch by value/reference/base/derived, `catch(...)`,
  cleanup/destructors, rethrow, nested, `noexcept`, `std::exception`,
  `std::vector`/`std::string` allocation failure, exceptions across frames.
- Interop: throw from glcc and catch in an MSVC-compiled DLL (and vice
  versa); `extern "C"` and C++ ABI boundaries.
- Differential: run the same source compiled by `cl.exe` and by glcc;
  compare stdout/exit codes and unwind behavior.

**Regression**

- Keep the existing mingw/ELF EH tests green (`cargo test -p glcc_codegen`,
  `tests/cpp/run.sh`, `eh_e2e`).
- Add `tests/seh/` and a Windows job; do not disturb the Linux matrix.

**Validation tools**

- `dumpbin /unwindinfo`, `llvm-readobj --unwind`, WinDbg `!analyze -v`, and
  a small `RtlVirtualUnwind` harness.
- Compare with LLVM's `WinException` output for the same IR where possible.

## 9. Effort and risk

| Phase | Scope | Rough effort |
|---|---|---|
| P0 | target enablement + smoke | 1–2 days |
| P1 | C SEH syntax + MIR regions | 1–2 weeks |
| P2 | C SEH metadata + funclets | 1–2 weeks |
| P3 | C SEH hardening | 1–2 weeks |
| P4 | C++ MIR pad spike | 1–2 weeks |
| P5 | C++ metadata emitter | 2–4 weeks |
| P6 | C++ funclet codegen | 3–5 weeks |
| P7 | throw/RTTI/std interop | 3–6 weeks |
| P8 | front-end ABI (gate) | unknown |
| P9 | interop/hardening/CI | 2–4 weeks |

**Track A (P0–P3): ~4–6 weeks.** **Track B (P4–P7, P9): ~2–4 months of
backend work, plus P8.** These are rough and assume one experienced compiler
engineer.

**Risks (highest first):**

1. **EDG ABI gate (G8).** Without a front end that emits the MSVC C++ ABI,
   P5–P7 have no user-visible payoff. This is a project-level decision, not a
   coding task.
2. **Funclet codegen (G4).** Outlining, parent-frame access,
   `catchret`/`cleanupret`, and cross-funclet register allocation are the
   hardest backend work. A spike (P4/P6) should prove the design before
   committing.
3. **RTTI/interop (G6).** MSVC RTTI and `std::` interop are large and easy to
   get subtly wrong; they depend on the front end.
4. **Metadata ABI drift.** `FuncInfo`/`ThrowInfo`/RTTI layouts vary by
   toolset version and FH3/FH4; pin to a documented baseline and test against
   real `cl.exe` output.
5. **Unwind-info correctness.** A malformed `.pdata`/`.xdata` crashes the
   process during unwinding, often far from the bug. Invest in the validator
   and `RtlVirtualUnwind` harness early.
6. **CI cost.** Windows MSVC runners are slower and the matrix (static/
   dynamic CRT, Debug/Release, x64) multiplies; start with one configuration.
7. **C SEH in C++ / `/EHa` scope creep.** Keep the first milestone C-only and
   `/EHsc`-only.

## 10. References and code anchors

**Microsoft / ABI**

- Microsoft Learn, "x64 exception handling": `RUNTIME_FUNCTION`,
  `UNWIND_INFO`, unwind codes, `UNW_FLAG_*`, establisher frame.
- Microsoft Learn, "x64 calling convention" and "Exception handling (C/C++)".
- `ehdata.h` / `ehdata_values.h` (Microsoft CRT headers; mirrored in VC-LTL
  and Wine): `_s_FuncInfo`, `_s_UnwindMapEntry`, `_s_TryBlockMapEntry`,
  `_s_HandlerType`, `_s_ThrowInfo`, `_s_CatchableType`, `_TypeDescriptor`,
  `HT_*`/`CT_*`/`TI_*`.
- Microsoft C++ Team blog, "Making C++ Exception Handling Smaller On x64"
  (FH4).
- LLVM: `WinException.cpp` (`emitCXXFrameHandler3Table`,
  `emitCSpecificHandlerTable`, `computeIP2StateTable`), `MicrosoftCXXABI.cpp`
  (`_ThrowInfo`/RTTI), `WinEHPrepare.cpp` (funclet coloring),
  `X86FrameLowering.cpp` (funclet prologue/epilogue, establisher in `RDX`),
  `X86WinEHState.cpp` (x86 state; background only).

**Repo**

- `crates/glcc_mir/src/ir/mod.rs`: `Terminator::Invoke` (724), `Resume`
  (738), `LpadClause` (830), `Function::personality` (887), `EhTypeId` (470).
- `crates/glcc_codegen/src/eh.rs`: `FuncFrame` (22), `FuncEh` (36), ELF
  CIE/FDE (263–451), `emit_seh` (468), `seh_personality_symbol` (612).
- `crates/glcc_codegen/src/x64/abi.rs`: `Win64` (23), `prologue` (266),
  `probe_frame` (316), `epilogues` (347).
- `crates/glcc_codegen/src/object.rs`: `FuncFrame`/`FuncEh` construction
  (208–234), `eh::emit` call (251).
- `crates/glcc_codegen/src/x64/call.rs`: `invoke` (391–441).
- `crates/glcc_codegen/src/sel/mod.rs`: type table/filters/unwind edges
  (153–201, 442–449).
- `crates/glasm/src/coff.rs`: relocation mapping (40–52), section kinds
  (26–32).
- `crates/glcc_backend/src/native.rs`: `supports` (45–53).
- `src/driver/link.rs`: `msvc_link_command_with` (45–93), default libs (83).
- `src/driver/job.rs`: `default_link_libs` (319–327).
- `src/driver/run.rs`: C++ runtime link decisions (302–323).
- `crates/edg-sys/build.rs`: `__EDG_IA64_ABI=1` (742), Windows layout
  overrides (372–378).
- `edg/src/defines.h`: `IA64_ABI` default (1839).
- `edg/src/targ_def.h`: Microsoft ptr-to-member vs IL lowering (2783).
- `crates/edg-sys/bridge/mir_gen_be.cpp`: `__cxa_throw` (6440),
  `__cxa_begin_catch` (5876), `__cxa_end_catch` (3831), `__cxa_rethrow`
  (6384), personality (7480).
- `docs/eh-plan.md`: Itanium EH design/status; Windows explicitly out of
  scope (~59).
- `tests/cpp/`: existing C++ corpus; `win64_layout.cpp` is layout-only.
- `docs/backend-guide.md`: `MirBackend` contract and target gating.

## 11. What I would do next

1. Land P0 (MSVC target enablement + CI smoke) to prove the non-EH path and
   unblock testing.
2. Write the P1/P2 C SEH design note (region model, funclet framing,
   `SCOPE_TABLE` layout) and implement it.
3. In parallel, run the P4 MIR pad spike and a small `FuncInfo` emitter
   prototype against hand-built MIR, so the C++ backend design is ready if
   the front-end decision goes that way.
4. Bring the EDG ABI question to a decision: can the vendored EDG be
   configured for the MSVC C++ ABI? If not, decide between "Itanium C++ +
   mingw EH on Windows" and a front-end change. Do not start P5–P7 at scale
   before this is answered.
