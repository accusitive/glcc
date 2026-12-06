# EDG IL → glcc_mir backend (`mir_gen_be`)

Architecture for the C++ path: EDG is the C++ front end; glcc_mir is the
backend. This replaces the "EDG → generated C → re-parse" round trip.

```
foo.cpp ──EDG cpfe (DO_IL_LOWERING=1)──> lowered C-like IL
        ──mir_gen_be (bridge/)──> foo.mir (text, grammar below)
        ──glcc_mir::parse──> mir::Module ──optimize/lower_cl──> foo.o
```

## Where each piece lives

| Piece | Location |
|---|---|
| MIR text emitter (C++) | `crates/edg-sys/bridge/mir_gen_be.cpp` |
| Backend dispatcher (`back_end`) | `crates/edg-sys/bridge/mir_gen_be.cpp` |
| Old C-gen backend | `edg/src/c_gen_be.c`, compiled with `-Dback_end=c_gen_be_back_end` |
| MIR text parser | `crates/glcc_mir/src/parse.rs` |
| Driver splice | `src/driver.rs` `compile_edg_input` / `compile_source` |

Build: `cargo build -p glcc_cxx --features cxx`. The default (and
tested) path is MIR. The legacy `GLCPP_EDG_BACKEND=cgen` selector still
builds, but the shared EDG front end is now compiled in zero-cost EH mode
(`DO_FULL_PORTABLE_EH_LOWERING=FALSE`), which the generated-C back end
does not accept; treat that path as unavailable until a second,
portable-mode front end build exists.

The driver models EDG's target platform on a host C++ compiler: it asks
EDG's `edg-scrape-compiler` for that compiler's include search and GNU
version. `GLCPP_HOST_CC` overrides the compiler; otherwise
`glcc_toolchain::HOST_CXX_CANDIDATES` (`g++`, `clang++`, `c++`, `gcc`,
`clang`, `cc`) picks the first installed, so a normal host needs no
environment setup. mingw targets take their include search and version
from the cross compiler instead of the host.

## Why the IL is C-like

cpfe runs with `DO_IL_LOWERING=1`: name mangling, vtables, ctor/dtor
generation, copy ops, and pointer-to-member lowering all happen in the
front end before `back_end()` runs. The backend sees a C-shaped program:
`a_routine` definitions, `a_variable` with static storage, statements,
and expressions. Template instantiation is complete before the backend
runs (front end writes the `.ti` file; the backend does not touch it).
External names are already mangled in `source_corresp.name` (or use
`get_mangled_function_name` / `get_mangled_variable_name`,
`edg/src/lower_name.h:69-78`).

Backend entry point contract (EDG calls exactly these):

- `void back_end(void)` — called from `cfe.c:170` after `fe_wrapup`, with
  the whole IL resident in memory, reachable from the global `il_header`
  (`IL_SHOULD_BE_WRITTEN_TO_FILE` is FALSE in-process). Output file path
  arrives via the existing `--gen_c_file_name=` option.
- `void mir_gen_be_cleanup(void)` — called from `fe_cleanup`
  (`fe_wrapup.c:~903`) when `MAKE_FRONT_END_CALLABLE` is set.

Walk model: copy the skeleton of `generate_C_output_file`
(`c_gen_be.c:11710`) — sweep `il_header.primary_scope` (types, variables
without inits, routines as declarations, variables with inits, routine
definitions) and dispatch statements/expressions with `switch` on
`->kind`, mirroring `dump_statement` (`c_gen_be.c:9681`) and `dump_expr`
(`c_gen_be.c:5760`, operands left-to-right). Memory-region rule: entries
in a function-scope region may only be referenced from that region —
emit everything eagerly, do not retain IL pointers across functions.

Exception handling uses EDG's zero-cost IL: the front end is built
`-fno-exceptions` (host C++) but with `DO_FULL_PORTABLE_EH_LOWERING=FALSE`,
so try/throw/catch stay structured and object-lifetime information is
preserved. `mir_gen_be` emits per-invoke landing pads, `__cxa_*` calls,
and cleanup-state-driven destructor chains; see `eh-plan.md` P3. A
construct the emitter cannot model still fails with a clear diagnostic,
never with wrong code. The legacy `c_gen_be` path keeps the portable
setjmp lowering.

## MIR text format (v1)

One logical construct per line. `#` starts a comment (to end of line).
Whitespace-separated tokens. Names after `@` are symbol names (mangled
C++ names match `[A-Za-z0-9_$._]+`, no quoting needed in v1). Value
references are `%n` (decimal, unique per function, allocation order
irrelevant — parser binds them lazily). Block labels are `b<n>`.

### Types

```
void  bool  i<bits>  f32|f64|f80|f128  ptr<T>  ptr<bits>(T)
[N x T]                          array of N elements of T
struct<size>{off0:T0, off1:T1,}  explicit layout (offsets in bytes)
```

`struct<24>{0:i64, 8:ptr(i8)}` → `Ty::Struct{fields, offsets, size}`.

`i<bits>` with `bits > 128` parses as `Ty::WideInt{bits}`. Signatures may be
C-variadic: `sig=(ptr(i8), ..., i32)` (a `...` token before the closing
paren sets `variadic`).

### Values

| Syntax | Meaning |
|---|---|
| `%n` | SSA value or block param |
| `123`, `-42` | integer constant (fits i128; typed by context) |
| `f64:0x3ff0000000000000` | float constant, raw bit pattern |
| `null`, `undef`, `zeroinit` | Const::Null / Undef / Zero |
| `bytes<aabbcc>` | Const::Bytes, hex, even length |

### Module items

```
.func @name [local] [weak] [inline] sig=([T1, T2]) -> RT
.extern @name sig=([T1]) -> RT [weak]        # undefined function
.dataextern @name ty=<T>                     # extern data declaration
.global @name [local] [weak] [tls] [const] [align=N] ty=<T> init=<init>
.init @name                                  # run @name before main (.init_array)
```

`<init>`: `undef` (no init) | a scalar const | `zeroinit` |
`bytes<hex>` | `[c0, c1, ...]` aggregate of consts (array or struct,
dense layout). Pointer/reloc initializers are **not** in v1 — the
emitter must reject them with a diagnostic.

### Function body

First line after `.func` declares params; the entry block is `b0`:

```
.func @add sig=(i64, i64) -> i64
.params %0:i64, %1:i64
b0:
  %2:i64 = add %0, %1
  ret %2
```

`.params` allocates the entry block params (`ValueData{Def::Param(b0, i)}`
pushed to `blocks[b0].params` in order). A `.params` line is optional when
the function takes no parameters. Other blocks declare their params on the
label line (CLIF-style), because the branch args are pre-existing values
while the params are fresh SSA names:

```
b2(%7:i64, %8:ptr(i8)):
```

Every param name must be unique within the function (like every other
`%n`). A branch target is `b<N>` optionally followed by `(%a, %b)` —
plain value references, whose count must equal the target's param count:

```
br b2(%3, %1)
```

A branch may reference a block before its label line; the arity is then
checked against the label when it appears, and the label's param types
must match the argument types the earlier branch carried. Every block a
branch or switch references must eventually have a label line, and every
block must end in a terminator before the next label, module item, or end
of file. Blocks appear as `bN(...):` on their own line; instructions are
indented (any leading whitespace) — `%n:ty = <op> ...` or bare `<op> ...`.

### Instruction set (v1)

Arithmetic/logic (operands: `%n` or int const; result type from `%n:ty`):
`add sub mul udiv sdiv urem srem and or xor shl lshr ashr`.

Unary: `neg not clz ctz popcnt bswap sqrt ceil floor fneg <v>`.

Float binops: `fadd fsub fmul fdiv`.

Comparisons:
```
%n:bool = icmp.<eq ne ugt uge ult ule sgt sge slt sle> <a>, <b>
%n:bool = fcmp.<eq ne lt le gt ge ord uno> <a>, <b>
```

Casts (result ty from `%n:ty`): `trunc zext sext bitcast sitof uitof
sftoi uftoi fptrunc fpext ptrtoint inttoptr <v>`.

Select: `%n:ty = select <cond>, <a>, <b>`.

Memory:
```
%n:ptr(T) = alloca T x<N>          # N may be 1 and omitted
%n:ty = load [volatile] <addr>
store [volatile] <addr>, <val>
%n:ptr(T2) = gep <base> [field <i>,] [index %v,] [<const>,] ...
%n:ty = extract <agg>, <i>          # scalar field load from agg value
%n:agg = insert <agg>, <elem>, <i>
memcpy <dst>, <src>, len=<n>
memset <dst>, byte=<b>, len=<n>
```

GEP steps may be separated by commas or whitespace. A bare `<const>` step
is a non-negative element index.

Addresses:
```
%n:ptr(T) = globaladdr @name
%n:ptr(S) = funcaddr @name
%n:ptr(S) = externaddr @name
```

Calls (args each spelled `ty val`, comma-separated):
```
%n:RT = call @f ty1 %a, ty2 7        # internal (must have .func)
%n:RT = call.ext @g ty1 %a           # via .extern
%n:RT = call.ind sig=([T]) -> RT <fnptr>, ty1 %a
```

A call to a non-void function may be written bare (`call @f ...` with no
`%n:RT =`) to discard its result. A call with a result annotation must
target a non-void signature.

Terminators (end every block):
```
br b<N>(%a, %b)
brif <cond> b<then> b<else>(%x)
switch <v> [1: b1, 2: b2] default b3
ret [<v>]                # no value iff sig.ret is void
unreachable
```

Branch argument lists are optional (`br b1` for a param-less target);
switch targets take no arguments, so their blocks must have no params.

`va_start/va_arg/va_end/va_copy`, atomics, and inline asm are reserved
for later revisions; the emitter must not produce them in v1.

#### Format amendments (from the parser implementation, 2026-10)

Recorded against the first draft of this section, which the parser
(`crates/glcc_mir/src/parse.rs`) defines authoritatively:

- Block params are declared on the **label line** (`b2(%7:i64):`),
  CLIF-style. The draft's "params come from the first branch" left the
  params nameless, so no `%n` could reference them in the block body.
  Branches still determine arity (checked against the label if it
  follows the first reference) and a label's param types must agree
  with the argument types an earlier branch carried.
- Labels with no params are spelled `bN:` (no empty parens needed,
  though `bN():` is accepted).
- Signatures may declare C variadics with a `...` token
  (`sig=(ptr(i8), ..., i32)`).
- `i<bits>` above 128 bits is `Ty::WideInt`.
- `ptr(T)` is an accepted spelling of `ptr<T>` (both 64-bit), matching
  what `glcc_mir::display` prints; `ptr<bits>(T)` stays explicit-width.
- Calls to non-void functions may be written bare to discard the
  result; a result annotation on a void call is an error.
- GEP steps accept commas or plain whitespace as separators.
- Every referenced block must have a label line; a block materialized
  only by a branch reference and never labeled is a parse error.

#### Format amendments (from the EDG emitter implementation, 2026-10)

Deviations the EDG-side emitter (`crates/edg-sys/bridge/mir_gen_be.cpp`)
needed against the first draft; the parser must accept all of these for
the MIR path to consume EDG output:

- `sig=(...)` carries a **flat parenthesized list** — no inner `[...]`
  brackets around the parameter types (`sig=(i32, ptr(i8), ...) -> i32`).
  The draft's `sig=([T1, T2])` collides with array-type syntax.
- **Relocation initializers**: a pointer-valued static initializer is
  spelled `reloc @sym`, optionally followed by a byte offset with no
  whitespace (`reloc @.str.1`, `reloc @_ZTV1A+16`). Needed for any
  global holding an address (`const char *g = "x"`, vtables later).
  Accepted in `.global init=` (scalar position) and inside aggregate
  element lists. Parser semantics (implemented, `glcc_mir::parse`):
  the symbol resolves through the module tables — `.func` →
  `DataReloc::Func`, `.extern` → `DataReloc::FuncExtern`,
  `.global`/`.dataextern` → `DataReloc::Global { addend }` with the
  `+<n>` suffix as addend (default 0). The reloc lands in
  `GlobalData.relocs` at the element's byte offset (0 for a scalar
  init) and the patched image bytes are a zeroed `Const::Bytes` of the
  slot's size, exactly what `glcc_lower_mir::define_global`'s image
  path produces. Relocs are only valid in pointer-width slots
  (`ptr(...)` or `i64`, the latter covering C's `(long)&obj`); anywhere
  else is a parse error. Unknown reloc symbols are parse errors.
- gep steps are written **without surrounding brackets**:
  `gep %base field 0`, `gep %base index %v`, `gep %base 12`.
- There are **no constant instructions** — `%n:ty = 3` is not valid.
  Constants appear only as inline instruction operands (typed by
  context per the parser's `materialize` rules), so:
  - control flow folds constants at emission: `brif`/`switch` with a
    constant condition/scrutinee become direct `br`s and never reach
    the text (the parser requires value operands there);
  - casts of constants fold at emission;
  - aggregate results of `?:`/`&&`/`||` flow through an `alloca`
    slot + `store`/`memcpy` + `load` instead of block parameters.
- Address-typed MIR values (the results of `alloca`, `globaladdr`,
  `gep`, `funcaddr`, `externaddr`, and glvalue evaluation) carry a
  `ptr(T)` type, matching `glcc_lower_mir::lower_ty`: pointers to
  structs/arrays of structs erase their pointee to `void`
  (`ptr(void)`), so self-referential structs cannot recurse the inline
  type syntax. Navigation into erased pointees uses explicit byte
  offsets (`ptrtoint`/`add`/`inttoptr`); navigation into kept pointees
  uses `gep`.
- Unnamed static-storage temporaries from the IL (guard objects for
  `static` locals, "troublesome aggregate constant" holders) are
  emitted as `.global @.temp.<n> ty=<T> init=zeroinit` lines; the same
  IL variable always maps to the same `@.temp.<n>`.
- String literals are emitted as `.global @.str.<n> [const] ty=[len x
  i8] init=bytes<...>` hoisted ahead of the bodies that reference
  them; `globaladdr` resolves by name, so module-item order only
  matters for the parser's single-pass name resolution (the emitter
  hoists everything a body references).

#### Format amendments (dynamic initializers / `.init_array`, 2026-10)

C++ dynamic initializers (EDG's `__sti__` routines) are ordinary
`.func` definitions; the new `.init` directive wires them into the
ELF `.init_array` startup table. Grammar, authoritative in
`glcc_mir::parse`:

```
.init @name
```

- `@name` must be a function **defined in this file** with `.func`
  declared on an earlier line (single-pass resolution, like `reloc`
  symbols). An `.extern` target or an unknown name is a parse error;
  a `.init` line placed before its `.func` is therefore also a parse
  error. The recommended emitter placement is immediately after the
  `__sti__` function's body.
- The target's signature must be `sig=() -> void` (constructors take
  no arguments); anything else is a parse error, and
  `glcc_mir::verify` re-checks the same invariant on the built module.
- Registering the same function twice is a parse error ("duplicate
  .init entry"). There is no `[once]` qualifier: the runtime calls
  each `.init_array` entry exactly once per program/library load, and
  function-local statics guard themselves in the body.
- List order is emission order: `Module.init_funcs` keeps the `.init`
  lines in file order, the object layer writes one 8-byte slot per
  entry in that order, and the linker concatenates per-TU
  `.init_array` sections in link order, so the final run order across
  the program is source order.
- MIR representation: `glcc_mir::ir::Module::init_funcs: Vec<Func>`.
  Optimizer contract: `DeadModuleItems` treats every `init_funcs`
  entry as a root (a constructor is typically `local` with no MIR
  caller) and remaps the entries when it renumbers functions. Nothing
  else in the pass pipeline needs to know about them.
- Object emission: `glcc_lower_cl::emit_init_array(product:
  &mut cranelift_object::ObjectProduct, init_funcs:
  &[cranelift_module::FuncId]) -> Result<(), String>` appends the
  `.init_array` section (PROGBITS, `SHF_ALLOC | SHF_WRITE`, 8-byte
  aligned, no merge) to the finished `ObjectProduct`, one zeroed
  8-byte slot per id patched with an `R_X86_64_64` absolute
  relocation against the function symbol (`product.function_symbol`).
  The driver maps `Module.init_funcs` through the `mir::Func ->
  FuncId` table from lowering (`lower_module_with_debug` returns it;
  `lower_module_collecting_with_ids` is the non-debug variant) and
  calls the helper right after `obj.finish()`, before narrow-reloc
  patchup and DWARF emission. Empty `init_funcs` emits no section;
  non-ELF products are an `Err` (reported as a warning, like the
  winunwind path). Windows has no story yet: `.CRT$XCU` needs COFF
  grouping sections with absolute pointer images instead of
  relocations.
- This mirrors the C path's existing convention
  (`glcc_lower_mir::emit_hook_array` emits a `__glcc_init_array`
  global with a custom `.init_array` section name); the `.init`
  route produces a proper section from the object writer instead of
  reusing a data global, and both may coexist in one program.

#### Format amendments (class support, 2026-10-31)

Observed while bringing ctors/dtors/references/virtual dispatch
through; the parser already accepts all of these spellings, but the
ORDERING and conventions are now load-bearing:

- **Module-item order.** The parser resolves `reloc` in `.global
  init=` during pass one, so every symbol a data definition relocates
  to must be declared earlier in the file. Function bodies are parsed
  in pass two and may reference anything. The emitter therefore emits:
  `.extern` routine interfaces, string globals, all `.func` bodies,
  `.init` entries, `.dataextern` declarations, defined `.global`s in
  **dependency order** (topological over the variable-to-variable
  edges of their static initializers; a cycle, e.g. `void *p = &p`,
  is a hard emitter diagnostic), then the unnamed `@.temp.<n>`
  globals.
- **C++ references** spell as their underlying pointer everywhere
  (`int&` is `ptr(i32)`): after `DO_IL_LOWERING` a reference lvalue's
  value IS the address of the referent, so params/returns/bindings
  need no distinct handling.
- **Null pointer constants** are ck_integer constants carrying a
  pointer type (EDG's `make_zero_of_proper_type`); in static
  initializers they print as `null`, and runtime stores spell
  `store <addr>, null`.
- **Inline function definitions are weak** (`.func @name inline weak
  ...`), mirroring the ODR; definitions for the EH bookkeeping
  variables (`__curr_eh_stack_entry`, `__eh_curr_region`) and
  `__dso_handle` are emitted `local` so they do not collide with the
  runtime/crtbegin copies.
- **Known `__builtin_X` libc wrappers** (`__builtin_strlen`,
  `__builtin_memcpy`, ...) emit as calls/addresses of `X` itself;
  `__builtin_is_constant_evaluated` folds to 0, `__builtin_expect` to
  its first argument, `__builtin_unreachable` to the `unreachable`
  terminator.
- GEP **index steps are only emitted over scalar pointees** (the
  parser strides ConstIndex/Index by the pointee size for scalars and
  by the ELEMENT size for arrays -- wrong for `T(*)[N]` pointer
  arithmetic -- and rejects them over structs/void). Struct, array,
  void and routine pointees navigate with explicit byte arithmetic
  (`ptrtoint`/`add`/`inttoptr`) instead; likewise all pointer
  subtraction and negative-index subscripts scale by the element size
  explicitly.
- A local static variable's constant initializer lives in a
  `local-static-variable-init` IL entry (the variable itself sits in
  the file-scope region, so `init_kind` is `initk_function_local` and
  the `.global` starts zeroed); the emitter applies the constant with
  runtime stores at first reference in the body.

### Aggregate-value convention

Matches `glcc_lower_cl`'s lowering (see `crates/glcc_lower_cl/src/lib.rs`
header): an aggregate-typed MIR value is represented by the **address of
its storage** (a stack slot from `alloca`, or a global). Passing an
aggregate argument means passing that address value; aggregate results
arrive as caller-provided addresses per the lowering's hidden out-pointer
convention. Study `crates/glcc_lower_mir/src/lower.rs` call/return
handling and mirror it exactly — the parser does not reinterpret
anything; conformance lives in the emitter.

### Parser invariants (`glcc_mir::parse`)

- Output must pass `glcc_mir::verify_module`.
- Parse errors: `Result<Module, MirParseError>` with `line: u32` and a
  plain message; never panic on malformed input.
- Lazy value binding: `%n` may be referenced before the line that
  defines it (an instruction result later in the function, or a block
  param whose label follows the first branch to the block); double
  definition or never-defined use is an error.
- Constants are values: every literal allocates a value via
  `push_const` (see `ir.rs:803`). Integer constants are typed by
  context: the result type for binop/unary/select operands, the other
  operand's type for `icmp`/`fcmp`, the addressed pointee for `store`,
  the spelled argument type for calls, the return type for `ret`.
- `.func` bodies use `ModuleBuilder::declare` + manual entry params
  (`builder.rs:146`; entry block has no params until pushed — see the
  add example in `crates/glcc_mir/src/lib.rs` docs and
  `glcc_lower_mir/src/lower.rs:1614`).
- After parsing, the module must pass `verify_module`; the parser runs
  it itself and reports the first violation as a parse error.

## Slice roadmap

1. **v1 slice (this milestone)** — scalar ints/floats/pointers, structs
   and arrays (layout from IL), globals with constant inits, locals,
   arithmetic/comparison/casts, control flow (if/loops/switch/break/
   continue), direct+indirect+extern calls, string literals, function
   pointers. Acceptance: `glcpp tests/cpp/smoke.cpp -o smoke` links and
   runs correctly.
2. Next: class support end-to-end (ctors/dtors appear as ordinary
   routines in lowered IL), operator new/delete, references, mangling
   verification against g++ symbols, `-g` debug info, inline asm.
3. EH: `docs/eh-plan.md` — LLVM-shaped `invoke`/landing-pad model in MIR,
   lowered through Cranelift's `try_call` (no fork needed; the unwinder
   metadata is ours). Landed end to end, including EDG's zero-cost IL
   (see the P3 status in `eh-plan.md`): source try/catch/rethrow, class
   exception objects, cleanup destructors across frames, and the
   internal `new`-failure try that libstdc++ templates generate.

## Host/arch support audit (2026-11-02)

`cargo build -p glcc_cxx --features cxx` used to be x86-64-only in three
independent ways, all fixed in `crates/edg-sys/build.rs`:

- EDG's `linux-gcc` cmakedef hardcodes `USE_QUADMATH_LIBRARY=1`
  (libquadmath is x86-only) and `FP_LONG_DOUBLE_IS_80BIT_EXTENDED=1`.
  Non-x86 builds override the former to the software-emulation path
  (`APPROXIMATE_QUADMATH`) and the latter to `FP_LONG_DOUBLE_IS_BINARY128`
  (aarch64/riscv64 `long double` is IEEE binary128). The MIR emitter
  cannot follow a build-time `#if` here: glcpp retargets EDG at runtime
  and the same binary may be asked for Windows. It consults the target
  table instead (`targ_ldbl_mant_dig`): 53 -> `f64` (Windows), 64 ->
  `f80` (x86), 113 -> `f128` (aarch64/riscv64).
  `glcc_lower_cl` already lowers f128 arithmetic on non-x86 targets.
  aarch64 also overrides the unsuffixed `TARG_JMP_BUF_*` defaults: the
  cmakedef's x86-64 values (25 elements) beat `defines_linux.h`'s ARM64
  auto-detection via `#ifndef` guards, and EDG's EH lowering would
  allocate a 200-byte setjmp buffer for glibc's 312-byte jmp_buf —
  stack corruption.
- EDG's host-defaults cmake detection only knows x86_64/amd64 Linux
  hosts, so `EDG_BASE` is now passed explicitly (the base itself is
  arch-independent).
- The cmake runtime target/path was hardcoded `linux_x86_64`.

### The EDG runtime on non-x86

cpfe's self-hosted runtime build emits generated C containing the GNU
`__float80`/`__float128` keywords (lib_src guards on the predefined
`__EDG_FLOAT{80,128}_ENABLING_POSSIBLE`, which must stay 1 so the ISO
`_Float128` keyword that glibc's own headers need exists — gcc on
aarch64/riscv64 has neither GNU spelling, and `-U`/`-D` of those
predefines is rejected). Instead, `build_runtime_with_host_cc` compiles
the same `edg/lib_src` sources with the host C++ compiler plus cpfe's
`__EDG_*` predefines (captured via `cpfe --list_macros`; keep in sync
with the EDG checkout). Skipped there: placement new/delete,
`std::exception`/`bad_alloc`/`type_info` (libstdc++ provides them),
`c99_complex.c` (needs the f80/128 keywords), and the
`std::uncaught_exception` definition in `eh_util.c` (return-type clash
with the libstdc++ header).

### Known gaps found by the audit

- **EH-shaped code miscompiles on aarch64.** Any construct EDG lowers
  with an internal try block (operator new expressions — e.g.
  `std::vector::push_back` — and throw/try) crashes at runtime on
  aarch64; plain `setjmp`/`longjmp` through glcpp works, so the bug is
  in the interplay of the EH bookkeeping code shape with aarch64
  lowering. This is the aarch64 face of the known EH gap (`exceptions`
  stays xfail for the missing unwinder on all targets).
- **Inherited-member access through a base-typed operand emits a wrong
  field index.** `place()`'s `eok_dot_field` case indexes the field by
  position in the class the IL types the operand with; for `d.b` where
  `b` is inherited, the IL types the operand with the *base* class
  while the value is the derived storage, so the gep step lands on the
  wrong member of the derived layout. Also, `static_cast<D*>(bp)` on an
  erased (`ptr(void)`) base followed by member selection emits a `gep
  field` step the MIR parser rejects ("bad gep step Field(1) on Void").
  Correct navigation needs byte offsets relative to the operand type
  (plus handling for aggregate-typed values in `byte_offset_addr`).
- **Unsupported constructs** (clean `mir_gen_be` diagnostics):
  bit-fields, virtual inheritance (expression kind 20 in the probed
  shape), VLA, designated/repeat aggregate initializers, integer
  constants wider than 64 bits.
- **`wchar_t` signedness diverges from native g++** on aarch64
  (cpfe predefines `__WCHAR_TYPE__ int` from the x86-oriented
  predefined-macro file, gcc uses `unsigned int`). Fixing it requires
  patching `$EDG_BASE/lib/predefined_macros.txt` (the driver pins
  `EDG_BASE` to the submodule base).

## Stage2 bootstrap probe (2026-12)

`./x.py bootstrap` runs the whole sequence below (stage1 through the
stage2/stage3 object comparison) and is the recommended entry point.
`--stage 4` adds the extra Linux fixpoint and `--smoke` compiles and runs
the `tests/cpp` corpus with each newly built stage.

On Windows, x.py selects an MSYS2 bash (preferred, for its mingw-w64
toolchain) or a Git-for-Windows bash and adds that install's `usr/bin` and
`mingw64/bin` to the shell's PATH; `GLCC_BASH` overrides the choice. The
WSL `bash` on PATH cannot run the scripts: it reports a Linux host and
sees the checkout under `/mnt/c`.

`tools/stage2.bash` compiles one EDG translation unit per logical CPU by
default (`STAGE2_JOBS=N` / `x.py bootstrap -j N` override it, `1` is
serial); each TU is an independent compiler invocation with its own log and
object, so the front end, runtime, and bridge passes are all parallel.

`tools/stage2.bash` compiles EDG's own sources with `glcpp` instead of the
host C++ compiler — the stage2 step of a self-hosting build. `frontend`
mode (`edg/src/*.c`, 75 files) compiles completely on x86-64 Windows with
`-fbackend=native`; `runtime` mode (`edg/lib_src`, minus the files
`build_runtime_with_host_cc` also skips) passes 40 of 42; `bridge` mode
(`crates/edg-sys/bridge/*.cpp`, the glue glcpp itself is built from) passes
both. The two `runtime` failures are host-environment clashes, not codegen
bugs: `thread_dtor.c` needs `USE_PTHREADS`, and `throw.c` is written against
EDG's own ABI declarations, which contradict mingw's libstdc++ headers
(`__cxa_guard`/`__cxa_cdtor_type`/`jmp_buf`); on Windows glcpp links
libstdc++'s `__cxa_*`, so EDG's copy is not used.

`link` mode archives those objects and links a real stage2 `glcpp`: the
Rust driver comes from the host Rust toolchain, while both the front end
and the bridge (`crates/edg-sys/bridge`, the C++ glue between the driver
and EDG) come from the glcc-built objects. The two archives are passed to
`edg-sys/build.rs` as `GLCPP_EDG_STAGE2_DIR` and
`GLCPP_EDG_STAGE2_BRIDGE_DIR`; without the latter the bridge is compiled
by the host C++ compiler, which remains available as
`STAGE2_HOST_BRIDGE=1` for bisecting. On Windows the stage2 objects use
the Itanium C++ ABI, so the link has to use the `x86_64-pc-windows-gnu`
Rust target rather than the host MSVC one. The resulting
`glcpp-stage2` compiles, links, and runs real C++ input (see the
corpus result at the end of this section). Real input initially faulted in
EDG's constexpr interpreter —
passing a member selection as a call argument (`add(p.x, p.y)`) died inside
`process_expr_work` — and the failure looked like truncated pointer state
because it depended on address layout (it disappeared under gdb's default
ASLR setting and reproduced with randomization disabled). The actual cause
was the native backend's Win64 prologue: it allocated the whole frame with
one `sub rsp`, and `process_expr_work` has a ~30 KiB frame, so the first
body access landed past Windows' single stack guard page in
reserved-but-uncommitted memory. The Win64 prologue now steps down a page
at a time and reads each page; ELF prologues still subtract the frame in
one step because the kernel grows the stack on any in-range access. With
the probe in place `add(p.x, p.y)` emits correct MIR under stage2. Getting
this far exposed two ABI bugs:

- **EDG's `win64` configuration used 32-bit Microsoft bit-field rules.**
  `edg/cmake/.../target/win64/base.cmakedef` sets
  `TARG_MICROSOFT_BIT_FIELD_ALLOCATION` and friends for the 32-bit layout,
  while the architecture is x86-64. glcpp therefore laid out EDG's own
  structs differently from the bridge, which the host mingw/MSVC compiler
  lays out with the x64 rules (`a_scope` 264 bytes from glcpp vs 272 from
  the host). `mir_gen_be` then read past the end of every scope and saw no
  routines (`primary_scope->routines == NULL`), producing an empty MIR
  module. `crates/edg-sys/build.rs` now overrides the three knobs to the
  x64 values on the compiler command line, so cargo's `cc` fingerprint also
  notices when they change.
- **glcc's own C bit-field layout did not match the Windows ABI.** It
  used the GCC block-packing model everywhere, but EDG's Win64
  configuration and the host mingw/MSVC compiler use the Microsoft
  container model (type-sized storage units aligned to the declared type,
  a new unit when the declared type changes or the field does not fit,
  `:0` closing the run). This was invisible while EDG and the C front end
  were only used independently; a self-hosted build needs both to agree
  with the host compiler field-for-field. `layout.rs` now selects the
  container model for Windows targets and keeps the GCC model elsewhere.
  `layout_probed_bitfields_gcc` and `layout_probed_bitfields_ms` pin
  both, verified against GCC 15 and mingw-w64 GCC 16 / cl 19.

Bugs the probe found and fixed:

- **Non-dominating reuse of a slot address.** `value_vreg` materialized
  an alloca's or aggregate's address once and cached it for the rest of
  the function, but MIR block order is not dominance order, so a cleanup
  path could reuse a vreg defined in a block that does not dominate it
  (regalloc2's SSA validation rejects the function). The address is now
  rematerialized per block, and allocas are homed in their frame slot up
  front. Regression: `crates/glcc_codegen/tests/alloca_addr.rs`.
- **String-literal element sizes were the Linux values**, so `L"..."` on
  the Windows target was rejected as "mis-sized" (2-byte `wchar_t`) and
  `u"..."`/`U"..."` had the wrong element kind. They now come from
  `targ_sizeof_wchar_t`/`targ_char16_t_int_kind` and friends.
- **mingw-w64 headers need gcc's GNU arch predefines** (`__x86_64__`,
  `__SSE2__`, ...) in the C++ predefined set; `<setjmp.h>` otherwise
  errors with "Unknown platform". They were only on the C path.
- **`GNU_X86_ASM_EXTENSIONS_ALLOWED` depended on the host compiler.**
  `lang_feat.h` derives it from `__x86_64`, which MSVC spells `_M_X64`,
  so an MSVC host built a front end that rejected the gcc asm constraint
  letters mingw headers use. `edg-sys/build.rs` now pins it on x86.
- **The bridge was not compilable by a Windows-targeting front end.**
  `mir_gen_be.cpp` relied on `__int128` and `open_memstream` (both POSIX),
  and its `alloca` member collided with mingw's `alloca` macro. It now
  falls back to a 128-bit struct and a `tmpfile`-backed body buffer on
  `_WIN32`, and `#undef`s the macro.
- **Win64 variadic definitions were a hard panic** in the native backend.
  The callee now spills the four argument registers into the caller's
  32-byte shadow space, `va_start` seeds the `va_list` with a pointer into
  that area, and `va_arg` walks it eight bytes at a time (an FP variadic
  argument is duplicated into its positional integer register by the
  caller, as the Win64 ABI specifies; an aggregate wider than one
  eightbyte arrives by reference). `va_copy` copies the single pointer
  instead of SysV's 24-byte tag. Regression:
  `crates/glcc_codegen/tests/win64_varargs_e2e.rs`.
- **mingw `va_list` was modelled as the SysV tag.** EDG's `win64` target
  configuration returns `struct __va_list_tag[1]` from
  `get_default_va_list_type` unless `ms_compat` is on, so forwarding a list
  (`vprintf(fmt, ap)`) passed the tag address where mingw's `char *` ABI
  expects the cursor. glcpp now passes `--ms_compatibility
  --no_ms_extensions` for Windows targets: the first selects the Microsoft
  `va_list` model, the second keeps GNU parsing rules. Regression:
  `tests/cpp/varargs.cpp`.
- **`copy_bytes` rounded a copy up to its chunk size**, writing past
  `len` into the next frame slot. A 12-byte aggregate copied with an
  8-byte unit wrote 16 bytes; on Win64 that clobbered a neighbouring
  slot's first four bytes. The final chunk now shrinks to the bytes left.
- **`(*fp)(...)` loaded through the code address.** `eval` for
  `eok_indirect` treated a dereferenced function pointer like a
  dereferenced object pointer and emitted a `load` of the first eight
  bytes of the callee's machine code, so `call.ind` jumped to garbage
  (or, in stage2, into the middle of an unrelated routine). A routine
  designator now yields the pointer itself, covering plain function
  pointers, C++ references, and the double-deref/decay spellings.
  Regression: `tests/cpp/fnptr_deref.cpp`.
- **`long double` was typed as x87 `f80` on every target.** The bridge
  chose `fk_long_double`'s MIR spelling from the *host* configuration
  macro, but glcpp retargets EDG at runtime. On the Windows target
  `sizeof(long double)` is 8 and EDG's constant folder keeps the value
  in binary64, while locals and values were emitted as 16-byte `f80`.
  The mismatch silently lost the sign of folded literals, so a
  stage2-built EDG folded `-1.0` to `0` and miscompiled its own host
  floating-point routines. The emitter now asks the target table
  (`targ_ldbl_mant_dig`); that also removed the last stage1-vs-stage2
  divergence in the bridge object (all 397 `mir_gen_be.o` function
  bodies now match). Regression: `tests/cpp/negfloat_literals.cpp`.

With these fixes the stage2 `glcpp` compiles and runs the whole
`tests/cpp` corpus with the same results as stage1.

### Stage3: the bootstrap fixpoint

Feeding the stage2 binary back into the same script compiles EDG with the
self-hosted compiler and links a stage3 `glcpp`:

```sh
GLCPP=target/stage2/glcpp-stage2.exe STAGE2_OUT=target/stage3 \
    bash tools/stage2.bash link
```

All 75 files compile, the linked binary runs, and the stage2-vs-stage3
`tests/cpp` sweep matches exactly (the only remaining known gap is
`fp_classify`, which does not compile).
That is the fixpoint criterion, and the object comparison shows it
holds at the byte level:

- 73 of the 75 frontend objects are byte-identical between stage2 and
  stage3.
- In the other two, `fe_init.o` and `ifc_modules_templ.o`, every section
  (`.text`, `.rdata`, `.rodata`, `.data`, `.pdata`, `.xdata`) and every
  relocation entry is identical. The differences are compile-time inputs
  only:
  - `fe_init.o` embeds `__DATE__`/`__TIME__`; four bytes of `.rodata` hold
    the timestamp.
  - `ifc_modules_templ.o` names internal-linkage entities with EDG's
    "module id" (`_INTERNAL_19_ifc_modules_templ_c_<crc>`, see
    `make_module_id` in `host_envir.c`). The CRC covers the source file's
    modification time or, when that is unavailable, the compilation time,
    so the eight hex digits change on every run; the differing bytes all
    live in the COFF string table. Stage1 is equally nondeterministic
    here, so this is EDG's naming policy, not a stage2 defect.
- The two executables are the same size and identical section for section,
  except for the same four-byte timestamp string in `.rodata` (the module
  ids do not reach the linked image).

So stage2 and stage3 are the same compiler, which is what a completed
bootstrap is supposed to show.

The stage2 and stage3 trees include the bridge (`stage2/bridge`,
`stage3/bridge`) since `link` compiles it too. `tools/stage2-compare.bash
target/stage2 target/stage3` checks the object trees: every object must
be byte-identical, except that `.rodata` may differ (the `__DATE__`/
`__TIME__` timestamp in `fe_init.o`) and module-id CRCs in
internal-linkage symbols are normalized with `.strtab` ignored. Every
other section and every relocation offset/type/target must match. The
self-hosting probe runs this on Linux x86-64 and Windows; on Linux it also
builds a stage4 from the stage3 compiler and compares again. This is a local
check (it needs the `edg/` submodule and `--features cxx`), not part of CI.

With the bridge self-hosted, a bootstrap build also runs glcpp-compiled
C++ inside glcpp. Its `FuncEmitter::emit` forwards a `std::va_list` to
`vfprintf`, which on Windows exposed the SysV-vs-mingw `va_list` mismatch
described above; the driver's Microsoft-model flag fixes it, and
`tests/cpp/varargs.cpp` is the regression. The local stage2/stage3 check
compiles and runs `varargs` and `precompiled_returns` with both binaries and
diffs their output.

