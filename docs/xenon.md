# Xbox 360 (Xenon) target

`--target=powerpc64-unknown-xenon` compiles C for the Xbox 360's
triple-core PowerPC ("Xenon" PPU, big-endian) with the native
backend (`-fbackend=native`; Cranelift has no PPC64 backend). Xenon
is a separate OS (`Os::Xenon`) next to Linux and PS3, sharing the
PPC64 code generator with an MSVC flavor (`Arch::Ppc64Xenon`,
`ppc64::Flavor::Xenon`).

Verified against Microsoft's XDK `cl.exe` 16.00 (golden assembly
and object output) in the cross-reference VM, and by running
glcc-produced `.xex` files under Xenia Canary: a pure-C D3D9
triangle compiled entirely with glcc renders (gradient triangle on
the clear color; the program lives in the green repo's
`games/triangle/source/xenon/`, built by its `construct` tool).

C++ is out of scope: the EDG front end has no MSVC-ABI support, so
all system interaction from Xenon C is through self-declared
prototypes (the D3D9 internal `D3DDevice_*` C entry points, kernel
imports), never by including XDK headers.

There are no usable pure-C D3D headers for Xenon, including under
Microsoft's own compiler: `cl.exe` in C mode rejects `xtl.h` /
`d3d9.h` (the `__vector4`/`XMVECTOR` types and parts of the
`xbox.h` chain are C++-only), despite the `#ifndef __cplusplus`
struct sections in `d3d9.h`. The types/constants header
(`d3d9types.h` + `d3d9gpu.h`) *can* be used from glcc C with a
small shim — UTF-8-transcoded copies (the native preprocessor
rejects the originals' Latin-1 comment bytes), a short prelude of
basic Win32 typedefs plus a struct-image `D3DVECTOR4`, and
`-U_MSC_EXTENSIONS` to skip sal.h's backslash include — verified
compiling against the XDK 21256 headers. `d3d9.h` itself still
resists: `#endif` trailing junk the preprocessor rejects,
`__IsIntConst`, and the `xbox.h` chain's encoding. Hand-declaring
the ~15 used entry points (as the green triangle does) remains
the pragmatic path; beware that glcc ignores MSVC's
`#pragma bitfield_order`, so bitfield-heavy `d3d9gpu.h` structs
need layout verification before trusting them across the ABI.

## Data model: ILP32 on 64-bit registers, COFF objects

| type | size/align |
|---|---|
| `char` (signed), `_Bool` | 1 |
| `short`, `wchar_t` (unsigned) | 2 |
| `int`, `long`, pointers, `size_t`, `ptrdiff_t`, enums | 4 |
| `long long`, `double`, `long double` (= `double`) | 8 |
| `va_list` | 4 (one `char *`) |

`Target::XENON` in `crates/glcc_frontend/src/target/mod.rs` pins
this (identical numbers to PS3; the *container* differs: COFF
PPCBE objects — machine `0x01F2`, characteristics `0x0180` —
instead of ELF64). `__int128` does not exist in MSVC; glcc's
frontend accepts it, wider-than-64-bit use is untested.

## Calling convention (MSVC PowerPC)

Checked against `cl.exe /Od` listings and `/disasm` output:

- **Unified parameter slots.** Every argument occupies slot(s)
  starting at callerSP+16 in declaration order, floats included
  (the same unified model as ELFv1, with a 16-byte linkage area
  instead of 48). GP register for slot *k* < 8 is `r3+k` (floats
  leave their GP slot to the save area); FPRs `f1`–`f13` are
  assigned by float counter. Slot ≥ 8 lives on the stack at
  `16+8k`. A stack scalar narrower than 8 bytes sits in the slot's
  low bytes (`+4` for 32-bit).
- **Aggregates.** Power-of-two-sized aggregates of 1/2/4/8 bytes
  travel in one GP register (right-justified) and return in `r3`
  (verified for sizes 1, 2, 4, 8 vs 3, 5, 6, 9+ which use the
  hidden-pointer form). All other aggregates return through a
  hidden pointer in `r3` and pass as consecutive doubleword
  chunks in the following slots.
- **Variadics** use the old-style parameter area: named registers
  spill to their slots, `va_list` is a 32-bit pointer to the first
  anonymous slot, each `va_arg` advances 8 bytes (floats promoted
  to double arrive in the slot's GP register as well as the FPR).
  glcc's caller and callee sides both follow this; note MSVC's
  *public* `stdarg.h` macros advance by `sizeof` rounded to 4 and
  are not what the CRT libraries themselves use.
- **Function pointers** are plain 32-bit code addresses (no
  descriptors, no TOC): indirect calls are `mtctr`/`bctrl`.
  Direct calls are a plain `bl` (REL24) with no TOC weld.
- **Division** is hardware (`divw`/`divwu`/`divd`/`divdu`) plus
  MSVC's trap-on-zero and signed-overflow trap sequences; the
  libgcc `__divdi3` helpers do not exist in the MSVC CRT.
- **Frames.** The backend keeps its r31 frame pointer (the ABI
  tolerates it: r31 is callee-saved on Xenon too), but the saved
  LR goes at `fp-8` and the old FP at `fp-16`, below the entry SP,
  matching MSVC's save-before-allocate layout. The encoder scratch
  slot sits below the callee saves at `fp-(24+saved)`.

## Objects and linking

glcc emits COFF PPCBE directly (hand-rolled writer in
`crates/glasm/src/coff.rs`): REFHI/REFLO relocations name the
*instruction* (the 16-bit field is its low halfword) each followed
by a PAIR companion, REL24 fields pre-patched with the
object-space displacement (the MSVC linker adjusts by the change
in symbol-minus-instruction), `.bss` size in SizeOfRawData with a
null raw pointer, and a `.drectve` section carrying the usual
`/DEFAULTLIB` directives (LIBCMT, XAPILIB, XBOXKRNL, OLDNAMES) so
`link.exe` pulls the CRT whose `mainCRTStartup` calls `main`.

Linking and packaging use the XDK tools:

```sh
cargo build
./target/debug/glcc --target=powerpc64-unknown-xenon -fbackend=native \
    -c triangle.c -o triangle.obj
wine .../XDK/bin/win32/link.exe /nologo /DEBUG:NONE \
    /NODEFAULTLIB:OLDNAMES.lib /OUT:triangle.exe /MACHINE:PPCBE \
    /SUBSYSTEM:XBOX /LIBPATH:.../XDK/lib/xbox /LIBPATH:.../vc/lib \
    d3d9.lib xapilib.lib triangle.obj
wine .../XDK/bin/win32/imagexex.exe /nologo /out:triangle.xex triangle.exe
xenia_canary triangle.xex   # in an Xvfb session on Linux hosts
```

The driver does the link step itself when `GLCC_LD` names a
`link.exe` (or wrapper script) and `GLCC_XDK_LIB` gives the library
directories (`:`-separated); `-ld3d9` becomes `d3d9.lib`. Under
host Wine the wrapper must rewrite absolute Unix paths to `Z:\`
form or link.exe parses them as switches. The green repo's
`construct build xenon` drives the whole flow in the VM.

## Known limitations

- **No `.pdata` unwind metadata is emitted.** MSVC objects carry
  per-function `.pdata` entries (function address + prolog/frame
  info word) that the Xbox exception handler and stack walker
  consult; leaf functions have none. Our functions link and run
  without them (Xenia included), but crash traceback through glcc
  frames will be poor. Emitting best-effort `.pdata` is future
  work.
- **VMX128 coverage is the ELFv1 mapping** (v2–v13 argument
  registers), shared internal consistency only: MSVC-compiled
  callees taking `__vector128` arguments may not match. The D3D9
  C API used by the triangle takes no vectors.
- **Inline asm**: the PPC64 selection/encoder paths work through
  glasm fragments, but fragment relocations for Xenon go through
  the ELF-typed conversion in `ppc64/asm.rs`; symbolic-immediate
  (`@ha`/`@l`) templates in Xenon objects are untested.
- **No TLS**: `_Thread_local` gets absolute addressing (wrong on
  Xenon too). **No EH**: personalities are rejected like other
  PPC64 flavors.
- `-g` DWARF is dropped for COFF objects (as on Windows).
