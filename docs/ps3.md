# PlayStation 3 (CellOS Lv-2) target

`--target=powerpc64-unknown-ps3` compiles C for the PS3's Cell PPE
(PowerPC 2.02 + AltiVec, big-endian) with the native backend
(`-fbackend=native`; Cranelift has no PPC64 backend). PS3 is a
separate OS (`Os::Ps3`) next to Linux, sharing the PPC64 code
generator with a PS3 flavor (`Arch::Ppc64Ps3`).

Verified against Sony's `ppu-lv2-gcc` 4.1.1 (SDK 470.001, running
under Wine in the cross-reference VM) and by running glcc-produced
SELF files in RPCS3, in both call directions (glcc caller ↔ Sony
callee and Sony caller ↔ glcc callee: unified slots, mixed-class
overflow, partial-register aggregates, variadics, function
pointers, division libcalls).

## The weird part: ILP32 on a 64-bit ELF

PS3 objects are ELF64 (`elf64-powerpc-celloslv2`, `EI_OSABI` 0x66,
`e_flags` 0x01000000) on 64-bit registers, but the C data model is
ILP32 (`__POINTER_32BIT__`, `__LP32__`):

| type | size/align |
|---|---|
| `char` (signed), `_Bool` | 1 |
| `short`, `wchar_t` (unsigned) | 2 |
| `int`, `long`, pointers, `size_t`, `ptrdiff_t`, enums | 4 |
| `long long`, `double`, `long double` (= `double`) | 8 |
| `va_list` | 4 (one `char *`) |

`Target::PS3` in `crates/glcc_frontend/src/target/mod.rs` pins this.
Note `__int128` does not exist in Sony's GCC 4.1; glcc's frontend
accepts it (16-byte, 16-aligned) — treat wider-than-64-bit integer
use on PS3 as untested.

## Calling convention (ELFv1 family, PS3 flavor)

Shared with Linux ELFv1 PPC64, except where noted. All of this was
checked against `ppu-lv2-gcc -S`/`-c` output:

- **Unified parameter slots.** Every argument occupies slot(s)
  starting at callerSP+48 in declaration order, floats included.
  GP register for slot *k* < 8 is `r3+k` (floats leave their GP
  slot to the save area); FPRs `f1`–`f13` are assigned by float
  counter. Slot ≥ 8 lives on the stack at `48+8k`. A stack scalar
  narrower than 8 bytes sits in the slot's low bytes (`+4` for
  32-bit on PS3).
- **Aggregates** return through a hidden pointer in `r3`. As
  parameters they occupy consecutive doubleword chunks: the first
  ones fill GP registers by slot, the rest continue on the stack.
  A single-doubleword aggregate is **right-justified** in its
  register; larger ones pack chunk-by-chunk big-endian.
- **Variadics** use the old-style parameter area: named registers
  spill to callerSP+48…, `va_list` is a 32-bit pointer to the first
  anonymous slot, each `va_arg` advances 8 bytes. Floats arrive
  both in FPRs (for named parameters) and in their slot.
- **Function pointers** are 32-bit addresses of 8-byte descriptors
  `{code, toc}` in `.opd`. Indirect calls load the code word into
  CTR and `bctrl`; this backend leaves `r2` (the single-module
  TOC set by the PS3 startup code) untouched and addresses globals
  absolutely (`lis`/`addi`), so it targets statically linked
  executables, not PRX modules. Direct calls reference the
  local-entry code symbol `.<name>` — the Sony linker does not
  retarget REL24 through `.opd`.
- **Division** is libgcc (`__divdi3` & friends) as on PPC64
  Linux; Sony's `libgcc.a` provides them.
- Frame: `r31` frame pointer at the incoming SP (linkage area at
  `fp+0..47`, LR at `fp+16`, parameter area from `fp+48`), locals
  below `fp`, callee-saved `r14–r30`/`f14–f31`.

## Building and running

Compile to a PS3 object (always works, no Sony tools needed):

```sh
cargo build
./target/debug/glcc --target=powerpc64-unknown-ps3 -fbackend=native -c hello.c -o hello.o
```

Linking needs a PS3 gcc driver. Set `GLCC_CC` to a wrapper around
Sony's `ppu-lv2-gcc` (in the VM: `wine .../ppu-lv2-gcc.exe
-mcpu=cell ...`), or install PSL1GHT's `powerpc64-ps3-elf-gcc`;
the driver then links through it without appending glccrt:

```sh
GLCC_CC=./ppu-lv2-gcc.sh ./target/debug/glcc \
    --target=powerpc64-unknown-ps3 -fbackend=native hello.c -o hello.elf
```

Package and run (the packaging step is Sony-only and annoying, as
advertised):

```sh
wine ~/ps3/cell/host-win32/bin/make_fself.exe hello.elf hello.self   # in the VM
rpcs3 hello.self                                                     # TTY output in ~/.cache/rpcs3/TTY.log
```

RPCS3's config has a GDB server (`GDB Server: 127.0.0.1:2345`), so
a PPU-capable gdb can attach to a frozen guest for debugging.

Regression coverage: `tests/ps3/run.sh` (qemu-ppc64, `-R 1G` so
the guest stack fits in 32-bit pointers) exercises the model and
ABI glcc-to-glcc; `tests/ppc64/run.sh` covers the shared Linux
flavor. The Sony/RPCS3 interop checks above were run ad hoc
during bring-up; see the VM `~/out/ps3probe` interop/rev sources.

## GCM triangle (verified in RPCS3)

A GCM triangle (passthrough vertex shader, constant-orange
fragment shader; ucode produced by `sce-cgc -profile
sce_vp_rsx`/`sce_fp_rsx`) renders with **no Sony-compiled code**:
glcc compiles the TU, Sony's linker driver only links
`libgcm_cmd.a`/`libgcm_sys_stub.a`/`libsysutil_stub.a`, and
`make_fself` packages the SELF. Verified under RPCS3/Xvfb by
framebuffer capture (orange `(255,64,0)` triangle on the
`(16,32,64)` clear color). The program itself lives outside this
repo (licensing) in the sibling `green` repo,
`games/triangle/source/ps3/triangle.c`, built by its `construct`
tool with glcc running in the VM (see green's README).

Two ABI facts this surfaced:

- The `libgcm_cmd.a` command symbols are the SDK's *internal*
  context-taking forms (`cellGcmSetSurface(ctx, ...)`); the public
  no-context API is header-inline wrappers passing
  `*gCellGcmCurrentContext`. The green triangle TU mirrors those wrappers
  with `__asm__`-labelled declarations instead of including
  `<cell/gcm.h>` (whose inline command functions are heavy and
  still being brought up under glcc).
- PPC64 calls must save/restore `r2` around the branch: a PRX stub
  tail-jumps to the module function with the module's TOC and does
  not restore the caller's (Sony callers reload `r2` from
  `40(r1)` after every stub call). The encoder now welds
  `std r2,40(r1)` / `ld r2,40(r1)` around every `bl`/`blr`.

## Known limitations

- **VMX coverage is partial**: 128-bit vector arguments/returns
  (v2-v13, return v2, callee-saved v20-v31), `__vector` types and
  the core `__builtin_vec_*` set work (native `vaddfp`/`vmaddfp`-as-
  multiply, compares, `vsel`/`vperm` encodings, slot scalarization
  for the rest), but `madd` is unfused, `<altivec.h>`'s exotic
  builtins (pack/unpack, `vec_msum`, DST stream hints, ...) are not
  catalogued. The SDK headers' `cntlzw` inline asm now compiles
  (native-backend inline asm, below); full `<cell/gcm.h>` inclusion
  is untested. See the triangle note below.
- **Inline asm (native backend)**: `r`/`f`/`v`/`m`/`i` constraints,
  ties, pins, `asm goto`, symbolic immediates (incl. `@toc@ha/@l`)
  and clobbers work in place via glasm (see `docs/inline-asm.md`);
  GOT16 fragment relocations are emitted but Sony's linker rejects
  them (PS3 uses TOC16). Templates containing calls must declare
  caller-saved clobbers. No exception handling, no `long double`
  beyond `double`.
- **No TLS**: `_Thread_local` gets absolute addressing, which is
  wrong on PS3 (TLS is `r13`-relative there).
- **Static executables only**: no PRX/shared-module linking.
  Calls save/restore the TOC around `bl`/`blr` (`std`/`ld r2,40(r1)`
  at encode time), which is what PRX stub calls require; a shared
  module's own TOC setup is still unsupported.
- SPU code is out of scope (separate 32-bit in-order arch).
