// glcc soft-float glue: rounding-mode query and inexact raising for
// the vendored quad-add path. Implemented against the x87 control
// and status words directly on x86-64, and the FPCR/FPSR on aarch64
// (no libc link dependency, so the runtime links clean):
// `fesetround` programs those fields, which is what is read back,
// and the inexact divide sets the sticky inexact bit exactly like
// the `F80` helpers raise it through hardware. (The pure-integer
// quad paths elsewhere likewise leave MXCSR alone.)
//
// The `softfloat/` directory vendors llvm-project compiler-rt
// (release 19.1, Apache-2.0 WITH LLVM-exception; per-file license
// notices intact, files otherwise byte-identical upstream; see
// `LICENSE.txt` in this directory) for the
// operations with no hardware path on x86-64: quad add/sub/mul/div
// (`addtf3`, `subtf3`, `multf3`, `divtf3`), f32/f64<->quad
// (`extenddftf2`, `extendsftf2`, `trunctfdf2`, `trunctfsf2`),
// int32/int64<->quad (`floatsitf`, `floatunsitf`, `floatditf`,
// `floatunditf`, `fixtfsi`, `fixunstfsi`, `fixtfdi`, `fixunstfdi`),
// x87<->quad (`extendxftf2`, `trunctfxf2`), int128<->x87 (`floattixf`,
// `floatuntixf`, `fixxfti`, `fixunsxfti`), 128-bit clz (`clzti2`), and
// the quad comparison bodies (`fp_compare_impl.inc`, exported by the
// glcc-authored `glcc-quad-cmp.c` as `__glcc_letf2`/`__glcc_getf2`/
// `__glcc_unordtf2`).
//
// Entries are renamed to `__glcc_*` at compile time so our objects
// never collide with (or depend on) toolchain runtimes:
//
//   -D__addtf3=__glcc_addtf3 -D__subtf3=__glcc_subtf3
//   -D__multf3=__glcc_multf3 -D__divtf3=__glcc_divtf3
//   -D__extenddftf2=__glcc_extenddftf2 -D__extendsftf2=__glcc_extendsftf2
//   -D__trunctfdf2=__glcc_trunctfdf2 -D__trunctfsf2=__glcc_trunctfsf2
//   -D__floatsitf=__glcc_floatsitf -D__floatunsitf=__glcc_floatunsitf
//   -D__floatditf=__glcc_floatditf -D__floatunditf=__glcc_floatunditf
//   -D__fixtfsi=__glcc_fixtfsi -D__fixunstfsi=__glcc_fixunstfsi
//   -D__fixtfdi=__glcc_fixtfdi -D__fixunstfdi=__glcc_fixunstfdi
//   -D__extendxftf2=__glcc_extendxftf2 -D__trunctfxf2=__glcc_trunctfxf2
//   -D__floattixf=__glcc_floattixf -D__floatuntixf=__glcc_floatuntixf
//   -D__fixxfti=__glcc_fixxfti -D__fixunsxfti=__glcc_fixunsxfti
//   -D__clzti2=__glcc_clzti2
//
// (Internal cross-calls, e.g. `subtf3` -> `addtf3`, follow the same
// renames automatically.) ELF hosts compile each `.c` plus this file
// with the host C compiler and `ld -r` them behind the `glccrt.o`
// runtime (`build.rs`, `install.sh`); the Windows runtimes compile the
// same subset with glcc itself (`QUAD_TUS` in `build.rs`).
#include "fp_mode.h"

#if defined(__aarch64__)
__attribute__((visibility("hidden"))) CRT_FE_ROUND_MODE __fe_getround(void) {
  // FPCR RMode field (bits 23:22): 00 nearest, 01 up, 10 down, 11
  // toward zero. This is what `fesetround` programs, so soft-float
  // follows the live mode like the hardware paths do.
  unsigned long long fpcr;
  __asm__("mrs %0, fpcr" : "=r"(fpcr));
  switch ((fpcr >> 22) & 3) {
  case 1:
    return CRT_FE_UPWARD;
  case 2:
    return CRT_FE_DOWNWARD;
  case 3:
    return CRT_FE_TOWARDZERO;
  default:
    return CRT_FE_TONEAREST;
  }
}

__attribute__((visibility("hidden"))) int __fe_raise_inexact(void) {
  // One genuinely-inexact divide sets the FPSR inexact bit.
  volatile double one = 1.0;
  volatile double three = 3.0;
  volatile double inexact = one / three;
  (void)inexact;
  return 0;
}
#else
__attribute__((visibility("hidden"))) CRT_FE_ROUND_MODE __fe_getround(void) {
  // x87 control word RC field: 00 nearest, 01 down, 10 up, 11 toward
  // zero. This is what `fesetround` programs, so soft-float follows
  // the live mode like the hardware paths do.
  unsigned short cw;
  __asm__("fnstcw %0" : "=m"(cw));
  switch ((cw >> 10) & 3) {
  case 1:
    return CRT_FE_DOWNWARD;
  case 2:
    return CRT_FE_UPWARD;
  case 3:
    return CRT_FE_TOWARDZERO;
  default:
    return CRT_FE_TONEAREST;
  }
}

__attribute__((visibility("hidden"))) int __fe_raise_inexact(void) {
  // One genuinely-inexact divide sets SW.PE; stack-balanced, scratch
  // memory only, no flags touched besides the exception bits the op
  // itself raises.
  unsigned val = 3;
  __asm__ volatile("fld1; fildl %0; fdivp %%st, %%st(1); fstp %%st(0)"
                   : "+m"(val)
                   :
                   : "st");
  return 0;
}
#endif
