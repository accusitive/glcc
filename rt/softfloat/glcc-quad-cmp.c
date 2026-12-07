// glcc glue: the vendored quad comparison bodies under glcc's
// `__glcc_*` namespace. compiler-rt's comparetf2.c spells the entries
// `__letf2`/`__getf2`/`__unordtf2` and adds `__attribute__((alias(...)))`
// shorthands (`__eqtf2`, `__lttf2`, ...); glcc resolves an alias target
// by name when the alias declaration registers, so renaming the
// shorthands at compile time would leave them pointing at symbols that
// no longer exist. The bodies below are the vendored
// `fp_compare_impl.inc` statics, so the arithmetic is still upstream's.
//
// The backend only needs three entries: `__glcc_letf2` (0 on equality,
// -1 on less, 1 on greater or unordered), `__glcc_getf2` (-1 on less or
// unordered, 0 on equality, 1 on greater) and `__glcc_unordtf2`.
#define QUAD_PRECISION
#include "fp_lib.h"
#include "fp_compare_impl.inc"

COMPILER_RT_ABI CMP_RESULT __glcc_letf2(fp_t a, fp_t b) { return __leXf2__(a, b); }

COMPILER_RT_ABI CMP_RESULT __glcc_getf2(fp_t a, fp_t b) { return __geXf2__(a, b); }

COMPILER_RT_ABI CMP_RESULT __glcc_unordtf2(fp_t a, fp_t b) {
  return __unordXf2__(a, b);
}
