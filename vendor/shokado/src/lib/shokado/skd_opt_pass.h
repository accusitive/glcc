#ifndef SKD_OPT_PASS_H
#define SKD_OPT_PASS_H

#include "skd_ir_pass.h"
#include "skd_opt.h"

SKD_EXTERN_C_BEGIN

void skd_opt_dce(SKDIRModule* module, SKDLength* removed, SKDContext* ctx);
void skd_opt_globaldce(SKDIRModule* module, SKDLength* removed, SKDContext* ctx);
void skd_opt_cse(SKDIRModule* module, SKDLength* replaced, SKDContext* ctx);
void skd_opt_fold(SKDIRModule* module, SKDLength* changed, SKDContext* ctx);
void skd_opt_algebra(SKDIRModule* module, SKDLength* changed, SKDContext* ctx);
void skd_opt_bits(SKDIRModule* module, SKDLength* changed, SKDContext* ctx);

// Memory walk for IR modules that does dead store elimination, redundant load elimination, and load
// narrowing as selected by the flags.
void skd_opt_mem(SKDIRModule* module, SKDOptFlags flags, SKDOptStats* stats, SKDContext* ctx);

// Promotion of locals into SSA values. Only locals that are loaded and stored whole are promoted.
// PHIs are inserted after every if and at both the top and the exit of every loop.
void skd_opt_mem2reg(SKDIRModule* module, SKDLength* promoted, SKDContext* ctx);

// Scalar replacement of aggregates in values. Structs and arrays built and read in pieces become
// one value per leaf. Extracts at a constant index read the leaf directly.
void skd_opt_sroa(SKDIRModule* module, SKDLength* split, SKDContext* ctx);

// Inliner for IR modules. Every call to a function with a body is replaced by a clone of that body.
// Callees are inlined before their callers.
void skd_opt_inline(SKDIRModule* module, SKDLength* inlined, SKDContext* ctx);
void skd_opt_inline_always(SKDIRModule* module, SKDLength* inlined, SKDContext* ctx);

// If-conversion for IR modules. Ifs whose arms only compute a few values are replaced by both arms
// and selects between the results. Inner ifs are converted before outer ones.
void skd_opt_ifconv(SKDIRModule* module, SKDLength* converted, SKDContext* ctx);
void skd_opt_invert(SKDIRModule* module, SKDLength* inverted, SKDContext* ctx);

SKD_EXTERN_C_END

#endif
