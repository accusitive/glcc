#ifndef SKD_OPT_H
#define SKD_OPT_H

#include "skd_common.h"

SKD_EXTERN_C_BEGIN

// Optimizer for IR modules. Passes are selected by flags and run in a fixed order. There is one
// file per pass.

typedef struct SKDIRModule SKDIRModule;
typedef struct SKDOptStats SKDOptStats;

typedef SKDUint32 SKDOptFlags;

enum SKDOptBit {
#define SKD(name, text) SKD_OPT_BIT_##name,
#include "tab/opt_pass.inl"
	SKD_OPT_PASSES
};

enum SKDOptFlag {
#define SKD(name, text) SKD_OPT_##name = 1u << SKD_OPT_BIT_##name,
#include "tab/opt_pass.inl"
	SKD_OPT_ALL = (1u << SKD_OPT_PASSES) - 1
};

struct SKDOptStats {
	SKDLength dce;     // instructions, functions and globals removed as dead
	SKDLength dse;     // stores removed as dead
	SKDLength rle;     // loads replaced by a value already known
	SKDLength cse;     // instructions replaced by an equal earlier one
	SKDLength mem2reg; // locals promoted to SSA values
	SKDLength fold;    // instructions folded into constants
	SKDLength algebra; // instructions rewritten into simpler ones
	SKDLength inlined; // calls replaced by the body of the callee
	SKDLength sroa;    // aggregates split into a value per leaf
	SKDLength narrow;  // loads narrowed to the part that is read
	SKDLength ifconv;  // ifs replaced by selects
	SKDLength invert;  // loops turned into guarded loops that test at the bottom
	SKDLength bits;    // operations bypassed and operands zeroed for bits nothing reads
};

typedef struct SKDOptOptions SKDOptOptions;

struct SKDOptOptions {
	SKDOptFlags flags;
};

SKD_API SKDOptOptions skd_opt_default_options(void);
SKD_API SKDString skd_opt_name(SKDUint32 pass);
SKD_API SKDStatus skd_opt(const SKDOptOptions* options, SKDIRModule* module, SKDOptStats* stats,
                          SKDContext* ctx);

SKD_EXTERN_C_END

#endif
