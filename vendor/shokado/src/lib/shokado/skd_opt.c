#include "skd_opt_pass.h"
#include "skd_context.h"
#include "skd_ir.h"

typedef struct SKDOptCall SKDOptCall;
typedef void (*SKDOptRun)(SKDIRModule* module, SKDLength* changed, SKDContext* ctx);

struct SKDOptCall {
	SKDIRModule* module;
	SKDOptFlags  flags;
	SKDOptStats* stats;
	SKDContext*  ctx;
};

static const SKDString SKD_OPT_NAMES[] = {
#define SKD(name, text) SKD_STRING_INIT(text),
#include "tab/opt_pass.inl"
};

static void skd_opt_run(const SKDOptCall* call, SKDUint32 bit, SKDOptRun pass, SKDLength* count) {
	skd_profile_begin(call->ctx, SKD_OPT_NAMES[bit]);
	pass(call->module, count, call->ctx);
	skd_profile_end(call->ctx, SKD_STATUS_OK);
}

static void skd_opt_maybe(const SKDOptCall* call, SKDUint32 bit, SKDOptRun pass, SKDLength* count) {
	if (call->flags & 1u << bit) {
		skd_opt_run(call, bit, pass, count);
	}
}

SKDString skd_opt_name(SKDUint32 pass) {
	return SKD_OPT_NAMES[pass];
}

static void skd_opt_run_mem(const SKDOptCall* call, SKDOptFlags flags) {
	skd_profile_begin(call->ctx, SKD_STRING("memory"));
	skd_opt_mem(call->module, flags, call->stats, call->ctx);
	skd_profile_end(call->ctx, SKD_STATUS_OK);
}

// CSE runs before the memory walk since pointers with a dynamic index are told apart by value
// and equal ones only count as one pointer once merged. Simplification runs again afterward for
// the values the memory walk forwards, and CSE once more for what that simplification expands,
// such as the same division by a constant in a quotient and a remainder. That simplification also
// folds the zeros and chains of casts demanded bits leaves. Narrowing comes after DCE because it
// counts every read of a load.
static void skd_opt_execute(SKDStack* stack, void* udata) {
	(void)stack;
	const SKDOptCall* const call = (const SKDOptCall*)udata;
	const SKDOptFlags flags = call->flags;
	SKDOptStats* const stats = call->stats;
	const SKDOptRun inliner = flags & SKD_OPT_INLINE ? skd_opt_inline : skd_opt_inline_always;
	skd_ir_widen(call->module, call->ctx);
	skd_opt_run(call, SKD_OPT_BIT_INLINE, inliner, &stats->inlined);
	skd_opt_maybe(call, SKD_OPT_BIT_DCE, skd_opt_globaldce, &stats->dce);
	skd_opt_maybe(call, SKD_OPT_BIT_MEM2REG, skd_opt_mem2reg, &stats->mem2reg);
	skd_opt_maybe(call, SKD_OPT_BIT_SROA, skd_opt_sroa, &stats->sroa);
	skd_opt_maybe(call, SKD_OPT_BIT_INVERT, skd_opt_invert, &stats->invert);
	skd_opt_maybe(call, SKD_OPT_BIT_FOLD, skd_opt_fold, &stats->fold);
	skd_opt_maybe(call, SKD_OPT_BIT_IFCONV, skd_opt_ifconv, &stats->ifconv);
	skd_opt_maybe(call, SKD_OPT_BIT_ALGEBRA, skd_opt_algebra, &stats->algebra);
	skd_opt_maybe(call, SKD_OPT_BIT_CSE, skd_opt_cse, &stats->cse);
	skd_opt_run_mem(call, flags & (SKD_OPT_RLE | SKD_OPT_DSE));
	skd_opt_maybe(call, SKD_OPT_BIT_BITS, skd_opt_bits, &stats->bits);
	skd_opt_maybe(call, SKD_OPT_BIT_FOLD, skd_opt_fold, &stats->fold);
	skd_opt_maybe(call, SKD_OPT_BIT_ALGEBRA, skd_opt_algebra, &stats->algebra);
	skd_opt_maybe(call, SKD_OPT_BIT_CSE, skd_opt_cse, &stats->cse);
	skd_opt_maybe(call, SKD_OPT_BIT_DCE, skd_opt_dce, &stats->dce);
	skd_opt_run_mem(call, flags & SKD_OPT_NARROW);
}

SKDOptOptions skd_opt_default_options(void) {
	return skd_agg(SKDOptOptions){ SKD_OPT_ALL };
}

SKDStatus skd_opt(const SKDOptOptions* options, SKDIRModule* module, SKDOptStats* stats,
                  SKDContext* ctx)
{
	const SKDOptFlags flags = options ? options->flags : SKD_OPT_ALL;
	SKDOptStats none;
	SKDOptCall call = { module, flags, stats ? stats : &none, ctx };
	skd_memory_fill(call.stats, 0, sizeof *call.stats);
	skd_profile_begin(ctx, SKD_STRING("optimize"));
	return skd_profile_end(ctx, skd_context_execute(ctx, skd_opt_execute, &call));
}
