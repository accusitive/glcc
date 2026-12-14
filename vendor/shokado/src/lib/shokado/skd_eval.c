#include "skd_eval.h"
#include "skd_context.h"

typedef struct SKDEvalPiece SKDEvalPiece;

struct SKDEvalPiece {
	SKDIRModule*      module;
	SKDVec(SKDUint32) functions;
	SKDVec(SKDUint32) work;
	SKDVec(SKDUint32) callees;
	SKDTable          seen;
	SKDLength         n_bodies;
};

static SKDStatus skd_eval_check_undefined(SKDEval* evaluator, SKDIRModule* module,
                                          SKDUint32 function, SKDLocation from)
{
	const SKDIRGlobal* const unset =
		skd_ir_find_unset(module, skd_slice_load(module->functions, function), evaluator->ctx);
	evaluator->undefined_function = function;
	if (!unset) {
		return SKD_STATUS_NOT_FOUND;
	}
	const SKDDiagnostic diag = evaluator->loader.locate.fn(evaluator->loader.locate.udata, from);
	const SKDString name = unset->symbol.name;
	skd_report(evaluator->ctx, diag, "'{}' has no value until the IR is instantiated with it", name);
	return SKD_STATUS_INVALID;
}

static SKDStatus skd_eval_visit(SKDEval* evaluator, SKDEvalPiece* piece, SKDUint32 function,
                                SKDLocation from)
{
	SKDContext* const ctx = evaluator->ctx;
	SKDIRModule* const module = piece->module;
	const SKDIRFunction* const fn = skd_slice_load(module->functions, function);
	SKDUint32 found = 0;
	if (skd_table_find_key(&piece->seen, function, &found)) {
		return SKD_STATUS_OK;
	}
	skd_table_insert(ctx, &piece->seen, function, function);
	if (evaluator->addresses[function]) {
		skd_vec_push(ctx, piece->callees, function);
		return SKD_STATUS_OK;
	} else if (skd_ir_body(fn)) {
		skd_vec_push(ctx, piece->work, function);
		return SKD_STATUS_OK;
	} else if (fn->instance && skd_ir_body(skd_slice_load(module->templates, fn->template_id))) {
		return skd_eval_check_undefined(evaluator, module, function, from);
	}
	const SKDDiagnostic diag = evaluator->loader.locate.fn(evaluator->loader.locate.udata, from);
	skd_report(ctx, diag, "'{}' isn't defined by any imported module", fn->symbol.name);
	return SKD_STATUS_INVALID;
}

static SKDStatus skd_eval_gather(SKDEval* evaluator, SKDEvalPiece* piece, SKDUint32 root,
                                 SKDLocation from)
{
	SKDContext* const ctx = evaluator->ctx;
	SKDStatus status = skd_eval_visit(evaluator, piece, root, from);
	if (status != SKD_STATUS_OK) {
		return status;
	}
	while (skd_vec_length(piece->work) != 0) {
		const SKDUint32 function = skd_vec_pop(piece->work);
		const SKDIRFunction* const fn = skd_slice_load(piece->module->functions, function);
		const SKDIRSummary* const summary = skd_ir_summary(piece->module, fn, ctx);
		skd_vec_push(ctx, piece->functions, function);
		if (summary->flags & SKD_IR_SUMMARY_CONST_OPS) {
			return skd_eval_check_undefined(evaluator, piece->module, function, from);
		}
		for (SKDLength i = 0; i < summary->calls && status == SKD_STATUS_OK; i++) {
			status = skd_eval_visit(evaluator, piece, summary->names[i], from);
		}
		if (status != SKD_STATUS_OK) {
			return status;
		}
	}
	piece->n_bodies = skd_vec_length(piece->functions);
	for skd_vec_each(const SKDUint32, callee, piece->callees) {
		skd_vec_push(ctx, piece->functions, *callee);
	}
	return SKD_STATUS_OK;
}

static SKDStatus skd_eval_compile(SKDEval* evaluator, const SKDEvalPiece* piece, SKDLocation from) {
	SKDContext* const ctx = evaluator->ctx;
	SKDIRModule* const module = piece->module;
	const SKDWords functions = { piece->functions, skd_vec_length(piece->functions) };
	const SKDLength n_functions = skd_slice_length(functions);
	const SKDLength n_bodies = piece->n_bodies;
	SKDVec(SKDUint32) externs = skd_acquire_scratch_vec(ctx, SKDUint32, n_functions);
	SKDWords placed = { SKD_NULLPTR, 0 };
	for skd_slice_each(const SKDUint32, function, functions) {
		skd_vec_push(ctx, externs, evaluator->addresses[*function]);
	}
	skd_ir_module_fini(&evaluator->piece);
	skd_ir_module_init(&evaluator->piece, ctx);
	SKDStatus status = skd_ir_module_extract(&evaluator->piece, module, functions, n_bodies, ctx);
	if (status == SKD_STATUS_OK) {
		const SKDWords given = { externs, skd_vec_length(externs) };
		status = skd_vm_loader_compile(&evaluator->loader, &evaluator->piece, given, &placed, from);
	}
	for (SKDLength i = 0; status == SKD_STATUS_OK && i < n_bodies; i++) {
		evaluator->addresses[skd_slice_load(functions, i)] = skd_slice_load(placed, i);
	}
	skd_release_scratch_vec(ctx, externs);
	return status;
}

#define SKD_EVAL_SCRATCH(o, V, H, M, S) \
	V(o, functions, SKDUint32, 16) V(o, work, SKDUint32, 16) V(o, callees, SKDUint32, 16) \
	H(o, seen)

static SKDStatus skd_eval_load(SKDEval* evaluator, SKDIRModule* module, SKDUint32 root,
                               SKDLocation from)
{
	SKDContext* const ctx = evaluator->ctx;
	SKDEvalPiece piece;
	if (evaluator->addresses[root]) {
		return SKD_STATUS_OK;
	}
	piece.module = module;
	skd_acquire_scratch_members(SKD_EVAL_SCRATCH, &piece)
	SKDStatus status = skd_eval_gather(evaluator, &piece, root, from);
	if (status == SKD_STATUS_OK) {
		status = skd_eval_compile(evaluator, &piece, from);
	}
	skd_release_scratch_members(SKD_EVAL_SCRATCH, &piece)
	return status;
}

#undef SKD_EVAL_SCRATCH

SKDEvalOptions skd_eval_default_options(void) {
	return skd_agg(SKDEvalOptions){ 1ull << 24, skd_vm_default_options() };
}

void skd_eval_init(const SKDEvalOptions* options, SKDEval* evaluator, SKDContext* ctx) {
	skd_memory_fill(evaluator, 0, sizeof *evaluator);
	evaluator->ctx = ctx;
	evaluator->steps = options->steps;
	skd_ir_module_init(&evaluator->piece, ctx);
	skd_vm_loader_init(&options->vm, &evaluator->loader, ctx);
}

void skd_eval_fini(SKDEval* evaluator) {
	skd_vm_loader_fini(&evaluator->loader);
	skd_ir_module_fini(&evaluator->piece);
}

void skd_eval_acquire(SKDEval* evaluator) {
	evaluator->addresses = skd_acquire_scratch_vec(evaluator->ctx, SKDUint32, 64);
}

void skd_eval_release(SKDEval* evaluator) {
	skd_release_scratch_vec(evaluator->ctx, evaluator->addresses);
}

SKDStatus skd_eval_call(SKDEval* evaluator, SKDIRModule* module, SKDUint32 function,
                        const SKDConst* args, SKDConst* result, SKDLocation from)
{
	skd_vec_resize(evaluator->ctx, evaluator->addresses, skd_slice_length(module->functions));
	const SKDStatus status = skd_eval_load(evaluator, module, function, from);
	if (status != SKD_STATUS_OK) {
		return status;
	}
	const SKDType* const type = skd_slice_load(module->functions, function)->symbol.type;
	const SKDUint32 entry = evaluator->addresses[function];
	const SKDStatus ran =
		skd_vm_loader_call(&evaluator->loader, entry, type, args, result, evaluator->steps, from);
	if (ran == SKD_STATUS_OK || evaluator->loader.vm.faults != 0) {
		evaluator->steps = evaluator->loader.vm.steps;
	}
	return ran;
}
