#include "bto_eval.h"
#include "bto_build.h"
#include "skd_context.h"

static SKDStatus bto_eval_link_imports(BTOEval* eval) {
	if (eval->linked) {
		return SKD_STATUS_OK;
	}
	for skd_slice_each(const SKDIRModule* const, module, eval->imports) {
		const SKDStatus status = skd_linker_add(&eval->linker, *module);
		if (status != SKD_STATUS_OK) {
			return status;
		}
	}
	skd_ir_strip(&eval->module);
	eval->linked = true;
	return SKD_STATUS_OK;
}

static SKDStatus bto_eval_link(BTOEval* eval, SKDUint32 function, const SKDType* instance,
                               SKDLocation from, SKDUint32* id)
{
	const SKDStatus imported = bto_eval_link_imports(eval);
	if (imported != SKD_STATUS_OK) {
		return imported;
	}
	const SKDStatus added = skd_linker_add(&eval->linker, &eval->home);
	if (added != SKD_STATUS_OK) {
		return added;
	}
	const SKDStatus instanced = skd_linker_instantiate(&eval->linker);
	if (instanced != SKD_STATUS_OK) {
		return instanced;
	} else if (instance) {
		return skd_linker_instance(&eval->linker, &eval->home, function, instance, from, id);
	}
	return skd_linker_function(&eval->linker, &eval->home, function, id)
		? SKD_STATUS_OK
		: SKD_STATUS_INVALID;
}

void bto_eval_init(const BTOEvalOptions* options, BTOEval* eval, SKDContext* ctx) {
	skd_memory_fill(eval, 0, sizeof *eval);
	eval->ctx = ctx;
	eval->ast = options->ast;
	eval->imports = options->imports;
	skd_ir_module_init(&eval->home, ctx);
	skd_ir_module_init(&eval->module, ctx);
	SKDEvalOptions eval_options = options->eval;
	eval_options.vm.locate = skd_agg(SKDIRLocate){ bto_ast_locate, options->ast };
	skd_eval_init(&eval_options, &eval->evaluator, ctx);
}

void bto_eval_fini(BTOEval* eval) {
	skd_eval_fini(&eval->evaluator);
	skd_ir_module_fini(&eval->module);
	skd_ir_module_fini(&eval->home);
}

void bto_eval_acquire(BTOEval* eval) {
	SKDIRBuilder* const builder = &eval->builder;
	eval->scratch = skd_acquire_scratch(eval->ctx);
	eval->build = bto_build_new(eval->ast, &eval->home, eval->ctx);
	skd_eval_acquire(&eval->evaluator);
	skd_ir_builder_init(builder, &eval->module, eval->ctx);
	const SKDAllocator* const allocator = &eval->scratch->allocator;
	skd_linker_init(&eval->linker, builder, allocator, &eval->evaluator);
}

void bto_eval_release(BTOEval* eval) {
	bto_build_delete(eval->build);
	skd_linker_fini(&eval->linker);
	skd_ir_builder_fini(&eval->builder);
	skd_eval_release(&eval->evaluator);
	skd_release_scratch(eval->ctx, eval->scratch);
}

SKDBool bto_eval_has(const BTOEval* eval, const BTOASTNode* fn, SKDUint32* id) {
	return bto_build_find_function(eval->build, fn, id);
}

SKDStatus bto_eval_build(BTOEval* eval, BTOASTNodes fns) {
	return bto_build_part(eval->build, fns);
}

const SKDType* bto_eval_instance_of(BTOEval* eval, const BTOASTNode* call) {
	return bto_build_instance_of(eval->build, call);
}

SKDStatus bto_eval_call(BTOEval* eval, SKDUint32 function, const SKDType* instance,
                        const SKDConst* args, SKDConst* result, SKDLocation from)
{
	SKDUint32 id = 0;
	const SKDStatus linked = bto_eval_link(eval, function, instance, from, &id);
	if (linked != SKD_STATUS_OK) {
		return linked;
	}
	return skd_eval_call(&eval->evaluator, &eval->module, id, args, result, from);
}
