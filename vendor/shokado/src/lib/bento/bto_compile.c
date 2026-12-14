#include "bto_compile.h"
#include "bto_build.h"
#include "skd_context.h"
#include "skd_ir.h"
#include "skd_opt_pass.h"

typedef struct BTOParseImports BTOParseImports;
typedef struct BTOCompileBuild BTOCompileBuild;

struct BTOParseImports {
	const BTOParseOptions* options;
	BTOAST*                ast;
	SKDContext*            ctx;
	SKDIRModules           resolved;
};

struct BTOCompileBuild {
	const BTOAST* ast;
	SKDIRModule*  module;
	SKDContext*   ctx;
};

BTOParseOptions bto_parse_default_options(void) {
	BTOParseOptions options;
	skd_memory_fill(&options, 0, sizeof options);
	options.eval = skd_eval_default_options();
	return options;
}

BTOCompileOptions bto_compile_default_options(void) {
	BTOCompileOptions options;
	skd_memory_fill(&options, 0, sizeof options);
	options.eval = skd_eval_default_options();
	return options;
}

static SKDBool bto_parse_has_import(SKDVec(const SKDIRModule*) list, SKDString name) {
	for skd_vec_each(const SKDIRModule* const, elem, list) {
		if (skd_string_equal((*elem)->name, name)) {
			return true;
		}
	}
	return false;
}

static void bto_parse_load_import(SKDContext* ctx, SKDVec(const SKDIRModule*)* list,
                                  const BTOParseOptions* options, SKDString name, SKDDiagnostic at)
{
	if (bto_parse_has_import(*list, name)) {
		return;
	}
	const SKDIRModule* loaded = SKD_NULLPTR;
	const SKDStatus status = options->import.fn(options->import.udata, name, at, &loaded);
	if (status != SKD_STATUS_OK) {
		skd_raise(ctx, status);
	}
	skd_vec_push(ctx, *list, loaded);
}

static void bto_parse_resolve(SKDStack* stack, void* udata) {
	(void)stack;
	BTOParseImports* const state = (BTOParseImports*)udata;
	const BTOParseOptions* const options = state->options;
	const BTOAST* const ast = state->ast;
	SKDContext* const ctx = state->ctx;
	SKDVec(const SKDIRModule*) list = skd_acquire_scratch_vec(ctx, const SKDIRModule*, 16);
	for skd_slice_each(const SKDIRModule* const, elem, options->imports) {
		skd_vec_push(ctx, list, *elem);
	}
	const BTOASTNodes decls = bto_ast_children(ast->root);
	for skd_slice_each(BTOASTNode* const, elem, decls) {
		const BTOASTNode* const decl = *elem;
		if (decl->kind != BTO_AST_IMPORT) {
			continue;
		}
		const SKDDiagnostic at = bto_ast_diagnostic(ast, SKD_STATUS_NOT_FOUND, decl->location[0]);
		const SKDLength first = skd_vec_length(list);
		bto_parse_load_import(ctx, &list, options, bto_ast_ref(decl)->name, at);
		for (SKDLength i = first; i < skd_vec_length(list); i++) {
			const SKDIRModule* const imported = list[i];
			for skd_slice_each(const SKDString, name, imported->imports) {
				bto_parse_load_import(ctx, &list, options, *name, at);
			}
		}
	}
	const SKDLength count = skd_vec_length(list);
	if (count != 0) {
		const SKDIRModule** const copy = SKD_ALLOC_ARRAY(ctx, &state->ast->arena.allocator,
			const SKDIRModule*, count, false);
		skd_memory_copy(copy, list, sizeof *copy * count);
		state->resolved = skd_agg(SKDIRModules){ copy, count };
	}
	skd_release_scratch_vec(ctx, list);
}

SKDStatus bto_parse(const BTOParseOptions* options, BTOAST* ast, SKDContext* ctx) {
	const BTOParseOptions defaults = bto_parse_default_options();
	const BTOParseOptions* const active = options ? options : &defaults;
	const SKDStatus parsed = bto_parse_syntax(active->name, active->source, ast, ctx);
	SKDStatus status = parsed;
	if (parsed != SKD_STATUS_OOM && ast->root) {
		SKDIRModules imports = active->imports;
		status = SKD_STATUS_OK;
		if (active->import.fn) {
			BTOParseImports state = { active, ast, ctx, { SKD_NULLPTR, 0 } };
			status = skd_context_execute(ctx, bto_parse_resolve, &state);
			imports = state.resolved;
		}
		if (status == SKD_STATUS_OK) {
			const BTOSemaOptions sema = { ast, active->eval, imports };
			status = bto_sema(&sema, ctx);
		}
	}
	return parsed != SKD_STATUS_OK ? parsed : status;
}

static void bto_compile_build(SKDStack* stack, void* udata) {
	(void)stack;
	BTOCompileBuild* const state = (BTOCompileBuild*)udata;
	BTOBuild* const build = bto_build_new(state->ast, state->module, state->ctx);
	skd_profile_begin(state->ctx, SKD_STRING("build"));
	const SKDStatus status = skd_profile_end(state->ctx, bto_build_rest(build));
	bto_build_delete(build);
	if (status != SKD_STATUS_OK) {
		skd_raise(state->ctx, status);
	}
}

static void bto_compile_promote(SKDStack* stack, void* udata) {
	(void)stack;
	BTOCompileBuild* const state = (BTOCompileBuild*)udata;
	SKDLength promoted = 0;
	skd_opt_mem2reg(state->module, &promoted, state->ctx);
}

SKDStatus bto_compile(const BTOCompileOptions* options, SKDIRModule* module, SKDContext* ctx) {
	skd_ir_module_init(module, ctx);
	if (!options || !options->ast || !options->ast->root) {
		return SKD_STATUS_INVALID;
	} else if (options->ast->failed) {
		return SKD_STATUS_SEMA;
	}
	BTOCompileBuild state = { options->ast, module, ctx };
	SKDStatus status = skd_context_execute(ctx, bto_compile_build, &state);
	if (status == SKD_STATUS_OK) {
		SKDIRInstantiateOptions instantiate = skd_ir_instantiate_default_options();
		instantiate.eval = options->eval;
		instantiate.eval.vm.locate = skd_agg(SKDIRLocate){ bto_ast_locate, options->ast };
		status = skd_ir_instantiate(&instantiate, module, ctx);
		if (status == SKD_STATUS_INVALID) {
			status = SKD_STATUS_SEMA;
		}
	}
	if (status == SKD_STATUS_OK) {
		status = skd_context_execute(ctx, bto_compile_promote, &state);
	}
	return status;
}
