#include "skd_context.h"
#include "skd_system.h"
#include "skd_type.h"
#include "skd_ir.h"
#include "skd_table.h"

typedef struct SKDIRCloner SKDIRCloner;

struct SKDIRCloner {
	SKDContext*          ctx;
	SKDIRModule*         clone;
	const SKDIRModule*   module;
	const SKDAllocator*  allocator;
	SKDTypeCloner        types;
	SKDIRCopy            copy;
	SKDWords             functions;
	SKDLength            n_bodies;
	SKDTable             function_ids;
	SKDTable             global_ids;
	SKDVec(SKDIRGlobal*) globals;
};

#define skd_ir_clone_slice(cloner, to, from) \
	skd_slice_clone((cloner)->ctx, &(to), (cloner)->allocator, (from))

static SKDUint32 skd_ir_copy_same(void* udata, SKDIRSymbolKind kind, SKDUint32 id) {
	(void)udata;
	(void)kind;
	return id;
}

SKDIRCopy skd_ir_copy_make(SKDContext* ctx, const SKDIRModule* from, SKDIRModule* into,
                           SKDTypeCloner* types)
{
	SKDIRCopy copy;
	skd_memory_fill(&copy, 0, sizeof copy);
	copy.ctx = ctx;
	copy.from = from;
	copy.into = into;
	copy.types = types;
	copy.remap = skd_agg(SKDIRRemap){ skd_ir_copy_same, SKD_NULLPTR };
	return copy;
}

static const SKDType* skd_ir_copy_type(const SKDIRCopy* copy, const SKDType* type) {
	const SKDType* clone = type;
	skd_type_clone(copy->types, copy->prefix, type, &clone);
	return clone;
}

static void skd_ir_copy_inst(const SKDIRCopy* copy, SKDIRInst* inst) {
	SKDUint32* const operand = skd_slice_data(skd_ir_operands(inst));
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	if (skd_ir_names_function(opcode)) {
		*operand = copy->remap.fn(copy->remap.udata, SKD_IR_SYMBOL_FUNCTION, *operand);
	} else if (opcode == SKD_IR_GLOBAL) {
		*operand = copy->remap.fn(copy->remap.udata, SKD_IR_SYMBOL_GLOBAL, *operand);
	} else if (skd_ir_names_type(opcode)) {
		const SKDType* const type = skd_slice_load(copy->from->named, *operand);
		skd_ir_name_type(copy->into, copy->ctx, skd_ir_copy_type(copy, type), operand);
	}
}

static SKDUint64 skd_ir_copy_generic(const SKDIRCopy* copy, SKDUint64 id) {
	return id != SKD_IR_TEMPLATE_NONE
		? copy->remap.fn(copy->remap.udata, SKD_IR_SYMBOL_TEMPLATE, (SKDUint32)id)
		: id;
}

static SKDIRBlock* skd_ir_copy_block(const SKDIRCopy* copy, const SKDIRFunction* function,
                                     SKDIRValueInfo* values, const SKDIRBlock* from)
{
	SKDContext* const ctx = copy->ctx;
	const SKDAllocator* const allocator = &copy->into->arena.allocator;
	SKDIRBlock* const block = SKD_ALLOC(ctx, allocator, SKDIRBlock, false);
	*block = *from;
	skd_slice_clone(ctx, &block->insts, allocator, from->insts);
	for skd_slice_each(SKDIRSlot, elem, block->insts) {
		const SKDIRInst* const original = elem->inst;
		const SKDLength size = skd_ir_inst_size(original);
		const SKDIRValue result = skd_ir_result(original);
		const SKDUint32 results = skd_ir_result_count(copy->from, function, original);
		SKDIRInst* const inst = SKD_ALLOC_ARRAY(ctx, allocator, SKDIRInst, size, false);
		skd_memory_copy(inst, original, sizeof(SKDIRInst) * size);
		for (SKDUint32 k = 0; k < results; k++) {
			values[result + k].def = inst;
		}
		skd_ir_copy_inst(copy, inst);
		elem->inst = inst;
	}
	return block;
}

void skd_ir_copy_body(const SKDIRCopy* copy, SKDIRFunction* fn, const SKDIRFunction* source) {
	SKDContext* const ctx = copy->ctx;
	const SKDAllocator* const allocator = &copy->into->arena.allocator;
	skd_slice_clone(ctx, &fn->callees, allocator, source->callees);
	skd_slice_clone(ctx, &fn->args, allocator, source->args);
	skd_slice_clone(ctx, &fn->values, allocator, source->values);
	skd_slice_clone(ctx, &fn->blocks, allocator, source->blocks);
	fn->template_id = (SKDUint32)skd_ir_copy_generic(copy, source->template_id);
	for skd_slice_each(SKDIRCallee, callee, fn->callees) {
		callee->template_id = skd_ir_copy_generic(copy, callee->template_id);
		callee->type = skd_ir_copy_type(copy, callee->type);
	}
	SKDIRValueInfo* const values = skd_slice_data(fn->values);
	for (SKDLength n = skd_slice_length(fn->values), i = 1; i < n; i++) {
		values[i].type = skd_ir_copy_type(copy, values[i].type);
	}
	for skd_slice_each(SKDIRBlock*, elem, fn->blocks) {
		*elem = skd_ir_copy_block(copy, source, values, *elem);
	}
}

static const SKDType* skd_ir_clone_type(SKDIRCloner* cloner, const SKDType* type) {
	return skd_ir_copy_type(&cloner->copy, type);
}

static SKDIRFunction* skd_ir_clone_function(SKDIRCloner* cloner, const SKDIRFunction* source) {
	SKDIRFunction* const fn = SKD_ALLOC(cloner->ctx, cloner->allocator, SKDIRFunction, true);
	*fn = *source;
	fn->symbol.type = skd_ir_clone_type(cloner, source->symbol.type);
	if (source->instance) {
		fn->instance = skd_ir_clone_type(cloner, source->instance);
	}
	skd_ir_clone_slice(cloner, fn->symbol.name, source->symbol.name);
	skd_ir_clone_slice(cloner, fn->inputs, source->inputs);
	skd_ir_clone_slice(cloner, fn->outputs, source->outputs);
	skd_ir_copy_body(&cloner->copy, fn, source);
	return fn;
}

static SKDIRGlobal* skd_ir_clone_global(SKDIRCloner* cloner, const SKDIRGlobal* source) {
	SKDIRGlobal* const global = SKD_ALLOC(cloner->ctx, cloner->allocator, SKDIRGlobal, true);
	*global = *source;
	global->symbol.type = skd_ir_clone_type(cloner, source->symbol.type);
	skd_ir_clone_slice(cloner, global->symbol.name, source->symbol.name);
	skd_ir_clone_slice(cloner, global->data, source->data);
	return global;
}

static void skd_ir_clone_begin(SKDIRCloner* cloner) {
	SKDIRModule* const clone = cloner->clone;
	skd_type_cloner_init(&cloner->types, cloner->ctx, &clone->types);
	cloner->copy = skd_ir_copy_make(cloner->ctx, cloner->module, clone, &cloner->types);
	cloner->copy.remap.udata = cloner;
	skd_ir_clone_slice(cloner, clone->name, cloner->module->name);
	skd_ir_clone_slice(cloner, clone->files, cloner->module->files);
	for skd_slice_each(SKDIRFile, file, clone->files) {
		skd_ir_clone_slice(cloner, file->name, file->name);
		skd_ir_clone_slice(cloner, file->path, file->path);
	}
}

static void skd_ir_clone_execute(SKDStack* stack, void* udata) {
	(void)stack;
	SKDIRCloner* const cloner = (SKDIRCloner*)udata;
	const SKDIRModule* const module = cloner->module;
	SKDIRModule* const clone = cloner->clone;
	skd_ir_clone_begin(cloner);
	skd_ir_clone_slice(cloner, clone->imports, module->imports);
	skd_ir_clone_slice(cloner, clone->aliases, module->aliases);
	skd_ir_clone_slice(cloner, clone->functions, module->functions);
	skd_ir_clone_slice(cloner, clone->templates, module->templates);
	skd_ir_clone_slice(cloner, clone->globals, module->globals);
	skd_ir_clone_slice(cloner, clone->named, module->named);
	clone->capacity = skd_slice_length(clone->named);
	for skd_slice_each(SKDString, name, clone->imports) {
		skd_ir_clone_slice(cloner, *name, *name);
	}
	for skd_slice_each(SKDIRAlias, alias, clone->aliases) {
		skd_ir_clone_slice(cloner, alias->symbol.name, alias->symbol.name);
		alias->symbol.type = skd_ir_clone_type(cloner, alias->symbol.type);
	}
	for skd_slice_each(const SKDType*, type, clone->named) {
		*type = skd_ir_clone_type(cloner, *type);
	}
	for skd_slice_each(SKDIRFunction*, fn, clone->functions) {
		*fn = skd_ir_clone_function(cloner, *fn);
	}
	for skd_slice_each(SKDIRFunction*, fn, clone->templates) {
		*fn = skd_ir_clone_function(cloner, *fn);
	}
	for skd_slice_each(SKDIRGlobal*, global, clone->globals) {
		*global = skd_ir_clone_global(cloner, *global);
	}
	skd_type_cloner_fini(&cloner->types);
}

static SKDUint32 skd_ir_extract_id(void* udata, SKDIRSymbolKind kind, SKDUint32 id) {
	SKDIRCloner* const cloner = (SKDIRCloner*)udata;
	SKDUint32 found = id;
	if (kind == SKD_IR_SYMBOL_FUNCTION) {
		skd_table_find_key(&cloner->function_ids, id, &found);
		return found;
	} else if (kind != SKD_IR_SYMBOL_GLOBAL || skd_table_find_key(&cloner->global_ids, id, &found)) {
		return found;
	}
	const SKDIRGlobal* const source = skd_slice_load(cloner->module->globals, id);
	found = (SKDUint32)skd_vec_length(cloner->globals);
	skd_vec_push(cloner->ctx, cloner->globals, skd_ir_clone_global(cloner, source));
	skd_table_insert(cloner->ctx, &cloner->global_ids, id, found);
	return found;
}

static SKDIRFunction* skd_ir_extract_declare(SKDIRCloner* cloner, const SKDIRFunction* source) {
	SKDIRFunction* const fn = SKD_ALLOC(cloner->ctx, cloner->allocator, SKDIRFunction, true);
	fn->symbol.type = skd_ir_clone_type(cloner, source->symbol.type);
	fn->symbol.linkage = SKD_IR_LINKAGE_IMPORT;
	fn->symbol.file = SKD_IR_FILE_NONE;
	fn->scope = source->scope;
	fn->stages = source->stages;
	skd_ir_clone_slice(cloner, fn->symbol.name, source->symbol.name);
	return fn;
}

static void skd_ir_extract_execute(SKDStack* stack, void* udata) {
	(void)stack;
	SKDIRCloner* const cloner = (SKDIRCloner*)udata;
	const SKDIRModule* const module = cloner->module;
	SKDIRModule* const piece = cloner->clone;
	SKDContext* const ctx = cloner->ctx;
	const SKDWords functions = cloner->functions;
	const SKDLength count = skd_slice_length(functions);
	cloner->function_ids = skd_acquire_scratch_table(ctx);
	cloner->global_ids = skd_acquire_scratch_table(ctx);
	cloner->globals = skd_acquire_scratch_vec(ctx, SKDIRGlobal*, 8);
	skd_ir_clone_begin(cloner);
	cloner->copy.remap = skd_agg(SKDIRRemap){ skd_ir_extract_id, cloner };
	skd_slice_new(ctx, &piece->functions, cloner->allocator, SKD_NULLPTR, count);
	for skd_slice_enumerate(i, functions) {
		skd_table_insert(ctx, &cloner->function_ids, skd_slice_load(functions, i), (SKDUint32)i);
	}
	for skd_slice_enumerate(i, functions) {
		const SKDUint32 function_id = skd_slice_load(functions, i);
		const SKDIRFunction* const source = skd_slice_load(module->functions, function_id);
		SKDIRFunction* const fn = i < cloner->n_bodies
			? skd_ir_clone_function(cloner, source)
			: skd_ir_extract_declare(cloner, source);
		fn->template_id = SKD_IR_TEMPLATE_NONE;
		skd_slice_store(piece->functions, i, fn);
	}
	skd_ir_clone_slice(cloner, piece->globals, skd_vec_slice(cloner->globals));
	skd_type_cloner_fini(&cloner->types);
	skd_release_scratch_vec(ctx, cloner->globals);
	skd_release_scratch_table(ctx, &cloner->global_ids);
	skd_release_scratch_table(ctx, &cloner->function_ids);
}

SKDStatus skd_ir_module_extract(SKDIRModule* piece, const SKDIRModule* module, SKDWords functions,
                                SKDLength n_bodies, SKDContext* ctx)
{
	SKDIRCloner cloner;
	skd_memory_fill(&cloner, 0, sizeof cloner);
	cloner.ctx = ctx;
	cloner.clone = piece;
	cloner.module = module;
	cloner.allocator = &piece->arena.allocator;
	cloner.functions = functions;
	cloner.n_bodies = n_bodies;
	skd_profile_begin(ctx, SKD_STRING("extract"));
	return skd_profile_end(ctx, skd_context_execute(ctx, skd_ir_extract_execute, &cloner));
}

SKDStatus skd_ir_module_clone(SKDIRModule* clone, const SKDIRModule* module, SKDContext* ctx) {
	SKDIRCloner cloner;
	skd_memory_fill(&cloner, 0, sizeof cloner);
	cloner.ctx = ctx;
	cloner.clone = clone;
	cloner.module = module;
	cloner.allocator = &clone->arena.allocator;
	skd_profile_begin(ctx, SKD_STRING("clone"));
	return skd_profile_end(ctx, skd_context_execute(ctx, skd_ir_clone_execute, &cloner));
}
