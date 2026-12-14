#include "skd_ir_instance.h"
#include "skd_context.h"
#include "skd_const.h"
#include "skd_type.h"

// Deepest nesting of instantiations, where a compile-time value needs a function defined while
// another is. Each level recurses through frames many times larger than those of other walks.
#define SKD_IR_INSTANCE_DEPTH (SKD_DEPTH / 16)

typedef struct SKDIRInstantiation SKDIRInstantiation;

#define SKD_IR_INSTANCE_KEY (1ull << 32)

#define SKD_IR_INSTANCE_FUNCTION_SCRATCH(o, V, H, M, S) \
	V(o, built_values, SKDIROperand, 64) V(o, pending_phis, const SKDIRInst*, 16) \
	M(o, substituted, 32) V(o, constants, SKDConst, 64) V(o, phi_jumped_arms, SKDUint8, 64)

#define SKD_IR_INSTANCE_SCRATCH(o, V, H, M, S) \
	SKD_IR_INSTANCE_FUNCTION_SCRATCH(o, V, H, M, S) V(o, runtime_steps, SKDIROperand, 16) \
	V(o, iv_values, SKDUint64, 8) V(o, key, SKDUint64, 16) \
	V(o, pending_instantiations, SKDUint32, 16) V(o, callers_to_clone_for, SKDUint32, 16) \
	V(o, dropped_args, SKDIRValue, 16) V(o, value_uses, SKDUint32, 64)

#define SKD_IR_INSTANCE_RESTORE(o, name, ...) instancer->name = (o)->name;

struct SKDIRInstantiation {
	SKDContext*   ctx;
	SKDIRModule*  module;
	SKDIRFeatures features;
	SKDEval*      evaluator;
};

#define skd_ir_instance_fail(instancer, at, ...) \
	(skd_report((instancer)->ctx, (instancer)->locate.fn((instancer)->locate.udata, (at)), \
		__VA_ARGS__), false)

static SKDUint64 skd_ir_clone_key_table_hash(SKDIRCloneKey key) {
	const SKDLength bytes = sizeof(SKDUint64) * skd_slice_length(key);
	return skd_hash_bytes(SKD_HASH_SEED, skd_slice_data(key), bytes);
}

static SKDBool skd_ir_clone_key_table_compare(const void* keys, SKDUint32 id, const void* key) {
	const SKDIRCloneKey have = ((const SKDIRCloneKey*)keys)[id];
	const SKDIRCloneKey* const want = (const SKDIRCloneKey*)key;
	const SKDLength bytes = sizeof(SKDUint64) * skd_slice_length(have);
	return skd_slice_length(have) == skd_slice_length(*want)
	    && skd_memory_compare(skd_slice_data(have), skd_slice_data(*want), bytes) == 0;
}

static void skd_ir_clone_push(SKDIRInstancer* instancer, SKDUint64 word) {
	skd_vec_push(instancer->ctx, instancer->key, word);
}

// Find what was made for the key from first to the end of the key, or record it as the key of the
// function at *function.
static SKDBool skd_ir_clone_find(SKDIRInstancer* instancer, SKDLength first, SKDUint32* function) {
	SKDContext* const ctx = instancer->ctx;
	const SKDIRCloneKey key = { instancer->key + first, skd_vec_length(instancer->key) - first };
	SKDIRCloneKey copy;
	SKDUint32 found = 0;
	if (skd_map_find(skd_ir_clone_key, &instancer->clones, key, &found)) {
		*function = instancer->clones.values[found];
		return true;
	}
	skd_slice_clone(ctx, &copy, instancer->allocator, key);
	skd_map_insert(ctx, skd_ir_clone_key, &instancer->clones, copy, *function);
	return false;
}

static SKDBool skd_ir_instance_find(SKDIRInstancer* instancer, SKDUint64 template_id,
                                    const SKDType* type, SKDUint32* id)
{
	const SKDLength first = skd_vec_length(instancer->key);
	skd_ir_clone_push(instancer, SKD_IR_INSTANCE_KEY | template_id);
	skd_ir_clone_push(instancer, (SKDAddress)type);
	const SKDBool existing = skd_ir_clone_find(instancer, first, id);
	skd_vec_resize(instancer->ctx, instancer->key, first);
	return existing;
}

static SKDBool skd_ir_instance_substitute(SKDIRInstancer* instancer, const SKDType* type,
                                          SKDLocation at, const SKDType** substituted)
{
	SKDUint32 id = 0;
	*substituted = type;
	if (!skd_type_is_generic(type)) {
		return true;
	} else if (skd_map_find(skd_pointer, &instancer->substituted, type, &id)) {
		*substituted = instancer->substituted.values[id];
		return true;
	}
	SKDTypeTable* const types = &instancer->module->types;
	skd_type_substitute(types, instancer->ctx, type, instancer->bindings, substituted);
	if (skd_type_depth(*substituted) > SKD_TYPE_DEPTH) {
		return skd_ir_instance_fail(instancer, at,
			"an instance nests this type more than {} levels deep", (SKDUint32)SKD_TYPE_DEPTH);
	} else if ((*substituted)->size > SKD_TYPE_SIZE_LIMIT) {
		const SKDDiagnostic error = instancer->locate.fn(instancer->locate.udata, at);
		SKDDiagnostic note = error;
		note.kind = SKD_DIAGNOSTIC_NOTE;
		skd_report(instancer->ctx, error, "an instance would make this type too large");
		skd_report(instancer->ctx, note, "types cannot be larger than {} GiB",
			(SKDUint32)(SKD_TYPE_SIZE_LIMIT >> 30));
		return false;
	}
	skd_map_insert(instancer->ctx, skd_pointer, &instancer->substituted, type, *substituted);
	return true;
}

static SKDBool skd_ir_instance_resolve(SKDIRInstancer* instancer, const SKDType* callee,
                                       SKDLocation at, SKDUint64* generic_id, SKDUint32* id,
                                       const SKDType** instance)
{
	SKDIRModule* const module = instancer->module;
	const SKDTypeFn* const fn_type = skd_type_as_fn(callee);
	const SKDString name = fn_type->name;
	const SKDType* const signature = fn_type->signature;
	const SKDArgs callee_args = skd_type_fn_args(fn_type);
	const SKDLength count = skd_slice_length(callee_args);
	const SKDArg* const args = skd_slice_data(callee_args);
	SKDLength cursor = SKD_TABLE_START;
	SKDUint32 found = 0;
	*generic_id = SKD_IR_TEMPLATE_NONE;
	if (skd_map_find(skd_pointer, &instancer->resolved_callees, callee, &found)) {
		const SKDIRResolved resolved = instancer->resolved_callees.values[found];
		*generic_id = *id = resolved.template_id;
		*instance = resolved.instance;
		return true;
	}
	const SKDBool whole = count == 0 && skd_type_has_consts(signature);
	SKDIRSymbolKind kind;
	SKDIRFunctions functions;
	if (count == 0 && !whole) {
		kind = SKD_IR_SYMBOL_FUNCTION;
		functions = module->functions;
	} else {
		kind = SKD_IR_SYMBOL_TEMPLATE;
		functions = module->templates;
	}
	while (skd_ir_find_symbol(module, instancer->ctx, name, kind, &cursor, id)) {
		const SKDIRFunction* const fn = skd_slice_load(functions, *id);
		const SKDType* const type = fn->symbol.type;
		const SKDType* plain = SKD_NULLPTR;
		if (whole) {
			const SKDTypeSig* const s = skd_type_as_sig(type);
			const SKDSigSpec spec = {
				s->result, skd_type_params(s), skd_agg(SKDArgs){ SKD_NULLPTR, 0 }, s->consts,
				s->implicits, s->contexts, skd_type_is_const_fn(s)
			};
			skd_type_make_sig(&module->types, instancer->ctx, &spec, &plain);
		}
		if (count == 0 && type == signature && !fn->instance) {
			return true;
		} else if (whole && plain == signature) {
			*generic_id = *id;
			*instance = type;
			return true;
		} else if (count == 0 || skd_slice_length(skd_type_generics(type)) != count) {
			continue;
		}
		skd_type_substitute(&module->types, instancer->ctx, type, args, instance);
		skd_type_intern_sig(&module->types, instancer->ctx, *instance, &plain);
		if (plain != signature) {
			continue;
		}
		const SKDIRResolved resolved = { *id, *instance };
		*generic_id = *id;
		skd_map_insert(instancer->ctx, skd_pointer, &instancer->resolved_callees, callee, resolved);
		return true;
	}
	return skd_ir_instance_fail(instancer, at, "there is no function '{}' to call", name);
}

static SKDIRFunction* skd_ir_instance_declare(SKDIRInstancer* instancer, const SKDIRFunction* from,
                                              const SKDType* signature)
{
	SKDIRBuilder* const builder = instancer->builder;
	SKDIRFunction* const fn = skd_ir_function_declare(builder, from->symbol.name, signature, false);
	skd_bitset_resize(instancer->ctx, &instancer->pending, skd_vec_length(builder->functions));
	fn->symbol.linkage = SKD_IR_LINKAGE_INTERNAL;
	fn->scope = from->scope;
	fn->stages = from->stages;
	fn->modes = from->modes;
	fn->symbol.file = from->symbol.file;
	fn->inlining = from->inlining;
	return fn;
}

static void skd_ir_instance_mark_pending(SKDIRInstancer* instancer, SKDUint32 id) {
	skd_bitset_mark(&instancer->pending, id);
	skd_vec_push(instancer->ctx, instancer->pending_instantiations, id);
}

static void skd_ir_instance_add_pending(SKDIRInstancer* instancer, SKDUint32 id) {
	const SKDIRFunction* const fn = instancer->builder->functions[id];
	const SKDIRFunction* const generic =
		skd_slice_load(instancer->module->templates, fn->template_id);
	if (skd_ir_body(fn) || !skd_ir_body(generic) || skd_bitset_test(&instancer->pending, id)) {
		return;
	}
	skd_ir_instance_mark_pending(instancer, id);
}

static SKDBool skd_ir_instance_request(SKDIRInstancer* instancer, SKDUint32 template_id,
                                       const SKDType* type, SKDLocation at, SKDUint32* id)
{
	const SKDIRFunction* const origin = skd_slice_load(instancer->module->templates, template_id);
	const SKDArgs generics = skd_type_generics(type);
	const SKDType* signature = SKD_NULLPTR;
	*id = (SKDUint32)skd_vec_length(instancer->builder->functions);
	if (skd_ir_instance_find(instancer, template_id, type, id)) {
		skd_ir_instance_add_pending(instancer, *id);
		return true;
	}
	instancer->n_cloned_values += skd_slice_length(origin->values);
	if (instancer->n_cloned_values > instancer->max_cloned_values) {
		return skd_ir_instance_fail(instancer, at,
			"generic functions are instantiated too many times here");
	}
	skd_type_intern_sig(&instancer->module->types, instancer->ctx, type, &signature);
	SKDIRFunction* const fn = skd_ir_instance_declare(instancer, origin, signature);
	fn->template_id = template_id;
	fn->instance = type;
	skd_ir_instance_add_pending(instancer, *id);
	for skd_slice_each(const SKDArg, arg, generics) {
		const SKDType* instance = SKD_NULLPTR;
		SKDUint64 generic_id = SKD_IR_TEMPLATE_NONE;
		SKDUint32 found = 0;
		const SKDType* const generic = arg->type;
		if (generic->kind != SKD_TYPE_KIND_FN) {
			continue;
		} else if (!skd_ir_instance_resolve(instancer, generic, at, &generic_id, &found, &instance)) {
			return false;
		}
		fn->stages &= generic_id != SKD_IR_TEMPLATE_NONE
			? skd_slice_load(instancer->module->templates, generic_id)->stages
			: instancer->builder->functions[found]->stages;
	}
	return true;
}

static SKDBool skd_ir_instance_build_blocks(SKDIRInstancer* instancer, const SKDIRFunction* source,
                                            const SKDIRBlock* block, SKDBool spliced);

static SKDBool skd_ir_instance_splice(SKDIRInstancer* instancer, const SKDIRFunction* source,
                                      const SKDIRBlock* block)
{
	SKDIRBuilder* const builder = instancer->builder;
	const SKDUint8 outer = skd_ir_builder_current(builder)->fast;
	if (block->fast != outer) {
		skd_ir_build_branch(builder, block->fast);
	}
	if (!skd_ir_instance_build_blocks(instancer, source, block, true)) {
		return false;
	} else if (!instancer->unreachable && skd_ir_builder_current(builder)->fast != outer) {
		skd_ir_build_branch(builder, outer);
	}
	return true;
}

// A jump other than a yield ends what can run in its chain of blocks. Arms that no longer reach the
// end of their if give their PHIs no value.
static SKDBool skd_ir_instance_nest(SKDIRInstancer* instancer, const SKDIRFunction* source,
                                    const SKDIRInst* inst, SKDIROperand condition)
{
	SKDIRBuilder* const builder = instancer->builder;
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDIRScope scope = (SKDIRScope)skd_ir_flags(inst);
	const SKDUint32 count = skd_ir_opcode_blocks(opcode);
	const SKDBool outer_breaks = instancer->loop_breaks;
	const SKDLength outer_unrolls = instancer->loop_unrolls;
	const SKDUint32 first = skd_ir_build_nested(builder, opcode, condition, scope);
	SKDBool yields = false;
	SKDUint8 jumped = 0;
	if (opcode == SKD_IR_LOOP) {
		instancer->loop_breaks = false;
		instancer->loop_unrolls = skd_vec_length(instancer->iv_values);
	}
	for (SKDUint32 i = 0; i < count; i++) {
		const SKDIRBlock* const from = skd_ir_block(source, inst, i);
		SKDIRBlock* const block = skd_ir_builder_block(builder, first + i);
		block->fast = from->fast;
		block->continues = from->continues;
		block->breaks = from->breaks;
		instancer->unreachable = false;
		skd_ir_block_begin(builder, first + i);
		if (!skd_ir_instance_build_blocks(instancer, source, from, false)) {
			return false;
		}
		skd_ir_block_end(builder);
		yields |= !instancer->unreachable;
		jumped |= (SKDUint8)((instancer->unreachable && skd_ir_block_yields(source, from)) << i);
	}
	instancer->jumped_arms = jumped;
	instancer->unreachable = !yields;
	if (opcode == SKD_IR_LOOP) {
		instancer->unreachable = !instancer->loop_breaks;
		instancer->loop_breaks = outer_breaks;
	}
	instancer->loop_unrolls = outer_unrolls;
	return true;
}

static SKDBool skd_ir_instance_operand(SKDIRInstancer* instancer, const SKDIRFunction* source,
                                       const SKDIRInst* inst, SKDLength i, SKDLocation at,
                                       SKDIROperand* out)
{
	const SKDIROperand operand = skd_ir_operand(inst, i);
	const SKDType* type = SKD_NULLPTR;
	*out = operand.literal ? operand : instancer->built_values[operand.word];
	if (!operand.literal || skd_ir_is_fixed(skd_ir_opcode(inst), i)) {
		return true;
	}
	const SKDIRLiteral literal = skd_ir_operand_literal(instancer->module, source, inst, i);
	if (!skd_ir_instance_substitute(instancer, literal.type, at, &type)) {
		return false;
	}
	const SKDUint64 imm = skd_type_is_generic(literal.type)
		? skd_const_instantiate(literal.imm, literal.type, type)
		: literal.imm;
	*out = skd_ir_build_literal(instancer->builder, type, imm);
	return true;
}

// Compile-time values of a template are worked out as it is cloned, and scalars become literals.
// Reference constants are read by evaluation and are not passed to calls or bound to parameters.
static SKDConst skd_ir_instance_eval_operand(const SKDIRInstancer* instancer,
                                             const SKDIRFunction* source, const SKDIRInst* inst,
                                             SKDLength id, SKDUint64* storage)
{
	const SKDIRModule* const module = instancer->module;
	const SKDType* const type = skd_ir_operand_type(module, source, inst, id);
	return type->kind == SKD_TYPE_KIND_REF
		? skd_agg(SKDConst){ type, { SKD_NULLPTR, 0 } }
		: skd_ir_eval_operand(module, source, instancer->constants, inst, id, storage);
}

// Whether 'inst' is decided by an operand marked in 'values'. The operands an instruction is
// decided by are given in the opcode table.
static SKDBool skd_ir_instance_decided_by(const SKDIRInst* inst, const SKDBitset* values) {
	const SKDUint32 decided = SKD_IR_OPCODES[skd_ir_opcode(inst)].decided;
	for (SKDLength i = 0; decided >> i != 0; i++) {
		if ((decided >> i & 1u) != 0 && !skd_ir_is_literal_at(inst, i)
		 && skd_bitset_test(values, skd_ir_index(inst, i)))
		{
			return true;
		}
	}
	return false;
}

static SKDBool skd_ir_instance_settled(void* udata, SKDIRInst* inst) {
	return !skd_ir_instance_decided_by(inst, ((const SKDIRSpread*)udata)->values);
}

static SKDBool skd_ir_instance_mark_loop(void* udata, SKDIRInst* inst) {
	SKDIRSpread* const spread = (SKDIRSpread*)udata;
	if (skd_ir_opcode(inst) != SKD_IR_LOOP_CONST) {
		return true;
	}
	const SKDIRBlock* const body = skd_ir_block(spread->flow.fn, inst, 0);
	if (!skd_ir_visit(spread->flow.fn, body, skd_ir_instance_settled, spread)) {
		skd_ir_spread_mark(spread, skd_ir_result(skd_slice_data(body->insts)->inst));
		skd_ir_flow_run(&spread->flow);
	}
	return true;
}

// Mark the values of a template that depend on a constant with no value yet. A loop.const is left
// whole when anything in its body is decided by a marked value, and then its iv is marked too.
// Loops are visited outside in, so the values a nested loop is decided by are marked before it.
static void skd_ir_instance_find_unknown(SKDIRInstancer* instancer, const SKDIRFunction* source) {
	SKDContext* const ctx = instancer->ctx;
	SKDIRModule* const module = instancer->module;
	const SKDLength n_values = skd_slice_length(source->values);
	SKDIRSpread spread;
	skd_bitset_init(ctx, &instancer->unknown, &instancer->scratch->allocator, n_values);
	if (!skd_ir_find_unset(module, source, ctx)) {
		return;
	}
	skd_ir_spread_init(&spread, module, source, &instancer->unknown, ctx);
	for skd_slice_enumerate(value, source->values) {
		const SKDIRInst* const def = skd_slice_addr(source->values, value)->def;
		if (def && skd_ir_opcode(def) == SKD_IR_GLOBAL
		 && skd_ir_global_is_unset(skd_slice_load(module->globals, skd_ir_index(def, 0))))
		{
			skd_ir_spread_mark(&spread, (SKDIRValue)value);
		}
	}
	skd_ir_flow_run(&spread.flow);
	skd_ir_visit(source, skd_ir_body(source), skd_ir_instance_mark_loop, &spread);
	skd_ir_flow_fini(&spread.flow);
}

// Whether a compile-time instruction is deferred until a constant has a value, as it is when it is
// decided by a value depending on that constant. The loop.const, iv.const, and latch.const of a
// loop are deferred together, as all three are decided by the iv.
static SKDBool skd_ir_instance_deferred(const SKDIRInstancer* instancer,
                                        const SKDIRFunction* source, const SKDIRInst* inst)
{
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDBitset* const unknown = &instancer->unknown;
	if (opcode == SKD_IR_LOOP_CONST) {
		const SKDIRInst* const iv = skd_slice_data(skd_ir_block(source, inst, 0)->insts)->inst;
		return skd_bitset_test(unknown, skd_ir_result(iv));
	} else if (opcode == SKD_IR_IV_CONST) {
		return skd_bitset_test(unknown, skd_ir_result(inst));
	} else if (opcode == SKD_IR_LATCH_CONST) {
		return skd_bitset_test(unknown, skd_ir_index(inst, 0));
	}
	return skd_ir_instance_decided_by(inst, unknown);
}

static SKDBool skd_ir_instance_fold(SKDIRInstancer* instancer, const SKDIRFunction* source,
                                    const SKDIRInst* inst)
{
	const SKDIRValue result = skd_ir_result(inst);
	const SKDType* const type = skd_ir_value_type(source, result);
	if (skd_type_underlying(type)->kind != SKD_TYPE_KIND_SCALAR) {
		return false;
	}
	const SKDConst constant = instancer->constants[result];
	instancer->built_values[result] = skd_ir_literal_of(type, *skd_slice_data(constant.values));
	return true;
}

// Faults on compile-time operands are errors, as in sema and in a 'const fn'.
static SKDBool skd_ir_instance_evaluate(SKDIRInstancer* instancer, const SKDIRFunction* source,
                                        const SKDIRInst* inst, SKDLocation at, SKDBool* folded)
{
	const SKDType* const type = skd_ir_value_type(source, skd_ir_result(inst));
	const SKDAllocator* const allocator = &instancer->scratch->allocator;
	SKDString reason;
	if (skd_ir_result_count(instancer->module, source, inst) != 1 || skd_type_is_generic(type)) {
		return true;
	}
	const SKDIREvalResult evaluated = skd_ir_eval_value(instancer->ctx, &instancer->eval,
		instancer->constants, inst, allocator, &reason);
	if (evaluated == SKD_IR_EVAL_UNDEFINED) {
		return skd_ir_instance_fail(instancer, at, "{}", reason);
	}
	*folded = evaluated == SKD_IR_EVAL_OK && skd_ir_instance_fold(instancer, source, inst);
	return true;
}

static SKDBool skd_ir_instance_define_undefined(SKDIRInstancer* instancer, SKDUint32 id,
                                                SKDLocation at);

static SKDBool skd_ir_instance_evaluate_call(SKDIRInstancer* instancer, const SKDIRFunction* source,
                                             const SKDIRInst* inst, SKDUint32 function,
                                             SKDLocation at, SKDBool* folded)
{
	SKDIRModule* const module = instancer->module;
	const SKDLength count = skd_slice_length(skd_ir_operands(inst));
	const SKDIRValue result = skd_ir_result(inst);
	const SKDType* const type = skd_ir_value_type(source, result);
	const SKDAllocator* const allocator = &instancer->scratch->allocator;
	SKDConst value;
	if (!skd_type_is_const_fn(skd_slice_load(module->functions, function)->symbol.type)
	 || skd_ir_result_count(module, source, inst) != 1 || skd_type_is_generic(type))
	{
		return true;
	}
	SKDConst* const args = SKD_ALLOC_ARRAY(instancer->ctx, allocator, SKDConst, count, false);
	SKDUint64* const literals = SKD_ALLOC_ARRAY(instancer->ctx, allocator, SKDUint64, count, false);
	for (SKDLength i = 1; i < count; i++) {
		args[i - 1] = skd_ir_instance_eval_operand(instancer, source, inst, i, &literals[i]);
		if (skd_slice_length(args[i - 1].values) == 0) {
			return true;
		}
	}
	skd_const_init(instancer->ctx, &value, allocator, type);
	SKDStatus status = skd_eval_call(instancer->evaluator, module, function, args, &value, at);
	while (status == SKD_STATUS_NOT_FOUND
	    && skd_ir_instance_define_undefined(instancer, instancer->evaluator->undefined_function, at))
	{
		status = skd_eval_call(instancer->evaluator, module, function, args, &value, at);
	}
	if (status != SKD_STATUS_OK) {
		return false;
	}
	instancer->constants[result] = value;
	*folded = skd_ir_instance_fold(instancer, source, inst);
	return true;
}

static void skd_ir_instance_note(SKDIRInstancer* instancer, const SKDIRFunction* source,
                                 const SKDIRInst* inst)
{
	const SKDIRValue result = skd_ir_result(inst);
	const SKDType* const type = skd_ir_value_type(source, result);
	const SKDIROperand built = instancer->built_values[result];
	SKDConst* const constant = &instancer->constants[result];
	if (!instancer->eval.function || skd_type_is_generic(type) || !built.literal
	 || skd_type_underlying(type)->kind != SKD_TYPE_KIND_SCALAR)
	{
		return;
	} else if (skd_slice_length(constant->values) == 0) {
		skd_const_init(instancer->ctx, constant, &instancer->scratch->allocator, type);
	}
	*skd_slice_data(constant->values) = skd_ir_literal_imm(type, built);
}

static void skd_ir_instance_constant(SKDIRInstancer* instancer, SKDIRValue arg, SKDLength generic) {
	const SKDArg bound = instancer->bindings[generic];
	const SKDUint64* const lanes = skd_slice_data(bound.value);
	SKDConst* const constant = &instancer->constants[arg];
	SKDLength leaf = 0;
	instancer->built_values[arg] = skd_ir_build_folded(instancer->builder, bound.type, lanes, &leaf);
	skd_const_init(instancer->ctx, constant, &instancer->scratch->allocator, bound.type);
	const SKDLength bytes = sizeof(SKDUint64) * skd_slice_length(constant->values);
	skd_memory_copy(skd_slice_data(constant->values), lanes, bytes);
}

// A function passed whole takes its 'const' parameters from the constant arguments of each call,
// which bind an instance of it and leave the call.
static SKDBool skd_ir_instance_fix(SKDIRInstancer* instancer, const SKDIRFunction* source,
                                   const SKDIRInst* inst, SKDLocation at, SKDIROperand* values,
                                   SKDUint32* dropped, const SKDType** type)
{
	SKDContext* const ctx = instancer->ctx;
	const SKDType* const whole = skd_type_sig(*type);
	const SKDTypes params = skd_type_params(whole);
	const SKDLength n_operands = skd_slice_length(skd_ir_operands(inst));
	SKDArg* const args = skd_alloca_array(instancer->stack, SKDArg, skd_slice_length(params));
	SKDUint64* const literals = skd_alloca_array(instancer->stack, SKDUint64, n_operands);
	SKDLength n_args = 0;
	SKDLength kept = 1;
	SKDLength next = 1;
	const SKDType* plain = SKD_NULLPTR;
	for skd_slice_enumerate(i, params) {
		if (skd_type_is_fn(skd_slice_load(params, i))) {
			continue;
		} else if (!skd_type_is_const_param_at(whole, i)) {
			values[kept++] = values[next++];
			continue;
		}
		const SKDConst constant =
			skd_ir_instance_eval_operand(instancer, source, inst, next, &literals[next]);
		const SKDLength n_lanes = skd_slice_length(constant.values);
		if (n_lanes == 0) {
			return skd_ir_instance_fail(instancer, at,
				"the 'const' argument of this call cannot be evaluated");
		}
		args[n_args++] = skd_arg_value(constant.type, skd_slice_data(constant.values), n_lanes);
		next++;
	}
	*dropped = (SKDUint32)(next - kept);
	skd_type_intern_sig(&instancer->module->types, ctx, whole, &plain);
	skd_type_intern_fn(&instancer->module->types, ctx, plain,
		skd_type_as_fn(*type)->name, skd_agg(SKDArgs){ args, n_args }, type);
	return true;
}

static SKDBool skd_ir_instance_build(SKDIRInstancer* instancer, const SKDIRFunction* source,
                                     SKDIRSlot slot)
{
	const SKDIRInst* const inst = slot.inst;
	SKDIRBuilder* const builder = instancer->builder;
	SKDIRModule* const module = instancer->module;
	const SKDIRValues operands = skd_ir_operands(inst);
	const SKDIRValue result = skd_ir_result(inst);
	const SKDUint32 results = skd_ir_result_count(module, source, inst);
	const SKDLocation at = slot.location;
	SKDUint32 opcode = skd_ir_opcode(inst);
	// Since building recurses into the blocks of 'slot', its operands and results are on the stack
	// of the execute.
	SKDIROperand* const values =
		skd_alloca_array(instancer->stack, SKDIROperand, skd_slice_length(operands));
	const SKDType** const types = skd_alloca_array(instancer->stack, const SKDType*, results);
	const SKDType* type = SKD_NULLPTR;
	SKDIROperand* const first = &instancer->built_values[result];
	const SKDBool evaluates = instancer->eval.function == source;
	SKDUint32 skip = 0;
	SKDUint32 dropped = 0;
	SKDBool folded = false;
	skd_ir_builder_locate(builder, at);
	if (evaluates && opcode != SKD_IR_CALL && opcode != SKD_IR_CALL_CONST
	 && !skd_ir_instance_evaluate(instancer, source, inst, at, &folded))
	{
		return false;
	} else if (folded) {
		return true;
	}
	for skd_slice_enumerate(i, operands) {
		if (!skd_ir_instance_operand(instancer, source, inst, i, at, &values[i])) {
			return false;
		}
	}
	for (SKDUint32 i = 0; i < results; i++) {
		const SKDType* const from = skd_ir_value_type(source, result + i);
		if (!skd_ir_instance_substitute(instancer, from, at, &types[i])) {
			return false;
		}
	}
	if (skd_ir_names_type(opcode)) {
		const SKDType* const named = skd_slice_load(module->named, *skd_slice_data(operands));
		if (!skd_ir_instance_substitute(instancer, named, at, &type)) {
			return false;
		}
		const SKDUint32 count = (SKDUint32)skd_slice_length(operands) - 1;
		*first = opcode == SKD_IR_CONVERT
			? skd_ir_build_convert(builder, values[1], type, types[0])
			: skd_ir_build_typed(builder, (SKDIROpcode)opcode, types[0], type, values + 1, count);
		return true;
	} else if (opcode == SKD_IR_IV_CONST && !skd_ir_instance_deferred(instancer, source, inst)) {
		*first = skd_ir_build_literal(builder, types[0], skd_vec_last(instancer->iv_values));
		return true;
	} else if (skd_ir_opcode_blocks((SKDIROpcode)opcode) != 0) {
		return skd_ir_instance_nest(instancer, source, inst, values[0]);
	} else if (opcode == SKD_IR_CALL_CONST) {
		const SKDIRCallee callee = skd_slice_load(source->callees, *skd_slice_data(operands));
		SKDUint64 generic_id = callee.template_id;
		opcode = SKD_IR_CALL;
		if (!skd_ir_instance_substitute(instancer, callee.type, at, &type)) {
			return false;
		} else if (generic_id == SKD_IR_TEMPLATE_NONE
		        && skd_type_has_consts(skd_type_sig(type))
		        && !skd_ir_instance_fix(instancer, source, inst, at, values, &dropped, &type))
		{
			return false;
		} else if (generic_id == SKD_IR_TEMPLATE_NONE
		        && !skd_ir_instance_resolve(instancer, type, at, &generic_id, &values[0].word, &type))
		{
			return false;
		}
		const SKDUint8 intrinsic = generic_id != SKD_IR_TEMPLATE_NONE
			? skd_slice_load(module->templates, generic_id)->intrinsic
			: (SKDUint8)SKD_IR_INTRINSIC_NONE;
		if (intrinsic != SKD_IR_INTRINSIC_NONE) {
			const SKDType* const generic = skd_slice_data(skd_type_generics(type))->type;
			const SKDUint64 value = skd_ir_intrinsic_value((SKDIRIntrinsic)intrinsic, generic);
			*first = skd_ir_build_u32(builder, (SKDUint32)value);
			return true;
		} else if (generic_id != SKD_IR_TEMPLATE_NONE
		        && !skd_ir_instance_request(instancer, generic_id, type, at, &values[0].word))
		{
			return false;
		}
	} else if (opcode == SKD_IR_PICK_CONST) {
		const SKDType* const from = skd_ir_operand_type(module, source, inst, 1);
		if (!skd_ir_instance_substitute(instancer, from, at, &type)) {
			return false;
		}
		const SKDScalarKind kind = skd_type_scalar_of(type).kind;
		const SKDUint32 arity = (SKDUint32)skd_slice_length(operands) - 1;
		opcode = skd_ir_pick(*skd_slice_data(operands), kind, arity);
		skip = !skd_ir_names_type(opcode);
		if (!skip && !skd_ir_name_type(module, instancer->ctx, type, &values[0].word)) {
			return false;
		}
	}
	if (evaluates && opcode == SKD_IR_CALL && dropped == 0
	 && !skd_ir_instance_evaluate_call(instancer, source, inst, values[0].word, at, &folded))
	{
		return false;
	} else if (folded) {
		return true;
	}
	const SKDUint32 count = (SKDUint32)skd_slice_length(operands) - skip - dropped;
	const SKDIROpcode op = (SKDIROpcode)opcode;
	const SKDBool copied = (opcode == SKD_IR_BREAK || opcode == SKD_IR_CONTINUE)
	                    && skd_vec_length(instancer->iv_values) > instancer->loop_unrolls;
	if (copied) {
		skd_ir_build_terminator(builder, op, SKD_NULLPTR, 0);
	} else if (results == 1 && opcode != SKD_IR_CALL) {
		*first = skd_ir_build_value(builder, op, types[0], values + skip, count);
	} else {
		const SKDIRInst* const built = skd_ir_build(builder, op, values + skip, count, types, results);
		*first = skd_ir_value(skd_ir_result(built));
	}
	for (SKDUint32 i = 1; i < results; i++) {
		first[i] = skd_ir_value(first->word + i);
	}
	if (opcode == SKD_IR_PHI) {
		skd_vec_push(instancer->ctx, instancer->pending_phis, inst);
	}
	instancer->unreachable = opcode == SKD_IR_BREAK || opcode == SKD_IR_CONTINUE
	                      || opcode == SKD_IR_RETURN || opcode == SKD_IR_KILL;
	instancer->loop_breaks |= opcode == SKD_IR_BREAK;
	return true;
}

// Only the arm an instance takes is cloned, in place of the if.const and the PHIs after it. Its
// blocks keep their fast-math flags.
static SKDBool skd_ir_instance_fold_if(SKDIRInstancer* instancer, const SKDIRFunction* source,
                                       const SKDIRSlot* slot, SKDLength phis)
{
	const SKDIRInst* const inst = slot->inst;
	SKDUint64 literal;
	const SKDConst test = skd_ir_instance_eval_operand(instancer, source, inst, 0, &literal);
	if (skd_slice_length(test.values) == 0) {
		return skd_ir_instance_fail(instancer, slot->location,
			"the condition of this constant if cannot be evaluated");
	}
	const SKDLength pick = *skd_slice_data(test.values) == 0;
	if (!skd_ir_instance_splice(instancer, source, skd_ir_block(source, inst, pick))) {
		return false;
	}
	for (SKDLength i = 1; i <= phis; i++) {
		const SKDIRInst* const phi = slot[i].inst;
		const SKDIRValue result = skd_ir_result(phi);
		SKDUint64* const storage =
			SKD_ALLOC(instancer->ctx, &instancer->scratch->allocator, SKDUint64, true);
		const SKDConst constant = skd_ir_instance_eval_operand(instancer, source, phi, pick, storage);
		if (skd_slice_length(constant.values) != 0) {
			instancer->constants[result] = constant;
		}
		SKDIROperand* const built = &instancer->built_values[result];
		if (!skd_ir_instance_operand(instancer, source, phi, pick, slot[i].location, built)) {
			return false;
		}
	}
	return true;
}

static SKDBool skd_ir_instance_latch(SKDIRInstancer* instancer, const SKDIRFunction* source,
                                     const SKDIRSlot* slot)
{
	SKDUint64 literal;
	const SKDConst next = skd_ir_instance_eval_operand(instancer, source, slot->inst, 1, &literal);
	if (skd_slice_length(next.values) == 0) {
		return skd_ir_instance_fail(instancer, slot->location,
			"the step of this constant for loop cannot be evaluated");
	}
	instancer->latch_value = *skd_slice_data(next.values);
	instancer->latched = true;
	return true;
}

static void skd_ir_instance_patch_phi(SKDIRInstancer* instancer, const SKDIRInst* phi) {
	const SKDIRValue result = skd_ir_result(phi);
	const SKDIRValues from = skd_ir_operands(phi);
	const SKDIRValue built = instancer->built_values[result].word;
	SKDIRInst* const to = skd_ir_builder_def(instancer->builder, built);
	const SKDUint8 jumped = instancer->phi_jumped_arms[result];
	for skd_slice_enumerate(j, from) {
		if (j < 8 && (jumped >> j & 1)) {
			skd_ir_store_operand(to, j, SKD_IR_NONE);
		} else if (!skd_ir_is_literal_at(phi, j)) {
			skd_ir_store_operand(to, j, instancer->built_values[skd_slice_load(from, j)]);
		}
	}
}

static SKDBool skd_ir_instance_unroll(SKDIRInstancer* instancer, const SKDIRFunction* source,
                                      const SKDIRSlot* slot)
{
	SKDContext* const ctx = instancer->ctx;
	const SKDIRBlock* const body = skd_ir_block(source, slot->inst, 0);
	const SKDIRInst* const iv = skd_slice_data(body->insts)->inst;
	const SKDUint64 outer_value = instancer->latch_value;
	const SKDBool outer_latched = instancer->latched;
	SKDUint64 literal;
	const SKDConst start = skd_ir_instance_eval_operand(instancer, source, iv, 0, &literal);
	if (skd_slice_length(start.values) == 0) {
		return skd_ir_instance_fail(instancer, slot->location,
			"the start of this constant for loop cannot be evaluated");
	}
	instancer->latch_value = *skd_slice_data(start.values);
	do {
		instancer->n_cloned_values += skd_slice_length(source->values);
		if (instancer->n_cloned_values > instancer->max_cloned_values) {
			return skd_ir_instance_fail(instancer, slot->location,
				"this constant for loop runs too many times");
		}
		instancer->latched = false;
		skd_vec_push(ctx, instancer->iv_values, instancer->latch_value);
		const SKDLength phis = skd_vec_length(instancer->pending_phis);
		const SKDBool spliced = skd_ir_instance_splice(instancer, source, body);
		skd_vec_resize(ctx, instancer->iv_values, skd_vec_length(instancer->iv_values) - 1);
		if (!spliced) {
			return false;
		}
		for (SKDLength n = skd_vec_length(instancer->pending_phis), i = phis; i < n; i++) {
			skd_ir_instance_patch_phi(instancer, instancer->pending_phis[i]);
		}
		skd_vec_resize(ctx, instancer->pending_phis, phis);
	} while (instancer->latched);
	instancer->latch_value = outer_value;
	instancer->latched = outer_latched;
	return true;
}

static SKDBool skd_ir_instance_build_blocks(SKDIRInstancer* instancer, const SKDIRFunction* source,
                                            const SKDIRBlock* block, SKDBool spliced)
{
	SKDIRBuilder* const builder = instancer->builder;
	for (; block && !instancer->unreachable; block = skd_ir_next(source, block)) {
		const SKDIRSlot* const list = skd_slice_data(block->insts);
		instancer->eval.fast = skd_ir_block_fast(block);
		for (SKDLength n = skd_slice_length(block->insts), i = 0; i < n; i++) {
			if (instancer->unreachable) {
				break;
			}
			const SKDIROpcode opcode = skd_ir_opcode(list[i].inst);
			const SKDBool deferred = skd_ir_instance_deferred(instancer, source, list[i].inst);
			const SKDBool folded = SKD_IR_OPCODES[opcode].phase == SKD_IR_PHASE_CONST && !deferred;
			const SKDLength phis = skd_ir_is_if(opcode) ? skd_ir_count_phis(block, i + 1) : 0;
			if (deferred && skd_slice_length(skd_type_generics(source->symbol.type)) != 0) {
				return skd_ir_instance_fail(instancer, list[i].location,
					"a constant if or for in a generic function cannot depend on a feature yet");
			} else if (opcode == SKD_IR_BR) {
				skd_ir_build_branch(builder, skd_ir_next(source, block)->fast);
			} else if (opcode == SKD_IR_IF_CONST && folded) {
				if (!skd_ir_instance_fold_if(instancer, source, list + i, phis)) {
					return false;
				}
				i += phis;
			} else if (opcode == SKD_IR_LOOP_CONST && folded) {
				if (!skd_ir_instance_unroll(instancer, source, list + i)) {
					return false;
				}
			} else if (opcode == SKD_IR_LATCH_CONST && folded) {
				if (!skd_ir_instance_latch(instancer, source, list + i)) {
					return false;
				}
			} else if (opcode != SKD_IR_YIELD || !spliced) {
				if (!skd_ir_instance_build(instancer, source, list[i])) {
					return false;
				}
				skd_ir_instance_note(instancer, source, list[i].inst);
			}
			if (!skd_ir_is_if(opcode) || folded) {
				continue;
			}
			for (SKDLength k = 1; k <= phis; k++) {
				instancer->phi_jumped_arms[skd_ir_result(list[i + k].inst)] = instancer->jumped_arms;
			}
		}
	}
	return true;
}

static void skd_ir_instance_begin(SKDIRInstancer* instancer, SKDIRFunction* fn,
                                  const SKDIRFunction* source)
{
	SKDContext* const ctx = instancer->ctx;
	SKDIRBuilder* const builder = instancer->builder;
	const SKDLength n_values = skd_slice_length(source->values);
	skd_vec_resize(ctx, instancer->built_values, n_values);
	skd_vec_resize(ctx, instancer->constants, n_values);
	skd_vec_resize(ctx, instancer->phi_jumped_arms, n_values);
	skd_memory_fill(instancer->built_values, 0, sizeof *instancer->built_values * n_values);
	skd_memory_fill(instancer->constants, 0, sizeof *instancer->constants * n_values);
	skd_memory_fill(instancer->phi_jumped_arms, 0, n_values);
	skd_vec_clear(instancer->pending_phis);
	skd_map_clear(&instancer->substituted);
	skd_arena_reset(instancer->scratch);
	skd_ir_instance_find_unknown(instancer, source);
	instancer->eval.function = SKD_NULLPTR;
	instancer->unreachable = instancer->loop_breaks = false;
	instancer->loop_unrolls = 0;
	skd_ir_function_resume(builder, fn);
	skd_ir_builder_block(builder, 0)->fast = skd_ir_body(source)->fast;
}

// PHIs in a loop read values defined further down the body. Those are put in once the body is done.
static SKDBool skd_ir_instance_end(SKDIRInstancer* instancer, const SKDIRFunction* source) {
	if (!skd_ir_instance_build_blocks(instancer, source, skd_ir_body(source), false)) {
		return false;
	}
	for skd_vec_each(const SKDIRInst* const, phi, instancer->pending_phis) {
		skd_ir_instance_patch_phi(instancer, *phi);
	}
	skd_ir_function_end(instancer->builder);
	return true;
}

// The root of a shared argument is a global and the steps from it, a handle value with layers
// taken, or a texture joined with a sampler. Constant steps go in the key. Run-time steps and
// handle values are passed to the clone.
static SKDBool skd_ir_clone_shared(const SKDType* type) {
	return skd_type_is_shared(type) || skd_type_has_handles(type);
}

static SKDBool skd_ir_clone_heaped(const SKDIRModule* module, const SKDIRFunction* fn,
                                   SKDIRValue value)
{
	static const SKDIROpcode STEPS[] = { SKD_IR_LOAD, SKD_IR_ACCESS, SKD_IR_EXTRACT, SKD_IR_LAYER };
	const SKDIRValue traced = skd_ir_trace(fn, value, STEPS, SKD_COUNTOF(STEPS));
	const SKDIRInst* const root = skd_ir_value_def(fn, traced);
	if (!root || skd_ir_opcode(root) != SKD_IR_GLOBAL) {
		return false;
	}
	return skd_slice_load(module->globals, skd_ir_index(root, 0))->binding.kind == SKD_IR_BIND_HEAP;
}

static SKDBool skd_ir_clone_trace(SKDIRInstancer* instancer, const SKDIRFunction* fn,
                                  SKDIRValue value, SKDBool* rooted)
{
	SKDContext* const ctx = instancer->ctx;
	const SKDIRValueInfo info = skd_slice_load(fn->values, value);
	const SKDUint32 opcode = info.def ? skd_ir_opcode(info.def) : SKD_IR_NOP;
	const SKDBool global = opcode == SKD_IR_GLOBAL;
	if (opcode == SKD_IR_NURI && !skd_ir_is_literal_at(info.def, 0)) {
		return skd_ir_clone_trace(instancer, fn, skd_ir_index(info.def, 0), rooted);
	}
	const SKDBool loaded = (opcode == SKD_IR_LOAD || opcode == SKD_IR_EXTRACT)
	                    && skd_ir_clone_heaped(instancer->module, fn, value);
	const SKDBool step = opcode == SKD_IR_ACCESS || opcode == SKD_IR_LAYER || opcode == SKD_IR_TEXEL
	                  || (loaded && opcode == SKD_IR_EXTRACT);
	const SKDBool sampled = opcode == SKD_IR_SAMPLED;
	const SKDBool keyed = global || step || sampled || loaded;
	skd_ir_clone_push(instancer, keyed ? opcode : (SKDUint32)SKD_IR_NOP);
	skd_ir_clone_push(instancer, (SKDAddress)info.type);
	*rooted |= global || sampled || opcode == SKD_IR_LAYER;
	if (global) {
		skd_ir_clone_push(instancer, skd_ir_index(info.def, 0));
		return true;
	} else if (loaded && opcode == SKD_IR_LOAD) {
		return skd_ir_clone_trace(instancer, fn, skd_ir_index(info.def, 0), rooted);
	} else if (sampled) {
		return skd_ir_clone_trace(instancer, fn, skd_ir_index(info.def, 0), rooted)
		    && skd_ir_clone_trace(instancer, fn, skd_ir_index(info.def, 1), rooted);
	} else if (!step) {
		skd_vec_push(ctx, instancer->runtime_steps, skd_ir_value(value));
		return info.type->kind != SKD_TYPE_KIND_REF;
	}
	const SKDLength n_operands = skd_slice_length(skd_ir_operands(info.def));
	skd_ir_clone_push(instancer, n_operands);
	for (SKDLength i = 1; i < n_operands; i++) {
		const SKDIROperand subscript = skd_ir_operand(info.def, i);
		const SKDUint64 word = subscript.literal
			? subscript.word
			: (SKDAddress)skd_ir_value_type(fn, subscript.word);
		skd_ir_clone_push(instancer, subscript.literal);
		skd_ir_clone_push(instancer, word);
		if (!subscript.literal) {
			skd_vec_push(ctx, instancer->runtime_steps, subscript);
		}
	}
	return skd_ir_clone_trace(instancer, fn, skd_ir_index(info.def, 0), rooted);
}

static SKDIROperand skd_ir_clone_root(SKDIRInstancer* instancer, SKDLength* at, SKDIRValue* step) {
	const SKDUint64* const keys = instancer->key;
	const SKDUint32 opcode = (SKDUint32)keys[(*at)++];
	const SKDType* const type = (const SKDType*)(SKDAddress)keys[(*at)++];
	SKDIROperand operands[3];
	if (opcode == SKD_IR_NOP) {
		return skd_ir_value((*step)++);
	} else if (opcode == SKD_IR_GLOBAL) {
		operands[0] = skd_ir_literal((SKDUint32)keys[(*at)++]);
		return skd_ir_build_value(instancer->builder, (SKDIROpcode)opcode, type, operands, 1);
	} else if (opcode == SKD_IR_SAMPLED || opcode == SKD_IR_LOAD) {
		const SKDUint32 count = opcode == SKD_IR_SAMPLED ? 2 : 1;
		for (SKDUint32 i = 0; i < count; i++) {
			operands[i] = skd_ir_clone_root(instancer, at, step);
		}
		return skd_ir_build_value(instancer->builder, (SKDIROpcode)opcode, type, operands, count);
	}
	const SKDUint32 n_operands = (SKDUint32)keys[(*at)++];
	for (SKDUint32 i = 1; i < n_operands; i++) {
		const SKDBool literal = keys[*at] != 0;
		operands[i] = literal ? skd_ir_literal((SKDUint32)keys[*at + 1]) : skd_ir_value((*step)++);
		*at += 2;
	}
	operands[0] = skd_ir_clone_root(instancer, at, step);
	return skd_ir_build_value(instancer->builder, (SKDIROpcode)opcode, type, operands, n_operands);
}

// Calls passing shared arguments with a root call a clone of the callee for those roots instead.
static SKDBool skd_ir_clone_call(SKDIRInstancer* instancer, SKDIRFunction* fn, SKDIRSlot* slot) {
	SKDContext* const ctx = instancer->ctx;
	const SKDIRInst* const inst = slot->inst;
	const SKDUint32 callee_id = skd_ir_index(inst, 0);
	const SKDIRFunction* const callee = instancer->builder->functions[callee_id];
	const SKDTypes params = skd_type_params(callee->symbol.type);
	const SKDIRValues operands = skd_ir_operands(inst);
	const SKDLength first = skd_vec_length(instancer->key);
	const SKDType* signature = SKD_NULLPTR;
	SKDArray(SKDIROperand, SKD_IR_LIMIT) args;
	SKDArray(const SKDType*, SKD_IR_LIMIT) types;
	if (!skd_ir_body(callee)) {
		return true;
	}
	skd_array_init(args);
	skd_array_init(types);
	skd_array_push(args, SKD_IR_NONE);
	skd_array_push(types, SKD_NULLPTR);
	skd_vec_clear(instancer->runtime_steps);
	skd_ir_clone_push(instancer, callee_id);
	for skd_slice_enumerate(i, params) {
		const SKDLength at = skd_vec_length(instancer->key);
		const SKDLength steps = skd_vec_length(instancer->runtime_steps);
		const SKDBool shared = skd_ir_clone_shared(skd_slice_load(params, i));
		SKDBool root = false;
		const SKDIRValue arg = skd_slice_load(operands, i + 1);
		if (shared && skd_ir_clone_trace(instancer, fn, arg, &root) && root) {
			skd_vec_push(ctx, instancer->dropped_args, arg);
			continue;
		}
		skd_vec_resize(ctx, instancer->key, at);
		skd_vec_resize(ctx, instancer->runtime_steps, steps);
		if (shared) {
			skd_ir_clone_push(instancer, SKD_IR_NOP);
		}
		skd_array_push(types, skd_slice_load(params, i));
		skd_array_push(args, skd_ir_operand(inst, i + 1));
	}
	const SKDLength n_args = skd_array_length(args) - 1;
	if (n_args == skd_slice_length(params)) {
		skd_vec_resize(ctx, instancer->key, first);
		return true;
	} else if (skd_array_length(args) + skd_vec_length(instancer->runtime_steps) > SKD_IR_LIMIT) {
		return skd_ir_instance_fail(instancer, slot->location,
			"this call passes too many run-time indices into memory");
	}
	for skd_vec_each(const SKDIROperand, step, instancer->runtime_steps) {
		skd_array_push(types, skd_ir_value_type(fn, step->word));
		skd_array_push(args, *step);
	}
	const SKDLength count = skd_array_length(args);
	const SKDIROperand* const passed = skd_array_begin(args);
	const SKDLength n_functions = skd_vec_length(instancer->builder->functions);
	skd_array_store(args, 0, skd_ir_literal((SKDUint32)n_functions));
	if (skd_ir_clone_find(instancer, first, &skd_array_addr(args, 0)->word)) {
		skd_vec_resize(ctx, instancer->key, first);
		skd_ir_rebuild(instancer->module, ctx, fn, slot, SKD_IR_CALL, passed, count);
		return true;
	}
	instancer->n_cloned_values += skd_slice_length(callee->values);
	if (instancer->n_cloned_values > instancer->max_cloned_values) {
		return skd_ir_instance_fail(instancer, slot->location,
			"functions are cloned too many times here for the globals their arguments refer to");
	}
	const SKDSigSpec spec = {
		skd_type_result(callee->symbol.type),
		skd_agg(SKDTypes){ skd_array_begin(types) + 1, count - 1 },
		skd_agg(SKDArgs){ SKD_NULLPTR, 0 }, 0, 0, 0, false
	};
	skd_type_make_sig(&instancer->module->types, ctx, &spec, &signature);
	SKDIRFunction* const clone = skd_ir_instance_declare(instancer, callee, signature);
	// Shared parameters with a root are dropped and rebuilt from it before the body.
	SKDLength at = first + 1;
	SKDIRValue next = 1;
	SKDIRValue step = n_args + 1;
	skd_ir_instance_begin(instancer, clone, callee);
	skd_ir_builder_locate(instancer->builder, SKD_LOCATION_NONE);
	for skd_slice_enumerate(i, params) {
		SKDIROperand* const arg = &instancer->built_values[skd_slice_load(callee->args, i)];
		const SKDBool shared = skd_ir_clone_shared(skd_slice_load(params, i));
		const SKDBool root = shared && instancer->key[at] != SKD_IR_NOP;
		at += shared && !root;
		*arg = root ? skd_ir_clone_root(instancer, &at, &step) : skd_ir_value(next++);
	}
	skd_vec_resize(ctx, instancer->key, first);
	if (!skd_ir_instance_end(instancer, callee)) {
		return false;
	}
	skd_vec_push(ctx, instancer->callers_to_clone_for, (SKDUint32)n_functions);
	skd_ir_rebuild(instancer->module, ctx, fn, slot, SKD_IR_CALL, passed, count);
	return true;
}

static SKDBool skd_ir_instance_resolve_calls(SKDIRInstancer* instancer, SKDIRFunction* fn) {
	for skd_slice_each(SKDIRBlock* const, block, fn->blocks) {
		for skd_slice_each(const SKDIRSlot, slot, (*block)->insts) {
			SKDIRInst* const inst = slot->inst;
			SKDUint32* const operand = skd_slice_data(skd_ir_operands(inst));
			if (skd_ir_opcode(inst) != SKD_IR_CALL_CONST) {
				continue;
			}
			const SKDIRCallee callee = skd_slice_load(fn->callees, *operand);
			const SKDLocation at = slot->location;
			inst->word = (inst->word & ~SKD_IR_OPCODE_MASK) | SKD_IR_CALL;
			if (!skd_ir_instance_request(instancer, callee.template_id, callee.type, at, operand)) {
				return false;
			}
		}
	}
	fn->callees = skd_agg(SKDIRCallees){ skd_slice_data(fn->callees), 0 };
	skd_ir_edited(instancer->module, fn);
	return true;
}

static void skd_ir_instance_index_function(SKDIRInstancer* instancer, SKDUint32 id) {
	const SKDIRFunction* const fn = skd_slice_load(instancer->module->functions, id);
	SKDUint32 found = id;
	instancer->n_values += skd_slice_length(fn->values);
	if (fn->instance) {
		skd_ir_instance_find(instancer, fn->template_id, fn->instance, &found);
		skd_ir_instance_add_pending(instancer, id);
	}
}

static void skd_ir_instance_index_added(SKDIRInstancer* instancer) {
	const SKDLength n_templates = skd_slice_length(instancer->module->templates);
	const SKDLength n_functions = skd_slice_length(instancer->module->functions);
	for (SKDLength i = instancer->n_templates; i < n_templates; i++) {
		const SKDIRFunction* const generic = skd_slice_load(instancer->module->templates, i);
		instancer->n_values += skd_slice_length(generic->values);
	}
	for (SKDLength i = instancer->n_functions; i < n_functions; i++) {
		skd_ir_instance_index_function(instancer, (SKDUint32)i);
	}
	instancer->n_templates = n_templates;
	instancer->n_functions = n_functions;
	instancer->max_cloned_values = instancer->n_values * SKD_IR_INSTANCE_GROWTH
	                             + SKD_IR_INSTANCE_BASE;
}

static SKDBool skd_ir_instance_define(SKDIRInstancer* instancer, SKDUint32 id) {
	SKDIRFunction* const fn = instancer->builder->functions[id];
	const SKDIRFunction* source = fn;
	SKDLength generic = 0;
	SKDIRValue next = 1;
	instancer->bindings = SKD_NULLPTR;
	if (fn->instance) {
		source = skd_slice_load(instancer->module->templates, fn->template_id);
		instancer->bindings = skd_slice_data(skd_type_generics(fn->instance));
	}
	const SKDArgs generics = skd_type_generics(source->symbol.type);
	const SKDLength count = skd_slice_length(generics);
	skd_bitset_clear(&instancer->pending, id);
	skd_ir_instance_begin(instancer, fn, source);
	instancer->eval.function = source;
	for skd_slice_each(const SKDIRValue, arg, source->args) {
		while (generic < count && !skd_arg_is_constant(skd_slice_load(generics, generic))) {
			generic++;
		}
		if (generic < count) {
			skd_ir_instance_constant(instancer, *arg, generic++);
		} else {
			instancer->built_values[*arg] = skd_ir_value(next++);
		}
	}
	return skd_ir_instance_end(instancer, source)
	    && (!source->untrusted || skd_ir_verify_function(&instancer->verifier, fn) == SKD_STATUS_OK);
}

static SKDBool skd_ir_instance_define_undefined(SKDIRInstancer* instancer, SKDUint32 id,
                                                SKDLocation at)
{
	SKDContext* const ctx = instancer->ctx;
	if (instancer->instantiation_depth == SKD_IR_INSTANCE_DEPTH) {
		return skd_ir_instance_fail(instancer, at, "instantiations nest more than {} levels deep",
			(SKDUint32)SKD_IR_INSTANCE_DEPTH);
	}
	const SKDIRInstancer outer = *instancer;
	SKDIRInsertion insertion;
	skd_ir_builder_backup_insertion(instancer->builder, &insertion);
	skd_acquire_scratch_members(SKD_IR_INSTANCE_FUNCTION_SCRATCH, instancer)
	instancer->scratch = skd_acquire_scratch(ctx);
	instancer->instantiation_depth++;
	const SKDBool defined = skd_ir_instance_define(instancer, id);
	instancer->instantiation_depth--;
	skd_release_scratch(ctx, instancer->scratch);
	skd_release_scratch_members(SKD_IR_INSTANCE_FUNCTION_SCRATCH, instancer)
	skd_ir_builder_restore_insertion(instancer->builder, &insertion);
	SKD_IR_INSTANCE_FUNCTION_SCRATCH(&outer, SKD_IR_INSTANCE_RESTORE, SKD_IR_INSTANCE_RESTORE,
		SKD_IR_INSTANCE_RESTORE, SKD_IR_INSTANCE_RESTORE)
	instancer->scratch = outer.scratch;
	instancer->unknown = outer.unknown;
	instancer->eval = outer.eval;
	instancer->bindings = outer.bindings;
	instancer->unreachable = outer.unreachable;
	instancer->loop_breaks = outer.loop_breaks;
	instancer->loop_unrolls = outer.loop_unrolls;
	instancer->jumped_arms = outer.jumped_arms;
	return defined;
}

static SKDBool skd_ir_instance_define_pending(SKDIRInstancer* instancer) {
	for (SKDLength i = 0; i < skd_vec_length(instancer->pending_instantiations); i++) {
		const SKDUint32 id = instancer->pending_instantiations[i];
		if (skd_bitset_test(&instancer->pending, id) && !skd_ir_instance_define(instancer, id)) {
			return false;
		}
	}
	skd_vec_clear(instancer->pending_instantiations);
	return true;
}

static SKDBool skd_ir_instance_count_uses(void* udata, SKDIRInst* inst) {
	SKDUint32* const uses = (SKDUint32*)udata;
	for (SKDLength n = skd_slice_length(skd_ir_operands(inst)), k = 0; k < n; k++) {
		if (!skd_ir_is_literal_at(inst, k)) {
			uses[skd_ir_index(inst, k)]++;
		}
	}
	return true;
}

static void skd_ir_instance_sweep(SKDIRInstancer* instancer, SKDIRFunction* fn) {
	SKDContext* const ctx = instancer->ctx;
	const SKDLength n_values = skd_slice_length(fn->values);
	skd_vec_resize(ctx, instancer->value_uses, n_values);
	skd_memory_fill(instancer->value_uses, 0, sizeof *instancer->value_uses * n_values);
	skd_ir_visit(fn, skd_ir_body(fn), skd_ir_instance_count_uses, instancer->value_uses);
	while (skd_vec_length(instancer->dropped_args) != 0) {
		const SKDIRValue value = skd_vec_pop(instancer->dropped_args);
		SKDIRInst* const def = skd_slice_addr(fn->values, value)->def;
		if (!def || instancer->value_uses[value] != 0 || skd_ir_effect(def) != SKD_IR_EFFECT_PURE) {
			continue;
		}
		for (SKDLength n = skd_slice_length(skd_ir_operands(def)), k = 0; k < n; k++) {
			const SKDIRValue operand = skd_ir_index(def, k);
			if (skd_ir_is_literal_at(def, k)) {
				continue;
			}
			instancer->value_uses[operand]--;
			skd_vec_push(ctx, instancer->dropped_args, operand);
		}
		skd_ir_inst_erase(instancer->module, fn, def);
		skd_ir_inst_nop(def);
	}
	for skd_slice_each(SKDIRBlock* const, block, fn->blocks) {
		SKDLength n_insts = 0;
		for skd_slice_each(const SKDIRSlot, slot, (*block)->insts) {
			if (skd_ir_opcode(slot->inst) != SKD_IR_NOP) {
				skd_slice_store((*block)->insts, n_insts++, *slot);
			}
		}
		(*block)->insts = skd_agg(SKDIRInsts){ skd_slice_data((*block)->insts), n_insts };
	}
}

static SKDBool skd_ir_instance_clone_calls(SKDIRInstancer* instancer, SKDIRFunction* fn) {
	for skd_slice_each(SKDIRBlock* const, block, fn->blocks) {
		for skd_slice_each(SKDIRSlot, slot, (*block)->insts) {
			if (skd_ir_opcode(slot->inst) == SKD_IR_CALL && !skd_ir_clone_call(instancer, fn, slot)) {
				return false;
			}
		}
	}
	if (skd_vec_length(instancer->dropped_args) != 0) {
		skd_ir_instance_sweep(instancer, fn);
	}
	return true;
}

static SKDBool skd_ir_instance_run(SKDIRInstancer* instancer, SKDLength first) {
	SKDIRModule* const module = instancer->module;
	const SKDIRFunctions functions = module->functions;
	const SKDLength n_functions = skd_slice_length(functions);
	for (SKDLength i = first; i < n_functions; i++) {
		SKDIRFunction* const fn = skd_slice_load(functions, i);
		const SKDBool resolved =
			skd_slice_length(fn->callees) == 0 || skd_ir_instance_resolve_calls(instancer, fn);
		if (!resolved) {
			return false;
		} else if (!fn->instance
		        && (skd_ir_summary(module, fn, instancer->ctx)->flags & SKD_IR_SUMMARY_CONST_OPS))
		{
			skd_ir_instance_mark_pending(instancer, (SKDUint32)i);
		}
	}
	if (!skd_ir_instance_define_pending(instancer)) {
		return false;
	}
	for (SKDLength n = skd_vec_length(instancer->builder->functions), i = first; i < n; i++) {
		skd_vec_push(instancer->ctx, instancer->callers_to_clone_for, (SKDUint32)i);
	}
	for (SKDLength i = 0; i < skd_vec_length(instancer->callers_to_clone_for); i++) {
		SKDIRFunction* const caller = instancer->builder->functions[instancer->callers_to_clone_for[i]];
		if (!skd_ir_instance_clone_calls(instancer, caller)) {
			return false;
		}
	}
	return true;
}

static SKDLength skd_ir_instance_open(SKDIRInstancer* instancer) {
	SKDContext* const ctx = instancer->ctx;
	const SKDLength first = instancer->n_functions;
	const SKDLength n_functions = skd_slice_length(instancer->module->functions);
	skd_acquire_scratch_members(SKD_IR_INSTANCE_SCRATCH, instancer)
	instancer->scratch = skd_acquire_scratch(ctx);
	instancer->pending = skd_acquire_scratch_bitset(ctx, n_functions);
	skd_ir_instance_index_added(instancer);
	return first;
}

static SKDBool skd_ir_instance_close(SKDIRInstancer* instancer, SKDBool done) {
	SKDContext* const ctx = instancer->ctx;
	instancer->n_functions = skd_slice_length(instancer->module->functions);
	skd_release_scratch_bitset(ctx, &instancer->pending);
	skd_release_scratch(ctx, instancer->scratch);
	skd_release_scratch_members(SKD_IR_INSTANCE_SCRATCH, instancer)
	return done;
}

#undef SKD_IR_INSTANCE_RESTORE
#undef SKD_IR_INSTANCE_SCRATCH
#undef SKD_IR_INSTANCE_FUNCTION_SCRATCH

void skd_ir_instancer_init(SKDIRInstancer* instancer, SKDIRBuilder* builder,
                           const SKDAllocator* allocator, SKDEval* evaluator)
{
	SKDContext* const ctx = builder->ctx;
	skd_memory_fill(instancer, 0, sizeof *instancer);
	instancer->ctx = ctx;
	instancer->module = builder->module;
	instancer->builder = builder;
	instancer->evaluator = evaluator;
	instancer->allocator = allocator;
	instancer->locate = evaluator->loader.locate;
	instancer->eval.module = builder->module;
	instancer->eval.flags = SKD_IR_EVAL_PORTABLE;
	skd_map_new(ctx, &instancer->clones, allocator, skd_acquire_seed(ctx), 16);
	skd_map_new(ctx, &instancer->resolved_callees, allocator, skd_acquire_seed(ctx), 8);
	skd_ir_verifier_init(&instancer->verifier, builder->module, ctx);
}

void skd_ir_instancer_fini(SKDIRInstancer* instancer) {
	skd_ir_verifier_fini(&instancer->verifier);
	skd_map_delete(&instancer->resolved_callees);
	skd_map_delete(&instancer->clones);
}

SKDBool skd_ir_instancer_instantiate(SKDIRInstancer* instancer, SKDStack* stack) {
	instancer->stack = stack;
	if (instancer->n_functions == skd_slice_length(instancer->module->functions)) {
		return true;
	}
	const SKDLength first = skd_ir_instance_open(instancer);
	return skd_ir_instance_close(instancer, skd_ir_instance_run(instancer, first));
}

SKDBool skd_ir_instancer_request(SKDIRInstancer* instancer, SKDStack* stack, SKDUint32 template_id,
                                 const SKDType* type, SKDLocation at, SKDUint32* id)
{
	instancer->stack = stack;
	const SKDLength first = skd_ir_instance_open(instancer);
	const SKDBool done = skd_ir_instance_request(instancer, template_id, type, at, id)
	                  && skd_ir_instance_run(instancer, first);
	return skd_ir_instance_close(instancer, done);
}

static SKDBool skd_ir_instance_has_value(const SKDType* type, SKDUint64 lane) {
	SKDUint64 position = 0;
	if (type->kind == SKD_TYPE_KIND_ENUM) {
		return skd_type_enum_find(type, (SKDSint64)lane, &position);
	} else if (type->kind == SKD_TYPE_KIND_DOMAIN) {
		return skd_type_domain_find(type, lane, &position);
	}
	return lane <= 1;
}

static void skd_ir_instance_fill_feature(SKDIRInstantiation* job, SKDIRGlobal* global,
                                         SKDBytes payload)
{
	SKDContext* const ctx = job->ctx;
	const SKDType* const type = global->symbol.type;
	const SKDString name = global->symbol.name;
	const SKDTypeFields fields = skd_type_fields(type);
	const SKDLength n_fields = skd_slice_length(fields);
	const SKDUint64 n_bytes = skd_slice_length(payload);
	const SKDAllocator* const allocator = &job->module->arena.allocator;
	SKDLength at = 0;
	if (n_bytes != type->size) {
		skd_fail(ctx, SKD_STATUS_INVALID, "'{}' takes {} bytes, not {}", name, type->size, n_bytes);
	}
	SKDUint64* const lanes = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint64, n_fields, false);
	skd_const_load(type, skd_slice_data(payload), lanes, &at);
	for skd_slice_enumerate(i, fields) {
		const SKDTypeField* const field = skd_slice_addr(fields, i);
		if (!skd_ir_instance_has_value(field->type, lanes[i])) {
			skd_fail(ctx, SKD_STATUS_INVALID, "expected a value of '{}' for '{}.{}' but found {}",
				field->type, name, field->name, lanes[i]);
		}
	}
	global->data = skd_agg(SKDIRImms){ lanes, n_fields };
}

static SKDIRGlobal* skd_ir_instance_find_feature(SKDIRInstantiation* job, SKDString name) {
	SKDLength cursor = SKD_TABLE_START;
	SKDUint32 id = 0;
	while (skd_ir_find_symbol(job->module, job->ctx, name, SKD_IR_SYMBOL_GLOBAL, &cursor, &id)) {
		SKDIRGlobal* const global = skd_slice_load(job->module->globals, id);
		if (skd_type_is_feature(global->symbol.type)) {
			return global;
		}
	}
	skd_fail(job->ctx, SKD_STATUS_INVALID, "undeclared feature '{}'", name);
	return SKD_NULLPTR;
}

static void skd_ir_instance_fill_features(SKDIRInstantiation* job) {
	SKDContext* const ctx = job->ctx;
	for skd_slice_each(const SKDIRFeature, feature, job->features) {
		SKDIRGlobal* const global = skd_ir_instance_find_feature(job, feature->name);
		if (!skd_ir_global_is_unset(global)) {
			skd_fail(ctx, SKD_STATUS_INVALID, "'{}' already supplied a value", feature->name);
		}
		skd_ir_instance_fill_feature(job, global, feature->payload);
	}
}

static void skd_ir_instance_execute(SKDStack* stack, void* udata) {
	SKDIRInstantiation* const job = (SKDIRInstantiation*)udata;
	SKDContext* const ctx = job->ctx;
	const SKDAllocator* const allocator = &stack->arena->allocator;
	skd_ir_instance_fill_features(job);
	SKDIRBuilder builder;
	SKDIRInstancer instancer;
	skd_ir_builder_init(&builder, job->module, ctx);
	skd_eval_acquire(job->evaluator);
	skd_ir_instancer_init(&instancer, &builder, allocator, job->evaluator);
	const SKDBool done = skd_ir_instancer_instantiate(&instancer, stack)
	                  && skd_ir_builder_finish(&builder) == SKD_STATUS_OK;
	skd_ir_instancer_fini(&instancer);
	skd_ir_builder_fini(&builder);
	skd_eval_release(job->evaluator);
	if (!done) {
		skd_raise(ctx, SKD_STATUS_INVALID);
	}
}

SKDIRInstantiateOptions skd_ir_instantiate_default_options(void) {
	SKDIRInstantiateOptions options;
	skd_memory_fill(&options, 0, sizeof options);
	options.eval = skd_eval_default_options();
	return options;
}

SKDStatus skd_ir_instantiate(const SKDIRInstantiateOptions* options, SKDIRModule* module,
                             SKDContext* ctx)
{
	const SKDIRInstantiateOptions defaults = skd_ir_instantiate_default_options();
	const SKDIRInstantiateOptions* const active = options ? options : &defaults;
	SKDEval evaluator;
	SKDIRInstantiation job = { ctx, module, active->features, &evaluator };
	skd_eval_init(&active->eval, &evaluator, ctx);
	skd_profile_begin(ctx, SKD_STRING("instantiate"));
	const SKDStatus status = skd_context_execute(ctx, skd_ir_instance_execute, &job);
	skd_ir_renumbered(module);
	skd_eval_fini(&evaluator);
	return skd_profile_end(ctx, status);
}
