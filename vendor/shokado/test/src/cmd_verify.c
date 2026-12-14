#include "cmd.h"

#include <skd_link.h>
#include <skd_math.h>
#include <skd_opt.h>
#include <skd_gen.h>
#include <skd_ir_verify.h>

typedef struct Mutation Mutation;

enum Field {
	STAGES, SCOPE, MODES, INPUT, OUTPUT, BINDING, GLOBAL, STORE, OPCODE, OPERAND, ARGUMENT, BLOCK,
	TUPLE, NAME, TYPE, PRIMITIVE, UNBOUND, EDGE, ARITY
};

enum Fold { LANES, SELECT, LOGIC };

struct Mutation {
	SKDLength  module;
	SKDString  function;
	enum Field field;
	SKDUint32  index;
	SKDUint32  value;
	SKDString  message;
};

#define VERIFY_MUTATION(module, function, field, index, value, message) \
	{ module, SKD_STRING_INIT(function), field, index, value, SKD_STRING_INIT(message) }

static const Mutation VERIFY_MUTATIONS[] = {
	VERIFY_MUTATION(1, "irlink::bump", STAGES, 0, 1u << SKD_IR_STAGE_FRAGMENT,
		"calls a function from stages the function is not allowed in"),
	VERIFY_MUTATION(1, "irlink::bump", SCOPE, 0, SKD_IR_SCOPE_SIMDGROUP,
		"calls a function from a region less uniform than the function allows"),
	VERIFY_MUTATION(0, "synced", SCOPE, 0, SKD_IR_SCOPE_SIMDGROUP,
		"barrier: is in a region less uniform than its execution scope"),
	VERIFY_MUTATION(1, "place", MODES, 0, SKD_IR_MODE_EARLY_DEPTH,
		"are only allowed on a fragment entry point"),
	VERIFY_MUTATION(0, "paint", MODES, 0, 8, "include one that doesn't exist"),
	VERIFY_MUTATION(0, "paint", MODES, 0, SKD_IR_MODE_DEPTH_GREATER | SKD_IR_MODE_DEPTH_LESS,
		"include one that doesn't exist"),
	VERIFY_MUTATION(0, "paint", MODES, 0, SKD_IR_MODE_DEPTH_GREATER,
		"limit a depth it doesn't write"),
	VERIFY_MUTATION(0, "paint", INPUT, 2, 3, "its inputs: bind two values to one slot"),
	VERIFY_MUTATION(0, "paint", OUTPUT, 1, 0, "its outputs: bind two values to one slot"),
	VERIFY_MUTATION(0, "fill", BINDING, 2, 0, "its bindings: don't fit its stage or share a slot"),
	VERIFY_MUTATION(0, "fill", BINDING, 0, 1, "its bindings: don't fit its stage or share a slot"),
	VERIFY_MUTATION(0, "fill", GLOBAL, 0, SKD_SPACE_WORKGROUP, "global: has operands"),
	VERIFY_MUTATION(0, "fill", GLOBAL, 0, SKD_SPACE_COUNT, "the IR image is damaged"),
	VERIFY_MUTATION(0, "fill", STORE, 2, SKD_IR_BIND_CONSTANT, "store: has operands"),
	VERIFY_MUTATION(0, "paint", OPCODE, SKD_IR_CONSTRUCT, SKD_IR_FSIN,
		"fsin: has operands or results its opcode does not allow"),
	VERIFY_MUTATION(0, "paint", ARITY, 0, 0, "the IR image is damaged"),
	VERIFY_MUTATION(0, "paint", OPCODE, SKD_IR_GLOBAL, SKD_IR_ALLOCA,
		"alloca: isn't with the allocas at the top of the body"),
	VERIFY_MUTATION(0, "soften", OPCODE, SKD_IR_FSMOOTHSTEP, SKD_IR_FSTEP,
		"fstep: has operands or results its opcode does not allow"),
	VERIFY_MUTATION(0, "soften", OPCODE, SKD_IR_FLENGTH, SKD_IR_DPDX,
		"dpdx: is used from stages that do not have it"),
	VERIFY_MUTATION(0, "soften", OPERAND, SKD_IR_FSMOOTHSTEP, 1,
		"fsmoothstep: has operands or results its opcode does not allow"),
	VERIFY_MUTATION(0, "paint", ARGUMENT, 0, 0,
		"has arguments of other types than its type's parameters"),
	VERIFY_MUTATION(0, "paint", BLOCK, SKD_IR_IF, 0,
		"names a block that doesn't exist, is the body, or another instruction names"),
	VERIFY_MUTATION(0, "paint", TUPLE, 0, 0, "include one whose type is damaged"),
	VERIFY_MUTATION(0, "bend", NAME, 0, 0, "in @?, its name: isn't an identifier"),
	VERIFY_MUTATION(0, "paint", UNBOUND, 0, SKD_IR_BIND_STORAGE,
		"its binding: is set on a global that isn't bound"),
	VERIFY_MUTATION(0, "fill", STORE, 0, SKD_IR_BIND_COUNT, "its binding: doesn't fit its type"),
	VERIFY_MUTATION(2, "fib", TYPE, 0, 0, "in @fib, its type: is damaged or not a function's"),
	VERIFY_MUTATION(3, "scan", EDGE, 0, 0, "phi: has a value from an untaken edge"),
	VERIFY_MUTATION(4, "scaled", PRIMITIVE, 0, SKD_IR_FSIN, "it: is an instance and a primitive"),
	VERIFY_MUTATION(5, "saturate", PRIMITIVE, 0, SKD_IR_FSTEP, "its type: doesn't fit its opcode")
};

enum Space { SPACE_STORAGE, SPACE_THREAD, SPACE_IMAGE, SPACE_NONE };

typedef struct LiteralCase LiteralCase;

struct LiteralCase {
	enum Space  space;
	SKDIROpcode opcode;
	SKDUint32   n_operands;
	SKDUint32   literals[3];
	SKDString   message;
};

#define VERIFY_LITERAL_CASE(space, opcode, n_operands, a, b, c, message) \
	{ SPACE_##space, SKD_IR_##opcode, n_operands, { a, b, c }, SKD_STRING_INIT(message) }

static const LiteralCase VERIFY_LITERAL_CASES[] = {
	VERIFY_LITERAL_CASE(STORAGE, ATOMICIADD, 4, 1, 0, 0, ""),
	VERIFY_LITERAL_CASE(IMAGE, ATOMICIADD, 4, 1, 0, 0x848, ""),
	VERIFY_LITERAL_CASE(STORAGE, ATOMICIADD, 4, 1, 3, 0,
	                    "atomiciadd: has a memory scope that doesn't exist"),
	VERIFY_LITERAL_CASE(STORAGE, ATOMICIADD, 4, 1, 0, 0x46, "atomiciadd: has memory semantics that"),
	VERIFY_LITERAL_CASE(STORAGE, ATOMICIADD, 4, 1, 0, 0x2, "atomiciadd: has memory semantics that"),
	VERIFY_LITERAL_CASE(STORAGE, ATOMICIADD, 4, 1, 0, 0x40, "atomiciadd: has memory semantics that"),
	VERIFY_LITERAL_CASE(STORAGE, ATOMICIADD, 4, 1, 0, 0x10048,
	                    "atomiciadd: has memory semantics that"),
	VERIFY_LITERAL_CASE(STORAGE, ATOMICLOAD, 3, 0, 0x44, 0,
	                    "atomicload: has memory semantics a load"),
	VERIFY_LITERAL_CASE(STORAGE, ATOMICSTORE, 4, 1, 0, 0x42,
	                    "atomicstore: has memory semantics a store"),
	VERIFY_LITERAL_CASE(THREAD, ATOMICIADD, 4, 1, 0, 0, "atomiciadd: has operands"),
	VERIFY_LITERAL_CASE(IMAGE, LOAD, 1, 0, 0, 0, "load: has operands"),
	VERIFY_LITERAL_CASE(NONE, BARRIER, 3, 1, 1, 0x108, ""),
	VERIFY_LITERAL_CASE(NONE, BARRIER, 3, 0, 1, 0x108, "barrier: has an execution scope"),
	VERIFY_LITERAL_CASE(NONE, BARRIER, 3, 1, 3, 0x108, "barrier: has a memory scope"),
	VERIFY_LITERAL_CASE(NONE, FENCE, 2, 1, 0, 0, "fence: has memory semantics a fence"),
	VERIFY_LITERAL_CASE(NONE, SIMDIADD, 3, 1, 0, 128, ""),
	VERIFY_LITERAL_CASE(NONE, SIMDIADD, 2, 1, 3, 0, "simdiadd: has a scan that"),
	VERIFY_LITERAL_CASE(NONE, SIMDIADD, 3, 1, 0, 3, "simdiadd: has a cluster size"),
	VERIFY_LITERAL_CASE(NONE, SIMDIADD, 3, 1, 0, 256, "simdiadd: has a cluster size"),
	VERIFY_LITERAL_CASE(NONE, QUADSWAP, 2, 1, 2, 0, ""),
	VERIFY_LITERAL_CASE(NONE, QUADSWAP, 2, 1, 3, 0, "quadswap: has a direction that")
};

static const SKDLength VERIFY_TOTAL_AT = 4 * (1 + 3 + 30);

static SKDIRInst* verify_first(const SKDIRFunction* fn, SKDUint32 opcode) {
	const SKDIRInsts insts = skd_ir_body(fn)->insts;
	for skd_slice_each(const SKDIRSlot, elem, insts) {
		if (skd_ir_opcode(elem->inst) == opcode) {
			return elem->inst;
		}
	}
	return SKD_NULLPTR;
}

static SKDIRGlobal* verify_bound(const SKDIRModule* module, SKDUint32 ordinal) {
	for skd_slice_each(SKDIRGlobal* const, elem, module->globals) {
		if ((*elem)->storage == SKD_IR_STORAGE_BOUND && ordinal-- == 0) {
			return *elem;
		}
	}
	return SKD_NULLPTR;
}

static SKDIRGlobal* verify_unbound(const SKDIRModule* module) {
	for skd_slice_each(SKDIRGlobal* const, elem, module->globals) {
		if ((*elem)->storage != SKD_IR_STORAGE_BOUND) {
			return *elem;
		}
	}
	return SKD_NULLPTR;
}

// Give the first PHI of the loop head itself as the value from the first untaken edge.
static SKDBool verify_take_edge(SKDIRFunction* fn) {
	const SKDIRInst* const loop = verify_first(fn, SKD_IR_LOOP);
	const SKDIRBlock* const body = loop ? skd_ir_block(fn, loop, 0) : SKD_NULLPTR;
	SKDIRInst* const phi = body && skd_ir_count_phis(body, 0) != 0
		? skd_slice_load(body->insts, 0).inst
		: SKD_NULLPTR;
	for (SKDLength n = phi ? skd_slice_length(skd_ir_operands(phi)) : 0, i = 0; i < n; i++) {
		if (skd_ir_is_none(skd_ir_operand(phi, i))) {
			skd_ir_store_operand(phi, i, skd_ir_value(skd_ir_result(phi)));
			return true;
		}
	}
	return false;
}

static const SKDType* verify_param(SKDIRModule* module, SKDContext* ctx) {
	const SKDType* made = SKD_NULLPTR;
	return skd_type_intern_param(&module->types, ctx, SKD_STRING("T"), 0, SKD_BOUND_FLOATING,
		SKD_NULLPTR, skd_agg(SKDRanges){ SKD_NULLPTR, 0 }, &made)
		? made
		: SKD_NULLPTR;
}

static const SKDType* verify_signature(SKDIRModule* module, SKDContext* ctx, const SKDType** parts,
                                       SKDLength count, const SKDType* generic)
{
	SKDArg arg = skd_arg_of(generic);
	const SKDType* made = SKD_NULLPTR;
	for (SKDLength i = 0; i < count; i++) {
		if (!parts[i]) {
			return SKD_NULLPTR;
		}
	}
	const SKDSigSpec spec = {
		parts[0], skd_agg(SKDTypes){ count > 1 ? parts + 1 : SKD_NULLPTR, count - 1 },
		generic ? skd_agg(SKDArgs){ &arg, 1 } : skd_agg(SKDArgs){ SKD_NULLPTR, 0 },
		0, 0, 0, false
	};
	return skd_type_make_sig(&module->types, ctx, &spec, &made) ? made : SKD_NULLPTR;
}

static const SKDType* verify_reference(SKDIRModule* module, SKDContext* ctx, const SKDType* target,
                                       SKDSpace space)
{
	const SKDType* made = SKD_NULLPTR;
	return skd_type_intern_ref(&module->types, ctx, target, space, &made) ? made : SKD_NULLPTR;
}

static SKDBool verify_mutate(SKDIRModule* module, SKDContext* ctx, const Mutation* mutation) {
	SKDIRFunction* const fn = suite_function(module->functions, mutation->function, SKD_NULLPTR);
	SKDIRGlobal* const global = verify_bound(module, mutation->index);
	SKDIRGlobal* const unbound = verify_unbound(module);
	const SKDType* made = SKD_NULLPTR;
	const SKDType** slot = SKD_NULLPTR;
	if (!fn || (!global && (mutation->field == BINDING || mutation->field == STORE))
	 || (!unbound && mutation->field == UNBOUND))
	{
		return false;
	}
	switch (mutation->field) {
	case NAME: fn->symbol.name = SKD_STRING("a\n#error "); return true;
	case PRIMITIVE: fn->opcode = mutation->value; return true;
	case EDGE: return verify_take_edge(fn);
	case ARITY: {
		SKDTypeSig* const signature = (SKDTypeSig*)fn->symbol.type;
		signature->implicits = (SKDUint8)(signature->n_params + 1);
		return true;
	}
	case UNBOUND: unbound->binding.kind = (SKDUint8)mutation->value; return true;
	case TYPE:
		fn->symbol.type = &SKD_TYPE_U32;
		return true;
	case STAGES: fn->stages = (SKDUint8)mutation->value; return true;
	case SCOPE: fn->scope = (SKDUint8)mutation->value; return true;
	case MODES: fn->modes = (SKDUint8)mutation->value; return true;
	case INPUT: skd_slice_addr(fn->inputs, mutation->index)->number = mutation->value; return true;
	case BINDING: global->binding.number = mutation->value; return true;
	case OUTPUT: skd_slice_addr(fn->outputs, mutation->index)->number = mutation->value; return true;
	case GLOBAL: {
		const SKDIRInst* const inst = verify_first(fn, SKD_IR_GLOBAL);
		if (!inst) {
			return false;
		}
		slot = &skd_slice_addr(fn->values, skd_ir_result(inst))->type;
		if (mutation->value < SKD_SPACE_COUNT) {
			if (!skd_type_intern_ref(&module->types, ctx, skd_type_nonref(*slot),
				(SKDSpace)mutation->value, &made))
			{
				return false;
			}
			*slot = made;
		} else {
			SKDTypeSpace* const bad = SKD_ALLOC(ctx, &module->arena.allocator, SKDTypeSpace, true);
			SKDTypeRef* const ref =
				SKD_ALLOC(ctx, &module->arena.allocator, SKDTypeRef, true);
			if (!bad || !ref) {
				return false;
			}
			bad->base.kind = SKD_TYPE_KIND_SPACE;
			bad->space = (SKDSpace)mutation->value;
			ref->base.kind = SKD_TYPE_KIND_REF;
			ref->parts[0] = skd_type_nonref(*slot);
			ref->parts[1] = &bad->base;
			*slot = &ref->base;
		}
		return true;
	}
	case STORE:
		global->binding.kind = (SKDUint8)mutation->value;
		for skd_slice_each(SKDIRValueInfo, info, fn->values) {
			const SKDBool same = info->def && skd_ir_opcode(info->def) == SKD_IR_GLOBAL
			                  && skd_slice_load(module->globals, skd_ir_index(info->def, 0)) == global;
			if (same && !skd_type_intern_ref(&module->types, ctx,
				skd_type_nonref(info->type), SKD_SPACE_CONSTANT, &info->type))
			{
				return false;
			}
		}
		return true;
	case OPCODE: case OPERAND: case BLOCK: {
		SKDIRInst* const inst = verify_first(fn, mutation->index);
		if (!inst) {
			return false;
		} else if (mutation->field == OPCODE) {
			inst->word = (inst->word & ~SKD_IR_OPCODE_MASK) | mutation->value;
		} else if (mutation->field == OPERAND) {
			skd_ir_store_operand(inst, 0, skd_ir_value(skd_slice_load(fn->args, mutation->value)));
		} else {
			skd_slice_store(skd_ir_operands(inst), 1, mutation->value);
		}
		return true;
	}
	case ARGUMENT:
		skd_slice_addr(fn->values, skd_slice_load(fn->args, mutation->index))->type = &SKD_TYPE_U8;
		return true;
	case TUPLE:
		slot = &skd_slice_addr(fn->values, skd_slice_load(fn->args, mutation->index))->type;
		if (!skd_type_intern_array(&module->types, ctx, &SKD_TYPE_VOID, 1, &made)) {
			return false;
		}
		*slot = made;
		return true;
	}
	return false;
}

static SKDBool verify_clear_passed(Suite* suite, SKDBool ok) {
	if (ok) {
		suite_clear_diagnostics(suite);
	}
	return ok;
}

// Mutated modules are written out and read back because damaged modules arrive as images.
static SKDBool verify_check(Suite* suite, SKDString bytes, const Mutation* mutation) {
	SKDContext* const ctx = &suite->host.context;
	SKDIRModule module;
	SKDIRModule reread;
	SKDString mutated = bytes;
	suite_clear_diagnostics(suite);
	skd_ir_module_init(&module, ctx);
	skd_ir_module_init(&reread, ctx);
	SKDBool made = bytecode_read_memory(&module, bytes, ctx) == SKD_STATUS_OK;
	if (made && mutation) {
		made = verify_mutate(&module, ctx, mutation)
		    && suite_write_image(suite, &module, &mutated) == SKD_STATUS_OK;
	}
	const SKDBool valid = made && bytecode_read_memory(&reread, mutated, ctx) == SKD_STATUS_OK
	                   && skd_ir_verify(&reread, ctx) == SKD_STATUS_OK;
	const SKDBool ok = made
	                && (mutation ? !valid && suite_reported(suite, mutation->message) : valid);
	skd_ir_module_fini(&reread);
	skd_ir_module_fini(&module);
	const SKDString function = mutation ? mutation->function : SKD_STRING("");
	const SKDString want = mutation ? mutation->message : SKD_STRING("no error");
	return verify_clear_passed(suite, ok) || suite_fail(suite, "@{}: wanted '{}'", function, want);
}

static SKDBool verify_deep(Suite* suite, SKDLength nesting, SKDString message) {
	SKDContext* const ctx = &suite->host.context;
	const SKDAllocator* const allocator = &suite->arena.allocator;
	SKDTypeCounted* const types = SKD_ALLOC_ARRAY(ctx, allocator, SKDTypeCounted, nesting, true);
	SKDIRGlobal global;
	SKDIRGlobal* globals = &global;
	SKDIRModule source;
	SKDIRModule module;
	if (!types) {
		return false;
	}
	skd_memory_fill(&global, 0, sizeof global);
	for (SKDLength i = 0; i < nesting; i++) {
		types[i].base.kind = SKD_TYPE_KIND_ARRAY;
		types[i].elem = i + 1 < nesting ? &types[i + 1].base : &SKD_TYPE_I32;
		types[i].count = 1;
	}
	global.symbol.name = SKD_STRING("g");
	global.symbol.type = &types[0].base;
	global.storage = SKD_IR_STORAGE_WORKGROUP;
	global.symbol.file = SKD_IR_FILE_NONE;
	skd_ir_module_init(&source, ctx);
	skd_ir_module_init(&module, ctx);
	source.globals = skd_agg(SKDIRGlobals){ &globals, 1 };
	suite_clear_diagnostics(suite);
	if (bytecode_copy(&module, &source, ctx) == SKD_STATUS_OK) {
		skd_ir_verify(&module, ctx);
	}
	source.globals = skd_agg(SKDIRGlobals){ SKD_NULLPTR, 0 };
	skd_ir_module_fini(&source);
	skd_ir_module_fini(&module);
	const SKDBool reported = skd_string_length(message) != 0
		? suite_reported(suite, message)
		: skd_vec_length(suite->diagnostics) == 0;
	return verify_clear_passed(suite, reported)
	    || suite_fail(suite, "{} nested arrays: wanted '{}'", nesting,
	                  skd_string_length(message) != 0 ? message : SKD_STRING("no error"));
}

static SKDBool verify_kind_parts(Suite* suite, SKDTypeKind kind) {
	SKDContext* const ctx = &suite->host.context;
	const SKDString names[1] = { SKD_STRING_INIT("a") };
	SKDTypeCounted bad_counted;
	SKDTypeEnum bad_enum;
	const SKDType* field = &SKD_TYPE_U32;
	skd_memory_fill(&bad_counted, 0, sizeof bad_counted);
	skd_memory_fill(&bad_enum, 0, sizeof bad_enum);
	if (kind == SKD_TYPE_KIND_ENUM) {
		bad_enum.base.kind = SKD_TYPE_KIND_ENUM;
		field = &bad_enum.base;
	} else if (kind != SKD_TYPE_KIND_SCALAR) {
		bad_counted.base.kind = (SKDUint8)kind;
		field = &bad_counted.base;
	}
	SKDIRModule source;
	SKDIRModule module;
	SKDIRGlobal global;
	SKDIRGlobal* globals = &global;
	const SKDString message = SKD_STRING("the IR image is damaged");
	skd_ir_module_init(&source, ctx);
	skd_ir_module_init(&module, ctx);
	const SKDType* structure = SKD_NULLPTR;
	const SKDStructSpec spec = {
		SKD_STRING("S"), skd_agg(SKDTypes){ &field, 1 }, names, SKD_NULLPTR,
		skd_agg(SKDArgs){ SKD_NULLPTR, 0 }, 0, 0, SKD_LAYOUT_STD430
	};
	SKDTypeStruct* const raw = (SKDTypeStruct*)skd_alloc(ctx, &source.arena.allocator,
		SKD_ALIGN(sizeof(SKDTypeStruct), SKD_ALIGNOF(SKDTypeField)) + sizeof(SKDTypeField),
		8, true);
	if (kind == SKD_TYPE_KIND_SCALAR) {
		skd_type_make_struct(SKD_NULLPTR, ctx, &source.arena.allocator, &spec, &structure);
	} else if (raw) {
		raw->base.kind = SKD_TYPE_KIND_STRUCT;
		raw->name = SKD_STRING("S");
		raw->layout = SKD_LAYOUT_STD430;
		raw->n_fields = 1;
		SKDTypeField* const fields = (SKDTypeField*)skd_type_struct_fields(raw);
		fields[0].type = field;
		fields[0].name = names[0];
		structure = &raw->base;
	}
	skd_memory_fill(&global, 0, sizeof global);
	global.symbol.name = SKD_STRING("g");
	global.symbol.type = structure;
	global.symbol.file = SKD_IR_FILE_NONE;
	global.storage = SKD_IR_STORAGE_WORKGROUP;
	source.globals = skd_agg(SKDIRGlobals){ &globals, 1 };
	suite_clear_diagnostics(suite);
	bytecode_copy(&module, &source, ctx);
	source.globals = skd_agg(SKDIRGlobals){ SKD_NULLPTR, 0 };
	skd_ir_module_fini(&source);
	skd_ir_module_fini(&module);
	const SKDBool refused = kind != SKD_TYPE_KIND_SCALAR;
	return verify_clear_passed(suite, suite_reported(suite, message) == refused)
	    || suite_fail(suite, "a field of kind {} without parts: wanted '{}'", kind, message);
}

static SKDBool verify_generic(Suite* suite) {
	SKDContext* const ctx = &suite->host.context;
	SKDString names[2] = { SKD_STRING_INIT("a"), SKD_STRING_INIT("b") };
	SKDIRModule module;
	SKDIRBuilder b;
	skd_ir_module_init(&module, ctx);
	const SKDType* const t = verify_param(&module, ctx);
	const SKDType* inner = t;
	for (SKDLength i = 0; inner && i < 40; i++) {
		const SKDType* parts[2] = { inner, inner };
		const SKDStructSpec spec = {
			SKD_STRING("S"), skd_agg(SKDTypes){ parts, 2 }, names, SKD_NULLPTR,
			skd_agg(SKDArgs){ SKD_NULLPTR, 0 }, 0, 0, SKD_LAYOUT_STD430
		};
		if (!skd_type_make_struct(&module.types, ctx, &module.arena.allocator, &spec, &inner)) {
			inner = SKD_NULLPTR;
		}
	}
	const SKDType* parts[2] = { &SKD_TYPE_VOID, inner };
	const SKDType* const fn = verify_signature(&module, ctx, parts, 2, t);
	skd_ir_builder_init(&b, &module, ctx);
	SKDBool ok = fn;
	if (ok) {
		skd_ir_function_begin(&b, SKD_STRING("spread"), fn, SKD_IR_LINKAGE_INTERNAL, true);
		skd_ir_build_terminator(&b, SKD_IR_RETURN, SKD_NULLPTR, 0);
		skd_ir_function_end(&b);
	}
	ok = ok && skd_ir_builder_finish(&b) == SKD_STATUS_OK;
	skd_ir_builder_fini(&b);
	suite_clear_diagnostics(suite);
	ok = ok && skd_ir_verify(&module, ctx) == SKD_STATUS_INVALID
	  && suite_reported(suite, SKD_STRING("its type: is damaged"));
	skd_ir_module_fini(&module);
	return verify_clear_passed(suite, ok)
	    || suite_fail(suite, "a generic struct shared 40 deep: wanted 'its type: is damaged'");
}

static SKDBool verify_expect(Suite* suite, SKDIRModule* module, SKDIRBuilder* b, SKDBool built,
                             SKDString message)
{
	const SKDBool ok = built && skd_ir_builder_finish(b) == SKD_STATUS_OK;
	skd_ir_builder_fini(b);
	suite_clear_diagnostics(suite);
	const SKDStatus status = ok ? skd_ir_verify(module, &suite->host.context) : SKD_STATUS_OOM;
	const SKDBool right = skd_string_length(message) != 0
		? status == SKD_STATUS_INVALID && suite_reported(suite, message)
		: status == SKD_STATUS_OK;
	skd_ir_module_fini(module);
	return verify_clear_passed(suite, right);
}

static SKDIROperand verify_wide_one(void) {
	SKDIROperand one = skd_ir_literal(1);
	one.high = 5;
	one.wide = true;
	return one;
}

static SKDBool verify_pick(Suite* suite, SKDUint32 op, SKDIROperand y, SKDString message) {
	SKDContext* const ctx = &suite->host.context;
	SKDIRModule module;
	SKDIRBuilder b;
	skd_ir_module_init(&module, ctx);
	const SKDType* const t = verify_param(&module, ctx);
	const SKDType* parts[2] = { t, t };
	const SKDType* const fn = verify_signature(&module, ctx, parts, 2, t);
	skd_ir_builder_init(&b, &module, ctx);
	SKDBool ok = fn;
	if (ok) {
		const SKDIROperand x[3] = { skd_ir_literal(op), skd_ir_value(1), y };
		skd_ir_function_begin(&b, SKD_STRING("twice"), fn, SKD_IR_LINKAGE_INTERNAL, true);
		const SKDIROperand sum = skd_ir_build_value(&b, SKD_IR_PICK_CONST, t, x, 3);
		skd_ir_build_terminator(&b, SKD_IR_RETURN, &sum, 1);
		skd_ir_function_end(&b);
	}
	const SKDString want = skd_string_length(message) != 0 ? message : SKD_STRING("no error");
	return verify_expect(suite, &module, &b, ok, message)
	    || suite_fail(suite, "a pick of operator {}: wanted '{}'", op, want);
}

static SKDBool verify_abs_diff(Suite* suite, SKDScalarKind result, SKDString message) {
	SKDContext* const ctx = &suite->host.context;
	SKDIRModule module;
	SKDIRBuilder b;
	skd_ir_module_init(&module, ctx);
	const SKDType* const r = skd_type_scalar(result, 32);
	const SKDType* const x = &SKD_TYPE_I32;
	const SKDType* parts[2] = { r, x };
	const SKDType* const fn = verify_signature(&module, ctx, parts, 2, SKD_NULLPTR);
	skd_ir_builder_init(&b, &module, ctx);
	if (fn) {
		const SKDIROperand terms[2] = { skd_ir_value(1), skd_ir_literal(5) };
		skd_ir_function_begin(&b, SKD_STRING("apart"), fn, SKD_IR_LINKAGE_INTERNAL, false);
		const SKDIROperand made = skd_ir_build_value(&b, SKD_IR_IABSDIFF, r, terms, 2);
		skd_ir_build_terminator(&b, SKD_IR_RETURN, &made, 1);
		skd_ir_function_end(&b);
	}
	const SKDString want = skd_string_length(message) != 0 ? message : SKD_STRING("no error");
	return verify_expect(suite, &module, &b, fn, message)
	    || suite_fail(suite, "an abs_diff with a literal: wanted '{}'", want);
}

static SKDBool verify_cast(Suite* suite, SKDIROpcode opcode, SKDScalarKind from, SKDScalarKind to,
                           SKDString message)
{
	SKDContext* const ctx = &suite->host.context;
	SKDIRModule module;
	SKDIRBuilder b;
	skd_ir_module_init(&module, ctx);
	const SKDType* const source = skd_type_scalar(from, 32);
	const SKDType* const target = skd_type_scalar(to, 32);
	const SKDType* parts[2] = { target, source };
	const SKDType* const fn = verify_signature(&module, ctx, parts, 2, SKD_NULLPTR);
	skd_ir_builder_init(&b, &module, ctx);
	if (fn) {
		skd_ir_function_begin(&b, SKD_STRING("cast"), fn, SKD_IR_LINKAGE_INTERNAL, false);
		const SKDIROperand param = skd_ir_value(1);
		const SKDIROperand made = skd_ir_build_typed(&b, opcode, target, source, &param, 1);
		skd_ir_build_terminator(&b, SKD_IR_RETURN, &made, 1);
		skd_ir_function_end(&b);
	}
	const SKDString want = skd_string_length(message) != 0 ? message : SKD_STRING("no error");
	return verify_expect(suite, &module, &b, fn, message)
	    || suite_fail(suite, "a cast from scalar kind {} to {}: wanted '{}'", from, to, want);
}

static SKDBool verify_classify(Suite* suite, SKDBool domain, SKDString message) {
	SKDContext* const ctx = &suite->host.context;
	SKDRange range = { 0x3f800000u, 0x3f800000u };
	SKDIRModule module;
	SKDIRBuilder b;
	skd_ir_module_init(&module, ctx);
	const SKDType* const real = &SKD_TYPE_F32;
	const SKDType* const b32 = &SKD_TYPE_B32;
	const SKDType* source = real;
	if (domain && !skd_type_make_domain(&module.types, ctx, &module.arena.allocator,
		SKD_STRING("Steps"), real, skd_agg(SKDRanges){ &range, 1 }, &source))
	{
		source = SKD_NULLPTR;
	}
	const SKDType* parts[2] = { b32, source };
	const SKDType* const fn = verify_signature(&module, ctx, parts, 2, SKD_NULLPTR);
	skd_ir_builder_init(&b, &module, ctx);
	if (fn) {
		skd_ir_function_begin(&b, SKD_STRING("normal"), fn, SKD_IR_LINKAGE_INTERNAL, false);
		const SKDIROperand param = skd_ir_value(1);
		const SKDIROperand made = skd_ir_build_typed(&b, SKD_IR_ISNORMAL, b32, source, &param, 1);
		skd_ir_build_terminator(&b, SKD_IR_RETURN, &made, 1);
		skd_ir_function_end(&b);
	}
	const SKDString want = skd_string_length(message) != 0 ? message : SKD_STRING("no error");
	const SKDString operand = domain ? SKD_STRING("a domain") : SKD_STRING("a float");
	return verify_expect(suite, &module, &b, fn, message)
	    || suite_fail(suite, "isnormal on {}: wanted '{}'", operand, want);
}

static const SKDType* verify_sequential(SKDIRModule* module, SKDContext* ctx, SKDTypeKind kind,
                                        const SKDType* part, SKDUint64 count)
{
	const SKDType* made = SKD_NULLPTR;
	return skd_type_intern_counted(&module->types, ctx, kind, part,
		skd_arg_value(&SKD_TYPE_U32, &count, 1), &made)
		? made
		: SKD_NULLPTR;
}

static const SKDType* verify_buffer(SKDIRModule* module, SKDContext* ctx, const SKDType* elem) {
	const SKDType* const array = verify_sequential(module, ctx, SKD_TYPE_KIND_ARRAY, elem, 0);
	return verify_reference(module, ctx, array, SKD_SPACE_STORAGE);
}

static SKDIRFunction* verify_compute(SKDIRBuilder* b, SKDIRModule* module, SKDContext* ctx,
                                     const SKDType* param)
{
	static const SKDIRBinding BUFFER = { 0, SKD_IR_BIND_STORAGE, SKD_IR_INTERPOLATE_SMOOTH };
	const SKDType* parts[1] = { &SKD_TYPE_VOID };
	const SKDType* const fn = verify_signature(module, ctx, parts, 1, SKD_NULLPTR);
	const SKDIROperand global = skd_ir_literal(0);
	if (!fn) {
		return SKD_NULLPTR;
	}
	skd_ir_builder_init(b, module, ctx);
	skd_ir_global_bind(b, SKD_STRING("values"), skd_type_nonref(param), BUFFER);
	const SKDString name = SKD_STRING("main");
	SKDIRFunction* const f = skd_ir_function_begin(b, name, fn, SKD_IR_LINKAGE_EXPORT, false);
	f->stage = SKD_IR_STAGE_COMPUTE;
	f->symbol.file = SKD_IR_FILE_NONE;
	f->workgroup[0] = f->workgroup[1] = f->workgroup[2] = 1;
	skd_ir_build_value(b, SKD_IR_GLOBAL, param, &global, 1);
	return f;
}

static SKDBool verify_finish(SKDIRBuilder* b) {
	skd_ir_build_terminator(b, SKD_IR_RETURN, SKD_NULLPTR, 0);
	skd_ir_function_end(b);
	const SKDBool ok = skd_ir_builder_finish(b) == SKD_STATUS_OK;
	skd_ir_builder_fini(b);
	return ok;
}

static SKDBool verify_build(SKDIRModule* module, SKDContext* ctx, enum Fold which) {
	const SKDType* const f32 = &SKD_TYPE_F32;
	const SKDType* const vec = verify_sequential(module, ctx, SKD_TYPE_KIND_VECTOR, f32, 4);
	const SKDType* const b32 = &SKD_TYPE_B32;
	const SKDType* const bvec = verify_sequential(module, ctx, SKD_TYPE_KIND_VECTOR, b32, 4);
	const SKDType* const elem = which == LANES ? f32 : vec;
	const SKDType* const pointer = verify_reference(module, ctx, elem, SKD_SPACE_STORAGE);
	SKDIRBuilder b;
	const SKDType* const buffer = verify_buffer(module, ctx, elem);
	const SKDIRFunction* const f = verify_compute(&b, module, ctx, buffer);
	if (!f) {
		return false;
	}
	const SKDIROperand r1 = skd_ir_value(1);
	const SKDIROperand lanes[4] = { skd_ir_build_f32(&b, 1.0f), skd_ir_build_f32(&b, 2.0f),
		skd_ir_build_f32(&b, 3.0f), skd_ir_build_f32(&b, 4.0f) };
	const SKDIROperand r2 = skd_ir_build_value(&b, SKD_IR_CONSTRUCT, vec, lanes, 4);
	if (which == LANES) {
		const SKDIROperand limit = skd_ir_build_f32(&b, 2.5f);
		const SKDIROperand r3 = skd_ir_build_binary(&b, SKD_IR_FMIN, vec, r2, limit);
		for (SKDUint32 i = 0; i < 4; i++) {
			const SKDIROperand o[2] = {
				skd_ir_build_binary(&b, SKD_IR_ACCESS, pointer, r1, skd_ir_literal(i)),
				skd_ir_build_binary(&b, SKD_IR_EXTRACT, f32, r3, skd_ir_literal(i))
			};
			skd_ir_build(&b, SKD_IR_STORE, o, 2, SKD_NULLPTR, 0);
		}
		return verify_finish(&b);
	}
	const SKDIROperand p = skd_ir_build_binary(&b, SKD_IR_ACCESS, pointer, r1, skd_ir_literal(0));
	SKDIROperand o[2] = { p, SKD_IR_NONE };
	if (which == SELECT) {
		const SKDIROperand other = skd_ir_build_f32(&b, 5.0f);
		o[1] = skd_ir_build_ternary(&b, SKD_IR_SELECT, vec, skd_ir_literal(1), other, r2);
	} else {
		const SKDIROperand v = skd_ir_build_unary(&b, SKD_IR_LOAD, vec, p);
		const SKDIROperand pair[2] = { v, lanes[0] };
		const SKDIROperand c = skd_ir_build_typed(&b, SKD_IR_FLT, bvec, vec, pair, 2);
		const SKDIROperand r = skd_ir_build_binary(&b, SKD_IR_LAND, bvec, skd_ir_literal(0), c);
		o[1] = skd_ir_build_ternary(&b, SKD_IR_SELECT, vec, r, v, skd_ir_build_f32(&b, 0.0f));
	}
	skd_ir_build(&b, SKD_IR_STORE, o, 2, SKD_NULLPTR, 0);
	return verify_finish(&b);
}

static SKDBool verify_fold(Suite* suite, enum Fold which) {
	static const SKDString NAMES[] = {
		SKD_STRING_INIT("lanes"), SKD_STRING_INIT("select"), SKD_STRING_INIT("logic")
	};
	static const SKDFloat64 WANT[] = { 1.0, 2.0, 2.5, 2.5 };
	SKDContext* const ctx = &suite->host.context;
	SKDIRModule module;
	const SKDOptOptions fold = { SKD_OPT_FOLD };
	SKDLength lane = 0;
	skd_ir_module_init(&module, ctx);
	SKDBool ok = verify_build(&module, ctx, which)
	          && skd_ir_verify(&module, ctx) == SKD_STATUS_OK
	          && skd_opt(&fold, &module, SKD_NULLPTR, ctx) == SKD_STATUS_OK
	          && skd_ir_verify(&module, ctx) == SKD_STATUS_OK;
	const SKDIRFunction* const f = ok ? *skd_slice_data(module.functions) : SKD_NULLPTR;
	for (SKDLength n = f ? skd_slice_length(skd_ir_body(f)->insts) : 0, i = 0; i < n; i++) {
		const SKDIRInst* const inst = skd_slice_addr(skd_ir_body(f)->insts, i)->inst;
		if (which == LANES && skd_ir_opcode(inst) == SKD_IR_STORE) {
			const SKDIRLiteral stored = skd_ir_operand_literal(&module, f, inst, 1);
			const SKDFloat32 value = skd_f32_from_bits((SKDUint32)stored.imm);
			ok = ok && skd_ir_is_literal_at(inst, 1) && value == WANT[lane++];
		}
	}
	ok = ok && (which != LANES || lane == 4);
	skd_ir_module_fini(&module);
	return ok || suite_fail(suite, "fold {}: wanted the folded lanes", NAMES[which]);
}

// Instantiate and then verify, as bto-c does, a constant if that stores 7 when an element of a
// constant table at a literal index is over 2.
static SKDBool verify_table(Suite* suite, SKDUint32 index, SKDBool stores, SKDString message) {
	static const SKDUint64 TABLE[] = { 1, 2, 3, 4 };
	SKDContext* const ctx = &suite->host.context;
	const SKDIRInstantiateOptions options = skd_ir_instantiate_default_options();
	const SKDIRFeatures none = { SKD_NULLPTR, 0 };
	const SKDIROperand global = skd_ir_literal(1);
	SKDIRModule module;
	SKDIRBuilder b;
	skd_ir_module_init(&module, ctx);
	const SKDType* const u32 = &SKD_TYPE_U32;
	const SKDType* const b32 = &SKD_TYPE_B32;
	const SKDType* const array = verify_sequential(&module, ctx, SKD_TYPE_KIND_ARRAY, u32, 4);
	const SKDType* const table = verify_reference(&module, ctx, array, SKD_SPACE_CONSTANT);
	const SKDType* const cell = verify_reference(&module, ctx, u32, SKD_SPACE_CONSTANT);
	const SKDType* const slot = verify_reference(&module, ctx, u32, SKD_SPACE_STORAGE);
	SKDBool ok = verify_compute(&b, &module, ctx, verify_buffer(&module, ctx, u32)) != SKD_NULLPTR;
	if (ok) {
		skd_ir_constant_define(&b, SKD_STRING("table"), array, TABLE, SKD_COUNTOF(TABLE));
		const SKDIROperand base = skd_ir_build_value(&b, SKD_IR_GLOBAL, table, &global, 1);
		const SKDIROperand at = skd_ir_build_binary(&b, SKD_IR_ACCESS, cell, base,
			skd_ir_literal(index));
		const SKDIROperand read = skd_ir_build_unary(&b, SKD_IR_LOAD, u32, at);
		const SKDIROperand pair[2] = { read, skd_ir_build_u32(&b, 2) };
		const SKDIROperand over = skd_ir_build_typed(&b, SKD_IR_UGT, b32, u32, pair, 2);
		const SKDUint32 then = skd_ir_build_if_const(&b, over);
		skd_ir_block_begin(&b, then);
		const SKDIROperand o[2] = {
			skd_ir_build_binary(&b, SKD_IR_ACCESS, slot, skd_ir_value(1), skd_ir_literal(0)),
			skd_ir_build_u32(&b, 7)
		};
		skd_ir_build(&b, SKD_IR_STORE, o, 2, SKD_NULLPTR, 0);
		skd_ir_build_terminator(&b, SKD_IR_YIELD, SKD_NULLPTR, 0);
		skd_ir_block_end(&b);
		skd_ir_block_begin(&b, then + 1);
		skd_ir_build_terminator(&b, SKD_IR_YIELD, SKD_NULLPTR, 0);
		skd_ir_block_end(&b);
		ok = verify_finish(&b);
	}
	suite_clear_diagnostics(suite);
	const SKDStatus status = ok ? skd_ir_instantiate(&options, &module, ctx) : SKD_STATUS_INVALID;
	if (skd_string_length(message) != 0) {
		ok = ok && status != SKD_STATUS_OK && suite_reported(suite, message);
	} else {
		const SKDString name = SKD_STRING("main");
		const SKDIRFunction* const f = suite_function(module.functions, name, SKD_NULLPTR);
		ok = ok && status == SKD_STATUS_OK && skd_ir_verify(&module, ctx) == SKD_STATUS_OK
		  && (verify_first(f, SKD_IR_STORE) != SKD_NULLPTR) == stores;
	}
	skd_ir_module_fini(&module);
	const SKDString want = skd_string_length(message) != 0 ? message : SKD_STRING("no error");
	return verify_clear_passed(suite, ok)
	    || suite_fail(suite, "table at index {}: wanted '{}'", index, want);
}

static SKDBool verify_aliased_record(Suite* suite, const SKDIRModule* source) {
	static const SKDString MESSAGE = SKD_STRING_INIT("the IR image is damaged");
	SKDContext* const ctx = &suite->host.context;
	SKDIRModule module;
	SKDString bytes;
	SKDUint64 total = 0;
	SKDUint64 functions = 0;
	SKDLength at = 0;
	if (suite_write_image(suite, source, &bytes) != SKD_STATUS_OK) {
		return false;
	}
	SKDUint64 last = 0;
	skd_memory_copy(&total, skd_slice_data(bytes) + VERIFY_TOTAL_AT, sizeof total);
	const SKDLength header = skd_string_length(bytes) - (SKDLength)total;
	skd_memory_copy(&functions, skd_slice_data(bytes) + header - 48, sizeof functions);
	skd_ir_module_init(&module, ctx);
	if (bytecode_read_memory(&module, bytes, ctx) == SKD_STATUS_OK) {
		const SKDString name = SKD_STRING("paint");
		const SKDIRFunction* const fn = suite_function(module.functions, name, SKD_NULLPTR);
		const SKDUint8* const base = (const SKDUint8*)skd_slice_data(module.functions) - functions;
		for skd_slice_each(const SKDIRValueInfo, value, fn->values) {
			const SKDUint8* const inst = (const SKDUint8*)value->def;
			last = inst && (SKDUint64)(inst - base) > last ? (SKDUint64)(inst - base) : last;
		}
		for (SKDLength n = skd_slice_length(fn->values), i = 0; at == 0 && i < n; i++) {
			const SKDIRValueInfo* const info = skd_slice_addr(fn->values, i);
			const SKDUint8* const inst = (const SKDUint8*)info->def;
			if (inst && (SKDUint64)(inst - base) != last) {
				at = header + (SKDLength)((const SKDUint8*)&info->def - base);
			}
		}
	}
	skd_ir_module_fini(&module);
	SKDBool ok = at != 0;
	if (ok) {
		skd_memory_copy(skd_slice_data(bytes) + at, &last, sizeof last);
	}
	for (int run = 0; ok && run < 8; run++) {
		suite_clear_diagnostics(suite);
		skd_ir_module_init(&module, ctx);
		if (bytecode_read_memory(&module, bytes, ctx) == SKD_STATUS_OK) {
			skd_ir_verify(&module, ctx);
		}
		ok = suite_reported(suite, MESSAGE);
		skd_ir_module_fini(&module);
	}
	return verify_clear_passed(suite, ok)
	    || suite_fail(suite, "a record aimed near the end: wanted '{}'", MESSAGE);
}

static SKDBool verify_edges(Suite* suite, SKDString bytes) {
	SKDContext* const ctx = &suite->host.context;
	SKDIRModule module;
	SKDOptStats stats;
	skd_ir_module_init(&module, ctx);
	SKDBool ok = bytecode_read_memory(&module, bytes, ctx) == SKD_STATUS_OK;
	for (SKDLength n = ok ? skd_slice_length(module.functions) : 0, i = 0; i < n; i++) {
		SKDIRBlock* const body = skd_ir_body(skd_slice_load(module.functions, i));
		if (body) {
			body->continues = SKD_IR_EDGES;
			body->breaks = SKD_IR_EDGES;
		}
	}
	const SKDOptOptions inlining = { SKD_OPT_INLINE };
	ok = ok && skd_ir_verify(&module, ctx) == SKD_STATUS_OK
	  && skd_opt(&inlining, &module, &stats, ctx) == SKD_STATUS_OK
	  && stats.inlined != 0
	  && skd_ir_verify(&module, ctx) == SKD_STATUS_OK;
	skd_ir_module_fini(&module);
	return ok || suite_fail(suite, "edges: wanted the inlined module to verify");
}

static const SKDType* verify_dag_type(SKDIRModule* module, SKDContext* ctx, SKDLength depth) {
	const SKDType* type = &SKD_TYPE_F32;
	for (SKDLength i = 0; type && i < depth; i++) {
		SKDString names[2] = { SKD_STRING_INIT("a"), SKD_STRING_INIT("b") };
		SKDUint8 name[2] = { (SKDUint8)('A' + i / 26), (SKDUint8)('a' + i % 26) };
		const SKDType* parts[2] = { type, type };
		const SKDStructSpec spec = {
			skd_string_make(name, 2), skd_agg(SKDTypes){ parts, 2 }, names, SKD_NULLPTR,
			skd_agg(SKDArgs){ SKD_NULLPTR, 0 }, 0, 0, SKD_LAYOUT_STD430
		};
		if (!skd_type_make_struct(&module->types, ctx, &module->arena.allocator, &spec, &type)) {
			type = SKD_NULLPTR;
		}
	}
	return type;
}

static SKDBool verify_feature(Suite* suite) {
	SKDContext* const ctx = &suite->host.context;
	SKDString names[1] = { SKD_STRING_INIT("a") };
	SKDIRModule module;
	SKDIRGlobal global;
	SKDIRGlobal* globals = &global;
	skd_ir_module_init(&module, ctx);
	skd_memory_fill(&global, 0, sizeof global);
	const SKDType* const u32 = &SKD_TYPE_U32;
	const SKDType* parts[1] = { verify_sequential(&module, ctx, SKD_TYPE_KIND_ARRAY, u32, 4) };
	const SKDStructSpec spec = {
		SKD_STRING("F"), skd_agg(SKDTypes){ parts, 1 }, names, SKD_NULLPTR,
		skd_agg(SKDArgs){ SKD_NULLPTR, 0 }, 0, SKD_STRUCT_FEATURE, SKD_LAYOUT_NONE
	};
	global.symbol.name = SKD_STRING("feat");
	if (parts[0] && !skd_type_make_struct(&module.types, ctx, &module.arena.allocator, &spec,
		&global.symbol.type))
	{
		global.symbol.type = SKD_NULLPTR;
	}
	global.symbol.file = SKD_IR_FILE_NONE;
	global.storage = SKD_IR_STORAGE_CONSTANT;
	module.globals = skd_agg(SKDIRGlobals){ &globals, 1 };
	suite_clear_diagnostics(suite);
	const SKDBool ok = global.symbol.type && skd_ir_verify(&module, ctx) == SKD_STATUS_INVALID
	                && suite_reported(suite, SKD_STRING("its type: is damaged"));
	module.globals = skd_agg(SKDIRGlobals){ SKD_NULLPTR, 0 };
	skd_ir_module_fini(&module);
	return verify_clear_passed(suite, ok)
	    || suite_fail(suite, "a feature with an array field: wanted 'its type: is damaged'");
}

static SKDBool verify_half_data(Suite* suite, SKDUint64 bits, SKDString message) {
	SKDContext* const ctx = &suite->host.context;
	SKDIRModule module;
	SKDIRGlobal global;
	SKDIRGlobal* globals = &global;
	skd_ir_module_init(&module, ctx);
	skd_memory_fill(&global, 0, sizeof global);
	global.symbol.name = SKD_STRING("half");
	global.symbol.type = &SKD_TYPE_F16;
	global.symbol.file = SKD_IR_FILE_NONE;
	global.storage = SKD_IR_STORAGE_CONSTANT;
	global.data = skd_agg(SKDIRImms){ &bits, 1 };
	module.globals = skd_agg(SKDIRGlobals){ &globals, 1 };
	suite_clear_diagnostics(suite);
	const SKDStatus status = global.symbol.type ? skd_ir_verify(&module, ctx) : SKD_STATUS_OOM;
	const SKDBool ok = skd_string_length(message) != 0
		? status == SKD_STATUS_INVALID && suite_reported(suite, message)
		: status == SKD_STATUS_OK;
	module.globals = skd_agg(SKDIRGlobals){ SKD_NULLPTR, 0 };
	skd_ir_module_fini(&module);
	return verify_clear_passed(suite, ok)
	    || suite_fail(suite, "an f16 constant of {:x}: wanted '{}'", bits,
	                  skd_string_length(message) != 0 ? message : SKD_STRING("no error"));
}

static SKDIRFunction* verify_caller(const SKDIRModule* module) {
	for skd_slice_each(SKDIRFunction* const, elem, module->templates) {
		if (skd_slice_length((*elem)->callees) != 0) {
			return *elem;
		}
	}
	return SKD_NULLPTR;
}

static SKDBool verify_callee_type(Suite* suite, SuiteModules* modules) {
	static const SKDString PATH = SKD_STRING_INIT("cases/build-value-generics.bento");
	static const SKDString MESSAGE =
		SKD_STRING_INIT("its calls of templates: include one whose type is damaged");
	SKDContext* const ctx = &suite->host.context;
	SKDIRModule* built = SKD_NULLPTR;
	SKDIRModule module;
	SKDBool ok = suite_build(suite, modules, PATH, &built) == SKD_STATUS_OK;
	skd_ir_module_init(&module, ctx);
	ok = ok && bytecode_copy(&module, built, ctx) == SKD_STATUS_OK;
	SKDIRFunction* const caller = ok ? verify_caller(&module) : SKD_NULLPTR;
	if (caller) {
		skd_slice_addr(caller->callees, 0)->type = SKD_NULLPTR;
	}
	suite_clear_diagnostics(suite);
	ok = caller && skd_ir_verify(&module, ctx) == SKD_STATUS_INVALID
	  && suite_reported(suite, MESSAGE);
	skd_ir_module_fini(&module);
	return verify_clear_passed(suite, ok)
	    || suite_fail(suite, "a template's callee with no type: wanted '{}'", MESSAGE);
}

static SKDBool verify_dag_refused(Suite* suite, SKDLength depth) {
	SKDContext* const ctx = &suite->host.context;
	SKDIRModule module;
	SKDIRBuilder b;
	skd_ir_module_init(&module, ctx);
	const SKDType* const type = verify_dag_type(&module, ctx, depth);
	const SKDIRFunction* f = SKD_NULLPTR;
	if (type) {
		const SKDType* const param = verify_buffer(&module, ctx, type);
		f = verify_compute(&b, &module, ctx, param);
	}
	const SKDBool ok = f && verify_finish(&b) && skd_ir_verify(&module, ctx) == SKD_STATUS_INVALID
	                && suite_reported(suite, SKD_STRING("its type: is damaged"));
	skd_ir_module_fini(&module);
	return verify_clear_passed(suite, ok)
	    || suite_fail(suite, "a struct DAG {} deep: wanted 'its type: is damaged'", depth);
}

static SKDBool verify_dag(Suite* suite, SKDLength depth, SKDUint32 copies) {
	static const struct {
		SKDString target;
		SKDString environment;
		SKDBool   es;
		SKDBool   limited;
	} TARGETS[] = {
		{ SKD_STRING_INIT("glsl"), SKD_STRING_INIT(""), false, false },
		{ SKD_STRING_INIT("glsl"), SKD_STRING_INIT(""), true, false },
		{ SKD_STRING_INIT("bto"), SKD_STRING_INIT(""), false, false },
		{ SKD_STRING_INIT("spirv"), SKD_STRING_INIT("vulkan1.0"), false, true },
		{ SKD_STRING_INIT("spirv"), SKD_STRING_INIT("vulkan1.3"), false, true },
		{ SKD_STRING_INIT("spirv"), SKD_STRING_INIT("opengl4.5"), false, true },
		{ SKD_STRING_INIT("dxil"), SKD_STRING_INIT(""), false, true }
	};
	SKDContext* const ctx = &suite->host.context;
	SKDIRModule module;
	SKDIRBuilder b;
	SKDBufferStream buffer;
	SKDGenOptions options = skd_gen_default_options();
	skd_ir_module_init(&module, ctx);
	const SKDType* const type = verify_dag_type(&module, ctx, depth);
	SKDBool ok = type;
	const SKDType* const pointer = verify_reference(&module, ctx, type, SKD_SPACE_STORAGE);
	const SKDIRFunction* f = SKD_NULLPTR;
	if (ok) {
		const SKDType* const param = verify_buffer(&module, ctx, type);
		f = verify_compute(&b, &module, ctx, param);
	}
	for (SKDUint32 i = 0; f && i < copies; i++) {
		const SKDIROperand r1 = skd_ir_value(1);
		const SKDIROperand zero = skd_ir_literal(0);
		const SKDIROperand from = skd_ir_build_binary(&b, SKD_IR_ACCESS, pointer, r1, zero);
		const SKDIROperand o[2] = {
			skd_ir_build_binary(&b, SKD_IR_ACCESS, pointer, r1, skd_ir_literal(i + 1)),
			skd_ir_build_unary(&b, SKD_IR_LOAD, type, from)
		};
		skd_ir_build(&b, SKD_IR_STORE, o, 2, SKD_NULLPTR, 0);
	}
	ok = f && verify_finish(&b) && skd_ir_verify(&module, ctx) == SKD_STATUS_OK;
	SKDStream* const stream = skd_acquire_scratch_stream(ctx, &buffer);
	options.entry = SKD_STRING("main");
	SKDLength i = 0;
	for (SKDLength n = SKD_COUNTOF(TARGETS); ok && i < n; i++) {
		const SKDBool refused = copies != 0 && TARGETS[i].limited;
		suite_clear_diagnostics(suite);
		options.environment = TARGETS[i].environment;
		options.es = TARGETS[i].es;
		const SKDStatus status = suite_gen(suite, &module, TARGETS[i].target, &options, stream);
		ok = refused ? suite_reported(suite, SKD_STRING("need more than")) : status == SKD_STATUS_OK;
	}
	skd_release_scratch_stream(ctx, &buffer);
	skd_ir_module_fini(&module);
	const SKDLength last = i ? i - 1 : 0;
	return verify_clear_passed(suite, ok)
	    || suite_fail(suite, "a struct DAG {} deep, copied {} times, fails on '{}' '{}'", depth,
	                  copies, TARGETS[last].target, TARGETS[last].environment);
}

static SKDBool verify_link(Suite* suite, const SKDIRModule* use, const SKDIRModule* irlink,
                           SKDIRModule* linked)
{
	const SKDIRModule* const given[3] = { use, irlink, suite_std(suite) };
	SKDLinkOptions link = skd_link_default_options();
	link.modules = skd_agg(SKDIRModules){ given, 3 };
	return given[2] && skd_link(&link, linked, &suite->host.context) == SKD_STATUS_OK;
}

static SKDBool verify_inputs(Suite* suite, SuiteModules* modules, SKDIRModule* linked,
                             SKDString* images)
{
	static const SKDString STALE = SKD_STRING_INIT("exports 'bump' for fewer stages");
	static const SKDString PATHS[4] = {
		SKD_STRING_INIT("cases/ir-constant.bento"), SKD_STRING_INIT("cases/link/old.bento"),
		SKD_STRING_INIT("cases/link/use.bento"), SKD_STRING_INIT("cases/link/new.bento")
	};
	SKDContext* const ctx = &suite->host.context;
	SKDIRModule* built[4];
	SKDIRModule stale;
	for (SKDLength i = 0; i < 4; i++) {
		if (suite_build(suite, modules, PATHS[i], &built[i]) != SKD_STATUS_OK) {
			return false;
		}
	}
	SKDBool ok = skd_ir_verify(built[0], ctx) == SKD_STATUS_OK
	          && suite_write_image(suite, built[0], &images[0]) == SKD_STATUS_OK
	          && verify_link(suite, built[2], built[1], linked)
	          && skd_ir_verify(linked, ctx) == SKD_STATUS_OK
	          && suite_write_image(suite, linked, &images[1]) == SKD_STATUS_OK;
	skd_ir_module_init(&stale, ctx);
	if (ok) {
		suite_clear_diagnostics(suite);
		ok = !verify_link(suite, built[2], built[3], &stale) && suite_reported(suite, STALE);
		ok = verify_clear_passed(suite, ok)
		  || suite_fail(suite, "use linked with the new irlink: wanted '{}'", STALE);
	}
	skd_ir_module_fini(&stale);
	return ok;
}

static SKDBool verify_uncloned(Suite* suite) {
	static const SKDString TARGETS[3] = {
		SKD_STRING_INIT("glsl"), SKD_STRING_INIT("spirv"), SKD_STRING_INIT("air")
	};
	SKDContext* const ctx = &suite->host.context;
	SKDGenOptions options = skd_gen_default_options();
	SKDIRModule module;
	SKDIRBuilder b;
	SKDStream stream;
	skd_ir_module_init(&module, ctx);
	const SKDType* const f32 = &SKD_TYPE_F32;
	const SKDType* const buffer = verify_buffer(&module, ctx, f32);
	const SKDType* parts[2] = { &SKD_TYPE_VOID, buffer };
	const SKDType* const take = verify_signature(&module, ctx, parts, 2, SKD_NULLPTR);
	const SKDIROperand call[2] = { skd_ir_literal(1), skd_ir_value(1) };
	SKDBool ok = take && verify_compute(&b, &module, ctx, buffer);
	if (ok) {
		skd_ir_build(&b, SKD_IR_CALL, call, 2, SKD_NULLPTR, 0);
		skd_ir_build_terminator(&b, SKD_IR_RETURN, SKD_NULLPTR, 0);
		skd_ir_function_end(&b);
		skd_ir_function_begin(&b, SKD_STRING("take"), take, SKD_IR_LINKAGE_INTERNAL, false);
		ok = verify_finish(&b) && skd_ir_verify(&module, ctx) == SKD_STATUS_OK;
	}
	skd_stream_init(&stream, SKD_NULLPTR, host_discard);
	for (SKDLength n = SKD_COUNTOF(TARGETS), i = 0; ok && i < n; i++) {
		suite_clear_diagnostics(suite);
		ok = suite_gen(suite, &module, TARGETS[i], &options, &stream) != SKD_STATUS_OK
		  && suite_reported(suite, SKD_STRING("was not cloned for its calls"));
	}
	skd_ir_module_fini(&module);
	return verify_clear_passed(suite, ok)
	    || suite_fail(suite, "a buffer passed to a function: wanted 'was not cloned for its calls'");
}

static SKDIROperand verify_texel(SKDIRBuilder* b, SKDIRModule* module, SKDContext* ctx,
                                 const SKDType* u32)
{
	static const SKDIRBinding IMAGE = { 0, SKD_IR_BIND_IMAGE, SKD_IR_INTERPOLATE_SMOOTH };
	const SKDType* const at = verify_sequential(module, ctx, SKD_TYPE_KIND_VECTOR, &SKD_TYPE_I32, 2);
	SKDUint64 zeros[2] = { 0, 0 };
	const SKDImageInfo info = { 2, SKD_IMAGE_STORAGE, false, false };
	const SKDType* image = SKD_NULLPTR;
	skd_type_intern_image(&module->types, ctx, u32, info, skd_arg_value(&SKD_TYPE_U32, &zeros[0], 1),
		skd_arg_value(&SKD_TYPE_U32, &zeros[1], 1), &image);
	const SKDType* const reference = image && at
		? verify_reference(module, ctx, u32, SKD_SPACE_IMAGE)
		: SKD_NULLPTR;
	if (!reference) {
		return SKD_IR_NONE;
	}
	skd_ir_global_bind(b, SKD_STRING("marks"), image, IMAGE);
	const SKDIROperand global = skd_ir_literal(1);
	const SKDIROperand origin[2] = { skd_ir_literal(0), skd_ir_literal(0) };
	const SKDIROperand operands[2] = {
		skd_ir_build_value(b, SKD_IR_GLOBAL, image, &global, 1),
		skd_ir_build_value(b, SKD_IR_CONSTRUCT, at, origin, 2)
	};
	return skd_ir_build_value(b, SKD_IR_TEXEL, reference, operands, 2);
}

static SKDBool verify_literal_case(Suite* suite, const LiteralCase* test) {
	SKDContext* const ctx = &suite->host.context;
	const SKDString name = SKD_IR_OPCODES[test->opcode].name;
	const SKDUint32 results = SKD_IR_OPCODES[test->opcode].results;
	const SKDString want = skd_string_length(test->message) != 0
		? test->message
		: SKD_STRING("no error");
	SKDIRModule module;
	SKDIRBuilder b;
	SKDIROperand operands[4];
	skd_ir_module_init(&module, ctx);
	const SKDType* const u32 = &SKD_TYPE_U32;
	const SKDType* const buffer = verify_buffer(&module, ctx, u32);
	const SKDType* const pointer = verify_reference(&module, ctx, u32, SKD_SPACE_STORAGE);
	const SKDLength first = test->space != SPACE_NONE;
	const SKDType* const local = verify_reference(&module, ctx, u32, SKD_SPACE_THREAD);
	const SKDBool built = pointer && local && verify_compute(&b, &module, ctx, buffer);
	if (built) {
		const SKDIROperand zero = skd_ir_literal(0);
		if (test->space == SPACE_STORAGE) {
			operands[0] = skd_ir_build_binary(&b, SKD_IR_ACCESS, pointer, skd_ir_value(1), zero);
		} else if (test->space == SPACE_THREAD) {
			operands[0] = skd_ir_build_typed(&b, SKD_IR_ALLOCA, local, u32, SKD_NULLPTR, 0);
		} else if (test->space == SPACE_IMAGE) {
			operands[0] = verify_texel(&b, &module, ctx, u32);
		}
		for (SKDLength n = test->n_operands, i = first; i < n; i++) {
			operands[i] = skd_ir_literal(test->literals[i - first]);
		}
		skd_ir_build(&b, test->opcode, operands, test->n_operands, &u32, results);
		skd_ir_build_terminator(&b, SKD_IR_RETURN, SKD_NULLPTR, 0);
		skd_ir_function_end(&b);
	}
	return (built && verify_expect(suite, &module, &b, true, test->message))
	    || suite_fail(suite, "{} on place {}: wanted '{}'", name, test->space, want);
}

// Make a template read from an image return two values and call it in a constant. The template
// still verifies and its instance does not.
static SKDBool verify_untrusted_instance(Suite* suite) {
	static const SKDString PATH = SKD_STRING_INIT("cases/consts.bento");
	static const SKDString SOURCE = SKD_STRING_INIT(
		"import consts;\nconst C: u32 = consts::tripled(3);\nfn main() -> u32 { return C; }\n");
	static const SKDString MESSAGE = SKD_STRING_INIT(
		"in @consts::tripled, return: has operands or results its opcode does not allow");
	SKDContext* const ctx = &suite->host.context;
	SKDIRModule* built = SKD_NULLPTR;
	SuiteModules modules;
	SKDIRModule consts;
	SKDIRModule module;
	suite_modules_init(&modules, ctx);
	skd_ir_module_init(&consts, ctx);
	skd_ir_module_init(&module, ctx);
	SKDBool ok = suite_build(suite, &modules, PATH, &built) == SKD_STATUS_OK
	          && bytecode_copy(&consts, built, ctx) == SKD_STATUS_OK;
	SKDIRFunction* const tripled = ok
		? suite_function(consts.templates, SKD_STRING("tripled"), SKD_NULLPTR)
		: SKD_NULLPTR;
	const SKDIRInsts insts = tripled ? skd_ir_body(tripled)->insts : skd_agg(SKDIRInsts){ 0, 0 };
	SKDIRSlot* const tail = skd_slice_length(insts) != 0
		? skd_slice_addr(insts, skd_slice_length(insts) - 1)
		: SKD_NULLPTR;
	if (tail) {
		const SKDIROperand twice[2] = { skd_ir_operand(tail->inst, 0), skd_ir_operand(tail->inst, 0) };
		skd_ir_rebuild(&consts, ctx, tripled, tail, SKD_IR_RETURN, twice, 2);
	}
	ok = tail && skd_ir_verify(&consts, ctx) == SKD_STATUS_OK;
	if (ok) {
		const SKDIRModule* const imports[1] = { &consts };
		const SKDIRModules given = { imports, 1 };
		suite_clear_diagnostics(suite);
		ok = suite_sema(SKD_STRING("instance.bento"), SOURCE, given, &module, ctx) != SKD_STATUS_OK
		  && suite_reported(suite, MESSAGE);
	}
	skd_ir_module_fini(&module);
	skd_ir_module_fini(&consts);
	suite_modules_fini(&modules);
	return verify_clear_passed(suite, ok)
	    || suite_fail(suite, "an instance of a damaged template: wanted '{}'", MESSAGE);
}

// Arrays of 0 values are unsized and only allowed behind references.
static SKDBool verify_unsized(Suite* suite, SKDUint64 count, SKDString message) {
	SKDContext* const ctx = &suite->host.context;
	SKDIRModule module;
	SKDIRBuilder b;
	skd_ir_module_init(&module, ctx);
	const SKDType* const u32 = &SKD_TYPE_U32;
	const SKDType* parts[1] = { &SKD_TYPE_VOID };
	const SKDType* const fn = verify_signature(&module, ctx, parts, 1, SKD_NULLPTR);
	const SKDType* const values = verify_sequential(&module, ctx, SKD_TYPE_KIND_ARRAY, u32, count);
	skd_ir_builder_init(&b, &module, ctx);
	if (fn && values) {
		skd_ir_function_begin(&b, SKD_STRING("unused"), fn, SKD_IR_LINKAGE_INTERNAL, false);
		skd_ir_build_value(&b, SKD_IR_UNDEF, values, SKD_NULLPTR, 0);
		skd_ir_build_terminator(&b, SKD_IR_RETURN, SKD_NULLPTR, 0);
		skd_ir_function_end(&b);
	}
	const SKDString want = skd_string_length(message) != 0 ? message : SKD_STRING("no error");
	return verify_expect(suite, &module, &b, fn && values, message)
	    || suite_fail(suite, "an undef of {} values: wanted '{}'", count, want);
}

static SKDBool verify_more_inputs(Suite* suite, SuiteModules* modules, SKDString* images) {
	static const SKDString PATHS[3] = {
		SKD_STRING_INIT("cases/build-const-fn.bento"), SKD_STRING_INIT("cases/build-const-for.bento"),
		SKD_STRING_INIT("cases/build-value-generics.bento")
	};
	const SKDIRModule* const std = suite_std(suite);
	for (SKDLength i = 0; i < 3; i++) {
		SKDIRModule* built = SKD_NULLPTR;
		if (suite_build(suite, modules, PATHS[i], &built) != SKD_STATUS_OK
		 || suite_write_image(suite, built, &images[i]) != SKD_STATUS_OK)
		{
			return false;
		}
	}
	return std && suite_write_image(suite, std, &images[3]) == SKD_STATUS_OK;
}

static SKDBool verify_test(Suite* suite) {
	SuiteModules modules;
	SKDString images[6];
	suite_modules_init(&modules, &suite->host.context);
	SKDBool ok = verify_inputs(suite, &modules, &modules.linked, images)
	          && verify_more_inputs(suite, &modules, images + 2);
	for (SKDLength i = 0; ok && i < SKD_COUNTOF(images); i++) {
		ok = verify_check(suite, images[i], SKD_NULLPTR);
	}
	for (SKDLength n = SKD_COUNTOF(VERIFY_MUTATIONS), i = 0; ok && i < n; i++) {
		ok = verify_check(suite, images[VERIFY_MUTATIONS[i].module], &VERIFY_MUTATIONS[i]);
	}
	for (SKDLength n = SKD_COUNTOF(VERIFY_LITERAL_CASES), i = 0; ok && i < n; i++) {
		ok = verify_literal_case(suite, &VERIFY_LITERAL_CASES[i]);
	}
	ok = ok && verify_deep(suite, SKD_TYPE_DEPTH - 1, SKD_STRING(""))
	  && verify_deep(suite, SKD_TYPE_DEPTH, SKD_STRING("the IR image is damaged"))
	  && verify_fold(suite, LANES) && verify_fold(suite, SELECT) && verify_fold(suite, LOGIC)
	  && verify_table(suite, 0, false, SKD_STRING(""))
	  && verify_table(suite, 3, true, SKD_STRING(""))
	  && verify_table(suite, 4, false, SKD_STRING("out of range index"))
	  && verify_aliased_record(suite, &modules.modules[0]) && verify_edges(suite, images[0])
	  && verify_dag_refused(suite, 48) && verify_dag(suite, 29, 0) && verify_dag(suite, 16, 8)
	  && verify_generic(suite) && verify_feature(suite) && verify_callee_type(suite, &modules)
	  && verify_half_data(suite, skd_f32_bits(0.1f),
	                      SKD_STRING("its data: doesn't fit its type and storage"))
	  && verify_half_data(suite, skd_const_round(&SKD_TYPE_F16, skd_f32_bits(0.1f)), SKD_STRING(""))
	  && verify_uncloned(suite)
	  && verify_pick(suite, SKD_OPERATOR_ADD, skd_ir_value(1), SKD_STRING(""))
	  && verify_pick(suite, SKD_OPERATOR_NONE, skd_ir_value(1),
	                 SKD_STRING("has operands or results its opcode does not allow"))
	  && verify_pick(suite, 0xffff, skd_ir_value(1),
	                 SKD_STRING("has operands or results its opcode does not allow"))
	  && verify_pick(suite, SKD_OPERATOR_ADD, verify_wide_one(),
	                 SKD_STRING("has operands or results its opcode does not allow"))
	  && verify_abs_diff(suite, SKD_SCALAR_KIND_UINT, SKD_STRING(""))
	  && verify_abs_diff(suite, SKD_SCALAR_KIND_SINT,
	                     SKD_STRING("has operands or results its opcode does not allow"))
	  && verify_cast(suite, SKD_IR_CONVERT, SKD_SCALAR_KIND_UINT, SKD_SCALAR_KIND_FLOAT,
	                 SKD_STRING(""))
	  && verify_cast(suite, SKD_IR_CONVERT, SKD_SCALAR_KIND_BOOL, SKD_SCALAR_KIND_UINT,
	                 SKD_STRING("convert: has operands or results its opcode does not allow"))
	  && verify_cast(suite, SKD_IR_CONVERT, SKD_SCALAR_KIND_UINT, SKD_SCALAR_KIND_BOOL,
	                 SKD_STRING("convert: has operands or results its opcode does not allow"))
	  && verify_cast(suite, SKD_IR_CONVERT, SKD_SCALAR_KIND_FLOAT, SKD_SCALAR_KIND_BOOL,
	                 SKD_STRING("convert: has operands or results its opcode does not allow"))
	  && verify_cast(suite, SKD_IR_BITCAST, SKD_SCALAR_KIND_UINT, SKD_SCALAR_KIND_FLOAT,
	                 SKD_STRING(""))
	  && verify_cast(suite, SKD_IR_BITCAST, SKD_SCALAR_KIND_BOOL, SKD_SCALAR_KIND_UINT,
	                 SKD_STRING("bitcast: has operands or results its opcode does not allow"))
	  && verify_kind_parts(suite, SKD_TYPE_KIND_SCALAR)
	  && verify_kind_parts(suite, SKD_TYPE_KIND_ENUM)
	  && verify_kind_parts(suite, SKD_TYPE_KIND_VECTOR)
	  && verify_kind_parts(suite, SKD_TYPE_KIND_ARRAY)
	  && verify_untrusted_instance(suite)
	  && verify_unsized(suite, 4, SKD_STRING(""))
	  && verify_unsized(suite, 0,
	                    SKD_STRING("undef: has operands or results its opcode does not allow"))
	  && verify_classify(suite, false, SKD_STRING(""))
	  && verify_classify(suite, true,
	                     SKD_STRING("isnormal: has operands or results its opcode does not allow"));
	suite_modules_fini(&modules);
	return ok;
}

const Cmd CMD_VERIFY = { SKD_STRING_INIT("verify"), verify_test };
