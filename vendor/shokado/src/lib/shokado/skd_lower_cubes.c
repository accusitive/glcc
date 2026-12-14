#include "skd_gen.h"
#include "skd_context.h"
#include "skd_type.h"

typedef struct SKDLowerCubes SKDLowerCubes;

struct SKDLowerCubes {
	SKDIRPass              pass;
	SKDTable               seen;
	SKDVec(const SKDType*) types;
};

static SKDBool skd_lower_cubes_is(const SKDType* type) {
	return skd_type_is_image(type) && skd_type_is_cube(type);
}

static const SKDType* skd_lower_cubes_type(SKDLowerCubes* cubes, const SKDType* type) {
	SKDIRPass* const pass = &cubes->pass;
	SKDContext* const ctx = pass->ctx;
	SKDTypeTable* const table = &pass->module->types;
	const SKDLength n_parts = skd_type_part_count(type);
	const SKDLength n_args = skd_type_arg_count(type);
	const SKDBool cube = skd_lower_cubes_is(type);
	SKDUint32 id = 0;
	if (type->kind == SKD_TYPE_KIND_STRUCT || (n_parts == 0 && n_args == 0)) {
		return type;
	} else if (skd_table_find_key(&cubes->seen, skd_hash_key(type), &id)) {
		return cubes->types[id];
	}
	SKDArena* const scratch = skd_acquire_scratch(ctx);
	const SKDType** const parts =
		SKD_ALLOC_ARRAY(ctx, &scratch->allocator, const SKDType*, n_parts, false);
	SKDArg* const args = SKD_ALLOC_ARRAY(ctx, &scratch->allocator, SKDArg, n_args, false);
	SKDBool changed = cube;
	const SKDType* lowered = type;
	for (SKDLength i = 0; i < n_parts; i++) {
		const SKDType* const part = skd_type_part(type, i);
		parts[i] = skd_lower_cubes_type(cubes, part);
		changed |= parts[i] != part;
	}
	for (SKDLength i = 0; i < n_args; i++) {
		const SKDArg arg = skd_type_arg(type, i);
		args[i] = arg;
		if (!skd_arg_has_value(arg)) {
			args[i].type = skd_lower_cubes_type(cubes, arg.type);
		}
		changed |= args[i].type != arg.type;
	}
	if (cube) {
		const SKDTypeImage* const img = skd_type_as_image(type);
		const SKDUint64 faces = skd_type_is_layered(img) ? 6 * skd_arg_count(args[0]) : 6;
		const SKDImageInfo info = {
			2, (SKDImageKind)img->image_kind, true, skd_type_is_multisampled(img)
		};
		skd_type_intern_image(table, ctx, parts[0], info, skd_arg_value(&SKD_TYPE_U32, &faces, 1),
			args[1], &lowered);
	} else if (changed) {
		switch (type->kind) {
		case SKD_TYPE_KIND_ARRAY: case SKD_TYPE_KIND_VECTOR: case SKD_TYPE_KIND_MATRIX:
			skd_type_intern_counted(table, ctx, (SKDTypeKind)type->kind, parts[0], args[0], &lowered);
			break;
		case SKD_TYPE_KIND_TABLE:
			skd_type_intern_table(table, ctx, parts[0], parts[1], &lowered);
			break;
		case SKD_TYPE_KIND_REF:
			skd_type_intern_ref_in(table, ctx, parts[0], parts[1], &lowered);
			break;
		case SKD_TYPE_KIND_TUPLE:
			skd_type_intern_tuple(table, ctx, parts, n_parts, &lowered);
			break;
		case SKD_TYPE_KIND_FN:
			skd_type_intern_fn(table, ctx, parts[0], skd_type_as_fn(type)->name,
				skd_agg(SKDArgs){ args, n_args }, &lowered);
			break;
		case SKD_TYPE_KIND_SIG: {
			const SKDTypeSig* const s = skd_type_as_sig(type);
			const SKDSigSpec spec = {
				parts[0], skd_agg(SKDTypes){ parts + 1, n_parts - 1 }, skd_agg(SKDArgs){ args, n_args },
				s->consts, s->implicits, s->contexts, skd_type_is_const_fn(s)
			};
			skd_type_make_sig(table, ctx, &spec, &lowered);
			break;
		}
		default: break;
		}
	}
	skd_release_scratch(ctx, scratch);
	id = (SKDUint32)skd_vec_length(cubes->types);
	skd_table_insert(ctx, &cubes->seen, skd_hash_key(type), id);
	skd_vec_push(ctx, cubes->types, lowered);
	return lowered;
}

static void skd_lower_cubes_visit(SKDIRPass* pass, SKDIRBlock* block, SKDLength at) {
	SKDIRSlot* const slot = skd_slice_addr(block->insts, at);
	const SKDIRInst* const inst = slot->inst;
	const SKDType* const image = skd_ir_opcode(inst) == SKD_IR_QUERYSIZE
		? skd_ir_edit_operand_type(&pass->editor, inst, 0)
		: SKD_NULLPTR;
	if (!image || !skd_lower_cubes_is(image)) {
		return;
	}
	const SKDLowerPlace here = { block, at };
	const SKDIROperand base = skd_ir_operand(inst, 0);
	const SKDType* const vector = skd_lower_intern_vector(pass, SKD_TYPE_U32_.scalar, 3);
	const SKDIROperand size = skd_lower_insert(pass, here, SKD_IR_QUERYSIZE, vector, &base, 1);
	const SKDIROperand lane[2] = { size, skd_ir_literal(2) };
	const SKDIROperand pick[2] = { size, skd_ir_literal(1u << 2) };
	if (!skd_type_is_layered(image)) {
		skd_lower_rebuild(pass, slot, SKD_IR_SHUFFLE, pick, 2);
		return;
	}
	const SKDIROperand layers = skd_lower_insert(pass, here, SKD_IR_EXTRACT, &SKD_TYPE_U32, lane, 2);
	const SKDIROperand split[2] = { layers, skd_ir_literal(6) };
	const SKDIROperand n_cubes = skd_lower_insert(pass, here, SKD_IR_UDIV, &SKD_TYPE_U32, split, 2);
	const SKDIROperand put[3] = { size, n_cubes, skd_ir_literal(2) };
	skd_lower_rebuild(pass, slot, SKD_IR_INSERT, put, 3);
}

SKD_LOWER_EACH(cubes)

static void skd_lower_cubes_retype(SKDLowerCubes* cubes, SKDIRFunction* fn) {
	SKDIRModule* const module = cubes->pass.module;
	fn->symbol.type = skd_lower_cubes_type(cubes, fn->symbol.type);
	if (fn->instance) {
		fn->instance = skd_lower_cubes_type(cubes, fn->instance);
	}
	for (SKDLength n = skd_slice_length(fn->values), i = 1; i < n; i++) {
		SKDIRValueInfo* const info = skd_slice_addr(fn->values, i);
		info->type = skd_lower_cubes_type(cubes, info->type);
	}
	for skd_slice_each(SKDIRBlock* const, block, fn->blocks) {
		for skd_slice_each(SKDIRSlot, slot, (*block)->insts) {
			SKDIRInst* const inst = slot->inst;
			if (!skd_ir_names_type(skd_ir_opcode(inst))) {
				continue;
			}
			const SKDType* const type = skd_slice_load(module->named, skd_ir_index(inst, 0));
			const SKDType* const lowered = skd_lower_cubes_type(cubes, type);
			if (lowered != type) {
				SKDUint32 type_id = 0;
				skd_ir_name_type(module, cubes->pass.ctx, lowered, &type_id);
				skd_ir_store_operand(inst, 0, skd_ir_literal(type_id));
			}
		}
	}
}

static void skd_lower_cubes_init(SKDLowerCubes* cubes, SKDIRModule* module, SKDContext* ctx) {
	skd_memory_fill(cubes, 0, sizeof *cubes);
	skd_ir_pass_init(&cubes->pass, module, ctx);
	cubes->pass.concrete = true;
	cubes->seen = skd_acquire_scratch_table(ctx);
	cubes->types = skd_acquire_scratch_vec(ctx, const SKDType*, 8);
}

static void skd_lower_cubes_fini(SKDLowerCubes* cubes) {
	skd_release_scratch_vec(cubes->pass.ctx, cubes->types);
	skd_release_scratch_table(cubes->pass.ctx, &cubes->seen);
	skd_ir_pass_fini(&cubes->pass);
}

static SKDBool skd_lower_cubes_any(const SKDIRModule* module) {
	for skd_vec_each(const SKDType* const, type, module->types.types.keys) {
		if (skd_lower_cubes_is(*type)) {
			return true;
		}
	}
	return false;
}

void skd_lower_cubes(SKDIRModule* module, SKDLowerFlags flags, SKDContext* ctx) {
	(void)flags;
	SKDLowerCubes cubes;
	if (!skd_lower_cubes_any(module)) {
		return;
	}
	skd_lower_cubes_init(&cubes, module, ctx);
	skd_ir_pass_run(&cubes.pass, skd_lower_cubes_function);
	for skd_slice_each(SKDIRGlobal* const, global, module->globals) {
		(*global)->symbol.type = skd_lower_cubes_type(&cubes, (*global)->symbol.type);
	}
	for skd_slice_each(SKDIRFunction* const, fn, module->functions) {
		skd_lower_cubes_retype(&cubes, *fn);
	}
	skd_lower_cubes_fini(&cubes);
}
