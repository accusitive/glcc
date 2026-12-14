#include "skd_gen.h"
#include "skd_context.h"
#include "skd_ir.h"
#include "skd_type.h"
#include "skd_fmt.h"
#include "skd_math.h"
#include "skd_stream.h"
#include "skd_system.h"
#include "skd_table.h"

typedef struct SKDGenBTO      SKDGenBTO;
typedef struct SKDGenBTOPatch SKDGenBTOPatch;
typedef struct SKDGenBTOLoop  SKDGenBTOLoop;

// Patch for a PHI operand defined later in the loop body.
struct SKDGenBTOPatch {
	SKDIRValue phi;
	SKDUint32  operand;
	SKDIRValue value;
};

// Edges of a loop are numbered by the builder as they are built. Counts follow the builder. An
// explicit number is only given where a pass left a gap.
struct SKDGenBTOLoop {
	SKDUint32 continues;
	SKDUint32 breaks;
};

struct SKDGenBTO {
	SKDGenerator           base;
	SKDSet(const SKDType*) types;   // backed by a scratch arena of the context
	SKDBitset              defined; // one per value of the function being written, backed by a scratch arena of the context
	SKDBitset              used;    // one per value, set when read, backed by a scratch arena of the context
	SKDVec(SKDGenBTOPatch) patches; // backed by a scratch arena of the context
	SKDVec(SKDGenBTOLoop)  loops;   // loops around the code being written, backed by a scratch arena of the context
	SKDUint32              nests;
	SKDUint32              depth;
	SKDLocation            location;
};

static const SKDString SKD_GEN_BTO_OPCODES[] = {
#define SKD(name, ...) SKD_STRING_INIT("SKD_IR_" #name),
#include "tab/ir_opcode.inl"
};

static const SKDString SKD_GEN_BTO_STAGES[] = {
#define SKD(name, ...) SKD_STRING_INIT("SKD_IR_STAGE_" #name),
#include "tab/ir_stage.inl"
};

static const SKDString SKD_GEN_BTO_BINDS[] = {
#define SKD(name, ...) SKD_STRING_INIT("SKD_IR_BIND_" #name),
#include "tab/ir_bind.inl"
};

static const SKDString SKD_GEN_BTO_MODES[] = {
	SKD_STRING_INIT("SKD_IR_MODE_EARLY_DEPTH"), SKD_STRING_INIT("SKD_IR_MODE_DEPTH_GREATER"),
	SKD_STRING_INIT("SKD_IR_MODE_DEPTH_LESS")
};

static const SKDString SKD_GEN_BTO_INTERPOLATES[] = {
#define SKD(name, ...) SKD_STRING_INIT("SKD_IR_INTERPOLATE_" #name),
#include "tab/ir_interpolate.inl"
};

static const SKDString SKD_GEN_BTO_SAMPLINGS[] = {
#define SKD(name, ...) SKD_STRING_INIT("SKD_IR_SAMPLING_" #name),
#include "tab/ir_sampling.inl"
};

static const SKDString SKD_GEN_BTO_SCALARS[] = {
#define SKD(name, ...) SKD_STRING_INIT("SKD_SCALAR_KIND_" #name),
#include "tab/scalar_kind.inl"
};

static const SKDString SKD_GEN_BTO_KINDS[] = {
#define SKD(name, ...) SKD_STRING_INIT("SKD_TYPE_KIND_" #name),
#include "tab/type_kind.inl"
};

static const SKDString SKD_GEN_BTO_IMAGES[] = {
#define SKD(name, ...) SKD_STRING_INIT("SKD_IMAGE_" #name),
#include "tab/image_kind.inl"
};

static const SKDString SKD_GEN_BTO_BOUNDS[] = {
#define SKD(name, ...) SKD_STRING_INIT("SKD_BOUND_" #name),
#include "tab/bound.inl"
};

static const SKDString SKD_GEN_BTO_SPACES[] = {
#define SKD(name, ...) SKD_STRING_INIT("SKD_SPACE_" #name),
#include "tab/space.inl"
};

static const SKDString SKD_GEN_BTO_LINKAGES[] = {
#define SKD(name, ...) SKD_STRING_INIT("SKD_IR_LINKAGE_" #name),
#include "tab/ir_linkage.inl"
};

static const SKDString SKD_GEN_BTO_INLINES[] = {
#define SKD(name, ...) SKD_STRING_INIT("SKD_IR_INLINE_" #name),
#include "tab/ir_inline.inl"
};

static const SKDString SKD_GEN_BTO_STORAGES[] = {
#define SKD(name, ...) SKD_STRING_INIT("SKD_IR_STORAGE_" #name),
#include "tab/ir_storage.inl"
};

static const SKDString SKD_GEN_BTO_SCOPES[] = {
#define SKD(name, ...) SKD_STRING_INIT("SKD_IR_SCOPE_" #name),
#include "tab/ir_scope.inl"
};

static SKDStream* skd_gen_bto_indent(const SKDGenBTO* gen) {
	SKDStream* const stream = gen->base.stream;
	skd_stream_print_repeat(stream, '\t', gen->depth);
	return stream;
}

#define skd_gen_bto_line(gen, ...) skd_fmt(skd_gen_bto_indent(gen), __VA_ARGS__)

#define skd_gen_bto_print_named(gen, text, name) \
	skd_gen_bto_print_named_((gen), SKD_STRING(text), (name))

// Print the start of a line up to the quoted name. The rest of the line is left to the caller.
static SKDStream* skd_gen_bto_print_named_(const SKDGenBTO* gen, SKDString text, SKDString name) {
	skd_stream_print(skd_gen_bto_indent(gen), text);
	return skd_stream_print_quoted(gen->base.stream, name);
}

static void skd_gen_bto_open(SKDGenBTO* gen) {
	skd_gen_bto_line(gen, "{{\n");
	gen->depth++;
}

static void skd_gen_bto_close(SKDGenBTO* gen) {
	gen->depth--;
	skd_gen_bto_line(gen, "}}\n");
}

static SKDUint32 skd_gen_bto_index(const SKDGenBTO* gen, const SKDType* type) {
	SKDUint32 index = 0;
	skd_set_find(skd_pointer, &gen->types, type, &index);
	return index;
}

#define skd_gen_bto_list_of(count, name) \
	(count != 0 ? SKD_STRING(name) : SKD_STRING("SKD_NULLPTR"))

#define skd_gen_bto_clone_string(gen, name, ...) \
	(skd_fmt(skd_gen_bto_clone_string_((gen), (name)), __VA_ARGS__), \
		skd_fmt((gen)->base.stream, ", a, s.buffer, s.length)) {{ return false; }}\n"))

static SKDStream* skd_gen_bto_clone_string_(const SKDGenBTO* gen, SKDString name) {
	skd_fmt(skd_gen_bto_print_named(gen, "s = SKD_STRING(", name), ");\n");
	skd_stream_print(skd_gen_bto_indent(gen), SKD_STRING("if (!skd_slice_new(ctx, &"));
	return gen->base.stream;
}

static void skd_gen_bto_ranges(SKDGenBTO* gen, SKDRanges ranges) {
	skd_gen_bto_line(gen, "SKDRange R[{}];\n", (SKDUint64)SKD_MAX(skd_slice_length(ranges), 1));
	for skd_slice_enumerate(i, ranges) {
		const SKDRange* const range = skd_slice_addr(ranges, i);
		skd_gen_bto_line(gen, "R[{}].low = {}ull;\n", i, range->low);
		skd_gen_bto_line(gen, "R[{}].high = {}ull;\n", i, range->high);
	}
}

static void skd_gen_bto_write_args(SKDGenBTO* gen, const SKDType* type, SKDLength count) {
	SKDStream* const stream = gen->base.stream;
	if (count == 0) {
		return;
	}
	skd_gen_bto_line(gen, "SKDArg A[{}];\n", (SKDUint64)count);
	for (SKDLength i = 0; i < count; i++) {
		const SKDArg arg = skd_type_arg(type, i);
		const SKDValues value = arg.value;
		const SKDUint64 length = (SKDUint64)skd_slice_length(value);
		skd_gen_bto_line(gen, "A[{}].type = T[{}];\n", i, skd_gen_bto_index(gen, arg.type));
		if (length == 0) {
			skd_gen_bto_line(gen, "A[{}].value.buffer = SKD_NULLPTR;\n", i);
		} else {
			skd_gen_bto_line(gen, "static const SKDUint64 V{}[{}] = {{", i, length);
			for (SKDLength j = 0; j < length; j++) {
				const SKDString comma = j != 0 ? SKD_STRING(", ") : SKD_STRING(" ");
				skd_fmt(stream, "{}{}ull", comma, skd_slice_load(value, j));
			}
			skd_fmt(stream, " }};\n");
			skd_gen_bto_line(gen, "A[{}].value.buffer = V{};\n", i, i);
		}
		skd_gen_bto_line(gen, "A[{}].value.length = {};\n", i, length);
	}
}

// Write a type once, after every type it is made of.
static void skd_gen_bto_add_type(SKDGenBTO* gen, const SKDType* type) {
	const SKDLength count = skd_type_part_count(type);
	const SKDLength n_args = skd_type_arg_count(type);
	SKDUint32 index = 0;
	if (skd_set_find(skd_pointer, &gen->types, type, &index)) {
		return;
	}
	for (SKDLength i = 0; i < count; i++) {
		skd_gen_bto_add_type(gen, skd_type_part(type, i));
	}
	for (SKDLength i = 0; i < n_args; i++) {
		skd_gen_bto_add_type(gen, skd_type_arg(type, i).type);
	}
	index = (SKDUint32)skd_vec_length(gen->types.keys);
	skd_set_insert(gen->base.ctx, skd_pointer, &gen->types, type);
	if (type->kind == SKD_TYPE_KIND_SCALAR) {
		const SKDScalarType scalar = skd_type_scalar_of(type);
		skd_gen_bto_line(gen, "T[{}] = skd_type_scalar({}, {});\n", index,
			SKD_GEN_BTO_SCALARS[scalar.kind], scalar.bits);
		return;
	} else if (type->kind == SKD_TYPE_KIND_SPACE) {
		skd_gen_bto_line(gen, "T[{}] = skd_type_space({});\n", index,
			SKD_GEN_BTO_SPACES[skd_type_as_space(type)->space]);
		return;
	} else if (type->kind == SKD_TYPE_KIND_SAMPLER) {
		skd_gen_bto_line(gen, "T[{}] = skd_type_sampler();\n", index);
		return;
	} else if (skd_type_is_void(type)) {
		skd_gen_bto_line(gen, "T[{}] = skd_type_void();\n", index);
		return;
	}
	skd_gen_bto_open(gen);
	if (count != 0) {
		skd_gen_bto_line(gen, "const SKDType* P[{}];\n", (SKDUint64)count);
	}
	for (SKDLength i = 0; i < count; i++) {
		skd_gen_bto_line(gen, "P[{}] = T[{}];\n", i, skd_gen_bto_index(gen, skd_type_part(type, i)));
	}
	skd_gen_bto_write_args(gen, type, n_args);
	const SKDString list = skd_gen_bto_list_of(count, "P");
	const SKDString alist = skd_gen_bto_list_of(n_args, "A");
	switch (type->kind) {
	case SKD_TYPE_KIND_VECTOR: case SKD_TYPE_KIND_MATRIX: case SKD_TYPE_KIND_ARRAY:
		skd_gen_bto_line(gen,
			"if (!skd_type_intern_counted(&module->types, ctx, {}, P[0], A[0], &T[{}]))"
			" {{ return false; }}\n",
			SKD_GEN_BTO_KINDS[type->kind], index);
		break;
	case SKD_TYPE_KIND_TABLE:
		skd_gen_bto_line(gen,
			"if (!skd_type_intern_table(&module->types, ctx, P[0], P[1], &T[{}]))"
			" {{ return false; }}\n",
			index);
		break;
	case SKD_TYPE_KIND_REF:
		skd_gen_bto_line(gen,
			"if (!skd_type_intern_ref_in(&module->types, ctx, P[0], P[1], &T[{}]))"
			" {{ return false; }}\n",
			index);
		break;
	case SKD_TYPE_KIND_TUPLE:
		skd_gen_bto_line(gen,
			"if (!skd_type_intern_tuple(&module->types, ctx, {}, {}, &T[{}]))"
			" {{ return false; }}\n",
			list, count, index);
		break;
	case SKD_TYPE_KIND_IMAGE: {
		const SKDTypeImage* const img = skd_type_as_image(type);
		skd_gen_bto_line(gen, "SKDImageInfo info = {{ {}, {}, {}, {} }};\n",
			(SKDUint32)img->dimensions, SKD_GEN_BTO_IMAGES[img->image_kind],
			skd_type_is_layered(img), skd_type_is_multisampled(img));
		skd_gen_bto_line(gen,
			"if (!skd_type_intern_image(&module->types, ctx, P[0], info, A[0], A[1], &T[{}]))"
			" {{ return false; }}\n",
			index);
		break;
	}
	case SKD_TYPE_KIND_PARAM: {
		const SKDTypeParam* const p = skd_type_as_param(type);
		const SKDRanges values = skd_type_param_values(p);
		skd_gen_bto_clone_string(gen, p->name, "s");
		skd_gen_bto_ranges(gen, values);
		skd_gen_bto_line(gen, "SKDRanges V = {{ R, {} }};\n", skd_slice_length(values));
		skd_gen_bto_line(gen,
			"if (!skd_type_intern_param(&module->types, ctx, s, {}, {}, {}, V, &T[{}]))"
			" {{ return false; }}\n",
			p->index, SKD_GEN_BTO_BOUNDS[p->bound],
			count != 0 ? SKD_STRING("P[0]") : SKD_STRING("SKD_NULLPTR"), index);
		break;
	}
	case SKD_TYPE_KIND_FN:
		skd_gen_bto_clone_string(gen, skd_type_as_fn(type)->name, "s");
		skd_gen_bto_line(gen, "SKDArgs G = {{ {}, {} }};\n", alist, (SKDUint64)n_args);
		skd_gen_bto_line(gen,
			"if (!skd_type_intern_fn(&module->types, ctx, P[0], s, G, &T[{}]))"
			" {{ return false; }}\n",
			index);
		break;
	case SKD_TYPE_KIND_SIG: {
		const SKDTypeSig* const sig = skd_type_as_sig(type);
		const SKDLength arity = sig->n_params;
		const SKDString plist = arity != 0 ? SKD_STRING("P + 1") : SKD_STRING("SKD_NULLPTR");
		skd_gen_bto_line(gen, "SKDSigSpec spec = {{ P[0], {{ {}, {} }}, {{ {}, {} }}, ",
			plist, (SKDUint64)arity, alist, (SKDUint64)n_args);
		skd_fmt(gen->base.stream, "{}ull, {}, {}, {} }};\n", sig->consts, (SKDUint64)sig->implicits,
			(SKDUint64)sig->contexts, skd_type_is_const_fn(sig));
		skd_gen_bto_line(gen,
			"if (!skd_type_make_sig(&module->types, ctx, &spec, &T[{}]))"
			" {{ return false; }}\n",
			index);
		break;
	}
	case SKD_TYPE_KIND_ENUM: {
		const SKDTypeEnum* const e = skd_type_as_enum(type);
		const SKDEnums enums = skd_type_enums(e);
		skd_gen_bto_line(gen, "SKDEnumerator E[{}];\n", (SKDUint64)SKD_MAX(skd_slice_length(enums), 1));
		for skd_slice_enumerate(i, enums) {
			const SKDEnumerator* const enumerator = skd_slice_addr(enums, i);
			skd_gen_bto_clone_string(gen, enumerator->name, "E[{}].name", i);
			skd_gen_bto_line(gen, "E[{}].value = {};\n", i, enumerator->value);
		}
		skd_gen_bto_clone_string(gen, e->name, "s");
		skd_gen_bto_line(gen, "SKDEnums V = {{ E, {} }};\n", skd_slice_length(enums));
		skd_gen_bto_line(gen,
			"if (!skd_type_make_enum(&module->types, ctx, a, s, P[0], V, &T[{}]))"
			" {{ return false; }}\n",
			index);
		break;
	}
	case SKD_TYPE_KIND_DOMAIN: {
		const SKDTypeDomain* const d = skd_type_as_domain(type);
		const SKDTypeRange* const ranges = skd_type_domain_ranges(d);
		skd_gen_bto_line(gen, "SKDRange R[{}];\n", (SKDUint64)SKD_MAX(d->n_ranges, 1));
		for (SKDLength i = 0; i < d->n_ranges; i++) {
			skd_gen_bto_line(gen, "R[{}].low = {}ull; R[{}].high = {}ull;\n",
				i, ranges[i].low, i, ranges[i].high);
		}
		skd_gen_bto_clone_string(gen, d->name, "s");
		skd_gen_bto_line(gen, "SKDRanges V = {{ R, {} }};\n", (SKDUint64)d->n_ranges);
		skd_gen_bto_line(gen,
			"if (!skd_type_make_domain(&module->types, ctx, a, s, P[0], V, &T[{}]))"
			" {{ return false; }}\n",
			index);
		break;
	}
	case SKD_TYPE_KIND_STRUCT: {
		const SKDTypeStruct* const st = skd_type_as_struct(type);
		const SKDLength length = st->n_fields;
		const SKDTypeField* const fields = skd_type_struct_fields(st);
		const SKDUint32 flags = st->struct_flags & (SKD_STRUCT_BOUND | SKD_STRUCT_FEATURE);
		SKDBool has_inputs = false;
		skd_gen_bto_line(gen, "SKDString N[{}];\n", (SKDUint64)SKD_MAX(length, 1));
		for (SKDLength i = 0; i < length; i++) {
			skd_gen_bto_clone_string(gen, fields[i].name, "N[{}]", i);
			has_inputs = has_inputs || fields[i].input != 0;
		}
		if (has_inputs) {
			skd_gen_bto_line(gen, "SKDUint8 I[{}];\n", (SKDUint64)SKD_MAX(length, 1));
			for (SKDLength i = 0; i < length; i++) {
				skd_gen_bto_line(gen, "I[{}] = {};\n", i, fields[i].input);
			}
		}
		skd_gen_bto_clone_string(gen, st->name, "s");
		skd_gen_bto_line(gen, "SKDStructSpec spec = {{ s, {{ {}, {} }}, N, {}, ",
			list, (SKDUint64)length, has_inputs ? SKD_STRING("I") : SKD_STRING("SKD_NULLPTR"));
		skd_fmt(gen->base.stream, "{{ {}, {} }}, {}, {}, (SKDLayoutRule){} }};\n",
			alist, (SKDUint64)n_args, st->operand, flags, st->layout);
		skd_gen_bto_line(gen,
			"if (!skd_type_make_struct(&module->types, ctx, a, &spec, &T[{}])) {{ return false; }}\n",
			index);
		break;
	}
	default:
		break;
	}
	skd_gen_bto_close(gen);
}

static void skd_gen_bto_write_types(SKDGenBTO* gen) {
	const SKDIRModule* const module = gen->base.module;
	SKDStream* const stream = gen->base.stream;
	skd_fmt(stream,
		"static SKDBool build_types(SKDIRModule* module, SKDContext* ctx, const SKDType** T) {{\n"
		"\tconst SKDAllocator* const a = &module->arena.allocator;\n"
		"\tSKDString s;\n"
		"\t(void)module;\n\t(void)ctx;\n\t(void)a;\n\t(void)T;\n\t(void)s;\n");
	gen->depth = 1;
	for skd_slice_each(const SKDIRAlias, elem, module->aliases) {
		skd_gen_bto_add_type(gen, elem->symbol.type);
	}
	for skd_slice_each(SKDIRGlobal* const, elem, module->globals) {
		skd_gen_bto_add_type(gen, (*elem)->symbol.type);
	}
	for skd_slice_each(SKDIRFunction* const, elem, module->functions) {
		const SKDIRFunction* const fn = *elem;
		skd_gen_bto_add_type(gen, fn->symbol.type);
		for (SKDLength m = skd_slice_length(fn->values), j = 1; j < m; j++) {
			skd_gen_bto_add_type(gen, skd_slice_addr(fn->values, j)->type);
		}
	}
	for skd_slice_each(const SKDType* const, elem, module->named) {
		skd_gen_bto_add_type(gen, *elem);
	}
	skd_fmt(stream, "\treturn true;\n}}\n\n");
}

#define skd_gen_bto_write_list(gen, field, type, count) \
	skd_gen_bto_write_list_((gen), SKD_STRING(field), SKD_STRING(type), (count))

static void skd_gen_bto_write_list_(SKDGenBTO* gen, SKDString field, SKDString type,
                                    SKDLength count)
{
	if (count == 0) {
		return;
	}
	skd_gen_bto_line(gen, "m->{}.buffer = SKD_ALLOC_ARRAY(ctx, a, {}, {}, true);\n", field, type,
		count);
	skd_gen_bto_line(gen, "if (!m->{}.buffer) {{ return false; }}\n", field);
	skd_gen_bto_line(gen, "m->{}.length = {};\n", field, count);
}

static void skd_gen_bto_write_header(SKDGenBTO* gen) {
	const SKDIRModule* const module = gen->base.module;
	SKDStream* const stream = gen->base.stream;
	const SKDIRNames imports = module->imports;
	const SKDIRFiles files = module->files;
	skd_fmt(stream,
		"static SKDBool build_header(SKDIRModule* m, SKDContext* ctx, const SKDType** T) {{\n"
		"\tconst SKDAllocator* const a = &m->arena.allocator;\n"
		"\tSKDString s;\n\t(void)a;\n\t(void)T;\n\t(void)s;\n");
	gen->depth = 1;
	if (skd_string_length(module->name) != 0) {
		skd_gen_bto_clone_string(gen, module->name, "m->name");
	}
	skd_gen_bto_write_list(gen, "imports", "SKDString", skd_slice_length(imports));
	for skd_slice_enumerate(i, imports) {
		skd_gen_bto_clone_string(gen, skd_slice_load(imports, i), "skd_slice_load(m->imports, {})", i);
	}
	skd_gen_bto_write_list(gen, "files", "SKDIRFile", skd_slice_length(files));
	for skd_slice_enumerate(i, files) {
		const SKDIRFile* const file = skd_slice_addr(files, i);
		const SKDString hash = { (SKDUint8*)file->hash.bytes, sizeof file->hash.bytes };
		skd_gen_bto_clone_string(gen, file->name, "skd_slice_addr(m->files, {})->name", i);
		skd_gen_bto_clone_string(gen, file->path, "skd_slice_addr(m->files, {})->path", i);
		skd_gen_bto_line(gen, "skd_memory_copy(skd_slice_addr(m->files, {})->hash.bytes, ", i);
		skd_fmt(skd_stream_print_quoted(stream, hash), ", {});\n", skd_string_length(hash));
	}
	skd_fmt(stream, "\treturn true;\n}}\n\n");
}

static void skd_gen_bto_write_globals(SKDGenBTO* gen) {
	const SKDIRModule* const module = gen->base.module;
	SKDStream* const stream = gen->base.stream;
	skd_fmt(stream,
		"static SKDBool build_globals(SKDIRBuilder* b, const SKDType** T) {{\n"
		"\t(void)b;\n\t(void)T;\n");
	gen->depth = 1;
	for skd_slice_each(SKDIRGlobal* const, elem, module->globals) {
		const SKDIRGlobal* const global = *elem;
		const SKDLength n_data = skd_slice_length(global->data);
		skd_gen_bto_open(gen);
		SKDStream* const out = skd_gen_bto_print_named(gen,
			"SKDIRGlobal* const g = skd_ir_global_declare(b, SKD_STRING(", global->symbol.name);
		skd_fmt(out, "),\n");
		const SKDUint32 type = skd_gen_bto_index(gen, global->symbol.type);
		const SKDString storage = SKD_GEN_BTO_STORAGES[global->storage];
		const SKDString linkage = SKD_GEN_BTO_LINKAGES[global->symbol.linkage];
		skd_gen_bto_line(gen, "\tT[{}], {}, {});\n", type, storage, linkage);
		if (global->symbol.file != SKD_IR_FILE_NONE) {
			skd_gen_bto_line(gen, "g->symbol.file = {};\n", global->symbol.file);
		}
		if (global->storage == SKD_IR_STORAGE_BOUND) {
			skd_gen_bto_line(gen, "g->binding.kind = {};\n", SKD_GEN_BTO_BINDS[global->binding.kind]);
			skd_gen_bto_line(gen, "g->binding.number = {};\n", global->binding.number);
			if (global->binding.flags != 0) {
				skd_gen_bto_line(gen, "g->binding.flags = {};\n", global->binding.flags);
			}
		}
		if (n_data != 0) {
			skd_gen_bto_line(gen, "static const SKDUint64 D[] = {{\n");
			for skd_slice_each(const SKDUint64, imm, global->data) {
				skd_gen_bto_line(gen, "\t{{ 0x{:x}ull }},\n", *imm);
			}
			skd_gen_bto_line(gen, "}};\n");
			skd_gen_bto_line(gen, "if (!skd_slice_new(b->ctx, &g->data, "
				"b->allocator, D, {})) {{ return false; }}\n", n_data);
		}
		skd_gen_bto_close(gen);
	}
	for skd_slice_each(const SKDIRAlias, alias, module->aliases) {
		skd_gen_bto_print_named(gen, "skd_ir_alias_add(b, SKD_STRING(", alias->symbol.name);
		const SKDUint32 type = skd_gen_bto_index(gen, alias->symbol.type);
		skd_fmt(stream, "), T[{}], 0x{:x}u);\n", type, alias->symbol.file);
	}
	skd_fmt(stream, "\treturn true;\n}}\n\n");
}

// Write a literal through the helper for the type, or for the underlying type of an enumerator.
// Integers and 16- and 32-bit floats have helpers. Other floats are left to be built from the bits.
static SKDBool skd_gen_bto_print_number(const SKDGenBTO* gen, const SKDIRInst* inst,
                                        SKDLength index)
{
	const SKDIRModule* const module = gen->base.module;
	const SKDIRLiteral literal = skd_ir_operand_literal(module, gen->base.function, inst, index);
	const SKDType* const type = skd_type_underlying(literal.type);
	const SKDUint64 imm = literal.imm;
	SKDStream* const stream = gen->base.stream;
	if (type->kind != SKD_TYPE_KIND_SCALAR) {
		return false;
	}
	const SKDScalarType scalar = skd_type_scalar_of(type);
	const SKDUint32 bits = scalar.bits;
	const SKDBool real = scalar.kind == SKD_SCALAR_KIND_FLOAT;
	if (real && (bits > 32 || !skd_f32_is_finite((SKDUint32)imm))) {
		return false;
	}
	const SKDSint64 min = bits == 32 ? -2147483647 - 1 : (SKDSint64)(1ull << 63);
	if (real) {
		// Doubles are written out exactly. Narrowing the C literal to the float then rounds only once.
		skd_fmt(stream, "skd_ir_build_f{}(b, {})", bits, (SKDFloat64)skd_f32_from_bits((SKDUint32)imm));
	} else if (scalar.kind != SKD_SCALAR_KIND_SINT) {
		const SKDString letter = scalar.kind == SKD_SCALAR_KIND_BOOL
			? SKD_STRING("b")
			: SKD_STRING("u");
		const SKDString suffix = bits == 64 ? SKD_STRING("ll") : SKD_STRING("");
		skd_fmt(stream, "skd_ir_build_{}{}(b, {}u{})", letter, bits, imm, suffix);
	} else if (bits >= 32 && (SKDSint64)imm == min) {
		skd_fmt(stream, "skd_ir_build_i{}(b, ({} - 1))", bits, min + 1);
	} else {
		skd_fmt(stream, "skd_ir_build_i{}(b, {})", bits, (SKDSint64)imm);
	}
	return true;
}

static SKDBool skd_gen_bto_is_index(const SKDIRInst* inst, SKDLength index) {
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	switch (opcode) {
	case SKD_IR_EXTRACT: case SKD_IR_ACCESS: case SKD_IR_LAYER: return index == 1;
	case SKD_IR_INSERT: return index == 2;
	default: return skd_ir_is_fixed(opcode, index);
	}
}

// Check for a PHI operand defined later in the body. Such operands are built as NONE and replaced
// once the function is built.
static SKDBool skd_gen_bto_is_forward(const SKDGenBTO* gen, const SKDIRInst* inst, SKDLength index)
{
	const SKDIRValue value = skd_ir_index(inst, index);
	return skd_ir_opcode(inst) == SKD_IR_PHI && value != SKD_IR_VALUE_NONE
	    && !skd_ir_is_literal_at(inst, index) && !skd_bitset_test(&gen->defined, value);
}

static void skd_gen_bto_print_operand(const SKDGenBTO* gen, const SKDIRInst* inst, SKDLength index)
{
	SKDStream* const stream = gen->base.stream;
	const SKDUint32 word = skd_ir_index(inst, index);
	const SKDBool literal = skd_ir_is_literal_at(inst, index);
	if (skd_gen_bto_is_forward(gen, inst, index) || (!literal && word == SKD_IR_VALUE_NONE)) {
		skd_fmt(stream, "SKD_IR_NONE");
	} else if (!literal) {
		skd_fmt(stream, "r{}", word);
	} else if (skd_gen_bto_is_index(inst, index) || !skd_gen_bto_print_number(gen, inst, index)) {
		skd_fmt(stream, "skd_ir_literal({}u)", word);
	}
}

// Print the destination of a result. Unread results are still built and cast to void to keep the
// numbering.
static SKDStream* skd_gen_bto_print_target(const SKDGenBTO* gen, SKDIRValue value) {
	SKDStream* const stream = skd_gen_bto_indent(gen);
	if (skd_bitset_test(&gen->used, value)) {
		skd_fmt(stream, "r{} = ", value);
	} else {
		skd_fmt(stream, "(void)");
	}
	return stream;
}

static void skd_gen_bto_print_operands(const SKDGenBTO* gen, const SKDIRInst* inst, SKDLength first,
                                       SKDBool comma)
{
	for (SKDLength n = skd_slice_length(skd_ir_operands(inst)), i = first; i < n; i++) {
		skd_stream_print(gen->base.stream, comma || i != first ? SKD_STRING(", ") : SKD_STRING(" "));
		skd_gen_bto_print_operand(gen, inst, i);
	}
}

static void skd_gen_bto_open_array(SKDGenBTO* gen, const SKDIRInst* inst, SKDLength first) {
	skd_gen_bto_open(gen);
	if (skd_slice_length(skd_ir_operands(inst)) == first) {
		return;
	}
	skd_gen_bto_line(gen, "const SKDIROperand o[] = {{");
	skd_gen_bto_print_operands(gen, inst, first, false);
	skd_fmt(gen->base.stream, " }};\n");
}

static void skd_gen_bto_write_block(SKDGenBTO* gen, const SKDIRBlock* block);

// Write the arms of an if or the body of a loop between a begin and an end on the block. In the
// generated code, 'n' is the number of the first block.
static void skd_gen_bto_write_blocks(SKDGenBTO* gen, const SKDIRBlock* parent,
                                     const SKDIRInst* inst)
{
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDString scope = SKD_GEN_BTO_SCOPES[skd_ir_flags(inst)];
	const SKDBool loop = opcode == SKD_IR_LOOP;
	const SKDUint32 nest = gen->nests++;
	SKDGenBTOLoop edges = { 0, 0 };
	skd_gen_bto_open(gen);
	if (loop) {
		skd_vec_push(gen->base.ctx, gen->loops, edges);
		skd_gen_bto_line(gen, "const SKDUint32 n{} = skd_ir_build_loop(b, {});\n", nest, scope);
	} else {
		skd_gen_bto_line(gen, "const SKDUint32 n{} = skd_ir_build_if(b, ", nest);
		skd_gen_bto_print_operand(gen, inst, 0);
		skd_fmt(gen->base.stream, ", {});\n", scope);
	}
	for (SKDLength n = skd_ir_opcode_blocks(opcode), k = 0; k < n; k++) {
		const SKDIRBlock* const block = skd_ir_block(gen->base.function, inst, k);
		const SKDIRInsts insts = block->insts;
		const SKDUint8 fast = block->fast;
		const SKDBool empty = skd_slice_length(insts) == 1
		                   && skd_ir_opcode(skd_slice_data(insts)->inst) == SKD_IR_YIELD;
		if (fast != parent->fast) {
			skd_gen_bto_line(gen, "skd_ir_builder_block(b, n{} + {})->fast = {};\n", nest, k, fast);
		}
		if (empty) {
			continue;
		}
		skd_gen_bto_line(gen, "skd_ir_block_begin(b, n{} + {});\n", nest, k);
		skd_gen_bto_write_block(gen, block);
		skd_gen_bto_line(gen, "skd_ir_block_end(b);\n");
	}
	if (loop) {
		const SKDIRBlock* const body = skd_ir_block(gen->base.function, inst, 0);
		const SKDUint32 continues = body->continues;
		edges = skd_vec_pop(gen->loops);
		if (edges.continues != continues) {
			skd_gen_bto_line(gen, "skd_ir_builder_block(b, n{})->continues = {};\n", nest, continues);
		}
		if (edges.breaks != body->breaks) {
			skd_gen_bto_line(gen, "skd_ir_builder_block(b, n{})->breaks = {};\n", nest, body->breaks);
		}
	}
	skd_gen_bto_close(gen);
}

static void skd_gen_bto_write_terminator(SKDGenBTO* gen, const SKDIRInst* inst) {
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDString name = SKD_GEN_BTO_OPCODES[opcode];
	const SKDLength count = skd_slice_length(skd_ir_operands(inst));
	if (opcode == SKD_IR_BREAK || opcode == SKD_IR_CONTINUE) {
		SKDGenBTOLoop* const edges = &skd_vec_last(gen->loops);
		SKDUint32* const at = opcode == SKD_IR_CONTINUE ? &edges->continues : &edges->breaks;
		const SKDUint32 edge = skd_ir_index(inst, 0);
		if (edge != *at) {
			skd_gen_bto_line(gen, "skd_ir_build_edge(b, {}, {});\n", name, edge);
		} else {
			skd_gen_bto_line(gen, "skd_ir_build_terminator(b, {}, SKD_NULLPTR, 0);\n", name);
		}
		*at = SKD_MAX(edge + 1, *at);
	} else if (opcode != SKD_IR_RETURN || count == 0) {
		skd_gen_bto_line(gen, "skd_ir_build_terminator(b, {}, SKD_NULLPTR, 0);\n", name);
	} else {
		skd_gen_bto_open_array(gen, inst, 0);
		skd_gen_bto_line(gen, "skd_ir_build_terminator(b, SKD_IR_RETURN, o, {});\n", count);
		skd_gen_bto_close(gen);
	}
}

static const SKDString SKD_GEN_BTO_HELPERS[] = {
	SKD_STRING_INIT("skd_ir_build_value"),
	SKD_STRING_INIT("skd_ir_build_unary"),
	SKD_STRING_INIT("skd_ir_build_binary"),
	SKD_STRING_INIT("skd_ir_build_ternary")
};

// Write an instruction with a single result through a helper. Helpers accept up to three operands
// directly and more through an array.
static void skd_gen_bto_write_single(SKDGenBTO* gen, const SKDIRInst* inst) {
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDString name = SKD_GEN_BTO_OPCODES[opcode];
	const SKDIRValue result = skd_ir_result(inst);
	const SKDLength count = skd_slice_length(skd_ir_operands(inst));
	const SKDUint32 type = skd_gen_bto_index(gen, skd_ir_value_type(gen->base.function, result));
	if (skd_ir_names_type(opcode)) {
		const SKDType* const named = skd_slice_load(gen->base.module->named, skd_ir_index(inst, 0));
		const SKDString list = skd_gen_bto_list_of(count - 1, "o");
		skd_gen_bto_open_array(gen, inst, 1);
		SKDStream* const stream = skd_gen_bto_print_target(gen, result);
		skd_fmt(stream, "skd_ir_build_typed(b, {}, T[{}], T[{}], {}, {});\n", name, type,
			skd_gen_bto_index(gen, named), list, count - 1);
		skd_gen_bto_close(gen);
	} else if (count != 0 && count <= 3) {
		SKDStream* const stream = skd_gen_bto_print_target(gen, result);
		skd_fmt(stream, "{}(b, {}, T[{}]", SKD_GEN_BTO_HELPERS[count], name, type);
		skd_gen_bto_print_operands(gen, inst, 0, true);
		skd_fmt(stream, ");\n");
	} else {
		skd_gen_bto_open_array(gen, inst, 0);
		SKDStream* const stream = skd_gen_bto_print_target(gen, result);
		const SKDString list = skd_gen_bto_list_of(count, "o");
		skd_fmt(stream, "{}(b, {}, T[{}], {}, {});\n", SKD_GEN_BTO_HELPERS[0], name, type, list, count);
		skd_gen_bto_close(gen);
	}
}

// Write an instruction with no result or several, such as a store or a call returning two. Results
// are read back out of the instruction.
static void skd_gen_bto_write_general(SKDGenBTO* gen, const SKDIRInst* inst, SKDUint32 n_results) {
	SKDStream* const stream = gen->base.stream;
	const SKDIRValue result = skd_ir_result(inst);
	const SKDLength count = skd_slice_length(skd_ir_operands(inst));
	skd_gen_bto_open_array(gen, inst, 0);
	if (n_results != 0) {
		skd_gen_bto_line(gen, "const SKDType* r[] = {{");
		for (SKDLength i = 0; i < n_results; i++) {
			const SKDType* const type = skd_ir_value_type(gen->base.function, result + (SKDIRValue)i);
			const SKDUint32 index = skd_gen_bto_index(gen, type);
			skd_fmt(stream, "{} T[{}]", i != 0 ? SKD_STRING(",") : SKD_STRING(""), index);
		}
		skd_fmt(stream, " }};\n");
	}
	const SKDString name = SKD_GEN_BTO_OPCODES[skd_ir_opcode(inst)];
	const SKDString operands = skd_gen_bto_list_of(count, "o");
	const SKDString types = skd_gen_bto_list_of(n_results, "r");
	skd_gen_bto_line(gen, "i = skd_ir_build(b, {}, {}, {}, ", name, operands, count);
	skd_fmt(stream, "{}, {});\n", types, n_results);
	for (SKDLength i = 0; i < n_results; i++) {
		if (skd_bitset_test(&gen->used, result + i)) {
			skd_gen_bto_line(gen, "r{} = skd_ir_value(skd_ir_result(i) + {});\n", result + i, i);
		}
	}
	skd_gen_bto_close(gen);
}

static void skd_gen_bto_write_inst(SKDGenBTO* gen, const SKDIRBlock* block, SKDIRSlot slot) {
	const SKDIRInst* const inst = slot.inst;
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDIRValue result = skd_ir_result(inst);
	const SKDUint32 n_results = skd_ir_result_count(gen->base.module, gen->base.function, inst);
	if (slot.location != gen->location) {
		skd_gen_bto_line(gen, "skd_ir_builder_locate(b, {});\n", slot.location);
		gen->location = slot.location;
	}
	if (opcode == SKD_IR_BR) {
		const SKDUint8 fast = skd_ir_next(gen->base.function, block)->fast;
		skd_gen_bto_line(gen, "skd_ir_build_branch(b, {});\n", fast);
	} else if (opcode >= SKD_IR_YIELD) {
		skd_gen_bto_write_terminator(gen, inst);
	} else if (skd_ir_opcode_blocks(opcode) != 0) {
		skd_gen_bto_write_blocks(gen, block, inst);
	} else if (n_results == 1) {
		for skd_slice_enumerate(i, skd_ir_operands(inst)) {
			if (skd_gen_bto_is_forward(gen, inst, i)) {
				const SKDGenBTOPatch patch = { result, (SKDUint32)i, skd_ir_index(inst, i) };
				skd_vec_push(gen->base.ctx, gen->patches, patch);
			}
		}
		skd_gen_bto_write_single(gen, inst);
	} else {
		skd_gen_bto_write_general(gen, inst, n_results);
	}
	for (SKDLength i = 0; i < n_results; i++) {
		skd_bitset_mark(&gen->defined, result + i);
	}
}

static void skd_gen_bto_write_block(SKDGenBTO* gen, const SKDIRBlock* block) {
	for (; block; block = skd_ir_next(gen->base.function, block)) {
		for skd_slice_each(const SKDIRSlot, elem, block->insts) {
			skd_gen_bto_write_inst(gen, block, *elem);
		}
	}
}

// Mark the operands of an instruction as read, as values are declared only when read. PHI operands
// count as read because of the patch.
static SKDBool skd_gen_bto_mark_uses(void* udata, SKDIRInst* inst) {
	SKDGenBTO* const gen = (SKDGenBTO*)udata;
	const SKDIRValues operands = skd_ir_operands(inst);
	for skd_slice_enumerate(i, operands) {
		if (!skd_ir_is_literal_at(inst, i)) {
			skd_bitset_mark(&gen->used, skd_slice_load(operands, i));
		}
	}
	if (skd_ir_opcode(inst) == SKD_IR_PHI) {
		skd_bitset_mark(&gen->used, skd_ir_result(inst));
	}
	return true;
}

static SKDLength skd_gen_bto_digits(SKDLength value) {
	return value < 10 ? 1 : 1 + skd_gen_bto_digits(value / 10);
}

// Declare every value that is read under the names printed by the IR. Lines are broken past
// column 70.
static void skd_gen_bto_declare_names(const SKDGenBTO* gen, SKDLength n_values) {
	SKDStream* const stream = gen->base.stream;
	SKDLength column = 0;
	for (SKDLength i = 1; i < n_values; i++) {
		if (!skd_bitset_test(&gen->used, i)) {
			continue;
		} else if (column == 0) {
			skd_gen_bto_line(gen, "SKDIROperand");
			column = gen->depth * 2 + 12;
		} else {
			skd_fmt(stream, ",");
		}
		skd_fmt(stream, " r{}", i);
		column += 3 + skd_gen_bto_digits(i);
		if (column > 70) {
			skd_fmt(stream, ";\n");
			column = 0;
		}
	}
	if (column != 0) {
		skd_fmt(stream, ";\n");
	}
}

#define skd_gen_bto_write_bindings(gen, bindings, field) \
	skd_gen_bto_write_bindings_((gen), (bindings), SKD_STRING(field))

static void skd_gen_bto_write_bindings_(SKDGenBTO* gen, SKDIRBindings bindings, SKDString field) {
	const SKDLength count = skd_slice_length(bindings);
	if (count == 0) {
		return;
	}
	skd_gen_bto_open(gen);
	skd_gen_bto_line(gen, "static const SKDIRBinding B[] = {{\n");
	for skd_slice_each(const SKDIRBinding, binding, bindings) {
		const SKDString kind = SKD_GEN_BTO_BINDS[binding->kind];
		const SKDString mode = SKD_GEN_BTO_INTERPOLATES[binding->interpolate];
		const SKDString sampling = SKD_GEN_BTO_SAMPLINGS[binding->sampling];
		skd_gen_bto_line(gen, "\t{{ {}, {}, {}, {}, {} }},\n", binding->number, kind, mode,
			sampling, binding->flags);
	}
	skd_gen_bto_line(gen, "}};\n");
	skd_gen_bto_line(gen,
		"if (!skd_slice_new(b->ctx, &f->{}, b->allocator, B, {})) {{ return false; }}\n", field, count);
	skd_gen_bto_close(gen);
}

static void skd_gen_bto_write_scope(SKDGenBTO* gen, const SKDIRFunction* fn) {
	if (fn->symbol.file != SKD_IR_FILE_NONE) {
		skd_gen_bto_line(gen, "f->symbol.file = {};\n", fn->symbol.file);
	}
	if (fn->scope != SKD_IR_SCOPE_THREAD) {
		skd_gen_bto_line(gen, "f->scope = {};\n", SKD_GEN_BTO_SCOPES[fn->scope]);
	}
	if (fn->stages != SKD_IR_STAGE_ALL) {
		skd_gen_bto_line(gen, "f->stages = {};\n", fn->stages);
	}
}

static void skd_gen_bto_write_function(SKDGenBTO* gen, SKDLength function_id) {
	SKDContext* const ctx = gen->base.ctx;
	SKDStream* const stream = gen->base.stream;
	const SKDIRFunction* const fn = skd_slice_load(gen->base.module->functions, function_id);
	const SKDIRBlock* const body = skd_ir_body(fn);
	const SKDLength n_values = skd_slice_length(fn->values);
	const SKDString name = fn->symbol.name;
	skd_fmt(stream,
		"static SKDBool build_function_{}(SKDIRBuilder* b, const SKDType** T) {{\n"
		"\tSKDIRFunction* f = SKD_NULLPTR;\n", function_id);
	gen->depth = 1;
	gen->base.function = fn;
	if (!body) {
		skd_gen_bto_print_named(gen, "f = skd_ir_function_declare(b, SKD_STRING(", name);
		skd_fmt(stream, "), T[{}], false);\n", skd_gen_bto_index(gen, fn->symbol.type));
		skd_gen_bto_write_scope(gen, fn);
		if (fn->opcode != SKD_IR_NOP) {
			const SKDIRLinkage linkage = fn->symbol.linkage;
			skd_gen_bto_line(gen, "f->symbol.linkage = {};\n", SKD_GEN_BTO_LINKAGES[linkage]);
			skd_gen_bto_line(gen, "f->opcode = {};\n", SKD_GEN_BTO_OPCODES[fn->opcode]);
		}
		skd_fmt(stream, "\treturn true;\n}}\n\n");
		return;
	}
	SKDArena* const scratch = skd_acquire_scratch(ctx);
	const SKDIRValues args = fn->args;
	skd_bitset_init(ctx, &gen->defined, &scratch->allocator, n_values);
	skd_bitset_init(ctx, &gen->used, &scratch->allocator, n_values);
	skd_ir_visit(fn, body, skd_gen_bto_mark_uses, gen);
	skd_vec_clear(gen->patches);
	gen->location = SKD_LOCATION_NONE;
	skd_fmt(stream, "\tSKDIRInst* i = SKD_NULLPTR;\n");
	skd_gen_bto_declare_names(gen, n_values);
	skd_fmt(stream, "\t(void)i;\n");
	// Details of the function follow begin, then the parameters.
	skd_gen_bto_print_named(gen, "f = skd_ir_function_begin(b, SKD_STRING(", name);
	const SKDUint32 type = skd_gen_bto_index(gen, fn->symbol.type);
	skd_fmt(stream, "), T[{}], {}, false);\n", type, SKD_GEN_BTO_LINKAGES[fn->symbol.linkage]);
	if (fn->stage != SKD_IR_STAGE_NONE) {
		skd_gen_bto_line(gen, "f->stage = {};\n", SKD_GEN_BTO_STAGES[fn->stage]);
	}
	if (fn->modes != 0) {
		skd_gen_bto_line(gen, "f->modes = 0");
		for (SKDUint32 n = SKD_COUNTOF(SKD_GEN_BTO_MODES), i = 0; i < n; i++) {
			if (fn->modes >> i & 1u) {
				skd_fmt(stream, " | {}", SKD_GEN_BTO_MODES[i]);
			}
		}
		skd_stream_print(stream, SKD_STRING(";\n"));
	}
	if (fn->method) {
		skd_gen_bto_line(gen, "f->method = 1;\n");
	}
	if (fn->inlining != SKD_IR_INLINE_AUTO) {
		skd_gen_bto_line(gen, "f->inlining = {};\n", SKD_GEN_BTO_INLINES[fn->inlining]);
	}
	skd_gen_bto_write_scope(gen, fn);
	for (SKDLength n = SKD_COUNTOF(fn->workgroup), i = 0; i < n; i++) {
		if (fn->workgroup[i] != 0) {
			skd_gen_bto_line(gen, "f->workgroup[{}] = {};\n", i, fn->workgroup[i]);
		}
	}
	if (fn->workgroup_limit != 0) {
		skd_gen_bto_line(gen, "f->workgroup_limit = {};\n", fn->workgroup_limit);
	}
	if (body->fast != 0) {
		skd_gen_bto_line(gen, "skd_ir_builder_block(b, 0)->fast = {};\n", body->fast);
	}
	skd_gen_bto_write_bindings(gen, fn->inputs, "inputs");
	skd_gen_bto_write_bindings(gen, fn->outputs, "outputs");
	for skd_slice_enumerate(i, args) {
		const SKDIRValue arg = skd_slice_load(args, i);
		if (skd_bitset_test(&gen->used, arg)) {
			skd_gen_bto_line(gen, "r{} = skd_ir_value({});\n", arg, i + 1);
		}
		skd_bitset_mark(&gen->defined, arg);
	}
	skd_gen_bto_write_block(gen, body);
	for skd_vec_each(const SKDGenBTOPatch, patch, gen->patches) {
		skd_gen_bto_line(gen, "skd_ir_store_operand(skd_ir_builder_def(b, r{}.word), {}, r{});\n",
			patch->phi, patch->operand, patch->value);
	}
	skd_gen_bto_line(gen, "skd_ir_function_end(b);\n");
	skd_fmt(stream, "\treturn true;\n}}\n\n");
	skd_release_scratch(ctx, scratch);
}

static void skd_gen_bto_write_main(SKDGenBTO* gen) {
	SKDStream* const stream = gen->base.stream;
	const SKDLength n_types = skd_vec_length(gen->types.keys) + 1;
	skd_fmt(stream,
		"SKDBool bento_build(SKDIRModule* module, SKDContext* ctx) {{\n"
		"\tSKDArena* const scratch = skd_acquire_scratch(ctx);\n"
		"\tconst SKDType** const T = scratch ? SKD_ALLOC_ARRAY(ctx, &scratch->allocator,\n"
		"\t\tconst SKDType*, {}, true) : SKD_NULLPTR;\n"
		"\tSKDIRBuilder builder;\n"
		"\tSKDBool ok = T && build_types(module, ctx, T)\n"
		"\t          && build_header(module, ctx, T);\n"
		"\tif (ok) {{\n"
		"\t\tskd_ir_builder_init(&builder, module, ctx);\n"
		"\t\tok = build_globals(&builder, T)", n_types);
	for (SKDLength n = skd_slice_length(gen->base.module->functions), i = 0; i < n; i++) {
		skd_fmt(stream, "\n\t\t  && build_function_{}(&builder, T)", i);
	}
	skd_fmt(stream, ";\n\t\tok = skd_ir_builder_finish(&builder) == SKD_STATUS_OK && ok;\n"
		"\t\tskd_ir_builder_fini(&builder);\n\t}}\n"
		"\tskd_release_scratch(ctx, scratch);\n"
		"\treturn ok;\n}}\n");
}

static void skd_gen_bto_execute(SKDStack* stack, void* udata) {
	(void)stack;
	SKDGenBTO* const gen = (SKDGenBTO*)udata;
	const SKDIRModule* const module = gen->base.module;
	SKDStream* const stream = gen->base.stream;
	SKDContext* const ctx = gen->base.ctx;
	skd_fmt(stream, "// Made by skd-llc --target=bto. bento_build rebuilds the module this\n"
		"// came from into an empty one.\n\n#include \"skd_ir.h\"\n"
		"#include \"skd_type.h\"\n#include \"skd_system.h\"\n"
		"#include \"skd_context.h\"\n\n"
		"SKDBool bento_build(SKDIRModule* module, SKDContext* ctx);\n\n");
	skd_acquire_scratch_set(ctx, &gen->types, 64);
	gen->patches = skd_acquire_scratch_vec(ctx, SKDGenBTOPatch, 16);
	gen->loops = skd_acquire_scratch_vec(ctx, SKDGenBTOLoop, 8);
	skd_gen_bto_write_types(gen);
	skd_gen_bto_write_header(gen);
	skd_gen_bto_write_globals(gen);
	for skd_slice_enumerate(i, module->functions) {
		skd_gen_bto_write_function(gen, i);
	}
	skd_gen_bto_write_main(gen);
	skd_release_scratch_vec(ctx, gen->loops);
	skd_release_scratch_vec(ctx, gen->patches);
	skd_release_scratch_set(ctx, &gen->types);
}

SKDStatus skd_gen_bto(SKDGenerator base) {
	SKDGenBTO gen;
	return skd_gen_execute(&gen.base, sizeof gen, base, skd_gen_bto_execute);
}
