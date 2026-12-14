#include "skd_gen.h"
#include "skd_context.h"
#include "skd_stream.h"
#include "skd_type.h"

#define SKD(name, text, run) \
	void run(SKDIRModule* module, SKDLowerFlags flags, SKDContext* ctx);
#include "tab/lower_group.inl"
void skd_gen_spirv_environment(const SKDGenOptions* options, SKDGenEnvironment* environment);
void skd_gen_air_environment(const SKDGenOptions* options, SKDGenEnvironment* environment);
void skd_gen_dxil_environment(const SKDGenOptions* options, SKDGenEnvironment* environment);

SKDStatus skd_gen_glsl(SKDGenerator base);
SKDStatus skd_gen_spirv(SKDGenerator base);
SKDStatus skd_gen_air(SKDGenerator base);
SKDStatus skd_gen_dxil(SKDGenerator base);
SKDStatus skd_gen_bto(SKDGenerator base);
SKDStatus skd_gen_vm(SKDGenerator base);

typedef struct SKDGenTarget SKDGenTarget;
typedef struct SKDGenWalk   SKDGenWalk;

struct SKDGenTarget {
	SKDString     name;
	SKDStatus     (*generate)(SKDGenerator base);
	SKDLowerFlags lowering;
	void          (*environment)(const SKDGenOptions* options, SKDGenEnvironment* environment);
};

typedef struct SKDGenLower SKDGenLower;
typedef struct SKDGenGroup SKDGenGroup;

struct SKDGenLower {
	SKDIRModule*  module;
	SKDLowerFlags flags;
	SKDUint32     groups;
	SKDContext*   ctx;
};

struct SKDGenGroup {
	SKDString name;
	void      (*run)(SKDIRModule* module, SKDLowerFlags flags, SKDContext* ctx);
};

struct SKDGenWalk {
	SKDGenerator*     generator;
	SKDUint8*         samples;
	SKDGenVisit       visit;
	void*             udata;
	SKDBitset         seen;    // functions reached, backed by a scratch arena of the context
	SKDVec(SKDUint32) pending; // backed by a scratch arena of the context
};

#define SKD_GEN_LOWER_GLSL(w) \
	(SKD_LOWER(IDOT, w) | SKD_LOWER(POWI, w) | SKD_LOWER(CLASSIFY, w) | SKD_LOWER(RANGES, w) \
	 | SKD_LOWER(IREM, w) | SKD_LOWER(FREM, w) | SKD_LOWER(SATURATE, w) | SKD_LOWER(HALF, w) \
	 | SKD_LOWER(LEADING, w) | SKD_LOWER(LEADING64, w) | SKD_LOWER(NARROW, w) | SKD_LOWER(NANS, w) \
	 | SKD_LOWER(UNSIGNED, w) | SKD_LOWER(EXTENDED, w) | SKD_LOWER(DEMOTE, w) \
	 | SKD_LOWER(LAYERS, w) | SKD_LOWER(BASEINSTANCE, w) | SKD_LOWER(ATOMICLOAD, w) \
	 | SKD_LOWER(ATOMICSTORE, w) | SKD_LOWER(ATOMICSUB, w) | SKD_LOWER(SIMDROTATE, w) \
	 | SKD_LOWER(ZEROSIZE, w) | SKD_LOWER(NURI, w) | SKD_LOWERS_NOT_AIR(w) \
	 | SKD_LOWERS_NOT_DXIL(w))
#define SKD_GEN_LOWER_SPIRV(w) \
	(SKD_LOWER(IDOT, w) | SKD_LOWER(POWI, w) | SKD_LOWER(CLASSIFY, w) | SKD_LOWER(SPILL, w) \
	 | SKD_LOWER(RANGES, w) | SKD_LOWER(SATURATE, w) | SKD_LOWER(HALF, w) | SKD_LOWER(LEADING, w) \
	 | SKD_LOWER(LEADING64, w) | SKD_LOWER(IREM, w) | SKD_LOWER(LAYERS, w) | SKD_LOWER(COLUMNS, w) \
	 | SKD_LOWER(NANS, w) | SKD_LOWER(UNSIGNED, w) | SKD_LOWER(SIMDROTATE, w) \
	 | SKD_LOWER(ZEROSIZE, w) \
	 | SKD_LOWERS_NOT_AIR(w) | SKD_LOWERS_NOT_DXIL(w))
#define SKD_GEN_LOWER_LLVM(w) \
	(SKD_LOWER(IDOT, w) | SKD_LOWER(POWI, w) | SKD_LOWER(SPILL, w) | SKD_LOWER(RANGES, w) \
	 | SKD_LOWER(KILL, w) | SKD_LOWER(ANGLES, w) | SKD_LOWER(ISIGN, w) | SKD_LOWER(COLUMNS, w) \
	 | SKD_LOWER(PRODUCTS, w) | SKD_LOWER(ZEROSIZE, w))
#define SKD_GEN_LOWER_AIR(w) \
	(SKD_GEN_LOWER_LLVM(w) | SKD_LOWER(FINDLSB, w) | SKD_LOWER(FINDMSB, w) \
	 | SKD_LOWER(FINENESS, w) | SKD_LOWER(HALFBITS, w) | SKD_LOWER(LENGTH, w) | SKD_LOWER(CROSS, w) \
	 | SKD_LOWER(SMOOTHSTEP, w) | SKD_LOWER(STEP, w) | SKD_LOWER(LAYERS, w) \
	 | SKD_LOWER(SIMDBALLOTS, w) | SKD_LOWER(SIMDCOUNTS, w) | SKD_LOWER(SIMDLOGICAL, w) \
	 | SKD_LOWER(SIMDCLUSTERS, w) | SKD_LOWER(SIMDSCANS, w) | SKD_LOWER(SIMDWIDE, w) \
	 | SKD_LOWER(SIMDEQUAL, w) | SKD_LOWER(SIMDMASKS, w) | SKD_LOWER(NORMALIZE, w) \
	 | SKD_LOWER(REFLECT, w) | SKD_LOWER(CARRIES, w) | SKD_LOWER(NURI, w) \
	 | SKD_LOWERS_GEOMETRY(w) | SKD_LOWERS_NOT_DXIL(w))
#define SKD_GEN_LOWER_DXIL(w) \
	(SKD_GEN_LOWER_LLVM(w) | SKD_LOWER(HEAPS, w) | SKD_LOWER(LAYERS, w) | SKD_LOWER(CUBES, w) \
	 | SKD_LOWER(REDUCE, w) | SKD_LOWER(CLAMP, w) | SKD_LOWER(SIGN, w) | SKD_LOWER(IABS, w) \
	 | SKD_LOWER(POW, w) | SKD_LOWER(EXP, w) | SKD_LOWER(LOG, w) | SKD_LOWER(ATAN2, w) \
	 | SKD_LOWER(HYPERBOLIC, w) | SKD_LOWER(LENGTH, w) | SKD_LOWER(NORMALIZE, w) \
	 | SKD_LOWER(CROSS, w) | SKD_LOWER(SMOOTHSTEP, w) | SKD_LOWER(REFLECT, w) | SKD_LOWER(MIX, w) \
	 | SKD_LOWER(STEP, w) | SKD_LOWER(HALVES, w) | SKD_LOWER(FWIDTH, w) | SKD_LOWER(NORMS, w) \
	 | SKD_LOWER(LEADING64, w) | SKD_LOWER(EXTENDED, w) | SKD_LOWER(BASEVERTEX, w) \
	 | SKD_LOWER(BASEINSTANCE, w) | SKD_LOWER(LDEXP, w) | SKD_LOWER(ATOMICLOAD, w) \
	 | SKD_LOWER(ATOMICSTORE, w) | SKD_LOWER(ATOMICSUB, w) | SKD_LOWER(SIMDROTATE, w) \
	 | SKD_LOWER(SIMDSHUFFLES, w) | SKD_LOWER(SIMDBALLOTS, w) | SKD_LOWER(SIMDCOUNTS, w) \
	 | SKD_LOWER(SIMDPREFIX, w) | SKD_LOWER(SIMDLOGICAL, w) | SKD_LOWER(SIMDCLUSTERS, w) \
	 | SKD_LOWER(SIMDSCANS, w) | SKD_LOWER(SIMDMASKS, w) | SKD_LOWER(SIMDGROUPS, w) \
	 | SKD_LOWER(POINTCOORD, w) | SKD_LOWERS_GEOMETRY(w) | SKD_LOWERS_NOT_AIR(w))
#define SKD_GEN_LOWER_VM(w) \
	(SKD_LOWER(POWI, w) | SKD_LOWER(RANGES, w) | SKD_LOWER(LENGTH, w) | SKD_LOWER(NORMALIZE, w) \
	 | SKD_LOWER(CROSS, w) | SKD_LOWER(SMOOTHSTEP, w) | SKD_LOWER(REFLECT, w) | SKD_LOWER(MIX, w) \
	 | SKD_LOWER(ANGLES, w) | SKD_LOWER(SATURATE, w) | SKD_LOWER(TRINARY, w) | SKD_LOWER(NANS, w) \
	 | SKD_LOWER(SINCOS, w) | SKD_LOWER(NEXTAFTER, w) | SKD_LOWER(ILOGB, w) | SKD_LOWER(MADSAT, w) \
	 | SKD_LOWER(MUL24, w) | SKD_LOWER(NORMS, w) | SKD_LOWER(PACKS, w) | SKD_LOWER(SNORMS, w) \
	 | SKD_LOWER(PACK8, w) | SKD_LOWER(HALF, w) | SKD_LOWER(HALFBITS, w) | SKD_LOWER(DOTS, w) \
	 | SKD_LOWER(HALFDOT, w) | SKD_LOWER(MSAD, w) | SKD_LOWER(ZEROSIZE, w) | SKD_LOWER(NURI, w) \
	 | SKD_LOWER(WIDTHS, w) | SKD_LOWERS_GEOMETRY(w))
#define SKD_GEN_ES_MISSING(w) SKD_LOWER(FINENESS, w)
#define SKD_GEN_ES_NATIVE(w)  SKD_LOWER(BASEINSTANCE, w)

enum SKDGenGroupIndex {
#define SKD(name, ...) SKD_GEN_GROUP_##name,
#include "tab/lower_group.inl"
	SKD_GEN_GROUP_COUNT
};

static const SKDUint8 SKD_GEN_GROUP_OF[] = {
#define SKD(name, group, implicit) SKD_GEN_GROUP_##group,
#include "tab/lower_pass.inl"
};

enum {
	SKD_GEN_IMPLICIT = 0
#define SKD(name, group, implicit) + (implicit)
#include "tab/lower_pass.inl"
};

SKD_STATIC_ASSERT(SKD_GEN_IMPLICIT <= SKD_IR_IMPLICIT, lowerings_fit_the_implicit_parameters);

static const SKDGenGroup SKD_GEN_GROUPS[] = {
#define SKD(name, text, run) { SKD_STRING_INIT(text), run },
#include "tab/lower_group.inl"
};

static void skd_gen_glsl_environment(const SKDGenOptions* options, SKDGenEnvironment* environment) {
	static const SKDGenEnvironment GL = {
		SKD_LOWER_FLAGS(SKD_LOWERS_NONE), SKD_LOWER_FLAGS(SKD_LOWERS_NONE), SKD_GEN_API_GL
	};
	static const SKDGenEnvironment ES = {
		SKD_LOWER_FLAGS(SKD_GEN_ES_MISSING), SKD_LOWER_FLAGS(SKD_GEN_ES_NATIVE), SKD_GEN_API_GL
	};
	*environment = options->es ? ES : GL;
}

static const SKDGenTarget SKD_GEN_TARGETS[] = {
	{ SKD_STRING_INIT("NULL"), SKD_NULLPTR, SKD_LOWER_FLAGS(SKD_LOWERS_NONE), SKD_NULLPTR },
	{
		SKD_STRING_INIT("GLSL"), skd_gen_glsl, SKD_LOWER_FLAGS(SKD_GEN_LOWER_GLSL),
		skd_gen_glsl_environment
	},
	{ SKD_STRING_INIT("BTO"), skd_gen_bto, SKD_LOWER_FLAGS(SKD_LOWERS_NONE), SKD_NULLPTR },
	{
		SKD_STRING_INIT("SPIRV"), skd_gen_spirv, SKD_LOWER_FLAGS(SKD_GEN_LOWER_SPIRV),
		skd_gen_spirv_environment
	},
	{
		SKD_STRING_INIT("AIR"), skd_gen_air, SKD_LOWER_FLAGS(SKD_GEN_LOWER_AIR),
		skd_gen_air_environment
	},
	{
		SKD_STRING_INIT("DXIL"), skd_gen_dxil, SKD_LOWER_FLAGS(SKD_GEN_LOWER_DXIL),
		skd_gen_dxil_environment
	}
};

static const SKDGenTarget* skd_gen_target(SKDString target) {
	for (SKDLength n = SKD_COUNTOF(SKD_GEN_TARGETS), i = 0; i < n; i++) {
		if (skd_string_fold_equal(SKD_GEN_TARGETS[i].name, target)) {
			return &SKD_GEN_TARGETS[i];
		}
	}
	return SKD_NULLPTR;
}

static void skd_gen_drop_templates(SKDIRModule* module) {
	for skd_slice_each(SKDIRFunction* const, fn, module->functions) {
		if ((*fn)->instance && !skd_ir_body(*fn)) {
			(*fn)->symbol.linkage = SKD_IR_LINKAGE_IMPORT;
		}
		(*fn)->template_id = SKD_IR_TEMPLATE_NONE;
		(*fn)->instance = SKD_NULLPTR;
	}
	module->templates = skd_agg(SKDIRFunctions){ skd_slice_data(module->templates), 0 };
}

static void skd_gen_lower_execute(SKDStack* stack, void* udata) {
	(void)stack;
	const SKDGenLower* const call = (const SKDGenLower*)udata;
	skd_gen_drop_templates(call->module);
	skd_ir_widen(call->module, call->ctx);
	for (SKDLength i = 0; i < SKD_GEN_GROUP_COUNT; i++) {
		if (!(call->groups >> i & 1)) {
			continue;
		}
		skd_profile_begin(call->ctx, SKD_GEN_GROUPS[i].name);
		SKD_GEN_GROUPS[i].run(call->module, call->flags, call->ctx);
		skd_profile_end(call->ctx, SKD_STATUS_OK);
	}
}

static SKDStatus skd_gen_lower_target(const SKDGenTarget* found, const SKDGenOptions* options,
                                      SKDIRModule* module, SKDContext* ctx)
{
	SKDGenEnvironment environment = {
		SKD_LOWER_FLAGS(SKD_LOWERS_NONE), SKD_LOWER_FLAGS(SKD_LOWERS_NONE), SKD_GEN_API_NONE
	};
	SKDLowerFlags dropped = SKD_LOWER_FLAGS(SKD_LOWERS_NONE);
	SKDLowerFlags forced = SKD_LOWER_FLAGS(SKD_LOWERS_NONE);
	SKDUint32 groups = 0;
	if (!found) {
		const SKDDiagnostic diag = skd_diagnostic_bare(SKD_STATUS_INVALID);
		skd_report(ctx, diag, "there is no code generator by that name");
		return SKD_STATUS_INVALID;
	}
	if (found->environment) {
		found->environment(options, &environment);
	}
	const SKDBool vulkan = environment.api == SKD_GEN_API_VK;
	const SKDLowerFlags wanted = skd_lower_join(found->lowering, environment.missing);
	const SKDLowerFlags needs = skd_lower_drop(wanted, environment.native);
#define SKD_GEN_COLLECT(into, name, vk, lowering) \
	if (options->name && vk == vulkan) { \
		const SKDLowerFlags set = SKD_LOWER_FLAGS(SKD_LOWERS_##lowering); \
		into = skd_lower_join(into, set); \
	}
#define SKD(name, vk, lowering) SKD_GEN_COLLECT(dropped, name, vk, lowering)
#include "tab/gen_option.inl"
#define SKD(name, vk, lowering) SKD_GEN_COLLECT(forced, name, vk, lowering)
#include "tab/gen_quirk.inl"
#undef SKD_GEN_COLLECT
	SKDLowerFlags flags = needs;
	if (environment.api != SKD_GEN_API_NONE) {
		flags = skd_lower_join(skd_lower_drop(needs, dropped), forced);
	}
	for (SKDLength i = 0; i < SKD_LOWER_COUNT; i++) {
		groups |= (SKDUint32)skd_lower_has(flags, (SKDLowerBit)i) << SKD_GEN_GROUP_OF[i];
	}
	SKDGenLower call = { module, flags, groups, ctx };
	skd_profile_begin(ctx, SKD_STRING("lower"));
	const SKDStatus lowered = groups
		? skd_context_execute(ctx, skd_gen_lower_execute, &call)
		: SKD_STATUS_OK;
	const SKDStatus status = skd_profile_end(ctx, lowered);
	if (status == SKD_STATUS_OK && options->opt) {
		const SKDOptOptions opt = { options->opt };
		return skd_opt(&opt, module, SKD_NULLPTR, ctx);
	}
	return status;
}

SKDStatus skd_gen_lower(const SKDGenOptions* options, SKDIRModule* module, SKDContext* ctx) {
	const SKDGenOptions defaults = skd_gen_default_options();
	options = options ? options : &defaults;
	return skd_gen_lower_target(skd_gen_target(options->target), options, module, ctx);
}

void skd_gen_check_scope(const SKDGenerator* generator, SKDUint32 scope, SKDStatus status) {
	if (scope == SKD_IR_SCOPE_WORKGROUP && generator->entry->stage != SKD_IR_STAGE_COMPUTE) {
		skd_fail(generator->ctx, status, "workgroup scope only exists in compute shaders");
	}
}

SKDBool skd_gen_is_constant(const SKDIRInst* inst, const SKDBool* constants) {
	if (skd_ir_opcode(inst) != SKD_IR_CONSTRUCT) {
		return false;
	}
	for skd_slice_enumerate(i, skd_ir_operands(inst)) {
		if (!skd_ir_is_literal_at(inst, i) && !constants[skd_ir_index(inst, i)]) {
			return false;
		}
	}
	return true;
}

void skd_gen_check(SKDGenerator* generator, const SKDIRFunction* fn) {
	SKDContext* const ctx = generator->ctx;
	const SKDTypes params = skd_type_params(fn->symbol.type);
	if (!skd_ir_body(fn)) {
		skd_fail(ctx, SKD_STATUS_GEN,
			"'{}' is imported and cannot be called until the module that exports it is linked",
			fn->symbol.name);
	}
	const SKDIRGlobal* const unset = skd_ir_find_unset(generator->module, fn, ctx);
	if (unset) {
		skd_fail(ctx, SKD_STATUS_GEN, "'{}' has no value until the IR is instantiated with it",
			unset->symbol.name);
	}
	for skd_slice_each(const SKDType* const, elem, params) {
		if ((*elem)->kind == SKD_TYPE_KIND_REF && skd_type_is_shared(*elem)) {
			skd_fail(ctx, SKD_STATUS_GEN,
				"'{}' takes a reference to memory outside the thread and was not cloned for its calls",
				fn->symbol.name);
		}
	}
}

static SKDBool skd_gen_walk_inst(void* udata, SKDIRInst* inst) {
	SKDGenWalk* const walk = (SKDGenWalk*)udata;
	if (skd_ir_names_function(skd_ir_opcode(inst))) {
		const SKDUint32 callee = skd_ir_index(inst, 0);
		if (!skd_bitset_test(&walk->seen, callee)) {
			skd_bitset_mark(&walk->seen, callee);
			skd_vec_push(walk->generator->ctx, walk->pending, callee);
		}
	}
	skd_ir_mark_sample(walk->generator->function, inst, walk->samples);
	if (walk->visit) {
		walk->visit(walk->udata, inst);
	}
	return true;
}

void skd_gen_walk(SKDGenerator* generator, SKDUint8* samples, SKDGenEnter enter, SKDGenVisit visit,
                  void* udata)
{
	SKDContext* const ctx = generator->ctx;
	const SKDIRFunctions functions = generator->module->functions;
	SKDGenWalk walk = {
		generator, samples, visit, udata, { SKD_NULLPTR, SKD_NULLPTR, 0 }, SKD_NULLPTR
	};
	walk.seen = skd_acquire_scratch_bitset(ctx, skd_slice_length(functions));
	walk.pending = skd_acquire_scratch_vec(ctx, SKDUint32, 16);
	for (const SKDIRFunction* fn = generator->entry; fn;) {
		skd_gen_check(generator, fn);
		generator->function = fn;
		if (enter) {
			enter(udata, fn);
		}
		skd_ir_visit(fn, skd_ir_body(fn), skd_gen_walk_inst, &walk);
		fn = skd_vec_length(walk.pending) != 0
			? skd_slice_load(functions, skd_vec_pop(walk.pending))
			: SKD_NULLPTR;
	}
	skd_release_scratch_vec(ctx, walk.pending);
	skd_release_scratch_bitset(ctx, &walk.seen);
}

static const SKDString SKD_GEN_LAYOUTS[] = {
#define SKD(name, text, glsl) SKD_STRING_INIT(glsl),
#include "tab/layout.inl"
};

SKDLayoutRule skd_gen_buffer_layout(const SKDType* contents) {
	const SKDType* const leaf = skd_type_unarray(contents);
	if (leaf->kind == SKD_TYPE_KIND_STRUCT) {
		return skd_type_layout(leaf);
	}
	return skd_layout_fits(contents, SKD_LAYOUT_STD140) ? SKD_LAYOUT_STD140 : SKD_LAYOUT_STD430;
}

SKDString skd_gen_layout_name(SKDLayoutRule rule) {
	return SKD_GEN_LAYOUTS[rule];
}

SKDLayoutRule skd_gen_check_gl_buffer(SKDGenerator* generator, SKDIRBind bind, const SKDType* type)
{
	SKDContext* const ctx = generator->ctx;
	const SKDLayoutRule rule = skd_gen_buffer_layout(type);
	const SKDString layout = SKD_GEN_LAYOUTS[rule];
	const SKDString kind = skd_ir_bind_row(bind)->name;
	const SKDBool supported = bind == SKD_IR_BIND_STORAGE
		? rule != SKD_LAYOUT_SCALAR
		: rule == SKD_LAYOUT_STD140;
	if (!supported) {
		skd_fail(ctx, SKD_STATUS_GEN, "OpenGL has no {} {} buffer for '{}'", layout, kind, type);
	}
	return rule;
}

void skd_gen_check_gl_texels(SKDGenerator* generator, const SKDUint8* samples, SKDStatus status) {
	const SKDIRGlobals globals = generator->module->globals;
	for skd_slice_enumerate(i, globals) {
		if (samples[i] == (SKD_IR_SAMPLE_COMPARED | SKD_IR_SAMPLE_FETCHED)) {
			const SKDIRGlobal* const global = skd_slice_load(globals, i);
			skd_fail(generator->ctx, status,
				"OpenGL can't read texels of the compared '{}' at texture({})", global->symbol.type,
				global->binding.number);
		}
	}
}

void skd_gen_check_format(const SKDGenerator* generator, SKDIRFormat format, SKDUint8 api,
                          SKDString api_name, SKDBool atomic, SKDStatus status)
{
	if (format == SKD_IR_FORMAT_NONE) {
		return;
	}
	const SKDIRFormatRow* const row = skd_ir_format_row(format);
	if (!(row->apis & api)) {
		skd_fail(generator->ctx, status, "{} does not support image format '{}'", api_name, row->name);
	} else if (atomic && !skd_ir_format_is_atomic(format)) {
		skd_fail(generator->ctx, status, "image atomics cannot use format '{}'", row->name);
	}
}

void skd_generator_find_entry(SKDGenerator* generator, SKDString target, SKDStatus status) {
	SKDContext* const ctx = generator->ctx;
	const SKDString wanted = generator->options->entry;
	const SKDIRFunctions functions = generator->module->functions;
	const SKDIRFunction* entry = SKD_NULLPTR;
	SKDLength n_entries = 0;
	for skd_slice_each(SKDIRFunction* const, elem, functions) {
		const SKDIRFunction* const fn = *elem;
		if (fn->stage == SKD_IR_STAGE_NONE || !skd_ir_body(fn)) {
			continue;
		} else if (skd_string_length(wanted) != 0 && !skd_string_equal(wanted, fn->symbol.name)) {
			continue;
		}
		entry = fn;
		n_entries++;
	}
	if (n_entries == 0) {
		skd_fail(ctx, status, "there is no entry point to generate {} for", target);
	} else if (n_entries > 1) {
		skd_fail(ctx, status, "there is more than one entry point and one has to be chosen");
	}
	generator->entry = entry;
}

SKDGenOptions skd_gen_default_options(void) {
	SKDGenOptions options;
	skd_memory_fill(&options, 0, sizeof options);
	return options;
}

SKDUint32 skd_gen_math(const SKDGenOptions* options, SKDUint32 fast) {
	return skd_ir_fast_imply(options->math_override ? options->math_flags : fast);
}

SKDStatus skd_gen_execute(SKDGenerator* generator, SKDLength size, SKDGenerator base,
                          SKDExecute execute)
{
	skd_memory_fill(generator, 0, size);
	*generator = base;
	return skd_context_execute(base.ctx, execute, generator);
}

static SKDStatus skd_gen_with(const SKDGenTarget* found, const SKDGenOptions* options,
                              SKDIRModule* module, SKDStream* stream, SKDContext* ctx)
{
	const SKDGenOptions defaults = skd_gen_default_options();
	options = options ? options : &defaults;
	const SKDStatus lowered = skd_gen_lower_target(found, options, module, ctx);
	if (lowered != SKD_STATUS_OK) {
		return lowered;
	}
	const SKDGenerator base = { module, options, stream, ctx, SKD_NULLPTR, SKD_NULLPTR };
	skd_profile_begin(ctx, SKD_STRING("generate"));
	const SKDStatus generated = found->generate ? found->generate(base) : SKD_STATUS_OK;
	const SKDStatus status = skd_profile_end(ctx, generated);
	if (status != SKD_STATUS_OK) {
		return status;
	}
	const SKDStatus wrote = skd_stream_status(stream);
	if (wrote != SKD_STATUS_OK) {
		skd_report(ctx, skd_diagnostic_bare(wrote), "failed to write generated code");
	}
	return wrote;
}

SKDStatus skd_gen(const SKDGenOptions* options, SKDIRModule* module, SKDStream* stream,
                  SKDContext* ctx)
{
	const SKDGenOptions defaults = skd_gen_default_options();
	options = options ? options : &defaults;
	return skd_gen_with(skd_gen_target(options->target), options, module, stream, ctx);
}

SKDStatus skd_gen_for_vm(const SKDGenOptions* options, SKDIRModule* module, SKDStream* stream,
                         SKDContext* ctx)
{
	static const SKDGenTarget VM = {
		SKD_STRING_INIT("VM"), skd_gen_vm, SKD_LOWER_FLAGS(SKD_GEN_LOWER_VM), SKD_NULLPTR
	};
	return skd_gen_with(&VM, options, module, stream, ctx);
}
