/* Shim over the vendored shokado library for glcc_prism. See
 * shokado_shim.h. The patterns follow shokado's own frontend
 * (src/lib/bento/bto_build.c in the vendored tree); everything
 * shokado-specific (builder frames, slices, named-type operands)
 * stays in this file. */

#define _POSIX_C_SOURCE 200809L

#include "shokado_shim.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "skd_common.h"
#include "skd_context.h"
#include "skd_gen.h"
#include "skd_ir.h"
#include "skd_ir_image.h"
#include "skd_ir_verify.h"
#include "skd_stream.h"
#include "skd_system.h"
#include "skd_type.h"

struct GlccSkd {
	SKDContext ctx;
	SKDSystem system;
	SKDAllocator allocator;
	SKDRandom random;
	SKDClock clock;
	SKDReporter reporter;
	SKDIRModule module;
	SKDIRBuilder builder;
	char error[512];
};

static void* glcc_alloc(void* udata, SKDLength size, SKDLength alignment) {
	(void)udata;
	alignment = SKD_MAX(alignment, sizeof(void*));
	const SKDLength extra = alignment + sizeof(void*);
	unsigned char* const raw = size > SKD_LENGTH_MAX - extra
		? SKD_NULLPTR
		: (unsigned char*)malloc(size + extra);
	if (!raw) {
		return SKD_NULLPTR;
	}
	unsigned char* const start = raw + sizeof(void*);
	void** const data = (void**)SKD_ALIGN((SKDAddress)start, alignment);
	data[-1] = raw;
	return data;
}

static void glcc_free(void* udata, void* data, SKDLength size, SKDLength alignment);

static void* glcc_realloc(void* udata, void* data, SKDLength old_size,
                          SKDLength new_size, SKDLength alignment) {
	void* const fresh = glcc_alloc(udata, new_size, alignment);
	if (!fresh) {
		return SKD_NULLPTR;
	}
	memcpy(fresh, data, SKD_MIN(old_size, new_size));
	glcc_free(udata, data, old_size, alignment);
	return fresh;
}

static void glcc_free(void* udata, void* data, SKDLength size, SKDLength alignment) {
	(void)udata;
	(void)size;
	(void)alignment;
	free(((void**)data)[-1]);
}

static SKDUint64 glcc_now(void* udata) {
	(void)udata;
#if defined(_WIN32)
	struct timespec time;
	timespec_get(&time, TIME_UTC);
#else
	struct timespec time;
	clock_gettime(CLOCK_MONOTONIC, &time);
#endif
	return (SKDUint64)time.tv_sec * 1000000000u + (SKDUint64)time.tv_nsec;
}

static SKDBool glcc_fill(void* udata, void* data, SKDLength size) {
	(void)udata;
	unsigned char* const bytes = (unsigned char*)data;
#if defined(_WIN32)
	for (SKDLength i = 0; i < size; i += sizeof(unsigned int)) {
		unsigned int word = 0;
		if (rand_s(&word) != 0) {
			return false;
		}
		const SKDLength n = SKD_MIN(size - i, sizeof word);
		memcpy(bytes + i, &word, n);
	}
	return true;
#else
	FILE* const file = fopen("/dev/urandom", "rb");
	const SKDBool read = file && fread(bytes, 1, size, file) == size;
	if (file) {
		fclose(file);
	}
	return read;
#endif
}

static void glcc_display(void* udata, const SKDDiagnostic* diagnostic) {
	GlccSkd* const skd = (GlccSkd*)udata;
	if (skd->error[0]) {
		return;
	}
	const SKDLength n = SKD_MIN(skd_string_length(diagnostic->message),
	                            sizeof skd->error - 1);
	memcpy(skd->error, skd_slice_data(diagnostic->message), n);
	skd->error[n] = '\0';
}

static SKDString glcc_string(GlccSkd* skd, const char* text) {
	const SKDLength length = strlen(text);
	SKDUint8* const copy = (SKDUint8*)skd_alloc_array(&skd->ctx,
		&skd->module.arena.allocator, sizeof(SKDUint8), length ? length : 1,
		SKD_ALIGNOF(SKDUint8), false);
	if (!copy) {
		return skd_agg(SKDString){ SKD_NULLPTR, 0 };
	}
	memcpy(copy, text, length);
	return skd_string_make(copy, length);
}

static SKDString glcc_view(const char* text) {
	return skd_string_make((SKDUint8*)(void*)text, strlen(text));
}

static SKDIROperand glcc_to_operand(GlccSkdOperand op) {
	SKDIROperand operand = SKD_IR_NONE;
	operand.word = op.word;
	operand.high = op.high;
	operand.literal = (op.flags & 1u) != 0;
	operand.wide = (op.flags & 2u) != 0;
	return operand;
}

static GlccSkdOperand glcc_from_operand(SKDIROperand op) {
	GlccSkdOperand operand = { op.word, op.high,
		(op.literal ? 1u : 0u) | (op.wide ? 2u : 0u) };
	return operand;
}

static GlccSkdOperand glcc_fail(GlccSkd* skd) {
	(void)skd;
	return glcc_from_operand(SKD_IR_NONE);
}

static bool glcc_binding(SKDIRBinding* out, GlccSkdBinding binding) {
	memset(out, 0, sizeof *out);
	if (binding.builtin) {
		SKDIRBuiltin builtin = SKD_IR_BUILTIN_COUNT;
		if (!skd_ir_builtin_find(glcc_view(binding.builtin), &builtin)) {
			return false;
		}
		out->kind = (SKDUint8)SKD_IR_BIND_BUILTIN;
		out->number = (SKDUint32)builtin;
	} else {
		SKDIRBind kind = SKD_IR_BIND_NONE;
		SKDIRBuiltin builtin = SKD_IR_BUILTIN_COUNT;
		if (!skd_ir_bind_find(glcc_view(binding.kind ? binding.kind : "none"),
		                      &kind, &builtin)) {
			return false;
		}
		out->kind = (SKDUint8)kind;
		out->number = binding.number;
		if (builtin != SKD_IR_BUILTIN_COUNT) {
			out->number = (SKDUint32)builtin;
			out->kind = (SKDUint8)SKD_IR_BIND_BUILTIN;
		}
	}
	if (binding.interpolate) {
		if (strcmp(binding.interpolate, "flat") == 0) {
			out->interpolate = (SKDUint8)SKD_IR_INTERPOLATE_FLAT;
		} else if (strcmp(binding.interpolate, "noperspective") == 0) {
			out->interpolate = (SKDUint8)SKD_IR_INTERPOLATE_NO_PERSPECTIVE;
		} else {
			out->interpolate = (SKDUint8)SKD_IR_INTERPOLATE_SMOOTH;
		}
	}
	return true;
}

GlccSkd* glcc_skd_new(void) {
	GlccSkd* skd = (GlccSkd*)calloc(1, sizeof(GlccSkd));
	if (!skd) {
		return SKD_NULLPTR;
	}
	skd->allocator = (SKDAllocator){ glcc_alloc, glcc_realloc, glcc_free, SKD_NULLPTR };
	skd->random = (SKDRandom){ glcc_fill, SKD_NULLPTR };
	skd->clock = (SKDClock){ glcc_now, SKD_NULLPTR };
	skd->reporter = (SKDReporter){ glcc_display, skd };
	skd->system = (SKDSystem){ SKD_NULLPTR, &skd->allocator, &skd->random,
	                           &skd->clock, SKD_NULLPTR };
	skd->error[0] = '\0';
	if (!skd_context_init(&skd->ctx, &skd->system, &skd->reporter)) {
		free(skd);
		return SKD_NULLPTR;
	}
	skd_ir_module_init(&skd->module, &skd->ctx);
	skd_ir_builder_init(&skd->builder, &skd->module, &skd->ctx);
	if (skd->builder.status != SKD_STATUS_OK) {
		snprintf(skd->error, sizeof skd->error, "shokado builder init failed");
	}
	return skd;
}

void glcc_skd_free(GlccSkd* skd) {
	if (!skd) {
		return;
	}
	skd_ir_builder_fini(&skd->builder);
	skd_ir_module_fini(&skd->module);
	skd_context_fini(&skd->ctx);
	free(skd);
}

const char* glcc_skd_error(GlccSkd* skd) {
	return skd->error;
}

bool glcc_skd_ok(GlccSkd* skd) {
	return skd->builder.status == SKD_STATUS_OK && !skd->error[0];
}

int glcc_skd_builder_status(GlccSkd* skd) {
	return (int)skd->builder.status;
}

GlccSkdOperand glcc_skd_operand_value(uint32_t value) {
	return glcc_from_operand(skd_ir_value(value));
}

GlccSkdOperand glcc_skd_operand_literal(uint32_t value) {
	return glcc_from_operand(skd_ir_literal(value));
}

GlccSkdOperand glcc_skd_operand_none(void) {
	return glcc_from_operand(SKD_IR_NONE);
}

void* glcc_skd_type_scalar(GlccSkd* skd, const char* kind, uint32_t bits) {
	(void)skd;
	SKDScalarKind scalar = SKD_SCALAR_KIND_FLOAT;
	if (strcmp(kind, "bool") == 0) {
		scalar = SKD_SCALAR_KIND_BOOL;
	} else if (strcmp(kind, "sint") == 0) {
		scalar = SKD_SCALAR_KIND_SINT;
	} else if (strcmp(kind, "uint") == 0) {
		scalar = SKD_SCALAR_KIND_UINT;
	} else if (strcmp(kind, "float") == 0) {
		scalar = SKD_SCALAR_KIND_FLOAT;
	} else {
		return SKD_NULLPTR;
	}
	const SKDType* type = skd_type_scalar(scalar, bits);
	if (!type) {
		return SKD_NULLPTR;
	}
	return (void*)type;
}

void* glcc_skd_type_vector(GlccSkd* skd, void* elem, uint32_t lanes) {
	const SKDType* type = SKD_NULLPTR;
	const SKDScalarType scalar = skd_type_scalar_of((const SKDType*)elem);
	if (!skd_type_intern_vector(&skd->module.types, &skd->ctx, scalar, lanes, &type)) {
		return SKD_NULLPTR;
	}
	return (void*)type;
}

void* glcc_skd_type_array(GlccSkd* skd, void* elem, uint64_t count) {
	const SKDType* type = SKD_NULLPTR;
	if (!skd_type_intern_array(&skd->module.types, &skd->ctx, (const SKDType*)elem,
	                           count, &type)) {
		return SKD_NULLPTR;
	}
	return (void*)type;
}

void* glcc_skd_type_struct(GlccSkd* skd, const char* name, void** fields,
                           const char** names, uint32_t n, const char* layout,
                           bool bound) {
	SKDLayoutRule rule = SKD_LAYOUT_NONE;
	if (layout && strcmp(layout, "std140") == 0) {
		rule = SKD_LAYOUT_STD140;
	} else if (layout && strcmp(layout, "std430") == 0) {
		rule = SKD_LAYOUT_STD430;
	} else if (layout && strcmp(layout, "scalar") == 0) {
		rule = SKD_LAYOUT_SCALAR;
	}
	const SKDType** types = (const SKDType**)skd_alloc_array(&skd->ctx,
		&skd->module.arena.allocator, sizeof(SKDType*), n ? n : 1,
		SKD_ALIGNOF(SKDType*), false);
	SKDString* field_names = (SKDString*)skd_alloc_array(&skd->ctx,
		&skd->module.arena.allocator, sizeof(SKDString), n ? n : 1,
		SKD_ALIGNOF(SKDString), false);
	if (!types || !field_names) {
		return SKD_NULLPTR;
	}
	for (uint32_t i = 0; i < n; i++) {
		types[i] = (const SKDType*)fields[i];
		field_names[i] = glcc_string(skd, names[i] ? names[i] : "");
	}
	const SKDStructSpec spec = {
		glcc_string(skd, name ? name : ""), skd_agg(SKDTypes){ types, n },
		field_names, SKD_NULLPTR, skd_agg(SKDArgs){ SKD_NULLPTR, 0 }, 0,
		(SKDUint8)(bound ? SKD_STRUCT_BOUND : 0), rule,
	};
	const SKDType* type = SKD_NULLPTR;
	if (!skd_type_make_struct(&skd->module.types, &skd->ctx,
	                          &skd->module.arena.allocator, &spec, &type)) {
		return SKD_NULLPTR;
	}
	return (void*)type;
}

void* glcc_skd_type_sig(GlccSkd* skd, void* result, void** params,
                        uint32_t n_params, uint32_t n_contexts) {
	const SKDType** types = (const SKDType**)skd_alloc_array(&skd->ctx,
		&skd->module.arena.allocator, sizeof(SKDType*), n_params ? n_params : 1,
		SKD_ALIGNOF(SKDType*), false);
	if (!types) {
		return SKD_NULLPTR;
	}
	for (uint32_t i = 0; i < n_params; i++) {
		types[i] = (const SKDType*)params[i];
	}
	const SKDSigSpec spec = {
		(const SKDType*)result, skd_agg(SKDTypes){ types, n_params },
		skd_agg(SKDArgs){ SKD_NULLPTR, 0 }, 0, 0, (SKDUint8)n_contexts, false,
	};
	const SKDType* type = SKD_NULLPTR;
	if (!skd_type_make_sig(&skd->module.types, &skd->ctx, &spec, &type)) {
		return SKD_NULLPTR;
	}
	return (void*)type;
}

void* glcc_skd_type_image(GlccSkd* skd, void* texel, uint32_t dims,
                          const char* kind, bool layered) {
	SKDImageKind image_kind = SKD_IMAGE_TEXTURE;
	if (kind && strcmp(kind, "sampled") == 0) {
		image_kind = SKD_IMAGE_SAMPLED;
	} else if (kind && strcmp(kind, "storage") == 0) {
		image_kind = SKD_IMAGE_STORAGE;
	}
	const SKDImageInfo info = { dims, image_kind, layered, false };
	const SKDUint64 zero = 0;
	const SKDArg count = skd_arg_value(&SKD_TYPE_U32, &zero, 1);
	const SKDType* type = SKD_NULLPTR;
	if (!skd_type_intern_image(&skd->module.types, &skd->ctx,
	                           (const SKDType*)texel, info, count, count, &type)) {
		return SKD_NULLPTR;
	}
	return (void*)type;
}

void* glcc_skd_type_sampler(GlccSkd* skd) {
	(void)skd;
	return (void*)&SKD_TYPE_SAMPLER;
}

void* glcc_skd_type_void(GlccSkd* skd) {
	(void)skd;
	return (void*)&SKD_TYPE_VOID;
}

void* glcc_skd_type_ref(GlccSkd* skd, void* target, const char* space) {
	SKDSpace value = SKD_SPACE_THREAD;
	if (space && strcmp(space, "constant") == 0) {
		value = SKD_SPACE_CONSTANT;
	} else if (space && strcmp(space, "storage") == 0) {
		value = SKD_SPACE_STORAGE;
	} else if (space && strcmp(space, "workgroup") == 0) {
		value = SKD_SPACE_WORKGROUP;
	} else if (space && strcmp(space, "image") == 0) {
		value = SKD_SPACE_IMAGE;
	}
	const SKDType* type = SKD_NULLPTR;
	if (!skd_type_intern_ref(&skd->module.types, &skd->ctx,
	                         (const SKDType*)target, value, &type)) {
		return SKD_NULLPTR;
	}
	return (void*)type;
}

uint32_t glcc_skd_global_bind(GlccSkd* skd, const char* name, void* type,
                              GlccSkdBinding binding) {
	SKDIRBinding resolved;
	if (!glcc_binding(&resolved, binding)) {
		return UINT32_MAX;
	}
	SKDIRGlobal* global = skd_ir_global_bind(&skd->builder, glcc_string(skd, name),
	                                         (const SKDType*)type, resolved);
	if (!global) {
		return UINT32_MAX;
	}
	for (SKDLength i = 0; i < skd_slice_length(skd->module.globals); i++) {
		if (skd_slice_load(skd->module.globals, i) == global) {
			return (uint32_t)i;
		}
	}
	return UINT32_MAX;
}

static bool glcc_bindings(GlccSkd* skd, SKDIRBindings* out, GlccSkdBinding* in,
                          uint32_t n) {
	if (!skd_slice_new(&skd->ctx, out, &skd->module.arena.allocator, SKD_NULLPTR, n)) {
		return false;
	}
	for (uint32_t i = 0; i < n; i++) {
		SKDIRBinding binding;
		if (!glcc_binding(&binding, in[i])) {
			return false;
		}
		skd_slice_store(*out, i, binding);
	}
	return true;
}

bool glcc_skd_function_begin(GlccSkd* skd, const char* name, void* sig,
                             const char* stage, GlccSkdBinding* inputs,
                             uint32_t n_inputs, GlccSkdBinding* outputs,
                             uint32_t n_outputs) {
	SKDIRStage value = SKD_IR_STAGE_NONE;
	if (stage && (strcmp(stage, "Vertex") == 0 || strcmp(stage, "vertex") == 0)) {
		value = SKD_IR_STAGE_VERTEX;
	} else if (stage && (strcmp(stage, "Fragment") == 0 || strcmp(stage, "fragment") == 0)) {
		value = SKD_IR_STAGE_FRAGMENT;
	} else if (stage && (strcmp(stage, "Compute") == 0 || strcmp(stage, "compute") == 0)) {
		value = SKD_IR_STAGE_COMPUTE;
	}
	SKDIRFunction* fn = skd_ir_function_begin(&skd->builder,
		glcc_string(skd, name), (const SKDType*)sig,
		SKD_IR_LINKAGE_EXPORT, false);
	if (!fn) {
		return false;
	}
	fn->stage = (SKDUint8)value;
	fn->stages = value == SKD_IR_STAGE_NONE
		? (SKDUint8)SKD_IR_STAGE_ALL
		: (SKDUint8)(1u << (unsigned)value);
	if (!glcc_bindings(skd, &fn->inputs, inputs, n_inputs)
	 || !glcc_bindings(skd, &fn->outputs, outputs, n_outputs)) {
		return false;
	}
	return skd->builder.status == SKD_STATUS_OK;
}

bool glcc_skd_function_end(GlccSkd* skd) {
	return skd_ir_function_end(&skd->builder)
		&& skd->builder.status == SKD_STATUS_OK;
}

bool glcc_skd_finish(GlccSkd* skd) {
	return skd_ir_builder_finish(&skd->builder) == SKD_STATUS_OK;
}

static SKDIROpcode glcc_opcode(const char* op) {
	const SKDString wanted = glcc_view(op);
	for (uint32_t i = 0; i < SKD_IR_OPCODE_COUNT; i++) {
		if (skd_string_equal(SKD_IR_OPCODES[i].name, wanted)) {
			return (SKDIROpcode)i;
		}
	}
	return SKD_IR_OPCODE_COUNT;
}

uint32_t glcc_skd_build_if(GlccSkd* skd, GlccSkdOperand cond) {
	return skd_ir_build_if(&skd->builder, glcc_to_operand(cond),
	                       SKD_IR_SCOPE_THREAD);
}

uint32_t glcc_skd_build_loop(GlccSkd* skd) {
	return skd_ir_build_loop(&skd->builder, SKD_IR_SCOPE_THREAD);
}

bool glcc_skd_block_begin(GlccSkd* skd, uint32_t block) {
	return skd_ir_block_begin(&skd->builder, block);
}

bool glcc_skd_block_end(GlccSkd* skd) {
	return skd_ir_block_end(&skd->builder);
}

bool glcc_skd_terminator(GlccSkd* skd, const char* op, GlccSkdOperand* ops,
                         uint32_t n_ops) {
	const SKDIROpcode opcode = glcc_opcode(op);
	if (opcode == SKD_IR_OPCODE_COUNT || n_ops > SKD_IR_LIMIT) {
		return false;
	}
	SKDIROperand operands[SKD_IR_LIMIT];
	for (uint32_t i = 0; i < n_ops; i++) {
		operands[i] = glcc_to_operand(ops[i]);
	}
	skd_ir_build_terminator(&skd->builder, opcode, operands, n_ops);
	return skd->builder.status == SKD_STATUS_OK;
}

GlccSkdOperand glcc_skd_build(GlccSkd* skd, const char* op, void* result_type,
                              GlccSkdOperand* ops, uint32_t n_ops) {
	const SKDIROpcode opcode = glcc_opcode(op);
	if (opcode == SKD_IR_OPCODE_COUNT || n_ops > SKD_IR_LIMIT) {
		return glcc_fail(skd);
	}
	SKDIROperand operands[SKD_IR_LIMIT];
	for (uint32_t i = 0; i < n_ops; i++) {
		operands[i] = glcc_to_operand(ops[i]);
	}
	return glcc_from_operand(skd_ir_build_value(&skd->builder, opcode,
		(const SKDType*)result_type, operands, n_ops));
}

GlccSkdOperand glcc_skd_named_type(GlccSkd* skd, void* type) {
	SKDUint32 id = 0;
	if (!skd_ir_name_type(&skd->module, &skd->ctx, (const SKDType*)type, &id)) {
		return glcc_fail(skd);
	}
	return glcc_skd_operand_literal(id);
}

GlccSkdOperand glcc_skd_literal(GlccSkd* skd, void* type, uint64_t imm) {
	return glcc_from_operand(skd_ir_build_literal(&skd->builder,
		(const SKDType*)type, imm));
}

GlccSkdOperand glcc_skd_number(GlccSkd* skd, void* type, int64_t number) {
	return glcc_from_operand(skd_ir_build_number(&skd->builder,
		(const SKDType*)type, number));
}

GlccSkdOperand glcc_skd_convert(GlccSkd* skd, GlccSkdOperand value, void* from,
                                void* to) {
	return glcc_from_operand(skd_ir_build_convert(&skd->builder,
		glcc_to_operand(value), (const SKDType*)from, (const SKDType*)to));
}

bool glcc_skd_phi_patch(GlccSkd* skd, uint32_t phi_value, uint32_t index,
                        GlccSkdOperand op) {
	SKDIRInst* inst = skd_ir_builder_def(&skd->builder, phi_value);
	if (!inst) {
		return false;
	}
	skd_ir_store_operand(inst, index, glcc_to_operand(op));
	return true;
}

typedef struct GlccRun {
	GlccSkd* skd;
	SKDStatus (*run)(GlccSkd* skd, void* ptr);
	void* ptr;
	SKDStatus status;
} GlccRun;

static void glcc_run_stack(SKDStack* stack, void* udata) {
	(void)stack;
	GlccRun* const run = (GlccRun*)udata;
	run->status = run->run(run->skd, run->ptr);
}

static SKDStatus glcc_run(GlccSkd* skd, SKDStatus (*run)(GlccSkd*, void*),
                          void* ptr) {
	GlccRun args = { skd, run, ptr, SKD_STATUS_OK };
	return skd_context_execute(&skd->ctx, glcc_run_stack, &args) == SKD_STATUS_OK
		? args.status
		: skd->ctx.raised;
}

static SKDStatus glcc_verify_run(GlccSkd* skd, void* ptr) {
	(void)ptr;
	return skd_ir_verify(&skd->module, &skd->ctx);
}

bool glcc_skd_verify(GlccSkd* skd) {
	return glcc_run(skd, glcc_verify_run, SKD_NULLPTR) == SKD_STATUS_OK;
}

typedef struct GlccBufferRun {
	SKDBufferStream stream;
	SKDBool printed;
} GlccBufferRun;

static SKDStatus glcc_print_run(GlccSkd* skd, void* ptr) {
	GlccBufferRun* const buffer = (GlccBufferRun*)ptr;
	skd_ir_print(&buffer->stream.stream, &skd->module);
	return SKD_STATUS_OK;
}

static SKDStatus glcc_image_run(GlccSkd* skd, void* ptr) {
	GlccBufferRun* const buffer = (GlccBufferRun*)ptr;
	return skd_ir_image_write(&skd->module, &buffer->stream.stream, &skd->ctx);
}

typedef struct GlccGenRun {
	SKDBufferStream stream;
	const char* entry;
} GlccGenRun;

static SKDStatus glcc_gen_run(GlccSkd* skd, void* ptr) {
	GlccGenRun* const gen = (GlccGenRun*)ptr;
	SKDGenOptions options = skd_gen_default_options();
	options.target = glcc_view("SPIRV");
	options.entry = glcc_view(gen->entry);
	return skd_gen(&options, &skd->module, &gen->stream.stream, &skd->ctx);
}

static bool glcc_take_buffer(GlccSkd* skd, SKDBufferStream* stream,
                             uint8_t** out, uint64_t* out_len) {
	(void)skd;
	SKDString text;
	if (skd_buffer_stream_result(stream, &text) != SKD_STATUS_OK) {
		skd_buffer_stream_fini(stream);
		return false;
	}
	const SKDLength length = skd_string_length(text);
	uint8_t* const copy = (uint8_t*)malloc(length ? length : 1);
	if (!copy) {
		skd_buffer_stream_fini(stream);
		return false;
	}
	memcpy(copy, skd_slice_data(text), length);
	skd_buffer_stream_fini(stream);
	*out = copy;
	if (out_len) {
		*out_len = length;
	}
	return true;
}

bool glcc_skd_print(GlccSkd* skd, char** out_text) {
	GlccBufferRun buffer;
	memset(&buffer, 0, sizeof buffer);
	skd_buffer_stream_init(&buffer.stream, &skd->ctx, skd->system.allocator);
	if (glcc_run(skd, glcc_print_run, &buffer) != SKD_STATUS_OK) {
		skd_buffer_stream_fini(&buffer.stream);
		return false;
	}
	uint8_t* bytes = SKD_NULLPTR;
	uint64_t length = 0;
	if (!glcc_take_buffer(skd, &buffer.stream, &bytes, &length)) {
		return false;
	}
	char* const text = (char*)realloc(bytes, length + 1);
	if (!text) {
		free(bytes);
		return false;
	}
	text[length] = '\0';
	*out_text = text;
	return true;
}

bool glcc_skd_write_image(GlccSkd* skd, uint8_t** out, uint64_t* out_len) {
	GlccBufferRun buffer;
	memset(&buffer, 0, sizeof buffer);
	skd_buffer_stream_init(&buffer.stream, &skd->ctx, skd->system.allocator);
	if (glcc_run(skd, glcc_image_run, &buffer) != SKD_STATUS_OK) {
		skd_buffer_stream_fini(&buffer.stream);
		return false;
	}
	return glcc_take_buffer(skd, &buffer.stream, out, out_len);
}

bool glcc_skd_gen_spirv(GlccSkd* skd, const char* entry, uint8_t** out,
                        uint64_t* out_len) {
	GlccGenRun gen;
	memset(&gen, 0, sizeof gen);
	gen.entry = entry;
	skd_buffer_stream_init(&gen.stream, &skd->ctx, skd->system.allocator);
	if (glcc_run(skd, glcc_gen_run, &gen) != SKD_STATUS_OK) {
		skd_buffer_stream_fini(&gen.stream);
		return false;
	}
	return glcc_take_buffer(skd, &gen.stream, out, out_len);
}

void glcc_skd_free_bytes(void* bytes) {
	free(bytes);
}
