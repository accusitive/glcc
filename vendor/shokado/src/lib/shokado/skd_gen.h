#ifndef SKD_GEN_H
#define SKD_GEN_H

#include "skd_common.h"
#include "skd_context.h"
#include "skd_ir_pass.h"
#include "skd_opt.h"

SKD_EXTERN_C_BEGIN

typedef struct SKDGenOptions     SKDGenOptions;
typedef struct SKDGenEnvironment SKDGenEnvironment;
typedef struct SKDGenerator      SKDGenerator;
typedef struct SKDLowerFlags     SKDLowerFlags;
typedef struct SKDLowerPlace     SKDLowerPlace;
typedef struct SKDLower          SKDLower;

enum SKDGenExtension {
#define SKD(name, ...) SKD_GEN_EXT_##name,
#include "tab/gen_extension.inl"
	SKD_GEN_EXT_COUNT
};
typedef enum SKDGenExtension SKDGenExtension;

enum SKDLowerBit {
#define SKD(name, ...) SKD_LOWER_BIT_##name,
#include "tab/lower_pass.inl"
	SKD_LOWER_COUNT
};
typedef enum SKDLowerBit SKDLowerBit;

#define SKD_LOWER_WORDS ((SKD_LOWER_COUNT + 63) / 64)

struct SKDLowerFlags {
	SKDUint64 words[SKD_LOWER_WORDS];
};

#define SKD_LOWER(name, word) \
	(SKD_LOWER_BIT_##name / 64 == (word) ? (SKDUint64)1 << SKD_LOWER_BIT_##name % 64 : 0)
#define SKD_LOWER_FLAGS(set) { { set(0), set(1) } }

SKD_STATIC_ASSERT(SKD_LOWER_WORDS == 2, SKD_LOWER_FLAGS_FILLS_EVERY_WORD);

#define SKD_LOWERS_NONE(w)       0
#define SKD_LOWERS_IREM(w)       SKD_LOWER(IREM, w)
#define SKD_LOWERS_WIDTHS(w)     SKD_LOWER(WIDTHS, w)
#define SKD_LOWERS_DOTS(w)       (SKD_LOWER(IDOT, w) | SKD_LOWER(DOTS, w))
#define SKD_LOWERS_TRINARY(w)    SKD_LOWER(TRINARY, w)
#define SKD_LOWERS_HALFDOT(w)    SKD_LOWER(HALFDOT, w)
#define SKD_LOWERS_DEMOTE(w)     SKD_LOWER(DEMOTE, w)
#define SKD_LOWERS_NORMS(w)      SKD_LOWER(NORMS, w)
#define SKD_LOWERS_HEAPS(w)      SKD_LOWER(HEAPS, w)
#define SKD_LOWERS_SNORMS(w)     SKD_LOWER(SNORMS, w)
#define SKD_LOWERS_NEXTAFTER(w)  (SKD_LOWER(NEXTAFTER, w) | SKD_LOWER(SNORMS, w))
#define SKD_LOWERS_SIMDROTATE(w) SKD_LOWER(SIMDROTATE, w)
#define SKD_LOWERS_SIMDGROUPS(w) SKD_LOWER(SIMDGROUPS, w)
#define SKD_LOWERS_GL(w) \
	(SKD_LOWER(DEMOTE, w) | SKD_LOWER(BASEINSTANCE, w) | SKD_LOWER(FREM, w))
#define SKD_LOWERS_NOT_AIR(w) \
	(SKD_LOWER(DECIMAL, w) | SKD_LOWER(PI, w) | SKD_LOWER(SINCOS, w) | SKD_LOWER(NEXTAFTER, w) \
	 | SKD_LOWER(ILOGB, w) | SKD_LOWER(TRINARY, w) | SKD_LOWER(TRAILING, w) \
	 | SKD_LOWER(TRAILING64, w) | SKD_LOWER(ZEROS, w) | SKD_LOWER(ROTATE, w) \
	 | SKD_LOWER(SATURATING, w) | SKD_LOWER(MADSAT, w) | SKD_LOWER(ABSDIFF, w) \
	 | SKD_LOWER(HALVING, w) | SKD_LOWER(MULHI, w) | SKD_LOWER(MUL24, w) | SKD_LOWER(PACKS, w) \
	 | SKD_LOWER(SNORMS, w) | SKD_LOWER(WIDTHS, w) | SKD_LOWER(FINDWIDTHS, w))
#define SKD_LOWERS_NOT_DXIL(w) \
	(SKD_LOWER(MAD, w) | SKD_LOWER(PACK8, w) | SKD_LOWER(DOTS, w) | SKD_LOWER(HALFDOT, w) \
	 | SKD_LOWER(MSAD, w))
#define SKD_LOWERS_GEOMETRY(w) \
	(SKD_LOWER(DISTANCE, w) | SKD_LOWER(FACEFORWARD, w) | SKD_LOWER(REFRACT, w) \
	 | SKD_LOWER(DETERMINANT, w) | SKD_LOWER(INVERSE, w) | SKD_LOWER(MODF, w) | SKD_LOWER(FREXP, w))
#define SKD_LOWERS_FIND(w)       (SKD_LOWER(FINDLSB, w) | SKD_LOWER(FINDMSB, w))
#define SKD_LOWERS_FUNCTIONS2(w) \
	(SKD_LOWER(LEADING, w) | SKD_LOWER(TRAILING, w) | SKD_LOWER(SATURATING, w) \
	 | SKD_LOWER(ABSDIFF, w) | SKD_LOWER(HALVING, w))
#define SKD_LOWERS_VK_FUNCTIONS2(w) \
	(SKD_LOWERS_FUNCTIONS2(w) | SKD_LOWER(ZEROS, w) | SKD_LOWER(LEADING64, w) \
	 | SKD_LOWER(TRAILING64, w))

enum SKDGenAPI {
	SKD_GEN_API_NONE,
	SKD_GEN_API_GL,
	SKD_GEN_API_VK
};
typedef enum SKDGenAPI SKDGenAPI;

struct SKDGenEnvironment {
	SKDLowerFlags missing;
	SKDLowerFlags native;
	SKDGenAPI     api;
};

struct SKDGenOptions {
	SKDString   target;
	SKDString   entry;
	SKDString   environment;
	SKDUint32   version;
	SKDBool     es;
	SKDBool     math_override;
	SKDUint32   math_flags;
	SKDOptFlags opt;
	SKDUint64   origin;
	SKDWords    externs;
#define SKD(name, ...) SKDBool name;
#include "tab/gen_option.inl"
#define SKD(name, ...) SKDBool name;
#include "tab/gen_quirk.inl"
};

SKD_INLINE SKDBool skd_lower_has(SKDLowerFlags flags, SKDLowerBit bit) {
	return (flags.words[bit / 64] >> bit % 64 & 1) != 0;
}

SKD_INLINE SKDLowerFlags skd_lower_join(SKDLowerFlags a, SKDLowerFlags b) {
	for (SKDLength i = 0; i < SKD_LOWER_WORDS; i++) {
		a.words[i] |= b.words[i];
	}
	return a;
}

SKD_INLINE SKDLowerFlags skd_lower_drop(SKDLowerFlags a, SKDLowerFlags b) {
	for (SKDLength i = 0; i < SKD_LOWER_WORDS; i++) {
		a.words[i] &= ~b.words[i];
	}
	return a;
}

struct SKDLowerPlace {
	SKDIRBlock* block;
	SKDLength   index;
};

struct SKDLower {
	SKDIRPass      pass;
	SKDLowerFlags  flags;
	SKDLowerPlace  at;
	SKDIRSlot*     slot;
	const SKDType* type; // of the result of the instruction rewritten
};

#define SKD_LOWER_EACH(name) \
	static void skd_lower_##name##_function(SKDIRPass* pass) { \
		skd_ir_pass_each(pass, skd_lower_##name##_visit); \
	}

SKD_INLINE const SKDType* skd_lower_intern_vector(SKDIRPass* pass, SKDScalarType scalar,
                                                  SKDUint32 lanes)
{
	const SKDType* vector = SKD_NULLPTR;
	skd_type_intern_vector(&pass->module->types, pass->ctx, scalar, lanes, &vector);
	return vector;
}

SKD_INLINE const SKDType* skd_lower_intern_reference(SKDIRPass* pass, const SKDType* target,
                                                     SKDSpace space)
{
	const SKDType* reference = SKD_NULLPTR;
	skd_type_intern_ref(&pass->module->types, pass->ctx, target, space, &reference);
	return reference;
}

SKD_INLINE SKDLowerPlace skd_lower_site(const SKDIRSite* sites, SKDIRValue value) {
	const SKDLowerPlace place = { sites[value].block, sites[value].index };
	return place;
}

SKD_INLINE SKDIRValue skd_lower_value_at(const SKDIRInst* inst, SKDLength index) {
	return skd_ir_is_literal_at(inst, index) ? SKD_IR_VALUE_NONE : skd_ir_index(inst, index);
}

SKD_INLINE SKDIROperand skd_lower_insert(SKDIRPass* pass, SKDLowerPlace at, SKDIROpcode opcode,
                                         const SKDType* type, const SKDIROperand* operands,
                                         SKDUint32 count)
{
	const SKDIRValue value =
		skd_ir_edit_insert(&pass->editor, at.block, at.index, opcode, type, operands, count);
	return skd_ir_value(value);
}

SKD_INLINE SKDIROperand skd_lower_named(SKDIRPass* pass, const SKDType* type) {
	SKDUint32 type_id = 0;
	skd_ir_name_type(pass->module, pass->ctx, type, &type_id);
	return skd_ir_literal(type_id);
}

SKD_INLINE SKDIRValue skd_lower_alloca(SKDIRPass* pass, SKDLowerPlace at, const SKDType* type) {
	const SKDIROperand named = skd_lower_named(pass, type);
	const SKDType* const ref = skd_lower_intern_reference(pass, type, SKD_SPACE_THREAD);
	return skd_lower_insert(pass, at, SKD_IR_ALLOCA, ref, &named, 1).word;
}

SKD_INLINE SKDIROperand skd_lower_insert_cast(SKDIRPass* pass, SKDLowerPlace at, SKDIROpcode opcode,
                                              const SKDType* to, SKDIROperand value,
                                              const SKDType* from)
{
	const SKDIROperand operands[2] = { skd_lower_named(pass, from), value };
	return skd_lower_insert(pass, at, opcode, to, operands, 2);
}

SKD_INLINE SKDIROperand skd_lower_emit(SKDLower* lower, SKDIROpcode opcode, const SKDType* type,
                                       const SKDIROperand* operands, SKDUint32 count)
{
	return skd_lower_insert(&lower->pass, lower->at, opcode, type, operands, count);
}

SKD_INLINE SKDIROperand skd_lower_apply(SKDLower* lower, SKDIROpcode opcode, const SKDType* type,
                                        SKDIROperand a, SKDIROperand b)
{
	const SKDIROperand operands[2] = { a, b };
	return skd_lower_emit(lower, opcode, type, operands, skd_ir_is_none(b) ? 1 : 2);
}

SKD_INLINE SKDIROperand skd_lower_compare(SKDLower* lower, SKDIROpcode opcode, const SKDType* type,
                                          const SKDType* operand, SKDIROperand a, SKDIROperand b)
{
	const SKDIROperand operands[3] = { skd_lower_named(&lower->pass, operand), a, b };
	return skd_lower_emit(lower, opcode, type, operands, 3);
}

SKD_INLINE SKDIROperand skd_lower_select(SKDLower* lower, const SKDType* type, SKDIROperand test,
                                         SKDIROperand yes, SKDIROperand no)
{
	const SKDIROperand operands[3] = { test, yes, no };
	return skd_lower_emit(lower, SKD_IR_SELECT, type, operands, 3);
}

SKD_INLINE SKDIROperand skd_lower_extract(SKDLower* lower, const SKDType* type,
                                          SKDIROperand composite, SKDUint32 index)
{
	return skd_lower_apply(lower, SKD_IR_EXTRACT, type, composite, skd_ir_literal(index));
}

SKD_INLINE SKDIROperand skd_lower_cast(SKDLower* lower, SKDIROpcode opcode, const SKDType* to,
                                       SKDIROperand value, const SKDType* from)
{
	return skd_lower_insert_cast(&lower->pass, lower->at, opcode, to, value, from);
}

SKD_INLINE void skd_lower_rebuild(SKDIRPass* pass, SKDIRSlot* slot, SKDIROpcode opcode,
                                  const SKDIROperand* operands, SKDUint32 count)
{
	skd_ir_rebuild(pass->module, pass->ctx, pass->function, slot, opcode, operands, count);
	pass->changed++;
}

// Append implicit arguments to a call. Room for them is left by SKD_IR_IMPLICIT.
SKD_INLINE void skd_lower_add_args(SKDIRPass* pass, SKDIRSlot* slot, const SKDIROperand* args,
                                   SKDUint32 count)
{
	const SKDUint32 n_operands = (SKDUint32)skd_slice_length(skd_ir_operands(slot->inst));
	SKDIROperand operands[SKD_IR_LIMIT];
	for (SKDUint32 i = 0; i < n_operands; i++) {
		operands[i] = skd_ir_operand(slot->inst, i);
	}
	for (SKDUint32 i = 0; i < count; i++) {
		operands[n_operands + i] = args[i];
	}
	skd_lower_rebuild(pass, slot, SKD_IR_CALL, operands, n_operands + count);
}

SKD_INLINE void skd_lower_finish(SKDLower* lower, SKDIROpcode opcode, SKDIROperand a,
                                 SKDIROperand b)
{
	const SKDIROperand operands[2] = { a, b };
	skd_lower_rebuild(&lower->pass, lower->slot, opcode, operands, skd_ir_is_none(b) ? 1 : 2);
}

SKD_INLINE void skd_lower_finish_compare(SKDLower* lower, SKDIROpcode opcode,
                                         const SKDType* operand, SKDIROperand a, SKDIROperand b)
{
	const SKDIROperand operands[3] = { skd_lower_named(&lower->pass, operand), a, b };
	skd_lower_rebuild(&lower->pass, lower->slot, opcode, operands, 3);
}

typedef void (*SKDGenEnter)(void* udata, const SKDIRFunction* fn);
typedef void (*SKDGenVisit)(void* udata, SKDIRInst* inst);

struct SKDGenerator {
	SKDIRModule*         module;
	const SKDGenOptions* options;
	SKDStream*           stream;
	SKDContext*          ctx;
	const SKDIRFunction* entry;
	const SKDIRFunction* function; // function being written
};

SKD_INLINE const SKDType* skd_gen_type_of(const SKDGenerator* generator, SKDIRValue value) {
	return skd_ir_value_type(generator->function, value);
}

SKD_INLINE SKDBool skd_gen_is_word(const SKDType* type) {
	return type->kind == SKD_TYPE_KIND_SCALAR && skd_type_scalar_of(type).bits == 32;
}

SKD_INLINE const SKDType* skd_gen_operand_type(const SKDGenerator* generator, const SKDIRInst* inst,
                                               SKDLength index)
{
	return skd_ir_operand_type(generator->module, generator->function, inst, index);
}

void skd_generator_find_entry(SKDGenerator* generator, SKDString target, SKDStatus status);

SKD_API SKDGenOptions skd_gen_default_options(void);
SKDUint32 skd_gen_math(const SKDGenOptions* options, SKDUint32 fast);
SKDStatus skd_gen_execute(SKDGenerator* generator, SKDLength size, SKDGenerator base,
                          SKDExecute execute);
void skd_gen_check(SKDGenerator* generator, const SKDIRFunction* fn);
void skd_gen_check_scope(const SKDGenerator* generator, SKDUint32 scope, SKDStatus status);
SKDBool skd_gen_is_constant(const SKDIRInst* inst, const SKDBool* constants);
SKDLayoutRule skd_gen_buffer_layout(const SKDType* contents);
SKDString skd_gen_layout_name(SKDLayoutRule rule);
SKDLayoutRule skd_gen_check_gl_buffer(SKDGenerator* generator, SKDIRBind bind, const SKDType* type);
void skd_gen_check_gl_texels(SKDGenerator* generator, const SKDUint8* samples, SKDStatus status);
void skd_gen_check_format(const SKDGenerator* generator, SKDIRFormat format, SKDUint8 api,
                          SKDString api_name, SKDBool atomic, SKDStatus status);
void skd_gen_walk(SKDGenerator* generator, SKDUint8* samples, SKDGenEnter enter, SKDGenVisit visit,
                  void* udata);
SKD_API SKDStatus skd_gen(const SKDGenOptions* options, SKDIRModule* module, SKDStream* stream,
                          SKDContext* ctx);
SKD_API SKDStatus skd_gen_lower(const SKDGenOptions* options, SKDIRModule* module, SKDContext* ctx);
// Internal VM code generator called by skd_vm_loader. VM bytecode is only trusted when built in
// process, so the VM is not exposed in SKD_GEN_TARGETS; keeping it separate also lets tools that
// only evaluate const fns (skd-link, bto-lsp) omit the GPU backends via --gc-sections.
SKDStatus skd_gen_for_vm(const SKDGenOptions* options, SKDIRModule* module, SKDStream* stream,
                         SKDContext* ctx);

SKD_EXTERN_C_END

#endif
