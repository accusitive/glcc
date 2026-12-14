#include "skd_ir.h"
#include "skd_context.h"
#include "skd_fmt.h"
#include "skd_system.h"
#include "skd_stream.h"
#include "skd_type.h"
#include "skd_const.h"
#include "skd_math.h"
#include "skd_ir_eval.h"

typedef struct SKDIRPrinter SKDIRPrinter;
typedef struct SKDIRTargets SKDIRTargets;

struct SKDIRFrame {
	SKDUint32 block;
	SKDUint32 current;
	SKDLength start;
	SKDUint32 loop;
};

struct SKDIRPrinter {
	SKDStream*           stream;
	const SKDIRModule*   module;
	const SKDIRFunction* function;
	SKDUint32            next;
	SKDLength            constants;
};

struct SKDIRTargets {
	SKDUint32 join;
	SKDUint32 body;
	SKDUint32 exit;
};

enum SKDIRFixed {
#define SKD(name, ...) SKD_IR_FIXED_##name,
#include "tab/ir_fixed.inl"
};
typedef enum SKDIRFixed SKDIRFixed;

#define CONVERGENT SKD_IR_EFFECT_CONVERGENT
#define IMPURE     SKD_IR_EFFECT_IMPURE
#define DERIVATIVE SKD_IR_EFFECT_DERIVATIVE

#define O(bit) SKD_IR_IMAGE_##bit

const SKDIROpcodeRow SKD_IR_OPCODES[] = {
#define SKD(name, text, commutes, effect, results, least, most, typing, kinds, op, bools, sints, \
            uints, floats, spirv, std450, glsl, llvm, fixed, dxil, air, extension, phase, eval, \
            demand, dense, uncompared, scope, stages, image, decided) \
	{ SKD_STRING_INIT(text), commutes, effect, SKD_OPERATOR_##op, results, least, most, \
	  SKD_IR_TYPING_##typing, \
	  SKD_KINDS_##kinds, SKD_IR_FIXED_##fixed, SKD_IR_PHASE_##phase, SKD_IR_DEMAND_##demand, \
	  SKD_IR_##dense, SKD_IR_##uncompared, SKD_IR_SCOPE_##scope, (stages) << 1, image, decided },
#include "tab/ir_opcode.inl"
};

#undef O

#undef DERIVATIVE
#undef IMPURE
#undef CONVERGENT

const SKDIROperand SKD_IR_NONE = { SKD_IR_VALUE_NONE, 0, false, false };

#define SKD_IR_VALUES(most, fixed) ((most) - (SKD_IR_FIXED_##fixed == SKD_IR_FIXED_TYPED))
#define SKD_IR_PICK_KEY(arity, op, kind) ((SKDUint64)(op) << 3 | ((arity) - 1) << 2 | (kind))
#define SKD_IR_PICK_0(arity, op, kind, name)
#define SKD_IR_PICK_1(arity, op, kind, name) \
	case SKD_IR_PICK_KEY(arity, SKD_OPERATOR_##op, SKD_SCALAR_KIND_##kind): return SKD_IR_##name;

SKDIROpcode skd_ir_pick(SKDUint32 op, SKDScalarKind kind, SKDUint32 operands) {
	if (operands - 1 >= 2) {
		return SKD_IR_NOP;
	}
	switch (SKD_IR_PICK_KEY(operands, op, kind)) {
#define SKD(name, text, commutes, effect, results, least, most, types, kinds, op, bools, sints, \
            uints, floats, spirv, std450, glsl, llvm, fixed, ...) \
	SKD_IR_PICK_##bools(SKD_IR_VALUES(most, fixed), op, BOOL, name) \
	SKD_IR_PICK_##sints(SKD_IR_VALUES(most, fixed), op, SINT, name) \
	SKD_IR_PICK_##uints(SKD_IR_VALUES(most, fixed), op, UINT, name) \
	SKD_IR_PICK_##floats(SKD_IR_VALUES(most, fixed), op, FLOAT, name)
#include "tab/ir_opcode.inl"
	default: return SKD_IR_NOP;
	}
}

#undef SKD_IR_VALUES
#undef SKD_IR_PICK_KEY
#undef SKD_IR_PICK_0
#undef SKD_IR_PICK_1

SKDLength skd_ir_inst_size(const SKDIRInst* inst) {
	const SKDLength count = inst->word >> SKD_IR_COUNT_SHIFT;
	const SKDLength highs = inst->word & SKD_IR_WIDE ? skd_ir_rank(inst, count) : 0;
	return skd_ir_head(inst->word) + count + highs;
}

const SKDType* skd_ir_callee_type(const SKDIRModule* module, const SKDIRFunction* function,
                                  const SKDIRInst* inst)
{
	const SKDUint32 callee_id = skd_ir_index(inst, 0);
	return skd_ir_opcode(inst) == SKD_IR_CALL
		? skd_slice_load(module->functions, callee_id)->symbol.type
		: skd_slice_addr(function->callees, callee_id)->type;
}

// Parameters of function type are not passed as operands. Const parameters are passed in calls
// through a function parameter and are left to the instance in calls to a template.
SKDBool skd_ir_is_passed(const SKDType* callee, SKDLength param) {
	const SKDType* const signature = skd_type_sig(callee);
	return !skd_type_is_fn(skd_slice_load(skd_type_params(signature), param))
	    && (callee->kind == SKD_TYPE_KIND_PARAM || !skd_type_is_const_param_at(signature, param));
}

// Every parameter is passed in calls to concrete functions since they have no static parameters.
static SKDLength skd_ir_call_param(SKDUint32 opcode, const SKDType* callee, SKDLength operand) {
	const SKDTypes params = skd_type_params(skd_type_sig(callee));
	SKDLength n_operands = 0;
	if (opcode == SKD_IR_CALL) {
		return operand - 1 < skd_slice_length(params) ? operand - 1 : SKD_LENGTH_MAX;
	}
	for skd_slice_enumerate(i, params) {
		if (!skd_ir_is_passed(callee, i)) {
			continue;
		}
		n_operands++;
		if (n_operands == operand) {
			return i;
		}
	}
	return SKD_LENGTH_MAX;
}

SKDLength skd_ir_call_operands(SKDUint32 opcode, const SKDType* callee) {
	const SKDTypes params = skd_type_params(skd_type_sig(callee));
	SKDLength n_operands = 0;
	if (opcode == SKD_IR_CALL) {
		return skd_slice_length(params);
	}
	for skd_slice_enumerate(i, params) {
		n_operands += skd_ir_is_passed(callee, i);
	}
	return n_operands;
}

SKDUint32 skd_ir_result_count(const SKDIRModule* module, const SKDIRFunction* function,
                              const SKDIRInst* inst)
{
	const SKDUint32 opcode = skd_ir_opcode(inst);
	const SKDType* const callee = opcode == SKD_IR_CALL || opcode == SKD_IR_CALL_CONST
		? skd_type_sig(skd_ir_callee_type(module, function, inst))
		: SKD_NULLPTR;
	return callee && callee->kind == SKD_TYPE_KIND_SIG
		? (SKDUint32)skd_slice_length(skd_type_results(callee))
		: SKD_IR_OPCODES[opcode].results;
}

enum SKDIRFits {
	SKD_IR_FITS_ANY, SKD_IR_FITS_ID, SKD_IR_FITS_RANGE, SKD_IR_FITS_POWER, SKD_IR_FITS_ORDER
};
typedef enum SKDIRFits SKDIRFits;

enum { SKD_IR_FIXED_LIMIT = 5 };

struct SKDIRWordRow {
	SKDString problem;
	SKDUint32 low;
	SKDUint32 high;
	SKDUint32 forbidden;
	SKDIRFits fits;
};
typedef struct SKDIRWordRow SKDIRWordRow;

static const SKDIRWordRow SKD_IR_WORDS[] = {
#define SKD(name, fits, low, high, forbidden, problem) \
	{ SKD_STRING_INIT(problem), low, high, forbidden, SKD_IR_FITS_##fits },
#include "tab/ir_word.inl"
};

typedef struct SKDIRFixedRow SKDIRFixedRow;

struct SKDIRFixedRow {
	SKDUint8 words[SKD_IR_FIXED_LIMIT];
	SKDUint8 blocks;
	SKDUint8 image; // operand of the image operand mask, or SKD_IR_FIXED_LIMIT for none
};

#define SKD_IR_IS_BLOCK(word) (SKD_IR_WORD_##word == SKD_IR_WORD_BLOCK)
#define SKD_IR_IS_IMAGE(word) (SKD_IR_WORD_##word == SKD_IR_WORD_IMAGE)

static const SKDIRFixedRow SKD_IR_FIXED_ROWS[] = {
#define SKD(name, a, b, c, d, e) \
	{ { SKD_IR_WORD_##a, SKD_IR_WORD_##b, SKD_IR_WORD_##c, SKD_IR_WORD_##d, SKD_IR_WORD_##e }, \
	  SKD_IR_IS_BLOCK(a) + SKD_IR_IS_BLOCK(b) + SKD_IR_IS_BLOCK(c) + SKD_IR_IS_BLOCK(d) \
	    + SKD_IR_IS_BLOCK(e), \
	  SKD_IR_IS_IMAGE(b) + 2 * SKD_IR_IS_IMAGE(c) + 3 * SKD_IR_IS_IMAGE(d) + 4 * SKD_IR_IS_IMAGE(e) \
	    + SKD_IR_FIXED_LIMIT * !(SKD_IR_IS_IMAGE(a) || SKD_IR_IS_IMAGE(b) || SKD_IR_IS_IMAGE(c) \
	                            || SKD_IR_IS_IMAGE(d) || SKD_IR_IS_IMAGE(e)) },
#include "tab/ir_fixed.inl"
};

#undef SKD_IR_IS_IMAGE
#undef SKD_IR_IS_BLOCK


static SKDIRFixed skd_ir_fixed(SKDUint32 opcode) {
	return (SKDIRFixed)SKD_IR_OPCODES[opcode].fixed;
}

SKDUint32 skd_ir_opcode_blocks(SKDIROpcode opcode) {
	return SKD_IR_FIXED_ROWS[skd_ir_fixed(opcode)].blocks;
}

SKDIRWord skd_ir_word(SKDUint32 opcode, SKDLength operand) {
	return operand < SKD_IR_FIXED_LIMIT
		? (SKDIRWord)SKD_IR_FIXED_ROWS[skd_ir_fixed(opcode)].words[operand]
		: SKD_IR_WORD_VALUE;
}

static SKDBool skd_ir_semantics_valid(SKDUint32 bits, SKDUint32 forbidden) {
	const SKDUint32 order = bits & SKD_IR_SEMANTICS_ORDERS;
	const SKDBool has_memory = (bits & SKD_IR_SEMANTICS_MEMORY) != 0;
	return (bits & ~(SKDUint32)(SKD_IR_SEMANTICS_ORDERS | SKD_IR_SEMANTICS_MEMORY)) == 0
	    && (order & (order - 1)) == 0 && (order & forbidden) == 0 && (order != 0) == has_memory;
}

SKDBool skd_ir_word_fits(SKDIRWord word, SKDUint32 value) {
	const SKDIRWordRow* const row = &SKD_IR_WORDS[word];
	const SKDBool in_range = value - row->low <= row->high - row->low;
	switch (row->fits) {
	case SKD_IR_FITS_RANGE: return in_range;
	case SKD_IR_FITS_POWER: return in_range && (value & (value - 1)) == 0;
	case SKD_IR_FITS_ORDER: return value >= row->low && skd_ir_semantics_valid(value, row->forbidden);
	case SKD_IR_FITS_ANY: case SKD_IR_FITS_ID: return true;
	}
	return true;
}

SKDString skd_ir_word_problem(SKDIRWord word) {
	return SKD_IR_WORDS[word].problem;
}

SKDBool skd_ir_is_fixed(SKDUint32 opcode, SKDLength operand) {
	return skd_ir_word(opcode, operand) != SKD_IR_WORD_VALUE;
}

SKDBool skd_ir_names_type(SKDUint32 opcode) {
	return skd_ir_word(opcode, 0) == SKD_IR_WORD_NAMED;
}

SKDBool skd_ir_is_masked(SKDUint32 opcode) {
	return skd_ir_image_mask(opcode) < SKD_IR_FIXED_LIMIT;
}

static SKDUint32 skd_ir_operand_bit(const SKDType* param, SKDBool masked) {
	return masked && param->kind == SKD_TYPE_KIND_STRUCT ? skd_type_as_struct(param)->operand : 0;
}

static void skd_ir_push_arg_operand(SKDIRArgOperand* operands, SKDLength* count,
                                    SKDIRArgOperand operand)
{
	if (*count < SKD_IR_LIMIT) {
		operands[*count] = operand;
	}
	*count += 1;
}

SKDLength skd_ir_arg_operands(const SKDType* callee, SKDUint32 opcode, SKDIRArgOperand* operands) {
	const SKDTypes params = skd_type_params(callee);
	const SKDBool masked = skd_ir_is_masked(opcode);
	SKDLength count = 0;
	SKDUint32 mask = 0;
	if (skd_ir_names_type(opcode)) {
		const SKDIRArgOperand type = { SKD_IR_ARG_TYPE, 0, 0, 0 };
		skd_ir_push_arg_operand(operands, &count, type);
	}
	for skd_slice_enumerate(i, params) {
		const SKDUint32 group = skd_ir_operand_bit(skd_slice_load(params, i), masked);
		const SKDIRArgOperand value = { SKD_IR_ARG_VALUE, (SKDUint32)i, 0, 0 };
		mask |= group;
		if (group == 0) {
			skd_ir_push_arg_operand(operands, &count, value);
		}
	}
	if (!masked) {
		return count;
	}
	const SKDIRArgOperand bits = { SKD_IR_ARG_MASK, 0, 0, mask };
	skd_ir_push_arg_operand(operands, &count, bits);
	for (SKDUint32 bit = 1; bit != 0 && bit <= mask; bit <<= 1) {
		for skd_slice_enumerate(i, params) {
			const SKDType* const group = skd_slice_load(params, i);
			const SKDBool grouped = skd_ir_operand_bit(group, masked) == bit;
			for (SKDLength n_fields = grouped ? skd_type_length(group) : 0, j = 0; j < n_fields; j++) {
				const SKDIRArgOperand field = { SKD_IR_ARG_FIELD, (SKDUint32)i, (SKDUint32)j, 0 };
				skd_ir_push_arg_operand(operands, &count, field);
			}
		}
	}
	return count;
}

const SKDType* skd_ir_arg_operand_type(const SKDType* callee, SKDIRArgOperand operand) {
	const SKDType* const param = skd_slice_load(skd_type_params(callee), operand.param);
	switch (operand.kind) {
	case SKD_IR_ARG_FIELD: return skd_type_member(param, operand.field);
	case SKD_IR_ARG_MASK: return &SKD_TYPE_U32;
	default: return param;
	}
}

SKDBool skd_ir_fits_opcode(const SKDType* callee, SKDUint32 opcode) {
	const SKDIROpcodeRow* const row = &SKD_IR_OPCODES[opcode];
	const SKDLength n_results = skd_slice_length(skd_type_results(callee));
	SKDIRArgOperand operands[SKD_IR_LIMIT];
	const SKDLength n_operands = skd_ir_arg_operands(callee, opcode, operands);
	return n_operands >= row->least && n_operands <= row->most && n_results == row->results;
}

SKDBool skd_ir_is_atomic(SKDUint32 opcode) {
	return SKD_IR_OPCODES[opcode].typing == SKD_IR_TYPING_ATOMIC;
}

SKDBool skd_ir_is_scan(SKDUint32 opcode) {
	return skd_ir_fixed(opcode) == SKD_IR_FIXED_SCAN;
}

SKDLength skd_ir_find_invalid_operand(SKDUint32 opcode, SKDIRValues operands) {
	for skd_slice_enumerate(i, operands) {
		if (!skd_ir_word_fits(skd_ir_word(opcode, i), skd_slice_load(operands, i))) {
			return i;
		}
	}
	return skd_slice_length(operands);
}

SKDUint64 skd_ir_identity(SKDUint32 opcode, SKDScalarType scalar) {
	const SKDUint64 ones = scalar.bits == 64 ? ~0ull : (1ull << scalar.bits) - 1;
	switch (opcode) {
	case SKD_IR_SIMDIMUL: return 1;
	case SKD_IR_SIMDIMIN: return ones >> 1;
	case SKD_IR_SIMDIMAX: return ones ^ ones >> 1;
	case SKD_IR_SIMDUMIN: case SKD_IR_SIMDBAND: return ones;
	case SKD_IR_SIMDLAND: return 1;
	case SKD_IR_SIMDFMUL: return skd_f32_bits(1.0f);
	case SKD_IR_SIMDFMIN: case SKD_IR_SIMDFMAX:
		return skd_f32_pack(opcode == SKD_IR_SIMDFMAX, SKD_F32_UEXP_MAX, 0);
	default: return 0;
	}
}

SKDLength skd_ir_image_mask(SKDUint32 opcode) {
	return SKD_IR_FIXED_ROWS[skd_ir_fixed(opcode)].image;
}

#define ALL 0xffffffffu
#define D(dimension) (1u << SKD_IMAGE_##dimension)
#define COORDINATES SKD_IR_IMAGE_COORDINATE_LANES

const SKDIRImageOperandRow SKD_IR_IMAGE_OPERANDS[] = {
#define SKD(name, bit, operands, kind, lanes, elements, constant, dimensions) \
	{ bit, operands, SKD_KINDS_##kind, lanes, elements, dimensions, constant },
#include "tab/ir_image_operand.inl"
};

#undef COORDINATES
#undef D
#undef ALL

static const SKDUint32 SKD_IR_IMAGE_WIDER[] = {
	0
#define SKD(name, bit, operands, ...) | ((operands) > 0 ? (SKDUint32)(bit) : 0u)
#include "tab/ir_image_operand.inl"
	, 0
#define SKD(name, bit, operands, ...) | ((operands) > 1 ? (SKDUint32)(bit) : 0u)
#include "tab/ir_image_operand.inl"
};

#define SKD(name, bit, operands, ...) SKD_STATIC_ASSERT((operands) <= 2, SKD_IR_IMAGE_##name);
#include "tab/ir_image_operand.inl"

static SKDLength skd_ir_image_position(SKDUint32 opcode, SKDUint32 bits) {
	return skd_ir_image_mask(opcode) + 1 + skd_popcount(bits & SKD_IR_IMAGE_WIDER[0])
	     + skd_popcount(bits & SKD_IR_IMAGE_WIDER[1]);
}

SKDLength skd_ir_image_layout(SKDUint32 opcode, SKDUint32 bits, SKDLength* positions) {
	SKDLength at = skd_ir_image_mask(opcode) + 1;
	for (SKDLength i = 0; i < SKD_IR_IMAGE_OPERAND_COUNT; i++) {
		const SKDIRImageOperandRow* const row = &SKD_IR_IMAGE_OPERANDS[i];
		const SKDBool present = (bits & row->bit) != 0;
		positions[i] = present ? at : SKD_LENGTH_MAX;
		at += present ? row->operands : 0;
	}
	return at;
}

SKDLength skd_ir_image_operand(const SKDIRInst* inst, SKDIRImageOperand bit) {
	const SKDUint32 opcode = skd_ir_opcode(inst);
	const SKDUint32 bits = skd_ir_index(inst, skd_ir_image_mask(opcode));
	const SKDLength count = skd_slice_length(skd_ir_operands(inst));
	const SKDUint32 below = bits & ((SKDUint32)bit - 1);
	return (bits & (SKDUint32)bit) != 0 ? skd_ir_image_position(opcode, below) : count;
}


SKDBool skd_ir_is_constant(const SKDIRFunction* function, const SKDIRInst* inst, SKDLength index) {
	const SKDType* const base = skd_type_nonref(skd_ir_value_type(function, skd_ir_index(inst, 0)));
	const SKDLength length = base ? skd_type_length(base) : 0;
	return skd_ir_is_literal_at(inst, index) && (length == 0 || skd_ir_index(inst, index) < length);
}

const SKDIRInst* skd_ir_operand_def(const SKDIRFunction* function, const SKDIRInst* inst,
                                    SKDLength index)
{
	const SKDUint32 value = skd_ir_index(inst, index);
	return skd_ir_is_literal_at(inst, index)
		? SKD_NULLPTR
		: skd_slice_addr(function->values, value)->def;
}

static SKDLength skd_ir_encoded_size(SKDUint32 opcode, const SKDIROperand* operands,
                                     SKDUint32 count)
{
	SKDLength literals = 0;
	SKDBool more = false, wide = false;
	for (SKDUint32 i = 0; i < count; i++) {
		if (!operands[i].literal) {
			continue;
		}
		literals++;
		more |= i >= 4;
		wide |= operands[i].wide;
	}
	const SKDLength masks = more ? (count + 27) / 32 : 0;
	return 1 + masks + skd_ir_opcode_has_result(opcode) + count + (wide ? literals : 0);
}

void skd_ir_encode(SKDIRInst* inst, SKDUint32 opcode, SKDUint32 flags, SKDIRValue result,
                   const SKDIROperand* operands, SKDUint32 count)
{
	SKDUint32* const words = (SKDUint32*)inst;
	const SKDBool has_result = skd_ir_opcode_has_result(opcode);
	SKDUint32 word = opcode | flags << SKD_IR_FLAGS_SHIFT | count << SKD_IR_COUNT_SHIFT;
	for (SKDUint32 i = 0; i < count; i++) {
		if (!operands[i].literal) {
			continue;
		}
		word |= i < 4 ? 1u << (SKD_IR_LITERAL_SHIFT + i) : SKD_IR_MORE;
		if (operands[i].wide) {
			word |= SKD_IR_WIDE;
		}
	}
	const SKDLength masks = skd_ir_masks(word);
	SKDUint32* const values = words + 1 + masks + has_result;
	SKDUint32* high = values + count;
	words[0] = word;
	skd_memory_fill(words + 1, 0, sizeof(SKDUint32) * masks);
	if (has_result) {
		words[1 + masks] = result;
	}
	for (SKDUint32 i = 0; i < count; i++) {
		values[i] = operands[i].word;
		if (operands[i].literal && i >= 4) {
			words[1 + (i - 4) / 32] |= 1u << ((i - 4) % 32);
		}
		if (operands[i].literal && (word & SKD_IR_WIDE)) {
			*high++ = operands[i].high;
		}
	}
}

SKDBool skd_ir_inst_new(SKDContext* ctx, const SKDAllocator* allocator, SKDUint32 opcode,
                        SKDUint32 flags, SKDIRValue result, const SKDIROperand* operands,
                        SKDUint32 count, SKDIRInst** inst)
{
	const SKDLength size = opcode == SKD_IR_PHI
		? 2 + (count + 27) / 32 + 2 * (SKDLength)count
		: skd_ir_encoded_size(opcode, operands, count);
	const SKDLength bytes = sizeof(SKDUint32) * size;
	SKDIRInst* const encoded =
		(SKDIRInst*)skd_alloc(ctx, allocator, bytes, SKD_ALIGNOF(SKDUint32), false);
	if (!encoded) {
		return false;
	}
	skd_ir_encode(encoded, opcode, flags, result, operands, count);
	*inst = encoded;
	return true;
}

static SKDBool skd_ir_is_long(const SKDType* type) {
	return type && (type->kind == SKD_TYPE_KIND_PARAM
		? skd_type_kinds(type) != 1u << SKD_SCALAR_KIND_FLOAT
		: skd_type_scalar_of(skd_type_underlying(type)).bits == 64);
}

static SKDUint32 skd_ir_extension(const SKDType* type, SKDUint32 word) {
	const SKDBool sign = type->kind == SKD_TYPE_KIND_PARAM
	                  || skd_type_scalar_of(skd_type_underlying(type)).kind == SKD_SCALAR_KIND_SINT;
	return skd_ir_is_long(type) && sign && word >> 31 ? 0xffffffffu : 0;
}

void skd_ir_rebuild(SKDIRModule* module, SKDContext* ctx, SKDIRFunction* fn, SKDIRSlot* slot,
                    SKDIROpcode opcode, const SKDIROperand* operands, SKDUint32 count)
{
	const SKDIRInst* const inst = slot->inst;
	skd_ir_edited(module, fn);
	const SKDIRValue result = skd_ir_result(inst);
	const SKDUint32 results = skd_ir_result_count(module, fn, inst);
	const SKDAllocator* const allocator = &module->arena.allocator;
	const SKDUint32 flags = skd_ir_flags(inst);
	skd_ir_inst_new(ctx, allocator, opcode, flags, result, operands, count, &slot->inst);
	for (SKDUint32 i = 0; i < results; i++) {
		skd_slice_addr(fn->values, result + i)->def = slot->inst;
	}
}

void skd_ir_store_operand(SKDIRInst* inst, SKDLength index, SKDIROperand operand) {
	SKDIROperand operands[SKD_IR_LIMIT];
	const SKDUint32 count = inst->word >> SKD_IR_COUNT_SHIFT;
	const SKDIRValue result = skd_ir_result(inst);
	for (SKDUint32 i = 0; i < count; i++) {
		operands[i] = skd_ir_operand(inst, i);
	}
	operands[index] = operand;
	skd_ir_encode(inst, skd_ir_opcode(inst), skd_ir_flags(inst), result, operands, count);
}

// Breaks inside a nested loop belong to that loop.
static SKDBool skd_ir_breaks(const SKDIRFunction* fn, const SKDIRBlock* block) {
	for (; block; block = skd_ir_next(fn, block)) {
		for skd_slice_each(const SKDIRSlot, elem, block->insts) {
			const SKDIRInst* const inst = elem->inst;
			const SKDIROpcode opcode = skd_ir_opcode(inst);
			const SKDUint32 blocks = opcode == SKD_IR_LOOP ? 0 : skd_ir_opcode_blocks(opcode);
			if (opcode == SKD_IR_BREAK) {
				return true;
			}
			for (SKDUint32 j = 0; j < blocks; j++) {
				if (skd_ir_breaks(fn, skd_ir_block(fn, inst, j))) {
					return true;
				}
			}
		}
	}
	return false;
}

static SKDIRSymbol* skd_ir_symbol_at(SKDIRModule* module, SKDUint32 kind, SKDLength id) {
	if (kind == SKD_IR_SYMBOL_FUNCTION) {
		return &skd_slice_load(module->functions, id)->symbol;
	} else if (kind == SKD_IR_SYMBOL_TEMPLATE) {
		return &skd_slice_load(module->templates, id)->symbol;
	} else if (kind == SKD_IR_SYMBOL_GLOBAL) {
		return &skd_slice_load(module->globals, id)->symbol;
	}
	return &skd_slice_addr(module->aliases, id)->symbol;
}

static SKDBool skd_ir_symbols_moved(const SKDIRSymbolTable* table, const void* const* buffers,
                                    const SKDLength* lengths)
{
	for (SKDUint32 kind = 0; kind < SKD_IR_SYMBOL_COUNT; kind++) {
		if (buffers[kind] != table->buffers[kind] || lengths[kind] < table->lengths[kind]) {
			return true;
		}
	}
	return false;
}

typedef struct SKDIRSymbolKey SKDIRSymbolKey;

struct SKDIRSymbolKey {
	SKDString       name;
	SKDIRSymbolKind kind;
};

static SKDUint64 skd_ir_symbol_hash(SKDString name, SKDIRSymbolKind kind) {
	return skd_hash_u32(skd_hash_string(SKD_HASH_SEED, name), (SKDUint32)kind);
}

static SKDBool skd_ir_symbol_equal(const void* udata, SKDUint32 value, const void* key) {
	SKDIRModule* const module = (SKDIRModule*)udata;
	const SKDIRSymbolKey* const want = (const SKDIRSymbolKey*)key;
	const SKDIRSymbolKind kind = SKD_IR_SYMBOL_KIND(value);
	if (kind != want->kind) {
		return false;
	}
	const SKDIRSymbol* const symbol = skd_ir_symbol_at(module, kind, SKD_IR_SYMBOL_ID(value));
	return skd_string_equal(symbol->name, want->name);
}

static SKDBool skd_ir_index_symbols(SKDIRModule* module, SKDContext* ctx) {
	SKDIRSymbolTable* const table = &module->symbols;
	const SKDAllocator* const allocator = &module->arena.allocator;
	const void* const buffers[SKD_IR_SYMBOL_COUNT] = {
		skd_slice_data(module->functions), skd_slice_data(module->templates),
		skd_slice_data(module->globals), skd_slice_data(module->aliases)
	};
	const SKDLength lengths[SKD_IR_SYMBOL_COUNT] = {
		skd_slice_length(module->functions), skd_slice_length(module->templates),
		skd_slice_length(module->globals), skd_slice_length(module->aliases)
	};
	if (skd_ir_symbols_moved(table, buffers, lengths)) {
		skd_table_clear(&table->by_name);
		for (SKDUint32 kind = 0; kind < SKD_IR_SYMBOL_COUNT; kind++) {
			if (table->next[kind]) {
				skd_vec_clear(table->next[kind]);
			}
		}
		skd_memory_fill(table->lengths, 0, sizeof table->lengths);
	}
	for (SKDUint32 kind = 0; kind < SKD_IR_SYMBOL_COUNT; kind++) {
		if (lengths[kind] == table->lengths[kind]) {
			table->buffers[kind] = buffers[kind];
			continue;
		}
		if (!table->next[kind] && !skd_vec_new(ctx, table->next[kind], allocator, lengths[kind])) {
			return false;
		}
		if (!skd_vec_resize(ctx, table->next[kind], lengths[kind])) {
			return false;
		}
		for (SKDLength id = table->lengths[kind]; id < lengths[kind]; id++) {
			const SKDIRSymbol* const symbol = skd_ir_symbol_at(module, kind, id);
			const SKDIRSymbolKey key = { symbol->name, (SKDIRSymbolKind)kind };
			const SKDUint64 hash = skd_ir_symbol_hash(symbol->name, (SKDIRSymbolKind)kind);
			const SKDUint32 packed = SKD_IR_SYMBOL_PACK(kind, id);
			SKDLength slot = SKD_TABLE_START;
			SKDUint32 head = 0;
			if (skd_table_next(&table->by_name, hash, skd_ir_symbol_equal, module, &key, &slot, &head)) {
				table->next[kind][id] = SKD_IR_SYMBOL_ID(head) + 1;
				skd_table_replace(&table->by_name, slot, packed);
			} else {
				table->next[kind][id] = 0;
				if (!skd_table_insert(ctx, &table->by_name, hash, packed)) {
					return false;
				}
			}
			table->lengths[kind] = id + 1;
		}
		table->buffers[kind] = buffers[kind];
	}
	return true;
}

SKDBool skd_ir_find_symbol(SKDIRModule* module, SKDContext* ctx, SKDString name,
                           SKDIRSymbolKind kind, SKDLength* cursor, SKDUint32* id)
{
	SKDIRSymbolTable* const table = &module->symbols;
	if (*cursor == SKD_TABLE_START) {
		const SKDIRSymbolKey key = { name, kind };
		const SKDUint64 hash = skd_ir_symbol_hash(name, kind);
		SKDLength slot = SKD_TABLE_START;
		SKDUint32 value = 0;
		if (!skd_ir_index_symbols(module, ctx)
		 || !skd_table_next(&table->by_name, hash, skd_ir_symbol_equal, module, &key, &slot, &value))
		{
			*cursor = 0;
			return false;
		}
		const SKDUint32 head = SKD_IR_SYMBOL_ID(value);
		*id = head;
		*cursor = table->next[kind][head];
		return true;
	} else if (*cursor == 0) {
		return false;
	}
	const SKDUint32 current = (SKDUint32)(*cursor - 1);
	*id = current;
	*cursor = table->next[kind][current];
	return true;
}

typedef struct SKDIRSummarize SKDIRSummarize;

struct SKDIRSummarize {
	SKDContext*          ctx;
	const SKDIRModule*   module;
	const SKDIRFunction* function;
	SKDIRSummary*        summary;
	SKDVec(SKDUint32)    calls;
	SKDVec(SKDUint32)    globals;
};

static SKDBool skd_ir_summarize(void* udata, SKDIRInst* inst) {
	SKDIRSummarize* const s = (SKDIRSummarize*)udata;
	SKDIRSummary* const summary = s->summary;
	const SKDIROpcode op = skd_ir_opcode(inst);
	const SKDUint32 effect = skd_ir_effect(inst);
	const SKDBool memory = op == SKD_IR_LOAD || op == SKD_IR_STORE;
	const SKDType* const ref =
		skd_ir_value_type(s->function, memory ? skd_ir_index(inst, 0) : SKD_IR_VALUE_NONE);
	summary->opcodes[op / 64] |= 1ull << op % 64;
	summary->insts++;
	summary->units += 1u + skd_ir_result_count(s->module, s->function, inst)
	                + skd_slice_length(skd_ir_operands(inst));
	summary->flags |= SKD_IR_OPCODES[op].phase == SKD_IR_PHASE_CONST ? SKD_IR_SUMMARY_CONST_OPS : 0;
	summary->flags |= op == SKD_IR_RETURN ? SKD_IR_SUMMARY_RETURNS : 0;
	if (op == SKD_IR_GLOBAL) {
		skd_vec_push(s->ctx, s->globals, skd_ir_index(inst, 0));
	}
	if (op == SKD_IR_CALL) {
		skd_vec_push(s->ctx, s->calls, skd_ir_index(inst, 0));
	} else if (op == SKD_IR_IMGLOAD || (op == SKD_IR_LOAD && !skd_type_in(ref, SKD_SPACE_CONSTANT))) {
		summary->effects |= SKD_IR_PASS_EFFECT_READS;
	} else if ((effect & SKD_IR_EFFECT_IMPURE) && (op < SKD_IR_IF || op == SKD_IR_KILL)) {
		summary->effects |= SKD_IR_PASS_EFFECT_IMPURE;
	}
	summary->effects |= (SKDUint16)(effect & SKD_IR_EFFECT_CONVERGENT);
	if (op == SKD_IR_DEMOTE) {
		summary->effects |= SKD_IR_PASS_EFFECT_DEMOTES;
	} else if (op == SKD_IR_KILL) {
		summary->effects |= SKD_IR_PASS_EFFECT_KILLS;
	} else if (op == SKD_IR_ISHELPERLANE) {
		summary->effects |= SKD_IR_PASS_EFFECT_HELPER;
	} else if (op == SKD_IR_IMGSTORE || (op == SKD_IR_STORE && !skd_type_in(ref, SKD_SPACE_THREAD))) {
		summary->effects |= SKD_IR_PASS_EFFECT_WRITES;
	} else if (op == SKD_IR_INPUT && skd_ir_index(inst, 0) == SKD_IR_CONTEXT_SIMDGROUPID) {
		summary->effects |= SKD_IR_PASS_EFFECT_GROUP_ID;
	} else if (op == SKD_IR_INPUT && skd_ir_index(inst, 0) == SKD_IR_CONTEXT_SIMDGROUPCOUNT) {
		summary->effects |= SKD_IR_PASS_EFFECT_GROUP_COUNT;
	}
	return true;
}

const SKDIRSummary* skd_ir_summary(SKDIRModule* module, const SKDIRFunction* fn, SKDContext* ctx) {
	SKDIRSummaries* const summaries = &module->summaries;
	const SKDAllocator* const allocator = &module->arena.allocator;
	SKDUint32 found = 0;
	SKDIRSummarize s;
	if (!summaries->keys) {
		skd_map_new(ctx, summaries, allocator, skd_acquire_seed(ctx), 16);
	}
	if (!skd_map_find(skd_pointer, summaries, fn, &found)) {
		SKDIRSummary blank;
		skd_memory_fill(&blank, 0, sizeof blank);
		blank.stale = true;
		found = (SKDUint32)skd_vec_length(summaries->keys);
		skd_map_insert(ctx, skd_pointer, summaries, fn, blank);
	}
	SKDIRSummary* const summary = &summaries->values[found];
	if (!summary->stale && summary->epoch == module->epoch) {
		return summary;
	}
	SKDUint32* const names = summary->names;
	const SKDLength capacity = summary->capacity;
	skd_memory_fill(summary, 0, sizeof *summary);
	summary->epoch = module->epoch;
	summary->effects = skd_ir_body(fn) ? 0 : SKD_IR_PASS_EFFECT_IMPURE;
	s.ctx = ctx;
	s.module = module;
	s.function = fn;
	s.summary = summary;
	s.calls = skd_acquire_scratch_vec(ctx, SKDUint32, 16);
	s.globals = skd_acquire_scratch_vec(ctx, SKDUint32, 16);
	skd_ir_visit(fn, skd_ir_body(fn), skd_ir_summarize, &s);
	summary->calls = skd_vec_length(s.calls);
	summary->count = summary->calls + skd_vec_length(s.globals);
	summary->names = names;
	summary->capacity = capacity;
	if (summary->count > capacity) {
		summary->names = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint32, summary->count, false);
		summary->capacity = summary->count;
	}
	for (SKDLength i = 0; i < summary->count; i++) {
		summary->names[i] = i < summary->calls ? s.calls[i] : s.globals[i - summary->calls];
	}
	skd_release_scratch_vec(ctx, s.globals);
	skd_release_scratch_vec(ctx, s.calls);
	return summary;
}

void skd_ir_edited(const SKDIRModule* module, const SKDIRFunction* fn) {
	SKDIRSummaries* const summaries = &((SKDIRModule*)module)->summaries;
	SKDUint32 found = 0;
	if (summaries->keys && skd_map_find(skd_pointer, summaries, fn, &found)) {
		summaries->values[found].stale = true;
	}
}

void skd_ir_renumbered(SKDIRModule* module) {
	module->epoch++;
}

const SKDIRGlobal* skd_ir_find_unset(SKDIRModule* module, const SKDIRFunction* fn, SKDContext* ctx)
{
	const SKDIRSummary* const summary = skd_ir_summary(module, fn, ctx);
	for (SKDLength i = summary->calls; i < summary->count; i++) {
		const SKDIRGlobal* const global = skd_slice_load(module->globals, summary->names[i]);
		if (skd_ir_global_is_unset(global)) {
			return global;
		}
	}
	return SKD_NULLPTR;
}

static SKDBool skd_ir_flow_add(void* udata, SKDIRInst* inst) {
	SKDIRFlow* const flow = (SKDIRFlow*)udata;
	const SKDIRValues operands = skd_ir_operands(inst);
	const SKDUint32 number = (SKDUint32)skd_vec_length(flow->insts);
	skd_vec_push(flow->ctx, flow->insts, inst);
	for skd_slice_enumerate(i, operands) {
		if (!skd_ir_is_literal_at(inst, i)) {
			const SKDIRValue value = skd_slice_load(operands, i);
			const SKDIRUse use = { number, flow->heads[value] };
			skd_vec_push(flow->ctx, flow->uses, use);
			flow->heads[value] = (SKDUint32)skd_vec_length(flow->uses);
		}
	}
	return true;
}

void skd_ir_flow_init(SKDIRFlow* flow, const SKDIRFunction* fn, SKDIRFlowTransfer transfer,
                      void* udata, SKDContext* ctx)
{
	const SKDLength n_values = skd_slice_length(fn->values);
	flow->fn = fn;
	flow->ctx = ctx;
	flow->transfer = transfer;
	flow->udata = udata;
	flow->scratch = skd_acquire_scratch(ctx);
	flow->heads = SKD_ALLOC_ARRAY(ctx, &flow->scratch->allocator, SKDUint32, n_values, true);
	flow->uses = skd_acquire_scratch_vec(ctx, SKDIRUse, 64);
	flow->insts = skd_acquire_scratch_vec(ctx, SKDIRInst*, 64);
	skd_ir_visit(fn, skd_ir_body(fn), skd_ir_flow_add, flow);
	flow->pending = skd_acquire_scratch_vec(ctx, SKDUint32, 64);
	skd_bitset_init(ctx, &flow->queued, &flow->scratch->allocator, skd_ir_flow_count(flow));
}

void skd_ir_flow_fini(SKDIRFlow* flow) {
	skd_release_scratch_vec(flow->ctx, flow->pending);
	skd_release_scratch_vec(flow->ctx, flow->insts);
	skd_release_scratch_vec(flow->ctx, flow->uses);
	skd_release_scratch(flow->ctx, flow->scratch);
}

void skd_ir_flow_push(SKDIRFlow* flow, SKDUint32 number) {
	if (!skd_bitset_test(&flow->queued, number)) {
		skd_bitset_mark(&flow->queued, number);
		skd_vec_push(flow->ctx, flow->pending, number);
	}
}

void skd_ir_flow_push_all(SKDIRFlow* flow) {
	for (SKDLength number = skd_ir_flow_count(flow); number != 0; number--) {
		skd_ir_flow_push(flow, (SKDUint32)number - 1);
	}
}

void skd_ir_flow_changed(SKDIRFlow* flow, SKDIRValue value) {
	for (SKDUint32 at = flow->heads[value]; at != 0; at = flow->uses[at - 1].next) {
		skd_ir_flow_push(flow, flow->uses[at - 1].number);
	}
}

void skd_ir_flow_run(SKDIRFlow* flow) {
	while (skd_vec_length(flow->pending) != 0) {
		const SKDUint32 number = skd_vec_pop(flow->pending);
		skd_bitset_clear(&flow->queued, number);
		flow->transfer(flow, number);
	}
}

void skd_ir_spread_mark(SKDIRSpread* spread, SKDIRValue value) {
	if (!skd_bitset_test(spread->values, value)) {
		skd_bitset_mark(spread->values, value);
		skd_ir_flow_changed(&spread->flow, value);
	}
}

static void skd_ir_spread_transfer(SKDIRFlow* flow, SKDUint32 number) {
	SKDIRSpread* const spread = (SKDIRSpread*)flow->udata;
	const SKDIRFunction* const fn = flow->fn;
	const SKDIRInst* const inst = skd_ir_flow_inst(flow, number);
	const SKDIRValue result = skd_ir_result(inst);
	if (skd_ir_opcode(inst) == SKD_IR_STORE) {
		skd_ir_spread_mark(spread, skd_ir_handle_root(fn, skd_ir_index(inst, 0)));
	}
	for (SKDUint32 n = skd_ir_result_count(spread->module, fn, inst), i = 0; i < n; i++) {
		skd_ir_spread_mark(spread, result + i);
	}
}

void skd_ir_spread_init(SKDIRSpread* spread, const SKDIRModule* module, const SKDIRFunction* fn,
                        SKDBitset* values, SKDContext* ctx)
{
	spread->module = module;
	spread->values = values;
	skd_ir_flow_init(&spread->flow, fn, skd_ir_spread_transfer, spread, ctx);
}

// Parameters of functions other than entry points are non-uniform, and so are the results of calls
// and nuri, whatever their operands.
void skd_ir_find_nonuniform(const SKDIRModule* module, const SKDIRFunction* fn, SKDBitset* values,
                            SKDContext* ctx)
{
	const SKDLength n_args = fn->stage == SKD_IR_STAGE_NONE ? skd_slice_length(fn->args) : 0;
	SKDIRSpread spread;
	skd_bitset_clear_range(values, 0, values->size);
	skd_ir_spread_init(&spread, module, fn, values, ctx);
	for (SKDLength i = 0; i < n_args; i++) {
		skd_ir_spread_mark(&spread, skd_slice_load(fn->args, i));
	}
	for skd_slice_enumerate(value, fn->values) {
		const SKDIRInst* const def = skd_slice_addr(fn->values, value)->def;
		const SKDIROpcode opcode = def ? skd_ir_opcode(def) : SKD_IR_NOP;
		if (opcode == SKD_IR_NURI || opcode == SKD_IR_CALL) {
			skd_ir_spread_mark(&spread, (SKDIRValue)value);
		}
	}
	skd_ir_flow_run(&spread.flow);
	skd_ir_flow_fini(&spread.flow);
}

// Instructions are visited before the nested blocks, and blocks a branch leads to after the block
// it ends. Null blocks are empty.
SKDBool skd_ir_visit(const SKDIRFunction* fn, const SKDIRBlock* block, SKDIRVisit visit,
                     void* udata)
{
	for (; block; block = skd_ir_next(fn, block)) {
		for skd_slice_each(const SKDIRSlot, elem, block->insts) {
			SKDIRInst* const inst = elem->inst;
			if (!visit(udata, inst)) {
				return false;
			}
			for (SKDUint32 m = skd_ir_opcode_blocks(skd_ir_opcode(inst)), j = 0; j < m; j++) {
				if (!skd_ir_visit(fn, skd_ir_block(fn, inst, j), visit, udata)) {
					return false;
				}
			}
		}
	}
	return true;
}

SKDBool skd_ir_falls_through(const SKDIRFunction* fn, const SKDIRInst* inst) {
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	switch (opcode) {
	case SKD_IR_IF: case SKD_IR_IF_CONST:
		return skd_ir_block_yields(fn, skd_ir_block(fn, inst, 0))
		    || skd_ir_block_yields(fn, skd_ir_block(fn, inst, 1));
	case SKD_IR_LOOP:
		return skd_ir_breaks(fn, skd_ir_block(fn, inst, 0));
	default:
		return opcode < SKD_IR_YIELD;
	}
}

static const SKDString SKD_IR_FAST_NAMES[] = {
#define SKD(name, text, selector, ...) SKD_STRING_INIT(text),
#include "tab/ir_fast.inl"
};

SKDString skd_ir_fast_name(SKDIRFastBit bit) {
	return SKD_IR_FAST_NAMES[bit];
}

SKDUint32 skd_ir_fast_imply(SKDUint32 fast) {
	return fast & SKD_IR_FAST_ALLOWTRANSFORM
		? fast | SKD_IR_FAST_ALLOWREASSOC | SKD_IR_FAST_ALLOWCONTRACT
		: fast;
}

SKDUint32 skd_ir_block_fast(const SKDIRBlock* block) {
	return skd_ir_fast_imply(block->fast);
}

void skd_ir_inst_erase(const SKDIRModule* module, SKDIRFunction* fn, const SKDIRInst* inst) {
	skd_ir_edited(module, fn);
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDIRValue result = skd_ir_result(inst);
	const SKDUint32 count = skd_ir_result_count(module, fn, inst);
	for (SKDUint32 i = 0; i < count; i++) {
		SKDIRValueInfo* const info = skd_slice_addr(fn->values, result + i);
		if (info->def == inst) {
			info->def = SKD_NULLPTR;
		}
	}
	for (SKDUint32 n = skd_ir_opcode_blocks(opcode), i = 0; i < n; i++) {
		skd_ir_block_erase(module, fn, skd_ir_block(fn, inst, i));
	}
	if (opcode == SKD_IR_BR) {
		const SKDUint32 target = *skd_slice_data(skd_ir_operands(inst));
		skd_ir_block_erase(module, fn, skd_slice_load(fn->blocks, target));
	}
}

void skd_ir_block_erase(const SKDIRModule* module, SKDIRFunction* fn, const SKDIRBlock* block) {
	for (; block; block = skd_ir_next(fn, block)) {
		for skd_slice_each(const SKDIRSlot, elem, block->insts) {
			if (skd_ir_opcode(elem->inst) != SKD_IR_BR) {
				skd_ir_inst_erase(module, fn, elem->inst);
			}
		}
	}
}

static void skd_ir_compact_block(const SKDIRFunction* fn, const SKDIRBlock* block,
                                 SKDIRBlock** table, SKDUint32* count)
{
	while (block) {
		const SKDIRBlock* next = SKD_NULLPTR;
		for skd_slice_each(const SKDIRSlot, elem, block->insts) {
			const SKDIRInst* const inst = elem->inst;
			const SKDIROpcode opcode = skd_ir_opcode(inst);
			const SKDBool branch = opcode == SKD_IR_BR;
			const SKDUint32 arms = branch ? 1 : skd_ir_opcode_blocks(opcode);
			const SKDIRValues operands = skd_ir_operands(inst);
			SKDUint32* const numbers = skd_slice_end(operands) - arms;
			const SKDUint32 first = *count;
			for (SKDUint32 k = 0; k < arms; k++) {
				table[(*count)++] = skd_slice_load(fn->blocks, numbers[k]);
				numbers[k] = first + k;
			}
			if (branch) {
				next = table[first];
				continue;
			}
			for (SKDUint32 k = 0; k < arms; k++) {
				skd_ir_compact_block(fn, table[first + k], table, count);
			}
		}
		block = next;
	}
}

void skd_ir_compact(SKDContext* ctx, SKDIRFunction* fn, const SKDAllocator* scratch) {
	SKDIRBlock** const blocks = skd_slice_data(fn->blocks);
	const SKDLength n_blocks = skd_slice_length(fn->blocks);
	SKDIRBlock** const table = SKD_ALLOC_ARRAY(ctx, scratch, SKDIRBlock*, n_blocks, false);
	SKDUint32 count = 1;
	table[0] = *blocks;
	skd_ir_compact_block(fn, table[0], table, &count);
	skd_memory_copy(blocks, table, sizeof(SKDIRBlock*) * count);
	fn->blocks = skd_agg(SKDIRBlocks){ blocks, count };
}

void skd_ir_module_init(SKDIRModule* module, SKDContext* ctx) {
	skd_memory_fill(module, 0, sizeof *module);
	skd_arena_init(&module->arena, ctx->system->allocator, 0);
	skd_ir_module_reset(module, ctx);
}

void skd_ir_module_reset(SKDIRModule* module, SKDContext* ctx) {
	const SKDLength size = (SKDLength)((SKDUint8*)(module + 1) - (SKDUint8*)&module->name);
	const SKDAllocator* const allocator = &module->arena.allocator;
	skd_memory_fill(&module->name, 0, size);
	skd_table_init(&module->naming, allocator, skd_acquire_seed(ctx));
	skd_type_table_init(&module->types, allocator, skd_acquire_seed(ctx));
	skd_table_init(&module->symbols.by_name, allocator, skd_acquire_seed(ctx));
}

static void skd_ir_strip_block(SKDIRBlock* block) {
	for skd_slice_each(SKDIRSlot, slot, block->insts) {
		slot->location = SKD_LOCATION_NONE;
	}
}

static void skd_ir_strip_functions(SKDIRFunctions functions) {
	for skd_slice_each(SKDIRFunction* const, elem, functions) {
		const SKDIRBlocks blocks = (*elem)->blocks;
		(*elem)->symbol.file = SKD_IR_FILE_NONE;
		for skd_slice_each(SKDIRBlock* const, block, blocks) {
			skd_ir_strip_block(*block);
		}
	}
}

void skd_ir_strip(SKDIRModule* module) {
	skd_memory_fill(&module->files, 0, sizeof module->files);
	for skd_slice_each(SKDIRAlias, elem, module->aliases) {
		elem->symbol.file = SKD_IR_FILE_NONE;
	}
	for skd_slice_each(SKDIRGlobal* const, elem, module->globals) {
		(*elem)->symbol.file = SKD_IR_FILE_NONE;
	}
	skd_ir_strip_functions(module->functions);
	skd_ir_strip_functions(module->templates);
}

void skd_ir_module_fini(SKDIRModule* module) {
	skd_arena_fini(&module->arena);
	skd_memory_fill(module, 0, sizeof *module);
}

typedef struct SKDIRRule      SKDIRRule;
typedef struct SKDIRTypingRow SKDIRTypingRow;


enum SKDIRRuleKind {
	SKD_IR_RULE_NONE,
	SKD_IR_RULE_VALUE,
	SKD_IR_RULE_NUMBER,
	SKD_IR_RULE_NUMERIC,
	SKD_IR_RULE_VECTOR,
	SKD_IR_RULE_SQUARE,
	SKD_IR_RULE_DOMAIN,
	SKD_IR_RULE_SAME,
	SKD_IR_RULE_SPLAT,
	SKD_IR_RULE_LANE
};
typedef enum SKDIRRuleKind SKDIRRuleKind;

enum SKDIRColumn {
	SKD_IR_COLUMN_R,
	SKD_IR_COLUMN_S,
	SKD_IR_COLUMN_A,
	SKD_IR_COLUMN_B,
	SKD_IR_COLUMN_C,
	SKD_IR_COLUMN_REST,
	SKD_IR_COLUMN_COUNT
};
typedef enum SKDIRColumn SKDIRColumn;

typedef struct SKDIRTypingView SKDIRTypingView;

struct SKDIRTypingView {
	const SKDIRInstTypes* types;
	const SKDType*        columns[SKD_IR_COLUMN_REST];
	SKDUint32             kinds;
};

typedef SKDBool (*SKDIRCheck)(const SKDIRTypingView* view);

enum SKDIRLiteralKind {
	SKD_IR_LITERAL_RULES,
	SKD_IR_LITERAL_I32,
	SKD_IR_LITERAL_U32,
	SKD_IR_LITERAL_CALL,
	SKD_IR_LITERAL_RETURN,
	SKD_IR_LITERAL_INSERT,
	SKD_IR_LITERAL_TARGET,
	SKD_IR_LITERAL_CONSTRUCT,
	SKD_IR_LITERAL_SAMPLE,
	SKD_IR_LITERAL_PICK
};
typedef enum SKDIRLiteralKind SKDIRLiteralKind;

enum {
	SKD_IR_RULE_AS_COLUMN     = 0xfe, // as many lanes or bits as the column of the rule
	SKD_IR_RULE_ONE_OR_COLUMN = 0xff  // one lane or as many lanes as the column of the rule
};

struct SKDIRRule {
	SKDUint8 kind;
	SKDUint8 column;
	SKDUint8 kinds;
	SKDUint8 lanes;
	SKDUint8 bits;
};

struct SKDIRTypingRow {
	SKDIRCheck check;
	SKDUint8   literal;
	SKDBool    refers;
	SKDBool    matrices;
	SKDBool    declarable;
	SKDIRRule  rules[SKD_IR_COLUMN_COUNT];
};

static SKDBool skd_ir_has_kinds(const SKDType* type, SKDUint32 mask, SKDScalarType* scalar) {
	return skd_type_lane(type, scalar) && (mask >> scalar->kind & 1) != 0;
}

static SKDBool skd_ir_is_number(const SKDType* type, SKDUint32 mask) {
	SKDScalarType scalar;
	return skd_type_component(type, &scalar) && (mask >> scalar.kind & 1) != 0;
}

static SKDBool skd_ir_has_lanes(const SKDType* type, SKDUint32 mask, SKDUint32 lanes) {
	SKDScalarType scalar;
	return skd_ir_has_kinds(type, mask, &scalar) && skd_type_lanes(type) == lanes;
}

static SKDBool skd_ir_has_bits(const SKDType* type, SKDUint32 kinds, SKDUint32 lanes,
                               SKDUint32 bits)
{
	return skd_ir_has_lanes(type, kinds, lanes) && skd_type_scalar_of(type).bits == bits;
}

static SKDBool skd_ir_is_lane_of(const SKDType* type, const SKDType* of) {
	SKDScalarType scalar;
	return type->kind == SKD_TYPE_KIND_SCALAR && skd_type_component(of, &scalar)
	    && skd_type_scalar_equal(skd_type_scalar_of(type), scalar);
}

static SKDBool skd_ir_is_splat_of(const SKDType* operand, const SKDType* result) {
	return operand == result || skd_ir_is_lane_of(operand, result);
}

// Scalars and vectors of 16- or 32-bit floats or 32-bit integers are the numbers allowed in
// GLSL.std.450.
static SKDBool skd_ir_is_numeric(const SKDType* type, SKDUint32 kinds) {
	SKDScalarType scalar;
	return skd_ir_has_kinds(type, kinds, &scalar)
	    && (scalar.bits == 32 || (scalar.kind == SKD_SCALAR_KIND_FLOAT && scalar.bits == 16));
}

static SKDBool skd_ir_is_square(const SKDType* type) {
	if (type->kind != SKD_TYPE_KIND_MATRIX || skd_type_cols(type) != skd_type_rows(type)) {
		return false;
	}
	const SKDScalarType scalar = skd_type_scalar_of(type);
	return scalar.kind == SKD_SCALAR_KIND_FLOAT && (scalar.bits == 16 || scalar.bits == 32);
}

static SKDBool skd_ir_check_count(SKDUint8 want, SKDUint32 have, SKDUint32 column) {
	if (want == 0) {
		return true;
	} else if (want == SKD_IR_RULE_ONE_OR_COLUMN && have == 1) {
		return true;
	} else if (want != SKD_IR_RULE_AS_COLUMN && want != SKD_IR_RULE_ONE_OR_COLUMN) {
		return have == want;
	}
	return have == column;
}

static SKDBool skd_ir_check_rule(const SKDIRRule* rule, const SKDType* type,
                                 const SKDIRTypingView* view)
{
	const SKDType* const of = view->columns[rule->column];
	const SKDUint32 mask = rule->kinds != 0 ? rule->kinds : view->kinds;
	const SKDUint32 lanes = of ? skd_type_lanes(of) : 0;
	const SKDUint32 bits = of ? skd_type_scalar_of(of).bits : 0;
	SKDScalarType scalar;
	if (type->kind == SKD_TYPE_KIND_POISON) {
		return true;
	}
	switch ((SKDIRRuleKind)rule->kind) {
	case SKD_IR_RULE_NONE: return true;
	case SKD_IR_RULE_SAME: return type == of;
	case SKD_IR_RULE_SPLAT: return of && skd_ir_is_splat_of(type, of);
	case SKD_IR_RULE_LANE: return of && skd_ir_is_lane_of(type, of);
	case SKD_IR_RULE_SQUARE: return skd_ir_is_square(type);
	case SKD_IR_RULE_DOMAIN: return type->kind == SKD_TYPE_KIND_DOMAIN;
	case SKD_IR_RULE_NUMBER: return skd_ir_is_number(type, mask);
	case SKD_IR_RULE_NUMERIC: return skd_ir_is_numeric(type, mask);
	case SKD_IR_RULE_VECTOR:
		return type->kind == SKD_TYPE_KIND_VECTOR && skd_ir_has_kinds(type, mask, &scalar);
	case SKD_IR_RULE_VALUE: break;
	}
	return skd_ir_has_kinds(type, mask, &scalar)
	    && skd_ir_check_count(rule->lanes, skd_type_lanes(type), lanes)
	    && skd_ir_check_count(rule->bits, scalar.bits, bits);
}

static const SKDType* skd_ir_types_operand(const SKDIRInstTypes* types, SKDLength index) {
	return index < types->count && !skd_ir_is_fixed(types->opcode, index)
		? types->operands[index].type
		: SKD_NULLPTR;
}

static SKDBool skd_ir_types_literal(const SKDIRInstTypes* types, SKDLength index, SKDUint64* value)
{
	if (index >= types->count || !types->operands[index].literal) {
		return false;
	}
	*value = types->operands[index].value;
	return true;
}

static const SKDType* skd_ir_element(const SKDType* aggregate, SKDIROperandType subscript) {
	const SKDBool unsized = skd_type_is_unsized(aggregate);
	const SKDType* const type = subscript.literal ? SKD_NULLPTR : subscript.type;
	if (aggregate->kind == SKD_TYPE_KIND_TUPLE) {
		return SKD_NULLPTR;
	} else if (subscript.literal && (unsized || subscript.value < skd_type_length(aggregate))) {
		return skd_type_member(aggregate, (SKDLength)subscript.value);
	} else if (aggregate->kind == SKD_TYPE_KIND_STRUCT) {
		return SKD_NULLPTR;
	} else if (subscript.literal || (type && type->kind == SKD_TYPE_KIND_ENUM)) {
		return skd_type_member(aggregate, 0);
	}
	return type && skd_ir_has_lanes(type, SKD_KINDS_INT, 1)
		? skd_type_member(aggregate, 0)
		: SKD_NULLPTR;
}

static const SKDType* skd_ir_types_element(const SKDIRInstTypes* types, const SKDType* aggregate,
                                           SKDLength operand)
{
	SKDIROperandType subscript = { skd_ir_types_operand(types, operand), 0, false };
	subscript.literal = skd_ir_types_literal(types, operand, &subscript.value);
	return skd_ir_element(aggregate, subscript);
}

static SKDBool skd_ir_check_none(const SKDIRTypingView* view) {
	(void)view;
	return true;
}

static SKDBool skd_ir_check_compare(const SKDIRTypingView* view) {
	const SKDType* const named = view->types->named;
	SKDScalarType scalar;
	return skd_ir_has_bits(view->columns[SKD_IR_COLUMN_R], SKD_KINDS_BOOL, skd_type_lanes(named), 32)
	    && skd_ir_has_kinds(skd_type_underlying(named), view->kinds, &scalar);
}

static SKDBool skd_ir_can_convert(const SKDType* from, const SKDType* to, SKDBool bitcast) {
	SKDScalarType a;
	SKDScalarType b;
	const SKDUint32 have = skd_type_kinds(skd_type_underlying(from));
	const SKDUint32 want = skd_type_kinds(skd_type_underlying(to));
	if (bitcast && (skd_type_is_handle(from) || skd_type_is_handle(to))) {
		return skd_type_is_handle(from)
			? skd_type_fits_handle(from, to)
			: skd_type_fits_handle(to, from);
	} else if (bitcast) {
		return skd_ir_has_kinds(from, SKD_KINDS_NUMBER, &a)
		    && skd_ir_has_kinds(to, SKD_KINDS_NUMBER, &b)
		    && a.bits * skd_type_lanes(from) == b.bits * skd_type_lanes(to);
	} else if ((want == SKD_KINDS_BOOL) != (have == SKD_KINDS_BOOL)
	        && (want == SKD_KINDS_BOOL
	         || (!skd_type_is_generic(from) && !skd_type_is_generic(to))))
	{
		return false;
	} else if (skd_type_is_key(from) || skd_type_is_key(to)) {
		return skd_type_underlying(from)->kind == SKD_TYPE_KIND_SCALAR
		    && skd_type_underlying(to)->kind == SKD_TYPE_KIND_SCALAR;
	}
	const SKDBool lanes = from->kind == SKD_TYPE_KIND_MATRIX && to->kind == SKD_TYPE_KIND_MATRIX
		? skd_type_cols(from) == skd_type_cols(to) && skd_type_rows(from) == skd_type_rows(to)
		: skd_type_lanes(from) == skd_type_lanes(to);
	return skd_ir_is_number(from, SKD_KINDS_ANY) && skd_ir_is_number(to, SKD_KINDS_ANY)
	    && from->kind == to->kind && lanes;
}

static SKDBool skd_ir_check_convert(const SKDIRTypingView* view) {
	return skd_ir_can_convert(view->columns[SKD_IR_COLUMN_A], view->columns[SKD_IR_COLUMN_R], false);
}

static SKDBool skd_ir_check_bitcast(const SKDIRTypingView* view) {
	return skd_ir_can_convert(view->columns[SKD_IR_COLUMN_A], view->columns[SKD_IR_COLUMN_R], true);
}

static SKDBool skd_ir_check_power(const SKDIRTypingView* view) {
	const SKDType* const result = view->columns[SKD_IR_COLUMN_R];
	return result->kind != SKD_TYPE_KIND_MATRIX || skd_type_cols(result) == skd_type_rows(result);
}

static SKDBool skd_ir_has_dims(const SKDType* type, const SKDType* scalar, SKDArg cols, SKDArg rows)
{
	if (!cols.type) {
		return type->kind == SKD_TYPE_KIND_VECTOR && skd_type_scalar_part(type) == scalar
		    && skd_arg_equal(skd_type_count_arg(type), rows);
	} else if (type->kind != SKD_TYPE_KIND_MATRIX || skd_type_scalar_part(type) != scalar) {
		return false;
	}
	const SKDType* const column = skd_type_member(type, 0);
	return skd_arg_equal(skd_type_count_arg(type), cols)
	    && skd_arg_equal(skd_type_count_arg(column), rows);
}

static SKDBool skd_ir_check_product(const SKDIRTypingView* view) {
	const SKDType* const a = view->columns[SKD_IR_COLUMN_A];
	SKDArg cols;
	SKDArg rows;
	return skd_type_product(a, view->columns[SKD_IR_COLUMN_B], &cols, &rows)
	    && skd_ir_has_dims(view->columns[SKD_IR_COLUMN_R], skd_type_scalar_part(a), cols, rows);
}

static SKDBool skd_ir_check_transpose(const SKDIRTypingView* view) {
	const SKDType* const a = view->columns[SKD_IR_COLUMN_A];
	return a->kind == SKD_TYPE_KIND_MATRIX
	    && skd_ir_has_dims(view->columns[SKD_IR_COLUMN_R], skd_type_scalar_part(a),
		skd_type_count_arg(skd_type_member(a, 0)), skd_type_count_arg(a));
}

static SKDBool skd_ir_check_construct(const SKDIRTypingView* view) {
	const SKDType* const result = view->columns[SKD_IR_COLUMN_R];
	SKDLength lanes = 0;
	SKDScalarType own;
	switch (result->kind) {
	case SKD_TYPE_KIND_VECTOR:
		for (SKDLength i = 0; i < view->types->count; i++) {
			const SKDType* const arg = skd_ir_types_operand(view->types, i);
			if (!arg || !skd_ir_has_kinds(arg, SKD_KINDS_ANY, &own)
			 || !skd_type_scalar_equal(own, skd_type_scalar_of(result)))
			{
				return false;
			}
			lanes += skd_type_lanes(arg);
		}
		return lanes == skd_type_lanes(result);
	case SKD_TYPE_KIND_MATRIX: case SKD_TYPE_KIND_ARRAY: case SKD_TYPE_KIND_TABLE:
	case SKD_TYPE_KIND_STRUCT:
		if (view->types->count != skd_type_length(result)) {
			return false;
		}
		for (SKDLength i = 0; i < view->types->count; i++) {
			if (skd_ir_types_operand(view->types, i) != skd_type_member(result, i)) {
				return false;
			}
		}
		return true;
	default: return false;
	}
}

static SKDBool skd_ir_check_extract(const SKDIRTypingView* view) {
	const SKDType* const aggregate = view->columns[SKD_IR_COLUMN_A];
	return view->columns[SKD_IR_COLUMN_R] == skd_ir_types_element(view->types, aggregate, 1);
}

static SKDBool skd_ir_check_insert(const SKDIRTypingView* view) {
	const SKDType* const aggregate = view->columns[SKD_IR_COLUMN_R];
	return view->columns[SKD_IR_COLUMN_B] == skd_ir_types_element(view->types, aggregate, 2);
}

// Shuffle masks are encoded with two bits per lane of the result.
static SKDBool skd_ir_check_shuffle(const SKDIRTypingView* view) {
	const SKDType* const source = view->columns[SKD_IR_COLUMN_A];
	const SKDType* const result = view->columns[SKD_IR_COLUMN_R];
	SKDUint64 mask = 0;
	SKDScalarType to;
	if (source->kind != SKD_TYPE_KIND_VECTOR || !skd_ir_has_kinds(result, SKD_KINDS_ANY, &to)
	 || !skd_type_scalar_equal(skd_type_scalar_of(source), to)
	 || !skd_ir_types_literal(view->types, 1, &mask))
	{
		return false;
	}
	for (SKDUint32 n = skd_type_lanes(result), i = 0; i < n; i++) {
		if ((mask >> (i * 2) & 3) >= skd_type_lanes(source)) {
			return false;
		}
	}
	return true;
}

static SKDBool skd_ir_check_alloca(const SKDIRTypingView* view) {
	const SKDType* const result = view->columns[SKD_IR_COLUMN_R];
	return skd_type_in(result, SKD_SPACE_THREAD) && skd_type_nonref(result) == view->types->named
	    && !skd_type_is_runtime_sized(view->types->named);
}

static SKDBool skd_ir_check_access(const SKDIRTypingView* view) {
	const SKDType* const a = view->columns[SKD_IR_COLUMN_A];
	const SKDType* const r = view->columns[SKD_IR_COLUMN_R];
	return a->kind == SKD_TYPE_KIND_REF && r->kind == SKD_TYPE_KIND_REF
	    && skd_type_space_of(r) == skd_type_space_of(a)
	    && skd_type_nonref(r) == skd_ir_types_element(view->types, skd_type_nonref(a), 1);
}

static SKDBool skd_ir_check_load(const SKDIRTypingView* view) {
	const SKDType* const a = view->columns[SKD_IR_COLUMN_A];
	return a->kind == SKD_TYPE_KIND_REF && skd_type_readable(skd_type_space_of(a))
	    && skd_type_nonref(a) == view->columns[SKD_IR_COLUMN_R];
}

static SKDBool skd_ir_check_store(const SKDIRTypingView* view) {
	const SKDType* const a = view->columns[SKD_IR_COLUMN_A];
	return a->kind == SKD_TYPE_KIND_REF && skd_type_writable(skd_type_space_of(a))
	    && skd_type_nonref(a) == view->columns[SKD_IR_COLUMN_B];
}

static SKDUint32 skd_ir_texel_coordinates(const SKDType* image) {
	const SKDImageDimensionRow* const dimension = skd_type_dimension(image);
	return dimension->coordinates + (skd_type_is_layered(image) && dimension->layer_lane);
}

static SKDBool skd_ir_check_texel(const SKDIRTypingView* view) {
	const SKDType* const a = view->columns[SKD_IR_COLUMN_A];
	const SKDType* const c = view->columns[SKD_IR_COLUMN_C];
	const SKDType* const r = view->columns[SKD_IR_COLUMN_R];
	return skd_type_is_image(a) && (view->types->count == 3) == skd_type_is_multisampled(a)
	    && (!c || skd_ir_has_lanes(c, SKD_KINDS_INT, 1))
	    && skd_ir_has_bits(view->columns[SKD_IR_COLUMN_B], SKD_KINDS_SINT,
		skd_ir_texel_coordinates(a), 32)
	    && skd_type_in(r, SKD_SPACE_IMAGE) && skd_type_nonref(r) == skd_type_texel_type(a);
}

static SKDBool skd_ir_check_image_access(const SKDIRInstTypes* types, const SKDType* image,
                                         const SKDType* texel, SKDBool extra, SKDBool level)
{
	const SKDType* const coords = skd_ir_types_operand(types, 1);
	const SKDType* const last = skd_ir_types_operand(types, types->count - 1);
	return (skd_type_is_multisampled(image) ? extra : !extra || level)
	    && (!extra || skd_ir_has_lanes(last, SKD_KINDS_INT, 1))
	    && skd_ir_has_bits(coords, SKD_KINDS_SINT, skd_ir_texel_coordinates(image), 32) && texel
	    && texel->kind == SKD_TYPE_KIND_VECTOR && skd_type_lanes(texel) == 4
	    && skd_type_scalar_part(texel) == skd_type_texel_type(image);
}

static SKDBool skd_ir_check_imgload(const SKDIRTypingView* view) {
	const SKDType* const a = view->columns[SKD_IR_COLUMN_A];
	if (a->kind != SKD_TYPE_KIND_IMAGE) {
		return false;
	}
	const SKDType* const texel = view->columns[SKD_IR_COLUMN_R];
	const SKDBool storage = skd_type_is_image(a);
	return skd_ir_check_image_access(view->types, a, texel, view->types->count == 3, !storage)
	    && (storage || skd_type_dimension(a)->fetch);
}

static SKDBool skd_ir_check_imgstore(const SKDIRTypingView* view) {
	const SKDType* const a = view->columns[SKD_IR_COLUMN_A];
	const SKDType* const texel = view->columns[SKD_IR_COLUMN_C];
	return skd_type_is_image(a)
	    && skd_ir_check_image_access(view->types, a, texel, view->types->count == 4, false);
}

static SKDBool skd_ir_check_input(const SKDIRTypingView* view) {
	SKDUint64 context = 0;
	return skd_ir_types_literal(view->types, 0, &context)
	    && skd_ir_context_fits((SKDIRContext)context, view->columns[SKD_IR_COLUMN_R]);
}

// Compare image types in everything except kind and layers.
static SKDBool skd_ir_has_same_texels(const SKDType* a, const SKDType* b) {
	if (a->kind != SKD_TYPE_KIND_IMAGE || b->kind != SKD_TYPE_KIND_IMAGE) {
		return false;
	}
	const SKDTypeImage* const ia = skd_type_as_image(a);
	const SKDTypeImage* const ib = skd_type_as_image(b);
	return ia->dimensions == ib->dimensions
	    && skd_type_is_multisampled(ia) == skd_type_is_multisampled(ib)
	    && ia->texel == ib->texel
	    && skd_arg_equal(skd_type_image_arg(a, 1), skd_type_image_arg(b, 1));
}

static SKDBool skd_ir_check_layer(const SKDIRTypingView* view) {
	const SKDType* const layer = view->columns[SKD_IR_COLUMN_R];
	const SKDType* const image = view->columns[SKD_IR_COLUMN_A];
	SKDUint64 value = 0;
	const SKDBool indexed = skd_ir_types_literal(view->types, 1, &value)
	                     || skd_ir_has_lanes(view->columns[SKD_IR_COLUMN_B], SKD_KINDS_INT, 1);
	return skd_ir_has_same_texels(layer, image) && skd_type_is_layered(image)
	    && !skd_type_is_layered(layer)
	    && skd_type_as_image(layer)->image_kind == skd_type_as_image(image)->image_kind
	    && skd_type_layers(layer) == 0 && indexed;
}

static SKDBool skd_ir_check_sampled(const SKDIRTypingView* view) {
	const SKDType* const sampled = view->columns[SKD_IR_COLUMN_R];
	const SKDType* const texture = view->columns[SKD_IR_COLUMN_A];
	return skd_ir_has_same_texels(sampled, texture)
	    && skd_type_is_sampled(sampled) && skd_type_is_texture(texture)
	    && skd_type_is_layered(sampled) == skd_type_is_layered(texture)
	    && skd_arg_equal(skd_type_image_arg(sampled, 0), skd_type_image_arg(texture, 0))
	    && view->columns[SKD_IR_COLUMN_B]->kind == SKD_TYPE_KIND_SAMPLER;
}

static SKDBool skd_ir_check_query(const SKDIRTypingView* view) {
	const SKDType* const image = view->columns[SKD_IR_COLUMN_A];
	const SKDType* const level = view->columns[SKD_IR_COLUMN_B];
	const SKDType* const r = view->columns[SKD_IR_COLUMN_R];
	if (image->kind != SKD_TYPE_KIND_IMAGE) {
		return false;
	}
	const SKDTypeImage* const img = skd_type_as_image(image);
	const SKDBool levels = view->types->opcode == SKD_IR_QUERYLEVELS;
	const SKDUint32 lanes = skd_type_dimension(image)->sizes + skd_type_is_layered(img);
	if (view->types->opcode == SKD_IR_QUERYSAMPLES) {
		return skd_type_is_multisampled(img) && skd_ir_has_bits(r, SKD_KINDS_UINT, 1, 32);
	}
	return (skd_type_is_mipmapped(image) || (view->types->opcode == SKD_IR_QUERYSIZE && !level))
	    && (!level || skd_ir_has_bits(level, SKD_KINDS_INT, 1, 32))
	    && skd_ir_has_bits(r, SKD_KINDS_UINT, levels ? 1 : lanes, 32);
}

static SKDBool skd_ir_is_sampling(const SKDType* image, const SKDType* at) {
	if (!skd_type_is_sampled(image)) {
		return false;
	}
	const SKDTypeImage* const img = skd_type_as_image(image);
	const SKDUint32 lanes = skd_type_coordinates(image) + skd_type_is_layered(img);
	return !skd_type_is_multisampled(img) && skd_ir_has_bits(at, SKD_KINDS_FLOAT, lanes, 32);
}

static SKDBool skd_ir_check_querylod(const SKDIRTypingView* view) {
	const SKDType* const image = view->columns[SKD_IR_COLUMN_A];
	return skd_ir_is_sampling(image, view->columns[SKD_IR_COLUMN_B])
	    && !skd_type_is_layered(image);
}

static SKDBool skd_ir_fits_image_operand(const SKDIRImageOperandRow* row, const SKDType* type,
                                         SKDUint32 coordinates)
{
	const SKDUint32 lanes = row->lanes == SKD_IR_IMAGE_COORDINATE_LANES ? coordinates : row->lanes;
	if (!type) {
		return false;
	} else if (row->elements == 0) {
		return skd_ir_has_bits(type, row->kinds, lanes, 32);
	}
	return type->kind == SKD_TYPE_KIND_ARRAY && skd_type_length(type) == row->elements
	    && skd_ir_has_bits(skd_type_elem(type), row->kinds, lanes, 32);
}

static SKDBool skd_ir_check_sample(const SKDIRTypingView* view) {
	const SKDIROpcode opcode = (SKDIROpcode)view->types->opcode;
	const SKDIROpcode dense = skd_ir_dense(opcode);
	const SKDIROpcode uncompared = skd_ir_uncompared(dense);
	const SKDBool sparse = dense != opcode;
	const SKDBool compared = uncompared != dense;
	const SKDType* const image = view->columns[SKD_IR_COLUMN_A];
	const SKDType* const r = view->columns[SKD_IR_COLUMN_R];
	const SKDType* const s = view->columns[SKD_IR_COLUMN_S];
	if (!skd_ir_is_sampling(image, view->columns[SKD_IR_COLUMN_B])) {
		return false;
	}
	const SKDImageDimension dimension = skd_type_dimension_row(skd_type_as_image(image)->dimensions);
	const SKDBool flat = SKD_IMAGE_DIMENSIONS[dimension].flat;
	SKDUint64 component = 4;
	const SKDBool chosen = skd_ir_types_literal(view->types, 2, &component) && component <= 3;
	const SKDType* const lane = skd_type_texel_type(image);
	const SKDType* const reference = compared ? skd_ir_types_operand(view->types, 2) : lane;
	if ((uncompared == SKD_IR_GATHER && !flat) || (dense == SKD_IR_GATHER && !chosen)
	 || (compared && (!flat || lane != &SKD_TYPE_F32 || reference != lane)))
	{
		return false;
	}
	const SKDBool four = r->kind == SKD_TYPE_KIND_VECTOR && skd_type_lanes(r) == 4
	                  && skd_type_scalar_part(r) == lane;
	const SKDBool texel = compared && uncompared != SKD_IR_GATHER ? r == lane : four;
	SKDUint64 mask = 0;
	if (!skd_ir_types_literal(view->types, skd_ir_image_mask(opcode), &mask)) {
		return false;
	}
	const SKDUint32 bits = (SKDUint32)mask;
	const SKDUint32 lod = bits & (SKD_IR_IMAGE_LEVEL | SKD_IR_IMAGE_GRAD);
	const SKDUint32 shifts = bits & (SKD_IR_IMAGE_OFFSET | SKD_IR_IMAGE_OFFSETS);
	const SKDBool explicit_lod = uncompared == SKD_IR_SAMPLELOD;
	const SKDBool sparse_allowed = SKD_IMAGE_DIMENSIONS[dimension].sparse;
	SKDLength positions[SKD_IR_IMAGE_OPERAND_COUNT];
	if (!texel || (sparse && (!sparse_allowed || !skd_ir_has_bits(s, SKD_KINDS_BOOL, 1, 32)))
	 || (bits & ~(SKDUint32)SKD_IR_OPCODES[opcode].image) != 0
	 || (shifts & (shifts - 1)) != 0
	 || skd_ir_image_layout(opcode, bits, positions) != view->types->count
	 || (explicit_lod && (lod == 0 || (lod & (lod - 1)) != 0))
	 || (explicit_lod && (bits & SKD_IR_IMAGE_CLAMP) != 0 && lod != SKD_IR_IMAGE_GRAD))
	{
		return false;
	}
	for (SKDLength i = 0; i < SKD_IR_IMAGE_OPERAND_COUNT; i++) {
		const SKDIRImageOperandRow* const row = &SKD_IR_IMAGE_OPERANDS[i];
		if (positions[i] == SKD_LENGTH_MAX) {
			continue;
		} else if ((row->dimensions >> dimension & 1u) == 0) {
			return false;
		}
		for (SKDLength k = 0; k < row->operands; k++) {
			const SKDType* const type = skd_ir_types_operand(view->types, positions[i] + k);
			if (!skd_ir_fits_image_operand(row, type, skd_type_coordinates(image))) {
				return false;
			}
		}
	}
	return true;
}

static SKDBool skd_ir_check_atomic(const SKDIRTypingView* view) {
	const SKDType* const reference = view->columns[SKD_IR_COLUMN_A];
	const SKDType* const r = view->columns[SKD_IR_COLUMN_R];
	const SKDType* const target = skd_type_nonref(reference);
	if (reference->kind != SKD_TYPE_KIND_REF || target->kind != SKD_TYPE_KIND_SCALAR
	 || !skd_ir_is_number(target, view->kinds) || (r && r != target)
	 || !skd_type_bound_allows(SKD_BOUND_ATOMIC, skd_type_space_of(reference)))
	{
		return false;
	}
	for (SKDLength i = 1; i + 2 < view->types->count; i++) {
		if (skd_ir_types_operand(view->types, i) != target) {
			return false;
		}
	}
	return true;
}

#define SKD_KINDS_K 0
#define NONE           { SKD_IR_RULE_NONE, 0, 0, 0, 0 }
#define VALUE(k)       { SKD_IR_RULE_VALUE, 0, SKD_KINDS_##k, 0, 0 }
#define NUMBER(k)      { SKD_IR_RULE_NUMBER, 0, SKD_KINDS_##k, 0, 0 }
#define NUMERIC(k)     { SKD_IR_RULE_NUMERIC, 0, SKD_KINDS_##k, 0, 0 }
#define VECTOR(k)      { SKD_IR_RULE_VECTOR, 0, SKD_KINDS_##k, 0, 0 }
#define SQUARE         { SKD_IR_RULE_SQUARE, 0, 0, 0, 0 }
#define RANGED         { SKD_IR_RULE_DOMAIN, 0, 0, 0, 0 }
#define SAME(x)        { SKD_IR_RULE_SAME, SKD_IR_COLUMN_##x, 0, 0, 0 }
#define SPLAT(x)       { SKD_IR_RULE_SPLAT, SKD_IR_COLUMN_##x, 0, 0, 0 }
#define LANE(x)        { SKD_IR_RULE_LANE, SKD_IR_COLUMN_##x, 0, 0, 0 }
#define BITS(k, n, b)  { SKD_IR_RULE_VALUE, 0, SKD_KINDS_##k, n, b }
#define LANES(k, x, b) \
	{ SKD_IR_RULE_VALUE, SKD_IR_COLUMN_##x, SKD_KINDS_##k, SKD_IR_RULE_AS_COLUMN, b }
#define WIDTHS(k, x) \
	{ SKD_IR_RULE_VALUE, SKD_IR_COLUMN_##x, SKD_KINDS_##k, SKD_IR_RULE_AS_COLUMN, \
	  SKD_IR_RULE_AS_COLUMN }
#define COND(x) \
	{ SKD_IR_RULE_VALUE, SKD_IR_COLUMN_##x, SKD_KINDS_BOOL, SKD_IR_RULE_ONE_OR_COLUMN, 32 }

static const SKDIRTypingRow SKD_IR_TYPINGS[] = {
#define SKD(name, check, literal, refers, matrices, declarable, r, s, a, b, c, rest) \
	{ skd_ir_check_##check, SKD_IR_LITERAL_##literal, refers, matrices, declarable, \
	  { r, s, a, b, c, rest } },
#include "tab/ir_typing.inl"
};

#undef COND
#undef WIDTHS
#undef LANES
#undef BITS
#undef LANE
#undef SPLAT
#undef SAME
#undef RANGED
#undef SQUARE
#undef VECTOR
#undef NUMERIC
#undef NUMBER
#undef VALUE
#undef NONE
#undef SKD_KINDS_K

static const SKDIRTypingRow* skd_ir_typing_row(SKDUint32 opcode) {
	return &SKD_IR_TYPINGS[SKD_IR_OPCODES[opcode].typing];
}

static SKDBool skd_ir_is_value_type(const SKDType* type, SKDBool refers) {
	return type->kind != SKD_TYPE_KIND_SIG && !skd_type_is_fn(type)
	    && (refers || type->kind != SKD_TYPE_KIND_REF) && !skd_type_is_runtime_sized(type);
}

SKDBool skd_ir_check_typing(const SKDIRInstTypes* types) {
	const SKDIRTypingRow* const row = skd_ir_typing_row(types->opcode);
	const SKDUint32 kinds = SKD_IR_OPCODES[types->opcode].kinds;
	const SKDLength first = skd_ir_names_type(types->opcode);
	SKDUint32 lanes = 0;
	SKDIRTypingView view;
	SKDUint64 value = 0;
	for (SKDLength i = 0; i < types->n_results; i++) {
		if (!skd_ir_is_value_type(types->results[i], row->refers)) {
			return false;
		}
	}
	for (SKDLength i = 0; i < types->count; i++) {
		const SKDType* const type = skd_ir_types_operand(types, i);
		if (type && !skd_ir_types_literal(types, i, &value) && !skd_ir_is_value_type(type, true)) {
			return false;
		}
	}
	view.types = types;
	view.kinds = kinds;
	view.columns[SKD_IR_COLUMN_R] = types->n_results > 0 ? types->results[0] : SKD_NULLPTR;
	view.columns[SKD_IR_COLUMN_S] = types->n_results > 1 ? types->results[1] : SKD_NULLPTR;
	view.columns[SKD_IR_COLUMN_A] = skd_ir_types_operand(types, first);
	view.columns[SKD_IR_COLUMN_B] = skd_ir_types_operand(types, first + 1);
	view.columns[SKD_IR_COLUMN_C] = skd_ir_types_operand(types, first + 2);
	for (SKDLength i = first; first && i < types->count; i++) {
		const SKDType* const type = skd_ir_types_operand(types, i);
		if (!skd_ir_is_splat_of(type, types->named)) {
			return false;
		}
		lanes = SKD_MAX(lanes, skd_type_lanes(type));
	}
	if (first && types->count > first && lanes != skd_type_lanes(types->named)) {
		return false;
	}
	for (SKDLength i = 0; i < SKD_IR_COLUMN_REST; i++) {
		const SKDType* const type = view.columns[i];
		if (type && !skd_ir_check_rule(&row->rules[i], type, &view)) {
			return false;
		}
	}
	for (SKDLength i = first + 3; i < types->count; i++) {
		const SKDType* const type = skd_ir_types_operand(types, i);
		if (type && !skd_ir_check_rule(&row->rules[SKD_IR_COLUMN_REST], type, &view)) {
			return false;
		}
	}
	return row->check(&view);
}

SKDBool skd_ir_is_declarable(SKDUint32 opcode) {
	return skd_ir_typing_row(opcode)->declarable;
}

SKDBool skd_ir_takes_matrices(SKDUint32 opcode) {
	return skd_ir_typing_row(opcode)->matrices;
}

static const SKDIRImageOperandRow* skd_ir_image_operand_row(const SKDIRInst* inst,
                                                            SKDLength operand)
{
	const SKDUint32 opcode = skd_ir_opcode(inst);
	const SKDUint32 bits = skd_ir_index(inst, skd_ir_image_mask(opcode));
	SKDLength positions[SKD_IR_IMAGE_OPERAND_COUNT];
	skd_ir_image_layout(opcode, bits, positions);
	for (SKDLength i = 0; i < SKD_IR_IMAGE_OPERAND_COUNT; i++) {
		const SKDIRImageOperandRow* const row = &SKD_IR_IMAGE_OPERANDS[i];
		if (positions[i] != SKD_LENGTH_MAX && operand >= positions[i]
		 && operand < positions[i] + row->operands)
		{
			return row;
		}
	}
	return SKD_NULLPTR;
}

static const SKDType* skd_ir_lane(const SKDType* type) {
	const SKDType* lane = type;
	while (lane && skd_type_is_vector_or_matrix(lane)) {
		lane = skd_type_member(lane, 0);
	}
	return lane;
}

static SKDIROperandType skd_ir_inst_operand(SKDIRTypeOf type_of, const void* udata,
                                            const SKDIRInst* inst, SKDLength operand)
{
	SKDIROperandType view = { SKD_NULLPTR, 0, false };
	if (operand >= skd_slice_length(skd_ir_operands(inst))) {
		return view;
	} else if (skd_ir_is_literal_at(inst, operand)) {
		view.value = skd_ir_index(inst, operand);
		view.literal = true;
		return view;
	}
	view.type = type_of(udata, skd_ir_index(inst, operand));
	return view;
}

static const SKDType* skd_ir_column_type(SKDIRTypeOf type_of, const void* udata,
                                         const SKDIRInst* inst, SKDLength column)
{
	if (column == SKD_IR_COLUMN_R) {
		return type_of(udata, skd_ir_result(inst));
	}
	return column < SKD_IR_COLUMN_A
		? SKD_NULLPTR
		: skd_ir_inst_operand(type_of, udata, inst, column - SKD_IR_COLUMN_A).type;
}

static SKDBool skd_ir_is_tie(const SKDIRRule* rule) {
	return rule->kind == SKD_IR_RULE_SAME || rule->kind == SKD_IR_RULE_SPLAT
	    || rule->kind == SKD_IR_RULE_LANE;
}

static const SKDType* skd_ir_rule_scalar(const SKDIRRule* rule, const SKDType* of, SKDUint32 kinds)
{
	const SKDUint32 mask = rule->kinds != 0 ? rule->kinds : kinds;
	SKDScalarType scalar;
	if (skd_ir_is_tie(rule)) {
		return skd_ir_lane(of);
	} else if (rule->kind != SKD_IR_RULE_VALUE || mask == 0 || (mask & (mask - 1)) != 0) {
		return SKD_NULLPTR;
	}
	scalar.kind = (SKDScalarKind)skd_ctz(mask);
	scalar.bits = rule->bits == SKD_IR_RULE_AS_COLUMN
		? (of ? skd_type_scalar_of(of).bits : 0)
		: rule->bits;
	return scalar.bits != 0 ? skd_type_scalar_builtin(scalar) : SKD_NULLPTR;
}

// Find the type of a literal from the rule of the column it is in, following ties through other
// literal columns. Otherwise the lane of a column tied back to that column is used, then the lane
// of the result.
static const SKDType* skd_ir_row_literal(const SKDIRTypingRow* row, SKDUint32 kinds,
                                         SKDIRTypeOf type_of, const void* udata,
                                         const SKDIRInst* inst, SKDLength operand)
{
	const SKDLength literal_column = SKD_IR_COLUMN_A + (operand < 3 ? operand : 3);
	const SKDType* type = SKD_NULLPTR;
	for (SKDLength column = literal_column, step = 0; !type && step < SKD_IR_COLUMN_COUNT; step++) {
		const SKDIRRule* const rule = &row->rules[column];
		const SKDType* const of = skd_ir_column_type(type_of, udata, inst, rule->column);
		type = skd_ir_rule_scalar(rule, of, kinds);
		if (of || !skd_ir_is_tie(rule) || rule->column < SKD_IR_COLUMN_A) {
			break;
		}
		column = rule->column;
	}
	for (SKDLength i = SKD_IR_COLUMN_A; !type && i < SKD_IR_COLUMN_COUNT; i++) {
		if (row->rules[i].column == literal_column && skd_ir_is_tie(&row->rules[i])) {
			type = skd_ir_lane(skd_ir_column_type(type_of, udata, inst, i));
		}
	}
	return type ? type : skd_ir_lane(type_of(udata, skd_ir_result(inst)));
}

static const SKDType* skd_ir_position_want(const SKDIRModule* module, const SKDIRFunction* fn,
                                           SKDIRTypeOf type_of, const void* udata,
                                           const SKDIRInst* inst, SKDLength operand)
{
	const SKDUint32 opcode = skd_ir_opcode(inst);
	const SKDIRTypingRow* const row = skd_ir_typing_row(opcode);
	if (skd_ir_is_fixed(opcode, operand)) {
		return &SKD_TYPE_U32;
	} else if (skd_ir_names_type(opcode)) {
		return skd_ir_lane(skd_slice_load(module->named, skd_ir_index(inst, 0)));
	}
	const SKDType* const r = type_of(udata, skd_ir_result(inst));
	switch ((SKDIRLiteralKind)row->literal) {
	case SKD_IR_LITERAL_RULES:
		return skd_ir_row_literal(row, SKD_IR_OPCODES[opcode].kinds, type_of, udata, inst, operand);
	case SKD_IR_LITERAL_I32: return &SKD_TYPE_I32;
	case SKD_IR_LITERAL_U32: return &SKD_TYPE_U32;
	case SKD_IR_LITERAL_CALL: {
		const SKDType* const callee = skd_ir_callee_type(module, fn, inst);
		const SKDLength param = skd_ir_call_param(opcode, callee, operand);
		return param != SKD_LENGTH_MAX
			? skd_slice_load(skd_type_params(skd_type_sig(callee)), param)
			: SKD_NULLPTR;
	}
	case SKD_IR_LITERAL_RETURN: {
		const SKDTypes results = skd_type_results(fn->symbol.type);
		return operand < skd_slice_length(results) ? skd_slice_load(results, operand) : SKD_NULLPTR;
	}
	case SKD_IR_LITERAL_INSERT:
		return operand == 2
			? &SKD_TYPE_I32
			: skd_ir_element(r, skd_ir_inst_operand(type_of, udata, inst, 2));
	case SKD_IR_LITERAL_TARGET: {
		const SKDType* const target = skd_ir_inst_operand(type_of, udata, inst, 0).type;
		return operand != 0 && target ? skd_type_nonref(target) : SKD_NULLPTR;
	}
	case SKD_IR_LITERAL_CONSTRUCT: {
		const SKDIROperandType member = { SKD_NULLPTR, operand, true };
		return r->kind == SKD_TYPE_KIND_VECTOR ? skd_ir_lane(r) : skd_ir_element(r, member);
	}
	case SKD_IR_LITERAL_SAMPLE: {
		const SKDIRImageOperandRow* const row = skd_ir_image_operand_row(inst, operand);
		const SKDBool component = skd_ir_dense((SKDIROpcode)opcode) == SKD_IR_GATHER && operand == 2;
		SKDScalarType scalar = { SKD_SCALAR_KIND_FLOAT, 32 };
		if (row) {
			scalar.kind = (SKDScalarKind)skd_ctz(row->kinds);
		} else if (component) {
			scalar.kind = SKD_SCALAR_KIND_SINT;
		}
		return skd_type_scalar_builtin(scalar);
	}
	case SKD_IR_LITERAL_PICK: {
		const SKDUint32 op = skd_ir_index(inst, 0);
		const SKDBool compares = op >= SKD_OPERATOR_EQ && op <= SKD_OPERATOR_GEQ;
		return compares
			? skd_ir_lane(skd_ir_inst_operand(type_of, udata, inst, 3 - operand).type)
			: skd_ir_lane(r);
	}
	}
	return SKD_NULLPTR;
}

static const SKDType* skd_ir_position_type(const SKDIRModule* module, const SKDIRFunction* fn,
                                           SKDIRTypeOf type_of, const void* udata,
                                           const SKDIRInst* inst, SKDLength operand)
{
	return skd_ir_is_literal_at(inst, operand)
		? skd_ir_position_want(module, fn, type_of, udata, inst, operand)
		: type_of(udata, skd_ir_index(inst, operand));
}

// Literals, parameters, and none are not defined by any instruction.
static const SKDType* skd_ir_function_type_of(const void* udata, SKDIRValue value) {
	return skd_ir_value_type((const SKDIRFunction*)udata, value);
}

const SKDType* skd_ir_operand_type(const SKDIRModule* module, const SKDIRFunction* fn,
                                   const SKDIRInst* inst, SKDLength operand)
{
	return skd_ir_position_type(module, fn, skd_ir_function_type_of, fn, inst, operand);
}

const SKDType* skd_ir_operand_want(const SKDIRModule* module, const SKDIRFunction* fn,
                                   const SKDIRInst* inst, SKDLength operand)
{
	return skd_ir_position_want(module, fn, skd_ir_function_type_of, fn, inst, operand);
}

SKDIROperand skd_ir_literal_of(const SKDType* type, SKDUint64 imm) {
	SKDIROperand operand = skd_ir_literal((SKDUint32)imm);
	if (skd_ir_is_long(type)) {
		operand.high = (SKDUint32)(imm >> 32);
		operand.wide = true;
	}
	return operand;
}

SKDUint64 skd_ir_literal_imm(const SKDType* type, SKDIROperand operand) {
	const SKDBool real = skd_type_kinds(skd_type_underlying(type)) == 1u << SKD_SCALAR_KIND_FLOAT;
	const SKDBool param = type->kind == SKD_TYPE_KIND_PARAM;
	if (real && param) {
		return skd_const_pack(operand.word, skd_const_round(&SKD_TYPE_F16, operand.word));
	} else if (real) {
		return operand.word;
	}
	const SKDUint32 high = operand.wide ? operand.high : skd_ir_extension(type, operand.word);
	const SKDUint64 imm = (SKDUint64)high << 32 | operand.word;
	return param ? imm : skd_const_normalize(type, imm);
}

// Values of every scalar survive a trip through a literal, and halves are rounded to 16 bits.
SKDBool skd_ir_is_canonical(const SKDType* type, SKDUint64 imm) {
	const SKDBool rounded = type->kind == SKD_TYPE_KIND_PARAM || skd_const_round(type, imm) == imm;
	return skd_ir_literal_imm(type, skd_ir_literal_of(type, imm)) == imm && rounded;
}

SKDIRLiteral skd_ir_operand_literal(const SKDIRModule* module, const SKDIRFunction* function,
                                    const SKDIRInst* inst, SKDLength index)
{
	const SKDType* const type = skd_ir_operand_type(module, function, inst, index);
	return skd_agg(SKDIRLiteral){ type, skd_ir_literal_imm(type, skd_ir_operand(inst, index)) };
}

SKDBool skd_ir_narrow(const SKDIRModule* module, const SKDIRFunction* fn, const SKDIRInst* inst,
                      SKDIROperand* operands)
{
	for skd_slice_enumerate(i, skd_ir_operands(inst)) {
		const SKDType* const type = skd_ir_is_literal_at(inst, i)
			? skd_ir_operand_type(module, fn, inst, i)
			: SKD_NULLPTR;
		operands[i] = skd_ir_operand(inst, i);
		if (type && operands[i].high != skd_ir_extension(type, operands[i].word)) {
			return false;
		}
		operands[i].wide = false;
	}
	return true;
}

static void skd_ir_widen_function(SKDIRModule* module, SKDIRFunction* fn, SKDContext* ctx) {
	SKDIROperand operands[SKD_IR_LIMIT];
	for skd_slice_each(SKDIRBlock* const, elem, fn->blocks) {
		for skd_slice_each(SKDIRSlot, slot, (*elem)->insts) {
			const SKDIRInst* const inst = slot->inst;
			const SKDUint32 count = inst->word >> SKD_IR_COUNT_SHIFT;
			SKDBool wide = false;
			if (inst->word & SKD_IR_WIDE) {
				continue;
			}
			for (SKDUint32 k = 0; k < count; k++) {
				const SKDType* const type = skd_ir_is_literal_at(inst, k)
					? skd_ir_operand_type(module, fn, inst, k)
					: SKD_NULLPTR;
				operands[k] = skd_ir_operand(inst, k);
				if (skd_ir_is_long(type)) {
					operands[k] = skd_ir_literal_of(type, skd_ir_literal_imm(type, operands[k]));
					wide = true;
				}
			}
			if (wide) {
				skd_ir_rebuild(module, ctx, fn, slot, skd_ir_opcode(inst), operands, count);
			}
		}
	}
}

void skd_ir_widen(SKDIRModule* module, SKDContext* ctx) {
	for skd_slice_each(SKDIRFunction* const, elem, module->functions) {
		skd_ir_widen_function(module, *elem, ctx);
	}
}

SKDBool skd_ir_name_type(SKDIRModule* module, SKDContext* ctx, const SKDType* type,
                         SKDUint32* index)
{
	const SKDLength count = skd_slice_length(module->named);
	for (SKDLength i = module->naming.count; i < count; i++) {
		const SKDUint64 hash = skd_hash_key(skd_slice_load(module->named, i));
		if (!skd_table_insert(ctx, &module->naming, hash, (SKDUint32)i)) {
			return false;
		}
	}
	if (skd_table_find_key(&module->naming, skd_hash_key(type), index)) {
		return true;
	} else if (count >= module->capacity) {
		const SKDLength room = count != 0 ? count * 2 : 16;
		const SKDType** const grown =
			SKD_ALLOC_ARRAY(ctx, &module->arena.allocator, const SKDType*, room, false);
		if (!grown) {
			return false;
		}
		skd_memory_copy(grown, skd_slice_data(module->named), sizeof(const SKDType*) * count);
		module->named = skd_agg(SKDTypes){ grown, count };
		module->capacity = room;
	}
	skd_slice_store(module->named, count, type);
	module->named = skd_agg(SKDTypes){ skd_slice_data(module->named), count + 1 };
	*index = (SKDUint32)count;
	return skd_table_insert(ctx, &module->naming, skd_hash_key(type), *index);
}

SKDBool skd_ir_add_globals(SKDIRModule* module, SKDContext* ctx, const SKDIRGlobal* added,
                           SKDLength count)
{
	const SKDAllocator* const allocator = &module->arena.allocator;
	const SKDLength first = skd_slice_length(module->globals);
	SKDIRGlobal** const grown = SKD_ALLOC_ARRAY(ctx, allocator, SKDIRGlobal*, first + count, false);
	SKDIRGlobal* const globals = SKD_ALLOC_ARRAY(ctx, allocator, SKDIRGlobal, count, true);
	if (!grown || !globals) {
		return false;
	}
	skd_memory_copy(grown, skd_slice_data(module->globals), sizeof(SKDIRGlobal*) * first);
	for (SKDLength i = 0; i < count; i++) {
		SKDIRGlobal* const global = &globals[i];
		global->symbol.type = added[i].symbol.type;
		global->storage = added[i].storage;
		global->symbol.linkage = SKD_IR_LINKAGE_INTERNAL;
		global->symbol.file = SKD_IR_FILE_NONE;
		grown[first + i] = global;
		if (!skd_slice_clone(ctx, &global->symbol.name, allocator, added[i].symbol.name)
		 || !skd_slice_clone(ctx, &global->data, allocator, added[i].data))
		{
			return false;
		}
	}
	module->globals = skd_agg(SKDIRGlobals){ grown, first + count };
	return true;
}

typedef SKDMap(SKDString, SKDUint32) SKDIROverloads;

// Overload numbers count earlier declarations with the same name. The first is printed bare. Later
// ones are printed with .1, .2, and so on.
static SKDBool skd_ir_number_overload(SKDContext* ctx, SKDIROverloads* latest, SKDString name,
                                      SKDUint32* overload)
{
	SKDUint32 found = 0;
	if (!skd_map_find(skd_string, latest, name, &found)) {
		*overload = 0;
		return skd_map_insert(ctx, skd_string, latest, name, 0u);
	}
	*overload = ++latest->values[found];
	return true;
}

static SKDBool skd_ir_number_overloads(SKDIRModule* module, SKDContext* ctx) {
	const SKDIRFunctions lists[2] = { module->functions, module->templates };
	SKDIROverloads latest;
	SKDBool ok = false;
	skd_acquire_scratch_map(ctx, &latest, 16);
	if (!latest.keys || !latest.values) {
		goto cleanup;
	}
	for (SKDLength j = 0; j < 2; j++) {
		for skd_slice_each(SKDIRFunction* const, fn, lists[j]) {
			SKDIRSymbol* const symbol = &(*fn)->symbol;
			if (!skd_ir_number_overload(ctx, &latest, symbol->name, &symbol->overload)) {
				goto cleanup;
			}
		}
		skd_map_clear(&latest);
	}
	for skd_slice_each(SKDIRGlobal* const, global, module->globals) {
		SKDIRSymbol* const symbol = &(*global)->symbol;
		if (!skd_ir_number_overload(ctx, &latest, symbol->name, &symbol->overload)) {
			goto cleanup;
		}
	}
	ok = true;
cleanup:
	skd_release_scratch_map(ctx, &latest);
	return ok;
}

#define SKD_IR_GUARDED(T, name, none, params, call) \
	T name params { \
		if (builder->status == SKD_STATUS_OK) { \
			T const result = call; \
			if (result) { \
				return result; \
			} \
			builder->status = SKD_STATUS_INVALID; \
		} \
		return none; \
	}

#define SKD_IR_GUARDED_OPERAND(name, params, call) \
	SKDIROperand name params { \
		if (builder->status == SKD_STATUS_OK) { \
			const SKDIROperand result = call; \
			if (!skd_ir_is_none(result)) { \
				return result; \
			} \
			builder->status = SKD_STATUS_INVALID; \
		} \
		return SKD_IR_NONE; \
	}

static SKDBool skd_ir_value_new(SKDIRBuilder* builder, const SKDType* type, SKDIRInst* inst,
                                SKDIRValue* value)
{
	SKDIRInsertion* const insertion = &builder->insertion;
	const SKDLength index = skd_vec_length(insertion->values);
	const SKDIRValueInfo info = { type, inst };
	*value = (SKDIRValue)index;
	if (index >= SKD_IR_VALUE_LIMIT) {
		return skd_raise(builder->ctx, SKD_STATUS_OOM);
	}
	return skd_vec_push(builder->ctx, insertion->values, info);
}

const SKDType* skd_ir_builder_value_type(const SKDIRBuilder* builder, SKDIRValue value) {
	return value == SKD_IR_VALUE_NONE ? &SKD_TYPE_VOID : builder->insertion.values[value].type;
}

// No defining instruction exists for parameters or none.
SKDIRInst* skd_ir_builder_def(const SKDIRBuilder* builder, SKDIRValue value) {
	return builder->status != SKD_STATUS_OK
		? (SKDIRInst*)builder->none
		: builder->insertion.values[value].def;
}

SKDIRBlock* skd_ir_builder_block(SKDIRBuilder* builder, SKDUint32 block) {
	return builder->status == SKD_STATUS_OK ? builder->insertion.blocks[block] : &builder->none_block;
}

SKDIRBlock* skd_ir_builder_current(SKDIRBuilder* builder) {
	SKDIRInsertion* const insertion = &builder->insertion;
	return builder->status == SKD_STATUS_OK
		? insertion->blocks[skd_vec_last(insertion->frames).current]
		: &builder->none_block;
}

SKDIRGlobal* skd_ir_builder_global(SKDIRBuilder* builder, SKDUint32 index) {
	return builder->status == SKD_STATUS_OK ? builder->globals[index] : &builder->none_global;
}

static void skd_ir_builder_update_module(SKDIRBuilder* builder) {
	SKDIRModule* const module = builder->module;
	module->functions = skd_agg(SKDIRFunctions){ builder->functions,
		skd_vec_length(builder->functions) };
	module->templates = skd_agg(SKDIRFunctions){ builder->templates,
		skd_vec_length(builder->templates) };
	module->globals = skd_agg(SKDIRGlobals){ builder->globals, skd_vec_length(builder->globals) };
	module->aliases = skd_agg(SKDIRAliases){ builder->aliases, skd_vec_length(builder->aliases) };
}

static SKDBool skd_ir_builder_adopt(SKDIRBuilder* builder, const SKDIRModule* module) {
	SKDContext* const ctx = builder->ctx;
	const SKDAllocator* const allocator = builder->allocator;
	return skd_vec_clone(ctx, builder->functions, allocator, module->functions)
	    && skd_vec_clone(ctx, builder->templates, allocator, module->templates)
	    && skd_vec_clone(ctx, builder->globals, allocator, module->globals)
	    && skd_vec_clone(ctx, builder->aliases, allocator, module->aliases);
}

void skd_ir_builder_init(SKDIRBuilder* builder, SKDIRModule* module, SKDContext* ctx) {
	skd_memory_fill(builder, 0, sizeof *builder);
	builder->module = module;
	builder->allocator = &module->arena.allocator;
	builder->ctx = ctx;
	builder->none[0] = SKD_IR_PHI | (SKDUint32)SKD_IR_LIMIT << SKD_IR_COUNT_SHIFT;
	if (!skd_ir_builder_adopt(builder, module)) {
		builder->status = SKD_STATUS_INVALID;
		return;
	}
	skd_ir_builder_update_module(builder);
}

static void skd_ir_builder_acquire(SKDIRBuilder* builder) {
	SKDContext* const ctx = builder->ctx;
	SKDIRInsertion* const insertion = &builder->insertion;
	if (insertion->values) {
		skd_vec_clear(insertion->callees);
		skd_table_clear(&insertion->loops);
		skd_vec_clear(insertion->frames);
		skd_vec_clear(insertion->insts);
		skd_vec_clear(insertion->allocas);
		skd_vec_clear(insertion->blocks);
		skd_vec_clear(insertion->values);
		return;
	}
	insertion->callees = skd_acquire_scratch_vec(ctx, SKDIRCallee, 8);
	insertion->loops = skd_acquire_scratch_table(ctx);
	insertion->frames = skd_acquire_scratch_vec(ctx, SKDIRFrame, 8);
	insertion->insts = skd_acquire_scratch_vec(ctx, SKDIRSlot, 64);
	insertion->allocas = skd_acquire_scratch_vec(ctx, SKDIRSlot, 8);
	insertion->blocks = skd_acquire_scratch_vec(ctx, SKDIRBlock*, 16);
	insertion->values = skd_acquire_scratch_vec(ctx, SKDIRValueInfo, 64);
}

static void skd_ir_builder_release(SKDIRBuilder* builder) {
	SKDContext* const ctx = builder->ctx;
	SKDIRInsertion* const insertion = &builder->insertion;
	skd_release_scratch_vec(ctx, insertion->values);
	skd_release_scratch_vec(ctx, insertion->blocks);
	skd_release_scratch_vec(ctx, insertion->allocas);
	skd_release_scratch_vec(ctx, insertion->insts);
	skd_release_scratch_vec(ctx, insertion->frames);
	skd_release_scratch_table(ctx, &insertion->loops);
	skd_release_scratch_vec(ctx, insertion->callees);
}

// Report the final status of the builder. Builds after a failure are no-ops that return none.
SKDStatus skd_ir_builder_finish(SKDIRBuilder* builder) {
	if (builder->status == SKD_STATUS_OK && !skd_ir_number_overloads(builder->module, builder->ctx)) {
		builder->status = SKD_STATUS_OOM;
	}
	return builder->status;
}

void skd_ir_builder_fini(SKDIRBuilder* builder) {
	skd_ir_builder_release(builder);
}

void skd_ir_builder_backup_insertion(SKDIRBuilder* builder, SKDIRInsertion* insertion) {
	*insertion = builder->insertion;
	skd_memory_fill(&builder->insertion, 0, sizeof builder->insertion);
}

void skd_ir_builder_restore_insertion(SKDIRBuilder* builder, const SKDIRInsertion* insertion) {
	skd_ir_builder_release(builder);
	builder->insertion = *insertion;
}

SKDLocation skd_ir_builder_locate(SKDIRBuilder* builder, SKDLocation location) {
	SKDIRInsertion* const insertion = &builder->insertion;
	const SKDLocation before = insertion->location;
	insertion->location = location;
	return before;
}

static SKDBool skd_ir_block_new(SKDIRBuilder* builder, SKDUint32* number) {
	SKDContext* const ctx = builder->ctx;
	SKDIRInsertion* const insertion = &builder->insertion;
	SKDIRBlock* const block = SKD_ALLOC(ctx, builder->allocator, SKDIRBlock, true);
	const SKDLength n_frames = skd_vec_length(insertion->frames);
	*number = (SKDUint32)skd_vec_length(insertion->blocks);
	if (!block) {
		return false;
	} else if (n_frames != 0) {
		block->fast = insertion->blocks[insertion->frames[n_frames - 1].current]->fast;
	}
	return skd_vec_push(ctx, insertion->blocks, block);
}

static SKDIRGlobal* skd_ir_global_add_(SKDIRBuilder* builder, const SKDIRGlobal* from,
                                       SKDString name, const SKDType* type)
{
	SKDIRGlobal* const global = SKD_ALLOC(builder->ctx, builder->allocator, SKDIRGlobal, true);
	if (!global) {
		return SKD_NULLPTR;
	}
	*global = *from;
	global->symbol.type = type;
	if (!skd_slice_clone(builder->ctx, &global->symbol.name, builder->allocator, name)
	 || !skd_vec_push(builder->ctx, builder->globals, global))
	{
		return SKD_NULLPTR;
	}
	skd_ir_builder_update_module(builder);
	return global;
}

static SKDIRFunction* skd_ir_function_add_(SKDIRBuilder* builder, const SKDIRFunction* from,
                                           SKDString name, const SKDType* type, SKDBool generic)
{
	SKDIRFunction* const function = SKD_ALLOC(builder->ctx, builder->allocator, SKDIRFunction, true);
	SKDVec(SKDIRFunction*)* const list = generic ? &builder->templates : &builder->functions;
	if (!function) {
		return SKD_NULLPTR;
	}
	*function = *from;
	function->symbol.type = type;
	if (!skd_slice_clone(builder->ctx, &function->symbol.name, builder->allocator, name)
	 || !skd_vec_push(builder->ctx, *list, function))
	{
		return SKD_NULLPTR;
	}
	skd_ir_builder_update_module(builder);
	return function;
}

void skd_ir_alias_add(SKDIRBuilder* builder, SKDString name, const SKDType* type, SKDUint32 file) {
	SKDIRAlias alias;
	skd_memory_fill(&alias, 0, sizeof alias);
	alias.symbol.type = type;
	alias.symbol.linkage = SKD_IR_LINKAGE_EXPORT;
	alias.symbol.file = file;
	if (builder->status != SKD_STATUS_OK) {
		return;
	} else if (!skd_slice_clone(builder->ctx, &alias.symbol.name, builder->allocator, name)
	        || !skd_vec_push(builder->ctx, builder->aliases, alias))
	{
		builder->status = SKD_STATUS_INVALID;
		return;
	}
	skd_ir_builder_update_module(builder);
}

static SKDIRGlobal* skd_ir_global_new_(SKDIRBuilder* builder, SKDString name, const SKDType* type,
                                       SKDIRStorage storage, SKDIRLinkage linkage,
                                       const SKDUint64* values, SKDLength count)
{
	SKDIRGlobal from;
	skd_memory_fill(&from, 0, sizeof from);
	from.storage = storage;
	from.symbol.linkage = linkage;
	from.symbol.file = SKD_IR_FILE_NONE;
	SKDIRGlobal* const global = skd_ir_global_add_(builder, &from, name, type);
	return global && skd_slice_new(builder->ctx, &global->data, builder->allocator, values, count)
		? global
		: SKD_NULLPTR;
}

SKD_IR_GUARDED(SKDIRGlobal*, skd_ir_global_declare, &builder->none_global,
	(SKDIRBuilder* builder, SKDString name, const SKDType* type, SKDIRStorage storage,
	 SKDIRLinkage linkage),
	skd_ir_global_new_(builder, name, type, storage, linkage, SKD_NULLPTR, 0))

SKD_IR_GUARDED(SKDIRGlobal*, skd_ir_constant_define, &builder->none_global,
	(SKDIRBuilder* builder, SKDString name, const SKDType* type, const SKDUint64* values,
	 SKDLength count),
	skd_ir_global_new_(builder, name, type, SKD_IR_STORAGE_CONSTANT, SKD_IR_LINKAGE_INTERNAL, values,
		count))

SKDIRGlobal* skd_ir_global_bind(SKDIRBuilder* builder, SKDString name, const SKDType* type,
                                SKDIRBinding binding)
{
	SKDIRGlobal* const global =
		skd_ir_global_declare(builder, name, type, SKD_IR_STORAGE_BOUND, SKD_IR_LINKAGE_INTERNAL);
	global->binding = binding;
	return global;
}

static SKDIRFunction* skd_ir_function_new_(SKDIRBuilder* builder, SKDString name,
                                           const SKDType* type, SKDIRLinkage linkage,
                                           SKDBool generic)
{
	SKDIRFunction from;
	skd_memory_fill(&from, 0, sizeof from);
	from.symbol.linkage = linkage;
	from.scope = SKD_IR_SCOPE_THREAD;
	from.stages = SKD_IR_STAGE_ALL;
	from.symbol.file = SKD_IR_FILE_NONE;
	from.template_id = SKD_IR_TEMPLATE_NONE;
	return skd_ir_function_add_(builder, &from, name, type, generic);
}

// Value 0 is reserved for none. The value parameters of a template are the values after it, then
// the parameters calls pass, and the body is block 0.
static SKDBool skd_ir_function_resume_(SKDIRBuilder* builder, SKDIRFunction* function) {
	SKDIRInsertion* const insertion = &builder->insertion;
	const SKDType* const type = function->symbol.type;
	const SKDTypes params = skd_type_params(type);
	const SKDArgs generics = skd_type_generics(type);
	const SKDIRFrame frame = { 0, 0, 0, 0 };
	SKDIRValue value = SKD_IR_VALUE_NONE;
	SKDUint32 body = 0;
	skd_ir_builder_acquire(builder);
	insertion->function = function;
	if (!skd_ir_value_new(builder, SKD_NULLPTR, SKD_NULLPTR, &value)) {
		return false;
	}
	for skd_slice_each(const SKDArg, generic, generics) {
		const SKDType* const param = generic->type;
		if (skd_arg_is_constant(*generic)
		 && !skd_ir_value_new(builder, skd_type_param_type(param), SKD_NULLPTR, &value))
		{
			return false;
		}
	}
	for skd_slice_enumerate(i, params) {
		if (!skd_type_is_static(type, i)
		 && !skd_ir_value_new(builder, skd_slice_load(params, i), SKD_NULLPTR, &value))
		{
			return false;
		}
	}
	return skd_ir_block_new(builder, &body) && skd_vec_push(builder->ctx, insertion->frames, frame);
}

static SKDIRFunction* skd_ir_function_open_(SKDIRBuilder* builder, SKDString name,
                                            const SKDType* type, SKDIRLinkage linkage,
                                            SKDBool generic)
{
	SKDIRFunction* const function = skd_ir_function_new_(builder, name, type, linkage, generic);
	return function && skd_ir_function_resume_(builder, function) ? function : SKD_NULLPTR;
}

static SKDBool skd_ir_block_begin_(SKDIRBuilder* builder, SKDUint32 block) {
	SKDIRInsertion* const insertion = &builder->insertion;
	const SKDLength n = skd_vec_length(insertion->frames);
	const SKDUint32 outer = n != 0 ? insertion->frames[n - 1].loop : 0;
	SKDUint32 found = 0;
	const SKDUint32 loop = skd_table_find_key(&insertion->loops, block, &found) ? block : outer;
	const SKDIRFrame frame = { block, block, skd_vec_length(insertion->insts), loop };
	return skd_vec_push(builder->ctx, insertion->frames, frame);
}

static SKDBool skd_ir_block_close(SKDIRBuilder* builder, SKDIRFrame* frame) {
	SKDIRInsertion* const insertion = &builder->insertion;
	const SKDLength size = skd_vec_length(insertion->insts);
	if (frame->current == 0) {
		frame->start = size;
		return true;
	}
	SKDIRInsts* const insts = &insertion->blocks[frame->current]->insts;
	const SKDIRSlot* const slots = insertion->insts + frame->start;
	const SKDBool ok =
		skd_slice_new(builder->ctx, insts, builder->allocator, slots, size - frame->start);
	skd_vec_resize(builder->ctx, insertion->insts, frame->start);
	return ok;
}

static SKDBool skd_ir_block_end_(SKDIRBuilder* builder) {
	SKDIRFrame frame = skd_vec_pop(builder->insertion.frames);
	return skd_ir_block_close(builder, &frame);
}

static SKDBool skd_ir_body_close(SKDIRBuilder* builder) {
	SKDIRInsertion* const insertion = &builder->insertion;
	SKDIRInsts* const insts = &insertion->blocks[0]->insts;
	const SKDLength allocas = skd_vec_length(insertion->allocas);
	const SKDLength rest = skd_vec_length(insertion->insts);
	if (!skd_slice_new(builder->ctx, insts, builder->allocator, SKD_NULLPTR, allocas + rest)) {
		return false;
	}
	skd_memory_copy(skd_slice_data(*insts), insertion->allocas, sizeof(SKDIRSlot) * allocas);
	skd_memory_copy(skd_slice_addr(*insts, allocas), insertion->insts, sizeof(SKDIRSlot) * rest);
	skd_vec_clear(insertion->allocas);
	skd_vec_clear(insertion->insts);
	return true;
}

static SKDBool skd_ir_yield_empty_blocks(SKDIRBuilder* builder) {
	const SKDIRInsertion* const insertion = &builder->insertion;
	const SKDLocation before = skd_ir_builder_locate(builder, SKD_LOCATION_NONE);
	for (SKDLength n = skd_vec_length(insertion->blocks), i = 1; i < n; i++) {
		if (skd_slice_length(insertion->blocks[i]->insts) != 0) {
			continue;
		}
		skd_ir_block_begin(builder, (SKDUint32)i);
		skd_ir_build_terminator(builder, SKD_IR_YIELD, SKD_NULLPTR, 0);
		skd_ir_block_end(builder);
	}
	skd_ir_builder_locate(builder, before);
	return builder->status == SKD_STATUS_OK;
}

static SKDBool skd_ir_function_end_(SKDIRBuilder* builder) {
	SKDIRInsertion* const insertion = &builder->insertion;
	SKDIRFunction* const fn = insertion->function;
	const SKDType* const type = fn->symbol.type;
	const SKDLength params =
		skd_type_sig_constants(type, ~(SKDLength)0) + skd_type_arguments(type);
	const SKDAllocator* const allocator = builder->allocator;
	if (!skd_ir_block_end_(builder) || !skd_ir_body_close(builder)
	 || !skd_ir_yield_empty_blocks(builder)
	 || !skd_slice_clone(builder->ctx, &fn->values, allocator, skd_vec_slice(insertion->values))
	 || !skd_slice_clone(builder->ctx, &fn->blocks, allocator, skd_vec_slice(insertion->blocks))
	 || !skd_slice_clone(builder->ctx, &fn->callees, allocator, skd_vec_slice(insertion->callees))
	 || !skd_slice_new(builder->ctx, &fn->args, allocator, SKD_NULLPTR, params))
	{
		return false;
	}
	for (SKDLength i = 0; i < params; i++) {
		skd_slice_store(fn->args, i, (SKDIRValue)(i + 1));
	}
	skd_ir_edited(builder->module, fn);
	insertion->function = SKD_NULLPTR;
	skd_ir_builder_release(builder);
	return true;
}

SKD_IR_GUARDED(SKDBool, skd_ir_function_resume, false,
	(SKDIRBuilder* builder, SKDIRFunction* function), skd_ir_function_resume_(builder, function))

SKD_IR_GUARDED(SKDBool, skd_ir_function_end, false, (SKDIRBuilder* builder),
	skd_ir_function_end_(builder))

SKD_IR_GUARDED(SKDBool, skd_ir_block_begin, false, (SKDIRBuilder* builder, SKDUint32 block),
	skd_ir_block_begin_(builder, block))

SKD_IR_GUARDED(SKDBool, skd_ir_block_end, false, (SKDIRBuilder* builder),
	skd_ir_block_end_(builder))

SKD_IR_GUARDED(SKDIRGlobal*, skd_ir_global_add, &builder->none_global,
	(SKDIRBuilder* builder, const SKDIRGlobal* from, SKDString name, const SKDType* type),
	skd_ir_global_add_(builder, from, name, type))

SKD_IR_GUARDED(SKDIRFunction*, skd_ir_function_add, &builder->none_function,
	(SKDIRBuilder* builder, const SKDIRFunction* from, SKDString name, const SKDType* type,
	 SKDBool generic),
	skd_ir_function_add_(builder, from, name, type, generic))

SKD_IR_GUARDED(SKDIRFunction*, skd_ir_function_declare, &builder->none_function,
	(SKDIRBuilder* builder, SKDString name, const SKDType* type, SKDBool generic),
	skd_ir_function_new_(builder, name, type, SKD_IR_LINKAGE_IMPORT, generic))

SKD_IR_GUARDED(SKDIRFunction*, skd_ir_function_begin, &builder->none_function,
	(SKDIRBuilder* builder, SKDString name, const SKDType* type, SKDIRLinkage linkage,
	 SKDBool generic),
	skd_ir_function_open_(builder, name, type, linkage, generic))

static SKDIRInst* skd_ir_build_(SKDIRBuilder* builder, SKDIROpcode opcode, SKDUint32 flags,
                                const SKDIROperand* operands, SKDUint32 count,
                                const SKDType* const* types, SKDUint32 results)
{
	SKDIRInsertion* const insertion = &builder->insertion;
	SKDContext* const ctx = builder->ctx;
	const SKDIRValue first = results != 0
		? (SKDIRValue)skd_vec_length(insertion->values)
		: SKD_IR_VALUE_NONE;
	SKDIRSlot** const into = opcode == SKD_IR_ALLOCA ? &insertion->allocas : &insertion->insts;
	SKDIRSlot slot = { SKD_NULLPTR, insertion->location };
	SKDIRValue value = SKD_IR_VALUE_NONE;
	if (!skd_ir_inst_new(ctx, builder->allocator, opcode, flags, first, operands, count, &slot.inst)
	 || !skd_vec_push(ctx, *into, slot))
	{
		return SKD_NULLPTR;
	}
	for (SKDUint32 i = 0; i < results; i++) {
		if (!skd_ir_value_new(builder, types[i], slot.inst, &value)) {
			return SKD_NULLPTR;
		}
	}
	return slot.inst;
}

SKD_IR_GUARDED(SKDIRInst*, skd_ir_build, (SKDIRInst*)builder->none,
	(SKDIRBuilder* builder, SKDIROpcode opcode, const SKDIROperand* operands, SKDUint32 count,
	 const SKDType* const* types, SKDUint32 results),
	skd_ir_build_(builder, opcode, 0, operands, count, types, results))

static SKDIROperand skd_ir_build_value_(SKDIRBuilder* builder, SKDIROpcode opcode,
                                        const SKDType* type, const SKDIROperand* operands,
                                        SKDUint32 count)
{
	const SKDIRInst* const inst = skd_ir_build_(builder, opcode, 0, operands, count, &type, 1);
	return inst ? skd_ir_value(skd_ir_result(inst)) : SKD_IR_NONE;
}
SKD_IR_GUARDED_OPERAND(skd_ir_build_value,
	(SKDIRBuilder* builder, SKDIROpcode opcode, const SKDType* type, const SKDIROperand* operands,
	 SKDUint32 count),
	skd_ir_build_value_(builder, opcode, type, operands, count))

SKDIROperand skd_ir_build_unary(SKDIRBuilder* builder, SKDIROpcode opcode, const SKDType* type,
                                SKDIROperand a)
{
	return skd_ir_build_value(builder, opcode, type, &a, 1);
}

SKDIROperand skd_ir_build_binary(SKDIRBuilder* builder, SKDIROpcode opcode, const SKDType* type,
                                 SKDIROperand a, SKDIROperand b)
{
	const SKDIROperand operands[2] = { a, b };
	return skd_ir_build_value(builder, opcode, type, operands, 2);
}

SKDIROperand skd_ir_build_ternary(SKDIRBuilder* builder, SKDIROpcode opcode, const SKDType* type,
                                  SKDIROperand a, SKDIROperand b, SKDIROperand c)
{
	const SKDIROperand operands[3] = { a, b, c };
	return skd_ir_build_value(builder, opcode, type, operands, 3);
}

static SKDIROperand skd_ir_build_typed_(SKDIRBuilder* builder, SKDIROpcode opcode,
                                        const SKDType* type, const SKDType* named,
                                        const SKDIROperand* operands, SKDUint32 count)
{
	SKDIROperand typed[SKD_IR_LIMIT];
	typed[0] = skd_ir_literal(0);
	for (SKDUint32 i = 0; i < count; i++) {
		typed[i + 1] = operands[i];
	}
	return skd_ir_name_type(builder->module, builder->ctx, named, &typed[0].word)
		? skd_ir_build_value_(builder, opcode, type, typed, count + 1)
		: SKD_IR_NONE;
}
SKD_IR_GUARDED_OPERAND(skd_ir_build_typed,
	(SKDIRBuilder* builder, SKDIROpcode opcode, const SKDType* type, const SKDType* named,
	 const SKDIROperand* operands, SKDUint32 count),
	skd_ir_build_typed_(builder, opcode, type, named, operands, count))

SKDIROperand skd_ir_build_literal(SKDIRBuilder* builder, const SKDType* type, SKDUint64 imm) {
	return builder->status == SKD_STATUS_OK ? skd_ir_literal_of(type, imm) : SKD_IR_NONE;
}

static SKDIROperand skd_ir_build_scalar_(SKDIRBuilder* builder, SKDScalarKind kind, SKDUint32 bits,
                                         SKDUint64 imm)
{
	(void)builder;
	const SKDType* const type = skd_type_scalar(kind, bits);
	if (!type) {
		return SKD_IR_NONE;
	}
	const SKDUint64 value = kind == SKD_SCALAR_KIND_FLOAT
		? skd_const_round(type, imm)
		: skd_const_normalize(type, imm);
	return skd_ir_literal_of(type, value);
}
static SKD_IR_GUARDED_OPERAND(skd_ir_build_scalar,
	(SKDIRBuilder* builder, SKDScalarKind kind, SKDUint32 bits, SKDUint64 imm),
	skd_ir_build_scalar_(builder, kind, bits, imm))
// Literal builders from skd_ir_build_b32 through skd_ir_build_f32, one per scalar type. Floats are
// rounded to the precision of the type, as literals in source are.
#define SKD(name, text, kind, bits, ctype, ...) \
	SKDIROperand \
	skd_ir_build_##text(SKDIRBuilder* builder, ctype number) { \
		const SKDUint64 imm = SKD_SCALAR_KIND_##kind == SKD_SCALAR_KIND_FLOAT \
			? skd_f32_bits((SKDFloat32)number) \
			: (SKDUint64)(SKDSint64)number; \
		return skd_ir_build_scalar(builder, SKD_SCALAR_KIND_##kind, bits, imm); \
	}
#include "tab/scalar.inl"

SKDIROperand skd_ir_build_number(SKDIRBuilder* builder, const SKDType* type, SKDSint64 number) {
	SKDIROperand lanes[4];
	if (type->kind != SKD_TYPE_KIND_VECTOR) {
		return skd_ir_build_literal(builder, type, skd_const_number(type, number));
	}
	const SKDType* const lane = skd_type_member(type, 0);
	const SKDLength count = skd_type_length(type);
	for (SKDLength i = 0; i < count; i++) {
		lanes[i] = skd_ir_build_literal(builder, lane, skd_const_number(lane, number));
	}
	return skd_ir_build_value(builder, SKD_IR_CONSTRUCT, type, lanes, (SKDUint32)count);
}

SKDIROperand skd_ir_build_convert(SKDIRBuilder* builder, SKDIROperand value, const SKDType* from,
                                  const SKDType* to)
{
	const SKDBool concrete = !skd_type_is_generic(from) && !skd_type_is_generic(to);
	const SKDBool truth = skd_type_is_bool(from);
	const SKDBool test = skd_type_is_bool(to);
	if (from == to) {
		return value;
	} else if (concrete && truth && !test) {
		// T(b) -> b ? 1 : 0
		const SKDType* wide = &SKD_TYPE_B32;
		if (from->kind == SKD_TYPE_KIND_VECTOR) {
			SKDTypeTable* const types = &builder->module->types;
			const SKDUint32 lanes = skd_type_lanes(from);
			skd_type_intern_vector(types, builder->ctx, SKD_TYPE_B32_.scalar, lanes, &wide);
		}
		const SKDIROperand b = skd_ir_build_convert(builder, value, from, wide);
		const SKDIROperand one = skd_ir_build_number(builder, to, 1);
		const SKDIROperand zero = skd_ir_build_number(builder, to, 0);
		return skd_ir_build_ternary(builder, SKD_IR_SELECT, to, b, one, zero);
	} else if (skd_type_is_handle(from) || skd_type_is_handle(to)) {
		return skd_ir_build_typed(builder, SKD_IR_BITCAST, to, from, &value, 1);
	}
	return skd_ir_build_typed(builder, SKD_IR_CONVERT, to, from, &value, 1);
}

SKDIROperand skd_ir_build_stored_address(SKDIRBuilder* builder, const SKDType* type,
                                         const SKDUint64* values, SKDLength* at)
{
	SKDTypeTable* const types = &builder->module->types;
	const SKDLength n_values = skd_const_count(type);
	const SKDIROperand global = skd_ir_literal((SKDUint32)skd_vec_length(builder->globals));
	const SKDType* reference = SKD_NULLPTR;
	skd_ir_constant_define(builder, SKD_STRING("folded"), type, values + *at, n_values);
	skd_type_intern_ref(types, builder->ctx, type, SKD_SPACE_CONSTANT, &reference);
	*at += n_values;
	return skd_ir_build_value(builder, SKD_IR_GLOBAL, reference, &global, 1);
}

static SKDIROperand skd_ir_build_stored(SKDIRBuilder* builder, const SKDType* type,
                                        const SKDUint64* values, SKDLength* at)
{
	const SKDIROperand address = skd_ir_build_stored_address(builder, type, values, at);
	return skd_ir_build_value(builder, SKD_IR_LOAD, type, &address, 1);
}

SKDIROperand skd_ir_build_folded(SKDIRBuilder* builder, const SKDType* type,
                                 const SKDUint64* values, SKDLength* at)
{
	if (skd_type_underlying(type)->kind == SKD_TYPE_KIND_SCALAR) {
		return skd_ir_build_literal(builder, type, values[(*at)++]);
	}
	const SKDLength count = skd_type_length(type);
	if (count > SKD_IR_LIMIT || skd_type_size(type) > SKD_VALUE_LIMIT) {
		return skd_ir_build_stored(builder, type, values, at);
	}
	SKDArena* const scratch = skd_acquire_scratch(builder->ctx);
	SKDIROperand* const parts =
		SKD_ALLOC_ARRAY(builder->ctx, &scratch->allocator, SKDIROperand, count, false);
	for (SKDLength i = 0; i < count; i++) {
		parts[i] = skd_ir_build_folded(builder, skd_type_member(type, i), values, at);
	}
	const SKDIROperand value = skd_ir_build_value(builder, SKD_IR_CONSTRUCT, type, parts, count);
	skd_release_scratch(builder->ctx, scratch);
	return value;
}

static SKDIRInst* skd_ir_build_template_call_(SKDIRBuilder* builder, SKDUint32 template_id,
                                              const SKDType* callee, const SKDIROperand* operands,
                                              SKDUint32 count, const SKDType* const* types,
                                              SKDUint32 results)
{
	SKDIRInsertion* const insertion = &builder->insertion;
	const SKDIRCallee record = { template_id, callee };
	SKDIROperand values[SKD_IR_LIMIT];
	if (count >= SKD_IR_LIMIT || !skd_vec_push(builder->ctx, insertion->callees, record)) {
		return SKD_NULLPTR;
	}
	values[0] = skd_ir_literal((SKDUint32)skd_vec_length(insertion->callees) - 1);
	skd_memory_copy(values + 1, operands, sizeof(SKDIROperand) * count);
	return skd_ir_build_(builder, SKD_IR_CALL_CONST, 0, values, count + 1, types, results);
}
SKD_IR_GUARDED(SKDIRInst*, skd_ir_build_template_call, (SKDIRInst*)builder->none,
	(SKDIRBuilder* builder, SKDUint32 template_id, const SKDType* callee,
	 const SKDIROperand* operands, SKDUint32 count, const SKDType* const* types, SKDUint32 results),
	skd_ir_build_template_call_(builder, template_id, callee, operands, count, types, results))

// Build 'opcode' and a new block for every block nested in it, after the condition of an if, and
// return the first block.
static SKDUint32 skd_ir_build_nested_(SKDIRBuilder* builder, SKDIROpcode opcode,
                                      SKDIROperand condition, SKDUint32 scope)
{
	const SKDUint32 conditions = skd_ir_is_if(opcode);
	const SKDUint32 count = conditions + skd_ir_opcode_blocks(opcode);
	SKDIROperand operands[3] = { condition, SKD_IR_NONE, SKD_IR_NONE };
	for (SKDUint32 i = conditions; i < count; i++) {
		operands[i] = skd_ir_literal(0);
		if (!skd_ir_block_new(builder, &operands[i].word)) {
			return 0;
		}
	}
	const SKDUint32 first = operands[conditions].word;
	return (opcode != SKD_IR_LOOP || skd_table_insert(builder->ctx, &builder->insertion.loops, first,
	                                                  first))
	    && skd_ir_build_(builder, opcode, scope, operands, count, SKD_NULLPTR, 0)
		? first
		: 0;
}
SKD_IR_GUARDED(SKDUint32, skd_ir_build_nested, 0,
	(SKDIRBuilder* builder, SKDIROpcode opcode, SKDIROperand condition, SKDIRScope scope),
	skd_ir_build_nested_(builder, opcode, condition, scope))
SKD_IR_GUARDED(SKDUint32, skd_ir_build_if, 0,
	(SKDIRBuilder* builder, SKDIROperand condition, SKDIRScope scope),
	skd_ir_build_nested_(builder, SKD_IR_IF, condition, scope))
SKD_IR_GUARDED(SKDUint32, skd_ir_build_if_const, 0,
	(SKDIRBuilder* builder, SKDIROperand condition),
	skd_ir_build_nested_(builder, SKD_IR_IF_CONST, condition, 0))
SKD_IR_GUARDED(SKDUint32, skd_ir_build_loop_const, 0, (SKDIRBuilder* builder),
	skd_ir_build_nested_(builder, SKD_IR_LOOP_CONST, SKD_IR_NONE, 0))
SKD_IR_GUARDED(SKDUint32, skd_ir_build_loop, 0, (SKDIRBuilder* builder, SKDIRScope scope),
	skd_ir_build_nested_(builder, SKD_IR_LOOP, SKD_IR_NONE, scope))

static SKDUint32 skd_ir_build_branch_(SKDIRBuilder* builder, SKDUint8 fast) {
	SKDIRInsertion* const insertion = &builder->insertion;
	SKDIRFrame* const frame = &skd_vec_last(insertion->frames);
	SKDIROperand next = skd_ir_literal(0);
	if (!skd_ir_block_new(builder, &next.word)
	 || !skd_ir_build_(builder, SKD_IR_BR, 0, &next, 1, SKD_NULLPTR, 0)
	 || !skd_ir_block_close(builder, frame))
	{
		return 0;
	}
	frame->current = next.word;
	insertion->blocks[next.word]->fast = fast;
	return next.word;
}
SKD_IR_GUARDED(SKDUint32, skd_ir_build_branch, 0, (SKDIRBuilder* builder, SKDUint8 fast),
	skd_ir_build_branch_(builder, fast))

// Find the innermost loop being built. Since PHI operands are matched to edges by number, breaks
// and continues are numbered in order within that loop.
static SKDIRBlock* skd_ir_builder_loop(SKDIRBuilder* builder) {
	SKDIRInsertion* const insertion = &builder->insertion;
	const SKDLength n = skd_vec_length(insertion->frames);
	const SKDUint32 loop = n != 0 ? insertion->frames[n - 1].loop : 0;
	if (loop) {
		return insertion->blocks[loop];
	}
	return builder->status == SKD_STATUS_OK ? SKD_NULLPTR : &builder->none_block;
}

void skd_ir_build_terminator(SKDIRBuilder* builder, SKDIROpcode opcode,
                             const SKDIROperand* operands, SKDUint32 count)
{
	SKDIRBlock* const body = skd_ir_builder_loop(builder);
	SKDIROperand edge = skd_ir_literal(0);
	if (opcode != SKD_IR_CONTINUE && opcode != SKD_IR_BREAK) {
		skd_ir_build(builder, opcode, operands, count, SKD_NULLPTR, 0);
		return;
	} else if (body && opcode == SKD_IR_CONTINUE) {
		edge.word = body->continues++;
	} else if (body) {
		edge.word = body->breaks++;
	}
	skd_ir_build(builder, opcode, &edge, 1, SKD_NULLPTR, 0);
}

// Build a break or continue with an explicit edge number, for passes that leave gaps in the
// numbering. The edge count of the loop is raised to cover it.
void skd_ir_build_edge(SKDIRBuilder* builder, SKDIROpcode opcode, SKDUint32 edge) {
	SKDIRBlock* const body = skd_ir_builder_loop(builder);
	SKDUint32* const count = opcode == SKD_IR_CONTINUE ? &body->continues : &body->breaks;
	const SKDIROperand operand = skd_ir_literal(edge);
	skd_ir_build(builder, opcode, &operand, 1, SKD_NULLPTR, 0);
	*count = SKD_MAX(edge + 1, *count);
}

const SKDString SKD_IR_STAGES[] = {
#define SKD(name, text, ...) SKD_STRING_INIT(text),
#include "tab/ir_stage.inl"
};

static const SKDIRContextRow SKD_IR_CONTEXTS[] = {
#define SKD(name, text, type, stages, ...) \
	{ SKD_STRING_INIT(text), SKD_STRING_INIT(type), (stages) << 1 },
#include "tab/ir_context.inl"
};

static const SKDIRBuiltinRow SKD_IR_BUILTINS[] = {
#define SKD(name, text, type, length, stages, ...) \
	{ SKD_STRING_INIT(text), SKD_STRING_INIT(type), length, stages },
#include "tab/ir_builtin.inl"
};

static const SKDIRBindRow SKD_IR_BINDS[] = {
#define SKD(name, text, inputs, outputs, set, space, layout) \
	{ SKD_STRING_INIT(text), inputs, outputs, SKD_IR_SET_##set, SKD_SPACE_##space, \
	  SKD_LAYOUT_##layout },
#include "tab/ir_bind.inl"
};

static const SKDString SKD_IR_DEPTHS[] = {
#define SKD(name, text, ir, ...) SKD_STRING_INIT(ir),
#include "tab/ir_depth.inl"
};

const SKDString SKD_IR_INTERPOLATES[] = {
#define SKD(name, text, ...) SKD_STRING_INIT(text),
#include "tab/ir_interpolate.inl"
};

const SKDString SKD_IR_SAMPLINGS[] = {
#define SKD(name, text, ...) SKD_STRING_INIT(text),
#include "tab/ir_sampling.inl"
};

static const SKDBool SKD_IR_INTERPOLATE_SAMPLED[] = {
#define SKD(name, text, glsl, spirv, air, sampled, ...) sampled,
#include "tab/ir_interpolate.inl"
};

SKDBool skd_ir_is_sampled(SKDIRInterpolate interpolate) {
	return SKD_IR_INTERPOLATE_SAMPLED[interpolate];
}

SKD_STATIC_ASSERT(SKD_IR_FORMAT_COUNT <= (1u << (8 - SKD_IR_BIND_FORMAT_SHIFT)), SKDIRFormat);

static const SKDIRFormatRow SKD_IR_FORMATS[] = {
#define SKD(name, glsl, kind, extended, apis) \
	{ SKD_STRING_INIT(glsl), SKD_SCALAR_KIND_##kind, extended, SKD_IR_FORMAT_##apis },
#include "tab/ir_format.inl"
};

const SKDIRFormatRow* skd_ir_format_row(SKDIRFormat format) {
	return &SKD_IR_FORMATS[format];
}

SKDBool skd_ir_format_fits(SKDIRFormat format, const SKDType* type) {
	if (format == SKD_IR_FORMAT_NONE) {
		return true;
	} else if (format >= SKD_IR_FORMAT_COUNT || !skd_type_is_image(type)) {
		return false;
	}
	return skd_type_texel(type).kind == SKD_IR_FORMATS[format].kind;
}

SKDString skd_ir_stage_name(SKDIRStage stage) {
	return SKD_IR_STAGES[stage];
}

static const SKDString SKD_IR_INTRINSICS[] = {
#define SKD(name, text) SKD_STRING_INIT(text),
#include "tab/intrinsic.inl"
};

SKDString skd_ir_intrinsic_name(SKDIRIntrinsic intrinsic) {
	return SKD_IR_INTRINSICS[intrinsic];
}

SKDUint64 skd_ir_intrinsic_value(SKDIRIntrinsic intrinsic, const SKDType* type) {
	if (intrinsic == SKD_IR_INTRINSIC_COUNT_OF) {
		const SKDBool fields = type->kind == SKD_TYPE_KIND_STRUCT || type->kind == SKD_TYPE_KIND_TUPLE;
		return fields ? 0 : skd_type_length(type);
	}
	return intrinsic == SKD_IR_INTRINSIC_SIZE_OF ? type->size : type->align;
}

static SKDBool skd_ir_spelled(SKDString want, const SKDType* type) {
	const SKDBool vector = type->kind == SKD_TYPE_KIND_VECTOR;
	const SKDString name = vector || type->kind == SKD_TYPE_KIND_SCALAR
		? skd_type_scalar_name(skd_type_scalar_of(type))
		: SKD_STRING("?");
	const SKDLength length = skd_string_length(name);
	return skd_string_length(want) == length + (vector ? 2u : 0u)
	    && skd_string_begins(want, name)
	    && (!vector || (skd_slice_load(want, length) == 'x'
	                 && skd_slice_load(want, length + 1) == '0' + skd_type_lanes(type)));
}

const SKDIRContextRow* skd_ir_context_row(SKDIRContext context) {
	return &SKD_IR_CONTEXTS[context];
}

const SKDIRBuiltinRow* skd_ir_builtin_row(SKDIRBuiltin builtin) {
	return &SKD_IR_BUILTINS[builtin];
}

const SKDIRBindRow* skd_ir_bind_row(SKDIRBind kind) {
	return &SKD_IR_BINDS[kind];
}

SKDBool skd_ir_context_fits(SKDIRContext context, const SKDType* type) {
	return skd_ir_spelled(SKD_IR_CONTEXTS[context].type, type);
}

SKDBool skd_ir_bind_is_buffer(SKDIRBind kind) {
	return SKD_IR_BINDS[kind].set == SKD_IR_SET_BUFFERS;
}

SKDBool skd_ir_builtin_fits(SKDIRBuiltin builtin, const SKDType* type) {
	const SKDIRBuiltinRow* const row = &SKD_IR_BUILTINS[builtin];
	if (row->length == 0) {
		return skd_ir_spelled(row->type, type);
	}
	return type->kind == SKD_TYPE_KIND_ARRAY && skd_type_length(type) - 1 < row->length
	    && skd_ir_spelled(row->type, skd_type_elem(type));
}

SKDSpace skd_ir_global_space(const SKDIRGlobal* global) {
	if (global->storage == SKD_IR_STORAGE_BOUND) {
		return SKD_IR_BINDS[global->binding.kind].space;
	}
	return global->storage == SKD_IR_STORAGE_WORKGROUP ? SKD_SPACE_WORKGROUP : SKD_SPACE_CONSTANT;
}

static SKDIRHandle skd_ir_handle_join(SKDIRHandle a, SKDIRHandle b) {
	if (a == SKD_IR_HANDLE_NONE || a == b) {
		return b;
	} else if (b == SKD_IR_HANDLE_NONE) {
		return a;
	}
	return a == SKD_IR_HANDLE_MIXED || b == SKD_IR_HANDLE_MIXED || a == SKD_IR_HANDLE_EXPLICIT
	    || b == SKD_IR_HANDLE_EXPLICIT
		? SKD_IR_HANDLE_MIXED
		: SKD_IR_HANDLE_IMPLICIT;
}

SKDIRValue skd_ir_trace(const SKDIRFunction* fn, SKDIRValue value, const SKDIROpcode* through,
                        SKDLength count)
{
	for (const SKDIRInst* def = skd_ir_value_def(fn, value); def; def = skd_ir_value_def(fn, value)) {
		SKDLength i = 0;
		while (i < count && through[i] != skd_ir_opcode(def)) {
			i++;
		}
		if (i == count) {
			return value;
		}
		value = skd_ir_index(def, 0);
	}
	return value;
}

static void skd_ir_invariant_mark(SKDBitset* marked, SKDVec(SKDIRValue)* work, SKDContext* ctx,
                                  const SKDIRInst* inst, SKDLength index)
{
	const SKDIRValue value = skd_ir_index(inst, index);
	if (!skd_ir_is_literal_at(inst, index) && value != SKD_IR_VALUE_NONE
	 && !skd_bitset_test(marked, value))
	{
		skd_bitset_mark(marked, value);
		skd_vec_push(ctx, *work, value);
	}
}

// DXIL has no invariant signature qualifier and Metal AIR only allows the use of air.invariant on
// air.position, so invariance on other outputs (and on any output when fast-math is enabled via
// [[math(...)]] or --math-flags) relies on keeping the arithmetic that feeds those outputs strict.
// Walk backward from the invariant fields of each return value, including local allocas written
// before mem2reg/sroa, so algebraic rewrites and backends can drop fast-math on just that slice
// while leaving non-invariant outputs fast.
SKDBitset skd_ir_invariant_values(const SKDIRFunction* fn, SKDContext* ctx) {
	SKDBitset marked = { SKD_NULLPTR, SKD_NULLPTR, 0 };
	SKDBool any = false;
	for (SKDLength n = fn->stage == SKD_IR_STAGE_VERTEX ? skd_slice_length(fn->outputs) : 0, i = 0;
	     i < n; i++)
	{
		any = any || skd_ir_bind_invariant(skd_slice_load(fn->outputs, i));
	}
	if (!any) {
		return marked;
	}
	marked = skd_acquire_scratch_bitset(ctx, skd_slice_length(fn->values));
	SKDVec(SKDIRValue) work = skd_acquire_scratch_vec(ctx, SKDIRValue, 16);
	for skd_slice_each(SKDIRBlock* const, block, fn->blocks) {
		for skd_slice_each(const SKDIRSlot, elem, (*block)->insts) {
			const SKDIRInst* const inst = elem->inst;
			if (skd_ir_opcode(inst) != SKD_IR_RETURN || skd_slice_length(skd_ir_operands(inst)) == 0
			 || skd_ir_is_literal_at(inst, 0))
			{
				continue;
			}
			const SKDIRInst* const def = skd_ir_value_def(fn, skd_ir_index(inst, 0));
			if (!def || skd_ir_opcode(def) != SKD_IR_CONSTRUCT) {
				skd_ir_invariant_mark(&marked, &work, ctx, inst, 0);
				continue;
			}
			for skd_slice_enumerate(i, fn->outputs) {
				if (skd_ir_bind_invariant(skd_slice_load(fn->outputs, i))) {
					skd_ir_invariant_mark(&marked, &work, ctx, def, i);
				}
			}
		}
	}
	while (skd_vec_length(work) != 0) {
		const SKDIRValue value = skd_vec_pop(work);
		const SKDIRInst* const def = skd_ir_value_def(fn, value);
		if (!def) {
			continue;
		}
		for skd_slice_enumerate(i, skd_ir_operands(def)) {
			skd_ir_invariant_mark(&marked, &work, ctx, def, i);
		}
		if (skd_ir_opcode(def) != SKD_IR_ALLOCA) {
			continue;
		}
		for skd_slice_each(SKDIRBlock* const, block, fn->blocks) {
			for skd_slice_each(const SKDIRSlot, elem, (*block)->insts) {
				const SKDIRInst* const inst = elem->inst;
				if (skd_ir_opcode(inst) == SKD_IR_STORE
				 && skd_ir_handle_root(fn, skd_ir_index(inst, 0)) == value)
				{
					skd_ir_invariant_mark(&marked, &work, ctx, inst, 1);
				}
			}
		}
	}
	skd_release_scratch_vec(ctx, work);
	return marked;
}

SKDIRValue skd_ir_handle_root(const SKDIRFunction* fn, SKDIRValue pointer) {
	static const SKDIROpcode STEPS[] = { SKD_IR_ACCESS };
	return skd_ir_trace(fn, pointer, STEPS, SKD_COUNTOF(STEPS));
}

const SKDIRInst* skd_ir_image_source(const SKDIRFunction* fn, SKDIRValue image) {
	static const SKDIROpcode STEPS[] = { SKD_IR_LAYER, SKD_IR_ACCESS, SKD_IR_SAMPLED };
	return skd_ir_value_def(fn, skd_ir_trace(fn, image, STEPS, SKD_COUNTOF(STEPS)));
}

void skd_ir_mark_sample(const SKDIRFunction* fn, const SKDIRInst* inst, SKDUint8* marks) {
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDIROpcode dense = skd_ir_dense(opcode);
	const SKDBool compared = skd_ir_uncompared(dense) != dense;
	if (!compared && opcode != SKD_IR_IMGLOAD) {
		return;
	}
	const SKDIRValue operand = skd_ir_index(inst, 0);
	if (!compared && skd_type_is_image(skd_ir_value_type(fn, operand))) {
		return;
	}
	const SKDUint8 mark = compared ? SKD_IR_SAMPLE_COMPARED : SKD_IR_SAMPLE_FETCHED;
	const SKDIRInst* const source = skd_ir_image_source(fn, operand);
	if (source && skd_ir_opcode(source) == SKD_IR_GLOBAL) {
		marks[skd_ir_index(source, 0)] |= mark;
	}
}

static SKDIRHandle skd_ir_result_handle(const SKDIRModule* module, const SKDIRFunction* fn,
                                        const SKDIRInst* inst, const SKDUint8* kinds)
{
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDType* const type = skd_ir_value_type(fn, skd_ir_result(inst));
	SKDIRHandle handle = SKD_IR_HANDLE_NONE;
	switch (opcode) {
	case SKD_IR_GLOBAL: {
		const SKDIRGlobal* const global = skd_slice_load(module->globals, skd_ir_index(inst, 0));
		const SKDIRBind kind = (SKDIRBind)global->binding.kind;
		if (global->storage != SKD_IR_STORAGE_BOUND) {
			return SKD_IR_HANDLE_NONE;
		} else if (kind == SKD_IR_BIND_HEAP) {
			return SKD_IR_HANDLE_EXPLICIT;
		}
		return skd_ir_bind_is_handle(kind) ? SKD_IR_HANDLE_BOUND : SKD_IR_HANDLE_NONE;
	}
	case SKD_IR_ACCESS: case SKD_IR_SAMPLED: case SKD_IR_LAYER:
		return (SKDIRHandle)kinds[skd_ir_index(inst, 0)];
	case SKD_IR_LOAD: {
		const SKDIRValue pointer = skd_ir_index(inst, 0);
		const SKDIRInst* const root = skd_slice_addr(fn->values, skd_ir_handle_root(fn, pointer))->def;
		handle = (SKDIRHandle)kinds[pointer];
		if (handle != SKD_IR_HANDLE_NONE || !skd_type_has_handles(type)) {
			return handle;
		}
		return root && skd_ir_opcode(root) == SKD_IR_ALLOCA ? handle : SKD_IR_HANDLE_IMPLICIT;
	}
	case SKD_IR_BITCAST: case SKD_IR_CALL:
		return skd_type_has_handles(type) ? SKD_IR_HANDLE_IMPLICIT : SKD_IR_HANDLE_NONE;
	case SKD_IR_EXTRACT: case SKD_IR_INSERT: case SKD_IR_CONSTRUCT: case SKD_IR_SELECT:
	case SKD_IR_PHI:
		if (!skd_type_has_handles(type)) {
			return SKD_IR_HANDLE_NONE;
		}
		for skd_slice_enumerate(i, skd_ir_operands(inst)) {
			const SKDIROperand operand = skd_ir_operand(inst, i);
			if (!operand.literal && skd_type_has_handles(skd_ir_value_type(fn, operand.word))) {
				handle = skd_ir_handle_join(handle, (SKDIRHandle)kinds[operand.word]);
			}
		}
		return handle;
	default: return SKD_IR_HANDLE_NONE;
	}
}

typedef struct SKDIRHandles SKDIRHandles;

struct SKDIRHandles {
	const SKDIRModule* module;
	SKDUint8*          kinds;
};

static void skd_ir_handles_transfer(SKDIRFlow* flow, SKDUint32 number) {
	const SKDIRHandles* const handles = (const SKDIRHandles*)flow->udata;
	const SKDIRFunction* const fn = flow->fn;
	const SKDIRInst* const inst = skd_ir_flow_inst(flow, number);
	SKDUint8* const kinds = handles->kinds;
	const SKDIRValue result = skd_ir_result(inst);
	SKDIRValue target = result;
	SKDIRHandle handle = SKD_IR_HANDLE_NONE;
	if (skd_ir_opcode(inst) == SKD_IR_STORE && !skd_ir_is_literal_at(inst, 1)) {
		target = skd_ir_handle_root(fn, skd_ir_index(inst, 0));
		const SKDIRInst* const root = skd_slice_addr(fn->values, target)->def;
		handle = root && skd_ir_opcode(root) == SKD_IR_ALLOCA
			? (SKDIRHandle)kinds[skd_ir_index(inst, 1)]
			: SKD_IR_HANDLE_NONE;
	} else if (result != SKD_IR_VALUE_NONE) {
		handle = skd_ir_result_handle(handles->module, fn, inst, kinds);
	}
	if (target != SKD_IR_VALUE_NONE && handle != SKD_IR_HANDLE_NONE) {
		const SKDIRHandle join = skd_ir_handle_join((SKDIRHandle)kinds[target], handle);
		if (join != kinds[target]) {
			kinds[target] = (SKDUint8)join;
			skd_ir_flow_changed(flow, target);
		}
	}
}

void skd_ir_handles(const SKDIRModule* module, const SKDIRFunction* fn, SKDUint8* kinds,
                    SKDContext* ctx)
{
	SKDIRHandles handles = { module, kinds };
	SKDIRFlow flow;
	skd_memory_fill(kinds, 0, skd_slice_length(fn->values));
	for skd_slice_each(const SKDIRValue, arg, fn->args) {
		const SKDType* const type = skd_ir_value_type(fn, *arg);
		kinds[*arg] = skd_type_has_handles(type) ? SKD_IR_HANDLE_IMPLICIT : SKD_IR_HANDLE_NONE;
	}
	skd_ir_flow_init(&flow, fn, skd_ir_handles_transfer, &handles, ctx);
	skd_ir_flow_push_all(&flow);
	skd_ir_flow_run(&flow);
	skd_ir_flow_fini(&flow);
}

SKDIRBindCounts skd_ir_bind_counts(const SKDIRModule* module) {
	SKDIRBindCounts counts = { 0, 0, 0, 0 };
	for skd_slice_each(SKDIRGlobal* const, elem, module->globals) {
		const SKDIRBinding binding = (*elem)->binding;
		const SKDUint64 next = (SKDUint64)binding.number + 1;
		if ((*elem)->storage != SKD_IR_STORAGE_BOUND) {
			continue;
		} else if (binding.kind == SKD_IR_BIND_CONSTANT || binding.kind == SKD_IR_BIND_HEAP) {
			counts.constants = SKD_MAX(counts.constants, next);
		} else if (binding.kind == SKD_IR_BIND_TEXTURE) {
			counts.textures = SKD_MAX(counts.textures, next);
		} else if (binding.kind == SKD_IR_BIND_SAMPLER) {
			counts.samplers = SKD_MAX(counts.samplers, next);
		} else if (binding.kind == SKD_IR_BIND_IMMEDIATE) {
			counts.immediates = 1;
		}
	}
	return counts;
}

static SKDSint32 skd_ir_compare_immediates(const void* udata, const void* a, const void* b) {
	const SKDUint64 left = ((const SKDIRImmediate*)a)->offset;
	const SKDUint64 right = ((const SKDIRImmediate*)b)->offset;
	(void)udata;
	return (left > right) - (left < right);
}

// Return the first item in conflict with the last one kept, or 'count' when none is.
SKDLength skd_ir_merge_immediates(SKDContext* ctx, void* items, SKDLength count, SKDLength stride,
                                  SKDLength* kept)
{
	SKDUint8* const bytes = (SKDUint8*)items;
	SKDArena* const scratch = skd_acquire_scratch(ctx);
	void* const spare = SKD_ALLOC_ARRAY(ctx, &scratch->allocator, SKDUint8, count * stride, false);
	skd_sort(items, spare, count, stride, skd_ir_compare_immediates, SKD_NULLPTR);
	skd_release_scratch(ctx, scratch);
	*kept = 0;
	for (SKDLength i = 0; i < count; i++) {
		const SKDIRImmediate* const member = (const SKDIRImmediate*)(bytes + i * stride);
		const SKDIRImmediate* const last = *kept != 0
			? (const SKDIRImmediate*)(bytes + (*kept - 1) * stride)
			: SKD_NULLPTR;
		if (last && last->offset == member->offset && last->type == member->type) {
			continue;
		} else if (last && last->offset + last->type->size > member->offset) {
			return i;
		}
		if (*kept != i) {
			skd_memory_copy(bytes + *kept * stride, member, stride);
		}
		*kept += 1;
	}
	return count;
}

SKDBool skd_ir_immediates(const SKDIRModule* module, SKDContext* ctx,
                          SKDVec(SKDIRImmediate)* members)
{
	SKDLength kept = 0;
	skd_vec_clear(*members);
	for skd_slice_each(SKDIRGlobal* const, elem, module->globals) {
		const SKDIRGlobal* const global = *elem;
		if (global->storage == SKD_IR_STORAGE_BOUND
		 && global->binding.kind == SKD_IR_BIND_IMMEDIATE)
		{
			const SKDIRImmediate member = { global->binding.number, global->symbol.type };
			skd_vec_push(ctx, *members, member);
		}
	}
	const SKDLength count = skd_vec_length(*members);
	const SKDLength conflict = skd_ir_merge_immediates(ctx, *members, count, sizeof **members, &kept);
	skd_vec_resize(ctx, *members, kept);
	return conflict == count;
}

SKDLength skd_ir_immediate_member(const SKDVec(SKDIRImmediate) members, SKDUint64 offset) {
	SKDLength low = 0;
	SKDLength high = skd_vec_length(members);
	while (high - low > 1) {
		const SKDLength middle = low + (high - low) / 2;
		if (members[middle].offset <= offset) {
			low = middle;
		} else {
			high = middle;
		}
	}
	return low;
}

void skd_ir_reach(SKDIRModule* module, SKDBitset* functions, SKDBitset* globals, SKDContext* ctx) {
	SKDVec(SKDUint32) pending = skd_acquire_scratch_vec(ctx, SKDUint32, 16);
	for (SKDUint32 n = (SKDUint32)skd_slice_length(module->functions), i = 0; i < n; i++) {
		if (skd_bitset_test(functions, i)) {
			skd_vec_push(ctx, pending, i);
		}
	}
	while (skd_vec_length(pending) != 0) {
		const SKDIRFunction* const fn = skd_slice_load(module->functions, skd_vec_pop(pending));
		const SKDIRSummary* const summary = skd_ir_summary(module, fn, ctx);
		for (SKDLength i = 0; i < summary->calls; i++) {
			if (!skd_bitset_test(functions, summary->names[i])) {
				skd_bitset_mark(functions, summary->names[i]);
				skd_vec_push(ctx, pending, summary->names[i]);
			}
		}
		for (SKDLength i = summary->calls; globals && i < summary->count; i++) {
			skd_bitset_mark(globals, summary->names[i]);
		}
	}
	skd_release_scratch_vec(ctx, pending);
}

SKDBool skd_ir_bind_takes(SKDIRBind kind, const SKDType* type) {
	return type->kind == SKD_TYPE_KIND_IMAGE
		? kind == (skd_type_is_image(type) ? SKD_IR_BIND_IMAGE : SKD_IR_BIND_TEXTURE)
		: type->kind == SKD_TYPE_KIND_SAMPLER && kind == SKD_IR_BIND_SAMPLER;
}

SKDBool skd_ir_bind_allowed(SKDIRBind kind, SKDIRBuiltin builtin, SKDIRStage stage, SKDBool output)
{
	const SKDUint8 writes = kind == SKD_IR_BIND_BUILTIN
		? SKD_IR_BUILTINS[builtin].stages
		: SKD_IR_BINDS[kind].outputs;
	const SKDUint8 mask = output ? writes : SKD_IR_BINDS[kind].inputs;
	return stage != SKD_IR_STAGE_NONE && (mask & (1u << (stage - 1))) != 0;
}

SKDBool skd_ir_bind_occupy(SKDContext* ctx, SKDTable* slots, SKDIRBind kind, SKDUint32 number,
                           const SKDType* type, SKDUint32 index, SKDUint32* other)
{
	const SKDBool located = kind == SKD_IR_BIND_ATTRIBUTE || kind == SKD_IR_BIND_LOCATION;
	const SKDUint64 key = kind == SKD_IR_BIND_HEAP ? SKD_IR_BIND_CONSTANT : kind;
	SKDUint64 n_slots = 1;
	if (located && type->kind == SKD_TYPE_KIND_MATRIX) {
		n_slots = skd_type_cols(type);
	} else if (located && skd_type_lanes(type) > 2 && skd_type_scalar_of(type).bits == 64) {
		n_slots = 2;
	}
	const SKDUint64 last = (SKDUint64)number + n_slots;
	for (SKDUint64 slot = number; slot < last; slot++) {
		if (skd_table_find_key(slots, slot << 8 | key, other)) {
			return false;
		}
		skd_table_insert(ctx, slots, slot << 8 | key, index);
	}
	return true;
}

SKDBool skd_ir_bind_find(SKDString name, SKDIRBind* kind, SKDIRBuiltin* builtin) {
	const SKDLength index = 1 + skd_string_search(&SKD_IR_BINDS[1].name, SKD_IR_BIND_BUILTIN - 1,
	                                              sizeof *SKD_IR_BINDS, name);
	if (index < SKD_IR_BIND_BUILTIN || skd_ir_builtin_find(name, builtin)) {
		*kind = (SKDIRBind)index;
		return true;
	}
	return false;
}

SKDBool skd_ir_stage_find(SKDString name, SKDIRStage* stage) {
	const SKDLength count = SKD_COUNTOF(SKD_IR_STAGES) - 1;
	const SKDLength index = skd_string_search(SKD_IR_STAGES + 1, count, sizeof(SKDString), name);
	if (index == count) {
		return false;
	}
	*stage = (SKDIRStage)(index + 1);
	return true;
}

SKDBool skd_ir_builtin_find(SKDString name, SKDIRBuiltin* builtin) {
	const SKDLength count = SKD_COUNTOF(SKD_IR_BUILTINS);
	const SKDLength stride = sizeof *SKD_IR_BUILTINS;
	const SKDLength index = skd_string_search(&SKD_IR_BUILTINS[0].name, count, stride, name);
	if (index == count) {
		return false;
	}
	*builtin = (SKDIRBuiltin)index;
	return true;
}

static void skd_ir_print_binding(SKDStream* stream, SKDIRBinding binding) {
	const SKDString kind = SKD_IR_BINDS[binding.kind].name;
	if (binding.kind == SKD_IR_BIND_BUILTIN) {
		skd_fmt(stream, "{} {}", kind, SKD_IR_BUILTINS[binding.number].name);
	} else if (binding.kind != SKD_IR_BIND_NONE) {
		skd_fmt(stream, "{} {}", kind, binding.number);
	}
	if (skd_ir_bind_index(binding) != 0) {
		skd_fmt(stream, " index {}", skd_ir_bind_index(binding));
	}
	if (binding.kind == SKD_IR_BIND_LOCATION && binding.interpolate != SKD_IR_INTERPOLATE_SMOOTH) {
		skd_fmt(stream, " {}", SKD_IR_INTERPOLATES[binding.interpolate]);
	}
	if (binding.kind == SKD_IR_BIND_LOCATION && binding.sampling != SKD_IR_SAMPLING_CENTER) {
		skd_fmt(stream, " {}", SKD_IR_SAMPLINGS[binding.sampling]);
	}
	if (binding.kind == SKD_IR_BIND_IMAGE && skd_ir_bind_format(binding) != SKD_IR_FORMAT_NONE) {
		skd_fmt(stream, " {}", SKD_IR_FORMATS[skd_ir_bind_format(binding)].name);
	}
	if (skd_ir_bind_invariant(binding)) {
		skd_stream_print(stream, SKD_STRING(" invariant"));
	}
}

static const SKDString SKD_IR_STORAGES[] = {
#define SKD(name, text) SKD_STRING_INIT(text),
#include "tab/ir_storage.inl"
};

static const SKDString SKD_IR_LINKAGES[] = {
#define SKD(name, text) SKD_STRING_INIT(text),
#include "tab/ir_linkage.inl"
};

static const SKDString SKD_IR_INLINES[] = {
#define SKD(name, text, ...) SKD_STRING_INIT(text),
#include "tab/ir_inline.inl"
};

static const SKDString SKD_IR_SCOPES[] = {
#define SKD(name, text, ...) SKD_STRING_INIT(text),
#include "tab/ir_scope.inl"
};

SKDString skd_ir_scope_name(SKDIRScope scope) {
	return SKD_IR_SCOPES[scope];
}

static void skd_ir_print_value(SKDStream* stream, const SKDIRPrinter* printer, SKDIRValue value) {
	if (value != SKD_IR_VALUE_NONE && value <= printer->constants) {
		skd_fmt(stream, "%k{}", value - 1);
	} else {
		skd_fmt(stream, "%r{}", value);
	}
}

static void skd_ir_print_values(SKDStream* stream, const SKDIRPrinter* printer,
                                const SKDIRValue* values, SKDIRValue first, SKDLength count)
{
	for (SKDLength i = 0; i < count; i++) {
		skd_stream_print(stream, i == 0 ? SKD_STRING("") : SKD_STRING(", "));
		skd_ir_print_value(stream, printer, values ? values[i] : first + (SKDIRValue)i);
	}
}

static void skd_ir_print_next(SKDStream* stream, SKDUint32* printed) {
	skd_stream_print(stream, *printed == 0 ? SKD_STRING(" ") : SKD_STRING(", "));
	*printed += 1;
}

static SKDBool skd_ir_print_imm(SKDStream* stream, const SKDType* type, SKDUint64 imm) {
	if (type->kind == SKD_TYPE_KIND_PARAM) {
		const SKDType* const shown = skd_type_kinds(type) == 1u << SKD_SCALAR_KIND_FLOAT
			? &SKD_TYPE_F32
			: &SKD_TYPE_I64;
		return skd_ir_print_imm(stream, shown, skd_const_instantiate(imm, type, shown));
	} else if (type->kind == SKD_TYPE_KIND_ENUM) {
		return skd_fmt(stream, "{}", (SKDSint64)imm);
	} else if (type->kind == SKD_TYPE_KIND_DOMAIN) {
		return skd_ir_print_imm(stream, skd_type_underlying(type), imm);
	}
	switch (skd_type_scalar_of(type).kind) {
	case SKD_SCALAR_KIND_BOOL:  return skd_fmt(stream, "{}", (SKDBool)(imm != 0));
	case SKD_SCALAR_KIND_SINT:  return skd_fmt(stream, "{}", (SKDSint64)imm);
	case SKD_SCALAR_KIND_UINT:  return skd_fmt(stream, "{}", imm);
	case SKD_SCALAR_KIND_FLOAT: {
		// Print whole numbers below 2^53 with ".0" and everything else in hex to stay exact.
		const SKDFloat64 value = skd_f32_from_bits((SKDUint32)imm);
		const SKDBool negative = skd_f32_sign((SKDUint32)imm) != 0;
		const SKDFloat64 size = negative ? -value : value;
		if (size < skd_f64_pow2(SKD_F64_MANTISSA + 1) && size == (SKDFloat64)(SKDUint64)size) {
			const SKDString sign = negative ? SKD_STRING("-") : SKD_STRING("");
			return skd_fmt(stream, "{}{}.0", sign, (SKDUint64)size);
		}
		return skd_fmt(stream, "{:a}", value);
	}
	}
	return false;
}

static void skd_ir_print_name(SKDStream* stream, SKDString name, SKDUint32 overload) {
	skd_fmt(stream, "@{}", name);
	if (overload != 0) {
		skd_fmt(stream, ".{}", overload);
	}
}

// Print vectors and matrices one lane at a time as scalars and aggregates element by element.
static void skd_ir_print_slots(SKDStream* stream, const SKDType* type, const SKDUint64* data,
                               SKDLength* offset)
{
	if (skd_type_underlying(type)->kind == SKD_TYPE_KIND_SCALAR) {
		skd_stream_print(stream, *offset ? SKD_STRING(", $") : SKD_STRING(" $"));
		skd_ir_print_imm(stream, type, data[(*offset)++]);
	}
	for (SKDLength n = skd_type_length(type), i = 0; i < n; i++) {
		skd_ir_print_slots(stream, skd_type_member(type, i), data, offset);
	}
}

static SKDLength skd_ir_print_lead(const SKDIRPrinter* printer, const SKDIRInst* inst,
                                   SKDIRTargets targets, SKDUint32* printed)
{
	SKDStream* const stream = printer->stream;
	const SKDUint32 opcode = skd_ir_opcode(inst);
	const SKDIRValues operands = skd_ir_operands(inst);
	if (opcode == SKD_IR_CALL || opcode == SKD_IR_GLOBAL || opcode == SKD_IR_INPUT) {
		const SKDUint32 index = *skd_slice_data(operands);
		skd_ir_print_next(stream, printed);
		if (skd_ir_names_function(opcode)) {
			const SKDIRFunction* const fn = skd_slice_load(printer->module->functions, index);
			skd_ir_print_name(stream, fn->symbol.name, fn->symbol.overload);
		} else if (opcode == SKD_IR_GLOBAL) {
			const SKDIRGlobal* const global = skd_slice_load(printer->module->globals, index);
			skd_ir_print_name(stream, global->symbol.name, global->symbol.overload);
		} else {
			skd_stream_print(stream, SKD_IR_CONTEXTS[index].name);
		}
		return 1;
	} else if (opcode == SKD_IR_YIELD || opcode == SKD_IR_BREAK || opcode == SKD_IR_CONTINUE) {
		const SKDUint32 target = opcode == SKD_IR_YIELD
			? targets.join
			: (opcode == SKD_IR_BREAK ? targets.exit : targets.body);
		skd_ir_print_next(stream, printed);
		skd_fmt(stream, "%bb{}", target);
		return 0;
	} else if (opcode == SKD_IR_BR) {
		skd_ir_print_next(stream, printed);
		skd_fmt(stream, "%bb{}", printer->next);
		return 1;
	} else if (opcode == SKD_IR_CALL_CONST) {
		const SKDUint32 called = *skd_slice_data(operands);
		const SKDIRCallee callee = skd_slice_load(printer->function->callees, called);
		skd_ir_print_next(stream, printed);
		if (callee.template_id == SKD_IR_TEMPLATE_NONE) {
			skd_type_print(stream, callee.type);
			return 1;
		}
		const SKDIRFunction* const fn = skd_slice_load(printer->module->templates, callee.template_id);
		skd_ir_print_name(stream, fn->symbol.name, fn->symbol.overload);
		skd_type_print_generics(stream, skd_type_generics(callee.type));
		return 1;
	} else if (opcode == SKD_IR_PICK_CONST) {
		skd_ir_print_next(stream, printed);
		skd_stream_print(stream, skd_operator_row((SKDOperator)*skd_slice_data(operands))->name);
		return 1;
	} else if (skd_ir_names_type(opcode)) {
		skd_stream_print_char(stream, ' ');
		skd_type_print(stream, skd_slice_load(printer->module->named, *skd_slice_data(operands)));
		return 1;
	}
	return 0;
}

static void skd_ir_print_inst(const SKDIRPrinter* printer, const SKDIRInst* inst,
                              SKDIRTargets targets, const SKDUint32* labels)
{
	SKDStream* const stream = printer->stream;
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDIRValues operands = skd_ir_operands(inst);
	const SKDIRValue result = skd_ir_result(inst);
	const SKDUint32 results = skd_ir_result_count(printer->module, printer->function, inst);
	const SKDUint32 blocks = skd_ir_opcode_blocks(opcode);
	const SKDLength end = skd_slice_length(operands) - blocks - (opcode == SKD_IR_SHUFFLE);
	const SKDUint32 flags = skd_ir_flags(inst);
	SKDUint32 printed = 0;
	skd_stream_print_char(stream, '\t');
	if (results != 0) {
		skd_ir_print_values(stream, printer, SKD_NULLPTR, result, results);
		skd_stream_print(stream, SKD_STRING(" = "));
	}
	skd_stream_print(stream, SKD_IR_OPCODES[opcode].name);
	if (blocks != 0 && SKD_IR_OPCODES[opcode].phase != SKD_IR_PHASE_CONST
	 && flags != SKD_IR_SCOPE_SIMDGROUP)
	{
		skd_fmt(stream, ".{}", SKD_IR_SCOPES[flags]);
	}
	for (SKDLength i = skd_ir_print_lead(printer, inst, targets, &printed); i < end; i++) {
		skd_ir_print_next(stream, &printed);
		if (skd_ir_is_literal_at(inst, i)) {
			const SKDIRLiteral literal =
				skd_ir_operand_literal(printer->module, printer->function, inst, i);
			skd_stream_print_char(stream, '$');
			skd_ir_print_imm(stream, literal.type, literal.imm);
		} else {
			skd_ir_print_value(stream, printer, skd_slice_load(operands, i));
		}
	}
	for (SKDUint32 n = blocks, i = 0; i < n; i++) {
		skd_ir_print_next(stream, &printed);
		skd_fmt(stream, "%bb{}", labels[i]);
	}
	if (opcode == SKD_IR_SHUFFLE) {
		const SKDType* const type = skd_ir_value_type(printer->function, result);
		skd_ir_print_next(stream, &printed);
		skd_stream_print_char(stream, '$');
		// Two bits of the mask per lane, starting from the lowest bits for the first lane.
		for (SKDUint32 n = skd_type_lanes(type), i = 0; i < n; i++) {
			skd_stream_print_char(stream, "xyzw"[(skd_slice_load(operands, 1) >> (i * 2)) & 3]);
		}
	}
	skd_stream_print_char(stream, '\n');
}

// Count the labels of a block and the blocks it branches to. Each if or loop inside them needs one
// more label for the code after it, on top of the labels of the arms.
static SKDUint32 skd_ir_count_labels(const SKDIRFunction* fn, const SKDIRBlock* block) {
	SKDUint32 count = 0;
	for (; block; block = skd_ir_next(fn, block)) {
		count++;
		for skd_slice_each(const SKDIRSlot, elem, block->insts) {
			const SKDIRInst* const inst = elem->inst;
			const SKDUint32 arms = skd_ir_opcode_blocks(skd_ir_opcode(inst));
			for (SKDUint32 j = 0; j < arms; j++) {
				count += skd_ir_count_labels(fn, skd_ir_block(fn, inst, j));
			}
			count += arms != 0;
		}
	}
	return count;
}

// Print the label of a block with the arguments and fast-math flags. Labels after an if or loop
// continue the block before them and show its flags without the arguments.
static void skd_ir_print_header(SKDIRPrinter* printer, const SKDIRBlock* block, SKDBool entry) {
	SKDStream* const stream = printer->stream;
	const SKDUint32 fast = block->fast;
	const SKDIRValues args = printer->function->args;
	skd_fmt(stream, "%bb{}", printer->next++);
	if (entry && block == skd_ir_body(printer->function) && skd_slice_length(args) != 0) {
		skd_stream_print_char(stream, '(');
		skd_ir_print_values(stream, printer, skd_slice_data(args), 0, skd_slice_length(args));
		skd_stream_print_char(stream, ')');
	}
	for (SKDUint32 n = SKD_IR_FAST_COUNT, i = 0; i < n; i++) {
		if (!(fast >> i & 1u)) {
			continue;
		}
		const SKDString prefix = fast & ((1u << i) - 1u) ? SKD_STRING(", ") : SKD_STRING(" fast(");
		skd_fmt(stream, "{}{}", prefix, skd_ir_fast_name((SKDIRFastBit)i));
	}
	if (fast != 0) {
		skd_stream_print_char(stream, ')');
	}
	skd_stream_print(stream, SKD_STRING(":\n"));
}

static void skd_ir_print_block(SKDIRPrinter* printer, const SKDIRBlock* block,
                               SKDIRTargets targets);

static void skd_ir_print_nest(SKDIRPrinter* printer, const SKDIRBlock* block, const SKDIRInst* inst,
                              SKDIRTargets targets)
{
	const SKDIRFunction* const fn = printer->function;
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDUint32 blocks = skd_ir_opcode_blocks(opcode);
	SKDUint32 labels[2] = { 0, 0 };
	SKDUint32 label = printer->next;
	SKDIRTargets inner = targets;
	// Labels used by each arm are counted before anything is printed. Arms and the label after them
	// can then be numbered up front.
	for (SKDUint32 i = 0; i < blocks; i++) {
		labels[i] = label;
		label += skd_ir_count_labels(fn, skd_ir_block(fn, inst, i));
	}
	skd_ir_print_inst(printer, inst, targets, labels);
	if (skd_ir_is_if(opcode) || opcode == SKD_IR_LOOP_CONST) {
		inner.join = label;
	} else {
		inner.body = labels[0];
		inner.exit = label;
	}
	for (SKDUint32 i = 0; i < blocks; i++) {
		skd_ir_print_block(printer, skd_ir_block(fn, inst, i), inner);
	}
	skd_ir_print_header(printer, block, false);
}

static void skd_ir_print_block(SKDIRPrinter* printer, const SKDIRBlock* block, SKDIRTargets targets)
{
	for (; block; block = skd_ir_next(printer->function, block)) {
		skd_ir_print_header(printer, block, true);
		for skd_slice_each(const SKDIRSlot, elem, block->insts) {
			const SKDIRInst* const inst = elem->inst;
			if (skd_ir_opcode_blocks(skd_ir_opcode(inst)) != 0) {
				skd_ir_print_nest(printer, block, inst, targets);
			} else {
				skd_ir_print_inst(printer, inst, targets, SKD_NULLPTR);
			}
		}
	}
}

static void skd_ir_print_file(SKDStream* stream, SKDUint32 file) {
	if (file != SKD_IR_FILE_NONE) {
		skd_fmt(stream, " file {}", file);
	}
}

static void skd_ir_print_function(SKDStream* stream, const SKDIRModule* module,
                                  const SKDIRFunction* function, SKDString keyword)
{
	const SKDTypes params = skd_type_params(function->symbol.type);
	const SKDIRBindings outputs = function->outputs;
	const SKDUint32* const size = function->workgroup;
	const SKDIRDepth depth = skd_ir_depth(function);
	const SKDIRBlock* const body = skd_ir_body(function);
	const SKDUint32 stages = function->stages;
	skd_fmt(stream, "{} ", keyword);
	skd_ir_print_name(stream, function->symbol.name, function->symbol.overload);
	const SKDType* const type = function->instance ? function->instance : function->symbol.type;
	skd_type_print_generics(stream, skd_type_generics(type));
	skd_stream_print_char(stream, '(');
	for skd_slice_enumerate(i, params) {
		const SKDBool constant = skd_type_is_const_param_at(function->symbol.type, i);
		skd_stream_print(stream, i == 0 ? SKD_STRING("") : SKD_STRING(", "));
		if (i < skd_slice_length(function->inputs)) {
			skd_ir_print_binding(stream, skd_slice_load(function->inputs, i));
			skd_stream_print_char(stream, ' ');
		}
		skd_stream_print(stream, constant ? SKD_STRING("const ") : SKD_STRING(""));
		skd_type_print(stream, skd_slice_load(params, i));
	}
	skd_fmt(stream, ") -> {}", skd_type_result(function->symbol.type));
	for skd_slice_enumerate(i, outputs) {
		skd_stream_print(stream, i == 0 ? SKD_STRING(" [") : SKD_STRING(", "));
		skd_ir_print_binding(stream, skd_slice_load(outputs, i));
	}
	if (skd_slice_length(outputs) != 0) {
		skd_stream_print_char(stream, ']');
	}
	skd_fmt(stream, " {}", SKD_IR_LINKAGES[function->symbol.linkage]);
	if (function->method) {
		skd_stream_print(stream, SKD_STRING(" method"));
	}
	if (function->stage != SKD_IR_STAGE_NONE) {
		skd_fmt(stream, " {}", skd_ir_stage_name((SKDIRStage)function->stage));
	}
	if (function->stage == SKD_IR_STAGE_COMPUTE) {
		skd_fmt(stream, " {} {} {}", size[0], size[1], size[2]);
	}
	if (function->workgroup_limit != 0) {
		skd_fmt(stream, " workgroup_limit {}", function->workgroup_limit);
	}
	if (function->modes & SKD_IR_MODE_EARLY_DEPTH) {
		skd_stream_print(stream, SKD_STRING(" early_depth_test"));
	}
	if (depth != SKD_IR_DEPTH_ANY) {
		skd_fmt(stream, " {}", SKD_IR_DEPTHS[depth]);
	}
	if (function->inlining != SKD_IR_INLINE_AUTO) {
		skd_fmt(stream, " {}", SKD_IR_INLINES[function->inlining]);
	}
	if (function->scope != SKD_IR_SCOPE_THREAD) {
		skd_fmt(stream, " {}", SKD_IR_SCOPES[function->scope]);
	}
	for (SKDUint32 n = SKD_IR_STAGE_COUNT, i = 1; i < n; i++) {
		if (stages == SKD_IR_STAGE_ALL || !(stages >> i & 1u)) {
			continue;
		}
		const SKDString prefix = stages & ((1u << i) - 2u) ? SKD_STRING(",") : SKD_STRING(" for ");
		skd_fmt(stream, "{}{}", prefix, skd_ir_stage_name((SKDIRStage)i));
	}
	if (function->opcode != SKD_IR_NOP) {
		skd_fmt(stream, " opcode {}", (SKDUint32)function->opcode);
	}
	if (function->intrinsic != SKD_IR_INTRINSIC_NONE) {
		skd_fmt(stream, " intrinsic {}", skd_ir_intrinsic_name((SKDIRIntrinsic)function->intrinsic));
	}
	skd_ir_print_file(stream, function->symbol.file);
	skd_stream_print_char(stream, '\n');
	if (body) {
		const SKDLength constants = skd_type_sig_constants(function->symbol.type, ~(SKDLength)0);
		SKDIRPrinter printer = { stream, module, function, 0, constants };
		skd_ir_print_block(&printer, body, skd_agg(SKDIRTargets){ 0, 0, 0 });
	}
}

static void skd_ir_print_alias(SKDStream* stream, const SKDIRAlias* alias) {
	const SKDType* const type = alias->symbol.type;
	skd_fmt(stream, "type {} = ", alias->symbol.name);
	if (type->kind == SKD_TYPE_KIND_STRUCT) {
		SKDUint32 builtin = 0;
		skd_fmt(stream, "struct {} {{", type);
		for skd_slice_enumerate(i, skd_type_fields(type)) {
			const SKDTypeField* const field = skd_slice_addr(skd_type_fields(type), i);
			const SKDString comma = i ? SKD_STRING(",") : SKD_STRING("");
			skd_stream_print(stream, comma);
			if (skd_type_input(type, i, &builtin)) {
				skd_fmt(stream, " [[context({})]]", builtin);
			}
			skd_fmt(stream, " {}: {}", field->name, field->type);
		}
		skd_stream_print(stream, SKD_STRING(" }"));
	} else if (type->kind == SKD_TYPE_KIND_ENUM) {
		const SKDEnums enums = skd_type_enums(type);
		skd_fmt(stream, "enum {} : {} {{", type, skd_type_underlying(type));
		for skd_slice_enumerate(i, enums) {
			const SKDString comma = i ? SKD_STRING(",") : SKD_STRING("");
			const SKDEnumerator* const enumerator = skd_slice_addr(enums, i);
			skd_fmt(stream, "{} {} = {}", comma, enumerator->name, enumerator->value);
		}
		skd_stream_print(stream, SKD_STRING(" }"));
	} else if (type->kind == SKD_TYPE_KIND_DOMAIN) {
		const SKDTypeDomain* const d = skd_type_as_domain(type);
		const SKDType* const underlying = d->underlying;
		const SKDTypeRange* const ranges = skd_type_domain_ranges(d);
		skd_fmt(stream, "domain {} : {} {{", type, underlying);
		for (SKDLength i = 0; i < d->n_ranges; i++) {
			const SKDTypeRange range = ranges[i];
			skd_stream_print(stream, i ? SKD_STRING(", ") : SKD_STRING(" "));
			skd_ir_print_imm(stream, underlying, range.low);
			const SKDScalarType scalar = skd_type_scalar_of(underlying);
			if (skd_type_domain_compare(scalar, range.low, range.high) < 0) {
				skd_stream_print(stream, SKD_STRING("..="));
				skd_ir_print_imm(stream, underlying, range.high);
			}
		}
		skd_stream_print(stream, SKD_STRING(" }"));
	} else {
		skd_type_print(stream, type);
	}
	skd_ir_print_file(stream, alias->symbol.file);
	skd_stream_print_char(stream, '\n');
}

void skd_ir_print(SKDStream* stream, const SKDIRModule* module) {
	const SKDBool header = skd_string_length(module->name) != 0
	                    || skd_slice_length(module->imports) != 0
	                    || skd_slice_length(module->aliases) != 0
	                    || skd_slice_length(module->files) != 0;
	if (skd_string_length(module->name) != 0) {
		skd_fmt(stream, "module {}\n", module->name);
	}
	for (SKDLength n = skd_slice_length(module->files), i = 0; i < n; i++) {
		const SKDIRFile* const file = skd_slice_addr(module->files, i);
		skd_fmt(stream, "file {} ", i);
		skd_stream_print_char(skd_stream_print_quoted(stream, file->name), ' ');
		skd_stream_print_char(skd_stream_print_quoted(stream, file->path), ' ');
		for (SKDLength m = sizeof file->hash.bytes, j = 0; j < m; j++) {
			skd_stream_print_base(stream, file->hash.bytes[j], 16, 2);
		}
		skd_stream_print_char(stream, '\n');
	}
	for (SKDLength n = skd_slice_length(module->imports), i = 0; i < n; i++) {
		skd_fmt(stream, "import {}\n", skd_slice_load(module->imports, i));
	}
	for skd_slice_each(const SKDIRAlias, elem, module->aliases) {
		skd_ir_print_alias(stream, elem);
	}
	if (header && (skd_slice_length(module->globals) || skd_slice_length(module->functions))) {
		skd_stream_print_char(stream, '\n');
	}
	for (SKDLength n = skd_slice_length(module->globals), i = 0; i < n; i++) {
		const SKDIRGlobal* const global = skd_slice_load(module->globals, i);
		SKDLength offset = 0;
		skd_stream_print(stream, SKD_STRING("global "));
		skd_ir_print_name(stream, global->symbol.name, global->symbol.overload);
		skd_fmt(stream, ": {} {} ", global->symbol.type, SKD_IR_STORAGES[global->storage]);
		if (global->storage == SKD_IR_STORAGE_BOUND) {
			skd_ir_print_binding(stream, global->binding);
			skd_stream_print_char(stream, ' ');
		}
		skd_stream_print(stream, SKD_IR_LINKAGES[global->symbol.linkage]);
		skd_ir_print_file(stream, global->symbol.file);
		if (skd_slice_length(global->data) != 0) {
			skd_stream_print(stream, SKD_STRING(" ="));
			skd_ir_print_slots(stream, global->symbol.type, skd_slice_data(global->data), &offset);
		}
		skd_stream_print_char(stream, '\n');
	}
	const SKDIRFunctions lists[2] = { module->functions, module->templates };
	const SKDString kinds[2] = { SKD_STRING_INIT("fn"), SKD_STRING_INIT("template") };
	SKDBool gap = skd_slice_length(module->globals) != 0;
	for (SKDLength k = 0; k < 2; k++) {
		for (SKDLength n = skd_slice_length(lists[k]), i = 0; i < n; i++, gap = true) {
			if (gap) {
				skd_stream_print_char(stream, '\n');
			}
			skd_ir_print_function(stream, module, skd_slice_load(lists[k], i), kinds[k]);
		}
	}
}

struct SKDIREdit {
	SKDIRBlock* block;
	SKDIRSlot   slot;
	SKDLength   index;
};

static SKDBool skd_ir_edit_check(SKDIREditor* editor, SKDBool ok) {
	if (!ok) {
		editor->status = SKD_STATUS_OOM;
	}
	return editor->status == SKD_STATUS_OK;
}

void skd_ir_editor_init(SKDIREditor* editor, SKDIRModule* module, SKDContext* ctx) {
	skd_memory_fill(editor, 0, sizeof *editor);
	editor->module = module;
	editor->ctx = ctx;
	editor->none_info.type = &SKD_TYPE_VOID;
	editor->none_info.def = (SKDIRInst*)editor->none;
	editor->infos = skd_acquire_scratch_vec(ctx, SKDIRValueInfo, 64);
	editor->edits = skd_acquire_scratch_vec(ctx, SKDIREdit, 64);
	editor->status = editor->infos && editor->edits ? SKD_STATUS_OK : SKD_STATUS_OOM;
}

void skd_ir_editor_fini(SKDIREditor* editor) {
	skd_release_scratch_vec(editor->ctx, editor->edits);
	skd_release_scratch_vec(editor->ctx, editor->infos);
}

void skd_ir_edit_begin(SKDIREditor* editor, SKDIRFunction* function) {
	editor->function = function;
	editor->rewritten = false;
	editor->values = skd_slice_length(function->values);
	editor->capacity = skd_slice_length(function->blocks);
	skd_vec_clear(editor->infos);
	skd_vec_clear(editor->edits);
}

const SKDIRValueInfo* skd_ir_edit_info(const SKDIREditor* editor, SKDIRValue value) {
	// New values are numbered after the existing values of the function. They are stored in infos
	// until appended at the end.
	if (value < editor->values) {
		return skd_slice_addr(editor->function->values, value);
	} else if (value - editor->values < skd_vec_length(editor->infos)) {
		return &editor->infos[value - editor->values];
	}
	return &editor->none_info;
}

const SKDType* skd_ir_edit_type(const SKDIREditor* editor, SKDIRValue value) {
	return value == SKD_IR_VALUE_NONE ? &SKD_TYPE_POISON : skd_ir_edit_info(editor, value)->type;
}

static const SKDType* skd_ir_edit_type_of(const void* editor, SKDIRValue value) {
	return skd_ir_edit_type((const SKDIREditor*)editor, value);
}

const SKDType* skd_ir_edit_operand_type(const SKDIREditor* editor, const SKDIRInst* inst,
                                        SKDLength index)
{
	const SKDIRModule* const module = editor->module;
	const SKDIRFunction* const fn = editor->function;
	return skd_ir_position_type(module, fn, skd_ir_edit_type_of, editor, inst, index);
}

SKDIRValue skd_ir_edit_reserve(SKDIREditor* editor, SKDLength count) {
	const SKDLength added = skd_vec_length(editor->infos);
	const SKDBool fits = (SKDUint64)editor->values + added + count <= SKD_IR_VALUE_LIMIT;
	if (editor->status != SKD_STATUS_OK) {
		return SKD_IR_VALUE_NONE;
	}
	const SKDBool ok = fits && skd_vec_resize(editor->ctx, editor->infos, added + count);
	return skd_ir_edit_check(editor, ok) ? (SKDIRValue)(editor->values + added) : SKD_IR_VALUE_NONE;
}

void skd_ir_edit_define(SKDIREditor* editor, SKDIRValue value, const SKDType* type, SKDIRInst* inst)
{
	if (editor->status != SKD_STATUS_OK) {
		return;
	}
	editor->infos[value - editor->values] = skd_agg(SKDIRValueInfo){ type, inst };
}

SKDIRBlock* skd_ir_edit_block(SKDIREditor* editor, const SKDIRSlot* slots, SKDLength count,
                              SKDUint32* index)
{
	SKDContext* const ctx = editor->ctx;
	SKDIRBlocks* const blocks = &editor->function->blocks;
	const SKDAllocator* const allocator = &editor->module->arena.allocator;
	const SKDLength length = skd_slice_length(*blocks);
	const SKDBool full = length == editor->capacity;
	const SKDLength room = 2 * editor->capacity + 8;
	*index = 0;
	if (editor->status != SKD_STATUS_OK) {
		return &editor->none_block;
	}
	SKDIRBlock* const block = SKD_ALLOC(ctx, allocator, SKDIRBlock, true);
	SKDIRBlock** const buffer = full
		? SKD_ALLOC_ARRAY(ctx, allocator, SKDIRBlock*, room, false)
		: skd_slice_data(*blocks);
	if (!block || !buffer || !skd_slice_new(ctx, &block->insts, allocator, slots, count)) {
		editor->status = SKD_STATUS_OOM;
		return &editor->none_block;
	} else if (full) {
		skd_memory_copy(buffer, skd_slice_data(*blocks), sizeof(SKDIRBlock*) * length);
		editor->capacity = room;
	}
	*index = (SKDUint32)length;
	*blocks = skd_agg(SKDIRBlocks){ buffer, length + 1 };
	skd_slice_store(*blocks, length, block);
	return block;
}

SKDIRInst* skd_ir_edit_new(SKDIREditor* editor, SKDUint32 opcode, SKDUint32 flags,
                           SKDIRValue result, const SKDIROperand* operands, SKDUint32 count)
{
	const SKDAllocator* const allocator = &editor->module->arena.allocator;
	SKDIRInst* inst = SKD_NULLPTR;
	if (editor->status != SKD_STATUS_OK) {
		return (SKDIRInst*)editor->none;
	}
	const SKDBool ok =
		skd_ir_inst_new(editor->ctx, allocator, opcode, flags, result, operands, count, &inst);
	return skd_ir_edit_check(editor, ok) ? inst : (SKDIRInst*)editor->none;
}

void skd_ir_edit_build(SKDIREditor* editor, SKDIRBlock* block, SKDLength index, SKDIROpcode opcode,
                       const SKDType* const* types, SKDUint32 results, const SKDIROperand* operands,
                       SKDUint32 count, SKDIRValue* values)
{
	const SKDIRValue first = skd_ir_edit_reserve(editor, results);
	const SKDIRValue result = first * (results != 0);
	SKDIRInst* const inst = skd_ir_edit_new(editor, opcode, 0, result, operands, count);
	for (SKDLength i = 0; i < results; i++) {
		values[i] = editor->status == SKD_STATUS_OK ? first + (SKDIRValue)i : SKD_IR_VALUE_NONE;
		skd_ir_edit_define(editor, values[i], types[i], inst);
	}
	if (editor->status != SKD_STATUS_OK) {
		return;
	}
	const SKDLocation location = index < skd_slice_length(block->insts)
		? skd_slice_addr(block->insts, index)->location
		: SKD_LOCATION_NONE;
	const SKDIREdit edit = { block, { inst, location }, index };
	skd_ir_edit_check(editor, skd_vec_push(editor->ctx, editor->edits, edit));
}

SKDIRValue skd_ir_edit_insert(SKDIREditor* editor, SKDIRBlock* block, SKDLength index,
                              SKDIROpcode opcode, const SKDType* type, const SKDIROperand* operands,
                              SKDUint32 count)
{
	SKDIRValue value = SKD_IR_VALUE_NONE;
	skd_ir_edit_build(editor, block, index, opcode, &type, 1, operands, count, &value);
	return value;
}

static SKDSint32 skd_ir_edit_compare(const void* udata, const void* a, const void* b) {
	const SKDIREdit* const left = (const SKDIREdit*)a;
	const SKDIREdit* const right = (const SKDIREdit*)b;
	const SKDAddress x = (SKDAddress)left->block;
	const SKDAddress y = (SKDAddress)right->block;
	(void)udata;
	// Blocks can be in any order as long as the edits for each block are grouped together.
	return x != y ? SKD_COMPARE(x, y) : SKD_COMPARE(left->index, right->index);
}

static SKDBool skd_ir_edit_sort(SKDIREditor* editor) {
	const SKDLength count = skd_vec_length(editor->edits);
	SKDArena* const scratch = skd_acquire_scratch(editor->ctx);
	SKDIREdit* const spare = scratch
		? SKD_ALLOC_ARRAY(editor->ctx, &scratch->allocator, SKDIREdit, count, false)
		: SKD_NULLPTR;
	const SKDBool ok = skd_ir_edit_check(editor, spare);
	if (ok) {
		skd_sort(editor->edits, spare, count, sizeof *spare, skd_ir_edit_compare, SKD_NULLPTR);
	}
	skd_release_scratch(editor->ctx, scratch);
	return ok;
}

static void skd_ir_edit_hoist_allocas(SKDIREditor* editor) {
	SKDIRBlock* const body = skd_ir_body(editor->function);
	SKDIRSlot* const insts = skd_slice_data(body->insts);
	SKDBool moved = editor->rewritten;
	SKDLength n_allocas = 0;
	for skd_vec_each(const SKDIREdit, edit, editor->edits) {
		moved |= edit->block == body;
	}
	if (!moved) {
		return;
	}
	for skd_slice_each(const SKDIRSlot, elem, body->insts) {
		n_allocas += skd_ir_opcode(elem->inst) == SKD_IR_ALLOCA;
	}
	if (skd_ir_count_allocas(body) == n_allocas) {
		return;
	}
	SKDArena* const scratch = skd_acquire_scratch(editor->ctx);
	const SKDLength n_others = skd_slice_length(body->insts) - n_allocas;
	SKDIRSlot* const others = scratch
		? SKD_ALLOC_ARRAY(editor->ctx, &scratch->allocator, SKDIRSlot, n_others, false)
		: SKD_NULLPTR;
	SKDLength n_placed = 0;
	SKDLength n_moved = 0;
	if (skd_ir_edit_check(editor, others)) {
		for skd_slice_each(const SKDIRSlot, elem, body->insts) {
			if (skd_ir_opcode(elem->inst) == SKD_IR_ALLOCA) {
				insts[n_placed++] = *elem;
			} else {
				others[n_moved++] = *elem;
			}
		}
		skd_memory_copy(insts + n_placed, others, sizeof *others * n_moved);
	}
	skd_release_scratch(editor->ctx, scratch);
}

void skd_ir_edit_end(SKDIREditor* editor) {
	SKDContext* const ctx = editor->ctx;
	const SKDAllocator* const allocator = &editor->module->arena.allocator;
	const SKDLength count = skd_vec_length(editor->edits);
	SKDIRValueInfos* const values = &editor->function->values;
	SKDLength start = 0;
	if (editor->status != SKD_STATUS_OK) {
		return;
	}
	const SKDBool appended = skd_slice_append(ctx, values, allocator, editor->infos);
	if (!skd_ir_edit_check(editor, appended) || !skd_ir_edit_sort(editor)) {
		return;
	}
	for (SKDLength i = 1; i <= count; i++) {
		if (i != count && editor->edits[i].block == editor->edits[start].block) {
			continue;
		}
		const SKDIREdit* const edits = editor->edits + start;
		const SKDLength added = i - start;
		SKDIRBlock* const block = edits[0].block;
		const SKDIRInsts old = block->insts;
		const SKDLength size = skd_slice_length(old) + added;
		SKDIRInsts grown;
		SKDLength next = 0, at = 0;
		if (!skd_ir_edit_check(editor, skd_slice_new(ctx, &grown, allocator, SKD_NULLPTR, size))) {
			return;
		}
		// Edits at an index are inserted before the instruction at that index.
		for skd_slice_each(SKDIRSlot, elem, grown) {
			*elem = next < added && edits[next].index == at
				? edits[next++].slot
				: skd_slice_load(old, at++);
		}
		block->insts = grown;
		start = i;
	}
	skd_ir_edit_hoist_allocas(editor);
	editor->values = skd_slice_length(editor->function->values);
	skd_vec_clear(editor->infos);
	skd_vec_clear(editor->edits);
}
