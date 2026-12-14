#include "skd_gen.h"
#include "skd_const.h"
#include "skd_type.h"
#include "skd_math.h"

// Lowering of arithmetic builtins a target has no instruction for into arithmetic it has. Each
// target names the rewrites it needs, and a rewrite can cover only some lane widths where a target
// has the instruction at the others. Walks repeat until nothing changes, so a rewrite can emit
// builtins that other rewrites lower in turn. Rewrites of builtins HLSL has take the forms DXC
// emits.

#define SKD_LOWER_YZX    9
#define SKD_LOWER_ZXY    18
#define SKD_LOWER_ROUNDS 8
#define SKD_LOWER_ANY    (8 | 16 | 32 | 64)

typedef struct SKDLowerArith SKDLowerArith;
typedef struct SKDLowerRule  SKDLowerRule;
typedef struct SKDLowerSlot  SKDLowerSlot;
typedef struct SKDLowerPack  SKDLowerPack;
typedef struct SKDLowerNode  SKDLowerNode;

enum SKDLowerNodeKind {
	SKD_LOWER_NODE_END,
	SKD_LOWER_NODE_ARG,
	SKD_LOWER_NODE_CONSTANT,
	SKD_LOWER_NODE_SPLAT,
	SKD_LOWER_NODE_OP,
	SKD_LOWER_NODE_LANE,
	SKD_LOWER_NODE_FIRST,
	SKD_LOWER_NODE_DOT,
	SKD_LOWER_NODE_CAST,
	SKD_LOWER_NODE_TEST,
	SKD_LOWER_NODE_LANE_TEST
};

enum SKDLowerReal {
	SKD_LOWER_REAL_0,
	SKD_LOWER_REAL_1,
	SKD_LOWER_REAL_M1,
	SKD_LOWER_REAL_HALF,
	SKD_LOWER_REAL_2,
	SKD_LOWER_REAL_LOG2E,
	SKD_LOWER_REAL_LN2,
	SKD_LOWER_REAL_LOG10_2,
	SKD_LOWER_REAL_LOG2_10,
	SKD_LOWER_REAL_PI,
	SKD_LOWER_REAL_RADIAN,
	SKD_LOWER_REAL_DEGREE
};

#define SKD_LOWER_REWRITES(R) \
	R(idot) R(powi) R(classify) R(reduce) R(pattern) R(length) R(cross) R(smoothstep) \
	R(refract) R(determinant) R(inverse) R(atan2) R(sincos) R(nextafter) R(ilogb) \
	R(modf) R(frexp) R(nans) R(trinary) R(widths) R(widths64) R(bitfields) R(bitfields64) \
	R(unsigned) R(extended) R(zeros) R(findbits) R(rotate) R(saturating) R(absdiff) R(halving) \
	R(mulhi) R(pack) R(unpack) R(srgb_pack) R(srgb_unpack) R(pack8) R(unpack8) R(half) \
	R(halfbits) R(halves) R(dots) R(msad) R(operand)

enum SKDLowerRewriteKind {
	SKD_LOWER_REWRITE_NONE,
#define SKD_R(name) SKD_LOWER_REWRITE_##name,
	SKD_LOWER_REWRITES(SKD_R)
#undef SKD_R
	SKD_LOWER_REWRITE_COUNT
};

struct SKDLowerNode {
	SKDUint8  kind;
	SKDUint8  pad;
	SKDUint16 code;
};
SKD_STATIC_ASSERT(sizeof(SKDLowerNode) == 4, SKDLowerNode);

struct SKDLowerRule {
	SKDUint16 first;
	SKDUint16 last;
	SKDUint8  want;
	SKDUint8  bits;
	SKDUint8  rewrite;
};

struct SKDLowerSlot {
	SKDUint16 pattern;
	SKDUint8  rewrite;
};

struct SKDLowerArith {
	SKDLower     lower;
	SKDUint16    pattern;
	SKDLowerSlot rules[SKD_IR_OPCODE_COUNT][5];
	SKDUint64    wanted[SKD_IR_OPCODE_WORDS];
};

struct SKDLowerPack {
	SKDUint8 widths[4];
	SKDBool  sign;
};

#define SKD_LOWER_PI 3.1415926535897932

static const SKDFloat64 SKD_LOWER_REALS[] = {
	0.0, 1.0, -1.0, 0.5, 2.0,
	1.4426950408889634,   // log2(e)
	0.69314718055994531,  // ln(2)
	0.30102999566398120,  // log10(2)
	3.3219280948873623,   // log2(10)
	SKD_LOWER_PI,
	0.017453292519943295, // pi / 180
	57.295779513082321    // 180 / pi
};

static const SKDFloat64 SKD_LOWER_BYTES[4] = { 0.0, 8.0, 16.0, 24.0 };

static const SKDLowerPack SKD_LOWER_PACKS[] = {
	{ { 8, 8, 8, 8 },    true  },
	{ { 8, 8, 8, 8 },    false },
	{ { 16, 16 },        true  },
	{ { 16, 16 },        false },
	{ { 0 },             false },
	{ { 8, 8, 8, 8 },    true  },
	{ { 8, 8, 8, 8 },    false },
	{ { 16, 16 },        true  },
	{ { 16, 16 },        false },
	{ { 0 },             false },
	{ { 10, 10, 10, 2 }, false },
	{ { 10, 10, 10, 2 }, true  },
	{ { 5, 6, 5 },       false },
	{ { 0 },             false },
	{ { 10, 10, 10, 2 }, false },
	{ { 10, 10, 10, 2 }, true  },
	{ { 5, 6, 5 },       false },
	{ { 0 },             false }
};

static SKDIROperand skd_lower_arith_arg(const SKDLower* arith, SKDLength index) {
	return skd_ir_operand(arith->slot->inst, index);
}

static const SKDType* skd_lower_arith_arg_type(const SKDLower* arith, SKDLength index) {
	return skd_ir_edit_operand_type(&arith->pass.editor, arith->slot->inst, index);
}

static SKDIROpcode skd_lower_arith_opcode(const SKDLower* arith) {
	return skd_ir_opcode(arith->slot->inst);
}

static const SKDType* skd_lower_arith_lane(const SKDType* type) {
	return type->kind == SKD_TYPE_KIND_SCALAR ? type : skd_type_member(type, 0);
}

static SKDUint32 skd_lower_arith_bits(const SKDType* type) {
	return skd_type_scalar_of(type).bits;
}

static void skd_lower_arith_pair(SKDLower* arith, SKDIROpcode opcode, const SKDType* type,
                                 SKDIROperand a, SKDIROperand b, SKDIROperand* results)
{
	SKDIREditor* const editor = &arith->pass.editor;
	const SKDLowerPlace at = arith->at;
	const SKDType* const types[2] = { type, type };
	const SKDIROperand operands[2] = { a, b };
	SKDIRValue values[2];
	skd_ir_edit_build(editor, at.block, at.index, opcode, types, 2, operands, 2, values);
	results[0] = skd_ir_value(values[0]);
	results[1] = skd_ir_value(values[1]);
}

static void skd_lower_arith_choose(SKDLower* arith, SKDIROperand test, SKDIROperand yes,
                                   SKDIROperand no)
{
	const SKDIROperand operands[3] = { test, yes, no };
	skd_lower_rebuild(&arith->pass, arith->slot, SKD_IR_SELECT, operands, 3);
}

static SKDIROperand skd_lower_arith_scalar(const SKDType* lane, SKDFloat64 value) {
	const SKDUint64 imm = skd_type_is_float(lane)
		? skd_const_real(lane, value)
		: skd_const_normalize(lane, (SKDUint64)(SKDSint64)value);
	return skd_ir_literal_of(lane, imm);
}

static SKDIROperand skd_lower_arith_constant(const SKDType* type, SKDFloat64 value) {
	return skd_lower_arith_scalar(skd_lower_arith_lane(type), value);
}

static SKDIROperand skd_lower_arith_integer(const SKDType* type, SKDSint64 value) {
	const SKDType* const lane = skd_lower_arith_lane(type);
	return skd_ir_literal_of(lane, skd_const_normalize(lane, (SKDUint64)value));
}

static SKDSint64 skd_lower_arith_most(SKDUint32 bits, SKDBool sign) {
	return (SKDSint64)(~0ull >> (64 - bits + (sign ? 1 : 0)));
}

static SKDIROperand skd_lower_arith_vector(SKDLower* arith, const SKDType* type,
                                           const SKDFloat64* values)
{
	SKDIROperand lanes[4];
	if (type->kind == SKD_TYPE_KIND_SCALAR) {
		return skd_lower_arith_scalar(type, *values);
	}
	const SKDUint32 n_lanes = skd_type_lanes(type);
	const SKDType* const lane = skd_type_member(type, 0);
	for (SKDUint32 i = 0; i < n_lanes; i++) {
		lanes[i] = skd_lower_arith_scalar(lane, values[i]);
	}
	return skd_lower_emit(arith, SKD_IR_CONSTRUCT, type, lanes, n_lanes);
}

static SKDIROperand skd_lower_arith_lanes(SKDLower* arith, const SKDType* type, SKDFloat64 value,
                                          SKDUint32 unit)
{
	SKDFloat64 values[4];
	for (SKDUint32 i = 0; i < 4; i++) {
		values[i] = i == unit ? 1.0 : value;
	}
	return skd_lower_arith_vector(arith, type, values);
}

static SKDIROperand skd_lower_arith_splat_constant(SKDLower* arith, const SKDType* type,
                                                   SKDFloat64 value)
{
	return skd_lower_arith_lanes(arith, type, value, skd_type_lanes(type));
}

static SKDIROperand skd_lower_arith_splat(SKDLower* arith, const SKDType* type, SKDIROperand x) {
	const SKDIROperand lanes[4] = { x, x, x, x };
	return skd_lower_emit(arith, SKD_IR_CONSTRUCT, type, lanes, skd_type_lanes(type));
}

static const SKDType* skd_lower_arith_vector_type(SKDLower* arith, SKDUint32 lanes,
                                                  SKDScalarKind kind, SKDUint32 bits)
{
	if (lanes != 1) {
		return skd_lower_intern_vector(&arith->pass, skd_type_scalar_make(kind, bits), lanes);
	}
	return skd_type_scalar(kind, bits);
}

static const SKDType* skd_lower_arith_test(SKDLower* arith, const SKDType* type) {
	return skd_lower_arith_vector_type(arith, skd_type_lanes(type), SKD_SCALAR_KIND_BOOL, 32);
}

static const SKDType* skd_lower_arith_twin(SKDLower* arith, const SKDType* type, SKDScalarKind kind)
{
	return skd_lower_arith_vector_type(arith, skd_type_lanes(type), kind, skd_lower_arith_bits(type));
}

static const SKDType* skd_lower_arith_wide(SKDLower* arith, const SKDType* type, SKDBool sign) {
	const SKDScalarKind kind = sign ? SKD_SCALAR_KIND_SINT : SKD_SCALAR_KIND_UINT;
	return skd_lower_arith_vector_type(arith, skd_type_lanes(type), kind, 32);
}

static SKDIROperand skd_lower_arith_widen(SKDLower* arith, SKDLength index, SKDBool sign) {
	const SKDType* const type = skd_lower_arith_arg_type(arith, index);
	const SKDScalarKind kind = sign ? SKD_SCALAR_KIND_SINT : SKD_SCALAR_KIND_UINT;
	const SKDType* const wide = skd_lower_arith_wide(arith, type, sign);
	const SKDType* const same = skd_lower_arith_twin(arith, type, kind);
	SKDIROperand x = skd_lower_arith_arg(arith, index);
	if (same != type) {
		x = skd_lower_cast(arith, SKD_IR_BITCAST, same, x, type);
	}
	return skd_lower_cast(arith, SKD_IR_CONVERT, wide, x, same);
}

static SKDIROperand skd_lower_arith_as(SKDLower* arith, SKDLength index, SKDScalarKind kind,
                                       SKDBool splat)
{
	const SKDType* const from = skd_lower_arith_arg_type(arith, index);
	const SKDType* const same = skd_lower_arith_twin(arith, from, kind);
	SKDIROperand x = skd_lower_arith_arg(arith, index);
	if (same != from) {
		x = skd_lower_cast(arith, SKD_IR_BITCAST, same, x, from);
	}
	if (splat && from->kind == SKD_TYPE_KIND_SCALAR && arith->type->kind == SKD_TYPE_KIND_VECTOR) {
		x = skd_lower_arith_splat(arith, skd_lower_arith_twin(arith, arith->type, kind), x);
	}
	return x;
}

static SKDIROperand skd_lower_arith_narrow_value(SKDLower* arith, SKDIROperand wide,
                                                 const SKDType* from)
{
	const SKDType* const type = arith->type;
	const SKDType* const same = skd_lower_arith_twin(arith, type, skd_type_scalar_of(from).kind);
	SKDIROperand value = skd_lower_cast(arith, SKD_IR_CONVERT, same, wide, from);
	if (same != type) {
		value = skd_lower_cast(arith, SKD_IR_BITCAST, type, value, same);
	}
	return value;
}

static void skd_lower_arith_narrow(SKDLower* arith, SKDIROperand wide, const SKDType* from) {
	skd_ir_pass_remove(&arith->pass, arith->slot->inst,
		skd_lower_arith_narrow_value(arith, wide, from));
}

static void skd_lower_arith_sum(SKDLower* arith, SKDIROperand start, SKDIROperand vector,
                                SKDUint32 n_lanes, SKDIROpcode join)
{
	SKDIROperand sum = start;
	for (SKDUint32 i = 0; i < n_lanes; i++) {
		const SKDIROperand lane = skd_lower_extract(arith, arith->type, vector, i);
		if (i + 1 == n_lanes) {
			skd_lower_finish(arith, join, sum, lane);
			return;
		}
		sum = skd_ir_is_none(sum) ? lane : skd_lower_apply(arith, join, arith->type, sum, lane);
	}
}

// Native for: SPIR-V 1.6, GLSL and SPIR-V with an integer dot product extension
// Lowered for: GLSL, SPIR-V before 1.6, DXIL, AIR
// idot a, b -> p = imul a, b
//              p.x + p.y + p.z + p.w
static void skd_lower_arith_idot(SKDLower* arith) {
	const SKDType* const vector = skd_lower_arith_arg_type(arith, 0);
	const SKDIROperand a = skd_lower_arith_arg(arith, 0);
	const SKDIROperand b = skd_lower_arith_arg(arith, 1);
	const SKDIROperand product = skd_lower_apply(arith, SKD_IR_IMUL, vector, a, b);
	skd_lower_arith_sum(arith, SKD_IR_NONE, product, skd_type_lanes(vector), SKD_IR_IADD);
}

// Native for: GLSL, SPIR-V, AIR. Lowered for: DXIL
// any v -> v.x || v.y || v.z || v.w
// all v -> v.x && v.y && v.z && v.w
static void skd_lower_arith_operand(SKDLower* arith) {
	skd_ir_pass_remove(&arith->pass, arith->slot->inst, skd_lower_arith_arg(arith, 0));
}

static void skd_lower_arith_reduce(SKDLower* arith) {
	const SKDType* const vector = skd_lower_arith_arg_type(arith, 0);
	const SKDIROpcode join = skd_lower_arith_opcode(arith) == SKD_IR_ANY ? SKD_IR_LOR : SKD_IR_LAND;
	const SKDIROperand x = skd_lower_arith_arg(arith, 0);
	if (vector->kind != SKD_TYPE_KIND_VECTOR) {
		skd_ir_pass_remove(&arith->pass, arith->slot->inst, x);
	} else {
		skd_lower_arith_sum(arith, SKD_IR_NONE, x, skd_type_lanes(vector), join);
	}
}

// Native for: None. Lowered for: GLSL, SPIR-V, DXIL, AIR, VM
// fpowi.virt x, 5 -> t = x * x
//                    x * (t * t)
static void skd_lower_arith_powi(SKDLower* arith) {
	const SKDType* const type = arith->type;
	const SKDBool real = skd_lower_arith_opcode(arith) == SKD_IR_FPOWI_VIRT;
	const SKDIROpcode multiply = type->kind == SKD_TYPE_KIND_MATRIX
		? SKD_IR_MFMUL
		: (real ? SKD_IR_FMUL : SKD_IR_IMUL);
	SKDIROperand base = skd_lower_arith_arg(arith, 0);
	SKDIROperand result = SKD_IR_NONE;
	SKDIROperand columns[4];
	SKDUint32 exponent = skd_ir_index(arith->slot->inst, 1);
	if (exponent == 0 && type->kind != SKD_TYPE_KIND_MATRIX) {
		result = skd_lower_arith_splat_constant(arith, type, 1.0);
	} else if (exponent == 0) {
		const SKDUint32 n_columns = (SKDUint32)skd_type_length(type);
		for (SKDUint32 i = 0; i < n_columns; i++) {
			columns[i] = skd_lower_arith_lanes(arith, skd_type_member(type, 0), 0.0, i);
		}
		result = skd_lower_emit(arith, SKD_IR_CONSTRUCT, type, columns, n_columns);
	}
	for (; exponent != 0; exponent >>= 1) {
		if (exponent & 1) {
			result = skd_ir_is_none(result) ? base : skd_lower_apply(arith, multiply, type, result, base);
		}
		if (exponent > 1) {
			base = skd_lower_apply(arith, multiply, type, base, base);
		}
	}
	skd_ir_pass_remove(&arith->pass, arith->slot->inst, result);
}

// Native for: DXIL. Lowered for: GLSL, SPIR-V
// isnormal x -> abs x >= least && !isinf x
static void skd_lower_arith_classify(SKDLower* arith) {
	const SKDType* const real = skd_lower_arith_arg_type(arith, 1);
	const SKDType* const lane = skd_lower_arith_lane(real);
	const SKDIROperand x = skd_lower_arith_arg(arith, 1);
	const SKDIROperand size = skd_lower_apply(arith, SKD_IR_FABS, real, x, SKD_IR_NONE);
	const SKDUint32 bits = skd_type_scalar_of(lane).bits;
	const SKDIROperand least = skd_lower_arith_scalar(lane, skd_float_least(bits));
	const SKDIROperand first = skd_lower_compare(arith, SKD_IR_FGEQ, arith->type, real, size, least);
	const SKDIROperand operands[2] = { skd_lower_arith_arg(arith, 0), x };
	const SKDIROperand inf = skd_lower_emit(arith, SKD_IR_ISINF, arith->type, operands, 2);
	const SKDIROperand finite = skd_lower_apply(arith, SKD_IR_LNOT, arith->type, inf, SKD_IR_NONE);
	skd_lower_finish(arith, SKD_IR_LAND, first, finite);
}

// Native for: GLSL, SPIR-V, AIR. Lowered for: DXIL
// clamp x, lo, hi -> min (max x, lo), hi
// iabs x -> max x, -x
// Native for: GLSL, SPIR-V, AIR. Lowered for: DXIL
// pow x, y -> exp2 (log2 x * y)
// Native for: GLSL, SPIR-V, AIR. Lowered for: DXIL
// ldexp x, e -> x * exp2 (convert e)
// Native for: GLSL, SPIR-V, AIR. Lowered for: DXIL
// exp x -> exp2 (x * log2(e))
//
// Native for: AIR. Lowered for: GLSL, SPIR-V, DXIL
// exp10 x -> exp2 (x * log2(10))
// sinpi x -> sin (x * pi), and cospi, tanpi alike
static SKDIROperand skd_lower_arith_dot(SKDLower* arith, const SKDType* type, SKDIROperand a,
                                        SKDIROperand b)
{
	const SKDType* const lane = skd_lower_arith_lane(type);
	return skd_lower_apply(arith, type == lane ? SKD_IR_FMUL : SKD_IR_FDOT, lane, a, b);
}

// Native for: GLSL, SPIR-V. Lowered for: DXIL, AIR, VM
// length v -> sqrt (dot v, v)
static void skd_lower_arith_length(SKDLower* arith) {
	const SKDType* const type = skd_lower_arith_arg_type(arith, 0);
	const SKDIROperand x = skd_lower_arith_arg(arith, 0);
	if (type->kind == SKD_TYPE_KIND_SCALAR) {
		skd_lower_finish(arith, SKD_IR_FABS, x, SKD_IR_NONE);
	} else {
		const SKDIROperand dot = skd_lower_arith_dot(arith, type, x, x);
		skd_lower_finish(arith, SKD_IR_FSQRT, dot, SKD_IR_NONE);
	}
}

// Native for: GLSL, SPIR-V. Lowered for: DXIL, AIR, VM
// normalize v -> v * rsqrt (dot v, v)
// Native for: GLSL, SPIR-V. Lowered for: DXIL, AIR, VM
// cross a, b -> a.yzx * b.zxy - a.zxy * b.yzx
static void skd_lower_arith_cross(SKDLower* arith) {
	const SKDType* const type = arith->type;
	const SKDIROperand a = skd_lower_arith_arg(arith, 0);
	const SKDIROperand b = skd_lower_arith_arg(arith, 1);
	const SKDIROperand yzx = skd_ir_literal(SKD_LOWER_YZX);
	const SKDIROperand zxy = skd_ir_literal(SKD_LOWER_ZXY);
	const SKDIROperand ayzx = skd_lower_apply(arith, SKD_IR_SHUFFLE, type, a, yzx);
	const SKDIROperand azyz = skd_lower_apply(arith, SKD_IR_SHUFFLE, type, a, zxy);
	const SKDIROperand byzx = skd_lower_apply(arith, SKD_IR_SHUFFLE, type, b, yzx);
	const SKDIROperand bzyz = skd_lower_apply(arith, SKD_IR_SHUFFLE, type, b, zxy);
	const SKDIROperand left = skd_lower_apply(arith, SKD_IR_FMUL, type, ayzx, bzyz);
	const SKDIROperand right = skd_lower_apply(arith, SKD_IR_FMUL, type, azyz, byzx);
	skd_lower_finish(arith, SKD_IR_FSUB, left, right);
}

// Native for: GLSL, SPIR-V. Lowered for: DXIL, AIR, VM
// smoothstep a, b, x -> t = min (max ((x - a) / (b - a), 0), 1)
//                       t * t * (3 - t * 2)
static void skd_lower_arith_smoothstep(SKDLower* arith) {
	const SKDType* const type = arith->type;
	const SKDIROperand a = skd_lower_arith_arg(arith, 0);
	const SKDIROperand b = skd_lower_arith_arg(arith, 1);
	const SKDIROperand x = skd_lower_arith_arg(arith, 2);
	const SKDIROperand offset = skd_lower_apply(arith, SKD_IR_FSUB, type, x, a);
	const SKDIROperand span = skd_lower_apply(arith, SKD_IR_FSUB, type, b, a);
	const SKDIROperand ratio = skd_lower_apply(arith, SKD_IR_FDIV, type, offset, span);
	const SKDIROperand zero = skd_lower_arith_splat_constant(arith, type, 0.0);
	const SKDIROperand above = skd_lower_apply(arith, SKD_IR_FMAX, type, ratio, zero);
	const SKDIROperand one = skd_lower_arith_splat_constant(arith, type, 1.0);
	const SKDIROperand t = skd_lower_apply(arith, SKD_IR_FMIN, type, above, one);
	const SKDIROperand two = skd_lower_arith_constant(type, 2.0);
	const SKDIROperand twice = skd_lower_apply(arith, SKD_IR_FMUL, type, t, two);
	const SKDIROperand three = skd_lower_arith_splat_constant(arith, type, 3.0);
	const SKDIROperand rest = skd_lower_apply(arith, SKD_IR_FSUB, type, three, twice);
	const SKDIROperand square = skd_lower_apply(arith, SKD_IR_FMUL, type, t, t);
	skd_lower_finish(arith, SKD_IR_FMUL, square, rest);
}

// Native for: GLSL, SPIR-V. Lowered for: DXIL, AIR, VM
// reflect i, n -> i - n * ((dot n, i) * 2)
// Native for: GLSL, SPIR-V. Lowered for: DXIL, AIR, VM
// distance a, b -> length (a - b)
// Native for: GLSL, SPIR-V. Lowered for: DXIL, AIR, VM
// faceforward n, i, r -> (dot i, r) < 0 ? n : -n
// Native for: GLSL, SPIR-V. Lowered for: DXIL, AIR, VM
// refract i, n, eta -> d = dot i, n
//                      k = 1 - eta * eta * (1 - d * d)
//                      k >= 0 ? eta * i - (d * eta + sqrt k) * n : 0
static void skd_lower_arith_refract(SKDLower* arith) {
	const SKDType* const type = arith->type;
	const SKDType* const lane = skd_lower_arith_lane(type);
	const SKDType* const test = skd_lower_arith_test(arith, lane);
	const SKDIROperand i = skd_lower_arith_arg(arith, 0);
	const SKDIROperand n = skd_lower_arith_arg(arith, 1);
	const SKDIROperand eta = skd_lower_arith_arg(arith, 2);
	const SKDIROperand zero = skd_lower_arith_scalar(lane, 0.0);
	const SKDIROperand one = skd_lower_arith_scalar(lane, 1.0);
	const SKDIROperand d = skd_lower_arith_dot(arith, type, i, n);
	const SKDIROperand squared = skd_lower_apply(arith, SKD_IR_FMUL, lane, eta, eta);
	const SKDIROperand cosine = skd_lower_apply(arith, SKD_IR_FMUL, lane, d, d);
	const SKDIROperand sine = skd_lower_apply(arith, SKD_IR_FSUB, lane, one, cosine);
	const SKDIROperand bent = skd_lower_apply(arith, SKD_IR_FMUL, lane, squared, sine);
	const SKDIROperand k = skd_lower_apply(arith, SKD_IR_FSUB, lane, one, bent);
	const SKDIROperand inside = skd_lower_compare(arith, SKD_IR_FGEQ, test, lane, k, zero);
	const SKDIROperand scaled = skd_lower_apply(arith, SKD_IR_FMUL, type, i, eta);
	const SKDIROperand root = skd_lower_apply(arith, SKD_IR_FSQRT, lane, k, SKD_IR_NONE);
	const SKDIROperand along = skd_lower_apply(arith, SKD_IR_FMUL, lane, d, eta);
	const SKDIROperand sum = skd_lower_apply(arith, SKD_IR_FADD, lane, along, root);
	const SKDIROperand normal = skd_lower_apply(arith, SKD_IR_FMUL, type, n, sum);
	const SKDIROperand bend = skd_lower_apply(arith, SKD_IR_FSUB, type, scaled, normal);
	const SKDIROperand none = skd_lower_arith_splat_constant(arith, type, 0.0);
	skd_lower_arith_choose(arith, inside, bend, none);
}

static SKDUint32 skd_lower_arith_elements(SKDLower* arith, const SKDType* type, SKDIROperand m,
                                          SKDIROperand (*at)[4])
{
	const SKDType* const column = skd_type_member(type, 0);
	const SKDType* const lane = skd_lower_arith_lane(column);
	const SKDUint32 n = (SKDUint32)skd_type_length(type);
	for (SKDUint32 c = 0; c < n; c++) {
		const SKDIROperand vector = skd_lower_extract(arith, column, m, c);
		for (SKDUint32 r = 0; r < n; r++) {
			at[c][r] = skd_lower_extract(arith, lane, vector, r);
		}
	}
	return n;
}

static SKDIROperand skd_lower_arith_minor(SKDLower* arith, const SKDType* lane,
                                          SKDIROperand (*at)[4], SKDUint32 row, SKDUint32 mask,
                                          SKDIROperand* minors)
{
	SKDUint32 lanes[4];
	SKDUint32 n_lanes = 0;
	SKDIROperand det = SKD_IR_NONE;
	if (!skd_ir_is_none(minors[mask])) {
		return minors[mask];
	}
	for (SKDUint32 k = 0; k < 4; k++) {
		lanes[n_lanes] = k;
		n_lanes += mask >> k & 1;
	}
	if (n_lanes == 2) {
		const SKDIROperand* const a = at[row];
		const SKDIROperand* const b = at[row + 1];
		const SKDUint32 x = lanes[0];
		const SKDUint32 y = lanes[1];
		const SKDIROperand left = skd_lower_apply(arith, SKD_IR_FMUL, lane, b[y], a[x]);
		const SKDIROperand right = skd_lower_apply(arith, SKD_IR_FMUL, lane, b[x], a[y]);
		det = skd_lower_apply(arith, SKD_IR_FSUB, lane, left, right);
	} else {
		for (SKDUint32 t = 0; t < n_lanes; t++) {
			const SKDUint32 rest = mask & ~(1u << lanes[t]);
			const SKDIROperand minor = skd_lower_arith_minor(arith, lane, at, row + 1, rest, minors);
			const SKDIROperand element = at[row][lanes[t]];
			const SKDIROperand term = skd_lower_apply(arith, SKD_IR_FMUL, lane, minor, element);
			const SKDIROpcode join = t & 1 ? SKD_IR_FSUB : SKD_IR_FADD;
			det = t == 0 ? term : skd_lower_apply(arith, join, lane, det, term);
		}
	}
	minors[mask] = det;
	return det;
}

// Native for: GLSL, SPIR-V. Lowered for: DXIL, AIR, VM
// det m -> m[0][0] * minor 0 - m[0][1] * minor 1 + m[0][2] * minor 2 - ..., each minor the
//          same expansion of the vectors after m[0] without one lane, shared between terms
// det m at 2x2 -> m[1][1] * m[0][0] - m[1][0] * m[0][1]
static void skd_lower_arith_determinant(SKDLower* arith) {
	const SKDType* const type = skd_lower_arith_arg_type(arith, 0);
	SKDIROperand at[4][4];
	SKDIROperand minors[16];
	skd_memory_fill(minors, 0, sizeof minors);
	const SKDIROperand m = skd_lower_arith_arg(arith, 0);
	const SKDUint32 n = skd_lower_arith_elements(arith, type, m, at);
	const SKDUint32 all = (1u << n) - 1;
	const SKDIROperand det = skd_lower_arith_minor(arith, arith->type, at, 0, all, minors);
	skd_ir_pass_remove(&arith->pass, arith->slot->inst, det);
}

static SKDIROperand skd_lower_arith_det2(SKDLower* arith, const SKDType* lane, SKDIROperand a1,
                                         SKDIROperand a2, SKDIROperand b1, SKDIROperand b2)
{
	const SKDIROperand left = skd_lower_apply(arith, SKD_IR_FMUL, lane, a1, b2);
	const SKDIROperand right = skd_lower_apply(arith, SKD_IR_FMUL, lane, b1, a2);
	return skd_lower_apply(arith, SKD_IR_FSUB, lane, left, right);
}

static SKDIROperand skd_lower_arith_cofactor(SKDLower* arith, const SKDType* lane,
                                             SKDIROperand (*at)[4], SKDUint32 n, SKDUint32 c,
                                             SKDUint32 r)
{
	SKDIROperand e[3][3];
	SKDIROperand cofactor = SKD_IR_NONE;
	for (SKDUint32 v = 0, p = 0; v < n; v++) {
		if (v == r) {
			continue;
		}
		for (SKDUint32 k = 0, q = 0; k < n; k++) {
			if (k != c) {
				e[p][q++] = at[v][k];
			}
		}
		p++;
	}
	if (n == 2) {
		cofactor = e[0][0];
	} else if (n == 3) {
		cofactor = skd_lower_arith_det2(arith, lane, e[0][0], e[0][1], e[1][0], e[1][1]);
	} else {
		const SKDIROperand bc = skd_lower_arith_det2(arith, lane, e[1][1], e[1][2], e[2][1], e[2][2]);
		const SKDIROperand ac = skd_lower_arith_det2(arith, lane, e[0][1], e[0][2], e[2][1], e[2][2]);
		const SKDIROperand ab = skd_lower_arith_det2(arith, lane, e[0][1], e[0][2], e[1][1], e[1][2]);
		const SKDIROperand first = skd_lower_apply(arith, SKD_IR_FMUL, lane, e[0][0], bc);
		const SKDIROperand second = skd_lower_apply(arith, SKD_IR_FMUL, lane, e[1][0], ac);
		const SKDIROperand third = skd_lower_apply(arith, SKD_IR_FMUL, lane, e[2][0], ab);
		const SKDIROperand head = skd_lower_apply(arith, SKD_IR_FSUB, lane, first, second);
		cofactor = skd_lower_apply(arith, SKD_IR_FADD, lane, head, third);
	}
	if ((c + r) & 1) {
		cofactor = skd_lower_apply(arith, SKD_IR_FNEG, lane, cofactor, SKD_IR_NONE);
	}
	return cofactor;
}

// Native for: GLSL, SPIR-V. Lowered for: DXIL, AIR, VM, in the form SPIRV-Cross writes for HLSL
// and MSL
// inverse m -> adj[c][r] = det of m without vector r and lane c, negated when c + r is odd
//              d = adj[0][0] * m[0][0] + adj[0][1] * m[1][0] + ...
//              d != 0 ? adj * (1 / d) : m
static void skd_lower_arith_inverse(SKDLower* arith) {
	const SKDType* const type = arith->type;
	const SKDType* const column = skd_type_member(type, 0);
	const SKDType* const lane = skd_lower_arith_lane(column);
	const SKDIROperand m = skd_lower_arith_arg(arith, 0);
	SKDIROperand at[4][4];
	SKDIROperand adj[4][4];
	SKDIROperand columns[4];
	const SKDUint32 n = skd_lower_arith_elements(arith, type, m, at);
	SKDIROperand det = SKD_IR_NONE;
	for (SKDUint32 c = 0; c < n; c++) {
		for (SKDUint32 r = 0; r < n; r++) {
			adj[c][r] = skd_lower_arith_cofactor(arith, lane, at, n, c, r);
		}
	}
	for (SKDUint32 r = 0; r < n; r++) {
		const SKDIROperand cofactor = adj[0][r];
		const SKDIROperand term = skd_lower_apply(arith, SKD_IR_FMUL, lane, cofactor, at[r][0]);
		det = r == 0 ? term : skd_lower_apply(arith, SKD_IR_FADD, lane, det, term);
	}
	const SKDIROperand one = skd_lower_arith_scalar(lane, 1.0);
	const SKDIROperand scale = skd_lower_apply(arith, SKD_IR_FDIV, lane, one, det);
	for (SKDUint32 c = 0; c < n; c++) {
		const SKDIROperand vector = skd_lower_emit(arith, SKD_IR_CONSTRUCT, column, adj[c], n);
		columns[c] = skd_lower_apply(arith, SKD_IR_FMUL, column, vector, scale);
	}
	const SKDIROperand inverse = skd_lower_emit(arith, SKD_IR_CONSTRUCT, type, columns, n);
	const SKDType* const test = skd_lower_arith_test(arith, lane);
	const SKDIROperand zero = skd_lower_arith_scalar(lane, 0.0);
	const SKDIROperand invertible = skd_lower_compare(arith, SKD_IR_FNE, test, lane, det, zero);
	skd_lower_arith_choose(arith, invertible, inverse, m);
}

// Native for: GLSL, SPIR-V, AIR. Lowered for: DXIL, VM
// mix x, y, a -> x + a * (y - x)
// Native for: GLSL, SPIR-V. Lowered for: DXIL, AIR
// step edge, x -> x < edge ? 0 : 1
// Native for: SPIR-V with VK_KHR_maintenance8, DXIL, AIR. Lowered for: GLSL, other SPIR-V
// irem a, b -> a - b * (a / b)
//
// Native for: Vulkan SPIR-V, DXIL, AIR. Lowered for: GLSL, OpenGL SPIR-V, whose OpFRem has no
// precision
// frem a, b -> a - b * trunc (a / b)
// Native for: GLSL, SPIR-V. Lowered for: DXIL, AIR, VM
// radians x -> x * (pi / 180)
// degrees x -> x * (180 / pi)
// Native for: DXIL, AIR. Lowered for: GLSL, SPIR-V, VM
// saturate x -> clamp x, 0, 1
// Native for: GLSL, SPIR-V, AIR. Lowered for: DXIL
// log x -> log2 x * ln(2)
//
// Native for: AIR. Lowered for: GLSL, SPIR-V, DXIL
// log10 x -> log2 x * log10(2)
// Native for: GLSL, SPIR-V, AIR. Lowered for: DXIL
// atan2 y, x -> t = atan (y / x)
//               x < 0 ? (y >= 0 ? t + pi : t - pi) : x == 0 ? (y >= 0 ? pi / 2 : -pi / 2) : t
static void skd_lower_arith_atan2(SKDLower* arith) {
	const SKDType* const type = arith->type;
	const SKDType* const test = skd_lower_arith_test(arith, type);
	const SKDIROperand y = skd_lower_arith_arg(arith, 0);
	const SKDIROperand x = skd_lower_arith_arg(arith, 1);
	const SKDIROperand zero = skd_lower_arith_splat_constant(arith, type, 0.0);
	const SKDIROperand pi = skd_lower_arith_constant(type, SKD_LOWER_PI);
	const SKDIROperand minus_pi = skd_lower_arith_constant(type, -SKD_LOWER_PI);
	const SKDIROperand ratio = skd_lower_apply(arith, SKD_IR_FDIV, type, y, x);
	const SKDIROperand angle = skd_lower_apply(arith, SKD_IR_FATAN, type, ratio, SKD_IR_NONE);
	const SKDIROperand above = skd_lower_apply(arith, SKD_IR_FADD, type, angle, pi);
	const SKDIROperand below = skd_lower_apply(arith, SKD_IR_FADD, type, angle, minus_pi);
	const SKDIROperand left = skd_lower_compare(arith, SKD_IR_FLT, test, type, x, zero);
	const SKDIROperand axis = skd_lower_compare(arith, SKD_IR_FEQ, test, type, x, zero);
	const SKDIROperand upper = skd_lower_compare(arith, SKD_IR_FGEQ, test, type, y, zero);
	const SKDIROperand lower = skd_lower_compare(arith, SKD_IR_FLT, test, type, y, zero);
	const SKDIROperand down = skd_lower_arith_splat_constant(arith, type, -SKD_LOWER_PI / 2.0);
	const SKDIROperand up = skd_lower_arith_splat_constant(arith, type, SKD_LOWER_PI / 2.0);
	const SKDIROperand sides[4] = { upper, lower, lower, upper };
	const SKDIROperand halves[4] = { left, left, axis, axis };
	const SKDIROperand values[4] = { above, below, down, up };
	SKDIROperand result = angle;
	for (SKDUint32 i = 0; i < 4; i++) {
		const SKDIROperand both = skd_lower_apply(arith, SKD_IR_LAND, test, sides[i], halves[i]);
		const SKDIROperand choice[3] = { both, values[i], result };
		if (i == 3) {
			skd_lower_rebuild(&arith->pass, arith->slot, SKD_IR_SELECT, choice, 3);
			return;
		}
		result = skd_lower_emit(arith, SKD_IR_SELECT, type, choice, 3);
	}
}

// Native for: AIR. Lowered for: GLSL, SPIR-V, DXIL, VM
// s, c = sincos x -> s = sin x
//                    c = cos x
static void skd_lower_arith_sincos(SKDLower* arith) {
	SKDIRInst* const inst = arith->slot->inst;
	const SKDIROperand x = skd_lower_arith_arg(arith, 0);
	const SKDType* const type = arith->type;
	const SKDIROperand sine = skd_lower_apply(arith, SKD_IR_FSIN, type, x, SKD_IR_NONE);
	const SKDIROperand cosine = skd_lower_apply(arith, SKD_IR_FCOS, type, x, SKD_IR_NONE);
	skd_ir_pass_replace(&arith->pass, skd_ir_result(inst) + 1, cosine);
	skd_ir_pass_remove(&arith->pass, inst, sine);
}

// Native for: GLSL, SPIR-V. Lowered for: DXIL, AIR, VM, in the form Metal emits, since DXC's
// x - trunc x loses the sign of x for negative whole numbers and gives NaN for infinities
// f, w = modf x -> w = trunc x
//                  f = bits (isinf x ? 0 : abs (x - w)) | (bits x & sign)
static void skd_lower_arith_modf(SKDLower* arith) {
	SKDIRInst* const inst = arith->slot->inst;
	const SKDType* const type = arith->type;
	const SKDType* const test = skd_lower_arith_test(arith, type);
	const SKDType* const word = skd_lower_arith_twin(arith, type, SKD_SCALAR_KIND_UINT);
	const SKDFloat64 high = skd_f64_pow2(skd_lower_arith_bits(type) - 1);
	const SKDIROperand sign = skd_lower_arith_constant(word, high);
	const SKDIROperand magnitude = skd_lower_arith_constant(word, high - 1.0);
	const SKDIROperand x = skd_lower_arith_arg(arith, 0);
	const SKDIROperand truncated = skd_lower_apply(arith, SKD_IR_FTRUNC, type, x, SKD_IR_NONE);
	const SKDIROperand rest = skd_lower_apply(arith, SKD_IR_FSUB, type, x, truncated);
	const SKDIROperand bits = skd_lower_cast(arith, SKD_IR_BITCAST, word, x, type);
	const SKDIROperand raw = skd_lower_cast(arith, SKD_IR_BITCAST, word, rest, type);
	const SKDIROperand size = skd_lower_apply(arith, SKD_IR_BAND, word, raw, magnitude);
	const SKDIROperand inf = skd_lower_cast(arith, SKD_IR_ISINF, test, x, type);
	const SKDIROperand none = skd_lower_arith_splat_constant(arith, word, 0.0);
	const SKDIROperand finite = skd_lower_select(arith, word, inf, none, size);
	const SKDIROperand side = skd_lower_apply(arith, SKD_IR_BAND, word, bits, sign);
	const SKDIROperand signed_bits = skd_lower_apply(arith, SKD_IR_BOR, word, finite, side);
	const SKDIROperand fraction = skd_lower_cast(arith, SKD_IR_BITCAST, type, signed_bits, word);
	skd_ir_pass_replace(&arith->pass, skd_ir_result(inst) + 1, truncated);
	skd_ir_pass_remove(&arith->pass, inst, fraction);
}

// Native for: GLSL, SPIR-V. Lowered for: DXIL, AIR, VM, without DXC's form, which drops the sign
// m, e = frexp x -> e = isnan x || isinf x || x == 0 ? 0 : ilogb x + 1
//                   m = ldexp x, -e
static void skd_lower_arith_frexp(SKDLower* arith) {
	SKDIRInst* const inst = arith->slot->inst;
	const SKDType* const type = arith->type;
	const SKDType* const test = skd_lower_arith_test(arith, type);
	const SKDType* const ints = skd_ir_value_type(arith->pass.function, skd_ir_result(inst) + 1);
	const SKDIROperand x = skd_lower_arith_arg(arith, 0);
	const SKDIROperand nan = skd_lower_cast(arith, SKD_IR_ISNAN, test, x, type);
	const SKDIROperand inf = skd_lower_cast(arith, SKD_IR_ISINF, test, x, type);
	const SKDIROperand nil = skd_lower_arith_constant(type, 0.0);
	const SKDIROperand zero = skd_lower_compare(arith, SKD_IR_FEQ, test, type, x, nil);
	const SKDIROperand nonfinite = skd_lower_apply(arith, SKD_IR_LOR, test, nan, inf);
	const SKDIROperand special = skd_lower_apply(arith, SKD_IR_LOR, test, nonfinite, zero);
	const SKDIROperand logb = skd_lower_cast(arith, SKD_IR_FILOGB, ints, x, type);
	const SKDIROperand one = skd_lower_arith_constant(ints, 1.0);
	const SKDIROperand above = skd_lower_apply(arith, SKD_IR_IADD, ints, logb, one);
	const SKDIROperand none = skd_lower_arith_splat_constant(arith, ints, 0.0);
	const SKDIROperand e = skd_lower_select(arith, ints, special, none, above);
	const SKDIROperand down = skd_lower_apply(arith, SKD_IR_INEG, ints, e, SKD_IR_NONE);
	const SKDIROperand mantissa = skd_lower_apply(arith, SKD_IR_FLDEXP, type, x, down);
	skd_ir_pass_replace(&arith->pass, skd_ir_result(inst) + 1, e);
	skd_ir_pass_remove(&arith->pass, inst, mantissa);
}

// Native for: AIR. Lowered for: GLSL, SPIR-V, DXIL, VM
// ilogb x -> f = exponent field of x
//            z = leading zeros of the fraction field of x
//            e = f == 0 ? -bias - z : f - bias
//            isnan x || x == 0 ? least : isinf x ? greatest : e
static void skd_lower_arith_ilogb(SKDLower* arith) {
	const SKDType* const type = arith->type;
	const SKDType* const real = skd_lower_arith_arg_type(arith, 1);
	const SKDType* const test = skd_lower_arith_test(arith, real);
	const SKDType* const word = skd_lower_arith_twin(arith, real, SKD_SCALAR_KIND_UINT);
	const SKDType* const wide = skd_lower_arith_wide(arith, real, false);
	const SKDIROperand x = skd_lower_arith_arg(arith, 1);
	SKDIROperand bits = skd_lower_cast(arith, SKD_IR_BITCAST, word, x, real);
	SKDFloat64 mantissa = SKD_F32_MANTISSA;
	SKDFloat64 bias = SKD_F32_BIAS;
	SKDFloat64 most = SKD_F32_UEXP_MAX;
	if (skd_lower_arith_bits(real) == 16) {
		bits = skd_lower_cast(arith, SKD_IR_CONVERT, wide, bits, word);
		mantissa = SKD_F16_MANTISSA;
		bias = SKD_F16_BIAS;
		most = SKD_F16_UEXP_MAX;
	}
	const SKDIROperand by = skd_lower_arith_constant(wide, mantissa);
	const SKDIROperand shifted = skd_lower_apply(arith, SKD_IR_USHR, wide, bits, by);
	const SKDIROperand mask = skd_lower_arith_constant(wide, most);
	const SKDIROperand field = skd_lower_apply(arith, SKD_IR_BAND, wide, shifted, mask);
	const SKDIROperand low = skd_lower_arith_constant(wide, skd_f64_pow2((SKDSint32)mantissa) - 1.0);
	const SKDIROperand fraction = skd_lower_apply(arith, SKD_IR_BAND, wide, bits, low);
	const SKDIROperand stored = skd_lower_cast(arith, SKD_IR_BITCAST, type, field, wide);
	const SKDIROperand offset = skd_lower_arith_constant(type, bias);
	const SKDIROperand normal = skd_lower_apply(arith, SKD_IR_ISUB, type, stored, offset);
	const SKDIROperand clz = skd_lower_apply(arith, SKD_IR_ICLZ, wide, fraction, SKD_IR_NONE);
	const SKDIROperand zeros = skd_lower_cast(arith, SKD_IR_BITCAST, type, clz, wide);
	const SKDIROperand base = skd_lower_arith_constant(type, 32.0 - mantissa - bias);
	const SKDIROperand subnormal = skd_lower_apply(arith, SKD_IR_ISUB, type, base, zeros);
	const SKDIROperand empty = skd_lower_arith_constant(wide, 0.0);
	const SKDIROperand tiny = skd_lower_compare(arith, SKD_IR_IEQ, test, wide, field, empty);
	const SKDIROperand exponent = skd_lower_select(arith, type, tiny, subnormal, normal);
	const SKDIROperand nan = skd_lower_cast(arith, SKD_IR_ISNAN, test, x, real);
	const SKDIROperand zero = skd_lower_arith_constant(real, 0.0);
	const SKDIROperand nil = skd_lower_compare(arith, SKD_IR_FEQ, test, real, x, zero);
	const SKDIROperand none = skd_lower_apply(arith, SKD_IR_LOR, test, nan, nil);
	const SKDIROperand inf = skd_lower_cast(arith, SKD_IR_ISINF, test, x, real);
	const SKDIROperand huge = skd_lower_arith_constant(type, 2147483647.0);
	const SKDIROperand endless = skd_lower_select(arith, type, inf, huge, exponent);
	skd_lower_arith_choose(arith, none, skd_lower_arith_constant(type, -2147483648.0), endless);
}

// Native for: AIR from Metal 3.1. Lowered for: GLSL, SPIR-V, DXIL, AIR before Metal 3.1, VM
// nextafter x, y -> b = x == 0 ? (bits y & sign) | 1 : bits x + ((x < y) == (x > 0) ? 1 : -1)
//                   x == y ? y : isnan x || isnan y ? x + y : float b
static void skd_lower_arith_nextafter(SKDLower* arith) {
	const SKDType* const real = arith->type;
	const SKDType* const test = skd_lower_arith_test(arith, real);
	const SKDType* const word = skd_lower_arith_twin(arith, real, SKD_SCALAR_KIND_UINT);
	const SKDIROperand x = skd_lower_arith_arg(arith, 0);
	const SKDIROperand y = skd_lower_arith_arg(arith, 1);
	const SKDIROperand zero = skd_lower_arith_constant(real, 0.0);
	const SKDIROperand one = skd_lower_arith_constant(word, 1.0);
	const SKDFloat64 high = skd_f64_pow2(skd_lower_arith_bits(real) - 1);
	const SKDIROperand sign = skd_lower_arith_constant(word, high);
	const SKDIROperand bits = skd_lower_cast(arith, SKD_IR_BITCAST, word, x, real);
	const SKDIROperand less = skd_lower_compare(arith, SKD_IR_FLT, test, real, x, y);
	const SKDIROperand positive = skd_lower_compare(arith, SKD_IR_FGT, test, real, x, zero);
	const SKDIROperand toward = skd_lower_compare(arith, SKD_IR_BEQ, test, test, less, positive);
	const SKDIROperand up = skd_lower_apply(arith, SKD_IR_IADD, word, bits, one);
	const SKDIROperand down = skd_lower_apply(arith, SKD_IR_ISUB, word, bits, one);
	const SKDIROperand stepped = skd_lower_select(arith, word, toward, up, down);
	const SKDIROperand raw = skd_lower_cast(arith, SKD_IR_BITCAST, word, y, real);
	const SKDIROperand side = skd_lower_apply(arith, SKD_IR_BAND, word, raw, sign);
	const SKDIROperand least = skd_lower_apply(arith, SKD_IR_BOR, word, side, one);
	const SKDIROperand nil = skd_lower_compare(arith, SKD_IR_FEQ, test, real, x, zero);
	const SKDIROperand b = skd_lower_select(arith, word, nil, least, stepped);
	const SKDIROperand moved = skd_lower_cast(arith, SKD_IR_BITCAST, real, b, word);
	const SKDIROperand left = skd_lower_cast(arith, SKD_IR_ISNAN, test, x, real);
	const SKDIROperand right = skd_lower_cast(arith, SKD_IR_ISNAN, test, y, real);
	const SKDIROperand nan = skd_lower_apply(arith, SKD_IR_LOR, test, left, right);
	const SKDIROperand sum = skd_lower_apply(arith, SKD_IR_FADD, real, x, y);
	const SKDIROperand other = skd_lower_select(arith, real, nan, sum, moved);
	skd_lower_arith_choose(arith, skd_lower_compare(arith, SKD_IR_FEQ, test, real, x, y), y, other);
}

// Native for: AIR, GLSL and SPIR-V with AMD_shader_trinary_minmax
// Lowered for: GLSL, SPIR-V, DXIL, VM, and GLSL with the extension below 32 bits
// min3 a, b, c -> min (min a, b), c
// max3 a, b, c -> max (max a, b), c
// med3 a, b, c -> max (min a, b), (min (max a, b), c)
static void skd_lower_arith_trinary(SKDLower* arith) {
	static const SKDIROpcode LEAST[3] = { SKD_IR_IMIN, SKD_IR_UMIN, SKD_IR_FMIN };
	static const SKDIROpcode MOST[3] = { SKD_IR_IMAX, SKD_IR_UMAX, SKD_IR_FMAX };
	const SKDUint32 index = skd_lower_arith_opcode(arith) - SKD_IR_IMIN3;
	const SKDIROpcode least = LEAST[index % 3];
	const SKDIROpcode most = MOST[index % 3];
	const SKDIROperand a = skd_lower_arith_arg(arith, 0);
	const SKDIROperand b = skd_lower_arith_arg(arith, 1);
	const SKDIROperand c = skd_lower_arith_arg(arith, 2);
	if (index / 3 < 2) {
		const SKDIROpcode join = index / 3 == 0 ? least : most;
		skd_lower_finish(arith, join, skd_lower_apply(arith, join, arith->type, a, b), c);
	} else {
		const SKDIROperand low = skd_lower_apply(arith, least, arith->type, a, b);
		const SKDIROperand high = skd_lower_apply(arith, most, arith->type, a, b);
		const SKDIROperand mid = skd_lower_apply(arith, least, arith->type, high, c);
		skd_lower_finish(arith, most, low, mid);
	}
}

// Native for: AIR, and SPIR-V with AMD_shader_trinary_minmax in nonans blocks
// Lowered for: GLSL, SPIR-V, VM outside nonans blocks, where the extension leaves NaN undefined
// fmin3 a, b, c -> min (min a, b), c, and fmax3, fmed3 as above
static void skd_lower_arith_nans(SKDLower* arith) {
	if (skd_ir_fast_imply(arith->at.block->fast) & SKD_IR_FAST_NONANS) {
		return;
	}
	skd_lower_arith_trinary(arith);
}

// Native for: AIR, GLSL and SPIR-V with INTEL_shader_integer_functions2 at 32 bits
// Lowered for: GLSL, SPIR-V
// iclz x -> 31 - umsb x, or x < 0 ? 0 : 31 - imsb x when signed, and 63 at 64 bits
//
// Native for: AIR, GLSL and SPIR-V with INTEL_shader_integer_functions2 at 32 bits
// Lowered for: GLSL, SPIR-V, DXIL
// ictz x -> x == 0 ? 32 : ilsb x, and 64 at 64 bits
static void skd_lower_arith_zeros(SKDLower* arith) {
	const SKDType* const type = arith->type;
	const SKDType* const test = skd_lower_arith_test(arith, type);
	const SKDUint32 bits = skd_lower_arith_bits(type);
	const SKDBool sign = skd_type_is_signed(type);
	const SKDIROperand x = skd_lower_arith_arg(arith, 0);
	const SKDIROperand zero = skd_lower_arith_constant(type, 0.0);
	const SKDIROperand top = skd_lower_arith_constant(type, bits - 1);
	if (skd_lower_arith_opcode(arith) == SKD_IR_ICTZ) {
		const SKDIROperand cond = skd_lower_compare(arith, SKD_IR_IEQ, test, type, x, zero);
		const SKDIROperand width = skd_lower_arith_constant(type, bits);
		const SKDIROperand lsb = skd_lower_apply(arith, SKD_IR_ILSB, type, x, SKD_IR_NONE);
		skd_lower_arith_choose(arith, cond, width, lsb);
	} else if (!sign) {
		const SKDIROperand msb = skd_lower_apply(arith, SKD_IR_UMSB, type, x, SKD_IR_NONE);
		skd_lower_finish(arith, SKD_IR_ISUB, top, msb);
	} else {
		const SKDIROperand cond = skd_lower_compare(arith, SKD_IR_ILT, test, type, x, zero);
		const SKDIROperand msb = skd_lower_apply(arith, SKD_IR_IMSB, type, x, SKD_IR_NONE);
		const SKDIROperand count = skd_lower_apply(arith, SKD_IR_ISUB, type, top, msb);
		skd_lower_arith_choose(arith, cond, zero, count);
	}
}

// Native for: AIR. Lowered for: DXIL
// clz x -> ctz (brev x)
// Native for: GLSL, SPIR-V, DXIL. Lowered for: AIR
// ilsb x -> x == 0 ? -1 : ctz x
//
// Native for: GLSL, SPIR-V. Lowered for: DXIL, AIR
// umsb x -> 31 - clz x
// imsb x -> 31 - clz (x ^ (x >> 31))
static void skd_lower_arith_findbits(SKDLower* arith) {
	const SKDType* const type = arith->type;
	const SKDIROpcode opcode = skd_lower_arith_opcode(arith);
	const SKDIROperand x = skd_lower_arith_arg(arith, 0);
	const SKDIROperand top = skd_lower_arith_constant(type, skd_lower_arith_bits(type) - 1);
	if (opcode == SKD_IR_ILSB) {
		const SKDType* const test = skd_lower_arith_test(arith, type);
		const SKDIROperand zero = skd_lower_arith_constant(type, 0.0);
		const SKDIROperand cond = skd_lower_compare(arith, SKD_IR_IEQ, test, type, x, zero);
		const SKDIROperand none = skd_lower_arith_constant(type, -1.0);
		const SKDIROperand ctz = skd_lower_apply(arith, SKD_IR_ICTZ, type, x, SKD_IR_NONE);
		skd_lower_arith_choose(arith, cond, none, ctz);
	} else {
		SKDIROperand flipped = x;
		if (opcode == SKD_IR_IMSB) {
			const SKDIROperand shifted = skd_lower_apply(arith, SKD_IR_ISHR, type, x, top);
			flipped = skd_lower_apply(arith, SKD_IR_BXOR, type, x, shifted);
		}
		const SKDIROperand clz = skd_lower_apply(arith, SKD_IR_ICLZ, type, flipped, SKD_IR_NONE);
		skd_lower_finish(arith, SKD_IR_ISUB, top, clz);
	}
}

// Native for: AIR. Lowered for: GLSL, SPIR-V, DXIL
// rotate x, n -> (x << (n & 31)) | (x >>> (-n & 31)), on unsigned bits
static void skd_lower_arith_rotate(SKDLower* arith) {
	const SKDType* const type = arith->type;
	const SKDType* const word = skd_lower_arith_twin(arith, type, SKD_SCALAR_KIND_UINT);
	const SKDBool sign = skd_type_is_signed(type);
	const SKDIROperand mask = skd_lower_arith_constant(word, skd_lower_arith_bits(type) - 1);
	SKDIROperand x = skd_lower_arith_arg(arith, 0);
	SKDIROperand by = skd_lower_arith_arg(arith, 1);
	if (sign) {
		x = skd_lower_cast(arith, SKD_IR_BITCAST, word, x, type);
		by = skd_lower_cast(arith, SKD_IR_BITCAST, word, by, type);
	}
	const SKDIROperand forth = skd_lower_apply(arith, SKD_IR_BAND, word, by, mask);
	const SKDIROperand left = skd_lower_apply(arith, SKD_IR_ISHL, word, x, forth);
	const SKDIROperand neg = skd_lower_apply(arith, SKD_IR_INEG, word, by, SKD_IR_NONE);
	const SKDIROperand back = skd_lower_apply(arith, SKD_IR_BAND, word, neg, mask);
	const SKDIROperand right = skd_lower_apply(arith, SKD_IR_USHR, word, x, back);
	if (!sign) {
		skd_lower_finish(arith, SKD_IR_BOR, left, right);
	} else {
		SKDUint32 type_id = 0;
		skd_ir_name_type(arith->pass.module, arith->pass.ctx, word, &type_id);
		const SKDIROperand bits = skd_lower_apply(arith, SKD_IR_BOR, word, left, right);
		skd_lower_finish(arith, SKD_IR_BITCAST, skd_ir_literal(type_id), bits);
	}
}

// Native for: AIR, GLSL and SPIR-V with INTEL_shader_integer_functions2
// Lowered for: GLSL, SPIR-V, DXIL, and GLSL with the extension at 8 bits
// uaddsat a, b    -> s = a + b
//                    s < a ? max : s
// usubsat a, b    -> a < b ? 0 : a - b
// iaddsat a, b    -> s = a + b
//                    ((a ^ s) & (b ^ s)) < 0 ? (a >> 31) ^ max : s
// isubsat a, b    -> d = a - b
//                    ((a ^ b) & (a ^ d)) < 0 ? (a >> 31) ^ max : d
//
// Native for: AIR. Lowered for: GLSL, SPIR-V, DXIL, VM
// umadsat a, b, c -> lo, hi = umule a, b
//                    s, carry = iaddc lo, c
//                    (hi | carry) != 0 ? max : s
// imadsat a, b, c -> lo, hi = imule a, b
//                    s, carry = iaddc lo, c
//                    t = hi + (c >> 31) + carry
//                    t == s >> 31 ? s : (t >> 31) ^ max
// madsat below 32 -> narrow (clamp (widen a * widen b + widen c), min, max)
static void skd_lower_arith_saturating(SKDLower* arith) {
	const SKDType* const type = arith->type;
	const SKDType* const test = skd_lower_arith_test(arith, type);
	const SKDIROpcode opcode = skd_lower_arith_opcode(arith);
	const SKDUint32 bits = skd_lower_arith_bits(type);
	const SKDIROperand a = skd_lower_arith_arg(arith, 0);
	const SKDIROperand b = skd_lower_arith_arg(arith, 1);
	const SKDIROperand zero = skd_lower_arith_constant(type, 0.0);
	const SKDIROperand top = skd_lower_arith_constant(type, bits - 1);
	const SKDIROperand most =
		skd_lower_arith_integer(type, skd_lower_arith_most(bits, skd_type_is_signed(type)));
	SKDIROperand halves[2];
	SKDIROperand sum[2];
	if (opcode == SKD_IR_UADDSAT) {
		const SKDIROperand s = skd_lower_apply(arith, SKD_IR_IADD, type, a, b);
		skd_lower_arith_choose(arith, skd_lower_compare(arith, SKD_IR_ULT, test, type, s, a), most, s);
	} else if (opcode == SKD_IR_USUBSAT) {
		const SKDIROperand cond = skd_lower_compare(arith, SKD_IR_ULT, test, type, a, b);
		const SKDIROperand s = skd_lower_apply(arith, SKD_IR_ISUB, type, a, b);
		skd_lower_arith_choose(arith, cond, zero, s);
	} else if (opcode == SKD_IR_IADDSAT || opcode == SKD_IR_ISUBSAT) {
		SKDIROperand s = SKD_IR_NONE;
		SKDIROperand left = SKD_IR_NONE;
		SKDIROperand right = SKD_IR_NONE;
		if (opcode == SKD_IR_IADDSAT) {
			s = skd_lower_apply(arith, SKD_IR_IADD, type, a, b);
			left = skd_lower_apply(arith, SKD_IR_BXOR, type, b, s);
			right = skd_lower_apply(arith, SKD_IR_BXOR, type, a, s);
		} else {
			s = skd_lower_apply(arith, SKD_IR_ISUB, type, a, b);
			left = skd_lower_apply(arith, SKD_IR_BXOR, type, a, s);
			right = skd_lower_apply(arith, SKD_IR_BXOR, type, b, a);
		}
		const SKDIROperand over = skd_lower_apply(arith, SKD_IR_BAND, type, left, right);
		const SKDIROperand fill = skd_lower_apply(arith, SKD_IR_ISHR, type, a, top);
		const SKDIROperand limit = skd_lower_apply(arith, SKD_IR_BXOR, type, fill, most);
		const SKDIROperand cond = skd_lower_compare(arith, SKD_IR_ILT, test, type, over, zero);
		skd_lower_arith_choose(arith, cond, limit, s);
	} else if (bits < 32) {
		const SKDBool sign = opcode == SKD_IR_IMADSAT;
		const SKDType* const wide = skd_lower_arith_wide(arith, type, sign);
		const SKDIROperand x = skd_lower_arith_widen(arith, 0, sign);
		const SKDIROperand y = skd_lower_arith_widen(arith, 1, sign);
		const SKDIROperand product = skd_lower_apply(arith, SKD_IR_IMUL, wide, x, y);
		const SKDIROperand z = skd_lower_arith_widen(arith, 2, sign);
		const SKDIROperand s = skd_lower_apply(arith, SKD_IR_IADD, wide, product, z);
		if (sign) {
			const SKDSint64 high = skd_lower_arith_most(bits, true);
			const SKDIROperand cap = skd_lower_arith_integer(wide, high);
			const SKDIROperand capped = skd_lower_apply(arith, SKD_IR_IMIN, wide, s, cap);
			const SKDIROperand low = skd_lower_arith_integer(wide, -high - 1);
			const SKDIROperand floor = skd_lower_apply(arith, SKD_IR_IMAX, wide, capped, low);
			skd_lower_arith_narrow(arith, floor, wide);
		} else {
			const SKDIROperand cap = skd_lower_arith_integer(wide, skd_lower_arith_most(bits, false));
			const SKDIROperand capped = skd_lower_apply(arith, SKD_IR_UMIN, wide, s, cap);
			skd_lower_arith_narrow(arith, capped, wide);
		}
	} else if (opcode == SKD_IR_UMADSAT) {
		skd_lower_arith_pair(arith, SKD_IR_UMULE, type, a, b, halves);
		skd_lower_arith_pair(arith, SKD_IR_IADDC, type, halves[0], skd_lower_arith_arg(arith, 2), sum);
		const SKDIROperand over = skd_lower_apply(arith, SKD_IR_BOR, type, halves[1], sum[1]);
		const SKDIROperand cond = skd_lower_compare(arith, SKD_IR_INE, test, type, over, zero);
		skd_lower_arith_choose(arith, cond, most, sum[0]);
	} else {
		const SKDIROperand c = skd_lower_arith_arg(arith, 2);
		skd_lower_arith_pair(arith, SKD_IR_IMULE, type, a, b, halves);
		skd_lower_arith_pair(arith, SKD_IR_IADDC, type, halves[0], c, sum);
		const SKDIROperand shifted = skd_lower_apply(arith, SKD_IR_ISHR, type, c, top);
		const SKDIROperand partial = skd_lower_apply(arith, SKD_IR_IADD, type, halves[1], shifted);
		const SKDIROperand t = skd_lower_apply(arith, SKD_IR_IADD, type, partial, sum[1]);
		const SKDIROperand sign = skd_lower_apply(arith, SKD_IR_ISHR, type, sum[0], top);
		const SKDIROperand fits = skd_lower_compare(arith, SKD_IR_IEQ, test, type, t, sign);
		const SKDIROperand fill = skd_lower_apply(arith, SKD_IR_ISHR, type, t, top);
		const SKDIROperand limit = skd_lower_apply(arith, SKD_IR_BXOR, type, fill, most);
		skd_lower_arith_choose(arith, fits, sum[0], limit);
	}
}

// Native for: AIR, GLSL and SPIR-V with INTEL_shader_integer_functions2
// Lowered for: GLSL, SPIR-V, DXIL, and GLSL with the extension at 8 bits
// absdiff a, b -> max a, b - min a, b
static void skd_lower_arith_absdiff(SKDLower* arith) {
	const SKDType* const type = skd_lower_arith_arg_type(arith, 0);
	const SKDIROperand a = skd_lower_arith_arg(arith, 0);
	const SKDIROperand b = skd_lower_arith_arg(arith, 1);
	if (skd_lower_arith_opcode(arith) == SKD_IR_UABSDIFF) {
		const SKDIROperand high = skd_lower_apply(arith, SKD_IR_UMAX, type, a, b);
		const SKDIROperand low = skd_lower_apply(arith, SKD_IR_UMIN, type, a, b);
		skd_lower_finish(arith, SKD_IR_ISUB, high, low);
		return;
	}
	const SKDIROperand high = skd_lower_apply(arith, SKD_IR_IMAX, type, a, b);
	const SKDIROperand low = skd_lower_apply(arith, SKD_IR_IMIN, type, a, b);
	const SKDIROperand upper = skd_lower_cast(arith, SKD_IR_BITCAST, arith->type, high, type);
	const SKDIROperand lower = skd_lower_cast(arith, SKD_IR_BITCAST, arith->type, low, type);
	skd_lower_finish(arith, SKD_IR_ISUB, upper, lower);
}

// Native for: AIR, GLSL and SPIR-V with INTEL_shader_integer_functions2
// Lowered for: GLSL, SPIR-V, DXIL, and GLSL with the extension at 8 bits
// hadd a, b  -> (a & b) + ((a ^ b) >> 1)
// rhadd a, b -> (a | b) - ((a ^ b) >> 1)
static void skd_lower_arith_halving(SKDLower* arith) {
	const SKDType* const type = arith->type;
	const SKDIROpcode opcode = skd_lower_arith_opcode(arith);
	const SKDIROperand a = skd_lower_arith_arg(arith, 0);
	const SKDIROperand b = skd_lower_arith_arg(arith, 1);
	const SKDIROpcode shift = skd_type_is_signed(type) ? SKD_IR_ISHR : SKD_IR_USHR;
	const SKDIROperand differ = skd_lower_apply(arith, SKD_IR_BXOR, type, a, b);
	const SKDIROperand one = skd_lower_arith_constant(type, 1.0);
	const SKDIROperand half = skd_lower_apply(arith, shift, type, differ, one);
	if (opcode == SKD_IR_IRHADD || opcode == SKD_IR_URHADD) {
		const SKDIROperand either = skd_lower_apply(arith, SKD_IR_BOR, type, a, b);
		skd_lower_finish(arith, SKD_IR_ISUB, either, half);
	} else {
		const SKDIROperand both = skd_lower_apply(arith, SKD_IR_BAND, type, a, b);
		skd_lower_finish(arith, SKD_IR_IADD, both, half);
	}
}

// Native for: AIR. Lowered for: GLSL, SPIR-V, DXIL
// mulhi a, b     -> lo, hi = imule a, b
//                   hi
// madhi a, b, c  -> lo, hi = imule a, b
//                   hi + c
// mulhi below 32 -> narrow ((widen a * widen b) >> bits)
static void skd_lower_arith_mulhi(SKDLower* arith) {
	const SKDType* const type = arith->type;
	const SKDIROpcode opcode = skd_lower_arith_opcode(arith);
	const SKDBool sign = opcode == SKD_IR_IMULHI || opcode == SKD_IR_IMADHI;
	const SKDBool add = opcode == SKD_IR_IMADHI || opcode == SKD_IR_UMADHI;
	const SKDUint32 bits = skd_lower_arith_bits(type);
	const SKDIROperand a = skd_lower_arith_arg(arith, 0);
	const SKDIROperand b = skd_lower_arith_arg(arith, 1);
	SKDIROperand halves[2];
	if (bits < 32) {
		const SKDType* const wide = skd_lower_arith_wide(arith, type, sign);
		const SKDIROperand x = skd_lower_arith_widen(arith, 0, sign);
		const SKDIROperand y = skd_lower_arith_widen(arith, 1, sign);
		const SKDIROperand product = skd_lower_apply(arith, SKD_IR_IMUL, wide, x, y);
		const SKDIROpcode shift = sign ? SKD_IR_ISHR : SKD_IR_USHR;
		const SKDIROperand by = skd_lower_arith_constant(wide, bits);
		const SKDIROperand high = skd_lower_apply(arith, shift, wide, product, by);
		SKDIROperand result = high;
		if (add) {
			const SKDIROperand z = skd_lower_arith_widen(arith, 2, sign);
			result = skd_lower_apply(arith, SKD_IR_IADD, wide, high, z);
		}
		skd_lower_arith_narrow(arith, result, wide);
		return;
	}
	skd_lower_arith_pair(arith, sign ? SKD_IR_IMULE : SKD_IR_UMULE, type, a, b, halves);
	if (!add) {
		skd_ir_pass_remove(&arith->pass, arith->slot->inst, halves[1]);
	} else {
		skd_lower_finish(arith, SKD_IR_IADD, halves[1], skd_lower_arith_arg(arith, 2));
	}
}

// Native for: AIR, SPIR-V with KHR_maintenance9, and GLSL, SPIR-V, DXIL at 32 bits
// Lowered for: GLSL, SPIR-V, DXIL below 32 bits
// bcount x -> narrow (bcount (widen x))
// brev x   -> narrow ((brev (widen x)) >> (32 - bits))
//
// Native for: GLSL, SPIR-V, DXIL at 32 bits
// Lowered for: SPIR-V, DXIL below 32 bits
// ilsb x   -> narrow (ilsb (widen x))
// umsb x   -> narrow (umsb (widen x))
// imsb x   -> narrow (imsb (sext x))
//
// Native for: AIR. Lowered for: GLSL, SPIR-V, DXIL below 32 bits
// clz x    -> narrow ((clz (widen x)) - (32 - bits))
// ctz x    -> narrow (min (ctz (widen x)), bits)
static void skd_lower_arith_widths(SKDLower* arith) {
	SKD_STATIC_ASSERT(SKD_IR_ICTZ - SKD_IR_ILSB == 6, SKD_IR_ILSB_TO_ICTZ);
	static const SKDIROpcode ADJUST[7] = {
		SKD_IR_NOP, SKD_IR_NOP, SKD_IR_NOP, SKD_IR_NOP, SKD_IR_USHR, SKD_IR_ISUB, SKD_IR_UMIN
	};
	const SKDType* const type = arith->type;
	const SKDIROpcode opcode = skd_lower_arith_opcode(arith);
	const SKDIROpcode adjust = ADJUST[opcode - SKD_IR_ILSB];
	const SKDBool sign = opcode == SKD_IR_IMSB;
	const SKDUint32 bits = skd_lower_arith_bits(type);
	const SKDType* const wide = skd_lower_arith_wide(arith, type, sign);
	const SKDIROperand x = skd_lower_arith_widen(arith, 0, sign);
	SKDIROperand result = skd_lower_apply(arith, opcode, wide, x, SKD_IR_NONE);
	if (adjust != SKD_IR_NOP) {
		const SKDUint32 amount = adjust == SKD_IR_UMIN ? bits : 32 - bits;
		const SKDIROperand by = skd_lower_arith_constant(wide, amount);
		result = skd_lower_apply(arith, adjust, wide, result, by);
	}
	skd_lower_arith_narrow(arith, result, wide);
}

// Native for: AIR, SPIR-V with KHR_maintenance9 (bcount, brev), and GLSL (ilsb, imsb, umsb, bcount)
// Lowered for: GLSL, SPIR-V, DXIL at 64 bits
// bcount x -> u64 (bcount (u32 x) + bcount (u32 (x >>> 32)))
// brev x   -> u64 (brev (u32 (x >>> 32))) | (u64 (brev (u32 x)) << 32)
// ilsb x   -> sext (lo != 0 ? ilsb lo : hi != 0 ? ilsb hi + 32 : -1)
// umsb x   -> sext (hi != 0 ? umsb hi + 32 : umsb lo)
// imsb x   -> umsb (x ^ (x >> 63))
static void skd_lower_arith_widths64(SKDLower* arith) {
	const SKDType* const type = arith->type;
	const SKDIROpcode opcode = skd_lower_arith_opcode(arith);
	const SKDType* const u64 = skd_lower_arith_twin(arith, type, SKD_SCALAR_KIND_UINT);
	const SKDType* const u32 = skd_lower_arith_wide(arith, type, false);
	const SKDType* const i32 = skd_lower_arith_wide(arith, type, true);
	SKDIROperand x = skd_lower_arith_arg(arith, 0);
	if (opcode == SKD_IR_IMSB) {
		const SKDIROperand top = skd_lower_arith_constant(type, 63.0);
		const SKDIROperand shifted = skd_lower_apply(arith, SKD_IR_ISHR, type, x, top);
		x = skd_lower_apply(arith, SKD_IR_BXOR, type, x, shifted);
	}
	if (type != u64) {
		x = skd_lower_cast(arith, SKD_IR_BITCAST, u64, x, type);
	}
	const SKDIROperand shift = skd_lower_arith_constant(u64, 32.0);
	const SKDIROperand lo = skd_lower_cast(arith, SKD_IR_CONVERT, u32, x, u64);
	const SKDIROperand upper = skd_lower_apply(arith, SKD_IR_USHR, u64, x, shift);
	const SKDIROperand hi = skd_lower_cast(arith, SKD_IR_CONVERT, u32, upper, u64);
	if (opcode == SKD_IR_BCOUNT) {
		const SKDIROperand a = skd_lower_apply(arith, SKD_IR_BCOUNT, u32, lo, SKD_IR_NONE);
		const SKDIROperand b = skd_lower_apply(arith, SKD_IR_BCOUNT, u32, hi, SKD_IR_NONE);
		skd_lower_arith_narrow(arith, skd_lower_apply(arith, SKD_IR_IADD, u32, a, b), u32);
		return;
	} else if (opcode == SKD_IR_BREV) {
		const SKDIROperand rlo = skd_lower_apply(arith, SKD_IR_BREV, u32, hi, SKD_IR_NONE);
		const SKDIROperand rhi = skd_lower_apply(arith, SKD_IR_BREV, u32, lo, SKD_IR_NONE);
		const SKDIROperand low = skd_lower_cast(arith, SKD_IR_CONVERT, u64, rlo, u32);
		const SKDIROperand high = skd_lower_cast(arith, SKD_IR_CONVERT, u64, rhi, u32);
		const SKDIROperand moved = skd_lower_apply(arith, SKD_IR_ISHL, u64, high, shift);
		SKDIROperand value = skd_lower_apply(arith, SKD_IR_BOR, u64, low, moved);
		if (type != u64) {
			value = skd_lower_cast(arith, SKD_IR_BITCAST, type, value, u64);
		}
		skd_ir_pass_remove(&arith->pass, arith->slot->inst, value);
		return;
	}
	const SKDType* const test = skd_lower_arith_test(arith, u32);
	const SKDIROperand zero = skd_lower_arith_constant(u32, 0.0);
	const SKDIROperand offset = skd_lower_arith_constant(u32, 32.0);
	const SKDIROperand hi_nz = skd_lower_compare(arith, SKD_IR_INE, test, u32, hi, zero);
	SKDIROperand res;
	if (opcode == SKD_IR_ILSB) {
		const SKDIROperand lo_nz = skd_lower_compare(arith, SKD_IR_INE, test, u32, lo, zero);
		const SKDIROperand lo_lsb = skd_lower_apply(arith, SKD_IR_ILSB, u32, lo, SKD_IR_NONE);
		const SKDIROperand hi_lsb = skd_lower_apply(arith, SKD_IR_ILSB, u32, hi, SKD_IR_NONE);
		const SKDIROperand hi_pos = skd_lower_apply(arith, SKD_IR_IADD, u32, hi_lsb, offset);
		const SKDIROperand none = skd_lower_arith_constant(u32, -1.0);
		const SKDIROperand hi_res = skd_lower_select(arith, u32, hi_nz, hi_pos, none);
		res = skd_lower_select(arith, u32, lo_nz, lo_lsb, hi_res);
	} else {
		const SKDIROperand hi_msb = skd_lower_apply(arith, SKD_IR_UMSB, u32, hi, SKD_IR_NONE);
		const SKDIROperand hi_pos = skd_lower_apply(arith, SKD_IR_IADD, u32, hi_msb, offset);
		const SKDIROperand lo_msb = skd_lower_apply(arith, SKD_IR_UMSB, u32, lo, SKD_IR_NONE);
		res = skd_lower_select(arith, u32, hi_nz, hi_pos, lo_msb);
	}
	skd_lower_arith_narrow(arith, skd_lower_cast(arith, SKD_IR_BITCAST, i32, res, u32), i32);
}

static SKDIROperand skd_lower_arith_mask(SKDLower* arith, const SKDType* type, SKDIROperand count) {
	const SKDIROperand one = skd_lower_arith_constant(type, 1.0);
	const SKDIROperand half = skd_lower_apply(arith, SKD_IR_USHR, type, count, one);
	const SKDIROperand rest = skd_lower_apply(arith, SKD_IR_ISUB, type, count, half);
	const SKDIROperand low = skd_lower_apply(arith, SKD_IR_ISHL, type, one, half);
	const SKDIROperand bit = skd_lower_apply(arith, SKD_IR_ISHL, type, low, rest);
	return skd_lower_apply(arith, SKD_IR_ISUB, type, bit, one);
}

// Native for: AIR, VM, and SPIR-V with maintenance9
// Lowered for: GLSL, SPIR-V, DXIL at 8 and 16 bits
// bfi b, x, o, n -> narrow (bfi (widen b), (widen x), o, n)
// ubfe x, o, n   -> narrow (ubfe (widen x), o, n)
// ibfe x, o, n   -> narrow (ibfe (widen x), o, n), with x sign-extended
static void skd_lower_arith_bitfields(SKDLower* arith) {
	const SKDIROpcode opcode = skd_lower_arith_opcode(arith);
	const SKDBool sign = opcode == SKD_IR_IBFE;
	const SKDType* const wide = skd_lower_arith_wide(arith, arith->type, sign);
	const SKDUint32 n_operands = (SKDUint32)skd_slice_length(skd_ir_operands(arith->slot->inst));
	const SKDUint32 n_values = n_operands - 2;
	SKDIROperand operands[4];
	for (SKDUint32 i = 0; i < n_operands; i++) {
		operands[i] = i < n_values
			? skd_lower_arith_widen(arith, i, sign)
			: skd_lower_arith_arg(arith, i);
	}
	const SKDIROperand result = skd_lower_emit(arith, opcode, wide, operands, n_operands);
	skd_lower_arith_narrow(arith, result, wide);
}

// Native for: AIR, VM, and SPIR-V with maintenance9
// Lowered for: GLSL, SPIR-V, DXIL at 64 bits
// mask n         -> ((1 << (n >> 1)) << (n - (n >> 1))) - 1, every shift below 64 for n in 0..64
// ubfe x, o, n   -> (x >>> o) & mask n
// ibfe x, o, n   -> (((x >>> o) & mask n) ^ top) - top, top = mask n ^ (mask n >>> 1)
// bfi b, x, o, n -> (b & ~(mask n << o)) | ((x << o) & (mask n << o))
static void skd_lower_arith_bitfields64(SKDLower* arith) {
	const SKDType* const type = arith->type;
	const SKDIROpcode opcode = skd_lower_arith_opcode(arith);
	const SKDLength at = opcode == SKD_IR_BFI ? 2 : 1;
	const SKDType* const shift = skd_lower_arith_lane(type);
	const SKDIROperand x = skd_lower_arith_arg(arith, 0);
	const SKDIROperand offset =
		skd_lower_cast(arith, SKD_IR_CONVERT, shift, skd_lower_arith_arg(arith, at), &SKD_TYPE_U32);
	const SKDIROperand count =
		skd_lower_cast(arith, SKD_IR_CONVERT, shift, skd_lower_arith_arg(arith, at + 1), &SKD_TYPE_U32);
	const SKDIROperand mask = skd_lower_arith_mask(arith, shift, count);
	if (opcode == SKD_IR_BFI) {
		const SKDIROperand field = skd_lower_apply(arith, SKD_IR_ISHL, shift, mask, offset);
		const SKDIROperand hole = skd_lower_apply(arith, SKD_IR_BNOT, shift, field, SKD_IR_NONE);
		const SKDIROperand insert = skd_lower_arith_arg(arith, 1);
		const SKDIROperand kept = skd_lower_apply(arith, SKD_IR_BAND, type, x, hole);
		const SKDIROperand moved = skd_lower_apply(arith, SKD_IR_ISHL, type, insert, offset);
		const SKDIROperand put = skd_lower_apply(arith, SKD_IR_BAND, type, moved, field);
		skd_lower_finish(arith, SKD_IR_BOR, kept, put);
		return;
	}
	const SKDIROperand low = skd_lower_apply(arith, SKD_IR_USHR, type, x, offset);
	const SKDIROperand value = skd_lower_apply(arith, SKD_IR_BAND, type, low, mask);
	if (opcode == SKD_IR_UBFE) {
		skd_ir_pass_remove(&arith->pass, arith->slot->inst, value);
		return;
	}
	const SKDIROperand one = skd_lower_arith_constant(shift, 1.0);
	const SKDIROperand half = skd_lower_apply(arith, SKD_IR_USHR, shift, mask, one);
	const SKDIROperand top = skd_lower_apply(arith, SKD_IR_BXOR, shift, mask, half);
	skd_lower_finish(arith, SKD_IR_ISUB, skd_lower_apply(arith, SKD_IR_BXOR, type, value, top), top);
}

// Native for: GLSL 4.50, SPIR-V, and DXIL for all but fwidth. Lowered for: GLSL ES, AIR
// dpdxfine x -> dpdx x
// Native for: GLSL, SPIR-V, and AIR for fwidth. Lowered for: DXIL
// fwidth x     -> abs (dpdx x) + abs (dpdy x)
// fwidthfine x -> abs (dpdxfine x) + abs (dpdyfine x)
static const SKDLowerPack* skd_lower_arith_format(const SKDLower* arith) {
	return &SKD_LOWER_PACKS[skd_lower_arith_opcode(arith) - SKD_IR_PACKSNORM4X8];
}

static SKDIROperand skd_lower_arith_color(SKDLower* arith, const SKDType* type, SKDIROperand rgb,
                                          SKDIROperand a)
{
	const SKDType* const test = skd_lower_arith_test(arith, type);
	const SKDIROperand lanes[4] = {
		skd_ir_literal(1), skd_ir_literal(1), skd_ir_literal(1), skd_ir_literal(0)
	};
	const SKDIROperand mask = skd_lower_emit(arith, SKD_IR_CONSTRUCT, test, lanes, 4);
	return skd_lower_select(arith, type, mask, rgb, a);
}

// Native for: GLSL, SPIR-V, AIR. Lowered for: DXIL, VM, OpenGL with gl_quirk_unpack_unorm4x8
// packunorm2x16 v -> u = convert (round (min (max v * s, 0), s)), with s = 65535
//                    u.x | u.y << 16
// packsnorm2x16 v -> u = convert (round (min (max v * s, -s), s)) & 65535, with s = 32767
//                    u.x | u.y << 16
//
// Native for: AIR from Metal 4. Lowered for: GLSL, SPIR-V, DXIL, AIR before Metal 4, VM
// packsnorm10a2 v -> as packsnorm2x16 with s = (511, 511, 511, 1) at (0, 10, 20, 30)
//
// Native for: AIR. Lowered for: GLSL, SPIR-V, DXIL, VM
// packunorm10a2 v -> as packunorm2x16 with s = (1023, 1023, 1023, 3) at (0, 10, 20, 30)
// packunorm565 v  -> as packunorm2x16 with s = (31, 63, 31) at (0, 5, 11)
static void skd_lower_arith_pack(SKDLower* arith) {
	const SKDLowerPack* const format = skd_lower_arith_format(arith);
	const SKDType* const real = skd_lower_arith_arg_type(arith, 0);
	const SKDType* const word = skd_lower_arith_twin(arith, real, SKD_SCALAR_KIND_UINT);
	const SKDType* const signed_word = skd_lower_arith_twin(arith, real, SKD_SCALAR_KIND_SINT);
	const SKDUint32 lanes = skd_type_lanes(real);
	SKDFloat64 scales[4];
	SKDFloat64 lows[4];
	SKDFloat64 masks[4];
	SKDFloat64 shifts[4];
	SKDFloat64 at = 0.0;
	for (SKDUint32 i = 0; i < lanes; i++) {
		const SKDFloat64 size = skd_f64_pow2(format->widths[i]);
		if (format->sign) {
			scales[i] = size / 2.0 - 1.0;
			lows[i] = -scales[i];
		} else {
			scales[i] = size - 1.0;
			lows[i] = 0.0;
		}
		masks[i] = size - 1.0;
		shifts[i] = at;
		at += format->widths[i];
	}
	const SKDIROperand scale = skd_lower_arith_vector(arith, real, scales);
	const SKDIROperand v = skd_lower_arith_arg(arith, 0);
	const SKDIROperand scaled = skd_lower_apply(arith, SKD_IR_FMUL, real, v, scale);
	const SKDIROperand low = skd_lower_arith_vector(arith, real, lows);
	const SKDIROperand above = skd_lower_apply(arith, SKD_IR_FMAX, real, scaled, low);
	const SKDIROperand x = skd_lower_apply(arith, SKD_IR_FMIN, real, above, scale);
	const SKDIROperand rounded = skd_lower_apply(arith, SKD_IR_FROUND, real, x, SKD_IR_NONE);
	SKDIROperand bits = SKD_IR_NONE;
	if (format->sign) {
		const SKDIROperand number = skd_lower_cast(arith, SKD_IR_CONVERT, signed_word, rounded, real);
		const SKDIROperand raw = skd_lower_cast(arith, SKD_IR_BITCAST, word, number, signed_word);
		const SKDIROperand mask = skd_lower_arith_vector(arith, word, masks);
		bits = skd_lower_apply(arith, SKD_IR_BAND, word, raw, mask);
	} else {
		bits = skd_lower_cast(arith, SKD_IR_CONVERT, word, rounded, real);
	}
	const SKDIROperand by = skd_lower_arith_vector(arith, word, shifts);
	const SKDIROperand shifted = skd_lower_apply(arith, SKD_IR_ISHL, word, bits, by);
	skd_lower_arith_sum(arith, SKD_IR_NONE, shifted, lanes, SKD_IR_BOR);
}

// Native for: GLSL, SPIR-V, AIR. Lowered for: DXIL, VM, OpenGL with gl_quirk_unpack_unorm4x8
// unpackunorm2x16 p -> convert (((p, p) >> (0, 16)) & 65535) / s
// unpacksnorm2x16 p -> max (convert (((p, p) << (16, 0)) >> 16) / s), -1, on signed bits
//
// Native for: AIR from Metal 4. Lowered for: GLSL, SPIR-V, DXIL, AIR before Metal 4, VM
// unpacksnorm10a2 p -> as unpacksnorm2x16 with s = (511, 511, 511, 1) at (0, 10, 20, 30)
//
// Native for: AIR. Lowered for: GLSL, SPIR-V, DXIL, VM
// unpackunorm10a2 p -> as unpackunorm2x16 with s = (1023, 1023, 1023, 3) at (0, 10, 20, 30)
// unpackunorm565 p  -> as unpackunorm2x16 with s = (31, 63, 31) at (0, 5, 11)
static void skd_lower_arith_unpack(SKDLower* arith) {
	const SKDLowerPack* const format = skd_lower_arith_format(arith);
	const SKDType* const real = arith->type;
	const SKDType* const word = skd_lower_arith_twin(arith, real, SKD_SCALAR_KIND_UINT);
	const SKDType* const signed_word = skd_lower_arith_twin(arith, real, SKD_SCALAR_KIND_SINT);
	const SKDUint32 lanes = skd_type_lanes(real);
	SKDFloat64 scales[4];
	SKDFloat64 masks[4];
	SKDFloat64 shifts[4];
	SKDFloat64 lifts[4];
	SKDFloat64 drops[4];
	SKDFloat64 at = 0.0;
	for (SKDUint32 i = 0; i < lanes; i++) {
		const SKDFloat64 size = skd_f64_pow2(format->widths[i]);
		scales[i] = format->sign ? size / 2.0 - 1.0 : size - 1.0;
		masks[i] = size - 1.0;
		shifts[i] = at;
		lifts[i] = 32.0 - at - format->widths[i];
		drops[i] = 32.0 - format->widths[i];
		at += format->widths[i];
	}
	const SKDIROperand p = skd_lower_arith_splat(arith, word, skd_lower_arith_arg(arith, 0));
	if (format->sign) {
		const SKDIROperand bits = skd_lower_cast(arith, SKD_IR_BITCAST, signed_word, p, word);
		const SKDIROperand lift = skd_lower_arith_vector(arith, signed_word, lifts);
		const SKDIROperand lifted = skd_lower_apply(arith, SKD_IR_ISHL, signed_word, bits, lift);
		const SKDIROperand drop = skd_lower_arith_vector(arith, signed_word, drops);
		const SKDIROperand dropped = skd_lower_apply(arith, SKD_IR_ISHR, signed_word, lifted, drop);
		const SKDIROperand fields = skd_lower_cast(arith, SKD_IR_CONVERT, real, dropped, signed_word);
		const SKDIROperand scale = skd_lower_arith_vector(arith, real, scales);
		const SKDIROperand c = skd_lower_apply(arith, SKD_IR_FDIV, real, fields, scale);
		skd_lower_finish(arith, SKD_IR_FMAX, c, skd_lower_arith_constant(real, -1.0));
	} else {
		const SKDIROperand by = skd_lower_arith_vector(arith, word, shifts);
		const SKDIROperand shifted = skd_lower_apply(arith, SKD_IR_USHR, word, p, by);
		const SKDIROperand mask = skd_lower_arith_vector(arith, word, masks);
		const SKDIROperand masked = skd_lower_apply(arith, SKD_IR_BAND, word, shifted, mask);
		const SKDIROperand fields = skd_lower_cast(arith, SKD_IR_CONVERT, real, masked, word);
		const SKDIROperand scale = skd_lower_arith_vector(arith, real, scales);
		const SKDIROperand c = skd_lower_apply(arith, SKD_IR_FDIV, real, fields, scale);
		skd_ir_pass_remove(&arith->pass, arith->slot->inst, c);
	}
}

// Native for: AIR. Lowered for: GLSL, SPIR-V, DXIL, VM
// packsrgb4x8 v -> x = min (max v, 0), 1
//                  e = x < 0.0031308 ? x * 12.92 : (pow x, 1 / 2.4) * 1.055 - 0.055
//                  c = isnan v ? 0 : e
//                  packunorm4x8 (c.x, c.y, c.z, v.w)
static void skd_lower_arith_srgb_pack(SKDLower* arith) {
	const SKDType* const real = skd_lower_arith_arg_type(arith, 0);
	const SKDIROperand v = skd_lower_arith_arg(arith, 0);
	const SKDType* const test = skd_lower_arith_test(arith, real);
	const SKDIROperand zero = skd_lower_arith_constant(real, 0.0);
	const SKDIROperand above = skd_lower_apply(arith, SKD_IR_FMAX, real, v, zero);
	const SKDIROperand one = skd_lower_arith_constant(real, 1.0);
	const SKDIROperand x = skd_lower_apply(arith, SKD_IR_FMIN, real, above, one);
	const SKDIROperand exponent = skd_lower_arith_splat_constant(arith, real, 1.0 / 2.4);
	const SKDIROperand power = skd_lower_apply(arith, SKD_IR_FPOW, real, x, exponent);
	const SKDIROperand scale = skd_lower_arith_constant(real, 1.055);
	const SKDIROperand scaled = skd_lower_apply(arith, SKD_IR_FMUL, real, power, scale);
	const SKDIROperand offset = skd_lower_arith_constant(real, 0.055);
	const SKDIROperand curve = skd_lower_apply(arith, SKD_IR_FSUB, real, scaled, offset);
	const SKDIROperand edge = skd_lower_arith_constant(real, 0.0031308);
	const SKDIROperand low = skd_lower_compare(arith, SKD_IR_FLT, test, real, x, edge);
	const SKDIROperand slope = skd_lower_arith_constant(real, 12.92);
	const SKDIROperand linear = skd_lower_apply(arith, SKD_IR_FMUL, real, x, slope);
	const SKDIROperand c = skd_lower_select(arith, real, low, linear, curve);
	const SKDIROperand nan = skd_lower_cast(arith, SKD_IR_ISNAN, test, v, real);
	const SKDIROperand rgb = skd_lower_select(arith, real, nan, zero, c);
	const SKDIROperand color = skd_lower_arith_color(arith, real, rgb, v);
	skd_lower_finish(arith, SKD_IR_PACKUNORM4X8, color, SKD_IR_NONE);
}

// Native for: AIR. Lowered for: GLSL, SPIR-V, DXIL, VM
// unpacksrgb4x8 p -> c = unpackunorm4x8 p
//                    l = c <= 0.04045 ? c / 12.92 : pow ((c + 0.055) / 1.055), 2.4
//                    (l.x, l.y, l.z, c.w)
static void skd_lower_arith_srgb_unpack(SKDLower* arith) {
	const SKDType* const real = arith->type;
	const SKDIROperand p = skd_lower_arith_arg(arith, 0);
	const SKDIROperand c = skd_lower_apply(arith, SKD_IR_UNPACKUNORM4X8, real, p, SKD_IR_NONE);
	const SKDType* const test = skd_lower_arith_test(arith, real);
	const SKDIROperand offset = skd_lower_arith_constant(real, 0.055);
	const SKDIROperand shifted = skd_lower_apply(arith, SKD_IR_FADD, real, c, offset);
	const SKDIROperand scale = skd_lower_arith_constant(real, 1.055);
	const SKDIROperand scaled = skd_lower_apply(arith, SKD_IR_FDIV, real, shifted, scale);
	const SKDIROperand exponent = skd_lower_arith_splat_constant(arith, real, 2.4);
	const SKDIROperand curve = skd_lower_apply(arith, SKD_IR_FPOW, real, scaled, exponent);
	const SKDIROperand edge = skd_lower_arith_constant(real, 0.04045);
	const SKDIROperand low = skd_lower_compare(arith, SKD_IR_FLEQ, test, real, c, edge);
	const SKDIROperand slope = skd_lower_arith_constant(real, 12.92);
	const SKDIROperand linear = skd_lower_apply(arith, SKD_IR_FDIV, real, c, slope);
	const SKDIROperand rgb = skd_lower_select(arith, real, low, linear, curve);
	const SKDIROperand color = skd_lower_arith_color(arith, real, rgb, c);
	skd_ir_pass_remove(&arith->pass, arith->slot->inst, color);
}

// Native for: DXIL. Lowered for: GLSL, SPIR-V, AIR, VM
// packclampu8 v -> u = clamp v, 0, 255
//                  (u.x & 255) | (u.y & 255) << 8 | (u.z & 255) << 16 | (u.w & 255) << 24
static SKDIROperand skd_lower_arith_clamp(SKDLower* arith, const SKDType* type, SKDIROperand x,
                                          SKDFloat64 low, SKDFloat64 high)
{
	const SKDIROperand least = skd_lower_arith_splat_constant(arith, type, low);
	const SKDIROperand most = skd_lower_arith_splat_constant(arith, type, high);
	const SKDIROperand bounds[3] = { x, least, most };
	return skd_lower_emit(arith, SKD_IR_ICLAMP, type, bounds, 3);
}

static void skd_lower_arith_pack8(SKDLower* arith) {
	const SKDIROpcode opcode = skd_lower_arith_opcode(arith);
	const SKDType* const type = skd_lower_arith_arg_type(arith, 0);
	const SKDType* const word = skd_lower_arith_twin(arith, type, SKD_SCALAR_KIND_UINT);
	SKDIROperand v = skd_lower_arith_arg(arith, 0);
	if (opcode == SKD_IR_PACKCLAMPS8) {
		v = skd_lower_arith_clamp(arith, type, v, -128.0, 127.0);
	} else if (opcode == SKD_IR_PACKCLAMPU8) {
		v = skd_lower_arith_clamp(arith, type, v, 0.0, 255.0);
	}
	if (skd_type_is_signed(type)) {
		v = skd_lower_cast(arith, SKD_IR_BITCAST, word, v, type);
	}
	const SKDIROperand mask = skd_lower_arith_constant(word, 255.0);
	const SKDIROperand bytes = skd_lower_apply(arith, SKD_IR_BAND, word, v, mask);
	const SKDIROperand by = skd_lower_arith_vector(arith, word, SKD_LOWER_BYTES);
	const SKDIROperand shifted = skd_lower_apply(arith, SKD_IR_ISHL, word, bytes, by);
	skd_lower_arith_sum(arith, SKD_IR_NONE, shifted, 4, SKD_IR_BOR);
}

// Native for: DXIL. Lowered for: GLSL, SPIR-V, AIR, VM
// unpacks8 p -> ((p, p, p, p) << (24, 16, 8, 0)) >> 24
static void skd_lower_arith_unpack8(SKDLower* arith) {
	static const SKDFloat64 LIFTS[4] = { 24.0, 16.0, 8.0, 0.0 };
	const SKDType* const type = arith->type;
	const SKDIROperand p = skd_lower_arith_arg(arith, 0);
	if (skd_lower_arith_opcode(arith) == SKD_IR_UNPACKU8) {
		const SKDIROperand splat = skd_lower_arith_splat(arith, type, p);
		const SKDIROperand by = skd_lower_arith_vector(arith, type, SKD_LOWER_BYTES);
		const SKDIROperand shifted = skd_lower_apply(arith, SKD_IR_USHR, type, splat, by);
		skd_lower_finish(arith, SKD_IR_BAND, shifted, skd_lower_arith_constant(type, 255.0));
	} else {
		const SKDType* const lane = skd_lower_arith_lane(type);
		const SKDType* const from = skd_lower_arith_arg_type(arith, 0);
		const SKDIROperand bits = skd_lower_cast(arith, SKD_IR_BITCAST, lane, p, from);
		const SKDIROperand splat = skd_lower_arith_splat(arith, type, bits);
		const SKDIROperand lift = skd_lower_arith_vector(arith, type, LIFTS);
		const SKDIROperand lifted = skd_lower_apply(arith, SKD_IR_ISHL, type, splat, lift);
		skd_lower_finish(arith, SKD_IR_ISHR, lifted, skd_lower_arith_constant(type, 24.0));
	}
}

// Native for: DXIL. Lowered for: GLSL, SPIR-V, VM
// packhalf x   -> packhalf2x16 (x, 0)
// unpackhalf p -> (unpackhalf2x16 p).x
static void skd_lower_arith_half(SKDLower* arith) {
	const SKDType* const type = arith->type;
	const SKDType* const from = skd_lower_arith_arg_type(arith, 0);
	const SKDType* const lane = skd_lower_arith_lane(type);
	const SKDType* const pair = skd_lower_arith_vector_type(arith, 2, SKD_SCALAR_KIND_FLOAT, 32);
	const SKDBool pack = skd_lower_arith_opcode(arith) == SKD_IR_PACKHALF;
	const SKDUint32 lanes = skd_type_lanes(type);
	SKDIROperand parts[4];
	const SKDType* const scalar = skd_lower_arith_lane(from);
	const SKDIROperand v = skd_lower_arith_arg(arith, 0);
	for (SKDUint32 i = 0; i < lanes; i++) {
		const SKDIROperand x = lanes == 1 ? v : skd_lower_extract(arith, scalar, v, i);
		if (pack) {
			const SKDIROperand zero = skd_lower_arith_scalar(&SKD_TYPE_F32, 0.0);
			const SKDIROperand both = skd_lower_apply(arith, SKD_IR_CONSTRUCT, pair, x, zero);
			parts[i] = skd_lower_apply(arith, SKD_IR_PACKHALF2X16, lane, both, SKD_IR_NONE);
		} else {
			const SKDIROperand both = skd_lower_apply(arith, SKD_IR_UNPACKHALF2X16, pair, x, SKD_IR_NONE);
			parts[i] = skd_lower_extract(arith, lane, both, 0);
		}
	}
	if (lanes == 1) {
		skd_ir_pass_remove(&arith->pass, arith->slot->inst, parts[0]);
	} else {
		skd_lower_rebuild(&arith->pass, arith->slot, SKD_IR_CONSTRUCT, parts, lanes);
	}
}

// Native for: DXIL for the single ones, GLSL and SPIR-V for the pairs. Lowered for: AIR, VM
// packhalf x       -> convert (bitcast (convert x to f16) to u16) to u32
// unpackhalf p     -> convert (bitcast (convert p to u16) to f16) to f32
// packhalf2x16 v   -> w = packhalf v
//                     w.x | w.y << 16
// unpackhalf2x16 p -> unpackhalf ((p, p) >> (0, 16))
static void skd_lower_arith_halfbits(SKDLower* arith) {
	const SKDIROpcode opcode = skd_lower_arith_opcode(arith);
	const SKDBool pair = opcode == SKD_IR_PACKHALF2X16 || opcode == SKD_IR_UNPACKHALF2X16;
	const SKDBool pack = opcode == SKD_IR_PACKHALF || opcode == SKD_IR_PACKHALF2X16;
	const SKDType* const from = skd_lower_arith_arg_type(arith, 0);
	const SKDUint32 lanes = pair ? 2 : skd_type_lanes(from);
	const SKDType* const real = skd_lower_arith_vector_type(arith, lanes, SKD_SCALAR_KIND_FLOAT, 32);
	const SKDType* const halves =
		skd_lower_arith_vector_type(arith, lanes, SKD_SCALAR_KIND_FLOAT, 16);
	const SKDType* const shorts = skd_lower_arith_vector_type(arith, lanes, SKD_SCALAR_KIND_UINT, 16);
	const SKDType* const words = skd_lower_arith_vector_type(arith, lanes, SKD_SCALAR_KIND_UINT, 32);
	const SKDIROperand x = skd_lower_arith_arg(arith, 0);
	if (pack) {
		const SKDIROperand half = skd_lower_cast(arith, SKD_IR_CONVERT, halves, x, real);
		const SKDIROperand bits = skd_lower_cast(arith, SKD_IR_BITCAST, shorts, half, halves);
		const SKDIROperand w = skd_lower_cast(arith, SKD_IR_CONVERT, words, bits, shorts);
		if (!pair) {
			skd_ir_pass_remove(&arith->pass, arith->slot->inst, w);
			return;
		}
		const SKDIROperand low = skd_lower_extract(arith, &SKD_TYPE_U32, w, 0);
		const SKDIROperand high = skd_lower_extract(arith, &SKD_TYPE_U32, w, 1);
		const SKDIROperand by = skd_lower_arith_constant(&SKD_TYPE_U32, 16.0);
		const SKDIROperand shifted = skd_lower_apply(arith, SKD_IR_ISHL, &SKD_TYPE_U32, high, by);
		skd_lower_finish(arith, SKD_IR_BOR, low, shifted);
		return;
	}
	static const SKDFloat64 HALVES[2] = { 0.0, 16.0 };
	SKDIROperand w = x;
	if (pair) {
		const SKDIROperand splat = skd_lower_arith_splat(arith, words, x);
		const SKDIROperand by = skd_lower_arith_vector(arith, words, HALVES);
		w = skd_lower_apply(arith, SKD_IR_USHR, words, splat, by);
	}
	const SKDIROperand bits = skd_lower_cast(arith, SKD_IR_CONVERT, shorts, w, words);
	const SKDIROperand h = skd_lower_cast(arith, SKD_IR_BITCAST, halves, bits, shorts);
	const SKDIROperand value = skd_lower_cast(arith, SKD_IR_CONVERT, real, h, halves);
	skd_ir_pass_remove(&arith->pass, arith->slot->inst, value);
}

// Native for: GLSL, SPIR-V. Lowered for: DXIL
// packhalf2x16 v   -> packhalf v.x | packhalf v.y << 16
// unpackhalf2x16 p -> (unpackhalf (p & 0xffff), unpackhalf (p >> 16))
static void skd_lower_arith_halves(SKDLower* arith) {
	const SKDIROperand x = skd_lower_arith_arg(arith, 0);
	if (skd_lower_arith_opcode(arith) == SKD_IR_PACKHALF2X16) {
		const SKDType* const word = arith->type;
		const SKDIROperand a = skd_lower_extract(arith, &SKD_TYPE_F32, x, 0);
		const SKDIROperand low = skd_lower_apply(arith, SKD_IR_PACKHALF, word, a, SKD_IR_NONE);
		const SKDIROperand b = skd_lower_extract(arith, &SKD_TYPE_F32, x, 1);
		const SKDIROperand high = skd_lower_apply(arith, SKD_IR_PACKHALF, word, b, SKD_IR_NONE);
		const SKDIROperand by = skd_lower_arith_constant(word, 16.0);
		const SKDIROperand shifted = skd_lower_apply(arith, SKD_IR_ISHL, word, high, by);
		skd_lower_finish(arith, SKD_IR_BOR, low, shifted);
	} else {
		const SKDType* const word = skd_lower_arith_arg_type(arith, 0);
		const SKDType* const real = skd_lower_arith_lane(arith->type);
		const SKDIROperand mask = skd_lower_arith_constant(word, 65535.0);
		const SKDIROperand low = skd_lower_apply(arith, SKD_IR_BAND, word, x, mask);
		const SKDIROperand a = skd_lower_apply(arith, SKD_IR_UNPACKHALF, real, low, SKD_IR_NONE);
		const SKDIROperand by = skd_lower_arith_constant(word, 16.0);
		const SKDIROperand high = skd_lower_apply(arith, SKD_IR_USHR, word, x, by);
		const SKDIROperand b = skd_lower_apply(arith, SKD_IR_UNPACKHALF, real, high, SKD_IR_NONE);
		skd_lower_finish(arith, SKD_IR_CONSTRUCT, a, b);
	}
}

// Native for: DXIL, SPIR-V 1.6, GLSL and SPIR-V with an integer dot product extension
// Lowered for: GLSL, SPIR-V before 1.6, AIR, VM
// dot4addi8 a, b, c -> c + idot (unpacks8 a), (unpacks8 b)
// dot4addu8 a, b, c -> c + idot (unpacku8 a), (unpacku8 b)
//
// Native for: DXIL, SPIR-V with VALVE_shader_mixed_float_dot_product
// Lowered for: GLSL, SPIR-V, AIR, VM
// fdot2add a, b, c  -> c + dot (convert a), (convert b)
static void skd_lower_arith_dots(SKDLower* arith) {
	const SKDIROpcode opcode = skd_lower_arith_opcode(arith);
	const SKDIROperand x = skd_lower_arith_arg(arith, 0);
	const SKDIROperand y = skd_lower_arith_arg(arith, 1);
	const SKDIROperand acc = skd_lower_arith_arg(arith, 2);
	if (opcode == SKD_IR_FDOT2ADD) {
		const SKDType* const halves = skd_lower_arith_arg_type(arith, 0);
		const SKDType* const pair = skd_lower_arith_vector_type(arith, 2, SKD_SCALAR_KIND_FLOAT, 32);
		const SKDIROperand a = skd_lower_cast(arith, SKD_IR_CONVERT, pair, x, halves);
		const SKDIROperand b = skd_lower_cast(arith, SKD_IR_CONVERT, pair, y, halves);
		const SKDIROperand dot = skd_lower_apply(arith, SKD_IR_FDOT, arith->type, a, b);
		skd_lower_finish(arith, SKD_IR_FADD, acc, dot);
	} else {
		SKDIROpcode unpack = SKD_IR_UNPACKU8;
		SKDScalarKind kind = SKD_SCALAR_KIND_UINT;
		if (opcode == SKD_IR_DOT4ADDI8) {
			unpack = SKD_IR_UNPACKS8;
			kind = SKD_SCALAR_KIND_SINT;
		}
		const SKDType* const lanes = skd_lower_arith_vector_type(arith, 4, kind, 32);
		const SKDIROperand a = skd_lower_apply(arith, unpack, lanes, x, SKD_IR_NONE);
		const SKDIROperand b = skd_lower_apply(arith, unpack, lanes, y, SKD_IR_NONE);
		const SKDIROperand dot = skd_lower_apply(arith, SKD_IR_IDOT, arith->type, a, b);
		skd_lower_finish(arith, SKD_IR_IADD, acc, dot);
	}
}

// Native for: DXIL. Lowered for: GLSL, SPIR-V, AIR, VM
// msad r, s, c -> u = unpacku8 r
//                 d = u != 0 ? uabsdiff u, (unpacku8 s) : 0
//                 c + d.x + d.y + d.z + d.w
static void skd_lower_arith_msad(SKDLower* arith) {
	const SKDType* const lanes = skd_lower_arith_vector_type(arith, 4, SKD_SCALAR_KIND_UINT, 32);
	const SKDType* const test = skd_lower_arith_test(arith, lanes);
	const SKDIROperand x = skd_lower_arith_arg(arith, 0);
	const SKDIROperand y = skd_lower_arith_arg(arith, 1);
	const SKDIROperand r = skd_lower_apply(arith, SKD_IR_UNPACKU8, lanes, x, SKD_IR_NONE);
	const SKDIROperand s = skd_lower_apply(arith, SKD_IR_UNPACKU8, lanes, y, SKD_IR_NONE);
	const SKDIROperand zero = skd_lower_arith_constant(lanes, 0.0);
	const SKDIROperand cond = skd_lower_compare(arith, SKD_IR_INE, test, lanes, r, zero);
	const SKDIROperand d = skd_lower_apply(arith, SKD_IR_UABSDIFF, lanes, r, s);
	const SKDIROperand masked = skd_lower_select(arith, lanes, cond, d, zero);
	skd_lower_arith_sum(arith, skd_lower_arith_arg(arith, 2), masked, 4, SKD_IR_IADD);
}

// Native for: AIR, DXIL, VM. Lowered for: GLSL, SPIR-V
// iclz x on signed lanes -> bitcast (iclz (bitcast x)) on the unsigned lanes of the same width,
//                           and alike for iaddc, isubb, ictz
static void skd_lower_arith_unsigned(SKDLower* arith) {
	const SKDType* const type = arith->type;
	const SKDIROpcode opcode = skd_lower_arith_opcode(arith);
	SKDIRInst* const inst = arith->slot->inst;
	SKDIROperand halves[2];
	if (!skd_type_is_signed(type)) {
		return;
	}
	const SKDType* const twin = skd_lower_arith_twin(arith, type, SKD_SCALAR_KIND_UINT);
	const SKDIROperand x = skd_lower_arith_arg(arith, 0);
	const SKDIROperand a = skd_lower_cast(arith, SKD_IR_BITCAST, twin, x, type);
	if (opcode == SKD_IR_ICLZ || opcode == SKD_IR_ICTZ) {
		const SKDIROperand zeros = skd_lower_apply(arith, opcode, twin, a, SKD_IR_NONE);
		const SKDIROperand value = skd_lower_cast(arith, SKD_IR_BITCAST, type, zeros, twin);
		skd_ir_pass_remove(&arith->pass, inst, value);
		return;
	}
	const SKDIROperand y = skd_lower_arith_arg(arith, 1);
	const SKDIROperand b = skd_lower_cast(arith, SKD_IR_BITCAST, twin, y, type);
	skd_lower_arith_pair(arith, opcode, twin, a, b, halves);
	const SKDIROperand low = skd_lower_cast(arith, SKD_IR_BITCAST, type, halves[0], twin);
	const SKDIROperand high = skd_lower_cast(arith, SKD_IR_BITCAST, type, halves[1], twin);
	skd_ir_pass_replace(&arith->pass, skd_ir_result(inst) + 1, high);
	skd_ir_pass_remove(&arith->pass, inst, low);
}

// Native for: SPIR-V, DXIL, AIR, and GLSL at 32 bits
// Lowered for: GLSL at 8, 16, and 64 bits
// iaddc a, b         -> s = a + b; (s, s < a ? 1 : 0) on unsigned bits
// isubb a, b         -> (a - b, a < b ? 1 : 0) on unsigned bits
// imule/umule < 32   -> p = widen a * widen b; (narrow p, narrow (p >> bits))
// umule at 64        -> schoolbook 32x32 -> 64 split
// imule at 64        -> hi = umule_hi - ((a >> 63) & b) - ((b >> 63) & a)
static void skd_lower_arith_extended(SKDLower* arith) {
	const SKDType* const type = arith->type;
	const SKDIROpcode opcode = skd_lower_arith_opcode(arith);
	SKDIRInst* const inst = arith->slot->inst;
	const SKDUint32 bits = skd_lower_arith_bits(type);
	SKDIROperand lo;
	SKDIROperand hi;
	if (opcode == SKD_IR_IADDC || opcode == SKD_IR_ISUBB) {
		const SKDType* const u = skd_lower_arith_twin(arith, type, SKD_SCALAR_KIND_UINT);
		const SKDType* const test = skd_lower_arith_test(arith, u);
		const SKDIROperand a = skd_lower_arith_as(arith, 0, SKD_SCALAR_KIND_UINT, false);
		const SKDIROperand b = skd_lower_arith_as(arith, 1, SKD_SCALAR_KIND_UINT, false);
		const SKDIROperand zero = skd_lower_arith_constant(u, 0.0);
		const SKDIROperand one = skd_lower_arith_constant(u, 1.0);
		if (opcode == SKD_IR_IADDC) {
			lo = skd_lower_apply(arith, SKD_IR_IADD, u, a, b);
			hi = skd_lower_select(arith, u, skd_lower_compare(arith, SKD_IR_ULT, test, u, lo, a),
				one, zero);
		} else {
			lo = skd_lower_apply(arith, SKD_IR_ISUB, u, a, b);
			hi = skd_lower_select(arith, u, skd_lower_compare(arith, SKD_IR_ULT, test, u, a, b),
				one, zero);
		}
		if (type != u) {
			lo = skd_lower_cast(arith, SKD_IR_BITCAST, type, lo, u);
			hi = skd_lower_cast(arith, SKD_IR_BITCAST, type, hi, u);
		}
	} else if (bits < 32) {
		const SKDBool sign = opcode == SKD_IR_IMULE;
		const SKDType* const wide = skd_lower_arith_wide(arith, type, sign);
		const SKDIROperand x = skd_lower_arith_widen(arith, 0, sign);
		const SKDIROperand y = skd_lower_arith_widen(arith, 1, sign);
		const SKDIROperand product = skd_lower_apply(arith, SKD_IR_IMUL, wide, x, y);
		const SKDIROperand by = skd_lower_arith_constant(wide, bits);
		const SKDIROperand top =
			skd_lower_apply(arith, sign ? SKD_IR_ISHR : SKD_IR_USHR, wide, product, by);
		lo = skd_lower_arith_narrow_value(arith, product, wide);
		hi = skd_lower_arith_narrow_value(arith, top, wide);
	} else {
		const SKDBool sign = opcode == SKD_IR_IMULE;
		const SKDType* const u64 = skd_lower_arith_twin(arith, type, SKD_SCALAR_KIND_UINT);
		const SKDIROperand ua = skd_lower_arith_as(arith, 0, SKD_SCALAR_KIND_UINT, true);
		const SKDIROperand ub = skd_lower_arith_as(arith, 1, SKD_SCALAR_KIND_UINT, true);
		const SKDIROperand mask = skd_lower_arith_integer(u64, 0xffffffffll);
		const SKDIROperand shift = skd_lower_arith_constant(u64, 32.0);
		const SKDIROperand a0 = skd_lower_apply(arith, SKD_IR_BAND, u64, ua, mask);
		const SKDIROperand a1 = skd_lower_apply(arith, SKD_IR_USHR, u64, ua, shift);
		const SKDIROperand b0 = skd_lower_apply(arith, SKD_IR_BAND, u64, ub, mask);
		const SKDIROperand b1 = skd_lower_apply(arith, SKD_IR_USHR, u64, ub, shift);
		const SKDIROperand p00 = skd_lower_apply(arith, SKD_IR_IMUL, u64, a0, b0);
		const SKDIROperand p01 = skd_lower_apply(arith, SKD_IR_IMUL, u64, a0, b1);
		const SKDIROperand p10 = skd_lower_apply(arith, SKD_IR_IMUL, u64, a1, b0);
		const SKDIROperand p11 = skd_lower_apply(arith, SKD_IR_IMUL, u64, a1, b1);
		const SKDIROperand m0 = skd_lower_apply(arith, SKD_IR_USHR, u64, p00, shift);
		const SKDIROperand m1 = skd_lower_apply(arith, SKD_IR_BAND, u64, p01, mask);
		const SKDIROperand m2 = skd_lower_apply(arith, SKD_IR_BAND, u64, p10, mask);
		const SKDIROperand mid = skd_lower_apply(arith, SKD_IR_IADD, u64,
			skd_lower_apply(arith, SKD_IR_IADD, u64, m0, m1), m2);
		const SKDIROperand h0 = skd_lower_apply(arith, SKD_IR_IADD, u64, p11,
			skd_lower_apply(arith, SKD_IR_USHR, u64, p01, shift));
		const SKDIROperand h1 = skd_lower_apply(arith, SKD_IR_IADD, u64, h0,
			skd_lower_apply(arith, SKD_IR_USHR, u64, p10, shift));
		lo = skd_lower_apply(arith, SKD_IR_IMUL, u64, ua, ub);
		hi = skd_lower_apply(arith, SKD_IR_IADD, u64, h1,
			skd_lower_apply(arith, SKD_IR_USHR, u64, mid, shift));
		if (sign) {
			const SKDType* const s64 = skd_lower_arith_twin(arith, type, SKD_SCALAR_KIND_SINT);
			const SKDIROperand sa = skd_lower_arith_as(arith, 0, SKD_SCALAR_KIND_SINT, true);
			const SKDIROperand sb = skd_lower_arith_as(arith, 1, SKD_SCALAR_KIND_SINT, true);
			const SKDIROperand top = skd_lower_arith_constant(s64, 63.0);
			const SKDIROperand as = skd_lower_cast(arith, SKD_IR_BITCAST, u64,
				skd_lower_apply(arith, SKD_IR_ISHR, s64, sa, top), s64);
			const SKDIROperand bs = skd_lower_cast(arith, SKD_IR_BITCAST, u64,
				skd_lower_apply(arith, SKD_IR_ISHR, s64, sb, top), s64);
			hi = skd_lower_apply(arith, SKD_IR_ISUB, u64, hi,
				skd_lower_apply(arith, SKD_IR_BAND, u64, as, ub));
			hi = skd_lower_apply(arith, SKD_IR_ISUB, u64, hi,
				skd_lower_apply(arith, SKD_IR_BAND, u64, bs, ua));
		}
		if (type != u64) {
			lo = skd_lower_cast(arith, SKD_IR_BITCAST, type, lo, u64);
			hi = skd_lower_cast(arith, SKD_IR_BITCAST, type, hi, u64);
		}
	}
	skd_ir_pass_replace(&arith->pass, skd_ir_result(inst) + 1, hi);
	skd_ir_pass_remove(&arith->pass, inst, lo);
}

static SKDIROperand skd_lower_arith_build(SKDLower* arith, const SKDLowerNode* nodes, SKDLength* at)
{
	const SKDLowerNode* const node = &nodes[(*at)++];
	const SKDLowerNode* const first = &nodes[*at];
	const SKDIROpcode opcode = (SKDIROpcode)node->code;
	const SKDType* const lane = skd_lower_arith_lane(arith->type);
	const SKDType* type = arith->type;
	const SKDType* operand = arith->type;
	SKDIROperand operands[4];
	SKDUint32 n_operands = skd_ir_names_type(opcode);
	if (node->kind == SKD_LOWER_NODE_LANE) {
		type = lane;
		operand = lane;
	} else if (node->kind == SKD_LOWER_NODE_FIRST) {
		type = skd_lower_arith_arg_type(arith, 0);
		operand = type;
	} else if (node->kind == SKD_LOWER_NODE_TEST || node->kind == SKD_LOWER_NODE_LANE_TEST) {
		operand = node->kind == SKD_LOWER_NODE_TEST ? arith->type : lane;
		type = skd_lower_arith_test(arith, operand);
	} else if (node->kind == SKD_LOWER_NODE_CAST) {
		operand = skd_lower_arith_arg_type(arith, first->code);
	}
	if (node->kind == SKD_LOWER_NODE_ARG) {
		return skd_lower_arith_arg(arith, node->code);
	} else if (node->kind == SKD_LOWER_NODE_CONSTANT) {
		return skd_lower_arith_constant(arith->type, SKD_LOWER_REALS[node->code]);
	} else if (node->kind == SKD_LOWER_NODE_SPLAT) {
		return skd_lower_arith_splat_constant(arith, arith->type, SKD_LOWER_REALS[node->code]);
	}
	while (nodes[*at].kind != SKD_LOWER_NODE_END) {
		operands[n_operands++] = skd_lower_arith_build(arith, nodes, at);
	}
	(*at)++;
	if (skd_ir_names_type(opcode)) {
		operands[0] = skd_lower_named(&arith->pass, operand);
	}
	if (node == nodes) {
		skd_lower_rebuild(&arith->pass, arith->slot, opcode, operands, n_operands);
		return SKD_IR_NONE;
	} else if (node->kind == SKD_LOWER_NODE_DOT) {
		return skd_lower_arith_dot(arith, arith->type, operands[0], operands[1]);
	}
	return skd_lower_emit(arith, opcode, type, operands, n_operands);
}

#define OP(name, ...) \
	{ SKD_LOWER_NODE_OP, 0, SKD_IR_##name }, __VA_ARGS__, { SKD_LOWER_NODE_END, 0, 0 }
#define A           { SKD_LOWER_NODE_ARG, 0, 0 }
#define B           { SKD_LOWER_NODE_ARG, 0, 1 }
#define C           { SKD_LOWER_NODE_ARG, 0, 2 }
#define F(name)     { SKD_LOWER_NODE_CONSTANT, 0, SKD_LOWER_REAL_##name }
#define SPLAT(name) { SKD_LOWER_NODE_SPLAT, 0, SKD_LOWER_REAL_##name }
#define NONE        { SKD_LOWER_NODE_END, 0, 0 }
#define LANE(name, ...) \
	{ SKD_LOWER_NODE_LANE, 0, SKD_IR_##name }, __VA_ARGS__, { SKD_LOWER_NODE_END, 0, 0 }
#define FIRST(name, ...) \
	{ SKD_LOWER_NODE_FIRST, 0, SKD_IR_##name }, __VA_ARGS__, { SKD_LOWER_NODE_END, 0, 0 }
#define DOT(a, b)   { SKD_LOWER_NODE_DOT, 0, 0 }, a, b, { SKD_LOWER_NODE_END, 0, 0 }
#define TEST(name, ...) \
	{ SKD_LOWER_NODE_TEST, 0, SKD_IR_##name }, __VA_ARGS__, { SKD_LOWER_NODE_END, 0, 0 }
#define LANE_TEST(name, ...) \
	{ SKD_LOWER_NODE_LANE_TEST, 0, SKD_IR_##name }, __VA_ARGS__, { SKD_LOWER_NODE_END, 0, 0 }
#define CAST(name, arg) \
	{ SKD_LOWER_NODE_CAST, 0, SKD_IR_##name }, arg, { SKD_LOWER_NODE_END, 0, 0 }

static const SKDLowerRule SKD_LOWER_RULES[] = {
#define SKD(first, last, want, bits, rewrite, ...) \
	{ SKD_IR_##first, SKD_IR_##last, SKD_LOWER_BIT_##want, bits, SKD_LOWER_REWRITE_##rewrite },
#include "tab/lower_arith.inl"
};

static const SKDLowerNode SKD_LOWER_PATTERNS[] = {
#define SKD(first, last, want, bits, rewrite, ...) __VA_ARGS__,
#include "tab/lower_arith.inl"
};

#undef CAST
#undef LANE_TEST
#undef TEST
#undef DOT
#undef FIRST
#undef LANE
#undef NONE
#undef SPLAT
#undef F
#undef C
#undef B
#undef A
#undef OP

static void skd_lower_arith_pattern(SKDLower* arith) {
	SKDLength at = 0;
	skd_lower_arith_build(arith, SKD_LOWER_PATTERNS + ((const SKDLowerArith*)arith)->pattern, &at);
}

static SKDLength skd_lower_arith_skip(const SKDLowerNode* nodes, SKDLength at) {
	SKDLength depth = 0;
	if (nodes[at].kind == SKD_LOWER_NODE_END) {
		return at + 1;
	}
	do {
		depth += nodes[at].kind >= SKD_LOWER_NODE_OP;
		depth -= nodes[at].kind == SKD_LOWER_NODE_END;
		at++;
	} while (depth != 0);
	return at;
}

static void skd_lower_arith_dispatch(SKDLower* lower, SKDUint8 rewrite) {
	switch (rewrite) {
#define SKD_R(name) case SKD_LOWER_REWRITE_##name: skd_lower_arith_##name(lower); return;
	SKD_LOWER_REWRITES(SKD_R)
#undef SKD_R
	default: return;
	}
}

static void skd_lower_arith_visit(SKDIRPass* pass, SKDIRBlock* block, SKDLength at) {
	SKDLowerArith* const arith = (SKDLowerArith*)pass;
	SKDIRSlot* const slot = skd_slice_addr(block->insts, at);
	const SKDIROpcode opcode = skd_ir_opcode(slot->inst);
	if (!skd_ir_opcodes_has(arith->wanted, opcode)) {
		return;
	}
	const SKDType* const type = skd_ir_edit_type(&pass->editor, skd_ir_result(slot->inst));
	const SKDLowerSlot rule = arith->rules[opcode][skd_lower_arith_bits(type) >> 4];
	if (rule.rewrite == SKD_LOWER_REWRITE_NONE) {
		return;
	}
	arith->lower.at = skd_agg(SKDLowerPlace){ block, at };
	arith->lower.slot = slot;
	arith->lower.type = type;
	arith->pattern = rule.pattern;
	skd_lower_arith_dispatch(&arith->lower, rule.rewrite);
}

SKD_LOWER_EACH(arith)

void skd_lower_arith(SKDIRModule* module, SKDLowerFlags flags, SKDContext* ctx) {
	SKDLowerArith arith;
	SKDLength pattern = 0;
	skd_memory_fill(&arith, 0, sizeof arith);
	for (SKDLength n = SKD_COUNTOF(SKD_LOWER_RULES), i = 0; i < n; i++) {
		const SKDLowerRule* const rule = &SKD_LOWER_RULES[i];
		const SKDLowerSlot slot = { (SKDUint16)pattern, rule->rewrite };
		pattern = skd_lower_arith_skip(SKD_LOWER_PATTERNS, pattern);
		for (SKDUint32 bits = 8; bits <= 64; bits *= 2) {
			if (!skd_lower_has(flags, (SKDLowerBit)rule->want) || !(rule->bits & bits)) {
				continue;
			}
			for (SKDUint32 opcode = rule->first, last = rule->last; opcode <= last; opcode++) {
				arith.rules[opcode][bits >> 4] = slot;
				skd_ir_opcodes_add(arith.wanted, opcode, opcode);
			}
		}
	}
	for (SKDUint32 round = 0; round < SKD_LOWER_ROUNDS; round++) {
		SKDIRPass* const pass = &arith.lower.pass;
		if (skd_ir_pass_apply(pass, module, ctx, skd_lower_arith_function, arith.wanted, true) == 0) {
			return;
		}
	}
}
