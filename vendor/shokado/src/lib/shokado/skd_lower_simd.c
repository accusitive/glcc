#include "skd_gen.h"
#include "skd_context.h"
#include "skd_type.h"

// Lowering of simdgroup operations a target has no instruction for. Where another operation of
// the target fits, the rewrite is that operation. Anything else is lowered to a loop over the lanes
// of the simdgroup in which each lane is read with a shuffle and only the lanes in a ballot of the
// active threads are combined. The loop is slow, but it is right for every mode and cluster size.

typedef struct SKDLowerSimd SKDLowerSimd;

struct SKDLowerSimd {
	SKDIRPass          pass;
	SKDLowerFlags      flags;
	SKDVec(SKDIRSlot)* into;
	const SKDIRBlock*  block;
	const SKDIRSite*   sites;
	SKDIRSlot*         slot;
	const SKDType*     ballot;
};

static const SKDIROpcode SKD_LOWER_SIMD_JOINS[] = {
	SKD_IR_IADD, SKD_IR_FADD, SKD_IR_IMUL, SKD_IR_FMUL, SKD_IR_IMIN, SKD_IR_UMIN, SKD_IR_FMIN,
	SKD_IR_IMAX, SKD_IR_UMAX, SKD_IR_FMAX, SKD_IR_BAND, SKD_IR_BOR, SKD_IR_BXOR, SKD_IR_LAND,
	SKD_IR_LOR, SKD_IR_BNE
};

static const SKDIROpcode SKD_LOWER_SIMD_MOVES[] = { SKD_IR_BXOR, SKD_IR_ISUB, SKD_IR_IADD };

static const SKDIROpcode SKD_LOWER_SIMD_EQUALS[] = { SKD_IR_IEQ, SKD_IR_FEQ, SKD_IR_BEQ };

enum SKDLowerSimdEdge {
	SKD_LOWER_SIMD_ZERO,
	SKD_LOWER_SIMD_LANE,
	SKD_LOWER_SIMD_NEXT,
	SKD_LOWER_SIMD_SIZE
};

static const SKDUint8 SKD_LOWER_SIMD_SPANS[][2] = {
	{ SKD_LOWER_SIMD_LANE, SKD_LOWER_SIMD_NEXT }, // eq
	{ SKD_LOWER_SIMD_LANE, SKD_LOWER_SIMD_SIZE }, // ge
	{ SKD_LOWER_SIMD_NEXT, SKD_LOWER_SIMD_SIZE }, // gt
	{ SKD_LOWER_SIMD_ZERO, SKD_LOWER_SIMD_NEXT }, // le
	{ SKD_LOWER_SIMD_ZERO, SKD_LOWER_SIMD_LANE }  // lt
};

static SKDBool skd_lower_simd_has(const SKDLowerSimd* simd, SKDLowerBit bit) {
	return skd_lower_has(simd->flags, bit);
}

static SKDIROperand skd_lower_simd_arg(const SKDLowerSimd* simd, SKDLength index) {
	return skd_ir_operand(simd->slot->inst, index);
}

static SKDIROperand skd_lower_simd_place(SKDLowerSimd* simd, SKDIRValue value, SKDIROpcode opcode,
                                         const SKDType* type, const SKDIROperand* operands,
                                         SKDUint32 count)
{
	SKDIRPass* const pass = &simd->pass;
	const SKDLocation location = simd->slot->location;
	const SKDIRSlot slot = skd_ir_pass_new_inst(pass, opcode, 0, value, operands, count, location);
	skd_ir_edit_define(&pass->editor, value, type, slot.inst);
	skd_vec_push(pass->ctx, *simd->into, slot);
	return skd_ir_value(value);
}

static SKDIROperand skd_lower_simd_emit(SKDLowerSimd* simd, SKDIROpcode opcode, const SKDType* type,
                                        const SKDIROperand* operands, SKDUint32 count)
{
	const SKDIRValue value = skd_ir_edit_reserve(&simd->pass.editor, 1);
	return skd_lower_simd_place(simd, value, opcode, type, operands, count);
}

static SKDUint32 skd_lower_simd_operands(SKDLowerSimd* simd, SKDIROpcode opcode,
                                         const SKDType* operand, SKDIROperand a, SKDIROperand b,
                                         SKDIROperand* operands)
{
	const SKDUint32 first = skd_ir_names_type(opcode);
	operands[first] = a;
	operands[first + 1] = b;
	if (first) {
		operands[0] = skd_lower_named(&simd->pass, operand);
	}
	return first + (skd_ir_is_none(b) ? 1 : 2);
}

static SKDIROperand skd_lower_simd_make(SKDLowerSimd* simd, SKDIROpcode opcode, const SKDType* type,
                                        const SKDType* operand, SKDIROperand a, SKDIROperand b)
{
	SKDIROperand operands[3];
	const SKDUint32 count = skd_lower_simd_operands(simd, opcode, operand, a, b, operands);
	return skd_lower_simd_emit(simd, opcode, type, operands, count);
}

static SKDIROperand skd_lower_simd_apply(SKDLowerSimd* simd, SKDIROpcode opcode,
                                         const SKDType* type, SKDIROperand a, SKDIROperand b)
{
	return skd_lower_simd_make(simd, opcode, type, type, a, b);
}

static SKDIROperand skd_lower_simd_word(SKDUint32 value) {
	return skd_ir_literal_of(&SKD_TYPE_U32, value);
}

static SKDIROperand skd_lower_simd_own(SKDLowerSimd* simd, SKDIROperand test) {
	const SKDIROperand operands[3] = { test, skd_lower_simd_word(1), skd_lower_simd_word(0) };
	return skd_lower_simd_emit(simd, SKD_IR_SELECT, &SKD_TYPE_U32, operands, 3);
}

static SKDIROperand skd_lower_simd_input(SKDLowerSimd* simd, SKDIRContext context) {
	const SKDIROperand which = skd_ir_literal(context);
	return skd_lower_simd_emit(simd, SKD_IR_INPUT, &SKD_TYPE_U32, &which, 1);
}

static SKDIROperand skd_lower_simd_part(SKDLowerSimd* simd, const SKDType* type,
                                        SKDIROperand vector, SKDIROperand index)
{
	return skd_lower_simd_apply(simd, SKD_IR_EXTRACT, type, vector, index);
}

static SKDIROperand skd_lower_simd_splat(SKDLowerSimd* simd, const SKDType* type, SKDIROperand x) {
	const SKDIROperand lanes[4] = { x, x, x, x };
	const SKDUint32 n_lanes = skd_type_lanes(type);
	return n_lanes == 1 ? x : skd_lower_simd_emit(simd, SKD_IR_CONSTRUCT, type, lanes, n_lanes);
}

static void skd_lower_simd_finish(SKDLowerSimd* simd, SKDIROpcode opcode, const SKDType* operand,
                                  SKDIROperand a, SKDIROperand b)
{
	SKDIROperand operands[3];
	const SKDUint32 count = skd_lower_simd_operands(simd, opcode, operand, a, b, operands);
	skd_lower_rebuild(&simd->pass, simd->slot, opcode, operands, count);
}

static void skd_lower_simd_end(SKDLowerSimd* simd, SKDIROpcode opcode, SKDIROperand a,
                               SKDIROperand b)
{
	const SKDType* const type = skd_ir_edit_type(&simd->pass.editor, skd_ir_result(simd->slot->inst));
	skd_lower_simd_finish(simd, opcode, type, a, b);
}

static SKDIROperand skd_lower_simd_bit(SKDLowerSimd* simd, SKDIROperand ballot, SKDIROperand at) {
	const SKDIROperand by = skd_lower_simd_word(5);
	const SKDIROperand word = skd_lower_simd_apply(simd, SKD_IR_USHR, &SKD_TYPE_U32, at, by);
	const SKDIROperand picked = skd_lower_simd_part(simd, &SKD_TYPE_U32, ballot, word);
	const SKDIROperand top = skd_lower_simd_word(31);
	const SKDIROperand shift = skd_lower_simd_apply(simd, SKD_IR_BAND, &SKD_TYPE_U32, at, top);
	const SKDIROperand moved = skd_lower_simd_apply(simd, SKD_IR_USHR, &SKD_TYPE_U32, picked, shift);
	return skd_lower_simd_apply(simd, SKD_IR_BAND, &SKD_TYPE_U32, moved, skd_lower_simd_word(1));
}

// Native for: GLSL, SPIR-V, AIR. Lowered for: DXIL
// simdshufflexor x, m  -> simdshuffle x, lane ^ m
// simdshuffleup x, d   -> simdshuffle x, lane - d
// simdshuffledown x, d -> simdshuffle x, lane + d
//
// Native for: AIR, GLSL and SPIR-V with KHR_shader_subgroup_rotate
// Lowered for: GLSL, SPIR-V, DXIL
// simdrotate x, d      -> simdshuffle x, (lane + d) & (size - 1)
static void skd_lower_simd_shuffle(SKDLowerSimd* simd) {
	const SKDIROpcode opcode = skd_ir_opcode(simd->slot->inst);
	const SKDIROperand lane = skd_lower_simd_input(simd, SKD_IR_CONTEXT_LANEID);
	const SKDIROperand by = skd_lower_simd_arg(simd, 1);
	SKDIROperand from = SKD_IR_NONE;
	if (opcode == SKD_IR_SIMDROTATE) {
		const SKDIROperand size = skd_lower_simd_input(simd, SKD_IR_CONTEXT_SIMDGROUPSIZE);
		const SKDIROperand one = skd_lower_simd_word(1);
		const SKDIROperand mask = skd_lower_simd_apply(simd, SKD_IR_ISUB, &SKD_TYPE_U32, size, one);
		const SKDIROperand sum = skd_lower_simd_apply(simd, SKD_IR_IADD, &SKD_TYPE_U32, lane, by);
		from = skd_lower_simd_apply(simd, SKD_IR_BAND, &SKD_TYPE_U32, sum, mask);
	} else {
		const SKDIROpcode move = SKD_LOWER_SIMD_MOVES[opcode - SKD_IR_SIMDSHUFFLEXOR];
		from = skd_lower_simd_apply(simd, move, &SKD_TYPE_U32, lane, by);
	}
	skd_lower_simd_end(simd, SKD_IR_SIMDSHUFFLE, skd_lower_simd_arg(simd, 0), from);
}

// Native for: GLSL, SPIR-V. Lowered for: DXIL, AIR
// simdballotbit b, i  -> (b[i >> 5] >> (i & 31) & 1) != 0
// simdinverseballot b -> simdballotbit b, lane
static void skd_lower_simd_ballot_bit(SKDLowerSimd* simd) {
	const SKDBool inverse = skd_ir_opcode(simd->slot->inst) == SKD_IR_SIMDINVERSEBALLOT;
	const SKDIROperand at = inverse
		? skd_lower_simd_input(simd, SKD_IR_CONTEXT_LANEID)
		: skd_lower_simd_arg(simd, 1);
	const SKDIROperand bit = skd_lower_simd_bit(simd, skd_lower_simd_arg(simd, 0), at);
	skd_lower_simd_finish(simd, SKD_IR_INE, &SKD_TYPE_U32, bit, skd_lower_simd_word(0));
}

// Native for: GLSL, SPIR-V. Lowered for: DXIL, AIR
// simdballotlsb b -> b.x != 0 ? ilsb b.x : (b.y != 0 ? 32 + ilsb b.y : ...)
// simdballotmsb b -> b.w != 0 ? 96 + umsb b.w : (b.z != 0 ? 64 + umsb b.z : ...)
static void skd_lower_simd_find(SKDLowerSimd* simd) {
	const SKDBool lowest = skd_ir_opcode(simd->slot->inst) == SKD_IR_SIMDBALLOTLSB;
	const SKDIROpcode search = lowest ? SKD_IR_ILSB : SKD_IR_UMSB;
	const SKDIROperand ballot = skd_lower_simd_arg(simd, 0);
	SKDIROperand found = SKD_IR_NONE;
	for (SKDUint32 k = 0; k < 4; k++) {
		const SKDUint32 i = lowest ? 3 - k : k;
		const SKDIROperand word = skd_lower_simd_part(simd, &SKD_TYPE_U32, ballot, skd_ir_literal(i));
		const SKDIROperand bit = skd_lower_simd_apply(simd, search, &SKD_TYPE_U32, word, SKD_IR_NONE);
		const SKDIROperand at = i == 0
			? bit
			: skd_lower_simd_apply(simd, SKD_IR_IADD, &SKD_TYPE_U32, bit, skd_lower_simd_word(32 * i));
		if (k == 0) {
			found = at;
			continue;
		}
		const SKDIROperand zero = skd_lower_simd_word(0);
		const SKDIROperand set =
			skd_lower_simd_make(simd, SKD_IR_INE, &SKD_TYPE_B32, &SKD_TYPE_U32, word, zero);
		const SKDIROperand operands[3] = { set, at, found };
		if (k == 3) {
			skd_lower_rebuild(&simd->pass, simd->slot, SKD_IR_SELECT, operands, 3);
			return;
		}
		found = skd_lower_simd_emit(simd, SKD_IR_SELECT, &SKD_TYPE_U32, operands, 3);
	}
}

static SKDIROperand skd_lower_simd_below(SKDLowerSimd* simd, SKDIROperand n, SKDBool last) {
	const SKDType* const ballot = simd->ballot;
	const SKDIROperand zero = skd_lower_simd_word(0);
	const SKDIROperand one = skd_lower_simd_word(1);
	const SKDIROperand width = skd_lower_simd_word(32);
	const SKDIROperand starts[4] = { zero, width, skd_lower_simd_word(64), skd_lower_simd_word(96) };
	const SKDIROperand firsts = skd_lower_simd_emit(simd, SKD_IR_CONSTRUCT, ballot, starts, 4);
	const SKDIROperand limit = skd_lower_simd_splat(simd, ballot, n);
	const SKDIROperand ahead = skd_lower_simd_apply(simd, SKD_IR_ISUB, ballot, limit, firsts);
	const SKDIROperand some = skd_lower_simd_apply(simd, SKD_IR_IMAX, ballot, ahead, zero);
	const SKDIROperand k = skd_lower_simd_apply(simd, SKD_IR_UMIN, ballot, some, width);
	const SKDIROperand top = skd_lower_simd_word(31);
	const SKDIROperand low = skd_lower_simd_apply(simd, SKD_IR_UMIN, ballot, k, top);
	const SKDIROperand bit = skd_lower_simd_apply(simd, SKD_IR_ISHL, ballot, one, low);
	const SKDIROperand below = skd_lower_simd_apply(simd, SKD_IR_ISUB, ballot, bit, one);
	const SKDIROperand by = skd_lower_simd_word(5);
	const SKDIROperand is_full = skd_lower_simd_apply(simd, SKD_IR_USHR, ballot, k, by);
	const SKDIROperand full = skd_lower_simd_apply(simd, SKD_IR_ISHL, ballot, is_full, top);
	if (last) {
		skd_lower_simd_end(simd, SKD_IR_BOR, below, full);
		return SKD_IR_NONE;
	}
	return skd_lower_simd_apply(simd, SKD_IR_BOR, ballot, below, full);
}

// Native for: GLSL, SPIR-V, DXIL and AIR on a ballot made in the same block
// Lowered for: DXIL, AIR
// simdballotcount b, m -> k = clamp (n - (0, 32, 64, 96)), 0, 32
//                         c = bcount (b & ((1 << min k, 31) - 1 | k >> 5 << 31))
//                         c.x + c.y + c.z + c.w
// n is the size for a reduction, the lane for an exclusive count, and the lane + 1 for an
// inclusive one.
static void skd_lower_simd_count(SKDLowerSimd* simd) {
	const SKDType* const ballot = simd->ballot;
	const SKDUint32 mode = skd_ir_index(simd->slot->inst, 1);
	const SKDIRContext context = mode == SKD_IR_SCAN_REDUCE
		? SKD_IR_CONTEXT_SIMDGROUPSIZE
		: SKD_IR_CONTEXT_LANEID;
	SKDIROperand n = skd_lower_simd_input(simd, context);
	if (mode == SKD_IR_SCAN_INCLUSIVE) {
		n = skd_lower_simd_apply(simd, SKD_IR_IADD, &SKD_TYPE_U32, n, skd_lower_simd_word(1));
	}
	const SKDIROperand mask = skd_lower_simd_below(simd, n, false);
	const SKDIROperand x = skd_lower_simd_arg(simd, 0);
	const SKDIROperand masked = skd_lower_simd_apply(simd, SKD_IR_BAND, ballot, x, mask);
	const SKDIROperand ones = skd_lower_simd_apply(simd, SKD_IR_BCOUNT, ballot, masked, SKD_IR_NONE);
	SKDIROperand sum = skd_lower_simd_part(simd, &SKD_TYPE_U32, ones, skd_ir_literal(0));
	for (SKDUint32 i = 1; i < 3; i++) {
		const SKDIROperand part = skd_lower_simd_part(simd, &SKD_TYPE_U32, ones, skd_ir_literal(i));
		sum = skd_lower_simd_apply(simd, SKD_IR_IADD, &SKD_TYPE_U32, sum, part);
	}
	const SKDIROperand last = skd_lower_simd_part(simd, &SKD_TYPE_U32, ones, skd_ir_literal(3));
	skd_lower_simd_end(simd, SKD_IR_IADD, sum, last);
}

static SKDIROperand skd_lower_simd_counted(SKDLowerSimd* simd, SKDIROperand test, SKDUint32 mode) {
	const SKDIROperand ballot = skd_lower_simd_emit(simd, SKD_IR_SIMDBALLOT, simd->ballot, &test, 1);
	SKDIROperand operands[2] = { ballot, skd_ir_literal(mode) };
	if (mode != SKD_IR_SCAN_INCLUSIVE || !skd_lower_simd_has(simd, SKD_LOWER_BIT_SIMDPREFIX)) {
		return skd_lower_simd_emit(simd, SKD_IR_SIMDBALLOTCOUNT, &SKD_TYPE_U32, operands, 2);
	}
	operands[1] = skd_ir_literal(SKD_IR_SCAN_EXCLUSIVE);
	const SKDIROperand count =
		skd_lower_simd_emit(simd, SKD_IR_SIMDBALLOTCOUNT, &SKD_TYPE_U32, operands, 2);
	const SKDIROperand own = skd_lower_simd_own(simd, test);
	return skd_lower_simd_apply(simd, SKD_IR_IADD, &SKD_TYPE_U32, count, own);
}

static SKDIROpcode skd_lower_simd_logic(SKDLowerSimd* simd, SKDIROperand test, SKDIROperand* count)
{
	const SKDIROpcode opcode = skd_ir_opcode(simd->slot->inst);
	const SKDUint32 mode = skd_ir_index(simd->slot->inst, 1);
	if (opcode == SKD_IR_SIMDLAND) {
		const SKDIROperand negated =
			skd_lower_simd_apply(simd, SKD_IR_LNOT, &SKD_TYPE_B32, test, SKD_IR_NONE);
		*count = skd_lower_simd_counted(simd, negated, mode);
		return SKD_IR_IEQ;
	}
	*count = skd_lower_simd_counted(simd, test, mode);
	if (opcode == SKD_IR_SIMDBNE) {
		const SKDIROperand one = skd_lower_simd_word(1);
		*count = skd_lower_simd_apply(simd, SKD_IR_BAND, &SKD_TYPE_U32, *count, one);
	}
	return SKD_IR_INE;
}

// Native for: GLSL, SPIR-V. Lowered for: DXIL, AIR
// simdland t, m -> simdballotcount (simdballot !t), m == 0
// simdlor t, m  -> simdballotcount (simdballot t), m != 0
// simdbne t, m  -> (simdballotcount (simdballot t), m & 1) != 0
// Vectors of bools are lowered lane by lane.
static void skd_lower_simd_logical(SKDLowerSimd* simd) {
	const SKDIRPass* const pass = &simd->pass;
	const SKDIROperand x = skd_lower_simd_arg(simd, 0);
	const SKDType* const type = skd_ir_edit_type(&pass->editor, skd_ir_result(simd->slot->inst));
	const SKDUint32 lanes = skd_type_lanes(type);
	const SKDIROperand zero = skd_lower_simd_word(0);
	SKDIROperand parts[4];
	SKDIROperand count = SKD_IR_NONE;
	if (lanes == 1) {
		const SKDIROpcode test = skd_lower_simd_logic(simd, x, &count);
		skd_lower_simd_finish(simd, test, &SKD_TYPE_U32, count, zero);
		return;
	}
	for (SKDUint32 i = 0; i < lanes; i++) {
		const SKDIROperand lane = skd_lower_simd_part(simd, &SKD_TYPE_B32, x, skd_ir_literal(i));
		const SKDIROpcode test = skd_lower_simd_logic(simd, lane, &count);
		parts[i] = skd_lower_simd_make(simd, test, &SKD_TYPE_B32, &SKD_TYPE_U32, count, zero);
	}
	skd_lower_rebuild(&simd->pass, simd->slot, SKD_IR_CONSTRUCT, parts, lanes);
}

// Native for: GLSL, SPIR-V, AIR. Lowered for: DXIL
// simdiadd x, inclusive -> (simdiadd x, exclusive) + x, and simdfadd alike
// simdimul x, inclusive -> (simdimul x, exclusive) * x, and simdfmul alike
// simdballotcount (simdballot t), inclusive -> (simdballotcount (simdballot t), exclusive)
//                                              + (t ? 1 : 0)
static void skd_lower_simd_inclusive(SKDLowerSimd* simd) {
	const SKDIROpcode opcode = skd_ir_opcode(simd->slot->inst);
	const SKDIRPass* const pass = &simd->pass;
	const SKDType* const type = skd_ir_edit_type(&pass->editor, skd_ir_result(simd->slot->inst));
	const SKDIROperand x = skd_lower_simd_arg(simd, 0);
	const SKDIROperand exclusive = skd_ir_literal(SKD_IR_SCAN_EXCLUSIVE);
	const SKDIROperand scan = skd_lower_simd_apply(simd, opcode, type, x, exclusive);
	if (opcode != SKD_IR_SIMDBALLOTCOUNT) {
		skd_lower_simd_end(simd, SKD_LOWER_SIMD_JOINS[opcode - SKD_IR_SIMDIADD], scan, x);
		return;
	}
	const SKDIRInst* const ballot = skd_ir_value_def(pass->function, x.word);
	const SKDIROperand own = skd_lower_simd_own(simd, skd_ir_operand(ballot, 0));
	skd_lower_simd_end(simd, SKD_IR_IADD, scan, own);
}

static SKDUint32 skd_lower_simd_arm(SKDLowerSimd* simd, SKDIROpcode opcode, SKDUint8 fast) {
	SKDIRPass* const pass = &simd->pass;
	const SKDIROperand edge = skd_ir_literal(0);
	const SKDUint32 n_operands = opcode == SKD_IR_YIELD ? 0 : 1;
	const SKDLocation location = simd->slot->location;
	const SKDIRSlot jump = skd_ir_pass_new_inst(pass, opcode, 0, 0, &edge, n_operands, location);
	return skd_ir_pass_new_arm(pass, fast, &jump, 1);
}

// Native for: GLSL and SPIR-V on clustered reductions. Lowered for: DXIL, AIR, for clustered
// operations and for inclusive and exclusive minimums, maximums, ands, ors, and xors
// simdimin x, m, c -> a = simdballot true
//                     r = identity
//                     for j < size
//                       v = simdshuffle x, j
//                       r = a bit j && j - low < span ? imin r, v : r
// low is the first lane of the cluster, or 0 without one. span is the cluster size or the size
// for a reduction, lane - low for an exclusive scan, and lane - low + 1 for an inclusive one.
//
// Native for: GLSL, SPIR-V, DXIL. Lowered for: AIR, for sums, products, minimums, and maximums
// of 64-bit integers in every mode
static void skd_lower_simd_loop(SKDLowerSimd* simd) {
	SKDIRPass* const pass = &simd->pass;
	SKDContext* const ctx = pass->ctx;
	SKDIREditor* const editor = &pass->editor;
	const SKDIRInst* const inst = simd->slot->inst;
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDLocation location = simd->slot->location;
	const SKDUint8 fast = simd->block->fast;
	const SKDType* const type = skd_ir_edit_type(editor, skd_ir_result(inst));
	const SKDScalarType scalar = skd_type_scalar_of(type);
	const SKDIROpcode join = SKD_LOWER_SIMD_JOINS[opcode - SKD_IR_SIMDIADD];
	const SKDUint32 mode = skd_ir_index(inst, 1);
	const SKDIROperand x = skd_lower_simd_arg(simd, 0);
	const SKDIROperand truth = skd_ir_literal_of(&SKD_TYPE_B32, 1);
	const SKDType* const elem = type->kind == SKD_TYPE_KIND_SCALAR ? type : skd_type_member(type, 0);
	const SKDIROperand unit = skd_ir_literal_of(elem, skd_ir_identity(opcode, scalar));
	const SKDIROperand identity = skd_lower_simd_splat(simd, type, unit);
	const SKDIROperand active = skd_lower_simd_emit(simd, SKD_IR_SIMDBALLOT, simd->ballot, &truth, 1);
	const SKDIROperand lane = skd_lower_simd_input(simd, SKD_IR_CONTEXT_LANEID);
	const SKDIROperand size = skd_lower_simd_input(simd, SKD_IR_CONTEXT_SIMDGROUPSIZE);
	const SKDIROperand zero = skd_lower_simd_word(0);
	SKDIROperand low = zero;
	SKDIROperand span = size;
	if (skd_slice_length(skd_ir_operands(inst)) == 3) {
		const SKDUint32 cluster = skd_ir_index(inst, 2);
		const SKDIROperand mask = skd_lower_simd_word(~(cluster - 1));
		low = skd_lower_simd_apply(simd, SKD_IR_BAND, &SKD_TYPE_U32, lane, mask);
		span = skd_lower_simd_word(cluster);
	}
	if (mode != SKD_IR_SCAN_REDUCE) {
		span = skd_lower_simd_apply(simd, SKD_IR_ISUB, &SKD_TYPE_U32, lane, low);
	}
	if (mode == SKD_IR_SCAN_INCLUSIVE) {
		span = skd_lower_simd_apply(simd, SKD_IR_IADD, &SKD_TYPE_U32, span, skd_lower_simd_word(1));
	}
	SKDVec(SKDIRSlot)* const out = simd->into;
	SKDVec(SKDIRSlot) slots = skd_acquire_scratch_vec(ctx, SKDIRSlot, 24);
	const SKDIRValue carried = skd_ir_edit_reserve(editor, 4);
	const SKDIROperand j = skd_ir_value(carried);
	const SKDIROperand sum = skd_ir_value(carried + 1);
	const SKDIROperand js[2] = { zero, skd_ir_value(carried + 2) };
	const SKDIROperand sums[2] = { identity, skd_ir_value(carried + 3) };
	const SKDIROperand edge = skd_ir_literal(0);
	simd->into = &slots;
	skd_lower_simd_place(simd, carried, SKD_IR_PHI, &SKD_TYPE_U32, js, 2);
	skd_lower_simd_place(simd, carried + 1, SKD_IR_PHI, type, sums, 2);
	const SKDIROperand more =
		skd_lower_simd_make(simd, SKD_IR_ULT, &SKD_TYPE_B32, &SKD_TYPE_U32, j, size);
	const SKDUint32 yes = skd_lower_simd_arm(simd, SKD_IR_YIELD, fast);
	const SKDUint32 no = skd_lower_simd_arm(simd, SKD_IR_BREAK, fast);
	const SKDIROperand arms[3] = { more, skd_ir_literal(yes), skd_ir_literal(no) };
	const SKDIRSlot branch =
		skd_ir_pass_new_inst(pass, SKD_IR_IF, SKD_IR_SCOPE_SIMDGROUP, 0, arms, 3, location);
	skd_vec_push(ctx, slots, branch);
	const SKDIROperand read = skd_lower_simd_apply(simd, SKD_IR_SIMDSHUFFLE, type, x, j);
	const SKDIROperand bit = skd_lower_simd_bit(simd, active, j);
	const SKDIROperand on =
		skd_lower_simd_make(simd, SKD_IR_INE, &SKD_TYPE_B32, &SKD_TYPE_U32, bit, zero);
	const SKDIROperand offset = skd_lower_simd_apply(simd, SKD_IR_ISUB, &SKD_TYPE_U32, j, low);
	const SKDIROperand inside =
		skd_lower_simd_make(simd, SKD_IR_ULT, &SKD_TYPE_B32, &SKD_TYPE_U32, offset, span);
	const SKDIROperand take = skd_lower_simd_apply(simd, SKD_IR_LAND, &SKD_TYPE_B32, on, inside);
	const SKDIROperand combined = skd_lower_simd_apply(simd, join, type, sum, read);
	const SKDIROperand chosen[3] = { take, combined, sum };
	const SKDIROperand step[2] = { j, skd_lower_simd_word(1) };
	skd_lower_simd_place(simd, carried + 3, SKD_IR_SELECT, type, chosen, 3);
	skd_lower_simd_place(simd, carried + 2, SKD_IR_IADD, &SKD_TYPE_U32, step, 2);
	skd_vec_push(ctx, slots, skd_ir_pass_new_inst(pass, SKD_IR_CONTINUE, 0, 0, &edge, 1, location));
	SKDUint32 block_id = 0;
	SKDIRBlock* const body = skd_ir_edit_block(editor, slots, skd_vec_length(slots), &block_id);
	body->fast = fast;
	body->continues = 1;
	body->breaks = 1;
	skd_release_scratch_vec(ctx, slots);
	simd->into = out;
	const SKDIROperand block = skd_ir_literal(block_id);
	const SKDIRSlot loop =
		skd_ir_pass_new_inst(pass, SKD_IR_LOOP, SKD_IR_SCOPE_SIMDGROUP, 0, &block, 1, location);
	skd_vec_push(ctx, *out, loop);
	skd_lower_simd_end(simd, SKD_IR_PHI, sum, SKD_IR_NONE);
}

// Native for: GLSL, SPIR-V, DXIL. Lowered for: AIR
// simdiallequal x -> simdall (all (x == simdbroadcastfirst x)), with ieq, feq, or beq
static void skd_lower_simd_equal(SKDLowerSimd* simd) {
	SKDIRPass* const pass = &simd->pass;
	const SKDIROperand x = skd_lower_simd_arg(simd, 1);
	const SKDType* const type = skd_ir_edit_operand_type(&pass->editor, simd->slot->inst, 1);
	const SKDUint32 lanes = skd_type_lanes(type);
	const SKDIROpcode opcode = skd_ir_opcode(simd->slot->inst);
	const SKDIROpcode compare = SKD_LOWER_SIMD_EQUALS[opcode - SKD_IR_SIMDIALLEQUAL];
	const SKDIROperand first =
		skd_lower_simd_apply(simd, SKD_IR_SIMDBROADCASTFIRST, type, x, SKD_IR_NONE);
	SKDIROperand every = SKD_IR_NONE;
	if (lanes == 1) {
		every = skd_lower_simd_make(simd, compare, &SKD_TYPE_B32, type, x, first);
	} else {
		const SKDType* const tests = skd_lower_intern_vector(pass, SKD_TYPE_B32_.scalar, lanes);
		const SKDIROperand same = skd_lower_simd_make(simd, compare, tests, type, x, first);
		every = skd_lower_simd_apply(simd, SKD_IR_ALL, &SKD_TYPE_B32, same, SKD_IR_NONE);
	}
	skd_lower_simd_end(simd, SKD_IR_SIMDALL, every, SKD_IR_NONE);
}

static SKDIROperand skd_lower_simd_edge(SKDLowerSimd* simd, SKDUint8 edge) {
	if (edge == SKD_LOWER_SIMD_SIZE) {
		return skd_lower_simd_input(simd, SKD_IR_CONTEXT_SIMDGROUPSIZE);
	}
	const SKDIROperand lane = skd_lower_simd_input(simd, SKD_IR_CONTEXT_LANEID);
	return edge == SKD_LOWER_SIMD_LANE
		? lane
		: skd_lower_simd_apply(simd, SKD_IR_IADD, &SKD_TYPE_U32, lane, skd_lower_simd_word(1));
}

// Native for: GLSL, SPIR-V. Lowered for: DXIL, AIR
// input simdgroup_eq_mask -> below (lane + 1) ^ below lane
// input simdgroup_ge_mask -> below size ^ below lane
// input simdgroup_gt_mask -> below size ^ below (lane + 1)
// input simdgroup_le_mask -> below (lane + 1)
// input simdgroup_lt_mask -> below lane
// below n sets the bits of the lanes before n in each word of a ballot.
static void skd_lower_simd_mask(SKDLowerSimd* simd) {
	const SKDUint32 mask = skd_ir_index(simd->slot->inst, 0) - SKD_IR_CONTEXT_SIMDGROUPEQMASK;
	const SKDUint8* const span = SKD_LOWER_SIMD_SPANS[mask];
	if (span[0] == SKD_LOWER_SIMD_ZERO) {
		skd_lower_simd_below(simd, skd_lower_simd_edge(simd, span[1]), true);
		return;
	}
	const SKDIROperand to = skd_lower_simd_below(simd, skd_lower_simd_edge(simd, span[1]), false);
	const SKDIROperand from = skd_lower_simd_below(simd, skd_lower_simd_edge(simd, span[0]), false);
	skd_lower_simd_end(simd, SKD_IR_BXOR, to, from);
}

static void skd_lower_simd_visit_scan(SKDLowerSimd* simd) {
	const SKDIRInst* const inst = simd->slot->inst;
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDUint32 mode = skd_ir_index(inst, 1);
	const SKDBool clustered = skd_slice_length(skd_ir_operands(inst)) == 3;
	const SKDBool summed = opcode <= SKD_IR_SIMDFMUL;
	const SKDBool logical = opcode >= SKD_IR_SIMDLAND;
	const SKDType* const type = skd_ir_edit_type(&simd->pass.editor, skd_ir_result(inst));
	const SKDBool wide = opcode < SKD_IR_SIMDBAND && skd_type_scalar_of(type).bits == 64;
	if ((clustered && skd_lower_simd_has(simd, SKD_LOWER_BIT_SIMDCLUSTERS))
	 || (wide && skd_lower_simd_has(simd, SKD_LOWER_BIT_SIMDWIDE)))
	{
		skd_lower_simd_loop(simd);
	} else if (logical && !clustered && skd_lower_simd_has(simd, SKD_LOWER_BIT_SIMDLOGICAL)) {
		skd_lower_simd_logical(simd);
	} else if (summed && mode == SKD_IR_SCAN_INCLUSIVE
	        && skd_lower_simd_has(simd, SKD_LOWER_BIT_SIMDPREFIX))
	{
		skd_lower_simd_inclusive(simd);
	} else if (!summed && mode != SKD_IR_SCAN_REDUCE
	        && skd_lower_simd_has(simd, SKD_LOWER_BIT_SIMDSCANS))
	{
		skd_lower_simd_loop(simd);
	}
}

static void skd_lower_simd_visit_count(SKDLowerSimd* simd) {
	const SKDIRInst* const inst = simd->slot->inst;
	const SKDIRValue ballot = skd_ir_index(inst, 0);
	const SKDIRInst* const def = skd_ir_value_def(simd->pass.function, ballot);
	const SKDBool same_block = def && skd_ir_opcode(def) == SKD_IR_SIMDBALLOT
	                        && ballot < simd->pass.values && simd->sites[ballot].block == simd->block;
	if (same_block && skd_ir_index(inst, 1) == SKD_IR_SCAN_INCLUSIVE
	 && skd_lower_simd_has(simd, SKD_LOWER_BIT_SIMDPREFIX))
	{
		skd_lower_simd_inclusive(simd);
	} else if (!same_block && skd_lower_simd_has(simd, SKD_LOWER_BIT_SIMDCOUNTS)) {
		skd_lower_simd_count(simd);
	}
}

static void skd_lower_simd_visit(SKDLowerSimd* simd) {
	const SKDIRInst* const inst = simd->slot->inst;
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDBool equal = opcode >= SKD_IR_SIMDIALLEQUAL && opcode <= SKD_IR_SIMDBALLEQUAL;
	const SKDBool moved = opcode >= SKD_IR_SIMDSHUFFLEXOR && opcode <= SKD_IR_SIMDSHUFFLEDOWN;
	if (skd_ir_is_scan(opcode)) {
		skd_lower_simd_visit_scan(simd);
	} else if (opcode == SKD_IR_SIMDBALLOTCOUNT) {
		skd_lower_simd_visit_count(simd);
	} else if (equal && skd_lower_simd_has(simd, SKD_LOWER_BIT_SIMDEQUAL)) {
		skd_lower_simd_equal(simd);
	} else if (moved && skd_lower_simd_has(simd, SKD_LOWER_BIT_SIMDSHUFFLES)) {
		skd_lower_simd_shuffle(simd);
	} else if (opcode == SKD_IR_SIMDROTATE && skd_lower_simd_has(simd, SKD_LOWER_BIT_SIMDROTATE)) {
		skd_lower_simd_shuffle(simd);
	} else if ((opcode == SKD_IR_SIMDBALLOTBIT || opcode == SKD_IR_SIMDINVERSEBALLOT)
	        && skd_lower_simd_has(simd, SKD_LOWER_BIT_SIMDBALLOTS))
	{
		skd_lower_simd_ballot_bit(simd);
	} else if ((opcode == SKD_IR_SIMDBALLOTLSB || opcode == SKD_IR_SIMDBALLOTMSB)
	        && skd_lower_simd_has(simd, SKD_LOWER_BIT_SIMDBALLOTS))
	{
		skd_lower_simd_find(simd);
	} else if (opcode == SKD_IR_INPUT && skd_ir_index(inst, 0) >= SKD_IR_CONTEXT_SIMDGROUPEQMASK
	        && skd_lower_simd_has(simd, SKD_LOWER_BIT_SIMDMASKS))
	{
		skd_lower_simd_mask(simd);
	}
}

static void skd_lower_simd_function(SKDIRPass* pass) {
	SKDContext* const ctx = pass->ctx;
	SKDLowerSimd* const simd = (SKDLowerSimd*)pass;
	const SKDIRBlocks blocks = pass->function->blocks;
	simd->sites = skd_ir_pass_sites(pass);
	for (SKDLength n = skd_slice_length(blocks), i = 0; i < n; i++) {
		SKDIRBlock* const block = skd_slice_load(blocks, i);
		const SKDLength before = pass->changed;
		const SKDLength n_insts = skd_slice_length(block->insts);
		SKDVec(SKDIRSlot) out = skd_acquire_scratch_vec(ctx, SKDIRSlot, n_insts);
		simd->block = block;
		simd->into = &out;
		for (SKDLength at = 0; at < n_insts; at++) {
			SKDIRSlot slot = skd_slice_load(block->insts, at);
			simd->slot = &slot;
			skd_lower_simd_visit(simd);
			skd_vec_push(ctx, out, slot);
		}
		skd_ir_pass_store(pass, block, out, pass->changed != before);
	}
}

typedef struct SKDLowerGroups SKDLowerGroups;

struct SKDLowerGroups {
	SKDIRPass    pass;
	SKDIROperand values[2]; // id and count of the simdgroup in the workgroup
	SKDUint32    counter;   // global index of the workgroup counter
};

static const SKDUint16 SKD_LOWER_SIMD_GROUPS = SKD_IR_PASS_EFFECT_GROUP_ID
                                             | SKD_IR_PASS_EFFECT_GROUP_COUNT;

static void skd_lower_simd_barrier(SKDIRPass* pass, SKDLowerPlace at) {
	const SKDUint32 semantics = SKD_IR_SEMANTICS_ACQUIRE_RELEASE | SKD_IR_SEMANTICS_WORKGROUP;
	const SKDIROperand operands[3] = {
		skd_ir_literal(SKD_IR_SCOPE_WORKGROUP), skd_ir_literal(SKD_IR_SCOPE_WORKGROUP),
		skd_ir_literal(semantics)
	};
	skd_ir_edit_build(&pass->editor, at.block, at.index, SKD_IR_BARRIER, SKD_NULLPTR, 0, operands, 3,
		SKD_NULLPTR);
}

// Native for: GLSL, SPIR-V, AIR, DXIL from 6.10. Lowered for: DXIL before 6.10
// store counter, 0
// barrier
// id = simdbroadcastfirst (atomiciadd counter, lane == simdbroadcastfirst lane ? 1 : 0)
// barrier, then count = load counter, when the count is read
static void skd_lower_simd_id(SKDLowerGroups* groups, SKDUint16 effect) {
	SKDIRPass* const pass = &groups->pass;
	SKDIRBlock* const body = skd_ir_body(pass->function);
	const SKDLowerPlace at = { body, skd_ir_count_allocas(body) };
	const SKDType* const u32 = &SKD_TYPE_U32;
	const SKDType* const ref = skd_lower_intern_reference(pass, u32, SKD_SPACE_WORKGROUP);
	const SKDIROperand which = skd_ir_literal(groups->counter);
	const SKDIROperand context = skd_ir_literal(SKD_IR_CONTEXT_LANEID);
	const SKDIROperand counter = skd_lower_insert(pass, at, SKD_IR_GLOBAL, ref, &which, 1);
	const SKDIROperand stored[2] = { counter, skd_ir_literal_of(u32, 0) };
	skd_ir_edit_build(&pass->editor, body, at.index, SKD_IR_STORE, SKD_NULLPTR, 0, stored, 2,
		SKD_NULLPTR);
	skd_lower_simd_barrier(pass, at);
	const SKDIROperand lane = skd_lower_insert(pass, at, SKD_IR_INPUT, u32, &context, 1);
	const SKDIROperand first = skd_lower_insert(pass, at, SKD_IR_SIMDBROADCASTFIRST, u32, &lane, 1);
	const SKDIROperand pair[3] = { skd_lower_named(pass, u32), lane, first };
	const SKDIROperand leads = skd_lower_insert(pass, at, SKD_IR_IEQ, &SKD_TYPE_B32, pair, 3);
	const SKDIROperand picks[3] = { leads, skd_ir_literal_of(u32, 1), skd_ir_literal_of(u32, 0) };
	const SKDIROperand step = skd_lower_insert(pass, at, SKD_IR_SELECT, u32, picks, 3);
	const SKDIROperand added[4] = {
		counter, step, skd_ir_literal(SKD_IR_SCOPE_WORKGROUP), skd_ir_literal(0)
	};
	const SKDIROperand old = skd_lower_insert(pass, at, SKD_IR_ATOMICIADD, u32, added, 4);
	groups->values[0] = skd_lower_insert(pass, at, SKD_IR_SIMDBROADCASTFIRST, u32, &old, 1);
	if (effect & SKD_IR_PASS_EFFECT_GROUP_COUNT) {
		skd_lower_simd_barrier(pass, at);
		groups->values[1] = skd_lower_insert(pass, at, SKD_IR_LOAD, u32, &counter, 1);
	} else {
		groups->values[1] = skd_lower_insert(pass, at, SKD_IR_UNDEF, u32, SKD_NULLPTR, 0);
	}
}

static void skd_lower_simd_groups_function(SKDIRPass* pass) {
	static const SKDType* const TYPES[2] = { &SKD_TYPE_U32, &SKD_TYPE_U32 };
	SKDLowerGroups* const groups = (SKDLowerGroups*)pass;
	SKDIRFunction* const fn = pass->function;
	const SKDUint16 effect = pass->effects[pass->function_id];
	if (!(effect & SKD_LOWER_SIMD_GROUPS)) {
		return;
	} else if (fn->stage != SKD_IR_STAGE_NONE) {
		skd_lower_simd_id(groups, effect);
	} else {
		const SKDIRValue first = skd_ir_pass_add_params(pass, TYPES, 2);
		groups->values[0] = skd_ir_value(first);
		groups->values[1] = skd_ir_value(first + 1);
	}
	for skd_slice_each(SKDIRBlock* const, block, fn->blocks) {
		for skd_slice_each(SKDIRSlot, slot, (*block)->insts) {
			SKDIRInst* const inst = slot->inst;
			const SKDIROpcode opcode = skd_ir_opcode(inst);
			const SKDUint32 index = opcode == SKD_IR_INPUT || opcode == SKD_IR_CALL
				? skd_ir_index(inst, 0)
				: 0;
			if (opcode == SKD_IR_INPUT && index == SKD_IR_CONTEXT_SIMDGROUPID) {
				skd_ir_pass_remove(pass, inst, groups->values[0]);
			} else if (opcode == SKD_IR_INPUT && index == SKD_IR_CONTEXT_SIMDGROUPCOUNT) {
				skd_ir_pass_remove(pass, inst, groups->values[1]);
			} else if (opcode == SKD_IR_CALL && (pass->effects[index] & SKD_LOWER_SIMD_GROUPS)) {
				skd_lower_add_args(pass, slot, groups->values, 2);
			}
		}
	}
}

// Number the simdgroups with a counter in workgroup memory in every entry point where their id or
// count is read. Both are passed as parameters to the functions called from it.
static void skd_lower_simd_groups(SKDIRModule* module, SKDContext* ctx) {
	SKDLowerGroups groups;
	SKDIRGlobal counter;
	skd_memory_fill(&groups, 0, sizeof groups);
	skd_memory_fill(&counter, 0, sizeof counter);
	skd_ir_pass_init(&groups.pass, module, ctx);
	groups.pass.concrete = true;
	if (skd_ir_pass_effects(&groups.pass) & SKD_LOWER_SIMD_GROUPS) {
		counter.symbol.name = SKD_STRING("simdgroups");
		counter.symbol.type = &SKD_TYPE_U32;
		counter.storage = SKD_IR_STORAGE_WORKGROUP;
		groups.counter = (SKDUint32)skd_slice_length(module->globals);
		skd_ir_add_globals(module, ctx, &counter, 1);
		skd_ir_pass_run(&groups.pass, skd_lower_simd_groups_function);
	}
	skd_ir_pass_fini(&groups.pass);
}

void skd_lower_simd(SKDIRModule* module, SKDLowerFlags flags, SKDContext* ctx) {
	SKDLowerSimd simd;
	skd_memory_fill(&simd, 0, sizeof simd);
	simd.flags = flags;
	if (skd_lower_has(flags, SKD_LOWER_BIT_SIMDGROUPS)) {
		skd_lower_simd_groups(module, ctx);
	}
	SKDUint64 wants[SKD_IR_OPCODE_WORDS] = { 0 };
	skd_ir_opcodes_add(wants, SKD_IR_SIMDELECT, SKD_IR_SIMDBNE);
	skd_ir_opcodes_add(wants, SKD_IR_INPUT, SKD_IR_INPUT);
	skd_type_intern_vector(&module->types, ctx, SKD_TYPE_U32_.scalar, 4, &simd.ballot);
	skd_ir_pass_apply(&simd.pass, module, ctx, skd_lower_simd_function, wants, true);
}
