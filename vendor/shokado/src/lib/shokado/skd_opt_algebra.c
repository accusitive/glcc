#include "skd_opt.h"
#include "skd_context.h"
#include "skd_system.h"
#include "skd_const.h"
#include "skd_math.h"
#include "skd_type.h"
#include "skd_ir.h"
#include "skd_opt_pass.h"

typedef struct SKDOptAlgebra     SKDOptAlgebra;
typedef struct SKDOptAlgebraSite SKDOptAlgebraSite;
typedef struct SKDOptTerm        SKDOptTerm;

struct SKDOptAlgebra {
	SKDIRPass  pass;
	SKDIRSite* sites;
	SKDBitset  scope;
	SKDBitset  invariant;
};

struct SKDOptAlgebraSite {
	SKDIRBlock*    block;
	SKDLength      at;
	SKDIRSlot*     slot;
	SKDIRInst*     inst;
	SKDIRValue     result;
	const SKDType* type;
	SKDUint32      fast;
};

struct SKDOptTerm {
	SKDIROperand   operand;
	const SKDType* type;
};

static SKDOptTerm skd_opt_algebra_value(const SKDOptAlgebra* algebra, SKDIRValue value) {
	return skd_agg(SKDOptTerm){ skd_ir_value(value), skd_ir_edit_type(&algebra->pass.editor, value) };
}

static SKDOptTerm skd_opt_algebra_term(const SKDOptAlgebra* algebra, const SKDIRInst* inst,
                                       SKDLength index)
{
	return skd_agg(SKDOptTerm){
		skd_ir_operand(inst, index),
		skd_ir_edit_operand_type(&algebra->pass.editor, inst, index)
	};
}

static SKDOptTerm skd_opt_algebra_literal(const SKDType* type, SKDUint64 imm) {
	return skd_agg(SKDOptTerm){ skd_ir_literal_of(type, imm), type };
}

static SKDIRInst* skd_opt_algebra_def(const SKDOptAlgebra* algebra, SKDOptTerm term) {
	return term.operand.literal
		? SKD_NULLPTR
		: skd_ir_edit_info(&algebra->pass.editor, term.operand.word)->def;
}

static SKDBool skd_opt_algebra_is_counted(const SKDOptAlgebra* algebra, SKDOptTerm term) {
	return !term.operand.literal && term.operand.word < algebra->pass.values;
}

static SKDUint32 skd_opt_algebra_uses(const SKDOptAlgebra* algebra, SKDOptTerm term) {
	return skd_opt_algebra_is_counted(algebra, term) ? algebra->sites[term.operand.word].uses : 0;
}

static void skd_opt_algebra_add_uses(SKDOptAlgebra* algebra, SKDOptTerm term, SKDUint32 count) {
	if (skd_opt_algebra_is_counted(algebra, term)) {
		algebra->sites[term.operand.word].uses += count;
	}
}

static SKDBool skd_opt_algebra_has_kind(SKDOptTerm term, SKDScalarKind kind) {
	SKDScalarType scalar;
	return skd_type_lane(term.type, &scalar) && scalar.kind == kind;
}

static SKDBool skd_opt_algebra_imm(SKDOptTerm term, SKDUint64* imm) {
	*imm = term.operand.literal ? skd_ir_literal_imm(term.type, term.operand) : 0;
	return term.operand.literal;
}

static SKDBool skd_opt_algebra_splat(const SKDOptAlgebra* algebra, SKDOptTerm term, SKDUint64* imm)
{
	const SKDIRInst* const source = skd_opt_algebra_def(algebra, term);
	if (skd_opt_algebra_imm(term, imm)) {
		return true;
	} else if (!source || skd_ir_opcode(source) != SKD_IR_CONSTRUCT) {
		return false;
	}
	const SKDLength n_parts = skd_slice_length(skd_ir_operands(source));
	if (term.type->kind != SKD_TYPE_KIND_VECTOR || n_parts != skd_type_lanes(term.type)) {
		return false;
	}
	// Splats are recognized by comparing each part with the first.
	const SKDIROperand first = skd_ir_operand(source, 0);
	for (SKDLength i = 1; i < n_parts; i++) {
		if (!skd_ir_operand_equal(skd_ir_operand(source, i), first)) {
			return false;
		}
	}
	return skd_opt_algebra_imm(skd_opt_algebra_term(algebra, source, 0), imm);
}

static SKDBool skd_opt_algebra_is(const SKDOptAlgebra* algebra, SKDOptTerm term, SKDUint64 bits) {
	SKDUint64 imm;
	return skd_opt_algebra_splat(algebra, term, &imm)
	    && skd_const_normalize(term.type, imm) == skd_const_normalize(term.type, bits);
}

static SKDBool skd_opt_algebra_allows(const SKDOptAlgebra* algebra, SKDUint32 fast,
                                      SKDOptTerm other, SKDUint32 wanted)
{
	// The instruction of the operand is changed too. That requires the fast-math flags of both
	// blocks, or just those of the site for a new value from the editor or a literal.
	const SKDIRBlock* const block = skd_opt_algebra_is_counted(algebra, other)
		? algebra->sites[other.operand.word].block
		: SKD_NULLPTR;
	const SKDUint32 other_fast = !block
		? wanted
		: (skd_ir_is_invariant(&algebra->invariant, other.operand.word) ? 0 : skd_ir_block_fast(block));
	return (fast & wanted) == wanted && (other_fast & wanted) == wanted;
}

static void skd_opt_algebra_replace(SKDOptAlgebra* algebra, const SKDOptAlgebraSite* site,
                                    SKDOptTerm with)
{
	if (site->type != with.type) {
		return;
	}
	const SKDOptTerm result = skd_opt_algebra_value(algebra, site->result);
	skd_ir_pass_replace(&algebra->pass, site->result, with.operand);
	// Use counts stay accurate only if every use of the old value is moved onto the new one.
	skd_opt_algebra_add_uses(algebra, with, skd_opt_algebra_uses(algebra, result));
}

static SKDUint32 skd_opt_algebra_operands(SKDOptAlgebra* algebra, SKDIROpcode opcode,
                                          const SKDOptTerm* terms, SKDUint32 n_terms,
                                          SKDIROperand* operands)
{
	const SKDUint32 first = skd_ir_names_type(opcode);
	SKDUint32 wide = 0;
	SKDUint32 type_id = 0;
	for (SKDUint32 i = 0; i < n_terms; i++) {
		operands[first + i] = terms[i].operand;
		wide = skd_type_lanes(terms[i].type) > skd_type_lanes(terms[wide].type) ? i : wide;
	}
	if (first) {
		skd_ir_name_type(algebra->pass.module, algebra->pass.ctx, terms[wide].type, &type_id);
		operands[0] = skd_ir_literal(type_id);
	}
	return first + n_terms;
}

static void skd_opt_algebra_rebuild(SKDOptAlgebra* algebra, const SKDOptAlgebraSite* site,
                                    SKDIROpcode opcode, const SKDOptTerm* with, SKDUint32 n_terms)
{
	SKDIRPass* const pass = &algebra->pass;
	SKDIROperand* const operands = skd_alloca_array(&pass->stack, SKDIROperand, n_terms + 1);
	const SKDUint32 count = skd_opt_algebra_operands(algebra, opcode, with, n_terms, operands);
	skd_ir_rebuild(pass->module, pass->ctx, pass->function, site->slot, opcode, operands, count);
	pass->changed++;
}

static void skd_opt_algebra_build(SKDOptAlgebra* algebra, const SKDOptAlgebraSite* site,
                                  SKDIROpcode opcode, const SKDType* const* types,
                                  SKDUint32 n_results, const SKDOptTerm* terms, SKDUint32 n_terms,
                                  SKDOptTerm* results)
{
	SKDIREditor* const editor = &algebra->pass.editor;
	SKDIRBlock* const block = site->block;
	SKDIROperand* const operands =
		skd_alloca_array(&algebra->pass.stack, SKDIROperand, n_terms + 1);
	SKDIRValue values[2] = { SKD_IR_VALUE_NONE, SKD_IR_VALUE_NONE };
	const SKDUint32 count = skd_opt_algebra_operands(algebra, opcode, terms, n_terms, operands);
	skd_ir_edit_build(editor, block, site->at, opcode, types, n_results, operands, count, values);
	for (SKDUint32 i = 0; i < n_results; i++) {
		results[i] = skd_opt_algebra_value(algebra, values[i]);
	}
}

static SKDOptTerm skd_opt_algebra_insert(SKDOptAlgebra* algebra, const SKDOptAlgebraSite* site,
                                         SKDIROpcode opcode, const SKDOptTerm* terms,
                                         SKDUint32 n_terms)
{
	SKDOptTerm result;
	skd_opt_algebra_build(algebra, site, opcode, &site->type, 1, terms, n_terms, &result);
	return result;
}

static SKDOptTerm skd_opt_algebra_emit(SKDOptAlgebra* algebra, const SKDOptAlgebraSite* site,
                                       SKDIROpcode opcode, SKDOptTerm left, SKDOptTerm right)
{
	const SKDOptTerm terms[2] = { left, right };
	return skd_opt_algebra_insert(algebra, site, opcode, terms, 2);
}

static void skd_opt_algebra_rebuild_binary(SKDOptAlgebra* algebra, const SKDOptAlgebraSite* site,
                                           SKDIROpcode opcode, SKDOptTerm left, SKDOptTerm right)
{
	const SKDOptTerm terms[2] = { left, right };
	skd_opt_algebra_rebuild(algebra, site, opcode, terms, 2);
}

// (x + c1) + c2 -> x + (c1 + c2)
static void skd_opt_algebra_reassociate(SKDOptAlgebra* algebra, const SKDOptAlgebraSite* site) {
	const SKDIROpcode opcode = skd_ir_opcode(site->inst);
	const SKDBool real = opcode == SKD_IR_FADD || opcode == SKD_IR_FMUL;
	const SKDOptTerm left = skd_opt_algebra_term(algebra, site->inst, 0);
	const SKDOptTerm right = skd_opt_algebra_term(algebra, site->inst, 1);
	const SKDIRInst* const source = skd_opt_algebra_def(algebra, left);
	SKDUint64 outer, inner;
	if (!skd_opt_algebra_imm(right, &outer) || !source || skd_ir_opcode(source) != opcode) {
		return;
	} else if (real && !skd_opt_algebra_allows(algebra, site->fast, left, SKD_IR_FAST_ALLOWREASSOC)) {
		return;
	}
	const SKDOptTerm constant = skd_opt_algebra_term(algebra, source, 1);
	const SKDType* const type = constant.type;
	if (!skd_opt_algebra_imm(constant, &inner)) {
		return;
	} else if (real) {
		const SKDFloat32 a = skd_f32_from_bits((SKDUint32)inner);
		const SKDFloat32 b = skd_f32_from_bits((SKDUint32)outer);
		const SKDFloat32 result = opcode == SKD_IR_FADD ? skd_f32_add(a, b) : skd_f32_mul(a, b);
		inner = skd_const_round(type, skd_f32_bits(result));
	} else {
		inner = skd_const_normalize(type, opcode == SKD_IR_IADD ? inner + outer : inner * outer);
	}
	const SKDOptTerm x = skd_opt_algebra_term(algebra, source, 0);
	skd_opt_algebra_add_uses(algebra, x, 1);
	skd_opt_algebra_rebuild_binary(algebra, site, opcode, x, skd_opt_algebra_literal(type, inner));
}

// x / c -> x * (1 / c)
static void skd_opt_algebra_divide(SKDOptAlgebra* algebra, const SKDOptAlgebraSite* site) {
	const SKDOptTerm divisor = skd_opt_algebra_term(algebra, site->inst, 1);
	const SKDType* const type = divisor.type;
	SKDUint64 imm;
	if (!skd_opt_algebra_imm(divisor, &imm)) {
		return;
	}
	const SKDUint32 bits = (SKDUint32)imm;
	const SKDFloat32 value = skd_f32_from_bits(bits);
	if (value == 0.0f || skd_f32_is_nan(bits)) {
		return;
	}
	// Powers of two are the values with a zero significand and a normal exponent.
	const SKDUint32 field = skd_f32_uexp(bits);
	const SKDBool power = skd_f32_mantissa(bits) == 0 && field != 0 && field != SKD_F32_UEXP_MAX;
	const SKDUint64 inverse = skd_const_round(type, skd_f32_bits(skd_f32_div(1.0f, value)));
	const SKDFloat32 reciprocal = skd_f32_from_bits((SKDUint32)inverse);
	if (!power && !(site->fast & SKD_IR_FAST_ALLOWTRANSFORM)) {
		return;
	} else if (reciprocal == 0.0f || !skd_f32_is_finite((SKDUint32)inverse)) {
		return;
	} else if (power && skd_f32_mul(reciprocal, value) != 1.0f) {
		return;
	}
	const SKDOptTerm x = skd_opt_algebra_term(algebra, site->inst, 0);
	const SKDOptTerm factor = skd_opt_algebra_literal(type, inverse);
	skd_opt_algebra_rebuild_binary(algebra, site, SKD_IR_FMUL, x, factor);
}

static SKDBool skd_opt_algebra_log2(SKDUint64 value, SKDUint64* shift) {
	if (value == 0 || (value & (value - 1)) != 0) {
		return false;
	}
	*shift = skd_ctz(value);
	return true;
}

static SKDOptTerm skd_opt_algebra_emit_high(SKDOptAlgebra* algebra, const SKDOptAlgebraSite* site,
                                            SKDIROpcode opcode, const SKDType* type,
                                            SKDUint64 magic, SKDOptTerm x)
{
	const SKDType* const types[2] = { site->type, site->type };
	const SKDUint32 n_lanes = skd_type_lanes(site->type);
	SKDOptTerm operands[2] = { x, skd_opt_algebra_literal(type, magic) };
	SKDOptTerm lanes[4], halves[2];
	for (SKDUint32 i = 0; i < n_lanes; i++) {
		lanes[i] = operands[1];
	}
	if (site->type->kind == SKD_TYPE_KIND_VECTOR) {
		operands[1] = skd_opt_algebra_insert(algebra, site, SKD_IR_CONSTRUCT, lanes, n_lanes);
	}
	skd_opt_algebra_build(algebra, site, opcode, types, 2, operands, 2, halves);
	return halves[1];
}

static SKDOptTerm skd_opt_algebra_emit_shift(SKDOptAlgebra* algebra, const SKDOptAlgebraSite* site,
                                             SKDIROpcode opcode, const SKDType* type,
                                             SKDOptTerm value, SKDUint32 shift)
{
	const SKDOptTerm step = skd_opt_algebra_literal(type, shift);
	return shift == 0 ? value : skd_opt_algebra_emit(algebra, site, opcode, value, step);
}

static void skd_opt_algebra_finish(SKDOptAlgebra* algebra, const SKDOptAlgebraSite* site,
                                   SKDOptTerm quotient)
{
	const SKDOptTerm x = skd_opt_algebra_term(algebra, site->inst, 0);
	const SKDOptTerm d = skd_opt_algebra_term(algebra, site->inst, 1);
	const SKDIROpcode opcode = skd_ir_opcode(site->inst);
	SKDOptTerm rest = quotient;
	if (opcode == SKD_IR_UREM || opcode == SKD_IR_IREM) {
		const SKDOptTerm product = skd_opt_algebra_emit(algebra, site, SKD_IR_IMUL, quotient, d);
		rest = skd_opt_algebra_emit(algebra, site, SKD_IR_ISUB, x, product);
	}
	skd_opt_algebra_replace(algebra, site, rest);
}

// x / d -> mulhi(x, m) >> s
// x / d -> (((x - t) >> 1) + t) >> s, t = mulhi(x, m)
static void skd_opt_algebra_divide_magic_u(SKDOptAlgebra* algebra, const SKDOptAlgebraSite* site,
                                           SKDUint64 divisor)
{
	const SKDOptTerm x = skd_opt_algebra_term(algebra, site->inst, 0);
	const SKDType* const type = skd_opt_algebra_term(algebra, site->inst, 1).type;
	if (skd_type_scalar_of(site->type).bits != 32 || divisor < 3 || divisor > 0xffffffffu) {
		return;
	}
	const SKDUint32 length = 64 - skd_clz(divisor - 1);
	const SKDUint64 power = 1ull << (32 + length - 1);
	const SKDUint64 candidate = (power + divisor - 1) / divisor;
	const SKDUint64 error = candidate * divisor - power;
	const SKDUint64 wide = (1ull << 32) * ((1ull << length) - divisor) / divisor;
	const SKDBool simple = candidate < (1ull << 32) && error <= (power >> 32);
	const SKDUint32 shift = length - 1;
	const SKDUint32 magic = (SKDUint32)(simple ? candidate : wide + 1);
	const SKDOptTerm one = skd_opt_algebra_literal(type, 1);
	SKDOptTerm q = skd_opt_algebra_emit_high(algebra, site, SKD_IR_UMULE, type, magic, x);
	if (!simple) {
		const SKDOptTerm gap = skd_opt_algebra_emit(algebra, site, SKD_IR_ISUB, x, q);
		const SKDOptTerm half = skd_opt_algebra_emit(algebra, site, SKD_IR_USHR, gap, one);
		q = skd_opt_algebra_emit(algebra, site, SKD_IR_IADD, half, q);
	}
	q = skd_opt_algebra_emit_shift(algebra, site, SKD_IR_USHR, type, q, shift);
	skd_opt_algebra_finish(algebra, site, q);
}

// x / d -> q - (q >> 31), q = (imulhi(x, M) +- x) >> s
static void skd_opt_algebra_divide_magic_s(SKDOptAlgebra* algebra, const SKDOptAlgebraSite* site,
                                           SKDSint64 divisor)
{
	const SKDOptTerm x = skd_opt_algebra_term(algebra, site->inst, 0);
	const SKDType* const type = skd_opt_algebra_term(algebra, site->inst, 1).type;
	if (skd_type_scalar_of(site->type).bits != 32 || divisor < -0x7fffffffll
	 || divisor > 0x7fffffffll)
	{
		return;
	}
	const SKDUint32 high = 0x80000000u;
	const SKDUint32 absolute = divisor < 0 ? 0u - (SKDUint32)divisor : (SKDUint32)divisor;
	const SKDUint32 bound = high + ((SKDUint32)divisor >> 31);
	const SKDUint32 limit = bound - 1 - bound % absolute;
	SKDUint32 q1 = high / limit;
	SKDUint32 r1 = high - q1 * limit;
	SKDUint32 q2 = high / absolute;
	SKDUint32 r2 = high - q2 * absolute;
	SKDUint32 delta = 0;
	SKDUint32 p = 31;
	do {
		p++;
		q1 = 2 * q1 + (2 * r1 >= limit);
		r1 = 2 * r1 - (2 * r1 >= limit ? limit : 0);
		q2 = 2 * q2 + (2 * r2 >= absolute);
		r2 = 2 * r2 - (2 * r2 >= absolute ? absolute : 0);
		delta = absolute - r2;
	} while (q1 < delta || (q1 == delta && r1 == 0));
	const SKDSint32 magic = (SKDSint32)(divisor < 0 ? 0u - (q2 + 1) : q2 + 1);
	const SKDUint32 shift = p - 32;
	const SKDUint64 bits = skd_const_normalize(type, (SKDUint64)magic);
	const SKDOptTerm top = skd_opt_algebra_literal(type, 31);
	// After the shift, q >> 31 is -1 for a negative q. Subtracting it rounds the quotient toward
	// zero.
	SKDOptTerm q = skd_opt_algebra_emit_high(algebra, site, SKD_IR_IMULE, type, bits, x);
	// Signs of M and d differ when the true magic number did not fit.
	if (divisor > 0 && magic < 0) {
		q = skd_opt_algebra_emit(algebra, site, SKD_IR_IADD, q, x);
	} else if (divisor < 0 && magic > 0) {
		q = skd_opt_algebra_emit(algebra, site, SKD_IR_ISUB, q, x);
	}
	q = skd_opt_algebra_emit_shift(algebra, site, SKD_IR_ISHR, type, q, shift);
	const SKDOptTerm sign = skd_opt_algebra_emit(algebra, site, SKD_IR_ISHR, q, top);
	skd_opt_algebra_finish(algebra, site, skd_opt_algebra_emit(algebra, site, SKD_IR_ISUB, q, sign));
}

// x / 2^k -> x >> k, x % 2^k -> x & (2^k - 1)
static void skd_opt_algebra_shift(SKDOptAlgebra* algebra, const SKDOptAlgebraSite* site) {
	const SKDOptTerm divisor = skd_opt_algebra_term(algebra, site->inst, 1);
	SKDUint64 imm;
	SKDUint64 shift = 0;
	if (!skd_opt_algebra_imm(divisor, &imm)) {
		return;
	} else if (!skd_opt_algebra_log2(imm, &shift)) {
		skd_opt_algebra_divide_magic_u(algebra, site, imm);
		return;
	}
	const SKDOptTerm x = skd_opt_algebra_term(algebra, site->inst, 0);
	if (skd_ir_opcode(site->inst) == SKD_IR_UDIV) {
		const SKDOptTerm step = skd_opt_algebra_literal(divisor.type, shift);
		skd_opt_algebra_rebuild_binary(algebra, site, SKD_IR_USHR, x, step);
	} else {
		const SKDOptTerm mask = skd_opt_algebra_literal(divisor.type, imm - 1);
		skd_opt_algebra_rebuild_binary(algebra, site, SKD_IR_BAND, x, mask);
	}
}

static void skd_opt_algebra_shift_signed(SKDOptAlgebra* algebra, const SKDOptAlgebraSite* site) {
	const SKDBool remainder = skd_ir_opcode(site->inst) == SKD_IR_IREM;
	const SKDOptTerm x = skd_opt_algebra_term(algebra, site->inst, 0);
	const SKDOptTerm divisor = skd_opt_algebra_term(algebra, site->inst, 1);
	const SKDType* const type = divisor.type;
	const SKDScalarType scalar = skd_type_scalar_of(site->type);
	SKDUint64 imm;
	SKDUint64 shift = 0;
	if (!skd_opt_algebra_imm(divisor, &imm)) {
		return;
	}
	const SKDBool negative = (SKDSint64)imm < 0;
	const SKDUint64 magnitude = negative ? 0 - imm : imm;
	if (magnitude != 0 && !skd_opt_algebra_log2(magnitude, &shift)) {
		skd_opt_algebra_divide_magic_s(algebra, site, (SKDSint64)imm);
		return;
	} else if (shift == 0) {
		return;
	}
	// Division truncates toward zero. A right shift is a floor instead. The remainder by -2^k is the
	// same as the remainder by 2^k with the sign of x.
	const SKDUint64 low = skd_const_normalize(type, magnitude - 1);
	const SKDOptTerm top = skd_opt_algebra_literal(type, scalar.bits - 1);
	const SKDOptTerm mask = skd_opt_algebra_literal(type, low);
	const SKDOptTerm sign = skd_opt_algebra_emit(algebra, site, SKD_IR_ISHR, x, top);
	const SKDOptTerm bias = skd_opt_algebra_emit(algebra, site, SKD_IR_BAND, sign, mask);
	const SKDOptTerm sum = skd_opt_algebra_emit(algebra, site, SKD_IR_IADD, x, bias);
	if (remainder) {
		// x % 2^k -> x - ((x + b) & -2^k), b = (x >> n-1) & (2^k - 1)
		const SKDUint64 bits = skd_const_normalize(type, 0 - magnitude);
		const SKDOptTerm negated = skd_opt_algebra_literal(type, bits);
		const SKDOptTerm part = skd_opt_algebra_emit(algebra, site, SKD_IR_BAND, sum, negated);
		skd_opt_algebra_rebuild_binary(algebra, site, SKD_IR_ISUB, x, part);
	} else if (!negative) {
		// x / 2^k -> (x + b) >> k, b = (x >> n-1) & (2^k - 1)
		const SKDOptTerm step = skd_opt_algebra_literal(type, shift);
		skd_opt_algebra_rebuild_binary(algebra, site, SKD_IR_ISHR, sum, step);
	} else {
		// x / -2^k -> -((x + b) >> k)
		const SKDOptTerm step = skd_opt_algebra_literal(type, shift);
		const SKDOptTerm quotient = skd_opt_algebra_emit(algebra, site, SKD_IR_ISHR, sum, step);
		skd_opt_algebra_rebuild(algebra, site, SKD_IR_INEG, &quotient, 1);
	}
}

typedef struct SKDRuleNode SKDRuleNode;
typedef struct SKDRuleMatch SKDRuleMatch;

enum SKDRuleKind {
	SKD_RULE_END, // end of the operands for the preceding op
	SKD_RULE_OP,
	SKD_RULE_VAR,
	SKD_RULE_INT,
	SKD_RULE_REAL,
	SKD_RULE_LET  // binding of a variable to the value of the next op
};

enum SKDRuleTest {
	SKD_RULE_TEST_NONE,
	SKD_RULE_TEST_ONCE,
	SKD_RULE_TEST_NSZ,
	SKD_RULE_TEST_U2F,
	SKD_RULE_TEST_BOOL,
	SKD_RULE_TEST_WIDTH,
	SKD_RULE_TEST_NONZERO,
	SKD_RULE_TEST_B2F,
	SKD_RULE_TEST_SAME,
	SKD_RULE_TEST_NUMBER,
	SKD_RULE_TEST_CONSTANT,
	SKD_RULE_TEST_CANONICAL
};

enum SKDRuleReal {
	SKD_RULE_REAL_P0,
	SKD_RULE_REAL_N0,
	SKD_RULE_REAL_H,
	SKD_RULE_REAL_P1,
	SKD_RULE_REAL_N1
};

static const SKDUint32 SKD_RULE_REALS[] = {
	0x00000000u, //  0.0
	0x80000000u, // -0.0
	0x3f000000u, //  0.5
	0x3f800000u, //  1.0
	0xbf800000u  // -1.0
};

struct SKDRuleNode {
	SKDUint8  kind;
	SKDUint8  test; // extra test for the matched value
	SKDUint16 code; // opcode, var index, (SKDSint16) int literal, or SKDRuleReal index
};
SKD_STATIC_ASSERT(sizeof(SKDRuleNode) == 4, SKDRuleNode);
SKD_STATIC_ASSERT(SKD_IR_FAST_COUNT <= 8, SKDRuleFast);

// Maximum number of variables or matched literals in one algebra rule.
#define SKD_RULE_VALUES   4
#define SKD_RULE_LITERALS 4

struct SKDRuleMatch {
	SKDOptAlgebra*           algebra;
	const SKDOptAlgebraSite* site;
	const SKDRuleNode*       replace;
	SKDOptTerm               values[SKD_RULE_VALUES];
	SKDOptTerm               literals[SKD_RULE_LITERALS];
	SKDLength                n_literals; // count of matched literals
	SKDUint32                fast;       // fast-math flags required on every matched block
	SKDUint32                bound;
	SKDUint32                swaps;      // bit per commutative op with swapped operands
	SKDUint32                turns;
	SKDUint32                turn;       // count of commutative ops matched so far
};

static SKDBool skd_rule_number(const SKDOptAlgebra* algebra, SKDOptTerm term, SKDBool deep) {
	const SKDIRInst* const source = skd_opt_algebra_def(algebra, term);
	const SKDIROpcode opcode = source ? skd_ir_opcode(source) : SKD_IR_NOP;
	SKDUint64 imm;
	if (skd_opt_algebra_imm(term, &imm)) {
		return !skd_f32_is_nan((SKDUint32)imm);
	} else if (opcode == SKD_IR_CONVERT) {
		const SKDOptTerm from = skd_opt_algebra_term(algebra, source, 1);
		return skd_opt_algebra_has_kind(from, SKD_SCALAR_KIND_SINT)
		    || skd_opt_algebra_has_kind(from, SKD_SCALAR_KIND_UINT);
	} else if (!deep || opcode != SKD_IR_SELECT) {
		return false;
	}
	const SKDOptTerm yes = skd_opt_algebra_term(algebra, source, 1);
	const SKDOptTerm no = skd_opt_algebra_term(algebra, source, 2);
	return skd_rule_number(algebra, yes, false) && skd_rule_number(algebra, no, false);
}

static SKDBool skd_rule_test(const SKDRuleMatch* match, SKDUint8 test, SKDOptTerm term) {
	const SKDOptAlgebra* const algebra = match->algebra;
	const SKDIRInst* const source = skd_opt_algebra_def(algebra, term);
	const SKDIROpcode opcode = source ? skd_ir_opcode(source) : SKD_IR_NOP;
	SKDUint64 imm;
	switch (test) {
	case SKD_RULE_TEST_ONCE: return skd_opt_algebra_uses(algebra, term) == 1;
	case SKD_RULE_TEST_NSZ:
		return skd_opt_algebra_allows(algebra, match->site->fast, term, SKD_IR_FAST_NOSIGNEDZERO);
	case SKD_RULE_TEST_U2F: {
		if (!skd_opt_algebra_has_kind(term, SKD_SCALAR_KIND_FLOAT) || !source) {
			return false;
		}
		const SKDOptTerm from = skd_opt_algebra_term(algebra, source, 1);
		return skd_opt_algebra_has_kind(from, SKD_SCALAR_KIND_UINT);
	}
	case SKD_RULE_TEST_BOOL: return skd_opt_algebra_has_kind(term, SKD_SCALAR_KIND_BOOL);
	case SKD_RULE_TEST_WIDTH:
		return skd_opt_algebra_is(algebra, term, skd_type_scalar_of(match->site->type).bits);
	case SKD_RULE_TEST_NONZERO: return skd_opt_algebra_imm(term, &imm) && imm != 0;
	case SKD_RULE_TEST_B2F: return skd_opt_algebra_has_kind(term, SKD_SCALAR_KIND_FLOAT);
	case SKD_RULE_TEST_SAME: return term.type == match->site->type;
	case SKD_RULE_TEST_NUMBER: return skd_rule_number(algebra, term, true);
	case SKD_RULE_TEST_CONSTANT: return term.operand.literal;
	case SKD_RULE_TEST_CANONICAL:
		return SKD_IR_OPCODES[opcode].effect == SKD_IR_EFFECT_PURE
		    && SKD_IR_OPCODES[opcode].kinds == SKD_KINDS_FLOAT;
	default: return true;
	}
}

#define SKD_RULE_ANY      SKD_IR_OPCODE_COUNT
#define SKD_RULE_CONSTANT SKD_IR_CONSTRUCT

enum {
#define SKD(name, text, commutes, ...) SKD_COMMUTES_##name = (commutes),
#include "tab/ir_opcode.inl"
};

#define IF(test, name, ...) \
	{ SKD_RULE_OP, SKD_RULE_TEST_##test, SKD_IR_##name }, __VA_ARGS__, \
	{ SKD_RULE_END, SKD_RULE_TEST_NONE, 0 }
#define OP(name, ...) IF(NONE, name, __VA_ARGS__)
#define LET(var, ...) { SKD_RULE_LET, SKD_RULE_TEST_NONE, (var) }, __VA_ARGS__
#define IS(test, var) { SKD_RULE_VAR, SKD_RULE_TEST_##test, (var) }
#define A IS(NONE, 0)
#define B IS(NONE, 1)
#define C IS(NONE, 2)
#define D IS(NONE, 3)
#define N(bits) { SKD_RULE_INT, SKD_RULE_TEST_NONE, (SKDUint16)(bits) }
#define F(name) { SKD_RULE_REAL, SKD_RULE_TEST_NONE, SKD_RULE_REAL_##name }
#define B2F(a) IF(B2F, SELECT, a, F(P1), F(P0))
#define ANY          SKD_RULE_ANY
#define IMM          SKD_RULE_CONSTANT
#define O(op)        SKD_IR_##op
#define INEXACT      SKD_IR_FAST_ALLOWREASSOC
#define CONTRACT     SKD_IR_FAST_ALLOWCONTRACT
#define NONANS       SKD_IR_FAST_NONANS
#define NOINFS       SKD_IR_FAST_NOINFS
#define NOSIGNEDZERO SKD_IR_FAST_NOSIGNEDZERO
#define R(w0, w1, turns, search, replace, fast) \
	{ (fast), (turns), (w0) }, { 0, 0, (w1) }, search, replace,
#define FLIP(x, y, fast) \
	R(O(x), ANY, SKD_COMMUTES_##x, OP(LNOT, IF(ONCE, x, A, B)), OP(y, A, B), fast) \
	R(O(y), ANY, SKD_COMMUTES_##y, OP(LNOT, IF(ONCE, y, A, B)), OP(x, A, B), fast)
#define NUMBERS(x, y) \
	R(O(x), ANY, SKD_COMMUTES_##x, OP(LNOT, IF(ONCE, x, IS(NUMBER, 0), IS(NUMBER, 1))), \
		OP(y, A, B), 0) \
	R(O(y), ANY, SKD_COMMUTES_##y, OP(LNOT, IF(ONCE, y, IS(NUMBER, 0), IS(NUMBER, 1))), \
		OP(x, A, B), 0)
#define SPLIT(op) \
	R(ANY, O(SELECT), 0, OP(op, A, OP(SELECT, B, IS(CONSTANT, 2), IS(CONSTANT, 3))), \
		OP(SELECT, B, OP(op, A, C), OP(op, A, D)), 0)
#define CHOOSE(op) \
	R(ANY, O(SELECT), SKD_COMMUTES_##op, \
		OP(op, IS(CONSTANT, 0), OP(SELECT, B, IS(CONSTANT, 2), IS(CONSTANT, 3))), \
		OP(SELECT, B, OP(op, A, C), OP(op, A, D)), 0) \
	R(O(SELECT), ANY, SKD_COMMUTES_##op, \
		OP(op, OP(SELECT, B, IS(CONSTANT, 2), IS(CONSTANT, 3)), IS(CONSTANT, 0)), \
		OP(SELECT, B, OP(op, C, A), OP(op, D, A)), 0)
#define COMPARE(op, self, fast) \
	CHOOSE(op) \
	R(ANY, ANY, SKD_COMMUTES_##op, OP(op, A, A), N(self), fast)
#define PICK(test, first, second, fast) \
	R(O(test), ANY, SKD_COMMUTES_##test, OP(SELECT, OP(test, A, B), A, B), OP(first, A, B), fast) \
	R(O(test), ANY, SKD_COMMUTES_##test, OP(SELECT, OP(test, A, B), B, A), OP(second, A, B), fast)
#define IDEM(op) \
	R(ANY, ANY,   1, OP(op, A, A),                    A, 0) \
	R(ANY, O(op), 2, OP(op, A, LET(1, OP(op, A, C))), B, 0)
#define EXTREMUM(op, other) \
	IDEM(op) \
	R(ANY, O(other), 2, OP(op, A, OP(other, A, B)), A, 0)

#define SKD(op, ...) static const SKDRuleNode SKD_OPT_ALGEBRA_RULES_##op[] = { __VA_ARGS__ };
#include "tab/opt_algebra.inl"

static SKDLength skd_opt_algebra_rules(SKDIROpcode opcode, const SKDRuleNode** nodes) {
	switch (opcode) {
#define SKD(op, ...) \
	case SKD_IR_##op: *nodes = SKD_OPT_ALGEBRA_RULES_##op; \
		return SKD_COUNTOF(SKD_OPT_ALGEBRA_RULES_##op);
#include "tab/opt_algebra.inl"
	default: *nodes = SKD_NULLPTR; return 0;
	}
}

#undef IF
#undef OP
#undef LET
#undef IS
#undef A
#undef B
#undef C
#undef D
#undef N
#undef F
#undef B2F
#undef ANY
#undef IMM
#undef O
#undef INEXACT
#undef CONTRACT
#undef NONANS
#undef NOINFS
#undef NOSIGNEDZERO
#undef R
#undef FLIP
#undef NUMBERS
#undef SPLIT
#undef CHOOSE
#undef COMPARE
#undef PICK
#undef IDEM
#undef EXTREMUM

static SKDLength skd_rule_skip(const SKDRuleNode* nodes, SKDLength cursor) {
	SKDLength depth = 0;
	while (nodes[cursor].kind == SKD_RULE_LET) {
		cursor++;
	}
	do {
		depth += nodes[cursor].kind == SKD_RULE_OP;
		depth -= nodes[cursor].kind == SKD_RULE_END;
		cursor++;
	} while (depth != 0);
	return cursor;
}

static SKDLength skd_rule_arity(const SKDRuleNode* nodes, SKDLength cursor) {
	SKDLength n_operands = 0;
	for (cursor++; nodes[cursor].kind != SKD_RULE_END; n_operands++) {
		cursor = skd_rule_skip(nodes, cursor);
	}
	return n_operands;
}

static SKDUint64 skd_rule_bits(const SKDRuleNode* node) {
	return node->kind == SKD_RULE_REAL
		? (SKDUint64)SKD_RULE_REALS[node->code]
		: (SKDUint64)(SKDSint16)node->code;
}

static SKDBool skd_rule_match_literal(const SKDRuleMatch* match, const SKDRuleNode* node,
                                      SKDOptTerm term)
{
	SKDUint64 imm;
	const SKDUint64 bits = skd_rule_bits(node);
	return node->kind == SKD_RULE_INT
		? skd_opt_algebra_is(match->algebra, term, bits)
		: skd_opt_algebra_splat(match->algebra, term, &imm) && imm == bits;
}

static SKDBool skd_rule_match(SKDRuleMatch* match, const SKDRuleNode* nodes, SKDLength* cursor,
                              SKDOptTerm term);

// The type a conversion names comes before the operands a rule matches.
static SKDBool skd_rule_match_op(SKDRuleMatch* match, const SKDRuleNode* nodes, SKDLength* cursor,
                                 SKDOptTerm term)
{
	const SKDRuleNode* const node = &nodes[*cursor - 1];
	const SKDIRInst* const source = skd_opt_algebra_def(match->algebra, term);
	if (!source || skd_ir_opcode(source) != node->code
	 || !skd_opt_algebra_allows(match->algebra, match->site->fast, term, match->fast)
	 || !skd_rule_test(match, node->test, term))
	{
		return false;
	}
	const SKDLength n = skd_slice_length(skd_ir_operands(source));
	SKDBool swap = false;
	if (SKD_IR_OPCODES[(SKDIROpcode)node->code].commutes) {
		match->turn++;
		swap = ((match->swaps >> (match->turns - match->turn)) & 1) != 0;
	}
	for (SKDLength first = skd_ir_names_type(node->code), i = first; i < n; i++) {
		const SKDOptTerm operand =
			skd_opt_algebra_term(match->algebra, source, swap ? n - 1 - i + first : i);
		if (nodes[*cursor].kind == SKD_RULE_END || !skd_rule_match(match, nodes, cursor, operand)) {
			return false;
		}
	}
	return nodes[(*cursor)++].kind == SKD_RULE_END;
}

static SKDBool skd_rule_match(SKDRuleMatch* match, const SKDRuleNode* nodes, SKDLength* cursor,
                              SKDOptTerm term)
{
	const SKDRuleNode* const node = &nodes[(*cursor)++];
	switch (node->kind) {
	case SKD_RULE_VAR: case SKD_RULE_LET:
		if (!((match->bound >> node->code) & 1)) {
			match->bound |= 1u << node->code;
			match->values[node->code] = term;
		} else if (!skd_ir_operand_equal(match->values[node->code].operand, term.operand)) {
			return false;
		}
		return node->kind == SKD_RULE_LET
			? skd_rule_match(match, nodes, cursor, term)
			: skd_rule_test(match, node->test, term);
	case SKD_RULE_INT: case SKD_RULE_REAL:
		if (!skd_rule_match_literal(match, node, term)) {
			return false;
		}
		match->literals[match->n_literals++] = term;
		return true;
	default:
		return skd_rule_match_op(match, nodes, cursor, term);
	}
}

static SKDBool skd_rule_reuse(const SKDRuleMatch* match, const SKDRuleNode* node, SKDBool inner,
                              SKDOptTerm* term)
{
	for (SKDLength n = match->n_literals, i = 0; i < n; i++) {
		const SKDOptTerm literal = match->literals[i];
		if ((literal.type == match->site->type || (inner && literal.type->kind == SKD_TYPE_KIND_SCALAR))
		 && skd_rule_match_literal(match, node, literal))
		{
			*term = literal;
			return true;
		}
	}
	return false;
}

static SKDBool skd_rule_fits(const SKDRuleMatch* match, const SKDRuleNode* nodes, SKDLength cursor)
{
	const SKDRuleNode* const node = &nodes[cursor];
	const SKDType* const site = match->site->type;
	SKDOptTerm term;
	if (node->kind == SKD_RULE_INT || node->kind == SKD_RULE_REAL) {
		return skd_rule_reuse(match, node, cursor != 0, &term) || site->kind == SKD_TYPE_KIND_SCALAR;
	} else if (node->kind == SKD_RULE_VAR) {
		return cursor != 0 || match->values[node->code].type == site;
	}
	const SKDIROpcode opcode = (SKDIROpcode)node->code;
	const SKDBool unary = SKD_IR_OPCODES[opcode].most == 1 && !skd_ir_names_type(opcode);
	for (cursor++; nodes[cursor].kind != SKD_RULE_END; cursor = skd_rule_skip(nodes, cursor)) {
		const SKDRuleNode* const child = &nodes[cursor];
		if (!skd_rule_fits(match, nodes, cursor)) {
			return false;
		} else if (unary && child->kind == SKD_RULE_VAR && match->values[child->code].type != site) {
			return false;
		}
	}
	return true;
}

static SKDOptTerm skd_rule_build_value(SKDRuleMatch* match, const SKDRuleNode* nodes,
                                       SKDLength* cursor)
{
	SKDOptAlgebra* const algebra = match->algebra;
	const SKDOptAlgebraSite* const site = match->site;
	const SKDRuleNode* const node = &nodes[*cursor];
	SKDArray(SKDOptTerm, SKD_RULE_VALUES) operands;
	SKDOptTerm term;
	SKDLength inner = *cursor + 1;
	*cursor = skd_rule_skip(nodes, *cursor);
	if (node->kind == SKD_RULE_VAR) {
		skd_opt_algebra_add_uses(algebra, match->values[node->code], 1);
		return match->values[node->code];
	} else if (node->kind != SKD_RULE_OP) {
		const SKDUint64 bits = skd_rule_bits(node);
		const SKDUint64 imm = node->kind == SKD_RULE_REAL ? skd_const_round(site->type, bits) : bits;
		return skd_rule_reuse(match, node, true, &term)
			? term
			: skd_opt_algebra_literal(site->type, imm);
	}
	skd_array_init(operands);
	while (nodes[inner].kind != SKD_RULE_END) {
		skd_array_push(operands, skd_rule_build_value(match, nodes, &inner));
	}
	const SKDIROpcode opcode = (SKDIROpcode)node->code;
	const SKDOptTerm* const terms = skd_array_begin(operands);
	return skd_opt_algebra_insert(algebra, site, opcode, terms, skd_array_length(operands));
}

static SKDBool skd_rule_has_operand(const SKDIRInst* inst, SKDIROperand operand) {
	for skd_slice_enumerate(i, skd_ir_operands(inst)) {
		if (skd_ir_operand_equal(skd_ir_operand(inst, i), operand)) {
			return true;
		}
	}
	return false;
}

static void skd_rule_apply(SKDRuleMatch* match) {
	SKDOptAlgebra* const algebra = match->algebra;
	const SKDOptAlgebraSite* const site = match->site;
	const SKDRuleNode* const nodes = match->replace;
	const SKDUint8 kind = nodes[0].kind;
	const SKDBool literal = kind == SKD_RULE_INT || kind == SKD_RULE_REAL;
	SKDOptTerm term;
	SKDLength cursor = 0;
	if (kind == SKD_RULE_VAR) {
		skd_opt_algebra_replace(algebra, site, match->values[nodes[0].code]);
	} else if (literal && skd_rule_reuse(match, &nodes[0], false, &term)) {
		skd_opt_algebra_replace(algebra, site, term);
	} else if (literal) {
		const SKDOptTerm result = skd_opt_algebra_value(algebra, site->result);
		const SKDUint64 bits = skd_rule_bits(&nodes[0]);
		const SKDUint64 imm = skd_opt_algebra_has_kind(result, SKD_SCALAR_KIND_FLOAT)
			? bits
			: skd_const_normalize(site->type, bits);
		skd_opt_algebra_replace(algebra, site, skd_opt_algebra_literal(site->type, imm));
	} else if (skd_rule_arity(nodes, 0) <= skd_slice_length(skd_ir_operands(site->inst))) {
		SKDOptTerm operands[SKD_RULE_VALUES];
		SKDUint32 n_operands = 0;
		for (SKDLength at = 1; nodes[at].kind != SKD_RULE_END; n_operands++) {
			const SKDRuleNode* const node = &nodes[at];
			if (node->kind == SKD_RULE_VAR) {
				const SKDOptTerm value = match->values[node->code];
				operands[n_operands] = value;
				at++;
				if (!skd_rule_has_operand(site->inst, value.operand)) {
					skd_opt_algebra_add_uses(algebra, value, 1);
				}
			} else {
				operands[n_operands] = skd_rule_build_value(match, nodes, &at);
			}
		}
		skd_opt_algebra_rebuild(algebra, site, (SKDIROpcode)nodes[0].code, operands, n_operands);
	} else {
		// Roots that need more operands than the site has room for are built new. Uses of the site are
		// then redirected to the new root.
		skd_opt_algebra_replace(algebra, site, skd_rule_build_value(match, nodes, &cursor));
	}
}

static SKDBool skd_rule_wants(const SKDUint16* want, SKDUint16 a, SKDUint16 b) {
	return (want[0] == SKD_RULE_ANY || want[0] == a) && (want[1] == SKD_RULE_ANY || want[1] == b);
}

static SKDUint16 skd_opt_algebra_opcode_at(const SKDOptAlgebra* algebra, const SKDIRInst* inst,
                                           SKDLength index)
{
	if (index >= skd_slice_length(skd_ir_operands(inst))) {
		return SKD_IR_NOP;
	}
	const SKDIROperand operand = skd_ir_operand(inst, index);
	if (operand.literal) {
		return SKD_RULE_CONSTANT;
	}
	const SKDIRInst* const def = skd_ir_edit_info(&algebra->pass.editor, operand.word)->def;
	return def ? (SKDUint16)skd_ir_opcode(def) : (SKDUint16)SKD_IR_NOP;
}

static SKDBool skd_opt_algebra_rules_find(SKDOptAlgebra* algebra, const SKDOptAlgebraSite* site,
                                          SKDRuleMatch* match)
{
	const SKDIROpcode opcode = skd_ir_opcode(site->inst);
	const SKDOptTerm root = skd_opt_algebra_value(algebra, site->result);
	const SKDIRInst* const source = skd_opt_algebra_def(algebra, root);
	const SKDLength first = skd_ir_names_type(opcode);
	const SKDUint16 a = skd_opt_algebra_opcode_at(algebra, source, first);
	const SKDUint16 b = skd_opt_algebra_opcode_at(algebra, source, first + 1);
	const SKDBool commutes = SKD_IR_OPCODES[opcode].commutes;
	const SKDRuleNode* nodes = SKD_NULLPTR;
	match->algebra = algebra;
	match->site = site;
	for (SKDLength n = skd_opt_algebra_rules(opcode, &nodes), at = 0; at < n;) {
		const SKDUint32 fast = nodes[at].kind;
		const SKDUint32 turns = nodes[at].test;
		const SKDUint16 want[2] = { nodes[at].code, nodes[at + 1].code };
		const SKDLength search = at + 2;
		const SKDLength replace = skd_rule_skip(nodes, search);
		at = skd_rule_skip(nodes, replace);
		if (!skd_rule_wants(want, a, b) && !(commutes && skd_rule_wants(want, b, a))) {
			continue;
		}
		match->replace = nodes + replace;
		match->fast = fast;
		match->turns = turns;
		for (SKDUint32 m = 1u << turns, j = 0; j < m; j += 1u << (turns - match->turn)) {
			SKDLength cursor = 0;
			match->n_literals = 0;
			match->bound = 0;
			match->swaps = j;
			match->turn = 0;
			if (skd_rule_match(match, nodes + search, &cursor, root)
			 && skd_rule_fits(match, match->replace, 0))
			{
				return true;
			}
		}
	}
	return false;
}

static SKDBool skd_opt_algebra_is_lossless(const SKDType* source, const SKDType* target) {
	SKDScalarType from, to;
	if (!skd_type_lane(source, &from) || !skd_type_lane(target, &to)) {
		return false;
	} else if (from.kind == SKD_SCALAR_KIND_BOOL) {
		return false;
	} else if (to.kind == from.kind) {
		return to.bits >= from.bits;
	} else if (to.kind == SKD_SCALAR_KIND_FLOAT) {
		const SKDUint32 precision = skd_float_format(to.bits)->precision;
		return from.bits <= precision;
	}
	return from.kind == SKD_SCALAR_KIND_UINT && to.kind == SKD_SCALAR_KIND_SINT
	    && to.bits > from.bits;
}

// A conversion names the type of its source, which changes with the source.
static void skd_opt_algebra_collapse_chain(SKDOptAlgebra* algebra, const SKDOptAlgebraSite* site) {
	const SKDIROpcode opcode = skd_ir_opcode(site->inst);
	const SKDOptTerm middle = skd_opt_algebra_term(algebra, site->inst, 1);
	const SKDIRInst* const source = skd_opt_algebra_def(algebra, middle);
	if (!source || skd_ir_opcode(source) != opcode) {
		return;
	}
	const SKDOptTerm original = skd_opt_algebra_term(algebra, source, 1);
	if (opcode == SKD_IR_CONVERT && !skd_opt_algebra_is_lossless(original.type, middle.type)) {
		return;
	} else if (original.type == site->type) {
		// B(A(x)) -> x when A loses nothing and B is back to the type of x
		skd_opt_algebra_replace(algebra, site, original);
		return;
	}
	// B(A(x)) -> B(x) when A loses nothing
	skd_opt_algebra_add_uses(algebra, original, 1);
	skd_opt_algebra_rebuild(algebra, site, opcode, &original, 1);
}

static void skd_opt_algebra_compose_shuffle(SKDOptAlgebra* algebra, const SKDOptAlgebraSite* site) {
	const SKDIRInst* const inst = site->inst;
	const SKDUint32 lanes = skd_type_lanes(site->type);
	const SKDOptTerm vector = skd_opt_algebra_term(algebra, inst, 0);
	const SKDIRInst* const source = skd_opt_algebra_def(algebra, vector);
	const SKDBool chained = source && skd_ir_opcode(source) == SKD_IR_SHUFFLE;
	const SKDUint32 inner = chained ? skd_ir_index(source, 1) : 0;
	const SKDUint32 mask = skd_ir_index(inst, 1);
	SKDUint32 identity = 0;
	SKDUint32 composed = 0;
	// The source for each lane is encoded in two bits of the mask.
	for (SKDUint32 i = 0; i < lanes; i++) {
		const SKDUint32 lane = (mask >> (i * 2)) & 3;
		identity |= i << (i * 2);
		composed |= ((inner >> (lane * 2)) & 3) << (i * 2);
	}
	if (chained) {
		// v.abcd.ef -> v.(ef of abcd)
		const SKDOptTerm terms[2] = {
			skd_opt_algebra_term(algebra, source, 0), { skd_ir_literal(composed), &SKD_TYPE_U32 }
		};
		skd_opt_algebra_rebuild(algebra, site, SKD_IR_SHUFFLE, terms, 2);
		skd_opt_algebra_add_uses(algebra, terms[0], 1);
	}
	const SKDIRInst* const now = site->slot->inst;
	if ((skd_ir_index(now, 1) & ((1u << (lanes * 2)) - 1)) == identity) {
		// v.xyzw -> v
		skd_opt_algebra_replace(algebra, site, skd_opt_algebra_term(algebra, now, 0));
	}
}

// insert(insert(v, a, $k), b, $k) -> insert(v, b, $k)
static void skd_opt_algebra_overwrite(SKDOptAlgebra* algebra, const SKDOptAlgebraSite* site) {
	const SKDIRInst* const inst = site->inst;
	SKDOptTerm terms[3] = {
		skd_opt_algebra_term(algebra, inst, 0), skd_opt_algebra_term(algebra, inst, 1),
		skd_opt_algebra_term(algebra, inst, 2)
	};
	const SKDIRInst* source = skd_opt_algebra_def(algebra, terms[0]);
	while (skd_ir_is_literal_at(inst, 2) && source && skd_ir_opcode(source) == SKD_IR_INSERT
	    && skd_ir_is_literal_at(source, 2) && skd_ir_index(source, 2) == skd_ir_index(inst, 2))
	{
		terms[0] = skd_opt_algebra_term(algebra, source, 0);
		skd_opt_algebra_add_uses(algebra, terms[0], 1);
		skd_opt_algebra_rebuild(algebra, site, SKD_IR_INSERT, terms, 3);
		source = skd_opt_algebra_def(algebra, terms[0]);
	}
}

static SKDBool skd_opt_algebra_is_in_scope(const SKDOptAlgebra* algebra, SKDOptTerm term) {
	const SKDIRValue value = term.operand.word;
	if (term.operand.literal) {
		return true;
	}
	return skd_opt_algebra_is_counted(algebra, term) && skd_bitset_test(&algebra->scope, value);
}

static void skd_opt_algebra_simplify_phi(SKDOptAlgebra* algebra, const SKDOptAlgebraSite* site) {
	SKDOptTerm only = { SKD_IR_NONE, SKD_NULLPTR };
	SKDLength n_distinct = 0;
	for skd_slice_enumerate(i, skd_ir_operands(site->inst)) {
		const SKDOptTerm operand = skd_opt_algebra_term(algebra, site->inst, i);
		const SKDBool self = !operand.operand.literal && operand.operand.word == site->result;
		const SKDBool same = skd_ir_operand_equal(operand.operand, only.operand);
		if (!skd_ir_is_none(operand.operand) && !self && !same) {
			only = operand;
			n_distinct++;
		}
	}
	if (n_distinct == 1 && skd_opt_algebra_is_in_scope(algebra, only)) {
		skd_opt_algebra_replace(algebra, site, only);
	}
}

static void skd_opt_algebra_simplify(SKDOptAlgebra* algebra, const SKDOptAlgebraSite* site) {
	SKDRuleMatch match;
	if (skd_opt_algebra_rules_find(algebra, site, &match)) {
		skd_rule_apply(&match);
		return;
	}
	switch (skd_ir_opcode(site->inst)) {
	case SKD_IR_FADD: case SKD_IR_IADD: case SKD_IR_IMUL:
	case SKD_IR_FMUL: skd_opt_algebra_reassociate(algebra, site); break;
	case SKD_IR_FDIV: skd_opt_algebra_divide(algebra, site); break;
	case SKD_IR_UDIV: case SKD_IR_UREM: skd_opt_algebra_shift(algebra, site); break;
	case SKD_IR_IDIV: case SKD_IR_IREM: skd_opt_algebra_shift_signed(algebra, site); break;
	case SKD_IR_CONVERT: case SKD_IR_BITCAST: skd_opt_algebra_collapse_chain(algebra, site); break;
	case SKD_IR_SHUFFLE: skd_opt_algebra_compose_shuffle(algebra, site); break;
	case SKD_IR_INSERT: skd_opt_algebra_overwrite(algebra, site); break;
	case SKD_IR_PHI: skd_opt_algebra_simplify_phi(algebra, site); break;
	default: break;
	}
}

static void skd_opt_algebra_block(SKDOptAlgebra* algebra, SKDIRBlock* block);

static void skd_opt_algebra_insts(SKDIRPass* pass, SKDIRBlock* block) {
	SKDOptAlgebra* const algebra = (SKDOptAlgebra*)pass;
	const SKDIRFunction* const fn = pass->function;
	const SKDUint32 fast = skd_ir_block_fast(block);
	SKDLength insertion = 0;
	for skd_slice_enumerate(at, block->insts) {
		SKDIRSlot* const slot = skd_slice_addr(block->insts, at);
		insertion = at < insertion ? insertion : at + skd_ir_count_phis(block, at);
		// Uses come after defs. Replacement is final.
		skd_ir_pass_rewrite(&algebra->pass, slot);
		SKDIRInst* const inst = slot->inst;
		const SKDIRValue result = skd_ir_result(inst);
		const SKDUint32 n_results = skd_ir_pass_results(pass, inst);
		if (n_results == 1 && (skd_ir_effect(inst) & ~SKD_IR_EFFECT_CONVERGENT) == 0
		 && !skd_ir_pass_generic(pass, inst))
		{
			const SKDType* const type = skd_ir_value_type(fn, result);
			const SKDUint32 inst_fast = skd_ir_is_invariant(&algebra->invariant, result) ? 0 : fast;
			const SKDOptAlgebraSite site = {
				block, insertion, slot, inst, result, type, inst_fast
			};
			skd_opt_algebra_simplify(algebra, &site);
		}
		for (SKDUint32 m = skd_ir_opcode_blocks(skd_ir_opcode(inst)), j = 0; j < m; j++) {
			skd_opt_algebra_block(algebra, skd_ir_block(fn, inst, j));
		}
		skd_bitset_mark_range(&algebra->scope, result, n_results);
	}
}

static void skd_opt_algebra_block(SKDOptAlgebra* algebra, SKDIRBlock* block) {
	const SKDIRFunction* const fn = algebra->pass.function;
	skd_ir_pass_each_block(&algebra->pass, block, skd_opt_algebra_insts);
	for (; block; block = skd_ir_next(fn, block)) {
		for skd_slice_each(const SKDIRSlot, elem, block->insts) {
			const SKDIRInst* const inst = elem->inst;
			const SKDUint32 n_results = skd_ir_pass_results(&algebra->pass, inst);
			skd_bitset_clear_range(&algebra->scope, skd_ir_result(inst), n_results);
		}
	}
}

static void skd_opt_algebra_function(SKDIRPass* pass) {
	SKDContext* const ctx = pass->ctx;
	SKDOptAlgebra* const algebra = (SKDOptAlgebra*)pass;
	const SKDIRFunction* const fn = pass->function;
	SKDIRBlock* const body = skd_ir_body(fn);
	const SKDAllocator* const allocator = &pass->scratch->allocator;
	algebra->sites = skd_ir_pass_sites(pass);
	algebra->invariant = skd_ir_invariant_values(fn, ctx);
	skd_bitset_init(ctx, &algebra->scope, allocator, pass->values);
	for skd_slice_each(const SKDIRValue, arg, fn->args) {
		skd_bitset_mark(&algebra->scope, *arg);
	}
	skd_opt_algebra_block(algebra, body);
	skd_release_scratch_bitset(ctx, &algebra->invariant);
}

void skd_opt_algebra(SKDIRModule* module, SKDLength* changed, SKDContext* ctx) {
	SKDOptAlgebra algebra;
	skd_memory_fill(&algebra, 0, sizeof algebra);
	skd_ir_pass_init(&algebra.pass, module, ctx);
	skd_ir_pass_run(&algebra.pass, skd_opt_algebra_function);
	*changed += algebra.pass.changed;
	skd_ir_pass_fini(&algebra.pass);
}
