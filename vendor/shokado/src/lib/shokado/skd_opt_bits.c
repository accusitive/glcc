#include "skd_opt.h"
#include "skd_context.h"
#include "skd_system.h"
#include "skd_math.h"
#include "skd_type.h"
#include "skd_ir.h"
#include "skd_opt_pass.h"

typedef struct SKDOptBits SKDOptBits;

struct SKDOptBits {
	SKDIRPass   pass;
	SKDUint64*  demanded; // bits of each value something reads, backed by SKDIRPass::scratch
	SKDIRValue* work;     // backed by the same arena as demanded
	SKDBitset   queued;   // backed by the same arena as demanded
	SKDLength   pending;
};

static SKDIRDemand skd_opt_bits_demand(const SKDOptBits* bits, const SKDIRInst* inst) {
	return skd_ir_pass_generic(&bits->pass, inst)
		? SKD_IR_DEMAND_ALL
		: (SKDIRDemand)SKD_IR_OPCODES[skd_ir_opcode(inst)].demand;
}

static SKDUint32 skd_opt_bits_width(const SKDType* type) {
	SKDScalarType lane;
	return skd_type_component(skd_type_underlying(type), &lane) ? lane.bits : 64;
}

static SKDUint64 skd_opt_bits_exponent(SKDUint32 width) {
	const SKDUint32 mantissa = (SKDUint32)skd_float_format(width)->precision - 1;
	return (1ull << (width - 1)) - (1ull << mantissa);
}

static SKDUint64 skd_opt_bits_literal(const SKDOptBits* bits, const SKDIRInst* inst, SKDLength at) {
	return skd_ir_operand_literal(bits->pass.module, bits->pass.function, inst, at).imm;
}

static SKDLength skd_opt_bits_pair(const SKDIRInst* inst, SKDLength i) {
	const SKDLength first = skd_ir_names_type(skd_ir_opcode(inst));
	return i == first ? first + 1 : first;
}

static SKDUint64 skd_opt_bits_other(const SKDOptBits* bits, const SKDIRInst* inst, SKDLength i,
                                    SKDUint64 fallback)
{
	const SKDLength other = skd_opt_bits_pair(inst, i);
	return skd_ir_is_literal_at(inst, other) ? skd_opt_bits_literal(bits, inst, other) : fallback;
}

static SKDBool skd_opt_bits_amount(const SKDOptBits* bits, const SKDIRInst* inst, SKDLength i,
                                   SKDUint32 width, SKDUint32* k)
{
	const SKDBool literal = i == 0 && skd_ir_is_literal_at(inst, 1);
	const SKDUint64 amount = literal ? skd_opt_bits_literal(bits, inst, 1) : width;
	*k = (SKDUint32)amount;
	return amount < width;
}

static SKDBool skd_opt_bits_field(const SKDOptBits* bits, const SKDIRInst* inst, SKDLength at,
                                  SKDUint32 width, SKDUint32* offset, SKDUint64* field)
{
	if (!skd_ir_is_literal_at(inst, at) || !skd_ir_is_literal_at(inst, at + 1)) {
		return false;
	}
	const SKDUint64 start = skd_opt_bits_literal(bits, inst, at);
	const SKDUint64 count = skd_opt_bits_literal(bits, inst, at + 1);
	if (start >= width || count == 0 || count > width - start) {
		return false;
	}
	*offset = (SKDUint32)start;
	*field = (count == 64 ? ~0ull : (1ull << count) - 1) << start;
	return true;
}

static SKDUint64 skd_opt_bits_compare(const SKDOptBits* bits, const SKDIRInst* inst,
                                      SKDIRDemand demand, SKDLength i, SKDUint64 all)
{
	const SKDLength other = skd_opt_bits_pair(inst, i);
	const SKDBool inclusive = demand == SKD_IR_DEMAND_ILEQ || demand == SKD_IR_DEMAND_ULEQ;
	const SKDBool sign = demand == SKD_IR_DEMAND_ILT || demand == SKD_IR_DEMAND_ILEQ;
	if (!skd_ir_is_literal_at(inst, other)) {
		return all;
	}
	const SKDUint64 limit = skd_opt_bits_literal(bits, inst, other);
	const SKDUint64 bound = (limit + (inclusive != (other < i))) & all;
	return (all & ~((bound - 1) & ~bound)) | (sign ? all ^ (all >> 1) : 0);
}

static SKDUint64 skd_opt_bits_multiply(const SKDOptBits* bits, const SKDIRInst* inst, SKDLength i,
                                       SKDUint64 want, SKDUint64 all)
{
	const SKDUint64 c = skd_opt_bits_other(bits, inst, i, 1) & all;
	return c == 0 ? 0 : (~0ull >> skd_clz(want)) >> skd_ctz(c);
}

static SKDUint64 skd_opt_bits_cast(const SKDOptBits* bits, const SKDIRInst* inst,
                                   SKDIRDemand demand, SKDUint64 want, SKDUint64 all)
{
	const SKDIRFunction* const fn = bits->pass.function;
	const SKDType* const source = skd_ir_value_type(fn, skd_ir_index(inst, 1));
	const SKDType* const result = skd_ir_value_type(fn, skd_ir_result(inst));
	SKDScalarType from, to;
	if (!skd_type_component(skd_type_underlying(source), &from)
	 || !skd_type_component(skd_type_underlying(result), &to))
	{
		return all;
	}
	const SKDUint32 kinds = (1u << from.kind | 1u << to.kind) & ~(SKDUint32)SKD_KINDS_INT;
	const SKDBool moves = demand == SKD_IR_DEMAND_BITCAST ? from.bits == to.bits : kinds == 0;
	const SKDUint64 sign = from.kind == SKD_SCALAR_KIND_SINT && (want & ~all) ? all ^ (all >> 1) : 0;
	return moves ? (want & all) | sign : all;
}

static SKDUint64 skd_opt_bits_operand(const SKDOptBits* bits, const SKDIRInst* inst,
                                      SKDIRDemand demand, SKDLength i, SKDUint64 want)
{
	const SKDIRFunction* const fn = bits->pass.function;
	const SKDUint32 width = skd_opt_bits_width(skd_ir_value_type(fn, skd_ir_index(inst, i)));
	const SKDUint64 all = ~0ull >> (64 - width);
	SKDUint32 k = 0;
	SKDUint64 field = 0;
	switch (demand) {
	case SKD_IR_DEMAND_PASS: case SKD_IR_DEMAND_BXOR: return want & all;
	case SKD_IR_DEMAND_SELECT: return i == 0 ? all : want & all;
	case SKD_IR_DEMAND_INDEX:
		return i + 1 == skd_slice_length(skd_ir_operands(inst)) ? all : want & all;
	case SKD_IR_DEMAND_BAND: return want & skd_opt_bits_other(bits, inst, i, all);
	case SKD_IR_DEMAND_BOR: return want & ~skd_opt_bits_other(bits, inst, i, 0);
	case SKD_IR_DEMAND_LOW: return ~0ull >> skd_clz(want);
	case SKD_IR_DEMAND_IMUL: return skd_opt_bits_multiply(bits, inst, i, want, all);
	case SKD_IR_DEMAND_ISHL:
		if (skd_opt_bits_amount(bits, inst, i, width, &k)) {
			return want >> k;
		}
		return i == 0 && !skd_ir_is_literal_at(inst, 1) ? ~0ull >> skd_clz(want) : all;
	case SKD_IR_DEMAND_USHR:
		return skd_opt_bits_amount(bits, inst, i, width, &k) ? (want << k) & all : all;
	case SKD_IR_DEMAND_ISHR:
		return skd_opt_bits_amount(bits, inst, i, width, &k)
			? ((want << k) & all) | (want & ~(all >> k) ? all ^ (all >> 1) : 0)
			: all;
	case SKD_IR_DEMAND_IROTATE:
		if (i != 0 || !skd_ir_is_literal_at(inst, 1)) {
			return all;
		}
		k = (SKDUint32)(skd_opt_bits_literal(bits, inst, 1) & (width - 1));
		return ((want >> k) | (want << ((0u - k) & (width - 1)))) & all;
	case SKD_IR_DEMAND_BREV: return skd_brev(want, width);
	case SKD_IR_DEMAND_BFI:
		if (!skd_opt_bits_field(bits, inst, 2, width, &k, &field)) {
			return all;
		}
		return i == 0 ? want & ~field : (want & field) >> k;
	case SKD_IR_DEMAND_UBFE:
		return skd_opt_bits_field(bits, inst, 1, width, &k, &field) ? (want << k) & field : all;
	case SKD_IR_DEMAND_IBFE:
		return skd_opt_bits_field(bits, inst, 1, width, &k, &field)
			? ((want << k) & field) | (want & ~(field >> k) ? field & ~(field >> 1) : 0)
			: all;
	case SKD_IR_DEMAND_ILT: case SKD_IR_DEMAND_ILEQ: case SKD_IR_DEMAND_ULT:
	case SKD_IR_DEMAND_ULEQ: return skd_opt_bits_compare(bits, inst, demand, i, all);
	case SKD_IR_DEMAND_BITCAST: case SKD_IR_DEMAND_CONVERT:
		return skd_opt_bits_cast(bits, inst, demand, want, all);
	case SKD_IR_DEMAND_CANON: return want & ~skd_opt_bits_exponent(width) ? all : want;
	default: return all;
	}
}

static SKDBool skd_opt_bits_is_root(const SKDOptBits* bits, const SKDIRInst* inst) {
	return skd_ir_effect(inst) != SKD_IR_EFFECT_PURE || skd_ir_pass_results(&bits->pass, inst) != 1;
}

static void skd_opt_bits_read(SKDOptBits* bits, SKDIRValue value, SKDUint64 mask) {
	const SKDIRInst* const source = skd_ir_value_def(bits->pass.function, value);
	if ((bits->demanded[value] & mask) == mask) {
		return;
	}
	bits->demanded[value] |= mask;
	if (source && !skd_opt_bits_is_root(bits, source) && !skd_bitset_test(&bits->queued, value)) {
		skd_bitset_mark(&bits->queued, value);
		bits->work[bits->pending++] = value;
	}
}

static void skd_opt_bits_propagate(SKDOptBits* bits, const SKDIRInst* inst, SKDIRDemand demand) {
	const SKDUint64 want = bits->demanded[skd_ir_result(inst)];
	for skd_slice_enumerate(i, skd_ir_operands(inst)) {
		const SKDIRValue value = skd_ir_index(inst, i);
		if (!skd_ir_is_literal_at(inst, i) && value != SKD_IR_VALUE_NONE) {
			skd_opt_bits_read(bits, value, skd_opt_bits_operand(bits, inst, demand, i, want));
		}
	}
}

static void skd_opt_bits_seed(SKDIRPass* pass, SKDIRBlock* block, SKDLength at) {
	SKDOptBits* const bits = (SKDOptBits*)pass;
	const SKDIRInst* const inst = skd_slice_addr(block->insts, at)->inst;
	if (skd_opt_bits_is_root(bits, inst)) {
		skd_opt_bits_propagate(bits, inst, SKD_IR_DEMAND_ALL);
	}
}

static SKDIROperand skd_opt_bits_bypass(const SKDOptBits* bits, const SKDIRInst* inst,
                                        SKDIRDemand demand, SKDUint64 want)
{
	const SKDIRFunction* const fn = bits->pass.function;
	const SKDType* const type = skd_ir_value_type(fn, skd_ir_result(inst));
	const SKDUint32 width = skd_opt_bits_width(type);
	SKDLength x = 0;
	SKDUint64 same = 0;
	SKDUint64 field = 0;
	SKDUint32 offset = 0;
	switch (demand) {
	// x & c -> x, when c has every bit read
	case SKD_IR_DEMAND_BAND:
		x = skd_ir_is_literal_at(inst, 0);
		same = skd_opt_bits_other(bits, inst, x, 0);
		break;
	// x | c -> x, x ^ c -> x, when c has no bit read
	case SKD_IR_DEMAND_BOR: case SKD_IR_DEMAND_BXOR:
		x = skd_ir_is_literal_at(inst, 0);
		same = ~skd_opt_bits_other(bits, inst, x, ~0ull);
		break;
	// bfi(b, x, o, c) -> b, when no bit of the field is read
	// bfi(b, x, 0, c) -> x, when only bits of the field are read
	case SKD_IR_DEMAND_BFI:
		if (skd_opt_bits_field(bits, inst, 2, width, &offset, &field)) {
			x = (want & field) != 0;
			same = x
				? (offset == 0 ? field : 0)
				: ~field;
		}
		break;
	// ubfe(x, 0, c) -> x, ibfe(x, 0, c) -> x, when only bits of the field are read
	case SKD_IR_DEMAND_IBFE: case SKD_IR_DEMAND_UBFE:
		same = skd_opt_bits_field(bits, inst, 1, width, &offset, &field) && offset == 0 ? field : 0;
		break;
	// -x -> x, |x| -> x, canonicalize(x) -> x, when only exponent bits are read
	case SKD_IR_DEMAND_CANON: same = skd_opt_bits_exponent(width); break;
	default: break;
	}
	if ((want & ~same) || skd_ir_is_literal_at(inst, x)) {
		return SKD_IR_NONE;
	} else if (skd_ir_value_type(fn, skd_ir_index(inst, x)) != type) {
		return SKD_IR_NONE;
	}
	return skd_ir_operand(inst, x);
}

static void skd_opt_bits_rewrite(SKDIRPass* pass, SKDIRBlock* block, SKDLength at) {
	SKDOptBits* const bits = (SKDOptBits*)pass;
	SKDIRSlot* const slot = skd_slice_addr(block->insts, at);
	const SKDIRInst* const inst = slot->inst;
	const SKDIRValue result = skd_ir_result(inst);
	const SKDIRDemand demand = skd_opt_bits_demand(bits, inst);
	const SKDUint64 want = bits->demanded[result];
	const SKDIRValues values = skd_ir_operands(inst);
	SKDBool zeroed = false;
	if (demand == SKD_IR_DEMAND_ALL || want == 0) {
		return;
	}
	const SKDIROperand bypass = skd_opt_bits_bypass(bits, inst, demand, want);
	if (!skd_ir_is_none(bypass)) {
		skd_ir_pass_replace(pass, result, bypass);
		return;
	}
	// f(x) -> f(0), when f reads no bit of x
	SKDIROperand* const operands =
		skd_alloca_array(&pass->stack, SKDIROperand, skd_slice_length(values));
	for skd_slice_enumerate(i, values) {
		const SKDIRValue value = skd_slice_load(values, i);
		const SKDType* const type = skd_ir_value_type(pass->function, value);
		operands[i] = skd_ir_operand(inst, i);
		if (!operands[i].literal && value != SKD_IR_VALUE_NONE
		 && skd_type_underlying(type)->kind == SKD_TYPE_KIND_SCALAR
		 && skd_opt_bits_operand(bits, inst, demand, i, want) == 0)
		{
			operands[i] = skd_ir_literal_of(type, 0);
			zeroed = true;
		}
	}
	if (zeroed) {
		const SKDIROpcode opcode = skd_ir_opcode(inst);
		const SKDUint32 n_operands = (SKDUint32)skd_slice_length(values);
		skd_ir_rebuild(pass->module, pass->ctx, pass->function, slot, opcode, operands, n_operands);
		pass->changed++;
	}
}

static void skd_opt_bits_function(SKDIRPass* pass) {
	SKDContext* const ctx = pass->ctx;
	SKDOptBits* const bits = (SKDOptBits*)pass;
	const SKDAllocator* const allocator = &pass->scratch->allocator;
	bits->demanded = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint64, pass->values, true);
	bits->work = SKD_ALLOC_ARRAY(ctx, allocator, SKDIRValue, pass->values, false);
	skd_bitset_init(ctx, &bits->queued, allocator, pass->values);
	skd_ir_pass_each(pass, skd_opt_bits_seed);
	while (bits->pending != 0) {
		const SKDIRValue value = bits->work[--bits->pending];
		const SKDIRInst* const inst = skd_ir_value_def(pass->function, value);
		skd_bitset_clear(&bits->queued, value);
		skd_opt_bits_propagate(bits, inst, skd_opt_bits_demand(bits, inst));
	}
	skd_ir_pass_each(pass, skd_opt_bits_rewrite);
}

void skd_opt_bits(SKDIRModule* module, SKDLength* changed, SKDContext* ctx) {
	SKDOptBits bits;
	skd_memory_fill(&bits, 0, sizeof bits);
	*changed += skd_ir_pass_apply(&bits.pass, module, ctx, skd_opt_bits_function, SKD_NULLPTR, false);
}
