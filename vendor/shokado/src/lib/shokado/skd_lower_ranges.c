#include "skd_gen.h"
#include "skd_const.h"
#include "skd_context.h"
#include "skd_type.h"

// Lowering of member and rank, the test of whether a value is one of a domain's values and the
// position of a value among them. Values are worked on as unsigned numbers of 32 or 64 bits, so a
// range is one subtraction and one unsigned comparison whatever the sign of the domain. Floats are
// their bit patterns, with -0 made 0 first, so equal floats are equal numbers. Domains with more
// than SKD_LOWER_SEARCH ranges are searched in halves through constant tables of their lows, spans,
// and positions, with signed lows flipped to sort as unsigned. The optimizer runs this early so
// what it makes is simplified, and code generation runs it for modules never optimized.
//
//   member D, x -> x - low <= high - low                     one range
//                  x - low <= span && mask >> (x - low) & 1    within 32 values
//                  x - a <= b - a || x == c || ...            a few ranges
//   rank D, x   -> x - low                                   one range
//                  x - a2 <= b2 - a2 ? x - (a2 - p2) : ...     a few ranges
//   either      -> p = largest p with lows[p] <= x
//                  x - lows[p] <= spans[p], (x - lows[p]) + positions[p]
//                  lows[p] == x, min p, count - 1 or positions[p]  single values

#define SKD_LOWER_MASK 32

typedef struct SKDLowerRanges SKDLowerRanges;
typedef struct SKDLowerDomain SKDLowerDomain;

struct SKDLowerDomain {
	SKDTypeRange* spans;      // sorted by low, backed by SKDLowerRanges::arena
	SKDLength     n_spans;
	SKDBool       monotonic;  // positions rise with the lows
	SKDBool       singles;    // every range is one value
	SKDUint32     globals[3]; // tables of lows, spans, and positions once made
};

struct SKDLowerRanges {
	SKDLower            lower;
	const SKDType*      domain;
	const SKDType*      word;
	SKDUint64           mask;
	SKDUint64           flip;
	SKDIROperand        x;
	SKDLowerDomain*     current;
	SKDLowerDomain*     domains; // one per named type, made on first use, backed by arena
	SKDArena*           arena;   // a scratch arena of the context
	SKDVec(SKDIRGlobal) tables;  // added to the module after the pass, backed by a scratch arena of the context
};

static const SKDString SKD_LOWER_TABLE_NAMES[] = {
	SKD_STRING_INIT("lows"), SKD_STRING_INIT("spans"), SKD_STRING_INIT("positions")
};

static SKDIROperand skd_lower_ranges_word(const SKDLowerRanges* ranges, SKDUint64 value) {
	return skd_ir_literal_of(ranges->word, value & ranges->mask);
}

static SKDIROperand skd_lower_ranges_test(SKDLowerRanges* ranges, SKDTypeRange span) {
	SKDLower* const lower = &ranges->lower;
	const SKDType* const boolean = &SKD_TYPE_B32;
	const SKDIROperand low = skd_lower_ranges_word(ranges, span.low);
	if (span.low == span.high) {
		return skd_lower_compare(lower, SKD_IR_IEQ, boolean, ranges->word, ranges->x, low);
	}
	const SKDIROperand offset = skd_lower_apply(lower, SKD_IR_ISUB, ranges->word, ranges->x, low);
	const SKDIROperand width = skd_lower_ranges_word(ranges, span.high - span.low);
	return skd_lower_compare(lower, SKD_IR_ULEQ, boolean, ranges->word, offset, width);
}

static SKDIROperand skd_lower_ranges_narrow(SKDLowerRanges* ranges, SKDIROperand value) {
	return skd_type_scalar_of(ranges->word).bits == 64
		? skd_lower_cast(&ranges->lower, SKD_IR_CONVERT, &SKD_TYPE_U32, value, ranges->word)
		: value;
}

static void skd_lower_ranges_mask(SKDLowerRanges* ranges) {
	SKDLower* const lower = &ranges->lower;
	const SKDType* const boolean = &SKD_TYPE_B32;
	const SKDType* const word = ranges->word;
	const SKDLowerDomain* const current = ranges->current;
	const SKDTypeRange first = current->spans[0];
	const SKDUint64 span = current->spans[current->n_spans - 1].high - first.low;
	SKDUint64 mask = 0;
	for (SKDLength n = current->n_spans, i = 0; i < n; i++) {
		const SKDTypeRange range = current->spans[i];
		const SKDUint64 end = (range.high - first.low) & ranges->mask;
		for (SKDUint64 bit = (range.low - first.low) & ranges->mask; bit <= end; bit++) {
			mask |= 1ull << bit;
		}
	}
	const SKDIROperand low = skd_lower_ranges_word(ranges, first.low);
	const SKDIROperand offset = skd_lower_apply(lower, SKD_IR_ISUB, word, ranges->x, low);
	const SKDIROperand width = skd_lower_ranges_word(ranges, span);
	const SKDIROperand inside = skd_lower_compare(lower, SKD_IR_ULEQ, boolean, word, offset, width);
	const SKDIROperand top = skd_lower_ranges_word(ranges, SKD_LOWER_MASK - 1);
	const SKDIROperand amount = skd_lower_apply(lower, SKD_IR_BAND, word, offset, top);
	const SKDIROperand bits = skd_lower_ranges_word(ranges, mask);
	const SKDIROperand shifted = skd_lower_apply(lower, SKD_IR_USHR, word, bits, amount);
	const SKDIROperand one = skd_lower_ranges_word(ranges, 1);
	const SKDIROperand bit = skd_lower_apply(lower, SKD_IR_BAND, word, shifted, one);
	const SKDIROperand zero = skd_lower_ranges_word(ranges, 0);
	const SKDIROperand set = skd_lower_compare(lower, SKD_IR_INE, boolean, word, bit, zero);
	skd_lower_finish(lower, SKD_IR_LAND, inside, set);
}

static void skd_lower_ranges_member(SKDLowerRanges* ranges) {
	SKDLower* const lower = &ranges->lower;
	const SKDLength n_spans = ranges->current->n_spans;
	const SKDTypeRange* const spans = ranges->current->spans;
	SKDIROperand tested[2] = { skd_lower_ranges_test(ranges, spans[0]), SKD_IR_NONE };
	for (SKDLength i = 1; i < n_spans; i++) {
		tested[1] = skd_lower_ranges_test(ranges, spans[i]);
		if (i + 1 < n_spans) {
			tested[0] = skd_lower_apply(lower, SKD_IR_LOR, &SKD_TYPE_B32, tested[0], tested[1]);
		}
	}
	if (n_spans == 1) {
		skd_ir_pass_remove(&lower->pass, lower->slot->inst, tested[0]);
		return;
	}
	skd_lower_finish(lower, SKD_IR_LOR, tested[0], tested[1]);
}

static void skd_lower_ranges_rank(SKDLowerRanges* ranges) {
	SKDLower* const lower = &ranges->lower;
	const SKDType* const word = ranges->word;
	SKDIROperand position = SKD_IR_NONE;
	for (SKDLength n = ranges->current->n_spans, i = 0; i < n; i++) {
		const SKDTypeRange span = ranges->current->spans[i];
		SKDIROperand index = skd_ir_literal(span.position);
		if (span.low != span.high) {
			const SKDIROperand base = skd_lower_ranges_word(ranges, span.low - span.position);
			const SKDIROperand offset = skd_lower_apply(lower, SKD_IR_ISUB, word, ranges->x, base);
			index = skd_lower_ranges_narrow(ranges, offset);
		}
		if (i == 0) {
			position = index;
		} else {
			const SKDIROperand test = skd_lower_ranges_test(ranges, span);
			position = skd_lower_select(lower, &SKD_TYPE_U32, test, index, position);
		}
	}
	skd_ir_pass_remove(&lower->pass, lower->slot->inst, position);
}

static SKDUint32 skd_lower_ranges_size(const SKDLowerRanges* ranges) {
	SKDUint32 size = 1;
	while (size < ranges->current->n_spans) {
		size *= 2;
	}
	return size;
}

static SKDIROperand skd_lower_ranges_read(SKDLowerRanges* ranges, SKDUint32 which,
                                          SKDIROperand index)
{
	SKDLower* const lower = &ranges->lower;
	SKDContext* const ctx = lower->pass.ctx;
	SKDIRModule* const module = lower->pass.module;
	SKDLowerDomain* const cached = ranges->current;
	const SKDLength n_spans = cached->n_spans;
	const SKDUint32 size = skd_lower_ranges_size(ranges);
	const SKDType* const type = which == 2 ? &SKD_TYPE_U32 : ranges->word;
	const SKDType* table = SKD_NULLPTR;
	skd_type_intern_array(&module->types, ctx, type, size, &table);
	if (cached->globals[which] == ~0u) {
		SKDUint64* const data = SKD_ALLOC_ARRAY(ctx, &ranges->arena->allocator, SKDUint64, size, false);
		SKDIRGlobal global;
		for (SKDUint32 i = 0; i < size; i++) {
			const SKDTypeRange span = cached->spans[i < n_spans ? i : n_spans - 1];
			data[i] = which == 0
				? (span.low ^ ranges->flip) & ranges->mask
				: (which == 1 ? (span.high - span.low) & ranges->mask : span.position);
		}
		skd_memory_fill(&global, 0, sizeof global);
		global.symbol.name = SKD_LOWER_TABLE_NAMES[which];
		global.symbol.type = table;
		global.storage = SKD_IR_STORAGE_CONSTANT;
		global.data = skd_agg(SKDIRImms){ data, size };
		cached->globals[which] =
			(SKDUint32)(skd_slice_length(module->globals) + skd_vec_length(ranges->tables));
		skd_vec_push(ctx, ranges->tables, global);
	}
	const SKDType* const ref = skd_lower_intern_reference(&lower->pass, table, SKD_SPACE_CONSTANT);
	const SKDIROperand operand = skd_ir_literal(cached->globals[which]);
	const SKDIROperand root = skd_lower_apply(lower, SKD_IR_GLOBAL, ref, operand, SKD_IR_NONE);
	const SKDType* const inner = skd_lower_intern_reference(&lower->pass, type, SKD_SPACE_CONSTANT);
	const SKDIROperand at = skd_lower_apply(lower, SKD_IR_ACCESS, inner, root, index);
	return skd_lower_apply(lower, SKD_IR_LOAD, type, at, SKD_IR_NONE);
}

static void skd_lower_ranges_search(SKDLowerRanges* ranges) {
	SKDLower* const lower = &ranges->lower;
	const SKDType* const boolean = &SKD_TYPE_B32;
	const SKDBool member = skd_ir_opcode(lower->slot->inst) == SKD_IR_MEMBER_VIRT;
	const SKDUint32 n_spans = (SKDUint32)ranges->current->n_spans;
	SKDIROperand key = ranges->x;
	SKDIROperand position = skd_ir_literal(0);
	if (ranges->flip) {
		const SKDIROperand flip = skd_lower_ranges_word(ranges, ranges->flip);
		key = skd_lower_apply(lower, SKD_IR_BXOR, ranges->word, ranges->x, flip);
	}
	const SKDBool singles = ranges->current->singles;
	for (SKDUint32 step = skd_lower_ranges_size(ranges) / 2; step != 0; step /= 2) {
		const SKDIROperand stride = skd_ir_literal(step);
		const SKDIROperand next = skd_lower_apply(lower, SKD_IR_IADD, &SKD_TYPE_U32, position, stride);
		const SKDIROperand low = skd_lower_ranges_read(ranges, 0, next);
		const SKDIROperand before =
			skd_lower_compare(lower, SKD_IR_ULEQ, boolean, ranges->word, low, key);
		position = skd_lower_select(lower, &SKD_TYPE_U32, before, next, position);
	}
	const SKDIROperand low = skd_lower_ranges_read(ranges, 0, position);
	if (member && singles) {
		skd_lower_finish_compare(lower, SKD_IR_IEQ, ranges->word, low, key);
		return;
	} else if (singles && ranges->current->monotonic) {
		skd_lower_finish(lower, SKD_IR_UMIN, position, skd_ir_literal(n_spans - 1));
		return;
	} else if (singles) {
		const SKDIROperand found = skd_lower_ranges_read(ranges, 2, position);
		skd_ir_pass_remove(&lower->pass, lower->slot->inst, found);
		return;
	}
	const SKDIROperand offset = skd_lower_apply(lower, SKD_IR_ISUB, ranges->word, key, low);
	if (member) {
		const SKDIROperand span = skd_lower_ranges_read(ranges, 1, position);
		skd_lower_finish_compare(lower, SKD_IR_ULEQ, ranges->word, offset, span);
	} else {
		const SKDIROperand term = skd_lower_ranges_narrow(ranges, offset);
		const SKDIROperand entry = skd_lower_ranges_read(ranges, 2, position);
		skd_lower_finish(lower, SKD_IR_IADD, term, entry);
	}
}

static SKDSint32 skd_lower_ranges_compare(const void* udata, const void* a, const void* b) {
	(void)udata;
	return SKD_COMPARE(((const SKDTypeRange*)a)->low, ((const SKDTypeRange*)b)->low);
}

static void skd_lower_ranges_cache(SKDLowerRanges* ranges, SKDScalarType scalar) {
	SKDContext* const ctx = ranges->lower.pass.ctx;
	const SKDAllocator* const allocator = &ranges->arena->allocator;
	const SKDType* const key = ranges->domain;
	const SKDLength most = key->kind == SKD_TYPE_KIND_DOMAIN
		? skd_type_as_domain(key)->n_ranges
		: skd_type_as_enum(key)->n_enums;
	const SKDBool real = scalar.kind == SKD_SCALAR_KIND_FLOAT;
	SKDLowerDomain* const cached = ranges->current;
	SKDTypeRange* const spans = SKD_ALLOC_ARRAY(ctx, allocator, SKDTypeRange, most, false);
	SKDTypeRange* const spare = SKD_ALLOC_ARRAY(ctx, allocator, SKDTypeRange, most, false);
	cached->spans = spans;
	cached->monotonic = true;
	cached->singles = true;
	cached->globals[0] = cached->globals[1] = cached->globals[2] = ~0u;
	SKDLength n_spans = 0;
	SKDLength cursor = 0;
	SKDUint64 next_pos = 0;
	SKDRange range;
	for (SKDUint64 at = 0; skd_type_next_run(key, &cursor, &next_pos, &range); at = next_pos) {
		SKDTypeRange* const span = &spans[n_spans];
		span->position = at & ranges->mask;
		if (real) {
			span->low = skd_const_encode(scalar, range.low) & ranges->mask;
			span->high = span->low;
			if (n_spans != 0 && spans[n_spans - 1].low >= span->low) {
				cached->monotonic = false;
			}
		} else {
			span->low = range.low & ranges->mask;
			span->high = range.high & ranges->mask;
			if (span->low != span->high) {
				cached->singles = false;
			}
		}
		n_spans++;
	}
	cached->n_spans = n_spans;
	if (!cached->monotonic) {
		skd_sort(spans, spare, n_spans, sizeof *spans, skd_lower_ranges_compare, SKD_NULLPTR);
	}
}

static void skd_lower_ranges_visit(SKDIRPass* pass, SKDIRBlock* block, SKDLength at) {
	SKDLowerRanges* const ranges = (SKDLowerRanges*)pass;
	SKDIRSlot* const slot = skd_slice_addr(block->insts, at);
	const SKDIROpcode opcode = skd_ir_opcode(slot->inst);
	if (opcode != SKD_IR_MEMBER_VIRT && opcode != SKD_IR_RANK_VIRT) {
		return;
	}
	SKDLower* const lower = &ranges->lower;
	lower->at = skd_agg(SKDLowerPlace){ block, at };
	lower->slot = slot;
	const SKDUint32 type_id = skd_ir_index(slot->inst, 0);
	ranges->domain = skd_slice_load(pass->module->named, type_id);
	const SKDScalarType scalar = skd_type_scalar_of(ranges->domain);
	const SKDBool real = scalar.kind == SKD_SCALAR_KIND_FLOAT;
	const SKDIROperand value = skd_ir_operand(slot->inst, 1);
	const SKDType* const underlying = skd_type_underlying(ranges->domain);
	if (scalar.bits == 64) {
		ranges->word = &SKD_TYPE_U64;
		ranges->mask = ~0ull;
	} else {
		ranges->word = &SKD_TYPE_U32;
		ranges->mask = 0xffffffffull;
	}
	ranges->flip = scalar.kind == SKD_SCALAR_KIND_SINT ? ranges->mask ^ ranges->mask >> 1 : 0;
	ranges->current = &ranges->domains[type_id];
	if (!ranges->current->spans) {
		skd_lower_ranges_cache(ranges, scalar);
	}
	if (!real) {
		ranges->x = skd_lower_cast(lower, SKD_IR_CONVERT, ranges->word, value, ranges->domain);
	} else {
		const SKDType* const bits = scalar.bits == 16 ? &SKD_TYPE_U16 : &SKD_TYPE_U32;
		const SKDIROperand number =
			skd_lower_cast(lower, SKD_IR_CONVERT, underlying, value, ranges->domain);
		const SKDIROperand zero = skd_ir_literal(0);
		const SKDIROperand is_zero =
			skd_lower_compare(lower, SKD_IR_FEQ, &SKD_TYPE_B32, underlying, number, zero);
		const SKDIROperand x = skd_lower_select(lower, underlying, is_zero, zero, number);
		const SKDIROperand pattern = skd_lower_cast(lower, SKD_IR_BITCAST, bits, x, underlying);
		ranges->x = bits == ranges->word
			? pattern
			: skd_lower_cast(lower, SKD_IR_CONVERT, ranges->word, pattern, bits);
	}
	const SKDLength n_spans = ranges->current->n_spans;
	const SKDTypeRange* const spans = ranges->current->spans;
	const SKDUint64 span = (spans[n_spans - 1].high - spans[0].low) & ranges->mask;
	if (n_spans > SKD_LOWER_SEARCH) {
		skd_lower_ranges_search(ranges);
	} else if (opcode == SKD_IR_RANK_VIRT) {
		skd_lower_ranges_rank(ranges);
	} else if (n_spans > 1 && span < SKD_LOWER_MASK) {
		skd_lower_ranges_mask(ranges);
	} else {
		skd_lower_ranges_member(ranges);
	}
}

SKD_LOWER_EACH(ranges)

void skd_lower_ranges(SKDIRModule* module, SKDLowerFlags flags, SKDContext* ctx) {
	(void)flags;
	SKDLowerRanges ranges;
	skd_memory_fill(&ranges, 0, sizeof ranges);
	ranges.arena = skd_acquire_scratch(ctx);
	const SKDLength n_types = skd_slice_length(module->named);
	ranges.domains = SKD_ALLOC_ARRAY(ctx, &ranges.arena->allocator, SKDLowerDomain, n_types, true);
	ranges.tables = skd_acquire_scratch_vec(ctx, SKDIRGlobal, 4);
	skd_ir_pass_apply(&ranges.lower.pass, module, ctx, skd_lower_ranges_function, SKD_NULLPTR, true);
	skd_ir_add_globals(module, ctx, ranges.tables, skd_vec_length(ranges.tables));
	skd_release_scratch_vec(ctx, ranges.tables);
	skd_release_scratch(ctx, ranges.arena);
}
