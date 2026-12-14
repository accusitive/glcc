#include "bto_affine.h"
#include "bto_config.h"
#include "skd_const.h"
#include "skd_context.h"
#include "skd_fmt.h"
#include "skd_stream.h"

// Longest chain of 'const for' variables, each bounded by the one before, that one proof follows.
// Past this a form is bounded by the ranges of its unknowns alone, which can refuse an index that
// is always in range but does not accept one that is not. Each level recurses through frames many
// times larger than those of other walks.
#define BTO_AFFINE_DEPTH (SKD_DEPTH / 16)

static SKDSint64 bto_affine_clamp(SKDSint64 value) {
	return value > BTO_AFFINE_HUGE ? BTO_AFFINE_HUGE : SKD_MAX(value, -BTO_AFFINE_HUGE);
}

static SKDSint64 bto_affine_add_sat(SKDSint64 a, SKDSint64 b) {
	return bto_affine_clamp(a + b);
}

SKDSint64 bto_affine_mul_sat(SKDSint64 a, SKDSint64 b) {
	const SKDUint64 x = a < 0 ? 0 - (SKDUint64)a : (SKDUint64)a;
	const SKDUint64 y = b < 0 ? 0 - (SKDUint64)b : (SKDUint64)b;
	const SKDBool negative = (a < 0) != (b < 0);
	if (x == 0 || y == 0) {
		return 0;
	} else if (x > (SKDUint64)BTO_AFFINE_HUGE / y) {
		return negative ? -BTO_AFFINE_HUGE : BTO_AFFINE_HUGE;
	}
	return negative ? -(SKDSint64)(x * y) : (SKDSint64)(x * y);
}

static SKDSint64 bto_affine_floor(SKDSint64 a, SKDSint64 b) {
	const SKDSint64 q = a / b;
	return a % b != 0 && (a < 0) != (b < 0) ? q - 1 : q;
}

static SKDSint64 bto_affine_divide(SKDSint64 a, SKDSint64 b, SKDBool up) {
	if (a <= -BTO_AFFINE_HUGE || a >= BTO_AFFINE_HUGE) {
		return (a < 0) != (b < 0) ? -BTO_AFFINE_HUGE : BTO_AFFINE_HUGE;
	}
	return up ? -bto_affine_floor(-a, b) : bto_affine_floor(a, b);
}

SKDSint64 bto_affine_value(const SKDType* type, SKDUint64 value) {
	const SKDScalarType scalar = skd_type_scalar_of(skd_type_underlying(type));
	if (scalar.kind == SKD_SCALAR_KIND_SINT) {
		return bto_affine_clamp((SKDSint64)value);
	} else if (scalar.kind == SKD_SCALAR_KIND_BOOL) {
		return value != 0;
	}
	return value > (SKDUint64)BTO_AFFINE_HUGE ? BTO_AFFINE_HUGE : (SKDSint64)value;
}

BTOAffineSet bto_affine_set(SKDSint64 low, SKDSint64 high) {
	BTOAffineSet set;
	const BTOAffineSpan span = { bto_affine_clamp(low), bto_affine_clamp(high) };
	skd_memory_fill(&set, 0, sizeof set);
	if (low <= high) {
		skd_array_push(set.spans, span);
	}
	return set;
}

static BTOAffineSet bto_affine_ranges(SKDRanges ranges) {
	BTOAffineSet set = bto_affine_set(1, 0);
	for skd_slice_each(const SKDRange, elem, ranges) {
		bto_affine_add_span(&set, (SKDSint64)elem->low, (SKDSint64)elem->high);
	}
	return set;
}

static BTOAffineSet bto_affine_range_of(SKDUint32 bits, SKDBool sign) {
	if (bits == 0 || bits >= 63) {
		const SKDSint64 low = sign || bits == 0 ? -BTO_AFFINE_HUGE : 0;
		return bto_affine_set(low, BTO_AFFINE_HUGE);
	}
	const SKDSint64 half = 1ll << (bits - 1);
	return sign ? bto_affine_set(-half, half - 1) : bto_affine_set(0, 2 * half - 1);
}

BTOAffineSet bto_affine_type_set(const SKDType* type) {
	const SKDType* const underlying = skd_type_underlying(type);
	const SKDScalarType scalar = skd_type_scalar_of(underlying);
	if (type->kind == SKD_TYPE_KIND_ENUM) {
		BTOAffineSet set = bto_affine_set(1, 0);
		for skd_slice_each(const SKDEnumerator, item, skd_type_enums(type)) {
			const BTOAffineSet one = bto_affine_set(item->value, item->value);
			set = bto_affine_union(&set, &one);
		}
		return set;
	} else if (type->kind == SKD_TYPE_KIND_DOMAIN && scalar.kind != SKD_SCALAR_KIND_FLOAT) {
		const SKDTypeDomain* const d = skd_type_as_domain(type);
		const SKDTypeRange* const ranges = skd_type_domain_ranges(d);
		BTOAffineSet set = bto_affine_set(1, 0);
		for (SKDLength i = 0; i < d->n_ranges; i++) {
			const SKDSint64 low = bto_affine_value(underlying, ranges[i].low);
			bto_affine_add_span(&set, low, bto_affine_value(underlying, ranges[i].high));
		}
		return set;
	} else if (underlying->kind != SKD_TYPE_KIND_SCALAR || scalar.kind == SKD_SCALAR_KIND_FLOAT) {
		return bto_affine_set(-BTO_AFFINE_HUGE, BTO_AFFINE_HUGE);
	} else if (scalar.kind == SKD_SCALAR_KIND_BOOL) {
		return bto_affine_set(0, 1);
	}
	return bto_affine_range_of(scalar.bits, scalar.kind == SKD_SCALAR_KIND_SINT);
}

SKDSint64 bto_affine_least(const BTOAffineSet* set) {
	return skd_array_length(set->spans) != 0 ? skd_array_load(set->spans, 0).low : BTO_AFFINE_HUGE;
}

SKDSint64 bto_affine_most(const BTOAffineSet* set) {
	const SKDLength count = skd_array_length(set->spans);
	return count != 0 ? skd_array_load(set->spans, count - 1).high : -BTO_AFFINE_HUGE;
}

void bto_affine_add_span(BTOAffineSet* set, SKDSint64 low, SKDSint64 high) {
	const SKDLength count = skd_array_length(set->spans);
	BTOAffineSpan* const last = count != 0 ? skd_array_addr(set->spans, count - 1) : SKD_NULLPTR;
	const BTOAffineSpan span = { low, high };
	const SKDBool apart = !last || low > bto_affine_add_sat(last->high, 1);
	if (apart && count != skd_array_capacity(set->spans)) {
		skd_array_push(set->spans, span);
	} else {
		set->inexact = set->inexact || apart;
		last->high = SKD_MAX(last->high, high);
	}
}

BTOAffineSet bto_affine_intersect(const BTOAffineSet* a, const BTOAffineSet* b) {
	BTOAffineSet set = bto_affine_set(1, 0);
	set.inexact = a->inexact || b->inexact;
	const SKDLength n_a = skd_array_length(a->spans);
	const SKDLength n_b = skd_array_length(b->spans);
	for (SKDLength i = 0, j = 0; i < n_a && j < n_b;) {
		const BTOAffineSpan x = skd_array_load(a->spans, i);
		const BTOAffineSpan y = skd_array_load(b->spans, j);
		const SKDSint64 low = SKD_MAX(x.low, y.low);
		const SKDSint64 high = SKD_MIN(x.high, y.high);
		if (low <= high) {
			bto_affine_add_span(&set, low, high);
		}
		i += x.high <= y.high;
		j += y.high <= x.high;
	}
	return set;
}

BTOAffineSet bto_affine_union(const BTOAffineSet* a, const BTOAffineSet* b) {
	BTOAffineSet set = bto_affine_set(1, 0);
	set.inexact = a->inexact || b->inexact;
	const BTOAffineSpan* x = skd_array_begin(a->spans);
	const BTOAffineSpan* y = skd_array_begin(b->spans);
	const BTOAffineSpan* const xs = skd_array_end(a->spans);
	const BTOAffineSpan* const ys = skd_array_end(b->spans);
	while (x != xs || y != ys) {
		const BTOAffineSpan next = y == ys || (x != xs && x->low <= y->low) ? *x++ : *y++;
		bto_affine_add_span(&set, next.low, next.high);
	}
	return set;
}

SKDBool bto_affine_within(const BTOAffineSet* inner, const BTOAffineSet* outer) {
	const BTOAffineSpan* other = skd_array_begin(outer->spans);
	const BTOAffineSpan* const end = skd_array_end(outer->spans);
	for skd_array_each(const BTOAffineSpan, span, inner->spans) {
		while (other != end && other->high < span->low) {
			other++;
		}
		if (other == end || other->low > span->low || other->high < span->high) {
			return false;
		}
	}
	return true;
}

static SKDBool bto_affine_outside(const BTOAffineSet* have, const BTOAffineSet* want,
                                  SKDSint64* value)
{
	const BTOAffineSpan* other = skd_array_begin(want->spans);
	const BTOAffineSpan* const end = skd_array_end(want->spans);
	for skd_array_each(const BTOAffineSpan, span, have->spans) {
		SKDSint64 at = span->low;
		while (at <= span->high) {
			while (other != end && other->high < at) {
				other++;
			}
			if (other == end || other->low > at) {
				*value = at;
				return true;
			}
			at = bto_affine_add_sat(other->high, 1);
			if (other->high >= BTO_AFFINE_HUGE) {
				break;
			}
		}
	}
	return false;
}

void bto_affine_print(SKDStream* stream, const BTOAffineSet* set, SKDSint64 top) {
	for skd_array_enumerate(i, set->spans) {
		const BTOAffineSpan span = skd_array_load(set->spans, i);
		skd_stream_print(stream, i != 0 ? SKD_STRING(", ") : SKD_STRING(""));
		if (span.low == span.high) {
			skd_fmt(stream, "{}", span.low);
		} else if (span.high >= top) {
			skd_fmt(stream, "{}..", span.low);
		} else {
			skd_fmt(stream, "{}..={}", span.low, span.high);
		}
	}
}

BTOAffineSet bto_affine_relation(SKDOperator op, SKDBool negate) {
	static const SKDOperator OPPOSITES[] = {
		SKD_OPERATOR_NE, SKD_OPERATOR_EQ, SKD_OPERATOR_GEQ, SKD_OPERATOR_GT, SKD_OPERATOR_LEQ,
		SKD_OPERATOR_LT
	};
	static const BTOAffineSet RELATIONS[] = {
		{ false, { { { 0, 0 } }, 1 } },
		{ false, { { { -BTO_AFFINE_HUGE, -1 },{ 1, BTO_AFFINE_HUGE } }, 2 } },
		{ false, { { { -BTO_AFFINE_HUGE, -1 } }, 1 } },
		{ false, { { { -BTO_AFFINE_HUGE, 0 } }, 1 } },
		{ false, { { { 1, BTO_AFFINE_HUGE } }, 1 } },
		{ false, { { { 0, BTO_AFFINE_HUGE } }, 1 } }
	};
	const SKDOperator relation = negate ? OPPOSITES[op - SKD_OPERATOR_EQ] : op;
	return RELATIONS[relation - SKD_OPERATOR_EQ];
}

#define K(kind) (1u << SKD_TYPE_KIND_##kind)
#define B(word) (1u << BTO_BRACKET_##word)

const BTOAffineSlotRow BTO_AFFINE_SLOTS[] = {
	{
		K(VECTOR) | K(MATRIX), B(VECTOR) | B(MATRIX), 0,
		{ false, { { { 2, 4 } }, 1 } },
		SKD_STRING_INIT("this must be a constant in 2..=4")
	},
	{
		K(ARRAY), B(ARRAY), 0,
		{ false, { { { 1, 0xffffffffll } }, 1 } },
		SKD_STRING_INIT("expected a positive, non-zero integer for array length")
	},
	{
		K(IMAGE), B(LAYER), 0,
		{ false, { { { 1, 0x7fffffffll } }, 1 } },
		SKD_STRING_INIT("expected a positive, non-zero integer for layer count")
	},
	{
		K(IMAGE), 0, 1,
		{
			false,
			{ { { 1, 1 }, { 2, 2 }, { 4, 4 }, { 8, 8 }, { 16, 16 }, { 32, 32 }, { 64, 64 } }, 7 }
		},
		SKD_STRING_INIT("a count of samples is 1, 2, 4, 8, 16, 32, or 64")
	}
};

#undef B
#undef K

static BTOAffineSlot bto_affine_slot(SKDTypeKind kind, SKDLength arg) {
	for (SKDUint32 i = 0; i < BTO_AFFINE_UNCOUNTED; i++) {
		if ((BTO_AFFINE_SLOTS[i].kinds >> kind & 1u) != 0 && BTO_AFFINE_SLOTS[i].arg == arg) {
			return (BTOAffineSlot)i;
		}
	}
	return BTO_AFFINE_UNCOUNTED;
}

BTOAffineSlot bto_affine_bracket_slot(BTOBracket bracket) {
	for (SKDUint32 i = 0; i < BTO_AFFINE_UNCOUNTED; i++) {
		if ((BTO_AFFINE_SLOTS[i].brackets >> bracket & 1u) != 0) {
			return (BTOAffineSlot)i;
		}
	}
	return BTO_AFFINE_UNCOUNTED;
}

BTOAffineSet bto_affine_values(const SKDType* param) {
	const SKDRanges values = skd_type_param_values(param);
	return skd_slice_length(values) != 0
		? bto_affine_ranges(values)
		: bto_affine_type_set(skd_type_param_type(param));
}

typedef SKDSet(const SKDType*) BTOAffineTypes;

static void bto_affine_narrow(SKDContext* ctx, BTOAffineTypes* seen, const SKDType* type,
                              SKDUint32 index, BTOAffineSet* sets)
{
	SKDUint32 at = 0;
	if (!skd_type_is_generic(type) || skd_set_find(skd_pointer, seen, type, &at)) {
		return;
	}
	skd_set_insert(ctx, skd_pointer, seen, type);
	for (SKDLength n = skd_type_part_count(type), i = 0; i < n; i++) {
		bto_affine_narrow(ctx, seen, skd_type_part(type, i), index, sets);
	}
	for (SKDLength n = skd_type_arg_count(type), i = 0; i < n; i++) {
		const SKDArg arg = skd_type_arg(type, i);
		bto_affine_narrow(ctx, seen, arg.type, index, sets);
		if (skd_arg_has_value(arg) || arg.type->kind != SKD_TYPE_KIND_PARAM) {
			continue;
		}
		const SKDUint32 param = skd_type_as_param(arg.type)->index;
		if (index != BTO_AFFINE_NONE && param != index) {
			continue;
		}
		const BTOAffineSlot slot = bto_affine_slot((SKDTypeKind)type->kind, i);
		if (slot != BTO_AFFINE_UNCOUNTED) {
			BTOAffineSet* const set = &sets[index == BTO_AFFINE_NONE ? param : 0];
			*set = bto_affine_intersect(set, &BTO_AFFINE_SLOTS[slot].counts);
		}
	}
}

static void bto_affine_narrow_owner(SKDContext* ctx, const SKDType* owner, SKDUint32 index,
                                    BTOAffineSet* sets)
{
	BTOAffineTypes seen;
	skd_acquire_scratch_set(ctx, &seen, 16);
	for (SKDLength n = skd_type_part_count(owner), i = 0; i < n; i++) {
		bto_affine_narrow(ctx, &seen, skd_type_part(owner, i), index, sets);
	}
	skd_release_scratch_set(ctx, &seen);
}

BTOAffineSet bto_affine_range(SKDContext* ctx, const SKDType* owner, SKDUint32 index) {
	BTOAffineSet set = bto_affine_values(skd_slice_addr(skd_type_generics(owner), index)->type);
	bto_affine_narrow_owner(ctx, owner, index, &set);
	return set;
}

void bto_affine_ranges_of(SKDContext* ctx, const SKDType* owner, BTOAffineSet* sets) {
	const SKDArgs generics = skd_type_generics(owner);
	for skd_slice_enumerate(i, generics) {
		const SKDType* const param = skd_slice_addr(generics, i)->type;
		sets[i] = skd_type_is_const_param(param) ? bto_affine_values(param) : bto_affine_set(1, 0);
	}
	bto_affine_narrow_owner(ctx, owner, BTO_AFFINE_NONE, sets);
}

BTOAffine bto_affine_interval(SKDSint64 low, SKDSint64 high) {
	BTOAffine form;
	skd_memory_fill(&form, 0, sizeof form);
	form.low = bto_affine_clamp(low);
	form.high = bto_affine_clamp(high);
	return form;
}

BTOAffine bto_affine_exact(SKDSint64 value) {
	return bto_affine_interval(value, value);
}

BTOAffine bto_affine_unknown(SKDUint32 unknown) {
	BTOAffine form = bto_affine_exact(0);
	const BTOAffineTerm term = { unknown, 1 };
	skd_array_push(form.terms, term);
	return form;
}

SKDBool bto_affine_is_exact(const BTOAffine* form) {
	return skd_array_length(form->terms) == 0 && form->low == form->high;
}

static void bto_affine_fold_term(const BTOAffineSpace* space, BTOAffine* form, BTOAffineTerm term) {
	const BTOAffineSet* const set = &space->unknowns[term.unknown].set;
	const SKDSint64 a = bto_affine_mul_sat(term.scale, bto_affine_least(set));
	const SKDSint64 b = bto_affine_mul_sat(term.scale, bto_affine_most(set));
	form->low = bto_affine_add_sat(form->low, SKD_MIN(a, b));
	form->high = bto_affine_add_sat(form->high, SKD_MAX(a, b));
}

static void bto_affine_put(const BTOAffineSpace* space, BTOAffine* form, BTOAffineTerm term) {
	for skd_array_each(BTOAffineTerm, at, form->terms) {
		if (at->unknown == term.unknown) {
			at->scale = bto_affine_add_sat(at->scale, term.scale);
			if (at->scale == 0) {
				*at = skd_array_pop(form->terms);
			}
			return;
		}
	}
	if (term.scale == 0) {
		return;
	} else if (skd_array_length(form->terms) == skd_array_capacity(form->terms)) {
		bto_affine_fold_term(space, form, term);
		return;
	}
	skd_array_push(form->terms, term);
}

BTOAffine bto_affine_add(const BTOAffineSpace* space, const BTOAffine* a, const BTOAffine* b) {
	BTOAffine form = *a;
	if (a->bits == 0) {
		form.bits = b->bits;
		form.sign = b->sign;
	}
	form.low = bto_affine_add_sat(a->low, b->low);
	form.high = bto_affine_add_sat(a->high, b->high);
	for skd_array_each(const BTOAffineTerm, at, b->terms) {
		bto_affine_put(space, &form, *at);
	}
	return form;
}

BTOAffine bto_affine_scale(const BTOAffine* form, SKDSint64 scale) {
	BTOAffine scaled = bto_affine_exact(0);
	const SKDSint64 a = bto_affine_mul_sat(form->low, scale);
	const SKDSint64 b = bto_affine_mul_sat(form->high, scale);
	scaled.low = SKD_MIN(a, b);
	scaled.high = SKD_MAX(a, b);
	scaled.bits = form->bits;
	scaled.sign = form->sign;
	for (SKDLength n = scale != 0 ? skd_array_length(form->terms) : 0, i = 0; i < n; i++) {
		const BTOAffineTerm each = skd_array_load(form->terms, i);
		const BTOAffineTerm term = { each.unknown, bto_affine_mul_sat(each.scale, scale) };
		skd_array_push(scaled.terms, term);
	}
	return scaled;
}

BTOAffine bto_affine_sub(const BTOAffineSpace* space, const BTOAffine* a, const BTOAffine* b) {
	const BTOAffine negated = bto_affine_scale(b, -1);
	return bto_affine_add(space, a, &negated);
}

static SKDUint32 bto_affine_newest(const BTOAffineSpace* space, const BTOAffine* form) {
	SKDUint32 newest = BTO_AFFINE_NONE;
	for skd_array_enumerate(i, form->terms) {
		const SKDUint32 unknown = skd_array_load(form->terms, i).unknown;
		if (space->unknowns[unknown].bounded && (newest == BTO_AFFINE_NONE || unknown > newest)) {
			newest = unknown;
		}
	}
	return newest;
}

static BTOAffine bto_affine_substitute(const BTOAffineSpace* space, const BTOAffine* form,
                                       SKDUint32 unknown, const BTOAffine* bound)
{
	BTOAffine rest = *form;
	SKDSint64 scale = 0;
	for skd_array_each(BTOAffineTerm, term, rest.terms) {
		if (term->unknown == unknown) {
			scale = term->scale;
			*term = skd_array_pop(rest.terms);
			break;
		}
	}
	const BTOAffine scaled = bto_affine_scale(bound, scale);
	return bto_affine_add(space, &rest, &scaled);
}

static BTOAffineSpan bto_affine_box(const BTOAffineSpace* space, const BTOAffine* form) {
	BTOAffine box = bto_affine_interval(form->low, form->high);
	for skd_array_each(const BTOAffineTerm, each, form->terms) {
		if (skd_array_length(space->unknowns[each->unknown].set.spans) == 0) {
			return skd_agg(BTOAffineSpan){ BTO_AFFINE_HUGE, -BTO_AFFINE_HUGE };
		}
		bto_affine_fold_term(space, &box, *each);
	}
	return skd_agg(BTOAffineSpan){ box.low, box.high };
}

typedef struct BTOAffineSeen BTOAffineSeen;
struct BTOAffineSeen {
	BTOAffine     form;
	SKDUint32     round;
	BTOAffineSpan span;
};

typedef struct BTOAffineWalk BTOAffineWalk;
struct BTOAffineWalk {
	SKDContext*           ctx;
	const BTOAffineSpace* space;
	SKDTable              keys;
	SKDVec(BTOAffineSeen) seen;
	SKDUint32             steps;
	SKDUint32             depth;
	SKDUint32             round;
};

typedef struct BTOAffineLookup BTOAffineLookup;
struct BTOAffineLookup {
	const BTOAffineWalk* walk;
	const BTOAffine*     form;
	SKDUint32            round;
};

static void bto_affine_walk_init(BTOAffineWalk* walk, const BTOAffineSpace* space) {
	walk->ctx = space->ctx;
	walk->space = space;
	walk->steps = 0;
	walk->depth = 0;
	walk->round = 0;
	walk->keys = skd_acquire_scratch_table(walk->ctx);
	walk->seen = skd_acquire_scratch_vec(walk->ctx, BTOAffineSeen, 16);
}

static void bto_affine_walk_fini(BTOAffineWalk* walk) {
	skd_release_scratch_vec(walk->ctx, walk->seen);
	skd_release_scratch_table(walk->ctx, &walk->keys);
}

static SKDUint64 bto_affine_key(const BTOAffine* form, SKDUint32 round) {
	const SKDUint64 head = skd_hash_u32(SKD_HASH_SEED, round);
	SKDUint64 key = skd_hash_u64(skd_hash_u64(head, (SKDUint64)form->low), (SKDUint64)form->high);
	for skd_array_each(const BTOAffineTerm, each, form->terms) {
		const SKDUint64 unknown = skd_hash_u32(SKD_HASH_SEED, each->unknown);
		key += skd_hash_u64(unknown, (SKDUint64)each->scale);
	}
	return key;
}

static SKDBool bto_affine_alike(const BTOAffine* a, const BTOAffine* b) {
	const SKDLength n_terms = skd_array_length(a->terms);
	SKDLength n_shared = 0;
	if (n_terms != skd_array_length(b->terms) || a->low != b->low || a->high != b->high) {
		return false;
	}
	for skd_array_each(const BTOAffineTerm, x, a->terms) {
		for skd_array_each(const BTOAffineTerm, y, b->terms) {
			n_shared += x->unknown == y->unknown && x->scale == y->scale;
		}
	}
	return n_shared == n_terms;
}

static SKDBool bto_affine_seen_same(const void* udata, SKDUint32 id, const void* key) {
	(void)key;
	const BTOAffineLookup* const lookup = (const BTOAffineLookup*)udata;
	const BTOAffineSeen* const seen = &lookup->walk->seen[id];
	return seen->round == lookup->round && bto_affine_alike(&seen->form, lookup->form);
}

static const BTOAffineSeen* bto_affine_recall(const BTOAffineWalk* walk, const BTOAffine* form,
                                              SKDUint32 round)
{
	const BTOAffineLookup lookup = { walk, form, round };
	const SKDUint64 key = bto_affine_key(form, round);
	SKDUint32 found = 0;
	return skd_table_find(&walk->keys, key, bto_affine_seen_same, &lookup, SKD_NULLPTR, &found)
		? &walk->seen[found]
		: SKD_NULLPTR;
}

static BTOAffineSeen* bto_affine_remember(BTOAffineWalk* walk, const BTOAffine* form,
                                          SKDUint32 round)
{
	const SKDUint32 id = (SKDUint32)skd_vec_length(walk->seen);
	const BTOAffineSeen seen = { *form, round, { 0, 0 } };
	skd_vec_push(walk->ctx, walk->seen, seen);
	skd_table_insert(walk->ctx, &walk->keys, bto_affine_key(form, round), id);
	return &walk->seen[id];
}

static BTOAffineSpan bto_affine_hull_in(BTOAffineWalk* walk, const BTOAffine* form) {
	const BTOAffineSpace* const space = walk->space;
	const SKDUint32 newest = bto_affine_newest(space, form);
	const BTOAffineSeen* const seen = newest != BTO_AFFINE_NONE
		? bto_affine_recall(walk, form, 0)
		: SKD_NULLPTR;
	if (seen) {
		return seen->span;
	}
	BTOAffineSpan span = bto_affine_box(space, form);
	if (newest == BTO_AFFINE_NONE || walk->steps == BTO_AFFINE_STEPS
	 || walk->depth == BTO_AFFINE_DEPTH)
	{
		return span;
	}
	const BTOAffineUnknown* const bound = &space->unknowns[newest];
	const BTOAffine low = bto_affine_substitute(space, form, newest, &bound->least);
	const BTOAffine high = bto_affine_substitute(space, form, newest, &bound->most);
	walk->steps++;
	walk->depth++;
	const BTOAffineSpan a = bto_affine_hull_in(walk, &low);
	const BTOAffineSpan b = bto_affine_hull_in(walk, &high);
	walk->depth--;
	span.low = SKD_MAX(span.low, SKD_MIN(a.low, b.low));
	span.high = SKD_MIN(span.high, SKD_MAX(a.high, b.high));
	bto_affine_remember(walk, form, 0)->span = span;
	return span;
}

BTOAffineSpan bto_affine_hull(const BTOAffineSpace* space, const BTOAffine* form) {
	BTOAffineWalk walk;
	bto_affine_walk_init(&walk, space);
	const BTOAffineSpan span = bto_affine_hull_in(&walk, form);
	bto_affine_walk_fini(&walk);
	return span;
}

static SKDSint64 bto_affine_wrap(SKDSint64 value, const SKDType* type) {
	const SKDUint64 bits = skd_const_normalize(skd_type_underlying(type), (SKDUint64)value);
	return bto_affine_value(type, bits);
}

static SKDBool bto_affine_is_integer(const SKDType* type) {
	if (type->kind != SKD_TYPE_KIND_SCALAR) {
		return false;
	}
	const SKDScalarKind kind = skd_type_as_scalar(type)->scalar.kind;
	return kind == SKD_SCALAR_KIND_SINT || kind == SKD_SCALAR_KIND_UINT;
}

BTOAffine bto_affine_fit(const BTOAffine* form, const SKDType* type) {
	const SKDType* const underlying = skd_type_underlying(type);
	const SKDScalarType scalar = skd_type_scalar_of(underlying);
	const SKDBool integral = bto_affine_is_integer(underlying);
	const SKDBool finite = form->low > -BTO_AFFINE_HUGE && form->low < BTO_AFFINE_HUGE;
	BTOAffine fitted = bto_affine_is_exact(form) && integral && finite
		? bto_affine_exact(bto_affine_wrap(form->low, type))
		: *form;
	fitted.bits = integral ? scalar.bits : 0;
	fitted.sign = scalar.kind == SKD_SCALAR_KIND_SINT;
	return fitted;
}

static SKDBool bto_affine_find_shift(SKDUint32 bits, BTOAffineSpan hull, SKDSint64 base,
                                     SKDSint64* shift)
{
	const SKDBool finite = hull.low > -BTO_AFFINE_HUGE && hull.high < BTO_AFFINE_HUGE;
	if (bits == 0) {
		return true;
	} else if (bits >= 63) {
		return finite && hull.low >= base;
	} else if (!finite) {
		return false;
	}
	const SKDSint64 period = 1ll << bits;
	const SKDSint64 turns = bto_affine_floor(hull.low - base, period);
	const SKDSint64 offset = bto_affine_mul_sat(turns, period);
	*shift = offset;
	return offset > -BTO_AFFINE_HUGE && offset < BTO_AFFINE_HUGE
	    && bto_affine_floor(hull.high - base, period) == turns;
}

static BTOAffine bto_affine_normalize_in(BTOAffineWalk* walk, const BTOAffine* form) {
	const BTOAffineSet range = bto_affine_range_of(form->bits, form->sign);
	const BTOAffineSpan hull = bto_affine_hull_in(walk, form);
	const SKDSint64 base = bto_affine_least(&range);
	SKDSint64 shift = 0;
	if (!bto_affine_find_shift(form->bits, hull, base, &shift)) {
		return bto_affine_interval(base, bto_affine_most(&range));
	}
	BTOAffine shifted = *form;
	shifted.bits = 0;
	shifted.sign = false;
	shifted.low = bto_affine_add_sat(form->low, -shift);
	shifted.high = bto_affine_add_sat(form->high, -shift);
	return shifted;
}

BTOAffine bto_affine_normalize(const BTOAffineSpace* space, const BTOAffine* form) {
	BTOAffineWalk walk;
	bto_affine_walk_init(&walk, space);
	const BTOAffine normalized = bto_affine_normalize_in(&walk, form);
	bto_affine_walk_fini(&walk);
	return normalized;
}

static BTOAffineSet bto_affine_shift(const BTOAffineSet* set, SKDSint64 delta) {
	BTOAffineSet shifted = *set;
	for skd_array_each(BTOAffineSpan, span, shifted.spans) {
		span->low = bto_affine_add_sat(span->low, delta);
		span->high = bto_affine_add_sat(span->high, delta);
	}
	return shifted;
}

void bto_affine_space_init(BTOAffineSpace* space, SKDContext* ctx) {
	space->ctx = ctx;
	space->unknowns = skd_acquire_scratch_vec(space->ctx, BTOAffineUnknown, 16);
}

void bto_affine_space_fini(BTOAffineSpace* space) {
	skd_release_scratch_vec(space->ctx, space->unknowns);
}

SKDUint32 bto_affine_push(BTOAffineSpace* space, SKDString name, const BTOAffineSet* set) {
	BTOAffineUnknown unknown;
	skd_memory_fill(&unknown, 0, sizeof unknown);
	unknown.name = name;
	unknown.set = *set;
	skd_vec_push(space->ctx, space->unknowns, unknown);
	return (SKDUint32)skd_vec_length(space->unknowns) - 1;
}

void bto_affine_bound(BTOAffineSpace* space, SKDUint32 unknown, const BTOAffine* least,
                      const BTOAffine* most)
{
	BTOAffineUnknown* const bound = &space->unknowns[unknown];
	bound->least = *least;
	bound->most = *most;
	bound->bounded = skd_array_length(least->terms) + skd_array_length(most->terms) != 0;
}

static BTOAffineSet bto_affine_divide_span(SKDSint64 low, SKDSint64 high, SKDSint64 scale) {
	const SKDSint64 least = bto_affine_divide(low, scale, true);
	return bto_affine_set(least, bto_affine_divide(high, scale, false));
}

static BTOAffineSet bto_affine_preimage(const BTOAffineSet* allowed, SKDSint64 scale,
                                        SKDSint64 from, SKDSint64 to)
{
	BTOAffineSet set = bto_affine_set(1, 0);
	for skd_array_enumerate(i, allowed->spans) {
		const BTOAffineSpan span = skd_array_load(allowed->spans, i);
		const SKDSint64 left = span.low <= -BTO_AFFINE_HUGE
			? -BTO_AFFINE_HUGE
			: bto_affine_add_sat(span.low, -from);
		const SKDSint64 right = span.high >= BTO_AFFINE_HUGE
			? BTO_AFFINE_HUGE
			: bto_affine_add_sat(span.high, -to);
		if (left > right) {
			continue;
		}
		const BTOAffineSet one = scale > 0
			? bto_affine_divide_span(left, right, scale)
			: bto_affine_divide_span(right, left, scale);
		set = bto_affine_union(&set, &one);
	}
	return set;
}

static void bto_affine_decide_in(BTOAffineWalk* walk, const BTOAffine* form,
                                 const BTOAffineSet* allowed, BTOAffineProof* proof)
{
	const BTOAffineSpace* const space = walk->space;
	const SKDUint32 newest = bto_affine_newest(space, form);
	skd_memory_fill(proof, 0, sizeof *proof);
	if (skd_array_length(form->terms) == 1) {
		const BTOAffineTerm term = skd_array_load(form->terms, 0);
		proof->unknown = form->low == form->high ? term.unknown : BTO_AFFINE_NONE;
		proof->want = bto_affine_preimage(allowed, term.scale, form->low, form->high);
		proof->have = space->unknowns[term.unknown].set;
	} else {
		const BTOAffineSpan hull = bto_affine_hull_in(walk, form);
		proof->unknown = BTO_AFFINE_NONE;
		proof->want = *allowed;
		proof->have = bto_affine_set(hull.low, hull.high);
	}
	if (bto_affine_within(&proof->have, &proof->want) || bto_affine_recall(walk, form, walk->round)) {
		proof->result = BTO_AFFINE_ALWAYS;
		return;
	} else if (newest != BTO_AFFINE_NONE && skd_array_length(allowed->spans) == 1
	        && walk->steps < BTO_AFFINE_STEPS && walk->depth < BTO_AFFINE_DEPTH)
	{
		const BTOAffineUnknown* const bound = &space->unknowns[newest];
		const BTOAffine low = bto_affine_substitute(space, form, newest, &bound->least);
		const BTOAffine high = bto_affine_substitute(space, form, newest, &bound->most);
		walk->steps++;
		walk->depth++;
		bto_affine_decide_in(walk, &low, allowed, proof);
		if (proof->result == BTO_AFFINE_ALWAYS) {
			bto_affine_decide_in(walk, &high, allowed, proof);
		}
		walk->depth--;
		if (proof->result == BTO_AFFINE_ALWAYS) {
			bto_affine_remember(walk, form, walk->round);
		}
		return;
	}
	const BTOAffineSet both = bto_affine_intersect(&proof->have, &proof->want);
	proof->result = skd_array_length(both.spans) == 0 ? BTO_AFFINE_NEVER : BTO_AFFINE_SOMETIMES;
	proof->witness = bto_affine_least(&proof->have);
	bto_affine_outside(&proof->have, &proof->want, &proof->witness);
}

static void bto_affine_decide(BTOAffineWalk* walk, const BTOAffine* form,
                              const BTOAffineSet* allowed, BTOAffineProof* proof)
{
	walk->round++;
	bto_affine_decide_in(walk, form, allowed, proof);
}

static SKDBool bto_affine_unwrapped(BTOAffineWalk* walk, const BTOAffine* form,
                                    const BTOAffineSet* allowed)
{
	const BTOAffineSpan hull = bto_affine_hull_in(walk, form);
	const SKDSint64 scale = skd_array_length(form->terms) == 1
		? skd_array_load(form->terms, 0).scale
		: 0;
	const SKDSint64 mild = 1ll << 61;
	BTOAffineSet wrapped = bto_affine_set(1, 0);
	if (hull.low > -BTO_AFFINE_HUGE && hull.high < BTO_AFFINE_HUGE && (form->sign || hull.low >= 0)) {
		return true;
	} else if ((scale != 1 && scale != -1) || form->low <= -mild || form->high >= mild) {
		return false;
	} else if (form->sign) {
		bto_affine_add_span(&wrapped, -BTO_AFFINE_HUGE, -BTO_AFFINE_HUGE);
	} else if (scale == -1) {
		bto_affine_add_span(&wrapped, form->low + 1, BTO_AFFINE_HUGE);
	} else if (form->high > 0) {
		bto_affine_add_span(&wrapped, 0, form->high - 1);
	}
	bto_affine_add_span(&wrapped, BTO_AFFINE_HUGE, BTO_AFFINE_HUGE);
	return bto_affine_within(&wrapped, allowed);
}

static void bto_affine_prove_in(BTOAffineWalk* walk, const BTOAffine* form,
                                const BTOAffineSet* allowed, BTOAffineProof* proof)
{
	if (form->bits == 0) {
		bto_affine_decide(walk, form, allowed, proof);
		return;
	}
	const BTOAffineSet range = bto_affine_range_of(form->bits, form->sign);
	const BTOAffineSet inside = bto_affine_intersect(allowed, &range);
	const SKDSint64 base = bto_affine_least(&range);
	BTOAffine unwrapped = *form;
	unwrapped.bits = 0;
	unwrapped.sign = false;
	if (form->bits >= 63) {
		const BTOAffineSet below = bto_affine_set(-BTO_AFFINE_HUGE, base - 1);
		const BTOAffineSet loose = bto_affine_union(&below, &inside);
		bto_affine_decide(walk, &unwrapped, &loose, proof);
		if (proof->result != BTO_AFFINE_ALWAYS || bto_affine_unwrapped(walk, form, &inside)) {
			return;
		}
	} else {
		const BTOAffineSpan hull = bto_affine_hull_in(walk, form);
		const SKDSint64 period = 1ll << form->bits;
		const SKDSint64 first = bto_affine_divide(hull.low - base, period, false);
		const SKDSint64 last = bto_affine_divide(hull.high - base, period, false);
		if (last - first <= 3) {
			BTOAffineSet periodic = bto_affine_set(1, 0);
			for (SKDSint64 at = first; at <= last; at++) {
				const BTOAffineSet shifted = bto_affine_shift(&inside, at * period);
				periodic = bto_affine_union(&periodic, &shifted);
			}
			bto_affine_decide(walk, &unwrapped, &periodic, proof);
			return;
		}
	}
	const BTOAffine normalized = bto_affine_normalize_in(walk, form);
	bto_affine_decide(walk, &normalized, &inside, proof);
}

void bto_affine_prove(const BTOAffineSpace* space, const BTOAffine* form,
                      const BTOAffineSet* allowed, BTOAffineProof* proof)
{
	BTOAffineWalk walk;
	bto_affine_walk_init(&walk, space);
	bto_affine_prove_in(&walk, form, allowed, proof);
	bto_affine_walk_fini(&walk);
}

BTOAffineSet bto_affine_solve(const BTOAffine* form, const BTOAffineSet* allowed) {
	const SKDSint64 scale = skd_array_load(form->terms, 0).scale;
	return bto_affine_preimage(allowed, scale, form->high, form->low);
}

void bto_affine_explain(SKDStream* stream, const BTOAffineSpace* space, const BTOAffineProof* proof)
{
	if (proof->unknown == BTO_AFFINE_NONE) {
		return;
	}
	const SKDSint64 least = bto_affine_least(&proof->have);
	const SKDSint64 most = bto_affine_most(&proof->have);
	const SKDBool never = proof->result == BTO_AFFINE_NEVER && least != most;
	const SKDString name = space->unknowns[proof->unknown].name;
	if (never && most < bto_affine_least(&proof->want)) {
		skd_fmt(stream, ", as '{}' is at most {}", name, most);
	} else if (never && least > bto_affine_most(&proof->want)) {
		skd_fmt(stream, ", as '{}' is at least {}", name, least);
	} else {
		skd_fmt(stream, " when '{}' is {}", name, proof->witness);
	}
}

BTOAffine bto_affine_type_interval(const SKDType* type) {
	const BTOAffineSet set = bto_affine_type_set(type);
	return bto_affine_interval(bto_affine_least(&set), bto_affine_most(&set));
}

static BTOAffine bto_affine_truth(const BTOAffineSpace* space, SKDOperator op, const BTOAffine* a,
                                  const BTOAffine* b)
{
	const BTOAffine left = bto_affine_normalize(space, a);
	const BTOAffine right = bto_affine_normalize(space, b);
	const BTOAffine difference = bto_affine_sub(space, &left, &right);
	const BTOAffineSet holds = bto_affine_relation(op, false);
	const BTOAffineSet fails = bto_affine_relation(op, true);
	BTOAffineProof proof;
	bto_affine_prove(space, &difference, &holds, &proof);
	if (proof.result == BTO_AFFINE_ALWAYS) {
		return bto_affine_exact(1);
	}
	bto_affine_prove(space, &difference, &fails, &proof);
	return proof.result == BTO_AFFINE_ALWAYS ? bto_affine_exact(0) : bto_affine_interval(0, 1);
}

static BTOAffine bto_affine_corners(BTOAffineSpan a, BTOAffineSpan b, SKDBool divide) {
	SKDSint64 low = BTO_AFFINE_HUGE;
	SKDSint64 high = -BTO_AFFINE_HUGE;
	const SKDSint64 xs[2] = { a.low, a.high };
	const SKDSint64 ys[2] = { b.low, b.high };
	for (SKDUint32 i = 0; i < 4; i++) {
		const SKDSint64 x = xs[i & 1];
		const SKDSint64 y = ys[i >> 1];
		const SKDSint64 value = divide ? x / y : bto_affine_mul_sat(x, y);
		low = SKD_MIN(low, value);
		high = SKD_MAX(high, value);
	}
	return bto_affine_interval(low, high);
}

static BTOAffine bto_affine_bits(BTOAffineSpan a, BTOAffineSpan b, SKDOperator op) {
	if (op == SKD_OPERATOR_BAND && (a.low >= 0 || b.low >= 0)) {
		const SKDSint64 x = a.low < 0 ? BTO_AFFINE_HUGE : a.high;
		const SKDSint64 y = b.low < 0 ? BTO_AFFINE_HUGE : b.high;
		return bto_affine_interval(0, SKD_MIN(x, y));
	} else if (a.low < 0 || b.low < 0) {
		return bto_affine_interval(-BTO_AFFINE_HUGE, BTO_AFFINE_HUGE);
	}
	const SKDUint64 most = (SKDUint64)SKD_MAX(a.high, b.high);
	SKDUint64 mask = 0;
	while (mask < most) {
		mask = mask << 1 | 1u;
	}
	return bto_affine_interval(op == SKD_OPERATOR_BOR ? SKD_MAX(a.low, b.low) : 0, (SKDSint64)mask);
}

BTOAffine bto_affine_apply(const BTOAffineSpace* space, SKDOperator op, const BTOAffine* a,
                           const BTOAffine* b)
{
	const SKDBool shift = bto_affine_is_exact(b) && b->low >= 0 && b->low <= 62;
	const SKDBool compare = op >= SKD_OPERATOR_EQ && op <= SKD_OPERATOR_GEQ;
	const BTOAffine any = bto_affine_interval(-BTO_AFFINE_HUGE, BTO_AFFINE_HUGE);
	if (op == SKD_OPERATOR_ADD) {
		return bto_affine_add(space, a, b);
	} else if (op == SKD_OPERATOR_SUB) {
		return bto_affine_sub(space, a, b);
	} else if (op == SKD_OPERATOR_MUL && bto_affine_is_exact(a)) {
		return bto_affine_scale(b, a->low);
	} else if (op == SKD_OPERATOR_MUL && bto_affine_is_exact(b)) {
		return bto_affine_scale(a, b->low);
	} else if (op == SKD_OPERATOR_LSHIFT) {
		return shift ? bto_affine_scale(a, 1ll << b->low) : any;
	} else if (compare) {
		return bto_affine_truth(space, op, a, b);
	}
	const BTOAffine left = bto_affine_normalize(space, a);
	const BTOAffine right = bto_affine_normalize(space, b);
	const BTOAffineSpan x = bto_affine_hull(space, &left);
	const BTOAffineSpan y = bto_affine_hull(space, &right);
	const SKDBool zero = y.low <= 0 && y.high >= 0;
	const SKDSint64 most = SKD_MAX(SKD_MAX(y.low, -y.low), SKD_MAX(y.high, -y.high)) - 1;
	switch (op) {
	case SKD_OPERATOR_MUL: return bto_affine_corners(x, y, false);
	case SKD_OPERATOR_RSHIFT:
		return shift ? bto_affine_interval(x.low >> b->low, x.high >> b->low) : any;
	case SKD_OPERATOR_DIV:
		return zero ? any : bto_affine_corners(x, y, true);
	case SKD_OPERATOR_MOD:
		if (zero) {
			return any;
		}
		return x.low >= 0
			? bto_affine_interval(0, SKD_MIN(most, x.high))
			: bto_affine_interval(-most, most);
	case SKD_OPERATOR_BAND: case SKD_OPERATOR_BOR: case SKD_OPERATOR_BXOR:
		return bto_affine_bits(x, y, op);
	case SKD_OPERATOR_LAND: case SKD_OPERATOR_LOR: {
		const SKDSint64 decides = op == SKD_OPERATOR_LAND ? 0 : 1;
		if ((x.low == x.high && x.low == decides) || (y.low == y.high && y.low == decides)) {
			return bto_affine_exact(decides);
		}
		return bto_affine_interval(0, 1);
	}
	default: return any;
	}
}
