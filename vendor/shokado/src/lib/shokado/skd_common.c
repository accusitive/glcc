#include "skd_common.h"
#include "skd_math.h"
#include "skd_system.h"

static const SKDString SKD_COMMON_STATUS_STRINGS[] = {
#define SKD(name, text) SKD_STRING_INIT(text),
#include "tab/status.inl"
};

static const SKDString SKD_COMMON_DIAGNOSTIC_NAMES[] = {
#define SKD(name, text, ...) SKD_STRING_INIT(text),
#include "tab/diagnostic.inl"
};

SKDString skd_diagnostic_kind_name(SKDDiagnosticKind kind) {
	return SKD_COMMON_DIAGNOSTIC_NAMES[kind];
}

SKDString skd_status_string(SKDStatus status) {
	return SKD_COMMON_STATUS_STRINGS[status];
}

SKDBool skd_string_fold_equal(SKDString lhs, SKDString rhs) {
	const SKDLength length = skd_string_length(lhs);
	if (length != skd_string_length(rhs)) {
		return false;
	}
	for (SKDLength i = 0; i < length; i++) {
		const SKDUint8 x = skd_slice_load(lhs, i);
		const SKDUint8 y = skd_slice_load(rhs, i);
		const SKDUint8 lower = (SKDUint8)(x | 0x20);
		if (x == y) {
			continue;
		} else if (lower < 'a' || lower > 'z' || lower != (y | 0x20)) {
			return false;
		}
	}
	return true;
}

SKDLength skd_string_search(const SKDString* strings, SKDLength count, SKDLength stride,
                            SKDString name)
{
	for (SKDLength i = 0; i < count; i++) {
		if (skd_string_equal(*(const SKDString*)((const SKDUint8*)strings + i * stride), name)) {
			return i;
		}
	}
	return count;
}

SKDBool skd_string_qualify(SKDContext* ctx, const SKDAllocator* allocator, SKDString module,
                           SKDString name, SKDString* qualified)
{
	const SKDLength module_length = skd_string_length(module);
	const SKDLength name_length = skd_string_length(name);
	const SKDLength length = module_length + 2 + name_length;
	if (module_length == 0 || skd_string_index(name, ':') < name_length) {
		return skd_slice_clone(ctx, qualified, allocator, name);
	} else if (!skd_slice_new(ctx, qualified, allocator, SKD_NULLPTR, length)) {
		return false;
	}
	SKDUint8* const data = skd_slice_data(*qualified);
	skd_memory_copy(data, skd_slice_data(module), module_length);
	skd_memory_copy(data + module_length, "::", 2);
	skd_memory_copy(data + module_length + 2, skd_slice_data(name), name_length);
	return true;
}

SKDBool skd_string_find(SKDString string, SKDString needle, SKDLength* index) {
	for (SKDLength n = skd_string_length(string), i = 0; i < n; i++) {
		if (skd_string_begins(skd_string_drop(string, i), needle)) {
			*index = i;
			return true;
		}
	}
	return false;
}

SKDLength skd_string_until(SKDString string, SKDString set) {
	const SKDLength length = skd_string_length(string);
	SKDLength at;
	for (SKDLength i = 0; i < length; i++) {
		if (skd_string_find(set, skd_string_slice(string, i, 1), &at)) {
			return i;
		}
	}
	return length;
}

static SKDBool skd_lines_ends(SKDString source, SKDLength i) {
	const SKDUint8 c = skd_slice_load(source, i);
	return c == '\n' || (c == '\r' && skd_string_at(source, i + 1) != '\n');
}

SKDBool skd_lines_init(SKDContext* ctx, SKDLines* lines, const SKDAllocator* allocator,
                       SKDString source)
{
	const SKDLength first = skd_string_begins(source, SKD_STRING("\xEF\xBB\xBF")) ? 3 : 0;
	const SKDLength length = skd_string_length(source);
	SKDLength n_lines = 1;
	skd_memory_fill(lines, 0, sizeof *lines);
	for (SKDLength i = first; i < length; i++) {
		n_lines += skd_lines_ends(source, i);
	}
	SKDLocation* const starts = SKD_ALLOC_ARRAY(ctx, allocator, SKDLocation, n_lines, false);
	if (!starts) {
		return false;
	}
	starts[0] = (SKDLocation)first;
	for (SKDLength i = first, line = 1; i < length; i++) {
		if (skd_lines_ends(source, i)) {
			starts[line++] = (SKDLocation)(i + 1);
		}
	}
	lines->starts = skd_agg(SKDLocations){ starts, n_lines };
	lines->length = length;
	return true;
}

void skd_lines_find(const SKDLines* lines, SKDLength offset, SKDUint32* line, SKDUint32* column) {
	SKDLength low = 0;
	for (SKDLength high = skd_slice_length(lines->starts); high - low > 1;) {
		const SKDLength middle = low + (high - low) / 2;
		*(skd_slice_load(lines->starts, middle) <= offset ? &low : &high) = middle;
	}
	*line = (SKDUint32)(low + 1);
	const SKDLocation start = skd_slice_load(lines->starts, low);
	*column = (SKDUint32)(offset >= start ? offset - start + 1 : 1);
}

void skd_memory_copy(void* SKD_RESTRICT dst, const void* SKD_RESTRICT src, SKDLength length) {
#if defined(SKD_COMPILER_GCC) || defined(SKD_COMPILER_CLANG)
	if (length != 0) {
		__builtin_memcpy(dst, src, length);
	}
#else
	for (SKDLength i = 0; i < length; i++) {
		((SKDUint8*)dst)[i] = ((const SKDUint8*)src)[i];
	}
#endif
}

void skd_memory_fill(void* dst, SKDUint8 value, SKDLength length) {
#if defined(SKD_COMPILER_GCC) || defined(SKD_COMPILER_CLANG)
	if (length != 0) {
		__builtin_memset(dst, value, length);
	}
#else
	for (SKDLength i = 0; i < length; i++) {
		((SKDUint8*)dst)[i] = value;
	}
#endif
}

static SKDLength skd_sort_run(const SKDUint8* from, SKDLength at, SKDLength count, SKDLength size,
                              SKDCompare compare, const void* udata)
{
	while (at + 1 < count && compare(udata, from + at * size, from + (at + 1) * size) <= 0) {
		at++;
	}
	return SKD_MIN(at + 1, count);
}

void skd_sort(void* data, void* spare, SKDLength count, SKDLength size, SKDCompare compare,
              const void* udata)
{
	SKDUint8* from = (SKDUint8*)data;
	SKDUint8* to = (SKDUint8*)spare;
	while (skd_sort_run(from, 0, count, size, compare, udata) != count) {
		SKDUint8* const swap = from;
		for (SKDLength start = 0; start < count;) {
			const SKDLength middle = skd_sort_run(from, start, count, size, compare, udata);
			const SKDLength end = skd_sort_run(from, middle, count, size, compare, udata);
			for (SKDLength i = start, j = middle, k = start; k < end; k++) {
				const SKDBool left = i < middle
				                  && (j == end || compare(udata, from + i * size, from + j * size) <= 0);
				skd_memory_copy(to + k * size, from + (left ? i++ : j++) * size, size);
			}
			start = end;
		}
		from = to;
		to = swap;
	}
	if (from != (SKDUint8*)data) {
		skd_memory_copy(data, from, count * size);
	}
}

SKDSint32 skd_memory_compare(const void* a, const void* b, SKDLength length) {
	const SKDUint8* const x = (const SKDUint8*)a;
	const SKDUint8* const y = (const SKDUint8*)b;
	for (SKDLength i = 0; i < length; i++) {
		if (x[i] != y[i]) {
			return (SKDSint32)x[i] - (SKDSint32)y[i];
		}
	}
	return 0;
}

static SKDLength skd_common_array_limit(SKDLength elem_size) {
	return (SKD_LENGTH_MAX - SKD_VEC_HEADER_SIZE) / elem_size;
}

static SKDLength skd_common_array_bytes(SKDLength elem_size, SKDLength capacity) {
	return SKD_VEC_HEADER_SIZE + elem_size * capacity;
}

SKDBool skd_vec_new_(SKDContext* ctx, void* vec, const SKDAllocator* allocator, SKDLength elem_size,
                     SKDLength capacity)
{
	const SKDLength bytes = skd_common_array_bytes(elem_size, capacity);
	SKDUint8* const base = capacity <= skd_common_array_limit(elem_size)
		? (SKDUint8*)skd_alloc(ctx, allocator, bytes, SKD_VEC_ALIGNMENT, false)
		: (SKDUint8*)skd_alloc_fail(ctx);
	*(void**)vec = SKD_NULLPTR;
	if (!base) {
		return false;
	}
	const SKDVecHeader header = { allocator, 0, capacity };
	skd_memory_copy(base, &header, sizeof header);
	*(void**)vec = base + SKD_VEC_HEADER_SIZE;
	return true;
}

SKDBool skd_vec_reserve_(SKDContext* ctx, void* vec, SKDLength elem_size, SKDLength capacity) {
	SKDVecHeader* const header = SKD_VEC_HEADER(*(void**)vec);
	if (capacity <= header->capacity) {
		return true;
	}
	const SKDLength limit = skd_common_array_limit(elem_size);
	if (capacity > limit) {
		skd_alloc_fail(ctx);
		return false;
	}
	SKDLength grown = header->capacity < limit / 2 ? header->capacity * 2 : limit;
	grown = SKD_MAX(SKD_MAX(grown, capacity), 8);
	const SKDLength old = skd_common_array_bytes(elem_size, header->capacity);
	const SKDLength bytes = skd_common_array_bytes(elem_size, grown);
	const SKDAllocator* const allocator = header->allocator;
	SKDUint8* const base =
		(SKDUint8*)skd_realloc(ctx, allocator, header, old, bytes, SKD_VEC_ALIGNMENT);
	if (!base) {
		return false;
	}
	((SKDVecHeader*)base)->capacity = grown;
	*(void**)vec = base + SKD_VEC_HEADER_SIZE;
	return true;
}

SKDBool skd_vec_resize_(SKDContext* ctx, void* vec, SKDLength elem_size, SKDLength length) {
	if (!skd_vec_reserve_(ctx, vec, elem_size, length)) {
		return false;
	}
	SKDUint8* const data = (SKDUint8*)*(void**)vec;
	SKDVecHeader* const header = SKD_VEC_HEADER(data);
	if (length > header->length) {
		skd_memory_fill(data + header->length * elem_size, 0, (length - header->length) * elem_size);
	}
	header->length = length;
	return true;
}

SKDBool skd_vec_clone_(SKDContext* ctx, void* vec, const SKDAllocator* allocator,
                       SKDLength elem_size, const void* source, SKDLength length)
{
	if (!skd_vec_new_(ctx, vec, allocator, elem_size, length)
	 || !skd_vec_resize_(ctx, vec, elem_size, length))
	{
		return false;
	}
	skd_memory_copy(*(void**)vec, source, elem_size * length);
	return true;
}

void skd_vec_delete_(void* vec, SKDLength elem_size) {
	SKDUint8* const data = (SKDUint8*)*(void**)vec;
	if (!data) {
		return;
	}
	SKDVecHeader* const header = SKD_VEC_HEADER(data);
	const SKDLength bytes = skd_common_array_bytes(elem_size, header->capacity);
	skd_free(header->allocator, header, bytes, SKD_VEC_ALIGNMENT);
	*(void**)vec = SKD_NULLPTR;
}

SKDBool skd_slice_new_(SKDContext* ctx, void* data, SKDLength* length,
                       const SKDAllocator* allocator, const void* source, SKDLength elem_size,
                       SKDLength count)
{
	// The lowest set bit of elem_size is the largest power of two dividing it.
	const SKDLength natural = elem_size & (~elem_size + 1);
	const SKDLength align = SKD_MIN(natural, SKD_VEC_ALIGNMENT);
	void* const elements = count
		? skd_alloc_array(ctx, allocator, elem_size, count, align, !source)
		: SKD_NULLPTR;
	if (count && !elements) {
		return false;
	}
	if (source) {
		skd_memory_copy(elements, source, elem_size * count);
	}
	*(void**)data = elements;
	*length = count;
	return true;
}

SKDBool skd_slice_append_(SKDContext* ctx, void* data, SKDLength* length,
                          const SKDAllocator* allocator, const void* source, SKDLength elem_size,
                          SKDLength count)
{
	const void* const old_data = *(void**)data;
	const SKDLength old_length = *length;
	const SKDLength new_length = old_length + count;
	if (count == 0) {
		return true;
	} else if (!skd_slice_new_(ctx, data, length, allocator, SKD_NULLPTR, elem_size, new_length)) {
		return false;
	}
	skd_memory_copy(*(SKDUint8**)data, old_data, elem_size * old_length);
	skd_memory_copy(*(SKDUint8**)data + elem_size * old_length, source, elem_size * count);
	return true;
}

static SKDLength skd_bitset_words(SKDLength size) {
	return (size + SKD_BITSET_BITS - 1) >> SKD_BITSET_SHIFT;
}

SKDBool skd_bitset_init(SKDContext* ctx, SKDBitset* bitset, const SKDAllocator* allocator,
                        SKDLength size)
{
	const SKDLength n_words = skd_bitset_words(size);
	bitset->allocator = allocator;
	bitset->size = size;
	bitset->words = SKD_ALLOC_ARRAY(ctx, allocator, SKDBitsetWord, n_words, true);
	return bitset->words || n_words == 0;
}

void skd_bitset_join(SKDBitset* bitset, const SKDBitset* other) {
	for (SKDLength n = skd_bitset_words(other->size), i = 0; i < n; i++) {
		bitset->words[i] |= other->words[i];
	}
}

void skd_bitset_fini(SKDBitset* bitset) {
	const SKDLength n_words = skd_bitset_words(bitset->size);
	SKD_FREE_ARRAY(bitset->allocator, bitset->words, SKDBitsetWord, n_words);
	bitset->words = SKD_NULLPTR;
	bitset->size = 0;
}

SKDBool skd_bitset_resize(SKDContext* ctx, SKDBitset* bitset, SKDLength size) {
	const SKDAllocator* const allocator = bitset->allocator;
	const SKDLength n_old_words = skd_bitset_words(bitset->size);
	const SKDLength n_words = skd_bitset_words(size);
	const SKDLength first = SKD_MIN(bitset->size, size);
	SKDBitsetWord* words = bitset->words;
	if (n_words == 0 && n_old_words != 0) {
		SKD_FREE_ARRAY(allocator, words, SKDBitsetWord, n_old_words);
		words = SKD_NULLPTR;
	} else if (n_old_words == 0 && n_words != 0) {
		words = SKD_ALLOC_ARRAY(ctx, allocator, SKDBitsetWord, n_words, false);
	} else if (n_old_words != n_words) {
		const SKDLength old_size = sizeof(SKDBitsetWord) * n_old_words;
		const SKDLength new_size = sizeof(SKDBitsetWord) * n_words;
		const SKDLength align = SKD_ALIGNOF(SKDBitsetWord);
		words = (SKDBitsetWord*)skd_realloc(ctx, allocator, words, old_size, new_size, align);
	}
	if (!words && n_words != 0) {
		return false;
	}
	bitset->words = words;
	bitset->size = size;
	skd_bitset_clear_range(bitset, first, size - first);
	return true;
}

static SKDBitsetWord skd_bitset_mask(SKDLength bit, SKDLength count) {
	const SKDBitsetWord ones = count == SKD_BITSET_BITS
		? ~(SKDBitsetWord)0
		: ((SKDBitsetWord)1 << count) - 1;
	return ones << bit;
}

static SKDBitsetWord skd_bitset_span(SKDLength at, SKDLength end, SKDLength* take) {
	const SKDLength bit = at & (SKD_BITSET_BITS - 1);
	*take = SKD_MIN(SKD_BITSET_BITS - bit, end - at);
	return skd_bitset_mask(bit, *take);
}

void skd_bitset_mark_range(SKDBitset* bitset, SKDLength first, SKDLength count) {
	for (SKDLength end = first + count, at = first, take = 0; at < end; at += take) {
		bitset->words[at >> SKD_BITSET_SHIFT] |= skd_bitset_span(at, end, &take);
	}
}

void skd_bitset_clear_range(SKDBitset* bitset, SKDLength first, SKDLength count) {
	for (SKDLength end = first + count, at = first, take = 0; at < end; at += take) {
		bitset->words[at >> SKD_BITSET_SHIFT] &= ~skd_bitset_span(at, end, &take);
	}
}

void skd_bitset_copy_range(SKDBitset* bitset, SKDLength to, SKDLength from, SKDLength count) {
	for (SKDLength done = 0, take = 0; done < count; done += take) {
		const SKDLength source = (from + done) & (SKD_BITSET_BITS - 1);
		const SKDLength target = (to + done) & (SKD_BITSET_BITS - 1);
		take = SKD_MIN(count - done, SKD_BITSET_BITS - SKD_MAX(source, target));
		const SKDBitsetWord mask = skd_bitset_mask(0, take);
		const SKDBitsetWord bits = bitset->words[(from + done) >> SKD_BITSET_SHIFT] >> source & mask;
		SKDBitsetWord* const word = &bitset->words[(to + done) >> SKD_BITSET_SHIFT];
		*word = (*word & ~(mask << target)) | bits << target;
	}
}

SKDBool skd_bitset_test_range(const SKDBitset* bitset, SKDLength first, SKDLength count) {
	for (SKDLength end = first + count, at = first, take = 0; at < end; at += take) {
		const SKDBitsetWord mask = skd_bitset_span(at, end, &take);
		if ((bitset->words[at >> SKD_BITSET_SHIFT] & mask) != mask) {
			return false;
		}
	}
	return true;
}

SKDUint16 skd_f16_from_f64(SKDFloat64 value) {
	const SKDUint64 bits = skd_f64_bits(value);
	const SKDUint32 sign = skd_f64_sign(bits);
	const SKDSint32 low = SKD_MAX(skd_f64_iexp(bits), SKD_F16_IEXP_MIN);
	if (skd_f64_is_nan(bits)) {
		return skd_f16_pack(sign, SKD_F16_UEXP_MAX, 1u << (SKD_F16_MANTISSA - 1));
	} else if (low > SKD_F16_IEXP_MAX) {
		return skd_f16_pack(sign, SKD_F16_UEXP_MAX, 0);
	}
	const SKDFloat64 mag = SKD_ABS(value);
	const SKDFloat64 scaled = mag * skd_f64_pow2(SKD_F16_MANTISSA - low);
	const SKDUint64 integer = (SKDUint64)scaled;
	const SKDFloat64 rest = scaled - (SKDFloat64)integer;
	const SKDUint32 units = (SKDUint32)integer + (rest > 0.5 || (rest == 0.5 && (integer & 1) != 0));
	const SKDUint32 field = (SKDUint32)(low - SKD_F16_IEXP_MIN) << SKD_F16_MANTISSA;
	return (SKDUint16)(sign << SKD_F16_SIGN | (field + units));
}

static SKDBigintWord skd_bigint_limb(const SKDBigint* big, SKDLength i) {
	return i < skd_array_length(*big) ? skd_array_load(*big, i) : 0;
}

static void skd_bigint_trim(SKDBigint* big) {
	SKDLength length = skd_array_length(*big);
	while (length != 0 && skd_array_load(*big, length - 1) == 0) {
		length--;
	}
	skd_array_resize(*big, length);
}

void skd_bigint_set(SKDBigint* big, SKDUint64 value, SKDLength shift) {
	skd_array_init(*big);
	for (SKDUint32 at = 0; at < 64; at += SKD_BIGINT_WORD_SIZE) {
		skd_array_push(*big, (SKDBigintWord)(value >> at));
	}
	skd_bigint_trim(big);
	skd_bigint_shift(big, shift);
}

SKDBigint* skd_bigint_mul(SKDBigint* big, SKDUint32 factor, SKDUint32 carry) {
	SKDUint64 next = carry;
	for skd_array_each(SKDBigintWord, limb, *big) {
		SKDBigintWord product = 0;
		for (SKDUint32 at = 0; at < SKD_BIGINT_WORD_SIZE; at += 32) {
			next += (SKDUint64)(SKDUint32)(*limb >> at) * factor;
			product |= (SKDBigintWord)(SKDUint32)next << at;
			next >>= 32;
		}
		*limb = product;
	}
	if (next != 0) {
		skd_array_push(*big, (SKDBigintWord)next);
	}
	return big;
}

void skd_bigint_shift(SKDBigint* big, SKDLength bits) {
	const SKDLength length = skd_array_length(*big);
	if (length == 0) {
		return;
	}
	const SKDLength n_words = bits / SKD_BIGINT_WORD_SIZE;
	const SKDUint32 rest = (SKDUint32)(bits % SKD_BIGINT_WORD_SIZE);
	skd_array_store(*big, length, 0);
	for (SKDLength i = length + 1; i-- > 0;) {
		const SKDBigintWord low = i != 0 && rest != 0
			? skd_array_load(*big, i - 1) >> (SKD_BIGINT_WORD_SIZE - rest)
			: 0;
		skd_array_store(*big, i + n_words, (skd_array_load(*big, i) << rest) | low);
	}
	skd_memory_fill(skd_array_begin(*big), 0, sizeof(SKDBigintWord) * n_words);
	skd_array_resize(*big, length + n_words + 1);
	skd_bigint_trim(big);
}

const SKDBigint* skd_bigint_add(SKDBigint* sum, const SKDBigint* left, const SKDBigint* right) {
	const SKDLength length = SKD_MAX(skd_array_length(*left), skd_array_length(*right));
	SKDBigintWord carry = 0;
	for (SKDLength i = 0; i < length; i++) {
		const SKDBigintWord x = skd_bigint_limb(left, i);
		const SKDBigintWord part = x + skd_bigint_limb(right, i);
		const SKDBigintWord limb = part + carry;
		carry = (part < x) | (limb < part);
		skd_array_store(*sum, i, limb);
	}
	skd_array_resize(*sum, length);
	if (carry) {
		skd_array_push(*sum, carry);
	}
	return sum;
}

void skd_bigint_sub(SKDBigint* big, const SKDBigint* right) {
	SKDBigintWord borrow = 0;
	for skd_array_enumerate(i, *big) {
		const SKDBigintWord limb = skd_array_load(*big, i);
		const SKDBigintWord take = skd_bigint_limb(right, i);
		const SKDBigintWord part = limb - take;
		skd_array_store(*big, i, part - borrow);
		borrow = (limb < take) | (part < borrow);
	}
	skd_bigint_trim(big);
}

SKDSint32 skd_bigint_compare(const SKDBigint* left, const SKDBigint* right) {
	const SKDLength length = skd_array_length(*left);
	const SKDLength right_length = skd_array_length(*right);
	if (length != right_length) {
		return length < right_length ? -1 : 1;
	}
	for (SKDLength i = length - 1; i < length; i--) {
		const SKDBigintWord x = skd_array_load(*left, i);
		const SKDBigintWord y = skd_array_load(*right, i);
		if (x != y) {
			return x < y ? -1 : 1;
		}
	}
	return 0;
}

SKDSint32 skd_bigint_bits(const SKDBigint* big) {
	const SKDLength length = skd_array_length(*big);
	if (length == 0) {
		return 0;
	}
	const SKDBigintWord top = skd_array_load(*big, length - 1);
	const SKDSint32 high = top != 0 ? 64 - (SKDSint32)skd_clz(top) : 0;
	return (SKDSint32)(length - 1) * SKD_BIGINT_WORD_SIZE + high;
}

SKDDiagnostic skd_diagnostic_make(SKDStatus status, SKDString file, const SKDLines* lines,
                                  SKDOffset offset)
{
	SKDDiagnostic diag = { SKD_DIAGNOSTIC_ERROR, status, file, offset, 0, 0, { SKD_NULLPTR, 0 } };
	if (lines && skd_slice_data(lines->starts) && offset <= lines->length) {
		skd_lines_find(lines, offset, &diag.line, &diag.column);
	}
	return diag;
}

SKDDiagnostic skd_diagnostic_bare(SKDStatus status) {
	return skd_diagnostic_make(status, skd_string_make(SKD_NULLPTR, 0), SKD_NULLPTR, SKD_OFFSET_NONE);
}

SKDDiagnostic skd_diagnostic_locate_none(const void* udata, SKDLocation at) {
	(void)udata;
	(void)at;
	return skd_diagnostic_bare(SKD_STATUS_INVALID);
}
