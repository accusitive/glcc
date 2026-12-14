#include "skd_const.h"
#include "skd_math.h"
#include "skd_system.h"

static const SKDOperatorRow SKD_CONST_OPERATORS[] = {
#define SKD(name, text, bools, sints, uints, floats, enums, matrices) \
	{ SKD_STRING_INIT(text), \
	  bools * SKD_KINDS_BOOL | sints * SKD_KINDS_SINT | uints * SKD_KINDS_UINT \
	    | floats * SKD_KINDS_FLOAT, \
	  enums, matrices },
#include "tab/operator.inl"
};

const SKDOperatorRow* skd_operator_row(SKDOperator op) {
	return &SKD_CONST_OPERATORS[op];
}

// Base of literal from its prefix, 10 without one. Zero when radix does not match.
static SKDUint32 skd_const_base(SKDString text, SKDUint32 radix) {
	const SKDUint32 prefix = skd_string_length(text) > 2 && *skd_slice_data(text) == '0'
		? skd_char_radix(skd_slice_load(text, 1))
		: 0;
	const SKDUint32 base = prefix ? prefix : 10;
	return radix == SKD_CONST_RADIX_ANY || radix == base ? base : 0;
}

SKDBool skd_const_parse_integer(SKDString text, SKDUint32 radix, SKDUint64* value) {
	const SKDUint64 base = skd_const_base(text, radix);
	SKDLength n_digits = 0;
	SKDUint64 result = 0;
	if (!base) {
		return false;
	}
	for (SKDLength n = skd_string_length(text), i = base == 10 ? 0 : 2; i < n; i++) {
		const SKDUint8 c = skd_slice_load(text, i);
		const SKDUint64 digit = skd_char_digit(c);
		if (c == '_') {
			continue;
		} else if (digit >= base || result > (0xffffffffffffffffull - digit) / base) {
			return false;
		}
		result = result * base + digit;
		n_digits++;
	}
	*value = result;
	return n_digits != 0;
}

#define SKD_CONST_DIGITS 120

static SKDUint64 skd_const_quotient(SKDBigint a, SKDBigint b, SKDSint32 shift, SKDSint32 width,
                                    SKDSint32* half)
{
	SKDUint64 quotient = 0;
	skd_bigint_shift(shift > 0 ? &a : &b, (SKDLength)SKD_ABS(shift));
	for (SKDSint32 i = width; i >= 0; i--) {
		SKDBigint part = b;
		skd_bigint_shift(&part, (SKDLength)i);
		if (skd_bigint_compare(&a, &part) >= 0) {
			skd_bigint_sub(&a, &part);
			quotient |= 1ull << i;
		}
	}
	skd_bigint_shift(&a, 1);
	*half = skd_bigint_compare(&a, &b);
	return quotient;
}

static SKDUint64 skd_const_nearest(SKDBigint a, SKDSint64 exponent, const SKDFloatFormat* format) {
	const SKDSint32 width = format->precision;
	SKDBigint b;
	SKDSint32 half = 0;
	skd_bigint_set(&b, 1, 0);
	for (; exponent > 0; exponent--) {
		skd_bigint_mul(&a, 10, 0);
	}
	for (; exponent < 0; exponent++) {
		skd_bigint_mul(&b, 10, 0);
	}
	SKDSint32 shift = width - 1 - (skd_bigint_bits(&a) - skd_bigint_bits(&b));
	SKDUint64 quotient = skd_const_quotient(a, b, shift, width, &half);
	if (quotient < 1ull << (width - 1)) {
		quotient = skd_const_quotient(a, b, ++shift, width, &half);
	}
	if (-shift < format->minimum) {
		shift = -format->minimum;
		quotient = skd_const_quotient(a, b, shift, width, &half);
	}
	quotient += half > 0 || (half == 0 && (quotient & 1) != 0);
	if (quotient >> width != 0) {
		quotient >>= 1;
		shift--;
	}
	if (-shift > format->maximum) {
		return skd_f32_pack(0, SKD_F32_UEXP_MAX, 0);
	}
	return skd_f32_bits((SKDFloat32)((SKDFloat64)quotient * skd_f64_pow2(-shift)));
}

static SKDUint64 skd_const_integral(SKDScalarType scalar, SKDUint64 magnitude, SKDBool negative) {
	SKDBigint big;
	skd_bigint_set(&big, magnitude, 0);
	const SKDFloatFormat* const format = skd_float_format(scalar.bits);
	const SKDUint64 value = magnitude != 0 ? skd_const_nearest(big, 0, format) : 0;
	return value | (SKDUint64)negative << SKD_F32_SIGN;
}

// Exponent after 'e' or 'E', zero without one. False on invalid character or no digit after sign.
static SKDBool skd_const_parse_exponent(SKDString text, SKDSint64* exponent) {
	const SKDLength n = skd_string_length(text);
	const SKDLength start = skd_string_until(text, SKD_STRING("eE")) + 1;
	const SKDUint8 sign = skd_string_at(text, start);
	const SKDLength from = start + (sign == '-' || sign == '+');
	SKDSint64 scale = 0;
	if (start <= n && !skd_char_is_digit(skd_string_at(text, from))) {
		return false;
	}
	for (SKDLength i = from; i < n; i++) {
		const SKDUint8 c = skd_slice_load(text, i);
		if (skd_char_is_digit(c)) {
			scale = SKD_MIN(scale * 10 + (c - '0'), 100000);
		} else if (c != '_') {
			return false;
		}
	}
	*exponent = sign == '-' ? -scale : scale;
	return true;
}

SKDBool skd_const_truncate(SKDString text, SKDBool negate, SKDUint64* magnitude) {
	const SKDLength end = skd_string_until(text, SKD_STRING("eE"));
	SKDSint64 n_digits = 0;
	SKDUint64 result = 0;
	skd_const_parse_exponent(text, &n_digits);
	for (SKDLength i = 0; i < end && skd_slice_load(text, i) != '.'; i++) {
		n_digits += skd_char_is_digit(skd_slice_load(text, i));
	}
	for (SKDLength i = 0; i < end && n_digits > 0; i++) {
		const SKDUint8 c = skd_slice_load(text, i);
		const SKDUint64 digit = (SKDUint64)(c - '0');
		if (!skd_char_is_digit(c)) {
			continue;
		} else if (result > (~0ull - digit) / 10) {
			return false;
		}
		result = result * 10 + digit;
		n_digits--;
	}
	for (; result != 0 && n_digits > 0; n_digits--) {
		if (result > ~0ull / 10) {
			return false;
		}
		result *= 10;
	}
	*magnitude = result;
	return !negate || result <= 1ull << 63;
}

SKDBool skd_const_parse(SKDString text, SKDUint32 radix, const SKDType* type, SKDUint64* bits) {
	const SKDScalarType scalar = skd_type_scalar_of(type);
	if (skd_const_base(text, radix) != 10) {
		SKDUint64 integer = 0;
		const SKDBool parsed = skd_const_parse_integer(text, radix, &integer);
		*bits = skd_const_integral(scalar, integer, false);
		return parsed;
	}
	const SKDLength end = skd_string_until(text, SKD_STRING("eE"));
	SKDBigint digits;
	SKDSint64 exponent = 0;
	SKDLength n_digits = 0;
	SKDBool fraction = false;
	SKDBool sticky = false;
	if (!skd_char_is_digit(skd_string_at(text, 0)) || !skd_const_parse_exponent(text, &exponent)) {
		return false;
	}
	skd_bigint_set(&digits, 0, 0);
	for (SKDLength i = 0; i < end; i++) {
		const SKDUint8 c = skd_slice_load(text, i);
		const SKDUint32 digit = (SKDUint32)(c - '0');
		if (c == '_') {
			continue;
		} else if (c == '.' && !fraction) {
			fraction = true;
		} else if (digit > 9) {
			return false;
		} else if (n_digits < SKD_CONST_DIGITS && (n_digits != 0 || digit != 0)) {
			skd_bigint_mul(&digits, 10, digit);
			n_digits++;
			exponent -= fraction;
		} else if (n_digits == 0) {
			exponent -= fraction;
		} else {
			sticky = sticky || digit != 0;
			exponent += !fraction;
		}
	}
	if (sticky) {
		skd_bigint_mul(&digits, 10, 1);
		n_digits++;
		exponent--;
	}
	const SKDSint64 lead = (SKDSint64)n_digits - 1 + exponent;
	if (n_digits == 0 || lead < -47) {
		*bits = 0;
	} else if (lead > 38) {
		*bits = skd_f32_pack(0, SKD_F32_UEXP_MAX, 0);
	} else {
		*bits = skd_const_nearest(digits, exponent, skd_float_format(scalar.bits));
	}
	return true;
}

SKDLength skd_const_offset(const SKDType* type, SKDLength index) {
	if (type->kind != SKD_TYPE_KIND_STRUCT) {
		return index * skd_const_count(skd_type_member(type, 0));
	}
	const SKDTypeField* const fields = skd_type_struct_fields(type);
	SKDLength offset = 0;
	for (SKDLength i = 0; i < index; i++) {
		offset += skd_const_count(fields[i].type);
	}
	return offset;
}

SKDBool skd_const_init(SKDContext* ctx, SKDConst* constant, const SKDAllocator* allocator,
                       const SKDType* type)
{
	const SKDLength n_values = skd_const_count(type);
	constant->type = type;
	constant->values = skd_agg(SKDLanes){ SKD_NULLPTR, 0 };
	if (!skd_const_bounded(type)) {
		return false;
	} else if (n_values == 0) {
		return true;
	}
	SKDUint64* const values = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint64, n_values, true);
	constant->values = skd_agg(SKDLanes){ values, n_values };
	return values;
}

SKDLength skd_const_copy(SKDConst* out, SKDLength offset, const SKDConst* in) {
	const SKDLength n_values = skd_slice_length(in->values);
	const SKDLength size = sizeof(SKDUint64) * n_values;
	skd_memory_copy(skd_slice_data(out->values) + offset, skd_slice_data(in->values), size);
	return offset + n_values;
}

static SKDUint64 skd_const_wrap(SKDScalarType scalar, SKDUint64 value) {
	const SKDUint32 bits = scalar.bits;
	const SKDUint64 mask = bits == 64 ? ~0ull : (1ull << bits) - 1;
	const SKDUint64 top = mask ^ (mask >> 1);
	if (scalar.kind == SKD_SCALAR_KIND_BOOL) {
		return value != 0;
	} else if (scalar.kind != SKD_SCALAR_KIND_SINT) {
		return scalar.kind == SKD_SCALAR_KIND_UINT ? value & mask : value;
	}
	// Emulate signed wrap by flipping the sign bit and subtracting it back. The subtraction
	// sign-extends the low bits.
	return ((value & mask) ^ top) - top;
}

SKDUint64 skd_const_normalize(const SKDType* type, SKDUint64 value) {
	return skd_const_wrap(skd_type_scalar_of(type), value);
}

SKDUint64 skd_const_encode(SKDScalarType scalar, SKDUint64 value) {
	const SKDUint64 mask = scalar.bits == 64 ? ~0ull : (1ull << scalar.bits) - 1;
	if (scalar.kind != SKD_SCALAR_KIND_FLOAT) {
		return scalar.kind == SKD_SCALAR_KIND_BOOL ? value != 0 : value & mask;
	}
	const SKDUint32 bits = (SKDUint32)value;
	return scalar.bits == 16 ? skd_f16_from_f32(skd_f32_from_bits(bits)) : bits;
}

void skd_const_store(const SKDType* type, SKDUint8* at, const SKDUint64* lanes, SKDLength* i) {
	const SKDType* const under = skd_type_underlying(type);
	if (under->kind == SKD_TYPE_KIND_SCALAR) {
		const SKDScalarType scalar = skd_type_scalar_of(under);
		const SKDUint64 bits = skd_const_encode(scalar, lanes[(*i)++]);
		skd_const_store_bits(at, scalar.bits / 8, bits);
		return;
	}
	for (SKDLength n = skd_type_length(under), k = 0; k < n; k++) {
		skd_const_store(skd_type_member(under, k), at + skd_layout_offset(under, k), lanes, i);
	}
}

void skd_const_load(const SKDType* type, const SKDUint8* at, SKDUint64* lanes, SKDLength* i) {
	const SKDType* const under = skd_type_underlying(type);
	if (under->kind == SKD_TYPE_KIND_SCALAR) {
		const SKDScalarType scalar = skd_type_scalar_of(under);
		const SKDUint64 bits = skd_const_load_bits(at, scalar.bits / 8);
		lanes[(*i)++] = skd_const_decode(scalar, bits);
		return;
	}
	for (SKDLength n = skd_type_length(under), k = 0; k < n; k++) {
		skd_const_load(skd_type_member(under, k), at + skd_layout_offset(under, k), lanes, i);
	}
}

SKDUint64 skd_const_decode(SKDScalarType scalar, SKDUint64 bits) {
	if (scalar.kind != SKD_SCALAR_KIND_FLOAT) {
		return skd_const_wrap(scalar, bits);
	}
	return scalar.bits == 16 ? skd_f32_bits(skd_f32_from_f16((SKDUint16)bits)) : (SKDUint32)bits;
}

SKDUint64 skd_const_real(const SKDType* type, SKDFloat64 value) {
	if (skd_type_scalar_of(type).bits == 16) {
		return skd_f32_bits(skd_f32_from_f16(skd_f16_from_f64(value)));
	}
	return skd_f32_bits((SKDFloat32)value);
}

SKDUint64 skd_const_round(const SKDType* type, SKDUint64 lane) {
	const SKDScalarType scalar = skd_type_scalar_of(type);
	const SKDUint32 bits = (SKDUint32)lane;
	if (scalar.kind != SKD_SCALAR_KIND_FLOAT || scalar.bits != 16 || skd_f32_is_nan(bits)) {
		return lane;
	}
	return skd_f32_bits(skd_f32_from_f16(skd_f16_from_f32(skd_f32_from_bits(bits))));
}

SKDUint64 skd_const_pack(SKDUint64 single, SKDUint64 half) {
	return half << 32 | single;
}

SKDUint64 skd_const_number(const SKDType* type, SKDSint64 number) {
	const SKDBool param = type->kind == SKD_TYPE_KIND_PARAM;
	const SKDUint64 real = skd_f32_bits((SKDFloat32)number);
	if (param && skd_const_floating(type)) {
		return skd_const_pack(real, skd_const_round(&SKD_TYPE_F16, real));
	} else if (!param && skd_type_is_float(type)) {
		return skd_const_round(type, real);
	}
	return (SKDUint64)number;
}

SKDUint64 skd_const_instantiate(SKDUint64 generic, const SKDType* param, const SKDType* type) {
	const SKDScalarType scalar = skd_type_scalar_of(type);
	const SKDBool negative = (SKDSint64)generic < 0;
	if (skd_const_floating(param)) {
		return (SKDUint32)(scalar.bits == 16 ? generic >> 32 : generic);
	} else if (scalar.kind == SKD_SCALAR_KIND_FLOAT) {
		return skd_const_integral(scalar, negative ? 0 - generic : generic, negative);
	}
	return skd_const_wrap(scalar, generic);
}

SKDStatus skd_const_lookup(SKDContext* ctx, const SKDAllocator* allocator, const SKDConst* table,
                           const SKDConst* key, SKDConst* result, SKDString* error)
{
	const SKDType* const from = table->type;
	const SKDType* const keys = skd_type_key(from);
	const SKDType* const elem = skd_type_elem(from);
	const SKDLength length = skd_const_count(elem);
	SKDUint64 position = 0;
	if (!skd_type_key_find(keys, skd_slice_load(key->values, 0), &position)) {
		*error = SKD_STRING("out of range index");
		return SKD_STATUS_INVALID;
	} else if (!skd_const_init(ctx, result, allocator, elem)) {
		return SKD_STATUS_OOM;
	}
	const SKDUint64* const source = skd_slice_data(table->values) + position * length;
	skd_memory_copy(skd_slice_data(result->values), source, sizeof(SKDUint64) * length);
	return SKD_STATUS_OK;
}

SKDBool skd_const_swizzle(SKDContext* ctx, const SKDAllocator* allocator, const SKDConst* base,
                          SKDString components, const SKDType* type, SKDConst* result)
{
	const SKDBool real = skd_type_is_float(base->type);
	const SKDUint64 one = real ? skd_f32_bits(1.0f) : 1;
	if (!skd_const_init(ctx, result, allocator, type)) {
		return false;
	}
	for (SKDLength n = skd_string_length(components), i = 0; i < n; i++) {
		const SKDUint8 c = skd_slice_load(components, i);
		const SKDLength at = skd_char_lane(c);
		const SKDUint64 literal = c == '1' ? one : 0;
		skd_slice_store(result->values, i, at < 8 ? skd_slice_load(base->values, at % 4) : literal);
	}
	return true;
}
