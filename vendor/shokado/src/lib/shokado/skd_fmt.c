#include "skd_fmt.h"
#include "skd_stream.h"
#include "skd_math.h"

typedef struct SKDFmtSpec SKDFmtSpec;

struct SKDFmtSpec {
	SKDUint32 width;
	SKDUint8  align;
	SKDUint8  kind;
	SKDBool   zero;
};

static const SKDUint8 SKD_FMT_BITS[] = { 8, 16, 32, 64, 8, 16, 32, 64, 32, 64 };

// Ties round to even.
static SKDBool skd_fmt_accept(const SKDBigint* low, const SKDBigint* high, SKDBool even) {
	const SKDSint32 order = skd_bigint_compare(low, high);
	return even ? order >= 0 : order > 0;
}

static void skd_fmt_shortest(SKDStream* stream, SKDUint64 mantissa, SKDSint32 exponent,
                             const SKDFloatFormat* format)
{
	SKDBigint r, s, plus, minus, sum;
	SKDArray(SKDUint8, 64) digits;
	const SKDBool even = (mantissa & 1) == 0;
	const SKDUint64 hidden = 1ull << (format->precision - 1);
	const SKDBool boundary = mantissa == hidden && exponent > format->minimum;
	const SKDUint32 up = exponent >= 0 ? (SKDUint32)exponent : 0;
	const SKDUint32 down = exponent < 0 ? (SKDUint32)-exponent : 0;
	SKDBool low = false, high = false;
	SKDSint32 k = 0;
	skd_array_init(digits);
	skd_bigint_set(&r, mantissa, up + 1 + boundary);
	skd_bigint_set(&s, 1, down + 1 + boundary);
	skd_bigint_set(&plus, 1, up + boundary);
	skd_bigint_set(&minus, 1, up);
	// (r + plus) / s is scaled into [1/10, 1).
	for (; skd_fmt_accept(skd_bigint_add(&sum, &r, &plus), &s, even); k++) {
		skd_bigint_mul(&s, 10, 0);
	}
	for (; !skd_fmt_accept(skd_bigint_mul(&sum, 10, 0), &s, even); k--) {
		skd_bigint_mul(&r, 10, 0);
		skd_bigint_mul(&plus, 10, 0);
		skd_bigint_mul(&minus, 10, 0);
	}
	do {
		skd_bigint_mul(&r, 10, 0);
		skd_bigint_mul(&plus, 10, 0);
		skd_bigint_mul(&minus, 10, 0);
		SKDUint32 digit = 0;
		for (; skd_bigint_compare(&r, &s) >= 0; digit++) {
			skd_bigint_sub(&r, &s);
		}
		low = skd_fmt_accept(&minus, &r, even);
		high = skd_fmt_accept(skd_bigint_add(&sum, &r, &plus), &s, even);
		const SKDBigint* const twice = skd_bigint_add(&sum, &r, &r);
		const SKDBool round = low && high ? skd_bigint_compare(twice, &s) >= 0 : high;
		skd_array_push(digits, (SKDUint8)('0' + digit + round));
	} while (!low && !high);
	const SKDLength n_digits = skd_array_length(digits);
	const SKDString text = skd_string_make(skd_array_begin(digits), n_digits);
	if (k > -5 && k <= 0) {
		skd_stream_print(stream, SKD_STRING("0."));
		skd_stream_print_repeat(stream, '0', (SKDLength)-k);
		skd_stream_print(stream, text);
		return;
	}
	const SKDBool fixed = k > 0 && k <= 9;
	const SKDLength point = fixed ? (SKDLength)k : 1;
	skd_stream_print(stream, skd_string_slice(text, 0, point));
	if (point >= n_digits) {
		skd_stream_print_repeat(stream, '0', point - n_digits);
		skd_stream_print(stream, SKD_STRING(".0"));
	} else {
		skd_stream_print_char(stream, '.');
	}
	skd_stream_print(stream, skd_string_drop(text, point));
	if (!fixed) {
		skd_fmt(stream, "e{}", k - 1);
	}
}

// Shortest decimal that reads back as the same float.
static SKDBool skd_fmt_real(SKDStream* stream, const SKDAny* any, SKDUint8 kind) {
	const SKDFloat64 value = any->tag == SKD_TAG_F32
		? *(const SKDFloat32*)any->data
		: *(const SKDFloat64*)any->data;
	const SKDUint64 raw = skd_f64_bits(value);
	if (kind == 'a') {
		// Exact hexadecimal value of a float.
		const SKDUint32 exponent = skd_f64_uexp(raw);
		SKDUint64 mantissa = skd_f64_mantissa(raw);
		SKDUint32 digits = SKD_F64_MANTISSA / 4;
		if (skd_f64_sign(raw)) {
			skd_stream_print_char(stream, '-');
		}
		if (exponent == SKD_F64_UEXP_MAX) {
			skd_stream_print(stream, mantissa ? SKD_STRING("nan") : SKD_STRING("inf"));
			return true;
		}
		skd_stream_print(stream, exponent ? SKD_STRING("0x1") : SKD_STRING("0x0"));
		for (; digits != 0 && (mantissa & 0xf) == 0; digits--) {
			mantissa >>= 4;
		}
		if (digits != 0) {
			skd_stream_print_char(stream, '.');
			skd_stream_print_base(stream, mantissa, 16, digits);
		}
		skd_stream_print_char(stream, 'p');
		skd_stream_print_s64(stream, exponent ? skd_f64_iexp(raw) : SKD_F64_IEXP_MIN);
		return true;
	}
	const SKDUint32 bits = kind == 'h' ? 16 : SKD_FMT_BITS[any->tag];
	const SKDFloatFormat* const format = skd_float_format(bits);
	const SKDSint32 field = (SKDSint32)skd_f64_uexp(raw);
	SKDUint64 mantissa = skd_f64_mantissa(raw);
	SKDSint32 exponent = SKD_F64_IEXP_MIN - SKD_F64_MANTISSA;
	if (field != 0) {
		mantissa |= 1ull << SKD_F64_MANTISSA;
		exponent = skd_f64_iexp(raw) - SKD_F64_MANTISSA;
	}
	// Rounding is to the precision of the target, or to fewer bits where the target is subnormal.
	// No target is wider than the f64 the value comes from, so the result is either normalized or
	// at the smallest exponent.
	SKDSint32 shift = (mantissa != 0 ? 64 - (SKDSint32)skd_clz(mantissa) : 0) - format->precision;
	shift = SKD_MAX(shift, format->minimum - exponent);
	if (shift >= 64) {
		mantissa = 0;
	} else if (mantissa != 0 && shift > 0) {
		const SKDUint64 half = 1ull << (shift - 1);
		const SKDUint64 rest = mantissa & ((half << 1) - 1);
		const SKDUint64 truncated = mantissa >> shift;
		mantissa = truncated + (rest > half || (rest == half && (truncated & 1)));
		exponent += shift;
		if (mantissa >> format->precision) {
			mantissa >>= 1;
			exponent++;
		}
	}
	const SKDBool overflow = mantissa != 0 && exponent > format->maximum;
	const SKDBool finite = field != SKD_F64_UEXP_MAX && !overflow;
	if (finite && skd_f64_sign(raw)) {
		skd_stream_print_char(stream, '-');
	}
	if (!finite) {
		const SKDString msg = value != value
			? SKD_STRING("nan")
			: (value < 0.0 ? SKD_STRING("-inf") : SKD_STRING("inf"));
		skd_stream_print(stream, msg);
	} else if (mantissa == 0) {
		skd_stream_print(stream, SKD_STRING("0.0"));
	} else {
		skd_fmt_shortest(stream, mantissa, exponent, format);
	}
	return kind == 0 || kind == 'h';
}

// Zero fill goes between the sign and the digits. Zero filled text is always right aligned.
static void skd_fmt_pad(SKDStream* stream, SKDString text, SKDFmtSpec spec, SKDBool numeric) {
	const SKDLength n = skd_string_length(text);
	const SKDLength fill = spec.width > n ? spec.width - n : 0;
	if (!spec.zero && spec.align != '>' && (spec.align != 0 || !numeric)) {
		skd_stream_print(stream, text);
		skd_stream_print_repeat(stream, ' ', fill);
		return;
	}
	const SKDLength sign = spec.zero && skd_string_at(text, 0) == '-';
	skd_stream_print(stream, skd_string_slice(text, 0, sign));
	skd_stream_print_repeat(stream, spec.zero ? '0' : ' ', fill);
	skd_stream_print(stream, skd_string_drop(text, sign));
}

static SKDBool skd_fmt_value(SKDStream* stream, const SKDAny* any, SKDFmtSpec spec) {
	const SKDBool numeric = any->tag < SKD_TAG_BOOL;
	if (any->tag == SKD_TAG_STRING) {
		skd_fmt_pad(stream, *(const SKDString*)any->data, spec, false);
		return spec.kind == 0 && !spec.zero;
	}
	// Pointers are printed by the display of the stream.
	if (any->tag >= SKD_TAG_POINTER) {
		stream->display(stream, any->data, any->tag);
		return spec.kind == 0 && !spec.zero && spec.width == 0;
	}
	SKDUint8 bytes[80];
	SKDMemoryStream memory;
	const SKDString buffer = skd_string_make(bytes, sizeof bytes);
	SKDStream* const scratch = skd_memory_stream_init(&memory, buffer);
	SKDBool valid = spec.kind == 0;
	if (any->tag == SKD_TAG_F32 || any->tag == SKD_TAG_F64) {
		valid = skd_fmt_real(scratch, any, spec.kind);
	} else if (any->tag != SKD_TAG_BOOL) {
		const SKDUint32 bits = SKD_FMT_BITS[any->tag];
		const SKDUint64 mask = bits == 64 ? ~0ull : (1ull << bits) - 1;
		const void* const data = any->data;
		SKDUint64 value = 0;
		// Signed values are sign extended.
		switch (any->tag) {
		case SKD_TAG_S8:  value = (SKDUint64)*(const SKDSint8*)data;  break;
		case SKD_TAG_S16: value = (SKDUint64)*(const SKDSint16*)data; break;
		case SKD_TAG_S32: value = (SKDUint64)*(const SKDSint32*)data; break;
		case SKD_TAG_S64: value = (SKDUint64)*(const SKDSint64*)data; break;
		case SKD_TAG_U8:  value = *(const SKDUint8*)data;             break;
		case SKD_TAG_U16: value = *(const SKDUint16*)data;            break;
		case SKD_TAG_U32: value = *(const SKDUint32*)data;            break;
		default:          value = *(const SKDUint64*)data;            break;
		}
		if (spec.kind != 0) {
			skd_stream_print_base(scratch, value & mask, spec.kind == 'x' ? 16 : 2, 1);
		} else if (any->tag <= SKD_TAG_S64) {
			skd_stream_print_s64(scratch, (SKDSint64)value);
		} else {
			skd_stream_print_u64(scratch, value);
		}
		valid = spec.kind == 0 || spec.kind == 'x' || spec.kind == 'b';
	} else {
		const SKDBool truth = *(const SKDBool*)any->data;
		skd_stream_print(scratch, truth ? SKD_STRING("true") : SKD_STRING("false"));
	}
	if (!valid || (spec.zero && !numeric)) {
		return false;
	}
	const SKDString text = skd_string_make(bytes, scratch->offset);
	skd_fmt_pad(stream, text, spec, numeric);
	return true;
}

static SKDBool skd_fmt_parse_spec(SKDString format, SKDLength* at, SKDFmtSpec* spec) {
	SKDLength i = *at + 1;
	skd_memory_fill(spec, 0, sizeof *spec);
	if (skd_string_at(format, i) == ':') {
		i++;
		const SKDUint8 align = skd_string_at(format, i);
		if (align == '<' || align == '>') {
			spec->align = align;
			i++;
		}
		spec->zero = skd_string_at(format, i) == '0';
		i += spec->zero;
		for (; skd_char_is_digit(skd_string_at(format, i)); i++) {
			spec->width = spec->width * 10 + skd_char_digit(skd_slice_load(format, i));
			if (spec->width > SKD_FMT_WIDTH_LIMIT) {
				return false;
			}
		}
		const SKDUint8 c = skd_string_at(format, i);
		if (c == 'x' || c == 'b' || c == 'a' || c == 'h') {
			spec->kind = c;
			i++;
		}
	}
	if (skd_string_at(format, i) != '}') {
		return false;
	}
	*at = i + 1;
	return true;
}

SKDBool skd_fmt_(SKDStream* stream, SKDString format, const SKDAny* args, SKDLength count) {
	SKDLength used = 0;
	for (SKDLength n = skd_string_length(format), at = 0; at < n;) {
		const SKDString rest = skd_string_drop(format, at);
		const SKDLength end = at + skd_string_until(rest, SKD_STRING("{}"));
		const SKDUint8 c = skd_string_at(format, end);
		SKDFmtSpec spec;
		skd_stream_write(stream, skd_slice_data(format) + at, end - at);
		at = end;
		if (at == n) {
			break;
		} else if (skd_string_at(format, at + 1) == c) {
			skd_stream_print_char(stream, c);
			at += 2;
		} else if (c == '}' || used == count || !skd_fmt_parse_spec(format, &at, &spec)) {
			return false;
		} else if (!skd_fmt_value(stream, &args[used], spec)) {
			return false;
		} else {
			used++;
		}
	}
	return used == count;
}
