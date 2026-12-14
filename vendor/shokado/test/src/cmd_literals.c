#include "cmd.h"

#include <skd_const.h>
#include <skd_math.h>
#include <skd_type.h>

#define LITERALS_LIMBS 96
#define LITERALS_TEXT  1024
#define LITERALS_RUNS  2000

typedef struct Big               Big;
typedef struct LiteralsText      LiteralsText;
typedef struct LiteralsSemantics LiteralsSemantics;

struct Big {
	SKDUint32 limbs[LITERALS_LIMBS];
	SKDUint32 count;
	SKDBool   overflow;
};

struct LiteralsText {
	SKDUint8  data[LITERALS_TEXT];
	SKDLength length;
};

struct LiteralsSemantics {
	SKDSint32 precision;
	SKDSint32 min_exponent;
	SKDSint32 max_exponent;
};

static const LiteralsSemantics LITERALS_SEMANTICS[2] = { { 24, -126, 127 }, { 11, -14, 15 } };

static const SKDString LITERALS_CASES[] = {
	SKD_STRING_INIT("0.0"), SKD_STRING_INIT("1.0"), SKD_STRING_INIT("0.1"),
	SKD_STRING_INIT("3.14159"), SKD_STRING_INIT("1e10"), SKD_STRING_INIT("1e38"),
	SKD_STRING_INIT("3.4028235e38"), SKD_STRING_INIT("3.4028236e38"), SKD_STRING_INIT("1e39"),
	SKD_STRING_INIT("1e-38"), SKD_STRING_INIT("1.17549435e-38"), SKD_STRING_INIT("1.4e-45"),
	SKD_STRING_INIT("7.006492321624085e-46"), SKD_STRING_INIT("7.006492321624086e-46"),
	SKD_STRING_INIT("1e-46"), SKD_STRING_INIT("1e-50"), SKD_STRING_INIT("65504.0"),
	SKD_STRING_INIT("65519.99"), SKD_STRING_INIT("65520.0"), SKD_STRING_INIT("6e-8"),
	SKD_STRING_INIT("5.960464477539063e-8"), SKD_STRING_INIT("2.9802322387695312e-8"),
	SKD_STRING_INIT("2.9802322387695313e-8"), SKD_STRING_INIT("1.0000000596046447753906249999"),
	SKD_STRING_INIT("1.000000059604644775390625"), SKD_STRING_INIT("1.0000000596046447753906250001"),
	SKD_STRING_INIT("16777217"), SKD_STRING_INIT("16777217.0"), SKD_STRING_INIT("0x1000001"),
	SKD_STRING_INIT("0b11"), SKD_STRING_INIT("0o17"), SKD_STRING_INIT("1_000.5"),
	SKD_STRING_INIT("0_1.5"), SKD_STRING_INIT("123456789012345678901234567890"),
	SKD_STRING_INIT("1e100000"), SKD_STRING_INIT("1e-100000"), SKD_STRING_INIT("2049"),
	SKD_STRING_INIT("2050")
};

static const SKDString LITERALS_MALFORMED[] = {
	SKD_STRING_INIT(""), SKD_STRING_INIT("_"), SKD_STRING_INIT("."), SKD_STRING_INIT("e5"),
	SKD_STRING_INIT("1e"), SKD_STRING_INIT("1e+"), SKD_STRING_INIT("1.2.3"), SKD_STRING_INIT("abc"),
	SKD_STRING_INIT("12z"), SKD_STRING_INIT("0x_"), SKD_STRING_INIT("0b2")
};

static void big_set(Big* big, SKDUint64 value) {
	big->limbs[0] = (SKDUint32)value;
	big->limbs[1] = (SKDUint32)(value >> 32);
	big->count = (value != 0) + (value >> 32 != 0);
	big->overflow = false;
}

static void big_trim(Big* big) {
	for (; big->count != 0 && big->limbs[big->count - 1] == 0; big->count--) {
	}
}

static void big_mul_add(Big* big, SKDUint32 mul, SKDUint32 add) {
	SKDUint64 carry = add;
	for (SKDUint32 n = big->count, i = 0; i < n; i++) {
		const SKDUint64 product = (SKDUint64)big->limbs[i] * mul + carry;
		big->limbs[i] = (SKDUint32)product;
		carry = product >> 32;
	}
	if (carry != 0 && big->count == LITERALS_LIMBS) {
		big->overflow = true;
	} else if (carry != 0) {
		big->limbs[big->count++] = (SKDUint32)carry;
	}
}

static void big_shift(Big* big, SKDUint32 bits) {
	const SKDUint32 words = bits / 32;
	const SKDUint32 rest = bits % 32;
	SKDUint32 limbs[LITERALS_LIMBS + 1];
	if (big->count == 0) {
		return;
	} else if (big->count + words + 1 > LITERALS_LIMBS) {
		big->overflow = true;
		return;
	}
	skd_memory_fill(limbs, 0, sizeof limbs);
	for (SKDUint32 n = big->count, i = 0; i < n; i++) {
		const SKDUint64 wide = (SKDUint64)big->limbs[i] << rest;
		limbs[i + words] |= (SKDUint32)wide;
		limbs[i + words + 1] |= (SKDUint32)(wide >> 32);
	}
	big->count += words + 1;
	skd_memory_copy(big->limbs, limbs, sizeof *limbs * big->count);
	big_trim(big);
}

static int big_compare(const Big* a, const Big* b) {
	if (a->count != b->count) {
		return a->count < b->count ? -1 : 1;
	}
	for (SKDUint32 i = a->count; i-- > 0;) {
		if (a->limbs[i] != b->limbs[i]) {
			return a->limbs[i] < b->limbs[i] ? -1 : 1;
		}
	}
	return 0;
}

static void big_subtract(Big* a, const Big* b) {
	SKDUint64 borrow = 0;
	for (SKDUint32 n = a->count, i = 0; i < n; i++) {
		const SKDUint64 take = (SKDUint64)(i < b->count ? b->limbs[i] : 0) + borrow;
		const SKDUint64 limb = a->limbs[i];
		a->limbs[i] = (SKDUint32)(limb - take);
		borrow = limb < take;
	}
	big_trim(a);
}

static SKDSint32 big_bits(const Big* big) {
	SKDSint32 bits = big->count == 0 ? 0 : (SKDSint32)(big->count - 1) * 32;
	for (SKDUint32 top = big->count == 0 ? 0 : big->limbs[big->count - 1]; top != 0; top >>= 1) {
		bits++;
	}
	return bits;
}

static SKDUint32 big_divide(Big* big, SKDUint32 divisor) {
	SKDUint64 rest = 0;
	for (SKDUint32 i = big->count; i-- > 0;) {
		const SKDUint64 wide = rest << 32 | big->limbs[i];
		big->limbs[i] = (SKDUint32)(wide / divisor);
		rest = wide % divisor;
	}
	big_trim(big);
	return (SKDUint32)rest;
}

static SKDFloat64 literals_nearest(const Big* num, const Big* den, SKDSint64 magnitude,
                                   const LiteralsSemantics* sem, SKDBool* overflow)
{
	Big a = *num;
	Big b = *den;
	SKDUint64 q = 0;
	SKDSint32 e = big_bits(num) - big_bits(den);
	if (num->count == 0 || magnitude < -48) {
		return 0.0;
	} else if (magnitude > 40) {
		return 1.0 / 0.0;
	}
	big_shift(e >= 0 ? &b : &a, (SKDUint32)SKD_ABS(e));
	e -= big_compare(&a, &b) < 0;
	*overflow = *overflow || a.overflow || b.overflow;
	const SKDSint32 s = SKD_MAX(e, sem->min_exponent) - sem->precision + 1;
	a = *num;
	b = *den;
	big_shift(s >= 0 ? &b : &a, (SKDUint32)SKD_ABS(s));
	for (SKDSint32 bit = sem->precision + 1; bit >= 0; bit--) {
		Big t = b;
		big_shift(&t, (SKDUint32)bit);
		*overflow = *overflow || t.overflow;
		if (big_compare(&a, &t) >= 0) {
			big_subtract(&a, &t);
			q |= (SKDUint64)1 << bit;
		}
	}
	big_shift(&a, 1);
	const int half = big_compare(&a, &b);
	q += half > 0 || (half == 0 && (q & 1) != 0);
	*overflow = *overflow || a.overflow || b.overflow;
	SKDSint32 top = -1;
	for (SKDUint64 bits = q; bits != 0; bits >>= 1) {
		top++;
	}
	if (q != 0 && top + s > sem->max_exponent) {
		return 1.0 / 0.0;
	}
	SKDFloat64 value = (SKDFloat64)q;
	for (SKDSint32 n = s; n > 0; n--) {
		value *= 2.0;
	}
	for (SKDSint32 n = s; n < 0; n++) {
		value *= 0.5;
	}
	return value;
}

static SKDUint64 literals_random(SKDUint64* seed, SKDUint64 low, SKDUint64 high) {
	*seed ^= *seed << 13;
	*seed ^= *seed >> 7;
	*seed ^= *seed << 17;
	return low + *seed % (high - low + 1);
}

static void literals_append(LiteralsText* text, SKDUint8 c, SKDLength count) {
	for (; count != 0 && text->length < LITERALS_TEXT; count--) {
		text->data[text->length++] = c;
	}
}

static void literals_format(const LiteralsText* digits, SKDLength places, LiteralsText* text) {
	const SKDLength whole = digits->length > places ? digits->length - places : 0;
	text->length = 0;
	for (SKDLength i = 0; i < whole; i++) {
		literals_append(text, digits->data[i], 1);
	}
	if (places == 0) {
		return;
	}
	literals_append(text, '0', whole == 0);
	literals_append(text, '.', 1);
	literals_append(text, '0', places - (digits->length - whole));
	for (SKDLength n = digits->length, i = whole; i < n; i++) {
		literals_append(text, digits->data[i], 1);
	}
}

static void literals_halfway(SKDUint64* seed, const LiteralsSemantics* sem, LiteralsText* texts) {
	const SKDSint32 lowest = sem->min_exponent - sem->precision;
	const SKDUint64 span = (SKDUint64)(sem->max_exponent - lowest);
	const SKDSint32 e = (SKDSint32)literals_random(seed, 0, span) + lowest;
	const SKDBool small = e < sem->min_exponent;
	const SKDUint64 low = small ? 1 : (SKDUint64)1 << (sem->precision - 1);
	const SKDUint64 high = ((SKDUint64)1 << (small ? sem->precision - 1 : sem->precision)) - 1;
	const SKDUint64 q = literals_random(seed, low, high);
	const SKDSint32 k = SKD_MAX(e, sem->min_exponent) - sem->precision;
	LiteralsText digits;
	Big mid;
	big_set(&mid, 2 * q + 1);
	if (k >= 0) {
		big_shift(&mid, (SKDUint32)k);
	}
	for (SKDSint32 n = k; n < 0; n++) {
		big_mul_add(&mid, 5, 0);
	}
	digits.length = 0;
	do {
		literals_append(&digits, (SKDUint8)('0' + big_divide(&mid, 10)), 1);
	} while (mid.count != 0);
	for (SKDLength i = 0, j = digits.length - 1; i < j; i++, j--) {
		const SKDUint8 c = digits.data[i];
		digits.data[i] = digits.data[j];
		digits.data[j] = c;
	}
	const SKDLength places = k < 0 ? (SKDLength)-k : 0;
	const SKDLength tiny = digits.length + places + 3;
	literals_format(&digits, places, &texts[0]);
	literals_append(&digits, '0', tiny - places);
	SKDLength at = digits.length - 1;
	digits.data[at] = '1';
	literals_format(&digits, tiny, &texts[1]);
	digits.data[at] = '0';
	for (; digits.data[at] == '0'; at--) {
		digits.data[at] = '9';
	}
	digits.data[at]--;
	literals_format(&digits, tiny, &texts[2]);
}

static SKDBool literals_check(Suite* suite, SKDString text, SKDLength* wrong) {
	const SKDType* const types[2] = { &SKD_TYPE_F32, &SKD_TYPE_F16 };
	const SKDLength length = skd_string_length(text);
	const SKDUint8 prefix = skd_string_at(text, 1);
	SKDUint32 base = 10;
	if (skd_string_at(text, 0) == '0') {
		switch (prefix) {
		case 'x': base = 16; break;
		case 'b': base = 2;  break;
		case 'o': base = 8;  break;
		}
	}
	SKDSint64 exponent = 0;
	SKDSint64 places = 0;
	SKDSint64 significant = 0;
	SKDBool fraction = false;
	SKDLength at = base == 10 ? 0 : 2;
	Big num;
	Big den;
	SKDBool overflow = false;
	SKDFloat64 have[2];
	SKDFloat64 want[2];
	big_set(&num, 0);
	big_set(&den, 1);
	for (; at < length; at++) {
		const SKDUint8 c = skd_slice_load(text, at);
		if (base == 10 && (c == 'e' || c == 'E')) {
			break;
		}
		SKDSint32 digit = 99;
		if (c >= '0' && c <= '9') {
			digit = c - '0';
		} else if (c >= 'a' && c <= 'f') {
			digit = c - 'a' + 10;
		} else if (c >= 'A' && c <= 'F') {
			digit = c - 'A' + 10;
		}
		fraction = fraction || c == '.';
		if (digit < (SKDSint32)base) {
			big_mul_add(&num, base, (SKDUint32)digit);
			places += fraction;
			significant += significant != 0 || digit != 0;
		}
	}
	const SKDBool negative = skd_string_at(text, at + 1) == '-';
	for (at += 1 + (negative || skd_string_at(text, at + 1) == '+'); at < length; at++) {
		exponent = SKD_MIN(exponent * 10 + skd_slice_load(text, at) - '0', (SKDSint64)1 << 40);
	}
	const SKDSint64 scale = (negative ? -exponent : exponent) - places;
	const SKDSint64 magnitude = base == 10 ? significant + scale : 0;
	for (SKDSint64 n = base == 10 && magnitude >= -48 && magnitude <= 40 ? scale : 0; n > 0; n--) {
		big_mul_add(&num, 10, 0);
	}
	for (SKDSint64 n = base == 10 && magnitude >= -48 && magnitude <= 40 ? -scale : 0; n > 0; n--) {
		big_mul_add(&den, 10, 0);
	}
	for (SKDLength i = 0; i < 2; i++) {
		SKDUint64 bits = 0;
		skd_const_parse(text, SKD_CONST_RADIX_ANY, types[i], &bits);
		have[i] = skd_f32_from_bits((SKDUint32)bits);
		want[i] = literals_nearest(&num, &den, magnitude, &LITERALS_SEMANTICS[i], &overflow);
	}
	if (overflow || num.overflow || den.overflow) {
		return suite_fail(suite, "{}: too large to round exactly here", text);
	} else if (have[0] == want[0] && have[1] == want[1]) {
		return true;
	} else if ((*wrong)++ < 8) {
		const SKDString head = skd_string_slice(text, 0, 60);
		(void)suite_fail(suite, "{}: {} and {}, not {} and {}", head, have[0], have[1], want[0],
			want[1]);
	}
	return false;
}

static SKDBool literals_test(Suite* suite) {
	LiteralsText texts[3];
	SKDUint64 seed = 7;
	SKDLength wrong = 0;
	SKDBool ok = true;
	for (SKDLength n = SKD_COUNTOF(LITERALS_CASES), i = 0; i < n; i++) {
		ok = literals_check(suite, LITERALS_CASES[i], &wrong) && ok;
	}
	for (SKDLength n = SKD_COUNTOF(LITERALS_MALFORMED), i = 0; i < n; i++) {
		const SKDString text = LITERALS_MALFORMED[i];
		SKDUint64 bits = 0;
		const SKDBool real = skd_const_parse(text, SKD_CONST_RADIX_ANY, &SKD_TYPE_F32, &bits);
		const SKDBool integer = skd_const_parse_integer(text, SKD_CONST_RADIX_ANY, &bits);
		if (real || integer) {
			ok = suite_fail(suite, "'{}' is malformed but parsed", text);
		}
	}
	texts[0].length = 0;
	literals_append(&texts[0], '9', 200);
	texts[1].length = 0;
	literals_append(&texts[1], '0', 1);
	literals_append(&texts[1], '.', 1);
	literals_append(&texts[1], '0', 50);
	literals_append(&texts[1], '1', 1);
	texts[2].length = 0;
	literals_append(&texts[2], '1', 1);
	literals_append(&texts[2], '0', 150);
	literals_append(&texts[2], 'e', 1);
	literals_append(&texts[2], '-', 1);
	literals_append(&texts[2], '1', 1);
	literals_append(&texts[2], '5', 1);
	literals_append(&texts[2], '0', 1);
	for (SKDLength i = 0; i < 3; i++) {
		ok = literals_check(suite, skd_string_make(texts[i].data, texts[i].length), &wrong) && ok;
	}
	for (SKDLength f = 0; f < SKD_COUNTOF(LITERALS_SEMANTICS); f++) {
		for (SKDLength run = 0; run < LITERALS_RUNS; run++) {
			literals_halfway(&seed, &LITERALS_SEMANTICS[f], texts);
			for (SKDLength i = 0; i < 3; i++) {
				const SKDString text = skd_string_make(texts[i].data, texts[i].length);
				ok = literals_check(suite, text, &wrong) && ok;
			}
		}
	}
	return ok || suite_fail(suite, "{} literals rounded wrongly", wrong);
}

const Cmd CMD_LITERALS = { SKD_STRING_INIT("literals"), literals_test };
