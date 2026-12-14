#ifndef SKD_MATH_H
#define SKD_MATH_H

#include "skd_common.h"

SKD_EXTERN_C_BEGIN

#define SKD_F16_MANTISSA 10
#define SKD_F16_EXPONENT 5
#define SKD_F16_SIGN     (SKD_F16_MANTISSA + SKD_F16_EXPONENT)
#define SKD_F16_UEXP_MAX ((1 << SKD_F16_EXPONENT) - 1)
#define SKD_F16_BIAS     (SKD_F16_UEXP_MAX >> 1)
#define SKD_F16_IEXP_MIN (1 - SKD_F16_BIAS)
#define SKD_F16_IEXP_MAX SKD_F16_BIAS
#define SKD_F32_MANTISSA 23
#define SKD_F32_EXPONENT 8
#define SKD_F32_SIGN     (SKD_F32_MANTISSA + SKD_F32_EXPONENT)
#define SKD_F32_UEXP_MAX ((1 << SKD_F32_EXPONENT) - 1)
#define SKD_F32_BIAS     (SKD_F32_UEXP_MAX >> 1)
#define SKD_F32_IEXP_MIN (1 - SKD_F32_BIAS)
#define SKD_F32_IEXP_MAX SKD_F32_BIAS
#define SKD_F64_MANTISSA 52
#define SKD_F64_EXPONENT 11
#define SKD_F64_SIGN     (SKD_F64_MANTISSA + SKD_F64_EXPONENT)
#define SKD_F64_UEXP_MAX ((1 << SKD_F64_EXPONENT) - 1)
#define SKD_F64_BIAS     (SKD_F64_UEXP_MAX >> 1)
#define SKD_F64_IEXP_MIN (1 - SKD_F64_BIAS)
#define SKD_F64_IEXP_MAX SKD_F64_BIAS

#define SKD_ILOGB_NONE (-0x7fffffff - 1)
#define SKD_ILOGB_INF  0x7fffffff

#if defined(SKD_COMPILER_GCC) && __GNUC__ >= 12
#define skd_fp_barrier(x) __builtin_assoc_barrier(x)
#elif defined(SKD_COMPILER_CLANG) && defined(SKD_ARCH_X86_64)
#define skd_fp_barrier(x) \
	__extension__ ({ __typeof__(x) skd_fp_ = (x); __asm__("" : "+x"(skd_fp_)); skd_fp_; })
#elif defined(SKD_COMPILER_CLANG) && defined(SKD_ARCH_AARCH64)
#define skd_fp_barrier(x) \
	__extension__ ({ __typeof__(x) skd_fp_ = (x); __asm__("" : "+w"(skd_fp_)); skd_fp_; })
#elif defined(SKD_COMPILER_GCC) || defined(SKD_COMPILER_CLANG)
#define skd_fp_barrier(x) __extension__ ({ volatile __typeof__(x) skd_fp_ = (x); skd_fp_; })
#elif !defined(__cplusplus)
SKD_INLINE SKDFloat32 skd_fp_barrier32(SKDFloat32 x) {
	volatile SKDFloat32 held = x;
	return held;
}
SKD_INLINE SKDFloat64 skd_fp_barrier64(SKDFloat64 x) {
	volatile SKDFloat64 held = x;
	return held;
}
#define skd_fp_barrier(x) \
	_Generic((x), SKDFloat32: skd_fp_barrier32, SKDFloat64: skd_fp_barrier64)(x)
#else
extern "C++" {
template <typename T> static inline T skd_fp_barrier(T x) {
	volatile T held = x;
	return held;
}
}
#endif

#define N(name) skd_f16_##name
#define C(name) SKD_F16_##name
#define T       SKDFloat16
#define U       SKDUint16
#define W       SKDWord16
#include "math/bits.inl"

#define N(name) skd_f32_##name
#define C(name) SKD_F32_##name
#define T       SKDFloat32
#define U       SKDUint32
#define W       SKDWord32
#include "math/bits.inl"

#define N(name) skd_f64_##name
#define C(name) SKD_F64_##name
#define T       SKDFloat64
#define U       SKDUint64
#define W       SKDWord64
#include "math/bits.inl"

#define N(name) skd_f32_##name
#define C(name) SKD_F32_##name
#define T       SKDFloat32
#define U       SKDUint32
#define W       SKDWord32
#include "math/native.inl"

#define N(name) skd_f64_##name
#define C(name) SKD_F64_##name
#define T       SKDFloat64
#define U       SKDUint64
#define W       SKDWord64
#include "math/native.inl"

SKD_INLINE SKDFloat16 skd_f16_neg(SKDFloat16 a) {
	return skd_f16_from_bits((SKDUint16)(skd_f16_bits(a) ^ 1u << SKD_F16_SIGN));
}

SKD_INLINE SKDBool skd_f16_eq(SKDFloat16 a, SKDFloat16 b) {
	const SKDUint16 x = skd_f16_bits(a);
	const SKDUint16 y = skd_f16_bits(b);
	if (skd_f16_is_nan(x) || skd_f16_is_nan(y)) {
		return false;
	}
	return x == y || skd_f16_magnitude(x | y) == 0;
}

SKD_INLINE SKDBool skd_f16_lt(SKDFloat16 a, SKDFloat16 b) {
	const SKDUint16 x = skd_f16_bits(a);
	const SKDUint16 y = skd_f16_bits(b);
	if (skd_f16_is_nan(x) || skd_f16_is_nan(y)) {
		return false;
	}
	const SKDBool sx = skd_f16_sign(x) != 0;
	const SKDBool sy = skd_f16_sign(y) != 0;
	return sx != sy ? sx && skd_f16_magnitude(x | y) != 0 : x != y && (sx ^ (x < y));
}

SKD_INLINE SKDBool skd_f16_lte(SKDFloat16 a, SKDFloat16 b) {
	const SKDUint16 x = skd_f16_bits(a);
	const SKDUint16 y = skd_f16_bits(b);
	if (skd_f16_is_nan(x) || skd_f16_is_nan(y)) {
		return false;
	}
	const SKDBool sx = skd_f16_sign(x) != 0;
	const SKDBool sy = skd_f16_sign(y) != 0;
	return sx != sy ? sx || skd_f16_magnitude(x | y) == 0 : x == y || (sx ^ (x < y));
}

SKD_INLINE SKDBool skd_f16_gt(SKDFloat16 a, SKDFloat16 b) {
	return skd_f16_lt(b, a);
}

SKD_INLINE SKDBool skd_f16_neq(SKDFloat16 a, SKDFloat16 b) {
	return !skd_f16_eq(a, b);
}

SKD_INLINE SKDBool skd_f16_gte(SKDFloat16 a, SKDFloat16 b) {
	return skd_f16_lte(b, a);
}

SKDFloat16 skd_f16_add(SKDFloat16 a, SKDFloat16 b);
SKDFloat16 skd_f16_sub(SKDFloat16 a, SKDFloat16 b);
SKDFloat16 skd_f16_mul(SKDFloat16 a, SKDFloat16 b);
SKDFloat16 skd_f16_div(SKDFloat16 a, SKDFloat16 b);

SKDFloat32 skd_f32_from_f16(SKDUint16 bits);
SKDUint16 skd_f16_from_f32(SKDFloat32 x);

SKDUint16 skd_f16_from_f64(SKDFloat64 value);

#define SKD_FLOAT_FORMAT(w) \
	{ SKD_F##w##_MANTISSA + 1, SKD_F##w##_IEXP_MIN - SKD_F##w##_MANTISSA, \
	  SKD_F##w##_IEXP_MAX - SKD_F##w##_MANTISSA }

static const SKDFloatFormat SKD_FLOAT_FORMATS[] = {
	SKD_FLOAT_FORMAT(16),
	SKD_FLOAT_FORMAT(32),
	SKD_FLOAT_FORMAT(64),
};

SKD_INLINE const SKDFloatFormat* skd_float_format(SKDUint32 bits) {
	return &SKD_FLOAT_FORMATS[bits / 32];
}

SKD_INLINE SKDSint32 skd_float_bias(SKDUint32 bits) {
	const SKDFloatFormat* const format = skd_float_format(bits);
	return format->maximum + format->precision - 1;
}

SKD_INLINE SKDFloat32 skd_float_least(SKDUint32 bits) {
	return skd_f32_pow2(1 - skd_float_bias(bits));
}

SKDFloat64 skd_f64_sqrt(SKDFloat64 x);
SKDFloat16 skd_f16_fma(SKDFloat16 a, SKDFloat16 b, SKDFloat16 c);
SKDFloat32 skd_f32_sqrt(SKDFloat32 x);
SKDFloat32 skd_f32_rsqrt(SKDFloat32 x);
SKDFloat32 skd_f32_fma(SKDFloat32 x, SKDFloat32 y, SKDFloat32 z);
SKDFloat32 skd_f32_sin(SKDFloat32 x);
SKDFloat32 skd_f32_cos(SKDFloat32 x);
SKDFloat32 skd_f32_tan(SKDFloat32 x);
SKDFloat32 skd_f32_asin(SKDFloat32 x);
SKDFloat32 skd_f32_acos(SKDFloat32 x);
SKDFloat32 skd_f32_atan(SKDFloat32 x);
SKDFloat32 skd_f32_atan2(SKDFloat32 y, SKDFloat32 x);
SKDFloat32 skd_f32_sinh(SKDFloat32 x);
SKDFloat32 skd_f32_cosh(SKDFloat32 x);
SKDFloat32 skd_f32_tanh(SKDFloat32 x);
SKDFloat32 skd_f32_asinh(SKDFloat32 x);
SKDFloat32 skd_f32_acosh(SKDFloat32 x);
SKDFloat32 skd_f32_atanh(SKDFloat32 x);
SKDFloat32 skd_f32_sinpi(SKDFloat32 x);
SKDFloat32 skd_f32_cospi(SKDFloat32 x);
SKDFloat32 skd_f32_tanpi(SKDFloat32 x);
SKDFloat32 skd_f32_exp(SKDFloat32 x);
SKDFloat32 skd_f32_exp2(SKDFloat32 x);
SKDFloat32 skd_f32_exp10(SKDFloat32 x);
SKDFloat32 skd_f32_log(SKDFloat32 x);
SKDFloat32 skd_f32_log2(SKDFloat32 x);
SKDFloat32 skd_f32_log10(SKDFloat32 x);
SKDFloat32 skd_f32_pow(SKDFloat32 x, SKDFloat32 y);

SKD_EXTERN_C_END

#endif
