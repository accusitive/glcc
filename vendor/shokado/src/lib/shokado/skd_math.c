// Most of this file is ported from other projects and preserves their license notices. Each section
// is delineated with a divider of what that section is and the license of it, if any.
//
// - Half-precision arithmetic: Berkeley SoftFloat Release 3e, BSD 3-clause license.
// - Rounding and decomposition, fused multiply-add, error results, square roots, and hyperbolic
//   functions: musl, MIT license.
// - Trigonometric and inverse trigonometric functions: musl, from FreeBSD's msun, Sun Microsystems
//   permissive notice.
// - Exponentials and logarithms: musl, with parts from Arm's optimized routines (MIT license) and
//   FreeBSD's msun (Sun Microsystems permissive notice).
// - Power: musl, from Arm's optimized routines, MIT license.
//
// The reciprocal square root and the pi-scaled trigonometric functions are Shokado's own, under the
// license in COPYRIGHT.

#include "skd_math.h"

#define SKD_MATH_CLZ(value) ((SKDSint32)skd_clz(value) - (64 - SKD_MATH_BITS))

// Half-precision arithmetic -----------------------------------------------------------------------
// Ported from Berkeley SoftFloat Release 3e, John R. Hauser.
//
// Copyright 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018 The Regents of the
// University of California.  All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
//  1. Redistributions of source code must retain the above copyright notice,
//     this list of conditions, and the following disclaimer.
//
//  2. Redistributions in binary form must reproduce the above copyright
//     notice, this list of conditions, and the following disclaimer in the
//     documentation and/or other materials provided with the distribution.
//
//  3. Neither the name of the University nor the names of its contributors
//     may be used to endorse or promote products derived from this software
//     without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE REGENTS AND CONTRIBUTORS "AS IS", AND ANY
// EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
// WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE, ARE
// DISCLAIMED.  IN NO EVENT SHALL THE REGENTS OR CONTRIBUTORS BE LIABLE FOR ANY
// DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
// (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
// LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
// ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF
// THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

static SKDUint16 skd_f16_pack_carry(SKDUint32 sign, SKDSint32 exp, SKDUint32 sig) {
	return (SKDUint16)((sign << SKD_F16_SIGN) + ((SKDUint32)exp << SKD_F16_MANTISSA) + sig);
}

static SKDBool skd_f16_signaling(SKDUint16 bits) {
	const SKDUint32 exponents = skd_f16_pack(0, SKD_F16_UEXP_MAX, 0);
	const SKDUint32 quiet = 1u << (SKD_F16_MANTISSA - 1);
	return (bits & (exponents | quiet)) == exponents && (bits & (quiet - 1)) != 0;
}

static SKDUint16 skd_f16_propagate(SKDUint16 a, SKDUint16 b) {
	const SKDUint32 quiet = 1u << (SKD_F16_MANTISSA - 1);
	if (skd_f16_signaling(a)) {
		return (SKDUint16)(a | quiet);
	}
	return (SKDUint16)((skd_f16_is_nan(a) ? a : b) | quiet);
}

static SKDUint16 skd_f16_default_nan(void) {
	return skd_f16_pack(1, SKD_F16_UEXP_MAX, 1u << (SKD_F16_MANTISSA - 1));
}

static SKDUint32 skd_f16_jam(SKDUint32 a, SKDUint32 dist) {
	return dist < 31 ? a >> dist | ((SKDUint32)(a << ((0u - dist) & 31)) != 0) : a != 0;
}

static SKDUint32 skd_f16_subnormal(SKDUint32 sig, SKDSint32* exp) {
	const SKDSint32 shift = (SKDSint32)skd_clz(sig) - 48 - 5;
	*exp = 1 - shift;
	return sig << shift;
}

static SKDFloat16 skd_f16_round_pack(SKDUint32 sign, SKDSint32 exp, SKDUint32 sig) {
	SKDUint32 low = sig & 0xf;
	if ((SKDUint32)exp >= SKD_F16_UEXP_MAX - 2) {
		if (exp < 0) {
			sig = skd_f16_jam(sig, (SKDUint32)-exp);
			exp = 0;
			low = sig & 0xf;
		} else if (exp > SKD_F16_UEXP_MAX - 2 || sig + 0x8 >= 0x8000) {
			return skd_f16_from_bits(skd_f16_pack_carry(sign, SKD_F16_UEXP_MAX, 0));
		}
	}
	sig = (sig + 0x8) >> 4;
	if (low == 0x8) {
		sig &= ~1u;
	}
	return skd_f16_from_bits(skd_f16_pack_carry(sign, sig ? exp : 0, sig));
}

static SKDFloat16 skd_f16_add_mags(SKDUint16 a, SKDUint16 b) {
	const SKDSint32 exp_a = (SKDSint32)skd_f16_uexp(a);
	const SKDSint32 exp_b = (SKDSint32)skd_f16_uexp(b);
	const SKDUint32 sig_a = skd_f16_mantissa(a);
	const SKDUint32 sig_b = skd_f16_mantissa(b);
	const SKDUint32 hidden = 1u << SKD_F16_MANTISSA;
	const SKDUint32 sign = skd_f16_sign(a);
	const SKDSint32 diff = exp_a - exp_b;
	SKDSint32 exp_z = exp_a;
	SKDUint32 sig_z = 0;
	if (!diff) {
		if (!exp_a) {
			return skd_f16_from_bits((SKDUint16)(a + sig_b));
		} else if (exp_a == SKD_F16_UEXP_MAX) {
			return skd_f16_from_bits((sig_a | sig_b) ? skd_f16_propagate(a, b) : a);
		}
		sig_z = 2 * hidden + sig_a + sig_b;
		if (!(sig_z & 1) && exp_z < SKD_F16_UEXP_MAX - 1) {
			return skd_f16_from_bits(skd_f16_pack_carry(sign, exp_z, sig_z >> 1));
		}
		sig_z <<= 3;
		return skd_f16_round_pack(sign, exp_z, sig_z);
	}
	SKDUint32 sig_x = 0;
	SKDUint32 sig_y = 0;
	SKDSint32 shift = 0;
	if (diff < 0) {
		if (exp_b == SKD_F16_UEXP_MAX) {
			const SKDUint16 inf = skd_f16_pack_carry(sign, SKD_F16_UEXP_MAX, 0);
			return skd_f16_from_bits(sig_b ? skd_f16_propagate(a, b) : inf);
		} else if (diff <= -13) {
			return skd_f16_from_bits(skd_f16_pack_carry(sign, exp_b, sig_b));
		}
		exp_z = exp_b;
		sig_x = sig_b | hidden;
		sig_y = sig_a + (exp_a ? hidden : sig_a);
		shift = 19 + diff;
	} else {
		if (exp_a == SKD_F16_UEXP_MAX) {
			return skd_f16_from_bits(sig_a ? skd_f16_propagate(a, b) : a);
		} else if (diff >= 13) {
			return skd_f16_from_bits(a);
		}
		sig_x = sig_a | hidden;
		sig_y = sig_b + (exp_b ? hidden : sig_b);
		shift = 19 - diff;
	}
	SKDUint32 sig32 = (sig_x << 19) + (sig_y << shift);
	if (sig32 < 0x40000000) {
		exp_z--;
		sig32 <<= 1;
	}
	sig_z = sig32 >> 16;
	if (sig32 & 0xffff) {
		sig_z |= 1;
	} else if (!(sig_z & 0xf) && exp_z < SKD_F16_UEXP_MAX - 1) {
		return skd_f16_from_bits(skd_f16_pack_carry(sign, exp_z, sig_z >> 4));
	}
	return skd_f16_round_pack(sign, exp_z, sig_z);
}

static SKDFloat16 skd_f16_sub_mags(SKDUint16 a, SKDUint16 b) {
	const SKDSint32 exp_a = (SKDSint32)skd_f16_uexp(a);
	const SKDSint32 exp_b = (SKDSint32)skd_f16_uexp(b);
	const SKDUint32 sig_a = skd_f16_mantissa(a);
	const SKDUint32 sig_b = skd_f16_mantissa(b);
	const SKDUint32 hidden = 1u << SKD_F16_MANTISSA;
	SKDUint32 sign = skd_f16_sign(a);
	SKDSint32 diff = exp_a - exp_b;
	if (!diff) {
		if (exp_a == SKD_F16_UEXP_MAX) {
			const SKDUint16 invalid = skd_f16_default_nan();
			return skd_f16_from_bits((sig_a | sig_b) ? skd_f16_propagate(a, b) : invalid);
		}
		SKDSint32 sig_diff = (SKDSint32)sig_a - (SKDSint32)sig_b;
		if (!sig_diff) {
			return skd_f16_from_bits(0);
		}
		const SKDSint32 exp_c = exp_a ? exp_a - 1 : exp_a;
		if (sig_diff < 0) {
			sign = !sign;
			sig_diff = -sig_diff;
		}
		SKDSint32 shift = (SKDSint32)skd_clz((SKDUint32)sig_diff) - 48 - 5;
		SKDSint32 exp_z = exp_c - shift;
		if (exp_z < 0) {
			shift = exp_c;
			exp_z = 0;
		}
		return skd_f16_from_bits(skd_f16_pack_carry(sign, exp_z, (SKDUint32)sig_diff << shift));
	}
	SKDSint32 exp_z = 0;
	SKDUint32 sig_x = 0;
	SKDUint32 sig_y = 0;
	if (diff < 0) {
		sign = !sign;
		if (exp_b == SKD_F16_UEXP_MAX) {
			const SKDUint16 inf = skd_f16_pack_carry(sign, SKD_F16_UEXP_MAX, 0);
			return skd_f16_from_bits(sig_b ? skd_f16_propagate(a, b) : inf);
		} else if (diff <= -13) {
			return skd_f16_from_bits(skd_f16_pack_carry(sign, exp_b, sig_b));
		}
		exp_z = exp_a + 19;
		sig_x = sig_b | hidden;
		sig_y = sig_a + (exp_a ? hidden : sig_a);
		diff = -diff;
	} else {
		if (exp_a == SKD_F16_UEXP_MAX) {
			return skd_f16_from_bits(sig_a ? skd_f16_propagate(a, b) : a);
		} else if (diff >= 13) {
			return skd_f16_from_bits(a);
		}
		exp_z = exp_b + 19;
		sig_x = sig_a | hidden;
		sig_y = sig_b + (exp_b ? hidden : sig_b);
	}
	SKDUint32 sig32 = (sig_x << diff) - sig_y;
	const SKDSint32 shift = (SKDSint32)skd_clz(sig32) - 32 - 1;
	sig32 <<= shift;
	exp_z -= shift;
	SKDUint32 sig_z = sig32 >> 16;
	if (sig32 & 0xffff) {
		sig_z |= 1;
	} else if (!(sig_z & 0xf) && (SKDUint32)exp_z < SKD_F16_UEXP_MAX - 1) {
		return skd_f16_from_bits(skd_f16_pack_carry(sign, exp_z, sig_z >> 4));
	}
	return skd_f16_round_pack(sign, exp_z, sig_z);
}

SKDFloat16 skd_f16_add(SKDFloat16 a, SKDFloat16 b) {
	const SKDUint16 x = skd_f16_bits(a);
	const SKDUint16 y = skd_f16_bits(b);
	return skd_f16_sign((SKDUint16)(x ^ y)) ? skd_f16_sub_mags(x, y) : skd_f16_add_mags(x, y);
}

SKDFloat16 skd_f16_sub(SKDFloat16 a, SKDFloat16 b) {
	const SKDUint16 x = skd_f16_bits(a);
	const SKDUint16 y = skd_f16_bits(b);
	return skd_f16_sign((SKDUint16)(x ^ y)) ? skd_f16_add_mags(x, y) : skd_f16_sub_mags(x, y);
}

SKDFloat16 skd_f16_mul(SKDFloat16 a, SKDFloat16 b) {
	const SKDUint16 x = skd_f16_bits(a);
	const SKDUint16 y = skd_f16_bits(b);
	const SKDUint32 sign = skd_f16_sign(x) ^ skd_f16_sign(y);
	const SKDUint16 invalid = skd_f16_default_nan();
	const SKDUint16 inf = skd_f16_pack_carry(sign, SKD_F16_UEXP_MAX, 0);
	const SKDUint16 zero = skd_f16_pack_carry(sign, 0, 0);
	const SKDUint32 hidden = 1u << SKD_F16_MANTISSA;
	SKDSint32 exp_a = (SKDSint32)skd_f16_uexp(x);
	SKDSint32 exp_b = (SKDSint32)skd_f16_uexp(y);
	SKDUint32 sig_a = skd_f16_mantissa(x);
	SKDUint32 sig_b = skd_f16_mantissa(y);
	if (exp_a == SKD_F16_UEXP_MAX) {
		if (sig_a || (exp_b == SKD_F16_UEXP_MAX && sig_b)) {
			return skd_f16_from_bits(skd_f16_propagate(x, y));
		}
		return skd_f16_from_bits(((SKDUint32)exp_b | sig_b) ? inf : invalid);
	} else if (exp_b == SKD_F16_UEXP_MAX) {
		if (sig_b) {
			return skd_f16_from_bits(skd_f16_propagate(x, y));
		}
		return skd_f16_from_bits(((SKDUint32)exp_a | sig_a) ? inf : invalid);
	}
	if (!exp_a) {
		if (!sig_a) {
			return skd_f16_from_bits(zero);
		}
		sig_a = skd_f16_subnormal(sig_a, &exp_a);
	}
	if (!exp_b) {
		if (!sig_b) {
			return skd_f16_from_bits(zero);
		}
		sig_b = skd_f16_subnormal(sig_b, &exp_b);
	}
	SKDSint32 exp_z = exp_a + exp_b - SKD_F16_BIAS;
	const SKDUint32 sig32 = ((sig_a | hidden) << 4) * ((sig_b | hidden) << 5);
	SKDUint32 sig_z = sig32 >> 16 | ((sig32 & 0xffff) != 0);
	if (sig_z < 0x4000) {
		exp_z--;
		sig_z <<= 1;
	}
	return skd_f16_round_pack(sign, exp_z, sig_z);
}

SKDFloat16 skd_f16_div(SKDFloat16 a, SKDFloat16 b) {
	const SKDUint16 x = skd_f16_bits(a);
	const SKDUint16 y = skd_f16_bits(b);
	const SKDUint32 sign = skd_f16_sign(x) ^ skd_f16_sign(y);
	const SKDUint16 invalid = skd_f16_default_nan();
	const SKDUint16 inf = skd_f16_pack_carry(sign, SKD_F16_UEXP_MAX, 0);
	const SKDUint16 zero = skd_f16_pack_carry(sign, 0, 0);
	const SKDUint32 hidden = 1u << SKD_F16_MANTISSA;
	SKDSint32 exp_a = (SKDSint32)skd_f16_uexp(x);
	SKDSint32 exp_b = (SKDSint32)skd_f16_uexp(y);
	SKDUint32 sig_a = skd_f16_mantissa(x);
	SKDUint32 sig_b = skd_f16_mantissa(y);
	if (exp_a == SKD_F16_UEXP_MAX) {
		if (sig_a) {
			return skd_f16_from_bits(skd_f16_propagate(x, y));
		} else if (exp_b == SKD_F16_UEXP_MAX) {
			return skd_f16_from_bits(sig_b ? skd_f16_propagate(x, y) : invalid);
		}
		return skd_f16_from_bits(inf);
	} else if (exp_b == SKD_F16_UEXP_MAX) {
		return skd_f16_from_bits(sig_b ? skd_f16_propagate(x, y) : zero);
	}
	if (!exp_b) {
		if (!sig_b) {
			return skd_f16_from_bits(((SKDUint32)exp_a | sig_a) ? inf : invalid);
		}
		sig_b = skd_f16_subnormal(sig_b, &exp_b);
	}
	if (!exp_a) {
		if (!sig_a) {
			return skd_f16_from_bits(zero);
		}
		sig_a = skd_f16_subnormal(sig_a, &exp_a);
	}
	SKDSint32 exp_z = exp_a - exp_b + SKD_F16_BIAS - 1;
	sig_a |= hidden;
	sig_b |= hidden;
	if (sig_a < sig_b) {
		exp_z--;
	}
	const SKDUint32 sig32 = sig_a << (sig_a < sig_b ? 15 : 14);
	SKDUint32 sig_z = sig32 / sig_b;
	if (!(sig_z & 7)) {
		sig_z |= sig_b * sig_z != sig32;
	}
	return skd_f16_round_pack(sign, exp_z, sig_z);
}

SKDFloat16 skd_f16_scalbn(SKDFloat16 x, SKDSint32 n) {
	const SKDUint16 bits = skd_f16_bits(x);
	SKDSint32 exp = (SKDSint32)skd_f16_uexp(bits);
	SKDUint32 sig = skd_f16_mantissa(bits);
	if (exp == SKD_F16_UEXP_MAX) {
		return sig ? skd_f16_from_bits(skd_f16_propagate(bits, bits)) : x;
	} else if (!exp) {
		if (!sig) {
			return x;
		}
		sig = skd_f16_subnormal(sig, &exp);
	}
	const SKDSint32 scaled = exp + SKD_MIN(SKD_MAX(n, -64), 64) - 1;
	const SKDUint32 hidden = 1u << SKD_F16_MANTISSA;
	return skd_f16_round_pack(skd_f16_sign(bits), scaled, (sig | hidden) << 4);
}

static SKDUint16 skd_f16_fma_inf(SKDUint32 sign, SKDUint32 magnitude, SKDUint16 c) {
	const SKDUint16 inf = skd_f16_pack_carry(sign, SKD_F16_UEXP_MAX, 0);
	if (magnitude) {
		if (skd_f16_uexp(c) != SKD_F16_UEXP_MAX) {
			return inf;
		} else if (skd_f16_mantissa(c)) {
			return skd_f16_propagate(inf, c);
		} else if (sign == skd_f16_sign(c)) {
			return inf;
		}
	}
	return skd_f16_propagate(skd_f16_default_nan(), c);
}

SKDFloat16 skd_f16_fma(SKDFloat16 a, SKDFloat16 b, SKDFloat16 c) {
	const SKDUint16 x = skd_f16_bits(a);
	const SKDUint16 y = skd_f16_bits(b);
	const SKDUint16 z = skd_f16_bits(c);
	const SKDUint32 sign_c = skd_f16_sign(z);
	const SKDUint32 sign_prod = skd_f16_sign(x) ^ skd_f16_sign(y);
	const SKDUint32 hidden = 1u << SKD_F16_MANTISSA;
	SKDSint32 exp_a = (SKDSint32)skd_f16_uexp(x);
	SKDSint32 exp_b = (SKDSint32)skd_f16_uexp(y);
	SKDSint32 exp_c = (SKDSint32)skd_f16_uexp(z);
	SKDUint32 sig_a = skd_f16_mantissa(x);
	SKDUint32 sig_b = skd_f16_mantissa(y);
	SKDUint32 sig_c = skd_f16_mantissa(z);
	if (exp_a == SKD_F16_UEXP_MAX) {
		if (sig_a || (exp_b == SKD_F16_UEXP_MAX && sig_b)) {
			return skd_f16_from_bits(skd_f16_propagate(skd_f16_propagate(x, y), z));
		}
		return skd_f16_from_bits(skd_f16_fma_inf(sign_prod, (SKDUint32)exp_b | sig_b, z));
	} else if (exp_b == SKD_F16_UEXP_MAX) {
		if (sig_b) {
			return skd_f16_from_bits(skd_f16_propagate(skd_f16_propagate(x, y), z));
		}
		return skd_f16_from_bits(skd_f16_fma_inf(sign_prod, (SKDUint32)exp_a | sig_a, z));
	} else if (exp_c == SKD_F16_UEXP_MAX) {
		return skd_f16_from_bits(sig_c ? skd_f16_propagate(0, z) : z);
	} else if ((!exp_a && !sig_a) || (!exp_b && !sig_b)) {
		const SKDBool cancel = !((SKDUint32)exp_c | sig_c) && sign_prod != sign_c;
		return skd_f16_from_bits(cancel ? 0 : z);
	}
	if (!exp_a) {
		sig_a = skd_f16_subnormal(sig_a, &exp_a);
	}
	if (!exp_b) {
		sig_b = skd_f16_subnormal(sig_b, &exp_b);
	}
	SKDSint32 exp_prod = exp_a + exp_b - 0xe;
	SKDUint32 sig_prod = ((sig_a | hidden) << 4) * ((sig_b | hidden) << 4);
	if (sig_prod < 0x20000000) {
		exp_prod--;
		sig_prod <<= 1;
	}
	SKDUint32 sign_z = sign_prod;
	if (!exp_c) {
		if (!sig_c) {
			const SKDUint32 sig_z = sig_prod >> 15 | ((sig_prod & 0x7fff) != 0);
			return skd_f16_round_pack(sign_z, exp_prod - 1, sig_z);
		}
		sig_c = skd_f16_subnormal(sig_c, &exp_c);
	}
	sig_c = (sig_c | hidden) << 3;
	const SKDSint32 diff = exp_prod - exp_c;
	SKDSint32 exp_z = exp_prod;
	SKDUint32 sig_z = 0;
	if (sign_prod == sign_c) {
		if (diff <= 0) {
			exp_z = exp_c;
			sig_z = sig_c + skd_f16_jam(sig_prod, (SKDUint32)(16 - diff));
		} else {
			const SKDUint32 sig32 = sig_prod + skd_f16_jam(sig_c << 16, (SKDUint32)diff);
			sig_z = sig32 >> 16 | ((sig32 & 0xffff) != 0);
		}
		if (sig_z < 0x4000) {
			exp_z--;
			sig_z <<= 1;
		}
		return skd_f16_round_pack(sign_z, exp_z, sig_z);
	}
	const SKDUint32 sig32_c = sig_c << 16;
	SKDUint32 sig32 = 0;
	if (diff < 0) {
		sign_z = sign_c;
		exp_z = exp_c;
		sig32 = sig32_c - skd_f16_jam(sig_prod, (SKDUint32)-diff);
	} else if (!diff) {
		sig32 = sig_prod - sig32_c;
		if (!sig32) {
			return skd_f16_from_bits(0);
		} else if (sig32 & 0x80000000) {
			sign_z = !sign_z;
			sig32 = 0 - sig32;
		}
	} else {
		sig32 = sig_prod - skd_f16_jam(sig32_c, (SKDUint32)diff);
	}
	const SKDSint32 shift = (SKDSint32)skd_clz(sig32) - 32 - 1;
	exp_z -= shift;
	sig_z = shift < 16
		? sig32 >> (16 - shift) | ((SKDUint32)(sig32 << ((shift - 16) & 31)) != 0)
		: sig32 << (shift - 16);
	return skd_f16_round_pack(sign_z, exp_z, sig_z);
}

SKDFloat32 skd_f32_from_f16(SKDUint16 bits) {
	const SKDUint32 sign = skd_f16_sign(bits);
	const SKDUint32 shift = SKD_F32_MANTISSA - SKD_F16_MANTISSA;
	SKDSint32 exp = (SKDSint32)skd_f16_uexp(bits);
	SKDUint32 sig = skd_f16_mantissa(bits);
	if (exp == SKD_F16_UEXP_MAX) {
		return skd_f32_from_bits(skd_f32_pack(sign, SKD_F32_UEXP_MAX, sig << shift));
	} else if (!exp) {
		if (!sig) {
			return skd_f32_from_bits(skd_f32_pack(sign, 0, 0));
		}
		sig = skd_f16_mantissa((SKDUint16)skd_f16_subnormal(sig, &exp));
	}
	const SKDUint32 field = (SKDUint32)(exp + SKD_F32_BIAS - SKD_F16_BIAS);
	return skd_f32_from_bits(skd_f32_pack(sign, field, sig << shift));
}

SKDUint16 skd_f16_from_f32(SKDFloat32 x) {
	const SKDUint32 bits = skd_f32_bits(x);
	const SKDUint32 sign = skd_f32_sign(bits);
	const SKDSint32 exp = (SKDSint32)skd_f32_uexp(bits);
	const SKDUint32 sig = skd_f32_mantissa(bits);
	const SKDUint32 shift = SKD_F32_MANTISSA - SKD_F16_MANTISSA;
	if (exp == SKD_F32_UEXP_MAX) {
		const SKDUint32 payload = sig >> shift;
		const SKDUint32 quiet = sig && !payload ? 1u << (SKD_F16_MANTISSA - 1) : 0;
		return skd_f16_pack_carry(sign, SKD_F16_UEXP_MAX, payload | quiet);
	}
	const SKDUint32 sig16 = sig >> (shift - 4) | ((sig & ((1u << (shift - 4)) - 1)) != 0);
	if (!(exp | (SKDSint32)sig16)) {
		return skd_f16_pack_carry(sign, 0, 0);
	}
	const SKDSint32 field = exp - (SKD_F32_BIAS - SKD_F16_BIAS + 1);
	return skd_f16_bits(skd_f16_round_pack(sign, field, sig16 | 0x4000));
}

// Rounding and decomposition ----------------------------------------------------------------------
// Stamped from the templates in math/, ported from musl, Copyright © 2005-2020 Rich Felker,
// et al., MIT license.

#define N(name)       skd_f16_##name
#define C(name)       SKD_F16_##name
#define T             SKDFloat16
#define U             SKDUint16
#define SKD_MATH_BITS 16
#define SKD_MATH_LIFT 15
#include "math/functions.inl"

#define N(name)       skd_f64_##name
#define C(name)       SKD_F64_##name
#define T             SKDFloat64
#define U             SKDUint64
#define SKD_MATH_BITS 64
#define SKD_MATH_LIFT 64
#include "math/scalbn.inl"
#include "math/functions.inl"

#define N(name)       skd_f32_##name
#define C(name)       SKD_F32_##name
#define T             SKDFloat32
#define U             SKDUint32
#define SKD_MATH_BITS 32
#define SKD_MATH_LIFT 64
#include "math/scalbn.inl"
#include "math/functions.inl"

// Fused multiply-add ------------------------------------------------------------------------------
// Ported from musl's fmaf, Copyright © 2005-2020 Rich Felker, et al., MIT license.

SKDFloat32 skd_f32_fma(SKDFloat32 x, SKDFloat32 y, SKDFloat32 z) {
	const SKDFloat64 xy = skd_f64_mul(x, y);
	const SKDFloat64 sum = skd_f64_add(xy, z);
	SKDUint64 bits = skd_f64_bits(sum);
	const SKDSint32 e = (SKDSint32)skd_f64_uexp(bits);
	const SKDBool halfway = (bits & 0x1fffffff) == 0x10000000;
	const SKDBool tiny = e <= SKD_F64_BIAS - 126 && e >= SKD_F64_BIAS - 149;
	if (!halfway && !tiny) {
		return (SKDFloat32)sum;
	} else if (e != SKD_F64_UEXP_MAX) {
		const SKDUint32 s = skd_f64_sign(bits);
		const SKDFloat64 t = (s != 0) == skd_f64_lt(xy, z)
			? skd_f64_add(skd_f64_sub(xy, sum), z)
			: skd_f64_add(skd_f64_sub(z, sum), xy);
		if (skd_f64_neq(t, 0.0)) {
			bits -= s ^ skd_f64_lt(t, 0.0);
			bits |= 1;
		}
	}
	return (SKDFloat32)skd_f64_from_bits(bits);
}

// Error results -----------------------------------------------------------------------------------
// Ported from musl's __math_xflowf, __math_oflowf, __math_uflowf, __math_divzerof, and
// __math_invalidf, Copyright © 2005-2020 Rich Felker, et al., MIT license.

static SKDFloat32 skd_f32_xflow(SKDUint32 sign, SKDFloat32 y) {
	return skd_f32_mul(sign ? skd_f32_neg(y) : y, y);
}

static SKDFloat32 skd_f32_overflow(SKDUint32 sign) {
	return skd_f32_xflow(sign, skd_f32_pow2(97));
}

static SKDFloat32 skd_f32_underflow(SKDUint32 sign) {
	return skd_f32_xflow(sign, skd_f32_pow2(-95));
}

static SKDFloat32 skd_f32_divzero(SKDUint32 sign) {
	return skd_f32_div(sign ? -1.0f : 1.0f, 0.0f);
}

static SKDFloat32 skd_f32_invalid(SKDFloat32 x) {
	const SKDFloat32 zero = skd_f32_sub(x, x);
	return skd_f32_div(zero, zero);
}

// Square roots ------------------------------------------------------------------------------------
// Ported from musl's sqrt and sqrtf, Copyright © 2005-2020 Rich Felker, et al., MIT license.

static const SKDUint16 SKD_MATH_RSQRT[] = {
	0xb451, 0xb2f0, 0xb196, 0xb044, 0xaef9, 0xadb6, 0xac79, 0xab43,
	0xaa14, 0xa8eb, 0xa7c8, 0xa6aa, 0xa592, 0xa480, 0xa373, 0xa26b,
	0xa168, 0xa06a, 0x9f70, 0x9e7b, 0x9d8a, 0x9c9d, 0x9bb5, 0x9ad1,
	0x99f0, 0x9913, 0x983a, 0x9765, 0x9693, 0x95c4, 0x94f8, 0x9430,
	0x936b, 0x92a9, 0x91ea, 0x912e, 0x9075, 0x8fbe, 0x8f0a, 0x8e59,
	0x8daa, 0x8cfe, 0x8c54, 0x8bac, 0x8b07, 0x8a64, 0x89c4, 0x8925,
	0x8889, 0x87ee, 0x8756, 0x86c0, 0x862b, 0x8599, 0x8508, 0x8479,
	0x83ec, 0x8361, 0x82d8, 0x8250, 0x81c9, 0x8145, 0x80c2, 0x8040,
	0xff02, 0xfd0e, 0xfb25, 0xf947, 0xf773, 0xf5aa, 0xf3ea, 0xf234,
	0xf087, 0xeee3, 0xed47, 0xebb3, 0xea27, 0xe8a3, 0xe727, 0xe5b2,
	0xe443, 0xe2dc, 0xe17a, 0xe020, 0xdecb, 0xdd7d, 0xdc34, 0xdaf1,
	0xd9b3, 0xd87b, 0xd748, 0xd61a, 0xd4f1, 0xd3cd, 0xd2ad, 0xd192,
	0xd07b, 0xcf69, 0xce5b, 0xcd51, 0xcc4a, 0xcb48, 0xca4a, 0xc94f,
	0xc858, 0xc764, 0xc674, 0xc587, 0xc49d, 0xc3b7, 0xc2d4, 0xc1f4,
	0xc116, 0xc03c, 0xbf65, 0xbe90, 0xbdbe, 0xbcef, 0xbc23, 0xbb59,
	0xba91, 0xb9cc, 0xb90a, 0xb84a, 0xb78c, 0xb6d0, 0xb617, 0xb560,
};

static SKDUint32 skd_math_mul32(SKDUint32 a, SKDUint32 b) {
	return (SKDUint32)((SKDUint64)a * b >> 32);
}

static SKDUint64 skd_math_mul64(SKDUint64 a, SKDUint64 b) {
	const SKDUint64 ahi = a >> 32;
	const SKDUint64 alo = a & 0xffffffffu;
	const SKDUint64 bhi = b >> 32;
	const SKDUint64 blo = b & 0xffffffffu;
	return ahi * bhi + (ahi * blo >> 32) + (alo * bhi >> 32);
}

SKDFloat64 skd_f64_sqrt(SKDFloat64 x) {
	const SKDUint64 three = 0xc0000000u;
	const SKDUint64 inf = skd_f64_pack(0, SKD_F64_UEXP_MAX, 0);
	SKDUint64 ix = skd_f64_bits(x);
	SKDUint64 top = ix >> SKD_F64_MANTISSA;
	if (top - 1 >= SKD_F64_UEXP_MAX - 1) {
		if (ix * 2 == 0 || ix == inf) {
			return x;
		} else if (ix > inf) {
			const SKDFloat64 zero = skd_f64_sub(x, x);
			return skd_f64_div(zero, zero);
		}
		ix = skd_f64_bits(skd_f64_mul(x, skd_f64_pow2(SKD_F64_MANTISSA)));
		top = (ix >> SKD_F64_MANTISSA) - SKD_F64_MANTISSA;
	}
	const SKDUint64 m = (ix << 11 | 0x8000000000000000ull) >> (top & 1);
	SKDUint64 r = (SKDUint32)SKD_MATH_RSQRT[(ix >> 46) % 128] << 16;
	SKDUint64 s = skd_math_mul32(m >> 32, r);
	SKDUint64 d = skd_math_mul32(s, r);
	SKDUint64 u = three - d;
	r = skd_math_mul32(r, u) << 1;
	s = skd_math_mul32(s, u) << 1;
	d = skd_math_mul32(s, r);
	u = three - d;
	r = (SKDUint64)(skd_math_mul32(r, u) << 1) << 32;
	s = skd_math_mul64(m, r);
	d = skd_math_mul64(s, r);
	u = (three << 32) - d;
	s = (skd_math_mul64(s, u) - 2) >> 9;
	const SKDUint64 d0 = (m << 42) - s * s;
	const SKDUint64 d1 = s - d0;
	const SKDUint64 d2 = d1 + s + 1;
	const SKDUint64 exponent = (top + SKD_F64_BIAS) >> 1 << SKD_F64_MANTISSA;
	const SKDUint64 bits = skd_f64_mantissa(s + (d1 >> 63)) | exponent;
	const SKDUint64 tiny = (d2 == 0 ? 0 : 1ull << SKD_F64_MANTISSA) | ((d1 ^ d2) & 1ull << 63);
	return skd_f64_add(skd_f64_from_bits(bits), skd_f64_from_bits(tiny));
}

SKDFloat32 skd_f32_sqrt(SKDFloat32 x) {
	const SKDUint32 three = 0xc0000000u;
	SKDUint32 ix = skd_f32_bits(x);
	if (ix - 0x00800000u >= 0x7f800000u - 0x00800000u) {
		if ((SKDUint32)(ix * 2) == 0 || ix == 0x7f800000u) {
			return x;
		} else if (ix > 0x7f800000u) {
			return skd_f32_invalid(x);
		}
		ix = skd_f32_bits(skd_f32_mul(x, skd_f32_pow2(23)));
		ix -= 23u << SKD_F32_MANTISSA;
	}
	const SKDUint32 m = ix & 0x00800000u ? (ix << 7) & 0x7fffffffu : (ix << 8) | 0x80000000u;
	const SKDUint32 ey = ((ix >> 1) + (0x3f800000u >> 1)) & 0x7f800000u;
	SKDUint32 r = (SKDUint32)SKD_MATH_RSQRT[(ix >> 17) % 128] << 16;
	SKDUint32 s = skd_math_mul32(m, r);
	SKDUint32 d = skd_math_mul32(s, r);
	SKDUint32 u = three - d;
	r = skd_math_mul32(r, u) << 1;
	s = skd_math_mul32(s, u) << 1;
	d = skd_math_mul32(s, r);
	u = three - d;
	s = (skd_math_mul32(s, u) - 1) >> 6;
	const SKDUint32 d0 = (m << 16) - s * s;
	const SKDUint32 d1 = s - d0;
	const SKDUint32 d2 = d1 + s + 1;
	const SKDFloat32 y = skd_f32_from_bits(((s + (d1 >> 31)) & 0x007fffffu) | ey);
	const SKDUint32 tiny = (d2 == 0 ? 0 : 0x01000000u) | ((d1 ^ d2) & 0x80000000u);
	return skd_f32_add(y, skd_f32_from_bits(tiny));
}

SKDFloat32 skd_f32_rsqrt(SKDFloat32 x) {
	return skd_f32_div(1.0f, skd_f32_sqrt(x));
}

// Trigonometric functions -------------------------------------------------------------------------
// Ported from musl's __sindf, __cosdf, __tandf, __rem_pio2_large, __rem_pio2f, sinf, cosf, and
// tanf, from FreeBSD /usr/src/lib/msun/src/k_sinf.c, k_cosf.c, k_tanf.c, k_rem_pio2.c,
// e_rem_pio2f.c, s_sinf.c, s_cosf.c, and s_tanf.c.
// Conversion to float by Ian Lance Taylor, Cygnus Support, ian@cygnus.com.
// Debugged and optimized by Bruce D. Evans.
//
// ====================================================
// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//
// Developed at SunPro, a Sun Microsystems, Inc. business.
// Permission to use, copy, modify, and distribute this
// software is freely granted, provided that this notice
// is preserved.
// ====================================================

static const SKDFloat64 SKD_F32_SIN_POLY[] = {
	-1.6666666641626524e-01, 8.333329385889463e-03, -1.9839334836096632e-04, 2.718311493989822e-06,
};

static SKDFloat32 skd_f32_sin_kernel(SKDFloat64 x) {
	const SKDFloat64 z = skd_f64_mul(x, x);
	const SKDFloat64 w = skd_f64_mul(z, z);
	const SKDFloat64 r = skd_f64_add(SKD_F32_SIN_POLY[2], skd_f64_mul(z, SKD_F32_SIN_POLY[3]));
	const SKDFloat64 s = skd_f64_mul(z, x);
	const SKDFloat64 u = skd_f64_add(SKD_F32_SIN_POLY[0], skd_f64_mul(z, SKD_F32_SIN_POLY[1]));
	const SKDFloat64 head = skd_f64_add(x, skd_f64_mul(s, u));
	return (SKDFloat32)skd_f64_add(head, skd_f64_mul(skd_f64_mul(s, w), r));
}

static const SKDFloat64 SKD_F32_COS_POLY[] = {
	-4.99999997251031e-01, 4.166662332373906e-02, -1.388676377460993e-03, 2.439044879627741e-05,
};

static SKDFloat32 skd_f32_cos_kernel(SKDFloat64 x) {
	const SKDFloat64 z = skd_f64_mul(x, x);
	const SKDFloat64 w = skd_f64_mul(z, z);
	const SKDFloat64 r = skd_f64_add(SKD_F32_COS_POLY[2], skd_f64_mul(z, SKD_F32_COS_POLY[3]));
	const SKDFloat64 u = skd_f64_add(1.0, skd_f64_mul(z, SKD_F32_COS_POLY[0]));
	const SKDFloat64 head = skd_f64_add(u, skd_f64_mul(w, SKD_F32_COS_POLY[1]));
	return (SKDFloat32)skd_f64_add(head, skd_f64_mul(skd_f64_mul(w, z), r));
}

// ====================================================
// Copyright 2004 Sun Microsystems, Inc.  All Rights Reserved.
//
// Permission to use, copy, modify, and distribute this
// software is freely granted, provided that this notice
// is preserved.
// ====================================================
static const SKDFloat64 SKD_F32_TAN_POLY[] = {
	3.333313950307914e-01, 1.3339200271297674e-01, 5.338123784456704e-02, 2.4528318116654728e-02,
	2.974357433599673e-03, 9.465647849436732e-03,
};

static SKDFloat32 skd_f32_tan_kernel(SKDFloat64 x, SKDBool odd) {
	const SKDFloat64 z = skd_f64_mul(x, x);
	const SKDFloat64 t = skd_f64_add(SKD_F32_TAN_POLY[2], skd_f64_mul(z, SKD_F32_TAN_POLY[3]));
	const SKDFloat64 w = skd_f64_mul(z, z);
	const SKDFloat64 s = skd_f64_mul(z, x);
	const SKDFloat64 u = skd_f64_add(SKD_F32_TAN_POLY[0], skd_f64_mul(z, SKD_F32_TAN_POLY[1]));
	const SKDFloat64 tail = skd_f64_add(SKD_F32_TAN_POLY[4], skd_f64_mul(z, SKD_F32_TAN_POLY[5]));
	const SKDFloat64 head = skd_f64_add(x, skd_f64_mul(s, u));
	const SKDFloat64 rest = skd_f64_add(t, skd_f64_mul(w, tail));
	const SKDFloat64 r = skd_f64_add(head, skd_f64_mul(skd_f64_mul(s, w), rest));
	return (SKDFloat32)(odd ? skd_f64_div(-1.0, r) : r);
}

// ====================================================
// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//
// Developed at SunSoft, a Sun Microsystems, Inc. business.
// Permission to use, copy, modify, and distribute this
// software is freely granted, provided that this notice
// is preserved.
// ====================================================
static const SKDSint32 SKD_F32_IPIO2_TABLE[] = {
	0xA2F983, 0x6E4E44, 0x1529FC, 0x2757D1, 0xF534DD, 0xC0DB62,
	0x95993C, 0x439041, 0xFE5163, 0xABDEBB, 0xC561B7, 0x246E3A,
	0x424DD2, 0xE00649, 0x2EEA09, 0xD1921C, 0xFE1DEB, 0x1CB129,
	0xA73EE8, 0x8235F5, 0x2EBB44, 0x84E99C, 0x7026B4, 0x5F7E41,
	0x3991D6, 0x398353, 0x39F49C, 0x845F8B, 0xBDF928, 0x3B1FF8,
	0x97FFDE, 0x05980F, 0xEF2F11, 0x8B5A0A, 0x6D1F6D, 0x367ECF,
	0x27CB09, 0xB74F46, 0x3F669E, 0x5FEA2D, 0x7527BA, 0xC7EBE5,
	0xF17B3D, 0x0739F7, 0x8A5292, 0xEA6BFB, 0x5FB11F, 0x8D5D08,
	0x560330, 0x46FC7B, 0x6BABF0, 0xCFBC20, 0x9AF436, 0x1DA9E3,
	0x91615E, 0xE61B08, 0x659985, 0x5F14A0, 0x68408D, 0xFFD880,
	0x4D7327, 0x310606, 0x1556CA, 0x73A8C9, 0x60E27B, 0xC08C6B,
};

static const SKDFloat64 SKD_F32_PIO2_TABLE[] = {
	1.570796251296997e+00, 7.549789415861596e-08, 5.390302529957765e-15, 3.282003415807913e-22,
	1.270655753080676e-29, 1.2293330898111133e-36, 2.7337005381646456e-44, 2.1674168387780482e-51,
};

static SKDSint32 skd_f32_rem_pio2_large(SKDFloat64 x, SKDFloat64* y, SKDSint32 e0) {
	const SKDSint32 jk = 3;
	const SKDFloat64 chunk = skd_f64_pow2(24);
	const SKDFloat64 unit = skd_f64_pow2(-24);
	const SKDSint32 jv = SKD_MAX((e0 - 3) / 24, 0);
	SKDSint32 iq[20];
	SKDFloat64 q[20];
	SKDSint32 q0 = e0 - 24 * (jv + 1);
	SKDSint32 jz = jk;
	SKDSint32 n = 0;
	SKDSint32 ih = 0;
	SKDFloat64 z = 0.0;
	for (SKDSint32 i = 0; i <= jk; i++) {
		q[i] = skd_f64_mul(x, (SKDFloat64)SKD_F32_IPIO2_TABLE[jv + i]);
	}
	for (;;) {
		z = q[jz];
		for (SKDSint32 i = 0, j = jz; j > 0; i++, j--) {
			const SKDFloat64 fw = (SKDFloat64)(SKDSint32)skd_f64_mul(unit, z);
			iq[i] = (SKDSint32)skd_f64_sub(z, skd_f64_mul(chunk, fw));
			z = skd_f64_add(q[j - 1], fw);
		}
		z = skd_f64_scalbn(z, q0);
		z = skd_f64_sub(z, skd_f64_mul(8.0, skd_f64_floor(skd_f64_mul(z, 0.125))));
		n = (SKDSint32)z;
		z = skd_f64_sub(z, (SKDFloat64)n);
		ih = 0;
		if (q0 > 0) {
			const SKDSint32 i = iq[jz - 1] >> (24 - q0);
			n += i;
			iq[jz - 1] -= i << (24 - q0);
			ih = iq[jz - 1] >> (23 - q0);
		} else if (q0 == 0) {
			ih = iq[jz - 1] >> 23;
		} else if (skd_f64_gte(z, 0.5)) {
			ih = 2;
		}
		if (ih > 0) {
			SKDBool carry = false;
			n += 1;
			for (SKDSint32 i = 0; i < jz; i++) {
				const SKDSint32 j = iq[i];
				if (carry) {
					iq[i] = 0xffffff - j;
				} else if (j != 0) {
					carry = true;
					iq[i] = 0x1000000 - j;
				}
			}
			if (q0 == 1) {
				iq[jz - 1] &= 0x7fffff;
			} else if (q0 == 2) {
				iq[jz - 1] &= 0x3fffff;
			}
			if (ih == 2) {
				z = skd_f64_sub(1.0, z);
				z = carry ? skd_f64_sub(z, skd_f64_scalbn(1.0, q0)) : z;
			}
		}
		if (skd_f64_neq(z, 0.0)) {
			break;
		}
		SKDSint32 j = 0;
		for (SKDSint32 i = jz - 1; i >= jk; i--) {
			j |= iq[i];
		}
		if (j != 0) {
			break;
		}
		SKDSint32 k = 1;
		while (iq[jk - k] == 0) {
			k++;
		}
		for (SKDSint32 i = jz + 1; i <= jz + k; i++) {
			q[i] = skd_f64_mul(x, (SKDFloat64)SKD_F32_IPIO2_TABLE[jv + i]);
		}
		jz += k;
	}
	if (skd_f64_eq(z, 0.0)) {
		jz -= 1;
		q0 -= 24;
		while (iq[jz] == 0) {
			jz--;
			q0 -= 24;
		}
	} else {
		z = skd_f64_scalbn(z, -q0);
		if (skd_f64_gte(z, chunk)) {
			const SKDFloat64 fw = (SKDFloat64)(SKDSint32)skd_f64_mul(unit, z);
			iq[jz] = (SKDSint32)skd_f64_sub(z, skd_f64_mul(chunk, fw));
			jz += 1;
			q0 += 24;
			iq[jz] = (SKDSint32)fw;
		} else {
			iq[jz] = (SKDSint32)z;
		}
	}
	SKDFloat64 fw = skd_f64_scalbn(1.0, q0);
	for (SKDSint32 i = jz; i >= 0; i--) {
		q[i] = skd_f64_mul(fw, (SKDFloat64)iq[i]);
		fw = skd_f64_mul(fw, unit);
	}
	SKDFloat64 total = 0.0;
	for (SKDSint32 i = 0; i <= jz; i++) {
		SKDFloat64 sum = 0.0;
		for (SKDSint32 k = 0; k <= jk && k <= jz - i; k++) {
			sum = skd_f64_add(sum, skd_f64_mul(SKD_F32_PIO2_TABLE[k], q[i + k]));
		}
		total = skd_f64_add(total, sum);
	}
	*y = ih == 0 ? total : skd_f64_neg(total);
	return n & 7;
}

static const SKDFloat64 SKD_F32_PIO2_1 = 1.5707963109016418e+00;
static const SKDFloat64 SKD_F32_PIO2_1T = 1.5893254773528196e-08;
static const SKDFloat64 SKD_F32_PIO4 = 7.853981852531433e-01;
static const SKDFloat64 SKD_F32_INVPIO2 = 6.366197723675814e-01;
static const SKDFloat64 SKD_F32_TOINT = 6.755399441055744e+15;

static SKDFloat64 skd_f32_rem_pio2_step(SKDFloat32 x, SKDFloat64 fn) {
	const SKDFloat64 head = skd_f64_sub(x, skd_f64_mul(fn, SKD_F32_PIO2_1));
	return skd_f64_sub(head, skd_f64_mul(fn, SKD_F32_PIO2_1T));
}

static SKDSint32 skd_f32_rem_pio2(SKDFloat32 x, SKDFloat64* y) {
	const SKDUint32 bits = skd_f32_bits(x);
	const SKDUint32 ix = skd_f32_magnitude(bits);
	if (ix < 0x4dc90fdbu) {
		const SKDFloat64 scaled = skd_f64_add(skd_f64_mul(x, SKD_F32_INVPIO2), SKD_F32_TOINT);
		SKDFloat64 fn = skd_f64_sub(scaled, SKD_F32_TOINT);
		SKDSint32 n = (SKDSint32)fn;
		*y = skd_f32_rem_pio2_step(x, fn);
		if (skd_f64_lt(*y, skd_f64_neg(SKD_F32_PIO4))) {
			n--;
			fn = skd_f64_sub(fn, 1.0);
			*y = skd_f32_rem_pio2_step(x, fn);
		} else if (skd_f64_gt(*y, SKD_F32_PIO4)) {
			n++;
			fn = skd_f64_add(fn, 1.0);
			*y = skd_f32_rem_pio2_step(x, fn);
		}
		return n;
	} else if (!skd_f32_is_finite(ix)) {
		*y = skd_f32_sub(x, x);
		return 0;
	}
	const SKDSint32 e0 = skd_f32_iexp(ix) - SKD_F32_MANTISSA;
	const SKDFloat64 tx = skd_f32_from_bits((SKDUint32)(ix - ((SKDUint32)e0 << SKD_F32_MANTISSA)));
	SKDFloat64 ty = 0.0;
	const SKDSint32 n = skd_f32_rem_pio2_large(tx, &ty, e0);
	*y = skd_f32_sign(bits) ? skd_f64_neg(ty) : ty;
	return skd_f32_sign(bits) ? -n : n;
}

static const SKDFloat64 SKD_F32_PIO2_STEPS[] = {
	0.0, 1.5707963267948966e+00, 3.141592653589793e+00, 4.71238898038469e+00, 6.283185307179586e+00,
};

static SKDFloat64 skd_f32_sub_pio2(SKDFloat32 x, SKDUint32 sign, SKDSint32 k) {
	return sign ? skd_f64_add(x, SKD_F32_PIO2_STEPS[k]) : skd_f64_sub(x, SKD_F32_PIO2_STEPS[k]);
}

SKDFloat32 skd_f32_sin(SKDFloat32 x) {
	const SKDUint32 bits = skd_f32_bits(x);
	const SKDUint32 sign = skd_f32_sign(bits);
	const SKDUint32 ix = skd_f32_magnitude(bits);
	SKDFloat64 y = 0.0;
	if (ix <= 0x3f490fdau) {
		return ix < 0x39800000u ? x : skd_f32_sin_kernel(x);
	} else if (ix <= 0x407b53d1u) {
		if (ix > 0x4016cbe3u) {
			return skd_f32_sin_kernel(skd_f64_neg(skd_f32_sub_pio2(x, sign, 2)));
		}
		const SKDFloat32 c = skd_f32_cos_kernel(skd_f32_sub_pio2(x, sign, 1));
		return sign ? skd_f32_neg(c) : c;
	} else if (ix <= 0x40e231d5u) {
		if (ix > 0x40afeddfu) {
			return skd_f32_sin_kernel(skd_f32_sub_pio2(x, sign, 4));
		}
		const SKDFloat32 c = skd_f32_cos_kernel(skd_f32_sub_pio2(x, sign, 3));
		return sign ? c : skd_f32_neg(c);
	} else if (!skd_f32_is_finite(ix)) {
		return skd_f32_sub(x, x);
	}
	switch (skd_f32_rem_pio2(x, &y) & 3) {
	case 0: return skd_f32_sin_kernel(y);
	case 1: return skd_f32_cos_kernel(y);
	case 2: return skd_f32_sin_kernel(skd_f64_neg(y));
	default: return skd_f32_neg(skd_f32_cos_kernel(y));
	}
}

SKDFloat32 skd_f32_cos(SKDFloat32 x) {
	const SKDFloat64* const pio2 = SKD_F32_PIO2_STEPS;
	const SKDUint32 bits = skd_f32_bits(x);
	const SKDUint32 sign = skd_f32_sign(bits);
	const SKDUint32 ix = skd_f32_magnitude(bits);
	SKDFloat64 y = 0.0;
	if (ix <= 0x3f490fdau) {
		return ix < 0x39800000u ? 1.0f : skd_f32_cos_kernel(x);
	} else if (ix <= 0x407b53d1u) {
		if (ix > 0x4016cbe3u) {
			return skd_f32_neg(skd_f32_cos_kernel(skd_f32_sub_pio2(x, sign, 2)));
		}
		return skd_f32_sin_kernel(sign ? skd_f64_add(x, pio2[1]) : skd_f64_sub(pio2[1], x));
	} else if (ix <= 0x40e231d5u) {
		if (ix > 0x40afeddfu) {
			return skd_f32_cos_kernel(skd_f32_sub_pio2(x, sign, 4));
		}
		const SKDFloat64 shifted = sign
			? skd_f64_sub(skd_f32_neg(x), pio2[3])
			: skd_f64_sub(x, pio2[3]);
		return skd_f32_sin_kernel(shifted);
	} else if (!skd_f32_is_finite(ix)) {
		return skd_f32_sub(x, x);
	}
	switch (skd_f32_rem_pio2(x, &y) & 3) {
	case 0: return skd_f32_cos_kernel(y);
	case 1: return skd_f32_sin_kernel(skd_f64_neg(y));
	case 2: return skd_f32_neg(skd_f32_cos_kernel(y));
	default: return skd_f32_sin_kernel(y);
	}
}

SKDFloat32 skd_f32_tan(SKDFloat32 x) {
	const SKDUint32 bits = skd_f32_bits(x);
	const SKDUint32 sign = skd_f32_sign(bits);
	const SKDUint32 ix = skd_f32_magnitude(bits);
	SKDFloat64 y = 0.0;
	if (ix <= 0x3f490fdau) {
		return ix < 0x39800000u ? x : skd_f32_tan_kernel(x, false);
	} else if (ix <= 0x407b53d1u) {
		if (ix <= 0x4016cbe3u) {
			return skd_f32_tan_kernel(skd_f32_sub_pio2(x, sign, 1), true);
		}
		return skd_f32_tan_kernel(skd_f32_sub_pio2(x, sign, 2), false);
	} else if (ix <= 0x40e231d5u) {
		if (ix <= 0x40afeddfu) {
			return skd_f32_tan_kernel(skd_f32_sub_pio2(x, sign, 3), true);
		}
		return skd_f32_tan_kernel(skd_f32_sub_pio2(x, sign, 4), false);
	} else if (!skd_f32_is_finite(ix)) {
		return skd_f32_sub(x, x);
	}
	const SKDSint32 n = skd_f32_rem_pio2(x, &y);
	return skd_f32_tan_kernel(y, (n & 1) != 0);
}

// Pi-scaled trigonometric functions ---------------------------------------------------------------

static SKDSint32 skd_f32_rem_half(SKDFloat32 x, SKDFloat64* y) {
	const SKDFloat64 r = skd_f64_sub(x, skd_f64_mul(2.0, skd_f64_rint(skd_f64_mul(x, 0.5))));
	const SKDFloat64 q = skd_f64_rint(skd_f64_mul(r, 2.0));
	*y = skd_f64_mul(skd_f64_sub(r, skd_f64_mul(q, 0.5)), SKD_F32_PIO2_STEPS[2]);
	return (SKDSint32)q & 3;
}

SKDFloat32 skd_f32_sinpi(SKDFloat32 x) {
	SKDFloat64 y = 0.0;
	if (!skd_f32_is_finite(skd_f32_bits(x))) {
		return skd_f32_sub(x, x);
	}
	const SKDSint32 n = skd_f32_rem_half(x, &y);
	if (skd_f64_eq(y, 0.0) && !(n & 1)) {
		return skd_f32_mul(x, 0.0f);
	}
	switch (n) {
	case 0: return skd_f32_sin_kernel(y);
	case 1: return skd_f32_cos_kernel(y);
	case 2: return skd_f32_neg(skd_f32_sin_kernel(y));
	default: return skd_f32_neg(skd_f32_cos_kernel(y));
	}
}

SKDFloat32 skd_f32_cospi(SKDFloat32 x) {
	SKDFloat64 y = 0.0;
	if (!skd_f32_is_finite(skd_f32_bits(x))) {
		return skd_f32_sub(x, x);
	}
	const SKDSint32 n = skd_f32_rem_half(x, &y);
	if (skd_f64_eq(y, 0.0) && (n & 1)) {
		return 0.0f;
	}
	switch (n) {
	case 0: return skd_f32_cos_kernel(y);
	case 1: return skd_f32_neg(skd_f32_sin_kernel(y));
	case 2: return skd_f32_neg(skd_f32_cos_kernel(y));
	default: return skd_f32_sin_kernel(y);
	}
}

SKDFloat32 skd_f32_tanpi(SKDFloat32 x) {
	SKDFloat64 y = 0.0;
	if (!skd_f32_is_finite(skd_f32_bits(x))) {
		return skd_f32_sub(x, x);
	}
	const SKDSint32 n = skd_f32_rem_half(x, &y);
	if (skd_f64_neq(y, 0.0)) {
		return skd_f32_tan_kernel(y, (n & 1) != 0);
	} else if (n & 1) {
		return skd_f32_from_bits(skd_f32_pack(n == 3, SKD_F32_UEXP_MAX, 0));
	}
	const SKDFloat32 zero = skd_f32_mul(x, 0.0f);
	return n == 2 ? skd_f32_neg(zero) : zero;
}

// Inverse trigonometric functions -----------------------------------------------------------------
// Ported from musl's asinf, acosf, atanf, and atan2f, from FreeBSD
// /usr/src/lib/msun/src/e_asinf.c, e_acosf.c, s_atanf.c, and e_atan2f.c.
// Conversion to float by Ian Lance Taylor, Cygnus Support, ian@cygnus.com.
//
// ====================================================
// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//
// Developed at SunPro, a Sun Microsystems, Inc. business.
// Permission to use, copy, modify, and distribute this
// software is freely granted, provided that this notice
// is preserved.
// ====================================================

static const SKDFloat32 SKD_F32_ASIN_POLY[] = {
	1.6666587e-01f, -4.2743422e-02f, -8.656363e-03f,
};

static const SKDFloat32 SKD_F32_ASIN_QS1 = -7.0662963e-01f;
static const SKDFloat64 SKD_F32_PIO2 = 1.5707963267948966e+00;
static const SKDFloat32 SKD_F32_PIO2_HI = 1.5707963e+00f;
static const SKDFloat32 SKD_F32_PIO2_LO = 7.5497894e-08f;

static SKDFloat32 skd_f32_asin_ratio(SKDFloat32 z) {
	const SKDFloat32 inner = skd_f32_add(SKD_F32_ASIN_POLY[1], skd_f32_mul(z, SKD_F32_ASIN_POLY[2]));
	const SKDFloat32 p = skd_f32_mul(z, skd_f32_add(SKD_F32_ASIN_POLY[0], skd_f32_mul(z, inner)));
	const SKDFloat32 q = skd_f32_add(1.0f, skd_f32_mul(z, SKD_F32_ASIN_QS1));
	return skd_f32_div(p, q);
}

SKDFloat32 skd_f32_asin(SKDFloat32 x) {
	const SKDUint32 bits = skd_f32_bits(x);
	const SKDUint32 ix = skd_f32_magnitude(bits);
	if (ix >= 0x3f800000u) {
		if (ix == 0x3f800000u) {
			return (SKDFloat32)skd_f64_add(skd_f64_mul(x, SKD_F32_PIO2), skd_f32_pow2(-120));
		}
		return skd_f32_div(0.0f, skd_f32_sub(x, x));
	} else if (ix < 0x3f000000u) {
		if (ix < 0x39800000u && ix >= 0x00800000u) {
			return x;
		}
		return skd_f32_add(x, skd_f32_mul(x, skd_f32_asin_ratio(skd_f32_mul(x, x))));
	}
	const SKDFloat32 z = skd_f32_mul(skd_f32_sub(1.0f, skd_f32_from_bits(ix)), 0.5f);
	const SKDFloat64 s = skd_f64_sqrt(z);
	const SKDFloat64 r = skd_f64_add(s, skd_f64_mul(s, skd_f32_asin_ratio(z)));
	const SKDFloat32 y = (SKDFloat32)skd_f64_sub(SKD_F32_PIO2, skd_f64_mul(2.0, r));
	return skd_f32_sign(bits) ? skd_f32_neg(y) : y;
}

SKDFloat32 skd_f32_acos(SKDFloat32 x) {
	const SKDUint32 bits = skd_f32_bits(x);
	const SKDUint32 sign = skd_f32_sign(bits);
	const SKDUint32 ix = skd_f32_magnitude(bits);
	if (ix >= 0x3f800000u) {
		if (ix == 0x3f800000u) {
			return sign ? skd_f32_add(skd_f32_mul(2.0f, SKD_F32_PIO2_HI), skd_f32_pow2(-120)) : 0.0f;
		}
		return skd_f32_div(0.0f, skd_f32_sub(x, x));
	} else if (ix < 0x3f000000u) {
		if (ix <= 0x32800000u) {
			return skd_f32_add(SKD_F32_PIO2_HI, skd_f32_pow2(-120));
		}
		const SKDFloat32 r = skd_f32_mul(x, skd_f32_asin_ratio(skd_f32_mul(x, x)));
		return skd_f32_sub(SKD_F32_PIO2_HI, skd_f32_sub(x, skd_f32_sub(SKD_F32_PIO2_LO, r)));
	} else if (sign) {
		const SKDFloat32 z = skd_f32_mul(skd_f32_add(1.0f, x), 0.5f);
		const SKDFloat32 s = skd_f32_sqrt(z);
		const SKDFloat32 w = skd_f32_sub(skd_f32_mul(skd_f32_asin_ratio(z), s), SKD_F32_PIO2_LO);
		return skd_f32_mul(2.0f, skd_f32_sub(SKD_F32_PIO2_HI, skd_f32_add(s, w)));
	}
	const SKDFloat32 z = skd_f32_mul(skd_f32_sub(1.0f, x), 0.5f);
	const SKDFloat32 s = skd_f32_sqrt(z);
	const SKDFloat32 df = skd_f32_from_bits(skd_f32_bits(s) & 0xfffff000u);
	const SKDFloat32 c = skd_f32_div(skd_f32_sub(z, skd_f32_mul(df, df)), skd_f32_add(s, df));
	const SKDFloat32 w = skd_f32_add(skd_f32_mul(skd_f32_asin_ratio(z), s), c);
	return skd_f32_mul(2.0f, skd_f32_add(df, w));
}

static const SKDFloat32 SKD_F32_ATAN_HI[] = {
	4.636476e-01f, 7.853981e-01f, 9.827937e-01f, 1.5707963e+00f,
};

static const SKDFloat32 SKD_F32_ATAN_LO[] = {
	5.0121582e-09f, 3.7748947e-08f, 3.4473217e-08f, 7.5497894e-08f,
};

static const SKDFloat32 SKD_F32_ATAN_POLY[] = {
	3.3333328e-01f, -1.9999158e-01f, 1.4253636e-01f, -1.06480174e-01f, 6.1687607e-02f,
};

SKDFloat32 skd_f32_atan(SKDFloat32 x) {
	const SKDUint32 bits = skd_f32_bits(x);
	const SKDUint32 sign = skd_f32_sign(bits);
	const SKDUint32 ix = skd_f32_magnitude(bits);
	SKDSint32 id = -1;
	if (ix >= 0x4c800000u) {
		if (skd_f32_is_nan(bits)) {
			return x;
		}
		const SKDFloat32 z = skd_f32_add(SKD_F32_ATAN_HI[3], skd_f32_pow2(-120));
		return sign ? skd_f32_neg(z) : z;
	} else if (ix < 0x3ee00000u) {
		if (ix < 0x39800000u) {
			return x;
		}
	} else {
		const SKDFloat32 a = skd_f32_from_bits(ix);
		if (ix < 0x3f300000u) {
			id = 0;
			x = skd_f32_div(skd_f32_sub(skd_f32_mul(2.0f, a), 1.0f), skd_f32_add(2.0f, a));
		} else if (ix < 0x3f980000u) {
			id = 1;
			x = skd_f32_div(skd_f32_sub(a, 1.0f), skd_f32_add(a, 1.0f));
		} else if (ix < 0x401c0000u) {
			id = 2;
			x = skd_f32_div(skd_f32_sub(a, 1.5f), skd_f32_add(1.0f, skd_f32_mul(1.5f, a)));
		} else {
			id = 3;
			x = skd_f32_div(-1.0f, a);
		}
	}
	const SKDFloat32 z = skd_f32_mul(x, x);
	const SKDFloat32 w = skd_f32_mul(z, z);
	const SKDFloat32* const at = SKD_F32_ATAN_POLY;
	const SKDFloat32 odd = skd_f32_add(at[2], skd_f32_mul(w, at[4]));
	const SKDFloat32 s1 = skd_f32_mul(z, skd_f32_add(at[0], skd_f32_mul(w, odd)));
	const SKDFloat32 s2 = skd_f32_mul(w, skd_f32_add(at[1], skd_f32_mul(w, at[3])));
	const SKDFloat32 s = skd_f32_mul(x, skd_f32_add(s1, s2));
	if (id < 0) {
		return skd_f32_sub(x, s);
	}
	const SKDFloat32 low = skd_f32_sub(skd_f32_sub(s, SKD_F32_ATAN_LO[id]), x);
	const SKDFloat32 made = skd_f32_sub(SKD_F32_ATAN_HI[id], low);
	return sign ? skd_f32_neg(made) : made;
}

static const SKDFloat32 SKD_F32_PI = 3.1415927e+00f;
static const SKDFloat32 SKD_F32_PI_LO = -8.742278e-08f;

SKDFloat32 skd_f32_atan2(SKDFloat32 y, SKDFloat32 x) {
	const SKDUint32 bx = skd_f32_bits(x);
	const SKDUint32 by = skd_f32_bits(y);
	if (skd_f32_is_nan(bx) || skd_f32_is_nan(by)) {
		return skd_f32_add(x, y);
	} else if (bx == 0x3f800000u) {
		return skd_f32_atan(y);
	}
	const SKDUint32 m = skd_f32_sign(by) | (bx >> 30 & 2);
	const SKDUint32 ix = skd_f32_magnitude(bx);
	const SKDUint32 iy = skd_f32_magnitude(by);
	const SKDFloat32 half = skd_f32_div(SKD_F32_PI, 2.0f);
	if (iy == 0) {
		if (m < 2) {
			return y;
		}
		return m == 2 ? SKD_F32_PI : skd_f32_neg(SKD_F32_PI);
	} else if (ix == 0) {
		return m & 1 ? skd_f32_neg(half) : half;
	} else if (ix == 0x7f800000u) {
		const SKDFloat32 corner = m & 2
			? skd_f32_div(skd_f32_mul(3.0f, SKD_F32_PI), 4.0f)
			: skd_f32_div(SKD_F32_PI, 4.0f);
		const SKDFloat32 edge = m & 2 ? SKD_F32_PI : 0.0f;
		const SKDFloat32 made = iy == 0x7f800000u ? corner : edge;
		return m & 1 ? skd_f32_neg(made) : made;
	} else if (ix + (26u << SKD_F32_MANTISSA) < iy || iy == 0x7f800000u) {
		return m & 1 ? skd_f32_neg(half) : half;
	}
	const SKDBool tiny = (m & 2) && iy + (26u << SKD_F32_MANTISSA) < ix;
	const SKDFloat32 z = tiny ? 0.0f : skd_f32_atan(skd_f32_abs(skd_f32_div(y, x)));
	switch (m) {
	case 0: return z;
	case 1: return skd_f32_neg(z);
	case 2: return skd_f32_sub(SKD_F32_PI, skd_f32_sub(z, SKD_F32_PI_LO));
	default: return skd_f32_sub(skd_f32_sub(z, SKD_F32_PI_LO), SKD_F32_PI);
	}
}

// Exponentials ------------------------------------------------------------------------------------
// Ported from musl's exp2, exp2f, expf, exp10f, expm1f, and __expo2f.
//
// exp2, exp2f, and expf:
// Copyright (c) 2017-2018, Arm Limited.
// SPDX-License-Identifier: MIT
//
// expm1f, from FreeBSD /usr/src/lib/msun/src/s_expm1f.c:
// Conversion to float by Ian Lance Taylor, Cygnus Support, ian@cygnus.com.
//
// ====================================================
// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//
// Developed at SunPro, a Sun Microsystems, Inc. business.
// Permission to use, copy, modify, and distribute this
// software is freely granted, provided that this notice
// is preserved.
// ====================================================

static const SKDUint64 SKD_F64_EXP2_TABLE[] = {
	0x0ull, 0x3ff0000000000000ull, 0x3c9b3b4f1a88bf6eull, 0x3feff63da9fb3335ull,
	0xbc7160139cd8dc5dull, 0x3fefec9a3e778061ull, 0xbc905e7a108766d1ull, 0x3fefe315e86e7f85ull,
	0x3c8cd2523567f613ull, 0x3fefd9b0d3158574ull, 0xbc8bce8023f98efaull, 0x3fefd06b29ddf6deull,
	0x3c60f74e61e6c861ull, 0x3fefc74518759bc8ull, 0x3c90a3e45b33d399ull, 0x3fefbe3ecac6f383ull,
	0x3c979aa65d837b6dull, 0x3fefb5586cf9890full, 0x3c8eb51a92fdeffcull, 0x3fefac922b7247f7ull,
	0x3c3ebe3d702f9cd1ull, 0x3fefa3ec32d3d1a2ull, 0xbc6a033489906e0bull, 0x3fef9b66affed31bull,
	0xbc9556522a2fbd0eull, 0x3fef9301d0125b51ull, 0xbc5080ef8c4eea55ull, 0x3fef8abdc06c31ccull,
	0xbc91c923b9d5f416ull, 0x3fef829aaea92de0ull, 0x3c80d3e3e95c55afull, 0x3fef7a98c8a58e51ull,
	0xbc801b15eaa59348ull, 0x3fef72b83c7d517bull, 0xbc8f1ff055de323dull, 0x3fef6af9388c8deaull,
	0x3c8b898c3f1353bfull, 0x3fef635beb6fcb75ull, 0xbc96d99c7611eb26ull, 0x3fef5be084045cd4ull,
	0x3c9aecf73e3a2f60ull, 0x3fef54873168b9aaull, 0xbc8fe782cb86389dull, 0x3fef4d5022fcd91dull,
	0x3c8a6f4144a6c38dull, 0x3fef463b88628cd6ull, 0x3c807a05b0e4047dull, 0x3fef3f49917ddc96ull,
	0x3c968efde3a8a894ull, 0x3fef387a6e756238ull, 0x3c875e18f274487dull, 0x3fef31ce4fb2a63full,
	0x3c80472b981fe7f2ull, 0x3fef2b4565e27cddull, 0xbc96b87b3f71085eull, 0x3fef24dfe1f56381ull,
	0x3c82f7e16d09ab31ull, 0x3fef1e9df51fdee1ull, 0xbc3d219b1a6fbffaull, 0x3fef187fd0dad990ull,
	0x3c8b3782720c0ab4ull, 0x3fef1285a6e4030bull, 0x3c6e149289cecb8full, 0x3fef0cafa93e2f56ull,
	0x3c834d754db0abb6ull, 0x3fef06fe0a31b715ull, 0x3c864201e2ac744cull, 0x3fef0170fc4cd831ull,
	0x3c8fdd395dd3f84aull, 0x3feefc08b26416ffull, 0xbc86a3803b8e5b04ull, 0x3feef6c55f929ff1ull,
	0xbc924aedcc4b5068ull, 0x3feef1a7373aa9cbull, 0xbc9907f81b512d8eull, 0x3feeecae6d05d866ull,
	0xbc71d1e83e9436d2ull, 0x3feee7db34e59ff7ull, 0xbc991919b3ce1b15ull, 0x3feee32dc313a8e5ull,
	0x3c859f48a72a4c6dull, 0x3feedea64c123422ull, 0xbc9312607a28698aull, 0x3feeda4504ac801cull,
	0xbc58a78f4817895bull, 0x3feed60a21f72e2aull, 0xbc7c2c9b67499a1bull, 0x3feed1f5d950a897ull,
	0x3c4363ed60c2ac11ull, 0x3feece086061892dull, 0x3c9666093b0664efull, 0x3feeca41ed1d0057ull,
	0x3c6ecce1daa10379ull, 0x3feec6a2b5c13cd0ull, 0x3c93ff8e3f0f1230ull, 0x3feec32af0d7d3deull,
	0x3c7690cebb7aafb0ull, 0x3feebfdad5362a27ull, 0x3c931dbdeb54e077ull, 0x3feebcb299fddd0dull,
	0xbc8f94340071a38eull, 0x3feeb9b2769d2ca7ull, 0xbc87deccdc93a349ull, 0x3feeb6daa2cf6642ull,
	0xbc78dec6bd0f385full, 0x3feeb42b569d4f82ull, 0xbc861246ec7b5cf6ull, 0x3feeb1a4ca5d920full,
	0x3c93350518fdd78eull, 0x3feeaf4736b527daull, 0x3c7b98b72f8a9b05ull, 0x3feead12d497c7fdull,
	0x3c9063e1e21c5409ull, 0x3feeab07dd485429ull, 0x3c34c7855019c6eaull, 0x3feea9268a5946b7ull,
	0x3c9432e62b64c035ull, 0x3feea76f15ad2148ull, 0xbc8ce44a6199769full, 0x3feea5e1b976dc09ull,
	0xbc8c33c53bef4da8ull, 0x3feea47eb03a5585ull, 0xbc845378892be9aeull, 0x3feea34634ccc320ull,
	0xbc93cedd78565858ull, 0x3feea23882552225ull, 0x3c5710aa807e1964ull, 0x3feea155d44ca973ull,
	0xbc93b3efbf5e2228ull, 0x3feea09e667f3bcdull, 0xbc6a12ad8734b982ull, 0x3feea012750bdabfull,
	0xbc6367efb86da9eeull, 0x3fee9fb23c651a2full, 0xbc80dc3d54e08851ull, 0x3fee9f7df9519484ull,
	0xbc781f647e5a3ecfull, 0x3fee9f75e8ec5f74ull, 0xbc86ee4ac08b7db0ull, 0x3fee9f9a48a58174ull,
	0xbc8619321e55e68aull, 0x3fee9feb564267c9ull, 0x3c909ccb5e09d4d3ull, 0x3feea0694fde5d3full,
	0xbc7b32dcb94da51dull, 0x3feea11473eb0187ull, 0x3c94ecfd5467c06bull, 0x3feea1ed0130c132ull,
	0x3c65ebe1abd66c55ull, 0x3feea2f336cf4e62ull, 0xbc88a1c52fb3cf42ull, 0x3feea427543e1a12ull,
	0xbc9369b6f13b3734ull, 0x3feea589994cce13ull, 0xbc805e843a19ff1eull, 0x3feea71a4623c7adull,
	0xbc94d450d872576eull, 0x3feea8d99b4492edull, 0x3c90ad675b0e8a00ull, 0x3feeaac7d98a6699ull,
	0x3c8db72fc1f0eab4ull, 0x3feeace5422aa0dbull, 0xbc65b6609cc5e7ffull, 0x3feeaf3216b5448cull,
	0x3c7bf68359f35f44ull, 0x3feeb1ae99157736ull, 0xbc93091fa71e3d83ull, 0x3feeb45b0b91ffc6ull,
	0xbc5da9b88b6c1e29ull, 0x3feeb737b0cdc5e5ull, 0xbc6c23f97c90b959ull, 0x3feeba44cbc8520full,
	0xbc92434322f4f9aaull, 0x3feebd829fde4e50ull, 0xbc85ca6cd7668e4bull, 0x3feec0f170ca07baull,
	0x3c71affc2b91ce27ull, 0x3feec49182a3f090ull, 0x3c6dd235e10a73bbull, 0x3feec86319e32323ull,
	0xbc87c50422622263ull, 0x3feecc667b5de565ull, 0x3c8b1c86e3e231d5ull, 0x3feed09bec4a2d33ull,
	0xbc91bbd1d3bcbb15ull, 0x3feed503b23e255dull, 0x3c90cc319cee31d2ull, 0x3feed99e1330b358ull,
	0x3c8469846e735ab3ull, 0x3feede6b5579fdbfull, 0xbc82dfcd978e9db4ull, 0x3feee36bbfd3f37aull,
	0x3c8c1a7792cb3387ull, 0x3feee89f995ad3adull, 0xbc907b8f4ad1d9faull, 0x3feeee07298db666ull,
	0xbc55c3d956dcaebaull, 0x3feef3a2b84f15fbull, 0xbc90a40e3da6f640ull, 0x3feef9728de5593aull,
	0xbc68d6f438ad9334ull, 0x3feeff76f2fb5e47ull, 0xbc91eee26b588a35ull, 0x3fef05b030a1064aull,
	0x3c74ffd70a5fddcdull, 0x3fef0c1e904bc1d2ull, 0xbc91bdfbfa9298acull, 0x3fef12c25bd71e09ull,
	0x3c736eae30af0cb3ull, 0x3fef199bdd85529cull, 0x3c8ee3325c9ffd94ull, 0x3fef20ab5fffd07aull,
	0x3c84e08fd10959acull, 0x3fef27f12e57d14bull, 0x3c63cdaf384e1a67ull, 0x3fef2f6d9406e7b5ull,
	0x3c676b2c6c921968ull, 0x3fef3720dcef9069ull, 0xbc808a1883ccb5d2ull, 0x3fef3f0b555dc3faull,
	0xbc8fad5d3ffffa6full, 0x3fef472d4a07897cull, 0xbc900dae3875a949ull, 0x3fef4f87080d89f2ull,
	0x3c74a385a63d07a7ull, 0x3fef5818dcfba487ull, 0xbc82919e2040220full, 0x3fef60e316c98398ull,
	0x3c8e5a50d5c192acull, 0x3fef69e603db3285ull, 0x3c843a59ac016b4bull, 0x3fef7321f301b460ull,
	0xbc82d52107b43e1full, 0x3fef7c97337b9b5full, 0xbc892ab93b470dc9ull, 0x3fef864614f5a129ull,
	0x3c74b604603a88d3ull, 0x3fef902ee78b3ff6ull, 0x3c83c5ec519d7271ull, 0x3fef9a51fbc74c83ull,
	0xbc8ff7128fd391f0ull, 0x3fefa4afa2a490daull, 0xbc8dae98e223747dull, 0x3fefaf482d8e67f1ull,
	0x3c8ec3bc41aa2008ull, 0x3fefba1bee615a27ull, 0x3c842b94c3a9eb32ull, 0x3fefc52b376bba97ull,
	0x3c8a64a931d185eeull, 0x3fefd0765b6e4540ull, 0xbc8e37bae43be3edull, 0x3fefdbfdad9cbe14ull,
	0x3c77893b4d91cd9dull, 0x3fefe7c1819e90d8ull, 0x3c5305c14160cc89ull, 0x3feff3c22b8f71f1ull,
};

static SKDUint32 skd_f64_top12(SKDFloat64 x) {
	return (SKDUint32)(skd_f64_bits(x) >> 52);
}

static SKDFloat64 skd_f64_exp2_special(SKDFloat64 tmp, SKDUint64 sbits, SKDUint64 ki) {
	if ((ki & 0x80000000u) == 0) {
		const SKDFloat64 scale = skd_f64_from_bits(sbits - (1ull << SKD_F64_MANTISSA));
		return skd_f64_mul(2.0, skd_f64_add(scale, skd_f64_mul(scale, tmp)));
	}
	const SKDUint64 lift = (SKDUint64)(SKD_F64_BIAS - 1) << SKD_F64_MANTISSA;
	const SKDFloat64 scale = skd_f64_from_bits(sbits + lift);
	const SKDFloat64 st = skd_f64_mul(scale, tmp);
	SKDFloat64 y = skd_f64_add(scale, st);
	if (skd_f64_lt(y, 1.0)) {
		const SKDFloat64 hi = skd_f64_add(1.0, y);
		const SKDFloat64 lo = skd_f64_add(skd_f64_sub(scale, y), st);
		const SKDFloat64 sum = skd_f64_add(skd_f64_add(skd_f64_sub(1.0, hi), y), lo);
		y = skd_f64_sub(skd_f64_add(hi, sum), 1.0);
		y = skd_f64_eq(y, 0.0) ? 0.0 : y;
	}
	return skd_f64_mul(skd_f64_pow2(1 - SKD_F64_BIAS), y);
}

static const SKDFloat64 SKD_F64_EXP2_POLY[] = {
	6.931471805599453e-01, 2.4022650695909065e-01, 5.55041086686087e-02, 9.618131975721055e-03,
	1.3332074570119598e-03,
};

static const SKDFloat64 SKD_F64_EXP2_SHIFT = 5.2776558133248e+13;

static SKDFloat64 skd_f64_exp2(SKDFloat64 x) {
	const SKDUint32 table = 7;
	const SKDUint64 bits = skd_f64_bits(x);
	const SKDUint32 tiny = skd_f64_top12(skd_f64_pow2(-54));
	SKDUint32 abstop = skd_f64_top12(x) & 0x7ff;
	if (abstop - tiny >= skd_f64_top12(512.0) - tiny) {
		if (abstop - tiny >= 0x80000000u) {
			return skd_f64_add(1.0, x);
		} else if (abstop >= skd_f64_top12(1024.0)) {
			if (bits == skd_f64_pack(1, SKD_F64_UEXP_MAX, 0)) {
				return 0.0;
			} else if (!skd_f64_is_finite(bits)) {
				return skd_f64_add(1.0, x);
			} else if (!skd_f64_sign(bits)) {
				return skd_f64_mul(skd_f64_pow2(769), skd_f64_pow2(769));
			} else if (bits >= skd_f64_bits(-1075.0)) {
				return skd_f64_mul(skd_f64_pow2(-767), skd_f64_pow2(-767));
			}
		}
		abstop = 2 * bits > 2 * skd_f64_bits(928.0) ? 0 : abstop;
	}
	const SKDFloat64 shifted = skd_f64_add(x, SKD_F64_EXP2_SHIFT);
	const SKDUint64 ki = skd_f64_bits(shifted);
	const SKDFloat64 r = skd_f64_sub(x, skd_f64_sub(shifted, SKD_F64_EXP2_SHIFT));
	const SKDUint64 id = 2 * (ki % (1u << table));
	const SKDUint64 sbits = SKD_F64_EXP2_TABLE[id + 1] + (ki << (SKD_F64_MANTISSA - table));
	const SKDFloat64 r2 = skd_f64_mul(r, r);
	const SKDFloat64* const c = SKD_F64_EXP2_POLY;
	const SKDFloat64 tail = skd_f64_from_bits(SKD_F64_EXP2_TABLE[id]);
	const SKDFloat64 low = skd_f64_add(tail, skd_f64_mul(r, c[0]));
	const SKDFloat64 middle = skd_f64_mul(r2, skd_f64_add(c[1], skd_f64_mul(r, c[2])));
	const SKDFloat64 high = skd_f64_mul(skd_f64_mul(r2, r2), skd_f64_add(c[3], skd_f64_mul(r, c[4])));
	const SKDFloat64 tmp = skd_f64_add(skd_f64_add(low, middle), high);
	if (abstop == 0) {
		return skd_f64_exp2_special(tmp, sbits, ki);
	}
	const SKDFloat64 scale = skd_f64_from_bits(sbits);
	return skd_f64_add(scale, skd_f64_mul(scale, tmp));
}

static const SKDUint64 SKD_F32_EXP2_TABLE[] = {
	0x3ff0000000000000ull, 0x3fefd9b0d3158574ull, 0x3fefb5586cf9890full, 0x3fef9301d0125b51ull,
	0x3fef72b83c7d517bull, 0x3fef54873168b9aaull, 0x3fef387a6e756238ull, 0x3fef1e9df51fdee1ull,
	0x3fef06fe0a31b715ull, 0x3feef1a7373aa9cbull, 0x3feedea64c123422ull, 0x3feece086061892dull,
	0x3feebfdad5362a27ull, 0x3feeb42b569d4f82ull, 0x3feeab07dd485429ull, 0x3feea47eb03a5585ull,
	0x3feea09e667f3bcdull, 0x3fee9f75e8ec5f74ull, 0x3feea11473eb0187ull, 0x3feea589994cce13ull,
	0x3feeace5422aa0dbull, 0x3feeb737b0cdc5e5ull, 0x3feec49182a3f090ull, 0x3feed503b23e255dull,
	0x3feee89f995ad3adull, 0x3feeff76f2fb5e47ull, 0x3fef199bdd85529cull, 0x3fef3720dcef9069ull,
	0x3fef5818dcfba487ull, 0x3fef7c97337b9b5full, 0x3fefa4afa2a490daull, 0x3fefd0765b6e4540ull,
};

static const SKDFloat64 SKD_F32_EXP2_SHIFT = 2.11106232532992e+14;

static const SKDFloat64 SKD_F32_EXP2_POLY[] = {
	5.550361559341535e-02, 2.402284522445722e-01, 6.931471806916203e-01,
};

static SKDFloat32 skd_f32_exp2_core(SKDFloat64 z, SKDFloat64 shift, const SKDFloat64* poly,
                                    SKDUint64 bias)
{
	const SKDUint32 table = 5;
	const SKDFloat64 shifted = skd_f64_add(z, shift);
	const SKDUint64 ki = skd_f64_bits(shifted);
	const SKDFloat64 r = skd_f64_sub(z, skd_f64_sub(shifted, shift));
	const SKDUint64 scale = (ki + bias) << (SKD_F64_MANTISSA - table);
	const SKDUint64 t = SKD_F32_EXP2_TABLE[ki % (1u << table)] + scale;
	const SKDFloat64 p = skd_f64_add(skd_f64_mul(poly[0], r), poly[1]);
	const SKDFloat64 y = skd_f64_add(skd_f64_mul(poly[2], r), 1.0);
	const SKDFloat64 r2 = skd_f64_mul(r, r);
	return (SKDFloat32)skd_f64_mul(skd_f64_add(skd_f64_mul(p, r2), y), skd_f64_from_bits(t));
}

SKDFloat32 skd_f32_exp2(SKDFloat32 x) {
	const SKDUint32 bits = skd_f32_bits(x);
	const SKDUint32 abstop = bits >> 20 & 0x7ff;
	const SKDUint32 inf = skd_f32_pack(0, SKD_F32_UEXP_MAX, 0);
	if (abstop >= skd_f32_bits(128.0f) >> 20) {
		if (bits == skd_f32_pack(1, SKD_F32_UEXP_MAX, 0)) {
			return 0.0f;
		} else if (abstop >= inf >> 20) {
			return skd_f32_add(x, x);
		} else if (skd_f32_gt(x, 0.0f)) {
			return skd_f32_overflow(0);
		} else if (skd_f32_lte(x, -150.0f)) {
			return skd_f32_underflow(0);
		}
	}
	return skd_f32_exp2_core(x, SKD_F32_EXP2_SHIFT, SKD_F32_EXP2_POLY, 0);
}

static const SKDFloat64 SKD_F32_EXP_POLY[] = {
	1.6938359250920212e-06, 2.3459809789509004e-04, 2.1660849396613134e-02,
};

static const SKDFloat64 SKD_F32_INVLN2N = 4.616624130844683e+01;
static const SKDFloat32 SKD_F32_EXP_OVERFLOW = 8.872283e+01f;
static const SKDFloat32 SKD_F32_EXP_UNDERFLOW = -1.0397208e+02f;

SKDFloat32 skd_f32_exp(SKDFloat32 x) {
	const SKDUint32 bits = skd_f32_bits(x);
	const SKDUint32 abstop = bits >> 20 & 0x7ff;
	const SKDUint32 inf = skd_f32_pack(0, SKD_F32_UEXP_MAX, 0);
	if (abstop >= skd_f32_bits(88.0f) >> 20) {
		if (bits == skd_f32_pack(1, SKD_F32_UEXP_MAX, 0)) {
			return 0.0f;
		} else if (abstop >= inf >> 20) {
			return skd_f32_add(x, x);
		} else if (skd_f32_gt(x, SKD_F32_EXP_OVERFLOW)) {
			return skd_f32_overflow(0);
		} else if (skd_f32_lt(x, SKD_F32_EXP_UNDERFLOW)) {
			return skd_f32_underflow(0);
		}
	}
	const SKDFloat64 z = skd_f64_mul(SKD_F32_INVLN2N, x);
	return skd_f32_exp2_core(z, SKD_F32_TOINT, SKD_F32_EXP_POLY, 0);
}

static const SKDFloat32 SKD_F32_EXP10_POWERS[] = {
	1.0e-07f, 1.0e-06f, 1.0e-05f, 1.0e-04f, 1.0e-03f, 1.0e-02f, 1.0e-01f, 1.0e+00f, 1.0e+01f,
	1.0e+02f, 1.0e+03f, 1.0e+04f, 1.0e+05f, 1.0e+06f, 1.0e+07f,
};

static const SKDFloat64 SKD_F32_LOG2_10 = 3.321928094887362e+00;

SKDFloat32 skd_f32_exp10(SKDFloat32 x) {
	SKDFloat32 n = 0.0f;
	const SKDFloat32 y = skd_f32_modf(x, &n);
	if (skd_f32_uexp(skd_f32_bits(n)) >= SKD_F32_BIAS + 3) {
		return (SKDFloat32)skd_f64_exp2(skd_f64_mul(SKD_F32_LOG2_10, x));
	}
	const SKDFloat32 p = SKD_F32_EXP10_POWERS[(SKDSint32)n + 7];
	return skd_f32_eq(y, 0.0f) ? p : skd_f32_mul(skd_f32_exp2(skd_f32_mul(SKD_F32_LOG2_10, y)), p);
}

static const SKDFloat32 SKD_F32_LN2_HI = 6.931381e-01f;
static const SKDFloat32 SKD_F32_LN2_LO = 9.058001e-06f;
static const SKDFloat32 SKD_F32_INVLN2 = 1.442695e+00f;

static const SKDFloat32 SKD_F32_EXPM1_POLY[] = {
	-3.3333212e-02f, 1.580717e-03f,
};

static SKDFloat32 skd_f32_expm1(SKDFloat32 x) {
	const SKDUint32 bits = skd_f32_bits(x);
	const SKDUint32 sign = skd_f32_sign(bits);
	const SKDUint32 hx = skd_f32_magnitude(bits);
	SKDSint32 k = 0;
	SKDFloat32 c = 0.0f;
	if (hx >= 0x4195b844u) {
		if (skd_f32_is_nan(hx)) {
			return x;
		} else if (sign) {
			return -1.0f;
		} else if (hx > 0x42b17217u) {
			return skd_f32_mul(x, skd_f32_pow2(127));
		}
	}
	if (hx > 0x3eb17218u) {
		SKDFloat32 hi = 0.0f;
		SKDFloat32 lo = 0.0f;
		if (hx < 0x3f851592u) {
			hi = sign ? skd_f32_add(x, SKD_F32_LN2_HI) : skd_f32_sub(x, SKD_F32_LN2_HI);
			lo = sign ? skd_f32_neg(SKD_F32_LN2_LO) : SKD_F32_LN2_LO;
			k = sign ? -1 : 1;
		} else {
			k = (SKDSint32)skd_f32_add(skd_f32_mul(SKD_F32_INVLN2, x), sign ? -0.5f : 0.5f);
			const SKDFloat32 t = (SKDFloat32)k;
			hi = skd_f32_sub(x, skd_f32_mul(t, SKD_F32_LN2_HI));
			lo = skd_f32_mul(t, SKD_F32_LN2_LO);
		}
		x = skd_f32_sub(hi, lo);
		c = skd_f32_sub(skd_f32_sub(hi, x), lo);
	} else if (hx < 0x33000000u) {
		return x;
	}
	const SKDFloat32 hfx = skd_f32_mul(0.5f, x);
	const SKDFloat32 hxs = skd_f32_mul(x, hfx);
	const SKDFloat32 q = skd_f32_add(SKD_F32_EXPM1_POLY[0], skd_f32_mul(hxs, SKD_F32_EXPM1_POLY[1]));
	const SKDFloat32 r1 = skd_f32_add(1.0f, skd_f32_mul(hxs, q));
	const SKDFloat32 t = skd_f32_sub(3.0f, skd_f32_mul(r1, hfx));
	const SKDFloat32 quotient = skd_f32_div(skd_f32_sub(r1, t), skd_f32_sub(6.0f, skd_f32_mul(x, t)));
	const SKDFloat32 e0 = skd_f32_mul(hxs, quotient);
	if (k == 0) {
		return skd_f32_sub(x, skd_f32_sub(skd_f32_mul(x, e0), hxs));
	}
	const SKDFloat32 e = skd_f32_sub(skd_f32_sub(skd_f32_mul(x, skd_f32_sub(e0, c)), c), hxs);
	if (k == -1) {
		return skd_f32_sub(skd_f32_mul(0.5f, skd_f32_sub(x, e)), 0.5f);
	} else if (k == 1) {
		return skd_f32_lt(x, -0.25f)
			? skd_f32_mul(-2.0f, skd_f32_sub(e, skd_f32_add(x, 0.5f)))
			: skd_f32_add(1.0f, skd_f32_mul(2.0f, skd_f32_sub(x, e)));
	}
	const SKDFloat32 twopk = skd_f32_pow2(k);
	if (k < 0 || k > 56) {
		const SKDFloat32 y = skd_f32_add(skd_f32_sub(x, e), 1.0f);
		const SKDFloat32 scaled = k == 128
			? skd_f32_mul(skd_f32_mul(y, 2.0f), skd_f32_pow2(127))
			: skd_f32_mul(y, twopk);
		return skd_f32_sub(scaled, 1.0f);
	} else if (k < 23) {
		return skd_f32_mul(skd_f32_add(skd_f32_sub(x, e), skd_f32_sub(1.0f, skd_f32_pow2(-k))), twopk);
	}
	return skd_f32_mul(skd_f32_add(skd_f32_sub(x, skd_f32_add(e, skd_f32_pow2(-k))), 1.0f), twopk);
}

static const SKDFloat32 SKD_F32_KLN2 = 1.6288959e+02f;

static SKDFloat32 skd_f32_expo2(SKDFloat32 x, SKDFloat32 sign) {
	const SKDSint32 k = 235;
	const SKDFloat32 scale = skd_f32_pow2(k / 2);
	const SKDFloat32 y = skd_f32_exp(skd_f32_sub(x, SKD_F32_KLN2));
	return skd_f32_mul(skd_f32_mul(y, skd_f32_mul(sign, scale)), scale);
}

// Logarithms --------------------------------------------------------------------------------------
// Ported from musl's logf, log2f, log10f, and log1pf.
//
// logf and log2f:
// Copyright (c) 2017-2018, Arm Limited.
// SPDX-License-Identifier: MIT
//
// log10f and log1pf, from FreeBSD /usr/src/lib/msun/src/e_log10f.c and s_log1pf.c:
//
// ====================================================
// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//
// Developed at SunPro, a Sun Microsystems, Inc. business.
// Permission to use, copy, modify, and distribute this
// software is freely granted, provided that this notice
// is preserved.
// ====================================================

static SKDBool skd_f32_log_special(SKDFloat32 x, SKDUint32* ix, SKDFloat32* made) {
	const SKDUint32 bits = skd_f32_bits(x);
	if (bits == 0x3f800000u) {
		*made = 0.0f;
	} else if (bits - 0x00800000u < 0x7f800000u - 0x00800000u) {
		*ix = bits;
		return false;
	} else if ((SKDUint32)(bits * 2) == 0) {
		*made = skd_f32_divzero(1);
	} else if (bits == 0x7f800000u) {
		*made = x;
	} else if (skd_f32_sign(bits) || bits * 2 >= 0xff000000u) {
		*made = skd_f32_invalid(x);
	} else {
		*ix = skd_f32_bits(skd_f32_mul(x, skd_f32_pow2(23))) - (23u << SKD_F32_MANTISSA);
		return false;
	}
	return true;
}

static SKDFloat64 skd_f32_log_reduce(SKDUint32 ix, const SKDFloat64 (*table)[2], SKDFloat64 scale,
                                     SKDFloat64* y0)
{
	const SKDUint32 tmp = ix - 0x3f330000u;
	const SKDUint32 i = (tmp >> (SKD_F32_MANTISSA - 4)) % 16;
	const SKDSint32 k = (SKDSint32)tmp >> SKD_F32_MANTISSA;
	const SKDFloat64 z = skd_f32_from_bits(ix - (tmp & 0xff800000u));
	*y0 = skd_f64_add(table[i][1], skd_f64_mul((SKDFloat64)k, scale));
	return skd_f64_sub(skd_f64_mul(z, table[i][0]), 1.0);
}

static const SKDFloat64 SKD_F32_LOG2_TABLE[][2] = {
	{ 1.398907162146528e+00, -4.8430022186289673e-01 },
	{ 1.3403141896637998e+00, -4.2257122959194704e-01 },
	{ 1.286432210124115e+00, -3.633754347673556e-01 },
	{ 1.2367150214269895e+00, -3.0651309567405577e-01 },
	{ 1.1906977166711752e+00, -2.5180720160537634e-01 },
	{ 1.1479821020556429e+00, -1.9910014943794563e-01 },
	{ 1.1082251448272158e+00, -1.4825100623281615e-01 },
	{ 1.0711297413057381e+00, -9.913323807318392e-02 },
	{ 1.036437278977283e+00, -5.1632812977629436e-02 },
	{ 1.0, 0.0 },
	{ 9.492859795739057e-01, 7.508531937943004e-02 },
	{ 8.951049428609004e-01, 1.5987125980713107e-01 },
	{ 8.476821620351103e-01, 2.384046664317681e-01 },
	{ 8.050314851692001e-01, 3.1288288605863257e-01 },
	{ 7.664671008843108e-01, 3.8370422656453185e-01 },
	{ 7.31428603316328e-01, 4.51211048935815e-01 },
	{ -3.6051725506874704e-01, 4.811247078767291e-01 },
};

static const SKDFloat64 SKD_F32_LOG2_POLY[] = {
	-3.6051725506874704e-01, 4.811247078767291e-01, -7.213476299867769e-01, 1.4426950186867042e+00,
};

SKDFloat32 skd_f32_log2(SKDFloat32 x) {
	SKDUint32 ix = 0;
	SKDFloat32 made = 0.0f;
	if (skd_f32_log_special(x, &ix, &made)) {
		return made;
	}
	SKDFloat64 y0 = 0.0;
	const SKDFloat64 r = skd_f32_log_reduce(ix, SKD_F32_LOG2_TABLE, 1.0, &y0);
	const SKDFloat64 r2 = skd_f64_mul(r, r);
	const SKDFloat64 y = skd_f64_add(skd_f64_mul(SKD_F32_LOG2_POLY[1], r), SKD_F32_LOG2_POLY[2]);
	const SKDFloat64 q = skd_f64_add(skd_f64_mul(SKD_F32_LOG2_POLY[0], r2), y);
	const SKDFloat64 p = skd_f64_add(skd_f64_mul(SKD_F32_LOG2_POLY[3], r), y0);
	return (SKDFloat32)skd_f64_add(skd_f64_mul(q, r2), p);
}

static const SKDFloat64 SKD_F32_LOG_TABLE[][2] = {
	{ 1.398907162146528e+00, -3.3569133332882284e-01 },
	{ 1.3403141896637998e+00, -2.929040563774074e-01 },
	{ 1.286432210124115e+00, -2.518726580937369e-01 },
	{ 1.2367150214269895e+00, -2.1245868807117255e-01 },
	{ 1.1906977166711752e+00, -1.7453945183745634e-01 },
	{ 1.1479821020556429e+00, -1.380057072319758e-01 },
	{ 1.1082251448272158e+00, -1.0275976698545139e-01 },
	{ 1.0711297413057381e+00, -6.871392447020525e-02 },
	{ 1.036437278977283e+00, -3.57891387398228e-02 },
	{ 1.0, 0.0 },
	{ 9.492859795739057e-01, 5.204517742929496e-02 },
	{ 8.951049428609004e-01, 1.1081431298787942e-01 },
	{ 8.476821620351103e-01, 1.652495223695143e-01 },
	{ 8.050314851692001e-01, 2.1687389031699977e-01 },
	{ 7.664671008843108e-01, 2.659635028121397e-01 },
	{ 7.31428603316328e-01, 3.127556664073557e-01 },
	{ -2.5089342214237154e-01, 3.33456765744066e-01 },
};

static const SKDFloat64 SKD_F32_LOG_POLY[] = {
	-2.5089342214237154e-01, 3.33456765744066e-01, -4.999997485802103e-01,
};

static const SKDFloat64 SKD_F32_LN2 = 6.931471805599453e-01;

SKDFloat32 skd_f32_log(SKDFloat32 x) {
	SKDUint32 ix = 0;
	SKDFloat32 made = 0.0f;
	if (skd_f32_log_special(x, &ix, &made)) {
		return made;
	}
	SKDFloat64 y0 = 0.0;
	const SKDFloat64 r = skd_f32_log_reduce(ix, SKD_F32_LOG_TABLE, SKD_F32_LN2, &y0);
	const SKDFloat64 r2 = skd_f64_mul(r, r);
	const SKDFloat64 y = skd_f64_add(skd_f64_mul(SKD_F32_LOG_POLY[1], r), SKD_F32_LOG_POLY[2]);
	const SKDFloat64 p = skd_f64_add(skd_f64_mul(SKD_F32_LOG_POLY[0], r2), y);
	return (SKDFloat32)skd_f64_add(skd_f64_mul(p, r2), skd_f64_add(y0, r));
}

static const SKDFloat32 SKD_F32_IVLN10_HI = 4.3432617e-01f;
static const SKDFloat32 SKD_F32_IVLN10_LO = -3.168997e-05f;
static const SKDFloat32 SKD_F32_LOG10_2_HI = 3.010292e-01f;
static const SKDFloat32 SKD_F32_LOG10_2_LO = 7.903415e-07f;

static const SKDFloat32 SKD_F32_LOG1P_POLY[] = {
	6.666666e-01f, 4.0000972e-01f, 2.8498787e-01f, 2.4279079e-01f,
};

static SKDFloat32 skd_f32_log1p_kernel(SKDFloat32 f, SKDFloat32 hfsq) {
	const SKDFloat32* const lg = SKD_F32_LOG1P_POLY;
	const SKDFloat32 s = skd_f32_div(f, skd_f32_add(2.0f, f));
	const SKDFloat32 z = skd_f32_mul(s, s);
	const SKDFloat32 w = skd_f32_mul(z, z);
	const SKDFloat32 t1 = skd_f32_mul(w, skd_f32_add(lg[1], skd_f32_mul(w, lg[3])));
	const SKDFloat32 t2 = skd_f32_mul(z, skd_f32_add(lg[0], skd_f32_mul(w, lg[2])));
	return skd_f32_mul(s, skd_f32_add(hfsq, skd_f32_add(t2, t1)));
}

SKDFloat32 skd_f32_log10(SKDFloat32 x) {
	SKDUint32 ix = skd_f32_bits(x);
	SKDSint32 k = 0;
	if (ix < 0x00800000u || skd_f32_sign(ix)) {
		if ((SKDUint32)(ix << 1) == 0) {
			return skd_f32_div(-1.0f, skd_f32_mul(x, x));
		} else if (skd_f32_sign(ix)) {
			return skd_f32_div(skd_f32_sub(x, x), 0.0f);
		}
		k -= 25;
		ix = skd_f32_bits(skd_f32_mul(x, skd_f32_pow2(25)));
	} else if (!skd_f32_is_finite(ix)) {
		return x;
	} else if (ix == 0x3f800000u) {
		return 0.0f;
	}
	ix += 0x3f800000u - 0x3f3504f3u;
	k += skd_f32_iexp(ix);
	const SKDFloat32 f = skd_f32_sub(skd_f32_from_bits(skd_f32_mantissa(ix) + 0x3f3504f3u), 1.0f);
	const SKDFloat32 hfsq = skd_f32_mul(skd_f32_mul(0.5f, f), f);
	const SKDFloat32 hi = skd_f32_from_bits(skd_f32_bits(skd_f32_sub(f, hfsq)) & 0xfffff000u);
	const SKDFloat32 tail = skd_f32_log1p_kernel(f, hfsq);
	const SKDFloat32 lo = skd_f32_add(skd_f32_sub(skd_f32_sub(f, hi), hfsq), tail);
	const SKDFloat32 dk = (SKDFloat32)k;
	const SKDFloat32 sum = skd_f32_mul(skd_f32_add(lo, hi), SKD_F32_IVLN10_LO);
	const SKDFloat32 head = skd_f32_add(skd_f32_mul(dk, SKD_F32_LOG10_2_LO), sum);
	const SKDFloat32 body = skd_f32_add(head, skd_f32_mul(lo, SKD_F32_IVLN10_HI));
	const SKDFloat32 rest = skd_f32_add(body, skd_f32_mul(hi, SKD_F32_IVLN10_HI));
	return skd_f32_add(rest, skd_f32_mul(dk, SKD_F32_LOG10_2_HI));
}

static SKDFloat32 skd_f32_log1p(SKDFloat32 x) {
	const SKDUint32 ix = skd_f32_bits(x);
	SKDSint32 k = 1;
	SKDFloat32 c = 0.0f;
	SKDFloat32 f = x;
	if (ix < 0x3ed413d0u || skd_f32_sign(ix)) {
		if (ix >= 0xbf800000u) {
			return skd_f32_div(skd_f32_eq(x, -1.0f) ? x : skd_f32_sub(x, x), 0.0f);
		} else if ((SKDUint32)(ix << 1) < (0x33800000u << 1)) {
			return x;
		} else if (ix <= 0xbe95f619u) {
			k = 0;
		}
	} else if (!skd_f32_is_finite(ix)) {
		return x;
	}
	if (k) {
		const SKDFloat32 u = skd_f32_add(1.0f, x);
		const SKDUint32 iu = skd_f32_bits(u) + (0x3f800000u - 0x3f3504f3u);
		k = skd_f32_iexp(iu);
		if (k < 25) {
			const SKDFloat32 d = k >= 2
				? skd_f32_sub(1.0f, skd_f32_sub(u, x))
				: skd_f32_sub(x, skd_f32_sub(u, 1.0f));
			c = skd_f32_div(d, u);
		}
		f = skd_f32_sub(skd_f32_from_bits(skd_f32_mantissa(iu) + 0x3f3504f3u), 1.0f);
	}
	const SKDFloat32 hfsq = skd_f32_mul(skd_f32_mul(0.5f, f), f);
	const SKDFloat32 dk = (SKDFloat32)k;
	const SKDFloat32 low = skd_f32_add(skd_f32_mul(dk, SKD_F32_LN2_LO), c);
	const SKDFloat32 head = skd_f32_add(skd_f32_log1p_kernel(f, hfsq), low);
	return skd_f32_add(skd_f32_add(skd_f32_sub(head, hfsq), f), skd_f32_mul(dk, SKD_F32_LN2_HI));
}

// Power -------------------------------------------------------------------------------------------
// Ported from musl's powf.
// Copyright (c) 2017-2018, Arm Limited.
// SPDX-License-Identifier: MIT

static const SKDFloat64 SKD_F32_POW_POLY[] = {
	2.88457581109214e-01, -3.6092606229713164e-01, 4.80898481472577e-01, -7.213474675006291e-01,
	1.4426950408774342e+00,
};

static SKDFloat64 skd_f32_pow_log2(SKDUint32 ix) {
	SKDFloat64 y0 = 0.0;
	const SKDFloat64 r = skd_f32_log_reduce(ix, SKD_F32_LOG2_TABLE, 1.0, &y0);
	const SKDFloat64 r2 = skd_f64_mul(r, r);
	const SKDFloat64 y = skd_f64_add(skd_f64_mul(SKD_F32_POW_POLY[0], r), SKD_F32_POW_POLY[1]);
	const SKDFloat64 p = skd_f64_add(skd_f64_mul(SKD_F32_POW_POLY[2], r), SKD_F32_POW_POLY[3]);
	const SKDFloat64 r4 = skd_f64_mul(r2, r2);
	const SKDFloat64 linear = skd_f64_add(skd_f64_mul(SKD_F32_POW_POLY[4], r), y0);
	const SKDFloat64 q = skd_f64_add(skd_f64_mul(p, r2), linear);
	return skd_f64_add(skd_f64_mul(y, r4), q);
}

static SKDSint32 skd_f32_pow_checkint(SKDUint32 iy) {
	const SKDSint32 e = (SKDSint32)skd_f32_uexp(iy);
	if (e < SKD_F32_BIAS) {
		return 0;
	} else if (e > SKD_F32_BIAS + SKD_F32_MANTISSA) {
		return 2;
	}
	const SKDUint32 bit = (SKDUint32)1 << (SKD_F32_BIAS + SKD_F32_MANTISSA - e);
	if (iy & (bit - 1)) {
		return 0;
	}
	return iy & bit ? 1 : 2;
}

static SKDBool skd_f32_pow_zeroinfnan(SKDUint32 ix) {
	return (SKDUint32)(2 * ix - 1) >= 2u * 0x7f800000u - 1;
}

static const SKDFloat64 SKD_F32_POW_OVERFLOW = 1.2799999995700433e+02;

SKDFloat32 skd_f32_pow(SKDFloat32 x, SKDFloat32 y) {
	const SKDUint32 iy = skd_f32_bits(y);
	SKDUint32 ix = skd_f32_bits(x);
	SKDUint32 bias = 0;
	if (ix - 0x00800000u >= 0x7f800000u - 0x00800000u || skd_f32_pow_zeroinfnan(iy)) {
		if (skd_f32_pow_zeroinfnan(iy)) {
			if ((SKDUint32)(2 * iy) == 0 || ix == 0x3f800000u) {
				return 1.0f;
			} else if ((SKDUint32)(2 * ix) > 2u * 0x7f800000u || (SKDUint32)(2 * iy) > 2u * 0x7f800000u) {
				return skd_f32_add(x, y);
			} else if ((SKDUint32)(2 * ix) == 2u * 0x3f800000u) {
				return 1.0f;
			} else if (((SKDUint32)(2 * ix) < 2u * 0x3f800000u) == !skd_f32_sign(iy)) {
				return 0.0f;
			}
			return skd_f32_mul(y, y);
		} else if (skd_f32_pow_zeroinfnan(ix)) {
			const SKDFloat32 x2 = skd_f32_mul(x, x);
			const SKDFloat32 signed_x2 = skd_f32_sign(ix) && skd_f32_pow_checkint(iy) == 1
				? skd_f32_neg(x2)
				: x2;
			return skd_f32_sign(iy) ? skd_f32_div(1.0f, signed_x2) : signed_x2;
		} else if (skd_f32_sign(ix)) {
			const SKDSint32 yint = skd_f32_pow_checkint(iy);
			if (yint == 0) {
				return skd_f32_invalid(x);
			}
			bias = yint == 1 ? 1u << (5 + 11) : 0;
			ix = skd_f32_magnitude(ix);
		}
		if (ix < 0x00800000u) {
			ix = skd_f32_magnitude(skd_f32_bits(skd_f32_mul(x, skd_f32_pow2(23))));
			ix -= 23u << SKD_F32_MANTISSA;
		}
	}
	const SKDFloat64 ylogx = skd_f64_mul(y, skd_f32_pow_log2(ix));
	if ((skd_f64_bits(ylogx) >> 47 & 0xffff) >= skd_f64_bits(126.0) >> 47) {
		if (skd_f64_gt(ylogx, SKD_F32_POW_OVERFLOW)) {
			return skd_f32_overflow(bias);
		} else if (skd_f64_lte(ylogx, -150.0)) {
			return skd_f32_underflow(bias);
		}
	}
	return skd_f32_exp2_core(ylogx, SKD_F32_EXP2_SHIFT, SKD_F32_EXP2_POLY, bias);
}

// Hyperbolic functions ----------------------------------------------------------------------------
// Ported from musl's sinhf, coshf, tanhf, asinhf, acoshf, and atanhf, Copyright © 2005-2020
// Rich Felker, et al., MIT license.

SKDFloat32 skd_f32_sinh(SKDFloat32 x) {
	const SKDUint32 bits = skd_f32_bits(x);
	const SKDUint32 w = skd_f32_magnitude(bits);
	const SKDFloat32 h = skd_f32_sign(bits) ? -0.5f : 0.5f;
	const SKDFloat32 a = skd_f32_from_bits(w);
	if (w >= 0x42b17217u) {
		return skd_f32_expo2(a, skd_f32_mul(2.0f, h));
	} else if (w < 0x3f800000u - (12u << SKD_F32_MANTISSA)) {
		return x;
	}
	const SKDFloat32 t = skd_f32_expm1(a);
	const SKDFloat32 t1 = skd_f32_add(t, 1.0f);
	if (w < 0x3f800000u) {
		return skd_f32_mul(h, skd_f32_sub(skd_f32_mul(2.0f, t), skd_f32_div(skd_f32_mul(t, t), t1)));
	}
	return skd_f32_mul(h, skd_f32_add(t, skd_f32_div(t, t1)));
}

SKDFloat32 skd_f32_cosh(SKDFloat32 x) {
	const SKDUint32 w = skd_f32_magnitude(skd_f32_bits(x));
	const SKDFloat32 a = skd_f32_from_bits(w);
	if (w < 0x3f317217u) {
		if (w < 0x3f800000u - (12u << SKD_F32_MANTISSA)) {
			return 1.0f;
		}
		const SKDFloat32 t = skd_f32_expm1(a);
		const SKDFloat32 denominator = skd_f32_mul(2.0f, skd_f32_add(1.0f, t));
		return skd_f32_add(1.0f, skd_f32_div(skd_f32_mul(t, t), denominator));
	} else if (w < 0x42b17217u) {
		const SKDFloat32 t = skd_f32_exp(a);
		return skd_f32_mul(0.5f, skd_f32_add(t, skd_f32_div(1.0f, t)));
	}
	return skd_f32_expo2(a, 1.0f);
}

SKDFloat32 skd_f32_tanh(SKDFloat32 x) {
	const SKDUint32 bits = skd_f32_bits(x);
	const SKDUint32 w = skd_f32_magnitude(bits);
	const SKDFloat32 a = skd_f32_from_bits(w);
	SKDFloat32 t = a;
	if (w > 0x41200000u) {
		t = skd_f32_add(1.0f, skd_f32_div(0.0f, a));
	} else if (w > 0x3f0c9f54u) {
		const SKDFloat32 e = skd_f32_expm1(skd_f32_mul(2.0f, a));
		t = skd_f32_sub(1.0f, skd_f32_div(2.0f, skd_f32_add(e, 2.0f)));
	} else if (w > 0x3e82c578u) {
		const SKDFloat32 e = skd_f32_expm1(skd_f32_mul(2.0f, a));
		t = skd_f32_div(e, skd_f32_add(e, 2.0f));
	} else if (w >= 0x00800000u) {
		const SKDFloat32 e = skd_f32_expm1(skd_f32_mul(-2.0f, a));
		t = skd_f32_div(skd_f32_neg(e), skd_f32_add(e, 2.0f));
	}
	return skd_f32_sign(bits) ? skd_f32_neg(t) : t;
}

SKDFloat32 skd_f32_asinh(SKDFloat32 x) {
	const SKDUint32 bits = skd_f32_bits(x);
	const SKDUint32 i = skd_f32_magnitude(bits);
	const SKDFloat32 a = skd_f32_from_bits(i);
	const SKDFloat32 aa = skd_f32_mul(a, a);
	const SKDFloat32 root = skd_f32_sqrt(skd_f32_add(aa, 1.0f));
	SKDFloat32 y = a;
	if (i >= 0x3f800000u + (12u << SKD_F32_MANTISSA)) {
		y = skd_f32_add(skd_f32_log(a), SKD_F32_LN2);
	} else if (i >= 0x3f800000u + (1u << SKD_F32_MANTISSA)) {
		y = skd_f32_log(skd_f32_add(skd_f32_mul(2.0f, a), skd_f32_div(1.0f, skd_f32_add(root, a))));
	} else if (i >= 0x3f800000u - (12u << SKD_F32_MANTISSA)) {
		y = skd_f32_log1p(skd_f32_add(a, skd_f32_div(aa, skd_f32_add(root, 1.0f))));
	}
	return skd_f32_sign(bits) ? skd_f32_neg(y) : y;
}

SKDFloat32 skd_f32_acosh(SKDFloat32 x) {
	const SKDUint32 bits = skd_f32_bits(x);
	if (bits < 0x3f800000u + (1u << SKD_F32_MANTISSA)) {
		const SKDFloat32 d = skd_f32_sub(x, 1.0f);
		const SKDFloat32 root = skd_f32_sqrt(skd_f32_add(skd_f32_mul(d, d), skd_f32_mul(2.0f, d)));
		return skd_f32_log1p(skd_f32_add(d, root));
	} else if (bits < 0x3f800000u + (12u << SKD_F32_MANTISSA)) {
		const SKDFloat32 root = skd_f32_sqrt(skd_f32_sub(skd_f32_mul(x, x), 1.0f));
		return skd_f32_log(skd_f32_sub(skd_f32_mul(2.0f, x), skd_f32_div(1.0f, skd_f32_add(x, root))));
	} else if (skd_f32_sign(bits)) {
		return skd_f32_invalid(x);
	}
	return skd_f32_add(skd_f32_log(x), SKD_F32_LN2);
}

SKDFloat32 skd_f32_atanh(SKDFloat32 x) {
	const SKDUint32 bits = skd_f32_bits(x);
	const SKDUint32 u = skd_f32_magnitude(bits);
	const SKDFloat32 a = skd_f32_from_bits(u);
	SKDFloat32 y = a;
	if (u >= 0x3f800000u - (1u << SKD_F32_MANTISSA)) {
		y = skd_f32_mul(0.5f, skd_f32_log1p(skd_f32_mul(2.0f, skd_f32_div(a, skd_f32_sub(1.0f, a)))));
	} else if (u >= 0x3f800000u - (32u << SKD_F32_MANTISSA)) {
		const SKDFloat32 twice = skd_f32_mul(2.0f, a);
		const SKDFloat32 ratio = skd_f32_div(skd_f32_mul(twice, a), skd_f32_sub(1.0f, a));
		y = skd_f32_mul(0.5f, skd_f32_log1p(skd_f32_add(twice, ratio)));
	}
	return skd_f32_sign(bits) ? skd_f32_neg(y) : y;
}
