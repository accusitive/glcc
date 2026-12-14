// Ported from musl, Copyright © 2005-2020 Rich Felker, et al., MIT license.

static U N(normalize)(U bits, SKDSint32* e) {
	if (!*e) {
		*e = -SKD_MATH_CLZ((U)(bits << (SKD_MATH_BITS - C(MANTISSA))));
		return (U)(bits << (1 - *e));
	}
	return (U)(N(mantissa)(bits) | (U)1 << C(MANTISSA));
}

T N(fmod)(T x, T y) {
	const U xb = N(bits)(x);
	const U yb = N(bits)(y);
	const U xm = (U)(xb << 1);
	const U ym = (U)(yb << 1);
	const U sign = (U)(xb & (U)1 << C(SIGN));
	SKDSint32 ex = (SKDSint32)N(uexp)(xb);
	SKDSint32 ey = (SKDSint32)N(uexp)(yb);
	if (ym == 0 || N(is_nan)(yb) || ex == C(UEXP_MAX)) {
		const T xy = N(mul)(x, y);
		return N(div)(xy, xy);
	}
	const T zero = N(mul)(N(from_bits)(0), x);
	if (xm <= ym) {
		return xm == ym ? zero : x;
	}
	U mx = N(normalize)(xb, &ex);
	const U my = N(normalize)(yb, &ey);
	for (;; ex--) {
		const U rest = (U)(mx - my);
		if (rest >> (SKD_MATH_BITS - 1) == 0) {
			if (rest == 0) {
				return zero;
			}
			mx = rest;
		}
		if (ex == ey) {
			break;
		}
		mx = (U)(mx << 1);
	}
	const SKDSint32 shift = SKD_MATH_CLZ(mx) - (SKD_MATH_BITS - 1 - C(MANTISSA));
	mx = (U)(mx << shift);
	ex -= shift;
	const U made = ex > 0 ? N(pack)(0, (SKDUint32)ex, N(mantissa)(mx)) : (U)(mx >> (1 - ex));
	return N(from_bits)((U)(made | sign));
}
