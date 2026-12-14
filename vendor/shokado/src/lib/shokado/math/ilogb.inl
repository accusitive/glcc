// Ported from musl, Copyright © 2005-2020 Rich Felker, et al., MIT license.

SKDSint32 N(ilogb)(T x) {
	const U bits = N(bits)(x);
	const U i = (U)(bits << (SKD_MATH_BITS - C(MANTISSA)));
	const SKDSint32 e = (SKDSint32)N(uexp)(bits);
	if (!e) {
		return i == 0 ? SKD_ILOGB_NONE : -C(BIAS) - SKD_MATH_CLZ(i);
	} else if (e == C(UEXP_MAX)) {
		return i ? SKD_ILOGB_NONE : SKD_ILOGB_INF;
	}
	return e - C(BIAS);
}
