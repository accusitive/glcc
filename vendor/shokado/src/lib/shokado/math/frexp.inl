// Ported from musl, Copyright © 2005-2020 Rich Felker, et al., MIT license.

T N(frexp)(T x, SKDSint32* exponent) {
	const U bits = N(bits)(x);
	const SKDSint32 e = (SKDSint32)N(uexp)(bits);
	const U exponents = N(pack)(0, C(UEXP_MAX), 0);
	const U half = N(pack)(0, C(BIAS) - 1, 0);
	if (!e) {
		if (N(neq)(x, N(from_bits)(0))) {
			const T lifted = N(mul)(x, N(pow2)(SKD_MATH_LIFT));
			const T y = N(frexp)(lifted, exponent);
			*exponent -= SKD_MATH_LIFT;
			return y;
		}
		*exponent = 0;
		return x;
	} else if (e == C(UEXP_MAX)) {
		return x;
	}
	*exponent = e - (C(BIAS) - 1);
	return N(from_bits)((U)((bits & ~exponents) | half));
}
