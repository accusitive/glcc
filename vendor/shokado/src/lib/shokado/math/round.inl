// Ported from musl, Copyright © 2005-2020 Rich Felker, et al., MIT license.

T N(round)(T x) {
	const U bits = N(bits)(x);
	const SKDSint32 e = (SKDSint32)N(uexp)(bits);
	const SKDBool negative = N(sign)(bits) != 0;
	const T toint = N(pow2)(C(MANTISSA));
	const T one = N(pow2)(0);
	const T half = N(pow2)(-1);
	const T ax = N(abs)(x);
	if (e >= C(BIAS) + C(MANTISSA)) {
		return x;
	} else if (e < C(BIAS) - 1) {
		return N(mul)(N(from_bits)(0), x);
	}
	const T y = N(sub)(N(sub)(N(add)(ax, toint), toint), ax);
	const T sum = N(add)(y, ax);
	const T whole = N(gt)(y, half)
		? N(sub)(sum, one)
		: (N(lte)(y, N(neg)(half)) ? N(add)(sum, one) : sum);
	return negative ? N(neg)(whole) : whole;
}
