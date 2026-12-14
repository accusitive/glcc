// Ported from musl, Copyright © 2005-2020 Rich Felker, et al., MIT license.

T N(rint)(T x) {
	const U bits = N(bits)(x);
	const SKDSint32 e = (SKDSint32)N(uexp)(bits);
	const SKDBool negative = N(sign)(bits) != 0;
	const T toint = N(pow2)(C(MANTISSA));
	const T zero = N(from_bits)(0);
	if (e >= C(BIAS) + C(MANTISSA)) {
		return x;
	}
	const T y = negative ? N(add)(N(sub)(x, toint), toint) : N(sub)(N(add)(x, toint), toint);
	if (N(eq)(y, zero)) {
		return negative ? N(neg)(zero) : zero;
	}
	return y;
}
