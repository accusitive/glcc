// Ported from musl, Copyright © 2005-2020 Rich Felker, et al., MIT license.

T N(modf)(T x, T* whole) {
	const U bits = N(bits)(x);
	const SKDSint32 e = N(iexp)(bits);
	const T sign = N(from_bits)(N(pack)(N(sign)(bits), 0, 0));
	if (e >= C(MANTISSA)) {
		*whole = x;
		return N(is_nan)(bits) ? x : sign;
	} else if (e < 0) {
		*whole = sign;
		return x;
	}
	const U mask = (U)(N(mantissa)((U)~(U)0) >> e);
	if ((bits & mask) == 0) {
		*whole = x;
		return sign;
	}
	*whole = N(from_bits)((U)(bits & ~mask));
	return N(sub)(x, *whole);
}
