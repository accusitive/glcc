// Ported from musl, Copyright © 2005-2020 Rich Felker, et al., MIT license.

T N(trunc)(T x) {
	const U bits = N(bits)(x);
	const SKDSint32 e = N(iexp)(bits) + SKD_MATH_BITS - C(MANTISSA);
	if (e >= SKD_MATH_BITS) {
		return x;
	}
	const SKDSint32 shift = e < SKD_MATH_BITS - C(MANTISSA) ? 1 : e;
	const U mask = (U)((U)~(U)0 >> shift);
	return (bits & mask) == 0 ? x : N(from_bits)((U)(bits & ~mask));
}
