// Ported from musl, Copyright © 2005-2020 Rich Felker, et al., MIT license.

static T N(round_toward)(T x, SKDUint32 toward) {
	const U bits = N(bits)(x);
	const SKDUint32 sign = N(sign)(bits);
	const SKDSint32 e = N(iexp)(bits);
	if (e >= C(MANTISSA)) {
		return x;
	} else if (e >= 0) {
		const U m = (U)(N(mantissa)((U)~(U)0) >> e);
		const U raised = sign == toward ? (U)(bits + m) : bits;
		return (bits & m) == 0 ? x : N(from_bits)((U)(raised & ~m));
	} else if (sign != toward) {
		return N(from_bits)(N(pack)(sign, 0, 0));
	}
	return (U)(bits << 1) ? N(from_bits)(N(pack)(toward, C(BIAS), 0)) : x;
}

T N(floor)(T x) {
	return N(round_toward)(x, 1);
}

T N(ceil)(T x) {
	return N(round_toward)(x, 0);
}
