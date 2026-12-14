SKD_INLINE U N(bits)(T value) {
	W pun;
	pun.f = value;
	return pun.u;
}

SKD_INLINE T N(from_bits)(U bits) {
	W pun;
	pun.u = bits;
	return pun.f;
}

SKD_INLINE SKDUint32 N(sign)(U bits) {
	return (SKDUint32)(bits >> C(SIGN));
}

SKD_INLINE SKDUint32 N(uexp)(U bits) {
	return (SKDUint32)(bits >> C(MANTISSA) & C(UEXP_MAX));
}

SKD_INLINE SKDSint32 N(iexp)(U bits) {
	return (SKDSint32)N(uexp)(bits) - C(BIAS);
}

SKD_INLINE U N(mantissa)(U bits) {
	return (U)(bits & (((U)1 << C(MANTISSA)) - 1));
}

SKD_INLINE U N(pack)(SKDUint32 sign, SKDUint32 uexp, U mantissa) {
	const U top = (U)((U)sign << C(SIGN));
	return (U)(top | (U)uexp << C(MANTISSA) | mantissa);
}

SKD_INLINE T N(pow2)(SKDSint32 exponent) {
	return N(from_bits)(N(pack)(0, (SKDUint32)(exponent + C(BIAS)), 0));
}

SKD_INLINE T N(nan)(void) {
	const U quiet = (U)((U)1 << (C(MANTISSA) - 1));
	return N(from_bits)(N(pack)(0, C(UEXP_MAX), quiet));
}

SKD_INLINE SKDBool N(is_nan)(U bits) {
	return N(uexp)(bits) == C(UEXP_MAX) && N(mantissa)(bits) != 0;
}

SKD_INLINE SKDBool N(is_finite)(U bits) {
	return N(uexp)(bits) != C(UEXP_MAX);
}

SKD_INLINE U N(magnitude)(U bits) {
	return (U)(bits & ~((U)1 << C(SIGN)));
}

SKD_INLINE T N(abs)(T x) {
	return N(from_bits)(N(magnitude)(N(bits)(x)));
}

T N(trunc)(T x);
T N(floor)(T x);
T N(ceil)(T x);
T N(round)(T x);
T N(rint)(T x);
T N(frexp)(T x, SKDSint32* exponent);
T N(fmod)(T x, T y);
T N(scalbn)(T x, SKDSint32 n);
SKDSint32 N(ilogb)(T x);
T N(significand)(T x);
T N(modf)(T x, T* whole);

#undef N
#undef C
#undef T
#undef U
#undef W
