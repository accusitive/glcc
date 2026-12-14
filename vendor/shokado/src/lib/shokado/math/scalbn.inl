// Ported from musl, Copyright © 2005-2020 Rich Felker, et al., MIT license.

T N(scalbn)(T x, SKDSint32 n) {
	const SKDSint32 down = C(IEXP_MIN) + C(MANTISSA) + 1;
	T y = x;
	if (n > C(IEXP_MAX)) {
		y = N(mul)(y, N(pow2)(C(IEXP_MAX)));
		n -= C(IEXP_MAX);
		if (n > C(IEXP_MAX)) {
			y = N(mul)(y, N(pow2)(C(IEXP_MAX)));
			n = SKD_MIN(n - C(IEXP_MAX), C(IEXP_MAX));
		}
	} else if (n < C(IEXP_MIN)) {
		y = N(mul)(y, N(pow2)(down));
		n -= down;
		if (n < C(IEXP_MIN)) {
			y = N(mul)(y, N(pow2)(down));
			n = SKD_MAX(n - down, C(IEXP_MIN));
		}
	}
	return N(mul)(y, N(pow2)(n));
}
