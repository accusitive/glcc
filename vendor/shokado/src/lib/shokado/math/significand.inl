// Ported from musl, Copyright © 2005-2020 Rich Felker, et al., MIT license.

T N(significand)(T x) {
	return N(scalbn)(x, -N(ilogb)(x));
}
