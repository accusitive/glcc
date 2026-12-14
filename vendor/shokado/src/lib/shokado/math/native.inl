SKD_INLINE T N(add)(T a, T b) {
	return skd_fp_barrier(a + b);
}

SKD_INLINE T N(sub)(T a, T b) {
	return skd_fp_barrier(a - b);
}

SKD_INLINE T N(mul)(T a, T b) {
	return skd_fp_barrier(a * b);
}

SKD_INLINE T N(div)(T a, T b) {
	return skd_fp_barrier(a / b);
}

SKD_INLINE T N(neg)(T a) {
	return -a;
}

SKD_INLINE SKDBool N(lt)(T a, T b) {
	return a < b;
}

SKD_INLINE SKDBool N(gt)(T a, T b) {
	return a > b;
}

SKD_INLINE SKDBool N(eq)(T a, T b) {
	return a == b;
}

SKD_INLINE SKDBool N(neq)(T a, T b) {
	return a != b;
}

SKD_INLINE SKDBool N(gte)(T a, T b) {
	return a >= b;
}

SKD_INLINE SKDBool N(lte)(T a, T b) {
	return a <= b;
}

#undef N
#undef C
#undef T
#undef U
#undef W
