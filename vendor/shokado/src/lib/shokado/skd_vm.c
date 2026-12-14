#include "skd_vm.h"
#include "skd_math.h"

static SKDVMFaults skd_vm_alu_unspecified(SKDBool unspecified) {
	return unspecified ? SKD_VM_FAULT(UNSPECIFIED) : 0;
}

static SKDBool skd_vm_alu_sdefined(SKDSint64 a, SKDSint64 b, SKDUint32 bits, SKDVMFaults* faults) {
	const SKDBool overflow = b == -1 && a == (SKDSint64)(~0ull << (bits - 1));
	*faults |= (b == 0 ? SKD_VM_FAULT(DIVZERO) : 0) | (overflow ? SKD_VM_FAULT(OVERFLOW) : 0);
	return b != 0 && !overflow;
}

static SKDBool skd_vm_alu_udefined(SKDUint64 b, SKDVMFaults* faults) {
	*faults |= b == 0 ? SKD_VM_FAULT(DIVZERO) : 0;
	return b != 0;
}

static SKDUint64 skd_vm_alu_shift_amount(SKDUint64 amount, SKDUint32 bits, SKDVMFaults* faults) {
	*faults |= amount >= bits ? SKD_VM_FAULT(SHIFT) : 0;
	return amount & (bits - 1);
}

static SKDUint64 skd_vm_alu_uclamp(SKDUint64 x, SKDUint64 low, SKDUint64 high, SKDVMFaults* faults)
{
	const SKDUint64 raised = x < low ? low : x;
	*faults |= low > high ? SKD_VM_FAULT(CLAMP) : 0;
	return raised > high ? high : raised;
}

static SKDSint64 skd_vm_alu_iclamp(SKDSint64 x, SKDSint64 low, SKDSint64 high, SKDVMFaults* faults)
{
	const SKDSint64 raised = x < low ? low : x;
	*faults |= low > high ? SKD_VM_FAULT(CLAMP) : 0;
	return raised > high ? high : raised;
}

static SKDSint64 skd_vm_alu_ashr(SKDSint64 x, SKDUint64 amount) {
	return x < 0 ? (SKDSint64)~(~(SKDUint64)x >> amount) : (SKDSint64)((SKDUint64)x >> amount);
}

static SKDUint64 skd_vm_alu_msb(SKDUint64 bits) {
	return bits == 0 ? ~0ull : 63 - skd_clz(bits);
}

static SKDUint64 skd_vm_alu_mask(SKDUint64 width) {
	return width == 64 ? ~0ull : (1ull << width) - 1;
}

static SKDUint64 skd_vm_alu_bitfield(SKDUint64* offset, SKDUint64 width, SKDUint32 bits,
                                     SKDVMFaults* faults)
{
	const SKDUint64 at = SKD_MIN(*offset, bits);
	const SKDUint64 count = SKD_MIN(width, bits - at);
	*faults |= at != *offset || count != width ? SKD_VM_FAULT(BITFIELD) : 0;
	*offset = at;
	return count;
}

static SKDUint64 skd_vm_alu_insert(SKDUint64 base, SKDUint64 insert, SKDUint64 offset,
                                   SKDUint64 width, SKDUint32 bits, SKDVMFaults* faults)
{
	const SKDUint64 count = skd_vm_alu_bitfield(&offset, width, bits, faults);
	const SKDUint64 mask = skd_vm_alu_mask(count);
	return count == 0 ? base : (base & ~(mask << offset)) | (insert & mask) << offset;
}

static SKDUint64 skd_vm_alu_extract(SKDUint64 base, SKDUint64 offset, SKDUint64 width,
                                    SKDUint32 bits, SKDBool sign, SKDVMFaults* faults)
{
	const SKDUint64 count = skd_vm_alu_bitfield(&offset, width, bits, faults);
	const SKDUint64 top = sign && count != 0 ? 1ull << (count - 1) : 0;
	return count == 0 ? 0 : ((base >> offset & skd_vm_alu_mask(count)) ^ top) - top;
}

static SKDFloat32 skd_vm_alu_narrow(SKDUint32 bits, SKDFloat32 x) {
	return bits == 16 ? skd_f32_from_f16(skd_f16_from_f32(x)) : x;
}

static SKDFloat32 skd_vm_alu_abs(SKDFloat32 x, SKDVMFaults* faults) {
	const SKDUint32 bits = skd_f32_bits(x);
	*faults |= skd_vm_alu_unspecified(skd_f32_is_nan(bits));
	return skd_f32_from_bits(skd_f32_magnitude(bits));
}

static SKDFloat32 skd_vm_alu_derivative(SKDUint32 fast, SKDFloat32 x, SKDVMFaults* faults) {
	const SKDUint32 bits = skd_f32_bits(x);
	if (skd_f32_is_nan(bits)) {
		*faults |= SKD_VM_FAULT(UNSPECIFIED);
		return x;
	} else if (skd_f32_is_finite(bits) || (fast & SKD_IR_FAST_NOINFS) != 0) {
		return 0.0f;
	}
	*faults |= SKD_VM_FAULT(UNSPECIFIED);
	return skd_f32_nan();
}

SKD_NOINLINE static SKDFloat32 skd_vm_alu_minmax(SKDUint32 fast, SKDBool least, SKDFloat32 a,
                                                 SKDFloat32 b, SKDVMFaults* faults)
{
	const SKDUint32 x = skd_f32_bits(a);
	const SKDUint32 y = skd_f32_bits(b);
	const SKDBool loose = (fast & SKD_IR_FAST_NOSIGNEDZERO) != 0;
	if (skd_f32_is_nan(x)) {
		*faults |= skd_vm_alu_unspecified(skd_f32_is_nan(y));
		return b;
	} else if (skd_f32_is_nan(y)) {
		return a;
	} else if (a == b && x != y) {
		*faults |= skd_vm_alu_unspecified(!loose);
		return loose || (skd_f32_sign(x) != 0) == least ? a : b;
	}
	return (a < b) == least ? a : b;
}

SKD_NOINLINE static SKDFloat32 skd_vm_alu_clamp(SKDUint32 fast, SKDFloat32 x, SKDFloat32 low,
                                                SKDFloat32 high, SKDVMFaults* faults)
{
	const SKDFloat32 bound = skd_vm_alu_minmax(fast, true, low, high, faults);
	const SKDFloat32 raised = skd_vm_alu_minmax(fast, false, x, low, faults);
	*faults |= low > high ? SKD_VM_FAULT(CLAMP) : 0;
	*faults |= skd_vm_alu_unspecified(skd_f32_bits(bound) != skd_f32_bits(low));
	return skd_vm_alu_minmax(fast, true, raised, high, faults);
}

SKD_NOINLINE static SKDFloat32 skd_vm_alu_frem(SKDUint32 fast, SKDFloat32 a, SKDFloat32 b,
                                               SKDVMFaults* faults)
{
	const SKDBool invalid = b == 0.0f || !skd_f32_is_finite(skd_f32_bits(a));
	if (invalid && (fast & SKD_IR_FAST_NONANS)) {
		return 0.0f;
	} else if (invalid || skd_f32_is_nan(skd_f32_bits(b))) {
		*faults |= SKD_VM_FAULT(UNSPECIFIED);
		return skd_f32_nan();
	} else if (!skd_f32_is_finite(skd_f32_bits(b))) {
		*faults |= SKD_VM_FAULT(UNSPECIFIED);
		return a;
	}
	return skd_f32_fmod(a, b);
}

SKD_NOINLINE static SKDFloat32 skd_vm_alu_sign(SKDUint32 fast, SKDFloat32 x, SKDVMFaults* faults) {
	const SKDUint32 bits = skd_f32_bits(x);
	const SKDBool loose = (fast & SKD_IR_FAST_NOSIGNEDZERO) != 0;
	if (skd_f32_is_nan(bits) || (x == 0.0f && skd_f32_sign(bits) && !loose)) {
		*faults |= SKD_VM_FAULT(UNSPECIFIED);
		return x;
	}
	return x > 0.0f
		? 1.0f
		: (x < 0.0f ? -1.0f : 0.0f);
}

SKD_NOINLINE static SKDFloat32 skd_vm_alu_round(SKDIROpcode opcode, SKDFloat32 x,
                                                SKDVMFaults* faults)
{
	const SKDUint32 bits = skd_f32_bits(x);
	*faults |= skd_vm_alu_unspecified(skd_f32_is_nan(bits));
	if (skd_f32_is_nan(bits) || opcode == SKD_IR_FCANONICALIZE) {
		return x;
	} else if (opcode == SKD_IR_FFLOOR) {
		return skd_f32_floor(x);
	} else if (opcode == SKD_IR_FCEIL) {
		return skd_f32_ceil(x);
	} else if (opcode == SKD_IR_FROUND) {
		return skd_f32_rint(x);
	} else if (opcode == SKD_IR_FTRUNC) {
		return skd_f32_trunc(x);
	}
	*faults |= skd_vm_alu_unspecified(x < 0.0f && x > -1.0f);
	return skd_f32_sub(x, skd_f32_floor(x));
}

static SKDFloat32 skd_vm_alu_quiet(SKDFloat32 result, SKDBool nans) {
	return skd_f32_is_nan(skd_f32_bits(result)) && !nans ? skd_f32_nan() : result;
}

static SKDFloat32 skd_vm_alu_sqrt(SKDUint32 fast, SKDFloat32 x, SKDVMFaults* faults) {
	const SKDBool loose = (fast & SKD_IR_FAST_NONANS) != 0;
	const SKDBool nan = skd_f32_is_nan(skd_f32_bits(x));
	*faults |= skd_vm_alu_unspecified(nan || (x < 0.0f && !loose));
	return skd_vm_alu_quiet(skd_f32_sqrt(x < 0.0f && loose ? 0.0f : x), nan);
}

SKD_NOINLINE static SKDFloat32 skd_vm_alu_ldexp(SKDFloat32 x, SKDSint32 exponent, SKDUint32 bits,
                                                SKDVMFaults* faults)
{
	if (skd_f32_is_nan(skd_f32_bits(x))) {
		*faults |= SKD_VM_FAULT(UNSPECIFIED);
		return x;
	}
	const SKDFloat32 scaled = skd_vm_alu_narrow(bits, skd_f32_scalbn(x, exponent));
	const SKDBool finite = skd_f32_is_finite(skd_f32_bits(scaled));
	const SKDBool exact = scaled == 0.0f
		? x == 0.0f
		: finite && skd_f32_scalbn(scaled, -exponent) == x;
	*faults |= skd_vm_alu_unspecified(!exact);
	return scaled;
}

SKD_NOINLINE static SKDUint64 skd_vm_alu_fptoint(SKDFloat32 x, SKDUint32 bits, SKDBool sign,
                                                 SKDVMFaults* faults)
{
	const SKDFloat32 high = skd_f32_pow2((SKDSint32)bits - sign);
	const SKDFloat32 low = sign ? -high : 0.0f;
	if ((x > low - 1.0f || x == low) && x < high) {
		return sign ? (SKDUint64)(SKDSint64)x : (SKDUint64)SKD_MAX(x, 0.0f);
	}
	*faults |= SKD_VM_FAULT(CONVERSION);
	if (skd_f32_is_nan(skd_f32_bits(x))) {
		return 0;
	}
	const SKDUint64 most = skd_vm_alu_mask(bits) >> sign;
	return x > 0.0f
		? most
		: (sign ? ~most : 0);
}

static SKDFloat32 skd_vm_alu_rsqrt(SKDUint32 fast, SKDFloat32 x, SKDVMFaults* faults) {
	const SKDBool loose = (fast & SKD_IR_FAST_NONANS) != 0;
	const SKDFloat32 result = skd_f32_rsqrt(x < 0.0f && loose ? 0.0f : x);
	*faults |= SKD_VM_FAULT(UNSPECIFIED);
	return skd_vm_alu_quiet(result, skd_f32_is_nan(skd_f32_bits(x)));
}

static SKDFloat32 skd_vm_alu_fma(SKDUint32 bits, SKDFloat32 a, SKDFloat32 b, SKDFloat32 c) {
	if (bits != 16) {
		return skd_f32_fma(a, b, c);
	}
	const SKDFloat16 x = skd_f16_from_bits(skd_f16_from_f32(a));
	const SKDFloat16 y = skd_f16_from_bits(skd_f16_from_f32(b));
	const SKDFloat16 z = skd_f16_from_bits(skd_f16_from_f32(c));
	return skd_f32_from_f16(skd_f16_bits(skd_f16_fma(x, y, z)));
}

static SKDFloat32 skd_vm_alu_math(SKDFloat32 (*math)(SKDFloat32), SKDFloat32 x, SKDBool defined,
                                  SKDVMFaults* faults)
{
	const SKDFloat32 result = math(x);
	*faults |= skd_vm_alu_unspecified(!defined || skd_f32_is_nan(skd_f32_bits(result)));
	return skd_vm_alu_quiet(result, skd_f32_is_nan(skd_f32_bits(x)));
}

static SKDFloat32 skd_vm_alu_math2(SKDFloat32 (*math)(SKDFloat32, SKDFloat32), SKDFloat32 x,
                                   SKDFloat32 y, SKDBool defined, SKDVMFaults* faults)
{
	const SKDFloat32 result = math(x, y);
	const SKDBool nans = skd_f32_is_nan(skd_f32_bits(x)) || skd_f32_is_nan(skd_f32_bits(y));
	*faults |= skd_vm_alu_unspecified(!defined || skd_f32_is_nan(skd_f32_bits(result)));
	return skd_vm_alu_quiet(result, nans);
}

static SKDUint64 skd_vm_alu_rotate(SKDUint64 x, SKDUint64 n, SKDUint32 bits) {
	return x << (n & (bits - 1)) | x >> ((0u - n) & (bits - 1));
}

static SKDUint64 skd_vm_alu_isat(SKDUint64 a, SKDUint64 b, SKDUint32 bits, SKDBool sub) {
	const SKDUint64 top = 1ull << (bits - 1);
	const SKDUint64 s = (sub ? a - b : a + b) & skd_vm_alu_mask(bits);
	const SKDUint64 overflow = (sub ? (a ^ b) & (a ^ s) : (a ^ s) & (b ^ s)) & top;
	return !overflow
		? s
		: ((a & top) ? top : top - 1);
}

static SKDUint64 skd_vm_alu_usat(SKDUint64 a, SKDUint64 b, SKDUint32 bits, SKDBool sub) {
	if (sub) {
		return a < b ? 0 : a - b;
	}
	const SKDUint64 mask = skd_vm_alu_mask(bits);
	const SKDUint64 sum = (a + b) & mask;
	return sum < a ? mask : sum;
}

SKD_NOINLINE static SKDUint64 skd_vm_alu_mulhi64(SKDUint64 a, SKDUint64 b, SKDBool sign) {
	const SKDUint64 top = 1ull << 63;
	const SKDUint64 low = 0xffffffffull;
	const SKDUint64 middle = ((a & low) * (b & low) >> 32) + ((a & low) * (b >> 32) & low)
	                       + ((a >> 32) * (b & low) & low);
	const SKDUint64 high = (a >> 32) * (b >> 32) + ((a & low) * (b >> 32) >> 32)
	                     + ((a >> 32) * (b & low) >> 32) + (middle >> 32);
	return high - (sign && (a & top) ? b : 0) - (sign && (b & top) ? a : 0);
}

static SKDUint64 skd_vm_alu_mulhi(SKDUint64 a, SKDUint64 b, SKDUint32 bits, SKDBool sign) {
	if (bits == 64) {
		return skd_vm_alu_mulhi64(a, b, sign);
	} else if (sign) {
		const SKDUint64 top = 1ull << (bits - 1);
		const SKDSint64 x = (SKDSint64)((a ^ top) - top);
		const SKDSint64 y = (SKDSint64)((b ^ top) - top);
		return (SKDUint64)skd_vm_alu_ashr(x * y, bits);
	}
	return a * b >> bits;
}

#define SKD_VM_SAME(x) (x)

#define SKD_VM_SAME_TYPE(M) M
#define SKD_VM_SAME_FIELD(F) F
#define SKD_VM_SAME_MADE(C) C
#define SKD_VM_SAME_PUT(STORE) STORE
#define SKD_VM_B32_TYPE(M) SKDWord32
#define SKD_VM_B32_FIELD(F) u
#define SKD_VM_B32_MADE(C) SKDUint32
#define SKD_VM_B32_PUT(STORE) SKD_VM_SAME

#define SKD_VM_BOOL(K, ...) \
	K(8,   SKDWord8,  u, SKDUint8,   SKDSint8,  SKD_VM_SAME, SKD_VM_SAME, __VA_ARGS__) \
	K(16,  SKDWord16, u, SKDUint16,  SKDSint16, SKD_VM_SAME, SKD_VM_SAME, __VA_ARGS__) \
	K(32,  SKDWord32, u, SKDUint32,  SKDSint32, SKD_VM_SAME, SKD_VM_SAME, __VA_ARGS__)
#define SKD_VM_INT(K, ...) \
	SKD_VM_BOOL(K, __VA_ARGS__) \
	K(64,  SKDWord64, u, SKDUint64,  SKDSint64, SKD_VM_SAME, SKD_VM_SAME, __VA_ARGS__)
#define SKD_VM_FLOAT(K, ...) \
	K(f16, SKDWord16, u, SKDFloat32, SKDSint16, skd_f32_from_f16,  skd_f16_from_f32,  __VA_ARGS__) \
	K(f32, SKDWord32, f, SKDFloat32, SKDSint32, SKD_VM_SAME, SKD_VM_SAME, __VA_ARGS__)
#define SKD_VM_NONE(K, ...)

#define SKD_VM_EACH_LANES(K, ...) \
	K(1, __VA_ARGS__) K(2, __VA_ARGS__) K(3, __VA_ARGS__) K(4, __VA_ARGS__)
#define SKD_VM_EACH_SCALE SKD_VM_EACH_LANES
#define SKD_VM_EACH_REDUCE(K, ...) K(2, __VA_ARGS__) K(3, __VA_ARGS__) K(4, __VA_ARGS__)
#define SKD_VM_EACH_ALIAS(K, ...)
#define SKD_VM_EACH(suffix, M, F, C, TI, LOAD, STORE, K, name, lower, slots, ...) \
	SKD_VM_EACH_##slots(K, suffix, M, F, C, TI, LOAD, STORE, name, lower, slots, __VA_ARGS__)

#define SKD_VM_FOUR_LANES(x, E, H) E(x##_1) E(x##_2) E(x##_3) E(x##_4)
#define SKD_VM_FOUR_SCALE SKD_VM_FOUR_LANES
#define SKD_VM_FOUR_REDUCE(x, E, H) H(illegal, ) E(x##_2) E(x##_3) E(x##_4)
#define SKD_VM_FOUR(suffix, M, F, C, TI, LOAD, STORE, x, slots, E, H) \
	SKD_VM_FOUR_##slots(x##_##suffix, E, H)

#define SKD_VM_ROW_INT(x, slots, E, H)   SKD_VM_INT(SKD_VM_FOUR, x, slots, E, H)
#define SKD_VM_ROW_FLOAT(x, slots, E, H) SKD_VM_FLOAT(SKD_VM_FOUR, x, slots, E, H)
#define SKD_VM_ROW_BOOL(x, slots, E, H)  SKD_VM_BOOL(SKD_VM_FOUR, x, slots, E, H)

#define SKD_VM_FN(name) \
	SKD_INLINE SKDVMFaults name(SKDUint32 fast, void* out, const void* a, const void* b, \
	                            const void* c, const void* d)

#define SKD_VM_Q_LANES(M, F, C, LOAD, arity) const C q = arity > 1 ? LOAD(((const M*)b)[i].F) : p
#define SKD_VM_Q_SCALE(M, F, C, LOAD, arity) const SKDSint32 q = ((const SKDWord32*)b)[i].i

#define SKD_VM_BODY_LANES(slots, N, M, F, C, LOAD, R, RF, MADE, PUT, arity, ...) \
	SKDVMFaults faults = 0; \
	for (SKDUint32 i = 0; i < N; i++) { \
		const C p = LOAD(((const M*)a)[i].F); \
		SKD_VM_Q_##slots(M, F, C, LOAD, arity); \
		const C r = arity > 2 ? LOAD(((const M*)c)[i].F) : p; \
		const C s = arity > 3 ? LOAD(((const M*)d)[i].F) : p; \
		MADE made = 0; \
		(void)q; \
		(void)r; \
		(void)s; \
		__VA_ARGS__; \
		((R*)out)[i].RF = PUT(made); \
	} \
	(void)fast; \
	return faults;
#define SKD_VM_BODY_SCALE SKD_VM_BODY_LANES

#define SKD_VM_BODY_REDUCE(slots, N, M, F, C, LOAD, R, RF, MADE, PUT, arity, ...) \
	MADE made = 0; \
	for (SKDUint32 i = 0; i < N; i++) { \
		const C p = LOAD(((const M*)a)[i].F); \
		const C q = arity > 1 ? LOAD(((const M*)b)[i].F) : p; \
		(void)q; \
		__VA_ARGS__; \
	} \
	((R*)out)->RF = PUT(made); \
	(void)fast; \
	(void)c; \
	(void)d; \
	return 0;

#define SKD_VM_KERNEL(N, suffix, M, F, C, TI, LOAD, STORE, name, lower, slots, family, \
                            result, arity, ...) \
	SKD_VM_FN(skd_vm_alu_##lower##_##suffix##_##N) { \
		typedef C U; \
		typedef TI S; \
		const SKDUint32 W = (SKDUint32)sizeof(M) * 8; \
		(void)sizeof(U); \
		(void)sizeof(S); \
		(void)W; \
		SKD_VM_BODY_##slots(slots, N, M, F, C, LOAD, SKD_VM_##result##_TYPE(M), \
			SKD_VM_##result##_FIELD(F), SKD_VM_##result##_MADE(C), \
			SKD_VM_##result##_PUT(STORE), arity, __VA_ARGS__) \
	}

#define SKD(name, lower, slots, family, ...) \
	SKD_VM_##family(SKD_VM_EACH, SKD_VM_KERNEL, name, lower, slots, family, __VA_ARGS__)
#include "tab/vm.inl"

#define SKD_VM_WIDENS(K, M) \
	K(M, 8, 16) K(M, 8, 32) K(M, 8, 64) K(M, 16, 32) K(M, 16, 64) K(M, 32, 64)
#define SKD_VM_NARROWS(K, M) \
	K(M, 16, 8) K(M, 32, 8) K(M, 64, 8) K(M, 32, 16) K(M, 64, 16) K(M, 64, 32)

#define SKD_VM_EXTEND(K, f, t) \
	K(sext_##f##_##t, SKDWord##f, SKDWord##t, 0, made.u = (SKDUint##t)x.i) \
	K(zext_##f##_##t, SKDWord##f, SKDWord##t, 0, made.u = x.u)
#define SKD_VM_TRUNCATE(K, f, t) \
	K(trunc_##f##_##t, SKDWord##f, SKDWord##t, 0, made.u = (SKDUint##t)x.u)
#define SKD_VM_FLOATS_OF(K, w) \
	K(sitofp_##w##_f16, SKDWord##w, SKDWord16, 0, made.u = skd_f16_from_f32((SKDFloat32)x.i)) \
	K(uitofp_##w##_f16, SKDWord##w, SKDWord16, 0, made.u = skd_f16_from_f32((SKDFloat32)x.u)) \
	K(sitofp_##w##_f32, SKDWord##w, SKDWord32, 0, made.f = (SKDFloat32)x.i) \
	K(uitofp_##w##_f32, SKDWord##w, SKDWord32, 0, made.f = (SKDFloat32)x.u) \
	K(fptosi_f16_##w, SKDWord16, SKDWord##w, 1, \
		made.u = skd_vm_alu_fptoint(skd_f32_from_f16(x.u), w, true, &faults)) \
	K(fptoui_f16_##w, SKDWord16, SKDWord##w, 1, \
		made.u = skd_vm_alu_fptoint(skd_f32_from_f16(x.u), w, false, &faults)) \
	K(fptosi_f32_##w, SKDWord32, SKDWord##w, 1, \
		made.u = skd_vm_alu_fptoint(x.f, w, true, &faults)) \
	K(fptoui_f32_##w, SKDWord32, SKDWord##w, 1, \
		made.u = skd_vm_alu_fptoint(x.f, w, false, &faults))

#define SKD_VM_CONVERSIONS(K) \
	SKD_VM_WIDENS(SKD_VM_EXTEND, K) \
	SKD_VM_NARROWS(SKD_VM_TRUNCATE, K) \
	SKD_VM_FLOATS_OF(K, 8) \
	SKD_VM_FLOATS_OF(K, 16) \
	SKD_VM_FLOATS_OF(K, 32) \
	SKD_VM_FLOATS_OF(K, 64) \
	K(fpext_f16_f32, SKDWord16, SKDWord32, 1, made.f = skd_f32_from_f16(x.u)) \
	K(fptrunc_f32_f16, SKDWord32, SKDWord16, 1, made.u = skd_f16_from_f32(x.f))

#define SKD_VM_CONVERT_N(N, name, FROM, TO, floats, ...) \
	SKD_VM_FN(skd_vm_alu_##name##_##N) { \
		SKDVMFaults faults = 0; \
		for (SKDUint32 i = 0; i < N; i++) { \
			const FROM x = ((const FROM*)a)[i]; \
			TO made = { 0 }; \
			__VA_ARGS__; \
			((TO*)out)[i] = made; \
		} \
		(void)fast; \
		(void)b; \
		(void)c; \
		(void)d; \
		return faults; \
	}

#define SKD_VM_CONVERT(...) SKD_VM_EACH_LANES(SKD_VM_CONVERT_N, __VA_ARGS__)

SKD_VM_CONVERSIONS(SKD_VM_CONVERT)

#define SKD_VM_PAIR(P, u, i, E, H) \
	SKD_VM_FOUR_LANES(P##u, E, H) SKD_VM_FOUR_LANES(P##i, E, H)
#define SKD_VM_TO_FLOATS(P, w, E, H) \
	SKD_VM_PAIR(P, uitofp_##w##_f16, sitofp_##w##_f16, E, H) \
	SKD_VM_PAIR(P, uitofp_##w##_f32, sitofp_##w##_f32, E, H)
#define SKD_VM_TO_INTS(P, f, E, H) \
	SKD_VM_PAIR(P, fptoui_##f##_8, fptosi_##f##_8, E, H) \
	SKD_VM_PAIR(P, fptoui_##f##_16, fptosi_##f##_16, E, H) \
	SKD_VM_PAIR(P, fptoui_##f##_32, fptosi_##f##_32, E, H) \
	SKD_VM_PAIR(P, fptoui_##f##_64, fptosi_##f##_64, E, H)

#define SKD_VM_CONVERTS(P, E, H) \
	SKD_VM_PAIR(P, zext_8_16, sext_8_16, E, H) SKD_VM_PAIR(P, zext_8_32, sext_8_32, E, H) \
	SKD_VM_PAIR(P, zext_8_64, sext_8_64, E, H) SKD_VM_PAIR(P, zext_16_32, sext_16_32, E, H) \
	SKD_VM_PAIR(P, zext_16_64, sext_16_64, E, H) SKD_VM_PAIR(P, zext_32_64, sext_32_64, E, H) \
	SKD_VM_FOUR_LANES(P##trunc_16_8, E, H) SKD_VM_FOUR_LANES(P##trunc_32_8, E, H) \
	SKD_VM_FOUR_LANES(P##trunc_32_16, E, H) SKD_VM_FOUR_LANES(P##trunc_64_8, E, H) \
	SKD_VM_FOUR_LANES(P##trunc_64_16, E, H) SKD_VM_FOUR_LANES(P##trunc_64_32, E, H) \
	SKD_VM_TO_FLOATS(P, 8, E, H) SKD_VM_TO_FLOATS(P, 16, E, H) \
	SKD_VM_TO_FLOATS(P, 32, E, H) SKD_VM_TO_FLOATS(P, 64, E, H) \
	SKD_VM_TO_INTS(P, f16, E, H) SKD_VM_TO_INTS(P, f32, E, H) \
	SKD_VM_FOUR_LANES(P##fpext_f16_f32, E, H) SKD_VM_FOUR_LANES(P##fptrunc_f32_f16, E, H)

// Vectors are matrices of one row on the left and of one column on the right.
#define SKD_VM_PRODUCT(suffix, M, F, C, I, LOAD, STORE, ...) \
	SKD_INLINE void skd_vm_alu_product_##suffix(SKDUint32 dims, void* out, const void* left, \
	                                              const void* right) \
	{ \
		const M* const a = (const M*)left; \
		const M* const b = (const M*)right; \
		const SKDUint32 W = (SKDUint32)sizeof(M) * 8; \
		const SKDUint32 rows = dims & 15; \
		const SKDUint32 inner = dims >> 4 & 15; \
		const SKDUint32 cols = dims >> 8 & 15; \
		for (SKDUint32 col = 0; col < cols; col++) { \
			for (SKDUint32 row = 0; row < rows; row++) { \
				SKDFloat32 dot = 0.0f; \
				for (SKDUint32 k = 0; k < inner; k++) { \
					const SKDFloat32 x = LOAD(a[k * (dims >> 12 & 15) + row].F); \
					const SKDFloat32 y = LOAD(b[col * (dims >> 16 & 15) + k].F); \
					const SKDFloat32 term = skd_vm_alu_narrow(W, skd_f32_mul(x, y)); \
					dot = k == 0 ? term : skd_vm_alu_narrow(W, skd_f32_add(dot, term)); \
				} \
				((M*)out)[col * (dims >> 20 & 15) + row].F = STORE((C)dot); \
			} \
		} \
	}

SKD_VM_FLOAT(SKD_VM_PRODUCT, 0)

#define SKD_VM_CASE_FIXED(name, lower)
#define SKD_VM_CASE_CHECKED(name, lower)
#define SKD_VM_CASE_WIDTHS(name, lower)
#define SKD_VM_CASE_SCALARS(name, lower)
#define SKD_VM_CASE_SPLATS(name, lower)
#define SKD_VM_CASE_CONVERTS(name, lower)
#define SKD_VM_CASE_LANES(name, lower)  case SKD_IR_##name: return SKD_VM_OP_##name;
#define SKD_VM_CASE_SCALE               SKD_VM_CASE_LANES
#define SKD_VM_CASE_REDUCE              SKD_VM_CASE_LANES
#define SKD_VM_CASE_ALIAS(name, target) case SKD_IR_##name: return SKD_VM_OP_##target;

SKDUint32 skd_vm_kernel(SKDIROpcode opcode) {
	switch (opcode) {
#define SKD(name, lower, slots, family, ...) SKD_VM_CASE_##slots(name, lower)
#include "tab/vm.inl"
	default: return SKD_VM_OP_ILLEGAL;
	}
}

#define SKD_VM_ENTRIES_FIXED(H, E, P, lower, family, slots) H(lower, )
#define SKD_VM_ENTRIES_CHECKED(H, E, P, lower, family, slots) H(lower, _checked)
#define SKD_VM_ENTRIES_WIDTHS(H, E, P, lower, family, slots) \
	H(lower##_1, _checked) H(lower##_2, _checked) H(lower##_4, _checked) H(lower##_8, _checked) \
	H(lower##_16, _checked)
#define SKD_VM_ENTRIES_SCALARS(H, E, P, lower, family, slots) \
	H(lower##_1, _checked) H(lower##_2, _checked) H(lower##_4, _checked) H(lower##_8, _checked)
#define SKD_VM_ENTRIES_SPLATS(H, E, P, lower, family, slots) \
	H(lower##_1_2, _checked) H(lower##_1_3, _checked) H(lower##_1_4, _checked) \
	H(lower##_2_2, _checked) H(lower##_2_3, _checked) H(lower##_2_4, _checked) \
	H(lower##_4_2, _checked) H(lower##_4_3, _checked) H(lower##_4_4, _checked) \
	H(lower##_8_2, _checked) H(lower##_8_3, _checked) H(lower##_8_4, _checked)
#define SKD_VM_ENTRIES_LANES(H, E, P, lower, family, slots) \
	SKD_VM_ROW_##family(P##lower, slots, E, H)
#define SKD_VM_ENTRIES_SCALE SKD_VM_ENTRIES_LANES
#define SKD_VM_ENTRIES_REDUCE SKD_VM_ENTRIES_LANES
#define SKD_VM_ENTRIES_ALIAS(H, E, P, lower, family, slots)
#define SKD_VM_ENTRIES_CONVERTS(H, E, P, lower, family, slots) SKD_VM_CONVERTS(P, E, H)

#define SKD_VM_NO_KERNEL(x, checked) SKD_NULLPTR,
#define SKD_VM_KERNELS_ROW(x) x,

const SKDVMKernel SKD_VM_KERNELS[SKD_VM_OP_COUNT] = {
#define SKD(name, lower, slots, family, ...) \
	SKD_VM_ENTRIES_##slots(SKD_VM_NO_KERNEL, SKD_VM_KERNELS_ROW, skd_vm_alu_, lower, family, slots)
#include "tab/vm.inl"
};

const SKDVMProduct SKD_VM_PRODUCTS[2] = { skd_vm_alu_product_f16, skd_vm_alu_product_f32 };

static const SKDString SKD_VM_FAULT_TEXTS[] = {
#define SKD(name, text) SKD_STRING_INIT(text),
#include "tab/vm_fault.inl"
};

SKDString skd_vm_fault_text(SKDVMFaults faults) {
	return SKD_VM_FAULT_TEXTS[skd_ctz(faults & SKD_VM_FAULTS_UNDEFINED)];
}

#if defined(__has_attribute)
#if __has_attribute(musttail)
#define SKD_VM_MUSTTAIL
#endif
#if __has_attribute(preserve_none) && (defined(SKD_ARCH_X86_64) || defined(SKD_ARCH_AARCH64))
#define SKD_VM_PRESERVE_NONE __attribute__((preserve_none))
#endif
#if __has_attribute(preserve_most) && (defined(SKD_ARCH_X86_64) || defined(SKD_ARCH_AARCH64))
#define SKD_VM_COLD __attribute__((cold, noinline, preserve_most))
#elif __has_attribute(cold)
#define SKD_VM_COLD __attribute__((cold, noinline))
#endif
#endif

#ifndef SKD_VM_PRESERVE_NONE
#define SKD_VM_PRESERVE_NONE
#endif
#ifndef SKD_VM_COLD
#define SKD_VM_COLD SKD_NOINLINE
#endif

#ifdef SKD_VM_MUSTTAIL
typedef SKDStatus SKDVMNext;
#define SKD_VM_CALL(h, i, f) __attribute__((musttail)) return (h)(vm, (i), (f))
#define SKD_VM_GOTO(i, f) SKD_VM_CALL(SKD_VM_DISPATCH(i), i, f)
#define SKD_VM_STOP(s) return (s)
#else
typedef const SKDUint32* SKDVMNext;
#define SKD_VM_CALL(h, i, f) return (h)(vm, (i), (f))
#define SKD_VM_GOTO(i, f) return (vm->fp = (f), (i))
#define SKD_VM_STOP(s) return (vm->status = (s), (const SKDUint32*)SKD_NULLPTR)
#endif

#define SKD_VM_NEXT(n) SKD_VM_GOTO(ip + (n), fp)
#define SKD_VM_AT(k) (fp + (SKDSint32)ip[k])
#define SKD_VM_REF(T, p) (*(T*)(void*)(p))
#define SKD_VM_U32(p) SKD_VM_REF(SKDWord32, p).u
#define SKD_VM_U64(p) SKD_VM_REF(SKDWord64, p).u
#define SKD_VM_IMM64(k) ((SKDUint64)ip[k] | (SKDUint64)ip[(k) + 1] << 32)
#define SKD_VM_BASE skd_slice_data(vm->memory)
#define SKD_VM_TEXT ((const SKDUint32*)(const void*)SKD_VM_BASE)
#define SKD_VM_DEREF(k) (SKD_VM_BASE + SKD_VM_U64(SKD_VM_AT(k)) + ip[3])
#define SKD_VM_DISPATCH(i) SKD_VM_TABLE[*(i) | vm->unchecked]

typedef SKDVMNext (SKD_VM_PRESERVE_NONE *SKDVMHandler)(SKDVM* vm, const SKDUint32* ip,
                                                       SKDUint8* fp);

extern const SKDVMHandler SKD_VM_TABLE[2 * SKD_VM_OP_COUNT];

static SKDLength skd_vm_address(const SKDVM* vm, const SKDUint8* at) {
	return (SKDLength)(at - SKD_VM_BASE);
}

static SKDBool skd_vm_initialized(const SKDVM* vm, const SKDUint8* at, SKDUint32 size) {
	return skd_bitset_test_range(&vm->initialized, skd_vm_address(vm, at), size);
}

static void skd_vm_initialize(SKDVM* vm, const SKDUint8* at, SKDUint32 size) {
	skd_bitset_mark_range(&vm->initialized, skd_vm_address(vm, at), size);
}

static SKDUint8* skd_vm_stored(SKDVM* vm, SKDUint8* at) {
	vm->escaped |= skd_vm_address(vm, at) < vm->stack_limit;
	return at;
}

static void skd_vm_uninitialize(SKDVM* vm, const SKDUint8* at, SKDUint32 size) {
	skd_bitset_clear_range(&vm->initialized, skd_vm_address(vm, at), size);
}

static void skd_vm_copy_initialized(SKDVM* vm, const SKDUint8* to, const SKDUint8* from,
                                    SKDUint32 size)
{
	const SKDLength target = skd_vm_address(vm, to);
	skd_bitset_copy_range(&vm->initialized, target, skd_vm_address(vm, from), size);
}

SKD_VM_COLD static void skd_vm_record_fault(SKDVM* vm, const SKDUint32* ip, const SKDUint8* fp,
                                            SKDUint32 faults)
{
	vm->faults = faults;
	vm->trace[0] = (SKDUint32)(ip - SKD_VM_TEXT);
	for (vm->frames = 1; vm->frames < SKD_VM_TRACE && SKD_VM_U64(fp) != 0;
	     fp = SKD_VM_BASE + SKD_VM_U64(fp))
	{
		vm->trace[vm->frames++] = (SKDUint32)(SKD_VM_U64(fp + 8) / 4) - 1;
	}
}

static void skd_vm_fault(SKDVM* vm, const SKDUint32* ip, const SKDUint8* fp, SKDUint32 faults) {
	if (faults && !vm->faults) {
		skd_vm_record_fault(vm, ip, fp, faults);
	}
}

SKD_VM_COLD static SKDVMNext skd_vm_abort(SKDVM* vm, const SKDUint32* ip, const SKDUint8* fp,
                                          SKDUint32 faults)
{
	skd_vm_fault(vm, ip, fp, faults);
	SKD_VM_STOP(SKD_STATUS_INVALID);
}

static void skd_vm_check_init(SKDVM* vm, const SKDUint32* ip, const SKDUint8* fp,
                              const SKDUint8* at, SKDUint32 size)
{
	skd_vm_fault(vm, ip, fp, skd_vm_initialized(vm, at, size) ? 0 : SKD_VM_FAULT(UNINIT));
}

static SKDUint32 skd_vm_check_read(const SKDVM* vm, SKDUint32 fast, const SKDUint8* at,
                                   SKDUint32 size, SKDUint32 bits)
{
	const SKDUint32 promised = fast & (SKD_IR_FAST_NONANS | SKD_IR_FAST_NOINFS);
	SKDUint32 faults = skd_vm_initialized(vm, at, size) ? 0 : SKD_VM_FAULT(UNINIT);
	if (promised == 0) {
		return faults;
	}
	for (SKDUint32 i = 0; i < size; i += bits / 8) {
		SKDBool nan, finite;
		if (bits == 16) {
			const SKDUint16 half = SKD_VM_REF(const SKDWord16, at + i).u;
			nan = skd_f16_is_nan(half);
			finite = skd_f16_is_finite(half);
		} else {
			const SKDUint32 single = SKD_VM_REF(const SKDWord32, at + i).u;
			nan = skd_f32_is_nan(single);
			finite = skd_f32_is_finite(single);
		}
		faults |= nan && (promised & SKD_IR_FAST_NONANS) ? SKD_VM_FAULT(NNAN) : 0;
		faults |= !finite && !nan && (promised & SKD_IR_FAST_NOINFS) ? SKD_VM_FAULT(NINF) : 0;
	}
	return faults;
}

static void skd_vm_check_lanes(SKDVM* vm, const SKDUint32* ip, SKDUint8* fp, SKDUint32 arity,
                               SKDUint32 first, SKDUint32 rest, SKDUint32 out, SKDUint32 floats,
                               SKDUint32 bits)
{
	SKDUint32 faults = 0;
	for (SKDUint32 k = 0; k < arity; k++) {
		const SKDUint32 fast = floats >> k & 1 ? ip[1] : 0;
		faults |= skd_vm_check_read(vm, fast, SKD_VM_AT(3 + k), k == 0 ? first : rest, bits);
	}
	skd_vm_initialize(vm, SKD_VM_AT(2), out);
	skd_vm_fault(vm, ip, fp, faults);
}

static void skd_vm_check_product(SKDVM* vm, const SKDUint32* ip, SKDUint8* fp, SKDUint32 bytes) {
	const SKDUint32 dims = ip[5];
	const SKDUint32 rows = dims & 15;
	const SKDUint32 inner = dims >> 4 & 15;
	const SKDUint32 cols = dims >> 8 & 15;
	SKDUint32 faults = 0;
	for (SKDUint32 k = 0; k < inner; k++) {
		const SKDUint8* const at = SKD_VM_AT(3) + k * (dims >> 12 & 15) * bytes;
		faults |= skd_vm_check_read(vm, ip[1], at, rows * bytes, bytes * 8);
	}
	for (SKDUint32 c = 0; c < cols; c++) {
		const SKDUint8* const at = SKD_VM_AT(4) + c * (dims >> 16 & 15) * bytes;
		faults |= skd_vm_check_read(vm, ip[1], at, inner * bytes, bytes * 8);
		skd_vm_initialize(vm, SKD_VM_AT(2) + c * (dims >> 20 & 15) * bytes, rows * bytes);
	}
	skd_vm_fault(vm, ip, fp, faults);
}

#define SKD_VM_HANDLER(name) \
	SKD_VM_PRESERVE_NONE static SKDVMNext skd_vm_op_##name(SKDVM* vm, const SKDUint32* ip, \
	                                                       SKDUint8* fp)

#define SKD_VM_CHECKED(name, ...) \
	SKD_VM_HANDLER(name##_checked) { \
		__VA_ARGS__ \
		SKD_VM_CALL(skd_vm_op_##name, ip, fp); \
	}

SKD_VM_HANDLER(illegal) {
	return skd_vm_abort(vm, ip, fp, SKD_VM_FAULT(ILLEGAL));
}

SKD_VM_HANDLER(trap) {
	skd_vm_fault(vm, ip, fp, ip[1]);
	SKD_VM_NEXT(2);
}

SKD_INLINE SKDBool skd_vm_charge(SKDVM* vm, SKDUint64 cost) {
	if (cost > vm->steps) {
		vm->steps = 0;
		return false;
	}
	vm->steps -= cost;
	return true;
}

SKD_INLINE SKDBool skd_vm_step(SKDVM* vm, const SKDUint32* ip, const SKDUint32* target) {
	const SKDUint64 words = ip >= vm->from ? (SKDUint64)(ip - vm->from) : 0;
	const SKDUint64 cost = (words >> 2) + 1;
	vm->from = target;
	return skd_vm_charge(vm, cost);
}

SKD_VM_HANDLER(halt) {
	if (!skd_vm_step(vm, ip, ip)) {
		return skd_vm_abort(vm, ip, fp, SKD_VM_FAULT(STEPS));
	}
	SKD_VM_STOP(vm->faults ? SKD_STATUS_INVALID : SKD_STATUS_OK);
}

SKD_VM_HANDLER(jump) {
	const SKDUint32* const target = ip + (SKDSint32)ip[1];
	if (!skd_vm_step(vm, ip, target)) {
		return skd_vm_abort(vm, ip, fp, SKD_VM_FAULT(STEPS));
	}
	SKD_VM_GOTO(target, fp);
}

static SKDBool skd_vm_diff(const SKDUint8* a, const SKDUint8* b, SKDUint64 size, SKDUint64* at) {
	SKDUint64 i = 0;
	for (; i + 8 <= size; i += 8) {
		SKDUint64 x = 0;
		SKDUint64 y = 0;
		skd_memory_copy(&x, a + i, 8);
		skd_memory_copy(&y, b + i, 8);
		if (x != y) {
			*at = i;
			return true;
		}
	}
	for (; i < size; i++) {
		if (a[i] != b[i]) {
			*at = i;
			return true;
		}
	}
	return false;
}

static SKDBool skd_vm_repeats(SKDVM* vm, const SKDUint32* ip) {
	SKDVMSnapshot* const snapshot = &vm->snapshot;
	const SKDUint64 at = (SKDUint64)(ip - SKD_VM_TEXT);
	const SKDUint64 sp = skd_vm_address(vm, vm->sp);
	const SKDUint64 size = skd_slice_length(vm->memory) - sp;
	if (snapshot->ip == at && snapshot->sp == sp && !vm->escaped) {
		const SKDUint64 w = snapshot->witness;
		const SKDUint64 chunk = w < size ? SKD_MIN(8, size - w) : 0;
		if (chunk == 0 || skd_memory_compare(snapshot->stack + w, vm->sp + w, chunk) == 0) {
			SKDUint64 found = 0;
			if (!skd_vm_diff(snapshot->stack, vm->sp, size, &found)) {
				return true;
			}
			snapshot->witness = found;
			skd_vm_charge(vm, found >> 6);
		}
	}
	if (snapshot->left != 0) {
		snapshot->left--;
		return false;
	}
	snapshot->left = snapshot->power;
	snapshot->power = snapshot->power * 2 + 1;
	snapshot->ip = size <= SKD_VM_SNAPSHOT ? at : 0;
	snapshot->sp = sp;
	snapshot->witness = 0;
	vm->escaped = false;
	skd_memory_copy(snapshot->stack, vm->sp, SKD_MIN(size, SKD_VM_SNAPSHOT));
	return false;
}

SKD_VM_HANDLER(jump_back) {
	const SKDUint32* const target = ip + (SKDSint32)ip[1];
	if (vm->steps == 0) {
		return skd_vm_abort(vm, ip, fp, SKD_VM_FAULT(STEPS));
	} else if (skd_vm_repeats(vm, ip)) {
		return skd_vm_abort(vm, ip, fp, SKD_VM_FAULT(ENDLESS));
	} else if (!skd_vm_step(vm, ip, target)) {
		return skd_vm_abort(vm, ip, fp, SKD_VM_FAULT(STEPS));
	}
	SKD_VM_GOTO(target, fp);
}

SKD_VM_HANDLER(jump_ifnot) {
	if (SKD_VM_U32(SKD_VM_AT(1)) != 0) {
		SKD_VM_NEXT(3);
	}
	const SKDUint32* const target = ip + (SKDSint32)ip[2];
	if (!skd_vm_step(vm, ip, target)) {
		return skd_vm_abort(vm, ip, fp, SKD_VM_FAULT(STEPS));
	}
	SKD_VM_GOTO(target, fp);
}

SKD_VM_CHECKED(jump_ifnot, skd_vm_check_init(vm, ip, fp, SKD_VM_AT(1), 4);)

SKD_VM_HANDLER(jump_if) {
	if (SKD_VM_U32(SKD_VM_AT(1)) == 0) {
		SKD_VM_NEXT(3);
	}
	const SKDUint32* const target = ip + (SKDSint32)ip[2];
	if (!skd_vm_step(vm, ip, target)) {
		return skd_vm_abort(vm, ip, fp, SKD_VM_FAULT(STEPS));
	}
	SKD_VM_GOTO(target, fp);
}

SKD_VM_CHECKED(jump_if, skd_vm_check_init(vm, ip, fp, SKD_VM_AT(1), 4);)

SKD_VM_HANDLER(call) {
	const SKDUint32* const target = SKD_VM_TEXT + ip[1];
	if (!skd_vm_step(vm, ip, target)) {
		return skd_vm_abort(vm, ip, fp, SKD_VM_FAULT(STEPS));
	}
	vm->lr = skd_vm_address(vm, (const SKDUint8*)(const void*)(ip + 2));
	SKD_VM_GOTO(target, fp);
}

SKD_VM_HANDLER(enter) {
	SKDUint8* const frame = vm->sp - 16;
	const SKDBool overflow = skd_vm_address(vm, frame) < vm->stack_limit + ip[1];
	SKD_VM_U64(frame) = skd_vm_address(vm, fp);
	SKD_VM_U64(frame + 8) = vm->lr;
	if (overflow || !skd_vm_charge(vm, 1)) {
		return skd_vm_abort(vm, ip, frame, overflow ? SKD_VM_FAULT(STACK) : SKD_VM_FAULT(STEPS));
	}
	vm->sp = frame - ip[1];
	vm->from = ip + 2;
	SKD_VM_GOTO(ip + 2, frame);
}

SKD_VM_HANDLER(ret) {
	const SKDUint32* const target = SKD_VM_TEXT + SKD_VM_U64(fp + 8) / 4;
	if (!skd_vm_step(vm, ip, target)) {
		return skd_vm_abort(vm, ip, fp, SKD_VM_FAULT(STEPS));
	}
	vm->sp = fp + 16;
	SKD_VM_GOTO(target, SKD_VM_BASE + SKD_VM_U64(fp));
}

SKD_VM_HANDLER(lea) {
	SKD_VM_U64(SKD_VM_AT(1)) = SKD_VM_U64(SKD_VM_AT(2)) + ip[3];
	SKD_VM_NEXT(4);
}

SKD_VM_HANDLER(lea_index) {
	SKD_VM_U64(SKD_VM_AT(1)) = SKD_VM_U64(SKD_VM_AT(2)) + vm->index;
	SKD_VM_NEXT(3);
}

SKD_VM_HANDLER(alloca) {
	SKD_VM_U64(SKD_VM_AT(1)) = skd_vm_address(vm, SKD_VM_AT(2));
	SKD_VM_NEXT(4);
}

#define SKD_VM_CHECK_RANGE(size) \
	if (!skd_vm_charge(vm, ((SKDUint64)(size) + 511) >> 9)) { \
		return skd_vm_abort(vm, ip, fp, SKD_VM_FAULT(STEPS)); \
	}

SKD_VM_CHECKED(alloca, SKD_VM_CHECK_RANGE(ip[3]); skd_vm_uninitialize(vm, SKD_VM_AT(2), ip[3]);)

#define SKD_VM_NOP(name, length, ...) \
	SKD_VM_HANDLER(name) { \
		SKD_VM_NEXT(length); \
	} \
	SKD_VM_CHECKED(name, __VA_ARGS__)

SKD_VM_NOP(undef, 3, SKD_VM_CHECK_RANGE(ip[2]); skd_vm_uninitialize(vm, SKD_VM_AT(1), ip[2]);)
SKD_VM_NOP(store_undef, 4,
	SKD_VM_CHECK_RANGE(ip[2]); skd_vm_uninitialize(vm, SKD_VM_DEREF(1), ip[2]);)
SKD_VM_NOP(defined, 3, SKD_VM_CHECK_RANGE(ip[2]); skd_vm_initialize(vm, SKD_VM_AT(1), ip[2]);)

#define SKD_VM_COPY(name, T, w, to, from, count, length) \
	SKD_VM_HANDLER(name) { \
		SKDUint8* const into = (to); \
		const SKDUint8* const source = (from); \
		for (SKDUint32 i = 0; i < (count); i++) { \
			SKD_VM_REF(T, into + i * w) = SKD_VM_REF(const T, source + i * w); \
		} \
		SKD_VM_NEXT(length); \
	} \
	SKD_VM_CHECKED(name, skd_vm_copy_initialized(vm, (to), (from), (count) * w);)

#define SKD_VM_COPY_BLOCK(name, T, w, to, from, count, length) \
	SKD_VM_HANDLER(name) { \
		const SKDUint32 n = (count); \
		if (!skd_vm_charge(vm, ((SKDUint64)n * w + 63) >> 6)) { \
			return skd_vm_abort(vm, ip, fp, SKD_VM_FAULT(STEPS)); \
		} \
		SKDUint8* const into = (to); \
		const SKDUint8* const source = (from); \
		for (SKDUint32 i = 0; i < n; i++) { \
			SKD_VM_REF(T, into + i * w) = SKD_VM_REF(const T, source + i * w); \
		} \
		SKD_VM_NEXT(length); \
	} \
	SKD_VM_CHECKED(name, \
		const SKDUint32 n = (count); \
		if ((((SKDUint64)n * w + 63) >> 6) > vm->steps) { \
			vm->steps = 0; \
			return skd_vm_abort(vm, ip, fp, SKD_VM_FAULT(STEPS)); \
		} \
		skd_vm_copy_initialized(vm, (to), (from), n * w);)

#define SKD_VM_WIDTH(w, T) \
	SKD_VM_COPY(move_##w, T, w, SKD_VM_AT(1), SKD_VM_AT(2), 1, 3) \
	SKD_VM_COPY(extract_##w, T, w, SKD_VM_AT(1), SKD_VM_AT(2) + vm->index, 1, 3) \
	SKD_VM_COPY(insert_##w, T, w, SKD_VM_AT(1) + vm->index, SKD_VM_AT(2), 1, 3) \
	SKD_VM_COPY(load_##w, T, w, SKD_VM_AT(1), SKD_VM_DEREF(2), 1, 4) \
	SKD_VM_COPY(store_##w, T, w, skd_vm_stored(vm, SKD_VM_DEREF(1)), SKD_VM_AT(2), 1, 4) \
	SKD_VM_COPY_BLOCK(move_block_##w, T, w, SKD_VM_AT(1), SKD_VM_AT(2), ip[3], 4) \
	SKD_VM_COPY_BLOCK(load_block_##w, T, w, SKD_VM_AT(1), SKD_VM_DEREF(2), ip[4], 5) \
	SKD_VM_COPY_BLOCK(store_block_##w, T, w, skd_vm_stored(vm, SKD_VM_DEREF(1)), SKD_VM_AT(2), \
		ip[4], 5)

#define SKD_VM_SPLAT(w, T, N) \
	SKD_VM_HANDLER(splat_##w##_##N) { \
		for (SKDUint32 i = 0; i < N; i++) { \
			SKD_VM_REF(T, SKD_VM_AT(1) + i * w) = SKD_VM_REF(T, SKD_VM_AT(2)); \
		} \
		SKD_VM_NEXT(3); \
	} \
	SKD_VM_CHECKED(splat_##w##_##N, \
		for (SKDUint32 i = 0; i < N; i++) { \
			skd_vm_copy_initialized(vm, SKD_VM_AT(1) + i * w, SKD_VM_AT(2), w); \
		})

#define SKD_VM_SCALAR(w, T, IMM, LENGTH) \
	SKD_VM_HANDLER(move_imm_##w) { \
		SKD_VM_REF(T, SKD_VM_AT(1)).u = IMM; \
		SKD_VM_NEXT(LENGTH); \
	} \
	SKD_VM_CHECKED(move_imm_##w, skd_vm_initialize(vm, SKD_VM_AT(1), w);) \
	SKD_VM_HANDLER(select_##w) { \
		const SKDBool condition = SKD_VM_U32(SKD_VM_AT(2)) != 0; \
		SKD_VM_REF(T, SKD_VM_AT(1)) = SKD_VM_REF(T, SKD_VM_AT(condition ? 3 : 4)); \
		SKD_VM_NEXT(5); \
	} \
	SKD_VM_CHECKED(select_##w, \
		const SKDBool condition = SKD_VM_U32(SKD_VM_AT(2)) != 0; \
		skd_vm_check_init(vm, ip, fp, SKD_VM_AT(2), 4); \
		skd_vm_copy_initialized(vm, SKD_VM_AT(1), SKD_VM_AT(condition ? 3 : 4), w);) \
	SKD_VM_HANDLER(index_##w) { \
		const SKDUint64 index = SKD_VM_REF(T, SKD_VM_AT(1)).u; \
		const SKDUint64 length = SKD_VM_IMM64(3); \
		vm->index = SKD_MIN(index, length - 1) * ip[2]; \
		skd_vm_fault(vm, ip, fp, index >= length ? SKD_VM_FAULT(INDEX) : 0); \
		SKD_VM_NEXT(5); \
	} \
	SKD_VM_CHECKED(index_##w, skd_vm_check_init(vm, ip, fp, SKD_VM_AT(1), w);) \
	SKD_VM_SPLAT(w, T, 2) \
	SKD_VM_SPLAT(w, T, 3) \
	SKD_VM_SPLAT(w, T, 4)

SKD_VM_WIDTH(1, SKDWord8)
SKD_VM_WIDTH(2, SKDWord16)
SKD_VM_WIDTH(4, SKDWord32)
SKD_VM_WIDTH(8, SKDWord64)
SKD_VM_WIDTH(16, SKDUint128)
SKD_VM_SCALAR(1, SKDWord8, ip[2], 3)
SKD_VM_SCALAR(2, SKDWord16, ip[2], 3)
SKD_VM_SCALAR(4, SKDWord32, ip[2], 3)
SKD_VM_SCALAR(8, SKDWord64, SKD_VM_IMM64(2), 4)

#define SKD_VM_LANES(name, arity, first, rest, out, floats, bits) \
	SKD_VM_HANDLER(name) { \
		const SKDUint32 faults = skd_vm_alu_##name(ip[1], SKD_VM_AT(2), SKD_VM_AT(3), \
			SKD_VM_AT(arity > 1 ? 4 : 3), SKD_VM_AT(arity > 2 ? 5 : 3), \
			SKD_VM_AT(arity > 3 ? 6 : 3)) & SKD_VM_FAULTS_UNDEFINED; \
		if (faults) { \
			skd_vm_fault(vm, ip, fp, faults); \
		} \
		SKD_VM_NEXT(3 + arity); \
	} \
	SKD_VM_CHECKED(name, skd_vm_check_lanes(vm, ip, fp, arity, first, rest, out, floats, bits);)

#define SKD_VM_REST_LANES(N, M) N * (SKDUint32)sizeof(M)
#define SKD_VM_REST_REDUCE SKD_VM_REST_LANES
#define SKD_VM_REST_SCALE(N, M) N * 4u
#define SKD_VM_OUTS_LANES(N) N
#define SKD_VM_OUTS_SCALE(N) N
#define SKD_VM_OUTS_REDUCE(N) 1
#define SKD_VM_FLOATS_INT(slots) 0u
#define SKD_VM_FLOATS_BOOL(slots) 0u
#define SKD_VM_FLOATS_FLOAT(slots) SKD_VM_FLOATS_##slots
#define SKD_VM_FLOATS_LANES 15u
#define SKD_VM_FLOATS_REDUCE 15u
#define SKD_VM_FLOATS_SCALE 1u

#define SKD_VM_HANDLERS_N(N, suffix, M, F, C, TI, LOAD, STORE, name, lower, slots, family, \
                          result, arity, ...) \
	SKD_VM_LANES(lower##_##suffix##_##N, arity, N * (SKDUint32)sizeof(M), \
		SKD_VM_REST_##slots(N, M), \
		SKD_VM_OUTS_##slots(N) * (SKDUint32)sizeof(SKD_VM_##result##_TYPE(M)), \
		SKD_VM_FLOATS_##family(slots), (SKDUint32)sizeof(M) * 8)

#define SKD(name, lower, slots, family, ...) \
	SKD_VM_##family(SKD_VM_EACH, SKD_VM_HANDLERS_N, name, lower, slots, family, __VA_ARGS__)
#include "tab/vm.inl"

#define SKD_VM_HANDLE_CONVERT_N(N, name, FROM, TO, floats, ...) \
	SKD_VM_LANES(name##_##N, 1, N * (SKDUint32)sizeof(FROM), 0, N * (SKDUint32)sizeof(TO), \
		floats, (SKDUint32)sizeof(FROM) * 8)

#define SKD_VM_HANDLE_CONVERT(...) SKD_VM_EACH_LANES(SKD_VM_HANDLE_CONVERT_N, __VA_ARGS__)

SKD_VM_CONVERSIONS(SKD_VM_HANDLE_CONVERT)

#define SKD_VM_HANDLE_PRODUCT(suffix, M, ...) \
	SKD_VM_HANDLER(product_##suffix) { \
		skd_vm_alu_product_##suffix(ip[5], SKD_VM_AT(2), SKD_VM_AT(3), SKD_VM_AT(4)); \
		SKD_VM_NEXT(6); \
	} \
	SKD_VM_CHECKED(product_##suffix, skd_vm_check_product(vm, ip, fp, (SKDUint32)sizeof(M));)

SKD_VM_FLOAT(SKD_VM_HANDLE_PRODUCT, 0)

#define SKD_VM_HANDLES(x, checked) skd_vm_op_##x##checked, skd_vm_op_##x,
#define SKD_VM_HANDLES_ROW(x) x##_checked, x,

const SKDVMHandler SKD_VM_TABLE[2 * SKD_VM_OP_COUNT] = {
#define SKD(name, lower, slots, family, ...) \
	SKD_VM_ENTRIES_##slots(SKD_VM_HANDLES, SKD_VM_HANDLES_ROW, skd_vm_op_, lower, family, slots)
#include "tab/vm.inl"
};

void skd_vm_init(SKDVM* vm, SKDBytes memory, SKDBitset initialized, SKDUint64 steps) {
	skd_memory_fill(vm, 0, sizeof *vm);
	vm->memory = memory;
	vm->initialized = initialized;
	vm->unchecked = initialized.size == 0;
	vm->steps = steps;
}

SKDStatus skd_vm_run(SKDVM* vm, SKDUint64 entry) {
	const SKDUint32* ip = SKD_VM_TEXT + entry / 4;
	vm->from = ip;
	vm->faults = 0;
	vm->frames = 0;
	vm->snapshot.ip = vm->snapshot.power = vm->snapshot.left = vm->snapshot.witness = 0;
#ifdef SKD_VM_MUSTTAIL
	return SKD_VM_DISPATCH(ip)(vm, ip, vm->fp);
#else
	while (ip) {
		ip = SKD_VM_DISPATCH(ip)(vm, ip, vm->fp);
	}
	return vm->status;
#endif
}

SKDBool skd_vm_load_value(const SKDVM* vm, const SKDType* type, const SKDUint8* at,
                          SKDUint64* values, SKDLength* i)
{
	const SKDType* const under = skd_type_underlying(type);
	if (under->kind == SKD_TYPE_KIND_SCALAR) {
		const SKDScalarType scalar = skd_type_scalar_of(under);
		const SKDUint32 bytes = scalar.bits / 8;
		values[(*i)++] = skd_const_decode(scalar, skd_const_load_bits(at, bytes));
		return vm->initialized.size == 0 || skd_vm_initialized(vm, at, bytes);
	}
	for (SKDLength n = skd_type_length(under), k = 0; k < n; k++) {
		const SKDUint8* const part = at + skd_layout_offset(under, k);
		if (!skd_vm_load_value(vm, skd_type_member(under, k), part, values, i)) {
			return false;
		}
	}
	return true;
}
