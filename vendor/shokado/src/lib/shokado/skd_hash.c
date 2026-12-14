#include "skd_hash.h"
#include "skd_stream.h"
#include "skd_system.h"

static const SKDUint32 SKD_SHA256_START[8] = {
	0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19
};

static const SKDUint32 SKD_SHA256_ROUNDS[64] = {
	0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
	0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
	0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
	0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
	0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
	0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
	0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
	0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
};

static SKDUint32 skd_sha256_rotate(SKDUint32 value, SKDUint32 by) {
	return value >> by | value << (32 - by);
}

static SKDUint32 skd_sha256_sum0(SKDUint32 a) {
	return skd_sha256_rotate(a, 2) ^ skd_sha256_rotate(a, 13) ^ skd_sha256_rotate(a, 22);
}

static SKDUint32 skd_sha256_sum1(SKDUint32 e) {
	return skd_sha256_rotate(e, 6) ^ skd_sha256_rotate(e, 11) ^ skd_sha256_rotate(e, 25);
}

static SKDUint32 skd_sha256_load(const SKDUint8* word) {
	return (SKDUint32)word[0] << 24 | (SKDUint32)word[1] << 16 | (SKDUint32)word[2] << 8 | word[3];
}

static void skd_sha256_expand(SKDUint32* w, SKDUint32 i) {
	const SKDUint32 a = w[(i + 1) & 15];
	const SKDUint32 b = w[(i + 14) & 15];
	w[i & 15] += (skd_sha256_rotate(a, 7) ^ skd_sha256_rotate(a, 18) ^ a >> 3) + w[(i + 9) & 15]
	           + (skd_sha256_rotate(b, 17) ^ skd_sha256_rotate(b, 19) ^ b >> 10);
}

#define SKD_SHA256_ROUND(a, b, c, d, e, f, g, h, i) \
	do { \
		const SKDUint32 t1 = (h) + skd_sha256_sum1(e) + ((g) ^ ((e) & ((f) ^ (g)))) \
		                   + SKD_SHA256_ROUNDS[i] + w[(i) & 15]; \
		(d) += t1; \
		(h) = t1 + skd_sha256_sum0(a) + (((a) & (b)) | ((c) & ((a) | (b)))); \
	} while (0)

static void skd_sha256_compress(SKDUint32* state, const SKDUint8* blocks, SKDLength count) {
	for (; count != 0; count--, blocks += 64) {
		SKDUint32 w[16];
		SKDUint32 a = state[0], b = state[1], c = state[2], d = state[3];
		SKDUint32 e = state[4], f = state[5], g = state[6], h = state[7];
		for (SKDUint32 i = 0; i < 16; i++) {
			w[i] = skd_sha256_load(blocks + i * 4);
		}
		for (SKDUint32 i = 0; i < 64; i += 8) {
			if (i >= 16) {
				for (SKDUint32 j = 0; j < 8; j++) {
					skd_sha256_expand(w, i + j);
				}
			}
			SKD_SHA256_ROUND(a, b, c, d, e, f, g, h, i);
			SKD_SHA256_ROUND(h, a, b, c, d, e, f, g, i + 1);
			SKD_SHA256_ROUND(g, h, a, b, c, d, e, f, i + 2);
			SKD_SHA256_ROUND(f, g, h, a, b, c, d, e, i + 3);
			SKD_SHA256_ROUND(e, f, g, h, a, b, c, d, i + 4);
			SKD_SHA256_ROUND(d, e, f, g, h, a, b, c, i + 5);
			SKD_SHA256_ROUND(c, d, e, f, g, h, a, b, i + 6);
			SKD_SHA256_ROUND(b, c, d, e, f, g, h, a, i + 7);
		}
		state[0] += a;
		state[1] += b;
		state[2] += c;
		state[3] += d;
		state[4] += e;
		state[5] += f;
		state[6] += g;
		state[7] += h;
	}
}

static const SKDUint32 SKD_MD5_START[8] = {
	0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476
};
static const SKDUint32 SKD_MD5_ROUNDS[64] = {
	0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
	0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
	0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
	0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
	0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
	0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
	0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
	0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391
};

static const SKDUint8 SKD_MD5_SHIFTS[16] = {
	7, 12, 17, 22, 5, 9, 14, 20, 4, 11, 16, 23, 6, 10, 15, 21
};

static void skd_md5_block(SKDUint32* state, const SKDUint8* block) {
	SKDUint32 w[16];
	SKDUint32 v[4];
	for (SKDUint32 i = 0; i < 16; i++) {
		const SKDUint8* const word = block + i * 4;
		w[i] = word[0] | (SKDUint32)word[1] << 8 | (SKDUint32)word[2] << 16 | (SKDUint32)word[3] << 24;
	}
	skd_memory_copy(v, state, sizeof v);
	for (SKDUint32 i = 0; i < 64; i++) {
		const SKDUint32 round = i / 16;
		SKDUint32 f, g;
		if (round == 0) {
			f = (v[1] & v[2]) | (~v[1] & v[3]);
			g = i;
		} else if (round == 1) {
			f = (v[3] & v[1]) | (~v[3] & v[2]);
			g = (5 * i + 1) % 16;
		} else if (round == 2) {
			f = v[1] ^ v[2] ^ v[3];
			g = (3 * i + 5) % 16;
		} else {
			f = v[2] ^ (v[1] | ~v[3]);
			g = 7 * i % 16;
		}
		const SKDUint32 sum = f + v[0] + SKD_MD5_ROUNDS[i] + w[g];
		const SKDUint32 by = SKD_MD5_SHIFTS[round * 4 + i % 4];
		v[0] = v[3];
		v[3] = v[2];
		v[2] = v[1];
		v[1] += sum << by | sum >> (32 - by);
	}
	for (SKDUint32 i = 0; i < 4; i++) {
		state[i] += v[i];
	}
}

void skd_hash_begin(SKDHashState* hash, SKDHashKind kind) {
	const SKDUint32* const start = kind == SKD_HASH_SHA256 ? SKD_SHA256_START : SKD_MD5_START;
	skd_memory_fill(hash, 0, sizeof *hash);
	hash->kind = kind;
	skd_memory_copy(hash->state, start, sizeof hash->state);
}

static void skd_hash_compress(SKDHashState* hash, const SKDUint8* blocks, SKDLength count) {
	if (hash->kind == SKD_HASH_SHA256) {
		skd_sha256_compress(hash->state, blocks, count);
		return;
	}
	for (; count != 0; count--, blocks += 64) {
		skd_md5_block(hash->state, blocks);
	}
}

void skd_hash_update(SKDHashState* hash, const void* data, SKDLength length) {
	const SKDUint8* bytes = (const SKDUint8*)data;
	const SKDLength used = (SKDLength)(hash->length % 64);
	hash->length += length;
	if (used != 0) {
		const SKDLength take = SKD_MIN(length, 64 - used);
		skd_memory_copy(hash->block + used, bytes, take);
		bytes += take;
		length -= take;
		if (used + take != 64) {
			return;
		}
		skd_hash_compress(hash, hash->block, 1);
	}
	skd_hash_compress(hash, bytes, length / 64);
	skd_memory_copy(hash->block, bytes + length / 64 * 64, length % 64);
}

void skd_hash_stream(SKDHashState* hash, SKDStream* stream, SKDOffset from, SKDOffset to) {
	SKDUint8 chunk[256];
	for (SKDOffset at = from; at < to;) {
		if (skd_stream_status(stream) != SKD_STATUS_OK) {
			return;
		}
		const SKDUint64 take = SKD_MIN(sizeof chunk, to - at);
		skd_stream_read_exact_at(stream, at, chunk, take);
		skd_hash_update(hash, chunk, take);
		at += take;
	}
}

static void skd_hash_put(SKDUint8* bytes, SKDUint32 value) {
	for (SKDUint32 i = 0; i < 4; i++) {
		bytes[i] = (SKDUint8)(value >> (i * 8));
	}
}

// Pad with a one bit and zeros to one or two last blocks, the last ending with the length in bits,
// big-endian for SHA-256 and little-endian for MD5. DXBC starts the last block with the length in
// bits instead and ends it with twice the length plus one.
SKDDigest skd_hash_final(SKDHashState* hash) {
	const SKDBool dxbc = hash->kind == SKD_HASH_DXBC;
	const SKDBool sha = hash->kind == SKD_HASH_SHA256;
	const SKDUint64 bits = hash->length * 8;
	const SKDUint32 left = (SKDUint32)(hash->length % 64);
	const SKDUint32 end = left < 56 ? 64 : 128;
	const SKDUint32 at = dxbc && end == 64 ? 4 : 0;
	SKDUint8 last[128];
	SKDDigest digest;
	skd_memory_fill(last, 0, sizeof last);
	skd_memory_copy(last + at, hash->block, left);
	last[at + left] = 0x80;
	if (dxbc) {
		skd_hash_put(last + end - 64, (SKDUint32)bits);
		skd_hash_put(last + end - 4, (SKDUint32)hash->length << 1 | 1);
	} else {
		for (SKDUint32 i = 0; i < 8; i++) {
			last[end - 8 + i] = (SKDUint8)(bits >> (sha ? 56 - i * 8 : i * 8));
		}
	}
	skd_hash_compress(hash, last, end / 64);
	skd_memory_fill(&digest, 0, sizeof digest);
	for (SKDUint32 n = sha ? 32 : 16, i = 0; i < n; i++) {
		digest.bytes[i] = (SKDUint8)(hash->state[i / 4] >> (sha ? 24 - i % 4 * 8 : i % 4 * 8));
	}
	return digest;
}

SKDUint64 skd_hash_bytes(SKDUint64 hash, const void* data, SKDLength length) {
	for (SKDLength i = 0; i < length; i++) {
		hash = skd_hash_u8(hash, ((const SKDUint8*)data)[i]);
	}
	return hash;
}
