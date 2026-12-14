#ifndef SKD_HASH_H
#define SKD_HASH_H

#include "skd_common.h"

SKD_EXTERN_C_BEGIN

typedef struct SKDHashSeed  SKDHashSeed;
typedef struct SKDDigest    SKDDigest;
typedef struct SKDHashState SKDHashState;
typedef struct SKDStream    SKDStream;

#define SKD_HASH_SEED 0xcbf29ce484222325ull

struct SKDHashSeed {
	SKDUint64 k0;
	SKDUint64 k1;
};

// Digest of any hash kind. SHA-256 fills all 32 bytes, MD5 and DXBC the first 16 with zeros after.
// Source files in the IR are identified by the SHA-256 of their text. Metal libraries contain the
// SHA-256 of every module, and DXIL containers the MD5 of their bitcode and a DXBC checksum.
struct SKDDigest {
	SKDUint8 bytes[32];
};

enum SKDHashKind {
	SKD_HASH_MD5,
	SKD_HASH_SHA256,
	SKD_HASH_DXBC // Identical to MD5 except finalization uses a different padding scheme
};
typedef enum SKDHashKind SKDHashKind;

// Incremental MD5 or SHA-256 state.
struct SKDHashState {
	SKDHashKind kind;
	SKDUint32   state[8];
	SKDUint8    block[64];
	SKDUint64   length; // bytes fed so far
};

SKD_API void skd_hash_begin(SKDHashState* hash, SKDHashKind kind);
SKD_API void skd_hash_update(SKDHashState* hash, const void* data, SKDLength length);
SKD_API void skd_hash_stream(SKDHashState* hash, SKDStream* stream, SKDOffset from, SKDOffset to);
SKD_API SKDDigest skd_hash_final(SKDHashState* hash);

SKD_API SKDUint64 skd_hash_bytes(SKDUint64 hash, const void* data, SKDLength length);

SKD_INLINE SKDUint64 skd_hash_u8(SKDUint64 hash, SKDUint8 value) {
	return (hash ^ value) * 0x100000001b3ull;
}

SKD_INLINE SKDUint64 skd_hash_u16(SKDUint64 hash, SKDUint16 value) {
	return skd_hash_u8(skd_hash_u8(hash, value), value >> 8);
}

SKD_INLINE SKDUint64 skd_hash_u32(SKDUint64 hash, SKDUint32 value) {
	return skd_hash_u16(skd_hash_u16(hash, value), value >> 16);
}

SKD_INLINE SKDUint64 skd_hash_u64(SKDUint64 hash, SKDUint64 value) {
	return skd_hash_u32(skd_hash_u32(hash, value), value >> 32);
}

SKD_INLINE SKDUint64 skd_hash_string(SKDUint64 hash, SKDString string) {
	return skd_hash_bytes(hash, skd_slice_data(string), skd_string_length(string));
}

SKD_INLINE SKDUint64 skd_hash_key(const void* pointer) {
	return (SKDUint64)(SKDAddress)pointer;
}

SKD_INLINE SKDUint64 skd_hash_pointer(SKDUint64 hash, const void* pointer) {
	return skd_hash_u64(hash, skd_hash_key(pointer));
}

SKD_EXTERN_C_END

#endif
