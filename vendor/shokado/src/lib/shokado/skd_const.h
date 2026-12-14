#ifndef SKD_CONST_H
#define SKD_CONST_H

#include "skd_type.h"

SKD_EXTERN_C_BEGIN

typedef struct SKDConst SKDConst;

enum SKDOperator {
#define SKD(name, text, ...) SKD_OPERATOR_##name,
#include "tab/operator.inl"
};
typedef enum SKDOperator SKDOperator;

typedef struct SKDOperatorRow SKDOperatorRow;

struct SKDOperatorRow {
	SKDString name;
	SKDUint8  kinds;
	SKDBool   enums;
	SKDBool   matrices;
};

struct SKDConst {
	const SKDType* type;
	SKDLanes       values;
};

SKD_API const SKDOperatorRow* skd_operator_row(SKDOperator op);

// Radix accepting any literal prefix: 0b, 0o, 0x, or none.
#define SKD_CONST_RADIX_ANY 0u

// Integer literal parser. False on mismatched radix, invalid digit, no digits, or overflow.
SKD_API SKDBool skd_const_parse_integer(SKDString text, SKDUint32 radix, SKDUint64* value);
// Real literal parser, rounding to nearest into bits of type. Prefixed literals parse as integers.
// False on malformed text.
SKD_API SKDBool skd_const_parse(SKDString text, SKDUint32 radix, const SKDType* type,
                                SKDUint64* bits);
// Real literal truncated toward zero to integer magnitude. False when out of range.
SKD_API SKDBool skd_const_truncate(SKDString text, SKDBool negate, SKDUint64* magnitude);

SKD_API SKDLength skd_const_offset(const SKDType* type, SKDLength index);

SKD_INLINE SKDBool skd_const_floating(const SKDType* param) {
	return skd_type_kinds(param) == 1u << SKD_SCALAR_KIND_FLOAT;
}

SKD_INLINE SKDBool skd_const_bounded(const SKDType* type) {
	return !skd_type_has_handles(type) && skd_type_nodes(type) <= SKD_CONST_LIMIT;
}

SKD_INLINE SKDLength skd_const_count(const SKDType* type) {
	return (SKDLength)skd_type_leaves(type);
}

SKD_INLINE SKDUint64 skd_const_lane(const SKDConst* constant, SKDLength index) {
	return skd_slice_load(constant->values, skd_slice_length(constant->values) == 1 ? 0 : index);
}

SKD_API SKDBool skd_const_init(SKDContext* ctx, SKDConst* constant, const SKDAllocator* allocator,
                               const SKDType* type);
SKD_API SKDLength skd_const_copy(SKDConst* out, SKDLength offset, const SKDConst* in);
SKD_API SKDUint64 skd_const_normalize(const SKDType* type, SKDUint64 value);
SKD_API SKDUint64 skd_const_round(const SKDType* type, SKDUint64 lane);
SKD_API SKDUint64 skd_const_real(const SKDType* type, SKDFloat64 value);
SKD_API SKDUint64 skd_const_number(const SKDType* type, SKDSint64 number);
SKD_API SKDUint64 skd_const_instantiate(SKDUint64 generic, const SKDType* param,
                                        const SKDType* type);

SKD_API SKDStatus skd_const_lookup(SKDContext* ctx, const SKDAllocator* allocator,
                                   const SKDConst* table, const SKDConst* key, SKDConst* result,
                                   SKDString* error);
SKD_API SKDBool skd_const_swizzle(SKDContext* ctx, const SKDAllocator* allocator,
                                  const SKDConst* base, SKDString components, const SKDType* type,
                                  SKDConst* result);

SKD_API SKDUint64 skd_const_pack(SKDUint64 single, SKDUint64 half);
SKD_API SKDUint64 skd_const_encode(SKDScalarType scalar, SKDUint64 value);
SKD_API SKDUint64 skd_const_decode(SKDScalarType scalar, SKDUint64 bits);
SKD_API void skd_const_store(const SKDType* type, SKDUint8* at, const SKDUint64* lanes,
                             SKDLength* i);
void skd_const_load(const SKDType* type, const SKDUint8* at, SKDUint64* lanes, SKDLength* i);

SKD_INLINE void skd_const_store_bits(void* at, SKDUint32 bytes, SKDUint64 bits) {
	switch (bytes) {
	case 1:  ((SKDWord8*)at)->u = (SKDUint8)bits;   return;
	case 2:  ((SKDWord16*)at)->u = (SKDUint16)bits; return;
	case 4:  ((SKDWord32*)at)->u = (SKDUint32)bits; return;
	default: ((SKDWord64*)at)->u = bits;            return;
	}
}

SKD_INLINE SKDUint64 skd_const_load_bits(const void* at, SKDUint32 bytes) {
	switch (bytes) {
	case 1:  return ((const SKDWord8*)at)->u;
	case 2:  return ((const SKDWord16*)at)->u;
	case 4:  return ((const SKDWord32*)at)->u;
	default: return ((const SKDWord64*)at)->u;
	}
}

SKD_EXTERN_C_END

#endif
