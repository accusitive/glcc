#include "skd_type.h"
#include "skd_context.h"
#include "skd_fmt.h"
#include "skd_system.h"
#include "skd_stream.h"
#include "skd_math.h"

typedef struct SKDTypeScalarEntry SKDTypeScalarEntry;

struct SKDTypeScalarEntry {
	SKDString      name;
	const SKDType* type;
};

#define SKD_TYPE_BITS_LOG2(bits) (((bits) >= 16) + ((bits) >= 32) + ((bits) >= 64))
#define SKD_TYPE_SCALAR_ALIGN(kind, bits) \
	((SKDUint8)(SKD_TYPE_BITS_LOG2(bits) \
	          | ((SKD_SCALAR_KIND_##kind == SKD_SCALAR_KIND_BOOL ? 0 : SKD_TYPE_BITS_LOG2(bits)) \
	             << SKD_TYPE_NATURAL_SHIFT)))
#define SKD_TYPE_BASE_FLAGS(bits, heap, depth) \
	((SKDUint16)((bits) | ((heap) << SKD_TYPE_HEAP_SHIFT) | ((depth) << SKD_TYPE_DEPTH_SHIFT)))

#define SKD(name, text, kind, bits, ...) \
	const SKDTypeScalar SKD_TYPE_##name##_ = { \
		{ SKD_TYPE_KIND_SCALAR, SKD_TYPE_SCALAR_ALIGN(kind, bits), \
		  SKD_TYPE_BASE_FLAGS(SKD_TYPE_TEXELS, 0, 1), (bits) / 8 }, \
		{ SKD_SCALAR_KIND_##kind, bits } \
	};
#include "tab/scalar.inl"

#undef SKD_TYPE_SCALAR_ALIGN
#undef SKD_TYPE_BITS_LOG2

const SKDTypeTuple SKD_TYPE_VOID_ = {
	{ SKD_TYPE_KIND_TUPLE, 0, SKD_TYPE_BASE_FLAGS(SKD_TYPE_TEXELS, 0, 1), 0 }, 0
};

const SKDType SKD_TYPE_SAMPLER = {
	SKD_TYPE_KIND_SAMPLER, 3,
	SKD_TYPE_BASE_FLAGS(SKD_TYPE_HANDLES | SKD_TYPE_TEXELS, 2, 1), 8
};

const SKDType SKD_TYPE_POISON = {
	SKD_TYPE_KIND_POISON, 0, SKD_TYPE_BASE_FLAGS(SKD_TYPE_TEXELS, 0, 1), 0
};

const SKDType SKD_TYPE_UNRESOLVED = {
	SKD_TYPE_KIND_POISON, 0, SKD_TYPE_BASE_FLAGS(SKD_TYPE_TEXELS, 0, 1), 0
};

static const SKDTypeSpace SKD_TYPE_SPACE_BUILTINS[] = {
#define SKD(name, ...) \
	{ { SKD_TYPE_KIND_SPACE, 0, SKD_TYPE_BASE_FLAGS(SKD_TYPE_TEXELS, 0, 1), 0 }, SKD_SPACE_##name },
#include "tab/space.inl"
};

#undef SKD_TYPE_BASE_FLAGS

static const SKDTypeScalarEntry SKD_TYPE_SCALARS[] = {
#define SKD(name, text, ...) { SKD_STRING_INIT(#text), &SKD_TYPE_##name##_.base },
#include "tab/scalar.inl"
};

enum SKDTypeRow {
#define SKD(name, ...) SKD_TYPE_ROW_##name,
#include "tab/scalar.inl"
};

#define SKD_TYPE_ROW_KEY(kind, bits) ((SKDUint64)(bits) << 32 | (kind))
#define SKD_TYPE_SPACE_BIT(space)    (1u << SKD_SPACE_##space)
#define SKD_TYPE_SCALAR_FORM         1u
#define SKD_TYPE_VECTOR_FORM         2u

static const struct {
	SKDString name;
	SKDUint8  kinds;
	SKDUint8  forms;
	SKDUint8  spaces;
} SKD_TYPE_BOUNDS[] = {
#define SKD(name, text, bools, sints, uints, floats, scalar, vector, thread, workgroup, storage, \
            constant, image) \
	{ SKD_STRING_INIT(text), \
	  bools * SKD_KINDS_BOOL | sints * SKD_KINDS_SINT \
	  | uints * SKD_KINDS_UINT | floats * SKD_KINDS_FLOAT, \
	  scalar * SKD_TYPE_SCALAR_FORM | vector * SKD_TYPE_VECTOR_FORM, \
	  thread * SKD_TYPE_SPACE_BIT(THREAD) | workgroup * SKD_TYPE_SPACE_BIT(WORKGROUP) \
	  | storage * SKD_TYPE_SPACE_BIT(STORAGE) | constant * SKD_TYPE_SPACE_BIT(CONSTANT) \
	  | image * SKD_TYPE_SPACE_BIT(IMAGE) },
#include "tab/bound.inl"
};

#define ANY SKD_TYPE_ANY_COUNT
#define ALL 0xffffffffu
#define K(kind) (1u << SKD_TYPE_KIND_##kind)
#define S(kind) (1u << SKD_SCALAR_KIND_##kind)

const SKDTypeKindRow SKD_TYPE_KINDS[] = {
#define SKD(name, text, ir, least, most, args, low, high, first, lanes, nominal, aggregate) \
	{ SKD_STRING_INIT(text), ir, least, most, args, low, high, first, lanes, nominal, aggregate },
#include "tab/type_kind.inl"
};

#undef S
#undef K
#undef ALL
#undef ANY

const SKDImageDimensionRow SKD_IMAGE_DIMENSIONS[] = {
#define SKD(name, dimensions, coordinates, sizes, layer_lane, layered, multisampled, flat, sparse, \
            fetch) \
	{ dimensions, coordinates, sizes, layer_lane, layered, multisampled, flat, sparse, fetch },
#include "tab/image_dimension.inl"
};

static const SKDString SKD_TYPE_IMAGE_NAMES[] = {
#define SKD(name, text) SKD_STRING_INIT(text),
#include "tab/image_kind.inl"
};

static const SKDString SKD_TYPE_SPACES[] = {
#define SKD(name, text, ...) SKD_STRING_INIT(text),
#include "tab/space.inl"
};

static SKDUint8 skd_type_log2(SKDUint32 value) {
	SKDUint8 n = 0;
	while (n < 15 && (1u << n) < value) {
		n++;
	}
	return n;
}

static SKDUint8 skd_type_pack_align(SKDUint32 align, SKDUint32 natural) {
	return (SKDUint8)(skd_type_log2(align) | (skd_type_log2(natural) << SKD_TYPE_NATURAL_SHIFT));
}

static SKDUint16 skd_type_pack_flags(SKDUint32 bits, SKDUint8 heap, SKDUint32 depth) {
	const SKDUint32 capped = SKD_MIN(depth, SKD_TYPE_DEPTH + 1u);
	return (SKDUint16)((bits & 0x803fu)
	                 | ((SKDUint32)(heap & SKD_TYPE_HEAP_MASK) << SKD_TYPE_HEAP_SHIFT)
	                 | (capped << SKD_TYPE_DEPTH_SHIFT));
}

static SKDUint32 skd_type_saturate(SKDUint64 a, SKDUint64 b, SKDBool product) {
	const SKDUint64 most = 0xffffffffu;
	const SKDUint64 value = product
		? (b != 0 && a > most / b ? most : a * b)
		: a + b;
	return (SKDUint32)SKD_MIN(value, most);
}

SKDLength skd_type_header_size(SKDTypeKind kind) {
	switch (kind) {
	case SKD_TYPE_KIND_SCALAR:    return sizeof(SKDTypeScalar);
	case SKD_TYPE_KIND_SPACE:     return sizeof(SKDTypeSpace);
	case SKD_TYPE_KIND_REF: return sizeof(SKDTypeRef);
	case SKD_TYPE_KIND_VECTOR: case SKD_TYPE_KIND_MATRIX:
	case SKD_TYPE_KIND_ARRAY:     return sizeof(SKDTypeCounted);
	case SKD_TYPE_KIND_TABLE:     return sizeof(SKDTypeKeyed);
	case SKD_TYPE_KIND_IMAGE:     return sizeof(SKDTypeImage);
	case SKD_TYPE_KIND_TUPLE:     return sizeof(SKDTypeTuple);
	case SKD_TYPE_KIND_PARAM:     return sizeof(SKDTypeParam);
	case SKD_TYPE_KIND_FN:  return sizeof(SKDTypeFn);
	case SKD_TYPE_KIND_SIG: return sizeof(SKDTypeSig);
	case SKD_TYPE_KIND_STRUCT:    return sizeof(SKDTypeStruct);
	case SKD_TYPE_KIND_ENUM:      return sizeof(SKDTypeEnum);
	case SKD_TYPE_KIND_DOMAIN:    return sizeof(SKDTypeDomain);
	default:                      return sizeof(SKDType);
	}
}

SKDBool skd_type_checked_size(const SKDType* type, SKDLength limit, SKDLength* size) {
	SKDLength total = skd_type_header_size((SKDTypeKind)type->kind);
	SKDLength count = 0;
	SKDLength elem = 1;
	SKDLength align = 1;
	switch (type->kind) {
	case SKD_TYPE_KIND_TUPLE:
		count = ((const SKDTypeTuple*)type)->n_elems;
		elem = sizeof(const SKDType*);
		align = SKD_ALIGNOF(const SKDType*);
		break;
	case SKD_TYPE_KIND_PARAM:
		count = ((const SKDTypeParam*)type)->n_values;
		elem = sizeof(SKDRange);
		align = SKD_ALIGNOF(SKDRange);
		break;
	case SKD_TYPE_KIND_FN:
		count = ((const SKDTypeFn*)type)->n_args;
		elem = sizeof(SKDArg);
		align = SKD_ALIGNOF(SKDArg);
		break;
	case SKD_TYPE_KIND_STRUCT:
		count = ((const SKDTypeStruct*)type)->n_fields;
		elem = sizeof(SKDTypeField);
		align = SKD_ALIGNOF(SKDTypeField);
		break;
	case SKD_TYPE_KIND_ENUM:
		count = ((const SKDTypeEnum*)type)->n_enums;
		elem = sizeof(SKDEnumerator);
		align = SKD_ALIGNOF(SKDEnumerator);
		break;
	case SKD_TYPE_KIND_DOMAIN:
		count = ((const SKDTypeDomain*)type)->n_ranges;
		elem = sizeof(SKDTypeRange);
		align = SKD_ALIGNOF(SKDTypeRange);
		break;
	default:
		break;
	}
	total = SKD_ALIGN(total, align);
	if (total > limit || count > (limit - total) / elem) {
		return false;
	}
	*size = total + count * elem;
	return true;
}

SKDLength skd_type_byte_size(const SKDType* type) {
	SKDLength size = 0;
	skd_type_checked_size(type, ~(SKDLength)0, &size);
	return size;
}

SKDLength skd_type_part_count_(const SKDType* type) {
	switch (type->kind) {
	case SKD_TYPE_KIND_VECTOR: case SKD_TYPE_KIND_MATRIX: case SKD_TYPE_KIND_ARRAY:
	case SKD_TYPE_KIND_ENUM:   case SKD_TYPE_KIND_DOMAIN: case SKD_TYPE_KIND_FN:
	case SKD_TYPE_KIND_IMAGE:
		return 1;
	case SKD_TYPE_KIND_TABLE: case SKD_TYPE_KIND_REF:
		return 2;
	case SKD_TYPE_KIND_STRUCT: return skd_type_as_struct(type)->n_fields;
	case SKD_TYPE_KIND_SIG:    return 1 + (SKDLength)skd_type_as_sig(type)->n_params;
	case SKD_TYPE_KIND_TUPLE:  return skd_type_as_tuple(type)->n_elems;
	case SKD_TYPE_KIND_PARAM:  return skd_type_as_param(type)->type ? 1 : 0;
	default:                   return 0;
	}
}

const SKDType* skd_type_part_(const SKDType* type, SKDLength index) {
	switch (type->kind) {
	case SKD_TYPE_KIND_VECTOR: case SKD_TYPE_KIND_MATRIX: case SKD_TYPE_KIND_ARRAY:
		return skd_type_as_counted(type)->elem;
	case SKD_TYPE_KIND_TABLE:  return skd_type_as_keyed(type)->parts[index];
	case SKD_TYPE_KIND_REF:    return skd_type_as_ref(type)->parts[index];
	case SKD_TYPE_KIND_ENUM:   return skd_type_as_enum(type)->underlying;
	case SKD_TYPE_KIND_DOMAIN: return skd_type_as_domain(type)->underlying;
	case SKD_TYPE_KIND_STRUCT: return skd_type_struct_fields(type)[index].type;
	case SKD_TYPE_KIND_SIG: {
		const SKDTypeSig* const s = skd_type_as_sig(type);
		return index == 0 ? s->result : s->params[index - 1];
	}
	case SKD_TYPE_KIND_FN:    return skd_type_as_fn(type)->signature;
	case SKD_TYPE_KIND_TUPLE: return skd_type_tuple_elems(type)[index];
	case SKD_TYPE_KIND_IMAGE: return skd_type_as_image(type)->texel;
	case SKD_TYPE_KIND_PARAM: return skd_type_as_param(type)->type;
	default:                  return SKD_NULLPTR;
	}
}

SKDArgs skd_type_generics_(const SKDType* type) {
	switch (type->kind) {
	case SKD_TYPE_KIND_STRUCT: {
		const SKDTypeStruct* const s = skd_type_as_struct(type);
		return skd_agg(SKDArgs){ s->args, s->n_args };
	}
	case SKD_TYPE_KIND_SIG: {
		const SKDTypeSig* const s = skd_type_as_sig(type);
		return skd_agg(SKDArgs){ s->generics, s->n_generics };
	}
	case SKD_TYPE_KIND_FN: return skd_type_fn_args(type);
	default:               return skd_agg(SKDArgs){ SKD_NULLPTR, 0 };
	}
}

SKDLength skd_type_arg_count_(const SKDType* type) {
	switch (type->kind) {
	case SKD_TYPE_KIND_STRUCT: return skd_type_as_struct(type)->n_args;
	case SKD_TYPE_KIND_SIG:    return skd_type_as_sig(type)->n_generics;
	case SKD_TYPE_KIND_FN:     return skd_type_as_fn(type)->n_args;
	case SKD_TYPE_KIND_VECTOR: case SKD_TYPE_KIND_MATRIX:
	case SKD_TYPE_KIND_ARRAY:     return 1;
	case SKD_TYPE_KIND_IMAGE:     return 2;
	default:                      return 0;
	}
}

SKDArg skd_type_arg_(const SKDType* type, SKDLength index) {
	switch (type->kind) {
	case SKD_TYPE_KIND_STRUCT: case SKD_TYPE_KIND_SIG: case SKD_TYPE_KIND_FN:
		return skd_slice_load(skd_type_generics_(type), index);
	case SKD_TYPE_KIND_VECTOR: case SKD_TYPE_KIND_MATRIX: case SKD_TYPE_KIND_ARRAY:
		return skd_type_count_arg(type);
	case SKD_TYPE_KIND_IMAGE:
		return skd_type_image_arg(type, index);
	default:
		return skd_arg_of(SKD_NULLPTR);
	}
}

typedef struct SKDTypeMemo SKDTypeMemo;
struct SKDTypeMemo {
	const SKDType* keys[256];
	SKDUint32      values[256];
};

static SKDBool skd_type_memo_find(const SKDTypeMemo* memo, const SKDType* key, SKDUint32* value) {
	const SKDLength start = (SKDLength)(((SKDUint64)(SKDAddress)key * 11400714819323198485ull) >> 56);
	for (SKDLength i = 0; i < 256; i++) {
		const SKDLength slot = (start + i) & 255u;
		if (!memo->keys[slot]) {
			return false;
		} else if (memo->keys[slot] == key) {
			*value = memo->values[slot];
			return true;
		}
	}
	return false;
}

static void skd_type_memo_put(SKDTypeMemo* memo, const SKDType* key, SKDUint32 value) {
	const SKDLength start = (SKDLength)(((SKDUint64)(SKDAddress)key * 11400714819323198485ull) >> 56);
	for (SKDLength i = 0; i < 256; i++) {
		const SKDLength slot = (start + i) & 255u;
		if (!memo->keys[slot] || memo->keys[slot] == key) {
			memo->keys[slot] = key;
			memo->values[slot] = value;
			return;
		}
	}
}

static SKDUint32 skd_type_contents_walk(SKDTypeMemo* memo, const SKDType* type) {
	SKDUint32 mask = 0;
	while (type) {
		mask |= 1u << (SKD_TYPE_CONTENT_KINDS + type->kind);
		switch (type->kind) {
		case SKD_TYPE_KIND_SCALAR: {
			const SKDScalarType s = skd_type_as_scalar(type)->scalar;
			return mask | s.bits | 1u << (SKD_TYPE_CONTENT_SCALARS + s.kind);
		}
		case SKD_TYPE_KIND_STRUCT: {
			SKDUint32 cached = 0;
			if (skd_type_memo_find(memo, type, &cached)) {
				return mask | cached;
			}
			const SKDTypeStruct* const s = skd_type_as_struct(type);
			const SKDTypeField* const fields = skd_type_struct_fields_(s);
			SKDUint32 inner = 1u << (SKD_TYPE_CONTENT_KINDS + SKD_TYPE_KIND_STRUCT);
			for (SKDLength i = 0; i < s->n_fields; i++) {
				inner |= skd_type_contents_walk(memo, fields[i].type);
			}
			skd_type_memo_put(memo, type, inner);
			return mask | inner;
		}
		case SKD_TYPE_KIND_VECTOR: case SKD_TYPE_KIND_MATRIX: case SKD_TYPE_KIND_ARRAY:
			type = skd_type_as_counted(type)->elem;
			break;
		case SKD_TYPE_KIND_TABLE:
			type = skd_type_as_keyed(type)->parts[1];
			break;
		case SKD_TYPE_KIND_ENUM:
			type = skd_type_as_enum(type)->underlying;
			break;
		case SKD_TYPE_KIND_DOMAIN:
			type = skd_type_as_domain(type)->underlying;
			break;
		default:
			return mask;
		}
	}
	return mask;
}

SKDUint32 skd_type_contents_(const SKDType* type) {
	SKDUint32 mask = 0;
	while (type) {
		mask |= 1u << (SKD_TYPE_CONTENT_KINDS + type->kind);
		switch (type->kind) {
		case SKD_TYPE_KIND_SCALAR: {
			const SKDScalarType s = skd_type_as_scalar(type)->scalar;
			return mask | s.bits | 1u << (SKD_TYPE_CONTENT_SCALARS + s.kind);
		}
		case SKD_TYPE_KIND_STRUCT: {
			SKDTypeMemo memo;
			skd_memory_fill(&memo, 0, sizeof memo);
			return mask | skd_type_contents_walk(&memo, type);
		}
		case SKD_TYPE_KIND_VECTOR: case SKD_TYPE_KIND_MATRIX: case SKD_TYPE_KIND_ARRAY:
			type = skd_type_as_counted(type)->elem;
			break;
		case SKD_TYPE_KIND_TABLE:
			type = skd_type_as_keyed(type)->parts[1];
			break;
		case SKD_TYPE_KIND_ENUM:
			type = skd_type_as_enum(type)->underlying;
			break;
		case SKD_TYPE_KIND_DOMAIN:
			type = skd_type_as_domain(type)->underlying;
			break;
		default:
			return mask;
		}
	}
	return mask;
}

static SKDUint32 skd_type_leaves_walk(SKDTypeMemo* memo, const SKDType* type) {
	SKDUint32 scale = 1;
	while (type) {
		switch (type->kind) {
		case SKD_TYPE_KIND_SCALAR: case SKD_TYPE_KIND_ENUM: case SKD_TYPE_KIND_DOMAIN:
		case SKD_TYPE_KIND_IMAGE:  case SKD_TYPE_KIND_SAMPLER: case SKD_TYPE_KIND_PARAM:
		case SKD_TYPE_KIND_INFER:
			return scale;
		case SKD_TYPE_KIND_STRUCT: {
			SKDUint32 cached = 0;
			if (!skd_type_memo_find(memo, type, &cached)) {
				const SKDTypeStruct* const s = skd_type_as_struct(type);
				const SKDTypeField* const fields = skd_type_struct_fields_(s);
				for (SKDLength i = 0; i < s->n_fields && cached < 0xffffffffu; i++) {
					cached = skd_type_saturate(cached, skd_type_leaves_walk(memo, fields[i].type), false);
				}
				skd_type_memo_put(memo, type, cached);
			}
			return skd_type_saturate(cached, scale, true);
		}
		case SKD_TYPE_KIND_VECTOR: case SKD_TYPE_KIND_MATRIX: case SKD_TYPE_KIND_ARRAY:
			scale = skd_type_saturate(scale, skd_type_length(type), true);
			type = skd_type_as_counted(type)->elem;
			break;
		case SKD_TYPE_KIND_TABLE:
			scale = skd_type_saturate(scale, skd_type_length(type), true);
			type = skd_type_as_keyed(type)->parts[1];
			break;
		default:
			return 0;
		}
	}
	return 0;
}

SKDUint32 skd_type_leaves_(const SKDType* type) {
	SKDUint32 scale = 1;
	while (type) {
		switch (type->kind) {
		case SKD_TYPE_KIND_SCALAR: case SKD_TYPE_KIND_ENUM: case SKD_TYPE_KIND_DOMAIN:
		case SKD_TYPE_KIND_IMAGE:  case SKD_TYPE_KIND_SAMPLER: case SKD_TYPE_KIND_PARAM:
		case SKD_TYPE_KIND_INFER:
			return scale;
		case SKD_TYPE_KIND_STRUCT: {
			SKDTypeMemo memo;
			skd_memory_fill(&memo, 0, sizeof memo);
			return skd_type_saturate(skd_type_leaves_walk(&memo, type), scale, true);
		}
		case SKD_TYPE_KIND_VECTOR: case SKD_TYPE_KIND_MATRIX: case SKD_TYPE_KIND_ARRAY:
			scale = skd_type_saturate(scale, skd_type_length(type), true);
			type = skd_type_as_counted(type)->elem;
			break;
		case SKD_TYPE_KIND_TABLE:
			scale = skd_type_saturate(scale, skd_type_length(type), true);
			type = skd_type_as_keyed(type)->parts[1];
			break;
		default:
			return 0;
		}
	}
	return 0;
}

static SKDUint32 skd_type_nodes_walk(SKDTypeMemo* memo, const SKDType* type) {
	switch (type->kind) {
	case SKD_TYPE_KIND_SCALAR: case SKD_TYPE_KIND_ENUM: case SKD_TYPE_KIND_DOMAIN:
	case SKD_TYPE_KIND_IMAGE:  case SKD_TYPE_KIND_SAMPLER: case SKD_TYPE_KIND_INFER:
		return 1;
	case SKD_TYPE_KIND_VECTOR: case SKD_TYPE_KIND_MATRIX:
		return skd_type_leaves_(type);
	case SKD_TYPE_KIND_STRUCT: {
		SKDUint32 cached = 0;
		if (!skd_type_memo_find(memo, type, &cached)) {
			const SKDTypeStruct* const s = skd_type_as_struct(type);
			const SKDTypeField* const fields = skd_type_struct_fields_(s);
			cached = 1;
			for (SKDLength i = 0; i < s->n_fields && cached < 0xffffffffu; i++) {
				cached = skd_type_saturate(cached, skd_type_nodes_walk(memo, fields[i].type), false);
			}
			skd_type_memo_put(memo, type, cached);
		}
		return cached;
	}
	case SKD_TYPE_KIND_ARRAY: case SKD_TYPE_KIND_TABLE: {
		const SKDUint64 length = skd_type_length(type);
		if (length == 0) {
			return 0xffffffffu;
		}
		const SKDUint32 inner = skd_type_nodes_walk(memo, skd_type_elem(type));
		return skd_type_saturate(inner + 1ull, length, true);
	}
	default:
		return 0xffffffffu;
	}
}

SKDUint32 skd_type_nodes_(const SKDType* type) {
	switch (type->kind) {
	case SKD_TYPE_KIND_SCALAR: case SKD_TYPE_KIND_ENUM: case SKD_TYPE_KIND_DOMAIN:
	case SKD_TYPE_KIND_IMAGE:  case SKD_TYPE_KIND_SAMPLER: case SKD_TYPE_KIND_INFER:
		return 1;
	case SKD_TYPE_KIND_VECTOR: case SKD_TYPE_KIND_MATRIX:
		return skd_type_leaves_(type);
	case SKD_TYPE_KIND_STRUCT: case SKD_TYPE_KIND_ARRAY: case SKD_TYPE_KIND_TABLE: {
		SKDTypeMemo memo;
		skd_memory_fill(&memo, 0, sizeof memo);
		return skd_type_nodes_walk(&memo, type);
	}
	default:
		return 0xffffffffu;
	}
}

SKDBool skd_type_component(const SKDType* type, SKDScalarType* scalar) {
	switch (type->kind) {
	case SKD_TYPE_KIND_SCALAR: *scalar = skd_type_as_scalar(type)->scalar; return true;
	case SKD_TYPE_KIND_VECTOR: case SKD_TYPE_KIND_MATRIX:
		return skd_type_component(skd_type_as_counted(type)->elem, scalar);
	default: return false;
	}
}

SKDScalarType skd_type_scalar_of(const SKDType* type) {
	SKDScalarType scalar = skd_type_scalar_make(SKD_SCALAR_KIND_SINT, 32);
	skd_type_component(skd_type_underlying_(type), &scalar);
	return scalar;
}

SKDLength skd_type_length(const SKDType* type) {
	switch (type->kind) {
	case SKD_TYPE_KIND_VECTOR: case SKD_TYPE_KIND_MATRIX: case SKD_TYPE_KIND_ARRAY: {
		const SKDTypeCounted* const c = skd_type_as_counted(type);
		return c->param ? 0 : (SKDLength)c->count;
	}
	case SKD_TYPE_KIND_TABLE:  return (SKDLength)skd_type_key_count(skd_type_key(type));
	case SKD_TYPE_KIND_STRUCT: return skd_type_as_struct(type)->n_fields;
	case SKD_TYPE_KIND_TUPLE:  return skd_type_as_tuple(type)->n_elems;
	default: return 0;
	}
}

const SKDType* skd_type_elem(const SKDType* type) {
	return skd_type_is_sequence_(type) ? skd_type_member(type, 0) : SKD_NULLPTR;
}

const SKDType* skd_type_member(const SKDType* type, SKDLength index) {
	switch (type->kind) {
	case SKD_TYPE_KIND_VECTOR: case SKD_TYPE_KIND_MATRIX: case SKD_TYPE_KIND_ARRAY:
		return skd_type_as_counted(type)->elem;
	case SKD_TYPE_KIND_TABLE:  return skd_type_as_keyed(type)->parts[1];
	case SKD_TYPE_KIND_STRUCT: return skd_type_struct_fields(type)[index].type;
	case SKD_TYPE_KIND_TUPLE:  return skd_type_tuple_elems(type)[index];
	default: return SKD_NULLPTR;
	}
}

SKDLength skd_type_name_count(const SKDType* nominal) {
	switch (nominal->kind) {
	case SKD_TYPE_KIND_STRUCT: return skd_type_as_struct(nominal)->n_fields;
	case SKD_TYPE_KIND_ENUM:   return skd_type_as_enum(nominal)->n_enums;
	default:                   return 0;
	}
}

SKDString skd_type_name(const SKDType* nominal, SKDLength index) {
	return nominal->kind == SKD_TYPE_KIND_STRUCT
		? skd_type_struct_fields(nominal)[index].name
		: skd_type_enum_items(nominal)[index].name;
}

const SKDType* skd_type_scalar_part(const SKDType* type) {
	switch (type->kind) {
	case SKD_TYPE_KIND_SCALAR: return type;
	case SKD_TYPE_KIND_PARAM:
		return SKD_TYPE_BOUNDS[skd_type_as_param(type)->bound].forms == SKD_TYPE_SCALAR_FORM
			? type
			: SKD_NULLPTR;
	case SKD_TYPE_KIND_VECTOR: case SKD_TYPE_KIND_MATRIX:
		return skd_type_scalar_part(skd_type_as_counted(type)->elem);
	default: return SKD_NULLPTR;
	}
}

SKDUint32 skd_type_kinds(const SKDType* type) {
	const SKDType* const part = skd_type_scalar_part(type);
	if (!part) {
		return 0;
	} else if (part->kind == SKD_TYPE_KIND_PARAM) {
		return SKD_TYPE_BOUNDS[skd_type_as_param(part)->bound].kinds;
	}
	return 1u << skd_type_as_scalar(part)->scalar.kind;
}

SKDBool skd_type_product(const SKDType* lhs, const SKDType* rhs, SKDArg* cols, SKDArg* rows) {
	const SKDBool lm = lhs->kind == SKD_TYPE_KIND_MATRIX;
	const SKDBool rm = rhs->kind == SKD_TYPE_KIND_MATRIX;
	const SKDTypeKind other = (SKDTypeKind)(lm ? rhs->kind : lhs->kind);
	if (!(lm || rm) || (other != SKD_TYPE_KIND_VECTOR && other != SKD_TYPE_KIND_MATRIX)
	 || skd_type_scalar_part(lhs) != skd_type_scalar_part(rhs))
	{
		return false;
	}
	const SKDArg length = skd_type_count_arg(rhs);
	const SKDArg inner = rm ? skd_type_count_arg(skd_type_as_counted(rhs)->elem) : length;
	*cols = lm && rm ? length : skd_arg_of(SKD_NULLPTR);
	*rows = lm ? skd_type_count_arg(skd_type_as_counted(lhs)->elem) : length;
	return skd_arg_equal(skd_type_count_arg(lhs), inner);
}

SKDSint32 skd_type_domain_compare(SKDScalarType scalar, SKDUint64 a, SKDUint64 b) {
	const SKDFloat32 x = skd_f32_from_bits((SKDUint32)a);
	const SKDFloat32 y = skd_f32_from_bits((SKDUint32)b);
	switch (scalar.kind) {
	case SKD_SCALAR_KIND_SINT:  return SKD_COMPARE((SKDSint64)a, (SKDSint64)b);
	case SKD_SCALAR_KIND_FLOAT: return SKD_COMPARE(x, y);
	default:                    return SKD_COMPARE(a, b);
	}
}

SKDUint64 skd_type_domain_count(const SKDType* domain) {
	return skd_type_as_domain(domain)->count;
}

SKDUint64 skd_type_domain_at(const SKDType* domain, SKDUint64 position) {
	const SKDTypeDomain* const d = skd_type_as_domain(domain);
	const SKDTypeRange* const ranges = skd_type_domain_ranges_(d);
	SKDLength low = 0, high = d->n_ranges;
	while (low < high) {
		const SKDLength middle = low + (high - low) / 2;
		if (position < ranges[middle].position) {
			high = middle;
		} else {
			low = middle + 1;
		}
	}
	const SKDTypeRange found = ranges[low - 1];
	return found.low + (position - found.position);
}

static SKDLength skd_type_domain_bisect(const SKDTypeRange* ranges, SKDLength lo, SKDLength hi,
                                        SKDScalarType scalar, SKDUint64 value, SKDBool upper)
{
	while (lo < hi) {
		const SKDLength mid = lo + (hi - lo) / 2;
		const SKDUint64 bound = upper ? ranges[mid].low : ranges[mid].high;
		if (skd_type_domain_compare(scalar, bound, value) < (SKDSint32)upper) {
			lo = mid + 1;
		} else {
			hi = mid;
		}
	}
	return lo;
}

SKDBool skd_type_domain_find_range(const SKDType* domain, SKDUint64 low, SKDUint64 high,
                                   SKDUint64* first, SKDUint64* last)
{
	const SKDTypeDomain* const d = skd_type_as_domain(domain);
	const SKDScalarType scalar = skd_type_scalar_of(domain);
	const SKDBool real = scalar.kind == SKD_SCALAR_KIND_FLOAT;
	const SKDTypeRange* const ranges = skd_type_domain_ranges_(d);
	if ((real && (skd_f32_is_nan((SKDUint32)low) || skd_f32_is_nan((SKDUint32)high)))
	 || skd_type_domain_compare(scalar, low, high) > 0)
	{
		return false;
	}
	const SKDLength at = skd_type_domain_bisect(ranges, 0, d->n_ranges, scalar, low, false);
	if (at == d->n_ranges || skd_type_domain_compare(scalar, ranges[at].low, high) > 0) {
		return false;
	}
	const SKDLength end = low == high
		? at
		: skd_type_domain_bisect(ranges, at, d->n_ranges, scalar, high, true) - 1;
	const SKDTypeRange a = ranges[at];
	const SKDTypeRange b = ranges[end];
	const SKDUint64 from = skd_type_domain_compare(scalar, a.low, low) < 0 ? low : a.low;
	const SKDUint64 to = skd_type_domain_compare(scalar, b.high, high) > 0 ? high : b.high;
	*first = a.position + (real ? 0 : from - a.low);
	*last = b.position + (real ? 0 : to - b.low);
	return true;
}

SKDBool skd_type_domain_find(const SKDType* domain, SKDUint64 value, SKDUint64* position) {
	SKDUint64 last = 0;
	return skd_type_domain_find_range(domain, value, value, position, &last);
}

SKDUint64 skd_type_key_count(const SKDType* keys) {
	return keys->kind == SKD_TYPE_KIND_DOMAIN
		? skd_type_domain_count(keys)
		: skd_type_as_enum(keys)->n_enums;
}

SKDBool skd_type_key_find(const SKDType* keys, SKDUint64 value, SKDUint64* position) {
	return keys->kind == SKD_TYPE_KIND_DOMAIN
		? skd_type_domain_find(keys, value, position)
		: skd_type_enum_find(keys, (SKDSint64)value, position);
}

SKDBool skd_type_enum_find(const SKDType* enumeration, SKDSint64 value, SKDUint64* position) {
	const SKDTypeEnum* const e = skd_type_as_enum(enumeration);
	const SKDEnumerator* const enums = skd_type_enum_items_(e);
	for (SKDLength i = 0; i < e->n_enums; i++) {
		if (enums[i].value == value) {
			*position = i;
			return true;
		}
	}
	return false;
}

SKDBool skd_type_next_run(const SKDType* keys, SKDLength* cursor, SKDUint64* position,
                          SKDRange* run)
{
	const SKDLength at = *cursor;
	if (keys->kind == SKD_TYPE_KIND_DOMAIN) {
		const SKDTypeDomain* const d = skd_type_as_domain(keys);
		if (at >= d->n_ranges) {
			return false;
		}
		const SKDTypeRange range = skd_type_domain_ranges_(d)[at];
		const SKDBool real = skd_type_is_float_(d->underlying);
		run->low = range.low;
		run->high = range.high;
		*cursor = at + 1;
		*position = skd_type_domain_advance(range.position, real ? 1 : range.high - range.low + 1);
		return true;
	}
	const SKDTypeEnum* const e = skd_type_as_enum(keys);
	if (at >= e->n_enums) {
		return false;
	}
	const SKDEnumerator* const enums = skd_type_enum_items_(e);
	SKDUint64 low = (SKDUint64)enums[at].value;
	SKDUint64 high = low;
	SKDLength next = at + 1;
	while (next < e->n_enums && (SKDUint64)enums[next].value - high == 1) {
		high = (SKDUint64)enums[next++].value;
	}
	run->low = low;
	run->high = high;
	*cursor = next;
	*position = next;
	return true;
}

SKDString skd_type_bound_name(SKDBound bound) {
	return SKD_TYPE_BOUNDS[bound].name;
}

SKDUint32 skd_type_bound_kinds(SKDBound bound) {
	return SKD_TYPE_BOUNDS[bound].kinds;
}

SKDBool skd_type_bound_restrict(SKDBound bound, SKDUint32 kinds, SKDBound* found) {
	const SKDUint8 forms = SKD_TYPE_BOUNDS[bound].forms;
	const SKDUint8 spaces = SKD_TYPE_BOUNDS[bound].spaces;
	for (SKDLength n = SKD_COUNTOF(SKD_TYPE_BOUNDS), i = 0; i < n; i++) {
		if (SKD_TYPE_BOUNDS[i].kinds == kinds && SKD_TYPE_BOUNDS[i].forms == forms
		 && SKD_TYPE_BOUNDS[i].spaces == spaces)
		{
			*found = (SKDBound)i;
			return kinds != 0;
		}
	}
	return false;
}

SKDBool skd_type_bound_find(SKDString name, SKDBound* bound) {
	for (SKDLength i = 0; i < SKD_BOUND_COUNT; i++) {
		if (skd_string_equal(SKD_TYPE_BOUNDS[i].name, name)) {
			*bound = (SKDBound)i;
			return true;
		}
	}
	return false;
}

SKDBool skd_arg_allows(const SKDType* param, SKDArg arg) {
	if (skd_type_is_const_param_(param)) {
		return skd_arg_has_value(arg) || skd_type_is_const_param_(arg.type);
	} else if (skd_arg_has_value(arg)) {
		return false;
	} else if (skd_type_is_fn_(param)) {
		return skd_type_is_fn_(arg.type);
	}
	return skd_type_bound_allows((SKDBound)skd_type_as_param(param)->bound, arg.type);
}

SKDBool skd_type_is_space(const SKDType* type) {
	return type->kind == SKD_TYPE_KIND_SPACE
	    || (type->kind == SKD_TYPE_KIND_PARAM
	     && SKD_TYPE_BOUNDS[skd_type_as_param(type)->bound].spaces != 0);
}

static SKDUint8 skd_type_space_mask(const SKDType* space) {
	if (space->kind == SKD_TYPE_KIND_SPACE) {
		return (SKDUint8)(1u << skd_type_as_space(space)->space);
	}
	return space->kind == SKD_TYPE_KIND_PARAM
		? SKD_TYPE_BOUNDS[skd_type_as_param(space)->bound].spaces
		: 0;
}

SKDBool skd_type_readable(const SKDType* space) {
	const SKDUint8 mask = skd_type_space_mask(space);
	return mask != 0 && (mask & ~SKD_TYPE_BOUNDS[SKD_BOUND_READABLE].spaces) == 0;
}

SKDBool skd_type_writable(const SKDType* space) {
	const SKDUint8 mask = skd_type_space_mask(space);
	return mask != 0 && (mask & ~SKD_TYPE_BOUNDS[SKD_BOUND_WRITABLE].spaces) == 0;
}

SKDBool skd_type_bound_allows(SKDBound bound, const SKDType* type) {
	const SKDUint8 spaces = SKD_TYPE_BOUNDS[bound].spaces;
	const SKDUint8 forms = SKD_TYPE_BOUNDS[bound].forms;
	const SKDUint8 allowed = SKD_TYPE_BOUNDS[bound].kinds;
	const SKDUint32 kinds = skd_type_kinds(type);
	const SKDBool is_space = skd_type_is_space(type);
	if (skd_type_is_fn_(type) || skd_type_is_const_param_(type)) {
		return false;
	} else if (spaces != 0) {
		return is_space && (skd_type_space_mask(type) & ~spaces) == 0;
	} else if (bound == SKD_BOUND_ANY) {
		return !is_space;
	} else if (type->kind == SKD_TYPE_KIND_PARAM) {
		const SKDBound have = (SKDBound)skd_type_as_param(type)->bound;
		return !is_space && SKD_TYPE_BOUNDS[have].forms != 0
		    && (SKD_TYPE_BOUNDS[have].forms & ~forms) == 0
		    && (SKD_TYPE_BOUNDS[have].kinds & ~allowed) == 0;
	}
	const SKDUint8 form = type->kind == SKD_TYPE_KIND_SCALAR
		? SKD_TYPE_SCALAR_FORM
		: (type->kind == SKD_TYPE_KIND_VECTOR ? SKD_TYPE_VECTOR_FORM : 0);
	return (form & forms) != 0 && kinds != 0 && (kinds & ~allowed) == 0;
}

SKDBool skd_type_fits_handle(const SKDType* handle, const SKDType* bits) {
	const SKDScalarType scalar = skd_type_scalar_of(bits);
	const SKDUint32 words = skd_type_is_sampled_(handle) ? 4 : 2;
	if (scalar.kind != SKD_SCALAR_KIND_UINT) {
		return false;
	} else if (bits->kind == SKD_TYPE_KIND_VECTOR) {
		return skd_type_lanes_(bits) == words && scalar.bits == 32;
	} else if (bits->kind != SKD_TYPE_KIND_SCALAR || words != 2) {
		return false;
	}
	return scalar.bits == 64 || scalar.bits == 32;
}

SKDBool skd_type_fits_kind(const SKDType* type) {
	const SKDTypeKindRow* const row = &SKD_TYPE_KINDS[type->kind];
	const SKDLength n_parts = skd_type_part_count_(type);
	const SKDLength n_args = skd_type_arg_count_(type);
	return row->ir && n_parts >= row->least && n_parts <= row->most
	    && (row->args == SKD_TYPE_ANY_COUNT || n_args == row->args);
}

SKDImageDimension skd_type_dimension_row(SKDUint32 dimensions) {
	switch (dimensions) {
#define SKD(name, dimensions, ...) case dimensions: return SKD_IMAGE_##name;
#include "tab/image_dimension.inl"
	default: return SKD_IMAGE_NONE;
	}
}

const SKDType* skd_type_space(SKDSpace space) {
	SKD_ASSERT((SKDUint32)space < SKD_SPACE_COUNT);
	return &SKD_TYPE_SPACE_BUILTINS[space].base;
}

SKDString skd_type_space_name(SKDSpace space) {
	return SKD_TYPE_SPACES[space];
}

SKDBool skd_type_space_find(SKDString name, SKDSpace* space) {
	const SKDLength n = SKD_COUNTOF(SKD_TYPE_SPACES);
	const SKDLength at = skd_string_search(SKD_TYPE_SPACES, n, sizeof(SKDString), name);
	if (at < n) {
		*space = (SKDSpace)at;
	}
	return at < n;
}

SKDBool skd_type_builtin_at(SKDLength index, SKDScalarType* scalar, SKDUint32* cols,
                            SKDUint32* rows)
{
	for (SKDLength n = SKD_COUNTOF(SKD_TYPE_SCALARS), i = 0; i < n; i++) {
		const SKDScalarType entry = skd_type_as_scalar(SKD_TYPE_SCALARS[i].type)->scalar;
		const SKDLength n_types = entry.kind == SKD_SCALAR_KIND_FLOAT ? 13 : 4;
		if (index < n_types) {
			const SKDUint32 at = (SKDUint32)index, matrix = at - 4;
			*scalar = entry;
			if (at < 4) {
				*cols = 0;
				*rows = at + 1;
			} else {
				*cols = matrix / 3 + 2;
				*rows = matrix % 3 + 2;
			}
			return true;
		}
		index -= n_types;
	}
	return false;
}

SKDLength skd_type_scalar_row(SKDScalarType scalar) {
	switch (SKD_TYPE_ROW_KEY(scalar.kind, scalar.bits)) {
#define SKD(name, text, kind, bits, ...) \
	case SKD_TYPE_ROW_KEY(SKD_SCALAR_KIND_##kind, bits): return SKD_TYPE_ROW_##name;
#include "tab/scalar.inl"
	default: return SKD_COUNTOF(SKD_TYPE_SCALARS);
	}
}

const SKDType* skd_type_scalar(SKDScalarKind kind, SKDUint32 bits) {
	const SKDLength row = skd_type_scalar_row(skd_type_scalar_make(kind, bits));
	return row < SKD_COUNTOF(SKD_TYPE_SCALARS) ? SKD_TYPE_SCALARS[row].type : SKD_NULLPTR;
}

const SKDType* skd_type_scalar_builtin(SKDScalarType scalar) {
	return skd_type_scalar(scalar.kind, scalar.bits);
}

SKDString skd_type_scalar_name(SKDScalarType scalar) {
	const SKDLength row = skd_type_scalar_row(scalar);
	return row < SKD_COUNTOF(SKD_TYPE_SCALARS) ? SKD_TYPE_SCALARS[row].name : SKD_STRING("?");
}

// Per-kind base and layout initialization (shared by constructors and image loading).

static SKDUint64 skd_layout_align(const SKDType* type, SKDLayoutRule rule) {
	type = skd_type_underlying_(type);
	const SKDBool repeats = skd_type_is_sequence_(type) || type->kind == SKD_TYPE_KIND_MATRIX;
	if (type->kind == SKD_TYPE_KIND_STRUCT) {
		return skd_type_align_(type);
	} else if (rule == SKD_LAYOUT_STD140 && repeats) {
		return SKD_ALIGN(skd_type_align_(type), 16);
	} else if (rule != SKD_LAYOUT_SCALAR) {
		return skd_type_align_(type);
	} else if (skd_type_is_sequence_(type)) {
		return skd_layout_align(skd_type_elem(type), rule);
	}
	return skd_type_is_handle_(type) ? 8 : skd_type_scalar_of(type).bits / 8;
}

static void skd_type_init_reference(SKDTypeRef* r) {
	const SKDType* const target = r->parts[0];
	const SKDType* const space = r->parts[1];
	const SKDUint32 depth = SKD_MAX(skd_type_depth_(target), skd_type_depth_(space)) + 1u;
	SKDUint32 flags = ((target->flags | space->flags) & SKD_TYPE_GENERIC);
	flags |= (target->flags & space->flags & SKD_TYPE_TEXELS);
	r->base.align = skd_type_pack_align(8, 1);
	r->base.flags = skd_type_pack_flags(flags, 0, depth);
	r->base.size = 8;
}

static void skd_type_init_counted(SKDTypeCounted* c) {
	const SKDType* const elem = c->elem;
	const SKDType* const param = c->param;
	const SKDUint64 length = param ? 0 : c->count;
	const SKDUint32 depth = SKD_MAX(skd_type_depth_(elem), param ? skd_type_depth_(param) : 0) + 1u;
	const SKDBool array = c->base.kind == SKD_TYPE_KIND_ARRAY;
	SKDUint32 flags = (elem->flags | (param ? param->flags : 0)) & SKD_TYPE_GENERIC;
	flags |= elem->flags & SKD_TYPE_TEXELS;
	SKDUint8 heap = 0;
	SKDUint32 align = 1;
	SKDUint32 natural = skd_type_natural_(elem);
	SKDUint32 size = 0;
	if (c->base.kind == SKD_TYPE_KIND_VECTOR) {
		if (!skd_type_is_bool_(elem) && length != 0) {
			natural *= length == 3 ? 4 : (SKDUint32)length;
		}
		size = (SKDUint32)(elem->size * length);
		align = elem->size != 0
			? (SKDUint32)(elem->size * (length == 2 ? 2 : 4))
			: 1;
	} else {
		const SKDUint64 over = SKD_TYPE_SIZE_LIMIT + 1;
		const SKDUint32 elem_align = skd_type_align_(elem);
		const SKDUint64 stride = SKD_ALIGN(SKD_MIN((SKDUint64)elem->size, over), elem_align);
		const SKDBool padded = stride % 16 != 0 || skd_type_is_padded_(elem);
		size = (SKDUint32)(length != 0 && stride > over / length ? over : stride * length);
		align = elem_align;
		flags |= padded ? SKD_TYPE_PADDED : 0;
		if (array) {
			flags |= !param && length == 0 ? SKD_TYPE_RUNTIME : 0;
			flags |= elem->flags & (SKD_TYPE_HANDLES | SKD_TYPE_SAMPLED);
			heap = skd_type_heap_(elem);
		}
	}
	c->base.align = skd_type_pack_align(align, natural);
	c->base.flags = skd_type_pack_flags(flags, heap, depth);
	c->base.size = size;
}

static void skd_type_init_keyed(SKDTypeKeyed* k) {
	const SKDType* const key = k->parts[0];
	const SKDType* const elem = k->parts[1];
	const SKDUint64 length = skd_type_is_key_(key) ? skd_type_key_count(key) : 0;
	const SKDUint32 depth = SKD_MAX(skd_type_depth_(key), skd_type_depth_(elem)) + 1u;
	const SKDUint64 over = SKD_TYPE_SIZE_LIMIT + 1;
	const SKDUint32 elem_align = skd_type_align_(elem);
	const SKDUint64 stride = SKD_ALIGN(SKD_MIN((SKDUint64)elem->size, over), elem_align);
	const SKDBool padded = stride % 16 != 0 || skd_type_is_padded_(elem);
	SKDUint32 flags = (key->flags | elem->flags) & SKD_TYPE_GENERIC;
	flags |= elem->flags & (SKD_TYPE_HANDLES | SKD_TYPE_SAMPLED);
	flags |= key->flags & elem->flags & SKD_TYPE_TEXELS;
	flags |= padded ? SKD_TYPE_PADDED : 0;
	k->base.align = skd_type_pack_align(elem_align, skd_type_natural_(elem));
	k->base.flags = skd_type_pack_flags(flags, skd_type_heap_(elem), depth);
	k->base.size = (SKDUint32)(length != 0 && stride > over / length ? over : stride * length);
}

static void skd_type_init_image(SKDTypeImage* img) {
	const SKDType* const texel = img->texel;
	SKDUint32 depth = skd_type_depth_(texel);
	SKDUint32 flags = (texel->flags & SKD_TYPE_GENERIC) | SKD_TYPE_HANDLES
	                | (img->base.flags & (SKD_TYPE_IMAGE_LAYERED | SKD_TYPE_IMAGE_MULTISAMPLED));
	for (SKDLength i = 0; i < 2; i++) {
		if (img->count_params[i]) {
			depth = SKD_MAX(depth, skd_type_depth_(img->count_params[i]));
			flags |= img->count_params[i]->flags & SKD_TYPE_GENERIC;
		}
	}
	const SKDBool fit = texel->kind != SKD_TYPE_KIND_SCALAR
		|| (skd_type_as_scalar(texel)->scalar.bits == 32
		 && skd_type_as_scalar(texel)->scalar.kind != SKD_SCALAR_KIND_BOOL);
	const SKDBool sampled = img->image_kind == SKD_IMAGE_SAMPLED;
	flags |= sampled ? SKD_TYPE_SAMPLED : 0;
	flags |= fit && (texel->flags & SKD_TYPE_TEXELS) ? SKD_TYPE_TEXELS : 0;
	const SKDUint32 size = sampled ? 16 : 8;
	img->base.align = skd_type_pack_align(size, 1);
	img->base.flags = skd_type_pack_flags(flags, sampled ? 0 : 1, depth + 1u);
	img->base.size = size;
}

static void skd_type_init_tuple(SKDTypeTuple* t) {
	const SKDType* const* const elems = skd_type_tuple_elems_(t);
	SKDUint32 depth = 1;
	SKDUint32 any = 0;
	SKDUint32 every = SKD_TYPE_TEXELS;
	for (SKDLength i = 0; i < t->n_elems; i++) {
		depth = SKD_MAX(depth, skd_type_depth_(elems[i]) + 1u);
		any |= elems[i]->flags;
		every &= elems[i]->flags;
	}
	const SKDUint32 flags = (any & (SKD_TYPE_GENERIC | SKD_TYPE_HANDLES | SKD_TYPE_SAMPLED)) | every;
	t->base.align = 0;
	t->base.flags = skd_type_pack_flags(flags, 0, depth);
	t->base.size = 0;
}

static void skd_type_init_param(SKDTypeParam* p) {
	const SKDUint32 depth = (p->type ? skd_type_depth_(p->type) : 0) + 1u;
	const SKDUint32 texels = p->type ? (p->type->flags & SKD_TYPE_TEXELS) : SKD_TYPE_TEXELS;
	p->base.align = 0;
	p->base.flags = skd_type_pack_flags(SKD_TYPE_GENERIC | texels, 0, depth);
	p->base.size = 0;
}

static void skd_type_init_function(SKDTypeFn* f) {
	const SKDArgs args = skd_type_fn_args_(f);
	SKDUint32 depth = skd_type_depth_(f->signature) + 1u;
	SKDUint32 any = f->signature->flags;
	for skd_slice_each(const SKDArg, arg, args) {
		depth = SKD_MAX(depth, skd_type_depth_(arg->type) + 1u);
		any |= arg->type->flags;
	}
	const SKDUint32 flags = (any & SKD_TYPE_GENERIC) | (f->signature->flags & SKD_TYPE_TEXELS);
	f->base.align = 0;
	f->base.flags = skd_type_pack_flags(flags, 0, depth);
	f->base.size = 0;
}

static void skd_type_init_signature(SKDTypeSig* s) {
	SKDUint32 depth = skd_type_depth_(s->result) + 1u;
	SKDUint32 any = s->result->flags;
	SKDUint32 every = s->result->flags & SKD_TYPE_TEXELS;
	for (SKDLength i = 0; i < s->n_params; i++) {
		depth = SKD_MAX(depth, skd_type_depth_(s->params[i]) + 1u);
		any |= s->params[i]->flags;
		every &= s->params[i]->flags;
	}
	for (SKDLength i = 0; i < s->n_generics; i++) {
		depth = SKD_MAX(depth, skd_type_depth_(s->generics[i].type) + 1u);
		any |= s->generics[i].type->flags;
	}
	const SKDUint32 flags = (any & SKD_TYPE_GENERIC) | every | (s->base.flags & SKD_TYPE_SIG_CONST);
	s->base.align = 0;
	s->base.flags = skd_type_pack_flags(flags, 0, depth);
	s->base.size = 0;
}

static void skd_type_init_struct(SKDTypeStruct* s) {
	SKDTypeField* const fields = (SKDTypeField*)skd_type_struct_fields_(s);
	const SKDLayoutRule rule = (SKDLayoutRule)s->layout;
	const SKDUint64 over = SKD_TYPE_SIZE_LIMIT + 1;
	SKDUint32 depth = 1;
	SKDUint32 any = 0;
	SKDUint32 every = SKD_TYPE_TEXELS;
	SKDUint32 natural = 1;
	SKDUint32 contexts = 0;
	SKDBool data = false;
	SKDUint8 heap = 0;
	for (SKDLength i = 0; i < s->n_args; i++) {
		depth = SKD_MAX(depth, skd_type_depth_(s->args[i].type) + 1u);
		any |= s->args[i].type->flags;
	}
	for (SKDLength i = 0; i < s->n_fields; i++) {
		const SKDType* const field = fields[i].type;
		const SKDBool nested = field->kind == SKD_TYPE_KIND_STRUCT;
		const SKDBool input = fields[i].input != 0;
		const SKDUint32 context = fields[i].input - 1u;
		depth = SKD_MAX(depth, skd_type_depth_(field) + 1u);
		any |= field->flags;
		every &= field->flags;
		natural = SKD_MAX(natural, skd_type_natural_(field));
		contexts |= (nested ? skd_type_as_struct(field)->contexts : 0) | (input ? 1u << context : 0);
		data = data || (!input && (!nested || skd_type_has_data_(field)));
		const SKDUint8 field_heap = skd_type_heap_(field);
		heap = i == 0 || field_heap == heap ? field_heap : 0;
	}
	const SKDUint32 last = s->n_fields != 0 ? fields[s->n_fields - 1].type->flags : 0;
	SKDUint32 flags = (any & (SKD_TYPE_GENERIC | SKD_TYPE_HANDLES | SKD_TYPE_SAMPLED)) | every;
	flags |= last & SKD_TYPE_RUNTIME;
	SKDUint64 size = 0;
	SKDUint64 align = 1;
	if (!(flags & SKD_TYPE_GENERIC)) {
		for (SKDLength i = 0; i < s->n_fields; i++) {
			const SKDType* const field = fields[i].type;
			const SKDUint64 boundary = skd_layout_align(field, rule);
			const SKDUint64 offset = SKD_ALIGN(size, boundary);
			fields[i].offset = (SKDUint32)SKD_MIN(offset, over);
			size = SKD_MIN(offset + SKD_MIN((SKDUint64)field->size, over), over);
			align = SKD_MAX(align, boundary);
		}
		if (rule == SKD_LAYOUT_STD140) {
			align = SKD_ALIGN(align, 16);
		}
		size = SKD_ALIGN(size, align);
	}
	s->contexts = contexts;
	s->struct_flags = (SKDUint8)((s->struct_flags & ~SKD_STRUCT_DATA)
	                           | (data ? SKD_STRUCT_DATA : 0));
	s->base.align = skd_type_pack_align((SKDUint32)align, natural);
	s->base.flags = skd_type_pack_flags(flags, heap, depth);
	s->base.size = (SKDUint32)size;
}

static void skd_type_init_enum(SKDTypeEnum* e) {
	const SKDType* const base = e->underlying;
	const SKDUint32 flags = base->flags & (SKD_TYPE_GENERIC | SKD_TYPE_TEXELS);
	e->base.align = base->align;
	e->base.flags = skd_type_pack_flags(flags, 0, skd_type_depth_(base) + 1u);
	e->base.size = base->size;
}

static void skd_type_init_domain(SKDTypeDomain* d) {
	const SKDType* const base = d->underlying;
	SKDTypeRange* const ranges = (SKDTypeRange*)skd_type_domain_ranges_(d);
	const SKDBool real = skd_type_is_float_(base);
	SKDUint64 at = 0;
	for (SKDLength i = 0; i < d->n_ranges; i++) {
		ranges[i].position = at;
		at = skd_type_domain_advance(at, real ? 1 : ranges[i].high - ranges[i].low + 1);
	}
	d->count = at;
	const SKDUint32 flags = base->flags & (SKD_TYPE_GENERIC | SKD_TYPE_TEXELS);
	d->base.align = base->align;
	d->base.flags = skd_type_pack_flags(flags, 0, skd_type_depth_(base) + 1u);
	d->base.size = base->size;
}

void skd_type_finish(SKDType* type) {
	switch (type->kind) {
	case SKD_TYPE_KIND_SCALAR:
		*type = *skd_type_scalar_builtin(skd_type_as_scalar(type)->scalar);
		break;
	case SKD_TYPE_KIND_SPACE:
		*type = *skd_type_space(skd_type_as_space(type)->space);
		break;
	case SKD_TYPE_KIND_SAMPLER:   *type = SKD_TYPE_SAMPLER; break;
	case SKD_TYPE_KIND_REF: skd_type_init_reference((SKDTypeRef*)type); break;
	case SKD_TYPE_KIND_VECTOR: case SKD_TYPE_KIND_MATRIX: case SKD_TYPE_KIND_ARRAY:
		skd_type_init_counted((SKDTypeCounted*)type);
		break;
	case SKD_TYPE_KIND_TABLE:     skd_type_init_keyed((SKDTypeKeyed*)type); break;
	case SKD_TYPE_KIND_IMAGE:     skd_type_init_image((SKDTypeImage*)type); break;
	case SKD_TYPE_KIND_TUPLE:     skd_type_init_tuple((SKDTypeTuple*)type); break;
	case SKD_TYPE_KIND_PARAM:     skd_type_init_param((SKDTypeParam*)type); break;
	case SKD_TYPE_KIND_FN:  skd_type_init_function((SKDTypeFn*)type); break;
	case SKD_TYPE_KIND_SIG: skd_type_init_signature((SKDTypeSig*)type); break;
	case SKD_TYPE_KIND_STRUCT:    skd_type_init_struct((SKDTypeStruct*)type); break;
	case SKD_TYPE_KIND_ENUM:      skd_type_init_enum((SKDTypeEnum*)type); break;
	case SKD_TYPE_KIND_DOMAIN:    skd_type_init_domain((SKDTypeDomain*)type); break;
	default: break;
	}
}

// Equality, hashing, and interning.

SKDBool skd_arg_equal(SKDArg a, SKDArg b) {
	const SKDLength n_values = skd_slice_length(b.value);
	const SKDLength bytes = sizeof(SKDUint64) * n_values;
	if (a.type != b.type || skd_slice_length(a.value) != n_values) {
		return false;
	}
	return skd_memory_compare(skd_slice_data(a.value), skd_slice_data(b.value), bytes) == 0;
}

static SKDBool skd_type_fields_equal(const SKDTypeStruct* lhs, const SKDTypeStruct* rhs) {
	const SKDTypeField* const a = skd_type_struct_fields_(lhs);
	const SKDTypeField* const b = skd_type_struct_fields_(rhs);
	for (SKDLength i = 0; i < lhs->n_fields; i++) {
		if (a[i].input != b[i].input || !skd_string_equal(a[i].name, b[i].name)) {
			return false;
		}
	}
	return true;
}

static SKDBool skd_type_enums_equal(SKDEnums a, SKDEnums b) {
	if (skd_slice_length(a) != skd_slice_length(b)) {
		return false;
	}
	for skd_slice_enumerate(i, b) {
		const SKDEnumerator x = skd_slice_load(a, i);
		const SKDEnumerator y = skd_slice_load(b, i);
		if (!skd_string_equal(x.name, y.name) || x.value != y.value) {
			return false;
		}
	}
	return true;
}

static SKDBool skd_type_ranges_equal(SKDRanges a, SKDRanges b) {
	const SKDLength n_ranges = skd_slice_length(b);
	if (skd_slice_length(a) != n_ranges) {
		return false;
	}
	return skd_memory_compare(skd_slice_data(a), skd_slice_data(b), sizeof(SKDRange) * n_ranges) == 0;
}

static SKDBool skd_type_attributes_equal(const SKDType* lhs, const SKDType* rhs) {
	switch (lhs->kind) {
	case SKD_TYPE_KIND_SCALAR:
		return skd_type_scalar_equal(skd_type_as_scalar(lhs)->scalar,
			skd_type_as_scalar(rhs)->scalar);
	case SKD_TYPE_KIND_SIG: {
		const SKDTypeSig* const a = skd_type_as_sig(lhs);
		const SKDTypeSig* const b = skd_type_as_sig(rhs);
		return a->implicits == b->implicits && a->contexts == b->contexts
		    && a->consts == b->consts && skd_type_is_const_fn_(a) == skd_type_is_const_fn_(b);
	}
	case SKD_TYPE_KIND_FN:
		return skd_string_equal(skd_type_as_fn(lhs)->name, skd_type_as_fn(rhs)->name);
	case SKD_TYPE_KIND_STRUCT: {
		const SKDTypeStruct* const a = skd_type_as_struct(lhs);
		const SKDTypeStruct* const b = skd_type_as_struct(rhs);
		return skd_string_equal(a->name, b->name)
		    && ((a->struct_flags ^ b->struct_flags) & ~SKD_STRUCT_DATA) == 0
		    && a->layout == b->layout && a->operand == b->operand
		    && skd_type_fields_equal(a, b);
	}
	case SKD_TYPE_KIND_ENUM: {
		const SKDTypeEnum* const a = skd_type_as_enum(lhs);
		const SKDTypeEnum* const b = skd_type_as_enum(rhs);
		return skd_string_equal(a->name, b->name)
		    && skd_type_enums_equal(skd_type_enums_(a), skd_type_enums_(b));
	}
	case SKD_TYPE_KIND_DOMAIN: {
		const SKDTypeDomain* const a = skd_type_as_domain(lhs);
		const SKDTypeDomain* const b = skd_type_as_domain(rhs);
		const SKDTypeRange* const ra = skd_type_domain_ranges_(a);
		const SKDTypeRange* const rb = skd_type_domain_ranges_(b);
		if (!skd_string_equal(a->name, b->name) || a->n_ranges != b->n_ranges) {
			return false;
		}
		for (SKDLength i = 0; i < a->n_ranges; i++) {
			if (ra[i].low != rb[i].low || ra[i].high != rb[i].high) {
				return false;
			}
		}
		return true;
	}
	case SKD_TYPE_KIND_SPACE:
		return skd_type_as_space(lhs)->space == skd_type_as_space(rhs)->space;
	case SKD_TYPE_KIND_IMAGE: {
		const SKDTypeImage* const a = skd_type_as_image(lhs);
		const SKDTypeImage* const b = skd_type_as_image(rhs);
		return a->dimensions == b->dimensions && a->image_kind == b->image_kind
		    && skd_type_is_layered_(a) == skd_type_is_layered_(b)
		    && skd_type_is_multisampled_(a) == skd_type_is_multisampled_(b);
	}
	case SKD_TYPE_KIND_PARAM: {
		const SKDTypeParam* const a = skd_type_as_param(lhs);
		const SKDTypeParam* const b = skd_type_as_param(rhs);
		return a->index == b->index && a->bound == b->bound
		    && skd_type_ranges_equal(skd_type_param_values_(a), skd_type_param_values_(b))
		    && skd_string_equal(a->name, b->name);
	}
	case SKD_TYPE_KIND_POISON: case SKD_TYPE_KIND_INFER: return false;
	default: return true;
	}
}

SKDUint64 skd_type_hash(SKDUint64 hash, const SKDType* type) {
	hash = skd_hash_u8(hash, type->kind);
	switch (type->kind) {
	case SKD_TYPE_KIND_SCALAR: {
		const SKDScalarType s = skd_type_as_scalar(type)->scalar;
		hash = skd_hash_u8(skd_hash_u8(hash, (SKDUint8)s.kind), (SKDUint8)s.bits);
		break;
	}
	case SKD_TYPE_KIND_SIG: {
		const SKDTypeSig* const s = skd_type_as_sig(type);
		hash = skd_hash_u64(hash, s->consts);
		hash = skd_hash_u64(hash, s->contexts);
		hash = skd_hash_u8(hash, s->implicits);
		hash = skd_hash_u8(hash, (SKDUint8)skd_type_is_const_fn_(s));
		break;
	}
	case SKD_TYPE_KIND_FN:
		hash = skd_hash_string(hash, skd_type_as_fn(type)->name);
		break;
	case SKD_TYPE_KIND_STRUCT: case SKD_TYPE_KIND_ENUM: case SKD_TYPE_KIND_DOMAIN:
		hash = skd_hash_string(hash, skd_type_nominal_name_(type));
		break;
	case SKD_TYPE_KIND_SPACE:
		hash = skd_hash_u8(hash, (SKDUint8)skd_type_as_space(type)->space);
		break;
	case SKD_TYPE_KIND_IMAGE: {
		const SKDTypeImage* const img = skd_type_as_image(type);
		hash = skd_hash_u8(skd_hash_u8(hash, img->dimensions), img->image_kind);
		hash = skd_hash_u8(skd_hash_u8(hash, (SKDUint8)skd_type_is_layered_(img)),
			(SKDUint8)skd_type_is_multisampled_(img));
		break;
	}
	case SKD_TYPE_KIND_PARAM: {
		const SKDTypeParam* const p = skd_type_as_param(type);
		const SKDRanges values = skd_type_param_values_(p);
		hash = skd_hash_u32(skd_hash_u8(hash, p->bound), p->index);
		hash = skd_hash_bytes(hash, skd_slice_data(values),
			sizeof(SKDRange) * skd_slice_length(values));
		hash = skd_hash_string(hash, p->name);
		break;
	}
	default:
		break;
	}
	const SKDLength n_parts = skd_type_part_count_(type);
	hash = skd_hash_u64(hash, n_parts);
	for (SKDLength i = 0; i < n_parts; i++) {
		hash = skd_hash_pointer(hash, skd_type_part_(type, i));
	}
	const SKDLength n_args = skd_type_arg_count_(type);
	hash = skd_hash_u64(hash, n_args);
	for (SKDLength i = 0; i < n_args; i++) {
		const SKDArg arg = skd_type_arg_(type, i);
		const SKDLength bytes = sizeof(SKDUint64) * skd_slice_length(arg.value);
		hash = skd_hash_bytes(skd_hash_pointer(hash, arg.type), skd_slice_data(arg.value), bytes);
	}
	return hash;
}

static SKDUint64 skd_type_value_table_hash(const SKDType* key) {
	return skd_type_hash(SKD_HASH_SEED, key);
}

static SKDBool skd_type_value_table_compare(const void* keys, SKDUint32 id, const void* key) {
	const SKDType* const have = ((const SKDType* const*)keys)[id];
	const SKDType* const want = *(const SKDType* const*)key;
	if (have->kind != want->kind) {
		return false;
	}
	const SKDLength n_parts = skd_type_part_count_(want);
	const SKDLength n_args = skd_type_arg_count_(want);
	if (skd_type_part_count_(have) != n_parts || skd_type_arg_count_(have) != n_args) {
		return false;
	}
	for (SKDLength i = 0; i < n_parts; i++) {
		if (skd_type_part_(have, i) != skd_type_part_(want, i)) {
			return false;
		}
	}
	for (SKDLength i = 0; i < n_args; i++) {
		if (!skd_arg_equal(skd_type_arg_(have, i), skd_type_arg_(want, i))) {
			return false;
		}
	}
	return skd_type_attributes_equal(have, want);
}

void skd_type_table_init(SKDTypeTable* table, const SKDAllocator* allocator, SKDHashSeed seed) {
	skd_memory_fill(table, 0, sizeof *table);
	table->allocator = allocator;
	skd_table_init(&table->types.table, allocator, seed);
}

static SKDBool skd_type_find_builtin(const SKDType* value, const SKDType** type) {
	switch (value->kind) {
	case SKD_TYPE_KIND_SCALAR: {
		const SKDType* const found = skd_type_scalar_builtin(skd_type_as_scalar(value)->scalar);
		if (found) {
			*type = found;
			return true;
		}
		return false;
	}
	case SKD_TYPE_KIND_SPACE:
		*type = skd_type_space(skd_type_as_space(value)->space);
		return true;
	case SKD_TYPE_KIND_SAMPLER:
		*type = &SKD_TYPE_SAMPLER;
		return true;
	case SKD_TYPE_KIND_TUPLE:
		if (skd_type_as_tuple(value)->n_elems == 0) {
			*type = &SKD_TYPE_VOID;
			return true;
		}
		return false;
	default:
		return false;
	}
}

static SKDBool skd_type_find(const SKDTypeTable* table, const SKDType* value, const SKDType** type)
{
	SKDUint32 found = 0;
	if (skd_type_find_builtin(value, type)) {
		return true;
	} else if (!skd_set_find(skd_type_value, &table->types, value, &found)) {
		return false;
	}
	*type = table->types.keys[found];
	return true;
}

static SKDBool skd_type_register(SKDTypeTable* table, SKDContext* ctx, const SKDType* type) {
	const SKDAllocator* const allocator = table->allocator;
	return (table->types.keys || skd_vec_new(ctx, table->types.keys, allocator, 64))
	    && skd_set_insert(ctx, skd_type_value, &table->types, type);
}

SKDBool skd_type_adopt(SKDTypeTable* table, SKDContext* ctx, const SKDType** type) {
	const SKDType* const value = *type;
	return skd_type_find(table, value, type) || skd_type_register(table, ctx, value);
}

static SKDBool skd_type_clone_args(SKDContext* ctx, const SKDAllocator* allocator, SKDArgs args) {
	for skd_slice_each(SKDArg, elem, args) {
		if (!skd_slice_clone(ctx, &elem->value, allocator, elem->value)) {
			return false;
		}
	}
	return true;
}

static SKDBool skd_type_commit_payload(SKDContext* ctx, const SKDAllocator* allocator,
                                       SKDType* copy)
{
	switch (copy->kind) {
	case SKD_TYPE_KIND_STRUCT: {
		SKDTypeStruct* const s = (SKDTypeStruct*)copy;
		SKDTypeField* const fields = (SKDTypeField*)skd_type_struct_fields_(s);
		SKDArgs args = { s->args, s->n_args };
		if (!skd_slice_clone(ctx, &s->name, allocator, s->name)
		 || !skd_slice_clone(ctx, &args, allocator, args)
		 || !skd_type_clone_args(ctx, allocator, args))
		{
			return false;
		}
		s->args = skd_slice_data(args);
		for (SKDLength i = 0; i < s->n_fields; i++) {
			if (!skd_slice_clone(ctx, &fields[i].name, allocator, fields[i].name)) {
				return false;
			}
		}
		skd_type_init_struct(s);
		return true;
	}
	case SKD_TYPE_KIND_SIG: {
		SKDTypeSig* const s = (SKDTypeSig*)copy;
		SKDTypes params = { s->params, s->n_params };
		SKDArgs generics = { s->generics, s->n_generics };
		if (!skd_slice_clone(ctx, &params, allocator, params)
		 || !skd_slice_clone(ctx, &generics, allocator, generics)
		 || !skd_type_clone_args(ctx, allocator, generics))
		{
			return false;
		}
		s->params = skd_slice_data(params);
		s->generics = skd_slice_data(generics);
		skd_type_init_signature(s);
		return true;
	}
	case SKD_TYPE_KIND_FN: {
		SKDTypeFn* const f = (SKDTypeFn*)copy;
		return skd_slice_clone(ctx, &f->name, allocator, f->name)
		    && skd_type_clone_args(ctx, allocator, skd_type_fn_args_(f));
	}
	case SKD_TYPE_KIND_ENUM: {
		SKDTypeEnum* const e = (SKDTypeEnum*)copy;
		SKDEnumerator* const items = (SKDEnumerator*)skd_type_enum_items_(e);
		if (!skd_slice_clone(ctx, &e->name, allocator, e->name)) {
			return false;
		}
		for (SKDLength i = 0; i < e->n_enums; i++) {
			if (!skd_slice_clone(ctx, &items[i].name, allocator, items[i].name)) {
				return false;
			}
		}
		skd_type_init_enum(e);
		return true;
	}
	case SKD_TYPE_KIND_DOMAIN: {
		SKDTypeDomain* const d = (SKDTypeDomain*)copy;
		if (!skd_slice_clone(ctx, &d->name, allocator, d->name)) {
			return false;
		}
		skd_type_init_domain(d);
		return true;
	}
	case SKD_TYPE_KIND_PARAM: {
		SKDTypeParam* const p = (SKDTypeParam*)copy;
		return skd_slice_clone(ctx, &p->name, allocator, p->name);
	}
	default:
		return true;
	}
}

static SKDBool skd_type_store_copy(SKDContext* ctx, const SKDAllocator* allocator,
                                   const SKDType* candidate, const SKDType** type)
{
	const SKDLength size = skd_type_byte_size(candidate);
	SKDType* const copy = (SKDType*)skd_alloc(ctx, allocator, size, 8, false);
	if (!copy) {
		return false;
	}
	skd_memory_copy(copy, candidate, size);
	if (!skd_type_commit_payload(ctx, allocator, copy)) {
		return false;
	}
	*type = copy;
	return true;
}

static SKDBool skd_type_intern_candidate(SKDTypeTable* table, SKDContext* ctx,
                                         const SKDType* candidate, const SKDType** type)
{
	return skd_type_find(table, candidate, type)
	    || (skd_type_store_copy(ctx, table->allocator, candidate, type)
	     && skd_type_register(table, ctx, *type));
}

SKDBool skd_type_intern_counted(SKDTypeTable* table, SKDContext* ctx, SKDTypeKind kind,
                                const SKDType* elem, SKDArg count, const SKDType** type)
{
	SKDTypeCounted value;
	skd_memory_fill(&value, 0, sizeof value);
	value.base.kind = (SKDUint8)kind;
	value.elem = elem;
	if (skd_arg_has_value(count)) {
		value.count = skd_arg_count(count);
	} else {
		value.param = count.type;
	}
	skd_type_init_counted(&value);
	return skd_type_intern_candidate(table, ctx, &value.base, type);
}

SKDBool skd_type_intern_vector(SKDTypeTable* table, SKDContext* ctx, SKDScalarType scalar,
                               SKDUint32 lanes, const SKDType** type)
{
	const SKDType* const elem = skd_type_scalar_builtin(scalar);
	const SKDUint64 n = lanes;
	return elem
	    && skd_type_intern_counted(table, ctx, SKD_TYPE_KIND_VECTOR, elem,
	                               skd_arg_value(&SKD_TYPE_U32, &n, 1), type);
}

SKDBool skd_type_intern_matrix(SKDTypeTable* table, SKDContext* ctx, SKDScalarType scalar,
                               SKDUint32 cols, SKDUint32 rows, const SKDType** type)
{
	const SKDType* column = SKD_NULLPTR;
	const SKDUint64 n = cols;
	return skd_type_intern_vector(table, ctx, scalar, rows, &column)
	    && skd_type_intern_counted(table, ctx, SKD_TYPE_KIND_MATRIX, column,
	                               skd_arg_value(&SKD_TYPE_U32, &n, 1), type);
}

SKDBool skd_type_intern_array(SKDTypeTable* table, SKDContext* ctx, const SKDType* elem,
                              SKDUint64 count, const SKDType** type)
{
	return skd_type_intern_counted(table, ctx, SKD_TYPE_KIND_ARRAY, elem,
		skd_arg_value(&SKD_TYPE_U32, &count, 1), type);
}

SKDBool skd_type_intern_table(SKDTypeTable* table, SKDContext* ctx, const SKDType* key,
                              const SKDType* elem, const SKDType** type)
{
	SKDTypeKeyed value;
	skd_memory_fill(&value, 0, sizeof value);
	value.base.kind = SKD_TYPE_KIND_TABLE;
	value.parts[0] = key;
	value.parts[1] = elem;
	skd_type_init_keyed(&value);
	return skd_type_intern_candidate(table, ctx, &value.base, type);
}

SKDBool skd_type_intern_ref_in(SKDTypeTable* table, SKDContext* ctx, const SKDType* target,
                               const SKDType* space, const SKDType** type)
{
	SKDTypeRef value;
	skd_memory_fill(&value, 0, sizeof value);
	value.base.kind = SKD_TYPE_KIND_REF;
	value.parts[0] = target;
	value.parts[1] = space;
	skd_type_init_reference(&value);
	return skd_type_intern_candidate(table, ctx, &value.base, type);
}

SKDBool skd_type_intern_ref(SKDTypeTable* table, SKDContext* ctx, const SKDType* target,
                            SKDSpace space, const SKDType** type)
{
	return skd_type_intern_ref_in(table, ctx, target, skd_type_space(space), type);
}

SKDBool skd_type_intern_image(SKDTypeTable* table, SKDContext* ctx, const SKDType* texel,
                              SKDImageInfo info, SKDArg layers, SKDArg samples,
                              const SKDType** type)
{
	SKDTypeImage value;
	skd_memory_fill(&value, 0, sizeof value);
	value.base.kind = SKD_TYPE_KIND_IMAGE;
	value.base.flags = (SKDUint16)((info.layered ? SKD_TYPE_IMAGE_LAYERED : 0)
	                             | (info.multisampled ? SKD_TYPE_IMAGE_MULTISAMPLED : 0));
	value.dimensions = (SKDUint8)info.dimensions;
	value.image_kind = (SKDUint8)info.kind;
	value.texel = texel;
	const SKDArg counts[2] = { layers, samples };
	for (SKDLength i = 0; i < 2; i++) {
		if (skd_arg_has_value(counts[i])) {
			value.counts[i] = skd_arg_count(counts[i]);
		} else {
			value.count_params[i] = counts[i].type;
		}
	}
	skd_type_init_image(&value);
	return skd_type_intern_candidate(table, ctx, &value.base, type);
}

SKDBool skd_type_intern_tuple(SKDTypeTable* table, SKDContext* ctx, const SKDType* const* elems,
                              SKDLength count, const SKDType** type)
{
	if (count == 0) {
		*type = &SKD_TYPE_VOID;
		return true;
	}
	SKDTypeTuple header;
	skd_memory_fill(&header, 0, sizeof header);
	header.base.kind = SKD_TYPE_KIND_TUPLE;
	header.n_elems = count;
	const SKDLength size = skd_type_byte_size(&header.base);
	SKDArena* const scratch = skd_acquire_scratch(ctx);
	SKDTypeTuple* const made = (SKDTypeTuple*)skd_alloc(ctx, &scratch->allocator, size, 8, true);
	SKDBool ok = made != SKD_NULLPTR;
	if (ok) {
		*made = header;
		skd_memory_copy((void*)skd_type_tuple_elems_(made), elems, sizeof(const SKDType*) * count);
		skd_type_init_tuple(made);
		ok = skd_type_intern_candidate(table, ctx, &made->base, type);
	}
	skd_release_scratch(ctx, scratch);
	return ok;
}

SKDBool skd_type_intern_param(SKDTypeTable* table, SKDContext* ctx, SKDString name, SKDUint32 index,
                              SKDBound bound, const SKDType* held, SKDRanges values,
                              const SKDType** type)
{
	SKDTypeParam header;
	skd_memory_fill(&header, 0, sizeof header);
	header.base.kind = SKD_TYPE_KIND_PARAM;
	header.name = name;
	header.type = held;
	header.n_values = (SKDUint16)skd_slice_length(values);
	header.index = index;
	header.bound = (SKDUint8)bound;
	const SKDLength size = skd_type_byte_size(&header.base);
	SKDArena* const scratch = skd_acquire_scratch(ctx);
	SKDTypeParam* const made = (SKDTypeParam*)skd_alloc(ctx, &scratch->allocator, size, 8, true);
	SKDBool ok = made != SKD_NULLPTR;
	if (ok) {
		*made = header;
		if (header.n_values != 0) {
			skd_memory_copy(skd_slice_data(skd_type_param_values_(made)), skd_slice_data(values),
				sizeof(SKDRange) * header.n_values);
		}
		skd_type_init_param(made);
		ok = skd_type_intern_candidate(table, ctx, &made->base, type);
	}
	skd_release_scratch(ctx, scratch);
	return ok;
}

SKDBool skd_type_intern_fn(SKDTypeTable* table, SKDContext* ctx, const SKDType* signature,
                           SKDString name, SKDArgs args, const SKDType** type)
{
	SKDTypeFn header;
	skd_memory_fill(&header, 0, sizeof header);
	header.base.kind = SKD_TYPE_KIND_FN;
	header.name = name;
	header.signature = signature;
	header.n_args = skd_slice_length(args);
	const SKDLength size = skd_type_byte_size(&header.base);
	SKDArena* const scratch = skd_acquire_scratch(ctx);
	SKDTypeFn* const made =
		(SKDTypeFn*)skd_alloc(ctx, &scratch->allocator, size, 8, true);
	SKDBool ok = made != SKD_NULLPTR;
	if (ok) {
		*made = header;
		if (header.n_args != 0) {
			skd_memory_copy(skd_slice_data(skd_type_fn_args_(made)), skd_slice_data(args),
				sizeof(SKDArg) * header.n_args);
		}
		skd_type_init_function(made);
		ok = skd_type_intern_candidate(table, ctx, &made->base, type);
	}
	skd_release_scratch(ctx, scratch);
	return ok;
}

SKDBool skd_type_make_sig(SKDTypeTable* table, SKDContext* ctx, const SKDSigSpec* spec,
                          const SKDType** type)
{
	SKDTypeSig value;
	skd_memory_fill(&value, 0, sizeof value);
	value.base.kind = SKD_TYPE_KIND_SIG;
	value.base.flags = spec->constant ? SKD_TYPE_SIG_CONST : 0;
	value.result = spec->result;
	value.params = skd_slice_data(spec->params);
	value.generics = skd_slice_data(spec->generics);
	value.consts = spec->consts;
	value.n_params = (SKDUint16)skd_slice_length(spec->params);
	value.n_generics = (SKDUint16)skd_slice_length(spec->generics);
	value.implicits = spec->implicits;
	value.contexts = spec->contexts;
	return skd_type_intern_candidate(table, ctx, &value.base, type);
}

SKDBool skd_type_intern_sig(SKDTypeTable* table, SKDContext* ctx, const SKDType* signature,
                            const SKDType** type)
{
	const SKDTypeSig* const sig = skd_type_as_sig(signature);
	const SKDLength n_params = sig->n_params;
	SKDArena* const scratch = skd_acquire_scratch(ctx);
	const SKDType** const kept =
		SKD_ALLOC_ARRAY(ctx, &scratch->allocator, const SKDType*, n_params, false);
	SKDLength count = 0;
	for (SKDLength i = 0; i < n_params; i++) {
		if (!skd_type_is_static_(sig, i)) {
			kept[count++] = sig->params[i];
		}
	}
	const SKDSigSpec spec = {
		sig->result, skd_agg(SKDTypes){ kept, count }, skd_agg(SKDArgs){ SKD_NULLPTR, 0 }, 0,
		sig->implicits, sig->contexts, skd_type_is_const_fn_(sig)
	};
	const SKDBool ok = skd_type_make_sig(table, ctx, &spec, type);
	skd_release_scratch(ctx, scratch);
	return ok;
}

static SKDBool skd_type_make_struct_in(SKDTypeTable* table, SKDContext* ctx,
                                       const SKDAllocator* allocator, const SKDStructSpec* spec,
                                       const SKDTypeField* existing, const SKDType** type)
{
	SKDTypeStruct header;
	skd_memory_fill(&header, 0, sizeof header);
	header.base.kind = SKD_TYPE_KIND_STRUCT;
	header.name = spec->name;
	header.args = skd_slice_data(spec->args);
	header.n_args = (SKDUint32)skd_slice_length(spec->args);
	header.operand = spec->operand;
	header.struct_flags = spec->flags;
	header.layout = (SKDUint8)spec->layout;
	header.n_fields = (SKDUint32)skd_slice_length(spec->fields);
	const SKDLength size = skd_type_byte_size(&header.base);
	SKDArena* const scratch = table ? skd_acquire_scratch(ctx) : SKD_NULLPTR;
	const SKDAllocator* const target = table ? &scratch->allocator : allocator;
	SKDTypeStruct* const made = (SKDTypeStruct*)skd_alloc(ctx, target, size, 8, true);
	SKDBool ok = made != SKD_NULLPTR;
	if (ok) {
		*made = header;
		SKDTypeField* const fields = (SKDTypeField*)skd_type_struct_fields_(made);
		for (SKDLength i = 0; i < header.n_fields; i++) {
			fields[i].type = skd_slice_load(spec->fields, i);
			fields[i].name = existing ? existing[i].name : spec->names[i];
			fields[i].input = existing
				? existing[i].input
				: (spec->inputs ? spec->inputs[i] : 0);
		}
		if (table) {
			ok = skd_type_intern_candidate(table, ctx, &made->base, type);
		} else {
			ok = skd_type_commit_payload(ctx, allocator, &made->base);
			*type = &made->base;
		}
	}
	if (scratch) {
		skd_release_scratch(ctx, scratch);
	}
	return ok;
}

SKDBool skd_type_make_struct(SKDTypeTable* table, SKDContext* ctx, const SKDAllocator* allocator,
                             const SKDStructSpec* spec, const SKDType** type)
{
	return skd_type_make_struct_in(table, ctx, allocator, spec, SKD_NULLPTR, type);
}

SKDBool skd_type_make_enum(SKDTypeTable* table, SKDContext* ctx, const SKDAllocator* allocator,
                           SKDString name, const SKDType* underlying, SKDEnums enums,
                           const SKDType** type)
{
	const SKDLength count = skd_slice_length(enums);
	SKDTypeEnum header;
	skd_memory_fill(&header, 0, sizeof header);
	header.base.kind = SKD_TYPE_KIND_ENUM;
	header.name = name;
	header.underlying = underlying;
	header.n_enums = (SKDUint32)count;
	const SKDLength size = skd_type_byte_size(&header.base);
	SKDArena* const scratch = table ? skd_acquire_scratch(ctx) : SKD_NULLPTR;
	const SKDAllocator* const target = table ? &scratch->allocator : allocator;
	SKDTypeEnum* const made = (SKDTypeEnum*)skd_alloc(ctx, target, size, 8, true);
	SKDBool ok = made != SKD_NULLPTR;
	if (ok) {
		*made = header;
		if (count != 0) {
			skd_memory_copy((void*)skd_type_enum_items_(made), skd_slice_data(enums),
				sizeof(SKDEnumerator) * count);
		}
		if (table) {
			ok = skd_type_intern_candidate(table, ctx, &made->base, type);
		} else {
			ok = skd_type_commit_payload(ctx, allocator, &made->base);
			*type = &made->base;
		}
	}
	if (scratch) {
		skd_release_scratch(ctx, scratch);
	}
	return ok;
}

SKDBool skd_type_make_domain(SKDTypeTable* table, SKDContext* ctx, const SKDAllocator* allocator,
                             SKDString name, const SKDType* underlying, SKDRanges ranges,
                             const SKDType** type)
{
	const SKDLength count = skd_slice_length(ranges);
	SKDTypeDomain header;
	skd_memory_fill(&header, 0, sizeof header);
	header.base.kind = SKD_TYPE_KIND_DOMAIN;
	header.name = name;
	header.underlying = underlying;
	header.n_ranges = count;
	const SKDLength size = skd_type_byte_size(&header.base);
	SKDArena* const scratch = table ? skd_acquire_scratch(ctx) : SKD_NULLPTR;
	const SKDAllocator* const target = table ? &scratch->allocator : allocator;
	SKDTypeDomain* const made = (SKDTypeDomain*)skd_alloc(ctx, target, size, 8, true);
	SKDBool ok = made != SKD_NULLPTR;
	if (ok) {
		*made = header;
		SKDTypeRange* const out = (SKDTypeRange*)skd_type_domain_ranges_(made);
		for (SKDLength i = 0; i < count; i++) {
			const SKDRange r = skd_slice_load(ranges, i);
			out[i].low = r.low;
			out[i].high = r.high;
		}
		if (table) {
			ok = skd_type_intern_candidate(table, ctx, &made->base, type);
		} else {
			ok = skd_type_commit_payload(ctx, allocator, &made->base);
			*type = &made->base;
		}
	}
	if (scratch) {
		skd_release_scratch(ctx, scratch);
	}
	return ok;
}

// Rebuild 'source' with replaced parts, args, and optional new name (for clone and substitute).
static SKDBool skd_type_rebuild(SKDTypeTable* table, SKDContext* ctx, const SKDType* source,
                                const SKDType* const* parts, SKDLength n_parts, const SKDArg* args,
                                SKDLength n_args, const SKDString* renamed, const SKDType** out)
{
	const SKDArgs arg_slice = { (SKDArg*)args, n_args };
	switch (source->kind) {
	case SKD_TYPE_KIND_SCALAR: case SKD_TYPE_KIND_SPACE: case SKD_TYPE_KIND_SAMPLER:
	case SKD_TYPE_KIND_POISON: case SKD_TYPE_KIND_INFER:
		*out = source;
		return true;
	case SKD_TYPE_KIND_VECTOR: case SKD_TYPE_KIND_MATRIX: case SKD_TYPE_KIND_ARRAY:
		return skd_type_intern_counted(table, ctx, (SKDTypeKind)source->kind, parts[0], args[0], out);
	case SKD_TYPE_KIND_TABLE:
		return skd_type_intern_table(table, ctx, parts[0], parts[1], out);
	case SKD_TYPE_KIND_REF:
		return skd_type_intern_ref_in(table, ctx, parts[0], parts[1], out);
	case SKD_TYPE_KIND_IMAGE: {
		const SKDTypeImage* const img = skd_type_as_image(source);
		const SKDImageInfo info = {
			img->dimensions, (SKDImageKind)img->image_kind, skd_type_is_layered_(img),
			skd_type_is_multisampled_(img)
		};
		return skd_type_intern_image(table, ctx, parts[0], info, args[0], args[1], out);
	}
	case SKD_TYPE_KIND_TUPLE:
		return skd_type_intern_tuple(table, ctx, parts, n_parts, out);
	case SKD_TYPE_KIND_PARAM: {
		const SKDTypeParam* const p = skd_type_as_param(source);
		const SKDType* const held = n_parts != 0 ? parts[0] : SKD_NULLPTR;
		return skd_type_intern_param(table, ctx, p->name, p->index, (SKDBound)p->bound, held,
			skd_type_param_values_(p), out);
	}
	case SKD_TYPE_KIND_FN: {
		const SKDTypeFn* const f = skd_type_as_fn(source);
		return skd_type_intern_fn(table, ctx, parts[0], renamed ? *renamed : f->name,
			arg_slice, out);
	}
	case SKD_TYPE_KIND_SIG: {
		const SKDTypeSig* const s = skd_type_as_sig(source);
		const SKDSigSpec spec = {
			parts[0], skd_agg(SKDTypes){ (const SKDType**)parts + 1, n_parts - 1 }, arg_slice,
			s->consts, s->implicits, s->contexts, skd_type_is_const_fn_(s)
		};
		return skd_type_make_sig(table, ctx, &spec, out);
	}
	case SKD_TYPE_KIND_STRUCT: {
		const SKDTypeStruct* const s = skd_type_as_struct(source);
		const SKDStructSpec spec = {
			renamed ? *renamed : s->name, skd_agg(SKDTypes){ (const SKDType**)parts, n_parts },
			SKD_NULLPTR, SKD_NULLPTR, arg_slice, s->operand,
			(SKDUint8)(s->struct_flags & ~SKD_STRUCT_DATA), (SKDLayoutRule)s->layout
		};
		return skd_type_make_struct_in(table, ctx, table->allocator, &spec,
			skd_type_struct_fields_(s), out);
	}
	case SKD_TYPE_KIND_ENUM: {
		const SKDTypeEnum* const e = skd_type_as_enum(source);
		return skd_type_make_enum(table, ctx, table->allocator, renamed ? *renamed : e->name,
			parts[0], skd_type_enums_(e), out);
	}
	case SKD_TYPE_KIND_DOMAIN: {
		const SKDTypeDomain* const d = skd_type_as_domain(source);
		const SKDTypeRange* const src = skd_type_domain_ranges_(d);
		SKDArena* const scratch = skd_acquire_scratch(ctx);
		SKDRange* const copy = SKD_ALLOC_ARRAY(ctx, &scratch->allocator, SKDRange, d->n_ranges, false);
		SKDBool ok = d->n_ranges == 0 || copy != SKD_NULLPTR;
		if (ok) {
			for (SKDLength i = 0; i < d->n_ranges; i++) {
				copy[i].low = src[i].low;
				copy[i].high = src[i].high;
			}
			ok = skd_type_make_domain(table, ctx, table->allocator, renamed ? *renamed : d->name,
				parts[0], skd_agg(SKDRanges){ copy, d->n_ranges }, out);
		}
		skd_release_scratch(ctx, scratch);
		return ok;
	}
	default:
		*out = source;
		return true;
	}
}

void skd_type_cloner_init(SKDTypeCloner* cloner, SKDContext* ctx, SKDTypeTable* table) {
	skd_memory_fill(cloner, 0, sizeof *cloner);
	cloner->ctx = ctx;
	cloner->table = table;
	skd_acquire_scratch_map(cloner->ctx, &cloner->clones, 64);
	skd_acquire_scratch_map(cloner->ctx, &cloner->nominals, 16);
}

void skd_type_cloner_fini(SKDTypeCloner* cloner) {
	skd_release_scratch_map(cloner->ctx, &cloner->clones);
	skd_release_scratch_map(cloner->ctx, &cloner->nominals);
}

void skd_type_clone(SKDTypeCloner* cloner, SKDString prefix, const SKDType* source,
                    const SKDType** type)
{
	SKDContext* const ctx = cloner->ctx;
	SKDUint32 found = 0;
	if (skd_map_find(skd_pointer, &cloner->clones, source, &found)) {
		*type = cloner->clones.values[found];
		return;
	}
	const SKDLength count = skd_type_part_count_(source);
	const SKDLength arity = skd_type_arg_count_(source);
	SKDArena* const scratch = skd_acquire_scratch(ctx);
	const SKDAllocator* const allocator = &scratch->allocator;
	const SKDType** const parts = SKD_ALLOC_ARRAY(ctx, allocator, const SKDType*, count, false);
	SKDArg* const args = SKD_ALLOC_ARRAY(ctx, allocator, SKDArg, arity, false);
	for (SKDLength i = 0; i < count; i++) {
		skd_type_clone(cloner, prefix, skd_type_part_(source, i), &parts[i]);
	}
	for (SKDLength i = 0; i < arity; i++) {
		args[i] = skd_type_arg_(source, i);
		skd_type_clone(cloner, prefix, args[i].type, &args[i].type);
	}
	const SKDBool nominal = SKD_TYPE_KINDS[source->kind].nominal;
	SKDString qualified = SKD_STRING("");
	const SKDString* renamed = SKD_NULLPTR;
	if (nominal || source->kind == SKD_TYPE_KIND_FN) {
		const SKDString name = source->kind == SKD_TYPE_KIND_FN
			? skd_type_as_fn(source)->name
			: skd_type_nominal_name_(source);
		skd_string_qualify(ctx, allocator, prefix, name, &qualified);
		renamed = &qualified;
	}
	skd_type_rebuild(cloner->table, ctx, source, parts, count, args, arity, renamed, type);
	if (skd_type_is_nominal_(source)) {
		if (!skd_map_find(skd_string, &cloner->nominals, qualified, &found)) {
			skd_map_insert(ctx, skd_string, &cloner->nominals, skd_type_nominal_name_(*type), *type);
		} else if (cloner->nominals.values[found] != *type) {
			cloner->different = cloner->nominals.values[found];
		}
	}
	skd_release_scratch(ctx, scratch);
	skd_map_insert(ctx, skd_pointer, &cloner->clones, source, *type);
}

typedef struct SKDTypeWalk SKDTypeWalk;
struct SKDTypeWalk {
	SKDContext*            ctx;
	SKDTypeTable*          table;
	SKDArg*                bindings;
	SKDTable               seen;
	SKDVec(const SKDType*) types;
};

typedef struct SKDTypePair SKDTypePair;
struct SKDTypePair {
	const SKDTypeWalk* walk;
	const SKDType*     pattern;
	const SKDType*     type;
};

static void skd_type_walk_init(SKDTypeWalk* walk, SKDContext* ctx, SKDTypeTable* table,
                               SKDArg* bindings)
{
	walk->ctx = ctx;
	walk->table = table;
	walk->bindings = bindings;
	walk->seen = skd_acquire_scratch_table(ctx);
	walk->types = skd_acquire_scratch_vec(walk->ctx, const SKDType*, 8);
}

static void skd_type_walk_fini(SKDTypeWalk* walk) {
	skd_release_scratch_vec(walk->ctx, walk->types);
	skd_release_scratch_table(walk->ctx, &walk->seen);
}

static SKDBool skd_type_pair_same(const void* udata, SKDUint32 id, const void* key) {
	(void)key;
	const SKDTypePair* const pair = (const SKDTypePair*)udata;
	return pair->walk->types[id] == pair->pattern && pair->walk->types[id + 1] == pair->type;
}

static SKDBool skd_type_deduce_in(SKDTypeWalk* walk, const SKDType* pattern, const SKDType* type);

static SKDBool skd_arg_deduce_in(SKDTypeWalk* walk, SKDArg pattern, SKDArg arg) {
	const SKDType* const param = pattern.type;
	if (skd_arg_has_value(pattern) || !skd_type_is_generic_(param)) {
		return skd_arg_equal(pattern, arg);
	} else if (skd_type_is_const_param_(param)) {
		SKDArg* const bound = &walk->bindings[skd_type_as_param(param)->index];
		if (!bound->type) {
			*bound = arg;
		}
		return skd_arg_equal(*bound, arg);
	}
	return !skd_arg_has_value(arg) && skd_type_deduce_in(walk, param, arg.type);
}

static SKDBool skd_type_deduce_in(SKDTypeWalk* walk, const SKDType* pattern, const SKDType* type) {
	const SKDTypePair pair = { walk, pattern, type };
	const SKDUint64 key = skd_hash_pointer(skd_hash_key(pattern), type);
	SKDUint32 found = 0;
	if (!skd_type_is_generic_(pattern)) {
		return pattern == type;
	} else if (pattern->kind == SKD_TYPE_KIND_PARAM) {
		SKDArg* const bound = &walk->bindings[skd_type_as_param(pattern)->index];
		if (!bound->type) {
			*bound = skd_arg_of(type);
		}
		return bound->type == type && !skd_arg_has_value(*bound);
	}
	const SKDLength n_parts = skd_type_part_count_(pattern);
	const SKDLength n_args = skd_type_arg_count_(pattern);
	if (pattern->kind != type->kind || n_parts != skd_type_part_count_(type)
	 || n_args != skd_type_arg_count_(type) || !skd_type_attributes_equal(pattern, type))
	{
		return false;
	} else if (skd_table_find(&walk->seen, key, skd_type_pair_same, &pair, SKD_NULLPTR, &found)) {
		return true;
	}
	SKDContext* const ctx = walk->ctx;
	skd_table_insert(ctx, &walk->seen, key, (SKDUint32)skd_vec_length(walk->types));
	skd_vec_push(ctx, walk->types, pattern);
	skd_vec_push(ctx, walk->types, type);
	for (SKDLength i = 0; i < n_parts; i++) {
		if (!skd_type_deduce_in(walk, skd_type_part_(pattern, i), skd_type_part_(type, i))) {
			return false;
		}
	}
	const SKDBool counts =
		pattern->kind == SKD_TYPE_KIND_ARRAY || pattern->kind == SKD_TYPE_KIND_IMAGE;
	for (SKDLength i = 0; i < n_args; i++) {
		const SKDArg want = skd_type_arg_(pattern, i);
		const SKDArg have = skd_type_arg_(type, i);
		const SKDBool open = skd_arg_has_value(have) && skd_arg_count(have) == 0;
		if ((counts && open && !skd_arg_has_value(want)) || !skd_arg_deduce_in(walk, want, have)) {
			return false;
		}
	}
	return true;
}

SKDBool skd_type_deduce(SKDContext* ctx, const SKDType* pattern, const SKDType* type,
                        SKDArg* bindings)
{
	SKDTypeWalk walk;
	walk.bindings = bindings;
	if (!skd_type_is_generic_(pattern) || pattern->kind == SKD_TYPE_KIND_PARAM) {
		return skd_type_deduce_in(&walk, pattern, type);
	}
	skd_type_walk_init(&walk, ctx, SKD_NULLPTR, bindings);
	const SKDBool bound = skd_type_deduce_in(&walk, pattern, type);
	skd_type_walk_fini(&walk);
	return bound;
}

static const SKDType* skd_type_substitute_in(SKDTypeWalk* walk, const SKDType* type);

static SKDArg skd_arg_substitute_in(SKDTypeWalk* walk, SKDArg arg) {
	if (skd_arg_has_value(arg) || !skd_type_is_generic_(arg.type)) {
		return arg;
	} else if (skd_type_is_const_param_(arg.type)) {
		return walk->bindings[skd_type_as_param(arg.type)->index];
	}
	arg.type = skd_type_substitute_in(walk, arg.type);
	return arg;
}

static const SKDType* skd_type_substitute_in(SKDTypeWalk* walk, const SKDType* type) {
	SKDUint32 id = 0;
	if (type->kind == SKD_TYPE_KIND_PARAM) {
		return walk->bindings[skd_type_as_param(type)->index].type;
	} else if (!skd_type_is_generic_(type)) {
		return type;
	} else if (skd_table_find_key(&walk->seen, skd_hash_key(type), &id)) {
		return walk->types[id];
	}
	SKDContext* const ctx = walk->ctx;
	const SKDLength count = skd_type_part_count_(type);
	const SKDLength arity = skd_type_arg_count_(type);
	SKDArena* const scratch = skd_acquire_scratch(ctx);
	const SKDType** const parts =
		SKD_ALLOC_ARRAY(ctx, &scratch->allocator, const SKDType*, count, false);
	SKDArg* const args = SKD_ALLOC_ARRAY(ctx, &scratch->allocator, SKDArg, arity, false);
	const SKDType* result = type;
	for (SKDLength i = 0; i < count; i++) {
		parts[i] = skd_type_substitute_in(walk, skd_type_part_(type, i));
	}
	for (SKDLength i = 0; i < arity; i++) {
		args[i] = skd_arg_substitute_in(walk, skd_type_arg_(type, i));
	}
	skd_type_rebuild(walk->table, ctx, type, parts, count, args, arity, SKD_NULLPTR, &result);
	skd_release_scratch(ctx, scratch);
	id = (SKDUint32)skd_vec_length(walk->types);
	skd_table_insert(ctx, &walk->seen, skd_hash_key(type), id);
	skd_vec_push(ctx, walk->types, result);
	return result;
}

void skd_type_substitute(SKDTypeTable* table, SKDContext* ctx, const SKDType* type,
                         const SKDArg* bindings, const SKDType** result)
{
	SKDTypeWalk walk;
	walk.bindings = (SKDArg*)bindings;
	if (type->kind == SKD_TYPE_KIND_PARAM || !skd_type_is_generic_(type)) {
		*result = skd_type_substitute_in(&walk, type);
		return;
	}
	skd_type_walk_init(&walk, ctx, table, (SKDArg*)bindings);
	*result = skd_type_substitute_in(&walk, type);
	skd_type_walk_fini(&walk);
}

// Printing.

static void skd_type_print_constant(SKDStream* stream, const SKDType* type, const SKDUint64* values,
                                    SKDLength* at)
{
	const SKDType* const scalar = skd_type_underlying_(type);
	if (scalar->kind != SKD_TYPE_KIND_SCALAR) {
		skd_stream_print(stream, SKD_STRING("{ "));
		for (SKDLength n = skd_type_length(type), i = 0; i < n; i++) {
			skd_stream_print(stream, i != 0 ? SKD_STRING(", ") : SKD_STRING(""));
			skd_type_print_constant(stream, skd_type_member(type, i), values, at);
		}
		skd_stream_print(stream, SKD_STRING(" }"));
		return;
	}
	const SKDScalarKind kind = skd_type_as_scalar(scalar)->scalar.kind;
	const SKDUint64 value = values[(*at)++];
	const SKDFloat64 real = skd_f32_from_bits((SKDUint32)value);
	const SKDFloat64 size = SKD_ABS(real);
	const SKDBool integral = size < skd_f64_pow2(SKD_F64_MANTISSA + 1)
	                      && size == (SKDFloat64)(SKDUint64)size;
	if (kind == SKD_SCALAR_KIND_BOOL) {
		skd_stream_print(stream, value != 0 ? SKD_STRING("true") : SKD_STRING("false"));
	} else if (kind == SKD_SCALAR_KIND_SINT) {
		skd_fmt(stream, "{}", (SKDSint64)value);
	} else if (kind == SKD_SCALAR_KIND_FLOAT && integral) {
		skd_fmt(stream, "{}.0", (SKDSint64)real);
	} else if (kind == SKD_SCALAR_KIND_FLOAT) {
		skd_fmt(stream, "{:a}", real);
	} else {
		skd_fmt(stream, "{}", value);
	}
}

static void skd_type_print_values(SKDStream* stream, SKDRanges values) {
	for skd_slice_enumerate(i, values) {
		const SKDRange range = skd_slice_load(values, i);
		skd_stream_print(stream, i != 0 ? SKD_STRING(", ") : SKD_STRING(" in "));
		if (range.low == range.high) {
			skd_fmt(stream, "{}", range.low);
		} else if (range.high == 0xffffffffu) {
			skd_fmt(stream, "{}..", range.low);
		} else {
			skd_fmt(stream, "{}..={}", range.low, range.high);
		}
	}
}

static void skd_type_print_value(SKDStream* stream, SKDArg arg, SKDTypes* open) {
	if (skd_arg_has_value(arg)) {
		SKDLength at = 0;
		skd_type_print_constant(stream, arg.type, skd_slice_data(arg.value), &at);
	} else {
		skd_type_print_open(stream, arg.type, open);
	}
}

void skd_type_print_arg(SKDStream* stream, SKDArg arg) {
	SKDTypes open = skd_agg(SKDTypes){ SKD_NULLPTR, 0 };
	skd_type_print_value(stream, arg, &open);
}

static SKDBool skd_type_arg_valued(SKDArg arg) {
	return skd_arg_has_value(arg) || skd_type_is_const_param_(arg.type);
}

static SKDLength skd_type_count_type_args(SKDArgs args) {
	for skd_slice_enumerate(i, args) {
		if (skd_type_arg_valued(skd_slice_load(args, i))) {
			return i;
		}
	}
	return skd_slice_length(args);
}

#define skd_type_print_args(stream, lead, args, close, open) \
	skd_type_print_args_((stream), SKD_STRING(lead), (args), SKD_STRING(close), (open))

static void skd_type_print_args_(SKDStream* stream, SKDString lead, SKDArgs args, SKDString close,
                                 SKDTypes* open)
{
	for skd_slice_enumerate(i, args) {
		skd_stream_print(stream, i != 0 ? SKD_STRING(", ") : lead);
		skd_type_print_value(stream, skd_slice_load(args, i), open);
	}
	skd_stream_print(stream, skd_slice_length(args) != 0 ? close : SKD_STRING(""));
}

void skd_type_print_generics(SKDStream* stream, SKDArgs generics) {
	for skd_slice_enumerate(i, generics) {
		const SKDArg generic = skd_slice_load(generics, i);
		const SKDType* const part = generic.type;
		skd_stream_print(stream, i == 0 ? SKD_STRING("[") : SKD_STRING(", "));
		if (part->kind != SKD_TYPE_KIND_PARAM || skd_arg_has_value(generic)) {
			skd_type_print_arg(stream, generic);
		} else {
			const SKDTypeParam* const param = skd_type_as_param(part);
			if (skd_type_is_const_param_(part) || skd_type_is_fn_(part)) {
				skd_fmt(stream, "{}: {}", param->name, param->type);
				skd_type_print_values(stream, skd_type_param_values_(param));
			} else {
				skd_fmt(stream, "{}: {}", param->name, skd_type_bound_name((SKDBound)param->bound));
			}
		}
	}
	skd_stream_print(stream, skd_slice_length(generics) != 0 ? SKD_STRING("]") : SKD_STRING(""));
}

static void skd_type_print_count(SKDStream* stream, SKDString kind, SKDBool counted, SKDArg count,
                                 SKDTypes* open)
{
	if (counted && (!skd_arg_has_value(count) || skd_arg_count(count) != 0)) {
		skd_fmt(stream, "[{}; ", kind);
		skd_type_print_value(stream, count, open);
		skd_stream_print_char(stream, ']');
	} else if (counted) {
		skd_fmt(stream, "[{}; _]", kind);
	}
}

static SKDBool skd_type_opens(SKDTypes* open, const SKDType* type) {
	for skd_slice_enumerate(i, *open) {
		if (skd_slice_load(*open, i) == type) {
			skd_slice_store(*open, i, SKD_NULLPTR);
			return true;
		}
	}
	return false;
}

void skd_type_print(SKDStream* stream, const SKDType* type) {
	SKDTypes open = skd_agg(SKDTypes){ SKD_NULLPTR, 0 };
	skd_type_print_open(stream, type, &open);
}

void skd_type_print_open(SKDStream* stream, const SKDType* type, SKDTypes* open) {
	if (!type || type->kind == SKD_TYPE_KIND_POISON || type->kind == SKD_TYPE_KIND_INFER) {
		skd_stream_print(stream, SKD_STRING("?"));
		return;
	}
	const SKDString name = skd_type_scalar_name(skd_type_scalar_of(type));
	if (type->kind == SKD_TYPE_KIND_SCALAR) {
		skd_stream_print(stream, skd_type_scalar_name(skd_type_as_scalar(type)->scalar));
	} else if (type->kind == SKD_TYPE_KIND_SPACE) {
		skd_stream_print(stream, skd_type_space_name(skd_type_as_space(type)->space));
	} else if (type->kind == SKD_TYPE_KIND_PARAM) {
		skd_stream_print(stream, skd_type_opens(open, type) ? SKD_STRING("const ") : SKD_STRING(""));
		skd_stream_print(stream, skd_type_as_param(type)->name);
	} else if (type->kind == SKD_TYPE_KIND_FN) {
		skd_fmt(stream, "@{}", skd_type_as_fn(type)->name);
		skd_type_print_args(stream, "[", skd_type_generics_(type), "]", open);
	} else if (type->kind == SKD_TYPE_KIND_VECTOR && !skd_type_is_generic_(type)) {
		skd_fmt(stream, "{}x{}", name, skd_type_lanes_(type));
	} else if (type->kind == SKD_TYPE_KIND_MATRIX && !skd_type_is_generic_(type)) {
		skd_fmt(stream, "{}x{}x{}", name, skd_type_cols(type), skd_type_rows(type));
	} else if (skd_type_is_counted_(type)) {
		const SKDString kind = SKD_TYPE_KINDS[type->kind].text;
		skd_type_print_count(stream, kind, true, skd_type_count_arg(type), open);
		skd_type_print_open(stream, skd_type_as_counted(type)->elem, open);
	} else if (type->kind == SKD_TYPE_KIND_TABLE) {
		skd_stream_print(stream, SKD_STRING("[table; "));
		skd_type_print_open(stream, skd_type_key(type), open);
		skd_stream_print_char(stream, ']');
		skd_type_print_open(stream, skd_type_as_keyed(type)->parts[1], open);
	} else if (skd_type_is_key_(type)) {
		skd_stream_print(stream, skd_type_nominal_name_(type));
	} else if (type->kind == SKD_TYPE_KIND_STRUCT) {
		const SKDArgs generics = skd_type_generics_(type);
		const SKDLength count = skd_slice_length(generics);
		const SKDLength n_types = skd_type_count_type_args(generics);
		const SKDArgs types = skd_agg(SKDArgs){ skd_slice_data(generics), n_types };
		const SKDArgs values = skd_agg(SKDArgs){ skd_slice_addr(generics, n_types), count - n_types };
		skd_stream_print(stream, skd_type_as_struct(type)->name);
		skd_type_print_args(stream, "![", types, "]", open);
		skd_type_print_args(stream, "!(", values, ")", open);
	} else if (type->kind == SKD_TYPE_KIND_SIG) {
		const SKDTypeSig* const sig = skd_type_as_sig(type);
		const SKDTypes params = skd_type_params_(sig);
		const SKDString keyword = skd_type_is_const_fn_(sig)
			? SKD_STRING("const fn")
			: SKD_STRING("fn");
		const SKDArgs generics = skd_type_generics_(type);
		const SKDLength n_types = skd_type_count_type_args(generics);
		SKDLength at = skd_type_static_first_(sig);
		const SKDBool valued = at < skd_slice_length(generics)
		                    && skd_type_arg_valued(skd_slice_load(generics, at));
		const SKDLength contexts = skd_type_contexts_first_(sig);
		skd_stream_print(stream, keyword);
		skd_type_print_generics(stream, skd_agg(SKDArgs){ skd_slice_data(generics), n_types });
		skd_stream_print_char(stream, '(');
		for (SKDLength i = 0; i < contexts; i++) {
			const SKDBool constant = skd_type_is_const_param_at_(sig, i);
			const SKDType* const param = constant && valued
				? skd_slice_addr(generics, at++)->type
				: SKD_NULLPTR;
			skd_stream_print(stream, i != 0 ? SKD_STRING(", ") : SKD_STRING(""));
			if (param && param->kind == SKD_TYPE_KIND_PARAM) {
				const SKDTypeParam* const p = skd_type_as_param(param);
				skd_fmt(stream, "const {}: {}", p->name, p->type);
				skd_type_print_values(stream, skd_type_param_values_(p));
			} else {
				skd_stream_print(stream, constant ? SKD_STRING("const ") : SKD_STRING(""));
				skd_type_print_open(stream, skd_slice_load(params, i), open);
			}
		}
		skd_stream_print(stream, SKD_STRING(") -> "));
		skd_type_print_open(stream, sig->result, open);
		for (SKDLength n = skd_slice_length(params), i = contexts; i < n; i++) {
			skd_stream_print(stream, i == contexts ? SKD_STRING(" with (") : SKD_STRING(", "));
			skd_type_print_open(stream, skd_slice_load(params, i), open);
			skd_stream_print(stream, i + 1 == n ? SKD_STRING(")") : SKD_STRING(""));
		}
	} else if (type->kind == SKD_TYPE_KIND_TUPLE) {
		const SKDTypeTuple* const t = skd_type_as_tuple(type);
		const SKDType* const* const elems = skd_type_tuple_elems_(t);
		skd_stream_print_char(stream, '(');
		for (SKDLength i = 0; i < t->n_elems; i++) {
			skd_stream_print(stream, i != 0 ? SKD_STRING(", ") : SKD_STRING(""));
			skd_type_print_open(stream, elems[i], open);
		}
		skd_stream_print_char(stream, ')');
	} else if (type->kind == SKD_TYPE_KIND_REF) {
		skd_stream_print_char(stream, '&');
		skd_type_print_open(stream, skd_type_space_of(type), open);
		skd_stream_print_char(stream, ' ');
		skd_type_print_open(stream, skd_type_nonref_(type), open);
	} else if (type->kind == SKD_TYPE_KIND_IMAGE) {
		const SKDTypeImage* const image = skd_type_as_image(type);
		skd_type_print_count(stream, SKD_STRING("layer"), skd_type_is_layered_(image),
			skd_type_image_arg_(image, 0), open);
		skd_fmt(stream, "[{}; {}]", SKD_TYPE_IMAGE_NAMES[image->image_kind],
			(SKDUint32)image->dimensions);
		skd_type_print_count(stream, SKD_STRING("array"), skd_type_is_multisampled_(image),
			skd_type_image_arg_(image, 1), open);
		skd_type_print_open(stream, image->texel, open);
	} else if (type->kind == SKD_TYPE_KIND_SAMPLER) {
		skd_stream_print(stream, SKD_STRING("sampler"));
	}
}
