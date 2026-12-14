#ifndef SKD_TYPE_H
#define SKD_TYPE_H

#include "skd_common.h"
#include "skd_table.h"

SKD_EXTERN_C_BEGIN

// Types in Shokado. SKDType is an 8-byte header embedded as the first member of each concrete
// SKDType* struct; variable-size kinds store their arrays inline after the header.

typedef struct SKDStream            SKDStream;
typedef struct SKDType              SKDType;
typedef struct SKDArg               SKDArg;
typedef struct SKDScalarType        SKDScalarType;
typedef struct SKDImageInfo         SKDImageInfo;
typedef struct SKDEnumerator        SKDEnumerator;
typedef struct SKDRange             SKDRange;
typedef struct SKDTypeRange         SKDTypeRange;
typedef struct SKDTypeField         SKDTypeField;
typedef struct SKDStructSpec        SKDStructSpec;
typedef struct SKDSigSpec           SKDSigSpec;
typedef struct SKDTypeScalar        SKDTypeScalar;
typedef struct SKDTypeSpace         SKDTypeSpace;
typedef struct SKDTypeRef           SKDTypeRef;
typedef struct SKDTypeCounted       SKDTypeCounted;
typedef struct SKDTypeKeyed         SKDTypeKeyed;
typedef struct SKDTypeImage         SKDTypeImage;
typedef struct SKDTypeTuple         SKDTypeTuple;
typedef struct SKDTypeParam         SKDTypeParam;
typedef struct SKDTypeFn            SKDTypeFn;
typedef struct SKDTypeSig           SKDTypeSig;
typedef struct SKDTypeStruct        SKDTypeStruct;
typedef struct SKDTypeEnum          SKDTypeEnum;
typedef struct SKDTypeDomain        SKDTypeDomain;
typedef struct SKDTypeTable         SKDTypeTable;
typedef struct SKDTypeCloner        SKDTypeCloner;
typedef struct SKDTypeKindRow       SKDTypeKindRow;
typedef struct SKDImageDimensionRow SKDImageDimensionRow;

typedef SKDSlice(const SKDType*)  SKDTypes;
typedef SKDSlice(SKDTypeField)    SKDTypeFields;
typedef SKDSlice(SKDEnumerator)   SKDEnums;
typedef SKDSlice(SKDRange)        SKDRanges;
typedef SKDSlice(SKDArg)          SKDArgs;
typedef SKDSlice(const SKDUint64) SKDValues;

#define SKD_TYPE_SPANS      16
#define SKD_TYPE_SIZE_LIMIT (2ull << 30)
#define SKD_TYPE_ANY_COUNT  0xffffffffu

// Deepest nesting of types, counting every level from the type to its scalars.
#define SKD_TYPE_DEPTH (SKD_DEPTH / 16)

enum SKDSpace {
#define SKD(name, ...) SKD_SPACE_##name,
#include "tab/space.inl"
	SKD_SPACE_COUNT
};
typedef enum SKDSpace SKDSpace;

enum SKDScalarKind {
#define SKD(name, ...) SKD_SCALAR_KIND_##name,
#include "tab/scalar_kind.inl"
};
typedef enum SKDScalarKind SKDScalarKind;

enum SKDScalarKinds {
	SKD_KINDS_BOOL    = 1u << SKD_SCALAR_KIND_BOOL,
	SKD_KINDS_SINT    = 1u << SKD_SCALAR_KIND_SINT,
	SKD_KINDS_UINT    = 1u << SKD_SCALAR_KIND_UINT,
	SKD_KINDS_INT     = SKD_KINDS_SINT | SKD_KINDS_UINT,
	SKD_KINDS_FLOAT   = 1u << SKD_SCALAR_KIND_FLOAT,
	SKD_KINDS_NUMBER  = SKD_KINDS_INT | SKD_KINDS_FLOAT,
	SKD_KINDS_BITWISE = SKD_KINDS_INT | SKD_KINDS_BOOL,
	SKD_KINDS_ANY     = SKD_KINDS_NUMBER | SKD_KINDS_BOOL
};
typedef enum SKDScalarKinds SKDScalarKinds;

enum SKDTypeKind {
#define SKD(name, ...) SKD_TYPE_KIND_##name,
#include "tab/type_kind.inl"
	SKD_TYPE_KIND_COUNT
};
typedef enum SKDTypeKind SKDTypeKind;

struct SKDTypeKindRow {
	SKDString text;
	SKDBool   ir;
	SKDUint32 least;
	SKDUint32 most;
	SKDUint32 args;
	SKDUint64 low;
	SKDUint64 high;
	SKDUint32 first;
	SKDUint32 lanes;
	SKDBool   nominal;
	SKDBool   aggregate;
};

SKD_API extern const SKDTypeKindRow SKD_TYPE_KINDS[];

enum SKDBound {
#define SKD(name, ...) SKD_BOUND_##name,
#include "tab/bound.inl"
	SKD_BOUND_COUNT
};
typedef enum SKDBound SKDBound;

enum SKDStructFlag {
	SKD_STRUCT_BOUND   = 1,
	SKD_STRUCT_DATA    = 2,
	SKD_STRUCT_FEATURE = 4
};
typedef enum SKDStructFlag SKDStructFlag;

enum SKDLayoutRule {
#define SKD(name, ...) SKD_LAYOUT_##name,
#include "tab/layout.inl"
	SKD_LAYOUT_COUNT
};
typedef enum SKDLayoutRule SKDLayoutRule;

enum SKDImageKind {
#define SKD(name, ...) SKD_IMAGE_##name,
#include "tab/image_kind.inl"
	SKD_IMAGE_KIND_COUNT
};
typedef enum SKDImageKind SKDImageKind;

enum SKDImageDimension {
#define SKD(name, ...) SKD_IMAGE_##name,
#include "tab/image_dimension.inl"
	SKD_IMAGE_DIMENSION_COUNT
};
typedef enum SKDImageDimension SKDImageDimension;

struct SKDImageDimensionRow {
	SKDUint32 dimensions;
	SKDUint32 coordinates;
	SKDUint32 sizes;
	SKDBool   layer_lane;
	SKDBool   layered;
	SKDBool   multisampled;
	SKDBool   flat;
	SKDBool   sparse;
	SKDBool   fetch;
};

SKD_API extern const SKDImageDimensionRow SKD_IMAGE_DIMENSIONS[];

struct SKDScalarType {
	SKDScalarKind kind;
	SKDUint32     bits;
};

struct SKDImageInfo {
	SKDUint32    dimensions; // 1, 2, or 3, or 6 for a cube
	SKDImageKind kind;
	SKDBool      layered;
	SKDBool      multisampled;
};

struct SKDEnumerator {
	SKDString name;
	SKDSint64 value;
};

struct SKDRange {
	SKDUint64 low;
	SKDUint64 high;
};

struct SKDArg {
	const SKDType* type;
	SKDValues      value;
};

enum SKDTypeFlag {
	SKD_TYPE_GENERIC            = 1 << 0,
	SKD_TYPE_HANDLES            = 1 << 1,
	SKD_TYPE_TEXELS             = 1 << 2,
	SKD_TYPE_PADDED             = 1 << 3, // ARRAY / MATRIX / TABLE
	SKD_TYPE_SAMPLED            = 1 << 4,
	SKD_TYPE_RUNTIME            = 1 << 5,
	// Kind-specific flags sharing non-overlapping base flag bits:
	SKD_TYPE_IMAGE_MULTISAMPLED = 1 << 3, // IMAGE
	SKD_TYPE_IMAGE_LAYERED      = 1 << 15, // IMAGE
	SKD_TYPE_SIG_CONST          = 1 << 15  // SIG
};
typedef enum SKDTypeFlag SKDTypeFlag;

#define SKD_TYPE_HEAP_SHIFT      6
#define SKD_TYPE_HEAP_MASK       3u
#define SKD_TYPE_DEPTH_SHIFT     8
#define SKD_TYPE_DEPTH_MASK      0x7fu
#define SKD_TYPE_ALIGN_MASK      0x0fu
#define SKD_TYPE_NATURAL_SHIFT   4
#define SKD_TYPE_CONTENT_SCALARS 8
#define SKD_TYPE_CONTENT_KINDS   12

SKD_STATIC_ASSERT(SKD_TYPE_CONTENT_SCALARS + SKD_SCALAR_KIND_FLOAT < SKD_TYPE_CONTENT_KINDS,
	SKDScalarKind);
SKD_STATIC_ASSERT(SKD_TYPE_CONTENT_KINDS + SKD_TYPE_KIND_INFER < 32, SKDTypeKind);
SKD_STATIC_ASSERT(SKD_TYPE_DEPTH + 1 <= SKD_TYPE_DEPTH_MASK, SKDTypeDepth);

struct SKDType {
	SKDUint8  kind;  // SKDTypeKind
	SKDUint8  align; // low 4 bits: align_log2, high 4 bits: natural_log2
	SKDUint16 flags; // SKDTypeFlag (0..5), heap (6..7), depth (8..14)
	SKDUint32 size;  // bytes, saturated at SKD_TYPE_SIZE_LIMIT + 1
};
SKD_STATIC_ASSERT(sizeof(SKDType) == 8, SKDType);

struct SKDTypeScalar {
	SKDType       base;
	SKDScalarType scalar;
};

struct SKDTypeSpace {
	SKDType  base;
	SKDSpace space;
};

struct SKDTypeRef {
	SKDType        base;
	const SKDType* parts[2]; // [0] target, [1] space
};

// Shared layout for VECTOR, MATRIX, and ARRAY.
struct SKDTypeCounted {
	SKDType        base;
	const SKDType* elem;
	const SKDType* param; // non-null for generic count parameter
	SKDUint64      count; // concrete count when param is null (0 = unsized array)
};

struct SKDTypeKeyed {
	SKDType        base;
	const SKDType* parts[2]; // [0] key (enum or domain), [1] elem
};

struct SKDTypeImage {
	SKDType        base;
	const SKDType* texel;
	const SKDType* count_params[2]; // [0] layers, [1] samples
	SKDUint64      counts[2];       // [0] layers, [1] samples
	SKDUint8       dimensions;
	SKDUint8       image_kind;
};

struct SKDTypeTuple {
	SKDType   base;
	SKDLength n_elems;
	// const SKDType* elems[n_elems]; (trailing)
};

struct SKDTypeParam {
	SKDType        base;
	SKDString      name;
	const SKDType* type; // null for type/space parameters
	SKDUint32      index;
	SKDUint8       bound;
	SKDUint16      n_values;
	// SKDRange values[n_values]; (trailing)
};
SKD_STATIC_ASSERT(sizeof(SKDTypeParam) == 40, SKDTypeParam);

struct SKDTypeFn {
	SKDType        base;
	SKDString      name;
	const SKDType* signature;
	SKDLength      n_args;
	// SKDArg args[n_args]; (trailing)
};

struct SKDTypeField {
	const SKDType* type;
	SKDString      name;
	SKDUint32      offset;
	SKDUint8       input; // 0 = data field, 1 + SKDIRContext = stage input
};
SKD_STATIC_ASSERT(sizeof(SKDTypeField) == 32, SKDTypeField);

struct SKDTypeSig {
	SKDType         base;
	const SKDType*  result;
	const SKDType** params;    // [regular..., contexts..., implicits...]
	SKDArg*         generics;
	SKDUint64       consts;    // bit i set when params[i] is a const param
	SKDUint16       n_params;
	SKDUint16       n_generics;
	SKDUint8        implicits; // count of trailing implicit params
	SKDUint8        contexts;  // count of 'with' context params before implicits
};
SKD_STATIC_ASSERT(sizeof(SKDTypeSig) == 48, SKDTypeSig);

struct SKDTypeStruct {
	SKDType   base;
	SKDString name;
	SKDArg*   args;
	SKDUint32 contexts;     // bitmask of SKDIRContext inputs in this struct tree
	SKDUint32 n_args;
	SKDUint16 operand;      // [[operand(N)]] mask for image-sampling option structs
	SKDUint8  struct_flags; // SKDStructFlag
	SKDUint8  layout;       // SKDLayoutRule
	SKDUint32 n_fields;
	// SKDTypeField fields[n_fields]; (trailing)
};
SKD_STATIC_ASSERT(sizeof(SKDTypeStruct) == 48, SKDTypeStruct);

struct SKDTypeEnum {
	SKDType        base;
	SKDString      name;
	const SKDType* underlying;
	SKDLength      n_enums;
	// SKDEnumerator items[n_enums]; (trailing)
};

struct SKDTypeRange {
	SKDUint64 low;
	SKDUint64 high;
	SKDUint64 position;
};

struct SKDTypeDomain {
	SKDType        base;
	SKDString      name;
	const SKDType* underlying;
	SKDUint64      count; // total distinct values across all ranges, capped at 2^32
	SKDLength      n_ranges;
	// SKDTypeRange ranges[n_ranges]; (trailing)
};

struct SKDStructSpec {
	SKDString        name;
	SKDTypes         fields;
	const SKDString* names;   // fields.length entries
	const SKDUint8*  inputs;  // optional; fields.length entries (0 or 1 + SKDIRContext)
	SKDArgs          args;
	SKDUint16        operand; // [[operand(N)]] mask for image-sampling option structs
	SKDUint8         flags;   // SKDStructFlag (BOUND, FEATURE; DATA is derived)
	SKDLayoutRule    layout;
};

struct SKDSigSpec {
	const SKDType* result;
	SKDTypes       params;
	SKDArgs        generics;
	SKDUint64      consts;
	SKDUint8       implicits;
	SKDUint8       contexts;
	SKDBool        constant;
};

#define SKD(name, ...) SKD_API extern const SKDTypeScalar SKD_TYPE_##name##_;
#include "tab/scalar.inl"
#define SKD_TYPE_B32 (SKD_TYPE_B32_.base)
#define SKD_TYPE_B8  (SKD_TYPE_B8_.base)
#define SKD_TYPE_B16 (SKD_TYPE_B16_.base)
#define SKD_TYPE_I8  (SKD_TYPE_I8_.base)
#define SKD_TYPE_I16 (SKD_TYPE_I16_.base)
#define SKD_TYPE_I32 (SKD_TYPE_I32_.base)
#define SKD_TYPE_I64 (SKD_TYPE_I64_.base)
#define SKD_TYPE_U8  (SKD_TYPE_U8_.base)
#define SKD_TYPE_U16 (SKD_TYPE_U16_.base)
#define SKD_TYPE_U32 (SKD_TYPE_U32_.base)
#define SKD_TYPE_U64 (SKD_TYPE_U64_.base)
#define SKD_TYPE_F16 (SKD_TYPE_F16_.base)
#define SKD_TYPE_F32 (SKD_TYPE_F32_.base)

SKD_API extern const SKDTypeTuple SKD_TYPE_VOID_;
#define SKD_TYPE_VOID (SKD_TYPE_VOID_.base)
SKD_API extern const SKDType SKD_TYPE_SAMPLER;
SKD_API extern const SKDType SKD_TYPE_POISON;
SKD_API extern const SKDType SKD_TYPE_UNRESOLVED;

struct SKDTypeTable {
	const SKDAllocator*    allocator;
	SKDSet(const SKDType*) types;
};

struct SKDTypeCloner {
	SKDContext*                            ctx;
	SKDTypeTable*                          table;
	const SKDType*                         different;
	SKDMap(const SKDType*, const SKDType*) clones;
	SKDMap(SKDString, const SKDType*)      nominals;
};

// Checked upcast to SKDType* (compile-time type checked) and debug-checked downcasts.

#if defined(__cplusplus)
SKD_EXTERN_C_END
SKD_INLINE const SKDType* skd_type_up(const SKDType* t) { return t; }
SKD_INLINE const SKDType* skd_type_up(const SKDTypeScalar* t) { return &t->base; }
SKD_INLINE const SKDType* skd_type_up(const SKDTypeSpace* t) { return &t->base; }
SKD_INLINE const SKDType* skd_type_up(const SKDTypeRef* t) { return &t->base; }
SKD_INLINE const SKDType* skd_type_up(const SKDTypeCounted* t) { return &t->base; }
SKD_INLINE const SKDType* skd_type_up(const SKDTypeKeyed* t) { return &t->base; }
SKD_INLINE const SKDType* skd_type_up(const SKDTypeImage* t) { return &t->base; }
SKD_INLINE const SKDType* skd_type_up(const SKDTypeTuple* t) { return &t->base; }
SKD_INLINE const SKDType* skd_type_up(const SKDTypeParam* t) { return &t->base; }
SKD_INLINE const SKDType* skd_type_up(const SKDTypeFn* t) { return &t->base; }
SKD_INLINE const SKDType* skd_type_up(const SKDTypeSig* t) { return &t->base; }
SKD_INLINE const SKDType* skd_type_up(const SKDTypeStruct* t) { return &t->base; }
SKD_INLINE const SKDType* skd_type_up(const SKDTypeEnum* t) { return &t->base; }
SKD_INLINE const SKDType* skd_type_up(const SKDTypeDomain* t) { return &t->base; }
SKD_EXTERN_C_BEGIN
#else
#define skd_type_up(x) ((const SKDType*)_Generic((x), \
	SKDType*: (x),        const SKDType*: (x), \
	SKDTypeScalar*: (x),  const SKDTypeScalar*: (x), \
	SKDTypeSpace*: (x),   const SKDTypeSpace*: (x), \
	SKDTypeRef*: (x),     const SKDTypeRef*: (x), \
	SKDTypeCounted*: (x), const SKDTypeCounted*: (x), \
	SKDTypeKeyed*: (x),   const SKDTypeKeyed*: (x), \
	SKDTypeImage*: (x),   const SKDTypeImage*: (x), \
	SKDTypeTuple*: (x),   const SKDTypeTuple*: (x), \
	SKDTypeParam*: (x),   const SKDTypeParam*: (x), \
	SKDTypeFn*: (x),      const SKDTypeFn*: (x), \
	SKDTypeSig*: (x),     const SKDTypeSig*: (x), \
	SKDTypeStruct*: (x),  const SKDTypeStruct*: (x), \
	SKDTypeEnum*: (x),    const SKDTypeEnum*: (x), \
	SKDTypeDomain*: (x),  const SKDTypeDomain*: (x)))
#endif

SKD_INLINE const SKDType* skd_type_cast_(const SKDType* type, SKDTypeKind want) {
	SKD_ASSERT(type->kind == want);
	(void)want;
	return type;
}

SKD_INLINE const SKDTypeCounted* skd_type_as_counted_(const SKDType* type) {
	SKD_ASSERT(SKD_TYPE_KINDS[type->kind].high != 0);
	return (const SKDTypeCounted*)type;
}

#define skd_type_cast(t, want) skd_type_cast_(skd_type_up(t), (want))
#define skd_type_as_scalar(t)  ((const SKDTypeScalar*)skd_type_cast((t), SKD_TYPE_KIND_SCALAR))
#define skd_type_as_space(t)   ((const SKDTypeSpace*)skd_type_cast((t), SKD_TYPE_KIND_SPACE))
#define skd_type_as_ref(t)     ((const SKDTypeRef*)skd_type_cast((t), SKD_TYPE_KIND_REF))
#define skd_type_as_counted(t) skd_type_as_counted_(skd_type_up(t))
#define skd_type_as_keyed(t)   ((const SKDTypeKeyed*)skd_type_cast((t), SKD_TYPE_KIND_TABLE))
#define skd_type_as_image(t)   ((const SKDTypeImage*)skd_type_cast((t), SKD_TYPE_KIND_IMAGE))
#define skd_type_as_tuple(t)   ((const SKDTypeTuple*)skd_type_cast((t), SKD_TYPE_KIND_TUPLE))
#define skd_type_as_param(t)   ((const SKDTypeParam*)skd_type_cast((t), SKD_TYPE_KIND_PARAM))
#define skd_type_as_fn(t)      ((const SKDTypeFn*)skd_type_cast((t), SKD_TYPE_KIND_FN))
#define skd_type_as_sig(t)     ((const SKDTypeSig*)skd_type_cast((t), SKD_TYPE_KIND_SIG))
#define skd_type_as_struct(t)  ((const SKDTypeStruct*)skd_type_cast((t), SKD_TYPE_KIND_STRUCT))
#define skd_type_as_enum(t)    ((const SKDTypeEnum*)skd_type_cast((t), SKD_TYPE_KIND_ENUM))
#define skd_type_as_domain(t)  ((const SKDTypeDomain*)skd_type_cast((t), SKD_TYPE_KIND_DOMAIN))

// Single trailing array accessors.

#define SKD_TYPE_TRAILING(ptr, T) \
	((T*)((const SKDUint8*)(ptr) + SKD_ALIGN(sizeof *(ptr), SKD_ALIGNOF(T))))

SKD_INLINE const SKDType* const* skd_type_tuple_elems_(const SKDTypeTuple* t) {
	return SKD_TYPE_TRAILING(t, const SKDType* const);
}

SKD_INLINE SKDTypes skd_type_tuple_types_(const SKDTypeTuple* t) {
	return skd_agg(SKDTypes){ (const SKDType**)skd_type_tuple_elems_(t), t->n_elems };
}

SKD_INLINE SKDRanges skd_type_param_values_(const SKDTypeParam* p) {
	return skd_agg(SKDRanges){ SKD_TYPE_TRAILING(p, SKDRange), p->n_values };
}

SKD_INLINE SKDArgs skd_type_fn_args_(const SKDTypeFn* f) {
	return skd_agg(SKDArgs){ SKD_TYPE_TRAILING(f, SKDArg), f->n_args };
}

SKD_INLINE const SKDTypeField* skd_type_struct_fields_(const SKDTypeStruct* s) {
	return SKD_TYPE_TRAILING(s, const SKDTypeField);
}

SKD_INLINE SKDTypeFields skd_type_fields_(const SKDTypeStruct* s) {
	return skd_agg(SKDTypeFields){ (SKDTypeField*)skd_type_struct_fields_(s), s->n_fields };
}

SKD_INLINE const SKDEnumerator* skd_type_enum_items_(const SKDTypeEnum* e) {
	return SKD_TYPE_TRAILING(e, const SKDEnumerator);
}

SKD_INLINE SKDEnums skd_type_enums_(const SKDTypeEnum* e) {
	return skd_agg(SKDEnums){ (SKDEnumerator*)skd_type_enum_items_(e), e->n_enums };
}

SKD_INLINE const SKDTypeRange* skd_type_domain_ranges_(const SKDTypeDomain* d) {
	return SKD_TYPE_TRAILING(d, const SKDTypeRange);
}

// Base header queries.

SKD_INLINE SKDTypeKind skd_type_kind_(const SKDType* type) {
	return (SKDTypeKind)type->kind;
}

SKD_INLINE SKDUint32 skd_type_size_(const SKDType* type) {
	return type->size;
}

SKD_INLINE SKDUint32 skd_type_align_(const SKDType* type) {
	return 1u << (type->align & SKD_TYPE_ALIGN_MASK);
}

SKD_INLINE SKDUint32 skd_type_natural_(const SKDType* type) {
	return 1u << (type->align >> SKD_TYPE_NATURAL_SHIFT);
}

SKD_INLINE SKDUint32 skd_type_depth_(const SKDType* type) {
	return (SKDUint32)(type->flags >> SKD_TYPE_DEPTH_SHIFT & SKD_TYPE_DEPTH_MASK);
}

SKD_INLINE SKDUint8 skd_type_heap_(const SKDType* type) {
	return (SKDUint8)(type->flags >> SKD_TYPE_HEAP_SHIFT & SKD_TYPE_HEAP_MASK);
}

SKD_INLINE SKDBool skd_type_is_generic_(const SKDType* type) {
	return (type->flags & SKD_TYPE_GENERIC) != 0;
}

SKD_INLINE SKDBool skd_type_has_handles_(const SKDType* type) {
	return (type->flags & SKD_TYPE_HANDLES) != 0;
}

SKD_INLINE SKDBool skd_type_has_sampled_(const SKDType* type) {
	return (type->flags & SKD_TYPE_SAMPLED) != 0;
}

SKD_INLINE SKDBool skd_type_texels_valid_(const SKDType* type) {
	return (type->flags & SKD_TYPE_TEXELS) != 0;
}

SKD_INLINE SKDBool skd_type_is_runtime_sized_(const SKDType* type) {
	return (type->flags & SKD_TYPE_RUNTIME) != 0;
}

// Kind classification queries.

SKD_INLINE SKDBool skd_type_is_counted_(const SKDType* type) {
	return SKD_TYPE_KINDS[type->kind].high != 0;
}

SKD_INLINE SKDBool skd_type_is_aggregate_(const SKDType* type) {
	return SKD_TYPE_KINDS[type->kind].aggregate;
}

SKD_INLINE SKDBool skd_type_is_sequence_(const SKDType* type) {
	return type->kind == SKD_TYPE_KIND_ARRAY || type->kind == SKD_TYPE_KIND_TABLE;
}

SKD_INLINE SKDBool skd_type_is_key_(const SKDType* type) {
	return type->kind == SKD_TYPE_KIND_ENUM || type->kind == SKD_TYPE_KIND_DOMAIN;
}

SKD_INLINE SKDBool skd_type_is_nominal_(const SKDType* type) {
	return type->kind == SKD_TYPE_KIND_STRUCT
		? skd_type_as_struct(type)->n_args == 0
		: skd_type_is_key_(type);
}

SKD_INLINE SKDBool skd_type_is_lane_(const SKDType* type) {
	return type->kind == SKD_TYPE_KIND_SCALAR || type->kind == SKD_TYPE_KIND_VECTOR;
}

SKD_INLINE SKDBool skd_type_is_vector_or_matrix_(const SKDType* type) {
	return type->kind == SKD_TYPE_KIND_VECTOR || type->kind == SKD_TYPE_KIND_MATRIX;
}

SKD_INLINE SKDBool skd_type_is_void_(const SKDType* type) {
	return type->kind == SKD_TYPE_KIND_TUPLE && skd_type_as_tuple(type)->n_elems == 0;
}

SKD_INLINE SKDBool skd_type_is_handle_(const SKDType* type) {
	return type->kind == SKD_TYPE_KIND_IMAGE || type->kind == SKD_TYPE_KIND_SAMPLER;
}

SKD_INLINE SKDBool skd_type_is_image_(const SKDType* type) {
	return type->kind == SKD_TYPE_KIND_IMAGE
	    && skd_type_as_image(type)->image_kind == SKD_IMAGE_STORAGE;
}

SKD_INLINE SKDBool skd_type_is_texture_(const SKDType* type) {
	return type->kind == SKD_TYPE_KIND_IMAGE
	    && skd_type_as_image(type)->image_kind == SKD_IMAGE_TEXTURE;
}

SKD_INLINE SKDBool skd_type_is_sampled_(const SKDType* type) {
	return type->kind == SKD_TYPE_KIND_IMAGE
	    && skd_type_as_image(type)->image_kind == SKD_IMAGE_SAMPLED;
}

SKD_INLINE SKDBool skd_type_is_layered_(const SKDTypeImage* img) {
	return (img->base.flags & SKD_TYPE_IMAGE_LAYERED) != 0;
}

SKD_INLINE SKDBool skd_type_is_multisampled_(const SKDTypeImage* img) {
	return (img->base.flags & SKD_TYPE_IMAGE_MULTISAMPLED) != 0;
}

SKD_INLINE SKDBool skd_type_is_cube_(const SKDTypeImage* img) {
	return img->dimensions == 6;
}

SKD_INLINE SKDBool skd_type_is_mipmapped_(const SKDType* type) {
	return type->kind == SKD_TYPE_KIND_IMAGE && !skd_type_is_image_(type)
	    && !skd_type_is_multisampled_(skd_type_as_image(type));
}

SKD_INLINE SKDBool skd_type_is_unsized_(const SKDType* type) {
	if (type->kind != SKD_TYPE_KIND_ARRAY) {
		return false;
	}
	const SKDTypeCounted* const a = skd_type_as_counted(type);
	return !a->param && a->count == 0;
}

SKD_INLINE SKDBool skd_type_is_feature_(const SKDType* type) {
	return type->kind == SKD_TYPE_KIND_STRUCT
	    && (skd_type_as_struct(type)->struct_flags & SKD_STRUCT_FEATURE) != 0;
}

SKD_INLINE SKDBool skd_type_is_bound_(const SKDType* type) {
	return type->kind == SKD_TYPE_KIND_STRUCT
	    && (skd_type_as_struct(type)->struct_flags & SKD_STRUCT_BOUND) != 0;
}

SKD_INLINE SKDBool skd_type_has_data_(const SKDType* type) {
	return type->kind == SKD_TYPE_KIND_STRUCT
	    && (skd_type_as_struct(type)->struct_flags & SKD_STRUCT_DATA) != 0;
}

SKD_INLINE SKDString skd_type_nominal_name_(const SKDType* type) {
	if (type->kind == SKD_TYPE_KIND_STRUCT) {
		return skd_type_as_struct(type)->name;
	}
	return type->kind == SKD_TYPE_KIND_ENUM
		? skd_type_as_enum(type)->name
		: skd_type_as_domain(type)->name;
}

SKD_INLINE const SKDType* skd_type_param_type_(const SKDTypeParam* param) {
	return param->type;
}

SKD_INLINE SKDBool skd_type_is_fn_(const SKDType* type) {
	if (type->kind == SKD_TYPE_KIND_FN) {
		return true;
	}
	return type->kind == SKD_TYPE_KIND_PARAM && skd_type_as_param(type)->type
	    && skd_type_as_param(type)->type->kind == SKD_TYPE_KIND_SIG;
}

SKD_INLINE SKDBool skd_type_is_const_param_(const SKDType* type) {
	return type->kind == SKD_TYPE_KIND_PARAM && skd_type_as_param(type)->type
	    && skd_type_as_param(type)->type->kind != SKD_TYPE_KIND_SIG;
}

SKD_INLINE SKDBool skd_type_is_count_param_(const SKDType* param) {
	return skd_type_is_const_param_(param) && skd_type_as_param(param)->type == &SKD_TYPE_U32;
}

// Argument helpers.

SKD_INLINE SKDArg skd_arg_value(const SKDType* type, const SKDUint64* value, SKDLength count) {
	return skd_agg(SKDArg){ type, skd_agg(SKDValues){ value, count } };
}

SKD_INLINE SKDArg skd_arg_of(const SKDType* type) {
	return skd_arg_value(type, SKD_NULLPTR, 0);
}

SKD_INLINE SKDBool skd_arg_has_value(SKDArg arg) {
	return skd_slice_length(arg.value) != 0;
}

SKD_INLINE SKDUint64 skd_arg_count(SKDArg arg) {
	return skd_arg_has_value(arg) ? *skd_slice_data(arg.value) : 0;
}

SKD_INLINE SKDBool skd_arg_is_constant(SKDArg generic) {
	return skd_type_is_const_param_(generic.type) && !skd_arg_has_value(generic);
}

// Kind-specific field queries.

SKD_INLINE const SKDType* skd_type_nonref_(const SKDType* type) {
	return type && type->kind == SKD_TYPE_KIND_REF ? skd_type_as_ref(type)->parts[0] : type;
}

SKD_INLINE const SKDType* skd_type_space_of_(const SKDTypeRef* ref) {
	return ref->parts[1];
}

SKD_INLINE SKDSpace skd_type_ref_space_(const SKDTypeRef* ref) {
	return skd_type_as_space(ref->parts[1])->space;
}

SKD_INLINE SKDBool skd_type_in_(const SKDType* type, SKDSpace space) {
	if (type->kind != SKD_TYPE_KIND_REF) {
		return false;
	}
	const SKDType* const part = skd_type_as_ref(type)->parts[1];
	return part->kind == SKD_TYPE_KIND_SPACE && skd_type_as_space(part)->space == space;
}

SKD_INLINE SKDBool skd_type_is_shared_(const SKDType* type) {
	return (type->kind == SKD_TYPE_KIND_REF && !skd_type_in_(type, SKD_SPACE_THREAD))
	    || skd_type_is_handle_(type);
}

SKD_INLINE const SKDType* skd_type_underlying_(const SKDType* type) {
	if (type->kind == SKD_TYPE_KIND_ENUM) {
		return skd_type_as_enum(type)->underlying;
	}
	return type->kind == SKD_TYPE_KIND_DOMAIN ? skd_type_as_domain(type)->underlying : type;
}

SKD_INLINE SKDBool skd_type_input_(const SKDTypeStruct* s, SKDLength index, SKDUint32* context) {
	const SKDUint32 input = skd_type_struct_fields_(s)[index].input;
	*context = input - 1;
	return input != 0;
}

SKD_INLINE const SKDType* skd_type_sig_(const SKDType* callee) {
	if (callee->kind == SKD_TYPE_KIND_SIG) {
		return callee;
	}
	return callee->kind == SKD_TYPE_KIND_FN
		? skd_type_as_fn(callee)->signature
		: skd_type_as_param(callee)->type;
}

SKD_INLINE const SKDType* skd_type_result_(const SKDTypeSig* sig) {
	return sig->result;
}

SKD_INLINE SKDBool skd_type_is_const_fn_(const SKDTypeSig* sig) {
	return (sig->base.flags & SKD_TYPE_SIG_CONST) != 0;
}

SKD_INLINE SKDTypes skd_type_params_(const SKDTypeSig* sig) {
	return skd_agg(SKDTypes){ sig->params, sig->n_params };
}

SKD_INLINE SKDTypes skd_type_results_(const SKDTypeSig* sig) {
	return sig->result->kind == SKD_TYPE_KIND_TUPLE
		? skd_type_tuple_types_(skd_type_as_tuple(sig->result))
		: skd_agg(SKDTypes){ (const SKDType**)&sig->result, 1 };
}

SKD_INLINE SKDBool skd_type_has_consts_(const SKDType* type) {
	return type->kind == SKD_TYPE_KIND_SIG && skd_type_as_sig(type)->consts != 0;
}

SKD_INLINE SKDBool skd_type_is_const_param_at_(const SKDTypeSig* sig, SKDLength index) {
	return index < 64 && (sig->consts >> index & 1u) != 0;
}

SKD_INLINE SKDBool skd_type_is_static_(const SKDTypeSig* sig, SKDLength index) {
	return skd_type_is_fn_(sig->params[index]) || skd_type_is_const_param_at_(sig, index);
}

SKD_INLINE SKDLength skd_type_contexts_first_(const SKDTypeSig* sig) {
	return (SKDLength)sig->n_params - sig->implicits - sig->contexts;
}

SKD_INLINE SKDLength skd_type_arguments_(const SKDTypeSig* sig) {
	SKDLength count = 0;
	for (SKDLength i = 0; i < sig->n_params; i++) {
		count += !skd_type_is_static_(sig, i);
	}
	return count;
}

SKD_INLINE SKDBool skd_type_takes_fns_(const SKDType* type) {
	if (type->kind != SKD_TYPE_KIND_SIG) {
		return false;
	}
	const SKDTypeSig* const sig = skd_type_as_sig(type);
	for (SKDLength i = 0; i < sig->n_params; i++) {
		if (sig->params[i]->kind == SKD_TYPE_KIND_SIG) {
			return true;
		}
	}
	return false;
}

SKD_INLINE SKDLength skd_type_fn_first_(const SKDTypeSig* sig) {
	SKDLength fns = 0;
	for (SKDLength i = 0; i < sig->n_params; i++) {
		fns += skd_type_is_fn_(sig->params[i]);
	}
	return sig->n_generics - fns;
}

SKD_INLINE SKDLength skd_type_static_first_(const SKDTypeSig* sig) {
	const SKDLength arity = sig->n_params;
	const SKDUint64 params = arity >= 64 ? ~0ull : (1ull << arity) - 1;
	return skd_type_fn_first_(sig) - skd_popcount(sig->consts & params);
}

SKD_INLINE SKDLength skd_type_sig_constants_(const SKDTypeSig* sig, SKDLength limit) {
	const SKDLength n = SKD_MIN(limit, (SKDLength)sig->n_generics);
	SKDLength count = 0;
	for (SKDLength i = 0; i < n; i++) {
		count += skd_arg_is_constant(sig->generics[i]);
	}
	return count;
}

SKD_INLINE SKDArg skd_type_count_arg_(const SKDTypeCounted* c) {
	return c->param ? skd_arg_of(c->param) : skd_arg_value(&SKD_TYPE_U32, &c->count, 1);
}

SKD_INLINE SKDBool skd_type_has_count_(const SKDTypeCounted* c) {
	return c->param == SKD_NULLPTR;
}

SKD_INLINE SKDArg skd_type_image_arg_(const SKDTypeImage* img, SKDLength index) {
	return img->count_params[index]
		? skd_arg_of(img->count_params[index])
		: skd_arg_value(&SKD_TYPE_U32, &img->counts[index], 1);
}

SKD_INLINE SKDUint32 skd_type_lanes_(const SKDType* type) {
	if (type->kind != SKD_TYPE_KIND_VECTOR) {
		return 1;
	}
	const SKDTypeCounted* const v = skd_type_as_counted(type);
	return v->param ? 0 : (SKDUint32)v->count;
}

SKD_INLINE SKDUint32 skd_type_cols_(const SKDTypeCounted* m) {
	return m->param ? 0 : (SKDUint32)m->count;
}

SKD_INLINE SKDUint32 skd_type_rows_(const SKDTypeCounted* m) {
	return skd_type_lanes_(m->elem);
}

SKD_INLINE const SKDType* skd_type_key_(const SKDTypeKeyed* k) {
	return k->parts[0];
}

SKD_INLINE const SKDType* skd_type_texel_type_(const SKDTypeImage* img) {
	return img->texel;
}

SKD_INLINE SKDScalarType skd_type_texel_(const SKDTypeImage* img) {
	return skd_type_as_scalar(img->texel)->scalar;
}

SKD_INLINE SKDUint32 skd_type_layers_(const SKDTypeImage* img) {
	return img->count_params[0] ? 0 : (SKDUint32)img->counts[0];
}

SKD_INLINE SKDUint32 skd_type_samples_(const SKDTypeImage* img) {
	return img->count_params[1] ? 0 : (SKDUint32)img->counts[1];
}

SKD_INLINE SKDScalarType skd_type_scalar_make(SKDScalarKind kind, SKDUint32 bits) {
	return skd_agg(SKDScalarType){ kind, bits };
}

SKD_INLINE SKDBool skd_type_scalar_equal(SKDScalarType lhs, SKDScalarType rhs) {
	return lhs.kind == rhs.kind && lhs.bits == rhs.bits;
}

// Generic child/content/count queries (out-of-line in skd_type.c).

SKD_API SKDLength skd_type_part_count_(const SKDType* type);
SKD_API const SKDType* skd_type_part_(const SKDType* type, SKDLength index);
SKD_API SKDLength skd_type_arg_count_(const SKDType* type);
SKD_API SKDArg skd_type_arg_(const SKDType* type, SKDLength index);
SKD_API SKDArgs skd_type_generics_(const SKDType* type);
SKD_API SKDUint32 skd_type_contents_(const SKDType* type);
SKD_API SKDUint32 skd_type_leaves_(const SKDType* type);
SKD_API SKDUint32 skd_type_nodes_(const SKDType* type);

SKD_INLINE SKDUint32 skd_type_widths_(const SKDType* type) {
	return skd_type_contents_(type) & ((1u << SKD_TYPE_CONTENT_SCALARS) - 1);
}

SKD_INLINE SKDUint32 skd_type_scalars_(const SKDType* type) {
	const SKDUint32 bits = SKD_TYPE_CONTENT_KINDS - SKD_TYPE_CONTENT_SCALARS;
	return skd_type_contents_(type) >> SKD_TYPE_CONTENT_SCALARS & ((1u << bits) - 1);
}

SKD_INLINE SKDUint32 skd_type_kind_mask_(const SKDType* type) {
	return skd_type_contents_(type) >> SKD_TYPE_CONTENT_KINDS;
}

SKD_API SKDBool skd_type_component(const SKDType* type, SKDScalarType* scalar);
SKD_API SKDScalarType skd_type_scalar_of(const SKDType* type);

SKD_INLINE SKDBool skd_type_lane(const SKDType* type, SKDScalarType* scalar) {
	return skd_type_is_lane_(type) && skd_type_component(type, scalar);
}

SKD_INLINE SKDBool skd_type_is_scalar_kind_(const SKDType* type, SKDScalarKind kind) {
	SKDScalarType scalar;
	return skd_type_component(skd_type_underlying_(type), &scalar) && scalar.kind == kind;
}

SKD_INLINE SKDBool skd_type_is_bool_(const SKDType* type) {
	return skd_type_is_scalar_kind_(type, SKD_SCALAR_KIND_BOOL);
}

SKD_INLINE SKDBool skd_type_is_signed_(const SKDType* type) {
	return skd_type_is_scalar_kind_(type, SKD_SCALAR_KIND_SINT);
}

SKD_INLINE SKDBool skd_type_is_unsigned_(const SKDType* type) {
	return skd_type_is_scalar_kind_(type, SKD_SCALAR_KIND_UINT);
}

SKD_INLINE SKDBool skd_type_is_int_(const SKDType* type) {
	SKDScalarType scalar;
	return skd_type_component(skd_type_underlying_(type), &scalar)
	    && (scalar.kind == SKD_SCALAR_KIND_SINT || scalar.kind == SKD_SCALAR_KIND_UINT);
}

SKD_INLINE SKDBool skd_type_is_float_(const SKDType* type) {
	return skd_type_is_scalar_kind_(type, SKD_SCALAR_KIND_FLOAT);
}

SKD_API SKDLength skd_type_length(const SKDType* type);
SKD_API SKDBool skd_type_fits_kind(const SKDType* type);
SKD_API const SKDType* skd_type_elem(const SKDType* type);
SKD_API const SKDType* skd_type_member(const SKDType* type, SKDLength index);

SKD_INLINE const SKDType* skd_type_unarray_(const SKDType* type) {
	while (skd_type_is_sequence_(type)) {
		type = skd_type_elem(type);
	}
	return type;
}

SKD_API SKDLength skd_type_name_count(const SKDType* nominal);
SKD_API SKDString skd_type_name(const SKDType* nominal, SKDLength index);

SKD_INLINE SKDUint32 skd_type_place(const SKDType* type, SKDUint64* at) {
	const SKDUint64 offset = SKD_ALIGN(*at, skd_type_align_(type));
	*at = offset + type->size;
	return (SKDUint32)offset;
}

SKD_API SKDImageDimension skd_type_dimension_row(SKDUint32 dimensions);

SKD_INLINE const SKDImageDimensionRow* skd_type_dimension_(const SKDTypeImage* img) {
	return &SKD_IMAGE_DIMENSIONS[skd_type_dimension_row(img->dimensions)];
}

SKD_INLINE SKDUint32 skd_type_coordinates_(const SKDTypeImage* img) {
	return skd_type_dimension_(img)->coordinates;
}

SKD_API SKDBool skd_type_fits_handle(const SKDType* handle, const SKDType* bits);
SKD_API const SKDType* skd_type_scalar(SKDScalarKind kind, SKDUint32 bits);
SKD_API const SKDType* skd_type_scalar_builtin(SKDScalarType scalar);
SKD_API SKDLength skd_type_scalar_row(SKDScalarType scalar);
SKD_API SKDString skd_type_scalar_name(SKDScalarType scalar);
SKD_API const SKDType* skd_type_space(SKDSpace space);
SKD_API SKDString skd_type_space_name(SKDSpace space);
SKD_API SKDBool skd_type_space_find(SKDString name, SKDSpace* space);

SKD_INLINE const SKDType* skd_type_void(void) {
	return &SKD_TYPE_VOID;
}

SKD_INLINE const SKDType* skd_type_sampler(void) {
	return &SKD_TYPE_SAMPLER;
}

SKD_API SKDString skd_type_bound_name(SKDBound bound);
SKD_API SKDUint32 skd_type_bound_kinds(SKDBound bound);
SKD_API SKDBool skd_type_bound_restrict(SKDBound bound, SKDUint32 kinds, SKDBound* found);
SKD_API SKDBool skd_type_bound_find(SKDString name, SKDBound* bound);
SKD_API SKDBool skd_type_bound_allows(SKDBound bound, const SKDType* type);
SKD_API SKDBool skd_type_is_space(const SKDType* type);
SKD_API SKDBool skd_type_readable(const SKDType* space);
SKD_API SKDBool skd_type_writable(const SKDType* space);
SKD_API SKDBool skd_type_builtin_at(SKDLength index, SKDScalarType* scalar, SKDUint32* cols,
                                    SKDUint32* rows);

SKD_API SKDBool skd_type_product(const SKDType* lhs, const SKDType* rhs, SKDArg* cols,
                                 SKDArg* rows);
SKD_API const SKDType* skd_type_scalar_part(const SKDType* type);
SKD_API SKDUint32 skd_type_kinds(const SKDType* type);

SKD_API SKDSint32 skd_type_domain_compare(SKDScalarType scalar, SKDUint64 a, SKDUint64 b);

SKD_INLINE SKDUint64 skd_type_domain_advance(SKDUint64 position, SKDUint64 span) {
	return span == 0 || position + span < position ? ~0ull : position + span;
}

SKD_API SKDUint64 skd_type_domain_count(const SKDType* domain);
SKD_API SKDUint64 skd_type_domain_at(const SKDType* domain, SKDUint64 position);
SKD_API SKDBool skd_type_domain_find(const SKDType* domain, SKDUint64 value, SKDUint64* position);
SKD_API SKDBool skd_type_domain_find_range(const SKDType* domain, SKDUint64 low, SKDUint64 high,
                                           SKDUint64* first, SKDUint64* last);
SKD_API SKDBool skd_type_key_find(const SKDType* keys, SKDUint64 value, SKDUint64* position);
SKD_API SKDUint64 skd_type_key_count(const SKDType* keys);
SKD_API SKDBool skd_type_enum_find(const SKDType* enumeration, SKDSint64 value,
                                   SKDUint64* position);
SKD_API SKDBool skd_type_next_run(const SKDType* keys, SKDLength* cursor, SKDUint64* position,
                                  SKDRange* run);

// Interning, construction, cloning, substitution, and image helpers.

SKD_API void skd_type_table_init(SKDTypeTable* table, const SKDAllocator* allocator,
                                 SKDHashSeed seed);
SKD_API SKDBool skd_type_adopt(SKDTypeTable* table, SKDContext* ctx, const SKDType** type);
SKD_API SKDBool skd_type_intern_counted(SKDTypeTable* table, SKDContext* ctx, SKDTypeKind kind,
                                        const SKDType* elem, SKDArg count, const SKDType** type);
SKD_API SKDBool skd_type_intern_vector(SKDTypeTable* table, SKDContext* ctx, SKDScalarType scalar,
                                       SKDUint32 lanes, const SKDType** type);
SKD_API SKDBool skd_type_intern_matrix(SKDTypeTable* table, SKDContext* ctx, SKDScalarType scalar,
                                       SKDUint32 cols, SKDUint32 rows, const SKDType** type);
SKD_API SKDBool skd_type_intern_array(SKDTypeTable* table, SKDContext* ctx, const SKDType* elem,
                                      SKDUint64 count, const SKDType** type);
SKD_API SKDBool skd_type_intern_table(SKDTypeTable* table, SKDContext* ctx, const SKDType* key,
                                      const SKDType* elem, const SKDType** type);
SKD_API SKDBool skd_type_intern_ref(SKDTypeTable* table, SKDContext* ctx, const SKDType* target,
                                    SKDSpace space, const SKDType** type);
SKD_API SKDBool skd_type_intern_ref_in(SKDTypeTable* table, SKDContext* ctx, const SKDType* target,
                                       const SKDType* space, const SKDType** type);
SKD_API SKDBool skd_type_intern_image(SKDTypeTable* table, SKDContext* ctx, const SKDType* texel,
                                      SKDImageInfo info, SKDArg layers, SKDArg samples,
                                      const SKDType** type);
SKD_API SKDBool skd_type_intern_tuple(SKDTypeTable* table, SKDContext* ctx,
                                      const SKDType* const* elems, SKDLength count,
                                      const SKDType** type);
SKD_API SKDBool skd_type_intern_param(SKDTypeTable* table, SKDContext* ctx, SKDString name,
                                      SKDUint32 index, SKDBound bound, const SKDType* held,
                                      SKDRanges values, const SKDType** type);
SKD_API SKDBool skd_type_intern_fn(SKDTypeTable* table, SKDContext* ctx, const SKDType* signature,
                                   SKDString name, SKDArgs args, const SKDType** type);
SKD_API SKDBool skd_type_intern_sig(SKDTypeTable* table, SKDContext* ctx, const SKDType* signature,
                                    const SKDType** type);
SKD_API SKDBool skd_type_make_sig(SKDTypeTable* table, SKDContext* ctx, const SKDSigSpec* spec,
                                  const SKDType** type);
SKD_API SKDBool skd_type_make_struct(SKDTypeTable* table, SKDContext* ctx,
                                     const SKDAllocator* allocator, const SKDStructSpec* spec,
                                     const SKDType** type);
SKD_API SKDBool skd_type_make_enum(SKDTypeTable* table, SKDContext* ctx,
                                   const SKDAllocator* allocator, SKDString name,
                                   const SKDType* underlying, SKDEnums enums, const SKDType** type);
SKD_API SKDBool skd_type_make_domain(SKDTypeTable* table, SKDContext* ctx,
                                     const SKDAllocator* allocator, SKDString name,
                                     const SKDType* underlying, SKDRanges ranges,
                                     const SKDType** type);

SKD_API SKDLength skd_type_header_size(SKDTypeKind kind);
SKD_API SKDLength skd_type_byte_size(const SKDType* type);
SKD_API SKDBool skd_type_checked_size(const SKDType* type, SKDLength limit, SKDLength* size);
SKD_API void skd_type_finish(SKDType* type);

SKD_API void skd_type_cloner_init(SKDTypeCloner* cloner, SKDContext* ctx, SKDTypeTable* table);
SKD_API void skd_type_cloner_fini(SKDTypeCloner* cloner);
SKD_API void skd_type_clone(SKDTypeCloner* cloner, SKDString prefix, const SKDType* source,
                            const SKDType** type);
SKD_API SKDBool skd_type_deduce(SKDContext* ctx, const SKDType* pattern, const SKDType* type,
                                SKDArg* bindings);
SKD_API SKDBool skd_arg_equal(SKDArg a, SKDArg b);
SKD_API SKDBool skd_arg_allows(const SKDType* param, SKDArg arg);
SKD_API void skd_type_substitute(SKDTypeTable* table, SKDContext* ctx, const SKDType* type,
                                 const SKDArg* bindings, const SKDType** result);

SKD_API SKDUint64 skd_type_hash(SKDUint64 hash, const SKDType* type);
SKD_API void skd_type_print(SKDStream* stream, const SKDType* type);
SKD_API void skd_type_print_open(SKDStream* stream, const SKDType* type, SKDTypes* open);
SKD_API void skd_type_print_generics(SKDStream* stream, SKDArgs generics);
SKD_API void skd_type_print_arg(SKDStream* stream, SKDArg arg);

// Layout queries.

SKD_INLINE SKDBool skd_type_is_padded_(const SKDType* type) {
	return (skd_type_is_sequence_(type) || type->kind == SKD_TYPE_KIND_MATRIX)
	    && (type->flags & SKD_TYPE_PADDED) != 0;
}

SKD_INLINE SKDBool skd_layout_fits_(const SKDType* type, SKDLayoutRule rule) {
	return rule != SKD_LAYOUT_STD140 || !skd_type_is_padded_(type);
}

SKD_INLINE SKDLayoutRule skd_type_layout_(const SKDType* type) {
	return type->kind == SKD_TYPE_KIND_STRUCT
		? (SKDLayoutRule)skd_type_as_struct(type)->layout
		: SKD_LAYOUT_NONE;
}

SKD_INLINE SKDUint64 skd_layout_stride(const SKDType* type) {
	const SKDType* const member = skd_type_member(type, 0);
	return type->kind == SKD_TYPE_KIND_VECTOR
		? member->size
		: SKD_ALIGN(member->size, skd_type_align_(member));
}

SKD_INLINE SKDUint64 skd_layout_offset(const SKDType* type, SKDLength index) {
	return type->kind == SKD_TYPE_KIND_STRUCT
		? skd_type_struct_fields_(skd_type_as_struct(type))[index].offset
		: index * skd_layout_stride(type);
}

// Checked wrappers: kind-specific ones downcast via skd_type_as_*, polymorphic ones upcast via
// skd_type_up.

#define skd_type_tuple_elems(x)            skd_type_tuple_elems_(skd_type_as_tuple(x))
#define skd_type_tuple_types(x)            skd_type_tuple_types_(skd_type_as_tuple(x))
#define skd_type_param_values(x)           skd_type_param_values_(skd_type_as_param(x))
#define skd_type_param_type(x)             skd_type_param_type_(skd_type_as_param(x))
#define skd_type_fn_args(x)                skd_type_fn_args_(skd_type_as_fn(x))
#define skd_type_struct_fields(x)          skd_type_struct_fields_(skd_type_as_struct(x))
#define skd_type_fields(x)                 skd_type_fields_(skd_type_as_struct(x))
#define skd_type_input(x, i, c)            skd_type_input_(skd_type_as_struct(x), (i), (c))
#define skd_type_enum_items(x)             skd_type_enum_items_(skd_type_as_enum(x))
#define skd_type_enums(x)                  skd_type_enums_(skd_type_as_enum(x))
#define skd_type_domain_ranges(x)          skd_type_domain_ranges_(skd_type_as_domain(x))
#define skd_type_space_of(x)               skd_type_space_of_(skd_type_as_ref(x))
#define skd_type_ref_space(x)              skd_type_ref_space_(skd_type_as_ref(x))
#define skd_type_key(x)                    skd_type_key_(skd_type_as_keyed(x))
#define skd_type_count_arg(x)              skd_type_count_arg_(skd_type_as_counted(x))
#define skd_type_has_count(x)              skd_type_has_count_(skd_type_as_counted(x))
#define skd_type_cols(x)                   skd_type_cols_(skd_type_as_counted(x))
#define skd_type_rows(x)                   skd_type_rows_(skd_type_as_counted(x))
#define skd_type_image_arg(x, i)           skd_type_image_arg_(skd_type_as_image(x), (i))
#define skd_type_is_layered(x)             skd_type_is_layered_(skd_type_as_image(x))
#define skd_type_is_multisampled(x)        skd_type_is_multisampled_(skd_type_as_image(x))
#define skd_type_is_cube(x)                skd_type_is_cube_(skd_type_as_image(x))
#define skd_type_texel_type(x)             skd_type_texel_type_(skd_type_as_image(x))
#define skd_type_texel(x)                  skd_type_texel_(skd_type_as_image(x))
#define skd_type_layers(x)                 skd_type_layers_(skd_type_as_image(x))
#define skd_type_samples(x)                skd_type_samples_(skd_type_as_image(x))
#define skd_type_dimension(x)              skd_type_dimension_(skd_type_as_image(x))
#define skd_type_coordinates(x)            skd_type_coordinates_(skd_type_as_image(x))
#define skd_type_result(x)                 skd_type_result_(skd_type_as_sig(x))
#define skd_type_is_const_fn(x)            skd_type_is_const_fn_(skd_type_as_sig(x))
#define skd_type_params(x)                 skd_type_params_(skd_type_as_sig(x))
#define skd_type_results(x)                skd_type_results_(skd_type_as_sig(x))
#define skd_type_is_const_param_at(x, i)   skd_type_is_const_param_at_(skd_type_as_sig(x), (i))
#define skd_type_is_static(x, i)           skd_type_is_static_(skd_type_as_sig(x), (i))
#define skd_type_contexts_first(x)         skd_type_contexts_first_(skd_type_as_sig(x))
#define skd_type_arguments(x)              skd_type_arguments_(skd_type_as_sig(x))
#define skd_type_fn_first(x)               skd_type_fn_first_(skd_type_as_sig(x))
#define skd_type_static_first(x)           skd_type_static_first_(skd_type_as_sig(x))
#define skd_type_sig_constants(x, n)       skd_type_sig_constants_(skd_type_as_sig(x), (n))

#define skd_type_kind(x)                   skd_type_kind_(skd_type_up(x))
#define skd_type_size(x)                   skd_type_size_(skd_type_up(x))
#define skd_type_align(x)                  skd_type_align_(skd_type_up(x))
#define skd_type_natural(x)                skd_type_natural_(skd_type_up(x))
#define skd_type_depth(x)                  skd_type_depth_(skd_type_up(x))
#define skd_type_heap(x)                   skd_type_heap_(skd_type_up(x))
#define skd_type_is_generic(x)             skd_type_is_generic_(skd_type_up(x))
#define skd_type_has_handles(x)            skd_type_has_handles_(skd_type_up(x))
#define skd_type_has_sampled(x)            skd_type_has_sampled_(skd_type_up(x))
#define skd_type_texels_valid(x)           skd_type_texels_valid_(skd_type_up(x))
#define skd_type_is_runtime_sized(x)       skd_type_is_runtime_sized_(skd_type_up(x))
#define skd_type_is_counted(x)             skd_type_is_counted_(skd_type_up(x))
#define skd_type_is_aggregate(x)           skd_type_is_aggregate_(skd_type_up(x))
#define skd_type_is_sequence(x)            skd_type_is_sequence_(skd_type_up(x))
#define skd_type_is_key(x)                 skd_type_is_key_(skd_type_up(x))
#define skd_type_is_nominal(x)             skd_type_is_nominal_(skd_type_up(x))
#define skd_type_is_lane(x)                skd_type_is_lane_(skd_type_up(x))
#define skd_type_is_vector_or_matrix(x)    skd_type_is_vector_or_matrix_(skd_type_up(x))
#define skd_type_is_void(x)                skd_type_is_void_(skd_type_up(x))
#define skd_type_is_handle(x)              skd_type_is_handle_(skd_type_up(x))
#define skd_type_is_image(x)               skd_type_is_image_(skd_type_up(x))
#define skd_type_is_texture(x)             skd_type_is_texture_(skd_type_up(x))
#define skd_type_is_sampled(x)             skd_type_is_sampled_(skd_type_up(x))
#define skd_type_is_mipmapped(x)           skd_type_is_mipmapped_(skd_type_up(x))
#define skd_type_is_unsized(x)             skd_type_is_unsized_(skd_type_up(x))
#define skd_type_is_feature(x)             skd_type_is_feature_(skd_type_up(x))
#define skd_type_is_bound(x)               skd_type_is_bound_(skd_type_up(x))
#define skd_type_has_data(x)               skd_type_has_data_(skd_type_up(x))
#define skd_type_nominal_name(x)           skd_type_nominal_name_(skd_type_up(x))
#define skd_type_is_fn(x)                  skd_type_is_fn_(skd_type_up(x))
#define skd_type_is_const_param(x)         skd_type_is_const_param_(skd_type_up(x))
#define skd_type_is_count_param(x)         skd_type_is_count_param_(skd_type_up(x))
#define skd_type_nonref(x)                 skd_type_nonref_(skd_type_up(x))
#define skd_type_in(x, s)                  skd_type_in_(skd_type_up(x), (s))
#define skd_type_is_shared(x)              skd_type_is_shared_(skd_type_up(x))
#define skd_type_underlying(x)             skd_type_underlying_(skd_type_up(x))
#define skd_type_sig(x)                    skd_type_sig_(skd_type_up(x))
#define skd_type_has_consts(x)             skd_type_has_consts_(skd_type_up(x))
#define skd_type_takes_fns(x)              skd_type_takes_fns_(skd_type_up(x))
#define skd_type_lanes(x)                  skd_type_lanes_(skd_type_up(x))
#define skd_type_part_count(x)             skd_type_part_count_(skd_type_up(x))
#define skd_type_part(x, i)                skd_type_part_(skd_type_up(x), (i))
#define skd_type_arg_count(x)              skd_type_arg_count_(skd_type_up(x))
#define skd_type_arg(x, i)                 skd_type_arg_(skd_type_up(x), (i))
#define skd_type_generics(x)               skd_type_generics_(skd_type_up(x))
#define skd_type_contents(x)               skd_type_contents_(skd_type_up(x))
#define skd_type_leaves(x)                 skd_type_leaves_(skd_type_up(x))
#define skd_type_nodes(x)                  skd_type_nodes_(skd_type_up(x))
#define skd_type_widths(x)                 skd_type_widths_(skd_type_up(x))
#define skd_type_scalars(x)                skd_type_scalars_(skd_type_up(x))
#define skd_type_kind_mask(x)              skd_type_kind_mask_(skd_type_up(x))
#define skd_type_is_scalar_kind(x, k)      skd_type_is_scalar_kind_(skd_type_up(x), (k))
#define skd_type_is_bool(x)                skd_type_is_bool_(skd_type_up(x))
#define skd_type_is_signed(x)              skd_type_is_signed_(skd_type_up(x))
#define skd_type_is_unsigned(x)            skd_type_is_unsigned_(skd_type_up(x))
#define skd_type_is_int(x)                 skd_type_is_int_(skd_type_up(x))
#define skd_type_is_float(x)               skd_type_is_float_(skd_type_up(x))
#define skd_type_unarray(x)                skd_type_unarray_(skd_type_up(x))
#define skd_layout_fits(x, rule)           skd_layout_fits_(skd_type_up(x), (rule))
#define skd_type_layout(x)                 skd_type_layout_(skd_type_up(x))

SKD_EXTERN_C_END

#endif
