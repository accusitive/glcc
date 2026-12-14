#ifndef SKD_COMMON_H
#define SKD_COMMON_H

#include "skd_config.h"

#if defined(_WIN32)
#define SKD_OS_WINDOWS 1
#elif defined(__APPLE__)
#define SKD_OS_APPLE 1
#elif defined(__linux__)
#define SKD_OS_LINUX 1
#elif defined(__FreeBSD__) || defined(__NetBSD__) || defined(__OpenBSD__) || defined(__DragonFly__)
#define SKD_OS_BSD 1
#endif

#if defined(__x86_64__) || defined(_M_X64)
#define SKD_ARCH_X86_64 1
#elif defined(__i386__) || defined(_M_IX86)
#define SKD_ARCH_X86 1
#elif defined(__aarch64__) || defined(_M_ARM64)
#define SKD_ARCH_AARCH64 1
#elif defined(__arm__) || defined(_M_ARM)
#define SKD_ARCH_ARM 1
#elif defined(__riscv)
#define SKD_ARCH_RISCV 1
#elif defined(__loongarch__)
#define SKD_ARCH_LOONGARCH 1
#elif defined(__powerpc__) || defined(__powerpc64__) || defined(__ppc__)
#define SKD_ARCH_POWERPC 1
#elif defined(__wasm__)
#define SKD_ARCH_WASM 1
#endif

#if defined(__clang__)
#define SKD_COMPILER_CLANG 1
#elif defined(__GNUC__)
#define SKD_COMPILER_GCC 1
#elif defined(_MSC_VER)
#define SKD_COMPILER_MSVC 1
#endif

#if defined(_MSC_VER)
#define SKD_ABI_MSVC 1
#endif

#if defined(SKD_OS_WINDOWS)
#if defined(SKD_SHARED) && defined(SKD_BUILDING)
#define SKD_API __declspec(dllexport)
#elif defined(SKD_SHARED)
#define SKD_API __declspec(dllimport)
#else
#define SKD_API
#endif
#elif defined(SKD_COMPILER_GCC) || defined(SKD_COMPILER_CLANG)
#define SKD_API __attribute__((visibility("default")))
#else
#define SKD_API
#endif

#if defined(__cplusplus)
#define SKD_EXTERN_C_BEGIN extern "C" {
#define SKD_EXTERN_C_END }
#define SKD_ALIGNOF(T) alignof(T)
#define SKD_NULLPTR nullptr
#define SKD_CONSTEXPR constexpr
#define SKD_BOOLEAN bool
#define SKD_STATIC_ASSERT(condition, name) static_assert(condition, #name)
#define SKD_RESTRICT __restrict
#else
#define SKD_EXTERN_C_BEGIN
#define SKD_EXTERN_C_END
#define SKD_ALIGNOF(T) (sizeof(struct { char c; T t; }) - sizeof(T))
#define SKD_NULLPTR 0L
#define SKD_CONSTEXPR
#define SKD_BOOLEAN _Bool
#define SKD_STATIC_ASSERT(condition, name) _Static_assert(condition, #name)
#define SKD_RESTRICT restrict
#include <stdbool.h>
#endif

#if defined(__SIZE_TYPE__)
#define SKD_LENGTH_TYPE __SIZE_TYPE__
#elif defined(_WIN64)
#define SKD_LENGTH_TYPE unsigned long long
#elif defined(__LP64__) || defined(_LP64)
#define SKD_LENGTH_TYPE unsigned long
#else
#define SKD_LENGTH_TYPE unsigned int
#endif

#if defined(__UINTPTR_TYPE__)
#define SKD_ADDRESS_TYPE __UINTPTR_TYPE__
#else
#define SKD_ADDRESS_TYPE SKD_LENGTH_TYPE
#endif

#define SKD_INLINE static inline

#if defined(SKD_COMPILER_MSVC)
#define SKD_NOINLINE __declspec(noinline)
#elif defined(SKD_COMPILER_GCC) || defined(SKD_COMPILER_CLANG)
#define SKD_NOINLINE __attribute__((noinline))
#else
#define SKD_NOINLINE
#endif

#if defined(SKD_COMPILER_CLANG)
#define SKD_DEBUG_TRAP() __builtin_debugtrap()
#elif defined(SKD_COMPILER_MSVC)
#define SKD_DEBUG_TRAP() __debugbreak()
#elif defined(SKD_COMPILER_GCC)
#define SKD_DEBUG_TRAP() __builtin_trap()
#else
// Trap by writing to null. Not pretty but it'll do.
#define SKD_DEBUG_TRAP() (void)(*(volatile int*)0 = 0)
#endif

#if defined(BENTO_DEBUG)
#define SKD_ASSERT(condition) ((condition) ? (void)0 : SKD_DEBUG_TRAP())
#else
#define SKD_ASSERT(condition) ((void)0)
#endif

#define SKD_COUNTOF(array) (sizeof (array) / sizeof *(array))
#define SKD_ALIGN(value, align) ((value) + ((~(value) + 1) & ((align) - 1)))
#define SKD_MIN(a, b) ((a) < (b) ? (a) : (b))
#define SKD_MAX(a, b) ((a) > (b) ? (a) : (b))
#define SKD_ABS(x) ((x) < 0 ? -(x) : (x))
#define SKD_COMPARE(a, b) (((a) > (b)) - ((a) < (b)))

#define SKD_PP_CAT(a, b) SKD_PP_CAT_(a, b)
#define SKD_PP_CAT_(a, b) a##b
#define SKD_PP_HEAD(...) SKD_PP_HEAD_(__VA_ARGS__, ~)
#define SKD_PP_HEAD_(x, ...) x
#define SKD_PP_COUNT(...) SKD_PP_COUNT_(__VA_ARGS__, 9, 8, 7, 6, 5, 4, 3, 2, 1, ~)
#define SKD_PP_COUNT_(a, b, c, d, e, f, g, h, i, n, ...) n
#define SKD_PP_MAP_TAIL(m, ...) \
	SKD_PP_CAT(SKD_PP_MAP_TAIL_, SKD_PP_COUNT(__VA_ARGS__))(m, __VA_ARGS__)
#define SKD_PP_MAP_TAIL_1(m, a)
#define SKD_PP_MAP_TAIL_2(m, a, b) m(b)
#define SKD_PP_MAP_TAIL_3(m, a, b, c) m(b) m(c)
#define SKD_PP_MAP_TAIL_4(m, a, b, c, d) m(b) m(c) m(d)
#define SKD_PP_MAP_TAIL_5(m, a, b, c, d, e) m(b) m(c) m(d) m(e)
#define SKD_PP_MAP_TAIL_6(m, a, b, c, d, e, f) m(b) m(c) m(d) m(e) m(f)
#define SKD_PP_MAP_TAIL_7(m, a, b, c, d, e, f, g) m(b) m(c) m(d) m(e) m(f) m(g)
#define SKD_PP_MAP_TAIL_8(m, a, b, c, d, e, f, g, h) m(b) m(c) m(d) m(e) m(f) m(g) m(h)
#define SKD_PP_MAP_TAIL_9(m, a, b, c, d, e, f, g, h, i) m(b) m(c) m(d) m(e) m(f) m(g) m(h) m(i)

SKD_EXTERN_C_BEGIN

typedef struct SKDAllocator   SKDAllocator;
typedef struct SKDDiagnostic  SKDDiagnostic;
typedef struct SKDLines       SKDLines;
typedef struct SKDContext     SKDContext;
typedef struct SKDStack       SKDStack;
typedef struct SKDVersion     SKDVersion;
typedef struct SKDVecHeader   SKDVecHeader;
typedef struct SKDBitset      SKDBitset;
typedef struct SKDFloatFormat SKDFloatFormat;
typedef union  SKDWord8       SKDWord8;
typedef union  SKDWord16      SKDWord16;
typedef union  SKDWord32      SKDWord32;
typedef union  SKDWord64      SKDWord64;
typedef struct SKDFloat8      SKDFloat8;
typedef struct SKDFloat16     SKDFloat16;

typedef signed char        SKDSint8;
typedef signed short       SKDSint16;
typedef signed int         SKDSint32;
typedef signed long long   SKDSint64;
typedef unsigned char      SKDUint8;
typedef unsigned short     SKDUint16;
typedef unsigned int       SKDUint32;
typedef unsigned long long SKDUint64;
typedef struct SKDUint128  SKDUint128;
typedef float              SKDFloat32;
typedef double             SKDFloat64;
typedef SKD_LENGTH_TYPE    SKDLength;
typedef SKDUint64          SKDOffset;
typedef SKD_ADDRESS_TYPE   SKDAddress;
typedef SKD_BOOLEAN        SKDBool;
typedef SKDUint32          SKDLocation;

#define SKDSlice(T) struct { T* buffer; SKDLength length; }
#define skd_slice_data(slice) ((slice).buffer)
#define skd_slice_length(slice) ((slice).length)
#define skd_slice_begin(slice) skd_slice_data(slice)
#define skd_slice_end(slice) (skd_slice_data(slice) + skd_slice_length(slice))
#define skd_slice_addr(slice, index) (&skd_slice_data(slice)[index])
#define skd_slice_load(slice, index) (skd_slice_data(slice)[index])
#define skd_slice_store(slice, index, value) (*skd_slice_addr(slice, index) = (value))
#define skd_slice_enumerate(i, slice) \
	(SKDLength n = skd_slice_length(slice), i = 0; i < n; i++)

#ifdef __cplusplus
#define skd_agg(T) T
#else
#define skd_agg(T) (T)
#endif

#define SKDArray(T, E) \
	struct { \
		T         buffer[E]; \
		SKDLength length; \
	}
#define skd_array_init(dst) ((dst).length = 0)
#define skd_array_push(array, element) ((array).buffer[(array).length++] = (element))
#define skd_array_length(array) ((array).length)
#define skd_array_begin(array) ((array).buffer)
#define skd_array_end(array) (skd_array_begin(array) + skd_array_length(array))
#define skd_array_capacity(array) SKD_COUNTOF((array).buffer)
#define skd_array_addr(array, index) (&skd_array_begin(array)[index])
#define skd_array_load(array, index) (skd_array_begin(array)[index])
#define skd_array_store(array, index, value) (*skd_array_addr(array, index) = (value))
#define skd_array_pop(array) ((array).buffer[--(array).length])
#define skd_array_resize(dst, size) ((dst).length = (size))

#define SKDClosure(Fn)      struct { Fn fn; void* udata; }
#define SKDConstClosure(Fn) struct { Fn fn; const void* udata; }

typedef SKDSlice(SKDUint8) SKDString;
typedef SKDSlice(SKDUint8) SKDBytes;
typedef SKDSlice(SKDUint32) SKDWords;
typedef SKDSlice(const void) SKDElements;

#define skd_string_length(string) skd_slice_length(string)

SKD_STATIC_ASSERT(sizeof(SKDSint8) == 1, SKDSint8);
SKD_STATIC_ASSERT(sizeof(SKDSint16) == 2, SKDSint16);
SKD_STATIC_ASSERT(sizeof(SKDSint32) == 4, SKDSint32);
SKD_STATIC_ASSERT(sizeof(SKDSint64) == 8, SKDSint64);
SKD_STATIC_ASSERT(sizeof(SKDFloat32) == 4, SKDFloat32);
SKD_STATIC_ASSERT(sizeof(SKDFloat64) == 8, SKDFloat64);
SKD_STATIC_ASSERT(sizeof(SKDLength) == sizeof(sizeof(int)), SKDLength);
SKD_STATIC_ASSERT(sizeof(SKDAddress) == sizeof(void*), SKDAddress);

#define SKD_LOCATION_NONE 0xffffffffu

#define SKD_OFFSET_NONE   ((SKDOffset)-1)
#define SKD_LENGTH_MAX    ((SKDLength)-1)

enum SKDStatus {
#define SKD(name, text) SKD_STATUS_##name,
#include "tab/status.inl"
};
typedef enum SKDStatus SKDStatus;

enum SKDDiagnosticKind {
#define SKD(name, ...) SKD_DIAGNOSTIC_##name,
#include "tab/diagnostic.inl"
};
typedef enum SKDDiagnosticKind SKDDiagnosticKind;

struct SKDFloat8  { SKDUint8  bits; }; // Not currently used but for future ML use.
struct SKDFloat16 { SKDUint16 bits; };

union SKDWord8  { SKDUint8  u; SKDSint8  i; SKDFloat8  f; };
union SKDWord16 { SKDUint16 u; SKDSint16 i; SKDFloat16 f; };
union SKDWord32 { SKDUint32 u; SKDSint32 i; SKDFloat32 f; };
union SKDWord64 { SKDUint64 u; SKDSint64 i; SKDFloat64 f; };

struct SKDUint128 {
	SKDUint64 lo;
	SKDUint64 hi;
};

typedef SKDSlice(SKDUint64) SKDLanes;

#define SKD_STRING_INIT(literal) { (SKDUint8*)(literal), sizeof (literal) - 1 }
#define SKD_STRING(literal) skd_string_make((SKDUint8*)(literal), sizeof(literal) - 1)

SKD_INLINE SKDString skd_string_make(SKDUint8* data, SKDLength length) {
	return skd_agg(SKDString){ data, length };
}

// ASCII classes.
SKD_INLINE SKDBool skd_char_is_alpha(SKDUint8 c) {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

SKD_INLINE SKDBool skd_char_is_digit(SKDUint8 c) {
	return c >= '0' && c <= '9';
}

SKD_INLINE SKDBool skd_char_is_alnum(SKDUint8 c) {
	return skd_char_is_alpha(c) || skd_char_is_digit(c);
}

SKD_INLINE SKDBool skd_char_is_space(SKDUint8 c) {
	return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

SKD_INLINE SKDBool skd_char_is_break(SKDUint8 c) {
	return c == '\n' || c == '\r';
}

SKD_INLINE SKDUint32 skd_char_radix(SKDUint8 c) {
	switch (c) {
	case 'x': return 16;
	case 'b': return 2;
	case 'o': return 8;
	default:  return 0;
	}
}

// Digit value of 'c' in any base up to base 16. Unknown is mapped to 36.
SKD_INLINE SKDUint32 skd_char_digit(SKDUint8 c) {
	const SKDUint8 lower = (SKDUint8)(c | 0x20);
	return skd_char_is_digit(c)
		? (SKDUint32)(c - '0')
		: (lower >= 'a' && lower <= 'f' ? (SKDUint32)(lower - 'a' + 10) : 36);
}

struct SKDDiagnostic {
	SKDDiagnosticKind kind;
	SKDStatus         status;
	SKDString         file;   // or empty when unknown
	SKDOffset         offset; // in bytes into file, or SKD_OFFSET_NONE
	SKDUint32         line;   // from 1, or 0 when unknown
	SKDUint32         column; // from 1, or 0 when unknown
	SKDString         message;
};

// Binary searchable table of offsets to their source lines. Used to accelerate line and column
// lookups from byte offsets.
typedef SKDSlice(SKDLocation) SKDLocations;

struct SKDLines {
	SKDLocations starts; // backed by skd_lines_init's allocator
	SKDLength    length; // of the source
};

struct SKDVecHeader {
	const SKDAllocator* allocator; // The backing allocator for this vec
	SKDLength           length;
	SKDLength           capacity;
};

#define SKD_VEC_ALIGNMENT 8
#define SKD_VEC_HEADER_SIZE SKD_ALIGN(sizeof(SKDVecHeader), SKD_VEC_ALIGNMENT)
#define SKD_VEC_HEADER(vec) ((SKDVecHeader*)((SKDUint8*)(vec) - SKD_VEC_HEADER_SIZE))

#define SKDVec(T) T*

#define skd_vec_new(ctx, vec, allocator, capacity) \
	skd_vec_new_((ctx), &(vec), (allocator), sizeof *(vec), (capacity))
#define skd_vec_length(vec) ((vec) ? SKD_VEC_HEADER(vec)->length : (SKDLength)0)
#define skd_vec_begin(vec) (vec)
#define skd_vec_end(vec) ((vec) + skd_vec_length(vec))
#define skd_vec_enumerate(i, vec) \
	(SKDLength n = skd_vec_length(vec), i = 0; i < n; i++)
#define skd_array_enumerate(i, array) \
	(SKDLength n = skd_array_length(array), i = 0; i < n; i++)

#if defined(SKD_COMPILER_GCC) || defined(SKD_COMPILER_CLANG)
#define skd_each_(T, id, begin, end) \
	(__typeof__(T*) id##_end = (end), id = (begin); id != id##_end; id++)
#else
#define skd_each_(T, id, begin, end) \
	(T* id##_end = (end); id##_end; id##_end = SKD_NULLPTR) \
	for (T* id = (begin); id != id##_end; id++)
#endif
#define skd_slice_each(T, id, slice) skd_each_(T, id, skd_slice_begin(slice), skd_slice_end(slice))
#define skd_vec_each(T, id, vec) skd_each_(T, id, skd_vec_begin(vec), skd_vec_end(vec))
#define skd_array_each(T, id, array) skd_each_(T, id, skd_array_begin(array), skd_array_end(array))
#define skd_vec_resize(ctx, vec, length) \
	skd_vec_resize_((ctx), &(vec), sizeof *(vec), (length))

// Requires a constructed vec.
#define skd_vec_push(ctx, vec, value) \
	(skd_vec_reserve_((ctx), &(vec), sizeof(*(vec)), SKD_VEC_HEADER(vec)->length + 1) \
		? ((vec)[SKD_VEC_HEADER(vec)->length++] = (value), true) \
		: false)

#define skd_vec_pop(vec) ((vec)[--SKD_VEC_HEADER(vec)->length])
#define skd_vec_last(vec) ((vec)[SKD_VEC_HEADER(vec)->length - 1])
#define skd_vec_clear(vec) ((void)((vec) ? (SKD_VEC_HEADER(vec)->length = 0) : 0))
#define skd_vec_delete(vec) skd_vec_delete_(&(vec), sizeof(*(vec)))
#define skd_vec_clone(ctx, vec, allocator, source) \
	skd_vec_clone_((ctx), &(vec), (allocator), sizeof *(vec), skd_slice_data(source), \
		skd_slice_length(source))

SKD_INLINE SKDElements skd_vec_slice(const void* vec) {
	return skd_agg(SKDElements){ vec, skd_vec_length(vec) };
}

#define skd_slice_new(ctx, slice, allocator, source, count) \
	skd_slice_new_((ctx), &(slice)->buffer, &(slice)->length, (allocator), (source), \
		sizeof *(slice)->buffer, (count))

#define skd_slice_clone(ctx, slice, allocator, source) \
	skd_slice_new(ctx, slice, allocator, skd_slice_data(source), skd_slice_length(source))

#define skd_slice_append(ctx, slice, allocator, vec) \
	skd_slice_append_((ctx), &(slice)->buffer, &(slice)->length, (allocator), (vec), \
		sizeof *(slice)->buffer, skd_vec_length(vec))

#if SKD_BITSET_WORD_SIZE == 32
typedef SKDUint32 SKDBitsetWord;
#define SKD_BITSET_SHIFT 5
#elif SKD_BITSET_WORD_SIZE == 64
typedef SKDUint64 SKDBitsetWord;
#define SKD_BITSET_SHIFT 6
#else
#error "SKD_BITSET_WORD_SIZE is 32 or 64"
#endif

#define SKD_BITSET_BITS ((SKDLength)1 << SKD_BITSET_SHIFT)

struct SKDBitset {
	const SKDAllocator* allocator; // The backing allocator for this bitset
	SKDBitsetWord*      words;     // backed by SKDBitset::allocator
	SKDLength           size;
};

#if SKD_BIGINT_WORD_SIZE == 32
typedef SKDUint32 SKDBigintWord;
#elif SKD_BIGINT_WORD_SIZE == 64
typedef SKDUint64 SKDBigintWord;
#else
#error "SKD_BIGINT_WORD_SIZE is 32 or 64"
#endif

// Bits in a big integer. Any f64 fits when printed exactly.
#define SKD_BIGINT_BITS 1536
#define SKD_BIGINT_LIMBS (SKD_BIGINT_BITS / SKD_BIGINT_WORD_SIZE)

typedef SKDArray(SKDBigintWord, SKD_BIGINT_LIMBS) SKDBigint;

struct SKDFloatFormat {
	SKDSint32 precision;
	SKDSint32 minimum;
	SKDSint32 maximum;
};

struct SKDVersion {
	SKDUint8 major;
	SKDUint8 minor;
	SKDUint8 patch;
};

SKD_API SKDString skd_status_string(SKDStatus status);
SKD_API SKDString skd_diagnostic_kind_name(SKDDiagnosticKind kind);

SKD_API void skd_memory_copy(void* SKD_RESTRICT destination, const void* SKD_RESTRICT source,
                             SKDLength length);
SKD_API void skd_memory_fill(void* destination, SKDUint8 value, SKDLength length);
SKD_API SKDSint32 skd_memory_compare(const void* a, const void* b, SKDLength length);

SKD_INLINE SKDString skd_string_slice(SKDString string, SKDLength offset, SKDLength length) {
	const SKDLength size = skd_string_length(string);
	offset = SKD_MIN(offset, size);
	length = SKD_MIN(length, size - offset);
	SKDUint8* const data = skd_slice_data(string);
	return skd_string_make(data ? data + offset : SKD_NULLPTR, length);
}

SKD_INLINE SKDString skd_string_drop(SKDString string, SKDLength count) {
	return skd_string_slice(string, count, SKD_LENGTH_MAX);
}

SKD_INLINE SKDUint8 skd_string_at(SKDString string, SKDLength index) {
	return index < skd_string_length(string) ? skd_slice_load(string, index) : 0;
}

SKD_INLINE SKDBool skd_string_equal(SKDString lhs, SKDString rhs) {
	const SKDLength length = skd_string_length(lhs);
	return length == skd_string_length(rhs)
	    && skd_memory_compare(skd_slice_data(lhs), skd_slice_data(rhs), length) == 0;
}

SKD_INLINE SKDBool skd_string_begins(SKDString string, SKDString prefix) {
	return skd_string_equal(skd_string_slice(string, 0, skd_string_length(prefix)), prefix);
}

SKD_INLINE SKDBool skd_string_ends(SKDString string, SKDString suffix) {
	const SKDLength length = skd_string_length(string);
	const SKDLength tail = skd_string_length(suffix);
	return tail <= length && skd_string_equal(skd_string_drop(string, length - tail), suffix);
}

SKD_API SKDBool skd_string_fold_equal(SKDString lhs, SKDString rhs);
SKD_API SKDLength skd_string_search(const SKDString* strings, SKDLength count, SKDLength stride,
                                    SKDString name);
SKD_API SKDBool skd_string_qualify(SKDContext* ctx, const SKDAllocator* allocator, SKDString module,
                                   SKDString name, SKDString* qualified);
SKD_API SKDBool skd_string_find(SKDString string, SKDString needle, SKDLength* index);
SKD_API SKDLength skd_string_until(SKDString string, SKDString set);

SKD_INLINE SKDLength skd_string_index(SKDString string, SKDUint8 c) {
	return skd_string_until(string, skd_string_make(&c, 1));
}

SKD_INLINE SKDLength skd_char_lane(SKDUint8 c) {
	return skd_string_index(SKD_STRING("xyzwrgba"), c);
}

SKD_API SKDBool skd_lines_init(SKDContext* ctx, SKDLines* lines, const SKDAllocator* allocator,
                               SKDString source);
SKD_API void skd_lines_find(const SKDLines* lines, SKDLength offset, SKDUint32* line,
                            SKDUint32* column);
SKD_API SKDDiagnostic skd_diagnostic_make(SKDStatus status, SKDString file, const SKDLines* lines,
                                          SKDOffset offset);
SKD_API SKDDiagnostic skd_diagnostic_bare(SKDStatus status);
SKD_API SKDDiagnostic skd_diagnostic_locate_none(const void* udata, SKDLocation at);

typedef SKDSint32 (*SKDCompare)(const void* udata, const void* a, const void* b);

SKD_API void skd_sort(void* data, void* spare, SKDLength count, SKDLength size, SKDCompare compare,
                      const void* udata);

SKD_API SKDBool skd_vec_new_(SKDContext* ctx, void* vec, const SKDAllocator* allocator,
                             SKDLength elem_size, SKDLength capacity);
SKD_API SKDBool skd_vec_reserve_(SKDContext* ctx, void* vec, SKDLength elem_size,
                                 SKDLength capacity);
SKD_API SKDBool skd_vec_resize_(SKDContext* ctx, void* vec, SKDLength elem_size, SKDLength length);
SKD_API void skd_vec_delete_(void* vec, SKDLength elem_size);
SKD_API SKDBool skd_vec_clone_(SKDContext* ctx, void* vec, const SKDAllocator* allocator,
                               SKDLength elem_size, const void* source, SKDLength length);

SKD_API SKDBool skd_slice_new_(SKDContext* ctx, void* data, SKDLength* length,
                               const SKDAllocator* allocator, const void* source,
                               SKDLength elem_size, SKDLength count);
SKD_API SKDBool skd_slice_append_(SKDContext* ctx, void* data, SKDLength* length,
                                  const SKDAllocator* allocator, const void* source,
                                  SKDLength elem_size, SKDLength count);

SKD_API SKDBool skd_bitset_init(SKDContext* ctx, SKDBitset* bitset, const SKDAllocator* allocator,
                                SKDLength size);
SKD_API void skd_bitset_fini(SKDBitset* bitset);
SKD_API SKDBool skd_bitset_resize(SKDContext* ctx, SKDBitset* bitset, SKDLength size);

SKD_API void skd_bitset_mark_range(SKDBitset* bitset, SKDLength first, SKDLength count);
SKD_API void skd_bitset_clear_range(SKDBitset* bitset, SKDLength first, SKDLength count);
SKD_API void skd_bitset_copy_range(SKDBitset* bitset, SKDLength to, SKDLength from,
                                   SKDLength count);
SKD_API SKDBool skd_bitset_test_range(const SKDBitset* bitset, SKDLength first, SKDLength count);
SKD_API void skd_bitset_join(SKDBitset* bitset, const SKDBitset* other);

SKD_API void skd_bigint_set(SKDBigint* big, SKDUint64 value, SKDLength shift);
SKD_API SKDBigint* skd_bigint_mul(SKDBigint* big, SKDUint32 factor, SKDUint32 carry);
SKD_API void skd_bigint_shift(SKDBigint* big, SKDLength bits);
SKD_API const SKDBigint* skd_bigint_add(SKDBigint* sum, const SKDBigint* left,
                                        const SKDBigint* right);
SKD_API void skd_bigint_sub(SKDBigint* big, const SKDBigint* right);
SKD_API SKDSint32 skd_bigint_compare(const SKDBigint* left, const SKDBigint* right);
SKD_API SKDSint32 skd_bigint_bits(const SKDBigint* big);

#if defined(SKD_COMPILER_MSVC) && (defined(SKD_ARCH_X86_64) || defined(SKD_ARCH_AARCH64))
unsigned char _BitScanForward64(unsigned long* index, unsigned __int64 mask);
unsigned char _BitScanReverse64(unsigned long* index, unsigned __int64 mask);
#pragma intrinsic(_BitScanForward64, _BitScanReverse64)
#endif

SKD_INLINE SKDUint32 skd_ctz(SKDUint64 value) {
#if defined(SKD_COMPILER_GCC) || defined(SKD_COMPILER_CLANG)
	return (SKDUint32)__builtin_ctzll(value);
#elif defined(SKD_COMPILER_MSVC) && (defined(SKD_ARCH_X86_64) || defined(SKD_ARCH_AARCH64))
	unsigned long index = 0;
	_BitScanForward64(&index, value);
	return (SKDUint32)index;
#else
	SKDUint32 count = 0;
	for (; !(value & 1); value >>= 1) {
		count++;
	}
	return count;
#endif
}

SKD_INLINE SKDUint32 skd_popcount(SKDUint64 value) {
#if defined(SKD_COMPILER_GCC) || defined(SKD_COMPILER_CLANG)
	return (SKDUint32)__builtin_popcountll(value);
#else
	value -= value >> 1 & 0x5555555555555555ull;
	value = (value & 0x3333333333333333ull) + (value >> 2 & 0x3333333333333333ull);
	value = (value + (value >> 4)) & 0x0f0f0f0f0f0f0f0full;
	return (SKDUint32)(value * 0x0101010101010101ull >> 56);
#endif
}

SKD_INLINE SKDUint32 skd_clz(SKDUint64 value) {
#if defined(SKD_COMPILER_GCC) || defined(SKD_COMPILER_CLANG)
	return (SKDUint32)__builtin_clzll(value);
#elif defined(SKD_COMPILER_MSVC) && (defined(SKD_ARCH_X86_64) || defined(SKD_ARCH_AARCH64))
	unsigned long index = 0;
	_BitScanReverse64(&index, value);
	return 63 - (SKDUint32)index;
#else
	SKDUint32 count = 0;
	for (; !(value >> 63); value <<= 1) {
		count++;
	}
	return count;
#endif
}

SKD_INLINE SKDUint64 skd_brev(SKDUint64 x, SKDUint32 bits) {
	x = (x >> 1  & 0x5555555555555555ull) | (x & 0x5555555555555555ull) << 1;
	x = (x >> 2  & 0x3333333333333333ull) | (x & 0x3333333333333333ull) << 2;
	x = (x >> 4  & 0x0f0f0f0f0f0f0f0full) | (x & 0x0f0f0f0f0f0f0f0full) << 4;
	x = (x >> 8  & 0x00ff00ff00ff00ffull) | (x & 0x00ff00ff00ff00ffull) << 8;
	x = (x >> 16 & 0x0000ffff0000ffffull) | (x & 0x0000ffff0000ffffull) << 16;
	return (x >> 32 | x << 32) >> (64 - bits);
}

SKD_INLINE SKDLength skd_bitset_length(const SKDBitset* bitset) {
	return bitset->size;
}
SKD_INLINE SKDBitsetWord skd_bitset_bit(SKDLength idx) {
	return (SKDBitsetWord)1 << (idx & (SKD_BITSET_BITS - 1));
}
SKD_INLINE void skd_bitset_mark(SKDBitset* bitset, SKDLength idx) {
	bitset->words[idx >> SKD_BITSET_SHIFT] |= skd_bitset_bit(idx);
}
SKD_INLINE void skd_bitset_clear(SKDBitset* bitset, SKDLength idx) {
	bitset->words[idx >> SKD_BITSET_SHIFT] &= ~skd_bitset_bit(idx);
}
SKD_INLINE SKDBool skd_bitset_test(const SKDBitset* bitset, SKDLength idx) {
	return (bitset->words[idx >> SKD_BITSET_SHIFT] & skd_bitset_bit(idx)) != 0;
}

SKD_EXTERN_C_END

#endif
