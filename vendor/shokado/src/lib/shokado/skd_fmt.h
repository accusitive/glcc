#ifndef SKD_FMT_H
#define SKD_FMT_H

#include "skd_common.h"

SKD_EXTERN_C_BEGIN

// C11 variadic argument formatting without ... or va_list. The core idea here is to map formatees
// to (ptr, tag) pairs and pass the pairs as a (ptr, len) slice to a formater. Formats are always
// string literals.

typedef struct SKDStream SKDStream;
typedef struct SKDAny    SKDAny;
typedef struct SKDType   SKDType;
typedef struct SKDArg    SKDArg;

enum SKDTag {
	SKD_TAG_S8, SKD_TAG_S16, SKD_TAG_S32, SKD_TAG_S64,
	SKD_TAG_U8, SKD_TAG_U16, SKD_TAG_U32, SKD_TAG_U64,
	SKD_TAG_F32, SKD_TAG_F64, SKD_TAG_BOOL, SKD_TAG_STRING,
	// Pointer tags, left to SKDStream::display.
	SKD_TAG_POINTER, SKD_TAG_TYPE, SKD_TAG_ARG,
};
typedef enum SKDTag SKDTag;

struct SKDAny {
	const void* data;
	SKDTag      tag;
};

SKD_API SKDBool skd_fmt_(SKDStream* stream, SKDString format, const SKDAny* args, SKDLength count);

SKD_EXTERN_C_END

#if defined(__cplusplus)

#define SKD_TAG_OF(T, tag) SKD_INLINE SKD_CONSTEXPR SKDTag skd_tag(T) { return tag; }
SKD_TAG_OF(signed char,        SKD_TAG_S8)
SKD_TAG_OF(short,              SKD_TAG_S16)
SKD_TAG_OF(int,                SKD_TAG_S32)
SKD_TAG_OF(long,               sizeof(long) == 8 ? SKD_TAG_S64 : SKD_TAG_S32)
SKD_TAG_OF(long long,          SKD_TAG_S64)
SKD_TAG_OF(unsigned char,      SKD_TAG_U8)
SKD_TAG_OF(unsigned short,     SKD_TAG_U16)
SKD_TAG_OF(unsigned int,       SKD_TAG_U32)
SKD_TAG_OF(unsigned long,      sizeof(long) == 8 ? SKD_TAG_U64 : SKD_TAG_U32)
SKD_TAG_OF(unsigned long long, SKD_TAG_U64)
SKD_TAG_OF(float,              SKD_TAG_F32)
SKD_TAG_OF(double,             SKD_TAG_F64)
SKD_TAG_OF(bool,               SKD_TAG_BOOL)
SKD_TAG_OF(const SKDString&,   SKD_TAG_STRING)
SKD_TAG_OF(const void*,        SKD_TAG_POINTER)
SKD_TAG_OF(const SKDType*,     SKD_TAG_TYPE)
SKD_TAG_OF(const SKDArg*,      SKD_TAG_ARG)
#undef SKD_TAG_OF

SKDTag skd_tag(char) = delete;

template<typename T>
SKDTag skd_tag(const T*) = delete;

template<typename T>
SKD_INLINE SKD_CONSTEXPR SKDAny skd_any(const T& value) {
	return { &value, skd_tag(value) };
}

// Formats have to be arrays rather than pointers. The length comes from the literal.
template<SKDLength N, typename... T>
SKD_INLINE SKDBool skd_fmt(SKDStream* stream, const char (&format)[N], const T&... args) {
	const SKDAny any[] = {
		{ SKD_NULLPTR, SKD_TAG_BOOL },
		skd_any(args)...
	};
	return skd_fmt_(stream, skd_string_make((SKDUint8*)format, N - 1), any + 1, sizeof...(T));
}

#else

#define SKD_TAG(x) \
	_Generic((x), \
		signed char:        SKD_TAG_S8, \
		short:              SKD_TAG_S16, \
		int:                SKD_TAG_S32, \
		long:               sizeof(long) == 8 ? SKD_TAG_S64 : SKD_TAG_S32, \
		long long:          SKD_TAG_S64, \
		unsigned char:      SKD_TAG_U8, \
		unsigned short:     SKD_TAG_U16, \
		unsigned int:       SKD_TAG_U32, \
		unsigned long:      sizeof(long) == 8 ? SKD_TAG_U64 : SKD_TAG_U32, \
		unsigned long long: SKD_TAG_U64, \
		float:              SKD_TAG_F32, \
		double:             SKD_TAG_F64, \
		_Bool:              SKD_TAG_BOOL, \
		SKDString:          SKD_TAG_STRING, \
		void*:              SKD_TAG_POINTER, \
		const void*:        SKD_TAG_POINTER, \
		SKDType*:           SKD_TAG_TYPE, \
		const SKDType*:     SKD_TAG_TYPE, \
		SKDArg*:            SKD_TAG_ARG, \
		const SKDArg*:      SKD_TAG_ARG)

#define SKD_DECAY(x) __typeof__((void)0, (x))
#define SKD_ANY(x) { (SKD_DECAY(x)[1]){ (x) }, SKD_TAG(x) }
#define SKD_FMT_ARG(x) , SKD_ANY(x)

// Expands to the format, the slice, and the slice length that skd_fmt_ accepts. Functions that
// format their own arguments pass these on.
#define SKD_FMT_ARGS(...) \
	SKD_STRING(SKD_PP_HEAD(__VA_ARGS__)), \
	(const SKDAny[]){ { SKD_NULLPTR, SKD_TAG_BOOL } SKD_PP_MAP_TAIL(SKD_FMT_ARG, __VA_ARGS__) } + 1, \
	(SKDLength)SKD_PP_COUNT(__VA_ARGS__) - 1

#define skd_fmt(stream, ...) skd_fmt_((stream), SKD_FMT_ARGS(__VA_ARGS__))

#endif

#endif
