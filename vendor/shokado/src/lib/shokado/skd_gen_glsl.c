#include "skd_gen.h"
#include "skd_context.h"
#include "skd_stream.h"
#include "skd_table.h"
#include "skd_fmt.h"
#include "skd_type.h"
#include "skd_math.h"
#include "skd_ir.h"

typedef struct SKDGLSLIndex       SKDGLSLIndex;
typedef struct SKDGLSLAccessChain SKDGLSLAccessChain;
typedef struct SKDGLSLFrame       SKDGLSLFrame;
typedef struct SKDGLSL            SKDGLSL;

enum SKDGLSLIndexKind {
	SKD_GLSL_INDEX_LITERAL, // an index or field number
	SKD_GLSL_INDEX_VALUE,   // indexed by rN
	SKD_GLSL_INDEX_OUT_OF_RANGE
};

enum SKDGLSLBase {
	SKD_GLSL_BASE_LOCAL,
	SKD_GLSL_BASE_GLOBAL,
	SKD_GLSL_BASE_HANDLE
};

struct SKDGLSLIndex {
	SKDUint32 kind;
	SKDUint32 value;
};

struct SKDGLSLAccessChain {
	SKDUint32 base_kind;
	SKDUint32 base;
	SKDLength first; // into SKDGLSL::indexes
	SKDLength count;
};

struct SKDGLSLFrame {
	const SKDIRFunction* function;
	const SKDIRInst*     loop;  // innermost LOOP
	SKDIRInsts           exits; // PHIs after that loop
	SKDIRInsts           joins; // PHIs after the innermost if
	SKDLength            arm;   // index of the current arm in that if
	SKDUint32            depth;
	SKDBool              main;
};

struct SKDGLSL {
	SKDGenerator                 base;
	SKDArena*                    text;       // generated prefixes and names, on the stack of the execute
	SKDVec(SKDGLSLIndex)         indexes;    // backed by a scratch arena of the context
	SKDVec(SKDString)            fn_names;   // name of each function once called, backed by a scratch arena of the context
	SKDVec(SKDUint32)            worklist;   // functions in the order they are written, backed by a scratch arena of the context
	SKDSet(SKDString)            names;      // backed by a scratch arena of the context
	SKDUint32*                   stamps;     // one per value of the function being written, backed by a scratch arena of the context
	SKDLength*                   places;     // one per value of the function being written, backed by a scratch arena of the context
	SKDBool*                     constants;  // constant constructs among the values of the function being written, same arena
	SKDBitset                    invariant;
	SKDUint32                    stamp;
	SKDTable                     keyed;      // backed by a scratch arena of the context
	SKDMap(SKDString, SKDUint64) prefixes;   // first suffix not yet known to be used, backed by a scratch arena of the context
	SKDMap(SKDString, SKDUint64) words;      // the lists each word is in, backed by a scratch arena of the context
	SKDUint64                    affixes[2]; // the lengths of the prefix words and of the suffix words
	SKDBool                      int64;
	SKDBool                      immediates;
	SKDUint64                    extensions[(SKD_GEN_EXT_COUNT + 63) / 64];
	SKDIRBindCounts              counts;
	SKDVec(SKDUint8)             uses;       // per global, 1 read, 2 written, 4 declared, 8 atomic, 32 queried, backed by a scratch arena of the context
	SKDVec(SKDUint8)             samples;
	SKDBufferStream              buffers[4]; // backed by a scratch arena of the context
	SKDStream*                   types;      // is SKDGLSL::buffers[0]
	SKDStream*                   globals;    // is SKDGLSL::buffers[1]
	SKDStream*                   prototypes; // is SKDGLSL::buffers[2]
	SKDStream*                   bodies;     // is SKDGLSL::buffers[3]
};

// Names avoid the reserved words and builtin functions of GLSL and anything that looks like a
// generated name. In these lists a # matches a run of digits and a * any text.
static const SKDString SKD_GLSL_RESERVED = SKD_STRING_INIT(
	"attribute const uniform varying buffer shared coherent volatile restrict readonly writeonly "
	"layout centroid flat smooth noperspective patch sample devicecoherent queuefamilycoherent "
	"workgroupcoherent subgroupcoherent shadercallcoherent nonprivate break continue do for while "
	"switch case default if else subroutine in out inout float double int void bool true false "
	"invariant precise discard return lowp mediump highp precision struct uint common partition "
	"active asm class union enum typedef template this resource goto inline noinline public static "
	"extern external interface long short half fixed unsigned superp input output filter sizeof cast "
	"namespace using length VULKAN atomic_uint sampler samplerShadow vec# ivec# uvec# bvec# dvec# "
	"hvec# fvec# i#vec# u#vec# f#vec# mat# mat#x# dmat# dmat#x# f#mat# f#mat#x# int#_t uint#_t "
	"float#_t sampler#* samplerB* samplerC* isampler* usampler* image#* imageB* imageC* iimage* "
	"uimage* texture#* textureB* textureC* itexture* utexture* subpassInput* isubpassInput* "
	"usubpassInput* *EXT *NV *ARB *AMD *QCOM *ARM *OES");

static const SKDString SKD_GLSL_BUILTIN_FUNCTIONS = SKD_STRING_INIT(
	"main abs acos acosh all any asin asinh atan atanh barrier bitCount bitfieldExtract "
	"bitfieldInsert bitfieldReverse ceil clamp controlBarrier cos cosh cross degrees determinant "
	"distance dot equal exp exp2 faceforward findLSB findMSB floor fma fract frexp greaterThan "
	"greaterThanEqual groupMemoryBarrier imulExtended inverse inversesqrt isinf isnan ldexp lessThan "
	"lessThanEqual log log2 matrixCompMult max min mix mod modf normalize not notEqual outerProduct "
	"pow radians reflect refract round roundEven sign sin sinh smoothstep sqrt step tan tanh "
	"transpose trunc uaddCarry umulExtended usubBorrow floatBitsToInt floatBitsToUint intBitsToFloat "
	"uintBitsToFloat float16BitsToInt16 float16BitsToUint16 int16BitsToFloat16 uint16BitsToFloat16 "
	"doubleBitsToInt64 doubleBitsToUint64 int64BitsToDouble uint64BitsToDouble halfBitsToInt16 "
	"halfBitsToUint16 int16BitsToHalf uint16BitsToHalf absoluteDifference addSaturate average "
	"averageRounded countLeadingZeros countTrailingZeros multiply32x16 subtractSaturate max3 min3 "
	"mid3 noise# shadow#D* atomic* subgroup* image* texture* texel* memoryBarrier* interpolateAt* "
	"dFd* fwidth* coopMat* pack# packUnorm#* packSnorm#* packHalf#* packDouble#* packFloat#* "
	"packInt#* packUint#* unpack# unpackUnorm#* unpackSnorm#* unpackHalf#* unpackDouble#* "
	"unpackFloat#* unpackInt#* unpackUint#*");

static const SKDString SKD_GLSL_GENERATED = SKD_STRING_INIT(
	"r# r#_* in_# out_# storage_# constant_# image_# sampled_# immediate_# Storage_# Constant_# "
	"Immediates");

static const SKDString SKD_GLSL_SWIZZLE = SKD_STRING_INIT("xyzw");

static const SKDString SKD_GLSL_INDICES[][2] = {
	{ SKD_STRING_INIT(""), SKD_STRING_INIT("") },
	{ SKD_STRING_INIT(", index = 1"), SKD_STRING_INIT("_1") }
};

static const SKDString SKD_GLSL_DEPTHS[] = {
#define SKD(name, text, ir, glsl, ...) SKD_STRING_INIT(glsl),
#include "tab/ir_depth.inl"
};

typedef struct SKDGLSLInterpolation SKDGLSLInterpolation;

struct SKDGLSLInterpolation {
	SKDString       qualifier;
	SKDGenExtension extension;
};

static const SKDGLSLInterpolation SKD_GLSL_INTERPOLATIONS[] = {
#define SKD(name, text, glsl, spirv, air, sampled, extension, ...) \
	{ SKD_STRING_INIT(glsl), SKD_GEN_EXT_##extension },
#include "tab/ir_interpolate.inl"
};

static const SKDGLSLInterpolation SKD_GLSL_SAMPLINGS[] = {
#define SKD(name, text, glsl, spirv, air, extension) \
	{ SKD_STRING_INIT(glsl), SKD_GEN_EXT_##extension },
#include "tab/ir_sampling.inl"
};

static const struct {
	SKDString       name;
	SKDGenExtension extension;
} SKD_GLSL_CONTEXTS[] = {
#define SKD(name, text, type, stages, glsl, spirv, opengl, air, msl, dxil, semantic, kind, system, \
            interpolate, row, extension) \
	{ SKD_STRING_INIT(glsl), SKD_GEN_EXT_##extension },
#include "tab/ir_context.inl"
};

static const struct {
	SKDString       name;
	SKDGenExtension extension;
} SKD_GLSL_BUILTINS[] = {
#define SKD(name, text, type, length, stages, glsl, spirv, opengl, air, msl, semantic, kind, \
            system, interpolate, row, extension, ...) \
	{ SKD_STRING_INIT(glsl), SKD_GEN_EXT_##extension },
#include "tab/ir_builtin.inl"
};

static const struct {
	SKDOperator     op;
	SKDString       name;
	SKDGenExtension extension;
} SKD_GLSL_OPCODES[] = {
#define SKD(name, text, commutes, effect, results, least, most, types, kinds, op, bools, sints, \
            uints, floats, spirv, std450, glsl, llvm, fixed, dxil, air, extension, ...) \
	{ SKD_OPERATOR_##op, SKD_STRING_INIT(glsl), SKD_GEN_EXT_##extension },
#include "tab/ir_opcode.inl"
};

static const struct {
	SKDString name;
	SKDBool   es;
} SKD_GLSL_EXTENSIONS[] = {
#define SKD(name, glsl, es, ...) { SKD_STRING_INIT(glsl), es },
#include "tab/gen_extension.inl"
};

static void skd_glsl_block(SKDGLSL* glsl, SKDStream* stream, const SKDGLSLFrame* frame,
                           const SKDIRBlock* block);

#define skd_glsl_fail(glsl, ...) skd_fail((glsl)->base.ctx, SKD_STATUS_GEN, __VA_ARGS__)

static void skd_glsl_require(SKDGLSL* glsl, SKDGenExtension extension, SKDBool needed) {
	glsl->extensions[extension / 64] |= (SKDUint64)needed << (extension % 64);
}

static SKDBool skd_glsl_has_ext(const SKDGLSL* glsl, SKDGenExtension extension) {
	return (glsl->extensions[extension / 64] >> (extension % 64) & 1) != 0;
}

static SKDString skd_glsl_lane(SKDUint32 index) {
	return skd_string_slice(SKD_GLSL_SWIZZLE, index, 1);
}

// Words are keyed without their *, with the bits of their list shifted by 3 for a prefix and by 6
// for a suffix.
static void skd_glsl_add_words(SKDGLSL* glsl, SKDString words, SKDUint64 bits) {
	for (SKDLength n = skd_string_length(words), i = 0; i < n; i++) {
		const SKDString rest = skd_string_drop(words, i);
		const SKDLength end = skd_string_index(rest, ' ');
		const SKDBool prefix = skd_string_at(rest, end - 1) == '*';
		const SKDBool suffix = skd_string_at(rest, 0) == '*';
		const SKDString key = skd_string_slice(rest, suffix, end - prefix - suffix);
		SKDUint32 found = (SKDUint32)skd_vec_length(glsl->words.keys);
		if (!skd_map_find(skd_string, &glsl->words, key, &found)) {
			skd_map_insert(glsl->base.ctx, skd_string, &glsl->words, key, (SKDUint64)0);
		}
		glsl->words.values[found] |= bits << (prefix * 3 + suffix * 6);
		glsl->affixes[suffix] |= (SKDUint64)(prefix || suffix) << skd_string_length(key);
		i += end;
	}
}

static SKDUint64 skd_glsl_find_word(const SKDGLSL* glsl, SKDString key, SKDUint32 shift) {
	SKDUint32 found = 0;
	const SKDBool hit = skd_map_find(skd_string, &glsl->words, key, &found);
	return hit ? glsl->words.values[found] >> shift & 7 : 0;
}

#define SKD_GLSL_WORD_LIMIT 32

// Runs of digits are looked up as # and #s of the name as *. No word has a * or reaches
// SKD_GLSL_WORD_LIMIT.
static SKDUint64 skd_glsl_match(const SKDGLSL* glsl, SKDString name) {
	const SKDLength n = skd_string_length(name);
	SKDUint8 text[SKD_GLSL_WORD_LIMIT];
	SKDLength length = 0;
	for (SKDLength i = 0; i < n && length < SKD_GLSL_WORD_LIMIT; i++) {
		const SKDUint8 c = skd_slice_load(name, i);
		const SKDBool digit = skd_char_is_digit(c);
		if (!digit || i == 0 || !skd_char_is_digit(skd_slice_load(name, i - 1))) {
			const SKDUint8 own = c == '#' ? '*' : c;
			text[length++] = digit ? '#' : own;
		}
	}
	const SKDString digits = skd_string_make(text, length);
	SKDUint64 bits = skd_glsl_find_word(glsl, digits, 0);
	bits |= skd_string_index(name, '#') == n ? skd_glsl_find_word(glsl, name, 0) : 0;
	for (SKDLength i = 1; i < SKD_GLSL_WORD_LIMIT; i++) {
		const SKDString start = skd_string_slice(digits, 0, i);
		const SKDString end = skd_string_drop(name, n - i);
		bits |= i <= length && (glsl->affixes[0] >> i & 1) ? skd_glsl_find_word(glsl, start, 3) : 0;
		bits |= i <= n && (glsl->affixes[1] >> i & 1) ? skd_glsl_find_word(glsl, end, 6) : 0;
	}
	return bits;
}

#define SKD_GLSL_NAME_LIMIT 480

static SKDBool skd_glsl_has_gl_prefix(SKDString text) {
	const SKDUint8 third = skd_string_at(text, 2);
	if (third != '_' && third != ':') {
		return false;
	}
	return skd_string_begins(text, SKD_STRING("gl")) || skd_string_begins(text, SKD_STRING("GL"));
}

// Print a name made safe for GLSL and return whether it changed. Names that start with gl_ or GL_,
// or that contain __, are reserved in GLSL. An x is added after that gl or GL and after each
// underscore that is followed by another or ends the name. Parts of a qualified name are joined
// with a single underscore. Names are first truncated to SKD_GLSL_NAME_LIMIT, as GLSL allows 1024
// characters at most and every character can gain an x.
static SKDBool skd_glsl_print_identifier(SKDStream* stream, SKDString name) {
	const SKDString text = skd_string_slice(name, 0, SKD_GLSL_NAME_LIMIT);
	const SKDBool reserved = skd_glsl_has_gl_prefix(text);
	SKDBool changed = skd_string_length(text) != skd_string_length(name);
	for (SKDLength n = skd_string_length(text), i = 0; i < n; i++) {
		const SKDUint8 at = skd_slice_load(text, i);
		const SKDUint8 c = at == ':' || at == '.' ? '_' : at;
		const SKDUint8 next = i + 1 < n ? skd_slice_load(text, i + 1) : '_';
		if (at == ':' && next == ':') {
			continue;
		}
		const SKDBool x = (i == 1 && reserved)
		               || (c == '_' && (next == '_' || next == ':' || next == '.'));
		changed |= x || c != at;
		skd_stream_print_char(stream, c);
		skd_stream_print(stream, x ? SKD_STRING("x") : SKD_STRING(""));
	}
	return changed;
}

static const SKDString* skd_glsl_lookup(const SKDGLSL* glsl, const void* key, SKDString name) {
	SKDUint32 found = 0;
	const SKDBool hit = key
		? skd_table_find_key(&glsl->keyed, skd_hash_key(key), &found)
		: skd_set_find(skd_string, &glsl->names, name, &found);
	return hit ? &glsl->names.keys[found] : SKD_NULLPTR;
}

// Find or make the record of a prefix and return the first name from it that is not used. The
// search for a free suffix resumes where it last stopped for that prefix.
static SKDString skd_glsl_choose_name(SKDGLSL* glsl, SKDString base, SKDUint32 overload) {
	SKDContext* const ctx = glsl->base.ctx;
	const SKDAllocator* const allocator = &glsl->text->allocator;
	const SKDBool reserved = skd_glsl_match(glsl, base) != 0;
	SKDBufferStream buffer;
	SKDString text;
	SKDStream* const stream = skd_acquire_scratch_stream(ctx, &buffer);
	skd_glsl_print_identifier(stream, base);
	if (overload != 0) {
		skd_fmt(stream, "_{}", overload);
	}
	skd_buffer_stream_result(&buffer, &text);
	SKDUint32 prefix = (SKDUint32)skd_vec_length(glsl->prefixes.keys);
	if (!skd_map_find(skd_string, &glsl->prefixes, text, &prefix)) {
		SKDString clone;
		skd_slice_clone(ctx, &clone, allocator, text);
		skd_map_insert(ctx, skd_string, &glsl->prefixes, clone, (SKDUint64)0);
	}
	skd_release_scratch_stream(ctx, &buffer);
	const SKDString stem = glsl->prefixes.keys[prefix];
	for (SKDUint64 attempt = glsl->prefixes.values[prefix];; attempt++) {
		SKDStream* const suffixed = skd_acquire_scratch_stream(ctx, &buffer);
		text = stem;
		if (attempt != 0 || reserved) {
			skd_fmt(suffixed, "{}_b{}", stem, attempt);
			skd_buffer_stream_result(&buffer, &text);
		}
		const SKDBool unused = !skd_glsl_lookup(glsl, SKD_NULLPTR, text);
		SKDString name = text;
		if (unused && skd_slice_data(text) != skd_slice_data(stem)) {
			skd_slice_clone(ctx, &name, allocator, text);
		}
		skd_release_scratch_stream(ctx, &buffer);
		if (unused) {
			glsl->prefixes.values[prefix] = attempt + 1;
			return name;
		}
	}
}

static void skd_glsl_insert_name(SKDGLSL* glsl, const void* key, SKDString name) {
	const SKDUint32 index = (SKDUint32)skd_vec_length(glsl->names.keys);
	skd_set_insert(glsl->base.ctx, skd_string, &glsl->names, name);
	if (key) {
		skd_table_insert(glsl->base.ctx, &glsl->keyed, skd_hash_key(key), index);
	}
}

static void skd_glsl_field(const SKDGLSL* glsl, SKDStream* stream, const SKDType* type,
                           SKDLength index)
{
	const SKDString name = skd_type_name(type, index);
	SKDLength end = skd_string_length(name);
	for (; end > 0 && skd_char_is_digit(skd_slice_load(name, end - 1)); end--) {
	}
	const SKDBool changed = skd_glsl_print_identifier(stream, name);
	if (changed || (skd_glsl_match(glsl, name) & 1)
	 || skd_string_ends(skd_string_slice(name, 0, end), SKD_STRING("_f")))
	{
		skd_fmt(stream, "_f{}", index);
	}
}

static const struct {
	SKDString       names[2];
	SKDGenExtension subgroup;
} SKD_GLSL_SCALARS[] = {
#define SKD(name, text, kind, bits, ctype, glsl, vec, subgroup, ...) \
	{ { SKD_STRING_INIT(glsl), SKD_STRING_INIT(vec) }, SKD_GEN_EXT_##subgroup },
#include "tab/scalar.inl"
};

static void skd_glsl_require_scalar(SKDGLSL* glsl, SKDScalarType scalar) {
	if (scalar.bits == 32) {
		return;
	}
	const SKDGenOptions* const options = glsl->base.options;
	glsl->int64 |= scalar.bits == 64;
	if (options->es) {
		skd_glsl_require(glsl, SKD_GEN_EXT_EXPLICIT_TYPES, true);
	} else if (scalar.bits == 64 && options->gl_arb_gpu_shader_int64) {
		skd_glsl_require(glsl, SKD_GEN_EXT_INT64, true);
	} else if (scalar.bits == 16 && scalar.kind == SKD_SCALAR_KIND_FLOAT
	        && options->gl_amd_gpu_shader_half_float)
	{
		skd_glsl_require(glsl, SKD_GEN_EXT_AMD_HALF_FLOAT, true);
	} else if (scalar.bits == 16 && scalar.kind != SKD_SCALAR_KIND_FLOAT
	        && options->gl_amd_gpu_shader_int16)
	{
		skd_glsl_require(glsl, SKD_GEN_EXT_AMD_INT16, true);
	} else if (options->gl_nv_gpu_shader5) {
		skd_glsl_require(glsl, SKD_GEN_EXT_NV_SHADER5, true);
	} else {
		skd_glsl_require(glsl, SKD_GEN_EXT_EXPLICIT_TYPES, true);
	}
}

static void skd_glsl_scalar_name(SKDGLSL* glsl, SKDStream* stream, SKDScalarType scalar,
                                 SKDBool prefix)
{
	skd_glsl_require_scalar(glsl, scalar);
	skd_stream_print(stream, SKD_GLSL_SCALARS[skd_type_scalar_row(scalar)].names[prefix]);
}

static const SKDType* skd_glsl_elem(const SKDType* type, SKDLength* count) {
	*count = skd_type_length(type);
	return skd_type_elem(type);
}

static void skd_glsl_type(SKDGLSL* glsl, SKDStream* stream, const SKDType* type) {
	const SKDType* const base = skd_type_unarray(type);
	SKDLength count = 0;
	if (base->kind == SKD_TYPE_KIND_SCALAR) {
		skd_glsl_scalar_name(glsl, stream, skd_type_scalar_of(base), false);
	} else if (base->kind == SKD_TYPE_KIND_VECTOR) {
		skd_glsl_scalar_name(glsl, stream, skd_type_scalar_of(base), true);
		skd_fmt(stream, "vec{}", skd_type_lanes(base));
	} else if (base->kind == SKD_TYPE_KIND_MATRIX) {
		skd_glsl_scalar_name(glsl, stream, skd_type_scalar_of(base), true);
		skd_fmt(stream, "mat{}x{}", skd_type_cols(base), skd_type_rows(base));
	} else if (base->kind == SKD_TYPE_KIND_ENUM) {
		skd_stream_print(stream, SKD_STRING("int"));
	} else if (base->kind == SKD_TYPE_KIND_DOMAIN) {
		skd_glsl_type(glsl, stream, skd_type_underlying(base));
	} else if (base->kind == SKD_TYPE_KIND_STRUCT) {
		skd_stream_print(stream, *skd_glsl_lookup(glsl, base, SKD_STRING("")));
	} else if (base->kind == SKD_TYPE_KIND_REF) {
		skd_glsl_type(glsl, stream, skd_type_nonref(base));
	} else if (skd_type_is_handle(base)) {
		skd_stream_print(stream, skd_type_is_sampled(base) ? SKD_STRING("uvec4") : SKD_STRING("uvec2"));
	} else {
		skd_stream_print(stream, SKD_STRING("void"));
	}
	for (const SKDType* at = skd_glsl_elem(type, &count); at; at = skd_glsl_elem(at, &count)) {
		if (count != 0) {
			skd_fmt(stream, "[{}]", count);
		} else {
			skd_stream_print(stream, SKD_STRING("[]"));
		}
	}
}

static void skd_glsl_opaque_type(SKDStream* stream, const SKDType* type, SKDBool sampled,
                                 SKDBool shadow)
{
	static const SKDString DIMS[] = {
		SKD_STRING_INIT(""), SKD_STRING_INIT("1D"), SKD_STRING_INIT("2D"), SKD_STRING_INIT("3D"),
		SKD_STRING_INIT(""), SKD_STRING_INIT(""), SKD_STRING_INIT("Cube")
	};
	const SKDTypeImage* const image = skd_type_as_image(type);
	const SKDString dim = skd_type_is_multisampled(image)
		? SKD_STRING("2DMS")
		: DIMS[image->dimensions];
	const SKDString prefix = SKD_GLSL_SCALARS[skd_type_scalar_row(skd_type_texel(type))].names[1];
	const SKDString kind = sampled ? SKD_STRING("sampler") : SKD_STRING("image");
	const SKDString array = skd_type_is_layered(image) ? SKD_STRING("Array") : SKD_STRING("");
	const SKDString compares = shadow ? SKD_STRING("Shadow") : SKD_STRING("");
	skd_fmt(stream, "{}{}{}{}{}", prefix, kind, dim, array, compares);
}

static void skd_glsl_separate(SKDStream* stream, SKDLength index) {
	skd_stream_print(stream, index != 0 ? SKD_STRING(", ") : SKD_STRING(""));
}

// Name a type and declare the types a struct is made of first, as GLSL requires structs to be
// declared before use.
static void skd_glsl_name_type(SKDGLSL* glsl, const SKDType* type) {
	const SKDBool structure = type->kind == SKD_TYPE_KIND_STRUCT;
	if (type->kind == SKD_TYPE_KIND_SAMPLER) {
		skd_glsl_fail(glsl, "OpenGL has no separate samplers and binds '[sampled; N]T' instead");
	} else if (structure && skd_glsl_lookup(glsl, type, SKD_STRING(""))) {
		return;
	}
	for (SKDLength n = skd_type_part_count(type), i = 0; i < n; i++) {
		skd_glsl_name_type(glsl, skd_type_part(type, i));
	}
	if (!structure) {
		return;
	}
	SKDStream* const types = glsl->types;
	const SKDString name = skd_glsl_choose_name(glsl, skd_type_nominal_name(type), 0);
	skd_glsl_insert_name(glsl, type, name);
	skd_fmt(types, "struct {} {{\n", name);
	for (SKDLength n = skd_type_length(type), i = 0; i < n; i++) {
		skd_stream_print_char(types, '\t');
		skd_glsl_type(glsl, types, skd_type_member(type, i));
		skd_stream_print_char(types, ' ');
		skd_glsl_field(glsl, types, type, i);
		skd_stream_print(types, SKD_STRING(";\n"));
	}
	skd_stream_print(types, SKD_STRING("};\n\n"));
}

static void skd_glsl_literal(SKDGLSL* glsl, SKDStream* stream, const SKDType* type, SKDUint64 imm) {
	if (type->kind == SKD_TYPE_KIND_ENUM) {
		skd_stream_print_s64(stream, (SKDSint64)imm);
		return;
	}
	const SKDScalarType scalar = skd_type_scalar_of(type);
	const SKDScalarKind kind = scalar.kind;
	const SKDUint32 bits = scalar.bits;
	const SKDBool real = kind == SKD_SCALAR_KIND_FLOAT;
	skd_glsl_require_scalar(glsl, scalar);
	// Infinity and NaN are written as a division by zero because GLSL has no literal for either.
	const SKDFloat32 value = skd_f32_from_bits((SKDUint32)imm);
	// Literals of a width with no suffix in GLSL are wrapped in a constructor.
	const SKDBool wrapped = real
		? bits == 16
		: bits != 32 && (bits != 64 || kind == SKD_SCALAR_KIND_SINT || kind == SKD_SCALAR_KIND_BOOL);
	if (wrapped) {
		skd_glsl_scalar_name(glsl, stream, scalar, false);
		skd_stream_print_char(stream, '(');
	}
	// Print the smallest signed integer as -max - 1 since its magnitude does not fit in a literal.
	if (kind == SKD_SCALAR_KIND_BOOL) {
		skd_fmt(stream, "{}", (SKDBool)imm);
	} else if (real && skd_f32_is_nan((SKDUint32)imm)) {
		skd_stream_print(stream, SKD_STRING("(0.0 / 0.0)"));
	} else if (real && !skd_f32_is_finite((SKDUint32)imm)) {
		skd_fmt(stream, "({}1.0 / 0.0)", value < 0 ? SKD_STRING("-") : SKD_STRING(""));
	} else if (real && bits == 16) {
		skd_fmt(stream, "{:h}", value);
	} else if (real) {
		skd_fmt(stream, "{}", value);
	} else if (kind == SKD_SCALAR_KIND_UINT) {
		skd_fmt(stream, "{}u{}", imm, bits == 64 ? SKD_STRING("l") : SKD_STRING(""));
	} else if (bits == 32 && (SKDSint64)imm == -2147483647 - 1) {
		skd_stream_print(stream, SKD_STRING("(-2147483647 - 1)"));
	} else if (bits == 64 && (SKDSint64)imm == (SKDSint64)(1ull << 63)) {
		skd_stream_print(stream, SKD_STRING("(-9223372036854775807l - 1l)"));
	} else if (bits == 64) {
		skd_fmt(stream, "{}l", (SKDSint64)imm);
	} else {
		skd_stream_print_s64(stream, (SKDSint64)imm);
	}
	if (wrapped) {
		skd_stream_print_char(stream, ')');
	}
}

static void skd_glsl_value(SKDGLSL* glsl, SKDStream* stream, const SKDType* type,
                           SKDIROperand operand)
{
	if (operand.literal) {
		skd_glsl_literal(glsl, stream, type, skd_ir_literal_imm(type, operand));
		return;
	}
	skd_fmt(stream, "r{}", operand.word);
}

#define skd_glsl_type_of(glsl, value) skd_gen_type_of(&(glsl)->base, (value))
#define skd_glsl_operand_type(glsl, inst, index) \
	skd_gen_operand_type(&(glsl)->base, (inst), (index))

static SKDBool skd_glsl_out_of_range(const SKDGLSL* glsl, const SKDIRInst* inst) {
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDLength last = skd_slice_length(skd_ir_operands(inst)) - 1;
	const SKDIRFunction* const fn = glsl->base.function;
	return (opcode == SKD_IR_EXTRACT || opcode == SKD_IR_INSERT || opcode == SKD_IR_ACCESS)
	    && skd_ir_is_literal_at(inst, last)
	    && (skd_ir_index(inst, last) > 0x7fffffff || !skd_ir_is_constant(fn, inst, last));
}

static SKDGLSLIndex skd_glsl_index(const SKDGLSL* glsl, const SKDIRInst* inst) {
	const SKDLength last = skd_slice_length(skd_ir_operands(inst)) - 1;
	if (skd_glsl_out_of_range(glsl, inst)) {
		return skd_agg(SKDGLSLIndex){ SKD_GLSL_INDEX_OUT_OF_RANGE, skd_ir_result(inst) };
	}
	const SKDUint32 kind = skd_ir_is_literal_at(inst, last)
		? SKD_GLSL_INDEX_LITERAL
		: SKD_GLSL_INDEX_VALUE;
	return skd_agg(SKDGLSLIndex){ kind, skd_ir_index(inst, last) };
}

static void skd_glsl_trace_chain(SKDGLSL* glsl, SKDIRValue value, SKDGLSLAccessChain* chain) {
	const SKDIRInst* const source = skd_slice_addr(glsl->base.function->values, value)->def;
	const SKDIROpcode opcode = source ? skd_ir_opcode(source) : SKD_IR_NOP;
	const SKDLength first = skd_vec_length(glsl->indexes);
	if (opcode == SKD_IR_GLOBAL) {
		*chain = skd_agg(SKDGLSLAccessChain){ SKD_GLSL_BASE_GLOBAL, skd_ir_index(source, 0), first, 0 };
		return;
	}
	const SKDBool handle = skd_type_is_handle(skd_glsl_type_of(glsl, value));
	// Without a defining instruction, the value is a parameter: a thread reference or a handle.
	if (source && !handle && opcode != SKD_IR_ALLOCA) {
		skd_glsl_trace_chain(glsl, skd_ir_index(source, 0), chain);
		const SKDGLSLIndex index = skd_glsl_index(glsl, source);
		chain->count++;
		skd_vec_push(glsl->base.ctx, glsl->indexes, index);
		return;
	}
	const SKDUint32 kind = handle ? SKD_GLSL_BASE_HANDLE : SKD_GLSL_BASE_LOCAL;
	*chain = skd_agg(SKDGLSLAccessChain){ kind, value, first, 0 };
	skd_glsl_require(glsl, SKD_GEN_EXT_BINDLESS, handle);
	if (handle && glsl->base.options->es) {
		skd_glsl_fail(glsl, "GLSL ES has no bindless textures");
	}
}

static SKDUint32 skd_glsl_base_kind(SKDGLSL* glsl, SKDIRValue value) {
	const SKDLength mark = skd_vec_length(glsl->indexes);
	SKDGLSLAccessChain chain;
	skd_glsl_trace_chain(glsl, value, &chain);
	skd_vec_resize(glsl->base.ctx, glsl->indexes, mark);
	return chain.base_kind;
}

static void skd_glsl_operand(SKDGLSL* glsl, SKDStream* stream, const SKDIRInst* inst,
                             SKDLength index)
{
	const SKDType* const type = skd_glsl_operand_type(glsl, inst, index);
	const SKDIROperand operand = skd_ir_operand(inst, index);
	if (!operand.literal && skd_type_is_handle(type)
	 && skd_glsl_base_kind(glsl, operand.word) == SKD_GLSL_BASE_GLOBAL)
	{
		skd_glsl_fail(glsl, "'{}' is bound to the entry point and has no handle to store", type);
	}
	skd_glsl_value(glsl, stream, type, operand);
}

static void skd_glsl_operand_end(SKDGLSL* glsl, SKDStream* stream, const SKDIRInst* inst,
                                 SKDLength index)
{
	skd_glsl_operand(glsl, stream, inst, index);
	skd_stream_print(stream, SKD_STRING(";\n"));
}

static void skd_glsl_constant(SKDGLSL* glsl, SKDStream* stream, const SKDType* type,
                              const SKDUint64* data, SKDLength* offset)
{
	SKDLength count = 0;
	const SKDType* elem = skd_glsl_elem(type, &count);
	const SKDScalarType component = skd_type_scalar_of(type);
	const SKDType* const scalar = skd_type_scalar(component.kind, component.bits);
	const SKDBool vector = type->kind == SKD_TYPE_KIND_VECTOR;
	if (vector || type->kind == SKD_TYPE_KIND_MATRIX) {
		count = vector ? skd_type_lanes(type) : (SKDLength)skd_type_cols(type) * skd_type_rows(type);
		elem = scalar;
	} else if (!elem && type->kind != SKD_TYPE_KIND_STRUCT) {
		skd_glsl_literal(glsl, stream, type, data[(*offset)++]);
		return;
	}
	skd_glsl_type(glsl, stream, type);
	skd_stream_print_char(stream, '(');
	for (SKDLength i = 0; i < count; i++) {
		const SKDType* const at = elem ? elem : skd_type_member(type, i);
		skd_glsl_separate(stream, i);
		skd_glsl_constant(glsl, stream, at, data, offset);
	}
	skd_stream_print_char(stream, ')');
}

static void skd_glsl_base(SKDGLSL* glsl, SKDStream* stream, const SKDGLSLAccessChain* chain,
                          const SKDType** type)
{
	if (chain->base_kind == SKD_GLSL_BASE_LOCAL) {
		skd_fmt(stream, "r{}", chain->base);
		*type = skd_type_nonref(skd_glsl_type_of(glsl, chain->base));
		return;
	}
	const SKDIRGlobal* const global = skd_slice_load(glsl->base.module->globals, chain->base);
	*type = global->symbol.type;
	if (global->storage != SKD_IR_STORAGE_BOUND) {
		skd_stream_print(stream, *skd_glsl_lookup(glsl, global, global->symbol.name));
	} else {
		const SKDIRBind kind = (SKDIRBind)global->binding.kind;
		const SKDString data = skd_ir_bind_is_buffer(kind) ? SKD_STRING(".data") : SKD_STRING("");
		skd_fmt(stream, "{}_{}{}", skd_ir_bind_row(kind)->name, global->binding.number, data);
	}
}

static void skd_glsl_member(const SKDGLSL* glsl, SKDStream* stream, const SKDType* type,
                            SKDGLSLIndex index)
{
	if (type->kind == SKD_TYPE_KIND_STRUCT) {
		skd_stream_print_char(stream, '.');
		skd_glsl_field(glsl, stream, type, index.value);
	} else if (type->kind == SKD_TYPE_KIND_VECTOR && index.kind == SKD_GLSL_INDEX_LITERAL) {
		skd_fmt(stream, ".{}", skd_glsl_lane(index.value));
	} else if (index.kind == SKD_GLSL_INDEX_LITERAL) {
		skd_fmt(stream, "[{}]", index.value);
	} else {
		const SKDBool range = index.kind == SKD_GLSL_INDEX_OUT_OF_RANGE;
		skd_fmt(stream, "[r{}{}]", index.value, range ? SKD_STRING("_i") : SKD_STRING(""));
	}
}

static void skd_glsl_reference(SKDGLSL* glsl, SKDStream* stream, SKDIRValue value) {
	const SKDLength mark = skd_vec_length(glsl->indexes);
	const SKDType* type = SKD_NULLPTR;
	SKDGLSLAccessChain chain;
	skd_glsl_trace_chain(glsl, value, &chain);
	skd_glsl_base(glsl, stream, &chain, &type);
	for (SKDLength n = chain.count, i = 0; i < n; i++) {
		const SKDGLSLIndex index = glsl->indexes[chain.first + i];
		skd_glsl_member(glsl, stream, type, index);
		type = skd_type_member(type, index.value);
	}
	skd_vec_resize(glsl->base.ctx, glsl->indexes, mark);
}

static void skd_glsl_operands(SKDGLSL* glsl, SKDStream* stream, const SKDIRInst* inst) {
	const SKDLength first = skd_ir_names_type(skd_ir_opcode(inst));
	for (SKDLength n = skd_slice_length(skd_ir_operands(inst)), i = first; i < n; i++) {
		skd_glsl_separate(stream, i - first);
		skd_glsl_operand(glsl, stream, inst, i);
	}
}

#define skd_glsl_declare(glsl, stream, frame, value) \
	skd_glsl_declare_((glsl), (stream), (frame), SKD_STRING(""), \
		skd_ir_value_type((frame)->function, (value)), (value), SKD_STRING(";\n"))

#define skd_glsl_initialize(glsl, stream, frame, value) \
	skd_glsl_declare_((glsl), (stream), (frame), SKD_STRING(""), \
		skd_ir_value_type((frame)->function, (value)), (value), SKD_STRING(" = "))

static void skd_glsl_declare_(SKDGLSL* glsl, SKDStream* stream, const SKDGLSLFrame* frame,
                              SKDString qualifier, const SKDType* type, SKDIRValue value,
                              SKDString end)
{
	skd_stream_print_repeat(stream, '\t', frame->depth);
	skd_stream_print(stream, qualifier);
	skd_glsl_type(glsl, stream, type);
	skd_fmt(stream, " r{}{}", value, end);
}

static void skd_glsl_construct(SKDGLSL* glsl, SKDStream* stream, const SKDType* to,
                               const SKDType* type, SKDIROperand operand)
{
	skd_glsl_type(glsl, stream, to);
	skd_stream_print_char(stream, '(');
	skd_glsl_value(glsl, stream, type, operand);
	skd_stream_print_char(stream, ')');
}

static void skd_glsl_splat(SKDGLSL* glsl, SKDStream* stream, const SKDIRInst* inst, SKDLength index,
                           const SKDType* like)
{
	const SKDType* const type = skd_glsl_operand_type(glsl, inst, index);
	if (like->kind == SKD_TYPE_KIND_VECTOR && type->kind != SKD_TYPE_KIND_VECTOR) {
		skd_glsl_construct(glsl, stream, like, type, skd_ir_operand(inst, index));
	} else {
		skd_glsl_operand(glsl, stream, inst, index);
	}
}

static void skd_glsl_infix(SKDGLSL* glsl, SKDStream* stream, const SKDIRInst* inst,
                           SKDString symbol)
{
	const SKDLength first = skd_ir_names_type(skd_ir_opcode(inst));
	skd_glsl_operand(glsl, stream, inst, first);
	skd_fmt(stream, " {} ", symbol);
	skd_glsl_operand(glsl, stream, inst, first + 1);
}

#define skd_glsl_print_call(glsl, stream, inst, name) \
	skd_glsl_print_call_((glsl), (stream), (inst), SKD_STRING(name))

static void skd_glsl_print_call_(SKDGLSL* glsl, SKDStream* stream, const SKDIRInst* inst,
                                 SKDString name)
{
	skd_fmt(stream, "{}(", name);
	skd_glsl_operands(glsl, stream, inst);
	skd_stream_print_char(stream, ')');
}

// ieq a, b -> a == b, or equal(a, b) on vectors, and land a, b -> a && b, or
// bvecN(uvecN(a) & uvecN(b)) on vectors
static void skd_glsl_operator(SKDGLSL* glsl, SKDStream* stream, const SKDIRInst* inst,
                              SKDIROpcode opcode)
{
	const SKDOperator op = SKD_GLSL_OPCODES[opcode].op;
	const SKDString symbol = skd_operator_row(op)->name;
	const SKDString vector = SKD_GLSL_OPCODES[opcode].name;
	const SKDLength first = skd_ir_names_type(opcode);
	const SKDType* const left = skd_glsl_operand_type(glsl, inst, first);
	const SKDBool unary = skd_slice_length(skd_ir_operands(inst)) == first + 1;
	const SKDType* const wide = left->kind == SKD_TYPE_KIND_VECTOR || unary
		? left
		: skd_glsl_operand_type(glsl, inst, first + 1);
	const SKDBool has_function = wide->kind == SKD_TYPE_KIND_VECTOR && skd_string_length(vector) != 0;
	if (unary && !has_function) {
		const SKDBool parens = op == SKD_OPERATOR_SUB && skd_ir_is_literal_at(inst, first);
		skd_stream_print(stream, symbol);
		if (parens) {
			skd_stream_print_char(stream, '(');
		}
		skd_glsl_operand(glsl, stream, inst, first);
		if (parens) {
			skd_stream_print_char(stream, ')');
		}
	} else if (unary) {
		skd_glsl_print_call_(glsl, stream, inst, vector);
	} else if (!has_function && (op == SKD_OPERATOR_LSHIFT || op == SKD_OPERATOR_RSHIFT)) {
		// GLSL shifts a vector by a scalar but not a scalar by a vector.
		skd_glsl_splat(glsl, stream, inst, first, wide);
		skd_fmt(stream, " {} ", symbol);
		skd_glsl_operand(glsl, stream, inst, first + 1);
	} else if (!has_function) {
		skd_glsl_infix(glsl, stream, inst, symbol);
	} else if (op == SKD_OPERATOR_LAND || op == SKD_OPERATOR_LOR) {
		const SKDUint32 lanes = skd_type_lanes(wide);
		skd_fmt(stream, "bvec{}(uvec{}(", lanes, lanes);
		skd_glsl_splat(glsl, stream, inst, first, wide);
		skd_fmt(stream, ") {} uvec{}(", vector, lanes);
		skd_glsl_splat(glsl, stream, inst, first + 1, wide);
		skd_stream_print(stream, SKD_STRING("))"));
	} else {
		skd_fmt(stream, "{}(", vector);
		skd_glsl_splat(glsl, stream, inst, first, wide);
		skd_stream_print(stream, SKD_STRING(", "));
		skd_glsl_splat(glsl, stream, inst, first + 1, wide);
		skd_stream_print_char(stream, ')');
	}
}

static void skd_glsl_cast_word(SKDGLSL* glsl, SKDStream* stream, const SKDIRInst* inst,
                               SKDLength index, SKDScalarKind kind)
{
	const SKDType* const type = skd_glsl_operand_type(glsl, inst, index);
	const SKDIROperand operand = skd_ir_operand(inst, index);
	const SKDScalarType scalar = skd_type_scalar_of(type);
	if (scalar.kind == kind && scalar.bits == 32) {
		skd_glsl_value(glsl, stream, type, operand);
		return;
	}
	const SKDType* const word = skd_type_scalar(kind, 32);
	const SKDTypeCounted vector = {
		{ SKD_TYPE_KIND_VECTOR, 0, 0, 0 }, word, SKD_NULLPTR, skd_type_lanes(type)
	};
	const SKDType* const target = type->kind == SKD_TYPE_KIND_VECTOR ? &vector.base : word;
	skd_glsl_construct(glsl, stream, target, type, operand);
}

static void skd_glsl_cast_operand(SKDGLSL* glsl, SKDStream* stream, const SKDIRInst* inst,
                                  SKDLength index)
{
	skd_glsl_cast_word(glsl, stream, inst, index, SKD_SCALAR_KIND_SINT);
}

static void skd_glsl_image(SKDGLSL* glsl, SKDStream* stream, const SKDIRInst* inst, SKDUint8 access,
                           SKDBool compared)
{
	const SKDIRValue source = skd_ir_index(inst, 0);
	const SKDType* const image = skd_glsl_type_of(glsl, source);
	const SKDLength mark = skd_vec_length(glsl->indexes);
	const SKDBool sampled = !skd_type_is_image(image);
	const SKDType* type = SKD_NULLPTR;
	SKDGLSLAccessChain chain;
	skd_glsl_trace_chain(glsl, source, &chain);
	if (chain.base_kind == SKD_GLSL_BASE_GLOBAL) {
		glsl->uses[chain.base] |= access;
	}
	if (chain.base_kind != SKD_GLSL_BASE_HANDLE) {
		skd_glsl_base(glsl, stream, &chain, &type);
	} else {
		skd_glsl_require(glsl, SKD_GEN_EXT_FORMATTED, (access & 1) != 0 && !sampled);
		skd_glsl_opaque_type(stream, image, sampled, compared);
		const SKDString lanes = skd_type_is_sampled(image) ? SKD_STRING(".xy") : SKD_STRING("");
		skd_fmt(stream, "(r{}{})", chain.base, lanes);
	}
	skd_vec_resize(glsl->base.ctx, glsl->indexes, mark);
}

static void skd_glsl_texel(SKDGLSL* glsl, SKDStream* stream, const SKDIRInst* inst, SKDUint8 access)
{
	skd_glsl_image(glsl, stream, inst, access, false);
	skd_stream_print(stream, SKD_STRING(", "));
	skd_glsl_operand(glsl, stream, inst, 1);
}

static void skd_glsl_query(SKDGLSL* glsl, SKDStream* stream, const SKDIRInst* inst) {
	static const SKDString CALLS[3][2] = {
		{ SKD_STRING_INIT("(textureSize("), SKD_STRING_INIT("(imageSize(") },
		{ SKD_STRING_INIT("(textureQueryLevels("), SKD_STRING_INIT("") },
		{ SKD_STRING_INIT("(textureSamples("), SKD_STRING_INIT("(imageSamples(") }
	};
	const SKDType* const image = skd_glsl_type_of(glsl, skd_ir_index(inst, 0));
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDUint32 row = (opcode == SKD_IR_QUERYLEVELS) + 2u * (opcode == SKD_IR_QUERYSAMPLES);
	const SKDBool storage = skd_type_is_image(image);
	const SKDBool lod = row == 0 && skd_type_is_mipmapped(image);
	if (row != 0 && glsl->base.options->es) {
		const SKDString what = row == 1 ? SKD_STRING("level") : SKD_STRING("sample");
		skd_glsl_fail(glsl, "GLSL ES has no query of the {} count", what);
	}
	skd_glsl_type(glsl, stream, skd_glsl_type_of(glsl, skd_ir_result(inst)));
	skd_stream_print(stream, CALLS[row][storage]);
	skd_glsl_image(glsl, stream, inst, 32, false);
	if (lod && skd_slice_length(skd_ir_operands(inst)) == 2) {
		skd_stream_print(stream, SKD_STRING(", "));
		skd_glsl_cast_operand(glsl, stream, inst, 1);
	} else if (lod) {
		skd_stream_print(stream, SKD_STRING(", 0"));
	}
	skd_stream_print(stream, SKD_STRING("))"));
}

static void skd_glsl_sample(SKDGLSL* glsl, SKDStream* stream, const SKDIRInst* inst) {
	const SKDIROpcode opcode = skd_ir_dense(skd_ir_opcode(inst));
	const SKDIROpcode uncompared = skd_ir_uncompared(opcode);
	const SKDBool sparse = opcode != skd_ir_opcode(inst);
	const SKDBool compared = uncompared != opcode;
	const SKDLength mask = skd_ir_image_mask(skd_ir_opcode(inst));
	const SKDLength count = skd_slice_length(skd_ir_operands(inst));
	const SKDLength bias = skd_ir_image_operand(inst, SKD_IR_IMAGE_BIAS);
	const SKDUint32 bits = skd_ir_index(inst, mask);
	const SKDType* const image = skd_glsl_type_of(glsl, skd_ir_index(inst, 0));
	const SKDBool cube = skd_type_is_cube(image);
	const SKDBool layered = skd_type_is_layered(image);
	const SKDUint32 lanes = skd_type_coordinates(image) + layered;
	const SKDBool clamped = (bits & SKD_IR_IMAGE_CLAMP) != 0;
	const SKDString head = sparse ? SKD_STRING("sparseTexture") : SKD_STRING("texture");
	const SKDString offset = (bits & SKD_IR_IMAGE_OFFSET) ? SKD_STRING("Offset") : SKD_STRING("");
	const SKDString offsets = (bits & SKD_IR_IMAGE_OFFSETS) ? SKD_STRING("Offsets") : SKD_STRING("");
	const SKDString clamp = clamped ? SKD_STRING("Clamp") : SKD_STRING("");
	const SKDString arb = sparse || clamped ? SKD_STRING("ARB") : SKD_STRING("");
	SKDString kind = SKD_STRING("Lod");
	if (uncompared == SKD_IR_SAMPLE) {
		kind = SKD_STRING("");
	} else if (uncompared == SKD_IR_GATHER) {
		kind = SKD_STRING("Gather");
	} else if ((bits & SKD_IR_IMAGE_GRAD) != 0) {
		kind = SKD_STRING("Grad");
	}
	const SKDBool lod = compared && (bits & SKD_IR_IMAGE_LEVEL) != 0 && (cube || layered);
	const SKDBool biased = compared && (bits & SKD_IR_IMAGE_BIAS) != 0 && layered;
	if (((lod || biased) && sparse) || (biased && clamped)
	 || (compared && cube && layered && (bits & SKD_IR_IMAGE_GRAD) != 0))
	{
		skd_glsl_fail(glsl, "GLSL has no '{}{}{}{}{}{}' that compares on a '{}'", head, kind, offset,
			offsets, clamp, arb, image);
	}
	skd_glsl_require(glsl, SKD_GEN_EXT_SHADOW_LOD, lod || biased);
	skd_glsl_require(glsl, SKD_GEN_EXT_CLAMP, clamped);
	skd_fmt(stream, "{}{}{}{}{}{}(", head, kind, offset, offsets, clamp, arb);
	skd_glsl_image(glsl, stream, inst, 1, compared);
	skd_stream_print(stream, SKD_STRING(", "));
	const SKDBool packed = compared && uncompared != SKD_IR_GATHER && lanes < 4;
	if (packed) {
		skd_fmt(stream, "vec{}(", lanes + 1);
	}
	skd_glsl_operand(glsl, stream, inst, 1);
	if (compared) {
		skd_stream_print(stream, SKD_STRING(", "));
		skd_glsl_operand(glsl, stream, inst, 2);
	}
	if (packed) {
		skd_stream_print_char(stream, ')');
	}
	for (SKDLength i = mask + 1; i < count; i++) {
		if (i == bias) {
			continue;
		}
		skd_stream_print(stream, SKD_STRING(", "));
		skd_glsl_operand(glsl, stream, inst, i);
	}
	const SKDLength last = opcode == SKD_IR_GATHER ? 2 : bias;
	if (sparse) {
		skd_fmt(stream, ", r{}", skd_ir_result(inst));
	}
	if (last < count) {
		skd_stream_print(stream, SKD_STRING(", "));
		skd_glsl_operand(glsl, stream, inst, last);
	}
	skd_stream_print_char(stream, ')');
}

static void skd_glsl_sparse(SKDGLSL* glsl, SKDStream* stream, const SKDGLSLFrame* frame,
                            const SKDIRInst* inst)
{
	const SKDIRValue result = skd_ir_result(inst);
	if (glsl->base.options->es) {
		skd_glsl_fail(glsl, "GLSL ES has no sparse textures");
	}
	skd_glsl_declare(glsl, stream, frame, result);
	const SKDString residency = SKD_STRING("_r = ");
	skd_glsl_declare_(glsl, stream, frame, SKD_STRING(""), &SKD_TYPE_I32, result, residency);
	skd_glsl_sample(glsl, stream, inst);
	skd_stream_print(stream, SKD_STRING(";\n"));
	skd_glsl_initialize(glsl, stream, frame, result + 1);
	skd_fmt(stream, "sparseTexelsResidentARB(r{}_r);\n", result);
}

static void skd_glsl_lod(SKDGLSL* glsl, SKDStream* stream, const SKDGLSLFrame* frame,
                         const SKDIRInst* inst)
{
	const SKDIRValue result = skd_ir_result(inst);
	const SKDTypeCounted pair = {
		{ SKD_TYPE_KIND_VECTOR, 0, 0, 0 }, skd_glsl_type_of(glsl, result), SKD_NULLPTR, 2
	};
	if (glsl->base.options->es) {
		skd_glsl_fail(glsl, "GLSL ES has no query of the level of detail");
	}
	skd_glsl_declare_(glsl, stream, frame, SKD_STRING(""), &pair.base, result, SKD_STRING("_l = "));
	skd_stream_print(stream, SKD_STRING("textureQueryLod("));
	skd_glsl_texel(glsl, stream, inst, 1);
	skd_stream_print(stream, SKD_STRING(");\n"));
	for (SKDLength i = 0; i < 2; i++) {
		skd_glsl_initialize(glsl, stream, frame, result + (SKDIRValue)i);
		skd_fmt(stream, "r{}_l.{};\n", result, skd_glsl_lane((SKDUint32)i));
	}
}

// In GLSL the offset and bit count are always int, whatever the base.
static void skd_glsl_bitfield(SKDGLSL* glsl, SKDStream* stream, const SKDIRInst* inst,
                              const SKDType* type)
{
	const SKDIRValues operands = skd_ir_operands(inst);
	skd_fmt(stream, "{}(", SKD_GLSL_OPCODES[skd_ir_opcode(inst)].name);
	for (SKDLength n = skd_slice_length(operands), i = 0; i < n; i++) {
		skd_glsl_separate(stream, i);
		if (i + 2 < n) {
			skd_glsl_splat(glsl, stream, inst, i, type);
		} else {
			skd_glsl_cast_operand(glsl, stream, inst, i);
		}
	}
	skd_stream_print_char(stream, ')');
}

static const SKDString SKD_GLSL_REINTERPRET[2][2][2] = {
	{
		{ SKD_STRING_INIT("floatBitsToInt"), SKD_STRING_INIT("floatBitsToUint") },
		{ SKD_STRING_INIT("intBitsToFloat"), SKD_STRING_INIT("uintBitsToFloat") }
	},
	{
		{ SKD_STRING_INIT("float16BitsToInt16"), SKD_STRING_INIT("float16BitsToUint16") },
		{ SKD_STRING_INIT("int16BitsToFloat16"), SKD_STRING_INIT("uint16BitsToFloat16") }
	}
};

static void skd_glsl_bitcast_handle(SKDGLSL* glsl, SKDStream* stream, const SKDIRInst* inst,
                                    const SKDType* from, const SKDType* to)
{
	if (skd_gen_is_word(from) || skd_gen_is_word(to)) {
		const SKDType* const handle = skd_type_is_handle(from) ? from : to;
		skd_glsl_fail(glsl, "OpenGL has no heap for the slot of '{}' to index", handle);
	} else if (to->kind == SKD_TYPE_KIND_SCALAR) {
		skd_glsl_print_call(glsl, stream, inst, "packUint2x32");
	} else if (from->kind == SKD_TYPE_KIND_SCALAR) {
		skd_glsl_print_call(glsl, stream, inst, "unpackUint2x32");
	} else {
		skd_glsl_operand(glsl, stream, inst, 1);
	}
}

// Functions like floatBitsToInt are only needed when a float is involved. Between int and uint, the
// bits pass through a constructor unchanged.
static void skd_glsl_bitcast(SKDGLSL* glsl, SKDStream* stream, const SKDIRInst* inst) {
	const SKDType* const to = skd_glsl_type_of(glsl, skd_ir_result(inst));
	const SKDType* const from = skd_glsl_operand_type(glsl, inst, 1);
	const SKDScalarType source = skd_type_scalar_of(from);
	const SKDScalarType target = skd_type_scalar_of(to);
	const SKDBool from_float = source.kind == SKD_SCALAR_KIND_FLOAT;
	const SKDBool to_float = target.kind == SKD_SCALAR_KIND_FLOAT;
	SKDString name = SKD_STRING("");
	if (skd_type_is_handle(from) || skd_type_is_handle(to)) {
		skd_glsl_bitcast_handle(glsl, stream, inst, from, to);
		return;
	} else if (source.bits != target.bits
	        || ((from_float || to_float) && source.bits != 32 && source.bits != 16))
	{
		skd_glsl_fail(glsl, "GLSL only reinterprets floats as integers of 16 or 32 bits");
	} else if (source.kind == target.kind) {
		skd_glsl_operand(glsl, stream, inst, 1);
		return;
	} else if (from_float || to_float) {
		const SKDScalarKind kind = from_float ? target.kind : source.kind;
		name = SKD_GLSL_REINTERPRET[source.bits == 16][to_float][kind == SKD_SCALAR_KIND_UINT];
	} else {
		skd_glsl_type(glsl, stream, to);
	}
	skd_glsl_print_call_(glsl, stream, inst, name);
}

static void skd_glsl_subgroup(SKDGLSL* glsl, SKDStream* stream, const SKDIRInst* inst) {
	static const SKDString OPERATIONS[4] = {
		SKD_STRING_INIT(""), SKD_STRING_INIT("Inclusive"), SKD_STRING_INIT("Exclusive"),
		SKD_STRING_INIT("Clustered")
	};
	static const SKDString NAMES[2][3] = {
		{
			SKD_STRING_INIT("subgroupBallotBitCount"), SKD_STRING_INIT("subgroupBallotInclusiveBitCount"),
			SKD_STRING_INIT("subgroupBallotExclusiveBitCount")
		},
		{
			SKD_STRING_INIT("subgroupQuadSwapHorizontal"), SKD_STRING_INIT("subgroupQuadSwapVertical"),
			SKD_STRING_INIT("subgroupQuadSwapDiagonal")
		}
	};
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDLength count = skd_slice_length(skd_ir_operands(inst));
	const SKDLength first = skd_ir_names_type(opcode);
	const SKDBool scan = skd_ir_is_scan(opcode);
	const SKDBool clustered = scan && count == 3;
	const SKDBool constant = opcode == SKD_IR_SIMDBROADCAST || opcode == SKD_IR_QUADBROADCAST;
	const SKDString word = SKD_GLSL_OPCODES[opcode].name;
	const SKDType* const type = count > first
		? skd_glsl_operand_type(glsl, inst, first)
		: skd_glsl_type_of(glsl, skd_ir_result(inst));
	if (clustered && skd_ir_index(inst, 1) != SKD_IR_SCAN_REDUCE) {
		skd_glsl_fail(glsl, "the GLSL target only clusters reductions");
	} else if (constant && !skd_ir_is_literal_at(inst, 1)) {
		skd_glsl_fail(glsl, "'{}' needs a constant lane in GLSL", SKD_IR_OPCODES[opcode].name);
	}
	const SKDLength row = skd_type_scalar_row(skd_type_scalar_of(type));
	skd_glsl_require(glsl, SKD_GLSL_SCALARS[row].subgroup, true);
	skd_glsl_require(glsl, SKD_GEN_EXT_SUBGROUP_CLUSTERED, clustered);
	if (opcode == SKD_IR_SIMDBALLOTCOUNT || opcode == SKD_IR_QUADSWAP) {
		skd_fmt(stream, "{}(", NAMES[opcode == SKD_IR_QUADSWAP][skd_ir_index(inst, 1)]);
	} else if (scan) {
		const SKDUint32 operation = clustered ? 3 : skd_ir_index(inst, 1);
		skd_fmt(stream, "subgroup{}{}(", OPERATIONS[operation], word);
	} else {
		skd_stream_print(stream, SKD_STRING("subgroup"));
		skd_glsl_print_call_(glsl, stream, inst, word);
		return;
	}
	skd_glsl_operand(glsl, stream, inst, 0);
	if (clustered) {
		skd_fmt(stream, ", {}u", skd_ir_index(inst, 2));
	}
	skd_stream_print_char(stream, ')');
}

static void skd_glsl_expression(SKDGLSL* glsl, SKDStream* stream, const SKDIRInst* inst) {
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDIRValues operands = skd_ir_operands(inst);
	const SKDType* const type = skd_glsl_type_of(glsl, skd_ir_result(inst));
	switch (opcode) {
	case SKD_IR_FMUL:
		// In GLSL, * on two matrices is the linear algebra product. FMUL is element by element and is
		// printed as matrixCompMult.
		if (skd_glsl_operand_type(glsl, inst, 0)->kind == SKD_TYPE_KIND_MATRIX
		 && skd_glsl_operand_type(glsl, inst, 1)->kind == SKD_TYPE_KIND_MATRIX)
		{
			skd_glsl_print_call(glsl, stream, inst, "matrixCompMult");
			return;
		}
		break;
	case SKD_IR_ILSB: case SKD_IR_UMSB: case SKD_IR_BCOUNT: case SKD_IR_IDOT: {
		const SKDScalarType scalar = skd_type_scalar_of(type);
		const SKDBool wrap = opcode == SKD_IR_IDOT
			? scalar.bits != 32
			: scalar.kind == SKD_SCALAR_KIND_UINT;
		if (!wrap) {
			break;
		}
		skd_glsl_type(glsl, stream, type);
		skd_stream_print_char(stream, '(');
		skd_glsl_print_call_(glsl, stream, inst, SKD_GLSL_OPCODES[opcode].name);
		skd_stream_print_char(stream, ')');
		return;
	}
	case SKD_IR_LAND: case SKD_IR_LOR: case SKD_IR_LNOT:
		if (skd_type_scalar_of(type).bits == 32) {
			break;
		} else if (opcode != SKD_IR_LNOT) {
			const SKDString symbol = opcode == SKD_IR_LAND ? SKD_STRING("&") : SKD_STRING("|");
			skd_glsl_infix(glsl, stream, inst, symbol);
			return;
		}
		skd_glsl_operand(glsl, stream, inst, 0);
		skd_stream_print(stream, SKD_STRING(" ^ "));
		skd_glsl_type(glsl, stream, type);
		skd_stream_print(stream, SKD_STRING("(1)"));
		return;
	case SKD_IR_DOT4ADDI8: case SKD_IR_DOT4ADDU8: {
		const SKDScalarKind kind = opcode == SKD_IR_DOT4ADDI8
			? SKD_SCALAR_KIND_SINT
			: SKD_SCALAR_KIND_UINT;
		skd_fmt(stream, "{}(", SKD_GLSL_OPCODES[opcode].name);
		skd_glsl_cast_word(glsl, stream, inst, 0, kind);
		skd_stream_print(stream, SKD_STRING(", "));
		skd_glsl_cast_word(glsl, stream, inst, 1, kind);
		skd_stream_print(stream, SKD_STRING(") + "));
		skd_glsl_operand(glsl, stream, inst, 2);
		return;
	}
	// With no float modes to honor, the value is printed unchanged.
	case SKD_IR_FCANONICALIZE: skd_glsl_operand(glsl, stream, inst, 0); return;
	case SKD_IR_BFI: case SKD_IR_IBFE:
	case SKD_IR_UBFE: skd_glsl_bitfield(glsl, stream, inst, type); return;
	case SKD_IR_SELECT:
		if (skd_glsl_operand_type(glsl, inst, 0)->kind != SKD_TYPE_KIND_VECTOR) {
			skd_glsl_operand(glsl, stream, inst, 0);
			skd_stream_print(stream, SKD_STRING(" ? "));
			skd_glsl_operand(glsl, stream, inst, 1);
			skd_stream_print(stream, SKD_STRING(" : "));
			skd_glsl_operand(glsl, stream, inst, 2);
			return;
		}
		skd_stream_print(stream, SKD_STRING("mix("));
		skd_glsl_splat(glsl, stream, inst, 2, type);
		skd_stream_print(stream, SKD_STRING(", "));
		skd_glsl_splat(glsl, stream, inst, 1, type);
		skd_stream_print(stream, SKD_STRING(", "));
		skd_glsl_operand(glsl, stream, inst, 0);
		skd_stream_print_char(stream, ')');
		return;
	case SKD_IR_CONVERT: case SKD_IR_CONSTRUCT:
		skd_glsl_type(glsl, stream, type);
		skd_glsl_print_call(glsl, stream, inst, "");
		return;
	case SKD_IR_BITCAST: skd_glsl_bitcast(glsl, stream, inst); return;
	case SKD_IR_EXTRACT: {
		skd_glsl_operand(glsl, stream, inst, 0);
		const SKDType* const from = skd_glsl_operand_type(glsl, inst, 0);
		skd_glsl_member(glsl, stream, from, skd_glsl_index(glsl, inst));
		return;
	}
	case SKD_IR_SHUFFLE:
		skd_glsl_operand(glsl, stream, inst, 0);
		skd_stream_print_char(stream, '.');
		for (SKDUint32 n = skd_type_lanes(type), i = 0; i < n; i++) {
			skd_stream_print(stream, skd_glsl_lane((skd_ir_index(inst, 1) >> (i * 2)) & 3));
		}
		return;
	case SKD_IR_LOAD: skd_glsl_reference(glsl, stream, skd_ir_index(inst, 0)); return;
	case SKD_IR_INPUT: {
		const SKDUint32 context = skd_ir_index(inst, 0);
		skd_glsl_require(glsl, SKD_GEN_EXT_SUBGROUP, context >= SKD_IR_CONTEXT_LANEID);
		skd_glsl_require(glsl, SKD_GLSL_CONTEXTS[context].extension, true);
		skd_stream_print(stream, SKD_GLSL_CONTEXTS[context].name);
		return;
	}
	case SKD_IR_ISHELPERLANE: skd_stream_print(stream, SKD_STRING("gl_HelperInvocation")); return;
	case SKD_IR_SAMPLE: case SKD_IR_SAMPLELOD: case SKD_IR_GATHER: case SKD_IR_SAMPLECMP:
	case SKD_IR_SAMPLECMPLOD: case SKD_IR_GATHERCMP:
		skd_glsl_sample(glsl, stream, inst);
		return;
	case SKD_IR_QUERYSIZE: case SKD_IR_QUERYLEVELS: case SKD_IR_QUERYSAMPLES:
		skd_glsl_query(glsl, stream, inst);
		return;
	case SKD_IR_IMGLOAD: {
		// st[x, y] -> texelFetch(texture_N, ivec2(x, y), 0)
		const SKDType* const image = skd_glsl_type_of(glsl, skd_ir_index(inst, 0));
		const SKDBool fetch = !skd_type_is_image(image);
		skd_stream_print(stream, fetch ? SKD_STRING("texelFetch(") : SKD_STRING("imageLoad("));
		skd_glsl_texel(glsl, stream, inst, 1);
		if (skd_slice_length(operands) == 3) {
			skd_stream_print(stream, SKD_STRING(", "));
			skd_glsl_cast_operand(glsl, stream, inst, 2);
		} else if (fetch) {
			skd_stream_print(stream, SKD_STRING(", 0"));
		}
		skd_stream_print_char(stream, ')');
		return;
	}
	default: break;
	}
	skd_glsl_require(glsl, SKD_GEN_EXT_GPU_SHADER5, opcode == SKD_IR_FMA);
	if (SKD_IR_OPCODES[opcode].effect == SKD_IR_EFFECT_CONVERGENT) {
		skd_glsl_subgroup(glsl, stream, inst);
	} else if (SKD_GLSL_OPCODES[opcode].op != SKD_OPERATOR_NONE) {
		skd_glsl_operator(glsl, stream, inst, opcode);
	} else if (skd_string_length(SKD_GLSL_OPCODES[opcode].name) == 0) {
		skd_glsl_fail(glsl, "the GLSL target does not have '{}'", SKD_IR_OPCODES[opcode].name);
	} else {
		skd_glsl_print_call_(glsl, stream, inst, SKD_GLSL_OPCODES[opcode].name);
	}
}

#define skd_glsl_line(stream, frame, ...) \
	(skd_stream_print_repeat((stream), '\t', (frame)->depth), skd_fmt((stream), __VA_ARGS__))

static void skd_glsl_return(SKDGLSL* glsl, SKDStream* stream, const SKDGLSLFrame* frame,
                            const SKDIRInst* inst)
{
	const SKDLength count = skd_slice_length(skd_ir_operands(inst));
	if (!frame->main && count == 1) {
		skd_glsl_line(stream, frame, "return ");
		skd_glsl_operand_end(glsl, stream, inst, 0);
		return;
	} else if (!frame->main) {
		for (SKDLength i = 0; i < count; i++) {
			skd_glsl_line(stream, frame, "out_{}_ = ", i);
			skd_glsl_operand_end(glsl, stream, inst, i);
		}
		skd_glsl_line(stream, frame, "return;\n");
		return;
	}
	const SKDIRBindings outputs = frame->function->outputs;
	const SKDType* const result = skd_type_result(frame->function->symbol.type);
	for skd_slice_enumerate(i, outputs) {
		const SKDIRBinding binding = skd_slice_load(outputs, i);
		const SKDBool mask = binding.kind == SKD_IR_BIND_BUILTIN
		                  && binding.number == SKD_IR_BUILTIN_SAMPLEMASK;
		skd_stream_print_repeat(stream, '\t', frame->depth);
		if (binding.kind != SKD_IR_BIND_BUILTIN) {
			skd_fmt(stream, "out_{}{} = ", binding.number,
				SKD_GLSL_INDICES[skd_ir_bind_index(binding)][1]);
		} else {
			const SKDString cast = mask ? SKD_STRING("int(") : SKD_STRING("");
			skd_fmt(stream, "{} = {}", SKD_GLSL_BUILTINS[binding.number].name, cast);
		}
		skd_glsl_operand(glsl, stream, inst, 0);
		skd_stream_print_char(stream, '.');
		skd_glsl_field(glsl, stream, result, i);
		skd_stream_print(stream, mask ? SKD_STRING(");\n") : SKD_STRING(";\n"));
	}
	skd_glsl_line(stream, frame, "return;\n");
}

static void skd_glsl_call(SKDGLSL* glsl, SKDStream* stream, const SKDGLSLFrame* frame,
                          const SKDIRInst* inst)
{
	const SKDIRValues operands = skd_ir_operands(inst);
	const SKDIRValue result = skd_ir_result(inst);
	const SKDUint32 function_id = skd_ir_index(inst, 0);
	const SKDIRFunction* const callee = skd_slice_load(glsl->base.module->functions, function_id);
	const SKDTypes params = skd_type_params(callee->symbol.type);
	const SKDUint32 n_results = skd_ir_result_count(glsl->base.module, frame->function, inst);
	const SKDUint32 n_outs = n_results > 1 ? n_results : 0;
	if (skd_string_length(glsl->fn_names[function_id]) == 0) {
		const SKDIRSymbol* const symbol = &callee->symbol;
		glsl->fn_names[function_id] = skd_glsl_choose_name(glsl, symbol->name, symbol->overload);
		skd_glsl_insert_name(glsl, SKD_NULLPTR, glsl->fn_names[function_id]);
		skd_vec_push(glsl->base.ctx, glsl->worklist, function_id);
	}
	for (SKDUint32 i = 0; i < n_outs; i++) {
		skd_glsl_declare(glsl, stream, frame, result + i);
	}
	if (n_results == 1) {
		skd_glsl_initialize(glsl, stream, frame, result);
	} else {
		skd_stream_print_repeat(stream, '\t', frame->depth);
	}
	skd_fmt(stream, "{}(", glsl->fn_names[function_id]);
	for skd_slice_enumerate(i, params) {
		skd_glsl_separate(stream, i);
		if (skd_slice_load(params, i)->kind != SKD_TYPE_KIND_REF) {
			skd_glsl_operand(glsl, stream, inst, i + 1);
		} else {
			skd_glsl_reference(glsl, stream, skd_slice_load(operands, i + 1));
		}
	}
	for (SKDUint32 i = 0; i < n_outs; i++) {
		skd_glsl_separate(stream, skd_slice_length(params) + i);
		skd_fmt(stream, "r{}", result + i);
	}
	skd_stream_print(stream, SKD_STRING(");\n"));
}

// f, i = modf x -> T i; T f = modf(x, i), and iaddc, isubb, and ffrexp likewise
static void skd_glsl_pair(SKDGLSL* glsl, SKDStream* stream, const SKDGLSLFrame* frame,
                          const SKDIRInst* inst)
{
	const SKDIRValue result = skd_ir_result(inst);
	skd_glsl_declare(glsl, stream, frame, result + 1);
	skd_glsl_initialize(glsl, stream, frame, result);
	skd_fmt(stream, "{}(", SKD_GLSL_OPCODES[skd_ir_opcode(inst)].name);
	skd_glsl_operands(glsl, stream, inst);
	skd_fmt(stream, ", r{});\n", result + 1);
}

// imule a, b -> imulExtended(a, b, high, low), and umule likewise
static void skd_glsl_mul_extended(SKDGLSL* glsl, SKDStream* stream, const SKDGLSLFrame* frame,
                                  const SKDIRInst* inst)
{
	const SKDIRValue result = skd_ir_result(inst);
	skd_glsl_declare(glsl, stream, frame, result);
	skd_glsl_declare(glsl, stream, frame, result + 1);
	skd_stream_print_repeat(stream, '\t', frame->depth);
	// In GLSL the high half comes back through the first out parameter. In the IR it is the second
	// result.
	skd_fmt(stream, "{}(", SKD_GLSL_OPCODES[skd_ir_opcode(inst)].name);
	skd_glsl_operands(glsl, stream, inst);
	skd_fmt(stream, ", r{}, r{});\n", result + 1, result);
}

// Assign each PHI the operand for the edge where that edge leaves.
static void skd_glsl_assign_phis(SKDGLSL* glsl, SKDStream* stream, const SKDGLSLFrame* frame,
                                 const SKDIRInsts* phis, SKDLength edge)
{
	for skd_slice_each(const SKDIRSlot, slot, *phis) {
		const SKDIRInst* const phi = slot->inst;
		const SKDIRValue to = skd_ir_result(phi);
		if (skd_ir_is_literal_at(phi, edge) || to != skd_ir_index(phi, edge)) {
			skd_glsl_line(stream, frame, "r{} = ", to);
			skd_glsl_operand_end(glsl, stream, phi, edge);
		}
	}
}

// Check whether PHIs at the top of a loop need temporaries, because all of them are assigned at
// once at a continue.
static SKDBool skd_glsl_has_clash(SKDGLSL* glsl, SKDIRInsts phis, SKDLength edge) {
	glsl->stamp++;
	for skd_slice_enumerate(i, phis) {
		const SKDIRValue to = skd_ir_result(skd_slice_load(phis, i).inst);
		glsl->stamps[to] = glsl->stamp;
		glsl->places[to] = i;
	}
	for skd_slice_enumerate(i, phis) {
		const SKDIRInst* const phi = skd_slice_load(phis, i).inst;
		const SKDIRValue from = skd_ir_index(phi, edge);
		if (skd_ir_is_literal_at(phi, edge)) {
			continue;
		} else if (glsl->stamps[from] == glsl->stamp && glsl->places[from] != i) {
			return true;
		}
	}
	return false;
}

static void skd_glsl_continue(SKDGLSL* glsl, SKDStream* stream, const SKDGLSLFrame* frame,
                              SKDLength edge)
{
	const SKDIRBlock* const body = skd_ir_block(frame->function, frame->loop, 0);
	const SKDIRInsts phis = { skd_slice_data(body->insts), skd_ir_count_phis(body, 0) };
	if (!skd_glsl_has_clash(glsl, phis, edge)) {
		skd_glsl_assign_phis(glsl, stream, frame, &phis, edge);
		return;
	}
	for skd_slice_each(const SKDIRSlot, slot, phis) {
		const SKDIRInst* const phi = slot->inst;
		skd_stream_print_repeat(stream, '\t', frame->depth);
		skd_glsl_type(glsl, stream, skd_glsl_operand_type(glsl, phi, edge));
		skd_fmt(stream, " r{}_t = ", skd_ir_result(phi));
		skd_glsl_operand_end(glsl, stream, phi, edge);
	}
	for skd_slice_each(const SKDIRSlot, slot, phis) {
		const SKDIRValue phi = skd_ir_result(slot->inst);
		skd_glsl_line(stream, frame, "r{} = r{}_t;\n", phi, phi);
	}
}

static void skd_glsl_if(SKDGLSL* glsl, SKDStream* stream, const SKDGLSLFrame* frame,
                        const SKDIRBlock* block, SKDLength index)
{
	const SKDIRInst* const inst = skd_slice_addr(block->insts, index)->inst;
	const SKDIRBlock* const then = skd_ir_block(frame->function, inst, 0);
	const SKDIRBlock* const otherwise = skd_ir_block(frame->function, inst, 1);
	const SKDIRInsts other = otherwise->insts;
	SKDGLSLFrame inner = *frame;
	inner.depth = frame->depth + 1;
	const SKDLength n_joins = skd_ir_count_phis(block, index + 1);
	inner.joins = skd_agg(SKDIRInsts){ skd_slice_addr(block->insts, index + 1), n_joins };
	for skd_slice_each(const SKDIRSlot, join, inner.joins) {
		skd_glsl_declare(glsl, stream, frame, skd_ir_result(join->inst));
	}
	skd_glsl_line(stream, frame, "if (");
	skd_glsl_operand(glsl, stream, inst, 0);
	skd_stream_print(stream, SKD_STRING(") {\n"));
	inner.arm = 0;
	skd_glsl_block(glsl, stream, &inner, then);
	// Else arms with nothing but an empty yield are left out.
	if (skd_slice_length(other) != 1 || skd_slice_length(inner.joins) != 0
	 || skd_ir_opcode(skd_slice_data(other)->inst) != SKD_IR_YIELD)
	{
		skd_glsl_line(stream, frame, "}} else {{\n");
		inner.arm = 1;
		skd_glsl_block(glsl, stream, &inner, otherwise);
	}
	skd_glsl_line(stream, frame, "}}\n");
}

static void skd_glsl_loop(SKDGLSL* glsl, SKDStream* stream, const SKDGLSLFrame* frame,
                          const SKDIRBlock* block, SKDLength index)
{
	const SKDIRInst* const inst = skd_slice_addr(block->insts, index)->inst;
	const SKDIRBlock* const body = skd_ir_block(frame->function, inst, 0);
	SKDGLSLFrame inner = *frame;
	inner.depth = frame->depth + 1;
	inner.loop = inst;
	const SKDLength n_exits = skd_ir_count_phis(block, index + 1);
	inner.exits = skd_agg(SKDIRInsts){ skd_slice_addr(block->insts, index + 1), n_exits };
	for (SKDLength n = skd_ir_count_phis(body, 0), i = 0; i < n; i++) {
		const SKDIRInst* const head = skd_slice_addr(body->insts, i)->inst;
		skd_glsl_initialize(glsl, stream, frame, skd_ir_result(head));
		skd_glsl_operand_end(glsl, stream, head, 0);
	}
	for skd_slice_each(const SKDIRSlot, exit, inner.exits) {
		skd_glsl_declare(glsl, stream, frame, skd_ir_result(exit->inst));
	}
	skd_glsl_line(stream, frame, "for (;;) {{\n");
	skd_glsl_block(glsl, stream, &inner, body);
	skd_glsl_line(stream, frame, "}}\n");
}

static void skd_glsl_define(SKDGLSL* glsl, SKDStream* stream, const SKDGLSLFrame* frame,
                            const SKDIRBlock* block, const SKDIRInst* inst)
{
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDIRValue result = skd_ir_result(inst);
	const SKDType* const type = skd_glsl_type_of(glsl, result);
	const SKDUint32 fast = skd_ir_is_invariant(&glsl->invariant, result)
		? 0
		: skd_gen_math(glsl->base.options, block->fast);
	if (!result) {
		skd_glsl_fail(glsl, "the GLSL target does not have '{}'", SKD_IR_OPCODES[opcode].name);
	}
	const SKDBool precise = SKD_IR_OPCODES[opcode].kinds == SKD_KINDS_FLOAT
	                     && (fast & SKD_IR_FAST_TRANSFORMS) != SKD_IR_FAST_TRANSFORMS
	                     && skd_type_kinds(type) == 1u << SKD_SCALAR_KIND_FLOAT;
	const SKDBool constant = skd_gen_is_constant(inst, glsl->constants);
	glsl->constants[result] = constant;
	const SKDString qualifier = precise
		? SKD_STRING("precise ")
		: (constant ? SKD_STRING("const ") : SKD_STRING(""));
	skd_glsl_require(glsl, SKD_GEN_EXT_GPU_SHADER5, precise);
	skd_glsl_declare_(glsl, stream, frame, qualifier, type, result, SKD_STRING(" = "));
	skd_glsl_expression(glsl, stream, inst);
	skd_stream_print(stream, SKD_STRING(";\n"));
}

#define skd_glsl_check_scope(glsl, scope) \
	skd_gen_check_scope(&(glsl)->base, (scope), SKD_STATUS_GEN)

static void skd_glsl_fence(SKDGLSL* glsl, SKDStream* stream, const SKDGLSLFrame* frame,
                           SKDUint32 scope, SKDUint32 semantics)
{
	static const SKDString FENCES[3][8] = {
		{
			SKD_STRING_INIT(""), SKD_STRING_INIT("memoryBarrierBuffer"),
			SKD_STRING_INIT("memoryBarrierShared"), SKD_STRING_INIT("memoryBarrier"),
			SKD_STRING_INIT("memoryBarrierImage"), SKD_STRING_INIT("memoryBarrier"),
			SKD_STRING_INIT("memoryBarrier"), SKD_STRING_INIT("memoryBarrier")
		},
		{
			SKD_STRING_INIT(""), SKD_STRING_INIT("groupMemoryBarrier"),
			SKD_STRING_INIT("memoryBarrierShared"), SKD_STRING_INIT("groupMemoryBarrier"),
			SKD_STRING_INIT("groupMemoryBarrier"), SKD_STRING_INIT("groupMemoryBarrier"),
			SKD_STRING_INIT("groupMemoryBarrier"), SKD_STRING_INIT("groupMemoryBarrier")
		},
		{
			SKD_STRING_INIT(""), SKD_STRING_INIT("subgroupMemoryBarrierBuffer"),
			SKD_STRING_INIT("subgroupMemoryBarrierShared"), SKD_STRING_INIT("subgroupMemoryBarrier"),
			SKD_STRING_INIT("subgroupMemoryBarrierImage"), SKD_STRING_INIT("subgroupMemoryBarrier"),
			SKD_STRING_INIT("subgroupMemoryBarrier"), SKD_STRING_INIT("subgroupMemoryBarrier")
		}
	};
	if (glsl->base.entry->stage != SKD_IR_STAGE_COMPUTE) {
		semantics &= ~(SKDUint32)SKD_IR_SEMANTICS_WORKGROUP;
	}
	const SKDUint32 classes = (semantics >> 6 & 1) | (semantics >> 7 & 2) | (semantics >> 9 & 4);
	const SKDString name = FENCES[scope][classes];
	skd_glsl_require(glsl, SKD_GEN_EXT_SUBGROUP, scope == SKD_IR_SCOPE_SIMDGROUP && classes != 0);
	skd_glsl_check_scope(glsl, scope);
	if (skd_string_length(name) != 0) {
		skd_glsl_line(stream, frame, "{}();\n", name);
	}
}

static void skd_glsl_barrier(SKDGLSL* glsl, SKDStream* stream, const SKDGLSLFrame* frame,
                             const SKDIRInst* inst)
{
	const SKDBool control = skd_ir_opcode(inst) == SKD_IR_BARRIER;
	const SKDUint32 execution = skd_ir_index(inst, 0);
	const SKDUint32 scope = skd_ir_index(inst, control);
	const SKDUint32 semantics = skd_ir_index(inst, control + 1u);
	if (!control) {
		skd_glsl_fence(glsl, stream, frame, scope, semantics);
	} else if (execution == SKD_IR_SCOPE_WORKGROUP) {
		skd_glsl_check_scope(glsl, execution);
		skd_glsl_fence(glsl, stream, frame, scope, semantics & ~(SKDUint32)SKD_IR_SEMANTICS_WORKGROUP);
		skd_glsl_line(stream, frame, "barrier();\n");
	} else {
		const SKDUint32 covered = scope == SKD_IR_SCOPE_SIMDGROUP ? SKD_IR_SEMANTICS_MEMORY : 0;
		skd_glsl_require(glsl, SKD_GEN_EXT_SUBGROUP, true);
		skd_glsl_check_scope(glsl, execution);
		skd_glsl_fence(glsl, stream, frame, scope, semantics & ~covered);
		skd_glsl_line(stream, frame, "subgroupBarrier();\n");
	}
}

static void skd_glsl_atomic(SKDGLSL* glsl, SKDStream* stream, const SKDGLSLFrame* frame,
                            const SKDIRInst* inst)
{
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDIRValue result = skd_ir_result(inst);
	const SKDLength count = skd_slice_length(skd_ir_operands(inst));
	const SKDUint32 scope = skd_ir_index(inst, count - 2);
	const SKDUint32 semantics = skd_ir_index(inst, count - 1);
	const SKDUint32 before = semantics & SKD_IR_SEMANTICS_RELEASES ? semantics : 0;
	const SKDUint32 after = semantics & SKD_IR_SEMANTICS_ACQUIRES ? semantics : 0;
	const SKDType* const target = skd_type_nonref(skd_glsl_operand_type(glsl, inst, 0));
	const SKDScalarType scalar = skd_type_scalar_of(target);
	const SKDIRInst* const source = skd_ir_value_def(glsl->base.function, skd_ir_index(inst, 0));
	const SKDBool image = source && skd_ir_opcode(source) == SKD_IR_TEXEL;
	const SKDBool stored = image
	                    && skd_glsl_base_kind(glsl, skd_ir_index(source, 0)) != SKD_GLSL_BASE_GLOBAL;
	const SKDBool real = scalar.kind == SKD_SCALAR_KIND_FLOAT;
	const SKDBool extremes = opcode == SKD_IR_ATOMICFMIN || opcode == SKD_IR_ATOMICFMAX;
	const SKDString word = SKD_GLSL_OPCODES[opcode].name;
	const SKDGenOptions* const options = glsl->base.options;
	SKDString option = SKD_STRING("");
	if (extremes && !options->gl_shader_atomic_float2) {
		option = SKD_STRING("gl_shader_atomic_float2");
	} else if (real && !options->gl_shader_atomic_float) {
		option = SKD_STRING("gl_shader_atomic_float");
	} else if (scalar.bits == 64 && !options->gl_shader_atomic_int64) {
		option = SKD_STRING("gl_shader_atomic_int64");
	}
	const SKDString name = SKD_IR_OPCODES[opcode].name;
	if (scalar.bits < 32 || (opcode == SKD_IR_ATOMICCMPXCHG && real)) {
		skd_glsl_fail(glsl, "the GLSL target does not have '{}' on '{}'", name, target);
	} else if (real && options->es) {
		skd_glsl_fail(glsl, "GLSL ES has no atomics on floats");
	} else if (skd_string_length(option) != 0) {
		skd_glsl_fail(glsl, "'{}' on '{}' needs the option '{}'", name, target, option);
	} else if (stored) {
		skd_glsl_fail(glsl, "the GLSL target cannot take a texel of a stored image yet");
	}
	skd_glsl_fence(glsl, stream, frame, scope, before);
	skd_glsl_require(glsl, SKD_GEN_EXT_ATOMIC_INT64, scalar.bits == 64);
	skd_glsl_require(glsl, SKD_GEN_EXT_ATOMIC_FLOAT_ADD, real);
	skd_glsl_require(glsl, SKD_GEN_EXT_IMAGE_ATOMIC, image);
	if (result) {
		skd_glsl_initialize(glsl, stream, frame, result);
	} else {
		skd_stream_print_repeat(stream, '\t', frame->depth);
	}
	if (!image) {
		skd_fmt(stream, "atomic{}(", word);
		skd_glsl_reference(glsl, stream, skd_ir_index(inst, 0));
	} else {
		skd_fmt(stream, "imageAtomic{}(", word);
		skd_glsl_texel(glsl, stream, source, 3 | 8);
		if (skd_slice_length(skd_ir_operands(source)) == 3) {
			skd_stream_print(stream, SKD_STRING(", "));
			skd_glsl_cast_operand(glsl, stream, source, 2);
		}
	}
	for (SKDLength i = 1; i + 2 < count; i++) {
		skd_stream_print(stream, SKD_STRING(", "));
		skd_glsl_operand(glsl, stream, inst, i);
	}
	skd_stream_print(stream, SKD_STRING(");\n"));
	skd_glsl_fence(glsl, stream, frame, scope, after);
}

static void skd_glsl_statement(SKDGLSL* glsl, SKDStream* stream, const SKDGLSLFrame* frame,
                               const SKDIRBlock* block, SKDLength index)
{
	const SKDIRInst* const inst = skd_slice_addr(block->insts, index)->inst;
	const SKDIRValues operands = skd_ir_operands(inst);
	const SKDIRValue result = skd_ir_result(inst);
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	skd_glsl_require(glsl, SKD_GLSL_OPCODES[opcode].extension, true);
	if (skd_glsl_out_of_range(glsl, inst)) {
		skd_glsl_line(stream, frame, "int r{}_i = ", result);
		skd_glsl_cast_operand(glsl, stream, inst, skd_slice_length(operands) - 1);
		skd_stream_print(stream, SKD_STRING(";\n"));
	}
	switch (opcode) {
	// References are printed at every use. Nothing is written where one is made.
	case SKD_IR_NOP: case SKD_IR_GLOBAL: case SKD_IR_ACCESS: case SKD_IR_TEXEL:
	case SKD_IR_PHI: break;
	case SKD_IR_LAYER: {
		const SKDType* const type = skd_glsl_operand_type(glsl, inst, 0);
		skd_glsl_fail(glsl, "the GLSL target cannot use a single layer of '{}' here yet", type);
		break;
	}
	// Undefined values are declared but never assigned.
	case SKD_IR_UNDEF: case SKD_IR_ALLOCA:
		skd_glsl_declare(glsl, stream, frame, result);
		break;
	case SKD_IR_STORE:
		skd_stream_print_repeat(stream, '\t', frame->depth);
		skd_glsl_reference(glsl, stream, skd_ir_index(inst, 0));
		skd_stream_print(stream, SKD_STRING(" = "));
		skd_glsl_operand_end(glsl, stream, inst, 1);
		break;
	case SKD_IR_IMGSTORE:
		skd_glsl_line(stream, frame, "imageStore(");
		skd_glsl_texel(glsl, stream, inst, 2);
		if (skd_slice_length(operands) == 4) {
			skd_stream_print(stream, SKD_STRING(", "));
			skd_glsl_cast_operand(glsl, stream, inst, 3);
		}
		skd_stream_print(stream, SKD_STRING(", "));
		skd_glsl_operand(glsl, stream, inst, 2);
		skd_stream_print(stream, SKD_STRING(");\n"));
		break;
	case SKD_IR_CALL: skd_glsl_call(glsl, stream, frame, inst); break;
	case SKD_IR_IMULE: case SKD_IR_UMULE: skd_glsl_mul_extended(glsl, stream, frame, inst); break;
	case SKD_IR_INSERT:
		skd_glsl_initialize(glsl, stream, frame, result);
		skd_glsl_operand_end(glsl, stream, inst, 0);
		skd_glsl_line(stream, frame, "r{}", result);
		skd_glsl_member(glsl, stream, skd_glsl_type_of(glsl, result), skd_glsl_index(glsl, inst));
		skd_stream_print(stream, SKD_STRING(" = "));
		skd_glsl_operand_end(glsl, stream, inst, 1);
		break;
	case SKD_IR_IF: skd_glsl_if(glsl, stream, frame, block, index); break;
	case SKD_IR_LOOP: skd_glsl_loop(glsl, stream, frame, block, index); break;
	case SKD_IR_YIELD: skd_glsl_assign_phis(glsl, stream, frame, &frame->joins, frame->arm); break;
	case SKD_IR_BR: break;
	case SKD_IR_BREAK:
		skd_glsl_assign_phis(glsl, stream, frame, &frame->exits, skd_ir_index(inst, 0));
		skd_glsl_line(stream, frame, "break;\n");
		break;
	case SKD_IR_CONTINUE:
		skd_glsl_continue(glsl, stream, frame, skd_ir_index(inst, 0) + 1);
		skd_glsl_line(stream, frame, "continue;\n");
		break;
	case SKD_IR_RETURN: skd_glsl_return(glsl, stream, frame, inst); break;
	case SKD_IR_KILL: skd_glsl_line(stream, frame, "discard;\n"); break;
	case SKD_IR_DEMOTE: skd_glsl_line(stream, frame, "demote;\n"); break;
	case SKD_IR_IADDC: case SKD_IR_ISUBB: case SKD_IR_FMODF:
	case SKD_IR_FFREXP: skd_glsl_pair(glsl, stream, frame, inst); break;
	case SKD_IR_QUERYLOD: skd_glsl_lod(glsl, stream, frame, inst); break;
	case SKD_IR_SPARSESAMPLE: case SKD_IR_SPARSESAMPLELOD: case SKD_IR_SPARSEGATHER:
	case SKD_IR_SPARSESAMPLECMP: case SKD_IR_SPARSESAMPLECMPLOD:
	case SKD_IR_SPARSEGATHERCMP: skd_glsl_sparse(glsl, stream, frame, inst); break;
	case SKD_IR_BARRIER: case SKD_IR_FENCE: skd_glsl_barrier(glsl, stream, frame, inst); break;
	default:
		if (skd_ir_is_atomic(opcode)) {
			skd_glsl_atomic(glsl, stream, frame, inst);
		} else {
			skd_glsl_define(glsl, stream, frame, block, inst);
		}
	}
}

static void skd_glsl_block(SKDGLSL* glsl, SKDStream* stream, const SKDGLSLFrame* frame,
                           const SKDIRBlock* block)
{
	for (; block; block = skd_ir_next(frame->function, block)) {
		for skd_slice_enumerate(i, block->insts) {
			skd_glsl_statement(glsl, stream, frame, block, i);
		}
	}
}

static void skd_glsl_signature(SKDGLSL* glsl, SKDStream* stream, SKDUint32 function_id) {
	const SKDIRFunction* const function = skd_slice_load(glsl->base.module->functions, function_id);
	const SKDType* const result = skd_type_result(function->symbol.type);
	const SKDTypes params = skd_type_params(function->symbol.type);
	const SKDIRValues args = function->args;
	const SKDBool tuple = result->kind == SKD_TYPE_KIND_TUPLE;
	// Tuple results are printed as void. Each element is returned through an out_N_ parameter.
	skd_glsl_type(glsl, stream, result);
	skd_fmt(stream, " {}(", glsl->fn_names[function_id]);
	for skd_slice_enumerate(i, params) {
		const SKDType* const param = skd_slice_load(params, i);
		const SKDBool reference = param->kind == SKD_TYPE_KIND_REF;
		skd_glsl_separate(stream, i);
		skd_stream_print(stream, reference ? SKD_STRING("inout ") : SKD_STRING(""));
		skd_glsl_type(glsl, stream, param);
		skd_fmt(stream, " r{}", skd_slice_load(args, i));
	}
	for (SKDLength n = tuple ? skd_type_length(result) : 0, i = 0; i < n; i++) {
		skd_glsl_separate(stream, skd_slice_length(params) + i);
		skd_stream_print(stream, SKD_STRING("out "));
		skd_glsl_type(glsl, stream, skd_type_member(result, i));
		skd_fmt(stream, " out_{}_", i);
	}
	skd_stream_print_char(stream, ')');
}

static void skd_glsl_body(SKDGLSL* glsl, SKDStream* stream, const SKDGLSLFrame* frame) {
	SKDContext* const ctx = glsl->base.ctx;
	SKDArena* const scratch = skd_acquire_scratch(ctx);
	const SKDLength count = skd_slice_length(frame->function->values);
	glsl->base.function = frame->function;
	glsl->stamps = SKD_ALLOC_ARRAY(ctx, &scratch->allocator, SKDUint32, count, true);
	glsl->places = SKD_ALLOC_ARRAY(ctx, &scratch->allocator, SKDLength, count, true);
	glsl->constants = SKD_ALLOC_ARRAY(ctx, &scratch->allocator, SKDBool, count, true);
	glsl->invariant = skd_ir_invariant_values(frame->function, ctx);
	skd_glsl_block(glsl, stream, frame, skd_ir_body(frame->function));
	skd_release_scratch_bitset(ctx, &glsl->invariant);
	skd_release_scratch(ctx, scratch);
}

static SKDGLSLFrame skd_glsl_frame(const SKDIRFunction* function, SKDBool main) {
	const SKDIRInsts none = { SKD_NULLPTR, 0 };
	return skd_agg(SKDGLSLFrame){ function, SKD_NULLPTR, none, none, 0, 1, main };
}

static void skd_glsl_varying(SKDGLSL* glsl, SKDIRBinding binding, const SKDType* type,
                             SKDBool output)
{
	SKDStream* const stream = glsl->globals;
	const SKDString direction = output ? SKD_STRING("out") : SKD_STRING("in");
	const SKDBool located = binding.kind == SKD_IR_BIND_LOCATION;
	const SKDIRInterpolate mode = located
		? (SKDIRInterpolate)binding.interpolate
		: SKD_IR_INTERPOLATE_SMOOTH;
	const SKDIRSampling sampling = located ? (SKDIRSampling)binding.sampling : SKD_IR_SAMPLING_CENTER;
	const SKDUint8 blend = skd_ir_bind_index(binding);
	const SKDString index = SKD_GLSL_INDICES[blend][0];
	const SKDString invariant = skd_ir_bind_invariant(binding)
		? SKD_STRING("invariant ")
		: SKD_STRING("");
	skd_glsl_require(glsl, SKD_GLSL_INTERPOLATIONS[mode].extension, true);
	skd_glsl_require(glsl, SKD_GLSL_SAMPLINGS[sampling].extension, true);
	skd_glsl_require(glsl, SKD_GEN_EXT_DUAL_SOURCE, blend != 0);
	skd_fmt(stream, "layout(location = {}{}) {}{}{}{} ", binding.number, index, invariant,
		SKD_GLSL_INTERPOLATIONS[mode].qualifier, SKD_GLSL_SAMPLINGS[sampling].qualifier, direction);
	skd_glsl_type(glsl, stream, type);
	skd_fmt(stream, " {}_{}{};\n", direction, binding.number, SKD_GLSL_INDICES[blend][1]);
}

static void skd_glsl_main(SKDGLSL* glsl) {
	const SKDIRFunction* const entry = glsl->base.entry;
	const SKDTypes params = skd_type_params(entry->symbol.type);
	const SKDType* const result = skd_type_result(entry->symbol.type);
	const SKDIRValues args = entry->args;
	const SKDIRDepth depth = skd_ir_depth(entry);
	SKDStream* const stream = glsl->bodies;
	SKDStream* const globals = glsl->globals;
	const SKDGLSLFrame frame = skd_glsl_frame(entry, true);
	for skd_slice_enumerate(i, entry->inputs) {
		const SKDIRBinding binding = skd_slice_load(entry->inputs, i);
		if (binding.kind == SKD_IR_BIND_ATTRIBUTE || binding.kind == SKD_IR_BIND_LOCATION) {
			skd_glsl_varying(glsl, binding, skd_slice_load(params, i), false);
		}
	}
	for skd_slice_enumerate(i, entry->outputs) {
		const SKDIRBinding binding = skd_slice_load(entry->outputs, i);
		const SKDType* const field = skd_type_member(result, i);
		if (binding.kind != SKD_IR_BIND_BUILTIN) {
			skd_glsl_varying(glsl, binding, field, true);
			continue;
		}
		skd_glsl_require(glsl, SKD_GLSL_BUILTINS[binding.number].extension, true);
		const SKDString name = SKD_GLSL_BUILTINS[binding.number].name;
		if (field->kind == SKD_TYPE_KIND_ARRAY) {
			const SKDString qual = skd_ir_bind_invariant(binding)
				? SKD_STRING("invariant out ")
				: SKD_STRING("out ");
			skd_stream_print(globals, qual);
			skd_glsl_type(glsl, globals, skd_type_elem(field));
			skd_fmt(globals, " {}[{}];\n", name, skd_type_length(field));
		} else if (skd_ir_bind_invariant(binding)) {
			skd_fmt(globals, "invariant {};\n", name);
		} else if (binding.number == SKD_IR_BUILTIN_DEPTH && depth != SKD_IR_DEPTH_ANY) {
			skd_glsl_require(glsl, SKD_GEN_EXT_CONSERVATIVE_DEPTH, true);
			skd_fmt(globals, "layout({}) out float gl_FragDepth;\n", SKD_GLSL_DEPTHS[depth]);
		}
	}
	if (entry->stage == SKD_IR_STAGE_COMPUTE) {
		skd_fmt(globals, "layout(local_size_x = {}, local_size_y = {}, local_size_z = {}) in;\n",
			entry->workgroup[0], entry->workgroup[1], entry->workgroup[2]);
	}
	if (entry->modes & SKD_IR_MODE_EARLY_DEPTH) {
		skd_fmt(globals, "layout(early_fragment_tests) in;\n");
	}
	skd_stream_print(stream, SKD_STRING("\nvoid main() {\n"));
	for skd_slice_enumerate(i, args) {
		const SKDIRBinding binding = skd_slice_load(entry->inputs, i);
		skd_glsl_initialize(glsl, stream, &frame, skd_slice_load(args, i));
		skd_fmt(stream, "in_{};\n", binding.number);
	}
	skd_glsl_body(glsl, stream, &frame);
	skd_stream_print(stream, SKD_STRING("}\n"));
}

// layout(binding = 1) uniform writeonly image2D image_1;
//
// Images that are only written need no format, and images atomics use take the format of their
// texels. Reading any other requires GL_EXT_shader_image_load_formatted. Unused images are not
// declared.
static void skd_glsl_images(SKDGLSL* glsl) {
	const SKDIRModule* const module = glsl->base.module;
	const SKDBool es = glsl->base.options->es;
	skd_gen_check_gl_texels(&glsl->base, glsl->samples, SKD_STATUS_GEN);
	SKDStream* const globals = glsl->globals;
	for skd_slice_enumerate(i, module->globals) {
		if ((glsl->uses[i] & (3 | 32)) == 0) {
			continue;
		}
		const SKDIRGlobal* const global = skd_slice_load(module->globals, i);
		const SKDIRBinding binding = global->binding;
		const SKDUint32 number = binding.number;
		const SKDUint8 access = glsl->uses[i] & 3;
		const SKDBool sampled = binding.kind == SKD_IR_BIND_TEXTURE;
		const SKDBool shadow = (glsl->samples[i] & SKD_IR_SAMPLE_COMPARED) != 0;
		const SKDBool atomic = (glsl->uses[i] & 8) != 0;
		const SKDIRFormat chosen = skd_ir_bind_format(binding);
		const SKDScalarKind texel = skd_type_texel(global->symbol.type).kind;
		const SKDUint8 api = es ? SKD_IR_FORMAT_ES : SKD_IR_FORMAT_GLSL;
		const SKDString api_name = es ? SKD_STRING("GLSL ES") : SKD_STRING("GLSL");
		skd_gen_check_format(&glsl->base, chosen, api, api_name, !sampled && atomic, SKD_STATUS_GEN);
		const SKDIRFormat format = chosen != SKD_IR_FORMAT_NONE
			? chosen
			: (atomic ? skd_ir_format_atomic(texel) : SKD_IR_FORMAT_NONE);
		const SKDBool unformatted = !sampled && format == SKD_IR_FORMAT_NONE && (access & 1) != 0;
		const SKDTypeImage* const image = skd_type_as_image(global->symbol.type);
		if (es) {
			if (image->dimensions == 1) {
				skd_glsl_fail(glsl, "GLSL ES has no 1D images or textures");
			} else if (skd_type_is_layered(image) && skd_type_is_cube(image)) {
				skd_glsl_fail(glsl, "GLSL ES 3.10 has no layered cubes");
			} else if (skd_type_is_multisampled(image) && !sampled) {
				skd_glsl_fail(glsl, "GLSL ES has no multisampled images");
			} else if (skd_type_is_multisampled(image) && skd_type_is_layered(image)) {
				skd_glsl_fail(glsl, "GLSL ES 3.10 has no layered multisampled textures");
			} else if (unformatted) {
				skd_glsl_fail(glsl, "GLSL ES cannot read an image that has no format");
			} else if (!sampled && access == 3 && !skd_ir_format_is_atomic(format)) {
				skd_glsl_fail(glsl, "GLSL ES cannot read and write an image of format '{}'",
					skd_ir_format_row(format)->name);
			}
		}
		skd_glsl_require(glsl, SKD_GEN_EXT_FORMATTED, unformatted);
		const SKDString qualifier = sampled || access == 3
			? SKD_STRING("")
			: (access == 1 ? SKD_STRING("readonly ") : SKD_STRING("writeonly "));
		const SKDString highp = es ? SKD_STRING("highp ") : SKD_STRING("");
		const SKDString comma = format != SKD_IR_FORMAT_NONE ? SKD_STRING(", ") : SKD_STRING("");
		const SKDString name = skd_ir_format_row(format)->name;
		skd_fmt(globals, "layout(binding = {}{}{}) uniform {}{}", number, comma, name, qualifier,
			highp);
		skd_glsl_opaque_type(globals, global->symbol.type, sampled, shadow);
		skd_fmt(globals, " {}_{};\n", skd_ir_bind_row((SKDIRBind)binding.kind)->name, number);
	}
}

static void skd_glsl_name_function(void* udata, const SKDIRFunction* fn) {
	SKDGLSL* const glsl = (SKDGLSL*)udata;
	skd_glsl_name_type(glsl, fn->symbol.type);
}

static void skd_glsl_declare_buffer(SKDGLSL* glsl, const SKDIRGlobal* global) {
	SKDStream* const globals = glsl->globals;
	const SKDType* const type = global->symbol.type;
	const SKDUint32 number = global->binding.number;
	const SKDIRBind bind = (SKDIRBind)global->binding.kind;
	const SKDLayoutRule rule = skd_gen_check_gl_buffer(&glsl->base, bind, type);
	const SKDString layout = skd_gen_layout_name(rule);
	const SKDString block = skd_ir_bind_row(bind)->name;
	SKDString kind = SKD_STRING("uniform");
	SKDString title = SKD_STRING("Constant");
	if (bind == SKD_IR_BIND_STORAGE) {
		kind = SKD_STRING("buffer");
		title = SKD_STRING("Storage");
	}
	const SKDUint64 slot = skd_ir_bind_register(glsl->counts, global->binding);
	skd_fmt(globals, "layout({}, binding = {}) {} {}_{} {{\n\t", layout, slot, kind, title, number);
	if (skd_type_is_unsized(type)) {
		skd_glsl_type(glsl, globals, skd_type_elem(type));
		skd_fmt(globals, " data[];\n}} {}_{};\n", block, number);
	} else {
		skd_glsl_type(glsl, globals, type);
		skd_fmt(globals, " data;\n}} {}_{};\n", block, number);
	}
}

static void skd_glsl_declare_immediates(SKDGLSL* glsl) {
	SKDContext* const ctx = glsl->base.ctx;
	SKDStream* const globals = glsl->globals;
	SKDVec(SKDIRImmediate) members = skd_acquire_scratch_vec(ctx, SKDIRImmediate, 8);
	glsl->immediates = true;
	if (glsl->base.options->es) {
		skd_glsl_fail(glsl, "GLSL ES has no offsets in uniform blocks for immediates");
	}
	skd_ir_immediates(glsl->base.module, ctx, &members);
	skd_stream_print(globals, SKD_STRING("layout(std140, binding = 0) uniform Immediates {\n"));
	for skd_vec_each(const SKDIRImmediate, member, members) {
		skd_gen_check_gl_buffer(&glsl->base, SKD_IR_BIND_IMMEDIATE, member->type);
		skd_glsl_name_type(glsl, member->type);
		skd_fmt(globals, "\tlayout(offset = {}) ", member->offset);
		skd_glsl_type(glsl, globals, member->type);
		skd_fmt(globals, " immediate_{};\n", member->offset);
	}
	skd_stream_print(globals, SKD_STRING("};\n"));
	skd_release_scratch_vec(ctx, members);
}

static void skd_glsl_name_inst(void* udata, SKDIRInst* inst) {
	SKDGLSL* const glsl = (SKDGLSL*)udata;
	const SKDIRValue result = skd_ir_result(inst);
	const SKDUint32 count = skd_ir_result_count(glsl->base.module, glsl->base.function, inst);
	for (SKDUint32 i = 0; i < count; i++) {
		skd_glsl_name_type(glsl, skd_slice_addr(glsl->base.function->values, result + i)->type);
	}
	if (skd_ir_opcode(inst) != SKD_IR_GLOBAL) {
		return;
	}
	const SKDUint32 global_id = skd_ir_index(inst, 0);
	const SKDIRGlobal* const global = skd_slice_load(glsl->base.module->globals, global_id);
	const SKDIRBinding binding = global->binding;
	const SKDType* const type = global->symbol.type;
	SKDStream* const globals = glsl->globals;
	if (global->storage == SKD_IR_STORAGE_BOUND && binding.kind == SKD_IR_BIND_HEAP) {
		skd_glsl_fail(glsl, "OpenGL has no heap for '{}'", type);
	} else if (global->storage == SKD_IR_STORAGE_BOUND && binding.kind == SKD_IR_BIND_IMMEDIATE) {
		if (!glsl->immediates) {
			skd_glsl_declare_immediates(glsl);
		}
		return;
	} else if (global->storage == SKD_IR_STORAGE_BOUND) {
		if (skd_ir_bind_is_buffer((SKDIRBind)binding.kind) && !(glsl->uses[global_id] & 4)) {
			skd_glsl_declare_buffer(glsl, global);
		}
		glsl->uses[global_id] |= 4;
		return;
	} else if (skd_glsl_lookup(glsl, global, global->symbol.name)) {
		return;
	}
	const SKDString name = skd_glsl_choose_name(glsl, global->symbol.name, global->symbol.overload);
	skd_glsl_insert_name(glsl, global, name);
	if (global->storage == SKD_IR_STORAGE_WORKGROUP) {
		skd_stream_print(globals, SKD_STRING("shared "));
		skd_glsl_type(glsl, globals, type);
		skd_fmt(globals, " {};\n", name);
	} else {
		SKDLength offset = 0;
		skd_stream_print(globals, SKD_STRING("const "));
		skd_glsl_type(glsl, globals, type);
		skd_fmt(globals, " {} = ", name);
		skd_glsl_constant(glsl, globals, type, skd_slice_data(global->data), &offset);
		skd_stream_print(globals, SKD_STRING(";\n"));
	}
}

#define SKD_GLSL_SCRATCH(o, V, H, M, S) \
	S(o, names, 64) H(o, keyed) M(o, prefixes, 64) M(o, words, 512) \
	V(o, indexes, SKDGLSLIndex, 64) V(o, fn_names, SKDString, 16) V(o, worklist, SKDUint32, 16) \
	V(o, uses, SKDUint8, 16) V(o, samples, SKDUint8, 16)

static void skd_glsl_init(SKDGLSL* glsl, SKDStack* stack) {
	SKDStream** const streams[] = { &glsl->types, &glsl->globals, &glsl->prototypes, &glsl->bodies };
	SKDGenerator* const base = &glsl->base;
	SKDContext* const ctx = base->ctx;
	glsl->text = stack->arena;
	skd_acquire_scratch_members(SKD_GLSL_SCRATCH, glsl)
	skd_glsl_add_words(glsl, SKD_GLSL_RESERVED, 1);
	skd_glsl_add_words(glsl, SKD_GLSL_BUILTIN_FUNCTIONS, 2);
	skd_glsl_add_words(glsl, SKD_GLSL_GENERATED, 4);
	const SKDLength n_globals = skd_slice_length(base->module->globals);
	glsl->counts = skd_ir_bind_counts(base->module);
	skd_vec_resize(ctx, glsl->uses, n_globals);
	skd_vec_resize(ctx, glsl->samples, n_globals);
	skd_vec_resize(ctx, glsl->fn_names, skd_slice_length(base->module->functions));
	for (SKDLength n = SKD_COUNTOF(streams), i = 0; i < n; i++) {
		*streams[i] = skd_acquire_scratch_stream(ctx, &glsl->buffers[i]);
	}
	// The struct types and globals of every function called from the entry point are named and
	// declared before any body is written.
	skd_generator_find_entry(base, SKD_STRING("GLSL"), SKD_STATUS_GEN);
	skd_gen_walk(base, glsl->samples, skd_glsl_name_function, skd_glsl_name_inst, glsl);
}

static void skd_glsl_fini(SKDGLSL* glsl) {
	SKDContext* const ctx = glsl->base.ctx;
	for (SKDLength n = SKD_COUNTOF(glsl->buffers), i = n - 1; i < n; i--) {
		skd_release_scratch_stream(ctx, &glsl->buffers[i]);
	}
	skd_release_scratch_members(SKD_GLSL_SCRATCH, glsl)
}

#undef SKD_GLSL_SCRATCH

static void skd_glsl_write(SKDGLSL* glsl, SKDStream* stream) {
	const SKDBool es = glsl->base.options->es;
	if (es) {
		if (glsl->int64) {
			skd_glsl_fail(glsl, "GLSL ES has no 64-bit integers");
		} else if (skd_glsl_has_ext(glsl, SKD_GEN_EXT_CLAMP)) {
			skd_glsl_fail(glsl, "GLSL ES has no clamp on the level of detail");
		} else if (skd_glsl_has_ext(glsl, SKD_GEN_EXT_DRAW)) {
			skd_glsl_fail(glsl, "GLSL ES has no base vertex or base instance");
		} else if (skd_glsl_has_ext(glsl, SKD_GEN_EXT_VIEWPORT_LAYER)) {
			skd_glsl_fail(glsl, "GLSL ES has no layer or viewport written by a vertex shader");
		}
	}
	skd_fmt(stream, "#version {}\n", es ? SKD_STRING("310 es") : SKD_STRING("450"));
	// Everything is written into buffers first because these flags are only settled once every body
	// is written.
	for (SKDUint32 i = 0; i < SKD_GEN_EXT_COUNT; i++) {
		const SKDBool needed = skd_glsl_has_ext(glsl, (SKDGenExtension)i)
		                    && (es || !SKD_GLSL_EXTENSIONS[i].es);
		if (needed && skd_string_length(SKD_GLSL_EXTENSIONS[i].name) != 0) {
			skd_fmt(stream, "#extension {} : require\n", SKD_GLSL_EXTENSIONS[i].name);
		}
	}
	if (es) {
		skd_stream_print(stream, SKD_STRING("precision highp float;\nprecision highp int;\n"));
	}
	skd_stream_print_char(stream, '\n');
	for (SKDLength n = SKD_COUNTOF(glsl->buffers), i = 0; i < n; i++) {
		SKDString text;
		skd_buffer_stream_result(&glsl->buffers[i], &text);
		skd_stream_print(stream, text);
	}
}

static void skd_glsl_functions(SKDGLSL* glsl) {
	SKDStream* const bodies = glsl->bodies;
	SKDStream* const prototypes = glsl->prototypes;
	// Writing a body can add new clones to the list.
	for (SKDLength i = 0; i < skd_vec_length(glsl->worklist); i++) {
		const SKDUint32 function_id = glsl->worklist[i];
		const SKDIRFunction* const fn = skd_slice_load(glsl->base.module->functions, function_id);
		const SKDType* const result = skd_type_result(fn->symbol.type);
		const SKDGLSLFrame frame = skd_glsl_frame(fn, false);
		skd_stream_print_char(bodies, '\n');
		skd_glsl_signature(glsl, prototypes, function_id);
		skd_glsl_signature(glsl, bodies, function_id);
		skd_stream_print(prototypes, SKD_STRING(";\n"));
		skd_stream_print(bodies, SKD_STRING(" {\n"));
		skd_glsl_body(glsl, bodies, &frame);
		const SKDIRSummary* const summary =
			skd_ir_summary(glsl->base.module, fn, glsl->base.ctx);
		if (result->kind != SKD_TYPE_KIND_TUPLE && (summary->flags & SKD_IR_SUMMARY_RETURNS) == 0) {
			skd_glsl_declare_(glsl, bodies, &frame, SKD_STRING(""), result, 0, SKD_STRING(";\n"));
			skd_glsl_line(bodies, &frame, "return r0;\n");
		}
		skd_stream_print(bodies, SKD_STRING("}\n"));
	}
	if (skd_vec_length(glsl->worklist) != 0) {
		skd_stream_print_char(prototypes, '\n');
	}
	skd_glsl_images(glsl);
}

static void skd_glsl_execute(SKDStack* stack, void* udata) {
	SKDGLSL* const glsl = (SKDGLSL*)udata;
	skd_glsl_init(glsl, stack);
	skd_glsl_main(glsl);
	skd_glsl_functions(glsl);
	skd_glsl_write(glsl, glsl->base.stream);
	skd_glsl_fini(glsl);
}

SKDStatus skd_gen_glsl(SKDGenerator base) {
	SKDGLSL glsl;
	return skd_gen_execute(&glsl.base, sizeof glsl, base, skd_glsl_execute);
}
