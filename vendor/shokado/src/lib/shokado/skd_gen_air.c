#include "skd_gen.h"
#include "skd_context.h"
#include "skd_stream.h"
#include "skd_fmt.h"
#include "skd_hash.h"
#include "skd_type.h"
#include "skd_ir.h"
#include "skd_gen_llvmbc.h"

typedef struct SKDAIR         SKDAIR;
typedef struct SKDAIRArg      SKDAIRArg;
typedef struct SKDAIRInfo     SKDAIRInfo;
typedef struct SKDAIRPlatform SKDAIRPlatform;
typedef struct SKDAIRRelease  SKDAIRRelease;
typedef struct SKDAIRSection  SKDAIRSection;
typedef struct SKDAIRHeader   SKDAIRHeader;
typedef struct SKDAIROffsets  SKDAIROffsets;
typedef struct SKDAIRVersions SKDAIRVersions;
typedef struct SKDAIRWrapper  SKDAIRWrapper;

enum SKDAIROp {
#define SKD(name, ...) SKD_AIR_OP_##name,
#include "tab/air_op.inl"
	SKD_AIR_OP_NONE
};
typedef enum SKDAIROp SKDAIROp;

struct SKDAIRArg {
	const SKDType* type;
	SKDIRBinding   binding;
	SKDUint64      slot;
	SKDBool        compared;
	SKDBool        sampler;
};

struct SKDAIRInfo {
	SKDUint64 node;
	SKDUint64 n_locations;
};

struct SKDAIRPlatform {
	SKDString name;
	SKDString os;
	SKDString environment;
	SKDUint16 platform;
	SKDUint8  code;
	SKDUint8  os_versions[4];
};

struct SKDAIRRelease {
	SKDUint8      file;
	SKDUint8      air;
	SKDUint8      metal[2];
	SKDUint8      features;
	SKDLowerFlags missing;
};

struct SKDAIRSection {
	SKDUint64 offset;
	SKDUint64 size;
};

// Header of a metallib
struct SKDAIRHeader {
	SKDUint8      magic[4];  // MTLB
	SKDUint16     platform;  // 0x8001 for macOS and Mac Catalyst, 0x0001 for the others
	SKDUint16     major;     // file version, always 2
	SKDUint16     minor;     // file version of the deployment target
	SKDUint8      type;      // 0 for a library
	SKDUint8      os;        // operating system of the platform
	SKDUint16     os_major;  // release of the operating system
	SKDUint16     os_minor;
	SKDUint64     size;      // of the whole file
	SKDAIRSection functions; // the entries of the function list, without the count before them
	SKDAIRSection public_metadata;
	SKDAIRSection private_metadata;
	SKDAIRSection bitcode;
};

// Data of the OFFT tag: where the function starts in each section, from the start of the section.
struct SKDAIROffsets {
	SKDUint64 public_metadata;
	SKDUint64 private_metadata;
	SKDUint64 bitcode;
};

// Data of the VERS tag.
struct SKDAIRVersions {
	SKDUint16 air_major;
	SKDUint16 air_minor;
	SKDUint16 metal_major;
	SKDUint16 metal_minor;
};

// The wrapper in front of the bitcode of every function.
struct SKDAIRWrapper {
	SKDUint32 magic;   // 0x0b17c0de
	SKDUint32 version; // 0
	SKDUint32 offset;  // of the bitcode from the start of the wrapper
	SKDUint32 size;    // of the bitcode
	SKDUint32 cpu;     // 0xffffffff
};

SKD_STATIC_ASSERT(sizeof(SKDAIRHeader) == 88, SKDAIRHeader);
SKD_STATIC_ASSERT(sizeof(SKDAIROffsets) == 24, SKDAIROffsets);
SKD_STATIC_ASSERT(sizeof(SKDAIRVersions) == 8, SKDAIRVersions);
SKD_STATIC_ASSERT(sizeof(SKDAIRWrapper) == 20, SKDAIRWrapper);

struct SKDAIR {
	SKDGenerator          base;
	SKDLLVMBCGen*         llvm;
	SKDIRBindCounts       counts;
	SKDUint64             immediates;
	SKDVec(SKDAIRArg)     args;
	SKDVec(SKDUint64)     globals;
	SKDVec(SKDUint64)     samplers;
	SKDVec(SKDUint8)      samples;
	SKDVec(SKDAIRInfo)    struct_infos;
	SKDTable              struct_info_ids;
	SKDTable              memory_types;
	SKDUint64             inputs[SKD_IR_CONTEXT_COUNT];
	SKDUint32             result; // packed struct of the outputs, or void
	const SKDAIRPlatform* platform;
	const SKDAIRRelease*  release;
	SKDUint8              os_version;
};

// Number of buffer, vertex attribute, and color target bindings available to an entry point in
// Metal. Bindings numbered at or above these fail.
#define SKD_AIR_BUFFER_LIMIT    31
#define SKD_AIR_ATTRIBUTE_LIMIT 31
#define SKD_AIR_COLOR_LIMIT     8
#define SKD_AIR_TEXTURE_LIMIT   128
#define SKD_AIR_SAMPLER_LIMIT   16

#define skd_air_fail(air, ...) skd_fail((air)->base.ctx, SKD_STATUS_INVALID, __VA_ARGS__)
#define skd_air_add_pair(gen, text, ref) \
	(skd_llvmbc_add_string((gen), text), skd_llvmbc_add((gen), (ref)))

static const SKDUint8 SKD_AIR_SPACES[] = {
#define SKD(name, text, air, dxil) air,
#include "tab/space.inl"
};

enum SKDAIROverload {
	SKD_AIR_ARG,
	SKD_AIR_RES,
	SKD_AIR_LIB,
	SKD_AIR_SIGNED,
	SKD_AIR_SINT,
	SKD_AIR_UINT,
	SKD_AIR_BARE
};

enum SKDAIRFeature {
	SKD_AIR_TEXTURE_ATOMICS = 1u << 0,
	SKD_AIR_SCOPES          = 1u << 1,
	SKD_AIR_CUBE_ATOMICS    = 1u << 2,
	SKD_AIR_OFFSETS         = 1u << 3,
	SKD_AIR_METAL31         = SKD_AIR_TEXTURE_ATOMICS,
	SKD_AIR_METAL32         = SKD_AIR_METAL31 | SKD_AIR_SCOPES,
	SKD_AIR_METAL40         = SKD_AIR_METAL32 | SKD_AIR_CUBE_ATOMICS | SKD_AIR_OFFSETS
};

enum SKDAIRMemory {
	SKD_AIR_MEM_DEVICE      = 1,
	SKD_AIR_MEM_THREADGROUP = 2,
	SKD_AIR_MEM_TEXTURE     = 4
};

enum SKDAIROrder {
	SKD_AIR_RELAXED = 0,
	SKD_AIR_SEQ_CST = 5
};

enum SKDAIRAccess {
	SKD_AIR_SAMPLE     = 0,
	SKD_AIR_READ       = 1,
	SKD_AIR_READ_WRITE = 3
};
typedef enum SKDAIRAccess SKDAIRAccess;

static const SKDString SKD_AIR_ACCESSES[] = {
	SKD_STRING_INIT("sample"), SKD_STRING_INIT("read"), SKD_STRING_INIT("write"),
	SKD_STRING_INIT("read_write")
};

static const SKDUint8 SKD_AIR_THREAD_SCOPES[] = {
#define SKD(name, text, spirv, air) air,
#include "tab/ir_scope.inl"
};

#define SKD_AIR_SIGN(b, s, u, f) \
	{ SKD_STRING_INIT(b), SKD_STRING_INIT(s), SKD_STRING_INIT(u), SKD_STRING_INIT(f) }
static const SKDString SKD_AIR_SIGNS[][4] = {
	SKD_AIR_SIGN("", "", "", ""), SKD_AIR_SIGN("", "", "", ""), SKD_AIR_SIGN("", "", "", ""),
	SKD_AIR_SIGN(".u", ".s", ".u", ""), SKD_AIR_SIGN(".s", ".s", ".s", ".s"),
	SKD_AIR_SIGN(".u", ".u", ".u", ".u"), SKD_AIR_SIGN("", "", "", "")
};
#undef SKD_AIR_SIGN

static const SKDScalarType SKD_AIR_WORD = { SKD_SCALAR_KIND_UINT, 32 };

static const SKDString SKD_AIR_TEXTURE_TYPES[] = {
	SKD_STRING_INIT("1d"), SKD_STRING_INIT("1d_array"), SKD_STRING_INIT("2d"),
	SKD_STRING_INIT("2d_array"), SKD_STRING_INIT("3d"), SKD_STRING_INIT("3d_array"),
	SKD_STRING_INIT("cube"), SKD_STRING_INIT("cube_array"), SKD_STRING_INIT("2d_ms"),
	SKD_STRING_INIT("2d_ms_array")
};

static const SKDUint32 SKD_AIR_PRECISE_MATH = 3;

static const struct {
	SKDString name;
	SKDString fast;
	SKDUint8  attributes;
	SKDUint8  overload;
	SKDUint8  zero_undef;
	SKDUint8  packed;
	SKDUint8  scalars;
} SKD_AIR_OPS[] = {
#define SKD(name, text, fast, access, returns, overload, zero_undef, packed, scalars) \
	{ SKD_STRING_INIT(text), SKD_STRING_INIT(fast), \
	  SKD_LLVMBC_NOUNWIND | SKD_LLVMBC_##access | SKD_LLVMBC_##returns, SKD_AIR_##overload, \
	  zero_undef, packed, scalars },
#include "tab/air_op.inl"
};

static const SKDAIROp SKD_AIR_OP_OF[] = {
#define SKD(name, text, commutes, effect, results, least, most, types, kinds, token, bools, sints, \
            uints, floats, spirv, std450, glsl, llvm, fixed, dxil, air, ...) \
	SKD_AIR_OP_##air,
#include "tab/ir_opcode.inl"
};

static const struct {
	SKDString name;
	SKDString type;
} SKD_AIR_CONTEXTS[] = {
#define SKD(name, text, type, stages, glsl, spirv, opengl, air, msl, ...) \
	{ SKD_STRING_INIT(air), SKD_STRING_INIT(msl) },
#include "tab/ir_context.inl"
}, SKD_AIR_BUILTINS[] = {
#define SKD(name, text, type, length, stages, glsl, spirv, opengl, air, msl, ...) \
	{ SKD_STRING_INIT(air), SKD_STRING_INIT(msl) },
#include "tab/ir_builtin.inl"
};

static const SKDString SKD_AIR_DEPTHS[] = {
#define SKD(name, text, ir, glsl, spirv, air, ...) SKD_STRING_INIT(air),
#include "tab/ir_depth.inl"
};

static const SKDString SKD_AIR_INTERPOLATIONS[] = {
#define SKD(name, text, glsl, spirv, air, ...) SKD_STRING_INIT(air),
#include "tab/ir_interpolate.inl"
};

static const SKDString SKD_AIR_SAMPLINGS[] = {
#define SKD(name, text, glsl, spirv, air, ...) SKD_STRING_INIT(air),
#include "tab/ir_sampling.inl"
};

static const struct {
	SKDString node;
	SKDUint8  library;
} SKD_AIR_ENTRIES[] = {
#define SKD(name, text, air, library, ...) { SKD_STRING_INIT(air), library },
#include "tab/ir_stage.inl"
};

// Metal name and MTLDataType of a one-lane vertex attribute for each scalar. Each extra lane adds
// one to the data type.
static const struct {
	SKDString name;
	SKDUint8  data;
} SKD_AIR_SCALARS[] = {
#define SKD(name, text, kind, bits, ctype, glsl, vec, subgroup, msl, mtl, ...) \
	{ SKD_STRING_INIT(msl), mtl },
#include "tab/scalar.inl"
};

static const struct {
	SKDUint8  behavior;
	SKDString name;
	SKDUint32 value;
} SKD_AIR_MODULE_FLAGS[] = {
	{ 1, SKD_STRING_INIT("wchar_size"), 4 },
	{ 7, SKD_STRING_INIT("frame-pointer"), 2 },
	{ 7, SKD_STRING_INIT("air.max_device_buffers"), SKD_AIR_BUFFER_LIMIT },
	{ 7, SKD_STRING_INIT("air.max_constant_buffers"), SKD_AIR_BUFFER_LIMIT },
	{ 7, SKD_STRING_INIT("air.max_threadgroup_buffers"), 31 },
	{ 7, SKD_STRING_INIT("air.max_textures"), SKD_AIR_TEXTURE_LIMIT },
	{ 7, SKD_STRING_INIT("air.max_read_write_textures"), 8 },
	{ 7, SKD_STRING_INIT("air.max_samplers"), SKD_AIR_SAMPLER_LIMIT }
};

static const SKDString SKD_AIR_COMPILE_OPTIONS[] = {
	SKD_STRING_INIT("air.compile.denorms_disable"),
	SKD_STRING_INIT("air.compile.fast_math_disable"),
	SKD_STRING_INIT("air.compile.framebuffer_fetch_enable")
};

#define SKD_AIR_PLATFORM(name, os, environment, platform, code, ...) \
	{ SKD_STRING_INIT(name), SKD_STRING_INIT(os), SKD_STRING_INIT(environment), platform, code, \
	  { __VA_ARGS__ } },
static const SKDAIRPlatform SKD_AIR_PLATFORMS[] = {
	SKD_AIR_PLATFORM("macos", "macosx", "", 0x8001, 0x81, 13, 14, 15, 26)
	SKD_AIR_PLATFORM("ios", "ios", "", 0x0001, 0x82, 16, 17, 18, 26)
	SKD_AIR_PLATFORM("ios", "ios", "-simulator", 0x0001, 0x87, 16, 17, 18, 26)
	SKD_AIR_PLATFORM("ios", "ios", "-macabi", 0x8001, 0x86, 16, 17, 18, 26)
	SKD_AIR_PLATFORM("tvos", "tvos", "", 0x0001, 0x83, 16, 17, 18, 26)
	SKD_AIR_PLATFORM("tvos", "tvos", "-simulator", 0x0001, 0x88, 16, 17, 18, 26)
	SKD_AIR_PLATFORM("xros", "xros", "", 0x0001, 0x8b, 0, 1, 2, 26)
	SKD_AIR_PLATFORM("xros", "xros", "-simulator", 0x0001, 0x8c, 0, 1, 2, 26)
};
#undef SKD_AIR_PLATFORM

// Releases from macOS 13 and iOS 16, the first with Metal 3.
static const SKDAIRRelease SKD_AIR_RELEASES[] = {
	{ 7, 5, { 3, 0 }, 0, SKD_LOWER_FLAGS(SKD_LOWERS_NEXTAFTER) },
	{ 7, 6, { 3, 1 }, SKD_AIR_METAL31, SKD_LOWER_FLAGS(SKD_LOWERS_SNORMS) },
	{ 8, 7, { 3, 2 }, SKD_AIR_METAL32, SKD_LOWER_FLAGS(SKD_LOWERS_SNORMS) },
	{ 9, 8, { 4, 0 }, SKD_AIR_METAL40, SKD_LOWER_FLAGS(SKD_LOWERS_NONE) }
};

#define SKD_AIR_LAYOUT "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-" \
	"i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-" \
	"v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"

static SKDString skd_air_texture_type(const SKDType* type) {
	const SKDTypeImage* const image = skd_type_as_image(type);
	const SKDUint32 base = skd_type_is_cube(image) ? 3 : image->dimensions - 1;
	return SKD_AIR_TEXTURE_TYPES[(skd_type_is_multisampled(image) ? 4 : base) * 2
	                             + skd_type_is_layered(image)];
}

static SKDAIRAccess skd_air_access(const SKDType* image) {
	return skd_type_is_multisampled(image)
		? SKD_AIR_READ
		: (skd_type_is_image(image) ? SKD_AIR_READ_WRITE : SKD_AIR_SAMPLE);
}

static SKDString skd_air_texture_name(SKDAIR* air, const SKDType* image, SKDBool depth,
                                      SKDUint64 count)
{
	const SKDString access = SKD_AIR_ACCESSES[skd_air_access(image)];
	const SKDString texel = SKD_AIR_SCALARS[skd_type_scalar_row(skd_type_texel(image))].name;
	const SKDString shape = skd_air_texture_type(image);
	const SKDString kind = depth ? SKD_STRING("depth") : SKD_STRING("texture");
	return count
		? skd_llvmbc_format(air->llvm, "array<{}{}<{}, {}>, {}>", kind, shape, texel, access, count)
		: skd_llvmbc_format(air->llvm, "{}{}<{}, {}>", kind, shape, texel, access);
}

static SKDString skd_air_handle_name(SKDAIR* air, const SKDType* handle, SKDUint64 count) {
	if (handle->kind == SKD_TYPE_KIND_IMAGE) {
		return skd_air_texture_name(air, handle, false, count);
	}
	return count ? skd_llvmbc_format(air->llvm, "array<sampler, {}>", count) : SKD_STRING("sampler");
}

static SKDUint32 skd_air_texture_pointer(SKDAIR* air, const SKDType* image, SKDBool depth) {
	const SKDString kind = depth ? SKD_STRING("depth") : SKD_STRING("texture");
	const SKDString shape = skd_air_texture_type(image);
	const SKDString name = skd_llvmbc_format(air->llvm, "struct._{}_{}_t", kind, shape);
	return skd_llvmbc_pointer(air->llvm, skd_llvmbc_opaque(air->llvm, name), 1);
}

static SKDUint32 skd_air_sampler_pointer(SKDAIR* air) {
	const SKDUint32 sampler = skd_llvmbc_opaque(air->llvm, SKD_STRING("struct._sampler_t"));
	return skd_llvmbc_pointer(air->llvm, sampler, 2);
}

static SKDUint32 skd_air_pad(SKDAIR* air, SKDUint32 type, SKDUint64 size, SKDUint64 stride) {
	if (stride == size) {
		return type;
	}
	const SKDUint32 i8 = skd_llvmbc_int(air->llvm, 8);
	const SKDUint32 fields[2] = { type, skd_llvmbc_array(air->llvm, stride - size, i8) };
	return skd_llvmbc_struct(air->llvm, fields, 2, true);
}

static SKDUint32 skd_air_memory(SKDAIR* air, const SKDType* type) {
	SKDLLVMBCGen* const gen = air->llvm;
	SKDContext* const ctx = air->base.ctx;
	type = skd_type_underlying(type);
	if (skd_type_is_sampled(type)) {
		return skd_llvmbc_lower(gen, type);
	} else if (skd_type_is_handle(type)) {
		const SKDUint32 handle = skd_llvmbc_lower(gen, type);
		return skd_llvmbc_struct(gen, &handle, 1, false);
	} else if (skd_type_is_lane(type)) {
		const SKDScalarType scalar = skd_type_scalar_of(type);
		const SKDUint32 word = scalar.kind == SKD_SCALAR_KIND_BOOL
			? skd_llvmbc_int(gen, scalar.bits)
			: skd_llvmbc_scalar(gen, scalar);
		const SKDUint32 lanes = skd_type_lanes(type);
		return lanes == 3 ? skd_llvmbc_array(gen, 3, word) : skd_llvmbc_vector(gen, lanes, word);
	} else if (type->kind != SKD_TYPE_KIND_STRUCT) {
		const SKDType* const elem = skd_type_member(type, 0);
		const SKDUint64 size = elem->size;
		const SKDUint64 stride = skd_layout_stride(type);
		const SKDUint32 lowered = skd_air_pad(air, skd_air_memory(air, elem), size, stride);
		return skd_llvmbc_array(gen, skd_type_length(type), lowered);
	}
	const SKDUint64 key = skd_hash_key(type);
	SKDUint32 found = 0;
	if (skd_table_find_key(&air->memory_types, key, &found)) {
		return found;
	}
	const SKDUint32 i8 = skd_llvmbc_int(gen, 8);
	SKDVec(SKDUint32) fields = skd_acquire_scratch_vec(ctx, SKDUint32, 16);
	SKDUint64 end = 0;
	for skd_slice_each(const SKDTypeField, field, skd_type_fields(type)) {
		if (field->offset != end) {
			skd_vec_push(ctx, fields, skd_llvmbc_array(gen, field->offset - end, i8));
		}
		skd_vec_push(ctx, fields, skd_air_memory(air, field->type));
		end = field->offset + field->type->size;
	}
	if (type->size != end) {
		skd_vec_push(ctx, fields, skd_llvmbc_array(gen, type->size - end, i8));
	}
	found = skd_llvmbc_struct(gen, fields, skd_vec_length(fields), true);
	skd_release_scratch_vec(ctx, fields);
	skd_table_insert(ctx, &air->memory_types, key, found);
	return found;
}

static SKDUint32 skd_air_arg_type(SKDAIR* air, SKDIRBinding binding, const SKDType* type,
                                  SKDBool compared, SKDBool sampler)
{
	const SKDType* const target = skd_type_nonref(type);
	const SKDType* const held = skd_type_is_unsized(target) ? skd_type_elem(target) : target;
	const SKDBool buffer = skd_ir_bind_is_buffer((SKDIRBind)binding.kind);
	if (sampler) {
		return skd_air_sampler_pointer(air);
	} else if (binding.kind == SKD_IR_BIND_IMMEDIATE) {
		return skd_llvmbc_pointer(air->llvm, skd_llvmbc_int(air->llvm, 8),
			SKD_AIR_SPACES[SKD_SPACE_CONSTANT]);
	} else if (skd_ir_bind_row((SKDIRBind)binding.kind)->set == SKD_IR_SET_TEXTURES) {
		return skd_air_texture_pointer(air, target, compared);
	} else if (!buffer || !skd_type_has_handles(target)) {
		return skd_llvmbc_lower(air->llvm, type);
	}
	const SKDUint32 space = SKD_AIR_SPACES[skd_type_ref_space(type)];
	return skd_llvmbc_pointer(air->llvm, skd_air_memory(air, held), space);
}

static SKDUint64 skd_air_arg(SKDAIR* air, SKDIRBinding binding, const SKDType* type,
                             SKDBool compared, SKDBool sampler)
{
	SKDIRSet set;
	SKDUint64 slot;
	if (sampler) {
		set = SKD_IR_SET_SAMPLERS;
		slot = air->counts.samplers + binding.number;
	} else {
		set = skd_ir_bind_row((SKDIRBind)binding.kind)->set;
		slot = skd_ir_bind_slot(air->counts, binding);
	}
	const SKDAIRArg arg = { type, binding, slot, compared, sampler };
	if (set == SKD_IR_SET_TEXTURES && slot >= SKD_AIR_TEXTURE_LIMIT) {
		return skd_air_fail(air, "Metal binds textures in 0..<{}, not {}",
			(SKDUint64)SKD_AIR_TEXTURE_LIMIT, slot);
	} else if (set == SKD_IR_SET_SAMPLERS && slot >= SKD_AIR_SAMPLER_LIMIT) {
		return skd_air_fail(air, "Metal binds samplers in 0..<{}, not {}",
			(SKDUint64)SKD_AIR_SAMPLER_LIMIT, slot);
	} else if (set == SKD_IR_SET_BUFFERS && slot >= SKD_AIR_BUFFER_LIMIT) {
		return skd_air_fail(air, "Metal binds buffers in 0..<{}, not {}",
			(SKDUint64)SKD_AIR_BUFFER_LIMIT, slot);
	} else if (binding.kind == SKD_IR_BIND_ATTRIBUTE && binding.number >= SKD_AIR_ATTRIBUTE_LIMIT) {
		return skd_air_fail(air, "Metal reads vertex attributes in 0..<{}, not {}",
			(SKDUint64)SKD_AIR_ATTRIBUTE_LIMIT, (SKDUint64)binding.number);
	} else if (binding.kind == SKD_IR_BIND_HEAP) {
		return skd_air_fail(air, "Metal has no heap for '{}' yet", skd_type_nonref(type));
	}
	const SKDUint32 lowered = skd_air_arg_type(air, binding, type, compared, sampler);
	skd_vec_push(air->base.ctx, air->args, arg);
	return skd_llvmbc_argument(air->llvm, lowered);
}

static SKDUint64 skd_air_columns(SKDAIR* air, SKDIRBinding binding, const SKDType* type) {
	SKDLLVMBCGen* const gen = air->llvm;
	const SKDType* const column = skd_type_member(type, 0);
	SKDUint64 matrix = skd_llvmbc_constant_undef(gen, skd_llvmbc_lower(gen, type));
	for (SKDUint32 n = skd_type_cols(type), i = 0; i < n; i++) {
		SKDIRBinding part = binding;
		part.number = binding.number + i;
		const SKDUint64 arg = skd_air_arg(air, part, column, false, false);
		matrix = skd_llvmbc_insert_value(gen, matrix, arg, i);
	}
	return matrix;
}

// Make entry point builtin argument the first time the builtin is read.
static SKDUint64 skd_air_lower_argument(void* udata, SKDIRBinding binding, const SKDType* type,
                                        SKDIRValue value)
{
	SKDAIR* const air = (SKDAIR*)udata;
	(void)value;
	if (type->kind == SKD_TYPE_KIND_MATRIX) {
		return skd_air_columns(air, binding, type);
	} else if (binding.kind != SKD_IR_BIND_CONTEXT) {
		return skd_air_arg(air, binding, type, false, false);
	} else if (!air->inputs[binding.number]) {
		air->inputs[binding.number] = skd_air_arg(air, binding, type, false, false);
	}
	return air->inputs[binding.number];
}

// A 'constant uchar*', as Metal binds bytes with setBytes.
static SKDUint64 skd_air_immediates(SKDAIR* air) {
	if (!air->immediates) {
		const SKDIRBinding block = { 0, SKD_IR_BIND_IMMEDIATE, 0, 0, 0 };
		air->immediates = skd_air_arg(air, block, &SKD_TYPE_U8, false, false);
	}
	return air->immediates;
}

static SKDUint64 skd_air_bind(void* udata, SKDUint32 global, const SKDType* type, SKDIRValue value)
{
	SKDAIR* const air = (SKDAIR*)udata;
	SKDLLVMBCGen* const gen = air->llvm;
	const SKDIRBinding binding = skd_slice_load(air->base.module->globals, global)->binding;
	const SKDType* const target = skd_type_nonref(type);
	const SKDBool compared = (air->samples[global] & SKD_IR_SAMPLE_COMPARED) != 0;
	const SKDBool sampled = binding.kind == SKD_IR_BIND_TEXTURE && skd_type_is_sampled(target);
	(void)value;
	if (binding.kind == SKD_IR_BIND_IMAGE) {
		skd_gen_check_format(&air->base, skd_ir_bind_format(binding), SKD_IR_FORMAT_AIR,
			SKD_STRING("Metal"), false, SKD_STATUS_GEN);
	}
	if (binding.kind == SKD_IR_BIND_IMMEDIATE) {
		return skd_air_immediates(air);
	} else if (!air->globals[global]) {
		air->globals[global] = skd_air_arg(air, binding, type, compared, false);
		if (sampled) {
			air->samplers[global] = skd_air_arg(air, binding, type, false, true);
		}
	}
	const SKDUint64 arg = air->globals[global];
	const SKDBool buffer = skd_ir_bind_is_buffer((SKDIRBind)binding.kind);
	SKDUint64 bound = arg;
	if (compared) {
		bound = skd_llvmbc_bitcast(gen, arg, skd_air_texture_pointer(air, target, false));
	} else if (buffer && skd_type_has_handles(target)) {
		bound = skd_llvmbc_bitcast(gen, arg, skd_llvmbc_lower(gen, type));
	}
	if (!sampled) {
		return bound;
	}
	const SKDUint64 pair = skd_llvmbc_constant_undef(gen, skd_llvmbc_lower(gen, target));
	const SKDUint64 half = skd_llvmbc_insert_value(gen, pair, bound, 0);
	return skd_llvmbc_insert_value(gen, half, air->samplers[global], 1);
}

// Pack the outputs of an entry point into a struct, as in Metal.
static SKDUint64 skd_air_lower_return(void* udata, const SKDIRInst* inst) {
	const SKDAIR* const air = (const SKDAIR*)udata;
	SKDLLVMBCGen* const gen = air->llvm;
	const SKDType* const out_type = skd_llvmbc_operand_type(gen, inst, 0);
	const SKDUint64 value = skd_llvmbc_value(gen, inst, 0);
	SKDUint64 outputs = skd_llvmbc_constant_undef(gen, air->result);
	SKDLength at = 0;
	for (SKDLength n = skd_type_length(out_type), i = 0; i < n; i++) {
		const SKDType* const field = skd_type_member(out_type, i);
		const SKDUint64 part = skd_llvmbc_extract_value(gen, skd_llvmbc_lower(gen, field), value, i);
		if (field->kind != SKD_TYPE_KIND_MATRIX) {
			outputs = skd_llvmbc_insert_value(gen, outputs, part, at++);
			continue;
		}
		const SKDUint32 column = skd_llvmbc_lower(gen, skd_type_member(field, 0));
		for (SKDUint32 m = skd_type_cols(field), c = 0; c < m; c++) {
			const SKDUint64 lane = skd_llvmbc_extract_value(gen, column, part, c);
			outputs = skd_llvmbc_insert_value(gen, outputs, lane, at++);
		}
	}
	return skd_llvmbc_ret(gen, outputs);
}

// Row of the scalar of a type in SKD_AIR_SCALARS. Arrays use the row of the element type.
static SKDLength skd_air_scalar_row(const SKDType** type) {
	*type = skd_type_unarray(*type);
	return skd_type_scalar_row(skd_type_scalar_of(skd_type_underlying(*type)));
}

// Name of a type in the Metal shading language, as written in the metadata of an argument. Matrices
// are named by columns and then rows.
static SKDString skd_air_type_name(SKDAIR* air, const SKDType* type) {
	SKDLLVMBCGen* const gen = air->llvm;
	const SKDType* const leaf = skd_type_unarray(type);
	if (leaf->kind == SKD_TYPE_KIND_STRUCT) {
		return skd_type_nominal_name(leaf);
	} else if (skd_type_is_sampled(leaf)) {
		return skd_llvmbc_format(gen, "{}", leaf);
	} else if (skd_type_is_handle(leaf)) {
		return skd_air_handle_name(air, leaf, 0);
	}
	const SKDString name = SKD_AIR_SCALARS[skd_air_scalar_row(&type)].name;
	if (type->kind == SKD_TYPE_KIND_MATRIX) {
		return skd_llvmbc_format(gen, "{}{}x{}", name, skd_type_cols(type), skd_type_rows(type));
	} else if (skd_type_lanes(type) > 1) {
		return skd_llvmbc_format(gen, "{}{}", name, skd_type_lanes(type));
	}
	return name;
}

static SKDString skd_air_binding_name(SKDAIR* air, SKDIRBinding binding) {
	if (binding.kind == SKD_IR_BIND_CONTEXT) {
		return skd_ir_context_row((SKDIRContext)binding.number)->name;
	} else if (binding.kind == SKD_IR_BIND_BUILTIN) {
		return skd_ir_builtin_row((SKDIRBuiltin)binding.number)->name;
	}
	const SKDString kind = skd_ir_bind_row((SKDIRBind)binding.kind)->name;
	const SKDString suffix = skd_ir_bind_index(binding) != 0 ? SKD_STRING("_1") : SKD_STRING("");
	return skd_llvmbc_format(air->llvm, "{}{}{}", kind, binding.number, suffix);
}

// Add the type name and the binding name that end the metadata of every argument and output.
static void skd_air_add_names(SKDAIR* air, SKDUint64 kind, SKDIRBinding binding, SKDBool sampler) {
	SKDLLVMBCGen* const gen = air->llvm;
	const SKDString bound = skd_ir_bind_row((SKDIRBind)binding.kind)->name;
	const SKDString name = sampler
		? skd_llvmbc_format(gen, "{}{}_sampler", bound, binding.number)
		: skd_air_binding_name(air, binding);
	skd_air_add_pair(gen, "air.arg_type_name", kind);
	skd_air_add_pair(gen, "air.arg_name", skd_llvmbc_string_(gen, name));
}

static SKDUint64 skd_air_location(SKDAIR* air, SKDUint32 number) {
	return skd_llvmbc_string_(air->llvm, skd_llvmbc_format(air->llvm, "user(locn{})", number));
}

static void skd_air_add_indirect(SKDAIR* air, SKDUint64 id, SKDUint64 location, SKDUint64 count,
                                 SKDTypeKind kind, const SKDType* leaf, SKDString name,
                                 SKDUint64 type_name)
{
	SKDLLVMBCGen* const gen = air->llvm;
	const SKDLength mark = skd_llvmbc_mark(gen);
	skd_llvmbc_add_int(gen, 32, id);
	if (kind == SKD_TYPE_KIND_SAMPLER) {
		skd_llvmbc_add_string(gen, "air.sampler");
	} else if (kind == SKD_TYPE_KIND_IMAGE) {
		skd_llvmbc_add_string(gen, "air.texture");
	} else {
		skd_llvmbc_add_string(gen, "air.indirect_constant");
	}
	skd_air_add_pair(gen, "air.location_index", skd_llvmbc_int_node(gen, 32, location));
	skd_llvmbc_add_int(gen, 32, count);
	if (kind == SKD_TYPE_KIND_IMAGE) {
		const SKDString access = SKD_AIR_ACCESSES[skd_air_access(leaf)];
		skd_llvmbc_add(gen, skd_llvmbc_string_(gen, skd_llvmbc_format(gen, "air.{}", access)));
	}
	skd_air_add_pair(gen, "air.arg_type_name", type_name);
	skd_air_add_pair(gen, "air.arg_name", skd_llvmbc_string_(gen, name));
	const SKDUint64 node = skd_llvmbc_node_from(gen, mark);
	skd_air_add_pair(gen, "air.indirect_argument", node);
}

static SKDUint64 skd_air_handle_info(SKDAIR* air, const SKDType* handle) {
	SKDLLVMBCGen* const gen = air->llvm;
	const SKDLength mark = skd_llvmbc_mark(gen);
	const SKDBool image = handle->kind == SKD_TYPE_KIND_IMAGE;
	const SKDUint64 sampler = skd_llvmbc_string(gen, "sampler");
	if (image) {
		const SKDUint64 texture = skd_llvmbc_string_(gen, skd_air_texture_name(air, handle, false, 0));
		skd_llvmbc_add_int(gen, 32, 0);
		skd_llvmbc_add_int(gen, 32, 8);
		skd_llvmbc_add_int(gen, 32, 0);
		skd_llvmbc_add(gen, texture);
		skd_llvmbc_add_string(gen, "texture");
		const SKDString name = SKD_STRING("texture");
		skd_air_add_indirect(air, 0, 0, 1, SKD_TYPE_KIND_IMAGE, handle, name, texture);
	}
	if (!image || skd_type_is_sampled(handle)) {
		const SKDUint64 id = image;
		skd_llvmbc_add_int(gen, 32, id * 8);
		skd_llvmbc_add_int(gen, 32, 8);
		skd_llvmbc_add_int(gen, 32, 0);
		skd_llvmbc_add(gen, sampler);
		skd_llvmbc_add(gen, sampler);
		const SKDString name = SKD_STRING("sampler");
		skd_air_add_indirect(air, id, id, 1, SKD_TYPE_KIND_SAMPLER, handle, name, sampler);
	}
	return skd_llvmbc_node_from(gen, mark);
}

static SKDAIRInfo skd_air_struct_info(SKDAIR* air, const SKDType* type, SKDBool indirect) {
	SKDLLVMBCGen* const gen = air->llvm;
	SKDContext* const ctx = air->base.ctx;
	const SKDTypeFields fields = skd_type_fields(type);
	const SKDUint64 key = skd_hash_key(type) + indirect;
	SKDUint32 found = 0;
	if (skd_table_find_key(&air->struct_info_ids, key, &found)) {
		return air->struct_infos[found];
	}
	const SKDLength mark = skd_llvmbc_mark(gen);
	SKDUint64 location = 0;
	for skd_slice_enumerate(i, fields) {
		const SKDTypeField* const member = skd_slice_addr(fields, i);
		const SKDType* const field = member->type;
		const SKDString name = member->name;
		const SKDUint64 offset = member->offset;
		const SKDType* leaf = field;
		SKDUint64 size = field->size;
		SKDUint64 n_elems = 0;
		SKDUint64 count = 1;
		while (skd_type_is_sequence(leaf)) {
			size = skd_layout_stride(leaf);
			n_elems = SKD_MAX(n_elems, 1) * skd_type_length(leaf);
			count *= skd_type_length(leaf);
			leaf = skd_type_elem(leaf);
		}
		const SKDBool sampled = indirect && skd_type_is_sampled(leaf);
		const SKDBool handle = indirect && skd_type_is_handle(leaf) && !sampled;
		SKDUint64 n_locations = sampled ? 2 : 1;
		if (leaf->kind == SKD_TYPE_KIND_STRUCT) {
			const SKDAIRInfo inner = skd_air_struct_info(air, leaf, indirect);
			skd_air_add_pair(gen, "air.struct_type_info", inner.node);
			n_locations = inner.n_locations;
		} else if (sampled) {
			skd_air_add_pair(gen, "air.struct_type_info", skd_air_handle_info(air, leaf));
		}
		const SKDString text = handle && field != leaf
			? skd_air_handle_name(air, leaf, count)
			: skd_air_type_name(air, leaf);
		const SKDUint64 type_name = skd_llvmbc_string_(gen, text);
		skd_llvmbc_add_int(gen, 32, offset);
		if (handle) {
			skd_llvmbc_add_int(gen, 32, field->size);
			skd_llvmbc_add_int(gen, 32, 0);
		} else {
			skd_llvmbc_add_int(gen, 32, size);
			skd_llvmbc_add_int(gen, 32, n_elems);
		}
		skd_llvmbc_add(gen, type_name);
		skd_llvmbc_add(gen, skd_llvmbc_string_(gen, name));
		if (!indirect) {
			continue;
		} else if (leaf->kind == SKD_TYPE_KIND_STRUCT || sampled) {
			skd_air_add_pair(gen, "air.indirect_argument", skd_llvmbc_int_node(gen, 32, location));
		} else {
			const SKDUint64 n_handles = handle ? count : 1;
			skd_air_add_indirect(air, i, location, n_handles, skd_type_kind(leaf), leaf, name, type_name);
		}
		location += count * n_locations;
	}
	const SKDAIRInfo info = { skd_llvmbc_node_from(gen, mark), location };
	skd_table_insert(ctx, &air->struct_info_ids, key, skd_vec_length(air->struct_infos));
	skd_vec_push(ctx, air->struct_infos, info);
	return info;
}

// Make argument metadata as written by the Metal compiler.
static SKDUint64 skd_air_argument(SKDAIR* air, SKDLength index) {
	SKDLLVMBCGen* const gen = air->llvm;
	const SKDAIRArg* const arg = &air->args[index];
	const SKDIRBinding binding = arg->binding;
	const SKDLength mark = skd_llvmbc_mark(gen);
	const SKDType* type = arg->type;
	SKDUint64 kind = 0;
	skd_llvmbc_add_int(gen, 32, index);
	if (binding.kind == SKD_IR_BIND_CONTEXT) {
		kind = skd_llvmbc_string_(gen, SKD_AIR_CONTEXTS[binding.number].type);
		skd_llvmbc_add(gen, skd_llvmbc_string_(gen, SKD_AIR_CONTEXTS[binding.number].name));
		if (binding.number == SKD_IR_CONTEXT_FRAGCOORD) {
			skd_llvmbc_add_string(gen, "air.center");
			skd_llvmbc_add_string(gen, "air.no_perspective");
		}
	} else if (binding.kind == SKD_IR_BIND_ATTRIBUTE) {
		skd_llvmbc_add_string(gen, "air.vertex_input");
		skd_air_add_pair(gen, "air.location_index", skd_llvmbc_int_node(gen, 32, binding.number));
		skd_llvmbc_add_int(gen, 32, 1);
	} else if (binding.kind == SKD_IR_BIND_LOCATION) {
		skd_air_add_pair(gen, "air.fragment_input", skd_air_location(air, binding.number));
		const SKDIRInterpolate mode = (SKDIRInterpolate)binding.interpolate;
		if (skd_ir_is_sampled(mode)) {
			skd_llvmbc_add(gen, skd_llvmbc_string_(gen, SKD_AIR_SAMPLINGS[binding.sampling]));
		}
		skd_llvmbc_add(gen, skd_llvmbc_string_(gen, SKD_AIR_INTERPOLATIONS[mode]));
	} else if (binding.kind == SKD_IR_BIND_SAMPLER || arg->sampler) {
		skd_llvmbc_add_string(gen, "air.sampler");
		skd_air_add_pair(gen, "air.location_index", skd_llvmbc_int_node(gen, 32, arg->slot));
		skd_llvmbc_add_int(gen, 32, 1);
		kind = skd_llvmbc_string(gen, "sampler");
	} else if (skd_ir_bind_row((SKDIRBind)binding.kind)->set == SKD_IR_SET_TEXTURES) {
		const SKDType* const image = skd_type_nonref(arg->type);
		const SKDString access = SKD_AIR_ACCESSES[skd_air_access(image)];
		skd_llvmbc_add_string(gen, "air.texture");
		skd_air_add_pair(gen, "air.location_index", skd_llvmbc_int_node(gen, 32, arg->slot));
		skd_llvmbc_add_int(gen, 32, 1);
		skd_llvmbc_add(gen, skd_llvmbc_string_(gen, skd_llvmbc_format(gen, "air.{}", access)));
		kind = skd_llvmbc_string_(gen, skd_air_texture_name(air, image, arg->compared, 0));
	} else {
		const SKDType* const target = skd_type_nonref(arg->type);
		const SKDBool unsized = skd_type_is_unsized(target);
		const SKDBool bytes = binding.kind == SKD_IR_BIND_IMMEDIATE;
		const SKDBool storage = binding.kind == SKD_IR_BIND_STORAGE;
		const SKDString access = storage ? SKD_STRING("air.read_write") : SKD_STRING("air.read");
		const SKDBool indirect = skd_type_has_handles(target);
		const SKDString buffer = indirect
			? SKD_STRING("air.indirect_buffer")
			: SKD_STRING("air.buffer");
		const SKDUint64 size = unsized ? skd_layout_stride(target) : target->size;
		type = unsized ? skd_type_elem(target) : target;
		const SKDType* const leaf = skd_type_unarray(type);
		skd_llvmbc_add(gen, skd_llvmbc_string_(gen, buffer));
		if (!unsized && !bytes) {
			skd_air_add_pair(gen, "air.buffer_size", skd_llvmbc_int_node(gen, 32, type->size));
		}
		skd_air_add_pair(gen, "air.location_index", skd_llvmbc_int_node(gen, 32, arg->slot));
		skd_llvmbc_add_int(gen, 32, 1);
		skd_llvmbc_add(gen, skd_llvmbc_string_(gen, access));
		skd_air_add_pair(gen, "air.address_space", skd_llvmbc_int_node(gen, 32, storage ? 1 : 2));
		if (leaf->kind == SKD_TYPE_KIND_STRUCT) {
			skd_air_add_pair(gen, "air.struct_type_info", skd_air_struct_info(air, leaf, indirect).node);
		} else if (skd_type_is_handle(leaf)) {
			skd_air_add_pair(gen, "air.struct_type_info", skd_air_handle_info(air, leaf));
		}
		skd_air_add_pair(gen, "air.arg_type_size", skd_llvmbc_int_node(gen, 32, size));
		skd_air_add_pair(gen, "air.arg_type_align_size",
			skd_llvmbc_int_node(gen, 32, skd_type_align(type)));
	}
	if (!kind) {
		kind = skd_llvmbc_string_(gen, skd_air_type_name(air, type));
	}
	skd_air_add_names(air, kind, binding, arg->sampler);
	return skd_llvmbc_node_from(gen, mark);
}

static const SKDType* skd_air_output_type(const SKDAIR* air, SKDLength index) {
	return skd_type_member(skd_type_result(air->base.entry->symbol.type), index);
}

// Make output metadata as written by the Metal compiler.
static SKDUint64 skd_air_output(SKDAIR* air, SKDLength index, SKDUint32 column) {
	SKDLLVMBCGen* const gen = air->llvm;
	const SKDType* const field = skd_air_output_type(air, index);
	SKDIRBinding binding = skd_slice_load(air->base.entry->outputs, index);
	binding.number += column;
	const SKDLength mark = skd_llvmbc_mark(gen);
	const SKDBool builtin = binding.kind == SKD_IR_BIND_BUILTIN;
	if (builtin && skd_string_length(SKD_AIR_BUILTINS[binding.number].name) == 0) {
		skd_air_fail(air, "Metal has no '{}'", skd_ir_builtin_row((SKDIRBuiltin)binding.number)->name);
	} else if (builtin) {
		skd_llvmbc_add(gen, skd_llvmbc_string_(gen, SKD_AIR_BUILTINS[binding.number].name));
		if (binding.number == SKD_IR_BUILTIN_POSITION && skd_ir_bind_invariant(binding)) {
			skd_llvmbc_add_string(gen, "air.invariant");
		}
		if (binding.number == SKD_IR_BUILTIN_DEPTH) {
			const SKDString depth = SKD_AIR_DEPTHS[skd_ir_depth(air->base.entry)];
			skd_llvmbc_add_string(gen, "air.depth_qualifier");
			skd_llvmbc_add(gen, skd_llvmbc_string_(gen, depth));
		}
	} else if (binding.kind == SKD_IR_BIND_LOCATION) {
		skd_air_add_pair(gen, "air.vertex_output", skd_air_location(air, binding.number));
	} else {
		skd_air_add_pair(gen, "air.render_target", skd_llvmbc_int_node(gen, 32, binding.number));
		skd_llvmbc_add_int(gen, 32, skd_ir_bind_index(binding));
	}
	const SKDBool matrix = field->kind == SKD_TYPE_KIND_MATRIX;
	const SKDType* const type = matrix ? skd_type_member(field, 0) : field;
	const SKDString kind = builtin
		? SKD_AIR_BUILTINS[binding.number].type
		: skd_air_type_name(air, type);
	skd_air_add_names(air, skd_llvmbc_string_(gen, kind), binding, false);
	return skd_llvmbc_node_from(gen, mark);
}

static void skd_air_build_metadata(SKDAIR* air) {
	SKDLLVMBCGen* const gen = air->llvm;
	const SKDLength mark = skd_llvmbc_mark(gen);
	SKDUint64 parts[3];
	for (SKDLength n = SKD_COUNTOF(SKD_AIR_MODULE_FLAGS), i = 0; i < n; i++) {
		parts[0] = skd_llvmbc_int_node(gen, 32, SKD_AIR_MODULE_FLAGS[i].behavior);
		parts[1] = skd_llvmbc_string_(gen, SKD_AIR_MODULE_FLAGS[i].name);
		parts[2] = skd_llvmbc_int_node(gen, 32, SKD_AIR_MODULE_FLAGS[i].value);
		skd_llvmbc_add(gen, skd_llvmbc_node(gen, parts, 3));
	}
	skd_llvmbc_named_list(gen, SKD_STRING("llvm.module.flags"), mark);
	skd_llvmbc_add_string(gen, "Shokado");
	skd_llvmbc_named_from(gen, SKD_STRING("llvm.ident"), mark);
	skd_llvmbc_add_int(gen, 32, 2);
	skd_llvmbc_add_int(gen, 32, air->release->air);
	skd_llvmbc_add_int(gen, 32, 0);
	skd_llvmbc_named_from(gen, SKD_STRING("air.version"), mark);
	skd_llvmbc_add_string(gen, "Metal");
	skd_llvmbc_add_int(gen, 32, air->release->metal[0]);
	skd_llvmbc_add_int(gen, 32, air->release->metal[1]);
	skd_llvmbc_add_int(gen, 32, 0);
	skd_llvmbc_named_from(gen, SKD_STRING("air.language_version"), mark);
	for (SKDLength n = SKD_COUNTOF(SKD_AIR_COMPILE_OPTIONS), i = 0; i < n; i++) {
		const SKDUint64 option = skd_llvmbc_string_(gen, SKD_AIR_COMPILE_OPTIONS[i]);
		skd_llvmbc_add(gen, skd_llvmbc_node(gen, &option, 1));
	}
	skd_llvmbc_named_list(gen, SKD_STRING("air.compile_options"), mark);
	parts[0] = skd_llvmbc_entry_node(gen);
	for skd_slice_enumerate(i, air->base.entry->outputs) {
		const SKDType* const field = skd_air_output_type(air, i);
		const SKDUint32 n_columns = field->kind == SKD_TYPE_KIND_MATRIX ? skd_type_cols(field) : 1;
		for (SKDUint32 c = 0; c < n_columns; c++) {
			skd_llvmbc_add(gen, skd_air_output(air, i, c));
		}
	}
	parts[1] = skd_llvmbc_node_from(gen, mark);
	for skd_vec_enumerate(i, air->args) {
		skd_llvmbc_add(gen, skd_air_argument(air, i));
	}
	parts[2] = skd_llvmbc_node_from(gen, mark);
	skd_llvmbc_add(gen, parts[0]);
	skd_llvmbc_add(gen, parts[1]);
	skd_llvmbc_add(gen, parts[2]);
	if (air->base.entry->modes & SKD_IR_MODE_EARLY_DEPTH) {
		skd_llvmbc_add_string(gen, "early_fragment_tests");
	}
	skd_llvmbc_named_from(gen, SKD_AIR_ENTRIES[air->base.entry->stage].node, mark);
}

// Tags are a four-letter name, a u16 length, and the data. Returns where the data starts.
static SKDOffset skd_air_write_tag(SKDStream* stream, const char* name, const void* data,
                                   SKDUint16 size)
{
	skd_stream_write(stream, name, 4);
	skd_stream_write_u16(stream, size);
	const SKDOffset at = skd_stream_tell(stream);
	skd_stream_write(stream, data, size);
	return at;
}

// A tag of data written after it, with the length filled in by skd_air_end_tag.
static SKDOffset skd_air_begin_tag(SKDStream* stream, const char* name) {
	skd_stream_write(stream, name, 4);
	skd_stream_write_u16(stream, 0);
	return skd_stream_tell(stream);
}

static void skd_air_end_tag(SKDStream* stream, SKDOffset at) {
	const SKDUint16 size = (SKDUint16)(skd_stream_tell(stream) - at);
	skd_stream_write_at(stream, at - 2, &size, sizeof size);
}

// Write the attribute names, locations, and data types of a vertex function as public metadata.
// Locations have to have bit 15 set here.
static void skd_air_write_public_metadata(SKDAIR* air) {
	SKDStream* const stream = air->base.stream;
	const SKDOffset size_at = skd_stream_tell(stream);
	SKDUint16 n_attributes = 0;
	skd_stream_write_u32(stream, 0); // size of the entry, not counting itself, patched
	for skd_vec_each(const SKDAIRArg, arg, air->args) {
		n_attributes += arg->binding.kind == SKD_IR_BIND_ATTRIBUTE;
	}
	if (n_attributes != 0) {
		const SKDOffset names = skd_air_begin_tag(stream, "VATT"); // vertex attributes
		skd_stream_write_u16(stream, n_attributes);
		for skd_vec_each(const SKDAIRArg, arg, air->args) {
			if (arg->binding.kind != SKD_IR_BIND_ATTRIBUTE) {
				continue;
			}
			const SKDString name = skd_air_binding_name(air, arg->binding);
			skd_stream_write(stream, skd_slice_data(name), skd_string_length(name)); // name
			skd_stream_write_u8(stream, 0);
			skd_stream_write_u16(stream, arg->binding.number | 0x8000); // attribute index
		}
		skd_air_end_tag(stream, names);
		const SKDOffset types = skd_air_begin_tag(stream, "VATY"); // their MTLDataTypes
		skd_stream_write_u16(stream, n_attributes);
		for skd_vec_each(const SKDAIRArg, arg, air->args) {
			if (arg->binding.kind != SKD_IR_BIND_ATTRIBUTE) {
				continue;
			}
			const SKDType* type = arg->type;
			const SKDUint8 data = SKD_AIR_SCALARS[skd_air_scalar_row(&type)].data;
			skd_stream_write_u8(stream, (SKDUint8)(data + skd_type_lanes(type) - 1));
		}
		skd_air_end_tag(stream, types);
	}
	skd_stream_write(stream, "ENDT", 4); // ends the tags of the entry
	const SKDUint32 size = (SKDUint32)(skd_stream_tell(stream) - size_at - 4);
	skd_stream_write_at(stream, size_at, &size, sizeof size);
}

// Write the metallib container of doc/METALLIB.md with one entry point. Sizes, offsets after the
// public metadata, and the module hash are patched in once the rest is written.
static void skd_air_write_library(SKDAIR* air) {
	SKDLLVMBCGen* const gen = air->llvm;
	SKDStream* const stream = air->base.stream;
	const SKDString name = air->base.entry->symbol.name;
	const SKDOffset start = skd_stream_tell(stream);
	const SKDUint8 zero[32] = { 0 };
	const SKDUint8 type = SKD_AIR_ENTRIES[air->base.entry->stage].library;
	const SKDAIROffsets offsets = { 0, 0, 0 };
	const SKDAIRVersions versions = {
		2, air->release->air, air->release->metal[0], air->release->metal[1]
	};
	SKDAIRHeader header = {
		{ 'M', 'T', 'L', 'B' }, air->platform->platform, 2, air->release->file, 0, air->platform->code,
		air->os_version, 0, 0, { 0, 0 }, { 0, 0 }, { 0, 0 }, { 0, 0 }
	};
	SKDAIRWrapper wrapper = { 0x0b17c0de, 0, sizeof(SKDAIRWrapper), 0, 0xffffffffu };
	SKDHashState sha;
	skd_stream_write(stream, &header, sizeof header); // written again once the sections are placed
	header.functions.offset = skd_stream_tell(stream) - start;
	skd_stream_write_u32(stream, 1); // count of functions
	const SKDOffset entry = skd_stream_tell(stream);
	skd_stream_write_u32(stream, 0); // size of the entry, counting itself, patched
	const SKDOffset name_at = skd_air_begin_tag(stream, "NAME"); // name of the function
	skd_stream_write(stream, skd_slice_data(name), skd_string_length(name));
	skd_stream_write(stream, zero, 1);
	skd_air_end_tag(stream, name_at);
	skd_air_write_tag(stream, "TYPE", &type, 1); // vertex, fragment, or kernel
	const SKDOffset hash_at = skd_air_write_tag(stream, "HASH", zero, 32); // SHA-256, patched
	const SKDOffset size_at = skd_air_write_tag(stream, "MDSZ", zero, 8); // bitcode size, patched
	skd_air_write_tag(stream, "OFFT", &offsets, sizeof offsets); // where it is in each section
	skd_air_write_tag(stream, "VERS", &versions, sizeof versions); // AIR and Metal versions
	skd_stream_write(stream, "ENDT", 4); // ends the tags of the entry
	header.functions.size = skd_stream_tell(stream) - entry;
	const SKDUint32 entry_size = (SKDUint32)header.functions.size;
	skd_stream_write_at(stream, entry, &entry_size, sizeof entry_size);
	skd_stream_write(stream, "ENDT", 4); // tags of the whole library, none
	header.public_metadata.offset = skd_stream_tell(stream) - start;
	skd_air_write_public_metadata(air);
	header.public_metadata.size = skd_stream_tell(stream) - start - header.public_metadata.offset;
	header.private_metadata.offset = skd_stream_tell(stream) - start;
	skd_stream_write_u32(stream, 4); // size of the private metadata entry, not counting itself
	skd_stream_write(stream, "ENDT", 4);
	header.private_metadata.size = skd_stream_tell(stream) - start - header.private_metadata.offset;
	const SKDOffset module = skd_stream_tell(stream);
	header.bitcode.offset = module - start;
	skd_stream_write(stream, &wrapper, sizeof wrapper); // written again with the bitcode size
	// Make the triple of the module, as in air64_v26-apple-macosx14.0.0 or
	// air64_v26-apple-ios17.0.0-simulator.
	const SKDString target = skd_llvmbc_format(gen, "air64_v2{}-apple-{}{}.0.0{}", air->release->air,
		air->platform->os, air->os_version, air->platform->environment);
	wrapper.size = (SKDUint32)skd_llvmbc_write_module(gen, target, SKD_STRING(SKD_AIR_LAYOUT));
	skd_stream_align(stream, module, 16);
	const SKDOffset end = skd_stream_tell(stream);
	const SKDUint64 bitcode = end - module;
	header.size = end - start;
	header.bitcode.size = bitcode;
	skd_stream_write_at(stream, start, &header, sizeof header);
	skd_stream_write_at(stream, module, &wrapper, sizeof wrapper);
	skd_stream_write_at(stream, size_at, &bitcode, sizeof bitcode);
	skd_hash_begin(&sha, SKD_HASH_SHA256);
	skd_hash_stream(&sha, stream, module, end);
	const SKDDigest digest = skd_hash_final(&sha);
	skd_stream_write_at(stream, hash_at, digest.bytes, sizeof digest.bytes);
}

// Find the platform and release for --env, such as macos14 or ios17-simulator. macos14 is the
// default.
static const SKDAIRRelease* skd_air_environment(const SKDGenOptions* options,
                                                const SKDAIRPlatform** found, SKDUint8* os_version)
{
	const SKDString name = skd_string_length(options->environment) != 0
		? options->environment
		: SKD_STRING("macos14");
	SKDUint8 text[32];
	for (SKDLength n = SKD_COUNTOF(SKD_AIR_PLATFORMS), i = 0; i < n; i++) {
		const SKDAIRPlatform* const platform = &SKD_AIR_PLATFORMS[i];
		for (SKDLength m = SKD_COUNTOF(SKD_AIR_RELEASES), j = 0; j < m; j++) {
			const SKDUint8 version = platform->os_versions[j];
			SKDMemoryStream memory;
			SKDStream* const stream = skd_memory_stream_init(&memory, skd_string_make(text, sizeof text));
			skd_fmt(stream, "{}{}{}", platform->name, version, platform->environment);
			if (version != 0 && skd_string_equal(skd_memory_stream_text(&memory), name)) {
				*found = platform;
				*os_version = version;
				return &SKD_AIR_RELEASES[j];
			}
		}
	}
	return SKD_NULLPTR;
}

void skd_gen_air_environment(const SKDGenOptions* options, SKDGenEnvironment* environment) {
	const SKDAIRPlatform* platform = SKD_NULLPTR;
	SKDUint8 os_version = 0;
	const SKDAIRRelease* const release = skd_air_environment(options, &platform, &os_version);
	if (release) {
		environment->missing = release->missing;
	}
}

static SKDUint64 skd_air_intrinsic(SKDLLVMBCGen* gen, SKDAIROp op, const SKDIRInst* inst) {
	const SKDType* const result = skd_llvmbc_result_type(gen, inst);
	const SKDLength first = skd_ir_names_type(skd_ir_opcode(inst));
	const SKDLength n_operands = skd_slice_length(skd_ir_operands(inst));
	const SKDBool by_result = SKD_AIR_OPS[op].overload == SKD_AIR_RES;
	const SKDBool library = SKD_AIR_OPS[op].overload == SKD_AIR_LIB;
	const SKDType* const type = by_result ? result : skd_llvmbc_operand_type(gen, inst, first);
	const SKDScalarType scalar = skd_type_scalar_of(type);
	const SKDUint32 fast = SKD_IR_FAST_NONANS | SKD_IR_FAST_NOINFS;
	const SKDBool loose = (skd_llvmbc_math(gen) & fast) == fast;
	const SKDBool quick = scalar.bits == 32 && loose;
	const SKDUint32 attributes = SKD_AIR_OPS[op].attributes;
	const SKDUint32 lowered = skd_llvmbc_lower(gen, result);
	const SKDUint32 word = SKD_AIR_OPS[op].packed ? skd_llvmbc_int(gen, SKD_AIR_OPS[op].packed) : 0;
	const SKDUint64 local = attributes & SKD_LLVMBC_ARGMEMONLY ? skd_llvmbc_local(gen, result) : 0;
	const SKDUint32 width = skd_type_lanes(type);
	SKDArray(SKDUint64, 4) args;
	SKDUint8 suffix[8];
	const SKDString overload = skd_llvmbc_overload(suffix, scalar, width);
	const SKDLength scalars = SKD_AIR_OPS[op].scalars;
	SKDUint32 lanes = 1;
	for (SKDLength k = first; k < n_operands; k++) {
		lanes = SKD_MAX(lanes, skd_type_lanes(skd_llvmbc_operand_type(gen, inst, k)));
	}
	skd_array_init(args);
	for (SKDLength k = first; k < n_operands; k++) {
		const SKDType* const operand = skd_llvmbc_operand_type(gen, inst, k);
		const SKDUint32 lane = skd_llvmbc_lower(gen, operand);
		const SKDBool scalar_operand = scalars != 0 && k >= first + scalars;
		const SKDBool spread = skd_type_lanes(operand) == 1 && lanes != 1 && !scalar_operand;
		const SKDUint32 param = spread ? skd_llvmbc_vector(gen, lanes, lane) : lane;
		skd_array_push(args, skd_llvmbc_splat(gen, skd_llvmbc_value(gen, inst, k), param, lanes));
	}
	if (word && by_result) {
		skd_array_store(args, 0, skd_llvmbc_trunc(gen, skd_array_load(args, 0), word));
	}
	if (SKD_AIR_OPS[op].zero_undef) {
		skd_array_push(args, skd_llvmbc_constant_int(gen, 1, 0));
	} else if (library) {
		skd_array_push(args, skd_llvmbc_constant_int(gen, 32, loose ? 0 : SKD_AIR_PRECISE_MATH));
	} else if (local) {
		skd_array_push(args, local);
	}
	const SKDUint32 returned = word && !by_result ? word : lowered;
	const SKDString base = SKD_AIR_OPS[op].name;
	const SKDString real = scalar.bits == 16 ? SKD_STRING("half") : SKD_STRING("float");
	SKDString name;
	if (!library) {
		name = skd_llvmbc_format(gen, "air.{}.{}", quick ? SKD_AIR_OPS[op].fast : base, overload);
	} else if (width != 1) {
		name = skd_llvmbc_format(gen, "___metal_{}_v{}{}", base, width, real);
	} else {
		name = skd_llvmbc_format(gen, "___metal_{}_{}", base, real);
	}
	const SKDLLVMBCValues values = { skd_array_begin(args), skd_array_length(args) };
	const SKDUint64 call = skd_llvmbc_intrinsic(gen, name, returned, values, attributes);
	if (local) {
		const SKDUint64 loaded = skd_llvmbc_load(gen, local, lowered, skd_type_natural(result));
		skd_llvmbc_map_value(gen, skd_ir_result(inst) + 1, loaded);
	}
	return word && !by_result ? skd_llvmbc_zext(gen, call, lowered) : call;
}


static SKDUint64 skd_air_call(SKDAIR* air, SKDAIROp op, SKDString prefix, SKDScalarType scalar,
                              SKDUint32 lanes, SKDUint32 result, SKDLLVMBCValues args)
{
	SKDLLVMBCGen* const gen = air->llvm;
	const SKDString base = SKD_AIR_OPS[op].name;
	const SKDString sign = SKD_AIR_SIGNS[SKD_AIR_OPS[op].overload][scalar.kind];
	SKDUint8 text[8];
	const SKDString type = skd_llvmbc_overload(text, scalar, lanes);
	const SKDString name = skd_llvmbc_format(gen, "air.{}{}{}.{}", prefix, base, sign, type);
	return skd_llvmbc_intrinsic(gen, name, result, args, SKD_AIR_OPS[op].attributes);
}

static SKDUint64 skd_air_texture_call(SKDAIR* air, SKDAIROp op, const SKDType* image, SKDBool depth,
                                      SKDString suffix, SKDUint32 lanes, SKDUint32 result,
                                      SKDLLVMBCValues args)
{
	SKDLLVMBCGen* const gen = air->llvm;
	const SKDScalarType texel = skd_type_texel(image);
	const SKDUint8 overload = SKD_AIR_OPS[op].overload;
	const SKDString base = SKD_AIR_OPS[op].name;
	const SKDString sign = SKD_AIR_SIGNS[overload][texel.kind];
	const SKDString kind = depth ? SKD_STRING("depth") : SKD_STRING("texture");
	const SKDString shape = skd_air_texture_type(image);
	SKDUint8 text[8];
	SKDString type = SKD_STRING("");
	SKDString dot = SKD_STRING("");
	if (overload != SKD_AIR_BARE) {
		type = skd_llvmbc_overload(text, texel, lanes);
		dot = SKD_STRING(".");
	}
	const SKDString name =
		skd_llvmbc_format(gen, "air.{}_{}_{}{}{}{}{}", base, kind, shape, suffix, sign, dot, type);
	return skd_llvmbc_intrinsic(gen, name, result, args, SKD_AIR_OPS[op].attributes);
}

static SKDUint64 skd_air_call_bare(SKDAIR* air, SKDAIROp op, SKDUint32 result, SKDLLVMBCValues args)
{
	const SKDString name = skd_llvmbc_format(air->llvm, "air.{}", SKD_AIR_OPS[op].name);
	return skd_llvmbc_intrinsic(air->llvm, name, result, args, SKD_AIR_OPS[op].attributes);
}

static SKDUint32 skd_air_lower_resource(void* udata, const SKDType* type) {
	SKDAIR* const air = (SKDAIR*)udata;
	if (type->kind == SKD_TYPE_KIND_SAMPLER) {
		return skd_air_sampler_pointer(air);
	}
	const SKDUint32 texture = skd_air_texture_pointer(air, type, false);
	if (!skd_type_is_sampled(type)) {
		return texture;
	}
	const SKDUint32 fields[2] = { texture, skd_air_sampler_pointer(air) };
	return skd_llvmbc_struct(air->llvm, fields, 2, false);
}

static SKDBool skd_air_compared(const SKDAIR* air, const SKDIRInst* inst) {
	const SKDIRFunction* const fn = skd_llvmbc_function(air->llvm);
	const SKDIRInst* const source = skd_ir_image_source(fn, skd_ir_index(inst, 0));
	return source && skd_ir_opcode(source) == SKD_IR_GLOBAL
	    && (air->samples[skd_ir_index(source, 0)] & SKD_IR_SAMPLE_COMPARED) != 0;
}

static SKDUint64 skd_air_texture(SKDAIR* air, const SKDIRInst* inst, SKDBool depth) {
	SKDLLVMBCGen* const gen = air->llvm;
	const SKDType* const image = skd_llvmbc_operand_type(gen, inst, 0);
	const SKDUint64 value = skd_llvmbc_value(gen, inst, 0);
	const SKDUint32 pointer = skd_air_texture_pointer(air, image, false);
	const SKDUint64 texture = skd_type_is_sampled(image)
		? skd_llvmbc_extract_value(gen, pointer, value, 0)
		: value;
	if (!depth) {
		return texture;
	}
	return skd_llvmbc_bitcast(gen, texture, skd_air_texture_pointer(air, image, true));
}

static SKDUint64 skd_air_sampler(SKDAIR* air, const SKDIRInst* inst) {
	const SKDUint64 pair = skd_llvmbc_value(air->llvm, inst, 0);
	return skd_llvmbc_extract_value(air->llvm, skd_air_sampler_pointer(air), pair, 1);
}

static SKDUint64 skd_air_depth_texel(SKDAIR* air, SKDUint64 depth) {
	SKDLLVMBCGen* const gen = air->llvm;
	const SKDScalarType real = SKD_TYPE_F32_.scalar;
	const SKDUint32 f32 = skd_llvmbc_scalar(gen, real);
	const SKDUint64 zero = skd_llvmbc_constant_null(gen, f32);
	const SKDUint64 one = skd_llvmbc_constant_number(gen, real, 0x3f800000u);
	const SKDUint64 parts[4] = { depth, zero, zero, one };
	const SKDUint32 vector = skd_llvmbc_vector(gen, 4, f32);
	return skd_llvmbc_build_vector(gen, vector, skd_agg(SKDLLVMBCValues){ parts, 4 });
}

static SKDLength skd_air_coords(SKDAIR* air, const SKDIRInst* inst, const SKDType* image,
                                SKDBool offset, SKDUint64* coords)
{
	SKDLLVMBCGen* const gen = air->llvm;
	const SKDTypeImage* const img = skd_type_as_image(image);
	const SKDBool cube = skd_type_is_cube(img);
	const SKDBool layered = cube || skd_type_is_layered(img);
	const SKDUint32 lanes = skd_type_coordinates(image) - cube;
	const SKDUint32 i32 = skd_llvmbc_int(gen, 32);
	const SKDUint32 coord_type = skd_llvmbc_vector(gen, lanes, i32);
	const SKDUint64 coord = skd_llvmbc_value(gen, inst, 1);
	const SKDBool shifted = offset && (air->release->features & SKD_AIR_OFFSETS) && !cube
	                     && !skd_type_is_multisampled(img) && lanes > 1;
	SKDLength n_coords = 1;
	coords[0] = coord;
	if (layered) {
		SKDUint64 parts[3];
		for (SKDUint32 i = 0; i <= lanes; i++) {
			parts[i] = skd_llvmbc_extract_element(gen, i32, coord, i);
		}
		coords[0] = skd_llvmbc_build_vector(gen, coord_type, skd_agg(SKDLLVMBCValues){ parts, lanes });
		coords[n_coords++] = parts[lanes];
		if (cube && skd_type_is_layered(img)) {
			const SKDUint64 six = skd_llvmbc_i32(gen, 6);
			coords[1] = skd_llvmbc_op(gen, SKD_IR_UREM, parts[lanes], six);
			coords[n_coords++] = skd_llvmbc_op(gen, SKD_IR_UDIV, parts[lanes], six);
		}
	}
	if (shifted) {
		coords[n_coords++] = skd_llvmbc_splat(gen, skd_llvmbc_i32(gen, 0), coord_type, lanes);
	}
	return n_coords;
}

static SKDUint64 skd_air_image(SKDAIR* air, SKDAIROp op, const SKDIRInst* inst) {
	SKDLLVMBCGen* const gen = air->llvm;
	const SKDType* const image = skd_llvmbc_operand_type(gen, inst, 0);
	const SKDScalarType texel = skd_type_texel(image);
	const SKDBool store = op == SKD_AIR_OP_WRITE_TEXTURE;
	const SKDBool depth = skd_air_compared(air, inst);
	const SKDUint32 lanes = depth ? 1 : 4;
	const SKDUint32 color = skd_llvmbc_vector(gen, lanes, skd_llvmbc_scalar(gen, texel));
	const SKDUint32 fields[2] = { color, skd_llvmbc_int(gen, 8) };
	const SKDUint32 result = store ? 0 : skd_llvmbc_struct(gen, fields, 2, false);
	const SKDBool read_sampler = !store && (air->release->features & SKD_AIR_OFFSETS);
	const SKDBool indexed = !store && skd_slice_length(skd_ir_operands(inst)) == 3;
	SKDUint64 coords[3];
	SKDArray(SKDUint64, 8) args;
	if (store && skd_type_is_multisampled(image)) {
		return skd_air_fail(air, "Metal cannot write to '{}'", image);
	}
	const SKDLength n_coords = skd_air_coords(air, inst, image, !store, coords);
	skd_array_init(args);
	skd_array_push(args, skd_air_texture(air, inst, depth));
	if (read_sampler) {
		const SKDLLVMBCValues empty = { SKD_NULLPTR, 0 };
		const SKDUint32 sampler = skd_air_sampler_pointer(air);
		skd_array_push(args, skd_air_call_bare(air, SKD_AIR_OP_GET_READ_SAMPLER, sampler, empty));
	}
	if (depth) {
		skd_array_push(args, skd_llvmbc_i32(gen, 1));
	}
	for (SKDLength i = 0; i < n_coords; i++) {
		skd_array_push(args, coords[i]);
	}
	if (store) {
		skd_array_push(args, skd_llvmbc_value(gen, inst, 2));
	}
	skd_array_push(args, indexed ? skd_llvmbc_index_value(gen, inst, 2, 32) : skd_llvmbc_i32(gen, 0));
	skd_array_push(args, skd_llvmbc_i32(gen, skd_air_access(image)));
	const SKDLLVMBCValues values = { skd_array_begin(args), skd_array_length(args) };
	const SKDString none = SKD_STRING("");
	const SKDUint64 call = skd_air_texture_call(air, op, image, depth, none, lanes, result, values);
	if (store) {
		return call;
	}
	const SKDUint64 loaded = skd_llvmbc_extract_value(gen, color, call, 0);
	return depth ? skd_air_depth_texel(air, loaded) : loaded;
}

static SKDUint64 skd_air_spatial(SKDAIR* air, const SKDIRInst* inst, const SKDType* image) {
	SKDLLVMBCGen* const gen = air->llvm;
	const SKDUint32 lanes = skd_type_coordinates(image);
	const SKDUint32 f32 = skd_llvmbc_scalar(gen, SKD_TYPE_F32_.scalar);
	const SKDUint64 coord = skd_llvmbc_value(gen, inst, 1);
	SKDUint64 parts[3];
	if (!skd_type_is_layered(image)) {
		return coord;
	}
	for (SKDUint32 i = 0; i < lanes; i++) {
		parts[i] = skd_llvmbc_extract_element(gen, f32, coord, i);
	}
	const SKDUint32 vector = skd_llvmbc_vector(gen, lanes, f32);
	return skd_llvmbc_build_vector(gen, vector, skd_agg(SKDLLVMBCValues){ parts, lanes });
}

static SKDUint64 skd_air_layer(SKDAIR* air, const SKDIRInst* inst, const SKDType* image) {
	SKDLLVMBCGen* const gen = air->llvm;
	const SKDScalarType real = SKD_TYPE_F32_.scalar;
	const SKDUint32 f32 = skd_llvmbc_scalar(gen, real);
	const SKDUint64 coord = skd_llvmbc_value(gen, inst, 1);
	const SKDUint64 last = skd_llvmbc_extract_element(gen, f32, coord, skd_type_coordinates(image));
	const SKDUint64 args[2] = { last, skd_llvmbc_constant_null(gen, f32) };
	const SKDLLVMBCValues values = { args, 2 };
	const SKDString none = SKD_STRING("");
	const SKDUint64 above = skd_air_call(air, SKD_AIR_OP_FMAX, none, real, 1, f32, values);
	const SKDLLVMBCValues rounding = { &above, 1 };
	const SKDUint64 nearest = skd_air_call(air, SKD_AIR_OP_RINT, none, real, 1, f32, rounding);
	return skd_llvmbc_fptoui(gen, nearest, skd_llvmbc_int(gen, 32));
}

static SKDUint64 skd_air_sample(SKDAIR* air, SKDAIROp op, const SKDIRInst* inst) {
	SKDLLVMBCGen* const gen = air->llvm;
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDBool sparse = skd_ir_dense(opcode) != opcode;
	const SKDBool compared = op == SKD_AIR_OP_SAMPLE_COMPARE || op == SKD_AIR_OP_GATHER_COMPARE;
	const SKDBool gather = op == SKD_AIR_OP_GATHER || op == SKD_AIR_OP_GATHER_COMPARE;
	const SKDType* const image = skd_llvmbc_operand_type(gen, inst, 0);
	const SKDBool depth = compared || skd_air_compared(air, inst);
	const SKDLength count = skd_slice_length(skd_ir_operands(inst));
	const SKDLength bias = skd_ir_image_operand(inst, SKD_IR_IMAGE_BIAS);
	const SKDLength level = skd_ir_image_operand(inst, SKD_IR_IMAGE_LEVEL);
	const SKDLength grad = skd_ir_image_operand(inst, SKD_IR_IMAGE_GRAD);
	const SKDLength offset = skd_ir_image_operand(inst, SKD_IR_IMAGE_OFFSET);
	const SKDLength offsets = skd_ir_image_operand(inst, SKD_IR_IMAGE_OFFSETS);
	const SKDLength clamp = skd_ir_image_operand(inst, SKD_IR_IMAGE_CLAMP);
	const SKDUint32 dimensions = skd_type_as_image(image)->dimensions;
	const SKDUint32 lane = skd_llvmbc_scalar(gen, skd_type_texel(image));
	const SKDUint32 f32 = skd_llvmbc_scalar(gen, SKD_TYPE_F32_.scalar);
	const SKDUint32 i8 = skd_llvmbc_int(gen, 8);
	const SKDUint32 lanes = depth && !gather ? 1 : 4;
	const SKDUint32 overload = compared ? 1 : lanes;
	const SKDUint32 color = skd_llvmbc_vector(gen, lanes, lane);
	const SKDUint32 fields[2] = { color, i8 };
	const SKDUint32 result = skd_llvmbc_struct(gen, fields, 2, false);
	const SKDUint32 i32 = skd_llvmbc_int(gen, 32);
	const SKDUint32 shift = skd_llvmbc_vector(gen, skd_type_coordinates(image), i32);
	const SKDUint64 zero = skd_llvmbc_constant_null(gen, f32);
	const SKDString suffix = grad < count ? SKD_STRING("_grad") : SKD_STRING("");
	const SKDIRInst* const each = offsets < count
		? skd_llvmbc_operand_def(gen, inst, offsets)
		: SKD_NULLPTR;
	const SKDUint32 n_calls = each ? 4 : 1;
	SKDArray(SKDUint64, 16) args;
	SKDUint64 parts[4];
	SKDUint64 resident = 0;
	skd_array_init(args);
	skd_array_push(args, skd_air_texture(air, inst, depth));
	skd_array_push(args, skd_air_sampler(air, inst));
	if (depth) {
		skd_array_push(args, skd_llvmbc_i32(gen, 1));
	}
	skd_array_push(args, skd_air_spatial(air, inst, image));
	if (skd_type_is_layered(image)) {
		skd_array_push(args, skd_air_layer(air, inst, image));
	}
	if (compared) {
		skd_array_push(args, skd_llvmbc_value(gen, inst, 2));
	}
	const SKDUint64 least = clamp < count ? skd_llvmbc_value(gen, inst, clamp) : zero;
	if (grad < count) {
		skd_array_push(args, skd_llvmbc_value(gen, inst, grad));
		skd_array_push(args, skd_llvmbc_value(gen, inst, grad + 1));
		skd_array_push(args, least);
	}
	const SKDLength offset_arg = skd_array_length(args) + 1;
	if (dimensions != 6) {
		const SKDBool shifted = dimensions != 1 || offset < count;
		const SKDUint64 by = offset < count
			? skd_llvmbc_value(gen, inst, offset)
			: skd_llvmbc_constant_null(gen, shift);
		skd_array_push(args, skd_llvmbc_constant_int(gen, 1, shifted));
		skd_array_push(args, by);
	}
	if (!gather && grad == count) {
		const SKDLength lod = level < count ? level : bias;
		skd_array_push(args, skd_llvmbc_constant_int(gen, 1, level < count));
		skd_array_push(args, lod < count ? skd_llvmbc_value(gen, inst, lod) : zero);
		skd_array_push(args, least);
	}
	if (gather && !depth) {
		skd_array_push(args, skd_llvmbc_i32(gen, skd_ir_index(inst, 2)));
	}
	skd_array_push(args, skd_llvmbc_i32(gen, 0));
	const SKDLLVMBCValues values = { skd_array_begin(args), skd_array_length(args) };
	for (SKDUint32 k = 0; k < n_calls; k++) {
		if (each) {
			skd_array_store(args, offset_arg, skd_llvmbc_value(gen, each, k));
		}
		const SKDUint64 sampled =
			skd_air_texture_call(air, op, image, depth, suffix, overload, result, values);
		const SKDUint64 texels = skd_llvmbc_extract_value(gen, color, sampled, 0);
		parts[k] = each ? skd_llvmbc_extract_element(gen, lane, texels, 3) : texels;
		if (sparse) {
			const SKDUint64 status = skd_llvmbc_extract_value(gen, i8, sampled, 1);
			const SKDUint64 bit = skd_llvmbc_constant_int(gen, 8, 1);
			const SKDUint64 missing = skd_llvmbc_op(gen, SKD_IR_BAND, status, bit);
			const SKDUint64 mapped = skd_llvmbc_is_null(gen, missing);
			resident = resident ? skd_llvmbc_op(gen, SKD_IR_BAND, resident, mapped) : mapped;
		}
	}
	if (sparse) {
		skd_llvmbc_map_value(gen, skd_ir_result(inst) + 1, resident);
	}
	if (each) {
		return skd_llvmbc_build_vector(gen, color, skd_agg(SKDLLVMBCValues){ parts, 4 });
	}
	return depth && !compared && !gather ? skd_air_depth_texel(air, parts[0]) : parts[0];
}

static SKDUint64 skd_air_lod(SKDAIR* air, const SKDIRInst* inst) {
	SKDLLVMBCGen* const gen = air->llvm;
	const SKDType* const image = skd_llvmbc_operand_type(gen, inst, 0);
	const SKDBool depth = skd_air_compared(air, inst);
	const SKDUint32 f32 = skd_llvmbc_scalar(gen, SKD_TYPE_F32_.scalar);
	const SKDUint64 sampler = skd_air_sampler(air, inst);
	const SKDUint64 texture = skd_air_texture(air, inst, depth);
	const SKDUint64 at = skd_air_spatial(air, inst, image);
	const SKDUint64 args[4] = { texture, sampler, at, skd_llvmbc_i32(gen, 0) };
	const SKDLLVMBCValues values = { args, 4 };
	const SKDString none = SKD_STRING("");
	const SKDAIROp clamped = SKD_AIR_OP_CALCULATE_CLAMPED_LOD;
	const SKDAIROp unclamped = SKD_AIR_OP_CALCULATE_UNCLAMPED_LOD;
	const SKDUint64 lod = skd_air_texture_call(air, clamped, image, depth, none, 1, f32, values);
	const SKDUint64 raw = skd_air_texture_call(air, unclamped, image, depth, none, 1, f32, values);
	skd_llvmbc_map_value(gen, skd_ir_result(inst) + 1, raw);
	return lod;
}

static SKDUint64 skd_air_query(SKDAIR* air, SKDAIROp op, const SKDIRInst* inst) {
	static const SKDAIROp SIZES[3] = {
		SKD_AIR_OP_GET_WIDTH, SKD_AIR_OP_GET_HEIGHT, SKD_AIR_OP_GET_DEPTH
	};
	SKDLLVMBCGen* const gen = air->llvm;
	const SKDType* const image = skd_llvmbc_operand_type(gen, inst, 0);
	const SKDBool depth = skd_air_compared(air, inst);
	const SKDUint32 i32 = skd_llvmbc_int(gen, 32);
	const SKDBool leveled = !skd_type_is_multisampled(image);
	const SKDBool has_level = skd_slice_length(skd_ir_operands(inst)) == 2;
	const SKDUint64 texture = skd_air_texture(air, inst, depth);
	const SKDUint64 level = has_level
		? skd_llvmbc_index_value(gen, inst, 1, 32)
		: skd_llvmbc_i32(gen, 0);
	const SKDUint64 args[2] = { texture, level };
	const SKDLLVMBCValues texture_only = { args, 1 };
	const SKDLLVMBCValues sized = { args, leveled ? 2u : 1u };
	const SKDString none = SKD_STRING("");
	const SKDUint32 n_sizes = skd_type_coordinates(image)
	                        - skd_type_is_cube(image);
	SKDArray(SKDUint64, 4) parts;
	if (op != SKD_AIR_OP_GET_WIDTH) {
		return skd_air_texture_call(air, op, image, depth, none, 1, i32, texture_only);
	}
	skd_array_init(parts);
	for (SKDUint32 i = 0; i < n_sizes; i++) {
		skd_array_push(parts, skd_air_texture_call(air, SIZES[i], image, depth, none, 1, i32, sized));
	}
	if (skd_type_is_layered(image)) {
		const SKDAIROp layers = SKD_AIR_OP_GET_ARRAY_SIZE;
		const SKDUint64 n_layers =
			skd_air_texture_call(air, layers, image, depth, none, 1, i32, texture_only);
		skd_array_push(parts, n_layers);
	}
	const SKDLength n_parts = skd_array_length(parts);
	const SKDUint32 vector = skd_llvmbc_vector(gen, n_parts, i32);
	const SKDLLVMBCValues lanes = { skd_array_begin(parts), n_parts };
	return skd_llvmbc_build_vector(gen, vector, lanes);
}

static SKDUint64 skd_air_bitcast(SKDAIR* air, const SKDIRInst* inst) {
	SKDLLVMBCGen* const gen = air->llvm;
	const SKDType* const type = skd_llvmbc_operand_type(gen, inst, 1);
	const SKDType* const result = skd_llvmbc_result_type(gen, inst);
	const SKDBool from = skd_type_is_handle(type);
	const SKDType* handle;
	const SKDType* bits;
	if (from) {
		handle = type;
		bits = result;
	} else {
		handle = result;
		bits = type;
	}
	if (!from && !skd_type_is_handle(result)) {
		return 0;
	} else if (bits->kind == SKD_TYPE_KIND_SCALAR && skd_type_scalar_of(bits).bits == 32) {
		return skd_air_fail(air, "Metal has no heap for the slot of '{}' to index yet", handle);
	}
	const SKDUint32 n_parts = skd_type_is_sampled(handle) ? 2 : 1;
	const SKDUint32 i64 = skd_llvmbc_int(gen, 64);
	const SKDUint32 words = skd_llvmbc_vector(gen, n_parts, i64);
	const SKDUint32 lowered = skd_llvmbc_lower(gen, handle);
	SKDUint32 pointers[2] = { 0, 0 };
	if (n_parts == 2) {
		pointers[0] = skd_air_texture_pointer(air, handle, false);
		pointers[1] = skd_air_sampler_pointer(air);
	}
	const SKDUint64 value = skd_llvmbc_value(gen, inst, 1);
	SKDUint64 parts[2];
	if (from) {
		for (SKDUint32 i = 0; i < n_parts; i++) {
			const SKDUint64 pointer = n_parts == 2
				? skd_llvmbc_extract_value(gen, pointers[i], value, i)
				: value;
			parts[i] = skd_llvmbc_ptrtoint(gen, pointer, i64);
		}
		const SKDUint64 packed = n_parts == 2
			? skd_llvmbc_build_vector(gen, words, skd_agg(SKDLLVMBCValues){ parts, 2 })
			: parts[0];
		const SKDUint32 integer = skd_llvmbc_lower(gen, result);
		return integer == words ? packed : skd_llvmbc_bitcast(gen, packed, integer);
	}
	const SKDUint64 packed = skd_llvmbc_lower(gen, type) == words
		? value
		: skd_llvmbc_bitcast(gen, value, words);
	if (n_parts == 1) {
		return skd_llvmbc_inttoptr(gen, packed, lowered);
	}
	SKDUint64 pair = skd_llvmbc_constant_undef(gen, lowered);
	for (SKDUint32 i = 0; i < n_parts; i++) {
		const SKDUint64 word = skd_llvmbc_extract_element(gen, i64, packed, i);
		pair = skd_llvmbc_insert_value(gen, pair, skd_llvmbc_inttoptr(gen, word, pointers[i]), i);
	}
	return pair;
}

static SKDUint64 skd_air_sampled(SKDAIR* air, const SKDIRInst* inst) {
	SKDLLVMBCGen* const gen = air->llvm;
	const SKDUint32 pair = skd_llvmbc_lower(gen, skd_llvmbc_result_type(gen, inst));
	const SKDUint64 empty = skd_llvmbc_constant_undef(gen, pair);
	const SKDUint64 half = skd_llvmbc_insert_value(gen, empty, skd_llvmbc_value(gen, inst, 0), 0);
	return skd_llvmbc_insert_value(gen, half, skd_llvmbc_value(gen, inst, 1), 1);
}

static SKDUint32 skd_air_mem_flags(SKDUint32 semantics) {
	return (semantics & SKD_IR_SEMANTICS_STORAGE ? SKD_AIR_MEM_DEVICE : 0)
	     | (semantics & SKD_IR_SEMANTICS_WORKGROUP ? SKD_AIR_MEM_THREADGROUP : 0)
	     | (semantics & SKD_IR_SEMANTICS_IMAGE ? SKD_AIR_MEM_TEXTURE : 0);
}

static void skd_air_fence(SKDAIR* air, SKDUint32 scope, SKDUint32 semantics) {
	const SKDUint32 flags = skd_air_mem_flags(semantics);
	if (flags == 0) {
		return;
	} else if (!(air->release->features & SKD_AIR_SCOPES)) {
		skd_air_fail(air, "fences and atomics with memory orders need Metal 3.2");
	}
	const SKDUint64 memory = skd_llvmbc_i32(air->llvm, flags);
	const SKDUint64 order = skd_llvmbc_i32(air->llvm, SKD_AIR_SEQ_CST);
	const SKDUint64 threads = skd_llvmbc_i32(air->llvm, SKD_AIR_THREAD_SCOPES[scope]);
	const SKDUint64 args[3] = { memory, order, threads };
	skd_air_call_bare(air, SKD_AIR_OP_ATOMIC_FENCE, 0, skd_agg(SKDLLVMBCValues){ args, 3 });
}

static SKDUint64 skd_air_barrier(SKDAIR* air, const SKDIRInst* inst) {
	const SKDLength n_operands = skd_slice_length(skd_ir_operands(inst));
	const SKDUint32 scope = skd_llvmbc_scope(air->llvm, inst, n_operands - 2);
	const SKDUint32 semantics = skd_ir_index(inst, n_operands - 1);
	const SKDUint32 flags = skd_air_mem_flags(semantics);
	const SKDBool scoped = (air->release->features & SKD_AIR_SCOPES) != 0;
	if (skd_ir_opcode(inst) == SKD_IR_FENCE) {
		skd_air_fence(air, scope, semantics);
		return SKD_LLVMBC_NOTHING;
	} else if (!scoped && flags != 0 && scope == SKD_IR_SCOPE_DISPATCH) {
		return skd_air_fail(air, "barriers at device scope need Metal 3.2");
	}
	const SKDBool simdgroup = skd_llvmbc_scope(air->llvm, inst, 0) == SKD_IR_SCOPE_SIMDGROUP;
	const SKDUint32 reach = scoped ? scope : (SKDUint32)SKD_IR_SCOPE_WORKGROUP;
	const SKDUint64 memory = skd_llvmbc_i32(air->llvm, flags);
	const SKDUint64 threads = skd_llvmbc_i32(air->llvm, SKD_AIR_THREAD_SCOPES[reach]);
	const SKDUint64 args[2] = { memory, threads };
	const SKDAIROp op = (SKDAIROp)(SKD_AIR_OP_WG_BARRIER + simdgroup);
	return skd_air_call_bare(air, op, 0, skd_agg(SKDLLVMBCValues){ args, 2 });
}

static SKDUint64 skd_air_vote(SKDAIR* air, SKDAIROp op, const SKDIRInst* inst) {
	SKDLLVMBCGen* const gen = air->llvm;
	const SKDLength n_operands = skd_slice_length(skd_ir_operands(inst));
	const SKDBool ballot = op == SKD_AIR_OP_SIMD_BALLOT;
	const SKDUint64 test = n_operands != 0 ? skd_llvmbc_value(gen, inst, 0) : 0;
	const SKDUint32 i32 = skd_llvmbc_int(gen, 32);
	const SKDUint32 ret = skd_llvmbc_int(gen, ballot ? 64 : 1);
	const SKDLLVMBCValues tests = { &test, n_operands };
	const SKDUint64 result = skd_air_call_bare(air, op, ret, tests);
	if (!ballot) {
		return result;
	}
	const SKDUint64 zero = skd_llvmbc_i32(gen, 0);
	const SKDUint64 pair = skd_llvmbc_bitcast(gen, result, skd_llvmbc_vector(gen, 2, i32));
	const SKDUint64 low = skd_llvmbc_extract_element(gen, i32, pair, 0);
	const SKDUint64 high = skd_llvmbc_extract_element(gen, i32, pair, 1);
	const SKDUint64 words[4] = { low, high, zero, zero };
	const SKDUint32 mask = skd_llvmbc_vector(gen, 4, i32);
	return skd_llvmbc_build_vector(gen, mask, skd_agg(SKDLLVMBCValues){ words, 4 });
}

static SKDUint64 skd_air_simd(SKDAIR* air, SKDAIROp op, const SKDIRInst* inst) {
	SKDLLVMBCGen* const gen = air->llvm;
	const SKDString none = SKD_STRING("");
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDBool counts = opcode == SKD_IR_SIMDBALLOTCOUNT;
	const SKDBool scan = counts || skd_ir_is_scan(opcode);
	const SKDBool indexed = !scan && skd_slice_length(skd_ir_operands(inst)) == 2;
	const SKDType* const type = skd_llvmbc_result_type(gen, inst);
	const SKDScalarType scalar = skd_type_scalar_of(type);
	const SKDUint32 lanes = skd_type_lanes(type);
	const SKDBool wide = scalar.bits == 64;
	const SKDBool truth = scalar.kind == SKD_SCALAR_KIND_BOOL;
	const SKDScalarType carried = wide || truth ? SKD_AIR_WORD : scalar;
	const SKDUint32 width = wide ? 2 : lanes;
	const SKDUint32 piece = skd_llvmbc_vector(gen, width, skd_llvmbc_scalar(gen, carried));
	const SKDUint32 lowered = skd_llvmbc_lower(gen, type);
	const SKDUint32 lane = skd_llvmbc_scalar(gen, scalar);
	const SKDAIROp called = (SKDAIROp)(op + (scan ? skd_ir_index(inst, 1) : 0));
	SKDUint64 value;
	if (counts) {
		const SKDUint64 test = skd_llvmbc_value(gen, skd_llvmbc_operand_def(gen, inst, 0), 0);
		value = skd_llvmbc_zext(gen, test, piece);
	} else {
		value = skd_llvmbc_value(gen, inst, 0);
	}
	SKDUint64 at = 0;
	if (opcode == SKD_IR_QUADSWAP) {
		at = skd_llvmbc_constant_int(gen, 16, skd_ir_index(inst, 1) + 1);
	} else if (indexed) {
		at = skd_llvmbc_index_value(gen, inst, 1, 16);
	}
	SKDUint64 args[2] = { value, at };
	const SKDLLVMBCValues values = { args, 1u + indexed };
	if (!wide && !truth) {
		return skd_air_call(air, called, none, carried, width, piece, values);
	} else if (!wide) {
		args[0] = skd_llvmbc_zext(gen, value, piece);
		const SKDUint64 call = skd_air_call(air, called, none, carried, width, piece, values);
		return skd_llvmbc_trunc(gen, call, lowered);
	}
	SKDUint64 parts[4];
	for (SKDUint32 i = 0; i < lanes; i++) {
		const SKDUint64 part = lanes == 1 ? value : skd_llvmbc_extract_element(gen, lane, value, i);
		args[0] = skd_llvmbc_bitcast(gen, part, piece);
		const SKDUint64 call = skd_air_call(air, called, none, carried, width, piece, values);
		parts[i] = skd_llvmbc_bitcast(gen, call, lane);
	}
	return skd_llvmbc_build_vector(gen, lowered, skd_agg(SKDLLVMBCValues){ parts, lanes });
}

static SKDUint64 skd_air_pointer_atomic(SKDAIR* air, SKDAIROp op, const SKDIRInst* inst) {
	SKDLLVMBCGen* const gen = air->llvm;
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDType* const reference = skd_llvmbc_operand_type(gen, inst, 0);
	const SKDType* const target = skd_type_nonref(reference);
	const SKDBool swaps = opcode == SKD_IR_ATOMICCMPXCHG;
	SKDString space = SKD_STRING("atomic.global.");
	SKDIRScope reach = SKD_IR_SCOPE_DISPATCH;
	if (skd_type_in(reference, SKD_SPACE_WORKGROUP)) {
		space = SKD_STRING("atomic.local.");
		reach = SKD_IR_SCOPE_WORKGROUP;
	}
	const SKDUint32 lowered = skd_llvmbc_lower(gen, target);
	const SKDUint32 result = opcode == SKD_IR_ATOMICSTORE ? 0 : lowered;
	const SKDLLVMBCAddress* const address = skd_llvmbc_address(gen, inst, 0);
	const SKDUint64 pointer = address
		? skd_llvmbc_buffer_pointer(gen, address, address->offset, lowered)
		: skd_llvmbc_value(gen, inst, 0);
	SKDArray(SKDUint64, 7) args;
	skd_array_init(args);
	skd_array_push(args, pointer);
	if (swaps) {
		const SKDUint64 expected = skd_llvmbc_local(gen, target);
		skd_llvmbc_store(gen, expected, skd_llvmbc_value(gen, inst, 1), skd_type_natural(target));
		skd_array_push(args, expected);
	}
	if (opcode != SKD_IR_ATOMICLOAD) {
		skd_array_push(args, skd_llvmbc_value(gen, inst, 1 + swaps));
	}
	skd_array_push(args, skd_llvmbc_i32(gen, SKD_AIR_RELAXED));
	if (swaps) {
		skd_array_push(args, skd_llvmbc_i32(gen, SKD_AIR_RELAXED));
	}
	skd_array_push(args, skd_llvmbc_i32(gen, SKD_AIR_THREAD_SCOPES[reach]));
	skd_array_push(args, skd_llvmbc_constant_int(gen, 1, 1));
	const SKDScalarType scalar = skd_type_scalar_of(target);
	const SKDLLVMBCValues values = { skd_array_begin(args), skd_array_length(args) };
	return skd_air_call(air, op, space, scalar, 1, result, values);
}

static SKDUint64 skd_air_texture_atomic(SKDAIR* air, SKDAIROp op, const SKDIRInst* inst) {
	SKDLLVMBCGen* const gen = air->llvm;
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDIRInst* const def = skd_llvmbc_operand_def(gen, inst, 0);
	const SKDIRInst* const source = skd_llvmbc_operand_def(gen, def, 0);
	if (source && skd_ir_opcode(source) == SKD_IR_GLOBAL) {
		const SKDIRGlobal* const global =
			skd_slice_load(air->base.module->globals, skd_ir_index(source, 0));
		skd_gen_check_format(&air->base, skd_ir_bind_format(global->binding), SKD_IR_FORMAT_AIR,
			SKD_STRING("Metal"), true, SKD_STATUS_GEN);
	}
	const SKDType* const image = skd_llvmbc_operand_type(gen, def, 0);
	const SKDScalarType texel = skd_type_texel(image);
	const SKDUint32 lane = skd_llvmbc_scalar(gen, texel);
	const SKDUint32 color = skd_llvmbc_vector(gen, 4, lane);
	const SKDBool swaps = opcode == SKD_IR_ATOMICCMPXCHG;
	const SKDBool stores = opcode == SKD_IR_ATOMICSTORE;
	const SKDBool loads = opcode == SKD_IR_ATOMICLOAD;
	const SKDUint32 result = stores
		? 0
		: (swaps ? skd_llvmbc_int(gen, 1) : color);
	const SKDAIROp called = (SKDAIROp)(op + SKD_AIR_OP_TEXTURE_LOAD - SKD_AIR_OP_ATOMIC_LOAD);
	SKDUint64 value = 0;
	if (!loads) {
		value = skd_llvmbc_splat(gen, skd_llvmbc_value(gen, inst, 1 + swaps), color, 4);
	}
	SKDUint64 compare = 0;
	SKDUint64 expected = 0;
	if (swaps) {
		compare = skd_llvmbc_splat(gen, skd_llvmbc_value(gen, inst, 1), color, 4);
		expected = skd_llvmbc_alloca(gen, color, 16);
	}
	const SKDString none = SKD_STRING("");
	SKDUint64 coords[3];
	SKDArray(SKDUint64, 10) args;
	const SKDLength n_coords = skd_air_coords(air, def, image, true, coords);
	skd_array_init(args);
	skd_array_push(args, skd_llvmbc_value(gen, def, 0));
	if (stores) {
		skd_array_push(args, value);
	}
	for (SKDLength i = 0; i < n_coords; i++) {
		skd_array_push(args, coords[i]);
	}
	if (swaps) {
		skd_llvmbc_store(gen, expected, compare, 16);
		skd_array_push(args, expected);
	}
	if (!stores && !loads) {
		skd_array_push(args, value);
	}
	skd_array_push(args, skd_llvmbc_i32(gen, SKD_AIR_RELAXED));
	if (swaps) {
		skd_array_push(args, skd_llvmbc_i32(gen, SKD_AIR_RELAXED));
	}
	skd_array_push(args, skd_llvmbc_i32(gen, SKD_AIR_READ_WRITE));
	const SKDLLVMBCValues values = { skd_array_begin(args), skd_array_length(args) };
	const SKDUint64 call = skd_air_texture_call(air, called, image, false, none, 4, result, values);
	if (stores) {
		return call;
	}
	const SKDUint64 old = swaps ? skd_llvmbc_load(gen, expected, color, 16) : call;
	return skd_llvmbc_extract_element(gen, lane, old, 0);
}

static SKDUint64 skd_air_atomic(SKDAIR* air, SKDAIROp op, const SKDIRInst* inst) {
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDLength n_operands = skd_slice_length(skd_ir_operands(inst));
	const SKDType* const reference = skd_llvmbc_operand_type(air->llvm, inst, 0);
	const SKDType* const target = skd_type_nonref(reference);
	const SKDScalarType scalar = skd_type_scalar_of(target);
	const SKDSpace space = skd_type_ref_space(reference);
	const SKDUint32 scope = skd_llvmbc_scope(air->llvm, inst, n_operands - 2);
	const SKDUint32 semantics = skd_ir_index(inst, n_operands - 1);
	const SKDBool texture = space == SKD_SPACE_IMAGE;
	const SKDIRInst* const def = skd_llvmbc_operand_def(air->llvm, inst, 0);
	const SKDBool cube = texture && skd_type_is_cube(skd_llvmbc_operand_type(air->llvm, def, 0));
	if (scalar.bits != 32 || (scalar.kind == SKD_SCALAR_KIND_FLOAT && space != SKD_SPACE_STORAGE)) {
		const SKDString name = SKD_IR_OPCODES[opcode].name;
		const SKDString memory = skd_type_space_name(space);
		return skd_air_fail(air, "the AIR target does not have '{}' on '{}' in {} memory", name,
			target, memory);
	} else if (texture && !(air->release->features & SKD_AIR_TEXTURE_ATOMICS)) {
		return skd_air_fail(air, "texture atomics need Metal 3.1");
	} else if (cube && !(air->release->features & SKD_AIR_CUBE_ATOMICS)) {
		return skd_air_fail(air, "texture atomics on cubes need Metal 4.0");
	}
	skd_air_fence(air, scope, semantics & SKD_IR_SEMANTICS_RELEASES ? semantics : 0);
	const SKDUint64 result = texture
		? skd_air_texture_atomic(air, op, inst)
		: skd_air_pointer_atomic(air, op, inst);
	skd_air_fence(air, scope, semantics & SKD_IR_SEMANTICS_ACQUIRES ? semantics : 0);
	return result;
}

static SKDUint64 skd_air_translate(void* udata, const SKDIRInst* inst) {
	SKDAIR* const air = (SKDAIR*)udata;
	SKDLLVMBCGen* const gen = air->llvm;
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDAIROp op = SKD_AIR_OP_OF[opcode];
	if (opcode == SKD_IR_IMULE || opcode == SKD_IR_UMULE) {
		const SKDAIROp high = opcode == SKD_IR_IMULE ? SKD_AIR_OP_MUL_HI_S : SKD_AIR_OP_MUL_HI_U;
		SKDUint64 a = 0;
		SKDUint64 b = 0;
		skd_llvmbc_spread(gen, inst, &a, &b);
		const SKDUint64 low = skd_llvmbc_op(gen, SKD_IR_IMUL, a, b);
		skd_llvmbc_map_value(gen, skd_ir_result(inst) + 1, skd_air_intrinsic(gen, high, inst));
		return low;
	} else if (opcode == SKD_IR_DEMOTE) {
		const SKDLLVMBCValues empty = { SKD_NULLPTR, 0 };
		return skd_air_call_bare(air, SKD_AIR_OP_DISCARD_FRAGMENT, 0, empty);
	} else if (opcode == SKD_IR_SAMPLED) {
		return skd_air_sampled(air, inst);
	} else if (opcode == SKD_IR_BITCAST) {
		return skd_air_bitcast(air, inst);
	} else if (op == SKD_AIR_OP_NONE) {
		return 0;
	} else if (op >= SKD_AIR_OP_ATOMIC_LOAD) {
		return skd_air_atomic(air, op, inst);
	} else if (op >= SKD_AIR_OP_WG_BARRIER) {
		return skd_air_barrier(air, inst);
	} else if (op >= SKD_AIR_OP_GET_WIDTH) {
		return skd_air_query(air, op, inst);
	} else if (op >= SKD_AIR_OP_CALCULATE_CLAMPED_LOD) {
		return skd_air_lod(air, inst);
	} else if (op >= SKD_AIR_OP_SAMPLE) {
		return skd_air_sample(air, op, inst);
	} else if (op >= SKD_AIR_OP_READ_TEXTURE) {
		return skd_air_image(air, op, inst);
	} else if (op >= SKD_AIR_OP_SIMD_BROADCAST) {
		return skd_air_simd(air, op, inst);
	} else if (op >= SKD_AIR_OP_SIMD_IS_FIRST) {
		return skd_air_vote(air, op, inst);
	}
	return skd_air_intrinsic(gen, op, inst);
}

static const SKDLLVMBCTarget SKD_AIR_TARGET = {
	SKD_STRING_INIT("AIR"), SKD_LLVMBC_LLVM13, 64, SKD_AIR_SPACES,
	SKD_LLVMBC_HIDDEN_CONTEXTS | SKD_LLVMBC_HIDDEN_GLOBALS,
	SKD_NULLPTR, skd_air_lower_argument, skd_air_bind, skd_air_lower_return, skd_air_translate,
	skd_air_lower_resource, SKD_NULLPTR
};

static SKDUint32 skd_air_result(SKDAIR* air) {
	SKDLLVMBCGen* const gen = air->llvm;
	SKDContext* const ctx = air->base.ctx;
	const SKDType* const out = skd_type_result(air->base.entry->symbol.type);
	SKDVec(SKDUint32) lowered = skd_acquire_scratch_vec(ctx, SKDUint32, 16);
	for (SKDLength n = skd_type_length(out), i = 0; i < n; i++) {
		const SKDType* const field = skd_type_member(out, i);
		if (field->kind != SKD_TYPE_KIND_MATRIX) {
			skd_vec_push(ctx, lowered, skd_llvmbc_lower(gen, field));
			continue;
		}
		const SKDUint32 column = skd_llvmbc_lower(gen, skd_type_member(field, 0));
		for (SKDUint32 m = skd_type_cols(field), c = 0; c < m; c++) {
			skd_vec_push(ctx, lowered, column);
		}
	}
	const SKDUint32 result = skd_llvmbc_struct(gen, lowered, skd_vec_length(lowered), true);
	skd_release_scratch_vec(ctx, lowered);
	return result;
}

static void skd_air_run(void* udata, SKDLLVMBCGen* gen, const SKDIRFunction* entry) {
	SKDAIR* const air = (SKDAIR*)udata;
	air->llvm = gen;
	air->base.entry = entry;
	air->counts = skd_ir_bind_counts(air->base.module);
	skd_gen_walk(&air->base, air->samples, SKD_NULLPTR, SKD_NULLPTR, air);
	air->release = skd_air_environment(air->base.options, &air->platform, &air->os_version);
	if (!air->release) {
		skd_air_fail(air, "there is no Metal environment by that name");
	} else if (skd_string_length(entry->symbol.name) >= 0xffff) {
		skd_air_fail(air, "Metal names functions in at most 65534 bytes");
	}
	// Outputs of an entry point are the fields of the packed struct returned.
	for skd_slice_each(const SKDIRBinding, elem, entry->outputs) {
		if (elem->kind == SKD_IR_BIND_COLOR && elem->number >= SKD_AIR_COLOR_LIMIT) {
			skd_air_fail(air, "Metal writes colors in 0..<{}, not {}",
				(SKDUint64)SKD_AIR_COLOR_LIMIT, (SKDUint64)elem->number);
		}
	}
	air->result = skd_slice_length(entry->outputs) == 0 ? skd_llvmbc_void(gen) : skd_air_result(air);
	skd_llvmbc_translate(gen, air->result);
	skd_air_build_metadata(air);
	skd_air_write_library(air);
}

#define SKD_AIR_SCRATCH(o, V, H, M, S) \
	V(o, args, SKDAIRArg, 8) V(o, globals, SKDUint64, 16) V(o, samplers, SKDUint64, 16) \
	V(o, samples, SKDUint8, 16) V(o, struct_infos, SKDAIRInfo, 8) H(o, struct_info_ids) \
	H(o, memory_types)

static void skd_air_execute(SKDStack* stack, void* udata) {
	(void)stack;
	SKDAIR* const air = (SKDAIR*)udata;
	SKDContext* const ctx = air->base.ctx;
	const SKDLength n_globals = skd_slice_length(air->base.module->globals);
	skd_acquire_scratch_members(SKD_AIR_SCRATCH, air)
	skd_vec_resize(ctx, air->globals, n_globals);
	skd_vec_resize(ctx, air->samplers, n_globals);
	skd_vec_resize(ctx, air->samples, n_globals);
	skd_llvmbc_generate(air->base, &SKD_AIR_TARGET, skd_air_run, air);
	skd_release_scratch_members(SKD_AIR_SCRATCH, air)
}

#undef SKD_AIR_SCRATCH

SKDStatus skd_gen_air(SKDGenerator base) {
	SKDAIR air;
	return skd_gen_execute(&air.base, sizeof air, base, skd_air_execute);
}
