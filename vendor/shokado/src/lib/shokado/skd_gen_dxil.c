#include "skd_gen.h"
#include "skd_context.h"
#include "skd_stream.h"
#include "skd_hash.h"
#include "skd_type.h"
#include "skd_ir.h"
#include "skd_gen_llvmbc.h"

typedef struct SKDDXIL           SKDDXIL;
typedef struct SKDDXILSemantic   SKDDXILSemantic;
typedef struct SKDDXILElement    SKDDXILElement;
typedef struct SKDDXILResource   SKDDXILResource;
typedef struct SKDDXILHeader     SKDDXILHeader;
typedef struct SKDDXILProgram    SKDDXILProgram;
typedef struct SKDDXILSigElement SKDDXILSigElement;
typedef struct SKDDXILPSVInfo    SKDDXILPSVInfo;
typedef struct SKDDXILPSVBinding SKDDXILPSVBinding;
typedef struct SKDDXILPSVElement SKDDXILPSVElement;
typedef struct SKDDXILDeps       SKDDXILDeps;
typedef struct SKDDXILValue      SKDDXILValue;
typedef struct SKDDXILEnv        SKDDXILEnv;

enum SKDDXILOp {
#define SKD(name, ...) SKD_DXIL_OP_##name,
#include "tab/dxil_op.inl"
	SKD_DXIL_OP_NONE
};
typedef enum SKDDXILOp SKDDXILOp;

enum SKDDXILSemanticKind {
	SKD_DXIL_ARBITRARY                 = 0,
	SKD_DXIL_VERTEX_ID                 = 1,
	SKD_DXIL_INSTANCE_ID               = 2,
	SKD_DXIL_POSITION                  = 3,
	SKD_DXIL_RENDER_TARGET_ARRAY_INDEX = 4,
	SKD_DXIL_VIEWPORT_ARRAY_INDEX      = 5,
	SKD_DXIL_CLIP_DISTANCE             = 6,
	SKD_DXIL_CULL_DISTANCE             = 7,
	SKD_DXIL_PRIMITIVE_ID              = 10,
	SKD_DXIL_SAMPLE_INDEX              = 12,
	SKD_DXIL_FRONT_FACE                = 13,
	SKD_DXIL_COVERAGE                  = 14,
	SKD_DXIL_RENDER_TARGET             = 16,
	SKD_DXIL_DEPTH                     = 17,
	SKD_DXIL_DEPTH_LESS_EQUAL          = 18,
	SKD_DXIL_DEPTH_GREATER_EQUAL       = 19
};

enum SKDDXILClass {
	SKD_DXIL_SRV,
	SKD_DXIL_UAV,
	SKD_DXIL_CBV,
	SKD_DXIL_SAMPLER,
	SKD_DXIL_CLASS_COUNT
};

struct SKDDXILSemantic {
	SKDString name;
	SKDUint32 system;
	SKDUint8  kind;
	SKDUint8  interpolate;
	SKDUint8  row;
};

struct SKDDXILElement {
	SKDString name;
	SKDUint32 index;
	SKDUint32 row;
	SKDUint32 system;
	SKDUint8  kind;
	SKDUint8  type;
	SKDUint8  register_component_type;
	SKDUint8  interpolate;
	SKDUint8  columns;
	SKDUint8  lane;
	SKDUint32 field;
};

struct SKDDXILResource {
	SKDUint32 type;
	SKDUint32 number;
	SKDUint32 size;
	SKDUint32 id;
	SKDUint32 basic;
	SKDUint32 extra;
	SKDUint8  resource_class;
	SKDUint8  space;
	SKDUint8  kind;
	SKDUint8  samples;
	SKDUint8  component;
	SKDBool   used_by_atomic64;
};

struct SKDDXILDeps {
	SKDUint64 bits[2];
};

struct SKDDXILValue {
	SKDDXILDeps deps;
	SKDUint32   input;
	SKDUint32   image;
	SKDUint32   sampler;
	SKDBool     heap;
};

// Container header, followed by the offset of every part. Numbers are little-endian.
struct SKDDXILHeader {
	SKDUint8  magic[4];   // DXBC
	SKDUint8  digest[16]; // DXBC checksum of the container after this field
	SKDUint16 major;      // container version, 1.0
	SKDUint16 minor;
	SKDUint32 size;       // of the whole container
	SKDUint32 parts;      // count of the part offsets that follow
};

// Start of the DXIL part, followed by the bitcode.
struct SKDDXILProgram {
	SKDUint32 version;      // shader kind << 16, then the shader model as major << 4 | minor
	SKDUint32 size;         // of the part in 32-bit words
	SKDUint8  magic[4];     // DXIL
	SKDUint32 dxil_version; // major << 8 | minor
	SKDUint32 offset;       // of the bitcode from the magic
	SKDUint32 bitcode_size; // in bytes
};

// Element of the input and output signature parts, ISG1 and OSG1.
struct SKDDXILSigElement {
	SKDUint32 stream;
	SKDUint32 name;            // offset of the semantic name from the start of the part
	SKDUint32 index;           // semantic index
	SKDUint32 system;          // D3D_NAME
	SKDUint32 type;            // D3D_REGISTER_COMPONENT_TYPE
	SKDUint32 row;             // register, or 0xffffffff for none
	SKDUint8  mask;            // components of the register
	SKDUint8  read_write_mask; // components read by an input, or never written by an output
	SKDUint16 reserved;
	SKDUint32 precision;       // minimum precision
};

// Runtime information of the pipeline state validation part, PSVRuntimeInfo3.
struct SKDDXILPSVInfo {
	SKDUint8  stage_info[16]; // VSInfo, PSInfo, or zeros
	SKDUint32 min_wave;       // expected wave lane counts
	SKDUint32 max_wave;
	SKDUint8  stage;          // PSVShaderKind
	SKDUint8  view;           // uses the view ID
	SKDUint16 extra;
	SKDUint8  inputs;         // signature elements
	SKDUint8  outputs;
	SKDUint8  patches;
	SKDUint8  input_vectors;  // registers of the inputs
	SKDUint8  output_vectors[4];
	SKDUint32 threads[3];     // workgroup size of a compute shader
	SKDUint32 entry;          // name of the entry point in the string table
	SKDUint32 shared;         // bytes of workgroup memory used, from PSVRuntimeInfo4
	SKDUint32 linalg;         // flags for LinAlg operations, from PSVRuntimeInfo4
};

// Resource binding of the pipeline state validation part, PSVResourceBindInfo1.
struct SKDDXILPSVBinding {
	SKDUint32 type;  // PSVResourceType
	SKDUint32 space;
	SKDUint32 lower; // register range
	SKDUint32 upper;
	SKDUint32 kind;  // DXIL::ResourceKind
	SKDUint32 flags;
};

// Signature element of the pipeline state validation part, PSVSignatureElement0.
struct SKDDXILPSVElement {
	SKDUint32 name;    // offset in the string table
	SKDUint32 indices; // offset in the semantic index table
	SKDUint8  rows;
	SKDUint8  row;     // first register
	SKDUint8  columns; // count in bits 0-3, first in bits 4-5, and 0x40 when allocated
	SKDUint8  kind;    // SKDDXILSemanticKind
	SKDUint8  type;    // D3D_REGISTER_COMPONENT_TYPE
	SKDUint8  interpolate;
	SKDUint8  dynamic; // dynamically indexed components and the stream
	SKDUint8  reserved;
};

SKD_STATIC_ASSERT(sizeof(SKDDXILHeader) == 32, SKDDXILHeader);
SKD_STATIC_ASSERT(sizeof(SKDDXILProgram) == 24, SKDDXILProgram);
SKD_STATIC_ASSERT(sizeof(SKDDXILSigElement) == 32, SKDDXILSigElement);
SKD_STATIC_ASSERT(sizeof(SKDDXILPSVInfo) == 60, SKDDXILPSVInfo);
SKD_STATIC_ASSERT(sizeof(SKDDXILPSVBinding) == 24, SKDDXILPSVBinding);
SKD_STATIC_ASSERT(sizeof(SKDDXILPSVElement) == 16, SKDDXILPSVElement);

// The minor version is the same for Shader Model 6 and DXIL 1.
struct SKDDXILEnv {
	SKDString     name;
	SKDUint32     minor;
	SKDUint32     runtime; // bytes of SKDDXILPSVInfo written
	SKDBool       limits;  // whether a workgroup limit is written to entry property 24
	SKDLowerFlags missing;
	SKDLowerFlags native;
};

struct SKDDXIL {
	SKDGenerator            base;
	const SKDDXILEnv*       env;
	SKDLLVMBCGen*           llvm;
	SKDVec(SKDDXILElement)  inputs;
	SKDVec(SKDDXILElement)  outputs;
	SKDVec(SKDDXILResource) resources;
	SKDVec(SKDUint32)       resource_of;
	SKDVec(SKDUint32)       sampler_of;
	SKDIRBindCounts         counts;
	SKDUint32               immediates;
	SKDVec(SKDDXILValue)    values;
	SKDTable                rows;
	SKDBitset               nonuniform;
	SKDDXILDeps             outputs_deps;
	SKDUint32               context_inputs[SKD_IR_CONTEXT_COUNT];
	SKDUint32               ids[SKD_DXIL_CLASS_COUNT];
	SKDUint32               handle_type;
	SKDUint64               flags;
	SKDUint64               features;
	SKDBool                 native_low_precision;
	SKDBool                 compare_grad;
};

#define skd_dxil_fail(dxil, ...) skd_fail((dxil)->base.ctx, SKD_STATUS_INVALID, __VA_ARGS__)

static const SKDUint8 SKD_DXIL_SPACES[] = {
#define SKD(name, text, air, dxil) dxil,
#include "tab/space.inl"
};

static const struct {
	SKDDXILOp       op;
	SKDDXILSemantic semantic;
} SKD_DXIL_CONTEXTS[] = {
#define SKD(name, text, type, stages, glsl, spirv, opengl, air, msl, dxil, semantic, kind, system, \
            interpolate, row, ...) \
	{ SKD_DXIL_OP_##dxil, { SKD_STRING_INIT(semantic), system, SKD_DXIL_##kind, interpolate, row } },
#include "tab/ir_context.inl"
};

static const SKDDXILSemantic SKD_DXIL_BUILTINS[] = {
#define SKD(name, text, type, length, stages, glsl, spirv, opengl, air, msl, semantic, kind, \
            system, interpolate, row, ...) \
	{ SKD_STRING_INIT(semantic), system, SKD_DXIL_##kind, interpolate, row },
#include "tab/ir_builtin.inl"
};

static const struct {
	SKDString model;
	SKDUint8  kind;
} SKD_DXIL_STAGES[] = {
#define SKD(name, text, air, library, dxil, kind, ...) { SKD_STRING_INIT(dxil), kind },
#include "tab/ir_stage.inl"
};

static const SKDDXILSemantic SKD_DXIL_DEPTHS[] = {
#define SKD(name, text, ir, glsl, spirv, air, semantic, kind, system) \
	{ SKD_STRING_INIT(semantic), system, SKD_DXIL_##kind, 0, 0 },
#include "tab/ir_depth.inl"
};

static const SKDUint8 SKD_DXIL_INTERPOLATIONS[][SKD_IR_SAMPLING_COUNT] = {
#define SKD(name, text, glsl, spirv, air, sampled, extension, center, centroid, sample) \
	{ center, centroid, sample },
#include "tab/ir_interpolate.inl"
};

static const SKDUint32 SKD_DXIL_SAMPLE_MODES = 0
#define SKD(name, text, glsl, spirv, air, sampled, extension, center, centroid, sample) \
	| (SKDUint32)sampled << sample
#include "tab/ir_interpolate.inl"
	;

static const SKDUint8 SKD_DXIL_COMPONENTS[] = {
#define SKD(name, text, kind, bits, ctype, glsl, vec, subgroup, msl, mtl, dxil) dxil,
#include "tab/scalar.inl"
};

static const SKDDXILEnv SKD_DXIL_ENVS[] = {
#define SKD(name, minor, runtime, limits, missing, native) \
	{ \
		SKD_STRING_INIT(name), minor, runtime, limits, SKD_LOWER_FLAGS(SKD_LOWERS_##missing), \
		SKD_LOWER_FLAGS(SKD_LOWERS_##native) \
	},
#include "tab/dxil_environment.inl"
};

static SKDBool skd_dxil_find_env(const SKDGenOptions* options, const SKDDXILEnv** found) {
	const SKDString name = skd_string_length(options->environment) != 0
		? options->environment
		: SKD_STRING("sm6.9");
	for (SKDLength n = SKD_COUNTOF(SKD_DXIL_ENVS), i = 0; i < n; i++) {
		if (skd_string_equal(SKD_DXIL_ENVS[i].name, name)) {
			*found = &SKD_DXIL_ENVS[i];
			return true;
		}
	}
	return false;
}

void skd_gen_dxil_environment(const SKDGenOptions* options, SKDGenEnvironment* environment) {
	const SKDDXILEnv* found = SKD_DXIL_ENVS;
	skd_dxil_find_env(options, &found);
	environment->missing = found->missing;
	environment->native = found->native;
}

static const SKDUint8 SKD_DXIL_REGISTER_COMPONENT_TYPES[] = { 1, 2, 1, 3 };

static const SKDDXILSemantic SKD_DXIL_COLOR = {
	SKD_STRING_INIT("SV_Target"), 64, SKD_DXIL_RENDER_TARGET, 0, 0
};
static const SKDDXILSemantic SKD_DXIL_TEXCOORD = {
	SKD_STRING_INIT("TEXCOORD"), 0, SKD_DXIL_ARBITRARY, 0, 0
};

#define SKD_DXIL_NONE                         0
#define SKD_DXIL_EARLY_DEPTH                  (1ull << 3)
#define SKD_DXIL_RAW_BUFFERS                  (1ull << 4)
#define SKD_DXIL_LOW_PRECISION                (1ull << 5)
#define SKD_DXIL_MSAD                         (1ull << 7)
#define SKD_DXIL_VIEWPORT_AND_RT_ARRAY_INDEX  (1ull << 9)
#define SKD_DXIL_TILED_RESOURCES              (1ull << 12)
#define SKD_DXIL_UAV_LOAD_ADDITIONAL_FORMATS  (1ull << 13)
#define SKD_DXIL_64_UAVS                      (1ull << 15)
#define SKD_DXIL_WAVE_OPS                     (1ull << 19)
#define SKD_DXIL_INT64                        (1ull << 20)
#define SKD_DXIL_NATIVE_LOW_PRECISION         (1ull << 23)
#define SKD_DXIL_ATOMIC_INT64_ON_GROUP_SHARED (1ull << 28)
#define SKD_DXIL_RESOURCE_HEAP                (1ull << 30)
#define SKD_DXIL_SAMPLER_HEAP                 (1ull << 31)
#define SKD_DXIL_RES_MAY_NOT_ALIAS            (1ull << 33)
#define SKD_DXIL_ADVANCED_TEXTURE_OPS         (1ull << 34)
#define SKD_DXIL_WRITEABLE_MSAA_TEXTURES      (1ull << 35)
#define SKD_DXIL_COMPARE_GRAD                 (1ull << 37)
#define SKD_DXIL_COMMAND_INFO                 (1ull << 38)

#define SKD_DXIL_SYSTEM_ROW 24

static const SKDUint32 SKD_DXIL_UNPLACED = 1u << SKD_DXIL_SAMPLE_INDEX | 1u << SKD_DXIL_COVERAGE
	| 1u << SKD_DXIL_DEPTH | 1u << SKD_DXIL_DEPTH_LESS_EQUAL | 1u << SKD_DXIL_DEPTH_GREATER_EQUAL;
static const SKDUint8 SKD_DXIL_NOPERSPECTIVE_CENTROID = 5;

static const struct {
	SKDString function;
	SKDUint64 flags;
	SKDUint16 number;
	SKDUint8  attributes;
} SKD_DXIL_OPS[] = {
#define SKD(name, number, function, attributes, flags) \
	{ SKD_STRING_INIT(function), SKD_DXIL_##flags, number, \
	  SKD_LLVMBC_NOUNWIND | SKD_LLVMBC_##attributes },
#include "tab/dxil_op.inl"
};

static const SKDUint64 SKD_DXIL_FEATURES[][2] = {
	{ SKD_DXIL_LOW_PRECISION, 0x40000 }, { SKD_DXIL_MSAD, 0x40 },
	{ SKD_DXIL_VIEWPORT_AND_RT_ARRAY_INDEX, 0x2000 }, { SKD_DXIL_TILED_RESOURCES, 0x100 },
	{ SKD_DXIL_UAV_LOAD_ADDITIONAL_FORMATS, 0x800 }, { SKD_DXIL_64_UAVS, 0x8 },
	{ SKD_DXIL_WAVE_OPS, 0x4000 }, { SKD_DXIL_INT64, 0x8000 },
	{ SKD_DXIL_ATOMIC_INT64_ON_GROUP_SHARED, 0x800000 }, { SKD_DXIL_RESOURCE_HEAP, 0x2000000 },
	{ SKD_DXIL_SAMPLER_HEAP, 0x4000000 }, { SKD_DXIL_ADVANCED_TEXTURE_OPS, 0x20000000 },
	{ SKD_DXIL_WRITEABLE_MSAA_TEXTURES, 0x40000000 }, { SKD_DXIL_COMPARE_GRAD, 0x80000000 },
	{ SKD_DXIL_COMMAND_INFO, 0x100000000 }
};

enum SKDDXILBarrier {
	SKD_DXIL_UAV_MEMORY          = 1,
	SKD_DXIL_GROUP_SHARED_MEMORY = 2,
	SKD_DXIL_GROUP_SYNC          = 1,
	SKD_DXIL_GROUP_SCOPE         = 2,
	SKD_DXIL_DEVICE_SCOPE        = 4
};

static const SKDLLVMBCAtomic SKD_DXIL_ATOMICS[] = {
	SKD_LLVMBC_ATOMIC_ADD, SKD_LLVMBC_ATOMIC_AND, SKD_LLVMBC_ATOMIC_OR, SKD_LLVMBC_ATOMIC_XOR,
	SKD_LLVMBC_ATOMIC_MIN, SKD_LLVMBC_ATOMIC_MAX, SKD_LLVMBC_ATOMIC_UMIN, SKD_LLVMBC_ATOMIC_UMAX,
	SKD_LLVMBC_ATOMIC_XCHG
};

static const SKDDXILOp SKD_DXIL_SAMPLES[2][5] = {
	{
		SKD_DXIL_OP_TEXTURE_GATHER, SKD_DXIL_OP_SAMPLE_BIAS, SKD_DXIL_OP_SAMPLE_LEVEL,
		SKD_DXIL_OP_SAMPLE_GRAD, SKD_DXIL_OP_SAMPLE
	}, {
		SKD_DXIL_OP_TEXTURE_GATHER_CMP, SKD_DXIL_OP_SAMPLE_CMP_BIAS, SKD_DXIL_OP_SAMPLE_CMP_LEVEL,
		SKD_DXIL_OP_SAMPLE_CMP_GRAD, SKD_DXIL_OP_SAMPLE_CMP
	}
};

#define SKD_DXIL_LAYOUT \
	"e-m:e-p:32:32-i1:32-i8:32-i16:32-i32:32-i64:64-f16:32-f32:32-f64:64-n8:16:32:64"
#define SKD_DXIL_ARGUMENTS 17

#define SKD_DXIL_LAYOUT16 \
	"e-m:e-p:32:32-i1:32-i8:8-i16:16-i32:32-i64:64-f16:16-f32:32-f64:64-n8:16:32:64"


static SKDUint64 skd_dxil_call(SKDDXIL* dxil, SKDDXILOp op, SKDString overload, SKDUint32 result,
                               SKDLLVMBCValues args)
{
	const SKDString dot = skd_string_length(overload) != 0 ? SKD_STRING(".") : SKD_STRING("");
	const SKDString function = SKD_DXIL_OPS[op].function;
	const SKDLength count = skd_slice_length(args);
	SKDUint64 values[SKD_DXIL_ARGUMENTS + 1];
	values[0] = skd_llvmbc_i32(dxil->llvm, SKD_DXIL_OPS[op].number);
	skd_memory_copy(values + 1, skd_slice_data(args), sizeof *values * count);
	const SKDString name = skd_llvmbc_format(dxil->llvm, "dx.op.{}{}{}", function, dot, overload);
	const SKDLLVMBCValues operands = { values, count + 1 };
	const SKDUint32 attributes = SKD_DXIL_OPS[op].attributes;
	dxil->flags |= SKD_DXIL_OPS[op].flags;
	return skd_llvmbc_intrinsic(dxil->llvm, name, result, operands, attributes);
}

static SKDUint32 skd_dxil_named_(SKDDXIL* dxil, SKDString prefix, SKDString overload,
                                 const SKDUint32* fields, SKDLength count)
{
	const SKDString name = skd_llvmbc_format(dxil->llvm, "{}{}", prefix, overload);
	return skd_llvmbc_named_struct(dxil->llvm, name, fields, count);
}

#define skd_dxil_named(dxil, prefix, overload, fields, count) \
	skd_dxil_named_((dxil), SKD_STRING(prefix), (overload), (fields), (count))

static SKDUint64 skd_dxil_lane(SKDLLVMBCGen* gen, SKDUint32 lane, SKDUint64 value, SKDUint32 lanes,
                               SKDUint32 i)
{
	return lanes > 1 ? skd_llvmbc_extract_element(gen, lane, value, i) : value;
}

static void skd_dxil_scalarize(SKDLLVMBCGen* gen, SKDUint32 lane, SKDUint64 value, SKDUint32 lanes,
                               SKDUint64 undef, SKDUint64* out, SKDUint32 count)
{
	for (SKDUint32 i = 0; i < count; i++) {
		out[i] = i < lanes ? skd_dxil_lane(gen, lane, value, lanes, i) : undef;
	}
}

static SKDUint64 skd_dxil_annotate(SKDDXIL* dxil, SKDUint64 handle, const SKDDXILResource* view) {
	SKDLLVMBCGen* const gen = dxil->llvm;
	const SKDUint32 i32 = skd_llvmbc_int(gen, 32);
	const SKDUint32 fields[2] = { i32, i32 };
	const SKDString none = SKD_STRING("");
	const SKDUint32 props = skd_dxil_named(dxil, "dx.types.ResourceProperties", none, fields, 2);
	const SKDUint64 kind = skd_llvmbc_i32(gen, view->basic);
	const SKDUint64 detail = skd_llvmbc_i32(gen, view->extra);
	const SKDUint64 traits[2] = { kind, detail };
	const SKDLLVMBCValues members = { traits, 2 };
	const SKDUint64 args[2] = { handle, skd_llvmbc_constant_aggregate(gen, props, members) };
	const SKDLLVMBCValues values = { args, 2 };
	return skd_dxil_call(dxil, SKD_DXIL_OP_ANNOTATE_HANDLE, none, dxil->handle_type, values);
}

static SKDUint64 skd_dxil_heap_handle(SKDDXIL* dxil, const SKDIRInst* inst, SKDBool sampler,
                                      const SKDDXILResource* view)
{
	SKDLLVMBCGen* const gen = dxil->llvm;
	const SKDDXILOp op = SKD_DXIL_OP_CREATE_HANDLE_FROM_HEAP;
	const SKDUint64 value = skd_llvmbc_value(gen, inst, 0);
	const SKDUint32 i32 = skd_llvmbc_int(gen, 32);
	SKDUint32 lane;
	if (sampler) {
		lane = 2;
		dxil->flags |= SKD_DXIL_SAMPLER_HEAP;
	} else {
		lane = 0;
		dxil->flags |= SKD_DXIL_RESOURCE_HEAP;
	}
	const SKDUint64 index = skd_llvmbc_extract_element(gen, i32, value, lane);
	const SKDUint64 sampler_heap = skd_llvmbc_constant_int(gen, 1, sampler);
	const SKDBool marked = skd_bitset_test(&dxil->nonuniform, skd_ir_index(inst, 0));
	const SKDUint64 non_uniform = skd_llvmbc_constant_int(gen, 1, marked);
	const SKDUint64 args[3] = { index, sampler_heap, non_uniform };
	const SKDLLVMBCValues values = { args, 3 };
	const SKDUint64 handle = skd_dxil_call(dxil, op, SKD_STRING(""), dxil->handle_type, values);
	return skd_dxil_annotate(dxil, handle, view);
}

static SKDUint32 skd_dxil_register(SKDDXIL* dxil, SKDUint32 number, const SKDDXILResource* view,
                                   SKDUint8 space)
{
	SKDDXILResource resource = *view;
	resource.number = number;
	resource.space = space;
	resource.type = skd_llvmbc_pointer(dxil->llvm, view->type, 0);
	resource.id = dxil->ids[resource.resource_class]++;
	skd_vec_push(dxil->base.ctx, dxil->resources, resource);
	return (SKDUint32)skd_vec_length(dxil->resources);
}

static SKDUint64 skd_dxil_handle(SKDDXIL* dxil, SKDUint32 id) {
	SKDLLVMBCGen* const gen = dxil->llvm;
	const SKDString none = SKD_STRING("");
	const SKDUint32 i32 = skd_llvmbc_int(gen, 32);
	const SKDUint32 fields[4] = { i32, i32, i32, skd_llvmbc_int(gen, 8) };
	const SKDDXILOp op = SKD_DXIL_OP_CREATE_HANDLE_FROM_BINDING;
	const SKDDXILResource* const resource = &dxil->resources[id - 1];
	const SKDUint32 bind = skd_dxil_named(dxil, "dx.types.ResBind", none, fields, 4);
	const SKDUint64 number = skd_llvmbc_i32(gen, resource->number);
	const SKDUint64 space_id = skd_llvmbc_i32(gen, resource->space);
	const SKDUint64 class_id = skd_llvmbc_i8(gen, resource->resource_class);
	const SKDUint64 range[4] = { number, number, space_id, class_id };
	const SKDLLVMBCValues bounds = { range, 4 };
	const SKDUint64 binding = skd_llvmbc_constant_aggregate(gen, bind, bounds);
	const SKDUint64 non_uniform = skd_llvmbc_constant_int(gen, 1, 0);
	const SKDUint64 args[3] = { binding, number, non_uniform };
	const SKDLLVMBCValues values = { args, 3 };
	const SKDUint64 handle = skd_dxil_call(dxil, op, none, dxil->handle_type, values);
	return skd_dxil_annotate(dxil, handle, resource);
}

static SKDUint64 skd_dxil_binding_handle(SKDDXIL* dxil, SKDUint32* ids, SKDUint32 global,
                                         const SKDDXILResource* view, SKDUint8 space)
{
	const SKDIRBinding binding = skd_slice_load(dxil->base.module->globals, global)->binding;
	if (!ids[global]) {
		const SKDUint32 number = (SKDUint32)skd_ir_bind_register(dxil->counts, binding);
		ids[global] = skd_dxil_register(dxil, number, view, space);
	}
	return skd_dxil_handle(dxil, ids[global]);
}

static void skd_dxil_check_layout(SKDDXIL* dxil, const SKDType* type) {
	static const SKDUint32 KINDS = 1u << SKD_TYPE_KIND_SCALAR | 1u << SKD_TYPE_KIND_VECTOR
		| 1u << SKD_TYPE_KIND_MATRIX | 1u << SKD_TYPE_KIND_ARRAY | 1u << SKD_TYPE_KIND_TABLE
		| 1u << SKD_TYPE_KIND_STRUCT | 1u << SKD_TYPE_KIND_ENUM | 1u << SKD_TYPE_KIND_DOMAIN
		| 1u << SKD_TYPE_KIND_IMAGE | 1u << SKD_TYPE_KIND_SAMPLER;
	if ((skd_type_kind_mask(type) & ~KINDS) || (skd_type_widths(type) & 8)) {
		skd_dxil_fail(dxil, "the DXIL target cannot lay out '{}' in a buffer yet", type);
	}
}

static SKDBool skd_dxil_in_rows(SKDContext* ctx, SKDTable* seen, const SKDType* type, SKDUint64 at);

static SKDBool skd_dxil_members_in_rows(SKDContext* ctx, SKDTable* seen, const SKDType* type,
                                        SKDUint64 at)
{
	for (SKDLength n = skd_type_length(type), i = 0; i < n; i++) {
		const SKDUint64 offset = at + skd_layout_offset(type, i);
		if (!skd_dxil_in_rows(ctx, seen, skd_type_member(type, i), offset)) {
			return false;
		}
	}
	return true;
}

static SKDBool skd_dxil_elements_in_rows(SKDContext* ctx, SKDTable* seen, const SKDType* type,
                                         SKDUint64 at)
{
	const SKDUint64 stride = skd_layout_stride(type);
	const SKDType* const part = skd_type_member(type, 0);
	for (SKDUint64 n = SKD_MIN(skd_type_length(type), 16), i = 0; i < n; i++) {
		if (!skd_dxil_in_rows(ctx, seen, part, at + i * stride)) {
			return false;
		}
	}
	return true;
}

static SKDBool skd_dxil_in_rows(SKDContext* ctx, SKDTable* seen, const SKDType* type, SKDUint64 at)
{
	type = skd_type_underlying(type);
	const SKDUint64 row = at % 16;
	const SKDUint64 key = skd_hash_u64(skd_hash_key(type), row);
	const SKDBool leaf = type->kind != SKD_TYPE_KIND_STRUCT && type->kind != SKD_TYPE_KIND_MATRIX
	                  && !skd_type_elem(type);
	SKDUint32 found = 0;
	if (leaf) {
		const SKDUint64 size = type->size;
		return size > 16 ? row == 0 : row + size <= 16;
	} else if (skd_table_find_key(seen, key, &found)) {
		return found != 0;
	}
	const SKDBool fits = type->kind == SKD_TYPE_KIND_STRUCT
		? skd_dxil_members_in_rows(ctx, seen, type, at)
		: skd_dxil_elements_in_rows(ctx, seen, type, at);
	skd_table_insert(ctx, seen, key, fits);
	return fits;
}

static SKDBool skd_dxil_fits_rows(SKDDXIL* dxil, const SKDType* type, SKDUint64 at) {
	return skd_gen_buffer_layout(type) != SKD_LAYOUT_SCALAR
	    || skd_dxil_in_rows(dxil->base.ctx, &dxil->rows, type, at);
}

static SKDDXILResource skd_dxil_constants(SKDDXIL* dxil, SKDString name, SKDUint32 body,
                                          SKDUint64 size)
{
	SKDDXILResource view;
	skd_memory_fill(&view, 0, sizeof view);
	view.resource_class = SKD_DXIL_CBV;
	view.kind = 13;
	view.size = (SKDUint32)size;
	view.basic = 13;
	view.extra = view.size;
	view.type = skd_llvmbc_named_struct(dxil->llvm, name, &body, 1);
	return view;
}

static SKDUint64 skd_dxil_resource(SKDDXIL* dxil, SKDUint32 index) {
	SKDLLVMBCGen* const gen = dxil->llvm;
	const SKDIRGlobal* const global = skd_slice_load(dxil->base.module->globals, index);
	const SKDType* const target = global->symbol.type;
	const SKDBool constant = global->binding.kind == SKD_IR_BIND_CONSTANT;
	SKDDXILResource view;
	skd_dxil_check_layout(dxil, target);
	if (constant && !skd_dxil_fits_rows(dxil, target, 0)) {
		return skd_dxil_fail(dxil,
			"DXIL has no constant buffer for '{}' with a field across a 16-byte row", target);
	}
	if (constant) {
		const SKDUint32 body = skd_llvmbc_lower(gen, target);
		const SKDString name = skd_llvmbc_format(gen, "Constants{}", global->binding.number);
		view = skd_dxil_constants(dxil, name, body, target->size);
	} else {
		const SKDUint32 i32 = skd_llvmbc_int(gen, 32);
		skd_memory_fill(&view, 0, sizeof view);
		view.resource_class = SKD_DXIL_UAV;
		view.kind = 11;
		view.basic = 11 | 1 << 12;
		view.type = skd_dxil_named(dxil, "struct.RWByteAddressBuffer", SKD_STRING(""), &i32, 1);
		dxil->flags |= SKD_DXIL_RAW_BUFFERS | SKD_DXIL_RES_MAY_NOT_ALIAS;
	}
	return skd_dxil_binding_handle(dxil, dxil->resource_of, index, &view, 0);
}

static SKDUint32 skd_dxil_element(SKDDXIL* dxil, SKDBool output, const SKDDXILSemantic* semantic,
                                  SKDUint32 index, const SKDType* type)
{
	SKDDXILElement** const list = output ? &dxil->outputs : &dxil->inputs;
	const SKDScalarType scalar = skd_type_scalar_of(type);
	const SKDBool numbered = semantic->kind == SKD_DXIL_ARBITRARY
	                      || semantic->kind == SKD_DXIL_RENDER_TARGET;
	const SKDUint32 row = numbered ? index : SKD_DXIL_SYSTEM_ROW + semantic->row + index;
	if (!skd_type_is_lane(type)) {
		skd_dxil_fail(dxil, "the DXIL target cannot pass '{}' between stages yet", type);
	} else if (scalar.bits != 32) {
		skd_dxil_fail(dxil, "the DXIL target passes only 32-bit values between stages");
	} else if (numbered && row >= SKD_DXIL_SYSTEM_ROW) {
		skd_dxil_fail(dxil, "the DXIL target passes locations in 0..<{}, not {}",
			(SKDUint64)SKD_DXIL_SYSTEM_ROW, (SKDUint64)row);
	}
	const SKDBool placed = !(SKD_DXIL_UNPLACED >> semantic->kind & 1u);
	const SKDDXILElement element = {
		semantic->name, index, placed ? row : 0xffffffffu, semantic->system,
		semantic->kind, SKD_DXIL_COMPONENTS[skd_type_scalar_row(scalar)],
		SKD_DXIL_REGISTER_COMPONENT_TYPES[scalar.kind], semantic->interpolate,
		(SKDUint8)skd_type_lanes(type), 0, 0
	};
	skd_vec_push(dxil->base.ctx, *list, element);
	return (SKDUint32)skd_vec_length(*list) - 1;
}

static SKDUint64 skd_dxil_load_input(SKDDXIL* dxil, SKDUint32 id, const SKDType* type) {
	SKDLLVMBCGen* const gen = dxil->llvm;
	const SKDUint32 columns = dxil->inputs[id].columns;
	const SKDScalarType scalar = skd_type_scalar_of(type);
	const SKDBool logical = scalar.kind == SKD_SCALAR_KIND_BOOL;
	const SKDScalarType loaded = logical ? SKD_TYPE_U32_.scalar : scalar;
	const SKDUint32 i32 = skd_llvmbc_int(gen, 32);
	SKDUint8 text[8];
	const SKDString overload = skd_llvmbc_overload(text, loaded, 1);
	const SKDUint32 lane = skd_llvmbc_scalar(gen, loaded);
	SKDUint64 parts[4];
	for (SKDUint32 c = 0; c < columns; c++) {
		const SKDUint64 element = skd_llvmbc_i32(gen, id);
		const SKDUint64 row = skd_llvmbc_i32(gen, 0);
		const SKDUint64 column = skd_llvmbc_i8(gen, c);
		const SKDUint64 vertex = skd_llvmbc_constant_undef(gen, i32);
		const SKDUint64 args[4] = { element, row, column, vertex };
		const SKDLLVMBCValues values = { args, 4 };
		const SKDUint64 part = skd_dxil_call(dxil, SKD_DXIL_OP_LOAD_INPUT, overload, lane, values);
		parts[c] = logical ? skd_llvmbc_is_not_null(gen, part) : part;
	}
	const SKDUint32 lowered = skd_llvmbc_lower(gen, type);
	return skd_llvmbc_build_vector(gen, lowered, skd_agg(SKDLLVMBCValues){ parts, columns });
}

static SKDUint64 skd_dxil_context(SKDDXIL* dxil, SKDIRContext context, const SKDType* type) {
	SKDLLVMBCGen* const gen = dxil->llvm;
	const SKDDXILOp op = SKD_DXIL_CONTEXTS[context].op;
	const SKDBool bounded = skd_ir_depth(dxil->base.entry) != SKD_IR_DEPTH_ANY;
	const SKDType* const loaded = skd_type_is_float(type) ? type : &SKD_TYPE_U32;
	SKDDXILSemantic semantic = SKD_DXIL_CONTEXTS[context].semantic;
	const SKDBool input = skd_string_length(semantic.name) != 0;
	if (context == SKD_IR_CONTEXT_FRAGCOORD && bounded) {
		semantic.interpolate = SKD_DXIL_NOPERSPECTIVE_CENTROID;
	}
	if (op == SKD_DXIL_OP_NONE && !input) {
		const SKDString name = skd_ir_context_row(context)->name;
		return skd_dxil_fail(dxil, "the DXIL target does not have '{}'", name);
	} else if (input && !dxil->context_inputs[context]) {
		dxil->context_inputs[context] = skd_dxil_element(dxil, false, &semantic, 0, loaded) + 1;
	}
	if (op != SKD_DXIL_OP_NONE) {
		const SKDUint32 lanes = skd_type_lanes(type);
		const SKDUint32 i32 = skd_llvmbc_int(gen, 32);
		SKDUint64 parts[3];
		for (SKDUint32 c = 0; c < lanes; c++) {
			const SKDUint64 lane = skd_llvmbc_i32(gen, c);
			const SKDLLVMBCValues values = { &lane, lanes > 1 };
			parts[c] = skd_dxil_call(dxil, op, SKD_STRING(""), i32, values);
		}
		const SKDUint32 lowered = skd_llvmbc_lower(gen, type);
		return skd_llvmbc_build_vector(gen, lowered, skd_agg(SKDLLVMBCValues){ parts, lanes });
	}
	return skd_dxil_load_input(dxil, dxil->context_inputs[context] - 1, type);
}

static SKDUint64 skd_dxil_lower_argument(void* udata, SKDIRBinding binding, const SKDType* type,
                                         SKDIRValue value)
{
	SKDDXIL* const dxil = (SKDDXIL*)udata;
	if (binding.kind == SKD_IR_BIND_CONTEXT) {
		return skd_dxil_context(dxil, (SKDIRContext)binding.number, type);
	}
	SKDDXILSemantic semantic = SKD_DXIL_TEXCOORD;
	semantic.interpolate = binding.kind == SKD_IR_BIND_ATTRIBUTE
		? 0
		: SKD_DXIL_INTERPOLATIONS[binding.interpolate][binding.sampling];
	const SKDUint32 id = skd_dxil_element(dxil, false, &semantic, binding.number, type);
	dxil->values[value].input = id + 1;
	return skd_dxil_load_input(dxil, id, type);
}

static SKDUint64 skd_dxil_lower_return(void* udata, const SKDIRInst* inst) {
	SKDDXIL* const dxil = (SKDDXIL*)udata;
	SKDLLVMBCGen* const gen = dxil->llvm;
	const SKDType* const out_type = skd_llvmbc_operand_type(gen, inst, 0);
	const SKDUint64 value = skd_llvmbc_value(gen, inst, 0);
	for (SKDLength n = skd_vec_length(dxil->outputs), i = 0; i < n; i++) {
		const SKDDXILElement* const element = &dxil->outputs[i];
		const SKDType* const field = skd_type_member(out_type, element->field);
		const SKDBool array = field->kind == SKD_TYPE_KIND_ARRAY;
		const SKDScalarType scalar = skd_type_scalar_of(array ? skd_type_elem(field) : field);
		const SKDUint32 lane = skd_llvmbc_scalar(gen, scalar);
		SKDUint8 text[8];
		const SKDString overload = skd_llvmbc_overload(text, scalar, 1);
		const SKDUint32 lowered = skd_llvmbc_lower(gen, field);
		const SKDUint64 part = skd_llvmbc_extract_value(gen, lowered, value, element->field);
		for (SKDUint32 c = 0; c < element->columns; c++) {
			const SKDUint64 at = skd_llvmbc_i32(gen, i);
			const SKDUint64 row = skd_llvmbc_i32(gen, 0);
			const SKDUint64 column = skd_llvmbc_i8(gen, c);
			const SKDUint64 stored = array
				? skd_llvmbc_extract_value(gen, lane, part, element->lane + c)
				: skd_dxil_lane(gen, lane, part, element->columns, c);
			const SKDUint64 args[4] = { at, row, column, stored };
			const SKDLLVMBCValues values = { args, 4 };
			skd_dxil_call(dxil, SKD_DXIL_OP_STORE_OUTPUT, overload, 0, values);
		}
	}
	return skd_llvmbc_ret_void(gen);
}

static SKDUint64 skd_dxil_raw_buffer(SKDDXIL* dxil, SKDUint64 handle, SKDUint64 offset,
                                     SKDScalarType scalar, SKDUint32 lanes, SKDUint64 stored)
{
	SKDLLVMBCGen* const gen = dxil->llvm;
	const SKDUint32 lane = skd_llvmbc_scalar(gen, scalar);
	const SKDUint32 i32 = skd_llvmbc_int(gen, 32);
	const SKDUint32 value = skd_llvmbc_vector(gen, lanes, lane);
	SKDUint8 text[8];
	const SKDString overload = skd_llvmbc_overload(text, scalar, lanes);
	const SKDUint64 align = skd_llvmbc_i32(gen, scalar.bits / 8);
	const SKDUint64 undef = skd_llvmbc_constant_undef(gen, i32);
	SKDUint64 loaded;
	if (lanes > 1 && stored) {
		const SKDUint64 args[5] = { handle, offset, undef, stored, align };
		const SKDLLVMBCValues values = { args, 5 };
		return skd_dxil_call(dxil, SKD_DXIL_OP_RAW_BUFFER_VECTOR_STORE, overload, 0, values);
	} else if (lanes > 1) {
		const SKDUint32 fields[2] = { value, i32 };
		const SKDUint32 ret = skd_dxil_named(dxil, "dx.types.ResRet.", overload, fields, 2);
		const SKDUint64 args[4] = { handle, offset, undef, align };
		const SKDLLVMBCValues values = { args, 4 };
		loaded = skd_dxil_call(dxil, SKD_DXIL_OP_RAW_BUFFER_VECTOR_LOAD, overload, ret, values);
	} else if (stored) {
		const SKDUint64 none = skd_llvmbc_constant_undef(gen, lane);
		const SKDUint64 mask = skd_llvmbc_i8(gen, 1);
		const SKDUint64 args[9] = { handle, offset, undef, stored, none, none, none, mask, align };
		const SKDLLVMBCValues values = { args, 9 };
		return skd_dxil_call(dxil, SKD_DXIL_OP_RAW_BUFFER_STORE, overload, 0, values);
	} else {
		const SKDUint64 mask = skd_llvmbc_i8(gen, 1);
		const SKDUint32 fields[5] = { lane, lane, lane, lane, i32 };
		const SKDUint32 ret = skd_dxil_named(dxil, "dx.types.ResRet.", overload, fields, 5);
		const SKDUint64 args[5] = { handle, offset, undef, mask, align };
		const SKDLLVMBCValues values = { args, 5 };
		loaded = skd_dxil_call(dxil, SKD_DXIL_OP_RAW_BUFFER_LOAD, overload, ret, values);
	}
	return skd_llvmbc_extract_value(gen, value, loaded, 0);
}

static SKDUint64 skd_dxil_extract_lanes(SKDDXIL* dxil, SKDUint32 lane, SKDUint64 aggregate,
                                        SKDUint32 first, SKDUint32 lanes)
{
	SKDLLVMBCGen* const gen = dxil->llvm;
	SKDUint64 parts[4];
	for (SKDUint32 i = 0; i < lanes; i++) {
		parts[i] = skd_llvmbc_extract_value(gen, lane, aggregate, first + i);
	}
	const SKDUint32 vector = skd_llvmbc_vector(gen, lanes, lane);
	return skd_llvmbc_build_vector(gen, vector, skd_agg(SKDLLVMBCValues){ parts, lanes });
}

static SKDUint32 skd_dxil_cbuffer_row(SKDDXIL* dxil, SKDUint64 handle, SKDUint64 row,
                                      SKDUint32 column, SKDScalarType scalar, SKDUint32 lanes,
                                      SKDUint64* parts)
{
	SKDLLVMBCGen* const gen = dxil->llvm;
	const SKDUint32 lane = skd_llvmbc_scalar(gen, scalar);
	const SKDUint32 width = 128 / scalar.bits;
	const SKDUint32 fields[8] = { lane, lane, lane, lane, lane, lane, lane, lane };
	const SKDUint64 args[2] = { handle, row };
	const SKDLLVMBCValues values = { args, 2 };
	SKDUint8 text[8];
	const SKDString overload = skd_llvmbc_overload(text, scalar, 1);
	const SKDLength length = skd_string_length(overload);
	text[length] = '.';
	text[length + 1] = '8';
	const SKDString kind = skd_string_make(text, length + (scalar.bits == 16 ? 2 : 0));
	const SKDUint32 ret = skd_dxil_named(dxil, "dx.types.CBufRet.", kind, fields, width);
	const SKDDXILOp op = SKD_DXIL_OP_CBUFFER_LOAD_LEGACY;
	const SKDUint64 loaded = skd_dxil_call(dxil, op, overload, ret, values);
	const SKDUint32 n_lanes = SKD_MIN(lanes, width - column);
	for (SKDUint32 i = 0; i < n_lanes; i++) {
		parts[i] = skd_llvmbc_extract_value(gen, lane, loaded, column + i);
	}
	return n_lanes;
}

static SKDUint64 skd_dxil_cbuffer_load(SKDDXIL* dxil, SKDUint64 handle, SKDUint64 rows,
                                       SKDUint64 first, SKDUint32 column, SKDScalarType scalar,
                                       SKDUint32 lanes)
{
	SKDLLVMBCGen* const gen = dxil->llvm;
	SKDUint64 parts[8];
	for (SKDUint32 done = 0; done < lanes; column = 0) {
		const SKDUint64 row = skd_llvmbc_index_add(gen, rows, first++);
		done += skd_dxil_cbuffer_row(dxil, handle, row, column, scalar, lanes - done, parts + done);
	}
	const SKDUint32 vector = skd_llvmbc_vector(gen, lanes, skd_llvmbc_scalar(gen, scalar));
	return skd_llvmbc_build_vector(gen, vector, skd_agg(SKDLLVMBCValues){ parts, lanes });
}

static SKDDXILResource* skd_dxil_buffer_resource(SKDDXIL* dxil, const SKDLLVMBCAddress* address) {
	return &dxil->resources[dxil->resource_of[address->global] - 1];
}

static SKDUint64 skd_dxil_lower_buffer(void* udata, const SKDLLVMBCAddress* address,
                                       SKDUint64 offset, SKDScalarType scalar, SKDUint32 lanes,
                                       SKDUint64 stored)
{
	SKDDXIL* const dxil = (SKDDXIL*)udata;
	SKDLLVMBCGen* const gen = dxil->llvm;
	if (skd_dxil_buffer_resource(dxil, address)->resource_class != SKD_DXIL_CBV) {
		const SKDUint64 byte = skd_llvmbc_index_add(gen, address->dynamic, offset);
		return skd_dxil_raw_buffer(dxil, address->base, byte, scalar, lanes, stored);
	} else if (address->dynamic && address->align < 16) {
		const SKDUint64 byte = skd_llvmbc_index_add(gen, address->dynamic, offset);
		const SKDUint64 row = skd_llvmbc_op(gen, SKD_IR_USHR, byte, skd_llvmbc_i32(gen, 4));
		const SKDUint32 width = 128 / scalar.bits;
		const SKDUint64 loaded = skd_dxil_cbuffer_load(dxil, address->base, row, 0, 0, scalar, width);
		const SKDUint64 inside = skd_llvmbc_op(gen, SKD_IR_BAND, byte, skd_llvmbc_i32(gen, 15));
		const SKDUint64 bytes = skd_llvmbc_i32(gen, skd_ctz(scalar.bits / 8));
		const SKDUint64 lane = skd_llvmbc_op(gen, SKD_IR_USHR, inside, bytes);
		return skd_llvmbc_extract_element_at(gen, skd_llvmbc_scalar(gen, scalar), loaded, lane);
	}
	const SKDUint64 rows = address->dynamic
		? skd_llvmbc_op(gen, SKD_IR_USHR, address->dynamic, skd_llvmbc_i32(gen, 4))
		: 0;
	const SKDUint32 slot = offset % 16 / (scalar.bits / 8);
	return skd_dxil_cbuffer_load(dxil, address->base, rows, offset / 16, slot, scalar, lanes);
}

static SKDUint64 skd_dxil_heap_base(SKDDXIL* dxil, SKDIRValue value, SKDUint32 index) {
	SKDLLVMBCGen* const gen = dxil->llvm;
	const SKDIRGlobal* const global = skd_slice_load(dxil->base.module->globals, index);
	const SKDUint32 i32 = skd_llvmbc_int(gen, 32);
	const SKDString name = skd_llvmbc_format(gen, "Heap{}", global->binding.number);
	const SKDDXILResource view = skd_dxil_constants(dxil, name, i32, 4);
	const SKDUint64 handle = skd_dxil_binding_handle(dxil, dxil->resource_of, index, &view, 0);
	dxil->values[value].heap = true;
	return skd_dxil_cbuffer_load(dxil, handle, 0, 0, 0, SKD_TYPE_U32_.scalar, 1);
}

static SKDUint64 skd_dxil_immediate(SKDDXIL* dxil, SKDUint32 global) {
	SKDContext* const ctx = dxil->base.ctx;
	SKDLLVMBCGen* const gen = dxil->llvm;
	if (!dxil->immediates) {
		SKDVec(SKDIRImmediate) members = skd_acquire_scratch_vec(ctx, SKDIRImmediate, 8);
		skd_ir_immediates(dxil->base.module, ctx, &members);
		for skd_vec_each(const SKDIRImmediate, member, members) {
			skd_dxil_check_layout(dxil, member->type);
			if (!skd_dxil_fits_rows(dxil, member->type, member->offset)) {
				skd_dxil_fail(dxil, "DXIL has no root constants for '{}' across a 16-byte row",
					member->type);
			}
		}
		const SKDIRImmediate last = skd_vec_last(members);
		const SKDUint64 size = last.offset + last.type->size;
		const SKDUint32 body = skd_llvmbc_array(gen, (size + 3) / 4, skd_llvmbc_int(gen, 32));
		const SKDDXILResource view = skd_dxil_constants(dxil, SKD_STRING("Immediates"), body, size);
		skd_release_scratch_vec(ctx, members);
		dxil->immediates = skd_dxil_register(dxil, 0, &view, 0);
	}
	dxil->resource_of[global] = dxil->immediates;
	return skd_dxil_handle(dxil, dxil->immediates);
}

static SKDUint64 skd_dxil_bind(void* udata, SKDUint32 global, const SKDType* type, SKDIRValue value)
{
	SKDDXIL* const dxil = (SKDDXIL*)udata;
	const SKDIRBinding binding = skd_slice_load(dxil->base.module->globals, global)->binding;
	if (binding.kind == SKD_IR_BIND_HEAP) {
		return skd_dxil_heap_base(dxil, value, global);
	} else if (binding.kind == SKD_IR_BIND_IMMEDIATE) {
		return skd_dxil_immediate(dxil, global);
	} else if (!skd_ir_bind_is_buffer((SKDIRBind)binding.kind)) {
		if (binding.kind == SKD_IR_BIND_IMAGE) {
			skd_gen_check_format(&dxil->base, skd_ir_bind_format(binding), SKD_IR_FORMAT_DXIL,
				SKD_STRING("DXIL"), false, SKD_STATUS_GEN);
		}
		if (type->kind == SKD_TYPE_KIND_SAMPLER) {
			dxil->values[value].sampler = global + 1;
		} else {
			dxil->values[value].image = global + 1;
			dxil->values[value].sampler = skd_type_is_sampled(type) ? global + 1 : 0;
		}
		return skd_llvmbc_constant_undef(dxil->llvm, skd_llvmbc_lower(dxil->llvm, type));
	}
	return skd_dxil_resource(dxil, global);
}

static SKDBool skd_dxil_is_bound(const SKDDXILValue* record) {
	return record->image || record->sampler;
}

static SKDUint64 skd_dxil_memory(SKDDXIL* dxil, const SKDIRInst* inst) {
	SKDLLVMBCGen* const gen = dxil->llvm;
	const SKDBool store = skd_ir_opcode(inst) == SKD_IR_STORE;
	const SKDType* const target = skd_type_nonref(skd_llvmbc_operand_type(gen, inst, 0));
	if (dxil->values[skd_ir_index(inst, 0)].heap) {
		return skd_dxil_fail(dxil, "the DXIL target cannot use '{}' from a heap whole yet", target);
	} else if (store && skd_type_is_handle(target) && skd_llvmbc_address(gen, inst, 0)
	        && skd_dxil_is_bound(&dxil->values[skd_ir_index(inst, 1)]))
	{
		return skd_dxil_fail(dxil, "'{}' is bound to the entry point and has no handle to store",
			target);
	}
	return 0;
}

static SKDUint64 skd_dxil_image_handle(SKDDXIL* dxil, const SKDIRInst* inst, const SKDType* type) {
	static const SKDUint8 KINDS[7][2][2] = {
		{ { 0, 0 }, { 0, 0 } }, { { 1, 1 }, { 6, 6 } }, { { 2, 3 }, { 7, 8 } }, { { 4, 4 }, { 4, 4 } },
		{ { 0, 0 }, { 0, 0 } }, { { 0, 0 }, { 0, 0 } }, { { 5, 5 }, { 9, 9 } }
	};
	SKDLLVMBCGen* const gen = dxil->llvm;
	const SKDDXILValue* const record = &dxil->values[skd_ir_index(inst, 0)];
	const SKDTypeImage* const img = skd_type_as_image(type);
	const SKDBool storage = skd_type_is_image(type);
	const SKDBool ms = skd_type_is_multisampled(img);
	const SKDScalarType texel = skd_type_texel(type);
	const SKDUint32 field = skd_llvmbc_vector(gen, 4, skd_llvmbc_scalar(gen, texel));
	SKDString prefix;
	SKDDXILResource view;
	SKDUint8 text[8];
	skd_memory_fill(&view, 0, sizeof view);
	if (storage) {
		prefix = SKD_STRING("RW");
		view.resource_class = SKD_DXIL_UAV;
		dxil->flags |= SKD_DXIL_RES_MAY_NOT_ALIAS;
		dxil->flags |= ms ? SKD_DXIL_WRITEABLE_MSAA_TEXTURES : 0;
	} else {
		prefix = SKD_STRING("");
		view.resource_class = SKD_DXIL_SRV;
	}
	view.kind = KINDS[img->dimensions][skd_type_is_layered(img)][ms];
	view.samples = ms ? (SKDUint8)skd_type_samples(type) : 0;
	view.component = SKD_DXIL_COMPONENTS[skd_type_scalar_row(texel)];
	view.basic = view.kind | (SKDUint32)storage << 12;
	view.extra = view.component | 4u << 8 | (SKDUint32)view.samples << 16;
	const SKDString overload = skd_llvmbc_overload(text, texel, 1);
	const SKDString name =
		skd_llvmbc_format(gen, "class.{}Texture{}.{}.{}", prefix, view.kind, overload, view.samples);
	view.type = skd_llvmbc_named_struct(gen, name, &field, 1);
	if (record->image) {
		return skd_dxil_binding_handle(dxil, dxil->resource_of, record->image - 1, &view, 1);
	}
	return skd_dxil_heap_handle(dxil, inst, false, &view);
}

static SKDUint64 skd_dxil_sampler_handle(SKDDXIL* dxil, const SKDIRInst* inst, SKDBool compares) {
	SKDLLVMBCGen* const gen = dxil->llvm;
	const SKDDXILValue* const record = &dxil->values[skd_ir_index(inst, 0)];
	const SKDUint32 i32 = skd_llvmbc_int(gen, 32);
	const SKDString name = compares
		? SKD_STRING("struct.SamplerComparisonState")
		: SKD_STRING("struct.SamplerState");
	SKDDXILResource view;
	skd_memory_fill(&view, 0, sizeof view);
	view.resource_class = SKD_DXIL_SAMPLER;
	view.kind = compares;
	view.basic = 14 | (SKDUint32)compares << 15;
	view.type = skd_llvmbc_named_struct(gen, name, &i32, 1);
	if (!record->sampler) {
		return skd_dxil_heap_handle(dxil, inst, true, &view);
	}
	const SKDUint32 global = record->sampler - 1;
	const SKDIRGlobal* const bound = skd_slice_load(dxil->base.module->globals, global);
	return bound->binding.kind == SKD_IR_BIND_SAMPLER
		? skd_dxil_binding_handle(dxil, dxil->resource_of, global, &view, 2)
		: skd_dxil_binding_handle(dxil, dxil->sampler_of, global, &view, 1);
}

static SKDUint64 skd_dxil_query(SKDDXIL* dxil, const SKDIRInst* inst) {
	SKDLLVMBCGen* const gen = dxil->llvm;
	const SKDType* const type = skd_llvmbc_operand_type(gen, inst, 0);
	const SKDUint32 lanes = skd_type_lanes(skd_llvmbc_result_type(gen, inst));
	const SKDUint32 i32 = skd_llvmbc_int(gen, 32);
	const SKDUint32 fields[4] = { i32, i32, i32, i32 };
	const SKDString none = SKD_STRING("");
	const SKDUint32 sizes = skd_dxil_named(dxil, "dx.types.Dimensions", none, fields, 4);
	const SKDUint64 fallback = skd_type_is_multisampled(type)
		? skd_llvmbc_constant_undef(gen, i32)
		: skd_llvmbc_i32(gen, 0);
	const SKDUint64 level = skd_slice_length(skd_ir_operands(inst)) == 2
		? skd_llvmbc_index_value(gen, inst, 1, 32)
		: fallback;
	const SKDUint64 args[2] = { skd_dxil_image_handle(dxil, inst, type), level };
	const SKDLLVMBCValues values = { args, 2 };
	const SKDUint64 dimensions = skd_dxil_call(dxil, SKD_DXIL_OP_GET_DIMENSIONS, none, sizes, values);
	const SKDUint32 first = skd_ir_opcode(inst) == SKD_IR_QUERYSIZE ? 0 : 3;
	return skd_dxil_extract_lanes(dxil, i32, dimensions, first, lanes);
}

static void skd_dxil_coordinates(SKDDXIL* dxil, const SKDType* type, SKDUint64 position,
                                 SKDUint64 undef, SKDUint64* at)
{
	const SKDUint32 i32 = skd_llvmbc_int(dxil->llvm, 32);
	const SKDUint32 lanes = skd_type_coordinates(type) + skd_type_is_layered(type);
	skd_dxil_scalarize(dxil->llvm, i32, position, lanes, undef, at, 3);
}

static SKDUint64 skd_dxil_texel(SKDDXIL* dxil, const SKDIRInst* inst) {
	SKDLLVMBCGen* const gen = dxil->llvm;
	const SKDLength count = skd_slice_length(skd_ir_operands(inst));
	const SKDType* const type = skd_llvmbc_operand_type(gen, inst, 0);
	const SKDBool store = skd_ir_opcode(inst) == SKD_IR_IMGSTORE;
	const SKDBool storage = skd_type_is_image(type);
	const SKDBool ms = skd_type_is_multisampled(type);
	const SKDScalarType texel = skd_type_texel(type);
	const SKDUint32 lane = skd_llvmbc_scalar(gen, texel);
	const SKDUint32 i32 = skd_llvmbc_int(gen, 32);
	const SKDUint64 undef = skd_llvmbc_constant_undef(gen, i32);
	const SKDUint64 position = skd_llvmbc_value(gen, inst, 1);
	SKDUint64 at[3];
	SKDUint8 text[8];
	const SKDString overload = skd_llvmbc_overload(text, texel, 1);
	dxil->flags |= storage && ms ? SKD_DXIL_ADVANCED_TEXTURE_OPS : 0;
	const SKDUint64 handle = skd_dxil_image_handle(dxil, inst, type);
	skd_dxil_coordinates(dxil, type, position, undef, at);
	if (store) {
		SKDDXILOp op = SKD_DXIL_OP_TEXTURE_STORE;
		SKDUint64 args[10] = { handle, at[0], at[1], at[2] };
		SKDLength n_args = 9;
		skd_dxil_scalarize(gen, lane, skd_llvmbc_value(gen, inst, 2), 4, 0, args + 4, 4);
		args[8] = skd_llvmbc_i8(gen, 15);
		if (ms) {
			op = SKD_DXIL_OP_TEXTURE_STORE_SAMPLE;
			args[9] = skd_llvmbc_index_value(gen, inst, 3, 32);
			n_args = 10;
		}
		const SKDLLVMBCValues values = { args, n_args };
		skd_dxil_call(dxil, op, overload, 0, values);
		return SKD_LLVMBC_NOTHING;
	}
	const SKDUint32 fields[5] = { lane, lane, lane, lane, i32 };
	const SKDUint32 ret = skd_dxil_named(dxil, "dx.types.ResRet.", overload, fields, 5);
	const SKDUint64 level = count == 3
		? skd_llvmbc_index_value(gen, inst, 2, 32)
		: (storage ? undef : skd_llvmbc_i32(gen, 0));
	const SKDUint64 args[8] = { handle, level, at[0], at[1], at[2], undef, undef, undef };
	const SKDLLVMBCValues values = { args, 8 };
	const SKDUint64 loaded = skd_dxil_call(dxil, SKD_DXIL_OP_TEXTURE_LOAD, overload, ret, values);
	dxil->flags |= storage ? SKD_DXIL_UAV_LOAD_ADDITIONAL_FORMATS : 0;
	return skd_dxil_extract_lanes(dxil, lane, loaded, 0, 4);
}

static SKDUint64 skd_dxil_texel_offset(SKDDXIL* dxil, const SKDIRInst* inst, SKDLength index,
                                       SKDUint32 lane)
{
	const SKDIRInst* const def = skd_llvmbc_operand_def(dxil->llvm, inst, index);
	const SKDIROperand offset = def ? skd_ir_operand(def, lane) : skd_ir_operand(inst, index);
	return skd_llvmbc_i32(dxil->llvm, offset.word);
}

static SKDUint64 skd_dxil_sample(SKDDXIL* dxil, const SKDIRInst* inst) {
	SKDLLVMBCGen* const gen = dxil->llvm;
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDIROpcode dense = skd_ir_dense(opcode);
	const SKDIROpcode uncompared = skd_ir_uncompared(dense);
	const SKDBool compared = uncompared != dense;
	const SKDType* const type = skd_llvmbc_operand_type(gen, inst, 0);
	const SKDLength count = skd_slice_length(skd_ir_operands(inst));
	const SKDTypeImage* const img = skd_type_as_image(type);
	const SKDScalarType texel = skd_type_texel(type);
	const SKDUint32 lane = skd_llvmbc_scalar(gen, texel);
	const SKDUint32 f32 = skd_llvmbc_scalar(gen, SKD_TYPE_F32_.scalar);
	const SKDUint32 i32 = skd_llvmbc_int(gen, 32);
	const SKDUint32 i1 = skd_llvmbc_int(gen, 1);
	const SKDUint32 coordinates = skd_type_coordinates(type);
	const SKDUint32 n_offsets = skd_type_is_cube(img) ? 0 : img->dimensions;
	const SKDUint64 at = skd_llvmbc_value(gen, inst, 1);
	const SKDUint64 undef = skd_llvmbc_constant_undef(gen, f32);
	const SKDUint64 none = skd_llvmbc_constant_undef(gen, i32);
	const SKDUint32 lanes = coordinates + skd_type_is_layered(img);
	SKDArray(SKDUint64, SKD_DXIL_ARGUMENTS) args;
	SKDUint8 text[8];
	skd_array_init(args);
	skd_array_push(args, skd_dxil_image_handle(dxil, inst, type));
	skd_array_push(args, skd_dxil_sampler_handle(dxil, inst, compared));
	skd_dxil_scalarize(gen, f32, at, lanes, undef, skd_array_end(args), 4);
	skd_array_resize(args, 6);
	if (opcode == SKD_IR_QUERYLOD) {
		const SKDLLVMBCValues values = { skd_array_begin(args), 6 };
		SKDUint64 lods[2];
		for (SKDUint32 i = 0; i < 2; i++) {
			skd_array_store(args, 5, skd_llvmbc_constant_int(gen, 1, i == 0));
			lods[i] = skd_dxil_call(dxil, SKD_DXIL_OP_CALCULATE_LOD, SKD_STRING("f32"), f32, values);
		}
		skd_llvmbc_map_value(gen, skd_ir_result(inst) + 1, lods[1]);
		return lods[0];
	}
	const SKDLength offset = skd_ir_image_operand(inst, SKD_IR_IMAGE_OFFSET);
	const SKDLength offsets = skd_ir_image_operand(inst, SKD_IR_IMAGE_OFFSETS);
	const SKDIRInst* const each = offsets < count
		? skd_llvmbc_operand_def(gen, inst, offsets)
		: SKD_NULLPTR;
	const SKDBool gather = uncompared == SKD_IR_GATHER;
	const SKDUint32 placed = gather ? 2 : 3;
	for (SKDUint32 i = 0; i < placed; i++) {
		const SKDUint64 arg = i >= n_offsets
			? none
			: (offset < count ? skd_dxil_texel_offset(dxil, inst, offset, i) : skd_llvmbc_i32(gen, 0));
		skd_array_push(args, arg);
	}
	const SKDUint32 bits = skd_ir_index(inst, skd_ir_image_mask(opcode));
	const SKDLength bias = skd_ir_image_operand(inst, SKD_IR_IMAGE_BIAS);
	const SKDLength level = skd_ir_image_operand(inst, SKD_IR_IMAGE_LEVEL);
	const SKDLength grad = skd_ir_image_operand(inst, SKD_IR_IMAGE_GRAD);
	const SKDLength clamp = skd_ir_image_operand(inst, SKD_IR_IMAGE_CLAMP);
	SKDUint32 row = 4;
	if (gather) {
		row = 0;
	} else if (bias < count) {
		row = 1;
	} else if (level < count) {
		row = 2;
	} else if (grad < count) {
		row = 3;
	}
	const SKDDXILOp op = SKD_DXIL_SAMPLES[compared][row];
	if (gather) {
		skd_array_push(args, skd_llvmbc_i32(gen, compared ? 0 : skd_ir_index(inst, 2)));
	}
	if (compared) {
		skd_array_push(args, skd_llvmbc_value(gen, inst, 2));
	}
	if (level < count || bias < count) {
		skd_array_push(args, skd_llvmbc_value(gen, inst, level < count ? level : bias));
	}
	if (grad < count) {
		for (SKDUint32 d = 0; d < 2; d++) {
			const SKDUint64 delta = skd_llvmbc_value(gen, inst, grad + d);
			skd_dxil_scalarize(gen, f32, delta, coordinates, undef, skd_array_end(args), 3);
			skd_array_resize(args, skd_array_length(args) + 3);
		}
	}
	if (!gather && level == count) {
		skd_array_push(args, clamp < count ? skd_llvmbc_value(gen, inst, clamp) : undef);
		dxil->compare_grad = compared && (bias < count || grad < count);
	}
	const SKDBool sparse = dense != opcode;
	dxil->flags |= (bits & SKD_IR_IMAGE_CLAMP) != 0 || sparse ? SKD_DXIL_TILED_RESOURCES : 0;
	const SKDString overload = skd_llvmbc_overload(text, texel, 1);
	const SKDUint32 fields[5] = { lane, lane, lane, lane, i32 };
	const SKDUint32 ret = skd_dxil_named(dxil, "dx.types.ResRet.", overload, fields, 5);
	const SKDLLVMBCValues values = { skd_array_begin(args), skd_array_length(args) };
	SKDUint64 sampled = each ? 0 : skd_dxil_call(dxil, op, overload, ret, values);
	SKDUint64 resident = 0;
	SKDUint64 parts[4];
	for (SKDUint32 c = 0; c < 4; c++) {
		if (each) {
			skd_array_store(args, 6, skd_dxil_texel_offset(dxil, each, c, 0));
			skd_array_store(args, 7, skd_dxil_texel_offset(dxil, each, c, 1));
			sampled = skd_dxil_call(dxil, op, overload, ret, values);
		}
		parts[c] = skd_llvmbc_extract_value(gen, lane, sampled, each ? 3 : c);
		if (sparse && (each || c == 0)) {
			const SKDUint64 status = skd_llvmbc_extract_value(gen, i32, sampled, 4);
			const SKDLLVMBCValues checked = { &status, 1 };
			const SKDDXILOp check = SKD_DXIL_OP_CHECK_ACCESS_FULLY_MAPPED;
			const SKDUint64 mapped = skd_dxil_call(dxil, check, SKD_STRING("i32"), i1, checked);
			resident = resident ? skd_llvmbc_op(gen, SKD_IR_BAND, resident, mapped) : mapped;
		}
	}
	if (sparse) {
		skd_llvmbc_map_value(gen, skd_ir_result(inst) + 1, resident);
	}
	const SKDUint32 vector = skd_llvmbc_vector(gen, 4, lane);
	const SKDLLVMBCValues texels = { parts, 4 };
	return compared && !gather ? parts[0] : skd_llvmbc_build_vector(gen, vector, texels);
}

static SKDUint64 skd_dxil_image(SKDDXIL* dxil, const SKDIRInst* inst) {
	SKDLLVMBCGen* const gen = dxil->llvm;
	const SKDIRValues operands = skd_ir_operands(inst);
	const SKDIRValue result = skd_ir_result(inst);
	const SKDDXILValue first = dxil->values[skd_slice_load(operands, 0)];
	const SKDUint32 i32 = skd_llvmbc_int(gen, 32);
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	if (opcode == SKD_IR_LAYER) {
		const SKDType* const type = skd_llvmbc_operand_type(gen, inst, 0);
		return skd_dxil_fail(dxil, "the DXIL target cannot use a single layer of '{}' here yet", type);
	} else if (opcode != SKD_IR_SAMPLED) {
		return skd_dxil_texel(dxil, inst);
	}
	const SKDDXILValue second = dxil->values[skd_slice_load(operands, 1)];
	const SKDUint64 texture = skd_llvmbc_value(gen, inst, 0);
	const SKDUint64 sampler = skd_llvmbc_value(gen, inst, 1);
	const SKDUint64 zero = skd_llvmbc_i32(gen, 0);
	SKDUint64 parts[4];
	dxil->values[result].image = first.image;
	dxil->values[result].sampler = second.sampler;
	for (SKDUint32 i = 0; i < 2; i++) {
		parts[i] = first.image ? zero : skd_llvmbc_extract_element(gen, i32, texture, i);
		parts[i + 2] = second.sampler ? zero : skd_llvmbc_extract_element(gen, i32, sampler, i);
	}
	const SKDUint32 vector = skd_llvmbc_vector(gen, 4, i32);
	return skd_llvmbc_build_vector(gen, vector, skd_agg(SKDLLVMBCValues){ parts, 4 });
}

static SKDBool skd_dxil_merge(SKDDXILDeps* into, SKDDXILDeps from) {
	const SKDDXILDeps before = *into;
	into->bits[0] |= from.bits[0];
	into->bits[1] |= from.bits[1];
	return into->bits[0] != before.bits[0] || into->bits[1] != before.bits[1];
}

static void skd_dxil_element_deps(const SKDDXIL* dxil, SKDUint32 input, SKDDXILDeps* deps) {
	const SKDDXILElement* const element = input ? &dxil->inputs[input - 1] : SKD_NULLPTR;
	if (!element || element->row == 0xffffffffu) {
		return;
	}
	for (SKDUint32 c = 0; c < element->columns; c++) {
		const SKDUint32 bit = element->row * 4 + c;
		deps->bits[bit / 64] |= 1ull << (bit % 64);
	}
}

static SKDDXILDeps skd_dxil_operand_deps(const SKDDXIL* dxil, const SKDIRInst* inst) {
	SKDDXILDeps deps = { { 0, 0 } };
	for skd_slice_enumerate(i, skd_ir_operands(inst)) {
		if (!skd_ir_is_literal_at(inst, i)) {
			skd_dxil_merge(&deps, dxil->values[skd_ir_index(inst, i)].deps);
		}
	}
	return deps;
}

static void skd_dxil_flow_store(SKDIRFlow* flow, SKDDXIL* dxil, SKDIRValue pointer,
                                SKDDXILDeps deps)
{
	const SKDIRValue root = skd_ir_handle_root(flow->fn, pointer);
	const SKDIRInst* const def = skd_ir_value_def(flow->fn, root);
	const SKDBool variable = def && skd_ir_opcode(def) == SKD_IR_ALLOCA;
	if (variable && skd_dxil_merge(&dxil->values[root].deps, deps)) {
		skd_ir_flow_changed(flow, root);
	}
}

// Calls are summed up: results and the memory behind the references passed depend on every
// argument, that memory, and every input.
static void skd_dxil_flow_call(SKDIRFlow* flow, SKDDXIL* dxil, const SKDIRInst* inst,
                               SKDDXILDeps* deps)
{
	for skd_vec_enumerate(i, dxil->inputs) {
		skd_dxil_element_deps(dxil, (SKDUint32)i + 1, deps);
	}
	for (SKDLength n = skd_slice_length(skd_ir_operands(inst)), i = 1; i < n; i++) {
		if (!skd_ir_is_literal_at(inst, i)) {
			skd_dxil_flow_store(flow, dxil, skd_ir_index(inst, i), *deps);
		}
	}
}

typedef struct SKDDXILFlow SKDDXILFlow;

struct SKDDXILFlow {
	SKDDXIL*     dxil;
	SKDUint32*   construct;
	SKDUint32*   after;   // construct each PHI or loop joins, or 0
	SKDUint32*   follows; // first instruction joining each construct, plus 1
	SKDUint32*   next;    // next instruction in the arms of the same construct, plus 1
	SKDUint32*   joins;   // next instruction joining the same construct, plus 1
	SKDUint32*   heads;   // first instruction in the arms of each construct, plus 1
	SKDDXILDeps* control;
	SKDUint32    number;
};

static void skd_dxil_flow_place(SKDDXILFlow* flow, const SKDIRBlock* block, SKDUint32 construct) {
	SKDDXIL* const dxil = flow->dxil;
	const SKDIRFunction* const fn = dxil->base.entry;
	SKDUint32 previous = 0;
	for (; block; block = skd_ir_next(fn, block)) {
		for skd_slice_each(const SKDIRSlot, slot, block->insts) {
			const SKDIRInst* const inst = slot->inst;
			const SKDIROpcode opcode = skd_ir_opcode(inst);
			const SKDIRValue result = skd_ir_result(inst);
			const SKDUint32 number = flow->number++;
			const SKDUint32 n_arms = skd_ir_opcode_blocks(opcode);
			flow->construct[number] = construct;
			flow->next[number] = flow->heads[construct];
			flow->heads[construct] = number + 1;
			if ((opcode == SKD_IR_PHI || opcode == SKD_IR_LOOP) && previous != 0) {
				flow->after[number] = previous;
				flow->joins[number] = flow->follows[previous];
				flow->follows[previous] = number + 1;
			}
			if (opcode == SKD_IR_INPUT) {
				dxil->values[result].input = dxil->context_inputs[skd_ir_index(inst, 0)];
			}
			if (n_arms != 0) {
				for (SKDUint32 j = 0; j < n_arms; j++) {
					skd_dxil_flow_place(flow, skd_ir_block(fn, inst, j), number + 1);
				}
				previous = number + 1;
			} else if (opcode != SKD_IR_PHI) {
				previous = 0;
			}
		}
	}
}

static void skd_dxil_flow_arms(SKDIRFlow* flow, const SKDDXILFlow* places, SKDUint32 construct) {
	for (SKDUint32 at = places->heads[construct]; at != 0; at = places->next[at - 1]) {
		skd_ir_flow_push(flow, at - 1);
	}
	for (SKDUint32 at = places->follows[construct]; at != 0; at = places->joins[at - 1]) {
		skd_ir_flow_push(flow, at - 1);
	}
}

static void skd_dxil_flow_transfer(SKDIRFlow* flow, SKDUint32 number) {
	const SKDDXILFlow* const places = (const SKDDXILFlow*)flow->udata;
	SKDDXIL* const dxil = places->dxil;
	const SKDIRInst* const inst = skd_ir_flow_inst(flow, number);
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDIRValue result = skd_ir_result(inst);
	const SKDDXILDeps control = places->control[places->construct[number]];
	const SKDDXILDeps joined = places->control[places->after[number]];
	SKDDXILDeps deps = skd_dxil_operand_deps(dxil, inst);
	if (opcode == SKD_IR_IF || opcode == SKD_IR_LOOP) {
		SKDDXILDeps inner = control;
		skd_dxil_merge(&inner, opcode == SKD_IR_IF ? deps : joined);
		if (skd_dxil_merge(&places->control[number + 1], inner)) {
			skd_dxil_flow_arms(flow, places, number + 1);
		}
		return;
	} else if (opcode == SKD_IR_PHI) {
		skd_dxil_merge(&deps, joined);
	} else if (opcode == SKD_IR_STORE) {
		skd_dxil_merge(&deps, control);
		skd_dxil_flow_store(flow, dxil, skd_ir_index(inst, 0), deps);
	} else if (opcode == SKD_IR_RETURN) {
		skd_dxil_merge(&deps, control);
		skd_dxil_merge(&dxil->outputs_deps, deps);
	} else if (opcode == SKD_IR_CALL) {
		skd_dxil_merge(&deps, control);
		skd_dxil_flow_call(flow, dxil, inst, &deps);
	}
	if (result != SKD_IR_VALUE_NONE) {
		skd_dxil_element_deps(dxil, dxil->values[result].input, &deps);
		if (skd_dxil_merge(&dxil->values[result].deps, deps)) {
			skd_ir_flow_changed(flow, result);
		}
	}
}

static void skd_dxil_flow(SKDDXIL* dxil) {
	SKDContext* const ctx = dxil->base.ctx;
	const SKDIRFunction* const entry = dxil->base.entry;
	SKDIRFlow flow;
	SKDDXILFlow places;
	skd_ir_flow_init(&flow, entry, skd_dxil_flow_transfer, &places, ctx);
	const SKDLength count = skd_ir_flow_count(&flow);
	const SKDAllocator* const allocator = &flow.scratch->allocator;
	skd_memory_fill(&places, 0, sizeof places);
	places.dxil = dxil;
	places.construct = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint32, count + 1, true);
	places.after = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint32, count + 1, true);
	places.follows = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint32, count + 1, true);
	places.next = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint32, count + 1, true);
	places.joins = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint32, count + 1, true);
	places.heads = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint32, count + 1, true);
	places.control = SKD_ALLOC_ARRAY(ctx, allocator, SKDDXILDeps, count + 1, true);
	skd_dxil_flow_place(&places, skd_ir_body(entry), 0);
	skd_ir_flow_push_all(&flow);
	skd_ir_flow_run(&flow);
	skd_ir_flow_fini(&flow);
}

static SKDUint32 skd_dxil_components(const SKDDXILElement* elements, SKDLength count) {
	SKDUint32 most = 0;
	for (SKDLength i = 0; i < count; i++) {
		if (elements[i].row != 0xffffffffu) {
			most = SKD_MAX(most, elements[i].row * 4 + elements[i].columns);
		}
	}
	return most;
}

static SKDUint32 skd_dxil_dependents(const SKDDXIL* dxil, SKDUint32 k, SKDUint32 word) {
	if (!(dxil->outputs_deps.bits[k / 64] >> (k % 64) & 1)) {
		return 0;
	}
	SKDUint32 mask = 0;
	for skd_vec_each(const SKDDXILElement, element, dxil->outputs) {
		if (element->row == 0xffffffffu) {
			continue;
		}
		for (SKDUint32 c = 0; c < element->columns; c++) {
			const SKDUint32 bit = element->row * 4 + c;
			mask |= bit / 32 == word ? 1u << (bit % 32) : 0;
		}
	}
	return mask;
}

static SKDUint64 skd_dxil_elements_node(SKDDXIL* dxil, const SKDDXILElement* elements,
                                        SKDLength count)
{
	SKDLLVMBCGen* const gen = dxil->llvm;
	const SKDLength mark = skd_llvmbc_mark(gen);
	if (count == 0) {
		return SKD_LLVMBC_NULL_NODE;
	}
	for (SKDLength i = 0; i < count; i++) {
		const SKDDXILElement* const element = &elements[i];
		const SKDLength list = skd_llvmbc_mark(gen);
		const SKDUint64 index = skd_llvmbc_int_node(gen, 32, element->index);
		const SKDUint64 indices = skd_llvmbc_node(gen, &index, 1);
		const SKDUint64 tag = skd_llvmbc_int_node(gen, 32, 3);
		const SKDUint64 mask = skd_llvmbc_int_node(gen, 32, (1u << element->columns) - 1);
		const SKDUint64 usage[2] = { tag, mask };
		const SKDBool placed = element->row != 0xffffffffu;
		skd_llvmbc_add_int(gen, 32, i);
		skd_llvmbc_add(gen, skd_llvmbc_string_(gen, element->name));
		skd_llvmbc_add_int(gen, 8, element->type);
		skd_llvmbc_add_int(gen, 8, element->kind);
		skd_llvmbc_add(gen, indices);
		skd_llvmbc_add_int(gen, 8, element->interpolate);
		skd_llvmbc_add_int(gen, 32, 1);
		skd_llvmbc_add_int(gen, 8, element->columns);
		skd_llvmbc_add_int(gen, 32, element->row);
		skd_llvmbc_add_int(gen, 8, placed ? 0 : 0xff);
		skd_llvmbc_add(gen, placed || elements == dxil->outputs
			? skd_llvmbc_node(gen, usage, 2)
			: SKD_LLVMBC_NULL_NODE);
		skd_llvmbc_add(gen, skd_llvmbc_node_from(gen, list));
	}
	return skd_llvmbc_node_from(gen, mark);
}

static SKDUint64 skd_dxil_resource_node(SKDDXIL* dxil, const SKDDXILResource* resource) {
	SKDLLVMBCGen* const gen = dxil->llvm;
	const SKDLength mark = skd_llvmbc_mark(gen);
	const SKDUint64 undef = skd_llvmbc_constant_undef(gen, resource->type);
	const SKDUint64 tag = skd_llvmbc_int_node(gen, 32, 0);
	const SKDUint64 component = skd_llvmbc_int_node(gen, 32, resource->component);
	const SKDUint64 tags[2] = { tag, component };
	skd_llvmbc_add_int(gen, 32, resource->id);
	skd_llvmbc_add(gen, skd_llvmbc_value_node(gen, resource->type, undef));
	skd_llvmbc_add_string(gen, "");
	skd_llvmbc_add_int(gen, 32, resource->space);
	skd_llvmbc_add_int(gen, 32, resource->number);
	skd_llvmbc_add_int(gen, 32, 1);
	const SKDBool cbuffer = resource->resource_class == SKD_DXIL_CBV;
	skd_llvmbc_add_int(gen, 32, cbuffer ? resource->size : resource->kind);
	if (resource->resource_class == SKD_DXIL_SRV) {
		skd_llvmbc_add_int(gen, 32, resource->samples);
	} else if (resource->resource_class == SKD_DXIL_UAV) {
		skd_llvmbc_add_int(gen, 1, 0);
		skd_llvmbc_add_int(gen, 1, 0);
		skd_llvmbc_add_int(gen, 1, 0);
	}
	skd_llvmbc_add(gen, resource->component ? skd_llvmbc_node(gen, tags, 2) : SKD_LLVMBC_NULL_NODE);
	return skd_llvmbc_node_from(gen, mark);
}

static SKDUint64 skd_dxil_resources_node(SKDDXIL* dxil) {
	SKDLLVMBCGen* const gen = dxil->llvm;
	const SKDLength mark = skd_llvmbc_mark(gen);
	if (skd_vec_length(dxil->resources) == 0) {
		return SKD_LLVMBC_NULL_NODE;
	}
	for (SKDUint8 c = SKD_DXIL_SRV; c < SKD_DXIL_CLASS_COUNT; c++) {
		const SKDLength list = skd_llvmbc_mark(gen);
		for skd_vec_each(const SKDDXILResource, resource, dxil->resources) {
			if (resource->resource_class == c) {
				skd_llvmbc_add(gen, skd_dxil_resource_node(dxil, resource));
			}
		}
		const SKDUint64 node = skd_llvmbc_mark(gen) != list
			? skd_llvmbc_node_from(gen, list)
			: SKD_LLVMBC_NULL_NODE;
		skd_llvmbc_add(gen, node);
	}
	return skd_llvmbc_node_from(gen, mark);
}

static SKDUint64 skd_dxil_view_id_node(SKDDXIL* dxil) {
	SKDLLVMBCGen* const gen = dxil->llvm;
	const SKDUint32 inputs = skd_dxil_components(dxil->inputs, skd_vec_length(dxil->inputs));
	const SKDUint32 outputs = skd_dxil_components(dxil->outputs, skd_vec_length(dxil->outputs));
	const SKDUint32 words = (outputs + 31) / 32;
	const SKDUint32 count = 2 + inputs * words;
	const SKDUint32 i32 = skd_llvmbc_int(gen, 32);
	const SKDUint32 array = skd_llvmbc_array(gen, count, i32);
	SKDUint64 values[2 + 128 * 4];
	values[0] = skd_llvmbc_constant_int(gen, 32, inputs);
	values[1] = skd_llvmbc_constant_int(gen, 32, outputs);
	for (SKDUint32 k = 0; k < inputs; k++) {
		for (SKDUint32 w = 0; w < words; w++) {
			const SKDUint32 mask = skd_dxil_dependents(dxil, k, w);
			values[2 + k * words + w] = skd_llvmbc_constant_int(gen, 32, mask);
		}
	}
	const SKDLLVMBCValues dependents = { values, count };
	const SKDUint64 state = skd_llvmbc_constant_aggregate(gen, array, dependents);
	const SKDUint64 node = skd_llvmbc_value_node(gen, array, state);
	return skd_llvmbc_node(gen, &node, 1);
}

static SKDBool skd_dxil_has_low_precision(SKDLLVMBCGen* gen) {
	const SKDScalarType half = SKD_TYPE_F16_.scalar;
	if (skd_llvmbc_uses_float(gen, 16) && skd_llvmbc_uses_type(gen, skd_llvmbc_scalar(gen, half))) {
		return true;
	}
	return skd_llvmbc_uses_int(gen, 16) && skd_llvmbc_uses_type(gen, skd_llvmbc_int(gen, 16));
}

static SKDUint32 skd_dxil_limit(const SKDDXIL* dxil) {
	return dxil->env->limits ? dxil->base.entry->workgroup_limit : 0;
}

static void skd_dxil_metadata(SKDDXIL* dxil) {
	SKDLLVMBCGen* const gen = dxil->llvm;
	const SKDIRFunction* const entry = dxil->base.entry;
	const SKDUint32 minor = dxil->env->minor;
	const SKDUint32 limit = skd_dxil_limit(dxil);
	const SKDBool compute = entry->stage == SKD_IR_STAGE_COMPUTE;
	const SKDLength mark = skd_llvmbc_mark(gen);
	const SKDLength inputs = skd_vec_length(dxil->inputs);
	const SKDLength outputs = skd_vec_length(dxil->outputs);
	for skd_slice_enumerate(i, entry->args) {
		SKDDXILValue* const arg = &dxil->values[skd_slice_load(entry->args, i)];
		skd_dxil_element_deps(dxil, arg->input, &arg->deps);
	}
	skd_dxil_flow(dxil);
	const SKDBool low = skd_dxil_has_low_precision(gen);
	dxil->native_low_precision = skd_llvmbc_uses_float(gen, 16) || skd_llvmbc_uses_int(gen, 16);
	dxil->flags |= entry->modes & SKD_IR_MODE_EARLY_DEPTH ? SKD_DXIL_EARLY_DEPTH : 0;
	dxil->flags |= skd_llvmbc_uses_int(gen, 64) ? SKD_DXIL_INT64 : 0;
	dxil->flags |= dxil->native_low_precision ? SKD_DXIL_NATIVE_LOW_PRECISION : 0;
	dxil->flags |= low ? SKD_DXIL_LOW_PRECISION : 0;
	dxil->flags |= dxil->compare_grad ? SKD_DXIL_COMPARE_GRAD : 0;
	for (SKDLength n = SKD_COUNTOF(SKD_DXIL_FEATURES), i = 0; i < n; i++) {
		dxil->features |= dxil->flags & SKD_DXIL_FEATURES[i][0] ? SKD_DXIL_FEATURES[i][1] : 0;
	}
	skd_llvmbc_add_string(gen, "Shokado");
	skd_llvmbc_named_from(gen, SKD_STRING("llvm.ident"), mark);
	skd_llvmbc_add_int(gen, 32, 1);
	skd_llvmbc_add_int(gen, 32, minor);
	skd_llvmbc_named_from(gen, SKD_STRING("dx.version"), mark);
	skd_llvmbc_add_int(gen, 32, 1);
	skd_llvmbc_add_int(gen, 32, minor);
	skd_llvmbc_named_from(gen, SKD_STRING("dx.valver"), mark);
	skd_llvmbc_add(gen, skd_llvmbc_string_(gen, SKD_DXIL_STAGES[entry->stage].model));
	skd_llvmbc_add_int(gen, 32, 6);
	skd_llvmbc_add_int(gen, 32, minor);
	skd_llvmbc_named_from(gen, SKD_STRING("dx.shaderModel"), mark);
	const SKDUint64 resources = skd_dxil_resources_node(dxil);
	if (resources != SKD_LLVMBC_NULL_NODE) {
		skd_llvmbc_add(gen, resources);
		skd_llvmbc_named_list(gen, SKD_STRING("dx.resources"), mark);
	}
	if (!compute) {
		skd_llvmbc_add(gen, skd_dxil_view_id_node(dxil));
		skd_llvmbc_named_list(gen, SKD_STRING("dx.viewIdState"), mark);
	}
	const SKDUint64 input_signature = skd_dxil_elements_node(dxil, dxil->inputs, inputs);
	const SKDUint64 output_signature = skd_dxil_elements_node(dxil, dxil->outputs, outputs);
	const SKDUint64 signatures[3] = { input_signature, output_signature, SKD_LLVMBC_NULL_NODE };
	const SKDUint64 sigs = compute ? SKD_LLVMBC_NULL_NODE : skd_llvmbc_node(gen, signatures, 3);
	SKDUint64 properties = SKD_LLVMBC_NULL_NODE;
	if (compute || dxil->flags != 0) {
		const SKDLength list = skd_llvmbc_mark(gen);
		const SKDUint64 x = skd_llvmbc_int_node(gen, 32, entry->workgroup[0]);
		const SKDUint64 y = skd_llvmbc_int_node(gen, 32, entry->workgroup[1]);
		const SKDUint64 z = skd_llvmbc_int_node(gen, 32, entry->workgroup[2]);
		const SKDUint64 threads[3] = { x, y, z };
		if (dxil->flags != 0) {
			skd_llvmbc_add_int(gen, 32, 0);
			skd_llvmbc_add_int(gen, 64, dxil->flags);
		}
		if (compute) {
			skd_llvmbc_add_int(gen, 32, 4);
			skd_llvmbc_add(gen, skd_llvmbc_node(gen, threads, 3));
		}
		if (limit != 0) {
			skd_llvmbc_add_int(gen, 32, 24);
			skd_llvmbc_add_int(gen, 32, limit);
		}
		properties = skd_llvmbc_node_from(gen, list);
	}
	skd_llvmbc_add(gen, skd_llvmbc_entry_node(gen));
	skd_llvmbc_add(gen, skd_llvmbc_string_(gen, entry->symbol.name));
	skd_llvmbc_add(gen, sigs);
	skd_llvmbc_add(gen, resources);
	skd_llvmbc_add(gen, properties);
	skd_llvmbc_add(gen, skd_llvmbc_node_from(gen, mark));
	skd_llvmbc_named_list(gen, SKD_STRING("dx.entryPoints"), mark);
}

static SKDSint32 skd_dxil_compare_rows(const void* udata, const void* a, const void* b) {
	const SKDDXILElement* const elements = (const SKDDXILElement*)udata;
	const SKDUint32 left = *(const SKDUint32*)a;
	const SKDUint32 right = *(const SKDUint32*)b;
	const SKDUint64 row = (SKDUint64)elements[left].row << 32 | left;
	const SKDUint64 other = (SKDUint64)elements[right].row << 32 | right;
	return row < other ? -1 : row > other;
}

static SKDBool skd_dxil_name_equal(const void* udata, SKDUint32 index, const void* key) {
	const SKDDXILElement* const elements = (const SKDDXILElement*)udata;
	return skd_string_equal(elements[index].name, *(const SKDString*)key);
}

// Input or output signature part: the count and the offset of the elements, the elements in
static void skd_dxil_write_signature(SKDDXIL* dxil, const SKDDXILElement* elements, SKDLength count,
                                     SKDBool output)
{
	SKDContext* const ctx = dxil->base.ctx;
	SKDStream* const stream = dxil->base.stream;
	const SKDOffset start = skd_stream_tell(stream);
	const SKDUint32 header[2] = { (SKDUint32)count, 8 };
	const SKDUint32 strings = (SKDUint32)(8 + sizeof(SKDDXILSigElement) * count);
	SKDArena* const scratch = skd_acquire_scratch(ctx);
	const SKDAllocator* const allocator = &scratch->allocator;
	SKDUint32* const order = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint32, count + 1, false);
	SKDUint32* const spare = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint32, count + 1, false);
	SKDUint32* const names = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint32, count + 1, false);
	SKDBool* const first = SKD_ALLOC_ARRAY(ctx, allocator, SKDBool, count + 1, true);
	SKDTable seen = skd_acquire_scratch_table(ctx);
	SKDUint32 offset = 0;
	for (SKDLength i = 0; i < count; i++) {
		const SKDString name = elements[i].name;
		const SKDUint64 key = skd_hash_string(SKD_HASH_SEED, name);
		SKDUint32 found = 0;
		order[i] = (SKDUint32)i;
		if (skd_table_find(&seen, key, skd_dxil_name_equal, elements, &name, &found)) {
			names[i] = names[found];
			continue;
		}
		skd_table_insert(ctx, &seen, key, (SKDUint32)i);
		first[i] = true;
		names[i] = offset;
		offset += (SKDUint32)skd_string_length(name) + 1;
	}
	skd_sort(order, spare, count, sizeof *order, skd_dxil_compare_rows, elements);
	skd_stream_write(stream, header, sizeof header);
	for (SKDLength k = 0; k < count; k++) {
		const SKDDXILElement* const element = &elements[order[k]];
		const SKDUint8 mask = (SKDUint8)((1u << element->columns) - 1);
		const SKDUint8 reads = element->row != 0xffffffffu ? mask : 0;
		const SKDDXILSigElement signature = {
			0, strings + names[order[k]], element->index, element->system,
			element->register_component_type, element->row, mask,
			output ? (SKDUint8)(~mask & 0xf) : reads, 0, 0
		};
		skd_stream_write(stream, &signature, sizeof signature);
	}
	for (SKDLength i = 0; i < count; i++) {
		if (first[i]) {
			const SKDString name = elements[i].name;
			skd_stream_write(stream, skd_slice_data(name), skd_string_length(name));
			skd_stream_write_u8(stream, 0);
		}
	}
	skd_stream_align(stream, start, 4);
	skd_release_scratch_table(ctx, &seen);
	skd_release_scratch(ctx, scratch);
}

static const SKDDXILElement* skd_dxil_sig_element(const SKDDXIL* dxil, SKDLength index) {
	const SKDLength inputs = skd_vec_length(dxil->inputs);
	return index < inputs ? &dxil->inputs[index] : &dxil->outputs[index - inputs];
}

static SKDUint32 skd_dxil_psv_name_size(const SKDDXILElement* element) {
	return element->kind == SKD_DXIL_ARBITRARY ? (SKDUint32)skd_string_length(element->name) + 1 : 0;
}

// Return the alloc size of 'type' under the DXIL data layout and write the alignment to 'align'.
// Vectors in DXIL are aligned like a single lane.
static SKDUint32 skd_dxil_footprint(const SKDDXIL* dxil, const SKDType* type, SKDUint32* align) {
	const SKDType* const t = skd_type_underlying(type);
	SKDUint32 inner = 0;
	SKDUint32 size = 0;
	if (skd_type_is_lane(t)) {
		const SKDScalarType scalar = skd_type_scalar_of(t);
		const SKDUint32 bits = scalar.kind == SKD_SCALAR_KIND_BOOL ? 1 : scalar.bits;
		const SKDUint32 bytes = (bits + 7) / 8;
		const SKDBool narrow = dxil->native_low_precision && scalar.kind != SKD_SCALAR_KIND_BOOL;
		*align = narrow ? bytes : SKD_MAX(bytes, 4);
		return SKD_ALIGN(bytes, *align) * skd_type_lanes(t);
	} else if (t->kind == SKD_TYPE_KIND_STRUCT) {
		*align = 1;
		for skd_slice_each(const SKDTypeField, field, skd_type_fields(t)) {
			const SKDUint32 bytes = skd_dxil_footprint(dxil, field->type, &inner);
			size = SKD_ALIGN(size, inner) + bytes;
			*align = SKD_MAX(*align, inner);
		}
		return SKD_ALIGN(size, *align);
	}
	const SKDType* const elem = t->kind == SKD_TYPE_KIND_MATRIX
		? skd_type_member(t, 0)
		: skd_type_elem(t);
	const SKDUint32 count = t->kind == SKD_TYPE_KIND_MATRIX ? skd_type_cols(t) : skd_type_length(t);
	size = skd_dxil_footprint(dxil, elem, align);
	return size * count;
}

// Sum the sizes of the workgroup variables declared in the module the same way as the DXIL
// validator.
static SKDUint32 skd_dxil_shared(const SKDDXIL* dxil) {
	SKDUint32 bytes = 0;
	SKDUint32 align = 0;
	for skd_slice_enumerate(i, dxil->base.module->globals) {
		const SKDIRGlobal* const global = skd_slice_load(dxil->base.module->globals, i);
		const SKDBool declared = skd_llvmbc_declares(dxil->llvm, (SKDUint32)i);
		if (global->storage == SKD_IR_STORAGE_WORKGROUP && declared) {
			bytes += skd_dxil_footprint(dxil, skd_type_nonref(global->symbol.type), &align);
		}
	}
	return bytes;
}

// Pipeline state validation part: runtime information, resource bindings, a string table, a
// table of semantic indices, the signature elements, and which outputs depend on which inputs.
static void skd_dxil_write_psv(SKDDXIL* dxil) {
	static const SKDUint8 ORDER[] = { SKD_DXIL_CBV, SKD_DXIL_SAMPLER, SKD_DXIL_SRV, SKD_DXIL_UAV };
	static const SKDUint8 TYPES[SKD_DXIL_CLASS_COUNT] = { 3, 6, 2, 1 };
	SKDStream* const stream = dxil->base.stream;
	const SKDIRFunction* const entry = dxil->base.entry;
	const SKDString name = entry->symbol.name;
	const SKDLength inputs = skd_vec_length(dxil->inputs);
	const SKDLength outputs = skd_vec_length(dxil->outputs);
	const SKDLength n_elements = inputs + outputs;
	const SKDUint32 input_vectors = (skd_dxil_components(dxil->inputs, inputs) + 3) / 4;
	const SKDUint32 output_vectors = (skd_dxil_components(dxil->outputs, outputs) + 3) / 4;
	const SKDUint32 resources = (SKDUint32)skd_vec_length(dxil->resources);
	SKDDXILPSVInfo info;
	SKDUint32 strings = 1;
	SKDUint32 used = 0;
	SKDUint32 indices = 0;
	SKDUint8 positions[SKD_DXIL_SYSTEM_ROW];
	skd_memory_fill(&info, 0, sizeof info);
	for (SKDLength i = 0; i < n_elements; i++) {
		const SKDDXILElement* const element = skd_dxil_sig_element(dxil, i);
		strings += skd_dxil_psv_name_size(element);
		used |= 1u << element->index;
	}
	for (SKDUint32 i = 0; i < SKD_DXIL_SYSTEM_ROW; i++) {
		positions[i] = (SKDUint8)indices;
		indices += used >> i & 1u;
	}
	for (SKDLength i = 0; i < inputs; i++) {
		info.stage_info[1] |= dxil->inputs[i].kind == SKD_DXIL_SAMPLE_INDEX
		                   || (SKD_DXIL_SAMPLE_MODES >> dxil->inputs[i].interpolate & 1u) != 0;
	}
	for (SKDLength i = 0; i < outputs; i++) {
		const SKDUint8 kind = dxil->outputs[i].kind;
		info.stage_info[0] |= entry->stage == SKD_IR_STAGE_VERTEX
			? kind == SKD_DXIL_POSITION
			: kind >= SKD_DXIL_DEPTH && kind <= SKD_DXIL_DEPTH_GREATER_EQUAL;
	}
	info.max_wave = 0xffffffffu;
	info.stage = SKD_DXIL_STAGES[entry->stage].kind;
	info.inputs = (SKDUint8)inputs;
	info.outputs = (SKDUint8)outputs;
	info.input_vectors = (SKDUint8)input_vectors;
	info.output_vectors[0] = (SKDUint8)output_vectors;
	if (entry->stage == SKD_IR_STAGE_COMPUTE) {
		skd_memory_copy(info.threads, entry->workgroup, sizeof info.threads);
	}
	info.entry = strings;
	info.shared = skd_dxil_shared(dxil);
	if (skd_dxil_limit(dxil) != 0 && info.shared > skd_dxil_limit(dxil)) {
		skd_dxil_fail(dxil, "workgroup memory is {} bytes in the DXIL layout and larger than the "
			"limit of {}", info.shared, skd_dxil_limit(dxil));
	}
	skd_stream_write_u32(stream, dxil->env->runtime);
	skd_stream_write(stream, &info, dxil->env->runtime);
	skd_stream_write_u32(stream, resources);
	if (resources != 0) {
		skd_stream_write_u32(stream, sizeof(SKDDXILPSVBinding));
	}
	for (SKDUint32 k = 0; k < SKD_COUNTOF(ORDER); k++) {
		for skd_vec_each(const SKDDXILResource, resource, dxil->resources) {
			if (resource->resource_class != ORDER[k]) {
				continue;
			}
			const SKDUint32 type = resource->kind == 11 ? 7u : TYPES[resource->resource_class];
			const SKDUint32 kind = resource->resource_class == SKD_DXIL_SAMPLER ? 14u : resource->kind;
			const SKDDXILPSVBinding binding = {
				type, resource->space, resource->number, resource->number, kind, resource->used_by_atomic64
			};
			skd_stream_write(stream, &binding, sizeof binding);
		}
	}
	skd_stream_write_u32(stream, (strings + skd_string_length(name) + 1 + 3) / 4 * 4);
	const SKDOffset names = skd_stream_tell(stream);
	skd_stream_write_u8(stream, 0);
	for (SKDLength i = 0; i < n_elements; i++) {
		const SKDDXILElement* const element = skd_dxil_sig_element(dxil, i);
		if (element->kind != SKD_DXIL_ARBITRARY) {
			continue;
		}
		skd_stream_write(stream, skd_slice_data(element->name), skd_string_length(element->name));
		skd_stream_write_u8(stream, 0);
	}
	skd_stream_write(stream, skd_slice_data(name), skd_string_length(name));
	skd_stream_write_u8(stream, 0);
	skd_stream_align(stream, names, 4);
	skd_stream_write_u32(stream, indices);
	for (SKDUint32 i = 0; i < SKD_DXIL_SYSTEM_ROW; i++) {
		if (used >> i & 1u) {
			skd_stream_write_u32(stream, i);
		}
	}
	if (n_elements == 0) {
		return;
	}
	skd_stream_write_u32(stream, sizeof(SKDDXILPSVElement));
	for (SKDUint32 offset = 1, i = 0; i < n_elements; i++) {
		const SKDDXILElement* const element = skd_dxil_sig_element(dxil, i);
		const SKDBool placed = element->row != 0xffffffffu;
		const SKDDXILPSVElement signature = {
			element->kind == SKD_DXIL_ARBITRARY ? offset : 0,
			positions[element->index], 1,
			(SKDUint8)(placed ? element->row : 0),
			(SKDUint8)(element->columns | (placed ? 0x40 : 0)),
			element->kind,
			element->register_component_type,
			element->interpolate,
			0,
			0
		};
		skd_stream_write(stream, &signature, sizeof signature);
		offset += skd_dxil_psv_name_size(element);
	}
	if (input_vectors == 0 || output_vectors == 0) {
		return;
	}
	const SKDUint32 words = (output_vectors * 4 + 31) / 32;
	for (SKDUint32 k = 0; k < input_vectors * 4; k++) {
		for (SKDUint32 w = 0; w < words; w++) {
			skd_stream_write_u32(stream, skd_dxil_dependents(dxil, k, w));
		}
	}
}

static SKDOffset skd_dxil_begin_part(SKDStream* stream, SKDOffset start, SKDUint32* offset,
                                     const char* name)
{
	*offset = (SKDUint32)(skd_stream_tell(stream) - start);
	skd_stream_write(stream, name, 4);
	skd_stream_write_u32(stream, 0);
	return skd_stream_tell(stream);
}

static void skd_dxil_end_part(SKDStream* stream, SKDOffset at) {
	const SKDUint32 size = (SKDUint32)(skd_stream_tell(stream) - at);
	skd_stream_write_at(stream, at - 4, &size, sizeof size);
}

static void skd_dxil_write_container(SKDDXIL* dxil) {
	const SKDUint32 minor = dxil->env->minor;
	SKDStream* const stream = dxil->base.stream;
	const SKDIRFunction* const entry = dxil->base.entry;
	const SKDOffset start = skd_stream_tell(stream);
	const SKDUint8 zero[16] = { 0 };
	SKDUint32 offsets[6] = { 0 };
	SKDDXILHeader header = { { 'D', 'X', 'B', 'C' }, { 0 }, 1, 0, 0, SKD_COUNTOF(offsets) };
	SKDHashState hash;
	skd_stream_write(stream, &header, sizeof header);
	skd_stream_write(stream, offsets, sizeof offsets);
	SKDOffset at = skd_dxil_begin_part(stream, start, &offsets[0], "SFI0");
	skd_stream_write_u64(stream, dxil->features);
	skd_dxil_end_part(stream, at);
	at = skd_dxil_begin_part(stream, start, &offsets[1], "ISG1");
	skd_dxil_write_signature(dxil, dxil->inputs, skd_vec_length(dxil->inputs), false);
	skd_dxil_end_part(stream, at);
	at = skd_dxil_begin_part(stream, start, &offsets[2], "OSG1");
	skd_dxil_write_signature(dxil, dxil->outputs, skd_vec_length(dxil->outputs), true);
	skd_dxil_end_part(stream, at);
	at = skd_dxil_begin_part(stream, start, &offsets[3], "PSV0");
	skd_dxil_write_psv(dxil);
	skd_dxil_end_part(stream, at);
	at = skd_dxil_begin_part(stream, start, &offsets[4], "HASH");
	const SKDOffset hash_at = at + 4;
	skd_stream_write_u32(stream, 0);
	skd_stream_write(stream, zero, 16);
	skd_dxil_end_part(stream, at);
	at = skd_dxil_begin_part(stream, start, &offsets[5], "DXIL");
	SKDDXILProgram program = {
		(SKDUint32)SKD_DXIL_STAGES[entry->stage].kind << 16 | 6 << 4 | minor, 0,
		{ 'D', 'X', 'I', 'L' }, 1 << 8 | minor, 16, 0
	};
	skd_stream_write(stream, &program, sizeof program);
	const SKDOffset bitcode = skd_stream_tell(stream);
	const SKDString layout = dxil->native_low_precision
		? SKD_STRING(SKD_DXIL_LAYOUT16)
		: SKD_STRING(SKD_DXIL_LAYOUT);
	const SKDString triple = SKD_STRING("dxil-ms-dx");
	program.bitcode_size = (SKDUint32)skd_llvmbc_write_module(dxil->llvm, triple, layout);
	program.size = (SKDUint32)(skd_stream_tell(stream) - at) / 4;
	skd_stream_write_at(stream, at, &program, sizeof program);
	skd_dxil_end_part(stream, at);
	const SKDOffset end = skd_stream_tell(stream);
	skd_hash_begin(&hash, SKD_HASH_MD5);
	skd_hash_stream(&hash, stream, bitcode, end);
	const SKDDigest digest = skd_hash_final(&hash);
	skd_stream_write_at(stream, hash_at, digest.bytes, 16);
	header.size = (SKDUint32)(end - start);
	skd_stream_write_at(stream, start, &header, sizeof header);
	skd_stream_write_at(stream, start + sizeof header, offsets, sizeof offsets);
	skd_hash_begin(&hash, SKD_HASH_DXBC);
	skd_hash_stream(&hash, stream, start + 20, end);
	const SKDDigest checksum = skd_hash_final(&hash);
	skd_stream_write_at(stream, start + 4, checksum.bytes, sizeof header.digest);
}

static void skd_dxil_prepare(void* udata, const SKDIRFunction* function) {
	SKDDXIL* const dxil = (SKDDXIL*)udata;
	const SKDLength count = skd_slice_length(function->values);
	dxil->flags |= dxil->compare_grad ? SKD_DXIL_COMPARE_GRAD : 0;
	dxil->compare_grad = false;
	skd_vec_resize(dxil->base.ctx, dxil->values, count);
	skd_memory_fill(dxil->values, 0, sizeof *dxil->values * count);
	skd_bitset_resize(dxil->base.ctx, &dxil->nonuniform, count);
	skd_ir_find_nonuniform(dxil->base.module, function, &dxil->nonuniform, dxil->base.ctx);
}

static SKDUint64 skd_dxil_extended(SKDDXIL* dxil, SKDDXILOp op, const SKDIRInst* inst) {
	SKDLLVMBCGen* const gen = dxil->llvm;
	const SKDBool carries = op == SKD_DXIL_OP_UADDC || op == SKD_DXIL_OP_USUBB;
	SKDUint64 a = 0;
	SKDUint64 b = 0;
	const SKDType* const operand = skd_llvmbc_spread(gen, inst, &a, &b);
	const SKDUint32 lanes = skd_type_lanes(operand);
	const SKDUint32 lowered = skd_llvmbc_lower(gen, operand);
	const SKDUint32 i1 = skd_llvmbc_int(gen, 1);
	const SKDUint32 i32 = skd_llvmbc_int(gen, 32);
	const SKDUint32 pair[2] = { i32, i32 };
	const SKDUint32 flagged[2] = { i32, i1 };
	const SKDUint32 ret = carries
		? skd_dxil_named(dxil, "dx.types.i32c", SKD_STRING(""), flagged, 2)
		: skd_dxil_named(dxil, "dx.types.twoi32", SKD_STRING(""), pair, 2);
	SKDUint64 lows[4];
	SKDUint64 highs[4];
	for (SKDUint32 i = 0; i < lanes; i++) {
		const SKDUint64 left = skd_dxil_lane(gen, i32, a, lanes, i);
		const SKDUint64 right = skd_dxil_lane(gen, i32, b, lanes, i);
		const SKDUint64 args[2] = { left, right };
		const SKDLLVMBCValues values = { args, 2 };
		const SKDUint64 call = skd_dxil_call(dxil, op, SKD_STRING("i32"), ret, values);
		if (carries) {
			lows[i] = skd_llvmbc_extract_value(gen, i32, call, 0);
			const SKDUint64 carry = skd_llvmbc_extract_value(gen, i1, call, 1);
			highs[i] = skd_llvmbc_zext(gen, carry, i32);
		} else {
			highs[i] = skd_llvmbc_extract_value(gen, i32, call, 0);
		}
	}
	const SKDLLVMBCValues parts = { highs, lanes };
	const SKDUint64 high = skd_llvmbc_build_vector(gen, lowered, parts);
	skd_llvmbc_map_value(gen, skd_ir_result(inst) + 1, high);
	return carries
		? skd_llvmbc_build_vector(gen, lowered, skd_agg(SKDLLVMBCValues){ lows, lanes })
		: skd_llvmbc_op(gen, SKD_IR_IMUL, a, b);
}

static const SKDDXILOp SKD_DXIL_OP_OF[] = {
#define SKD(name, text, commutes, effect, results, least, most, types, kinds, token, bools, sints, \
            uints, floats, spirv, std450, glsl, llvm, fixed, dxil, ...) \
	SKD_DXIL_OP_##dxil,
#include "tab/ir_opcode.inl"
};

static SKDUint64 skd_dxil_packed(SKDDXIL* dxil, SKDDXILOp op, const SKDIRInst* inst) {
	SKDLLVMBCGen* const gen = dxil->llvm;
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDType* const result = skd_llvmbc_result_type(gen, inst);
	const SKDUint32 i32 = skd_llvmbc_int(gen, 32);
	const SKDUint64 a = skd_llvmbc_value(gen, inst, 0);
	SKDUint32 returned = skd_llvmbc_lower(gen, result);
	SKDString overload = SKD_STRING("i32");
	SKDArray(SKDUint64, 5) args;
	skd_array_init(args);
	if (op == SKD_DXIL_OP_PACK4X8) {
		skd_array_push(args, skd_llvmbc_constant_int(gen, 8, opcode - SKD_IR_PACK8));
		for (SKDUint32 i = 0; i < 4; i++) {
			skd_array_push(args, skd_llvmbc_extract_element(gen, i32, a, i));
		}
		returned = i32;
	} else if (op == SKD_DXIL_OP_UNPACK4X8) {
		const SKDUint32 fields[4] = { i32, i32, i32, i32 };
		skd_array_push(args, skd_llvmbc_constant_int(gen, 8, opcode - SKD_IR_UNPACKU8));
		skd_array_push(args, a);
		returned = skd_dxil_named(dxil, "dx.types.fouri32", SKD_STRING(""), fields, 4);
	} else if (op == SKD_DXIL_OP_DOT2_ADD_HALF) {
		const SKDType* const operand = skd_llvmbc_operand_type(gen, inst, 0);
		const SKDUint32 lane = skd_llvmbc_scalar(gen, skd_type_scalar_of(operand));
		const SKDUint64 b = skd_llvmbc_value(gen, inst, 1);
		skd_array_push(args, skd_llvmbc_value(gen, inst, 2));
		for (SKDUint32 i = 0; i < 4; i++) {
			skd_array_push(args, skd_llvmbc_extract_element(gen, lane, i < 2 ? a : b, i % 2));
		}
		overload = SKD_STRING("f32");
	} else {
		const SKDUint64 b = skd_llvmbc_value(gen, inst, 1);
		skd_array_push(args, skd_llvmbc_value(gen, inst, 2));
		skd_array_push(args, a);
		skd_array_push(args, b);
	}
	const SKDLLVMBCValues values = { skd_array_begin(args), skd_array_length(args) };
	const SKDUint64 call = skd_dxil_call(dxil, op, overload, returned, values);
	return op != SKD_DXIL_OP_UNPACK4X8 ? call : skd_dxil_extract_lanes(dxil, i32, call, 0, 4);
}

static SKDUint64 skd_dxil_math(SKDDXIL* dxil, SKDDXILOp op, const SKDIRInst* inst) {
	SKDLLVMBCGen* const gen = dxil->llvm;
	if (op == SKD_DXIL_OP_PACK4X8 || op == SKD_DXIL_OP_UNPACK4X8
	        || op == SKD_DXIL_OP_DOT2_ADD_HALF || op == SKD_DXIL_OP_DOT4_ADD_I8_PACKED
	        || op == SKD_DXIL_OP_DOT4_ADD_U8_PACKED)
	{
		return skd_dxil_packed(dxil, op, inst);
	}
	const SKDLength first = skd_ir_names_type(skd_ir_opcode(inst));
	const SKDUint32 count = (SKDUint32)(skd_slice_length(skd_ir_operands(inst)) - first);
	const SKDScalarType scalar = skd_type_scalar_of(skd_llvmbc_operand_type(gen, inst, first));
	const SKDType* const result = skd_llvmbc_result_type(gen, inst);
	const SKDBool reversed = op == SKD_DXIL_OP_IBFE || op == SKD_DXIL_OP_UBFE
	                      || op == SKD_DXIL_OP_BFI;
	SKDUint32 widths[4];
	SKDUint64 values[4];
	SKDUint64 args[8];
	SKDUint64 parts[4];
	SKDUint32 lanes = 1;
	SKDUint8 text[8];
	for (SKDUint32 k = 0; k < count; k++) {
		const SKDLength at = first + (reversed ? count - 1 - k : k);
		widths[k] = skd_type_lanes(skd_llvmbc_operand_type(gen, inst, at));
		values[k] = skd_llvmbc_value(gen, inst, at);
		lanes = SKD_MAX(lanes, widths[k]);
	}
	const SKDUint32 lane = skd_llvmbc_scalar(gen, scalar);
	if (op == SKD_DXIL_OP_DOT2) {
		const SKDDXILOp dot = (SKDDXILOp)(SKD_DXIL_OP_DOT2 + lanes - 2);
		for (SKDUint32 i = 0; i < lanes * 2; i++) {
			args[i] = skd_llvmbc_extract_element(gen, lane, values[i / lanes], i % lanes);
		}
		const SKDString overload = skd_llvmbc_overload(text, scalar, 1);
		return skd_dxil_call(dxil, dot, overload, lane, skd_agg(SKDLLVMBCValues){ args, lanes * 2 });
	}
	const SKDUint32 ret = skd_llvmbc_scalar(gen, skd_type_scalar_of(result));
	const SKDBool legacy = op == SKD_DXIL_OP_LEGACY_F32_TO_F16 || op == SKD_DXIL_OP_LEGACY_F16_TO_F32;
	const SKDString overload = legacy ? SKD_STRING("") : skd_llvmbc_overload(text, scalar, 1);
	for (SKDUint32 i = 0; i < lanes; i++) {
		for (SKDUint32 k = 0; k < count; k++) {
			args[k] = skd_dxil_lane(gen, lane, values[k], widths[k], i);
		}
		parts[i] = skd_dxil_call(dxil, op, overload, ret, skd_agg(SKDLLVMBCValues){ args, count });
		if (op == SKD_DXIL_OP_FIRSTBIT_HI || op == SKD_DXIL_OP_FIRSTBIT_SHI) {
			const SKDUint64 clamp[2] = { parts[i], skd_llvmbc_i32(gen, 32) };
			parts[i] = skd_dxil_call(dxil, SKD_DXIL_OP_UMIN, overload, ret,
				skd_agg(SKDLLVMBCValues){ clamp, 2 });
			if (skd_ir_opcode(inst) != SKD_IR_ICLZ) {
				parts[i] = skd_llvmbc_op(gen, SKD_IR_ISUB, skd_llvmbc_i32(gen, 31), parts[i]);
			}
		}
	}
	const SKDUint32 lowered = skd_llvmbc_lower(gen, result);
	return skd_llvmbc_build_vector(gen, lowered, skd_agg(SKDLLVMBCValues){ parts, lanes });
}

static SKDUint64 skd_dxil_vote(SKDDXIL* dxil, SKDDXILOp op, const SKDIRInst* inst) {
	SKDLLVMBCGen* const gen = dxil->llvm;
	const SKDString none = SKD_STRING("");
	const SKDUint32 i32 = skd_llvmbc_int(gen, 32);
	const SKDUint32 fields[4] = { i32, i32, i32, i32 };
	const SKDLength n_operands = skd_slice_length(skd_ir_operands(inst));
	if (op == SKD_DXIL_OP_WAVE_ALL_BIT_COUNT) {
		const SKDUint64 test = skd_llvmbc_value(gen, skd_llvmbc_operand_def(gen, inst, 0), 0);
		const SKDBool prefix = skd_ir_index(inst, 1) == SKD_IR_SCAN_EXCLUSIVE;
		const SKDLLVMBCValues tests = { &test, 1 };
		return skd_dxil_call(dxil, (SKDDXILOp)(op + prefix), none, i32, tests);
	}
	const SKDUint64 test = n_operands != 0 ? skd_llvmbc_value(gen, inst, 0) : 0;
	const SKDLLVMBCValues tests = { &test, n_operands };
	if (op != SKD_DXIL_OP_WAVE_BALLOT) {
		return skd_dxil_call(dxil, op, none, skd_llvmbc_int(gen, 1), tests);
	}
	const SKDUint32 ret = skd_dxil_named(dxil, "dx.types.fouri32", none, fields, 4);
	const SKDUint64 ballot = skd_dxil_call(dxil, op, none, ret, tests);
	return skd_dxil_extract_lanes(dxil, i32, ballot, 0, 4);
}

static SKDBool skd_dxil_is_unsigned(SKDDXILOp op, SKDIROpcode opcode, SKDScalarType scalar) {
	if (opcode == SKD_IR_SIMDUMIN || opcode == SKD_IR_SIMDUMAX) {
		return true;
	}
	return op <= SKD_DXIL_OP_WAVE_PRODUCT && scalar.kind == SKD_SCALAR_KIND_UINT;
}

static SKDUint64 skd_dxil_wave(SKDDXIL* dxil, SKDDXILOp op, const SKDIRInst* inst) {
	SKDLLVMBCGen* const gen = dxil->llvm;
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDLength first = skd_ir_names_type(opcode);
	const SKDType* const type = skd_llvmbc_operand_type(gen, inst, first);
	const SKDScalarType scalar = skd_type_scalar_of(type);
	const SKDUint32 lanes = skd_type_lanes(type);
	const SKDBool quad = op == SKD_DXIL_OP_QUAD_READ_LANE_AT || op == SKD_DXIL_OP_QUAD_OP;
	const SKDBool widened = quad && scalar.kind == SKD_SCALAR_KIND_BOOL;
	const SKDScalarType carried = widened ? SKD_TYPE_U32_.scalar : scalar;
	const SKDUint32 vector = skd_llvmbc_vector(gen, lanes, skd_llvmbc_scalar(gen, carried));
	const SKDUint32 i1 = skd_llvmbc_int(gen, 1);
	const SKDUint64 value = skd_llvmbc_value(gen, inst, first);
	const SKDBool bitwise = op >= SKD_DXIL_OP_WAVE_AND && op <= SKD_DXIL_OP_WAVE_XOR;
	const SKDBool arithmetic = op >= SKD_DXIL_OP_WAVE_SUM && op <= SKD_DXIL_OP_WAVE_MAX;
	const SKDBool prefix = arithmetic && skd_ir_index(inst, 1) == SKD_IR_SCAN_EXCLUSIVE;
	SKDArray(SKDUint64, 3) args;
	SKDUint8 text[8];
	skd_array_init(args);
	skd_array_push(args, widened ? skd_llvmbc_zext(gen, value, vector) : value);
	if (op == SKD_DXIL_OP_WAVE_READ_LANE_AT || op == SKD_DXIL_OP_QUAD_READ_LANE_AT) {
		skd_array_push(args, skd_llvmbc_index_value(gen, inst, 1, 32));
	} else if (op == SKD_DXIL_OP_QUAD_OP) {
		skd_array_push(args, skd_llvmbc_i8(gen, skd_ir_index(inst, 1)));
	} else if (bitwise || arithmetic) {
		const SKDUint32 kind = op - (bitwise ? SKD_DXIL_OP_WAVE_AND : SKD_DXIL_OP_WAVE_SUM);
		skd_array_push(args, skd_llvmbc_i8(gen, kind));
	}
	if (arithmetic) {
		skd_array_push(args, skd_llvmbc_i8(gen, skd_dxil_is_unsigned(op, opcode, scalar)));
	}
	const SKDString overload = skd_llvmbc_overload(text, carried, lanes);
	const SKDBool equal = op == SKD_DXIL_OP_WAVE_ALL_EQUAL;
	const SKDUint32 ret = equal ? skd_llvmbc_vector(gen, lanes, i1) : vector;
	const SKDDXILOp called = prefix ? SKD_DXIL_OP_WAVE_PREFIX : op;
	const SKDLLVMBCValues values = { skd_array_begin(args), skd_array_length(args) };
	const SKDUint64 result = skd_dxil_call(dxil, called, overload, ret, values);
	if (widened) {
		return skd_llvmbc_trunc(gen, result, skd_llvmbc_lower(gen, type));
	} else if (!equal || lanes == 1) {
		return result;
	}
	SKDUint64 all = skd_llvmbc_extract_element(gen, i1, result, 0);
	for (SKDUint32 i = 1; i < lanes; i++) {
		all = skd_llvmbc_op(gen, SKD_IR_BAND, all, skd_llvmbc_extract_element(gen, i1, result, i));
	}
	return all;
}

static void skd_dxil_barrier(SKDDXIL* dxil, SKDBool sync, SKDUint32 scope, SKDUint32 semantics) {
	const SKDBool compute = dxil->base.entry->stage == SKD_IR_STAGE_COMPUTE;
	const SKDUint32 uav = semantics & (SKD_IR_SEMANTICS_STORAGE | SKD_IR_SEMANTICS_IMAGE)
		? SKD_DXIL_UAV_MEMORY
		: 0;
	const SKDUint32 shared = compute && (semantics & SKD_IR_SEMANTICS_WORKGROUP)
		? SKD_DXIL_GROUP_SHARED_MEMORY
		: 0;
	const SKDUint32 types = uav | shared;
	const SKDUint32 reach = scope == SKD_IR_SCOPE_DISPATCH || !compute
		? SKD_DXIL_DEVICE_SCOPE
		: SKD_DXIL_GROUP_SCOPE;
	const SKDUint32 flags = (sync ? SKD_DXIL_GROUP_SYNC : 0) | (types != 0 ? reach : 0);
	const SKDUint64 memory = skd_llvmbc_i32(dxil->llvm, types);
	const SKDUint64 ordering = skd_llvmbc_i32(dxil->llvm, flags);
	const SKDUint64 args[2] = { memory, ordering };
	const SKDLLVMBCValues values = { args, 2 };
	if (flags != 0) {
		skd_dxil_call(dxil, SKD_DXIL_OP_BARRIER_BY_TYPE, SKD_STRING(""), 0, values);
	}
}

static SKDUint64 skd_dxil_fence(SKDDXIL* dxil, const SKDIRInst* inst) {
	const SKDBool sync = skd_ir_opcode(inst) == SKD_IR_BARRIER;
	const SKDLength n_operands = skd_slice_length(skd_ir_operands(inst));
	const SKDUint32 scope = skd_llvmbc_scope(dxil->llvm, inst, n_operands - 2);
	if (sync && skd_llvmbc_scope(dxil->llvm, inst, 0) == SKD_IR_SCOPE_SIMDGROUP) {
		return skd_dxil_fail(dxil, "the DXIL target has no barrier for the threads of a simdgroup");
	}
	skd_dxil_barrier(dxil, sync, scope, skd_ir_index(inst, n_operands - 1));
	return SKD_LLVMBC_NOTHING;
}

static SKDUint64 skd_dxil_atomic(SKDDXIL* dxil, SKDDXILOp op, const SKDIRInst* inst) {
	SKDLLVMBCGen* const gen = dxil->llvm;
	const SKDLength n_operands = skd_slice_length(skd_ir_operands(inst));
	const SKDType* const target = skd_type_nonref(skd_llvmbc_operand_type(gen, inst, 0));
	const SKDScalarType scalar = skd_type_scalar_of(target);
	const SKDLLVMBCAddress* const address = skd_llvmbc_address(gen, inst, 0);
	const SKDIRInst* const def = skd_llvmbc_operand_def(gen, inst, 0);
	const SKDBool texel = def && skd_ir_opcode(def) == SKD_IR_TEXEL;
	const SKDBool swaps = op == SKD_DXIL_OP_ATOMIC_CMPXCHG;
	const SKDBool int64 = scalar.bits == 64;
	const SKDUint32 scope = skd_llvmbc_scope(dxil->llvm, inst, n_operands - 2);
	const SKDUint32 semantics = skd_ir_index(inst, n_operands - 1);
	SKDUint8 text[8];
	if (scalar.kind == SKD_SCALAR_KIND_FLOAT || scalar.bits < 32) {
		const SKDString name = SKD_IR_OPCODES[skd_ir_opcode(inst)].name;
		return skd_dxil_fail(dxil, "the DXIL target does not have '{}' on '{}'", name, target);
	} else if (texel && skd_slice_length(skd_ir_operands(def)) == 3) {
		return skd_dxil_fail(dxil, "the DXIL target has no atomics on texels of multisampled images");
	}
	skd_dxil_barrier(dxil, false, scope, semantics & SKD_IR_SEMANTICS_RELEASES ? semantics : 0);
	const SKDUint64 value = skd_llvmbc_value(gen, inst, 1 + swaps);
	const SKDUint64 compare = swaps ? skd_llvmbc_value(gen, inst, 1) : 0;
	SKDUint64 result = 0;
	if (!address && !texel) {
		const SKDUint64 pointer = skd_llvmbc_value(gen, inst, 0);
		dxil->flags |= int64 ? SKD_DXIL_ATOMIC_INT64_ON_GROUP_SHARED : 0;
		result = swaps
			? skd_llvmbc_compare_exchange(gen, pointer, compare, value)
			: skd_llvmbc_atomic(gen, SKD_DXIL_ATOMICS[op - SKD_DXIL_OP_ATOMIC_ADD], pointer, value);
	} else {
		const SKDUint64 undef = skd_llvmbc_constant_undef(gen, skd_llvmbc_int(gen, 32));
		SKDUint64 at[3] = { undef, undef, undef };
		SKDUint64 handle;
		if (texel) {
			const SKDType* const image = skd_llvmbc_operand_type(gen, def, 0);
			const SKDDXILValue* const record = &dxil->values[skd_ir_index(def, 0)];
			if (record->image) {
				const SKDIRGlobal* const global =
					skd_slice_load(dxil->base.module->globals, record->image - 1);
				skd_gen_check_format(&dxil->base, skd_ir_bind_format(global->binding), SKD_IR_FORMAT_DXIL,
					SKD_STRING("DXIL"), true, SKD_STATUS_GEN);
			}
			handle = skd_dxil_image_handle(dxil, def, image);
			skd_dxil_coordinates(dxil, image, skd_llvmbc_value(gen, def, 1), undef, at);
		} else {
			handle = address->base;
			at[0] = skd_llvmbc_index_add(gen, address->dynamic, address->offset);
			skd_dxil_buffer_resource(dxil, address)->used_by_atomic64 |= int64;
		}
		const SKDString overload = skd_llvmbc_overload(text, scalar, 1);
		const SKDUint32 ret = skd_llvmbc_scalar(gen, scalar);
		if (swaps) {
			const SKDUint64 args[6] = { handle, at[0], at[1], at[2], compare, value };
			result = skd_dxil_call(dxil, op, overload, ret, skd_agg(SKDLLVMBCValues){ args, 6 });
		} else {
			const SKDUint64 kind = skd_llvmbc_i32(gen, op - SKD_DXIL_OP_ATOMIC_ADD);
			const SKDUint64 args[6] = { handle, kind, at[0], at[1], at[2], value };
			result = skd_dxil_call(dxil, op, overload, ret, skd_agg(SKDLLVMBCValues){ args, 6 });
		}
	}
	skd_dxil_barrier(dxil, false, scope, semantics & SKD_IR_SEMANTICS_ACQUIRES ? semantics : 0);
	return result;
}

static SKDUint64 skd_dxil_translate(void* udata, const SKDIRInst* inst) {
	SKDDXIL* const dxil = (SKDDXIL*)udata;
	SKDLLVMBCGen* const gen = dxil->llvm;
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDDXILOp op = SKD_DXIL_OP_OF[opcode];
	switch (opcode) {
	case SKD_IR_ACCESS: case SKD_IR_LOAD: case SKD_IR_STORE: case SKD_IR_EXTRACT:
		return skd_dxil_memory(dxil, inst);
	case SKD_IR_BITCAST: {
		const SKDType* const type = skd_llvmbc_operand_type(gen, inst, 1);
		const SKDType* const result = skd_llvmbc_result_type(gen, inst);
		const SKDBool from_handle = skd_type_is_handle(type);
		const SKDType* const slot = from_handle ? result : type;
		const SKDUint32 i32 = skd_llvmbc_int(gen, 32);
		if (!from_handle && !skd_type_is_handle(result)) {
			return 0;
		} else if (from_handle && skd_dxil_is_bound(&dxil->values[skd_ir_index(inst, 1)])) {
			return skd_dxil_fail(dxil, "'{}' is bound to the entry point and has no handle to store",
				type);
		} else if (slot->kind != SKD_TYPE_KIND_SCALAR || skd_type_scalar_of(slot).bits != 32) {
			return 0;
		} else if (slot == type) {
			const SKDUint64 value = skd_llvmbc_value(gen, inst, 1);
			const SKDUint64 zero = skd_llvmbc_i32(gen, 0);
			const SKDUint64 parts[2] = { value, zero };
			const SKDUint32 pair = skd_llvmbc_vector(gen, 2, i32);
			return skd_llvmbc_build_vector(gen, pair, skd_agg(SKDLLVMBCValues){ parts, 2 });
		}
		return skd_llvmbc_extract_element(gen, i32, skd_llvmbc_value(gen, inst, 1), 0);
	}
	case SKD_IR_LAYER: case SKD_IR_SAMPLED: case SKD_IR_IMGLOAD: case SKD_IR_IMGSTORE:
		return skd_dxil_image(dxil, inst);
	case SKD_IR_QUERYSIZE: case SKD_IR_QUERYLEVELS: case SKD_IR_QUERYSAMPLES:
		return skd_dxil_query(dxil, inst);
	case SKD_IR_SAMPLE: case SKD_IR_SAMPLELOD: case SKD_IR_GATHER: case SKD_IR_QUERYLOD:
	case SKD_IR_SPARSESAMPLE: case SKD_IR_SPARSESAMPLELOD: case SKD_IR_SPARSEGATHER:
	case SKD_IR_SAMPLECMP: case SKD_IR_SAMPLECMPLOD: case SKD_IR_GATHERCMP:
	case SKD_IR_SPARSESAMPLECMP: case SKD_IR_SPARSESAMPLECMPLOD: case SKD_IR_SPARSEGATHERCMP:
		return skd_dxil_sample(dxil, inst);
	case SKD_IR_SLOT: return skd_llvmbc_value(gen, inst, 0);
	case SKD_IR_NURI:
		if (!skd_ir_is_literal_at(inst, 0)) {
			dxil->values[skd_ir_result(inst)] = dxil->values[skd_ir_index(inst, 0)];
		}
		return skd_llvmbc_value(gen, inst, 0);
	case SKD_IR_IADDC: case SKD_IR_ISUBB: case SKD_IR_IMULE: case SKD_IR_UMULE:
		return skd_dxil_extended(dxil, op, inst);
	case SKD_IR_ISHELPERLANE: {
		const SKDLLVMBCValues values = { SKD_NULLPTR, 0 };
		return skd_dxil_call(dxil, op, SKD_STRING("i1"), skd_llvmbc_int(gen, 1), values);
	}
	case SKD_IR_DEMOTE: {
		const SKDUint64 yes = skd_llvmbc_constant_int(gen, 1, 1);
		const SKDLLVMBCValues values = { &yes, 1 };
		return skd_dxil_call(dxil, SKD_DXIL_OP_DISCARD, SKD_STRING(""), 0, values);
	}
	case SKD_IR_BARRIER: case SKD_IR_FENCE: return skd_dxil_fence(dxil, inst);
	case SKD_IR_SIMDELECT: case SKD_IR_SIMDALL: case SKD_IR_SIMDANY: case SKD_IR_SIMDBALLOT:
	case SKD_IR_SIMDBALLOTCOUNT: return skd_dxil_vote(dxil, op, inst);
	default:
		if (op == SKD_DXIL_OP_NONE) {
			return 0;
		} else if (skd_ir_is_atomic(opcode)) {
			return skd_dxil_atomic(dxil, op, inst);
		} else if (opcode >= SKD_IR_SIMDELECT && opcode <= SKD_IR_QUADSWAP) {
			return skd_dxil_wave(dxil, op, inst);
		}
		return skd_dxil_math(dxil, op, inst);
	}
}

static const SKDLLVMBCTarget SKD_DXIL_TARGET = {
	SKD_STRING_INIT("DXIL"), SKD_LLVMBC_LLVM37, 32, SKD_DXIL_SPACES,
	SKD_LLVMBC_SPLIT_AGGREGATES | SKD_LLVMBC_ZERO_UNDEF | SKD_LLVMBC_HIDDEN_CONTEXTS,
	skd_dxil_prepare, skd_dxil_lower_argument, skd_dxil_bind, skd_dxil_lower_return,
	skd_dxil_translate, SKD_NULLPTR, skd_dxil_lower_buffer
};

static void skd_dxil_run(void* udata, SKDLLVMBCGen* gen, const SKDIRFunction* entry) {
	SKDDXIL* const dxil = (SKDDXIL*)udata;
	const SKDUint32 pointer = skd_llvmbc_pointer(gen, skd_llvmbc_int(gen, 8), 0);
	const SKDType* const result = skd_type_result(entry->symbol.type);
	const SKDBool vertex = entry->stage == SKD_IR_STAGE_VERTEX;
	dxil->llvm = gen;
	dxil->base.entry = entry;
	dxil->handle_type = skd_dxil_named(dxil, "dx.types.Handle", SKD_STRING(""), &pointer, 1);
	SKDUint32 n_distances = 0;
	for skd_slice_enumerate(i, entry->outputs) {
		const SKDIRBinding binding = skd_slice_load(entry->outputs, i);
		const SKDBool builtin = binding.kind == SKD_IR_BIND_BUILTIN;
		const SKDBool depth = builtin && binding.number == SKD_IR_BUILTIN_DEPTH;
		SKDDXILSemantic semantic = binding.kind == SKD_IR_BIND_COLOR
			? SKD_DXIL_COLOR
			: SKD_DXIL_TEXCOORD;
		if (depth) {
			semantic = SKD_DXIL_DEPTHS[skd_ir_depth(entry)];
		} else if (builtin) {
			semantic = SKD_DXIL_BUILTINS[binding.number];
		}
		if (!vertex) {
			semantic.interpolate = 0;
		} else if (!builtin) {
			semantic.interpolate = SKD_DXIL_INTERPOLATIONS[binding.interpolate][binding.sampling];
		}
		const SKDType* const field = skd_type_member(result, i);
		const SKDBool array = builtin && field->kind == SKD_TYPE_KIND_ARRAY;
		const SKDType* each = field;
		SKDUint32 lanes = 1;
		if (array) {
			each = skd_type_elem(field);
			lanes = (SKDUint32)skd_type_length(field);
		}
		const SKDUint32 index = builtin ? 0 : binding.number + skd_ir_bind_index(binding);
		const SKDBool distance = semantic.kind == SKD_DXIL_CLIP_DISTANCE
		                      || semantic.kind == SKD_DXIL_CULL_DISTANCE;
		const SKDBool viewport = semantic.kind == SKD_DXIL_VIEWPORT_ARRAY_INDEX
		                      || semantic.kind == SKD_DXIL_RENDER_TARGET_ARRAY_INDEX;
		dxil->flags |= viewport ? SKD_DXIL_VIEWPORT_AND_RT_ARRAY_INDEX : 0;
		if (skd_string_length(semantic.name) == 0) {
			continue;
		}
		const SKDBool counted = builtin && !skd_type_is_float(each);
		const SKDType* const lane = counted ? &SKD_TYPE_U32 : each;
		for (SKDUint32 first = 0; first < lanes; first += 4) {
			const SKDUint32 id = skd_dxil_element(dxil, true, &semantic, index + first / 4, lane);
			SKDDXILElement* const element = &dxil->outputs[id];
			element->field = (SKDUint32)i;
			element->lane = (SKDUint8)first;
			if (array) {
				element->columns = (SKDUint8)SKD_MIN(lanes - first, 4);
			}
			n_distances += distance;
		}
	}
	if (n_distances > 2) {
		skd_dxil_fail(dxil, "the DXIL target cannot pack clip and cull distances into two rows yet");
	}
	skd_llvmbc_translate(gen, skd_llvmbc_void(gen));
	skd_dxil_metadata(dxil);
	skd_dxil_write_container(dxil);
}

#define SKD_DXIL_SCRATCH(o, V, H, M, S) \
	V(o, inputs, SKDDXILElement, 8) V(o, outputs, SKDDXILElement, 8) \
	V(o, resources, SKDDXILResource, 8) V(o, resource_of, SKDUint32, 16) \
	V(o, sampler_of, SKDUint32, 16) V(o, values, SKDDXILValue, 64) H(o, rows)

static void skd_dxil_execute(SKDStack* stack, void* udata) {
	(void)stack;
	SKDDXIL* const dxil = (SKDDXIL*)udata;
	SKDContext* const ctx = dxil->base.ctx;
	const SKDLength n_globals = skd_slice_length(dxil->base.module->globals);
	skd_acquire_scratch_members(SKD_DXIL_SCRATCH, dxil)
	dxil->nonuniform = skd_acquire_scratch_bitset(ctx, 0);
	skd_vec_resize(ctx, dxil->resource_of, n_globals);
	skd_vec_resize(ctx, dxil->sampler_of, n_globals);
	dxil->counts = skd_ir_bind_counts(dxil->base.module);
	dxil->env = SKD_DXIL_ENVS;
	if (!skd_dxil_find_env(dxil->base.options, &dxil->env)) {
		skd_dxil_fail(dxil, "there is no DXIL environment by that name");
	}
	skd_llvmbc_generate(dxil->base, &SKD_DXIL_TARGET, skd_dxil_run, dxil);
	skd_release_scratch_bitset(ctx, &dxil->nonuniform);
	skd_release_scratch_members(SKD_DXIL_SCRATCH, dxil)
}

SKDStatus skd_gen_dxil(SKDGenerator base) {
	SKDDXIL dxil;
	return skd_gen_execute(&dxil.base, sizeof dxil, base, skd_dxil_execute);
}

#undef SKD_DXIL_SCRATCH
