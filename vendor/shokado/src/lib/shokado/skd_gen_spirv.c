#include "skd_gen.h"
#include "skd_const.h"
#include "skd_math.h"
#include "skd_context.h"
#include "skd_stream.h"
#include "skd_system.h"
#include "skd_table.h"
#include "skd_type.h"
#include "skd_ir.h"

typedef struct SKDSPIRV            SKDSPIRV;
typedef struct SKDSPIRVKey         SKDSPIRVKey;
typedef struct SKDSPIRVLookup      SKDSPIRVLookup;
typedef struct SKDSPIRVStruct      SKDSPIRVStruct;
typedef struct SKDSPIRVValue       SKDSPIRVValue;
typedef struct SKDSPIRVIndex       SKDSPIRVIndex;
typedef struct SKDSPIRVSelection   SKDSPIRVSelection;
typedef struct SKDSPIRVLoop        SKDSPIRVLoop;
typedef struct SKDSPIRVEnvironment SKDSPIRVEnvironment;

enum SKDSPIRVOp {
	SKD_SPV_OP_NONE = 0,
#define SKD(name, number) SKD_SPV_OP_##name = number,
#include "tab/spirv_op.inl"
};
typedef enum SKDSPIRVOp SKDSPIRVOp;

static const struct {
	SKDUint16       code;
	SKDUint16       number;
	SKDGenExtension extension;
} SKD_SPIRV_OPCODES[] = {
#define SKD(name, text, commutes, effect, results, least, most, types, kinds, token, bools, sints, \
            uints, floats, spirv, std450, glsl, llvm, fixed, dxil, air, extension, ...) \
	{ SKD_SPV_OP_##spirv, std450, SKD_GEN_EXT_##extension },
#include "tab/ir_opcode.inl"
};

static const SKDUint32 SKD_SPIRV_FAST_MATH_MODES[] = {
#define SKD(name, text, selector, llvm, dxil, spirv) spirv,
#include "tab/ir_fast.inl"
};

#define SKD_SPIRV_FINITE (SKD_IR_FAST_NONANS | SKD_IR_FAST_NOINFS | SKD_IR_FAST_NOSIGNEDZERO)

#define skd_spirv_code(op) SKD_SPIRV_OPCODES[SKD_IR_##op].code

static const struct {
	SKDString name;
	SKDUint32 capability;
	SKDUint32 core;
	SKDString set;
} SKD_SPIRV_REQUIREMENTS[] = {
#define SKD(name, glsl, es, spirv, capability, core, set) \
	{ SKD_STRING_INIT(spirv), capability, core, SKD_STRING_INIT(set) },
#include "tab/gen_extension.inl"
};

// Values from the SPIR-V specification.
enum SKDSPIRVClass {
	SKD_SPV_UNIFORM_CONSTANT = 0,
	SKD_SPV_INPUT            = 1,
	SKD_SPV_UNIFORM          = 2,
	SKD_SPV_OUTPUT           = 3,
	SKD_SPV_WORKGROUP        = 4,
	SKD_SPV_PRIVATE          = 6,
	SKD_SPV_PUSH_CONSTANT    = 9,
	SKD_SPV_FUNCTION         = 7,
	SKD_SPV_IMAGE            = 11,
	SKD_SPV_STORAGE_BUFFER   = 12
};

enum SKDSPIRVDecoration {
	SKD_SPV_BLOCK           = 2,
	SKD_SPV_BUFFER_BLOCK    = 3,
	SKD_SPV_COL_MAJOR       = 5,
	SKD_SPV_ARRAY_STRIDE    = 6,
	SKD_SPV_MATRIX_STRIDE   = 7,
	SKD_SPV_BUILT_IN        = 11,
	SKD_SPV_VOLATILE        = 21,
	SKD_SPV_NON_WRITABLE    = 24,
	SKD_SPV_NON_READABLE    = 25,
	SKD_SPV_NO_PERSPECTIVE  = 13,
	SKD_SPV_FLAT            = 14,
	SKD_SPV_INVARIANT       = 18,
	SKD_SPV_LOCATION        = 30,
	SKD_SPV_INDEX           = 32,
	SKD_SPV_BINDING         = 33,
	SKD_SPV_DESCRIPTOR_SET  = 34,
	SKD_SPV_OFFSET          = 35,
	SKD_SPV_FP_FAST_MATH    = 40,
	SKD_SPV_NO_CONTRACTION  = 42,
	SKD_SPV_NON_UNIFORM     = 5300,
	SKD_SPV_ARRAY_STRIDE_ID = 5124
};

enum SKDSPIRVBuiltIn {
	SKD_SPV_HELPER_INVOCATION = 23
};

enum SKDSPIRVCapability {
	SKD_SPV_SHADER                   = 1,
	SKD_SPV_FLOAT16                  = 9,
	SKD_SPV_INT64                    = 11,
	SKD_SPV_INT16                    = 22,
	SKD_SPV_GATHER_EXTENDED          = 25,
	SKD_SPV_STORAGE_MULTISAMPLE      = 27,
	SKD_SPV_IMAGE_CUBE_ARRAY         = 34,
	SKD_SPV_INT8                     = 39,
	SKD_SPV_SAMPLED1D                = 43,
	SKD_SPV_IMAGE1D                  = 44,
	SKD_SPV_SAMPLED_CUBE_ARRAY       = 45,
	SKD_SPV_IMAGE_MS_ARRAY           = 48,
	SKD_SPV_STORAGE_EXTENDED_FORMATS = 49,
	SKD_SPV_READ_WITHOUT_FORMAT      = 55, // StorageImageReadWithoutFormat
	SKD_SPV_WRITE_WITHOUT_FORMAT     = 56, // StorageImageWriteWithoutFormat
	SKD_SPV_DOT_INPUT_ALL            = 6016,
	SKD_SPV_DOT_INPUT_PACKED         = 6018
};

enum SKDSPIRVBuiltin {
	SKD_SPV_SAMPLER_HEAP  = 5122,
	SKD_SPV_RESOURCE_HEAP = 5123
};

enum SKDSPIRVMode {
	SKD_SPV_SIGNED_ZERO_INF_NAN_PRESERVE = 4461,
	SKD_SPV_FP_FAST_MATH_DEFAULT         = 6028
};

enum SKDSPIRVImageOperand {
	SKD_SPV_LOD    = 0x2,
	SKD_SPV_SAMPLE = 0x40
};

// Types have no explicit layout or are laid out for buffers by std430 or std140 rules. Laid-out
// types are separate copies because buffers cannot contain b32 and aggregates in buffers need
// offsets and strides.
enum SKDSPIRVLayout {
	SKD_SPV_NO_LAYOUT,
	SKD_SPV_EXPLICIT,
	SKD_SPV_SPECIAL // salt for the keys of what is made once and is not a type
};
typedef enum SKDSPIRVLayout SKDSPIRVLayout;

enum SKDSPIRVSection {
	SKD_SPIRV_CAPABILITIES,
	SKD_SPIRV_EXTENSIONS,
	SKD_SPIRV_IMPORTS,
	SKD_SPIRV_MODEL,
	SKD_SPIRV_ENTRIES,
	SKD_SPIRV_MODES,
	SKD_SPIRV_NAMES,
	SKD_SPIRV_DECORATIONS,
	SKD_SPIRV_GLOBALS,
	SKD_SPIRV_FUNCTIONS,
	SKD_SPIRV_HEAD,   // OpFunction and parameters of the function being written
	SKD_SPIRV_LOCALS, // OpVariables at the start of the first block
	SKD_SPIRV_BODY,   // everything else in the body
	SKD_SPIRV_SECTION_COUNT
};
typedef enum SKDSPIRVSection SKDSPIRVSection;

struct SKDSPIRVKey {
	SKDLength first; // into SKDSPIRV::key_words
	SKDLength count;
	SKDUint32 id;
};

struct SKDSPIRVLookup {
	const SKDSPIRV*  spirv;
	const SKDUint32* words;
	SKDLength        count;
};

struct SKDSPIRVStruct {
	SKDUint32 id;
	SKDUint16 declared;
	SKDBool   int8;
};

// Each index from the base is either a literal or the ID of a value.
struct SKDSPIRVIndex {
	SKDUint32 literal; // set when value is the index itself
	SKDUint32 value;
	SKDUint32 type;    // type of the value ID
	SKDUint32 parent;  // the index before it in its chain, plus 1, or 0 for the first
};

// The base of every pointer value is recorded.
struct SKDSPIRVValue {
	SKDUint32 id;
	SKDUint32 base;  // variable or parameter the pointer starts from
	SKDUint32 sampler;
	SKDUint32 last;  // index of the chain in SKDSPIRV::indexes, linked back to the first
	SKDUint32 count;
	SKDUint8  space; // storage class of the pointer
	SKDUint8  layout;
	SKDUint8  chain; // read by something other than an access and needs an access chain
	SKDUint8  read;  // used as something other than the value a store writes
	SKDUint8  heap;
	SKDUint8  format;
	SKDUint8  joined;
	SKDUint8  depth;
};

// Label of the last block before the merge for each arm of an if, or 0 for arms that do not get
// there.
struct SKDSPIRVSelection {
	SKDUint32 labels[2];
	SKDUint32 merge;
	SKDUint32 arm; // arm being written
};

struct SKDSPIRVLoop {
	SKDUint32 merge;
	SKDUint32 continue_target;
	SKDUint32 header;
	SKDLength continues; // into SKDSPIRV::labels, one per continue edge
	SKDLength breaks;    // into SKDSPIRV::labels, one per break edge
};

struct SKDSPIRVEnvironment {
	SKDString     name;
	SKDUint32     version; // default SPIR-V, as 100 to 160
	SKDUint32     max_version;
	SKDBool       vulkan;
	SKDBool       float_controls2;
	SKDBool       scalar;
	SKDLowerFlags missing;
	SKDLowerFlags native;
};

// Capability numbers stay below SKD_SPIRV_CAPABILITY_LIMIT, and modules declare at most
// SKD_SPIRV_EXTENSION_LIMIT extensions. Raise these when a new capability or extension needs it.
#define SKD_SPIRV_CAPABILITY_LIMIT 8192
#define SKD_SPIRV_EXTENSION_LIMIT  16

// The word count of an instruction, its own first word included, is a 16-bit field.
#define SKD_SPIRV_WORD_LIMIT 0xffffu

struct SKDSPIRV {
	SKDGenerator                      base;
	const SKDSPIRVEnvironment*        environment;
	SKDIRBindCounts                   counts;
	SKDUint32                         immediate_block;
	SKDUint32                         version;                           // as 100 to 160
	SKDUint32                         bound;
	SKDUint32                         io_first;
	SKDUint32                         io_count;
	SKDUint32                         imports[SKD_GEN_EXT_COUNT];        // extended instruction sets, once made
	SKDUint32                         label;                             // label of the block being written
	SKDUint64                         n_constituents;
	SKDUint64                         capabilities[SKD_SPIRV_CAPABILITY_LIMIT / 64];
	SKDString                         extensions[SKD_SPIRV_EXTENSION_LIMIT];
	SKDLength                         n_extensions;
	SKDBool                           bindless;
	SKDBool                           subgroups;                         // set when the entry or a function it calls reads a simdgroup builtin
	SKDBool                           float_controls2;
	SKDBool                           preserve;
	SKDUint32                         float_widths;
	SKDUint32                         fast_math;
	SKDUint32                         fast;
	SKDUint32                         fast_math_default;
	SKDUint32                         inputs[SKD_IR_CONTEXT_COUNT];
	SKDUint32                         helper;
	SKDBool                           demotes;
	SKDVec(SKDUint32)                 sections[SKD_SPIRV_SECTION_COUNT]; // one each, backed by a scratch arena of the context
	SKDVec(SKDUint32)                 key_words;                         // backed by a scratch arena of the context
	SKDVec(SKDSPIRVKey)               keys;                              // backed by a scratch arena of the context
	SKDTable                          key_ids;                           // backed by a scratch arena of the context
	SKDTable                          global_of;                         // global of each variable in variable_of, by its ID, backed by a scratch arena of the context
	SKDSet(SKDUint64)                 nulls;                             // IDs of zero-bit constants, backed by a scratch arena of the context
	SKDMap(SKDUint64, SKDSPIRVStruct) structs;                           // backed by a scratch arena of the context
	SKDVec(SKDSPIRVValue)             values;                            // one per value of the function being written, backed by a scratch arena of the context
	SKDVec(SKDBool)                   constants;                         // one per value, true for a constant of the module, backed by a scratch arena of the context
	SKDBitset                         nonuniform;
	SKDBitset                         invariant;
	SKDVec(SKDSPIRVIndex)             indexes;                           // backed by a scratch arena of the context
	SKDVec(SKDUint32)                 functions;                         // ID of each function once called, backed by a scratch arena of the context
	SKDVec(SKDUint32)                 callees;                           // functions in the order they are written, backed by a scratch arena of the context
	SKDVec(SKDUint32)                 interfaces;                        // Input and Output variables of the entry, backed by a scratch arena of the context
	SKDVec(SKDUint32)                 globals;                           // every other global variable, backed by a scratch arena of the context
	SKDVec(SKDSPIRVSelection)         selections;                        // ifs around the code being written, backed by a scratch arena of the context
	SKDVec(SKDSPIRVLoop)              loops;                             // loops around that code, backed by a scratch arena of the context
	SKDVec(SKDUint32)                 labels;                            // source blocks of the continue and break edges of each loop, backed by a scratch arena of the context
	SKDSPIRVSelection                 last_selection;                    // the if just finished, for the PHIs after it
	SKDSPIRVLoop                      last_loop;                         // the loop just finished, for the PHIs after it
	SKDUint32                         outputs[SKD_SPIRV_OUTPUT_LIMIT];   // Output variables of the entry, in field order
	SKDUint32                         main;                              // ID of the entry function
	SKDVec(SKDUint32)                 variable_of;                       // per global, the variable of a bound buffer or image, backed by a scratch arena of the context
	SKDVec(SKDUint32)                 blocks;                            // per global, the block struct of a bound buffer, backed by a scratch arena of the context
	SKDVec(SKDUint8)                  access;                            // per global, 1 when read and 2 when written, backed by a scratch arena of the context
	SKDVec(SKDUint8)                  samples;
	SKDVec(SKDUint8)                  formats;
	SKDVec(SKDIRImmediate)            immediates;
};

static const SKDUint32 SKD_SPIRV_SCOPES[] = {
#define SKD(name, text, spirv, ...) spirv,
#include "tab/ir_scope.inl"
};

static const SKDUint32 SKD_SPIRV_STAGES[] = {
#define SKD(name, text, air, library, dxil, kind, spirv) spirv,
#include "tab/ir_stage.inl"
};

static const SKDSPIRVEnvironment SKD_SPIRV_ENVIRONMENTS[] = {
#define SKD(name, version, max_version, vulkan, float_controls2, scalar, missing, native) \
	{ \
		SKD_STRING_INIT(name), version, max_version, vulkan, float_controls2, scalar, \
		SKD_LOWER_FLAGS(SKD_LOWERS_##missing), SKD_LOWER_FLAGS(SKD_LOWERS_##native) \
	},
#include "tab/spirv_environment.inl"
};

static const SKDSPIRVEnvironment* skd_spirv_find_environment(const SKDGenOptions* options) {
	const SKDString name = skd_string_length(options->environment) != 0
		? options->environment
		: SKD_STRING("vulkan1.0");
	for (SKDLength n = SKD_COUNTOF(SKD_SPIRV_ENVIRONMENTS), i = 0; i < n; i++) {
		if (skd_string_equal(SKD_SPIRV_ENVIRONMENTS[i].name, name)) {
			return &SKD_SPIRV_ENVIRONMENTS[i];
		}
	}
	return SKD_NULLPTR;
}

void skd_gen_spirv_environment(const SKDGenOptions* options, SKDGenEnvironment* environment) {
	const SKDSPIRVEnvironment* const found = skd_spirv_find_environment(options);
	if (!found) {
		return;
	}
	environment->missing = found->missing;
	environment->native = found->native;
	environment->api = found->vulkan ? SKD_GEN_API_VK : SKD_GEN_API_GL;
	if (found->vulkan && options->vk_shader_integer_functions2) {
		static const SKDLowerFlags INTEL_FINDS = SKD_LOWER_FLAGS(SKD_LOWERS_FIND);
		environment->missing = skd_lower_join(environment->missing, INTEL_FINDS);
	}
}

#define skd_spirv_acquire(spirv) skd_acquire_scratch((spirv)->base.ctx)
#define skd_spirv_alloc_ids(spirv, scratch, count) \
	SKD_ALLOC_ARRAY((spirv)->base.ctx, &(scratch)->allocator, SKDUint32, (count), true)
#define skd_spirv_release(spirv, scratch) \
	skd_release_scratch((spirv)->base.ctx, (scratch))

#define skd_spirv_fail(spirv, ...) skd_fail((spirv)->base.ctx, SKD_STATUS_INVALID, __VA_ARGS__)

#define SKD_SPIRV_INTERFACES 128

static SKDUint32 skd_spirv_id(SKDSPIRV* spirv) {
	return spirv->bound++;
}

static void skd_spirv_push_word(SKDSPIRV* spirv, SKDSPIRVSection section, SKDUint32 word) {
	skd_vec_push(spirv->base.ctx, spirv->sections[section], word);
}

static void skd_spirv_push_words(SKDSPIRV* spirv, SKDSPIRVSection section, const SKDUint32* words,
                                 SKDLength count)
{
	for (SKDLength i = 0; i < count; i++) {
		skd_spirv_push_word(spirv, section, words[i]);
	}
}

static void skd_spirv_emit(SKDSPIRV* spirv, SKDSPIRVSection section, SKDUint32 opcode,
                           const SKDUint32* words, SKDLength count)
{
	if (count >= SKD_SPIRV_WORD_LIMIT) {
		skd_spirv_fail(spirv, "SPIR-V instructions cannot be longer than {} words",
			(SKDUint64)SKD_SPIRV_WORD_LIMIT);
		return;
	}
	skd_spirv_push_word(spirv, section, (SKDUint32)((count + 1) << 16) | opcode);
	skd_spirv_push_words(spirv, section, words, count);
}

static void skd_spirv_emit2(SKDSPIRV* spirv, SKDSPIRVSection section, SKDUint32 opcode, SKDUint32 a,
                            SKDUint32 b)
{
	const SKDUint32 words[2] = { a, b };
	skd_spirv_emit(spirv, section, opcode, words, 2);
}

static void skd_spirv_emit3(SKDSPIRV* spirv, SKDSPIRVSection section, SKDUint32 opcode, SKDUint32 a,
                            SKDUint32 b, SKDUint32 c)
{
	const SKDUint32 words[3] = { a, b, c };
	skd_spirv_emit(spirv, section, opcode, words, 3);
}

static void skd_spirv_emit_string(SKDSPIRV* spirv, SKDSPIRVSection section, SKDUint32 opcode,
                                  const SKDUint32* head, SKDLength head_count, SKDString text,
                                  const SKDUint32* tail, SKDLength tail_count)
{
	const SKDLength n_words = skd_string_length(text) / 4 + 1;
	const SKDLength count = head_count + n_words + tail_count;
	SKDUint32 word = 0;
	skd_spirv_push_word(spirv, section, (SKDUint32)((count + 1) << 16) | opcode);
	skd_spirv_push_words(spirv, section, head, head_count);
	for (SKDLength n = n_words * 4, i = 0; i < n; i++) {
		const SKDUint32 byte = skd_string_at(text, i);
		word |= byte << (i % 4 * 8);
		if (i % 4 == 3) {
			skd_spirv_push_word(spirv, section, word);
			word = 0;
		}
	}
	skd_spirv_push_words(spirv, section, tail, tail_count);
}

static void skd_spirv_emit_text(SKDSPIRV* spirv, SKDSPIRVSection section, SKDUint32 opcode,
                                const SKDUint32* head, SKDLength head_count, SKDString text)
{
	skd_spirv_emit_string(spirv, section, opcode, head, head_count, text, SKD_NULLPTR, 0);
}

static void skd_spirv_name(SKDSPIRV* spirv, SKDUint32 id, SKDString name) {
	skd_spirv_emit_text(spirv, SKD_SPIRV_NAMES, SKD_SPV_OP_NAME, &id, 1, name);
}

static void skd_spirv_declare_capability(SKDSPIRV* spirv, SKDUint32 capability) {
	SKDUint64* const word = &spirv->capabilities[capability / 64];
	const SKDUint64 bit = (SKDUint64)1 << capability % 64;
	if (*word & bit) {
		return;
	}
	*word |= bit;
	skd_spirv_emit(spirv, SKD_SPIRV_CAPABILITIES, SKD_SPV_OP_CAPABILITY, &capability, 1);
}

static void skd_spirv_require(SKDSPIRV* spirv, SKDGenExtension extension) {
	const SKDString name = SKD_SPIRV_REQUIREMENTS[extension].name;
	const SKDUint32 core = SKD_SPIRV_REQUIREMENTS[extension].core;
	const SKDLength n = spirv->n_extensions;
	skd_spirv_declare_capability(spirv, SKD_SPIRV_REQUIREMENTS[extension].capability);
	if (skd_string_length(name) != 0 && (core == 0 || spirv->version < core)
	 && skd_string_search(spirv->extensions, n, sizeof(SKDString), name) == n)
	{
		spirv->extensions[spirv->n_extensions++] = name;
		skd_spirv_emit_text(spirv, SKD_SPIRV_EXTENSIONS, SKD_SPV_OP_EXTENSION, SKD_NULLPTR, 0, name);
	}
}

static SKDBool skd_spirv_key_equal(const void* udata, SKDUint32 index, const void* key) {
	(void)key;
	const SKDSPIRVLookup* const lookup = (const SKDSPIRVLookup*)udata;
	const SKDSPIRVKey* const entry = &lookup->spirv->keys[index];
	const SKDUint32* const stored = lookup->spirv->key_words + entry->first;
	const SKDLength bytes = sizeof(SKDUint32) * entry->count;
	return entry->count == lookup->count && skd_memory_compare(stored, lookup->words, bytes) == 0;
}

static SKDUint32 skd_spirv_find(const SKDSPIRV* spirv, const SKDUint32* words, SKDLength count) {
	const SKDSPIRVLookup lookup = { spirv, words, count };
	const SKDUint64 key = skd_hash_bytes(SKD_HASH_SEED, words, sizeof *words * count);
	SKDUint32 found = 0;
	return skd_table_find(&spirv->key_ids, key, skd_spirv_key_equal, &lookup, SKD_NULLPTR, &found)
		? spirv->keys[found].id
		: 0;
}

static void skd_spirv_remember(SKDSPIRV* spirv, const SKDUint32* words, SKDLength count,
                               SKDUint32 id)
{
	SKDContext* const ctx = spirv->base.ctx;
	const SKDSPIRVKey key = { skd_vec_length(spirv->key_words), count, id };
	const SKDUint64 hash = skd_hash_bytes(SKD_HASH_SEED, words, sizeof *words * count);
	skd_vec_resize(ctx, spirv->key_words, key.first + count);
	skd_memory_copy(spirv->key_words + key.first, words, sizeof(SKDUint32) * count);
	skd_vec_push(ctx, spirv->keys, key);
	skd_table_insert(ctx, &spirv->key_ids, hash, (SKDUint32)skd_vec_length(spirv->keys) - 1);
}

// Make each type and constant once.
static SKDUint32 skd_spirv_intern(SKDSPIRV* spirv, SKDUint32 salt, SKDUint32 opcode,
                                  const SKDUint32* operands, SKDLength count, SKDBool has_type)
{
	SKDUint32 key[SKD_IR_LIMIT + 8];
	key[0] = salt;
	key[1] = opcode;
	skd_memory_copy(key + 2, operands, sizeof(SKDUint32) * count);
	const SKDUint32 found = skd_spirv_find(spirv, key, count + 2);
	if (found) {
		return found;
	}
	const SKDUint32 id = skd_spirv_id(spirv);
	skd_spirv_remember(spirv, key, count + 2, id);
	if (has_type) {
		key[1] = key[2];
		key[2] = id;
	} else {
		key[1] = id;
	}
	skd_spirv_emit(spirv, SKD_SPIRV_GLOBALS, opcode, key + 1, count + 1);
	return id;
}

static SKDUint32 skd_spirv_intern_type(SKDSPIRV* spirv, SKDUint32 opcode, const SKDUint32* operands,
                                       SKDLength count)
{
	return skd_spirv_intern(spirv, SKD_SPV_NO_LAYOUT, opcode, operands, count, false);
}

static SKDUint32 skd_spirv_intern_constant(SKDSPIRV* spirv, SKDUint32 opcode,
                                           const SKDUint32* operands, SKDLength count)
{
	const SKDUint32 id = skd_spirv_intern(spirv, SKD_SPV_NO_LAYOUT, opcode, operands, count, true);
	const SKDBool zero = opcode == SKD_SPV_OP_CONSTANT_FALSE
	                  || opcode == SKD_SPV_OP_CONSTANT_NULL
	                  || (opcode == SKD_SPV_OP_CONSTANT && operands[1] == 0
	                      && (count < 3 || operands[2] == 0));
	if (zero) {
		const SKDUint64 key = id;
		skd_set_insert(spirv->base.ctx, skd_u64, &spirv->nulls, key);
	}
	return id;
}

static SKDUint32 skd_spirv_int(SKDSPIRV* spirv, SKDUint32 bits, SKDBool sign) {
	const SKDUint32 words[2] = { bits, sign ? 1u : 0u };
	if (bits != 32) {
		const SKDUint32 capability = bits == 8
			? SKD_SPV_INT8
			: (bits == 16 ? SKD_SPV_INT16 : SKD_SPV_INT64);
		skd_spirv_declare_capability(spirv, capability);
	}
	return skd_spirv_intern_type(spirv, SKD_SPV_OP_TYPE_INT, words, 2);
}

static SKDUint32 skd_spirv_bool(SKDSPIRV* spirv) {
	return skd_spirv_intern_type(spirv, SKD_SPV_OP_TYPE_BOOL, SKD_NULLPTR, 0);
}

static SKDUint32 skd_spirv_vector(SKDSPIRV* spirv, SKDUint32 component, SKDUint32 count) {
	const SKDUint32 words[2] = { component, count };
	return skd_spirv_intern_type(spirv, SKD_SPV_OP_TYPE_VECTOR, words, 2);
}

static SKDUint32 skd_spirv_pointer(SKDSPIRV* spirv, SKDUint32 space, SKDUint32 pointee) {
	const SKDUint32 words[2] = { space, pointee };
	return skd_spirv_intern_type(spirv, SKD_SPV_OP_TYPE_POINTER, words, 2);
}

static SKDUint32 skd_spirv_scalar(SKDSPIRV* spirv, SKDScalarType scalar, SKDSPIRVLayout layout) {
	if (scalar.kind == SKD_SCALAR_KIND_BOOL && layout == SKD_SPV_NO_LAYOUT) {
		return skd_spirv_bool(spirv);
	} else if (scalar.kind != SKD_SCALAR_KIND_FLOAT) {
		return skd_spirv_int(spirv, scalar.bits, scalar.kind == SKD_SCALAR_KIND_SINT);
	} else if (scalar.bits == 16) {
		skd_spirv_declare_capability(spirv, SKD_SPV_FLOAT16);
	}
	spirv->float_widths |= scalar.bits;
	return skd_spirv_intern_type(spirv, SKD_SPV_OP_TYPE_FLOAT, &scalar.bits, 1);
}

static SKDUint32 skd_spirv_constant(SKDSPIRV* spirv, SKDScalarType scalar, SKDUint64 value) {
	const SKDUint32 words[3] = {
		skd_spirv_scalar(spirv, scalar, SKD_SPV_NO_LAYOUT), (SKDUint32)value, (SKDUint32)(value >> 32)
	};
	const SKDLength count = scalar.bits == 64 ? 3 : 2;
	return skd_spirv_intern_constant(spirv, SKD_SPV_OP_CONSTANT, words, count);
}

static SKDUint32 skd_spirv_constant_u32(SKDSPIRV* spirv, SKDUint32 value) {
	return skd_spirv_constant(spirv, skd_type_scalar_make(SKD_SCALAR_KIND_UINT, 32), value);
}

static SKDSPIRVStruct* skd_spirv_find_struct(SKDSPIRV* spirv, const SKDType* type,
                                             SKDSPIRVLayout layout)
{
	SKDUint32 index = 0;
	const SKDUint64 key = skd_hash_key(type) + layout;
	return skd_map_find(skd_u64, &spirv->structs, key, &index)
		? &spirv->structs.values[index]
		: SKD_NULLPTR;
}

static SKDBool skd_spirv_is_aggregate(const SKDType* type) {
	return skd_type_elem(type) || type->kind == SKD_TYPE_KIND_STRUCT;
}

static const SKDType* skd_spirv_unarray(const SKDType* type) {
	return skd_type_underlying(skd_type_unarray(type));
}

static SKDBool skd_spirv_innermost(const SKDType* type, SKDScalarType* scalar) {
	return skd_type_component(skd_spirv_unarray(type), scalar);
}

// Declare the capability for 8- and 16-bit types in a buffer or on the interface, and the extension
// for SPIR-V older than the version where that capability is core.
static void skd_spirv_require_bit_storage(SKDSPIRV* spirv, const SKDType* type, SKDUint32 space,
                                          SKDSPIRVLayout layout)
{
	SKDScalarType scalar;
	type = skd_spirv_unarray(type);
	if (type->kind == SKD_TYPE_KIND_STRUCT) {
		SKDSPIRVStruct* const entry = skd_spirv_find_struct(spirv, type, layout);
		const SKDBool declared = entry->declared >> space & 1;
		entry->declared |= 1u << space;
		for (SKDLength n = declared ? 0 : skd_type_length(type), i = 0; i < n; i++) {
			skd_spirv_require_bit_storage(spirv, skd_type_member(type, i), space, layout);
		}
		return;
	}
	if (!skd_spirv_innermost(type, &scalar) || scalar.bits > 16) {
		return;
	}
	const SKDBool wide = scalar.bits == 16;
	const SKDBool io = space == SKD_SPV_INPUT || space == SKD_SPV_OUTPUT;
	SKDGenExtension extension = SKD_GEN_EXT_STORAGE16;
	if (space == SKD_SPV_UNIFORM) {
		extension = wide ? SKD_GEN_EXT_UNIFORM16 : SKD_GEN_EXT_UNIFORM8;
	} else if (space == SKD_SPV_PUSH_CONSTANT) {
		extension = wide ? SKD_GEN_EXT_PUSH_CONSTANT16 : SKD_GEN_EXT_PUSH_CONSTANT8;
	} else if (!wide) {
		extension = SKD_GEN_EXT_STORAGE8;
	} else if (io) {
		extension = SKD_GEN_EXT_INPUT_OUTPUT16;
	}
	skd_spirv_require(spirv, extension);
}

static SKDBool skd_spirv_has_int8(SKDSPIRV* spirv, const SKDType* type, SKDSPIRVLayout layout) {
	SKDScalarType scalar;
	type = skd_spirv_unarray(type);
	return type->kind == SKD_TYPE_KIND_STRUCT
		? skd_spirv_find_struct(spirv, type, layout)->int8
		: skd_spirv_innermost(type, &scalar) && scalar.bits == 8;
}

static SKDUint32 skd_spirv_type(SKDSPIRV* spirv, const SKDType* type, SKDSPIRVLayout layout);
static SKDUint32 skd_spirv_context(SKDSPIRV* spirv, const SKDType* type, SKDIRContext context);
static SKDUint32 skd_spirv_first(SKDSPIRV* spirv, SKDUint32 space, SKDUint32 variable);
static SKDUint32 skd_spirv_helper(SKDSPIRV* spirv, SKDUint32 type);

// Make the OpTypeImage of an image type, with the format left Unknown unless atomics need one.
static SKDUint32 skd_spirv_image(SKDSPIRV* spirv, const SKDType* type, SKDUint32 format,
                                 SKDUint32 depth)
{
	const SKDTypeImage* const img = skd_type_as_image(type);
	const SKDBool sampled = !skd_type_is_image(type);
	const SKDBool cube = skd_type_is_cube(img);
	const SKDUint32 texel = skd_spirv_scalar(spirv, skd_type_texel(type), SKD_SPV_NO_LAYOUT);
	const SKDBool layered = skd_type_is_layered(img);
	const SKDBool multisampled = skd_type_is_multisampled(img);
	const SKDUint32 words[7] = {
		texel, cube ? 3 : (SKDUint32)img->dimensions - 1, depth, layered ? 1u : 0u,
		multisampled ? 1u : 0u, sampled ? 1u : 2u, format
	};
	if (img->dimensions == 1) {
		skd_spirv_declare_capability(spirv, sampled ? SKD_SPV_SAMPLED1D : SKD_SPV_IMAGE1D);
	} else if (cube && layered) {
		const SKDUint32 capability = sampled ? SKD_SPV_SAMPLED_CUBE_ARRAY : SKD_SPV_IMAGE_CUBE_ARRAY;
		skd_spirv_declare_capability(spirv, capability);
	} else if (multisampled && !sampled) {
		skd_spirv_declare_capability(spirv, SKD_SPV_STORAGE_MULTISAMPLE);
		if (layered) {
			skd_spirv_declare_capability(spirv, SKD_SPV_IMAGE_MS_ARRAY);
		}
	}
	if (format != SKD_IR_FORMAT_NONE && skd_ir_format_row((SKDIRFormat)format)->extended) {
		skd_spirv_declare_capability(spirv, SKD_SPV_STORAGE_EXTENDED_FORMATS);
	}
	return skd_spirv_intern_type(spirv, SKD_SPV_OP_TYPE_IMAGE, words, 7);
}

static void skd_spirv_decorate(SKDSPIRV* spirv, SKDUint32 id, SKDUint32 decoration, SKDUint32 value,
                               SKDLength count)
{
	const SKDUint32 words[3] = { id, decoration, value };
	skd_spirv_emit(spirv, SKD_SPIRV_DECORATIONS, SKD_SPV_OP_DECORATE, words, count + 2);
}

static SKDUint32 skd_spirv_fast_math_mode(SKDUint32 fast) {
	SKDUint32 mode = 0;
	for (SKDUint32 i = 0; i < SKD_IR_FAST_COUNT; i++) {
		mode |= fast >> i & 1 ? SKD_SPIRV_FAST_MATH_MODES[i] : 0;
	}
	return mode;
}

static SKDUint32 skd_spirv_fast_math(const SKDSPIRV* spirv, SKDUint32 fast) {
	if (!spirv->float_controls2) {
		return skd_spirv_fast_math_mode(fast & SKD_IR_FAST_TRANSFORMS);
	} else if (spirv->base.options->vk_signed_zero_inf_nan_preserve) {
		return skd_spirv_fast_math_mode(fast);
	}
	return skd_spirv_fast_math_mode(fast | SKD_SPIRV_FINITE);
}

static SKDUint32 skd_spirv_decorate_math(SKDSPIRV* spirv, SKDUint32 code, SKDUint32 id) {
	if (spirv->fast_math == spirv->fast_math_default) {
		return id;
	} else if (spirv->float_controls2) {
		skd_spirv_decorate(spirv, id, SKD_SPV_FP_FAST_MATH, spirv->fast_math, 1);
	} else if (code >= SKD_SPV_OP_S_NEGATE && code <= SKD_SPV_OP_S_MUL_EXTENDED) {
		skd_spirv_decorate(spirv, id, SKD_SPV_NO_CONTRACTION, 0, 0);
	}
	return id;
}

static void skd_spirv_member_decorate(SKDSPIRV* spirv, SKDUint32 id, SKDUint32 member,
                                      SKDUint32 decoration, SKDUint32 value, SKDLength count)
{
	const SKDUint32 words[4] = { id, member, decoration, value };
	skd_spirv_emit(spirv, SKD_SPIRV_DECORATIONS, SKD_SPV_OP_MEMBER_DECORATE, words, count + 3);
}

// Emit decorations for a laid-out type only the first time the type is made.
static SKDBool skd_spirv_mark_decorated(SKDSPIRV* spirv, SKDUint32 layout, SKDUint32 id,
                                        SKDUint32 decoration)
{
	const SKDUint32 key[5] = { SKD_SPV_SPECIAL, 0xfffffffbu, layout, id, decoration };
	if (layout == SKD_SPV_NO_LAYOUT || id == 0 || skd_spirv_find(spirv, key, 5)) {
		return false;
	}
	skd_spirv_remember(spirv, key, 5, id);
	return true;
}

// Decorate matrix members of a buffer, alone or in arrays, with ColMajor and a MatrixStride.
static void skd_spirv_decorate_matrix(SKDSPIRV* spirv, SKDUint32 id, SKDUint32 member,
                                      const SKDType* type)
{
	type = skd_spirv_unarray(type);
	if (type->kind != SKD_TYPE_KIND_MATRIX) {
		return;
	}
	const SKDUint64 stride = skd_layout_stride(type);
	skd_spirv_member_decorate(spirv, id, member, SKD_SPV_COL_MAJOR, 0, 0);
	skd_spirv_member_decorate(spirv, id, member, SKD_SPV_MATRIX_STRIDE, stride, 1);
}

static SKDUint32 skd_spirv_struct(SKDSPIRV* spirv, const SKDType* type, SKDSPIRVLayout layout) {
	const SKDTypeFields fields = skd_type_fields(type);
	const SKDLength count = skd_slice_length(fields);
	const SKDSPIRVStruct* const found = skd_spirv_find_struct(spirv, type, layout);
	SKDUint32 members[SKD_IR_LIMIT + 1] = { 0 };
	SKDSPIRVStruct entry = { 0, 0, false };
	if (found) {
		return found->id;
	} else if (count > SKD_COUNTOF(members)) {
		return skd_spirv_fail(spirv, "this struct has too many fields for SPIR-V");
	}
	for skd_slice_enumerate(i, fields) {
		members[i] = skd_spirv_type(spirv, skd_slice_addr(fields, i)->type, layout);
	}
	// Structs may repeat in SPIR-V. The layout is part of the key, and laid-out structs get IDs and
	// decorations apart from structs with no layout.
	entry.id = skd_spirv_intern(spirv, layout, SKD_SPV_OP_TYPE_STRUCT, members, count, false);
	const SKDBool undecorated = skd_spirv_mark_decorated(spirv, layout, entry.id, SKD_SPV_OFFSET);
	for skd_slice_enumerate(i, fields) {
		const SKDTypeField* const member = skd_slice_addr(fields, i);
		const SKDType* const field = member->type;
		if (undecorated) {
			const SKDUint64 offset = member->offset;
			skd_spirv_member_decorate(spirv, entry.id, i, SKD_SPV_OFFSET, offset, 1);
			skd_spirv_decorate_matrix(spirv, entry.id, i, field);
		}
		entry.int8 |= skd_spirv_has_int8(spirv, field, layout);
	}
	const SKDUint64 key = skd_hash_key(type) + layout;
	skd_map_insert(spirv->base.ctx, skd_u64, &spirv->structs, key, entry);
	return entry.id;
}

static SKDUint32 skd_spirv_array(SKDSPIRV* spirv, const SKDType* type, SKDSPIRVLayout layout) {
	const SKDUint32 elem = skd_spirv_type(spirv, skd_type_elem(type), layout);
	const SKDUint64 length = skd_type_length(type);
	const SKDUint32 words[2] = { elem, skd_spirv_constant_u32(spirv, length) };
	const SKDUint32 id = length == 0
		? skd_spirv_intern(spirv, layout, SKD_SPV_OP_TYPE_RUNTIME_ARRAY, words, 1, false)
		: skd_spirv_intern(spirv, layout, SKD_SPV_OP_TYPE_ARRAY, words, 2, false);
	if (skd_spirv_mark_decorated(spirv, layout, id, SKD_SPV_ARRAY_STRIDE)) {
		skd_spirv_decorate(spirv, id, SKD_SPV_ARRAY_STRIDE, skd_layout_stride(type), 1);
	}
	return id;
}

static SKDUint32 skd_spirv_tuple(SKDSPIRV* spirv, SKDTypes elems) {
	SKDUint32 members[SKD_IR_LIMIT + 1];
	if (skd_slice_length(elems) == 0) {
		return skd_spirv_intern_type(spirv, SKD_SPV_OP_TYPE_VOID, SKD_NULLPTR, 0);
	}
	for skd_slice_enumerate(i, elems) {
		members[i] = skd_spirv_type(spirv, skd_slice_load(elems, i), SKD_SPV_NO_LAYOUT);
	}
	const SKDLength count = skd_slice_length(elems);
	return skd_spirv_intern_type(spirv, SKD_SPV_OP_TYPE_STRUCT, members, count);
}

// Make the SPIR-V type of a Shokado type. References here are thread references and become Function
// pointers, since buffer and workgroup references are left out of signatures.
static SKDUint32 skd_spirv_type(SKDSPIRV* spirv, const SKDType* type, SKDSPIRVLayout layout) {
	type = skd_type_underlying(type);
	if (type->kind == SKD_TYPE_KIND_SCALAR) {
		return skd_spirv_scalar(spirv, skd_type_scalar_of(type), layout);
	} else if (type->kind == SKD_TYPE_KIND_VECTOR) {
		const SKDUint32 scalar = skd_spirv_scalar(spirv, skd_type_scalar_of(type), layout);
		return skd_spirv_vector(spirv, scalar, skd_type_lanes(type));
	} else if (type->kind == SKD_TYPE_KIND_MATRIX) {
		const SKDUint32 words[2] = {
			skd_spirv_type(spirv, skd_type_member(type, 0), layout), skd_type_cols(type)
		};
		return skd_spirv_intern_type(spirv, SKD_SPV_OP_TYPE_MATRIX, words, 2);
	} else if (skd_type_is_sequence(type)) {
		return skd_spirv_array(spirv, type, layout);
	} else if (type->kind == SKD_TYPE_KIND_STRUCT) {
		return skd_spirv_struct(spirv, type, layout);
	} else if (type->kind == SKD_TYPE_KIND_TUPLE) {
		return skd_spirv_tuple(spirv, skd_type_tuple_types(type));
	} else if (type->kind == SKD_TYPE_KIND_REF) {
		const SKDUint32 pointee = skd_spirv_type(spirv, skd_type_nonref(type), SKD_SPV_NO_LAYOUT);
		return skd_spirv_pointer(spirv, SKD_SPV_FUNCTION, pointee);
	} else if (skd_type_is_handle(type)) {
		if (type->kind == SKD_TYPE_KIND_SAMPLER && !spirv->environment->vulkan) {
			return skd_spirv_fail(spirv,
				"OpenGL has no separate samplers and binds '[sampled; N]T' instead");
		}
		const SKDUint32 word = skd_spirv_int(spirv, 32, false);
		return skd_spirv_vector(spirv, word, skd_type_is_sampled(type) ? 4 : 2);
	}
	return 0;
}

static SKDUint32 skd_spirv_opaque(SKDSPIRV* spirv, const SKDType* type, SKDUint32 format,
                                  SKDUint32 depth)
{
	if (type->kind == SKD_TYPE_KIND_SAMPLER) {
		return skd_spirv_intern_type(spirv, SKD_SPV_OP_TYPE_SAMPLER, SKD_NULLPTR, 0);
	}
	const SKDUint32 image = skd_spirv_image(spirv, type, format, depth);
	return skd_type_is_sampled(type)
		? skd_spirv_intern_type(spirv, SKD_SPV_OP_TYPE_SAMPLED_IMAGE, &image, 1)
		: image;
}

// Make a constant from the bits of a literal. Literals are already exact at the target width.
static SKDUint32 skd_spirv_imm(SKDSPIRV* spirv, SKDScalarType scalar, SKDUint64 imm) {
	SKDUint64 bits = imm;
	if (scalar.kind == SKD_SCALAR_KIND_BOOL) {
		const SKDUint32 type = skd_spirv_bool(spirv);
		const SKDUint32 opcode = bits != 0 ? SKD_SPV_OP_CONSTANT_TRUE : SKD_SPV_OP_CONSTANT_FALSE;
		return skd_spirv_intern_constant(spirv, opcode, &type, 1);
	} else if (scalar.kind == SKD_SCALAR_KIND_FLOAT) {
		bits = skd_const_encode(scalar, imm);
	} else if (scalar.bits < 32 && scalar.kind == SKD_SCALAR_KIND_UINT) {
		bits &= (1ull << scalar.bits) - 1;
	}
	return skd_spirv_constant(spirv, scalar, bits);
}

#define skd_spirv_type_of(spirv, value) skd_gen_type_of(&(spirv)->base, (value))

static SKDUint32 skd_spirv_value_type(SKDSPIRV* spirv, SKDIRValue value) {
	return skd_spirv_type(spirv, skd_spirv_type_of(spirv, value), SKD_SPV_NO_LAYOUT);
}

static SKDBool skd_spirv_has_descriptor_heap(const SKDSPIRV* spirv) {
	return spirv->environment->vulkan && spirv->version >= 120
	    && spirv->base.options->vk_descriptor_heap;
}

static SKDBool skd_spirv_stores_combined(const SKDSPIRV* spirv) {
	return !spirv->environment->vulkan
	    || (spirv->base.options->vk_combined_image_samplers && !skd_spirv_has_descriptor_heap(spirv));
}

#define skd_spirv_operand_type(spirv, inst, index) \
	skd_gen_operand_type(&(spirv)->base, (inst), (index))

static SKDUint32 skd_spirv_operand(SKDSPIRV* spirv, const SKDIRInst* inst, SKDLength index) {
	if (skd_ir_is_literal_at(inst, index)) {
		const SKDIRLiteral literal =
			skd_ir_operand_literal(spirv->base.module, spirv->base.function, inst, index);
		return skd_spirv_imm(spirv, skd_type_scalar_of(literal.type),
			literal.imm);
	}
	const SKDSPIRVValue* const record = &spirv->values[skd_ir_index(inst, index)];
	const SKDType* const type = skd_spirv_operand_type(spirv, inst, index);
	if ((record->base || record->sampler) && skd_type_is_handle(type)) {
		return skd_spirv_fail(spirv, "'{}' is bound to the entry point and has no handle to store",
			type);
	} else if (record->joined && skd_spirv_stores_combined(spirv)) {
		return skd_spirv_fail(spirv, "'{}' is joined in the shader and has no combined handle to store",
			type);
	} else if (record->heap) {
		return skd_spirv_fail(spirv, "the SPIR-V target cannot use '{}' from a heap whole yet", type);
	}
	return record->id;
}

static SKDUint32 skd_spirv_op(SKDSPIRV* spirv, SKDUint32 opcode, SKDUint32 type,
                              const SKDUint32* operands, SKDLength count)
{
	SKDUint32 words[SKD_IR_LIMIT + 8];
	const SKDUint32 id = skd_spirv_id(spirv);
	if (count + 2 > SKD_COUNTOF(words)) {
		return skd_spirv_fail(spirv, "an instruction has too many operands for SPIR-V");
	}
	words[0] = type;
	words[1] = id;
	skd_memory_copy(words + 2, operands, sizeof(SKDUint32) * count);
	skd_spirv_emit(spirv, SKD_SPIRV_BODY, opcode, words, count + 2);
	return id;
}

static SKDUint32 skd_spirv_op1(SKDSPIRV* spirv, SKDUint32 opcode, SKDUint32 type, SKDUint32 a) {
	return skd_spirv_op(spirv, opcode, type, &a, 1);
}

static SKDUint32 skd_spirv_op2(SKDSPIRV* spirv, SKDUint32 opcode, SKDUint32 type, SKDUint32 a,
                               SKDUint32 b)
{
	const SKDUint32 operands[2] = { a, b };
	return skd_spirv_op(spirv, opcode, type, operands, 2);
}

static SKDUint32 skd_spirv_op3(SKDSPIRV* spirv, SKDUint32 opcode, SKDUint32 type, SKDUint32 a,
                               SKDUint32 b, SKDUint32 c)
{
	const SKDUint32 operands[3] = { a, b, c };
	return skd_spirv_op(spirv, opcode, type, operands, 3);
}

static SKDUint32 skd_spirv_composite_extract(SKDSPIRV* spirv, SKDUint32 type, SKDUint32 composite,
                                             SKDLength index)
{
	const SKDUint32 operands[2] = { composite, (SKDUint32)index };
	return skd_spirv_op(spirv, SKD_SPV_OP_COMPOSITE_EXTRACT, type, operands, 2);
}

static SKDUint32 skd_spirv_ext_inst(SKDSPIRV* spirv, SKDGenExtension set, SKDUint32 type,
                                    SKDUint32 number, const SKDUint32* operands, SKDLength count)
{
	SKDUint32* const import = &spirv->imports[set];
	if (*import == 0) {
		const SKDString name = SKD_SPIRV_REQUIREMENTS[set].set;
		*import = skd_spirv_id(spirv);
		skd_spirv_emit_text(spirv, SKD_SPIRV_IMPORTS, SKD_SPV_OP_EXT_INST_IMPORT, import, 1, name);
	}
	SKDUint32 words[8] = { *import, number };
	skd_memory_copy(words + 2, operands, sizeof(SKDUint32) * count);
	const SKDUint32 result = skd_spirv_op(spirv, SKD_SPV_OP_EXT_INST, type, words, count + 2);
	return skd_spirv_decorate_math(spirv, SKD_SPV_OP_EXT_INST, result);
}

static void skd_spirv_label(SKDSPIRV* spirv, SKDUint32 label) {
	spirv->label = label;
	skd_spirv_emit(spirv, SKD_SPIRV_BODY, SKD_SPV_OP_LABEL, &label, 1);
}

// Make a Function variable in the first block.
static SKDUint32 skd_spirv_local(SKDSPIRV* spirv, SKDUint32 pointee) {
	const SKDUint32 id = skd_spirv_id(spirv);
	const SKDUint32 pointer = skd_spirv_pointer(spirv, SKD_SPV_FUNCTION, pointee);
	skd_spirv_emit3(spirv, SKD_SPIRV_LOCALS, SKD_SPV_OP_VARIABLE, pointer, id, SKD_SPV_FUNCTION);
	return id;
}

static SKDBool skd_spirv_all_null(const SKDSPIRV* spirv, const SKDUint32* parts, SKDLength count) {
	if (count == 0) {
		return false;
	}
	for (SKDLength i = 0; i < count; i++) {
		const SKDUint64 key = parts[i];
		SKDUint32 at = 0;
		if (!skd_set_find(skd_u64, &spirv->nulls, key, &at)) {
			return false;
		}
	}
	return true;
}

static SKDBool skd_spirv_can_replicate(const SKDSPIRV* spirv, const SKDUint32* parts,
                                       SKDLength count)
{
	if (!spirv->base.options->vk_shader_replicated_composites || !spirv->environment->vulkan
	 || count <= 1)
	{
		return false;
	}
	for (SKDLength i = 1; i < count; i++) {
		if (parts[i] != parts[0]) {
			return false;
		}
	}
	return true;
}

static SKDUint32 skd_spirv_constant_composite(SKDSPIRV* spirv, SKDUint32 type,
                                              const SKDUint32* parts, SKDLength count)
{
	if (skd_spirv_all_null(spirv, parts, count)) {
		return skd_spirv_intern_constant(spirv, SKD_SPV_OP_CONSTANT_NULL, &type, 1);
	} else if (skd_spirv_can_replicate(spirv, parts, count)) {
		const SKDUint32 words[2] = { type, parts[0] };
		skd_spirv_require(spirv, SKD_GEN_EXT_REPLICATED);
		return skd_spirv_intern_constant(spirv, SKD_SPV_OP_CONSTANT_COMPOSITE_REPLICATE, words, 2);
	} else if (count <= SKD_IR_LIMIT) {
		SKDUint32 words[SKD_IR_LIMIT + 1];
		words[0] = type;
		skd_memory_copy(words + 1, parts, sizeof(SKDUint32) * count);
		return skd_spirv_intern_constant(spirv, SKD_SPV_OP_CONSTANT_COMPOSITE, words, count + 1);
	}
	SKDArena* const scratch = skd_spirv_acquire(spirv);
	SKDUint32* const words = skd_spirv_alloc_ids(spirv, scratch, count + 2);
	const SKDUint32 id = skd_spirv_id(spirv);
	words[0] = type;
	words[1] = id;
	skd_memory_copy(words + 2, parts, sizeof(SKDUint32) * count);
	skd_spirv_emit(spirv, SKD_SPIRV_GLOBALS, SKD_SPV_OP_CONSTANT_COMPOSITE, words, count + 2);
	skd_spirv_release(spirv, scratch);
	return id;
}

static SKDUint32 skd_spirv_construct(SKDSPIRV* spirv, SKDUint32 type, const SKDUint32* parts,
                                     SKDLength count, SKDBool replicate)
{
	if (replicate && skd_spirv_can_replicate(spirv, parts, count)) {
		skd_spirv_require(spirv, SKD_GEN_EXT_REPLICATED);
		return skd_spirv_op(spirv, SKD_SPV_OP_COMPOSITE_CONSTRUCT_REPLICATE, type, parts, 1);
	}
	return skd_spirv_op(spirv, skd_spirv_code(CONSTRUCT), type, parts, count);
}

static SKDUint32 skd_spirv_workgroup_size(SKDSPIRV* spirv, SKDUint32 type) {
	SKDUint32 lanes[3];
	for (SKDLength i = 0; i < 3; i++) {
		lanes[i] = skd_spirv_constant_u32(spirv, spirv->base.entry->workgroup[i]);
	}
	return skd_spirv_constant_composite(spirv, type, lanes, 3);
}

static SKDUint32 skd_spirv_splat(SKDSPIRV* spirv, SKDUint32 type, SKDUint32 scalar, SKDUint32 lanes,
                                 SKDBool constant)
{
	const SKDUint32 parts[4] = { scalar, scalar, scalar, scalar };
	if (lanes == 1) {
		return scalar;
	}
	return constant
		? skd_spirv_constant_composite(spirv, type, parts, lanes)
		: skd_spirv_construct(spirv, type, parts, lanes, true);
}

static SKDUint32 skd_spirv_convert_bool(SKDSPIRV* spirv, SKDUint32 id, const SKDType* type,
                                        SKDSPIRVLayout from)
{
	SKDScalarType scalar;
	if (!skd_spirv_innermost(type, &scalar) || scalar.kind != SKD_SCALAR_KIND_BOOL) {
		return id;
	}
	const SKDUint32 lanes = skd_type_lanes(type);
	const SKDUint32 stored = skd_spirv_type(spirv, type, SKD_SPV_EXPLICIT);
	const SKDScalarType word = skd_type_scalar_make(SKD_SCALAR_KIND_UINT, scalar.bits);
	const SKDUint32 none = skd_spirv_constant(spirv, word, 0);
	const SKDUint32 zero = skd_spirv_splat(spirv, stored, none, lanes, true);
	if (from == SKD_SPV_NO_LAYOUT) {
		const SKDUint32 unit = skd_spirv_constant(spirv, word, 1);
		const SKDUint32 one = skd_spirv_splat(spirv, stored, unit, lanes, true);
		return skd_spirv_op3(spirv, SKD_SPV_OP_SELECT, stored, id, one, zero);
	}
	const SKDUint32 result_type = skd_spirv_type(spirv, type, SKD_SPV_NO_LAYOUT);
	return skd_spirv_op2(spirv, skd_spirv_code(INE), result_type, id, zero);
}

// Convert a value copied between layouts. b32 is stored as u32 in buffers. Arrays and structs are
// copied whole with OpCopyLogical from SPIR-V 1.4 unless a bool sets them apart, and otherwise
// rebuilt part by part in the other layout.
static SKDUint32 skd_spirv_convert_layout(SKDSPIRV* spirv, SKDUint32 id, const SKDType* type,
                                          SKDSPIRVLayout from, SKDSPIRVLayout to)
{
	type = skd_type_underlying(type);
	const SKDBool laid_out = from != SKD_SPV_NO_LAYOUT && to != SKD_SPV_NO_LAYOUT;
	const SKDBool bools = (skd_type_scalars(type) >> SKD_SCALAR_KIND_BOOL & 1) != 0;
	if (from == to) {
		return id;
	} else if (!skd_spirv_is_aggregate(type)) {
		return laid_out ? id : skd_spirv_convert_bool(spirv, id, type, from);
	} else if (spirv->version >= 140 && (laid_out || !bools)) {
		const SKDUint32 result_type = skd_spirv_type(spirv, type, to);
		return skd_spirv_op1(spirv, SKD_SPV_OP_COPY_LOGICAL, result_type, id);
	}
	const SKDLength count = skd_type_length(type);
	SKDArena* const scratch = skd_spirv_acquire(spirv);
	SKDUint32* const parts = skd_spirv_alloc_ids(spirv, scratch, count + 1);
	for (SKDLength i = 0; i < count; i++) {
		const SKDType* const part = skd_type_member(type, i);
		const SKDUint32 from_id = skd_spirv_type(spirv, part, from);
		const SKDUint32 value = skd_spirv_composite_extract(spirv, from_id, id, i);
		parts[i] = skd_spirv_convert_layout(spirv, value, part, from, to);
	}
	const SKDUint32 result_type = skd_spirv_type(spirv, type, to);
	const SKDUint32 composite =
		skd_spirv_op(spirv, skd_spirv_code(CONSTRUCT), result_type, parts, count);
	skd_spirv_release(spirv, scratch);
	return composite;
}

static SKDUint32 skd_spirv_load(SKDSPIRV* spirv, const SKDSPIRVValue* ref, const SKDType* type,
                                SKDSPIRVLayout to)
{
	const SKDSPIRVLayout layout = (SKDSPIRVLayout)ref->layout;
	const SKDUint32 result_type = skd_spirv_type(spirv, type, layout);
	const SKDUint32 loaded = skd_spirv_op1(spirv, SKD_SPV_OP_LOAD, result_type, ref->id);
	return skd_spirv_convert_layout(spirv, loaded, type, layout, to);
}

static void skd_spirv_mark_access(SKDSPIRV* spirv, SKDUint32 variable, SKDUint8 access) {
	SKDUint32 global_id = 0;
	if (skd_table_find_key(&spirv->global_of, variable, &global_id)) {
		spirv->access[global_id] |= access;
	}
}

static void skd_spirv_store(SKDSPIRV* spirv, const SKDSPIRVValue* pointer, const SKDType* type,
                            SKDUint32 value, SKDSPIRVLayout from)
{
	const SKDSPIRVLayout layout = (SKDSPIRVLayout)pointer->layout;
	skd_spirv_mark_access(spirv, pointer->base, 2);
	const SKDUint32 converted = skd_spirv_convert_layout(spirv, value, type, from, layout);
	skd_spirv_emit2(spirv, SKD_SPIRV_BODY, SKD_SPV_OP_STORE, pointer->id, converted);
}

// Record a pointer as a base and a list of indexes. Each access gets the indexes of the pointer it
// accesses plus one more.
static SKDSPIRVValue* skd_spirv_record_base(SKDSPIRV* spirv, SKDIRValue value, SKDUint32 id,
                                            SKDUint32 space, SKDSPIRVLayout layout)
{
	const SKDSPIRVValue record = {
		id, id, 0, (SKDUint32)skd_vec_length(spirv->indexes), 0, (SKDUint8)space, (SKDUint8)layout, 0,
		0, 0, 0, 0, 0
	};
	spirv->values[value] = record;
	return &spirv->values[value];
}

static SKDScalarType skd_spirv_scalar_of(const SKDType* type) {
	SKDScalarType scalar = skd_type_scalar_make(SKD_SCALAR_KIND_UINT, 32);
	skd_spirv_innermost(type, &scalar);
	return scalar;
}

static SKDUint32 skd_spirv_arithmetic(SKDSPIRV* spirv, SKDUint32 opcode, const SKDType* type,
                                      SKDUint32 a, SKDUint32 b)
{
	const SKDUint32 result_type = skd_spirv_type(spirv, type, SKD_SPV_NO_LAYOUT);
	const SKDUint32 result = b
		? skd_spirv_op2(spirv, opcode, result_type, a, b)
		: skd_spirv_op1(spirv, opcode, result_type, a);
	return skd_spirv_decorate_math(spirv, opcode, result);
}

static SKDUint32 skd_spirv_idot(SKDSPIRV* spirv, const SKDIRInst* inst, SKDUint32 type) {
	const SKDScalarType scalar = skd_type_scalar_of(skd_spirv_operand_type(spirv, inst, 0));
	const SKDUint32 opcode = scalar.kind == SKD_SCALAR_KIND_SINT ? SKD_SPV_OP_SDOT : SKD_SPV_OP_UDOT;
	skd_spirv_declare_capability(spirv, SKD_SPV_DOT_INPUT_ALL);
	const SKDUint32 a = skd_spirv_operand(spirv, inst, 0);
	const SKDUint32 b = skd_spirv_operand(spirv, inst, 1);
	return skd_spirv_op2(spirv, opcode, type, a, b);
}

static SKDUint32 skd_spirv_dot4(SKDSPIRV* spirv, const SKDIRInst* inst, SKDUint32 type) {
	const SKDUint32 opcode = skd_ir_opcode(inst) == SKD_IR_DOT4ADDI8
		? SKD_SPV_OP_SDOT
		: SKD_SPV_OP_UDOT;
	const SKDUint32 a = skd_spirv_operand(spirv, inst, 0);
	const SKDUint32 b = skd_spirv_operand(spirv, inst, 1);
	const SKDUint32 operands[3] = { a, b, 0 };
	skd_spirv_declare_capability(spirv, SKD_SPV_DOT_INPUT_PACKED);
	const SKDUint32 dot = skd_spirv_op(spirv, opcode, type, operands, 3);
	return skd_spirv_op2(spirv, skd_spirv_code(IADD), type, dot, skd_spirv_operand(spirv, inst, 2));
}

// Splat operands to the lane count of the widest operand or result. Operands from 'keep' onward
// are left alone since the offset and count of a bitfield have to stay scalar.
static void skd_spirv_splat_operands(SKDSPIRV* spirv, const SKDIRInst* inst, SKDUint32* ids,
                                     SKDLength keep)
{
	const SKDLength first = skd_ir_names_type(skd_ir_opcode(inst));
	const SKDLength count = skd_slice_length(skd_ir_operands(inst));
	const SKDIRValue result = skd_ir_result(inst);
	const SKDType* const type = skd_spirv_type_of(spirv, result);
	SKDUint32 lanes = result != SKD_IR_VALUE_NONE ? skd_type_lanes(type) : 1;
	for (SKDLength i = first; i < count && i < keep; i++) {
		const SKDUint32 own = skd_type_lanes(skd_spirv_operand_type(spirv, inst, i));
		lanes = SKD_MAX(own, lanes);
	}
	for (SKDLength i = first; i < count; i++) {
		const SKDType* const operand = skd_type_underlying(skd_spirv_operand_type(spirv, inst, i));
		const SKDUint32 id = skd_spirv_operand(spirv, inst, i);
		if (i < keep && lanes != 1 && operand->kind == SKD_TYPE_KIND_SCALAR) {
			// Copy a scalar operand to every lane since SPIR-V does not allow mixing scalar and vector
			// operands.
			const SKDUint32 scalar = skd_spirv_type(spirv, operand, SKD_SPV_NO_LAYOUT);
			const SKDUint32 vector = skd_spirv_vector(spirv, scalar, lanes);
			ids[i - first] = skd_spirv_splat(spirv, vector, id, lanes, skd_ir_is_literal_at(inst, i));
		} else {
			ids[i - first] = id;
		}
	}
}

// Splat the condition of a vector select to every lane and select aggregates part by part, as
// SPIR-V before 1.4 requires.
static SKDUint32 skd_spirv_select(SKDSPIRV* spirv, const SKDType* type, SKDUint32 condition,
                                  SKDUint32 a, SKDUint32 b)
{
	const SKDUint32 id = skd_spirv_type(spirv, type, SKD_SPV_NO_LAYOUT);
	type = skd_type_underlying(type);
	if (type->kind == SKD_TYPE_KIND_VECTOR || skd_type_is_handle(type)) {
		const SKDUint32 lanes = !skd_type_is_handle(type)
			? skd_type_lanes(type)
			: (skd_type_is_sampled(type) ? 4 : 2);
		const SKDUint32 vector = skd_spirv_vector(spirv, skd_spirv_bool(spirv), lanes);
		condition = skd_spirv_splat(spirv, vector, condition, lanes, false);
	} else if (type->kind != SKD_TYPE_KIND_SCALAR) {
		const SKDLength count = skd_type_length(type);
		SKDArena* const scratch = skd_spirv_acquire(spirv);
		SKDUint32* const parts = skd_spirv_alloc_ids(spirv, scratch, count + 1);
		for (SKDLength i = 0; i < count; i++) {
			const SKDType* const part = skd_type_member(type, i);
			const SKDUint32 part_id = skd_spirv_type(spirv, part, SKD_SPV_NO_LAYOUT);
			const SKDUint32 left = skd_spirv_composite_extract(spirv, part_id, a, i);
			const SKDUint32 right = skd_spirv_composite_extract(spirv, part_id, b, i);
			parts[i] = skd_spirv_select(spirv, part, condition, left, right);
		}
		const SKDUint32 composite = skd_spirv_op(spirv, skd_spirv_code(CONSTRUCT), id, parts, count);
		skd_spirv_release(spirv, scratch);
		return composite;
	}
	return skd_spirv_op3(spirv, SKD_SPV_OP_SELECT, id, condition, a, b);
}

// Convert x between floats, signed and unsigned integers, and b32. Integer width is changed first,
// by SConvert for signed sources and UConvert for unsigned ones. The sign is then changed with a
// bitcast.
static SKDUint32 skd_spirv_convert(SKDSPIRV* spirv, const SKDType* to, const SKDType* from,
                                   SKDUint32 value)
{
	const SKDScalarType target = skd_spirv_scalar_of(to);
	const SKDScalarType source = skd_spirv_scalar_of(from);
	const SKDUint32 type = skd_spirv_type(spirv, to, SKD_SPV_NO_LAYOUT);
	const SKDBool real = target.kind == SKD_SCALAR_KIND_FLOAT;
	const SKDBool from_real = source.kind == SKD_SCALAR_KIND_FLOAT;
	if (source.kind == SKD_SCALAR_KIND_BOOL) {
		return value;
	} else if (real || from_real) {
		SKDUint32 opcode = SKD_SPV_OP_F_CONVERT;
		if (!from_real) {
			const SKDBool sign = source.kind == SKD_SCALAR_KIND_SINT;
			opcode = sign ? SKD_SPV_OP_CONVERT_S_TO_F : SKD_SPV_OP_CONVERT_U_TO_F;
		} else if (!real) {
			const SKDBool sign = target.kind == SKD_SCALAR_KIND_SINT;
			opcode = sign ? SKD_SPV_OP_CONVERT_F_TO_S : SKD_SPV_OP_CONVERT_F_TO_U;
		} else if (target.bits == source.bits) {
			return value;
		}
		return skd_spirv_op1(spirv, opcode, type, value);
	}
	SKDUint32 resized = value;
	if (target.bits != source.bits) {
		const SKDUint32 lanes = skd_type_lanes(to);
		SKDScalarType wide = target;
		wide.kind = source.kind;
		const SKDUint32 scalar = skd_spirv_scalar(spirv, wide, SKD_SPV_NO_LAYOUT);
		const SKDUint32 opcode = source.kind == SKD_SCALAR_KIND_SINT
			? SKD_SPV_OP_S_CONVERT
			: SKD_SPV_OP_U_CONVERT;
		const SKDUint32 sized = lanes == 1 ? scalar : skd_spirv_vector(spirv, scalar, lanes);
		resized = skd_spirv_op1(spirv, opcode, sized, value);
	}
	const SKDUint32 code = skd_spirv_code(BITCAST);
	return target.kind == source.kind ? resized : skd_spirv_op1(spirv, code, type, resized);
}

static SKDUint32 skd_spirv_derivative(SKDSPIRV* spirv, const SKDIRInst* inst, const SKDType* type) {
	const SKDUint32 lanes = skd_type_lanes(type);
	const SKDTypeCounted vector = {
		{ SKD_TYPE_KIND_VECTOR, 0, 0, 0 }, &SKD_TYPE_F32, SKD_NULLPTR, lanes
	};
	const SKDType* const single = lanes == 1 ? &SKD_TYPE_F32 : &vector.base;
	const SKDUint32 value = skd_spirv_operand(spirv, inst, 0);
	const SKDUint32 wide = skd_spirv_type(spirv, single, SKD_SPV_NO_LAYOUT);
	const SKDUint32 cast = skd_spirv_convert(spirv, single, type, value);
	const SKDUint32 code = SKD_SPIRV_OPCODES[skd_ir_opcode(inst)].code;
	const SKDUint32 derivative = skd_spirv_op1(spirv, code, wide, cast);
	return skd_spirv_convert(spirv, type, single, derivative);
}

static SKDSPIRVIndex skd_spirv_index_of(SKDSPIRV* spirv, const SKDIRInst* inst, SKDLength at) {
	const SKDIRValue value = skd_ir_index(inst, at);
	if (!skd_ir_is_literal_at(inst, at)) {
		const SKDUint32 type = skd_spirv_value_type(spirv, value);
		return skd_agg(SKDSPIRVIndex){ 0, spirv->values[value].id, type, 0 };
	}
	const SKDType* const type = skd_type_nonref(skd_spirv_operand_type(spirv, inst, 0));
	const SKDUint64 length = skd_type_is_unsized(type) ? 0x100000000u : skd_type_length(type);
	const SKDIRLiteral literal =
		skd_ir_operand_literal(spirv->base.module, spirv->base.function, inst, at);
	SKDScalarType scalar = skd_type_scalar_of(literal.type);
	scalar.kind = SKD_SCALAR_KIND_UINT;
	if (literal.imm < length) {
		return skd_agg(SKDSPIRVIndex){ 1, (SKDUint32)literal.imm, 0, 0 };
	}
	const SKDUint32 id = skd_spirv_imm(spirv, scalar, literal.imm);
	return skd_agg(SKDSPIRVIndex){ 0, id, skd_spirv_scalar(spirv, scalar, SKD_SPV_NO_LAYOUT), 0 };
}

static void skd_spirv_block(SKDSPIRV* spirv, const SKDIRBlock* block, SKDLength from);
static void skd_spirv_bound(SKDSPIRV* spirv, SKDUint32 index, SKDIRValue value);

static SKDUint32 skd_spirv_extract(SKDSPIRV* spirv, const SKDIRInst* inst, SKDUint32 id) {
	const SKDSPIRVIndex index = skd_spirv_index_of(spirv, inst, 1);
	const SKDUint32 composite = skd_spirv_operand(spirv, inst, 0);
	return index.literal
		? skd_spirv_composite_extract(spirv, id, composite, index.value)
		: skd_spirv_op2(spirv, SKD_SPV_OP_VECTOR_EXTRACT_DYNAMIC, id, composite, index.value);
}

static SKDUint32 skd_spirv_insert(SKDSPIRV* spirv, const SKDIRInst* inst, SKDUint32 id) {
	const SKDUint32 aggregate = skd_spirv_operand(spirv, inst, 0);
	const SKDUint32 part = skd_spirv_operand(spirv, inst, 1);
	const SKDSPIRVIndex index = skd_spirv_index_of(spirv, inst, 2);
	if (index.literal) {
		const SKDUint32 words[3] = { part, aggregate, index.value };
		return skd_spirv_op(spirv, SKD_SPV_OP_COMPOSITE_INSERT, id, words, 3);
	}
	return skd_spirv_op3(spirv, SKD_SPV_OP_VECTOR_INSERT_DYNAMIC, id, aggregate, part, index.value);
}

static SKDUint32 skd_spirv_shuffle(SKDSPIRV* spirv, const SKDIRInst* inst, const SKDType* type) {
	const SKDUint32 source = skd_spirv_operand(spirv, inst, 0);
	const SKDUint32 lanes = skd_type_lanes(type);
	const SKDUint32 mask = skd_ir_index(inst, 1);
	SKDUint32 words[6] = { source, source };
	for (SKDUint32 i = 0; i < lanes; i++) {
		words[2 + i] = (mask >> (i * 2)) & 3;
	}
	const SKDUint32 result_type = skd_spirv_type(spirv, type, SKD_SPV_NO_LAYOUT);
	return skd_spirv_op(spirv, SKD_SPV_OP_VECTOR_SHUFFLE, result_type, words, 2 + lanes);
}

static SKDUint32 skd_spirv_times_scalar(SKDSPIRV* spirv, SKDUint32 type, const SKDType* wide,
                                        SKDUint32 value, SKDUint32 scalar)
{
	const SKDUint32 opcode = wide->kind == SKD_TYPE_KIND_MATRIX
		? SKD_SPV_OP_MATRIX_TIMES_SCALAR
		: SKD_SPV_OP_VECTOR_TIMES_SCALAR;
	return skd_spirv_decorate_math(spirv, opcode, skd_spirv_op2(spirv, opcode, type, value, scalar));
}

static SKDUint32 skd_spirv_product(SKDSPIRV* spirv, const SKDIRInst* inst, const SKDType* type) {
	const SKDType* const left = skd_type_underlying(skd_spirv_operand_type(spirv, inst, 0));
	const SKDType* const right = skd_type_underlying(skd_spirv_operand_type(spirv, inst, 1));
	const SKDUint32 id = skd_spirv_type(spirv, type, SKD_SPV_NO_LAYOUT);
	const SKDUint32 a = skd_spirv_operand(spirv, inst, 0);
	const SKDUint32 b = skd_spirv_operand(spirv, inst, 1);
	if (skd_ir_opcode(inst) == SKD_IR_MFMUL) {
		SKDUint32 opcode = SKD_SPV_OP_MATRIX_TIMES_VECTOR;
		if (left->kind != SKD_TYPE_KIND_MATRIX) {
			opcode = SKD_SPV_OP_VECTOR_TIMES_MATRIX;
		} else if (right->kind == SKD_TYPE_KIND_MATRIX) {
			opcode = SKD_SPV_OP_MATRIX_TIMES_MATRIX;
		}
		return skd_spirv_decorate_math(spirv, opcode, skd_spirv_op2(spirv, opcode, id, a, b));
	}
	// In multiplication of a matrix or vector with a scalar, the scalar goes second.
	if (left->kind == SKD_TYPE_KIND_SCALAR && right->kind != SKD_TYPE_KIND_SCALAR) {
		return skd_spirv_times_scalar(spirv, id, right, b, a);
	} else if (right->kind == SKD_TYPE_KIND_SCALAR && left->kind != SKD_TYPE_KIND_SCALAR) {
		return skd_spirv_times_scalar(spirv, id, left, a, b);
	}
	return skd_spirv_arithmetic(spirv, skd_spirv_code(FMUL), type, a, b);
}

// The two results of iaddc, isubb, imule, and umule are unpacked from a struct of two. In SPIR-V,
// carries and borrows are only allowed on unsigned values.
static void skd_spirv_extended(SKDSPIRV* spirv, const SKDIRInst* inst) {
	const SKDIRValue result = skd_ir_result(inst);
	const SKDUint32 type = skd_spirv_value_type(spirv, result);
	const SKDUint32 members[2] = { type, type };
	const SKDUint32 pair = skd_spirv_intern_type(spirv, SKD_SPV_OP_TYPE_STRUCT, members, 2);
	const SKDUint32 code = SKD_SPIRV_OPCODES[skd_ir_opcode(inst)].code;
	const SKDUint32 a = skd_spirv_operand(spirv, inst, 0);
	const SKDUint32 both = skd_spirv_op2(spirv, code, pair, a, skd_spirv_operand(spirv, inst, 1));
	for (SKDUint32 i = 0; i < 2; i++) {
		spirv->values[result + i].id = skd_spirv_composite_extract(spirv, type, both, i);
	}
}

// f, i = modf x -> s = ModfStruct x; f = s.0; i = s.1
static void skd_spirv_pair(SKDSPIRV* spirv, const SKDIRInst* inst) {
	const SKDIRValue result = skd_ir_result(inst);
	const SKDType* types[2] = {
		skd_spirv_type_of(spirv, result), skd_spirv_type_of(spirv, result + 1)
	};
	const SKDTypes pair = { types, 2 };
	const SKDUint32 operand = skd_spirv_operand(spirv, inst, 0);
	const SKDUint32 tuple = skd_spirv_tuple(spirv, pair);
	const SKDUint32 number = SKD_SPIRV_OPCODES[skd_ir_opcode(inst)].number;
	const SKDUint32 both = skd_spirv_ext_inst(spirv, SKD_GEN_EXT_NONE, tuple, number, &operand, 1);
	for (SKDLength i = 0; i < 2; i++) {
		const SKDUint32 type = skd_spirv_value_type(spirv, result + i);
		spirv->values[result + i].id = skd_spirv_composite_extract(spirv, type, both, i);
	}
}

static SKDUint32 skd_spirv_number(const SKDSPIRV* spirv, SKDIROpcode opcode) {
	static const SKDUint8 FINITE[] = { 37, 40, 43 };
	const SKDUint32 number = SKD_SPIRV_OPCODES[opcode].number;
	const SKDBool finite = (spirv->fast & SKD_IR_FAST_NONANS) && number >= 79 && number <= 81;
	return finite ? FINITE[number - 79] : number;
}

// Operands from the returned position onward are not splatted to the lane count of the result.
static SKDLength skd_spirv_splat_end(SKDIROpcode opcode) {
	switch (opcode) {
	case SKD_IR_CONSTRUCT: case SKD_IR_BITCAST: case SKD_IR_UNPACKSNORM4X8:
	case SKD_IR_UNPACKUNORM4X8: case SKD_IR_UNPACKSNORM2X16: case SKD_IR_UNPACKUNORM2X16:
	case SKD_IR_UNPACKHALF2X16: return 0;
	case SKD_IR_IBFE: case SKD_IR_UBFE: return 1;
	case SKD_IR_BFI: case SKD_IR_FREFRACT: case SKD_IR_FDOT2ADD: return 2;
	default: return 24;
	}
}

static SKDUint32 skd_spirv_expression(SKDSPIRV* spirv, const SKDIRInst* inst) {
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDType* const type = skd_spirv_type_of(spirv, skd_ir_result(inst));
	const SKDUint32 id = skd_spirv_type(spirv, type, SKD_SPV_NO_LAYOUT);
	const SKDLength count = skd_slice_length(skd_ir_operands(inst)) - skd_ir_names_type(opcode);
	const SKDUint32 code = SKD_SPIRV_OPCODES[opcode].code;
	SKDUint32 operands[SKD_IR_LIMIT + 1];
	switch (opcode) {
	case SKD_IR_INPUT: {
		const SKDIRContext context = (SKDIRContext)skd_ir_index(inst, 0);
		if (context == SKD_IR_CONTEXT_WORKGROUPSIZE) {
			return skd_spirv_workgroup_size(spirv, id);
		}
		const SKDUint32 variable = skd_spirv_context(spirv, type, context);
		const SKDUint32 pointer = context == SKD_IR_CONTEXT_SAMPLEMASK
			? skd_spirv_first(spirv, SKD_SPV_INPUT, variable)
			: variable;
		return skd_spirv_op1(spirv, SKD_SPV_OP_LOAD, id, pointer);
	}
	case SKD_IR_ISHELPERLANE: return skd_spirv_helper(spirv, id);
	case SKD_IR_FMUL: case SKD_IR_MFMUL: return skd_spirv_product(spirv, inst, type);
	case SKD_IR_FCANONICALIZE:
		// Without float modes there is nothing to canonicalize.
		return skd_spirv_operand(spirv, inst, 0);
	case SKD_IR_IDOT: return skd_spirv_idot(spirv, inst, id);
	case SKD_IR_DOT4ADDI8: case SKD_IR_DOT4ADDU8: return skd_spirv_dot4(spirv, inst, id);
	case SKD_IR_DPDX: case SKD_IR_DPDY: case SKD_IR_DPDXFINE: case SKD_IR_DPDYFINE:
	case SKD_IR_DPDXCOARSE: case SKD_IR_DPDYCOARSE: case SKD_IR_FWIDTHFINE: case SKD_IR_FWIDTHCOARSE:
	case SKD_IR_FWIDTH: return skd_spirv_derivative(spirv, inst, type);
	case SKD_IR_SELECT:
		skd_spirv_splat_operands(spirv, inst, operands, 24);
		return type->kind == SKD_TYPE_KIND_VECTOR
			? skd_spirv_op(spirv, SKD_SPV_OP_SELECT, id, operands, 3)
			: skd_spirv_select(spirv, type, operands[0], operands[1], operands[2]);
	case SKD_IR_CONVERT: {
		const SKDType* const from = skd_spirv_operand_type(spirv, inst, 1);
		const SKDUint32 value = skd_spirv_operand(spirv, inst, 1);
		return skd_spirv_convert(spirv, type, from, value);
	}
	case SKD_IR_BITCAST: {
		const SKDType* const from = skd_spirv_operand_type(spirv, inst, 1);
		const SKDUint32 value = skd_spirv_operand(spirv, inst, 1);
		const SKDUint32 parts[2] = { value, skd_spirv_constant_u32(spirv, 0) };
		if (!skd_type_is_handle(from) && !skd_type_is_handle(type)) {
			break;
		} else if (!skd_gen_is_word(from) && !skd_gen_is_word(type)) {
			return skd_spirv_type(spirv, from, SKD_SPV_NO_LAYOUT) != id
				? skd_spirv_op1(spirv, skd_spirv_code(BITCAST), id, value)
				: value;
		} else if (!spirv->environment->vulkan) {
			const SKDType* const handle = skd_type_is_handle(from) ? from : type;
			return skd_spirv_fail(spirv, "OpenGL has no heap for the slot of '{}' to index", handle);
		} else if (skd_gen_is_word(from)) {
			return skd_spirv_op(spirv, skd_spirv_code(CONSTRUCT), id, parts, 2);
		}
		return skd_spirv_composite_extract(spirv, id, value, 0);
	}
	case SKD_IR_EXTRACT: return skd_spirv_extract(spirv, inst, id);
	case SKD_IR_INSERT: return skd_spirv_insert(spirv, inst, id);
	case SKD_IR_SHUFFLE: return skd_spirv_shuffle(spirv, inst, type);
	default: break;
	}
	skd_spirv_splat_operands(spirv, inst, operands, skd_spirv_splat_end(opcode));
	if (skd_gen_is_constant(inst, spirv->constants) && count == skd_type_length(type)) {
		// construct($1, $2) -> OpConstantComposite of $1 and $2
		spirv->constants[skd_ir_result(inst)] = true;
		return skd_spirv_constant_composite(spirv, id, operands, count);
	} else if (SKD_SPIRV_OPCODES[opcode].number != 0) {
		const SKDGenExtension set = SKD_SPIRV_OPCODES[opcode].extension;
		const SKDUint32 number = skd_spirv_number(spirv, opcode);
		return skd_spirv_ext_inst(spirv, set, id, number, operands, count);
	} else if (code == 0) {
		const SKDString name = SKD_IR_OPCODES[opcode].name;
		return skd_spirv_fail(spirv, "the SPIR-V target does not have '{}'", name);
	} else if (opcode == SKD_IR_CONSTRUCT) {
		return skd_spirv_construct(spirv, id, operands, count, count == skd_type_length(type));
	}
	return skd_spirv_decorate_math(spirv, code, skd_spirv_op(spirv, code, id, operands, count));
}

static SKDUint32 skd_spirv_constant_data(SKDSPIRV* spirv, const SKDType* type, SKDIRImms data,
                                         SKDLength* cursor)
{
	const SKDType* const elem = skd_type_elem(type);
	if (!spirv->base.options->vk_shader_constant_data || !spirv->environment->vulkan || !elem) {
		return 0;
	}
	const SKDType* const under = skd_type_underlying(elem);
	if (under->kind != SKD_TYPE_KIND_SCALAR) {
		return 0;
	}
	const SKDScalarType scalar = skd_type_scalar_of(under);
	if (scalar.kind != SKD_SCALAR_KIND_SINT && scalar.kind != SKD_SCALAR_KIND_UINT) {
		return 0;
	}
	const SKDLength count = skd_type_length(type);
	const SKDLength n_words = (count * scalar.bits + 31) / 32;
	if (count == 0 || n_words + 2 >= SKD_SPIRV_WORD_LIMIT) {
		return 0;
	}
	const SKDUint64 mask = scalar.bits == 64 ? ~0ull : (1ull << scalar.bits) - 1;
	const SKDUint64 first = skd_slice_load(data, *cursor) & mask;
	SKDBool same = true;
	for (SKDLength i = 1; i < count; i++) {
		if ((skd_slice_load(data, *cursor + i) & mask) != first) {
			same = false;
			break;
		}
	}
	if (same && (first == 0 || (count > 1 && spirv->base.options->vk_shader_replicated_composites))) {
		return 0;
	}
	SKDArena* const scratch = skd_spirv_acquire(spirv);
	SKDUint32* const words = skd_spirv_alloc_ids(spirv, scratch, n_words + 2);
	words[0] = skd_spirv_type(spirv, type, SKD_SPV_NO_LAYOUT);
	const SKDUint32 id = words[1] = skd_spirv_id(spirv);
	for (SKDLength i = 0; i < count; i++) {
		const SKDUint64 value = skd_slice_load(data, (*cursor)++) & mask;
		if (scalar.bits == 64) {
			words[2 + i * 2] = (SKDUint32)value;
			words[2 + i * 2 + 1] = (SKDUint32)(value >> 32);
		} else {
			const SKDLength bit = i * scalar.bits;
			words[2 + bit / 32] |= (SKDUint32)value << (bit % 32);
		}
	}
	skd_spirv_require(spirv, SKD_GEN_EXT_CONSTANT_DATA);
	skd_spirv_emit(spirv, SKD_SPIRV_GLOBALS, SKD_SPV_OP_CONSTANT_DATA, words, n_words + 2);
	skd_spirv_release(spirv, scratch);
	return id;
}

// Rebuild the flat data of a constant global into one composite. Every scalar is listed in order
// and matrices are flattened column by column.
static SKDUint32 skd_spirv_initializer(SKDSPIRV* spirv, const SKDType* type, SKDIRImms data,
                                       SKDLength* cursor)
{
	type = skd_type_underlying(type);
	if (type->kind == SKD_TYPE_KIND_SCALAR) {
		const SKDScalarType scalar = skd_type_scalar_of(type);
		return skd_spirv_imm(spirv, scalar, skd_slice_load(data, (*cursor)++));
	}
	const SKDUint32 packed = skd_spirv_constant_data(spirv, type, data, cursor);
	if (packed != 0) {
		return packed;
	}
	const SKDLength count = skd_type_length(type);
	const SKDUint32 type_id = skd_spirv_type(spirv, type, SKD_SPV_NO_LAYOUT);
	SKDArena* const scratch = skd_spirv_acquire(spirv);
	SKDUint32* const parts = skd_spirv_alloc_ids(spirv, scratch, count);
	for (SKDLength i = 0; i < count; i++) {
		parts[i] = skd_spirv_initializer(spirv, skd_type_member(type, i), data, cursor);
	}
	const SKDUint32 id = skd_spirv_constant_composite(spirv, type_id, parts, count);
	skd_spirv_release(spirv, scratch);
	return id;
}

static SKDUint32 skd_spirv_variable(SKDSPIRV* spirv, SKDUint32 space, SKDUint32 pointee,
                                    SKDUint32 initializer)
{
	const SKDBool io = space == SKD_SPV_INPUT || space == SKD_SPV_OUTPUT;
	const SKDUint32 id = io && spirv->io_count < SKD_SPIRV_INTERFACES
		? spirv->io_first + spirv->io_count++
		: skd_spirv_id(spirv);
	const SKDUint32 words[4] = { skd_spirv_pointer(spirv, space, pointee), id, space, initializer };
	skd_spirv_emit(spirv, SKD_SPIRV_GLOBALS, SKD_SPV_OP_VARIABLE, words, initializer ? 4 : 3);
	return id;
}

// Turn a module global into workgroup memory or a private variable initialized with the constant
// data the first time it is used.
static SKDUint32 skd_spirv_global(SKDSPIRV* spirv, SKDUint32 index, SKDUint32* space) {
	const SKDIRGlobal* const global = skd_slice_load(spirv->base.module->globals, index);
	const SKDUint32 key[3] = { SKD_SPV_SPECIAL, 0xffffffffu, index };
	const SKDUint32 type = skd_spirv_type(spirv, global->symbol.type, SKD_SPV_NO_LAYOUT);
	const SKDUint32 found = skd_spirv_find(spirv, key, 3);
	SKDLength cursor = 0;
	*space = global->storage == SKD_IR_STORAGE_WORKGROUP ? SKD_SPV_WORKGROUP : SKD_SPV_PRIVATE;
	if (found) {
		return found;
	}
	const SKDUint32 initializer = *space == SKD_SPV_WORKGROUP
		? 0
		: skd_spirv_initializer(spirv, global->symbol.type, global->data, &cursor);
	const SKDUint32 id = skd_spirv_variable(spirv, *space, type, initializer);
	skd_spirv_name(spirv, id, global->symbol.name);
	skd_vec_push(spirv->base.ctx, spirv->globals, id);
	skd_spirv_remember(spirv, key, 3, id);
	return id;
}

// Write the access chain of a pointer. Its indexes can be written as they are made since constants
static void skd_spirv_chain(SKDSPIRV* spirv, SKDIRValue value) {
	SKDSPIRVValue* const record = &spirv->values[value];
	const SKDType* const type = skd_type_nonref(skd_spirv_type_of(spirv, value));
	const SKDUint32 pointee = skd_spirv_type(spirv, type, (SKDSPIRVLayout)record->layout);
	const SKDUint32 pointer = skd_spirv_pointer(spirv, record->space, pointee);
	const SKDUint32 chain = skd_spirv_id(spirv);
	const SKDUint32 head[3] = { pointer, chain, record->base };
	const SKDUint32 opcode = (record->count + 4) << 16 | SKD_SPV_OP_ACCESS_CHAIN;
	SKDUint32 at = record->last;
	skd_spirv_push_word(spirv, SKD_SPIRV_BODY, opcode);
	skd_spirv_push_words(spirv, SKD_SPIRV_BODY, head, 3);
	const SKDLength start = skd_vec_length(spirv->sections[SKD_SPIRV_BODY]);
	skd_vec_resize(spirv->base.ctx, spirv->sections[SKD_SPIRV_BODY], start + record->count);
	for (SKDUint32 i = record->count; i-- > 0;) {
		spirv->sections[SKD_SPIRV_BODY][start + i] = at;
		at = spirv->indexes[at].parent - 1;
	}
	for (SKDUint32 n = record->count, i = 0; i < n; i++) {
		const SKDSPIRVIndex index = spirv->indexes[spirv->sections[SKD_SPIRV_BODY][start + i]];
		const SKDUint32 id = index.literal ? skd_spirv_constant_u32(spirv, index.value) : index.value;
		spirv->sections[SKD_SPIRV_BODY][start + i] = id;
	}
	record->id = chain;
}

// access(access p, i), j -> OpAccessChain p, i, j, with no chain for the inner access when only
// accesses read it
static void skd_spirv_access(SKDSPIRV* spirv, const SKDIRInst* inst) {
	SKDContext* const ctx = spirv->base.ctx;
	const SKDIRValue result = skd_ir_result(inst);
	const SKDSPIRVValue pointer = spirv->values[skd_ir_index(inst, 0)];
	if (pointer.heap) {
		skd_spirv_operand(spirv, inst, 0);
		return;
	}
	SKDSPIRVIndex index = skd_spirv_index_of(spirv, inst, 1);
	const SKDSPIRVValue record = {
		0, pointer.base, 0, (SKDUint32)skd_vec_length(spirv->indexes), pointer.count + 1,
		pointer.space, pointer.layout, spirv->values[result].chain, spirv->values[result].read, 0, 0, 0,
		0
	};
	index.parent = pointer.count != 0 ? pointer.last + 1 : 0;
	spirv->values[result] = record;
	skd_vec_push(ctx, spirv->indexes, index);
	if (record.chain) {
		skd_spirv_chain(spirv, result);
	}
}

static SKDUint32 skd_spirv_descriptor_array(SKDSPIRV* spirv, SKDUint32 element, SKDUint32 binding,
                                            SKDUint32 index)
{
	const SKDUint32 key[3] = { SKD_SPV_SPECIAL, 0xfffffffeu, element };
	const SKDUint32 array = skd_spirv_intern_type(spirv, SKD_SPV_OP_TYPE_RUNTIME_ARRAY, &element, 1);
	const SKDUint32 pointer = skd_spirv_pointer(spirv, SKD_SPV_UNIFORM_CONSTANT, element);
	SKDUint32 id = skd_spirv_find(spirv, key, 3);
	if (!id) {
		skd_spirv_require(spirv, SKD_GEN_EXT_DESCRIPTOR_ARRAY);
		id = skd_spirv_variable(spirv, SKD_SPV_UNIFORM_CONSTANT, array, 0);
		skd_spirv_decorate(spirv, id, SKD_SPV_DESCRIPTOR_SET, 3, 1);
		skd_spirv_decorate(spirv, id, SKD_SPV_BINDING, binding, 1);
		skd_vec_push(spirv->base.ctx, spirv->globals, id);
		skd_spirv_remember(spirv, key, 3, id);
	}
	return skd_spirv_op2(spirv, SKD_SPV_OP_ACCESS_CHAIN, pointer, id, index);
}

static SKDUint32 skd_spirv_heap(SKDSPIRV* spirv, SKDUint32 element, SKDUint32 index,
                                SKDBool sampler)
{
	const SKDUint32 heap_key[3] = { SKD_SPV_SPECIAL, 0xfffffffdu, sampler };
	const SKDUint32 array_key[3] = { SKD_SPV_SPECIAL, 0xfffffffcu, element };
	const SKDUint32 space = SKD_SPV_UNIFORM_CONSTANT;
	const SKDUint32 untyped =
		skd_spirv_intern_type(spirv, SKD_SPV_OP_TYPE_UNTYPED_POINTER, &space, 1);
	SKDUint32 heap = skd_spirv_find(spirv, heap_key, 3);
	if (!heap) {
		heap = skd_spirv_id(spirv);
		const SKDUint32 words[3] = { untyped, heap, space };
		skd_spirv_require(spirv, SKD_GEN_EXT_DESCRIPTOR_HEAP);
		skd_spirv_require(spirv, SKD_GEN_EXT_UNTYPED_POINTERS);
		skd_spirv_emit(spirv, SKD_SPIRV_GLOBALS, SKD_SPV_OP_UNTYPED_VARIABLE, words, 3);
		const SKDUint32 builtin = sampler ? SKD_SPV_SAMPLER_HEAP : SKD_SPV_RESOURCE_HEAP;
		skd_spirv_decorate(spirv, heap, SKD_SPV_BUILT_IN, builtin, 1);
		skd_vec_push(spirv->base.ctx, spirv->globals, heap);
		skd_spirv_remember(spirv, heap_key, 3, heap);
	}
	SKDUint32 array = skd_spirv_find(spirv, array_key, 3);
	if (!array) {
		const SKDUint32 sized[2] = { skd_spirv_int(spirv, 32, false), element };
		const SKDUint32 size = skd_spirv_intern_constant(spirv, SKD_SPV_OP_CONSTANT_SIZE_OF, sized, 2);
		array = skd_spirv_id(spirv);
		const SKDUint32 stride[3] = { array, SKD_SPV_ARRAY_STRIDE_ID, size };
		skd_spirv_emit2(spirv, SKD_SPIRV_GLOBALS, SKD_SPV_OP_TYPE_RUNTIME_ARRAY, array, element);
		skd_spirv_emit(spirv, SKD_SPIRV_DECORATIONS, SKD_SPV_OP_DECORATE_ID, stride, 3);
		skd_spirv_remember(spirv, array_key, 3, array);
	}
	return skd_spirv_op3(spirv, SKD_SPV_OP_UNTYPED_ACCESS_CHAIN, untyped, array, heap, index);
}

static SKDBool skd_spirv_is_combined(const SKDSPIRV* spirv, SKDIRValue value) {
	const SKDSPIRVValue* const record = &spirv->values[value];
	const SKDType* const type = skd_spirv_type_of(spirv, value);
	const SKDImageKind kind = (SKDImageKind)skd_type_as_image(type)->image_kind;
	return kind != SKD_IMAGE_STORAGE && !record->joined
	    && (kind == SKD_IMAGE_SAMPLED || !spirv->environment->vulkan)
	    && (record->base || skd_spirv_stores_combined(spirv));
}

// Load the descriptor of 'binding' in set 3, or in the heap, from the index in the data of 'value'.
// Sampler indices are in lane 2 and other indices are in lane 0.
static SKDUint32 skd_spirv_indexed(SKDSPIRV* spirv, SKDIRValue value, SKDUint32 element,
                                   SKDUint32 binding)
{
	const SKDUint32 word = skd_spirv_int(spirv, 32, false);
	const SKDUint32 lane = binding == 2 ? 2 : 0;
	const SKDUint32 index = skd_spirv_composite_extract(spirv, word, spirv->values[value].id, lane);
	const SKDUint32 pointer = skd_spirv_has_descriptor_heap(spirv)
		? skd_spirv_heap(spirv, element, index, binding == 2)
		: skd_spirv_descriptor_array(spirv, element, binding, index);
	const SKDUint32 loaded = skd_spirv_op1(spirv, SKD_SPV_OP_LOAD, element, pointer);
	if (skd_bitset_test(&spirv->nonuniform, value)) {
		skd_spirv_require(spirv, SKD_GEN_EXT_NON_UNIFORM);
		const SKDGenExtension indexing = binding == 1
			? SKD_GEN_EXT_STORAGE_INDEXING
			: SKD_GEN_EXT_SAMPLED_INDEXING;
		skd_spirv_require(spirv, indexing);
		skd_spirv_decorate(spirv, pointer, SKD_SPV_NON_UNIFORM, 0, 0);
		skd_spirv_decorate(spirv, loaded, SKD_SPV_NON_UNIFORM, 0, 0);
	}
	return loaded;
}

static SKDUint32 skd_spirv_part(SKDSPIRV* spirv, SKDIRValue value, SKDUint32 element,
                                SKDUint32 root, SKDUint32 binding)
{
	return root
		? skd_spirv_op1(spirv, SKD_SPV_OP_LOAD, element, root)
		: skd_spirv_indexed(spirv, value, element, binding);
}

static SKDUint32 skd_spirv_gl_handle(SKDSPIRV* spirv, SKDIRValue value, SKDUint32 opcode,
                                     SKDUint32 type)
{
	const SKDUint32 id = spirv->values[value].id;
	const SKDUint32 lanes[4] = { id, id, 0, 1 };
	const SKDUint32 pair = skd_spirv_vector(spirv, skd_spirv_int(spirv, 32, false), 2);
	const SKDUint32 handle = skd_type_is_sampled(skd_spirv_type_of(spirv, value))
		? skd_spirv_op(spirv, SKD_SPV_OP_VECTOR_SHUFFLE, pair, lanes, 4)
		: id;
	spirv->bindless = true;
	skd_spirv_require(spirv, SKD_GEN_EXT_BINDLESS);
	return skd_spirv_op1(spirv, opcode, type, handle);
}

static SKDUint32 skd_spirv_combined_of(SKDSPIRV* spirv, SKDIRValue value, SKDUint32 image) {
	const SKDUint32 sampled = skd_spirv_intern_type(spirv, SKD_SPV_OP_TYPE_SAMPLED_IMAGE, &image, 1);
	const SKDUint32 root = spirv->values[value].base;
	if (!root && !spirv->environment->vulkan) {
		return skd_spirv_gl_handle(spirv, value, SKD_SPV_OP_CONVERT_U_TO_SAMPLED, sampled);
	}
	return skd_spirv_part(spirv, value, sampled, root, 3);
}

static SKDUint32 skd_spirv_image_of(SKDSPIRV* spirv, SKDIRValue value) {
	const SKDSPIRVValue* const record = &spirv->values[value];
	const SKDType* const type = skd_spirv_type_of(spirv, value);
	const SKDBool storage = skd_type_is_image(type);
	const SKDUint32 image = skd_spirv_image(spirv, type, record->format, record->depth);
	if (skd_spirv_is_combined(spirv, value)) {
		const SKDUint32 sampled = skd_spirv_combined_of(spirv, value, image);
		return skd_spirv_op1(spirv, SKD_SPV_OP_IMAGE, image, sampled);
	} else if (!record->base && !spirv->environment->vulkan) {
		return skd_spirv_gl_handle(spirv, value, SKD_SPV_OP_CONVERT_U_TO_IMAGE, image);
	}
	return skd_spirv_part(spirv, value, image, record->base, storage);
}

static void skd_spirv_texel(SKDSPIRV* spirv, const SKDIRInst* inst) {
	const SKDLength n_operands = skd_slice_length(skd_ir_operands(inst));
	const SKDIRValue source = skd_ir_index(inst, 0);
	const SKDBool store = skd_ir_opcode(inst) == SKD_IR_IMGSTORE;
	const SKDUint32 variable = spirv->values[source].base;
	const SKDType* const type = skd_spirv_type_of(spirv, source);
	const SKDUint32 image = skd_spirv_image_of(spirv, source);
	const SKDUint32 coordinate = skd_spirv_operand(spirv, inst, 1);
	const SKDBool ms = skd_type_is_multisampled(type);
	const SKDBool fetch = !skd_type_is_image(type);
	const SKDType* const i32 = &SKD_TYPE_I32;
	SKDUint32 sample = 0;
	if (ms || (!store && n_operands == 3)) {
		const SKDType* const from = skd_spirv_operand_type(spirv, inst, n_operands - 1);
		const SKDUint32 value = skd_spirv_operand(spirv, inst, n_operands - 1);
		sample = skd_spirv_convert(spirv, i32, from, value);
	} else if (fetch) {
		sample = skd_spirv_constant(spirv, SKD_TYPE_I32_.scalar, 0);
	}
	const SKDUint32 mask = ms ? SKD_SPV_SAMPLE : SKD_SPV_LOD;
	skd_spirv_mark_access(spirv, variable, store ? 2 : 1);
	if (!variable && !fetch) {
		const SKDUint32 capability = store ? SKD_SPV_WRITE_WITHOUT_FORMAT : SKD_SPV_READ_WITHOUT_FORMAT;
		skd_spirv_declare_capability(spirv, capability);
	}
	if (store) {
		const SKDUint32 words[5] = {
			image, coordinate, skd_spirv_operand(spirv, inst, 2), mask, sample
		};
		skd_spirv_emit(spirv, SKD_SPIRV_BODY, SKD_SPV_OP_IMAGE_WRITE, words, ms ? 5 : 3);
		return;
	}
	const SKDIRValue result = skd_ir_result(inst);
	// st[x, y] -> OpImageFetch (OpImage st), (x, y), Lod 0, and st[x, y][i] with Sample i
	const SKDUint32 words[4] = { image, coordinate, mask, sample };
	const SKDLength count = fetch || ms ? 4 : 2;
	const SKDUint32 opcode = fetch ? SKD_SPV_OP_IMAGE_FETCH : SKD_SPV_OP_IMAGE_READ;
	const SKDUint32 result_type = skd_spirv_value_type(spirv, result);
	spirv->values[result].id = skd_spirv_op(spirv, opcode, result_type, words, count);
}

static void skd_spirv_query(SKDSPIRV* spirv, const SKDIRInst* inst) {
	const SKDIRValue result = skd_ir_result(inst);
	const SKDType* const type = skd_spirv_type_of(spirv, skd_ir_index(inst, 0));
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDUint32 image = skd_spirv_image_of(spirv, skd_ir_index(inst, 0));
	SKDUint32 words[2] = { image, 0 };
	SKDUint32 code = SKD_SPIRV_OPCODES[opcode].code;
	SKDLength count = 1;
	if (opcode == SKD_IR_QUERYSIZE && skd_type_is_mipmapped(type)) {
		const SKDBool has_level = skd_slice_length(skd_ir_operands(inst)) == 2;
		words[1] = has_level ? skd_spirv_operand(spirv, inst, 1) : skd_spirv_constant_u32(spirv, 0);
		code = SKD_SPV_OP_IMAGE_QUERY_SIZE_LOD;
		count = 2;
	} else if (opcode == SKD_IR_QUERYSIZE) {
		code = SKD_SPV_OP_IMAGE_QUERY_SIZE;
	}
	const SKDUint32 result_type = skd_spirv_value_type(spirv, result);
	spirv->values[result].id = skd_spirv_op(spirv, code, result_type, words, count);
}

static void skd_spirv_sample(SKDSPIRV* spirv, const SKDIRInst* inst) {
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDIRValue source = skd_ir_index(inst, 0);
	const SKDIRValue result = skd_ir_result(inst);
	const SKDUint32 code = SKD_SPIRV_OPCODES[opcode].code;
	const SKDBool sparse = skd_ir_dense(opcode) != opcode;
	const SKDSPIRVValue* const record = &spirv->values[source];
	const SKDUint32 image =
		skd_spirv_image(spirv, skd_spirv_type_of(spirv, source), record->format, record->depth);
	SKDArray(SKDUint32, 10) words;
	skd_array_init(words);
	if (skd_spirv_is_combined(spirv, source)) {
		skd_array_push(words, skd_spirv_combined_of(spirv, source, image));
	} else {
		const SKDUint32 sampled =
			skd_spirv_intern_type(spirv, SKD_SPV_OP_TYPE_SAMPLED_IMAGE, &image, 1);
		const SKDUint32 type = skd_spirv_intern_type(spirv, SKD_SPV_OP_TYPE_SAMPLER, SKD_NULLPTR, 0);
		const SKDUint32 texture = skd_spirv_part(spirv, source, image, record->base, 0);
		const SKDUint32 state = skd_spirv_part(spirv, source, type, record->sampler, 2);
		skd_array_push(words, skd_spirv_op2(spirv, SKD_SPV_OP_SAMPLED_IMAGE, sampled, texture, state));
	}
	skd_array_push(words, skd_spirv_operand(spirv, inst, 1));
	if (opcode == SKD_IR_QUERYLOD) {
		const SKDUint32 f32 = skd_spirv_value_type(spirv, result);
		const SKDUint32 pair = skd_spirv_vector(spirv, f32, 2);
		const SKDLength n_words = skd_array_length(words);
		const SKDUint32 lod = skd_spirv_op(spirv, code, pair, skd_array_begin(words), n_words);
		spirv->values[result].id = skd_spirv_composite_extract(spirv, f32, lod, 0);
		spirv->values[result + 1].id = skd_spirv_composite_extract(spirv, f32, lod, 1);
		return;
	}
	const SKDLength mask = skd_ir_image_mask(opcode);
	const SKDUint32 bits = skd_ir_index(inst, mask);
	for (SKDLength i = 2; i < mask; i++) {
		skd_array_push(words, skd_spirv_operand(spirv, inst, i));
	}
	if (bits != 0) {
		skd_array_push(words, bits);
	}
	for (SKDLength n = skd_slice_length(skd_ir_operands(inst)), i = mask + 1; i < n; i++) {
		skd_array_push(words, skd_spirv_operand(spirv, inst, i));
	}
	if ((bits & SKD_IR_IMAGE_CLAMP) != 0) {
		skd_spirv_require(spirv, SKD_GEN_EXT_CLAMP);
	}
	if ((bits & SKD_IR_IMAGE_OFFSETS) != 0) {
		skd_spirv_declare_capability(spirv, SKD_SPV_GATHER_EXTENDED);
	}
	const SKDUint32 texel = skd_spirv_value_type(spirv, result);
	const SKDUint32 members[2] = { skd_spirv_int(spirv, 32, false), texel };
	const SKDUint32* const operands = skd_array_begin(words);
	const SKDLength n_words = skd_array_length(words);
	if (!sparse) {
		spirv->values[result].id = skd_spirv_op(spirv, code, texel, operands, n_words);
		return;
	}
	const SKDUint32 type = skd_spirv_intern_type(spirv, SKD_SPV_OP_TYPE_STRUCT, members, 2);
	const SKDUint32 pair = skd_spirv_op(spirv, code, type, operands, n_words);
	spirv->values[result].id = skd_spirv_composite_extract(spirv, texel, pair, 1);
	const SKDUint32 result_type = skd_spirv_value_type(spirv, result + 1);
	const SKDUint32 residency = skd_spirv_composite_extract(spirv, members[0], pair, 0);
	const SKDUint32 resident =
		skd_spirv_op1(spirv, SKD_SPV_OP_IMAGE_SPARSE_TEXELS_RESIDENT, result_type, residency);
	spirv->values[result + 1].id = resident;
}

// Pass thread references to a whole variable or parameter as is. References to anything inside one
// are copied to a local before the call and back after it, like inout.
static void skd_spirv_call(SKDSPIRV* spirv, const SKDIRInst* inst) {
	const SKDUint32 function_id = skd_ir_index(inst, 0);
	const SKDIRFunction* const callee = skd_slice_load(spirv->base.module->functions, function_id);
	const SKDTypes params = skd_type_params(callee->symbol.type);
	const SKDIRValues operands = skd_ir_operands(inst);
	const SKDIRValue result = skd_ir_result(inst);
	const SKDUint32 n_results = skd_ir_result_count(spirv->base.module, spirv->base.function, inst);
	const SKDType* const ret = skd_type_result(callee->symbol.type);
	const SKDUint32 result_type = skd_spirv_type(spirv, ret, SKD_SPV_NO_LAYOUT);
	const SKDUint32 id = skd_spirv_id(spirv);
	SKDArray(SKDUint32, 4 * SKD_IR_LIMIT) words;
	SKDUint32 copies[SKD_IR_LIMIT + 1];
	skd_array_init(words);
	skd_array_push(words, result_type);
	skd_array_push(words, id);
	if (!spirv->functions[function_id]) {
		spirv->functions[function_id] = skd_spirv_id(spirv);
		skd_vec_push(spirv->base.ctx, spirv->callees, function_id);
	}
	skd_array_push(words, spirv->functions[function_id]);
	for skd_slice_enumerate(i, params) {
		const SKDType* const param = skd_slice_load(params, i);
		const SKDSPIRVValue* const pointer = &spirv->values[skd_ir_index(inst, i + 1)];
		copies[i] = 0;
		if (param->kind != SKD_TYPE_KIND_REF || pointer->count == 0) {
			skd_array_push(words, skd_spirv_operand(spirv, inst, i + 1));
			continue;
		}
		const SKDType* const target = skd_type_nonref(param);
		copies[i] = skd_spirv_local(spirv, skd_spirv_type(spirv, target, SKD_SPV_NO_LAYOUT));
		const SKDUint32 loaded = skd_spirv_load(spirv, pointer, target, SKD_SPV_NO_LAYOUT);
		skd_spirv_emit2(spirv, SKD_SPIRV_BODY, SKD_SPV_OP_STORE, copies[i], loaded);
		skd_array_push(words, copies[i]);
	}
	const SKDLength n_words = skd_array_length(words);
	skd_spirv_emit(spirv, SKD_SPIRV_BODY, SKD_SPV_OP_FUNCTION_CALL, skd_array_begin(words), n_words);
	for skd_slice_enumerate(i, params) {
		if (!copies[i]) {
			continue;
		}
		const SKDType* const target = skd_type_nonref(skd_slice_load(params, i));
		const SKDUint32 type = skd_spirv_type(spirv, target, SKD_SPV_NO_LAYOUT);
		const SKDUint32 loaded = skd_spirv_op1(spirv, SKD_SPV_OP_LOAD, type, copies[i]);
		const SKDSPIRVValue* const pointer = &spirv->values[skd_slice_load(operands, i + 1)];
		skd_spirv_store(spirv, pointer, target, loaded, SKD_SPV_NO_LAYOUT);
	}
	if (n_results == 1) {
		spirv->values[result].id = id;
		return;
	}
	for (SKDUint32 i = 0; i < n_results; i++) {
		const SKDUint32 type = skd_spirv_value_type(spirv, result + i);
		spirv->values[result + i].id = skd_spirv_composite_extract(spirv, type, id, i);
	}
}

static void skd_spirv_end(SKDSPIRV* spirv, SKDUint32 opcode, SKDUint32 operand, SKDLength count) {
	spirv->label = 0;
	skd_spirv_emit(spirv, SKD_SPIRV_BODY, opcode, &operand, count);
}

static void skd_spirv_branch(SKDSPIRV* spirv, SKDUint32 target) {
	skd_spirv_end(spirv, SKD_SPV_OP_BRANCH, target, 1);
}

static SKDBool skd_spirv_empty(const SKDIRBlock* block) {
	return skd_slice_length(block->insts) == 1
	    && skd_ir_opcode(skd_slice_data(block->insts)->inst) == SKD_IR_YIELD;
}

static SKDBool skd_spirv_is_reached(const SKDUint32* labels, SKDLength count) {
	for (SKDLength i = 0; i < count; i++) {
		if (labels[i] != 0) {
			return true;
		}
	}
	return false;
}

static void skd_spirv_if(SKDSPIRV* spirv, const SKDIRInst* inst) {
	const SKDIRBlock* const arms[2] = {
		skd_ir_block(spirv->base.function, inst, 0), skd_ir_block(spirv->base.function, inst, 1)
	};
	const SKDUint32 head = spirv->label;
	const SKDUint32 merge = skd_spirv_id(spirv);
	const SKDSPIRVSelection selection = { { 0, 0 }, merge, 0 };
	// Arms that only yield branch straight to the merge block, except when both arms only yield since
	// a PHI cannot have two values from the same block.
	const SKDBool empty = skd_spirv_empty(arms[0]) != skd_spirv_empty(arms[1]);
	SKDUint32 labels[2];
	labels[0] = empty && skd_spirv_empty(arms[0]) ? merge : skd_spirv_id(spirv);
	labels[1] = empty && skd_spirv_empty(arms[1]) ? merge : skd_spirv_id(spirv);
	skd_spirv_emit2(spirv, SKD_SPIRV_BODY, SKD_SPV_OP_SELECTION_MERGE, merge, 0);
	const SKDUint32 branch[3] = { skd_spirv_operand(spirv, inst, 0), labels[0], labels[1] };
	skd_spirv_emit(spirv, SKD_SPIRV_BODY, SKD_SPV_OP_BRANCH_CONDITIONAL, branch, 3);
	skd_vec_push(spirv->base.ctx, spirv->selections, selection);
	for (SKDLength i = 0; i < 2; i++) {
		skd_vec_last(spirv->selections).arm = (SKDUint32)i;
		if (labels[i] == merge) {
			skd_vec_last(spirv->selections).labels[i] = head;
			continue;
		}
		skd_spirv_label(spirv, labels[i]);
		skd_spirv_block(spirv, arms[i], 0);
	}
	spirv->last_selection = skd_vec_pop(spirv->selections);
	skd_spirv_label(spirv, merge);
	// Blocks without any incoming edge still have to end.
	if (!skd_spirv_is_reached(spirv->last_selection.labels, 2)) {
		skd_spirv_end(spirv, SKD_SPV_OP_UNREACHABLE, 0, 0);
	}
}

static SKDUint32 skd_spirv_phi(SKDSPIRV* spirv, SKDUint32 type, SKDUint32 id, const SKDIRInst* phi,
                               SKDLength first, const SKDUint32* labels, SKDLength count)
{
	SKDUint32 words[2 * SKD_IR_LIMIT + 8];
	SKDLength n_words = 2;
	words[0] = type;
	words[1] = id;
	for (SKDLength i = 0; i < count; i++) {
		if (labels[i] == 0) {
			continue;
		}
		words[n_words] = skd_spirv_operand(spirv, phi, first + i);
		words[n_words + 1] = labels[i];
		n_words += 2;
	}
	const SKDUint32 opcode = n_words == 2 ? skd_spirv_code(UNDEF) : skd_spirv_code(PHI);
	skd_spirv_emit(spirv, SKD_SPIRV_BODY, opcode, words, n_words);
	return id;
}

// PHIs at the top of a loop go in the header and have the value from before the loop and one from
// the continue block. Values from every continue are merged in the continue block.
static void skd_spirv_loop(SKDSPIRV* spirv, const SKDIRInst* inst) {
	SKDContext* const ctx = spirv->base.ctx;
	const SKDIRBlock* const body = skd_ir_block(spirv->base.function, inst, 0);
	const SKDLength n_phis = skd_ir_count_phis(body, 0);
	const SKDUint32 before = spirv->label;
	SKDSPIRVLoop loop;
	SKDArena* const scratch = skd_spirv_acquire(spirv);
	SKDUint32* const merges = skd_spirv_alloc_ids(spirv, scratch, n_phis + 1);
	loop.header = skd_spirv_id(spirv);
	loop.continue_target = skd_spirv_id(spirv);
	loop.merge = skd_spirv_id(spirv);
	const SKDUint32 start = skd_spirv_id(spirv);
	loop.continues = skd_vec_length(spirv->labels);
	loop.breaks = loop.continues + body->continues;
	skd_vec_resize(ctx, spirv->labels, loop.breaks + body->breaks);
	skd_spirv_branch(spirv, loop.header);
	skd_spirv_label(spirv, loop.header);
	for (SKDLength i = 0; i < n_phis; i++) {
		const SKDIRInst* const phi = skd_slice_addr(body->insts, i)->inst;
		const SKDIRValue result = skd_ir_result(phi);
		const SKDUint32 type = skd_spirv_value_type(spirv, result);
		merges[i] = skd_spirv_id(spirv);
		spirv->values[result].id = skd_spirv_id(spirv);
		const SKDUint32 entry = skd_spirv_operand(spirv, phi, 0);
		const SKDUint32 words[6] = {
			type, spirv->values[result].id, entry, before, merges[i], loop.continue_target
		};
		skd_spirv_emit(spirv, SKD_SPIRV_BODY, skd_spirv_code(PHI), words, 6);
	}
	const SKDUint32 merge[3] = { loop.merge, loop.continue_target, 0 };
	skd_spirv_emit(spirv, SKD_SPIRV_BODY, SKD_SPV_OP_LOOP_MERGE, merge, 3);
	skd_spirv_branch(spirv, start);
	skd_spirv_label(spirv, start);
	skd_vec_push(ctx, spirv->loops, loop);
	skd_spirv_block(spirv, body, n_phis);
	spirv->last_loop = skd_vec_pop(spirv->loops);
	skd_spirv_label(spirv, loop.continue_target);
	for (SKDLength i = 0; i < n_phis; i++) {
		const SKDIRInst* const phi = skd_slice_addr(body->insts, i)->inst;
		const SKDUint32 type = skd_spirv_value_type(spirv, skd_ir_result(phi));
		const SKDUint32* const labels = spirv->labels + loop.continues;
		skd_spirv_phi(spirv, type, merges[i], phi, 1, labels, body->continues);
	}
	skd_spirv_branch(spirv, loop.header);
	skd_spirv_label(spirv, loop.merge);
	if (!skd_spirv_is_reached(spirv->labels + loop.breaks, body->breaks)) {
		skd_spirv_end(spirv, SKD_SPV_OP_UNREACHABLE, 0, 0);
	}
	skd_spirv_release(spirv, scratch);
}

// Write the results of the entry point to the outputs and return one value, or several in a struct,
// from every other function.
static void skd_spirv_return(SKDSPIRV* spirv, const SKDIRInst* inst) {
	const SKDLength count = skd_slice_length(skd_ir_operands(inst));
	const SKDBool entry = spirv->base.function == spirv->base.entry;
	SKDUint32 values[SKD_IR_LIMIT + 1];
	if (entry && count == 1) {
		const SKDType* const result = skd_type_underlying(skd_spirv_operand_type(spirv, inst, 0));
		const SKDUint32 composite = skd_spirv_operand(spirv, inst, 0);
		for skd_slice_enumerate(i, spirv->base.entry->outputs) {
			const SKDType* const field = skd_type_member(result, i);
			const SKDUint32 type = skd_spirv_type(spirv, field, SKD_SPV_NO_LAYOUT);
			const SKDUint32 part = skd_spirv_composite_extract(spirv, type, composite, i);
			skd_spirv_emit2(spirv, SKD_SPIRV_BODY, SKD_SPV_OP_STORE, spirv->outputs[i], part);
		}
	}
	if (entry || count == 0) {
		skd_spirv_end(spirv, SKD_SPV_OP_RETURN, 0, 0);
		return;
	} else if (count == 1) {
		skd_spirv_end(spirv, SKD_SPV_OP_RETURN_VALUE, skd_spirv_operand(spirv, inst, 0), 1);
		return;
	}
	const SKDType* const type = skd_type_result(spirv->base.function->symbol.type);
	const SKDUint32 code = skd_spirv_code(CONSTRUCT);
	skd_spirv_splat_operands(spirv, inst, values, 0);
	const SKDUint32 result_type = skd_spirv_type(spirv, type, SKD_SPV_NO_LAYOUT);
	const SKDUint32 value = skd_spirv_op(spirv, code, result_type, values, count);
	skd_spirv_end(spirv, SKD_SPV_OP_RETURN_VALUE, value, 1);
}

static SKDBool skd_spirv_is_subgroup(SKDIROpcode opcode) {
	const SKDUint32 code = SKD_SPIRV_OPCODES[opcode].code;
	const SKDBool core = code >= SKD_SPV_OP_GROUP_NON_UNIFORM_ELECT
	                  && code <= SKD_SPV_OP_GROUP_NON_UNIFORM_QUAD_SWAP;
	return core || code == SKD_SPV_OP_GROUP_NON_UNIFORM_ROTATE_KHR;
}

static SKDUint32 skd_spirv_scope(SKDSPIRV* spirv, const SKDIRInst* inst, SKDLength at) {
	const SKDUint32 scope = skd_ir_index(inst, at);
	skd_gen_check_scope(&spirv->base, scope, SKD_STATUS_INVALID);
	return skd_spirv_constant_u32(spirv, SKD_SPIRV_SCOPES[scope]);
}

static void skd_spirv_barrier(SKDSPIRV* spirv, const SKDIRInst* inst) {
	const SKDLength n_operands = skd_slice_length(skd_ir_operands(inst));
	const SKDUint32 code = SKD_SPIRV_OPCODES[skd_ir_opcode(inst)].code;
	SKDUint32 words[3];
	for (SKDLength i = 0; i + 1 < n_operands; i++) {
		words[i] = skd_spirv_scope(spirv, inst, i);
	}
	words[n_operands - 1] = skd_spirv_constant_u32(spirv, skd_ir_index(inst, n_operands - 1));
	skd_spirv_emit(spirv, SKD_SPIRV_BODY, code, words, n_operands);
}

static SKDUint32 skd_spirv_subgroup(SKDSPIRV* spirv, const SKDIRInst* inst) {
	const SKDIRValue result = skd_ir_result(inst);
	const SKDUint32 type = skd_spirv_value_type(spirv, result);
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDString name = SKD_IR_OPCODES[opcode].name;
	const SKDLength n_operands = skd_slice_length(skd_ir_operands(inst));
	const SKDBool scan = skd_ir_is_scan(opcode);
	const SKDBool clustered = scan && n_operands == 3;
	const SKDUint32 code = SKD_SPIRV_OPCODES[opcode].code;
	const SKDBool broadcast = opcode == SKD_IR_SIMDBROADCAST || opcode == SKD_IR_QUADBROADCAST;
	SKDArray(SKDUint32, 4) words;
	skd_array_init(words);
	if (spirv->version < 130) {
		return skd_spirv_fail(spirv, "simdgroup operations need SPIR-V 1.3");
	} else if (clustered && skd_ir_index(inst, 1) != SKD_IR_SCAN_REDUCE) {
		return skd_spirv_fail(spirv, "the SPIR-V target only clusters reductions");
	} else if (broadcast && spirv->version < 150 && !skd_ir_is_literal_at(inst, 1)) {
		return skd_spirv_fail(spirv, "'{}' needs a constant lane before SPIR-V 1.5", name);
	}
	skd_array_push(words, skd_spirv_constant_u32(spirv, SKD_SPIRV_SCOPES[SKD_IR_SCOPE_SIMDGROUP]));
	if (scan || opcode == SKD_IR_SIMDBALLOTCOUNT) {
		skd_array_push(words, clustered ? 3 : skd_ir_index(inst, 1));
	}
	for (SKDLength i = skd_ir_names_type(opcode); i < n_operands; i++) {
		const SKDBool fixed = skd_ir_is_fixed(opcode, i);
		if (fixed && opcode != SKD_IR_QUADSWAP && i != 2) {
			continue;
		}
		const SKDUint32 id = fixed
			? skd_spirv_constant_u32(spirv, skd_ir_index(inst, i))
			: skd_spirv_operand(spirv, inst, i);
		skd_array_push(words, id);
	}
	if (clustered) {
		skd_spirv_require(spirv, SKD_GEN_EXT_SUBGROUP_CLUSTERED);
	}
	return skd_spirv_op(spirv, code, type, skd_array_begin(words), skd_array_length(words));
}

static void skd_spirv_texel_pointer(SKDSPIRV* spirv, const SKDIRInst* inst) {
	const SKDIRValue result = skd_ir_result(inst);
	const SKDType* const type = skd_spirv_type_of(spirv, result);
	const SKDUint32 image = spirv->values[skd_ir_index(inst, 0)].base;
	const SKDLength n_operands = skd_slice_length(skd_ir_operands(inst));
	const SKDUint32 lane = skd_spirv_type(spirv, skd_type_nonref(type), SKD_SPV_NO_LAYOUT);
	const SKDUint32 pointer = skd_spirv_pointer(spirv, SKD_SPV_IMAGE, lane);
	const SKDUint32 coordinate = skd_spirv_operand(spirv, inst, 1);
	const SKDUint32 sample = n_operands == 3
		? skd_spirv_operand(spirv, inst, 2)
		: skd_spirv_constant_u32(spirv, 0);
	const SKDUint32 words[3] = { image, coordinate, sample };
	if (!image) {
		skd_spirv_fail(spirv, "the SPIR-V target cannot take a texel of a stored image yet");
	}
	skd_spirv_mark_access(spirv, image, 3);
	skd_spirv_record_base(spirv, result, image, SKD_SPV_IMAGE, SKD_SPV_NO_LAYOUT);
	spirv->values[result].id = skd_spirv_op(spirv, SKD_SPV_OP_IMAGE_TEXEL_POINTER, pointer, words, 3);
}

static void skd_spirv_atomic(SKDSPIRV* spirv, const SKDIRInst* inst) {
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDString name = SKD_IR_OPCODES[opcode].name;
	const SKDUint32 code = SKD_SPIRV_OPCODES[opcode].code;
	const SKDIRValue result = skd_ir_result(inst);
	const SKDLength n_operands = skd_slice_length(skd_ir_operands(inst));
	const SKDSPIRVValue* const pointer = &spirv->values[skd_ir_index(inst, 0)];
	const SKDType* const target = skd_type_nonref(skd_spirv_operand_type(spirv, inst, 0));
	const SKDScalarType scalar = skd_type_scalar_of(target);
	const SKDBool swaps = opcode == SKD_IR_ATOMICCMPXCHG;
	const SKDUint32 semantics = skd_ir_index(inst, n_operands - 1);
	const SKDUint32 unequal = semantics & SKD_IR_SEMANTICS_ACQUIRES
		? SKD_IR_SEMANTICS_ACQUIRE | (semantics & SKD_IR_SEMANTICS_MEMORY)
		: 0;
	const SKDUint8 access = opcode == SKD_IR_ATOMICLOAD
		? 1
		: (opcode == SKD_IR_ATOMICSTORE ? 2 : 3);
	const SKDGenOptions* const options = spirv->base.options;
	const SKDBool real = scalar.kind == SKD_SCALAR_KIND_FLOAT;
	const SKDBool extremes = opcode == SKD_IR_ATOMICFMIN || opcode == SKD_IR_ATOMICFMAX;
	SKDArray(SKDUint32, 6) words;
	skd_array_init(words);
	if (scalar.bits < 32 || (swaps && real)
	 || (!spirv->environment->vulkan && (real || scalar.bits == 64)))
	{
		skd_spirv_fail(spirv, "the SPIR-V target does not have '{}' on '{}'", name, target);
	} else if (extremes && !options->vk_shader_atomic_float2) {
		skd_spirv_fail(spirv, "'{}' on '{}' needs the option 'vk_shader_atomic_float2'", name, target);
	} else if (real && !options->vk_shader_atomic_float) {
		skd_spirv_fail(spirv, "'{}' on '{}' needs the option 'vk_shader_atomic_float'", name, target);
	} else if (scalar.bits == 64 && !options->vk_shader_atomic_int64) {
		skd_spirv_fail(spirv, "'{}' on '{}' needs the option 'vk_shader_atomic_int64'", name, target);
	} else if (scalar.bits == 64) {
		skd_spirv_require(spirv, SKD_GEN_EXT_ATOMIC_INT64);
	}
	skd_spirv_mark_access(spirv, pointer->base, access);
	skd_array_push(words, pointer->id);
	skd_array_push(words, skd_spirv_scope(spirv, inst, n_operands - 2));
	skd_array_push(words, skd_spirv_constant_u32(spirv, semantics));
	if (swaps) {
		skd_array_push(words, skd_spirv_constant_u32(spirv, unequal));
		skd_array_push(words, skd_spirv_operand(spirv, inst, 2));
	}
	for (SKDLength i = 1; i + 2 < n_operands - swaps; i++) {
		skd_array_push(words, skd_spirv_operand(spirv, inst, i));
	}
	const SKDLength n_words = skd_array_length(words);
	if (!result) {
		skd_spirv_emit(spirv, SKD_SPIRV_BODY, code, skd_array_begin(words), n_words);
		return;
	}
	const SKDUint32 type = skd_spirv_type(spirv, target, SKD_SPV_NO_LAYOUT);
	spirv->values[result].id = skd_spirv_op(spirv, code, type, skd_array_begin(words), n_words);
}

static void skd_spirv_inst(SKDSPIRV* spirv, const SKDIRInst* inst, SKDIROpcode after) {
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDIRValues operands = skd_ir_operands(inst);
	const SKDIRValue result = skd_ir_result(inst);
	skd_spirv_require(spirv, SKD_SPIRV_OPCODES[opcode].extension);
	switch (opcode) {
	case SKD_IR_NOP: case SKD_IR_ALLOCA: break;
	case SKD_IR_PHI: {
		// PHIs after an if or a loop get one value per incoming edge.
		const SKDUint32 type = skd_spirv_value_type(spirv, result);
		const SKDUint32 id = skd_spirv_id(spirv);
		const SKDUint32* const labels = after == SKD_IR_IF
			? spirv->last_selection.labels
			: spirv->labels + spirv->last_loop.breaks;
		const SKDLength count = skd_slice_length(operands);
		spirv->values[result].id = skd_spirv_phi(spirv, type, id, inst, 0, labels, count);
		break;
	}
	case SKD_IR_IF: skd_spirv_if(spirv, inst); break;
	case SKD_IR_LOOP: skd_spirv_loop(spirv, inst); break;
	case SKD_IR_BR: break;
	case SKD_IR_YIELD: {
		SKDSPIRVSelection* const selection = &skd_vec_last(spirv->selections);
		selection->labels[selection->arm] = spirv->label;
		skd_spirv_branch(spirv, selection->merge);
		break;
	}
	case SKD_IR_BREAK: case SKD_IR_CONTINUE: {
		const SKDSPIRVLoop loop = skd_vec_last(spirv->loops);
		const SKDUint32 edge = skd_ir_index(inst, 0);
		if (opcode == SKD_IR_BREAK) {
			spirv->labels[loop.breaks + edge] = spirv->label;
			skd_spirv_branch(spirv, loop.merge);
		} else {
			spirv->labels[loop.continues + edge] = spirv->label;
			skd_spirv_branch(spirv, loop.continue_target);
		}
		break;
	}
	case SKD_IR_RETURN: skd_spirv_return(spirv, inst); break;
	case SKD_IR_KILL: {
		const SKDBool terminate = spirv->environment->vulkan && spirv->version >= 160;
		skd_spirv_end(spirv, terminate ? SKD_SPV_OP_TERMINATE_INVOCATION : SKD_SPV_OP_KILL, 0, 0);
		break;
	}
	case SKD_IR_DEMOTE:
		skd_spirv_emit(spirv, SKD_SPIRV_BODY, SKD_SPV_OP_DEMOTE, SKD_NULLPTR, 0);
		break;
	case SKD_IR_GLOBAL: {
		const SKDUint32 global_id = skd_ir_index(inst, 0);
		SKDUint32 space = 0;
		if (skd_slice_load(spirv->base.module->globals, global_id)->storage == SKD_IR_STORAGE_BOUND) {
			skd_spirv_bound(spirv, global_id, result);
			break;
		}
		const SKDUint32 id = skd_spirv_global(spirv, global_id, &space);
		skd_spirv_record_base(spirv, result, id, space, SKD_SPV_NO_LAYOUT);
		break;
	}
	case SKD_IR_ACCESS: skd_spirv_access(spirv, inst); break;
	case SKD_IR_LAYER: {
		const SKDType* const type = skd_spirv_operand_type(spirv, inst, 0);
		skd_spirv_fail(spirv, "the SPIR-V target cannot use a single layer of '{}' here yet", type);
		break;
	}
	case SKD_IR_SLOT: spirv->values[result].id = spirv->values[skd_ir_index(inst, 0)].id; break;
	case SKD_IR_NURI:
		if (skd_ir_is_literal_at(inst, 0)) {
			spirv->values[result].id = skd_spirv_operand(spirv, inst, 0);
		} else {
			spirv->values[result] = spirv->values[skd_ir_index(inst, 0)];
		}
		break;
	case SKD_IR_SAMPLED: {
		const SKDSPIRVValue texture = spirv->values[skd_ir_index(inst, 0)];
		const SKDSPIRVValue sampler = spirv->values[skd_slice_load(operands, 1)];
		const SKDUint32 word = skd_spirv_int(spirv, 32, false);
		const SKDUint32 zero = skd_spirv_constant_u32(spirv, 0);
		const SKDUint32 type = skd_spirv_value_type(spirv, result);
		SKDSPIRVValue* const record = &spirv->values[result];
		SKDUint32 parts[4];
		for (SKDUint32 i = 0; i < 2; i++) {
			parts[i] = texture.base ? zero : skd_spirv_composite_extract(spirv, word, texture.id, i);
			parts[i + 2] = sampler.base ? zero : skd_spirv_composite_extract(spirv, word, sampler.id, i);
		}
		record->id = skd_spirv_op(spirv, skd_spirv_code(CONSTRUCT), type, parts, 4);
		record->base = texture.base;
		record->sampler = sampler.base;
		record->format = texture.format;
		record->depth = texture.depth;
		record->joined = 1;
		break;
	}
	case SKD_IR_LOAD: {
		const SKDSPIRVValue* const ref = &spirv->values[skd_ir_index(inst, 0)];
		if (ref->heap) {
			skd_spirv_operand(spirv, inst, 0);
			break;
		}
		SKDSPIRVValue* const record = &spirv->values[result];
		const SKDType* const type = skd_spirv_type_of(spirv, result);
		record->layout = record->read ? (SKDUint8)SKD_SPV_NO_LAYOUT : ref->layout;
		record->id = skd_spirv_load(spirv, ref, type, (SKDSPIRVLayout)record->layout);
		break;
	}
	case SKD_IR_STORE: {
		const SKDType* const type = skd_spirv_operand_type(spirv, inst, 1);
		const SKDUint32 value = skd_spirv_operand(spirv, inst, 1);
		const SKDUint8 from = skd_ir_is_literal_at(inst, 1)
			? 0
			: spirv->values[skd_slice_load(operands, 1)].layout;
		const SKDSPIRVValue* const pointer = &spirv->values[skd_ir_index(inst, 0)];
		skd_spirv_store(spirv, pointer, type, value, (SKDSPIRVLayout)from);
		break;
	}
	case SKD_IR_CALL: skd_spirv_call(spirv, inst); break;
	case SKD_IR_IMGLOAD: case SKD_IR_IMGSTORE: skd_spirv_texel(spirv, inst); break;
	case SKD_IR_QUERYSIZE: case SKD_IR_QUERYLEVELS: case SKD_IR_QUERYSAMPLES:
		skd_spirv_query(spirv, inst);
		break;
	case SKD_IR_SAMPLE: case SKD_IR_SAMPLELOD: case SKD_IR_GATHER: case SKD_IR_QUERYLOD:
	case SKD_IR_SPARSESAMPLE: case SKD_IR_SPARSESAMPLELOD: case SKD_IR_SPARSEGATHER:
	case SKD_IR_SAMPLECMP: case SKD_IR_SAMPLECMPLOD: case SKD_IR_GATHERCMP:
	case SKD_IR_SPARSESAMPLECMP: case SKD_IR_SPARSESAMPLECMPLOD:
	case SKD_IR_SPARSEGATHERCMP: skd_spirv_sample(spirv, inst); break;
	case SKD_IR_FMODF: case SKD_IR_FFREXP: skd_spirv_pair(spirv, inst); break;
	case SKD_IR_IADDC: case SKD_IR_ISUBB: case SKD_IR_IMULE:
	case SKD_IR_UMULE: skd_spirv_extended(spirv, inst); break;
	case SKD_IR_BARRIER: case SKD_IR_FENCE: skd_spirv_barrier(spirv, inst); break;
	case SKD_IR_TEXEL: skd_spirv_texel_pointer(spirv, inst); break;
	default:
		if (skd_ir_is_atomic(opcode)) {
			skd_spirv_atomic(spirv, inst);
			break;
		}
		spirv->values[result].id = skd_spirv_is_subgroup(opcode)
			? skd_spirv_subgroup(spirv, inst)
			: skd_spirv_expression(spirv, inst);
	}
}

static void skd_spirv_block(SKDSPIRV* spirv, const SKDIRBlock* block, SKDLength from) {
	for (; block; block = skd_ir_next(spirv->base.function, block), from = 0) {
		const SKDUint32 fast = skd_gen_math(spirv->base.options, block->fast);
		const SKDUint32 mode = skd_spirv_fast_math(spirv, fast);
		SKDIROpcode after = SKD_IR_NOP;
		if ((fast & SKD_SPIRV_FINITE) != SKD_SPIRV_FINITE) {
			spirv->preserve = true;
		}
		for (SKDLength n = skd_slice_length(block->insts), i = from; i < n; i++) {
			const SKDIRInst* const inst = skd_slice_addr(block->insts, i)->inst;
			const SKDIROpcode opcode = skd_ir_opcode(inst);
			const SKDBool strict = skd_ir_is_invariant(&spirv->invariant, skd_ir_result(inst));
			const SKDUint32 inst_mode = strict ? skd_spirv_fast_math(spirv, 0) : mode;
			const SKDBool math = SKD_IR_OPCODES[opcode].kinds == SKD_KINDS_FLOAT;
			spirv->preserve = spirv->preserve || strict;
			spirv->fast_math = math ? inst_mode : spirv->fast_math_default;
			spirv->fast = strict ? 0 : fast;
			skd_spirv_inst(spirv, inst, after);
			after = opcode == SKD_IR_IF || opcode == SKD_IR_LOOP
				? opcode
				: (opcode == SKD_IR_PHI ? after : SKD_IR_NOP);
		}
	}
}

// Make every alloca a variable in the first block of the function.
static void skd_spirv_declare_alloca(SKDSPIRV* spirv, const SKDIRInst* inst) {
	const SKDIRValue result = skd_ir_result(inst);
	const SKDType* const target = skd_type_nonref(skd_spirv_type_of(spirv, result));
	const SKDUint32 id = skd_spirv_local(spirv, skd_spirv_type(spirv, target, SKD_SPV_NO_LAYOUT));
	skd_spirv_record_base(spirv, result, id, SKD_SPV_FUNCTION, SKD_SPV_NO_LAYOUT);
}

static SKDBool skd_spirv_is_buffer(const SKDSPIRV* spirv, SKDIRValue pointer) {
	const SKDIRFunction* const fn = spirv->base.function;
	const SKDIRInst* const root = skd_ir_value_def(fn, skd_ir_handle_root(fn, pointer));
	if (!root || skd_ir_opcode(root) != SKD_IR_GLOBAL) {
		return false;
	}
	const SKDUint32 global_id = skd_ir_index(root, 0);
	const SKDIRBinding binding = skd_slice_load(spirv->base.module->globals, global_id)->binding;
	return binding.kind == SKD_IR_BIND_STORAGE || binding.kind == SKD_IR_BIND_CONSTANT;
}

static SKDBool skd_spirv_mark_uses(void* udata, SKDIRInst* inst) {
	SKDSPIRV* const spirv = (SKDSPIRV*)udata;
	const SKDIRFunction* const fn = spirv->base.function;
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	SKDUint64 parts = 0;
	if (opcode == SKD_IR_SELECT) {
		const SKDType* const type = skd_type_underlying(skd_ir_value_type(fn, skd_ir_result(inst)));
		parts = skd_type_is_lane(type) || skd_type_is_handle(type) ? 0 : skd_type_nodes(type);
	} else if (opcode == SKD_IR_LOAD || opcode == SKD_IR_STORE) {
		const SKDType* const type = opcode == SKD_IR_STORE
			? skd_spirv_operand_type(spirv, inst, 1)
			: skd_type_underlying(skd_ir_value_type(fn, skd_ir_result(inst)));
		const SKDIRValue pointer = skd_ir_index(inst, 0);
		if (skd_spirv_is_aggregate(type) && skd_spirv_is_buffer(spirv, pointer)) {
			parts = skd_type_nodes(type);
		}
	}
	if (parts > SKD_CONST_LIMIT - spirv->n_constituents) {
		skd_spirv_fail(spirv, "structs and arrays in this module need more than {} parts in SPIR-V",
			(SKDUint64)SKD_CONST_LIMIT);
	}
	spirv->n_constituents += parts;
	const SKDIRValues operands = skd_ir_operands(inst);
	const SKDLength first = opcode == SKD_IR_ACCESS;
	for skd_slice_enumerate(i, operands) {
		if (skd_ir_is_literal_at(inst, i)) {
			continue;
		}
		const SKDIRValue value = skd_slice_load(operands, i);
		const SKDIRInst* const source = skd_ir_value_def(fn, value);
		const SKDIROpcode source_opcode = source ? skd_ir_opcode(source) : SKD_IR_NOP;
		spirv->values[value].read |= opcode != SKD_IR_STORE || i != 1;
		if (i >= first && (source_opcode == SKD_IR_ACCESS || source_opcode == SKD_IR_GLOBAL)) {
			spirv->values[value].chain = 1;
		}
	}
	return true;
}

static void skd_spirv_begin(SKDSPIRV* spirv, const SKDIRFunction* function) {
	spirv->base.function = function;
	skd_bitset_resize(spirv->base.ctx, &spirv->nonuniform, skd_slice_length(function->values));
	skd_ir_find_nonuniform(spirv->base.module, function, &spirv->nonuniform, spirv->base.ctx);
	spirv->invariant = skd_ir_invariant_values(function, spirv->base.ctx);
	skd_vec_clear(spirv->values);
	skd_vec_clear(spirv->constants);
	skd_vec_clear(spirv->sections[SKD_SPIRV_HEAD]);
	skd_vec_clear(spirv->sections[SKD_SPIRV_LOCALS]);
	skd_vec_clear(spirv->sections[SKD_SPIRV_BODY]);
	skd_vec_clear(spirv->indexes);
	skd_vec_clear(spirv->selections);
	skd_vec_clear(spirv->loops);
	skd_vec_clear(spirv->labels);
	skd_vec_resize(spirv->base.ctx, spirv->values, skd_slice_length(function->values));
	skd_vec_resize(spirv->base.ctx, spirv->constants, skd_slice_length(function->values));
	skd_ir_visit(function, skd_ir_body(function), skd_spirv_mark_uses, spirv);
}

// Write the variables between the first label and the body.
static void skd_spirv_finish(SKDSPIRV* spirv) {
	skd_spirv_block(spirv, skd_ir_body(spirv->base.function), 0);
	skd_release_scratch_bitset(spirv->base.ctx, &spirv->invariant);
	skd_spirv_end(spirv, SKD_SPV_OP_FUNCTION_END, 0, 0);
	for (SKDLength i = SKD_SPIRV_HEAD; i < SKD_SPIRV_SECTION_COUNT; i++) {
		const SKDVec(SKDUint32) words = spirv->sections[i];
		skd_spirv_push_words(spirv, SKD_SPIRV_FUNCTIONS, words, skd_vec_length(words));
	}
}

static void skd_spirv_open(SKDSPIRV* spirv) {
	const SKDIRBlock* const body = skd_ir_body(spirv->base.function);
	const SKDUint32 label = skd_spirv_id(spirv);
	spirv->label = label;
	skd_spirv_emit(spirv, SKD_SPIRV_HEAD, SKD_SPV_OP_LABEL, &label, 1);
	for (SKDLength n = skd_ir_count_allocas(body), i = 0; i < n; i++) {
		skd_spirv_declare_alloca(spirv, skd_slice_load(body->insts, i).inst);
	}
}

static const SKDUint32 SKD_SPIRV_INLINES[] = {
#define SKD(name, text, spirv, ...) spirv,
#include "tab/ir_inline.inl"
};

static void skd_spirv_function(SKDSPIRV* spirv, SKDUint32 function_id) {
	const SKDIRFunction* const fn = skd_slice_load(spirv->base.module->functions, function_id);
	const SKDTypes params = skd_type_params(fn->symbol.type);
	const SKDIRValues args = fn->args;
	const SKDLength count = skd_slice_length(params) + 1;
	SKDUint32 types[SKD_IR_LIMIT + 1];
	SKDUint32 ids[SKD_IR_LIMIT + 1];
	skd_spirv_begin(spirv, fn);
	types[0] = skd_spirv_type(spirv, skd_type_result(fn->symbol.type), SKD_SPV_NO_LAYOUT);
	for skd_slice_enumerate(i, params) {
		const SKDType* const param = skd_slice_load(params, i);
		const SKDIRValue arg = skd_slice_load(args, i);
		const SKDUint32 param_id = skd_spirv_id(spirv);
		ids[i + 1] = param_id;
		types[i + 1] = skd_spirv_type(spirv, param, SKD_SPV_NO_LAYOUT);
		if (skd_type_in(param, SKD_SPACE_IMAGE)) {
			skd_spirv_fail(spirv, "the SPIR-V target cannot pass texels to functions");
		} else if (param->kind == SKD_TYPE_KIND_REF) {
			skd_spirv_record_base(spirv, arg, param_id, SKD_SPV_FUNCTION, SKD_SPV_NO_LAYOUT);
		} else {
			spirv->values[arg].id = param_id;
		}
	}
	const SKDUint32 id = spirv->functions[function_id];
	const SKDUint32 signature = skd_spirv_intern_type(spirv, SKD_SPV_OP_TYPE_FUNCTION, types, count);
	const SKDUint32 words[4] = { types[0], id, SKD_SPIRV_INLINES[fn->inlining], signature };
	skd_spirv_emit(spirv, SKD_SPIRV_HEAD, SKD_SPV_OP_FUNCTION, words, 4);
	for (SKDLength i = 1; i < count; i++) {
		skd_spirv_emit2(spirv, SKD_SPIRV_HEAD, SKD_SPV_OP_FUNCTION_PARAMETER, types[i], ids[i]);
	}
	skd_spirv_name(spirv, id, fn->symbol.name);
	skd_spirv_open(spirv);
	skd_spirv_finish(spirv);
}

static const SKDUint32 SKD_SPIRV_DEPTHS[] = {
#define SKD(name, text, ir, glsl, spirv, ...) spirv,
#include "tab/ir_depth.inl"
};

typedef struct SKDSPIRVInterpolation SKDSPIRVInterpolation;

struct SKDSPIRVInterpolation {
	SKDUint32       decoration; // or 0 for none
	SKDGenExtension extension;
};

static const SKDSPIRVInterpolation SKD_SPIRV_INTERPOLATIONS[] = {
#define SKD(name, text, glsl, spirv, air, sampled, extension, ...) \
	{ spirv, SKD_GEN_EXT_##extension },
#include "tab/ir_interpolate.inl"
};

static const SKDSPIRVInterpolation SKD_SPIRV_SAMPLINGS[] = {
#define SKD(name, text, glsl, spirv, air, extension) { spirv, SKD_GEN_EXT_##extension },
#include "tab/ir_sampling.inl"
};

static void skd_spirv_decorate_interpolation(SKDSPIRV* spirv, SKDUint32 id,
                                             SKDSPIRVInterpolation mode)
{
	if (mode.decoration != 0) {
		skd_spirv_require(spirv, mode.extension);
		skd_spirv_decorate(spirv, id, mode.decoration, 0, 0);
	}
}

// SPIR-V builtins in OpenGL and Vulkan.
static const struct {
	SKDUint32       numbers[2];
	SKDGenExtension extension;
} SKD_SPIRV_CONTEXTS[] = {
#define SKD(name, text, type, stages, glsl, spirv, opengl, air, msl, dxil, semantic, kind, system, \
            interpolate, row, extension) \
	{ { opengl, spirv }, SKD_GEN_EXT_##extension },
#include "tab/ir_context.inl"
};

static const struct {
	SKDUint32       numbers[2];
	SKDGenExtension extension;
	SKDBool         block;
} SKD_SPIRV_BUILTINS[] = {
#define SKD(name, text, type, length, stages, glsl, spirv, opengl, air, msl, semantic, kind, \
            system, interpolate, row, extension, block) \
	{ { opengl, spirv }, SKD_GEN_EXT_##extension, block },
#include "tab/ir_builtin.inl"
};

static SKDUint32 skd_spirv_interface_variable(SKDSPIRV* spirv, SKDUint32 space, const SKDType* type)
{
	const SKDUint32 pointee = skd_spirv_type(spirv, type, SKD_SPV_NO_LAYOUT);
	const SKDUint32 id = skd_spirv_variable(spirv, space, pointee, 0);
	skd_vec_push(spirv->base.ctx, spirv->interfaces, id);
	skd_spirv_require_bit_storage(spirv, type, space, SKD_SPV_NO_LAYOUT);
	return id;
}

static SKDUint32 skd_spirv_words(SKDSPIRV* spirv, SKDUint32 space) {
	const SKDUint32 word = skd_spirv_type(spirv, &SKD_TYPE_U32, SKD_SPV_NO_LAYOUT);
	const SKDUint32 one = skd_spirv_constant_u32(spirv, 1);
	const SKDUint32 parts[2] = { word, one };
	const SKDUint32 array = skd_spirv_intern_type(spirv, SKD_SPV_OP_TYPE_ARRAY, parts, 2);
	const SKDUint32 id = skd_spirv_variable(spirv, space, array, 0);
	skd_vec_push(spirv->base.ctx, spirv->interfaces, id);
	return id;
}

static SKDUint32 skd_spirv_first(SKDSPIRV* spirv, SKDUint32 space, SKDUint32 variable) {
	const SKDUint32 word = skd_spirv_type(spirv, &SKD_TYPE_U32, SKD_SPV_NO_LAYOUT);
	const SKDUint32 pointer = skd_spirv_pointer(spirv, space, word);
	const SKDUint32 zero = skd_spirv_constant_u32(spirv, 0);
	return skd_spirv_op2(spirv, SKD_SPV_OP_ACCESS_CHAIN, pointer, variable, zero);
}

static SKDUint32 skd_spirv_helper(SKDSPIRV* spirv, SKDUint32 type) {
	if (spirv->version < 160 && spirv->demotes) {
		skd_spirv_require(spirv, SKD_GEN_EXT_DEMOTE);
		return skd_spirv_op(spirv, SKD_SPV_OP_IS_HELPER_INVOCATION, type, SKD_NULLPTR, 0);
	} else if (!spirv->helper) {
		spirv->helper = skd_spirv_interface_variable(spirv, SKD_SPV_INPUT, &SKD_TYPE_B32);
		skd_spirv_decorate(spirv, spirv->helper, SKD_SPV_BUILT_IN, SKD_SPV_HELPER_INVOCATION, 1);
	}
	if (spirv->version >= 160 && spirv->demotes) {
		skd_spirv_decorate(spirv, spirv->helper, SKD_SPV_VOLATILE, 0, 0);
	}
	return skd_spirv_op1(spirv, SKD_SPV_OP_LOAD, type, spirv->helper);
}

static SKDUint32 skd_spirv_context(SKDSPIRV* spirv, const SKDType* type, SKDIRContext context) {
	const SKDScalarKind kind = skd_spirv_scalar_of(type).kind;
	const SKDBool flat = spirv->base.entry->stage == SKD_IR_STAGE_FRAGMENT
	                  && (kind == SKD_SCALAR_KIND_SINT || kind == SKD_SCALAR_KIND_UINT);
	const SKDUint32 number = SKD_SPIRV_CONTEXTS[context].numbers[spirv->environment->vulkan];
	const SKDBool simdgroup = context >= SKD_IR_CONTEXT_LANEID;
	const SKDBool newer = context == SKD_IR_CONTEXT_SIMDGROUPID
	                   || context == SKD_IR_CONTEXT_SIMDGROUPCOUNT;
	if (spirv->inputs[context] != 0) {
		return spirv->inputs[context];
	}
	// Simdgroup builtins are core from SPIR-V 1.3. Older versions have the lane and the size from
	// SPV_KHR_shader_ballot and no ID or count.
	if (simdgroup && spirv->version >= 130) {
		skd_spirv_require(spirv, SKD_GEN_EXT_SUBGROUP);
		skd_spirv_require(spirv, SKD_SPIRV_CONTEXTS[context].extension);
	} else if (newer) {
		return skd_spirv_fail(spirv, "simdgroup_id and simdgroup_count need SPIR-V 1.3");
	} else if (simdgroup) {
		skd_spirv_require(spirv, SKD_GEN_EXT_BALLOT);
	} else {
		skd_spirv_require(spirv, SKD_SPIRV_CONTEXTS[context].extension);
	}
	const SKDUint32 id = context == SKD_IR_CONTEXT_SAMPLEMASK
		? skd_spirv_words(spirv, SKD_SPV_INPUT)
		: skd_spirv_interface_variable(spirv, SKD_SPV_INPUT, type);
	skd_spirv_decorate(spirv, id, SKD_SPV_BUILT_IN, number, 1);
	if (flat) {
		skd_spirv_decorate(spirv, id, SKD_SPV_FLAT, 0, 0);
	}
	spirv->inputs[context] = id;
	return id;
}

static void skd_spirv_decorate_builtin(SKDSPIRV* spirv, SKDUint32 id, SKDUint32 builtin) {
	const SKDUint32 number = SKD_SPIRV_BUILTINS[builtin].numbers[spirv->environment->vulkan];
	skd_spirv_require(spirv, SKD_SPIRV_BUILTINS[builtin].extension);
	skd_spirv_decorate(spirv, id, SKD_SPV_BUILT_IN, number, 1);
}

static SKDUint32 skd_spirv_interface(SKDSPIRV* spirv, SKDUint32 space, const SKDType* type,
                                     SKDIRBinding binding)
{
	if (binding.kind == SKD_IR_BIND_BUILTIN && binding.number == SKD_IR_BUILTIN_SAMPLEMASK) {
		const SKDUint32 id = skd_spirv_words(spirv, space);
		skd_spirv_decorate_builtin(spirv, id, binding.number);
		return skd_spirv_first(spirv, space, id);
	}
	const SKDUint32 id = skd_spirv_interface_variable(spirv, space, type);
	if (skd_ir_bind_invariant(binding)) {
		skd_spirv_decorate(spirv, id, SKD_SPV_INVARIANT, 0, 0);
	}
	if (binding.kind == SKD_IR_BIND_BUILTIN) {
		skd_spirv_decorate_builtin(spirv, id, binding.number);
		return id;
	}
	skd_spirv_decorate(spirv, id, SKD_SPV_LOCATION, binding.number, 1);
	if (binding.kind == SKD_IR_BIND_LOCATION) {
		skd_spirv_decorate_interpolation(spirv, id, SKD_SPIRV_INTERPOLATIONS[binding.interpolate]);
		skd_spirv_decorate_interpolation(spirv, id, SKD_SPIRV_SAMPLINGS[binding.sampling]);
	}
	if (skd_ir_bind_index(binding) != 0) {
		skd_spirv_decorate(spirv, id, SKD_SPV_INDEX, skd_ir_bind_index(binding), 1);
	}
	return id;
}

static SKDBool skd_spirv_in_block(SKDIRBinding binding) {
	return binding.kind == SKD_IR_BIND_BUILTIN && SKD_SPIRV_BUILTINS[binding.number].block;
}

static void skd_spirv_vertex_block(SKDSPIRV* spirv, const SKDType* result) {
	const SKDIRBindings outputs = spirv->base.entry->outputs;
	SKDUint32 members[SKD_IR_BUILTIN_COUNT + 1];
	SKDArray(SKDLength, SKD_IR_BUILTIN_COUNT) fields;
	skd_array_init(fields);
	for skd_slice_enumerate(i, outputs) {
		const SKDIRBinding binding = skd_slice_load(outputs, i);
		if (!skd_spirv_in_block(binding)) {
			continue;
		}
		const SKDLength at = skd_array_length(fields);
		if (at == 0) {
			members[0] = skd_spirv_id(spirv);
		}
		const SKDUint32 number = SKD_SPIRV_BUILTINS[binding.number].numbers[spirv->environment->vulkan];
		skd_spirv_require(spirv, SKD_SPIRV_BUILTINS[binding.number].extension);
		skd_spirv_member_decorate(spirv, members[0], at, SKD_SPV_BUILT_IN, number, 1);
		if (skd_ir_bind_invariant(binding)) {
			skd_spirv_member_decorate(spirv, members[0], at, SKD_SPV_INVARIANT, 0, 0);
		}
		members[at + 1] = skd_spirv_type(spirv, skd_type_member(result, i), SKD_SPV_NO_LAYOUT);
		skd_array_push(fields, i);
	}
	const SKDLength count = skd_array_length(fields);
	if (count == 0) {
		return;
	}
	skd_spirv_emit(spirv, SKD_SPIRV_GLOBALS, SKD_SPV_OP_TYPE_STRUCT, members, count + 1);
	skd_spirv_decorate(spirv, members[0], SKD_SPV_BLOCK, 0, 0);
	const SKDUint32 block = skd_spirv_variable(spirv, SKD_SPV_OUTPUT, members[0], 0);
	skd_vec_push(spirv->base.ctx, spirv->interfaces, block);
	for (SKDLength k = 0; k < count; k++) {
		const SKDUint32 pointer = skd_spirv_pointer(spirv, SKD_SPV_OUTPUT, members[k + 1]);
		const SKDUint32 member = skd_spirv_constant_u32(spirv, k);
		const SKDLength field = skd_array_load(fields, k);
		spirv->outputs[field] = skd_spirv_op2(spirv, SKD_SPV_OP_ACCESS_CHAIN, pointer, block, member);
	}
}

// Make the variable of a bound global with its binding, and its descriptor set as well for Vulkan.
static void skd_spirv_bind(SKDSPIRV* spirv, SKDUint32 index, SKDUint32 space, SKDUint32 type) {
	const SKDIRBinding binding = skd_slice_load(spirv->base.module->globals, index)->binding;
	const SKDBool vulkan = spirv->environment->vulkan;
	const SKDUint64 slot = vulkan
		? skd_ir_bind_slot(spirv->counts, binding)
		: skd_ir_bind_register(spirv->counts, binding);
	const SKDUint32 set = skd_ir_bind_row((SKDIRBind)binding.kind)->set;
	const SKDUint32 variable = skd_spirv_variable(spirv, space, type, 0);
	if (slot > 0xffffffffu) {
		skd_spirv_fail(spirv, "binding {} of descriptor set {} is past the last binding", slot,
			(SKDUint64)set);
	}
	if (vulkan) {
		skd_spirv_decorate(spirv, variable, SKD_SPV_DESCRIPTOR_SET, set, 1);
	}
	skd_spirv_decorate(spirv, variable, SKD_SPV_BINDING, (SKDUint32)slot, 1);
	skd_vec_push(spirv->base.ctx, spirv->globals, variable);
	skd_table_insert(spirv->base.ctx, &spirv->global_of, variable, index);
	spirv->variable_of[index] = variable;
}

// Make a buffer as a block with one member, data, laid out by std430 for storage and std140 for
// constant buffers. Storage buffers in Vulkan are in the StorageBuffer class from SPIR-V 1.3.
// Before that, and in OpenGL, they are Uniform blocks decorated BufferBlock. Storage buffers with
// 8-bit integers use the StorageBuffer class in every version since SPV_KHR_8bit_storage is only
// defined for it. Below 1.3 the class comes from SPV_KHR_storage_buffer_storage_class.
static void skd_spirv_check_layout(SKDSPIRV* spirv, SKDIRBind bind, const SKDType* type) {
	const SKDGenOptions* const options = spirv->base.options;
	const SKDLayoutRule rule = skd_gen_buffer_layout(type);
	const SKDBool constant = bind == SKD_IR_BIND_CONSTANT;
	const SKDString kind = skd_ir_bind_row(bind)->name;
	const SKDBool scalar = spirv->environment->scalar || options->vk_scalar_block_layout;
	const SKDBool standard = scalar || options->vk_uniform_buffer_standard_layout;
	if (!spirv->environment->vulkan) {
		skd_gen_check_gl_buffer(&spirv->base, bind, type);
	} else if (rule == SKD_LAYOUT_SCALAR && !scalar) {
		skd_spirv_fail(spirv, "Vulkan has no scalar {} buffer for '{}' without scalarBlockLayout",
			kind, type);
	} else if (constant && rule == SKD_LAYOUT_STD430 && !standard) {
		skd_spirv_fail(spirv,
			"Vulkan has no std430 constant buffer for '{}' without uniformBufferStandardLayout", type);
	}
}

static void skd_spirv_buffer(SKDSPIRV* spirv, SKDUint32 index, SKDIRValue value) {
	const SKDIRGlobal* const global = skd_slice_load(spirv->base.module->globals, index);
	skd_spirv_check_layout(spirv, (SKDIRBind)global->binding.kind, global->symbol.type);
	const SKDBool storage = global->binding.kind == SKD_IR_BIND_STORAGE;
	const SKDSPIRVLayout layout = SKD_SPV_EXPLICIT;
	const SKDType* const target = global->symbol.type;
	const SKDUint32 data = skd_spirv_type(spirv, target, layout);
	const SKDBool int8 = storage && skd_spirv_has_int8(spirv, target, layout);
	const SKDBool modern = (spirv->environment->vulkan && spirv->version >= 130) || int8;
	const SKDUint32 space = storage && modern ? SKD_SPV_STORAGE_BUFFER : SKD_SPV_UNIFORM;
	const SKDBool chain = spirv->values[value].chain;
	const SKDSPIRVIndex member = { 1, 0, 0, 0 };
	if (!spirv->variable_of[index]) {
		const SKDUint32 block = skd_spirv_id(spirv);
		const SKDUint32 decoration = storage && !modern ? SKD_SPV_BUFFER_BLOCK : SKD_SPV_BLOCK;
		if (int8) {
			skd_spirv_require(spirv, SKD_GEN_EXT_STORAGE_CLASS);
		}
		skd_spirv_emit2(spirv, SKD_SPIRV_GLOBALS, SKD_SPV_OP_TYPE_STRUCT, block, data);
		skd_spirv_decorate(spirv, block, decoration, 0, 0);
		skd_spirv_member_decorate(spirv, block, 0, SKD_SPV_OFFSET, 0, 1);
		skd_spirv_decorate_matrix(spirv, block, 0, target);
		const SKDUint32 kind = storage ? SKD_SPV_STORAGE_BUFFER : SKD_SPV_UNIFORM;
		skd_spirv_require_bit_storage(spirv, target, kind, layout);
		skd_spirv_bind(spirv, index, space, block);
		spirv->blocks[index] = block;
	}
	skd_spirv_record_base(spirv, value, spirv->variable_of[index], space, layout)->count = 1;
	skd_vec_push(spirv->base.ctx, spirv->indexes, member);
	if (chain) {
		skd_spirv_chain(spirv, value);
	}
}

static void skd_spirv_immediate(SKDSPIRV* spirv, SKDUint32 index, SKDIRValue value) {
	SKDContext* const ctx = spirv->base.ctx;
	const SKDIRGlobal* const global = skd_slice_load(spirv->base.module->globals, index);
	const SKDBool vulkan = spirv->environment->vulkan;
	const SKDUint32 space = vulkan ? SKD_SPV_PUSH_CONSTANT : SKD_SPV_UNIFORM;
	const SKDSPIRVLayout layout = SKD_SPV_EXPLICIT;
	const SKDLength count = skd_vec_length(spirv->immediates);
	const SKDBool chain = spirv->values[value].chain;
	if (!spirv->immediate_block) {
		SKDVec(SKDUint32) words = skd_acquire_scratch_vec(ctx, SKDUint32, count + 1);
		const SKDUint32 block = skd_spirv_id(spirv);
		skd_vec_push(ctx, words, block);
		for skd_vec_each(const SKDIRImmediate, member, spirv->immediates) {
			skd_vec_push(ctx, words, skd_spirv_type(spirv, member->type, layout));
		}
		skd_spirv_emit(spirv, SKD_SPIRV_GLOBALS, SKD_SPV_OP_TYPE_STRUCT, words, count + 1);
		skd_release_scratch_vec(ctx, words);
		skd_spirv_decorate(spirv, block, SKD_SPV_BLOCK, 0, 0);
		for skd_vec_enumerate(i, spirv->immediates) {
			const SKDIRImmediate member = spirv->immediates[i];
			const SKDUint32 offset = (SKDUint32)member.offset;
			skd_spirv_check_layout(spirv, SKD_IR_BIND_IMMEDIATE, member.type);
			skd_spirv_member_decorate(spirv, block, (SKDUint32)i, SKD_SPV_OFFSET, offset, 1);
			skd_spirv_decorate_matrix(spirv, block, (SKDUint32)i, member.type);
			skd_spirv_require_bit_storage(spirv, member.type, space, layout);
		}
		spirv->immediate_block = skd_spirv_variable(spirv, space, block, 0);
		if (!vulkan) {
			skd_spirv_decorate(spirv, spirv->immediate_block, SKD_SPV_BINDING, 0, 1);
		}
		skd_vec_push(ctx, spirv->globals, spirv->immediate_block);
	}
	const SKDLength at = skd_ir_immediate_member(spirv->immediates, global->binding.number);
	const SKDSPIRVIndex member = { 1, (SKDUint32)at, 0, 0 };
	skd_spirv_record_base(spirv, value, spirv->immediate_block, space, layout)->count = 1;
	skd_vec_push(ctx, spirv->indexes, member);
	if (chain) {
		skd_spirv_chain(spirv, value);
	}
}

// Images and samplers are bound like buffers but as UniformConstant variables.
static void skd_spirv_bound(SKDSPIRV* spirv, SKDUint32 index, SKDIRValue value) {
	const SKDUint8 compared = (spirv->samples[index] & SKD_IR_SAMPLE_COMPARED) != 0;
	const SKDIRGlobal* const global = skd_slice_load(spirv->base.module->globals, index);
	const SKDIRBinding binding = global->binding;
	const SKDBool vulkan = spirv->environment->vulkan;
	if (binding.kind == SKD_IR_BIND_HEAP && vulkan) {
		const SKDUint32 word = skd_spirv_int(spirv, 32, false);
		if (!spirv->variable_of[index]) {
			const SKDUint32 block = skd_spirv_id(spirv);
			skd_spirv_emit2(spirv, SKD_SPIRV_GLOBALS, SKD_SPV_OP_TYPE_STRUCT, block, word);
			skd_spirv_decorate(spirv, block, SKD_SPV_BLOCK, 0, 0);
			skd_spirv_member_decorate(spirv, block, 0, SKD_SPV_OFFSET, 0, 1);
			skd_spirv_bind(spirv, index, SKD_SPV_UNIFORM, block);
		}
		const SKDUint32 pointer = skd_spirv_pointer(spirv, SKD_SPV_UNIFORM, word);
		const SKDUint32 variable = spirv->variable_of[index];
		const SKDUint32 zero = skd_spirv_constant_u32(spirv, 0);
		const SKDUint32 member = skd_spirv_op2(spirv, SKD_SPV_OP_ACCESS_CHAIN, pointer, variable, zero);
		spirv->values[value].id = skd_spirv_op1(spirv, SKD_SPV_OP_LOAD, word, member);
		spirv->values[value].heap = 1;
		return;
	} else if (binding.kind == SKD_IR_BIND_HEAP) {
		skd_spirv_fail(spirv, "OpenGL has no heap for '{}'", global->symbol.type);
	} else if (binding.kind == SKD_IR_BIND_IMMEDIATE) {
		skd_spirv_immediate(spirv, index, value);
		return;
	} else if (skd_ir_bind_is_buffer((SKDIRBind)binding.kind)) {
		skd_spirv_buffer(spirv, index, value);
		return;
	} else if (binding.kind == SKD_IR_BIND_SAMPLER && !vulkan) {
		skd_spirv_fail(spirv, "OpenGL has no separate samplers and binds '[sampled; N]T' instead");
	} else if (!spirv->variable_of[index]) {
		SKDTypeImage alias;
		const SKDType* type = global->symbol.type;
		if (binding.kind == SKD_IR_BIND_TEXTURE && !vulkan) {
			alias = *skd_type_as_image(type);
			alias.image_kind = SKD_IMAGE_SAMPLED;
			type = &alias.base;
		}
		const SKDIRFormat format = (SKDIRFormat)spirv->formats[index];
		skd_gen_check_format(&spirv->base, format, SKD_IR_FORMAT_SPIRV, SKD_STRING("SPIR-V"), false,
			SKD_STATUS_INVALID);
		const SKDUint32 opaque = skd_spirv_opaque(spirv, type, format, compared);
		skd_spirv_bind(spirv, index, SKD_SPV_UNIFORM_CONSTANT, opaque);
	}
	const SKDUint32 variable = spirv->variable_of[index];
	SKDSPIRVValue* const record =
		skd_spirv_record_base(spirv, value, variable, SKD_SPV_UNIFORM_CONSTANT, SKD_SPV_NO_LAYOUT);
	record->format = spirv->formats[index];
	record->depth = compared;
}

// Decorate images and storage buffers once every function is written, images NonReadable when not
// read and both NonWritable when not written. Without a format, each kind of access to an image
// needs a capability.
static void skd_spirv_decorate_access(SKDSPIRV* spirv) {
	static const SKDUint32 DECORATIONS[2] = { SKD_SPV_NON_READABLE, SKD_SPV_NON_WRITABLE };
	static const SKDUint32 CAPABILITIES[2] = {
		SKD_SPV_READ_WITHOUT_FORMAT, SKD_SPV_WRITE_WITHOUT_FORMAT
	};
	const SKDIRModule* const module = spirv->base.module;
	for skd_slice_enumerate(i, module->globals) {
		const SKDIRGlobal* const global = skd_slice_load(module->globals, i);
		const SKDUint8 access = spirv->access[i];
		const SKDUint8 kind = global->binding.kind;
		if (spirv->blocks[i] && kind == SKD_IR_BIND_STORAGE && !(access & 2)) {
			skd_spirv_member_decorate(spirv, spirv->blocks[i], 0, SKD_SPV_NON_WRITABLE, 0, 0);
		}
		if (!spirv->variable_of[i] || kind != SKD_IR_BIND_IMAGE) {
			continue;
		}
		for (SKDUint32 j = 0; j < 2; j++) {
			if (!(access >> j & 1)) {
				skd_spirv_decorate(spirv, spirv->variable_of[i], DECORATIONS[j], 0, 0);
			} else if (spirv->formats[i] == 0) {
				skd_spirv_declare_capability(spirv, CAPABILITIES[j]);
			}
		}
	}
}

// Write the entry point with no parameters or result, as SPIR-V requires. Inputs are loaded from
// variables at the start and outputs are stored at each return.
static void skd_spirv_entry(SKDSPIRV* spirv) {
	const SKDIRFunction* const entry = spirv->base.entry;
	const SKDTypes params = skd_type_params(entry->symbol.type);
	const SKDType* const result = skd_type_underlying(skd_type_result(entry->symbol.type));
	const SKDIRValues args = entry->args;
	const SKDUint32 id = skd_spirv_id(spirv);
	const SKDUint32 type = skd_spirv_intern_type(spirv, SKD_SPV_OP_TYPE_VOID, SKD_NULLPTR, 0);
	const SKDUint32 signature = skd_spirv_intern_type(spirv, SKD_SPV_OP_TYPE_FUNCTION, &type, 1);
	const SKDUint32 words[4] = { type, id, 0, signature };
	skd_spirv_begin(spirv, entry);
	if (skd_slice_length(entry->outputs) > SKD_SPIRV_OUTPUT_LIMIT) {
		skd_spirv_fail(spirv, "'{}' has too many outputs ({}). SPIR-V only allows a maximum of {}",
			entry->symbol.name, (SKDUint64)skd_slice_length(entry->outputs),
			(SKDUint64)SKD_SPIRV_OUTPUT_LIMIT);
	}
	skd_spirv_emit(spirv, SKD_SPIRV_HEAD, SKD_SPV_OP_FUNCTION, words, 4);
	skd_spirv_name(spirv, id, entry->symbol.name);
	skd_spirv_open(spirv);
	for skd_slice_enumerate(i, params) {
		const SKDType* const param = skd_slice_load(params, i);
		const SKDIRBinding binding = skd_slice_load(entry->inputs, i);
		const SKDUint32 input = skd_spirv_interface(spirv, SKD_SPV_INPUT, param, binding);
		const SKDUint32 pointee = skd_spirv_type(spirv, param, SKD_SPV_NO_LAYOUT);
		const SKDIRValue arg = skd_slice_load(args, i);
		spirv->values[arg].id = skd_spirv_op1(spirv, SKD_SPV_OP_LOAD, pointee, input);
	}
	skd_spirv_vertex_block(spirv, result);
	for skd_slice_enumerate(i, entry->outputs) {
		const SKDType* const field = skd_type_member(result, i);
		const SKDIRBinding binding = skd_slice_load(entry->outputs, i);
		if (!skd_spirv_in_block(binding)) {
			spirv->outputs[i] = skd_spirv_interface(spirv, SKD_SPV_OUTPUT, field, binding);
		}
	}
	// The interface of the entry point is not written until every variable has been made.
	spirv->main = id;
	if (entry->stage == SKD_IR_STAGE_FRAGMENT) {
		const SKDUint32 origin = spirv->environment->vulkan ? 7 : 8;
		skd_spirv_emit2(spirv, SKD_SPIRV_MODES, SKD_SPV_OP_EXECUTION_MODE, id, origin);
		if (entry->modes & SKD_IR_MODE_EARLY_DEPTH) {
			skd_spirv_emit2(spirv, SKD_SPIRV_MODES, SKD_SPV_OP_EXECUTION_MODE, id, 9);
		}
		for skd_slice_each(const SKDIRBinding, elem, entry->outputs) {
			if (elem->kind == SKD_IR_BIND_BUILTIN && elem->number == SKD_IR_BUILTIN_DEPTH) {
				skd_spirv_emit2(spirv, SKD_SPIRV_MODES, SKD_SPV_OP_EXECUTION_MODE, id, 12);
			}
		}
		const SKDIRDepth depth = skd_ir_depth(entry);
		if (depth != SKD_IR_DEPTH_ANY) {
			const SKDUint32 mode = SKD_SPIRV_DEPTHS[depth];
			skd_spirv_emit2(spirv, SKD_SPIRV_MODES, SKD_SPV_OP_EXECUTION_MODE, id, mode);
		}
	} else if (entry->stage == SKD_IR_STAGE_COMPUTE) {
		const SKDUint32 mode[5] = {
			id, 17, entry->workgroup[0], entry->workgroup[1], entry->workgroup[2]
		};
		skd_spirv_emit(spirv, SKD_SPIRV_MODES, SKD_SPV_OP_EXECUTION_MODE, mode, 5);
	}
	skd_spirv_finish(spirv);
}

static void skd_spirv_scan(void* udata, SKDIRInst* inst) {
	SKDSPIRV* const spirv = (SKDSPIRV*)udata;
	const SKDIRFunction* const fn = spirv->base.function;
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDBool simdgroup = opcode == SKD_IR_INPUT
	                       && skd_ir_index(inst, 0) >= SKD_IR_CONTEXT_LANEID;
	spirv->demotes |= opcode == SKD_IR_DEMOTE;
	if (simdgroup || skd_spirv_is_subgroup(opcode)) {
		spirv->subgroups = true;
	} else if (opcode == SKD_IR_TEXEL) {
		const SKDIRValue source = skd_ir_index(inst, 0);
		const SKDIRInst* const image = skd_ir_value_def(fn, source);
		if (image && skd_ir_opcode(image) == SKD_IR_GLOBAL) {
			const SKDUint32 global = skd_ir_index(image, 0);
			const SKDIRFormat format = (SKDIRFormat)spirv->formats[global];
			skd_gen_check_format(&spirv->base, format, SKD_IR_FORMAT_SPIRV, SKD_STRING("SPIR-V"), true,
				SKD_STATUS_INVALID);
			if (format == SKD_IR_FORMAT_NONE) {
				const SKDType* const type = skd_ir_value_type(fn, source);
				spirv->formats[global] = (SKDUint8)skd_ir_format_atomic(skd_type_texel(type).kind);
			}
		}
	}
}

// Set the default and newest SPIR-V versions from the environment. For OpenGL the default is raised
// to 1.3 when a simdgroup builtin is used since those require KHR_shader_subgroup and SPIR-V 1.3.
static void skd_spirv_resolve_environment(SKDSPIRV* spirv) {
	const SKDGenOptions* const options = spirv->base.options;
	spirv->environment = skd_spirv_find_environment(options);
	if (!spirv->environment) {
		skd_spirv_fail(spirv, "there is no SPIR-V environment by that name");
	}
#define SKD_SPIRV_CHECK_OPTION(name, vk) \
	if (options->name && vk != spirv->environment->vulkan) { \
		skd_spirv_fail(spirv, "'{}' is not an option for this environment", SKD_STRING(#name)); \
	}
#define SKD(name, vk, ...) SKD_SPIRV_CHECK_OPTION(name, vk)
#include "tab/gen_option.inl"
#define SKD(name, vk, ...) SKD_SPIRV_CHECK_OPTION(name, vk)
#include "tab/gen_quirk.inl"
#undef SKD_SPIRV_CHECK_OPTION
	const SKDUint32 version = options->version;
	spirv->version = version != 0 ? version : spirv->environment->version;
	spirv->counts = skd_ir_bind_counts(spirv->base.module);
	if (spirv->environment->vulkan) {
		spirv->counts.immediates = 0;
	}
	skd_ir_immediates(spirv->base.module, spirv->base.ctx, &spirv->immediates);
	skd_gen_walk(&spirv->base, spirv->samples, SKD_NULLPTR, skd_spirv_scan, spirv);
	if (!spirv->environment->vulkan) {
		skd_gen_check_gl_texels(&spirv->base, spirv->samples, SKD_STATUS_INVALID);
	}
	if (spirv->subgroups && !spirv->environment->vulkan && version == 0) {
		spirv->version = 130;
	}
	const SKDBool float_controls2 = spirv->environment->float_controls2
	                             || options->vk_shader_float_controls2;
	spirv->float_controls2 = spirv->environment->vulkan && spirv->version >= 120 && float_controls2;
	const SKDUint32 fast = spirv->float_controls2 ? skd_gen_math(options, 0) : SKD_IR_FAST_TRANSFORMS;
	spirv->fast_math_default = skd_spirv_fast_math(spirv, fast);
	spirv->fast_math = spirv->fast_math_default;
	const SKDBool supported = spirv->version >= 100
	                       && spirv->version <= spirv->environment->max_version
	                       && spirv->version % 10 == 0;
	if (!supported) {
		skd_spirv_fail(spirv, "that environment does not support this SPIR-V version");
	}
	const SKDBool fragment = spirv->base.entry->stage == SKD_IR_STAGE_FRAGMENT;
	spirv->io_first = spirv->bound + (fragment ? SKD_SPIRV_INTERFACES : 0);
	spirv->bound += 2 * SKD_SPIRV_INTERFACES;
}

static void skd_spirv_declare_float_controls(SKDSPIRV* spirv) {
	const SKDBool preserve = spirv->preserve && spirv->base.options->vk_signed_zero_inf_nan_preserve;
	for (SKDUint32 bits = 16; bits <= 64; bits *= 2) {
		if (!(spirv->float_widths & bits)) {
			continue;
		} else if (spirv->float_controls2) {
			const SKDScalarType real = skd_type_scalar_make(SKD_SCALAR_KIND_FLOAT, bits);
			const SKDUint32 type = skd_spirv_scalar(spirv, real, SKD_SPV_NO_LAYOUT);
			const SKDUint32 flags = skd_spirv_constant_u32(spirv, spirv->fast_math_default);
			const SKDUint32 words[4] = { spirv->main, SKD_SPV_FP_FAST_MATH_DEFAULT, type, flags };
			skd_spirv_require(spirv, SKD_GEN_EXT_CONTROLS2);
			skd_spirv_emit(spirv, SKD_SPIRV_MODES, SKD_SPV_OP_EXECUTION_MODE_ID, words, 4);
		} else if (preserve) {
			const SKDUint32 words[3] = { spirv->main, SKD_SPV_SIGNED_ZERO_INF_NAN_PRESERVE, bits };
			skd_spirv_require(spirv, SKD_GEN_EXT_PRESERVE);
			skd_spirv_emit(spirv, SKD_SPIRV_MODES, SKD_SPV_OP_EXECUTION_MODE, words, 3);
		}
	}
}

static void skd_spirv_write(SKDSPIRV* spirv, SKDStream* stream) {
	const SKDIRFunction* const entry = spirv->base.entry;
	const SKDUint32 head[2] = { SKD_SPIRV_STAGES[entry->stage], spirv->main };
	const SKDUint32 model[2] = { 0, 1 };
	const SKDUint32 bits = 64;
	skd_spirv_emit(spirv, SKD_SPIRV_MODEL, SKD_SPV_OP_MEMORY_MODEL, model, 2);
	if (spirv->bindless) {
		skd_spirv_emit(spirv, SKD_SPIRV_MODEL, SKD_SPV_OP_ADDRESSING_MODE, &bits, 1);
	}
	// List the inputs and outputs of the entry point, and from SPIR-V 1.4 every global variable it
	// uses.
	const SKDLength n_interface = skd_vec_length(spirv->interfaces);
	const SKDLength n_globals = spirv->version >= 140 ? skd_vec_length(spirv->globals) : 0;
	const SKDLength n = n_interface + n_globals;
	skd_vec_resize(spirv->base.ctx, spirv->interfaces, n);
	skd_memory_copy(spirv->interfaces + n_interface, spirv->globals, sizeof(SKDUint32) * n_globals);
	const SKDString name = entry->symbol.name;
	const SKDUint32* const tail = spirv->interfaces;
	skd_spirv_emit_string(spirv, SKD_SPIRV_ENTRIES, SKD_SPV_OP_ENTRY_POINT, head, 2, name, tail, n);
	const SKDUint32 header[5] = {
		0x07230203u, (spirv->version / 100) << 16 | (spirv->version / 10 % 10) << 8, 0, spirv->bound, 0
	};
	skd_stream_write(stream, header, sizeof header);
	for (SKDLength i = 0; i < SKD_SPIRV_HEAD; i++) {
		const SKDVec(SKDUint32) words = spirv->sections[i];
		skd_stream_write(stream, words, sizeof(SKDUint32) * skd_vec_length(words));
	}
}

#define SKD_SPIRV_SCRATCH(o, V, H, M, S) \
	H(o, key_ids) H(o, global_of) S(o, nulls, 32) M(o, structs, 64) V(o, key_words, SKDUint32, 1024) \
	V(o, keys, SKDSPIRVKey, 256) V(o, values, SKDSPIRVValue, 256) V(o, indexes, SKDSPIRVIndex, 64) \
	V(o, functions, SKDUint32, 16) V(o, callees, SKDUint32, 16) V(o, interfaces, SKDUint32, 16) \
	V(o, globals, SKDUint32, 16) V(o, selections, SKDSPIRVSelection, 16) \
	V(o, loops, SKDSPIRVLoop, 8) V(o, labels, SKDUint32, 32) V(o, variable_of, SKDUint32, 16) \
	V(o, blocks, SKDUint32, 16) V(o, access, SKDUint8, 16) V(o, samples, SKDUint8, 16) \
	V(o, formats, SKDUint8, 16) V(o, immediates, SKDIRImmediate, 8) V(o, constants, SKDBool, 256)

static void skd_spirv_init(SKDSPIRV* spirv) {
	SKDGenerator* const base = &spirv->base;
	SKDContext* const ctx = base->ctx;
	const SKDLength n_globals = skd_slice_length(base->module->globals);
	spirv->bound = 1;
	for (SKDLength i = 0; i < SKD_SPIRV_SECTION_COUNT; i++) {
		spirv->sections[i] = skd_acquire_scratch_vec(ctx, SKDUint32, 256);
	}
	skd_spirv_declare_capability(spirv, SKD_SPV_SHADER);
	skd_acquire_scratch_members(SKD_SPIRV_SCRATCH, spirv)
	spirv->nonuniform = skd_acquire_scratch_bitset(ctx, 0);
	skd_vec_resize(ctx, spirv->variable_of, n_globals);
	skd_vec_resize(ctx, spirv->blocks, n_globals);
	skd_vec_resize(ctx, spirv->access, n_globals);
	skd_vec_resize(ctx, spirv->samples, n_globals);
	skd_vec_resize(ctx, spirv->formats, n_globals);
	for skd_slice_enumerate(i, base->module->globals) {
		const SKDIRGlobal* const global = skd_slice_load(base->module->globals, i);
		if (global->storage == SKD_IR_STORAGE_BOUND && global->binding.kind == SKD_IR_BIND_IMAGE) {
			spirv->formats[i] = (SKDUint8)skd_ir_bind_format(global->binding);
		}
	}
	skd_vec_resize(ctx, spirv->functions, skd_slice_length(base->module->functions));
	skd_generator_find_entry(base, SKD_STRING("SPIR-V"), SKD_STATUS_INVALID);
}

static void skd_spirv_fini(SKDSPIRV* spirv) {
	SKDContext* const ctx = spirv->base.ctx;
	skd_release_scratch_bitset(ctx, &spirv->nonuniform);
	skd_release_scratch_members(SKD_SPIRV_SCRATCH, spirv)
	for (SKDLength n = SKD_SPIRV_SECTION_COUNT, i = n - 1; i < n; i--) {
		skd_release_scratch_vec(ctx, spirv->sections[i]);
	}
}

#undef SKD_SPIRV_SCRATCH

static void skd_spirv_execute(SKDStack* stack, void* udata) {
	(void)stack;
	SKDSPIRV* const spirv = (SKDSPIRV*)udata;
	skd_spirv_init(spirv);
	skd_spirv_resolve_environment(spirv);
	skd_spirv_entry(spirv);
	// Writing a function can add the functions it calls to the list.
	for (SKDLength i = 0; i < skd_vec_length(spirv->callees); i++) {
		skd_spirv_function(spirv, spirv->callees[i]);
	}
	skd_spirv_decorate_access(spirv);
	skd_spirv_declare_float_controls(spirv);
	skd_spirv_write(spirv, spirv->base.stream);
	skd_spirv_fini(spirv);
}

SKDStatus skd_gen_spirv(SKDGenerator base) {
	SKDSPIRV spirv;
	return skd_gen_execute(&spirv.base, sizeof spirv, base, skd_spirv_execute);
}
