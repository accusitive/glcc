#include "skd_gen_llvmbc.h"
#include "skd_math.h"
#include "skd_context.h"
#include "skd_stream.h"
#include "skd_table.h"
#include "skd_type.h"
#include "skd_const.h"

typedef struct SKDLLVMBCWriter   SKDLLVMBCWriter;
typedef struct SKDLLVMBCScope    SKDLLVMBCScope;
typedef struct SKDLLVMBCRecord   SKDLLVMBCRecord;
typedef struct SKDLLVMBCOperand  SKDLLVMBCOperand;
typedef struct SKDLLVMBCNode     SKDLLVMBCNode;
typedef struct SKDLLVMBCNamed    SKDLLVMBCNamed;
typedef struct SKDLLVMBCIf       SKDLLVMBCIf;
typedef struct SKDLLVMBCLoop     SKDLLVMBCLoop;
typedef struct SKDLLVMBCRange    SKDLLVMBCRange;
typedef struct SKDLLVMBCBody     SKDLLVMBCBody;
typedef struct SKDLLVMBCHidden   SKDLLVMBCHidden;
typedef struct SKDLLVMBCFunction SKDLLVMBCFunction;
typedef struct SKDLLVMBCVariable SKDLLVMBCVariable;

#define SKD_LLVMBC_DEPTH   4
#define SKD_LLVMBC_SEQ_CST 6
#define SKD_LLVMBC_SYSTEM  1

struct SKDLLVMBCScope {
	SKDOffset size; // of the word for the length of the block
	SKDUint32 width;
};

struct SKDLLVMBCWriter {
	SKDStream*     stream;
	SKDOffset      origin; // of the bitcode in the stream
	SKDUint32      bits;   // of the word being written
	SKDUint32      used;   // bits of the word in use
	SKDUint32      width;
	SKDLLVMBCScope scopes[SKD_LLVMBC_DEPTH];
	SKDUint32      depth;
};

enum SKDLLVMBCBlock {
	SKD_LLVMBC_MODULE           = 8,
	SKD_LLVMBC_ATTRIBUTES       = 9,
	SKD_LLVMBC_ATTRIBUTE_GROUPS = 10,
	SKD_LLVMBC_CONSTANTS        = 11,
	SKD_LLVMBC_FUNCTION         = 12,
	SKD_LLVMBC_IDENTIFICATION   = 13,
	SKD_LLVMBC_VALUE_SYMTAB     = 14,
	SKD_LLVMBC_METADATA         = 15,
	SKD_LLVMBC_TYPES            = 17,
	SKD_LLVMBC_STRTAB           = 23
};

enum SKDLLVMBCTypeCode {
	SKD_LLVMBC_NUMENTRY     = 1,
	SKD_LLVMBC_VOID         = 2,
	SKD_LLVMBC_FLOAT        = 3,
	SKD_LLVMBC_OPAQUE       = 6,
	SKD_LLVMBC_INTEGER      = 7,
	SKD_LLVMBC_POINTER      = 8,
	SKD_LLVMBC_HALF         = 10,
	SKD_LLVMBC_ARRAY        = 11,
	SKD_LLVMBC_VECTOR       = 12,
	SKD_LLVMBC_STRUCT_ANON  = 18,
	SKD_LLVMBC_STRUCT_NAME  = 19,
	SKD_LLVMBC_STRUCT_NAMED = 20,
	SKD_LLVMBC_FUNCTYPE     = 21
};

enum SKDLLVMBCConstantCode {
	SKD_LLVMBC_SETTYPE   = 1,
	SKD_LLVMBC_NULL      = 2,
	SKD_LLVMBC_UNDEF     = 3,
	SKD_LLVMBC_INT       = 4,
	SKD_LLVMBC_FP        = 6,
	SKD_LLVMBC_AGGREGATE = 7,
	SKD_LLVMBC_DATA      = 22
};

enum SKDLLVMBCInstCode {
	SKD_LLVMBC_DECLAREBLOCKS = 1,
	SKD_LLVMBC_BINOP         = 2,
	SKD_LLVMBC_CAST          = 3,
	SKD_LLVMBC_EXTRACTELT    = 6,
	SKD_LLVMBC_INSERTELT     = 7,
	SKD_LLVMBC_SHUFFLE       = 8,
	SKD_LLVMBC_RET           = 10,
	SKD_LLVMBC_BR            = 11,
	SKD_LLVMBC_PHI           = 16,
	SKD_LLVMBC_ALLOCA        = 19,
	SKD_LLVMBC_LOAD          = 20,
	SKD_LLVMBC_EXTRACTVAL    = 26,
	SKD_LLVMBC_INSERTVAL     = 27,
	SKD_LLVMBC_CMP           = 28,
	SKD_LLVMBC_SELECT        = 29,
	SKD_LLVMBC_CALL          = 34,
	SKD_LLVMBC_ATOMICRMW     = 38,
	SKD_LLVMBC_GEP           = 43,
	SKD_LLVMBC_STORE         = 44,
	SKD_LLVMBC_CMPXCHG       = 46,
	SKD_LLVMBC_UNOP          = 56
};

enum SKDLLVMBCMetadataCode {
	SKD_LLVMBC_MD_STRING     = 1,
	SKD_LLVMBC_MD_VALUE      = 2,
	SKD_LLVMBC_MD_NODE       = 3,
	SKD_LLVMBC_MD_NAME       = 4,
	SKD_LLVMBC_MD_NAMED_NODE = 10,
	SKD_LLVMBC_MD_STRINGS    = 35
};

// Operations in the LLVM column of the opcode table, encoded with the bitcode record in the upper
// bits and the operator or predicate in the low 8 bits.
enum SKDLLVMBCOperation {
	SKD_LLVMBC_OP_NONE = 0,
	SKD_LLVMBC_OP_ADD  = SKD_LLVMBC_BINOP << 8 | 0,
	SKD_LLVMBC_OP_FADD = SKD_LLVMBC_BINOP << 8 | 0,
	SKD_LLVMBC_OP_SUB  = SKD_LLVMBC_BINOP << 8 | 1,
	SKD_LLVMBC_OP_FSUB = SKD_LLVMBC_BINOP << 8 | 1,
	SKD_LLVMBC_OP_MUL  = SKD_LLVMBC_BINOP << 8 | 2,
	SKD_LLVMBC_OP_FMUL = SKD_LLVMBC_BINOP << 8 | 2,
	SKD_LLVMBC_OP_UDIV = SKD_LLVMBC_BINOP << 8 | 3,
	SKD_LLVMBC_OP_SDIV = SKD_LLVMBC_BINOP << 8 | 4,
	SKD_LLVMBC_OP_FDIV = SKD_LLVMBC_BINOP << 8 | 4,
	SKD_LLVMBC_OP_UREM = SKD_LLVMBC_BINOP << 8 | 5,
	SKD_LLVMBC_OP_SREM = SKD_LLVMBC_BINOP << 8 | 6,
	SKD_LLVMBC_OP_FREM = SKD_LLVMBC_BINOP << 8 | 6,
	SKD_LLVMBC_OP_SHL  = SKD_LLVMBC_BINOP << 8 | 7,
	SKD_LLVMBC_OP_LSHR = SKD_LLVMBC_BINOP << 8 | 8,
	SKD_LLVMBC_OP_ASHR = SKD_LLVMBC_BINOP << 8 | 9,
	SKD_LLVMBC_OP_AND  = SKD_LLVMBC_BINOP << 8 | 10,
	SKD_LLVMBC_OP_OR   = SKD_LLVMBC_BINOP << 8 | 11,
	SKD_LLVMBC_OP_XOR  = SKD_LLVMBC_BINOP << 8 | 12,
	SKD_LLVMBC_OP_FNEG = SKD_LLVMBC_UNOP << 8 | 0,
	SKD_LLVMBC_OP_OEQ  = SKD_LLVMBC_CMP << 8 | 1,
	SKD_LLVMBC_OP_OGT  = SKD_LLVMBC_CMP << 8 | 2,
	SKD_LLVMBC_OP_OGE  = SKD_LLVMBC_CMP << 8 | 3,
	SKD_LLVMBC_OP_OLT  = SKD_LLVMBC_CMP << 8 | 4,
	SKD_LLVMBC_OP_OLE  = SKD_LLVMBC_CMP << 8 | 5,
	SKD_LLVMBC_OP_UNE  = SKD_LLVMBC_CMP << 8 | 14,
	SKD_LLVMBC_OP_EQ   = SKD_LLVMBC_CMP << 8 | 32,
	SKD_LLVMBC_OP_NE   = SKD_LLVMBC_CMP << 8 | 33,
	SKD_LLVMBC_OP_UGT  = SKD_LLVMBC_CMP << 8 | 34,
	SKD_LLVMBC_OP_UGE  = SKD_LLVMBC_CMP << 8 | 35,
	SKD_LLVMBC_OP_ULT  = SKD_LLVMBC_CMP << 8 | 36,
	SKD_LLVMBC_OP_ULE  = SKD_LLVMBC_CMP << 8 | 37,
	SKD_LLVMBC_OP_SGT  = SKD_LLVMBC_CMP << 8 | 38,
	SKD_LLVMBC_OP_SGE  = SKD_LLVMBC_CMP << 8 | 39,
	SKD_LLVMBC_OP_SLT  = SKD_LLVMBC_CMP << 8 | 40,
	SKD_LLVMBC_OP_SLE  = SKD_LLVMBC_CMP << 8 | 41
};

// Values are referred to by kind and an index among values of that kind. Absolute IDs are known
// only once the whole function is translated and are computed while writing.
enum SKDLLVMBCRefKind {
	SKD_LLVMBC_REF_VARIABLE = 1,
	SKD_LLVMBC_REF_FUNCTION,
	SKD_LLVMBC_REF_MODULE_CONSTANT,
	SKD_LLVMBC_REF_ARGUMENT,
	SKD_LLVMBC_REF_CONSTANT,
	SKD_LLVMBC_REF_LOCAL,
	SKD_LLVMBC_REF_RESULT,
	SKD_LLVMBC_REF_STRING,
	SKD_LLVMBC_REF_NODE,
	SKD_LLVMBC_REF_PARTS
};

enum SKDLLVMBCOperandKind {
	SKD_LLVMBC_LITERAL,
	SKD_LLVMBC_RELATIVE,
	SKD_LLVMBC_TYPED,
	SKD_LLVMBC_ABSOLUTE,
	SKD_LLVMBC_SIGNED, // relative, as a signed VBR, for PHIs of values defined later
	SKD_LLVMBC_BLOCK   // a label, written as the number of its block
};

#define SKD_LLVMBC_REF(kind, index) ((SKDUint64)(kind) << 32 | (SKDUint64)(index))
#define SKD_LLVMBC_KIND(ref) ((SKDUint32)((ref) >> 32))
#define SKD_LLVMBC_INDEX(ref) ((SKDUint32)(ref))

struct SKDLLVMBCRecord {
	SKDUint32 code;
	SKDUint32 type; // of the value made, or 0
	SKDLength first;
	SKDLength count;
};

struct SKDLLVMBCOperand {
	SKDUint64 value;
	SKDUint32 type;
	SKDUint32 kind;
};

struct SKDLLVMBCNode {
	SKDUint64 value; // of a value node
	SKDUint32 type;  // of a value node, or 0 for a node of other metadata
	SKDLength first;
	SKDLength count;
};

struct SKDLLVMBCNamed {
	SKDString name;
	SKDLength first;
	SKDLength count;
};

// If being translated. For each arm that yields, the label of the block it ends in is recorded for
// the PHIs after the if.
struct SKDLLVMBCIf {
	SKDUint32 merge;
	SKDUint32 labels[2];
	SKDUint32 arm;
};

// Loop being translated. Labels of the continue and break edges are recorded in the edges array,
// from the starts in continues and breaks.
struct SKDLLVMBCLoop {
	SKDUint32 header;
	SKDUint32 exit;
	SKDLength continues;
	SKDLength breaks;
};

struct SKDLLVMBCFunction {
	SKDLength name;
	SKDLength length;
	SKDUint32 type;
	SKDUint32 result;
	SKDUint32 attributes;
	SKDUint32 body; // 1 + its index in SKDLLVMBCGen::bodies, or 0 for a declaration
};

struct SKDLLVMBCRange {
	SKDLength first;
	SKDLength count;
};

struct SKDLLVMBCVariable {
	SKDLength name;
	SKDLength length;
	SKDUint32 type;
	SKDUint32 pointer;
	SKDUint64 initializer;
	SKDUint32 space;
	SKDUint32 align;
	SKDBool   constant;
};

// What one function adds to the arrays every function shares. Values are numbered within it.
struct SKDLLVMBCBody {
	SKDLLVMBCRange params;
	SKDLLVMBCRange constants;
	SKDLLVMBCRange locals;
	SKDLLVMBCRange insts;
	SKDLLVMBCRange results;
	SKDLLVMBCRange hidden;
	SKDUint32      blocks;
};

// Kernel argument a function reads, passed in by every call to it on targets without globals for
// them.
struct SKDLLVMBCHidden {
	SKDUint64      key; // context parameter, or SKD_IR_CONTEXT_COUNT + global
	const SKDType* type;
	SKDUint64      value;
};

struct SKDLLVMBCGen {
	SKDGenerator              base;
	const SKDLLVMBCTarget*    target;
	SKDUint64                 n_parts;
	SKDLLVMBCBody             body;        // of the function being translated or written
	SKDVec(SKDLLVMBCBody)     bodies;
	SKDVec(SKDLLVMBCHidden)   hidden;
	SKDVec(SKDUint64)         function_of; // LLVM function of each IR function once translated
	SKDVec(SKDUint32)         order;       // IR functions to translate, callees first
	SKDVec(SKDUint32)         stack;       // of skd_llvmbc_translate
	SKDLLVMBCWriter           writer;
	SKDVec(SKDLLVMBCRecord)   types;
	SKDVec(SKDUint64)         type_words;
	SKDTable                  type_ids;
	SKDTable                  lowered;
	SKDVec(SKDLLVMBCRecord)   constants;
	SKDVec(SKDLLVMBCRecord)   module_constants;
	SKDVec(SKDLLVMBCOperand)  constant_operands;
	SKDTable                  constant_ids;
	SKDTable                  hidden_ids;
	SKDVec(SKDLLVMBCRecord)   locals;      // allocas, written first in the function
	SKDVec(SKDLLVMBCRecord)   insts;
	SKDVec(SKDLLVMBCOperand)  inst_operands;
	SKDVec(SKDLLVMBCOperand)  incoming;    // operands of the PHI being made
	SKDVec(SKDUint32)         labels;      // block number of each label, from 1
	SKDUint32                 label;       // of the block being translated
	SKDVec(SKDLLVMBCIf)       ifs;
	SKDLLVMBCIf               last_if;     // the last if, for the PHIs after it
	SKDVec(SKDLLVMBCLoop)     loops;
	SKDLLVMBCLoop             last_loop;   // the last loop, for the PHIs after it
	SKDUint64                 fast;
	SKDUint32                 math;        // fast-math flags of the IR block being translated
	SKDBitset                 invariant;
	SKDVec(SKDUint32)         edges;
	SKDVec(SKDUint32)         results;
	SKDVec(SKDUint64)         values;
	SKDVec(SKDLLVMBCAddress)  addresses;
	SKDVec(SKDLLVMBCNode)     nodes;
	SKDVec(SKDUint64)         node_operands;
	SKDVec(SKDLLVMBCNamed)    named;
	SKDVec(SKDUint8)          text;
	SKDVec(SKDLength)         strings;     // start of every string in text, then the end of the last
	SKDTable                  string_ids;
	SKDVec(SKDUint64)         scratch;
	SKDVec(SKDUint32)         params;
	SKDVec(SKDLLVMBCRecord)   aggregates;
	SKDVec(SKDUint64)         parts;
	SKDVec(SKDLLVMBCFunction) functions;
	SKDUint8                  attribute_groups[SKD_LLVMBC_ALWAYSINLINE << 1];
	SKDVec(SKDLLVMBCVariable) variables;
	SKDVec(SKDUint64)         variable_of;
	SKDVec(SKDUint8)          names;
	SKDTable                  function_ids;
	SKDUint8                  formatted[128];
	SKDUint32                 ints[5];
	SKDUint32                 int_widths;
	SKDUint32                 float_widths;
	void*                     udata;
};

#define skd_llvmbc_fail(gen, ...) skd_fail((gen)->base.ctx, SKD_STATUS_INVALID, __VA_ARGS__)

typedef struct SKDLLVMBCLookup SKDLLVMBCLookup;

struct SKDLLVMBCLookup {
	const SKDLLVMBCGen*     gen;
	const SKDUint64*        words;
	const SKDLLVMBCOperand* operands;
	SKDString               text;
	SKDLength               count;
	SKDUint32               code;
	SKDUint32               type;
	SKDBool                 module;
};

static void skd_llvmbc_write_bits(SKDLLVMBCWriter* writer, SKDUint64 value, SKDUint32 width) {
	while (width != 0) {
		const SKDUint32 take = SKD_MIN(width, 32 - writer->used);
		writer->bits |= (SKDUint32)(value & ((1ull << take) - 1)) << writer->used;
		writer->used += take;
		value >>= take;
		width -= take;
		if (writer->used == 32) {
			skd_stream_write_u32(writer->stream, writer->bits);
			writer->bits = 0;
			writer->used = 0;
		}
	}
}

static void skd_llvmbc_writer_init(SKDLLVMBCWriter* writer, SKDStream* stream) {
	skd_memory_fill(writer, 0, sizeof *writer);
	writer->stream = stream;
	writer->origin = skd_stream_tell(stream);
	writer->width = 2;
	skd_llvmbc_write_bits(writer, 0xdec04342u, 32);
}

static void skd_llvmbc_write_vbr(SKDLLVMBCWriter* writer, SKDUint64 value, SKDUint32 width) {
	const SKDUint64 high = 1ull << (width - 1);
	for (; value >= high; value >>= width - 1) {
		skd_llvmbc_write_bits(writer, (value & (high - 1)) | high, width);
	}
	skd_llvmbc_write_bits(writer, value, width);
}

static SKDUint32 skd_llvmbc_vbr_width(SKDUint64 value, SKDUint32 width) {
	SKDUint32 bits = width;
	for (; value >> (width - 1) != 0; value >>= width - 1) {
		bits += width;
	}
	return bits;
}

static void skd_llvmbc_align(SKDLLVMBCWriter* writer) {
	if (writer->used != 0) {
		skd_llvmbc_write_bits(writer, 0, 32 - writer->used);
	}
}

static SKDUint64 skd_llvmbc_position(const SKDLLVMBCWriter* writer) {
	return (skd_stream_tell(writer->stream) - writer->origin) * 8 + writer->used;
}

// Patches a 32-bit field at a bit position of the bitcode by reading back the bytes around it and
// writing them again.
static void skd_llvmbc_patch(SKDLLVMBCWriter* writer, SKDUint64 position, SKDUint32 value) {
	const SKDOffset at = writer->origin + position / 8;
	const SKDUint32 shift = (SKDUint32)(position % 8);
	SKDUint8 bytes[5] = { 0, 0, 0, 0, 0 };
	SKDUint64 window = 0;
	skd_stream_read_at(writer->stream, at, bytes, sizeof bytes);
	for (SKDUint32 i = 0; i < 5; i++) {
		window |= (SKDUint64)bytes[i] << (i * 8);
	}
	window = (window & ~(0xffffffffull << shift)) | (SKDUint64)value << shift;
	for (SKDUint32 i = 0; i < 5; i++) {
		bytes[i] = (SKDUint8)(window >> (i * 8));
	}
	skd_stream_write_at(writer->stream, at, bytes, sizeof bytes);
}

static void skd_llvmbc_enter(SKDLLVMBCWriter* writer, SKDUint32 id, SKDUint32 width) {
	SKDLLVMBCScope* const scope = &writer->scopes[writer->depth++];
	skd_llvmbc_write_bits(writer, 1, writer->width);
	skd_llvmbc_write_vbr(writer, id, 8);
	skd_llvmbc_write_vbr(writer, width, 4);
	skd_llvmbc_align(writer);
	scope->size = skd_stream_tell(writer->stream);
	scope->width = writer->width;
	skd_stream_write_u32(writer->stream, 0);
	writer->width = width;
}

static void skd_llvmbc_exit(SKDLLVMBCWriter* writer) {
	const SKDLLVMBCScope scope = writer->scopes[--writer->depth];
	SKDStream* const stream = writer->stream;
	skd_llvmbc_write_bits(writer, 0, writer->width);
	skd_llvmbc_align(writer);
	const SKDOffset end = skd_stream_tell(stream);
	skd_stream_seek(stream, scope.size);
	skd_stream_write_u32(stream, (SKDUint32)((end - scope.size) / 4 - 1));
	skd_stream_seek(stream, end);
	writer->width = scope.width;
}

static void skd_llvmbc_begin_record(SKDLLVMBCWriter* writer, SKDUint32 code, SKDLength count) {
	skd_llvmbc_write_bits(writer, 3, writer->width);
	skd_llvmbc_write_vbr(writer, code, 6);
	skd_llvmbc_write_vbr(writer, count, 6);
}

static void skd_llvmbc_write_record(SKDLLVMBCWriter* writer, SKDUint32 code,
                                    const SKDUint64* operands, SKDLength count)
{
	skd_llvmbc_begin_record(writer, code, count);
	for (SKDLength i = 0; i < count; i++) {
		skd_llvmbc_write_vbr(writer, operands[i], 6);
	}
}

static void skd_llvmbc_write_one(SKDLLVMBCWriter* writer, SKDUint32 code, SKDUint64 operand) {
	skd_llvmbc_write_record(writer, code, &operand, 1);
}

static void skd_llvmbc_write_text(SKDLLVMBCWriter* writer, SKDUint32 code, SKDString text) {
	skd_llvmbc_begin_record(writer, code, skd_string_length(text));
	for skd_slice_each(const SKDUint8, elem, text) {
		skd_llvmbc_write_vbr(writer, *elem, 6);
	}
}

// Records that are patched later or that have a blob require an abbreviation. Each abbreviation is
// defined right before the one record that uses it, as the first of the block with ID 4.
static void skd_llvmbc_define_abbrev(SKDLLVMBCWriter* writer, SKDUint32 code, SKDUint32 vbrs,
                                     SKDUint32 encoding, SKDUint32 width)
{
	skd_llvmbc_write_bits(writer, 2, writer->width);
	skd_llvmbc_write_vbr(writer, 2 + vbrs, 5);
	skd_llvmbc_write_bits(writer, 1, 1);
	skd_llvmbc_write_vbr(writer, code, 8);
	for (SKDUint32 i = 0; i < vbrs; i++) {
		skd_llvmbc_write_bits(writer, 0, 1);
		skd_llvmbc_write_bits(writer, 2, 3);
		skd_llvmbc_write_vbr(writer, 6, 5);
	}
	skd_llvmbc_write_bits(writer, 0, 1);
	skd_llvmbc_write_bits(writer, encoding, 3);
	if (encoding == 1) {
		skd_llvmbc_write_vbr(writer, width, 5);
	}
	skd_llvmbc_write_bits(writer, 4, writer->width);
}

// Blob data starts and ends on a 32-bit word. The bytes are written by the caller after this.
static void skd_llvmbc_begin_blob(SKDLLVMBCWriter* writer, SKDUint32 code, const SKDUint64* vbrs,
                                  SKDUint32 count, SKDLength length)
{
	skd_llvmbc_define_abbrev(writer, code, count, 5, 0);
	for (SKDUint32 i = 0; i < count; i++) {
		skd_llvmbc_write_vbr(writer, vbrs[i], 6);
	}
	skd_llvmbc_write_vbr(writer, length, 6);
	skd_llvmbc_align(writer);
}

static void skd_llvmbc_write_chars(SKDLLVMBCWriter* writer, const SKDUint8* data, SKDLength length)
{
	for (SKDLength i = 0; i < length; i++) {
		skd_llvmbc_write_bits(writer, data[i], 8);
	}
	skd_llvmbc_align(writer);
}

static const SKDUint16 SKD_LLVMBC_CODES[] = {
#define SKD(name, text, commutes, effect, results, least, most, types, kinds, token, bools, sints, \
            uints, floats, spirv, std450, glsl, llvm, ...) \
	SKD_LLVMBC_OP_##llvm,
#include "tab/ir_opcode.inl"
};

static const SKDUint8 SKD_LLVMBC_FAST[][2] = {
#define SKD(name, text, selector, llvm, dxil, ...) { dxil, llvm },
#include "tab/ir_fast.inl"
};

#define skd_llvmbc_append(gen, array, from, count) \
	(skd_vec_resize((gen)->base.ctx, (gen)->array, skd_vec_length((gen)->array) + (count)), \
	 skd_memory_copy((gen)->array + skd_vec_length((gen)->array) - (count), (from), \
		sizeof *(gen)->array * (count)))

void skd_llvmbc_add(SKDLLVMBCGen* gen, SKDUint64 ref) {
	skd_vec_push(gen->base.ctx, gen->scratch, ref);
}

static SKDBool skd_llvmbc_type_equal(const void* udata, SKDUint32 index, const void* key) {
	(void)key;
	const SKDLLVMBCLookup* const lookup = (const SKDLLVMBCLookup*)udata;
	const SKDLLVMBCRecord* const record = &lookup->gen->types[index];
	const SKDUint64* const words = lookup->gen->type_words + record->first;
	if (record->code != lookup->code || record->count != lookup->count) {
		return false;
	}
	return skd_memory_compare(words, lookup->words, sizeof(SKDUint64) * lookup->count) == 0;
}

// Types are numbered from 1 here with 0 for a failure, and from 0 in the bitcode.
static SKDUint32 skd_llvmbc_type(SKDLLVMBCGen* gen, SKDUint32 code, const SKDUint64* words,
                                 SKDLength count)
{
	const SKDLLVMBCLookup lookup = {
		gen, words, SKD_NULLPTR, SKD_STRING_INIT(""), count, code, 0, false
	};
	SKDUint32 found = 0;
	const SKDUint64 seed = skd_hash_u32(SKD_HASH_SEED, code);
	const SKDUint64 key = skd_hash_bytes(seed, words, sizeof(SKDUint64) * count);
	if (skd_table_find(&gen->type_ids, key, skd_llvmbc_type_equal, &lookup, SKD_NULLPTR, &found)) {
		return found + 1;
	}
	const SKDLLVMBCRecord record = { code, 0, skd_vec_length(gen->type_words), count };
	skd_llvmbc_append(gen, type_words, words, count);
	found = (SKDUint32)skd_vec_length(gen->types);
	skd_vec_push(gen->base.ctx, gen->types, record);
	skd_table_insert(gen->base.ctx, &gen->type_ids, key, found);
	return found + 1;
}

SKDBool skd_llvmbc_uses_int(const SKDLLVMBCGen* gen, SKDUint32 bits) {
	return (gen->int_widths & bits) != 0;
}

SKDBool skd_llvmbc_uses_float(const SKDLLVMBCGen* gen, SKDUint32 bits) {
	return (gen->float_widths & bits) != 0;
}

// Makes type by popping values from scratch until 'mark'.
static SKDUint32 skd_llvmbc_type_from(SKDLLVMBCGen* gen, SKDUint32 code, SKDLength mark) {
	const SKDLength count = skd_vec_length(gen->scratch) - mark;
	const SKDUint32 type = skd_llvmbc_type(gen, code, gen->scratch + mark, count);
	skd_vec_resize(gen->base.ctx, gen->scratch, mark);
	return type;
}

static SKDUint32 skd_llvmbc_simple(SKDLLVMBCGen* gen, SKDUint32 code, SKDUint64 first,
                                   SKDUint64 second, SKDLength count)
{
	const SKDUint64 words[2] = { first, second };
	return skd_llvmbc_type(gen, code, words, count);
}

static SKDUint32 skd_llvmbc_log(SKDUint32 value) {
	SKDUint32 log = 0;
	while (1u << log < value) {
		log++;
	}
	return log;
}

SKDUint32 skd_llvmbc_int(SKDLLVMBCGen* gen, SKDUint32 bits) {
	gen->int_widths |= bits;
	return gen->ints[bits == 1 ? 0 : skd_llvmbc_log(bits) - 2];
}

SKDUint32 skd_llvmbc_vector(SKDLLVMBCGen* gen, SKDUint32 count, SKDUint32 elem) {
	return count > 1 ? skd_llvmbc_simple(gen, SKD_LLVMBC_VECTOR, count, elem - 1, 2) : elem;
}

SKDUint32 skd_llvmbc_pointer(SKDLLVMBCGen* gen, SKDUint32 target, SKDUint32 space) {
	return skd_llvmbc_simple(gen, SKD_LLVMBC_POINTER, target - 1, space, 2);
}

SKDUint32 skd_llvmbc_scalar(SKDLLVMBCGen* gen, SKDScalarType scalar) {
	if (scalar.kind == SKD_SCALAR_KIND_BOOL) {
		return skd_llvmbc_int(gen, 1);
	} else if (scalar.kind != SKD_SCALAR_KIND_FLOAT) {
		return skd_llvmbc_int(gen, scalar.bits);
	}
	const SKDUint32 code = scalar.bits == 16 ? SKD_LLVMBC_HALF : SKD_LLVMBC_FLOAT;
	gen->float_widths |= scalar.bits;
	return skd_llvmbc_simple(gen, code, 0, 0, 0);
}

SKDString skd_llvmbc_overload(SKDUint8* text, SKDScalarType scalar, SKDUint32 lanes) {
	SKDLength length = 0;
	if (lanes > 1) {
		text[length++] = 'v';
		text[length++] = (SKDUint8)('0' + lanes);
	}
	text[length++] = scalar.kind == SKD_SCALAR_KIND_FLOAT ? 'f' : 'i';
	const SKDUint32 bits = scalar.kind == SKD_SCALAR_KIND_BOOL ? 1 : scalar.bits;
	if (bits >= 10) {
		text[length++] = (SKDUint8)('0' + bits / 10);
	}
	text[length++] = (SKDUint8)('0' + bits % 10);
	return skd_string_make(text, length);
}

static SKDScalarType skd_llvmbc_lane(const SKDType* type) {
	return skd_type_scalar_of(skd_type_underlying(type));
}

static SKDUint32 skd_llvmbc_lower_struct(SKDLLVMBCGen* gen, const SKDType* type) {
	const SKDLength mark = skd_vec_length(gen->scratch);
	skd_llvmbc_add(gen, false);
	for (SKDLength n = skd_type_length(type), i = 0; i < n; i++) {
		skd_llvmbc_add(gen, (SKDUint64)skd_llvmbc_lower(gen, skd_type_member(type, i)) - 1);
	}
	return skd_llvmbc_type_from(gen, SKD_LLVMBC_STRUCT_ANON, mark);
}

static SKDBool skd_llvmbc_in_buffer(const SKDType* reference) {
	const SKDSpace space = skd_type_ref_space(reference);
	return space == SKD_SPACE_STORAGE || space == SKD_SPACE_CONSTANT;
}

static SKDUint32 skd_llvmbc_lower_kind(SKDLLVMBCGen* gen, const SKDType* type) {
	if (type->kind == SKD_TYPE_KIND_SCALAR) {
		return skd_llvmbc_scalar(gen, skd_type_scalar_of(type));
	} else if (skd_type_is_key(type)) {
		return skd_llvmbc_lower(gen, skd_type_underlying(type));
	} else if (type->kind == SKD_TYPE_KIND_VECTOR) {
		const SKDUint32 lane = skd_llvmbc_scalar(gen, skd_type_scalar_of(type));
		return skd_llvmbc_vector(gen, skd_type_lanes(type), lane);
	} else if (type->kind == SKD_TYPE_KIND_MATRIX) {
		const SKDUint32 lane = skd_llvmbc_scalar(gen, skd_type_scalar_of(type));
		const SKDUint32 column = skd_llvmbc_vector(gen, skd_type_rows(type), lane);
		return skd_llvmbc_array(gen, skd_type_cols(type), column);
	} else if (skd_type_is_sequence(type)) {
		return skd_llvmbc_array(gen, skd_type_length(type), skd_llvmbc_lower(gen, skd_type_elem(type)));
	} else if (type->kind == SKD_TYPE_KIND_STRUCT) {
		return skd_llvmbc_lower_struct(gen, type);
	} else if (type->kind == SKD_TYPE_KIND_REF) {
		const SKDType* const target = skd_type_nonref(type);
		const SKDSpace space = skd_type_ref_space(type);
		const SKDType* const held = skd_type_is_unsized(target) ? skd_type_elem(target) : target;
		const SKDBool buffer = skd_llvmbc_in_buffer(type);
		const SKDUint32 pointee = buffer ? skd_llvmbc_int(gen, 8) : skd_llvmbc_lower(gen, held);
		return skd_llvmbc_pointer(gen, pointee, gen->target->address_spaces[space]);
	} else if (type->kind == SKD_TYPE_KIND_TUPLE) {
		return skd_type_is_void(type) ? skd_llvmbc_void(gen) : skd_llvmbc_lower_struct(gen, type);
	} else if (skd_type_is_handle(type) && gen->target->lower_resource) {
		return gen->target->lower_resource(gen->udata, type);
	} else if (skd_type_is_handle(type)) {
		const SKDUint32 lanes = skd_type_is_sampled(type) ? 4 : 2;
		return skd_llvmbc_vector(gen, lanes, skd_llvmbc_int(gen, 32));
	}
	return skd_llvmbc_fail(gen, "the {} target cannot represent '{}' yet", gen->target->name, type);
}

SKDUint32 skd_llvmbc_lower(SKDLLVMBCGen* gen, const SKDType* type) {
	const SKDUint64 key = skd_hash_key(type);
	SKDUint32 found = 0;
	if (skd_table_find_key(&gen->lowered, key, &found)) {
		return found;
	}
	found = skd_llvmbc_lower_kind(gen, type);
	skd_table_insert(gen->base.ctx, &gen->lowered, key, found);
	return found;
}

static SKDBool skd_llvmbc_constant_equal(const void* udata, SKDUint32 index, const void* key) {
	(void)key;
	const SKDLLVMBCLookup* const lookup = (const SKDLLVMBCLookup*)udata;
	const SKDLLVMBCGen* const gen = lookup->gen;
	const SKDLLVMBCRecord* record;
	if (lookup->module) {
		record = &gen->module_constants[index];
	} else if (index < gen->body.constants.first) {
		return false;
	} else {
		record = &gen->constants[index];
	}
	if (record->code != lookup->code || record->type != lookup->type
	 || record->count != lookup->count)
	{
		return false;
	}
	for (SKDLength n = record->count, i = 0; i < n; i++) {
		if (gen->constant_operands[record->first + i].value != lookup->operands[i].value) {
			return false;
		}
	}
	return true;
}

static SKDUint64 skd_llvmbc_constant(SKDLLVMBCGen* gen, SKDBool module, SKDUint32 type,
                                     SKDUint32 code, const SKDLLVMBCOperand* operands,
                                     SKDLength count)
{
	const SKDLLVMBCLookup lookup = {
		gen, SKD_NULLPTR, operands, SKD_STRING_INIT(""), count, code, type, module
	};
	SKDTable* const constant_ids = &gen->constant_ids;
	SKDUint32 found = 0;
	SKDUint64 owner;
	SKDUint32 kind;
	SKDLLVMBCRecord** list;
	if (module) {
		owner = 0xffffffffffffffffull;
		kind = SKD_LLVMBC_REF_MODULE_CONSTANT;
		list = &gen->module_constants;
	} else {
		owner = gen->body.constants.first;
		kind = SKD_LLVMBC_REF_CONSTANT;
		list = &gen->constants;
	}
	SKDUint64 key = skd_hash_u32(skd_hash_u32(skd_hash_u64(SKD_HASH_SEED, owner), type), code);
	for (SKDLength i = 0; i < count; i++) {
		key = skd_hash_u64(key, operands[i].value);
	}
	if (skd_table_find(constant_ids, key, skd_llvmbc_constant_equal, &lookup, SKD_NULLPTR, &found)) {
		return SKD_LLVMBC_REF(kind, found);
	}
	const SKDLLVMBCRecord record = { code, type, skd_vec_length(gen->constant_operands), count };
	skd_llvmbc_append(gen, constant_operands, operands, count);
	found = (SKDUint32)skd_vec_length(*list);
	skd_vec_push(gen->base.ctx, *list, record);
	skd_table_insert(gen->base.ctx, constant_ids, key, found);
	return SKD_LLVMBC_REF(kind, found);
}

static SKDLLVMBCOperand skd_llvmbc_operand(SKDUint64 value, SKDUint32 type, SKDUint32 kind) {
	return skd_agg(SKDLLVMBCOperand){ value, type, kind };
}

// Integers are sign extended from their width and written with the sign in the lowest bit.
static SKDUint64 skd_llvmbc_integer(SKDLLVMBCGen* gen, SKDBool module, SKDUint32 type,
                                    SKDUint32 bits, SKDUint64 value)
{
	const SKDUint64 mask = bits >= 64 ? ~0ull : (1ull << bits) - 1;
	const SKDUint64 wide = (value >> (bits - 1) & 1) != 0 ? value | ~mask : value & mask;
	const SKDUint64 encoded = wide >> 63 != 0 ? (0 - wide) << 1 | 1 : wide << 1;
	const SKDLLVMBCOperand operand = skd_llvmbc_operand(encoded, 0, SKD_LLVMBC_LITERAL);
	return skd_llvmbc_constant(gen, module, type, SKD_LLVMBC_INT, &operand, 1);
}

static SKDUint64 skd_llvmbc_signed(SKDUint64 encoded) {
	return encoded & 1 ? 0 - (encoded >> 1) : encoded >> 1;
}

static const SKDLLVMBCRecord* skd_llvmbc_scalar_constant(const SKDLLVMBCGen* gen, SKDUint64 ref) {
	const SKDUint32 kind = SKD_LLVMBC_KIND(ref);
	const SKDLLVMBCRecord* record;
	if (kind == SKD_LLVMBC_REF_MODULE_CONSTANT) {
		record = &gen->module_constants[SKD_LLVMBC_INDEX(ref)];
	} else if (kind == SKD_LLVMBC_REF_CONSTANT) {
		record = &gen->constants[SKD_LLVMBC_INDEX(ref)];
	} else {
		return SKD_NULLPTR;
	}
	return record->code == SKD_LLVMBC_INT || record->code == SKD_LLVMBC_FP ? record : SKD_NULLPTR;
}

static const SKDLLVMBCRecord* skd_llvmbc_lane_record(const SKDLLVMBCGen* gen, SKDUint32 type) {
	const SKDLLVMBCRecord* const record = &gen->types[type - 1];
	return record->code == SKD_LLVMBC_VECTOR
		? &gen->types[gen->type_words[record->first + 1]]
		: record;
}

static SKDBool skd_llvmbc_is_data(const SKDLLVMBCGen* gen, SKDUint32 type, SKDLLVMBCValues values) {
	const SKDLLVMBCRecord* const lane = skd_llvmbc_lane_record(gen, type);
	if (gen->types[type - 1].code != SKD_LLVMBC_VECTOR) {
		return false;
	} else if (lane->code == SKD_LLVMBC_INTEGER && gen->type_words[lane->first] == 1) {
		return false;
	}
	for skd_slice_each(const SKDUint64, elem, values) {
		if (!skd_llvmbc_scalar_constant(gen, *elem)) {
			return false;
		}
	}
	return true;
}

static SKDUint64 skd_llvmbc_aggregate(SKDLLVMBCGen* gen, SKDBool module, SKDUint32 type,
                                      SKDLLVMBCValues values)
{
	SKDContext* const ctx = gen->base.ctx;
	const SKDLength count = skd_slice_length(values);
	skd_vec_clear(gen->incoming);
	if (!skd_llvmbc_is_data(gen, type, values)) {
		for skd_slice_each(const SKDUint64, elem, values) {
			skd_vec_push(ctx, gen->incoming, skd_llvmbc_operand(*elem, 0, SKD_LLVMBC_ABSOLUTE));
		}
		return skd_llvmbc_constant(gen, module, type, SKD_LLVMBC_AGGREGATE, gen->incoming, count);
	}
	const SKDLLVMBCRecord* const lane = skd_llvmbc_lane_record(gen, type);
	const SKDUint64 bits = lane->code == SKD_LLVMBC_INTEGER ? gen->type_words[lane->first] : 64;
	const SKDUint64 mask = bits >= 64 ? ~0ull : (1ull << bits) - 1;
	for skd_slice_each(const SKDUint64, elem, values) {
		const SKDLLVMBCRecord* const record = skd_llvmbc_scalar_constant(gen, *elem);
		const SKDUint64 value = gen->constant_operands[record->first].value;
		const SKDUint64 raw = record->code == SKD_LLVMBC_FP ? value : skd_llvmbc_signed(value) & mask;
		skd_vec_push(ctx, gen->incoming, skd_llvmbc_operand(raw, 0, SKD_LLVMBC_LITERAL));
	}
	return skd_llvmbc_constant(gen, module, type, SKD_LLVMBC_DATA, gen->incoming, count);
}

static SKDUint64 skd_llvmbc_count_parts(const SKDLLVMBCGen* gen, SKDUint32 type) {
	if (!(gen->target->flags & SKD_LLVMBC_SPLIT_AGGREGATES)) {
		return 0;
	}
	const SKDLLVMBCRecord* const record = &gen->types[type - 1];
	return record->code == SKD_LLVMBC_STRUCT_ANON
		? record->count - 1
		: (record->code == SKD_LLVMBC_ARRAY ? gen->type_words[record->first] : 0);
}

static SKDUint32 skd_llvmbc_indexed_type(const SKDLLVMBCGen* gen, SKDUint32 type, SKDUint64 index) {
	const SKDLLVMBCRecord* const record = &gen->types[type - 1];
	const SKDUint64 word = record->code == SKD_LLVMBC_STRUCT_ANON ? 1 + index : 1;
	return (SKDUint32)gen->type_words[record->first + word] + 1;
}

static SKDUint64 skd_llvmbc_parts_from(SKDLLVMBCGen* gen, SKDUint32 type, SKDLength mark) {
	SKDContext* const ctx = gen->base.ctx;
	const SKDLength count = skd_llvmbc_mark(gen) - mark;
	const SKDLLVMBCRecord record = { 0, type, skd_vec_length(gen->parts), count };
	skd_llvmbc_append(gen, parts, gen->scratch + mark, count);
	skd_vec_resize(ctx, gen->scratch, mark);
	const SKDUint32 index = (SKDUint32)skd_vec_length(gen->aggregates);
	skd_vec_push(ctx, gen->aggregates, record);
	return SKD_LLVMBC_REF(SKD_LLVMBC_REF_PARTS, index);
}

static SKDUint64 skd_llvmbc_special(SKDLLVMBCGen* gen, SKDUint32 type, SKDUint32 code) {
	const SKDUint64 count = skd_llvmbc_count_parts(gen, type);
	const SKDLength mark = skd_vec_length(gen->scratch);
	if (count == 0) {
		return skd_llvmbc_constant(gen, false, type, code, SKD_NULLPTR, 0);
	}
	for (SKDUint64 i = 0; i < count; i++) {
		skd_llvmbc_add(gen, skd_llvmbc_special(gen, skd_llvmbc_indexed_type(gen, type, i), code));
	}
	return skd_llvmbc_parts_from(gen, type, mark);
}

static SKDUint64 skd_llvmbc_splat_constant(SKDLLVMBCGen* gen, SKDUint32 type, SKDUint32 lanes,
                                           SKDUint64 scalar)
{
	if (lanes == 1) {
		return scalar;
	}
	const SKDUint64 values[4] = { scalar, scalar, scalar, scalar };
	return skd_llvmbc_constant_aggregate(gen, type, skd_agg(SKDLLVMBCValues){ values, lanes });
}

static SKDUint64 skd_llvmbc_splat_int(SKDLLVMBCGen* gen, SKDUint32 type, SKDUint32 lanes,
                                      SKDUint32 bits, SKDUint64 value)
{
	return skd_llvmbc_splat_constant(gen, type, lanes, skd_llvmbc_constant_int(gen, bits, value));
}

static SKDUint64 skd_llvmbc_number(SKDLLVMBCGen* gen, SKDBool module, SKDScalarType scalar,
                                   SKDUint64 imm)
{
	const SKDUint32 type = skd_llvmbc_scalar(gen, scalar);
	if (scalar.kind == SKD_SCALAR_KIND_BOOL) {
		return skd_llvmbc_integer(gen, module, type, 1, imm != 0);
	} else if (scalar.kind != SKD_SCALAR_KIND_FLOAT) {
		return skd_llvmbc_integer(gen, module, type, scalar.bits, imm);
	}
	const SKDUint64 bits = skd_const_encode(scalar, imm);
	const SKDLLVMBCOperand operand = skd_llvmbc_operand(bits, 0, SKD_LLVMBC_LITERAL);
	return skd_llvmbc_constant(gen, module, type, SKD_LLVMBC_FP, &operand, 1);
}

static SKDUint32 skd_llvmbc_typeof(const SKDLLVMBCGen* gen, SKDUint64 ref) {
	const SKDUint32 index = SKD_LLVMBC_INDEX(ref);
	switch (SKD_LLVMBC_KIND(ref)) {
	case SKD_LLVMBC_REF_VARIABLE: return gen->variables[index].pointer;
	case SKD_LLVMBC_REF_ARGUMENT: return gen->params[index];
	case SKD_LLVMBC_REF_CONSTANT: return gen->constants[index].type;
	case SKD_LLVMBC_REF_MODULE_CONSTANT: return gen->module_constants[index].type;
	case SKD_LLVMBC_REF_LOCAL: return gen->locals[index].type;
	case SKD_LLVMBC_REF_RESULT: return gen->results[index];
	case SKD_LLVMBC_REF_PARTS: return gen->aggregates[index].type;
	default: return 0;
	}
}

static SKDLLVMBCOperand skd_llvmbc_typed(const SKDLLVMBCGen* gen, SKDUint64 ref) {
	return skd_llvmbc_operand(ref, skd_llvmbc_typeof(gen, ref), SKD_LLVMBC_TYPED);
}

static SKDLLVMBCOperand skd_llvmbc_relative(SKDUint64 ref) {
	return skd_llvmbc_operand(ref, 0, SKD_LLVMBC_RELATIVE);
}

static SKDLLVMBCOperand skd_llvmbc_literal(SKDUint64 value) {
	return skd_llvmbc_operand(value, 0, SKD_LLVMBC_LITERAL);
}

static SKDBool skd_llvmbc_is_value(SKDLLVMBCOperand operand) {
	return operand.kind != SKD_LLVMBC_LITERAL && operand.kind != SKD_LLVMBC_BLOCK;
}

static void skd_llvmbc_copy_operands(SKDLLVMBCGen* gen, SKDLLVMBCRecord* record,
                                     const SKDLLVMBCOperand* operands, SKDLength count)
{
	record->first = skd_vec_length(gen->inst_operands);
	record->count = count;
	for (SKDLength i = 0; i < count; i++) {
		const SKDLLVMBCOperand operand = operands[i];
		if (skd_llvmbc_is_value(operand) && SKD_LLVMBC_KIND(operand.value) == SKD_LLVMBC_REF_PARTS) {
			skd_llvmbc_fail(gen, "the {} target cannot pass structs and arrays as values yet",
				gen->target->name);
		}
		skd_vec_push(gen->base.ctx, gen->inst_operands, operand);
	}
}

// Instruction with a result of the given type, or 0 for no result.
static SKDUint64 skd_llvmbc_inst(SKDLLVMBCGen* gen, SKDUint32 code, SKDUint32 type,
                                 const SKDLLVMBCOperand* operands, SKDLength count)
{
	SKDContext* const ctx = gen->base.ctx;
	SKDLLVMBCRecord record = { code, type, 0, 0 };
	skd_llvmbc_copy_operands(gen, &record, operands, count);
	skd_vec_push(ctx, gen->insts, record);
	if (!type) {
		return SKD_LLVMBC_NOTHING;
	}
	const SKDUint32 index = (SKDUint32)skd_vec_length(gen->results);
	skd_vec_push(ctx, gen->results, type);
	return SKD_LLVMBC_REF(SKD_LLVMBC_REF_RESULT, index);
}

const SKDType* skd_llvmbc_operand_type(const SKDLLVMBCGen* gen, const SKDIRInst* inst,
                                       SKDLength index)
{
	return skd_ir_operand_type(gen->base.module, gen->base.function, inst, index);
}

const SKDIRInst* skd_llvmbc_operand_def(const SKDLLVMBCGen* gen, const SKDIRInst* inst,
                                        SKDLength index)
{
	return skd_ir_operand_def(gen->base.function, inst, index);
}

const SKDType* skd_llvmbc_result_type(const SKDLLVMBCGen* gen, const SKDIRInst* inst) {
	return skd_ir_value_type(gen->base.function, skd_ir_result(inst));
}

SKDUint64 skd_llvmbc_value(SKDLLVMBCGen* gen, const SKDIRInst* inst, SKDLength index) {
	if (!skd_ir_is_literal_at(inst, index)) {
		return gen->values[skd_ir_index(inst, index)];
	}
	const SKDIRLiteral literal =
		skd_ir_operand_literal(gen->base.module, gen->base.function, inst, index);
	return skd_llvmbc_number(gen, false, skd_llvmbc_lane(literal.type), literal.imm);
}

static SKDUint64 skd_llvmbc_binary(SKDLLVMBCGen* gen, SKDUint32 operation, SKDUint32 type,
                                   SKDUint64 a, SKDUint64 b)
{
	const SKDUint32 code = operation >> 8;
	const SKDLLVMBCRecord* const lane = skd_llvmbc_lane_record(gen, type);
	const SKDBool real = code == SKD_LLVMBC_CMP
		? (operation & 0xff) < 32
		: lane->code == SKD_LLVMBC_HALF || lane->code == SKD_LLVMBC_FLOAT;
	const SKDLLVMBCOperand list[4] = {
		skd_llvmbc_typed(gen, a), skd_llvmbc_relative(b), skd_llvmbc_literal(operation & 0xff),
		skd_llvmbc_literal(gen->fast)
	};
	return skd_llvmbc_inst(gen, code, type, list, 3 + (real && gen->fast != 0));
}

SKDUint64 skd_llvmbc_cast(SKDLLVMBCGen* gen, SKDUint64 value, SKDUint32 type, SKDUint32 code) {
	const SKDLLVMBCOperand list[3] = {
		skd_llvmbc_typed(gen, value), skd_llvmbc_literal((SKDUint64)type - 1), skd_llvmbc_literal(code)
	};
	return skd_llvmbc_inst(gen, SKD_LLVMBC_CAST, type, list, 3);
}

SKDUint64 skd_llvmbc_extract_element(SKDLLVMBCGen* gen, SKDUint32 type, SKDUint64 vector,
                                     SKDUint64 lane)
{
	return skd_llvmbc_extract_element_at(gen, type, vector, skd_llvmbc_i32(gen, lane));
}

SKDUint64 skd_llvmbc_extract_element_at(SKDLLVMBCGen* gen, SKDUint32 type, SKDUint64 vector,
                                        SKDUint64 index)
{
	const SKDLLVMBCOperand list[2] = { skd_llvmbc_typed(gen, vector), skd_llvmbc_typed(gen, index) };
	return skd_llvmbc_inst(gen, SKD_LLVMBC_EXTRACTELT, type, list, 2);
}

static SKDUint64 skd_llvmbc_insert_element(SKDLLVMBCGen* gen, SKDUint64 vector, SKDUint64 value,
                                           SKDUint64 lane)
{
	const SKDUint64 index = skd_llvmbc_i32(gen, lane);
	const SKDLLVMBCOperand list[3] = {
		skd_llvmbc_typed(gen, vector), skd_llvmbc_relative(value), skd_llvmbc_typed(gen, index)
	};
	return skd_llvmbc_inst(gen, SKD_LLVMBC_INSERTELT, skd_llvmbc_typeof(gen, vector), list, 3);
}

SKDUint64 skd_llvmbc_build_vector(SKDLLVMBCGen* gen, SKDUint32 type, SKDLLVMBCValues parts) {
	if (skd_slice_length(parts) == 1) {
		return skd_slice_load(parts, 0);
	}
	SKDUint64 vector = skd_llvmbc_special(gen, type, SKD_LLVMBC_UNDEF);
	for skd_slice_enumerate(i, parts) {
		vector = skd_llvmbc_insert_element(gen, vector, skd_slice_load(parts, i), i);
	}
	return vector;
}

SKDUint64 skd_llvmbc_splat(SKDLLVMBCGen* gen, SKDUint64 ref, SKDUint32 type, SKDUint32 lanes) {
	if (skd_llvmbc_typeof(gen, ref) == type) {
		return ref;
	} else if (SKD_LLVMBC_KIND(ref) == SKD_LLVMBC_REF_CONSTANT) {
		return skd_llvmbc_splat_constant(gen, type, lanes, ref);
	}
	const SKDUint64 parts[4] = { ref, ref, ref, ref };
	return skd_llvmbc_build_vector(gen, type, skd_agg(SKDLLVMBCValues){ parts, lanes });
}

SKDUint64 skd_llvmbc_extract_value(SKDLLVMBCGen* gen, SKDUint32 type, SKDUint64 aggregate,
                                   SKDUint64 index)
{
	if (SKD_LLVMBC_KIND(aggregate) == SKD_LLVMBC_REF_PARTS) {
		const SKDLLVMBCRecord* const record = &gen->aggregates[SKD_LLVMBC_INDEX(aggregate)];
		return gen->parts[record->first + index];
	}
	const SKDLLVMBCOperand list[2] = { skd_llvmbc_typed(gen, aggregate), skd_llvmbc_literal(index) };
	return skd_llvmbc_inst(gen, SKD_LLVMBC_EXTRACTVAL, type, list, 2);
}

SKDUint64 skd_llvmbc_insert_value(SKDLLVMBCGen* gen, SKDUint64 aggregate, SKDUint64 part,
                                  SKDUint64 index)
{
	if (SKD_LLVMBC_KIND(aggregate) == SKD_LLVMBC_REF_PARTS) {
		const SKDLLVMBCRecord record = gen->aggregates[SKD_LLVMBC_INDEX(aggregate)];
		const SKDLength mark = skd_vec_length(gen->scratch);
		for (SKDLength i = 0; i < record.count; i++) {
			skd_llvmbc_add(gen, i == index ? part : gen->parts[record.first + i]);
		}
		return skd_llvmbc_parts_from(gen, record.type, mark);
	}
	const SKDLLVMBCOperand list[3] = {
		skd_llvmbc_typed(gen, aggregate), skd_llvmbc_typed(gen, part), skd_llvmbc_literal(index)
	};
	return skd_llvmbc_inst(gen, SKD_LLVMBC_INSERTVAL, skd_llvmbc_typeof(gen, aggregate), list, 3);
}

// One operation of the LLVM column on values of the given type. Unary opcodes produce the same
// type. ineg is written as 0 - x, and bnot and lnot as x ^ ~0.
static SKDUint64 skd_llvmbc_apply(SKDLLVMBCGen* gen, SKDUint32 operation, SKDUint32 type,
                                  SKDScalarType scalar, SKDUint32 lanes, SKDUint64 a, SKDUint64 b,
                                  SKDBool unary)
{
	if (operation >> 8 == SKD_LLVMBC_UNOP && gen->target->version == SKD_LLVMBC_LLVM37) {
		const SKDUint64 negative = skd_llvmbc_number(gen, false, scalar, skd_f32_bits(-0.0f));
		const SKDUint64 zero = skd_llvmbc_splat_constant(gen, type, lanes, negative);
		return skd_llvmbc_binary(gen, SKD_LLVMBC_OP_FSUB, type, zero, a);
	} else if (operation >> 8 == SKD_LLVMBC_UNOP) {
		const SKDLLVMBCOperand list[3] = {
			skd_llvmbc_typed(gen, a), skd_llvmbc_literal(operation & 0xff), skd_llvmbc_literal(gen->fast)
		};
		return skd_llvmbc_inst(gen, SKD_LLVMBC_UNOP, type, list, 2 + (gen->fast != 0));
	} else if (unary && operation == SKD_LLVMBC_OP_SUB) {
		b = a;
		a = skd_llvmbc_special(gen, type, SKD_LLVMBC_NULL);
	} else if (unary) {
		const SKDUint32 bits = scalar.kind == SKD_SCALAR_KIND_BOOL ? 1 : scalar.bits;
		b = skd_llvmbc_splat_int(gen, type, lanes, bits, ~0ull);
	}
	return skd_llvmbc_binary(gen, operation, type, a, b);
}

const SKDType* skd_llvmbc_spread(SKDLLVMBCGen* gen, const SKDIRInst* inst, SKDUint64* a,
                                 SKDUint64* b)
{
	const SKDLength first = skd_ir_names_type(skd_ir_opcode(inst));
	const SKDType* const left = skd_llvmbc_operand_type(gen, inst, first);
	const SKDType* const right = skd_llvmbc_operand_type(gen, inst, first + 1);
	const SKDType* const wide = skd_type_lanes(left) >= skd_type_lanes(right) ? left : right;
	const SKDUint32 lanes = skd_type_lanes(wide);
	const SKDUint32 type = skd_llvmbc_lower(gen, wide);
	*a = skd_llvmbc_splat(gen, skd_llvmbc_value(gen, inst, first), type, lanes);
	*b = skd_llvmbc_splat(gen, skd_llvmbc_value(gen, inst, first + 1), type, lanes);
	return wide;
}

// Operators and compares of the LLVM column. Scalars next to vectors are spread over every lane
// first.
static SKDUint64 skd_llvmbc_operation(SKDLLVMBCGen* gen, const SKDIRInst* inst, const SKDType* type,
                                      SKDUint32 operation)
{
	const SKDLength first = skd_ir_names_type(skd_ir_opcode(inst));
	const SKDLength count = skd_slice_length(skd_ir_operands(inst)) - first;
	const SKDUint32 result = skd_llvmbc_lower(gen, type);
	SKDUint64 a = 0;
	SKDUint64 b = 0;
	if (count == 2) {
		skd_llvmbc_spread(gen, inst, &a, &b);
	} else {
		a = skd_llvmbc_value(gen, inst, first);
	}
	const SKDScalarType scalar = skd_llvmbc_lane(type);
	const SKDUint32 lanes = skd_type_lanes(type);
	return skd_llvmbc_apply(gen, operation, result, scalar, lanes, a, b, count == 1);
}

static SKDUint64 skd_llvmbc_classify(SKDLLVMBCGen* gen, const SKDIRInst* inst) {
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDType* const real = skd_llvmbc_operand_type(gen, inst, 1);
	const SKDUint32 bits = skd_llvmbc_lane(real).bits;
	const SKDUint32 lanes = skd_type_lanes(real);
	const SKDUint32 integer = skd_llvmbc_vector(gen, lanes, skd_llvmbc_int(gen, bits));
	const SKDUint32 result = skd_llvmbc_lower(gen, skd_llvmbc_result_type(gen, inst));
	const SKDUint64 sign = 1ull << (bits - 1);
	const SKDUint64 least = 1ull << (skd_float_format(bits)->precision - 1);
	const SKDUint64 inf = (sign - 1) & ~(least - 1);
	const SKDUint64 value = skd_llvmbc_value(gen, inst, 1);
	const SKDUint64 x = skd_llvmbc_cast(gen, value, integer, SKD_LLVMBC_BITCAST);
	const SKDUint64 infinity = skd_llvmbc_splat_int(gen, integer, lanes, bits, inf);
	const SKDUint64 bound = opcode == SKD_IR_ISFINITE ? inf : sign - 1;
	const SKDUint64 mask = skd_llvmbc_splat_int(gen, integer, lanes, bits, bound);
	const SKDUint64 masked = skd_llvmbc_binary(gen, SKD_LLVMBC_OP_AND, integer, x, mask);
	if (opcode == SKD_IR_ISNAN) {
		return skd_llvmbc_binary(gen, SKD_LLVMBC_OP_UGT, result, masked, infinity);
	} else if (opcode == SKD_IR_ISINF) {
		return skd_llvmbc_binary(gen, SKD_LLVMBC_OP_EQ, result, masked, infinity);
	} else if (opcode == SKD_IR_ISFINITE) {
		return skd_llvmbc_binary(gen, SKD_LLVMBC_OP_NE, result, masked, infinity);
	}
	const SKDUint64 low = skd_llvmbc_splat_int(gen, integer, lanes, bits, least);
	const SKDUint64 range = skd_llvmbc_splat_int(gen, integer, lanes, bits, inf - least);
	const SKDUint64 above = skd_llvmbc_binary(gen, SKD_LLVMBC_OP_SUB, integer, masked, low);
	return skd_llvmbc_binary(gen, SKD_LLVMBC_OP_ULT, result, above, range);
}

SKDUint32 skd_llvmbc_math(const SKDLLVMBCGen* gen) {
	return gen->math;
}

// Conversions between floats, signed and unsigned integers, and b32 on lowered values.
static SKDUint64 skd_llvmbc_convert(SKDLLVMBCGen* gen, const SKDIRInst* inst, const SKDType* type) {
	const SKDScalarType source = skd_llvmbc_lane(skd_llvmbc_operand_type(gen, inst, 1));
	const SKDScalarType target = skd_llvmbc_lane(type);
	const SKDUint64 value = skd_llvmbc_value(gen, inst, 1);
	const SKDUint32 to = skd_llvmbc_lower(gen, type);
	const SKDBool real = target.kind == SKD_SCALAR_KIND_FLOAT;
	const SKDBool from_real = source.kind == SKD_SCALAR_KIND_FLOAT;
	const SKDBool sign = source.kind == SKD_SCALAR_KIND_SINT;
	if (target.kind == SKD_SCALAR_KIND_BOOL) {
		return value;
	} else if (real && from_real) {
		const SKDUint32 code = target.bits > source.bits ? SKD_LLVMBC_FPEXT : SKD_LLVMBC_FPTRUNC;
		return target.bits == source.bits ? value : skd_llvmbc_cast(gen, value, to, code);
	} else if (real) {
		return skd_llvmbc_cast(gen, value, to, sign ? SKD_LLVMBC_SITOFP : SKD_LLVMBC_UITOFP);
	} else if (from_real) {
		const SKDUint32 code = target.kind == SKD_SCALAR_KIND_SINT
			? SKD_LLVMBC_FPTOSI
			: SKD_LLVMBC_FPTOUI;
		return skd_llvmbc_cast(gen, value, to, code);
	} else if (target.bits == source.bits) {
		return value;
	}
	const SKDUint32 code = target.bits < source.bits
		? SKD_LLVMBC_TRUNC
		: (sign ? SKD_LLVMBC_SEXT : SKD_LLVMBC_ZEXT);
	return skd_llvmbc_cast(gen, value, to, code);
}

static SKDUint64 skd_llvmbc_select(SKDLLVMBCGen* gen, SKDUint32 type, SKDUint64 condition,
                                   SKDUint64 yes, SKDUint64 no)
{
	const SKDUint64 count = skd_llvmbc_count_parts(gen, type);
	const SKDLength mark = skd_vec_length(gen->scratch);
	const SKDLLVMBCOperand list[3] = {
		skd_llvmbc_typed(gen, yes), skd_llvmbc_relative(no), skd_llvmbc_typed(gen, condition)
	};
	if (count == 0) {
		return skd_llvmbc_inst(gen, SKD_LLVMBC_SELECT, type, list, 3);
	}
	for (SKDUint64 i = 0; i < count; i++) {
		const SKDUint32 part = skd_llvmbc_indexed_type(gen, type, i);
		const SKDUint64 a = skd_llvmbc_extract_value(gen, part, yes, i);
		const SKDUint64 b = skd_llvmbc_extract_value(gen, part, no, i);
		skd_llvmbc_add(gen, skd_llvmbc_select(gen, part, condition, a, b));
	}
	return skd_llvmbc_parts_from(gen, type, mark);
}

static SKDBool skd_llvmbc_has_constant_lanes(SKDLLVMBCGen* gen, const SKDIRInst* inst,
                                             const SKDType* type, SKDUint64* lanes)
{
	const SKDLength count = skd_slice_length(skd_ir_operands(inst));
	if (type->kind != SKD_TYPE_KIND_VECTOR || count != skd_type_lanes(type)) {
		return false;
	}
	for (SKDLength i = 0; i < count; i++) {
		lanes[i] = skd_llvmbc_value(gen, inst, i);
		if (SKD_LLVMBC_KIND(lanes[i]) != SKD_LLVMBC_REF_CONSTANT) {
			return false;
		}
	}
	return true;
}

// Vectors of constant lanes are constants. Anything else is built up from undef.
static SKDUint64 skd_llvmbc_construct(SKDLLVMBCGen* gen, const SKDIRInst* inst, const SKDType* type)
{
	const SKDLength count = skd_slice_length(skd_ir_operands(inst));
	const SKDUint32 lowered = skd_llvmbc_lower(gen, type);
	SKDUint64 lanes[4];
	if (skd_llvmbc_has_constant_lanes(gen, inst, type, lanes)) {
		return skd_llvmbc_constant_aggregate(gen, lowered, skd_agg(SKDLLVMBCValues){ lanes, count });
	}
	SKDUint64 result = skd_llvmbc_special(gen, lowered, SKD_LLVMBC_UNDEF);
	SKDUint32 lane = 0;
	for (SKDLength i = 0; i < count; i++) {
		const SKDUint64 part = skd_llvmbc_value(gen, inst, i);
		const SKDType* const from = skd_llvmbc_operand_type(gen, inst, i);
		if (type->kind != SKD_TYPE_KIND_VECTOR) {
			result = skd_llvmbc_insert_value(gen, result, part, i);
		} else if (from->kind != SKD_TYPE_KIND_VECTOR) {
			result = skd_llvmbc_insert_element(gen, result, part, lane++);
		} else {
			const SKDUint32 scalar = skd_llvmbc_scalar(gen, skd_type_scalar_of(from));
			for (SKDUint32 m = skd_type_lanes(from), j = 0; j < m; j++) {
				const SKDUint64 piece = skd_llvmbc_extract_element(gen, scalar, part, j);
				result = skd_llvmbc_insert_element(gen, result, piece, lane++);
			}
		}
	}
	return result;
}

static SKDUint64 skd_llvmbc_shuffle(SKDLLVMBCGen* gen, const SKDIRInst* inst, const SKDType* type) {
	const SKDUint64 source = skd_llvmbc_value(gen, inst, 0);
	const SKDUint32 order = skd_ir_index(inst, 1);
	const SKDUint32 lanes = skd_type_lanes(type);
	const SKDUint32 lowered = skd_llvmbc_lower(gen, type);
	SKDUint64 mask[4];
	if (lanes == 1) {
		return skd_llvmbc_extract_element(gen, lowered, source, order & 3);
	}
	for (SKDUint32 i = 0; i < lanes; i++) {
		mask[i] = skd_llvmbc_i32(gen, order >> (i * 2) & 3);
	}
	const SKDUint32 masks = skd_llvmbc_vector(gen, lanes, skd_llvmbc_int(gen, 32));
	const SKDLLVMBCValues sources = { mask, lanes };
	const SKDUint64 picks = skd_llvmbc_constant_aggregate(gen, masks, sources);
	const SKDUint64 other = skd_llvmbc_special(gen, skd_llvmbc_typeof(gen, source), SKD_LLVMBC_UNDEF);
	const SKDLLVMBCOperand list[3] = {
		skd_llvmbc_typed(gen, source), skd_llvmbc_relative(other), skd_llvmbc_relative(picks)
	};
	return skd_llvmbc_inst(gen, SKD_LLVMBC_SHUFFLE, lowered, list, 3);
}

// Indices of arrays and vectors are sign or zero extended to the index width of the target, i64 in
// Metal and i32 in DXIL. Wider indices are truncated.
SKDUint64 skd_llvmbc_index_value(SKDLLVMBCGen* gen, const SKDIRInst* inst, SKDLength index,
                                 SKDUint32 bits)
{
	const SKDIRValue value = skd_ir_index(inst, index);
	if (skd_ir_is_literal_at(inst, index)) {
		return skd_llvmbc_constant_int(gen, bits, value);
	}
	const SKDScalarType scalar = skd_llvmbc_lane(skd_ir_value_type(gen->base.function, value));
	const SKDUint64 ref = gen->values[value];
	if (scalar.bits == bits) {
		return ref;
	}
	const SKDUint32 code = scalar.bits > bits
		? SKD_LLVMBC_TRUNC
		: (scalar.kind == SKD_SCALAR_KIND_SINT ? SKD_LLVMBC_SEXT : SKD_LLVMBC_ZEXT);
	return skd_llvmbc_cast(gen, ref, skd_llvmbc_int(gen, bits), code);
}

SKDUint32 skd_llvmbc_scope(SKDLLVMBCGen* gen, const SKDIRInst* inst, SKDLength at) {
	const SKDUint32 scope = skd_ir_index(inst, at);
	skd_gen_check_scope(&gen->base, scope, SKD_STATUS_INVALID);
	return scope;
}

// access p, i -> getelementptr. Unsized arrays are pointers to the elements and are indexed
// directly. Everything else is indexed after a leading 0.
static SKDUint64 skd_llvmbc_access(SKDLLVMBCGen* gen, const SKDIRInst* inst, const SKDType* type) {
	const SKDType* const target = skd_type_nonref(skd_llvmbc_operand_type(gen, inst, 0));
	const SKDBool unsized = skd_type_is_unsized(target);
	const SKDUint32 source = skd_llvmbc_lower(gen, unsized ? skd_type_elem(target) : target);
	const SKDUint32 lowered = skd_llvmbc_lower(gen, type);
	const SKDUint64 pointer = skd_llvmbc_value(gen, inst, 0);
	const SKDUint64 zero = unsized ? 0 : skd_llvmbc_i32(gen, 0);
	const SKDUint32 at = skd_ir_index(inst, 1);
	const SKDUint64 last = (SKDUint64)skd_type_length(target) - 1;
	const SKDBool past = skd_ir_is_literal_at(inst, 1) && !unsized && at > last;
	const SKDBool structured = target->kind == SKD_TYPE_KIND_STRUCT;
	const SKDUint32 bits = structured ? 32 : gen->target->index_bits;
	const SKDUint64 index = structured || past
		? skd_llvmbc_constant_int(gen, bits, SKD_MIN(at, last))
		: skd_llvmbc_index_value(gen, inst, 1, bits);
	SKDArray(SKDLLVMBCOperand, 5) list;
	skd_array_init(list);
	skd_array_push(list, skd_llvmbc_literal(1));
	skd_array_push(list, skd_llvmbc_literal((SKDUint64)source - 1));
	skd_array_push(list, skd_llvmbc_typed(gen, pointer));
	if (!unsized) {
		skd_array_push(list, skd_llvmbc_typed(gen, zero));
	}
	skd_array_push(list, skd_llvmbc_typed(gen, index));
	const SKDLLVMBCOperand* const operands = skd_array_begin(list);
	const SKDLength n_operands = skd_array_length(list);
	return skd_llvmbc_inst(gen, SKD_LLVMBC_GEP, lowered, operands, n_operands);
}

SKDBool skd_llvmbc_declares(const SKDLLVMBCGen* gen, SKDUint32 global) {
	return gen->variable_of[global] != 0;
}

const SKDIRFunction* skd_llvmbc_function(const SKDLLVMBCGen* gen) {
	return gen->base.function;
}

const SKDLLVMBCAddress* skd_llvmbc_address(const SKDLLVMBCGen* gen, const SKDIRInst* inst,
                                           SKDLength index)
{
	const SKDLLVMBCAddress* const address = &gen->addresses[skd_ir_index(inst, index)];
	return address->base ? address : SKD_NULLPTR;
}

SKDUint64 skd_llvmbc_index_add(SKDLLVMBCGen* gen, SKDUint64 dynamic, SKDUint64 constant) {
	const SKDUint32 bits = gen->target->index_bits;
	if (!dynamic) {
		return skd_llvmbc_constant_int(gen, bits, constant);
	} else if (constant == 0) {
		return dynamic;
	}
	return skd_llvmbc_op(gen, SKD_IR_IADD, dynamic, skd_llvmbc_constant_int(gen, bits, constant));
}

SKDUint64 skd_llvmbc_buffer_pointer(SKDLLVMBCGen* gen, const SKDLLVMBCAddress* address,
                                    SKDUint64 offset, SKDUint32 type)
{
	const SKDUint32 i8 = skd_llvmbc_int(gen, 8);
	const SKDUint32 from = skd_llvmbc_typeof(gen, address->base);
	const SKDUint32 space = gen->type_words[gen->types[from - 1].first + 1];
	const SKDUint32 to = skd_llvmbc_pointer(gen, type, space);
	SKDUint64 pointer = address->base;
	if (address->dynamic || offset != 0) {
		const SKDUint64 bytes = skd_llvmbc_index_add(gen, address->dynamic, offset);
		const SKDLLVMBCOperand list[4] = {
			skd_llvmbc_literal(1), skd_llvmbc_literal((SKDUint64)i8 - 1), skd_llvmbc_typed(gen, pointer),
			skd_llvmbc_typed(gen, bytes)
		};
		pointer = skd_llvmbc_inst(gen, SKD_LLVMBC_GEP, from, list, 4);
	}
	return to == from ? pointer : skd_llvmbc_bitcast(gen, pointer, to);
}

static SKDUint64 skd_llvmbc_min_align(SKDUint64 a, SKDUint64 b) {
	const SKDUint64 bits = a | b;
	return bits & (0 - bits);
}

static SKDUint64 skd_llvmbc_buffer_access(SKDLLVMBCGen* gen, const SKDIRInst* inst) {
	const SKDLLVMBCAddress from = gen->addresses[skd_ir_index(inst, 0)];
	SKDLLVMBCAddress* const to = &gen->addresses[skd_ir_result(inst)];
	const SKDType* const target = skd_type_nonref(skd_llvmbc_operand_type(gen, inst, 0));
	const SKDUint32 bits = gen->target->index_bits;
	*to = from;
	if (target->kind == SKD_TYPE_KIND_STRUCT) {
		to->offset += skd_layout_offset(target, skd_ir_index(inst, 1));
		return skd_llvmbc_constant_int(gen, bits, 0);
	}
	const SKDUint64 stride = skd_layout_stride(target);
	if (skd_ir_is_literal_at(inst, 1)) {
		to->offset += skd_ir_index(inst, 1) * stride;
		return skd_llvmbc_constant_int(gen, bits, 0);
	}
	const SKDUint64 element = skd_llvmbc_index_value(gen, inst, 1, bits);
	const SKDUint64 size = skd_llvmbc_constant_int(gen, bits, stride);
	const SKDUint64 scaled = skd_llvmbc_op(gen, SKD_IR_IMUL, element, size);
	to->dynamic = from.dynamic ? skd_llvmbc_op(gen, SKD_IR_IADD, from.dynamic, scaled) : scaled;
	to->align = skd_llvmbc_min_align(from.align, stride);
	return to->dynamic;
}

static SKDUint64 skd_llvmbc_load_or_store(SKDLLVMBCGen* gen, const SKDLLVMBCAddress* address,
                                          SKDUint64 offset, SKDUint32 lowered, SKDUint64 stored)
{
	const SKDUint64 pointer = skd_llvmbc_buffer_pointer(gen, address, offset, lowered);
	const SKDUint32 align = (SKDUint32)skd_llvmbc_min_align(offset, address->align);
	return stored
		? skd_llvmbc_store(gen, pointer, stored, align)
		: skd_llvmbc_load(gen, pointer, lowered, align);
}

static SKDUint64 skd_llvmbc_buffer(SKDLLVMBCGen* gen, const SKDLLVMBCAddress* address,
                                   SKDUint64 offset, const SKDType* type, SKDUint64 stored)
{
	const SKDLLVMBCLowerBuffer lower = gen->target->lower_buffer;
	const SKDBool structured = type->kind == SKD_TYPE_KIND_STRUCT;
	const SKDBool matrix = type->kind == SKD_TYPE_KIND_MATRIX;
	if (skd_type_is_handle(type) && !lower) {
		const SKDUint32 lowered = skd_llvmbc_lower(gen, type);
		if (!skd_type_is_sampled(type)) {
			return skd_llvmbc_load_or_store(gen, address, offset, lowered, stored);
		} else if (stored) {
			for (SKDUint32 i = 0; i < 2; i++) {
				const SKDUint32 part = skd_llvmbc_indexed_type(gen, lowered, i);
				const SKDUint64 handle = skd_llvmbc_extract_value(gen, part, stored, i);
				skd_llvmbc_load_or_store(gen, address, offset + 8 * i, part, handle);
			}
			return SKD_LLVMBC_NOTHING;
		}
		SKDUint64 pair = skd_llvmbc_constant_undef(gen, lowered);
		for (SKDUint32 i = 0; i < 2; i++) {
			const SKDUint32 part = skd_llvmbc_indexed_type(gen, lowered, i);
			const SKDUint64 handle = skd_llvmbc_load_or_store(gen, address, offset + 8 * i, part, 0);
			pair = skd_llvmbc_insert_value(gen, pair, handle, i);
		}
		return pair;
	} else if (skd_type_is_handle(type)) {
		const SKDUint32 lanes = skd_type_is_sampled(type) ? 4 : 2;
		return lower(gen->udata, address, offset, SKD_TYPE_U32_.scalar, lanes, stored);
	} else if (!structured && !matrix && !skd_type_elem(type)) {
		const SKDScalarType scalar = skd_type_scalar_of(type);
		const SKDBool logical = scalar.kind == SKD_SCALAR_KIND_BOOL;
		const SKDScalarType word = logical
			? skd_type_scalar_make(SKD_SCALAR_KIND_UINT, scalar.bits)
			: scalar;
		const SKDUint32 lanes = skd_type_lanes(type);
		const SKDUint32 memory = skd_llvmbc_vector(gen, lanes, skd_llvmbc_scalar(gen, word));
		const SKDUint64 value = logical && stored ? skd_llvmbc_zext(gen, stored, memory) : stored;
		const SKDUint64 words = lower
			? lower(gen->udata, address, offset, word, lanes, value)
			: skd_llvmbc_load_or_store(gen, address, offset, memory, value);
		return logical && !stored ? skd_llvmbc_is_not_null(gen, words) : words;
	}
	const SKDLength n_members = skd_type_length(type);
	if (stored) {
		for (SKDLength i = 0; i < n_members; i++) {
			const SKDType* const member = skd_type_member(type, i);
			const SKDUint64 at = offset + skd_layout_offset(type, i);
			const SKDUint32 lowered = skd_llvmbc_lower(gen, member);
			const SKDUint64 part = skd_llvmbc_extract_value(gen, lowered, stored, i);
			skd_llvmbc_buffer(gen, address, at, member, part);
		}
		return SKD_LLVMBC_NOTHING;
	}
	const SKDUint32 lowered = skd_llvmbc_lower(gen, type);
	const SKDBool split = skd_llvmbc_count_parts(gen, lowered) != 0;
	const SKDLength mark = skd_vec_length(gen->scratch);
	SKDUint64 aggregate = split ? 0 : skd_llvmbc_constant_undef(gen, lowered);
	for (SKDLength i = 0; i < n_members; i++) {
		const SKDType* const member = skd_type_member(type, i);
		const SKDUint64 at = offset + skd_layout_offset(type, i);
		const SKDUint64 value = skd_llvmbc_buffer(gen, address, at, member, 0);
		if (split) {
			skd_llvmbc_add(gen, value);
		} else {
			aggregate = skd_llvmbc_insert_value(gen, aggregate, value, i);
		}
	}
	return split ? skd_llvmbc_parts_from(gen, lowered, mark) : aggregate;
}

static SKDUint64 skd_llvmbc_part_pointer(SKDLLVMBCGen* gen, SKDUint64 pointer, SKDUint32 type,
                                         SKDUint64 index)
{
	const SKDLLVMBCRecord* const record = &gen->types[skd_llvmbc_typeof(gen, pointer) - 1];
	const SKDUint32 space = (SKDUint32)gen->type_words[record->first + 1];
	const SKDUint32 part = skd_llvmbc_pointer(gen, skd_llvmbc_indexed_type(gen, type, index), space);
	const SKDUint64 zero = skd_llvmbc_i32(gen, 0);
	const SKDUint64 member = skd_llvmbc_i32(gen, index);
	const SKDLLVMBCOperand list[5] = {
		skd_llvmbc_literal(1), skd_llvmbc_literal((SKDUint64)type - 1), skd_llvmbc_typed(gen, pointer),
		skd_llvmbc_typed(gen, zero), skd_llvmbc_typed(gen, member)
	};
	return skd_llvmbc_inst(gen, SKD_LLVMBC_GEP, part, list, 5);
}

SKDUint64 skd_llvmbc_load(SKDLLVMBCGen* gen, SKDUint64 pointer, SKDUint32 type, SKDUint32 align) {
	const SKDUint64 count = skd_llvmbc_count_parts(gen, type);
	const SKDLength mark = skd_vec_length(gen->scratch);
	const SKDLLVMBCOperand list[4] = {
		skd_llvmbc_typed(gen, pointer), skd_llvmbc_literal((SKDUint64)type - 1),
		skd_llvmbc_literal(skd_llvmbc_log(align) + 1), skd_llvmbc_literal(0)
	};
	if (count == 0) {
		return skd_llvmbc_inst(gen, SKD_LLVMBC_LOAD, type, list, 4);
	}
	for (SKDUint64 i = 0; i < count; i++) {
		const SKDUint64 at = skd_llvmbc_part_pointer(gen, pointer, type, i);
		const SKDUint32 part = skd_llvmbc_indexed_type(gen, type, i);
		skd_llvmbc_add(gen, skd_llvmbc_load(gen, at, part, i == 0 ? align : 1));
	}
	return skd_llvmbc_parts_from(gen, type, mark);
}

SKDUint64 skd_llvmbc_store(SKDLLVMBCGen* gen, SKDUint64 pointer, SKDUint64 value, SKDUint32 align) {
	const SKDUint32 type = skd_llvmbc_typeof(gen, value);
	const SKDLLVMBCOperand list[4] = {
		skd_llvmbc_typed(gen, pointer), skd_llvmbc_typed(gen, value),
		skd_llvmbc_literal(skd_llvmbc_log(align) + 1), skd_llvmbc_literal(0)
	};
	if (SKD_LLVMBC_KIND(value) != SKD_LLVMBC_REF_PARTS) {
		return skd_llvmbc_inst(gen, SKD_LLVMBC_STORE, 0, list, 4);
	}
	for (SKDUint64 n = skd_llvmbc_count_parts(gen, type), i = 0; i < n; i++) {
		const SKDUint64 at = skd_llvmbc_part_pointer(gen, pointer, type, i);
		const SKDUint32 part_type = skd_llvmbc_indexed_type(gen, type, i);
		const SKDUint64 part = skd_llvmbc_extract_value(gen, part_type, value, i);
		skd_llvmbc_store(gen, at, part, i == 0 ? align : 1);
	}
	return SKD_LLVMBC_NOTHING;
}

SKDUint64 skd_llvmbc_alloca(SKDLLVMBCGen* gen, SKDUint32 allocated, SKDUint32 align) {
	const SKDUint32 count = skd_llvmbc_int(gen, 32);
	const SKDUint64 one = skd_llvmbc_i32(gen, 1);
	const SKDLLVMBCOperand list[4] = {
		skd_llvmbc_literal((SKDUint64)allocated - 1), skd_llvmbc_literal((SKDUint64)count - 1),
		skd_llvmbc_operand(one, 0, SKD_LLVMBC_ABSOLUTE),
		skd_llvmbc_literal(1u << 6 | (skd_llvmbc_log(align) + 1))
	};
	SKDLLVMBCRecord record = { SKD_LLVMBC_ALLOCA, skd_llvmbc_pointer(gen, allocated, 0), 0, 0 };
	skd_llvmbc_copy_operands(gen, &record, list, 4);
	skd_vec_push(gen->base.ctx, gen->locals, record);
	return SKD_LLVMBC_REF(SKD_LLVMBC_REF_LOCAL, skd_vec_length(gen->locals) - 1);
}

SKDUint64 skd_llvmbc_local(SKDLLVMBCGen* gen, const SKDType* target) {
	const SKDUint32 allocated = skd_llvmbc_lower(gen, target);
	return skd_llvmbc_alloca(gen, allocated, skd_type_natural(target));
}

// extract and insert at a literal index within the aggregate use the index in the record. Vectors
// can also be indexed by a value or a literal past the end. Other types spill.
static SKDUint64 skd_llvmbc_member(SKDLLVMBCGen* gen, const SKDIRInst* inst, const SKDType* type,
                                   SKDBool insert)
{
	const SKDLength last = skd_slice_length(skd_ir_operands(inst)) - 1;
	const SKDUint32 index = skd_ir_index(inst, last);
	const SKDBool literal = skd_ir_is_literal_at(inst, last);
	const SKDBool vector = skd_llvmbc_operand_type(gen, inst, 0)->kind == SKD_TYPE_KIND_VECTOR;
	const SKDUint32 lowered = skd_llvmbc_lower(gen, type);
	const SKDUint64 aggregate = skd_llvmbc_value(gen, inst, 0);
	if (!insert && !vector) {
		return skd_llvmbc_extract_value(gen, lowered, aggregate, index);
	} else if (!insert) {
		const SKDUint64 lane = literal ? skd_llvmbc_i32(gen, index) : gen->values[index];
		return skd_llvmbc_extract_element_at(gen, lowered, aggregate, lane);
	}
	const SKDUint64 value = skd_llvmbc_value(gen, inst, 1);
	if (!vector) {
		return skd_llvmbc_insert_value(gen, aggregate, value, index);
	}
	const SKDUint64 lane = literal ? skd_llvmbc_i32(gen, index) : gen->values[index];
	const SKDLLVMBCOperand list[3] = {
		skd_llvmbc_typed(gen, aggregate), skd_llvmbc_relative(value), skd_llvmbc_typed(gen, lane)
	};
	return skd_llvmbc_inst(gen, SKD_LLVMBC_INSERTELT, lowered, list, 3);
}

static void skd_llvmbc_append_number(SKDLLVMBCGen* gen, SKDUint32 number) {
	SKDArray(SKDUint8, 10) digits;
	skd_array_init(digits);
	do {
		skd_array_push(digits, (SKDUint8)('0' + number % 10));
		number /= 10;
	} while (number != 0);
	while (skd_array_length(digits) != 0) {
		skd_vec_push(gen->base.ctx, gen->names, skd_array_pop(digits));
	}
}

static SKDUint64 skd_llvmbc_initializer(SKDLLVMBCGen* gen, const SKDType* type,
                                        const SKDUint64* data, SKDLength* at)
{
	const SKDType* const underlying = skd_type_underlying(type);
	const SKDLength mark = skd_llvmbc_mark(gen);
	if (underlying->kind == SKD_TYPE_KIND_SCALAR) {
		return skd_llvmbc_number(gen, true, skd_type_scalar_of(underlying), data[(*at)++]);
	}
	for (SKDLength n = skd_type_length(underlying), i = 0; i < n; i++) {
		skd_llvmbc_add(gen, skd_llvmbc_initializer(gen, skd_type_member(underlying, i), data, at));
	}
	const SKDUint32 lowered = skd_llvmbc_lower(gen, underlying);
	const SKDLLVMBCValues members = { gen->scratch + mark, skd_llvmbc_mark(gen) - mark };
	const SKDUint64 aggregate = skd_llvmbc_aggregate(gen, true, lowered, members);
	skd_vec_resize(gen->base.ctx, gen->scratch, mark);
	return aggregate;
}

static SKDUint64 skd_llvmbc_variable(SKDLLVMBCGen* gen, SKDUint32 index, const SKDType* type) {
	SKDContext* const ctx = gen->base.ctx;
	const SKDIRGlobal* const global = skd_slice_load(gen->base.module->globals, index);
	const SKDType* const target = skd_type_nonref(type);
	SKDLLVMBCVariable variable;
	SKDLength at = 0;
	if (gen->variable_of[index]) {
		return gen->variable_of[index];
	}
	variable.type = skd_llvmbc_lower(gen, target);
	variable.constant = global->storage == SKD_IR_STORAGE_CONSTANT;
	variable.initializer = variable.constant
		? skd_llvmbc_initializer(gen, target, skd_slice_data(global->data), &at)
		: skd_llvmbc_constant(gen, true, variable.type, SKD_LLVMBC_UNDEF, SKD_NULLPTR, 0);
	variable.name = skd_vec_length(gen->names);
	const SKDString name = global->symbol.name;
	skd_llvmbc_append(gen, names, skd_slice_data(name), skd_string_length(name));
	skd_vec_push(ctx, gen->names, '.');
	skd_vec_push(ctx, gen->names, 'v');
	skd_llvmbc_append_number(gen, index);
	variable.length = skd_vec_length(gen->names) - variable.name;
	variable.pointer = skd_llvmbc_lower(gen, type);
	variable.space = gen->target->address_spaces[skd_type_ref_space(type)];
	variable.align = skd_type_natural(target);
	skd_vec_push(ctx, gen->variables, variable);
	const SKDLength last = skd_vec_length(gen->variables) - 1;
	gen->variable_of[index] = SKD_LLVMBC_REF(SKD_LLVMBC_REF_VARIABLE, last);
	return gen->variable_of[index];
}

static SKDBool skd_llvmbc_hidden_equal(const void* udata, SKDUint32 index, const void* key) {
	const SKDLLVMBCGen* const gen = (const SKDLLVMBCGen*)udata;
	return index >= gen->body.hidden.first && gen->hidden[index].key == *(const SKDUint64*)key;
}

// Context parameters and bound globals come from the target in the entry. Targets that thread them
// get them as hidden parameters everywhere else.
static SKDUint64 skd_llvmbc_outer(SKDLLVMBCGen* gen, SKDUint64 key, const SKDType* type,
                                  SKDIRValue value)
{
	const SKDBool global = key >= SKD_IR_CONTEXT_COUNT;
	const SKDUint32 index = (SKDUint32)(key - SKD_IR_CONTEXT_COUNT);
	const SKDBool main = gen->base.function == gen->base.entry;
	const SKDUint64 flags = gen->target->flags;
	if (global && skd_slice_load(gen->base.module->globals, index)->storage != SKD_IR_STORAGE_BOUND) {
		return skd_llvmbc_variable(gen, index, type);
	} else if (global && (main || !(flags & SKD_LLVMBC_HIDDEN_GLOBALS))) {
		return gen->target->bind(gen->udata, index, type, value);
	} else if (!global && (main || !(flags & SKD_LLVMBC_HIDDEN_CONTEXTS))) {
		const SKDIRBinding context = { (SKDUint32)key, SKD_IR_BIND_CONTEXT, 0, 0, 0 };
		return gen->target->lower_argument(gen->udata, context, type, value);
	}
	const SKDUint64 name = skd_hash_u64(skd_hash_u64(SKD_HASH_SEED, gen->body.hidden.first), key);
	SKDUint32 found = 0;
	if (skd_table_find(&gen->hidden_ids, name, skd_llvmbc_hidden_equal, gen, &key, &found)) {
		return gen->hidden[found].value;
	}
	const SKDUint64 argument = skd_llvmbc_argument(gen, skd_llvmbc_lower(gen, type));
	const SKDLLVMBCHidden hidden = { key, type, argument };
	skd_table_insert(gen->base.ctx, &gen->hidden_ids, name, skd_vec_length(gen->hidden));
	skd_vec_push(gen->base.ctx, gen->hidden, hidden);
	return hidden.value;
}

static SKDUint64 skd_llvmbc_global(SKDLLVMBCGen* gen, SKDUint32 global, const SKDType* type,
                                   SKDIRValue value)
{
	const SKDUint64 bound = skd_llvmbc_outer(gen, SKD_IR_CONTEXT_COUNT + global, type, value);
	const SKDIRBinding binding = skd_slice_load(gen->base.module->globals, global)->binding;
	const SKDIRBind kind = (SKDIRBind)binding.kind;
	const SKDBool immediate = kind == SKD_IR_BIND_IMMEDIATE;
	if (kind != SKD_IR_BIND_STORAGE && kind != SKD_IR_BIND_CONSTANT && !immediate) {
		return bound;
	}
	const SKDType* const target = skd_type_nonref(type);
	const SKDType* const held = skd_type_is_unsized(target) ? skd_type_elem(target) : target;
	SKDLLVMBCAddress* const address = &gen->addresses[value];
	address->base = bound;
	address->global = global;
	address->offset = immediate ? binding.number : 0;
	address->align = skd_type_align(held);
	return bound;
}

static SKDUint64 skd_llvmbc_workgroup_size(SKDLLVMBCGen* gen, const SKDType* type) {
	SKDUint64 lanes[3];
	for (SKDLength i = 0; i < 3; i++) {
		lanes[i] = skd_llvmbc_constant_int(gen, 32, gen->base.entry->workgroup[i]);
	}
	const SKDLLVMBCValues values = { lanes, 3 };
	return skd_llvmbc_constant_aggregate(gen, skd_llvmbc_lower(gen, type), values);
}

static SKDUint64 skd_llvmbc_call(SKDLLVMBCGen* gen, SKDUint64 callee, SKDLLVMBCValues args) {
	const SKDLLVMBCFunction* const fn = &gen->functions[SKD_LLVMBC_INDEX(callee)];
	const SKDLLVMBCOperand operands[4] = {
		skd_llvmbc_literal(0), skd_llvmbc_literal(1u << 15),
		skd_llvmbc_literal((SKDUint64)fn->type - 1), skd_llvmbc_relative(callee)
	};
	skd_vec_clear(gen->incoming);
	skd_llvmbc_append(gen, incoming, operands, 4);
	for skd_slice_each(const SKDUint64, elem, args) {
		skd_vec_push(gen->base.ctx, gen->incoming, skd_llvmbc_relative(*elem));
	}
	const SKDLength count = skd_vec_length(gen->incoming);
	return skd_llvmbc_inst(gen, SKD_LLVMBC_CALL, fn->result, gen->incoming, count);
}

// Calls pass the arguments and then the hidden parameters of the callee. Results of a tuple are
// taken out of the struct returned.
static SKDUint64 skd_llvmbc_translate_call(SKDLLVMBCGen* gen, const SKDIRInst* inst) {
	const SKDUint64 callee = gen->function_of[skd_ir_index(inst, 0)];
	const SKDLLVMBCFunction fn = gen->functions[SKD_LLVMBC_INDEX(callee)];
	const SKDLLVMBCRange hidden = gen->bodies[fn.body - 1].hidden;
	const SKDIRValue result = skd_ir_result(inst);
	const SKDUint32 results = skd_ir_result_count(gen->base.module, gen->base.function, inst);
	const SKDLength mark = skd_llvmbc_mark(gen);
	for (SKDLength n = skd_slice_length(skd_ir_operands(inst)), i = 1; i < n; i++) {
		skd_llvmbc_add(gen, skd_llvmbc_value(gen, inst, i));
	}
	for (SKDLength i = 0; i < hidden.count; i++) {
		const SKDLLVMBCHidden outer = gen->hidden[hidden.first + i];
		skd_llvmbc_add(gen, skd_llvmbc_outer(gen, outer.key, outer.type, SKD_IR_VALUE_NONE));
	}
	const SKDLLVMBCValues args = { gen->scratch + mark, skd_vec_length(gen->scratch) - mark };
	const SKDUint64 call = skd_llvmbc_call(gen, callee, args);
	skd_vec_resize(gen->base.ctx, gen->scratch, mark);
	if (results <= 1) {
		return call;
	}
	for (SKDUint32 i = 0; i < results; i++) {
		const SKDType* const type = skd_ir_value_type(gen->base.function, result + i);
		gen->values[result + i] = skd_llvmbc_extract_value(gen, skd_llvmbc_lower(gen, type), call, i);
	}
	return gen->values[result];
}

static SKDUint64 skd_llvmbc_translate_op(SKDLLVMBCGen* gen, const SKDIRInst* inst) {
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDIRValue result = skd_ir_result(inst);
	const SKDType* const type = skd_ir_value_type(gen->base.function, result);
	const SKDUint64 value = gen->target->translate(gen->udata, inst);
	if (value) {
		return value;
	} else if (SKD_LLVMBC_CODES[opcode] != SKD_LLVMBC_OP_NONE) {
		return skd_llvmbc_operation(gen, inst, type, SKD_LLVMBC_CODES[opcode]);
	}
	switch (opcode) {
	case SKD_IR_TEXEL: return SKD_LLVMBC_NOTHING;
	case SKD_IR_UNDEF: {
		const SKDUint32 lowered = skd_llvmbc_lower(gen, type);
		const SKDUint32 code = gen->target->flags & SKD_LLVMBC_ZERO_UNDEF
			? SKD_LLVMBC_NULL
			: SKD_LLVMBC_UNDEF;
		return skd_llvmbc_special(gen, lowered, code);
	}
	case SKD_IR_INPUT: {
		const SKDUint32 context = skd_ir_index(inst, 0);
		return context == SKD_IR_CONTEXT_WORKGROUPSIZE
			? skd_llvmbc_workgroup_size(gen, type)
			: skd_llvmbc_outer(gen, context, type, result);
	}
	case SKD_IR_GLOBAL: return skd_llvmbc_global(gen, skd_ir_index(inst, 0), type, result);
	case SKD_IR_CALL: return skd_llvmbc_translate_call(gen, inst);
	case SKD_IR_SELECT: {
		const SKDUint32 lowered = skd_llvmbc_lower(gen, type);
		const SKDUint32 lanes = skd_type_lanes(type);
		const SKDUint64 condition = skd_llvmbc_value(gen, inst, 0);
		const SKDUint64 yes = skd_llvmbc_splat(gen, skd_llvmbc_value(gen, inst, 1), lowered, lanes);
		const SKDUint64 no = skd_llvmbc_splat(gen, skd_llvmbc_value(gen, inst, 2), lowered, lanes);
		return skd_llvmbc_select(gen, lowered, condition, yes, no);
	}
	case SKD_IR_CONVERT: return skd_llvmbc_convert(gen, inst, type);
	case SKD_IR_FCANONICALIZE: return skd_llvmbc_value(gen, inst, 0);
	case SKD_IR_BITCAST: {
		const SKDUint64 value = skd_llvmbc_value(gen, inst, 1);
		return skd_llvmbc_cast(gen, value, skd_llvmbc_lower(gen, type), SKD_LLVMBC_BITCAST);
	}
	case SKD_IR_CONSTRUCT: return skd_llvmbc_construct(gen, inst, type);
	case SKD_IR_EXTRACT: return skd_llvmbc_member(gen, inst, type, false);
	case SKD_IR_INSERT: return skd_llvmbc_member(gen, inst, type, true);
	case SKD_IR_SHUFFLE: return skd_llvmbc_shuffle(gen, inst, type);
	case SKD_IR_ALLOCA: return skd_llvmbc_local(gen, skd_type_nonref(type));
	case SKD_IR_ACCESS:
		return skd_llvmbc_address(gen, inst, 0)
			? skd_llvmbc_buffer_access(gen, inst)
			: skd_llvmbc_access(gen, inst, type);
	case SKD_IR_LOAD: case SKD_IR_STORE: {
		const SKDLLVMBCAddress* const address = skd_llvmbc_address(gen, inst, 0);
		const SKDType* const pointee = skd_type_nonref(skd_llvmbc_operand_type(gen, inst, 0));
		if (address) {
			const SKDUint64 stored = opcode == SKD_IR_STORE ? skd_llvmbc_value(gen, inst, 1) : 0;
			return skd_llvmbc_buffer(gen, address, address->offset, pointee, stored);
		}
		const SKDUint32 align = skd_type_natural(pointee);
		const SKDUint64 pointer = skd_llvmbc_value(gen, inst, 0);
		if (opcode == SKD_IR_LOAD) {
			return skd_llvmbc_load(gen, pointer, skd_llvmbc_lower(gen, type), align);
		}
		return skd_llvmbc_store(gen, pointer, skd_llvmbc_value(gen, inst, 1), align);
	}
	case SKD_IR_RETURN: {
		const SKDLength count = skd_slice_length(skd_ir_operands(inst));
		if (count == 0) {
			return skd_llvmbc_ret_void(gen);
		} else if (gen->base.function == gen->base.entry) {
			return gen->target->lower_return(gen->udata, inst);
		} else if (count == 1) {
			return skd_llvmbc_ret(gen, skd_llvmbc_value(gen, inst, 0));
		}
		const SKDUint32 tuple = skd_llvmbc_lower(gen, skd_type_result(gen->base.function->symbol.type));
		SKDUint64 aggregate = skd_llvmbc_constant_undef(gen, tuple);
		for (SKDLength i = 0; i < count; i++) {
			aggregate = skd_llvmbc_insert_value(gen, aggregate, skd_llvmbc_value(gen, inst, i), i);
		}
		return skd_llvmbc_ret(gen, aggregate);
	}
	case SKD_IR_ISNAN: case SKD_IR_ISINF: case SKD_IR_ISFINITE: case SKD_IR_ISNORMAL:
		return skd_llvmbc_classify(gen, inst);
	default: {
		const SKDString name = SKD_IR_OPCODES[opcode].name;
		return skd_llvmbc_fail(gen, "the {} target does not have '{}'", gen->target->name, name);
	}
	}
}

static SKDUint32 skd_llvmbc_label(SKDLLVMBCGen* gen) {
	const SKDUint32 label = (SKDUint32)skd_vec_length(gen->labels);
	skd_vec_push(gen->base.ctx, gen->labels, 0xffffffffu);
	return label;
}

static void skd_llvmbc_emit_block(SKDLLVMBCGen* gen, SKDUint32 label) {
	gen->labels[label] = gen->body.blocks++;
	gen->label = label;
}

static void skd_llvmbc_branch(SKDLLVMBCGen* gen, SKDUint32 label) {
	const SKDLLVMBCOperand target = skd_llvmbc_operand(label, 0, SKD_LLVMBC_BLOCK);
	skd_llvmbc_inst(gen, SKD_LLVMBC_BR, 0, &target, 1);
}

static SKDUint64 skd_llvmbc_phi_part(SKDLLVMBCGen* gen, const SKDIRInst* inst,
                                     const SKDUint32* labels, SKDLength count, SKDUint32 lowered,
                                     SKDUint64 index)
{
	SKDContext* const ctx = gen->base.ctx;
	skd_vec_clear(gen->incoming);
	skd_vec_push(ctx, gen->incoming, skd_llvmbc_literal(lowered - 1));
	for (SKDLength i = 0; i < count; i++) {
		if (labels[i] == 0) {
			continue;
		}
		const SKDUint64 value = skd_llvmbc_value(gen, inst, i);
		const SKDUint64 incoming = index == ~0ull
			? value
			: skd_llvmbc_extract_value(gen, lowered, value, index);
		skd_vec_push(ctx, gen->incoming, skd_llvmbc_operand(incoming, 0, SKD_LLVMBC_SIGNED));
		skd_vec_push(ctx, gen->incoming, skd_llvmbc_operand(labels[i], 0, SKD_LLVMBC_BLOCK));
	}
	const SKDLength operands = skd_vec_length(gen->incoming);
	return skd_llvmbc_inst(gen, SKD_LLVMBC_PHI, lowered, gen->incoming, operands);
}

// PHI with a value for each edge that has a label. Undef for edges without labels.
static SKDUint64 skd_llvmbc_phi(SKDLLVMBCGen* gen, const SKDIRInst* inst, const SKDUint32* labels,
                                SKDLength count)
{
	const SKDUint32 lowered = skd_llvmbc_lower(gen, skd_llvmbc_result_type(gen, inst));
	const SKDUint64 parts = skd_llvmbc_count_parts(gen, lowered);
	const SKDLength mark = skd_vec_length(gen->scratch);
	if (parts == 0) {
		return skd_llvmbc_phi_part(gen, inst, labels, count, lowered, ~0ull);
	}
	for (SKDUint64 i = 0; i < parts; i++) {
		const SKDUint32 part = skd_llvmbc_indexed_type(gen, lowered, i);
		if (skd_llvmbc_count_parts(gen, part) != 0) {
			return skd_llvmbc_fail(gen, "the {} target cannot join nested structs and arrays yet",
				gen->target->name);
		}
		skd_llvmbc_add(gen, skd_llvmbc_phi_part(gen, inst, labels, count, part, i));
	}
	return skd_llvmbc_parts_from(gen, lowered, mark);
}

static void skd_llvmbc_translate_block(SKDLLVMBCGen* gen, const SKDIRBlock* block, SKDLength from);

// if c, a, b -> br c, a, b. The merge block starts only when an arm yields.
static void skd_llvmbc_if(SKDLLVMBCGen* gen, const SKDIRInst* inst) {
	const SKDUint64 condition = skd_llvmbc_value(gen, inst, 0);
	const SKDLLVMBCIf open = { skd_llvmbc_label(gen), { 0, 0 }, 0 };
	const SKDUint32 yes = skd_llvmbc_label(gen);
	const SKDUint32 starts[2] = { yes, skd_llvmbc_label(gen) };
	const SKDLLVMBCOperand list[3] = {
		skd_llvmbc_operand(starts[0], 0, SKD_LLVMBC_BLOCK),
		skd_llvmbc_operand(starts[1], 0, SKD_LLVMBC_BLOCK), skd_llvmbc_relative(condition)
	};
	skd_llvmbc_inst(gen, SKD_LLVMBC_BR, 0, list, 3);
	skd_vec_push(gen->base.ctx, gen->ifs, open);
	for (SKDUint32 i = 0; i < 2; i++) {
		skd_vec_last(gen->ifs).arm = i;
		skd_llvmbc_emit_block(gen, starts[i]);
		skd_llvmbc_translate_block(gen, skd_ir_block(gen->base.function, inst, i), 0);
	}
	gen->last_if = skd_vec_pop(gen->ifs);
	if (gen->last_if.labels[0] || gen->last_if.labels[1]) {
		skd_llvmbc_emit_block(gen, gen->last_if.merge);
	}
}

// PHIs at the top of a loop body go in the header and have a value from before the loop and one
// from every continue. Continues branch straight back to the header. Incoming edges are filled in
// after the body.
static void skd_llvmbc_loop(SKDLLVMBCGen* gen, const SKDIRInst* inst) {
	SKDContext* const ctx = gen->base.ctx;
	const SKDIRBlock* const body = skd_ir_block(gen->base.function, inst, 0);
	const SKDLength phis = skd_ir_count_phis(body, 0);
	const SKDUint32 before = gen->label;
	SKDLLVMBCLoop loop;
	loop.header = skd_llvmbc_label(gen);
	loop.exit = skd_llvmbc_label(gen);
	loop.continues = skd_vec_length(gen->edges);
	loop.breaks = loop.continues + body->continues;
	skd_vec_resize(ctx, gen->edges, loop.breaks + body->breaks);
	skd_llvmbc_branch(gen, loop.header);
	skd_llvmbc_emit_block(gen, loop.header);
	const SKDLength first = skd_vec_length(gen->insts);
	for (SKDLength i = 0; i < phis; i++) {
		const SKDIRInst* const phi = skd_slice_addr(body->insts, i)->inst;
		const SKDIRValue result = skd_ir_result(phi);
		const SKDLLVMBCOperand empty = skd_llvmbc_literal(0);
		const SKDUint32 lowered = skd_llvmbc_lower(gen, skd_ir_value_type(gen->base.function, result));
		if (skd_llvmbc_count_parts(gen, lowered) != 0) {
			skd_llvmbc_fail(gen, "the {} target cannot carry structs and arrays around a loop yet",
				gen->target->name);
		}
		gen->values[result] = skd_llvmbc_phi(gen, phi, &before, 1);
		for (SKDLength m = body->continues, j = 0; j < m; j++) {
			skd_vec_push(ctx, gen->inst_operands, empty);
			skd_vec_push(ctx, gen->inst_operands, empty);
		}
	}
	skd_vec_push(ctx, gen->loops, loop);
	skd_llvmbc_translate_block(gen, body, phis);
	gen->last_loop = skd_vec_pop(gen->loops);
	for (SKDLength i = 0; i < phis; i++) {
		const SKDIRInst* const phi = skd_slice_addr(body->insts, i)->inst;
		SKDLLVMBCRecord* const record = &gen->insts[first + i];
		SKDLength count = 3;
		for (SKDLength m = body->continues, j = 0; j < m; j++) {
			const SKDUint32 label = gen->edges[loop.continues + j];
			if (label == 0) {
				continue;
			}
			const SKDUint64 value = skd_llvmbc_value(gen, phi, 1 + j);
			gen->inst_operands[record->first + count++] = skd_llvmbc_operand(value, 0, SKD_LLVMBC_SIGNED);
			gen->inst_operands[record->first + count++] = skd_llvmbc_operand(label, 0, SKD_LLVMBC_BLOCK);
		}
		record->count = count;
	}
	if (skd_ir_falls_through(gen->base.function, inst)) {
		skd_llvmbc_emit_block(gen, loop.exit);
	}
}

static SKDBool skd_llvmbc_is_split(const SKDLLVMBCGen* gen, const SKDIRInst* inst) {
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	if (gen->target->flags & SKD_LLVMBC_SPLIT_AGGREGATES) {
		return true;
	} else if (opcode != SKD_IR_LOAD && opcode != SKD_IR_STORE) {
		return false;
	}
	return skd_llvmbc_in_buffer(skd_llvmbc_operand_type(gen, inst, 0));
}

static void skd_llvmbc_count_split(SKDLLVMBCGen* gen, const SKDIRInst* inst) {
	if (!skd_llvmbc_is_split(gen, inst)) {
		return;
	}
	const SKDType* const type = skd_ir_opcode(inst) == SKD_IR_STORE
		? skd_llvmbc_operand_type(gen, inst, 1)
		: skd_llvmbc_result_type(gen, inst);
	const SKDTypeKind kind = type ? skd_type_kind(type) : SKD_TYPE_KIND_SCALAR;
	const SKDBool aggregate = kind == SKD_TYPE_KIND_STRUCT || kind == SKD_TYPE_KIND_ARRAY
		|| kind == SKD_TYPE_KIND_TABLE;
	const SKDUint64 parts = aggregate ? skd_type_nodes(type) : 0;
	if (parts > SKD_CONST_LIMIT - gen->n_parts) {
		skd_llvmbc_fail(gen, "structs and arrays in this module need more than {} parts in {}",
			(SKDUint64)SKD_CONST_LIMIT, gen->target->name);
	}
	gen->n_parts += parts;
}

// PHIs after an if have a value from each arm that yields. PHIs after a loop have one from each
// break.
static void skd_llvmbc_translate_inst(SKDLLVMBCGen* gen, const SKDIRInst* inst, SKDIROpcode after) {
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDIRValue result = skd_ir_result(inst);
	skd_llvmbc_count_split(gen, inst);
	if (opcode == SKD_IR_PHI) {
		const SKDUint32* const labels = after == SKD_IR_IF
			? gen->last_if.labels
			: gen->edges + gen->last_loop.breaks;
		const SKDLength count = skd_slice_length(skd_ir_operands(inst));
		gen->values[result] = skd_llvmbc_phi(gen, inst, labels, count);
	} else if (opcode == SKD_IR_IF) {
		skd_llvmbc_if(gen, inst);
	} else if (opcode == SKD_IR_LOOP) {
		skd_llvmbc_loop(gen, inst);
	} else if (opcode == SKD_IR_YIELD) {
		SKDLLVMBCIf* const open = &skd_vec_last(gen->ifs);
		open->labels[open->arm] = gen->label;
		skd_llvmbc_branch(gen, open->merge);
	} else if (opcode == SKD_IR_BREAK) {
		const SKDLLVMBCLoop loop = skd_vec_last(gen->loops);
		gen->edges[loop.breaks + skd_ir_index(inst, 0)] = gen->label;
		skd_llvmbc_branch(gen, loop.exit);
	} else if (opcode == SKD_IR_CONTINUE) {
		const SKDLLVMBCLoop loop = skd_vec_last(gen->loops);
		gen->edges[loop.continues + skd_ir_index(inst, 0)] = gen->label;
		skd_llvmbc_branch(gen, loop.header);
	} else if (opcode != SKD_IR_NOP && opcode != SKD_IR_BR) {
		const SKDUint64 value = skd_llvmbc_translate_op(gen, inst);
		if (result != SKD_IR_VALUE_NONE) {
			gen->values[result] = value;
		}
	}
}

static void skd_llvmbc_translate_block(SKDLLVMBCGen* gen, const SKDIRBlock* block, SKDLength from) {
	for (; block; block = skd_ir_next(gen->base.function, block), from = 0) {
		const SKDUint32 fast = skd_gen_math(gen->base.options, block->fast);
		SKDUint64 flags = 0;
		SKDIROpcode after = SKD_IR_NOP;
		for (SKDUint32 i = 0; i < SKD_IR_FAST_COUNT; i++) {
			flags |= fast >> i & 1 ? SKD_LLVMBC_FAST[i][gen->target->version] : 0;
		}
		for (SKDLength n = skd_slice_length(block->insts), i = from; i < n; i++) {
			const SKDIRInst* const inst = skd_slice_addr(block->insts, i)->inst;
			const SKDIROpcode opcode = skd_ir_opcode(inst);
			const SKDBool strict = skd_ir_is_invariant(&gen->invariant, skd_ir_result(inst));
			gen->fast = strict ? 0 : flags;
			gen->math = strict ? 0 : fast;
			skd_llvmbc_translate_inst(gen, inst, after);
			after = opcode == SKD_IR_IF || opcode == SKD_IR_LOOP
				? opcode
				: (opcode == SKD_IR_PHI ? after : SKD_IR_NOP);
		}
	}
}

static SKDUint32 skd_llvmbc_signature(SKDLLVMBCGen* gen, SKDUint32 result, const SKDUint32* args,
                                      SKDLength count)
{
	const SKDLength mark = skd_vec_length(gen->scratch);
	skd_llvmbc_add(gen, 0);
	skd_llvmbc_add(gen, (SKDUint64)result - 1);
	for (SKDLength i = 0; i < count; i++) {
		skd_llvmbc_add(gen, (SKDUint64)args[i] - 1);
	}
	return skd_llvmbc_type_from(gen, SKD_LLVMBC_FUNCTYPE, mark);
}

#define SKD_LLVMBC_RANGES(X) X(params) X(constants) X(locals) X(insts) X(results) X(hidden)
#define SKD_LLVMBC_OPEN(name) gen->body.name.first = skd_vec_length(gen->name);
#define SKD_LLVMBC_CLOSE(name) \
	gen->body.name.count = skd_vec_length(gen->name) - gen->body.name.first;

static const SKDUint32 SKD_LLVMBC_INLINES[] = {
#define SKD(name, text, spirv, llvm) SKD_LLVMBC_##llvm,
#include "tab/ir_inline.inl"
};

// Functions other than the entry are internal, named by their overload, and return their result
// as is.
static void skd_llvmbc_define(SKDLLVMBCGen* gen, SKDUint32 index) {
	SKDContext* const ctx = gen->base.ctx;
	const SKDIRFunction* const fn = gen->base.function;
	const SKDType* const result = skd_type_result(fn->symbol.type);
	const SKDBool none = skd_type_is_void(result);
	const SKDUint32 lowered = skd_llvmbc_lower(gen, result);
	const SKDUint32* const args = gen->params + gen->body.params.first;
	const SKDUint32 type = skd_llvmbc_signature(gen, lowered, args, gen->body.params.count);
	const SKDUint32 body = (SKDUint32)skd_vec_length(gen->bodies);
	SKDLLVMBCFunction function = { skd_vec_length(gen->names), 0, type, none ? 0 : lowered, 0, body };
	function.attributes = SKD_LLVMBC_INLINES[fn->inlining];
	const SKDString name = fn->symbol.name;
	skd_llvmbc_append(gen, names, skd_slice_data(name), skd_string_length(name));
	if (fn->symbol.overload != 0) {
		skd_vec_push(ctx, gen->names, '.');
		skd_llvmbc_append_number(gen, fn->symbol.overload);
	}
	function.length = skd_vec_length(gen->names) - function.name;
	gen->function_of[index] = SKD_LLVMBC_REF(SKD_LLVMBC_REF_FUNCTION, skd_vec_length(gen->functions));
	skd_vec_push(ctx, gen->functions, function);
}

static void skd_llvmbc_translate_function(SKDLLVMBCGen* gen, SKDUint32 index, SKDUint32 result) {
	SKDContext* const ctx = gen->base.ctx;
	const SKDIRFunction* const fn = skd_slice_load(gen->base.module->functions, index);
	const SKDTypes params = skd_type_params(fn->symbol.type);
	const SKDLength values = skd_slice_length(fn->values);
	gen->base.function = fn;
	gen->invariant = skd_ir_invariant_values(fn, ctx);
	gen->body.blocks = 0;
	SKD_LLVMBC_RANGES(SKD_LLVMBC_OPEN)
	skd_vec_resize(ctx, gen->values, values);
	skd_vec_resize(ctx, gen->addresses, values);
	skd_memory_fill(gen->addresses, 0, sizeof *gen->addresses * values);
	if (gen->target->prepare) {
		gen->target->prepare(gen->udata, fn);
	}
	const SKDUint32 label = skd_llvmbc_label(gen);
	const SKDBool main = fn == gen->base.entry;
	for skd_slice_enumerate(i, params) {
		const SKDIRValue value = skd_slice_load(fn->args, i);
		const SKDType* const param = skd_slice_load(params, i);
		if (main) {
			const SKDIRBinding input = skd_slice_load(fn->inputs, i);
			gen->values[value] = gen->target->lower_argument(gen->udata, input, param, value);
		} else {
			gen->values[value] = skd_llvmbc_argument(gen, skd_llvmbc_lower(gen, param));
		}
	}
	skd_llvmbc_emit_block(gen, label);
	skd_llvmbc_translate_block(gen, skd_ir_body(fn), 0);
	skd_release_scratch_bitset(ctx, &gen->invariant);
	SKD_LLVMBC_RANGES(SKD_LLVMBC_CLOSE)
	skd_vec_push(ctx, gen->bodies, gen->body);
	if (main) {
		const SKDUint32* const args = gen->params + gen->body.params.first;
		gen->functions[0].type = skd_llvmbc_signature(gen, result, args, gen->body.params.count);
		gen->functions[0].body = (SKDUint32)skd_vec_length(gen->bodies);
	} else {
		skd_llvmbc_define(gen, index);
	}
}

#undef SKD_LLVMBC_CLOSE
#undef SKD_LLVMBC_OPEN
#undef SKD_LLVMBC_RANGES

static SKDString skd_llvmbc_string_text(const SKDLLVMBCGen* gen, SKDLength index) {
	const SKDLength start = gen->strings[index];
	return skd_string_make(gen->text + start, gen->strings[index + 1] - start);
}

static SKDBool skd_llvmbc_string_equal(const void* udata, SKDUint32 index, const void* key) {
	(void)key;
	const SKDLLVMBCLookup* const lookup = (const SKDLLVMBCLookup*)udata;
	return skd_string_equal(skd_llvmbc_string_text(lookup->gen, index), lookup->text);
}

SKDUint64 skd_llvmbc_string_(SKDLLVMBCGen* gen, SKDString text) {
	const SKDLLVMBCLookup lookup = { gen, SKD_NULLPTR, SKD_NULLPTR, text, 0, 0, 0, false };
	SKDTable* const string_ids = &gen->string_ids;
	SKDUint32 found = 0;
	const SKDUint64 key = skd_hash_string(SKD_HASH_SEED, text);
	if (skd_table_find(string_ids, key, skd_llvmbc_string_equal, &lookup, SKD_NULLPTR, &found)) {
		return SKD_LLVMBC_REF(SKD_LLVMBC_REF_STRING, found);
	}
	found = (SKDUint32)skd_vec_length(gen->strings) - 1;
	skd_llvmbc_append(gen, text, skd_slice_data(text), skd_string_length(text));
	skd_vec_push(gen->base.ctx, gen->strings, skd_vec_length(gen->text));
	skd_table_insert(gen->base.ctx, string_ids, key, found);
	return SKD_LLVMBC_REF(SKD_LLVMBC_REF_STRING, found);
}

SKDString skd_llvmbc_format_(SKDLLVMBCGen* gen, SKDString format, const SKDAny* args,
                             SKDLength count)
{
	const SKDString text = skd_string_make(gen->formatted, sizeof gen->formatted);
	SKDMemoryStream memory;
	skd_fmt_(skd_memory_stream_init(&memory, text), format, args, count);
	return skd_memory_stream_text(&memory);
}

SKDUint64 skd_llvmbc_node(SKDLLVMBCGen* gen, const SKDUint64* operands, SKDLength count) {
	const SKDLLVMBCNode node = { 0, 0, skd_vec_length(gen->node_operands), count };
	skd_llvmbc_append(gen, node_operands, operands, count);
	skd_vec_push(gen->base.ctx, gen->nodes, node);
	return SKD_LLVMBC_REF(SKD_LLVMBC_REF_NODE, skd_vec_length(gen->nodes) - 1);
}

// Makes node by popping operands from scratch until 'mark'.
SKDUint64 skd_llvmbc_node_from(SKDLLVMBCGen* gen, SKDLength mark) {
	const SKDLength count = skd_vec_length(gen->scratch) - mark;
	const SKDUint64 node = skd_llvmbc_node(gen, gen->scratch + mark, count);
	skd_vec_resize(gen->base.ctx, gen->scratch, mark);
	return node;
}

SKDUint64 skd_llvmbc_value_node(SKDLLVMBCGen* gen, SKDUint32 type, SKDUint64 value) {
	const SKDLLVMBCNode node = { value, type, 0, 0 };
	skd_vec_push(gen->base.ctx, gen->nodes, node);
	return SKD_LLVMBC_REF(SKD_LLVMBC_REF_NODE, skd_vec_length(gen->nodes) - 1);
}

// Makes named metadata of one node by popping operands from scratch until 'mark'.
void skd_llvmbc_named_from(SKDLLVMBCGen* gen, SKDString name, SKDLength mark) {
	skd_llvmbc_add(gen, skd_llvmbc_node_from(gen, mark));
	skd_llvmbc_named_list(gen, name, mark);
}

// Convert a reference to an absolute value ID. IDs number the global variables, the functions, and
// the module constants first, and then the arguments, constants, locals, and instruction values of
// the function being written.
static SKDUint64 skd_llvmbc_id(const SKDLLVMBCGen* gen, SKDUint64 ref) {
	const SKDLLVMBCBody* const body = &gen->body;
	const SKDUint64 variables = skd_vec_length(gen->variables);
	const SKDUint64 globals = variables + skd_vec_length(gen->functions);
	const SKDUint64 arguments = globals + skd_vec_length(gen->module_constants);
	const SKDUint64 constants = arguments + body->params.count;
	const SKDUint64 locals = constants + body->constants.count;
	const SKDUint64 results = locals + body->locals.count;
	const SKDUint64 index = SKD_LLVMBC_INDEX(ref);
	switch (SKD_LLVMBC_KIND(ref)) {
	case SKD_LLVMBC_REF_VARIABLE: return index;
	case SKD_LLVMBC_REF_FUNCTION: return variables + index;
	case SKD_LLVMBC_REF_MODULE_CONSTANT: return globals + index;
	case SKD_LLVMBC_REF_ARGUMENT: return arguments + index - body->params.first;
	case SKD_LLVMBC_REF_CONSTANT: return constants + index - body->constants.first;
	case SKD_LLVMBC_REF_LOCAL: return locals + index - body->locals.first;
	default: return results + index - body->results.first;
	}
}

// Convert a metadata reference to an ID. Strings are numbered before nodes.
static SKDUint64 skd_llvmbc_metadata_id(const SKDLLVMBCGen* gen, SKDUint64 ref) {
	return SKD_LLVMBC_KIND(ref) == SKD_LLVMBC_REF_STRING
		? SKD_LLVMBC_INDEX(ref)
		: skd_vec_length(gen->strings) - 1 + SKD_LLVMBC_INDEX(ref);
}

static void skd_llvmbc_write_types(SKDLLVMBCGen* gen) {
	SKDLLVMBCWriter* const writer = &gen->writer;
	skd_llvmbc_enter(writer, SKD_LLVMBC_TYPES, 4);
	skd_llvmbc_write_one(writer, SKD_LLVMBC_NUMENTRY, skd_vec_length(gen->types));
	for skd_vec_each(const SKDLLVMBCRecord, record, gen->types) {
		const SKDUint64* words = gen->type_words + record->first;
		SKDLength count = record->count;
		if (record->code == SKD_LLVMBC_STRUCT_NAMED || record->code == SKD_LLVMBC_OPAQUE) {
			skd_llvmbc_write_record(writer, SKD_LLVMBC_STRUCT_NAME, words + 1, words[0]);
			count -= 1 + words[0];
			words += 1 + words[0];
		}
		skd_llvmbc_write_record(writer, record->code, words, count);
	}
	skd_llvmbc_exit(writer);
}

static void skd_llvmbc_write_constants(SKDLLVMBCGen* gen, const SKDLLVMBCRecord* records,
                                       SKDLength count)
{
	SKDLLVMBCWriter* const writer = &gen->writer;
	SKDUint32 type = 0;
	if (count == 0) {
		return;
	}
	skd_llvmbc_enter(writer, SKD_LLVMBC_CONSTANTS, 4);
	for (SKDLength i = 0; i < count; i++) {
		const SKDLLVMBCRecord* const record = &records[i];
		if (record->type != type) {
			skd_llvmbc_write_one(writer, SKD_LLVMBC_SETTYPE, (SKDUint64)record->type - 1);
		}
		type = record->type;
		skd_llvmbc_begin_record(writer, record->code, record->count);
		for (SKDLength m = record->count, j = 0; j < m; j++) {
			const SKDLLVMBCOperand operand = gen->constant_operands[record->first + j];
			const SKDUint64 word = operand.kind == SKD_LLVMBC_ABSOLUTE
				? skd_llvmbc_id(gen, operand.value)
				: operand.value;
			skd_llvmbc_write_vbr(writer, word, 6);
		}
	}
	skd_llvmbc_exit(writer);
}

static void skd_llvmbc_write_list(SKDLLVMBCGen* gen, SKDUint32 code, SKDLength first,
                                  SKDLength count, SKDUint32 add)
{
	SKDLLVMBCWriter* const writer = &gen->writer;
	skd_llvmbc_begin_record(writer, code, count);
	for (SKDLength i = 0; i < count; i++) {
		const SKDUint64 ref = gen->node_operands[first + i];
		const SKDUint64 id = ref == SKD_LLVMBC_NULL_NODE ? 0 : skd_llvmbc_metadata_id(gen, ref) + add;
		skd_llvmbc_write_vbr(writer, id, 6);
	}
}

// Write metadata strings as one blob of lengths and then characters for LLVM 13. The lengths are
// 6-bit VBRs in a bitstream of their own inside the blob, padded to a word. LLVM 3.7 has a record
// for each string.
static void skd_llvmbc_write_metadata(SKDLLVMBCGen* gen) {
	SKDLLVMBCWriter* const writer = &gen->writer;
	const SKDLength strings = skd_vec_length(gen->strings) - 1;
	skd_llvmbc_enter(writer, SKD_LLVMBC_METADATA, 4);
	if (gen->target->version == SKD_LLVMBC_LLVM37) {
		for (SKDLength i = 0; i < strings; i++) {
			skd_llvmbc_write_text(writer, SKD_LLVMBC_MD_STRING, skd_llvmbc_string_text(gen, i));
		}
	} else {
		SKDUint64 bits = 0;
		for (SKDLength i = 0; i < strings; i++) {
			bits += skd_llvmbc_vbr_width(gen->strings[i + 1] - gen->strings[i], 6);
		}
		const SKDUint64 words[2] = { strings, (bits + 31) / 32 * 4 };
		const SKDLength blob = words[1] + skd_vec_length(gen->text);
		skd_llvmbc_begin_blob(writer, SKD_LLVMBC_MD_STRINGS, words, 2, blob);
		for (SKDLength i = 0; i < strings; i++) {
			skd_llvmbc_write_vbr(writer, gen->strings[i + 1] - gen->strings[i], 6);
		}
		skd_llvmbc_align(writer);
		skd_llvmbc_write_chars(writer, gen->text, skd_vec_length(gen->text));
	}
	for skd_vec_each(const SKDLLVMBCNode, node, gen->nodes) {
		if (node->type) {
			const SKDUint64 words[2] = { (SKDUint64)node->type - 1, skd_llvmbc_id(gen, node->value) };
			skd_llvmbc_write_record(writer, SKD_LLVMBC_MD_VALUE, words, 2);
		} else {
			skd_llvmbc_write_list(gen, SKD_LLVMBC_MD_NODE, node->first, node->count, 1);
		}
	}
	for skd_vec_each(const SKDLLVMBCNamed, named, gen->named) {
		skd_llvmbc_write_text(writer, SKD_LLVMBC_MD_NAME, named->name);
		skd_llvmbc_write_list(gen, SKD_LLVMBC_MD_NAMED_NODE, named->first, named->count, 0);
	}
	skd_llvmbc_exit(writer);
}

// Check whether a typed operand refers to a value defined later. The type is written with such
// operands.
static SKDBool skd_llvmbc_is_forward(const SKDLLVMBCGen* gen, SKDLLVMBCOperand operand,
                                     SKDUint64 id)
{
	return operand.kind == SKD_LLVMBC_TYPED && skd_llvmbc_id(gen, operand.value) >= id;
}

// Write instructions with operands relative to the ID of each instruction.
static void skd_llvmbc_write_insts(SKDLLVMBCGen* gen, const SKDLLVMBCRecord* records,
                                   SKDLength count, SKDUint64* id)
{
	SKDLLVMBCWriter* const writer = &gen->writer;
	for (SKDLength i = 0; i < count; i++) {
		const SKDLLVMBCRecord* const record = &records[i];
		const SKDLLVMBCOperand* const operands = gen->inst_operands + record->first;
		SKDLength words = record->count;
		for (SKDLength m = record->count, j = 0; j < m; j++) {
			words += skd_llvmbc_is_forward(gen, operands[j], *id);
		}
		skd_llvmbc_begin_record(writer, record->code, words);
		for (SKDLength m = record->count, j = 0; j < m; j++) {
			const SKDLLVMBCOperand operand = operands[j];
			const SKDUint64 target = skd_llvmbc_is_value(operand) ? skd_llvmbc_id(gen, operand.value) : 0;
			const SKDUint64 back = *id >= target ? *id - target : target - *id;
			SKDUint64 word;
			switch (operand.kind) {
			case SKD_LLVMBC_LITERAL:    word = operand.value;              break;
			case SKD_LLVMBC_BLOCK:    word = gen->labels[operand.value]; break;
			case SKD_LLVMBC_ABSOLUTE: word = target;                     break;
			case SKD_LLVMBC_SIGNED:   word = back << 1 | (*id < target); break;
			default:                  word = (SKDUint32)(*id - target);  break;
			}
			skd_llvmbc_write_vbr(writer, word, 6);
			if (skd_llvmbc_is_forward(gen, operand, *id)) {
				skd_llvmbc_write_vbr(writer, (SKDUint64)operand.type - 1, 6);
			}
		}
		*id += record->type ? 1 : 0;
	}
}

static void skd_llvmbc_write_function(SKDLLVMBCGen* gen, const SKDLLVMBCBody* body) {
	SKDLLVMBCWriter* const writer = &gen->writer;
	gen->body = *body;
	SKDUint64 id = skd_llvmbc_id(gen, SKD_LLVMBC_REF(SKD_LLVMBC_REF_LOCAL, body->locals.first));
	skd_llvmbc_enter(writer, SKD_LLVMBC_FUNCTION, 4);
	skd_llvmbc_write_one(writer, SKD_LLVMBC_DECLAREBLOCKS, body->blocks);
	skd_llvmbc_write_constants(gen, gen->constants + body->constants.first, body->constants.count);
	skd_llvmbc_write_insts(gen, gen->locals + body->locals.first, body->locals.count, &id);
	skd_llvmbc_write_insts(gen, gen->insts + body->insts.first, body->insts.count, &id);
	skd_llvmbc_exit(writer);
}

SKDUint32 skd_llvmbc_void(SKDLLVMBCGen* gen) {
	return skd_llvmbc_simple(gen, SKD_LLVMBC_VOID, 0, 0, 0);
}

SKDUint32 skd_llvmbc_array(SKDLLVMBCGen* gen, SKDUint64 count, SKDUint32 elem) {
	return skd_llvmbc_simple(gen, SKD_LLVMBC_ARRAY, count, elem - 1, 2);
}

static SKDUint32 skd_llvmbc_named_type(SKDLLVMBCGen* gen, SKDUint32 code, SKDString name,
                                       const SKDUint32* fields, SKDLength count)
{
	const SKDLength mark = skd_vec_length(gen->scratch);
	skd_llvmbc_add(gen, skd_string_length(name));
	for skd_slice_each(const SKDUint8, elem, name) {
		skd_llvmbc_add(gen, *elem);
	}
	skd_llvmbc_add(gen, 0);
	for (SKDLength i = 0; i < count; i++) {
		skd_llvmbc_add(gen, (SKDUint64)fields[i] - 1);
	}
	return skd_llvmbc_type_from(gen, code, mark);
}

SKDUint32 skd_llvmbc_named_struct(SKDLLVMBCGen* gen, SKDString name, const SKDUint32* fields,
                                  SKDLength count)
{
	return skd_llvmbc_named_type(gen, SKD_LLVMBC_STRUCT_NAMED, name, fields, count);
}

SKDUint32 skd_llvmbc_opaque(SKDLLVMBCGen* gen, SKDString name) {
	return skd_llvmbc_named_type(gen, SKD_LLVMBC_OPAQUE, name, SKD_NULLPTR, 0);
}

SKDUint32 skd_llvmbc_struct(SKDLLVMBCGen* gen, const SKDUint32* fields, SKDLength count,
                            SKDBool packed)
{
	const SKDLength mark = skd_vec_length(gen->scratch);
	skd_llvmbc_add(gen, packed);
	for (SKDLength i = 0; i < count; i++) {
		skd_llvmbc_add(gen, (SKDUint64)fields[i] - 1);
	}
	return skd_llvmbc_type_from(gen, SKD_LLVMBC_STRUCT_ANON, mark);
}

static SKDBool skd_llvmbc_function_equal(const void* udata, SKDUint32 index, const void* key) {
	(void)key;
	const SKDLLVMBCLookup* const lookup = (const SKDLLVMBCLookup*)udata;
	const SKDLLVMBCFunction* const fn = &lookup->gen->functions[index];
	const SKDString name = skd_string_make(lookup->gen->names + fn->name, fn->length);
	return skd_string_equal(name, lookup->text);
}

SKDUint64 skd_llvmbc_intrinsic(SKDLLVMBCGen* gen, SKDString name, SKDUint32 result,
                               SKDLLVMBCValues args, SKDUint32 attributes)
{
	const SKDUint64 key = skd_hash_string(SKD_HASH_SEED, name);
	const SKDLLVMBCLookup lookup = { gen, SKD_NULLPTR, SKD_NULLPTR, name, 0, 0, 0, false };
	const SKDLength mark = skd_llvmbc_mark(gen);
	SKDTable* const function_ids = &gen->function_ids;
	SKDUint32 found = (SKDUint32)skd_vec_length(gen->functions);
	if (!skd_table_find(function_ids, key, skd_llvmbc_function_equal, &lookup, SKD_NULLPTR, &found)) {
		const SKDUint32 returned = result ? result : skd_llvmbc_void(gen);
		skd_llvmbc_add(gen, 0);
		skd_llvmbc_add(gen, (SKDUint64)returned - 1);
		for skd_slice_each(const SKDUint64, elem, args) {
			skd_llvmbc_add(gen, (SKDUint64)skd_llvmbc_typeof(gen, *elem) - 1);
		}
		const SKDUint32 type = skd_llvmbc_type_from(gen, SKD_LLVMBC_FUNCTYPE, mark);
		const SKDLLVMBCFunction fn = {
			skd_vec_length(gen->names), skd_string_length(name), type, result, attributes, 0
		};
		skd_llvmbc_append(gen, names, skd_slice_data(name), skd_string_length(name));
		skd_vec_push(gen->base.ctx, gen->functions, fn);
		skd_table_insert(gen->base.ctx, function_ids, key, found);
	}
	return skd_llvmbc_call(gen, SKD_LLVMBC_REF(SKD_LLVMBC_REF_FUNCTION, found), args);
}

SKDUint64 skd_llvmbc_constant_int(SKDLLVMBCGen* gen, SKDUint32 bits, SKDUint64 value) {
	return skd_llvmbc_integer(gen, !gen->base.function, skd_llvmbc_int(gen, bits), bits, value);
}

SKDUint64 skd_llvmbc_constant_undef(SKDLLVMBCGen* gen, SKDUint32 type) {
	return gen->base.function
		? skd_llvmbc_special(gen, type, SKD_LLVMBC_UNDEF)
		: skd_llvmbc_constant(gen, true, type, SKD_LLVMBC_UNDEF, SKD_NULLPTR, 0);
}

SKDUint64 skd_llvmbc_constant_null(SKDLLVMBCGen* gen, SKDUint32 type) {
	return skd_llvmbc_special(gen, type, SKD_LLVMBC_NULL);
}

SKDUint64 skd_llvmbc_constant_number(SKDLLVMBCGen* gen, SKDScalarType scalar, SKDUint64 imm) {
	return skd_llvmbc_number(gen, false, scalar, imm);
}

SKDUint64 skd_llvmbc_constant_aggregate(SKDLLVMBCGen* gen, SKDUint32 type, SKDLLVMBCValues values) {
	return skd_llvmbc_aggregate(gen, !gen->base.function, type, values);
}

SKDUint64 skd_llvmbc_int_node(SKDLLVMBCGen* gen, SKDUint32 bits, SKDUint64 value) {
	const SKDUint32 type = skd_llvmbc_int(gen, bits);
	return skd_llvmbc_value_node(gen, type, skd_llvmbc_constant_int(gen, bits, value));
}

SKDUint64 skd_llvmbc_op(SKDLLVMBCGen* gen, SKDIROpcode opcode, SKDUint64 a, SKDUint64 b) {
	return skd_llvmbc_binary(gen, SKD_LLVMBC_CODES[opcode], skd_llvmbc_typeof(gen, a), a, b);
}

SKDUint64 skd_llvmbc_compare_null(SKDLLVMBCGen* gen, SKDUint64 value, SKDIROpcode opcode) {
	const SKDUint32 type = skd_llvmbc_typeof(gen, value);
	const SKDLLVMBCRecord* const record = &gen->types[type - 1];
	const SKDUint32 lanes = record->code == SKD_LLVMBC_VECTOR
		? (SKDUint32)gen->type_words[record->first]
		: 1;
	const SKDUint32 flags = skd_llvmbc_vector(gen, lanes, skd_llvmbc_int(gen, 1));
	const SKDUint64 zero = skd_llvmbc_special(gen, type, SKD_LLVMBC_NULL);
	return skd_llvmbc_binary(gen, SKD_LLVMBC_CODES[opcode], flags, value, zero);
}

SKDUint64 skd_llvmbc_atomic(SKDLLVMBCGen* gen, SKDLLVMBCAtomic operation, SKDUint64 pointer,
                            SKDUint64 value)
{
	const SKDLLVMBCOperand list[6] = {
		skd_llvmbc_typed(gen, pointer), skd_llvmbc_relative(value), skd_llvmbc_literal(operation),
		skd_llvmbc_literal(0), skd_llvmbc_literal(SKD_LLVMBC_SEQ_CST),
		skd_llvmbc_literal(SKD_LLVMBC_SYSTEM)
	};
	return skd_llvmbc_inst(gen, SKD_LLVMBC_ATOMICRMW, skd_llvmbc_typeof(gen, value), list, 6);
}

SKDUint64 skd_llvmbc_compare_exchange(SKDLLVMBCGen* gen, SKDUint64 pointer, SKDUint64 compare,
                                      SKDUint64 value)
{
	const SKDUint32 type = skd_llvmbc_typeof(gen, value);
	const SKDUint32 fields[2] = { type, skd_llvmbc_int(gen, 1) };
	const SKDUint32 pair = skd_llvmbc_struct(gen, fields, 2, false);
	const SKDLLVMBCOperand list[8] = {
		skd_llvmbc_typed(gen, pointer), skd_llvmbc_typed(gen, compare), skd_llvmbc_relative(value),
		skd_llvmbc_literal(0), skd_llvmbc_literal(SKD_LLVMBC_SEQ_CST),
		skd_llvmbc_literal(SKD_LLVMBC_SYSTEM), skd_llvmbc_literal(SKD_LLVMBC_SEQ_CST),
		skd_llvmbc_literal(0)
	};
	const SKDUint64 cmpxchg = skd_llvmbc_inst(gen, SKD_LLVMBC_CMPXCHG, pair, list, 8);
	return skd_llvmbc_extract_value(gen, type, cmpxchg, 0);
}

void skd_llvmbc_map_value(SKDLLVMBCGen* gen, SKDIRValue value, SKDUint64 ref) {
	gen->values[value] = ref;
}

SKDUint64 skd_llvmbc_ret(SKDLLVMBCGen* gen, SKDUint64 value) {
	const SKDLLVMBCOperand list[1] = { skd_llvmbc_typed(gen, value) };
	return skd_llvmbc_inst(gen, SKD_LLVMBC_RET, 0, list, 1);
}

SKDUint64 skd_llvmbc_ret_void(SKDLLVMBCGen* gen) {
	return skd_llvmbc_inst(gen, SKD_LLVMBC_RET, 0, SKD_NULLPTR, 0);
}

SKDLength skd_llvmbc_mark(const SKDLLVMBCGen* gen) {
	return skd_vec_length(gen->scratch);
}

void skd_llvmbc_named_list(SKDLLVMBCGen* gen, SKDString name, SKDLength mark) {
	SKDContext* const ctx = gen->base.ctx;
	const SKDLength count = skd_vec_length(gen->scratch) - mark;
	const SKDLLVMBCNamed named = { name, skd_vec_length(gen->node_operands), count };
	skd_llvmbc_append(gen, node_operands, gen->scratch + mark, count);
	skd_vec_push(ctx, gen->named, named);
	skd_vec_resize(ctx, gen->scratch, mark);
}

SKDUint64 skd_llvmbc_entry_node(SKDLLVMBCGen* gen) {
	const SKDUint32 pointer = skd_llvmbc_pointer(gen, gen->functions[0].type, 0);
	return skd_llvmbc_value_node(gen, pointer, SKD_LLVMBC_REF(SKD_LLVMBC_REF_FUNCTION, 0));
}

static void skd_llvmbc_write_attributes(SKDLLVMBCGen* gen) {
	static const SKDUint8 KINDS[] = { 18, 20, 21, 61, 45, 43, 12, 14, 2 };
	SKDLLVMBCWriter* const writer = &gen->writer;
	SKDUint8 n_groups = 0;
	SKDUint64 n_written = 0;
	for skd_vec_each(const SKDLLVMBCFunction, fn, gen->functions) {
		if (fn->attributes != 0 && gen->attribute_groups[fn->attributes] == 0) {
			gen->attribute_groups[fn->attributes] = ++n_groups;
		}
	}
	if (n_groups == 0) {
		return;
	}
	skd_llvmbc_enter(writer, SKD_LLVMBC_ATTRIBUTE_GROUPS, 3);
	for skd_vec_each(const SKDLLVMBCFunction, fn, gen->functions) {
		const SKDUint32 attributes = fn->attributes;
		if (gen->attribute_groups[attributes] <= n_written) {
			continue;
		}
		n_written++;
		SKDArray(SKDUint64, 2 + 2 * SKD_COUNTOF(KINDS)) words;
		skd_array_init(words);
		skd_array_push(words, n_written);
		skd_array_push(words, 0xffffffffu);
		for (SKDUint32 k = 0; k < SKD_COUNTOF(KINDS); k++) {
			if (!(attributes >> k & 1)) {
				continue;
			}
			skd_array_push(words, 0);
			skd_array_push(words, KINDS[k]);
		}
		skd_llvmbc_write_record(writer, 3, skd_array_begin(words), skd_array_length(words));
	}
	skd_llvmbc_exit(writer);
	skd_llvmbc_enter(writer, SKD_LLVMBC_ATTRIBUTES, 3);
	for (SKDUint64 i = 1; i <= n_groups; i++) {
		skd_llvmbc_write_one(writer, 2, i);
	}
	skd_llvmbc_exit(writer);
}

static void skd_llvmbc_write_functions(SKDLLVMBCGen* gen) {
	SKDLLVMBCWriter* const writer = &gen->writer;
	SKDLength first = 0;
	SKDLength n_words = 15;
	SKDUint64 words[21];
	if (gen->target->version == SKD_LLVMBC_LLVM13) {
		first = 2;
		n_words = 21;
	}
	for skd_vec_enumerate(i, gen->functions) {
		const SKDLLVMBCFunction* const fn = &gen->functions[i];
		skd_memory_fill(words, 0, sizeof words);
		words[0] = fn->name;
		words[1] = fn->length;
		words[first] = (SKDUint64)fn->type - 1;
		words[first + 1] = 0;
		words[first + 2] = !fn->body;
		words[first + 3] = i != 0 && fn->body ? 3 : 0;
		words[first + 4] = gen->attribute_groups[fn->attributes];
		skd_llvmbc_write_record(writer, 8, words, n_words);
	}
}

static void skd_llvmbc_write_variables(SKDLLVMBCGen* gen) {
	SKDLLVMBCWriter* const writer = &gen->writer;
	const SKDLength first = gen->target->version == SKD_LLVMBC_LLVM13 ? 2 : 0;
	SKDUint64 words[8];
	for skd_vec_each(const SKDLLVMBCVariable, variable, gen->variables) {
		words[0] = variable->name;
		words[1] = variable->length;
		words[first] = (SKDUint64)variable->type - 1;
		words[first + 1] = (SKDUint64)variable->space << 2 | 2 | variable->constant;
		words[first + 2] = skd_llvmbc_id(gen, variable->initializer) + 1;
		words[first + 3] = 3;
		words[first + 4] = skd_llvmbc_log(variable->align) + 1;
		words[first + 5] = 0;
		skd_llvmbc_write_record(writer, 7, words, first + 6);
	}
}

static void skd_llvmbc_write_entry(SKDLLVMBCGen* gen, SKDUint64 id, SKDLength name,
                                   SKDLength length)
{
	SKDLLVMBCWriter* const writer = &gen->writer;
	skd_llvmbc_begin_record(writer, 1, 1 + length);
	skd_llvmbc_write_vbr(writer, id, 6);
	for (SKDLength i = 0; i < length; i++) {
		skd_llvmbc_write_vbr(writer, gen->names[name + i], 6);
	}
}

static void skd_llvmbc_write_value_symtab(SKDLLVMBCGen* gen) {
	const SKDLength variables = skd_vec_length(gen->variables);
	skd_llvmbc_enter(&gen->writer, SKD_LLVMBC_VALUE_SYMTAB, 4);
	for (SKDLength i = 0; i < variables; i++) {
		skd_llvmbc_write_entry(gen, i, gen->variables[i].name, gen->variables[i].length);
	}
	for skd_vec_enumerate(i, gen->functions) {
		skd_llvmbc_write_entry(gen, variables + i, gen->functions[i].name, gen->functions[i].length);
	}
	skd_llvmbc_exit(&gen->writer);
}

// Write the module in the layout of the target's version of LLVM. In LLVM 13, the symbol table
// after the function is found through an offset written before both and patched once the table is
// written, and names are kept in the string table after the module.
SKDUint64 skd_llvmbc_write_module(SKDLLVMBCGen* gen, SKDString triple, SKDString layout) {
	SKDLLVMBCWriter* const writer = &gen->writer;
	const SKDBool modern = gen->target->version == SKD_LLVMBC_LLVM13;
	SKDUint64 offset = 0;
	skd_llvmbc_writer_init(writer, gen->base.stream);
	if (modern) {
		skd_llvmbc_enter(writer, SKD_LLVMBC_IDENTIFICATION, 5);
		skd_llvmbc_write_record(writer, 1, SKD_NULLPTR, 0);
		skd_llvmbc_write_one(writer, 2, 0);
		skd_llvmbc_exit(writer);
	}
	skd_llvmbc_enter(writer, SKD_LLVMBC_MODULE, 3);
	skd_llvmbc_write_one(writer, 1, modern ? 2 : 1);
	skd_llvmbc_write_attributes(gen);
	skd_llvmbc_write_types(gen);
	skd_llvmbc_write_text(writer, 2, triple);
	skd_llvmbc_write_text(writer, 3, layout);
	if (modern) {
		skd_llvmbc_write_text(writer, 16, gen->base.entry->symbol.name);
	}
	skd_llvmbc_write_variables(gen);
	skd_llvmbc_write_functions(gen);
	if (modern) {
		skd_llvmbc_define_abbrev(writer, 13, 0, 1, 32);
		offset = skd_llvmbc_position(writer);
		skd_llvmbc_write_bits(writer, 0, 32);
	}
	skd_llvmbc_write_constants(gen, gen->module_constants, skd_vec_length(gen->module_constants));
	skd_llvmbc_write_metadata(gen);
	if (!modern) {
		skd_llvmbc_write_value_symtab(gen);
	}
	const SKDLength mark = skd_llvmbc_mark(gen);
	for skd_vec_enumerate(i, gen->functions) {
		const SKDLength body = gen->functions[i].body;
		if (!body) {
			continue;
		}
		skd_llvmbc_add(gen, skd_vec_length(gen->variables) + i);
		skd_llvmbc_add(gen, skd_llvmbc_position(writer) / 32);
		skd_llvmbc_write_function(gen, &gen->bodies[body - 1]);
	}
	if (modern) {
		skd_llvmbc_patch(writer, offset, skd_llvmbc_position(writer) / 32);
		skd_llvmbc_enter(writer, SKD_LLVMBC_VALUE_SYMTAB, 4);
		for (SKDLength n = skd_vec_length(gen->scratch), i = mark; i < n; i += 2) {
			skd_llvmbc_write_record(writer, 3, gen->scratch + i, 2);
		}
		skd_llvmbc_exit(writer);
	}
	skd_vec_resize(gen->base.ctx, gen->scratch, mark);
	skd_llvmbc_exit(writer);
	if (modern) {
		const SKDLength names = skd_vec_length(gen->names);
		skd_llvmbc_enter(writer, SKD_LLVMBC_STRTAB, 3);
		skd_llvmbc_begin_blob(writer, 1, SKD_NULLPTR, 0, names);
		skd_llvmbc_write_chars(writer, gen->names, names);
		skd_llvmbc_exit(writer);
	}
	return skd_stream_tell(gen->base.stream) - writer->origin;
}

SKDBool skd_llvmbc_uses_type(const SKDLLVMBCGen* gen, SKDUint32 type) {
	for skd_vec_each(const SKDLLVMBCRecord, record, gen->insts) {
		if (record->type == type) {
			return true;
		}
		for (SKDLength m = record->count, j = 0; j < m; j++) {
			const SKDLLVMBCOperand operand = gen->inst_operands[record->first + j];
			if (skd_llvmbc_is_value(operand) && skd_llvmbc_typeof(gen, operand.value) == type) {
				return true;
			}
		}
	}
	return false;
}

SKDUint64 skd_llvmbc_argument(SKDLLVMBCGen* gen, SKDUint32 type) {
	const SKDUint32 index = (SKDUint32)skd_vec_length(gen->params);
	skd_vec_push(gen->base.ctx, gen->params, type);
	return SKD_LLVMBC_REF(SKD_LLVMBC_REF_ARGUMENT, index);
}

#define SKD_LLVMBC_SCRATCH(o, V, H, M, S) \
	V(o, types, SKDLLVMBCRecord, 32) V(o, type_words, SKDUint64, 64) \
	V(o, constants, SKDLLVMBCRecord, 32) V(o, module_constants, SKDLLVMBCRecord, 32) \
	V(o, constant_operands, SKDLLVMBCOperand, 64) V(o, locals, SKDLLVMBCRecord, 8) \
	V(o, insts, SKDLLVMBCRecord, 64) V(o, inst_operands, SKDLLVMBCOperand, 256) \
	V(o, incoming, SKDLLVMBCOperand, 16) V(o, labels, SKDUint32, 16) V(o, ifs, SKDLLVMBCIf, 8) \
	V(o, loops, SKDLLVMBCLoop, 8) V(o, edges, SKDUint32, 16) V(o, results, SKDUint32, 64) \
	V(o, values, SKDUint64, 64) V(o, params, SKDUint32, 8) V(o, nodes, SKDLLVMBCNode, 64) \
	V(o, node_operands, SKDUint64, 256) V(o, named, SKDLLVMBCNamed, 8) \
	V(o, text, SKDUint8, 512) V(o, strings, SKDLength, 64) V(o, scratch, SKDUint64, 64) \
	V(o, functions, SKDLLVMBCFunction, 16) V(o, names, SKDUint8, 256) \
	V(o, aggregates, SKDLLVMBCRecord, 16) V(o, parts, SKDUint64, 64) \
	V(o, bodies, SKDLLVMBCBody, 8) V(o, hidden, SKDLLVMBCHidden, 8) \
	V(o, function_of, SKDUint64, 16) V(o, order, SKDUint32, 16) V(o, stack, SKDUint32, 16) \
	V(o, variables, SKDLLVMBCVariable, 4) V(o, variable_of, SKDUint64, 16) \
	V(o, addresses, SKDLLVMBCAddress, 64) H(o, type_ids) H(o, lowered) H(o, constant_ids) \
	H(o, hidden_ids) H(o, string_ids) H(o, function_ids)

static void skd_llvmbc_gen_init(SKDLLVMBCGen* gen, SKDGenerator base, const SKDLLVMBCTarget* target,
                                void* udata)
{
	SKDContext* const ctx = base.ctx;
	skd_memory_fill(gen, 0, sizeof *gen);
	gen->base = base;
	gen->target = target;
	gen->udata = udata;
	skd_acquire_scratch_members(SKD_LLVMBC_SCRATCH, gen)
	skd_generator_find_entry(&gen->base, target->name, SKD_STATUS_INVALID);
	const SKDString name = gen->base.entry->symbol.name;
	const SKDLLVMBCFunction entry = { 0, skd_string_length(name), 0, 0, 0, 0 };
	skd_llvmbc_append(gen, names, skd_slice_data(name), entry.length);
	skd_vec_push(ctx, gen->functions, entry);
	skd_vec_push(ctx, gen->strings, 0u);
	skd_vec_push(ctx, gen->labels, 0u);
	for (SKDUint32 i = 0; i < SKD_COUNTOF(gen->ints); i++) {
		gen->ints[i] = skd_llvmbc_simple(gen, SKD_LLVMBC_INTEGER, i ? 4u << i : 1, 0, 1);
	}
	skd_vec_resize(ctx, gen->variable_of, skd_slice_length(base.module->globals));
}

static void skd_llvmbc_gen_fini(SKDLLVMBCGen* gen) {
	SKDContext* const ctx = gen->base.ctx;
	skd_release_scratch_members(SKD_LLVMBC_SCRATCH, gen)
}

#undef SKD_LLVMBC_SCRATCH

void skd_llvmbc_translate(SKDLLVMBCGen* gen, SKDUint32 result) {
	SKDContext* const ctx = gen->base.ctx;
	const SKDIRFunctions functions = gen->base.module->functions;
	SKDUint32 entry = 0;
	while (skd_slice_load(functions, entry) != gen->base.entry) {
		entry++;
	}
	skd_vec_resize(ctx, gen->function_of, skd_slice_length(functions));
	// List the functions the entry reaches with every callee before its callers. A function is
	// opened with its callees pushed above it and listed when it comes back to the top.
	skd_vec_push(ctx, gen->stack, entry);
	while (skd_vec_length(gen->stack) != 0) {
		const SKDUint32 index = skd_vec_pop(gen->stack);
		if (gen->function_of[index] == 1) {
			gen->function_of[index] = 2;
			skd_vec_push(ctx, gen->order, index);
		} else if (!gen->function_of[index]) {
			const SKDIRFunction* const fn = skd_slice_load(functions, index);
			skd_gen_check(&gen->base, fn);
			gen->function_of[index] = 1;
			skd_vec_push(ctx, gen->stack, index);
			const SKDIRSummary* const summary = skd_ir_summary(gen->base.module, fn, ctx);
			for (SKDLength i = 0; i < summary->calls; i++) {
				if (!gen->function_of[summary->names[i]]) {
					skd_vec_push(ctx, gen->stack, summary->names[i]);
				}
			}
		}
	}
	for skd_vec_each(const SKDUint32, function, gen->order) {
		skd_llvmbc_translate_function(gen, *function, result);
	}
	gen->base.function = SKD_NULLPTR;
}

void skd_llvmbc_generate(SKDGenerator base, const SKDLLVMBCTarget* target, SKDLLVMBCRun run,
                         void* udata)
{
	SKDLLVMBCGen gen;
	skd_llvmbc_gen_init(&gen, base, target, udata);
	run(udata, &gen, gen.base.entry);
	skd_llvmbc_gen_fini(&gen);
}
