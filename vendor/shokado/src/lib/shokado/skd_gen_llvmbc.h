#ifndef SKD_GEN_LLVMBC_H
#define SKD_GEN_LLVMBC_H

#include "skd_gen.h"
#include "skd_ir.h"
#include "skd_fmt.h"

SKD_EXTERN_C_BEGIN

// LLVM bitcode generation shared by the AIR and DXIL targets. AIR is written in the layout of
// LLVM 13 and DXIL in the layout of LLVM 3.7. The two differ in only a few places:
//
// - LLVM 13 starts with an identification block. LLVM 3.7 has none.
// - LLVM 13 keeps function names in a string table block after the module, and records give an
//   offset and size into it. LLVM 3.7 names functions in a value symbol table inside the module,
//   before the function blocks.
// - LLVM 13 writes all metadata strings as one blob. LLVM 3.7 writes a record for each string.
// - LLVM 13 has fneg. LLVM 3.7 negates by subtracting from -0.0.
// - The fast-math flags of LLVM 3.7 have no bits for contraction and reassociation.
//
// Types, constants, relative value numbering, instruction records, attributes, and metadata nodes
// are the same in both. One writer serves the two.

typedef struct SKDLLVMBCGen       SKDLLVMBCGen;
typedef struct SKDLLVMBCTarget    SKDLLVMBCTarget;
typedef struct SKDLLVMBCAddress   SKDLLVMBCAddress;
typedef SKDSlice(const SKDUint64) SKDLLVMBCValues;

enum SKDLLVMBCVersion {
	SKD_LLVMBC_LLVM37,
	SKD_LLVMBC_LLVM13
};
typedef enum SKDLLVMBCVersion SKDLLVMBCVersion;

enum SKDLLVMBCAttribute {
	SKD_LLVMBC_NONE         = 0,
	SKD_LLVMBC_NOUNWIND     = 1u << 0,
	SKD_LLVMBC_READNONE     = 1u << 1,
	SKD_LLVMBC_READONLY     = 1u << 2,
	SKD_LLVMBC_WILLRETURN   = 1u << 3,
	SKD_LLVMBC_ARGMEMONLY   = 1u << 4,
	SKD_LLVMBC_CONVERGENT   = 1u << 5,
	SKD_LLVMBC_NODUPLICATE  = 1u << 6,
	SKD_LLVMBC_NOINLINE     = 1u << 7,
	SKD_LLVMBC_ALWAYSINLINE = 1u << 8
};

enum SKDLLVMBCAtomic {
	SKD_LLVMBC_ATOMIC_XCHG,
	SKD_LLVMBC_ATOMIC_ADD,
	SKD_LLVMBC_ATOMIC_SUB,
	SKD_LLVMBC_ATOMIC_AND,
	SKD_LLVMBC_ATOMIC_NAND,
	SKD_LLVMBC_ATOMIC_OR,
	SKD_LLVMBC_ATOMIC_XOR,
	SKD_LLVMBC_ATOMIC_MAX,
	SKD_LLVMBC_ATOMIC_MIN,
	SKD_LLVMBC_ATOMIC_UMAX,
	SKD_LLVMBC_ATOMIC_UMIN
};
typedef enum SKDLLVMBCAtomic SKDLLVMBCAtomic;

enum SKDLLVMBCCast {
	SKD_LLVMBC_TRUNC    = 0,
	SKD_LLVMBC_ZEXT     = 1,
	SKD_LLVMBC_SEXT     = 2,
	SKD_LLVMBC_FPTOUI   = 3,
	SKD_LLVMBC_FPTOSI   = 4,
	SKD_LLVMBC_UITOFP   = 5,
	SKD_LLVMBC_SITOFP   = 6,
	SKD_LLVMBC_FPTRUNC  = 7,
	SKD_LLVMBC_FPEXT    = 8,
	SKD_LLVMBC_PTRTOINT = 9,
	SKD_LLVMBC_INTTOPTR = 10,
	SKD_LLVMBC_BITCAST  = 11
};

enum SKDLLVMBCFlag {
	SKD_LLVMBC_SPLIT_AGGREGATES = 1u << 0, // struct and array values are split into parts
	SKD_LLVMBC_ZERO_UNDEF       = 1u << 1, // undef is written as zero
	SKD_LLVMBC_HIDDEN_CONTEXTS  = 1u << 2, // context parameters are passed as hidden parameters
	SKD_LLVMBC_HIDDEN_GLOBALS   = 1u << 3  // bound globals are passed as hidden parameters
};

struct SKDLLVMBCAddress {
	SKDUint64 base;
	SKDUint64 offset;
	SKDUint64 dynamic;
	SKDUint64 align;
	SKDUint32 global;
};

#define SKD_LLVMBC_NULL_NODE ((SKDUint64)1)
#define SKD_LLVMBC_NOTHING   ((SKDUint64)0xffffffffu)

typedef void (*SKDLLVMBCPrepare)(void* udata, const SKDIRFunction* function);
typedef SKDUint64 (*SKDLLVMBCLowerArgument)(void* udata, SKDIRBinding binding, const SKDType* type,
                                            SKDIRValue value);
typedef SKDUint64 (*SKDLLVMBCBind)(void* udata, SKDUint32 global, const SKDType* type,
                                   SKDIRValue value);
typedef SKDUint64 (*SKDLLVMBCLowerReturn)(void* udata, const SKDIRInst* inst);
typedef SKDUint64 (*SKDLLVMBCTranslate)(void* udata, const SKDIRInst* inst);
typedef SKDUint32 (*SKDLLVMBCLowerResource)(void* udata, const SKDType* type);
typedef SKDUint64 (*SKDLLVMBCLowerBuffer)(void* udata, const SKDLLVMBCAddress* address,
                                          SKDUint64 offset, SKDScalarType scalar, SKDUint32 lanes,
                                          SKDUint64 stored);
typedef void (*SKDLLVMBCRun)(void* udata, SKDLLVMBCGen* gen, const SKDIRFunction* entry);

struct SKDLLVMBCTarget {
	SKDString              name;
	SKDLLVMBCVersion       version;
	SKDUint32              index_bits;
	const SKDUint8*        address_spaces;
	SKDUint64              flags;
	SKDLLVMBCPrepare       prepare;        // prepares per-function state before translation
	SKDLLVMBCLowerArgument lower_argument; // reads a builtin or a parameter binding of the entry
	SKDLLVMBCBind          bind;           // binds a bound global to a value in the target
	SKDLLVMBCLowerReturn   lower_return;   // writes the outputs of the entry at a return
	SKDLLVMBCTranslate     translate;      // translates an instruction, or 0 for the shared form
	SKDLLVMBCLowerResource lower_resource; // lowers an image or sampler type, or 0 for the shared
	SKDLLVMBCLowerBuffer   lower_buffer;
};

#define skd_llvmbc_string(gen, text) skd_llvmbc_string_((gen), SKD_STRING(text))
#define skd_llvmbc_add_string(gen, text) skd_llvmbc_add((gen), skd_llvmbc_string((gen), text))
#define skd_llvmbc_add_int(gen, bits, value) \
	skd_llvmbc_add((gen), skd_llvmbc_int_node((gen), (bits), (value)))
#define skd_llvmbc_i8(gen, v) skd_llvmbc_constant_int((gen), 8, (v))
#define skd_llvmbc_i32(gen, v) skd_llvmbc_constant_int((gen), 32, (v))
#define skd_llvmbc_is_null(gen, v) skd_llvmbc_compare_null((gen), (v), SKD_IR_IEQ)
#define skd_llvmbc_is_not_null(gen, v) skd_llvmbc_compare_null((gen), (v), SKD_IR_INE)
#define skd_llvmbc_trunc(gen, v, t) skd_llvmbc_cast((gen), (v), (t), SKD_LLVMBC_TRUNC)
#define skd_llvmbc_zext(gen, v, t) skd_llvmbc_cast((gen), (v), (t), SKD_LLVMBC_ZEXT)
#define skd_llvmbc_fptoui(gen, v, t) skd_llvmbc_cast((gen), (v), (t), SKD_LLVMBC_FPTOUI)
#define skd_llvmbc_bitcast(gen, v, t) skd_llvmbc_cast((gen), (v), (t), SKD_LLVMBC_BITCAST)
#define skd_llvmbc_ptrtoint(gen, v, t) skd_llvmbc_cast((gen), (v), (t), SKD_LLVMBC_PTRTOINT)
#define skd_llvmbc_inttoptr(gen, v, t) skd_llvmbc_cast((gen), (v), (t), SKD_LLVMBC_INTTOPTR)

void skd_llvmbc_generate(SKDGenerator base, const SKDLLVMBCTarget* target, SKDLLVMBCRun run,
                         void* udata);
void skd_llvmbc_translate(SKDLLVMBCGen* gen, SKDUint32 result);
SKDUint32 skd_llvmbc_lower(SKDLLVMBCGen* gen, const SKDType* type);
SKDUint32 skd_llvmbc_void(SKDLLVMBCGen* gen);
const SKDIRFunction* skd_llvmbc_function(const SKDLLVMBCGen* gen);
SKDBool skd_llvmbc_declares(const SKDLLVMBCGen* gen, SKDUint32 global);
const SKDLLVMBCAddress* skd_llvmbc_address(const SKDLLVMBCGen* gen, const SKDIRInst* inst,
                                           SKDLength index);
SKDUint64 skd_llvmbc_index_add(SKDLLVMBCGen* gen, SKDUint64 dynamic, SKDUint64 constant);
SKDUint64 skd_llvmbc_buffer_pointer(SKDLLVMBCGen* gen, const SKDLLVMBCAddress* address,
                                    SKDUint64 offset, SKDUint32 type);
SKDUint64 skd_llvmbc_argument(SKDLLVMBCGen* gen, SKDUint32 type);
SKDUint64 skd_llvmbc_value(SKDLLVMBCGen* gen, const SKDIRInst* inst, SKDLength index);
SKDUint64 skd_llvmbc_splat(SKDLLVMBCGen* gen, SKDUint64 ref, SKDUint32 type, SKDUint32 lanes);
const SKDType* skd_llvmbc_spread(SKDLLVMBCGen* gen, const SKDIRInst* inst, SKDUint64* a,
                                 SKDUint64* b);
const SKDIRInst* skd_llvmbc_operand_def(const SKDLLVMBCGen* gen, const SKDIRInst* inst,
                                        SKDLength index);
const SKDType* skd_llvmbc_operand_type(const SKDLLVMBCGen* gen, const SKDIRInst* inst,
                                       SKDLength index);
const SKDType* skd_llvmbc_result_type(const SKDLLVMBCGen* gen, const SKDIRInst* inst);
SKDUint64 skd_llvmbc_extract_value(SKDLLVMBCGen* gen, SKDUint32 type, SKDUint64 aggregate,
                                   SKDUint64 index);
SKDUint64 skd_llvmbc_insert_value(SKDLLVMBCGen* gen, SKDUint64 aggregate, SKDUint64 part,
                                  SKDUint64 index);
SKDUint64 skd_llvmbc_ret(SKDLLVMBCGen* gen, SKDUint64 value);
SKDUint64 skd_llvmbc_ret_void(SKDLLVMBCGen* gen);
void skd_llvmbc_add(SKDLLVMBCGen* gen, SKDUint64 ref);
SKDLength skd_llvmbc_mark(const SKDLLVMBCGen* gen);
SKDUint64 skd_llvmbc_string_(SKDLLVMBCGen* gen, SKDString text);
SKDString skd_llvmbc_format_(SKDLLVMBCGen* gen, SKDString format, const SKDAny* args,
                             SKDLength count);
SKDUint64 skd_llvmbc_node(SKDLLVMBCGen* gen, const SKDUint64* operands, SKDLength count);
SKDUint64 skd_llvmbc_node_from(SKDLLVMBCGen* gen, SKDLength mark);
void skd_llvmbc_named_list(SKDLLVMBCGen* gen, SKDString name, SKDLength mark);
void skd_llvmbc_named_from(SKDLLVMBCGen* gen, SKDString name, SKDLength mark);
SKDUint64 skd_llvmbc_entry_node(SKDLLVMBCGen* gen);
SKDUint64 skd_llvmbc_write_module(SKDLLVMBCGen* gen, SKDString triple, SKDString layout);
SKDUint32 skd_llvmbc_math(const SKDLLVMBCGen* gen);
SKDUint32 skd_llvmbc_int(SKDLLVMBCGen* gen, SKDUint32 bits);
SKDUint32 skd_llvmbc_scalar(SKDLLVMBCGen* gen, SKDScalarType scalar);
SKDString skd_llvmbc_overload(SKDUint8* text, SKDScalarType scalar, SKDUint32 lanes);
SKDUint32 skd_llvmbc_vector(SKDLLVMBCGen* gen, SKDUint32 count, SKDUint32 elem);
SKDUint32 skd_llvmbc_array(SKDLLVMBCGen* gen, SKDUint64 count, SKDUint32 elem);
SKDUint32 skd_llvmbc_pointer(SKDLLVMBCGen* gen, SKDUint32 target, SKDUint32 space);
SKDUint32 skd_llvmbc_named_struct(SKDLLVMBCGen* gen, SKDString name, const SKDUint32* fields,
                                  SKDLength count);
SKDUint32 skd_llvmbc_opaque(SKDLLVMBCGen* gen, SKDString name);
SKDUint32 skd_llvmbc_struct(SKDLLVMBCGen* gen, const SKDUint32* fields, SKDLength count,
                            SKDBool packed);
SKDUint64 skd_llvmbc_intrinsic(SKDLLVMBCGen* gen, SKDString name, SKDUint32 result,
                               SKDLLVMBCValues args, SKDUint32 attributes);
SKDUint64 skd_llvmbc_constant_int(SKDLLVMBCGen* gen, SKDUint32 bits, SKDUint64 value);
SKDUint64 skd_llvmbc_constant_undef(SKDLLVMBCGen* gen, SKDUint32 type);
SKDUint64 skd_llvmbc_constant_null(SKDLLVMBCGen* gen, SKDUint32 type);
SKDUint64 skd_llvmbc_constant_number(SKDLLVMBCGen* gen, SKDScalarType scalar, SKDUint64 imm);
SKDUint64 skd_llvmbc_constant_aggregate(SKDLLVMBCGen* gen, SKDUint32 type, SKDLLVMBCValues values);
SKDUint64 skd_llvmbc_value_node(SKDLLVMBCGen* gen, SKDUint32 type, SKDUint64 value);
SKDUint64 skd_llvmbc_int_node(SKDLLVMBCGen* gen, SKDUint32 bits, SKDUint64 value);
SKDUint64 skd_llvmbc_extract_element(SKDLLVMBCGen* gen, SKDUint32 type, SKDUint64 vector,
                                     SKDUint64 lane);
SKDUint64 skd_llvmbc_extract_element_at(SKDLLVMBCGen* gen, SKDUint32 type, SKDUint64 vector,
                                        SKDUint64 index);
SKDUint64 skd_llvmbc_build_vector(SKDLLVMBCGen* gen, SKDUint32 type, SKDLLVMBCValues parts);
SKDUint64 skd_llvmbc_op(SKDLLVMBCGen* gen, SKDIROpcode opcode, SKDUint64 a, SKDUint64 b);
SKDUint64 skd_llvmbc_cast(SKDLLVMBCGen* gen, SKDUint64 value, SKDUint32 type, SKDUint32 code);
SKDUint64 skd_llvmbc_compare_null(SKDLLVMBCGen* gen, SKDUint64 value, SKDIROpcode opcode);
SKDUint64 skd_llvmbc_atomic(SKDLLVMBCGen* gen, SKDLLVMBCAtomic operation, SKDUint64 pointer,
                            SKDUint64 value);
SKDUint64 skd_llvmbc_compare_exchange(SKDLLVMBCGen* gen, SKDUint64 pointer, SKDUint64 compare,
                                      SKDUint64 value);
SKDUint64 skd_llvmbc_alloca(SKDLLVMBCGen* gen, SKDUint32 allocated, SKDUint32 align);
SKDUint64 skd_llvmbc_local(SKDLLVMBCGen* gen, const SKDType* target);
SKDUint64 skd_llvmbc_load(SKDLLVMBCGen* gen, SKDUint64 pointer, SKDUint32 type, SKDUint32 align);
SKDUint64 skd_llvmbc_store(SKDLLVMBCGen* gen, SKDUint64 pointer, SKDUint64 value, SKDUint32 align);
void skd_llvmbc_map_value(SKDLLVMBCGen* gen, SKDIRValue value, SKDUint64 ref);
SKDUint64 skd_llvmbc_index_value(SKDLLVMBCGen* gen, const SKDIRInst* inst, SKDLength index,
                                 SKDUint32 bits);
SKDUint32 skd_llvmbc_scope(SKDLLVMBCGen* gen, const SKDIRInst* inst, SKDLength at);
SKDBool skd_llvmbc_uses_int(const SKDLLVMBCGen* gen, SKDUint32 bits);
SKDBool skd_llvmbc_uses_float(const SKDLLVMBCGen* gen, SKDUint32 bits);
SKDBool skd_llvmbc_uses_type(const SKDLLVMBCGen* gen, SKDUint32 type);

SKD_EXTERN_C_END

#if defined(__cplusplus)
template<SKDLength N, typename... T>
SKD_INLINE SKDString skd_llvmbc_format(SKDLLVMBCGen* gen, const char (&format)[N], const T&... args)
{
	const SKDAny any[] = { { SKD_NULLPTR, SKD_TAG_BOOL }, skd_any(args)... };
	return skd_llvmbc_format_(gen, skd_string_make((SKDUint8*)format, N - 1), any + 1, sizeof...(T));
}
#else
#define skd_llvmbc_format(gen, ...) skd_llvmbc_format_((gen), SKD_FMT_ARGS(__VA_ARGS__))
#endif

#endif
