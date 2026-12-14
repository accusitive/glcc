#ifndef SKD_IR_EVAL_H
#define SKD_IR_EVAL_H

#include "skd_ir.h"
#include "skd_const.h"

SKD_EXTERN_C_BEGIN

typedef struct SKDIREval SKDIREval;

typedef SKDUint32 SKDIREvalFlags;

enum SKDIREvalFlag {
	// Treat results that targets are allowed to compute differently, like the zero from
	// min(-0.0, 0.0), as unsupported.
	SKD_IR_EVAL_PORTABLE = 1u << 0
};

enum SKDIREvalResult {
	// Evaluated and written to 'out'.
	SKD_IR_EVAL_OK,
	// Not evaluated because an operand is unknown, the opcode is not implemented for these operands,
	// or the result differs by target under SKD_IR_EVAL_PORTABLE.
	SKD_IR_EVAL_UNSUPPORTED,
	// Undefined behaviour for these operands, as in a division by zero or a clamp with the low bound
	// above the high bound. The defined result is written to 'out' and a description to 'reason'.
	SKD_IR_EVAL_UNDEFINED
};
typedef enum SKDIREvalResult SKDIREvalResult;

struct SKDIREval {
	const SKDIRModule*   module;
	const SKDIRFunction* function;
	SKDUint32            fast;
	SKDIREvalFlags       flags;
};

SKDBool skd_ir_evaluates(SKDUint32 opcode);
SKDUint64 skd_ir_eval_canonicalize(const SKDIREval* eval, const SKDType* type, SKDUint64 lane);
SKDIREvalResult skd_ir_eval_opcode(const SKDIREval* eval, SKDIROpcode opcode, const SKDType* type,
                                   const SKDConst* operands, SKDLength count, SKDUint64* out,
                                   SKDString* reason);
SKDIREvalResult skd_ir_eval(const SKDIREval* eval, const SKDIRInst* inst, const SKDConst* operands,
                            SKDUint64* out, SKDConst* view, SKDString* reason);
SKDConst skd_ir_eval_operand(const SKDIRModule* module, const SKDIRFunction* function,
                             const SKDConst* constants, const SKDIRInst* inst, SKDLength index,
                             SKDUint64* storage);
SKDIREvalResult skd_ir_eval_value(SKDContext* ctx, const SKDIREval* eval, SKDConst* constants,
                                  const SKDIRInst* inst, const SKDAllocator* allocator,
                                  SKDString* reason);
SKDIROperand skd_ir_eval_literal(const SKDIREval* eval, const SKDType* type, SKDUint64 lane);
SKDBool skd_ir_eval_fold(const SKDIRModule* module, const SKDIRFunction* function,
                         const SKDIRInst* inst, SKDIROperand* folded);

SKD_EXTERN_C_END

#endif
