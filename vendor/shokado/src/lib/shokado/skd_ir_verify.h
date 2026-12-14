#ifndef SKD_IR_VERIFY_H
#define SKD_IR_VERIFY_H

#include "skd_ir.h"

SKD_EXTERN_C_BEGIN

typedef struct SKDIRVerifier SKDIRVerifier;

struct SKDIRVerifier {
	SKDContext*                     ctx;
	const SKDIRModule*              module;
	const SKDIRFunction*            function;
	SKDString                       owner;        // function or global being verified, for reports
	SKDMap(const SKDType*, SKDBool) types;        // done when checked, backed by a scratch arena of the context
	SKDSet(SKDString)               nominals;     // backed by a scratch arena of the context
	SKDSet(SKDString)               imports;      // module names imported, backed by a scratch arena of the context
	const SKDAllocator*             allocator;
	SKDBitset                       defined;      // for the function being checked, backed by a scratch arena of the context
	SKDBitset                       ever_defined; // every value defined so far, backed by the same arena as defined
	SKDBitset                       owned;        // blocks some if or loop names, backed by the same arena as defined
	SKDBitset                       reached;      // blocks walked, backed by the same arena as defined
	SKDBitset                       constant;
	SKDBitset                       constructs;
	SKDVec(SKDIRValue)              scope;        // backed by a scratch arena of the context
	SKDVec(SKDUint32)               calls;
	SKDVec(SKDLength)               starts;
	SKDVec(SKDArg)                  bindings;     // backed by a scratch arena of the context
	SKDSet(const SKDType*)          scoped;       // backed by a scratch arena of the context
	SKDTable                        slots;
	SKDVec(SKDIROperandType)        operands;     // operands of the instruction being checked, backed by a scratch arena of the context
	SKDVec(const SKDType*)          results;      // backed by a scratch arena of the context
	SKDBool                         generic;
	SKDBool                         has_const_ops;
	SKDBool                         reads_unset;
};

SKD_API SKDStatus skd_ir_verify(const SKDIRModule* module, SKDContext* ctx);

SKD_API void skd_ir_verifier_init(SKDIRVerifier* verifier, const SKDIRModule* module,
                                  SKDContext* ctx);
SKD_API void skd_ir_verifier_fini(SKDIRVerifier* verifier);

// Verify 'function', defined after the rest of the module was verified.
SKD_API SKDStatus skd_ir_verify_function(SKDIRVerifier* verifier, const SKDIRFunction* function);

SKD_EXTERN_C_END

#endif
