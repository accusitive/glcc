#ifndef SKD_IR_INSTANCE_H
#define SKD_IR_INSTANCE_H

#include "skd_ir.h"
#include "skd_ir_eval.h"
#include "skd_eval.h"
#include "skd_ir_verify.h"

SKD_EXTERN_C_BEGIN

typedef struct SKDIRInstancer SKDIRInstancer;
typedef struct SKDIRResolved  SKDIRResolved;
typedef SKDSlice(const SKDUint64) SKDIRCloneKey;

struct SKDIRResolved {
	SKDUint32      template_id;
	const SKDType* instance;
};

struct SKDIRInstancer {
	SKDContext*                            ctx;
	SKDIRModule*                           module;
	SKDIRBuilder*                          builder;
	SKDEval*                               evaluator;
	SKDIRLocate                            locate;
	const SKDAllocator*                    allocator;
	SKDMap(SKDIRCloneKey, SKDUint32)       clones;                 // made for a template and type, or a function and its argument roots
	SKDMap(const SKDType*, SKDIRResolved)  resolved_callees;       // by the function type named
	SKDLength                              n_functions;
	SKDLength                              n_templates;
	SKDUint64                              n_values;
	SKDUint64                              n_cloned_values;
	SKDUint64                              max_cloned_values;
	SKDLength                              instantiation_depth;
	SKDVec(SKDIROperand)                   built_values;           // by template value, backed by a scratch arena of the context
	SKDVec(const SKDIRInst*)               pending_phis;           // backed by a scratch arena of the context
	SKDMap(const SKDType*, const SKDType*) substituted;            // types of this instance, backed by a scratch arena of the context
	SKDVec(SKDIROperand)                   runtime_steps;          // of the call being cloned for, backed by a scratch arena of the context
	SKDVec(SKDConst)                       constants;              // by template value, backed by a scratch arena of the context
	SKDVec(SKDUint8)                       phi_jumped_arms;        // by template value, backed by a scratch arena of the context
	SKDVec(SKDUint64)                      iv_values;              // of the loop.consts being unrolled, backed by a scratch arena of the context
	SKDVec(SKDUint64)                      key;                    // of the clone being looked up, backed by a scratch arena of the context
	SKDVec(SKDUint32)                      pending_instantiations; // backed by a scratch arena of the context
	SKDBitset                              pending;
	SKDVec(SKDUint32)                      callers_to_clone_for;   // backed by a scratch arena of the context
	SKDVec(SKDIRValue)                     dropped_args;
	SKDVec(SKDUint32)                      value_uses;
	SKDArena*                              scratch;
	SKDStack*                              stack;                  // of the execute the instancer runs in
	SKDBitset                              unknown;                // by template value, set when it depends on a constant with no value yet, backed by SKDIRInstancer::scratch
	SKDIREval                              eval;
	SKDIRVerifier                          verifier;               // of instances of templates read from an image
	const SKDArg*                          bindings;
	SKDUint64                              latch_value;
	SKDLength                              loop_unrolls;
	SKDUint8                               jumped_arms;
	SKDBool                                unreachable;
	SKDBool                                loop_breaks;
	SKDBool                                latched;
};

void skd_ir_instancer_init(SKDIRInstancer* instancer, SKDIRBuilder* builder,
                           const SKDAllocator* allocator, SKDEval* evaluator);
void skd_ir_instancer_fini(SKDIRInstancer* instancer);
SKDBool skd_ir_instancer_instantiate(SKDIRInstancer* instancer, SKDStack* stack);
SKDBool skd_ir_instancer_request(SKDIRInstancer* instancer, SKDStack* stack, SKDUint32 template_id,
                                 const SKDType* type, SKDLocation at, SKDUint32* id);

SKD_EXTERN_C_END

#endif
