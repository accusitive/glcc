#ifndef SKD_EVAL_H
#define SKD_EVAL_H

#include "skd_ir.h"
#include "skd_vm_loader.h"

SKD_EXTERN_C_BEGIN

typedef struct SKDEval SKDEval;

struct SKDEvalOptions {
	SKDUint64    steps; // maximum VM steps for compile-time evaluation
	SKDVMOptions vm;
};

struct SKDEval {
	SKDContext*       ctx;
	SKDIRModule       piece;
	SKDVMLoader       loader;
	SKDVec(SKDUint32) addresses;
	SKDUint64         steps;
	SKDUint32         undefined_function;
};

typedef struct SKDIRInstantiateOptions SKDIRInstantiateOptions;

struct SKDIRInstantiateOptions {
	SKDIRFeatures  features;
	SKDEvalOptions eval;
};

SKD_API SKDEvalOptions skd_eval_default_options(void);
SKD_API SKDIRInstantiateOptions skd_ir_instantiate_default_options(void);
SKD_API SKDStatus skd_ir_instantiate(const SKDIRInstantiateOptions* options, SKDIRModule* module,
                                     SKDContext* ctx);
void skd_eval_init(const SKDEvalOptions* options, SKDEval* evaluator, SKDContext* ctx);
void skd_eval_fini(SKDEval* evaluator);
void skd_eval_acquire(SKDEval* evaluator);
void skd_eval_release(SKDEval* evaluator);
SKDStatus skd_eval_call(SKDEval* evaluator, SKDIRModule* module, SKDUint32 function,
                        const SKDConst* args, SKDConst* result, SKDLocation from);

SKD_EXTERN_C_END

#endif
