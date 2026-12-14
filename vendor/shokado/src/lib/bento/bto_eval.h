#ifndef BTO_EVAL_H
#define BTO_EVAL_H

#include "bto_parse.h"
#include "skd_link.h"
#include "skd_eval.h"

SKD_EXTERN_C_BEGIN

typedef struct BTOBuild       BTOBuild;
typedef struct BTOEval        BTOEval;
typedef struct BTOEvalOptions BTOEvalOptions;

struct BTOEvalOptions {
	const BTOAST*  ast;
	SKDIRModules   imports;
	SKDEvalOptions eval;
};

struct BTOEval {
	SKDContext*   ctx;
	const BTOAST* ast;
	SKDIRModules  imports;
	SKDIRModule   home;  // private IR module built for 'const fn' evaluation
	BTOBuild*     build; // builder into 'home'
	SKDIRModule   module;
	SKDEval       evaluator;
	SKDIRBuilder  builder;
	SKDLinker     linker;
	SKDArena*     scratch;
	SKDBool       linked;
};

void bto_eval_init(const BTOEvalOptions* options, BTOEval* eval, SKDContext* ctx);
void bto_eval_fini(BTOEval* eval);
void bto_eval_acquire(BTOEval* eval);
void bto_eval_release(BTOEval* eval);
SKDBool bto_eval_has(const BTOEval* eval, const BTOASTNode* fn, SKDUint32* id);
SKDStatus bto_eval_build(BTOEval* eval, BTOASTNodes fns);
const SKDType* bto_eval_instance_of(BTOEval* eval, const BTOASTNode* call);
SKDStatus bto_eval_call(BTOEval* eval, SKDUint32 function, const SKDType* instance,
                        const SKDConst* args, SKDConst* result, SKDLocation from);

SKD_EXTERN_C_END

#endif
