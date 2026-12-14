#ifndef BTO_SEMA_H
#define BTO_SEMA_H

#include "skd_eval.h"

SKD_EXTERN_C_BEGIN

// Semantic analysis pass. Responsible for resolving names, checking types, and folding constants,
// annotating the AST with resolved types and targets.

typedef struct BTOAST         BTOAST;
typedef struct BTOSemaOptions BTOSemaOptions;

struct BTOSemaOptions {
	BTOAST*        ast;
	SKDEvalOptions eval;
	SKDIRModules   imports;
};

SKD_API BTOSemaOptions bto_sema_default_options(void);
SKD_API SKDStatus bto_sema(const BTOSemaOptions* options, SKDContext* ctx);

SKD_EXTERN_C_END

#endif
