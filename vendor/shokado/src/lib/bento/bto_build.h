#ifndef BTO_BUILD_H
#define BTO_BUILD_H

#include "bto_parse.h"

SKD_EXTERN_C_BEGIN

typedef struct SKDIRModule    SKDIRModule;
typedef struct SKDEvalOptions SKDEvalOptions;

typedef struct BTOBuild BTOBuild;

BTOBuild* bto_build_new(const BTOAST* ast, SKDIRModule* module, SKDContext* ctx);
void bto_build_delete(BTOBuild* build);
SKDStatus bto_build_part(BTOBuild* build, BTOASTNodes fns);
SKDBool bto_build_find_function(const BTOBuild* build, const BTOASTNode* fn, SKDUint32* id);
const SKDType* bto_build_instance_of(BTOBuild* build, const BTOASTNode* call);
SKDStatus bto_build_rest(BTOBuild* build);

SKD_EXTERN_C_END

#endif
