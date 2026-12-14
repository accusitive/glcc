#ifndef BTO_COMPILE_H
#define BTO_COMPILE_H

#include "bto_parse.h"
#include "bto_sema.h"

SKD_EXTERN_C_BEGIN

// Front-end entry points for parsing, type-checking, and compiling Bento into IR.

typedef struct BTOParseOptions   BTOParseOptions;
typedef struct BTOCompileOptions BTOCompileOptions;

// Callback invoked by bto_parse to load each module imported by the source and transitively by
// those modules. Returns SKD_STATUS_OK and stores the loaded module in '*module' on success.
typedef SKDStatus (*BTOImportFn)(void* udata, SKDString name, SKDDiagnostic at,
                                 const SKDIRModule** module);
typedef SKDClosure(BTOImportFn) BTOImport;

struct BTOParseOptions {
	SKDString      name;    // source file name for diagnostics
	SKDString      source;  // Bento source text
	SKDEvalOptions eval;    // limits for const fn evaluation during type checking
	SKDIRModules   imports; // modules already loaded and available to 'import'
	BTOImport      import;  // optional callback to load imported modules on demand
};

struct BTOCompileOptions {
	const BTOAST*  ast;  // parsed and type-checked AST from bto_parse
	SKDEvalOptions eval; // limits for instantiation-time evaluation
};

SKD_API BTOParseOptions bto_parse_default_options(void);
SKD_API BTOCompileOptions bto_compile_default_options(void);

// Parse and type-check 'options->source' into an uninitialized 'ast'. 'ast' is initialized whether
// or not parsing succeeds and must be finalized with bto_ast_fini.
SKD_API SKDStatus bto_parse(const BTOParseOptions* options, BTOAST* ast, SKDContext* ctx);

// Compile the type-checked 'options->ast' into an uninitialized 'module'. 'module' is initialized
// whether or not compilation succeeds and must be finalized with skd_ir_module_fini.
SKD_API SKDStatus bto_compile(const BTOCompileOptions* options, SKDIRModule* module,
                              SKDContext* ctx);

SKD_EXTERN_C_END

#endif
