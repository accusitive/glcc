#ifndef BTO_TEST_CMD_H
#define BTO_TEST_CMD_H

#include <skd_host.h>
#include <skd_gen.h>
#include <skd_arena.h>

#define SUITE_MODULES 8

typedef struct Suite        Suite;
typedef struct SuiteModules SuiteModules;
typedef struct Cmd          Cmd;

struct SuiteModules {
	SKDIRModule modules[SUITE_MODULES];
	SKDString   sources[SUITE_MODULES];
	SKDLength   count;
	SKDIRModule linked;
};

struct Suite {
	Host                  host;
	SKDStream*            out;
	SKDArena              arena;
	SKDString             std_path;
	SKDString             std_source;
	SKDIRModule           std;
	SKDStatus             std_status;
	SKDBool               std_tried;
	SKDVec(SKDDiagnostic) diagnostics;
	SKDLength             passed;
	SKDLength             failed;
	SKDUint64             started; // nanoseconds on the host clock when the test began
};

struct Cmd {
	SKDString name;
	SKDBool   (*run)(Suite* suite);
};

SKDBool suite_init(Suite* suite, SKDString std);
SKDBool suite_fini(Suite* suite);
void suite_begin(Suite* suite);
void suite_end(Suite* suite, SKDString name, SKDBool ok);
void suite_clear_diagnostics(Suite* suite);
SKDBool suite_reported(const Suite* suite, SKDString needle);
SKDIRFunction* suite_function(SKDIRFunctions functions, SKDString name, SKDUint32* id);

void suite_modules_init(SuiteModules* modules, SKDContext* ctx);
void suite_modules_fini(SuiteModules* modules);
const SKDIRModule* suite_std(Suite* suite);
SKDStatus suite_build(Suite* suite, SuiteModules* modules, SKDString path, SKDIRModule** module);
SKDStatus suite_load(Suite* suite, SuiteModules* modules, SKDString path);
SKDStatus suite_sema(SKDString path, SKDString source, SKDIRModules imports, SKDIRModule* module,
                     SKDContext* ctx);
SKDStatus suite_write_image(Suite* suite, const SKDIRModule* module, SKDString* bytes);
SKDStatus suite_gen(Suite* suite, const SKDIRModule* module, SKDString target,
                    const SKDGenOptions* options, SKDStream* stream);
SKDStatus suite_generate(Suite* suite, const SKDIRModule* module, SKDString target, SKDString entry,
                         const SKDGenOptions* device, SKDString* code);

void suite_compile(Suite* suite, SKDString path);
void suite_verify(Suite* suite, SKDString path);
void suite_execute(Suite* suite, const Cmd* cmd);

extern const Cmd CMD_BITSET;
extern const Cmd CMD_EVAL;
extern const Cmd CMD_EXCEPT;
extern const Cmd CMD_LITERALS;
extern const Cmd CMD_VM;
extern const Cmd CMD_OOM;
extern const Cmd CMD_VERIFY;

#define suite_fail(suite, ...) \
	(skd_report(&(suite)->host.context, skd_diagnostic_bare(SKD_STATUS_INVALID), __VA_ARGS__), \
		false)

#endif
