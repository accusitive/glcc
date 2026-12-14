#ifndef SKD_HOST_H
#define SKD_HOST_H

#include "skd_system.h"
#include "skd_context.h"
#include "skd_stream.h"
#include "skd_ir.h"

SKD_EXTERN_C_BEGIN

// Host glue between the Shokado system interfaces and the C standard library, shared by every
// program in src/bin. Only skd_host.c touches the C library. Paths are strings, and "-" means stdin
// for an input and stdout for an output.

#define HOST_LIMIT 64

typedef struct Host       Host;
typedef struct HostChoice HostChoice;
typedef struct HostOption HostOption;
typedef struct HostCLI    HostCLI;

typedef SKDStatus (*HostAction)(Host* host, SKDIRModule* module);
typedef SKDBool (*HostOptionParse)(SKDString name, SKDString value, void* target);

enum HostOptionKind {
	HOST_OPT_BOOL,   // --flag (no value; sets SKDBool* target to true)
	HOST_OPT_STRING, // -k VALUE or --name=VALUE (non-empty; sets SKDString* target)
	HOST_OPT_CHOICE, // --name=VALUE matched fold-insensitively in choices[]; sets SKDUint32* target
	HOST_OPT_MATH,   // --math-flags=FLAGS; sets SKDUint32* target
	HOST_OPT_U64,    // --name=N integer in [min, max]; sets SKDUint64* target
	HOST_OPT_CUSTOM  // -k VALUE or --name=VALUE; calls parse(name, value, target)
};
typedef enum HostOptionKind HostOptionKind;

struct HostChoice {
	SKDString name;
	SKDUint32 value;
};

struct HostOption {
	SKDString         name;   // '_' matches '-' on the CLI and prints as '-'
	SKDString         meta;   // placeholder shown in usage, or "" for flags
	HostOptionKind    kind;
	SKDBool           unique; // reject when given more than once
	void*             target;
	SKDBool*          seen;   // optional: set to true when the option is given
	const HostChoice* choices;
	SKDLength         n_choices;
	SKDUint64         min;
	SKDUint64         max;
	HostOptionParse   parse;
};

struct HostCLI {
	SKDString         program;
	SKDString         position; // positional operand placeholder in usage, or ""
	const HostOption* options;
	SKDLength         n_options;
	SKDLength         min_paths;
	SKDLength         max_paths;
	SKDString*        paths;
	SKDLength*        n_paths;
};

#define HOST_OPTION_BOOL(name, target) \
	{ SKD_STRING_INIT(name), SKD_STRING_INIT(""), HOST_OPT_BOOL, false, (target), SKD_NULLPTR, \
	  SKD_NULLPTR, 0, 0, 0, SKD_NULLPTR }
#define HOST_OPTION_STRING(name, meta, unique, target) \
	{ SKD_STRING_INIT(name), SKD_STRING_INIT(meta), HOST_OPT_STRING, (unique), (target), \
	  SKD_NULLPTR, SKD_NULLPTR, 0, 0, 0, SKD_NULLPTR }
#define HOST_OPTION_CHOICE(name, meta, target, seen, choices) \
	{ SKD_STRING_INIT(name), SKD_STRING_INIT(meta), HOST_OPT_CHOICE, false, (target), (seen), \
	  (choices), SKD_COUNTOF(choices), 0, 0, SKD_NULLPTR }
#define HOST_OPTION_MATH(target, seen) \
	{ SKD_STRING_INIT("--math-flags"), SKD_STRING_INIT("FLAGS"), HOST_OPT_MATH, false, (target), \
	  (seen), SKD_NULLPTR, 0, 0, 0, SKD_NULLPTR }
#define HOST_OPTION_U64(name, meta, target, seen, min, max) \
	{ SKD_STRING_INIT(name), SKD_STRING_INIT(meta), HOST_OPT_U64, false, (target), (seen), \
	  SKD_NULLPTR, 0, (min), (max), SKD_NULLPTR }
#define HOST_OPTION_CUSTOM(name, meta, target, parse) \
	{ SKD_STRING_INIT(name), SKD_STRING_INIT(meta), HOST_OPT_CUSTOM, false, (target), SKD_NULLPTR, \
	  SKD_NULLPTR, 0, 0, 0, (parse) }
#define HOST_OPTION_OUTPUT(host) \
	HOST_OPTION_STRING("-o", "PATH", true, &(host)->output)
#define HOST_OPTION_PROFILE(host) \
	HOST_OPTION_CUSTOM("--profile", "PATH", (host), host_option_profile)

struct Host {
	SKDAllocator  heap;
	SKDFilesystem filesystem;
	SKDClock      clock;
	SKDSystem     system;   // wired to heap and filesystem, and to clock with a profile
	SKDReporter   reporter; // diagnostics printed to stderr
	SKDContext    context;  // built on system and reporter
	SKDString     file;     // file shown for a diagnostic without one, or empty
	SKDString     profile;  // where the stages timed are written, or empty
	SKDString     output;   // given with -o, or empty
	SKDString     paths[HOST_LIMIT];
	SKDLength     n_paths;
};

void* host_alloc(void* udata, SKDLength size, SKDLength alignment);
void* host_realloc(void* udata, void* data, SKDLength old_size, SKDLength new_size,
                   SKDLength alignment);
void host_free(void* udata, void* data, SKDLength size, SKDLength alignment);
SKDAllocator host_heap(void);

SKDStream* host_stdin(void);
SKDStream* host_stdout(void);
SKDStream* host_stderr(void);
SKDStatus host_discard(SKDStream* stream, SKDOffset offset, const void* data, SKDUint64 length);
SKDBool host_flush(void);
void host_print_option(SKDString name);
int host_print_usage(SKDString text);
int host_cli_usage(const HostCLI* cli);

SKDString host_string(const char* text);
void host_free_string(SKDString string);
SKDBool host_is_stdio(SKDString path);
SKDString host_display_name(SKDString path);
SKDBool host_option_profile(SKDString name, SKDString value, void* target);
SKDBool host_parse_math(SKDString list, SKDUint32* flags);
SKDBool host_parse_options(const HostCLI* cli, int argc, char** argv);
SKDBool host_alloc_output_name(SKDString input, SKDString from, SKDString to, SKDString* name);
SKDBool host_alloc_program_directory(SKDString* directory);

void host_init(Host* host);
void host_fini(Host* host);
int host_exit(Host* host, SKDStatus status);
int host_main(int argc, char** argv, SKDString name, HostAction action);
void host_print_diagnostic(SKDStream* out, SKDString file, const SKDDiagnostic* diagnostic);
void host_display(void* udata, const SKDDiagnostic* diagnostic);
SKDStatus host_report(Host* host, SKDString path, SKDStatus status);
SKDStatus host_open(Host* host, SKDString path, SKDFileStream* output);
SKDStatus host_close(const Host* host, SKDString path, SKDFileStream* output);

SKDStatus bytecode_write(Host* host, const SKDIRModule* module, SKDString path);
SKDStatus bytecode_read(Host* host, SKDString path, SKDIRModule* module);
SKDStatus bytecode_read_memory(SKDIRModule* module, SKDString bytes, SKDContext* ctx);
SKDStatus bytecode_copy(SKDIRModule* to, const SKDIRModule* from, SKDContext* ctx);

SKD_EXTERN_C_END

#endif
