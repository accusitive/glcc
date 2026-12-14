#include "cmd.h"

#include <bto_compile.h>
#include <skd_link.h>
#include <skd_opt.h>
#include <skd_gen.h>
#include <skd_ir_image.h>
#include <skd_ir_verify.h>

#define SUITE_CHUNK ((SKDLength)1 << 20)

static SKDString suite_clone(Suite* suite, SKDString text) {
	const SKDLength length = skd_string_length(text);
	SKDUint8* const data = (SKDUint8*)skd_arena_alloc(&suite->arena, length, 16);
	if (data) {
		skd_memory_copy(data, skd_slice_data(text), length);
	}
	return skd_string_make(data, data ? length : 0);
}

static void suite_display(void* udata, const SKDDiagnostic* diagnostic) {
	Suite* const suite = (Suite*)udata;
	SKDDiagnostic copy = *diagnostic;
	copy.file = suite_clone(suite, diagnostic->file);
	copy.message = suite_clone(suite, diagnostic->message);
	if (!skd_vec_push(SKD_NULLPTR, suite->diagnostics, copy)) {
		host_display(&suite->host, diagnostic);
	}
}

SKDBool suite_init(Suite* suite, SKDString std) {
	skd_memory_fill(suite, 0, sizeof *suite);
	host_init(&suite->host);
	suite->host.reporter.display = suite_display;
	suite->host.reporter.udata = suite;
	suite->out = host_stdout();
	skd_arena_init(&suite->arena, &suite->host.heap, SUITE_CHUNK);
	skd_ir_module_init(&suite->std, &suite->host.context);
	suite->std_path = std;
	return skd_vec_new(SKD_NULLPTR, suite->diagnostics, &suite->host.heap, 64);
}

SKDBool suite_fini(Suite* suite) {
	const SKDBool ok = suite->failed == 0;
	skd_fmt(suite->out, "{} passed, {} failed\n", suite->passed, suite->failed);
	skd_vec_delete(suite->diagnostics);
	skd_ir_module_fini(&suite->std);
	const SKDString source = suite->std_source;
	skd_free(&suite->host.heap, skd_slice_data(source), skd_string_length(source), 16);
	skd_arena_fini(&suite->arena);
	host_fini(&suite->host);
	return ok;
}

void suite_begin(Suite* suite) {
	const SKDClock* const clock = &suite->host.clock;
	skd_vec_clear(suite->diagnostics);
	skd_arena_reset(&suite->arena);
	suite->started = clock->now(clock->udata);
}

void suite_end(Suite* suite, SKDString name, SKDBool ok) {
	const SKDClock* const clock = &suite->host.clock;
	const SKDUint64 took = (clock->now(clock->udata) - suite->started + 500000u) / 1000000u;
	SKDStream* const out = suite->out;
	if (ok) {
		suite->passed++;
		skd_fmt(out, "ok   {} {}ms\n", name, took);
		return;
	}
	suite->failed++;
	skd_fmt(out, "FAIL {} {}ms\n", name, took);
	for skd_vec_each(const SKDDiagnostic, diagnostic, suite->diagnostics) {
		skd_stream_print(out, SKD_STRING("  "));
		host_print_diagnostic(out, diagnostic->file, diagnostic);
	}
}

void suite_clear_diagnostics(Suite* suite) {
	skd_vec_clear(suite->diagnostics);
}

SKDBool suite_reported(const Suite* suite, SKDString needle) {
	SKDLength at = 0;
	for skd_vec_each(const SKDDiagnostic, diagnostic, suite->diagnostics) {
		if (skd_string_find(diagnostic->message, needle, &at)) {
			return true;
		}
	}
	return false;
}

SKDIRFunction* suite_function(SKDIRFunctions functions, SKDString name, SKDUint32* id) {
	for skd_slice_enumerate(i, functions) {
		SKDIRFunction* const fn = skd_slice_load(functions, i);
		if (skd_string_equal(fn->symbol.name, name)) {
			if (id) {
				*id = (SKDUint32)i;
			}
			return fn;
		}
	}
	return SKD_NULLPTR;
}

static SKDStatus suite_copy_result(Suite* suite, SKDBufferStream* buffer, SKDStatus status,
                                   SKDString* text)
{
	SKDString made = skd_string_make(SKD_NULLPTR, 0);
	status = status == SKD_STATUS_OK ? skd_buffer_stream_result(buffer, &made) : status;
	*text = status == SKD_STATUS_OK ? suite_clone(suite, made) : skd_string_make(SKD_NULLPTR, 0);
	skd_buffer_stream_fini(buffer);
	if (status != SKD_STATUS_OK || skd_slice_data(*text)) {
		return status;
	}
	skd_raise(&suite->host.context, SKD_STATUS_OOM);
	return SKD_STATUS_OOM;
}

static SKDStatus suite_print(Suite* suite, const SKDIRModule* module, SKDString* text) {
	SKDBufferStream buffer;
	skd_ir_print(skd_buffer_stream_init(&buffer, SKD_NULLPTR, &suite->host.heap), module);
	return suite_copy_result(suite, &buffer, SKD_STATUS_OK, text);
}

SKDStatus suite_write_image(Suite* suite, const SKDIRModule* module, SKDString* bytes) {
	SKDBufferStream buffer;
	SKDStream* const stream = skd_buffer_stream_init(&buffer, SKD_NULLPTR, &suite->host.heap);
	const SKDStatus status = skd_ir_image_write(module, stream, &suite->host.context);
	return suite_copy_result(suite, &buffer, status, bytes);
}

SKDStatus suite_gen(Suite* suite, const SKDIRModule* module, SKDString target,
                    const SKDGenOptions* options, SKDStream* stream)
{
	SKDContext* const ctx = &suite->host.context;
	SKDIRModule clone;
	skd_ir_module_init(&clone, ctx);
	SKDStatus status = skd_ir_module_clone(&clone, module, ctx);
	SKDGenOptions gen = options ? *options : skd_gen_default_options();
	gen.target = target;
	status = status == SKD_STATUS_OK ? skd_gen(&gen, &clone, stream, ctx) : status;
	skd_ir_module_fini(&clone);
	return status;
}

SKDStatus suite_generate(Suite* suite, const SKDIRModule* module, SKDString target, SKDString entry,
                         const SKDGenOptions* device, SKDString* code)
{
	SKDBufferStream buffer;
	SKDGenOptions options = *device;
	options.entry = entry;
	options.opt = SKD_OPT_ALL;
	SKDStream* const stream = skd_buffer_stream_init(&buffer, SKD_NULLPTR, &suite->host.heap);
	const SKDStatus status = suite_gen(suite, module, target, &options, stream);
	return suite_copy_result(suite, &buffer, status, code);
}

void suite_modules_init(SuiteModules* modules, SKDContext* ctx) {
	modules->count = 0;
	skd_ir_module_init(&modules->linked, ctx);
}

void suite_modules_fini(SuiteModules* modules) {
	for (SKDLength n = modules->count, i = 0; i < n; i++) {
		skd_ir_module_fini(&modules->modules[i]);
	}
	skd_ir_module_fini(&modules->linked);
}

SKDStatus suite_sema(SKDString path, SKDString source, SKDIRModules imports, SKDIRModule* module,
                     SKDContext* ctx)
{
	BTOAST ast;
	BTOParseOptions parse = bto_parse_default_options();
	parse.name = path;
	parse.source = source;
	parse.imports = imports;
	SKDStatus status = bto_parse(&parse, &ast, ctx);
	if (status == SKD_STATUS_OK) {
		BTOCompileOptions compile = bto_compile_default_options();
		compile.ast = &ast;
		status = bto_compile(&compile, module, ctx);
	}
	bto_ast_fini(&ast);
	return status;
}

static SKDStatus suite_load_std(Suite* suite) {
	SKDContext* const ctx = &suite->host.context;
	const SKDIRModules none = { SKD_NULLPTR, 0 };
	if (suite->std_tried) {
		return suite->std_status;
	}
	suite->std_tried = true;
	SKDStatus status = skd_file_load(ctx, suite->host.system.filesystem, suite->std_path,
		&suite->host.heap, &suite->std_source);
	if (status != SKD_STATUS_OK) {
		(void)suite_fail(suite, "{}: {}", suite->std_path, skd_status_string(status));
		return suite->std_status = status;
	}
	return suite->std_status = suite_sema(suite->std_path, suite->std_source, none, &suite->std, ctx);
}

const SKDIRModule* suite_std(Suite* suite) {
	return suite_load_std(suite) == SKD_STATUS_OK ? &suite->std : SKD_NULLPTR;
}

static SKDIRModule* suite_find(SuiteModules* modules, SKDString name) {
	for (SKDLength n = modules->count, i = 0; i < n; i++) {
		if (skd_string_equal(modules->modules[i].name, name)) {
			return &modules->modules[i];
		}
	}
	return SKD_NULLPTR;
}

static SKDStatus suite_sibling(Suite* suite, SKDString path, SKDString name, SKDString* sibling) {
	SKDBufferStream buffer;
	SKDLength cut = skd_string_length(path);
	for (; cut != 0 && skd_slice_load(path, cut - 1) != '/'; cut--) {
	}
	SKDStream* const stream = skd_buffer_stream_init(&buffer, SKD_NULLPTR, &suite->host.heap);
	const SKDString prefix = skd_string_slice(path, 0, cut);
	skd_fmt(stream, "{}{}.bento", prefix, name);
	return suite_copy_result(suite, &buffer, SKD_STATUS_OK, sibling);
}

typedef struct SuiteImport SuiteImport;

struct SuiteImport {
	Suite*        suite;
	SuiteModules* modules;
	SKDString     path;
};

static SKDStatus suite_import(void* udata, SKDString name, SKDDiagnostic at,
                              const SKDIRModule** out)
{
	SuiteImport* const import = (SuiteImport*)udata;
	SKDIRModule* module = &import->suite->std;
	SKDString sibling;
	SKDStatus status = SKD_STATUS_OK;
	(void)at;
	if (skd_string_equal(name, SKD_STRING("std"))) {
		status = suite_load_std(import->suite);
	} else if (!(module = suite_find(import->modules, name))) {
		status = suite_sibling(import->suite, import->path, name, &sibling);
		status = status == SKD_STATUS_OK
			? suite_build(import->suite, import->modules, sibling, &module)
			: status;
	}
	*out = module;
	return status;
}

static SKDIRModule* suite_add_module(Suite* suite, SuiteModules* modules, SKDString path) {
	if (modules->count == SUITE_MODULES) {
		(void)suite_fail(suite, "{} needs more than {} modules", path, (SKDUint32)SUITE_MODULES);
		return SKD_NULLPTR;
	}
	SKDIRModule* const module = &modules->modules[modules->count];
	modules->sources[modules->count++] = skd_string_make(SKD_NULLPTR, 0);
	skd_ir_module_init(module, &suite->host.context);
	return module;
}

static SKDStatus suite_read_file(Suite* suite, SKDString path, SKDString* bytes) {
	const SKDStatus status = skd_file_load(SKD_NULLPTR, suite->host.system.filesystem, path,
		&suite->arena.allocator, bytes);
	if (status != SKD_STATUS_OK) {
		(void)suite_fail(suite, "{}: {}", path, skd_status_string(status));
	}
	return status;
}

SKDStatus suite_build(Suite* suite, SuiteModules* modules, SKDString path, SKDIRModule** module) {
	SKDContext* const ctx = &suite->host.context;
	SKDString source;
	const SKDLength slot = modules->count;
	if (!(*module = suite_add_module(suite, modules, path))) {
		return SKD_STATUS_INVALID;
	}
	const SKDStatus status = suite_read_file(suite, path, &source);
	if (status != SKD_STATUS_OK) {
		return status;
	}
	modules->sources[slot] = source;
	SuiteImport import = { suite, modules, path };
	BTOAST ast;
	BTOParseOptions parse = bto_parse_default_options();
	parse.name = path;
	parse.source = source;
	parse.import = skd_agg(BTOImport){ suite_import, &import };
	SKDStatus result = bto_parse(&parse, &ast, ctx);
	if (result == SKD_STATUS_OK) {
		BTOCompileOptions compile = bto_compile_default_options();
		compile.ast = &ast;
		result = bto_compile(&compile, *module, ctx);
	}
	bto_ast_fini(&ast);
	return result;
}

static SKDStatus suite_read(Suite* suite, SuiteModules* modules, SKDString path,
                            SKDIRModule** module)
{
	SKDString bytes;
	if (!(*module = suite_add_module(suite, modules, path))) {
		return SKD_STATUS_INVALID;
	}
	const SKDStatus status = suite_read_file(suite, path, &bytes);
	return status == SKD_STATUS_OK ? skd_ir_image_read(*module, bytes, &suite->host.context) : status;
}

static SKDBool suite_imports_std(const SKDIRModule* module) {
	for skd_slice_each(const SKDString, elem, module->imports) {
		if (skd_string_equal(*elem, SKD_STRING("std"))) {
			return true;
		}
	}
	return false;
}

SKDStatus suite_load(Suite* suite, SuiteModules* modules, SKDString path) {
	SKDContext* const ctx = &suite->host.context;
	const SKDIRModule* given[SUITE_MODULES + 1];
	SKDIRModule* module = SKD_NULLPTR;
	SKDBool std = false;
	SKDStatus status = skd_string_ends(path, SKD_STRING(".sbc"))
		? suite_read(suite, modules, path, &module)
		: suite_build(suite, modules, path, &module);
	if (status != SKD_STATUS_OK) {
		return status;
	}
	for (SKDLength n = modules->count, i = 0; i < n; i++) {
		given[i] = &modules->modules[i];
		std = std || suite_imports_std(given[i]);
		status = skd_ir_verify(&modules->modules[i], ctx);
		if (status != SKD_STATUS_OK) {
			return status;
		}
	}
	given[modules->count] = &suite->std;
	status = std ? suite_load_std(suite) : SKD_STATUS_OK;
	if (status == SKD_STATUS_OK) {
		SKDLinkOptions link = skd_link_default_options();
		link.modules = skd_agg(SKDIRModules){ given, modules->count + (std ? 1 : 0) };
		status = skd_link(&link, &modules->linked, ctx);
	}
	if (status == SKD_STATUS_OK) {
		status = skd_ir_verify(&modules->linked, ctx);
	}
	if (status == SKD_STATUS_OK) {
		status = skd_opt(SKD_NULLPTR, &modules->linked, SKD_NULLPTR, ctx);
	}
	return status == SKD_STATUS_OK ? skd_ir_verify(&modules->linked, ctx) : status;
}

static SKDBool suite_round_trip(Suite* suite, const SKDIRModule* module, SKDString what) {
	SKDContext* const ctx = &suite->host.context;
	SKDIRModule image;
	SKDIRModule clone;
	SKDString before;
	SKDString after;
	SKDString cloned;
	skd_ir_module_init(&image, ctx);
	skd_ir_module_init(&clone, ctx);
	const SKDBool ok = suite_print(suite, module, &before) == SKD_STATUS_OK
	                && bytecode_copy(&image, module, ctx) == SKD_STATUS_OK
	                && skd_ir_verify(&image, ctx) == SKD_STATUS_OK
	                && suite_print(suite, &image, &after) == SKD_STATUS_OK
	                && (skd_string_equal(before, after)
	                 || suite_fail(suite, "the {} IR changes through an image", what))
	                && skd_ir_module_clone(&clone, module, ctx) == SKD_STATUS_OK
	                && skd_ir_verify(&clone, ctx) == SKD_STATUS_OK
	                && suite_print(suite, &clone, &cloned) == SKD_STATUS_OK
	                && (skd_string_equal(before, cloned)
	                 || suite_fail(suite, "the {} IR changes through a clone", what));
	skd_ir_module_fini(&clone);
	skd_ir_module_fini(&image);
	return ok;
}

static SKDBool suite_check_lowering(Suite* suite, const SKDIRModule* module, SKDString what,
                                    SKDOptFlags opt)
{
	static const SKDString TARGETS[] = {
		SKD_STRING_INIT("glsl"), SKD_STRING_INIT("spirv"), SKD_STRING_INIT("air"),
		SKD_STRING_INIT("dxil")
	};
	SKDContext* const ctx = &suite->host.context;
	SKDGenOptions options = skd_gen_default_options();
	SKDString before;
	SKDString after;
	SKDBool ok = true;
	options.opt = opt;
	for (SKDLength n = SKD_COUNTOF(TARGETS), i = 0; ok && i < n; i++) {
		SKDIRModule clone;
		SKDGenOptions second = skd_gen_default_options();
		options.target = TARGETS[i];
		second.target = TARGETS[i];
		skd_ir_module_init(&clone, ctx);
		ok = (skd_ir_module_clone(&clone, module, ctx) == SKD_STATUS_OK
		   && skd_gen_lower(&options, &clone, ctx) == SKD_STATUS_OK
		   && skd_ir_verify(&clone, ctx) == SKD_STATUS_OK)
		  || suite_fail(suite, "the {} IR lowered for {} fails to verify", what, TARGETS[i]);
		ok = ok && ((suite_print(suite, &clone, &before) == SKD_STATUS_OK
		   && skd_gen_lower(&second, &clone, ctx) == SKD_STATUS_OK
		   && suite_print(suite, &clone, &after) == SKD_STATUS_OK
		   && skd_string_equal(before, after))
		  || suite_fail(suite, "the {} IR lowered for {} changes when lowered again", what,
			TARGETS[i]));
		skd_ir_module_fini(&clone);
	}
	return ok;
}

void suite_compile(Suite* suite, SKDString path) {
	SKDContext* const ctx = &suite->host.context;
	SuiteModules modules;
	SKDIRModule* module = SKD_NULLPTR;
	suite_begin(suite);
	suite_modules_init(&modules, ctx);
	const SKDBool ok = suite_build(suite, &modules, path, &module) == SKD_STATUS_OK
	                && skd_ir_verify(module, ctx) == SKD_STATUS_OK
	                && suite_round_trip(suite, module, SKD_STRING("raw"))
	                && suite_check_lowering(suite, module, SKD_STRING("raw"), 0)
	                && skd_opt(SKD_NULLPTR, module, SKD_NULLPTR, ctx) == SKD_STATUS_OK
	                && skd_ir_verify(module, ctx) == SKD_STATUS_OK
	                && suite_round_trip(suite, module, SKD_STRING("optimized"))
	                && suite_check_lowering(suite, module, SKD_STRING("optimized"), SKD_OPT_ALL);
	suite_modules_fini(&modules);
	suite_end(suite, path, ok);
}

void suite_verify(Suite* suite, SKDString path) {
	SKDContext* const ctx = &suite->host.context;
	SuiteModules modules;
	SKDIRModule* module = SKD_NULLPTR;
	suite_begin(suite);
	suite_modules_init(&modules, ctx);
	const SKDBool ok = suite_read(suite, &modules, path, &module) == SKD_STATUS_OK
	                && skd_ir_verify(module, ctx) == SKD_STATUS_OK
	                && suite_round_trip(suite, module, SKD_STRING("read"));
	suite_modules_fini(&modules);
	suite_end(suite, path, ok);
}

void suite_execute(Suite* suite, const Cmd* cmd) {
	suite_begin(suite);
	suite_end(suite, cmd->name, cmd->run(suite));
}
