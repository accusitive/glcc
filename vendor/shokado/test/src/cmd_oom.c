#include "cmd.h"

#include <skd_opt.h>
#include <skd_link.h>
#include <skd_gen.h>
#include <skd_ir_verify.h>

typedef struct Oom Oom;
typedef SKDStatus (*OomStage)(const Oom* oom, SKDContext* ctx, SKDIRModule* modules);

struct Oom {
	SKDAllocator heap;
	SKDSystem    system;
	SKDReporter  reporter;
	SKDLength    calls;
	SKDLength    fail;
	SKDLength    blocks;
	SKDLength    bytes;
	SKDLength    reports;
	SKDLength    ooms;
	SKDBool      sticky;
	OomStage     stage;
	SKDLength    message_length;
	SKDUint8     message[256];
	SKDString    sources[2];
};

static const SKDString OOM_PATHS[2] = {
	SKD_STRING_INIT("cases/oom/lib.bento"), SKD_STRING_INIT("cases/oom/main.bento")
};

static SKDBool oom_fails(Oom* oom) {
	return ++oom->calls == oom->fail || (oom->sticky && oom->calls > oom->fail);
}

static void* oom_alloc(void* udata, SKDLength size, SKDLength alignment) {
	Oom* const oom = (Oom*)udata;
	void* const data = oom_fails(oom) ? SKD_NULLPTR : host_alloc(SKD_NULLPTR, size, alignment);
	oom->blocks += data ? 1 : 0;
	oom->bytes += data ? size : 0;
	return data;
}

static void* oom_realloc(void* udata, void* data, SKDLength old_size, SKDLength new_size,
                         SKDLength alignment)
{
	Oom* const oom = (Oom*)udata;
	void* const fresh = oom_fails(oom)
		? SKD_NULLPTR
		: host_realloc(SKD_NULLPTR, data, old_size, new_size, alignment);
	oom->bytes += fresh ? new_size - old_size : 0;
	return fresh;
}

static void oom_free(void* udata, void* data, SKDLength size, SKDLength alignment) {
	Oom* const oom = (Oom*)udata;
	oom->blocks--;
	oom->bytes -= size;
	host_free(SKD_NULLPTR, data, size, alignment);
}

static void oom_display(void* udata, const SKDDiagnostic* diag) {
	Oom* const oom = (Oom*)udata;
	oom->ooms += diag->status == SKD_STATUS_OOM ? 1 : 0;
	if (oom->reports++ == 0) {
		oom->message_length = SKD_MIN(skd_string_length(diag->message), sizeof oom->message);
		skd_memory_copy(oom->message, skd_slice_data(diag->message), oom->message_length);
	}
}

static SKDStatus oom_compile(SKDString path, SKDString source, SKDIRModules imports,
                             SKDIRModule* module, SKDContext* ctx)
{
	SKDStatus status = suite_sema(path, source, imports, module, ctx);
	if (status == SKD_STATUS_OK) {
		status = skd_ir_verify(module, ctx);
	}
	return status == SKD_STATUS_OK ? skd_opt(SKD_NULLPTR, module, SKD_NULLPTR, ctx) : status;
}

static SKDStatus oom_targets(const SKDIRModule* module, const SKDString* targets, SKDLength count,
                             SKDOptFlags opt, SKDStream* stream, SKDContext* ctx)
{
	SKDGenOptions options = skd_gen_default_options();
	options.entry = SKD_STRING("main");
	options.opt = opt;
	for (SKDLength i = 0; i < count; i++) {
		SKDIRModule clone;
		skd_ir_module_init(&clone, ctx);
		SKDStatus status = skd_ir_module_clone(&clone, module, ctx);
		if (status == SKD_STATUS_OK) {
			options.target = targets[i];
			status = skd_gen(&options, &clone, stream, ctx);
		}
		skd_ir_module_fini(&clone);
		if (status != SKD_STATUS_OK) {
			return status;
		}
	}
	return SKD_STATUS_OK;
}

static SKDStatus oom_dag(const Oom* oom, SKDContext* ctx, SKDIRModule* modules) {
	SKDIRModule* const module = &modules[0];
	const SKDType* types[41];
	SKDString names[2] = { SKD_STRING_INIT("a"), SKD_STRING_INIT("b") };
	SKDUint8 labels[SKD_COUNTOF(types)][2];
	SKDIRGlobal global;
	SKDIRGlobal* globals[1] = { &global };
	SKDStream stream;
	(void)oom;
	skd_memory_fill(&global, 0, sizeof global);
	types[0] = &SKD_TYPE_F32;
	for (SKDLength i = 1; i < SKD_COUNTOF(types); i++) {
		const SKDType* parts[2] = { types[i - 1], types[i - 1] };
		labels[i][0] = (SKDUint8)('A' + i / 26);
		labels[i][1] = (SKDUint8)('a' + i % 26);
		const SKDStructSpec spec = {
			skd_string_make(labels[i], 2), skd_agg(SKDTypes){ parts, 2 }, names, SKD_NULLPTR,
			skd_agg(SKDArgs){ SKD_NULLPTR, 0 }, 0, 0, SKD_LAYOUT_NONE
		};
		if (!skd_type_make_struct(SKD_NULLPTR, ctx, &module->arena.allocator, &spec, &types[i])) {
			return SKD_STATUS_OOM;
		}
	}
	global.symbol.name = SKD_STRING("g");
	global.symbol.type = types[SKD_COUNTOF(types) - 1];
	global.storage = SKD_IR_STORAGE_WORKGROUP;
	global.symbol.file = SKD_IR_FILE_NONE;
	module->globals = skd_agg(SKDIRGlobals){ globals, 1 };
	skd_stream_init(&stream, SKD_NULLPTR, host_discard);
	SKDGenOptions bto = skd_gen_default_options();
	bto.target = SKD_STRING("bto");
	const SKDStatus status = skd_gen(&bto, module, &stream, ctx);
	module->globals = skd_agg(SKDIRGlobals){ SKD_NULLPTR, 0 };
	return status;
}

static SKDStatus oom_run(const Oom* oom, SKDContext* ctx, SKDIRModule* modules) {
	static const SKDString TARGETS[] = {
		SKD_STRING_INIT("glsl"), SKD_STRING_INIT("spirv"), SKD_STRING_INIT("bto")
	};
	static const SKDString LLVM_TARGETS[] = { SKD_STRING_INIT("air"), SKD_STRING_INIT("dxil") };
	const SKDIRModule* const given[2] = { &modules[1], &modules[0] };
	SKDBufferStream buffer;
	SKDStream discard;
	const SKDIRModules none = { SKD_NULLPTR, 0 };
	const SKDIRModules first = { given + 1, 1 };
	SKDStatus status = oom_compile(OOM_PATHS[0], oom->sources[0], none, &modules[0], ctx);
	if (status == SKD_STATUS_OK) {
		status = oom_compile(OOM_PATHS[1], oom->sources[1], first, &modules[1], ctx);
	}
	if (status == SKD_STATUS_OK) {
		SKDLinkOptions link = skd_link_default_options();
		link.modules = skd_agg(SKDIRModules){ given, 2 };
		status = skd_link(&link, &modules[2], ctx);
	}
	if (status == SKD_STATUS_OK) {
		status = skd_ir_verify(&modules[2], ctx);
	}
	if (status == SKD_STATUS_OK) {
		status = bytecode_copy(&modules[3], &modules[2], ctx);
	}
	if (status == SKD_STATUS_OK) {
		status = skd_ir_verify(&modules[3], ctx);
	}
	if (status == SKD_STATUS_OK) {
		skd_stream_init(&discard, SKD_NULLPTR, host_discard);
		status = oom_targets(&modules[3], TARGETS, SKD_COUNTOF(TARGETS), 0, &discard, ctx);
	}
	if (status == SKD_STATUS_OK) {
		SKDStream* const stream = skd_acquire_scratch_stream(ctx, &buffer);
		const SKDLength count = SKD_COUNTOF(LLVM_TARGETS);
		status = oom_targets(&modules[3], LLVM_TARGETS, count, SKD_OPT_ALL, stream, ctx);
		skd_release_scratch_stream(ctx, &buffer);
	}
	return status;
}

// Verify an empty module in a fresh context, where the verifier allocates the first scratch arenas.
static SKDStatus oom_verify(const Oom* oom, SKDContext* ctx, SKDIRModule* modules) {
	(void)oom;
	return skd_ir_verify(&modules[0], ctx);
}

static SKDBool oom_attempt(Suite* suite, Oom* oom, SKDLength n, SKDLength* failures) {
	SKDContext context;
	SKDIRModule modules[4];
	oom->calls = 0;
	oom->fail = n;
	oom->reports = 0;
	oom->ooms = 0;
	oom->message_length = 0;
	if (!skd_context_init(&context, &oom->system, &oom->reporter)) {
		return suite_fail(suite, "no exception handling for this platform");
	}
	for (SKDLength i = 0; i < SKD_COUNTOF(modules); i++) {
		skd_ir_module_init(&modules[i], &context);
	}
	const SKDStatus status = oom->stage(oom, &context, modules);
	const SKDBool failed = oom->ooms != 0;
	for (SKDLength i = 0; i < SKD_COUNTOF(modules); i++) {
		skd_ir_module_fini(&modules[i]);
	}
	const SKDBool released = skd_context_fini(&context);
	const SKDBool hit = oom->calls >= n;
	const SKDBool ok = released && oom->blocks == 0 && oom->bytes == 0
	                && (failed ? oom->ooms == 1 && oom->reports == 1 : oom->reports == 0)
	                && (hit || !failed) && status == (hit ? SKD_STATUS_OOM : SKD_STATUS_OK);
	if (!ok) {
		const SKDString failure = skd_status_string(status);
		const SKDString message = skd_string_make(oom->message, oom->message_length);
		const SKDString arenas = released ? SKD_STRING("no") : SKD_STRING("some");
		(void)suite_fail(suite, "allocation {} of {} failed: {}, {} reports ({} out of memory), "
			"first '{}'", n, oom->calls, failure, oom->reports, oom->ooms, message);
		(void)suite_fail(suite, "{} scratch arenas and {} blocks of {} bytes left", arenas,
			oom->blocks, oom->bytes);
	}
	*failures += ok ? 0 : 1;
	return hit;
}

static SKDLength oom_sweep(Suite* suite, Oom* oom, OomStage stage, SKDLength* failures) {
	SKDLength runs = 1;
	oom->stage = stage;
	for (SKDLength n = 1; oom_attempt(suite, oom, n, failures); n++) {
		runs++;
	}
	return runs;
}

static SKDBool oom_test(Suite* suite) {
	Oom oom;
	SKDLength failures = 0;
	skd_memory_fill(&oom, 0, sizeof oom);
	oom.heap = skd_agg(SKDAllocator){ oom_alloc, oom_realloc, oom_free, &oom };
	oom.system.allocator = &oom.heap;
	oom.system.random = suite->host.system.random;
	oom.reporter = skd_agg(SKDReporter){ oom_display, &oom };
	for (SKDLength i = 0; i < SKD_COUNTOF(OOM_PATHS); i++) {
		const SKDStatus status = skd_file_load(SKD_NULLPTR, suite->host.system.filesystem, OOM_PATHS[i],
			&suite->arena.allocator, &oom.sources[i]);
		if (status != SKD_STATUS_OK) {
			return suite_fail(suite, "{}: {}", OOM_PATHS[i], skd_status_string(status));
		}
	}
	SKDLength runs = oom_sweep(suite, &oom, oom_run, &failures);
	runs += oom_sweep(suite, &oom, oom_verify, &failures);
	oom.sticky = true;
	runs += oom_sweep(suite, &oom, oom_dag, &failures);
	return failures == 0 || suite_fail(suite, "{} of {} runs failed", failures, runs);
}

const Cmd CMD_OOM = { SKD_STRING_INIT("oom"), oom_test };
