#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <skd_host.h>
#include <bto_lex.h>
#include <skd_hash.h>
#include <bto_compile.h>
#include <skd_ir_verify.h>
#include <skd_opt.h>
#include <skd_link.h>
#include <skd_gen.h>
#include <skd_ir_image.h>
#include <skd_vm_loader.h>

// libFuzzer targets for every stage that reads outside input, one stage per run:
//
//   --lex    the lexer, over the input as source
//   --parse  the parser, over the input as source
//   --sema   the parser and sema, over the input as source, with no imports
//   --ir     the image reader, over the input as bytecode, and everything that trusts a module the
//            verifier accepts: the printer, the image writer, stripping, the linker, every pass,
//            every generator, and the VM
//   --fail   with one of those, the same stage with allocations failing at random, at a rate and
//            at points decided by a hash of the input
//
// Since libFuzzer ignores arguments starting with --, the stage is given on the command line next
// to the libFuzzer flags. A separate memory budget and a lower step limit are given to the library.
// Large requests fail as they would for any caller rather than tripping the limit of libFuzzer.
// Every byte allocated for an input must be freed by the end of it.

#define FUZZ_BUDGET ((SKDLength)256 << 20)
#define FUZZ_STEPS (1u << 16)

static SKDLength allocated;
static SKDBool failing;
static SKDUint64 fail_mask;
static SKDUint64 state;

static SKDUint64 fuzz_random(void) {
	SKDUint64 z = state += 0x9e3779b97f4a7c15ull;
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
	z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
	return z ^ (z >> 31);
}

static void* budget_alloc(void* udata, SKDLength size, SKDLength alignment) {
	const SKDBool failed = size > FUZZ_BUDGET - allocated
	                    || (fail_mask && (fuzz_random() & fail_mask) == 0);
	void* const data = failed ? SKD_NULLPTR : host_alloc(udata, size, alignment);
	allocated += data ? size : 0;
	return data;
}

static void budget_free(void* udata, void* data, SKDLength size, SKDLength alignment) {
	allocated -= size;
	host_free(udata, data, size, alignment);
}

static void* budget_realloc(void* udata, void* data, SKDLength old_size, SKDLength new_size,
                            SKDLength alignment)
{
	void* const fresh = budget_alloc(udata, new_size, alignment);
	if (fresh) {
		skd_memory_copy(fresh, data, old_size < new_size ? old_size : new_size);
		budget_free(udata, data, old_size, alignment);
	}
	return fresh;
}

static const SKDAllocator BUDGET = {
	budget_alloc, budget_realloc, budget_free, SKD_NULLPTR
};

// Every message is formatted. As much of the start of the latest one as fits is copied to message.
static SKDUint8 message[512];
static SKDLength message_length;
static SKDBool fixed(void* udata, void* data, SKDLength size) {
	(void)udata;
	skd_memory_fill(data, 0x5a, size);
	return true;
}

static const SKDRandom RANDOM = { fixed, SKD_NULLPTR };
static const SKDSystem SYSTEM = { SKD_NULLPTR, &BUDGET, &RANDOM, SKD_NULLPTR, SKD_NULLPTR };
static SKDContext context;

static void message_display(void* udata, const SKDDiagnostic* diag) {
	const SKDLength length = skd_string_length(diag->message);
	(void)udata;
	message_length = length < sizeof message ? length : sizeof message;
	skd_memory_copy(message, skd_slice_data(diag->message), message_length);
}

static const SKDReporter REPORTER = { message_display, SKD_NULLPTR };

static SKDStatus verify(SKDIRModule* module, const char* what) {
	const SKDStatus status = skd_ir_verify(module, &context);
	if (status != SKD_STATUS_OK && status != SKD_STATUS_OOM) {
		fprintf(stderr, "%s left a module the verifier rejects: %.*s\n", what, (int)message_length,
			(const char*)message);
		abort();
	}
	return status;
}

static void lex(SKDString source) {
	BTOLexer lexer;
	BTOToken tokens[16];
	SKDLength end = 0;
	bto_lex_init(&lexer, source);
	for (SKDBool more = true; more;) {
		const SKDLength n = bto_lex_tokens(&lexer, tokens, SKD_COUNTOF(tokens));
		for (SKDLength i = 0; i < n; i++) {
			const BTOToken* const token = &tokens[i];
			const SKDLength stop = token->location + skd_string_length(token->text);
			const SKDBool unexplained =
				token->kind == BTO_TOKEN_ERROR && skd_string_length(token->as.error) == 0;
			if (token->location < end || stop > skd_string_length(source) || unexplained) {
				fprintf(stderr, "a token of kind %u spans %u to %llu after %llu in %llu bytes\n",
					token->kind, token->location, (unsigned long long)stop, (unsigned long long)end,
					(unsigned long long)skd_string_length(source));
				abort();
			}
			end = stop;
			more = token->kind != BTO_TOKEN_EOF;
		}
	}
}

static void check_spans(const BTOASTNode* node, SKDLength length) {
	const BTOASTNodes attrs = bto_ast_attrs(node);
	const SKDLength n = skd_slice_length(attrs) + node->count;
	if (node->location[0] > node->location[1] || node->location[1] > length) {
		fprintf(stderr, "a node spans %u to %u in %llu bytes\n", node->location[0], node->location[1],
			(unsigned long long)length);
		abort();
	}
	if (bto_ast_type(node)) {
		check_spans(bto_ast_type(node), length);
	}
	for (SKDLength i = 0; i < n; i++) {
		const BTOASTNode* const child = i < skd_slice_length(attrs)
			? skd_slice_load(attrs, i)
			: bto_ast_child(node, i - skd_slice_length(attrs));
		if (child) {
			check_spans(child, length);
		}
	}
}

static void parse(SKDString source) {
	BTOAST ast;
	bto_parse_syntax(SKD_STRING("fuzz"), source, &ast, &context);
	if (ast.root) {
		check_spans(ast.root, skd_string_length(source));
	}
	bto_ast_fini(&ast);
}

static void sema(SKDString source) {
	BTOAST ast;
	BTOParseOptions parse_options = bto_parse_default_options();
	parse_options.name = SKD_STRING("fuzz");
	parse_options.source = source;
	parse_options.eval.steps = FUZZ_STEPS;
	if (bto_parse(&parse_options, &ast, &context) == SKD_STATUS_OK) {
		BTOCompileOptions compile_options = bto_compile_default_options();
		compile_options.ast = &ast;
		compile_options.eval.steps = FUZZ_STEPS;
		SKDIRModule module;
		bto_compile(&compile_options, &module, &context);
		skd_ir_module_fini(&module);
	}
	bto_ast_fini(&ast);
}

// Generate every entry point for each of five targets in two environments.
static void generate(const SKDIRModule* module, SKDStream* stream) {
	static const char* const TARGETS[] = { "glsl", "spirv", "bto", "air", "dxil" };
	static const char* const ENVIRONMENTS[][2] = {
		{ "", "" }, { "vulkan1.0", "opengl4.5" }, { "", "" }, { "macos13", "ios26-simulator" },
		{ "", "" }
	};
	const SKDLength n_runs = SKD_COUNTOF(TARGETS) * 2;
	for (SKDLength n = skd_slice_length(module->functions) * n_runs, i = 0; i < n; i++) {
		const SKDIRFunction* const fn = skd_slice_load(module->functions, i / n_runs);
		if (fn->stage == SKD_IR_STAGE_NONE || !skd_ir_body(fn)) {
			continue;
		}
		SKDGenOptions options = skd_gen_default_options();
		options.target = host_string(TARGETS[i % n_runs / 2]);
		options.entry = fn->symbol.name;
		options.environment = host_string(ENVIRONMENTS[i % n_runs / 2][i % 2]);
		SKDIRModule clone;
		skd_ir_module_init(&clone, &context);
		if (skd_ir_module_clone(&clone, module, &context) == SKD_STATUS_OK
		 && skd_gen_lower(&options, &clone, &context) == SKD_STATUS_OK)
		{
			verify(&clone, "lowering");
			skd_gen(&options, &clone, stream, &context);
		}
		skd_ir_module_fini(&clone);
	}
}

static SKDUint64 zeros[256];

static SKDBool by_value(const SKDType* type) {
	return type->kind != SKD_TYPE_KIND_REF && skd_const_bounded(type);
}

static SKDLength leaves(const SKDType* type) {
	const SKDBool tuple = type->kind == SKD_TYPE_KIND_TUPLE;
	SKDLength count = tuple ? 0 : skd_const_count(type);
	for (SKDLength n = tuple ? skd_type_length(type) : 0, i = 0; i < n; i++) {
		count += skd_const_count(skd_type_member(type, i));
	}
	return count;
}

static void call(SKDVMLoader* loader, const SKDIRFunction* fn, SKDUint32 entry) {
	const SKDType* const signature = fn->symbol.type;
	const SKDTypes params = skd_type_params(signature);
	const SKDType* const type = skd_type_result(signature);
	const SKDBool tuple = type->kind == SKD_TYPE_KIND_TUPLE;
	SKDUint64 outs[SKD_COUNTOF(zeros)];
	SKDConst args[SKD_IR_LIMIT];
	SKDLength count = leaves(type);
	SKDBool values = tuple || by_value(type);
	for (SKDLength n = tuple ? skd_type_length(type) : 0, k = 0; k < n; k++) {
		values = values && by_value(skd_type_member(type, k));
	}
	for skd_slice_enumerate(k, params) {
		const SKDType* const param = skd_slice_load(params, k);
		args[k] = skd_agg(SKDConst){ param, { zeros, leaves(param) } };
		count = SKD_MAX(count, leaves(param));
		values = values && by_value(param);
	}
	SKDConst result = { type, { outs, leaves(type) } };
	if (skd_ir_body(fn) && values && count <= SKD_COUNTOF(zeros)) {
		skd_vm_loader_call(loader, entry, signature, args, &result, FUZZ_STEPS, SKD_LOCATION_NONE);
	}
}

static void run_checked(const SKDIRModule* module, SKDBool checked) {
	const SKDWords none = { SKD_NULLPTR, 0 };
	SKDWords entries = none;
	SKDVMLoader loader;
	SKDIRModule clone;
	SKDVMOptions vm = skd_vm_default_options();
	vm.memory = 1 << 20;
	vm.checked = checked;
	skd_vm_loader_init(&vm, &loader, &context);
	skd_ir_module_init(&clone, &context);
	if (skd_ir_module_clone(&clone, module, &context) == SKD_STATUS_OK
	 && skd_vm_loader_compile(&loader, &clone, none, &entries, SKD_LOCATION_NONE) == SKD_STATUS_OK)
	{
		for (SKDLength n = skd_slice_length(module->functions), i = 0; i < n; i++) {
			call(&loader, skd_slice_load(module->functions, i), skd_slice_load(entries, i));
		}
	}
	skd_ir_module_fini(&clone);
	skd_vm_loader_fini(&loader);
}

static void run(const SKDIRModule* module) {
	run_checked(module, false);
	run_checked(module, true);
}

// Modules accepted by the verifier must survive everything after it. Every pass must leave a module
// that is still accepted.
static void trusted(SKDIRModule* module) {
	SKDStream stream;
	SKDOptStats stats;
	SKDIRModule output;
	const SKDIRModule* const given[1] = { module };
	skd_stream_init(&stream, SKD_NULLPTR, host_discard);
	skd_ir_print(&stream, module);
	skd_ir_image_write(module, &stream, &context);
	run(module);
	generate(module, &stream);
	// Verified modules linked alone must still pass the verifier.
	SKDLinkOptions link = skd_link_default_options();
	link.modules = skd_agg(SKDIRModules){ given, 1 };
	link.eval.steps = FUZZ_STEPS;
	if (skd_link(&link, &output, &context) == SKD_STATUS_OK) {
		verify(&output, "the linker");
	}
	skd_ir_module_fini(&output);
	if (skd_opt(SKD_NULLPTR, module, SKD_NULLPTR, &context) == SKD_STATUS_OK
	 && verify(module, "a pass") == SKD_STATUS_OK)
	{
		run(module);
		generate(module, &stream);
		skd_ir_strip(module);
		verify(module, "stripping");
	}
}

static void load(SKDString bytes) {
	SKDIRModule module;
	skd_ir_module_init(&module, &context);
	if (bytecode_read_memory(&module, bytes, &context) == SKD_STATUS_OK
	 && skd_ir_verify(&module, &context) == SKD_STATUS_OK)
	{
		trusted(&module);
	}
	skd_ir_module_fini(&module);
}

typedef void Stage(SKDString input);

static Stage* stage;

static Stage* stage_named(const char* name, Stage* otherwise) {
	static const char* const NAMES[] = { "--lex", "--parse", "--sema", "--ir" };
	static Stage* const STAGES[] = { lex, parse, sema, load };
	for (int n = (int)SKD_COUNTOF(NAMES), i = 0; i < n; i++) {
		if (strcmp(name, NAMES[i]) == 0) {
			return STAGES[i];
		}
	}
	return otherwise;
}

int LLVMFuzzerInitialize(int* argc, char*** argv) {
	for (int n = *argc, i = 1; i < n; i++) {
		stage = stage_named((*argv)[i], stage);
		failing = failing || strcmp((*argv)[i], "--fail") == 0;
	}
	if (!stage) {
		fputs("fuzz: give --lex, --parse, --sema or --ir\n", stderr);
		exit(2);
	}
	return 0;
}

int LLVMFuzzerTestOneInput(const SKDUint8* data, size_t size) {
	if (!skd_context_init(&context, &SYSTEM, &REPORTER)) {
		abort();
	}
	state = skd_hash_bytes(SKD_HASH_SEED, data, size);
	fail_mask = failing ? (8ull << fuzz_random() % 10) - 1 : 0;
	stage(skd_string_make((SKDUint8*)data, size));
	fail_mask = 0;
	if (!skd_context_fini(&context)) {
		fprintf(stderr, "a scratch arena was never released\n");
		abort();
	} else if (allocated != 0) {
		fprintf(stderr, "%zu bytes were never freed\n", (size_t)allocated);
		abort();
	}
	return 0;
}
