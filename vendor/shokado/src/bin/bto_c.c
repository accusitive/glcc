#include "bto_host.h"
#include "skd_stream.h"
#include "skd_ir.h"
#include "skd_opt.h"
#include "skd_gen.h"

static void override_math_flags(SKDIRModule* module, SKDUint32 flags) {
	for skd_slice_each(SKDIRFunction* const, elem, module->functions) {
		const SKDIRBlocks blocks = (*elem)->blocks;
		for skd_slice_each(SKDIRBlock* const, block, blocks) {
			(*block)->fast = (SKDUint8)flags;
		}
	}
}

// Generate into memory first. The targets that patch sizes and hashes go back over what they wrote,
// and stdout can't.
static SKDStatus generate(Host* host, SKDIRModule* module, const SKDGenOptions* options,
                          SKDStream* out)
{
	SKDBufferStream code;
	SKDString bytes;
	skd_buffer_stream_init(&code, SKD_NULLPTR, &host->heap);
	SKDStatus status = skd_gen(options, module, &code.stream, &host->context);
	if (status == SKD_STATUS_OK) {
		status = skd_buffer_stream_result(&code, &bytes);
	}
	if (status == SKD_STATUS_OK) {
		skd_stream_write(out, skd_slice_data(bytes), skd_string_length(bytes));
	}
	skd_buffer_stream_fini(&code);
	return status;
}

static const HostChoice GEN_TARGETS[] = {
	{ SKD_STRING_INIT("glsl"),  0 },
	{ SKD_STRING_INIT("bto"),   1 },
	{ SKD_STRING_INIT("spirv"), 2 },
	{ SKD_STRING_INIT("air"),   3 },
	{ SKD_STRING_INIT("dxil"),  4 },
	{ SKD_STRING_INIT("null"),  5 }
};

static SKDBool import_option(SKDString name, SKDString value, void* target) {
	if (skd_string_length(value) == 0) {
		skd_fmt(host_stderr(), "{}: empty value\n", name);
		return false;
	} else if (!host_add_search_path((HostImports*)target, value)) {
		skd_fmt(host_stderr(), "{}: too many search paths\n", name);
		return false;
	}
	return true;
}

int main(int argc, char** argv) {
	Host host;
	host_init(&host);

	HostImports imports;
	host_imports_init(&imports);

	const SKDString none = skd_string_make(SKD_NULLPTR, 0);
	SKDBool ast = false, ir = false, image = false, optimize = false, math = false;
	SKDBool has_gen = false, has_memory = false;
	SKDEvalOptions eval = skd_eval_default_options();
	SKDUint32 flags = 0, gen_index = 0;
	SKDUint64 memory_mib = 0;
	SKDString entry = none, derived = none;
	const HostOption opts[] = {
		HOST_OPTION_OUTPUT(&host),
		HOST_OPTION_CUSTOM("-i", "DIR", &imports, import_option),
		HOST_OPTION_BOOL("--ast", &ast),
		HOST_OPTION_BOOL("--ir", &ir),
		HOST_OPTION_CHOICE("--gen", "TARGET", &gen_index, &has_gen, GEN_TARGETS),
		HOST_OPTION_STRING("--entry", "NAME", false, &entry),
		HOST_OPTION_BOOL("--opt", &optimize),
		HOST_OPTION_MATH(&flags, &math),
		HOST_OPTION_BOOL("--image", &image),
		HOST_OPTION_U64("--steps", "N", &eval.steps, SKD_NULLPTR, 1, ~(SKDUint64)0),
		HOST_OPTION_U64("--memory", "MIB", &memory_mib, &has_memory, 1, 0xffffffffull),
		HOST_OPTION_PROFILE(&host)
	};
	const HostCLI cli = {
		SKD_STRING("bto-c"), SKD_STRING("file.bento"), opts, SKD_COUNTOF(opts), 1, 1,
		host.paths, &host.n_paths
	};
	if (!host_parse_options(&cli, argc, argv)) {
		host_imports_fini(&imports);
		host_fini(&host);
		return 2;
	}
	if (has_memory) {
		eval.vm.memory = memory_mib << 20;
	}
	const SKDString target = has_gen ? GEN_TARGETS[gen_index].name : none;
	const SKDString path = host.paths[0];
	const SKDString output = host.output;
	host.file = host_display_name(path);
	// When bytecode is written to stdout, the AST, IR, and generated code cannot be printed there as
	// well.
	if (skd_slice_data(output) && host_is_stdio(output) && (ast || ir || skd_slice_data(target))) {
		skd_stream_print(host_stderr(),
			SKD_STRING("-o - cannot be combined with --ast, --ir, or --gen\n"));
		host_imports_fini(&imports);
		host_fini(&host);
		return 2;
	} else if (!skd_slice_data(output)
	        && !host_alloc_output_name(path, SKD_STRING(".bento"), SKD_STRING(".sbc"), &derived))
	{
		skd_raise(&host.context, SKD_STATUS_OOM);
		return 1;
	}
	const SKDAllocator* const heap = host.system.allocator;
	SKDContext* const ctx = &host.context;
	SKDIRModule built;
	SKDIRModule copy;
	SKDBool compiled = false, copied = false;
	BTOAST tree;
	SKDString source;
	SKDStatus status = skd_file_load(SKD_NULLPTR, &host.filesystem, path, heap, &source);
	if (status == SKD_STATUS_OK) {
		status = host_parse(&host, &imports, source, &tree, &eval);
		if (status == SKD_STATUS_OK && ast) {
			bto_ast_print(host_stdout(), &tree);
		}
		if (status == SKD_STATUS_OK) {
			BTOCompileOptions compile = bto_compile_default_options();
			compile.ast = &tree;
			compile.eval = eval;
			status = bto_compile(&compile, &built, ctx);
			compiled = true;
		}
		bto_ast_fini(&tree);
		skd_free(heap, (void*)skd_slice_data(source), skd_string_length(source), 1);
	} else {
		status = host_report(&host, host.file, status);
	}
	if (status == SKD_STATUS_OK && math) {
		override_math_flags(&built, flags);
	}
	if (status == SKD_STATUS_OK && optimize) {
		status = skd_opt(SKD_NULLPTR, &built, SKD_NULLPTR, ctx);
	}
	if (status == SKD_STATUS_OK && image) {
		skd_ir_module_init(&copy, ctx);
		copied = true;
		status = bytecode_copy(&copy, &built, ctx);
	}
	SKDIRModule* const module = copied ? &copy : &built;
	if (status == SKD_STATUS_OK) {
		status = bytecode_write(&host, module, skd_slice_data(output) ? output : derived);
	}
	if (status == SKD_STATUS_OK) {
		SKDStream* const out = host_stdout();
		if (ir) {
			skd_ir_print(out, module);
		}
		if (skd_slice_data(target)) {
			SKDGenOptions options = skd_gen_default_options();
			options.target = target;
			options.entry = entry;
			options.opt = optimize ? SKD_OPT_ALL : 0;
			status = generate(&host, module, &options, out);
		}
		if (status == SKD_STATUS_OK) {
			status = skd_stream_status(out);
		}
	}

	if (copied) {
		skd_ir_module_fini(&copy);
	}
	if (compiled) {
		skd_ir_module_fini(&built);
	}
	host_imports_fini(&imports);
	host_free_string(derived);
	return host_exit(&host, status);
}
