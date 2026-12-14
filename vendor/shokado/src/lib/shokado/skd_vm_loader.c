#include "skd_vm_loader.h"
#include "skd_context.h"
#include "skd_gen.h"
#include "skd_opt.h"

#define SKD_VM_LOADER_START 16u

typedef struct SKDVMLoaderLoad SKDVMLoaderLoad;
typedef struct SKDVMLoaderCall SKDVMLoaderCall;

struct SKDVMLoaderLoad {
	SKDVMLoader* loader;
	SKDString    image;
	SKDWords*    entries;
	SKDLocation  from;
	SKDBool      loaded;
};

struct SKDVMLoaderCall {
	SKDVMLoader*    loader;
	SKDUint32       entry;
	const SKDType*  type;
	const SKDConst* args;
	SKDConst*       result;
	SKDUint64       steps;
	SKDLocation     from;
	SKDBool         ran;
};

static SKDDiagnostic skd_vm_loader_at(const SKDVMLoader* loader, SKDLocation at) {
	return loader->locate.fn && at != SKD_LOCATION_NONE
		? loader->locate.fn(loader->locate.udata, at)
		: skd_diagnostic_bare(SKD_STATUS_INVALID);
}

#define skd_vm_loader_fail(loader, from, ...) \
	(skd_report((loader)->ctx, skd_vm_loader_at((loader), (from)), __VA_ARGS__), false)

static void skd_vm_loader_ready(SKDVMLoader* loader) {
	if (skd_slice_data(loader->vm.memory)) {
		return;
	}
	SKDContext* const ctx = loader->ctx;
	const SKDAllocator* const allocator = &loader->arena.allocator;
	SKDUint8* const memory = (SKDUint8*)skd_alloc(ctx, allocator, loader->memory, 16, false);
	SKDUint32* const text = (SKDUint32*)(void*)memory;
	SKDBitset initialized = { SKD_NULLPTR, SKD_NULLPTR, 0 };
	if (loader->checked) {
		skd_bitset_init(ctx, &initialized, allocator, loader->memory);
	}
	skd_vm_init(&loader->vm, skd_agg(SKDBytes){ memory, loader->memory }, initialized, 0);
	text[0] = SKD_VM_OP_CALL * 2;
	text[2] = SKD_VM_OP_HALT * 2;
	skd_vec_new(ctx, loader->line_starts, allocator, 256);
	skd_vec_new(ctx, loader->line_locations, allocator, 256);
}

static void skd_vm_loader_load_execute(SKDStack* stack, void* udata) {
	(void)stack;
	SKDVMLoaderLoad* const load = (SKDVMLoaderLoad*)udata;
	SKDVMLoader* const loader = load->loader;
	SKDContext* const ctx = loader->ctx;
	SKDVM* const vm = &loader->vm;
	const SKDUint8* const data = skd_slice_data(load->image);
	const SKDVMHeader* const header = (const SKDVMHeader*)(const void*)data;
	const SKDUint8* const image = data + sizeof *header;
	SKDUint32* const words = (SKDUint32*)(void*)(image + SKD_ALIGN(header->image, 4));
	const SKDWords lines = { words + header->functions, header->lines };
	const SKDLocations locations = { words + header->functions + header->lines, header->lines };
	const SKDUint64 limit = header->origin + SKD_ALIGN(header->image, 16) + 16;
	skd_vm_loader_ready(loader);
	if (header->origin != loader->image_end || limit > skd_slice_length(vm->memory)) {
		skd_report(ctx, skd_vm_loader_at(loader, load->from), "out of memory");
		return;
	}
	SKDUint32* const entries =
		SKD_ALLOC_ARRAY(ctx, &loader->arena.allocator, SKDUint32, header->functions, false);
	skd_memory_copy(entries, words, header->functions * sizeof *entries);
	skd_memory_copy(skd_slice_data(vm->memory) + header->origin, image, header->image);
	vm->stack_limit = limit;
	if (loader->checked) {
		const SKDUint64 rodata = header->origin + header->rodata;
		skd_bitset_mark_range(&vm->initialized, rodata, header->image - header->rodata);
	}
	for skd_slice_enumerate(i, lines) {
		skd_vec_push(ctx, loader->line_starts, skd_slice_load(lines, i));
		skd_vec_push(ctx, loader->line_locations, skd_slice_load(locations, i));
	}
	*load->entries = skd_agg(SKDWords){ entries, header->functions };
	loader->image_end = SKD_ALIGN(header->origin + header->image, 16);
	load->loaded = true;
}

static SKDLocation skd_vm_loader_line(const SKDVMLoader* loader, SKDUint32 word) {
	SKDLength low = 0;
	for (SKDLength high = skd_vec_length(loader->line_starts); high - low > 1;) {
		const SKDLength mid = low + (high - low) / 2;
		if (loader->line_starts[mid] <= word) {
			low = mid;
		} else {
			high = mid;
		}
	}
	return loader->line_locations[low];
}

static SKDBool skd_vm_loader_frame(const SKDVMLoader* loader, SKDLocation at, SKDString text,
                                   SKDBool reported)
{
	if (!loader->locate.fn || at == SKD_LOCATION_NONE) {
		return reported;
	}
	SKDDiagnostic diag = loader->locate.fn(loader->locate.udata, at);
	if (reported) {
		diag.kind = SKD_DIAGNOSTIC_NOTE;
		skd_report(loader->ctx, diag, "called from here");
	} else {
		skd_report(loader->ctx, diag, "{}", text);
	}
	return true;
}

static void skd_vm_loader_report(const SKDVMLoader* loader, SKDLocation from) {
	const SKDVM* const vm = &loader->vm;
	const SKDString text = skd_vm_fault_text(vm->faults);
	SKDBool reported = false;
	for (SKDUint32 n = vm->frames, i = 0; i < n; i++) {
		const SKDLocation at = skd_vm_loader_line(loader, vm->trace[i]);
		reported = skd_vm_loader_frame(loader, at, text, reported);
	}
	if (!skd_vm_loader_frame(loader, from, text, reported)) {
		skd_report(loader->ctx, skd_diagnostic_bare(SKD_STATUS_INVALID), "{}", text);
	}
}

static SKDBool skd_vm_loader_invoke(SKDVMLoader* loader, const SKDVMLoaderCall* call) {
	SKDVM* const vm = &loader->vm;
	SKDUint8* const memory = skd_slice_data(vm->memory);
	const SKDTypes inputs = skd_type_params(call->type);
	const SKDTypes outputs = skd_type_results(call->type);
	const SKDUint64 top = skd_slice_length(vm->memory) & ~15ull;
	SKDUint32 params[SKD_IR_PARAMS + SKD_IR_IMPLICIT];
	SKDUint32 results[SKD_IR_LIMIT];
	const SKDUint64 args = skd_vm_signature_frame(call->type, params, results);
	SKDUint8* const base = memory + top - args;
	if (call->entry == 0) {
		return skd_vm_loader_fail(loader, call->from, "call to a function without a body");
	} else if (vm->stack_limit + args > top) {
		return skd_vm_loader_fail(loader, call->from, "stack overflow");
	}
	for skd_slice_enumerate(i, inputs) {
		const SKDType* const input = skd_slice_load(inputs, i);
		const SKDUint64* const values = skd_slice_data(call->args[i].values);
		SKDLength at = 0;
		skd_const_store(input, base + params[i], values, &at);
		if (loader->checked) {
			skd_bitset_mark_range(&vm->initialized, top - args + params[i], input->size);
		}
	}
	((SKDUint32*)(void*)memory)[1] = call->entry;
	vm->sp = base;
	vm->fp = memory;
	vm->steps = call->steps;
	if (skd_vm_run(vm, 0) != SKD_STATUS_OK) {
		skd_vm_loader_report(loader, call->from);
		return false;
	}
	SKDUint64* const values = skd_slice_data(call->result->values);
	SKDLength at = 0;
	for skd_slice_enumerate(i, outputs) {
		const SKDType* const output = skd_slice_load(outputs, i);
		if (!skd_vm_load_value(vm, output, base + results[i], values, &at)) {
			return skd_vm_loader_fail(loader, call->from, "uninitialized result");
		}
	}
	return true;
}

static void skd_vm_loader_call_execute(SKDStack* stack, void* udata) {
	(void)stack;
	SKDVMLoaderCall* const call = (SKDVMLoaderCall*)udata;
	skd_vm_loader_ready(call->loader);
	call->ran = skd_vm_loader_invoke(call->loader, call);
}

SKDVMOptions skd_vm_default_options(void) {
	const SKDIRLocate none = { skd_diagnostic_locate_none, SKD_NULLPTR };
	return skd_agg(SKDVMOptions){ 64ull << 20, true, none };
}

void skd_vm_loader_init(const SKDVMOptions* options, SKDVMLoader* loader, SKDContext* ctx) {
	const SKDVMOptions defaults = skd_vm_default_options();
	const SKDVMOptions* const active = options ? options : &defaults;
	skd_memory_fill(loader, 0, sizeof *loader);
	loader->ctx = ctx;
	loader->locate = active->locate.fn
		? active->locate
		: skd_agg(SKDIRLocate){ skd_diagnostic_locate_none, SKD_NULLPTR };
	loader->memory = SKD_MAX(active->memory, SKD_VM_LOADER_START);
	loader->checked = active->checked;
	loader->image_end = SKD_VM_LOADER_START;
	skd_arena_init(&loader->arena, ctx->system->allocator, 0);
}

void skd_vm_loader_fini(SKDVMLoader* loader) {
	skd_arena_fini(&loader->arena);
}

SKDStatus skd_vm_loader_compile(SKDVMLoader* loader, SKDIRModule* module, SKDWords externs,
                                SKDWords* entries, SKDLocation from)
{
	SKDContext* const ctx = loader->ctx;
	SKDBufferStream image;
	SKDStream* const stream = skd_acquire_scratch_stream(ctx, &image);
	SKDGenOptions options = skd_gen_default_options();
	SKDVMLoaderLoad load = { loader, { SKD_NULLPTR, 0 }, entries, from, false };
	options.opt = SKD_OPT_MEM2REG;
	options.origin = loader->image_end;
	options.externs = externs;
	SKDStatus status = stream ? skd_gen_for_vm(&options, module, stream, ctx) : SKD_STATUS_OOM;
	if (status == SKD_STATUS_OK) {
		status = skd_buffer_stream_result(&image, &load.image);
	}
	if (status == SKD_STATUS_OK) {
		status = skd_context_execute(ctx, skd_vm_loader_load_execute, &load);
		status = status != SKD_STATUS_OK || load.loaded ? status : SKD_STATUS_INVALID;
	}
	skd_release_scratch_stream(ctx, &image);
	return status;
}

SKDStatus skd_vm_loader_call(SKDVMLoader* loader, SKDUint32 entry, const SKDType* type,
                             const SKDConst* args, SKDConst* result, SKDUint64 steps,
                             SKDLocation from)
{
	SKDVMLoaderCall call = { loader, entry, type, args, result, steps, from, false };
	skd_profile_begin(loader->ctx, SKD_STRING("vm"));
	const SKDStatus status = skd_context_execute(loader->ctx, skd_vm_loader_call_execute, &call);
	const SKDBool faulted = status == SKD_STATUS_OK && !call.ran;
	return skd_profile_end(loader->ctx, faulted ? SKD_STATUS_INVALID : status);
}
