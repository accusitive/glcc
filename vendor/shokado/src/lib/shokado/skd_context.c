#include "skd_context.h"
#include "skd_type.h"

static const SKDVersion SKD_VERSION = { SKD_VERSION_MAJOR, SKD_VERSION_MINOR, SKD_VERSION_PATCH };

static const SKDType* skd_context_type(const void* data, SKDUint32 tag) {
	if (tag == SKD_TAG_TYPE) {
		return *(const SKDType* const*)data;
	} else if (tag == SKD_TAG_ARG) {
		return (*(const SKDArg* const*)data)->type;
	}
	return SKD_NULLPTR;
}

static void skd_context_display(SKDStream* stream, const void* data, SKDUint32 tag) {
	const SKDBool has_value = tag == SKD_TAG_ARG && skd_arg_has_value(**(const SKDArg* const*)data);
	const SKDType* const type = has_value ? SKD_NULLPTR : skd_context_type(data, tag);
	if (type && type->kind == SKD_TYPE_KIND_PARAM && !skd_type_is_const_param(type)) {
		const SKDTypeParam* const param = skd_type_as_param(type);
		skd_fmt(stream, "{}: {}", param->name, skd_type_bound_name((SKDBound)param->bound));
	} else {
		skd_stream_display(stream, data, tag);
	}
}

SKDBool skd_context_init(SKDContext* ctx, const SKDSystem* system, const SKDReporter* reporter) {
	skd_memory_fill(ctx, 0, sizeof *ctx);
	ctx->version = SKD_VERSION;
	ctx->system = system;
	ctx->reporter = reporter;
	ctx->except = system->except ? system->except : skd_except_builtin();
	skd_buffer_stream_init(&ctx->message, SKD_NULLPTR, system->allocator);
	ctx->message.stream.display = skd_context_display;
	return ctx->except
	    && system->random->fill(system->random->udata, &ctx->seed, sizeof ctx->seed);
}

void skd_profile_begin(SKDContext* ctx, SKDString name) {
	const SKDClock* const clock = ctx->system->clock;
	if (!clock) {
		return;
	}
	const SKDSpan span = { name, clock->now(clock->udata), 0 };
	const SKDAllocator* const allocator = ctx->system->allocator;
	if ((ctx->spans || skd_vec_new(ctx, ctx->spans, allocator, 64))
	 && (ctx->open || skd_vec_new(ctx, ctx->open, allocator, 16)))
	{
		skd_vec_push(ctx, ctx->open, (SKDUint32)skd_vec_length(ctx->spans));
		skd_vec_push(ctx, ctx->spans, span);
	}
}

SKDStatus skd_profile_end(SKDContext* ctx, SKDStatus status) {
	const SKDClock* const clock = ctx->system->clock;
	if (skd_vec_length(ctx->open) != 0) {
		ctx->spans[skd_vec_pop(ctx->open)].end = clock->now(clock->udata);
	}
	return status;
}

void skd_profile_write(const SKDContext* ctx, SKDStream* stream) {
	const SKDLength n_spans = skd_vec_length(ctx->spans);
	const SKDUint64 start = n_spans != 0 ? ctx->spans[0].begin : 0;
	skd_stream_print(stream, SKD_STRING("{\"traceEvents\":["));
	for (SKDLength i = 0; i < n_spans; i++) {
		const SKDSpan span = ctx->spans[i];
		const SKDUint64 at = span.begin - start;
		const SKDUint64 duration = span.end - span.begin;
		const SKDString comma = i != 0 ? SKD_STRING(",") : SKD_STRING("");
		skd_fmt(stream, "{}\n{{\"name\":\"{}\",\"ph\":\"X\",\"pid\":1,\"tid\":1,", comma, span.name);
		skd_fmt(stream, "\"ts\":{}.{:03},", at / 1000, at % 1000);
		skd_fmt(stream, "\"dur\":{}.{:03}}}", duration / 1000, duration % 1000);
	}
	skd_stream_print(stream, SKD_STRING("\n]}\n"));
}

void skd_report_(SKDContext* ctx, SKDDiagnostic diag, SKDString format, const SKDAny* args,
                 SKDLength count)
{
	SKDBufferStream* const message = &ctx->message;
	for (SKDLength i = 0; i < count; i++) {
		const SKDType* const type = skd_context_type(args[i].data, args[i].tag);
		if (type && type->kind == SKD_TYPE_KIND_POISON) {
			return;
		}
	}
	skd_fmt_(&message->stream, format, args, count);
	if (skd_buffer_stream_result(message, &diag.message) != SKD_STATUS_OK) {
		diag.message = SKD_STRING("out of memory writing this message");
	}
	ctx->reporter->display(ctx->reporter->udata, &diag);
	skd_buffer_stream_reset(message);
}

typedef struct SKDContextFrame SKDContextFrame;

struct SKDContextFrame {
	SKDContext* ctx;
	SKDExecute  fn;
	void*       udata;
};

// The stack is acquired inside the execute, where running out of memory raises.
static void skd_context_run(void* udata) {
	const SKDContextFrame* const frame = (const SKDContextFrame*)udata;
	SKDStack stack = { frame->ctx, skd_acquire_scratch(frame->ctx) };
	frame->fn(&stack, frame->udata);
	skd_release_scratch(frame->ctx, stack.arena);
}

SKDStatus skd_context_execute(SKDContext* ctx, SKDExecute fn, void* udata) {
	SKDExcept* const outer = ctx->env;
	SKDArena* const acquired = ctx->acquired;
	const SKDLength n_open = skd_vec_length(ctx->open);
	SKDContextFrame frame = { ctx, fn, udata };
	SKDExcept env;
	ctx->env = &env;
	const SKDBool returned = skd_except_execute(ctx, &env, skd_context_run, &frame);
	ctx->env = outer;
	if (returned) {
		return SKD_STATUS_OK;
	}
	const SKDClock* const clock = ctx->system->clock;
	while (ctx->acquired != acquired) {
		skd_release_scratch(ctx, ctx->acquired);
	}
	while (skd_vec_length(ctx->open) > n_open) {
		ctx->spans[skd_vec_pop(ctx->open)].end = clock->now(clock->udata);
	}
	skd_raise(ctx, ctx->raised);
	return ctx->raised;
}

SKDBool skd_raise(SKDContext* ctx, SKDStatus status) {
	if (status == SKD_STATUS_OOM && !ctx->oom) {
		skd_report(ctx, skd_diagnostic_bare(SKD_STATUS_OOM), "out of memory");
		ctx->oom = true;
	}
	ctx->raised = status;
	if (ctx->env) {
		skd_except_raise(ctx, ctx->env);
	}
	return false;
}

static void skd_context_link(SKDArena** list, SKDArena* arena) {
	arena->prev = SKD_NULLPTR;
	arena->next = *list;
	if (*list) {
		(*list)->prev = arena;
	}
	*list = arena;
}

static void skd_context_unlink(SKDArena** list, SKDArena* arena) {
	if (arena->prev) {
		arena->prev->next = arena->next;
	} else {
		*list = arena->next;
	}
	if (arena->next) {
		arena->next->prev = arena->prev;
	}
}

SKDHashSeed skd_acquire_seed(SKDContext* ctx) {
	SKDHashSeed seed = ctx->seed;
	seed.k0 += ctx->seeds++;
	return seed;
}

SKDArena* skd_acquire_scratch(SKDContext* ctx) {
	const SKDAllocator* const allocator = ctx->system->allocator;
	SKDArena* arena = ctx->free;
	if (arena) {
		skd_context_unlink(&ctx->free, arena);
	} else {
		arena = SKD_ALLOC(ctx, allocator, SKDArena, false);
		if (!arena) {
			return SKD_NULLPTR;
		}
		skd_arena_init(arena, allocator, SKD_SCRATCH_DEFAULT_CHUNK_SIZE);
	}
	skd_context_link(&ctx->acquired, arena);
	return arena;
}

void skd_release_scratch(SKDContext* ctx, SKDArena* scratch) {
	if (!scratch) {
		return;
	}
	skd_context_unlink(&ctx->acquired, scratch);
	skd_arena_reset(scratch);
	skd_context_link(&ctx->free, scratch);
}

static void skd_context_release_allocator(SKDContext* ctx, const SKDAllocator* allocator) {
	if (allocator) {
		skd_release_scratch(ctx, (SKDArena*)allocator->udata);
	}
}

void* skd_acquire_scratch_vec_(SKDContext* ctx, SKDLength elem_size, SKDLength capacity) {
	SKDArena* const scratch = skd_acquire_scratch(ctx);
	void* vec = SKD_NULLPTR;
	if (scratch && !skd_vec_new_(ctx, &vec, &scratch->allocator, elem_size, capacity)) {
		skd_release_scratch(ctx, scratch);
	}
	return vec;
}

void skd_release_scratch_vec_(SKDContext* ctx, void* vec) {
	SKDUint8* const data = *(SKDUint8**)vec;
	*(void**)vec = SKD_NULLPTR;
	if (data) {
		skd_context_release_allocator(ctx, SKD_VEC_HEADER(data)->allocator);
	}
}

SKDTable skd_acquire_scratch_table(SKDContext* ctx) {
	SKDArena* const scratch = skd_acquire_scratch(ctx);
	SKDTable table;
	skd_table_init(&table, scratch ? &scratch->allocator : SKD_NULLPTR, skd_acquire_seed(ctx));
	return table;
}

void skd_release_scratch_table(SKDContext* ctx, SKDTable* table) {
	const SKDAllocator* const allocator = table->allocator;
	skd_memory_fill(table, 0, sizeof *table);
	skd_context_release_allocator(ctx, allocator);
}

void skd_acquire_scratch_map_(SKDContext* ctx, SKDTable* table, void* keys, SKDLength key_size,
                              void* values, SKDLength value_size, SKDLength capacity)
{
	*table = skd_acquire_scratch_table(ctx);
	*(void**)keys = skd_acquire_scratch_vec_(ctx, key_size, capacity);
	if (values) {
		*(void**)values = skd_acquire_scratch_vec_(ctx, value_size, capacity);
	}
}

SKDBitset skd_acquire_scratch_bitset(SKDContext* ctx, SKDLength size) {
	SKDArena* const scratch = skd_acquire_scratch(ctx);
	SKDBitset bitset;
	skd_memory_fill(&bitset, 0, sizeof bitset);
	if (scratch && !skd_bitset_init(ctx, &bitset, &scratch->allocator, size)) {
		skd_release_scratch(ctx, scratch);
		skd_memory_fill(&bitset, 0, sizeof bitset);
	}
	return bitset;
}

void skd_release_scratch_bitset(SKDContext* ctx, SKDBitset* bitset) {
	const SKDAllocator* const allocator = bitset->allocator;
	skd_memory_fill(bitset, 0, sizeof *bitset);
	skd_context_release_allocator(ctx, allocator);
}

SKDStream* skd_acquire_scratch_stream(SKDContext* ctx, SKDBufferStream* stream) {
	SKDArena* const scratch = skd_acquire_scratch(ctx);
	skd_memory_fill(stream, 0, sizeof *stream);
	return scratch ? skd_buffer_stream_init(stream, ctx, &scratch->allocator) : SKD_NULLPTR;
}

void skd_release_scratch_stream(SKDContext* ctx, SKDBufferStream* stream) {
	const SKDAllocator* const allocator = stream->allocator;
	skd_buffer_stream_fini(stream);
	skd_context_release_allocator(ctx, allocator);
}

static void skd_context_free_all(SKDContext* ctx, SKDArena* list) {
	for (SKDArena* next; list; list = next) {
		next = list->next;
		skd_arena_fini(list);
		SKD_FREE(ctx->system->allocator, list, SKDArena);
	}
}

SKDBool skd_context_fini(SKDContext* ctx) {
	const SKDBool released = !ctx->acquired;
	skd_vec_delete(ctx->spans);
	skd_vec_delete(ctx->open);
	skd_buffer_stream_fini(&ctx->message);
	skd_context_free_all(ctx, ctx->acquired);
	skd_context_free_all(ctx, ctx->free);
	return released;
}
