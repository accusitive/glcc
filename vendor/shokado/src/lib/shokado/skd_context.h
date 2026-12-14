#ifndef SKD_CONTEXT_H
#define SKD_CONTEXT_H

#include "skd_common.h"
#include "skd_system.h"
#include "skd_arena.h"
#include "skd_table.h"
#include "skd_stream.h"
#include "skd_fmt.h"

SKD_EXTERN_C_BEGIN

typedef struct SKDSpan SKDSpan;

// Scratch memory of one execute, released together when the execute returns or raises.
struct SKDStack {
	SKDContext* ctx;
	SKDArena*   arena;
};

typedef void (*SKDExecute)(SKDStack* stack, void* udata);

struct SKDSpan {
	SKDString name;
	SKDUint64 begin;
	SKDUint64 end;
};

struct SKDContext {
	SKDVersion               version;
	const SKDSystem*         system;
	const SKDReporter*       reporter;
	const SKDExceptHandling* except;
	SKDExcept*               env;
	SKDVec(SKDSpan)          spans;    // backed by the system's allocator
	SKDVec(SKDUint32)        open;     // spans not ended yet, innermost last, backed by the system's allocator
	SKDArena*                acquired; // acquired scratch arenas, backed by the system's allocator
	SKDArena*                free;     // released scratch arenas with the first chunk still allocated, backed by the system's allocator
	SKDBufferStream          message;  // backed by the system's allocator
	SKDStatus                raised;   // by the running execute
	SKDBool                  oom;      // set by skd_raise, never cleared
	SKDHashSeed              seed;
	SKDUint64                seeds;
};

SKD_API SKDBool skd_context_init(SKDContext* ctx, const SKDSystem* system,
                                 const SKDReporter* reporter);
SKD_API void skd_report_(SKDContext* ctx, SKDDiagnostic diag, SKDString format, const SKDAny* args,
                         SKDLength count);
SKD_API SKDStatus skd_context_execute(SKDContext* ctx, SKDExecute fn, void* udata);
SKD_API SKDBool skd_raise(SKDContext* ctx, SKDStatus status);
SKD_API void skd_profile_begin(SKDContext* ctx, SKDString name);
SKD_API SKDStatus skd_profile_end(SKDContext* ctx, SKDStatus status);
SKD_API void skd_profile_write(const SKDContext* ctx, SKDStream* stream);
// False when a scratch arena was never released.
SKD_API SKDBool skd_context_fini(SKDContext* ctx);

SKD_API SKDArena* skd_acquire_scratch(SKDContext* ctx);
SKDHashSeed skd_acquire_seed(SKDContext* ctx);
SKD_API void skd_release_scratch(SKDContext* ctx, SKDArena* scratch);

// Allocate an object or an array on the stack of an execute. The memory is not freed on its own.
#define skd_alloca_object(stack, T) \
	((T*)skd_alloc((stack)->ctx, &(stack)->arena->allocator, sizeof(T), SKD_ALIGNOF(T), false))
#define skd_alloca_array(stack, T, count) \
	((T*)skd_alloc_array((stack)->ctx, &(stack)->arena->allocator, sizeof(T), (count), \
		SKD_ALIGNOF(T), false))

#define skd_acquire_scratch_vec(ctx, T, capacity) \
	((T*)skd_acquire_scratch_vec_((ctx), sizeof(T), (capacity)))
#define skd_release_scratch_vec(ctx, vec) \
	skd_release_scratch_vec_((ctx), &(vec))

SKD_API void* skd_acquire_scratch_vec_(SKDContext* ctx, SKDLength elem_size, SKDLength capacity);
SKD_API void skd_release_scratch_vec_(SKDContext* ctx, void* vec);
SKD_API SKDTable skd_acquire_scratch_table(SKDContext* ctx);
SKD_API void skd_release_scratch_table(SKDContext* ctx, SKDTable* table);
SKD_API void skd_acquire_scratch_map_(SKDContext* ctx, SKDTable* table, void* keys,
                                      SKDLength key_size, void* values, SKDLength value_size,
                                      SKDLength capacity);
#define skd_acquire_scratch_map(ctx, map, capacity) \
	skd_acquire_scratch_map_((ctx), &(map)->table, &(map)->keys, sizeof *(map)->keys, \
		&(map)->values, sizeof *(map)->values, (capacity))
#define skd_acquire_scratch_set(ctx, set, capacity) \
	skd_acquire_scratch_map_((ctx), &(set)->table, &(set)->keys, sizeof *(set)->keys, \
		SKD_NULLPTR, 0, (capacity))
#define skd_release_scratch_map(ctx, map) \
	(skd_release_scratch_vec((ctx), (map)->values), \
	 skd_release_scratch_vec((ctx), (map)->keys), \
	 skd_release_scratch_table((ctx), &(map)->table))
#define skd_release_scratch_set(ctx, set) \
	(skd_release_scratch_vec((ctx), (set)->keys), \
	 skd_release_scratch_table((ctx), &(set)->table))
#define SKD_SCRATCH_ACQUIRE_VEC(o, name, T, size) (o)->name = skd_acquire_scratch_vec(ctx, T, size);
#define SKD_SCRATCH_ACQUIRE_TABLE(o, name) (o)->name = skd_acquire_scratch_table(ctx);
#define SKD_SCRATCH_ACQUIRE_MAP(o, name, size) skd_acquire_scratch_map(ctx, &(o)->name, size);
#define SKD_SCRATCH_ACQUIRE_SET(o, name, size) skd_acquire_scratch_set(ctx, &(o)->name, size);
#define SKD_SCRATCH_RELEASE_VEC(o, name, T, size) skd_release_scratch_vec(ctx, (o)->name);
#define SKD_SCRATCH_RELEASE_TABLE(o, name) skd_release_scratch_table(ctx, &(o)->name);
#define SKD_SCRATCH_RELEASE_MAP(o, name, size) skd_release_scratch_map(ctx, &(o)->name);
#define SKD_SCRATCH_RELEASE_SET(o, name, size) skd_release_scratch_set(ctx, &(o)->name);
#define skd_acquire_scratch_members(list, o) \
	list(o, SKD_SCRATCH_ACQUIRE_VEC, SKD_SCRATCH_ACQUIRE_TABLE, SKD_SCRATCH_ACQUIRE_MAP, \
		SKD_SCRATCH_ACQUIRE_SET)
#define skd_release_scratch_members(list, o) \
	list(o, SKD_SCRATCH_RELEASE_VEC, SKD_SCRATCH_RELEASE_TABLE, SKD_SCRATCH_RELEASE_MAP, \
		SKD_SCRATCH_RELEASE_SET)
SKD_API SKDBitset skd_acquire_scratch_bitset(SKDContext* ctx, SKDLength size);
SKD_API void skd_release_scratch_bitset(SKDContext* ctx, SKDBitset* bitset);
SKD_API SKDStream* skd_acquire_scratch_stream(SKDContext* ctx, SKDBufferStream* stream);
SKD_API void skd_release_scratch_stream(SKDContext* ctx, SKDBufferStream* stream);

SKD_EXTERN_C_END

#if defined(__cplusplus)
template<SKDLength N, typename... T>
SKD_INLINE void skd_report(SKDContext* ctx, SKDDiagnostic diag, const char (&format)[N],
                           const T&... args)
{
	const SKDAny any[] = {
		{ SKD_NULLPTR, SKD_TAG_BOOL },
		skd_any(args)...
	};
	skd_report_(ctx, diag, skd_string_make((SKDUint8*)format, N - 1), any + 1, sizeof...(T));
}
#else
#define skd_report(ctx, diag, ...) skd_report_((ctx), (diag), SKD_FMT_ARGS(__VA_ARGS__))
#endif

#define skd_fail(ctx, status, ...) \
	(skd_report((ctx), skd_diagnostic_bare(status), __VA_ARGS__), skd_raise((ctx), (status)))

#endif
