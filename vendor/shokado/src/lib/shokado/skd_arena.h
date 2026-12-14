#ifndef SKD_ARENA_H
#define SKD_ARENA_H

#include "skd_common.h"
#include "skd_system.h"

SKD_EXTERN_C_BEGIN

// Implementation of an arena allocator. Backing allocator is used to allocate chunks that are
// threaded into an intrusive linked-list. Allocations are then bump allocated out of chunks.
// Supports in-place reallocation and deallocation for the most recent allocation.

typedef struct SKDArenaChunk SKDArenaChunk;
typedef struct SKDArena      SKDArena;

struct SKDArena {
	SKDAllocator        allocator; // allocates from this arena
	const SKDAllocator* backing;   // The backing allocator for this arena
	SKDArenaChunk*      chunk;
	SKDLength           chunk_size;
	SKDUint8*           last;
	SKDArena*           next;      // The next usable arena in the held or free scratch lists
	SKDArena*           prev;      // previous arena in the same list
};

SKD_API void skd_arena_init(SKDArena* arena, const SKDAllocator* backing, SKDLength chunk_size);
SKD_API void* skd_arena_alloc(SKDArena* arena, SKDLength size, SKDLength alignment);
SKD_API void* skd_arena_realloc(SKDArena* arena, void* data, SKDLength old_size, SKDLength new_size,
                                SKDLength alignment);
SKD_API void skd_arena_free(SKDArena* arena, void* data);
SKD_API void skd_arena_reset(SKDArena* arena);
SKD_API void skd_arena_fini(SKDArena* arena);

SKD_EXTERN_C_END

#endif
