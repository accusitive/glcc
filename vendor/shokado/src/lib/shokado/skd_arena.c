#include "skd_arena.h"

struct SKDArenaChunk {
	SKDArenaChunk* next;
	SKDUint8*      last; // The most recent allocation
	SKDLength      capacity;
	SKDLength      used;
	SKDLength      alignment;
};

#define SKD_ARENA_ALIGN 16
#define SKD_ARENA_HEADER_SIZE SKD_ALIGN(sizeof(SKDArenaChunk), SKD_ARENA_ALIGN)

static SKDUint8* skd_arena_chunk_data(SKDArenaChunk* chunk) {
	return (SKDUint8*)chunk + SKD_ARENA_HEADER_SIZE;
}

static SKDLength skd_arena_offset(SKDArenaChunk* chunk, void* data) {
	return (SKDLength)((SKDUint8*)data - skd_arena_chunk_data(chunk));
}

static void skd_arena_chunk_free(SKDArena* arena, SKDArenaChunk* chunk) {
	const SKDLength size = SKD_ARENA_HEADER_SIZE + chunk->capacity;
	skd_free(arena->backing, chunk, size, chunk->alignment);
}

static void* skd_arena_bump(SKDArena* arena, SKDLength size, SKDLength align) {
	SKDArenaChunk* const chunk = arena->chunk;
	if (!chunk) {
		return SKD_NULLPTR;
	}
	SKDUint8* const base = skd_arena_chunk_data(chunk);
	const SKDAddress at = (SKDAddress)base;
	const SKDLength offset = (SKDLength)(SKD_ALIGN(at + chunk->used, align) - at);
	if (offset > chunk->capacity || size > chunk->capacity - offset) {
		return SKD_NULLPTR;
	}
	chunk->used = offset + size;
	return arena->last = base + offset;
}

static void* skd_arena_interface_alloc(void* udata, SKDLength size, SKDLength align) {
	return skd_arena_alloc((SKDArena*)udata, size, align);
}

static void* skd_arena_interface_realloc(void* udata, void* data, SKDLength old_size,
                                         SKDLength new_size, SKDLength align)
{
	return skd_arena_realloc((SKDArena*)udata, data, old_size, new_size, align);
}

static void skd_arena_interface_free(void* udata, void* data, SKDLength size, SKDLength align) {
	(void)size, (void)align;
	skd_arena_free((SKDArena*)udata, data);
}

void skd_arena_init(SKDArena* arena, const SKDAllocator* backing, SKDLength chunk_size) {
	const SKDAllocator allocator = {
		skd_arena_interface_alloc,
		skd_arena_interface_realloc,
		skd_arena_interface_free,
		arena
	};
	skd_memory_fill(arena, 0, sizeof *arena);
	arena->allocator = allocator;
	arena->backing = backing;
	arena->chunk_size = chunk_size ? chunk_size : SKD_ARENA_DEFAULT_CHUNK_SIZE;
}

static SKDLength skd_arena_capacity(const SKDArena* arena, SKDLength need) {
	const SKDLength size = arena->chunk_size;
	const SKDLength chunks = need / size + (need % size != 0);
	return chunks > (SKD_LENGTH_MAX - SKD_ARENA_HEADER_SIZE) / size ? 0 : chunks * size;
}

void* skd_arena_alloc(SKDArena* arena, SKDLength size, SKDLength align) {
	const SKDLength grain = SKD_MAX(align, SKD_ARENA_ALIGN);
	void* const data = skd_arena_bump(arena, size, align);
	if (data || size > SKD_LENGTH_MAX - SKD_ARENA_HEADER_SIZE - grain) {
		return data;
	}
	// Large alignments might push the data past the header.
	const SKDLength cap = skd_arena_capacity(arena, size + grain);
	const SKDLength bytes = SKD_ARENA_HEADER_SIZE + cap;
	SKDArenaChunk* const chunk = cap
		? (SKDArenaChunk*)skd_alloc(SKD_NULLPTR, arena->backing, bytes, grain, false)
		: SKD_NULLPTR;
	if (!chunk) {
		return SKD_NULLPTR;
	}
	chunk->used = 0;
	chunk->capacity = cap;
	chunk->alignment = grain;
	chunk->last = arena->last;
	chunk->next = arena->chunk;
	arena->chunk = chunk;
	return skd_arena_bump(arena, size, align);
}

void* skd_arena_realloc(SKDArena* arena, void* data, SKDLength old_size, SKDLength new_size,
                        SKDLength align)
{
	SKDArenaChunk* const chunk = arena->chunk;
	if ((SKDUint8*)data == arena->last) {
		const SKDLength offset = skd_arena_offset(chunk, data);
		if (new_size <= chunk->capacity - offset) {
			chunk->used = offset + new_size;
			return data;
		} else if (offset == 0 && align <= chunk->alignment) {
			const SKDLength cap = skd_arena_capacity(arena, new_size);
			const SKDAllocator* const backing = arena->backing;
			const SKDLength had = SKD_ARENA_HEADER_SIZE + chunk->capacity;
			const SKDLength bytes = SKD_ARENA_HEADER_SIZE + cap;
			SKDArenaChunk* const grown = cap
				? (SKDArenaChunk*)skd_realloc(SKD_NULLPTR, backing, chunk, had, bytes, chunk->alignment)
				: SKD_NULLPTR;
			if (!grown) {
				return SKD_NULLPTR;
			}
			grown->capacity = cap;
			grown->used = new_size;
			arena->chunk = grown;
			return arena->last = skd_arena_chunk_data(grown);
		}
	} else if (new_size <= old_size) {
		return data;
	}
	void* const moved = skd_arena_alloc(arena, new_size, align);
	if (!moved) {
		return SKD_NULLPTR;
	}
	skd_memory_copy(moved, data, old_size);
	return moved;
}

void skd_arena_free(SKDArena* arena, void* data) {
	SKDArenaChunk* const chunk = arena->chunk;
	if ((SKDUint8*)data != arena->last) {
		return;
	} else if (chunk->next && skd_arena_offset(chunk, data) == 0) {
		arena->chunk = chunk->next;
		arena->last = chunk->last;
		skd_arena_chunk_free(arena, chunk);
	} else {
		chunk->used = skd_arena_offset(chunk, data);
		arena->last = SKD_NULLPTR;
	}
}

void skd_arena_reset(SKDArena* arena) {
	SKDArenaChunk* first = arena->chunk;
	while (first && first->next) {
		SKDArenaChunk* const next = first->next;
		skd_arena_chunk_free(arena, first);
		first = next;
	}
	if (first) {
		first->used = 0;
	}
	arena->chunk = first;
	arena->last = SKD_NULLPTR;
}

void skd_arena_fini(SKDArena* arena) {
	for (SKDArenaChunk *chunk = arena->chunk, *next; chunk; chunk = next) {
		next = chunk->next;
		skd_arena_chunk_free(arena, chunk);
	}
	arena->chunk = SKD_NULLPTR;
	arena->last = SKD_NULLPTR;
}
