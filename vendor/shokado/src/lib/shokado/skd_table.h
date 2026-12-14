#ifndef SKD_TABLE_H
#define SKD_TABLE_H

#include "skd_hash.h"

SKD_EXTERN_C_BEGIN

// Integer to integer mapping table used to build hash maps and hash sets. Rather than behaving as a
// container, the caller maintains their own open-addressed array and this provides indices into it.
//
// SKDMap and SKDSet store their keys in a vec beside the table and refer to the functions of their
// keys with an id: <id>_table_hash is used for the hash key and <id>_table_compare compares the key
// at an index with a key. The id carries the prefix of its owner, as in skd_string. Since pointers
// and integers are their pointer-sized keys, their compare is SKD_NULLPTR.
//
// The inlining of skd_table_next is deliberate here so that the SKDTableEqual is seen by the
// compiler and no indirect function call is ever made to compare keys. Likewise, the hash is called
// directly and passed in for the same reason. When the comparison is SKD_NULLPTR, we rely on LICM
// to hoist the '!equal' check out and fold the constant in as well. This table has gone through
// several revisions to achieve the performance of a type-generic hashtable container.

typedef struct SKDTable     SKDTable;
typedef struct SKDTableSlot SKDTableSlot;

typedef SKDBool (*SKDTableEqual)(const void* udata, SKDUint32 index, const void* key);

#define SKD_TABLE_START SKD_LENGTH_MAX

struct SKDTableSlot {
	SKDUint64 hash;
	SKDUint32 value;
	SKDUint32 spread;
};

struct SKDTable {
	const SKDAllocator* allocator; // The backing allocator for this table
	SKDTableSlot*       slots;
	SKDLength           capacity;
	SKDLength           count;
	SKDHashSeed         seed;
};

SKD_API SKDLength skd_table_spread(SKDHashSeed seed, SKDUint64 hash);
SKD_API void skd_table_init(SKDTable* table, const SKDAllocator* allocator, SKDHashSeed seed);
SKD_API SKDBool skd_table_insert(SKDContext* ctx, SKDTable* table, SKDUint64 hash, SKDUint32 index);
SKD_API void skd_table_replace(SKDTable* table, SKDLength cursor, SKDUint32 index);
SKD_API void skd_table_clear(SKDTable* table);
SKD_API void skd_table_fini(SKDTable* table);

SKD_INLINE SKDBool skd_table_next(const SKDTable* table, SKDUint64 hash, SKDTableEqual equal,
                                  const void* udata, const void* key, SKDLength* cursor,
                                  SKDUint32* index)
{
	if (table->capacity == 0) {
		return false;
	}
	const SKDLength mask = table->capacity - 1;
	const SKDBool first = *cursor == SKD_TABLE_START;
	SKDLength slot = (first ? skd_table_spread(table->seed, hash) : *cursor + 1) & mask;
	for (;; slot = (slot + 1) & mask) {
		const SKDTableSlot* const entry = &table->slots[slot];
		if (entry->value == 0) {
			return false;
		} else if (entry->hash == hash && (!equal || equal(udata, entry->value - 1, key))) {
			*cursor = slot;
			*index = entry->value - 1;
			return true;
		}
	}
}

SKD_INLINE SKDBool skd_table_find(const SKDTable* table, SKDUint64 hash, SKDTableEqual equal,
                                  const void* udata, const void* key, SKDUint32* index)
{
	SKDLength cursor = SKD_TABLE_START;
	return skd_table_next(table, hash, equal, udata, key, &cursor, index);
}

SKD_INLINE SKDBool skd_table_find_key(const SKDTable* table, SKDUint64 hash, SKDUint32* index) {
	return skd_table_find(table, hash, SKD_NULLPTR, SKD_NULLPTR, SKD_NULLPTR, index);
}

SKD_INLINE SKDBool skd_table_append(SKDContext* ctx, SKDBool pushed, SKDTable* table,
                                    SKDUint64 hash, const void* keys)
{
	return pushed && skd_table_insert(ctx, table, hash, skd_vec_length(*(void* const*)keys) - 1);
}

#define SKDMap(K, V) struct { SKDTable table; SKDVec(K) keys; SKDVec(V) values; }
#define SKDSet(K)    struct { SKDTable table; SKDVec(K) keys; }

#define skd_map_new(ctx, map, allocator, seed, capacity) \
	(skd_table_init(&(map)->table, (allocator), (seed)), \
	 skd_vec_new((ctx), (map)->keys, (allocator), (capacity)) \
	 && skd_vec_new((ctx), (map)->values, (allocator), (capacity)))
#define skd_set_new(ctx, set, allocator, seed, capacity) \
	(skd_table_init(&(set)->table, (allocator), (seed)), \
	 skd_vec_new((ctx), (set)->keys, (allocator), (capacity)))

#define skd_map_find(id, map, key, index) \
	skd_table_find(&(map)->table, id##_table_hash(key), \
		id##_table_compare, (map)->keys, &(key), (index))
#define skd_map_insert(ctx, id, map, key, value) \
	skd_table_append((ctx), \
		skd_vec_push((ctx), (map)->keys, (key)) \
		&& skd_vec_push((ctx), (map)->values, (value)), \
		&(map)->table, id##_table_hash(key), &(map)->keys)
#define skd_map_delete(map) \
	(skd_table_fini(&(map)->table), skd_vec_delete((map)->keys), skd_vec_delete((map)->values))
#define skd_map_clear(map) \
	(skd_table_clear(&(map)->table), skd_vec_clear((map)->keys), skd_vec_clear((map)->values))

#define skd_set_find skd_map_find
#define skd_set_insert(ctx, id, set, key) \
	skd_table_append((ctx), skd_vec_push((ctx), (set)->keys, (key)), &(set)->table, \
		id##_table_hash(key), &(set)->keys)
#define skd_set_delete(set) (skd_table_fini(&(set)->table), skd_vec_delete((set)->keys))
#define skd_set_clear(set) (skd_table_clear(&(set)->table), skd_vec_clear((set)->keys))

SKD_INLINE SKDUint64 skd_string_table_hash(SKDString key) {
	return skd_hash_string(SKD_HASH_SEED, key);
}

SKD_INLINE SKDBool skd_string_table_compare(const void* keys, SKDUint32 index, const void* key) {
	return skd_string_equal(((const SKDString*)keys)[index], *(const SKDString*)key);
}

SKD_INLINE SKDUint64 skd_pointer_table_hash(const void* key) {
	return skd_hash_key(key);
}
#define skd_pointer_table_compare SKD_NULLPTR

SKD_INLINE SKDUint64 skd_u64_table_hash(SKDUint64 key) {
	return key;
}
#define skd_u64_table_compare SKD_NULLPTR

SKD_EXTERN_C_END

#endif
