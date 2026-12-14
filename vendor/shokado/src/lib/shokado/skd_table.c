#include "skd_table.h"
#include "skd_system.h"

static const SKDUint64 SKD_SIPHASH_START[4] = {
	0x736f6d6570736575ull, 0x646f72616e646f6dull, 0x6c7967656e657261ull, 0x7465646279746573ull
};

static SKDUint64 skd_siphash_rotate(SKDUint64 value, SKDUint32 by) {
	return value << by | value >> (64 - by);
}

static void skd_siphash_round(SKDUint64* v) {
	v[0] += v[1];
	v[1] = skd_siphash_rotate(v[1], 13) ^ v[0];
	v[0] = skd_siphash_rotate(v[0], 32);
	v[2] += v[3];
	v[3] = skd_siphash_rotate(v[3], 16) ^ v[2];
	v[0] += v[3];
	v[3] = skd_siphash_rotate(v[3], 21) ^ v[0];
	v[2] += v[1];
	v[1] = skd_siphash_rotate(v[1], 17) ^ v[2];
	v[2] = skd_siphash_rotate(v[2], 32);
}

static void skd_siphash_word(SKDUint64* v, SKDUint64 word) {
	v[3] ^= word;
	skd_siphash_round(v);
	v[0] ^= word;
}

// Spread a hash with SipHash-1-3 keyed by the seed of the table. Slots are chosen from the low bits
// alone.
SKDLength skd_table_spread(SKDHashSeed seed, SKDUint64 hash) {
	SKDUint64 v[4];
	for (SKDUint32 i = 0; i < 4; i++) {
		v[i] = SKD_SIPHASH_START[i] ^ (i & 1 ? seed.k1 : seed.k0);
	}
	skd_siphash_word(v, hash);
	skd_siphash_word(v, 8ull << 56);
	v[2] ^= 0xff;
	for (SKDUint32 i = 0; i < 3; i++) {
		skd_siphash_round(v);
	}
	return (SKDLength)(v[0] ^ v[1] ^ v[2] ^ v[3]);
}

void skd_table_init(SKDTable* table, const SKDAllocator* allocator, SKDHashSeed seed) {
	skd_memory_fill(table, 0, sizeof *table);
	table->allocator = allocator;
	table->seed = seed;
}

static void skd_table_place(SKDTableSlot* slots, SKDLength capacity, SKDUint64 hash,
                            SKDUint32 spread, SKDUint32 value)
{
	const SKDLength mask = capacity - 1;
	SKDLength slot = spread & mask;
	while (slots[slot].value != 0) {
		slot = (slot + 1) & mask;
	}
	slots[slot] = skd_agg(SKDTableSlot){ hash, value, spread };
}

SKDBool skd_table_insert(SKDContext* ctx, SKDTable* table, SKDUint64 hash, SKDUint32 index) {
	if (index == 0xffffffffu) {
		skd_alloc_fail(ctx);
		return false;
	} else if ((table->count + 1) * 2 > table->capacity) {
		const SKDAllocator* const allocator = table->allocator;
		const SKDLength old = table->capacity;
		const SKDLength size = old ? old * 2 : SKD_TABLE_MINIMUM;
		SKDTableSlot* const slots = SKD_ALLOC_ARRAY(ctx, allocator, SKDTableSlot, size, true);
		if (!slots) {
			return false;
		}
		SKDLength empty = 0;
		for (; empty < old && table->slots[empty].value != 0; empty++) {
		}
		for (SKDLength i = 1; i <= old; i++) {
			const SKDTableSlot* const entry = &table->slots[(empty + i) & (old - 1)];
			if (entry->value == 0) {
				continue;
			}
			skd_table_place(slots, size, entry->hash, entry->spread, entry->value);
		}
		SKD_FREE_ARRAY(allocator, table->slots, SKDTableSlot, old);
		table->slots = slots;
		table->capacity = size;
	}
	const SKDUint32 spread = (SKDUint32)skd_table_spread(table->seed, hash);
	skd_table_place(table->slots, table->capacity, hash, spread, index + 1);
	table->count++;
	return true;
}

void skd_table_replace(SKDTable* table, SKDLength cursor, SKDUint32 index) {
	table->slots[cursor].value = index + 1;
}

void skd_table_clear(SKDTable* table) {
	const SKDLength sparse = table->count * SKD_TABLE_SHRINK_FACTOR;
	if (table->capacity > SKD_TABLE_MINIMUM && table->capacity > sparse) {
		skd_table_fini(table);
		return;
	}
	skd_memory_fill(table->slots, 0, sizeof(SKDTableSlot) * table->capacity);
	table->count = 0;
}

void skd_table_fini(SKDTable* table) {
	SKD_FREE_ARRAY(table->allocator, table->slots, SKDTableSlot, table->capacity);
	skd_table_init(table, table->allocator, table->seed);
}
