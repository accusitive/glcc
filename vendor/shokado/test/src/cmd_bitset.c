#include "cmd.h"

#define BITSET_WORDS 3
#define BITSET_SIZE  (BITSET_WORDS * SKD_BITSET_BITS)
#define BITSET_RUNS  3

typedef struct Bits Bits;

struct Bits {
	SKDBitsetWord words[BITSET_WORDS];
	SKDBitset     set;
};

static void bitset_view(Bits* bits) {
	bits->set.allocator = SKD_NULLPTR;
	bits->set.words = bits->words;
	bits->set.size = BITSET_SIZE;
}

static void bitset_fill(Bits* bits, SKDUint64* seed, SKDLength run) {
	for (SKDLength i = 0; i < BITSET_WORDS; i++) {
		*seed = *seed * 6364136223846793005ull + 1442695040888963407ull;
		bits->words[i] = run == 0 ? (SKDBitsetWord)(*seed ^ *seed >> 31) : ~(SKDBitsetWord)0;
	}
	if (run == 2) {
		skd_bitset_clear(&bits->set, (SKDLength)(*seed >> 40) % BITSET_SIZE);
	}
}

static SKDBool bitset_equal(const Bits* a, const Bits* b) {
	return skd_memory_compare(a->words, b->words, sizeof a->words) == 0;
}

static SKDBool bitset_ranges(const Bits* bits, SKDLength first, SKDLength count) {
	Bits marked = *bits;
	Bits cleared = *bits;
	Bits want_marked = *bits;
	Bits want_cleared = *bits;
	SKDBool all = true;
	bitset_view(&marked);
	bitset_view(&cleared);
	bitset_view(&want_marked);
	bitset_view(&want_cleared);
	for (SKDLength at = first; at < first + count; at++) {
		all = all && skd_bitset_test(&bits->set, at);
		skd_bitset_mark(&want_marked.set, at);
		skd_bitset_clear(&want_cleared.set, at);
	}
	skd_bitset_mark_range(&marked.set, first, count);
	skd_bitset_clear_range(&cleared.set, first, count);
	return bitset_equal(&marked, &want_marked) && bitset_equal(&cleared, &want_cleared)
	    && skd_bitset_test_range(&bits->set, first, count) == all;
}

static SKDLength bitset_resizes(SKDContext* ctx) {
	SKDBitset set = skd_acquire_scratch_bitset(ctx, 0);
	SKDLength wrong = 0;
	for (SKDLength size = 1; size <= BITSET_SIZE; size++) {
		skd_bitset_resize(ctx, &set, size);
		wrong += skd_bitset_test(&set, size - 1);
		if (size % 3 == 0) {
			skd_bitset_mark(&set, size - 1);
		}
		for (SKDLength at = 0; at < size; at++) {
			wrong += skd_bitset_test(&set, at) != (at % 3 == 2);
		}
	}
	skd_bitset_resize(ctx, &set, 1);
	skd_bitset_resize(ctx, &set, BITSET_SIZE);
	for (SKDLength at = 0; at < BITSET_SIZE; at++) {
		wrong += skd_bitset_test(&set, at);
	}
	skd_bitset_resize(ctx, &set, 0);
	skd_release_scratch_bitset(ctx, &set);
	return wrong;
}

static SKDBool bitset_test(Suite* suite) {
	SKDUint64 seed = 1;
	SKDLength wrong = bitset_resizes(&suite->host.context);
	Bits bits;
	bitset_view(&bits);
	for (SKDLength run = 0; run < BITSET_RUNS; run++) {
		for (SKDLength first = 0; first <= BITSET_SIZE; first++) {
			bitset_fill(&bits, &seed, run);
			for (SKDLength count = 0; first + count <= BITSET_SIZE; count++) {
				wrong += !bitset_ranges(&bits, first, count);
			}
		}
	}
	return wrong == 0 || suite_fail(suite, "{} bitset range operations went wrong", wrong);
}

const Cmd CMD_BITSET = { SKD_STRING_INIT("bitset"), bitset_test };
