#ifndef SKD_CONFIG_H
#define SKD_CONFIG_H

// Configuration knobs for Shokado.

#define SKD_VERSION_MAJOR 0
#define SKD_VERSION_MINOR 1
#define SKD_VERSION_PATCH 1

// Memory

// Default arena chunk size in bytes. Larger allocations are a multiple of this chunk size.
#define SKD_ARENA_DEFAULT_CHUNK_SIZE 1048576

// Default scratch chunk size in bytes. Larger allocations are a multiple of this chunk size.
#define SKD_SCRATCH_DEFAULT_CHUNK_SIZE 16384

// Small buffer inline storage size. Larger buffer streams switch to the heap when out of inline
// storage.
#define SKD_BUFFER_CAPACITY 4096

// Words of storage in a SKDExcept for the state of one execution. Exception handling given by the
// host keeps its state there and can store a pointer to more in the first word.
#define SKD_EXCEPT_WORDS 32

// Minimum number of slots a table should start with.
#define SKD_TABLE_MINIMUM 16

// Ratio of slots to entries above which clearing a table frees the slots.
#define SKD_TABLE_SHRINK_FACTOR 8

// Nesting

// Deepest nesting of expressions, statements, and types in the source, of the checks sema makes
// inside one another, and of ifs and loops in a module. Deeper nesting is an error, IR images
// nested deeper are refused, and calls are not inlined where inlining would nest deeper. This limit
// is necessary to bound the stack, as the parser, sema, the verifier, passes, and the instancer
// recurse once per level. Types, nested instantiations, and the chains of 'const for' variables a
// proof follows are limited to a sixteenth of it, as their walks run inside the others or recurse
// through larger frames.
#define SKD_DEPTH 1024

// IR

// Maximum number of continue and break edges in one loop. Loops with more edges are refused. Calls
// are left in place when inlining them would go past this. This limit is necessary to bound the
// memory the verifier allocates for the edges of each loop.
#define SKD_IR_EDGES 65536

// Maximum number of scalars in one constant or in the data of one constant global. Larger ones are
// an error. This limit is necessary to bound the memory used to fold constants. The SPIR-V
// generator applies the same limit to the parts of aggregates it rebuilds for copies and selects.
#define SKD_CONST_LIMIT (1u << 20)

// Maximum size, in bytes, of an array or table built, folded, or split as one value rather than
// kept in memory and filled or read with a loop. Larger sequences live in locals or constant
// globals so the IR stays proportional to the source rather than to array sizes.
#define SKD_VALUE_LIMIT 128

// Instantiation budget in instructions of generic functions. The number of instructions in the
// module is multiplied by SKD_IR_INSTANCE_GROWTH and SKD_IR_INSTANCE_BASE is added. Calls that
// would instantiate past the budget are an error. This limit is necessary to prevent exponential
// growth, as each instance can call several more.
#define SKD_IR_INSTANCE_GROWTH 4
#define SKD_IR_INSTANCE_BASE (1u << 16)

// Optimizer

// Inlining budget in units of IR size. The size of the module is multiplied by
// SKD_OPT_INLINE_GROWTH and SKD_OPT_INLINE_BASE is added. Calls that would exceed the budget are
// not inlined. This limit is necessary to prevent exponential growth, as each call inlines a
// separate clone of the callee and clones multiply at every level of the call graph. In the future,
// loop rolling will be used to bound this growth further. Calls to functions marked inline(true)
// skip the budget and stop at SKD_OPT_INLINE_CEILING units instead.
#define SKD_OPT_INLINE_GROWTH 4
#define SKD_OPT_INLINE_BASE (1u << 21)
#define SKD_OPT_INLINE_CEILING (1u << 24)

// Maximum number of leaves a struct or array is split into by scalar replacement of aggregates.
// Larger ones are left whole. This limit is necessary to keep each copy of a large aggregate from
// turning into one instruction per leaf.
#define SKD_OPT_SROA_LEAVES 64

// Growth budget for scalar replacement of aggregates, in instructions. The size of the function is
// multiplied by SKD_OPT_SROA_GROWTH and SKD_OPT_SROA_LEAVES is added. Functions that would grow
// past the budget are not split. This limit is necessary as each PHI and select of an aggregate
// becomes one instruction per leaf.
#define SKD_OPT_SROA_GROWTH 4

// Percentage of the scalars of a loaded struct or array that must be read for the load to stay
// whole. Loads that read less than this are narrowed to loads of only the parts read. This limit is
// necessary as reading nearly all of an aggregate in pieces needs more instructions than one load
// of the whole.
#define SKD_OPT_NARROW_SHARE 90

// Maximum number of instructions in both arms of an if for it to be converted into selects. Larger
// ifs stay branches. This limit is necessary as both arms of a converted if always run.
#define SKD_OPT_IFCONV_LIMIT 16

// Maximum number of instructions cloned to invert a loop, the test of the loop counted once for the
// guard and once for every continue. Larger loops keep their test at the top. This limit is
// necessary as every continue of an inverted loop gets its own clone of the test.
#define SKD_OPT_INVERT_LIMIT 256

// Maximum number of inserts an extract is folded through in one run of the fold pass. The extract
// keeps the value it reached, so the next run goes on from there. This limit is necessary as every
// extract of a long chain of inserts would otherwise walk the whole chain.
#define SKD_OPT_FOLD_DEPTH 64

// Generators

// Most ranges of a domain tested or chosen between one at a time by member and rank. Domains with
// more ranges are searched in halves through constant tables of their ranges instead.
#define SKD_LOWER_SEARCH 8

// Maximum number of outputs of an entry point in SPIR-V. Entry points with more outputs fail. This
// limit is necessary to keep the output variables in a fixed array.
#define SKD_SPIRV_OUTPUT_LIMIT 16

// VM

// Largest live stack, in bytes, copied at loop back-edges to find loops that can never end, where
// the stack and back-edge repeat with nothing stored outside the stack in between. Loops with
// larger stacks are stopped only by the step limit. This limit is necessary to bound the copy, as
// it is made into a fixed buffer.
#define SKD_VM_SNAPSHOT 4096

// Formatting

// Maximum padding width in a format such as '{:>8}'. Wider is a malformed format. This limit is
// necessary to keep the width from overflowing while it is parsed.
#define SKD_FMT_WIDTH_LIMIT 9999

// Bits in each word of a bitset, 64 or 32. 32 is faster on 32-bit systems and on targets such as
// WebAssembly where 64-bit operations are slower.
#define SKD_BITSET_WORD_SIZE 64

// Bits in each limb of a big integer, 64 or 32. 32 is faster on 32-bit systems and on targets such
// as WebAssembly where 64-bit operations are slower.
#define SKD_BIGINT_WORD_SIZE 64

#endif
