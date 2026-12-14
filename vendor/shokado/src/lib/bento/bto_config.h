#ifndef BTO_CONFIG_H
#define BTO_CONFIG_H

// Configuration knobs for Bento.

// Number of tokens the parser reads from the lexer at a time.
#define BTO_PARSE_TOKENS 64

// Maximum number of overloads allowed in one scope, including those brought in with 'using'. More
// overloads than this is an error. This limit is necessary to prevent quadratic behavior as each
// call is matched against every overload.
#define BTO_SEMA_OVERLOAD_LIMIT 255

// Number of steps of a path compared when checking that references given to one call don't
// overlap and that each sampler samples or compares but not both. Steps past this are ignored,
// which can refuse references that don't overlap but never accepts ones that do, and never takes
// two paths cut at the limit as the same sampler.
#define BTO_SEMA_PATH_LIMIT 32

// Maximum number of samplers one function can use, directly and through its calls, when checking
// that each sampler samples or compares but not both. More samplers than this is an error. This
// limit is necessary to bound the work, since structs reused as fields can hold exponentially many
// samplers.
#define BTO_SEMA_SAMPLER_LIMIT 1024

// Longest identifier given in a 'did you mean' hint.
#define BTO_SEMA_TYPO_LIMIT 64

// Maximum number of character comparisons spent on 'did you mean' hints in one run of sema.
// Unknown identifiers past this get no hint. This limit is necessary to prevent quadratic behavior
// as each unknown identifier is compared against every visible identifier.
#define BTO_SEMA_TYPO_BUDGET (1u << 24)

// Number of times one proof about indices, counts, and 'requires' clauses splits a form at the
// bounds of a 'const for' variable. Past this a form is bounded by the ranges of its unknowns
// alone, which can refuse an index that is always in range but never accepts one that isn't.
#define BTO_AFFINE_STEPS (1u << 14)

#endif
