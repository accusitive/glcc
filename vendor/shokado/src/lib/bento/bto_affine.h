#ifndef BTO_AFFINE_H
#define BTO_AFFINE_H

#include "skd_common.h"
#include "skd_const.h"
#include "bto_parse.h"

SKD_EXTERN_C_BEGIN

typedef struct BTOAffineSpan    BTOAffineSpan;
typedef struct BTOAffineSet     BTOAffineSet;
typedef struct BTOAffineSlotRow BTOAffineSlotRow;
typedef struct BTOAffineTerm    BTOAffineTerm;
typedef struct BTOAffine        BTOAffine;
typedef struct BTOAffineUnknown BTOAffineUnknown;
typedef struct BTOAffineSpace   BTOAffineSpace;
typedef struct BTOAffineProof   BTOAffineProof;

#define BTO_AFFINE_TERMS 4
#define BTO_AFFINE_HUGE  0x3fffffffffffffffll
#define BTO_AFFINE_NONE  0xffffffffu

enum BTOAffineSlot {
	BTO_AFFINE_LANES,
	BTO_AFFINE_LENGTH,
	BTO_AFFINE_LAYERS,
	BTO_AFFINE_SAMPLES,
	BTO_AFFINE_UNCOUNTED
};
typedef enum BTOAffineSlot BTOAffineSlot;

enum BTOAffineResult {
	BTO_AFFINE_ALWAYS,
	BTO_AFFINE_SOMETIMES,
	BTO_AFFINE_NEVER
};
typedef enum BTOAffineResult BTOAffineResult;

struct BTOAffineSpan {
	SKDSint64 low;
	SKDSint64 high;
};

struct BTOAffineSet {
	SKDBool                                 inexact;
	SKDArray(BTOAffineSpan, SKD_TYPE_SPANS) spans;
};

struct BTOAffineSlotRow {
	SKDUint32    kinds;
	SKDUint32    brackets;
	SKDLength    arg;
	BTOAffineSet counts;
	SKDString    message;
};

extern const BTOAffineSlotRow BTO_AFFINE_SLOTS[];

struct BTOAffineTerm {
	SKDUint32 unknown;
	SKDSint64 scale;
};

struct BTOAffine {
	SKDUint32                                 bits;
	SKDBool                                   sign;
	SKDSint64                                 low;
	SKDSint64                                 high;
	SKDArray(BTOAffineTerm, BTO_AFFINE_TERMS) terms;
};

struct BTOAffineUnknown {
	SKDString    name;
	BTOAffineSet set;
	BTOAffine    least;
	BTOAffine    most;
	SKDBool      bounded;
};

struct BTOAffineSpace {
	SKDContext*              ctx;
	SKDVec(BTOAffineUnknown) unknowns;
};

struct BTOAffineProof {
	BTOAffineResult result;
	SKDUint32       unknown;
	SKDSint64       witness;
	BTOAffineSet    want;
	BTOAffineSet    have;
};

SKDSint64 bto_affine_value(const SKDType* type, SKDUint64 value);
SKDSint64 bto_affine_mul_sat(SKDSint64 a, SKDSint64 b);
BTOAffineSet bto_affine_set(SKDSint64 low, SKDSint64 high);
BTOAffineSet bto_affine_type_set(const SKDType* type);
SKDSint64 bto_affine_least(const BTOAffineSet* set);
SKDSint64 bto_affine_most(const BTOAffineSet* set);
void bto_affine_add_span(BTOAffineSet* set, SKDSint64 low, SKDSint64 high);
BTOAffineSet bto_affine_intersect(const BTOAffineSet* a, const BTOAffineSet* b);
BTOAffineSet bto_affine_union(const BTOAffineSet* a, const BTOAffineSet* b);
SKDBool bto_affine_within(const BTOAffineSet* inner, const BTOAffineSet* outer);
void bto_affine_print(SKDStream* stream, const BTOAffineSet* set, SKDSint64 top);
BTOAffineSet bto_affine_relation(SKDOperator op, SKDBool negate);
BTOAffineSlot bto_affine_bracket_slot(BTOBracket bracket);
BTOAffineSet bto_affine_values(const SKDType* param);
BTOAffineSet bto_affine_range(SKDContext* ctx, const SKDType* owner, SKDUint32 index);
void bto_affine_ranges_of(SKDContext* ctx, const SKDType* owner, BTOAffineSet* sets);

BTOAffine bto_affine_exact(SKDSint64 value);
BTOAffine bto_affine_interval(SKDSint64 low, SKDSint64 high);
BTOAffine bto_affine_unknown(SKDUint32 unknown);
SKDBool bto_affine_is_exact(const BTOAffine* form);
BTOAffine bto_affine_add(const BTOAffineSpace* space, const BTOAffine* a, const BTOAffine* b);
BTOAffine bto_affine_scale(const BTOAffine* form, SKDSint64 scale);
BTOAffine bto_affine_sub(const BTOAffineSpace* space, const BTOAffine* a, const BTOAffine* b);
BTOAffineSpan bto_affine_hull(const BTOAffineSpace* space, const BTOAffine* form);
BTOAffine bto_affine_fit(const BTOAffine* form, const SKDType* type);
BTOAffine bto_affine_normalize(const BTOAffineSpace* space, const BTOAffine* form);
// Make the form of 'a op b'. Sums and scales by a constant are exact and other arithmetic is
// widened to an interval. A comparison or logical operator is 0 or 1 when decided and the interval
// [0, 1] otherwise.
BTOAffine bto_affine_apply(const BTOAffineSpace* space, SKDOperator op, const BTOAffine* a,
                           const BTOAffine* b);
BTOAffine bto_affine_type_interval(const SKDType* type);

void bto_affine_space_init(BTOAffineSpace* space, SKDContext* ctx);
void bto_affine_space_fini(BTOAffineSpace* space);
SKDUint32 bto_affine_push(BTOAffineSpace* space, SKDString name, const BTOAffineSet* set);
void bto_affine_bound(BTOAffineSpace* space, SKDUint32 unknown, const BTOAffine* least,
                      const BTOAffine* most);
void bto_affine_prove(const BTOAffineSpace* space, const BTOAffine* form,
                      const BTOAffineSet* allowed, BTOAffineProof* proof);
BTOAffineSet bto_affine_solve(const BTOAffine* form, const BTOAffineSet* allowed);
void bto_affine_explain(SKDStream* stream, const BTOAffineSpace* space,
                        const BTOAffineProof* proof);

SKD_EXTERN_C_END

#endif
