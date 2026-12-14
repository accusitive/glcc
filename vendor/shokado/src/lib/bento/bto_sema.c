#include "bto_sema.h"
#include "bto_config.h"
#include "skd_context.h"
#include "skd_fmt.h"
#include "skd_system.h"
#include "skd_arena.h"
#include "skd_table.h"
#include "skd_stream.h"
#include "skd_type.h"
#include "bto_affine.h"
#include "skd_math.h"
#include "skd_const.h"
#include "bto_parse.h"
#include "skd_ir.h"
#include "skd_ir_eval.h"
#include "bto_eval.h"

typedef struct BTOSema          BTOSema;
typedef struct BTOSemaSymbol    BTOSemaSymbol;
typedef struct BTOSemaEdge      BTOSemaEdge;
typedef struct BTOSemaImmediate BTOSemaImmediate;
typedef struct BTOSemaWalk      BTOSemaWalk;
typedef struct BTOSemaLookup    BTOSemaLookup;
typedef struct BTOSemaMember    BTOSemaMember;
typedef struct BTOSemaSignature BTOSemaSignature;
typedef struct BTOSemaAttr      BTOSemaAttr;
typedef struct BTOSemaScope     BTOSemaScope;
typedef struct BTOSemaRef       BTOSemaRef;
typedef struct BTOSemaItems     BTOSemaItems;
typedef struct BTOSemaWant      BTOSemaWant;
typedef struct BTOSemaStep      BTOSemaStep;
typedef struct BTOSemaPath      BTOSemaPath;
typedef struct BTOSemaTypo      BTOSemaTypo;
typedef struct BTOSemaPending   BTOSemaPending;
typedef struct BTOSemaBuffer    BTOSemaBuffer;
typedef struct BTOSemaSpan      BTOSemaSpan;
typedef struct BTOSemaTrace     BTOSemaTrace;
typedef struct BTOSemaPlace     BTOSemaPlace;
typedef struct BTOSemaCall      BTOSemaCall;
typedef struct BTOSemaSampler   BTOSemaSampler;
typedef struct BTOSemaSamplers  BTOSemaSamplers;

#define bto_sema_release(sema, scratch) skd_release_scratch((sema)->ctx, (scratch))
#define BTO_SEMA_TEMP(sema, scratch, T, count) \
	SKD_ALLOC_ARRAY((sema)->ctx, &(scratch)->allocator, T, (count), true)

enum BTOSemaKind {
	BTO_SEMA_TYPE, BTO_SEMA_FUNCTION, BTO_SEMA_VALUE, BTO_SEMA_CONST, BTO_SEMA_FEATURE
};
typedef enum BTOSemaKind BTOSemaKind;

// Constancy of an expression as bits. The bits are stored on a node with DERIVED once it is checked
// and derived again from the children before then.
enum BTOSemaConst {
	BTO_SEMA_CONST_SYNTAX = 1, BTO_SEMA_CONST_NOW = 2, BTO_SEMA_CONST_COMPILE_TIME = 4,
	BTO_SEMA_INSTANCED = 8, BTO_SEMA_DERIVED = 16
};
typedef enum BTOSemaConst BTOSemaConst;

enum BTOSemaState {
	BTO_SEMA_UNRESOLVED, BTO_SEMA_RESOLVING, BTO_SEMA_RESOLVED
};
typedef enum BTOSemaState BTOSemaState;

enum BTOSemaType {
	BTO_SEMA_TYPE_NONE, BTO_SEMA_TYPE_U32, BTO_SEMA_TYPE_B32, BTO_SEMA_TYPE_STAGE,
	BTO_SEMA_TYPE_INTERPOLATE, BTO_SEMA_TYPE_SAMPLING, BTO_SEMA_TYPE_MATH, BTO_SEMA_TYPE_SIZE,
	BTO_SEMA_TYPE_OPCODE, BTO_SEMA_TYPE_INTRINSIC, BTO_SEMA_TYPE_INDEX, BTO_SEMA_TYPE_OPERAND,
	BTO_SEMA_TYPE_LAYOUT, BTO_SEMA_TYPE_DEPTH, BTO_SEMA_TYPE_CHANNELS, BTO_SEMA_TYPE_ENCODING,
	BTO_SEMA_TYPE_COUNT
};
typedef enum BTOSemaType BTOSemaType;

#define BTO_SEMA_SELECTOR (1u << 4)
#define BTO_SEMA_OVERLOAD (1u << 5)

static const struct {
	SKDString text;
	SKDString literal;
	SKDUint32 least;
} BTO_SEMA_SCALARS[] = {
#define SKD(name, text, literal, least) \
	{ SKD_STRING_INIT(text), SKD_STRING_INIT(literal), least },
#include "tab/scalar_kind.inl"
};

struct BTOSemaSymbol {
	BTOSemaKind    kind;
	BTOSemaState   state;
	SKDString      name;
	BTOASTNode*    node;
	const SKDType* type;
};

struct BTOSemaScope {
	SKDVec(BTOSemaSymbol) symbols; // backed by a scratch arena of the context
	SKDTable              names;   // backed by a scratch arena of the context
};

struct BTOSemaRef {
	SKDLength scope;
	SKDLength index;
};

struct BTOSemaWant {
	SKDLength             count;
	const SKDType* const* types;
	SKDBool               at_least;
};

// Items of a comma list.
struct BTOSemaItems {
	SKDArena*       scratch;
	BTOASTPart*     parts; // backed by BTOSemaItems::scratch
	const SKDType** types; // backed by BTOSemaItems::scratch
	SKDLength       count;
};

struct BTOSemaLookup {
	const BTOSema* sema;
	SKDString      name;
	SKDLength      index;
};

struct BTOSemaStep {
	SKDUint64 value;
	SKDBool   dynamic;
};

struct BTOSemaPath {
	const BTOASTNode*                          base;
	SKDArray(BTOSemaStep, BTO_SEMA_PATH_LIMIT) steps;
};

struct BTOSemaPending {
	BTOASTNode*    node;
	SKDString      name;
	const SKDType* fn;
	SKDLength      first;
	SKDLength      count;
};

struct BTOSemaBuffer {
	SKDUint8        bytes[512];
	SKDMemoryStream memory;
};

struct BTOSemaTrace {
	const BTOASTNode* base;
	SKDLength         first;
	SKDLength         length;
};

struct BTOSemaPlace {
	const SKDType*    space;
	const BTOASTNode* input;
	SKDBool           assignable;
	SKDBool           texel;
	SKDBool           heap;
};

struct BTOSemaSpan {
	SKDUint64   first;
	SKDUint64   last;
	BTOASTNode* item;
};

struct BTOSemaCall {
	BTOASTNode*       node;
	const BTOASTPart* args;
	const SKDType**   types;
	SKDLength         count;
	SKDArgs           generic_args;
	BTOSemaWant       want;
	const SKDType*    receiver[2];
	SKDString         name;
};

struct BTOSemaTypo {
	SKDString name;
	SKDString best;
	SKDLength distance;
};

struct BTOSemaSignature {
	SKDString      name;
	const SKDType* type;
};

struct BTOSemaMember {
	const void* owner; // declaration during checking and resolved type afterward
	SKDString   name;
};

struct BTOSemaAttr {
	SKDUint8   subjects;
	SKDIRStage stage;
	SKDUint8   minimum;
	SKDUint8   maximum;
	SKDUint8   first;
	SKDUint8   rest;
};

// A use in the body of 'caller' of a function, or of an operation with a scope and stages of its
// own when 'callee' is null.
struct BTOSemaEdge {
	const BTOASTNode* caller;
	const BTOASTNode* callee;
	const BTOASTNode* site;
	SKDUint8          region;
	SKDUint8          scope;
	SKDUint8          stages;
};

struct BTOSemaImmediate {
	SKDIRImmediate    member;
	const BTOASTNode* field;
};

struct BTOSemaSampler {
	BTOSemaTrace      trace;
	const BTOASTNode* sites[2];
	SKDUint8          kinds;
};

struct BTOSemaSamplers {
	BTOSema*                            sema;
	SKDVec(BTOSemaSampler)              samplers;
	SKDMap(const BTOASTNode*, SKDRange) summaries;
	SKDTable                            paths;
	const BTOSemaPath*                  path;
	SKDLength                           start;
	SKDBool                             full;
};

struct BTOSemaWalk {
	SKDLength    first;
	SKDLength    cursor;
	BTOSemaState state;
};

typedef struct BTOSemaBody BTOSemaBody;

enum BTOSemaFlag {
	BTO_SEMA_UNSIZED         = 1u << 0,
	BTO_SEMA_PLACE           = 1u << 1,
	BTO_SEMA_PRIMITIVE       = 1u << 3,
	BTO_SEMA_SAMPLE          = 1u << 4,
	BTO_SEMA_BODIED          = 1u << 5,
	BTO_SEMA_BINDING         = 1u << 6,
	BTO_SEMA_SIGNATURE       = 1u << 7,
	BTO_SEMA_DIVERGENT_EXIT  = 1u << 8,
	BTO_SEMA_DIVERGENT_BREAK = 1u << 9
};

struct BTOSemaBody {
	const SKDType*    result;
	const BTOASTNode* function;
	const BTOASTNode* owner;
	SKDLength         loops;
	SKDLength         parameters;
	SKDLength         breaks;
	SKDLength         leaves;
	SKDUint8          scope;
	SKDUint8          fast;
	SKDUint32         flags;
};

typedef struct BTOSemaSaved       BTOSemaSaved;
typedef SKDSet(const BTOASTNode*) BTOSemaNodes;

struct BTOSemaSaved {
	BTOSemaBody              body;
	SKDVec(BTOSemaScope)     scopes;
	SKDVec(BTOAffineUnknown) unknowns;
};

typedef struct BTOSemaVar  BTOSemaVar;
typedef struct BTOSemaLink BTOSemaLink;

struct BTOSemaVar {
	SKDType        type;
	const SKDType* fallback;
	SKDUint32      kinds;
	SKDUint32      id;
	SKDUint32      parent;
	SKDUint32      nodes[2];
};

struct BTOSemaLink {
	BTOASTNode* node;
	SKDUint32   next;
};

#define BTO_SEMA_NO_LINK 0xffffffffu

struct BTOSema {
	SKDContext*                             ctx;
	BTOAST*                                 ast;
	SKDIRModules                            imports;
	const SKDAllocator*                     allocator;   // The backing allocator for this sema, from the AST arena
	SKDArena*                               arena;       // the builtin type names, on the stack of the execute
	SKDVec(BTOSemaScope)                    scopes;
	BTOSemaBody                             body;
	SKDBool                                 failed;
	SKDUint32                               depth;       // levels nested, at most SKD_DEPTH
	SKDVec(BTOSemaEdge)                     edges;
	SKDMap(const BTOASTNode*, BTOSemaWalk)  walks;
	SKDMap(const BTOASTNode*, SKDUint8)     bodies;
	SKDMap(const BTOASTNode*, SKDUint8)     interfaces;  // bit per stage and direction a struct of bindings is checked for
	SKDMap(const BTOASTNode*, BTOSemaTrace) traces;
	SKDVec(BTOSemaStep)                     steps;
	BTOEval                                 eval;
	SKDVec(SKDUint32)                       order;
	SKDVec(BTOSemaVar*)                     vars;
	SKDVec(BTOSemaLink)                     links;
	SKDVec(BTOSemaImmediate)                immediates;
	SKDLength                               n_vars;
	SKDMap(const BTOASTNode*, BTOAffine)    forms;
	BTOAffineSpace                          affine;
	SKDVec(BTOSemaPending)                  pending;
	SKDTable                                pends;
	SKDVec(SKDArg)                          pended;
	BTOSemaOptions                          options;
	SKDBool                                 portable;
	SKDLength                               typo_cost;
	SKDSet(BTOSemaSignature)                signatures;
	SKDMap(BTOSemaMember, SKDLength)        members;
	SKDVec(const SKDType*)                  builtins;
	SKDMap(SKDString, SKDUint32)            modules;     // host modules by name, the last of each, backed by a scratch arena of the context
	SKDMap(SKDString, SKDRange)             imported;    // the range of symbols in scope 0 of each import by name, backed by a scratch arena of the context
	SKDTable                                unqualified; // imported symbols in scope 0, backed by a scratch arena of the context
	SKDSet(SKDString)                       used;        // modules brought in whole by 'using module', backed by a scratch arena of the context
	SKDTypeCloner                           cloner;
	SKDBool                                 importing;
	const SKDType*                          types[BTO_SEMA_TYPE_COUNT];
};

static const BTOSemaWant BTO_SEMA_ANY_RESULTS = { 0, SKD_NULLPTR, true };

static const SKDType* bto_sema_resolve(BTOSema* sema, BTOSemaRef ref);
static SKDBool bto_sema_takes(BTOSema* sema, const BTOASTNode* node, const SKDType* want);
static const SKDType* bto_sema_function_value(BTOSema* sema, BTOASTNode* node, BTOASTNode* instance,
                                              const SKDType* want);

static void bto_sema_check_signature(BTOSema* sema, SKDLength index);
static const SKDType* bto_sema_slot(const SKDType* want, SKDLength slot);
static SKDLength bto_sema_contexts(BTOSema* sema, BTOASTNode* with, SKDIRStage stage,
                                   SKDBool constant, const SKDType** types);
static const SKDType* bto_sema_check_items(BTOSema* sema, BTOASTNode* list, SKDLength first,
                                           const SKDType* want, SKDBool constant,
                                           BTOSemaItems* items);
static const SKDType* bto_sema_type(BTOSema* sema, BTOASTNode* node);
static const SKDType* bto_sema_applied(BTOSema* sema, BTOASTNode* node, const SKDType* type);
static const SKDType* bto_sema_generic_params(BTOSema* sema, const BTOASTNode* node,
                                              const SKDType* result, SKDArena* scratch,
                                              SKDArgs* generics);
static const SKDType* bto_sema_constant(BTOSema* sema, BTOASTNode* node, const SKDType* want);
static const SKDType* bto_sema_const(BTOSema* sema, BTOASTNode* node);
static const SKDType* bto_sema_expression(BTOSema* sema, BTOASTNode* node, const SKDType* want);
static const SKDType* bto_sema_call(BTOSema* sema, BTOASTNode* call, BTOSemaWant want);
static const SKDType* bto_sema_receiver(BTOSema* sema, BTOASTNode* base, const SKDType** receiver);
static const SKDType* bto_sema_types(BTOSema* sema, BTOASTNode* list, SKDBool generic,
                                     const SKDType** types);
static const SKDType* bto_sema_fill(BTOSema* sema, BTOASTNode* list, const SKDType* aggregate,
                                    SKDLength* n_slots);
static const SKDType* bto_sema_report_method(BTOSema* sema, const BTOASTNode* callee,
                                             const SKDType* type);
static const SKDType* bto_sema_fold(BTOSema* sema, BTOASTNode* node);
static const SKDType* bto_sema_fold_pack(BTOSema* sema, BTOASTNode* node);
static const SKDType* bto_sema_pack(BTOSema* sema, BTOASTNode* node, const SKDType* want);
static const SKDType* bto_sema_check_defined(BTOSema* sema, const BTOASTNode* node, BTOTokenKind op,
                                             const SKDType* type, BTOASTNode* operand);
static const SKDType* bto_sema_enumerator(BTOSema* sema, BTOASTNode* node,
                                          const SKDType* enumeration);
static SKDBool bto_sema_find_name(BTOSema* sema, const SKDType* type, SKDString name,
                                  SKDLength* idx);
static const SKDType* bto_sema_domain_value(BTOSema* sema, BTOASTNode* literal,
                                            const SKDType* domain);
static const SKDType* bto_sema_instance_type(BTOSema* sema, BTOASTNode* node);
static void bto_sema_statement(BTOSema* sema, BTOASTNode* node);
static void bto_sema_statements(BTOSema* sema, BTOASTNodes nodes);
static const SKDType* bto_sema_evaluate(BTOSema* sema, BTOASTNode* call, BTOASTNode* fn);
static void bto_sema_save(BTOSema* sema, BTOSemaSaved* saved);
static void bto_sema_trace_path(const BTOSema* sema, const BTOASTNode* node, BTOSemaPath* path);
static const SKDType* bto_sema_range(BTOSema* sema, BTOASTNode* node, const SKDType* elem);
static void bto_sema_unify_operands(BTOSema* sema, BTOASTNode* left, BTOASTNode* right,
                                    const SKDType** lhs, const SKDType** rhs);
static const SKDConst* bto_sema_folded(BTOSema* sema, BTOASTNode* node);
static const SKDType* bto_sema_check_part(BTOSema* sema, const BTOASTPart* part,
                                          const SKDType* want);

static const SKDType* bto_sema_constant_expression(BTOSema* sema, BTOASTNode* node,
                                                   const SKDType* want);

static BTOSemaCall bto_sema_call_make(BTOASTNode* node, SKDArgs generic_args, SKDString name) {
	const BTOSemaCall call = {
		node, SKD_NULLPTR, SKD_NULLPTR, 0, generic_args, { 0, SKD_NULLPTR, false },
		{ SKD_NULLPTR, SKD_NULLPTR }, name
	};
	return call;
}

static SKDBool bto_sema_is_method(const BTOSemaCall* c) {
	return c->node->kind == BTO_AST_CALL && bto_ast_child(c->node, 0)->kind == BTO_AST_FIELD_EXPR;
}

static SKDBool bto_sema_ok(const SKDType* type) {
	return type->kind != SKD_TYPE_KIND_POISON;
}

// Test if no part of 'type' is poison. A rule about a whole type is only checked on an intact one.
static SKDBool bto_sema_intact(const SKDType* type) {
	return (skd_type_kind_mask(type) >> SKD_TYPE_KIND_POISON & 1u) == 0;
}

static SKDBool bto_sema_has(const BTOSema* sema, SKDUint32 flag) {
	return (sema->body.flags & flag) != 0;
}

static void bto_sema_mark(BTOSema* sema, SKDUint32 flag, SKDBool on) {
	sema->body.flags = on ? sema->body.flags | flag : sema->body.flags & ~flag;
}

static SKDBool bto_sema_is_const_fn(const SKDType* callee) {
	return callee->kind == SKD_TYPE_KIND_SIG && skd_type_is_const_fn(callee);
}

static SKDIREval bto_sema_eval(const BTOSema* sema) {
	SKDIREval eval = { SKD_NULLPTR, SKD_NULLPTR, sema->body.fast, 0 };
	if (sema->portable) {
		eval.flags = SKD_IR_EVAL_PORTABLE;
	}
	return eval;
}

static SKDIROpcode bto_sema_folding_opcode(const BTOASTNode* call) {
	const BTOASTNode* const fn = bto_ast_expr(call)->target;
	const SKDUint32 opcode = fn ? bto_ast_opcode(fn) : 0;
	return skd_ir_evaluates(opcode) ? (SKDIROpcode)opcode : SKD_IR_NOP;
}

// Return poison when either result is poison, or the second when both are good.
static const SKDType* bto_sema_join(const SKDType* a, const SKDType* b) {
	return bto_sema_ok(a) ? b : a;
}

// Run 'check' only when 'result' passed. The result is read twice.
#define bto_sema_then(result, check) (bto_sema_ok(result) ? (check) : (result))
#define bto_sema_propagate(result) \
	do { if (!bto_sema_ok(result)) { return (result); } } while (0)

static const SKDAllocator* bto_sema_tree(BTOSema* sema) {
	return &sema->ast->arena.allocator;
}

static const SKDType* bto_sema_failure(BTOSema* sema) {
	sema->failed = true;
	return &SKD_TYPE_POISON;
}

static const SKDType* bto_sema_annotate(BTOSema* sema, const BTOASTNode* node, const SKDType* type)
{
	BTOASTNode* const annotated = (BTOASTNode*)node;
	if (annotated->resolved != &SKD_TYPE_POISON) {
		annotated->resolved = bto_sema_ok(type) ? type : bto_sema_failure(sema);
	}
	return annotated->resolved;
}

#define bto_sema_report(sema, loc, ...) \
	skd_report((sema)->ctx, bto_ast_diagnostic((sema)->ast, SKD_STATUS_SEMA, (loc)), __VA_ARGS__)
#define bto_sema_error_at(sema, loc, ...) \
	(bto_sema_report((sema), (loc), __VA_ARGS__), bto_sema_failure(sema))
#define bto_sema_error(sema, node, ...) \
	(bto_sema_report((sema), (node)->location[0], __VA_ARGS__), \
	 bto_sema_annotate((sema), (node), &SKD_TYPE_POISON))
#define bto_sema_complain(complain, report) ((complain) ? (report) : &SKD_TYPE_POISON)
#define bto_sema_attach(sema, loc, kind, ...) \
	skd_report((sema)->ctx, bto_ast_attach((sema)->ast, SKD_STATUS_SEMA, (loc), (kind)), \
		__VA_ARGS__)
#define bto_sema_help(sema, loc, ...) \
	bto_sema_attach((sema), (loc), SKD_DIAGNOSTIC_HELP, __VA_ARGS__)
#define bto_sema_note(sema, loc, ...) \
	bto_sema_attach((sema), (loc), SKD_DIAGNOSTIC_NOTE, __VA_ARGS__)
#define bto_sema_warn(sema, loc, ...) \
	bto_sema_attach((sema), (loc), SKD_DIAGNOSTIC_WARNING, __VA_ARGS__)
#define bto_sema_error_note(sema, node, note, ...) \
	(bto_sema_report((sema), (node)->location[0], __VA_ARGS__), \
	 bto_sema_note((sema), (node)->location[0], note), \
	 bto_sema_annotate((sema), (node), &SKD_TYPE_POISON))
#define bto_sema_error_help(sema, node, help, ...) \
	(bto_sema_report((sema), (node)->location[0], __VA_ARGS__), \
	 bto_sema_help((sema), (node)->location[0], help), \
	 bto_sema_annotate((sema), (node), &SKD_TYPE_POISON))
#define bto_sema_error_typo(sema, loc, typo, format, ...) \
	(skd_string_length((typo).best) != 0 \
		? bto_sema_error_at((sema), (loc), format "; did you mean '{}'?", __VA_ARGS__, (typo).best) \
		: bto_sema_error_at((sema), (loc), format, __VA_ARGS__))

// Report 'have' of 'noun' where 'want' is expected, as in "'f' requires 2 arguments, not 1". The
// subject is 'type' when given and 'name' otherwise. 'noun' is passed in the singular and made
// plural unless 'want' is 1.
SKD_NOINLINE static const SKDType* bto_sema_report_amount(BTOSema* sema, const BTOASTNode* node,
                                                          const SKDType* type, SKDString name,
                                                          SKDString verb, SKDUint64 want,
                                                          SKDString noun, SKDUint64 have)
{
	const SKDString plural = want == 1 ? SKD_STRING("") : SKD_STRING("s");
	return type
		? bto_sema_error(sema, node, "'{}' {} {} {}{}, not {}", type, verb, want, noun, plural, have)
		: bto_sema_error(sema, node, "'{}' {} {} {}{}, not {}", name, verb, want, noun, plural, have);
}

SKD_NOINLINE static void bto_sema_report_nesting(BTOSema* sema, const BTOASTNode* node) {
	bto_sema_error(sema, node, "this is nested more than {} levels deep", (SKDUint32)SKD_DEPTH);
}

// Nest one level deeper, or report and poison 'node' past SKD_DEPTH.
//
// Every recursion in sema is nested through here except walks of one subtree that call nothing
// recursive but themselves.
static SKDBool bto_sema_nest(BTOSema* sema, const BTOASTNode* node) {
	if (sema->depth == SKD_DEPTH) {
		bto_sema_report_nesting(sema, node);
		return false;
	}
	sema->depth++;
	return true;
}

static const SKDType* bto_sema_unnest(BTOSema* sema, const SKDType* type) {
	sema->depth--;
	return type;
}

#define bto_sema_nested(sema, node, expr) \
	(bto_sema_nest((sema), (node)) ? bto_sema_unnest((sema), (expr)) : &SKD_TYPE_POISON)

static const SKDType* bto_sema_report_mismatch(BTOSema* sema, const BTOASTNode* node,
                                               const SKDType* want, const SKDType* have)
{
	const SKDLocation at = node->location[0];
	const SKDBool moves = want->kind == SKD_TYPE_KIND_REF
	                   && have->kind == SKD_TYPE_KIND_REF
	                   && skd_type_nonref(want) == skd_type_nonref(have)
	                   && skd_type_space_of(want)->kind == SKD_TYPE_KIND_SPACE
	                   && skd_type_space_of(have)->kind == SKD_TYPE_KIND_SPACE;
	const SKDBool refers = want->kind == SKD_TYPE_KIND_REF && skd_type_nonref(want) == have;
	const SKDBool reads = have->kind == SKD_TYPE_KIND_REF && skd_type_nonref(have) == want;
	const SKDType* const error =
		bto_sema_error(sema, node, "expected '{}' but found '{}'", want, have);
	if (moves) {
		const SKDType* const from = skd_type_space_of(have);
		const SKDType* const to = skd_type_space_of(want);
		bto_sema_note(sema, at, "a reference to {} memory cannot be used as one to {} memory",
			from, to);
	}
	if (moves && skd_type_in(want, SKD_SPACE_THREAD)) {
		bto_sema_help(sema, at, "copy the value into a 'let' and refer to that");
	} else if (refers) {
		bto_sema_help(sema, at, "add '&' to form a reference");
	} else if (reads) {
		bto_sema_help(sema, at, "add '*' to dereference");
	}
	return error;
}

static SKDBool bto_sema_types_ok(const SKDType* const* parts, SKDLength count) {
	for (SKDLength i = 0; i < count; i++) {
		if (!bto_sema_ok(parts[i])) {
			return false;
		}
	}
	return true;
}

static SKDBool bto_sema_args_ok(SKDArgs args) {
	for skd_slice_each(const SKDArg, arg, args) {
		if (!bto_sema_ok(arg->type)) {
			return false;
		}
	}
	return true;
}

static const SKDType* bto_sema_intern_tuple(BTOSema* sema, const SKDType* const* elems,
                                            SKDLength count)
{
	const SKDType* type = &SKD_TYPE_POISON;
	if (bto_sema_types_ok(elems, count)) {
		skd_type_intern_tuple(&sema->ast->types, sema->ctx, elems, count, &type);
	}
	return type;
}

static const SKDType* bto_sema_intern_signature(BTOSema* sema, const SKDSigSpec* spec) {
	const SKDType* type = &SKD_TYPE_POISON;
	if (bto_sema_ok(spec->result)
	 && bto_sema_types_ok(skd_slice_data(spec->params), skd_slice_length(spec->params))
	 && bto_sema_args_ok(spec->generics))
	{
		skd_type_make_sig(&sema->ast->types, sema->ctx, spec, &type);
	}
	return type;
}

static const SKDType* bto_sema_intern_param(BTOSema* sema, SKDString name, SKDUint32 index,
                                            SKDBound bound, const SKDType* held, SKDRanges values)
{
	const SKDType* type = &SKD_TYPE_POISON;
	if (!held || bto_sema_ok(held)) {
		skd_type_intern_param(&sema->ast->types, sema->ctx, name, index, bound, held, values, &type);
	}
	return type;
}

static const SKDType* bto_sema_reference_type(BTOSema* sema, const SKDType* target,
                                              const SKDType* space)
{
	const SKDType* type = bto_sema_join(target, space);
	bto_sema_propagate(type);
	skd_type_intern_ref_in(&sema->ast->types, sema->ctx, target, space, &type);
	return type;
}

SKD_NOINLINE static const SKDType* bto_sema_repeat(BTOSema* sema, SKDTypeKind kind,
                                                   const SKDType* elem, SKDArg count)
{
	const SKDType* type = bto_sema_join(elem, count.type);
	bto_sema_propagate(type);
	skd_type_intern_counted(&sema->ast->types, sema->ctx, kind, elem, count, &type);
	return type;
}

static const SKDType* bto_sema_counted(BTOSema* sema, SKDTypeKind kind, const SKDType* elem,
                                       SKDUint64 count)
{
	return bto_sema_repeat(sema, kind, elem, skd_arg_value(&SKD_TYPE_U32, &count, 1));
}

static SKDArg bto_sema_arg(BTOSema* sema, const SKDType* type, SKDUint64 bits) {
	SKDUint64* const value = SKD_ALLOC_ARRAY(sema->ctx, bto_sema_tree(sema), SKDUint64, 1, false);
	*value = bits;
	return skd_arg_value(type, value, 1);
}

static SKDArg bto_sema_count(BTOSema* sema, SKDUint64 count) {
	return bto_sema_arg(sema, &SKD_TYPE_U32, count);
}

static const SKDString BTO_SEMA_LAYOUTS[] = {
#define SKD(name, text, ...) SKD_STRING_INIT(text),
#include "tab/layout.inl"
};

static const SKDString BTO_SEMA_KIND_NAMES[] = {
	SKD_STRING_INIT("type"), SKD_STRING_INIT("function"), SKD_STRING_INIT("variable"),
	SKD_STRING_INIT("constant"), SKD_STRING_INIT("feature")
};

static SKDString bto_sema_generic_kind_name(const SKDType* param) {
	if (skd_type_is_count_param(param)) {
		return SKD_STRING("count");
	} else if (skd_type_is_const_param(param)) {
		return SKD_STRING("value");
	}
	return skd_type_is_space(param) ? SKD_STRING("memory space") : SKD_STRING("type");
}

static SKDString bto_sema_kind_name(const BTOSemaSymbol* symbol) {
	return symbol->node->kind == BTO_AST_GENERIC
		? bto_sema_generic_kind_name(symbol->node->resolved)
		: BTO_SEMA_KIND_NAMES[symbol->kind];
}

static SKDBool bto_sema_scalar_like(const SKDType* type, SKDUint32 kinds) {
	const SKDUint32 have = skd_type_kinds(type);
	return (type->kind == SKD_TYPE_KIND_SCALAR || type->kind == SKD_TYPE_KIND_PARAM) && have != 0
	    && (have & ~kinds) == 0;
}

static SKDLength bto_sema_result_count(const SKDType* result) {
	return result->kind == SKD_TYPE_KIND_TUPLE ? skd_type_length(result) : 1;
}

static const SKDType* bto_sema_elem(const SKDType* result, SKDLength idx) {
	return result->kind == SKD_TYPE_KIND_TUPLE ? skd_type_member(result, idx) : result;
}

static SKDBool bto_sema_fits(const BTOASTNode* literal, const SKDType* type, SKDBool negative) {
	SKDUint64 value = 0;
	const SKDUint32 kinds = skd_type_kinds(type);
	if (literal->op == BTO_TOKEN_TRUE || literal->op == BTO_TOKEN_FALSE) {
		return bto_sema_scalar_like(type, SKD_KINDS_BOOL);
	} else if (type->kind == SKD_TYPE_KIND_DOMAIN) {
		return bto_sema_fits(literal, skd_type_underlying(type), negative);
	} else if (literal->kind == BTO_AST_UNARY) {
		return bto_sema_fits(bto_ast_child(literal, 0), type, true);
	} else if (type->kind == SKD_TYPE_KIND_PARAM) {
		for (SKDUint32 kind = SKD_SCALAR_KIND_BOOL; kind <= SKD_SCALAR_KIND_FLOAT; kind++) {
			const SKDType* const least =
				skd_type_scalar((SKDScalarKind)kind, BTO_SEMA_SCALARS[kind].least);
			if ((kinds >> kind & 1u) != 0 && !bto_sema_fits(literal, least, negative)) {
				return false;
			}
		}
		return kinds != 0;
	} else if (literal->op == BTO_TOKEN_LIT_FLOAT) {
		return type->kind == SKD_TYPE_KIND_SCALAR && skd_type_is_float(type);
	} else if (type->kind != SKD_TYPE_KIND_SCALAR || !bto_ast_literal(literal)->fits) {
		return false;
	}
	value = bto_ast_literal(literal)->integer;
	const SKDScalarType scalar = skd_type_as_scalar(type)->scalar;
	const SKDUint32 bits = scalar.bits;
	switch (scalar.kind) {
	case SKD_SCALAR_KIND_SINT:  return value <= (1ull << (bits - 1)) - !negative;
	case SKD_SCALAR_KIND_UINT:
		return (!negative || value == 0) && (bits == 64 || value <= (1ull << bits) - 1);
	case SKD_SCALAR_KIND_FLOAT: return true;
	default:                    return false;
	}
}

SKD_NOINLINE static const SKDType* bto_sema_report_literal(BTOSema* sema, BTOASTNode* literal,
                                                           const SKDType* type)
{
	const SKDBool negated = literal->kind == BTO_AST_UNARY;
	const BTOASTNode* const number = negated ? bto_ast_child(literal, 0) : literal;
	const SKDString sign = negated ? SKD_STRING("-") : SKD_STRING("");
	const SKDString text = bto_ast_text(number);
	if (number->op != BTO_TOKEN_LIT_INT) {
		const SKDString found = number->op == BTO_TOKEN_LIT_FLOAT
			? BTO_SEMA_SCALARS[SKD_SCALAR_KIND_FLOAT].literal
			: BTO_SEMA_SCALARS[SKD_SCALAR_KIND_BOOL].literal;
		return bto_sema_error(sema, literal, "expected '{}' but found a {}", type, found);
	} else if (!bto_ast_literal(number)->fits) {
		return bto_sema_error(sema, literal, "integer '{}{}' is too large", sign, text);
	} else if (!bto_sema_scalar_like(type, SKD_KINDS_NUMBER)) {
		return bto_sema_error(sema, literal, "expected '{}' but found an integer literal", type);
	}
	return bto_sema_error(sema, literal, "{}{} does not fit in '{}'", sign, text, type);
}

static const SKDType* bto_sema_literal(BTOSema* sema, BTOASTNode* literal, const SKDType* type) {
	const SKDBool negated = literal->kind == BTO_AST_UNARY;
	BTOASTNode* const number = negated ? bto_ast_child(literal, 0) : literal;
	if (number->op != BTO_TOKEN_TRUE && number->op != BTO_TOKEN_FALSE
	 && type->kind == SKD_TYPE_KIND_DOMAIN)
	{
		return bto_sema_domain_value(sema, literal, type);
	} else if (bto_sema_fits(number, type, negated)) {
		bto_sema_annotate(sema, number, type);
		return bto_sema_annotate(sema, literal, type);
	}
	return bto_sema_report_literal(sema, literal, type);
}

static SKDScalarKind bto_sema_var_kind(SKDUint32 kinds) {
	if (kinds == SKD_KINDS_FLOAT) {
		return SKD_SCALAR_KIND_FLOAT;
	}
	return kinds == SKD_KINDS_BOOL ? SKD_SCALAR_KIND_BOOL : SKD_SCALAR_KIND_SINT;
}

static BTOSemaVar* bto_sema_find_var(const BTOSema* sema, const SKDType* type) {
	BTOSemaVar* var = type && type->kind == SKD_TYPE_KIND_INFER ? (BTOSemaVar*)type : SKD_NULLPTR;
	while (var && var->parent != var->id) {
		var->parent = sema->vars[var->parent]->parent;
		var = sema->vars[var->parent];
	}
	return var;
}

static BTOSemaVar* bto_sema_var(const BTOSema* sema, const SKDType* type) {
	BTOSemaVar* const var = bto_sema_find_var(sema, type);
	return var && var->kinds != 0 ? var : SKD_NULLPTR;
}

static const SKDType* bto_sema_substitute(const BTOSema* sema, const SKDType* type) {
	const BTOSemaVar* const var = bto_sema_find_var(sema, type);
	if (!var) {
		return type;
	}
	return var->kinds != 0 ? &var->type : var->fallback;
}

static void bto_sema_append_node(BTOSema* sema, SKDUint32* list, BTOASTNode* node) {
	const BTOSemaLink link = { node, BTO_SEMA_NO_LINK };
	const SKDUint32 id = (SKDUint32)skd_vec_length(sema->links);
	skd_vec_push(sema->ctx, sema->links, link);
	if (list[0] == BTO_SEMA_NO_LINK) {
		list[0] = id;
	} else {
		sema->links[list[1]].next = id;
	}
	list[1] = id;
}

static SKDBool bto_sema_is_literal(const BTOASTNode* node) {
	const SKDBool negated = node->kind == BTO_AST_UNARY && bto_ast_op(node) == BTO_TOKEN_SUB
	                     && bto_ast_written_as(bto_ast_child(node, 0), BTO_TOKEN_LIT_INT);
	return negated || (node->kind == BTO_AST_LITERAL && node->op != BTO_TOKEN_LIT_STRING);
}

SKD_NOINLINE static const SKDType* bto_sema_new_var(BTOSema* sema, BTOASTNode* node,
                                                    SKDUint32 kinds, const SKDType* fallback)
{
	if (sema->n_vars == skd_vec_length(sema->vars)) {
		BTOSemaVar* const allocated = SKD_ALLOC(sema->ctx, sema->allocator, BTOSemaVar, true);
		skd_vec_push(sema->ctx, sema->vars, allocated);
	}
	BTOSemaVar* const var = sema->vars[sema->n_vars];
	skd_memory_fill(var, 0, sizeof *var);
	var->type.kind = SKD_TYPE_KIND_INFER;
	var->type.flags = 1u << SKD_TYPE_DEPTH_SHIFT;
	var->fallback = fallback;
	var->kinds = kinds;
	var->id = var->parent = (SKDUint32)sema->n_vars++;
	var->nodes[0] = var->nodes[1] = BTO_SEMA_NO_LINK;
	bto_sema_append_node(sema, var->nodes, node);
	return bto_sema_annotate(sema, node, &var->type);
}

static void bto_sema_write_type(BTOSema* sema, BTOASTNode* node, const SKDType* type) {
	BTOSemaVar* const var = bto_sema_var(sema, type);
	if (var && bto_sema_find_var(sema, node->resolved) != var) {
		bto_sema_append_node(sema, var->nodes, node);
	}
	bto_sema_annotate(sema, node, var ? &var->type : type);
}

// Choose the first of 'a', 'b', i32, u32, f32, and b32 that has a scalar kind in 'kinds' and is
// allowed by 'bound'.
static const SKDType* bto_sema_prefer(SKDUint32 kinds, const SKDType* a, const SKDType* b,
                                      SKDBound bound)
{
	const SKDType* const order[6] = {
		a, b, &SKD_TYPE_I32, &SKD_TYPE_U32, &SKD_TYPE_F32, &SKD_TYPE_B32
	};
	for (SKDLength i = 0; i < SKD_COUNTOF(order); i++) {
		if (order[i] && (kinds >> skd_type_as_scalar(order[i])->scalar.kind & 1u)
		 && skd_type_bound_allows(bound, order[i]))
		{
			return order[i];
		}
	}
	return SKD_NULLPTR;
}

static const SKDType* bto_sema_bind(BTOSema* sema, BTOSemaVar* var, const SKDType* type) {
	const SKDBool overload = (var->kinds & BTO_SEMA_OVERLOAD) != 0;
	const SKDType* result = type;
	var->kinds = 0;
	var->fallback = type;
	for (SKDUint32 k = var->nodes[0]; k != BTO_SEMA_NO_LINK; k = sema->links[k].next) {
		BTOASTNode* const node = sema->links[k].node;
		if (bto_sema_find_var(sema, node->resolved) != var) {
			continue;
		} else if (!bto_sema_ok(type)) {
			bto_sema_annotate(sema, node, type);
		} else if (node->kind == BTO_AST_SELECTOR) {
			bto_sema_annotate(sema, node, bto_sema_enumerator(sema, node, type));
		} else if (bto_sema_is_literal(node)) {
			bto_sema_annotate(sema, node, bto_sema_literal(sema, node, type));
		} else if (overload && node->kind == BTO_AST_IDENT) {
			bto_sema_annotate(sema, node, bto_sema_function_value(sema, node, SKD_NULLPTR, type));
		} else if (node->kind == BTO_AST_BINARY) {
			const BTOTokenKind op = bto_ast_op(node);
			BTOASTNode* const right = bto_ast_child(node, 1);
			bto_sema_annotate(sema, node, bto_sema_check_defined(sema, node, op, type, right));
		} else {
			bto_sema_annotate(sema, node, type);
		}
		result = bto_sema_join(result, node->resolved);
	}
	return result;
}

static const BTOASTNode* bto_sema_var_node(const BTOSema* sema, const BTOSemaVar* var) {
	return sema->links[var->nodes[0]].node;
}

SKD_NOINLINE static const SKDType* bto_sema_report_ambiguous(BTOSema* sema, BTOSemaVar* var) {
	const BTOASTNode* const first = bto_sema_var_node(sema, var);
	const SKDString name = bto_ast_ref(first)->name;
	return var->kinds & BTO_SEMA_OVERLOAD
		? bto_sema_error_help(sema, first, "give it a function type to pick one",
			"'{}' has several overloads", name)
		: bto_sema_error(sema, first, "cannot tell which enum '{}' belongs to here", name);
}

static const SKDType* bto_sema_default_var(BTOSema* sema, const SKDType* type) {
	BTOSemaVar* const var = bto_sema_var(sema, type);
	if (!var) {
		return bto_sema_substitute(sema, type);
	} else if (var->fallback) {
		return bto_sema_bind(sema, var, var->fallback);
	}
	return bto_sema_bind(sema, var, bto_sema_report_ambiguous(sema, var));
}

static SKDBool bto_sema_allows(const BTOSemaVar* var, const SKDType* type) {
	const SKDUint32 overload = type->kind == SKD_TYPE_KIND_SIG ? BTO_SEMA_OVERLOAD : 0;
	const SKDUint32 kinds = type->kind == SKD_TYPE_KIND_ENUM ? BTO_SEMA_SELECTOR : overload;
	return kinds != 0
		? (var->kinds & kinds) != 0
		: skd_type_scalar_part(type) == type && (var->kinds & skd_type_kinds(type)) != 0;
}

static const SKDType* bto_sema_union(BTOSema* sema, BTOSemaVar* into, BTOSemaVar* from) {
	const SKDUint32 kinds = into->kinds & from->kinds;
	if (kinds == 0) {
		return SKD_NULLPTR;
	}
	from->parent = into->id;
	sema->links[into->nodes[1]].next = from->nodes[0];
	into->nodes[1] = from->nodes[1];
	into->fallback = bto_sema_prefer(kinds, into->fallback, from->fallback, SKD_BOUND_ANY);
	into->kinds = kinds;
	return &into->type;
}

static const SKDType* bto_sema_constrain(BTOSema* sema, const SKDType* type, SKDUint32 kinds) {
	BTOSemaVar* const var = bto_sema_var(sema, type);
	if ((var->kinds & kinds) == 0) {
		return SKD_NULLPTR;
	}
	var->kinds &= kinds;
	var->fallback = bto_sema_prefer(var->kinds, var->fallback, SKD_NULLPTR, SKD_BOUND_ANY);
	return &var->type;
}

static const SKDType* bto_sema_unify(BTOSema* sema, const SKDType* a, const SKDType* b) {
	BTOSemaVar* const va = bto_sema_var(sema, a);
	BTOSemaVar* const vb = bto_sema_var(sema, b);
	if (va && vb) {
		return va == vb ? &va->type : bto_sema_union(sema, va, vb);
	} else if (va || vb) {
		BTOSemaVar* const var = va ? va : vb;
		const SKDType* const type = bto_sema_substitute(sema, va ? b : a);
		if (!bto_sema_ok(type)) {
			return type;
		}
		return bto_sema_allows(var, type) ? bto_sema_bind(sema, var, type) : SKD_NULLPTR;
	}
	const SKDType* const left = bto_sema_substitute(sema, a);
	const SKDType* const right = bto_sema_substitute(sema, b);
	if (!bto_sema_ok(left) || !bto_sema_ok(right)) {
		return bto_sema_join(left, right);
	}
	return left == right ? left : SKD_NULLPTR;
}

static SKDBool bto_sema_can_bind(BTOSema* sema, const SKDType* type, const SKDType* param) {
	const BTOSemaVar* const var = bto_sema_var(sema, type);
	const SKDType* const target = param->kind == SKD_TYPE_KIND_DOMAIN
		? skd_type_underlying(param)
		: param;
	if (!var || !bto_sema_allows(var, target)) {
		return false;
	}
	for (SKDUint32 k = var->nodes[0]; k != BTO_SEMA_NO_LINK; k = sema->links[k].next) {
		const BTOASTNode* const node = sema->links[k].node;
		SKDLength found = 0;
		if (bto_sema_find_var(sema, node->resolved) != var) {
			continue;
		} else if (node->kind == BTO_AST_SELECTOR) {
			if (!bto_sema_find_name(sema, param, bto_ast_ref(node)->name, &found)) {
				return false;
			}
		} else if (node->kind == BTO_AST_IDENT && (var->kinds & BTO_SEMA_OVERLOAD)) {
			if (!bto_sema_takes(sema, node, param)) {
				return false;
			}
		} else if (bto_sema_is_literal(node) && !bto_sema_fits(node, param, false)) {
			return false;
		}
	}
	return true;
}

SKD_NOINLINE static const SKDType* bto_sema_report_selector(BTOSema* sema, BTOASTNode* node,
                                                            const SKDType* want)
{
	const SKDString name = bto_ast_ref(node)->name;
	return bto_sema_error(sema, node, "expected '{}' but found the selector '.{}'", want, name);
}

static const SKDType* bto_sema_check(BTOSema* sema, BTOASTNode* node, const SKDType* want,
                                     const SKDType* have)
{
	if (want->kind == SKD_TYPE_KIND_DOMAIN && bto_sema_var(sema, have)) {
		return bto_sema_domain_value(sema, node, want);
	}
	const SKDType* const unified = bto_sema_unify(sema, want, have);
	if (unified) {
		return unified;
	} else if (bto_sema_var(sema, have) && bto_sema_is_literal(node)) {
		return bto_sema_literal(sema, node, want);
	} else if (bto_sema_var(sema, have) && node->kind == BTO_AST_SELECTOR) {
		return bto_sema_report_selector(sema, node, want);
	}
	return bto_sema_report_mismatch(sema, node, want, bto_sema_default_var(sema, have));
}

static const SKDType* bto_sema_element(const SKDType* type) {
	const SKDType* const part = skd_type_scalar_part(type);
	return part ? part : type;
}

static void bto_sema_default_since(BTOSema* sema, SKDLength n_vars, SKDLength n_links) {
	for (SKDLength i = n_vars; i < sema->n_vars; i++) {
		BTOSemaVar* const var = bto_sema_var(sema, &sema->vars[i]->type);
		SKDBool failed = false;
		for (SKDUint32 k = var && !var->fallback ? var->nodes[0] : BTO_SEMA_NO_LINK;
		     k != BTO_SEMA_NO_LINK && !failed; k = sema->links[k].next)
		{
			failed = !bto_sema_ok(sema->links[k].node->resolved);
		}
		if (failed) {
			bto_sema_bind(sema, var, &SKD_TYPE_POISON);
		} else if (var) {
			bto_sema_default_var(sema, &var->type);
		}
	}
	sema->n_vars = n_vars;
	skd_vec_resize(sema->ctx, sema->links, n_links);
}

static SKDUint64 bto_sema_member_table_hash(BTOSemaMember key) {
	return skd_hash_string(skd_hash_pointer(SKD_HASH_SEED, key.owner), key.name);
}

static SKDBool bto_sema_member_table_compare(const void* keys, SKDUint32 index, const void* key) {
	const BTOSemaMember* const have = &((const BTOSemaMember*)keys)[index];
	const BTOSemaMember* const want = (const BTOSemaMember*)key;
	return have->owner == want->owner && skd_string_equal(have->name, want->name);
}

static SKDBool bto_sema_find_member(const BTOSema* sema, const void* owner, SKDString name,
                                    SKDLength* idx)
{
	const BTOSemaMember member = { owner, name };
	SKDUint32 found = 0;
	if (!skd_map_find(bto_sema_member, &sema->members, member, &found)) {
		return false;
	}
	*idx = sema->members.values[found];
	return true;
}

static void bto_sema_add_member(BTOSema* sema, const void* owner, SKDString name, SKDLength idx) {
	const BTOSemaMember member = { owner, name };
	skd_map_insert(sema->ctx, bto_sema_member, &sema->members, member, idx);
}

static const SKDType* bto_sema_find_builtin(const BTOSema* sema, SKDString name) {
	SKDLength idx = 0;
	return bto_sema_find_member(sema, SKD_NULLPTR, name, &idx) ? sema->builtins[idx] : SKD_NULLPTR;
}

static void bto_sema_register_builtin(BTOSema* sema, const SKDType* value) {
	SKDContext* const ctx = sema->ctx;
	SKDBufferStream buffer;
	SKDString name;
	SKDString text;
	SKDStream* const stream = skd_acquire_scratch_stream(ctx, &buffer);
	skd_type_print(stream, value);
	skd_buffer_stream_result(&buffer, &text);
	skd_slice_clone(ctx, &name, &sema->arena->allocator, text);
	skd_release_scratch_stream(ctx, &buffer);
	skd_vec_push(ctx, sema->builtins, value);
	bto_sema_add_member(sema, SKD_NULLPTR, name, skd_vec_length(sema->builtins) - 1);
}

static void bto_sema_push_scope(BTOSema* sema) {
	BTOSemaScope scope;
	scope.names = skd_acquire_scratch_table(sema->ctx);
	scope.symbols = skd_acquire_scratch_vec(sema->ctx, BTOSemaSymbol, 0);
	skd_vec_push(sema->ctx, sema->scopes, scope);
}

static void bto_sema_pop_scopes(BTOSema* sema, SKDLength scopes) {
	while (skd_vec_length(sema->scopes) > scopes) {
		BTOSemaScope scope = skd_vec_pop(sema->scopes);
		skd_release_scratch_table(sema->ctx, &scope.names);
		skd_release_scratch_vec(sema->ctx, scope.symbols);
	}
}

static BTOSemaSymbol* bto_sema_symbol(BTOSema* sema, BTOSemaRef ref) {
	return &sema->scopes[ref.scope].symbols[ref.index];
}

static SKDBool bto_sema_name_equal(const void* udata, SKDUint32 idx, const void* key) {
	(void)key;
	const BTOSemaLookup* const lookup = (const BTOSemaLookup*)udata;
	const BTOSemaScope* const scope = &lookup->sema->scopes[lookup->index];
	return skd_string_equal(scope->symbols[idx].name, lookup->name);
}

static SKDBool bto_sema_next_in(const BTOSema* sema, SKDLength scope, SKDString name,
                                SKDLength* cursor, SKDLength* idx)
{
	const BTOSemaLookup lookup = { sema, name, scope };
	SKDUint32 found = 0;
	const SKDUint64 key = skd_hash_string(SKD_HASH_SEED, name);
	const SKDBool more = skd_table_next(&sema->scopes[scope].names, key, bto_sema_name_equal, &lookup,
		SKD_NULLPTR, cursor, &found);
	*idx = found;
	return more;
}

static SKDBool bto_sema_find(const BTOSema* sema, SKDString name, BTOSemaRef* ref) {
	for (SKDLength n = skd_vec_length(sema->scopes), i = n - 1; i < n; i--) {
		SKDLength cursor = SKD_TABLE_START;
		if (bto_sema_next_in(sema, i, name, &cursor, &ref->index)) {
			ref->scope = i;
			return true;
		}
	}
	return false;
}

static const SKDType* bto_sema_add(BTOSema* sema, SKDLength scope, BTOSemaSymbol symbol,
                                   const BTOASTNode* at, SKDBool alias)
{
	BTOSemaScope* const entry = &sema->scopes[scope];
	const SKDString name = symbol.name;
	const SKDUint32 limit = (SKDUint32)BTO_SEMA_OVERLOAD_LIMIT;
	const SKDLength idx = skd_vec_length(entry->symbols);
	SKDLength cursor = SKD_TABLE_START;
	SKDLength existing = 0;
	SKDLength n_overloads = 0;
	if (bto_sema_find_builtin(sema, name)) {
		return bto_sema_error(sema, at, "'{}' is the name of a builtin type", name);
	}
	for (; bto_sema_next_in(sema, scope, name, &cursor, &existing); n_overloads++) {
		const BTOSemaSymbol* const other = &entry->symbols[existing];
		if (alias && other->node == symbol.node) {
			return &SKD_TYPE_VOID;
		} else if (symbol.kind != BTO_SEMA_FUNCTION || other->kind != BTO_SEMA_FUNCTION) {
			return bto_sema_error(sema, at, "'{}' is already declared in this scope", name);
		}
	}
	if (n_overloads == BTO_SEMA_OVERLOAD_LIMIT) {
		return bto_sema_error(sema, at, "'{}' can't have more than {} overloads", name, limit);
	}
	skd_vec_push(sema->ctx, entry->symbols, symbol);
	skd_table_insert(sema->ctx, &entry->names, skd_hash_string(SKD_HASH_SEED, name), idx);
	return &SKD_TYPE_VOID;
}

static const SKDType* bto_sema_declare(BTOSema* sema, BTOSemaKind kind, BTOASTNode* node,
                                       const SKDType* type)
{
	const SKDString name = bto_ast_ref(node)->name;
	const BTOSemaState state = type ? BTO_SEMA_RESOLVED : BTO_SEMA_UNRESOLVED;
	const BTOSemaSymbol symbol = { kind, state, name, node, type };
	// A name left empty by a parse error is not declared.
	if (skd_string_length(name) == 0) {
		return &SKD_TYPE_VOID;
	} else if (!sema->importing && skd_string_index(name, ':') < skd_string_length(name)) {
		return bto_sema_error(sema, node, "a declared name can't be qualified");
	}
	return bto_sema_add(sema, skd_vec_length(sema->scopes) - 1, symbol, node, false);
}

// Declare 'node' as a value, or as poison when it failed to check. A 'const' parameter is declared
// as a value of the type written for it.
static const SKDType* bto_sema_declare_value(BTOSema* sema, BTOASTNode* node) {
	const SKDType* const type = node->resolved;
	const SKDBool param =
		type->kind == SKD_TYPE_KIND_PARAM && skd_type_param_type(type) != SKD_NULLPTR;
	const SKDType* const declared =
		bto_sema_declare(sema, BTO_SEMA_VALUE, node, param ? skd_type_param_type(type) : type);
	return bto_sema_join(declared, type);
}

// Declare a name whose declaration failed as poison to silence later uses.
static void bto_sema_declare_poison(BTOSema* sema, BTOSemaKind kind, BTOASTNode* node) {
	bto_sema_annotate(sema, node, &SKD_TYPE_POISON);
	bto_sema_declare(sema, kind, node, node->resolved);
}

static const SKDIRModule* bto_sema_find_module(const BTOSema* sema, SKDString name) {
	SKDUint32 found = 0;
	return skd_map_find(skd_string, &sema->modules, name, &found)
		? skd_slice_load(sema->imports, sema->modules.values[found])
		: SKD_NULLPTR;
}

static SKDBool bto_sema_imports(const BTOSema* sema, SKDString name) {
	SKDUint32 found = 0;
	return skd_map_find(skd_string, &sema->imported, name, &found);
}

static SKDString bto_sema_unqualified(SKDString name) {
	return skd_string_drop(name, skd_string_index(name, ':') + 2);
}

static SKDBool bto_sema_unqualified_equal(const void* udata, SKDUint32 idx, const void* key) {
	const BTOSema* const sema = (const BTOSema*)udata;
	const SKDString name = sema->scopes[0].symbols[idx].name;
	return skd_string_equal(bto_sema_unqualified(name), *(const SKDString*)key);
}

static SKDBool bto_sema_next_unqualified(const BTOSema* sema, SKDString name, SKDLength* cursor,
                                         SKDUint32* idx)
{
	const SKDUint64 key = skd_hash_string(SKD_HASH_SEED, name);
	return skd_table_next(&sema->unqualified, key, bto_sema_unqualified_equal, sema, &name, cursor,
		idx);
}

static SKDBool bto_sema_find_exporter(BTOSema* sema, SKDString name, SKDString* module) {
	SKDLength cursor = SKD_TABLE_START;
	SKDUint32 idx = 0;
	if (!bto_sema_next_unqualified(sema, name, &cursor, &idx)) {
		return false;
	}
	const SKDString qualified = sema->scopes[0].symbols[idx].name;
	*module = skd_string_slice(qualified, 0, skd_string_index(qualified, ':'));
	return true;
}

static BTOSemaTypo bto_sema_typo_make(SKDString name) {
	const SKDLength third = skd_string_length(name) / 3;
	const SKDLength distance = skd_string_length(name) > BTO_SEMA_TYPO_LIMIT
		? 0
		: SKD_MIN(third + 1, 3);
	return skd_agg(BTOSemaTypo){ name, SKD_STRING_INIT(""), distance };
}

static SKDLength bto_sema_edit_distance(BTOSema* sema, SKDString a, SKDString b, SKDLength limit) {
	const SKDLength m = skd_string_length(a);
	const SKDLength n = skd_string_length(b);
	SKDLength rows[3][BTO_SEMA_TYPO_LIMIT + 3];
	for (SKDLength j = 0; j <= n; j++) {
		rows[0][j] = j;
	}
	for (SKDLength i = 1; i <= m; i++) {
		SKDLength* const row = rows[i % 3];
		const SKDLength* const up = rows[(i - 1) % 3];
		const SKDLength* const back = rows[(i + 1) % 3];
		SKDLength low = row[0] = i;
		sema->typo_cost += n;
		for (SKDLength j = 1; j <= n; j++) {
			const SKDBool swapped = i > 1 && j > 1 && skd_slice_load(a, i - 1) == skd_slice_load(b, j - 2)
			                     && skd_slice_load(a, i - 2) == skd_slice_load(b, j - 1);
			SKDLength d = up[j - 1] + (skd_slice_load(a, i - 1) != skd_slice_load(b, j - 1));
			d = SKD_MIN(up[j] + 1, d);
			d = SKD_MIN(row[j - 1] + 1, d);
			row[j] = swapped ? SKD_MIN(back[j - 2] + 1, d) : d;
			low = SKD_MIN(row[j], low);
		}
		if (low > limit) {
			return limit + 1;
		}
	}
	return rows[m % 3][n];
}

static SKDBool bto_sema_typo_add(BTOSema* sema, BTOSemaTypo* typo, SKDString candidate) {
	if (typo->distance <= 1 || sema->typo_cost++ >= BTO_SEMA_TYPO_BUDGET) {
		return false;
	}
	const SKDLength want = skd_string_length(typo->name);
	const SKDLength have = skd_string_length(candidate);
	const SKDLength gap = have > want ? have - want : want - have;
	const SKDLength cost = have != 0 && gap < typo->distance
		? bto_sema_edit_distance(sema, typo->name, candidate, typo->distance - 1)
		: typo->distance;
	if (cost < typo->distance) {
		typo->best = candidate;
		typo->distance = cost;
	}
	return true;
}

static BTOSemaTypo bto_sema_correct_typo(BTOSema* sema, SKDString name, BTOSemaKind kind) {
	BTOSemaTypo typo = bto_sema_typo_make(name);
	for (SKDLength n = skd_vec_length(sema->scopes), i = n - 1; i < n; i--) {
		for skd_vec_each(const BTOSemaSymbol, symbol, sema->scopes[i].symbols) {
			const SKDBool same = (symbol->kind == BTO_SEMA_CONST ? BTO_SEMA_VALUE : symbol->kind) == kind;
			const SKDString candidate = same ? symbol->name : SKD_STRING("");
			if (!bto_sema_typo_add(sema, &typo, candidate)) {
				return typo;
			}
		}
	}
	return typo;
}

static const SKDType* bto_sema_report_sort(BTOSema* sema, const BTOASTNode* node, SKDString want,
                                           SKDString noun, SKDString name, const SKDType* type)
{
	// The report is dropped when 'type' is poison.
	return type && (type->kind == SKD_TYPE_KIND_PARAM || !bto_sema_ok(type))
		? bto_sema_error(sema, node, "expected {} but found {} '{}'", want, noun, type)
		: bto_sema_error(sema, node, "expected {} but found {} '{}'", want, noun, name);
}

static const SKDType* bto_sema_report_generic(BTOSema* sema, const BTOASTNode* node,
                                              const BTOASTNode* generic, SKDString want)
{
	const SKDType* const param = generic->resolved;
	const SKDString name = bto_ast_ref(generic)->name;
	return bto_sema_report_sort(sema, node, want, bto_sema_generic_kind_name(param), name, param);
}

static const SKDType* bto_sema_report_unknown(BTOSema* sema, const BTOASTNode* node,
                                              BTOSemaKind kind)
{
	static const SKDString KINDS[] = {
		SKD_STRING_INIT("type"), SKD_STRING_INIT("function"), SKD_STRING_INIT("name")
	};
	const SKDString what = KINDS[kind];
	const SKDString name = bto_ast_ref(node)->name;
	const SKDLength split = skd_string_index(name, ':');
	const SKDString prefix = skd_string_slice(name, 0, split);
	const SKDBool qualified = split < skd_string_length(name);
	SKDString module;
	if (qualified && !bto_sema_imports(sema, prefix)) {
		const SKDType* const error = bto_sema_error(sema, node, "undeclared {} '{}'", what, name);
		bto_sema_help(sema, node->location[0], "add 'import {};'", prefix);
		return error;
	} else if (qualified && !bto_sema_find_module(sema, prefix)) {
		return &SKD_TYPE_POISON;
	} else if (!qualified && bto_sema_find_exporter(sema, name, &module)) {
		return bto_sema_error(sema, node, "undeclared {} '{}'; did you mean '{}::{}'?", what, name,
			module, name);
	}
	const BTOSemaTypo typo = bto_sema_correct_typo(sema, name, kind);
	return bto_sema_error_typo(sema, node->location[0], typo, "undeclared {} '{}'", what, name);
}

SKD_NOINLINE static const SKDType* bto_sema_find_type(BTOSema* sema, BTOASTNode* node) {
	const SKDString name = bto_ast_ref(node)->name;
	const SKDType* const builtin = bto_sema_find_builtin(sema, name);
	BTOSemaRef ref;
	if (!bto_sema_find(sema, name, &ref)) {
		return builtin ? builtin : bto_sema_report_unknown(sema, node, BTO_SEMA_TYPE);
	}
	const SKDType* const type = bto_sema_symbol(sema, ref)->kind == BTO_SEMA_TYPE
		? bto_sema_resolve(sema, ref)
		: SKD_NULLPTR;
	const BTOSemaSymbol* const symbol = bto_sema_symbol(sema, ref);
	if (!type || skd_type_is_space(type)) {
		const SKDString noun = bto_sema_kind_name(symbol);
		return bto_sema_report_sort(sema, node, SKD_STRING("a type"), noun, name, type);
	}
	bto_ast_expr(node)->target = symbol->node;
	return type;
}

static const SKDType* bto_sema_check_natural(BTOSema* sema, BTOASTNode* node, SKDUint64* value) {
	const SKDType* const type = bto_sema_nested(sema, node, node->kind == BTO_AST_GENERIC
		? bto_sema_error(sema, node,
			"only a count in the type of a parameter can be bound with 'const'")
		: bto_sema_constant(sema, node, &SKD_TYPE_U32));
	*value = bto_sema_ok(type) ? *skd_slice_data(node->constant->values) : 0;
	return type;
}

static SKDTypes bto_sema_params(const SKDType* type) {
	const SKDTypes params = skd_type_params(type);
	return skd_agg(SKDTypes){ skd_slice_data(params), skd_type_contexts_first(type) };
}

static SKDLength bto_sema_param_count(const SKDType* type) {
	return type->kind == SKD_TYPE_KIND_SIG
		? skd_type_contexts_first(type)
		: skd_type_as_struct(type)->n_fields;
}

static const SKDType* bto_sema_param_at(const SKDType* type, SKDLength index) {
	return type->kind == SKD_TYPE_KIND_SIG
		? skd_slice_load(skd_type_params(type), index)
		: skd_type_struct_fields(type)[index].type;
}

static SKDBool bto_sema_is_template(const SKDType* type) {
	return type->kind == SKD_TYPE_KIND_STRUCT && skd_type_is_generic(type);
}

// Check that 'type' is allowed where 'node' is written. Structs with bindings are left to entry
// points and function types are allowed only with 'functions'. A context must be a struct.
static const SKDType* bto_sema_place(BTOSema* sema, const BTOASTNode* node, const SKDType* type,
                                     SKDBool functions, SKDBool context)
{
	if (skd_type_is_bound(type)) {
		return bto_sema_error(sema, node,
			"a struct with bindings is only an entry point's parameter or result");
	} else if (type->kind == SKD_TYPE_KIND_SIG && !functions) {
		return bto_sema_error(sema, node, "a function type cannot go here");
	} else if (context && bto_sema_ok(type) && type->kind != SKD_TYPE_KIND_STRUCT) {
		return bto_sema_error(sema, node, "expected a struct but found '{}'", type);
	}
	return type;
}

static const SKDType* bto_sema_plain_type(BTOSema* sema, BTOASTNode* node) {
	return bto_sema_place(sema, node, bto_sema_type(sema, node), false, false);
}

#define bto_sema_check_range(sema, node, error, minimum, maximum, value) \
	bto_sema_check_range_((sema), (node), SKD_STRING(error), (minimum), (maximum), (value))

static const SKDType* bto_sema_check_range_(BTOSema* sema, BTOASTNode* node, SKDString error,
                                            SKDUint64 minimum, SKDUint64 maximum, SKDUint64* value)
{
	const SKDType* const type = bto_sema_check_natural(sema, node, value);
	return !bto_sema_ok(type) || (*value >= minimum && *value <= maximum)
		? type
		: bto_sema_error(sema, node, "{}", error);
}

#define BTO_SEMA_TOP 0xffffffffu

static BTOAffineSet bto_sema_capped_range(SKDSint64 low, SKDSint64 high) {
	return bto_affine_set(low, SKD_MIN(high, BTO_SEMA_TOP));
}

static void bto_sema_bindings(SKDContext* ctx, BTOASTNode* type, SKDVec(BTOASTNode*)* nodes) {
	for (SKDLength n = type->kind == BTO_AST_TYPE_FUNCTION ? 0 : type->count, i = 0; i < n; i++) {
		BTOASTNode* const child = bto_ast_child(type, i);
		if (child->kind == BTO_AST_GENERIC) {
			skd_vec_push(ctx, *nodes, child);
		} else {
			bto_sema_bindings(ctx, child, nodes);
		}
	}
}

static void bto_sema_generic_nodes(SKDContext* ctx, const BTOASTNode* node,
                                   SKDVec(BTOASTNode*)* nodes)
{
	const BTOASTNode* const generics = bto_ast_generics(node);
	const BTOASTNode* const consts = bto_ast_params(node);
	const SKDLength params = node->kind == BTO_AST_FN ? bto_ast_param_count(node) : 0;
	for (SKDLength n = generics ? generics->count : 0, i = 0; i < n; i++) {
		skd_vec_push(ctx, *nodes, bto_ast_child(generics, i));
	}
	for (SKDLength n = consts ? consts->count : 0, i = 0; i < n; i++) {
		BTOASTNode* const param = bto_ast_child(consts, i);
		if (bto_ast_is_const_param(param)) {
			skd_vec_push(ctx, *nodes, param);
		}
	}
	for (SKDLength i = 0; i < params; i++) {
		bto_sema_bindings(ctx, bto_ast_expr(bto_ast_child(node, i))->type, nodes);
	}
	if (bto_ast_primitive(node)) {
		return;
	}
	for (SKDLength i = 0; i < params; i++) {
		BTOASTNode* const param = bto_ast_child(node, i);
		if (bto_ast_is_const_param(param)) {
			skd_vec_push(ctx, *nodes, param);
		}
	}
}

static void bto_sema_unknowns(BTOSema* sema, BTOASTNode* const* nodes, SKDLength count) {
	skd_vec_clear(sema->affine.unknowns);
	const BTOAffineSet empty = bto_affine_set(1, 0);
	for (SKDLength i = 0; i < count; i++) {
		const BTOASTNode* const param = nodes[i];
		const SKDType* const type = param->resolved;
		const BTOAffineSet set = skd_type_is_const_param(type) ? bto_affine_values(type) : empty;
		bto_affine_push(&sema->affine, bto_ast_ref(param)->name, &set);
	}
	sema->body.parameters = count;
}

static void bto_sema_unknowns_of(BTOSema* sema, const SKDType* fn) {
	const SKDArgs generics = skd_type_generics(fn);
	SKDArena* const scratch = skd_acquire_scratch(sema->ctx);
	const SKDLength n_generics = skd_slice_length(generics);
	BTOAffineSet* const sets = BTO_SEMA_TEMP(sema, scratch, BTOAffineSet, n_generics + 1);
	bto_affine_ranges_of(sema->ctx, fn, sets);
	skd_vec_clear(sema->affine.unknowns);
	for skd_slice_enumerate(i, generics) {
		bto_affine_push(&sema->affine, skd_type_as_param(skd_slice_addr(generics, i)->type)->name,
			&sets[i]);
	}
	sema->body.parameters = n_generics;
	bto_sema_release(sema, scratch);
}

static SKDBool bto_sema_owns(const SKDType* owner, const SKDType* param) {
	if (!owner) {
		return false;
	}
	const SKDArgs generics = skd_type_generics(owner);
	const SKDUint32 index = skd_type_as_param(param)->index;
	return index < skd_slice_length(generics) && skd_slice_addr(generics, index)->type == param;
}

static SKDBool bto_sema_owned(const BTOSema* sema, const SKDType* param) {
	return bto_sema_has(sema, BTO_SEMA_BODIED) && bto_sema_owns(sema->body.function->resolved, param);
}

static BTOAffineSet bto_sema_param_set(const BTOSema* sema, const SKDType* param) {
	const SKDUint32 index = skd_type_as_param(param)->index;
	if (bto_sema_owned(sema, param)) {
		return sema->affine.unknowns[index].set;
	}
	const SKDType* const fn = sema->body.owner ? sema->body.owner->resolved : SKD_NULLPTR;
	return bto_sema_owns(fn, param)
		? bto_affine_range(sema->ctx, fn, index)
		: bto_affine_values(param);
}

static SKDStream* bto_sema_stream(BTOSemaBuffer* buffer) {
	const SKDString memory = skd_string_make(buffer->bytes, sizeof buffer->bytes);
	return skd_memory_stream_init(&buffer->memory, memory);
}

static SKDString bto_sema_text(BTOSemaBuffer* buffer) {
	return skd_memory_stream_text(&buffer->memory);
}

static SKDString bto_sema_print_set(BTOSemaBuffer* buffer, const BTOAffineSet* set) {
	bto_affine_print(bto_sema_stream(buffer), set, BTO_SEMA_TOP);
	return bto_sema_text(buffer);
}

static void bto_sema_suggest(BTOSema* sema, SKDLocation at, SKDString name,
                             const BTOAffineSet* want, const BTOAffineSet* have, SKDBool requirable)
{
	const BTOAffineSet both = bto_affine_intersect(want, have);
	const SKDBool lower = bto_affine_least(have) < bto_affine_least(want);
	const SKDBool upper = bto_affine_most(have) > bto_affine_most(want);
	const BTOASTNode* const clause = bto_ast_requires(sema->body.owner);
	const SKDBool bodied = bto_sema_has(sema, BTO_SEMA_BODIED);
	SKDArray(BTOAffineSpan, 2) gaps;
	skd_array_init(gaps);
	for (SKDLength n = skd_array_length(want->spans), i = 1; i < n; i++) {
		const SKDSint64 from = skd_array_load(want->spans, i - 1).high + 1;
		const BTOAffineSet gap = bto_sema_capped_range(from, skd_array_load(want->spans, i).low - 1);
		const BTOAffineSet hit = bto_affine_intersect(&gap, have);
		if (skd_array_length(hit.spans) == 0) {
			continue;
		} else if (skd_array_length(gaps) == skd_array_capacity(gaps)) {
			return;
		}
		skd_array_push(gaps, skd_array_load(gap.spans, 0));
	}
	if (skd_array_length(both.spans) == 0 || (!lower && !upper && skd_array_length(gaps) == 0)
	 || (!requirable && !bodied))
	{
		return;
	}
	BTOSemaBuffer buffer;
	SKDStream* const stream = bto_sema_stream(&buffer);
	SKDString joint = SKD_STRING("");
	if (lower) {
		skd_fmt(stream, "{} >= {}", name, bto_affine_least(want));
		joint = SKD_STRING(" && ");
	}
	if (upper) {
		skd_fmt(stream, "{}{} <= {}", joint, name, bto_affine_most(want));
		joint = SKD_STRING(" && ");
	}
	for skd_array_each(const BTOAffineSpan, gap, gaps) {
		if (gap->low == gap->high) {
			skd_fmt(stream, "{}{} != {}", joint, name, gap->low);
		} else {
			skd_fmt(stream, "{}({} < {} || {} > {})", joint, name, gap->low, name, gap->high);
		}
		joint = SKD_STRING(" && ");
	}
	const SKDString condition = bto_sema_text(&buffer);
	if (requirable && clause) {
		bto_sema_help(sema, at, "add '{}' to the 'requires' clause", condition);
	} else if (requirable) {
		bto_sema_help(sema, at, "add 'requires {}'", condition);
	}
	if (bodied && requirable) {
		bto_sema_help(sema, at, "or wrap it in 'const if {}'", condition);
	} else if (bodied) {
		bto_sema_help(sema, at, "wrap it in 'const if {}'", condition);
	}
}

static const BTOASTNode* bto_sema_find_generic(const BTOSema* sema, SKDString name) {
	BTOSemaRef ref;
	if (!bto_sema_find(sema, name, &ref)) {
		return SKD_NULLPTR;
	}
	const BTOASTNode* const node = sema->scopes[ref.scope].symbols[ref.index].node;
	return node->kind == BTO_AST_GENERIC || bto_ast_is_const_param(node) ? node : SKD_NULLPTR;
}

static const BTOASTNode* bto_sema_generic_of(const BTOSema* sema, const BTOASTNode* node) {
	return node->kind == BTO_AST_IDENT || node->kind == BTO_AST_TYPE_NAME
		? bto_sema_find_generic(sema, bto_ast_ref(node)->name)
		: SKD_NULLPTR;
}

enum BTOSemaStyle { BTO_SEMA_WHEN, BTO_SEMA_LISTED, BTO_SEMA_OWN };
typedef enum BTOSemaStyle BTOSemaStyle;

static const SKDType* bto_sema_report_proof(BTOSema* sema, SKDLocation at,
                                            const BTOAffineProof* proof, SKDString problem,
                                            BTOSemaStyle style, SKDBool requirable)
{
	const SKDBool has_unknown = proof->unknown != BTO_AFFINE_NONE;
	const SKDString name = has_unknown ? sema->affine.unknowns[proof->unknown].name : SKD_STRING("");
	const SKDType* error = SKD_NULLPTR;
	BTOSemaBuffer buffer;
	if (!has_unknown && style != BTO_SEMA_WHEN) {
		return bto_sema_error_at(sema, at, "{}, not {}", problem, proof->witness);
	} else if (style == BTO_SEMA_LISTED) {
		const SKDString range = bto_sema_print_set(&buffer, &proof->have);
		error = bto_sema_error_at(sema, at, "{}, not '{}' in {}", problem, name, range);
	} else if (style == BTO_SEMA_OWN) {
		const SKDString range = bto_sema_print_set(&buffer, &proof->have);
		error = bto_sema_error_at(sema, at, "{}, not {}", problem, range);
	} else {
		SKDStream* const stream = bto_sema_stream(&buffer);
		skd_stream_print(stream, problem);
		bto_affine_explain(stream, &sema->affine, proof);
		error = bto_sema_error_at(sema, at, "{}", bto_sema_text(&buffer));
	}
	if (has_unknown) {
		bto_sema_suggest(sema, at, name, &proof->want, &proof->have, requirable);
	}
	return error;
}

static const SKDType* bto_sema_prove(BTOSema* sema, SKDLocation at, const BTOAffine* form,
                                     const BTOAffineSet* allowed, SKDString problem,
                                     BTOSemaStyle style)
{
	BTOAffineProof proof;
	bto_affine_prove(&sema->affine, form, allowed, &proof);
	if (proof.result == BTO_AFFINE_ALWAYS) {
		return &SKD_TYPE_VOID;
	}
	const BTOASTNode* const generic = proof.unknown < sema->body.parameters
		? bto_sema_find_generic(sema, sema->affine.unknowns[proof.unknown].name)
		: SKD_NULLPTR;
	const SKDBool requirable = generic && skd_type_is_count_param(generic->resolved);
	return bto_sema_report_proof(sema, at, &proof, problem, style, requirable);
}

static const SKDType* bto_sema_prove_set(BTOSema* sema, SKDLocation at, SKDString name,
                                         const BTOAffineSet* have, const BTOAffineSet* want,
                                         SKDString problem, BTOSemaStyle style)
{
	const SKDLength mark = skd_vec_length(sema->affine.unknowns);
	const BTOAffine form = bto_affine_unknown(bto_affine_push(&sema->affine, name, have));
	BTOAffineProof proof;
	bto_affine_prove(&sema->affine, &form, want, &proof);
	const SKDType* const result = proof.result == BTO_AFFINE_ALWAYS
		? &SKD_TYPE_VOID
		: bto_sema_report_proof(sema, at, &proof, problem, style, true);
	skd_vec_resize(sema->ctx, sema->affine.unknowns, mark);
	return result;
}

static SKDBool bto_sema_names_constant(const BTOASTNode* target, BTOSemaConst rule) {
	if (!target) {
		return false;
	} else if (rule == BTO_SEMA_CONST_NOW) {
		return bto_ast_is_type(target) || target->kind == BTO_AST_FN
		    || (target->kind == BTO_AST_CONST && !bto_ast_per_instance(target)
		     && (target->count != 0 || target->constant));
	}
	return target->kind == BTO_AST_CONST || bto_ast_is_const_param(target)
	    || bto_ast_is_feature(target)
	    || (target->kind == BTO_AST_GENERIC && skd_type_is_const_param(target->resolved));
}

static SKDUint8 bto_sema_constancy(const BTOASTNode* node);

SKD_NOINLINE static SKDUint8 bto_sema_derive_constancy(const BTOASTNode* node) {
	const SKDUint8 every = BTO_SEMA_CONST_SYNTAX | BTO_SEMA_CONST_NOW | BTO_SEMA_CONST_COMPILE_TIME;
	const BTOASTNode* const target = BTO_AST_KINDS[node->kind].cls >= BTO_AST_CLASS_EXPR
		? bto_ast_expr(node)->target
		: SKD_NULLPTR;
	const SKDLength first = node->kind == BTO_AST_CALL;
	SKDUint8 constant = every;
	SKDUint8 instanced = 0;
	SKDBool known = true;
	for (SKDLength n = node->count, i = 0; i < n; i++) {
		const SKDUint8 bits = bto_sema_constancy(bto_ast_child(node, i));
		instanced |= bits & BTO_SEMA_INSTANCED;
		constant &= i < first ? every : bits;
		known = known && (i < first || (bits & (BTO_SEMA_CONST_NOW | BTO_SEMA_INSTANCED)) != 0);
	}
	switch (node->kind) {
	case BTO_AST_LITERAL: case BTO_AST_SELECTOR:
	case BTO_AST_POISON_EXPR:
		return every | instanced;
	case BTO_AST_INSTANCE: case BTO_AST_PLACEHOLDER:
		return BTO_SEMA_CONST_SYNTAX | BTO_SEMA_CONST_NOW | instanced;
	case BTO_AST_KEY_VALUE: return (bto_sema_constancy(bto_ast_child(node, 1)) & every) | instanced;
	case BTO_AST_BIT_FIELD:
		return bto_ast_child(node, 0)->kind == BTO_AST_PLACEHOLDER
			? (bto_sema_constancy(bto_ast_child(node, 1)) & every) | instanced
			: constant | instanced;
	case BTO_AST_IDENT: {
		const SKDBool now = bto_sema_names_constant(target, BTO_SEMA_CONST_NOW);
		const SKDBool compiled = bto_sema_names_constant(target, BTO_SEMA_CONST_COMPILE_TIME);
		const SKDBool per_instance = target && (bto_ast_per_instance(target)
		     || target->kind == BTO_AST_GENERIC || bto_ast_is_const_param(target)
		     || bto_ast_is_feature(target));
		return BTO_SEMA_CONST_SYNTAX | (now ? BTO_SEMA_CONST_NOW : 0)
		     | (compiled ? BTO_SEMA_CONST_COMPILE_TIME : 0) | (per_instance ? BTO_SEMA_INSTANCED : 0);
	}
	case BTO_AST_CALL: {
		const SKDType* const callee = bto_ast_child(node, 0)->resolved;
		const SKDBool folds = bto_sema_is_const_fn(callee) || bto_sema_folding_opcode(node);
		const SKDBool later = folds && !node->constant;
		const SKDBool through = !target || target->kind != BTO_AST_FN;
		constant &= folds ? every : (SKDUint8)BTO_SEMA_CONST_SYNTAX;
		if (later && through) {
			instanced = known ? BTO_SEMA_INSTANCED : 0;
		} else if (!later || through || skd_type_is_generic(callee)) {
			instanced = later ? BTO_SEMA_INSTANCED : 0;
		}
		return constant | instanced;
	}
	case BTO_AST_FIELD_EXPR: case BTO_AST_UNARY: case BTO_AST_CAST: case BTO_AST_BINARY:
	case BTO_AST_CONDITIONAL: case BTO_AST_INDEX: case BTO_AST_COMPOUND: case BTO_AST_SPREAD:
	case BTO_AST_RANGE: case BTO_AST_PACK:
		return constant | instanced;
	default: return instanced;
	}
}

static SKDUint8 bto_sema_constancy(const BTOASTNode* node) {
	return node->constancy & BTO_SEMA_DERIVED ? node->constancy : bto_sema_derive_constancy(node);
}

static SKDBool bto_sema_is_constant(const BTOASTNode* node, BTOSemaConst rule) {
	return (bto_sema_constancy(node) & rule) != 0;
}

static SKDBool bto_sema_instanced(const BTOASTNode* node) {
	return (bto_sema_constancy(node) & BTO_SEMA_INSTANCED) != 0;
}

static SKDBool bto_sema_form(BTOSema* sema, const BTOASTNode* node, BTOAffine* form);
static SKDIROpcode bto_sema_opcode(SKDOperator op, const SKDType* left, const SKDType* right);

SKD_NOINLINE static SKDBool bto_sema_exact_form(const BTOSema* sema, const BTOASTNode* node,
                                                const BTOAffine* a, const BTOAffine* b,
                                                BTOAffine* form)
{
	const BTOAffine left = bto_affine_normalize(&sema->affine, a);
	const BTOAffine right = bto_affine_normalize(&sema->affine, b);
	const SKDType* x = bto_ast_child(node, 0)->resolved;
	const SKDType* y = bto_ast_child(node, 1)->resolved;
	const SKDType* const type = skd_type_is_generic(node->resolved) ? &SKD_TYPE_I64 : node->resolved;
	const SKDIREval eval = bto_sema_eval(sema);
	SKDString reason = skd_string_make(SKD_NULLPTR, 0);
	SKDUint64 lanes[2];
	SKDUint64 out = 0;
	if (!bto_affine_is_exact(&left) || !bto_affine_is_exact(&right)
	 || SKD_MAX(left.low, -left.low) == BTO_AFFINE_HUGE
	 || SKD_MAX(right.low, -right.low) == BTO_AFFINE_HUGE)
	{
		return false;
	}
	if (skd_type_is_generic(x)) {
		x = skd_type_is_generic(y) ? &SKD_TYPE_I64 : y;
	}
	if (skd_type_is_generic(y)) {
		y = x;
	}
	const SKDIROpcode opcode = bto_sema_opcode(bto_token_row(bto_ast_op(node))->op, x, y);
	lanes[0] = skd_const_normalize(x, (SKDUint64)left.low);
	lanes[1] = skd_const_normalize(y, (SKDUint64)right.low);
	const SKDConst operands[2] = {
		skd_agg(SKDConst){ x, { &lanes[0], 1 } }, skd_agg(SKDConst){ y, { &lanes[1], 1 } }
	};
	if (!skd_ir_evaluates(opcode)
	 || skd_ir_eval_opcode(&eval, opcode, type, operands, 2, &out, &reason) != SKD_IR_EVAL_OK)
	{
		return false;
	}
	*form = bto_affine_exact(bto_affine_value(type, out));
	return true;
}

static SKDBool bto_sema_const_form(const SKDConst* constant, BTOAffine* form) {
	if (!constant || skd_slice_length(constant->values) != 1) {
		return false;
	}
	*form = bto_affine_exact(bto_affine_value(constant->type, *skd_slice_data(constant->values)));
	return true;
}

SKD_NOINLINE static SKDBool bto_sema_name_form(BTOSema* sema, const BTOASTNode* target,
                                               BTOAffine* form)
{
	SKDUint32 index = 0;
	if (target->kind == BTO_AST_GENERIC || bto_ast_is_const_param(target)) {
		*form = bto_affine_unknown(skd_type_as_param(target->resolved)->index);
		return skd_type_is_const_param(target->resolved);
	} else if (target->kind != BTO_AST_CONST) {
		return false;
	} else if (bto_sema_const_form(target->constant, form)) {
		return true;
	} else if (skd_map_find(skd_pointer, &sema->forms, target, &index)) {
		*form = sema->forms.values[index];
		return true;
	}
	return target->count != 0 && !target->constant
	    && bto_sema_form(sema, bto_ast_child(target, 0), form);
}

static SKDBool bto_sema_compute_form(BTOSema* sema, const BTOASTNode* node, BTOAffine* form) {
	const SKDType* const type = node->resolved;
	const BTOASTNode* const first = node->count != 0 ? bto_ast_child(node, 0) : SKD_NULLPTR;
	const SKDBool literal = bto_ast_written_as(node, BTO_TOKEN_LIT_INT) && skd_type_is_generic(type);
	BTOAffine a;
	BTOAffine b;
	const SKDBool integral =
		bto_sema_scalar_like(skd_type_underlying(type), SKD_KINDS_INT | SKD_KINDS_BOOL);
	if (!bto_sema_is_constant(node, BTO_SEMA_CONST_COMPILE_TIME) || (!integral && !literal)) {
		return false;
	} else if (bto_sema_const_form(node->constant, form)) {
		return true;
	}
	switch (node->kind) {
	case BTO_AST_LITERAL: {
		const SKDType* const parsed = skd_type_is_generic(type) ? &SKD_TYPE_I64 : type;
		const SKDUint64 value = bto_ast_literal_value(node, parsed, false);
		*form = bto_affine_exact(bto_affine_value(parsed, value));
		return true;
	}
	case BTO_AST_IDENT: return bto_sema_name_form(sema, bto_ast_expr(node)->target, form);
	case BTO_AST_UNARY:
		if (!bto_sema_form(sema, first, &a)) {
			return false;
		} else if (node->op == BTO_TOKEN_LNOT) {
			a = bto_affine_normalize(&sema->affine, &a);
			*form = bto_affine_is_exact(&a) ? bto_affine_exact(a.low == 0) : bto_affine_interval(0, 1);
			return true;
		}
		b = bto_affine_scale(&a, -1);
		a = bto_affine_exact(-1);
		*form = node->op == BTO_TOKEN_SUB ? b : bto_affine_add(&sema->affine, &b, &a);
		*form = bto_affine_fit(form, type);
		return true;
	case BTO_AST_BINARY:
		if (!bto_sema_form(sema, first, &a) || !bto_sema_form(sema, bto_ast_child(node, 1), &b)) {
			return false;
		} else if (!bto_sema_exact_form(sema, node, &a, &b, form)) {
			*form = bto_affine_apply(&sema->affine, bto_token_row(bto_ast_op(node))->op, &a, &b);
		}
		*form = bto_affine_fit(form, type);
		return true;
	case BTO_AST_CAST:
		a = bto_sema_form(sema, first, &a)
			? bto_affine_normalize(&sema->affine, &a)
			: bto_affine_type_interval(type);
		*form = bto_affine_fit(&a, type);
		return true;
	case BTO_AST_CONDITIONAL:
		if (!bto_sema_form(sema, first, &a)) {
			return false;
		}
		a = bto_affine_normalize(&sema->affine, &a);
		if (bto_affine_is_exact(&a)) {
			return bto_sema_form(sema, bto_ast_child(node, a.low != 0 ? 1 : 2), form);
		}
		*form = bto_affine_type_interval(type);
		return true;
	default:
		if (!skd_type_is_generic(type) && !bto_sema_instanced(node)
		 && bto_sema_ok(bto_sema_fold(sema, (BTOASTNode*)node))
		 && bto_sema_const_form(node->constant, form))
		{
			return true;
		}
		*form = bto_affine_type_interval(type);
		return true;
	}
}

static SKDBool bto_sema_form(BTOSema* sema, const BTOASTNode* node, BTOAffine* form) {
	SKDUint32 index = 0;
	if (skd_map_find(skd_pointer, &sema->forms, node, &index)) {
		*form = sema->forms.values[index];
		return true;
	} else if (!bto_sema_nest(sema, node)) {
		return false;
	}
	const SKDBool computed = bto_sema_compute_form(sema, node, form);
	sema->depth--;
	if (computed) {
		skd_map_insert(sema->ctx, skd_pointer, &sema->forms, node, *form);
	}
	return computed;
}

static void bto_sema_name_unknown(BTOSema* sema, const BTOASTNode* var, SKDUint32 unknown) {
	skd_map_insert(sema->ctx, skd_pointer, &sema->forms, var, bto_affine_unknown(unknown));
}

static BTOAffine bto_sema_count_form(const BTOSema* sema, SKDArg count, SKDUint64 open) {
	const SKDType* const param = count.type;
	if (skd_arg_has_value(count)) {
		const SKDUint64 value = skd_arg_count(count);
		return bto_affine_exact((SKDSint64)(value != 0 ? value : open));
	} else if (bto_sema_owned(sema, param)) {
		return bto_affine_unknown(skd_type_as_param(param)->index);
	}
	const BTOAffineSet set = bto_sema_param_set(sema, param);
	return bto_affine_interval(bto_affine_least(&set), bto_affine_most(&set));
}

static const SKDType* bto_sema_check_index(BTOSema* sema, SKDLocation at, const BTOAffine* index,
                                           const BTOAffine* length, SKDString problem)
{
	const BTOAffineSet natural = bto_affine_set(0, BTO_AFFINE_HUGE);
	const BTOAffine one = bto_affine_exact(1);
	const BTOAffine position = bto_affine_normalize(&sema->affine, index);
	const BTOAffine extent = bto_affine_normalize(&sema->affine, length);
	const BTOAffine left = bto_affine_sub(&sema->affine, &extent, &position);
	const BTOAffine room = bto_affine_sub(&sema->affine, &left, &one);
	const SKDType* const result = bto_sema_prove(sema, at, index, &natural, problem, BTO_SEMA_WHEN);
	return bto_sema_then(result, bto_sema_prove(sema, at, &room, &natural, problem, BTO_SEMA_WHEN));
}

static SKDString bto_sema_index_problem(BTOSemaBuffer* buffer, const BTOAffine* index,
                                        const BTOASTNode* node)
{
	const BTOASTNode* const target = bto_ast_named(node);
	SKDStream* const stream = bto_sema_stream(buffer);
	if (bto_affine_is_exact(index)) {
		skd_fmt(stream, "index {} is out of range", index->low);
	} else if (target) {
		skd_fmt(stream, "index '{}' is out of range", bto_ast_ref(node)->name);
	} else {
		skd_stream_print(stream, SKD_STRING("this index is out of range"));
	}
	return bto_sema_text(buffer);
}

// Prove that the count parameter in 'node' lies in 'counts'.
SKD_NOINLINE static SKDArg bto_sema_check_generic_count(BTOSema* sema, BTOASTNode* node,
                                                        const BTOASTNode* generic,
                                                        const BTOAffineSet* counts)
{
	const SKDType* const param = generic->resolved;
	const BTOAffine form = bto_affine_unknown(skd_type_as_param(param)->index);
	BTOSemaBuffer wanted;
	BTOSemaBuffer spelled;
	bto_ast_expr(node)->target = (BTOASTNode*)generic;
	if (!bto_sema_owned(sema, param)) {
		return skd_arg_of(param);
	}
	const SKDString range = bto_sema_print_set(&wanted, counts);
	skd_fmt(bto_sema_stream(&spelled), "'{}' must be in {} here", bto_ast_ref(node)->name, range);
	const SKDString problem = bto_sema_text(&spelled);
	const SKDType* const result =
		bto_sema_prove(sema, node->location[0], &form, counts, problem, BTO_SEMA_OWN);
	return skd_arg_of(bto_sema_join(result, param));
}

SKD_NOINLINE static SKDArg bto_sema_check_count(BTOSema* sema, BTOASTNode* node, BTOAffineSlot slot)
{
	if (node->kind == BTO_AST_GENERIC && bto_sema_has(sema, BTO_SEMA_BINDING)) {
		const SKDType* const declared = bto_sema_declare_value(sema, node);
		return skd_arg_of(bto_sema_join(declared, node->resolved));
	}
	const BTOAffineSlotRow* const row = &BTO_AFFINE_SLOTS[slot];
	const BTOASTNode* const generic = bto_sema_generic_of(sema, node);
	const SKDLocation at = node->location[0];
	SKDUint64 value = 0;
	if (generic && !skd_type_is_count_param(generic->resolved)) {
		return skd_arg_of(bto_sema_report_generic(sema, node, generic, SKD_STRING("a count")));
	} else if (generic) {
		return bto_sema_check_generic_count(sema, node, generic, &row->counts);
	}
	const SKDType* const type = bto_sema_check_natural(sema, node, &value);
	const BTOAffine form = bto_affine_exact((SKDSint64)value);
	const SKDType* const result =
		bto_sema_then(type, bto_sema_prove(sema, at, &form, &row->counts, row->message, BTO_SEMA_WHEN));
	return bto_sema_ok(result) ? bto_sema_count(sema, value) : skd_arg_of(result);
}

// Make an array type of 'count' elements, or an unsized one for 0.
SKD_NOINLINE static const SKDType* bto_sema_array(BTOSema* sema, BTOASTNode* elem, SKDArg count) {
	const SKDType* const type = bto_sema_plain_type(sema, elem);
	return type->kind == SKD_TYPE_KIND_STRUCT && skd_type_is_runtime_sized(type)
		? bto_sema_error(sema, elem, "'{}' ends in an unsized array and cannot be an element", type)
		: bto_sema_repeat(sema, SKD_TYPE_KIND_ARRAY, type, count);
}

SKD_NOINLINE static const SKDType* bto_sema_image(BTOSema* sema, const SKDType* texel,
                                                  SKDImageInfo image, SKDArg layers, SKDArg samples)
{
	const SKDType* type = bto_sema_join(texel, bto_sema_join(layers.type, samples.type));
	bto_sema_propagate(type);
	skd_type_intern_image(&sema->ast->types, sema->ctx, texel, image, layers, samples, &type);
	return type;
}

static const SKDType* bto_sema_layered(BTOSema* sema, const SKDType* image, SKDArg count,
                                       SKDBool layered)
{
	const SKDTypeImage* const img = skd_type_as_image(image);
	const SKDImageInfo made = {
		img->dimensions, (SKDImageKind)img->image_kind, layered, skd_type_is_multisampled(img)
	};
	return bto_sema_image(sema, img->texel, made, count, skd_type_image_arg(image, 1));
}

SKD_NOINLINE static const SKDType* bto_sema_image_type(BTOSema* sema, BTOASTNode* node) {
	const SKDImageKind image = node->op == BTO_BRACKET_SAMPLED
		? SKD_IMAGE_SAMPLED
		: (node->op == BTO_BRACKET_TEXTURE ? SKD_IMAGE_TEXTURE : SKD_IMAGE_STORAGE);
	static const char RANGE[] = "an image has 1, 2, or 3 dimensions, or 6 for a cube";
	BTOASTNode* const size = bto_ast_child(node, 0);
	BTOASTNode* const texel = bto_ast_child(node, 1);
	const SKDBool many = texel->kind == BTO_AST_TYPE_BRACKET && texel->op == BTO_BRACKET_ARRAY
	                  && bto_ast_child(texel, 0)->op != BTO_TOKEN_QUESTION;
	BTOASTNode* const samples = many && bto_ast_child(texel, 0)->kind != BTO_AST_PLACEHOLDER
		? bto_ast_child(texel, 0)
		: SKD_NULLPTR;
	BTOASTNode* const elem = many ? bto_ast_child(texel, 1) : texel;
	SKDUint64 dim = 0;
	SKDArg args[2] = { bto_sema_count(sema, 0), bto_sema_count(sema, 0) };
	const SKDType* ranged = bto_sema_check_range(sema, size, RANGE, 1, 6, &dim);
	const SKDBool sized = bto_sema_ok(ranged);
	if (sized && dim > 3 && dim != 6) {
		ranged = bto_sema_error(sema, size, RANGE);
	} else if (sized && many && dim != 2) {
		ranged = bto_sema_error(sema, size, "multisampled images are only 2D");
	} else if (sized && many && image == SKD_IMAGE_SAMPLED) {
		ranged = bto_sema_error_help(sema, texel,
			"write a multisampled texture as '[texture; 2][array; S]T'",
			"a sampled texture has no samples");
	} else if (sized && samples) {
		args[1] = bto_sema_check_count(sema, samples, BTO_AFFINE_SAMPLES);
	}
	const SKDType* scalar = bto_sema_type(sema, elem);
	const SKDType* const checked = bto_sema_join(ranged, args[1].type);
	bto_sema_propagate(checked);
	const SKDBool fits = scalar->kind == SKD_TYPE_KIND_SCALAR
		? skd_type_as_scalar(scalar)->scalar.bits == 32 && !skd_type_is_bool(scalar)
		: bto_sema_scalar_like(scalar, SKD_KINDS_NUMBER);
	if (!fits) {
		return bto_sema_error(sema, elem, "an image's texels are f32, i32 or u32, not '{}'", scalar);
	}
	const SKDImageInfo made = { (SKDUint32)dim, image, false, many };
	return bto_sema_image(sema, scalar, made, args[0], args[1]);
}

static const SKDType* bto_sema_named_space(BTOSema* sema, const BTOASTNode* node) {
	const SKDString name = bto_ast_ref(node)->name;
	const BTOASTNode* const generic = bto_sema_find_generic(sema, name);
	const SKDUint32 space = bto_ast_ref(node)->index;
	if (space != 0) {
		return skd_type_space((SKDSpace)(space - 1));
	} else if (generic && !skd_type_is_space(generic->resolved)) {
		return bto_sema_report_generic(sema, node, generic, SKD_STRING("a memory space"));
	} else if (generic) {
		return generic->resolved;
	}
	BTOSemaTypo typo = bto_sema_typo_make(name);
	for (SKDLength i = 0; i < SKD_SPACE_COUNT
	     && bto_sema_typo_add(sema, &typo, skd_type_space_name((SKDSpace)i)); i++)
	{
	}
	return bto_sema_error_typo(sema, node->location[0], typo, "unknown memory space '{}'", name);
}

static const SKDType* bto_sema_signature(BTOSema* sema, BTOASTNode* node, SKDLength count,
                                         const SKDType** types, SKDSigSpec* spec, SKDBool decl)
{
	const SKDBool valued = decl && !bto_ast_primitive(node);
	const SKDBool binding = bto_sema_has(sema, BTO_SEMA_BINDING);
	const SKDType* result = &SKD_TYPE_VOID;
	for (SKDLength i = 0; i < count; i++) {
		BTOASTNode* const param = bto_ast_child(node, i);
		BTOASTNode* const spelled = bto_ast_expr(param)->type;
		const SKDBool generic = valued && bto_ast_is_const_param(param);
		bto_sema_mark(sema, BTO_SEMA_BINDING, decl);
		if (!generic) {
			types[i + 1] = bto_sema_annotate(sema, param, bto_sema_type(sema, spelled));
		} else if (bto_sema_ok(param->resolved)) {
			types[i + 1] = skd_type_param_type(param->resolved);
			bto_sema_declare_value(sema, param);
		} else {
			types[i + 1] = param->resolved;
		}
		bto_sema_mark(sema, BTO_SEMA_BINDING, binding);
		if (!decl) {
			result = bto_sema_join(bto_sema_place(sema, spelled, types[i + 1], true, false), result);
		}
		if (param->op == BTO_TOKEN_CONST && i >= 64) {
			result = bto_sema_error(sema, param, "only the first 64 parameters can be 'const'");
		} else if (param->op == BTO_TOKEN_CONST) {
			spec->consts |= (SKDUint64)1 << i;
		}
	}
	BTOASTNode* const written = bto_ast_expr(node)->type;
	const SKDType* const type = written ? bto_sema_type(sema, written) : &SKD_TYPE_VOID;
	const SKDBool builtin = decl && bto_ast_attr(node, BTO_ATTR_OPCODE);
	types[0] = type->kind != SKD_TYPE_KIND_SIG
		? type
		: bto_sema_place(sema, written, type, false, false);
	if (type->kind == SKD_TYPE_KIND_REF && !builtin) {
		types[0] = bto_sema_error(sema, written, "functions cannot return references");
	}
	spec->result = types[0];
	return result;
}

SKD_NOINLINE static const SKDType* bto_sema_table_type(BTOSema* sema, BTOASTNode* node) {
	BTOASTNode* const index = bto_ast_child(node, 0);
	BTOASTNode* const elem = bto_ast_child(node, 1);
	const SKDType* const key = bto_sema_type(sema, index);
	const SKDType* const item = bto_sema_plain_type(sema, elem);
	const SKDType* made = SKD_NULLPTR;
	if (!skd_type_is_key(key)) {
		return bto_sema_error(sema, index, "a table is keyed by an enum or a domain, not '{}'", key);
	} else if (key->kind == SKD_TYPE_KIND_DOMAIN && skd_type_domain_count(key) > 0xffffffffu) {
		return bto_sema_error(sema, index, "tables cannot be keyed by open domains");
	} else if (skd_type_key_count(key) == 0) {
		return bto_sema_error(sema, index, "tables cannot be keyed by '{}', which has no values", key);
	} else if (!bto_sema_ok(item)) {
		return item;
	}
	skd_type_intern_table(&sema->ast->types, sema->ctx, key, item, &made);
	return made;
}

// Check the bracket type '[word; arg]elem' for every word but the images. [vector; N]T is N lanes
// of the scalar T and [matrix; C]V is C columns of the vector V, as in [matrix; 4][vector; 3]f32
// for f32x4x3. The length of an array is '_' for an unsized array where 'unsized' is set or '?'
// where a '{ ... }' gives the length.
SKD_NOINLINE static const SKDType* bto_sema_bracket_type(BTOSema* sema, BTOASTNode* node,
                                                         SKDBool unsized)
{
	const BTOBracket word = (BTOBracket)node->op;
	BTOASTNode* const arg = bto_ast_child(node, 0);
	BTOASTNode* const elem = bto_ast_child(node, 1);
	const SKDBool open = arg->kind == BTO_AST_PLACEHOLDER;
	if (word == BTO_BRACKET_TABLE) {
		return bto_sema_table_type(sema, node);
	} else if (open && arg->op == BTO_TOKEN_QUESTION) {
		return bto_sema_error(sema, node,
			"'[array; ?]' takes its length from the '{{ ... }}' it is declared with");
	} else if (open && word == BTO_BRACKET_ARRAY && !unsized) {
		return bto_sema_error(sema, node, "an unsized array can only be a "
			"'[[storage(n)]]' parameter, behind '&storage', or the last field of a heap struct");
	}
	const SKDArg count = open
		? bto_sema_count(sema, 0)
		: bto_sema_check_count(sema, arg, bto_affine_bracket_slot(word));
	const SKDType* const inner = word == BTO_BRACKET_ARRAY
		? bto_sema_array(sema, elem, count)
		: bto_sema_type(sema, elem);
	if (word == BTO_BRACKET_ARRAY) {
		return inner;
	} else if (word == BTO_BRACKET_LAYER
	        && (inner->kind != SKD_TYPE_KIND_IMAGE || skd_type_is_layered(inner)))
	{
		return bto_sema_error(sema, elem,
			"layers are images, textures, or sampled textures, not '{}'", inner);
	} else if (word == BTO_BRACKET_LAYER && skd_type_as_image(inner)->dimensions == 3) {
		return bto_sema_error(sema, elem, "a layered image has 1 or 2 dimensions, or 6 for a cube");
	} else if (word == BTO_BRACKET_LAYER) {
		return bto_sema_layered(sema, inner, count, true);
	} else if (word == BTO_BRACKET_MATRIX
	        && (inner->kind != SKD_TYPE_KIND_VECTOR
	         || !bto_sema_scalar_like(skd_type_member(inner, 0), SKD_KINDS_FLOAT)))
	{
		return bto_sema_error(sema, elem, "a matrix's columns are vectors of floats, not '{}'", inner);
	} else if (word == BTO_BRACKET_VECTOR && !bto_sema_scalar_like(inner, SKD_KINDS_ANY)) {
		return bto_sema_error(sema, elem, "a vector's lanes are scalars, not '{}'", inner);
	}
	const SKDTypeKind kind = word == BTO_BRACKET_MATRIX ? SKD_TYPE_KIND_MATRIX : SKD_TYPE_KIND_VECTOR;
	return bto_sema_repeat(sema, kind, inner, count);
}

SKD_NOINLINE static const SKDType* bto_sema_tuple_type(BTOSema* sema, BTOASTNode* node) {
	const SKDLength count = node->count;
	SKDArena* const scratch = skd_acquire_scratch(sema->ctx);
	const SKDType** const elems = BTO_SEMA_TEMP(sema, scratch, const SKDType*, count + 1);
	bto_sema_types(sema, node, false, elems);
	const SKDType* const type = bto_sema_intern_tuple(sema, elems, count);
	bto_sema_release(sema, scratch);
	return type;
}

SKD_NOINLINE static const SKDType* bto_sema_ref_type(BTOSema* sema, BTOASTNode* node) {
	BTOASTNode* const ref = bto_ast_child(node, 0);
	const SKDType* const space = bto_sema_named_space(sema, ref);
	const SKDBool storage = space->kind == SKD_TYPE_KIND_SPACE
	                     && skd_type_as_space(space)->space == SKD_SPACE_STORAGE;
	bto_sema_mark(sema, BTO_SEMA_UNSIZED, storage);
	bto_sema_annotate(sema, ref, bto_sema_plain_type(sema, bto_ast_child(ref, 0)));
	return bto_sema_reference_type(sema, ref->resolved, space);
}

SKD_NOINLINE static const SKDType* bto_sema_signature_type(BTOSema* sema, BTOASTNode* node) {
	const SKDLength count = bto_ast_param_count(node);
	const BTOASTNode* const with = bto_ast_with(node);
	const SKDLength listed = with ? with->count : 0;
	SKDArena* const scratch = skd_acquire_scratch(sema->ctx);
	const SKDType** const types = BTO_SEMA_TEMP(sema, scratch, const SKDType*, count + 1 + listed);
	SKDSigSpec spec = {
		SKD_NULLPTR, skd_agg(SKDTypes){ types + 1, count + listed },
		skd_agg(SKDArgs){ SKD_NULLPTR, 0 }, 0, 0, (SKDUint8)listed, node->op == BTO_TOKEN_CONST
	};
	const SKDType* result = bto_sema_signature(sema, node, count, types, &spec, false);
	if (bto_sema_contexts(sema, (BTOASTNode*)with, SKD_IR_STAGE_NONE, spec.constant,
	                      types + count + 1) != listed)
	{
		result = &SKD_TYPE_POISON;
	}
	const SKDType* const type = bto_sema_ok(result) ? bto_sema_intern_signature(sema, &spec) : result;
	bto_sema_release(sema, scratch);
	return type;
}

SKD_NOINLINE static const SKDType* bto_sema_misplaced_space(BTOSema* sema, BTOASTNode* node) {
	const SKDString name = bto_ast_ref(node)->name;
	const SKDString where = skd_string_equal(name, SKD_STRING("workgroup"))
		? SKD_STRING(" only goes on a 'let', or right after '&'")
		: SKD_STRING(" only goes right after '&'");
	return bto_sema_error(sema, node, "'{}'{}", name, where);
}

static const SKDType* bto_sema_type_of(BTOSema* sema, BTOASTNode* node, SKDBool unsized) {
	if (node->kind == BTO_AST_TYPE_NAME) {
		return bto_sema_applied(sema, node, bto_sema_find_type(sema, node));
	} else if (node->kind == BTO_AST_INSTANCE) {
		return bto_sema_instance_type(sema, node);
	} else if (node->kind == BTO_AST_TYPE_BRACKET && node->op >= BTO_BRACKET_IMAGE) {
		return bto_sema_image_type(sema, node);
	} else if (node->kind == BTO_AST_TYPE_BRACKET) {
		return bto_sema_bracket_type(sema, node, unsized);
	} else if (node->kind == BTO_AST_TYPE_TUPLE) {
		return bto_sema_tuple_type(sema, node);
	} else if (node->kind == BTO_AST_TYPE_REF) {
		return bto_sema_ref_type(sema, node);
	} else if (node->kind == BTO_AST_TYPE_FUNCTION) {
		return bto_sema_signature_type(sema, node);
	} else if (node->kind == BTO_AST_POISON_TYPE) {
		return &SKD_TYPE_POISON;
	} else if (node->kind == BTO_AST_STRUCT) {
		return bto_sema_error(sema, node, "only field types can be structs written in place");
	} else if (node->kind == BTO_AST_TYPE_SPACE) {
		return bto_sema_misplaced_space(sema, node);
	} else {
		return bto_sema_error(sema, node, "this is not a type");
	}
}

// Check that 'type', made at 'node', is within SKD_TYPE_DEPTH and SKD_TYPE_SIZE_LIMIT.
static const SKDType* bto_sema_limit(BTOSema* sema, const BTOASTNode* node, const SKDType* type) {
	const SKDUint32 depth = (SKDUint32)SKD_TYPE_DEPTH;
	const SKDUint32 gibibytes = (SKDUint32)(SKD_TYPE_SIZE_LIMIT >> 30);
	if (skd_type_depth(type) > SKD_TYPE_DEPTH) {
		return bto_sema_error(sema, node, "this type is nested more than {} levels deep", depth);
	} else if (type->size > SKD_TYPE_SIZE_LIMIT) {
		bto_sema_report(sema, node->location[0], "type '{}' is too large", type);
		bto_sema_note(sema, node->location[0], "types cannot be larger than {} GiB", gibibytes);
		return &SKD_TYPE_POISON;
	}
	return type;
}

static const SKDType* bto_sema_type(BTOSema* sema, BTOASTNode* node) {
	const SKDBool unsized = bto_sema_has(sema, BTO_SEMA_UNSIZED);
	bto_sema_mark(sema, BTO_SEMA_UNSIZED, false);
	// A type node already resolved to poison was reported the first time it was checked.
	if (node->resolved == &SKD_TYPE_POISON) {
		return node->resolved;
	}
	const SKDType* const type = bto_sema_nested(sema, node, bto_sema_type_of(sema, node, unsized));
	return bto_sema_annotate(sema, node, bto_sema_limit(sema, node, type));
}

static SKDBool bto_sema_find_name(BTOSema* sema, const SKDType* type, SKDString name,
                                  SKDLength* idx)
{
	const SKDLength count = skd_type_name_count(type);
	SKDLength first = 0;
	if (count == 0 || !bto_sema_find_member(sema, type, skd_type_name(type, 0), &first)) {
		for (SKDLength n = count, i = 0; i < n; i++) {
			bto_sema_add_member(sema, type, skd_type_name(type, i), i);
		}
	}
	return bto_sema_find_member(sema, type, name, idx);
}

#define bto_sema_declare_member(sema, owner, node, from, idx, what) \
	bto_sema_declare_member_((sema), (owner), (node), (from), (idx), SKD_STRING(what))

static const SKDType* bto_sema_declare_member_(BTOSema* sema, const BTOASTNode* owner,
                                               const BTOASTNode* node, const BTOASTNode* from,
                                               SKDLength idx, SKDString what)
{
	const SKDString name = bto_ast_ref(node)->name;
	SKDLength existing = 0;
	if (skd_string_length(name) == 0) {
		return &SKD_TYPE_VOID;
	} else if (!bto_sema_find_member(sema, owner, name, &existing)) {
		bto_sema_add_member(sema, owner, name, idx);
		return &SKD_TYPE_VOID;
	} else if (from == node) {
		return bto_sema_error(sema, node, "{} '{}' is already declared", what, name);
	}
	const SKDType* const spread = bto_ast_expr(from)->type->resolved;
	return bto_sema_error(sema, from, "{} '{}' from '...{}' is already declared", what, name, spread);
}

SKD_NOINLINE static const SKDType* bto_sema_include(BTOSema* sema, BTOASTNode* node) {
	SKDLength n_fields = 0;
	SKDBool spread = false;
	BTOASTNode* fields = SKD_NULLPTR;
	for (SKDLength n = bto_ast_param_count(node), i = 0; i < n; i++) {
		BTOASTNode* const child = bto_ast_child(node, i);
		if (child->kind != BTO_AST_SPREAD) {
			n_fields++;
			continue;
		}
		BTOASTNode* const source = bto_ast_expr(child)->type;
		const SKDType* const type = bto_sema_type(sema, source);
		bto_sema_propagate(type);
		const BTOASTNode* const included = bto_ast_struct_of(source);
		if (!included) {
			return bto_sema_error(sema, source, "a struct can only include a struct, not '{}'", type);
		}
		n_fields += skd_slice_length(bto_ast_fields(included));
		spread = true;
	}
	if (spread) {
		const SKDLocation at = node->location[0];
		bto_ast_new(sema->ctx, sema->ast, BTO_AST_FIELDS, at, SKD_NULLPTR, 0, n_fields, &fields);
	}
	n_fields = 0;
	for (SKDLength n = bto_ast_param_count(node), i = 0; i < n; i++) {
		BTOASTNode* const child = bto_ast_child(node, i);
		BTOASTNodes items = { skd_slice_data(bto_ast_children(node)) + i, 1 };
		if (child->kind == BTO_AST_SPREAD) {
			items = bto_ast_fields(bto_ast_struct_of(bto_ast_expr(child)->type));
		}
		for skd_slice_enumerate(j, items) {
			bto_sema_declare_member(sema, node, skd_slice_load(items, j), child, n_fields + j, "field");
		}
		if (fields) {
			BTOASTNode** const slots = bto_ast_slots(fields) + n_fields;
			skd_memory_copy(slots, skd_slice_data(items), sizeof(BTOASTNode*) * skd_slice_length(items));
		}
		n_fields += skd_slice_length(items);
	}
	if (fields) {
		fields->count = n_fields;
		bto_ast_expr(node)->target = fields;
	}
	return &SKD_TYPE_VOID;
}

static const BTOSemaAttr BTO_SEMA_ATTRS[] = {
#define BTO(name, text, subjects, stage, minimum, maximum, first, rest) \
	{ subjects, SKD_IR_STAGE_##stage, minimum, maximum, BTO_SEMA_TYPE_##first, BTO_SEMA_TYPE_##rest },
#include "tab/attribute.inl"
};

static SKDBool bto_sema_find_attr(const BTOASTNode* attr, BTOSemaAttr* definition) {
	const SKDUint32 found = bto_ast_ref(attr)->index;
	const SKDIRBuiltin builtin = (SKDIRBuiltin)(found - BTO_ATTR_BUILTINS);
	if (found < BTO_ATTR_BUILTINS) {
		*definition = BTO_SEMA_ATTRS[found];
		return true;
	} else if (found == BTO_ATTR_UNKNOWN) {
		return false;
	}
	const BTOSemaAttr binding = {
		BTO_AST_ON_FIELD, SKD_IR_STAGE_NONE, 0, builtin == SKD_IR_BUILTIN_DEPTH, BTO_SEMA_TYPE_DEPTH,
		BTO_SEMA_TYPE_NONE
	};
	*definition = binding;
	return true;
}

static SKDUint8 bto_sema_subject(const BTOASTNode* node) {
	const SKDUint8 subjects = BTO_AST_KINDS[node->kind].subjects;
	return subjects == BTO_AST_ON_FN && bto_ast_stage(node) != SKD_IR_STAGE_NONE
		? (SKDUint8)BTO_AST_ON_ENTRY
		: subjects;
}

static SKDBool bto_sema_has_kind(BTOASTNodes items, BTOASTKind kind) {
	for skd_slice_each(BTOASTNode* const, item, items) {
		if ((*item)->kind == kind) {
			return true;
		}
	}
	return false;
}

static const SKDType* bto_sema_check_arity(BTOSema* sema, const BTOASTNode* attr,
                                           const BTOSemaAttr* definition, SKDLength n_args)
{
	const SKDString name = bto_ast_text(attr);
	if (definition->maximum == 0 && n_args != 0) {
		return bto_sema_error(sema, attr, "'{}' is not a parameterized attribute", name);
	} else if (definition->minimum == definition->maximum && n_args != definition->minimum) {
		return bto_sema_report_amount(sema, attr, SKD_NULLPTR, name, SKD_STRING("requires"),
			definition->minimum, SKD_STRING("argument"), n_args);
	} else if (n_args < definition->minimum || n_args > definition->maximum) {
		return bto_sema_error(sema, attr, "'{}' requires {} to {} arguments, not {}", name,
			(SKDUint64)definition->minimum, (SKDUint64)definition->maximum, (SKDUint64)n_args);
	}
	return &SKD_TYPE_VOID;
}

static const SKDType* bto_sema_attr_want(BTOSema* sema, const BTOSemaAttr* definition) {
	const SKDType* parts[2] = { sema->types[definition->first], sema->types[definition->rest] };
	return definition->maximum < 2 || parts[0] == parts[1]
		? parts[0]
		: bto_sema_intern_tuple(sema, parts, 2);
}

// Check the arguments of the attributes of 'node' and of its fields.
SKD_NOINLINE static void bto_sema_check_attr_args(BTOSema* sema, const BTOASTNode* node) {
	const SKDUint8 subject = bto_sema_subject(node);
	const BTOASTNodes attrs = bto_ast_attrs(node);
	if (!bto_sema_nest(sema, node)) {
		return;
	}
	for (SKDLength n = node->kind == BTO_AST_STRUCT ? node->count : 0, i = 0; i < n; i++) {
		const BTOASTNode* const field = bto_ast_child(node, i);
		if (field->kind == BTO_AST_FIELD) {
			bto_sema_check_attr_args(sema, field);
		}
	}
	for skd_slice_each(BTOASTNode* const, elem, attrs) {
		BTOASTNode* const attr = *elem;
		const SKDLength n_items = attr->count;
		const SKDBool spreads = bto_sema_has_kind(bto_ast_children(attr), BTO_AST_SPREAD);
		BTOSemaAttr definition = BTO_SEMA_ATTRS[0];
		if (attr->kind == BTO_AST_POISON_DECL || !bto_sema_find_attr(attr, &definition)
		 || !(definition.subjects & subject))
		{
			continue;
		} else if (!spreads && (n_items < definition.minimum || n_items > definition.maximum)) {
			continue;
		}
		const BTOASTNode* failed = SKD_NULLPTR;
		const SKDType* const want = bto_sema_attr_want(sema, &definition);
		const SKDType* result = bto_sema_check_items(sema, attr, 0, want, true, SKD_NULLPTR);
		SKDLength count = 0;
		if (bto_sema_ok(result)) {
			for bto_ast_each_part(it, attr, 0) {
				const SKDType* const type = it.item != failed
					? bto_sema_check_part(sema, &it, bto_sema_slot(want, it.slot))
					: &SKD_TYPE_POISON;
				failed = bto_sema_ok(type) ? failed : it.item;
				result = bto_sema_join(type, result);
				count++;
			}
		}
		if (spreads && bto_sema_ok(result)) {
			result = bto_sema_check_arity(sema, attr, &definition, count);
		}
		for (SKDLength n = bto_sema_ok(result) ? 0 : n_items, i = 0; i < n; i++) {
			bto_ast_child(attr, i)->constant = SKD_NULLPTR;
		}
	}
	sema->depth--;
}

static const SKDType* bto_sema_report_unsatisfied(BTOSema* sema, const BTOASTNode* clause,
                                                  SKDString name)
{
	return bto_sema_error(sema, clause, "no '{}' satisfies this clause", name);
}

static const SKDType* bto_sema_satisfied(BTOSema* sema, const BTOASTNode* node, const SKDType* type)
{
	const BTOASTNode* const clause = bto_ast_requires(node);
	if (!clause) {
		return type;
	}
	const SKDArgs generics = skd_type_generics(type);
	SKDArena* const scratch = skd_acquire_scratch(sema->ctx);
	const SKDLength n_generics = skd_slice_length(generics);
	BTOAffineSet* const sets = BTO_SEMA_TEMP(sema, scratch, BTOAffineSet, n_generics + 1);
	const SKDType* result = type;
	bto_affine_ranges_of(sema->ctx, type, sets);
	for (SKDLength i = 0; i < n_generics; i++) {
		const SKDType* const param = skd_slice_addr(generics, i)->type;
		if (skd_type_is_const_param(param) && skd_array_length(sets[i].spans) == 0) {
			result = bto_sema_report_unsatisfied(sema, clause, skd_type_as_param(param)->name);
			break;
		}
	}
	bto_sema_release(sema, scratch);
	return result;
}

static SKDUint8 bto_sema_context_input(BTOSema* sema, const BTOASTNode* field) {
	const BTOASTNode* const attr = bto_ast_attr(field, BTO_ATTR_CONTEXT);
	const BTOASTNode* arg = SKD_NULLPTR;
	SKDUint64 number = 0;
	if (!attr || !bto_ast_find_arg_value(attr, 0, 0, &arg, &number)) {
		return 0;
	} else if (number >= SKD_IR_CONTEXT_COUNT) {
		bto_sema_error(sema, arg, "unknown context parameter {}", number);
		return 0;
	}
	const SKDString spelled = skd_ir_context_row((SKDIRContext)number)->type;
	const SKDType* const want = bto_sema_find_builtin(sema, spelled);
	if (bto_sema_ok(field->resolved) && field->resolved != want) {
		bto_sema_report_mismatch(sema, bto_ast_expr(field)->type, want, field->resolved);
		return 0;
	}
	return (SKDUint8)(number + 1);
}

static const SKDType* bto_sema_struct(BTOSema* sema, BTOASTNode* node);

SKD_NOINLINE static const SKDType* bto_sema_placed(BTOSema* sema, const BTOASTNode* node,
                                                   BTOASTNode* field)
{
	BTOASTNode* const written = bto_ast_expr(field)->type;
	const SKDString owner = bto_ast_ref(node)->name;
	const SKDString name = bto_ast_ref(field)->name;
	const SKDLength length = skd_string_length(owner) + 1 + skd_string_length(name);
	SKDMemoryStream memory;
	if (bto_ast_generics(node) || bto_ast_params(node)) {
		return bto_sema_error(sema, written, "generic structs have no structs written in place");
	}
	SKDUint8* const text = SKD_ALLOC_ARRAY(sema->ctx, sema->allocator, SKDUint8, length, false);
	skd_fmt(skd_memory_stream_init(&memory, skd_string_make(text, length)), "{}.{}", owner, name);
	bto_ast_ref(written)->name = skd_string_make(text, length);
	return bto_sema_struct(sema, written);
}

SKD_NOINLINE static void bto_sema_check_feature_field(BTOSema* sema, const BTOASTNode* field,
                                                      SKDBool feature)
{
	const BTOASTNode* const clause = bto_ast_requires(field);
	const BTOASTNodes attrs = bto_ast_attrs(field);
	const SKDType* const type = field->resolved;
	if (!feature && clause) {
		bto_sema_error(sema, clause, "a 'requires' clause cannot go here");
	} else if (!feature) {
		return;
	} else if (field->kind == BTO_AST_SPREAD) {
		bto_sema_error(sema, field, "a feature has no spread fields");
	} else if (field->kind != BTO_AST_FIELD) {
		return;
	} else if (skd_slice_length(attrs) != 0) {
		bto_sema_error(sema, skd_slice_load(attrs, 0), "a feature field has no attributes");
	} else if (bto_sema_scalar_like(type, SKD_KINDS_BOOL)) {
		return;
	} else if (!skd_type_is_key(type)) {
		bto_sema_error(sema, bto_ast_expr(field)->type,
			"expected a bool, an enum, or a domain but found '{}'", type);
	}
}

static SKDLayoutRule bto_sema_layout(BTOSema* sema, const BTOASTNode* node, SKDBool bound) {
	const BTOASTNode* const attr = bto_ast_attr(node, BTO_ATTR_LAYOUT);
	const BTOASTNode* from = SKD_NULLPTR;
	SKDUint64 value = 0;
	if (!attr || !bto_ast_find_arg_value(attr, 0, 0, &from, &value)) {
		return SKD_LAYOUT_NONE;
	} else if (bound) {
		bto_sema_error(sema, attr, "a struct with bindings has no layout");
		return SKD_LAYOUT_NONE;
	}
	return (SKDLayoutRule)value;
}

static void bto_sema_check_laid_out(BTOSema* sema, const BTOASTNode* written, const SKDType* type,
                                    SKDLayoutRule rule)
{
	const SKDType* const leaf = skd_type_unarray(type);
	const SKDString name = BTO_SEMA_LAYOUTS[rule];
	const SKDLocation at = written->location[0];
	if (rule == SKD_LAYOUT_NONE || !bto_sema_ok(type)) {
		return;
	} else if (leaf->kind == SKD_TYPE_KIND_STRUCT && skd_type_layout(leaf) != rule) {
		bto_sema_error(sema, written, "expected a '.{}' struct but found '{}'", name, leaf);
		bto_sema_help(sema, at, "give '{}' '[[layout(.{})]]'", leaf, name);
	} else if (!skd_layout_fits(type, rule)) {
		const SKDBool columns = leaf->kind == SKD_TYPE_KIND_MATRIX && !skd_layout_fits(leaf, rule);
		const SKDString part = columns ? SKD_STRING("column") : SKD_STRING("element");
		bto_sema_error(sema, written, "'.{}' pads each {} of '{}' to 16 bytes", name, part, type);
		bto_sema_help(sema, at, "use an array of a struct with '[[layout(.{})]]'", name);
	}
}

static void bto_sema_check_instance(BTOSema* sema, const BTOASTNode* node, const SKDType* instance)
{
	for skd_slice_each(const SKDTypeField, field, skd_type_fields(instance)) {
		bto_sema_check_laid_out(sema, node, field->type, skd_type_layout(instance));
	}
}

static SKDBool bto_sema_has_binding(BTOASTNodes fields) {
	for skd_slice_each(BTOASTNode* const, field, fields) {
		if (bto_ast_bind(*field) != SKD_IR_BIND_NONE) {
			return true;
		}
	}
	return false;
}

static void bto_sema_check_buffer(BTOSema* sema, const BTOASTNode* field) {
	const SKDLayoutRule layout = skd_ir_bind_row(bto_ast_bind(field))->layout;
	const BTOASTNode* const written = bto_ast_expr(field)->type;
	const SKDType* const leaf = skd_type_unarray(field->resolved);
	const SKDString name = BTO_SEMA_LAYOUTS[layout];
	if (layout == SKD_LAYOUT_NONE || bto_ast_attr(field, BTO_ATTR_HEAP) || !bto_sema_ok(leaf)) {
		return;
	} else if (leaf->kind == SKD_TYPE_KIND_STRUCT && skd_type_layout(leaf) == SKD_LAYOUT_NONE) {
		const SKDLocation at = written->location[0];
		bto_sema_error(sema, written, "'{}' has no layout", leaf);
		bto_sema_help(sema, at, "give '{}' a layout, as in '[[layout(.{})]]'", leaf, name);
	}
}

SKD_NOINLINE static const SKDType* bto_sema_struct_type(BTOSema* sema, BTOASTNode* node,
                                                        SKDArena* scratch, const SKDType** types,
                                                        SKDString* names, SKDArgs args,
                                                        const SKDType* result, SKDBool bound)
{
	const BTOASTNodes fields = bto_ast_fields(node);
	const SKDLength count = skd_slice_length(fields);
	const BTOASTNode* const operand = bto_ast_attr(node, BTO_ATTR_OPERAND);
	const SKDBool feature = node->op == BTO_TOKEN_FEATURE;
	SKDUint8* const inputs = BTO_SEMA_TEMP(sema, scratch, SKDUint8, count + 1);
	const SKDType* structure = SKD_NULLPTR;
	bto_sema_check_attr_args(sema, node);
	SKDBool has_inputs = false;
	for (SKDLength n = count, i = 0; i < n; i++) {
		inputs[i] = bto_sema_context_input(sema, skd_slice_load(fields, i));
		has_inputs = has_inputs || inputs[i] != 0;
	}
	const SKDLayoutRule rule = bto_sema_layout(sema, node, bound);
	for skd_slice_each(BTOASTNode* const, field, fields) {
		bto_sema_check_laid_out(sema, bto_ast_expr(*field)->type, (*field)->resolved, rule);
		if (bound) {
			bto_sema_check_buffer(sema, *field);
		}
	}
	const SKDConst* const bit = operand ? bto_ast_child(operand, 0)->constant : SKD_NULLPTR;
	const SKDStructSpec spec = {
		bto_ast_ref(node)->name, skd_agg(SKDTypes){ types, count }, names,
		has_inputs ? inputs : SKD_NULLPTR, args,
		(SKDUint16)(bit ? *skd_slice_data(bit->values) : 0),
		(SKDUint8)((bound ? SKD_STRUCT_BOUND : 0) | (feature ? SKD_STRUCT_FEATURE : 0)), rule
	};
	if (!bto_sema_ok(result)) {
		structure = result;
	} else if (skd_slice_length(args) != 0) {
		structure = &SKD_TYPE_POISON;
		if (bto_sema_types_ok(types, count) && bto_sema_args_ok(args)) {
			skd_type_make_struct(&sema->ast->types, sema->ctx, sema->allocator, &spec, &structure);
			structure = bto_sema_satisfied(sema, node, structure);
		}
	} else {
		skd_type_make_struct(SKD_NULLPTR, sema->ctx, sema->allocator, &spec, &structure);
	}
	bto_sema_release(sema, scratch);
	if (!bto_sema_ok(bto_sema_limit(sema, node, structure))) {
		return &SKD_TYPE_POISON;
	} else if (!bound && skd_type_is_runtime_sized(structure) && !skd_type_heap(structure)
	        && bto_sema_intact(structure))
	{
		const BTOASTNode* const written = bto_ast_expr(skd_slice_load(fields, count - 1))->type;
		bto_sema_error(sema, written, "only a heap struct can end in an unsized array");
	}
	return structure;
}

static const SKDType* bto_sema_struct(BTOSema* sema, BTOASTNode* node) {
	const SKDType* const included = bto_sema_include(sema, node);
	bto_sema_propagate(included);
	const BTOASTNodes fields = bto_ast_fields(node);
	const SKDLength count = skd_slice_length(fields);
	const BTOASTNode* const params = bto_ast_params(node);
	const BTOASTNode* const owner = sema->body.owner;
	const SKDLength scopes = skd_vec_length(sema->scopes);
	const SKDBool feature = node->op == BTO_TOKEN_FEATURE;
	if (feature && (params || bto_ast_generics(node) || bto_ast_requires(node))) {
		return bto_sema_error(sema, node, "a feature has no parameters");
	}
	const SKDBool bound = bto_sema_has_binding(fields);
	if (feature && bound) {
		return bto_sema_error(sema, node, "a feature has no bindings");
	} else if (!bto_sema_nest(sema, node)) {
		return node->resolved;
	}
	SKDArena* const scratch = skd_acquire_scratch(sema->ctx);
	const SKDType** const types = BTO_SEMA_TEMP(sema, scratch, const SKDType*, count + 1);
	SKDString* const names = BTO_SEMA_TEMP(sema, scratch, SKDString, count);
	SKDArgs args;
	const SKDType* const result = bto_sema_generic_params(sema, node, &SKD_TYPE_VOID, scratch, &args);
	for (SKDLength n = params ? params->count : 0, i = 0; i < n; i++) {
		BTOASTNode* const param = bto_ast_child(params, i);
		if (bto_ast_is_const_param(param)) {
			bto_sema_declare_value(sema, param);
		}
	}
	for (SKDLength n = count, i = 0; i < n; i++) {
		BTOASTNode* const field = skd_slice_load(fields, i);
		const SKDBool storage = bto_ast_bind(field) == SKD_IR_BIND_STORAGE;
		const BTOASTNode* const heap = bto_ast_attr(field, BTO_ATTR_HEAP);
		BTOASTNode* const written = bto_ast_expr(field)->type;
		bto_sema_mark(sema, BTO_SEMA_UNSIZED, bound ? storage || heap : i + 1 == n);
		bto_sema_annotate(sema, field, written && written->kind == BTO_AST_STRUCT
			? bto_sema_placed(sema, node, field)
			: bto_sema_plain_type(sema, written));
		types[i] = field->resolved;
		names[i] = bto_ast_ref(field)->name;
		bto_sema_check_feature_field(sema, field, feature);
		const BTOASTNode* const invariant = bto_ast_attr(field, BTO_ATTR_INVARIANT);
		if (!bound && invariant) {
			bto_sema_error(sema, invariant,
				"'invariant' is only allowed on outputs of a '.Vertex' entry point");
		}
		const BTOASTNode* const format = bto_ast_attr(field, BTO_ATTR_FORMAT);
		if (!bound && format) {
			bto_sema_error(sema, format, "'format' is only allowed on an 'image' binding");
		}
		if (!bound && i + 1 != n && skd_type_is_runtime_sized(field->resolved)) {
			bto_sema_error(sema, written,
				"'{}' ends in an unsized array and can only be the last field", field->resolved);
		}
	}
	sema->body.owner = owner;
	bto_sema_pop_scopes(sema, scopes);
	sema->depth--;
	return bto_sema_struct_type(sema, node, scratch, types, names, args, result, bound);
}

static SKDUint64 bto_sema_domain_top(SKDScalarType scalar) {
	const SKDUint64 top = scalar.bits == 64 ? ~0ull : (1ull << scalar.bits) - 1;
	return scalar.kind == SKD_SCALAR_KIND_SINT ? top >> 1 : top;
}

static const SKDType* bto_sema_enumerator_value(BTOSema* sema, const BTOASTNode* node,
                                                SKDLength index, const SKDType* underlying,
                                                SKDBool full, SKDSint64* next)
{
	const BTOASTNode* const enumerator = bto_ast_child(node, index);
	if (enumerator->kind == BTO_AST_POISON_DECL) {
		return &SKD_TYPE_POISON;
	}
	const SKDType* const member =
		bto_sema_declare_member(sema, node, enumerator, enumerator, index, "enumerator");
	bto_sema_propagate(member);
	if (enumerator->count != 0) {
		BTOASTNode* const number = bto_ast_child(enumerator, 0);
		const SKDType* const constant = bto_sema_constant(sema, number, underlying);
		bto_sema_propagate(constant);
		*next = (SKDSint64)*skd_slice_data(number->constant->values);
		return constant;
	} else if (full) {
		const SKDString name = bto_ast_ref(enumerator)->name;
		return bto_sema_error(sema, enumerator, "enumerator '{}' does not fit in '{}'", name,
			underlying);
	}
	return member;
}

SKD_NOINLINE static const SKDType* bto_sema_enum(BTOSema* sema, BTOASTNode* node) {
	const SKDLength count = node->count;
	SKDArena* const scratch = skd_acquire_scratch(sema->ctx);
	SKDEnumerator* const enums = BTO_SEMA_TEMP(sema, scratch, SKDEnumerator, count);
	const SKDType* enumeration = SKD_NULLPTR;
	BTOASTNode* const written = bto_ast_expr(node)->type;
	const SKDType* const type = written ? bto_sema_type(sema, written) : &SKD_TYPE_I32;
	const SKDType* underlying = bto_sema_scalar_like(type, SKD_KINDS_INT)
		? type
		: bto_sema_error(sema, written, "an enum is a signed or unsigned integer type, not '{}'", type);
	const SKDUint64 most = bto_sema_domain_top(skd_type_scalar_of(underlying));
	const SKDType* result = underlying;
	SKDSint64 next = 0;
	SKDBool full = false;
	for (SKDLength i = 0; i < count; i++) {
		const SKDType* const checked =
			bto_sema_enumerator_value(sema, node, i, underlying, full, &next);
		result = bto_sema_join(result, checked);
		enums[i].name = bto_ast_ref(bto_ast_child(node, i))->name;
		enums[i].value = next;
		full = (SKDUint64)next == most;
		next = (SKDSint64)((SKDUint64)next + 1);
	}
	if (!bto_sema_ok(result)) {
		bto_sema_release(sema, scratch);
		return result;
	}
	skd_type_make_enum(SKD_NULLPTR, sema->ctx, sema->allocator, bto_ast_ref(node)->name, underlying,
		skd_agg(SKDEnums){ enums, count }, &enumeration);
	bto_sema_release(sema, scratch);
	for (SKDLength i = 0; i < count; i++) {
		bto_sema_annotate(sema, bto_ast_child(node, i), enumeration);
	}
	return enumeration;
}

static SKDScalarKind bto_sema_scalar_kind(BTOSema* sema, const SKDType* type) {
	const BTOSemaVar* const var = bto_sema_var(sema, type);
	return var ? bto_sema_var_kind(var->kinds) : skd_type_scalar_of(type).kind;
}

static SKDBool bto_sema_domain_negative(BTOSema* sema, BTOASTNode* bound) {
	if (!bto_sema_ok(bto_sema_fold(sema, bound))) {
		return false;
	}
	for (SKDLength n = bto_ast_count_parts(bound), i = 0; i < n; i++) {
		const SKDType* const part = bto_ast_part_type(bound, i);
		const SKDSint64 value = (SKDSint64)skd_slice_load(bound->constant->values, i);
		if (bto_sema_scalar_kind(sema, part) == SKD_SCALAR_KIND_SINT && value < 0) {
			return true;
		}
	}
	return false;
}

static const SKDType* bto_sema_check_range_order(BTOSema* sema, const BTOASTNode* range,
                                                 SKDScalarType scalar, SKDUint64 low,
                                                 SKDUint64 high)
{
	const SKDSint32 order = skd_type_domain_compare(scalar, low, high);
	if (range->op == BTO_TOKEN_XRANGE && order >= 0) {
		return bto_sema_error(sema, range, "ranges cannot be empty");
	} else if (order > 0) {
		return bto_sema_error(sema, range, "ranges cannot be inverted");
	}
	return &SKD_TYPE_VOID;
}

SKD_NOINLINE static const SKDType* bto_sema_domain_range(BTOSema* sema, const BTOASTPart* part,
                                                         const SKDType* type, SKDRange* range)
{
	BTOASTNode* const item = part->item;
	const SKDScalarType scalar = skd_type_as_scalar(type)->scalar;
	const SKDBool real = scalar.kind == SKD_SCALAR_KIND_FLOAT;
	const SKDBool span = item->kind == BTO_AST_RANGE;
	BTOASTNode* const first = span ? bto_ast_child(item, 0) : item;
	if (span && real) {
		return bto_sema_error(sema, item, "a domain of floats lists single values");
	}
	const SKDType* const checked = item->kind == BTO_AST_SPREAD
		? bto_sema_check_part(sema, part, type)
		: bto_sema_constant(sema, first, type);
	if (!bto_sema_ok(checked)) {
		return &SKD_TYPE_POISON;
	}
	range->low = span ? *skd_slice_data(first->constant->values) : *bto_ast_part_values(part);
	range->high = span && item->op == BTO_TOKEN_DDOT ? bto_sema_domain_top(scalar) : range->low;
	if (real && skd_f32_is_nan((SKDUint32)range->low)) {
		return bto_sema_error(sema, item, "NaN is not a value of a domain");
	} else if (real) {
		range->low = skd_f32_from_bits((SKDUint32)range->low) == 0.0f ? 0 : range->low;
		range->high = range->low;
		return type;
	} else if (!span || item->count == 1) {
		return type;
	} else if (!bto_sema_ok(bto_sema_constant(sema, bto_ast_child(item, 1), type))) {
		return &SKD_TYPE_POISON;
	}
	range->high = *skd_slice_data(bto_ast_child(item, 1)->constant->values);
	const SKDUint64 low = range->low;
	const SKDUint64 high = range->high;
	const SKDType* const order = bto_sema_check_range_order(sema, item, scalar, low, high);
	range->high -= item->op == BTO_TOKEN_XRANGE;
	return bto_sema_join(order, type);
}

static SKDSint32 bto_sema_range_compare(const void* udata, const void* a, const void* b) {
	const SKDScalarType scalar = *(const SKDScalarType*)udata;
	return skd_type_domain_compare(scalar, ((const SKDRange*)a)->low, ((const SKDRange*)b)->low);
}

static SKDLength bto_sema_domain_merge(SKDScalarType scalar, SKDRange* ranges, SKDRange* spare,
                                       SKDLength count)
{
	const SKDUint64 top = bto_sema_domain_top(scalar);
	SKDLength n_merged = 1;
	skd_sort(ranges, spare, count, sizeof *ranges, bto_sema_range_compare, &scalar);
	for (SKDLength i = 1; i < count; i++) {
		SKDRange* const last = &ranges[n_merged - 1];
		const SKDBool touches = scalar.kind != SKD_SCALAR_KIND_FLOAT && last->high != top
		                     && last->high + 1 == ranges[i].low;
		if (skd_type_domain_compare(scalar, last->high, ranges[i].low) < 0 && !touches) {
			ranges[n_merged++] = ranges[i];
		} else if (skd_type_domain_compare(scalar, last->high, ranges[i].high) < 0) {
			last->high = ranges[i].high;
		}
	}
	return count ? n_merged : 0;
}

static const SKDType* bto_sema_domain_number(BTOSema* sema, const BTOASTNode* bound,
                                             const SKDType* part)
{
	if (bto_sema_scalar_like(part, SKD_KINDS_NUMBER)
	 || (bto_sema_var(sema, part) && bto_sema_constrain(sema, part, SKD_KINDS_NUMBER)))
	{
		return part;
	}
	const SKDType* const shown = bto_sema_default_var(sema, part);
	return bto_sema_ok(shown)
		? bto_sema_error(sema, bound, "a domain can only be of integer or floating-point type")
		: shown;
}

static const SKDType* bto_sema_domain_bound(BTOSema* sema, BTOASTNode* bound, const SKDType* want,
                                            SKDBool* real, SKDBool* negative)
{
	const SKDType* const have = bound->kind == BTO_AST_SPREAD
		? bto_sema_constant(sema, bound, want)
		: bto_sema_constant_expression(sema, bound, want);
	bto_sema_propagate(have);
	for (SKDLength n = bto_ast_count_parts(bound), i = 0; i < n; i++) {
		const SKDType* const part = bto_sema_domain_number(sema, bound, bto_ast_part_type(bound, i));
		if (!bto_sema_ok(part)) {
			return part;
		}
		*real = *real || bto_sema_scalar_kind(sema, part) == SKD_SCALAR_KIND_FLOAT;
	}
	*negative = *negative || bto_sema_domain_negative(sema, bound);
	return have;
}

static const SKDType* bto_sema_domain_item(BTOSema* sema, BTOASTNode* item, const SKDType* want,
                                           SKDBool* real, SKDBool* negative)
{
	if (item->kind != BTO_AST_RANGE) {
		return bto_sema_domain_bound(sema, item, want, real, negative);
	}
	const SKDType* have = &SKD_TYPE_VOID;
	for (SKDLength n = item->count, i = 0; i < n && bto_sema_ok(have); i++) {
		have = bto_sema_domain_bound(sema, bto_ast_child(item, i), want, real, negative);
	}
	return bto_sema_annotate(sema, item, have);
}

SKD_NOINLINE static const SKDType* bto_sema_domain(BTOSema* sema, BTOASTNode* node) {
	BTOASTNode* const written = bto_ast_expr(node)->type;
	const SKDType* const type = written ? bto_sema_type(sema, written) : SKD_NULLPTR;
	const SKDType* underlying = type;
	const SKDType* result = &SKD_TYPE_POISON;
	SKDBool real = false;
	SKDBool negative = false;
	SKDLength n_values = 0;
	if (written && !bto_sema_ok(type)) {
		return type;
	} else if (written && !bto_sema_scalar_like(type, SKD_KINDS_NUMBER)) {
		return bto_sema_error(sema, written, "a domain can only be of integer or floating-point type");
	}
	for (SKDLength n = node->count, i = 0; i < n; i++) {
		BTOASTNode* const item = bto_ast_child(node, i);
		const SKDType* const have = bto_sema_domain_item(sema, item, type, &real, &negative);
		if (!bto_sema_ok(have)) {
			return have;
		}
		n_values += bto_ast_count_parts(item);
	}
	if (!written) {
		underlying = real
			? &SKD_TYPE_F32
			: (negative ? &SKD_TYPE_I32 : &SKD_TYPE_U32);
	}
	if (n_values == 0) {
		return bto_sema_error(sema, node, "a domain must have at least one value");
	}
	SKDArena* const scratch = skd_acquire_scratch(sema->ctx);
	SKDRange* const ranges = BTO_SEMA_TEMP(sema, scratch, SKDRange, n_values);
	SKDRange* const spare = BTO_SEMA_TEMP(sema, scratch, SKDRange, n_values);
	SKDBool ok = true;
	for bto_ast_each_part(it, node, 0) {
		if (!bto_sema_ok(bto_sema_domain_range(sema, &it, underlying, &ranges[it.slot]))) {
			ok = false;
			break;
		}
	}
	if (ok) {
		const SKDRanges merged = {
			ranges, bto_sema_domain_merge(skd_type_as_scalar(underlying)->scalar, ranges, spare, n_values)
		};
		skd_type_make_domain(SKD_NULLPTR, sema->ctx, sema->allocator, bto_ast_ref(node)->name,
			underlying, merged, &result);
	}
	bto_sema_release(sema, scratch);
	return result;
}

static void bto_sema_print_value(SKDStream* stream, SKDScalarKind kind, SKDUint64 value) {
	if (kind == SKD_SCALAR_KIND_SINT) {
		skd_fmt(stream, "{}", (SKDSint64)value);
	} else if (kind == SKD_SCALAR_KIND_FLOAT) {
		skd_fmt(stream, "{}", skd_f32_from_bits((SKDUint32)value));
	} else {
		skd_fmt(stream, "{}", value);
	}
}

static const SKDType* bto_sema_report_value(BTOSema* sema, const BTOASTNode* node,
                                            SKDScalarKind kind, SKDUint64 value,
                                            const SKDType* type)
{
	SKDUint8 text[32];
	SKDMemoryStream memory;
	SKDStream* const stream = skd_memory_stream_init(&memory, skd_string_make(text, sizeof text));
	bto_sema_print_value(stream, kind, value);
	const SKDString shown = skd_memory_stream_text(&memory);
	return type->kind == SKD_TYPE_KIND_DOMAIN
		? bto_sema_error(sema, node, "{} is not a value of '{}'", shown, type)
		: bto_sema_error(sema, node, "{} does not fit in '{}'", shown, type);
}

static const SKDType* bto_sema_domain_value(BTOSema* sema, BTOASTNode* literal,
                                            const SKDType* domain)
{
	const SKDType* const underlying = skd_type_underlying(domain);
	const SKDType* const folded = bto_sema_nested(sema, literal,
		bto_sema_then(bto_sema_check(sema, literal, underlying, literal->resolved),
			bto_sema_fold(sema, literal)));
	SKDUint64 position = 0;
	bto_sema_propagate(folded);
	const SKDUint64 value = *skd_slice_data(literal->constant->values);
	if (!skd_type_domain_find(domain, value, &position)) {
		return bto_sema_report_value(sema, literal, skd_type_scalar_of(domain).kind, value, domain);
	}
	for (BTOASTNode* part = literal; part; ) {
		bto_sema_annotate(sema, part, domain);
		if (part->constant) {
			part->constant->type = domain;
		}
		part = part->kind == BTO_AST_UNARY ? bto_ast_child(part, 0) : SKD_NULLPTR;
	}
	return domain;
}

static const SKDType* bto_sema_check_part(BTOSema* sema, const BTOASTPart* part,
                                          const SKDType* want)
{
	const SKDType* const have = part->type;
	SKDUint64 position = 0;
	if (!want || want == have) {
		return have;
	} else if (want->kind != SKD_TYPE_KIND_DOMAIN || skd_type_underlying(want) != have) {
		return bto_sema_report_mismatch(sema, part->item, want, have);
	}
	const SKDUint64 value = *bto_ast_part_values(part);
	if (!skd_type_domain_find(want, value, &position)) {
		return bto_sema_report_value(sema, part->item, skd_type_scalar_of(want).kind, value, want);
	}
	return want;
}

static const SKDType* bto_sema_resolve(BTOSema* sema, BTOSemaRef ref) {
	BTOSemaSymbol* const symbol = bto_sema_symbol(sema, ref);
	BTOASTNode* const node = symbol->node;
	if (symbol->state == BTO_SEMA_RESOLVED) {
		return symbol->type;
	} else if (symbol->state == BTO_SEMA_RESOLVING) {
		return bto_sema_error(sema, node, "'{}' depends on itself", bto_ast_ref(node)->name);
	} else if (!bto_sema_nest(sema, node)) {
		symbol->state = BTO_SEMA_RESOLVED;
		symbol->type = &SKD_TYPE_POISON;
		return symbol->type;
	}
	symbol->state = BTO_SEMA_RESOLVING;
	const BTOASTNode* const exported = ref.scope == 0 && skd_string_length(sema->ast->module) != 0
		? bto_ast_attr(node, BTO_ATTR_EXPORT)
		: SKD_NULLPTR;
	const SKDType* type = SKD_NULLPTR;
	if (node->kind == BTO_AST_ALIAS) {
		type = bto_sema_type(sema, bto_ast_expr(node)->type);
	} else if (node->kind == BTO_AST_STRUCT) {
		type = bto_sema_struct(sema, node);
	} else if (node->kind == BTO_AST_ENUM) {
		type = bto_sema_enum(sema, node);
	} else if (node->kind == BTO_AST_DOMAIN) {
		type = bto_sema_domain(sema, node);
	} else {
		type = bto_sema_const(sema, node);
	}
	sema->depth--;
	if (exported && skd_type_is_bound(type)) {
		type = bto_sema_error(sema, exported, "a struct with bindings can't be exported yet");
	}
	BTOSemaSymbol* const resolved = bto_sema_symbol(sema, ref);
	resolved->state = BTO_SEMA_RESOLVED;
	resolved->type = type;
	return bto_sema_annotate(sema, node, type);
}

static const SKDType* bto_sema_value(BTOSema* sema, BTOASTNode* node, const SKDType* want) {
	return bto_sema_default_var(sema, bto_sema_expression(sema, node, want));
}

SKD_NOINLINE static const SKDType* bto_sema_result(BTOSema* sema, BTOASTNode* node) {
	return node->kind == BTO_AST_CALL
		? bto_sema_call(sema, node, BTO_SEMA_ANY_RESULTS)
		: bto_sema_value(sema, node, SKD_NULLPTR);
}

static const SKDType* bto_sema_match_args(BTOSema* sema, const BTOSemaCall* c, const SKDType* owner,
                                          SKDBool complain)
{
	for (SKDLength i = 0; i < c->count; i++) {
		BTOASTNode* const arg = c->args[i].item;
		const SKDType* const param = bto_sema_param_at(owner, i);
		const SKDType* const have = bto_sema_substitute(sema, c->types[i]);
		const SKDBool untyped = bto_sema_var(sema, have);
		const SKDBool fits = untyped ? bto_sema_can_bind(sema, have, param) : have == param;
		const SKDType* type = SKD_NULLPTR;
		if (!complain) {
			type = fits ? param : &SKD_TYPE_POISON;
		} else if (untyped) {
			type = bto_sema_check(sema, arg, param, have);
		} else {
			type = fits ? param : bto_sema_report_mismatch(sema, arg, param, have);
		}
		bto_sema_propagate(type);
	}
	return &SKD_TYPE_VOID;
}

static const SKDType* bto_sema_report_placeholder(BTOSema* sema, const BTOASTNode* arg,
                                                  const SKDType* param)
{
	return bto_sema_error(sema, arg, "expected a value for the 'const' parameter '{}' but found '_'",
		skd_type_as_param(param)->name);
}

static SKDBool bto_sema_is_wanted_count(const BTOSemaWant* want, SKDLength n_results) {
	return want->at_least ? n_results >= want->count : n_results == want->count;
}

static const SKDType* bto_sema_match_overload(BTOSema* sema, const BTOSemaCall* c,
                                              const SKDType* fn, SKDBool complain)
{
	const SKDString name = c->name;
	const SKDLength skip = bto_sema_is_method(c);
	const SKDTypes params = bto_sema_params(fn);
	const SKDType* const result = skd_type_result(fn);
	const SKDLength arity = bto_sema_result_count(result);
	const SKDLength takes = skd_slice_length(params) - skip;
	if (skd_slice_length(params) != c->count) {
		const SKDLength have = c->count - skip;
		return bto_sema_complain(complain, bto_sema_report_amount(sema, c->node, SKD_NULLPTR, name,
			SKD_STRING("requires"), takes, SKD_STRING("argument"), have));
	}
	const SKDType* const matched = bto_sema_match_args(sema, c, fn, complain);
	bto_sema_propagate(matched);
	if (!bto_sema_is_wanted_count(&c->want, arity)) {
		return bto_sema_complain(complain, bto_sema_report_amount(sema, c->node, SKD_NULLPTR, name,
			SKD_STRING("returns"), arity, SKD_STRING("value"), c->want.count));
	}
	for (SKDLength n = c->want.types ? c->want.count : 0, i = 0; i < n; i++) {
		const SKDType* const want = c->want.types[i];
		const SKDType* const elem = bto_sema_elem(result, i);
		if (want && want != elem) {
			return bto_sema_complain(complain, bto_sema_report_mismatch(sema, c->node, want, elem));
		}
	}
	return &SKD_TYPE_VOID;
}

static const SKDType* bto_sema_report_overload(BTOSema* sema, const BTOSemaCall* c,
                                               SKDBool ambiguous)
{
	SKDBufferStream list;
	SKDStream* const stream = skd_acquire_scratch_stream(sema->ctx, &list);
	const SKDString name = c->name;
	SKDString text;
	for (SKDLength i = 0; i < c->count; i++) {
		const SKDString comma = i != 0 ? SKD_STRING(", ") : SKD_STRING("");
		const SKDType* const have = bto_sema_substitute(sema, c->types[i]);
		const BTOSemaVar* const var = bto_sema_var(sema, have);
		if (var && (var->kinds & BTO_SEMA_SELECTOR)) {
			skd_fmt(stream, "{}.{}", comma, bto_ast_ref(bto_sema_var_node(sema, var))->name);
		} else if (var && (var->kinds & BTO_SEMA_OVERLOAD)) {
			skd_fmt(stream, "{}{}", comma, bto_ast_ref(bto_sema_var_node(sema, var))->name);
		} else if (var) {
			skd_fmt(stream, "{}{}", comma, BTO_SEMA_SCALARS[bto_sema_var_kind(var->kinds)].literal);
		} else {
			skd_fmt(stream, "{}{}", comma, have);
		}
	}
	skd_buffer_stream_result(&list, &text);
	const SKDType* const result = ambiguous
		? bto_sema_error(sema, c->node, "call to '{}' is ambiguous for ({}) here", name, text)
		: bto_sema_error(sema, c->node, "no overload of '{}' fits ({}) here", name, text);
	skd_release_scratch_stream(sema->ctx, &list);
	return result;
}

static SKDBool bto_sema_admits(BTOSema* sema, const SKDType* fn, SKDUint32 index, SKDArg arg) {
	const SKDType* const param = skd_slice_addr(skd_type_generics(fn), index)->type;
	const SKDBound bound = (SKDBound)skd_type_as_param(param)->bound;
	const SKDBool has_value = skd_arg_has_value(arg);
	const SKDType* const type = arg.type;
	if (!skd_arg_allows(param, arg)) {
		return false;
	} else if (skd_type_is_fn(param)) {
		return true;
	} else if (skd_type_is_const_param(param) && !skd_type_is_count_param(param)) {
		return (has_value ? type : skd_type_param_type(type)) == skd_type_param_type(param);
	} else if (skd_type_is_const_param(param) && has_value) {
		const SKDSint64 count = (SKDSint64)skd_arg_count(arg);
		const BTOAffineSet have = bto_sema_capped_range(count, count);
		const BTOAffineSet want = bto_affine_range(sema->ctx, fn, index);
		return type == &SKD_TYPE_U32 && bto_affine_within(&have, &want);
	} else if (skd_type_is_const_param(param)) {
		const BTOAffineSet have = bto_sema_param_set(sema, type);
		const BTOAffineSet want = bto_affine_range(sema->ctx, fn, index);
		return skd_type_is_count_param(type) && bto_affine_within(&have, &want);
	} else if (bound != SKD_BOUND_ANY || type->kind == SKD_TYPE_KIND_PARAM) {
		return true;
	} else if (type->kind == SKD_TYPE_KIND_REF || type->kind == SKD_TYPE_KIND_SIG
	        || type->kind == SKD_TYPE_KIND_TUPLE || skd_type_is_bound(type)
	        || skd_type_is_unsized(type))
	{
		return false;
	}
	return bto_sema_has(sema, BTO_SEMA_PRIMITIVE) || !skd_type_has_handles(type);
}

static const SKDType* bto_sema_report_count(BTOSema* sema, const BTOSemaCall* c, const SKDType* fn,
                                            SKDUint32 index, SKDArg bound)
{
	const SKDLocation at = c->node->location[0];
	const SKDType* const generic = skd_slice_addr(skd_type_generics(fn), index)->type;
	const SKDString param = skd_type_as_param(generic)->name;
	const BTOAffineSet want = bto_affine_range(sema->ctx, fn, index);
	BTOSemaBuffer wanted;
	BTOSemaBuffer spelled;
	const SKDString range = bto_sema_print_set(&wanted, &want);
	skd_fmt(bto_sema_stream(&spelled), "'{}' requires '{}' in {}", c->name, param, range);
	const SKDString problem = bto_sema_text(&spelled);
	if (skd_arg_has_value(bound)) {
		const BTOAffine form = bto_affine_exact((SKDSint64)skd_arg_count(bound));
		return bto_sema_prove(sema, at, &form, &want, problem, BTO_SEMA_LISTED);
	}
	const BTOAffineSet have = bto_sema_param_set(sema, bound.type);
	const SKDString name = skd_type_as_param(bound.type)->name;
	return bto_sema_prove_set(sema, at, name, &have, &want, problem, BTO_SEMA_LISTED);
}

static SKDBool bto_sema_pending_equal(const void* udata, SKDUint32 index, const void* key) {
	const BTOSema* const sema = (const BTOSema*)udata;
	const BTOSemaPending* const want = (const BTOSemaPending*)key;
	return index < skd_vec_length(sema->pending) && sema->pending[index].node == want->node
	    && sema->pending[index].fn == want->fn;
}

static void bto_sema_pend(BTOSema* sema, const BTOSemaCall* c, const SKDType* fn,
                          const SKDArg* deduced, SKDLength count)
{
	SKDContext* const ctx = sema->ctx;
	const BTOSemaPending pending = { c->node, c->name, fn, skd_vec_length(sema->pended), count };
	const SKDUint64 key = skd_hash_pointer(skd_hash_pointer(SKD_HASH_SEED, c->node), fn);
	SKDUint32 found = 0;
	if (skd_table_find(&sema->pends, key, bto_sema_pending_equal, sema, &pending, &found)) {
		return;
	}
	for (SKDLength i = 0; i < count; i++) {
		skd_vec_push(ctx, sema->pended, deduced[i]);
	}
	skd_table_insert(ctx, &sema->pends, key, (SKDUint32)skd_vec_length(sema->pending));
	skd_vec_push(ctx, sema->pending, pending);
}

static const SKDType* bto_sema_admit(BTOSema* sema, const BTOSemaCall* c, const SKDType* fn,
                                     SKDBool complain, const SKDArg* deduced, SKDLength count)
{
	const SKDArgs generics = skd_type_generics(fn);
	const SKDString name = c->name;
	for (SKDLength i = 0; i < count; i++) {
		const SKDType* const generic = skd_slice_addr(generics, i)->type;
		const SKDTypeParam* const param = skd_type_as_param(generic);
		const SKDArg bound = deduced[i];
		const SKDBool open = bound.type && !skd_arg_has_value(bound);
		const SKDBool counts = skd_type_is_count_param(generic);
		const BTOASTNode* const in_sig = bto_sema_has(sema, BTO_SEMA_SIGNATURE) && open
		                              && bound.type->kind == SKD_TYPE_KIND_PARAM
			? bto_sema_find_generic(sema, skd_type_as_param(bound.type)->name)
			: SKD_NULLPTR;
		if (bound.type && bto_sema_admits(sema, fn, (SKDUint32)i, bound)) {
			continue;
		} else if (complain && counts && in_sig && in_sig->resolved == bound.type) {
			bto_sema_pend(sema, c, fn, deduced, count);
			continue;
		} else if (!complain) {
			return &SKD_TYPE_POISON;
		} else if (!bound.type) {
			return bto_sema_error(sema, c->node, "cannot infer '{}' of '{}'", param->name, name);
		} else if (counts && skd_arg_allows(generic, bound)) {
			return bto_sema_report_count(sema, c, fn, (SKDUint32)i, bound);
		} else if (skd_type_is_const_param(generic) && skd_arg_allows(generic, bound)) {
			const SKDType* const want = skd_type_param_type(generic);
			const SKDType* const have = open ? skd_type_param_type(bound.type) : bound.type;
			return bto_sema_error(sema, c->node, "expected '{}' for '{}' of '{}' but found '{}'", want,
				param->name, name, have);
		}
		const SKDString want = skd_type_bound_name((SKDBound)param->bound);
		return bto_sema_error(sema, c->node, "expected '{}' for '{}' of '{}' but found '{}'", want,
			param->name, name, &bound);
	}
	return &SKD_TYPE_VOID;
}

static const SKDType* bto_sema_report_deduction(BTOSema* sema, const BTOSemaCall* c,
                                                const SKDType* fn, SKDLength index, SKDArg* deduced)
{
	const SKDArgs generics = skd_type_generics(fn);
	const SKDLength n_generics = skd_slice_length(generics);
	const SKDType* const param = bto_sema_param_at(fn, index);
	const SKDType* const have = c->types[index];
	SKDArena* const scratch = skd_acquire_scratch(sema->ctx);
	const SKDType** const unbound = BTO_SEMA_TEMP(sema, scratch, const SKDType*, n_generics);
	const SKDType* want = SKD_NULLPTR;
	SKDLength n_unbound = 0;
	const SKDLength fixed = fn->kind == SKD_TYPE_KIND_SIG ? skd_type_static_first(fn) : n_generics;
	for (SKDLength i = 0; i < n_generics; i++) {
		if (i < fixed && !deduced[i].type && skd_arg_is_constant(skd_slice_load(generics, i))) {
			unbound[n_unbound++] = skd_slice_addr(generics, i)->type;
		}
		deduced[i] = deduced[i].type ? deduced[i] : skd_slice_load(generics, i);
	}
	skd_type_substitute(&sema->ast->types, sema->ctx, param, deduced, &want);
	if (n_unbound == 0 || want->kind == SKD_TYPE_KIND_POISON) {
		bto_sema_release(sema, scratch);
		return bto_sema_report_mismatch(sema, c->args[index].item, want, have);
	}
	SKDTypes open = skd_agg(SKDTypes){ unbound, n_unbound };
	SKDBufferStream buffer;
	SKDString text;
	SKDStream* const stream = skd_acquire_scratch_stream(sema->ctx, &buffer);
	skd_type_print_open(stream, want, &open);
	skd_buffer_stream_result(&buffer, &text);
	const SKDType* const error =
		bto_sema_error(sema, c->args[index].item, "expected '{}' but found '{}'", text, have);
	skd_release_scratch_stream(sema->ctx, &buffer);
	bto_sema_release(sema, scratch);
	return error;
}

static SKDArg bto_sema_coerced(BTOSema* sema, const SKDType* param, SKDArg arg) {
	const SKDType* const want = skd_type_is_const_param(param)
		? skd_type_param_type(param)
		: SKD_NULLPTR;
	const SKDScalarKind to = want && want->kind == SKD_TYPE_KIND_SCALAR
		? skd_type_as_scalar(want)->scalar.kind
		: SKD_SCALAR_KIND_BOOL;
	const SKDScalarKind from = skd_arg_has_value(arg) && arg.type->kind == SKD_TYPE_KIND_SCALAR
		? skd_type_as_scalar(arg.type)->scalar.kind
		: SKD_SCALAR_KIND_BOOL;
	if (to == SKD_SCALAR_KIND_BOOL || (from != SKD_SCALAR_KIND_SINT && from != SKD_SCALAR_KIND_UINT)
	 || arg.type == want)
	{
		return arg;
	}
	const SKDUint64 value = *skd_slice_data(arg.value);
	const SKDBool negative = from == SKD_SCALAR_KIND_SINT && (SKDSint64)value < 0;
	if (to != SKD_SCALAR_KIND_FLOAT
	 && ((negative && to == SKD_SCALAR_KIND_UINT) || skd_const_normalize(want, value) != value))
	{
		return arg;
	}
	return bto_sema_arg(sema, want, skd_const_number(want, (SKDSint64)value));
}

static SKDLength bto_sema_type_param_count(const SKDType* type) {
	const SKDArgs generics = skd_type_generics(type);
	SKDLength n_params = 0;
	for skd_slice_each(const SKDArg, generic, generics) {
		n_params += skd_type_part_count(generic->type) == 0;
	}
	return n_params;
}

static SKDArg bto_sema_const_arg(BTOSema* sema, const BTOSemaCall* c, SKDLength idx,
                                 const SKDType* param)
{
	const BTOASTPart* const arg = &c->args[idx];
	BTOASTNode* const target = bto_ast_named(arg->item);
	const SKDType* const want = skd_type_param_type(param);
	const SKDBool names_const = target && target->kind == BTO_AST_CONST
	                         && !bto_ast_per_instance(target);
	BTOASTPart source = *arg;
	source.item = arg->item->constant || !names_const ? arg->item : target;
	if (target && (target->kind == BTO_AST_GENERIC || bto_ast_is_const_param(target))
	 && skd_type_is_const_param(target->resolved))
	{
		return skd_arg_of(target->resolved);
	} else if (!source.item->constant) {
		return skd_arg_of(SKD_NULLPTR);
	}
	const SKDArg coerced = bto_sema_coerced(sema, param, bto_ast_part_arg(&source));
	return coerced.type == want ? coerced : skd_arg_of(SKD_NULLPTR);
}

static void bto_sema_deduce_const_args(BTOSema* sema, const BTOSemaCall* c, const SKDType* fn,
                                       SKDArg* deduced, SKDBool symbolic)
{
	const SKDArgs generics = skd_type_generics(fn);
	const SKDLength arity = SKD_MIN(bto_sema_param_count(fn), c->count);
	SKDLength at = skd_type_static_first(fn);
	for (SKDLength i = 0; i < arity; i++) {
		if (!skd_type_is_const_param_at(fn, i)) {
			continue;
		}
		const SKDType* const param = skd_slice_addr(generics, at)->type;
		SKDArg* const slot = &deduced[at++];
		if (slot->type && slot->type != param) {
			continue;
		}
		const SKDArg arg = symbolic ? skd_arg_of(param) : bto_sema_const_arg(sema, c, i, param);
		if (arg.type) {
			*slot = arg;
		}
	}
}

static const SKDType* bto_sema_deduce(BTOSema* sema, const BTOSemaCall* c, const SKDType* fn,
                                      SKDBool complain, SKDArg* deduced)
{
	const SKDType* const result = fn->kind == SKD_TYPE_KIND_SIG ? skd_type_result(fn) : SKD_NULLPTR;
	const SKDLength n_generic_args = skd_slice_length(c->generic_args);
	const SKDArgs generics = skd_type_generics(fn);
	for (SKDLength n = SKD_MIN(n_generic_args, skd_slice_length(generics)), i = 0; i < n; i++) {
		const SKDType* const generic = skd_slice_addr(generics, i)->type;
		deduced[i] = bto_sema_coerced(sema, generic, skd_slice_load(c->generic_args, i));
	}
	const SKDType* const admitted = bto_sema_admit(sema, c, fn, complain, deduced, n_generic_args);
	if (!bto_sema_ok(admitted)) {
		return admitted;
	} else if (fn->kind == SKD_TYPE_KIND_SIG && !bto_sema_has(sema, BTO_SEMA_PRIMITIVE)) {
		bto_sema_deduce_const_args(sema, c, fn, deduced, false);
	}
	for (SKDLength i = 0; i < c->count; i++) {
		const SKDType* const have = bto_sema_substitute(sema, c->types[i]);
		if (!bto_sema_var(sema, have)
		 && !skd_type_deduce(sema->ctx, bto_sema_param_at(fn, i), have, deduced))
		{
			return bto_sema_complain(complain, bto_sema_report_deduction(sema, c, fn, i, deduced));
		}
	}
	const SKDLength n_results = result ? bto_sema_result_count(result) : 0;
	const SKDBool fits = result && c->want.types && bto_sema_is_wanted_count(&c->want, n_results);
	for (SKDLength n = fits ? c->want.count : 0, i = 0; i < n; i++) {
		if (c->want.types[i]) {
			skd_type_deduce(sema->ctx, bto_sema_elem(result, i), c->want.types[i], deduced);
		}
	}
	for (SKDLength i = 0; i < c->count; i++) {
		const SKDType* const param = bto_sema_param_at(fn, i);
		SKDArg* const bound = param->kind == SKD_TYPE_KIND_PARAM
			? &deduced[skd_type_as_param(param)->index]
			: SKD_NULLPTR;
		const BTOSemaVar* const var = bto_sema_var(sema, c->types[i]);
		if (bound && !bound->type && var) {
			const SKDBound allowed = (SKDBound)skd_type_as_param(param)->bound;
			*bound = skd_arg_of(bto_sema_prefer(var->kinds, var->fallback, SKD_NULLPTR, allowed));
		}
	}
	if (fn->kind == SKD_TYPE_KIND_SIG && !bto_sema_has(sema, BTO_SEMA_PRIMITIVE)) {
		bto_sema_deduce_const_args(sema, c, fn, deduced, true);
	}
	return bto_sema_admit(sema, c, fn, complain, deduced, skd_slice_length(generics));
}

static const SKDType* bto_sema_specialized(BTOSema* sema, const BTOSemaCall* c, const SKDType* fn,
                                           SKDBool complain, const SKDType** instance)
{
	const SKDLength n_generics = skd_slice_length(skd_type_generics(fn));
	*instance = fn;
	if (n_generics == 0) {
		return &SKD_TYPE_VOID;
	}
	SKDArena* const scratch = skd_acquire_scratch(sema->ctx);
	SKDArg* const deduced = BTO_SEMA_TEMP(sema, scratch, SKDArg, n_generics);
	const SKDType* result = bto_sema_deduce(sema, c, fn, complain, deduced);
	if (bto_sema_ok(result)) {
		skd_type_substitute(&sema->ast->types, sema->ctx, fn, deduced, instance);
	}
	if (bto_sema_ok(result) && !skd_type_texels_valid(*instance)) {
		result = bto_sema_complain(complain, bto_sema_error(sema, c->node,
			"an image's texels are f32, i32 or u32 in this use of '{}'", c->name));
	}
	bto_sema_release(sema, scratch);
	return result;
}

static const SKDType* bto_sema_specialize(BTOSema* sema, const BTOSemaCall* c, const SKDType* fn,
                                          SKDBool complain, const SKDType** instance)
{
	const SKDLength listed = bto_sema_type_param_count(fn);
	*instance = fn;
	return listed < skd_slice_length(c->generic_args)
		? bto_sema_complain(complain, bto_sema_report_amount(sema, c->node, SKD_NULLPTR, c->name,
			SKD_STRING("has"), listed, SKD_STRING("generic parameter"),
			skd_slice_length(c->generic_args)))
		: bto_sema_specialized(sema, c, fn, complain, instance);
}

static const SKDType* bto_sema_instantiate(BTOSema* sema, const BTOSemaCall* c, const SKDType* fn,
                                           SKDBool primitive, SKDBool complain,
                                           const SKDType** instance)
{
	const SKDBool binds = bto_sema_param_count(fn) == c->count
	                   || bto_sema_type_param_count(fn) < skd_slice_length(c->generic_args);
	const SKDType* result = &SKD_TYPE_VOID;
	*instance = fn;
	bto_sema_mark(sema, BTO_SEMA_PRIMITIVE, primitive);
	if (binds) {
		result = bto_sema_specialize(sema, c, fn, complain, instance);
	}
	bto_sema_mark(sema, BTO_SEMA_PRIMITIVE, false);
	return result;
}

static SKDBool bto_sema_decode_swizzle(SKDUint8 c, SKDUint32* set, SKDUint32* idx) {
	const SKDLength at = skd_char_lane(c);
	*set = at < 8 ? (SKDUint32)(at / 4 + 1) : 0;
	*idx = (SKDUint32)(at & 3);
	return at < 8 || c == '0' || c == '1';
}

static void bto_sema_add_step(BTOSemaPath* path, SKDBool dynamic, SKDUint64 value) {
	const BTOSemaStep step = { value, dynamic };
	const SKDLength length = skd_array_length(path->steps);
	if (length != skd_array_capacity(path->steps)) {
		skd_array_push(path->steps, step);
	} else {
		skd_array_addr(path->steps, length - 1)->dynamic = true;
	}
}

static SKDBool bto_sema_is_access(const BTOASTNode* node) {
	return node->kind == BTO_AST_INDEX || node->kind == BTO_AST_FIELD_EXPR;
}

static void bto_sema_trace_part(const BTOSema* sema, const BTOASTNode* node, BTOSemaPath* path) {
	const BTOASTNode* const base = bto_ast_child(node, 0);
	const SKDType* const type = skd_type_nonref(base->resolved);
	bto_sema_trace_path(sema, base, path);
	if (node->kind == BTO_AST_INDEX) {
		const BTOASTNode* const idx = bto_ast_child(node, 1);
		const BTOASTNode* const target = bto_ast_named(idx);
		const SKDBool fixed = bto_ast_fixed_index(idx);
		const SKDConst* const constant = fixed && target && target->kind == BTO_AST_CONST
			? target->constant
			: SKD_NULLPTR;
		const SKDBool literal = fixed && bto_ast_written_as(idx, BTO_TOKEN_LIT_INT);
		const SKDBool enumerator = fixed && idx->kind == BTO_AST_SELECTOR && idx->resolved
		                        && idx->resolved->kind == SKD_TYPE_KIND_ENUM;
		if (constant && skd_slice_length(constant->values) == 1) {
			bto_sema_add_step(path, false, *skd_slice_data(constant->values));
		} else if (enumerator) {
			const SKDEnums enums = skd_type_enums(idx->resolved);
			const SKDSint64 value = skd_slice_addr(enums, bto_ast_ref(idx)->index)->value;
			bto_sema_add_step(path, false, (SKDUint64)value);
		} else {
			const SKDBool parsed = literal && bto_ast_literal(idx)->fits;
			bto_sema_add_step(path, !parsed, parsed ? bto_ast_literal(idx)->integer : 0);
		}
	} else if (type->kind == SKD_TYPE_KIND_STRUCT) {
		bto_sema_add_step(path, false, bto_ast_ref(node)->index);
	} else {
		// A swizzle component with no lane, such as '0' or '1', is treated as any lane.
		const SKDUint8 component = *skd_slice_data(bto_ast_ref(node)->name);
		SKDUint32 set = 0;
		SKDUint32 lane = 0;
		const SKDBool fixed = bto_sema_decode_swizzle(component, &set, &lane) && set != 0;
		bto_sema_add_step(path, !fixed, lane);
	}
}

static void bto_sema_replay(const BTOSema* sema, BTOSemaTrace trace, BTOSemaPath* path) {
	for (SKDLength i = 0; i < trace.length; i++) {
		const BTOSemaStep step = sema->steps[trace.first + i];
		bto_sema_add_step(path, step.dynamic, step.value);
	}
}

static void bto_sema_trace_path(const BTOSema* sema, const BTOASTNode* node, BTOSemaPath* path) {
	const BTOASTNode* const target = node->kind == BTO_AST_PATTERN ? node : bto_ast_named(node);
	SKDUint32 found = 0;
	if (node->kind == BTO_AST_COMPOUND && skd_type_is_sampled(node->resolved) && node->count == 2) {
		bto_sema_trace_path(sema, bto_ast_child(node, 1), path);
	} else if (node->kind == BTO_AST_INDEX && skd_type_is_handle(node->resolved)) {
		bto_sema_trace_path(sema, bto_ast_child(node, 0), path);
	} else if (node->kind == BTO_AST_REF || node->kind == BTO_AST_DEREF) {
		bto_sema_trace_path(sema, bto_ast_child(node, 0), path);
	} else if (bto_sema_is_access(node)) {
		bto_sema_trace_part(sema, node, path);
	} else if (node->kind != BTO_AST_IDENT && node->kind != BTO_AST_PATTERN) {
		path->base = node;
	} else if (skd_map_find(skd_pointer, &sema->traces, target, &found)) {
		const BTOSemaTrace trace = sema->traces.values[found];
		path->base = trace.base;
		bto_sema_replay(sema, trace, path);
	} else {
		path->base = target;
	}
}

static BTOSemaTrace bto_sema_store_path(BTOSema* sema, const BTOSemaPath* path) {
	const SKDLength first = skd_vec_length(sema->steps);
	const BTOSemaTrace trace = { path->base, first, skd_array_length(path->steps) };
	for skd_array_each(const BTOSemaStep, step, path->steps) {
		skd_vec_push(sema->ctx, sema->steps, *step);
	}
	return trace;
}

static void bto_sema_record_trace(BTOSema* sema, const BTOASTNode* binding, const BTOASTNode* value,
                                  SKDLength idx)
{
	BTOSemaPath path = { SKD_NULLPTR, { { { 0, false } }, 0 } };
	bto_sema_trace_path(sema, value, &path);
	if (value->kind == BTO_AST_PATTERN) {
		bto_sema_add_step(&path, skd_type_nonref(value->resolved)->kind == SKD_TYPE_KIND_TABLE, idx);
	}
	const BTOSemaTrace trace = bto_sema_store_path(sema, &path);
	skd_map_insert(sema->ctx, skd_pointer, &sema->traces, binding, trace);
}

static SKDBool bto_sema_overlap(const BTOSemaPath* a, const BTOSemaPath* b) {
	if (a->base != b->base) {
		return false;
	}
	// Since a dynamic step could be any index and a shorter path covers all of a longer one, paths
	// are only proven apart by two different fixed steps.
	const SKDLength n_steps = SKD_MIN(skd_array_length(a->steps), skd_array_length(b->steps));
	for (SKDLength i = 0; i < n_steps; i++) {
		const BTOSemaStep* const x = skd_array_addr(a->steps, i);
		const BTOSemaStep* const y = skd_array_addr(b->steps, i);
		if (!x->dynamic && !y->dynamic && x->value != y->value) {
			return false;
		}
	}
	return true;
}

SKD_NOINLINE static const SKDType* bto_sema_check_overlap(BTOSema* sema, const BTOSemaCall* c,
                                                          const SKDType* fn)
{
	const SKDTypes params = bto_sema_params(fn);
	SKDArena* const scratch = skd_acquire_scratch(sema->ctx);
	BTOSemaPath* const paths = BTO_SEMA_TEMP(sema, scratch, BTOSemaPath, c->count + 1);
	const SKDType* result = &SKD_TYPE_VOID;
	for (SKDLength i = 0; i < c->count; i++) {
		paths[i].base = SKD_NULLPTR;
		skd_array_init(paths[i].steps);
		if (skd_slice_load(params, i)->kind == SKD_TYPE_KIND_REF) {
			bto_sema_trace_path(sema, c->args[i].item, &paths[i]);
		}
	}
	for (SKDLength i = 0; i < c->count && bto_sema_ok(result); i++) {
		for (SKDLength j = i + 1; paths[i].base && j < c->count; j++) {
			if (paths[j].base && bto_sema_overlap(&paths[i], &paths[j])) {
				result = bto_sema_error(sema, c->args[j].item,
					"this reference may overlap another one given to the same call");
				break;
			}
		}
	}
	bto_sema_release(sema, scratch);
	return result;
}

static const SKDString BTO_SEMA_STAGE_LISTS[] = {
	SKD_STRING_INIT("no"), SKD_STRING_INIT("vertex"), SKD_STRING_INIT("fragment"),
	SKD_STRING_INIT("vertex and fragment"), SKD_STRING_INIT("compute"),
	SKD_STRING_INIT("vertex and compute"), SKD_STRING_INIT("fragment and compute"),
	SKD_STRING_INIT("all")
};

static SKDBool bto_sema_is_entry(SKDIRStage stage) {
	return stage != SKD_IR_STAGE_NONE && stage != SKD_IR_STAGE_COUNT;
}

static SKDUint8 bto_sema_edge_scope(const BTOSemaEdge* edge) {
	return edge->callee ? SKD_MIN(edge->scope, BTO_AST_SCOPE(edge->callee)) : edge->scope;
}

static SKDUint8 bto_sema_edge_stages(const BTOSemaEdge* edge) {
	return edge->callee ? edge->stages & BTO_AST_STAGES(edge->callee) : edge->stages;
}

static void bto_sema_add_edge(BTOSema* sema, const BTOASTNode* site, const BTOASTNode* callee,
                              SKDUint8 scope, SKDUint8 stages)
{
	const BTOSemaEdge edge = { sema->body.function, callee, site, sema->body.scope, scope, stages };
	if (sema->body.function) {
		skd_vec_push(sema->ctx, sema->edges, edge);
	}
}

static SKDString bto_sema_site_name(const BTOSemaEdge* edge, BTOSemaBuffer* buffer) {
	const BTOASTNode* const site = edge->site;
	if (edge->callee) {
		return bto_ast_ref(edge->callee)->name;
	} else if (site->kind == BTO_AST_FIELD_EXPR) {
		const SKDType* const base = skd_type_nonref(bto_ast_child(site, 0)->resolved);
		const SKDString field = skd_type_name(base, bto_ast_ref(site)->index);
		skd_fmt(bto_sema_stream(buffer), "{}.{}", skd_type_nominal_name(base), field);
		return bto_sema_text(buffer);
	} else if (site->kind == BTO_AST_KILL || site->kind == BTO_AST_DEMOTE) {
		return BTO_AST_KINDS[(BTOASTKind)site->kind].text;
	} else if (site->kind == BTO_AST_DECL) {
		return bto_ast_ref(site)->name;
	}
	return bto_token_row(bto_ast_operator(site))->text;
}

static SKDBool bto_sema_operand_type(const SKDType* instance, const BTOASTPart* args,
                                     SKDIRArgOperand operand, SKDIROperandType* type)
{
	type->type = skd_ir_arg_operand_type(instance, operand);
	type->value = operand.mask;
	type->literal = operand.kind == SKD_IR_ARG_MASK || operand.kind == SKD_IR_ARG_TYPE;
	if (type->literal || !skd_type_is_static(instance, operand.param)) {
		return true;
	}
	const BTOASTPart* const arg = &args[operand.param];
	const SKDType* const param = skd_slice_load(skd_type_params(instance), operand.param);
	const SKDUint64* const values = bto_ast_part_values(arg);
	const SKDLength offset = operand.kind == SKD_IR_ARG_FIELD
		? skd_const_offset(param, operand.field)
		: 0;
	type->literal = true;
	type->value = values ? values[offset] : 0;
	return values;
}

static const SKDType* bto_sema_check_operands(BTOSema* sema, const BTOASTNode* call,
                                              const BTOASTNode* fn, SKDBool* decided)
{
	const SKDUint32 opcode = bto_ast_opcode(fn);
	const SKDType* const instance = bto_ast_child(call, 0)->resolved;
	const SKDTypes results = skd_type_results(instance);
	if (opcode == 0) {
		return call->resolved;
	}
	SKDArena* const scratch = skd_acquire_scratch(sema->ctx);
	SKDIRArgOperand* const layout = BTO_SEMA_TEMP(sema, scratch, SKDIRArgOperand, SKD_IR_LIMIT);
	SKDIROperandType* const operands = BTO_SEMA_TEMP(sema, scratch, SKDIROperandType, SKD_IR_LIMIT);
	SKDUint32* const words = BTO_SEMA_TEMP(sema, scratch, SKDUint32, SKD_IR_LIMIT);
	BTOASTPart* const args = BTO_SEMA_TEMP(sema, scratch, BTOASTPart, SKD_IR_LIMIT + 1);
	const SKDLength count = skd_ir_arg_operands(instance, opcode, layout);
	const SKDType* checked = call->resolved;
	for bto_ast_each_arg(it, call) {
		args[it.slot] = it;
	}
	for (SKDLength i = 0; i < count; i++) {
		*decided = bto_sema_operand_type(instance, args, layout[i], &operands[i]) && *decided;
		words[i] = (SKDUint32)operands[i].value;
	}
	const SKDLength bad = *decided
		? skd_ir_find_invalid_operand(opcode, skd_agg(SKDIRValues){ words, count })
		: count;
	const SKDType* const named = skd_ir_names_type(opcode)
		? *skd_slice_data(skd_type_params(instance))
		: SKD_NULLPTR;
	const SKDIRInstTypes types = {
		operands, skd_slice_data(results), named, opcode, count, skd_slice_length(results)
	};
	if (bad != count) {
		const BTOASTPart* const arg = &args[layout[bad].param];
		checked = bto_sema_error(sema, arg->item, "invalid constant argument to '{}'",
			bto_ast_ref(fn)->name);
	} else if (*decided && !skd_type_is_generic(instance) && !skd_ir_check_typing(&types)) {
		checked = bto_sema_error(sema, call, "'{}' does not fit opcode {}", instance,
			(SKDUint64)opcode);
	}
	bto_sema_release(sema, scratch);
	return checked;
}

static SKDUint32 bto_sema_intern_walk(BTOSema* sema, const BTOASTNode* fn) {
	const BTOSemaWalk walk = { 0, 0, BTO_SEMA_UNRESOLVED };
	SKDUint32 idx = (SKDUint32)skd_vec_length(sema->walks.values);
	if (!skd_map_find(skd_pointer, &sema->walks, fn, &idx)) {
		skd_map_insert(sema->ctx, skd_pointer, &sema->walks, fn, walk);
	}
	return idx;
}

// Group the edges by caller, in the order the callers were first seen. A 'const fn' checked in the
// middle of another body would split the edges of that body otherwise.
static void bto_sema_group_edges(BTOSema* sema) {
	SKDContext* const ctx = sema->ctx;
	const SKDLength n_edges = skd_vec_length(sema->edges);
	SKDVec(BTOSemaEdge) grouped = skd_acquire_scratch_vec(ctx, BTOSemaEdge, n_edges + 1);
	SKDLength at = 0;
	for skd_vec_each(const BTOSemaEdge, edge, sema->edges) {
		const SKDUint32 caller = bto_sema_intern_walk(sema, edge->caller);
		sema->walks.values[caller].first++;
	}
	for skd_vec_each(BTOSemaWalk, walk, sema->walks.values) {
		const SKDLength count = walk->first;
		walk->first = at;
		walk->cursor = at;
		at += count;
	}
	skd_vec_resize(ctx, grouped, n_edges);
	for skd_vec_each(const BTOSemaEdge, edge, sema->edges) {
		const SKDUint32 caller = bto_sema_intern_walk(sema, edge->caller);
		grouped[sema->walks.values[caller].cursor++] = *edge;
	}
	skd_memory_copy(sema->edges, grouped, sizeof *grouped * n_edges);
	for skd_vec_each(BTOSemaWalk, walk, sema->walks.values) {
		walk->cursor = walk->first;
	}
	skd_release_scratch_vec(ctx, grouped);
}

static void bto_sema_descend(BTOSema* sema, SKDVec(SKDUint32)* stack, const SKDType** acyclic) {
	SKDContext* const ctx = sema->ctx;
	const SKDUint32 top = skd_vec_last(*stack);
	BTOASTNode* const fn = (BTOASTNode*)sema->walks.keys[top];
	const SKDLength count = skd_vec_length(sema->edges);
	const SKDLength at = sema->walks.values[top].cursor;
	const BTOSemaEdge* const edge = &sema->edges[at];
	if (at == count || edge->caller != fn) {
		const SKDUint32 done = skd_vec_pop(*stack);
		sema->walks.values[done].state = BTO_SEMA_RESOLVED;
		skd_vec_push(ctx, sema->order, done);
		return;
	}
	const SKDUint32 next = edge->callee ? bto_sema_intern_walk(sema, edge->callee) : top;
	if (sema->walks.values[next].state == BTO_SEMA_UNRESOLVED) {
		sema->walks.values[next].state = BTO_SEMA_RESOLVING;
		skd_vec_push(ctx, *stack, next);
		return;
	} else if (edge->callee && sema->walks.values[next].state == BTO_SEMA_RESOLVING) {
		const SKDString callee = bto_ast_ref(edge->callee)->name;
		const SKDString caller = bto_ast_ref(edge->caller)->name;
		*acyclic = edge->caller == edge->callee
			? bto_sema_error(sema, edge->site, "'{}' calls itself", callee)
			: bto_sema_error(sema, edge->site, "'{}' calls itself through '{}'", callee, caller);
		bto_sema_note(sema, edge->site->location[0], "recursion is not allowed");
	}
	const SKDUint8 needed = bto_sema_edge_scope(edge);
	const SKDUint8 scope = edge->region <= needed
		? SKD_MIN(BTO_AST_SCOPE(fn), needed)
		: BTO_AST_SCOPE(fn);
	bto_ast_ref(fn)->index = BTO_AST_TAG(scope, BTO_AST_STAGES(fn) & bto_sema_edge_stages(edge));
	sema->walks.values[top].cursor++;
}

static const SKDString BTO_SEMA_SAMPLER_USES[2] = {
	SKD_STRING_INIT("it samples here"), SKD_STRING_INIT("it compares here")
};

static SKDBool bto_sema_sampler_equal(const void* udata, SKDUint32 index, const void* key) {
	(void)key;
	const BTOSemaSamplers* const samplers = (const BTOSemaSamplers*)udata;
	const BTOSemaTrace* const trace = &samplers->samplers[index].trace;
	const BTOSemaPath* const path = samplers->path;
	const SKDLength length = skd_array_length(path->steps);
	if (index < samplers->start || trace->base != path->base || trace->length != length) {
		return false;
	}
	for (SKDLength i = 0; i < length; i++) {
		const BTOSemaStep* const step = &samplers->sema->steps[trace->first + i];
		const BTOSemaStep* const other = skd_array_addr(path->steps, i);
		if (step->dynamic || other->dynamic || step->value != other->value) {
			return false;
		}
	}
	return true;
}

// Count the sampler at 'path' as used by 'fn' at 'site'. Samplers are not counted after one
// function uses more than BTO_SEMA_SAMPLER_LIMIT of them.
static void bto_sema_add_sampler(BTOSemaSamplers* samplers, const BTOSemaPath* path, SKDUint8 kinds,
                                 const BTOASTNode* site, const BTOASTNode* fn)
{
	BTOSema* const sema = samplers->sema;
	SKDContext* const ctx = sema->ctx;
	SKDUint64 key = skd_hash_key(path->base);
	SKDUint32 at = 0;
	if (samplers->full) {
		return;
	}
	for skd_array_each(const BTOSemaStep, step, path->steps) {
		key = skd_hash_u64(key, step->value);
	}
	samplers->path = path;
	if (!skd_table_find(&samplers->paths, key, bto_sema_sampler_equal, samplers, SKD_NULLPTR, &at)) {
		if (skd_vec_length(samplers->samplers) - samplers->start == BTO_SEMA_SAMPLER_LIMIT) {
			const SKDString name = bto_ast_ref(fn)->name;
			const SKDUint32 limit = BTO_SEMA_SAMPLER_LIMIT;
			bto_sema_error(sema, fn, "'{}' uses more than {} samplers", name, limit);
			bto_sema_note(sema, fn->location[0], "the samplers of the functions it calls count too");
			samplers->full = true;
			return;
		}
		const BTOSemaSampler sampler = {
			bto_sema_store_path(sema, path), { SKD_NULLPTR, SKD_NULLPTR }, 0
		};
		at = (SKDUint32)skd_vec_length(samplers->samplers);
		skd_vec_push(ctx, samplers->samplers, sampler);
		skd_table_insert(ctx, &samplers->paths, key, at);
	}
	BTOSemaSampler* const sampler = &samplers->samplers[at];
	const SKDUint8 had = sampler->kinds;
	if (had != 0 && had != 3 && kinds != 3 && had != kinds) {
		bto_sema_error(sema, site, "a sampler can't both sample and compare");
		bto_sema_note(sema, sampler->sites[had - 1]->location[0], "{}", BTO_SEMA_SAMPLER_USES[had - 1]);
		bto_sema_help(sema, site->location[0], "give the comparisons a sampler of their own");
	}
	for (SKDUint32 k = 0; k < 2; k++) {
		sampler->sites[k] = (kinds >> k & 1) && !sampler->sites[k] ? site : sampler->sites[k];
	}
	sampler->kinds |= kinds;
}

// Check every call of 'fn' against the stage and uniformity the callee needs, and count the
// samplers it uses into a summary for the callers of 'fn'.
static void bto_sema_check_caller(BTOSemaSamplers* samplers, const BTOASTNode* fn, SKDLength first)
{
	BTOSema* const sema = samplers->sema;
	const BTOSemaEdge* const end = sema->edges + skd_vec_length(sema->edges);
	samplers->start = skd_vec_length(samplers->samplers);
	for (const BTOSemaEdge* edge = &sema->edges[first]; edge != end && edge->caller == fn; edge++) {
		const BTOASTNode* const call = edge->site;
		const BTOASTNode* const callee = edge->callee;
		const SKDUint32 raw = callee ? bto_ast_opcode(callee) : (SKDUint32)SKD_IR_NOP;
		const SKDIROpcode opcode = skd_ir_dense((SKDIROpcode)raw);
		const SKDIROpcode uncompared = skd_ir_uncompared(opcode);
		const SKDUint8 kinds = uncompared == opcode ? 1 : 2;
		SKDUint32 index = 0;
		const SKDIRStage stage = (SKDIRStage)bto_ast_stage(edge->caller);
		const SKDLocation at = call->location[0];
		const SKDUint8 needed = bto_sema_edge_scope(edge);
		const SKDUint8 stages = bto_sema_edge_stages(edge);
		const SKDBool diverges = edge->region > needed;
		const SKDBool misplaced = bto_sema_is_entry(stage) && !(stages >> stage & 1u);
		BTOSemaBuffer buffer;
		const SKDString name = diverges || misplaced
			? bto_sema_site_name(edge, &buffer)
			: SKD_STRING("");
		const SKDString verb = callee
			? SKD_STRING("called")
			: (call->kind == BTO_AST_FIELD_EXPR ? SKD_STRING("read") : SKD_STRING("used"));
		const SKDString from = callee ? SKD_STRING("from") : SKD_STRING("in");
		if (diverges) {
			const SKDString region = skd_ir_scope_name((SKDIRScope)edge->region);
			const SKDUint32 effect = SKD_IR_OPCODES[raw].effect;
			bto_sema_error(sema, call, "'{}' cannot be {} where {}s diverge", name, verb, region);
			if ((effect & SKD_IR_EFFECT_DERIVATIVE) != 0) {
				bto_sema_note(sema, at,
					"'{}' needs at least quadgroup uniformity for the derivatives it depends on", name);
			} else {
				const SKDString least = skd_ir_scope_name((SKDIRScope)needed);
				bto_sema_note(sema, at, "'{}' needs at least {} uniformity", name, least);
			}
		}
		if (misplaced) {
			const SKDString entry = skd_ir_stage_name(stage);
			bto_sema_error(sema, call, "'{}' cannot be {} {} a '.{}' entry point", name, verb, from,
				entry);
			if (uncompared == SKD_IR_SAMPLE) {
				bto_sema_note(sema, at, "'{}' without a 'Level' or 'Grad' needs derivatives, which "
					"only fragment shaders have", name);
				bto_sema_help(sema, at, "pass 'std::Level {{ 0.0 }}' for a mip level, or "
					"'std::Grad {{ dx, dy }}' with derivatives of your own");
			} else if (callee && BTO_AST_SCOPE(callee) == SKD_IR_SCOPE_SIMDGROUP) {
				bto_sema_note(sema, at, "'{}' needs derivatives, which only fragment shaders have", name);
			} else {
				bto_sema_note(sema, at, "'{}' is only allowed in {} shaders", name,
					BTO_SEMA_STAGE_LISTS[(stages >> 1) & 7u]);
			}
		}
		if (call->kind != BTO_AST_CALL) {
			continue;
		} else if (uncompared == SKD_IR_SAMPLE || uncompared == SKD_IR_SAMPLELOD
		        || uncompared == SKD_IR_GATHER)
		{
			BTOSemaPath path = { SKD_NULLPTR, { { { 0, false } }, 0 } };
			bto_sema_trace_path(sema, bto_ast_find_arg(call, 0).item, &path);
			bto_sema_add_sampler(samplers, &path, kinds, call, fn);
			continue;
		} else if (!skd_map_find(skd_pointer, &samplers->summaries, callee, &index)) {
			continue;
		}
		const SKDRange summary = samplers->summaries.values[index];
		for bto_ast_each_arg(it, call) {
			const BTOASTNode* const param = bto_ast_child(callee, it.slot);
			BTOSemaPath path = { SKD_NULLPTR, { { { 0, false } }, 0 } };
			bto_sema_trace_path(sema, it.item, &path);
			for (SKDLength k = summary.low; k < summary.high; k++) {
				const BTOSemaSampler sampler = samplers->samplers[k];
				if (sampler.trace.base != param) {
					continue;
				}
				BTOSemaPath sampler_path = path;
				bto_sema_replay(sema, sampler.trace, &sampler_path);
				bto_sema_add_sampler(samplers, &sampler_path, sampler.kinds, call, fn);
			}
		}
	}
	const SKDRange summary = { samplers->start, skd_vec_length(samplers->samplers) };
	if (summary.high != summary.low) {
		skd_map_insert(sema->ctx, skd_pointer, &samplers->summaries, fn, summary);
	}
}

typedef struct BTOSemaWorkgroups BTOSemaWorkgroups;

struct BTOSemaWorkgroups {
	SKDUint32* member; // place of each walk in the sets plus 1, or 0
	SKDUint64* bytes;
	SKDBitset* sets;
};

static SKDBool bto_sema_has_limits(const BTOSema* sema) {
	for skd_vec_each(const SKDUint32, walk, sema->order) {
		if (bto_ast_attr(sema->walks.keys[*walk], BTO_ATTR_WORKGROUP_LIMIT)) {
			return true;
		}
	}
	return false;
}

static void bto_sema_find_workgroups(BTOSema* sema, BTOSemaWorkgroups* groups,
                                     const SKDAllocator* allocator)
{
	SKDContext* const ctx = sema->ctx;
	const BTOSemaEdge* const end = sema->edges + skd_vec_length(sema->edges);
	const SKDLength n_walks = skd_vec_length(sema->walks.values);
	SKDLength members = 0;
	groups->member = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint32, n_walks + 1, true);
	groups->bytes = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint64, n_walks + 1, true);
	for skd_vec_each(const SKDUint32, walk, sema->order) {
		const BTOASTNode* const fn = sema->walks.keys[*walk];
		for (const BTOSemaEdge* edge = &sema->edges[sema->walks.values[*walk].first];
		     edge != end && edge->caller == fn; edge++)
		{
			if (!edge->callee && edge->site->kind == BTO_AST_DECL) {
				groups->member[*walk] = groups->member[*walk] ? groups->member[*walk] : ++members;
				groups->bytes[groups->member[*walk] - 1] += edge->site->resolved->size;
			}
		}
	}
	groups->sets = SKD_ALLOC_ARRAY(ctx, allocator, SKDBitset, n_walks + 1, true);
	for skd_vec_each(const SKDUint32, walk, sema->order) {
		const BTOASTNode* const fn = sema->walks.keys[*walk];
		SKDBitset* const set = &groups->sets[*walk];
		skd_bitset_init(ctx, set, allocator, members);
		if (groups->member[*walk] != 0) {
			skd_bitset_mark(set, groups->member[*walk] - 1);
		}
		for (const BTOSemaEdge* edge = &sema->edges[sema->walks.values[*walk].first];
		     edge != end && edge->caller == fn; edge++)
		{
			const SKDUint32 callee = edge->callee ? bto_sema_intern_walk(sema, edge->callee) : *walk;
			skd_bitset_join(set, &groups->sets[callee]);
		}
	}
}

// Check the workgroup memory declared in an entry point and in the functions called from it against
// the workgroup limit of the entry point. Each declaration is counted once however many times the
// function it is declared in is called.
static void bto_sema_check_limit(BTOSema* sema, const BTOSemaWorkgroups* groups, SKDUint32 walk) {
	const BTOASTNode* const entry = sema->walks.keys[walk];
	const BTOASTNode* const attr = bto_ast_attr(entry, BTO_ATTR_WORKGROUP_LIMIT);
	const SKDBitset* const set = &groups->sets[walk];
	const BTOASTNode* arg = SKD_NULLPTR;
	SKDUint64 limit = 0;
	SKDUint64 bytes = 0;
	if (!attr || !bto_ast_find_arg_value(attr, 0, 0, &arg, &limit)) {
		return;
	}
	for (SKDLength i = 0; i < set->size; i++) {
		bytes += skd_bitset_test(set, i) ? groups->bytes[i] : 0;
	}
	if (bytes > limit) {
		bto_sema_error(sema, attr, "workgroup memory used by '{}' is {} bytes and larger than the "
			"limit of {}", bto_ast_ref(entry)->name, bytes, limit);
	}
}

// Check the calls of every function after the functions it calls. Uniformity, stages, and samplers
// are only known once the call graph is acyclic.
static void bto_sema_check_calls(BTOSema* sema) {
	SKDContext* const ctx = sema->ctx;
	const SKDType* acyclic = &SKD_TYPE_VOID;
	SKDVec(SKDUint32) stack = skd_acquire_scratch_vec(ctx, SKDUint32, 16);
	BTOSemaSamplers samplers;
	bto_sema_group_edges(sema);
	for skd_vec_enumerate(i, sema->walks.values) {
		if (sema->walks.values[i].state == BTO_SEMA_UNRESOLVED) {
			sema->walks.values[i].state = BTO_SEMA_RESOLVING;
			skd_vec_push(ctx, stack, (SKDUint32)i);
		}
		while (skd_vec_length(stack) != 0) {
			bto_sema_descend(sema, &stack, &acyclic);
		}
	}
	skd_release_scratch_vec(ctx, stack);
	if (!bto_sema_ok(acyclic)) {
		return;
	}
	samplers.sema = sema;
	samplers.samplers = skd_acquire_scratch_vec(ctx, BTOSemaSampler, 16);
	skd_acquire_scratch_map(ctx, &samplers.summaries, 16);
	samplers.paths = skd_acquire_scratch_table(ctx);
	samplers.full = false;
	SKDArena* const scratch = skd_acquire_scratch(ctx);
	BTOSemaWorkgroups groups;
	const SKDBool limits = bto_sema_has_limits(sema);
	if (limits) {
		bto_sema_find_workgroups(sema, &groups, &scratch->allocator);
	}
	for skd_vec_each(const SKDUint32, walk, sema->order) {
		bto_sema_check_caller(&samplers, sema->walks.keys[*walk], sema->walks.values[*walk].first);
		if (limits) {
			bto_sema_check_limit(sema, &groups, *walk);
		}
	}
	skd_release_scratch(ctx, scratch);
	skd_release_scratch_table(ctx, &samplers.paths);
	skd_release_scratch_map(ctx, &samplers.summaries);
	skd_release_scratch_vec(ctx, samplers.samplers);
}

static void bto_sema_add_candidate(BTOSema* sema, BTOSemaRef ref, SKDBool methods,
                                   BTOSemaNodes* seen, SKDVec(BTOSemaRef)* refs)
{
	const BTOSemaSymbol* const symbol = bto_sema_symbol(sema, ref);
	SKDUint32 found = 0;
	if ((methods && (symbol->kind != BTO_SEMA_FUNCTION || !bto_ast_method(symbol->node)))
	 || skd_set_find(skd_pointer, seen, symbol->node, &found))
	{
		return;
	}
	skd_set_insert(sema->ctx, skd_pointer, seen, symbol->node);
	skd_vec_push(sema->ctx, *refs, ref);
}

static void bto_sema_add_candidates(BTOSema* sema, SKDLength scope, SKDString name, SKDBool methods,
                                    SKDVec(BTOSemaRef)* refs)
{
	BTOSemaNodes seen;
	SKDLength cursor = SKD_TABLE_START;
	BTOSemaRef ref = { scope, 0 };
	SKDUint32 idx = 0;
	skd_acquire_scratch_set(sema->ctx, &seen, 16);
	while (bto_sema_next_in(sema, scope, name, &cursor, &ref.index)) {
		bto_sema_add_candidate(sema, ref, methods, &seen, refs);
	}
	cursor = SKD_TABLE_START;
	while (methods && bto_sema_next_unqualified(sema, name, &cursor, &idx)) {
		bto_sema_add_candidate(sema, skd_agg(BTOSemaRef){ 0, idx }, methods, &seen, refs);
	}
	skd_release_scratch_set(sema->ctx, &seen);
}

static SKDBool bto_sema_receive(const BTOSemaCall* c, const SKDType* fn) {
	if (!bto_sema_is_method(c)) {
		return true;
	}
	const SKDType* const param = fn ? *skd_slice_data(bto_sema_params(fn)) : SKD_NULLPTR;
	c->types[0] = !param
		? c->receiver[!c->receiver[0]]
		: c->receiver[param->kind == SKD_TYPE_KIND_REF];
	return c->types[0];
}

static void bto_sema_restore(BTOSema* sema, BTOSemaSaved* saved) {
	SKDContext* const ctx = sema->ctx;
	const SKDLength n_unknowns = skd_vec_length(saved->unknowns);
	sema->body = saved->body;
	skd_vec_resize(ctx, sema->affine.unknowns, n_unknowns);
	skd_memory_copy(sema->affine.unknowns, saved->unknowns, sizeof(BTOAffineUnknown) * n_unknowns);
	for skd_vec_each(const BTOSemaScope, scope, saved->scopes) {
		skd_vec_push(ctx, sema->scopes, *scope);
	}
	skd_release_scratch_vec(ctx, saved->unknowns);
	skd_release_scratch_vec(ctx, saved->scopes);
}

static const BTOSemaSymbol* bto_sema_resolve_function(BTOSema* sema, BTOSemaRef ref) {
	BTOSemaSymbol* const symbol = bto_sema_symbol(sema, ref);
	BTOSemaSaved saved;
	if (ref.scope != 0 || symbol->kind != BTO_SEMA_FUNCTION || symbol->state == BTO_SEMA_RESOLVED) {
		return symbol;
	} else if (symbol->state == BTO_SEMA_RESOLVING) {
		const SKDString name = bto_ast_ref(symbol->node)->name;
		symbol->type = bto_sema_error(sema, symbol->node, "'{}' depends on itself", name);
		return symbol;
	} else if (!bto_sema_nest(sema, symbol->node)) {
		symbol->state = BTO_SEMA_RESOLVED;
		symbol->type = &SKD_TYPE_POISON;
		return symbol;
	}
	symbol->state = BTO_SEMA_RESOLVING;
	bto_sema_save(sema, &saved);
	bto_sema_check_signature(sema, ref.index);
	bto_sema_restore(sema, &saved);
	sema->depth--;
	return bto_sema_symbol(sema, ref);
}

// Choose the overload of 'refs' that best fits the arguments and wanted results of 'c' into 'found'
// and 'instance'. A failed choice is poison and is reported only with 'complain'.
static const SKDType* bto_sema_choose(BTOSema* sema, const BTOSemaCall* c, const BTOSemaRef* refs,
                                      SKDLength count, SKDBool complain,
                                      const BTOSemaSymbol** found, const SKDType** instance)
{
	const BTOSemaSymbol* chosen = SKD_NULLPTR;
	const BTOSemaSymbol* lone = SKD_NULLPTR;
	const SKDType* fit = SKD_NULLPTR;
	const SKDType* fitted = SKD_NULLPTR;
	SKDLength best = SKD_LENGTH_MAX;
	SKDLength matches = 0;
	SKDBool poisoned = false;
	for (SKDLength i = 0; i < count; i++) {
		const BTOSemaSymbol* const symbol = bto_sema_resolve_function(sema, refs[i]);
		const SKDType* const bound = bto_sema_ok(symbol->type) && bto_sema_receive(c, symbol->type)
			? bto_sema_instantiate(sema, c, symbol->type, bto_ast_primitive(symbol->node), false, &fit)
			: &SKD_TYPE_POISON;
		poisoned = poisoned || !bto_sema_ok(symbol->type);
		lone = symbol;
		if (!bto_sema_ok(bound) || !bto_sema_ok(bto_sema_match_overload(sema, c, fit, false))) {
			continue;
		}
		const SKDTypes params = bto_sema_params(fit);
		const SKDBool generic = skd_slice_length(skd_type_generics(symbol->type)) != 0;
		SKDLength cost = generic ? SKD_LENGTH_MAX / 2 : 0;
		for (SKDLength j = 0; j < c->count; j++) {
			const SKDType* const param = skd_slice_load(params, j);
			const BTOSemaVar* const var = bto_sema_var(sema, c->types[j]);
			const SKDBool integral = var && (var->kinds >> SKD_SCALAR_KIND_SINT & 1u);
			cost += var && param != var->fallback;
			cost += integral && param != &SKD_TYPE_F32
			     && param != &SKD_TYPE_I32;
		}
		if (cost < best) {
			matches = 1;
			chosen = symbol;
			fitted = fit;
			best = cost;
		} else if (cost == best) {
			matches++;
		}
	}
	*found = chosen;
	*instance = fitted;
	// Pointing at the wrong argument is only possible for a name with a single overload.
	if (matches == 0 && !poisoned && count == 1 && complain) {
		if (!bto_sema_receive(c, lone->type)) {
			return c->receiver[0]
				? bto_sema_error(sema, c->args[0].item, "'{}' needs an assignable receiver, such as a "
					"variable or a field or element of one", c->name)
				: bto_sema_error(sema, c->args[0].item,
					"an unsized array cannot be passed to '{}' by value", c->name);
		}
		const SKDType* const bound =
			bto_sema_instantiate(sema, c, lone->type, bto_ast_primitive(lone->node), true, instance);
		*found = lone;
		return bto_sema_then(bound, bto_sema_match_overload(sema, c, *instance, true));
	}
	bto_sema_receive(c, matches == 1 ? chosen->type : SKD_NULLPTR);
	if ((matches == 0 && poisoned) || (!complain && matches != 1)) {
		return &SKD_TYPE_POISON;
	} else if (!complain) {
		return &SKD_TYPE_VOID;
	} else if (matches == 0) {
		return bto_sema_report_overload(sema, c, false);
	} else if (matches != 1) {
		return bto_sema_report_overload(sema, c, true);
	} else if (bto_ast_attr(chosen->node, BTO_ATTR_STAGE)) {
		return bto_sema_error(sema, c->node, "an entry point can't be called");
	}
	return &SKD_TYPE_VOID;
}

static SKDBool bto_sema_has_stage_inputs(SKDIRStage stage, const SKDType* context) {
	for (SKDUint32 input = 0; input < SKD_IR_CONTEXT_COUNT; input++) {
		const SKDUint8 stages = skd_ir_context_row((SKDIRContext)input)->stages;
		if ((skd_type_as_struct(context)->contexts >> input & 1u) && (stages >> stage & 1u)) {
			return true;
		}
	}
	return false;
}

static SKDBool bto_sema_with_equal(const void* udata, SKDUint32 idx, const void* key) {
	const BTOSemaLookup* const lookup = (const BTOSemaLookup*)udata;
	const BTOSemaSymbol* const symbol = &lookup->sema->scopes[lookup->index].symbols[idx];
	return skd_string_length(symbol->name) == 0 && symbol->type == (const SKDType*)key;
}

static const BTOASTNode* bto_sema_find_with(const BTOSema* sema, const SKDType* context) {
	const SKDUint64 key = skd_hash_key(context);
	for (SKDLength n = skd_vec_length(sema->scopes), i = n - 1; i > 0 && i < n; i--) {
		const BTOSemaLookup lookup = { sema, SKD_STRING_INIT(""), i };
		const SKDTable* const names = &sema->scopes[i].names;
		SKDLength cursor = SKD_TABLE_START;
		SKDUint32 found = 0;
		SKDUint32 last = 0;
		SKDBool any = false;
		while (skd_table_next(names, key, bto_sema_with_equal, &lookup, context, &cursor, &found)) {
			last = any && last > found ? last : found;
			any = true;
		}
		if (any) {
			return sema->scopes[i].symbols[last].node;
		}
	}
	return SKD_NULLPTR;
}

SKD_NOINLINE static const SKDType* bto_sema_check_contexts(BTOSema* sema, const BTOASTNode* call,
                                                           SKDString name, const SKDType* callee)
{
	const BTOASTNode* const caller = sema->body.function;
	const SKDType* const signature = skd_type_sig(callee);
	const SKDIRStage stage = caller ? (SKDIRStage)bto_ast_stage(caller) : SKD_IR_STAGE_NONE;
	const SKDBool entry = bto_sema_is_entry(stage);
	const SKDTypes sig_params = skd_type_params(signature);
	const SKDLength first = skd_type_contexts_first(signature);
	const SKDLength n = caller ? skd_slice_length(sig_params) : 0;
	const BTOASTNode* providers[SKD_IR_LIMIT];
	for (SKDLength i = first; i < n; i++) {
		const SKDType* const needed = skd_slice_load(sig_params, i);
		providers[i - first] = bto_sema_find_with(sema, needed);
		if (providers[i - first]
		 || (entry && !skd_type_has_data(needed) && bto_sema_has_stage_inputs(stage, needed)))
		{
			continue;
		}
		if (!entry) {
			const SKDString owner = bto_ast_ref(caller)->name;
			return bto_sema_error(sema, call, "'{}' needs the context '{}' in the 'with' clause of '{}'",
				name, needed, owner);
		}
		const SKDType* const error =
			bto_sema_error(sema, call, "'{}' needs the context '{}'", name, needed);
		const SKDString shader = skd_ir_stage_name(stage);
		if (skd_type_has_data(needed)) {
			bto_sema_help(sema, call->location[0], "give it with a 'with' statement before the call");
		} else {
			bto_sema_note(sema, call->location[0], "'.{}' entry points do not have it", shader);
		}
		return error;
	}
	if (n > first) {
		bto_ast_provide(sema->ast, sema->ctx, call, providers, n - first);
	}
	return &SKD_TYPE_VOID;
}

SKD_NOINLINE static const SKDType* bto_sema_check_const_args(BTOSema* sema, const BTOSemaCall* c,
                                                             const SKDType* fn)
{
	const BTOASTNode* const callee = bto_ast_expr(c->node)->target;
	const SKDBool binds = callee && bto_ast_has_const_params(callee);
	const SKDType* result = &SKD_TYPE_VOID;
	for (SKDLength n = c->count, i = 0; i < n; i++) {
		BTOASTNode* const arg = c->args[i].item;
		const BTOASTNode* const target = bto_ast_named(arg);
		const SKDBool constant = skd_type_is_const_param_at(fn, i);
		const SKDBool known = arg->constant
		                   || (target && (target->kind == BTO_AST_GENERIC
		                               || bto_ast_is_const_param(target)));
		if (constant && binds && !known && bto_sema_instanced(arg)) {
			result = bto_sema_error(sema, arg, "a 'const' argument computed from value parameters "
				"is not supported yet");
			continue;
		} else if (!constant || arg->constant || bto_sema_instanced(arg)) {
			continue;
		}
		const SKDType* const folded = bto_sema_is_constant(arg, BTO_SEMA_CONST_NOW)
			? bto_sema_fold(sema, arg)
			: bto_sema_error(sema, arg, "expected a constant expression");
		result = bto_sema_join(folded, result);
	}
	return result;
}

static const SKDType* bto_sema_specialize_const_args(BTOSema* sema, const BTOSemaCall* c,
                                                     const BTOASTNode* node, const SKDType* fn,
                                                     const SKDType** instance)
{
	if (!bto_ast_has_const_params(node)) {
		return &SKD_TYPE_VOID;
	}
	const SKDLength n_generics = skd_slice_length(skd_type_generics(fn));
	SKDArena* const scratch = skd_acquire_scratch(sema->ctx);
	SKDArg* const deduced = BTO_SEMA_TEMP(sema, scratch, SKDArg, n_generics + 1);
	const SKDArg* const generics = skd_slice_data(skd_type_generics(*instance));
	skd_memory_copy(deduced, generics, sizeof *deduced * n_generics);
	bto_sema_deduce_const_args(sema, c, fn, deduced, false);
	const SKDType* const result = bto_sema_admit(sema, c, fn, true, deduced, n_generics);
	if (bto_sema_ok(result)) {
		skd_type_substitute(&sema->ast->types, sema->ctx, fn, deduced, instance);
	}
	bto_sema_release(sema, scratch);
	return result;
}

static SKDBool bto_sema_may_call(const BTOSema* sema, const BTOASTNode* fn, const SKDType* instance)
{
	const BTOASTNode* const caller = sema->body.function;
	if (!caller || !bto_ast_attr(caller, BTO_ATTR_CONST)) {
		return true;
	} else if (skd_type_is_const_fn(instance)) {
		return true;
	}
	const SKDUint32 opcode = fn ? bto_ast_opcode(fn) : 0;
	return opcode && SKD_IR_OPCODES[opcode].effect == SKD_IR_EFFECT_PURE;
}

SKD_NOINLINE static const SKDType* bto_sema_check_const_call(BTOSema* sema, const BTOSemaCall* c,
                                                             const BTOASTNode* fn,
                                                             const SKDType* instance)
{
	return bto_sema_may_call(sema, fn, instance)
		? &SKD_TYPE_VOID
		: bto_sema_error_note(sema, c->node,
			"a 'const fn' can only call a 'const fn' or a pure builtin",
			"'{}' cannot be called in a 'const fn'", c->name);
}

SKD_NOINLINE static const SKDType* bto_sema_check_call(BTOSema* sema, const BTOSemaCall* c,
                                                       const BTOASTNode* fn,
                                                       const SKDType* instance, SKDBool chosen)
{
	if (!bto_sema_nest(sema, c->node)) {
		return c->node->resolved;
	}
	const SKDType* result = chosen
		? bto_sema_match_args(sema, c, instance, true)
		: bto_sema_match_overload(sema, c, instance, true);
	result = bto_sema_then(result, bto_sema_check_contexts(sema, c->node, c->name, instance));
	result = bto_sema_then(result, bto_sema_check_const_call(sema, c, fn, instance));
	result = bto_sema_then(result, bto_sema_check_overlap(sema, c, instance));
	result = bto_sema_then(result, bto_sema_check_const_args(sema, c, instance));
	return bto_sema_unnest(sema, result);
}

static SKDBool bto_sema_folds_call(const BTOASTNode* call, const BTOASTNode* fn,
                                   const SKDType* instance)
{
	if (skd_type_is_generic(instance)) {
		return false;
	} else if (bto_ast_attr(fn, BTO_ATTR_INTRINSIC)) {
		return true;
	}
	return bto_ast_attr(fn, BTO_ATTR_CONST) && call->resolved->kind != SKD_TYPE_KIND_TUPLE
	    && bto_sema_is_constant(call, BTO_SEMA_CONST_NOW);
}

static const SKDType* bto_sema_record_call(BTOSema* sema, const BTOSemaCall* c,
                                           const BTOASTNode* fn, const SKDType* instance)
{
	BTOASTNode* const call = c->node;
	SKDBool decided = true;
	SKDUint64 execution = SKD_IR_SCOPE_THREAD;
	bto_sema_annotate(sema, call, skd_type_result(instance));
	if (!fn) {
		return call->resolved;
	}
	bto_sema_annotate(sema, call, bto_sema_check_operands(sema, call, fn, &decided));
	bto_sema_propagate(call->resolved);
	if (bto_sema_folds_call(call, fn, instance)) {
		const SKDType* const folded = bto_sema_fold(sema, call);
		bto_sema_propagate(folded);
	}
	if (bto_ast_opcode(fn) == SKD_IR_BARRIER) {
		const BTOASTPart arg = bto_ast_find_arg(call, 0);
		const SKDUint64* const values = bto_ast_part_values(&arg);
		execution = values ? *values : execution;
	}
	bto_sema_add_edge(sema, call, fn, (SKDUint8)execution, SKD_IR_STAGE_ALL);
	return call->resolved;
}

static const SKDType* bto_sema_bind_failed_args(BTOSema* sema, const BTOSemaCall* c,
                                                const SKDType* failure)
{
	for (SKDLength i = 0; i < c->count; i++) {
		BTOSemaVar* const var = bto_sema_var(sema, c->types[i]);
		if (var) {
			bto_sema_bind(sema, var, failure);
		}
	}
	return failure;
}

// Check the arguments of 'c' against 'signature' and record the call of 'fn' as 'instance'. A
// function value has a null 'fn' since the function is not decided until instancing. 'type' is the
// type of 'fn' when 'const' parameters are specialized from the arguments and null otherwise.
static const SKDType* bto_sema_apply(BTOSema* sema, const BTOSemaCall* c, BTOASTNode* fn,
                                     const SKDType* type, const SKDType* signature,
                                     const SKDType* instance, SKDBool chosen)
{
	bto_ast_expr(c->node)->target = fn;
	const SKDType* result =
		bto_sema_join(instance, bto_sema_check_call(sema, c, fn, signature, chosen));
	if (type) {
		result = bto_sema_then(bto_sema_join(type, result),
			bto_sema_specialize_const_args(sema, c, fn, type, &instance));
	}
	bto_sema_annotate(sema, bto_ast_child(c->node, 0), instance);
	bto_sema_propagate(result);
	return bto_sema_record_call(sema, c, fn, instance);
}

SKD_NOINLINE static const SKDType* bto_sema_resolve_call(BTOSema* sema, const BTOSemaCall* c,
                                                         const BTOSemaRef* refs, SKDLength count)
{
	const BTOSemaSymbol* chosen = SKD_NULLPTR;
	const SKDType* instance = SKD_NULLPTR;
	if (!bto_sema_nest(sema, c->node)) {
		return c->node->resolved;
	}
	const SKDType* result = bto_sema_choose(sema, c, refs, count, true, &chosen, &instance);
	if (!bto_sema_ok(result)) {
		result = bto_sema_bind_failed_args(sema, c, result);
	} else {
		bto_ast_expr(bto_ast_child(c->node, 0))->target = chosen->node;
		result = bto_sema_apply(sema, c, chosen->node, chosen->type, instance, instance, true);
	}
	return bto_sema_unnest(sema, result);
}

static SKDBool bto_sema_is_spreadable(const SKDType* type) {
	if (type->kind == SKD_TYPE_KIND_VECTOR || type->kind == SKD_TYPE_KIND_ARRAY) {
		return skd_type_has_count(type);
	}
	return skd_type_elem(type) || type->kind == SKD_TYPE_KIND_TUPLE
	    || type->kind == SKD_TYPE_KIND_STRUCT;
}

SKD_NOINLINE static const SKDType* bto_sema_spread_operand(BTOSema* sema, BTOASTNode* spread,
                                                           const SKDType* elem)
{
	BTOASTNode* const operand = bto_ast_child(spread, 0);
	const SKDType* const type = bto_sema_nested(sema, spread, operand->kind == BTO_AST_RANGE
		? bto_sema_range(sema, operand, elem)
		: bto_sema_result(sema, operand));
	bto_sema_propagate(type);
	if (!bto_sema_is_spreadable(type)) {
		return bto_sema_error(sema, spread, "'{}' cannot be spread", type);
	}
	return bto_sema_annotate(sema, spread, type);
}

static const SKDType* bto_sema_member_type(const SKDType* aggregate, SKDLength idx) {
	return !aggregate || (!skd_type_elem(aggregate) && idx >= skd_type_length(aggregate))
		? SKD_NULLPTR
		: skd_type_member(aggregate, idx);
}

// Give the type wanted for the part at 'slot' of a list built as 'want', or 'want' itself for every
// part when 'want' is not an aggregate.
static const SKDType* bto_sema_slot(const SKDType* want, SKDLength slot) {
	return want && skd_type_is_aggregate(want) ? bto_sema_member_type(want, slot) : want;
}

static const SKDType* bto_sema_check_spreads(BTOSema* sema, BTOASTNode* list) {
	const SKDType* result = &SKD_TYPE_VOID;
	for (SKDLength n = list->count, i = 1; i < n; i++) {
		BTOASTNode* const item = bto_ast_child(list, i);
		if (item->kind == BTO_AST_SPREAD) {
			result = bto_sema_join(bto_sema_constant(sema, item, SKD_NULLPTR), result);
		}
	}
	return result;
}

// Check the items of 'list' from 'first' on against 'want', as constants when 'constant' is set.
// When 'items' is given and every item succeeds, expand them into scratch arrays. The receiver of a
// method counts as the first part of a call and is checked as a place by bto_sema_call.
static const SKDType* bto_sema_check_items(BTOSema* sema, BTOASTNode* list, SKDLength first,
                                           const SKDType* want, SKDBool constant,
                                           BTOSemaItems* items)
{
	const SKDType* result = &SKD_TYPE_VOID;
	SKDBool spread_ok = true;
	SKDLength n_parts = 0;
	for (SKDLength n = list->count, i = first; i < n; i++) {
		BTOASTNode* const item = bto_ast_child(list, i);
		const SKDType* const slot = spread_ok ? bto_sema_slot(want, n_parts) : SKD_NULLPTR;
		const SKDType* checked = SKD_NULLPTR;
		if (constant) {
			checked = bto_sema_constant(sema, item, slot);
		} else if (item->kind == BTO_AST_SPREAD) {
			checked = bto_sema_spread_operand(sema, item, slot);
		} else {
			checked = bto_sema_expression(sema, item, slot);
		}
		spread_ok = spread_ok && (item->kind != BTO_AST_SPREAD || bto_sema_ok(checked));
		result = bto_sema_join(checked, result);
		n_parts += bto_ast_count_parts(item);
	}
	// Bind the open variables of the items of a failed list to poison since nothing is left to infer
	// them from.
	for (SKDLength n = bto_sema_ok(result) ? 0 : list->count, i = first; i < n; i++) {
		BTOSemaVar* const var = bto_sema_var(sema, bto_ast_child(list, i)->resolved);
		if (var) {
			bto_sema_bind(sema, var, &SKD_TYPE_POISON);
		}
	}
	if (!items) {
		return result;
	}
	skd_memory_fill(items, 0, sizeof *items);
	if (!bto_sema_ok(result)) {
		return result;
	}
	items->scratch = skd_acquire_scratch(sema->ctx);
	items->parts = BTO_SEMA_TEMP(sema, items->scratch, BTOASTPart, n_parts + 2);
	items->types = BTO_SEMA_TEMP(sema, items->scratch, const SKDType*, n_parts + 2);
	for (BTOASTPart it = list->kind == BTO_AST_CALL
	                   ? bto_ast_arg_first(list)
	                   : bto_ast_part_first(list, first);
	     it.item; bto_ast_part_next(list, &it))
	{
		items->parts[it.slot] = it;
		items->types[it.slot] = it.type;
		items->count++;
	}
	return result;
}

static SKDArg bto_sema_instance_arg(BTOSema* sema, BTOASTNode* node, const SKDType* want) {
	const BTOASTNode* const generic = bto_sema_generic_of(sema, node);
	if (generic && skd_type_is_const_param(generic->resolved)) {
		bto_ast_expr(node)->target = (BTOASTNode*)generic;
		return skd_arg_of(generic->resolved);
	}
	const SKDType* const type = bto_sema_constant(sema, node, want);
	const SKDLanes none = { SKD_NULLPTR, 0 };
	const SKDLanes values = bto_sema_ok(type) && node->constant ? node->constant->values : none;
	return skd_arg_value(type, skd_slice_data(values), skd_slice_length(values));
}

// Check the types written as the children of 'list' into 'types'. These are the elements of a tuple
// or, with 'generic', generic arguments that may also be memory spaces or generic parameters in
// scope.
SKD_NOINLINE static const SKDType* bto_sema_types(BTOSema* sema, BTOASTNode* list, SKDBool generic,
                                                  const SKDType** types)
{
	const SKDType* result = &SKD_TYPE_VOID;
	for (SKDLength n = list->count, i = 0; i < n; i++) {
		BTOASTNode* const node = bto_ast_child(list, i);
		const BTOASTNode* const param = generic ? bto_sema_generic_of(sema, node) : SKD_NULLPTR;
		const SKDBool named = generic && node->kind == BTO_AST_TYPE_NAME;
		SKDSpace space = SKD_SPACE_THREAD;
		if (param && !skd_type_is_const_param(param->resolved)) {
			bto_ast_expr(node)->target = (BTOASTNode*)param;
			types[i] = bto_sema_annotate(sema, node, param->resolved);
		} else if (named && skd_type_space_find(bto_ast_ref(node)->name, &space)) {
			types[i] = bto_sema_annotate(sema, node, skd_type_space(space));
		} else {
			types[i] = generic ? bto_sema_type(sema, node) : bto_sema_plain_type(sema, node);
		}
		result = bto_sema_join(types[i], result);
	}
	return result;
}

static const SKDType* bto_sema_generic_args(BTOSema* sema, BTOASTNode* node, SKDArena* scratch,
                                            SKDArgs* generic_args)
{
	SKDArg* const args = BTO_SEMA_TEMP(sema, scratch, SKDArg, node->count + 1);
	const SKDType** const types = BTO_SEMA_TEMP(sema, scratch, const SKDType*, node->count + 1);
	const SKDType* const result = bto_sema_types(sema, node, true, types);
	for (SKDLength n = node->count, i = 0; i < n; i++) {
		args[i] = skd_arg_of(types[i]);
	}
	*generic_args = skd_agg(SKDArgs){ args, node->count };
	return result;
}

SKD_NOINLINE static const SKDType* bto_sema_applied(BTOSema* sema, BTOASTNode* node,
                                                    const SKDType* type)
{
	const SKDBool generic = bto_sema_is_template(type);
	const SKDType* instance = type;
	SKDArgs generic_args;
	if (!bto_sema_ok(type) || (node->count == 0 && !generic)) {
		return type;
	}
	SKDArena* const scratch = skd_acquire_scratch(sema->ctx);
	const SKDType* result = bto_sema_generic_args(sema, node, scratch, &generic_args);
	const BTOSemaCall c = bto_sema_call_make(node, generic_args, bto_ast_ref(node)->name);
	result = bto_sema_then(result, bto_sema_specialize(sema, &c, type, true, &instance));
	bto_sema_release(sema, scratch);
	bto_sema_propagate(result);
	bto_sema_check_instance(sema, node, instance);
	return instance;
}

static const SKDType* bto_sema_placeholders(BTOSema* sema, const SKDType* type,
                                            const BTOASTNode* instance, SKDString name,
                                            SKDBool complain)
{
	if (!bto_sema_ok(type)) {
		return &SKD_TYPE_POISON;
	} else if (!instance) {
		return &SKD_TYPE_VOID;
	}
	const SKDBool sig = type->kind == SKD_TYPE_KIND_SIG;
	const SKDArgs generics = skd_type_generics(type);
	const SKDLength listed = bto_sema_type_param_count(type);
	const SKDLength arity = sig
		? skd_slice_length(bto_sema_params(type))
		: skd_slice_length(generics) - listed;
	const SKDLength have = bto_ast_count_items(instance, 1);
	SKDLength at = sig ? skd_type_static_first(type) : listed;
	SKDBool placeholder = false;
	if (arity != have) {
		return bto_sema_complain(complain, bto_sema_report_amount(sema, instance, SKD_NULLPTR, name,
			SKD_STRING("requires"), arity, SKD_STRING("argument"), have));
	}
	for bto_ast_each_part(it, instance, 1) {
		placeholder = placeholder || it.item->kind == BTO_AST_PLACEHOLDER;
	}
	for bto_ast_each_part(it, instance, 1) {
		const BTOASTNode* const arg = it.item;
		const SKDBool constant = !sig || skd_type_is_const_param_at(type, it.slot);
		if (constant && arg->kind == BTO_AST_PLACEHOLDER) {
			const SKDType* const param = skd_slice_addr(generics, at)->type;
			return bto_sema_complain(complain, bto_sema_report_placeholder(sema, arg, param));
		} else if (!constant && arg->kind != BTO_AST_PLACEHOLDER) {
			const SKDType* const error = bto_sema_complain(complain,
				bto_sema_error(sema, arg, "expected '_' for a run-time parameter"));
			if (complain && !placeholder) {
				bto_sema_help(sema, arg->location[0], "remove the '!' to call '{}'", name);
			}
			return error;
		}
		at += constant;
	}
	return &SKD_TYPE_VOID;
}

// Check the arguments of 'instance' as constants against the parameters of 'owner' when given,
// into 'values'. A placeholder is a run-time parameter and has no value.
SKD_NOINLINE static const SKDType* bto_sema_instance_args(BTOSema* sema, BTOASTNode* instance,
                                                          const SKDType* owner, SKDArena* scratch,
                                                          const SKDArg** values)
{
	SKDArg* const args = BTO_SEMA_TEMP(sema, scratch, SKDArg, bto_ast_count_items(instance, 1) + 1);
	const SKDType* result = &SKD_TYPE_VOID;
	const SKDBool sig = owner && owner->kind == SKD_TYPE_KIND_SIG;
	const SKDLength listed = owner && !sig ? bto_sema_type_param_count(owner) : 0;
	SKDLength n_args = 0;
	*values = args;
	for bto_ast_each_part(it, instance, 1) {
		if (it.item->kind == BTO_AST_PLACEHOLDER) {
			continue;
		}
		const SKDType* param = SKD_NULLPTR;
		if (sig) {
			param = skd_slice_load(bto_sema_params(owner), it.slot);
		} else if (owner) {
			param = skd_type_param_type(skd_slice_addr(skd_type_generics(owner), listed + it.slot)->type);
		}
		const SKDType* const want = param && !skd_type_is_generic(param) ? param : SKD_NULLPTR;
		SKDArg arg;
		if (it.item->kind == BTO_AST_SPREAD) {
			arg = bto_ast_part_arg(&it);
			arg.type = bto_sema_check_part(sema, &it, want);
		} else {
			arg = bto_sema_instance_arg(sema, it.item, want);
		}
		args[n_args++] = arg;
		result = arg.type;
		bto_sema_propagate(result);
	}
	return result;
}

static SKDArgs bto_sema_merge_generic_args(BTOSema* sema, const SKDType* type, SKDArgs brackets,
                                           const SKDArg* values, SKDArena* scratch)
{
	const SKDLength n_generics = skd_slice_length(skd_type_generics(type));
	SKDArg* const args = BTO_SEMA_TEMP(sema, scratch, SKDArg, n_generics + 1);
	const SKDBool sig = type->kind == SKD_TYPE_KIND_SIG;
	SKDLength at = sig ? skd_type_static_first(type) : bto_sema_type_param_count(type);
	for (SKDLength i = 0; i < n_generics; i++) {
		args[i] = i < skd_slice_length(brackets)
			? skd_slice_load(brackets, i)
			: skd_arg_of(SKD_NULLPTR);
	}
	if (values && !sig) {
		skd_memory_copy(args + at, values, sizeof *args * (n_generics - at));
	} else if (values) {
		for (SKDLength n = skd_slice_length(bto_sema_params(type)), k = 0, i = 0; i < n; i++) {
			if (skd_type_is_const_param_at(type, i)) {
				args[at++] = values[k++];
			}
		}
	}
	return skd_agg(SKDArgs){ args, n_generics };
}

SKD_NOINLINE static const SKDType* bto_sema_instance_type(BTOSema* sema, BTOASTNode* node) {
	BTOASTNode* const head = bto_ast_child(node, 0);
	const SKDString name = bto_ast_ref(head)->name;
	const SKDType* const type = bto_sema_find_type(sema, head);
	bto_sema_propagate(type);
	const SKDType* result = bto_sema_check_spreads(sema, node);
	result = bto_sema_then(result, bto_sema_placeholders(sema, type, node, name, true));
	bto_sema_propagate(result);
	SKDArena* const scratch = skd_acquire_scratch(sema->ctx);
	const SKDType* instance = type;
	const SKDArg* given = SKD_NULLPTR;
	SKDArgs brackets;
	result = bto_sema_generic_args(sema, head, scratch, &brackets);
	result = bto_sema_then(result, bto_sema_instance_args(sema, node, type, scratch, &given));
	const SKDLength listed = bto_sema_type_param_count(type);
	if (bto_sema_ok(result) && skd_slice_length(brackets) != listed) {
		result = bto_sema_report_amount(sema, head, SKD_NULLPTR, name, SKD_STRING("has"), listed,
			SKD_STRING("generic parameter"), skd_slice_length(brackets));
	} else if (bto_sema_ok(result)) {
		const SKDArgs args = bto_sema_merge_generic_args(sema, type, brackets, given, scratch);
		const BTOSemaCall c = bto_sema_call_make(head, args, name);
		result = bto_sema_specialized(sema, &c, type, true, &instance);
	}
	bto_sema_release(sema, scratch);
	bto_sema_propagate(result);
	bto_sema_check_instance(sema, node, instance);
	return instance;
}

static const SKDType* bto_sema_instance_of(BTOSema* sema, const BTOASTNode* reference) {
	const SKDType* const type = bto_ast_expr(reference)->target->resolved;
	const SKDType* instance = type;
	if (reference->kind == BTO_AST_INSTANCE) {
		return bto_ast_child(reference, 0)->resolved;
	} else if (reference->count == 0) {
		return type;
	}
	SKDArena* const scratch = skd_acquire_scratch(sema->ctx);
	SKDArg* const args = BTO_SEMA_TEMP(sema, scratch, SKDArg, reference->count);
	for (SKDLength n = reference->count, i = 0; i < n; i++) {
		args[i] = bto_ast_arg(bto_ast_child(reference, i));
	}
	skd_type_substitute(&sema->ast->types, sema->ctx, type, args, &instance);
	bto_sema_release(sema, scratch);
	return instance;
}

// Check a call of a function by name, a method of the receiver, or a function value with a single
// signature.
SKD_NOINLINE static const SKDType* bto_sema_call(BTOSema* sema, BTOASTNode* call, BTOSemaWant want)
{
	BTOASTNode* const callee = bto_ast_child(call, 0);
	const SKDBool method = callee->kind == BTO_AST_FIELD_EXPR;
	const SKDBool instance = callee->kind == BTO_AST_INSTANCE;
	BTOSemaItems args = { SKD_NULLPTR, SKD_NULLPTR, SKD_NULLPTR, 0 };
	SKDArgs generic_args = { SKD_NULLPTR, 0 };
	const SKDType* receiver[2] = { SKD_NULLPTR, SKD_NULLPTR };
	BTOSemaRef ref = { 0, 0 };
	if (!method && !instance && callee->kind != BTO_AST_IDENT) {
		return bto_sema_error(sema, callee, "only a function can be called, by its name");
	}
	const SKDString name = bto_ast_ref(instance ? bto_ast_child(callee, 0) : callee)->name;
	if (!method && !instance && !bto_sema_find(sema, name, &ref)) {
		return bto_sema_report_unknown(sema, callee, BTO_SEMA_FUNCTION);
	}
	const SKDBool value =
		instance || (!method && bto_sema_symbol(sema, ref)->kind != BTO_SEMA_FUNCTION);
	SKDArena* const scratch = skd_acquire_scratch(sema->ctx);
	SKDVec(BTOSemaRef) refs = skd_acquire_scratch_vec(sema->ctx, BTOSemaRef, 8);
	const SKDType* signature = SKD_NULLPTR;
	const SKDType* result = SKD_NULLPTR;
	if (value) {
		signature = bto_sema_value(sema, callee, SKD_NULLPTR);
		result = signature->kind == SKD_TYPE_KIND_SIG
			? signature
			: bto_sema_error(sema, callee, "expected a function but found '{}'", signature);
	} else {
		result = method
			? bto_sema_receiver(sema, bto_ast_child(callee, 0), receiver)
			: bto_sema_generic_args(sema, callee, scratch, &generic_args);
		bto_sema_add_candidates(sema, ref.scope, name, method, &refs);
	}
	if (method && bto_sema_ok(result) && skd_vec_length(refs) == 0) {
		result = bto_sema_report_method(sema, callee, skd_type_nonref(result));
	}
	result = bto_sema_then(result, bto_sema_check_items(sema, call, 1, SKD_NULLPTR, false, &args));
	const BTOSemaCall c = {
		call, args.parts, args.types, args.count, generic_args, want,
		{ receiver[0], receiver[1] }, name
	};
	if (bto_sema_ok(result) && value) {
		// A constant of a function type stands for the function it was initialized with.
		const BTOASTNode* const target = bto_ast_expr(callee)->target;
		const BTOASTNode* const designated = target->kind == BTO_AST_CONST
			? bto_ast_expr(target)->target
			: SKD_NULLPTR;
		const BTOASTNode* const reference = instance ? callee : designated;
		BTOASTNode* const fn = reference ? bto_ast_expr(reference)->target : SKD_NULLPTR;
		const SKDType* const specialized = designated ? fn->resolved : SKD_NULLPTR;
		const SKDType* const known = reference ? bto_sema_instance_of(sema, reference) : signature;
		result = bto_sema_apply(sema, &c, fn, specialized, signature, known, false);
	} else if (bto_sema_ok(result)) {
		result = bto_sema_resolve_call(sema, &c, refs, skd_vec_length(refs));
	}
	bto_sema_release(sema, args.scratch);
	skd_release_scratch_vec(sema->ctx, refs);
	bto_sema_release(sema, scratch);
	return result;
}

static SKDLength bto_sema_overloads(BTOSema* sema, const BTOASTNode* node, SKDVec(BTOSemaRef)* refs)
{
	BTOSemaRef ref;
	*refs = skd_acquire_scratch_vec(sema->ctx, BTOSemaRef, 8);
	if (node->kind == BTO_AST_IDENT && bto_sema_find(sema, bto_ast_ref(node)->name, &ref)
	 && bto_sema_symbol(sema, ref)->kind == BTO_SEMA_FUNCTION)
	{
		bto_sema_add_candidates(sema, ref.scope, bto_ast_ref(node)->name, false, refs);
	}
	return skd_vec_length(*refs);
}

static SKDBool bto_sema_takes(BTOSema* sema, const BTOASTNode* node, const SKDType* want) {
	SKDVec(BTOSemaRef) refs;
	SKDBool found = false;
	for (SKDLength n = bto_sema_overloads(sema, node, &refs), i = 0; i < n; i++) {
		if (bto_sema_symbol(sema, refs[i])->type == want) {
			found = true;
			break;
		}
	}
	skd_release_scratch_vec(sema->ctx, refs);
	return found;
}

static const SKDType* bto_sema_valued(BTOSema* sema, BTOASTNode* node, const SKDType* type,
                                      SKDArgs generic_args, SKDBool complain,
                                      const SKDType** instance)
{
	const BTOSemaCall c = bto_sema_call_make(node, generic_args, bto_ast_ref(node)->name);
	const SKDType* plain = type;
	const SKDType* const result = bto_sema_specialized(sema, &c, type, complain, instance);
	bto_sema_propagate(result);
	skd_type_intern_sig(&sema->ast->types, sema->ctx, *instance, &plain);
	return plain;
}

// Functions whose only generics are their 'const' parameters can be passed whole, as a function
// type with the same 'const' parameters.
static const SKDType* bto_sema_whole(BTOSema* sema, const SKDType* type) {
	const SKDTypeSig* const s = skd_type_as_sig(type);
	const SKDLength n_consts = skd_type_fn_first(type) - skd_type_static_first(type);
	if (skd_slice_length(skd_type_generics(type)) != n_consts) {
		return SKD_NULLPTR;
	}
	const SKDSigSpec spec = {
		s->result, skd_type_params(s), skd_agg(SKDArgs){ SKD_NULLPTR, 0 }, s->consts, s->implicits,
		s->contexts, skd_type_is_const_fn(s)
	};
	const SKDType* const whole = bto_sema_intern_signature(sema, &spec);
	return skd_type_is_generic(whole) ? SKD_NULLPTR : whole;
}

// Choose the overload of 'refs' that a call with the parameters and results of the function type
// 'want' would choose.
SKD_NOINLINE static const BTOSemaSymbol* bto_sema_choose_value(BTOSema* sema, BTOASTNode* node,
                                                               const BTOSemaRef* refs,
                                                               const SKDBool* fit,
                                                               SKDLength n_overloads,
                                                               const SKDType* want,
                                                               SKDArena* scratch)
{
	const SKDTypes params = bto_sema_params(want);
	const SKDTypes results = skd_type_results(want);
	const SKDLength n_params = skd_slice_length(params);
	BTOASTPart* const parts = BTO_SEMA_TEMP(sema, scratch, BTOASTPart, n_params + 1);
	BTOSemaRef* const fitting = BTO_SEMA_TEMP(sema, scratch, BTOSemaRef, n_overloads + 1);
	const BTOSemaSymbol* found = SKD_NULLPTR;
	const SKDType* instance = SKD_NULLPTR;
	SKDLength n_fitting = 0;
	for skd_slice_enumerate(i, params) {
		const BTOASTPart part = { node, skd_slice_load(params, i), 0, i, i, 0 };
		parts[i] = part;
	}
	for (SKDLength i = 0; i < n_overloads; i++) {
		fitting[n_fitting] = refs[i];
		n_fitting += fit[i];
	}
	const BTOSemaWant wanted = { skd_slice_length(results), skd_slice_data(results), false };
	const SKDArgs deduced = { SKD_NULLPTR, 0 };
	const BTOSemaCall c = {
		node, parts, skd_slice_data(params), n_params, deduced, wanted,
		{ SKD_NULLPTR, SKD_NULLPTR }, bto_ast_ref(node)->name
	};
	const SKDType* const choice = bto_sema_nested(sema, node,
		bto_sema_choose(sema, &c, fitting, n_fitting, false, &found, &instance));
	return bto_sema_ok(choice) ? found : SKD_NULLPTR;
}

static const SKDType* bto_sema_overload_value(BTOSema* sema, BTOASTNode* node, BTOASTNode* instance,
                                              const SKDType* want)
{
	const SKDString name = bto_ast_ref(node)->name;
	const SKDLocation at = node->location[0];
	const BTOSemaSymbol* chosen = SKD_NULLPTR;
	const SKDType* specialized = SKD_NULLPTR;
	const SKDArg* values = SKD_NULLPTR;
	SKDArena* const scratch = skd_acquire_scratch(sema->ctx);
	SKDVec(BTOSemaRef) refs;
	SKDArgs brackets;
	SKDLength fits = 0;
	const SKDType* result = bto_sema_generic_args(sema, node, scratch, &brackets);
	if (bto_sema_ok(result) && instance) {
		result = bto_sema_check_spreads(sema, instance);
	}
	if (!bto_sema_ok(result)) {
		bto_sema_release(sema, scratch);
		return result;
	}
	const SKDLength n_overloads = bto_sema_overloads(sema, node, &refs);
	SKDBool* const fit = BTO_SEMA_TEMP(sema, scratch, SKDBool, n_overloads + 1);
	for (SKDLength i = 0; i < n_overloads; i++) {
		const BTOSemaSymbol* const symbol = bto_sema_resolve_function(sema, refs[i]);
		fit[i] = bto_sema_ok(bto_sema_placeholders(sema, symbol->type, instance, name, false));
		fits += fit[i];
		chosen = fit[i] || n_overloads == 1 ? symbol : chosen;
	}
	chosen = n_overloads == 1 || (instance && fits == 1) ? chosen : SKD_NULLPTR;
	if (instance && fits != 0) {
		result = bto_sema_instance_args(sema, instance, fits == 1 ? chosen->type : SKD_NULLPTR,
			scratch, &values);
	}
	if (!chosen && want && want->kind == SKD_TYPE_KIND_SIG && bto_sema_ok(result)) {
		// The overload is accepted only when it is exactly the wanted type.
		const BTOSemaSymbol* const found =
			bto_sema_choose_value(sema, node, refs, fit, n_overloads, want, scratch);
		const SKDArgs args = found
			? bto_sema_merge_generic_args(sema, found->type, brackets, values, scratch)
			: brackets;
		const SKDType* const plain = found
			? bto_sema_valued(sema, node, found->type, args, false, &specialized)
			: SKD_NULLPTR;
		chosen = plain == want ? found : SKD_NULLPTR;
	}
	skd_release_scratch_vec(sema->ctx, refs);
	const SKDLength n_type_params = chosen ? bto_sema_type_param_count(chosen->type) : 0;
	const BTOSemaCall c = bto_sema_call_make(node, brackets, name);
	const SKDType* const whole = !instance && chosen && bto_sema_ok(chosen->type)
	                          && skd_type_has_consts(chosen->type) && node->count == 0
		? bto_sema_whole(sema, chosen->type)
		: SKD_NULLPTR;
	if (!bto_sema_ok(result)) {
	} else if (!chosen && instance && fits == 0) {
		result = bto_sema_error(sema, node, "no overload of '{}' has these 'const' parameters", name);
	} else if (!chosen && !want && !instance) {
		bto_sema_release(sema, scratch);
		return bto_sema_new_var(sema, node, BTO_SEMA_OVERLOAD, SKD_NULLPTR);
	} else if (!chosen) {
		result = want
			? bto_sema_error(sema, node, "no overload of '{}' is a '{}'", name, want)
			: bto_sema_error_help(sema, node, "give it a function type to pick one",
				"'{}' has several overloads", name);
	} else if (!bto_sema_ok(chosen->type)) {
		result = chosen->type;
	} else if (bto_ast_attr(chosen->node, BTO_ATTR_OPCODE)) {
		result = bto_sema_error(sema, node, "'{}' is a builtin and can't be a value", name);
	} else if (n_type_params != 0 && node->count == 0) {
		result = bto_sema_error(sema, node, "'{}' is generic and can't be a value", name);
		bto_sema_help(sema, at, "give every generic argument, as in '{}![...]'", name);
	} else if (skd_type_takes_fns(chosen->type)) {
		result = bto_sema_error(sema, node, "'{}' takes functions and can't be a value", name);
	} else if (!instance && skd_type_has_consts(chosen->type) && !whole) {
		result = bto_sema_error(sema, node, "'{}' has 'const' parameters and can't be a value", name);
		bto_sema_help(sema, at, "write '{}!(...)' with '_' for each run-time parameter", name);
	} else if (fits == 0) {
		result = bto_sema_placeholders(sema, chosen->type, instance, name, true);
	} else if (bto_ast_attr(chosen->node, BTO_ATTR_STAGE)) {
		result = bto_sema_error(sema, node, "an entry point can't be a value");
	} else if (n_type_params != node->count) {
		result = bto_sema_report_amount(sema, c.node, SKD_NULLPTR, c.name, SKD_STRING("has"),
			n_type_params, SKD_STRING("generic parameter"), skd_slice_length(c.generic_args));
	} else if (whole) {
		result = whole;
	} else {
		const SKDArgs args =
			bto_sema_merge_generic_args(sema, chosen->type, brackets, values, scratch);
		result = bto_sema_valued(sema, node, chosen->type, args, true, &specialized);
	}
	bto_sema_release(sema, scratch);
	bto_sema_propagate(result);
	bto_ast_expr(node)->target = chosen->node;
	bto_sema_add_edge(sema, node, chosen->node, SKD_IR_SCOPE_THREAD, SKD_IR_STAGE_ALL);
	if (instance) {
		bto_ast_expr(instance)->target = chosen->node;
		bto_sema_annotate(sema, node, specialized);
	}
	return result;
}

SKD_NOINLINE static const SKDType* bto_sema_function_value(BTOSema* sema, BTOASTNode* node,
                                                           BTOASTNode* instance,
                                                           const SKDType* want)
{
	return bto_sema_nested(sema, node, bto_sema_overload_value(sema, node, instance, want));
}

SKD_NOINLINE static const SKDType* bto_sema_instance(BTOSema* sema, BTOASTNode* node,
                                                     const SKDType* want)
{
	BTOASTNode* const head = bto_ast_child(node, 0);
	const SKDString name = bto_ast_ref(head)->name;
	BTOSemaRef ref;
	if (!bto_sema_find(sema, name, &ref)) {
		return bto_sema_report_unknown(sema, head, BTO_SEMA_FUNCTION);
	}
	const BTOSemaSymbol* const symbol = bto_sema_symbol(sema, ref);
	const SKDString noun = bto_sema_kind_name(symbol);
	return symbol->kind == BTO_SEMA_FUNCTION
		? bto_sema_function_value(sema, head, node, want)
		: bto_sema_report_sort(sema, head, SKD_STRING("a function"), noun, name, symbol->type);
}

SKD_NOINLINE static const SKDType* bto_sema_ident(BTOSema* sema, BTOASTNode* node,
                                                  const SKDType* want)
{
	BTOSemaRef ref;
	if (!bto_sema_find(sema, bto_ast_ref(node)->name, &ref)) {
		return bto_sema_report_unknown(sema, node, BTO_SEMA_VALUE);
	}
	const BTOSemaSymbol* const symbol = bto_sema_symbol(sema, ref);
	if (node->count != 0 && symbol->kind != BTO_SEMA_FUNCTION) {
		return bto_sema_error(sema, node,
			"generic arguments only go on a function or a struct being built");
	}
	if (symbol->kind == BTO_SEMA_FUNCTION) {
		return bto_sema_function_value(sema, node, SKD_NULLPTR, want);
	}
	const SKDType* const type = symbol->kind == BTO_SEMA_CONST || symbol->kind == BTO_SEMA_FEATURE
		? bto_sema_resolve(sema, ref)
		: symbol->type;
	if (!bto_sema_ok(type)) {
		return type;
	} else if (symbol->kind == BTO_SEMA_TYPE || symbol->kind == BTO_SEMA_FEATURE) {
		const SKDString noun = bto_sema_kind_name(symbol);
		const SKDString name = bto_ast_ref(node)->name;
		const SKDType* const error =
			bto_sema_report_sort(sema, node, SKD_STRING("a value"), noun, name, type);
		if (symbol->kind == BTO_SEMA_FEATURE && skd_type_length(type) != 0) {
			const SKDString field = skd_type_name(type, 0);
			bto_sema_help(sema, node->location[0], "read one of its fields, as in '{}.{}'", name, field);
		}
		return error;
	}
	BTOASTNode* const target = symbol->node;
	bto_ast_expr(node)->target = target;
	if (symbol->kind == BTO_SEMA_CONST && type->kind == SKD_TYPE_KIND_SIG) {
		bto_sema_add_edge(sema, node, bto_ast_designated(target), SKD_IR_SCOPE_THREAD,
			SKD_IR_STAGE_ALL);
	}
	return type;
}

SKD_NOINLINE static const SKDType* bto_sema_struct_field(BTOSema* sema, BTOASTNode* node,
                                                         const SKDType* base)
{
	const BTOASTRef* const ref = bto_ast_ref(node);
	SKDUint32 context = 0;
	if (skd_type_input(base, ref->index, &context)) {
		const SKDUint8 stages = skd_ir_context_row((SKDIRContext)context)->stages;
		bto_sema_add_edge(sema, node, SKD_NULLPTR, SKD_IR_SCOPE_THREAD, stages);
	}
	return skd_type_member(base, ref->index);
}

static const SKDType* bto_sema_enumerator(BTOSema* sema, BTOASTNode* node,
                                          const SKDType* enumeration)
{
	BTOASTRef* const ref = bto_ast_ref(node);
	const SKDString name = ref->name;
	SKDLength index = 0;
	if (bto_sema_find_name(sema, enumeration, name, &index)) {
		ref->index = index;
		return enumeration;
	}
	const SKDBool field = enumeration->kind == SKD_TYPE_KIND_STRUCT;
	const SKDString what = field ? SKD_STRING("field") : SKD_STRING("enumerator");
	BTOSemaTypo typo = bto_sema_typo_make(name);
	for (SKDLength n = skd_type_name_count(enumeration), i = 0;
	     i < n && bto_sema_typo_add(sema, &typo, skd_type_name(enumeration, i)); i++)
	{
	}
	return bto_sema_error_typo(sema, ref->at, typo, "'{}' has no {} '{}'", enumeration, what, name);
}

SKD_NOINLINE static const SKDType* bto_sema_swizzle(BTOSema* sema, BTOASTNode* node,
                                                    const SKDType* vector)
{
	const SKDString name = bto_ast_ref(node)->name;
	const SKDType* const lane = skd_type_member(vector, 0);
	const SKDArg count = skd_type_count_arg(vector);
	const BTOAffine lanes = bto_sema_count_form(sema, count, 0);
	const SKDLocation at = bto_ast_ref(node)->at;
	SKDUint32 chosen = 0;
	if (skd_string_length(name) > 4) {
		return bto_sema_error_at(sema, at, "'{}' is too long to be a swizzle", name);
	}
	for skd_slice_each(const SKDUint8, elem, name) {
		SKDUint32 set = 0;
		SKDUint32 idx = 0;
		if (!bto_sema_decode_swizzle(*elem, &set, &idx) || (set != 0 && chosen != 0 && set != chosen)) {
			return bto_sema_error_at(sema, at, "'{}' is not a swizzle of 'xyzw' or 'rgba'", name);
		} else if (set == 0) {
			continue;
		}
		const BTOAffine position = bto_affine_exact(idx);
		BTOSemaBuffer spelled;
		SKDStream* const stream = bto_sema_stream(&spelled);
		const SKDString letter = skd_string_make((SKDUint8*)elem, 1);
		if (skd_arg_has_value(count)) {
			skd_fmt(stream, "'{}' is out of range for '{}'", letter, vector);
		} else {
			skd_fmt(stream, "'{}' is out of range", letter);
		}
		const SKDString problem = bto_sema_text(&spelled);
		const SKDType* const result = bto_sema_check_index(sema, at, &position, &lanes, problem);
		bto_sema_propagate(result);
		chosen = set;
	}
	return skd_string_length(name) == 1
		? lane
		: bto_sema_counted(sema, SKD_TYPE_KIND_VECTOR, lane, skd_string_length(name));
}

SKD_NOINLINE static const SKDType* bto_sema_field(BTOSema* sema, BTOASTNode* node) {
	BTOASTNode* const base = bto_ast_child(node, 0);
	BTOSemaRef ref;
	const SKDBool found = base->kind == BTO_AST_IDENT
	                   && bto_sema_find(sema, bto_ast_ref(base)->name, &ref);
	const BTOSemaKind kind = found ? bto_sema_symbol(sema, ref)->kind : BTO_SEMA_VALUE;
	const SKDType* value = SKD_NULLPTR;
	if (kind == BTO_SEMA_TYPE || kind == BTO_SEMA_FEATURE) {
		value = bto_sema_resolve(sema, ref);
		if (!bto_sema_ok(value)) {
			return value;
		} else if (kind == BTO_SEMA_TYPE && value->kind != SKD_TYPE_KIND_ENUM) {
			return bto_sema_error(sema, base, "expected an enum but found '{}'", value);
		}
		bto_ast_expr(base)->target = bto_sema_symbol(sema, ref)->node;
		bto_sema_annotate(sema, base, value);
		if (kind == BTO_SEMA_TYPE) {
			return bto_sema_enumerator(sema, node, value);
		}
	} else {
		bto_sema_mark(sema, BTO_SEMA_PLACE, true);
		value = skd_type_nonref(bto_sema_value(sema, base, SKD_NULLPTR));
	}
	if (value->kind == SKD_TYPE_KIND_VECTOR) {
		return bto_sema_swizzle(sema, node, value);
	} else if (value->kind != SKD_TYPE_KIND_STRUCT) {
		return bto_sema_error(sema, node, "'{}' has no fields", value);
	} else if (!bto_sema_ok(bto_sema_enumerator(sema, node, value))) {
		return &SKD_TYPE_POISON;
	}
	return bto_sema_struct_field(sema, node, value);
}

static const SKDType* bto_sema_check_key(BTOSema* sema, BTOASTNode* node, const SKDType* want) {
	const SKDType* const result = bto_sema_check_items(sema, node, 1, want, false, SKD_NULLPTR);
	bto_sema_propagate(result);
	if (bto_ast_count_items(node, 1) != 1) {
		const SKDType* const base = skd_type_nonref(bto_ast_child(node, 0)->resolved);
		return bto_sema_error(sema, node, "'{}' accepts one index", base);
	}
	const BTOASTPart first = bto_ast_part_first(node, 1);
	const SKDType* const key = bto_sema_default_var(sema, first.type);
	return want && want != key ? bto_sema_check(sema, first.item, want, key) : key;
}

static const SKDType* bto_sema_integer_index(BTOSema* sema, BTOASTNode* node) {
	const SKDType* const idx = bto_sema_check_key(sema, node, SKD_NULLPTR);
	return bto_sema_scalar_like(idx, SKD_KINDS_INT)
		? idx
		: bto_sema_error(sema, bto_ast_child(node, 1), "an index must be an integer, not '{}'", idx);
}

// Check the number of coordinates given to 'image' and make the type of the texel read.
SKD_NOINLINE static const SKDType* bto_sema_texel_type(BTOSema* sema, BTOASTNode* node,
                                                       const SKDType* image, SKDBool sample,
                                                       SKDLength count)
{
	const SKDTypeImage* const img = skd_type_as_image(image);
	const SKDUint32 dimensions = skd_type_coordinates(image);
	const SKDBool storage = skd_type_is_image(image);
	const SKDString coordinates = dimensions == 1
		? SKD_STRING("coordinate")
		: SKD_STRING("coordinates");
	const SKDUint64 want = (SKDUint64)dimensions;
	const SKDUint64 have = (SKDUint64)count;
	if (!storage && skd_type_is_cube(img)) {
		return bto_sema_error(sema, node, "a '{}' has no texels to read by coordinate", image);
	} else if (count == dimensions + 1 && storage) {
		return bto_sema_error_note(sema, node, "storage images are read at the level of their binding",
			"a storage image takes no level");
	} else if (count == dimensions + 1 && skd_type_is_multisampled(img)) {
		return bto_sema_error_note(sema, node, "multisampled textures have one level",
			"a multisampled texture takes no level");
	} else if (storage && count != dimensions) {
		return bto_sema_error(sema, node, "this image requires {} {}, not {}", want, coordinates, have);
	} else if (count != dimensions && count != dimensions + 1) {
		return bto_sema_error(sema, node,
			"this texture requires {} {} and then an optional level, not {}", want, coordinates, have);
	} else if (skd_type_is_multisampled(img) && !sample) {
		return bto_sema_error(sema, node,
			"a texel of a multisampled image needs a sample index after it");
	}
	const SKDType* const scalar = img->texel;
	const SKDType* const texel = bto_sema_counted(sema, SKD_TYPE_KIND_VECTOR, scalar, 4);
	return skd_type_is_multisampled(img)
		? bto_sema_repeat(sema, SKD_TYPE_KIND_ARRAY, texel, skd_type_image_arg(image, 1))
		: texel;
}

// Check the texel read img[x, y]. A texel is four lanes of the scalar type of the image and a
// multisampled image is read as an array of texels with one per sample.
SKD_NOINLINE static const SKDType* bto_sema_texel(BTOSema* sema, BTOASTNode* node,
                                                  const SKDType* image, SKDBool sample)
{
	const SKDType* result = bto_sema_check_items(sema, node, 1, SKD_NULLPTR, false, SKD_NULLPTR);
	bto_sema_propagate(result);
	SKDLength count = 0;
	for bto_ast_each_part(it, node, 1) {
		const SKDType* type = bto_sema_default_var(sema, it.type);
		if (!bto_sema_scalar_like(type, SKD_KINDS_INT)) {
			type = bto_sema_error(sema, it.item, "a coordinate must be an integer, not '{}'", type);
		}
		result = bto_sema_join(type, result);
		count++;
	}
	return bto_sema_then(result, bto_sema_texel_type(sema, node, image, sample, count));
}

static const SKDType* bto_sema_check_bounds(BTOSema* sema, BTOASTNode* idx, const SKDType* base,
                                            SKDUint64 open)
{
	const SKDArg arg = base->kind == SKD_TYPE_KIND_IMAGE
		? skd_type_image_arg(base, 0)
		: skd_type_count_arg(base);
	const BTOAffine length = bto_sema_count_form(sema, arg, open);
	BTOAffine index;
	BTOSemaBuffer spelled;
	if (!bto_sema_form(sema, idx, &index)) {
		return &SKD_TYPE_VOID;
	}
	const SKDString problem = bto_sema_index_problem(&spelled, &index, idx);
	return bto_sema_check_index(sema, idx->location[0], &index, &length, problem);
}

SKD_NOINLINE static const SKDType* bto_sema_index(BTOSema* sema, BTOASTNode* node) {
	const SKDBool sample = bto_sema_has(sema, BTO_SEMA_SAMPLE);
	bto_sema_mark(sema, BTO_SEMA_SAMPLE, bto_ast_child(node, 0)->kind == BTO_AST_INDEX);
	bto_sema_mark(sema, BTO_SEMA_PLACE, true);
	const SKDType* have = bto_sema_value(sema, bto_ast_child(node, 0), SKD_NULLPTR);
	const SKDType* const base = skd_type_nonref(have);
	bto_sema_mark(sema, BTO_SEMA_SAMPLE, false);
	if (base->kind == SKD_TYPE_KIND_IMAGE && !skd_type_is_layered(base)) {
		return bto_sema_texel(sema, node, base, sample);
	} else if (node->count != 2) {
		return bto_sema_error(sema, node, "'{}' accepts one index", base);
	}
	BTOASTNode* const idx = bto_ast_child(node, 1);
	const SKDUint64 limit = bto_ast_is_sample(node) ? SKD_IR_SAMPLE_LIMIT : 0x100000000ull;
	switch (base->kind) {
	case SKD_TYPE_KIND_ARRAY: case SKD_TYPE_KIND_VECTOR: case SKD_TYPE_KIND_MATRIX:
		have = bto_sema_integer_index(sema, node);
		have = bto_sema_then(have, bto_sema_check_bounds(sema, idx, base, limit));
		return bto_sema_join(have, skd_type_member(base, 0));
	case SKD_TYPE_KIND_TABLE:
		have = bto_sema_check_key(sema, node, skd_type_key(base));
		return bto_sema_join(have, skd_type_elem(base));
	case SKD_TYPE_KIND_IMAGE:
		have = bto_sema_integer_index(sema, node);
		have = bto_sema_then(have, bto_sema_check_bounds(sema, idx, base, 0x80000000u));
		return bto_sema_then(have, bto_sema_layered(sema, base, bto_sema_count(sema, 0), false));
	default: return bto_sema_error(sema, node, "'{}' cannot be indexed", base);
	}
}

static SKDBool bto_sema_uncounted(const SKDType* aggregate) {
	if (!skd_type_is_counted(aggregate)) {
		return false;
	} else if (!skd_type_has_count(aggregate)) {
		return true;
	}
	return aggregate->kind == SKD_TYPE_KIND_MATRIX
	    && !skd_type_has_count(skd_type_member(aggregate, 0));
}

// Give the type filled by '{ ... }' for 'aggregate'. A sampled texture is filled as a tuple of a
// texture and a sampler and any other type as itself.
static const SKDType* bto_sema_slots(BTOSema* sema, const SKDType* aggregate) {
	if (!skd_type_is_sampled(aggregate)) {
		return aggregate;
	}
	const SKDTypeImage* const img = skd_type_as_image(aggregate);
	const SKDImageInfo info = {
		img->dimensions, SKD_IMAGE_TEXTURE, skd_type_is_layered(img), skd_type_is_multisampled(img)
	};
	const SKDType* const texture = bto_sema_image(sema, img->texel, info,
		skd_type_image_arg(aggregate, 0), skd_type_image_arg(aggregate, 1));
	const SKDType* const parts[2] = { texture, &SKD_TYPE_SAMPLER };
	return bto_sema_intern_tuple(sema, parts, 2);
}

// Test if 'type' is written '[array; ?]T' for a length given by the initializer.
static SKDBool bto_sema_is_inferred(const BTOASTNode* type) {
	return type && type->kind == BTO_AST_TYPE_BRACKET && type->op == BTO_BRACKET_ARRAY
	    && bto_ast_child(type, 0)->op == BTO_TOKEN_QUESTION;
}

SKD_NOINLINE static const SKDType* bto_sema_inferred(BTOSema* sema, BTOASTNode* node,
                                                     BTOASTNode* type)
{
	const SKDType* const open = bto_sema_array(sema, bto_ast_child(type, 1), bto_sema_count(sema, 0));
	SKDLength n_items = 0;
	const SKDType* const result = bto_sema_then(open, bto_sema_fill(sema, node, open, &n_items));
	if (!bto_sema_ok(result)) {
		return result;
	} else if (n_items == 0) {
		return bto_sema_error(sema, node, "'[array; ?]' needs at least one element");
	}
	const SKDType* const elem = skd_type_elem(open);
	return bto_sema_annotate(sema, type, bto_sema_counted(sema, SKD_TYPE_KIND_ARRAY, elem, n_items));
}

SKD_NOINLINE static const SKDType* bto_sema_deduce_struct(BTOSema* sema, BTOASTNode* node,
                                                          const SKDType** aggregate,
                                                          SKDLength* n_items)
{
	BTOASTNode* const name = bto_ast_expr(node)->type;
	BTOSemaItems items;
	SKDArgs generic_args = { SKD_NULLPTR, 0 };
	const SKDType* result = bto_sema_check_items(sema, node, 0, SKD_NULLPTR, false, &items);
	result = bto_sema_then(result, bto_sema_generic_args(sema, name, items.scratch, &generic_args));
	const BTOSemaCall c = {
		node, items.parts, items.types, items.count, generic_args, { 0, SKD_NULLPTR, false },
		{ SKD_NULLPTR, SKD_NULLPTR }, bto_ast_ref(name)->name
	};
	const SKDType* const declared = *aggregate;
	result = bto_sema_then(result, bto_sema_instantiate(sema, &c, declared, false, true, aggregate));
	if (bto_sema_ok(result) && items.count == skd_type_length(declared)) {
		result = bto_sema_match_args(sema, &c, *aggregate, true);
	}
	*n_items = items.count;
	bto_sema_annotate(sema, name, *aggregate);
	bto_sema_release(sema, items.scratch);
	return result;
}

// Check a range in 'for ... in', allowing dynamic or constant integer bounds of the same type.
SKD_NOINLINE static const SKDType* bto_sema_range_bounds(BTOSema* sema, BTOASTNode* node) {
	if (node->count == 1) {
		return bto_sema_error(sema, node, "open ranges are only allowed in domains");
	}
	BTOASTNode* const low = bto_ast_child(node, 0);
	BTOASTNode* const high = bto_ast_child(node, 1);
	const SKDType* lhs = bto_sema_expression(sema, low, SKD_NULLPTR);
	const SKDType* rhs = bto_sema_expression(sema, high, SKD_NULLPTR);
	bto_sema_unify_operands(sema, low, high, &lhs, &rhs);
	lhs = bto_sema_default_var(sema, lhs);
	rhs = bto_sema_default_var(sema, rhs);
	if (!bto_sema_ok(lhs) || !bto_sema_ok(rhs)) {
		return &SKD_TYPE_POISON;
	} else if (lhs != rhs) {
		return bto_sema_error(sema, high, "expected '{}' but found '{}'", lhs, rhs);
	} else if (!bto_sema_scalar_like(lhs, SKD_KINDS_INT)) {
		return bto_sema_error(sema, node, "ranges can only be of integer type");
	}
	const SKDConst* const first = bto_sema_folded(sema, low);
	const SKDConst* const last = bto_sema_folded(sema, high);
	if (first && last && node->op == BTO_TOKEN_IRANGE) {
		const SKDScalarType scalar = skd_type_scalar_of(lhs);
		const SKDUint64 from = *skd_slice_data(first->values);
		const SKDUint64 to = *skd_slice_data(last->values);
		const SKDUint64 mask = scalar.bits == 64 ? ~0ull : 0xffffffffull;
		if (skd_type_domain_compare(scalar, from, to) <= 0 && ((to - from) & mask) == mask) {
			return bto_sema_error(sema, node, "range has too many values");
		}
	}
	return bto_sema_annotate(sema, node, lhs);
}

// Check a range in a spread ('...a..=b'), producing its array type without materializing its lanes.
SKD_NOINLINE static const SKDType* bto_sema_range(BTOSema* sema, BTOASTNode* node,
                                                  const SKDType* elem)
{
	if (node->count == 1) {
		return bto_sema_error(sema, node, "open ranges are only allowed in domains");
	}
	BTOASTNode* const low = bto_ast_child(node, 0);
	BTOASTNode* const high = bto_ast_child(node, 1);
	const SKDType* type = bto_sema_constant_expression(sema, low, elem);
	type = bto_sema_then(type, bto_sema_constant_expression(sema, high, type));
	type = bto_sema_default_var(sema, type);
	if (!bto_sema_ok(type)) {
		return type;
	} else if (!bto_sema_scalar_like(type, SKD_KINDS_INT)) {
		return bto_sema_error(sema, node, "ranges can only be of integer type");
	} else if (!bto_sema_ok(bto_sema_fold(sema, low)) || !bto_sema_ok(bto_sema_fold(sema, high))) {
		return &SKD_TYPE_POISON;
	}
	const SKDUint64 from = *skd_slice_data(low->constant->values);
	const SKDUint64 to = *skd_slice_data(high->constant->values);
	const SKDBool inclusive = node->op == BTO_TOKEN_IRANGE;
	const SKDType* const order =
		bto_sema_check_range_order(sema, node, skd_type_scalar_of(type), from, to);
	bto_sema_propagate(order);
	const SKDArg count = bto_sema_count(sema, SKD_MIN(to - from, SKD_CONST_LIMIT) + inclusive);
	const SKDType* const array = bto_sema_repeat(sema, SKD_TYPE_KIND_ARRAY, type, count);
	if (!skd_const_bounded(array)) {
		return bto_sema_error(sema, node, "constant has too many values");
	}
	return bto_sema_annotate(sema, node, array);
}

static SKDString bto_sema_print_key(BTOSemaBuffer* buffer, const SKDType* aggregate,
                                    SKDUint64 position)
{
	SKDStream* const stream = bto_sema_stream(buffer);
	const SKDType* const keys = aggregate->kind == SKD_TYPE_KIND_TABLE
		? skd_type_key(aggregate)
		: aggregate;
	if (keys->kind == SKD_TYPE_KIND_STRUCT || keys->kind == SKD_TYPE_KIND_ENUM) {
		skd_fmt(stream, ".{}", skd_type_name(keys, (SKDLength)position));
	} else if (keys->kind == SKD_TYPE_KIND_DOMAIN) {
		bto_sema_print_value(stream, skd_type_scalar_of(keys).kind, skd_type_domain_at(keys, position));
	} else {
		skd_fmt(stream, "{}", position);
	}
	return bto_sema_text(buffer);
}

SKD_NOINLINE static const SKDType* bto_sema_find_field_position(BTOSema* sema,
                                                                const SKDType* aggregate,
                                                                const BTOASTNode* key,
                                                                SKDUint64* position)
{
	SKDLength field = 0;
	if (skd_type_length(aggregate) == 0) {
		return bto_sema_error(sema, key, "'{}' has no fields", aggregate);
	} else if (key->kind != BTO_AST_SELECTOR) {
		const SKDString first = skd_type_name(aggregate, 0);
		return bto_sema_error(sema, key, "'{}' is keyed by field names, as in '.{}'", aggregate, first);
	}
	const SKDString name = bto_ast_ref(key)->name;
	if (!bto_sema_find_name(sema, aggregate, name, &field)) {
		return bto_sema_error(sema, key, "'{}' has no key '.{}'", aggregate, name);
	}
	*position = field;
	return &SKD_TYPE_VOID;
}

SKD_NOINLINE static const SKDType* bto_sema_find_positions(BTOSema* sema, const SKDType* aggregate,
                                                           BTOASTNode* key, SKDUint64* first,
                                                           SKDUint64* last)
{
	const SKDType* const keys = aggregate->kind == SKD_TYPE_KIND_TABLE
		? skd_type_key(aggregate)
		: SKD_NULLPTR;
	const SKDBool range = key->kind == BTO_AST_RANGE;
	BTOASTNode* const low = range ? bto_ast_child(key, 0) : key;
	BTOASTNode* const high = range && key->count == 2 ? bto_ast_child(key, 1) : low;
	if (aggregate->kind == SKD_TYPE_KIND_STRUCT) {
		const SKDType* const found = bto_sema_find_field_position(sema, aggregate, key, first);
		*last = *first;
		return found;
	} else if (range && keys && (keys->kind != SKD_TYPE_KIND_DOMAIN || skd_type_is_float(keys))) {
		return bto_sema_error(sema, key, "'{}' cannot be keyed by a range", aggregate);
	} else if (range && key->count == 1) {
		return bto_sema_error(sema, key, "open ranges are only allowed in domains");
	}
	const SKDType* const want = keys && range ? skd_type_underlying(keys) : keys;
	const SKDType* have = bto_sema_constant_expression(sema, low, want);
	have = range ? bto_sema_then(have, bto_sema_constant_expression(sema, high, have)) : have;
	have = bto_sema_default_var(sema, have);
	have = range ? bto_sema_annotate(sema, key, have) : have;
	if (!bto_sema_ok(have)) {
		return have;
	} else if (!keys && !bto_sema_scalar_like(have, SKD_KINDS_INT)) {
		return bto_sema_error(sema, low, "an index must be an integer, not '{}'", have);
	} else if (!bto_sema_ok(bto_sema_fold(sema, low)) || !bto_sema_ok(bto_sema_fold(sema, high))) {
		return &SKD_TYPE_POISON;
	}
	const SKDScalarType scalar = skd_type_scalar_of(have);
	const SKDUint64 from = *skd_slice_data(low->constant->values);
	const SKDUint64 end = *skd_slice_data(high->constant->values);
	const SKDType* const order = range
		? bto_sema_check_range_order(sema, key, scalar, from, end)
		: &SKD_TYPE_VOID;
	*first = from;
	*last = end - (range && key->op == BTO_TOKEN_XRANGE);
	if (!bto_sema_ok(order)) {
		return order;
	} else if (keys && keys->kind == SKD_TYPE_KIND_ENUM) {
		skd_type_enum_find(keys, (SKDSint64)from, first);
		*last = *first;
	} else if (keys && !skd_type_domain_find_range(keys, from, *last, first, last)) {
		return bto_sema_error(sema, key, "'{}' has no key in this range", aggregate);
	} else if (!keys && scalar.kind == SKD_SCALAR_KIND_SINT && (SKDSint64)from < 0) {
		return bto_sema_error(sema, low, "'{}' has no key '{}'", aggregate, (SKDSint64)from);
	} else if (!keys && *last >= skd_type_length(aggregate)) {
		return bto_sema_error(sema, high, "'{}' has no key '{}'", aggregate, *last);
	}
	return &SKD_TYPE_VOID;
}

SKD_NOINLINE static const SKDType* bto_sema_check_key_value(BTOSema* sema, const SKDType* aggregate,
                                                            BTOASTNode* item, BTOSemaSpan* span)
{
	SKDUint64* const first = &span->first;
	span->item = item;
	if (item->kind != BTO_AST_KEY_VALUE) {
		return bto_sema_error(sema, item, "keyed and positional values cannot be mixed");
	}
	BTOASTNode* const key = bto_ast_child(item, 0);
	if (!bto_sema_nest(sema, item)) {
		return item->resolved;
	}
	const SKDType* const positions =
		bto_sema_find_positions(sema, aggregate, key, first, &span->last);
	const SKDType* const want = bto_sema_ok(positions)
		? skd_type_member(aggregate, *first)
		: SKD_NULLPTR;
	bto_sema_annotate(sema, item, bto_sema_value(sema, bto_ast_child(item, 1), want));
	return bto_sema_unnest(sema, bto_sema_join(positions, item->resolved));
}

static SKDSint32 bto_sema_span_compare(const void* udata, const void* a, const void* b) {
	const SKDUint64 x = ((const BTOSemaSpan*)a)->first;
	const SKDUint64 y = ((const BTOSemaSpan*)b)->first;
	(void)udata;
	return SKD_COMPARE(x, y);
}

// Check that 'spans', sorted by key, cover every key of 'aggregate' exactly once.
SKD_NOINLINE static const SKDType* bto_sema_check_key_cover(BTOSema* sema, BTOASTNode* node,
                                                            const SKDType* aggregate,
                                                            const BTOSemaSpan* spans)
{
	const SKDType* result = aggregate;
	SKDUint64 next = 0;
	BTOSemaBuffer spelled;
	for (SKDLength n = node->count, i = 0; i < n; i++) {
		const BTOSemaSpan span = spans[i];
		if (span.first < next) {
			const SKDString key = bto_sema_print_key(&spelled, aggregate, span.first);
			result = bto_sema_error(sema, bto_ast_child(span.item, 0), "duplicate key '{}'", key);
		} else if (span.first > next) {
			const SKDString key = bto_sema_print_key(&spelled, aggregate, next);
			result = bto_sema_error(sema, node, "missing key '{}'", key);
		}
		next = SKD_MAX(next, span.last + 1);
		bto_ast_slots(node)[i] = span.item;
		bto_ast_ref(span.item)->index = (SKDUint32)(span.last - span.first + 1);
	}
	if (next < skd_type_length(aggregate)) {
		const SKDString key = bto_sema_print_key(&spelled, aggregate, next);
		result = bto_sema_error(sema, node, "missing key '{}'", key);
	}
	return result;
}

SKD_NOINLINE static const SKDType* bto_sema_fill(BTOSema* sema, BTOASTNode* list,
                                                 const SKDType* aggregate, SKDLength* n_slots)
{
	const SKDBool keyed = bto_sema_has_kind(bto_ast_children(list), BTO_AST_KEY_VALUE);
	const SKDBool components = skd_type_is_vector_or_matrix(aggregate);
	const SKDType* const component = components ? skd_type_scalar_part(aggregate) : SKD_NULLPTR;
	const BTOASTNode* reported = SKD_NULLPTR;
	*n_slots = 0;
	if (keyed) {
		SKDArena* const scratch = skd_acquire_scratch(sema->ctx);
		BTOSemaSpan* const spans = BTO_SEMA_TEMP(sema, scratch, BTOSemaSpan, list->count);
		BTOSemaSpan* const spare = BTO_SEMA_TEMP(sema, scratch, BTOSemaSpan, list->count);
		const SKDType* result = aggregate;
		for (SKDLength n = list->count, i = 0; i < n; i++) {
			BTOASTNode* const item = bto_ast_child(list, i);
			result = bto_sema_join(bto_sema_check_key_value(sema, aggregate, item, &spans[i]), result);
		}
		if (bto_sema_ok(result)) {
			skd_sort(spans, spare, list->count, sizeof *spans, bto_sema_span_compare, SKD_NULLPTR);
			result = bto_sema_check_key_cover(sema, list, aggregate, spans);
		}
		bto_sema_release(sema, scratch);
		*n_slots = components ? skd_const_count(aggregate) : skd_type_length(aggregate);
		return result;
	}
	const SKDType* result =
		bto_sema_check_items(sema, list, 0, component ? SKD_NULLPTR : aggregate, false, SKD_NULLPTR);
	bto_sema_propagate(result);
	for bto_ast_each_part(it, list, 0) {
		const SKDType* const want = component ? component : bto_sema_member_type(aggregate, it.slot);
		const SKDType* have = component && bto_sema_var(sema, it.type)
			? bto_sema_check(sema, it.item, component, it.type)
			: bto_sema_default_var(sema, it.type);
		const SKDBool lanes = component && have->kind == SKD_TYPE_KIND_VECTOR
		                   && skd_type_scalar_part(have) == component;
		*n_slots += lanes ? skd_type_lanes(have) : 1;
		// Items other than spreads and components were checked against their slots already.
		if ((!component && it.item->kind != BTO_AST_SPREAD) || !want || want == have || lanes) {
			result = bto_sema_join(have, result);
		} else if (it.item != reported) {
			result = bto_sema_report_mismatch(sema, it.item, want, have);
			reported = it.item;
		} else {
			result = &SKD_TYPE_POISON;
		}
	}
	return result;
}

// Check that every component, field, or element of 'aggregate' is given by '{ ... }', or the
// texture and sampler of a sampled texture.
SKD_NOINLINE static const SKDType* bto_sema_check_item_count(BTOSema* sema, BTOASTNode* node,
                                                             const SKDType* aggregate,
                                                             SKDLength n_items)
{
	if (skd_type_is_sampled(aggregate)) {
		const SKDType* const texture = skd_type_member(bto_sema_slots(sema, aggregate), 0);
		return n_items == 2
			? aggregate
			: bto_sema_error(sema, node, "'{}' is built from a '{}' and a 'sampler'", aggregate, texture);
	}
	const SKDBool components = skd_type_is_vector_or_matrix(aggregate);
	const SKDLength length = components ? skd_const_count(aggregate) : skd_type_length(aggregate);
	const SKDString noun = components
		? SKD_STRING("component")
		: (aggregate->kind == SKD_TYPE_KIND_STRUCT ? SKD_STRING("field") : SKD_STRING("element"));
	return n_items == length
		? aggregate
		: bto_sema_report_amount(sema, node, aggregate, SKD_STRING(""), SKD_STRING("has"), length,
			noun, n_items);
}

SKD_NOINLINE static const SKDType* bto_sema_compound(BTOSema* sema, BTOASTNode* node,
                                                     const SKDType* want)
{
	BTOASTNode* const type = bto_ast_expr(node)->type;
	const SKDType* written = want;
	const SKDBool has_keys = bto_sema_has_kind(bto_ast_children(node), BTO_AST_KEY_VALUE);
	if (has_keys && bto_sema_is_inferred(type)) {
		return bto_sema_error(sema, node, "an initializer of '[array; ?]' cannot be keyed");
	} else if (bto_sema_is_inferred(type)) {
		return bto_sema_inferred(sema, node, type);
	} else if (type && type->kind == BTO_AST_TYPE_NAME) {
		const SKDType* const declared = bto_sema_find_type(sema, type);
		written = bto_sema_annotate(sema, type, bto_sema_is_template(declared)
			? declared
			: bto_sema_applied(sema, type, declared));
	} else if (type) {
		written = bto_sema_type(sema, type);
	}
	const SKDType* aggregate = written == want || (want && skd_type_is_bound(want))
		? written
		: bto_sema_place(sema, bto_ast_expr(node)->type, written, false, false);
	const SKDType* result = SKD_NULLPTR;
	SKDLength n_items = 0;
	if (!aggregate && !bto_ast_expr(node)->type) {
		return bto_sema_error(sema, node, "cannot tell the type of this '{{ ... }}'");
	} else if (bto_sema_uncounted(aggregate)) {
		return bto_sema_error(sema, node, "'{}' has a count that is not known here", aggregate);
	}
	const SKDType* const slots = bto_sema_slots(sema, aggregate);
	const SKDBool named = type && type->kind == BTO_AST_TYPE_NAME;
	const SKDBool deduced = named && bto_sema_is_template(aggregate);
	if (has_keys && deduced) {
		return bto_sema_error(sema, node, "the parameters of '{}' cannot be deduced from keys",
			aggregate);
	} else if (!skd_type_is_aggregate(slots)) {
		return bto_sema_error(sema, node, "'{}' cannot be built with '{{ ... }}'", aggregate);
	}
	result = deduced
		? bto_sema_deduce_struct(sema, node, &aggregate, &n_items)
		: bto_sema_fill(sema, node, slots, &n_items);
	return bto_sema_then(result, bto_sema_check_item_count(sema, node, aggregate, n_items));
}

static SKDUint32 bto_sema_operands(BTOTokenKind op) {
	const SKDOperatorRow* const row = skd_operator_row(bto_token_row(op)->op);
	return row->kinds | (row->enums ? BTO_SEMA_SELECTOR : 0u);
}

static const SKDType* bto_sema_arithmetic_rule(BTOSema* sema, BTOTokenKind op, const SKDType* lhs,
                                               const SKDType* rhs)
{
	const SKDType* const left = skd_type_scalar_part(lhs);
	const SKDUint32 kinds = skd_type_kinds(lhs);
	const SKDUint32 operands = bto_sema_operands(op);
	const SKDBool one = rhs->kind == SKD_TYPE_KIND_SCALAR || rhs->kind == SKD_TYPE_KIND_PARAM;
	SKDArg cols;
	SKDArg rows;
	if (!left || left != skd_type_scalar_part(rhs)) {
		return SKD_NULLPTR;
	}
	const SKDBool matrix = lhs->kind == SKD_TYPE_KIND_MATRIX || rhs->kind == SKD_TYPE_KIND_MATRIX;
	if ((kinds & ~operands) != 0 || (matrix && !skd_operator_row(bto_token_row(op)->op)->matrices)) {
		return SKD_NULLPTR;
	} else if (op == BTO_TOKEN_MUL && matrix && left != lhs && !one) {
		if (!skd_type_product(lhs, rhs, &cols, &rows)) {
			return SKD_NULLPTR;
		}
		const SKDType* const column = bto_sema_repeat(sema, SKD_TYPE_KIND_VECTOR, left, rows);
		return cols.type ? bto_sema_repeat(sema, SKD_TYPE_KIND_MATRIX, column, cols) : column;
	}
	// With types interned, equal types are the same object.
	return lhs == rhs || one
		? lhs
		: (left == lhs ? rhs : SKD_NULLPTR);
}

static const SKDType* bto_sema_rule(BTOSema* sema, BTOTokenKind op, const SKDType* lhs,
                                    const SKDType* rhs)
{
	const SKDUint32 operands = bto_sema_operands(op);
	const SKDUint32 kinds = skd_type_kinds(lhs);
	const SKDType* const boolean = &SKD_TYPE_B32;
	if (bto_parse_is(op, BTO_TOKEN_FLAG_LOGICAL)) {
		return lhs == rhs && bto_sema_scalar_like(lhs, SKD_KINDS_BOOL) ? lhs : SKD_NULLPTR;
	} else if (!bto_parse_is(op, BTO_TOKEN_FLAG_COMPARE)) {
		return bto_sema_arithmetic_rule(sema, op, lhs, rhs);
	} else if (lhs != rhs) {
		return SKD_NULLPTR;
	} else if (skd_type_is_key(lhs)) {
		return operands & BTO_SEMA_SELECTOR ? boolean : SKD_NULLPTR;
	} else if (kinds == 0 || lhs->kind == SKD_TYPE_KIND_MATRIX || (kinds & ~operands) != 0) {
		return SKD_NULLPTR;
	}
	return lhs->kind == SKD_TYPE_KIND_VECTOR
		? bto_sema_repeat(sema, SKD_TYPE_KIND_VECTOR, boolean, skd_type_count_arg(lhs))
		: boolean;
}

static const SKDType* bto_sema_report_operator(BTOSema* sema, const BTOASTNode* node,
                                               const SKDType* lhs, const SKDType* rhs)
{
	const BTOTokenKind op = bto_ast_operator(node);
	const SKDString text = bto_token_row(op)->text;
	const SKDUint32 operands = bto_sema_operands(op);
	const SKDUint32 have = lhs->kind == SKD_TYPE_KIND_PARAM
		? skd_type_bound_kinds((SKDBound)skd_type_as_param(lhs)->bound)
		: 0;
	const SKDType* const error = rhs
		? bto_sema_error(sema, node, "'{}' cannot be used on '{}' and '{}'", text, lhs, rhs)
		: bto_sema_error(sema, node, "'{}' cannot be used on '{}'", text, lhs);
	const SKDLocation at = node->location[0];
	SKDBound narrower = SKD_BOUND_ANY;
	if (lhs->kind == SKD_TYPE_KIND_PARAM && have == 0) {
		bto_sema_note(sema, at, "this would permit '{}' on types that do not support it", text);
		return error;
	} else if ((have & ~operands) == 0 || (have & operands) == 0) {
		return error;
	}
	BTOSemaBuffer spelled;
	SKDStream* const stream = bto_sema_stream(&spelled);
	for (SKDUint32 refused = have & ~operands, kind = 0; refused >> kind != 0; kind++) {
		if (refused >> kind & 1u) {
			const SKDString lead = (refused & ((1u << kind) - 1)) != 0
				? SKD_STRING(" and ")
				: SKD_STRING("");
			skd_fmt(stream, "{}{}", lead, BTO_SEMA_SCALARS[kind].text);
		}
	}
	const SKDBound param_bound = (SKDBound)skd_type_as_param(lhs)->bound;
	const SKDString bound = skd_type_bound_name(param_bound);
	bto_sema_note(sema, at, "'{}' allows {} types", bound, bto_sema_text(&spelled));
	if (skd_type_bound_restrict(param_bound, have & operands, &narrower)) {
		bto_sema_help(sema, at, "consider a bound of '{}'", skd_type_bound_name(narrower));
	}
	return error;
}

static void bto_sema_unify_operands(BTOSema* sema, BTOASTNode* left, BTOASTNode* right,
                                    const SKDType** lhs, const SKDType** rhs)
{
	const SKDBool unbound = bto_sema_var(sema, *lhs);
	if (unbound && bto_sema_var(sema, *rhs)) {
		const SKDType* const both = bto_sema_unify(sema, *lhs, *rhs);
		if (both) {
			*lhs = *rhs = both;
		}
	} else if (unbound && bto_sema_ok(*rhs)) {
		*lhs = bto_sema_check(sema, left, bto_sema_element(*rhs), *lhs);
	} else if (bto_sema_var(sema, *rhs) && bto_sema_ok(*lhs)) {
		*rhs = bto_sema_check(sema, right, bto_sema_element(*lhs), *rhs);
	}
}

static const SKDType* bto_sema_operator_result(BTOSema* sema, BTOTokenKind op, const SKDType* lhs,
                                               const SKDType* rhs)
{
	BTOSemaVar* const var = bto_sema_var(sema, lhs);
	if (!var && !bto_sema_var(sema, rhs)) {
		return bto_sema_rule(sema, op, bto_sema_substitute(sema, lhs), bto_sema_substitute(sema, rhs));
	} else if (var != bto_sema_var(sema, rhs)) {
		return SKD_NULLPTR;
	}
	const SKDType* const narrowed =
		bto_sema_constrain(sema, lhs, bto_sema_operands(op));
	return narrowed && bto_parse_is(op, BTO_TOKEN_FLAG_COMPARE) ? &SKD_TYPE_B32 : narrowed;
}

static const SKDType* bto_sema_exponent(BTOSema* sema, const BTOASTNode* node, const SKDType* value,
                                        BTOASTNode* exponent)
{
	SKDUint64 power = 0;
	// '**' is repeated multiplication and the base multiplied by itself must have the same type.
	const SKDType* const natural = bto_sema_check_range(sema, exponent,
		"expected a non-negative integer for the exponent of '**'", 0, 0xffffffffu, &power);
	const SKDType* const product = bto_sema_operator_result(sema, BTO_TOKEN_MUL, value, value);
	return product && bto_sema_substitute(sema, product) == bto_sema_substitute(sema, value)
		? natural
		: bto_sema_report_operator(sema, node, bto_sema_default_var(sema, value), SKD_NULLPTR);
}

static const SKDConst* bto_sema_folded(BTOSema* sema, BTOASTNode* node) {
	const SKDBool folds = !skd_type_is_generic(node->resolved)
	                   && bto_sema_is_constant(node, BTO_SEMA_CONST_COMPILE_TIME)
	                   && !bto_sema_instanced(node) && bto_sema_ok(bto_sema_fold(sema, node));
	return folds ? node->constant : SKD_NULLPTR;
}

static SKDBool bto_sema_folded_lane(const SKDConst* folded, SKDLength i, SKDUint64* lane) {
	if (!folded || i >= skd_slice_length(folded->values)) {
		return false;
	}
	*lane = skd_slice_load(folded->values, i);
	return true;
}

static SKDLength bto_sema_lane_forms(BTOSema* sema, BTOASTNode* operand, BTOAffine* lanes) {
	const SKDType* const type = operand->resolved;
	const SKDLength n_lanes = skd_type_lanes(type);
	if (bto_sema_form(sema, operand, lanes)) {
		return 1;
	} else if (operand->kind == BTO_AST_COMPOUND && operand->count == n_lanes) {
		for (SKDLength i = 0; i < n_lanes; i++) {
			if (!bto_sema_form(sema, bto_ast_child(operand, i), &lanes[i])) {
				return 0;
			}
		}
		return n_lanes;
	}
	const SKDConst* const folded = bto_sema_folded(sema, operand);
	if (!folded) {
		return 0;
	}
	const SKDLength n_values = SKD_MIN(skd_slice_length(folded->values), 4);
	for (SKDLength i = 0; i < n_values; i++) {
		lanes[i] = bto_affine_exact(bto_affine_value(type, skd_slice_load(folded->values, i)));
	}
	return n_values;
}

static BTOAffineSet bto_sema_excluding(SKDSint64 value) {
	BTOAffineSet set = bto_affine_set(-BTO_AFFINE_HUGE, value - 1);
	bto_affine_add_span(&set, value + 1, BTO_AFFINE_HUGE);
	return set;
}

// Check that a division, remainder, or shift is defined for every lane.
SKD_NOINLINE static const SKDType* bto_sema_check_defined(BTOSema* sema, const BTOASTNode* node,
                                                          BTOTokenKind op, const SKDType* type,
                                                          BTOASTNode* operand)
{
	const SKDBool shift = op == BTO_TOKEN_LSHIFT || op == BTO_TOKEN_RSHIFT;
	if ((!shift && op != BTO_TOKEN_DIV && op != BTO_TOKEN_MOD)
	 || (skd_type_kinds(type) & SKD_KINDS_INT) == 0)
	{
		return type;
	}
	const SKDBool sint = !shift && (skd_type_kinds(type) & SKD_KINDS_SINT) != 0;
	const SKDType* const part = skd_type_scalar_part(type);
	SKDArena* const scratch = skd_acquire_scratch(sema->ctx);
	BTOAffine* const lanes = BTO_SEMA_TEMP(sema, scratch, BTOAffine, 8);
	BTOAffine* const dividends = lanes + 4;
	const SKDLength n_lanes = bto_sema_lane_forms(sema, operand, lanes);
	const SKDConst* const folded = n_lanes != 0 ? bto_sema_folded(sema, operand) : SKD_NULLPTR;
	const SKDType* result = type;
	if (n_lanes != 0) {
		const SKDBool negative = skd_type_is_signed(operand->resolved);
		const SKDUint32 bits = part->kind == SKD_TYPE_KIND_PARAM
			? BTO_SEMA_SCALARS[SKD_SCALAR_KIND_SINT].least
			: skd_type_scalar_of(part).bits;
		const BTOAffineSet allowed = shift
			? bto_affine_set(0, (SKDSint64)bits - 1)
			: bto_sema_excluding(0);
		const SKDLocation at = shift ? operand->location[0] : node->location[0];
		BTOSemaBuffer spelled;
		SKDStream* const stream = bto_sema_stream(&spelled);
		if (shift) {
			skd_fmt(stream, "the shift amount must be in 0..<{}", bits);
		} else {
			skd_stream_print(stream,
				SKD_STRING("this expression permits a division or remainder by zero"));
		}
		const SKDString reason = bto_sema_text(&spelled);
		SKDUint64 lane = 0;
		for (SKDLength i = 0; i < n_lanes && bto_sema_ok(result); i++) {
			const SKDBool known = bto_sema_folded_lane(folded, i, &lane);
			const SKDBool safe = shift ? (!negative || (SKDSint64)lane >= 0) && lane < bits : lane != 0;
			if (known && safe) {
				continue;
			}
			result = bto_sema_prove(sema, at, &lanes[i], &allowed, reason, BTO_SEMA_WHEN);
		}
	}
	const SKDLength n_dividends = sint && n_lanes != 0 && bto_sema_ok(result)
		? bto_sema_lane_forms(sema, bto_ast_child(node, 0), dividends)
		: 0;
	if (n_dividends != 0) {
		const SKDBool param = part->kind == SKD_TYPE_KIND_PARAM;
		const SKDUint32 width = param ? 0 : skd_type_scalar_of(part).bits;
		BTOAffineSet unlike = bto_affine_set(1 - BTO_AFFINE_HUGE, BTO_AFFINE_HUGE);
		for (SKDUint32 bits = 8; bits < 64; bits *= 2) {
			if (param || bits == width) {
				const BTOAffineSet other = bto_sema_excluding(-(1ll << (bits - 1)));
				unlike = bto_affine_intersect(&unlike, &other);
			}
		}
		const BTOAffineSet non_neg1 = bto_sema_excluding(-1);
		BTOSemaBuffer smallest;
		skd_fmt(bto_sema_stream(&smallest), "this can divide the smallest '{}' by -1", part);
		const SKDString reason = bto_sema_text(&smallest);
		SKDUint64 lane = 0;
		for (SKDLength n = SKD_MAX(n_lanes, n_dividends), i = 0; i < n && bto_sema_ok(result); i++) {
			BTOAffineProof proof;
			bto_affine_prove(&sema->affine, &dividends[SKD_MIN(i, n_dividends - 1)], &unlike, &proof);
			const SKDLength at_lane = SKD_MIN(i, n_lanes - 1);
			if (proof.result == BTO_AFFINE_ALWAYS
			 || (bto_sema_folded_lane(folded, at_lane, &lane) && (SKDSint64)lane != -1))
			{
				continue;
			}
			result = bto_sema_prove(sema, node->location[0], &lanes[at_lane], &non_neg1, reason,
				BTO_SEMA_WHEN);
		}
	}
	bto_sema_release(sema, scratch);
	return bto_sema_ok(result) ? type : result;
}

static const SKDType* bto_sema_lane_read(BTOSema* sema, const BTOASTNode* node,
                                         const SKDType* value, BTOASTNode* lane)
{
	const SKDType* const index = bto_sema_value(sema, lane, &SKD_TYPE_U32);
	const SKDType* const read = bto_sema_operator_result(sema, BTO_TOKEN_AT, value, value);
	if (!read) {
		return bto_sema_report_operator(sema, node, bto_sema_default_var(sema, value), SKD_NULLPTR);
	} else if (!bto_sema_ok(index)) {
		return index;
	}
	const SKDScalarKind kind = skd_type_scalar_of(bto_sema_substitute(sema, read)).kind;
	const SKDIROpcodeRow* const row = &SKD_IR_OPCODES[skd_ir_pick(SKD_OPERATOR_AT, kind, 2)];
	bto_sema_add_edge(sema, node, SKD_NULLPTR, (SKDUint8)row->scope, (SKDUint8)row->stages);
	return read;
}

SKD_NOINLINE static const SKDType* bto_sema_binary(BTOSema* sema, BTOASTNode* node) {
	const BTOTokenKind op = bto_ast_op(node);
	BTOASTNode* const left = bto_ast_child(node, 0);
	BTOASTNode* const right = bto_ast_child(node, 1);
	const SKDType* lhs = bto_sema_expression(sema, left, SKD_NULLPTR);
	if (op == BTO_TOKEN_POW) {
		const SKDType* const exponent = bto_sema_exponent(sema, node, lhs, right);
		return bto_sema_join(exponent, bto_sema_substitute(sema, lhs));
	} else if (op == BTO_TOKEN_AT) {
		return bto_sema_lane_read(sema, node, lhs, right);
	}
	const SKDType* rhs = bto_sema_expression(sema, right, SKD_NULLPTR);
	bto_sema_unify_operands(sema, left, right, &lhs, &rhs);
	const SKDType* const result = bto_sema_operator_result(sema, op, lhs, rhs);
	if (!result && !bto_sema_ok(bto_sema_join(lhs, rhs))) {
		// Defaulting the other operand to show it in the report would cause a second mismatch.
		return bto_sema_join(lhs, rhs);
	} else if (!result) {
		const SKDType* const shown = bto_sema_default_var(sema, lhs);
		return bto_sema_report_operator(sema, node, shown, bto_sema_default_var(sema, rhs));
	}
	return bto_sema_var(sema, result)
		? result
		: bto_sema_check_defined(sema, node, op, result, right);
}

SKD_NOINLINE static const SKDType* bto_sema_unary(BTOSema* sema, BTOASTNode* node) {
	BTOASTNode* const operand = bto_ast_child(node, 0);
	const BTOTokenKind op = bto_ast_op(node);
	if (bto_sema_is_literal(node)) {
		return bto_sema_new_var(sema, node, SKD_KINDS_NUMBER, &SKD_TYPE_I32);
	}
	const SKDType* value = bto_sema_expression(sema, operand, SKD_NULLPTR);
	const SKDUint32 kinds = bto_sema_operands(op);
	if (bto_sema_var(sema, value) && op != BTO_TOKEN_ANY && op != BTO_TOKEN_ALL) {
		const SKDType* const narrowed = bto_sema_constrain(sema, value, kinds);
		return narrowed
			? narrowed
			: bto_sema_report_operator(sema, node, bto_sema_default_var(sema, value), SKD_NULLPTR);
	}
	value = bto_sema_default_var(sema, value);
	const SKDUint32 have = skd_type_kinds(value);
	if (have == 0 || (have & ~kinds) != 0) {
		return bto_sema_report_operator(sema, node, value, SKD_NULLPTR);
	}
	return op == BTO_TOKEN_ANY || op == BTO_TOKEN_ALL ? &SKD_TYPE_B32 : value;
}

static const SKDType* bto_sema_check_bool(BTOSema* sema, BTOASTNode* node, const SKDType* type) {
	return bto_sema_scalar_like(type, SKD_KINDS_BOOL)
		? type
		: bto_sema_report_mismatch(sema, node, &SKD_TYPE_B32, type);
}

SKD_NOINLINE static const SKDType* bto_sema_conditional(BTOSema* sema, BTOASTNode* node,
                                                        const SKDType* want)
{
	BTOASTNode* const* const parts = skd_slice_data(bto_ast_children(node));
	const SKDType* const test = bto_sema_value(sema, parts[0], SKD_NULLPTR);
	const SKDUint8 outer = sema->body.scope;
	sema->body.scope = SKD_IR_SCOPE_THREAD;
	const SKDType* yes = bto_sema_expression(sema, parts[1], want);
	const SKDType* no = bto_sema_expression(sema, parts[2], want);
	sema->body.scope = outer;
	bto_sema_unify_operands(sema, parts[1], parts[2], &yes, &no);
	const SKDType* const checked = bto_sema_check_bool(sema, parts[0], test);
	if (!bto_sema_ok(checked)) {
		return checked;
	} else if (yes != no) {
		return bto_sema_error(sema, node, "the two sides of ':' are '{}' and '{}'", yes, no);
	} else if (yes->kind == SKD_TYPE_KIND_REF || yes->kind == SKD_TYPE_KIND_TUPLE) {
		return bto_sema_error(sema, node, "'?' can't choose between values of type '{}'", yes);
	} else if (bto_sema_is_constant(node, BTO_SEMA_CONST_COMPILE_TIME)) {
		bto_ast_expr(node)->target = node;
	}
	return yes;
}

static SKDBool bto_sema_convertible(const SKDType* from, const SKDType* to) {
	const SKDBool components = skd_type_is_vector_or_matrix(from);
	const SKDUint32 have = skd_type_kinds(from);
	const SKDUint32 want = skd_type_kinds(to);
	if (from == to) {
		return true;
	} else if (from->kind == SKD_TYPE_KIND_ENUM) {
		return bto_sema_scalar_like(to, SKD_KINDS_INT);
	} else if (to->kind == SKD_TYPE_KIND_ENUM) {
		return bto_sema_scalar_like(from, SKD_KINDS_INT);
	} else if (from->kind == SKD_TYPE_KIND_DOMAIN || to->kind == SKD_TYPE_KIND_DOMAIN) {
		const SKDType* const other = from->kind == SKD_TYPE_KIND_DOMAIN ? to : from;
		return bto_sema_scalar_like(other, SKD_KINDS_NUMBER);
	} else if (skd_type_is_handle(from) || skd_type_is_handle(to)) {
		return skd_type_is_handle(from)
			? skd_type_fits_handle(from, to)
			: skd_type_fits_handle(to, from);
	} else if (have == 0 || want == 0) {
		return false;
	} else if (want == SKD_KINDS_BOOL && have != SKD_KINDS_BOOL) {
		return false;
	} else if (!components) {
		return to->kind == SKD_TYPE_KIND_SCALAR || to->kind == SKD_TYPE_KIND_PARAM;
	} else if (from->kind != to->kind
	        || !skd_arg_equal(skd_type_count_arg(from), skd_type_count_arg(to)))
	{
		return false;
	} else if (from->kind == SKD_TYPE_KIND_VECTOR) {
		return true;
	}
	const SKDType* const from_column = skd_type_member(from, 0);
	const SKDType* const to_column = skd_type_member(to, 0);
	return skd_arg_equal(skd_type_count_arg(from_column), skd_type_count_arg(to_column));
}

static const SKDType* bto_sema_check_truncate(BTOSema* sema, BTOASTNode* operand,
                                              const SKDType* from, const SKDType* target)
{
	const SKDBool truncates = (skd_type_kinds(from) & SKD_KINDS_FLOAT) != 0
	                       && (skd_type_kinds(target) & SKD_KINDS_INT) != 0;
	if (!bto_sema_is_constant(operand, BTO_SEMA_CONST_COMPILE_TIME) || !truncates
	 || skd_type_is_generic(from))
	{
		return target;
	} else if (bto_sema_instanced(operand)) {
		return bto_sema_error(sema, operand,
			"a float known only for each instance can't be cast to an integer");
	}
	const SKDType* const folded = bto_sema_fold(sema, operand);
	const SKDIREval eval = bto_sema_eval(sema);
	bto_sema_propagate(folded);
	for (SKDLength n = skd_slice_length(operand->constant->values), i = 0; i < n; i++) {
		const SKDUint64 bits = skd_slice_load(operand->constant->values, i);
		const SKDUint64 lane = skd_ir_eval_canonicalize(&eval, from, bits);
		const SKDFloat32 value = skd_f32_from_bits((SKDUint32)lane);
		if (!(value >= -skd_f32_pow2(63) && value < skd_f32_pow2(64))) {
			return bto_sema_error(sema, operand, "this float is out of range for an integer");
		}
	}
	return target;
}

SKD_NOINLINE static const SKDType* bto_sema_cast(BTOSema* sema, BTOASTNode* node) {
	const SKDType* const target = bto_sema_type(sema, bto_ast_expr(node)->type);
	BTOASTNode* const operand = bto_ast_child(node, 0);
	BTOASTNode* const literal = operand->kind == BTO_AST_UNARY && operand->op == BTO_TOKEN_SUB
		? bto_ast_child(operand, 0)
		: operand;
	const SKDBool real = bto_ast_written_as(literal, BTO_TOKEN_LIT_FLOAT);
	SKDUint64 value = 0;
	if (operand->kind == BTO_AST_PACK) {
		return bto_sema_expression(sema, operand, target);
	} else if ((real || bto_ast_written_as(literal, BTO_TOKEN_LIT_INT))
	 && (target->kind == SKD_TYPE_KIND_SCALAR || target->kind == SKD_TYPE_KIND_PARAM)
	 && (skd_type_kinds(target) & SKD_KINDS_NUMBER) != 0)
	{
		const SKDBool integral = (skd_type_kinds(target) & SKD_KINDS_INT) != 0;
		const BTOASTLiteral* const number = bto_ast_literal(literal);
		const SKDBool truncates = number->fits
		                       && (literal == operand || number->truncated <= 1ull << 63);
		if (!real && !number->fits) {
			return bto_sema_error(sema, literal, "{} does not fit in 'u64'", number->text);
		} else if (real && integral && !truncates) {
			return bto_sema_error(sema, operand, "this float is out of range for an integer");
		}
		return bto_sema_annotate(sema, operand, bto_sema_annotate(sema, literal, target));
	}
	// A default for the operand of a failed target would be a second mismatch.
	const SKDType* const from = bto_sema_ok(target)
		? bto_sema_value(sema, operand, SKD_NULLPTR)
		: bto_sema_expression(sema, operand, SKD_NULLPTR);
	const SKDType* const both = bto_sema_join(from, target);
	if (!bto_sema_ok(both)) {
		return both;
	}
	if (!bto_sema_convertible(from, target)) {
		return bto_sema_error(sema, node, "'{}' cannot be cast to '{}'", from, target);
	}
	const SKDType* const checked = bto_sema_check_truncate(sema, operand, from, target);
	SKDUint64 position = 0;
	if (!bto_sema_ok(checked) || target->kind != SKD_TYPE_KIND_DOMAIN
	 || !bto_sema_is_constant(operand, BTO_SEMA_CONST_NOW))
	{
		return checked;
	}
	bto_sema_annotate(sema, node, target);
	const SKDType* const folded = bto_sema_fold(sema, node);
	bto_sema_propagate(folded);
	value = *skd_slice_data(node->constant->values);
	return skd_type_domain_find(target, value, &position)
		? target
		: bto_sema_report_value(sema, operand, skd_type_scalar_of(target).kind, value, target);
}

static SKDBool bto_sema_swizzle_writable(const BTOASTNode* node) {
	const SKDString name = bto_ast_ref(node)->name;
	SKDUint32 seen = 0;
	for skd_slice_each(const SKDUint8, elem, name) {
		SKDUint32 set = 0;
		SKDUint32 idx = 0;
		if (!bto_sema_decode_swizzle(*elem, &set, &idx) || set == 0 || (seen & (1u << idx))) {
			return false;
		}
		seen |= 1u << idx;
	}
	return true;
}

static SKDBool bto_sema_is(const BTOASTNode* node, SKDTypeKind kind) {
	return node->resolved->kind == kind;
}

static const BTOASTNode* bto_sema_input(const BTOASTNode* node) {
	const BTOASTNode* const base = node->kind == BTO_AST_FIELD_EXPR
		? bto_ast_child(node, 0)
		: SKD_NULLPTR;
	if (!base || base->kind != BTO_AST_IDENT || bto_ast_expr(base)->target->kind != BTO_AST_PARAM) {
		return SKD_NULLPTR;
	}
	const BTOASTNode* const param = bto_ast_expr(base)->target;
	const BTOASTNode* const structure = bto_ast_struct_of(bto_ast_expr(param)->type);
	if (!structure || !skd_type_is_bound(structure->resolved)) {
		return SKD_NULLPTR;
	}
	return skd_slice_load(bto_ast_fields(structure), bto_ast_ref(node)->index);
}

static const SKDType* bto_sema_check_whole(BTOSema* sema, const BTOASTNode* node,
                                           const SKDType* type)
{
	const BTOASTNode* const fn = sema->body.function;
	const BTOASTNode* const target = bto_ast_named(node);
	if (!bto_sema_ok(type) || !target || target->kind != BTO_AST_PARAM || !fn
	 || target != bto_ast_child(fn, 0) || !bto_ast_attr(fn, BTO_ATTR_STAGE))
	{
		return type;
	}
	return bto_sema_error_help(sema, node, "access it field by field",
		"an entry point parameter can't be used whole");
}

static BTOSemaPlace bto_sema_classify(const BTOASTNode* place) {
	BTOSemaPlace facts = { SKD_NULLPTR, bto_sema_input(place), true, false, false };
	SKDBool decided = false;
	const BTOASTNode* node = place;
	for (; bto_sema_is_access(node); node = bto_ast_child(node, 0)) {
		const BTOASTNode* const base = bto_ast_child(node, 0);
		const BTOASTNode* const input = bto_sema_input(node);
		const SKDBool reference = bto_sema_is(base, SKD_TYPE_KIND_REF);
		const SKDType* const type = skd_type_nonref(base->resolved);
		facts.texel = facts.texel || bto_ast_is_texel(node);
		facts.heap = facts.heap || (input && bto_ast_attr(input, BTO_ATTR_HEAP));
		if (!facts.space && input) {
			facts.space = skd_type_space(skd_ir_bind_row(bto_ast_bind(input))->space);
		} else if (!facts.space && reference) {
			facts.space = skd_type_space_of(base->resolved);
		}
		// Images can be written wherever they came from. References cannot be bound again but the
		if (decided) {
			continue;
		} else if (node->kind == BTO_AST_INDEX && bto_sema_is(base, SKD_TYPE_KIND_IMAGE)) {
			facts.assignable = bto_ast_is_texel(node) && skd_type_is_image(base->resolved);
			decided = true;
		} else if (input) {
			facts.assignable = skd_ir_bind_row(bto_ast_bind(input))->space != SKD_SPACE_THREAD;
			decided = true;
		} else if (node->kind == BTO_AST_FIELD_EXPR) {
			facts.assignable = type->kind != SKD_TYPE_KIND_ENUM
			                && (type->kind != SKD_TYPE_KIND_VECTOR || bto_sema_swizzle_writable(node));
			decided = !facts.assignable || reference;
		} else {
			decided = reference;
		}
	}
	if (!decided && node->kind == BTO_AST_IDENT) {
		const BTOASTNode* const target = bto_ast_expr(node)->target;
		facts.assignable = (target->kind == BTO_AST_DECL
		                 || (target->kind == BTO_AST_PARAM && !bto_ast_is_const_param(target)))
		                && !bto_sema_is(node, SKD_TYPE_KIND_REF);
	} else if (!decided) {
		facts.assignable = node->kind == BTO_AST_DEREF;
	}
	if (facts.space) {
		return facts;
	} else if (node->kind == BTO_AST_DEREF) {
		facts.space = skd_type_space_of(bto_ast_child(node, 0)->resolved);
	} else if (node->kind == BTO_AST_IDENT) {
		const BTOASTNode* const target = bto_ast_expr(node)->target;
		const SKDBool workgroup = bto_ast_declared(target, SKD_SPACE_WORKGROUP);
		const SKDSpace space = workgroup
			? SKD_SPACE_WORKGROUP
			: skd_ir_bind_row(bto_ast_bind(target))->space;
		facts.space = skd_type_space(space);
	} else {
		facts.space = skd_type_space(SKD_SPACE_THREAD);
	}
	return facts;
}

static const SKDType* bto_sema_refer(BTOSema* sema, const BTOASTNode* node, const BTOASTNode* place,
                                     const SKDType* target, SKDBool complain)
{
	const SKDBool reference = target->kind == SKD_TYPE_KIND_REF;
	const SKDBool handle = skd_type_is_handle(target);
	const BTOSemaPlace facts = bto_sema_classify(place);
	const SKDBool texel = facts.texel;
	const SKDBool assignable = facts.assignable;
	const SKDBool lanes = place->kind == BTO_AST_FIELD_EXPR
	                   && skd_string_length(bto_ast_ref(place)->name) > 1
	                   && skd_type_nonref(bto_ast_child(place, 0)->resolved)->kind
	                      == SKD_TYPE_KIND_VECTOR;
	if (!reference && !handle && !texel && assignable && !lanes) {
		return bto_sema_reference_type(sema, target, facts.space);
	} else if (!complain) {
		return &SKD_TYPE_POISON;
	} else if (reference) {
		return bto_sema_error_help(sema, node,
			"drop the '&', or write '&*' to refer to what it refers to",
			"a reference can't refer to a reference");
	} else if (handle) {
		return bto_sema_error_help(sema, node, "pass it without '&'",
			"a reference can't refer to '{}'", target);
	} else if (texel) {
		return bto_sema_error_help(sema, node, "read it into a 'let' first",
			"cannot form a reference to a texel");
	} else if (!assignable) {
		return bto_sema_error(sema, place,
			"'&' needs something assignable, such as a variable or a field or element of one");
	}
	return bto_sema_error(sema, place, "a reference can only name one lane of a vector");
}

SKD_NOINLINE static const SKDType* bto_sema_report_method(BTOSema* sema, const BTOASTNode* callee,
                                                          const SKDType* type)
{
	const BTOASTRef* const ref = bto_ast_ref(callee);
	BTOSemaTypo typo = bto_sema_typo_make(ref->name);
	for skd_vec_each(const BTOSemaSymbol, symbol, sema->scopes[0].symbols) {
		const SKDLength split = skd_string_index(symbol->name, ':');
		const SKDString name = split < skd_string_length(symbol->name)
			? skd_string_drop(symbol->name, split + 2)
			: symbol->name;
		const SKDBool ok = symbol->kind == BTO_SEMA_FUNCTION && bto_ast_method(symbol->node);
		const SKDString candidate = ok ? name : SKD_STRING("");
		if (!bto_sema_typo_add(sema, &typo, candidate)) {
			break;
		}
	}
	return bto_sema_error_typo(sema, ref->at, typo, "'{}' has no method '{}'", type, ref->name);
}

// Check the receiver of a method call as a place and give its type. Fill 'receiver' with its value
// and its reference, each null when a method can't receive it that way.
SKD_NOINLINE static const SKDType* bto_sema_receiver(BTOSema* sema, BTOASTNode* base,
                                                     const SKDType** receiver)
{
	bto_sema_mark(sema, BTO_SEMA_PLACE, true);
	const SKDType* const have = bto_sema_value(sema, base, SKD_NULLPTR);
	const SKDType* const result = bto_sema_check_whole(sema, base, have);
	bto_sema_propagate(result);
	const SKDType* const value = skd_type_nonref(have);
	const SKDType* const place = have->kind == SKD_TYPE_KIND_REF
		? have
		: bto_sema_refer(sema, base, base, have, false);
	receiver[0] = skd_type_is_unsized(value) ? SKD_NULLPTR : value;
	receiver[1] = bto_sema_ok(place) ? place : SKD_NULLPTR;
	return have;
}

SKD_NOINLINE static const SKDType* bto_sema_ref(BTOSema* sema, BTOASTNode* node) {
	BTOASTNode* const place = bto_ast_child(node, 0);
	bto_sema_mark(sema, BTO_SEMA_PLACE, true);
	const SKDType* const have = bto_sema_value(sema, place, SKD_NULLPTR);
	const SKDType* const target = bto_sema_check_whole(sema, place, have);
	return bto_sema_ok(target) ? bto_sema_refer(sema, node, place, target, true) : target;
}

SKD_NOINLINE static const SKDType* bto_sema_deref(BTOSema* sema, BTOASTNode* node) {
	const SKDType* const ref = bto_sema_value(sema, bto_ast_child(node, 0), SKD_NULLPTR);
	return ref->kind == SKD_TYPE_KIND_REF
		? skd_type_nonref(ref)
		: bto_sema_error(sema, node, "only a reference can be read through with '*', not '{}'", ref);
}

static const SKDType* bto_sema_expression_kind(BTOSema* sema, BTOASTNode* node, const SKDType* want)
{
	switch (node->kind) {
	case BTO_AST_LITERAL:
		if (node->op == BTO_TOKEN_LIT_STRING) {
			return bto_sema_error(sema, node, "a string is only allowed in an attribute");
		} else if (node->op == BTO_TOKEN_LIT_INT) {
			return bto_sema_new_var(sema, node, SKD_KINDS_NUMBER, &SKD_TYPE_I32);
		} else if (node->op == BTO_TOKEN_LIT_FLOAT) {
			return bto_sema_new_var(sema, node, SKD_KINDS_FLOAT, &SKD_TYPE_F32);
		}
		return bto_sema_new_var(sema, node, SKD_KINDS_BOOL, &SKD_TYPE_B32);
	case BTO_AST_IDENT: return bto_sema_ident(sema, node, want);
	case BTO_AST_CALL: {
		const BTOSemaWant one = { 1, want ? &want : SKD_NULLPTR, false };
		return bto_sema_call(sema, node, one);
	}
	case BTO_AST_INSTANCE: return bto_sema_instance(sema, node, want);
	case BTO_AST_PACK: return bto_sema_pack(sema, node, want);
	case BTO_AST_INDEX: return bto_sema_index(sema, node);
	case BTO_AST_FIELD_EXPR: return bto_sema_field(sema, node);
	case BTO_AST_SELECTOR: return bto_sema_new_var(sema, node, BTO_SEMA_SELECTOR, SKD_NULLPTR);
	case BTO_AST_COMPOUND: return bto_sema_compound(sema, node, want);
	case BTO_AST_UNARY: return bto_sema_unary(sema, node);
	case BTO_AST_BINARY: return bto_sema_binary(sema, node);
	case BTO_AST_CONDITIONAL: return bto_sema_conditional(sema, node, want);
	case BTO_AST_CAST: return bto_sema_cast(sema, node);
	case BTO_AST_SPREAD: return bto_sema_spread_operand(sema, node, SKD_NULLPTR);
	case BTO_AST_RANGE:
		return bto_sema_error(sema, node,
			"ranges can only be used in domains, initializers, spreads, and 'for ... in'");
	case BTO_AST_REF: return bto_sema_ref(sema, node);
	case BTO_AST_DEREF: return bto_sema_deref(sema, node);
	default: return &SKD_TYPE_POISON;
	}
}

// Finish checking an expression once the kind is checked. Values must be whole, reads through
// references must be allowed, and the type must be the one wanted.
SKD_NOINLINE static const SKDType* bto_sema_check_expression(BTOSema* sema, BTOASTNode* node,
                                                             const SKDType* want,
                                                             const SKDType* type, SKDBool place)
{
	const SKDType* const have = place ? type : bto_sema_check_whole(sema, node, type);
	const SKDBool read = !place && node->kind == BTO_AST_DEREF && bto_sema_ok(have);
	if (read && !skd_type_readable(skd_type_space_of(bto_ast_child(node, 0)->resolved))) {
		return bto_sema_error(sema, node, "a reference into an image can only be used by atomics");
	}
	bto_sema_write_type(sema, node, have);
	if (!place && skd_type_is_unsized(have)) {
		return bto_sema_error_help(sema, node, "index it or refer to it with '&'",
			"an unsized array cannot be copied");
	} else if (want && want != have) {
		return bto_sema_annotate(sema, node, bto_sema_check(sema, node, want, have));
	} else if (!bto_sema_ok(bto_sema_limit(sema, node, have))) {
		return bto_sema_annotate(sema, node, &SKD_TYPE_POISON);
	}
	return have;
}

static const SKDType* bto_sema_expression(BTOSema* sema, BTOASTNode* node, const SKDType* want) {
	const SKDBool place = bto_sema_has(sema, BTO_SEMA_PLACE);
	// The place flag applies to this node and not to the children.
	bto_sema_mark(sema, BTO_SEMA_PLACE, false);
	if (want && !bto_sema_ok(want)) {
		return bto_sema_annotate(sema, node, want);
	} else if (!bto_sema_nest(sema, node)) {
		return node->resolved;
	}
	const SKDType* const type = bto_sema_expression_kind(sema, node, want);
	sema->depth--;
	const SKDType* const checked = bto_sema_check_expression(sema, node, want, type, place);
	node->constancy = (SKDUint8)(bto_sema_derive_constancy(node) | BTO_SEMA_DERIVED);
	// Children of a failed expression are bound to poison where a type is still open.
	for (SKDLength n = bto_sema_ok(checked) ? 0 : node->count, i = 0; i < n; i++) {
		const BTOASTNode* const child = bto_ast_child(node, i);
		BTOSemaVar* const var = child ? bto_sema_var(sema, child->resolved) : SKD_NULLPTR;
		if (var) {
			bto_sema_bind(sema, var, &SKD_TYPE_POISON);
		}
	}
	return checked;
}

static SKDConst* bto_sema_alloc_constant(BTOSema* sema, BTOASTNode* node) {
	node->constant = SKD_ALLOC(sema->ctx, bto_sema_tree(sema), SKDConst, true);
	return node->constant;
}

// Fold 'node' into a constant. The result is nothing or poison.
static const SKDType* bto_sema_fold_scalar(BTOSema* sema, BTOASTNode* node, SKDUint64 value) {
	SKDConst* const constant = bto_sema_alloc_constant(sema, node);
	skd_const_init(sema->ctx, constant, bto_sema_tree(sema), node->resolved);
	*skd_slice_data(constant->values) = value;
	return &SKD_TYPE_VOID;
}

static void bto_sema_clone_values(BTOSema* sema, BTOASTNode* node, const SKDType* type,
                                  const SKDUint64* from, SKDLength count)
{
	SKDConst* const constant = bto_sema_alloc_constant(sema, node);
	const SKDAllocator* const allocator = bto_sema_tree(sema);
	SKDUint64* const values = SKD_ALLOC_ARRAY(sema->ctx, allocator, SKDUint64, count, false);
	skd_memory_copy(values, from, sizeof *values * count);
	constant->type = type;
	constant->values = skd_agg(SKDLanes){ values, count };
}

static const SKDType* bto_sema_fold_enumerator(BTOSema* sema, BTOASTNode* node) {
	const SKDEnums enums = skd_type_enums(node->resolved);
	const SKDUint64 value = (SKDUint64)skd_slice_addr(enums, bto_ast_ref(node)->index)->value;
	return bto_sema_fold_scalar(sema, node, value);
}

static const SKDType* bto_sema_fold_all(BTOSema* sema, BTOASTNode* node) {
	const SKDType* folded = &SKD_TYPE_VOID;
	for (SKDLength n = node->count, i = 0; i < n; i++) {
		folded = bto_sema_join(bto_sema_fold(sema, bto_ast_child(node, i)), folded);
	}
	return folded;
}

static SKDIROpcode bto_sema_opcode(SKDOperator op, const SKDType* left, const SKDType* right) {
	SKDArg cols;
	SKDArg rows;
	if (op == SKD_OPERATOR_MUL && right && skd_type_product(left, right, &cols, &rows)) {
		return SKD_IR_MFMUL;
	} else if ((op == SKD_OPERATOR_ANY || op == SKD_OPERATOR_ALL) && skd_type_lanes(left) == 1) {
		return SKD_IR_CONVERT;
	}
	return skd_ir_pick(op, skd_type_scalar_of(left).kind, right ? 2 : 1);
}

static const SKDType* bto_sema_fold_opcode(BTOSema* sema, BTOASTNode* node, SKDIROpcode opcode,
                                           const SKDConst* operands, SKDLength count,
                                           SKDConst* result)
{
	const SKDType* const type = node->resolved;
	SKDString reason = SKD_STRING("expected a constant expression");
	skd_const_init(sema->ctx, result, bto_sema_tree(sema), type);
	SKDUint64* const lanes = skd_slice_data(result->values);
	const SKDIREval eval = bto_sema_eval(sema);
	const SKDIREvalResult evaluated =
		skd_ir_eval_opcode(&eval, opcode, type, operands, count, lanes, &reason);
	if (evaluated == SKD_IR_EVAL_OK) {
		return &SKD_TYPE_VOID;
	}
	node->constant = SKD_NULLPTR;
	return sema->portable && evaluated == SKD_IR_EVAL_UNSUPPORTED
		? &SKD_TYPE_POISON
		: bto_sema_error(sema, node, "{}", reason);
}

static const SKDType* bto_sema_fold_operation(BTOSema* sema, BTOASTNode* node) {
	const SKDOperator op = bto_token_row(bto_ast_op(node))->op;
	const SKDType* const folded = bto_sema_fold_all(sema, node);
	bto_sema_propagate(folded);
	SKDConst* const result = bto_sema_alloc_constant(sema, node);
	const BTOASTNode* const first = bto_ast_child(node, 0);
	const BTOASTNode* second = first;
	const SKDType* right = SKD_NULLPTR;
	if (node->count > 1) {
		second = bto_ast_child(node, 1);
		right = second->resolved;
	}
	const SKDConst operands[2] = { *first->constant, *second->constant };
	const SKDBool indexed = node->kind == BTO_AST_INDEX;
	if (indexed && first->constant->type->kind == SKD_TYPE_KIND_TABLE) {
		SKDString error = skd_string_make(SKD_NULLPTR, 0);
		const SKDAllocator* const tree = bto_sema_tree(sema);
		const SKDStatus status =
			skd_const_lookup(sema->ctx, tree, first->constant, second->constant, result, &error);
		return status == SKD_STATUS_OK ? &SKD_TYPE_VOID : bto_sema_error(sema, node, "{}", error);
	}
	const SKDIROpcode opcode = indexed
		? SKD_IR_EXTRACT
		: (node->kind == BTO_AST_CAST ? SKD_IR_CONVERT : bto_sema_opcode(op, first->resolved, right));
	return bto_sema_fold_opcode(sema, node, opcode, operands, 2, result);
}

// Fold the arguments of 'call' into 'args'. Function and 'const' arguments are part of the callee
// and are skipped.
static const SKDType* bto_sema_fold_args(BTOSema* sema, BTOASTNode* call, SKDArena* scratch,
                                         SKDConst** args, SKDLength* n_args)
{
	const SKDType* const signature = bto_ast_child(call, 0)->resolved;
	const SKDTypes params = bto_sema_params(signature);
	const SKDLength arity = skd_slice_length(params);
	const BTOASTNode* folded = SKD_NULLPTR;
	const SKDType* result = &SKD_TYPE_VOID;
	*args = BTO_SEMA_TEMP(sema, scratch, SKDConst, arity + 1);
	*n_args = 0;
	for bto_ast_each_arg(it, call) {
		if (skd_slice_load(params, it.slot)->kind == SKD_TYPE_KIND_SIG
		 || skd_type_is_const_param_at(signature, it.slot))
		{
			continue;
		} else if (it.item != folded) {
			result = bto_sema_join(bto_sema_fold(sema, it.item), result);
			folded = it.item;
		}
		if (bto_sema_ok(result)) {
			(*args)[(*n_args)++] = bto_ast_part_const(&it);
		}
	}
	return result;
}

static const SKDType* bto_sema_fold_builtin(BTOSema* sema, BTOASTNode* call, SKDIROpcode opcode) {
	SKDArena* const scratch = skd_acquire_scratch(sema->ctx);
	SKDConst* args = SKD_NULLPTR;
	SKDLength n_args = 0;
	const SKDType* result = bto_sema_fold_args(sema, call, scratch, &args, &n_args);
	if (bto_sema_ok(result)) {
		SKDConst* const constant = bto_sema_alloc_constant(sema, call);
		result = bto_sema_fold_opcode(sema, call, opcode, args, n_args, constant);
	}
	bto_sema_release(sema, scratch);
	return result;
}

static const SKDType* bto_sema_fold_kind(BTOSema* sema, BTOASTNode* node) {
	const SKDType* folded = bto_sema_default_var(sema, node->resolved);
	if (!bto_sema_ok(folded)) {
		return folded;
	} else if (skd_type_is_generic(node->resolved)) {
		return bto_sema_error(sema, node,
			"the type of a constant cannot depend on a generic parameter");
	}
	if (node->kind == BTO_AST_LITERAL) {
		const SKDUint64 value = bto_ast_literal_value(node, node->resolved, false);
		return bto_sema_fold_scalar(sema, node, value);
	} else if (node->kind == BTO_AST_IDENT) {
		const BTOASTNode* const target = bto_ast_expr(node)->target;
		const SKDString name = bto_ast_ref(node)->name;
		const SKDBool constant = target->kind == BTO_AST_CONST;
		if (constant && target->op == BTO_TOKEN_FOR) {
			return bto_sema_error_note(sema, node,
				"'const for' variables have no value until the loop is unrolled",
				"'{}' has no value here", name);
		} else if (bto_ast_is_const_param(target) || (constant && bto_ast_per_instance(target))) {
			return bto_sema_error(sema, node, "'{}' is only known for each instance", name);
		} else if (!constant) {
			return bto_sema_error(sema, node, "expected a constant expression");
		}
		node->constant = node->resolved == target->resolved ? target->constant : node->constant;
		return &SKD_TYPE_VOID;
	} else if (node->kind == BTO_AST_SELECTOR) {
		return bto_sema_fold_enumerator(sema, node);
	} else if (node->kind == BTO_AST_CALL) {
		const BTOASTNode* const fn = bto_ast_expr(node)->target;
		const BTOASTNode* const intrinsic = fn ? bto_ast_attr(fn, BTO_ATTR_INTRINSIC) : SKD_NULLPTR;
		const BTOASTNode* const callee = bto_ast_child(node, 0);
		const SKDIROpcode opcode = bto_sema_folding_opcode(node);
		if (node->constant) {
			return &SKD_TYPE_VOID;
		} else if (!intrinsic && fn && fn->kind == BTO_AST_FN && bto_ast_attr(fn, BTO_ATTR_CONST)) {
			return bto_sema_evaluate(sema, node, (BTOASTNode*)fn);
		} else if (!intrinsic && bto_sema_is_const_fn(callee->resolved)) {
			const SKDString name = bto_ast_ref(callee)->name;
			return bto_sema_error(sema, node, "'{}' is only known for each instance", name);
		} else if (opcode) {
			return bto_sema_fold_builtin(sema, node, opcode);
		} else if (!intrinsic) {
			return bto_sema_error(sema, node, "expected a constant expression");
		}
		const SKDType* const type = skd_slice_data(skd_type_generics(callee->resolved))->type;
		const SKDUint64 which = *skd_slice_data(fn->constant->values);
		if (skd_type_is_generic(type)) {
			const SKDString name = bto_ast_ref(fn)->name;
			return bto_sema_error(sema, node, "'{}' of '{}' is only known for each instance", name, type);
		}
		const SKDUint64 value = skd_ir_intrinsic_value((SKDIRIntrinsic)which, type);
		return bto_sema_fold_scalar(sema, node, value);
	} else if (node->kind == BTO_AST_FIELD_EXPR) {
		BTOASTNode* const base = bto_ast_child(node, 0);
		const SKDAllocator* const tree = bto_sema_tree(sema);
		const BTOASTNode* const target = bto_ast_named(base);
		if (node->resolved->kind == SKD_TYPE_KIND_ENUM && bto_ast_is_type(target)) {
			return bto_sema_fold_enumerator(sema, node);
		}
		folded = bto_sema_fold(sema, base);
		bto_sema_propagate(folded);
		const BTOASTRef* const ref = bto_ast_ref(node);
		SKDConst* const constant = bto_sema_alloc_constant(sema, node);
		if (base->resolved->kind == SKD_TYPE_KIND_STRUCT) {
			SKDUint64 field = ref->index;
			const SKDConst operands[2] = { *base->constant, { &SKD_TYPE_U32, { &field, 1 } } };
			return bto_sema_fold_opcode(sema, node, SKD_IR_EXTRACT, operands, 2, constant);
		}
		skd_const_swizzle(sema->ctx, tree, base->constant, ref->name, node->resolved, constant);
		return folded;
	} else if (node->kind == BTO_AST_COMPOUND) {
		SKDLength offset = 0;
		for (SKDLength n = node->count, i = 0; i < n; i++) {
			BTOASTNode* const child = bto_ast_child(node, i);
			if (child->kind == BTO_AST_SPREAD && bto_ast_child(child, 0)->kind == BTO_AST_RANGE) {
				continue;
			}
			folded = bto_sema_join(bto_sema_fold(sema, child), folded);
		}
		if (!bto_sema_ok(folded)) {
			return folded;
		} else if (!skd_const_bounded(node->resolved)) {
			return bto_sema_error(sema, node, "constant has too many values");
		}
		SKDConst* const constant = bto_sema_alloc_constant(sema, node);
		skd_const_init(sema->ctx, constant, bto_sema_tree(sema), node->resolved);
		for (SKDLength n = node->count, i = 0; i < n; i++) {
			const BTOASTNode* const child = bto_ast_child(node, i);
			if (child->kind == BTO_AST_SPREAD && bto_ast_child(child, 0)->kind == BTO_AST_RANGE) {
				const BTOASTNode* const range = bto_ast_child(child, 0);
				const SKDType* const elem = skd_type_member(range->resolved, 0);
				const SKDUint64 from = *skd_slice_data(bto_ast_child(range, 0)->constant->values);
				for (SKDLength m = skd_type_length(range->resolved), j = 0; j < m; j++) {
					const SKDUint64 lane = skd_const_number(elem, (SKDSint64)(from + j));
					skd_slice_store(constant->values, offset++, lane);
				}
				continue;
			}
			const SKDLength copies = child->kind == BTO_AST_KEY_VALUE ? bto_ast_ref(child)->index : 1;
			for (SKDLength j = 0; j < copies; j++) {
				offset = skd_const_copy(constant, offset, child->constant);
			}
		}
		return folded;
	} else if (node->kind == BTO_AST_KEY_VALUE || node->kind == BTO_AST_SPREAD) {
		BTOASTNode* const value = bto_ast_child(node, node->kind == BTO_AST_KEY_VALUE ? 1 : 0);
		folded = bto_sema_fold(sema, value);
		if (bto_sema_ok(folded)) {
			node->constant = value->constant;
		}
		return folded;
	} else if (node->kind == BTO_AST_PACK) {
		return bto_sema_fold_pack(sema, node);
	} else if (node->kind == BTO_AST_RANGE) {
		const SKDType* const elem = skd_type_member(node->resolved, 0);
		const SKDUint64 from = *skd_slice_data(bto_ast_child(node, 0)->constant->values);
		SKDConst* const constant = bto_sema_alloc_constant(sema, node);
		skd_const_init(sema->ctx, constant, bto_sema_tree(sema), node->resolved);
		for (SKDLength n = skd_slice_length(constant->values), i = 0; i < n; i++) {
			skd_slice_store(constant->values, i, skd_const_number(elem, (SKDSint64)(from + i)));
		}
		return folded;
	} else if (node->kind == BTO_AST_CONDITIONAL) {
		folded = bto_sema_fold_all(sema, node);
		if (bto_sema_ok(folded)) {
			const SKDLength idx = *skd_slice_data(bto_ast_child(node, 0)->constant->values) ? 1 : 2;
			node->constant = bto_ast_child(node, idx)->constant;
		}
		return folded;
	} else {
		return bto_sema_fold_operation(sema, node);
	}
}

SKD_NOINLINE static const SKDType* bto_sema_fold(BTOSema* sema, BTOASTNode* node) {
	return bto_sema_nested(sema, node, bto_sema_fold_kind(sema, node));
}

static void bto_sema_fold_portable(BTOSema* sema, BTOASTNode* node) {
	sema->portable = true;
	bto_sema_fold(sema, node);
	sema->portable = false;
}

static const SKDType* bto_sema_constant_syntax(BTOSema* sema, BTOASTNode* node) {
	if (!bto_sema_is_constant(node, BTO_SEMA_CONST_SYNTAX)) {
		return bto_sema_error(sema, node, "expected a constant expression");
	}
	return &SKD_TYPE_VOID;
}

static const SKDType* bto_sema_constant_expression(BTOSema* sema, BTOASTNode* node,
                                                   const SKDType* want)
{
	const SKDType* const syntax = bto_sema_constant_syntax(sema, node);
	return bto_sema_then(syntax, bto_sema_expression(sema, node, want));
}

static const SKDType* bto_sema_check_constant(BTOSema* sema, BTOASTNode* node, const SKDType* want)
{
	const SKDType* const syntax = bto_sema_constant_syntax(sema, node);
	return bto_sema_then(syntax, node->kind == BTO_AST_SPREAD
		? bto_sema_spread_operand(sema, node, want)
		: bto_sema_value(sema, node, want));
}

static const SKDType* bto_sema_constant_folded(BTOSema* sema, BTOASTNode* node, const SKDType* type)
{
	const SKDType* const folded = !bto_sema_ok(type) || type->kind == SKD_TYPE_KIND_SIG
		? type
		: bto_sema_fold(sema, node);
	return bto_sema_join(folded, type);
}

static const SKDType* bto_sema_constant(BTOSema* sema, BTOASTNode* node, const SKDType* want) {
	const SKDType* const checked =
		bto_sema_nested(sema, node, bto_sema_check_constant(sema, node, want));
	return bto_sema_constant_folded(sema, node, checked);
}

static const SKDType* bto_sema_annotation(BTOSema* sema, BTOASTNode* written, BTOASTNode* value) {
	if (!bto_sema_is_inferred(written) || !value || value->kind != BTO_AST_COMPOUND
	 || bto_ast_expr(value)->type)
	{
		return bto_sema_plain_type(sema, written);
	}
	bto_ast_expr(value)->type = written;
	return SKD_NULLPTR;
}

static const SKDType* bto_sema_designate(BTOSema* sema, BTOASTNode* node, BTOASTNode** reference) {
	BTOASTNode* const target = bto_ast_named(node);
	BTOASTNode* const test = node->kind == BTO_AST_CONDITIONAL ? bto_ast_child(node, 0) : SKD_NULLPTR;
	if (test) {
		const SKDType* const folded = bto_sema_fold(sema, test);
		bto_sema_propagate(folded);
		const SKDBool truth = *skd_slice_data(test->constant->values) != 0;
		return bto_sema_designate(sema, bto_ast_child(node, truth ? 1 : 2), reference);
	} else if ((target && target->kind == BTO_AST_FN) || node->kind == BTO_AST_INSTANCE) {
		*reference = node;
		return &SKD_TYPE_VOID;
	} else if (target && target->kind == BTO_AST_CONST) {
		*reference = bto_ast_expr(target)->target;
		return &SKD_TYPE_VOID;
	}
	return bto_sema_error(sema, node, "expected a constant expression");
}

static const SKDType* bto_sema_compile_time(BTOSema* sema, BTOASTNode* node, const SKDType* want) {
	const SKDType* const have = bto_sema_check_constant(sema, node, want);
	return bto_sema_ok(have) && bto_sema_instanced(node)
		? have
		: bto_sema_constant_folded(sema, node, have);
}

SKD_NOINLINE static const SKDType* bto_sema_const(BTOSema* sema, BTOASTNode* node) {
	BTOASTNode* const value = bto_ast_child(node, 0);
	BTOASTNode* const written = bto_ast_expr(node)->type;
	const SKDType* annotated = SKD_NULLPTR;
	if (written && written->kind == BTO_AST_TYPE_FUNCTION) {
		annotated = bto_sema_type(sema, written);
	} else if (written) {
		annotated = bto_sema_annotation(sema, written, value);
	}
	const SKDType* type = bto_sema_compile_time(sema, value, annotated);
	node->constant = value->constant;
	const SKDType* const designated = type->kind == SKD_TYPE_KIND_SIG
		? bto_sema_designate(sema, value, &bto_ast_expr(node)->target)
		: type;
	type = bto_sema_join(designated, type);
	return bto_sema_annotate(sema, node, type);
}

SKD_NOINLINE static const SKDType* bto_sema_assign(BTOSema* sema, BTOASTNode* node) {
	BTOASTNode* const target = bto_ast_child(node, 0);
	BTOASTNode* const source = bto_ast_child(node, 1);
	const SKDType* const type = bto_sema_value(sema, target, SKD_NULLPTR);
	const SKDBool ident = target->kind == BTO_AST_IDENT;
	if (!bto_sema_ok(type)) {
		return type;
	} else if (ident && bto_sema_is(target, SKD_TYPE_KIND_REF)) {
		const SKDString name = bto_ast_ref(target)->name;
		const SKDType* const error =
			bto_sema_error(sema, target, "the reference '{}' cannot be bound again", name);
		bto_sema_help(sema, target->location[0], "consider dereferencing here to assign");
		return error;
	} else if (ident && (skd_type_is_handle(type) || type->kind == SKD_TYPE_KIND_SIG)) {
		const SKDString name = bto_ast_ref(target)->name;
		return bto_sema_error(sema, target, "'{}' is a '{}' and cannot be bound again", name, type);
	}
	const BTOSemaPlace facts = bto_sema_classify(target);
	const SKDType* const space = facts.space;
	if (!facts.assignable) {
		SKDString message = SKD_STRING("this cannot be assigned to");
		if (facts.input) {
			message = SKD_STRING("an entry point's inputs can only be read");
		} else if (facts.texel) {
			message = SKD_STRING("a texture can only be read");
		}
		return bto_sema_error(sema, target, "{}", message);
	}
	const SKDBool writable = skd_type_writable(space)
	                      || (target->kind == BTO_AST_INDEX
	                       && bto_sema_is(bto_ast_child(target, 0), SKD_TYPE_KIND_IMAGE));
	if (!writable && !skd_type_readable(space)) {
		return bto_sema_error(sema, target, "a reference into an image can only be used by atomics");
	} else if (!writable && space->kind == SKD_TYPE_KIND_PARAM) {
		return bto_sema_error(sema, target, "Readable memory cannot be written to");
	} else if (!writable) {
		const SKDString message = facts.heap
			? SKD_STRING("cannot assign to a heap")
			: SKD_STRING("constant memory can only be read");
		return bto_sema_error(sema, target, "{}", message);
	} else if (node->op == BTO_TOKEN_ASSIGN) {
		return bto_sema_value(sema, source, type);
	} else if (node->op == BTO_TOKEN_POW) {
		return bto_sema_exponent(sema, node, type, source);
	} else if (node->op == BTO_TOKEN_AT) {
		return bto_sema_lane_read(sema, node, type, source);
	}
	const SKDType* value = bto_sema_expression(sema, source, SKD_NULLPTR);
	if (bto_sema_var(sema, value)) {
		value = bto_sema_check(sema, source, bto_sema_element(type), value);
	}
	if (bto_sema_rule(sema, bto_ast_op(node), type, value) != type) {
		return bto_sema_report_operator(sema, node, type, value);
	}
	return bto_sema_check_defined(sema, node, bto_ast_op(node), type, source);
}

static SKDBool bto_sema_is_reference_or_handle(const SKDType* type) {
	return type->kind == SKD_TYPE_KIND_REF || skd_type_is_handle(type);
}

// Check the types written in 'binding', a name or a pattern of names, before its value.
SKD_NOINLINE static const SKDType* bto_sema_let_binding(BTOSema* sema, BTOASTNode* binding,
                                                        BTOASTNode* value, SKDBool valued)
{
	const SKDType* result = &SKD_TYPE_VOID;
	if (binding->kind == BTO_AST_POISON_DECL) {
		return &SKD_TYPE_POISON;
	} else if (binding->kind == BTO_AST_PATTERN && bto_sema_nest(sema, binding)) {
		for (SKDLength n = binding->count, i = 0; i < n; i++) {
			BTOASTNode* const item = bto_ast_child(binding, i);
			result = bto_sema_join(bto_sema_let_binding(sema, item, SKD_NULLPTR, true), result);
		}
		sema->depth--;
		return result;
	} else if (binding->kind != BTO_AST_DECL) {
		return binding->kind == BTO_AST_PATTERN ? binding->resolved : result;
	}
	const SKDBool constant = bto_ast_attr(sema->body.function, BTO_ATTR_CONST);
	const SKDBool workgroup = bto_ast_declared(binding, SKD_SPACE_WORKGROUP);
	BTOASTNode* const written = bto_ast_expr(binding)->type;
	BTOASTNode* const annotation = workgroup ? bto_ast_child(written, 0) : written;
	const SKDType* const annotated = annotation
		? bto_sema_annotation(sema, annotation, value)
		: SKD_NULLPTR;
	const SKDType* const type = annotated ? annotated : &SKD_TYPE_VOID;
	if (annotated) {
		bto_sema_annotate(sema, binding, annotated);
	}
	if (annotated && workgroup) {
		bto_sema_annotate(sema, written, annotated);
		bto_sema_add_edge(sema, binding, SKD_NULLPTR, SKD_IR_SCOPE_THREAD, SKD_IR_STAGE_ALL);
	}
	if (!bto_sema_ok(type)) {
		return type;
	} else if (workgroup && constant) {
		return bto_sema_error(sema, binding, "workgroup memory cannot be used in a 'const fn'");
	} else if (workgroup && valued) {
		return bto_sema_error_note(sema, binding,
			"workgroup memory is undefined until it is written",
			"workgroup memory cannot be initialized");
	}
	return type;
}

static const SKDType* bto_sema_let_value(BTOSema* sema, BTOASTNode* node, const SKDType* want) {
	BTOASTNode* const binding = bto_ast_child(node, 0);
	BTOASTNode* const value = bto_ast_child(node, 1);
	const SKDType* const have = bto_sema_value(sema, value, want);
	const SKDType* const type = bto_sema_place(sema, binding, have, false, false);
	bto_sema_propagate(type);
	bto_sema_annotate(sema, binding, type);
	// Record the value a reference or handle is bound to for the overlap and sampler checks.
	if (bto_sema_is_reference_or_handle(type)) {
		bto_sema_record_trace(sema, binding, value, 0);
	}
	return type;
}

static const SKDType* bto_sema_written_type(const BTOASTNode* item) {
	return item->kind != BTO_AST_PATTERN && bto_ast_expr(item)->type ? item->resolved : SKD_NULLPTR;
}

static SKDBool bto_sema_is_bit_container(const SKDType* type) {
	if (!skd_type_is_lane(type)) {
		return false;
	}
	return (skd_type_kinds(type) & SKD_KINDS_INT) != 0;
}

static const SKDType* bto_sema_check_bit_fields(BTOSema* sema, BTOASTNode* node,
                                                const SKDType* container)
{
	const SKDType* const lane = skd_type_scalar_part(container);
	const SKDUint32 bits = skd_type_scalar_of(container).bits;
	const SKDType* result = &SKD_TYPE_VOID;
	SKDUint64 offset = 0;
	for (SKDLength n = node->count, i = 0; i < n; i++) {
		BTOASTNode* const field = bto_ast_child(node, i);
		SKDUint64 width = 0;
		if (field->kind == BTO_AST_POISON_DECL) {
			result = &SKD_TYPE_POISON;
			continue;
		}
		BTOASTNode* const written = bto_ast_child(field, 1);
		const SKDType* const checked =
			bto_sema_check_range(sema, written, "a bit field is 1 to 64 bits wide", 1, 64, &width);
		result = bto_sema_join(checked, result);
		bto_ast_ref(field)->index = (SKDUint32)offset;
		offset += width;
	}
	bto_sema_propagate(result);
	return offset <= bits
		? container
		: bto_sema_report_amount(sema, node, lane, SKD_STRING(""), SKD_STRING("has"), bits,
			SKD_STRING("bit"), offset);
}

static SKDBool bto_sema_fits_bits(SKDUint64 value, SKDUint64 width, SKDBool sign) {
	if (width == 64) {
		return true;
	} else if (!sign) {
		return value >> width == 0;
	}
	const SKDSint64 half = (SKDSint64)1 << (width - 1);
	return (SKDSint64)value >= -half && (SKDSint64)value < half;
}

static const SKDType* bto_sema_check_bit_value(BTOSema* sema, BTOASTNode* field) {
	BTOASTNode* const value = bto_ast_child(field, 0);
	const SKDUint64 width = bto_ast_bit_width(field);
	const SKDBool sign = skd_type_is_signed(value->resolved);
	const SKDType* const folded = bto_sema_fold(sema, value);
	bto_sema_propagate(folded);
	for skd_slice_each(const SKDUint64, lane, value->constant->values) {
		if (bto_sema_fits_bits(*lane, width, sign)) {
			continue;
		} else if (sign) {
			return bto_sema_error(sema, value, "{} does not fit in {} bits", (SKDSint64)*lane, width);
		}
		return bto_sema_error(sema, value, "{} does not fit in {} bits", *lane, width);
	}
	return value->resolved;
}

static const SKDType* bto_sema_pack_value(BTOSema* sema, BTOASTNode* field,
                                          const SKDType* container)
{
	BTOASTNode* const value = bto_ast_child(field, 0);
	const SKDType* const lane = skd_type_scalar_part(container);
	if (value->kind == BTO_AST_PLACEHOLDER) {
		return container;
	}
	const SKDType* have = bto_sema_expression(sema, value, SKD_NULLPTR);
	if (bto_sema_var(sema, have)) {
		have = bto_sema_check(sema, value, lane, have);
	} else if (have != lane && have != container) {
		have = bto_sema_report_mismatch(sema, value, lane, have);
	}
	bto_sema_propagate(have);
	return bto_sema_is_constant(value, BTO_SEMA_CONST_NOW)
		? bto_sema_check_bit_value(sema, field)
		: have;
}

SKD_NOINLINE static const SKDType* bto_sema_pack(BTOSema* sema, BTOASTNode* node,
                                                 const SKDType* want)
{
	if (!want) {
		return bto_sema_error(sema, node, "cannot tell the type of this '< ... >'");
	} else if (!bto_sema_is_bit_container(want)) {
		return bto_sema_error(sema, node, "'{}' cannot be built with '< ... >'", want);
	}
	const SKDType* result = bto_sema_check_bit_fields(sema, node, want);
	bto_sema_propagate(result);
	for (SKDLength n = node->count, i = 0; i < n; i++) {
		result = bto_sema_join(bto_sema_pack_value(sema, bto_ast_child(node, i), want), result);
	}
	return bto_sema_join(result, want);
}

static const SKDType* bto_sema_fold_pack(BTOSema* sema, BTOASTNode* node) {
	const SKDType* const type = node->resolved;
	const SKDUint32 n_lanes = skd_type_lanes(type);
	SKDUint64 lanes[4] = { 0, 0, 0, 0 };
	for (SKDLength n = node->count, i = 0; i < n; i++) {
		BTOASTNode* const field = bto_ast_child(node, i);
		BTOASTNode* const value = bto_ast_child(field, 0);
		if (value->kind == BTO_AST_PLACEHOLDER) {
			continue;
		}
		const SKDType* const folded = bto_sema_fold(sema, value);
		bto_sema_propagate(folded);
		const SKDUint64 mask = bto_ast_bit_mask(field);
		const SKDLanes values = value->constant->values;
		const SKDLength step = skd_slice_length(values) == 1 ? 0 : 1;
		for (SKDUint32 k = 0; k < n_lanes; k++) {
			lanes[k] |= (skd_slice_load(values, k * step) & mask) << bto_ast_ref(field)->index;
		}
	}
	SKDConst* const constant = bto_sema_alloc_constant(sema, node);
	skd_const_init(sema->ctx, constant, bto_sema_tree(sema), type);
	for (SKDUint32 k = 0; k < n_lanes; k++) {
		skd_slice_store(constant->values, k, skd_const_normalize(type, lanes[k]));
	}
	return &SKD_TYPE_VOID;
}

// Bind 'binding', a name or a pattern of names, to 'have' and declare the names. Each name of a
// pattern is bound to its part of 'have', and a part that failed is poison for every name in it.
SKD_NOINLINE static const SKDType* bto_sema_destructure(BTOSema* sema, BTOASTNode* binding,
                                                        const SKDType* have)
{
	const SKDType* const type = skd_type_nonref(have);
	const SKDBool through_reference = have->kind == SKD_TYPE_KIND_REF;
	const SKDBool bits = binding->op == BTO_TOKEN_LT;
	const SKDBool pattern = binding->kind == BTO_AST_PATTERN;
	const SKDLength n_items = pattern ? bto_ast_count_pattern(binding) : 0;
	const SKDLength length = skd_type_length(type);
	const SKDBool fits = n_items == binding->count ? n_items == length : n_items <= length;
	const SKDType* const annotated = binding->kind == BTO_AST_DECL
		? bto_sema_written_type(binding)
		: SKD_NULLPTR;
	const SKDType* checked = have;
	const SKDType* result = &SKD_TYPE_VOID;
	if (binding->kind == BTO_AST_POISON_DECL) {
		return &SKD_TYPE_POISON;
	} else if (binding->kind == BTO_AST_BIT_FIELD) {
		return bto_sema_destructure(sema, bto_ast_child(binding, 0), have);
	} else if (!pattern) {
		checked = annotated && annotated != have
			? bto_sema_report_mismatch(sema, binding, annotated, have)
			: have;
		bto_sema_annotate(sema, binding, checked);
		if (!bto_ast_is_placeholder(binding)) {
			bto_sema_declare_value(sema, binding);
		}
		return checked;
	} else if (!bto_sema_ok(have) || binding->op == BTO_TOKEN_LPAREN) {
	} else if (bits && !bto_sema_is_bit_container(have)) {
		checked = bto_sema_error(sema, binding, "expected an integer or integer vector but found '{}'",
			have);
	} else if (bits) {
		checked = bto_sema_check_bit_fields(sema, binding, have);
	} else if (binding->op == BTO_TOKEN_LBRACE && type->kind != SKD_TYPE_KIND_STRUCT) {
		checked = bto_sema_error(sema, binding, "expected a struct but found '{}'", have);
	} else if (binding->op == BTO_TOKEN_LBRACKET
	        && !(type->kind == SKD_TYPE_KIND_ARRAY || type->kind == SKD_TYPE_KIND_VECTOR
	          || type->kind == SKD_TYPE_KIND_MATRIX || type->kind == SKD_TYPE_KIND_TABLE))
	{
		checked = bto_sema_error(sema, binding,
			"expected an array, vector, matrix, or table but found '{}'", have);
	} else if (bto_sema_uncounted(type)) {
		checked = bto_sema_error(sema, binding, "'{}' has a count that is not known here", type);
	} else if (skd_type_is_unsized(type)) {
		checked = bto_sema_error(sema, binding, "an unsized array cannot be destructured");
	} else if (!fits) {
		SKDString noun = SKD_STRING("element");
		if (type->kind == SKD_TYPE_KIND_STRUCT) {
			noun = SKD_STRING("field");
		} else if (type->kind == SKD_TYPE_KIND_VECTOR) {
			noun = SKD_STRING("lane");
		} else if (type->kind == SKD_TYPE_KIND_MATRIX) {
			noun = SKD_STRING("column");
		}
		checked = bto_sema_report_amount(sema, binding, type, SKD_STRING(""), SKD_STRING("has"),
			length, noun, n_items);
	}
	if (!bto_sema_nest(sema, binding)) {
		return binding->resolved;
	}
	bto_sema_annotate(sema, binding, bto_sema_ok(checked) ? have : &SKD_TYPE_POISON);
	for (SKDLength n = bits ? binding->count : n_items, i = 0; i < n; i++) {
		BTOASTNode* const item = bto_ast_child(binding, i);
		const SKDType* part = &SKD_TYPE_POISON;
		if (bto_sema_ok(checked) && !bits) {
			part = binding->op == BTO_TOKEN_LPAREN ? bto_sema_elem(have, i) : skd_type_member(type, i);
		}
		if (bto_sema_ok(checked) && bits) {
			part = have;
		} else if (through_reference && bto_sema_ok(checked) && skd_type_is_handle(part)) {
			part = bto_sema_error(sema, item, "a reference cannot refer to '{}'", part);
		} else if (through_reference && bto_sema_ok(checked)) {
			part = bto_sema_reference_type(sema, part, skd_type_space_of(have));
		}
		if (item->kind == BTO_AST_PATTERN) {
			bto_sema_record_trace(sema, item, binding, i);
		}
		result = bto_sema_join(bto_sema_destructure(sema, item, part), result);
		if (item->kind == BTO_AST_DECL && bto_sema_is_reference_or_handle(item->resolved)) {
			bto_sema_record_trace(sema, item, binding, i);
		}
	}
	return bto_sema_unnest(sema, bto_sema_join(checked, result));
}

static const SKDType* bto_sema_unpack(BTOSema* sema, BTOASTNode* pattern, BTOASTNode* value) {
	const SKDLength n_items = bto_ast_count_pattern(pattern);
	if (value->kind != BTO_AST_CALL) {
		return bto_sema_error(sema, value, "only a call can be unpacked into several variables");
	}
	SKDArena* const scratch = skd_acquire_scratch(sema->ctx);
	const SKDType** const types = BTO_SEMA_TEMP(sema, scratch, const SKDType*, n_items);
	for (SKDLength i = 0; i < n_items; i++) {
		types[i] = bto_sema_written_type(bto_ast_child(pattern, i));
	}
	const BTOSemaWant want = { n_items, types, n_items != pattern->count };
	const SKDType* const result = bto_sema_call(sema, value, want);
	bto_sema_release(sema, scratch);
	return result;
}

static void bto_sema_declare_values(BTOSema* sema, BTOASTNode* node, SKDLength count) {
	for (SKDLength i = 0; i < count; i++) {
		bto_sema_declare_value(sema, bto_ast_child(node, i));
	}
}

static void bto_sema_declare_context(BTOSema* sema, BTOASTNode* node, const SKDType* type) {
	BTOSemaScope* const scope = &sema->scopes[skd_vec_length(sema->scopes) - 1];
	const BTOSemaSymbol symbol = {
		BTO_SEMA_VALUE, BTO_SEMA_RESOLVED, SKD_STRING_INIT(""), node, type
	};
	skd_table_insert(sema->ctx, &scope->names, skd_hash_key(type), skd_vec_length(scope->symbols));
	skd_vec_push(sema->ctx, scope->symbols, symbol);
}

static void bto_sema_with(BTOSema* sema, BTOASTNode* node) {
	BTOASTNode* const binding = bto_ast_child(node, 0);
	BTOASTNode* const written = bto_ast_expr(binding)->type;
	const SKDType* type = bto_sema_annotation(sema, written, bto_ast_child(node, 1));
	type = bto_sema_place(sema, written, type, false, true);
	if (!skd_type_has_data(type)) {
		type = bto_sema_error(sema, written, "the fields of '{}' come only from the stage", type);
	}
	bto_sema_annotate(sema, binding, type);
	// Even a context whose value failed is declared for the calls in the block.
	if (bto_sema_ok(type)) {
		bto_sema_let_value(sema, node, type);
		bto_sema_declare_context(sema, binding, type);
	}
}

// Check a 'let' of a name, with or without a value, or of a pattern destructuring the value.
SKD_NOINLINE static void bto_sema_let(BTOSema* sema, BTOASTNode* node) {
	BTOASTNode* const binding = bto_ast_child(node, 0);
	const SKDBool pattern = binding->kind == BTO_AST_PATTERN;
	const SKDBool valued = node->count == 2;
	BTOASTNode* const value = valued ? bto_ast_child(node, 1) : SKD_NULLPTR;
	if (node->op == BTO_TOKEN_WITH) {
		bto_sema_with(sema, node);
		return;
	}
	const SKDType* result = bto_sema_let_binding(sema, binding, value, valued);
	if (!bto_sema_ok(result)) {
	} else if (pattern && binding->op == BTO_TOKEN_LPAREN) {
		result = bto_sema_unpack(sema, binding, value);
	} else if (pattern) {
		result = bto_sema_value(sema, value, SKD_NULLPTR);
	} else if (valued) {
		const SKDType* const want = bto_sema_ok(binding->resolved) ? binding->resolved : SKD_NULLPTR;
		result = bto_sema_let_value(sema, node, want);
	} else if (bto_sema_is_reference_or_handle(result)) {
		result = bto_sema_error(sema, node, "a '{}' must be bound where it is declared", result);
	}
	if (pattern && bto_sema_ok(result)) {
		bto_sema_record_trace(sema, binding, value, 0);
	}
	bto_sema_destructure(sema, binding, result);
}

static BTOSemaKind bto_sema_decl_kind(const BTOASTNode* decl) {
	if (decl->kind == BTO_AST_FN) {
		return BTO_SEMA_FUNCTION;
	} else if (decl->kind == BTO_AST_CONST) {
		return BTO_SEMA_CONST;
	}
	return bto_ast_is_feature(decl) ? BTO_SEMA_FEATURE : BTO_SEMA_TYPE;
}

SKD_NOINLINE static void bto_sema_poison(BTOSema* sema, const BTOASTNode* node) {
	BTOASTNode* const partial = bto_ast_stmt(node)->target;
	sema->body.leaves++;
	if (!partial) {
		return;
	} else if (partial->kind == BTO_AST_LET) {
		bto_sema_destructure(sema, bto_ast_child(partial, 0), &SKD_TYPE_POISON);
	} else if (partial->kind == BTO_AST_FN || partial->kind == BTO_AST_CONST
	        || bto_ast_is_type(partial))
	{
		bto_sema_declare_poison(sema, bto_sema_decl_kind(partial), partial);
	}
}

SKD_NOINLINE static void bto_sema_block(BTOSema* sema, BTOASTNode* node) {
	const SKDLength scopes = skd_vec_length(sema->scopes);
	bto_sema_annotate(sema, node, &SKD_TYPE_VOID);
	const SKDUint8 outer = sema->body.fast;
	sema->body.fast = bto_ast_math(node, outer);
	bto_sema_push_scope(sema);
	bto_sema_statements(sema, bto_ast_children(node));
	bto_sema_pop_scopes(sema, scopes);
	sema->body.fast = outer;
}

static void bto_sema_condition(BTOSema* sema, BTOASTNode* node) {
	const SKDType* const checked = node
		? bto_sema_check_bool(sema, node, bto_sema_value(sema, node, SKD_NULLPTR))
		: &SKD_TYPE_POISON;
	if (bto_sema_ok(checked) && bto_sema_is_constant(node, BTO_SEMA_CONST_NOW)) {
		bto_sema_fold_portable(sema, node);
	}
}

static void bto_sema_optional(BTOSema* sema, BTOASTNode* node) {
	if (node) {
		bto_sema_statement(sema, node);
	}
}

static SKDUint8 bto_sema_enter(BTOSema* sema, const BTOASTNode* node) {
	const SKDUint8 scope = bto_ast_scope(node);
	const SKDUint8 saved = sema->body.scope;
	// Nested regions can be less uniform than the surrounding one but not more.
	sema->body.scope = SKD_MAX(scope, saved);
	return saved;
}

static void bto_sema_leave(BTOSema* sema, SKDUint8 saved) {
	// The scope becomes divergent after a return, kill, break, or continue in divergent code.
	const SKDBool diverged = bto_sema_has(sema, BTO_SEMA_DIVERGENT_EXIT | BTO_SEMA_DIVERGENT_BREAK);
	sema->body.scope = diverged ? (SKDUint8)SKD_IR_SCOPE_THREAD : saved;
}

SKD_NOINLINE static void bto_sema_if(BTOSema* sema, BTOASTNode* node) {
	const SKDLength scopes = skd_vec_length(sema->scopes);
	const SKDUint8 saved = bto_sema_enter(sema, node);
	const SKDUint8 inner = sema->body.scope;
	BTOASTNode* arm = node;
	// Names are declared only in arms with an initializer. Each of those arms is given a separate
	// scope that stays open for the arms after it.
	for (; arm && arm->kind == BTO_AST_IF; arm = bto_ast_child(arm, 3)) {
		BTOASTNode* const init = bto_ast_child(arm, 0);
		sema->body.scope = inner;
		if (init) {
			bto_sema_push_scope(sema);
		}
		bto_sema_optional(sema, init);
		bto_sema_condition(sema, bto_ast_child(arm, 1));
		bto_sema_block(sema, bto_ast_child(arm, 2));
	}
	sema->body.scope = inner;
	if (arm) {
		bto_sema_block(sema, arm);
	}
	bto_sema_pop_scopes(sema, scopes);
	bto_sema_leave(sema, saved);
}

static const SKDType* bto_sema_iterated(BTOSema* sema, BTOASTNode* source, SKDBool names_type,
                                        const SKDType* have)
{
	const SKDType* const iterated = skd_type_nonref(have);
	const SKDTypeKind kind = skd_type_kind(iterated);
	const SKDBool through_reference = have->kind == SKD_TYPE_KIND_REF;
	const SKDBool sequence = kind == SKD_TYPE_KIND_ARRAY || kind == SKD_TYPE_KIND_VECTOR;
	const SKDBool keys = skd_type_is_key(iterated);
	const SKDBool over_keys = names_type && keys;
	const SKDBool over_elements = !names_type && sequence;
	const SKDType* const elem = over_elements ? skd_type_member(iterated, 0) : iterated;
	const SKDBool open = over_keys && kind == SKD_TYPE_KIND_DOMAIN
	                  && skd_type_domain_count(have) > 0xffffffffu;
	if (!bto_sema_ok(have)) {
		return have;
	} else if (over_elements && skd_type_is_unsized(iterated)) {
		return bto_sema_error(sema, source, "an unsized array cannot be iterated");
	} else if (open) {
		return bto_sema_error(sema, source, "open domains cannot be iterated");
	} else if (!over_keys && !over_elements) {
		return bto_sema_error(sema, source, "'{}' cannot be iterated", have);
	} else if (through_reference && skd_type_is_handle(elem)) {
		return bto_sema_error(sema, source, "a reference cannot refer to '{}'", elem);
	}
	return through_reference ? bto_sema_reference_type(sema, elem, skd_type_space_of(have)) : elem;
}

static const SKDType* bto_sema_check_for_in(BTOSema* sema, BTOASTNode* node) {
	BTOASTNode* const decl = bto_ast_child(node, 0);
	BTOASTNode* const source = bto_ast_child(node, 1);
	if (source->kind == BTO_AST_RANGE) {
		return bto_sema_annotate(sema, decl, bto_sema_range_bounds(sema, source));
	}
	BTOSemaRef ref;
	const SKDBool names_type = source->kind == BTO_AST_IDENT
	                   && bto_sema_find(sema, bto_ast_ref(source)->name, &ref)
	                   && bto_sema_symbol(sema, ref)->kind == BTO_SEMA_TYPE;
	const SKDType* have = SKD_NULLPTR;
	if (names_type) {
		have = bto_sema_annotate(sema, source, bto_sema_resolve(sema, ref));
	} else {
		bto_sema_mark(sema, BTO_SEMA_PLACE, true);
		have = bto_sema_value(sema, source, SKD_NULLPTR);
	}
	return bto_sema_annotate(sema, decl, bto_sema_iterated(sema, source, names_type, have));
}

SKD_NOINLINE static void bto_sema_for(BTOSema* sema, BTOASTNode* node) {
	const SKDLength scopes = skd_vec_length(sema->scopes);
	const SKDBool escaped = bto_sema_has(sema, BTO_SEMA_DIVERGENT_BREAK);
	const SKDBool for_in = bto_ast_is_for_in(node);
	BTOASTNode* const init = bto_ast_child(node, 0);
	bto_sema_push_scope(sema);
	if (for_in) {
		bto_sema_declare(sema, BTO_SEMA_VALUE, init, bto_sema_check_for_in(sema, node));
	} else {
		bto_sema_optional(sema, init);
	}
	const SKDUint8 saved = bto_sema_enter(sema, node);
	const SKDUint8 inner = sema->body.scope;
	const SKDLength breaks = sema->body.breaks;
	const SKDLength leaves = sema->body.leaves;
	bto_sema_mark(sema, BTO_SEMA_DIVERGENT_BREAK, false);
	sema->body.breaks = 0;
	sema->body.loops++;
	bto_sema_block(sema, bto_ast_child(node, 3));
	sema->body.loops--;
	bto_sema_leave(sema, inner);
	if (!for_in) {
		bto_sema_condition(sema, bto_ast_child(node, 1));
	}
	bto_sema_optional(sema, bto_ast_child(node, 2));
	if (bto_ast_endless(node) && sema->body.breaks == 0 && sema->body.leaves == leaves) {
		bto_sema_error(sema, node, "this loop never ends");
		bto_sema_note(sema, node->location[0], "nothing in it breaks out, returns, or kills");
	}
	sema->body.breaks = breaks;
	// Divergence from a break or continue lasts until the end of the enclosing loop.
	bto_sema_mark(sema, BTO_SEMA_DIVERGENT_BREAK, escaped);
	bto_sema_leave(sema, saved);
	bto_sema_pop_scopes(sema, scopes);
}

static const SKDType* bto_sema_requiring(BTOSema* sema, BTOASTNode* side) {
	const BTOASTNode* const generic = bto_sema_generic_of(sema, side);
	if (generic && !skd_type_is_count_param(generic->resolved)) {
		return bto_sema_report_generic(sema, side, generic, SKD_STRING("a count"));
	}
	return bto_sema_value(sema, side, SKD_NULLPTR);
}

SKD_NOINLINE static const SKDType* bto_sema_comparison_clause(BTOSema* sema, BTOASTNode* node,
                                                              SKDBool negate, SKDBool complain,
                                                              SKDUint32* index, BTOAffineSet* set)
{
	BTOASTNode* const lhs = node->kind == BTO_AST_BINARY ? bto_ast_child(node, 0) : SKD_NULLPTR;
	BTOASTNode* const rhs = lhs ? bto_ast_child(node, 1) : SKD_NULLPTR;
	const BTOTokenKind op = (BTOTokenKind)node->op;
	const SKDBool compare = bto_parse_is(op, BTO_TOKEN_FLAG_COMPARE);
	BTOAffine a;
	BTOAffine b;
	BTOAffine difference = bto_affine_exact(0);
	const SKDType* const checked = complain && lhs && compare
		? bto_sema_join(bto_sema_requiring(sema, lhs), bto_sema_requiring(sema, rhs))
		: &SKD_TYPE_VOID;
	if (bto_sema_ok(checked) && lhs && compare && bto_sema_form(sema, lhs, &a)
	 && bto_sema_form(sema, rhs, &b))
	{
		const BTOAffine left = bto_affine_normalize(&sema->affine, &a);
		const BTOAffine right = bto_affine_normalize(&sema->affine, &b);
		difference = bto_affine_sub(&sema->affine, &left, &right);
	}
	const SKDLength terms = skd_array_length(difference.terms);
	const SKDUint32 at = terms == 1 ? skd_array_load(difference.terms, 0).unknown : BTO_AFFINE_NONE;
	const SKDBool generic = at < sema->body.parameters;
	// A condition other than a comparison is true when non-zero.
	const SKDOperator relation = compare ? bto_token_row(op)->op : SKD_OPERATOR_NE;
	const BTOAffineSet allowed = bto_affine_relation(relation, negate);
	if (!bto_sema_ok(checked)) {
		return checked;
	} else if (!complain && at == BTO_AFFINE_NONE) {
		return &SKD_TYPE_POISON;
	} else if (terms > 1) {
		return bto_sema_error(sema, node, "comparing two parameters in a 'requires' clause is not "
			"supported yet");
	} else if (complain && !generic) {
		return bto_sema_error(sema, node, "expected a 'u32' parameter compared with a constant");
	} else if (*index != BTO_AFFINE_NONE && *index != at) {
		const SKDString first = sema->affine.unknowns[*index].name;
		const SKDString second = sema->affine.unknowns[at].name;
		return bto_sema_complain(complain, bto_sema_error(sema, node, "comparisons of '{}' and '{}' "
			"can't be joined by '||' in a 'requires' clause", first, second));
	}
	*index = at;
	*set = bto_affine_solve(&difference, &allowed);
	return &SKD_TYPE_VOID;
}

static const SKDType* bto_sema_clause(BTOSema* sema, BTOASTNode* node, SKDBool negate,
                                      SKDBool complain, SKDUint32* index, BTOAffineSet* set)
{
	BTOASTNode* const lhs = node->kind == BTO_AST_BINARY ? bto_ast_child(node, 0) : SKD_NULLPTR;
	const BTOTokenKind op = (BTOTokenKind)node->op;
	const SKDType* result = SKD_NULLPTR;
	BTOAffineSet other;
	if (!bto_sema_nest(sema, node)) {
		return node->resolved;
	} else if (node->kind == BTO_AST_UNARY && op == BTO_TOKEN_LNOT) {
		result = bto_sema_clause(sema, bto_ast_child(node, 0), !negate, complain, index, set);
	} else if (lhs && (op == BTO_TOKEN_LAND || op == BTO_TOKEN_LOR)) {
		const SKDType* const first = bto_sema_clause(sema, lhs, negate, complain, index, set);
		BTOASTNode* const rhs = bto_ast_child(node, 1);
		result = bto_sema_then(first, bto_sema_clause(sema, rhs, negate, complain, index, &other));
		if (bto_sema_ok(result)) {
			*set = (op == BTO_TOKEN_LOR) != negate
				? bto_affine_union(set, &other)
				: bto_affine_intersect(set, &other);
		}
	} else {
		result = bto_sema_comparison_clause(sema, node, negate, complain, index, set);
	}
	return bto_sema_unnest(sema, result);
}

// Narrow the parameter compared in 'node' to the values the clause allows.
SKD_NOINLINE static const SKDType* bto_sema_assume_clause(BTOSema* sema, BTOASTNode* node,
                                                          SKDBool negate, SKDBool complain)
{
	SKDUint32 index = BTO_AFFINE_NONE;
	BTOAffineSet set;
	const SKDType* const result = bto_sema_clause(sema, node, negate, complain, &index, &set);
	if (bto_sema_ok(result)) {
		BTOAffineUnknown* const unknown = &sema->affine.unknowns[index];
		unknown->set = bto_affine_intersect(&unknown->set, &set);
	}
	return complain ? result : &SKD_TYPE_VOID;
}

static const SKDType* bto_sema_assume(BTOSema* sema, BTOASTNode* node, SKDBool negate,
                                      SKDBool complain)
{
	BTOASTNode* const lhs = node->kind == BTO_AST_BINARY ? bto_ast_child(node, 0) : SKD_NULLPTR;
	const BTOTokenKind op = (BTOTokenKind)node->op;
	const BTOTokenKind joins = negate ? BTO_TOKEN_LOR : BTO_TOKEN_LAND;
	const SKDType* result = SKD_NULLPTR;
	if (!bto_sema_nest(sema, node)) {
		return node->resolved;
	} else if (node->kind == BTO_AST_UNARY && op == BTO_TOKEN_LNOT) {
		result = bto_sema_assume(sema, bto_ast_child(node, 0), !negate, complain);
	} else if (lhs && op == joins) {
		const SKDType* const first = bto_sema_assume(sema, lhs, negate, complain);
		result = bto_sema_join(bto_sema_assume(sema, bto_ast_child(node, 1), negate, complain), first);
	} else {
		result = bto_sema_assume_clause(sema, node, negate, complain);
	}
	return bto_sema_unnest(sema, result);
}

static void bto_sema_const_if(BTOSema* sema, BTOASTNode* node);

static void bto_sema_arm(BTOSema* sema, BTOASTNode* condition, SKDBool negate, BTOASTNode* arm) {
	const SKDLength n_unknowns = skd_vec_length(sema->affine.unknowns);
	if (!bto_sema_nest(sema, arm)) {
		return;
	}
	SKDArena* const scratch = skd_acquire_scratch(sema->ctx);
	BTOAffineSet* const saved = BTO_SEMA_TEMP(sema, scratch, BTOAffineSet, n_unknowns + 1);
	SKDBool empty = false;
	for (SKDLength i = 0; i < n_unknowns; i++) {
		saved[i] = sema->affine.unknowns[i].set;
	}
	bto_sema_assume(sema, condition, negate, false);
	for (SKDLength i = 0; i < n_unknowns; i++) {
		const SKDBool emptied = skd_array_length(sema->affine.unknowns[i].set.spans) == 0;
		if (skd_array_length(saved[i].spans) != 0 && emptied) {
			empty = true;
			break;
		}
	}
	if (empty) {
		bto_sema_error(sema, negate ? arm : condition, "no instance takes this arm");
		bto_sema_annotate(sema, arm, &SKD_TYPE_POISON);
	} else if (arm->kind == BTO_AST_CONST_IF) {
		bto_sema_const_if(sema, arm);
	} else {
		bto_sema_block(sema, arm);
	}
	for (SKDLength i = 0; i < n_unknowns; i++) {
		sema->affine.unknowns[i].set = saved[i];
	}
	bto_sema_release(sema, scratch);
	sema->depth--;
}

SKD_NOINLINE static void bto_sema_const_if(BTOSema* sema, BTOASTNode* node) {
	BTOASTNode* const condition = bto_ast_child(node, 0);
	BTOASTNode* const other = bto_ast_child(node, 2);
	bto_sema_annotate(sema, node, &SKD_TYPE_VOID);
	const SKDType* const have = bto_sema_check_constant(sema, condition, SKD_NULLPTR);
	const SKDType* const checked = bto_sema_check_bool(sema, condition, have);
	if (bto_sema_ok(checked) && bto_sema_instanced(condition)) {
		bto_ast_stmt(node)->target = node;
	} else {
		const SKDType* const type = bto_sema_constant_folded(sema, condition, checked);
		if (!bto_sema_ok(type)) {
			bto_sema_annotate(sema, node, type);
			return;
		}
		const SKDBool truth = *skd_slice_data(condition->constant->values) != 0;
		bto_ast_stmt(node)->target = bto_ast_child(node, truth ? 1 : 2);
	}
	bto_sema_arm(sema, condition, false, bto_ast_child(node, 1));
	if (other) {
		bto_sema_arm(sema, condition, true, other);
	}
}

SKD_NOINLINE static const SKDType* bto_sema_unroll_header(BTOSema* sema, const BTOASTNode* node) {
	const BTOASTNode* const init = bto_ast_child(node, 0);
	const BTOASTNode* const step = bto_ast_child(node, 2);
	if (!init || init->kind != BTO_AST_LET || init->count != 2
	 || bto_ast_child(init, 0)->kind != BTO_AST_DECL)
	{
		const BTOASTNode* const where = init ? init : node;
		return bto_sema_error(sema, where, "a 'const for' starts with 'let name = value;'");
	} else if (!bto_ast_child(node, 1)) {
		return bto_sema_error(sema, node, "a 'const for' needs a condition");
	}
	const BTOASTNode* const assigned = step && step->kind == BTO_AST_ASSIGN
		? bto_ast_child(step, 0)
		: SKD_NULLPTR;
	const SKDString variable = bto_ast_ref(bto_ast_child(init, 0))->name;
	const BTOASTNode* const where = step ? step : node;
	return assigned && assigned->kind == BTO_AST_IDENT
	    && skd_string_equal(bto_ast_ref(assigned)->name, variable)
		? &SKD_TYPE_VOID
		: bto_sema_error(sema, where, "the step of a 'const for' must assign to its loop variable");
}

static const SKDType* bto_sema_declare_loop_variable(BTOSema* sema, const BTOASTNode* decl,
                                                     BTOASTNode* loop, BTOASTNode** var)
{
	const SKDLocation at = decl->location[0];
	bto_ast_new(sema->ctx, sema->ast, BTO_AST_CONST, at, SKD_NULLPTR, 0, 0, var);
	(*var)->op = BTO_TOKEN_FOR;
	bto_ast_expr(*var)->target = loop;
	bto_ast_ref(*var)->name = bto_ast_ref(decl)->name;
	bto_sema_annotate(sema, *var, decl->resolved);
	bto_sema_push_scope(sema);
	return bto_sema_declare(sema, BTO_SEMA_CONST, *var, decl->resolved);
}

static const SKDType* bto_sema_check_step(BTOSema* sema, BTOASTNode* step, const SKDType* type) {
	BTOASTNode* const source = bto_ast_child(step, 1);
	const BTOTokenKind op = bto_ast_op(step);
	const SKDType* const checked = op == BTO_TOKEN_POW
		? bto_sema_exponent(sema, step, type, source)
		: bto_sema_compile_time(sema, source, type);
	const SKDBool operates = op != BTO_TOKEN_ASSIGN && op != BTO_TOKEN_POW;
	return bto_sema_ok(checked) && operates && bto_sema_rule(sema, op, type, type) != type
		? bto_sema_report_operator(sema, step, type, type)
		: checked;
}

SKD_NOINLINE static const SKDType* bto_sema_unroll_variable(BTOSema* sema, BTOASTNode* node) {
	BTOASTNode* const decl = bto_ast_child(bto_ast_child(node, 0), 0);
	BTOASTNode* const value = bto_ast_child(bto_ast_child(node, 0), 1);
	BTOASTNode* const written = bto_ast_expr(decl)->type;
	const SKDType* const annotated = written ? bto_sema_type(sema, written) : SKD_NULLPTR;
	bto_sema_annotate(sema, decl, bto_sema_compile_time(sema, value, annotated));
	return skd_type_underlying(decl->resolved)->kind == SKD_TYPE_KIND_SCALAR
		? decl->resolved
		: bto_sema_error(sema, decl,
			"the variable of a 'const for' must be a scalar, an enum, or a domain, not '{}'",
			decl->resolved);
}

SKD_NOINLINE static BTOAffineSpan bto_sema_type_span(const SKDType* type) {
	const BTOAffineSet range = bto_affine_type_set(type);
	const BTOAffineSpan span = { bto_affine_least(&range), bto_affine_most(&range) };
	return span;
}

// Find the last value of a loop variable that stops before 'form', or at it when 'before' is false.
SKD_NOINLINE static BTOAffine bto_sema_last_value(BTOSema* sema, const BTOAffine* form,
                                                  SKDBool before)
{
	const BTOAffine end = bto_affine_normalize(&sema->affine, form);
	const BTOAffine one = bto_affine_exact(before ? 1 : 0);
	return bto_affine_sub(&sema->affine, &end, &one);
}

// Make 'var' an unknown bounded by 'least'..'most' and by the values of the type of 'decl'.
SKD_NOINLINE static void bto_sema_push_bound(BTOSema* sema, const BTOASTNode* decl,
                                             const BTOASTNode* var, const BTOAffine* least,
                                             const BTOAffine* most)
{
	const BTOAffineSet range = bto_affine_type_set(decl->resolved);
	const BTOAffineSpan high = bto_affine_hull(&sema->affine, most);
	const BTOAffineSpan low = bto_affine_hull(&sema->affine, least);
	const BTOAffineSet edge = bto_affine_set(low.low, high.high);
	const BTOAffineSet set = bto_affine_intersect(&range, &edge);
	const SKDUint32 unknown = bto_affine_push(&sema->affine, bto_ast_ref(decl)->name, &set);
	bto_affine_bound(&sema->affine, unknown, least, most);
	bto_sema_name_unknown(sema, var, unknown);
}

static void bto_sema_bound_variable(BTOSema* sema, const BTOASTNode* node, const BTOASTNode* var) {
	const BTOASTNode* const decl = bto_ast_child(bto_ast_child(node, 0), 0);
	const BTOASTNode* const start = bto_ast_child(bto_ast_child(node, 0), 1);
	const BTOASTNode* const cond = bto_ast_child(node, 1);
	const BTOASTNode* const step = bto_ast_child(node, 2);
	const BTOASTNode* const source = bto_ast_child(step, 1);
	const SKDConst* const by = bto_ast_op(step) == BTO_TOKEN_ADD ? source->constant : SKD_NULLPTR;
	const BTOAffineSpan span = bto_sema_type_span(decl->resolved);
	const SKDSint64 stride = by ? bto_affine_value(decl->resolved, *skd_slice_data(by->values)) : 0;
	BTOAffine least = bto_affine_exact(span.low);
	BTOAffine most = bto_affine_exact(span.high);
	BTOAffine form;
	const BTOASTNode* const lhs = cond->kind == BTO_AST_BINARY ? bto_ast_child(cond, 0) : SKD_NULLPTR;
	if (lhs && lhs->kind == BTO_AST_IDENT && bto_ast_expr(lhs)->target == var
	 && (cond->op == BTO_TOKEN_LT || cond->op == BTO_TOKEN_LEQ)
	 && bto_sema_form(sema, bto_ast_child(cond, 1), &form))
	{
		most = bto_sema_last_value(sema, &form, cond->op == BTO_TOKEN_LT);
	}
	if (stride > 0 && bto_affine_hull(&sema->affine, &most).high <= span.high - stride
	 && bto_sema_form(sema, start, &form))
	{
		least = bto_affine_normalize(&sema->affine, &form);
	}
	bto_sema_push_bound(sema, decl, var, &least, &most);
}

// Check a 'const for' as unrolled once per value of the variable. The bounds of the variable, from
// the condition and step or from the keys of 'in', are assumed inside the body.
SKD_NOINLINE static void bto_sema_const_for(BTOSema* sema, BTOASTNode* node) {
	const SKDLength mark = skd_vec_length(sema->affine.unknowns);
	const SKDBool in = bto_ast_is_for_in(node);
	BTOASTNode* const cond = bto_ast_child(node, 1);
	bto_sema_annotate(sema, node, &SKD_TYPE_VOID);
	const SKDType* result = in
		? bto_sema_check_for_in(sema, node)
		: bto_sema_unroll_header(sema, node);
	result = in ? result : bto_sema_then(result, bto_sema_unroll_variable(sema, node));
	if (!bto_sema_ok(result)) {
		bto_sema_annotate(sema, node, result);
		return;
	}
	BTOASTNode* const decl = in ? bto_ast_child(node, 0) : bto_ast_child(bto_ast_child(node, 0), 0);
	BTOASTNode* var = decl;
	const SKDBool range = in && cond->kind == BTO_AST_RANGE;
	if (range && !bto_sema_is_constant(cond, BTO_SEMA_CONST_COMPILE_TIME)) {
		bto_sema_annotate(sema, node, bto_sema_error(sema, cond, "expected a constant expression"));
		return;
	}
	if (in && !bto_ast_is_for_in_keys(node) && !range) {
		bto_sema_push_scope(sema);
		bto_sema_declare(sema, BTO_SEMA_VALUE, decl, decl->resolved);
	} else if (in) {
		BTOAffineSet set = bto_affine_type_set(decl->resolved);
		if (range) {
			const SKDConst* const first = bto_ast_child(cond, 0)->constant;
			const SKDConst* const last = bto_ast_child(cond, 1)->constant;
			if (first && last) {
				const SKDScalarType scalar = skd_type_scalar_of(decl->resolved);
				const SKDUint64 from = *skd_slice_data(first->values);
				const SKDUint64 to = *skd_slice_data(last->values);
				const SKDSint32 order = skd_type_domain_compare(scalar, from, to);
				const SKDBool inclusive = cond->op == BTO_TOKEN_IRANGE;
				if (order < 0 || (inclusive && order == 0)) {
					const SKDSint64 low = (SKDSint64)skd_const_normalize(decl->resolved, from);
					const SKDSint64 high =
						(SKDSint64)skd_const_normalize(decl->resolved, to - !inclusive);
					if (low <= high) {
						set = bto_affine_set(low, high);
					}
				}
			}
		}
		bto_sema_declare_loop_variable(sema, decl, node, &var);
		bto_sema_name_unknown(sema, var, bto_affine_push(&sema->affine, bto_ast_ref(decl)->name, &set));
	} else {
		bto_sema_declare_loop_variable(sema, decl, node, &var);
		result = bto_sema_check_bool(sema, cond, bto_sema_check_constant(sema, cond, SKD_NULLPTR));
		BTOASTNode* const step = bto_ast_child(node, 2);
		result = bto_sema_then(result, bto_sema_check_step(sema, step, decl->resolved));
		bto_sema_annotate(sema, node, result);
		if (!bto_sema_ok(result)) {
			return;
		}
		bto_sema_bound_variable(sema, node, var);
	}
	bto_sema_block(sema, bto_ast_child(node, 3));
	skd_vec_resize(sema->ctx, sema->affine.unknowns, mark);
	bto_ast_stmt(node)->target = var;
}

static SKDBool bto_sema_is_foldable(const BTOASTNode* node) {
	const SKDType* const type = node->resolved;
	const SKDUint8 kind = node->kind;
	if (kind != BTO_AST_UNARY && kind != BTO_AST_BINARY && kind != BTO_AST_CAST
	 && kind != BTO_AST_CONDITIONAL && kind != BTO_AST_INDEX && kind != BTO_AST_FIELD_EXPR)
	{
		return false;
	} else if (!bto_sema_ok(type) || node->constant || skd_type_is_generic(type)) {
		return false;
	} else if (type->kind == SKD_TYPE_KIND_SIG || type->kind == SKD_TYPE_KIND_REF) {
		return false;
	} else if (type->kind == SKD_TYPE_KIND_INFER) {
		return false;
	}
	return bto_sema_is_constant(node, BTO_SEMA_CONST_NOW) && !bto_sema_instanced(node);
}

static void bto_sema_fold_expressions(BTOSema* sema, BTOASTNode* node) {
	if (node->kind == BTO_AST_BLOCK) {
		return;
	} else if (bto_sema_is_foldable(node)) {
		bto_sema_fold_portable(sema, node);
		return;
	} else if (!bto_sema_nest(sema, node)) {
		return;
	}
	for (SKDLength n = node->count, i = 0; i < n; i++) {
		BTOASTNode* const child = bto_ast_child(node, i);
		if (child) {
			bto_sema_fold_expressions(sema, child);
		}
	}
	sema->depth--;
}

SKD_NOINLINE static void bto_sema_jump(BTOSema* sema, BTOASTNode* node) {
	const SKDString name = BTO_AST_KINDS[(BTOASTKind)node->kind].text;
	const SKDBool looped = sema->body.loops != 0 && sema->body.scope == SKD_IR_SCOPE_THREAD;
	sema->body.flags |= looped ? BTO_SEMA_DIVERGENT_BREAK : 0;
	sema->body.breaks += node->kind == BTO_AST_BREAK;
	if (sema->body.loops == 0) {
		bto_sema_error(sema, node, "'{}' must be inside a loop", name);
	}
}

SKD_NOINLINE static void bto_sema_kill(BTOSema* sema, BTOASTNode* node) {
	const SKDIROpcode opcode = node->kind == BTO_AST_KILL ? SKD_IR_KILL : SKD_IR_DEMOTE;
	const SKDIROpcodeRow* const row = &SKD_IR_OPCODES[opcode];
	const SKDString name = BTO_AST_KINDS[(BTOASTKind)node->kind].text;
	if (bto_ast_attr(sema->body.function, BTO_ATTR_CONST)) {
		bto_sema_error(sema, node, "'{}' cannot be used in a 'const fn'", name);
	} else {
		bto_sema_add_edge(sema, node, SKD_NULLPTR, (SKDUint8)row->scope, (SKDUint8)row->stages);
	}
}

SKD_NOINLINE static const SKDType* bto_sema_results(BTOSema* sema) {
	return sema->body.result->kind == SKD_TYPE_KIND_TUPLE
		? sema->body.result
		: bto_sema_intern_tuple(sema, &sema->body.result, 1);
}

SKD_NOINLINE static void bto_sema_return(BTOSema* sema, BTOASTNode* node) {
	const BTOASTNodes values = bto_ast_children(node);
	const SKDLength arity = bto_sema_result_count(sema->body.result);
	SKDLength n_values = 0;
	if (skd_slice_length(values) == 1 && arity != 1
	 && skd_slice_load(values, 0)->kind == BTO_AST_CALL)
	{
		const BTOSemaWant results = { arity, skd_type_tuple_elems(sema->body.result), false };
		bto_sema_call(sema, *skd_slice_data(values), results);
		return;
	}
	if (bto_sema_ok(bto_sema_fill(sema, node, bto_sema_results(sema), &n_values))) {
		if (n_values != arity) {
			const SKDString name = bto_ast_ref(sema->body.function)->name;
			bto_sema_report_amount(sema, node, SKD_NULLPTR, name, SKD_STRING("returns"), arity,
				SKD_STRING("value"), n_values);
		}
	}
}

SKD_NOINLINE static void bto_sema_type_decl(BTOSema* sema, BTOASTNode* node) {
	if (bto_sema_ok(bto_sema_declare(sema, BTO_SEMA_TYPE, node, SKD_NULLPTR))) {
		const SKDLength scope = skd_vec_length(sema->scopes) - 1;
		const BTOSemaRef ref = { scope, skd_vec_length(sema->scopes[scope].symbols) - 1 };
		bto_sema_resolve(sema, ref);
	}
}

SKD_NOINLINE static void bto_sema_const_decl(BTOSema* sema, BTOASTNode* node) {
	bto_sema_declare(sema, BTO_SEMA_CONST, node, bto_sema_const(sema, node));
}

// Test if 'node' failed so early it could have been any statement, as with a parse error or a lone
// unknown name that may be a mistyped 'break', 'return', or 'kill'.
static SKDBool bto_sema_lost(const BTOASTNode* node) {
	const BTOASTNode* const name = node->kind == BTO_AST_EXPR_STMT ? bto_ast_child(node, 0) : node;
	return node->kind == BTO_AST_POISON_STMT
	    || (name->kind == BTO_AST_IDENT && !bto_sema_ok(name->resolved));
}

static void bto_sema_statement(BTOSema* sema, BTOASTNode* node) {
	const SKDLength scopes = skd_vec_length(sema->scopes);
	const SKDLength n_vars = sema->n_vars;
	const SKDLength n_links = skd_vec_length(sema->links);
	const SKDBool exits = node->kind == BTO_AST_KILL || node->kind == BTO_AST_RETURN;
	const SKDBool exiting = exits && sema->body.scope == SKD_IR_SCOPE_THREAD;
	sema->body.flags |= exiting ? BTO_SEMA_DIVERGENT_EXIT : 0;
	sema->body.leaves += exits;
	bto_sema_annotate(sema, node, &SKD_TYPE_VOID);
	if (!bto_sema_nest(sema, node)) {
		return;
	}
	switch (node->kind) {
	case BTO_AST_CONST_IF: bto_sema_const_if(sema, node); break;
	case BTO_AST_CONST_FOR: bto_sema_const_for(sema, node); break;
	case BTO_AST_BLOCK:
		bto_sema_check_attr_args(sema, node);
		bto_sema_block(sema, node);
		break;
	case BTO_AST_IF: bto_sema_if(sema, node); break;
	case BTO_AST_FOR: bto_sema_for(sema, node); break;
	case BTO_AST_BREAK: case BTO_AST_CONTINUE: bto_sema_jump(sema, node); break;
	case BTO_AST_KILL: case BTO_AST_DEMOTE: bto_sema_kill(sema, node); break;
	case BTO_AST_RETURN: bto_sema_return(sema, node); break;
	case BTO_AST_LET: bto_sema_let(sema, node); break;
	case BTO_AST_ASSIGN: bto_sema_assign(sema, node); break;
	case BTO_AST_EXPR_STMT:
		bto_sema_result(sema, bto_ast_child(node, 0));
		sema->body.leaves += bto_sema_lost(node);
		break;
	case BTO_AST_STRUCT: case BTO_AST_ENUM: case BTO_AST_DOMAIN: case BTO_AST_ALIAS:
		bto_sema_type_decl(sema, node);
		break;
	case BTO_AST_CONST: bto_sema_const_decl(sema, node); break;
	case BTO_AST_POISON_STMT: bto_sema_poison(sema, node); break;
	}
	sema->depth--;
	bto_sema_pop_scopes(sema, scopes);
	bto_sema_default_since(sema, n_vars, n_links);
	bto_sema_fold_expressions(sema, node);
}

enum BTOSemaFlow {
	BTO_SEMA_ENDS = 1, BTO_SEMA_BREAKS = 2
};

static SKDBool bto_sema_iterates(const BTOASTNode* loop) {
	if (!bto_ast_is_for_in(loop)) {
		return false;
	}
	const BTOASTNode* const source = bto_ast_child(loop, 1);
	const SKDType* const type = skd_type_nonref(source->resolved);
	if (!bto_sema_ok(type)) {
		return false;
	} else if (source->kind == BTO_AST_RANGE) {
		const SKDConst* const first = bto_ast_child(source, 0)->constant;
		const SKDConst* const last = bto_ast_child(source, 1)->constant;
		if (!first || !last) {
			return false;
		}
		const SKDSint32 order = skd_type_domain_compare(skd_type_scalar_of(type),
			*skd_slice_data(first->values), *skd_slice_data(last->values));
		return order < 0 || (source->op == BTO_TOKEN_IRANGE && order == 0);
	}
	return !skd_type_is_key(type) || skd_type_key_count(type) != 0;
}

static SKDUint8 bto_sema_flow(const BTOASTNode* node, SKDBool after) {
	const SKDUint8 cut = after ? BTO_SEMA_ENDS : 0;
	const SKDUint8 poison = after ? 0 : BTO_SEMA_ENDS;
	const BTOASTNode* chosen = SKD_NULLPTR;
	const BTOASTNode* arm = node;
	SKDUint8 any = 0;
	SKDUint8 all = BTO_SEMA_ENDS;
	SKDUint8 last = 0;
	switch (node->kind) {
	case BTO_AST_CONST_IF:
		chosen = bto_ast_chosen(node);
		if (chosen && chosen->kind == BTO_AST_CONST_IF) {
			const BTOASTNode* const other = bto_ast_child(chosen, 2);
			any = bto_sema_flow(bto_ast_child(chosen, 1), after);
			all = other ? bto_sema_flow(other, after) : 0;
			return (any & all & BTO_SEMA_ENDS) | ((any | all) & BTO_SEMA_BREAKS);
		}
		return bto_sema_ok(node->resolved)
			? (chosen ? bto_sema_flow(chosen, after) : 0)
			: poison;
	case BTO_AST_CONST_FOR:
		if (!bto_sema_ok(node->resolved)) {
			return poison;
		}
		any = bto_sema_flow(bto_ast_child(node, 3), after);
		all = bto_sema_iterates(node) ? any : 0;
		return (any & BTO_SEMA_BREAKS) | (all & BTO_SEMA_ENDS);
	case BTO_AST_RETURN: case BTO_AST_KILL: return BTO_SEMA_ENDS;
	case BTO_AST_BREAK: return cut | BTO_SEMA_BREAKS;
	case BTO_AST_CONTINUE: return cut;
	case BTO_AST_POISON_STMT: case BTO_AST_EXPR_STMT: return bto_sema_lost(node) ? poison : 0;
	case BTO_AST_BLOCK:
		if (!bto_sema_ok(node->resolved)) {
			return poison;
		}
		for (SKDLength n = node->count, i = 0; i < n; i++) {
			any |= bto_sema_flow(bto_ast_child(node, i), after);
		}
		return any;
	case BTO_AST_IF:
		for (; arm && arm->kind == BTO_AST_IF; arm = bto_ast_child(arm, 3)) {
			const SKDUint8 flow = bto_sema_flow(bto_ast_child(arm, 2), after);
			any |= flow;
			all &= flow;
		}
		last = arm ? bto_sema_flow(arm, after) : 0;
		return (all & last & BTO_SEMA_ENDS) | ((any | last) & BTO_SEMA_BREAKS);
	case BTO_AST_FOR:
		// Control does not leave a loop without a condition or a break out of it.
		if (!bto_ast_endless(node)) {
			return 0;
		}
		return bto_sema_flow(bto_ast_child(node, 3), after) & BTO_SEMA_BREAKS ? 0 : BTO_SEMA_ENDS;
	default: return 0;
	}
}

// Warn about the first statement after one that ends every path.
SKD_NOINLINE static void bto_sema_check_reachable(BTOSema* sema, BTOASTNodes nodes) {
	for (SKDLength n = skd_slice_length(nodes), i = 1; i < n; i++) {
		const BTOASTNode* const stop = skd_slice_load(nodes, i - 1);
		if (!(bto_sema_flow(stop, true) & BTO_SEMA_ENDS)) {
			continue;
		}
		bto_sema_warn(sema, skd_slice_load(nodes, i)->location[0], "unreachable code");
		bto_sema_note(sema, stop->location[0], "nothing after this runs");
		return;
	}
}

static void bto_sema_statements(BTOSema* sema, BTOASTNodes nodes) {
	for skd_slice_each(BTOASTNode* const, node, nodes) {
		bto_sema_statement(sema, *node);
	}
	bto_sema_check_reachable(sema, nodes);
}

static const SKDString BTO_SEMA_HANDLE_NAMES[] = {
	SKD_STRING_INIT("an image"), SKD_STRING_INIT("a texture or a sampled texture"),
	SKD_STRING_INIT("a sampler")
};

// Check the binding of the field at 'idx' of a struct an entry point of 'stage' receives, or
// returns with 'output', and take the slots it binds in 'slots'. Clip and cull distances are added
// to 'distances'.
static void bto_sema_check_binding(BTOSema* sema, SKDTable* slots, BTOASTNodes fields,
                                   SKDLength idx, SKDIRStage stage, SKDBool output,
                                   SKDUint64* distances, const BTOASTNode** last)
{
	BTOASTNode* const field = skd_slice_load(fields, idx);
	const SKDType* const have = field->resolved;
	const BTOASTNode* const written = bto_ast_expr(field)->type;
	const BTOASTNode* const interpolate = bto_ast_attr(field, BTO_ATTR_INTERPOLATE);
	const BTOASTNode* const invariant = bto_ast_attr(field, BTO_ATTR_INVARIANT);
	const BTOASTNode* const format = bto_ast_attr(field, BTO_ATTR_FORMAT);
	const BTOASTNode* const heap = bto_ast_attr(field, BTO_ATTR_HEAP);
	const BTOASTDecl* const decl = bto_ast_decl(field);
	const SKDIRBind kind = (SKDIRBind)decl->bind;
	const BTOASTNode* const attr = kind != SKD_IR_BIND_NONE
		? bto_ast_attr(field, (BTOAttr)decl->binding)
		: SKD_NULLPTR;
	const SKDIRBuiltin builtin = kind == SKD_IR_BIND_BUILTIN
		? (SKDIRBuiltin)(decl->binding - BTO_ATTR_BUILTINS)
		: SKD_IR_BUILTIN_POSITION;
	const BTOASTNode* from = SKD_NULLPTR;
	SKDUint64 args[4] = { 0, 0, SKD_IR_INTERPOLATE_FLAT, SKD_IR_SAMPLING_CENTER };
	SKDUint32 other = 0;
	SKDScalarType scalar;
	if (decl->second != 0) {
		const BTOASTNode* const second = skd_slice_load(bto_ast_attrs(field), decl->second - 1);
		bto_sema_error(sema, second, "this field already has a binding");
		return;
	}
	const SKDIRBuiltinRow* const row = skd_ir_builtin_row(builtin);
	const SKDBool system = kind == SKD_IR_BIND_BUILTIN;
	const SKDType* const want = system ? bto_sema_find_builtin(sema, row->type) : SKD_NULLPTR;
	const SKDBool numbered = attr && bto_ast_find_arg_value(attr, 0, 0, &from, &args[0]);
	const SKDBool paired = attr && bto_ast_count_items(attr, 0) > 1;
	const SKDBool indexed = paired && bto_ast_find_arg_value(attr, 0, 1, &from, &args[1]);
	const SKDBool component = skd_type_component(have, &scalar);
	const SKDBool valued = kind == SKD_IR_BIND_ATTRIBUTE || kind == SKD_IR_BIND_LOCATION
	                    || kind == SKD_IR_BIND_COLOR;
	if (!attr) {
		bto_sema_error(sema, field, "field '{}' of a struct with bindings needs a binding, such as "
			"'[[location(n)]]'", bto_ast_ref(field)->name);
		return;
	} else if (!skd_ir_bind_allowed(kind, builtin, stage, output)) {
		const SKDString what = output ? SKD_STRING("output") : SKD_STRING("input");
		bto_sema_error(sema, attr, "'{}' cannot be an {} of a '.{}' entry point",
			bto_ast_ref(attr)->name, what, skd_ir_stage_name(stage));
		return;
	} else if (valued && (!component || scalar.kind == SKD_SCALAR_KIND_BOOL)) {
		bto_sema_error(sema, written, "this binding cannot be of type '{}'", have);
		return;
	} else if (skd_ir_bind_is_handle(kind) && !skd_ir_bind_takes(kind, have)) {
		const SKDString what = BTO_SEMA_HANDLE_NAMES[kind - SKD_IR_BIND_IMAGE];
		bto_sema_error(sema, written, "'{}' binds {}, not '{}'", bto_ast_ref(attr)->name, what, have);
		return;
	} else if (system && row->length == 0 && want != have) {
		bto_sema_report_mismatch(sema, written, want, have);
		return;
	} else if (system && row->length != 0 && !skd_ir_builtin_fits(builtin, have)) {
		bto_sema_error(sema, written, "expected '[array; 1..={}]{}' but found '{}'", row->length, want,
			have);
		return;
	} else if (!bto_sema_ok(have) || (!system && (!numbered || (paired && !indexed)))) {
		return;
	} else if (!system && args[0] != 0 && args[1] != 0) {
		bto_sema_error(sema, from, "dual source blending only applies to color 0");
		return;
	}
	if (invariant && (!output || stage != SKD_IR_STAGE_VERTEX)) {
		bto_sema_error(sema, invariant,
			"'invariant' is only allowed on outputs of a '.Vertex' entry point");
	}
	if (format && kind != SKD_IR_BIND_IMAGE) {
		bto_sema_error(sema, format, "'format' is only allowed on an 'image' binding");
	} else if (format) {
		SKDUint64 ch = 0;
		SKDUint64 enc = 0;
		const SKDBool has_enc = bto_ast_count_items(format, 0) > 1;
		if (bto_ast_find_arg_value(format, 0, 0, &from, &ch)) {
			const SKDBool needs_enc = ch >= BTO_CHANNELS_R && ch <= BTO_CHANNELS_RGBA;
			if (needs_enc && !has_enc) {
				bto_sema_error(sema, format, "'.{}' requires a component format", BTO_AST_CHANNELS[ch]);
			} else if (!needs_enc && has_enc) {
				bto_ast_find_arg_value(format, 0, 1, &from, &enc);
				bto_sema_error(sema, from, "'.{}' does not take a component format", BTO_AST_CHANNELS[ch]);
			} else if ((!needs_enc || bto_ast_find_arg_value(format, 0, 1, &from, &enc))
			        && bto_ast_image_format((BTOChannels)ch, (BTOEncoding)enc,
			               skd_type_texel(have).kind) == SKD_IR_FORMAT_COUNT)
			{
				bto_sema_error(sema, format, "this format does not fit '{}'", have);
			}
		}
	}
	const SKDBool position = system && builtin == SKD_IR_BUILTIN_POSITION;
	if (interpolate && kind != SKD_IR_BIND_LOCATION && !position) {
		bto_sema_error(sema, interpolate, "only a location or position is interpolated");
	} else if (interpolate && bto_ast_find_arg_value(interpolate, 0, 0, &from, &args[2])
	        && args[2] != SKD_IR_INTERPOLATE_FLAT && component && (SKD_KINDS_INT >> scalar.kind & 1u))
	{
		bto_sema_error(sema, interpolate, "an integer can only be interpolated '.Flat'");
	} else if (interpolate && bto_ast_find_arg_value(interpolate, 0, 1, &from, &args[3])
	        && !skd_ir_is_sampled((SKDIRInterpolate)args[2]))
	{
		bto_sema_error(sema, from, "'.{}' cannot be used with '.{}'", SKD_IR_INTERPOLATES[args[2]],
			SKD_IR_SAMPLINGS[args[3]]);
	}
	if (!heap && have->kind == SKD_TYPE_KIND_STRUCT && skd_type_is_runtime_sized(have)) {
		bto_sema_error(sema, written, "'{}' ends in an unsized array and can only be bound as a heap",
			have);
	} else if (heap && kind != SKD_IR_BIND_CONSTANT) {
		bto_sema_error(sema, heap, "only constant buffers can be heaps");
	} else if (heap && skd_type_has_sampled(have)) {
		bto_sema_error(sema, written, "sampled textures cannot be stored in a heap");
	} else if (heap && !skd_type_heap(have) && bto_sema_intact(have)) {
		bto_sema_error(sema, written, "a heap struct can only contain resources or samplers");
	}
	const SKDUint32 number = system ? (SKDUint32)builtin : (SKDUint32)(args[0] + args[1]);
	if (!skd_ir_bind_occupy(sema->ctx, slots, kind, number, have, idx, &other)) {
		const SKDString name = bto_ast_ref(skd_slice_load(fields, other))->name;
		bto_sema_error(sema, attr, "this binding overlaps the binding of '{}'", name);
	}
	if (kind == SKD_IR_BIND_IMMEDIATE && args[0] % skd_type_align(have) != 0) {
		bto_sema_error(sema, from, "immediate offset {} is not a multiple of {}, the alignment of '{}'",
			args[0], (SKDUint64)skd_type_align(have), have);
	} else if (kind == SKD_IR_BIND_IMMEDIATE) {
		const BTOSemaImmediate immediate = { { args[0], have }, field };
		skd_vec_push(sema->ctx, sema->immediates, immediate);
	}
	if (system && row->length != 0) {
		*distances += skd_type_length(have);
		*last = attr;
	}
}

static void bto_sema_check_bindings(BTOSema* sema, const BTOASTNode* type, SKDIRStage stage,
                                    SKDBool output)
{
	const BTOASTNode* const structure = bto_ast_struct_of(type);
	if (!structure
	 || (!skd_type_is_bound(structure->resolved)
	  && (output || skd_slice_length(bto_ast_fields(structure)))))
	{
		const SKDString message = output
			? SKD_STRING("an entry point returns a struct with bindings")
			: SKD_STRING("an entry point's parameter must be a struct with bindings");
		bto_sema_error(sema, type, "{}", message);
		return;
	}
	SKD_STATIC_ASSERT(SKD_IR_STAGE_COUNT * 2 <= 8, SKD_IR_STAGE_COUNT);
	const SKDUint8 checked = (SKDUint8)(1u << (stage * 2 + output));
	SKDUint32 found = 0;
	if (!skd_map_find(skd_pointer, &sema->interfaces, structure, &found)) {
		skd_map_insert(sema->ctx, skd_pointer, &sema->interfaces, structure, checked);
	} else if ((sema->interfaces.values[found] & checked) != 0) {
		return;
	} else {
		sema->interfaces.values[found] |= checked;
	}
	SKDTable slots = skd_acquire_scratch_table(sema->ctx);
	const BTOASTNodes fields = bto_ast_fields(structure);
	const BTOASTNode* last = SKD_NULLPTR;
	SKDUint64 distances = 0;
	SKDUint64 params = 0;
	for skd_slice_enumerate(i, fields) {
		bto_sema_check_binding(sema, &slots, fields, i, stage, output, &distances, &last);
		const SKDIRBind kind = bto_ast_bind(skd_slice_load(fields, i));
		params += skd_ir_bind_row(kind)->set == SKD_IR_SET_NONE;
	}
	if (distances > SKD_IR_DISTANCE_LIMIT) {
		bto_sema_error(sema, last, "expected at most {} clip and cull distances but found {}",
			(SKDUint64)SKD_IR_DISTANCE_LIMIT, distances);
	}
	if (!output && params > SKD_IR_PARAMS) {
		bto_sema_error(sema, type, "entry points can have at most {} inputs, not {}",
			(SKDUint64)SKD_IR_PARAMS, params);
	}
	skd_release_scratch_table(sema->ctx, &slots);
}

static const SKDType* bto_sema_check_attribute(BTOSema* sema, const BTOASTNode* attr,
                                               SKDUint8 subject, SKDIRStage stage, SKDUint64* seen)
{
	const SKDString name = bto_ast_text(attr);
	const SKDBool spreads = bto_sema_has_kind(bto_ast_children(attr), BTO_AST_SPREAD);
	BTOSemaAttr definition;
	const SKDUint32 id = bto_ast_ref(attr)->index;
	if (attr->kind == BTO_AST_POISON_DECL) {
		return &SKD_TYPE_POISON;
	} else if (!bto_sema_find_attr(attr, &definition)) {
		return bto_sema_error(sema, attr, "unknown attribute '{}'", name);
	}
	const SKDBool duplicate = (*seen >> id & 1u) != 0;
	*seen |= (SKDUint64)1 << id;
	if (duplicate) {
		return bto_sema_error(sema, attr, "duplicate attribute '{}'", name);
	} else if (!(definition.subjects & subject)) {
		return bto_sema_error(sema, attr, "'{}' does not go here", name);
	} else if (definition.stage != SKD_IR_STAGE_NONE && stage != definition.stage
	        && stage != SKD_IR_STAGE_COUNT)
	{
		const SKDString stage_name = skd_ir_stage_name(definition.stage);
		return bto_sema_error(sema, attr, "'{}' is only allowed on a '.{}' entry point", name,
			stage_name);
	} else if (!spreads || definition.maximum == 0) {
		return bto_sema_check_arity(sema, attr, &definition, attr->count);
	}
	return &SKD_TYPE_VOID;
}

static const SKDType* bto_sema_check_attributes(BTOSema* sema, const BTOASTNode* node, SKDBool top)
{
	const SKDIRStage stage = (SKDIRStage)bto_ast_stage(node);
	const SKDUint8 nested = BTO_AST_ON_FIELD | BTO_AST_ON_BLOCK;
	const SKDUint8 subject = bto_sema_subject(node) & (top ? 0xffu : nested);
	const SKDType* result = &SKD_TYPE_VOID;
	SKDUint64 seen = 0;
	const BTOASTNodes attrs = bto_ast_attrs(node);
	for skd_slice_each(BTOASTNode* const, elem, attrs) {
		bto_sema_annotate(sema, *elem, bto_sema_check_attribute(sema, *elem, subject, stage, &seen));
		result = bto_sema_join(result, (*elem)->resolved);
	}
	for (SKDLength n = node->count, i = 0; i < n; i++) {
		const BTOASTNode* const child = bto_ast_child(node, i);
		if (child && (!top || child->kind != BTO_AST_BLOCK)) {
			result = bto_sema_join(bto_sema_check_attributes(sema, child, false), result);
		}
	}
	return result;
}

SKD_NOINLINE static void bto_sema_check_entry(BTOSema* sema, BTOASTNode* fn) {
	const SKDType* const result = skd_type_result(fn->resolved);
	const SKDIRStage stage = (SKDIRStage)bto_ast_stage(fn);
	const SKDBool entry = bto_sema_is_entry(stage);
	BTOASTNode* const written = bto_ast_expr(fn)->type;
	const BTOASTNode* const staged = bto_ast_attr(fn, BTO_ATTR_STAGE);
	const BTOASTNode* from = SKD_NULLPTR;
	SKDUint64 value = 0;
	for (SKDLength n = stage == SKD_IR_STAGE_NONE ? bto_ast_param_count(fn) : 0, i = 0; i < n; i++) {
		BTOASTNode* const param = bto_ast_child(fn, i);
		if (!skd_type_is_const_param(param->resolved)) {
			const BTOASTNode* const written = bto_ast_expr(param)->type;
			bto_sema_annotate(sema, param, bto_sema_place(sema, written, param->resolved, true, false));
		}
	}
	if (stage == SKD_IR_STAGE_COUNT && bto_ast_find_arg_value(staged, 0, 0, &from, &value)) {
		bto_sema_error(sema, staged, "'stage' must be '.Vertex', '.Fragment' or '.Compute'");
	} else if (stage == SKD_IR_STAGE_NONE && written) {
		bto_sema_place(sema, written, result, false, false);
	} else if (entry && bto_ast_param_count(fn) > 1) {
		bto_sema_error(sema, bto_ast_child(fn, 1),
			"an entry point has at most one parameter, a struct with bindings");
	} else if (entry && !bto_ast_body(fn)) {
		bto_sema_error(sema, fn, "an entry point needs a body");
	} else if (entry) {
		for (SKDLength n = bto_ast_param_count(fn), i = 0; i < n; i++) {
			bto_sema_check_bindings(sema, bto_ast_expr(bto_ast_child(fn, i))->type, stage, false);
		}
		if (result != &SKD_TYPE_VOID && stage == SKD_IR_STAGE_COMPUTE) {
			bto_sema_error(sema, written, "a compute entry point returns nothing");
		} else if (result != &SKD_TYPE_VOID) {
			bto_sema_check_bindings(sema, written, stage, true);
		}
	}
}

static const SKDType* bto_sema_declare_generics(BTOSema* sema, const BTOASTNode* generics) {
	const SKDType* result = &SKD_TYPE_VOID;
	for (SKDLength n = generics ? generics->count : 0, i = 0; i < n; i++) {
		BTOASTNode* const param = bto_ast_child(generics, i);
		result = bto_sema_join(bto_sema_declare(sema, BTO_SEMA_TYPE, param, param->resolved), result);
	}
	return result;
}

static const SKDType* bto_sema_param(BTOSema* sema, BTOASTNode* param, SKDUint32 index,
                                     const SKDType** type)
{
	const BTOASTNode* const bounded = bto_ast_expr(param)->type;
	if (bounded && bounded->kind == BTO_AST_POISON_TYPE) {
		return *type = &SKD_TYPE_POISON;
	}
	const SKDString name = bto_ast_ref(param)->name;
	const SKDBool type_name = bounded && bounded->kind == BTO_AST_TYPE_NAME;
	const SKDString text = type_name ? bto_ast_ref(bounded)->name : SKD_STRING("");
	SKDBound bound = SKD_BOUND_ANY;
	const SKDType* result = &SKD_TYPE_VOID;
	if (!bounded) {
		result = bto_sema_error(sema, param, "'{}' needs a bound", name);
		bto_sema_help(sema, param->location[0], "write '{}: Any' to admit any type", name);
	} else if (!skd_type_bound_find(text, &bound)) {
		BTOSemaTypo typo = bto_sema_typo_make(text);
		for (SKDLength i = 0; i < SKD_BOUND_COUNT
		     && bto_sema_typo_add(sema, &typo, skd_type_bound_name((SKDBound)i)); i++)
		{
		}
		result = bto_sema_error_typo(sema, bounded->location[0], typo, "unknown bound '{}'", text);
		bound = SKD_BOUND_ANY;
	}
	*type = bto_sema_intern_param(sema, name, index, bound, SKD_NULLPTR,
		skd_agg(SKDRanges){ SKD_NULLPTR, 0 });
	return result;
}

static void bto_sema_declare_bound(BTOSema* sema, const BTOASTNode* fn) {
	SKDVec(BTOASTNode*) nodes = skd_acquire_scratch_vec(sema->ctx, BTOASTNode*, 8);
	for (SKDLength n = bto_ast_param_count(fn), i = 0; i < n; i++) {
		bto_sema_bindings(sema->ctx, bto_ast_expr(bto_ast_child(fn, i))->type, &nodes);
	}
	for skd_vec_each(BTOASTNode* const, binding, nodes) {
		bto_sema_declare_value(sema, *binding);
	}
	skd_release_scratch_vec(sema->ctx, nodes);
}

SKD_NOINLINE static const SKDType* bto_sema_const_param(BTOSema* sema, BTOASTNode* param,
                                                        SKDUint32 index, const SKDType** type)
{
	const SKDBool bound = param->kind == BTO_AST_GENERIC;
	BTOASTNode* const spelled = bound ? param : bto_ast_expr(param)->type;
	const SKDType* param_type = bound ? &SKD_TYPE_U32 : bto_sema_type(sema, spelled);
	const SKDUint32 kinds = 1u << SKD_TYPE_KIND_SCALAR | 1u << SKD_TYPE_KIND_VECTOR
	                      | 1u << SKD_TYPE_KIND_MATRIX | 1u << SKD_TYPE_KIND_ARRAY
	                      | 1u << SKD_TYPE_KIND_STRUCT | 1u << SKD_TYPE_KIND_ENUM
	                      | 1u << SKD_TYPE_KIND_DOMAIN;
	if (!bto_sema_intact(param_type)) {
		return *type = bto_sema_annotate(sema, param, &SKD_TYPE_POISON);
	} else if ((kinds >> param_type->kind & 1u) == 0 || skd_type_is_generic(param_type)
	        || !skd_const_bounded(param_type) || skd_type_is_unsized(param_type))
	{
		const SKDType* const error =
			bto_sema_error(sema, spelled, "a 'const' parameter can't hold a '{}'", param_type);
		return *type = bto_sema_annotate(sema, param, error);
	}
	*type = bto_sema_annotate(sema, param, bto_sema_intern_param(sema, bto_ast_ref(param)->name,
		index, SKD_BOUND_ANY, param_type, skd_agg(SKDRanges){ SKD_NULLPTR, 0 }));
	return &SKD_TYPE_VOID;
}

// Restrict each count parameter to the values the 'requires' clause allows.
SKD_NOINLINE static const SKDType* bto_sema_restrict_generics(BTOSema* sema,
                                                              const BTOASTNode* clause,
                                                              const SKDType** generics,
                                                              BTOASTNode** nodes, SKDLength count)
{
	const SKDType* result = &SKD_TYPE_VOID;
	for (SKDLength i = 0; i < count; i++) {
		if (!skd_type_is_count_param(generics[i])) {
			continue;
		}
		const SKDTypeParam* const param = skd_type_as_param(generics[i]);
		const BTOAffineSet* const set = &sema->affine.unknowns[i].set;
		const SKDLength ranges = skd_array_length(set->spans);
		const SKDBool full = ranges == 1 && skd_array_load(set->spans, 0).low == 0
		                  && skd_array_load(set->spans, 0).high == BTO_SEMA_TOP;
		SKDRange spans[SKD_TYPE_SPANS];
		const SKDRanges values = { spans, full ? 0 : ranges };
		for (SKDLength j = 0; j < ranges; j++) {
			spans[j].low = (SKDUint64)skd_array_load(set->spans, j).low;
			spans[j].high = (SKDUint64)skd_array_load(set->spans, j).high;
		}
		if (ranges == 0) {
			result = bto_sema_report_unsatisfied(sema, clause, param->name);
		} else if (set->inexact) {
			result = bto_sema_error(sema, clause, "this clause splits '{}' into more than {} ranges",
				param->name, (SKDUint64)SKD_TYPE_SPANS);
		} else {
			generics[i] = bto_sema_intern_param(sema, param->name, (SKDUint32)i,
				(SKDBound)param->bound, param->type, values);
			bto_sema_annotate(sema, nodes[i], generics[i]);
		}
	}
	return result;
}

static const SKDType* bto_sema_requires(BTOSema* sema, const BTOASTNode* fn,
                                        const SKDType** generics, BTOASTNode** nodes,
                                        SKDLength count)
{
	const BTOASTNode* const clause = bto_ast_requires(fn);
	const BTOASTNode* const list = bto_ast_generics(fn);
	const SKDLength listed = list ? list->count : 0;
	const SKDLength scopes = skd_vec_length(sema->scopes);
	if (!clause) {
		return &SKD_TYPE_VOID;
	}
	bto_sema_unknowns(sema, nodes, count);
	bto_sema_push_scope(sema);
	for (SKDLength i = listed; i < count; i++) {
		bto_sema_declare_value(sema, nodes[i]);
	}
	const SKDType* const result = bto_sema_assume(sema, bto_ast_child(clause, 0), false, true);
	bto_sema_pop_scopes(sema, scopes);
	return bto_sema_then(result, bto_sema_restrict_generics(sema, clause, generics, nodes, count));
}

static const SKDType* bto_sema_generic_params(BTOSema* sema, const BTOASTNode* node,
                                              const SKDType* result, SKDArena* scratch,
                                              SKDArgs* generics)
{
	const BTOASTNode* const list = bto_ast_generics(node);
	const SKDLength listed = list ? list->count : 0;
	SKDVec(BTOASTNode*) nodes = skd_acquire_scratch_vec(sema->ctx, BTOASTNode*, 8);
	bto_sema_generic_nodes(sema->ctx, node, &nodes);
	const SKDLength count = skd_vec_length(nodes);
	const SKDType** const types = BTO_SEMA_TEMP(sema, scratch, const SKDType*, count + 1);
	SKDArg* const args = BTO_SEMA_TEMP(sema, scratch, SKDArg, count + 1);
	sema->body.owner = node;
	if (count != 0) {
		bto_sema_push_scope(sema);
	}
	for (SKDLength i = 0; i < listed; i++) {
		BTOASTNode* const param = nodes[i];
		const SKDType* const checked = bto_sema_param(sema, param, (SKDUint32)i, &types[i]);
		result = bto_sema_join(checked, result);
		bto_sema_annotate(sema, param, types[i]);
	}
	result = bto_sema_join(bto_sema_declare_generics(sema, list), result);
	for (SKDLength i = listed; i < count; i++) {
		result = bto_sema_join(bto_sema_const_param(sema, nodes[i], (SKDUint32)i, &types[i]), result);
	}
	result = bto_sema_then(result, bto_sema_requires(sema, node, types, nodes, count));
	for (SKDLength i = 0; i < count; i++) {
		args[i] = skd_arg_of(types[i]);
	}
	*generics = skd_agg(SKDArgs){ args, count };
	skd_release_scratch_vec(sema->ctx, nodes);
	return result;
}

// Check the contexts of a 'with' clause into 'types' and count those that passed. An entry point of
// 'stage' can only receive the contexts of that stage and a 'const fn' cannot receive any.
SKD_NOINLINE static SKDLength bto_sema_contexts(BTOSema* sema, BTOASTNode* with, SKDIRStage stage,
                                                SKDBool constant, const SKDType** types)
{
	SKDSet(const SKDType*) listed;
	SKDLength count = 0;
	SKDUint32 found = 0;
	skd_acquire_scratch_set(sema->ctx, &listed, 4);
	for (SKDLength n = with ? with->count : 0, i = 0; i < n; i++) {
		BTOASTNode* const param = bto_ast_child(with, i);
		BTOASTNode* const name = bto_ast_type(param);
		const SKDType* const type = bto_sema_type(sema, name);
		const SKDType* const context = bto_sema_place(sema, name, type, false, true);
		if (!bto_sema_ok(context)) {
			bto_sema_annotate(sema, param, context);
		} else if (skd_set_find(skd_pointer, &listed, context, &found)) {
			bto_sema_error(sema, name, "'{}' is already in this 'with' clause", context);
		} else if (bto_sema_is_entry(stage) && skd_type_has_data(context)) {
			bto_sema_error_help(sema, name, "give it with a 'with' statement in the body",
				"an entry point can't receive the context '{}'", context);
		} else if (bto_sema_is_entry(stage) && !bto_sema_has_stage_inputs(stage, context)) {
			const SKDString entry = skd_ir_stage_name(stage);
			bto_sema_error(sema, name, "'.{}' entry points have no '{}'", entry, context);
		} else {
			bto_sema_annotate(sema, param, context);
			types[count++] = context;
			skd_set_insert(sema->ctx, skd_pointer, &listed, context);
		}
	}
	skd_release_scratch_set(sema->ctx, &listed);
	if (with && constant) {
		bto_sema_error(sema, with, "a 'const fn' can't have a 'with' clause");
		return 0;
	}
	return count;
}

// Admit the calls left pending from 'pending' on, then check the 'requires' clause of 'fn'.
SKD_NOINLINE static const SKDType* bto_sema_admit_pending(BTOSema* sema, BTOASTNode* fn,
                                                          const SKDType* type,
                                                          const SKDType* result, SKDLength pending)
{
	const SKDLength n_pending = bto_sema_ok(type) ? skd_vec_length(sema->pending) : pending;
	for (SKDLength i = pending; i < n_pending; i++) {
		const BTOSemaPending later = sema->pending[i];
		const SKDArgs none = { SKD_NULLPTR, 0 };
		const BTOSemaCall c = bto_sema_call_make(later.node, none, later.name);
		const SKDType* const admitted =
			bto_sema_admit(sema, &c, later.fn, true, &sema->pended[later.first], later.count);
		result = bto_sema_join(admitted, result);
	}
	return bto_sema_then(result, bto_sema_satisfied(sema, fn, type));
}

SKD_NOINLINE static const SKDType* bto_sema_function_type(BTOSema* sema, BTOASTNode* fn) {
	SKDContext* const ctx = sema->ctx;
	const SKDLength count = bto_ast_param_count(fn);
	const BTOASTNode* const with = bto_ast_with(fn);
	const SKDLength listed = with ? with->count : 0;
	const BTOASTNode* const owner = sema->body.owner;
	const SKDLength scopes = skd_vec_length(sema->scopes);
	SKDArena* const scratch = skd_acquire_scratch(ctx);
	const SKDType** const types = BTO_SEMA_TEMP(sema, scratch, const SKDType*, count + 1 + listed);
	const SKDType* result = &SKD_TYPE_VOID;
	const SKDBool signing = bto_sema_has(sema, BTO_SEMA_SIGNATURE);
	const SKDLength pending = skd_vec_length(sema->pending);
	const SKDLength pended = skd_vec_length(sema->pended);
	const SKDType* type = SKD_NULLPTR;
	SKDSigSpec spec = {
		SKD_NULLPTR, skd_agg(SKDTypes){ types + 1, count }, skd_agg(SKDArgs){ SKD_NULLPTR, 0 }, 0, 0,
		0, bto_ast_attr(fn, BTO_ATTR_CONST) != SKD_NULLPTR
	};
	bto_sema_mark(sema, BTO_SEMA_SIGNATURE, true);
	result = bto_sema_generic_params(sema, fn, result, scratch, &spec.generics);
	result = bto_sema_then(result, bto_sema_signature(sema, fn, count, types, &spec, true));
	const SKDIRStage stage = (SKDIRStage)bto_ast_stage(fn);
	const SKDLength contexts =
		bto_sema_contexts(sema, bto_ast_with(fn), stage, spec.constant, types + count + 1);
	spec.params = skd_agg(SKDTypes){ types + 1, count + contexts };
	spec.contexts = (SKDUint8)contexts;
	bto_sema_mark(sema, BTO_SEMA_SIGNATURE, false);
	type = bto_sema_limit(sema, fn,
		bto_sema_ok(result) ? bto_sema_intern_signature(sema, &spec) : result);
	bto_sema_annotate(sema, fn, type);
	type = bto_sema_admit_pending(sema, fn, type, result, pending);
	skd_vec_resize(ctx, sema->pending, pending);
	skd_vec_resize(ctx, sema->pended, pended);
	bto_sema_mark(sema, BTO_SEMA_SIGNATURE, signing);
	sema->body.owner = owner;
	bto_sema_pop_scopes(sema, scopes);
	bto_sema_release(sema, scratch);
	return type;
}

static SKDUint64 bto_sema_signature_table_hash(BTOSemaSignature key) {
	return skd_hash_pointer(skd_hash_string(SKD_HASH_SEED, key.name), key.type);
}

static SKDBool bto_sema_signature_table_compare(const void* keys, SKDUint32 index, const void* key)
{
	const BTOSemaSignature* const have = &((const BTOSemaSignature*)keys)[index];
	const BTOSemaSignature* const want = (const BTOSemaSignature*)key;
	return have->type == want->type && skd_string_equal(have->name, want->name);
}

static const BTOASTNode* bto_sema_handle_passed(const BTOASTNode* fn) {
	const SKDType* const sig = skd_type_sig(fn->resolved);
	const SKDTypes params = skd_type_params(sig);
	for (SKDLength n = bto_ast_param_count(fn), i = 0; i < n; i++) {
		if (skd_type_has_handles(skd_slice_load(params, i))) {
			return bto_ast_child(fn, i);
		}
	}
	return skd_type_has_handles(skd_type_result(sig)) ? bto_ast_expr(fn)->type : SKD_NULLPTR;
}

SKD_NOINLINE static const SKDType* bto_sema_check_opcode(BTOSema* sema, const BTOASTNode* attr,
                                                         const SKDType* signature, SKDUint32 opcode)
{
	const SKDIROpcodeRow* const row = &SKD_IR_OPCODES[opcode];
	const SKDUint64 n_results = skd_slice_length(skd_type_results(signature));
	const SKDUint64 number = opcode;
	const SKDUint64 least = row->least;
	const SKDUint64 most = row->most;
	SKDArena* const scratch = skd_acquire_scratch(sema->ctx);
	SKDIRArgOperand* const operands = BTO_SEMA_TEMP(sema, scratch, SKDIRArgOperand, SKD_IR_LIMIT);
	const SKDUint64 n_operands = skd_ir_arg_operands(signature, opcode, operands);
	const SKDString noun = least == 1 ? SKD_STRING("operand") : SKD_STRING("operands");
	bto_sema_release(sema, scratch);
	if (!skd_ir_is_declarable(opcode)) {
		return bto_sema_error(sema, attr, "opcode {} cannot be declared", number);
	} else if (least == most && n_operands != least) {
		return bto_sema_error(sema, attr, "opcode {} requires {} {}, not {}", number, least, noun,
			n_operands);
	} else if (n_operands < least || n_operands > most) {
		return bto_sema_error(sema, attr, "opcode {} requires {} to {} operands, not {}", number,
			least, most, n_operands);
	} else if (n_results != row->results) {
		const SKDString values = row->results == 1 ? SKD_STRING("value") : SKD_STRING("values");
		return bto_sema_error(sema, attr, "opcode {} returns {} {}, not {}", number,
			(SKDUint64)row->results, values, n_results);
	}
	return &SKD_TYPE_VOID;
}

static const BTOASTNode* bto_sema_generic_part(const BTOASTNode* fn) {
	const BTOASTNode* const generics = bto_ast_generics(fn);
	for (SKDLength n = generics ? 0 : bto_ast_param_count(fn), i = 0; i < n; i++) {
		const BTOASTNode* const param = bto_ast_child(fn, i);
		if (bto_ast_is_const_param(param) || skd_type_is_generic(param->resolved)) {
			return param;
		}
	}
	return generics ? generics : fn;
}

// Check a function once the type is known: attributes, opcode or intrinsic, entry point, and
// duplicates.
SKD_NOINLINE static void bto_sema_check_function_attributes(BTOSema* sema, SKDLength idx) {
	BTOSemaSymbol* const symbol = &sema->scopes[0].symbols[idx];
	BTOASTNode* const fn = symbol->node;
	symbol->state = BTO_SEMA_RESOLVED;
	bto_ast_ref(fn)->index = BTO_AST_TAG(SKD_IR_SCOPE_THREAD, SKD_IR_STAGE_ALL);
	const BTOASTNode* const staging = bto_ast_attr(fn, BTO_ATTR_STAGE);
	if (staging && skd_slice_length(skd_type_generics(fn->resolved)) != 0) {
		bto_sema_error(sema, bto_sema_generic_part(fn), "an entry point cannot be generic");
	} else if (staging && bto_ast_method(fn)) {
		bto_sema_error(sema, bto_ast_child(fn, 0), "an entry point cannot be a method");
	}
	bto_sema_check_attr_args(sema, fn);
	const BTOASTNode* const attr = bto_ast_attr(fn, BTO_ATTR_INLINE);
	if (attr && !bto_ast_body(fn)) {
		bto_sema_error(sema, attr, "'inline' needs a function with a body");
	}
	const BTOASTNode* const opcode = bto_ast_attr(fn, BTO_ATTR_OPCODE);
	const BTOASTNode* const intrinsic = bto_ast_attr(fn, BTO_ATTR_INTRINSIC);
	const BTOASTNode* const constant = bto_ast_attr(fn, BTO_ATTR_CONST);
	const BTOASTNode* const found = opcode ? opcode : intrinsic;
	const BTOASTNode* const handled = constant && bto_ast_body(fn) && bto_sema_ok(fn->resolved)
		? bto_sema_handle_passed(fn)
		: SKD_NULLPTR;
	if (handled) {
		bto_sema_error(sema, handled, "a 'const fn' can't take or return a handle");
	} else if (intrinsic && !constant) {
		bto_sema_error(sema, intrinsic, "only a 'const fn' can be an intrinsic");
	} else if (opcode && constant) {
		bto_sema_error(sema, opcode, "a 'const fn' can't have an opcode");
	} else if (!found && !bto_ast_body(fn) && constant) {
		bto_sema_error(sema, fn, "'const fn' '{}' has no body and no intrinsic", bto_ast_ref(fn)->name);
	} else if (!found && !bto_ast_body(fn)) {
		bto_sema_error(sema, fn, "function '{}' has no body and no opcode", bto_ast_ref(fn)->name);
	} else if (found && bto_ast_body(fn)) {
		bto_sema_error(sema, found, "a function with an opcode cannot have a body");
	} else if (found && !bto_ast_child(found, 0)->constant) {
		symbol->type = bto_sema_annotate(sema, fn, &SKD_TYPE_POISON);
	} else if (intrinsic && bto_sema_ok(fn->resolved)
	        && (skd_slice_length(bto_sema_params(fn->resolved)) != 0
	         || skd_type_result(fn->resolved) != &SKD_TYPE_U32
	         || skd_slice_length(skd_type_generics(fn->resolved)) != 1
	         || skd_type_as_param(skd_slice_data(skd_type_generics(fn->resolved))->type)->bound
	            != SKD_BOUND_ANY))
	{
		const SKDUint64 which = *skd_slice_data(bto_ast_child(intrinsic, 0)->constant->values);
		const SKDString name = skd_ir_intrinsic_name((SKDIRIntrinsic)which);
		bto_sema_error(sema, fn, "the intrinsic '{}' is a 'const fn[T: Any]() -> u32'", name);
	} else if (found) {
		fn->constant = bto_ast_child(found, 0)->constant;
	}
	const SKDUint64 number = fn->constant ? skd_slice_load(fn->constant->values, 0) : 0;
	if (opcode && fn->constant && bto_sema_ok(fn->resolved)
	 && !bto_sema_ok(bto_sema_check_opcode(sema, opcode, fn->resolved, (SKDUint32)number)))
	{
		symbol->type = bto_sema_annotate(sema, fn, &SKD_TYPE_POISON);
	}
	if (opcode) {
		const SKDIRScope scope = SKD_IR_OPCODES[(SKDUint32)number].scope;
		const SKDUint32 stages = BTO_AST_STAGES(fn) & SKD_IR_OPCODES[(SKDUint32)number].stages;
		bto_ast_ref(fn)->index = BTO_AST_TAG(scope, stages);
	}
	if (bto_sema_ok(fn->resolved)) {
		bto_sema_check_entry(sema, fn);
		// Functions with the same name and the same interned type object are duplicates.
		const BTOSemaSignature signature = { symbol->name, symbol->type };
		SKDUint32 existing = 0;
		if (skd_set_find(bto_sema_signature, &sema->signatures, signature, &existing)) {
			bto_sema_report(sema, fn->location[0],
				"function '{}' is already defined with the same parameters and results", symbol->name);
			symbol->type = bto_sema_failure(sema);
		} else {
			skd_set_insert(sema->ctx, bto_sema_signature, &sema->signatures, signature);
		}
	}
}

static void bto_sema_check_signature(BTOSema* sema, SKDLength idx) {
	BTOSemaSymbol* const symbol = &sema->scopes[0].symbols[idx];
	BTOASTNode* const fn = symbol->node;
	symbol->type = bto_sema_annotate(sema, fn, bto_sema_function_type(sema, fn));
	bto_sema_check_function_attributes(sema, idx);
}

static void bto_sema_check_body(BTOSema* sema, BTOASTNode* fn) {
	const SKDLength scopes = skd_vec_length(sema->scopes);
	BTOASTNode* const body = bto_ast_body(fn);
	SKDUint32 found = 0;
	if (fn->kind != BTO_AST_FN || !body || !bto_sema_ok(fn->resolved)
	 || skd_map_find(skd_pointer, &sema->bodies, fn, &found) || !bto_sema_nest(sema, fn))
	{
		return;
	}
	skd_map_insert(sema->ctx, skd_pointer, &sema->bodies, fn, (SKDUint8)BTO_SEMA_RESOLVING);
	const SKDLength n_vars = sema->n_vars;
	const SKDLength n_links = skd_vec_length(sema->links);
	sema->body.result = skd_type_result(fn->resolved);
	sema->body.function = fn;
	sema->body.owner = fn;
	bto_sema_mark(sema, BTO_SEMA_BODIED, true);
	bto_sema_unknowns_of(sema, fn->resolved);
	sema->body.scope = SKD_IR_SCOPE_WORKGROUP;
	sema->body.fast = bto_ast_math(fn, 0);
	bto_sema_mark(sema, BTO_SEMA_DIVERGENT_EXIT, false);
	bto_sema_mark(sema, BTO_SEMA_DIVERGENT_BREAK, false);
	const SKDLength count = bto_ast_param_count(fn);
	BTOASTNode* const with = bto_ast_with(fn);
	bto_sema_check_attributes(sema, body, false);
	bto_sema_push_scope(sema);
	bto_sema_declare_generics(sema, bto_ast_generics(fn));
	bto_sema_declare_bound(sema, fn);
	bto_sema_declare_values(sema, fn, count);
	if (with) {
		bto_sema_declare_values(sema, with, with->count);
	}
	for (SKDLength n = with ? with->count : 0, i = 0; i < n; i++) {
		BTOASTNode* const param = bto_ast_child(with, i);
		if (bto_sema_ok(param->resolved)) {
			bto_sema_declare_context(sema, param, param->resolved);
		}
	}
	bto_sema_annotate(sema, body, &SKD_TYPE_VOID);
	bto_sema_statements(sema, bto_ast_children(body));
	if (bto_sema_result_count(sema->body.result) != 0
	 && !(bto_sema_flow(body, false) & BTO_SEMA_ENDS))
	{
		const SKDLocation at = body->location[1] - 1;
		const SKDString name = bto_ast_ref(fn)->name;
		bto_sema_report(sema, at, "function '{}' ends without returning a value", name);
		bto_sema_annotate(sema, body, &SKD_TYPE_POISON);
	}
	bto_sema_mark(sema, BTO_SEMA_BODIED, false);
	bto_sema_pop_scopes(sema, scopes);
	bto_sema_default_since(sema, n_vars, n_links);
	skd_map_find(skd_pointer, &sema->bodies, fn, &found);
	sema->bodies.values[found] = BTO_SEMA_RESOLVED;
	sema->depth--;
}

static const BTOSemaBody BTO_SEMA_EMPTY_BODY = {
	SKD_NULLPTR, SKD_NULLPTR, SKD_NULLPTR, 0, 0, 0, 0, 0, 0, 0
};

static void bto_sema_save(BTOSema* sema, BTOSemaSaved* saved) {
	SKDContext* const ctx = sema->ctx;
	const SKDLength depth = skd_vec_length(sema->scopes);
	const SKDLength n_unknowns = skd_vec_length(sema->affine.unknowns);
	saved->body = sema->body;
	saved->scopes = skd_acquire_scratch_vec(ctx, BTOSemaScope, depth);
	saved->unknowns = skd_acquire_scratch_vec(ctx, BTOAffineUnknown, n_unknowns);
	skd_vec_resize(ctx, saved->scopes, depth - 1);
	skd_vec_resize(ctx, saved->unknowns, n_unknowns);
	skd_memory_copy(saved->scopes, sema->scopes + 1, sizeof(BTOSemaScope) * (depth - 1));
	skd_memory_copy(saved->unknowns, sema->affine.unknowns, sizeof(BTOAffineUnknown) * n_unknowns);
	skd_vec_resize(ctx, sema->scopes, 1);
	sema->body = BTO_SEMA_EMPTY_BODY;
}

static const SKDType* bto_sema_check_early(BTOSema* sema, BTOASTNode* fn, const BTOASTNode* call) {
	BTOSemaSaved saved;
	SKDUint32 found = 0;
	if (skd_map_find(skd_pointer, &sema->bodies, fn, &found)) {
		const SKDUint8 state = sema->bodies.values[found];
		const SKDString name = bto_ast_ref(fn)->name;
		if (state == BTO_SEMA_RESOLVING) {
			return bto_sema_error_note(sema, call, "recursion is not allowed", "'{}' calls itself", name);
		}
		return &SKD_TYPE_VOID;
	}
	bto_sema_save(sema, &saved);
	bto_sema_check_body(sema, fn);
	bto_sema_restore(sema, &saved);
	return skd_map_find(skd_pointer, &sema->bodies, fn, &found) ? &SKD_TYPE_VOID : &SKD_TYPE_POISON;
}

static const SKDType* bto_sema_collect_callees(BTOSema* sema, const BTOASTNode* node,
                                               SKDVec(BTOASTNode*)* fns, BTOSemaNodes* seen)
{
	SKDContext* const ctx = sema->ctx;
	SKDUint32 found = 0;
	if (!node || (node->kind == BTO_AST_CALL && node->constant)) {
		return &SKD_TYPE_VOID;
	} else if (!bto_sema_ok(node->resolved)) {
		return &SKD_TYPE_POISON;
	}
	const BTOASTNode* const target = node->kind == BTO_AST_CALL || node->kind == BTO_AST_IDENT
		? bto_ast_expr(node)->target
		: SKD_NULLPTR;
	if (target && target->kind == BTO_AST_FN && (bto_ast_body(target) || !bto_ast_primitive(target))
	 && !skd_set_find(skd_pointer, seen, target, &found)
	 && !bto_eval_has(&sema->eval, target, &found))
	{
		skd_set_insert(ctx, skd_pointer, seen, target);
		skd_vec_push(ctx, *fns, (BTOASTNode*)target);
	}
	for (SKDLength n = node->count, i = 0; i < n; i++) {
		const BTOASTNode* const child = bto_ast_child(node, i);
		const SKDType* const result = bto_sema_collect_callees(sema, child, fns, seen);
		bto_sema_propagate(result);
	}
	return &SKD_TYPE_VOID;
}

static SKDBool bto_sema_collect_reachable(BTOSema* sema, BTOASTNode* call, SKDVec(BTOASTNode*)* fns,
                                          BTOSemaNodes* seen)
{
	if (!bto_sema_ok(bto_sema_collect_callees(sema, call, fns, seen))) {
		return false;
	}
	for (SKDLength i = 0; i < skd_vec_length(*fns); i++) {
		BTOASTNode* const fn = (*fns)[i];
		const BTOASTNode* const body = bto_ast_body(fn);
		if (!bto_sema_ok(fn->resolved)) {
			return false;
		} else if (body && !bto_sema_ok(bto_sema_check_early(sema, fn, call))) {
			return false;
		} else if (!bto_sema_ok(bto_sema_collect_callees(sema, body, fns, seen))) {
			return false;
		}
	}
	return true;
}

static const SKDType* bto_sema_compile(BTOSema* sema, BTOASTNode* call, BTOASTNode* fn,
                                       SKDUint32* id)
{
	SKDContext* const ctx = sema->ctx;
	if (bto_eval_has(&sema->eval, fn, id)) {
		return &SKD_TYPE_VOID;
	}
	SKDVec(BTOASTNode*) fns = skd_acquire_scratch_vec(ctx, BTOASTNode*, 8);
	BTOSemaNodes seen;
	skd_acquire_scratch_set(ctx, &seen, 8);
	skd_set_insert(ctx, skd_pointer, &seen, fn);
	skd_vec_push(ctx, fns, fn);
	const SKDStatus status = bto_sema_collect_reachable(sema, call, &fns, &seen)
		? bto_eval_build(&sema->eval, skd_agg(BTOASTNodes){ fns, skd_vec_length(fns) })
		: SKD_STATUS_SEMA;
	skd_release_scratch_set(ctx, &seen);
	skd_release_scratch_vec(ctx, fns);
	const SKDBool built = status == SKD_STATUS_OK && bto_eval_has(&sema->eval, fn, id);
	return built ? &SKD_TYPE_VOID : &SKD_TYPE_POISON;
}

static const SKDType* bto_sema_run_const_fn(BTOSema* sema, BTOASTNode* call, BTOASTNode* fn,
                                            const SKDConst* args)
{
	SKDUint32 id = 0;
	const SKDType* const result = bto_sema_compile(sema, call, fn, &id);
	bto_sema_propagate(result);
	const SKDType* const instance = bto_ast_templated(fn)
		? bto_eval_instance_of(&sema->eval, call)
		: SKD_NULLPTR;
	if (instance && skd_type_is_generic(instance)) {
		const SKDString name = bto_ast_ref(fn)->name;
		return bto_sema_error(sema, call, "'{}' is only known for each instance", name);
	}
	SKDConst* const value = bto_sema_alloc_constant(sema, call);
	skd_const_init(sema->ctx, value, bto_sema_tree(sema), call->resolved);
	const SKDLocation at = call->location[0];
	const SKDStatus status = bto_eval_call(&sema->eval, id, instance, args, value, at);
	if (status == SKD_STATUS_OK) {
		return &SKD_TYPE_VOID;
	}
	call->constant = SKD_NULLPTR;
	return &SKD_TYPE_POISON;
}

static const SKDType* bto_sema_evaluate(BTOSema* sema, BTOASTNode* call, BTOASTNode* fn) {
	SKDArena* const scratch = skd_acquire_scratch(sema->ctx);
	SKDConst* args = SKD_NULLPTR;
	SKDLength n_args = 0;
	const SKDType* result = bto_sema_fold_args(sema, call, scratch, &args, &n_args);
	result = bto_sema_then(result, bto_sema_run_const_fn(sema, call, fn, args));
	bto_sema_release(sema, scratch);
	return result;
}

static const SKDType* bto_sema_clone_type(BTOSema* sema, SKDString module, const SKDType* source) {
	const SKDType* type = SKD_NULLPTR;
	skd_type_clone(&sema->cloner, module, source, &type);
	return type;
}

static BTOASTNode* bto_sema_import_node(BTOSema* sema, BTOASTNode* decl, BTOASTKind kind,
                                        SKDString name)
{
	BTOASTNode* node = SKD_NULLPTR;
	bto_ast_new(sema->ctx, sema->ast, kind, decl->location[0], SKD_NULLPTR, 0, 0, &node);
	bto_ast_expr(node)->target = decl;
	SKDString* const qualified = &bto_ast_ref(node)->name;
	const SKDString module = bto_ast_ref(decl)->name;
	skd_string_qualify(sema->ctx, sema->allocator, module, name, qualified);
	return node;
}

static void bto_sema_declare_import(BTOSema* sema, BTOASTNode* node, BTOSemaKind kind,
                                    const SKDType* type)
{
	BTOASTNodes* const imported = &sema->ast->imported;
	BTOSemaScope* const scope = &sema->scopes[0];
	const SKDLength idx = skd_vec_length(scope->symbols);
	bto_sema_annotate(sema, node, type);
	skd_slice_store(*imported, imported->length++, node);
	bto_sema_declare(sema, kind, node, type);
	if (skd_vec_length(scope->symbols) != idx) {
		const SKDString name = bto_sema_unqualified(bto_ast_ref(node)->name);
		skd_table_insert(sema->ctx, &sema->unqualified, skd_hash_string(SKD_HASH_SEED, name), idx);
	}
}

static const SKDType* bto_sema_passed(BTOSema* sema, const SKDType* type) {
	const SKDTypeSig* const sig = skd_type_as_sig(type);
	const SKDTypes params = skd_type_params(sig);
	const SKDArgs generics = skd_type_generics(sig);
	const SKDLength count = skd_slice_length(params);
	const SKDLength n_generics = skd_type_fn_first(sig);
	if (n_generics == skd_slice_length(generics)) {
		return type;
	}
	SKDArena* const scratch = skd_acquire_scratch(sema->ctx);
	const SKDType** const copied = BTO_SEMA_TEMP(sema, scratch, const SKDType*, count);
	for (SKDLength i = 0; i < count; i++) {
		const SKDType* const param = skd_slice_load(params, i);
		copied[i] = skd_type_is_fn(param) ? skd_type_param_type(param) : param;
	}
	const SKDSigSpec spec = {
		sig->result, skd_agg(SKDTypes){ copied, count },
		skd_agg(SKDArgs){ skd_slice_data(generics), n_generics }, sig->consts, sig->implicits,
		sig->contexts, skd_type_is_const_fn(sig)
	};
	const SKDType* const result = bto_sema_intern_signature(sema, &spec);
	bto_sema_release(sema, scratch);
	return result;
}

static void bto_sema_import_function(BTOSema* sema, BTOASTNode* decl, const SKDIRFunction* fn) {
	SKDContext* const ctx = sema->ctx;
	if (fn->symbol.linkage != SKD_IR_LINKAGE_EXPORT || fn->stage != SKD_IR_STAGE_NONE) {
		return;
	}
	BTOASTNode* const node = bto_sema_import_node(sema, decl, BTO_AST_FN, fn->symbol.name);
	bto_ast_ref(node)->index = BTO_AST_TAG(fn->scope, fn->stages);
	node->op = fn->method ? BTO_TOKEN_DOT : 0;
	const SKDBool opcode = fn->opcode != SKD_IR_NOP;
	const SKDBool intrinsic = fn->intrinsic != SKD_IR_INTRINSIC_NONE;
	if (opcode || skd_type_is_const_fn(skd_type_sig(fn->symbol.type))) {
		const SKDLocation loc = decl->location[0];
		const SKDLength count = opcode ? 1 : 1 + intrinsic;
		BTOASTNode** const list = &bto_ast_decl(node)->attrs;
		BTOASTNode* attrs[2] = { SKD_NULLPTR, SKD_NULLPTR };
		const SKDUint64 number = opcode ? fn->opcode : fn->intrinsic;
		for (SKDLength i = 0; i < count; i++) {
			bto_ast_new(ctx, sema->ast, BTO_AST_ATTR, loc, SKD_NULLPTR, 0, 0, &attrs[i]);
		}
		bto_ast_new(ctx, sema->ast, BTO_AST_ATTRS, loc, attrs, count, 0, list);
		if (opcode || intrinsic) {
			bto_sema_clone_values(sema, node, &SKD_TYPE_I32, &number, 1);
			bto_ast_ref(attrs[0])->name = opcode ? SKD_STRING("opcode") : SKD_STRING("intrinsic");
		}
		if (!opcode) {
			bto_ast_ref(attrs[count - 1])->name = SKD_STRING("const");
		}
		bto_ast_mark_attrs(node);
	}
	const SKDType* const type = bto_sema_clone_type(sema, bto_ast_ref(decl)->name, fn->symbol.type);
	bto_sema_declare_import(sema, node, BTO_SEMA_FUNCTION, bto_sema_passed(sema, type));
}

static void bto_sema_import(BTOSema* sema, BTOASTNode* decl) {
	SKDIRNames* const imports = &sema->ast->imports;
	const SKDString name = bto_ast_ref(decl)->name;
	const SKDIRModule* const from = bto_sema_find_module(sema, name);
	if (skd_string_equal(name, sema->ast->module)) {
		bto_sema_error(sema, decl, "a module can't import itself");
		return;
	} else if (bto_sema_imports(sema, name)) {
		bto_sema_error(sema, decl, "'{}' is imported twice", name);
		return;
	}
	skd_slice_clone(sema->ctx, skd_slice_end(*imports), sema->allocator, name);
	const SKDString module = skd_slice_load(*imports, imports->length++);
	SKDRange range = { skd_vec_length(sema->scopes[0].symbols), 0 };
	if (!from) {
		range.high = range.low;
		skd_map_insert(sema->ctx, skd_string, &sema->imported, module, range);
		bto_sema_error(sema, decl, "there is no module '{}' to import", name);
		return;
	}
	sema->importing = true;
	for skd_slice_each(const SKDIRAlias, elem, from->aliases) {
		BTOASTNode* const node = bto_sema_import_node(sema, decl, BTO_AST_ALIAS, elem->symbol.name);
		const SKDType* const type = bto_sema_clone_type(sema, name, elem->symbol.type);
		bto_sema_declare_import(sema, node, BTO_SEMA_TYPE, type);
	}
	for skd_slice_each(SKDIRGlobal* const, elem, from->globals) {
		const SKDIRGlobal* const global = *elem;
		const SKDIRSymbol* const symbol = &global->symbol;
		const SKDBool exported = symbol->linkage == SKD_IR_LINKAGE_EXPORT;
		if (exported && skd_type_is_feature(symbol->type)) {
			BTOASTNode* const node = bto_sema_import_node(sema, decl, BTO_AST_STRUCT, symbol->name);
			const SKDType* const type = bto_sema_clone_type(sema, name, symbol->type);
			node->op = BTO_TOKEN_FEATURE;
			bto_sema_declare_import(sema, node, BTO_SEMA_FEATURE, type);
		} else if (exported && global->storage == SKD_IR_STORAGE_CONSTANT) {
			BTOASTNode* const node = bto_sema_import_node(sema, decl, BTO_AST_CONST, symbol->name);
			const SKDType* const type = bto_sema_clone_type(sema, name, symbol->type);
			const SKDIRImms data = global->data;
			bto_sema_clone_values(sema, node, type, skd_slice_data(data), skd_slice_length(data));
			bto_sema_declare_import(sema, node, BTO_SEMA_CONST, node->constant->type);
		}
	}
	for skd_slice_each(SKDIRFunction* const, elem, from->functions) {
		bto_sema_import_function(sema, decl, *elem);
	}
	for skd_slice_each(SKDIRFunction* const, elem, from->templates) {
		bto_sema_import_function(sema, decl, *elem);
	}
	sema->importing = false;
	range.high = skd_vec_length(sema->scopes[0].symbols);
	skd_map_insert(sema->ctx, skd_string, &sema->imported, module, range);
}

static void bto_sema_add_alias(BTOSema* sema, const BTOASTNode* decl, SKDLength idx, SKDString name)
{
	BTOSemaSymbol symbol = sema->scopes[0].symbols[idx];
	symbol.name = name;
	bto_sema_add(sema, 0, symbol, decl, true);
}

static void bto_sema_using(BTOSema* sema, BTOASTNode* decl) {
	const SKDBool using_module = decl->kind == BTO_AST_USING_MODULE;
	const SKDString name = bto_ast_ref(decl)->name;
	const SKDLength split = using_module ? skd_string_length(name) : skd_string_index(name, ':');
	const SKDString module = skd_string_slice(name, 0, split);
	SKDUint32 from = 0;
	SKDUint32 found = 0;
	if (!using_module && split == skd_string_length(name)) {
		bto_sema_error(sema, decl, "'using' requires a qualified name, as in 'using std::normalize;'");
		return;
	} else if (!skd_map_find(skd_string, &sema->imported, module, &from)) {
		bto_sema_error(sema, decl, "module '{}' is not imported", module);
		return;
	} else if (!bto_sema_find_module(sema, module)) {
		return;
	} else if (using_module && skd_set_find(skd_string, &sema->used, module, &found)) {
		return;
	} else if (using_module) {
		const SKDRange range = sema->imported.values[from];
		skd_set_insert(sema->ctx, skd_string, &sema->used, module);
		for (SKDLength i = range.low; i < range.high; i++) {
			const SKDString symbol = sema->scopes[0].symbols[i].name;
			bto_sema_add_alias(sema, decl, i, skd_string_drop(symbol, split + 2));
		}
		return;
	}
	SKDVec(SKDLength) picked = skd_acquire_scratch_vec(sema->ctx, SKDLength, 4);
	const SKDString unqualified = skd_string_drop(name, split + 2);
	SKDLength cursor = SKD_TABLE_START;
	SKDLength idx = 0;
	while (bto_sema_next_in(sema, 0, name, &cursor, &idx)) {
		skd_vec_push(sema->ctx, picked, idx);
	}
	for skd_vec_each(const SKDLength, elem, picked) {
		bto_sema_add_alias(sema, decl, *elem, unqualified);
	}
	if (skd_vec_length(picked) == 0) {
		bto_sema_error(sema, decl, "'{}' doesn't export '{}'", module, unqualified);
	}
	skd_release_scratch_vec(sema->ctx, picked);
}

static void bto_sema_declare_top(BTOSema* sema, BTOASTNode* decl) {
	if (decl->kind == BTO_AST_POISON_STMT) {
		bto_sema_poison(sema, decl);
		return;
	}
	const SKDType* const attributed = bto_sema_check_attributes(sema, decl, true);
	const BTOASTNode* const attr = bto_ast_attr(decl, BTO_ATTR_EXPORT);
	const BTOSemaKind kind = bto_sema_decl_kind(decl);
	if (decl->kind == BTO_AST_MODULE) {
		const SKDString name = bto_ast_ref(decl)->name;
		if (decl != bto_ast_child(sema->ast->root, 0)) {
			bto_sema_error(sema, decl, "'module' must come first in the file");
		} else if (skd_string_index(name, ':') < skd_string_length(name)) {
			bto_sema_error(sema, decl, "a module name can't be qualified");
		} else {
			skd_slice_clone(sema->ctx, &sema->ast->module, sema->allocator, name);
		}
	} else if (decl->kind == BTO_AST_IMPORT) {
		bto_sema_import(sema, decl);
	} else if (decl->kind == BTO_AST_USING || decl->kind == BTO_AST_USING_MODULE) {
		bto_sema_using(sema, decl);
	} else if (!bto_sema_ok(attributed)) {
		bto_sema_declare_poison(sema, kind, decl);
	} else {
		if (attr && skd_string_length(sema->ast->module) == 0) {
			bto_sema_error(sema, attr,
				"'export' is allowed only in a file that starts with 'module name;'");
		}
		const SKDType* const declared = bto_sema_declare(sema, kind, decl, SKD_NULLPTR);
		if (!bto_sema_ok(declared)) {
			bto_sema_annotate(sema, decl, declared);
		}
	}
}

static void bto_sema_check_feature_clauses(BTOSema* sema, BTOASTNode* node) {
	const BTOASTNodes fields = bto_ast_fields(node);
	const SKDLength scopes = skd_vec_length(sema->scopes);
	bto_sema_push_scope(sema);
	for skd_slice_each(BTOASTNode* const, field, fields) {
		bto_sema_declare(sema, BTO_SEMA_VALUE, *field, (*field)->resolved);
	}
	for skd_slice_each(BTOASTNode* const, field, fields) {
		BTOASTNode* const clause = bto_ast_requires(*field);
		if (clause) {
			bto_sema_value(sema, bto_ast_child(clause, 0), &SKD_TYPE_B32);
		}
	}
	bto_sema_pop_scopes(sema, scopes);
}

static void bto_sema_resolve_globals(BTOSema* sema) {
	// Types and constants are all resolved before any function signature is checked.
	for skd_vec_enumerate(i, sema->scopes[0].symbols) {
		const BTOSemaRef ref = { 0, i };
		const BTOSemaKind kind = sema->scopes[0].symbols[i].kind;
		if (kind == BTO_SEMA_TYPE || kind == BTO_SEMA_CONST || kind == BTO_SEMA_FEATURE) {
			bto_sema_resolve(sema, ref);
		}
	}
	for skd_vec_enumerate(i, sema->scopes[0].symbols) {
		const BTOSemaSymbol* const symbol = &sema->scopes[0].symbols[i];
		if (symbol->kind == BTO_SEMA_FEATURE && bto_sema_ok(symbol->type)) {
			bto_sema_check_feature_clauses(sema, symbol->node);
		}
	}
	for skd_vec_enumerate(i, sema->scopes[0].symbols) {
		const BTOSemaSymbol* const symbol = &sema->scopes[0].symbols[i];
		if (symbol->kind == BTO_SEMA_FUNCTION && symbol->state != BTO_SEMA_RESOLVED) {
			bto_sema_check_signature(sema, i);
		}
	}
}

static const SKDString BTO_SEMA_DEPTHS[] = {
#define SKD(name, text, ...) SKD_STRING_INIT(text),
#include "tab/ir_depth.inl"
};

static const SKDString BTO_SEMA_MATHS[] = {
#define SKD(name, text, selector, ...) SKD_STRING_INIT(selector),
#include "tab/ir_fast.inl"
};

static const struct {
	SKDString        name;
	const SKDString* names;
	SKDLength        first;
	SKDLength        count;
	SKDUint64        low;
	SKDUint64        high;
} BTO_SEMA_ARG_TYPES[] = {
	{ SKD_STRING_INIT("Stage"), SKD_IR_STAGES, 1, SKD_IR_STAGE_COUNT, 0, 0 },
	{ SKD_STRING_INIT("Interpolate"), SKD_IR_INTERPOLATES, 0, SKD_IR_INTERPOLATE_COUNT, 0, 0 },
	{ SKD_STRING_INIT("Sampling"), SKD_IR_SAMPLINGS, 0, SKD_IR_SAMPLING_COUNT, 0, 0 },
	{ SKD_STRING_INIT("Math"), BTO_SEMA_MATHS, 0, SKD_COUNTOF(BTO_SEMA_MATHS), 0, 0 },
	{ SKD_STRING_INIT("WorkgroupSize"), SKD_NULLPTR, 0, 0, 1, 0xffffffffu },
	{ SKD_STRING_INIT("Opcode"), SKD_NULLPTR, 0, 0, 1, SKD_IR_OPCODE_COUNT - 1 },
	{ SKD_STRING_INIT("Intrinsic"), SKD_NULLPTR, 0, 0, 1, SKD_IR_INTRINSIC_COUNT - 1 },
	{ SKD_STRING_INIT("ColorIndex"), SKD_NULLPTR, 0, 0, 0, 1 },
	{ SKD_STRING_INIT("Operand"), SKD_NULLPTR, 0, 0, 1, 0xffffu },
	{ SKD_STRING_INIT("Layout"), BTO_SEMA_LAYOUTS, 1, SKD_COUNTOF(BTO_SEMA_LAYOUTS), 0, 0 },
	{ SKD_STRING_INIT("Depth"), BTO_SEMA_DEPTHS, 0, SKD_COUNTOF(BTO_SEMA_DEPTHS), 0, 0 },
	{ SKD_STRING_INIT("Channels"), BTO_AST_CHANNELS, 0, BTO_CHANNELS_COUNT, 0, 0 },
	{ SKD_STRING_INIT("Encoding"), BTO_AST_ENCODINGS, 0, BTO_ENCODING_COUNT, 0, 0 }
};

SKD_STATIC_ASSERT(SKD_COUNTOF(BTO_SEMA_ARG_TYPES) == BTO_SEMA_TYPE_COUNT - BTO_SEMA_TYPE_STAGE,
	BTO_SEMA_ARG_TYPES);

static void bto_sema_register_builtins(BTOSema* sema) {
	SKDContext* const ctx = sema->ctx;
	SKDScalarType scalar;
	SKDUint32 cols = 0;
	SKDUint32 rows = 0;
	for (SKDLength i = 0; skd_type_builtin_at(i, &scalar, &cols, &rows); i++) {
		SKDTypeTable* const types = &sema->ast->types;
		const SKDType* type = SKD_NULLPTR;
		if (cols != 0) {
			skd_type_intern_matrix(types, ctx, scalar, cols, rows, &type);
		} else if (rows != 1) {
			skd_type_intern_vector(types, ctx, scalar, rows, &type);
		} else {
			type = skd_type_scalar_builtin(scalar);
		}
		bto_sema_register_builtin(sema, type);
	}
	bto_sema_register_builtin(sema, &SKD_TYPE_SAMPLER);
	sema->types[BTO_SEMA_TYPE_B32] = &SKD_TYPE_B32;
	sema->types[BTO_SEMA_TYPE_U32] = &SKD_TYPE_U32;
	for (SKDLength n = SKD_COUNTOF(BTO_SEMA_ARG_TYPES), i = 0; i < n; i++) {
		const SKDLength first = BTO_SEMA_ARG_TYPES[i].first;
		const SKDLength count = BTO_SEMA_ARG_TYPES[i].count - first;
		const SKDType* type = SKD_NULLPTR;
		if (count) {
			SKDArena* const scratch = skd_acquire_scratch(ctx);
			SKDEnumerator* const enums = BTO_SEMA_TEMP(sema, scratch, SKDEnumerator, count);
			for (SKDLength j = 0; j < count; j++) {
				enums[j].name = BTO_SEMA_ARG_TYPES[i].names[first + j];
				enums[j].value = (SKDSint64)(first + j);
			}
			skd_type_make_enum(SKD_NULLPTR, ctx, sema->allocator, BTO_SEMA_ARG_TYPES[i].name,
				&SKD_TYPE_U32, skd_agg(SKDEnums){ enums, count }, &type);
			bto_sema_release(sema, scratch);
		} else {
			SKDRange range = { BTO_SEMA_ARG_TYPES[i].low, BTO_SEMA_ARG_TYPES[i].high };
			skd_type_make_domain(SKD_NULLPTR, ctx, sema->allocator, BTO_SEMA_ARG_TYPES[i].name,
				&SKD_TYPE_U32, skd_agg(SKDRanges){ &range, 1 }, &type);
		}
		sema->types[BTO_SEMA_TYPE_STAGE + i] = type;
	}
}

static void bto_sema_reserve_imports(BTOSema* sema) {
	const BTOASTNodes decls = bto_ast_children(sema->ast->root);
	SKDLength n_imports = 0;
	SKDLength n_exports = 0;
	for skd_slice_each(BTOASTNode* const, elem, decls) {
		n_imports += (*elem)->kind == BTO_AST_IMPORT;
	}
	for skd_slice_enumerate(i, sema->imports) {
		const SKDIRModule* const from = skd_slice_load(sema->imports, i);
		SKDUint32 found = 0;
		n_exports += skd_slice_length(from->aliases) + skd_slice_length(from->globals)
		           + skd_slice_length(from->functions) + skd_slice_length(from->templates);
		if (skd_map_find(skd_string, &sema->modules, from->name, &found)) {
			sema->modules.values[found] = (SKDUint32)i;
		} else {
			skd_map_insert(sema->ctx, skd_string, &sema->modules, from->name, (SKDUint32)i);
		}
	}
	SKDIRNames* const names = &sema->ast->imports;
	BTOASTNodes* const imported = &sema->ast->imported;
	skd_slice_new(sema->ctx, names, sema->allocator, SKD_NULLPTR, n_imports);
	skd_slice_new(sema->ctx, imported, bto_sema_tree(sema), SKD_NULLPTR, n_exports);
	names->length = 0;
	imported->length = 0;
}

#define BTO_SEMA_SCRATCH(o, V, H, M, S) \
	S(o, signatures, 64) M(o, members, 64) M(o, walks, 16) M(o, forms, 64) M(o, bodies, 16) \
	M(o, interfaces, 8) M(o, traces, 16) V(o, steps, BTOSemaStep, 16) M(o, modules, 8) \
	M(o, imported, 8) H(o, unqualified) H(o, pends) \
	S(o, used, 4) V(o, scopes, BTOSemaScope, 8) V(o, edges, BTOSemaEdge, 64) \
	V(o, builtins, const SKDType*, 64) V(o, pending, BTOSemaPending, 8) V(o, pended, SKDArg, 16) \
	V(o, order, SKDUint32, 16) V(o, vars, BTOSemaVar*, 64) \
	V(o, links, BTOSemaLink, 64) V(o, immediates, BTOSemaImmediate, 8)

static void bto_sema_init(BTOSema* sema, SKDStack* stack) {
	SKDContext* const ctx = sema->ctx;
	sema->arena = stack->arena;
	skd_acquire_scratch_members(BTO_SEMA_SCRATCH, sema)
	bto_affine_space_init(&sema->affine, ctx);
	skd_type_cloner_init(&sema->cloner, ctx, &sema->ast->types);
	bto_eval_acquire(&sema->eval);
}

static void bto_sema_fini(BTOSema* sema) {
	SKDContext* const ctx = sema->ctx;
	bto_eval_release(&sema->eval);
	bto_sema_pop_scopes(sema, 0);
	skd_release_scratch_members(BTO_SEMA_SCRATCH, sema)
	bto_affine_space_fini(&sema->affine);
	skd_type_cloner_fini(&sema->cloner);
}

#undef BTO_SEMA_SCRATCH

static void bto_sema_check_immediates(BTOSema* sema) {
	const SKDLength count = skd_vec_length(sema->immediates);
	const SKDLength size = sizeof *sema->immediates;
	SKDLength kept = 0;
	const SKDLength at = skd_ir_merge_immediates(sema->ctx, sema->immediates, count, size, &kept);
	if (at != count) {
		const BTOASTNode* const field = sema->immediates[at].field;
		const SKDString other = bto_ast_ref(sema->immediates[kept - 1].field)->name;
		bto_sema_error(sema, bto_ast_attr(field, BTO_ATTR_IMMEDIATE),
			"this immediate overlaps the immediate '{}'", other);
	}
}

static void bto_sema_execute(SKDStack* stack, void* udata) {
	BTOSema* const sema = (BTOSema*)udata;
	bto_sema_init(sema, stack);
	const BTOASTNodes decls = bto_ast_children(sema->ast->root);
	sema->failed = sema->ast->failed;
	bto_sema_reserve_imports(sema);
	bto_sema_push_scope(sema);
	bto_sema_register_builtins(sema);
	for skd_slice_each(BTOASTNode* const, decl, decls) {
		bto_sema_declare_top(sema, *decl);
	}
	bto_sema_resolve_globals(sema);
	bto_sema_default_since(sema, 0, 0);
	for skd_slice_each(BTOASTNode* const, decl, decls) {
		bto_sema_check_body(sema, *decl);
	}
	bto_sema_default_since(sema, 0, 0);
	bto_sema_check_calls(sema);
	bto_sema_check_immediates(sema);
	sema->ast->failed = sema->failed;
	bto_sema_fini(sema);
}

BTOSemaOptions bto_sema_default_options(void) {
	BTOSemaOptions options;
	skd_memory_fill(&options, 0, sizeof options);
	options.eval = skd_eval_default_options();
	return options;
}

SKDStatus bto_sema(const BTOSemaOptions* options, SKDContext* ctx) {
	if (!options || !options->ast || !options->ast->root) {
		return SKD_STATUS_INVALID;
	}
	BTOAST* const ast = options->ast;
	BTOSema sema;
	skd_memory_fill(&sema, 0, sizeof sema);
	sema.ctx = ctx;
	sema.ast = ast;
	sema.allocator = &ast->arena.allocator;
	sema.options = *options;
	sema.imports = sema.options.imports;
	const BTOEvalOptions eval = { ast, sema.imports, sema.options.eval };
	bto_eval_init(&eval, &sema.eval, ctx);
	skd_profile_begin(ctx, SKD_STRING("sema"));
	const SKDStatus checked = skd_context_execute(ctx, bto_sema_execute, &sema);
	const SKDStatus status = checked != SKD_STATUS_OK
		? checked
		: (sema.failed ? SKD_STATUS_SEMA : SKD_STATUS_OK);
	bto_eval_fini(&sema.eval);
	return skd_profile_end(ctx, status);
}
