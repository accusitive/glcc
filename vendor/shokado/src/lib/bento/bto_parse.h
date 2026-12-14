#ifndef BTO_PARSE_H
#define BTO_PARSE_H

#include "skd_common.h"
#include "skd_context.h"
#include "skd_arena.h"
#include "skd_hash.h"
#include "bto_config.h"
#include "bto_lex.h"
#include "skd_const.h"
#include "skd_ir.h"

SKD_EXTERN_C_BEGIN

// Recursive descent parser building an arena-allocated AST. Uses precedence climbing for binary
// ops. Nodes store start location and the end location of their last token.

typedef struct SKDStream      SKDStream;
typedef struct SKDType        SKDType;
typedef struct BTOASTNode     BTOASTNode;
typedef struct BTOASTLiteral  BTOASTLiteral;
typedef struct BTOASTStmt     BTOASTStmt;
typedef struct BTOASTExpr     BTOASTExpr;
typedef struct BTOASTRef      BTOASTRef;
typedef struct BTOASTDecl     BTOASTDecl;
typedef struct BTOASTPart     BTOASTPart;
typedef struct BTOAST         BTOAST;
typedef SKDSlice(BTOASTNode*) BTOASTNodes;

enum BTOASTKind {
#define BTO(name, ...) BTO_AST_##name,
#include "tab/ast.inl"
};
typedef enum BTOASTKind BTOASTKind;

// Attributes by ID: the rows of tab/attribute.inl, then the builtins of SKDIRBuiltin from
// BTO_ATTR_BUILTINS. Names that are neither are BTO_ATTR_UNKNOWN.
enum BTOAttr {
#define BTO(name, ...) BTO_ATTR_##name,
#include "tab/attribute.inl"
	BTO_ATTR_BUILTINS,
	BTO_ATTR_UNKNOWN = 63
};
typedef enum BTOAttr BTOAttr;

#define BTO_ATTR_BUILTIN(name) ((BTOAttr)(BTO_ATTR_BUILTINS + SKD_IR_BUILTIN_##name))

enum BTOBracket {
	BTO_BRACKET_ARRAY,
	BTO_BRACKET_TABLE,
	BTO_BRACKET_LAYER,
	BTO_BRACKET_VECTOR,
	BTO_BRACKET_MATRIX,
	BTO_BRACKET_IMAGE,
	BTO_BRACKET_SAMPLED,
	BTO_BRACKET_TEXTURE
};
typedef enum BTOBracket BTOBracket;

enum BTOChannels {
	BTO_CHANNELS_NONE,
	BTO_CHANNELS_R,
	BTO_CHANNELS_RG,
	BTO_CHANNELS_RGBA,
	BTO_CHANNELS_R11G11B10,
	BTO_CHANNELS_RGB10A2,
	BTO_CHANNELS_COUNT
};
typedef enum BTOChannels BTOChannels;

enum BTOEncoding {
	BTO_ENCODING_F32,
	BTO_ENCODING_F16,
	BTO_ENCODING_I32,
	BTO_ENCODING_I16,
	BTO_ENCODING_I8,
	BTO_ENCODING_U32,
	BTO_ENCODING_U16,
	BTO_ENCODING_U8,
	BTO_ENCODING_UNORM16,
	BTO_ENCODING_UNORM8,
	BTO_ENCODING_SNORM16,
	BTO_ENCODING_SNORM8,
	BTO_ENCODING_COUNT
};
typedef enum BTOEncoding BTOEncoding;

SKD_API extern const SKDString BTO_AST_CHANNELS[];
SKD_API extern const SKDString BTO_AST_ENCODINGS[];
SKD_API SKDIRFormat bto_ast_image_format(BTOChannels channels, BTOEncoding encoding,
                                         SKDScalarKind texel);

enum BTOASTClass {
	BTO_AST_CLASS_NODE,
	BTO_AST_CLASS_LITERAL,
	BTO_AST_CLASS_STMT,
	BTO_AST_CLASS_EXPR,
	BTO_AST_CLASS_REF,
	BTO_AST_CLASS_DECL
};
typedef enum BTOASTClass BTOASTClass;

struct BTOASTNode {
	SKDUint8       kind;
	SKDUint8       op;
	SKDUint8       constancy; // bits of BTOSemaConst, set by sema
	SKDUint32      count;
	SKDLocation    location[2];
	const SKDType* resolved;
	SKDConst*      constant;
};

struct BTOASTLiteral {
	BTOASTNode node;
	SKDString  text;
	SKDUint64  integer;
	SKDUint64  truncated; // magnitude of a float literal truncated toward zero
	SKDUint32  single;    // f32 bits of a number literal
	SKDUint32  half;      // f32 bits of a number literal rounded to f16
	SKDBool    fits;
};

struct BTOASTStmt {
	BTOASTNode  node;
	BTOASTNode* attrs;
	BTOASTNode* target;
};

struct BTOASTExpr {
	BTOASTNode  node;
	BTOASTNode* target;
	BTOASTNode* type;
};

struct BTOASTRef {
	BTOASTExpr  expr;
	SKDString   name;
	SKDUint32   index; // position of a field or enumerator, or scope with stages above it for a function, set by sema, the BTOAttr of an attribute, or the SKDSpace of a space plus 1
	SKDLocation at;
};

struct BTOASTDecl {
	BTOASTRef   ref;
	BTOASTNode* attrs;
	SKDString   doc;
	SKDUint64   attributes; // bit per BTOAttr of the attributes, set by bto_ast_mark_attrs
	SKDUint8    stage;      // SKDIRStage of an entry point, SKD_IR_STAGE_COUNT for a bad stage
	SKDUint8    bind;       // SKDIRBind of a field's first binding attribute
	SKDUint8    binding;    // BTOAttr of a field's first binding attribute
	SKDUint32   second;     // position of a field's second binding attribute plus 1, or 0
};

struct BTOASTPart {
	BTOASTNode*    item;
	const SKDType* type;
	SKDLength      child;
	SKDLength      part;
	SKDLength      slot;
	SKDLength      offset;
};

enum BTOASTSubject {
	BTO_AST_ON_FN    = 1, BTO_AST_ON_ENTRY = 2, BTO_AST_ON_TYPE = 4,
	BTO_AST_ON_CONST = 8, BTO_AST_ON_FIELD = 16, BTO_AST_ON_BLOCK = 32, BTO_AST_ON_STRUCT = 64
};
typedef enum BTOASTSubject BTOASTSubject;

typedef struct BTOASTKindRow BTOASTKindRow;

struct BTOASTKindRow {
	SKDString text;
	SKDUint8  cls;
	SKDUint8  subjects;
	SKDUint8  items;
};

SKD_API extern const BTOASTKindRow BTO_AST_KINDS[];

static const SKDUint8 BTO_AST_SIZES[] = {
	sizeof(BTOASTNode), sizeof(BTOASTLiteral), sizeof(BTOASTStmt), sizeof(BTOASTExpr),
	sizeof(BTOASTRef), sizeof(BTOASTDecl)
};

SKD_INLINE BTOTokenKind bto_ast_op(const BTOASTNode* node) {
	return (BTOTokenKind)node->op;
}

SKD_INLINE BTOTokenKind bto_ast_operator(const BTOASTNode* node) {
	const SKDBool compound = node->kind == BTO_AST_ASSIGN && node->op != BTO_TOKEN_ASSIGN;
	return (BTOTokenKind)(compound ? node->op + 1 : node->op);
}

SKD_INLINE BTOASTNode** bto_ast_slots(const BTOASTNode* node) {
	return (BTOASTNode**)((SKDUint8*)node + BTO_AST_SIZES[BTO_AST_KINDS[node->kind].cls]);
}

SKD_INLINE BTOASTNode* bto_ast_child(const BTOASTNode* node, SKDLength index) {
	return bto_ast_slots(node)[index];
}

SKD_INLINE BTOASTNodes bto_ast_children(const BTOASTNode* node) {
	return skd_agg(BTOASTNodes){ bto_ast_slots(node), node->count };
}

SKD_INLINE SKDBool bto_ast_is_poison(const BTOASTNode* node) {
	return node->kind >= BTO_AST_POISON_TYPE && node->kind <= BTO_AST_POISON_DECL;
}

SKD_INLINE BTOASTLiteral* bto_ast_literal(const BTOASTNode* node) {
	SKD_ASSERT(BTO_AST_KINDS[node->kind].cls == BTO_AST_CLASS_LITERAL);
	return (BTOASTLiteral*)node;
}

SKD_INLINE BTOASTStmt* bto_ast_stmt(const BTOASTNode* node) {
	SKD_ASSERT(BTO_AST_KINDS[node->kind].cls == BTO_AST_CLASS_STMT);
	return (BTOASTStmt*)node;
}

SKD_INLINE BTOASTExpr* bto_ast_expr(const BTOASTNode* node) {
	SKD_ASSERT(BTO_AST_KINDS[node->kind].cls >= BTO_AST_CLASS_EXPR);
	return (BTOASTExpr*)node;
}

SKD_INLINE BTOASTRef* bto_ast_ref(const BTOASTNode* node) {
	SKD_ASSERT(BTO_AST_KINDS[node->kind].cls >= BTO_AST_CLASS_REF);
	return (BTOASTRef*)node;
}

SKD_INLINE BTOASTDecl* bto_ast_decl(const BTOASTNode* node) {
	SKD_ASSERT(BTO_AST_KINDS[node->kind].cls == BTO_AST_CLASS_DECL);
	return (BTOASTDecl*)node;
}

SKD_INLINE SKDString bto_ast_text(const BTOASTNode* node) {
	const SKDUint8 cls = BTO_AST_KINDS[node->kind].cls;
	const SKDString none = { SKD_NULLPTR, 0 };
	return cls >= BTO_AST_CLASS_REF
		? bto_ast_ref(node)->name
		: (cls == BTO_AST_CLASS_LITERAL ? bto_ast_literal(node)->text : none);
}

SKD_INLINE SKDString bto_ast_doc(const BTOASTNode* node) {
	const SKDString none = { SKD_NULLPTR, 0 };
	return BTO_AST_KINDS[node->kind].cls == BTO_AST_CLASS_DECL ? bto_ast_decl(node)->doc : none;
}

SKD_INLINE BTOASTNode* bto_ast_type(const BTOASTNode* node) {
	return BTO_AST_KINDS[node->kind].cls >= BTO_AST_CLASS_EXPR
		? bto_ast_expr(node)->type
		: SKD_NULLPTR;
}

SKD_INLINE SKDBool bto_ast_method(const BTOASTNode* fn) {
	return fn->op == BTO_TOKEN_DOT;
}

SKD_INLINE BTOASTNode* bto_ast_designated(const BTOASTNode* node) {
	return bto_ast_expr(bto_ast_expr(node)->target)->target;
}

SKD_INLINE BTOASTNode* bto_ast_named(const BTOASTNode* node) {
	return node->kind == BTO_AST_IDENT ? bto_ast_expr(node)->target : SKD_NULLPTR;
}

SKD_INLINE SKDArg bto_ast_arg(const BTOASTNode* node) {
	const SKDLanes none = { SKD_NULLPTR, 0 };
	const SKDLanes values = node->constant ? node->constant->values : none;
	return skd_arg_value(node->resolved, skd_slice_data(values), skd_slice_length(values));
}

SKD_INLINE SKDBool bto_ast_is_const_param(const BTOASTNode* node) {
	return node->kind == BTO_AST_PARAM && node->op == BTO_TOKEN_CONST;
}

SKD_INLINE SKDBool bto_ast_per_instance(const BTOASTNode* node) {
	return node->kind == BTO_AST_CONST && (node->count != 0 || node->op == BTO_TOKEN_FOR)
	    && !node->constant && node->resolved
	    && node->resolved->kind != SKD_TYPE_KIND_SIG
	    && node->resolved->kind != SKD_TYPE_KIND_POISON;
}

SKD_INLINE SKDBool bto_ast_is_feature(const BTOASTNode* node) {
	return node->kind == BTO_AST_STRUCT && node->op == BTO_TOKEN_FEATURE;
}

SKD_INLINE SKDBool bto_ast_templated(const BTOASTNode* fn) {
	return skd_type_is_generic(fn->resolved) || skd_type_takes_fns(fn->resolved);
}

SKD_INLINE SKDLength bto_ast_count_parts(const BTOASTNode* item) {
	if (item->kind == BTO_AST_KEY_VALUE) {
		return bto_ast_ref(item)->index;
	}
	return item->kind == BTO_AST_SPREAD ? skd_type_length(item->resolved) : 1;
}

SKD_INLINE const SKDType* bto_ast_part_type(const BTOASTNode* item, SKDLength part) {
	if (item->kind == BTO_AST_KEY_VALUE) {
		return bto_ast_child(item, 1)->resolved;
	}
	return item->kind == BTO_AST_SPREAD ? skd_type_member(item->resolved, part) : item->resolved;
}

SKD_INLINE const SKDUint64* bto_ast_part_values(const BTOASTPart* part) {
	return part->item->constant
		? skd_slice_data(part->item->constant->values) + part->offset
		: SKD_NULLPTR;
}

SKD_INLINE SKDArg bto_ast_part_arg(const BTOASTPart* part) {
	const SKDType* const type = bto_ast_part_type(part->item, part->part);
	const SKDUint64* const values = bto_ast_part_values(part);
	return skd_arg_value(type, values, values ? skd_const_count(type) : 0);
}

SKD_INLINE SKDConst bto_ast_part_const(const BTOASTPart* part) {
	const SKDType* const type = bto_ast_part_type(part->item, part->part);
	SKDUint64* const values = skd_slice_data(part->item->constant->values) + part->offset;
	const SKDConst value = { type, { values, skd_const_count(type) } };
	return value;
}

#define bto_ast_each_part(it, list, first) \
	(BTOASTPart it = bto_ast_part_first(list, first); it.item; bto_ast_part_next(list, &it))
#define bto_ast_each_arg(it, call) \
	(BTOASTPart it = bto_ast_arg_first(call); it.item; bto_ast_part_next(call, &it))

SKD_INLINE SKDBool bto_ast_written_as(const BTOASTNode* node, BTOTokenKind token) {
	return node->kind == BTO_AST_LITERAL && node->op == token;
}

SKD_INLINE SKDBool bto_ast_fixed_index(const BTOASTNode* index) {
	const BTOASTNode* const target = bto_ast_named(index);
	if (bto_ast_written_as(index, BTO_TOKEN_LIT_INT) || index->kind == BTO_AST_SELECTOR) {
		return true;
	}
	return target && target->kind == BTO_AST_CONST && !bto_ast_per_instance(target);
}

SKD_INLINE SKDBool bto_ast_is_texel(const BTOASTNode* node) {
	const SKDType* const image = node->kind == BTO_AST_INDEX
		? skd_type_nonref(bto_ast_child(node, 0)->resolved)
		: SKD_NULLPTR;
	return image && image->kind == SKD_TYPE_KIND_IMAGE && !skd_type_is_layered(image);
}

SKD_INLINE SKDBool bto_ast_is_sample(const BTOASTNode* node) {
	const BTOASTNode* const texel = node->kind == BTO_AST_INDEX
		? bto_ast_child(node, 0)
		: SKD_NULLPTR;
	return texel && bto_ast_is_texel(texel)
	    && skd_type_is_multisampled(skd_type_nonref(bto_ast_child(texel, 0)->resolved));
}

SKD_INLINE SKDBool bto_ast_is_placeholder(const BTOASTNode* binding) {
	return skd_string_equal(bto_ast_ref(binding)->name, SKD_STRING("_"));
}

SKD_INLINE SKDLength bto_ast_count_pattern(const BTOASTNode* pattern) {
	const SKDLength count = pattern->count;
	return count - (count != 0 && bto_ast_child(pattern, count - 1)->kind == BTO_AST_SPREAD);
}

SKD_INLINE SKDUint64 bto_ast_bit_width(const BTOASTNode* field) {
	return *skd_slice_data(bto_ast_child(field, 1)->constant->values);
}

SKD_INLINE SKDUint64 bto_ast_bit_mask(const BTOASTNode* field) {
	const SKDUint64 width = bto_ast_bit_width(field);
	return width == 64 ? ~(SKDUint64)0 : ((SKDUint64)1 << width) - 1;
}

SKD_INLINE SKDBool bto_ast_is_for_in(const BTOASTNode* loop) {
	const BTOASTNode* const init = bto_ast_child(loop, 0);
	return init && init->kind == BTO_AST_DECL;
}

SKD_INLINE SKDBool bto_ast_is_for_in_keys(const BTOASTNode* loop) {
	const SKDType* const type = bto_ast_child(loop, 1)->resolved;
	return type->kind == SKD_TYPE_KIND_ENUM || type->kind == SKD_TYPE_KIND_DOMAIN;
}

SKD_INLINE BTOASTNodes bto_ast_attrs(const BTOASTNode* node) {
	const SKDUint8 cls = BTO_AST_KINDS[node->kind].cls;
	const BTOASTNode* const attrs = cls == BTO_AST_CLASS_DECL
		? bto_ast_decl(node)->attrs
		: (cls == BTO_AST_CLASS_STMT ? bto_ast_stmt(node)->attrs : SKD_NULLPTR);
	const BTOASTNodes none = { SKD_NULLPTR, 0 };
	return attrs ? bto_ast_children(attrs) : none;
}

SKD_INLINE SKDIRBind bto_ast_bind(const BTOASTNode* field) {
	return BTO_AST_KINDS[field->kind].cls == BTO_AST_CLASS_DECL
		? (SKDIRBind)bto_ast_decl(field)->bind
		: SKD_IR_BIND_NONE;
}

SKD_INLINE SKDUint8 bto_ast_stage(const BTOASTNode* fn) {
	return BTO_AST_KINDS[fn->kind].cls == BTO_AST_CLASS_DECL
		? bto_ast_decl(fn)->stage
		: (SKDUint8)SKD_IR_STAGE_NONE;
}

#define BTO_AST_SCOPE(fn)  ((SKDUint8)(bto_ast_ref(fn)->index & 0xffu))
#define BTO_AST_STAGES(fn) ((SKDUint8)(bto_ast_ref(fn)->index >> 8))
#define BTO_AST_TAG(scope, stages) ((SKDUint32)(scope) | (SKDUint32)(stages) << 8)

struct BTOAST {
	SKDArena                                      arena;    // backed by the context's system allocator
	SKDTypeTable                                  types;    // backed by BTOAST::arena
	SKDString                                     name;     // file name
	SKDString                                     path;     // resolved file path
	SKDString                                     module;   // module name from 'module foo;', or empty
	SKDString                                     source;
	SKDLines                                      lines;    // backed by BTOAST::arena
	SKDDigest                                     hash;
	BTOASTNode*                                   root;
	BTOASTNodes                                   imported; // nodes made by sema for exports of the imports
	SKDIRNames                                    imports;  // imported module names, backed by BTOAST::arena
	SKDMap(const BTOASTNode*, const BTOASTNode**) provided; // with-providers per call, backed by BTOAST::arena
	SKDBool                                       failed;
};

SKD_API void bto_ast_mark_attrs(BTOASTNode* node);
SKD_API SKDUint64 bto_ast_literal_value(const BTOASTNode* node, const SKDType* type,
                                        SKDBool negate);
SKD_API const BTOASTNode* bto_ast_attr(const BTOASTNode* node, BTOAttr id);
SKD_API SKDLength bto_ast_count_items(const BTOASTNode* list, SKDLength first);
SKD_API BTOASTPart bto_ast_part_first(const BTOASTNode* list, SKDLength first);
SKD_API BTOASTPart bto_ast_arg_first(const BTOASTNode* call);
SKD_API void bto_ast_part_next(const BTOASTNode* list, BTOASTPart* part);
SKD_API BTOASTPart bto_ast_find_part(const BTOASTNode* list, SKDLength first, SKDLength slot);
SKD_API BTOASTPart bto_ast_find_arg(const BTOASTNode* call, SKDLength slot);
SKD_API SKDBool bto_ast_find_arg_value(const BTOASTNode* list, SKDLength first, SKDLength slot,
                                       const BTOASTNode** from, SKDUint64* value);

SKD_API SKDUint8 bto_ast_math(const BTOASTNode* node, SKDUint8 otherwise);
SKD_API BTOASTNode* bto_ast_body(const BTOASTNode* fn);
SKD_API BTOASTNode* bto_ast_with(const BTOASTNode* fn);
SKD_API BTOASTNode* bto_ast_requires(const BTOASTNode* fn);
SKD_API BTOASTNode* bto_ast_params(const BTOASTNode* structure);
SKD_API BTOASTNode* bto_ast_generics(const BTOASTNode* fn);
SKD_API SKDLength bto_ast_param_count(const BTOASTNode* fn);

SKD_API const BTOASTNode* bto_ast_struct_of(const BTOASTNode* type);
SKD_API SKDBool bto_ast_is_type(const BTOASTNode* node);
SKD_API const BTOASTNode* bto_ast_chosen(const BTOASTNode* node);
SKD_API SKDBool bto_ast_has_const_params(const BTOASTNode* fn);
SKD_API SKDUint8 bto_ast_scope(const BTOASTNode* node);
SKD_API SKDBool bto_ast_endless(const BTOASTNode* loop);
SKD_API SKDBool bto_ast_declared(const BTOASTNode* node, SKDSpace space);

SKD_INLINE SKDBool bto_ast_primitive(const BTOASTNode* fn) {
	return bto_ast_attr(fn, BTO_ATTR_OPCODE) || bto_ast_attr(fn, BTO_ATTR_INTRINSIC);
}

SKD_INLINE SKDUint32 bto_ast_opcode(const BTOASTNode* fn) {
	return fn->constant && bto_ast_attr(fn, BTO_ATTR_OPCODE)
		? (SKDUint32)*skd_slice_data(fn->constant->values)
		: 0;
}

SKD_INLINE BTOASTNodes bto_ast_fields(const BTOASTNode* structure) {
	const BTOASTNode* const fields = bto_ast_expr(structure)->target;
	if (fields) {
		return bto_ast_children(fields);
	}
	return skd_agg(BTOASTNodes){ bto_ast_slots(structure), bto_ast_param_count(structure) };
}

SKD_API void bto_ast_init(BTOAST* ast, SKDContext* ctx);
SKD_API SKDBool bto_ast_new(SKDContext* ctx, BTOAST* ast, BTOASTKind kind, SKDLocation loc,
                            BTOASTNode* const* children, SKDLength count, SKDLength spare,
                            BTOASTNode** result);
SKD_API void bto_ast_provide(BTOAST* ast, SKDContext* ctx, const BTOASTNode* call,
                             const BTOASTNode* const* providers, SKDLength count);
SKD_API const BTOASTNode* const* bto_ast_providers(const BTOAST* ast, const BTOASTNode* call);
SKD_API void bto_ast_fini(BTOAST* ast);

// Syntax-only parse into an uninitialized 'ast' without running semantic analysis.
SKD_API SKDStatus bto_parse_syntax(SKDString name, SKDString source, BTOAST* ast, SKDContext* ctx);

SKD_API void bto_ast_print(SKDStream* stream, const BTOAST* ast);
SKD_API SKDDiagnostic bto_ast_diagnostic(const BTOAST* ast, SKDStatus status, SKDLocation loc);
SKDDiagnostic bto_ast_locate(const void* udata, SKDLocation at);
SKD_API SKDDiagnostic bto_ast_attach(const BTOAST* ast, SKDStatus status, SKDLocation loc,
                                     SKDDiagnosticKind kind);
SKD_API SKDBool bto_parse_is(BTOTokenKind kind, BTOTokenFlag flag);
SKD_API const BTOASTNode* bto_ast_find(const BTOASTNode* node, SKDLocation offset);

SKD_EXTERN_C_END

#endif
