#include "bto_parse.h"
#include "bto_config.h"
#include "skd_context.h"
#include "skd_fmt.h"
#include "skd_ir.h"
#include "skd_math.h"
#include "skd_system.h"
#include "skd_stream.h"

typedef struct BTOParser BTOParser;
typedef SKDVec(BTOASTNode*) BTOParseList;
typedef void (*BTOParseRule)(BTOParser* parser, BTOASTNode** node);

struct BTOParser {
	SKDContext*                          ctx;
	SKDStatus                            status;
	BTOAST*                              ast;
	BTOLexer                             lexer;
	SKDArray(BTOToken, BTO_PARSE_TOKENS) tokens;
	SKDLength                            next;
	BTOToken                             token; // reads as the end of the input while the parser unwinds
	BTOToken                             held;  // the real token while the parser unwinds
	SKDUint32                            depth;
	SKDUint32                            peak;
	SKDLength                            open;
	SKDBool                              header;
	SKDBool                              unwinding;
	SKDLocation                          last;
};

static void bto_parse_expr(BTOParser* parser, BTOASTNode** expr);
static void bto_parse_type(BTOParser* parser, BTOASTNode** type);
static void bto_parse_field(BTOParser* parser, BTOASTNode** field);
static void bto_parse_unary(BTOParser* parser, BTOASTNode** unary);
static void bto_parse_postfix(BTOParser* parser, BTOASTNode** expr);
static void bto_parse_access(BTOParser* parser, BTOASTNode** expr);
static void bto_parse_block(BTOParser* parser, BTOASTNode** block);
static BTOASTNode* bto_parse_generic_args(BTOParser* parser, BTOASTKind kind, BTOToken name);
static BTOASTNode* bto_parse_instance(BTOParser* parser, BTOASTNode* callee, SKDLocation loc);
static void bto_parse_function(BTOParser* parser, BTOASTNode** fn);

const BTOASTKindRow BTO_AST_KINDS[] = {
#define BTO(name, text, cls, subjects, items) \
	{ SKD_STRING_INIT(text), BTO_AST_CLASS_##cls, subjects, BTO_AST_##items },
#include "tab/ast.inl"
};

SKDBool bto_parse_is(BTOTokenKind kind, BTOTokenFlag flag) {
	return (bto_token_row(kind)->flags & flag) != 0;
}

static const SKDString BTO_AST_ATTR_NAMES[] = {
#define BTO(name, text, ...) SKD_STRING_INIT(text),
#include "tab/attribute.inl"
};

const SKDString BTO_AST_CHANNELS[] = {
	SKD_STRING_INIT("NONE"), SKD_STRING_INIT("R"), SKD_STRING_INIT("RG"),
	SKD_STRING_INIT("RGBA"), SKD_STRING_INIT("R11G11B10"), SKD_STRING_INIT("RGB10A2")
};

const SKDString BTO_AST_ENCODINGS[] = {
	SKD_STRING_INIT("F32"), SKD_STRING_INIT("F16"), SKD_STRING_INIT("I32"),
	SKD_STRING_INIT("I16"), SKD_STRING_INIT("I8"), SKD_STRING_INIT("U32"),
	SKD_STRING_INIT("U16"), SKD_STRING_INIT("U8"), SKD_STRING_INIT("UNORM16"),
	SKD_STRING_INIT("UNORM8"), SKD_STRING_INIT("SNORM16"), SKD_STRING_INIT("SNORM8")
};

SKD_STATIC_ASSERT(SKD_COUNTOF(BTO_AST_CHANNELS) == BTO_CHANNELS_COUNT, BTOChannels);
SKD_STATIC_ASSERT(SKD_COUNTOF(BTO_AST_ENCODINGS) == BTO_ENCODING_COUNT, BTOEncoding);

SKDIRFormat bto_ast_image_format(BTOChannels channels, BTOEncoding encoding, SKDScalarKind texel) {
	static const SKDUint8 TABLE[3][BTO_ENCODING_COUNT] = {
		{
			SKD_IR_FORMAT_R_F32, SKD_IR_FORMAT_R_F16, SKD_IR_FORMAT_R_I32, SKD_IR_FORMAT_R_I16,
			SKD_IR_FORMAT_R_I8, SKD_IR_FORMAT_R_U32, SKD_IR_FORMAT_R_U16, SKD_IR_FORMAT_R_U8,
			SKD_IR_FORMAT_R_UNORM16, SKD_IR_FORMAT_R_UNORM8, SKD_IR_FORMAT_R_SNORM16,
			SKD_IR_FORMAT_R_SNORM8
		},
		{
			SKD_IR_FORMAT_RG_F32, SKD_IR_FORMAT_RG_F16, SKD_IR_FORMAT_RG_I32, SKD_IR_FORMAT_RG_I16,
			SKD_IR_FORMAT_RG_I8, SKD_IR_FORMAT_RG_U32, SKD_IR_FORMAT_RG_U16, SKD_IR_FORMAT_RG_U8,
			SKD_IR_FORMAT_RG_UNORM16, SKD_IR_FORMAT_RG_UNORM8, SKD_IR_FORMAT_RG_SNORM16,
			SKD_IR_FORMAT_RG_SNORM8
		},
		{
			SKD_IR_FORMAT_RGBA_F32, SKD_IR_FORMAT_RGBA_F16, SKD_IR_FORMAT_RGBA_I32,
			SKD_IR_FORMAT_RGBA_I16, SKD_IR_FORMAT_RGBA_I8, SKD_IR_FORMAT_RGBA_U32,
			SKD_IR_FORMAT_RGBA_U16, SKD_IR_FORMAT_RGBA_U8, SKD_IR_FORMAT_RGBA_UNORM16,
			SKD_IR_FORMAT_RGBA_UNORM8, SKD_IR_FORMAT_RGBA_SNORM16, SKD_IR_FORMAT_RGBA_SNORM8
		}
	};
	if (channels == BTO_CHANNELS_NONE) {
		return SKD_IR_FORMAT_NONE;
	} else if (channels == BTO_CHANNELS_R11G11B10) {
		return texel == SKD_SCALAR_KIND_FLOAT ? SKD_IR_FORMAT_R11G11B10 : SKD_IR_FORMAT_COUNT;
	} else if (channels == BTO_CHANNELS_RGB10A2) {
		if (texel == SKD_SCALAR_KIND_FLOAT) {
			return SKD_IR_FORMAT_RGB10A2;
		}
		return texel == SKD_SCALAR_KIND_UINT ? SKD_IR_FORMAT_RGB10A2UI : SKD_IR_FORMAT_COUNT;
	} else if (channels < BTO_CHANNELS_R || channels > BTO_CHANNELS_RGBA
	        || encoding >= BTO_ENCODING_COUNT)
	{
		return SKD_IR_FORMAT_COUNT;
	}
	const SKDIRFormat format = (SKDIRFormat)TABLE[channels - BTO_CHANNELS_R][encoding];
	return skd_ir_format_row(format)->kind == texel ? format : SKD_IR_FORMAT_COUNT;
}

SKD_STATIC_ASSERT(BTO_ATTR_BUILTINS + SKD_IR_BUILTIN_COUNT <= BTO_ATTR_UNKNOWN, BTOAttr);

static BTOAttr bto_ast_attr_id(SKDString name, SKDIRBind* kind) {
	const SKDLength row =
		skd_string_search(BTO_AST_ATTR_NAMES, BTO_ATTR_BUILTINS, sizeof(SKDString), name);
	SKDIRBuiltin builtin = SKD_IR_BUILTIN_POSITION;
	const SKDBool bound = skd_ir_bind_find(name, kind, &builtin);
	return row != BTO_ATTR_BUILTINS
		? (BTOAttr)row
		: (bound ? (BTOAttr)(BTO_ATTR_BUILTINS + builtin) : BTO_ATTR_UNKNOWN);
}

static SKDUint8 bto_ast_stage_of(const BTOASTNode* fn) {
	const BTOASTNode* const attr = bto_ast_attr(fn, BTO_ATTR_STAGE);
	const BTOASTNode* const name = attr && attr->count == 1 ? bto_ast_child(attr, 0) : SKD_NULLPTR;
	SKDIRStage stage = SKD_IR_STAGE_NONE;
	if (!attr) {
		return SKD_IR_STAGE_NONE;
	} else if (!name || name->kind != BTO_AST_SELECTOR) {
		return SKD_IR_STAGE_COUNT;
	}
	return skd_ir_stage_find(bto_ast_ref(name)->name, &stage) ? stage : SKD_IR_STAGE_COUNT;
}

SKDUint64 bto_ast_literal_value(const BTOASTNode* node, const SKDType* type, SKDBool negate) {
	const BTOASTLiteral* const literal = bto_ast_literal(node);
	const SKDScalarType scalar = skd_type_scalar_of(type);
	const SKDUint64 sign = (SKDUint64)negate << SKD_F32_SIGN;
	const SKDUint64 integer = node->op == BTO_TOKEN_LIT_FLOAT ? literal->truncated : literal->integer;
	if (node->op != BTO_TOKEN_LIT_FLOAT && node->op != BTO_TOKEN_LIT_INT) {
		return node->op == BTO_TOKEN_TRUE;
	} else if (type->kind == SKD_TYPE_KIND_PARAM && skd_const_floating(type)) {
		return skd_const_pack(literal->single ^ sign, literal->half ^ sign);
	} else if (type->kind == SKD_TYPE_KIND_PARAM) {
		return negate ? 0 - literal->integer : literal->integer;
	} else if (scalar.kind == SKD_SCALAR_KIND_FLOAT) {
		return (scalar.bits == 16 ? literal->half : literal->single) ^ sign;
	}
	return skd_const_normalize(type, negate ? 0 - integer : integer);
}

void bto_ast_mark_attrs(BTOASTNode* node) {
	const SKDBool decl = BTO_AST_KINDS[node->kind].cls == BTO_AST_CLASS_DECL;
	const BTOASTNodes attrs = bto_ast_attrs(node);
	SKDUint64 attributes = 0;
	for skd_slice_enumerate(i, attrs) {
		BTOASTNode* const elem = skd_slice_load(attrs, i);
		SKDIRBind kind = SKD_IR_BIND_NONE;
		if (elem->kind != BTO_AST_ATTR) {
			continue;
		}
		const BTOAttr id = bto_ast_attr_id(bto_ast_text(elem), &kind);
		bto_ast_ref(elem)->index = id;
		attributes |= (SKDUint64)1 << id;
		if (!decl || kind == SKD_IR_BIND_NONE) {
			continue;
		} else if (bto_ast_decl(node)->bind == SKD_IR_BIND_NONE) {
			bto_ast_decl(node)->bind = (SKDUint8)kind;
			bto_ast_decl(node)->binding = (SKDUint8)id;
		} else if (bto_ast_decl(node)->second == 0) {
			bto_ast_decl(node)->second = (SKDUint32)i + 1;
		}
	}
	if (decl) {
		bto_ast_decl(node)->attributes = attributes;
		bto_ast_decl(node)->stage = bto_ast_stage_of(node);
	}
}

const BTOASTNode* bto_ast_attr(const BTOASTNode* node, BTOAttr id) {
	const SKDBool decl = BTO_AST_KINDS[node->kind].cls == BTO_AST_CLASS_DECL;
	if (decl && (bto_ast_decl(node)->attributes >> id & 1u) == 0) {
		return SKD_NULLPTR;
	}
	for skd_slice_each(BTOASTNode* const, elem, bto_ast_attrs(node)) {
		if ((*elem)->kind == BTO_AST_ATTR && bto_ast_ref(*elem)->index == (SKDUint32)id) {
			return *elem;
		}
	}
	return SKD_NULLPTR;
}

SKDLength bto_ast_count_items(const BTOASTNode* list, SKDLength first) {
	SKDLength n_items = 0;
	for (SKDLength n = list->count, i = first; i < n; i++) {
		n_items += bto_ast_count_parts(bto_ast_child(list, i));
	}
	return n_items;
}

static void bto_ast_part_seek(const BTOASTNode* list, BTOASTPart* part) {
	for (; part->child < list->count; part->child++, part->part = 0, part->offset = 0) {
		BTOASTNode* const item = bto_ast_child(list, part->child);
		if (part->part < bto_ast_count_parts(item)) {
			part->item = item;
			part->type = bto_ast_part_type(item, part->part);
			return;
		}
	}
	part->item = SKD_NULLPTR;
}

BTOASTPart bto_ast_part_first(const BTOASTNode* list, SKDLength first) {
	BTOASTPart part = { SKD_NULLPTR, SKD_NULLPTR, first, 0, 0, 0 };
	bto_ast_part_seek(list, &part);
	return part;
}

BTOASTPart bto_ast_arg_first(const BTOASTNode* call) {
	const BTOASTNode* const callee = bto_ast_child(call, 0);
	if (callee->kind != BTO_AST_FIELD_EXPR) {
		return bto_ast_part_first(call, 1);
	}
	BTOASTNode* const receiver = bto_ast_child(callee, 0);
	const BTOASTPart part = { receiver, receiver->resolved, 0, 0, 0, 0 };
	return part;
}

void bto_ast_part_next(const BTOASTNode* list, BTOASTPart* part) {
	part->offset += part->item->kind == BTO_AST_SPREAD ? skd_const_count(part->type) : 0;
	part->part++;
	part->slot++;
	bto_ast_part_seek(list, part);
}

static BTOASTPart bto_ast_part_at(const BTOASTNode* list, BTOASTPart part, SKDLength slot) {
	while (part.item && part.slot < slot) {
		bto_ast_part_next(list, &part);
	}
	return part;
}

BTOASTPart bto_ast_find_part(const BTOASTNode* list, SKDLength first, SKDLength slot) {
	return bto_ast_part_at(list, bto_ast_part_first(list, first), slot);
}

BTOASTPart bto_ast_find_arg(const BTOASTNode* call, SKDLength slot) {
	return bto_ast_part_at(call, bto_ast_arg_first(call), slot);
}

SKDBool bto_ast_find_arg_value(const BTOASTNode* list, SKDLength first, SKDLength slot,
                               const BTOASTNode** from, SKDUint64* value)
{
	const BTOASTPart part = bto_ast_find_part(list, first, slot);
	const SKDUint64* const values = part.item ? bto_ast_part_values(&part) : SKD_NULLPTR;
	*from = part.item;
	*value = values ? *values : 0;
	return values;
}

SKDUint8 bto_ast_math(const BTOASTNode* node, SKDUint8 otherwise) {
	const BTOASTNode* const attr = bto_ast_attr(node, BTO_ATTR_MATH);
	SKDUint8 fast = 0;
	if (!attr) {
		return otherwise;
	}
	for bto_ast_each_part(it, attr, 0) {
		const SKDUint64* const values = bto_ast_part_values(&it);
		fast |= 1u << (values ? *values : 0);
	}
	return fast;
}

static const BTOASTKind BTO_AST_TRAILERS[] = {
	BTO_AST_BLOCK, BTO_AST_REQUIRES, BTO_AST_WITH, BTO_AST_GENERICS, BTO_AST_PARAMS
};

static SKDLength bto_ast_before(const BTOASTNode* node, SKDLength n) {
	SKDLength at = node->count;
	for (SKDLength i = 0; i < n && at != 0; i++) {
		at -= bto_ast_child(node, at - 1)->kind == BTO_AST_TRAILERS[i];
	}
	return at;
}

static BTOASTNode* bto_ast_trailer(const BTOASTNode* node, SKDLength i) {
	const SKDLength at = bto_ast_before(node, i);
	BTOASTNode* const last = at != 0 ? bto_ast_child(node, at - 1) : SKD_NULLPTR;
	return last && last->kind == BTO_AST_TRAILERS[i] ? last : SKD_NULLPTR;
}

BTOASTNode* bto_ast_body(const BTOASTNode* fn) {
	return bto_ast_trailer(fn, 0);
}

BTOASTNode* bto_ast_requires(const BTOASTNode* fn) {
	return bto_ast_trailer(fn, 1);
}

BTOASTNode* bto_ast_with(const BTOASTNode* fn) {
	return bto_ast_trailer(fn, 2);
}

BTOASTNode* bto_ast_generics(const BTOASTNode* fn) {
	return bto_ast_trailer(fn, 3);
}

BTOASTNode* bto_ast_params(const BTOASTNode* structure) {
	return bto_ast_trailer(structure, 4);
}

SKDLength bto_ast_param_count(const BTOASTNode* fn) {
	return bto_ast_before(fn, SKD_COUNTOF(BTO_AST_TRAILERS));
}

SKDBool bto_ast_is_type(const BTOASTNode* node) {
	return node && !bto_ast_is_feature(node)
	    && (node->kind == BTO_AST_ENUM || node->kind == BTO_AST_DOMAIN
	     || node->kind == BTO_AST_STRUCT || node->kind == BTO_AST_ALIAS);
}

const BTOASTNode* bto_ast_struct_of(const BTOASTNode* type) {
	while (type && type->kind == BTO_AST_TYPE_NAME && bto_ast_expr(type)->target) {
		const BTOASTNode* const target = bto_ast_expr(type)->target;
		if (target->kind == BTO_AST_STRUCT) {
			return target;
		} else if (target->kind != BTO_AST_ALIAS) {
			return SKD_NULLPTR;
		}
		type = bto_ast_expr(target)->type;
	}
	return SKD_NULLPTR;
}

SKDBool bto_ast_declared(const BTOASTNode* node, SKDSpace space) {
	const BTOASTNode* const type = node && node->kind == BTO_AST_DECL
		? bto_ast_expr(node)->type
		: SKD_NULLPTR;
	return type && type->kind == BTO_AST_TYPE_SPACE && bto_ast_ref(type)->index == space + 1u;
}

SKDUint8 bto_ast_scope(const BTOASTNode* node) {
	switch (node->op) {
	case BTO_TOKEN_WORKGROUP: return SKD_IR_SCOPE_WORKGROUP;
	case BTO_TOKEN_THREAD:    return SKD_IR_SCOPE_THREAD;
	default:                  return SKD_IR_SCOPE_SIMDGROUP;
	}
}

SKDBool bto_ast_endless(const BTOASTNode* loop) {
	const BTOASTNode* const condition = bto_ast_child(loop, 1);
	return !bto_ast_is_for_in(loop)
	    && (!condition || (condition->constant && *skd_slice_data(condition->constant->values) != 0));
}

SKDBool bto_ast_has_const_params(const BTOASTNode* fn) {
	const SKDType* const type = fn->resolved;
	return skd_type_has_consts(type)
	    && !bto_ast_primitive(fn);
}

const BTOASTNode* bto_ast_chosen(const BTOASTNode* node) {
	while (node && node->kind == BTO_AST_CONST_IF && bto_ast_stmt(node)->target != node) {
		node = bto_ast_stmt(node)->target;
	}
	return node;
}

void bto_ast_init(BTOAST* ast, SKDContext* ctx) {
	const SKDAllocator* const allocator = &ast->arena.allocator;
	skd_memory_fill(ast, 0, sizeof *ast);
	skd_arena_init(&ast->arena, ctx->system->allocator, 0);
	skd_type_table_init(&ast->types, allocator, skd_acquire_seed(ctx));
}

void bto_ast_provide(BTOAST* ast, SKDContext* ctx, const BTOASTNode* call,
                     const BTOASTNode* const* providers, SKDLength count)
{
	const BTOASTNode** const copy =
		SKD_ALLOC_ARRAY(ctx, &ast->arena.allocator, const BTOASTNode*, count, false);
	skd_memory_copy(copy, providers, sizeof *copy * count);
	SKDUint32 found = 0;
	if (skd_map_find(skd_pointer, &ast->provided, call, &found)) {
		ast->provided.values[found] = copy;
	} else {
		skd_map_insert(ctx, skd_pointer, &ast->provided, call, copy);
	}
}

const BTOASTNode* const* bto_ast_providers(const BTOAST* ast, const BTOASTNode* call) {
	SKDUint32 found = 0;
	return skd_map_find(skd_pointer, &ast->provided, call, &found)
		? ast->provided.values[found]
		: SKD_NULLPTR;
}

SKDBool bto_ast_new(SKDContext* ctx, BTOAST* ast, BTOASTKind kind, SKDLocation loc,
                    BTOASTNode* const* children, SKDLength count, SKDLength spare,
                    BTOASTNode** result)
{
	const SKDLength size = BTO_AST_SIZES[BTO_AST_KINDS[kind].cls];
	const SKDLength bytes = size + sizeof(BTOASTNode*) * (count + spare);
	const SKDLength align = SKD_ALIGNOF(BTOASTDecl);
	BTOASTNode* const node = (BTOASTNode*)skd_alloc(ctx, &ast->arena.allocator, bytes, align, true);
	*result = node;
	if (!node) {
		return false;
	}
	node->kind = kind;
	node->count = count;
	node->location[0] = loc;
	node->location[1] = loc;
	node->resolved = &SKD_TYPE_UNRESOLVED;
	skd_memory_copy(bto_ast_slots(node), children, sizeof *children * count);
	return true;
}

void bto_ast_fini(BTOAST* ast) {
	skd_arena_fini(&ast->arena);
	ast->root = SKD_NULLPTR;
}

// Syntax errors unwind to the innermost list. During unwind, the current token is masked as EOF
// so intermediate rules terminate cleanly without advancing the lexer. The list then restores the
// real token, skips to recovery point, and inserts a poison node containing any partial parse data.
static void bto_parse_unwind(BTOParser* parser) {
	if (!parser->unwinding) {
		parser->held = parser->token;
		parser->token.kind = BTO_TOKEN_EOF;
		parser->unwinding = true;
	}
	parser->status = SKD_STATUS_PARSE;
}

#define bto_parse_error_at(parser, loc, ...) \
	((parser)->status = SKD_STATUS_PARSE, (parser)->unwinding ? (void)0 : skd_report((parser)->ctx, \
		bto_ast_diagnostic((parser)->ast, SKD_STATUS_PARSE, (loc)), __VA_ARGS__))

#define bto_parse_attach_at(parser, loc, kind, ...) \
	((parser)->unwinding ? (void)0 : skd_report((parser)->ctx, \
		bto_ast_attach((parser)->ast, SKD_STATUS_PARSE, (loc), (kind)), __VA_ARGS__))

#define bto_parse_fail_at(parser, loc, ...) \
	(bto_parse_error_at((parser), (loc), __VA_ARGS__), bto_parse_unwind(parser))

#define bto_parse_fail(parser, ...) \
	bto_parse_fail_at((parser), (parser)->token.location, __VA_ARGS__)

#define bto_parse_check_most(parser, node, count, most, message) \
	((count) <= (most) \
		? (void)0 \
		: bto_parse_fail_at((parser), (node)->location[0], (message), (SKDUint32)(most)))
#define bto_parse_check_limit(parser, node, count, message) \
	bto_parse_check_most((parser), (node), (count), SKD_IR_LIMIT - 1, (message))

static void bto_parse_advance(BTOParser* parser) {
	BTOToken* const token = &parser->token;
	if (parser->unwinding) {
		return;
	}
	parser->open += bto_parse_is(token->kind, BTO_TOKEN_FLAG_OPENS);
	parser->open -= bto_parse_is(token->kind, BTO_TOKEN_FLAG_CLOSES);
	parser->last = token->location + (SKDLocation)skd_string_length(token->text);
	if (parser->next == skd_array_length(parser->tokens)) {
		BTOToken* const tokens = skd_array_begin(parser->tokens);
		const SKDLength count = skd_array_capacity(parser->tokens);
		skd_array_resize(parser->tokens, bto_lex_tokens(&parser->lexer, tokens, count));
		parser->next = 0;
	}
	*token = skd_array_load(parser->tokens, parser->next++);
	if (token->kind == BTO_TOKEN_ERROR) {
		const SKDDiagnostic diag = bto_ast_diagnostic(parser->ast, SKD_STATUS_LEX, token->location);
		skd_report(parser->ctx, diag, "{}", token->as.error);
		token->as.doc = skd_string_make(SKD_NULLPTR, 0);
	}
}

static void bto_parse_end(const BTOParser* parser, BTOASTNode* node) {
	if (node->location[1] == node->location[0] && parser->last > node->location[0]) {
		node->location[1] = parser->last;
	}
}

// Every recursive cycle in the parser must pass through bto_parse_descend (via BTO_PARSE_GUARDED)
// or bto_parse_link, and every AST-wrapping loop must call bto_parse_link or bto_parse_descend.
// tools/depth.py checks this on bto_parse.c.
static void bto_parse_descend(BTOParser* parser) {
	if (parser->depth >= SKD_DEPTH) {
		bto_parse_fail(parser, "stack overflow");
	} else {
		parser->depth++;
		parser->peak = SKD_MAX(parser->depth, parser->peak);
	}
}

static void bto_parse_link(BTOParser* parser, SKDUint32 depth) {
	if (parser->peak >= SKD_DEPTH) {
		bto_parse_fail(parser, "stack overflow");
	} else {
		parser->depth = depth + 1;
		parser->peak++;
	}
}

static void bto_parse_merge(BTOParser* parser, SKDUint32 depth, SKDUint32 peak) {
	parser->depth = depth;
	parser->peak = SKD_MAX(peak, parser->peak);
}

#define BTO_PARSE_GUARDED(rule, body) \
	static void bto_parse_##rule(BTOParser* parser, BTOASTNode** node) { \
		const SKDUint32 depth = parser->depth; \
		bto_parse_descend(parser); \
		body; \
		parser->depth = depth; \
		bto_parse_end(parser, *node); \
	}

#define bto_parse_fail_unexpected(parser, what, quote) \
	bto_parse_fail_unexpected_((parser), SKD_STRING(what), (quote), (parser)->token.location)

static SKDLocation bto_parse_locate_missing(const BTOParser* parser) {
	const SKDLocation length = parser->token.location - parser->last;
	const SKDString gap = skd_string_slice(parser->ast->source, parser->last, length);
	return skd_string_index(gap, '\n') < skd_string_length(gap)
		? parser->last
		: parser->token.location;
}

static void bto_parse_report(BTOParser* parser, SKDString what, SKDBool quote, SKDLocation at) {
	SKDContext* const ctx = parser->ctx;
	const BTOToken* const token = &parser->token;
	const SKDString mark = skd_string_make((SKDUint8*)"'", quote ? 1 : 0);
	const SKDString name = bto_token_row(token->kind)->text;
	const SKDDiagnostic diag = bto_ast_diagnostic(parser->ast, SKD_STATUS_PARSE, at);
	parser->status = SKD_STATUS_PARSE;
	if (token->kind == BTO_TOKEN_ERROR || parser->unwinding) {
		return;
	} else if (token->kind == BTO_TOKEN_EOF) {
		skd_report(ctx, diag, "expected {}{}{} but found {}", mark, what, mark, name);
	} else if (bto_parse_is(token->kind, BTO_TOKEN_FLAG_SYMBOLIC)) {
		skd_report(ctx, diag, "expected {}{}{} but found '{}'", mark, what, mark, token->text);
	} else {
		skd_report(ctx, diag, "expected {}{}{} but found {} '{}'", mark, what, mark, name, token->text);
	}
}

static void bto_parse_fail_unexpected_(BTOParser* parser, SKDString what, SKDBool quote,
                                       SKDLocation at)
{
	bto_parse_report(parser, what, quote, at);
	bto_parse_unwind(parser);
}

static SKDBool bto_parse_accept(BTOParser* parser, BTOTokenKind kind) {
	return parser->token.kind == kind && (bto_parse_advance(parser), true);
}

static void bto_parse_expect(BTOParser* parser, BTOTokenKind kind) {
	if (bto_parse_accept(parser, kind)) {
		return;
	}
	const SKDString name = bto_token_row(kind)->text;
	const SKDBool quote = bto_parse_is(kind, BTO_TOKEN_FLAG_SYMBOLIC);
	const SKDLocation at = kind == BTO_TOKEN_SEMI
		? bto_parse_locate_missing(parser)
		: parser->token.location;
	bto_parse_fail_unexpected_(parser, name, quote, at);
}

static BTOASTNode* bto_parse_node(BTOParser* parser, BTOASTKind kind, SKDLocation loc,
                                  BTOASTNode* const* children, SKDLength count, SKDLength spare)
{
	BTOASTNode* node = SKD_NULLPTR;
	bto_ast_new(parser->ctx, parser->ast, kind, loc, children, count, spare, &node);
	return node;
}

static BTOASTNode* bto_parse_make_node_at(BTOParser* parser, BTOASTKind kind, SKDLocation loc) {
	return bto_parse_node(parser, kind, loc, SKD_NULLPTR, 0, 0);
}

static BTOASTNode* bto_parse_make_node(BTOParser* parser, BTOASTKind kind) {
	return bto_parse_make_node_at(parser, kind, parser->token.location);
}

static BTOASTNode* bto_parse_poison_at(BTOParser* parser, BTOASTKind kind, SKDLocation loc) {
	BTOASTNode* const poison = bto_parse_make_node_at(parser, kind, loc);
	parser->ast->failed = true;
	poison->resolved = &SKD_TYPE_POISON;
	if (kind == BTO_AST_POISON_DECL) {
		BTOASTNode* const type = bto_parse_make_node_at(parser, BTO_AST_POISON_TYPE, loc);
		type->resolved = &SKD_TYPE_POISON;
		bto_ast_expr(poison)->type = type;
	}
	return poison;
}

// Report an unexpected token where a node was wanted and make the node poison of 'kind'.
#define bto_parse_poison(parser, kind, what, node) \
	bto_parse_poison_((parser), BTO_AST_##kind, SKD_STRING(what), (node))

static void bto_parse_poison_(BTOParser* parser, BTOASTKind kind, SKDString what, BTOASTNode** node)
{
	*node = bto_parse_poison_at(parser, kind, parser->token.location);
	bto_parse_fail_unexpected_(parser, what, false, parser->token.location);
}

static BTOASTNode* bto_parse_keyword(BTOParser* parser, BTOASTKind kind) {
	BTOASTNode* const node = bto_parse_make_node(parser, kind);
	bto_parse_advance(parser);
	return node;
}

// Make a node of 'kind' with the name of the current token.
static BTOASTNode* bto_parse_word(BTOParser* parser, BTOASTKind kind) {
	const SKDString name = parser->token.text;
	BTOASTNode* const node = bto_parse_keyword(parser, kind);
	bto_ast_ref(node)->name = name;
	return node;
}

static void bto_parse_append(BTOASTNode* node, BTOASTNode* child) {
	if (child) {
		bto_ast_slots(node)[node->count++] = child;
	}
}

static BTOASTNode* bto_parse_wrap(BTOParser* parser, BTOASTKind kind, SKDLocation loc,
                                  BTOASTNode* item)
{
	return bto_parse_node(parser, kind, loc, &item, 1, 0);
}

static SKDBool bto_parse_opens_attrs(const BTOParser* parser) {
	return parser->token.kind == BTO_TOKEN_LBRACKET
	    && skd_string_at(parser->lexer.source, parser->token.location + 1) == '[';
}

static SKDBool bto_parse_bangs(const BTOParser* parser, SKDUint8 open) {
	return parser->token.kind == BTO_TOKEN_LNOT
	    && skd_string_at(parser->lexer.source, parser->token.location + 1) == open;
}

static SKDBool bto_parse_opens_line_attrs(const BTOParser* parser) {
	const SKDString source = parser->lexer.source;
	SKDLength at = parser->token.location;
	if (!bto_parse_opens_attrs(parser)) {
		return false;
	}
	while (at != 0
	    && (skd_slice_load(source, at - 1) == ' ' || skd_slice_load(source, at - 1) == '\t'))
	{
		at--;
	}
	return at == 0 || skd_char_is_break(skd_slice_load(source, at - 1));
}

static SKDBool bto_parse_starts(const BTOParser* parser, SKDLocation start, SKDBool separated) {
	if (parser->token.location == start) {
		return false;
	} else if (bto_parse_is(parser->token.kind, BTO_TOKEN_FLAG_STARTS)) {
		return true;
	}
	return !separated && bto_parse_opens_line_attrs(parser);
}

static void bto_parse_skip(BTOParser* parser, SKDLocation start, BTOTokenKind close,
                           SKDBool separated, SKDLength open)
{
	for (SKDLength depth = 0;; bto_parse_advance(parser)) {
		const BTOTokenKind kind = parser->token.kind;
		const SKDBool starts = bto_parse_starts(parser, start, separated);
		if (kind == BTO_TOKEN_EOF) {
			return;
		} else if (depth != 0) {
			depth += bto_parse_is(kind, BTO_TOKEN_FLAG_OPENS);
			depth -= bto_parse_is(kind, BTO_TOKEN_FLAG_CLOSES);
		} else if (open != 0 && kind != close && !starts) {
			open -= bto_parse_is(kind, BTO_TOKEN_FLAG_CLOSES);
			depth = bto_parse_is(kind, BTO_TOKEN_FLAG_OPENS);
		} else if (kind == close || starts
		        || (separated && (bto_parse_is(kind, BTO_TOKEN_FLAG_ENDS)
		                       || (kind == BTO_TOKEN_LBRACE && close != BTO_TOKEN_RBRACE))))
		{
			return;
		} else if (kind == BTO_TOKEN_SEMI) {
			bto_parse_advance(parser);
			return;
		} else if (bto_parse_is(kind, BTO_TOKEN_FLAG_OPENS)) {
			depth = 1;
		}
	}
}

static void bto_parse_items(BTOParser* parser, BTOParseList* list, BTOTokenKind close,
                            BTOParseRule rule, SKDBool separated, BTOASTKind poison)
{
	SKDContext* const ctx = parser->ctx;
	SKDLocation start = parser->token.location;
	SKDBool poisoned = false;
	for (; parser->token.kind != close; start = parser->token.location) {
		const SKDLength open = parser->open;
		BTOASTNode* item = SKD_NULLPTR;
		if (parser->token.kind == BTO_TOKEN_EOF) {
			bto_parse_expect(parser, close);
			return;
		}
		rule(parser, &item);
		if (parser->unwinding) {
			BTOASTNode* const partial = item;
			parser->token = parser->held;
			parser->unwinding = false;
			bto_parse_skip(parser, start, close, separated, parser->open - open);
			item = bto_parse_poison_at(parser, poison, start);
			if (poison == BTO_AST_POISON_STMT) {
				bto_ast_stmt(item)->target = partial;
			}
		}
		bto_parse_end(parser, item);
		skd_vec_push(ctx, *list, item);
		poisoned = bto_ast_is_poison(item);
		if (separated && !bto_parse_accept(parser, BTO_TOKEN_COMMA)) {
			break;
		}
	}
	const SKDLocation junk = parser->token.location;
	if (parser->token.kind == close) {
		bto_parse_expect(parser, close);
		return;
	} else if (!poisoned) {
		SKDUint8 text[16];
		SKDMemoryStream memory;
		SKDStream* const stream = skd_memory_stream_init(&memory, skd_string_make(text, sizeof text));
		skd_fmt(stream, "',' or '{}'", bto_token_row(close)->text);
		const SKDString want = skd_memory_stream_text(&memory);
		bto_parse_report(parser, want, false, bto_parse_locate_missing(parser));
	}
	do {
		bto_parse_skip(parser, start, close, true, 0);
	} while (bto_parse_accept(parser, BTO_TOKEN_COMMA)
	      || (close == BTO_TOKEN_RBRACE && bto_parse_accept(parser, BTO_TOKEN_SEMI)));
	if (parser->token.kind != close) {
		bto_parse_unwind(parser);
		return;
	} else if (!poisoned) {
		BTOASTNode* const item = bto_parse_poison_at(parser, poison, junk);
		bto_parse_end(parser, item);
		skd_vec_push(ctx, *list, item);
	}
	bto_parse_expect(parser, close);
}

static BTOASTNode* bto_parse_list(BTOParser* parser, BTOASTNode* first, BTOTokenKind close,
                                  BTOParseRule rule, SKDBool separated, SKDLength spare,
                                  BTOASTKind kind, SKDLocation loc)
{
	SKDContext* const ctx = parser->ctx;
	BTOParseList list = skd_acquire_scratch_vec(ctx, BTOASTNode*, 0);
	if (first) {
		skd_vec_push(ctx, list, first);
	}
	bto_parse_items(parser, &list, close, rule, separated, (BTOASTKind)BTO_AST_KINDS[kind].items);
	BTOASTNode* const node = bto_parse_node(parser, kind, loc, list, skd_vec_length(list), spare);
	skd_release_scratch_vec(ctx, list);
	return node;
}

// Parse a comma separated list between 'open' and 'close'.
static BTOASTNode* bto_parse_group(BTOParser* parser, BTOTokenKind open, BTOTokenKind close,
                                   BTOParseRule rule, BTOASTKind kind, SKDLocation loc)
{
	bto_parse_expect(parser, open);
	return bto_parse_list(parser, SKD_NULLPTR, close, rule, true, 0, kind, loc);
}

#define bto_parse_name(parser, what, name) \
	bto_parse_name_((parser), SKD_STRING(what), false, (name))
#define bto_parse_any_name(parser, what, name) \
	bto_parse_name_((parser), SKD_STRING(what), true, (name))

static void bto_parse_name_(BTOParser* parser, SKDString what, SKDBool spaces, SKDString* name) {
	const BTOTokenKind kind = parser->token.kind;
	if (kind != BTO_TOKEN_IDENT && !(spaces && bto_parse_is(kind, BTO_TOKEN_FLAG_SPACE))) {
		bto_parse_fail_unexpected_(parser, what, false, parser->token.location);
		return;
	}
	*name = parser->token.text;
	bto_parse_advance(parser);
}

static void bto_parse_open(BTOParser* parser, BTOParseRule rule, BTOASTNode** node) {
	// Compounds are allowed again inside brackets or parentheses until they close, as braces there
	// are not the block of an if or for.
	const SKDBool header = parser->header;
	parser->header = false;
	rule(parser, node);
	parser->header = header;
	bto_parse_end(parser, *node);
}

// Bracket type words in the order of BTOBracket.
static const SKDString BTO_PARSE_BRACKETS[] = {
	SKD_STRING_INIT("array"), SKD_STRING_INIT("table"), SKD_STRING_INIT("layer"),
	SKD_STRING_INIT("vector"), SKD_STRING_INIT("matrix"), SKD_STRING_INIT("image"),
	SKD_STRING_INIT("sampled"), SKD_STRING_INIT("texture")
};

static SKDLength bto_parse_peek_offset(const BTOParser* parser) {
	const SKDString source = parser->lexer.source;
	SKDLength at = parser->token.location + skd_string_length(parser->token.text);
	while (skd_char_is_space(skd_string_at(source, at))) {
		at++;
	}
	return at;
}

static SKDUint8 bto_parse_peek_char(const BTOParser* parser) {
	return skd_string_at(parser->lexer.source, bto_parse_peek_offset(parser));
}

static SKDBool bto_parse_is_for_in(const BTOParser* parser) {
	const SKDString source = parser->lexer.source;
	const SKDLength at = bto_parse_peek_offset(parser);
	const SKDUint8 after = skd_string_at(source, at + 2);
	return parser->token.kind == BTO_TOKEN_IDENT && skd_string_at(source, at) == 'i'
	    && skd_string_at(source, at + 1) == 'n' && !skd_char_is_alnum(after);
}

static BTOASTNode* bto_parse_signature(BTOParser* parser, BTOASTKind kind, SKDLocation loc,
                                       SKDLength spare);
static void bto_parse_with_type(BTOParser* parser, BTOASTNode** param);
static BTOASTNode* bto_parse_with(BTOParser* parser, BTOParseRule rule);
static void bto_parse_check_params(BTOParser* parser, const BTOASTNode* node, SKDLength count);

static void bto_parse_type_rule(BTOParser* parser, BTOASTNode** type) {
	const SKDLocation loc = parser->token.location;
	BTOASTNode* parts[2] = { SKD_NULLPTR, SKD_NULLPTR };
	if (parser->token.kind == BTO_TOKEN_IDENT) {
		const BTOToken name = parser->token;
		*type = bto_parse_word(parser, BTO_AST_TYPE_NAME);
		if (bto_parse_bangs(parser, '[')) {
			*type = bto_parse_generic_args(parser, BTO_AST_TYPE_NAME, name);
		}
		if (bto_parse_bangs(parser, '(')) {
			*type = bto_parse_instance(parser, *type, name.location);
		}
		return;
	} else if (bto_parse_accept(parser, BTO_TOKEN_STRUCT)) {
		const BTOParseRule rule = bto_parse_field;
		*type = bto_parse_group(parser, BTO_TOKEN_LBRACE, BTO_TOKEN_RBRACE, rule, BTO_AST_STRUCT, loc);
		return;
	} else if (parser->token.kind == BTO_TOKEN_FN || parser->token.kind == BTO_TOKEN_CONST) {
		const SKDBool constant = bto_parse_accept(parser, BTO_TOKEN_CONST);
		bto_parse_expect(parser, BTO_TOKEN_FN);
		*type = bto_parse_signature(parser, BTO_AST_TYPE_FUNCTION, loc, 1);
		(*type)->op = constant ? BTO_TOKEN_CONST : 0;
		BTOASTNode* const with = bto_parse_with(parser, bto_parse_with_type);
		const SKDLength n_contexts = with ? with->count : 0;
		bto_parse_check_params(parser, *type, (*type)->count + n_contexts);
		bto_parse_append(*type, with);
		return;
	} else if (!bto_parse_accept(parser, BTO_TOKEN_LBRACKET)) {
		bto_parse_poison(parser, POISON_TYPE, "a type", type);
		return;
	}
	const SKDLength count = SKD_COUNTOF(BTO_PARSE_BRACKETS);
	const SKDLength at = parser->token.kind == BTO_TOKEN_IDENT
		? skd_string_search(BTO_PARSE_BRACKETS, count, sizeof(SKDString), parser->token.text)
		: count;
	if (at == count) {
		bto_parse_report(parser, SKD_STRING("'array', 'table', 'layer', 'vector', 'matrix', 'image', "
			"'sampled', or 'texture'"), false, parser->token.location);
		for (SKDLength depth = 1; depth != 0 && parser->token.kind != BTO_TOKEN_EOF;) {
			depth += bto_parse_is(parser->token.kind, BTO_TOKEN_FLAG_OPENS);
			depth -= bto_parse_is(parser->token.kind, BTO_TOKEN_FLAG_CLOSES);
			bto_parse_advance(parser);
		}
		bto_parse_type(parser, &parts[1]);
		*type = bto_parse_poison_at(parser, BTO_AST_POISON_TYPE, loc);
		return;
	}
	const BTOBracket word = (BTOBracket)at;
	const SKDBool counted = word == BTO_BRACKET_ARRAY || word == BTO_BRACKET_LAYER;
	bto_parse_advance(parser);
	bto_parse_expect(parser, BTO_TOKEN_SEMI);
	if (word == BTO_BRACKET_TABLE) {
		bto_parse_type(parser, &parts[0]);
	} else if ((counted && parser->token.kind == BTO_TOKEN_IDENT
	         && skd_string_equal(parser->token.text, SKD_STRING("_")))
	        || (word == BTO_BRACKET_ARRAY && parser->token.kind == BTO_TOKEN_QUESTION))
	{
		parts[0] = bto_parse_make_node(parser, BTO_AST_PLACEHOLDER);
		parts[0]->op = parser->token.kind;
		bto_parse_advance(parser);
	} else if (bto_parse_accept(parser, BTO_TOKEN_CONST)) {
		parts[0] = bto_parse_make_node(parser, BTO_AST_GENERIC);
		bto_parse_name(parser, "a name for the count", &bto_ast_ref(parts[0])->name);
	} else {
		bto_parse_open(parser, bto_parse_expr, &parts[0]);
	}
	bto_parse_expect(parser, BTO_TOKEN_RBRACKET);
	bto_parse_type(parser, &parts[1]);
	*type = bto_parse_node(parser, BTO_AST_TYPE_BRACKET, loc, parts, 2, 0);
	(*type)->op = (SKDUint8)word;
}

BTO_PARSE_GUARDED(type, bto_parse_type_rule(parser, node))

static void bto_parse_number(BTOASTLiteral* literal, SKDBool real) {
	const SKDString text = literal->text;
	SKDUint64 bits = 0;
	literal->fits = real
		? skd_const_truncate(text, false, &literal->truncated)
		: skd_const_parse_integer(text, SKD_CONST_RADIX_ANY, &literal->integer);
	skd_const_parse(text, SKD_CONST_RADIX_ANY, &SKD_TYPE_F32, &bits);
	literal->single = (SKDUint32)bits;
	skd_const_parse(text, SKD_CONST_RADIX_ANY, &SKD_TYPE_F16, &bits);
	literal->half = (SKDUint32)bits;
}

static void bto_parse_atom(BTOParser* parser, BTOASTKind kind, BTOASTNode** atom) {
	*atom = bto_parse_make_node(parser, kind);
	(*atom)->op = parser->token.kind;
	bto_ast_literal(*atom)->text = parser->token.text;
	if (parser->token.kind == BTO_TOKEN_LIT_INT || parser->token.kind == BTO_TOKEN_LIT_FLOAT) {
		bto_parse_number(bto_ast_literal(*atom), parser->token.kind == BTO_TOKEN_LIT_FLOAT);
	}
	bto_parse_advance(parser);
}

static void bto_parse_item_rule(BTOParser* parser, BTOASTNode** item) {
	const SKDLocation loc = parser->token.location;
	BTOASTNode* operand = SKD_NULLPTR;
	if (parser->token.kind != BTO_TOKEN_ELLIPSIS) {
		bto_parse_expr(parser, item);
		return;
	}
	bto_parse_advance(parser);
	bto_parse_expr(parser, &operand);
	*item = bto_parse_wrap(parser, BTO_AST_SPREAD, loc, operand);
}

static void bto_parse_item(BTOParser* parser, BTOASTNode** item) {
	bto_parse_open(parser, bto_parse_item_rule, item);
}

static void bto_parse_initializer_rule(BTOParser* parser, BTOASTNode** item) {
	BTOASTNode* pair[2] = { SKD_NULLPTR, SKD_NULLPTR };
	bto_parse_item_rule(parser, &pair[0]);
	if (parser->token.kind != BTO_TOKEN_ASSIGN || pair[0]->kind == BTO_AST_SPREAD) {
		*item = pair[0];
		return;
	}
	bto_parse_advance(parser);
	bto_parse_expr(parser, &pair[1]);
	*item = bto_parse_node(parser, BTO_AST_KEY_VALUE, pair[0]->location[0], pair, 2, 0);
}

static void bto_parse_initializer(BTOParser* parser, BTOASTNode** item) {
	bto_parse_open(parser, bto_parse_initializer_rule, item);
}

static BTOASTNode* bto_parse_compound(BTOParser* parser, BTOASTNode* type, SKDLocation loc) {
	const BTOParseRule rule = bto_parse_initializer;
	BTOASTNode* const compound =
		bto_parse_group(parser, BTO_TOKEN_LBRACE, BTO_TOKEN_RBRACE, rule, BTO_AST_COMPOUND, loc);
	bto_ast_expr(compound)->type = type;
	return compound;
}

static void bto_parse_argument(BTOParser* parser, BTOASTNode** argument) {
	if (bto_parse_is(parser->token.kind, BTO_TOKEN_FLAG_SPACE)) {
		*argument = bto_parse_word(parser, BTO_AST_TYPE_NAME);
	} else {
		bto_parse_type(parser, argument);
	}
}

static BTOASTNode* bto_parse_generic_args(BTOParser* parser, BTOASTKind kind, BTOToken name) {
	const SKDLocation loc = name.location;
	bto_parse_advance(parser);
	BTOASTNode* const node =
		bto_parse_group(parser, BTO_TOKEN_LBRACKET, BTO_TOKEN_RBRACKET, bto_parse_argument, kind, loc);
	bto_ast_ref(node)->name = name.text;
	bto_ast_ref(node)->at = loc;
	return node;
}

static SKDBool bto_parse_is_placeholder(const BTOParser* parser) {
	const SKDUint8 next = bto_parse_peek_char(parser);
	if (parser->token.kind != BTO_TOKEN_IDENT || (next != ',' && next != ')')) {
		return false;
	}
	return skd_string_equal(parser->token.text, SKD_STRING("_"));
}

static void bto_parse_call_arg(BTOParser* parser, BTOASTNode** arg) {
	if (bto_parse_is_placeholder(parser)) {
		*arg = bto_parse_keyword(parser, BTO_AST_PLACEHOLDER);
	} else {
		bto_parse_item(parser, arg);
	}
}

static BTOASTNode* bto_parse_instance(BTOParser* parser, BTOASTNode* callee, SKDLocation loc) {
	const BTOParseRule rule = bto_parse_call_arg;
	bto_parse_advance(parser);
	bto_parse_advance(parser);
	BTOASTNode* const node =
		bto_parse_list(parser, callee, BTO_TOKEN_RPAREN, rule, true, 0, BTO_AST_INSTANCE, loc);
	const SKDLength n_args = node->count - 1;
	bto_parse_check_params(parser, node, n_args);
	return node;
}

static void bto_parse_placeholders(BTOParser* parser, const BTOASTNode* call) {
	const BTOASTNode* const callee = bto_ast_child(call, 0);
	const SKDString form = callee->count != 0 ? SKD_STRING("![...]!(...)") : SKD_STRING("!(...)");
	for (SKDLength n = call->count, i = 1; i < n; i++) {
		const BTOASTNode* const arg = bto_ast_child(call, i);
		const SKDLocation at = arg->location[0];
		if (arg->kind != BTO_AST_PLACEHOLDER) {
			continue;
		}
		bto_parse_error_at(parser, at, "'_' only leaves a parameter open in '!(...)'");
		if (callee->kind == BTO_AST_IDENT) {
			const SKDString name = bto_ast_ref(callee)->name;
			bto_parse_attach_at(parser, at, SKD_DIAGNOSTIC_HELP,
				"write '{}{}' to take '{}' without calling it", name, form, name);
		}
	}
}

// In an if or for header, the brace in `if x {` is the block, not a compound of type x.
static void bto_parse_named(BTOParser* parser, BTOASTNode** primary) {
	const BTOToken token = parser->token;
	bto_parse_advance(parser);
	*primary = bto_parse_bangs(parser, '[')
		? bto_parse_generic_args(parser, BTO_AST_IDENT, token)
		: bto_parse_make_node_at(parser, BTO_AST_IDENT, token.location);
	bto_ast_ref(*primary)->name = token.text;
	bto_ast_ref(*primary)->at = token.location;
	if (bto_parse_bangs(parser, '(')) {
		*primary = bto_parse_instance(parser, *primary, token.location);
	}
	if (parser->token.kind != BTO_TOKEN_LBRACE || parser->header) {
		return;
	}
	BTOASTNode* const head = (*primary)->kind == BTO_AST_INSTANCE
		? bto_ast_child(*primary, 0)
		: *primary;
	head->kind = BTO_AST_TYPE_NAME;
	*primary = bto_parse_compound(parser, *primary, token.location);
}

static void bto_parse_split_angle(BTOParser* parser) {
	BTOToken* const token = &parser->token;
	BTOToken rest = *token;
	if (token->kind == BTO_TOKEN_GEQ) {
		rest.kind = BTO_TOKEN_ASSIGN;
	} else if (token->kind == BTO_TOKEN_RSHIFT) {
		rest.kind = BTO_TOKEN_GT;
	} else if (token->kind == BTO_TOKEN_CRSHIFT) {
		rest.kind = BTO_TOKEN_GEQ;
	} else {
		return;
	}
	rest.location = token->location + 1;
	rest.text = skd_string_drop(token->text, 1);
	token->kind = BTO_TOKEN_GT;
	token->text = skd_string_slice(token->text, 0, 1);
	parser->next--;
	skd_array_store(parser->tokens, parser->next, rest);
}

static void bto_parse_bit_width(BTOParser* parser, BTOASTNode** pair, BTOASTNode** field) {
	bto_parse_expect(parser, BTO_TOKEN_COLON);
	bto_parse_postfix(parser, &pair[1]);
	bto_parse_split_angle(parser);
	*field = bto_parse_node(parser, BTO_AST_BIT_FIELD, pair[0]->location[0], pair, 2, 0);
}

static void bto_parse_bit_binding(BTOParser* parser, BTOASTNode** field) {
	BTOASTNode* pair[2] = { bto_parse_make_node(parser, BTO_AST_DECL), SKD_NULLPTR };
	bto_parse_name(parser, "a variable name", &bto_ast_ref(pair[0])->name);
	bto_parse_end(parser, pair[0]);
	bto_parse_bit_width(parser, pair, field);
}

static void bto_parse_bit_value(BTOParser* parser, BTOASTNode** field) {
	BTOASTNode* pair[2] = { SKD_NULLPTR, SKD_NULLPTR };
	const SKDBool hole = parser->token.kind == BTO_TOKEN_IDENT
	                  && skd_string_equal(parser->token.text, SKD_STRING("_"));
	if (hole) {
		pair[0] = bto_parse_keyword(parser, BTO_AST_PLACEHOLDER);
	} else {
		bto_parse_postfix(parser, &pair[0]);
	}
	bto_parse_bit_width(parser, pair, field);
}

static void bto_parse_pack_rule(BTOParser* parser, BTOASTNode** pack) {
	const SKDLocation loc = parser->token.location;
	const BTOParseRule rule = bto_parse_bit_value;
	bto_parse_advance(parser);
	if (parser->token.kind == BTO_TOKEN_GT) {
		bto_parse_fail_unexpected(parser, "a bit field", false);
	}
	*pack = bto_parse_list(parser, SKD_NULLPTR, BTO_TOKEN_GT, rule, true, 0, BTO_AST_PACK, loc);
}

BTO_PARSE_GUARDED(pack, bto_parse_pack_rule(parser, node))

static void bto_parse_primary(BTOParser* parser, BTOASTNode** primary) {
	const SKDLocation loc = parser->token.location;
	const BTOTokenKind kind = parser->token.kind;
	BTOASTNode* type = SKD_NULLPTR;
	if (kind == BTO_TOKEN_IDENT || kind == BTO_TOKEN_SELF) {
		bto_parse_named(parser, primary);
	} else if (kind == BTO_TOKEN_LBRACKET) {
		bto_parse_type(parser, &type);
		*primary = bto_parse_compound(parser, type, loc);
	} else if (kind == BTO_TOKEN_DOT) {
		*primary = bto_parse_keyword(parser, BTO_AST_SELECTOR);
		bto_ast_ref(*primary)->at = parser->token.location;
		bto_parse_any_name(parser, "an enumerator name", &bto_ast_ref(*primary)->name);
	} else if (kind == BTO_TOKEN_TRUE || kind == BTO_TOKEN_FALSE || kind == BTO_TOKEN_LIT_INT
	        || kind == BTO_TOKEN_LIT_FLOAT || kind == BTO_TOKEN_LIT_STRING)
	{
		bto_parse_atom(parser, BTO_AST_LITERAL, primary);
	} else if (kind == BTO_TOKEN_LPAREN) {
		bto_parse_advance(parser);
		bto_parse_open(parser, bto_parse_expr, primary);
		bto_parse_expect(parser, BTO_TOKEN_RPAREN);
		(*primary)->location[0] = loc;
		(*primary)->location[1] = parser->last;
	} else if (kind == BTO_TOKEN_LBRACE && !parser->header) {
		*primary = bto_parse_compound(parser, SKD_NULLPTR, loc);
	} else if (kind == BTO_TOKEN_LT) {
		bto_parse_pack(parser, primary);
	} else {
		bto_parse_poison(parser, POISON_EXPR, "an expression", primary);
	}
}

static void bto_parse_postfix(BTOParser* parser, BTOASTNode** expr) {
	const SKDUint32 depth = parser->depth, peak = parser->peak;
	parser->peak = depth;
	bto_parse_primary(parser, expr);
	for (BTOTokenKind kind = parser->token.kind;; kind = parser->token.kind) {
		bto_parse_end(parser, *expr);
		if (kind != BTO_TOKEN_LPAREN && kind != BTO_TOKEN_LBRACKET && kind != BTO_TOKEN_DOT) {
			break;
		}
		const SKDLocation loc = (*expr)->location[0];
		bto_parse_link(parser, depth);
		bto_parse_advance(parser);
		if (kind == BTO_TOKEN_LPAREN) {
			const BTOParseRule rule = bto_parse_call_arg;
			*expr = bto_parse_list(parser, *expr, BTO_TOKEN_RPAREN, rule, true, 0, BTO_AST_CALL, loc);
			bto_parse_placeholders(parser, *expr);
			const SKDLength n_args = (*expr)->count - 1;
			bto_parse_check_most(parser, *expr, n_args, SKD_IR_PARAMS, "a call has at most {} arguments");
		} else if (kind == BTO_TOKEN_LBRACKET) {
			const BTOParseRule rule = bto_parse_item;
			*expr = bto_parse_list(parser, *expr, BTO_TOKEN_RBRACKET, rule, true, 0, BTO_AST_INDEX, loc);
		} else {
			*expr = bto_parse_wrap(parser, BTO_AST_FIELD_EXPR, loc, *expr);
			bto_ast_ref(*expr)->at = parser->token.location;
			bto_parse_any_name(parser, "a field name", &bto_ast_ref(*expr)->name);
		}
	}
	bto_parse_merge(parser, depth, peak);
}

static void bto_parse_prefix(BTOParser* parser, BTOASTKind kind, BTOParseRule rule,
                             BTOASTNode** node)
{
	const BTOToken token = parser->token;
	BTOASTNode* operand = SKD_NULLPTR;
	bto_parse_advance(parser);
	rule(parser, &operand);
	*node = bto_parse_wrap(parser, kind, token.location, operand);
	(*node)->op = token.kind;
}

static void bto_parse_access_rule(BTOParser* parser, BTOASTNode** expr) {
	const BTOTokenKind kind = parser->token.kind;
	if (kind != BTO_TOKEN_BAND && kind != BTO_TOKEN_MUL) {
		bto_parse_postfix(parser, expr);
		return;
	}
	const BTOASTKind access = kind == BTO_TOKEN_BAND ? BTO_AST_REF : BTO_AST_DEREF;
	bto_parse_prefix(parser, access, bto_parse_access, expr);
}

BTO_PARSE_GUARDED(access, bto_parse_access_rule(parser, node))

// Make an infix node of 'kind' for the current operator over 'lhs' and the right operand parsed by
// 'rule'.
static BTOASTNode* bto_parse_infix(BTOParser* parser, BTOASTKind kind, BTOASTNode* lhs,
                                   BTOParseRule rule)
{
	const BTOTokenKind op = parser->token.kind;
	BTOASTNode* pair[2] = { lhs, SKD_NULLPTR };
	bto_parse_advance(parser);
	rule(parser, &pair[1]);
	BTOASTNode* const node = bto_parse_node(parser, kind, lhs->location[0], pair, 2, 0);
	node->op = op;
	return node;
}

static void bto_parse_binary(BTOParser* parser, SKDUint32 minimum, BTOASTNode** expr);

BTO_PARSE_GUARDED(comparison,
                  bto_parse_binary(parser, bto_token_row(BTO_TOKEN_EQ)->precedence, node))

static void bto_parse_unary_rule(BTOParser* parser, BTOASTNode** unary) {
	const BTOTokenKind kind = parser->token.kind;
	if (kind == BTO_TOKEN_ANY || kind == BTO_TOKEN_ALL) {
		bto_parse_prefix(parser, BTO_AST_UNARY, bto_parse_comparison, unary);
	} else if (kind != BTO_TOKEN_SUB && kind != BTO_TOKEN_LNOT && kind != BTO_TOKEN_BNOT) {
		// Right grouping of `**` comes from parsing the exponent as a full unary expression, including
		// any power inside it. Writing `x ** -1` needs no parentheses either.
		bto_parse_access(parser, unary);
		if (parser->token.kind == BTO_TOKEN_POW) {
			*unary = bto_parse_infix(parser, BTO_AST_BINARY, *unary, bto_parse_unary);
		}
	} else {
		bto_parse_prefix(parser, BTO_AST_UNARY, bto_parse_unary, unary);
	}
}

BTO_PARSE_GUARDED(unary, bto_parse_unary_rule(parser, node))

static void bto_parse_cast(BTOParser* parser, BTOASTNode** expr) {
	const SKDUint32 depth = parser->depth, peak = parser->peak;
	parser->peak = depth;
	bto_parse_unary(parser, expr);
	while (parser->token.kind == BTO_TOKEN_IDENT
	    && skd_string_equal(parser->token.text, SKD_STRING("as")))
	{
		bto_parse_link(parser, depth);
		*expr = bto_parse_wrap(parser, BTO_AST_CAST, (*expr)->location[0], *expr);
		bto_parse_advance(parser);
		bto_parse_type(parser, &bto_ast_expr(*expr)->type);
		bto_parse_end(parser, *expr);
	}
	bto_parse_merge(parser, depth, peak);
}

static void bto_parse_binary(BTOParser* parser, SKDUint32 minimum, BTOASTNode** expr) {
	const SKDUint32 depth = parser->depth, peak = parser->peak;
	parser->peak = depth;
	bto_parse_cast(parser, expr);
	for (SKDUint32 level = bto_token_row(parser->token.kind)->precedence; level >= minimum;
		level = bto_token_row(parser->token.kind)->precedence)
	{
		const BTOTokenKind op = parser->token.kind;
		BTOASTNode* pair[2] = { *expr, SKD_NULLPTR };
		bto_parse_link(parser, depth);
		bto_parse_advance(parser);
		// Right side is parsed one level above this operator.
		bto_parse_binary(parser, level + 1, &pair[1]);
		*expr = bto_parse_node(parser, BTO_AST_BINARY, pair[0]->location[0], pair, 2, 0);
		(*expr)->op = op;
		bto_parse_end(parser, *expr);
	}
	bto_parse_merge(parser, depth, peak);
}

// c ? a : b ? d : e -> c ? a : (b ? d : e)
static void bto_parse_conditional(BTOParser* parser, BTOASTNode** expr) {
	bto_parse_binary(parser, 1, expr);
	if (parser->token.kind != BTO_TOKEN_QUESTION) {
		return;
	}
	BTOASTNode* arms[3] = { *expr, SKD_NULLPTR, SKD_NULLPTR };
	bto_parse_advance(parser);
	bto_parse_expr(parser, &arms[1]);
	bto_parse_expect(parser, BTO_TOKEN_COLON);
	bto_parse_expr(parser, &arms[2]);
	*expr = bto_parse_node(parser, BTO_AST_CONDITIONAL, arms[0]->location[0], arms, 3, 0);
	(*expr)->op = BTO_TOKEN_QUESTION;
}

static void bto_parse_range(BTOParser* parser, BTOASTNode** expr) {
	BTOASTNode* bounds[2] = { SKD_NULLPTR, SKD_NULLPTR };
	bto_parse_conditional(parser, &bounds[0]);
	const BTOTokenKind op = parser->token.kind;
	if (op != BTO_TOKEN_DDOT && op != BTO_TOKEN_IRANGE && op != BTO_TOKEN_XRANGE) {
		*expr = bounds[0];
		return;
	}
	SKDLength n_bounds = 1;
	bto_parse_advance(parser);
	if (op != BTO_TOKEN_DDOT) {
		bto_parse_conditional(parser, &bounds[1]);
		n_bounds = 2;
	}
	*expr = bto_parse_node(parser, BTO_AST_RANGE, bounds[0]->location[0], bounds, n_bounds, 0);
	(*expr)->op = (SKDUint8)op;
}

BTO_PARSE_GUARDED(expr, bto_parse_range(parser, node))

static void bto_parse_attribute(BTOParser* parser, BTOASTNode** attr) {
	if (parser->token.kind == BTO_TOKEN_EXPORT) {
		bto_parse_fail(parser, "'export' is a keyword, written after the attributes");
		return;
	} else if (parser->token.kind == BTO_TOKEN_CONST) {
		bto_parse_fail(parser, "'const' is a keyword, written as 'const fn'");
		return;
	}
	const SKDLocation loc = parser->token.location;
	SKDString name = parser->token.text;
	if (bto_lex_is_keyword(parser->token.kind)) {
		bto_parse_advance(parser);
	} else {
		bto_parse_any_name(parser, "an attribute name", &name);
	}
	*attr = parser->token.kind == BTO_TOKEN_LPAREN
		? bto_parse_group(parser, BTO_TOKEN_LPAREN, BTO_TOKEN_RPAREN, bto_parse_item, BTO_AST_ATTR, loc)
		: bto_parse_make_node_at(parser, BTO_AST_ATTR, loc);
	bto_ast_ref(*attr)->name = name;
}

// Parse the attributes and then export. Export is added last among the attributes, where sema
// checks it like any other.
static BTOASTNode* bto_parse_attrs(BTOParser* parser) {
	const SKDLocation loc = parser->token.location;
	BTOASTNode* attrs = SKD_NULLPTR;
	if (bto_parse_opens_attrs(parser)) {
		bto_parse_expect(parser, BTO_TOKEN_LBRACKET);
		bto_parse_expect(parser, BTO_TOKEN_LBRACKET);
		if (parser->token.kind == BTO_TOKEN_RBRACKET) {
			bto_parse_fail_unexpected(parser, "an attribute name", false);
		}
		const BTOParseRule rule = bto_parse_attribute;
		attrs =
			bto_parse_list(parser, SKD_NULLPTR, BTO_TOKEN_RBRACKET, rule, true, 2, BTO_AST_ATTRS, loc);
		bto_parse_expect(parser, BTO_TOKEN_RBRACKET);
		if (bto_parse_opens_attrs(parser)) {
			bto_parse_fail(parser, "attributes go in a single [[...]]");
		}
	}
	if (parser->token.kind != BTO_TOKEN_EXPORT) {
		return attrs;
	}
	BTOASTNode* const exported = bto_parse_word(parser, BTO_AST_ATTR);
	if (bto_parse_opens_attrs(parser)) {
		bto_parse_fail(parser, "attributes go before 'export'");
	} else if (!attrs) {
		return bto_parse_node(parser, BTO_AST_ATTRS, exported->location[0], &exported, 1, 1);
	} else {
		bto_parse_append(attrs, exported);
	}
	return attrs;
}

static void bto_parse_attach_attrs(BTOASTNode* node, BTOASTNode* attrs, SKDString doc) {
	if (BTO_AST_KINDS[node->kind].cls != BTO_AST_CLASS_DECL) {
		bto_ast_stmt(node)->attrs = attrs;
		bto_ast_mark_attrs(node);
		return;
	}
	BTOASTDecl* const decl = bto_ast_decl(node);
	decl->doc = doc;
	if (!attrs) {
		return;
	} else if (decl->attrs) {
		bto_parse_append(attrs, bto_ast_child(decl->attrs, 0));
	}
	decl->attrs = attrs;
	bto_ast_mark_attrs(node);
}

static void bto_parse_space_type(BTOParser* parser, SKDBool has_space, BTOASTNode** type) {
	BTOASTNode* target = SKD_NULLPTR;
	if (!has_space && !bto_parse_is(parser->token.kind, BTO_TOKEN_FLAG_SPACE)) {
		bto_parse_type(parser, type);
		return;
	}
	const BTOToken space = parser->token;
	bto_parse_advance(parser);
	bto_parse_type(parser, &target);
	SKDSpace found = SKD_SPACE_THREAD;
	*type = bto_parse_wrap(parser, BTO_AST_TYPE_SPACE, space.location, target);
	bto_ast_ref(*type)->name = space.text;
	bto_ast_ref(*type)->index = skd_type_space_find(space.text, &found) ? (SKDUint32)found + 1 : 0;
	bto_parse_end(parser, *type);
}

static SKDBool bto_parse_starts_space(const BTOParser* parser) {
	const SKDUint8 next = bto_parse_peek_char(parser);
	if (bto_parse_is(parser->token.kind, BTO_TOKEN_FLAG_SPACE)) {
		return true;
	} else if (parser->token.kind != BTO_TOKEN_IDENT) {
		return false;
	}
	return skd_char_is_alpha(next) || next == '[' || next == '(';
}

static void bto_parse_binding_type(BTOParser* parser, BTOASTNode** type) {
	const SKDLocation loc = parser->token.location;
	BTOASTNode* target = SKD_NULLPTR;
	if (parser->token.kind != BTO_TOKEN_BAND) {
		bto_parse_space_type(parser, false, type);
		return;
	}
	bto_parse_advance(parser);
	if (!bto_parse_starts_space(parser)) {
		bto_parse_poison(parser, POISON_TYPE, "a memory space after '&'", type);
		return;
	}
	bto_parse_space_type(parser, true, &target);
	*type = bto_parse_wrap(parser, BTO_AST_TYPE_REF, loc, target);
	bto_parse_end(parser, *type);
}

static void bto_parse_binding(BTOParser* parser, BTOASTNode** binding) {
	*binding = bto_parse_make_node(parser, BTO_AST_DECL);
	bto_parse_name(parser, "a variable name", &bto_ast_ref(*binding)->name);
	if (bto_parse_accept(parser, BTO_TOKEN_COLON)) {
		bto_parse_binding_type(parser, &bto_ast_expr(*binding)->type);
	}
}

static void bto_parse_pattern(BTOParser* parser, BTOASTNode** pattern);

static void bto_parse_pattern_item(BTOParser* parser, BTOASTNode** item) {
	const BTOTokenKind kind = parser->token.kind;
	if (kind == BTO_TOKEN_ELLIPSIS) {
		*item = bto_parse_keyword(parser, BTO_AST_SPREAD);
	} else if (kind == BTO_TOKEN_LBRACKET || kind == BTO_TOKEN_LBRACE || kind == BTO_TOKEN_LT) {
		bto_parse_pattern(parser, item);
	} else {
		bto_parse_binding(parser, item);
	}
}

static void bto_parse_pattern_rule(BTOParser* parser, BTOASTNode** pattern) {
	const SKDLocation loc = parser->token.location;
	const BTOTokenKind open = parser->token.kind;
	BTOTokenKind close = (BTOTokenKind)(open + 1);
	BTOParseRule rule = bto_parse_pattern_item;
	if (open == BTO_TOKEN_LT) {
		close = BTO_TOKEN_GT;
		rule = bto_parse_bit_binding;
	}
	bto_parse_advance(parser);
	if (parser->token.kind == close) {
		bto_parse_fail_unexpected(parser, "a variable name", false);
	}
	*pattern = bto_parse_list(parser, SKD_NULLPTR, close, rule, true, 0, BTO_AST_PATTERN, loc);
	(*pattern)->op = open;
	BTOASTNode** const items = bto_ast_slots(*pattern);
	for (SKDLength n = (*pattern)->count, i = 1; i < n; i++) {
		const SKDLocation at = items[i - 1]->location[0];
		if (items[i - 1]->kind == BTO_AST_SPREAD) {
			bto_parse_error_at(parser, at, "'...' can only end a pattern");
			items[i - 1] = bto_parse_poison_at(parser, BTO_AST_POISON_DECL, at);
		}
	}
}

BTO_PARSE_GUARDED(pattern, bto_parse_pattern_rule(parser, node))

static void bto_parse_const_rest(BTOParser* parser, SKDLocation loc, BTOASTNode** constant) {
	SKDString name = skd_string_make(SKD_NULLPTR, 0);
	BTOASTNode* type = SKD_NULLPTR;
	BTOASTNode* value = SKD_NULLPTR;
	bto_parse_name(parser, "a constant name", &name);
	if (bto_parse_accept(parser, BTO_TOKEN_COLON)) {
		bto_parse_type(parser, &type);
	}
	bto_parse_expect(parser, BTO_TOKEN_ASSIGN);
	bto_parse_expr(parser, &value);
	*constant = bto_parse_wrap(parser, BTO_AST_CONST, loc, value);
	bto_ast_ref(*constant)->name = name;
	bto_ast_expr(*constant)->type = type;
	bto_parse_expect(parser, BTO_TOKEN_SEMI);
}

static void bto_parse_const(BTOParser* parser, BTOASTNode** constant) {
	const SKDLocation loc = parser->token.location;
	bto_parse_advance(parser);
	bto_parse_const_rest(parser, loc, constant);
}

static void bto_parse_let(BTOParser* parser, BTOASTNode** stmt) {
	const SKDLocation loc = parser->token.location;
	const SKDBool with = parser->token.kind == BTO_TOKEN_WITH;
	BTOASTNode* binding = SKD_NULLPTR;
	BTOASTNode* value = SKD_NULLPTR;
	bto_parse_advance(parser);
	const BTOTokenKind kind = parser->token.kind;
	if (with) {
		binding = bto_parse_make_node(parser, BTO_AST_DECL);
		bto_parse_type(parser, &bto_ast_expr(binding)->type);
	} else if (bto_parse_is(kind, BTO_TOKEN_FLAG_OPENS) || kind == BTO_TOKEN_LT) {
		bto_parse_pattern(parser, &binding);
	} else {
		bto_parse_binding(parser, &binding);
	}
	bto_parse_end(parser, binding);
	*stmt = bto_parse_node(parser, BTO_AST_LET, loc, &binding, 1, 1);
	(*stmt)->op = with ? BTO_TOKEN_WITH : 0;
	const SKDBool assigned = with || parser->token.kind == BTO_TOKEN_ASSIGN;
	if (assigned || !bto_ast_expr(binding)->type || bto_ast_is_placeholder(binding)) {
		bto_parse_expect(parser, BTO_TOKEN_ASSIGN);
		bto_parse_expr(parser, &value);
		bto_parse_append(*stmt, value);
	}
	bto_parse_expect(parser, BTO_TOKEN_SEMI);
}

static SKDBool bto_parse_is_assignment(BTOTokenKind kind) {
	return kind == BTO_TOKEN_ASSIGN || bto_parse_is(kind, BTO_TOKEN_FLAG_COMPOUND);
}

static BTOASTNode* bto_parse_finish_simple(BTOParser* parser, BTOASTNode* expr, SKDBool terminated)
{
	const BTOTokenKind kind = parser->token.kind;
	BTOASTNode* const stmt = bto_parse_is_assignment(kind)
		? bto_parse_infix(parser, BTO_AST_ASSIGN, expr, bto_parse_expr)
		: bto_parse_wrap(parser, BTO_AST_EXPR_STMT, expr->location[0], expr);
	if (bto_parse_is(kind, BTO_TOKEN_FLAG_COMPOUND)) {
		stmt->op = kind - 1;
	}
	if (terminated) {
		bto_parse_expect(parser, BTO_TOKEN_SEMI);
	}
	bto_parse_end(parser, stmt);
	return stmt;
}

static SKDBool bto_parse_header(BTOParser* parser, BTOASTNode** init, BTOASTNode** condition) {
	BTOASTNode* expr = SKD_NULLPTR;
	const BTOTokenKind kind = parser->token.kind;
	// Lets and consts are terminated by a semicolon. Any brace inside one is a compound. The header
	// rule is lifted until then.
	if (kind == BTO_TOKEN_LET || kind == BTO_TOKEN_CONST) {
		bto_parse_open(parser, kind == BTO_TOKEN_LET ? bto_parse_let : bto_parse_const, init);
		return true;
	} else if (kind == BTO_TOKEN_SEMI) {
		bto_parse_expect(parser, BTO_TOKEN_SEMI);
		return true;
	}
	bto_parse_expr(parser, &expr);
	// A bare expression could be either the init or the condition. Which one depends on the token
	// after it. The expression is parsed first and assigned to one or the other afterward.
	if (bto_parse_is_assignment(parser->token.kind) || parser->token.kind == BTO_TOKEN_SEMI) {
		*init = bto_parse_finish_simple(parser, expr, true);
		return true;
	}
	*condition = expr;
	return false;
}

// Make the node of an if, for, or const if from the parts of 'head' and the block as the last of
// 'count'. Braces within the head are the block rather than a compound.
static BTOASTNode* bto_parse_headed(BTOParser* parser, BTOASTKind kind, SKDLocation loc,
                                    BTOParseRule head, SKDLength count)
{
	BTOASTNode* parts[4] = { SKD_NULLPTR, SKD_NULLPTR, SKD_NULLPTR, SKD_NULLPTR };
	parser->header = true;
	bto_parse_advance(parser);
	head(parser, parts);
	parser->header = false;
	const SKDLength spare = kind == BTO_AST_IF || kind == BTO_AST_CONST_IF;
	bto_parse_block(parser, &parts[count - 1]);
	return bto_parse_node(parser, kind, loc, parts, count + spare, 0);
}

static void bto_parse_if_head(BTOParser* parser, BTOASTNode** parts) {
	if (bto_parse_header(parser, &parts[0], &parts[1])) {
		bto_parse_expr(parser, &parts[1]);
	}
}

static void bto_parse_if(BTOParser* parser, SKDBool constant, SKDLocation loc, BTOASTNode** stmt) {
	BTOASTKind kind = BTO_AST_IF;
	BTOParseRule head = bto_parse_if_head;
	SKDLength count = 3;
	if (constant) {
		kind = BTO_AST_CONST_IF;
		head = bto_parse_expr;
		count = 2;
	}
	BTOASTNode* arm = bto_parse_headed(parser, kind, loc, head, count);
	BTOASTNode* next = SKD_NULLPTR;
	for (*stmt = arm; bto_parse_accept(parser, BTO_TOKEN_ELSE); arm = next) {
		const BTOTokenKind token = parser->token.kind;
		const SKDLocation at = parser->token.location;
		const SKDBool last = constant ? token == BTO_TOKEN_LBRACE : token != BTO_TOKEN_IF;
		if (!constant
		 && (token == BTO_TOKEN_THREAD || token == BTO_TOKEN_SIMDGROUP || token == BTO_TOKEN_WORKGROUP))
		{
			bto_parse_error_at(parser, at, "an 'else if' cannot have a scope of its own");
			bto_parse_attach_at(parser, at, SKD_DIAGNOSTIC_NOTE,
				"the first 'if' of the chain sets the scope");
			bto_parse_unwind(parser);
			return;
		}
		bto_parse_descend(parser);
		if (constant && !last) {
			bto_parse_expect(parser, BTO_TOKEN_CONST);
			if (parser->token.kind != BTO_TOKEN_IF) {
				bto_parse_fail_unexpected(parser, "if", true);
			}
		}
		if (last) {
			bto_parse_block(parser, &next);
		} else {
			next = bto_parse_headed(parser, kind, at, head, count);
		}
		bto_ast_slots(arm)[arm->count - 1] = next;
		if (last) {
			break;
		}
	}
	for (arm = *stmt; arm && arm->kind == kind;) {
		arm->location[1] = parser->last;
		arm = bto_ast_child(arm, arm->count - 1);
	}
}

#define bto_parse_named_decl(parser, kind, what, node) \
	bto_parse_named_decl_((parser), (kind), SKD_STRING(what), (node))

// Parse a named node of 'kind' with attributes.
static void bto_parse_named_decl_(BTOParser* parser, BTOASTKind kind, SKDString what,
                                  BTOASTNode** node)
{
	const SKDString doc = parser->token.as.doc;
	const SKDBool field = kind == BTO_AST_FIELD;
	BTOASTNode* const attrs = bto_parse_attrs(parser);
	const SKDLocation loc = parser->token.location;
	*node = bto_parse_node(parser, kind, loc, SKD_NULLPTR, 0, field);
	bto_parse_attach_attrs(*node, attrs, doc);
	bto_parse_name_(parser, what, field, &bto_ast_ref(*node)->name);
}

static void bto_parse_for_head(BTOParser* parser, BTOASTNode** parts) {
	BTOASTNode* step = SKD_NULLPTR;
	if (bto_parse_is_for_in(parser)) {
		parts[0] = bto_parse_make_node(parser, BTO_AST_DECL);
		bto_parse_name(parser, "a variable name", &bto_ast_ref(parts[0])->name);
		bto_parse_expect(parser, BTO_TOKEN_IN);
		bto_parse_expr(parser, &parts[1]);
		return;
	} else if (parser->token.kind == BTO_TOKEN_LBRACE
	        || !bto_parse_header(parser, &parts[0], &parts[1]))
	{
		return;
	} else if (parser->token.kind != BTO_TOKEN_SEMI) {
		bto_parse_expr(parser, &parts[1]);
	}
	bto_parse_expect(parser, BTO_TOKEN_SEMI);
	if (parser->token.kind == BTO_TOKEN_LBRACE) {
		return;
	}
	bto_parse_expr(parser, &step);
	parts[2] = bto_parse_finish_simple(parser, step, false);
}

// Parse a const, or inside a function also a const if or const for.
static void bto_parse_compile_time(BTOParser* parser, SKDBool inside, BTOASTNode** stmt) {
	const SKDLocation loc = parser->token.location;
	bto_parse_advance(parser);
	const BTOTokenKind kind = parser->token.kind;
	if (kind == BTO_TOKEN_FN && !inside) {
		BTOASTNode* const constant = bto_parse_make_node_at(parser, BTO_AST_ATTR, loc);
		bto_ast_ref(constant)->name = SKD_STRING("const");
		bto_parse_function(parser, stmt);
		bto_ast_decl(*stmt)->attrs = bto_parse_wrap(parser, BTO_AST_ATTRS, loc, constant);
		bto_ast_mark_attrs(*stmt);
	} else if (kind != BTO_TOKEN_IF && kind != BTO_TOKEN_FOR) {
		bto_parse_const_rest(parser, loc, stmt);
	} else if (!inside) {
		*stmt = bto_parse_poison_at(parser, BTO_AST_POISON_STMT, parser->token.location);
		bto_parse_fail(parser, "'const if' and 'const for' must be inside a function");
	} else if (kind == BTO_TOKEN_IF) {
		bto_parse_if(parser, true, loc, stmt);
	} else {
		*stmt = bto_parse_headed(parser, BTO_AST_CONST_FOR, loc, bto_parse_for_head, 4);
	}
}

static void bto_parse_mark_scope(BTOASTNode* node, BTOTokenKind scope) {
	do {
		node->op = scope;
		node = node->kind == BTO_AST_IF ? bto_ast_child(node, 3) : SKD_NULLPTR;
	} while (node && node->kind == BTO_AST_IF);
}

static void bto_parse_scoped(BTOParser* parser, BTOASTNode** stmt) {
	const BTOToken token = parser->token;
	bto_parse_advance(parser);
	const SKDLocation loc = parser->token.location;
	if (parser->token.kind == BTO_TOKEN_IF) {
		bto_parse_if(parser, false, loc, stmt);
	} else if (parser->token.kind == BTO_TOKEN_FOR) {
		*stmt = bto_parse_headed(parser, BTO_AST_FOR, loc, bto_parse_for_head, 4);
	} else {
		bto_parse_poison(parser, POISON_STMT, "'if' or 'for'", stmt);
		return;
	}
	bto_parse_end(parser, *stmt);
	(*stmt)->location[0] = token.location;
	bto_parse_mark_scope(*stmt, token.kind);
}

static void bto_parse_jump(BTOParser* parser, BTOASTKind kind, BTOASTNode** stmt) {
	*stmt = bto_parse_keyword(parser, kind);
	bto_parse_expect(parser, BTO_TOKEN_SEMI);
}

static void bto_parse_param(BTOParser* parser, BTOASTNode** param) {
	const SKDString doc = parser->token.as.doc;
	BTOASTNode* const attrs = bto_parse_attrs(parser);
	*param = bto_parse_make_node(parser, BTO_AST_PARAM);
	bto_parse_attach_attrs(*param, attrs, doc);
	const SKDBool constant = bto_parse_accept(parser, BTO_TOKEN_CONST);
	const SKDBool const_fn = constant && parser->token.kind == BTO_TOKEN_FN;
	(*param)->op = constant && !const_fn
		? BTO_TOKEN_CONST
		: (parser->token.kind == BTO_TOKEN_SELF ? BTO_TOKEN_SELF : 0);
	const SKDUint8 next = bto_parse_peek_char(parser);
	const SKDBool has_name = parser->token.kind == BTO_TOKEN_IDENT && next == ':';
	if ((*param)->op == BTO_TOKEN_SELF || has_name) {
		bto_ast_ref(*param)->name = parser->token.text;
		bto_parse_advance(parser);
		bto_parse_expect(parser, BTO_TOKEN_COLON);
	}
	bto_parse_binding_type(parser, &bto_ast_expr(*param)->type);
	if (const_fn) {
		bto_ast_expr(*param)->type->op = BTO_TOKEN_CONST;
	}
}

static BTOASTNode* bto_parse_signature(BTOParser* parser, BTOASTKind kind, SKDLocation loc,
                                       SKDLength spare)
{
	bto_parse_expect(parser, BTO_TOKEN_LPAREN);
	BTOASTNode* const node =
		bto_parse_list(parser, SKD_NULLPTR, BTO_TOKEN_RPAREN, bto_parse_param, true, spare, kind, loc);
	BTOASTNode** const result = &bto_ast_expr(node)->type;
	if (!bto_parse_accept(parser, BTO_TOKEN_ARROW)) {
		return node;
	} else if (parser->token.kind != BTO_TOKEN_LPAREN) {
		bto_parse_binding_type(parser, result);
		return node;
	}
	const SKDLocation at = parser->token.location;
	const BTOParseRule rule = bto_parse_type;
	*result =
		bto_parse_group(parser, BTO_TOKEN_LPAREN, BTO_TOKEN_RPAREN, rule, BTO_AST_TYPE_TUPLE, at);
	bto_parse_check_limit(parser, *result, (*result)->count, "a function returns at most {} values");
	bto_parse_end(parser, *result);
	if ((*result)->count == 1) {
		*result = bto_ast_child(*result, 0);
	}
	return node;
}

static void bto_parse_generic(BTOParser* parser, BTOASTNode** param) {
	bto_parse_named_decl(parser, BTO_AST_GENERIC, "a generic parameter name", param);
	if (bto_parse_accept(parser, BTO_TOKEN_COLON)) {
		bto_parse_type(parser, &bto_ast_expr(*param)->type);
	}
}

static void bto_parse_struct_param(BTOParser* parser, BTOASTNode** param) {
	bto_parse_expect(parser, BTO_TOKEN_CONST);
	bto_parse_named_decl(parser, BTO_AST_PARAM, "a parameter name", param);
	(*param)->op = BTO_TOKEN_CONST;
	bto_parse_expect(parser, BTO_TOKEN_COLON);
	bto_parse_type(parser, &bto_ast_expr(*param)->type);
}

static void bto_parse_with_param(BTOParser* parser, BTOASTNode** param) {
	bto_parse_named_decl(parser, BTO_AST_WITH_PARAM, "a name", param);
	bto_parse_expect(parser, BTO_TOKEN_COLON);
	bto_parse_type(parser, &bto_ast_expr(*param)->type);
}

static void bto_parse_with_type(BTOParser* parser, BTOASTNode** param) {
	*param = bto_parse_make_node(parser, BTO_AST_WITH_PARAM);
	if (parser->token.kind == BTO_TOKEN_IDENT && bto_parse_peek_char(parser) == ':') {
		bto_ast_ref(*param)->name = parser->token.text;
		bto_parse_advance(parser);
		bto_parse_expect(parser, BTO_TOKEN_COLON);
	}
	bto_parse_type(parser, &bto_ast_expr(*param)->type);
}

static BTOASTNode* bto_parse_with(BTOParser* parser, BTOParseRule rule) {
	const SKDLocation at = parser->token.location;
	if (!bto_parse_accept(parser, BTO_TOKEN_WITH)) {
		return SKD_NULLPTR;
	}
	BTOASTNode* const with =
		bto_parse_group(parser, BTO_TOKEN_LPAREN, BTO_TOKEN_RPAREN, rule, BTO_AST_WITH, at);
	bto_parse_end(parser, with);
	return with;
}

static void bto_parse_check_params(BTOParser* parser, const BTOASTNode* node, SKDLength count) {
	const SKDLength most = SKD_IR_PARAMS;
	bto_parse_check_most(parser, node, count, most, "functions can have at most {} parameters");
}

static BTOASTNode* bto_parse_requires(BTOParser* parser) {
	BTOASTNode* clause = SKD_NULLPTR;
	const SKDLocation at = parser->token.location;
	if (parser->token.kind != BTO_TOKEN_REQUIRES) {
		return SKD_NULLPTR;
	}
	parser->header = true;
	bto_parse_advance(parser);
	bto_parse_expr(parser, &clause);
	parser->header = false;
	return bto_parse_wrap(parser, BTO_AST_REQUIRES, at, clause);
}

static void bto_parse_field(BTOParser* parser, BTOASTNode** field) {
	if (parser->token.kind != BTO_TOKEN_ELLIPSIS) {
		bto_parse_named_decl(parser, BTO_AST_FIELD, "a field name", field);
		bto_parse_expect(parser, BTO_TOKEN_COLON);
	} else {
		*field = bto_parse_keyword(parser, BTO_AST_SPREAD);
	}
	bto_parse_type(parser, &bto_ast_expr(*field)->type);
	if ((*field)->kind == BTO_AST_FIELD) {
		bto_parse_append(*field, bto_parse_requires(parser));
	}
}

static void bto_parse_enumerator(BTOParser* parser, BTOASTNode** enumerator) {
	const SKDString doc = parser->token.as.doc;
	SKDString name = skd_string_make(SKD_NULLPTR, 0);
	BTOASTNode* const attrs = bto_parse_attrs(parser);
	BTOASTNode* value = SKD_NULLPTR;
	const SKDLocation loc = parser->token.location;
	bto_parse_name(parser, "an enumerator name", &name);
	if (bto_parse_accept(parser, BTO_TOKEN_ASSIGN)) {
		bto_parse_expr(parser, &value);
	}
	*enumerator = bto_parse_node(parser, BTO_AST_ENUMERATOR, loc, &value, value ? 1 : 0, 0);
	bto_parse_attach_attrs(*enumerator, attrs, doc);
	bto_ast_ref(*enumerator)->name = name;
}

static BTOASTNode* bto_parse_parameters(BTOParser* parser, BTOTokenKind open, BTOTokenKind close,
                                        BTOParseRule rule, BTOASTKind kind)
{
	if (parser->token.kind != open) {
		return SKD_NULLPTR;
	}
	BTOASTNode* const list = bto_parse_group(parser, open, close, rule, kind, parser->token.location);
	const SKDLength count = list->count;
	bto_parse_end(parser, list);
	bto_parse_check_limit(parser, list, count, "a declaration has at most {} generic parameters");
	return list;
}

static BTOASTNode* bto_parse_generics(BTOParser* parser) {
	const BTOTokenKind close = BTO_TOKEN_RBRACKET;
	const BTOParseRule rule = bto_parse_generic;
	return bto_parse_parameters(parser, BTO_TOKEN_LBRACKET, close, rule, BTO_AST_GENERICS);
}

#define bto_parse_aggregate(parser, kind, what, rule) \
	bto_parse_aggregate_((parser), BTO_AST_##kind, SKD_STRING(what), bto_parse_##rule)

static BTOASTNode* bto_parse_aggregate_(BTOParser* parser, BTOASTKind kind, SKDString what,
                                        BTOParseRule rule)
{
	const SKDLocation loc = parser->token.location;
	SKDString name = skd_string_make(SKD_NULLPTR, 0);
	BTOASTNode* parts[3] = { SKD_NULLPTR, SKD_NULLPTR, SKD_NULLPTR };
	BTOASTNode* type = SKD_NULLPTR;
	bto_parse_advance(parser);
	bto_parse_name_(parser, what, false, &name);
	if (kind == BTO_AST_STRUCT) {
		const BTOParseRule param_rule = bto_parse_struct_param;
		parts[1] = bto_parse_generics(parser);
		parts[0] =
			bto_parse_parameters(parser, BTO_TOKEN_LPAREN, BTO_TOKEN_RPAREN, param_rule, BTO_AST_PARAMS);
		parts[2] = bto_parse_requires(parser);
	} else if (bto_parse_accept(parser, BTO_TOKEN_COLON)) {
		bto_parse_type(parser, &type);
	}
	bto_parse_expect(parser, BTO_TOKEN_LBRACE);
	BTOASTNode* const node =
		bto_parse_list(parser, SKD_NULLPTR, BTO_TOKEN_RBRACE, rule, true, 3, kind, loc);
	bto_ast_ref(node)->name = name;
	bto_ast_expr(node)->type = type;
	for (SKDLength i = 0; i < 3; i++) {
		bto_parse_append(node, parts[i]);
	}
	return node;
}

static void bto_parse_type_declaration(BTOParser* parser, BTOASTNode** node) {
	if (parser->token.kind == BTO_TOKEN_ENUM) {
		*node = bto_parse_aggregate(parser, ENUM, "an enum name", enumerator);
	} else if (parser->token.kind == BTO_TOKEN_DOMAIN) {
		*node = bto_parse_aggregate(parser, DOMAIN, "a domain name", item);
	} else if (parser->token.kind == BTO_TOKEN_STRUCT) {
		*node = bto_parse_aggregate(parser, STRUCT, "a struct name", field);
	} else if (parser->token.kind == BTO_TOKEN_INTERFACE) {
		const SKDLocation at = parser->token.location;
		*node = bto_parse_poison_at(parser, BTO_AST_POISON_STMT, at);
		bto_parse_error_at(parser, at, "'interface' is reserved");
		bto_parse_attach_at(parser, at, SKD_DIAGNOSTIC_HELP,
			"use a struct for the inputs and outputs of a stage");
		bto_ast_stmt(*node)->target = bto_parse_aggregate(parser, STRUCT, "a struct name", field);
	} else {
		*node = bto_parse_keyword(parser, BTO_AST_ALIAS);
		bto_parse_name(parser, "a type name", &bto_ast_ref(*node)->name);
		bto_parse_expect(parser, BTO_TOKEN_ASSIGN);
		bto_parse_type(parser, &bto_ast_expr(*node)->type);
		bto_parse_expect(parser, BTO_TOKEN_SEMI);
	}
}

static void bto_parse_statement_body(BTOParser* parser, BTOASTNode** stmt) {
	const SKDLocation loc = parser->token.location;
	const BTOParseRule rule = bto_parse_item;
	BTOASTNode* expr = SKD_NULLPTR;
	switch (parser->token.kind) {
	case BTO_TOKEN_RETURN:
		*stmt = bto_parse_group(parser, BTO_TOKEN_RETURN, BTO_TOKEN_SEMI, rule, BTO_AST_RETURN, loc);
		break;
	case BTO_TOKEN_LET: case BTO_TOKEN_WITH: bto_parse_let(parser, stmt); break;
	case BTO_TOKEN_CONST:     bto_parse_compile_time(parser, true, stmt); break;
	case BTO_TOKEN_LBRACE:    bto_parse_block(parser, stmt); break;
	case BTO_TOKEN_IF:        bto_parse_if(parser, false, loc, stmt); break;
	case BTO_TOKEN_FOR:
		*stmt = bto_parse_headed(parser, BTO_AST_FOR, loc, bto_parse_for_head, 4);
		break;
	case BTO_TOKEN_THREAD: case BTO_TOKEN_SIMDGROUP: case BTO_TOKEN_WORKGROUP:
		bto_parse_scoped(parser, stmt);
		break;
	case BTO_TOKEN_BREAK:     bto_parse_jump(parser, BTO_AST_BREAK, stmt); break;
	case BTO_TOKEN_CONTINUE:  bto_parse_jump(parser, BTO_AST_CONTINUE, stmt); break;
	case BTO_TOKEN_KILL:      bto_parse_jump(parser, BTO_AST_KILL, stmt); break;
	case BTO_TOKEN_DEMOTE:    bto_parse_jump(parser, BTO_AST_DEMOTE, stmt); break;
	case BTO_TOKEN_ENUM: case BTO_TOKEN_DOMAIN: case BTO_TOKEN_STRUCT: case BTO_TOKEN_INTERFACE:
	case BTO_TOKEN_TYPE:      bto_parse_type_declaration(parser, stmt); break;
	default:
		bto_parse_expr(parser, &expr);
		*stmt = bto_parse_finish_simple(parser, expr, true);
		break;
	}
}

static void bto_parse_attributed(BTOParser* parser, BTOParseRule rule, BTOASTNode** node) {
	const SKDString doc = parser->token.as.doc;
	BTOASTNode* const attrs = bto_parse_attrs(parser);
	rule(parser, node);
	bto_parse_attach_attrs(*node, attrs, doc);
}

BTO_PARSE_GUARDED(statement, bto_parse_attributed(parser, bto_parse_statement_body, node))

static void bto_parse_block_rule(BTOParser* parser, BTOASTNode** block) {
	const SKDLocation loc = parser->token.location;
	const BTOParseRule rule = bto_parse_statement;
	bto_parse_expect(parser, BTO_TOKEN_LBRACE);
	*block =
		bto_parse_list(parser, SKD_NULLPTR, BTO_TOKEN_RBRACE, rule, false, 0, BTO_AST_BLOCK, loc);
}

BTO_PARSE_GUARDED(block, bto_parse_block_rule(parser, node))

static void bto_parse_function(BTOParser* parser, BTOASTNode** fn) {
	const SKDLocation loc = parser->token.location;
	SKDString name = skd_string_make(SKD_NULLPTR, 0);
	BTOASTNode* with = SKD_NULLPTR;
	BTOASTNode* body = SKD_NULLPTR;
	bto_parse_advance(parser);
	bto_parse_name(parser, "a function name", &name);
	BTOASTNode* const generics = bto_parse_generics(parser);
	*fn = bto_parse_signature(parser, BTO_AST_FN, loc, 4);
	bto_ast_ref(*fn)->name = name;
	const BTOASTNodes params = bto_ast_children(*fn);
	BTOASTNode* const* const first = skd_slice_begin(params);
	for (BTOASTNode* const* elem = first; elem != skd_slice_end(params); elem++) {
		if ((*elem)->op == BTO_TOKEN_SELF && elem != first) {
			bto_parse_error_at(parser, (*elem)->location[0], "'self' can only be the first parameter");
		}
	}
	(*fn)->op = skd_slice_length(params) != 0 && (*first)->op == BTO_TOKEN_SELF ? BTO_TOKEN_DOT : 0;
	with = bto_parse_with(parser, bto_parse_with_param);
	const SKDLength n_contexts = with ? with->count : 0;
	bto_parse_check_params(parser, *fn, skd_slice_length(params) + n_contexts);
	BTOASTNode* const requirement = bto_parse_requires(parser);
	if (parser->token.kind != BTO_TOKEN_SEMI) {
		bto_parse_block(parser, &body);
	}
	BTOASTNode* const parts[4] = { generics, with, requirement, body };
	for (SKDLength i = 0; i < 4; i++) {
		bto_parse_append(*fn, parts[i]);
	}
	if (!body) {
		bto_parse_expect(parser, BTO_TOKEN_SEMI);
	}
}

static void bto_parse_module(BTOParser* parser, BTOASTKind kind, SKDLocation loc, BTOASTNode** decl)
{
	*decl = bto_parse_make_node_at(parser, kind, loc);
	bto_parse_advance(parser);
	bto_parse_name(parser, "a module name", &bto_ast_ref(*decl)->name);
	bto_parse_expect(parser, BTO_TOKEN_SEMI);
}

static void bto_parse_declaration_body(BTOParser* parser, BTOASTNode** decl) {
	const SKDLocation location = parser->token.location;
	switch (parser->token.kind) {
	case BTO_TOKEN_MODULE:    bto_parse_module(parser, BTO_AST_MODULE, location, decl); break;
	case BTO_TOKEN_IMPORT:    bto_parse_module(parser, BTO_AST_IMPORT, location, decl); break;
	case BTO_TOKEN_USING:
		bto_parse_advance(parser);
		if (parser->token.kind == BTO_TOKEN_MODULE) {
			bto_parse_module(parser, BTO_AST_USING_MODULE, location, decl);
		} else {
			*decl = bto_parse_make_node_at(parser, BTO_AST_USING, location);
			bto_parse_name(parser, "a qualified name", &bto_ast_ref(*decl)->name);
			bto_parse_expect(parser, BTO_TOKEN_SEMI);
		}
		break;
	case BTO_TOKEN_FN:        bto_parse_function(parser, decl); break;
	case BTO_TOKEN_CONST:     bto_parse_compile_time(parser, false, decl); break;
	case BTO_TOKEN_FEATURE:
		*decl = bto_parse_aggregate(parser, STRUCT, "a feature name", field);
		(*decl)->op = BTO_TOKEN_FEATURE;
		break;
	case BTO_TOKEN_ENUM: case BTO_TOKEN_DOMAIN: case BTO_TOKEN_STRUCT: case BTO_TOKEN_INTERFACE:
	case BTO_TOKEN_TYPE:      bto_parse_type_declaration(parser, decl); break;
	default:                  bto_parse_poison(parser, POISON_STMT, "a declaration", decl); break;
	}
}

BTO_PARSE_GUARDED(declaration, bto_parse_attributed(parser, bto_parse_declaration_body, node))

static void bto_parse_execute(SKDStack* stack, void* udata) {
	(void)stack;
	BTOParser* const parser = (BTOParser*)udata;
	BTOAST* const ast = parser->ast;
	const SKDFilesystem* const filesystem = parser->ctx->system->filesystem;
	const SKDAllocator* const allocator = &ast->arena.allocator;
	bto_lex_init(&parser->lexer, ast->source);
	skd_lines_init(parser->ctx, &ast->lines, allocator, ast->source);
	skd_map_new(parser->ctx, &ast->provided, allocator, skd_acquire_seed(parser->ctx), 8);
	const SKDStatus resolved = filesystem
		? skd_file_abspath(filesystem, ast->name, allocator, &ast->path)
		: SKD_STATUS_OK;
	if (resolved == SKD_STATUS_OOM) {
		skd_raise(parser->ctx, SKD_STATUS_OOM);
	}
	bto_parse_advance(parser);
	const BTOParseRule rule = bto_parse_declaration;
	BTOASTNode* const root =
		bto_parse_list(parser, SKD_NULLPTR, BTO_TOKEN_EOF, rule, false, 0, BTO_AST_ROOT, 0);
	SKDHashState hash;
	skd_hash_begin(&hash, SKD_HASH_SHA256);
	skd_hash_update(&hash, skd_slice_data(ast->source), skd_string_length(ast->source));
	ast->hash = skd_hash_final(&hash);
	root->location[1] = (SKDLocation)skd_string_length(ast->source);
	ast->root = root;
}

SKDStatus bto_parse_syntax(SKDString name, SKDString source, BTOAST* ast, SKDContext* ctx) {
	BTOParser parser;
	bto_ast_init(ast, ctx);
	skd_memory_fill(&parser, 0, sizeof parser);
	parser.ast = ast;
	parser.ctx = ctx;
	ast->name = name;
	ast->source = source;
	if (skd_string_length(source) >= (SKDLength)SKD_LOCATION_NONE) {
		const SKDDiagnostic diag = bto_ast_diagnostic(ast, SKD_STATUS_INVALID, SKD_LOCATION_NONE);
		skd_report(ctx, diag, "source does not fit in the location space");
		return SKD_STATUS_INVALID;
	}
	skd_profile_begin(ctx, SKD_STRING("parse"));
	const SKDStatus status = skd_context_execute(ctx, bto_parse_execute, &parser);
	return skd_profile_end(ctx, status == SKD_STATUS_OK ? parser.status : status);
}

static const BTOASTNode* bto_ast_next(const BTOASTNode* node, SKDLength* at) {
	const BTOASTNodes attrs = bto_ast_attrs(node);
	const SKDLength n_attrs = skd_slice_length(attrs);
	const BTOASTNode* const type = bto_ast_type(node);
	for (SKDLength n = 1 + n_attrs + node->count; *at < n;) {
		const SKDLength i = (*at)++;
		const BTOASTNode* const part = i == 0
			? type
			: (i <= n_attrs ? skd_slice_load(attrs, i - 1) : bto_ast_child(node, i - 1 - n_attrs));
		if (part) {
			return part;
		}
	}
	return SKD_NULLPTR;
}

const BTOASTNode* bto_ast_find(const BTOASTNode* node, SKDLocation offset) {
	SKDLength at = 0;
	for (const BTOASTNode* part = bto_ast_next(node, &at); part; part = bto_ast_next(node, &at)) {
		const BTOASTNode* const found = bto_ast_find(part, offset);
		if (found) {
			return found;
		}
	}
	return offset < node->location[0] || offset >= node->location[1] ? SKD_NULLPTR : node;
}

SKDDiagnostic bto_ast_diagnostic(const BTOAST* ast, SKDStatus status, SKDLocation loc) {
	const SKDBool inside = loc != SKD_LOCATION_NONE && loc <= skd_string_length(ast->source);
	return skd_diagnostic_make(status, ast->name, &ast->lines, inside ? loc : SKD_OFFSET_NONE);
}

SKDDiagnostic bto_ast_locate(const void* udata, SKDLocation at) {
	return bto_ast_diagnostic((const BTOAST*)udata, SKD_STATUS_SEMA, at);
}

SKDDiagnostic bto_ast_attach(const BTOAST* ast, SKDStatus status, SKDLocation loc,
                             SKDDiagnosticKind kind)
{
	SKDDiagnostic diagnostic = bto_ast_diagnostic(ast, status, loc);
	diagnostic.kind = kind;
	return diagnostic;
}

static SKDBool bto_ast_is_flat(const BTOASTNode* node) {
	SKDLength at = 0;
	for (const BTOASTNode* part = bto_ast_next(node, &at); part; part = bto_ast_next(node, &at)) {
		SKDLength inner = 0;
		if (bto_ast_next(part, &inner)) {
			return false;
		}
	}
	return true;
}

static void bto_ast_print_node(SKDStream* stream, const BTOASTNode* node, SKDUint32 depth,
                               SKDBool same_line)
{
	SKDLength at = 0;
	const SKDBool flat = bto_ast_is_flat(node);
	if (depth != 0) {
		skd_stream_print_char(stream, same_line ? ' ' : '\n');
	}
	skd_stream_print_repeat(stream, ' ', same_line ? 0 : depth * 2);
	const SKDString text = bto_ast_text(node);
	const SKDString value = skd_string_length(text) != 0 || !node->op
		? text
		: bto_token_row(bto_ast_operator(node))->text;
	skd_fmt(stream, "({}", BTO_AST_KINDS[node->kind].text);
	if (skd_string_length(value) != 0) {
		skd_fmt(stream, " '{}'", value);
	}
	if (node->resolved->kind != SKD_TYPE_KIND_POISON) {
		skd_fmt(stream, " <{}>", node->resolved);
	}
	for (SKDString doc = bto_ast_doc(node), line; bto_lex_split_doc_line(&doc, &line);) {
		skd_fmt(stream, " /// '{}'", line);
	}
	for (const BTOASTNode* part = bto_ast_next(node, &at); part; part = bto_ast_next(node, &at)) {
		bto_ast_print_node(stream, part, depth + 1, flat);
	}
	skd_stream_print_char(stream, ')');
}

void bto_ast_print(SKDStream* stream, const BTOAST* ast) {
	bto_ast_print_node(stream, ast->root, 0, false);
	skd_stream_print_char(stream, '\n');
}
