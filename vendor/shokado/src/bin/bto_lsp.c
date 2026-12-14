#include "bto_host.h"

#define LSP_MAX_DEPTH          64
#define LSP_MAX_CONTENT_LENGTH ((SKDLength)64 << 20)

typedef struct Document Document;
typedef struct Server   Server;
typedef struct Check    Check;

struct Document {
	SKDString uri;
	SKDString path;
	SKDString text;
	SKDLines  lines; // where each line of the text starts, line 0 at 0 for the client
	Check*    check;
};

struct Server {
	SKDAllocator     heap;
	SKDVec(Document) documents; // backed by Server::heap, strings, lines, and check of each document included
	SKDString        paths[HOST_LIMIT];
	SKDLength        n_paths;
	SKDBool          shutdown;
};

struct Check {
	Host            host;
	HostImports     imports;
	BTOAST          ast;
	const Document* document;
	SKDStream*      out;
	SKDLength       n_diagnostics;
};

static SKDLength json_skip_space(SKDString text, SKDLength at) {
	while (skd_char_is_space(skd_string_at(text, at))) {
		at++;
	}
	return at;
}

static SKDLength json_skip_value(SKDString text, SKDLength at, SKDUint32 depth) {
	const SKDString ends = SKD_STRING(",:]} \t\r\n");
	at = json_skip_space(text, at);
	const SKDUint8 open = skd_string_at(text, at);
	if (at >= skd_string_length(text)) {
		return SKD_LENGTH_MAX;
	} else if (open == '"') {
		for (at++; at < skd_string_length(text) && skd_slice_load(text, at) != '"'; at++) {
			at += skd_slice_load(text, at) == '\\';
		}
		return at < skd_string_length(text) ? at + 1 : SKD_LENGTH_MAX;
	} else if (open != '{' && open != '[') {
		const SKDLength start = at;
		while (at < skd_string_length(text)
		    && skd_string_index(ends, skd_slice_load(text, at)) == skd_string_length(ends))
		{
			at++;
		}
		return at != start ? at : SKD_LENGTH_MAX;
	}
	const SKDUint8 close = open == '{' ? '}' : ']';
	at = json_skip_space(text, at + 1);
	if (depth == 0) {
		return SKD_LENGTH_MAX;
	} else if (skd_string_at(text, at) == close) {
		return at + 1;
	}
	while (at < skd_string_length(text)) {
		if (open == '{') {
			const SKDBool named = skd_string_at(text, at) == '"';
			at = named ? json_skip_space(text, json_skip_value(text, at, 0)) : SKD_LENGTH_MAX;
			at = skd_string_at(text, at) == ':' ? at + 1 : SKD_LENGTH_MAX;
		}
		at = json_skip_space(text, json_skip_value(text, at, depth - 1));
		if (skd_string_at(text, at) == close) {
			return at + 1;
		}
		at = skd_string_at(text, at) == ',' ? json_skip_space(text, at + 1) : SKD_LENGTH_MAX;
	}
	return SKD_LENGTH_MAX;
}

#define json_member(object, key) json_member_((object), SKD_STRING(key))

static SKDString json_member_(SKDString object, SKDString key) {
	SKDLength at = json_skip_space(object, 0);
	if (skd_string_at(object, at) != '{') {
		return skd_string_make(SKD_NULLPTR, 0);
	}
	for (at = json_skip_space(object, at + 1); skd_string_at(object, at) == '"';) {
		const SKDLength name = json_skip_value(object, at, 0);
		const SKDLength colon = json_skip_space(object, name);
		const SKDLength start = json_skip_space(object, colon + 1);
		const SKDLength end = json_skip_value(object, start, LSP_MAX_DEPTH);
		if (skd_string_at(object, colon) != ':' || end > skd_string_length(object)) {
			break;
		} else if (skd_string_equal(skd_string_slice(object, at + 1, name - at - 2), key)) {
			return skd_string_slice(object, start, end - start);
		}
		at = json_skip_space(object, end);
		at = skd_string_at(object, at) == ','
			? json_skip_space(object, at + 1)
			: skd_string_length(object);
	}
	return skd_string_make(SKD_NULLPTR, 0);
}

static SKDString json_last(SKDString array) {
	SKDString last = skd_string_make(SKD_NULLPTR, 0);
	SKDLength at = json_skip_space(array, 0);
	if (skd_string_at(array, at) != '[') {
		return last;
	}
	at = json_skip_space(array, at + 1);
	while (at < skd_string_length(array) && skd_slice_load(array, at) != ']') {
		const SKDLength end = json_skip_value(array, at, LSP_MAX_DEPTH);
		if (end > skd_string_length(array)) {
			return skd_string_make(SKD_NULLPTR, 0);
		}
		last = skd_string_slice(array, at, end - at);
		at = json_skip_space(array, end);
		at = skd_string_at(array, at) == ',' ? json_skip_space(array, at + 1) : at;
	}
	return last;
}

#define json_is(value, text) json_is_((value), SKD_STRING(text))

static SKDBool json_is_(SKDString value, SKDString text) {
	return skd_string_length(value) == skd_string_length(text) + 2 && *skd_slice_data(value) == '"'
	    && skd_string_equal(skd_string_slice(value, 1, skd_string_length(text)), text);
}

static SKDLength json_number(SKDString value) {
	SKDLength number = 0;
	for (SKDLength i = 0; skd_char_is_digit(skd_string_at(value, i)); i++) {
		number = number * 10 + (SKDLength)(skd_slice_load(value, i) - '0');
	}
	return number;
}

static SKDUint32 json_hex(SKDString text, SKDLength at) {
	SKDUint32 code = 0;
	for (SKDLength i = 0; i < 4; i++) {
		code = code << 4 | (skd_char_digit(skd_string_at(text, at + i)) & 0xf);
	}
	return code;
}

static SKDLength json_encode_utf8(SKDUint8* out, SKDUint32 code) {
	static const SKDUint8 LEADS[] = { 0, 0, 0xc0, 0xe0, 0xf0 };
	const SKDLength length = 1 + (code >= 0x80) + (code >= 0x800) + (code >= 0x10000);
	for (SKDLength i = length - 1; i > 0; i--) {
		out[i] = (SKDUint8)(0x80 | (code & 0x3f));
		code >>= 6;
	}
	out[0] = (SKDUint8)(LEADS[length] | code);
	return length;
}

static SKDString json_string(SKDString value, SKDArena* arena) {
	SKDUint8* const out = skd_string_length(value) >= 2 && *skd_slice_data(value) == '"'
		? (SKDUint8*)skd_arena_alloc(arena, skd_string_length(value), 1)
		: SKD_NULLPTR;
	SKDLength n = 0;
	if (!out) {
		return skd_string_make(SKD_NULLPTR, 0);
	}
	for (SKDLength end = skd_string_length(value), at = 1; at + 1 < end; at++) {
		const SKDUint8 c = skd_slice_load(value, at);
		const SKDUint8 next = skd_string_at(value, at + 1);
		SKDUint32 code = json_hex(value, at + 2);
		if (c != '\\') {
			out[n++] = c;
		} else if (next == 'u') {
			const SKDBool pair = code >= 0xd800 && code < 0xdc00 && skd_string_at(value, at + 6) == '\\'
			                  && skd_string_at(value, at + 7) == 'u';
			const SKDUint32 low = json_hex(value, at + 8);
			code = pair ? 0x10000 + ((code - 0xd800) << 10) + ((low - 0xdc00) & 0x3ff) : code;
			n += json_encode_utf8(out + n, code);
			at += pair ? 11 : 5;
		} else {
			const SKDLength escape = skd_string_index(SKD_STRING("nrtbf"), next);
			out[n++] = escape < 5 ? (SKDUint8)"\n\r\t\b\f"[escape] : next;
			at++;
		}
	}
	return skd_string_make(out, n);
}

static void json_print_string(SKDStream* out, SKDString text) {
	skd_stream_print_char(out, '"');
	for skd_slice_each(const SKDUint8, elem, text) {
		const SKDUint8 c = *elem;
		if (c == '"' || c == '\\') {
			skd_stream_print_char(out, '\\');
			skd_stream_print_char(out, c);
		} else if (c < 0x20) {
			skd_stream_print(out, SKD_STRING("\\u00"));
			skd_stream_print_base(out, c, 16, 2);
		} else {
			skd_stream_print_char(out, c);
		}
	}
	skd_stream_print_char(out, '"');
}

static void lsp_send(SKDBufferStream* reply) {
	SKDStream* const out = host_stdout();
	SKDString body;
	if (skd_buffer_stream_result(reply, &body) == SKD_STATUS_OK) {
		skd_fmt(out, "Content-Length: {}\r\n\r\n", (SKDUint64)skd_string_length(body));
		skd_stream_write(out, skd_slice_data(body), skd_string_length(body));
		host_flush();
	}
	skd_buffer_stream_fini(reply);
}

static SKDBool lsp_read_line(SKDUint8* buffer, SKDLength capacity, SKDString* line) {
	SKDUint8 c = 0;
	SKDLength length = 0;
	while (skd_stream_read(host_stdin(), &c, 1) == 1 && c != '\n') {
		if (length < capacity) {
			buffer[length++] = c;
		}
	}
	*line = skd_string_make(buffer, length);
	return c == '\n';
}

static SKDString lsp_receive(SKDArena* arena) {
	SKDUint8 buffer[256];
	SKDString line;
	SKDLength size = 0;
	SKDBool sized = false;
	while (lsp_read_line(buffer, sizeof buffer, &line)) {
		if (skd_string_length(line) == 0 || skd_string_equal(line, SKD_STRING("\r"))) {
			SKDUint8* const body = sized && size <= LSP_MAX_CONTENT_LENGTH
				? (SKDUint8*)skd_arena_alloc(arena, size + 1, 1)
				: SKD_NULLPTR;
			if (body) {
				skd_stream_read_exact(host_stdin(), body, size);
			}
			const SKDBool read = body && skd_stream_status(host_stdin()) == SKD_STATUS_OK;
			return skd_string_make(read ? body : SKD_NULLPTR, read ? size : 0);
		} else if (skd_string_begins(line, SKD_STRING("Content-Length:"))) {
			size = json_number(skd_string_drop(line, json_skip_space(line, 15)));
			sized = true;
		}
	}
	return skd_string_make(SKD_NULLPTR, 0);
}

static void lsp_print_position(SKDStream* out, const Document* document, SKDLength offset) {
	const SKDString text = document->text;
	SKDUint32 line = 0;
	SKDUint32 column = 0;
	SKDUint64 character = 0;
	offset = SKD_MIN(offset, skd_string_length(text));
	skd_lines_find(&document->lines, offset, &line, &column);
	for (SKDLength i = offset + 1 - column; i < offset; i++) {
		const SKDUint8 c = skd_slice_load(text, i);
		character += ((c & 0xc0) != 0x80) + (c >= 0xf0);
	}
	skd_fmt(out, "{{\"line\":{},\"character\":{}}}", (SKDUint64)line - 1, character);
}

static void lsp_print_range(SKDStream* out, const Document* document, SKDLength start,
                            SKDLength end)
{
	skd_stream_print(out, SKD_STRING("{\"start\":"));
	lsp_print_position(out, document, start);
	skd_stream_print(out, SKD_STRING(",\"end\":"));
	lsp_print_position(out, document, end);
	skd_stream_print_char(out, '}');
}

static SKDBool lsp_named(SKDString text, const BTOASTNode* node) {
	const SKDString name = bto_ast_text(node);
	return skd_string_length(name) != 0 && skd_slice_data(name) >= skd_slice_data(text)
	    && skd_slice_end(name) <= skd_slice_end(text);
}

static void lsp_print_name_range(SKDStream* out, const Document* document, const BTOASTNode* node) {
	const SKDString text = document->text;
	const SKDString name = bto_ast_text(node);
	const SKDBool named = lsp_named(text, node);
	const SKDLength start = named
		? (SKDLength)(skd_slice_data(name) - skd_slice_data(text))
		: node->location[0];
	const SKDLength end = named ? start + skd_string_length(name) : node->location[1];
	lsp_print_range(out, document, start, end);
}

static const SKDUint8 LSP_SEVERITIES[] = {
#define SKD(name, text, lsp) lsp,
#include "tab/diagnostic.inl"
};

static void lsp_display(void* udata, const SKDDiagnostic* diagnostic) {
	Check* const check = (Check*)udata;
	SKDStream* const out = check->out;
	const SKDString text = check->document->text;
	const SKDBool here = diagnostic->offset != SKD_OFFSET_NONE
	                  && skd_string_equal(diagnostic->file, check->document->path);
	const SKDLength offset = here ? (SKDLength)diagnostic->offset : 0;
	SKDLength end = offset;
	SKDUint8 c = skd_string_at(text, end);
	while (skd_char_is_alnum(c) || c == ':') {
		c = skd_string_at(text, ++end);
	}
	end += end == offset && end < skd_string_length(text) && !skd_char_is_break(c);
	skd_stream_print(out, check->n_diagnostics++ ? SKD_STRING(",") : SKD_STRING(""));
	skd_stream_print(out, SKD_STRING("{\"range\":"));
	lsp_print_range(out, check->document, offset, here ? end : 0);
	skd_fmt(out, ",\"severity\":{},\"source\":\"bento\",\"message\":",
		LSP_SEVERITIES[diagnostic->kind]);
	if (here || skd_string_length(diagnostic->file) == 0) {
		json_print_string(out, diagnostic->message);
	} else {
		SKDBufferStream message;
		SKDString joined;
		const SKDAllocator* const system = check->host.system.allocator;
		SKDStream* const stream = skd_buffer_stream_init(&message, SKD_NULLPTR, system);
		skd_fmt(stream, "{}: {}", diagnostic->file, diagnostic->message);
		if (skd_buffer_stream_result(&message, &joined) == SKD_STATUS_OK) {
			json_print_string(out, joined);
		}
		skd_buffer_stream_fini(&message);
	}
	skd_stream_print_char(out, '}');
}

static void lsp_check_init(Check* check, const Server* server, const Document* document,
                           SKDStream* out)
{
	check->document = document;
	check->out = out;
	check->n_diagnostics = 0;
	host_init(&check->host);
	check->host.reporter.display = lsp_display;
	check->host.reporter.udata = check;
	host_imports_init(&check->imports);
	for (SKDLength n = server->n_paths, i = 0; i < n; i++) {
		host_add_search_path(&check->imports, server->paths[i]);
	}
	check->host.file = document->path;
	host_parse(&check->host, &check->imports, document->text, &check->ast, SKD_NULLPTR);
}

static void lsp_check_fini(Check* check) {
	bto_ast_fini(&check->ast);
	host_imports_fini(&check->imports);
	host_fini(&check->host);
}

static void lsp_check_delete(const Server* server, Document* document) {
	if (document->check) {
		lsp_check_fini(document->check);
		SKD_FREE(&server->heap, document->check, Check);
		document->check = SKD_NULLPTR;
	}
}

static void lsp_publish(const Server* server, SKDString uri, Document* document) {
	SKDBufferStream reply;
	SKDStream* const out = skd_buffer_stream_init(&reply, SKD_NULLPTR, &server->heap);
	skd_stream_print(out, SKD_STRING("{\"jsonrpc\":\"2.0\",\"method\":"
		"\"textDocument/publishDiagnostics\",\"params\":{\"uri\":"));
	json_print_string(out, uri);
	skd_stream_print(out, SKD_STRING(",\"diagnostics\":["));
	Check* const check = document ? SKD_ALLOC(SKD_NULLPTR, &server->heap, Check, true) : SKD_NULLPTR;
	if (check) {
		lsp_check_init(check, server, document, out);
		document->check = check;
	}
	skd_stream_print(out, SKD_STRING("]}}"));
	lsp_send(&reply);
}

static SKDBool lsp_declares(const BTOASTNode* node) {
	switch (node->kind) {
	case BTO_AST_FN: case BTO_AST_CONST: case BTO_AST_STRUCT: case BTO_AST_ENUM: case BTO_AST_DOMAIN:
	case BTO_AST_ALIAS: case BTO_AST_PARAM: case BTO_AST_WITH_PARAM: case BTO_AST_FIELD:
	case BTO_AST_ENUMERATOR: case BTO_AST_DECL: return true;
	default: return false;
	}
}

static const BTOASTNode* lsp_target(const BTOASTNode* node) {
	const SKDBool refers = node->kind == BTO_AST_IDENT || node->kind == BTO_AST_TYPE_NAME
	                    || node->kind == BTO_AST_SELECTOR || node->kind == BTO_AST_FIELD_EXPR;
	const BTOASTNode* const target = refers ? bto_ast_expr(node)->target : SKD_NULLPTR;
	return target && lsp_declares(target) ? target : SKD_NULLPTR;
}

static void lsp_print_hover(const Server* server, const Document* document, const BTOASTNode* node,
                            SKDStream* out)
{
	const BTOASTNode* const target = node ? lsp_target(node) : SKD_NULLPTR;
	const BTOASTNode* const decl = !target && node && lsp_declares(node) ? node : target;
	if (!node || (node->resolved->kind == SKD_TYPE_KIND_POISON && !decl)) {
		skd_stream_print(out, SKD_STRING("null"));
		return;
	}
	const SKDString name = bto_ast_text(decl ? decl : node);
	const SKDType* const type = decl ? decl->resolved : node->resolved;
	SKDBufferStream text;
	SKDString contents;
	SKDStream* const stream = skd_buffer_stream_init(&text, SKD_NULLPTR, &server->heap);
	skd_stream_print(stream, SKD_STRING("```bento\n"));
	if (decl && decl->kind == BTO_AST_STRUCT) {
		skd_fmt(stream, "struct {}", name);
	} else if (decl && decl->kind == BTO_AST_ENUM) {
		skd_fmt(stream, "enum {}", name);
	} else if (decl && decl->kind == BTO_AST_DOMAIN) {
		skd_fmt(stream, "domain {} : {}", name, type ? skd_type_underlying(type) : type);
	} else if (decl && decl->kind == BTO_AST_ALIAS) {
		skd_fmt(stream, "type {} = {}", name, type);
	} else if (skd_string_length(name) != 0) {
		skd_fmt(stream, "{}: {}", name, type);
	} else {
		skd_fmt(stream, "{}", type);
	}
	skd_stream_print(stream, SKD_STRING("\n```"));
	SKDString doc = decl ? bto_ast_doc(decl) : skd_string_make(SKD_NULLPTR, 0);
	for (SKDString line; bto_lex_split_doc_line(&doc, &line);) {
		skd_fmt(stream, "\n{}", line);
	}
	skd_stream_print(out, SKD_STRING("{\"contents\":{\"kind\":\"markdown\",\"value\":"));
	if (skd_buffer_stream_result(&text, &contents) == SKD_STATUS_OK) {
		json_print_string(out, contents);
	} else {
		skd_stream_print(out, SKD_STRING("\"\""));
	}
	skd_buffer_stream_fini(&text);
	skd_stream_print(out, SKD_STRING("},\"range\":"));
	lsp_print_range(out, document, node->location[0], node->location[1]);
	skd_stream_print_char(out, '}');
}

static SKDUint32 lsp_symbol_kind(const BTOASTNode* node) {
	switch (node->kind) {
	case BTO_AST_FN:         return bto_ast_method(node) ? 6 : 12;
	case BTO_AST_CONST:      return 14;
	case BTO_AST_STRUCT:     return 23;
	case BTO_AST_ENUM:       return 10;
	case BTO_AST_DOMAIN:     return 10;
	case BTO_AST_ALIAS:      return 5;
	case BTO_AST_FIELD:      return 8;
	case BTO_AST_ENUMERATOR: return 22;
	default:                 return 0;
	}
}

static void lsp_print_symbols(SKDStream* out, const Document* document, BTOASTNodes nodes,
                              SKDUint32 depth)
{
	SKDBool first = true;
	skd_stream_print_char(out, '[');
	for skd_slice_each(BTOASTNode* const, elem, nodes) {
		const BTOASTNode* const node = *elem;
		const SKDUint32 kind = lsp_symbol_kind(node);
		const SKDBool owns = node->kind == BTO_AST_STRUCT || node->kind == BTO_AST_ENUM;
		if (kind == 0 || skd_string_length(bto_ast_ref(node)->name) == 0) {
			continue;
		}
		skd_stream_print(out, first ? SKD_STRING("{\"name\":") : SKD_STRING(",{\"name\":"));
		first = false;
		json_print_string(out, bto_ast_ref(node)->name);
		skd_fmt(out, ",\"kind\":{},\"range\":", kind);
		lsp_print_range(out, document, node->location[0], node->location[1]);
		skd_stream_print(out, SKD_STRING(",\"selectionRange\":"));
		lsp_print_name_range(out, document, node);
		if (owns && depth == 0) {
			skd_stream_print(out, SKD_STRING(",\"children\":"));
			lsp_print_symbols(out, document, bto_ast_children(node), depth + 1);
		}
		skd_stream_print_char(out, '}');
	}
	skd_stream_print_char(out, ']');
}

static SKDLength lsp_find(const Server* server, SKDString uri) {
	for skd_vec_enumerate(i, server->documents) {
		if (skd_string_equal(server->documents[i].uri, uri)) {
			return i;
		}
	}
	return skd_vec_length(server->documents);
}

static void lsp_free(Server* server, SKDString* string) {
	skd_free(&server->heap, skd_slice_data(*string), skd_string_length(*string), 1);
	*string = skd_string_make(SKD_NULLPTR, 0);
}

static void lsp_free_lines(Server* server, Document* document) {
	const SKDLocations starts = document->lines.starts;
	SKD_FREE_ARRAY(&server->heap, skd_slice_data(starts), SKDLocation, skd_slice_length(starts));
	skd_memory_fill(&document->lines, 0, sizeof document->lines);
}

static void lsp_close(Server* server, Document* document) {
	lsp_check_delete(server, document);
	lsp_free(server, &document->uri);
	lsp_free(server, &document->path);
	lsp_free(server, &document->text);
	lsp_free_lines(server, document);
	*document = skd_vec_pop(server->documents);
}

static SKDString lsp_uri(SKDString params, SKDArena* arena) {
	return json_string(json_member(json_member(params, "textDocument"), "uri"), arena);
}

static Document* lsp_add(Server* server, SKDString uri, SKDString path) {
	Document fresh;
	skd_memory_fill(&fresh, 0, sizeof fresh);
	if (skd_slice_clone(SKD_NULLPTR, &fresh.uri, &server->heap, uri)
	 && skd_slice_clone(SKD_NULLPTR, &fresh.path, &server->heap, path)
	 && skd_vec_push(SKD_NULLPTR, server->documents, fresh))
	{
		return &skd_vec_last(server->documents);
	}
	lsp_free(server, &fresh.uri);
	lsp_free(server, &fresh.path);
	return SKD_NULLPTR;
}

static void lsp_sync(Server* server, SKDString params, SKDString text, SKDArena* arena) {
	const SKDString scheme = SKD_STRING("file://");
	const SKDLength length = skd_string_length(scheme);
	const SKDString uri = lsp_uri(params, arena);
	SKDString rest = skd_string_begins(uri, scheme) ? skd_string_drop(uri, length) : uri;
	SKDUint8* const data = (SKDUint8*)skd_arena_alloc(arena, skd_string_length(rest) + 1, 1);
	SKDLength n = 0;
#if defined(_WIN32)
	rest = skd_string_at(rest, 0) == '/' && skd_string_at(rest, 2) == ':'
		? skd_string_drop(rest, 1)
		: rest;
#endif
	for (SKDLength end = skd_string_length(rest), at = 0; data && at < end; at++) {
		const SKDUint32 high = skd_char_digit(skd_string_at(rest, at + 1));
		const SKDUint32 low = skd_char_digit(skd_string_at(rest, at + 2));
		const SKDBool coded = skd_slice_load(rest, at) == '%' && high < 16 && low < 16;
		data[n++] = coded ? (SKDUint8)(high << 4 | low) : skd_slice_load(rest, at);
		at += coded ? 2 : 0;
	}
	const SKDString path = skd_string_make(data, n);
	const SKDString contents = json_string(text, arena);
	if (!skd_slice_data(uri) || !data || !skd_slice_data(contents)) {
		return;
	}
	const SKDLength at = lsp_find(server, uri);
	Document* const found = at < skd_vec_length(server->documents)
		? &server->documents[at]
		: lsp_add(server, uri, path);
	if (!found) {
		return;
	}
	lsp_check_delete(server, found);
	lsp_free(server, &found->text);
	lsp_free_lines(server, found);
	if (skd_slice_clone(SKD_NULLPTR, &found->text, &server->heap, contents)
	 && skd_lines_init(SKD_NULLPTR, &found->lines, &server->heap, found->text))
	{
		skd_slice_store(found->lines.starts, 0, 0);
		lsp_publish(server, found->uri, found);
	} else {
		lsp_close(server, found);
	}
}

static void lsp_answer_request(const Server* server, SKDString method, SKDString id,
                               SKDString params, SKDArena* arena)
{
	SKDBufferStream reply;
	SKDStream* const out = skd_buffer_stream_init(&reply, SKD_NULLPTR, &server->heap);
	const SKDLength found = lsp_find(server, lsp_uri(params, arena));
	const Document* const document = found < skd_vec_length(server->documents)
		? &server->documents[found]
		: SKD_NULLPTR;
	skd_fmt(out, "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":", id);
	if (!document) {
		skd_stream_print(out, SKD_STRING("null"));
	} else {
		const SKDString text = document->text;
		const SKDString position = json_member(params, "position");
		const SKDLength line = json_number(json_member(position, "line"));
		const SKDLength character = json_number(json_member(position, "character"));
		const SKDLength length = skd_string_length(text);
		const BTOASTNode* const root = document->check ? document->check->ast.root : SKD_NULLPTR;
		const SKDLocations starts = document->lines.starts;
		SKDLength at = line < skd_slice_length(starts) ? skd_slice_load(starts, line) : length;
		for (SKDLength units = 0; at < length && units < character; at++) {
			const SKDUint8 c = skd_slice_load(text, at);
			if (skd_char_is_break(c)) {
				break;
			}
			units += ((c & 0xc0) != 0x80) + (c >= 0xf0);
		}
		while (at < length && (skd_slice_load(text, at) & 0xc0) == 0x80) {
			at++;
		}
		const BTOASTNode* const node = root ? bto_ast_find(root, (SKDLocation)at) : SKD_NULLPTR;
		if (json_is(method, "textDocument/hover")) {
			lsp_print_hover(server, document, node, out);
		} else if (json_is(method, "textDocument/definition")) {
			const BTOASTNode* const target = node ? lsp_target(node) : SKD_NULLPTR;
			if (!target || !lsp_named(text, target)) {
				skd_stream_print(out, SKD_STRING("null"));
			} else {
				skd_stream_print(out, SKD_STRING("{\"uri\":"));
				json_print_string(out, document->uri);
				skd_stream_print(out, SKD_STRING(",\"range\":"));
				lsp_print_name_range(out, document, target);
				skd_stream_print_char(out, '}');
			}
		} else if (root) {
			lsp_print_symbols(out, document, bto_ast_children(root), 0);
		} else {
			skd_stream_print(out, SKD_STRING("[]"));
		}
	}
	skd_stream_print_char(out, '}');
	lsp_send(&reply);
}

static void lsp_reply(const Server* server, SKDString id, SKDString result, SKDString error) {
	SKDBufferStream reply;
	SKDStream* const out = skd_buffer_stream_init(&reply, SKD_NULLPTR, &server->heap);
	skd_fmt(out, "{{\"jsonrpc\":\"2.0\",\"id\":{}", id);
	if (skd_string_length(result) != 0) {
		skd_fmt(out, ",\"result\":{}}}", result);
	} else {
		skd_stream_print(out, SKD_STRING(",\"error\":{\"code\":-32601,\"message\":"));
		json_print_string(out, error);
		skd_stream_print(out, SKD_STRING("}}"));
	}
	lsp_send(&reply);
}

static SKDBool lsp_search_path(SKDString name, SKDString value, void* target) {
	Server* const server = (Server*)target;
	if (skd_string_length(value) == 0) {
		skd_fmt(host_stderr(), "{}: empty value\n", name);
		return false;
	} else if (server->n_paths == HOST_LIMIT - 1) {
		skd_fmt(host_stderr(), "{}: too many search paths\n", name);
		return false;
	}
	server->paths[server->n_paths++] = value;
	return true;
}

int main(int argc, char** argv) {
	const SKDString none = skd_string_make(SKD_NULLPTR, 0);
	Server server;
	SKDArena arena;
	skd_memory_fill(&server, 0, sizeof server);
	server.heap = host_heap();
	const HostOption opts[] = {
		HOST_OPTION_CUSTOM("-i", "DIR", &server, lsp_search_path)
	};
	const HostCLI cli = {
		SKD_STRING("bto-lsp"), SKD_STRING(""), opts, SKD_COUNTOF(opts), 0, 0,
		SKD_NULLPTR, SKD_NULLPTR
	};
	if (!host_parse_options(&cli, argc, argv)) {
		return 2;
	}
	if (!skd_vec_new(SKD_NULLPTR, server.documents, &server.heap, 4)) {
		skd_stream_print(host_stderr(), SKD_STRING("out of memory\n"));
		return 1;
	}
	skd_arena_init(&arena, &server.heap, 0);
	for (;;) {
		const SKDString message = lsp_receive(&arena);
		const SKDString id = json_member(message, "id");
		const SKDString method = json_member(message, "method");
		const SKDString params = json_member(message, "params");
		const SKDString document = json_member(params, "textDocument");
		const SKDString change = json_last(json_member(params, "contentChanges"));
		if (!skd_slice_data(message) || json_is(method, "exit")) {
			break;
		} else if (json_is(method, "initialize")) {
			lsp_reply(&server, id, SKD_STRING("{\"capabilities\":"
				"{\"textDocumentSync\":1,\"hoverProvider\":true,"
				"\"definitionProvider\":true,\"documentSymbolProvider\":true},"
				"\"serverInfo\":{\"name\":\"bto-lsp\"}}"), none);
		} else if (json_is(method, "shutdown")) {
			server.shutdown = true;
			lsp_reply(&server, id, SKD_STRING("null"), none);
		} else if (json_is(method, "textDocument/didOpen")) {
			lsp_sync(&server, params, json_member(document, "text"), &arena);
		} else if (json_is(method, "textDocument/didChange")) {
			lsp_sync(&server, params, json_member(change, "text"), &arena);
		} else if (json_is(method, "textDocument/didClose")) {
			const SKDString uri = lsp_uri(params, &arena);
			const SKDLength at = skd_slice_data(uri)
				? lsp_find(&server, uri)
				: skd_vec_length(server.documents);
			if (at < skd_vec_length(server.documents)) {
				lsp_close(&server, &server.documents[at]);
				lsp_publish(&server, uri, SKD_NULLPTR);
			}
		} else if (json_is(method, "textDocument/hover") || json_is(method, "textDocument/definition")
		        || json_is(method, "textDocument/documentSymbol"))
		{
			lsp_answer_request(&server, method, id, params, &arena);
		} else if (skd_string_length(id) != 0) {
			lsp_reply(&server, id, none, SKD_STRING("bto-lsp doesn't handle this"));
		}
		skd_arena_reset(&arena);
	}
	skd_arena_fini(&arena);
	while (skd_vec_length(server.documents) != 0) {
		lsp_close(&server, &server.documents[0]);
	}
	skd_vec_delete(server.documents);
	return server.shutdown ? 0 : 1;
}
