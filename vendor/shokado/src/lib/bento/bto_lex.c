#include "bto_lex.h"

// Token names are indexed by kind.
//	Keywords span FN up to LPAREN.
//	Punctuators span LPAREN to the end of the table.
static const BTOTokenRow BTO_LEX_TOKENS[] = {
#define BTO(name, text, precedence, flags, op) \
	{ SKD_STRING_INIT(text), SKD_OPERATOR_##op, \
	  (flags) | (BTO_TOKEN_##name >= BTO_TOKEN_FN ? BTO_TOKEN_FLAG_SYMBOLIC : 0), precedence },
#include "tab/token.inl"
};

#define bto_lex_error(token, offset, message) \
	bto_lex_error_((token), (offset), SKD_STRING(message))

static SKDStatus bto_lex_error_(BTOToken* token, SKDLength offset, SKDString message) {
	token->location = (SKDLocation)offset;
	token->as.error = message;
	return SKD_STATUS_LEX;
}

static SKDBool bto_lex_at_end(const BTOLexer* lexer) {
	return lexer->position >= skd_string_length(lexer->source);
}

static SKDUint8 bto_lex_peek(const BTOLexer* lexer, SKDLength ahead) {
	return skd_string_at(lexer->source, lexer->position + ahead);
}

static void bto_lex_advance(BTOLexer* lexer, SKDLength count) {
	const SKDLength rest = skd_string_length(lexer->source) - lexer->position;
	lexer->position += SKD_MIN(count, rest);
}

static SKDStatus bto_lex_skip(BTOLexer* lexer, BTOToken* token) {
	SKDString* const doc = &token->as.doc;
	SKDLength start = 0;
	SKDBool after_doc = false;
	// Depth is counted for nested block comments. Everything inside is skipped.
	for (SKDUint32 depth = 0;;) {
		const SKDUint8 c = bto_lex_peek(lexer, 0);
		const SKDUint8 n = bto_lex_peek(lexer, 1);
		if (depth > 0 && bto_lex_at_end(lexer)) {
			return bto_lex_error(token, start, "unterminated block comment");
		} else if (c == '/' && n == '*') {
			if (depth == 0) {
				start = lexer->position;
			}
			depth++;
			after_doc = false;
			bto_lex_advance(lexer, 2);
		} else if (depth > 0 && c == '*' && n == '/') {
			depth--;
			bto_lex_advance(lexer, 2);
		} else if (depth > 0 || skd_char_is_space(c)) {
			bto_lex_advance(lexer, 1);
		} else if (c == '/' && n == '/') {
			const SKDString rest = skd_string_drop(lexer->source, lexer->position);
			const SKDString line = skd_string_slice(rest, 0, skd_string_until(rest, SKD_STRING("\r\n")));
			const SKDBool is_doc = skd_string_begins(line, SKD_STRING("///"))
			                    && !skd_string_begins(line, SKD_STRING("////"));
			if (is_doc) {
				SKDUint8* const first = after_doc ? skd_slice_data(*doc) : skd_slice_data(line);
				SKDUint8* const end = skd_slice_end(line);
				*doc = skd_agg(SKDString){ first, (SKDLength)(end - first) };
			}
			after_doc = is_doc;
			bto_lex_advance(lexer, skd_string_length(line));
		} else {
			token->location = (SKDLocation)lexer->position;
			return SKD_STATUS_OK;
		}
	}
}

#define bto_lex_keyword(text, a, b, c, d) \
	bto_lex_keyword_((text), BTO_TOKEN_##a, BTO_TOKEN_##b, BTO_TOKEN_##c, BTO_TOKEN_##d)

static BTOTokenKind bto_lex_keyword_(SKDString text, BTOTokenKind a, BTOTokenKind b, BTOTokenKind c,
                                     BTOTokenKind d)
{
	const BTOTokenKind kinds[] = { a, b, c, d };
	for (SKDLength i = 0; i < SKD_COUNTOF(kinds); i++) {
		if (skd_string_equal(text, BTO_LEX_TOKENS[kinds[i]].text)) {
			return kinds[i];
		}
	}
	return BTO_TOKEN_IDENT;
}

static BTOTokenKind bto_lex_identifier(BTOLexer* lexer) {
	const SKDLength start = lexer->position;
	for (;;) {
		while (skd_char_is_alnum(bto_lex_peek(lexer, 0))) {
			bto_lex_advance(lexer, 1);
		}
		if (bto_lex_peek(lexer, 0) != ':' || bto_lex_peek(lexer, 1) != ':'
		 || !skd_char_is_alpha(bto_lex_peek(lexer, 2)))
		{
			break;
		}
		bto_lex_advance(lexer, 2);
	}
	const SKDString text = skd_string_slice(lexer->source, start, lexer->position - start);
	switch (skd_string_at(text, 0)) {
	case 'a': return bto_lex_keyword(text, ANY, ALL, EOF, EOF);
	case 'b': return bto_lex_keyword(text, BREAK, EOF, EOF, EOF);
	case 'c': return bto_lex_keyword(text, CONTINUE, CONST, CONSTANT, EOF);
	case 'd': return bto_lex_keyword(text, DEMOTE, DOMAIN, EOF, EOF);
	case 'e': return bto_lex_keyword(text, ELSE, ENUM, EXPORT, EOF);
	case 'f': return bto_lex_keyword(text, FN, FOR, FALSE, FEATURE);
	case 'i': return bto_lex_keyword(text, IF, IMPORT, INTERFACE, IN);
	case 'k': return bto_lex_keyword(text, KILL, EOF, EOF, EOF);
	case 'l': return bto_lex_keyword(text, LET, EOF, EOF, EOF);
	case 'm': return bto_lex_keyword(text, MODULE, EOF, EOF, EOF);
	case 'r': return bto_lex_keyword(text, RETURN, REQUIRES, EOF, EOF);
	case 's': return bto_lex_keyword(text, STRUCT, SELF, SIMDGROUP, STORAGE);
	case 't': return bto_lex_keyword(text, TYPE, THREAD, TRUE, EOF);
	case 'u': return bto_lex_keyword(text, USING, EOF, EOF, EOF);
	case 'w': return bto_lex_keyword(text, WITH, WORKGROUP, EOF, EOF);
	default:  return BTO_TOKEN_IDENT;
	}
}

static void bto_lex_digits(BTOLexer* lexer) {
	while (skd_char_is_digit(bto_lex_peek(lexer, 0)) || bto_lex_peek(lexer, 0) == '_') {
		bto_lex_advance(lexer, 1);
	}
}

static SKDBool bto_lex_is_swizzle(const BTOLexer* lexer) {
	const SKDUint8 c = bto_lex_peek(lexer, 0);
	if (lexer->previous != BTO_TOKEN_DOT || (c != '0' && c != '1')) {
		return false;
	}
	SKDLength i = 1;
	while (skd_char_is_digit(bto_lex_peek(lexer, i))) {
		i++;
	}
	return skd_char_lane(bto_lex_peek(lexer, i)) < 8;
}

static SKDStatus bto_lex_number(BTOLexer* lexer, BTOToken* token) {
	token->kind = BTO_TOKEN_LIT_INT;
	const SKDLength start = lexer->position;
	const SKDUint8 prefix = bto_lex_peek(lexer, 1);
	const SKDUint32 radix = bto_lex_peek(lexer, 0) == '0' ? skd_char_radix(prefix) : 0;
	if (radix) {
		SKDLength digits = 0;
		bto_lex_advance(lexer, 2);
		while (skd_char_is_alnum(bto_lex_peek(lexer, 0))) {
			const SKDUint8 c = bto_lex_peek(lexer, 0);
			if (c != '_' && skd_char_digit(c) >= radix) {
				return bto_lex_error(token, lexer->position, "invalid digit in number literal");
			}
			digits += c != '_';
			bto_lex_advance(lexer, 1);
		}
		if (digits == 0) {
			return bto_lex_error(token, start, "expected digits after number prefix");
		}
		return SKD_STATUS_OK;
	}
	bto_lex_digits(lexer);
	// Dots are only treated as a fraction when followed by a digit. Otherwise 0..n would
	// lex as a float.
	const SKDBool fraction = skd_char_is_digit(bto_lex_peek(lexer, 1));
	if (bto_lex_peek(lexer, 0) == '.' && fraction) {
		token->kind = BTO_TOKEN_LIT_FLOAT;
		bto_lex_advance(lexer, 1);
		bto_lex_digits(lexer);
	}
	const SKDUint8 exponent = bto_lex_peek(lexer, 0);
	const SKDUint8 sign = bto_lex_peek(lexer, 1);
	const SKDLength skip = (sign == '+' || sign == '-') ? 2 : 1;
	const SKDBool exp = exponent == 'e' || exponent == 'E';
	if (exp && skd_char_is_digit(bto_lex_peek(lexer, skip))) {
		token->kind = BTO_TOKEN_LIT_FLOAT;
		bto_lex_advance(lexer, skip);
		bto_lex_digits(lexer);
	}
	if (skd_char_is_alpha(bto_lex_peek(lexer, 0))) {
		return bto_lex_error(token, lexer->position, "invalid suffix on number literal");
	}
	return SKD_STATUS_OK;
}

static SKDStatus bto_lex_string(BTOLexer* lexer, BTOToken* token) {
	const SKDLength start = lexer->position;
	token->kind = BTO_TOKEN_LIT_STRING;
	bto_lex_advance(lexer, 1);
	for (;;) {
		const SKDUint8 c = bto_lex_peek(lexer, 0);
		if (bto_lex_at_end(lexer) || skd_char_is_break(c)) {
			return bto_lex_error(token, start, "unterminated string literal");
		} else if (c == '"') {
			bto_lex_advance(lexer, 1);
			return SKD_STATUS_OK;
		}
		bto_lex_advance(lexer, c == '\\' ? 2 : 1);
	}
}

static SKDBool bto_lex_take(BTOLexer* lexer, BTOToken* token, SKDLength length, BTOTokenKind kind) {
	token->kind = kind;
	bto_lex_advance(lexer, length);
	return true;
}

#define bto_lex_operator(lexer, token, kind, compound, doubled, doubled_compound) \
	bto_lex_operator_((lexer), (token), BTO_TOKEN_##kind, BTO_TOKEN_##compound, \
		BTO_TOKEN_##doubled, BTO_TOKEN_##doubled_compound)

static SKDBool bto_lex_operator_(BTOLexer* lexer, BTOToken* token, BTOTokenKind kind,
                                 BTOTokenKind compound, BTOTokenKind doubled,
                                 BTOTokenKind doubled_compound)
{
	const SKDUint8 c = bto_lex_peek(lexer, 0);
	const SKDBool twice = doubled != BTO_TOKEN_EOF && bto_lex_peek(lexer, 1) == c;
	if (twice) {
		kind = doubled;
		compound = doubled_compound;
	}
	const SKDBool assigns = compound != BTO_TOKEN_EOF && bto_lex_peek(lexer, 1 + twice) == '=';
	return bto_lex_take(lexer, token, 1 + twice + assigns, assigns ? compound : kind);
}

static SKDBool bto_lex_punctuator(BTOLexer* lexer, BTOToken* token) {
	const SKDUint8 c = bto_lex_peek(lexer, 0);
	const SKDUint8 n = bto_lex_peek(lexer, 1);
	const SKDUint8 m = bto_lex_peek(lexer, 2);
	if (c == '-' && n == '>') {
		return bto_lex_take(lexer, token, 2, BTO_TOKEN_ARROW);
	} else if (c == '.' && n == '.' && (m == '<' || m == '.')) {
		return bto_lex_take(lexer, token, 3, m == '<' ? BTO_TOKEN_XRANGE : BTO_TOKEN_ELLIPSIS);
	}
	switch (c) {
	case '(': return bto_lex_operator(lexer, token, LPAREN, EOF, EOF, EOF);
	case ')': return bto_lex_operator(lexer, token, RPAREN, EOF, EOF, EOF);
	case '[': return bto_lex_operator(lexer, token, LBRACKET, EOF, EOF, EOF);
	case ']': return bto_lex_operator(lexer, token, RBRACKET, EOF, EOF, EOF);
	case '{': return bto_lex_operator(lexer, token, LBRACE, EOF, EOF, EOF);
	case '}': return bto_lex_operator(lexer, token, RBRACE, EOF, EOF, EOF);
	case ',': return bto_lex_operator(lexer, token, COMMA, EOF, EOF, EOF);
	case ';': return bto_lex_operator(lexer, token, SEMI, EOF, EOF, EOF);
	case '$': return bto_lex_operator(lexer, token, DOLLAR, EOF, EOF, EOF);
	case '?': return bto_lex_operator(lexer, token, QUESTION, EOF, EOF, EOF);
	case '~': return bto_lex_operator(lexer, token, BNOT, EOF, EOF, EOF);
	case ':': return bto_lex_operator(lexer, token, COLON, DEFINE, EOF, EOF);
	case '.': return bto_lex_operator(lexer, token, DOT, EOF, DDOT, IRANGE);
	case '=': return bto_lex_operator(lexer, token, ASSIGN, EQ, EOF, EOF);
	case '!': return bto_lex_operator(lexer, token, LNOT, NE, EOF, EOF);
	case '<': return bto_lex_operator(lexer, token, LT, LEQ, LSHIFT, CLSHIFT);
	case '>': return bto_lex_operator(lexer, token, GT, GEQ, RSHIFT, CRSHIFT);
	case '+': return bto_lex_operator(lexer, token, ADD, CADD, EOF, EOF);
	case '-': return bto_lex_operator(lexer, token, SUB, CSUB, EOF, EOF);
	case '*': return bto_lex_operator(lexer, token, MUL, CMUL, POW, CPOW);
	case '/': return bto_lex_operator(lexer, token, DIV, CDIV, EOF, EOF);
	case '%': return bto_lex_operator(lexer, token, MOD, CMOD, EOF, EOF);
	case '&': return bto_lex_operator(lexer, token, BAND, CBAND, LAND, CLAND);
	case '|': return bto_lex_operator(lexer, token, BOR, CBOR, LOR, CLOR);
	case '^': return bto_lex_operator(lexer, token, BXOR, CBXOR, EOF, EOF);
	case '@': return bto_lex_operator(lexer, token, AT, CAT, EOF, EOF);
	default:  return false;
	}
}

const BTOTokenRow* bto_token_row(BTOTokenKind kind) {
	return &BTO_LEX_TOKENS[kind];
}

void bto_lex_init(BTOLexer* lexer, SKDString source) {
	const SKDBool bom = skd_string_begins(source, SKD_STRING("\xEF\xBB\xBF"));
	lexer->source = source;
	lexer->position = bom ? 3 : 0;
	lexer->previous = BTO_TOKEN_EOF;
}

static void bto_lex_next(BTOLexer* lexer, BTOToken* token) {
	skd_memory_fill(token, 0, sizeof *token);
	SKDStatus status = bto_lex_skip(lexer, token);
	const SKDLength start = lexer->position;
	const SKDUint8 c = bto_lex_peek(lexer, 0);
	if (bto_lex_at_end(lexer)) {
		token->kind = BTO_TOKEN_EOF;
	} else if (skd_char_is_alpha(c) || bto_lex_is_swizzle(lexer)) {
		token->kind = bto_lex_identifier(lexer);
	} else if (skd_char_is_digit(c)) {
		status = bto_lex_number(lexer, token);
	} else if (c == '"') {
		status = bto_lex_string(lexer, token);
	} else if (!bto_lex_punctuator(lexer, token)) {
		status = bto_lex_error(token, start, "unexpected character");
	}
	if (status != SKD_STATUS_OK) {
		token->kind = BTO_TOKEN_ERROR;
		for (SKDBool step = lexer->position == start; step;) {
			bto_lex_advance(lexer, 1);
			step = (bto_lex_peek(lexer, 0) & 0xc0) == 0x80;
		}
	}
	const SKDLength from = token->location;
	token->text = skd_string_slice(lexer->source, from, lexer->position - from);
	lexer->previous = token->kind;
}

SKDLength bto_lex_tokens(BTOLexer* lexer, BTOToken* tokens, SKDLength count) {
	for (SKDLength i = 0; i < count; i++) {
		bto_lex_next(lexer, &tokens[i]);
		if (tokens[i].kind == BTO_TOKEN_EOF) {
			return i + 1;
		}
	}
	return count;
}

SKDBool bto_lex_split_doc_line(SKDString* doc, SKDString* line) {
	const SKDLength start = skd_string_until(*doc, SKD_STRING("/"));
	if (start >= skd_string_length(*doc)) {
		return false;
	}
	*doc = skd_string_drop(*doc, start + 3);
	const SKDLength end = skd_string_until(*doc, SKD_STRING("\r\n"));
	const SKDLength space = skd_string_at(*doc, 0) == ' ' && end != 0;
	*line = skd_string_slice(*doc, space, end - space);
	*doc = skd_string_drop(*doc, end);
	return true;
}
