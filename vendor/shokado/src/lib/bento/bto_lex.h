#ifndef BTO_LEX_H
#define BTO_LEX_H

#include "skd_common.h"
#include "skd_const.h"

SKD_EXTERN_C_BEGIN

typedef struct BTOToken BTOToken;
typedef struct BTOLexer BTOLexer;

enum BTOTokenKind {
#define BTO(name, ...) BTO_TOKEN_##name,
#include "tab/token.inl"
	BTO_TOKEN_COUNT
};
typedef enum BTOTokenKind BTOTokenKind;

SKD_INLINE SKDBool bto_lex_is_keyword(BTOTokenKind kind) {
	return kind >= BTO_TOKEN_FN && kind < BTO_TOKEN_LPAREN;
}

enum BTOTokenFlag {
	BTO_TOKEN_FLAG_SYMBOLIC = 1 << 0,
	BTO_TOKEN_FLAG_OPENS    = 1 << 1,
	BTO_TOKEN_FLAG_CLOSES   = 1 << 2,
	BTO_TOKEN_FLAG_ENDS     = 1 << 3,
	BTO_TOKEN_FLAG_STARTS   = 1 << 4,
	BTO_TOKEN_FLAG_SPACE    = 1 << 5,
	BTO_TOKEN_FLAG_COMPOUND = 1 << 6,
	BTO_TOKEN_FLAG_COMPARE  = 1 << 7,
	BTO_TOKEN_FLAG_LOGICAL  = 1 << 8,
	BTO_TOKEN_FLAG_BITWISE  = 1 << 9
};
typedef enum BTOTokenFlag BTOTokenFlag;

typedef struct BTOTokenRow BTOTokenRow;

struct BTOTokenRow {
	SKDString   text;
	SKDOperator op;
	SKDUint16   flags;
	SKDUint8    precedence;
};

struct BTOToken {
	BTOTokenKind kind;
	SKDLocation  location;
	SKDString    text;
	union {
		SKDString doc;
		SKDString error;
	} as;
};

struct BTOLexer {
	SKDString    source;
	SKDLength    position;
	BTOTokenKind previous;
};

SKD_API const BTOTokenRow* bto_token_row(BTOTokenKind kind);

SKD_API void bto_lex_init(BTOLexer* lexer, SKDString source);
SKD_API SKDLength bto_lex_tokens(BTOLexer* lexer, BTOToken* tokens, SKDLength count);
SKD_API SKDBool bto_lex_split_doc_line(SKDString* doc, SKDString* line);

SKD_EXTERN_C_END

#endif
