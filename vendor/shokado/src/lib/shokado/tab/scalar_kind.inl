// SKD(name, text, literal, least)
#ifndef SKD
#define SKD(...)
#endif

SKD(BOOL,  "boolean",          "bool literal",    32)
SKD(SINT,  "signed integer",   "integer literal", 8)
SKD(UINT,  "unsigned integer", "integer literal", 8)
SKD(FLOAT, "floating-point",   "float literal",   16)

#undef SKD
