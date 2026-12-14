// SKD(name, text, ir, least, most, args, low, high, first, lanes, nominal, aggregate)
#ifndef SKD
#define SKD(...)
#endif

SKD(SCALAR,    "",       1, 0, 0,   0,   0, 0,          ALL,                  0,                                      0, 0)
SKD(VECTOR,    "vector", 1, 1, 1,   1,   2, 4,          K(SCALAR) | K(PARAM), S(BOOL) | S(SINT) | S(UINT) | S(FLOAT), 0, 1)
SKD(MATRIX,    "matrix", 1, 1, 1,   1,   2, 4,          K(VECTOR),            S(FLOAT),                               0, 1)
SKD(ARRAY,     "array",  1, 1, 1,   1,   0, 0xffffffff, ALL,                  0,                                      0, 1)
SKD(TABLE,     "table",  1, 2, 2,   0,   0, 0,          K(ENUM) | K(DOMAIN),  0,                                      0, 1)
SKD(ENUM,      "",       1, 1, 1,   0,   0, 0,          K(SCALAR),            S(SINT) | S(UINT),                      1, 0)
SKD(DOMAIN,    "",       1, 1, 1,   0,   0, 0,          K(SCALAR),            S(SINT) | S(UINT) | S(FLOAT),           1, 0)
SKD(STRUCT,    "",       1, 0, ANY, ANY, 0, 0,          ALL,                  0,                                      1, 1)
SKD(SIG,       "",       1, 1, ANY, ANY, 0, 0,          ALL,                  0,                                      0, 0)
SKD(FN,        "",       1, 1, ANY, ANY, 0, 0,          K(SIG),               0,                                      0, 0)
SKD(TUPLE,     "",       1, 0, ANY, 0,   0, 0,          ALL,                  0,                                      0, 1)
SKD(REF,       "",       1, 2, 2,   0,   0, 0,          ALL & ~K(REF),        0,                                      0, 0)
SKD(IMAGE,     "",       1, 1, 1,   2,   0, 0,          K(SCALAR) | K(PARAM), S(SINT) | S(UINT) | S(FLOAT),           0, 0)
SKD(SAMPLER,   "",       1, 0, 0,   0,   0, 0,          ALL,                  0,                                      0, 0)
SKD(SPACE,     "",       1, 0, 0,   0,   0, 0,          ALL,                  0,                                      0, 0)
SKD(PARAM,     "",       1, 0, 1,   0,   0, 0,          ALL,                  0,                                      0, 0)
SKD(POISON,    "",       0, 0, 0,   0,   0, 0,          ALL,                  0,                                      0, 0) // a type that failed to check, absorbing everything made from it
SKD(INFER,     "",       0, 0, 0,   0,   0, 0,          ALL,                  0,                                      0, 0)

#undef SKD
