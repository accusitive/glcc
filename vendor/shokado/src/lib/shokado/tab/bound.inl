// Bounds of generic parameters, each admitting the scalars of its kinds, the vectors of them, or
// both, or the memory spaces it lists.
// SKD(name, text, bools, sints, uints, floats, scalar, vector, thread, workgroup, storage, constant, image)
#ifndef SKD
#define SKD(...)
#endif

SKD(ANY,              "Any",             0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
SKD(NUMERIC,          "Numeric",         0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0)
SKD(INTEGRAL,         "Integral",        0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0)
SKD(SIGNED,           "Signed",          0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0)
SKD(UNSIGNED,         "Unsigned",        0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0)
SKD(FLOATING,         "Floating",        0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0)
SKD(BOOLEAN,          "Boolean",         1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0)
SKD(NUMERIC_VECTOR,   "NumericVector",   0, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0)
SKD(INTEGRAL_VECTOR,  "IntegralVector",  0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0)
SKD(SIGNED_VECTOR,    "SignedVector",    0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0)
SKD(UNSIGNED_VECTOR,  "UnsignedVector",  0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0)
SKD(FLOATING_VECTOR,  "FloatingVector",  0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0)
SKD(BOOLEAN_VECTOR,   "BooleanVector",   1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0)
SKD(NUMERIC_LIKE,     "NumericLike",     0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0)
SKD(INTEGRAL_LIKE,    "IntegralLike",    0, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0)
SKD(SIGNED_LIKE,      "SignedLike",      0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0)
SKD(UNSIGNED_LIKE,    "UnsignedLike",    0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0)
SKD(FLOATING_LIKE,    "FloatingLike",    0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0)
SKD(BOOLEAN_LIKE,     "BooleanLike",     1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0)
SKD(READABLE,         "Readable",        0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0)
SKD(WRITABLE,         "Writable",        0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0)
SKD(ATOMIC,           "Atomic",          0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1)

#undef SKD
