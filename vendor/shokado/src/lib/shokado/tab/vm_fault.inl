// SKD(name, text)
#ifndef SKD
#define SKD(...)
#endif

SKD(UNSPECIFIED, "")
SKD(DIVZERO,     "division by zero")
SKD(OVERFLOW,    "division overflow")
SKD(SHIFT,       "out of range shift")
SKD(CLAMP,       "out of range clamp")
SKD(BITFIELD,    "out of range bitfield")
SKD(CONVERSION,  "out of range conversion")
SKD(INDEX,       "out of range index")
SKD(UNINIT,      "uninitialized read")
SKD(NNAN,        "unexpected NaN")
SKD(NINF,        "unexpected inf")
SKD(STEPS,       "step limit reached")
SKD(ILLEGAL,     "illegal instruction")
SKD(STACK,       "stack overflow")
SKD(ENDLESS,     "endless loop")

#undef SKD
