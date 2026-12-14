// SKD(name, text, spirv, llvm)
#ifndef SKD
#define SKD(...)
#endif

SKD(AUTO,   "",         0, NONE)
SKD(NEVER,  "noinline", 2, NOINLINE)
SKD(ALWAYS, "inline",   1, ALWAYSINLINE)

#undef SKD
