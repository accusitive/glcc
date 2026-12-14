// SKD(name, text, glsl)
#ifndef SKD
#define SKD(...)
#endif

SKD(NONE,   "None",   "")
SKD(STD140, "Std140", "std140")
SKD(STD430, "Std430", "std430")
SKD(SCALAR, "Scalar", "scalar")

#undef SKD
