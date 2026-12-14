// SKD(name, text, spirv, air)
#ifndef SKD
#define SKD(...)
#endif

SKD(DISPATCH,  "dispatch",  1, 2)
SKD(WORKGROUP, "workgroup", 2, 1)
SKD(SIMDGROUP, "simdgroup", 3, 4)
SKD(THREAD,    "thread",    4, 0)

#undef SKD
