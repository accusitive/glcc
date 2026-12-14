// SKD(name, text, air, library, dxil, kind, spirv)
#ifndef SKD
#define SKD(...)
#endif

SKD(NONE,     "None",     "",             3, "",   0, 0)
SKD(VERTEX,   "Vertex",   "air.vertex",   0, "vs", 1, 0)
SKD(FRAGMENT, "Fragment", "air.fragment", 1, "ps", 0, 4)
SKD(COMPUTE,  "Compute",  "air.kernel",   2, "cs", 5, 5)

#undef SKD
