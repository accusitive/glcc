// SKD(name, text, air, dxil)
#ifndef SKD
#define SKD(...)
#endif

SKD(THREAD,    "thread",    0, 0)
SKD(WORKGROUP, "workgroup", 3, 3)
SKD(STORAGE,   "storage",   1, 0)
SKD(CONSTANT,  "constant",  2, 0)
SKD(IMAGE,     "image",     0, 0)

#undef SKD
