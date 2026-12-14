// SKD(name, text, inputs, outputs, set, space, layout)
#ifndef SKD
#define SKD(...)
#endif

SKD(NONE,      "none",      0, 0, NONE,     THREAD,   NONE)
SKD(ATTRIBUTE, "attribute", 1, 0, NONE,     THREAD,   NONE)
SKD(LOCATION,  "location",  2, 1, NONE,     THREAD,   NONE)
SKD(COLOR,     "color",     0, 2, NONE,     THREAD,   NONE)
SKD(STORAGE,   "storage",   7, 0, BUFFERS,  STORAGE,  STD430)
SKD(CONSTANT,  "constant",  7, 0, BUFFERS,  CONSTANT, STD140)
SKD(IMAGE,     "image",     7, 0, TEXTURES, THREAD,   NONE)
SKD(TEXTURE,   "texture",   7, 0, TEXTURES, THREAD,   NONE)
SKD(SAMPLER,   "sampler",   7, 0, SAMPLERS, THREAD,   NONE)
SKD(IMMEDIATE, "immediate", 7, 0, IMMEDIATES, CONSTANT, NONE)
SKD(BUILTIN,   "builtin",   0, 0, NONE,     THREAD,   NONE)
SKD(HEAP,      "heap",      7, 0, BUFFERS,  CONSTANT, NONE)
SKD(CONTEXT,   "context",   0, 0, NONE,     THREAD,   NONE)

#undef SKD
