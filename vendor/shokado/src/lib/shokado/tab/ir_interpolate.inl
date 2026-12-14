// Interpolation across a primitive, with the GLSL qualifier, SPIR-V decoration, and AIR string for
// it, whether a place in a pixel is given with it, the extension required, and the DXIL mode at the
// center of a pixel, at the centroid, and at each sample.
// SKD(name, text, glsl, spirv, air, sampled, extension, center, centroid, sample)
#ifndef SKD
#define SKD(...)
#endif

SKD(SMOOTH,         "Smooth",        "",               0,  "air.perspective",    1, NONE,          2, 3, 6)
SKD(FLAT,           "Flat",          "flat ",          14, "air.flat",           0, NONE,          1, 0, 0)
SKD(NO_PERSPECTIVE, "NoPerspective", "noperspective ", 13, "air.no_perspective", 1, NOPERSPECTIVE, 4, 5, 7)

#undef SKD
