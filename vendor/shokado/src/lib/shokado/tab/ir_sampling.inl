// Where in a pixel a value is interpolated, with the GLSL qualifier, SPIR-V decoration, AIR string,
// and extension required for each. A fragment shader is run once for each sample when a value
// interpolated at each sample is read in it.
// SKD(name, text, glsl, spirv, air, extension)
#ifndef SKD
#define SKD(...)
#endif

SKD(CENTER,   "Center",   "",          0,  "air.center",   NONE)
SKD(CENTROID, "Centroid", "centroid ", 16, "air.centroid", NONE)
SKD(SAMPLE,   "Sample",   "sample ",   17, "air.sample",   SAMPLE_INTERPOLATE)

#undef SKD
