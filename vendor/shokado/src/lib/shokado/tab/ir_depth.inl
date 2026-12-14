// SKD(name, text, ir, glsl, spirv, air, semantic, kind, system)
#ifndef SKD
#define SKD(...)
#endif

SKD(ANY,     "Any",     "",              "",              0,  "air.any",     "SV_Depth",             DEPTH,               65)
SKD(GREATER, "Greater", "depth_greater", "depth_greater", 14, "air.greater", "SV_DepthGreaterEqual", DEPTH_GREATER_EQUAL, 67)
SKD(LESS,    "Less",    "depth_less",    "depth_less",    15, "air.less",    "SV_DepthLessEqual",    DEPTH_LESS_EQUAL,    68)

#undef SKD
