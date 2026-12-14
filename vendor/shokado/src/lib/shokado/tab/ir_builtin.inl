// SKD(name, text, type, length, stages, glsl, spirv, opengl, air, msl, semantic, kind, system, interpolate, row, extension, block)
#ifndef SKD
#define SKD(...)
#endif

SKD(POSITION,     "position",      "f32x4", 0, 1, "gl_Position",      0,  0,  "air.position",                  "float4", "SV_Position",               POSITION,                  1,  4, 0, NONE,           1)
SKD(POINTSIZE,    "point_size",    "f32",   0, 1, "gl_PointSize",     1,  1,  "air.point_size",                "float",  "",                          ARBITRARY,                 0,  0, 0, NONE,           1)
SKD(CLIPDISTANCE, "clip_distance", "f32",   8, 1, "gl_ClipDistance",  3,  3,  "air.clip_distance",             "float",  "SV_ClipDistance",           CLIP_DISTANCE,             2,  2, 2, CLIP_DISTANCE,  1)
SKD(CULLDISTANCE, "cull_distance", "f32",   8, 1, "gl_CullDistance",  4,  4,  "",                              "float",  "SV_CullDistance",           CULL_DISTANCE,             3,  2, 4, CULL_DISTANCE,  1)
SKD(VIEWPORTID,   "viewport_id",   "i32",   0, 1, "gl_ViewportIndex", 10, 10, "air.viewport_array_index",      "uint",   "SV_ViewportArrayIndex",     VIEWPORT_ARRAY_INDEX,      5,  1, 1, VIEWPORT_LAYER, 0)
SKD(LAYER,        "layer",         "i32",   0, 1, "gl_Layer",         9,  9,  "air.render_target_array_index", "uint",   "SV_RenderTargetArrayIndex", RENDER_TARGET_ARRAY_INDEX, 4,  1, 6, VIEWPORT_LAYER, 0)
SKD(DEPTH,        "depth",         "f32",   0, 2, "gl_FragDepth",     22, 22, "air.depth",                     "float",  "SV_Depth",                  DEPTH,                     65, 0, 0, NONE,           0)
SKD(SAMPLEMASK,   "sample_mask",   "u32",   0, 2, "gl_SampleMask[0]", 20, 20, "air.sample_mask",               "uint",   "SV_Coverage",               COVERAGE,                  66, 0, 0, SAMPLE_MASK,    0)

#undef SKD
