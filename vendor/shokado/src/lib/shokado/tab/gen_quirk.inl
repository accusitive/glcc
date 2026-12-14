// Fields of SKDGenOptions naming driver bugs, with the lowerings that avoid them.
// SKD(name, vulkan, lowering)
#ifndef SKD
#define SKD(...)
#endif

SKD(gl_quirk_unpack_unorm4x8, 0, NORMS) // NVIDIA rounds unpackUnorm4x8 to half precision when it feeds precise arithmetic

#undef SKD
