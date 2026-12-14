// Environments SPIR-V is written for, with the lowerings each adds to or drops from the SPIR-V set.
// SKD(name, version, most, vulkan, controls2, scalar, missing, native)
#ifndef SKD
#define SKD(...)
#endif

SKD("vulkan1.0", 100, 100, true,  false, false, HEAPS, NONE)
SKD("vulkan1.1", 130, 130, true,  false, false, HEAPS, NONE)
SKD("vulkan1.2", 150, 150, true,  false, false, HEAPS, NONE)
SKD("vulkan1.3", 160, 160, true,  false, false, HEAPS, DOTS) // Integer dot products are core from Vulkan 1.3
SKD("vulkan1.4", 160, 160, true,  true,  true,  HEAPS, DOTS) // scalarBlockLayout is required from Vulkan 1.4
SKD("opengl4.5", 100, 130, false, false, false, GL,    NONE) // SPIR-V 1.0, or 1.3 with KHR_shader_subgroup; demote only with an extension

#undef SKD
