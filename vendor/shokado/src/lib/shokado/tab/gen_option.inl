// Fields of SKDGenOptions naming what a device has beyond its API, with the lowerings they drop.
// SKD(name, vulkan, lowering)
#ifndef SKD
#define SKD(...)
#endif

SKD(vk_combined_image_samplers,        1, NONE)       // Stored sampled textures are combined image samplers, not joined in the shader
SKD(vk_descriptor_heap,                1, NONE)       // VK_EXT_descriptor_heap, which stored handles and heap slots are read from
SKD(vk_maintenance8,                   1, IREM)       // VK_KHR_maintenance8, which defines signed remainders of negative numbers
SKD(vk_maintenance9,                   1, WIDTHS)     // VK_KHR_maintenance9, which allows bit counts, reversals, and bit fields at any width
SKD(vk_shader_integer_dot_product,     1, DOTS)       // VK_KHR_shader_integer_dot_product, core in Vulkan 1.3
SKD(vk_shader_integer_functions2,      1, VK_FUNCTIONS2) // VK_INTEL_shader_integer_functions2
SKD(vk_shader_trinary_minmax,          1, TRINARY)    // VK_AMD_shader_trinary_minmax
SKD(vk_shader_mixed_float_dot_product, 1, HALFDOT)    // VK_VALVE_shader_mixed_float_dot_product
SKD(vk_shader_float_controls2,         1, NONE)       // VK_KHR_shader_float_controls2, core in Vulkan 1.4
SKD(vk_signed_zero_inf_nan_preserve,   1, NONE)       // shaderSignedZeroInfNanPreserveFloat16, 32, and 64 of VK_KHR_shader_float_controls
SKD(vk_shader_atomic_float,            1, NONE)       // VK_EXT_shader_atomic_float, for atomics on 32-bit floats
SKD(vk_shader_atomic_float2,           1, NONE)       // VK_EXT_shader_atomic_float2, for minimums and maximums of 32-bit floats
SKD(vk_shader_atomic_int64,            1, NONE)       // VK_KHR_shader_atomic_int64, core in Vulkan 1.2, for atomics on 64-bit integers
SKD(vk_shader_subgroup_rotate,         1, SIMDROTATE) // VK_KHR_shader_subgroup_rotate, core in Vulkan 1.4, which is otherwise emulated with shuffles
SKD(vk_scalar_block_layout,            1, NONE)       // scalarBlockLayout of VK_EXT_scalar_block_layout, core in Vulkan 1.2, for scalar buffers
SKD(vk_uniform_buffer_standard_layout, 1, NONE)       // uniformBufferStandardLayout of VK_KHR_uniform_buffer_standard_layout, core in Vulkan 1.2, for std430 constant buffers
SKD(vk_shader_replicated_composites,   1, NONE)       // VK_EXT_shader_replicated_composites, for replicated composite constants and constructs
SKD(vk_shader_constant_data,           1, NONE)       // VK_KHR_shader_constant_data, for packed constant integer arrays

SKD(gl_demote_to_helper_invocation,    0, DEMOTE)     // GL_EXT_demote_to_helper_invocation, which is otherwise emulated
SKD(gl_integer_dot_product,            0, DOTS)       // GL_EXT_integer_dot_product
SKD(gl_shader_integer_functions2,      0, FUNCTIONS2) // GL_INTEL_shader_integer_functions2
SKD(gl_shader_trinary_minmax,          0, TRINARY)    // GL_AMD_shader_trinary_minmax
SKD(gl_shader_atomic_float,            0, NONE)       // GL_EXT_shader_atomic_float, for atomics on 32-bit floats
SKD(gl_shader_atomic_float2,           0, NONE)       // GL_EXT_shader_atomic_float2, for minimums and maximums of 32-bit floats
SKD(gl_shader_atomic_int64,            0, NONE)       // GL_EXT_shader_atomic_int64, for atomics on 64-bit integers
SKD(gl_shader_subgroup_rotate,         0, SIMDROTATE) // GL_KHR_shader_subgroup_rotate, which is otherwise emulated with shuffles
SKD(gl_arb_gpu_shader_int64,           0, NONE)       // GL_ARB_gpu_shader_int64, for 64-bit integers in desktop OpenGL
SKD(gl_nv_gpu_shader5,                 0, NONE)       // GL_NV_gpu_shader5, for 8-, 16-, and 64-bit integers and 16-bit floats in desktop OpenGL
SKD(gl_amd_gpu_shader_int16,           0, NONE)       // GL_AMD_gpu_shader_int16, for 16-bit integers in desktop OpenGL
SKD(gl_amd_gpu_shader_half_float,      0, NONE)       // GL_AMD_gpu_shader_half_float, for 16-bit floats in desktop OpenGL

#undef SKD
