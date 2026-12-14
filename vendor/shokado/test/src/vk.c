#define VK_NO_PROTOTYPES
#include "rhi.h"

#include <vulkan/vulkan.h>
#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>

#define VK_SETS 2

#define VK_GLOBAL(X) \
	X(CreateInstance) \
	X(EnumerateInstanceLayerProperties)

#define VK_INSTANCE(X) \
	X(DestroyInstance) \
	X(EnumeratePhysicalDevices) \
	X(GetPhysicalDeviceProperties) \
	X(GetPhysicalDeviceProperties2) \
	X(GetPhysicalDeviceQueueFamilyProperties) \
	X(GetPhysicalDeviceMemoryProperties) \
	X(GetPhysicalDeviceFeatures) \
	X(GetPhysicalDeviceFeatures2) \
	X(EnumerateDeviceExtensionProperties) \
	X(GetPhysicalDeviceSurfaceSupportKHR) \
	X(GetPhysicalDeviceSurfaceCapabilitiesKHR) \
	X(GetPhysicalDeviceSurfaceFormatsKHR) \
	X(CreateDevice) \
	X(GetDeviceProcAddr)

#define VK_DEBUG(X) \
	X(CreateDebugUtilsMessengerEXT) \
	X(DestroyDebugUtilsMessengerEXT)

#define VK_DEVICE(X) \
	X(DestroyDevice) \
	X(GetDeviceQueue) \
	X(DeviceWaitIdle) \
	X(QueueSubmit) \
	X(CreateCommandPool) \
	X(DestroyCommandPool) \
	X(AllocateCommandBuffers) \
	X(BeginCommandBuffer) \
	X(EndCommandBuffer) \
	X(ResetCommandBuffer) \
	X(CreateFence) \
	X(DestroyFence) \
	X(WaitForFences) \
	X(ResetFences) \
	X(CreateSemaphore) \
	X(DestroySemaphore) \
	X(CreateBuffer) \
	X(DestroyBuffer) \
	X(GetBufferMemoryRequirements) \
	X(AllocateMemory) \
	X(FreeMemory) \
	X(BindBufferMemory) \
	X(MapMemory) \
	X(CreateImage) \
	X(DestroyImage) \
	X(GetImageMemoryRequirements) \
	X(BindImageMemory) \
	X(CreateImageView) \
	X(CreateSampler) \
	X(DestroySampler) \
	X(DestroyImageView) \
	X(CreateShaderModule) \
	X(DestroyShaderModule) \
	X(CreateDescriptorSetLayout) \
	X(DestroyDescriptorSetLayout) \
	X(CreatePipelineLayout) \
	X(DestroyPipelineLayout) \
	X(CreateGraphicsPipelines) \
	X(CreateComputePipelines) \
	X(DestroyPipeline) \
	X(CreateDescriptorPool) \
	X(DestroyDescriptorPool) \
	X(ResetDescriptorPool) \
	X(AllocateDescriptorSets) \
	X(UpdateDescriptorSets) \
	X(CmdBindPipeline) \
	X(CmdBindDescriptorSets) \
	X(CmdDraw) \
	X(CmdDispatch) \
	X(CmdPipelineBarrier) \
	X(CmdBeginRendering) \
	X(CmdEndRendering) \
	X(CmdSetViewport) \
	X(CmdSetScissor) \
	X(CmdCopyImageToBuffer) \
	X(CmdCopyBufferToImage) \
	X(CmdBlitImage) \
	X(CreateSwapchainKHR) \
	X(DestroySwapchainKHR) \
	X(GetSwapchainImagesKHR) \
	X(AcquireNextImageKHR) \
	X(QueuePresentKHR)

#define VK_FUNCTION_DECLARE(name) PFN_vk##name name;
#define VK_FUNCTION_LOAD(name, from, owner) \
	if (!(vk->name = (PFN_vk##name)vk->from(vk->owner, "vk" #name))) { \
		return rhi_fail(vk, "Vulkan has no vk{}", SKD_STRING(#name)); \
	}
#define VK_FUNCTION_LOAD_GLOBAL(name) VK_FUNCTION_LOAD(name, GetInstanceProcAddr, none)
#define VK_FUNCTION_LOAD_INSTANCE(name) VK_FUNCTION_LOAD(name, GetInstanceProcAddr, instance)
#define VK_FUNCTION_LOAD_DEVICE(name) VK_FUNCTION_LOAD(name, GetDeviceProcAddr, device)

typedef struct VKDevice   VKDevice;
typedef struct VKBuffer   VKBuffer;
typedef struct VKTexture  VKTexture;
typedef struct VKProgram  VKProgram;
typedef struct VKFeatures VKFeatures;

struct VKBuffer {
	VkBuffer       buffer;
	VkDeviceMemory memory;
	void*          mapped;
	RHIKind        kind;
};

struct VKTexture {
	VkImage            image;
	VkDeviceMemory     memory;
	VkImageView        view;
	VkImageLayout      layout;
	VkImageAspectFlags aspect;
	RHIViewType        view_type;
	SKDUint32          width;
	SKDUint32          height;
	SKDUint32          array_layers;
	SKDUint32          levels;
};

struct VKFeatures {
	VkPhysicalDeviceShaderAtomicFloatFeaturesEXT          atomic_float;
	VkPhysicalDeviceShaderAtomicFloat2FeaturesEXT         atomic_float2;
	VkPhysicalDeviceShaderSubgroupRotateFeaturesKHR       subgroup_rotate;
	VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT replicated;
	VkPhysicalDeviceShaderConstantDataFeaturesKHR         constant_data;
	VkPhysicalDeviceVulkan12Features                      vulkan12;
};

struct VKProgram {
	VkPipeline            pipeline;
	VkPipelineLayout      layout;
	VkDescriptorSetLayout set_layouts[VK_SETS];
	VkPipelineBindPoint   bind_point;
	SKDUint32             n_bindings;
	RHIBinding            bindings[RHI_BINDINGS];
};

struct VKDevice {
	RHIDevice                        rhi;
	SKDBool                          library;
	SKDBool                          maintenance9;
	PFN_vkGetInstanceProcAddr        GetInstanceProcAddr;
	VkInstance                       none;
	VkInstance                       instance;
	VkDebugUtilsMessengerEXT         messenger;
	VkSurfaceKHR                     surface;
	VkPhysicalDevice                 physical;
	VkPhysicalDeviceMemoryProperties memory_properties;
	VkDevice                         device;
	SKDUint32                        family;
	VkQueue                          queue;
	VkCommandPool                    command_pool;
	VkCommandBuffer                  commands;
	VkFence                          fence;
	VkSemaphore                      acquired;
	VkSemaphore                      rendered;
	VkDescriptorPool                 descriptor_pool;
	VkSwapchainKHR                   swapchain;
	VkExtent2D                       extent;
	SKDUint32                        n_images;
	VkImage                          images[8];
	VkSampler                        samplers[RHI_FILTER_COUNT];
	SKDVec(VKProgram)                programs;
	SKDVec(VKBuffer)                 buffers;
	SKDVec(VKTexture)                textures;
	VK_GLOBAL(VK_FUNCTION_DECLARE)
	VK_INSTANCE(VK_FUNCTION_DECLARE)
	VK_DEBUG(VK_FUNCTION_DECLARE)
	VK_DEVICE(VK_FUNCTION_DECLARE)
};

static const VkShaderStageFlagBits VK_STAGES[] = {
	VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_FRAGMENT_BIT, VK_SHADER_STAGE_COMPUTE_BIT
};

static const VkDescriptorType VK_TYPES[] = {
	VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
	VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
	VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
};

static const VkFormat VK_FORMATS[] = {
	VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8_UNORM, VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_D32_SFLOAT,
	VK_FORMAT_R32_UINT
};

static const VkImageAspectFlags VK_ASPECTS[] = {
	VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_COLOR_BIT,
	VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_ASPECT_COLOR_BIT
};

static const VkImageUsageFlags VK_SAMPLED_USAGE = VK_IMAGE_USAGE_SAMPLED_BIT
                                                | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

static const VkImageUsageFlags VK_ATTACHMENT_USAGE = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                                                   | VK_IMAGE_USAGE_STORAGE_BIT
                                                   | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

static const char VK_VALIDATION[] = "VK_LAYER_KHRONOS_validation";

static SKDBool vk_check_(VKDevice* vk, VkResult result, SKDString name) {
	return result == VK_SUCCESS || rhi_fail(vk, "Vulkan: {} failed with {}", name, (SKDSint32)result);
}

#define vk_check(name, ...) vk_check_(vk, vk->name(__VA_ARGS__), SKD_STRING("vk" #name))

static VKAPI_ATTR VkBool32 VKAPI_CALL vk_report(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                                VkDebugUtilsMessageTypeFlagsEXT types,
                                                const VkDebugUtilsMessengerCallbackDataEXT* data,
                                                void* udata)
{
	(void)types;
	if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
		(void)rhi_fail((VKDevice*)udata, "Vulkan: {}", host_string(data->pMessage));
	}
	return VK_FALSE;
}

static SKDBool vk_create_instance(VKDevice* vk) {
	SKDArray(const char*, 16) extensions;
	VkLayerProperties layers[64];
	SKDUint32 count = 0;
	SKDUint32 found = SKD_COUNTOF(layers);
	const char* const* const window = SDL_Vulkan_GetInstanceExtensions(&count);
	const VkResult listed = vk->EnumerateInstanceLayerProperties(&found, layers);
	const char* const layer = VK_VALIDATION;
	SKDBool validate = false;
	VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO };
	VkInstanceCreateInfo info = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
	VkDebugUtilsMessengerCreateInfoEXT debug = {
		VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT
	};
	for (SKDUint32 n = listed < 0 ? 0 : found, i = 0; !validate && i < n; i++) {
		validate = skd_string_equal(host_string(layers[i].layerName), SKD_STRING(VK_VALIDATION));
	}
	if (!window || count > skd_array_capacity(extensions) - 1) {
		return rhi_fail(vk, "SDL: no Vulkan instance extensions for the window");
	}
	skd_array_init(extensions);
	for (SKDUint32 i = 0; i < count; i++) {
		skd_array_push(extensions, window[i]);
	}
	if (validate) {
		skd_array_push(extensions, VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
	}
	app.pApplicationName = "bento-test";
	app.apiVersion = VK_API_VERSION_1_3;
	info.pApplicationInfo = &app;
	info.enabledLayerCount = validate ? 1 : 0;
	info.ppEnabledLayerNames = &layer;
	info.enabledExtensionCount = skd_array_length(extensions);
	info.ppEnabledExtensionNames = skd_array_begin(extensions);
	if (!vk_check(CreateInstance, &info, SKD_NULLPTR, &vk->instance)) {
		return false;
	}
	VK_INSTANCE(VK_FUNCTION_LOAD_INSTANCE)
	if (!validate) {
		return true;
	}
	VK_DEBUG(VK_FUNCTION_LOAD_INSTANCE)
	debug.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT
	                      | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
	debug.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT
	                  | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT;
	debug.pfnUserCallback = vk_report;
	debug.pUserData = vk;
	return vk_check(CreateDebugUtilsMessengerEXT, vk->instance, &debug, SKD_NULLPTR, &vk->messenger);
}

static SKDBool vk_find_family(VKDevice* vk, VkPhysicalDevice physical, SKDUint32* family) {
	const VkQueueFlags want = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
	VkQueueFamilyProperties families[16];
	SKDUint32 count = SKD_COUNTOF(families);
	vk->GetPhysicalDeviceQueueFamilyProperties(physical, &count, families);
	for (SKDUint32 i = 0; i < count; i++) {
		if ((families[i].queueFlags & want) == want) {
			*family = i;
			return true;
		}
	}
	return false;
}

static SKDBool vk_has_extension(const VkExtensionProperties* have, SKDUint32 n_have,
                                const char* name)
{
	for (SKDUint32 i = 0; i < n_have; i++) {
		if (skd_string_equal(host_string(have[i].extensionName), host_string(name))) {
			return true;
		}
	}
	return false;
}

static void* vk_chain(SKDBool has, void* feature, void* tail) {
	((VkBaseOutStructure*)feature)->pNext = (VkBaseOutStructure*)tail;
	return has ? feature : tail;
}

static void* vk_chain_features(VKFeatures* features, const SKDBool* known, void* tail) {
	void* const constant_data = vk_chain(known[5], &features->constant_data, tail);
	void* const replicated = vk_chain(known[4], &features->replicated, constant_data);
	void* const rotate = vk_chain(known[2], &features->subgroup_rotate, replicated);
	void* const float2 = vk_chain(known[1], &features->atomic_float2, rotate);
	features->vulkan12.pNext = vk_chain(known[0], &features->atomic_float, float2);
	return &features->vulkan12;
}

static void* vk_enable_features(VKDevice* vk, VKFeatures* features, SKDGenOptions* options,
                                void* tail, const char** extensions, SKDUint32* n_extensions)
{
	VkExtensionProperties have[512];
	SKDUint32 n_have = SKD_COUNTOF(have);
	VkPhysicalDeviceFeatures2 query = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
	skd_memory_fill(features, 0, sizeof *features);
	features->atomic_float.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT;
	features->atomic_float2.sType =
		VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_2_FEATURES_EXT;
	features->subgroup_rotate.sType =
		VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES_KHR;
	features->replicated.sType =
		VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT;
	features->constant_data.sType =
		VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CONSTANT_DATA_FEATURES_KHR;
	features->vulkan12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
	vk->EnumerateDeviceExtensionProperties(vk->physical, SKD_NULLPTR, &n_have, have);
	const char* const names[6] = {
		VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME, VK_EXT_SHADER_ATOMIC_FLOAT_2_EXTENSION_NAME,
		VK_KHR_SHADER_SUBGROUP_ROTATE_EXTENSION_NAME, VK_EXT_SHADER_VIEWPORT_INDEX_LAYER_EXTENSION_NAME,
		VK_EXT_SHADER_REPLICATED_COMPOSITES_EXTENSION_NAME,
		VK_KHR_SHADER_CONSTANT_DATA_EXTENSION_NAME
	};
	SKDBool known[6];
	for (SKDUint32 i = 0; i < 6; i++) {
		known[i] = vk_has_extension(have, n_have, names[i]);
		extensions[*n_extensions] = names[i];
		*n_extensions += known[i];
	}
	query.pNext = vk_chain_features(features, known, SKD_NULLPTR);
	vk->GetPhysicalDeviceFeatures2(vk->physical, &query);
	options->vk_shader_atomic_float = features->atomic_float.shaderBufferFloat32Atomics
	                               && features->atomic_float.shaderBufferFloat32AtomicAdd
	                               && features->atomic_float.shaderSharedFloat32Atomics
	                               && features->atomic_float.shaderSharedFloat32AtomicAdd;
	options->vk_shader_atomic_float2 = features->atomic_float2.shaderBufferFloat32AtomicMinMax
	                                && features->atomic_float2.shaderSharedFloat32AtomicMinMax;
	options->vk_shader_atomic_int64 = features->vulkan12.shaderBufferInt64Atomics
	                               && features->vulkan12.shaderSharedInt64Atomics;
	options->vk_shader_subgroup_rotate = features->subgroup_rotate.shaderSubgroupRotate != VK_FALSE;
	options->vk_shader_replicated_composites =
		features->replicated.shaderReplicatedComposites != VK_FALSE;
	options->vk_shader_constant_data = features->constant_data.shaderConstantData != VK_FALSE;
	options->vk_scalar_block_layout = features->vulkan12.scalarBlockLayout != VK_FALSE;
	options->vk_uniform_buffer_standard_layout =
		features->vulkan12.uniformBufferStandardLayout != VK_FALSE;
	skd_memory_fill(&features->vulkan12, 0, sizeof features->vulkan12);
	features->vulkan12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
	features->vulkan12.shaderBufferInt64Atomics = options->vk_shader_atomic_int64;
	features->vulkan12.shaderSharedInt64Atomics = options->vk_shader_atomic_int64;
	features->vulkan12.scalarBlockLayout = options->vk_scalar_block_layout;
	features->vulkan12.uniformBufferStandardLayout = options->vk_uniform_buffer_standard_layout;
	return vk_chain_features(features, known, tail);
}

static SKDBool vk_create_device(VKDevice* vk, SKDGenOptions* options) {
	const float priority = 1.0f;
	const char* extensions[8] = { VK_KHR_SWAPCHAIN_EXTENSION_NAME };
	SKDUint32 n_extensions = 1;
	VKFeatures features;
	VkPhysicalDeviceMaintenance9FeaturesKHR maintenance9 = {
		VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_9_FEATURES_KHR
	};
	VkDeviceQueueCreateInfo queue = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
	VkPhysicalDeviceVulkan13Features vulkan13 = {
		VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES
	};
	VkPhysicalDeviceFeatures2 core = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
	VkPhysicalDeviceFeatures has;
	VkDeviceCreateInfo info = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
	void* const tail = vk->maintenance9 ? &maintenance9 : SKD_NULLPTR;
	vk->GetPhysicalDeviceFeatures(vk->physical, &has);
	queue.queueFamilyIndex = vk->family;
	queue.queueCount = 1;
	queue.pQueuePriorities = &priority;
	vulkan13.dynamicRendering = VK_TRUE;
	vulkan13.shaderDemoteToHelperInvocation = VK_TRUE;
	vulkan13.shaderTerminateInvocation = VK_TRUE;
	vulkan13.shaderIntegerDotProduct = VK_TRUE;
	maintenance9.maintenance9 = VK_TRUE;
	extensions[n_extensions] = VK_KHR_MAINTENANCE_9_EXTENSION_NAME;
	n_extensions += vk->maintenance9;
	vulkan13.pNext = vk_enable_features(vk, &features, options, tail, extensions, &n_extensions);
	core.pNext = &vulkan13;
	core.features.shaderStorageImageWriteWithoutFormat = has.shaderStorageImageWriteWithoutFormat;
	core.features.shaderImageGatherExtended = has.shaderImageGatherExtended;
	core.features.shaderResourceMinLod = has.shaderResourceMinLod;
	core.features.shaderResourceResidency = has.shaderResourceResidency;
	core.features.imageCubeArray = has.imageCubeArray;
	core.features.shaderClipDistance = has.shaderClipDistance;
	core.features.shaderCullDistance = has.shaderCullDistance;
	core.features.multiViewport = has.multiViewport;
	core.features.geometryShader = has.geometryShader;
	info.pNext = &core;
	info.queueCreateInfoCount = 1;
	info.pQueueCreateInfos = &queue;
	info.enabledExtensionCount = n_extensions;
	info.ppEnabledExtensionNames = extensions;
	if (!vk_check(CreateDevice, vk->physical, &info, SKD_NULLPTR, &vk->device)) {
		return false;
	}
	VK_DEVICE(VK_FUNCTION_LOAD_DEVICE)
	vk->GetDeviceQueue(vk->device, vk->family, 0, &vk->queue);
	return true;
}

static SKDBool vk_allocate_memory(VKDevice* vk, VkMemoryPropertyFlags flags,
                                  VkMemoryRequirements need, VkDeviceMemory* memory)
{
	VkMemoryAllocateInfo info = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
	info.allocationSize = need.size;
	for (SKDUint32 n = vk->memory_properties.memoryTypeCount, i = 0; i < n; i++) {
		if ((need.memoryTypeBits >> i & 1u)
		 && (vk->memory_properties.memoryTypes[i].propertyFlags & flags) == flags)
		{
			info.memoryTypeIndex = i;
			return vk_check(AllocateMemory, vk->device, &info, SKD_NULLPTR, memory);
		}
	}
	return rhi_fail(vk, "Vulkan: no memory type fits");
}

static SKDBool vk_begin_commands(VKDevice* vk) {
	VkCommandBufferBeginInfo info = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
	info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	return vk_check(ResetCommandBuffer, vk->commands, 0)
	    && vk_check(BeginCommandBuffer, vk->commands, &info);
}

static SKDBool vk_end_commands(VKDevice* vk, SKDBool present) {
	const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
	VkSubmitInfo info = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
	info.commandBufferCount = 1;
	info.pCommandBuffers = &vk->commands;
	if (present) {
		info.waitSemaphoreCount = 1;
		info.pWaitSemaphores = &vk->acquired;
		info.pWaitDstStageMask = &stage;
		info.signalSemaphoreCount = 1;
		info.pSignalSemaphores = &vk->rendered;
	}
	return vk_check(EndCommandBuffer, vk->commands)
	    && vk_check(QueueSubmit, vk->queue, 1, &info, vk->fence)
	    && vk_check(WaitForFences, vk->device, 1, &vk->fence, VK_TRUE, ~(SKDUint64)0)
	    && vk_check(ResetFences, vk->device, 1, &vk->fence);
}

static void vk_transition(VKDevice* vk, VkImage image, VkImageAspectFlags aspect,
                          VkImageLayout from, VkImageLayout to)
{
	VkImageMemoryBarrier barrier = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
	barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
	barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
	barrier.oldLayout = from;
	barrier.newLayout = to;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.image = image;
	barrier.subresourceRange.aspectMask = aspect;
	barrier.subresourceRange.levelCount = VK_REMAINING_MIP_LEVELS;
	barrier.subresourceRange.layerCount = VK_REMAINING_ARRAY_LAYERS;
	vk->CmdPipelineBarrier(vk->commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
		VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, SKD_NULLPTR, 0, SKD_NULLPTR, 1, &barrier);
}

static void vk_transition_texture(VKDevice* vk, VKTexture* texture, VkImageLayout layout) {
	vk_transition(vk, texture->image, texture->aspect, texture->layout, layout);
	texture->layout = layout;
}

static SKDBool vk_init_buffer(VKDevice* vk, VkDeviceSize size, VkBufferUsageFlags usage,
                              VKBuffer* buffer)
{
	const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
	                                 | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
	VkBufferCreateInfo info = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	VkMemoryRequirements need;
	info.size = size;
	info.usage = usage;
	if (!vk_check(CreateBuffer, vk->device, &info, SKD_NULLPTR, &buffer->buffer)) {
		return false;
	}
	vk->GetBufferMemoryRequirements(vk->device, buffer->buffer, &need);
	return vk_allocate_memory(vk, host, need, &buffer->memory)
	    && vk_check(BindBufferMemory, vk->device, buffer->buffer, buffer->memory, 0)
	    && vk_check(MapMemory, vk->device, buffer->memory, 0, VK_WHOLE_SIZE, 0, &buffer->mapped);
}

static void vk_fini_buffer(VKDevice* vk, const VKBuffer* buffer) {
	vk->DestroyBuffer(vk->device, buffer->buffer, SKD_NULLPTR);
	vk->FreeMemory(vk->device, buffer->memory, SKD_NULLPTR);
}

static void vk_fini_texture(VKDevice* vk, const VKTexture* texture) {
	vk->DestroyImageView(vk->device, texture->view, SKD_NULLPTR);
	vk->DestroyImage(vk->device, texture->image, SKD_NULLPTR);
	vk->FreeMemory(vk->device, texture->memory, SKD_NULLPTR);
}

static void vk_fini_program(VKDevice* vk, const VKProgram* program) {
	vk->DestroyPipeline(vk->device, program->pipeline, SKD_NULLPTR);
	vk->DestroyPipelineLayout(vk->device, program->layout, SKD_NULLPTR);
	for (SKDUint32 i = 0; i < VK_SETS; i++) {
		vk->DestroyDescriptorSetLayout(vk->device, program->set_layouts[i], SKD_NULLPTR);
	}
}

static SKDBool vk_init_texture(VKDevice* vk, VKTexture* texture, RHIFormat format,
                               const void* texels)
{
	static const VkImageViewType VIEWS[] = {
		VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_IMAGE_VIEW_TYPE_CUBE,
		VK_IMAGE_VIEW_TYPE_CUBE_ARRAY
	};
	VkImageCreateInfo image = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
	VkImageViewCreateInfo view = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
	VkMemoryRequirements need;
	image.imageType = VK_IMAGE_TYPE_2D;
	image.format = VK_FORMATS[format];
	image.extent.width = texture->width;
	image.extent.height = texture->height;
	image.extent.depth = 1;
	image.mipLevels = texture->levels;
	image.arrayLayers = texture->array_layers;
	image.flags = texture->view_type >= RHI_VIEW_TYPE_CUBE ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0;
	image.samples = VK_SAMPLE_COUNT_1_BIT;
	image.tiling = VK_IMAGE_TILING_OPTIMAL;
	image.usage = texels ? VK_SAMPLED_USAGE : VK_ATTACHMENT_USAGE;
	image.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	if (!vk_check(CreateImage, vk->device, &image, SKD_NULLPTR, &texture->image)) {
		return false;
	}
	vk->GetImageMemoryRequirements(vk->device, texture->image, &need);
	view.image = texture->image;
	view.viewType = VIEWS[texture->view_type];
	view.format = VK_FORMATS[format];
	view.subresourceRange.aspectMask = VK_ASPECTS[format];
	texture->aspect = VK_ASPECTS[format];
	view.subresourceRange.levelCount = texture->levels;
	view.subresourceRange.layerCount = texture->array_layers;
	return vk_allocate_memory(vk, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, need, &texture->memory)
	    && vk_check(BindImageMemory, vk->device, texture->image, texture->memory, 0)
	    && vk_check(CreateImageView, vk->device, &view, SKD_NULLPTR, &texture->view);
}

static SKDBool vk_upload_texture(VKDevice* vk, VKTexture* texture, RHIFormat format,
                                 const void* texels)
{
	VkBufferImageCopy copies[16];
	VkDeviceSize size = 0;
	VKBuffer staging;
	skd_memory_fill(&staging, 0, sizeof staging);
	skd_memory_fill(copies, 0, sizeof copies);
	for (SKDUint32 l = 0; l < texture->levels; l++) {
		copies[l].bufferOffset = size;
		copies[l].imageSubresource.aspectMask = texture->aspect;
		copies[l].imageSubresource.mipLevel = l;
		copies[l].imageSubresource.layerCount = texture->array_layers;
		copies[l].imageExtent.width = rhi_extent(texture->width, l);
		copies[l].imageExtent.height = rhi_extent(texture->height, l);
		copies[l].imageExtent.depth = 1;
		size += rhi_level_size(format, texture->width, texture->height, l) * texture->array_layers;
	}
	SKDBool done = vk_init_buffer(vk, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &staging)
	            && vk_begin_commands(vk);
	if (done) {
		skd_memory_copy(staging.mapped, texels, (SKDLength)size);
		vk_transition_texture(vk, texture, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
		vk->CmdCopyBufferToImage(vk->commands, staging.buffer, texture->image,
			VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, texture->levels, copies);
		vk_transition_texture(vk, texture, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
		done = vk_end_commands(vk, false);
	}
	vk_fini_buffer(vk, &staging);
	return done;
}

static RHITexture vk_create_texture(RHIDevice* device, RHIFormat format, RHIViewType view_type,
                                    SKDUint32 width, SKDUint32 height, SKDUint32 layers,
                                    SKDUint32 levels, const void* texels)
{
	VKDevice* const vk = (VKDevice*)device;
	VKTexture texture;
	skd_memory_fill(&texture, 0, sizeof texture);
	if (levels > 16) {
		return rhi_fail(vk, "Vulkan: more than 16 levels");
	}
	texture.layout = VK_IMAGE_LAYOUT_UNDEFINED;
	texture.view_type = view_type;
	texture.width = width;
	texture.height = height;
	texture.array_layers = rhi_array_layers(view_type, layers);
	texture.levels = levels;
	if (!vk_init_texture(vk, &texture, format, texels)
	 || (texels && !vk_upload_texture(vk, &texture, format, texels))
	 || !skd_vec_push(device->ctx, vk->textures, texture))
	{
		vk_fini_texture(vk, &texture);
		return 0;
	}
	return (RHITexture)skd_vec_length(vk->textures);
}

static void vk_destroy_texture(RHIDevice* device, RHITexture texture) {
	VKDevice* const vk = (VKDevice*)device;
	VKTexture* const made = &vk->textures[texture - 1];
	vk->DeviceWaitIdle(vk->device);
	vk_fini_texture(vk, made);
	skd_memory_fill(made, 0, sizeof *made);
}

static SKDBool vk_create_swapchain(VKDevice* vk) {
	const VKTexture* const backing = &vk->textures[vk->rhi.backbuffer - 1];
	VkSurfaceCapabilitiesKHR caps;
	VkSurfaceFormatKHR formats[32];
	SKDUint32 count = SKD_COUNTOF(formats);
	VkSwapchainCreateInfoKHR info = { VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR };
	VkBool32 present = VK_FALSE;
	if (!SDL_Vulkan_CreateSurface(vk->rhi.window, vk->instance, SKD_NULLPTR, &vk->surface)) {
		return rhi_fail(vk, "SDL: {}", host_string(SDL_GetError()));
	}
	vk->GetPhysicalDeviceSurfaceSupportKHR(vk->physical, vk->family, vk->surface, &present);
	if (!present) {
		return rhi_fail(vk, "Vulkan: the queue cannot present to the window");
	} else if (!vk_check(GetPhysicalDeviceSurfaceCapabilitiesKHR, vk->physical, vk->surface, &caps)) {
		return false;
	} else if (vk->GetPhysicalDeviceSurfaceFormatsKHR(vk->physical, vk->surface, &count, formats) < 0
	        || count == 0)
	{
		return rhi_fail(vk, "Vulkan: the window has no surface formats");
	}
	info.surface = vk->surface;
	info.imageFormat = formats[0].format;
	info.imageColorSpace = formats[0].colorSpace;
	for (SKDUint32 i = 0; i < count; i++) {
		if (formats[i].format == VK_FORMAT_B8G8R8A8_UNORM
		 || formats[i].format == VK_FORMAT_R8G8B8A8_UNORM)
		{
			info.imageFormat = formats[i].format;
			info.imageColorSpace = formats[i].colorSpace;
		}
	}
	vk->extent = caps.currentExtent;
	if (caps.currentExtent.width == 0xffffffffu) {
		vk->extent.width = backing->width;
		vk->extent.height = backing->height;
	}
	info.minImageCount = SKD_MAX(caps.minImageCount, 2);
	if (caps.maxImageCount != 0) {
		info.minImageCount = SKD_MIN(info.minImageCount, caps.maxImageCount);
	}
	info.imageExtent = vk->extent;
	info.imageArrayLayers = 1;
	info.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
	info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
	info.preTransform = caps.currentTransform;
	info.compositeAlpha = (VkCompositeAlphaFlagBitsKHR)(caps.supportedCompositeAlpha
		& (0u - caps.supportedCompositeAlpha));
	info.presentMode = VK_PRESENT_MODE_MAILBOX_KHR;
	info.clipped = VK_TRUE;
	vk->n_images = SKD_COUNTOF(vk->images);
	return vk_check(CreateSwapchainKHR, vk->device, &info, SKD_NULLPTR, &vk->swapchain)
	    && vk_check(GetSwapchainImagesKHR, vk->device, vk->swapchain, &vk->n_images, vk->images);
}

static void vk_fini(RHIDevice* device) {
	VKDevice* const vk = (VKDevice*)device;
	if (vk->device) {
		vk->DeviceWaitIdle(vk->device);
		for skd_vec_each(VKProgram, program, vk->programs) {
			vk_fini_program(vk, program);
		}
		for skd_vec_each(VKBuffer, buffer, vk->buffers) {
			vk_fini_buffer(vk, buffer);
		}
		for skd_vec_each(VKTexture, texture, vk->textures) {
			vk_fini_texture(vk, texture);
		}
		for (SKDUint32 i = 0; i < RHI_FILTER_COUNT; i++) {
			vk->DestroySampler(vk->device, vk->samplers[i], SKD_NULLPTR);
		}
		vk->DestroySwapchainKHR(vk->device, vk->swapchain, SKD_NULLPTR);
		vk->DestroyDescriptorPool(vk->device, vk->descriptor_pool, SKD_NULLPTR);
		vk->DestroySemaphore(vk->device, vk->acquired, SKD_NULLPTR);
		vk->DestroySemaphore(vk->device, vk->rendered, SKD_NULLPTR);
		vk->DestroyFence(vk->device, vk->fence, SKD_NULLPTR);
		vk->DestroyCommandPool(vk->device, vk->command_pool, SKD_NULLPTR);
		vk->DestroyDevice(vk->device, SKD_NULLPTR);
	}
	skd_vec_delete(vk->programs);
	skd_vec_delete(vk->buffers);
	skd_vec_delete(vk->textures);
	if (vk->surface) {
		SDL_Vulkan_DestroySurface(vk->instance, vk->surface, SKD_NULLPTR);
	}
	if (vk->messenger) {
		vk->DestroyDebugUtilsMessengerEXT(vk->instance, vk->messenger, SKD_NULLPTR);
	}
	if (vk->instance) {
		vk->DestroyInstance(vk->instance, SKD_NULLPTR);
	}
	if (vk->library) {
		SDL_Vulkan_UnloadLibrary();
	}
}

static SKDBool vk_init(RHIDevice* device, SKDUint32 width, SKDUint32 height, SKDGenOptions* options)
{
	SKDContext* const ctx = device->ctx;
	VKDevice* const vk = (VKDevice*)device;
	VkPhysicalDevice devices[16];
	SKDUint32 count = SKD_COUNTOF(devices);
	VkCommandPoolCreateInfo pool = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
	VkCommandBufferAllocateInfo commands = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
	VkFenceCreateInfo fence = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
	VkSemaphoreCreateInfo semaphore = { VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
	VkDescriptorPoolSize sizes[5] = {
		{ VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 256 }, { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 256 },
		{ VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 256 }, { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 256 },
		{ VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 256 }
	};
	VkDescriptorPoolCreateInfo descriptors = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
	vk->maintenance9 = options->vk_maintenance9;
	if (!SDL_Vulkan_LoadLibrary(SKD_NULLPTR)) {
		return rhi_fail(vk, "SDL: {}", host_string(SDL_GetError()));
	}
	vk->library = true;
	vk->GetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)SDL_Vulkan_GetVkGetInstanceProcAddr();
	VK_GLOBAL(VK_FUNCTION_LOAD_GLOBAL)
	if (!vk_create_instance(vk)) {
		return false;
	} else if (vk->EnumeratePhysicalDevices(vk->instance, &count, devices) < 0) {
		return rhi_fail(vk, "Vulkan: no physical devices");
	}
	for (SKDUint32 i = 0; !vk->physical && i < count; i++) {
		VkPhysicalDeviceProperties properties;
		vk->GetPhysicalDeviceProperties(devices[i], &properties);
		if (properties.apiVersion >= VK_API_VERSION_1_3
		 && vk_find_family(vk, devices[i], &vk->family))
		{
			vk->physical = devices[i];
			vk->GetPhysicalDeviceMemoryProperties(devices[i], &vk->memory_properties);
		}
	}
	if (!vk->physical) {
		return rhi_fail(vk, "Vulkan: no device with Vulkan 1.3 and a queue for graphics and compute");
	} else if (!vk_create_device(vk, options)) {
		return false;
	} else if (!skd_vec_new(ctx, vk->programs, device->allocator, 4)
	        || !skd_vec_new(ctx, vk->buffers, device->allocator, 4)
	        || !skd_vec_new(ctx, vk->textures, device->allocator, 4))
	{
		return rhi_fail(vk, "out of memory");
	}
	pool.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
	pool.queueFamilyIndex = vk->family;
	commands.commandBufferCount = 1;
	commands.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
	descriptors.maxSets = 64;
	descriptors.poolSizeCount = SKD_COUNTOF(sizes);
	descriptors.pPoolSizes = sizes;
	if (!vk_check(CreateCommandPool, vk->device, &pool, SKD_NULLPTR, &vk->command_pool)) {
		return false;
	}
	commands.commandPool = vk->command_pool;
	if (!vk_check(AllocateCommandBuffers, vk->device, &commands, &vk->commands)
	 || !vk_check(CreateFence, vk->device, &fence, SKD_NULLPTR, &vk->fence)
	 || !vk_check(CreateSemaphore, vk->device, &semaphore, SKD_NULLPTR, &vk->acquired)
	 || !vk_check(CreateSemaphore, vk->device, &semaphore, SKD_NULLPTR, &vk->rendered)
	 || !vk_check(CreateDescriptorPool, vk->device, &descriptors, SKD_NULLPTR, &vk->descriptor_pool))
	{
		return false;
	}
	for (SKDUint32 i = 0; i < RHI_FILTER_COUNT; i++) {
		const VkFilter filter = i == RHI_FILTER_LINEAR ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
		VkSamplerCreateInfo info = { VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
		info.magFilter = filter;
		info.minFilter = filter;
		info.mipmapMode = i == RHI_FILTER_LINEAR
			? VK_SAMPLER_MIPMAP_MODE_LINEAR
			: VK_SAMPLER_MIPMAP_MODE_NEAREST;
		info.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
		info.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
		info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
		info.maxLod = VK_LOD_CLAMP_NONE;
		info.compareEnable = i == RHI_FILTER_COMPARE;
		info.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
		if (!vk_check(CreateSampler, vk->device, &info, SKD_NULLPTR, &vk->samplers[i])) {
			return false;
		}
	}
	device->backbuffer = vk_create_texture(device, RHI_FORMAT_RGBA8, RHI_VIEW_TYPE_2D, width, height,
		1, 1, SKD_NULLPTR);
	return device->backbuffer != 0;
}

static void vk_memory_barrier(VKDevice* vk) {
	VkMemoryBarrier barrier = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
	barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
	barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_HOST_READ_BIT;
	vk->CmdPipelineBarrier(vk->commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
		VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0,
		SKD_NULLPTR, 0, SKD_NULLPTR);
}

static SKDBool vk_create_pipeline(VKDevice* vk, const RHIShader* shaders, SKDLength count,
                                  VKProgram* program)
{
	static const VkDynamicState DYNAMIC[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
	const VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
	VkPipelineShaderStageCreateInfo stages[2];
	VkShaderModule modules[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
	char entries[2][256];
	SKDBool ok = false;
	VkPipelineVertexInputStateCreateInfo input = {
		VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO
	};
	VkPipelineInputAssemblyStateCreateInfo assembly = {
		VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO
	};
	VkPipelineViewportStateCreateInfo viewport = {
		VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO
	};
	VkPipelineRasterizationStateCreateInfo raster = {
		VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO
	};
	VkPipelineMultisampleStateCreateInfo multisample = {
		VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO
	};
	VkPipelineColorBlendAttachmentState attachment;
	VkPipelineColorBlendStateCreateInfo blend = {
		VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO
	};
	VkPipelineDynamicStateCreateInfo dynamic = {
		VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO
	};
	VkPipelineRenderingCreateInfo rendering = { VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO };
	VkGraphicsPipelineCreateInfo graphics = { VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
	VkComputePipelineCreateInfo compute = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
	for (SKDLength i = 0; i < count; i++) {
		VkShaderModuleCreateInfo info = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
		VkPipelineShaderStageCreateInfo stage = {
			VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO
		};
		const SKDLength length = SKD_MIN(skd_string_length(shaders[i].entry), sizeof entries[i] - 1);
		info.codeSize = skd_string_length(shaders[i].code);
		info.pCode = (const SKDUint32*)skd_slice_data(shaders[i].code);
		skd_memory_copy(entries[i], skd_slice_data(shaders[i].entry), length);
		entries[i][length] = '\0';
		if (!vk_check(CreateShaderModule, vk->device, &info, SKD_NULLPTR, &modules[i])) {
			goto cleanup;
		}
		stage.stage = VK_STAGES[shaders[i].stage];
		stage.module = modules[i];
		stage.pName = entries[i];
		stages[i] = stage;
	}
	program->bind_point = shaders[0].stage == RHI_STAGE_COMPUTE
		? VK_PIPELINE_BIND_POINT_COMPUTE
		: VK_PIPELINE_BIND_POINT_GRAPHICS;
	if (program->bind_point == VK_PIPELINE_BIND_POINT_COMPUTE) {
		compute.stage = stages[0];
		compute.layout = program->layout;
		ok = vk_check(CreateComputePipelines, vk->device, VK_NULL_HANDLE, 1, &compute, SKD_NULLPTR,
			&program->pipeline);
	} else {
		skd_memory_fill(&attachment, 0, sizeof attachment);
		assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
		viewport.viewportCount = 1;
		viewport.scissorCount = 1;
		raster.polygonMode = VK_POLYGON_MODE_FILL;
		raster.cullMode = VK_CULL_MODE_NONE;
		raster.lineWidth = 1.0f;
		multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
		attachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT
		                          | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
		blend.attachmentCount = 1;
		blend.pAttachments = &attachment;
		dynamic.dynamicStateCount = SKD_COUNTOF(DYNAMIC);
		dynamic.pDynamicStates = DYNAMIC;
		rendering.colorAttachmentCount = 1;
		rendering.pColorAttachmentFormats = &format;
		graphics.pNext = &rendering;
		graphics.stageCount = (SKDUint32)count;
		graphics.pStages = stages;
		graphics.pVertexInputState = &input;
		graphics.pInputAssemblyState = &assembly;
		graphics.pViewportState = &viewport;
		graphics.pRasterizationState = &raster;
		graphics.pMultisampleState = &multisample;
		graphics.pColorBlendState = &blend;
		graphics.pDynamicState = &dynamic;
		graphics.layout = program->layout;
		ok = vk_check(CreateGraphicsPipelines, vk->device, VK_NULL_HANDLE, 1, &graphics, SKD_NULLPTR,
			&program->pipeline);
	}
cleanup:
	for (SKDLength i = 0; i < count; i++) {
		vk->DestroyShaderModule(vk->device, modules[i], SKD_NULLPTR);
	}
	return ok;
}

static SKDUint32 vk_set_index(RHIKind kind) {
	return kind >= RHI_KIND_IMAGE ? 1 : 0;
}

static RHIProgram vk_create_program(RHIDevice* device, const RHIShader* shaders, SKDLength count,
                                    const RHIBinding* bindings, SKDLength n_bindings)
{
	VKDevice* const vk = (VKDevice*)device;
	VkDescriptorSetLayoutBinding slots[VK_SETS][RHI_BINDINGS];
	SKDUint32 counts[VK_SETS] = { 0, 0 };
	VkDescriptorSetLayoutCreateInfo set = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
	VkPipelineLayoutCreateInfo layout = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
	VKProgram program;
	skd_memory_fill(&program, 0, sizeof program);
	skd_memory_fill(slots, 0, sizeof slots);
	skd_memory_copy(program.bindings, bindings, sizeof *bindings * n_bindings);
	program.n_bindings = (SKDUint32)n_bindings;
	for (SKDLength i = 0; i < n_bindings; i++) {
		const RHIBinding binding = bindings[i];
		const SKDUint32 index = vk_set_index(binding.kind);
		if (binding.number >= RHI_BINDINGS || binding.slot >= RHI_BINDINGS) {
			const SKDUint32 last = (SKDUint32)RHI_BINDINGS - 1;
			return rhi_fail(vk, "Vulkan: binding {} is past {}", binding.slot, last);
		}
		VkDescriptorSetLayoutBinding* const slot = &slots[index][counts[index]++];
		slot->binding = binding.slot;
		slot->descriptorType = VK_TYPES[binding.kind];
		slot->descriptorCount = 1;
		slot->stageFlags = VK_SHADER_STAGE_ALL;
	}
	for (SKDUint32 i = 0; i < VK_SETS; i++) {
		set.bindingCount = counts[i];
		set.pBindings = slots[i];
		if (!vk_check(CreateDescriptorSetLayout, vk->device, &set, SKD_NULLPTR,
		              &program.set_layouts[i]))
		{
			goto cleanup;
		}
	}
	layout.setLayoutCount = VK_SETS;
	layout.pSetLayouts = program.set_layouts;
	if (vk_check(CreatePipelineLayout, vk->device, &layout, SKD_NULLPTR, &program.layout)
	 && vk_create_pipeline(vk, shaders, count, &program)
	 && skd_vec_push(device->ctx, vk->programs, program))
	{
		return (RHIProgram)skd_vec_length(vk->programs);
	}
cleanup:
	vk_fini_program(vk, &program);
	return 0;
}

static void vk_destroy_program(RHIDevice* device, RHIProgram program) {
	VKDevice* const vk = (VKDevice*)device;
	VKProgram* const made = &vk->programs[program - 1];
	vk->DeviceWaitIdle(vk->device);
	vk_fini_program(vk, made);
	skd_memory_fill(made, 0, sizeof *made);
}

static RHIBuffer vk_create_buffer(RHIDevice* device, RHIKind kind, const void* data, SKDLength size)
{
	VKDevice* const vk = (VKDevice*)device;
	const VkBufferUsageFlags usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT
	                               | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
	VKBuffer buffer;
	skd_memory_fill(&buffer, 0, sizeof buffer);
	buffer.kind = kind;
	if (!vk_init_buffer(vk, size, usage, &buffer)
	 || !skd_vec_push(device->ctx, vk->buffers, buffer))
	{
		vk_fini_buffer(vk, &buffer);
		return 0;
	}
	skd_memory_copy(buffer.mapped, data, size);
	return (RHIBuffer)skd_vec_length(vk->buffers);
}

static void vk_destroy_buffer(RHIDevice* device, RHIBuffer buffer) {
	VKDevice* const vk = (VKDevice*)device;
	VKBuffer* const made = &vk->buffers[buffer - 1];
	vk->DeviceWaitIdle(vk->device);
	vk_fini_buffer(vk, made);
	skd_memory_fill(made, 0, sizeof *made);
}

static SKDBool vk_upload_buffer(RHIDevice* device, RHIBuffer buffer, const void* data,
                                SKDLength size)
{
	VKDevice* const vk = (VKDevice*)device;
	skd_memory_copy(vk->buffers[buffer - 1].mapped, data, size);
	return true;
}

static SKDBool vk_download_buffer(RHIDevice* device, RHIBuffer buffer, void* data, SKDLength size) {
	VKDevice* const vk = (VKDevice*)device;
	skd_memory_copy(data, vk->buffers[buffer - 1].mapped, size);
	return true;
}

static SKDBool vk_download_texture(RHIDevice* device, RHITexture texture, SKDUint8* rgba) {
	VKDevice* const vk = (VKDevice*)device;
	VKTexture* const made = &vk->textures[texture - 1];
	const VkDeviceSize size = (VkDeviceSize)made->width * made->height * 4;
	VKBuffer staging;
	VkBufferImageCopy copy;
	skd_memory_fill(&staging, 0, sizeof staging);
	skd_memory_fill(&copy, 0, sizeof copy);
	copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	copy.imageSubresource.layerCount = 1;
	copy.imageExtent.width = made->width;
	copy.imageExtent.height = made->height;
	copy.imageExtent.depth = 1;
	SKDBool done = vk_init_buffer(vk, size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &staging)
	            && vk_begin_commands(vk);
	if (done) {
		vk_transition_texture(vk, made, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
		vk->CmdCopyImageToBuffer(vk->commands, made->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			staging.buffer, 1, &copy);
		vk_memory_barrier(vk);
		done = vk_end_commands(vk, false);
	}
	if (done) {
		skd_memory_copy(rgba, staging.mapped, (SKDLength)size);
	}
	vk_fini_buffer(vk, &staging);
	return done;
}

static SKDBool vk_bind_resources(VKDevice* vk, const VKProgram* program,
                                 SKDUint32 bound[][RHI_BINDINGS])
{
	VkDescriptorSetAllocateInfo info = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
	VkDescriptorBufferInfo ranges[RHI_BINDINGS];
	VkDescriptorImageInfo images[RHI_BINDINGS];
	VkWriteDescriptorSet writes[RHI_BINDINGS];
	VkDescriptorSet sets[VK_SETS];
	info.descriptorPool = vk->descriptor_pool;
	info.descriptorSetCount = VK_SETS;
	info.pSetLayouts = program->set_layouts;
	if (!vk_check(AllocateDescriptorSets, vk->device, &info, sets)) {
		return false;
	}
	for (SKDUint32 n = program->n_bindings, i = 0; i < n; i++) {
		const VkWriteDescriptorSet write = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
		const RHIBinding binding = program->bindings[i];
		const SKDBool image = binding.kind >= RHI_KIND_IMAGE;
		const SKDUint32 slot = bound[SKD_MIN(binding.kind, RHI_KIND_TEXTURE)][binding.number];
		if (slot == 0) {
			return rhi_fail(vk, "Vulkan: binding {} has nothing bound", binding.number);
		}
		writes[i] = write;
		writes[i].dstSet = sets[vk_set_index(binding.kind)];
		writes[i].dstBinding = binding.slot;
		writes[i].descriptorCount = 1;
		writes[i].descriptorType = VK_TYPES[binding.kind];
		if (image) {
			images[i].sampler = binding.kind == RHI_KIND_SAMPLED
				? vk->samplers[binding.filter]
				: VK_NULL_HANDLE;
			images[i].imageView = vk->textures[slot - 1].view;
			images[i].imageLayout = vk->textures[slot - 1].layout;
			writes[i].pImageInfo = &images[i];
		} else {
			ranges[i].buffer = vk->buffers[slot - 1].buffer;
			ranges[i].offset = 0;
			ranges[i].range = VK_WHOLE_SIZE;
			writes[i].pBufferInfo = &ranges[i];
		}
	}
	vk->UpdateDescriptorSets(vk->device, program->n_bindings, writes, 0, SKD_NULLPTR);
	vk->CmdBindDescriptorSets(vk->commands, program->bind_point, program->layout, 0, VK_SETS, sets, 0,
		SKD_NULLPTR);
	return true;
}

static void vk_begin_render_pass(VKDevice* vk, const RHIPass* pass) {
	VkRenderingAttachmentInfo colors[RHI_ATTACHMENTS];
	VkRenderingInfo info = { VK_STRUCTURE_TYPE_RENDERING_INFO };
	VkViewport viewport;
	VkRect2D area;
	for (SKDLength i = 0; i < pass->n_colors; i++) {
		const VkRenderingAttachmentInfo color = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
		const RHIAttachment* const attachment = &pass->colors[i];
		VKTexture* const texture = &vk->textures[attachment->texture - 1];
		const SKDBool clear = attachment->load_op == RHI_LOAD_OP_CLEAR;
		if (clear) {
			texture->layout = VK_IMAGE_LAYOUT_UNDEFINED;
		}
		vk_transition_texture(vk, texture, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
		colors[i] = color;
		colors[i].imageView = texture->view;
		colors[i].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
		colors[i].loadOp = clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
		colors[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
		skd_memory_copy(colors[i].clearValue.color.float32, attachment->clear,
			sizeof attachment->clear);
	}
	const VKTexture* const first = &vk->textures[pass->colors[0].texture - 1];
	area.offset.x = 0;
	area.offset.y = 0;
	area.extent.width = first->width;
	area.extent.height = first->height;
	viewport.x = 0.0f;
	viewport.y = (float)first->height;
	viewport.width = (float)first->width;
	viewport.height = -(float)first->height;
	viewport.minDepth = 0.0f;
	viewport.maxDepth = 1.0f;
	info.renderArea = area;
	info.layerCount = 1;
	info.colorAttachmentCount = (SKDUint32)pass->n_colors;
	info.pColorAttachments = colors;
	vk->CmdBeginRendering(vk->commands, &info);
	vk->CmdSetViewport(vk->commands, 0, 1, &viewport);
	vk->CmdSetScissor(vk->commands, 0, 1, &area);
}

static SKDBool vk_submit(RHIDevice* device, const RHICommand* commands, SKDLength count) {
	VKDevice* const vk = (VKDevice*)device;
	const SKDLength errors = device->errors;
	const VKProgram* program = SKD_NULLPTR;
	SKDBool drawing = false;
	SKDUint32 bound[RHI_KIND_SAMPLED][RHI_BINDINGS];
	skd_memory_fill(bound, 0, sizeof bound);
	if (!vk_check(ResetDescriptorPool, vk->device, vk->descriptor_pool, 0)
	 || !vk_begin_commands(vk))
	{
		return false;
	}
	for (SKDLength i = 0; i < count; i++) {
		const RHICommand* const command = &commands[i];
		if (command->op == RHI_OP_RENDER_PASS) {
			vk_begin_render_pass(vk, command->pass);
			drawing = true;
		} else if (command->op == RHI_OP_END_PASS) {
			if (drawing) {
				vk->CmdEndRendering(vk->commands);
			}
			drawing = false;
			vk_memory_barrier(vk);
		} else if (command->op == RHI_OP_BIND_PROGRAM) {
			program = &vk->programs[command->a - 1];
			vk->CmdBindPipeline(vk->commands, program->bind_point, program->pipeline);
		} else if (command->op == RHI_OP_BIND_BUFFER) {
			bound[vk->buffers[command->a - 1].kind][command->b] = command->a;
		} else if (command->op == RHI_OP_BIND_IMAGE) {
			bound[RHI_KIND_IMAGE][command->b] = command->a;
			vk_transition_texture(vk, &vk->textures[command->a - 1], VK_IMAGE_LAYOUT_GENERAL);
		} else if (command->op == RHI_OP_BIND_TEXTURE) {
			bound[RHI_KIND_TEXTURE][command->b] = command->a;
		} else if (command->op == RHI_OP_DRAW) {
			if (!vk_bind_resources(vk, program, bound)) {
				return false;
			}
			vk->CmdDraw(vk->commands, command->a, 1, command->b, command->c);
		} else if (command->op == RHI_OP_DISPATCH) {
			if (!vk_bind_resources(vk, program, bound)) {
				return false;
			}
			vk->CmdDispatch(vk->commands, command->a, command->b, command->c);
		}
	}
	return vk_end_commands(vk, false) && device->errors == errors;
}

static SKDBool vk_present(RHIDevice* device) {
	VKDevice* const vk = (VKDevice*)device;
	VKTexture* const backing = &vk->textures[device->backbuffer - 1];
	VkPresentInfoKHR present = { VK_STRUCTURE_TYPE_PRESENT_INFO_KHR };
	VkImageBlit blit;
	SKDUint32 index = 0;
	if (!vk->swapchain && !vk_create_swapchain(vk)) {
		return false;
	}
	const VkResult acquired = vk->AcquireNextImageKHR(vk->device, vk->swapchain, ~(SKDUint64)0,
		vk->acquired, VK_NULL_HANDLE, &index);
	if (acquired != VK_SUCCESS && acquired != VK_SUBOPTIMAL_KHR) {
		return vk_check_(vk, acquired, SKD_STRING("vkAcquireNextImageKHR"));
	}
	skd_memory_fill(&blit, 0, sizeof blit);
	blit.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	blit.srcSubresource.layerCount = 1;
	blit.srcOffsets[1].x = (SKDSint32)backing->width;
	blit.srcOffsets[1].y = (SKDSint32)backing->height;
	blit.srcOffsets[1].z = 1;
	blit.dstSubresource = blit.srcSubresource;
	blit.dstOffsets[1].x = (SKDSint32)vk->extent.width;
	blit.dstOffsets[1].y = (SKDSint32)vk->extent.height;
	blit.dstOffsets[1].z = 1;
	present.waitSemaphoreCount = 1;
	present.pWaitSemaphores = &vk->rendered;
	present.swapchainCount = 1;
	present.pSwapchains = &vk->swapchain;
	present.pImageIndices = &index;
	if (!vk_begin_commands(vk)) {
		return false;
	}
	vk_transition_texture(vk, backing, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
	vk_transition(vk, vk->images[index], VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
		VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
	vk->CmdBlitImage(vk->commands, backing->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		vk->images[index], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_NEAREST);
	vk_transition(vk, vk->images[index], VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
	if (!vk_end_commands(vk, true)) {
		return false;
	}
	const VkResult shown = vk->QueuePresentKHR(vk->queue, &present);
	return shown == VK_SUBOPTIMAL_KHR || vk_check_(vk, shown, SKD_STRING("vkQueuePresentKHR"));
}

static void vk_describe(RHIDevice* device, SKDStream* stream) {
	VKDevice* const vk = (VKDevice*)device;
	VkPhysicalDeviceDriverProperties driver = {
		VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES
	};
	VkPhysicalDeviceProperties2 properties = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
	properties.pNext = &driver;
	vk->GetPhysicalDeviceProperties2(vk->physical, &properties);
	const SKDUint32 version = properties.properties.apiVersion;
	const SKDUint32 major = VK_API_VERSION_MAJOR(version);
	const SKDUint32 minor = VK_API_VERSION_MINOR(version);
	const SKDUint32 patch = VK_API_VERSION_PATCH(version);
	const SKDString name = host_string(properties.properties.deviceName);
	const SKDString maker = host_string(driver.driverName);
	const SKDString info = host_string(driver.driverInfo);
	skd_fmt(stream, "Vulkan {}.{}.{}, {}, {} {}", major, minor, patch, name, maker, info);
}

const RHI VK_RHI = {
	SDL_WINDOW_VULKAN, 1u << RHI_LANGUAGE_SPIRV, sizeof(VKDevice), SKD_ALIGNOF(VKDevice), vk_init,
	vk_fini, vk_create_program, vk_destroy_program, vk_create_buffer, vk_destroy_buffer,
	vk_create_texture, vk_destroy_texture, vk_upload_buffer, vk_download_buffer, vk_download_texture,
	vk_submit, vk_present, vk_describe, SKD_NULLPTR,
	{ { SKD_NULLPTR, 0 }, SKD_STRING_INIT("vulkan1.3") }
};
