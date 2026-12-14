#include "rhi.h"

static const RHI* const RHIS[RHI_API_COUNT] = {
	&GL_RHI, &VK_RHI,
#ifdef RHI_VKD3D
	&DX_RHI
#endif
};

static const SKDString RHI_NAMES[RHI_API_COUNT] = {
	SKD_STRING_INIT("gl"), SKD_STRING_INIT("vk"), SKD_STRING_INIT("dx")
};

RHIApi rhi_find(SKDString name) {
	return (RHIApi)skd_string_search(RHI_NAMES, RHI_API_COUNT, sizeof(SKDString), name);
}

SKDBool rhi_available(RHIApi api) {
	const RHI* const rhi = RHIS[api];
	return rhi && (!rhi->available || rhi->available());
}

void rhi_select(RHI* rhi, RHIApi api) {
	*rhi = *RHIS[api];
}

SKDString rhi_name(RHIApi api) {
	return RHI_NAMES[api];
}

RHIDevice* rhi_device_new(RHI* rhi, SDL_Window* window, SKDUint32 width, SKDUint32 height,
                          const SKDAllocator* allocator, SKDContext* ctx)
{
	RHIDevice* const device = (RHIDevice*)skd_alloc(ctx, allocator, rhi->size, rhi->alignment, true);
	if (!device) {
		return SKD_NULLPTR;
	}
	device->window = window;
	device->ctx = ctx;
	device->allocator = allocator;
	device->languages = rhi->languages;
	if (!rhi->init(device, width, height, &rhi->options)) {
		rhi_device_delete(rhi, device);
		return SKD_NULLPTR;
	}
	return device;
}

void rhi_device_delete(const RHI* rhi, RHIDevice* device) {
	rhi->fini(device);
	skd_free(device->allocator, device, rhi->size, rhi->alignment);
}

SKDBool rhi_supports(const RHIDevice* device, RHILanguage language) {
	return device->languages >> language & 1u;
}

SKDUint32 rhi_texel_size(RHIFormat format) {
	static const SKDUint8 SIZES[] = { 4, 1, 16, 4, 4 };
	return SIZES[format];
}

SKDUint32 rhi_extent(SKDUint32 size, SKDUint32 level) {
	return SKD_MAX(size >> level, 1u);
}

SKDLength rhi_level_size(RHIFormat format, SKDUint32 width, SKDUint32 height, SKDUint32 level) {
	return (SKDLength)rhi_extent(width, level) * rhi_extent(height, level) * rhi_texel_size(format);
}

SKDUint32 rhi_array_layers(RHIViewType view_type, SKDUint32 layers) {
	return view_type >= RHI_VIEW_TYPE_CUBE ? layers * 6 : layers;
}
