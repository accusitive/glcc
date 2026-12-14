#define INITGUID
#define COBJMACROS
#define CINTERFACE
#define WIDL_C_INLINE_WRAPPERS
#define VK_NO_PROTOTYPES
#include "rhi.h"

#include <vulkan/vulkan.h>
#include <vkd3d_windows.h>
#include <vkd3d_d3d12.h>
#include <vkd3d_dxgi1_4.h>
#include <vkd3d_swapchain_factory.h>
#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>

#define DX_TARGETS 64
#define DX_VIEWS   256
#define DX_FORMAT  DXGI_FORMAT_R8G8B8A8_UNORM

#ifdef _WIN32
#define DX_DXGI "dxgi.dll"
#else
#define DX_DXGI "libdxvk_dxgi.so"
#endif

DEFINE_GUID(DX_IID_DXGI_DEVICE, 0x54ec77fa, 0x1377, 0x44e6, 0x8c, 0x32, 0x88, 0xfd, 0x5f, 0x44,
            0xc8, 0x4c);

typedef HRESULT (STDMETHODCALLTYPE* DXCreateFactory)(REFIID riid, void** factory);

typedef struct DXDevice         DXDevice;
typedef struct DXBuffer         DXBuffer;
typedef struct DXTexture        DXTexture;
typedef struct DXProgram        DXProgram;
typedef struct DXSurfaceFactory DXSurfaceFactory;

typedef void (STDMETHODCALLTYPE* DXSetRootDescriptorTable)(ID3D12GraphicsCommandList* list,
                                                           UINT index,
                                                           D3D12_GPU_DESCRIPTOR_HANDLE start);
typedef void (STDMETHODCALLTYPE* DXSetRootDescriptor)(ID3D12GraphicsCommandList* list, UINT index,
                                                      D3D12_GPU_VIRTUAL_ADDRESS at);

struct DXBuffer {
	ID3D12Resource* resource;
	void*           mapped;
	RHIKind         kind;
};

struct DXTexture {
	ID3D12Resource*       resource;
	D3D12_RESOURCE_STATES state;
	RHIFormat             format;
	RHIViewType           view_type;
	SKDUint32             width;
	SKDUint32             height;
	SKDUint32             array_layers;
	SKDUint32             levels;
};

struct DXProgram {
	ID3D12PipelineState* pipeline;
	ID3D12RootSignature* root_signature;
	SKDBool              compute;
	SKDUint32            n_bindings;
	RHIBinding           bindings[RHI_BINDINGS];
};

struct DXSurfaceFactory {
	IDXGIVkSurfaceFactory iface;
	SDL_Window*           window;
};

struct DXDevice {
	RHIDevice                                    rhi;
	SDL_SharedObject*                            core;
	SDL_SharedObject*                            library;
	PFN_D3D12_CREATE_DEVICE                      CreateDevice;
	PFN_D3D12_SERIALIZE_VERSIONED_ROOT_SIGNATURE SerializeRootSignature;
	ID3D12Device*                                device;
	ID3D12CommandQueue*                          queue;
	ID3D12CommandAllocator*                      command_allocator;
	ID3D12GraphicsCommandList*                   list;
	ID3D12Fence*                                 fence;
	SKDUint64                                    fence_value;
	ID3D12DescriptorHeap*                        targets;
	ID3D12DescriptorHeap*                        views;
	SKDUint32                                    rtv_increment;
	SKDUint32                                    view_increment;
	SKDUint32                                    n_views;
	DXSurfaceFactory                             surface;
	IDXGIVkSwapChain*                            swapchain;
	SKDVec(DXProgram)                            programs;
	SKDVec(DXBuffer)                             buffers;
	SKDVec(DXTexture)                            textures;
};

static const D3D12_ROOT_PARAMETER_TYPE DX_ROOT_PARAMETER_TYPES[] = {
	D3D12_ROOT_PARAMETER_TYPE_CBV, D3D12_ROOT_PARAMETER_TYPE_UAV,
	D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE, D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
	D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE
};

static const D3D12_DESCRIPTOR_RANGE_TYPE DX_RANGES[] = {
	D3D12_DESCRIPTOR_RANGE_TYPE_UAV, D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
	D3D12_DESCRIPTOR_RANGE_TYPE_SRV
};

static const DXGI_FORMAT DX_FORMATS[] = {
	DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R32G32B32A32_FLOAT,
	DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32_UINT
};

static const DXGI_FORMAT DX_VIEW_FORMATS[] = {
	DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R32G32B32A32_FLOAT,
	DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_UINT
};

static const D3D12_FILTER DX_FILTERS[] = {
	D3D12_FILTER_MIN_MAG_MIP_POINT, D3D12_FILTER_MIN_MAG_MIP_LINEAR,
	D3D12_FILTER_COMPARISON_MIN_MAG_MIP_POINT
};

static const D3D12_RESOURCE_STATES DX_ALL_SHADER_RESOURCE =
	D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

static SKDBool dx_check_(DXDevice* dx, HRESULT result, SKDString name) {
	return SUCCEEDED(result)
	    || rhi_fail(dx, "Direct3D 12: {} failed with {}", name, (SKDUint32)result);
}

#define dx_check(call, name) dx_check_(dx, (call), SKD_STRING(name))

static HRESULT STDMETHODCALLTYPE dx_surface_query(IDXGIVkSurfaceFactory* iface, REFIID riid,
                                                  void** object)
{
	const SKDBool known = IsEqualGUID(riid, &IID_IUnknown)
	                   || IsEqualGUID(riid, &IID_IDXGIVkSurfaceFactory);
	*object = known ? iface : SKD_NULLPTR;
	return known ? S_OK : E_NOINTERFACE;
}

static ULONG STDMETHODCALLTYPE dx_surface_hold(IDXGIVkSurfaceFactory* iface) {
	(void)iface;
	return 1;
}

static VkResult STDMETHODCALLTYPE dx_surface_create(IDXGIVkSurfaceFactory* iface,
                                                    VkInstance instance, VkPhysicalDevice adapter,
                                                    VkSurfaceKHR* surface)
{
	const DXSurfaceFactory* const made = (const DXSurfaceFactory*)iface;
	(void)adapter;
	return SDL_Vulkan_CreateSurface(made->window, instance, SKD_NULLPTR, surface)
		? VK_SUCCESS
		: VK_ERROR_INITIALIZATION_FAILED;
}

static IDXGIVkSurfaceFactoryVtbl DX_SURFACE = {
	dx_surface_query, dx_surface_hold, dx_surface_hold, dx_surface_create
};

static SKDBool dx_create_descriptor_heap(DXDevice* dx, D3D12_DESCRIPTOR_HEAP_TYPE type,
                                         SKDUint32 count, ID3D12DescriptorHeap** heap)
{
	D3D12_DESCRIPTOR_HEAP_DESC desc;
	skd_memory_fill(&desc, 0, sizeof desc);
	desc.Type = type;
	desc.NumDescriptors = count;
	desc.Flags = type == D3D12_DESCRIPTOR_HEAP_TYPE_RTV
		? D3D12_DESCRIPTOR_HEAP_FLAG_NONE
		: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
	const HRESULT result =
		ID3D12Device_CreateDescriptorHeap(dx->device, &desc, &IID_ID3D12DescriptorHeap, (void**)heap);
	return dx_check(result, "CreateDescriptorHeap");
}

static D3D12_CPU_DESCRIPTOR_HANDLE dx_cpu_handle(ID3D12DescriptorHeap* heap, SKDUint32 size,
                                                 SKDUint32 index)
{
	D3D12_CPU_DESCRIPTOR_HANDLE handle =
		ID3D12DescriptorHeap_GetCPUDescriptorHandleForHeapStart(heap);
	handle.ptr += (SIZE_T)size * index;
	return handle;
}

static SKDBool dx_begin_commands(DXDevice* dx) {
	ID3D12CommandAllocator* const allocator = dx->command_allocator;
	return dx_check(ID3D12CommandAllocator_Reset(allocator), "Reset")
	    && dx_check(ID3D12GraphicsCommandList_Reset(dx->list, allocator, SKD_NULLPTR), "Reset")
	    && (ID3D12GraphicsCommandList_SetDescriptorHeaps(dx->list, 1, &dx->views), true);
}

static SKDBool dx_end_commands(DXDevice* dx) {
	ID3D12CommandList* const list = (ID3D12CommandList*)dx->list;
	if (!dx_check(ID3D12GraphicsCommandList_Close(dx->list), "Close")) {
		return false;
	}
	ID3D12CommandQueue_ExecuteCommandLists(dx->queue, 1, &list);
	return dx_check(ID3D12CommandQueue_Signal(dx->queue, dx->fence, ++dx->fence_value), "Signal")
	    && dx_check(ID3D12Fence_SetEventOnCompletion(dx->fence, dx->fence_value, SKD_NULLPTR),
	                "SetEventOnCompletion");
}

static void dx_transition(DXDevice* dx, ID3D12Resource* resource, D3D12_RESOURCE_STATES from,
                          D3D12_RESOURCE_STATES to)
{
	D3D12_RESOURCE_BARRIER barrier;
	if (from == to) {
		return;
	}
	skd_memory_fill(&barrier, 0, sizeof barrier);
	barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
	barrier.Transition.pResource = resource;
	barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
	barrier.Transition.StateBefore = from;
	barrier.Transition.StateAfter = to;
	ID3D12GraphicsCommandList_ResourceBarrier(dx->list, 1, &barrier);
}

static void dx_transition_texture(DXDevice* dx, DXTexture* texture, D3D12_RESOURCE_STATES state) {
	dx_transition(dx, texture->resource, texture->state, state);
	texture->state = state;
}

static SKDBool dx_init_buffer(DXDevice* dx, D3D12_HEAP_TYPE type, SKDLength size, DXBuffer* buffer)
{
	D3D12_HEAP_PROPERTIES heap;
	D3D12_RESOURCE_DESC desc;
	const SKDBool custom = type == D3D12_HEAP_TYPE_CUSTOM;
	D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COPY_DEST;
	if (custom) {
		state = D3D12_RESOURCE_STATE_COMMON;
	} else if (type == D3D12_HEAP_TYPE_UPLOAD) {
		state = D3D12_RESOURCE_STATE_GENERIC_READ;
	}
	skd_memory_fill(&heap, 0, sizeof heap);
	skd_memory_fill(&desc, 0, sizeof desc);
	heap.Type = type;
	heap.CPUPageProperty = custom
		? D3D12_CPU_PAGE_PROPERTY_WRITE_BACK
		: D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
	heap.MemoryPoolPreference = custom ? D3D12_MEMORY_POOL_L0 : D3D12_MEMORY_POOL_UNKNOWN;
	desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
	desc.Width = SKD_ALIGN(SKD_MAX(size, 1), D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT);
	desc.Height = 1;
	desc.DepthOrArraySize = 1;
	desc.MipLevels = 1;
	desc.SampleDesc.Count = 1;
	desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
	desc.Flags = custom ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
	const HRESULT created = ID3D12Device_CreateCommittedResource(dx->device, &heap,
		D3D12_HEAP_FLAG_NONE, &desc, state, SKD_NULLPTR, &IID_ID3D12Resource,
		(void**)&buffer->resource);
	return dx_check(created, "CreateCommittedResource")
	    && dx_check(ID3D12Resource_Map(buffer->resource, 0, SKD_NULLPTR, &buffer->mapped), "Map");
}

static void dx_release(void* object) {
	if (object) {
		IUnknown_Release((IUnknown*)object);
	}
}

static void dx_fini_program(const DXProgram* program) {
	dx_release(program->pipeline);
	dx_release(program->root_signature);
}

static D3D12_CPU_DESCRIPTOR_HANDLE dx_rtv(const DXDevice* dx, RHITexture texture) {
	return dx_cpu_handle(dx->targets, dx->rtv_increment, texture - 1);
}

static void dx_copy_rows(SKDUint8* target, SKDLength target_pitch, const SKDUint8* source,
                         SKDLength source_pitch, SKDLength row, SKDUint32 rows)
{
	for (SKDUint32 y = 0; y < rows; y++) {
		skd_memory_copy(target + y * target_pitch, source + y * source_pitch, row);
	}
}

static SKDBool dx_upload_texture(DXDevice* dx, DXTexture* texture, const void* texels) {
	const RHIFormat format = texture->format;
	const SKDUint32 layers = texture->array_layers;
	const SKDUint8* level = (const SKDUint8*)texels;
	D3D12_TEXTURE_COPY_LOCATION from;
	D3D12_TEXTURE_COPY_LOCATION to;
	SKDLength size = 0;
	SKDLength offset = 0;
	DXBuffer staging;
	skd_memory_fill(&from, 0, sizeof from);
	skd_memory_fill(&to, 0, sizeof to);
	skd_memory_fill(&staging, 0, sizeof staging);
	for (SKDUint32 l = 0; l < texture->levels; l++) {
		const SKDUint32 row = rhi_extent(texture->width, l) * rhi_texel_size(format);
		const SKDLength face = (SKDLength)SKD_ALIGN(row, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT)
		                     * rhi_extent(texture->height, l);
		size = SKD_ALIGN(size, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT)
		     + SKD_ALIGN(face, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT) * layers;
	}
	SKDBool done = dx_init_buffer(dx, D3D12_HEAP_TYPE_UPLOAD, size, &staging)
	            && dx_begin_commands(dx);
	to.pResource = texture->resource;
	to.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
	from.pResource = staging.resource;
	from.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
	from.PlacedFootprint.Footprint.Format = DX_FORMATS[format];
	from.PlacedFootprint.Footprint.Depth = 1;
	for (SKDUint32 n = done ? texture->levels * layers : 0, i = 0; i < n; i++) {
		const SKDUint32 l = i / layers;
		const SKDUint32 width = rhi_extent(texture->width, l);
		const SKDUint32 height = rhi_extent(texture->height, l);
		const SKDUint32 row = width * rhi_texel_size(format);
		const SKDUint32 pitch = SKD_ALIGN(row, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
		offset = SKD_ALIGN(offset, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
		dx_copy_rows((SKDUint8*)staging.mapped + offset, pitch, level, row, row, height);
		from.PlacedFootprint.Offset = offset;
		from.PlacedFootprint.Footprint.Width = width;
		from.PlacedFootprint.Footprint.Height = height;
		from.PlacedFootprint.Footprint.RowPitch = pitch;
		to.SubresourceIndex = l + i % layers * texture->levels;
		ID3D12GraphicsCommandList_CopyTextureRegion(dx->list, &to, 0, 0, 0, &from, SKD_NULLPTR);
		level += rhi_level_size(format, texture->width, texture->height, l);
		offset += (SKDLength)pitch * height;
	}
	if (done) {
		dx_transition_texture(dx, texture, DX_ALL_SHADER_RESOURCE);
		done = dx_end_commands(dx);
	}
	dx_release(staging.resource);
	return done;
}

static RHITexture dx_create_texture(RHIDevice* device, RHIFormat format, RHIViewType view_type,
                                    SKDUint32 width, SKDUint32 height, SKDUint32 layers,
                                    SKDUint32 levels, const void* texels)
{
	DXDevice* const dx = (DXDevice*)device;
	const D3D12_RESOURCE_FLAGS read = format == RHI_FORMAT_D32F
		? D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL
		: D3D12_RESOURCE_FLAG_NONE;
	const D3D12_RESOURCE_FLAGS flags = texels
		? read
		: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
	D3D12_HEAP_PROPERTIES heap;
	D3D12_RESOURCE_DESC desc;
	DXTexture texture;
	skd_memory_fill(&heap, 0, sizeof heap);
	skd_memory_fill(&desc, 0, sizeof desc);
	skd_memory_fill(&texture, 0, sizeof texture);
	if (skd_vec_length(dx->textures) == DX_TARGETS) {
		return rhi_fail(dx, "Direct3D 12: more than {} textures", (SKDUint32)DX_TARGETS);
	} else if (levels > 16) {
		return rhi_fail(dx, "Direct3D 12: more than 16 levels");
	}
	heap.Type = D3D12_HEAP_TYPE_DEFAULT;
	desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
	desc.Width = width;
	desc.Height = height;
	texture.state = texels ? D3D12_RESOURCE_STATE_COPY_DEST : D3D12_RESOURCE_STATE_COMMON;
	texture.format = format;
	texture.view_type = view_type;
	texture.width = width;
	texture.height = height;
	texture.array_layers = rhi_array_layers(view_type, layers);
	texture.levels = levels;
	desc.DepthOrArraySize = (UINT16)texture.array_layers;
	desc.MipLevels = (UINT16)levels;
	desc.Format = DX_FORMATS[format];
	desc.SampleDesc.Count = 1;
	desc.Flags = flags;
	const HRESULT created = ID3D12Device_CreateCommittedResource(dx->device, &heap,
		D3D12_HEAP_FLAG_NONE, &desc, texture.state, SKD_NULLPTR, &IID_ID3D12Resource,
		(void**)&texture.resource);
	if (!dx_check(created, "CreateCommittedResource")
	 || (texels && !dx_upload_texture(dx, &texture, texels))
	 || !skd_vec_push(device->ctx, dx->textures, texture))
	{
		dx_release(texture.resource);
		return 0;
	}
	const RHITexture made = (RHITexture)skd_vec_length(dx->textures);
	if (!texels) {
		const D3D12_CPU_DESCRIPTOR_HANDLE rtv = dx_rtv(dx, made);
		ID3D12Device_CreateRenderTargetView(dx->device, texture.resource, SKD_NULLPTR, rtv);
	}
	return made;
}

static void dx_destroy_texture(RHIDevice* device, RHITexture texture) {
	DXDevice* const dx = (DXDevice*)device;
	DXTexture* const made = &dx->textures[texture - 1];
	dx_release(made->resource);
	skd_memory_fill(made, 0, sizeof *made);
}

static void dx_fini(RHIDevice* device) {
	DXDevice* const dx = (DXDevice*)device;
	for skd_vec_each(DXProgram, program, dx->programs) {
		dx_fini_program(program);
	}
	for skd_vec_each(const DXBuffer, buffer, dx->buffers) {
		dx_release(buffer->resource);
	}
	for skd_vec_each(const DXTexture, texture, dx->textures) {
		dx_release(texture->resource);
	}
	skd_vec_delete(dx->programs);
	skd_vec_delete(dx->buffers);
	skd_vec_delete(dx->textures);
	dx_release(dx->swapchain);
	dx_release(dx->views);
	dx_release(dx->targets);
	dx_release(dx->fence);
	dx_release(dx->list);
	dx_release(dx->command_allocator);
	dx_release(dx->queue);
	dx_release(dx->device);
	if (dx->library) {
		SDL_UnloadObject(dx->library);
	}
	if (dx->core) {
		SDL_UnloadObject(dx->core);
	}
}

static SKDBool dx_init(RHIDevice* device, SKDUint32 width, SKDUint32 height, SKDGenOptions* options)
{
	SKDContext* const ctx = device->ctx;
	DXDevice* const dx = (DXDevice*)device;
	D3D12_COMMAND_QUEUE_DESC queue;
	const D3D12_COMMAND_LIST_TYPE direct = D3D12_COMMAND_LIST_TYPE_DIRECT;
	const D3D12_DESCRIPTOR_HEAP_TYPE views = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
	(void)options;
	skd_memory_fill(&queue, 0, sizeof queue);
	queue.Type = direct;
	SDL_setenv_unsafe("VKD3D_DEBUG", "err", 0);
	SDL_setenv_unsafe("VKD3D_SHADER_CACHE_PATH", "0", 0);
	dx->core = SDL_LoadObject(RHI_VKD3D "/libvkd3d-proton-d3d12core.so");
	dx->library = dx->core ? SDL_LoadObject(RHI_VKD3D "/libvkd3d-proton-d3d12.so") : SKD_NULLPTR;
	if (!dx->library) {
		return rhi_fail(dx, "SDL: {}", host_string(SDL_GetError()));
	}
	dx->CreateDevice = (PFN_D3D12_CREATE_DEVICE)SDL_LoadFunction(dx->library, "D3D12CreateDevice");
	dx->SerializeRootSignature = (PFN_D3D12_SERIALIZE_VERSIONED_ROOT_SIGNATURE)SDL_LoadFunction(
		dx->library, "D3D12SerializeVersionedRootSignature");
	if (!dx->CreateDevice || !dx->SerializeRootSignature) {
		return rhi_fail(dx, "Direct3D 12: vkd3d-proton has no D3D12CreateDevice");
	}
	if (!dx_check(dx->CreateDevice(SKD_NULLPTR, D3D_FEATURE_LEVEL_12_0, &IID_ID3D12Device,
	              (void**)&dx->device), "D3D12CreateDevice")
	 || !dx_check(ID3D12Device_CreateCommandQueue(dx->device, &queue, &IID_ID3D12CommandQueue,
	              (void**)&dx->queue), "CreateCommandQueue")
	 || !dx_check(ID3D12Device_CreateCommandAllocator(dx->device, direct,
	              &IID_ID3D12CommandAllocator, (void**)&dx->command_allocator),
	              "CreateCommandAllocator")
	 || !dx_check(ID3D12Device_CreateCommandList(dx->device, 0, direct, dx->command_allocator,
	              SKD_NULLPTR, &IID_ID3D12GraphicsCommandList, (void**)&dx->list),
	              "CreateCommandList")
	 || !dx_check(ID3D12GraphicsCommandList_Close(dx->list), "Close")
	 || !dx_check(ID3D12Device_CreateFence(dx->device, 0, D3D12_FENCE_FLAG_NONE, &IID_ID3D12Fence,
	              (void**)&dx->fence), "CreateFence")
	 || !dx_create_descriptor_heap(dx, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, DX_TARGETS, &dx->targets)
	 || !dx_create_descriptor_heap(dx, views, DX_VIEWS, &dx->views))
	{
		return false;
	} else if (!skd_vec_new(ctx, dx->programs, device->allocator, 4)
	        || !skd_vec_new(ctx, dx->buffers, device->allocator, 4)
	        || !skd_vec_new(ctx, dx->textures, device->allocator, 4))
	{
		return rhi_fail(dx, "out of memory");
	}
	dx->rtv_increment = ID3D12Device_GetDescriptorHandleIncrementSize(dx->device,
		D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
	dx->view_increment = ID3D12Device_GetDescriptorHandleIncrementSize(dx->device, views);
	dx->surface.iface.lpVtbl = &DX_SURFACE;
	dx->surface.window = device->window;
	device->backbuffer = dx_create_texture(device, RHI_FORMAT_RGBA8, RHI_VIEW_TYPE_2D, width, height,
		1, 1, SKD_NULLPTR);
	return device->backbuffer != 0;
}

static D3D12_SHADER_BYTECODE dx_bytecode(const RHIShader* shader) {
	const SKDString code = shader->code;
	return skd_agg(D3D12_SHADER_BYTECODE){ skd_slice_data(code), skd_string_length(code) };
}

static SKDBool dx_create_pipeline(DXDevice* dx, const RHIShader* shaders, SKDLength count,
                                  DXProgram* program)
{
	D3D12_GRAPHICS_PIPELINE_STATE_DESC graphics;
	D3D12_COMPUTE_PIPELINE_STATE_DESC compute;
	program->compute = shaders[0].stage == RHI_STAGE_COMPUTE;
	if (program->compute) {
		skd_memory_fill(&compute, 0, sizeof compute);
		compute.pRootSignature = program->root_signature;
		compute.CS = dx_bytecode(&shaders[0]);
		const HRESULT result = ID3D12Device_CreateComputePipelineState(dx->device, &compute,
			&IID_ID3D12PipelineState, (void**)&program->pipeline);
		return dx_check(result, "CreateComputePipelineState");
	}
	skd_memory_fill(&graphics, 0, sizeof graphics);
	graphics.pRootSignature = program->root_signature;
	for (SKDLength i = 0; i < count; i++) {
		D3D12_SHADER_BYTECODE* const stage = shaders[i].stage == RHI_STAGE_VERTEX
			? &graphics.VS
			: &graphics.PS;
		*stage = dx_bytecode(&shaders[i]);
	}
	graphics.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
	graphics.SampleMask = ~0u;
	graphics.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
	graphics.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
	graphics.RasterizerState.DepthClipEnable = TRUE;
	graphics.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
	graphics.NumRenderTargets = 1;
	graphics.RTVFormats[0] = DX_FORMAT;
	graphics.SampleDesc.Count = 1;
	const HRESULT result = ID3D12Device_CreateGraphicsPipelineState(dx->device, &graphics,
		&IID_ID3D12PipelineState, (void**)&program->pipeline);
	return dx_check(result, "CreateGraphicsPipelineState");
}

static RHIProgram dx_create_program(RHIDevice* device, const RHIShader* shaders, SKDLength count,
                                    const RHIBinding* bindings, SKDLength n_bindings)
{
	DXDevice* const dx = (DXDevice*)device;
	D3D12_ROOT_PARAMETER1 params[RHI_BINDINGS];
	D3D12_DESCRIPTOR_RANGE1 ranges[RHI_BINDINGS];
	D3D12_STATIC_SAMPLER_DESC samplers[RHI_BINDINGS];
	D3D12_VERSIONED_ROOT_SIGNATURE_DESC desc;
	SKDUint32 sampled = 0;
	ID3DBlob* blob = SKD_NULLPTR;
	ID3DBlob* error = SKD_NULLPTR;
	DXProgram program;
	skd_memory_fill(&program, 0, sizeof program);
	skd_memory_fill(params, 0, sizeof params);
	skd_memory_fill(ranges, 0, sizeof ranges);
	skd_memory_fill(samplers, 0, sizeof samplers);
	skd_memory_fill(&desc, 0, sizeof desc);
	skd_memory_copy(program.bindings, bindings, sizeof *bindings * n_bindings);
	program.n_bindings = (SKDUint32)n_bindings;
	for (SKDLength i = 0; i < n_bindings; i++) {
		const RHIBinding binding = bindings[i];
		params[i].ParameterType = DX_ROOT_PARAMETER_TYPES[binding.kind];
		params[i].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
		if (binding.kind == RHI_KIND_SAMPLED) {
			D3D12_STATIC_SAMPLER_DESC* const sampler = &samplers[sampled++];
			sampler->Filter = DX_FILTERS[binding.filter];
			sampler->ComparisonFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
			sampler->AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
			sampler->AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
			sampler->AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
			sampler->MaxLOD = D3D12_FLOAT32_MAX;
			sampler->ShaderRegister = binding.number;
			sampler->RegisterSpace = 1;
			sampler->ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
		}
		if (binding.kind >= RHI_KIND_IMAGE) {
			ranges[i].RangeType = DX_RANGES[binding.kind - RHI_KIND_IMAGE];
			ranges[i].NumDescriptors = 1;
			ranges[i].BaseShaderRegister = binding.number;
			ranges[i].RegisterSpace = 1;
			ranges[i].Flags = D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE;
			params[i].DescriptorTable.NumDescriptorRanges = 1;
			params[i].DescriptorTable.pDescriptorRanges = &ranges[i];
		} else {
			params[i].Descriptor.ShaderRegister = binding.number;
			params[i].Descriptor.Flags = D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE;
		}
	}
	desc.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
	desc.Desc_1_1.NumParameters = program.n_bindings;
	desc.Desc_1_1.pParameters = params;
	desc.Desc_1_1.NumStaticSamplers = sampled;
	desc.Desc_1_1.pStaticSamplers = samplers;
	const HRESULT serialized = dx->SerializeRootSignature(&desc, &blob, &error);
	const SKDBool made = dx_check(serialized, "D3D12SerializeVersionedRootSignature")
	                  && dx_check(ID3D12Device_CreateRootSignature(dx->device, 0,
	                              ID3D10Blob_GetBufferPointer(blob), ID3D10Blob_GetBufferSize(blob),
	                              &IID_ID3D12RootSignature, (void**)&program.root_signature),
	                              "CreateRootSignature");
	dx_release(blob);
	dx_release(error);
	if (!made || !dx_create_pipeline(dx, shaders, count, &program)
	 || !skd_vec_push(device->ctx, dx->programs, program))
	{
		dx_fini_program(&program);
		return 0;
	}
	return (RHIProgram)skd_vec_length(dx->programs);
}

static void dx_destroy_program(RHIDevice* device, RHIProgram program) {
	DXDevice* const dx = (DXDevice*)device;
	DXProgram* const made = &dx->programs[program - 1];
	dx_fini_program(made);
	skd_memory_fill(made, 0, sizeof *made);
}

static RHIBuffer dx_create_buffer(RHIDevice* device, RHIKind kind, const void* data, SKDLength size)
{
	DXDevice* const dx = (DXDevice*)device;
	DXBuffer buffer;
	skd_memory_fill(&buffer, 0, sizeof buffer);
	buffer.kind = kind;
	if (!dx_init_buffer(dx, D3D12_HEAP_TYPE_CUSTOM, size, &buffer)
	 || !skd_vec_push(device->ctx, dx->buffers, buffer))
	{
		dx_release(buffer.resource);
		return 0;
	}
	skd_memory_copy(buffer.mapped, data, size);
	return (RHIBuffer)skd_vec_length(dx->buffers);
}

static void dx_destroy_buffer(RHIDevice* device, RHIBuffer buffer) {
	DXDevice* const dx = (DXDevice*)device;
	DXBuffer* const made = &dx->buffers[buffer - 1];
	dx_release(made->resource);
	skd_memory_fill(made, 0, sizeof *made);
}

static SKDBool dx_upload_buffer(RHIDevice* device, RHIBuffer buffer, const void* data,
                                SKDLength size)
{
	DXDevice* const dx = (DXDevice*)device;
	skd_memory_copy(dx->buffers[buffer - 1].mapped, data, size);
	return true;
}

static SKDBool dx_download_buffer(RHIDevice* device, RHIBuffer buffer, void* data, SKDLength size) {
	DXDevice* const dx = (DXDevice*)device;
	skd_memory_copy(data, dx->buffers[buffer - 1].mapped, size);
	return true;
}

static SKDBool dx_download_texture(RHIDevice* device, RHITexture texture, SKDUint8* rgba) {
	DXDevice* const dx = (DXDevice*)device;
	DXTexture* const made = &dx->textures[texture - 1];
	const SKDUint32 pitch = SKD_ALIGN(made->width * 4, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
	D3D12_TEXTURE_COPY_LOCATION from;
	D3D12_TEXTURE_COPY_LOCATION to;
	DXBuffer staging;
	skd_memory_fill(&from, 0, sizeof from);
	skd_memory_fill(&to, 0, sizeof to);
	skd_memory_fill(&staging, 0, sizeof staging);
	from.pResource = made->resource;
	from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
	to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
	to.PlacedFootprint.Footprint.Format = DX_FORMAT;
	to.PlacedFootprint.Footprint.Width = made->width;
	to.PlacedFootprint.Footprint.Height = made->height;
	to.PlacedFootprint.Footprint.Depth = 1;
	to.PlacedFootprint.Footprint.RowPitch = pitch;
	const SKDLength size = (SKDLength)pitch * made->height;
	SKDBool done = dx_init_buffer(dx, D3D12_HEAP_TYPE_READBACK, size, &staging)
	            && dx_begin_commands(dx);
	if (done) {
		to.pResource = staging.resource;
		dx_transition_texture(dx, made, D3D12_RESOURCE_STATE_COPY_SOURCE);
		ID3D12GraphicsCommandList_CopyTextureRegion(dx->list, &to, 0, 0, 0, &from, SKD_NULLPTR);
		done = dx_end_commands(dx);
	}
	if (done) {
		const SKDLength row = (SKDLength)made->width * 4;
		dx_copy_rows(rgba, row, (const SKDUint8*)staging.mapped, pitch, row, made->height);
	}
	dx_release(staging.resource);
	return done;
}

static D3D12_SHADER_RESOURCE_VIEW_DESC dx_srv_desc(const DXTexture* texture) {
	static const D3D12_SRV_DIMENSION DIMENSIONS[] = {
		D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
		D3D12_SRV_DIMENSION_TEXTURECUBE, D3D12_SRV_DIMENSION_TEXTURECUBEARRAY
	};
	D3D12_SHADER_RESOURCE_VIEW_DESC view;
	skd_memory_fill(&view, 0, sizeof view);
	view.Format = DX_VIEW_FORMATS[texture->format];
	view.ViewDimension = DIMENSIONS[texture->view_type];
	view.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
	if (texture->view_type == RHI_VIEW_TYPE_2D) {
		view.Texture2D.MipLevels = texture->levels;
	} else if (texture->view_type == RHI_VIEW_TYPE_2D_ARRAY) {
		view.Texture2DArray.MipLevels = texture->levels;
		view.Texture2DArray.ArraySize = texture->array_layers;
	} else if (texture->view_type == RHI_VIEW_TYPE_CUBE) {
		view.TextureCube.MipLevels = texture->levels;
	} else if (texture->view_type == RHI_VIEW_TYPE_CUBE_ARRAY) {
		view.TextureCubeArray.MipLevels = texture->levels;
		view.TextureCubeArray.NumCubes = texture->array_layers / 6;
	}
	return view;
}

static SKDBool dx_bind_resources(DXDevice* dx, const DXProgram* program,
                                 SKDUint32 bound[][RHI_BINDINGS])
{
	ID3D12GraphicsCommandList* const list = dx->list;
	const ID3D12GraphicsCommandListVtbl* const calls = list->lpVtbl;
	const SKDBool compute = program->compute;
	const DXSetRootDescriptorTable table = compute
		? calls->SetComputeRootDescriptorTable
		: calls->SetGraphicsRootDescriptorTable;
	const DXSetRootDescriptor views[2] = {
		compute ? calls->SetComputeRootConstantBufferView : calls->SetGraphicsRootConstantBufferView,
		compute ? calls->SetComputeRootUnorderedAccessView : calls->SetGraphicsRootUnorderedAccessView
	};
	for (SKDUint32 n = program->n_bindings, i = 0; i < n; i++) {
		const RHIBinding binding = program->bindings[i];
		const SKDBool image = binding.kind >= RHI_KIND_IMAGE;
		const SKDUint32 slot = bound[SKD_MIN(binding.kind, RHI_KIND_TEXTURE)][binding.number];
		if (slot == 0) {
			return rhi_fail(dx, "Direct3D 12: binding {} has nothing bound", binding.number);
		} else if (image && dx->n_views == DX_VIEWS) {
			return rhi_fail(dx, "Direct3D 12: more than {} views", (SKDUint32)DX_VIEWS);
		} else if (image) {
			const DXTexture* const texture = &dx->textures[slot - 1];
			ID3D12Resource* const resource = texture->resource;
			const SKDUint32 view = dx->n_views++;
			const D3D12_CPU_DESCRIPTOR_HANDLE at = dx_cpu_handle(dx->views, dx->view_increment, view);
			D3D12_GPU_DESCRIPTOR_HANDLE start =
				ID3D12DescriptorHeap_GetGPUDescriptorHandleForHeapStart(dx->views);
			start.ptr += (UINT64)dx->view_increment * view;
			if (binding.kind == RHI_KIND_IMAGE) {
				ID3D12Device_CreateUnorderedAccessView(dx->device, resource, SKD_NULLPTR, SKD_NULLPTR, at);
			} else {
				const D3D12_SHADER_RESOURCE_VIEW_DESC view = dx_srv_desc(texture);
				ID3D12Device_CreateShaderResourceView(dx->device, resource, &view, at);
			}
			table(list, i, start);
		} else {
			ID3D12Resource* const resource = dx->buffers[slot - 1].resource;
			const D3D12_GPU_VIRTUAL_ADDRESS address = ID3D12Resource_GetGPUVirtualAddress(resource);
			views[binding.kind](list, i, address);
		}
	}
	return true;
}

static void dx_begin_render_pass(DXDevice* dx, const RHIPass* pass) {
	D3D12_CPU_DESCRIPTOR_HANDLE colors[RHI_ATTACHMENTS];
	D3D12_VIEWPORT viewport;
	D3D12_RECT area;
	for (SKDLength i = 0; i < pass->n_colors; i++) {
		const RHIAttachment* const attachment = &pass->colors[i];
		DXTexture* const texture = &dx->textures[attachment->texture - 1];
		dx_transition_texture(dx, texture, D3D12_RESOURCE_STATE_RENDER_TARGET);
		colors[i] = dx_rtv(dx, attachment->texture);
		if (attachment->load_op == RHI_LOAD_OP_CLEAR) {
			ID3D12GraphicsCommandList_ClearRenderTargetView(dx->list, colors[i], attachment->clear, 0,
				SKD_NULLPTR);
		}
	}
	const DXTexture* const first = &dx->textures[pass->colors[0].texture - 1];
	area.left = 0;
	area.top = 0;
	area.right = (LONG)first->width;
	area.bottom = (LONG)first->height;
	viewport.TopLeftX = 0.0f;
	viewport.TopLeftY = 0.0f;
	viewport.Width = (float)first->width;
	viewport.Height = (float)first->height;
	viewport.MinDepth = 0.0f;
	viewport.MaxDepth = 1.0f;
	const UINT count = (UINT)pass->n_colors;
	ID3D12GraphicsCommandList_OMSetRenderTargets(dx->list, count, colors, FALSE, SKD_NULLPTR);
	ID3D12GraphicsCommandList_RSSetViewports(dx->list, 1, &viewport);
	ID3D12GraphicsCommandList_RSSetScissorRects(dx->list, 1, &area);
	ID3D12GraphicsCommandList_IASetPrimitiveTopology(dx->list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
}

static SKDBool dx_submit(RHIDevice* device, const RHICommand* commands, SKDLength count) {
	DXDevice* const dx = (DXDevice*)device;
	const SKDLength errors = device->errors;
	const DXProgram* program = SKD_NULLPTR;
	SKDUint32 bound[RHI_KIND_SAMPLED][RHI_BINDINGS];
	D3D12_RESOURCE_BARRIER uav_barrier;
	skd_memory_fill(bound, 0, sizeof bound);
	skd_memory_fill(&uav_barrier, 0, sizeof uav_barrier);
	uav_barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
	dx->n_views = 0;
	if (!dx_begin_commands(dx)) {
		return false;
	}
	for (SKDLength i = 0; i < count; i++) {
		const RHICommand* const command = &commands[i];
		if (command->op == RHI_OP_RENDER_PASS) {
			dx_begin_render_pass(dx, command->pass);
		} else if (command->op == RHI_OP_END_PASS) {
			ID3D12GraphicsCommandList_ResourceBarrier(dx->list, 1, &uav_barrier);
		} else if (command->op == RHI_OP_BIND_PROGRAM) {
			program = &dx->programs[command->a - 1];
			ID3D12GraphicsCommandList_SetPipelineState(dx->list, program->pipeline);
			(program->compute
				? dx->list->lpVtbl->SetComputeRootSignature
				: dx->list->lpVtbl->SetGraphicsRootSignature)(dx->list, program->root_signature);
		} else if (command->op == RHI_OP_BIND_BUFFER) {
			bound[dx->buffers[command->a - 1].kind][command->b] = command->a;
		} else if (command->op == RHI_OP_BIND_IMAGE) {
			DXTexture* const texture = &dx->textures[command->a - 1];
			bound[RHI_KIND_IMAGE][command->b] = command->a;
			dx_transition_texture(dx, texture, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		} else if (command->op == RHI_OP_BIND_TEXTURE) {
			bound[RHI_KIND_TEXTURE][command->b] = command->a;
		} else if (command->op == RHI_OP_DRAW) {
			if (!dx_bind_resources(dx, program, bound)) {
				return false;
			}
			ID3D12GraphicsCommandList_DrawInstanced(dx->list, command->a, 1, command->b, command->c);
		} else if (command->op == RHI_OP_DISPATCH) {
			if (!dx_bind_resources(dx, program, bound)) {
				return false;
			}
			ID3D12GraphicsCommandList_Dispatch(dx->list, command->a, command->b, command->c);
		}
	}
	return dx_end_commands(dx) && device->errors == errors;
}

static SKDBool dx_present(RHIDevice* device) {
	DXDevice* const dx = (DXDevice*)device;
	DXTexture* const backing = &dx->textures[device->backbuffer - 1];
	ID3D12Resource* image = SKD_NULLPTR;
	if (!dx->swapchain) {
		IDXGIVkSwapChainFactory* factory = SKD_NULLPTR;
		DXGI_SWAP_CHAIN_DESC1 desc;
		skd_memory_fill(&desc, 0, sizeof desc);
		desc.Width = backing->width;
		desc.Height = backing->height;
		desc.Format = DX_FORMAT;
		desc.SampleDesc.Count = 1;
		desc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
		desc.BufferCount = 2;
		desc.Scaling = DXGI_SCALING_STRETCH;
		desc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
		desc.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
		const HRESULT queried = ID3D12CommandQueue_QueryInterface(dx->queue,
			&IID_IDXGIVkSwapChainFactory, (void**)&factory);
		const SKDBool made = dx_check(queried, "QueryInterface")
		                  && dx_check(IDXGIVkSwapChainFactory_CreateSwapChain(factory,
		                              &dx->surface.iface, &desc, &dx->swapchain), "CreateSwapChain");
		dx_release(factory);
		if (!made) {
			return false;
		}
	}
	const UINT index = IDXGIVkSwapChain_GetImageIndex(dx->swapchain);
	const HRESULT result =
		IDXGIVkSwapChain_GetImage(dx->swapchain, index, &IID_ID3D12Resource, (void**)&image);
	if (!dx_check(result, "GetImage")) {
		return false;
	}
	SKDBool ok = dx_begin_commands(dx);
	if (ok) {
		dx_transition_texture(dx, backing, D3D12_RESOURCE_STATE_COPY_SOURCE);
		dx_transition(dx, image, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST);
		ID3D12GraphicsCommandList_CopyResource(dx->list, image, backing->resource);
		dx_transition(dx, image, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT);
		ok = dx_end_commands(dx)
		  && dx_check(IDXGIVkSwapChain_Present(dx->swapchain, 0, 0, SKD_NULLPTR), "Present");
	}
	dx_release(image);
	return ok;
}

static void dx_describe(RHIDevice* device, SKDStream* stream) {
	DXDevice* const dx = (DXDevice*)device;
	static const D3D_FEATURE_LEVEL LEVELS[] = {
		D3D_FEATURE_LEVEL_12_2, D3D_FEATURE_LEVEL_12_1, D3D_FEATURE_LEVEL_12_0,
		D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0
	};
	D3D12_FEATURE_DATA_FEATURE_LEVELS levels;
	D3D12_FEATURE_DATA_SHADER_MODEL model;
	D3D12_FEATURE_DATA_D3D12_OPTIONS options;
	skd_memory_fill(&levels, 0, sizeof levels);
	skd_memory_fill(&options, 0, sizeof options);
	levels.NumFeatureLevels = SKD_COUNTOF(LEVELS);
	levels.pFeatureLevelsRequested = LEVELS;
	model.HighestShaderModel = D3D_SHADER_MODEL_6_9;
	ID3D12Device_CheckFeatureSupport(dx->device, D3D12_FEATURE_FEATURE_LEVELS, &levels,
		sizeof levels);
	while (model.HighestShaderModel > D3D_SHADER_MODEL_5_1
	    && FAILED(ID3D12Device_CheckFeatureSupport(dx->device, D3D12_FEATURE_SHADER_MODEL, &model,
	              sizeof model)))
	{
		model.HighestShaderModel = (D3D_SHADER_MODEL)(model.HighestShaderModel - 1);
	}
	ID3D12Device_CheckFeatureSupport(dx->device, D3D12_FEATURE_D3D12_OPTIONS, &options,
		sizeof options);
	skd_stream_print(stream, SKD_STRING("Direct3D 12, "));
	SDL_SharedObject* const dxgi = SDL_LoadObject(DX_DXGI);
	const DXCreateFactory create = dxgi
		? (DXCreateFactory)SDL_LoadFunction(dxgi, "CreateDXGIFactory1")
		: SKD_NULLPTR;
	IDXGIFactory4* factory = SKD_NULLPTR;
	IDXGIAdapter* adapter = SKD_NULLPTR;
	DXGI_ADAPTER_DESC desc;
	SKDUint64 driver = 0;
	if (create && SUCCEEDED(create(&IID_IDXGIFactory4, (void**)&factory))
	 && SUCCEEDED(IDXGIFactory4_EnumAdapterByLuid(factory, ID3D12Device_GetAdapterLuid(dx->device),
	              &IID_IDXGIAdapter, (void**)&adapter))
	 && SUCCEEDED(IDXGIAdapter_GetDesc(adapter, &desc)))
	{
		for (SKDLength i = 0; i < SKD_COUNTOF(desc.Description) && desc.Description[i]; i++) {
			skd_stream_print_char(stream, desc.Description[i] < 0x80 ? (char)desc.Description[i] : '?');
		}
		if (SUCCEEDED(IDXGIAdapter_CheckInterfaceSupport(adapter, &DX_IID_DXGI_DEVICE, &driver))) {
			skd_fmt(stream, ", driver {}.{}.{}.{}", (SKDUint32)(driver >> 48),
				(SKDUint32)(driver >> 32 & 0xffff), (SKDUint32)(driver >> 16 & 0xffff),
				(SKDUint32)(driver & 0xffff));
		}
		skd_stream_print(stream, SKD_STRING(", "));
	}
	dx_release(adapter);
	dx_release(factory);
	if (dxgi) {
		SDL_UnloadObject(dxgi);
	}
	const SKDUint32 level = (SKDUint32)levels.MaxSupportedFeatureLevel;
	const SKDUint32 shader = (SKDUint32)model.HighestShaderModel;
	const SKDUint32 tier = (SKDUint32)options.ResourceBindingTier;
	skd_fmt(stream, "feature level {}_{}, shader model {}.{}, resource binding tier {}",
		level >> 12, level >> 8 & 0xf, shader >> 4, shader & 0xf, tier);
}

static SKDBool dx_available(void) {
	SDL_SharedObject* const core = SDL_LoadObject(RHI_VKD3D "/libvkd3d-proton-d3d12core.so");
	if (core) {
		SDL_UnloadObject(core);
	}
	return core != SKD_NULLPTR;
}

const RHI DX_RHI = {
	SDL_WINDOW_VULKAN, 1u << RHI_LANGUAGE_DXIL, sizeof(DXDevice), SKD_ALIGNOF(DXDevice), dx_init,
	dx_fini, dx_create_program, dx_destroy_program, dx_create_buffer, dx_destroy_buffer,
	dx_create_texture, dx_destroy_texture, dx_upload_buffer, dx_download_buffer, dx_download_texture,
	dx_submit, dx_present, dx_describe, dx_available
};
