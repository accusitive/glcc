#ifndef BTO_TEST_RHI_H
#define BTO_TEST_RHI_H

#include <skd_host.h>
#include <skd_gen.h>

typedef struct RHI           RHI;
typedef struct RHIDevice     RHIDevice;
typedef struct RHIBinding    RHIBinding;
typedef struct RHIAttachment RHIAttachment;
typedef struct RHIPass       RHIPass;
typedef struct RHIShader     RHIShader;
typedef struct RHICommand    RHICommand;
typedef struct SDL_Window    SDL_Window;

typedef SKDUint32 RHIBuffer;
typedef SKDUint32 RHIProgram;
typedef SKDUint32 RHITexture;

#define RHI_BINDINGS    16
#define RHI_ATTACHMENTS 8

enum RHIApi { RHI_API_GL, RHI_API_VK, RHI_API_DX, RHI_API_COUNT };
typedef enum RHIApi RHIApi;

enum RHILanguage { RHI_LANGUAGE_GLSL, RHI_LANGUAGE_SPIRV, RHI_LANGUAGE_DXIL, RHI_LANGUAGE_COUNT };
typedef enum RHILanguage RHILanguage;

enum RHIStage { RHI_STAGE_VERTEX, RHI_STAGE_FRAGMENT, RHI_STAGE_COMPUTE };
typedef enum RHIStage RHIStage;

enum RHIKind {
	RHI_KIND_CONSTANT, RHI_KIND_STORAGE, RHI_KIND_IMAGE, RHI_KIND_TEXTURE, RHI_KIND_SAMPLED
};
typedef enum RHIKind RHIKind;

enum RHIFormat {
	RHI_FORMAT_RGBA8, RHI_FORMAT_R8, RHI_FORMAT_RGBA32F, RHI_FORMAT_D32F, RHI_FORMAT_R32UI
};
typedef enum RHIFormat RHIFormat;

enum RHIFilter { RHI_FILTER_NEAREST, RHI_FILTER_LINEAR, RHI_FILTER_COMPARE, RHI_FILTER_COUNT };
typedef enum RHIFilter RHIFilter;

enum RHIViewType {
	RHI_VIEW_TYPE_2D, RHI_VIEW_TYPE_2D_ARRAY, RHI_VIEW_TYPE_CUBE, RHI_VIEW_TYPE_CUBE_ARRAY
};
typedef enum RHIViewType RHIViewType;

enum RHILoadOp { RHI_LOAD_OP_CLEAR, RHI_LOAD_OP_LOAD };
typedef enum RHILoadOp RHILoadOp;

enum RHIOp {
	RHI_OP_RENDER_PASS, RHI_OP_COMPUTE_PASS, RHI_OP_END_PASS, RHI_OP_BIND_PROGRAM, RHI_OP_BIND_BUFFER,
	RHI_OP_BIND_IMAGE, RHI_OP_BIND_TEXTURE, RHI_OP_DRAW, RHI_OP_DISPATCH
};
typedef enum RHIOp RHIOp;

struct RHIBinding {
	SKDUint32 number;
	SKDUint32 slot;
	RHIKind   kind;
	RHIFilter filter;
};

struct RHIShader {
	RHIStage    stage;
	RHILanguage language;
	SKDString   code;
	SKDString   entry;
	SKDUint32   n_clip_distances;
};

struct RHIAttachment {
	RHITexture texture;
	RHILoadOp  load_op;
	SKDFloat32 clear[4];
};

struct RHIPass {
	const RHIAttachment* colors;
	SKDLength            n_colors;
};

struct RHICommand {
	RHIOp          op;
	SKDUint32      a;
	SKDUint32      b;
	SKDUint32      c;
	const RHIPass* pass;
};

struct RHIDevice {
	SDL_Window*         window;
	SKDContext*         ctx;
	const SKDAllocator* allocator;
	SKDLength           errors;
	SKDUint32           languages;
	RHITexture          backbuffer;
};

struct RHI {
	SKDUint64     window_flags;
	SKDUint32     languages;
	SKDLength     size;
	SKDLength     alignment;
	SKDBool       (*init)(RHIDevice* device, SKDUint32 width, SKDUint32 height,
	                      SKDGenOptions* options);
	void          (*fini)(RHIDevice* device);
	RHIProgram    (*create_program)(RHIDevice* device, const RHIShader* shaders, SKDLength count,
	                                const RHIBinding* bindings, SKDLength n_bindings);
	void          (*destroy_program)(RHIDevice* device, RHIProgram program);
	RHIBuffer     (*create_buffer)(RHIDevice* device, RHIKind kind, const void* data, SKDLength size);
	void          (*destroy_buffer)(RHIDevice* device, RHIBuffer buffer);
	RHITexture    (*create_texture)(RHIDevice* device, RHIFormat format, RHIViewType view_type,
	                                SKDUint32 width, SKDUint32 height, SKDUint32 layers,
	                                SKDUint32 levels, const void* texels);
	void          (*destroy_texture)(RHIDevice* device, RHITexture texture);
	SKDBool       (*upload_buffer)(RHIDevice* device, RHIBuffer buffer, const void* data,
	                               SKDLength size);
	SKDBool       (*download_buffer)(RHIDevice* device, RHIBuffer buffer, void* data, SKDLength size);
	SKDBool       (*download_texture)(RHIDevice* device, RHITexture texture, SKDUint8* rgba);
	SKDBool       (*submit)(RHIDevice* device, const RHICommand* commands, SKDLength count);
	SKDBool       (*present)(RHIDevice* device);
	void          (*describe)(RHIDevice* device, SKDStream* stream);
	SKDBool       (*available)(void);
	SKDGenOptions options;
};

extern const RHI GL_RHI;
extern const RHI VK_RHI;
extern const RHI DX_RHI;

RHIApi rhi_find(SKDString name);
SKDBool rhi_available(RHIApi api);
void rhi_select(RHI* rhi, RHIApi api);
SKDString rhi_name(RHIApi api);
RHIDevice* rhi_device_new(RHI* rhi, SDL_Window* window, SKDUint32 width, SKDUint32 height,
                          const SKDAllocator* allocator, SKDContext* ctx);
void rhi_device_delete(const RHI* rhi, RHIDevice* device);
SKDBool rhi_supports(const RHIDevice* device, RHILanguage language);
SKDUint32 rhi_texel_size(RHIFormat format);
SKDUint32 rhi_extent(SKDUint32 size, SKDUint32 level);
SKDLength rhi_level_size(RHIFormat format, SKDUint32 width, SKDUint32 height, SKDUint32 level);
SKDUint32 rhi_array_layers(RHIViewType view_type, SKDUint32 layers);

#define rhi_fail(device, ...) \
	((device)->rhi.errors++, skd_report((device)->rhi.ctx, \
		skd_diagnostic_bare(SKD_STATUS_INVALID), __VA_ARGS__), false)

#endif
