#include "rhi.h"

#include <SDL3/SDL.h>
#include <SDL3/SDL_opengl.h>

typedef const GLubyte* APIENTRY GLGetString(GLenum name);
typedef void APIENTRY GLGetIntegerv(GLenum name, GLint* data);
typedef void APIENTRY GLEnable(GLenum cap);
typedef void APIENTRY GLViewport(GLint, GLint, GLsizei, GLsizei);
typedef void APIENTRY GLFinish(void);
typedef void APIENTRY GLDeleteTextures(GLsizei count, const GLuint* textures);
typedef void APIENTRY GLPixelStorei(GLenum name, GLint value);

#define GL_FUNCTIONS(X) \
	X(GLGetString*, GetString) \
	X(PFNGLGETSTRINGIPROC, GetStringi) \
	X(GLGetIntegerv*, GetIntegerv) \
	X(GLEnable*, Enable) \
	X(GLEnable*, Disable) \
	X(GLViewport*, Viewport) \
	X(GLFinish*, Finish) \
	X(PFNGLDEBUGMESSAGECALLBACKPROC, DebugMessageCallback) \
	X(PFNGLCLIPCONTROLPROC, ClipControl) \
	X(PFNGLCREATESHADERPROC, CreateShader) \
	X(PFNGLSHADERSOURCEPROC, ShaderSource) \
	X(PFNGLSHADERBINARYPROC, ShaderBinary) \
	X(PFNGLSPECIALIZESHADERPROC, SpecializeShader) \
	X(PFNGLCOMPILESHADERPROC, CompileShader) \
	X(PFNGLGETSHADERIVPROC, GetShaderiv) \
	X(PFNGLGETSHADERINFOLOGPROC, GetShaderInfoLog) \
	X(PFNGLDELETESHADERPROC, DeleteShader) \
	X(PFNGLCREATEPROGRAMPROC, CreateProgram) \
	X(PFNGLATTACHSHADERPROC, AttachShader) \
	X(PFNGLDETACHSHADERPROC, DetachShader) \
	X(PFNGLLINKPROGRAMPROC, LinkProgram) \
	X(PFNGLGETPROGRAMIVPROC, GetProgramiv) \
	X(PFNGLGETPROGRAMINFOLOGPROC, GetProgramInfoLog) \
	X(PFNGLDELETEPROGRAMPROC, DeleteProgram) \
	X(PFNGLUSEPROGRAMPROC, UseProgram) \
	X(PFNGLCREATEBUFFERSPROC, CreateBuffers) \
	X(PFNGLNAMEDBUFFERSTORAGEPROC, NamedBufferStorage) \
	X(PFNGLNAMEDBUFFERSUBDATAPROC, NamedBufferSubData) \
	X(PFNGLGETNAMEDBUFFERSUBDATAPROC, GetNamedBufferSubData) \
	X(PFNGLDELETEBUFFERSPROC, DeleteBuffers) \
	X(PFNGLBINDBUFFERBASEPROC, BindBufferBase) \
	X(PFNGLCREATETEXTURESPROC, CreateTextures) \
	X(PFNGLTEXTURESTORAGE2DPROC, TextureStorage2D) \
	X(PFNGLTEXTURESUBIMAGE2DPROC, TextureSubImage2D) \
	X(PFNGLTEXTURESTORAGE3DPROC, TextureStorage3D) \
	X(PFNGLTEXTURESUBIMAGE3DPROC, TextureSubImage3D) \
	X(PFNGLBINDTEXTUREUNITPROC, BindTextureUnit) \
	X(PFNGLCREATESAMPLERSPROC, CreateSamplers) \
	X(PFNGLSAMPLERPARAMETERIPROC, SamplerParameteri) \
	X(PFNGLBINDSAMPLERPROC, BindSampler) \
	X(PFNGLDELETESAMPLERSPROC, DeleteSamplers) \
	X(GLPixelStorei*, PixelStorei) \
	X(PFNGLBINDIMAGETEXTUREPROC, BindImageTexture) \
	X(PFNGLGETTEXTUREIMAGEPROC, GetTextureImage) \
	X(GLDeleteTextures*, DeleteTextures) \
	X(PFNGLCREATEFRAMEBUFFERSPROC, CreateFramebuffers) \
	X(PFNGLNAMEDFRAMEBUFFERTEXTUREPROC, NamedFramebufferTexture) \
	X(PFNGLNAMEDFRAMEBUFFERDRAWBUFFERSPROC, NamedFramebufferDrawBuffers) \
	X(PFNGLCLEARNAMEDFRAMEBUFFERFVPROC, ClearNamedFramebufferfv) \
	X(PFNGLBINDFRAMEBUFFERPROC, BindFramebuffer) \
	X(PFNGLBLITNAMEDFRAMEBUFFERPROC, BlitNamedFramebuffer) \
	X(PFNGLDELETEFRAMEBUFFERSPROC, DeleteFramebuffers) \
	X(PFNGLCREATEVERTEXARRAYSPROC, CreateVertexArrays) \
	X(PFNGLBINDVERTEXARRAYPROC, BindVertexArray) \
	X(PFNGLDELETEVERTEXARRAYSPROC, DeleteVertexArrays) \
	X(PFNGLDISPATCHCOMPUTEPROC, DispatchCompute) \
	X(PFNGLMEMORYBARRIERPROC, MemoryBarrier) \
	X(PFNGLDRAWARRAYSINSTANCEDBASEINSTANCEPROC, DrawArraysInstancedBaseInstance)

#define GL_FUNCTION_DECLARE(type, name) type name;
#define GL_FUNCTION_LOAD(type, name) \
	if (!(gl->name = (type)SDL_GL_GetProcAddress("gl" #name))) { \
		return rhi_fail(gl, "OpenGL has no gl{}", SKD_STRING(#name)); \
	}

typedef struct GLDevice  GLDevice;
typedef struct GLBuffer  GLBuffer;
typedef struct GLTexture GLTexture;
typedef struct GLProgram GLProgram;

struct GLBuffer {
	GLuint name;
	GLenum target;
};

struct GLTexture {
	GLuint    name;
	SKDUint32 width;
	SKDUint32 height;
	GLenum    format;
};

struct GLProgram {
	GLuint     name;
	SKDUint32  n_bindings;
	SKDUint32  n_clip_distances;
	RHIBinding bindings[RHI_BINDINGS];
};

struct GLDevice {
	RHIDevice         rhi;

	GL_FUNCTIONS(GL_FUNCTION_DECLARE)

	SDL_GLContext     gl;
	SKDBool           loaded;
	GLuint            vertex_array;
	GLuint            draw_framebuffer;
	GLuint            read_framebuffer;
	GLuint            samplers[RHI_FILTER_COUNT];
	SKDVec(GLProgram) programs;
	SKDVec(GLBuffer)  buffers;
	SKDVec(GLTexture) textures;
};

static const GLenum GL_STAGES[] = { GL_VERTEX_SHADER, GL_FRAGMENT_SHADER, GL_COMPUTE_SHADER };

static void APIENTRY gl_report(GLenum source, GLenum type, GLuint id, GLenum severity,
                               GLsizei length, const GLchar* message, const void* udata)
{
	GLDevice* const gl = (GLDevice*)udata;
	const SKDString text = length < 0
		? host_string(message)
		: skd_string_make((SKDUint8*)message, (SKDLength)length);
	(void)source;
	(void)id;
	if (type == GL_DEBUG_TYPE_ERROR || severity == GL_DEBUG_SEVERITY_HIGH) {
		(void)rhi_fail(gl, "OpenGL: {}", text);
	}
}

static RHITexture gl_create_texture(RHIDevice* device, RHIFormat format, RHIViewType view_type,
                                    SKDUint32 width, SKDUint32 height, SKDUint32 layers,
                                    SKDUint32 levels, const void* texels)
{
	static const GLenum INTERNAL_FORMATS[] = {
		GL_RGBA8, GL_R8, GL_RGBA32F, GL_DEPTH_COMPONENT32F, GL_R32UI
	};
	static const GLenum FORMATS[] = { GL_RGBA, GL_RED, GL_RGBA, GL_DEPTH_COMPONENT, GL_RED_INTEGER };
	static const GLenum TYPES[] = {
		GL_UNSIGNED_BYTE, GL_UNSIGNED_BYTE, GL_FLOAT, GL_FLOAT, GL_UNSIGNED_INT
	};
	static const GLenum TARGETS[] = {
		GL_TEXTURE_2D, GL_TEXTURE_2D_ARRAY, GL_TEXTURE_CUBE_MAP, GL_TEXTURE_CUBE_MAP_ARRAY
	};
	GLDevice* const gl = (GLDevice*)device;
	GLTexture texture = { 0, width, height, INTERNAL_FORMATS[format] };
	const SKDUint32 array_layers = rhi_array_layers(view_type, layers);
	const SKDBool flat = view_type == RHI_VIEW_TYPE_2D || view_type == RHI_VIEW_TYPE_CUBE;
	const SKDUint8* level = (const SKDUint8*)texels;
	gl->CreateTextures(TARGETS[view_type], 1, &texture.name);
	if (flat) {
		gl->TextureStorage2D(texture.name, (GLsizei)levels, INTERNAL_FORMATS[format], (GLsizei)width,
			(GLsizei)height);
	} else {
		gl->TextureStorage3D(texture.name, (GLsizei)levels, INTERNAL_FORMATS[format], (GLsizei)width,
			(GLsizei)height, (GLsizei)array_layers);
	}
	gl->PixelStorei(GL_UNPACK_ALIGNMENT, 1);
	for (SKDUint32 l = 0; level && l < levels; l++) {
		const GLsizei w = (GLsizei)rhi_extent(width, l);
		const GLsizei h = (GLsizei)rhi_extent(height, l);
		if (view_type == RHI_VIEW_TYPE_2D) {
			gl->TextureSubImage2D(texture.name, (GLint)l, 0, 0, w, h, FORMATS[format], TYPES[format],
				level);
		} else {
			gl->TextureSubImage3D(texture.name, (GLint)l, 0, 0, 0, w, h, (GLsizei)array_layers,
				FORMATS[format], TYPES[format], level);
		}
		level += rhi_level_size(format, width, height, l) * array_layers;
	}
	if (!skd_vec_push(device->ctx, gl->textures, texture)) {
		gl->DeleteTextures(1, &texture.name);
		return 0;
	}
	return (RHITexture)skd_vec_length(gl->textures);
}

static void gl_destroy_texture(RHIDevice* device, RHITexture texture) {
	GLDevice* const gl = (GLDevice*)device;
	gl->DeleteTextures(1, &gl->textures[texture - 1].name);
	gl->textures[texture - 1].name = 0;
}

static void gl_fini(RHIDevice* device) {
	GLDevice* const gl = (GLDevice*)device;
	for skd_vec_each(const GLProgram, program, gl->programs) {
		gl->DeleteProgram(program->name);
	}
	for skd_vec_each(const GLBuffer, buffer, gl->buffers) {
		gl->DeleteBuffers(1, &buffer->name);
	}
	for skd_vec_each(const GLTexture, texture, gl->textures) {
		gl->DeleteTextures(1, &texture->name);
	}
	if (gl->loaded) {
		gl->DeleteSamplers(RHI_FILTER_COUNT, gl->samplers);
		gl->DeleteFramebuffers(1, &gl->draw_framebuffer);
		gl->DeleteFramebuffers(1, &gl->read_framebuffer);
		gl->DeleteVertexArrays(1, &gl->vertex_array);
	}
	skd_vec_delete(gl->programs);
	skd_vec_delete(gl->buffers);
	skd_vec_delete(gl->textures);
	if (gl->gl) {
		SDL_GL_DestroyContext(gl->gl);
	}
}

static SKDBool gl_init(RHIDevice* device, SKDUint32 width, SKDUint32 height, SKDGenOptions* options)
{
	SKDContext* const ctx = device->ctx;
	GLDevice* const gl = (GLDevice*)device;
	GLint major = 0;
	GLint minor = 0;
	GLint count = 0;
	SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
	SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 4);
	SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 6);
	SDL_GL_SetAttribute(SDL_GL_CONTEXT_FLAGS, SDL_GL_CONTEXT_DEBUG_FLAG);
	if (!(gl->gl = SDL_GL_CreateContext(device->window))) {
		SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 5);
		gl->gl = SDL_GL_CreateContext(device->window);
	}
	if (!gl->gl) {
		return rhi_fail(gl, "SDL: {}", host_string(SDL_GetError()));
	}
	GL_FUNCTIONS(GL_FUNCTION_LOAD);
	gl->loaded = true;
	if (!skd_vec_new(ctx, gl->programs, device->allocator, 4)
	 || !skd_vec_new(ctx, gl->buffers, device->allocator, 4)
	 || !skd_vec_new(ctx, gl->textures, device->allocator, 4))
	{
		return rhi_fail(gl, "out of memory");
	}
	SDL_GL_SetSwapInterval(0);
	gl->Enable(GL_DEBUG_OUTPUT_SYNCHRONOUS);
	gl->DebugMessageCallback(gl_report, gl);
	gl->ClipControl(GL_UPPER_LEFT, GL_ZERO_TO_ONE);
	gl->GetIntegerv(GL_MAJOR_VERSION, &major);
	gl->GetIntegerv(GL_MINOR_VERSION, &minor);
	SKDBool spirv = major > 4 || (major == 4 && minor >= 6);
	if (!spirv) {
		gl->GetIntegerv(GL_NUM_EXTENSIONS, &count);
	}
	for (GLint n = count, i = 0; !spirv && i < n; i++) {
		const GLubyte* const extension = gl->GetStringi(GL_EXTENSIONS, (GLuint)i);
		spirv = skd_string_equal(host_string((const char*)extension), SKD_STRING("GL_ARB_gl_spirv"));
	}
	device->languages = 1u << RHI_LANGUAGE_GLSL | (spirv ? 1u << RHI_LANGUAGE_SPIRV : 0);
	gl->CreateFramebuffers(1, &gl->draw_framebuffer);
	gl->CreateFramebuffers(1, &gl->read_framebuffer);
	gl->CreateVertexArrays(1, &gl->vertex_array);
	gl->BindVertexArray(gl->vertex_array);
	gl->CreateSamplers(RHI_FILTER_COUNT, gl->samplers);
	for (SKDUint32 i = 0; i < RHI_FILTER_COUNT; i++) {
		const GLint filter = i == RHI_FILTER_LINEAR ? GL_LINEAR : GL_NEAREST;
		const GLint mips = i == RHI_FILTER_LINEAR ? GL_LINEAR_MIPMAP_LINEAR : GL_NEAREST_MIPMAP_NEAREST;
		const GLint mode = i == RHI_FILTER_COMPARE ? GL_COMPARE_REF_TO_TEXTURE : GL_NONE;
		gl->SamplerParameteri(gl->samplers[i], GL_TEXTURE_MIN_FILTER, mips);
		gl->SamplerParameteri(gl->samplers[i], GL_TEXTURE_MAG_FILTER, filter);
		gl->SamplerParameteri(gl->samplers[i], GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
		gl->SamplerParameteri(gl->samplers[i], GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
		gl->SamplerParameteri(gl->samplers[i], GL_TEXTURE_COMPARE_MODE, mode);
		gl->SamplerParameteri(gl->samplers[i], GL_TEXTURE_COMPARE_FUNC, GL_LEQUAL);
	}
	device->backbuffer = gl_create_texture(device, RHI_FORMAT_RGBA8, RHI_VIEW_TYPE_2D, width, height,
		1, 1, SKD_NULLPTR);
	const SKDString vendor = host_string((const char*)gl->GetString(GL_VENDOR));
	options->gl_quirk_unpack_unorm4x8 = skd_string_equal(vendor, SKD_STRING("NVIDIA Corporation"));
	return device->backbuffer != 0;
}

static SKDBool gl_check_status(GLDevice* gl, GLuint object, SKDBool shader) {
	GLint done = GL_FALSE;
	char log[4096];
	const GLenum query = shader ? GL_COMPILE_STATUS : GL_LINK_STATUS;
	(shader ? gl->GetShaderiv : gl->GetProgramiv)(object, query, &done);
	if (done == GL_TRUE) {
		return true;
	}
	(shader ? gl->GetShaderInfoLog : gl->GetProgramInfoLog)(object, sizeof log, SKD_NULLPTR, log);
	return rhi_fail(gl, "OpenGL: {}", host_string(log));
}

static RHIProgram gl_create_program(RHIDevice* device, const RHIShader* shaders, SKDLength count,
                                    const RHIBinding* bindings, SKDLength n_bindings)
{
	GLDevice* const gl = (GLDevice*)device;
	GLProgram program;
	GLuint made[3];
	SKDLength attached = 0;
	program.name = gl->CreateProgram();
	program.n_bindings = (SKDUint32)n_bindings;
	program.n_clip_distances = 0;
	skd_memory_copy(program.bindings, bindings, sizeof *bindings * n_bindings);
	for (; attached < count; attached++) {
		const RHIShader* const shader = &shaders[attached];
		program.n_clip_distances = SKD_MAX(program.n_clip_distances, shader->n_clip_distances);
		const GLuint name = gl->CreateShader(GL_STAGES[shader->stage]);
		const GLchar* const source = (const GLchar*)skd_slice_data(shader->code);
		const GLint length = (GLint)skd_string_length(shader->code);
		char entry[256];
		if (shader->language == RHI_LANGUAGE_SPIRV) {
			const SKDLength size = SKD_MIN(skd_string_length(shader->entry), sizeof entry - 1);
			skd_memory_copy(entry, skd_slice_data(shader->entry), size);
			entry[size] = '\0';
			gl->ShaderBinary(1, &name, GL_SHADER_BINARY_FORMAT_SPIR_V, source, length);
			gl->SpecializeShader(name, entry, 0, SKD_NULLPTR, SKD_NULLPTR);
		} else {
			gl->ShaderSource(name, 1, &source, &length);
			gl->CompileShader(name);
		}
		if (!gl_check_status(gl, name, true)) {
			gl->DeleteShader(name);
			break;
		}
		made[attached] = name;
		gl->AttachShader(program.name, name);
	}
	if (attached == count) {
		gl->LinkProgram(program.name);
	}
	for (SKDLength i = 0; i < attached; i++) {
		gl->DetachShader(program.name, made[i]);
		gl->DeleteShader(made[i]);
	}
	if (attached != count || !gl_check_status(gl, program.name, false)
	 || !skd_vec_push(device->ctx, gl->programs, program))
	{
		gl->DeleteProgram(program.name);
		return 0;
	}
	return (RHIProgram)skd_vec_length(gl->programs);
}

static void gl_destroy_program(RHIDevice* device, RHIProgram program) {
	GLDevice* const gl = (GLDevice*)device;
	gl->DeleteProgram(gl->programs[program - 1].name);
	gl->programs[program - 1].name = 0;
}

static RHIBuffer gl_create_buffer(RHIDevice* device, RHIKind kind, const void* data, SKDLength size)
{
	GLDevice* const gl = (GLDevice*)device;
	GLBuffer buffer = {
		0, (GLenum)(kind == RHI_KIND_CONSTANT ? GL_UNIFORM_BUFFER : GL_SHADER_STORAGE_BUFFER)
	};
	gl->CreateBuffers(1, &buffer.name);
	gl->NamedBufferStorage(buffer.name, (GLsizeiptr)size, data, GL_DYNAMIC_STORAGE_BIT);
	if (!skd_vec_push(device->ctx, gl->buffers, buffer)) {
		gl->DeleteBuffers(1, &buffer.name);
		return 0;
	}
	return (RHIBuffer)skd_vec_length(gl->buffers);
}

static void gl_destroy_buffer(RHIDevice* device, RHIBuffer buffer) {
	GLDevice* const gl = (GLDevice*)device;
	gl->DeleteBuffers(1, &gl->buffers[buffer - 1].name);
	gl->buffers[buffer - 1].name = 0;
}

static SKDBool gl_upload_buffer(RHIDevice* device, RHIBuffer buffer, const void* data,
                                SKDLength size)
{
	GLDevice* const gl = (GLDevice*)device;
	gl->NamedBufferSubData(gl->buffers[buffer - 1].name, 0, (GLsizeiptr)size, data);
	return true;
}

static SKDBool gl_download_buffer(RHIDevice* device, RHIBuffer buffer, void* data, SKDLength size) {
	GLDevice* const gl = (GLDevice*)device;
	gl->MemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
	gl->GetNamedBufferSubData(gl->buffers[buffer - 1].name, 0, (GLsizeiptr)size, data);
	return true;
}

static SKDBool gl_download_texture(RHIDevice* device, RHITexture texture, SKDUint8* rgba) {
	GLDevice* const gl = (GLDevice*)device;
	const GLTexture* const made = &gl->textures[texture - 1];
	const GLsizei size = (GLsizei)(made->width * made->height * 4);
	gl->MemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
	gl->GetTextureImage(made->name, 0, GL_RGBA, GL_UNSIGNED_BYTE, size, rgba);
	return true;
}

static void gl_begin_render_pass(GLDevice* gl, const RHIPass* pass) {
	GLenum buffers[RHI_ATTACHMENTS];
	for (SKDLength i = 0; i < RHI_ATTACHMENTS; i++) {
		const GLuint texture = i < pass->n_colors ? gl->textures[pass->colors[i].texture - 1].name : 0;
		buffers[i] = GL_COLOR_ATTACHMENT0 + (GLenum)i;
		gl->NamedFramebufferTexture(gl->draw_framebuffer, buffers[i], texture, 0);
	}
	const GLTexture* const first = &gl->textures[pass->colors[0].texture - 1];
	gl->NamedFramebufferDrawBuffers(gl->draw_framebuffer, (GLsizei)pass->n_colors, buffers);
	gl->BindFramebuffer(GL_DRAW_FRAMEBUFFER, gl->draw_framebuffer);
	gl->Viewport(0, 0, (GLsizei)first->width, (GLsizei)first->height);
	for (SKDLength i = 0; i < pass->n_colors; i++) {
		if (pass->colors[i].load_op == RHI_LOAD_OP_CLEAR) {
			gl->ClearNamedFramebufferfv(gl->draw_framebuffer, GL_COLOR, (GLint)i, pass->colors[i].clear);
		}
	}
}

static void gl_use_program(GLDevice* gl, const GLProgram* program) {
	gl->UseProgram(program->name);
	for (SKDUint32 i = 0; i < SKD_IR_DISTANCE_LIMIT; i++) {
		(i < program->n_clip_distances ? gl->Enable : gl->Disable)(GL_CLIP_DISTANCE0 + i);
	}
	for (SKDUint32 n = program->n_bindings, i = 0; i < n; i++) {
		const RHIBinding binding = program->bindings[i];
		if (binding.kind == RHI_KIND_SAMPLED) {
			gl->BindSampler(binding.number, gl->samplers[binding.filter]);
		}
	}
}

static SKDBool gl_submit(RHIDevice* device, const RHICommand* commands, SKDLength count) {
	GLDevice* const gl = (GLDevice*)device;
	const SKDLength errors = device->errors;
	for (SKDLength i = 0; i < count; i++) {
		const RHICommand* const command = &commands[i];
		switch (command->op) {
		case RHI_OP_RENDER_PASS: gl_begin_render_pass(gl, command->pass); break;
		case RHI_OP_END_PASS: gl->MemoryBarrier(GL_ALL_BARRIER_BITS); break;
		case RHI_OP_BIND_PROGRAM: gl_use_program(gl, &gl->programs[command->a - 1]); break;
		case RHI_OP_BIND_BUFFER:
			gl->BindBufferBase(gl->buffers[command->a - 1].target, command->b,
				gl->buffers[command->a - 1].name);
			break;
		case RHI_OP_BIND_IMAGE:
			gl->BindImageTexture(command->b, gl->textures[command->a - 1].name, 0, GL_FALSE, 0,
				GL_READ_WRITE, gl->textures[command->a - 1].format);
			break;
		case RHI_OP_BIND_TEXTURE:
			gl->BindTextureUnit(command->b, gl->textures[command->a - 1].name);
			break;
		case RHI_OP_DRAW:
			gl->DrawArraysInstancedBaseInstance(GL_TRIANGLES, (GLint)command->b, (GLsizei)command->a, 1,
				command->c);
			break;
		case RHI_OP_DISPATCH: gl->DispatchCompute(command->a, command->b, command->c); break;
		default: break;
		}
	}
	gl->Finish();
	return device->errors == errors;
}

static SKDBool gl_present(RHIDevice* device) {
	GLDevice* const gl = (GLDevice*)device;
	const GLTexture* const made = &gl->textures[device->backbuffer - 1];
	const GLint width = (GLint)made->width;
	const GLint height = (GLint)made->height;
	gl->NamedFramebufferTexture(gl->read_framebuffer, GL_COLOR_ATTACHMENT0, made->name, 0);
	gl->BlitNamedFramebuffer(gl->read_framebuffer, 0, 0, 0, width, height, 0, height, width, 0,
		GL_COLOR_BUFFER_BIT, GL_NEAREST);
	return SDL_GL_SwapWindow(device->window);
}

static void gl_describe(RHIDevice* device, SKDStream* stream) {
	GLDevice* const gl = (GLDevice*)device;
	const SKDString version = host_string((const char*)gl->GetString(GL_VERSION));
	const SKDString renderer = host_string((const char*)gl->GetString(GL_RENDERER));
	const SKDString glsl = host_string((const char*)gl->GetString(GL_SHADING_LANGUAGE_VERSION));
	skd_fmt(stream, "OpenGL {}, {}, GLSL {}", version, renderer, glsl);
}

const RHI GL_RHI = {
	SDL_WINDOW_OPENGL, 1u << RHI_LANGUAGE_GLSL | 1u << RHI_LANGUAGE_SPIRV, sizeof(GLDevice),
	SKD_ALIGNOF(GLDevice), gl_init, gl_fini, gl_create_program, gl_destroy_program, gl_create_buffer,
	gl_destroy_buffer, gl_create_texture, gl_destroy_texture, gl_upload_buffer, gl_download_buffer,
	gl_download_texture, gl_submit, gl_present, gl_describe, SKD_NULLPTR,
	{ { SKD_NULLPTR, 0 }, SKD_STRING_INIT("opengl4.5") }
};
