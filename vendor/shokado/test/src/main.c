#include "cmd.h"
#include "rhi.h"
#include "overlay.h"

#include <skd_const.h>
#include <skd_math.h>
#include <skd_type.h>

#include <SDL3/SDL.h>

#define MAIN_SIZE         256
#define MAIN_WIDTH        1920
#define MAIN_HEIGHT       1080
#define MAIN_TEXTURE_SIZE 8
#define MAIN_LEVELS       4
#define MAIN_LAYERS       4
#define MAIN_DEPTH_SCALE  16384
#define MAIN_TOLERANCE    2
#define MAIN_CONFIGS      ((SKDLength)RHI_API_COUNT * RHI_LANGUAGE_COUNT * 2)

typedef struct MainValues  MainValues;
typedef struct MainOptions MainOptions;
typedef struct MainShaders MainShaders;
typedef struct MainDevice  MainDevice;
typedef struct MainConfigs MainConfigs;
typedef struct MainView    MainView;
typedef struct MainSamples MainSamples;
typedef struct MainReach   MainReach;

enum MainMode { MAIN_COMPILE, MAIN_VERIFY, MAIN_EXECUTE, MAIN_GRAPHICS, MAIN_COMPUTE, MAIN_MODES };

enum MainUse { MAIN_RASTER, MAIN_IMAGE, MAIN_FLOATS };

struct MainValues {
	char**    text;
	SKDLength count;
};

struct MainOptions {
	SKDLength  mode;
	SKDUint32  apis;
	SKDUint32  languages;
	SKDString  std;
	SKDBool    window;
	SKDBool    maintenance9;
	SKDUint32  first;
	SKDLength  items;
	MainValues input;
	MainValues expect;
};

struct MainShaders {
	SKDIRModule*         module;
	const SKDIRFunction* entries[2];
	RHIStage             stages[2];
	SKDLength            count;
	RHIBinding           bindings[RHI_BINDINGS];
	RHIViewType          view_types[RHI_BINDINGS];
	SKDUint32            layers[RHI_BINDINGS];
	SKDLength            n_bindings;
	SKDUint32            first;
};

struct MainDevice {
	RHI         rhi;
	SDL_Window* window;
	RHIDevice*  device;
};

struct MainSamples {
	const SKDIRFunction* fn;
	SKDUint8*            samples;
};

struct MainReach {
	SKDIRModule* module;
	SKDContext*  ctx;
	SKDBitset    functions;
	SKDBitset    globals;
};

struct MainConfigs {
	RHIApi      apis[MAIN_CONFIGS];
	RHILanguage languages[MAIN_CONFIGS];
	SKDString   pipelines[MAIN_CONFIGS];
	SKDLength   count;
};

struct MainView {
	MainDevice         device;
	const MainShaders* shaders;
	RHIBuffer          buffer;
	RHIProgram         program;
	RHITexture         textures[RHI_BINDINGS];
	SKDLength          config;
	Overlay*           overlay;
	RHIBuffer          text;
	RHITexture         atlas;
	RHIProgram         overlay_program;
	SKDLength          cells;
	char               description[OVERLAY_CELLS];
	SKDLength          description_length;
	SKDFloat64         ms;
};

static const Cmd* const MAIN_CMDS[] = {
	&CMD_BITSET, &CMD_EVAL, &CMD_EXCEPT, &CMD_LITERALS, &CMD_VM, &CMD_OOM, &CMD_VERIFY
};

static const SKDString MAIN_MODE_NAMES[MAIN_MODES] = {
	SKD_STRING_INIT("--compile"), SKD_STRING_INIT("--verify"), SKD_STRING_INIT("--execute"),
	SKD_STRING_INIT("--graphics"), SKD_STRING_INIT("--compute")
};

static const SKDString MAIN_LANGUAGES[RHI_LANGUAGE_COUNT] = {
	SKD_STRING_INIT("glsl"), SKD_STRING_INIT("spirv"), SKD_STRING_INIT("dxil")
};

static const SKDString MAIN_PIPELINES[] = {
	SKD_STRING_INIT(" raster"), SKD_STRING_INIT(" compute"), SKD_STRING_INIT("")
};

static const SKDString MAIN_TAKES[] = {
	SKD_STRING_INIT("constant buffers as { resolution: f32x2, time: f32 } and float textures"),
	SKD_STRING_INIT("constant buffers as { resolution: f32x2, time: f32 }, 2D storage images, and "
		"float textures"),
	SKD_STRING_INIT("storage(0) and storage(1) as [array; _]f32, scratch storage from storage(2), "
		"2D storage images of u32, and float textures")
};

static int main_usage(void) {
	skd_stream_print(host_stdout(), SKD_STRING("usage: bento-test MODE [API...] ITEM... [OPTION...]\n"
		"  --compile FILE...\n"
		"  --verify FILE...\n"
		"  --execute NAME...\n"
		"  --graphics [API...] FILE...\n"
		"  --compute [API...] FILE\n"
		"  --expect VALUE...\n"
		"  --input VALUE...\n"
		"  --window\n"
		"  --std PATH\n"
		"  --first N\n"
		"  --vk-maintenance9\n"));
	return 2;
}

static SKDBool main_flag(const char* arg) {
	return arg[0] == '-' && arg[1] == '-';
}

static SKDLength main_language(const char* arg) {
	return skd_string_search(MAIN_LANGUAGES, RHI_LANGUAGE_COUNT, sizeof(SKDString), host_string(arg));
}

static SKDBool main_selects(const char* arg) {
	return rhi_find(host_string(arg)) != RHI_API_COUNT || main_language(arg) != RHI_LANGUAGE_COUNT;
}

static int main_skip(int argc, char** argv, int at) {
	const SKDString arg = host_string(argv[at]);
	const SKDLength mode = skd_string_search(MAIN_MODE_NAMES, MAIN_MODES, sizeof(SKDString), arg);
	if (mode == MAIN_GRAPHICS || mode == MAIN_COMPUTE) {
		for (at++; at < argc && main_selects(argv[at]); at++) {
		}
		return at;
	} else if (skd_string_equal(arg, SKD_STRING("--std"))
	        || skd_string_equal(arg, SKD_STRING("--first")))
	{
		return SKD_MIN(at + 2, argc);
	} else if (!skd_string_equal(arg, SKD_STRING("--input"))
	        && !skd_string_equal(arg, SKD_STRING("--expect")))
	{
		return at + 1;
	}
	for (at++; at < argc && !main_flag(argv[at]); at++) {
	}
	return at;
}

static void main_values(int argc, char** argv, int at, MainValues* values) {
	values->text = argv + at + 1;
	values->count = (SKDLength)(main_skip(argc, argv, at) - at - 1);
}

static SKDBool main_number(SKDString text, SKDFloat32* value) {
	const SKDBool negative = skd_string_at(text, 0) == '-';
	const SKDString digits = skd_string_drop(text, negative ? 1 : 0);
	SKDUint64 bits = 0;
	const SKDBool parsed = skd_const_parse(digits, 10, &SKD_TYPE_F32, &bits);
	const SKDFloat32 magnitude = skd_f32_from_bits((SKDUint32)bits);
	*value = negative ? -magnitude : magnitude;
	return parsed;
}

static SKDBool main_numbers(const MainValues* values) {
	SKDFloat32 value;
	for (SKDLength n = values->count, i = 0; i < n; i++) {
		if (!main_number(host_string(values->text[i]), &value)) {
			return false;
		}
	}
	return true;
}

static SKDBool main_parse(int argc, char** argv, MainOptions* options) {
	skd_memory_fill(options, 0, sizeof *options);
	options->mode = MAIN_MODES;
	options->std = SKD_STRING("../std/std.bento");
	for (int at = 1; at < argc; at = main_skip(argc, argv, at)) {
		const SKDString arg = host_string(argv[at]);
		const SKDLength mode = skd_string_search(MAIN_MODE_NAMES, MAIN_MODES, sizeof(SKDString), arg);
		if (!main_flag(argv[at])) {
			options->items++;
		} else if (mode != MAIN_MODES && options->mode == MAIN_MODES) {
			options->mode = mode;
			for (int selector = at + 1; selector < main_skip(argc, argv, at); selector++) {
				const SKDLength language = main_language(argv[selector]);
				if (language != RHI_LANGUAGE_COUNT) {
					options->languages |= 1u << language;
				} else {
					options->apis |= 1u << rhi_find(host_string(argv[selector]));
				}
			}
		} else if (skd_string_equal(arg, SKD_STRING("--window"))) {
			options->window = true;
		} else if (skd_string_equal(arg, SKD_STRING("--vk-maintenance9"))) {
			options->maintenance9 = true;
		} else if (skd_string_equal(arg, SKD_STRING("--std")) && at + 1 < argc) {
			options->std = host_string(argv[at + 1]);
		} else if (skd_string_equal(arg, SKD_STRING("--first")) && at + 1 < argc) {
			const SKDString text = host_string(argv[at + 1]);
			SKDUint64 first = 0;
			if (!skd_const_parse_integer(text, SKD_CONST_RADIX_ANY, &first) || first > 1024) {
				return false;
			}
			options->first = (SKDUint32)first;
		} else if (skd_string_equal(arg, SKD_STRING("--input"))) {
			main_values(argc, argv, at, &options->input);
		} else if (skd_string_equal(arg, SKD_STRING("--expect"))) {
			main_values(argc, argv, at, &options->expect);
		} else {
			return false;
		}
	}
	const SKDBool named = options->apis != 0;
	for (SKDLength api = 0; !named && api < RHI_API_COUNT; api++) {
		if (rhi_available((RHIApi)api)) {
			options->apis |= 1u << api;
		} else {
			skd_fmt(host_stdout(), "{}: not available\n", rhi_name((RHIApi)api));
		}
	}
	options->languages = options->languages != 0
		? options->languages
		: (1u << RHI_LANGUAGE_COUNT) - 1;
	return options->mode != MAIN_MODES && options->items != 0
	    && (options->mode != MAIN_COMPUTE || options->items == 1)
	    && main_numbers(&options->input) && main_numbers(&options->expect);
}

static void main_execute(Suite* suite, SKDString name) {
	for (SKDLength n = SKD_COUNTOF(MAIN_CMDS), i = 0; i < n; i++) {
		if (skd_string_equal(MAIN_CMDS[i]->name, name)) {
			suite_execute(suite, MAIN_CMDS[i]);
			return;
		}
	}
	suite_begin(suite);
	(void)suite_fail(suite, "there is no native test named {}", name);
	suite_end(suite, name, false);
}

static SKDBool main_is_f32(const SKDType* type, SKDUint32 lanes) {
	const SKDTypeKind kind = lanes == 1 ? SKD_TYPE_KIND_SCALAR : SKD_TYPE_KIND_VECTOR;
	return type->kind == kind && skd_type_lanes(type) == lanes
	    && skd_type_scalar_of(type).kind == SKD_SCALAR_KIND_FLOAT
	    && skd_type_scalar_of(type).bits == 32;
}

static SKDBool main_has_binding(const MainShaders* shaders, RHIBinding binding) {
	for (SKDLength n = shaders->n_bindings, i = 0; i < n; i++) {
		const RHIBinding have = shaders->bindings[i];
		if (have.number == binding.number && have.kind == binding.kind) {
			return true;
		}
	}
	return false;
}

static SKDBool main_mark_sample(void* udata, SKDIRInst* inst) {
	MainSamples* const visit = (MainSamples*)udata;
	skd_ir_mark_sample(visit->fn, inst, visit->samples);
	return true;
}

static void main_mark_samples(const MainReach* reach, SKDUint8* samples) {
	MainSamples visit = { SKD_NULLPTR, samples };
	for skd_slice_enumerate(i, reach->module->functions) {
		visit.fn = skd_slice_load(reach->module->functions, i);
		if (skd_bitset_test(&reach->functions, i)) {
			skd_ir_visit(visit.fn, skd_ir_body(visit.fn), main_mark_sample, &visit);
		}
	}
}

static void main_reach_execute(SKDStack* stack, void* udata) {
	(void)stack;
	MainReach* const reach = (MainReach*)udata;
	skd_ir_reach(reach->module, &reach->functions, &reach->globals, reach->ctx);
}

static SKDBool main_reach(Suite* suite, SKDIRModule* module, const SKDIRFunction* fn,
                          MainReach* reach)
{
	const SKDAllocator* const allocator = &suite->arena.allocator;
	const SKDIRFunctions functions = module->functions;
	reach->module = module;
	reach->ctx = &suite->host.context;
	if (!skd_bitset_init(SKD_NULLPTR, &reach->functions, allocator, skd_slice_length(functions))
	 || !skd_bitset_init(SKD_NULLPTR, &reach->globals, allocator, skd_slice_length(module->globals)))
	{
		return false;
	}
	for skd_slice_enumerate(i, functions) {
		if (skd_slice_load(functions, i) == fn) {
			skd_bitset_mark(&reach->functions, i);
		}
	}
	return skd_context_execute(reach->ctx, main_reach_execute, reach) == SKD_STATUS_OK;
}

static SKDBool main_reflect(Suite* suite, MainShaders* shaders, const SKDIRFunction* fn,
                            enum MainUse use)
{
	SKDIRModule* const module = shaders->module;
	const SKDIRBindCounts counts = skd_ir_bind_counts(module);
	const SKDLength globals = skd_slice_length(module->globals);
	SKDUint8* const samples =
		(SKDUint8*)skd_alloc(SKD_NULLPTR, &suite->arena.allocator, globals + 1, 1, true);
	MainReach reach;
	if (!samples || !main_reach(suite, module, fn, &reach)) {
		return false;
	}
	main_mark_samples(&reach, samples);
	for (SKDLength n = globals, i = 0; i < n; i++) {
		const SKDIRGlobal* const global = skd_slice_load(module->globals, i);
		const SKDIRBinding binding = global->binding;
		const SKDType* const type = skd_type_nonref(global->symbol.type);
		const SKDBool frame = use != MAIN_FLOATS && binding.kind == SKD_IR_BIND_CONSTANT
		                   && type->kind == SKD_TYPE_KIND_STRUCT && skd_type_length(type) == 2
		                   && main_is_f32(skd_type_member(type, 0), 2)
		                   && main_is_f32(skd_type_member(type, 1), 1);
		const SKDBool floats = use == MAIN_FLOATS && binding.kind == SKD_IR_BIND_STORAGE
		                    && (binding.number >= 2
		                     || (skd_type_is_unsized(type) && main_is_f32(skd_type_elem(type), 1)));
		const SKDTypeImage* const img = type->kind == SKD_TYPE_KIND_IMAGE
			? skd_type_as_image(type)
			: SKD_NULLPTR;
		const SKDBool storage = binding.kind == SKD_IR_BIND_IMAGE && skd_type_is_image(type)
		                     && img->dimensions == 2 && !skd_type_is_layered(img)
		                     && !skd_type_is_multisampled(img);
		const SKDBool unsigned_texels = storage && use == MAIN_FLOATS
		                             && skd_type_texel(type).kind == SKD_SCALAR_KIND_UINT;
		const SKDBool image = (storage && use == MAIN_IMAGE) || unsigned_texels;
		const SKDBool sampled = binding.kind == SKD_IR_BIND_TEXTURE && skd_type_is_sampled(type)
		                     && (img->dimensions == 2 || skd_type_is_cube(img))
		                     && main_is_f32(img->texel, 1);
		const SKDBool cube = sampled && skd_type_is_cube(img);
		const SKDBool layered = sampled && skd_type_is_layered(img);
		static const RHIViewType VIEW_TYPES[2][2] = {
			{ RHI_VIEW_TYPE_2D, RHI_VIEW_TYPE_2D_ARRAY }, { RHI_VIEW_TYPE_CUBE, RHI_VIEW_TYPE_CUBE_ARRAY }
		};
		const RHIViewType view_type = VIEW_TYPES[cube][layered];
		const SKDUint32 layers = !layered
			? 1
			: (skd_type_layers(type) != 0 ? skd_type_layers(type) : MAIN_LAYERS);
		RHIKind kind = RHI_KIND_STORAGE;
		if (frame) {
			kind = RHI_KIND_CONSTANT;
		} else if (image) {
			kind = RHI_KIND_IMAGE;
		} else if (sampled) {
			kind = RHI_KIND_SAMPLED;
		}
		const RHIBinding bound = {
			binding.number, (SKDUint32)skd_ir_bind_slot(counts, binding), kind,
			samples[i] & SKD_IR_SAMPLE_COMPARED ? RHI_FILTER_COMPARE : RHI_FILTER_NEAREST
		};
		if (!skd_bitset_test(&reach.globals, i) || global->storage != SKD_IR_STORAGE_BOUND) {
			continue;
		} else if (!frame && !floats && !image && !sampled) {
			const SKDString kind = skd_ir_bind_row((SKDIRBind)binding.kind)->name;
			return suite_fail(suite, "'{}' binds {}({}) as {}, and the suite binds only {}",
				fn->symbol.name, kind, binding.number, global->symbol.type, MAIN_TAKES[use]);
		} else if (main_has_binding(shaders, bound)) {
			continue;
		} else if (shaders->n_bindings == RHI_BINDINGS) {
			const SKDUint32 limit = (SKDUint32)RHI_BINDINGS;
			return suite_fail(suite, "'{}' has more than {} bindings", fn->symbol.name, limit);
		}
		shaders->view_types[shaders->n_bindings] = view_type;
		shaders->layers[shaders->n_bindings] = layers;
		shaders->bindings[shaders->n_bindings++] = bound;
	}
	return true;
}

static const SKDIRFunction* main_entry(const SKDIRModule* module, RHIStage stage) {
	static const SKDIRStage STAGES[3] = {
		SKD_IR_STAGE_VERTEX, SKD_IR_STAGE_FRAGMENT, SKD_IR_STAGE_COMPUTE
	};
	for skd_slice_each(SKDIRFunction* const, elem, module->functions) {
		if ((*elem)->stage == STAGES[stage]) {
			return *elem;
		}
	}
	return SKD_NULLPTR;
}

static SKDBool main_shaders(Suite* suite, SKDIRModule* module, enum MainUse use,
                            MainShaders* shaders)
{
	static const SKDString NAMES[3] = {
		SKD_STRING_INIT("vertex"), SKD_STRING_INIT("fragment"), SKD_STRING_INIT("compute")
	};
	shaders->module = module;
	shaders->count = use == MAIN_RASTER ? 2 : 1;
	shaders->n_bindings = 0;
	shaders->first = 0;
	for (SKDLength n = shaders->count, i = 0; i < n; i++) {
		const RHIStage stage = use == MAIN_RASTER ? (RHIStage)i : RHI_STAGE_COMPUTE;
		const SKDIRFunction* const entry = main_entry(module, stage);
		if (!entry) {
			return suite_fail(suite, "there is no {} entry point", NAMES[stage]);
		} else if (!main_reflect(suite, shaders, entry, use)) {
			return false;
		}
		shaders->entries[i] = entry;
		shaders->stages[i] = stage;
	}
	return true;
}

static RHIProgram main_program(Suite* suite, const MainDevice* device, const MainShaders* shaders,
                               RHILanguage language)
{
	RHIShader made[2];
	for (SKDLength n = shaders->count, i = 0; i < n; i++) {
		const SKDIRFunction* const entry = shaders->entries[i];
		const SKDType* const out = skd_type_result(entry->symbol.type);
		made[i].stage = shaders->stages[i];
		made[i].language = language;
		made[i].entry = entry->symbol.name;
		made[i].n_clip_distances = 0;
		for skd_slice_enumerate(k, entry->outputs) {
			const SKDIRBinding binding = skd_slice_load(entry->outputs, k);
			const SKDBool clip = binding.kind == SKD_IR_BIND_BUILTIN
			                  && binding.number == SKD_IR_BUILTIN_CLIPDISTANCE;
			const SKDType* const field = skd_type_member(out, k);
			made[i].n_clip_distances += clip ? (SKDUint32)skd_type_length(field) : 0;
		}
		if (suite_generate(suite, shaders->module, MAIN_LANGUAGES[language], made[i].entry,
		                   &device->rhi.options, &made[i].code) != SKD_STATUS_OK)
		{
			return 0;
		}
	}
	return device->rhi.create_program(device->device, made, shaders->count, shaders->bindings,
		shaders->n_bindings);
}

static SKDBool main_open(Suite* suite, const MainOptions* options, MainDevice* device, RHIApi api,
                         SKDUint32 width, SKDUint32 height, SDL_Window* beside)
{
	int x = (int)SDL_WINDOWPOS_CENTERED;
	int y = (int)SDL_WINDOWPOS_CENTERED;
	device->device = SKD_NULLPTR;
	device->window = SKD_NULLPTR;
	if (!rhi_available(api)) {
		return suite_fail(suite, "{} is not available", rhi_name(api));
	}
	const SDL_PropertiesID properties = SDL_CreateProperties();
	rhi_select(&device->rhi, api);
	if (beside) {
		SDL_GetWindowPosition(beside, &x, &y);
	}
	SDL_SetStringProperty(properties, SDL_PROP_WINDOW_CREATE_TITLE_STRING, "bento-test");
	SDL_SetNumberProperty(properties, SDL_PROP_WINDOW_CREATE_X_NUMBER, x);
	SDL_SetNumberProperty(properties, SDL_PROP_WINDOW_CREATE_Y_NUMBER, y);
	SDL_SetNumberProperty(properties, SDL_PROP_WINDOW_CREATE_WIDTH_NUMBER, width);
	SDL_SetNumberProperty(properties, SDL_PROP_WINDOW_CREATE_HEIGHT_NUMBER, height);
	SDL_SetNumberProperty(properties, SDL_PROP_WINDOW_CREATE_FLAGS_NUMBER,
		(Sint64)(device->rhi.window_flags | SDL_WINDOW_HIDDEN | SDL_WINDOW_BORDERLESS));
	device->window = SDL_CreateWindowWithProperties(properties);
	SDL_DestroyProperties(properties);
	if (!device->window) {
		return suite_fail(suite, "SDL: {}", host_string(SDL_GetError()));
	}
	device->rhi.options.vk_maintenance9 = api == RHI_API_VK && options->maintenance9;
	device->device = rhi_device_new(&device->rhi, device->window, width, height, &suite->host.heap,
		&suite->host.context);
	if (device->device) {
		device->device->languages &= options->languages;
		skd_fmt(suite->out, "{}: ", rhi_name(api));
		device->rhi.describe(device->device, suite->out);
		skd_stream_print_char(suite->out, '\n');
	}
	return device->device;
}

static SKDBool main_close(MainDevice* device) {
	const SKDBool clean = !device->device || device->device->errors == 0;
	if (device->device) {
		rhi_device_delete(&device->rhi, device->device);
	}
	if (device->window) {
		SDL_DestroyWindow(device->window);
	}
	return clean;
}

static RHICommand main_command(RHIOp op, SKDUint32 a, SKDUint32 b, SKDUint32 c, const RHIPass* pass)
{
	return skd_agg(RHICommand){ op, a, b, c, pass };
}

static RHITexture main_texture(Suite* suite, const MainDevice* device, RHIViewType view_type,
                               SKDUint32 layers, SKDBool depth)
{
	const RHIFormat format = depth ? RHI_FORMAT_D32F : RHI_FORMAT_RGBA32F;
	const SKDUint32 array_layers = rhi_array_layers(view_type, layers);
	const SKDLength lanes = depth ? 1 : 4;
	SKDLength size = 0;
	for (SKDUint32 l = 0; l < MAIN_LEVELS; l++) {
		size += rhi_level_size(format, MAIN_TEXTURE_SIZE, MAIN_TEXTURE_SIZE, l) * array_layers;
	}
	SKDFloat32* const texels = (SKDFloat32*)skd_arena_alloc(&suite->arena, size, 16);
	SKDFloat32* at = texels;
	for (SKDUint32 l = 0; texels && l < MAIN_LEVELS; l++) {
		const SKDUint32 extent = rhi_extent(MAIN_TEXTURE_SIZE, l);
		for (SKDUint32 f = 0; f < array_layers; f++) {
			for (SKDUint32 y = 0; y < extent; y++) {
				for (SKDUint32 x = 0; x < extent; x++) {
					const SKDFloat32 texel[4] = {
						(SKDFloat32)x, (SKDFloat32)y, (SKDFloat32)l, (SKDFloat32)(f + 1)
					};
					const SKDFloat32 height = (SKDFloat32)(512 * f + 64 * l + 8 * y + x) + 0.5f;
					const SKDFloat32 deep = height / (SKDFloat32)MAIN_DEPTH_SCALE;
					skd_memory_copy(at, depth ? &deep : texel, sizeof *at * lanes);
					at += lanes;
				}
			}
		}
	}
	return texels
		? device->rhi.create_texture(device->device, format, view_type, MAIN_TEXTURE_SIZE,
			MAIN_TEXTURE_SIZE, layers, MAIN_LEVELS, texels)
		: 0;
}

static SKDBool main_textures(Suite* suite, const MainDevice* device, const MainShaders* shaders,
                             RHITexture* textures)
{
	SKDBool made = true;
	for (SKDLength n = shaders->n_bindings, i = 0; i < n; i++) {
		const SKDBool depth = shaders->bindings[i].filter == RHI_FILTER_COMPARE;
		textures[i] = shaders->bindings[i].kind == RHI_KIND_SAMPLED
			? main_texture(suite, device, shaders->view_types[i], shaders->layers[i], depth)
			: 0;
		made = made && (shaders->bindings[i].kind != RHI_KIND_SAMPLED || textures[i] != 0);
	}
	return made;
}

static void main_destroy(const MainDevice* device, RHIProgram program, RHIBuffer buffer,
                         RHITexture texture)
{
	if (program) {
		device->rhi.destroy_program(device->device, program);
	}
	if (buffer) {
		device->rhi.destroy_buffer(device->device, buffer);
	}
	if (texture) {
		device->rhi.destroy_texture(device->device, texture);
	}
}

static void main_destroy_textures(const MainDevice* device, const MainShaders* shaders,
                                  RHITexture* textures)
{
	for (SKDLength n = shaders->n_bindings, i = 0; i < n; i++) {
		main_destroy(device, 0, 0, textures[i]);
		textures[i] = 0;
	}
}

static SKDLength main_record(RHICommand* commands, const MainShaders* shaders, RHIProgram program,
                             RHIBuffer frame, const RHITexture* textures, const RHIPass* pass,
                             SKDUint32 width, SKDUint32 height)
{
	const SKDBool compute = program && shaders->stages[0] == RHI_STAGE_COMPUTE;
	const SKDUint32* const size = shaders->entries[0]->workgroup;
	SKDLength count = 0;
	commands[count++] = compute
		? main_command(RHI_OP_COMPUTE_PASS, 0, 0, 0, SKD_NULLPTR)
		: main_command(RHI_OP_RENDER_PASS, 0, 0, 0, pass);
	for (SKDLength n = program ? shaders->n_bindings : 0, i = 0; i < n; i++) {
		const RHIBinding binding = shaders->bindings[i];
		if (binding.kind == RHI_KIND_IMAGE) {
			commands[count++] = main_command(RHI_OP_BIND_IMAGE, pass->colors[0].texture, binding.number,
				0, SKD_NULLPTR);
		} else if (binding.kind == RHI_KIND_SAMPLED) {
			commands[count++] = main_command(RHI_OP_BIND_TEXTURE, textures[i], binding.number, 0,
				SKD_NULLPTR);
		} else {
			commands[count++] = main_command(RHI_OP_BIND_BUFFER, frame, binding.number, 0, SKD_NULLPTR);
		}
	}
	if (program) {
		commands[count++] = main_command(RHI_OP_BIND_PROGRAM, program, 0, 0, SKD_NULLPTR);
		commands[count++] = compute
			? main_command(RHI_OP_DISPATCH, (width + size[0] - 1) / size[0],
				(height + size[1] - 1) / size[1], 1, SKD_NULLPTR)
			: main_command(RHI_OP_DRAW, 3, shaders->first, shaders->first, SKD_NULLPTR);
	}
	commands[count++] = main_command(RHI_OP_END_PASS, 0, 0, 0, SKD_NULLPTR);
	return count;
}

static SKDBool main_draw(Suite* suite, MainDevice* device, const MainShaders* shaders,
                         RHILanguage language, SKDUint8* rgba)
{
	const RHI* const rhi = &device->rhi;
	const SKDFloat32 frame[4] = { (SKDFloat32)MAIN_SIZE, (SKDFloat32)MAIN_SIZE, 0.0f, 0.0f };
	const RHIProgram program = main_program(suite, device, shaders, language);
	const RHIBuffer buffer = rhi->create_buffer(device->device, RHI_KIND_CONSTANT, frame,
		sizeof frame);
	const RHITexture texture = rhi->create_texture(device->device, RHI_FORMAT_RGBA8, RHI_VIEW_TYPE_2D,
		MAIN_SIZE, MAIN_SIZE, 1, 1, SKD_NULLPTR);
	const RHIAttachment attachment = { texture, RHI_LOAD_OP_CLEAR, { 0.0f, 0.0f, 0.0f, 0.0f } };
	const RHIPass pass = { &attachment, 1 };
	RHITexture textures[RHI_BINDINGS];
	RHICommand commands[RHI_BINDINGS + 4];
	const SKDBool sampled = main_textures(suite, device, shaders, textures);
	const SKDLength count = main_record(commands, shaders, program, buffer, textures, &pass,
		MAIN_SIZE, MAIN_SIZE);
	const SKDBool ok = program && buffer && texture && sampled
	                && rhi->submit(device->device, commands, count)
	                && rhi->download_texture(device->device, texture, rgba);
	main_destroy_textures(device, shaders, textures);
	main_destroy(device, program, buffer, texture);
	return ok;
}

static void main_add(MainConfigs* configs, RHIApi api, RHILanguage language, SKDString pipeline) {
	configs->apis[configs->count] = api;
	configs->languages[configs->count] = language;
	configs->pipelines[configs->count++] = pipeline;
}

static void main_end(Suite* suite, SKDString path, const MainConfigs* ran, SKDBool ok) {
	SKDUint8 text[512];
	SKDMemoryStream memory;
	SKDStream* const stream = skd_memory_stream_init(&memory, skd_string_make(text, sizeof text));
	skd_stream_print(stream, path);
	for (SKDLength n = ran->count, i = 0; i < n; i++) {
		skd_stream_print(stream, i == 0 ? SKD_STRING(" (") : SKD_STRING(", "));
		const SKDString api = rhi_name(ran->apis[i]);
		skd_fmt(stream, "{} {}{}", api, MAIN_LANGUAGES[ran->languages[i]], ran->pipelines[i]);
	}
	skd_stream_print(stream, ran->count != 0 ? SKD_STRING(")") : SKD_STRING(""));
	suite_end(suite, skd_string_make(text, (SKDLength)skd_stream_tell(stream)), ok);
}

static SKDBool main_compare(Suite* suite, SKDUint8* const* images, const MainConfigs* ran,
                            SKDLength at)
{
	SKDLength wrong = 0;
	SKDUint32 most = 0;
	for (SKDLength n = (SKDLength)MAIN_SIZE * MAIN_SIZE * 4, i = 0; i < n; i++) {
		const SKDSint32 delta = images[0][i] - images[at][i];
		const SKDUint32 apart = (SKDUint32)SKD_ABS(delta);
		most = SKD_MAX(most, apart);
		wrong += apart > MAIN_TOLERANCE;
	}
	return wrong == 0
	    || suite_fail(suite, "{} {}{} differs from {} {}{} in {} channels, by up to {}",
	                  rhi_name(ran->apis[at]), MAIN_LANGUAGES[ran->languages[at]], ran->pipelines[at],
	                  rhi_name(ran->apis[0]), MAIN_LANGUAGES[ran->languages[0]], ran->pipelines[0],
	                  wrong, most);
}

static SKDBool main_draw_all(Suite* suite, const MainOptions* options,
                             const MainShaders* const* shaders, MainConfigs* ran)
{
	const SKDLength size = (SKDLength)MAIN_SIZE * MAIN_SIZE * 4;
	SKDUint8* images[MAIN_CONFIGS];
	SKDBool ok = true;
	for (SKDLength api = 0; api < RHI_API_COUNT; api++) {
		MainDevice device;
		if (!(options->apis >> api & 1u)) {
			continue;
		}
		const SKDBool opened = main_open(suite, options, &device, (RHIApi)api, MAIN_SIZE, MAIN_SIZE,
			SKD_NULLPTR);
		for (SKDLength config = 0; opened && config < RHI_LANGUAGE_COUNT * 2; config++) {
			const RHILanguage language = (RHILanguage)(config / 2);
			const SKDBool supported = shaders[config % 2] && rhi_supports(device.device, language);
			SKDUint8* const rgba = supported
				? (SKDUint8*)skd_arena_alloc(&suite->arena, size, 16)
				: SKD_NULLPTR;
			if (rgba && main_draw(suite, &device, shaders[config % 2], language, rgba)) {
				images[ran->count] = rgba;
				main_add(ran, (RHIApi)api, language, MAIN_PIPELINES[config % 2]);
			} else if (supported) {
				ok = false;
			}
		}
		ok = main_close(&device) && opened && ok;
	}
	for (SKDLength i = 1; i < ran->count; i++) {
		ok = main_compare(suite, images, ran, i) && ok;
	}
	return ok && (ran->count != 0 || suite_fail(suite, "no API ran"));
}

static SKDBool main_title(MainView* view, const MainConfigs* configs) {
	char title[128 + OVERLAY_CELLS];
	SKDMemoryStream memory;
	OverlayText text;
	const SKDString string = skd_string_make((SKDUint8*)title, sizeof title - 1);
	SKDStream* const stream = skd_memory_stream_init(&memory, string);
	skd_stream_print(stream, SKD_STRING("bento-test: "));
	const SKDLength from = skd_stream_tell(stream);
	const SKDUint32 hundredths = (SKDUint32)(view->ms * 100.0 + 0.5);
	const SKDString api = rhi_name(configs->apis[view->config]);
	const SKDString pipeline = MAIN_PIPELINES[view->shaders->stages[0] == RHI_STAGE_COMPUTE];
	const SKDString state = view->program ? SKD_STRING("") : SKD_STRING(" not available");
	const SKDString language = MAIN_LANGUAGES[configs->languages[view->config]];
	skd_fmt(stream, "{} {}{}{}, {}.{} ms", api, language, pipeline, state, hundredths / 100,
		hundredths % 100);
	title[skd_stream_tell(stream)] = '\0';
	SDL_SetWindowTitle(view->device.window, title);
	const SKDString description = skd_string_make((SKDUint8*)view->description,
		view->description_length);
	skd_fmt(stream, "\n{}", description);
	const SKDString lines = skd_string_make((SKDUint8*)title + from, skd_stream_tell(stream) - from);
	view->cells = overlay_text(&text, MAIN_WIDTH, MAIN_HEIGHT, lines);
	return view->device.rhi.upload_buffer(view->device.device, view->text, &text, sizeof text);
}

static void main_view_pick(Suite* suite, MainView* view, const MainShaders* shaders,
                           const MainConfigs* configs, SKDLength config)
{
	MainDevice* const device = &view->device;
	const RHILanguage language = configs->languages[config];
	const SKDBool supported = rhi_supports(device->device, language);
	main_destroy(device, view->program, 0, 0);
	main_destroy(device, view->overlay_program, 0, 0);
	view->shaders = shaders;
	view->config = config;
	view->program = supported ? main_program(suite, device, shaders, language) : 0;
	view->overlay_program = supported
		? overlay_program(view->overlay, suite, &device->rhi, device->device, language,
			MAIN_LANGUAGES[language])
		: 0;
	const SKDString api = rhi_name(configs->apis[config]);
	const SKDString pipeline = MAIN_PIPELINES[shaders->stages[0] == RHI_STAGE_COMPUTE];
	SKDString state = SKD_STRING("");
	if (!supported) {
		state = SKD_STRING(": not available");
	} else if (!view->program) {
		state = SKD_STRING(": failed");
	} else if (!view->overlay_program || !view->atlas) {
		state = SKD_STRING(", overlay failed");
	}
	const SKDString name = MAIN_LANGUAGES[language];
	skd_fmt(suite->out, "{}, {} {}{}{}\n", config + 1, api, name, pipeline, state);
}

static SKDBool main_view_open(Suite* suite, const MainOptions* options, MainView* view,
                              const MainShaders* shaders, const MainConfigs* configs,
                              SKDLength config, SDL_Window* beside)
{
	const SKDFloat32 frame[4] = { (SKDFloat32)MAIN_WIDTH, (SKDFloat32)MAIN_HEIGHT, 0.0f, 0.0f };
	OverlayText text;
	SKDMemoryStream memory;
	Overlay* const overlay = view->overlay;
	skd_memory_fill(view, 0, sizeof *view);
	view->overlay = overlay;
	view->shaders = shaders;
	view->config = config;
	if (!main_open(suite, options, &view->device, configs->apis[config], MAIN_WIDTH, MAIN_HEIGHT,
	               beside))
	{
		return false;
	}
	const SKDString string = skd_string_make((SKDUint8*)view->description, sizeof view->description);
	SKDStream* const stream = skd_memory_stream_init(&memory, string);
	view->device.rhi.describe(view->device.device, stream);
	view->description_length = skd_stream_tell(stream);
	overlay_text(&text, MAIN_WIDTH, MAIN_HEIGHT, skd_string_make(SKD_NULLPTR, 0));
	view->buffer = view->device.rhi.create_buffer(view->device.device, RHI_KIND_CONSTANT, frame,
		sizeof frame);
	view->text = view->device.rhi.create_buffer(view->device.device, RHI_KIND_CONSTANT, &text,
		sizeof text);
	view->atlas = overlay_texture(view->overlay, &view->device.rhi, view->device.device);
	main_view_pick(suite, view, shaders, configs, config);
	return view->buffer && view->text && main_textures(suite, &view->device, shaders, view->textures)
	    && main_title(view, configs);
}

static SKDBool main_view_frame(MainView* view, SKDFloat32 seconds) {
	const RHI* const rhi = &view->device.rhi;
	const SKDFloat32 frame[4] = { (SKDFloat32)MAIN_WIDTH, (SKDFloat32)MAIN_HEIGHT, seconds, 0.0f };
	const RHIAttachment attachment = {
		view->device.device->backbuffer, RHI_LOAD_OP_CLEAR, { 0.0f, 0.0f, 0.0f, 0.0f }
	};
	const RHIAttachment kept = { attachment.texture, RHI_LOAD_OP_LOAD, { 0.0f, 0.0f, 0.0f, 0.0f } };
	const RHIPass pass = { &attachment, 1 };
	const RHIPass over = { &kept, 1 };
	RHICommand commands[RHI_BINDINGS + 10];
	SKDLength count = main_record(commands, view->shaders, view->program, view->buffer,
		view->textures, &pass, MAIN_WIDTH, MAIN_HEIGHT);
	if (view->overlay_program && view->atlas) {
		commands[count++] = main_command(RHI_OP_RENDER_PASS, 0, 0, 0, &over);
		commands[count++] = main_command(RHI_OP_BIND_BUFFER, view->text, 0, 0, SKD_NULLPTR);
		commands[count++] = main_command(RHI_OP_BIND_TEXTURE, view->atlas, 0, 0, SKD_NULLPTR);
		commands[count++] = main_command(RHI_OP_BIND_PROGRAM, view->overlay_program, 0, 0, SKD_NULLPTR);
		commands[count++] = main_command(RHI_OP_DRAW, (SKDUint32)view->cells * 6, 0, 0, SKD_NULLPTR);
		commands[count++] = main_command(RHI_OP_END_PASS, 0, 0, 0, SKD_NULLPTR);
	}
	return rhi->upload_buffer(view->device.device, view->buffer, frame, sizeof frame)
	    && rhi->submit(view->device.device, commands, count)
	    && rhi->present(view->device.device);
}

static SKDBool main_view_swap(MainView* from, MainView* to, SKDFloat32 seconds) {
	SDL_ShowWindow(to->device.window);
	SDL_RaiseWindow(from->device.window);
	SDL_SyncWindow(to->device.window);
	SDL_SyncWindow(from->device.window);
	const SKDBool drawn = main_view_frame(to, seconds);
	SDL_HideWindow(from->device.window);
	SDL_RaiseWindow(to->device.window);
	return drawn;
}

static SKDBool main_view_close(MainView* view) {
	if (view->device.device) {
		main_destroy(&view->device, view->program, view->buffer, 0);
		main_destroy(&view->device, view->overlay_program, view->text, 0);
		main_destroy_textures(&view->device, view->shaders, view->textures);
		main_destroy(&view->device, 0, 0, view->atlas);
	}
	return main_close(&view->device);
}

static SKDLength main_next_api(const MainConfigs* configs, SKDLength config) {
	SKDLength next = config;
	while (next < configs->count && configs->apis[next] == configs->apis[config]) {
		next++;
	}
	return next % configs->count;
}

static SKDLength main_next_language(const MainConfigs* configs, SKDLength config) {
	const SKDLength next = config + 1;
	SKDLength first = config;
	while (first > 0 && configs->apis[first - 1] == configs->apis[config]) {
		first--;
	}
	return next < configs->count && configs->apis[next] == configs->apis[config] ? next : first;
}

static SKDBool main_show(Suite* suite, const MainOptions* options,
                         const MainShaders* const* shaders)
{
	MainConfigs configs;
	MainView views[2];
	Overlay overlay;
	SKDLength at = 0;
	SKDBool compute = false;
	SKDBool running = true;
	configs.count = 0;
	for (SKDLength api = 0; api < RHI_API_COUNT; api++) {
		RHI rhi;
		if (!(options->apis >> api & 1u) || !rhi_available((RHIApi)api)) {
			continue;
		}
		rhi_select(&rhi, (RHIApi)api);
		for (SKDLength language = 0; language < RHI_LANGUAGE_COUNT; language++) {
			if ((options->apis >> api & 1u) && ((rhi.languages & options->languages) >> language & 1u)) {
				main_add(&configs, (RHIApi)api, (RHILanguage)language, MAIN_PIPELINES[2]);
			}
		}
	}
	for (SKDLength i = 0; i < configs.count; i++) {
		skd_fmt(suite->out, "{} {}, ", rhi_name(configs.apis[i]), MAIN_LANGUAGES[configs.languages[i]]);
	}
	const SKDString keys = shaders[1]
		? SKD_STRING("tab for the next API, space for the next language, raster or compute, "
			"escape to quit\n")
		: SKD_STRING("tab for the next API, space for the next language, escape to quit\n");
	skd_stream_print(suite->out, keys);
	overlay_init(&overlay, suite);
	views[0].overlay = &overlay;
	views[1].overlay = &overlay;
	const SKDUint64 start = SDL_GetTicksNS();
	SKDUint64 since = start;
	SKDUint32 frames = 0;
	SDL_SetHint(SDL_HINT_WINDOW_ACTIVATE_WHEN_SHOWN, "0");
	SKDBool ok = main_view_open(suite, options, &views[0], shaders[0], &configs, 0, SKD_NULLPTR)
	          && main_view_frame(&views[0], 0.0f);
	if (ok) {
		SDL_ShowWindow(views[0].device.window);
		SDL_RaiseWindow(views[0].device.window);
	}
	while (ok && running) {
		MainView* const view = &views[at];
		MainView* const next = &views[1 - at];
		SDL_Event event;
		SKDLength picked = view->config;
		SKDBool kind = compute;
		while (SDL_PollEvent(&event)) {
			const SDL_Keycode key = event.type == SDL_EVENT_KEY_DOWN ? event.key.key : SDLK_UNKNOWN;
			running = running && event.type != SDL_EVENT_QUIT && key != SDLK_ESCAPE;
			if (key == SDLK_TAB) {
				picked = main_next_api(&configs, picked);
				kind = false;
			} else if (key == SDLK_SPACE && shaders[1] && !kind) {
				kind = true;
			} else if (key == SDLK_SPACE) {
				picked = main_next_language(&configs, picked);
				kind = false;
			}
		}
		const SKDBool flip = kind != compute;
		compute = kind;
		const SKDUint64 now = SDL_GetTicksNS();
		const SKDFloat32 seconds = (SKDFloat32)((SKDFloat64)(now - start) / 1e9);
		if (!running) {
			break;
		} else if (configs.apis[picked] != configs.apis[view->config]) {
			ok = main_view_open(suite, options, next, shaders[compute], &configs, picked,
				view->device.window)
			  && main_view_frame(next, seconds)
			  && main_view_swap(view, next, seconds);
			if (!ok) {
				main_view_close(next);
				break;
			}
			ok = main_view_close(view);
			at = 1 - at;
			continue;
		} else if (picked != view->config || flip) {
			main_view_pick(suite, view, shaders[compute], &configs, picked);
			ok = main_title(view, &configs);
		}
		ok = ok && main_view_frame(view, seconds);
		frames++;
		if (ok && now - since >= 1000000000u) {
			view->ms = (SKDFloat64)(now - since) / 1e6 / frames;
			ok = main_title(view, &configs);
			since = now;
			frames = 0;
		}
	}
	ok = main_view_close(&views[at]) && ok;
	overlay_fini(&overlay, suite);
	return ok;
}

static void main_graphics(Suite* suite, const MainOptions* options, SKDString path) {
	SuiteModules modules;
	MainShaders raster;
	MainShaders image;
	const MainShaders* shaders[2] = { &raster, SKD_NULLPTR };
	MainConfigs ran;
	ran.count = 0;
	suite_begin(suite);
	suite_modules_init(&modules, &suite->host.context);
	SKDBool ok = suite_load(suite, &modules, path) == SKD_STATUS_OK
	          && main_shaders(suite, &modules.linked, MAIN_RASTER, &raster);
	raster.first = options->first;
	SKDIRModule* const module = &modules.linked;
	const SKDIRFunction* const entry = ok ? main_entry(module, RHI_STAGE_COMPUTE) : SKD_NULLPTR;
	MainReach reach;
	const SKDBool reached = entry && main_reach(suite, module, entry, &reach);
	SKDBool images = false;
	for (SKDLength n = reached ? skd_slice_length(module->globals) : 0, i = 0; i < n; i++) {
		const SKDIRGlobal* const global = skd_slice_load(module->globals, i);
		images = images
		      || (skd_bitset_test(&reach.globals, i) && global->storage == SKD_IR_STORAGE_BOUND
		          && global->binding.kind == SKD_IR_BIND_IMAGE);
	}
	if (images) {
		ok = main_shaders(suite, &modules.linked, MAIN_IMAGE, &image);
		shaders[1] = &image;
	}
	ok = ok
	  && (options->window
	      ? main_show(suite, options, shaders)
	      : main_draw_all(suite, options, shaders, &ran));
	suite_modules_fini(&modules);
	main_end(suite, path, &ran, ok);
}

static SKDBool main_dispatch(Suite* suite, MainDevice* device, const MainShaders* shaders,
                             RHILanguage language, SKDFloat32* values, SKDLength count,
                             SKDUint32 groups)
{
	const RHI* const rhi = &device->rhi;
	const SKDLength size = count * sizeof *values;
	const RHIBinding second = { 1, 0, RHI_KIND_STORAGE, RHI_FILTER_NEAREST };
	const SKDBool output = main_has_binding(shaders, second);
	SKDFloat32* const zeros =
		(SKDFloat32*)skd_alloc(device->device->ctx, &suite->arena.allocator, size, 16, true);
	const RHIProgram program = main_program(suite, device, shaders, language);
	const RHIBuffer input = rhi->create_buffer(device->device, RHI_KIND_STORAGE, values, size);
	RHIBuffer result = input;
	SKDArray(RHIBuffer, RHI_BINDINGS) scratch;
	RHITexture textures[RHI_BINDINGS];
	SKDArray(RHICommand, RHI_BINDINGS + 6) commands;
	SKDBool made = main_textures(suite, device, shaders, textures);
	skd_array_init(scratch);
	skd_array_init(commands);
	if (zeros && output) {
		result = rhi->create_buffer(device->device, RHI_KIND_STORAGE, zeros, size);
	}
	skd_array_push(commands, main_command(RHI_OP_COMPUTE_PASS, 0, 0, 0, SKD_NULLPTR));
	skd_array_push(commands, main_command(RHI_OP_BIND_PROGRAM, program, 0, 0, SKD_NULLPTR));
	skd_array_push(commands, main_command(RHI_OP_BIND_BUFFER, input, 0, 0, SKD_NULLPTR));
	if (output) {
		skd_array_push(commands, main_command(RHI_OP_BIND_BUFFER, result, 1, 0, SKD_NULLPTR));
	}
	for (SKDLength n = zeros ? shaders->n_bindings : 0, i = 0; i < n; i++) {
		const RHIBinding binding = shaders->bindings[i];
		if (binding.kind == RHI_KIND_STORAGE && binding.number >= 2) {
			const RHIBuffer buffer = rhi->create_buffer(device->device, RHI_KIND_STORAGE, zeros, size);
			made = made && buffer != 0;
			skd_array_push(scratch, buffer);
			const RHICommand bind = main_command(RHI_OP_BIND_BUFFER, buffer, binding.number, 0,
				SKD_NULLPTR);
			skd_array_push(commands, bind);
		} else if (binding.kind == RHI_KIND_SAMPLED) {
			const RHICommand bind = main_command(RHI_OP_BIND_TEXTURE, textures[i], binding.number, 0,
				SKD_NULLPTR);
			skd_array_push(commands, bind);
		} else if (binding.kind == RHI_KIND_IMAGE) {
			textures[i] = rhi->create_texture(device->device, RHI_FORMAT_R32UI, RHI_VIEW_TYPE_2D,
				MAIN_SIZE, MAIN_SIZE, 1, 1, SKD_NULLPTR);
			made = made && textures[i] != 0;
			const RHICommand bind = main_command(RHI_OP_BIND_IMAGE, textures[i], binding.number, 0,
				SKD_NULLPTR);
			skd_array_push(commands, bind);
		}
	}
	skd_array_push(commands, main_command(RHI_OP_DISPATCH, groups, 1, 1, SKD_NULLPTR));
	skd_array_push(commands, main_command(RHI_OP_END_PASS, 0, 0, 0, SKD_NULLPTR));
	const SKDLength recorded = skd_array_length(commands);
	const SKDBool ok = zeros && made && program && input && result
	                && rhi->submit(device->device, skd_array_begin(commands), recorded)
	                && rhi->download_buffer(device->device, result, values, size);
	main_destroy(device, program, input, 0);
	main_destroy(device, 0, result != input ? result : 0, 0);
	for skd_array_each(const RHIBuffer, each, scratch) {
		main_destroy(device, 0, *each, 0);
	}
	main_destroy_textures(device, shaders, textures);
	return ok;
}

static SKDBool main_check(Suite* suite, const SKDFloat32* want, const SKDFloat32* have,
                          SKDLength count, SKDString api, SKDString language, SKDString of)
{
	SKDLength wrong = 0;
	for (SKDLength i = 0; i < count; i++) {
		if (want[i] != have[i] && wrong++ < 8) {
			(void)suite_fail(suite, "{} {}: [{}] is {}, and {} has {}", api, language, i, have[i], of,
				want[i]);
		}
	}
	return wrong == 0;
}

static SKDBool main_dispatch_all(Suite* suite, const MainOptions* options,
                                 const MainShaders* shaders, MainConfigs* ran)
{
	const SKDUint32 width = shaders->entries[0]->workgroup[0];
	const SKDLength count = options->expect.count != 0 ? options->expect.count : options->input.count;
	const SKDUint32 groups = (SKDUint32)((count + width - 1) / width);
	const SKDLength padded = (SKDLength)groups * width;
	const SKDLength size = (padded + 1) * sizeof(SKDFloat32);
	SKDFloat32* const want = (SKDFloat32*)skd_arena_alloc(&suite->arena, size, 16);
	SKDFloat32* first = SKD_NULLPTR;
	SKDBool ok = true;
	if (count == 0) {
		return suite_fail(suite, "--compute needs --expect or --input values");
	} else if (!want) {
		return false;
	}
	for (SKDLength i = 0; i < options->expect.count; i++) {
		main_number(host_string(options->expect.text[i]), &want[i]);
	}
	for (SKDLength api = 0; api < RHI_API_COUNT; api++) {
		MainDevice device;
		if (!(options->apis >> api & 1u)) {
			continue;
		}
		const SKDBool opened = main_open(suite, options, &device, (RHIApi)api, MAIN_SIZE, MAIN_SIZE,
			SKD_NULLPTR);
		for (SKDLength language = 0; opened && language < RHI_LANGUAGE_COUNT; language++) {
			const SKDString name = rhi_name((RHIApi)api);
			SKDFloat32* const values = rhi_supports(device.device, (RHILanguage)language)
				? (SKDFloat32*)skd_arena_alloc(&suite->arena, padded * sizeof(SKDFloat32), 16)
				: SKD_NULLPTR;
			if (!values) {
				ok = ok && !rhi_supports(device.device, (RHILanguage)language);
				continue;
			}
			for (SKDLength i = 0; i < padded; i++) {
				values[i] = options->input.count == 0 && i < count ? (SKDFloat32)i : 0.0f;
				if (i < options->input.count) {
					main_number(host_string(options->input.text[i]), &values[i]);
				}
			}
			if (!main_dispatch(suite, &device, shaders, (RHILanguage)language, values, padded, groups)) {
				ok = false;
				continue;
			}
			ok = (options->expect.count == 0
			   || main_check(suite, want, values, count, name, MAIN_LANGUAGES[language],
			                 SKD_STRING("--expect")))
			  && ok;
			ok = (!first
			   || main_check(suite, first, values, count, name, MAIN_LANGUAGES[language],
			                 rhi_name(ran->apis[0])))
			  && ok;
			first = first ? first : values;
			main_add(ran, (RHIApi)api, (RHILanguage)language, MAIN_PIPELINES[2]);
		}
		ok = main_close(&device) && opened && ok;
	}
	return ok && (ran->count != 0 || suite_fail(suite, "no API ran"));
}

static void main_compute(Suite* suite, const MainOptions* options, SKDString path) {
	SuiteModules modules;
	MainShaders shaders;
	MainConfigs ran;
	ran.count = 0;
	suite_begin(suite);
	suite_modules_init(&modules, &suite->host.context);
	const SKDBool ok = suite_load(suite, &modules, path) == SKD_STATUS_OK
	                && main_shaders(suite, &modules.linked, MAIN_FLOATS, &shaders)
	                && main_dispatch_all(suite, options, &shaders, &ran);
	suite_modules_fini(&modules);
	main_end(suite, path, &ran, ok);
}

int main(int argc, char** argv) {
	static Suite suite;
	MainOptions options;
	if (!main_parse(argc, argv, &options)) {
		return main_usage();
	} else if (!suite_init(&suite, options.std)) {
		return 1;
	}
	const SKDBool graphics = options.mode == MAIN_GRAPHICS || options.mode == MAIN_COMPUTE;
	const SKDBool video = graphics && SDL_Init(SDL_INIT_VIDEO);
	if (graphics && !video) {
		suite_begin(&suite);
		(void)suite_fail(&suite, "SDL: {}", host_string(SDL_GetError()));
		suite_end(&suite, SKD_STRING("SDL"), false);
	}
	for (int at = 1; at < argc; at = main_skip(argc, argv, at)) {
		const SKDString item = host_string(argv[at]);
		if (main_flag(argv[at])) {
			continue;
		}
		if (options.mode == MAIN_COMPILE) {
			suite_compile(&suite, item);
		} else if (options.mode == MAIN_VERIFY) {
			suite_verify(&suite, item);
		} else if (options.mode == MAIN_EXECUTE) {
			main_execute(&suite, item);
		} else if (options.mode == MAIN_GRAPHICS && video) {
			main_graphics(&suite, &options, item);
		} else if (options.mode == MAIN_COMPUTE && video) {
			main_compute(&suite, &options, item);
		}
	}
	if (video) {
		SDL_Quit();
	}
	return suite_fini(&suite) ? 0 : 1;
}
