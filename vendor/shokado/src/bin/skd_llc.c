#include "skd_host.h"
#include "skd_gen.h"
#include "skd_eval.h"
#include "skd_math.h"

typedef struct Target       Target;
typedef struct FeatureField FeatureField;

struct Target {
	SKDString name;
	SKDString extension;   // of the default output, or empty for no output
	SKDBool   environment; // whether --env is accepted
};

struct FeatureField {
	SKDString feature;
	SKDString field;
	SKDString value;
};

typedef SKDArray(FeatureField, HOST_LIMIT) FeatureFields;

static const Target TARGETS[] = {
	{ SKD_STRING_INIT("glsl"),  SKD_STRING_INIT(".glsl"),     false },
	{ SKD_STRING_INIT("bto"),   SKD_STRING_INIT(".c"),        false },
	{ SKD_STRING_INIT("spirv"), SKD_STRING_INIT(".spv"),      true  },
	{ SKD_STRING_INIT("air"),   SKD_STRING_INIT(".metallib"), true  },
	{ SKD_STRING_INIT("dxil"),  SKD_STRING_INIT(".dxil"),     true  },
	{ SKD_STRING_INIT("null"),  SKD_STRING_INIT(""),          false }
};

static const HostChoice TARGET_CHOICES[] = {
	{ SKD_STRING_INIT("glsl"),  0 },
	{ SKD_STRING_INIT("bto"),   1 },
	{ SKD_STRING_INIT("spirv"), 2 },
	{ SKD_STRING_INIT("air"),   3 },
	{ SKD_STRING_INIT("dxil"),  4 },
	{ SKD_STRING_INIT("null"),  5 }
};

SKD_STATIC_ASSERT(SKD_COUNTOF(TARGET_CHOICES) == SKD_COUNTOF(TARGETS), target_choices_match);

static const HostChoice SPIRV_VERSIONS[] = {
	{ SKD_STRING_INIT("1.0"), 100 },
	{ SKD_STRING_INIT("1.1"), 110 },
	{ SKD_STRING_INIT("1.2"), 120 },
	{ SKD_STRING_INIT("1.3"), 130 },
	{ SKD_STRING_INIT("1.4"), 140 },
	{ SKD_STRING_INIT("1.5"), 150 },
	{ SKD_STRING_INIT("1.6"), 160 }
};

static SKDBool option_misplaced(SKDString name, SKDBool vulkan) {
	host_print_option(name);
	const SKDString tail = vulkan
		? SKD_STRING(" is only for the spirv target\n")
		: SKD_STRING(" is only for the glsl and spirv targets\n");
	skd_stream_print(host_stderr(), tail);
	return true;
}

static SKDBool option_check(const SKDGenOptions* options, SKDBool glsl, SKDBool spirv) {
#define OPTION_CHECK(name, vk) \
	if (options->name && !spirv && (vk || !glsl)) { \
		return option_misplaced(SKD_STRING("--" #name), vk); \
	}
#define SKD(name, vk, ...) OPTION_CHECK(name, vk)
#include "tab/gen_option.inl"
#define SKD(name, vk, ...) OPTION_CHECK(name, vk)
#include "tab/gen_quirk.inl"
#undef OPTION_CHECK
	return false;
}

static SKDBool field_parse(SKDString text, FeatureField* field) {
	const SKDLength equals = skd_string_index(text, '=');
	const SKDString path = skd_string_slice(text, 0, equals);
	const SKDLength dot = skd_string_index(path, '.');
	field->feature = skd_string_slice(path, 0, dot);
	field->field = skd_string_drop(path, dot + 1);
	field->value = skd_string_drop(text, equals + 1);
	return dot != 0 && skd_string_length(field->field) != 0 && skd_string_length(field->value) != 0;
}

static SKDBool value_parse(const SKDType* type, SKDString text, SKDUint64* lane) {
	const SKDType* const underlying = skd_type_underlying(type);
	const SKDBool real = skd_type_is_float(underlying);
	const SKDBool negative = skd_string_at(text, 0) == '-';
	const SKDString digits = skd_string_drop(text, negative);
	SKDUint64 magnitude = 0;
	if (type->kind == SKD_TYPE_KIND_ENUM) {
		const SKDString name = skd_string_at(text, 0) == '.' ? skd_string_drop(text, 1) : text;
		const SKDLength n_names = skd_type_name_count(type);
		SKDLength id = 0;
		while (id < n_names && !skd_string_equal(skd_type_name(type, id), name)) {
			id++;
		}
		*lane = id < n_names ? (SKDUint64)skd_type_enum_items(type)[id].value : 0;
		return id < n_names;
	} else if (type->kind == SKD_TYPE_KIND_DOMAIN && real) {
		const SKDBool parsed = skd_const_parse(digits, SKD_CONST_RADIX_ANY, underlying, &magnitude);
		*lane = negative ? magnitude ^ 1ull << SKD_F32_SIGN : magnitude;
		return parsed;
	} else if (type->kind == SKD_TYPE_KIND_DOMAIN) {
		const SKDBool parsed = skd_const_parse_integer(digits, SKD_CONST_RADIX_ANY, &magnitude);
		*lane = negative ? 0 - magnitude : magnitude;
		return parsed;
	}
	*lane = skd_string_equal(text, SKD_STRING("true"));
	return *lane || skd_string_equal(text, SKD_STRING("false"));
}

static const FeatureField* field_find(const FeatureFields* fields, SKDString feature,
                                      SKDString name)
{
	for skd_array_each(const FeatureField, field, *fields) {
		if (skd_string_equal(field->feature, feature) && skd_string_equal(field->field, name)) {
			return field;
		}
	}
	return SKD_NULLPTR;
}

static SKDBool feature_repeats(const FeatureFields* fields, SKDLength id) {
	const SKDString feature = skd_array_load(*fields, id).feature;
	for (SKDLength i = 0; i < id; i++) {
		if (skd_string_equal(skd_array_load(*fields, i).feature, feature)) {
			return true;
		}
	}
	return false;
}

static const SKDType* feature_type(SKDIRModule* module, SKDContext* ctx, SKDString name) {
	SKDLength cursor = SKD_TABLE_START;
	SKDUint32 id = 0;
	while (skd_ir_find_symbol(module, ctx, name, SKD_IR_SYMBOL_GLOBAL, &cursor, &id)) {
		const SKDType* const type = skd_slice_load(module->globals, id)->symbol.type;
		if (skd_type_is_feature(type)) {
			return type;
		}
	}
	return SKD_NULLPTR;
}

static SKDBool feature_has(const SKDType* type, SKDString name) {
	for skd_slice_each(const SKDTypeField, field, skd_type_fields(type)) {
		if (skd_string_equal(field->name, name)) {
			return true;
		}
	}
	return false;
}

static SKDStatus payload_encode(SKDContext* ctx, SKDArena* scratch, const FeatureFields* fields,
                                const SKDType* type, SKDIRFeature* feature)
{
	const SKDDiagnostic diag = skd_diagnostic_bare(SKD_STATUS_INVALID);
	const SKDTypeFields members = skd_type_fields(type);
	const SKDLength count = skd_slice_length(members);
	SKDUint8* const bytes = SKD_ALLOC_ARRAY(ctx, &scratch->allocator, SKDUint8, type->size, true);
	SKDUint64* const lanes = SKD_ALLOC_ARRAY(ctx, &scratch->allocator, SKDUint64, count, true);
	SKDLength at = 0;
	if (!bytes || !lanes) {
		return SKD_STATUS_OOM;
	}
	for skd_slice_enumerate(i, members) {
		const SKDTypeField* const member = skd_slice_addr(members, i);
		const FeatureField* const field = field_find(fields, feature->name, member->name);
		if (!field) {
			skd_report(ctx, diag, "'{}.{}' is not given", feature->name, member->name);
			return SKD_STATUS_INVALID;
		} else if (!value_parse(member->type, field->value, &lanes[i])) {
			skd_report(ctx, diag, "expected a value of '{}' for '{}.{}' but found '{}'",
				member->type, feature->name, member->name, field->value);
			return SKD_STATUS_INVALID;
		}
	}
	skd_const_store(type, bytes, lanes, &at);
	feature->payload = skd_agg(SKDBytes){ bytes, type->size };
	return SKD_STATUS_OK;
}

static SKDStatus features_instantiate(SKDContext* ctx, SKDIRModule* module,
                                      const FeatureFields* fields)
{
	const SKDDiagnostic diag = skd_diagnostic_bare(SKD_STATUS_INVALID);
	SKDArena* const scratch = skd_acquire_scratch(ctx);
	SKDIRInstantiateOptions instantiate = skd_ir_instantiate_default_options();
	SKDArray(SKDIRFeature, HOST_LIMIT) list;
	SKDStatus status = SKD_STATUS_INVALID;
	skd_array_init(list);
	for skd_array_each(const FeatureField, field, *fields) {
		const SKDType* const type = feature_type(module, ctx, field->feature);
		if (!type) {
			skd_report(ctx, diag, "undeclared feature '{}'", field->feature);
			goto cleanup;
		} else if (!feature_has(type, field->field)) {
			skd_report(ctx, diag, "'{}' has no field '{}'", field->feature, field->field);
			goto cleanup;
		} else if (field_find(fields, field->feature, field->field) != field) {
			skd_report(ctx, diag, "'{}.{}' already supplied a value", field->feature, field->field);
			goto cleanup;
		}
	}
	for skd_array_enumerate(i, *fields) {
		SKDIRFeature feature = { skd_array_load(*fields, i).feature, { SKD_NULLPTR, 0 } };
		if (feature_repeats(fields, i)) {
			continue;
		}
		const SKDType* const type = feature_type(module, ctx, feature.name);
		status = payload_encode(ctx, scratch, fields, type, &feature);
		if (status != SKD_STATUS_OK) {
			goto cleanup;
		}
		skd_array_push(list, feature);
	}
	instantiate.features = skd_agg(SKDIRFeatures){ skd_array_begin(list), skd_array_length(list) };
	status = skd_ir_instantiate(&instantiate, module, ctx);
cleanup:
	skd_release_scratch(ctx, scratch);
	return status;
}

static SKDBool feature_option(SKDString name, SKDString value, void* target) {
	FeatureFields* const fields = (FeatureFields*)target;
	FeatureField field;
	if (skd_array_length(*fields) == HOST_LIMIT) {
		skd_fmt(host_stderr(), "{}: too many values\n", name);
		return false;
	} else if (!field_parse(value, &field)) {
		skd_fmt(host_stderr(), "{}: expected NAME.FIELD=VALUE, not '{}'\n", name, value);
		return false;
	}
	skd_array_push(*fields, field);
	return true;
}

int main(int argc, char** argv) {
	Host host;
	SKDString derived = skd_string_make(SKD_NULLPTR, 0);
	SKDGenOptions options = skd_gen_default_options();
	SKDUint32 target_index = 0;
	SKDBool optimize = false;
	FeatureFields fields;
	skd_array_init(fields);
	host_init(&host);
	const HostOption opts[] = {
		HOST_OPTION_OUTPUT(&host),
		HOST_OPTION_CHOICE("--target", "NAME", &target_index, SKD_NULLPTR, TARGET_CHOICES),
		HOST_OPTION_STRING("--entry", "NAME", false, &options.entry),
		HOST_OPTION_CUSTOM("--feature", "NAME.FIELD=VALUE", &fields, feature_option),
		HOST_OPTION_BOOL("--opt", &optimize),
		HOST_OPTION_STRING("--env", "NAME", false, &options.environment),
		HOST_OPTION_CHOICE("--spirv", "1.N", &options.version, SKD_NULLPTR, SPIRV_VERSIONS),
		HOST_OPTION_BOOL("--es", &options.es),
		HOST_OPTION_MATH(&options.math_flags, &options.math_override),
		HOST_OPTION_PROFILE(&host),
#define SKD(name, ...) HOST_OPTION_BOOL("--" #name, &options.name),
#include "tab/gen_option.inl"
#define SKD(name, ...) HOST_OPTION_BOOL("--" #name, &options.name),
#include "tab/gen_quirk.inl"
	};
	const HostCLI cli = {
		SKD_STRING("skd-llc"), SKD_STRING("file.sbc"), opts, SKD_COUNTOF(opts), 1, 1,
		host.paths, &host.n_paths
	};
	if (!host_parse_options(&cli, argc, argv)) {
		host_fini(&host);
		return 2;
	}
	if (optimize) {
		options.opt = SKD_OPT_ALL;
	}
	const Target* const target = &TARGETS[target_index];
	const SKDString path = host.paths[0];
	SKDString output = host.output;
	const SKDBool spirv = skd_string_equal(target->name, SKD_STRING("spirv"));
	const SKDBool glsl = skd_string_equal(target->name, SKD_STRING("glsl"));
	if (!spirv && options.version != 0) {
		skd_stream_print(host_stderr(), SKD_STRING("--spirv is only for the spirv target\n"));
		return 2;
	} else if (!target->environment && skd_string_length(options.environment) != 0) {
		skd_fmt(host_stderr(), "--env is not an option for the {} target\n", target->name);
		return 2;
	} else if (options.es && !glsl) {
		skd_stream_print(host_stderr(), SKD_STRING("--es is only for the glsl target\n"));
		return 2;
	} else if (option_check(&options, glsl, spirv)) {
		return 2;
	}
	// Targets with nothing to write need no file unless one is given explicitly.
	if (!skd_slice_data(output) && skd_string_length(target->extension) != 0) {
		if (!host_alloc_output_name(path, SKD_STRING(".sbc"), target->extension, &derived)) {
			skd_raise(&host.context, SKD_STATUS_OOM);
			return 1;
		}
		output = derived;
	}
	SKDIRModule module;
	SKDBufferStream code;
	SKDString bytes;
	SKDFileStream out;
	SKDStatus status = bytecode_read(&host, path, &module);
	if (status == SKD_STATUS_OK && skd_array_length(fields) != 0) {
		status = features_instantiate(&host.context, &module, &fields);
	}
	// Code is generated before the output is opened. Nothing that looks like a real output is left
	// behind on failure.
	skd_buffer_stream_init(&code, SKD_NULLPTR, &host.heap);
	if (status == SKD_STATUS_OK) {
		options.target = target->name;
		status = skd_gen(&options, &module, &code.stream, &host.context);
	}
	if (status == SKD_STATUS_OK) {
		status = skd_buffer_stream_result(&code, &bytes);
	}
	if (status == SKD_STATUS_OK && skd_slice_data(output)
	 && (status = host_open(&host, output, &out)) == SKD_STATUS_OK)
	{
		skd_stream_write(&out.stream, skd_slice_data(bytes), skd_string_length(bytes));
		status = host_close(&host, output, &out);
	}
	skd_buffer_stream_fini(&code);
	skd_ir_module_fini(&module);
	host_free_string(derived);
	return host_exit(&host, status);
}
