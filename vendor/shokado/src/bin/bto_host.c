#include "bto_host.h"

void host_imports_init(HostImports* imports) {
	imports->paths[0] = SKD_STRING(".");
	imports->n_paths = 1;
	imports->n_modules = 0;
	host_alloc_program_directory(&imports->program);
}

void host_imports_fini(HostImports* imports) {
	for (SKDLength n = imports->n_modules, i = 0; i < n; i++) {
		skd_ir_module_fini(&imports->modules[i]);
	}
	host_free_string(imports->program);
}

SKDBool host_add_search_path(HostImports* imports, SKDString path) {
	if (imports->n_paths == HOST_LIMIT) {
		return false;
	}
	imports->paths[imports->n_paths++] = path;
	return true;
}

// First name.sbc found along the search paths, or an empty path. The path found is made in found
// and stays there until it is reset.
static SKDStatus host_find(Host* host, const HostImports* imports, SKDString name,
                           SKDBufferStream* found, SKDString* path)
{
	const SKDFilesystem* const filesystem = &host->filesystem;
	const SKDLength n_paths = imports->n_paths;
	for (SKDLength n = n_paths + (skd_slice_data(imports->program) ? 1 : 0), i = 0; i < n; i++) {
		const SKDString directory = i < n_paths ? imports->paths[i] : imports->program;
		SKDFile* file = SKD_NULLPTR;
		skd_buffer_stream_reset(found);
		skd_fmt(&found->stream, "{}/{}.sbc", directory, name);
		if (skd_buffer_stream_result(found, path) != SKD_STATUS_OK) {
			skd_raise(&host->context, SKD_STATUS_OOM);
			return SKD_STATUS_OOM;
		} else if (skd_file_open(filesystem, *path, SKD_FILE_MODE_READ, &file) == SKD_STATUS_OK) {
			return skd_file_close(filesystem, file);
		}
	}
	return SKD_STATUS_NOT_FOUND;
}

typedef struct HostImportContext HostImportContext;

struct HostImportContext {
	Host*        host;
	HostImports* imports;
};

static SKDStatus host_import_callback(void* udata, SKDString name, SKDDiagnostic at,
                                      const SKDIRModule** out)
{
	HostImportContext* const ctx = (HostImportContext*)udata;
	Host* const host = ctx->host;
	HostImports* const imports = ctx->imports;
	const SKDString file = host->file;
	SKDIRModule* const module = &imports->modules[imports->n_modules];
	SKDBufferStream found;
	for (SKDLength n = imports->n_modules, i = 0; i < n; i++) {
		if (skd_string_equal(imports->modules[i].name, name)) {
			*out = &imports->modules[i];
			return SKD_STATUS_OK;
		}
	}
	if (imports->n_modules == HOST_LIMIT) {
		skd_report(&host->context, at, "there are too many imports");
		return SKD_STATUS_INVALID;
	}
	skd_buffer_stream_init(&found, SKD_NULLPTR, &host->heap);
	SKDString path = skd_string_make(SKD_NULLPTR, 0);
	SKDStatus status = host_find(host, imports, name, &found, &path);
	if (status == SKD_STATUS_NOT_FOUND) {
		skd_report(&host->context, at, "can't find module '{}' as {}.sbc along the search paths", name,
			name);
	} else if (status == SKD_STATUS_OK) {
		status = bytecode_read(host, path, module);
		imports->n_modules++;
	}
	if (status == SKD_STATUS_OK && !skd_string_equal(module->name, name)) {
		skd_report(&host->context, at, "{} contains module '{}', not '{}'", path, module->name, name);
		status = SKD_STATUS_INVALID;
	}
	host->file = file;
	skd_buffer_stream_fini(&found);
	*out = module;
	return status;
}

SKDStatus host_parse(Host* host, HostImports* imports, SKDString source, BTOAST* ast,
                     const SKDEvalOptions* eval)
{
	HostImportContext import = { host, imports };
	BTOParseOptions options = bto_parse_default_options();
	options.name = host->file;
	options.source = source;
	if (eval) {
		options.eval = *eval;
	}
	options.import = skd_agg(BTOImport){ host_import_callback, &import };
	return bto_parse(&options, ast, &host->context);
}
