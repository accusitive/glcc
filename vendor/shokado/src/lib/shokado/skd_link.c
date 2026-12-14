#include "skd_link.h"
#include "skd_context.h"
#include "skd_system.h"
#include "skd_table.h"
#include "skd_type.h"

typedef struct SKDLinkAdd     SKDLinkAdd;
typedef struct SKDLinkRequest SKDLinkRequest;
typedef struct SKDLinkJob     SKDLinkJob;

#define SKD_LINK_NONE 0xffffffffu

struct SKDLinkAdd {
	SKDLinker*         linker;
	const SKDIRModule* module;
};

struct SKDLinkRequest {
	SKDLinker*         linker;
	const SKDIRModule* module;
	SKDUint32          generic;
	const SKDType*     type;
	SKDLocation        at;
	SKDUint32*         id;
	SKDBool            done;
};

struct SKDLinkJob {
	SKDContext*  ctx;
	SKDIRModule* output;
	SKDIRModules modules;
	SKDEval*     evaluator;
};

#define skd_link_error(linker, ...) \
	(skd_report((linker)->ctx, skd_diagnostic_bare(SKD_STATUS_LINK), __VA_ARGS__), \
		(linker)->status = SKD_STATUS_LINK)

static SKDDiagnostic skd_link_locate(const void* udata, SKDLocation at) {
	(void)udata;
	(void)at;
	return skd_diagnostic_bare(SKD_STATUS_LINK);
}

static SKDUint64 skd_link_file_table_hash(SKDIRFile key) {
	const SKDUint64 seed = skd_hash_bytes(SKD_HASH_SEED, key.hash.bytes, sizeof key.hash.bytes);
	return skd_hash_string(seed, skd_string_length(key.path) ? key.path : key.name);
}

static SKDBool skd_link_file_table_compare(const void* keys, SKDUint32 id, const void* key) {
	const SKDIRFile* const file = &((const SKDIRFile*)keys)[id];
	const SKDIRFile* const other = (const SKDIRFile*)key;
	if (skd_memory_compare(file->hash.bytes, other->hash.bytes, sizeof file->hash.bytes) != 0) {
		return false;
	} else if (skd_string_length(file->path) != 0 || skd_string_length(other->path) != 0) {
		return skd_string_equal(file->path, other->path);
	}
	return skd_string_equal(file->name, other->name);
}

static SKDBool skd_link_global_equal(const SKDIRGlobal* global, const SKDIRGlobal* want) {
	const SKDIRImms data = want->data;
	const SKDLength size = sizeof(SKDUint64) * skd_slice_length(data);
	if (global->symbol.type != want->symbol.type || global->storage != want->storage) {
		return false;
	} else if (global->binding.kind != want->binding.kind) {
		return false;
	} else if (global->binding.number != want->binding.number) {
		return false;
	} else if (global->binding.flags != want->binding.flags) {
		return false;
	} else if (skd_slice_length(global->data) != skd_slice_length(data)) {
		return false;
	}
	return skd_memory_compare(skd_slice_data(global->data), skd_slice_data(data), size) == 0;
}

static SKDIRFunctions skd_link_functions(const SKDLinker* linker, SKDIRSymbolKind kind) {
	return kind == SKD_IR_SYMBOL_TEMPLATE ? linker->output->templates : linker->output->functions;
}

static SKDIRFunction* skd_link_function(const SKDLinker* linker, SKDIRSymbolKind kind, SKDUint32 id)
{
	return skd_slice_load(skd_link_functions(linker, kind), id);
}

static SKDBool skd_link_find_function(SKDLinker* linker, SKDIRSymbolKind kind, SKDIRLinkage linkage,
                                      SKDString name, const SKDType* type, SKDUint32* id)
{
	SKDLength cursor = SKD_TABLE_START;
	SKDUint32 found = 0;
	while (skd_ir_find_symbol(linker->output, linker->ctx, name, kind, &cursor, &found)) {
		const SKDIRFunction* const fn = skd_link_function(linker, kind, found);
		if (fn->symbol.type != type || fn->symbol.linkage != linkage) {
			continue;
		} else if (linkage == SKD_IR_LINKAGE_EXPORT && fn->opcode != SKD_IR_NOP) {
			continue;
		}
		*id = found;
		return true;
	}
	return false;
}

static SKDUint64 skd_link_global_hash(const SKDIRGlobal* global) {
	SKDUint64 hash = skd_hash_string(SKD_HASH_SEED, global->symbol.name);
	hash = skd_hash_u64(hash, skd_hash_key(global->symbol.type));
	hash = skd_hash_u32(hash, global->storage);
	hash = skd_hash_u32(hash, global->binding.kind);
	hash = skd_hash_u32(hash, global->binding.number);
	hash = skd_hash_u32(hash, global->binding.flags);
	const SKDLength bytes = sizeof(SKDUint64) * skd_slice_length(global->data);
	return skd_hash_bytes(hash, skd_slice_data(global->data), bytes);
}

static SKDBool skd_link_global_match(const void* udata, SKDUint32 id, const void* key) {
	const SKDLinker* const linker = (const SKDLinker*)udata;
	const SKDIRGlobal* const global = skd_slice_load(linker->output->globals, id);
	const SKDIRGlobal* const want = (const SKDIRGlobal*)key;
	return skd_string_equal(global->symbol.name, want->symbol.name)
	    && skd_link_global_equal(global, want);
}

static SKDString skd_link_owner(SKDString name) {
	return skd_string_slice(name, 0, skd_string_index(name, ':'));
}

static SKDBool skd_link_undefined_equal(const void* udata, SKDUint32 value, const void* key) {
	const SKDLinker* const linker = (const SKDLinker*)udata;
	const SKDIRSymbolKind kind = SKD_IR_SYMBOL_KIND(value);
	const SKDIRFunction* const fn = skd_link_function(linker, kind, SKD_IR_SYMBOL_ID(value));
	if (fn->symbol.linkage != SKD_IR_LINKAGE_IMPORT) {
		return false;
	}
	return skd_string_equal(skd_link_owner(fn->symbol.name), *(const SKDString*)key);
}

static void skd_link_check_types(SKDLinker* linker) {
	const SKDType* const different = linker->types.different;
	if (different != linker->different) {
		const SKDString name = skd_type_nominal_name(different);
		linker->different = different;
		skd_link_error(linker, "'{}' is defined differently by two modules", name);
	}
}

static const SKDType* skd_link_type(SKDLinker* linker, const SKDLinkSource* source,
                                    const SKDType* type)
{
	const SKDType* clone = type;
	skd_type_clone(&linker->types, source->prefix, type, &clone);
	skd_link_check_types(linker);
	return clone;
}

static SKDString skd_link_name(SKDContext* ctx, SKDArena* scratch, const SKDLinkSource* source,
                               SKDString name)
{
	SKDString qualified;
	skd_string_qualify(ctx, &scratch->allocator, source->prefix, name, &qualified);
	return qualified;
}

static SKDUint32 skd_link_file(const SKDLinkSource* source, SKDUint32 file) {
	return file == SKD_IR_FILE_NONE ? file : source->file_ids[file];
}

static SKDBool skd_link_prefixed(const SKDLinkSource* source) {
	return skd_string_length(source->prefix) != 0;
}

static SKDLinkSource* skd_link_find_source(const SKDLinker* linker, const SKDIRModule* module) {
	SKDUint32 id = 0;
	return skd_table_find_key(&linker->sources_by_module, skd_hash_key(module), &id)
		? &linker->sources[id]
		: SKD_NULLPTR;
}

static SKDLinkSource* skd_link_source(SKDLinker* linker, const SKDIRModule* module) {
	SKDLinkSource* const found = skd_link_find_source(linker, module);
	if (found) {
		return found;
	}
	SKDContext* const ctx = linker->ctx;
	const SKDBool same = skd_string_equal(module->name, linker->output->name);
	const SKDAllocator* const allocator = linker->allocator;
	const SKDUint32 id = (SKDUint32)skd_vec_length(linker->sources);
	SKDLinkSource source;
	SKDVec(SKDUint32)* const ids = source.ids;
	skd_memory_fill(&source, 0, sizeof source);
	source.module = module;
	source.prefix = same ? skd_string_make(SKD_NULLPTR, 0) : module->name;
	skd_vec_new(ctx, ids[SKD_IR_SYMBOL_FUNCTION], allocator, skd_slice_length(module->functions));
	skd_vec_new(ctx, ids[SKD_IR_SYMBOL_TEMPLATE], allocator, skd_slice_length(module->templates));
	skd_vec_new(ctx, ids[SKD_IR_SYMBOL_GLOBAL], allocator, skd_slice_length(module->globals));
	skd_vec_new(ctx, source.file_ids, allocator, skd_slice_length(module->files));
	skd_vec_push(ctx, linker->sources, source);
	skd_table_insert(ctx, &linker->sources_by_module, skd_hash_key(module), id);
	skd_set_insert(ctx, skd_string, &linker->given, module->name);
	return &linker->sources[id];
}

static void skd_link_files(SKDLinker* linker, SKDLinkSource* source) {
	SKDContext* const ctx = linker->ctx;
	const SKDIRFiles files = source->module->files;
	const SKDAllocator* const allocator = &linker->output->arena.allocator;
	for (SKDLength n = skd_slice_length(files), i = skd_vec_length(source->file_ids); i < n; i++) {
		SKDIRFile file = skd_slice_load(files, i);
		SKDUint32 id = (SKDUint32)skd_vec_length(linker->files.keys);
		if (!skd_set_find(skd_link_file, &linker->files, file, &id)) {
			skd_slice_clone(ctx, &file.name, allocator, file.name);
			skd_slice_clone(ctx, &file.path, allocator, file.path);
			skd_set_insert(ctx, skd_link_file, &linker->files, file);
		}
		skd_vec_push(ctx, source->file_ids, id);
	}
	const SKDLength n_files = skd_vec_length(linker->storage);
	const SKDLength length = skd_vec_length(linker->files.keys);
	skd_vec_resize(ctx, linker->storage, length);
	skd_memory_copy(linker->storage + n_files, linker->files.keys + n_files,
		sizeof *linker->storage * (length - n_files));
	linker->output->files = skd_agg(SKDIRFiles){ linker->storage, length };
}

static SKDUint32 skd_link_global(SKDLinker* linker, const SKDLinkSource* source,
                                 const SKDIRGlobal* from)
{
	SKDArena* const scratch = skd_acquire_scratch(linker->ctx);
	SKDIRGlobal want = *from;
	SKDIRSymbol* const symbol = &want.symbol;
	SKDUint32 found = (SKDUint32)skd_slice_length(linker->output->globals);
	symbol->name = skd_link_name(linker->ctx, scratch, source, from->symbol.name);
	symbol->type = skd_link_type(linker, source, from->symbol.type);
	symbol->file = skd_link_file(source, from->symbol.file);
	const SKDUint64 hash = from->storage != SKD_IR_STORAGE_WORKGROUP
		? skd_link_global_hash(&want)
		: 0;
	if (from->storage != SKD_IR_STORAGE_WORKGROUP
	 && skd_table_find(&linker->globals, hash, skd_link_global_match, linker, &want, &found))
	{
		SKDIRSymbol* const other = &skd_slice_load(linker->output->globals, found)->symbol;
		other->linkage = SKD_MAX(symbol->linkage, other->linkage);
		other->file = other->file == SKD_IR_FILE_NONE ? symbol->file : other->file;
	} else {
		SKDIRGlobal* const global =
			skd_ir_global_add(linker->builder, &want, symbol->name, symbol->type);
		skd_slice_clone(linker->ctx, &global->data, &linker->output->arena.allocator, from->data);
		if (from->storage != SKD_IR_STORAGE_WORKGROUP) {
			skd_table_insert(linker->ctx, &linker->globals, hash, found);
		}
	}
	skd_release_scratch(linker->ctx, scratch);
	return found;
}

static void skd_link_globals(SKDLinker* linker, SKDLinkSource* source) {
	const SKDIRGlobals globals = source->module->globals;
	const SKDLength first = skd_vec_length(source->ids[SKD_IR_SYMBOL_GLOBAL]);
	for (SKDLength n = skd_slice_length(globals), i = first; i < n; i++) {
		const SKDUint32 id = skd_link_global(linker, source, skd_slice_load(globals, i));
		skd_vec_push(linker->ctx, source->ids[SKD_IR_SYMBOL_GLOBAL], id);
	}
}

static void skd_link_copy_declaration(SKDLinker* linker, const SKDLinkSource* source,
                                      SKDIRFunction* fn, const SKDIRFunction* from)
{
	const SKDAllocator* const allocator = &linker->output->arena.allocator;
	fn->symbol.file = skd_link_file(source, from->symbol.file);
	fn->instance = from->instance ? skd_link_type(linker, source, from->instance) : SKD_NULLPTR;
	skd_slice_clone(linker->ctx, &fn->inputs, allocator, from->inputs);
	skd_slice_clone(linker->ctx, &fn->outputs, allocator, from->outputs);
	skd_memory_fill(&fn->blocks, 0, sizeof fn->blocks);
	skd_memory_fill(&fn->values, 0, sizeof fn->values);
	skd_memory_fill(&fn->args, 0, sizeof fn->args);
	skd_memory_fill(&fn->callees, 0, sizeof fn->callees);
}

static void skd_link_check_export(SKDLinker* linker, const SKDIRFunction* declared,
                                  const SKDIRFunction* exported, SKDString module,
                                  SKDString unqualified)
{
	if ((declared->stages & ~exported->stages) == 0 && declared->scope <= exported->scope) {
		return;
	}
	SKDDiagnostic help = skd_diagnostic_bare(SKD_STATUS_LINK);
	help.kind = SKD_DIAGNOSTIC_HELP;
	skd_link_error(linker, "'{}' exports '{}' for fewer stages or more uniform regions than an "
		"importer was compiled against", module, unqualified);
	skd_report(linker->ctx, help, "recompile that importer");
}

static SKDBool skd_link_is_exported(const SKDIRFunction* fn) {
	if (fn->symbol.linkage != SKD_IR_LINKAGE_EXPORT) {
		return false;
	}
	return skd_ir_body(fn) || fn->intrinsic != SKD_IR_INTRINSIC_NONE;
}

static SKDUint32 skd_link_define(SKDLinker* linker, SKDIRSymbolKind kind,
                                 const SKDLinkSource* source, const SKDIRFunction* from)
{
	SKDContext* const ctx = linker->ctx;
	SKDArena* const scratch = skd_acquire_scratch(ctx);
	const SKDIRModule* const module = source->module;
	const SKDString name = skd_link_name(ctx, scratch, source, from->symbol.name);
	const SKDType* const type = skd_link_type(linker, source, from->symbol.type);
	const SKDBool exported = skd_link_is_exported(from);
	SKDUint32 id = (SKDUint32)skd_slice_length(skd_link_functions(linker, kind));
	SKDUint32 found = 0;
	if (exported && skd_link_find_function(linker, kind, SKD_IR_LINKAGE_EXPORT, name, type, &found)) {
		skd_link_error(linker, "'{}' is defined by two modules", name);
	}
	if (exported && skd_link_find_function(linker, kind, SKD_IR_LINKAGE_IMPORT, name, type, &id)) {
		SKDIRFunction* const fn = skd_link_function(linker, kind, id);
		const SKDString declared = fn->symbol.name;
		skd_link_check_export(linker, fn, from, module->name, from->symbol.name);
		*fn = *from;
		fn->symbol.name = declared;
		fn->symbol.type = type;
	} else {
		skd_ir_function_add(linker->builder, from, name, type, kind == SKD_IR_SYMBOL_TEMPLATE);
	}
	skd_link_copy_declaration(linker, source, skd_link_function(linker, kind, id), from);
	skd_release_scratch(ctx, scratch);
	return id;
}

static void skd_link_add_import(SKDLinker* linker, SKDString name) {
	SKDUint32 found = 0;
	if (!skd_set_find(skd_string, &linker->imports, name, &found)) {
		skd_set_insert(linker->ctx, skd_string, &linker->imports, name);
	}
}

static SKDUint32 skd_link_declare(SKDLinker* linker, SKDIRSymbolKind kind,
                                  const SKDLinkSource* source, const SKDIRFunction* from)
{
	const SKDString name = from->symbol.name;
	const SKDString module = skd_link_owner(name);
	const SKDString unqualified = skd_string_drop(name, skd_string_length(module) + 2);
	const SKDString wanted = skd_string_equal(module, linker->output->name) ? unqualified : name;
	const SKDType* const type = skd_link_type(linker, source, from->symbol.type);
	SKDUint32 id = (SKDUint32)skd_slice_length(skd_link_functions(linker, kind));
	SKDUint32 found = 0;
	if (skd_link_find_function(linker, kind, SKD_IR_LINKAGE_EXPORT, wanted, type, &id)) {
		skd_link_check_export(linker, from, skd_link_function(linker, kind, id), module, unqualified);
		return id;
	} else if (skd_link_find_function(linker, kind, SKD_IR_LINKAGE_IMPORT, name, type, &id)) {
		SKDIRFunction* const other = skd_link_function(linker, kind, id);
		other->stages |= from->stages;
		other->scope = SKD_MAX(from->scope, other->scope);
		return id;
	} else if (skd_set_find(skd_string, &linker->given, module, &found)) {
		skd_link_error(linker, "'{}' doesn't export '{}' as '{}'", module, unqualified, type);
		return SKD_LINK_NONE;
	}
	const SKDBool generic = kind == SKD_IR_SYMBOL_TEMPLATE;
	SKDIRFunction* const fn = skd_ir_function_add(linker->builder, from, name, type, generic);
	const SKDUint64 key = skd_hash_string(SKD_HASH_SEED, module);
	skd_link_copy_declaration(linker, source, fn, from);
	skd_table_insert(linker->ctx, &linker->undefined, key, SKD_IR_SYMBOL_PACK(kind, id));
	skd_link_add_import(linker, module);
	return id;
}

static SKDBool skd_link_is_skipped(const SKDIRFunction* fn, SKDBool prefixed) {
	if (fn->symbol.linkage == SKD_IR_LINKAGE_IMPORT) {
		return true;
	}
	return fn->opcode != SKD_IR_NOP && prefixed;
}

static void skd_link_define_all(SKDLinker* linker, SKDIRSymbolKind kind, SKDLinkSource* source,
                                SKDIRFunctions functions, SKDLength first)
{
	SKDVec(SKDUint32)* const ids = &source->ids[kind];
	const SKDBool prefixed = skd_link_prefixed(source);
	for (SKDLength n = skd_slice_length(functions), i = first; i < n; i++) {
		const SKDIRFunction* const fn = skd_slice_load(functions, i);
		const SKDBool skipped = skd_link_is_skipped(fn, prefixed);
		const SKDUint32 id = skipped ? SKD_LINK_NONE : skd_link_define(linker, kind, source, fn);
		skd_vec_push(linker->ctx, *ids, id);
	}
}

static void skd_link_declare_all(SKDLinker* linker, SKDIRSymbolKind kind, SKDLinkSource* source,
                                 SKDIRFunctions functions, SKDLength first)
{
	SKDUint32* const ids = source->ids[kind];
	for (SKDLength n = skd_slice_length(functions), i = first; i < n; i++) {
		const SKDIRFunction* const fn = skd_slice_load(functions, i);
		if (fn->symbol.linkage != SKD_IR_LINKAGE_IMPORT) {
			continue;
		}
		ids[i] = skd_link_declare(linker, kind, source, fn);
	}
}

static void skd_link_check_undefined(SKDLinker* linker, SKDString module) {
	const SKDTable* const undefined = &linker->undefined;
	const SKDTableEqual equal = skd_link_undefined_equal;
	const SKDUint64 key = skd_hash_string(SKD_HASH_SEED, module);
	SKDLength cursor = SKD_TABLE_START;
	SKDUint32 value = 0;
	while (skd_table_next(undefined, key, equal, linker, &module, &cursor, &value)) {
		const SKDIRSymbolKind kind = SKD_IR_SYMBOL_KIND(value);
		const SKDIRFunction* const fn = skd_link_function(linker, kind, SKD_IR_SYMBOL_ID(value));
		const SKDString unqualified = skd_string_drop(fn->symbol.name, skd_string_length(module) + 2);
		const SKDType* const type = fn->symbol.type;
		skd_link_error(linker, "'{}' doesn't export '{}' as '{}'", module, unqualified, type);
	}
}

static void skd_link_aliases(SKDLinker* linker, SKDLinkSource* source) {
	const SKDIRAliases aliases = source->module->aliases;
	for (SKDLength n = skd_slice_length(aliases), i = source->n_aliases; i < n; i++) {
		const SKDIRAlias* const alias = skd_slice_addr(aliases, i);
		const SKDString name = alias->symbol.name;
		const SKDType* const type = skd_link_type(linker, source, alias->symbol.type);
		const SKDIRSymbolKind kind = SKD_IR_SYMBOL_ALIAS;
		SKDLength cursor = SKD_TABLE_START;
		SKDUint32 id = 0;
		if (!skd_ir_find_symbol(linker->output, linker->ctx, name, kind, &cursor, &id)) {
			skd_ir_alias_add(linker->builder, name, type, skd_link_file(source, alias->symbol.file));
		} else if (skd_slice_addr(linker->output->aliases, id)->symbol.type != type) {
			skd_link_error(linker, "'{}' is exported differently by two modules", name);
		}
	}
	source->n_aliases = skd_slice_length(aliases);
}

static SKDUint32 skd_link_id(void* udata, SKDIRSymbolKind kind, SKDUint32 id) {
	return ((const SKDLinkSource*)udata)->ids[kind][id];
}

static void skd_link_bodies(SKDLinker* linker, SKDIRSymbolKind kind, SKDLinkSource* source,
                            SKDIRFunctions functions, SKDLength first)
{
	const SKDUint32* const ids = source->ids[kind];
	SKDIRCopy copy = skd_ir_copy_make(linker->ctx, source->module, linker->output, &linker->types);
	copy.prefix = source->prefix;
	copy.remap = skd_agg(SKDIRRemap){ skd_link_id, source };
	for (SKDLength n = skd_slice_length(functions), i = first; i < n; i++) {
		const SKDIRFunction* const fn = skd_slice_load(functions, i);
		if (fn->symbol.linkage == SKD_IR_LINKAGE_IMPORT || ids[i] == SKD_LINK_NONE) {
			continue;
		}
		skd_ir_copy_body(&copy, skd_link_function(linker, kind, ids[i]), fn);
		skd_link_check_types(linker);
	}
}

static void skd_link_add_module(SKDLinker* linker, const SKDIRModule* module) {
	const SKDLength n_given = skd_vec_length(linker->given.keys);
	SKDLinkSource* const source = skd_link_source(linker, module);
	const SKDLength n_functions = skd_vec_length(source->ids[SKD_IR_SYMBOL_FUNCTION]);
	const SKDLength n_templates = skd_vec_length(source->ids[SKD_IR_SYMBOL_TEMPLATE]);
	skd_link_files(linker, source);
	skd_link_globals(linker, source);
	const SKDIRSymbolKind function = SKD_IR_SYMBOL_FUNCTION;
	const SKDIRSymbolKind generic = SKD_IR_SYMBOL_TEMPLATE;
	skd_link_define_all(linker, function, source, module->functions, n_functions);
	skd_link_define_all(linker, generic, source, module->templates, n_templates);
	if (!skd_link_prefixed(source)) {
		skd_link_aliases(linker, source);
	}
	skd_link_declare_all(linker, function, source, module->functions, n_functions);
	skd_link_declare_all(linker, generic, source, module->templates, n_templates);
	if (skd_vec_length(linker->given.keys) != n_given) {
		skd_link_check_undefined(linker, module->name);
	}
	skd_link_bodies(linker, function, source, module->functions, n_functions);
	skd_link_bodies(linker, generic, source, module->templates, n_templates);
}

static void skd_link_add_execute(SKDStack* stack, void* udata) {
	(void)stack;
	const SKDLinkAdd* const add = (const SKDLinkAdd*)udata;
	skd_link_add_module(add->linker, add->module);
}

void skd_linker_init(SKDLinker* linker, SKDIRBuilder* builder, const SKDAllocator* allocator,
                     SKDEval* evaluator)
{
	SKDContext* const ctx = builder->ctx;
	skd_memory_fill(linker, 0, sizeof *linker);
	linker->ctx = ctx;
	linker->builder = builder;
	linker->output = builder->module;
	linker->allocator = allocator;
	skd_type_cloner_init(&linker->types, ctx, &builder->module->types);
	skd_vec_new(ctx, linker->sources, allocator, 8);
	skd_table_init(&linker->sources_by_module, allocator, skd_acquire_seed(ctx));
	skd_table_init(&linker->globals, allocator, skd_acquire_seed(ctx));
	skd_set_new(ctx, &linker->given, allocator, skd_acquire_seed(ctx), 8);
	skd_table_init(&linker->undefined, allocator, skd_acquire_seed(ctx));
	skd_set_new(ctx, &linker->imports, allocator, skd_acquire_seed(ctx), 4);
	skd_set_new(ctx, &linker->files, allocator, skd_acquire_seed(ctx), 4);
	skd_vec_new(ctx, linker->storage, &builder->module->arena.allocator, 4);
	skd_ir_instancer_init(&linker->instancer, builder, allocator, evaluator);
}

void skd_linker_fini(SKDLinker* linker) {
	skd_ir_instancer_fini(&linker->instancer);
	skd_set_delete(&linker->files);
	skd_set_delete(&linker->imports);
	skd_table_fini(&linker->undefined);
	skd_set_delete(&linker->given);
	skd_table_fini(&linker->globals);
	skd_table_fini(&linker->sources_by_module);
	for skd_vec_each(SKDLinkSource, source, linker->sources) {
		skd_vec_delete(source->file_ids);
		for (SKDLength i = 0; i < SKD_IR_SYMBOL_COUNT; i++) {
			skd_vec_delete(source->ids[i]);
		}
	}
	skd_vec_delete(linker->sources);
	skd_type_cloner_fini(&linker->types);
}

SKDStatus skd_linker_add(SKDLinker* linker, const SKDIRModule* module) {
	SKDLinkAdd add = { linker, module };
	skd_profile_begin(linker->ctx, SKD_STRING("link"));
	const SKDStatus status = skd_context_execute(linker->ctx, skd_link_add_execute, &add);
	return skd_profile_end(linker->ctx, status == SKD_STATUS_OK ? linker->status : status);
}

static void skd_link_instantiate_execute(SKDStack* stack, void* udata) {
	SKDLinker* const linker = (SKDLinker*)udata;
	if (!skd_ir_instancer_instantiate(&linker->instancer, stack)) {
		linker->status = SKD_STATUS_LINK;
	}
}

SKDStatus skd_linker_instantiate(SKDLinker* linker) {
	skd_profile_begin(linker->ctx, SKD_STRING("instantiate"));
	const SKDStatus status = skd_context_execute(linker->ctx, skd_link_instantiate_execute, linker);
	return skd_profile_end(linker->ctx, status == SKD_STATUS_OK ? linker->status : status);
}

static void skd_link_request_execute(SKDStack* stack, void* udata) {
	SKDLinkRequest* const request = (SKDLinkRequest*)udata;
	SKDLinker* const linker = request->linker;
	const SKDLinkSource* const source = skd_link_find_source(linker, request->module);
	if (!source) {
		return;
	}
	const SKDUint32 generic = source->ids[SKD_IR_SYMBOL_TEMPLATE][request->generic];
	const SKDType* const type = skd_link_type(linker, source, request->type);
	SKDIRInstancer* const instancer = &linker->instancer;
	request->done =
		skd_ir_instancer_request(instancer, stack, generic, type, request->at, request->id);
}

SKDStatus skd_linker_instance(SKDLinker* linker, const SKDIRModule* module, SKDUint32 generic,
                              const SKDType* type, SKDLocation at, SKDUint32* id)
{
	SKDLinkRequest request = { linker, module, generic, type, at, id, false };
	const SKDStatus status = skd_context_execute(linker->ctx, skd_link_request_execute, &request);
	return status != SKD_STATUS_OK
		? status
		: (request.done ? linker->status : SKD_STATUS_LINK);
}

SKDBool skd_linker_function(const SKDLinker* linker, const SKDIRModule* module, SKDUint32 function,
                            SKDUint32* id)
{
	const SKDLinkSource* const source = skd_link_find_source(linker, module);
	if (!source || function >= skd_vec_length(source->ids[SKD_IR_SYMBOL_FUNCTION])) {
		return false;
	}
	*id = source->ids[SKD_IR_SYMBOL_FUNCTION][function];
	return *id != SKD_LINK_NONE;
}

static void skd_link_module_imports(SKDLinker* linker, const SKDIRModule* module) {
	SKDUint32 found = 0;
	for skd_slice_each(const SKDString, name, module->imports) {
		if (skd_set_find(skd_string, &linker->given, *name, &found)
		 || skd_string_equal(*name, linker->output->name))
		{
			continue;
		}
		skd_link_add_import(linker, *name);
	}
}

static void skd_link_finish(SKDLinker* linker) {
	SKDIRModule* const output = linker->output;
	const SKDAllocator* const allocator = &output->arena.allocator;
	for skd_vec_each(const SKDLinkSource, source, linker->sources) {
		skd_link_module_imports(linker, source->module);
	}
	skd_slice_clone(linker->ctx, &output->imports, allocator, skd_vec_slice(linker->imports.keys));
	for skd_slice_each(SKDString, name, output->imports) {
		skd_slice_clone(linker->ctx, name, allocator, *name);
	}
}

SKDLinkOptions skd_link_default_options(void) {
	SKDLinkOptions options;
	skd_memory_fill(&options, 0, sizeof options);
	options.eval = skd_eval_default_options();
	return options;
}

static void skd_link_name_output(const SKDLinkJob* job) {
	const SKDLength count = skd_slice_length(job->modules);
	if (count == 0) {
		return;
	}
	const SKDString name = skd_slice_load(job->modules, 0)->name;
	for (SKDLength i = 1; i < count; i++) {
		if (!skd_string_equal(skd_slice_load(job->modules, i)->name, name)) {
			return;
		}
	}
	skd_slice_clone(job->ctx, &job->output->name, &job->output->arena.allocator, name);
}

static void skd_link_execute(SKDStack* stack, void* udata) {
	SKDLinkJob* const job = (SKDLinkJob*)udata;
	SKDContext* const ctx = job->ctx;
	const SKDAllocator* const allocator = &stack->arena->allocator;
	SKDIRBuilder builder;
	SKDLinker linker;
	skd_link_name_output(job);
	skd_ir_builder_init(&builder, job->output, ctx);
	skd_eval_acquire(job->evaluator);
	skd_linker_init(&linker, &builder, allocator, job->evaluator);
	for skd_slice_each(const SKDIRModule* const, elem, job->modules) {
		skd_link_add_module(&linker, *elem);
	}
	skd_link_finish(&linker);
	SKDStatus status = linker.status;
	if (status == SKD_STATUS_OK) {
		status = skd_linker_instantiate(&linker);
	}
	if (status == SKD_STATUS_OK) {
		status = skd_ir_builder_finish(&builder);
	}
	skd_linker_fini(&linker);
	skd_ir_builder_fini(&builder);
	skd_eval_release(job->evaluator);
	if (status != SKD_STATUS_OK) {
		skd_raise(ctx, status);
	}
}

SKDStatus skd_link(const SKDLinkOptions* options, SKDIRModule* output, SKDContext* ctx) {
	const SKDLinkOptions defaults = skd_link_default_options();
	const SKDLinkOptions* const active = options ? options : &defaults;
	SKDEval evaluator;
	SKDEvalOptions eval = active->eval;
	if (!eval.vm.locate.fn || eval.vm.locate.fn == skd_diagnostic_locate_none) {
		eval.vm.locate = skd_agg(SKDIRLocate){ skd_link_locate, SKD_NULLPTR };
	}
	skd_ir_module_init(output, ctx);
	SKDLinkJob job = { ctx, output, active->modules, &evaluator };
	skd_eval_init(&eval, &evaluator, ctx);
	skd_profile_begin(ctx, SKD_STRING("link"));
	const SKDStatus status = skd_context_execute(ctx, skd_link_execute, &job);
	skd_eval_fini(&evaluator);
	return skd_profile_end(ctx, status);
}
