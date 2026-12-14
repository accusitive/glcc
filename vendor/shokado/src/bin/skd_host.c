#if !defined(_WIN32) && !defined(_XOPEN_SOURCE)
#define _XOPEN_SOURCE 700
#endif
#if defined(_WIN32) && !defined(_CRT_RAND_S)
#define _CRT_RAND_S
#endif

#include <errno.h>
#include <limits.h>
#include <sys/stat.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#else
#include <unistd.h>
#endif

#include "skd_host.h"
#include "skd_const.h"
#include "skd_ir_image.h"
#include "skd_ir_verify.h"

void* host_alloc(void* udata, SKDLength size, SKDLength alignment) {
	(void)udata;
	alignment = SKD_MAX(alignment, sizeof(void*));
	const SKDLength extra = alignment + sizeof(void*);
	unsigned char* const raw = size > SKD_LENGTH_MAX - extra
		? SKD_NULLPTR
		: (unsigned char*)malloc(size + extra);
	if (!raw) {
		return SKD_NULLPTR;
	}
	unsigned char* const start = raw + sizeof(void*);
	void** const data = (void**)SKD_ALIGN((SKDAddress)start, alignment);
	// The pointer from malloc is stored just below the aligned block. It is read back from there when
	// the block is freed.
	data[-1] = raw;
	return data;
}

void host_free(void* udata, void* data, SKDLength size, SKDLength alignment) {
	(void)udata;
	(void)size;
	(void)alignment;
	free(((void**)data)[-1]);
}

void* host_realloc(void* udata, void* data, SKDLength old_size, SKDLength new_size,
                   SKDLength alignment)
{
	(void)udata;
	alignment = SKD_MAX(alignment, sizeof(void*));
	const SKDLength extra = alignment + sizeof(void*);
	unsigned char* const raw = (unsigned char*)((void**)data)[-1];
	const SKDLength offset = (SKDLength)((unsigned char*)data - raw);
	unsigned char* const moved = new_size > SKD_LENGTH_MAX - extra
		? SKD_NULLPTR
		: (unsigned char*)realloc(raw, new_size + extra);
	if (!moved) {
		return SKD_NULLPTR;
	}
	void** const fresh = (void**)SKD_ALIGN((SKDAddress)(moved + sizeof(void*)), alignment);
	if ((unsigned char*)fresh != moved + offset) {
		memmove(fresh, moved + offset, SKD_MIN(old_size, new_size));
	}
	fresh[-1] = moved;
	return fresh;
}

SKDAllocator host_heap(void) {
	const SKDAllocator heap = { host_alloc, host_realloc, host_free, SKD_NULLPTR };
	return heap;
}

static void host_prepare_stdio(void) {
#if defined(_WIN32)
	static SKDBool binary = false;
	if (!binary) {
		_setmode(_fileno(stdin), _O_BINARY);
		_setmode(_fileno(stdout), _O_BINARY);
		binary = true;
	}
#endif
}

static SKDStatus host_stdin_read(SKDStream* stream, SKDOffset offset, void* data, SKDUint64 length,
                                 SKDUint64* transferred)
{
	(void)stream;
	(void)offset;
	*transferred = fread(data, 1, (size_t)length, stdin);
	return *transferred == length || !ferror(stdin) ? SKD_STATUS_OK : SKD_STATUS_IO;
}

// Stdout can't go back, so a write anywhere but at the end of what was written fails.
static SKDOffset host_stdout_end = 0;

static SKDStatus host_stdout_write(SKDStream* stream, SKDOffset offset, const void* data,
                                   SKDUint64 length)
{
	(void)stream;
	if (offset != host_stdout_end) {
		return SKD_STATUS_IO;
	}
	host_stdout_end += length;
	return fwrite(data, 1, (size_t)length, stdout) == length ? SKD_STATUS_OK : SKD_STATUS_IO;
}

static SKDStatus host_stderr_write(SKDStream* stream, SKDOffset offset, const void* data,
                                   SKDUint64 length)
{
	(void)stream;
	(void)offset;
	return fwrite(data, 1, (size_t)length, stderr) == length ? SKD_STATUS_OK : SKD_STATUS_IO;
}

static SKDStream host_in = {
	host_stdin_read, SKD_NULLPTR, skd_stream_display, SKD_STATUS_OK, 0
};
static SKDStream host_out = {
	SKD_NULLPTR, host_stdout_write, skd_stream_display, SKD_STATUS_OK, 0
};
static SKDStream host_err = {
	SKD_NULLPTR, host_stderr_write, skd_stream_display, SKD_STATUS_OK, 0
};

SKDStream* host_stdin(void) {
	host_prepare_stdio();
	return &host_in;
}

SKDStream* host_stdout(void) {
	host_prepare_stdio();
	return &host_out;
}

SKDStream* host_stderr(void) {
	return &host_err;
}

SKDStatus host_discard(SKDStream* stream, SKDOffset offset, const void* data, SKDUint64 length) {
	(void)stream, (void)offset, (void)data, (void)length;
	return SKD_STATUS_OK;
}

SKDBool host_flush(void) {
	return fflush(stdout) == 0;
}

void host_print_option(SKDString name) {
	SKDStream* const err = host_stderr();
	for (SKDLength n = skd_string_length(name), i = 0; i < n; i++) {
		const SKDUint8 c = skd_string_at(name, i);
		skd_stream_print_char(err, c == '_' ? '-' : c);
	}
}

int host_print_usage(SKDString text) {
	skd_stream_print(host_stderr(), text);
	return 2;
}

int host_cli_usage(const HostCLI* cli) {
	SKDStream* const err = host_stderr();
	skd_fmt(err, "usage: {}", cli->program);
	if (cli->n_options != 0) {
		skd_stream_print(err, SKD_STRING(" [options]"));
	}
	if (skd_string_length(cli->position) != 0) {
		skd_fmt(err, " {}", cli->position);
	}
	skd_stream_print_char(err, '\n');
	for (SKDLength i = 0; i < cli->n_options; i++) {
		const HostOption* const opt = &cli->options[i];
		skd_stream_print(err, SKD_STRING("  "));
		host_print_option(opt->name);
		if (skd_string_length(opt->meta) != 0) {
			const SKDString sep = skd_string_begins(opt->name, SKD_STRING("--"))
				? SKD_STRING("=")
				: SKD_STRING(" ");
			skd_fmt(err, "{}{}", sep, opt->meta);
		}
		skd_stream_print_char(err, '\n');
	}
	return 2;
}

SKDString host_string(const char* text) {
	return skd_string_make((SKDUint8*)text, strlen(text));
}

// Copy text with pad zeros after it and each slash as '/', or return an empty string when out of
// memory.
static SKDString host_copy(SKDString text, SKDLength pad, char slash, const SKDAllocator* heap) {
	const SKDLength size = skd_string_length(text) + pad;
	SKDUint8* const data = (SKDUint8*)skd_alloc(SKD_NULLPTR, heap, size, 1, true);
	for (SKDLength i = 0; data && i < skd_string_length(text); i++) {
		data[i] = skd_slice_load(text, i) == slash ? '/' : skd_slice_load(text, i);
	}
	return skd_string_make(data, data ? size : 0);
}

void host_free_string(SKDString string) {
	const SKDAllocator heap = host_heap();
	skd_free(&heap, skd_slice_data(string), skd_string_length(string), 1);
}

SKDBool host_is_stdio(SKDString path) {
	return skd_string_equal(path, SKD_STRING("-"));
}

// Path as it appears in messages. Stdin is shown as <stdin> in place of -.
SKDString host_display_name(SKDString path) {
	return host_is_stdio(path) ? SKD_STRING("<stdin>") : path;
}

SKDBool host_option_profile(SKDString name, SKDString value, void* target) {
	Host* const host = (Host*)target;
	if (skd_string_length(value) == 0) {
		skd_fmt(host_stderr(), "{}: empty value\n", name);
		return false;
	}
	host->profile = value;
	host->system.clock = &host->clock;
	return true;
}

SKDBool host_parse_math(SKDString list, SKDUint32* flags) {
	*flags = 0;
	if (skd_string_length(list) == 0) {
		return true;
	}
	for (;;) {
		const SKDLength length = skd_string_index(list, ',');
		const SKDString name = skd_string_slice(list, 0, length);
		SKDUint32 i = 0;
		while (i < SKD_IR_FAST_COUNT && !skd_string_equal(skd_ir_fast_name((SKDIRFastBit)i), name)) {
			i++;
		}
		if (i == SKD_IR_FAST_COUNT && !skd_string_equal(name, SKD_STRING("all"))) {
			SKDStream* const err = host_stderr();
			skd_fmt(err, "--math-flags: unknown flag '{}' (", name);
			for (SKDUint32 bit = 0; bit < SKD_IR_FAST_COUNT; bit++) {
				skd_fmt(err, "{}, ", skd_ir_fast_name((SKDIRFastBit)bit));
			}
			skd_stream_print(err, SKD_STRING("all)\n"));
			return false;
		}
		*flags |= i == SKD_IR_FAST_COUNT ? (1u << i) - 1 : 1u << i;
		if (length == skd_string_length(list)) {
			return true;
		}
		list = skd_string_drop(list, length + 1);
	}
}

static SKDBool host_option_equal(SKDString arg, SKDString name) {
	const SKDLength n = skd_string_length(name);
	if (skd_string_length(arg) != n) {
		return false;
	}
	for (SKDLength i = 0; i < n; i++) {
		const SKDUint8 c = skd_string_at(name, i);
		const SKDUint8 spelled = c == '_' ? '-' : c;
		if (skd_string_at(arg, i) != spelled) {
			return false;
		}
	}
	return true;
}

static const HostOption* host_option_find(const HostCLI* cli, SKDString flag, SKDLength* index) {
	for (SKDLength i = 0; i < cli->n_options; i++) {
		if (host_option_equal(flag, cli->options[i].name)) {
			*index = i;
			return &cli->options[i];
		}
	}
	return SKD_NULLPTR;
}

static SKDBool host_option_apply(const HostOption* opt, SKDString flag, SKDString value) {
	SKDStream* const err = host_stderr();
	SKDUint64 n = 0;
	switch (opt->kind) {
	case HOST_OPT_BOOL:
		*(SKDBool*)opt->target = true;
		break;
	case HOST_OPT_STRING:
		if (skd_string_length(value) == 0) {
			skd_fmt(err, "{}: empty value\n", flag);
			return false;
		}
		*(SKDString*)opt->target = value;
		break;
	case HOST_OPT_CHOICE: {
		SKDLength i = 0;
		while (i < opt->n_choices && !skd_string_fold_equal(opt->choices[i].name, value)) {
			i++;
		}
		if (i == opt->n_choices) {
			skd_fmt(err, "{}: unknown value '{}' (", flag, value);
			for (SKDLength j = 0; j < opt->n_choices; j++) {
				skd_fmt(err, "{}{}", j != 0 ? SKD_STRING(", ") : SKD_STRING(""), opt->choices[j].name);
			}
			skd_stream_print(err, SKD_STRING(")\n"));
			return false;
		}
		*(SKDUint32*)opt->target = opt->choices[i].value;
		break;
	}
	case HOST_OPT_MATH:
		if (!host_parse_math(value, (SKDUint32*)opt->target)) {
			return false;
		}
		break;
	case HOST_OPT_U64:
		if (!skd_const_parse_integer(value, SKD_CONST_RADIX_ANY, &n)
		 || n < opt->min || n > opt->max)
		{
			skd_fmt(err, "{}: invalid value '{}'\n", flag, value);
			return false;
		}
		*(SKDUint64*)opt->target = n;
		break;
	case HOST_OPT_CUSTOM:
		if (!opt->parse(flag, value, opt->target)) {
			return false;
		}
		break;
	}
	if (opt->seen) {
		*opt->seen = true;
	}
	return true;
}

SKDBool host_parse_options(const HostCLI* cli, int argc, char** argv) {
	SKD_ASSERT(cli->n_options <= 128);
	SKDStream* const err = host_stderr();
	SKDUint64 seen[2] = { 0, 0 };
	if (argc == 1 && cli->min_paths != 0) {
		host_cli_usage(cli);
		return false;
	}
	for (int i = 1; i < argc; i++) {
		const SKDString arg = host_string(argv[i]);
		SKDLength index = 0;
		if (skd_string_equal(arg, SKD_STRING("-h")) || skd_string_equal(arg, SKD_STRING("--help"))) {
			host_cli_usage(cli);
			return false;
		} else if (skd_string_begins(arg, SKD_STRING("--"))) {
			const SKDLength eq = skd_string_index(arg, '=');
			const SKDBool has_eq = eq < skd_string_length(arg);
			const SKDString flag = skd_string_slice(arg, 0, eq);
			const SKDString value = has_eq
				? skd_string_drop(arg, eq + 1)
				: skd_string_make(SKD_NULLPTR, 0);
			const HostOption* const opt = host_option_find(cli, flag, &index);
			if (!opt) {
				skd_fmt(err, "{}: unknown option\n", flag);
				return false;
			} else if (opt->kind == HOST_OPT_BOOL && has_eq) {
				skd_fmt(err, "{}: does not take a value\n", flag);
				return false;
			} else if (opt->kind != HOST_OPT_BOOL && !has_eq) {
				skd_fmt(err, "{}: missing value\n", flag);
				return false;
			} else if (opt->unique && (seen[index >> 6] >> (index & 63) & 1)) {
				skd_fmt(err, "{}: given more than once\n", flag);
				return false;
			} else if (!host_option_apply(opt, flag, value)) {
				return false;
			}
			seen[index >> 6] |= (SKDUint64)1 << (index & 63);
		} else if (skd_string_at(arg, 0) == '-' && skd_string_length(arg) > 1) {
			const HostOption* const opt = host_option_find(cli, arg, &index);
			SKDString value = skd_string_make(SKD_NULLPTR, 0);
			if (!opt) {
				skd_fmt(err, "{}: unknown option\n", arg);
				return false;
			} else if (opt->kind != HOST_OPT_BOOL) {
				if (i + 1 == argc) {
					skd_fmt(err, "{}: missing value\n", arg);
					return false;
				}
				value = host_string(argv[++i]);
			}
			if (opt->unique && (seen[index >> 6] >> (index & 63) & 1)) {
				skd_fmt(err, "{}: given more than once\n", arg);
				return false;
			} else if (!host_option_apply(opt, arg, value)) {
				return false;
			}
			seen[index >> 6] |= (SKDUint64)1 << (index & 63);
		} else if (cli->max_paths == 0) {
			skd_fmt(err, "{}: unexpected argument\n", arg);
			return false;
		} else if (*cli->n_paths == cli->max_paths) {
			skd_fmt(err, "{}: too many input files\n", arg);
			return false;
		} else {
			cli->paths[(*cli->n_paths)++] = arg;
		}
	}
	const SKDLength count = cli->n_paths ? *cli->n_paths : 0;
	if (count < cli->min_paths) {
		skd_stream_print(err, SKD_STRING("missing input file\n"));
		return false;
	}
	return true;
}

// dir/file.sbc -> dir/file.sll for an input ending in 'from'. Otherwise 'to' is appended to the
// whole name. The stem for stdin is 'a'.
SKDBool host_alloc_output_name(SKDString input, SKDString from, SKDString to, SKDString* name) {
	const SKDAllocator heap = host_heap();
	const SKDString stem = host_is_stdio(input) ? SKD_STRING("a") : input;
	const SKDLength cut = skd_string_ends(stem, from)
	                   && skd_string_length(stem) > skd_string_length(from)
		? skd_string_length(from)
		: 0;
	const SKDLength keep = skd_string_length(stem) - cut;
	*name = host_copy(skd_string_slice(stem, 0, keep), skd_string_length(to), '/', &heap);
	SKDUint8* const data = (SKDUint8*)skd_slice_data(*name);
	if (data) {
		skd_memory_copy(data + keep, skd_slice_data(to), skd_string_length(to));
	}
	return data;
}

SKDBool host_alloc_program_directory(SKDString* directory) {
	const SKDAllocator heap = host_heap();
#if defined(_WIN32)
	char* program = SKD_NULLPTR;
	const SKDString found = host_string(_get_pgmptr(&program) == 0 && program ? program : "");
	const char slash = '\\';
#elif defined(__APPLE__)
	char program[PATH_MAX];
	uint32_t size = sizeof program;
	const SKDString found = host_string(_NSGetExecutablePath(program, &size) == 0 ? program : "");
	const char slash = '/';
#else
	char program[PATH_MAX];
	const ssize_t size = readlink("/proc/self/exe", program, sizeof program);
	const SKDLength known = size > 0 && (size_t)size < sizeof program ? (SKDLength)size : 0;
	const SKDString found = skd_string_make((SKDUint8*)program, known);
	const char slash = '/';
#endif
	SKDLength n = skd_string_length(found);
	while (n && skd_slice_load(found, n - 1) != slash) {
		n--;
	}
	*directory = n < 2
		? skd_string_make(SKD_NULLPTR, 0)
		: host_copy(skd_string_slice(found, 0, n - 1), 0, slash, &heap);
	return skd_slice_data(*directory);
}

typedef struct HostFile HostFile;

struct HostFile {
	FILE*     handle;
	SKDOffset at;
};

static SKDStatus host_file_open(void* udata, SKDString path, SKDFileMode mode, SKDFile** file) {
	const SKDAllocator heap = host_heap();
	const SKDString name = host_copy(path, 1, '/', &heap);
	const char* const text = (const char*)skd_slice_data(name);
	HostFile* const opened = text ? SKD_ALLOC(SKD_NULLPTR, &heap, HostFile, true) : SKD_NULLPTR;
	(void)udata;
	*file = SKD_NULLPTR;
	if (!opened) {
		host_free_string(name);
		return SKD_STATUS_OOM;
	} else if (host_is_stdio(path)) {
		host_prepare_stdio();
		opened->handle = mode == SKD_FILE_MODE_READ ? stdin : stdout;
	} else {
		opened->handle = fopen(text, mode == SKD_FILE_MODE_READ ? "rb" : "wb");
	}
	host_free_string(name);
	if (!opened->handle) {
		skd_free(&heap, opened, sizeof *opened, SKD_ALIGNOF(HostFile));
		return SKD_STATUS_NOT_FOUND;
	}
	*file = (SKDFile*)opened;
	return SKD_STATUS_OK;
}

static SKDStatus host_file_close(void* udata, SKDFile* file) {
	const SKDAllocator heap = host_heap();
	HostFile* const closed = (HostFile*)file;
	FILE* const handle = closed->handle;
	(void)udata;
	const SKDBool standard = handle == stdin || handle == stdout;
	const SKDBool flushed = (standard ? fflush(stdout) : fclose(handle)) == 0;
	skd_free(&heap, closed, sizeof *closed, SKD_ALIGNOF(HostFile));
	return flushed ? SKD_STATUS_OK : SKD_STATUS_IO;
}

static SKDBool host_file_query(void* udata, SKDFile* file, SKDUint64* length) {
	FILE* const handle = ((HostFile*)file)->handle;
	(void)udata;
#if defined(_WIN32)
	struct _stat64 info;
	const SKDBool known = _fstat64(_fileno(handle), &info) == 0 && (info.st_mode & _S_IFREG);
#elif defined(SKD_GLIBC_FSTAT)
	struct stat info;
	const SKDBool known = SKD_GLIBC_FSTAT(fileno(handle), &info) == 0 && S_ISREG(info.st_mode);
#else
	struct stat info;
	const SKDBool known = fstat(fileno(handle), &info) == 0 && S_ISREG(info.st_mode);
#endif
	*length = known ? (SKDUint64)info.st_size : 0;
	return known;
}

static SKDBool host_file_seek(HostFile* file, SKDOffset offset) {
	const SKDBool moved = file->at == offset
		|| (offset <= (SKDOffset)LONG_MAX && fseek(file->handle, (long)offset, SEEK_SET) == 0);
	file->at = moved ? offset : (SKDOffset)-1;
	return moved;
}

static SKDStatus host_file_read(void* udata, SKDFile* file, SKDOffset offset, void* data,
                                SKDUint64 length, SKDUint64* transferred)
{
	HostFile* const handle = (HostFile*)file;
	const SKDBool seek = host_file_seek(handle, offset);
	const size_t count = seek ? fread(data, 1, (size_t)length, handle->handle) : 0;
	const SKDBool ok = seek && (count == length || !ferror(handle->handle));
	(void)udata;
	handle->at = ok ? offset + count : (SKDOffset)-1;
	*transferred = ok ? count : 0;
	return ok ? SKD_STATUS_OK : SKD_STATUS_IO;
}

static SKDStatus host_file_write(void* udata, SKDFile* file, SKDOffset offset, const void* data,
                                 SKDUint64 length, SKDUint64* transferred)
{
	HostFile* const handle = (HostFile*)file;
	const SKDBool seek = host_file_seek(handle, offset);
	const size_t count = seek ? fwrite(data, 1, (size_t)length, handle->handle) : 0;
	const SKDBool ok = seek && count == length;
	(void)udata;
	handle->at = ok ? offset + count : (SKDOffset)-1;
	*transferred = ok ? count : 0;
	return ok ? SKD_STATUS_OK : SKD_STATUS_IO;
}

static SKDStatus host_file_abspath(void* udata, SKDString path, const SKDAllocator* allocator,
                                   SKDString* result)
{
	const SKDAllocator heap = host_heap();
	const SKDString name = host_copy(path, 1, '/', &heap);
	const char* const text = (const char*)skd_slice_data(name);
	(void)udata;
	*result = skd_string_make(SKD_NULLPTR, 0);
	if (!text) {
		return SKD_STATUS_OOM;
	}
#if defined(_WIN32)
	char* const full = _fullpath(SKD_NULLPTR, text, 0);
	const char slash = '\\';
#else
	char* const full = realpath(text, SKD_NULLPTR);
	const char slash = '/';
#endif
	host_free_string(name);
	if (!full) {
		return errno == ENOMEM
			? SKD_STATUS_OOM
			: (errno == ENOENT || errno == ENOTDIR ? SKD_STATUS_NOT_FOUND : SKD_STATUS_IO);
	}
	*result = host_copy(host_string(full), 0, slash, allocator);
	free(full);
	return skd_slice_data(*result) ? SKD_STATUS_OK : SKD_STATUS_OOM;
}

void host_print_diagnostic(SKDStream* out, SKDString file, const SKDDiagnostic* diagnostic) {
	if (skd_string_length(file) != 0) {
		skd_fmt(out, "{}:", file);
	}
	if (diagnostic->line != 0) {
		skd_fmt(out, "{}:{}:", diagnostic->line, diagnostic->column);
	}
	if (skd_string_length(file) != 0 || diagnostic->line != 0) {
		skd_stream_print_char(out, ' ');
	}
	skd_fmt(out, "{}: {}\n", skd_diagnostic_kind_name(diagnostic->kind), diagnostic->message);
}

void host_display(void* udata, const SKDDiagnostic* diagnostic) {
	const Host* const host = (const Host*)udata;
	const SKDString file = skd_string_length(diagnostic->file) != 0 ? diagnostic->file : host->file;
	host_print_diagnostic(host_stderr(), file, diagnostic);
}

static SKDUint64 host_now(void* udata) {
	struct timespec time;
	(void)udata;
#if defined(_WIN32)
	timespec_get(&time, TIME_UTC);
#else
	clock_gettime(CLOCK_MONOTONIC, &time);
#endif
	return (SKDUint64)time.tv_sec * 1000000000u + (SKDUint64)time.tv_nsec;
}

static SKDBool host_fill(void* udata, void* data, SKDLength size) {
	SKDUint8* const bytes = (SKDUint8*)data;
	(void)udata;
#if defined(_WIN32)
	for (SKDLength i = 0; i < size; i++) {
		unsigned int word = 0;
		if (rand_s(&word) != 0) {
			return false;
		}
		bytes[i] = (SKDUint8)word;
	}
	return true;
#else
	FILE* const file = fopen("/dev/urandom", "rb");
	const SKDBool read = file && fread(bytes, 1, size, file) == size;
	if (file) {
		fclose(file);
	}
	return read;
#endif
}

static const SKDRandom HOST_RANDOM = { host_fill, SKD_NULLPTR };

void host_init(Host* host) {
	const SKDFilesystem filesystem = {
		host_file_open, host_file_close, host_file_query, host_file_read, host_file_write,
		host_file_abspath, SKD_NULLPTR
	};
	skd_memory_fill(host, 0, sizeof *host);
	host->heap = host_heap();
	host->filesystem = filesystem;
	host->clock.now = host_now;
	host->system.filesystem = &host->filesystem;
	host->system.allocator = &host->heap;
	host->system.random = &HOST_RANDOM;
	host->reporter.display = host_display;
	host->reporter.udata = host;
	if (!skd_context_init(&host->context, &host->system, &host->reporter)) {
		fputs("bento: no exception handling or random bytes on this platform\n", stderr);
		exit(1);
	}
}

void host_fini(Host* host) {
	skd_context_fini(&host->context);
}

static SKDStatus host_write_profile(Host* host) {
	SKDFileStream out;
	if (!skd_slice_data(host->profile)) {
		return SKD_STATUS_OK;
	}
	const SKDStatus status = host_open(host, host->profile, &out);
	if (status != SKD_STATUS_OK) {
		return status;
	}
	skd_profile_write(&host->context, &out.stream);
	return host_close(host, host->profile, &out);
}

int host_exit(Host* host, SKDStatus status) {
	const SKDStatus profiled = host_write_profile(host);
	host_fini(host);
	return status == SKD_STATUS_OK && profiled == SKD_STATUS_OK ? 0 : 1;
}

static SKDStatus host_print_failure(SKDString path, SKDStatus status) {
	skd_fmt(host_stderr(), "{}: {}\n", path, skd_status_string(status));
	return status;
}

SKDStatus host_report(Host* host, SKDString path, SKDStatus status) {
	return status != SKD_STATUS_OOM || skd_raise(&host->context, SKD_STATUS_OOM)
		? host_print_failure(path, status)
		: status;
}

SKDStatus host_open(Host* host, SKDString path, SKDFileStream* output) {
	SKDFile* file = SKD_NULLPTR;
	const SKDStatus status = skd_file_open(&host->filesystem, path, SKD_FILE_MODE_WRITE, &file);
	if (status != SKD_STATUS_OK) {
		return host_report(host, path, status);
	}
	skd_file_stream_init(output, &host->filesystem, file);
	return SKD_STATUS_OK;
}

SKDStatus host_close(const Host* host, SKDString path, SKDFileStream* output) {
	const SKDStatus written = skd_stream_status(&output->stream);
	const SKDStatus closed = skd_file_close(&host->filesystem, output->file);
	const SKDStatus status = written == SKD_STATUS_OK ? closed : written;
	return status == SKD_STATUS_OK ? status : host_print_failure(host_display_name(path), status);
}

SKDStatus bytecode_write(Host* host, const SKDIRModule* module, SKDString path) {
	SKDFileStream output;
#if defined(BENTO_DEBUG)
	if (skd_ir_verify(module, &host->context) != SKD_STATUS_OK) {
		SKDDiagnostic note = skd_diagnostic_bare(SKD_STATUS_INVALID);
		note.kind = SKD_DIAGNOSTIC_NOTE;
		skd_report(&host->context, note, "internal error: module failed verification");
		return SKD_STATUS_INVALID;
	}
#endif
	const SKDStatus opened = host_open(host, path, &output);
	if (opened != SKD_STATUS_OK) {
		return opened;
	}
	const SKDStatus status = skd_ir_image_write(module, &output.stream, &host->context);
	const SKDStatus closed = host_close(host, path, &output);
	return status != SKD_STATUS_OK ? host_report(host, path, status) : closed;
}

// Read and verify a module. The module is initialized whether or not the read succeeds and is
// finalized by the caller.
SKDStatus bytecode_read(Host* host, SKDString path, SKDIRModule* module) {
	SKDString bytes;
	host->file = host_display_name(path);
	skd_ir_module_init(module, &host->context);
	SKDStatus status = skd_file_load(SKD_NULLPTR, &host->filesystem, path, &module->arena.allocator,
		&bytes);
	if (status != SKD_STATUS_OK) {
		return host_report(host, host->file, status);
	}
	status = skd_ir_image_read(module, bytes, &host->context);
	return status == SKD_STATUS_OK ? skd_ir_verify(module, &host->context) : status;
}

SKDStatus bytecode_copy(SKDIRModule* to, const SKDIRModule* from, SKDContext* ctx) {
	SKDBufferStream buffer;
	SKDString bytes;
	SKDStream* const stream = skd_acquire_scratch_stream(ctx, &buffer);
	SKDStatus status = skd_ir_image_write(from, stream, ctx);
	if (status == SKD_STATUS_OK) {
		status = skd_buffer_stream_result(&buffer, &bytes);
	}
	if (status == SKD_STATUS_OK) {
		status = bytecode_read_memory(to, bytes, ctx);
	}
	skd_release_scratch_stream(ctx, &buffer);
	return status;
}

SKDStatus bytecode_read_memory(SKDIRModule* module, SKDString bytes, SKDContext* ctx) {
	const SKDLength length = skd_string_length(bytes);
	SKDUint8* const clone = (SKDUint8*)skd_alloc(ctx, &module->arena.allocator, length, 16, false);
	if (!clone) {
		return SKD_STATUS_OOM;
	}
	skd_memory_copy(clone, skd_slice_data(bytes), length);
	return skd_ir_image_read(module, skd_string_make(clone, length), ctx);
}

int host_main(int argc, char** argv, SKDString name, HostAction action) {
	Host host;
	SKDIRModule module;
	host_init(&host);
	const HostOption opts[] = {
		HOST_OPTION_OUTPUT(&host),
		HOST_OPTION_PROFILE(&host)
	};
	const HostCLI cli = {
		name, SKD_STRING("file.sbc"), opts, SKD_COUNTOF(opts), 1, 1, host.paths, &host.n_paths
	};
	if (!host_parse_options(&cli, argc, argv)) {
		host_fini(&host);
		return 2;
	}
	SKDStatus status = bytecode_read(&host, host.paths[0], &module);
	if (status == SKD_STATUS_OK) {
		status = action(&host, &module);
	}
	skd_ir_module_fini(&module);
	return host_exit(&host, status);
}
