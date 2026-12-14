#ifndef SKD_SYSTEM_H
#define SKD_SYSTEM_H

#include "skd_common.h"
#include "skd_except.h"

SKD_EXTERN_C_BEGIN

// Host interface. User supplies an implementation of an allocator, random source, and reporter,
// and optionally a filesystem, clock, and exception handling.

typedef struct SKDFile       SKDFile;
typedef struct SKDFilesystem SKDFilesystem;
typedef struct SKDSystem     SKDSystem;
typedef struct SKDClock      SKDClock;
typedef struct SKDRandom     SKDRandom;
typedef struct SKDReporter   SKDReporter;

struct SKDAllocator {
	void* (*alloc)(void* udata, SKDLength size, SKDLength alignment);
	void* (*realloc)(void* udata, void* data, SKDLength old_size, SKDLength new_size,
	                 SKDLength alignment);
	void  (*free)(void* udata, void* data, SKDLength size, SKDLength alignment);
	void* udata;
};

enum SKDFileMode {
	SKD_FILE_MODE_READ,
	SKD_FILE_MODE_WRITE
};
typedef enum SKDFileMode SKDFileMode;

struct SKDFilesystem {
	SKDStatus (*open)(void* udata, SKDString path, SKDFileMode mode, SKDFile** file);
	SKDStatus (*close)(void* udata, SKDFile* file);
	SKDBool   (*query)(void* udata, SKDFile* file, SKDUint64* length);
	SKDStatus (*read)(void* udata, SKDFile* file, SKDOffset offset, void* data, SKDUint64 length,
	                  SKDUint64* transferred);
	SKDStatus (*write)(void* udata, SKDFile* file, SKDOffset offset, const void* data,
	                   SKDUint64 length, SKDUint64* transferred);
	SKDStatus (*abspath)(void* udata, SKDString path, const SKDAllocator* allocator,
	                     SKDString* result);
	void*     udata;
};

struct SKDClock {
	SKDUint64 (*now)(void* udata);
	void*     udata;
};

struct SKDRandom {
	SKDBool (*fill)(void* udata, void* data, SKDLength size);
	void*   udata;
};

struct SKDSystem {
	const SKDFilesystem*     filesystem;
	const SKDAllocator*      allocator; // the host allocator, beneath every other allocator
	const SKDRandom*         random;
	const SKDClock*          clock;
	const SKDExceptHandling* except;    // the built-in exception handling of the target when null
};

// Called with each diagnostic as it is reported.
struct SKDReporter {
	void  (*display)(void* udata, const SKDDiagnostic* diagnostic);
	void* udata;
};

#define SKD_ALLOC(ctx, allocator, T, zero) \
	((T*)skd_alloc((ctx), (allocator), sizeof(T), SKD_ALIGNOF(T), (zero)))
#define SKD_ALLOC_ARRAY(ctx, allocator, T, count, zero) \
	((T*)skd_alloc_array((ctx), (allocator), sizeof(T), (count), SKD_ALIGNOF(T), (zero)))
#define SKD_FREE(allocator, data, T) \
	skd_free((allocator), (data), sizeof(T), SKD_ALIGNOF(T))
#define SKD_FREE_ARRAY(allocator, data, T, count) \
	skd_free((allocator), (data), sizeof(T) * (count), SKD_ALIGNOF(T))

SKD_API void* skd_alloc(SKDContext* ctx, const SKDAllocator* allocator, SKDLength size,
                        SKDLength alignment, SKDBool zero);
SKD_API void* skd_alloc_array(SKDContext* ctx, const SKDAllocator* allocator, SKDLength size,
                              SKDLength count, SKDLength alignment, SKDBool zero);
SKD_API void* skd_realloc(SKDContext* ctx, const SKDAllocator* allocator, void* data,
                          SKDLength old_size, SKDLength new_size, SKDLength alignment);
SKD_API void* skd_alloc_fail(SKDContext* ctx);
SKD_API void skd_free(const SKDAllocator* allocator, void* data, SKDLength size,
                      SKDLength alignment);

SKD_API SKDStatus skd_file_open(const SKDFilesystem* filesystem, SKDString path, SKDFileMode mode,
                                SKDFile** file);
SKD_API SKDStatus skd_file_close(const SKDFilesystem* filesystem, SKDFile* file);
SKD_API SKDBool skd_file_query(const SKDFilesystem* filesystem, SKDFile* file, SKDUint64* length);
SKD_API SKDStatus skd_file_read(const SKDFilesystem* filesystem, SKDFile* file, SKDOffset offset,
                                void* data, SKDUint64 length, SKDUint64* transferred);
SKD_API SKDStatus skd_file_write(const SKDFilesystem* filesystem, SKDFile* file, SKDOffset offset,
                                 const void* data, SKDUint64 length, SKDUint64* transferred);
SKD_API SKDStatus skd_file_load(SKDContext* ctx, const SKDFilesystem* filesystem, SKDString path,
                                const SKDAllocator* allocator, SKDString* contents);
SKD_API SKDStatus skd_file_abspath(const SKDFilesystem* filesystem, SKDString path,
                                   const SKDAllocator* allocator, SKDString* result);

SKD_EXTERN_C_END

#endif
