#ifndef SKD_STREAM_H
#define SKD_STREAM_H

#include "skd_common.h"

SKD_EXTERN_C_BEGIN

// Unified stream interface for read/write at offset. Handles memory, buffers, and files. Status
// persists on failure and later calls are ignored. Callers check the status once at the end.

typedef struct SKDFile         SKDFile;
typedef struct SKDFilesystem   SKDFilesystem;
typedef struct SKDStream       SKDStream;
typedef struct SKDMemoryStream SKDMemoryStream;
typedef struct SKDFileStream   SKDFileStream;
typedef struct SKDBufferStream SKDBufferStream;

typedef SKDStatus (*SKDStreamRead)(SKDStream* stream, SKDOffset offset, void* data,
                                   SKDUint64 length, SKDUint64* transferred);
typedef SKDStatus (*SKDStreamWrite)(SKDStream* stream, SKDOffset offset, const void* data,
                                    SKDUint64 length);
// Display callback for pointers. skd_fmt has no format for them. The address of the value is passed
// along with the SKDTag.
typedef void (*SKDStreamDisplay)(SKDStream* stream, const void* data, SKDUint32 tag);

struct SKDStream {
	SKDStreamRead    read;
	SKDStreamWrite   write;
	SKDStreamDisplay display; // skd_stream_display unless set
	SKDStatus        status;
	SKDOffset        offset;
};

struct SKDMemoryStream {
	SKDStream stream;
	SKDString memory;
};

struct SKDFileStream {
	SKDStream            stream;
	const SKDFilesystem* filesystem;
	SKDFile*             file;
};

// Growable stream over memory. The first SKD_BUFFER_CAPACITY bytes are stored inline. Streams with
// an allocator move to the heap past that.
struct SKDBufferStream {
	SKDStream           stream;
	SKDContext*         ctx;
	const SKDAllocator* allocator; // The backing allocator for this stream
	SKDUint8*           heap;
	SKDLength           length;
	SKDLength           capacity;
	SKDUint8            storage[SKD_BUFFER_CAPACITY];
};

SKD_INLINE SKDStatus skd_stream_status(const SKDStream* stream) {
	return stream->status;
}

SKD_INLINE SKDOffset skd_stream_tell(const SKDStream* stream) {
	return stream->offset;
}

SKD_API void skd_stream_init(SKDStream* stream, SKDStreamRead read, SKDStreamWrite write);
SKD_API void skd_stream_display(SKDStream* stream, const void* data, SKDUint32 tag);
SKD_API void skd_stream_seek(SKDStream* stream, SKDOffset offset);

SKD_API SKDUint64 skd_stream_read_at(SKDStream* stream, SKDOffset offset, void* data,
                                     SKDUint64 length);
SKD_API void skd_stream_write_at(SKDStream* stream, SKDOffset offset, const void* data,
                                 SKDUint64 length);

SKD_API SKDUint64 skd_stream_read(SKDStream* stream, void* data, SKDUint64 length);
SKD_API void skd_stream_read_exact_at(SKDStream* stream, SKDOffset offset, void* data,
                                      SKDUint64 length);
SKD_API void skd_stream_read_exact(SKDStream* stream, void* data, SKDUint64 length);
SKD_API SKDUint32 skd_stream_read_u32(SKDStream* stream);
SKD_API SKDUint64 skd_stream_read_u64(SKDStream* stream);

SKD_API void skd_stream_write(SKDStream* stream, const void* data, SKDUint64 length);
SKD_API void skd_stream_write_u8(SKDStream* stream, SKDUint8 value);
SKD_API void skd_stream_write_u16(SKDStream* stream, SKDUint16 value);
SKD_API void skd_stream_write_u32(SKDStream* stream, SKDUint32 value);
SKD_API void skd_stream_write_u64(SKDStream* stream, SKDUint64 value);

SKD_API void skd_stream_align(SKDStream* stream, SKDOffset start, SKDUint64 alignment);

SKD_API void skd_stream_print(SKDStream* stream, SKDString string);
SKD_API void skd_stream_print_char(SKDStream* stream, SKDUint8 value);
SKD_API void skd_stream_print_u64(SKDStream* stream, SKDUint64 value);
SKD_API void skd_stream_print_s64(SKDStream* stream, SKDSint64 value);
SKD_API void skd_stream_print_base(SKDStream* stream, SKDUint64 value, SKDUint32 base,
                                   SKDUint32 digits);
SKD_API void skd_stream_print_repeat(SKDStream* stream, SKDUint8 c, SKDLength count);
SKD_API SKDStream* skd_stream_print_quoted(SKDStream* stream, SKDString text);

SKD_API SKDStream* skd_memory_stream_init(SKDMemoryStream* memory_stream, SKDString memory);
SKD_INLINE SKDString skd_memory_stream_text(const SKDMemoryStream* memory_stream) {
	return skd_string_make(skd_slice_data(memory_stream->memory), memory_stream->stream.offset);
}

SKD_API SKDStream* skd_file_stream_init(SKDFileStream* file_stream, const SKDFilesystem* filesystem,
                                        SKDFile* file);

SKD_API SKDStream* skd_buffer_stream_init(SKDBufferStream* buffer_stream, SKDContext* ctx,
                                          const SKDAllocator* allocator);
SKD_API SKDStatus skd_buffer_stream_result(SKDBufferStream* buffer_stream, SKDString* result);
SKD_API void skd_buffer_stream_reset(SKDBufferStream* buffer_stream);
SKD_API void skd_buffer_stream_fini(SKDBufferStream* buffer_stream);

SKD_EXTERN_C_END

#endif
