#include "skd_stream.h"
#include "skd_system.h"
#include "skd_fmt.h"
#include "skd_type.h"

void skd_stream_init(SKDStream* stream, SKDStreamRead read, SKDStreamWrite write) {
	stream->read = read;
	stream->write = write;
	stream->display = skd_stream_display;
	stream->status = SKD_STATUS_OK;
	stream->offset = 0;
}

void skd_stream_display(SKDStream* stream, const void* data, SKDUint32 tag) {
	const void* const pointer = *(const void* const*)data;
	if (tag == SKD_TAG_TYPE) {
		skd_type_print(stream, (const SKDType*)pointer);
	} else if (tag == SKD_TAG_ARG) {
		skd_type_print_arg(stream, *(const SKDArg*)pointer);
	} else {
		skd_stream_print(stream, SKD_STRING("0x"));
		skd_stream_print_base(stream, (SKDAddress)pointer, 16, sizeof pointer * 2);
	}
}

static void skd_stream_fail(SKDStream* stream, SKDStatus status) {
	if (stream->status == SKD_STATUS_OK) {
		stream->status = status;
	}
}

void skd_stream_seek(SKDStream* stream, SKDOffset offset) {
	if (stream->status == SKD_STATUS_OK) {
		stream->offset = offset;
	}
}

SKDUint64 skd_stream_read_at(SKDStream* stream, SKDOffset offset, void* data, SKDUint64 length) {
	if (stream->status != SKD_STATUS_OK || length == 0) {
		return 0;
	}
	SKDUint64 transferred = 0;
	const SKDStatus status = stream->read
		? stream->read(stream, offset, data, length, &transferred)
		: SKD_STATUS_UNSUPPORTED;
	skd_stream_fail(stream, status);
	return stream->status == SKD_STATUS_OK ? transferred : 0;
}

void skd_stream_write_at(SKDStream* stream, SKDOffset offset, const void* data, SKDUint64 length) {
	if (stream->status == SKD_STATUS_OK && length != 0) {
		skd_stream_fail(stream, stream->write(stream, offset, data, length));
	}
}

SKDUint64 skd_stream_read(SKDStream* stream, void* data, SKDUint64 length) {
	const SKDUint64 n = skd_stream_read_at(stream, stream->offset, data, length);
	stream->offset += n;
	return n;
}

// Zero bytes read means either the end of the stream or an earlier failure.
void skd_stream_read_exact_at(SKDStream* stream, SKDOffset offset, void* data, SKDUint64 length) {
	SKDUint8* bytes = (SKDUint8*)data;
	for (SKDUint64 n = 0; length > 0; bytes += n, offset += n, length -= n) {
		n = skd_stream_read_at(stream, offset, bytes, length);
		if (n == 0) {
			skd_stream_fail(stream, SKD_STATUS_EOS);
			return;
		}
	}
}

void skd_stream_read_exact(SKDStream* stream, void* data, SKDUint64 length) {
	const SKDOffset offset = stream->offset;
	skd_stream_read_exact_at(stream, offset, data, length);
	skd_stream_seek(stream, offset + length);
}

static SKDUint64 skd_stream_read_little(SKDStream* stream, SKDUint32 size) {
	SKDUint8 bytes[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
	SKDUint64 value = 0;
	skd_stream_read_exact(stream, bytes, size);
	for (SKDUint32 i = 0; i < size; i++) {
		value |= (SKDUint64)bytes[i] << (i * 8);
	}
	return stream->status == SKD_STATUS_OK ? value : 0;
}

void skd_stream_write(SKDStream* stream, const void* data, SKDUint64 length) {
	skd_stream_write_at(stream, stream->offset, data, length);
	if (stream->status == SKD_STATUS_OK) {
		stream->offset += length;
	}
}

static void skd_stream_write_little(SKDStream* stream, SKDUint64 value, SKDUint32 size) {
	SKDUint8 bytes[8];
	for (SKDUint32 i = 0; i < size; i++) {
		bytes[i] = (SKDUint8)(value >> (i * 8));
	}
	skd_stream_write(stream, bytes, size);
}

#define SKD_STREAM_WRITE(suffix, T) \
	void skd_stream_write_##suffix(SKDStream* stream, T value) { \
		skd_stream_write_little(stream, value, sizeof(T)); \
	}
#define SKD_STREAM_VALUE(suffix, T) \
	SKD_STREAM_WRITE(suffix, T) \
	T skd_stream_read_##suffix(SKDStream* stream) { \
		return (T)skd_stream_read_little(stream, sizeof(T)); \
	}

SKD_STREAM_WRITE(u8, SKDUint8)
SKD_STREAM_WRITE(u16, SKDUint16)
SKD_STREAM_VALUE(u32, SKDUint32)
SKD_STREAM_VALUE(u64, SKDUint64)

// Writes zeros until the stream is a multiple of 'alignment' bytes past 'start'. At most 16 bytes.
void skd_stream_align(SKDStream* stream, SKDOffset start, SKDUint64 alignment) {
	static const SKDUint8 ZEROS[16] = { 0 };
	const SKDUint64 used = (skd_stream_tell(stream) - start) % alignment;
	skd_stream_write(stream, ZEROS, used == 0 ? 0 : alignment - used);
}

void skd_stream_print(SKDStream* stream, SKDString string) {
	skd_stream_write(stream, skd_slice_data(string), skd_string_length(string));
}

void skd_stream_print_char(SKDStream* stream, SKDUint8 value) {
	skd_stream_write(stream, &value, 1);
}

// Print 'value' in 'base' with at least 'digits' digits, padded with zeros.
void skd_stream_print_base(SKDStream* stream, SKDUint64 value, SKDUint32 base, SKDUint32 digits) {
	static const SKDString ALPHABET = SKD_STRING_INIT("0123456789abcdef");
	SKDUint8 buffer[64];
	SKDLength at = sizeof buffer;
	do {
		buffer[--at] = skd_slice_load(ALPHABET, value % base);
		value /= base;
	} while (value || sizeof buffer - at < digits);
	skd_stream_write(stream, buffer + at, sizeof buffer - at);
}

void skd_stream_print_u64(SKDStream* stream, SKDUint64 value) {
	skd_stream_print_base(stream, value, 10, 1);
}

void skd_stream_print_s64(SKDStream* stream, SKDSint64 value) {
	SKDUint64 magnitude = (SKDUint64)value;
	if (value < 0) {
		skd_stream_print_char(stream, '-');
		// Negating as unsigned can't overflow, even on the most negative value.
		magnitude = 0 - magnitude;
	}
	skd_stream_print_u64(stream, magnitude);
}

void skd_stream_print_repeat(SKDStream* stream, SKDUint8 c, SKDLength count) {
	for (SKDLength i = 0; i < count; i++) {
		skd_stream_print_char(stream, c);
	}
}

SKDStream* skd_stream_print_quoted(SKDStream* stream, SKDString text) {
	skd_stream_print_char(stream, '"');
	for skd_slice_each(const SKDUint8, elem, text) {
		const SKDUint8 c = *elem;
		if (c < 0x20 || c > 0x7e || c == '"' || c == '\\') {
			skd_fmt(stream, "\\{}{}{}", (c >> 6) & 7, (c >> 3) & 7, c & 7);
		} else {
			skd_stream_print_char(stream, c);
		}
	}
	skd_stream_print_char(stream, '"');
	return stream;
}

static SKDStatus skd_memory_stream_read(SKDStream* stream, SKDOffset offset, void* data,
                                        SKDUint64 length, SKDUint64* transferred)
{
	const SKDString memory = ((const SKDMemoryStream*)stream)->memory;
	const SKDLength size = skd_string_length(memory);
	*transferred = 0;
	if (offset < size) {
		*transferred = SKD_MIN(length, size - offset);
		skd_memory_copy(data, skd_slice_data(memory) + offset, *transferred);
	}
	return SKD_STATUS_OK;
}

static SKDStatus skd_memory_stream_write(SKDStream* stream, SKDOffset offset, const void* data,
                                         SKDUint64 length)
{
	const SKDString memory = ((const SKDMemoryStream*)stream)->memory;
	const SKDLength size = skd_string_length(memory);
	if (offset > size || length > size - offset) {
		return SKD_STATUS_EOS;
	}
	skd_memory_copy(skd_slice_data(memory) + offset, data, length);
	return SKD_STATUS_OK;
}

SKDStream* skd_memory_stream_init(SKDMemoryStream* memory_stream, SKDString memory) {
	skd_stream_init(&memory_stream->stream, skd_memory_stream_read, skd_memory_stream_write);
	memory_stream->memory = memory;
	return &memory_stream->stream;
}

static SKDStatus skd_file_stream_read(SKDStream* stream, SKDOffset offset, void* data,
                                      SKDUint64 length, SKDUint64* transferred)
{
	const SKDFileStream* const file_stream = (SKDFileStream*)stream;
	SKDFile* const file = file_stream->file;
	return skd_file_read(file_stream->filesystem, file, offset, data, length, transferred);
}

// Short writes are allowed. Writing continues until a write of zero bytes.
static SKDStatus skd_file_stream_write(SKDStream* stream, SKDOffset offset, const void* data,
                                       SKDUint64 length)
{
	const SKDFileStream* const file_stream = (SKDFileStream*)stream;
	const SKDFilesystem* const filesystem = file_stream->filesystem;
	SKDFile* const file = file_stream->file;
	const SKDUint8* bytes = (const SKDUint8*)data;
	for (SKDUint64 n = 0; length > 0; bytes += n, offset += n, length -= n) {
		n = 0;
		const SKDStatus status = skd_file_write(filesystem, file, offset, bytes, length, &n);
		if (status != SKD_STATUS_OK) {
			return status;
		} else if (n == 0) {
			return SKD_STATUS_IO;
		}
	}
	return SKD_STATUS_OK;
}

SKDStream* skd_file_stream_init(SKDFileStream* file_stream, const SKDFilesystem* filesystem,
                                SKDFile* file)
{
	skd_stream_init(&file_stream->stream, skd_file_stream_read, skd_file_stream_write);
	file_stream->filesystem = filesystem;
	file_stream->file = file;
	return &file_stream->stream;
}

static SKDUint8* skd_buffer_stream_bytes(SKDBufferStream* buffer_stream) {
	return buffer_stream->heap ? buffer_stream->heap : buffer_stream->storage;
}

static SKDStatus skd_buffer_stream_read(SKDStream* stream, SKDOffset offset, void* data,
                                        SKDUint64 length, SKDUint64* transferred)
{
	SKDBufferStream* const buffer_stream = (SKDBufferStream*)stream;
	*transferred = 0;
	if (offset < buffer_stream->length) {
		*transferred = SKD_MIN(length, buffer_stream->length - offset);
		skd_memory_copy(data, skd_buffer_stream_bytes(buffer_stream) + offset, *transferred);
	}
	return SKD_STATUS_OK;
}

static SKDStatus skd_buffer_stream_write(SKDStream* stream, SKDOffset offset, const void* data,
                                         SKDUint64 length)
{
	SKDBufferStream* const buffer_stream = (SKDBufferStream*)stream;
	if (offset > SKD_LENGTH_MAX || length > SKD_LENGTH_MAX - offset) {
		skd_alloc_fail(buffer_stream->ctx);
		return SKD_STATUS_OOM;
	} else if (offset + length > buffer_stream->capacity) {
		SKDContext* const ctx = buffer_stream->ctx;
		const SKDAllocator* const allocator = buffer_stream->allocator;
		const SKDLength capacity = (SKDLength)(offset + length);
		const SKDLength had = buffer_stream->capacity;
		SKDLength grown = had;
		while (grown < capacity) {
			grown = grown > SKD_LENGTH_MAX / 2 ? capacity : grown * 2;
		}
		SKDUint8* const heap = buffer_stream->heap
			? (SKDUint8*)skd_realloc(ctx, allocator, buffer_stream->heap, had, grown, 16)
			: (SKDUint8*)skd_alloc(ctx, allocator, grown, 16, false);
		if (!heap) {
			return SKD_STATUS_OOM;
		} else if (!buffer_stream->heap) {
			skd_memory_copy(heap, buffer_stream->storage, buffer_stream->length);
		}
		buffer_stream->heap = heap;
		buffer_stream->capacity = grown;
	}
	SKDUint8* const bytes = skd_buffer_stream_bytes(buffer_stream);
	if (offset > buffer_stream->length) {
		skd_memory_fill(bytes + buffer_stream->length, 0, (SKDLength)offset - buffer_stream->length);
	}
	skd_memory_copy(bytes + offset, data, length);
	buffer_stream->length = SKD_MAX(buffer_stream->length, (SKDLength)(offset + length));
	return SKD_STATUS_OK;
}

SKDStream* skd_buffer_stream_init(SKDBufferStream* buffer_stream, SKDContext* ctx,
                                  const SKDAllocator* allocator)
{
	skd_stream_init(&buffer_stream->stream, skd_buffer_stream_read, skd_buffer_stream_write);
	buffer_stream->ctx = ctx;
	buffer_stream->allocator = allocator;
	buffer_stream->heap = SKD_NULLPTR;
	buffer_stream->length = 0;
	buffer_stream->capacity = SKD_BUFFER_CAPACITY;
	return &buffer_stream->stream;
}

SKDStatus skd_buffer_stream_result(SKDBufferStream* buffer_stream, SKDString* result) {
	const SKDStatus status = buffer_stream->stream.status;
	SKDUint8* const bytes = skd_buffer_stream_bytes(buffer_stream);
	*result = status == SKD_STATUS_OK
		? skd_string_make(bytes, buffer_stream->length)
		: skd_string_make(SKD_NULLPTR, 0);
	return status;
}

void skd_buffer_stream_reset(SKDBufferStream* buffer_stream) {
	buffer_stream->length = 0;
	buffer_stream->stream.status = SKD_STATUS_OK;
	buffer_stream->stream.offset = 0;
}

void skd_buffer_stream_fini(SKDBufferStream* buffer_stream) {
	skd_free(buffer_stream->allocator, buffer_stream->heap, buffer_stream->capacity, 16);
	skd_buffer_stream_init(buffer_stream, buffer_stream->ctx, buffer_stream->allocator);
}
