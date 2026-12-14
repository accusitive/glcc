#include "skd_system.h"
#include "skd_context.h"

void* skd_alloc_fail(SKDContext* ctx) {
	if (ctx) {
		skd_raise(ctx, SKD_STATUS_OOM);
	}
	return SKD_NULLPTR;
}

void* skd_alloc(SKDContext* ctx, const SKDAllocator* allocator, SKDLength size, SKDLength align,
                SKDBool zero)
{
	void* const data = allocator->alloc(allocator->udata, size, align);
	if (!data) {
		return skd_alloc_fail(ctx);
	} else if (zero) {
		skd_memory_fill(data, 0, size);
	}
	return data;
}

void* skd_alloc_array(SKDContext* ctx, const SKDAllocator* allocator, SKDLength size,
                      SKDLength count, SKDLength align, SKDBool zero)
{
	if (size != 0 && count > SKD_LENGTH_MAX / size) {
		return skd_alloc_fail(ctx);
	}
	return skd_alloc(ctx, allocator, size * count, align, zero);
}

void* skd_realloc(SKDContext* ctx, const SKDAllocator* allocator, void* data, SKDLength old_size,
                  SKDLength new_size, SKDLength align)
{
	void* const resized = allocator->realloc(allocator->udata, data, old_size, new_size, align);
	return resized ? resized : skd_alloc_fail(ctx);
}

void skd_free(const SKDAllocator* allocator, void* data, SKDLength size, SKDLength align) {
	if (data) {
		allocator->free(allocator->udata, data, size, align);
	}
}

SKDStatus skd_file_open(const SKDFilesystem* filesystem, SKDString path, SKDFileMode mode,
                        SKDFile** file)
{
	return filesystem->open(filesystem->udata, path, mode, file);
}

SKDStatus skd_file_close(const SKDFilesystem* filesystem, SKDFile* file) {
	return filesystem->close(filesystem->udata, file);
}

SKDBool skd_file_query(const SKDFilesystem* filesystem, SKDFile* file, SKDUint64* length) {
	return filesystem->query(filesystem->udata, file, length);
}

SKDStatus skd_file_read(const SKDFilesystem* filesystem, SKDFile* file, SKDOffset offset,
                        void* data, SKDUint64 length, SKDUint64* transferred)
{
	return filesystem->read(filesystem->udata, file, offset, data, length, transferred);
}

SKDStatus skd_file_write(const SKDFilesystem* filesystem, SKDFile* file, SKDOffset offset,
                         const void* data, SKDUint64 length, SKDUint64* transferred)
{
	return filesystem->write(filesystem->udata, file, offset, data, length, transferred);
}

SKDStatus skd_file_load(SKDContext* ctx, const SKDFilesystem* filesystem, SKDString path,
                        const SKDAllocator* allocator, SKDString* contents)
{
	SKDFile* file = SKD_NULLPTR;
	SKDStatus status = skd_file_open(filesystem, path, SKD_FILE_MODE_READ, &file);
	SKDUint64 size = 0;
	SKDLength length = 0;
	SKDUint64 transferred = 0;
	SKDUint8* grown = SKD_NULLPTR;
	SKDStatus closed = SKD_STATUS_OK;
	*contents = skd_string_make(SKD_NULLPTR, 0);
	if (status != SKD_STATUS_OK) {
		return status;
	}
	// A queried size is a hint. The buffer starts one byte past it, so the read that comes back
	// empty fits without growing. Without a size it starts at 4096. Reading continues until a read
	// comes back empty, and the buffer is doubled each time it fills.
	const SKDBool has_size = skd_file_query(filesystem, file, &size) && size < SKD_LENGTH_MAX;
	SKDLength capacity = has_size ? (SKDLength)size + 1 : 4096;
	SKDUint8* data = (SKDUint8*)skd_alloc(ctx, allocator, capacity, 16, false);
	if (!data) {
		status = SKD_STATUS_OOM;
		goto L_close;
	}
	do {
		if (length == capacity) {
			grown = capacity <= SKD_LENGTH_MAX / 2
				? (SKDUint8*)skd_realloc(ctx, allocator, data, capacity, capacity * 2, 16)
				: SKD_NULLPTR;
			if (!grown) {
				status = SKD_STATUS_OOM;
				goto L_free;
			}
			data = grown;
			capacity *= 2;
		}
		const SKDLength remaining = capacity - length;
		transferred = 0;
		status = skd_file_read(filesystem, file, length, data + length, remaining, &transferred);
		if (status != SKD_STATUS_OK) {
			goto L_free;
		}
		length += (SKDLength)transferred;
	} while (transferred != 0);
	if (length == 0) {
		goto L_free;
	}
	grown = (SKDUint8*)skd_realloc(ctx, allocator, data, capacity, length, 16);
	if (!grown) {
		status = SKD_STATUS_OOM;
		goto L_free;
	}
	*contents = skd_string_make(grown, length);
	goto L_close;
L_free:
	skd_free(allocator, data, capacity, 16);
L_close:
	closed = skd_file_close(filesystem, file);
	return status == SKD_STATUS_OK ? closed : status;
}

SKDStatus skd_file_abspath(const SKDFilesystem* filesystem, SKDString path,
                           const SKDAllocator* allocator, SKDString* result)
{
	return filesystem->abspath(filesystem->udata, path, allocator, result);
}
