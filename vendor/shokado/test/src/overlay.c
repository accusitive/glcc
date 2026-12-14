#include "overlay.h"

#include <skd_system.h>

#define OVERLAY_COLUMNS 82
#define OVERLAY_ROWS    6

void overlay_init(Overlay* overlay, Suite* suite) {
	static const SKDIRBinding TEXT = { 0, SKD_IR_BIND_CONSTANT, 0 };
	static const SKDIRBinding GLYPHS = { 0, SKD_IR_BIND_TEXTURE, 0 };
	const SKDLength size = (SKDLength)OVERLAY_WIDTH * OVERLAY_HEIGHT;
	suite_modules_init(&overlay->modules, &suite->host.context);
	overlay->glyphs = skd_string_make(SKD_NULLPTR, 0);
	overlay->status = suite_load(suite, &overlay->modules, SKD_STRING(OVERLAY_PATH "/overlay.sbc"));
	if (overlay->status == SKD_STATUS_OK) {
		const SKDString path = SKD_STRING(OVERLAY_PATH "/glyphs.bin");
		const SKDFilesystem* const filesystem = suite->host.system.filesystem;
		overlay->status = skd_file_load(SKD_NULLPTR, filesystem, path, &suite->host.heap,
			&overlay->glyphs);
	}
	if (overlay->status == SKD_STATUS_OK && skd_string_length(overlay->glyphs) != size) {
		overlay->status = SKD_STATUS_INVALID;
		const SKDString folder = SKD_STRING(OVERLAY_PATH);
		const SKDLength bytes = skd_string_length(overlay->glyphs);
		(void)suite_fail(suite, "{}/glyphs.bin holds {} bytes and not {}", folder, bytes, size);
	}
	const SKDIRBindCounts counts = skd_ir_bind_counts(&overlay->modules.linked);
	const RHIBinding text = {
		0, (SKDUint32)skd_ir_bind_slot(counts, TEXT), RHI_KIND_CONSTANT, RHI_FILTER_NEAREST
	};
	const RHIBinding glyphs = {
		0, (SKDUint32)skd_ir_bind_slot(counts, GLYPHS), RHI_KIND_SAMPLED, RHI_FILTER_LINEAR
	};
	overlay->bindings[0] = text;
	overlay->bindings[1] = glyphs;
}

void overlay_fini(Overlay* overlay, Suite* suite) {
	const SKDString glyphs = overlay->glyphs;
	skd_free(&suite->host.heap, skd_slice_data(glyphs), skd_string_length(glyphs), 16);
	suite_modules_fini(&overlay->modules);
}

RHIProgram overlay_program(Overlay* overlay, Suite* suite, const RHI* rhi, RHIDevice* device,
                           RHILanguage language, SKDString target)
{
	RHIShader shaders[2] = {
		{ RHI_STAGE_VERTEX, language, { SKD_NULLPTR, 0 }, SKD_STRING_INIT("glyph"), 0 },
		{ RHI_STAGE_FRAGMENT, language, { SKD_NULLPTR, 0 }, SKD_STRING_INIT("ink"), 0 }
	};
	for (SKDLength i = 0; i < 2; i++) {
		if (overlay->status != SKD_STATUS_OK
		 || suite_generate(suite, &overlay->modules.linked, target, shaders[i].entry,
		                   &rhi->options, &shaders[i].code) != SKD_STATUS_OK)
		{
			return 0;
		}
	}
	return rhi->create_program(device, shaders, 2, overlay->bindings, 2);
}

RHITexture overlay_texture(const Overlay* overlay, const RHI* rhi, RHIDevice* device) {
	const SKDUint8* const pixels = skd_slice_data(overlay->glyphs);
	return overlay->status == SKD_STATUS_OK
		? rhi->create_texture(device, RHI_FORMAT_R8, RHI_VIEW_TYPE_2D, OVERLAY_WIDTH, OVERLAY_HEIGHT, 1,
			1, pixels)
		: 0;
}

SKDLength overlay_text(OverlayText* text, SKDUint32 width, SKDUint32 height, SKDString lines) {
	SKDLength count = 0;
	SKDUint32 column = 0;
	SKDUint32 row = 0;
	skd_memory_fill(text, 0, sizeof *text);
	text->resolution[0] = (SKDFloat32)width;
	text->resolution[1] = (SKDFloat32)height;
	for (SKDLength n = skd_string_length(lines), i = 0; i < n && count < OVERLAY_CELLS; i++) {
		const SKDUint8 c = skd_slice_load(lines, i);
		SKDLength word = 0;
		while (c == ' ' && i + word + 1 < n && skd_slice_load(lines, i + word + 1) != ' '
		    && skd_slice_load(lines, i + word + 1) != '\n')
		{
			word++;
		}
		const SKDBool wraps = c == ' ' && column + 1 + word > OVERLAY_COLUMNS;
		if (c == '\n' || wraps || column == OVERLAY_COLUMNS) {
			column = 0;
			row++;
		}
		if (row == OVERLAY_ROWS) {
			break;
		} else if (c != '\n' && !wraps) {
			text->cells[count++] = (c >= 32 && c < 127 ? c : '?') | column++ << 8 | row << 16;
		}
	}
	return count;
}
