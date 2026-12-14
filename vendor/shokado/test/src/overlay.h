#ifndef BTO_TEST_OVERLAY_H
#define BTO_TEST_OVERLAY_H

#include "cmd.h"
#include "rhi.h"

#define OVERLAY_CELLS  256
#define OVERLAY_WIDTH  512
#define OVERLAY_HEIGHT 288

typedef struct Overlay     Overlay;
typedef struct OverlayText OverlayText;

struct Overlay {
	SuiteModules modules;
	SKDString    glyphs;
	SKDStatus    status;
	RHIBinding   bindings[2];
};

struct OverlayText {
	SKDFloat32 resolution[2];
	SKDUint32  pad[2];
	SKDUint32  cells[OVERLAY_CELLS];
};

void overlay_init(Overlay* overlay, Suite* suite);
void overlay_fini(Overlay* overlay, Suite* suite);
RHIProgram overlay_program(Overlay* overlay, Suite* suite, const RHI* rhi, RHIDevice* device,
                           RHILanguage language, SKDString target);
RHITexture overlay_texture(const Overlay* overlay, const RHI* rhi, RHIDevice* device);
SKDLength overlay_text(OverlayText* text, SKDUint32 width, SKDUint32 height, SKDString lines);

#endif
