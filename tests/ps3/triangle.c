/* Minimal GCM triangle, compiled with glcc (no Sony compiler).
 *
 * The SDK headers' inline command functions use PPC inline asm
 * (cntlzw in SetSurface), which glcc's PPC64 backend does not
 * support yet, so this file declares the out-of-line libgcm_cmd /
 * libgcm_sys symbols directly. Struct layouts and signatures are
 * copied from the SDK headers (cell/gcm/gcm_struct.h,
 * gcm_prototypes_sub.h, sysutil/sysutil_sysparam.h); the shader
 * binaries were produced by sce-cgc (-profile sce_vp_rsx /
 * sce_fp_rsx) from a passthrough POSITION vertex shader and a
 * constant-orange fragment shader; see tri_shaders.h.
 */
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef unsigned long uintptr_t;

void *memalign(unsigned long alignment, unsigned long size);

typedef void *CGprogram;
typedef void *CGparameter;

typedef struct CellGcmConfig {
    void *localAddress;
    void *ioAddress;
    uint32_t localSize;
    uint32_t ioSize;
    uint32_t memoryFrequency;
    uint32_t coreFrequency;
} CellGcmConfig;

typedef struct CellGcmSurface {
    uint8_t type;
    uint8_t antialias;
    uint8_t colorFormat;
    uint8_t colorTarget;
    uint8_t colorLocation[4];
    uint32_t colorOffset[4];
    uint32_t colorPitch[4];
    uint8_t depthFormat;
    uint8_t depthLocation;
    uint8_t _padding[2];
    uint32_t depthOffset;
    uint32_t depthPitch;
    uint16_t width;
    uint16_t height;
    uint16_t x;
    uint16_t y;
} CellGcmSurface;

typedef struct CellVideoOutDisplayMode {
    uint8_t resolutionId;
    uint8_t scanMode;
    uint8_t conversion;
    uint8_t aspect;
    uint8_t reserved[2];
    uint16_t refreshRates;
} CellVideoOutDisplayMode;

typedef struct CellVideoOutState {
    uint8_t state;
    uint8_t colorSpace;
    uint8_t reserved[6];
    CellVideoOutDisplayMode displayMode;
} CellVideoOutState;

typedef struct CellVideoOutResolution {
    uint16_t width;
    uint16_t height;
} CellVideoOutResolution;

typedef struct CellVideoOutConfiguration {
    uint8_t resolutionId;
    uint8_t format;
    uint8_t aspect;
    uint8_t reserved[9];
    uint32_t pitch;
} CellVideoOutConfiguration;

/* libgcm_cmd.a / libgcm_sys_stub.a / libsysutil_stub.a */
int32_t cellGcmInit(uint32_t cmdSize, uint32_t ioSize, const void *ioAddress);
int32_t cellGcmAddressToOffset(const void *address, uint32_t *offset);
void cellGcmGetConfiguration(CellGcmConfig *config);
int32_t cellGcmSetDisplayBuffer(uint8_t id, uint32_t offset, uint32_t pitch, uint32_t width, uint32_t height);
void cellGcmSetFlipMode(uint32_t mode);
uint32_t cellGcmGetFlipStatus(void);
void cellGcmResetFlipStatus(void);

/* The libgcm_cmd.a command functions are the SDK's internal
 * context-taking forms; the public C API wrappers (header-inline
 * in the SDK) pass *gCellGcmCurrentContext first. Mirror them. */
typedef struct CellGcmContextData Ctx;
extern struct CellGcmContextData *gCellGcmCurrentContext;
void gcm_flush_i(Ctx *) __asm__("cellGcmFlush");
void gcm_set_wait_flip_i(Ctx *) __asm__("cellGcmSetWaitFlip");
void gcm_set_surface_i(Ctx *, const CellGcmSurface *) __asm__("cellGcmSetSurface");
void gcm_set_color_mask_i(Ctx *, uint32_t) __asm__("cellGcmSetColorMask");
void gcm_set_color_mask_mrt_i(Ctx *, uint32_t) __asm__("cellGcmSetColorMaskMrt");
void gcm_set_viewport_i(Ctx *, uint16_t, uint16_t, uint16_t, uint16_t, float, float, const float[4], const float[4]) __asm__("cellGcmSetViewport");
void gcm_set_clear_color_i(Ctx *, uint32_t) __asm__("cellGcmSetClearColor");
void gcm_set_clear_surface_i(Ctx *, uint32_t) __asm__("cellGcmSetClearSurface");
void gcm_set_depth_test_enable_i(Ctx *, uint32_t) __asm__("cellGcmSetDepthTestEnable");
void gcm_set_depth_func_i(Ctx *, uint32_t) __asm__("cellGcmSetDepthFunc");
void gcm_set_depth_mask_i(Ctx *, uint32_t) __asm__("cellGcmSetDepthMask");
void gcm_set_cull_face_enable_i(Ctx *, uint32_t) __asm__("cellGcmSetCullFaceEnable");
void gcm_set_scissor_i(Ctx *, uint16_t, uint16_t, uint16_t, uint16_t) __asm__("cellGcmSetScissor");
void gcm_set_blend_enable_i(Ctx *, uint32_t) __asm__("cellGcmSetBlendEnable");
void gcm_set_vertex_program_i(Ctx *, CGprogram, const void *) __asm__("cellGcmSetVertexProgram");
void gcm_set_fragment_program_i(Ctx *, CGprogram, uint32_t) __asm__("cellGcmSetFragmentProgram");
void gcm_set_vertex_data_array_i(Ctx *, uint8_t, uint16_t, uint8_t, uint8_t, uint8_t, uint8_t, uint32_t) __asm__("cellGcmSetVertexDataArray");
void gcm_set_draw_arrays_i(Ctx *, uint8_t, uint32_t, uint32_t) __asm__("cellGcmSetDrawArrays");
int32_t gcm_set_flip_i(Ctx *, uint8_t) __asm__("cellGcmSetFlip");

static void cellGcmFlush(void) { gcm_flush_i(gCellGcmCurrentContext); }
static void cellGcmSetWaitFlip(void) { gcm_set_wait_flip_i(gCellGcmCurrentContext); }
static void cellGcmSetSurface(const CellGcmSurface *s) { gcm_set_surface_i(gCellGcmCurrentContext, s); }
static void cellGcmSetColorMask(uint32_t m) { gcm_set_color_mask_i(gCellGcmCurrentContext, m); }
static void cellGcmSetColorMaskMrt(uint32_t m) { gcm_set_color_mask_mrt_i(gCellGcmCurrentContext, m); }
static void cellGcmSetViewport(uint16_t x, uint16_t y, uint16_t w, uint16_t h, float mn, float mx, const float *sc, const float *off) { gcm_set_viewport_i(gCellGcmCurrentContext, x, y, w, h, mn, mx, sc, off); }
static void cellGcmSetClearColor(uint32_t c) { gcm_set_clear_color_i(gCellGcmCurrentContext, c); }
static void cellGcmSetClearSurface(uint32_t m) { gcm_set_clear_surface_i(gCellGcmCurrentContext, m); }
static void cellGcmSetDepthTestEnable(uint32_t e) { gcm_set_depth_test_enable_i(gCellGcmCurrentContext, e); }
static void cellGcmSetDepthFunc(uint32_t z) { gcm_set_depth_func_i(gCellGcmCurrentContext, z); }
static void cellGcmSetDepthMask(uint32_t e) { gcm_set_depth_mask_i(gCellGcmCurrentContext, e); }
static void cellGcmSetCullFaceEnable(uint32_t e) { gcm_set_cull_face_enable_i(gCellGcmCurrentContext, e); }
static void cellGcmSetScissor(uint16_t x, uint16_t y, uint16_t w, uint16_t h) { gcm_set_scissor_i(gCellGcmCurrentContext, x, y, w, h); }
static void cellGcmSetBlendEnable(uint32_t e) { gcm_set_blend_enable_i(gCellGcmCurrentContext, e); }
static void cellGcmSetVertexProgram(CGprogram p, const void *u) { gcm_set_vertex_program_i(gCellGcmCurrentContext, p, u); }
static void cellGcmSetFragmentProgram(CGprogram p, uint32_t o) { gcm_set_fragment_program_i(gCellGcmCurrentContext, p, o); }
static void cellGcmSetVertexDataArray(uint8_t ix, uint16_t fr, uint8_t st, uint8_t sz, uint8_t ty, uint8_t loc, uint32_t off) { gcm_set_vertex_data_array_i(gCellGcmCurrentContext, ix, fr, st, sz, ty, loc, off); }
static void cellGcmSetDrawArrays(uint8_t mode, uint32_t first, uint32_t count) { gcm_set_draw_arrays_i(gCellGcmCurrentContext, mode, first, count); }
static int32_t cellGcmSetFlip(uint8_t id) { return gcm_set_flip_i(gCellGcmCurrentContext, id); }
void cellGcmCgInitProgram(CGprogram prog);
void cellGcmCgGetUCode(CGprogram prog, void **pUCode, uint32_t *pUCodeSize);
CGparameter cellGcmCgGetNamedParameter(CGprogram prog, const char *name);
uint32_t cellGcmCgGetParameterResource(CGprogram prog, CGparameter param);
struct CellGcmContextData {
    uint32_t *begin;
    uint32_t *end;
    uint32_t *current;
    void *callback;
};
extern struct CellGcmContextData *gCellGcmCurrentContext;
int cellVideoOutGetState(uint32_t videoOut, uint32_t deviceIndex, CellVideoOutState *state);
int cellVideoOutGetResolution(uint32_t resolutionId, CellVideoOutResolution *resolution);
int cellVideoOutConfigure(uint32_t videoOut, CellVideoOutConfiguration *config, void *option, uint32_t optionSize);

#include "tri_shaders.h"

#define CELL_GCM_FALSE 0u
#define CELL_GCM_TRUE 1u
#define CELL_GCM_LOCATION_LOCAL 0u
#define CELL_GCM_SURFACE_PITCH 1u
#define CELL_GCM_SURFACE_CENTER_1 0u
#define CELL_GCM_SURFACE_A8R8G8B8 8u
#define CELL_GCM_SURFACE_Z24S8 2u
#define CELL_GCM_PRIMITIVE_TRIANGLES 5u
#define CELL_GCM_VERTEX_F 2u
#define CELL_GCM_CLEAR_Z (1u << 0)
#define CELL_GCM_CLEAR_R (1u << 4)
#define CELL_GCM_CLEAR_G (1u << 5)
#define CELL_GCM_CLEAR_B (1u << 6)
#define CELL_GCM_CLEAR_A (1u << 7)
#define CELL_GCM_COLOR_MASK_B (1u << 0)
#define CELL_GCM_COLOR_MASK_G (1u << 8)
#define CELL_GCM_COLOR_MASK_R (1u << 16)
#define CELL_GCM_COLOR_MASK_A (1u << 24)
#define CELL_GCM_LESS 0x0201u
#define CELL_GCM_DISPLAY_VSYNC 2u
#define CG_ATTR0 2113u

static uint32_t displayWidth, displayHeight, colorPitch, depthPitch;
static uint32_t colorOffset[2], depthOffset;
static uintptr_t local_base, local_cursor;
static uint32_t frameIndex;
static CGprogram vs_prog, fs_prog;
static void *vs_ucode;
static uint32_t fs_offset, vertex_offset;
static uint8_t attrib_index;

static void *local_align(uint32_t align, uint32_t size) {
    uintptr_t p = (local_cursor + align - 1) & ~(uintptr_t)(align - 1);
    local_cursor = p + size;
    return (void *)p;
}

static void set_surface(uint32_t index) {
    CellGcmSurface sf;
    memset(&sf, 0, sizeof(sf));
    sf.colorFormat = CELL_GCM_SURFACE_A8R8G8B8;
    sf.colorTarget = 1; /* CELL_GCM_SURFACE_TARGET_0 */
    sf.colorLocation[0] = CELL_GCM_LOCATION_LOCAL;
    sf.colorLocation[1] = CELL_GCM_LOCATION_LOCAL;
    sf.colorLocation[2] = CELL_GCM_LOCATION_LOCAL;
    sf.colorLocation[3] = CELL_GCM_LOCATION_LOCAL;
    sf.colorOffset[0] = colorOffset[index];
    sf.colorOffset[1] = 0; sf.colorOffset[2] = 0; sf.colorOffset[3] = 0;
    sf.colorPitch[0] = colorPitch;
    sf.colorPitch[1] = 64; sf.colorPitch[2] = 64; sf.colorPitch[3] = 64;
    sf.depthFormat = CELL_GCM_SURFACE_Z24S8;
    sf.depthLocation = CELL_GCM_LOCATION_LOCAL;
    sf.depthOffset = depthOffset;
    sf.depthPitch = depthPitch;
    sf.type = CELL_GCM_SURFACE_PITCH;
    sf.antialias = CELL_GCM_SURFACE_CENTER_1;
    sf.width = (uint16_t)displayWidth;
    sf.height = (uint16_t)displayHeight;
    sf.x = 0; sf.y = 0;
    cellGcmSetSurface(&sf);
}

static void set_draw_env(void) {
    float scale[4], offset[4];
    cellGcmSetColorMask(CELL_GCM_COLOR_MASK_B | CELL_GCM_COLOR_MASK_G |
                        CELL_GCM_COLOR_MASK_R | CELL_GCM_COLOR_MASK_A);
    cellGcmSetColorMaskMrt(0);
    scale[0] = (float)displayWidth * 0.5f;
    scale[1] = (float)displayHeight * -0.5f;
    scale[2] = 0.5f;
    scale[3] = 0.0f;
    offset[0] = scale[0];
    offset[1] = (float)displayHeight * 0.5f;
    offset[2] = 0.5f;
    offset[3] = 0.0f;
    cellGcmSetViewport(0, 0, (uint16_t)displayWidth, (uint16_t)displayHeight,
                       0.0f, 1.0f, scale, offset);
    /* clear color ARGB word: orange-ish dark background 0xFF102040 */
    cellGcmSetClearColor(0xFF102040u);
    cellGcmSetDepthTestEnable(CELL_GCM_TRUE);
    cellGcmSetDepthFunc(CELL_GCM_LESS);
    cellGcmSetDepthMask(CELL_GCM_TRUE);
    cellGcmSetCullFaceEnable(CELL_GCM_FALSE);
    cellGcmSetScissor(0, 0, (uint16_t)displayWidth, (uint16_t)displayHeight);
}

static void bind_and_draw(void) {
    cellGcmSetVertexProgram(vs_prog, vs_ucode);
    cellGcmSetVertexDataArray(attrib_index, 0, 16, 4, CELL_GCM_VERTEX_F,
                              CELL_GCM_LOCATION_LOCAL, vertex_offset);
    cellGcmSetFragmentProgram(fs_prog, fs_offset);
    cellGcmSetBlendEnable(CELL_GCM_FALSE);
    cellGcmSetClearSurface(CELL_GCM_CLEAR_Z | CELL_GCM_CLEAR_R |
                           CELL_GCM_CLEAR_G | CELL_GCM_CLEAR_B | CELL_GCM_CLEAR_A);
    cellGcmSetDrawArrays(CELL_GCM_PRIMITIVE_TRIANGLES, 0, 3);
}

static void wait_flip_done(void) {
    unsigned long spins = 0;
    uint32_t st = cellGcmGetFlipStatus();
    while (st != 0) {
        if (++spins > 3000000ul) {
            printf("triangle: flip wait timeout after %lu polls (status=%u)\n", spins, (unsigned)st);
            break;
        }
        st = cellGcmGetFlipStatus();
    }
    cellGcmResetFlipStatus();
}

int main(void) {
    void *host = memalign(1024 * 1024, 1 * 1024 * 1024);
    int r = cellGcmInit(0x10000, 1 * 1024 * 1024, host);
    printf("triangle: cellGcmInit=%d host=%p\n", r, host);
    if (r != 0 || !host) return 1;

    CellGcmConfig config;
    cellGcmGetConfiguration(&config);
    local_base = (uintptr_t)config.localAddress;
    local_cursor = local_base;
    printf("triangle: local=%p size=%u\n", config.localAddress, (unsigned)config.localSize);

    CellVideoOutState vstate;
    CellVideoOutResolution res;
    memset(&vstate, 0, sizeof(vstate));
    memset(&res, 0, sizeof(res));
    cellVideoOutGetState(0, 0, &vstate);
    cellVideoOutGetResolution(vstate.displayMode.resolutionId, &res);
    displayWidth = res.width ? res.width : 1280;
    displayHeight = res.height ? res.height : 720;
    colorPitch = displayWidth * 4;
    depthPitch = displayWidth * 4;
    printf("triangle: video %ux%u resId=%u\n", (unsigned)displayWidth,
           (unsigned)displayHeight, vstate.displayMode.resolutionId);

    CellVideoOutConfiguration vcfg;
    memset(&vcfg, 0, sizeof(vcfg));
    vcfg.resolutionId = vstate.displayMode.resolutionId;
    vcfg.format = 0; /* X8R8G8B8 */
    vcfg.pitch = colorPitch;
    printf("triangle: VideoOutConfigure=%d\n", cellVideoOutConfigure(0, &vcfg, 0, 0));
    cellGcmSetFlipMode(CELL_GCM_DISPLAY_VSYNC);

    uint32_t color_size = colorPitch * displayHeight;
    uint32_t depth_size = depthPitch * displayHeight;
    for (int i = 0; i < 2; i++) {
        void *addr = local_align(64, color_size);
        int32_t ro = cellGcmAddressToOffset(addr, &colorOffset[i]);
        int32_t rd = cellGcmSetDisplayBuffer((uint8_t)i, colorOffset[i], colorPitch,
                                displayWidth, displayHeight);
        printf("triangle: buf%d addr=%p off=0x%x AtoO=%d SetDB=%d\n", i, addr,
               (unsigned)colorOffset[i], (int)ro, (int)rd);
    }
    {
        void *daddr = local_align(64, depth_size);
        cellGcmAddressToOffset(daddr, &depthOffset);
    }

    /* Vertex buffer: three float4 positions, apex up. */
    static const float verts[12] = {
        -0.5f, -0.5f, 0.0f, 1.0f,
         0.5f, -0.5f, 0.0f, 1.0f,
         0.0f,  0.5f, 0.0f, 1.0f,
    };
    float *vbuf = (float *)local_align(128, sizeof(verts));
    memcpy(vbuf, verts, sizeof(verts));
    cellGcmAddressToOffset(vbuf, &vertex_offset);

    /* Programs. */
    vs_prog = (CGprogram)tri_vs_ucode;
    fs_prog = (CGprogram)tri_fs_ucode;
    cellGcmCgInitProgram(vs_prog);
    cellGcmCgInitProgram(fs_prog);
    uint32_t vs_size = 0, fs_size = 0;
    cellGcmCgGetUCode(vs_prog, &vs_ucode, &vs_size);
    void *fs_ucode = 0;
    cellGcmCgGetUCode(fs_prog, &fs_ucode, &fs_size);
    printf("triangle: vs ucode=%p/%u fs ucode=%p/%u\n", vs_ucode,
           (unsigned)vs_size, fs_ucode, (unsigned)fs_size);
    void *fs_gpu = local_align(64, fs_size);
    memcpy(fs_gpu, fs_ucode, fs_size);
    cellGcmAddressToOffset(fs_gpu, &fs_offset);

    CGparameter pos = cellGcmCgGetNamedParameter(vs_prog, "position");
    if (pos) {
        attrib_index = (uint8_t)(cellGcmCgGetParameterResource(vs_prog, pos) - CG_ATTR0);
    } else {
        attrib_index = 0;
    }
    printf("triangle: attrib0=%u (param %p)\n", attrib_index, pos);

    frameIndex = 0;
    set_surface(frameIndex);
    int first = 1;
    unsigned frames = 0;
    for (;;) {
        set_draw_env();
        bind_and_draw();
        if (!first) {
            wait_flip_done();
        } else {
            cellGcmResetFlipStatus();
        }
        int32_t fr = cellGcmSetFlip((uint8_t)frameIndex);
        if (frames < 3) printf("triangle: frame %u SetFlip=%d\n", frames, (int)fr);
        if (fr == 0) {
            cellGcmFlush();
        }
        cellGcmSetWaitFlip();
        frameIndex = (frameIndex + 1) % 2;
        set_surface(frameIndex);
        first = 0;
        frames++;
        if ((frames % 60) == 0) printf("triangle: frame %u\n", frames);
    }
    return 0;
}
