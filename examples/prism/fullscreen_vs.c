/* Fullscreen-triangle vertex shader: positions arrive already in
 * clip space (one big triangle covering the screen); uv is derived
 * from the position. Used by the fragment-only examples (frag,
 * rings, sky, checker) when glhost.c renders them.
 */
#include <prism.h>

struct VSIn {
    [[prism::semantic(POSITION)]] float4 pos;
};

struct VSOut {
    [[prism::semantic(POSITION)]] float4 pos;
    [[prism::semantic(TEXCOORD0)]] float2 uv;
};

[[prism::vertex]]
struct VSOut fullscreen_vs(struct VSIn i) {
    struct VSOut o;
    o.pos = i.pos;
    o.uv = i.pos.xy * splat2(0.5f) + splat2(0.5f);
    return o;
}
