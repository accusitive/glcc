/* Vertex-wave displacement: a triangle wave (built from a
 * fractional part, since prism has no sin) travels across the
 * surface with `time`, lifting vertices along Y. The wave height
 * rides TEXCOORD1 to the fragment stage for coloring.
 *
 *   make      # compiles to build/wave_vs.sll (and wave_fs.sll)
 */
#include <prism.h>

struct VSIn {
    [[prism::semantic(POSITION)]] float4 pos;
    [[prism::semantic(TEXCOORD0)]] float2 uv;
};

struct VSOut {
    [[prism::semantic(POSITION)]] float4 pos;
    [[prism::semantic(TEXCOORD0)]] float2 uv;
    [[prism::semantic(TEXCOORD1)]] float height;
};

float4x4 mvp [[prism::uniform]];
float time [[prism::uniform]];
float amp [[prism::uniform]];

/* Triangle wave in [-1, 1] with period 1, from the fractional part:
 * rises on [0, .5), falls on [.5, 1). */
static float tri(float x) {
    float u = x - (float)(int)x;
    if (u < 0.0f) { u = u + 1.0f; }
    float a = u * 2.0f - 1.0f;
    if (a < 0.0f) { a = -a; }
    return 1.0f - a * 2.0f;
}

static float wave_height(float2 uv) {
    float a = tri(uv.x * 3.0f + time * 0.35f);
    float b = tri(uv.y * 2.0f - time * 0.22f);
    return (a + b) * 0.5f;
}

[[prism::vertex]]
struct VSOut wave_vs(struct VSIn i) {
    struct VSOut o;
    float h = wave_height(i.uv);
    float4 p = i.pos;
    p.y = p.y + h * amp;
    o.pos = mul4x4(mvp, p);
    o.uv = i.uv;
    o.height = h;
    return o;
}
