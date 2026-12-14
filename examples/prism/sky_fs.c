/* A procedural sky: vertical gradient blended toward the horizon,
 * a sun disc with a soft halo, and a warm bias near the horizon line.
 * Screen-space only (uv in 0..1), no textures.
 *
 *   make      # compiles to build/sky_fs.sll
 */
#include <prism.h>

struct FSIn {
    [[prism::semantic(TEXCOORD0)]] float2 uv;
};

struct FSOut {
    [[prism::semantic(COLOR0)]] float4 color;
};

float4 zenith [[prism::uniform]];
float4 horizon [[prism::uniform]];
float4 sun_color [[prism::uniform]];
float2 sun_pos [[prism::uniform]];    /* in uv space */
float sun_soft [[prism::uniform]];    /* halo falloff width */

[[prism::fragment]]
struct FSOut sky_fs(struct FSIn i) {
    struct FSOut o;
    float t = saturate_f(i.uv.y);
    float4 col = lerp4(horizon, zenith, splat4(t));
    /* Warm glow hugging the horizon. */
    float glow = 1.0f - saturate_f(abs(i.uv.y - 0.5f) * 4.0f);
    col = col + sun_color * splat4(glow * glow * 0.18f);
    /* Sun disc + halo. */
    float2 aspect = splat2(1.77778f);
    aspect.y = 1.0f;
    float2 d = (i.uv - sun_pos) * aspect;
    float dist = length2(d);
    float disc = 1.0f - saturate_f((dist - 0.045f) * 220.0f);
    float halo = 1.0f - saturate_f(max(dist - 0.045f, 0.0f) / sun_soft);
    col = col + sun_color * splat4(halo * halo * 0.35f + disc);
    o.color = col;
    return o;
}
