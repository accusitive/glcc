/* Fragment half of `toon_vs.c`: three-band cel lighting (shadow /
 * mid / lit via two thresholds) plus a fresnel rim term, over a
 * two-tone skin/flat albedo choice by band.
 */
#include <prism.h>

struct FSIn {
    [[prism::semantic(NORMAL)]] float3 normal;
    [[prism::semantic(TEXCOORD0)]] float3 world;
};

struct FSOut {
    [[prism::semantic(COLOR0)]] float4 color;
};

float4 light_dir [[prism::uniform]];
float4 cam_pos [[prism::uniform]];
float4 albedo [[prism::uniform]];
float4 shade [[prism::uniform]];      /* shadow-band tint */
float4 rim_color [[prism::uniform]];

[[prism::fragment]]
struct FSOut toon_fs(struct FSIn i) {
    struct FSOut o;
    float3 n = normalize3(i.normal);
    float3 l = normalize3(light_dir.xyz);
    float3 v = normalize3(cam_pos.xyz - i.world);
    float ndl = dot3(n, l);
    float4 col = shade;
    if (ndl > 0.65f) {
        col = albedo * splat4(1.15f);
    } else if (ndl > 0.15f) {
        col = albedo;
    }
    float rim = 1.0f - max(dot3(n, v), 0.0f);
    float rim2 = rim * rim;
    o.color = col + rim_color * splat4(rim2 * 0.8f);
    return o;
}
