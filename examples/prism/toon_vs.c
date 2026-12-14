/* Toon shading, vertex half: like `lit_vs.c`, but only passes what
 * banded fragment lighting needs — normal and world position.
 *
 *   make      # compiles to build/toon_vs.sll (and toon_fs.sll)
 */
#include <prism.h>

struct VSIn {
    [[prism::semantic(POSITION)]] float4 pos;
    [[prism::semantic(NORMAL)]] float3 normal;
};

struct VSOut {
    [[prism::semantic(POSITION)]] float4 pos;
    [[prism::semantic(NORMAL)]] float3 normal;
    [[prism::semantic(TEXCOORD0)]] float3 world;
};

float4x4 mvp [[prism::uniform]];
float4x4 model [[prism::uniform]];

[[prism::vertex]]
struct VSOut toon_vs(struct VSIn i) {
    struct VSOut o;
    float4 world4 = mul4x4(model, i.pos);
    float4 dir4 = splat4(0.0f);
    dir4.xyz = i.normal;
    float4 normal4 = mul4x4(model, dir4);
    o.pos = mul4x4(mvp, i.pos);
    o.normal = normal4.xyz;
    o.world = world4.xyz;
    return o;
}
