/* A lit 3D scene, vertex half: transform position by the
 * model-view-projection matrix, carry the (model-space) normal and
 * world position to the fragment stage for per-pixel lighting.
 * Normals are transformed with a w=0 direction vector, so the
 * translation column drops out.
 *
 *   make      # compiles to build/lit_vs.sll (and lit_fs.sll)
 */
#include <prism.h>

struct VSIn {
    [[prism::semantic(POSITION)]] float4 pos;
    [[prism::semantic(NORMAL)]] float3 normal;
    [[prism::semantic(TEXCOORD0)]] float2 uv;
};

struct VSOut {
    [[prism::semantic(POSITION)]] float4 pos;
    [[prism::semantic(NORMAL)]] float3 normal;
    [[prism::semantic(TEXCOORD0)]] float2 uv;
    [[prism::semantic(TEXCOORD1)]] float3 world;
};

float4x4 mvp [[prism::uniform]];
float4x4 model [[prism::uniform]];

[[prism::vertex]]
struct VSOut lit_vs(struct VSIn i) {
    struct VSOut o;
    float4 world4 = mul4x4(model, i.pos);
    float4 dir4 = splat4(0.0f);
    dir4.xyz = i.normal;
    float4 normal4 = mul4x4(model, dir4);
    o.pos = mul4x4(mvp, i.pos);
    o.normal = normal4.xyz;
    o.uv = i.uv;
    o.world = world4.xyz;
    return o;
}
