/* Fragment half of `lit_vs.c`: Lambert diffuse from a directional
 * light plus a Blinn-style specular highlight (half-vector squared,
 * no pow needed), over a diffuse texture.
 */
#include <prism.h>

struct FSIn {
    [[prism::semantic(NORMAL)]] float3 normal;
    [[prism::semantic(TEXCOORD0)]] float2 uv;
    [[prism::semantic(TEXCOORD1)]] float3 world;
};

struct FSOut {
    [[prism::semantic(COLOR0)]] float4 color;
};

sampler2D diffuse;
float4 light_dir [[prism::uniform]];   /* direction TO the light, xyz */
float4 light_color [[prism::uniform]];
float4 cam_pos [[prism::uniform]];
float4 ambient [[prism::uniform]];

[[prism::fragment]]
struct FSOut lit_fs(struct FSIn i) {
    struct FSOut o;
    float3 n = normalize3(i.normal);
    float3 l = normalize3(light_dir.xyz);
    float3 v = normalize3(cam_pos.xyz - i.world);
    float ndl = max(dot3(n, l), 0.0f);
    float3 h = normalize3(l + v);
    float ndh = max(dot3(n, h), 0.0f);
    float spec = ndh * ndh;
    float4 base = tex2D(diffuse, i.uv);
    o.color = base * (ambient + light_color * splat4(ndl)) + light_color * splat4(spec * 0.25f);
    return o;
}
