/* Fragment half of `wave_vs.c`: deep-to-shallow gradient by wave
 * height, with a foam band where the height crests.
 */
#include <prism.h>

struct FSIn {
    [[prism::semantic(TEXCOORD0)]] float2 uv;
    [[prism::semantic(TEXCOORD1)]] float height;
};

struct FSOut {
    [[prism::semantic(COLOR0)]] float4 color;
};

float4 deep [[prism::uniform]];
float4 shallow [[prism::uniform]];
float4 foam [[prism::uniform]];

[[prism::fragment]]
struct FSOut wave_fs(struct FSIn i) {
    struct FSOut o;
    float t = saturate_f(i.height * 0.5f + 0.5f);
    float4 col = lerp4(deep, shallow, splat4(t));
    float crest = saturate_f((i.height - 0.55f) * 6.0f);
    o.color = lerp4(col, foam, splat4(crest));
    return o;
}
