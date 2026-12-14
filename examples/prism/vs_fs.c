/* Fragment half of `vs.c`: the lambert diffuse term the vertex
 * stage computed, modulated by the interpolated uv (a soft radial
 * falloff) so the pair renders as a shaded disc.
 *
 *   make      # compiles to build/vs_fs.sll
 */
#include <prism.h>

struct FSIn {
    [[prism::semantic(COLOR0)]] float4 diffuse;
    [[prism::semantic(TEXCOORD0)]] float2 uv;
};

struct FSOut {
    [[prism::semantic(COLOR0)]] float4 color;
};

[[prism::fragment]]
struct FSOut vs_fs(struct FSIn i) {
    struct FSOut o;
    float2 c = i.uv - splat2(0.5f);
    float fall = saturate_f(1.0f - length2(c));
    o.color = i.diffuse * splat4(0.35f + 0.65f * fall);
    return o;
}
