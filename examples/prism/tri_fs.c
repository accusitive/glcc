/* Fragment half of `tri_vs.c`: the interpolated vertex color, tinted
 * by a uniform. Pair with build/tri_vs.sbc at draw time.
 */
#include <prism.h>

struct FSIn {
    [[prism::semantic(COLOR0)]] float4 color;
};

struct FSOut {
    [[prism::semantic(COLOR0)]] float4 color;
};

float4 tint [[prism::uniform]];

[[prism::fragment]]
struct FSOut tri_fs(struct FSIn i) {
    struct FSOut o;
    o.color = i.color * tint;
    return o;
}
