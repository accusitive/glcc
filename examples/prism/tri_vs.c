/* The smallest useful shader pair: a single triangle whose vertices
 * carry a color attribute, interpolated across the face. The vertex
 * stage is a pure passthrough (positions arrive in clip space); the
 * fragment stage multiplies by a uniform tint.
 *
 *   make      # compiles to build/tri_vs.sll (and tri_fs.sll)
 */
#include <prism.h>

struct VSIn {
    [[prism::semantic(POSITION)]] float4 pos;
    [[prism::semantic(COLOR0)]] float4 color;
};

struct VSOut {
    [[prism::semantic(POSITION)]] float4 pos;
    [[prism::semantic(COLOR0)]] float4 color;
};

[[prism::vertex]]
struct VSOut tri_vs(struct VSIn i) {
    struct VSOut o;
    o.pos = i.pos;
    o.color = i.color;
    return o;
}
