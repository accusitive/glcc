/* A procedural checkerboard: cell indices from truncating casts,
 * parity from integer bit ops, and a soft edge where the fractional
 * position nears a cell border. No texture memory involved.
 *
 *   make      # compiles to build/checker_fs.sll
 */
#include <prism.h>

struct FSIn {
    [[prism::semantic(TEXCOORD0)]] float2 uv;
};

struct FSOut {
    [[prism::semantic(COLOR0)]] float4 color;
};

float4 color_a [[prism::uniform]];
float4 color_b [[prism::uniform]];
float cells [[prism::uniform]];       /* squares across the quad */

[[prism::fragment]]
struct FSOut checker_fs(struct FSIn i) {
    struct FSOut o;
    float2 g = i.uv * splat2(cells);
    int2 cell = (int2)g;
    int parity = (cell.x & 1) ^ (cell.y & 1);
    float2 f = g - (float2)cell;
    float edge = min(min(f.x, 1.0f - f.x), min(f.y, 1.0f - f.y));
    float line = saturate_f(edge * 14.0f);
    float4 base = color_b;
    if (parity == 0) { base = color_a; }
    o.color = base * splat4(0.55f + 0.45f * line);
    return o;
}
