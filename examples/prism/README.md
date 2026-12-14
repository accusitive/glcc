# Prism shader examples

Thirteen shader stages compiled with the prism dialect: `glcc -fprism
--emit-shokado` turns each into shokado IR text (`.sll`),
`--emit-sbc` into the shokado bytecode image (`.sbc`, consumable
by the vendored shokado tools under `vendor/shokado`), and
`--emit-spirv` into a SPIR-V module through shokado's own SPIR-V
generator, all under `build/`. There is no executable to run;
`make show` builds everything and prints the shokado IR, and
`make check` runs `spirv-val` over the modules when it is
installed.

| shader | what it shows |
|---|---|
| `vs.c` | vertex stage: MVP transform, Lambert term from a helper function, matrix and vector uniforms |
| `frag.c` | fragment stage: tex2D over a loop-carried detail accumulation, `lerp4`, scalar uniforms |
| `rings.c` | control flow: early return, a do-while with break and continue, `saturate_f`/`length2`/`lerp4` helpers |
| `tri_vs.c` + `tri_fs.c` | the minimal pair: passthrough triangle with a per-vertex color attribute, uniform tint |
| `lit_vs.c` + `lit_fs.c` | a lit 3D scene: model/mvp transforms, Lambert + half-vector specular over a texture |
| `sky_fs.c` | procedural sky: gradient, horizon glow, sun disc and halo (no textures) |
| `checker_fs.c` | procedural checkerboard: truncating casts, integer parity, edge softening |
| `wave_vs.c` + `wave_fs.c` | vertex displacement by a fractional-part triangle wave; height-graded foam coloring |
| `toon_vs.c` + `toon_fs.c` | cel shading: three-band quantized lighting plus a fresnel rim |

`make` builds the shokado IR, bytecode, and SPIR-V artifacts,
`make show` prints the IR, `make check` validates the SPIR-V when
`spirv-val` is available, and `make clean` removes `build/`.
