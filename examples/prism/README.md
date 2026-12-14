# Prism shader examples

Thirteen shader stages compiled with the prism dialect: `glcc -fprism
--emit-shokado` turns each into shokado IR text (`.sll`),
`--emit-sbc` into the shokado bytecode image (`.sbc`, consumable
by the vendored shokado tools under `vendor/shokado`), and
`--emit-spirv` into a SPIR-V module through shokado's own SPIR-V
generator, all under `build/`. `make show` builds everything and
prints the shokado IR, and `make check` runs `spirv-val` over the
modules when it is installed.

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

The shader pairs above also build as **runnable executables**
(`build/vs`, `build/frag`, `build/rings`, `build/tri`, `build/lit`,
`build/sky`, `build/checker`, `build/wave`, `build/toon`, from
`glhost.c`): each loads its `.sbc` modules, generates GL-flavored
SPIR-V in-process via the vendored shokado library, renders
offscreen with OpenGL (`ARB_gl_spirv`), and writes
`build/<scene>.ppm` plus an ASCII preview. `make run` builds and
runs them all. Requirements: EGL + a GL 4.5 driver with
`GL_ARB_gl_spirv` (Mesa llvmpipe works, surfaceless); under WSL2
use `LIBGL_ALWAYS_SOFTWARE=1 make run`. Geometry, uniform values,
and procedural textures live in `glhost.c`'s scene table; note
prism's `mul4x4` computes `dot(column_i, v)` per component, so the
host uploads matrices transposed to compensate.

**Windowed mode:** `./build/<scene> --window` (or `make run-window`)
opens an X11 window (EGL window surface) and animates the scene —
wave time advances, lit/toon cubes rotate; `S` snapshots a PPM,
`Q`/`Esc`/close quits. Needs a display (`DISPLAY`; WSLg provides
`:0` under WSL2, where `LIBGL_ALWAYS_SOFTWARE=1` is the safe
setting) plus `libX11` headers/library to build. Headless mode
remains the default and is what `make run` exercises.
