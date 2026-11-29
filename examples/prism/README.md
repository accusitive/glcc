# Prism shader examples

Three C shaders compiled with the prism dialect: `glcc -fprism
--emit-isa` turns each into the shader IR's canonical ISA text, and
`glcc -fprism --emit-spirv` into a SPIR-V module, both under `build/`.
There is no executable to run; `make show` builds everything and
prints the ISA text, and `make check` runs `spirv-val` over the
modules when it is installed. (RSX and Xenos renderers are still to
come.)

| shader | what it shows |
|---|---|
| `vs.c` | vertex stage: MVP transform, Lambert term from a helper function, matrix and vector uniforms packing into c-registers |
| `frag.c` | fragment stage: tex2D over a loop-carried detail accumulation, `lerp4`, scalar uniform packing |
| `rings.c` | control flow: early return, a do-while with break and continue, `saturate_f`/`length2`/`lerp4` helpers |

`make` builds the ISA and SPIR-V artifacts, `make show` prints the
ISA, `make check` validates the SPIR-V when `spirv-val` is available,
and `make clean` removes `build/`.
