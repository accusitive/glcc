# Prism shader examples

Three C shaders compiled with the prism dialect: `glcc -fprism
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

`make` builds the shokado IR, bytecode, and SPIR-V artifacts,
`make show` prints the IR, `make check` validates the SPIR-V when
`spirv-val` is available, and `make clean` removes `build/`.
