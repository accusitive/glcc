# Vendored shokado

This tree is a vendored copy of <https://github.com/shokado/shokado> at
commit `6eceee0bb121da408050d79a5162bf80756bf925` (version 0.1.1-alpha),
copied in-tree (not a submodule) so glcc can modify it directly. The
upstream `.git` directory and build artifacts were not copied; everything
else (library sources under `src/lib/shokado`, the `bto` tools, tests,
`std/`, docs) is verbatim upstream.

License: MIT, see `COPYRIGHT` (portions from musl and Berkeley SoftFloat
carry their own permissive terms, also in `COPYRIGHT`).

glcc's prism backend (`crates/glcc_prism`) compiles `src/lib/shokado/*.c`
via its `build.rs` and calls the library through a small shim
(`crates/glcc_prism/native/shokado_shim.c`). Local modifications here are
expected and welcome; keep them minimal and note them in this file.
