# Explorer disassembly in the browser

The GitHub Pages build of `glcc_explorer` is static: the compiler runs in
`glcc-explorer.wasm`, but there is no server to run `objdump` for the Assembly
panel. The page therefore disassembles the emitted object itself.

## Why Capstone is a second wasm module

`glcc_explorer` is built for `wasm32-unknown-unknown`, which has no libc.
Capstone is a C library and needs an allocator, string routines, and the rest
of an Emscripten (or WASI) runtime, so it cannot be linked into the compiler
module as-is. It is built separately and loaded by the page:

- `crates/glcc_explorer/src/disasm.js` parses the ELF64 relocatable object
  (section table, symbol table, relocations) and drives Capstone.
- `crates/glcc_explorer/vendor/capstone.js` and `capstone.wasm` are the
  disassembler module. The directory is gitignored.
- `tools/fetch-capstone.sh` stages and verifies that pair.

Both the local `--serve` page and the Pages site load `capstone.js` from next
to `page.html`. If it is absent (for example a fresh checkout served without
running the fetch script), the page tries the pinned jsDelivr copy and only
then falls back to the server's `POST /disasm` endpoint.

## Pinned artifact

`tools/fetch-capstone.sh` downloads
`@alexaltea/capstone-js@5.0.9` from the npm registry, checks the tarball and
the two extracted files against SHA-256, and places them in
`crates/glcc_explorer/vendor/`. That package is the Capstone 5.0 line
(`cs_version()` reports 5.0) compiled with Emscripten by the upstream
[capstone.js](https://github.com/AlexAltea/capstone.js) `build.py`. It covers
x86/x86-64, ARM/ARM64, RISC-V, PowerPC, and the other Capstone
architectures in one 3.2 MiB wasm module.

The Pages workflow copies `page.html`, `disasm.js`, the compiler wasm module,
and the Capstone files into `dist/`. `glcc-explorer --serve` serves the same
paths from the vendored directory when it exists.

## Rebuilding from source

To produce the artifact yourself instead of consuming the published package:

```bash
git clone --recursive https://github.com/AlexAltea/capstone.js
cd capstone.js
# Install and activate the Emscripten SDK so `emcc`, `emcmake`, and `emmake`
# are on PATH, then:
python3 build.py                 # every architecture -> dist/capstone.{js,wasm}
# or a subset (the output is named capstone_x86+arm64+riscv.{js,wasm}):
python3 build.py X86 ARM64 RISCV
```

`build.py` configures Capstone with CMake under Emscripten, links the static
library, and post-processes the generated constants into the public
`MCapstone` module that `disasm.js` consumes. Copy the resulting `.js`/`.wasm`
pair into `crates/glcc_explorer/vendor/` as `capstone.js` and `capstone.wasm`
(and update the checksums in `tools/fetch-capstone.sh` only if you also change
the pinned package).

## Object support

The browser path handles 64-bit relocatable ELF objects for
x86-64 (`EM_X86_64`), AArch64 (`EM_AARCH64`), and RISC-V (`EM_RISCV`), all
little-endian, and big-endian PowerPC64 (`EM_PPC64`, native backend only).
It:

- disassembles every `SHF_EXECINSTR` section, continuing past bytes Capstone
  cannot decode by printing them as `.byte`;
- prints symbols as labels and resolves direct branches to `name` or
  `name+0xN` using the symbol table;
- applies branch/call relocations so a relocation to an external symbol reads
  as `call ext` (the relocation is also printed, matching `objdump -dr`).

Anything else (COFF, unsupported machines, or a corrupt object) throws, and
the page falls back to the native server's `objdump`/`llvm-objdump` path. That
also keeps the CLI's `--asm` output unchanged.
