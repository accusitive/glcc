# CI plan

The workflow lives in [../.github/workflows/ci.yml](../.github/workflows/ci.yml).
It has one job per platform: the workspace tests, then SQLite's in-house
veryquick suite as a real-program end-to-end check. This document records
what each job covers and why the boundaries are where they are.

## Triggers and caching

- Push to `master`/`main`, pull requests, and manual dispatch.
- `concurrency` cancels an in-progress run for the same ref.
- `CARGO_INCREMENTAL=0`, and `Swatinem/rust-cache` restores on PRs but only
  writes on `master`/`main` to keep the repository cache budget bounded.
- Runner labels are pinned (`ubuntu-24.04`, `ubuntu-24.04-arm`,
  `windows-2025`) so image migrations do not silently change a gate.

## One job per platform

| Name | OS | Timeout | SQLite veryquick backends |
|---|---|---|---|
| `linux-x86_64` | `ubuntu-24.04` | 180 min | Cranelift and native |
| `linux-aarch64` | `ubuntu-24.04-arm` | 180 min | Cranelift and native |
| `windows-x86_64` | `windows-2025` | 180 min | Cranelift via `run-windows.ps1` |

Each job:

1. Checks out without submodules. EDG and the LLVM/torture suites are large
   and are not needed for the default workspace build.
2. Installs stable Rust. Windows additionally sets up MSVC so `link.exe` and
   `lib.exe` are on `PATH` and `LIB` is set.
3. Runs the workspace tests in two configurations:
   - `cargo test --workspace --locked` — the default native-only build, which
     is what `cargo build` produces.
   - `cargo test --workspace --locked --features glcc/cranelift` — both
     backends. This also compiles and runs the Cranelift-gated driver tests;
     the native-gated ones run in both configurations.

Never use `--all-features`: it enables `cxx`/EDG, which requires the
`edg/` submodule and is not part of this gate.

The workspace test command also builds the `glcc` and `glccmake` binaries, so
driver and make-runner tests find them next to their test executables.

### Linux coverage (both architectures)

- **C driver smoke test** — compile, link, and run a C program through the
  driver once per backend (`-fbackend=cranelift` and `-fbackend=native`).
- **c-testsuite, both backends** — each runner tests its own architecture
  natively: `--targets=x86_64` on x86-64 and `--targets=aarch64` on aarch64
  (the script runs aarch64 on an aarch64 host without zig/qemu). Test
  `00204` is explicitly allowed only on aarch64 (native `va_arg` gap
  there); x86-64 passes it on both backends.
- **Browser module (wasm32, x86-64)** — `tools/build-wasm.sh` builds
  `glcc_explorer` for `wasm32-unknown-unknown` and `wasm-smoke.mjs` compiles
  a program for every target. This is the same build Pages publishes, so
  wasm-only breakage fails a PR instead of the next deploy.
- **glccmake example build** — `cargo build -p glcc_make`, then build, run,
  and clean `examples/hello` with `target/debug/glccmake`. This is the
  in-tree replacement for the old ad-hoc make runner and exercises the
  ordinary example Makefile end to end.
- **SQLite veryquick, both backends** — `download-sqlite.sh` once per
  backend. On each runner the host compiler target is the runner's own
  architecture, so the suite runs without cross tooling. Setting
  `CFLAGS_EXTRA=-fbackend=native` selects the native backend; the script
  moves the `ext/recover` tests aside for native runs (an open miscompile
  there; see `HANDOFF-native-x64.md`).

### Windows extra coverage

The workspace tests run there with Git Bash on `PATH` so recipe execution can
find `sh`. The `glccmake example parse` step runs
`glccmake -C examples\hello -n all`; it checks Windows path/argument handling
without depending on the example's POSIX recipes creating an executable.

**SQLite veryquick** — `tests/sqlite/run-windows.ps1` builds Tcl 8.6 and the
MSVC testfixture, recompiles the amalgamation with glcc, and runs veryquick.
It stays on Cranelift because the native backend emits COFF only for the
mingw target, which the MSVC testfixture cannot link. It is
`continue-on-error` until the hosted-image path is proven green.

## Pages deployment

[../.github/workflows/pages.yml](../.github/workflows/pages.yml) publishes the
browser build of `glcc_explorer` to GitHub Pages. It is a separate workflow
rather than a `ci.yml` job: the site needs only the wasm module to build and
pass `crates/glcc_explorer/wasm-smoke.mjs`, while the platform jobs take much
longer and the SQLite Windows path is allowed to fail. Deploys run on pushes
to `master` that touch `crates/**`, the manifests, `tools/build-wasm.sh`, or
`tools/fetch-capstone.sh`, plus manual dispatch; `concurrency: pages`
serializes publishes instead of cancelling them. Repository Settings must
point Pages at "GitHub Actions" once, since `GITHUB_TOKEN` cannot enable it.

The Assembly panel no longer needs a server. `tools/fetch-capstone.sh` stages
the pinned Capstone wasm build in `crates/glcc_explorer/vendor/`, the workflow
copies it next to the page, and `wasm-smoke.mjs` disassembles an object for
every target through it. `POST /disasm` remains only as the native server's
fallback for object formats the browser parser does not handle; see
[explorer-disasm.md](explorer-disasm.md).

## What is deliberately not in CI

| Area | Why |
|---|---|
| EDG/C++ front end | Needs the `edg/` submodule and `--features cxx`. The self-hosting probe (`tools/stage2.bash`) is a local check; `tests/cpp/run.sh` is run locally where EDG is available. |
| Linux kernel build | `tools/kernel.bash` builds `linux-6.12.30` with the native backend; it needs a large toolchain and ~90 minutes, so it stays a local bring-up check (see `kernel-bringup.md`). |
| LLVM torture suites | Require the large LLVM test-suite submodule and are run explicitly with `tools/torture.bash` / `tests/run-llvm-cxx.sh`. |
| GNU make's test suite | GPLv3+; fetched separately by `tools/gnumake-tests.bash` and never committed. |
| Most examples | Demos with their own toolchain needs. The CI job builds `examples/hello` through `glccmake`; the kernel/C++/SDL examples are local checks. |
| aarch64/riscv64 cross c-tests | Need zig plus qemu-user; `tools/ctestsuite.bash --targets=...` documents the local path. |

## Local equivalents

```bash
# The main gates: the default native-only build, then both backends.
cargo test --workspace --locked
cargo test --workspace --locked --features glcc/cranelift

# c-testsuite for the host architecture (x86_64 or aarch64), both backends.
./tools/ctestsuite.bash --targets=x86_64 --no-build
CFLAGS_EXTRA=-fbackend=native \
    ./tools/ctestsuite.bash --targets=x86_64 --no-build

# Make runner and its GNU make compatibility suite.
cargo test -p glcc_make
tools/gnumake-tests.bash

# SQLite veryquick, both backends.
tests/sqlite/download-sqlite.sh
CFLAGS_EXTRA=-fbackend=native tests/sqlite/download-sqlite.sh

# Self-hosting bootstrap (needs the edg/ submodule and --features cxx).
# `./x.py bootstrap` runs the same three steps and the object comparison;
# `--stage 4` adds the extra Linux fixpoint and `--smoke` runs tests/cpp.
# On Windows run the scripts from an MSYS2 shell:
#   bash -o igncr tools/stage2.bash link
cargo build -p glcc_cxx --features cxx
STAGE2_OUT=target/stage2 tools/stage2.bash link
GLCPP=target/stage2/glcpp-stage2 STAGE2_OUT=target/stage3 \
    tools/stage2.bash link
tools/stage2-compare.bash target/stage2 target/stage3
```
