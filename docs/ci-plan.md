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

| Name | OS | Timeout | SQLite veryquick backend |
|---|---|---|---|
| `linux-x86_64` | `ubuntu-24.04` | 90 min | Cranelift (production default) |
| `linux-aarch64` | `ubuntu-24.04-arm` | 90 min | native |
| `windows-x86_64` | `windows-2025` | 90 min | Cranelift via `run-windows.ps1` |

Each job:

1. Checks out without submodules. EDG and the LLVM/torture suites are large
   and are not needed for the default workspace build.
2. Installs stable Rust. Windows additionally sets up MSVC so `link.exe` and
   `lib.exe` are on `PATH` and `LIB` is set.
3. Runs `cargo test --workspace --locked --features glcc/cranelift`.

Never use `--all-features`: it enables `cxx`/EDG, which requires the
`edg/` submodule and is not part of this gate.

The workspace test command also builds the `glcc` and `glccmake` binaries, so
driver and make-runner tests find them next to their test executables.

### Linux x86-64 extra coverage

- **C driver smoke test** — compile, link, and run a C program through the
  driver.
- **c-testsuite, Cranelift backend** — `./tools/ctestsuite.bash
  --targets=x86_64 --no-build`; compile, link, run, and diff against the
  expected output.
- **c-testsuite, native backend** — the same suite with
  `CFLAGS_EXTRA=-fbackend=native`. Test `00204` is a known `va_arg` gap and
  is explicitly allowed.
- **glccmake example build** — `cargo build -p glcc_make`, then build, run,
  and clean `examples/hello` with `target/debug/glccmake`. This is the
  in-tree replacement for the old ad-hoc make runner and exercises the
  ordinary example Makefile end to end.
- **SQLite veryquick, Cranelift** — the production backend on the primary
  platform.

### Linux aarch64 coverage

- The workspace tests run natively.
- **SQLite veryquick, native backend** — `download-sqlite.sh` with
  `CFLAGS_EXTRA=-fbackend=native`. On the aarch64 runner the host compiler
  target is aarch64, so the suite runs without cross tooling. This is the
  only end-to-end SQLite gate for the aarch64 native backend. The script
  moves the `ext/recover` tests aside for native runs (an open miscompile
  there; see `HANDOFF-native-x64.md`).

### Windows extra coverage

The workspace tests run there with Git Bash on `PATH` so recipe execution can
find `sh`. The `glccmake example parse` step runs
`glccmake -C examples\hello -n all`; it checks Windows path/argument handling
without depending on the example's POSIX recipes creating an executable.

**SQLite veryquick** — `tests/sqlite/run-windows.ps1` builds Tcl 8.6 and the
MSVC testfixture, recompiles the amalgamation with glcc, and runs veryquick.
It is `continue-on-error` until the hosted-image path is proven green.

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
# The main gate.
cargo test --workspace --locked --features glcc/cranelift

# Native machine-code backend suite.
CFLAGS_EXTRA=-fbackend=native \
    ./tools/ctestsuite.bash --targets=x86_64 --no-build --allow=00204

# Make runner and its GNU make compatibility suite.
cargo test -p glcc_make
tools/gnumake-tests.bash

# SQLite veryquick (Cranelift on x86-64; add CFLAGS_EXTRA=-fbackend=native
# for the native backend).
tests/sqlite/download-sqlite.sh

# Self-hosting bootstrap (needs the edg/ submodule and --features cxx).
# On Windows run the scripts from an MSYS2 shell:
#   bash -o igncr tools/stage2.bash link
cargo build -p glcc_cxx --features cxx
STAGE2_OUT=target/stage2 tools/stage2.bash link
GLCPP=target/stage2/glcpp-stage2 STAGE2_OUT=target/stage3 \
    tools/stage2.bash link
tools/stage2-compare.bash target/stage2 target/stage3
```
