# CI plan

The workflow lives in [../.github/workflows/ci.yml](../.github/workflows/ci.yml).
It has one matrix job for the compiler and make runner, and three SQLite
end-to-end jobs. This document records what each one covers and why the
boundaries are where they are.

## Triggers and caching

- Push to `master`/`main`, pull requests, and manual dispatch. The
  `kernel-bringup` branch is also included while it is active so its kernel
  gate runs on every push.
- `concurrency` cancels an in-progress run for the same ref.
- `CARGO_INCREMENTAL=0`, and `Swatinem/rust-cache` restores on PRs but only
  writes on `master`/`main` to keep the repository cache budget bounded.
- Runner labels are pinned (`ubuntu-24.04`, `ubuntu-24.04-arm`,
  `windows-2025`) so image migrations do not silently change a gate.

## The `glcc` matrix

| Name | OS | Timeout |
|---|---|---|
| `linux-x86_64` | `ubuntu-24.04` | 30 min |
| `linux-aarch64` | `ubuntu-24.04-arm` | 20 min |
| `windows-x86_64` | `windows-2025` | 30 min |

Each row:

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
  driver on the Linux runners.
- **c-testsuite, Cranelift backend** — `./tools/ctestsuite.bash
  --targets=x86_64 --no-build`; compile, link, run, and diff against the
  expected output.
- **c-testsuite, native backend** — the same suite with
  `CFLAGS_EXTRA=-fbackend=native`. Only x86-64 Linux can link the native
  backend today; test `00204` is a known `va_arg` gap and is explicitly
  allowed.
- **glccmake example build** — `cargo build -p glcc_make`, then build, run,
  and clean `examples/hello` with `target/debug/glccmake`. This is the
  in-tree replacement for the old ad-hoc make runner and exercises the
  ordinary example Makefile end to end.

### Windows extra coverage

The workspace tests run there with Git Bash on `PATH` so recipe execution can
find `sh`. The `glccmake example parse` step runs
`glccmake -C examples\hello -n all`; it checks Windows path/argument handling
without depending on the example's POSIX recipes creating an executable.

The Windows link+run smoke test remains commented out until it is proven
green; it would exercise `link.exe` and the CRT directly.

## Kernel end-to-end job

- **`kernel-build`** — on `ubuntu-24.04`, builds glcc with the native
  backend, downloads and configures `linux-6.12.30` (tinyconfig, `ARCH=x86_64`),
  and builds it through `tools/kernel.bash`. This is the gate for the
  native backend's real-world codegen: early page tables, `ALTERNATIVE`
  patching, syscall return, and `copy_to_user`/`execve` all run on this path.
  `tools/kernel-glcc.patch` carries the remaining kernel-tree workarounds
  (config-gated helper stubs, `ALTERNATIVE` linker symbols, and bypassing
  `sorttable` on the native ELF); the script applies it to a fresh tree.

## SQLite end-to-end jobs

- **`sqlite`** — builds SQLite from source with glcc's Cranelift backend and
  runs its veryquick suite (roughly 333k assertions).
- **`sqlite-native`** — the same suite through the native x86-64 backend.
  The fuzz binaries are skipped because they need an inline-asm timer this
  backend does not lower yet; `SQLITE_DISABLE_INTRINSIC` keeps `__uint128_t`
  out of `util.c`.
- **`sqlite-windows`** — `tests/sqlite/run-windows.ps1` builds Tcl and the
  MSVC testfixture, recompiles the amalgamation with glcc, and runs
  veryquick. It is `continue-on-error` until the hosted-image path is green.

## What is deliberately not in CI

| Area | Why |
|---|---|
| EDG/C++ front end | Requires the `edg/` submodule and `--features cxx`; covered by `tests/cpp/run.sh` locally where EDG is available. |
| LLVM torture suites | Require the large LLVM test-suite submodule and are run explicitly with `tools/torture.bash` / `tests/run-llvm-cxx.sh`. |
| GNU make's test suite | GPLv3+; fetched separately by `tools/gnumake-tests.bash` and never committed. |
| Most examples | Demos with their own toolchain needs. The `glcc` matrix builds `examples/hello` through `glccmake`; the kernel/C++/SDL examples are local checks. |
| aarch64/riscv64 cross c-tests | Need zig plus qemu-user; `tools/ctestsuite.bash --targets=...` documents the local path. |

## Local equivalents

```bash
# The main gate.
cargo test --workspace --locked --features glcc/cranelift

# Native machine-code backend suite.
./tools/ctestsuite.bash --targets=x86_64 --no-build --allow=00204
# (with CFLAGS_EXTRA=-fbackend=native)

# Make runner and its GNU make compatibility suite.
cargo test -p glcc_make
tools/gnumake-tests.bash

# SQLite.
tests/sqlite/download-sqlite.sh
```
