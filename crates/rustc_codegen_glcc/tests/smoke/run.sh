#!/usr/bin/env bash
# Smoke test for rustc_codegen_glcc: build the backend, compile the
# no_std cdylib in lib.rs with it (at -O0 and -O2), link the C
# harness against it, and run the checks.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
crate="$(cd "$here/../.." && pwd)"
cd "$crate"

cargo build -q
backend="$crate/target/debug/librustc_codegen_glcc.so"
test -f "$backend" || { echo "backend dylib missing: $backend" >&2; exit 1; }

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

for opt in 0 2; do
    echo "== rustc -C opt-level=$opt"
    rustc -Zcodegen-backend="$backend" --crate-type cdylib \
        -C panic=abort -C opt-level="$opt" \
        -o "$work/libsmoke.so" "$here/lib.rs"
    cc -o "$work/run" "$here/main.c" -L"$work" -lsmoke -Wl,-rpath,"$work"
    # The cdylib file is libsmoke.so; link by path to avoid -l name quirks.
    "$work/run"
done
echo "smoke OK"
