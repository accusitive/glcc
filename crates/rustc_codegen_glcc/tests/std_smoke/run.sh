#!/usr/bin/env bash
# Smoke test for std binaries through rustc_codegen_glcc: build the
# backend, compile main.rs (a std binary exercising dyn dispatch,
# closures, HashMap, iterators, Box) at -O0 and -O2 in both panic
# modes, run it, and require exit code 0 (it accumulates failures).
#
# Binaries are linked -no-pie: our objects carry absolute data
# relocations (vtables/statics) that rust-lld rejects in PIE links
# (see docs/rustc-codegen-glcc.md).
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
crate="$(cd "$here/../.." && pwd)"
cd "$crate"

cargo build -q
backend="$crate/target/debug/librustc_codegen_glcc.so"
test -f "$backend" || { echo "backend dylib missing: $backend" >&2; exit 1; }

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

for panic in abort unwind; do
    for opt in 0 2; do
        echo "== panic=$panic opt-level=$opt"
        rustc -Zcodegen-backend="$backend" -C panic="$panic" \
            -C opt-level="$opt" -C link-arg=-no-pie \
            -o "$work/prog" "$here/main.rs"
        "$work/prog"
    done
done
echo "std smoke OK"
