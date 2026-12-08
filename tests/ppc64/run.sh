#!/usr/bin/env bash
# Run the native ppc64 backend's smoke tests under qemu-user.
#
# Needs: a built glcc (default target/debug/glcc), clang with the
# PowerPC backend for the tiny startup object, python3, and
# qemu-ppc64. The test-only linker in link.py implements the ELFv1
# function-descriptor semantics that lld/mold do not.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../.." && pwd)"
GLCC="${GLCC:-$root/target/debug/glcc}"
qemu="${QEMU:-qemu-ppc64}"

for tool in "$GLCC" clang python3 "$qemu"; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "skip: $tool not found"
        exit 0
    fi
done

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

clang --target=powerpc64-linux-gnu -c "$here/entry.s" -o "$tmp/entry.o"
"$GLCC" --target=powerpc64-unknown-linux-gnu -c "$here/runtime.c" -o "$tmp/runtime.o"

status=0
for opt in -O0 -O2; do
    "$GLCC" --target=powerpc64-unknown-linux-gnu "$opt" -c "$here/smoke.c" -o "$tmp/smoke$opt.o"
    python3 "$here/link.py" "$tmp/entry.o" "$tmp/runtime.o" "$tmp/smoke$opt.o" "$tmp/smoke$opt"
    chmod +x "$tmp/smoke$opt"
    if "$qemu" "$tmp/smoke$opt"; then
        echo "ppc64 $opt: ok"
    else
        echo "ppc64 $opt: FAILED (exit $?)"
        status=1
    fi
done
exit "$status"
