#!/usr/bin/env bash
# Run the PS3 native-backend smoke test under qemu-ppc64 (Linux user
# emulation loads the test ELF; the guest code itself only uses the
# PS3 calling convention and ILP32 model).
#
# Needs: a built glcc (default target/debug/glcc), clang with the
# PowerPC backend for the tiny startup object, python3, and
# qemu-ppc64. The script skips cleanly if a tool is missing.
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

clang --target=powerpc64-linux-gnu -c "$here/../ppc64/entry.s" -o "$tmp/entry.o"
"$GLCC" --target=powerpc64-unknown-ps3 -c "$here/runtime.c" -o "$tmp/runtime.o"

status=0
for opt in -O0 -O2; do
    "$GLCC" --target=powerpc64-unknown-ps3 "$opt" -c "$here/smoke.c" -o "$tmp/smoke$opt.o"
    python3 "$here/../ppc64/link.py" "$tmp/entry.o" "$tmp/runtime.o" "$tmp/smoke$opt.o" "$tmp/smoke$opt"
    chmod +x "$tmp/smoke$opt"
    # -R 1G keeps the guest stack below 4 GiB: PS3 pointers are
    # 32-bit, so a materialized va_list address must fit.
    if "$qemu" -R 1G "$tmp/smoke$opt"; then
        echo "ps3 $opt: ok"
    else
        echo "ps3 $opt: FAILED (exit $?)"
        status=1
    fi
done
exit "$status"
