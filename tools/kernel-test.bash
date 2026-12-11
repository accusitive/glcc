#!/usr/bin/env bash
# kernel-test.bash — build the glcc kernel and boot-test it under QEMU.
#
# Builds the tinyconfig kernel with the native backend (via
# kernel.bash), compiles the freestanding PID 1 in tests/kernel with
# glcc, packs an initramfs, and boots it. The init runs raw-syscall
# checks (write, getpid, uname, open/read, pipe, mmap, brk, clock,
# fork/wait4, execve of a child binary) and prints KERNEL-TEST-OK
# only when every check passes; this script verifies that marker
# (and the absence of FAIL lines) in the serial log.
#
# Usage:
#   ./tools/kernel-test.bash [--arch=x86_64|arm64|riscv64] [-j N]
#                            [--skip-build] [--timeout=S]
#                            [--log=FILE]
#
# --skip-build reuses an existing kernel Image/bzImage in the cache
# tree. The log defaults to boot-test.log in a temp dir (printed).

set -u

repo=$(cd "$(dirname "$0")/.." && pwd)
arch=x86_64
jobs=
timeout_secs=120
skip_build=
log=

while [[ $# -gt 0 ]]; do
    case $1 in
    --arch=*) arch=${1#*=} ;;
    -j*) jobs=${1#-j} ;;
    --skip-build) skip_build=1 ;;
    --timeout=*) timeout_secs=${1#*=} ;;
    --log=*) log=${1#*=} ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
    esac
    shift
done

case $arch in
x86_64)
    target=x86_64-unknown-linux-gnu
    cross=${CROSS_COMPILE-x86_64-linux-gnu-}
    cache=$HOME/.cache/glcc-kernel
    image=arch/x86/boot/bzImage
    qemu=qemu-system-x86_64
    qemu_args=(-m 512 -append "console=ttyS0 earlycon=uart,io,0x3f8")
    ;;
arm64)
    target=aarch64-unknown-linux-gnu
    cross=${CROSS_COMPILE-aarch64-linux-gnu-}
    cache=$HOME/.cache/glcc-kernel-arm64
    image=arch/arm64/boot/Image
    qemu=qemu-system-aarch64
    qemu_args=(-M virt -cpu cortex-a72 -m 512 -append "console=ttyAMA0 earlycon")
    ;;
riscv64)
    target=riscv64gc-unknown-linux-gnu
    cross=${CROSS_COMPILE-riscv64-linux-gnu-}
    cache=$HOME/.cache/glcc-kernel-riscv64
    image=arch/riscv/boot/Image
    qemu=qemu-system-riscv64
    qemu_args=(-M virt -cpu rv64 -m 512 -append "console=ttySIF0 earlycon=sbi")
    ;;
*) echo "unknown arch: $arch (want x86_64, arm64 or riscv64)" >&2; exit 2 ;;
esac

glcc=${GLCC:-$repo/target/release/glcc}
glcc=$(readlink -f "$glcc")
[[ -x $glcc ]] || { echo "glcc not built at $glcc (GLCC env overrides)" >&2; exit 1; }
command -v "$qemu" >/dev/null || { echo "$qemu not found (install qemu-system-x86/qemu-system-arm)" >&2; exit 1; }

tree=$cache/linux-6.12.30
if [[ -z $skip_build ]]; then
    [[ -d $tree ]] || "$repo/tools/kernel.bash" download --arch="$arch"
    [[ -f $tree/.config ]] || "$repo/tools/kernel.bash" config --arch="$arch"
    build_args=(build --arch="$arch")
    [[ -n $jobs ]] && build_args+=("-j$jobs")
    "$repo/tools/kernel.bash" "${build_args[@]}" || exit 1
fi
[[ -f $tree/$image ]] || { echo "kernel image missing at $tree/$image (build first or drop --skip-build)" >&2; exit 1; }

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
[[ -n $log ]] || log=$work/boot.log

for prog in init child; do
    GLCC_CC=${cross}gcc "$glcc" --target="$target" -fbackend=native -fintegrated-as \
        -nostdlib -static -Os -fmin-function-alignment=4 "$repo/tests/kernel/$prog.c" -o "$work/$prog" || exit 1
done
python3 "$repo/tools/mkinitramfs.py" "$work/initramfs.cpio" \
    "$work/init:init:755" "$work/child:child:755" \
    "$repo/tests/kernel/testdata.txt:testdata.txt:644" || exit 1

echo "booting $tree/$image under $qemu (log: $log)"
timeout "$timeout_secs" "$qemu" "${qemu_args[@]}" \
    -kernel "$tree/$image" -initrd "$work/initramfs.cpio" \
    -display none -serial "file:$log" -monitor none -no-reboot >/dev/null 2>&1

if grep -q 'KERNEL-TEST-OK' "$log" && ! grep -q '^FAIL ' "$log"; then
    echo "KERNEL BOOT TEST PASSED (log: $log)"
    grep -E '^(PASS|FAIL|KERNEL-TEST-OK)' "$log" || true
    exit 0
fi

echo "KERNEL BOOT TEST FAILED (log: $log)" >&2
tail -40 "$log" >&2 || true
exit 1
