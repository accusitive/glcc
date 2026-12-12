#!/usr/bin/env bash
# kselftest.bash — run upstream kernel selftests (kselftest) against
# the glcc-built kernel under QEMU.
#
# How kselftest works, in short:
#   tools/testing/selftests/<target>/ holds small userspace test
#   programs (mostly C, built on kselftest_harness.h / kselftest.h,
#   which emit TAP version 13). Upstream builds them (lib.mk,
#   TEST_GEN_PROGS), optionally installs them with `make install`,
#   and runner.sh executes each binary, wrapping its TAP output and
#   translating the exit code: 0 = pass, 4 = SKIP (feature absent,
#   e.g. a disabled CONFIG), anything else = fail.
#
# What this script does differently is only the execution site:
# upstream `make run_tests` runs the binaries on the build host's
# kernel, but here the kernel under test is the glcc build, so the
# binaries (static aarch64, cross-gcc — glcc cannot yet link userspace
# programs, and upstream tests are not part of the kernel it compiles)
# are packed into an initramfs whose PID 1 is tests/kselftest/runner.c.
# It mounts proc/sysfs/devtmpfs/tmpfs and execs each test exactly the
# way runner.sh would; this script then checks the KSFT-RESULT lines
# in the serial log. Skips are allowed, failures are not — except the
# XFAIL list below: tests that currently expose glcc kernel bugs.
# An XFAIL that starts passing fails the suite (XPASS), so the list
# is removed from as bugs get fixed, never silently rots.
#
# The default suite is a curated binaries-only subset that fits a
# tinyconfig-derived kernel: core, membarrier, pidfd, sigaltstack,
# kcmp, ipc, mincore, size, a timers subset, and vDSO. Everything
# else needs at least one of: loadable modules, a shell+coreutils
# rootfs (emit/runner .sh tests), dynamic libraries (rseq's
# librseq.so), libcap/asan static archives the cross toolchain does
# not ship (clone3, openat2, fchmodat2), or kernel configs far beyond
# tinyconfig (bpf, net, kvm, mm stress). Add targets by extending
# SUITE below and kernel.bash's --kselftest fragment together.
#
# Usage:
#   ./tools/kselftest.bash [--arch=arm64] [-j N] [--targets="a b ..."]
#                          [--skip-build] [--timeout=S] [--log=FILE]
#
# --skip-build reuses the kernel Image and the selftest build in the
# cache tree (tools/kernel.bash with --kselftest config); it still
# builds the runner and repacks/reboots. --timeout is the whole-QEMU
# timeout in seconds (each test also has a 60s upstream-style cap
# inside the guest).

set -u

repo=$(cd "$(dirname "$0")/.." && pwd)
arch=arm64
jobs=
timeout_secs=600
log=
skip_build=
targets=

# Default suite: target -> binaries to run (subset of each target's
# TEST_GEN_PROGS; see the header for why the rest are excluded).
declare -A SUITE=(
    [core]="close_range_test unshare_test"
    [membarrier]="membarrier_test_single_thread membarrier_test_multi_thread"
    [pidfd]="pidfd_test pidfd_fdinfo_test pidfd_open_test pidfd_poll_test pidfd_wait pidfd_getfd_test pidfd_setns_test"
    [sigaltstack]="sas"
    [kcmp]="kcmp_test"
    [ipc]="msgque"
    [mincore]="mincore_selftest"
    [size]="get_size"
    [timers]="posix_timers nanosleep"
    [vDSO]="vdso_test_gettimeofday vdso_test_getcpu vdso_test_abi vdso_test_clock_getres vdso_test_getrandom vdso_test_chacha vdso_test_correctness"
)

# Expected failures: "<target>/<binary>" -> reason it cannot pass in
# this harness. Verified 2026-12-12: both fail identically on
# GCC-built kernels (tinyconfig and defconfig) under QEMU/TCG, so
# they are harness/environment limitations, not glcc divergences.
declare -A XFAIL=(
    [timers/posix_timers]="check_sig_ign SIGEV_SIGNAL, check_rearm and check_delete fail under QEMU/TCG (also on GCC-built kernels)"
    [mincore/mincore_selftest]="check_anonymous_locked_pages/check_file_mmap fail under QEMU/TCG tinyconfig (also on GCC-built kernels; defconfig passes the former via THP)"
)

while [[ $# -gt 0 ]]; do
    case $1 in
    --arch=*) arch=${1#*=} ;;
    -j*) jobs=${1#-j} ;;
    --targets=*) targets=${1#*=} ;;
    --skip-build) skip_build=1 ;;
    --timeout=*) timeout_secs=${1#*=} ;;
    --log=*) log=${1#*=} ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
    esac
    shift
done
[[ -n $targets ]] || targets="${!SUITE[*]}"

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
*) echo "unknown arch: $arch (want x86_64 or arm64)" >&2; exit 2 ;;
esac
command -v "${cross}gcc" >/dev/null || { echo "${cross}gcc not found (install gcc-aarch64-linux-gnu / gcc-x86-64-linux-gnu)" >&2; exit 1; }

glcc=${GLCC:-$repo/target/release/glcc}
glcc=$(readlink -f "$glcc")
[[ -x $glcc ]] || { echo "glcc not built at $glcc (GLCC env overrides)" >&2; exit 1; }
command -v "$qemu" >/dev/null || { echo "$qemu not found (install qemu-system-x86/qemu-system-arm)" >&2; exit 1; }

tree=$cache/linux-6.12.30

echo "== kernel (${arch}, kselftest config)"
[[ -d $tree ]] || "$repo/tools/kernel.bash" download --arch="$arch"
if [[ -z $skip_build ]]; then
    "$repo/tools/kernel.bash" config --arch="$arch" --kselftest || exit 1
    build_args=(build --arch="$arch")
    [[ -n $jobs ]] && build_args+=("-j$jobs")
    "$repo/tools/kernel.bash" "${build_args[@]}" || exit 1
else
    grep -q '^CONFIG_PROC_FS=y' "$tree/.config" 2>/dev/null || {
        echo "cached kernel lacks the kselftest config (CONFIG_PROC_FS); rerun without --skip-build" >&2; exit 1; }
fi
[[ -f $tree/$image ]] || { echo "kernel image missing at $tree/$image (build first or drop --skip-build)" >&2; exit 1; }

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
[[ -n $log ]] || log=$work/boot.log

echo "== selftests: $targets"
# kselftest builds need the generated UAPI headers (KHDR_INCLUDES).
if [[ ! -f $tree/usr/include/linux/version.h ]]; then
    make -C "$tree" ARCH=$arch headers >/dev/null || exit 1
fi
# Static binaries: the initramfs has no libc/loader. lib.mk honours a
# command-line CC, so wrap the cross gcc instead of fighting every
# target Makefile's CFLAGS/LDLIBS appends.
printf '#!/bin/sh\nexec %sgcc -static "$@"\n' "$cross" >"$work/cc-static"
chmod +x "$work/cc-static"
ksft_out=$work/kselftest-out
make -C "$tree/tools/testing/selftests" O="$ksft_out" ARCH=$arch CROSS_COMPILE="$cross" \
    CC="$work/cc-static" TARGETS="$targets" ${jobs:+-j$jobs} >"$work/kselftest-build.log" 2>&1 || {
    echo "selftest build failed (log: $work/kselftest-build.log)" >&2
    tail -30 "$work/kselftest-build.log" >&2
    exit 1
}

# Collect the binaries to run. Known targets use the curated list
# above; an unknown target falls back to every executable its build
# produced (with a warning: that may include tests upstream only
# runs destructively, e.g. timers' TEST_GEN_PROGS_EXTENDED).
pack_args=()
: >"$work/kselftest-list.txt"
for t in $targets; do
    tdir=$ksft_out/kselftest/$t
    bins=${SUITE[$t]:-}
    if [[ -z $bins ]]; then
        echo "warning: no curated binary list for target '$t'; packing all built executables" >&2
        bins=$(find "$tdir" -maxdepth 1 -type f -executable -printf '%f\n' | sort)
    fi
    for b in $bins; do
        [[ -x $tdir/$b ]] || { echo "missing test binary: $tdir/$b (build log: $work/kselftest-build.log)" >&2; exit 1; }
        echo "$t/$b" >>"$work/kselftest-list.txt"
        pack_args+=("$tdir/$b:kselftest/$t/$b:755")
    done
done
ntests=$(wc -l <"$work/kselftest-list.txt")
echo "running $ntests test binaries"

# pidfd_test's child threads exec /bin/sleep; the initramfs has no
# userland beyond the test binaries, so pack a static sleep there.
case " $targets " in
*" pidfd "*)
    cat >"$work/sleep.c" <<'EOF'
#include <time.h>
#include <stdlib.h>
int main(int argc, char **argv) {
  long sec = argc > 1 ? atol(argv[1]) : 0;
  struct timespec req = {sec, 0}, rem;
  while (nanosleep(&req, &rem) != 0) req = rem;
  return 0;
}
EOF
    "${cross}gcc" -static -O2 -o "$work/sleep" "$work/sleep.c" || exit 1
    pack_args+=("$work/sleep:bin/sleep:755")
    ;;
esac

echo "== runner + initramfs"
GLCC_CC=${cross}gcc "$glcc" --target="$target" -fbackend=native -fintegrated-as \
    -nostdlib -static -Os -fmin-function-alignment=4 "$repo/tests/kselftest/runner.c" -o "$work/init" || exit 1
python3 "$repo/tools/mkinitramfs.py" "$work/initramfs.cpio" \
    "$work/init:init:755" "$work/kselftest-list.txt:kselftest-list.txt:644" \
    "${pack_args[@]}" || exit 1

echo "booting $tree/$image under $qemu (log: $log)"
timeout "$timeout_secs" "$qemu" "${qemu_args[@]}" \
    -kernel "$tree/$image" -initrd "$work/initramfs.cpio" \
    -display none -serial "file:$log" -monitor none -no-reboot >/dev/null 2>&1

nresult=$(grep -c '^KSFT-RESULT ' "$log" || true)
unexpected=0
xpass=0
while read -r _ name status _; do
    [[ $status == fail || $status == timeout ]] || continue
    if [[ -n ${XFAIL[$name]:-} ]]; then
        echo "XFAIL $name (${XFAIL[$name]})"
    else
        echo "FAIL $name"
        unexpected=1
    fi
done < <(grep '^KSFT-RESULT ' "$log" || true)
while read -r _ name status _; do
    [[ $status == ok || $status == skip ]] || continue
    if [[ -n ${XFAIL[$name]:-} ]]; then
        echo "XPASS $name: was XFAIL (${XFAIL[$name]}), now $status — remove it from the XFAIL list" >&2
        xpass=1
    fi
done < <(grep '^KSFT-RESULT ' "$log" || true)

if [[ $nresult -eq $ntests && $unexpected -eq 0 && $xpass -eq 0 ]] \
    && ! grep -qE 'Kernel panic' "$log"; then
    echo "KSELFTEST PASSED (log: $log)"
    grep -E '^KSFT-RESULT |^KSFT-DONE' "$log" || true
    exit 0
fi

echo "KSELFTEST FAILED (log: $log; $nresult/$ntests results reported)" >&2
grep -E '^KSFT-RESULT |^KSFT-DONE' "$log" >&2 || true
tail -40 "$log" >&2 || true
exit 1
