#!/usr/bin/env bash
# kernel.bash — compile the Linux kernel with glcc's native backend.
#
# Builds a minimal (tinyconfig) x86-64 kernel with the native backend. The
# kernel boots to userspace on the reference aarch64 host; CI uses this on an
# x86-64 Linux runner as the end-to-end native-backend gate.
#
# Usage:
#   ./tools/kernel.bash download [--arch=x86_64|arm64] [--version=X.Y.Z] [--dir=DIR]
#   ./tools/kernel.bash config   [--arch=...] [--dir=DIR] [--kselftest]
#   ./tools/kernel.bash build    [--arch=...] [-j N] [--dir=DIR] [--v=1]
#   ./tools/kernel.bash all      (download + config + build)
#
# --kselftest (config/all) additionally enables the features the
# kselftest subset in tools/kselftest.bash needs and tinyconfig omits
# (procfs/sysfs/tmpfs, futex, epoll/eventfd/timerfd/signalfd, inotify,
# membarrier/rseq, SysV IPC, kcmp via CHECKPOINT_RESTORE, namespaces,
# memfd). It produces a different .config than the plain boot-test
# kernel, so tools/kselftest.bash reconfigures before building.
#
# --arch=arm64 builds an aarch64 kernel (ARCH=arm64, aarch64 cross
# toolchain for the -S delegation and CC-driven links); --arch=riscv64
# builds a riscv kernel (ARCH=riscv); the x86_64 build remains the
# default and keeps its legacy cache directory.
#
# The kernel tree is kept outside the repo (default
# ~/.cache/glcc-kernel/linux-<version>); everything else needed for the
# build (host tools, .config) lives in that tree. kbuild host tools
# (kconfig, fixdep) always build with the host gcc; only kernel C files
# go through glcc. glcc is invoked through a generated shim
# (cc-glcc.sh next to the tree) that injects -fbackend=native and
# -fintegrated-as, since kbuild's CC= must be a single program.
#
# The build log lands in build.log in the tree; `build` prints the last
# error context and a tally of "error:" lines instead of the full log.

set -u

repo=$(cd "$(dirname "$0")/.." && pwd)
version=6.12.30
dir=
# Big kernel files peak at 1-2GB of glcc RSS; nproc-wide parallelism
# OOMs a 27GB box, so the default stays memory-bounded (-j overrides).
jobs=$(( $(nproc) > 8 ? 8 : $(nproc) ))
v=
arch=
dir_given=
kselftest=

glcc=${GLCC:-$repo/target/release/glcc}
glcc=$(readlink -f "$glcc")
[[ -x $glcc ]] || { echo "glcc not built at $glcc (GLCC env overrides)" >&2; exit 1; }

cmd=$1
shift
while [[ $# -gt 0 ]]; do
	case $1 in
	--version=*) version=${1#*=} ;;
	--arch=*) arch=${1#*=} ;;
	--dir=*) dir=${1#*=}; dir_given=1 ;;
	-j*) jobs=${1#-j} ;;
	--v=*) v=${1#--v=} ;;
	--kselftest) kselftest=1 ;;
	*) echo "unknown arg: $1" >&2; exit 2 ;;
	esac
	shift
done

arch=${arch:-x86_64}
# Per-arch target triple, cross prefix, and workaround patch. The
# cross prefix is what the shim delegates -S and CC-driven links to;
# on a native x86-64 host the x86_64 prefix names the host toolchain.
case $arch in
x86_64)
	target=x86_64-unknown-linux-gnu
	cross=${CROSS_COMPILE-x86_64-linux-gnu-}
	patch=kernel-glcc.patch
	vdso_dir=arch/x86/entry/vdso/
	karch=x86_64
	vdso_march=
	;;
arm64)
	target=aarch64-unknown-linux-gnu
	cross=${CROSS_COMPILE-aarch64-linux-gnu-}
	patch=kernel-glcc-arm64.patch
	vdso_dir=arch/arm64/kernel/vdso/
	karch=arm64
	vdso_march=
	;;
riscv64)
	target=riscv64gc-unknown-linux-gnu
	cross=${CROSS_COMPILE-riscv64-linux-gnu-}
	patch=kernel-glcc-riscv64.patch
	vdso_dir=arch/riscv/kernel/vdso/
	karch=riscv
	# The vdso delegation assembler (binutils >= 2.38) needs explicit
	# zicsr/zifencei in -march; kbuild's probe runs through the glcc
	# shim and never sets TOOLCHAIN_NEEDS_EXPLICIT_ZICSR_ZIFENCEI.
	vdso_march="-march=rv64gc_zicsr_zifencei"
	;;
*) echo "unknown arch: $arch (want x86_64, arm64 or riscv64)" >&2; exit 2 ;;
esac

if [[ -z $dir ]]; then
	case $arch in
	arm64) dir=$HOME/.cache/glcc-kernel-arm64 ;;
	riscv64) dir=$HOME/.cache/glcc-kernel-riscv64 ;;
	*) dir=$HOME/.cache/glcc-kernel ;;
	esac
fi
tree=$dir/linux-$version
baseurl=https://cdn.kernel.org/pub/linux/kernel/v6.x
shim=$dir/cc-glcc.sh

fetch() {
	mkdir -p "$dir"
	url=$baseurl/linux-$version.tar.xz
	echo "downloading $url"
	curl -fL --retry 3 -o "$dir/linux-$version.tar.xz" "$url" || exit 1
	tar -C "$dir" -xf "$dir/linux-$version.tar.xz" || exit 1
	rm "$dir/linux-$version.tar.xz"
	echo "extracted to $tree"
}

# The remaining non-compiler gaps are config-gated helpers that glcc keeps
# referenced after dead-code folding, and sorttable's parser choking on the
# native backend's ELF layout. Keep the exact workarounds in one patch so a
# fresh CI tree behaves like the reference tree.
apply_workarounds() {
	[[ -d $tree ]] || { echo "no tree at $tree; run download first" >&2; exit 1; }
	if ! grep -q 'glcc_stubs.o' "$tree/lib/Makefile"; then
		patch -d "$tree" -p1 --forward <"$repo/tools/$patch" || {
			echo "failed to apply $repo/tools/$patch to $tree" >&2
			exit 1
		}
	fi
}

write_shim() {
	cat >"$shim" <<EOF
#!/bin/bash
echo "ARGS: \$*" >> \${GLCC_SHIM_LOG:-/dev/null}
# kbuild shim for glcc. Workarounds, all fixable in glcc itself:
# - --target=$target/-fbackend=native/-fintegrated-as forced (kbuild's
#   CC= takes one word; the build host arch is irrelevant)
# - stdin: kbuild probes pipe snippets to the compiler ("-" input),
#   which glcc does not support; splice into a temp file
# - version masquerade: glcc reports GCC 4.8.0, below the kernel's
#   minimum (5.1); claim GCC 8.2 so toolchain checks pass
# - -S (assembly output): not implemented in glcc; kbuild only uses it
#   for offset-generation tooling (asm-offsets.s, devicetable-offsets.s).
#   Those invocations are delegated to a cross gcc targeting the same
#   arch (LP64 SysV), so the emitted offsets are valid for glcc too.
#   Flags the cross gcc rejects (glcc accepts unknown -f flags
#   silently, so kbuild's probes over-pass) are dropped on the way.
# Realmode assembly uses .code16/.code32 and the vdso has its own
# freestanding link rules; glasm/glcc do not cover those yet. This is
# assembly/link plumbing, not compiler codegen, so use GNU as/ld for
# those paths.
if [[ " \$* " == *"arch/x86/realmode/"* || " \$* " == *"arch/x86/boot/"* || " \$* " == *"$vdso_dir"* ]]; then
	args=()
	for a in "\$@"; do
		case \$a in
		--param=* | -fzero-init-padding-bits=* | -fmin-function-alignment=* | -f*integrated-as | --target=* | -fbackend=*) continue ;;
		esac
		args+=("\$a")
	done
	exec \${GLCC_HOSTCC:-${cross}gcc} "\${args[@]}" ${vdso_march}
fi
if [[ " \$* " == *" -S "* ]]; then
	args=()
	for a in "\$@"; do
		case \$a in
		--param=* | -fzero-init-padding-bits=* | -fmin-function-alignment=* | -f*integrated-as | --target=* | -fbackend=*) continue ;;
		esac
		args+=("\$a")
	done
	exec \${GLCC_HOSTCC:-${cross}gcc} "\${args[@]}"
fi
args=()
for a in "\$@"; do
	if [[ \$a == - ]]; then
		tmp=\$(mktemp /tmp/glcc-kbuild-stdin.XXXXXX.c)
		cat > "\$tmp"
		args+=("\$tmp")
	else
		args+=("\$a")
	fi
done
# GLCC_NATIVE_CENSUS=1: codegen lowers every function even when
# unsupported features panic (int3 stubs), tallying the gaps instead of
# dying at the first one.
# ulimit: a runaway compile dies with "cannot allocate" (naming its
# file in the build log) instead of dragging the whole build into the
# OOM killer. 3GB virtual is generous for any healthy TU.
ulimit -v 3000000
exec env GLCC_NO_SSE=1 GLCC_CC=\${GLCC_CC:-${cross}gcc} GLCC_NATIVE_CENSUS=\${GLCC_NATIVE_CENSUS:-0} $glcc --target=$target -fbackend=native -fintegrated-as \\
	-D__GNUC__=8 -D__GNUC_MINOR__=2 -D__GNUC_PATCHLEVEL__=0 \\
	"\${args[@]}"
EOF
	chmod +x "$shim"
}

configure() {
	[[ -d $tree ]] || { echo "no tree at $tree; run download first" >&2; exit 1; }
	apply_workarounds
	# ARCH= pins the kernel architecture (kbuild would otherwise
	# derive it from the host; glcc cross-compiles, so the host arch
	# is irrelevant). 64BIT is implied by x86_64; olddefconfig answers
	# any new symbols non-interactively.
	# The boot proofs additionally need printk, an initrd, ELF exec,
	# and a serial console (tinyconfig omits all of them on every
	# arch): PL011 on the arm64 QEMU virt board, 8250 on x86_64.
	(
		cd "$tree" &&
			make ARCH=$karch tinyconfig &&
			./scripts/config -e 64BIT &&
			./scripts/config -e PRINTK -e BLK_DEV_INITRD -e BINFMT_ELF -e TTY -e SERIAL_EARLYCON -e DEVTMPFS &&
			{ [[ $arch != arm64 ]] || ./scripts/config -e SERIAL_AMBA_PL011 -e SERIAL_AMBA_PL011_CONSOLE; } &&
			{ [[ $arch == riscv64 ]] || ./scripts/config -e SERIAL_8250 -e SERIAL_8250_CONSOLE; } &&
			# riscv64 uses the 8250 at 0x10000000 as its console too:
			# SERIAL_OF_PLATFORM binds the DT "ns16550a" node (without
			# it the port never probes and /dev/console cannot open).
			{ [[ $arch != riscv64 ]] || ./scripts/config -e SERIAL_8250 -e SERIAL_8250_CONSOLE -e SERIAL_OF_PLATFORM -e SERIAL_SIFIVE -e SERIAL_SIFIVE_CONSOLE -e FPU -e SERIAL_EARLYCON_RISCV_SBI; } &&
			{ [[ -z $kselftest ]] || ./scripts/config -e MULTIUSER -e PROC_FS -e SYSFS -e SHMEM -e TMPFS -e DEVPTS_FS -e BINFMT_SCRIPT -e POSIX_TIMERS -e HIGH_RES_TIMERS -e MEMBARRIER -e RSEQ -e CHECKPOINT_RESTORE -e KCMP -e SYSVIPC -e FUTEX -e FUTEX_PI -e EPOLL -e EVENTFD -e TIMERFD -e SIGNALFD -e INOTIFY_USER -e NET -e UNIX -e NAMESPACES -e UTS_NS -e IPC_NS -e PID_NS -e NET_NS -e USER_NS -e MEMFD_CREATE; } &&
			make ARCH=$karch olddefconfig
	) || {
		echo "kernel configuration failed" >&2
		exit 1
	}
	# tinyconfig alone is enough of a stress test; record the CC in
	# the log so the config provenance is visible.
	write_shim
	echo "configured $tree with tinyconfig, CC shim at $shim"
}

build() {
	[[ -d $tree ]] || { echo "no tree at $tree; run download first" >&2; exit 1; }
	[[ -f $tree/.config ]] || { echo "not configured; run config first" >&2; exit 1; }
	apply_workarounds
	write_shim
	log=$tree/build.log
	# -k keeps going past the first failed file so one run maps out
	# many failures at once.
	# CLANG_FLAGS carries -fintegrated-as into kbuild's assembler
	# probes (scripts/as-version.sh / as-instr): glcc is an
	# integrated assembler (glasm), so the "integrated" probe path
	# is the truthful one to take.
	if ! (cd "$tree" && make ARCH=$karch -j "$jobs" -k V=$v CC="$shim" HOSTCC=gcc \
			CROSS_COMPILE="$cross" CLANG_FLAGS=-fintegrated-as >"$log" 2>&1); then
		echo "BUILD FAILED (log: $log)"
		echo
		echo "first error context:"
		grep -n -m1 -B3 -A15 'error:' "$log" || tail -40 "$log"
		exit 1
	else
		echo "BUILD SUCCEEDED (surprisingly)"
	fi
	echo
	errors=$(grep -c 'error:' "$log" || true)
	echo "error lines: $errors, log size: $(du -h "$log" | cut -f1)"
}

case $cmd in
download) fetch ;;
config) configure ;;
build) build ;;
all)
	fetch
	configure
	build
	;;
*) echo "usage: $0 download|config|build|all [--arch=x86_64|arm64|riscv64] [--version=V] [--dir=DIR] [-j N] [--v=1] [--kselftest]" >&2; exit 2 ;;
esac
