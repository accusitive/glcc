#!/usr/bin/env bash
# Build the compilers, then stage the link-time runtimes under
# ~/.local/lib/glcc. The compilers themselves install with cargo:
#
#   cargo install --path . --features cranelift --locked          # glcc
#   cargo install --path crates/glcc_cxx --features cxx --locked  # optional C++
#
# glcc's build script already stages glccrt.o during those installs; this
# script rebuilds it with the freshest local glcc and copies EDG's libC.a
# beside it, so an installed glcpp links without GLCPP_LIB_DIR.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
LIB="$HOME/.local/lib/glcc"
mkdir -p "$LIB"

if [ -z "${GLCC:-}" ]; then
  cargo build --release -p glcc --features cranelift --locked
  GLCC="$ROOT/target/release/glcc"
fi
if [ ! -x "$GLCC" ]; then
  echo "install.sh: built glcc not found at $GLCC" >&2
  exit 1
fi

# glcc-owned standard headers, found before the toolchain's resource and
# libc headers by the driver's include search.
mkdir -p "$LIB/include"
cp "$ROOT"/include/*.h "$LIB/include/"

# One runtime source for every host: hand-written asm blocks behind
# target guards, so no per-architecture file juggling. On a Windows host
# the generated naked-function asm has no `as` to assemble it, so it goes
# through glasm in-process (`-fintegrated-as`).
AS_FLAGS=""
case "$(uname -s)" in
  MINGW* | MSYS* | CYGWIN*) AS_FLAGS="-fintegrated-as" ;;
esac
"$GLCC" -c -Os -fPIC -ftls-model=initial-exec \
  -fno-asynchronous-unwind-tables -fno-stack-protector $AS_FLAGS \
  "$ROOT/rt/glccrt.c" -o "$LIB/glccrt.o"

case "$(uname -m)" in
x86_64 | aarch64)
  # Vendored soft-float for quad/int128 low-level ops (entries renamed
  # `__glcc_*`, see rt/softfloat/glcc-fe.c): one object per TU, combined
  # into glccrt.o behind the asm runtime. Flags are inline (not in a
  # variable) so any Bourne shell splits them correctly. AArch64 hosts
  # stage only the quad subset (no x87 TUs).
  SF_D="$LIB/softfloat-tmp"
  mkdir -p "$SF_D"
  if [ "$(uname -m)" = "aarch64" ]; then
    SF_SRC="addtf3 subtf3 multf3 divtf3 \
             extenddftf2 extendsftf2 trunctfdf2 trunctfsf2 \
             floatsitf floatunsitf floatditf floatunditf \
             fixtfsi fixunstfsi fixtfdi fixunstfdi clzti2 \
             glcc-quad-cmp glcc-fe"
  else
    SF_SRC="addtf3 subtf3 multf3 divtf3 \
             extenddftf2 extendsftf2 trunctfdf2 trunctfsf2 \
             extendxftf2 trunctfxf2 \
             floatsitf floatunsitf floatditf floatunditf \
             fixtfsi fixunstfsi fixtfdi fixunstfdi \
             floattixf floatuntixf fixxfti fixunsxfti clzti2 \
             glcc-quad-cmp glcc-fe"
  fi
  for src in $SF_SRC; do
    cc -c -Os -fPIC -ftls-model=initial-exec \
      -fno-asynchronous-unwind-tables -fno-stack-protector \
      -I"$ROOT/rt/softfloat" \
      -D__addtf3=__glcc_addtf3 -D__subtf3=__glcc_subtf3 \
      -D__multf3=__glcc_multf3 -D__divtf3=__glcc_divtf3 \
      -D__extenddftf2=__glcc_extenddftf2 -D__extendsftf2=__glcc_extendsftf2 \
      -D__trunctfdf2=__glcc_trunctfdf2 -D__trunctfsf2=__glcc_trunctfsf2 \
      -D__extendxftf2=__glcc_extendxftf2 -D__trunctfxf2=__glcc_trunctfxf2 \
      -D__floatsitf=__glcc_floatsitf -D__floatunsitf=__glcc_floatunsitf \
      -D__floatditf=__glcc_floatditf -D__floatunditf=__glcc_floatunditf \
      -D__fixtfsi=__glcc_fixtfsi -D__fixunstfsi=__glcc_fixunstfsi \
      -D__fixtfdi=__glcc_fixtfdi -D__fixunstfdi=__glcc_fixunstfdi \
      -D__floattixf=__glcc_floattixf -D__floatuntixf=__glcc_floatuntixf \
      -D__fixxfti=__glcc_fixxfti -D__fixunsxfti=__glcc_fixunsxfti \
      -D__clzti2=__glcc_clzti2 \
      "$ROOT/rt/softfloat/$src.c" -o "$SF_D/$src.o"
  done
  ld -r "$LIB/glccrt.o" "$SF_D"/*.o -o "$LIB/glccrt-combined.o"
  mv "$LIB/glccrt-combined.o" "$LIB/glccrt.o"
  rm -rf "$SF_D"
  ;;
esac

# EDG's C++ runtime, built into the checkout's target dir by edg-sys.
# (Cargo build dirs are `build/edg-sys-<hash>/out/` or `build/edg-sys/<hash>/out/`
# depending on the cargo version.)
find_libc() {
  for profile in release debug; do
    [ -d "$ROOT/target/$profile" ] || continue
    find "$ROOT/target/$profile" -path '*/build/edg-sys*' -name libC.a -print -quit 2>/dev/null
  done | head -n1
}
LIBC_A="$(find_libc || true)"
if [ -z "$LIBC_A" ] && [ -f "$ROOT/edg/src/ccfe.c" ]; then
  cargo build --release -p glcc_cxx --features cxx --locked
  LIBC_A="$(find_libc || true)"
fi
if [ -n "$LIBC_A" ]; then
  cp "$LIBC_A" "$LIB/libC.a"
elif [ ! -f "$ROOT/edg/src/ccfe.c" ]; then
  echo "install.sh: EDG submodule missing; skipping libC.a (C++ will not link)" >&2
else
  echo "install.sh: libC.a not found after building glcc_cxx" >&2
  exit 1
fi
