#!/usr/bin/env bash
# Compile SQLite to WebAssembly with glcc (-fbackend=wasm) and with
# clang (wasm32-wasi reactor), run the same bench driver under
# node, verify identical checksums, and compare median times.
#
#   ./tools/sqlite-wasm-bench.bash [--opt=O2]
#
# Downloads the SQLite amalgamation and (if needed) wasi-sdk into
# target/sqlite-wasm-bench/ (cached). Needs: wget/unzip, node with
# WASI (node >= 20), a built glcc (set GLCC or build first).
# Exits non-zero on checksum mismatch, trap, or when glcc is
# more than 20% slower than clang.
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT=$(pwd)
OPT=O2
for a in "$@"; do
  case "$a" in
    --opt=*) OPT="${a#--opt=}" ;;
    *) echo "unknown argument: $a" >&2; exit 2 ;;
  esac
done

WORK="$ROOT/target/sqlite-wasm-bench"
mkdir -p "$WORK"

SQLITE_VERSION=3540100
SQLITE_DIR="$WORK/sqlite-amalgamation-$SQLITE_VERSION"
if [ ! -f "$SQLITE_DIR/sqlite3.c" ]; then
  echo "Downloading SQLite amalgamation $SQLITE_VERSION ..."
  (cd "$WORK" && wget -q "https://sqlite.org/2026/sqlite-amalgamation-$SQLITE_VERSION.zip" \
    && unzip -qo "sqlite-amalgamation-$SQLITE_VERSION.zip" \
    && rm "sqlite-amalgamation-$SQLITE_VERSION.zip")
fi

# A wasi clang: $WASI_CLANG wins, then wasi-sdk in PATH/cache,
# else download wasi-sdk into the cache dir.
WASI_SDK_VERSION=25.0
WASI_SDK_DIR="$WORK/wasi-sdk-$WASI_SDK_VERSION"
find_wasi_clang() {
  if [ -n "${WASI_CLANG:-}" ] && [ -x "${WASI_CLANG:-}" ]; then echo "$WASI_CLANG"; return; fi
  if [ -x "$WASI_SDK_DIR/bin/clang" ]; then echo "$WASI_SDK_DIR/bin/clang"; return; fi
  if command -v wasm32-wasi-clang >/dev/null 2>&1; then command -v wasm32-wasi-clang; return; fi
  return 1
}
if ! WASI_CLANG=$(find_wasi_clang); then
  echo "Downloading wasi-sdk $WASI_SDK_VERSION ..."
  (cd "$WORK" && wget -q "https://github.com/WebAssembly/wasi-sdk/releases/download/wasi-sdk-${WASI_SDK_VERSION%%.*}/wasi-sdk-$WASI_SDK_VERSION-x86_64-linux.tar.gz" \
    && tar -xzf "wasi-sdk-$WASI_SDK_VERSION-x86_64-linux.tar.gz" \
    && rm "wasi-sdk-$WASI_SDK_VERSION-x86_64-linux.tar.gz")
  WASI_CLANG=$(find_wasi_clang)
fi
WASI_SYSROOT="$WASI_SDK_DIR/share/wasi-sysroot"
if [ ! -d "$WASI_SYSROOT" ]; then
  # PATH wasi-sdk layout fallback (share/wasi-sysroot next to bin/).
  WASI_SYSROOT="$(dirname "$(dirname "$WASI_CLANG")")/share/wasi-sysroot"
fi

GLCC=${GLCC:-"$ROOT/target/debug/glcc"}
[ -x "$GLCC" ] || { echo "glcc not found at $GLCC (cargo build or set GLCC=...)" >&2; exit 1; }
command -v node >/dev/null 2>&1 || { echo "node not found in PATH (needed to run the modules)" >&2; exit 1; }

DEFINES="-DSQLITE_THREADSAFE=0 -DSQLITE_DISABLE_INTRINSIC -DSQLITE_OMIT_LOAD_EXTENSION"
WRAPPER="$WORK/wrapper.c"
{
  echo "#include \"sqlite-amalgamation-$SQLITE_VERSION/sqlite3.c\""
  cat "$ROOT/tools/sqlite-wasm-bench-driver.c"
} > "$WRAPPER"

echo "Preprocessing (wasi clang -E) ..."
"$WASI_CLANG" -E --sysroot="$WASI_SYSROOT" $DEFINES -I "$SQLITE_DIR" "$WRAPPER" > "$WORK/wrapper.pp.c"

echo "Building glcc wasm (-$OPT) ..."
timeout 1800 "$GLCC" --target=wasm32-unknown-unknown "-$OPT" -fbackend=wasm \
  -c "$WORK/wrapper.pp.c" -o "$WORK/bench-glcc.wasm"

echo "Building clang wasm32-wasi reactor (-$OPT) ..."
"$WASI_CLANG" --sysroot="$WASI_SYSROOT" -target wasm32-wasi -mexec-model=reactor "-$OPT" \
  $DEFINES -I "$SQLITE_DIR" "$WRAPPER" \
  -Wl,--export=bench_run -o "$WORK/bench-clang.wasm"

echo "Running bench (node) ..."
node "$ROOT/tools/sqlite-wasm-bench.mjs" "$WORK/bench-glcc.wasm" "$WORK/bench-clang.wasm"
