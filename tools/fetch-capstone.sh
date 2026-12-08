#!/usr/bin/env bash
# Stage the pinned Capstone WebAssembly build used by the explorer's
# in-browser disassembler.
#
# The artifact is @alexaltea/capstone-js 5.0.9: the Capstone 5.0 line
# (cs_version() reports 5.0) compiled with Emscripten by capstone.js's
# build.py. We consume the published package instead of rebuilding it on
# every deploy; docs/explorer-disasm.md records the from-source rebuild steps.
#
# Usage: ./tools/fetch-capstone.sh [dest]
# The default destination is crates/glcc_explorer/vendor (gitignored).
set -euo pipefail
cd "$(dirname "$0")/.."

version=5.0.9
tarball_sha256=7fea57d3771377fbddb7c91110c45329c8b646c063b00a2684972392f9429313
js_sha256=cb88f8a55326cc19493db560a1d14809dc84fbe36e126d50b8acb84df2299ca8
wasm_sha256=2e71bc203418c273c10c9f21fece3a000a616c96810839dc83eda4c5ca86bf2e

dest=${1:-crates/glcc_explorer/vendor}
url="https://registry.npmjs.org/@alexaltea/capstone-js/-/capstone-js-${version}.tgz"

sha() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$@"
    else
        shasum -a 256 "$@"
    fi
}

verify() {
    printf '%s  %s\n' "$1" "$2" | sha -c - >/dev/null 2>&1
}

if [ -f "$dest/capstone.js" ] && [ -f "$dest/capstone.wasm" ] &&
    [ -f "$dest/capstone.LICENSE" ] &&
    verify "$js_sha256" "$dest/capstone.js" &&
    verify "$wasm_sha256" "$dest/capstone.wasm"; then
    echo "capstone ${version} already staged in $dest"
    exit 0
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

echo "fetching capstone ${version} from npm"
curl -fsSL "$url" -o "$tmp/capstone.tgz"
if ! verify "$tarball_sha256" "$tmp/capstone.tgz"; then
    echo "fetch-capstone.sh: tarball checksum mismatch" >&2
    exit 1
fi

mkdir -p "$dest"
tar -xzf "$tmp/capstone.tgz" -C "$dest" --strip-components=2 \
    package/dist/capstone.js package/dist/capstone.wasm
tar -xzf "$tmp/capstone.tgz" -C "$dest" --strip-components=1 package/LICENSE
mv "$dest/LICENSE" "$dest/capstone.LICENSE"

if ! verify "$js_sha256" "$dest/capstone.js" || ! verify "$wasm_sha256" "$dest/capstone.wasm"; then
    echo "fetch-capstone.sh: extracted files do not match the pinned checksums" >&2
    exit 1
fi
echo "capstone ${version} staged in $dest"
ls -lh "$dest/capstone.js" "$dest/capstone.wasm"
