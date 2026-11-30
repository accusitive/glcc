#!/usr/bin/env bash
# gcc-testsuite-fetch.bash — download a GCC source release and extract only
# its C++ testsuite directories, without vendoring them in this repository.
#
# GCC and its testsuite are GPLv3+, while glcc is MIT/Apache-2.0. Keeping
# the suite in a build/cache directory (and never committing it) is the
# licensing boundary. The default location is under `target/`, which is
# already git-ignored.
#
# Only the testsuite directories are unpacked (the full GCC tree is close
# to a gigabyte; the extracted tests are a few tens of megabytes).
#
# Usage:
#   tools/gcc-testsuite-fetch.bash [--version 14.2.0] [--dir DIR]
#                                  [--dirs "g++.dg g++.old-deja"] [--force]
#
# Prints the testsuite directory (the one containing g++.dg/) on stdout.
# Everything else goes to stderr, so `SUITE=$(tools/gcc-testsuite-fetch.bash)`
# is usable from other scripts.
#
# Directories absent from a given release are skipped with a warning
# (GCC 14 has g++.dg, g++.old-deja and g++.target; older trees also ship
# g++.abi).
#
# Env overrides: GCC_VERSION, GCC_TESTS_CACHE, GCC_TESTS_MIRROR.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="${GCC_VERSION:-14.2.0}"
DEST="${GCC_TESTS_CACHE:-$ROOT/target/gcc-testsuite}"
FORCE=0
DIRS="${GCC_TESTS_DIRS:-g++.dg}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --version|-v)
            VERSION="$2"
            shift 2
            ;;
        --dir|-d)
            DEST="$2"
            shift 2
            ;;
        --dirs)
            DIRS="$2"
            shift 2
            ;;
        --force|-f)
            FORCE=1
            shift
            ;;
        -h|--help)
            sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "gcc-testsuite-fetch: unknown option '$1'" >&2
            exit 2
            ;;
    esac
done

SRC="$DEST/gcc-$VERSION"
SUITE="$SRC/gcc/testsuite"
TARBALL="$DEST/gcc-$VERSION.tar.xz"

# The directories are extracted independently, so a cache made with
# --dirs "g++.dg" can later be extended with g++.old-deja.
missing=0
for d in $DIRS; do
    [[ -d "$SUITE/$d" ]] || missing=1
done
if ((missing == 0)); then
    echo "$SUITE"
    exit 0
fi

mkdir -p "$DEST"
if ((FORCE == 1)); then
    rm -rf "$SRC" "$TARBALL" "$DEST/gcc-$VERSION.sha512.sum"
fi

fetch_urls() {
    local path="$1"
    if [[ -n "${GCC_TESTS_MIRROR:-}" ]]; then
        printf '%s\n' "${GCC_TESTS_MIRROR%/}/$path"
    fi
    printf '%s\n' \
        "https://ftp.gnu.org/gnu/gcc/gcc-$VERSION/$path" \
        "https://mirrors.kernel.org/gnu/gcc/gcc-$VERSION/$path" \
        "https://gcc.gnu.org/pub/gcc/releases/gcc-$VERSION/$path"
}

download() {
    local url
    while IFS= read -r url; do
        echo "gcc-testsuite-fetch: downloading $url" >&2
        if command -v curl >/dev/null 2>&1; then
            curl -fL --retry 3 --connect-timeout 30 -o "$2.part" "$url" && mv "$2.part" "$2" && return 0
        elif command -v wget >/dev/null 2>&1; then
            wget -q -O "$2.part" "$url" && mv "$2.part" "$2" && return 0
        else
            echo "gcc-testsuite-fetch: need curl or wget" >&2
            return 1
        fi
        rm -f "$2.part"
    done < <(fetch_urls "$1")
    return 1
}

if [[ ! -f "$TARBALL" ]]; then
    download "gcc-$VERSION.tar.xz" "$TARBALL" || {
        echo "gcc-testsuite-fetch: could not download GCC $VERSION" >&2
        exit 1
    }
fi

# Verify against the release checksum when it can be fetched. The tests are
# compiled and executed, so a corrupted/MITM'd tarball is worth rejecting.
# GCC publishes sha512.sum beside the release tarballs (the .tar.xz.sig
# next to them is a detached GnuPG signature, not a checksum).
SUM="$DEST/gcc-$VERSION.sha512.sum"
fetch_sum() {
    local base
    while IFS= read -r base; do
        echo "gcc-testsuite-fetch: fetching $base/sha512.sum" >&2
        if command -v curl >/dev/null 2>&1; then
            curl -fsL --retry 3 --connect-timeout 30 -o "$SUM.part" "$base/sha512.sum" \
                && mv "$SUM.part" "$SUM" && return 0
        elif command -v wget >/dev/null 2>&1; then
            wget -q -O "$SUM.part" "$base/sha512.sum" \
                && mv "$SUM.part" "$SUM" && return 0
        fi
        rm -f "$SUM.part"
    done < <(printf '%s\n' "https://gcc.gnu.org/pub/gcc/releases/gcc-$VERSION")
    return 1
}
[[ -s "$SUM" ]] || fetch_sum 2>/dev/null || true
if [[ -s "$SUM" ]] && command -v sha512sum >/dev/null 2>&1; then
    expected="$(awk -v f="gcc-$VERSION.tar.xz" '$2 == f {print $1; exit}' "$SUM")"
    if [[ -n "$expected" ]]; then
        actual="$(sha512sum "$TARBALL" | awk '{print $1}')"
        if [[ "$expected" != "$actual" ]]; then
            echo "gcc-testsuite-fetch: checksum mismatch for $TARBALL" >&2
            echo "  expected $expected" >&2
            echo "  actual   $actual" >&2
            rm -f "$TARBALL"
            exit 1
        fi
        echo "gcc-testsuite-fetch: checksum ok" >&2
    else
        echo "gcc-testsuite-fetch: warning: no checksum entry for gcc-$VERSION.tar.xz" >&2
    fi
else
    echo "gcc-testsuite-fetch: warning: release checksum unavailable; not verifying" >&2
fi

command -v tar >/dev/null 2>&1 || {
    echo "gcc-testsuite-fetch: need tar" >&2
    exit 1
}

top="gcc-$VERSION"
extracted=0
for d in $DIRS; do
    if [[ -d "$SUITE/$d" ]]; then
        extracted=1
        continue
    fi
    # Some directories do not exist in every release (e.g. g++.abi).
    if ! tar -tJf "$TARBALL" "$top/gcc/testsuite/$d" >/dev/null 2>&1; then
        echo "gcc-testsuite-fetch: $d is not present in GCC $VERSION; skipping" >&2
        continue
    fi
    echo "gcc-testsuite-fetch: extracting gcc/testsuite/$d" >&2
    if ! tar -xJf "$TARBALL" -C "$DEST" --wildcards "$top/gcc/testsuite/$d/*"; then
        echo "gcc-testsuite-fetch: extraction of $d failed" >&2
        exit 1
    fi
    if [[ ! -d "$SUITE/$d" ]]; then
        echo "gcc-testsuite-fetch: $SUITE/$d missing after extraction" >&2
        exit 1
    fi
    extracted=1
done

if ((extracted == 0)); then
    echo "gcc-testsuite-fetch: none of the requested directories exist in GCC $VERSION" >&2
    exit 1
fi

echo "$SUITE"
