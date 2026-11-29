#!/usr/bin/env bash
# gnumake-fetch.bash — download a GNU make source tree for compatibility
# testing, without vendoring it in this repository.
#
# GNU make and its test suite are GPLv3+, while glcc is MIT/Apache-2.0.
# Keeping the suite in a build/cache directory (and never committing it)
# is the licensing boundary. The default location is under `target/`,
# which is already git-ignored.
#
# Usage:
#   tools/gnumake-fetch.bash [--version 4.4.1] [--dir DIR] [--force]
#
# Prints the source directory on stdout. Everything else goes to stderr,
# so `SRC=$(tools/gnumake-fetch.bash)` is usable from other scripts.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="${GNUMAKE_VERSION:-4.4.1}"
DEST="${GNUMAKE_CACHE:-$ROOT/target/gnumake-suite}"
FORCE=0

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
        --force|-f)
            FORCE=1
            shift
            ;;
        -h|--help)
            sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "gnumake-fetch: unknown option '$1'" >&2
            exit 2
            ;;
    esac
done

SRC="$DEST/make-$VERSION"

if [[ -f "$SRC/src/gnumake.h" && $FORCE -eq 0 ]]; then
    echo "$SRC"
    exit 0
fi

mkdir -p "$DEST"
if [[ $FORCE -eq 1 ]]; then
    rm -rf "$SRC" "$DEST/make-$VERSION.tar.gz"
fi

fetch_git() {
    command -v git >/dev/null 2>&1 || return 1
    echo "gnumake-fetch: cloning GNU make $VERSION into $SRC" >&2
    git clone --depth 1 --branch "$VERSION" \
        https://github.com/mirror/make.git "$SRC" >&2
}

fetch_tarball() {
    local url="https://ftp.gnu.org/gnu/make/make-$VERSION.tar.gz"
    local tar="$DEST/make-$VERSION.tar.gz"
    echo "gnumake-fetch: downloading $url" >&2
    if command -v curl >/dev/null 2>&1; then
        curl -fL --retry 3 -o "$tar" "$url"
    elif command -v wget >/dev/null 2>&1; then
        wget -O "$tar" "$url"
    else
        echo "gnumake-fetch: need git, curl, or wget" >&2
        return 1
    fi
    rm -rf "$SRC"
    tar -xzf "$tar" -C "$DEST"
    if [[ ! -d "$SRC" ]]; then
        # Some releases unpack as make-<version>.
        local unpacked
        unpacked="$(find "$DEST" -maxdepth 1 -type d -name "make-$VERSION*" ! -path "$SRC" | head -n1 || true)"
        if [[ -n "$unpacked" ]]; then
            mv "$unpacked" "$SRC"
        fi
    fi
}

if ! fetch_git; then
    rm -rf "$SRC"
    fetch_tarball
fi

if [[ ! -f "$SRC/src/gnumake.h" ]]; then
    echo "gnumake-fetch: $SRC does not look like a GNU make source tree" >&2
    exit 1
fi

echo "$SRC"
