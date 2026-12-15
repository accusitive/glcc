#!/usr/bin/env bash
# gas-testsuite.bash — fetch the GNU binutils assembler testsuite and
# differential-test glasm against GNU `as`.
#
# binutils and its testsuite are GPLv3+, while glcc is MIT/Apache-2.0.
# The suite is therefore downloaded into a git-ignored cache under
# `target/` and never committed here; that cache is the licensing
# boundary (same arrangement as tools/gcc-testsuite-fetch.bash).
# Only `gas/testsuite` is extracted from the release tarball.
#
# This is a differential assembly run, not the DejaGnu harness: for
# every `*.s` file in the selected subdirectories, assemble with GNU
# `as` and with glasm (GAS frontend), then compare every section's
# bytes and the relocation tables (offset, type, symbol/section,
# addend — local symbols normalized to their section). The flags on
# the sibling `.d` file's `#as:` line, when present, are passed to
# GNU `as` only (glasm has no `-march=` etc.); glasm always gets the
# selected architecture.
#
# Known scope limits, all reported as skips rather than failures:
#   - `*.S` files (need the C preprocessor) are not run.
#   - Files GNU `as` itself rejects are skipped: the suite's
#     error-message cases need DejaGnu's matching to judge fairly,
#     and some tests take their flags (e.g. `--32`) from DejaGnu
#     `.exp` files rather than `#as:` lines, so they are rejected
#     here for lack of those flags.
#   - 32-bit objects are skipped: glasm emits ELF64 only.
#   - ppc64 (big-endian) only: glasm has no little-endian PowerPC
#     frontend, so --target=ppc64le is rejected.
#   - `.include` needs the file's own directory (both assemblers run
#     there); glasm's GAS frontend has no `.include` support yet, so
#     such files show up as glasm failures until it grows one.
#
# Usage:
#   tools/gas-testsuite.bash [options] [pattern ...]
#
#   --target=ARCH     x86_64 | aarch64 | riscv64 | riscv32 | ppc64 (host arch)
#   --version=VER     binutils release (default 2.47)
#   --dir=DIR         download cache (default target/binutils-testsuite)
#   --subdir=NAME     corpus under gas/testsuite/gas (default per
#                     target: i386, aarch64, riscv; repeatable,
#                     comma-separated; e.g. macros,elf)
#   --as=CMD          reference assembler (auto-detected per target)
#   --glasm=BIN       glasm binary (default target/debug/glasm)
#   --as-flags=STR    extra flags for GNU `as` (word-split)
#   --fetch-only      download/extract only; print the suite directory
#   --list            list the selected files, then exit
#   --no-build        do not `cargo build -p glasm` first
#   --force           re-download and re-extract the tarball
#   -j N | --jobs=N   parallel jobs (default: nproc)
#   --timeout=S       per-file assembler timeout, seconds (default 30)
#   --allow=LIST      expected failures, comma-separated (repeatable);
#                     entries match a test label (subdir/name.s) or
#                     basename. The file below is loaded by default.
#   --allow-file=F    allowlist file (default: the target's own
#                     tools/gas-testsuite[-TARGET]-allowlist.txt)
#   --gen-allowlist   (re)write the allowlist from this run's failures
#   --keep-tmp        keep the per-test objects/logs
#   -v                verbose (also print passes and skips)
#
#   pattern           positional filters, matched as substrings of
#                     the label (e.g. `opcode`)
#
# Examples:
#   tools/gas-testsuite.bash                    # fetch + full host run
#   tools/gas-testsuite.bash opcode             # just the opcode tests
#   tools/gas-testsuite.bash --subdir=macros,elf
#   tools/gas-testsuite.bash --target=riscv64 --subdir=riscv
#
# Env overrides: BINUTILS_VERSION, BINUTILS_CACHE, BINUTILS_MIRROR,
# GLASM, AS, ALLOW (same format as --allow).

set -u
shopt -s nullglob

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="${BINUTILS_VERSION:-2.47}"
DEST="${BINUTILS_CACHE:-$ROOT/target/binutils-testsuite}"
TARGET_OPT=""
SUBDIR_LIST=()
AS_CMD="${AS:-}"
GLASM="${GLASM:-$ROOT/target/debug/glasm}"
AS_FLAGS_USER="${AS_FLAGS:-}"
JOBS="$(nproc 2>/dev/null || echo 8)"
TIMEOUT_S=30
BUILD=1
FETCH_ONLY=0
LIST_ONLY=0
FORCE=0
GEN_ALLOW=0
KEEP=""
VERBOSE=""
ALLOW_FILE="$ROOT/tools/gas-testsuite-allowlist.txt"
ALLOW_FILE_SET=0
ALLOW=()
PATTERNS=()
# Capture the env allowlist before the array above shadows the name.
if [[ -n "${ALLOW:-}" ]]; then ALLOW+=("$ALLOW"); fi

while (($#)); do
  case "$1" in
    --target=*) TARGET_OPT="${1#--target=}"; shift;;
    --target) TARGET_OPT="$2"; shift 2;;
    --version=*) VERSION="${1#--version=}"; shift;;
    --version) VERSION="$2"; shift 2;;
    --dir=*) DEST="${1#--dir=}"; shift;;
    --dir|-d) DEST="$2"; shift 2;;
    --subdir=*) SUBDIR_LIST+=("${1#--subdir=}"); shift;;
    --subdir) SUBDIR_LIST+=("$2"); shift 2;;
    --as=*) AS_CMD="${1#--as=}"; shift;;
    --as) AS_CMD="$2"; shift 2;;
    --glasm=*) GLASM="${1#--glasm=}"; shift;;
    --glasm) GLASM="$2"; shift 2;;
    --as-flags=*) AS_FLAGS_USER="${1#--as-flags=}"; shift;;
    --as-flags) AS_FLAGS_USER="$2"; shift 2;;
    --fetch-only) FETCH_ONLY=1; shift;;
    --list) LIST_ONLY=1; shift;;
    --no-build) BUILD=0; shift;;
    --force|-f) FORCE=1; shift;;
    -j|--jobs) JOBS="$2"; shift 2;;
    -j*) JOBS="${1#-j}"; shift;;
    --jobs=*) JOBS="${1#--jobs=}"; shift;;
    --timeout) TIMEOUT_S="$2"; shift 2;;
    --timeout=*) TIMEOUT_S="${1#--timeout=}"; shift;;
    --allow=*) ALLOW+=("${1#--allow=}"); shift;;
    --allow) ALLOW+=("$2"); shift 2;;
    --allow-file=*) ALLOW_FILE="${1#--allow-file=}"; ALLOW_FILE_SET=1; shift;;
    --allow-file) ALLOW_FILE="$2"; ALLOW_FILE_SET=1; shift 2;;
    --gen-allowlist) GEN_ALLOW=1; shift;;
    --keep-tmp) KEEP=1; shift;;
    -v|--verbose) VERBOSE=1; shift;;
    -h|--help)
      awk 'NR==1{next} /^#/{sub(/^# ?/,""); print; next} {exit}' "${BASH_SOURCE[0]}"
      exit 0;;
    -*) echo "gas-testsuite: unknown option '$1' (see --help)" >&2; exit 2;;
    *) PATTERNS+=("$1"); shift;;
  esac
done

# Split comma-separated allowlist entries.
norm=()
for e in "${ALLOW[@]}"; do for w in ${e//,/ }; do [[ -n "$w" ]] && norm+=("$w"); done; done
ALLOW=("${norm[@]}")

# Split --subdir values on commas.
SUBDIRS=()
for s in "${SUBDIR_LIST[@]}"; do
  for w in ${s//,/ }; do [[ -n "$w" ]] && SUBDIRS+=("$w"); done
done

# --- target resolution -------------------------------------------------

if [[ -z "$TARGET_OPT" ]]; then
  case "$(uname -m)" in
    x86_64) TARGET_OPT="x86_64";;
    aarch64|arm64) TARGET_OPT="aarch64";;
    riscv64) TARGET_OPT="riscv64";;
    riscv32) TARGET_OPT="riscv32";;
    *) echo "gas-testsuite: cannot infer the target from host arch '$(uname -m)'; pass --target=" >&2; exit 2;;
  esac
fi

case "$TARGET_OPT" in
  x86_64)
    GLASM_ARCH="x86_64"; DEF_SUBDIR="i386"
    REF_CANDIDATES="x86_64-linux-gnu-as";;
  aarch64)
    GLASM_ARCH="aarch64"; DEF_SUBDIR="aarch64"
    REF_CANDIDATES="aarch64-linux-gnu-as aarch64-none-elf-as";;
  riscv64)
    GLASM_ARCH="riscv64"; DEF_SUBDIR="riscv"
    REF_CANDIDATES="riscv64-linux-gnu-as riscv64-elf-as";;
  riscv32)
    GLASM_ARCH="riscv32"; DEF_SUBDIR="riscv"
    REF_CANDIDATES="riscv32-linux-gnu-as riscv32-elf-as";;
  ppc64|powerpc64)
    GLASM_ARCH="ppc64"; DEF_SUBDIR="ppc"
    REF_CANDIDATES="powerpc64-linux-gnu-as";;
  ppc64le|powerpc64le)
    echo "gas-testsuite: glasm has no little-endian PowerPC frontend; ppc64le is not supported" >&2
    exit 2;;
  *)
    echo "gas-testsuite: unknown target '$TARGET_OPT' (expected x86_64, aarch64, riscv64, riscv32 or ppc64)" >&2
    exit 2;;
esac
((${#SUBDIRS[@]})) || SUBDIRS=("$DEF_SUBDIR")

# Each target keeps its own allowlist so one target's known gaps do
# not mask (or pollute) another's baseline; --gen-allowlist writes
# the target's file. An explicit --allow-file replaces it entirely.
case "$GLASM_ARCH" in
  x86_64)  TARGET_ALLOW_FILE="$ROOT/tools/gas-testsuite-allowlist.txt";;
  aarch64) TARGET_ALLOW_FILE="$ROOT/tools/gas-testsuite-aarch64-allowlist.txt";;
  riscv32|riscv64) TARGET_ALLOW_FILE="$ROOT/tools/gas-testsuite-riscv64-allowlist.txt";;
  ppc64)   TARGET_ALLOW_FILE="$ROOT/tools/gas-testsuite-ppc64-allowlist.txt";;
  *)       TARGET_ALLOW_FILE="$ALLOW_FILE";;
esac
if ((ALLOW_FILE_SET)); then
  :
else
  ALLOW_FILE="$TARGET_ALLOW_FILE"
fi
if [[ -f "$ALLOW_FILE" ]]; then
  while IFS= read -r line; do
    line="${line%%#*}"
    for w in ${line//,/ }; do [[ -n "$w" ]] && ALLOW+=("$w"); done
  done < "$ALLOW_FILE"
elif ((ALLOW_FILE_SET)); then
  echo "gas-testsuite: allowlist file not found: $ALLOW_FILE" >&2
  exit 1
fi

# The host `as` is a valid reference only when it targets this arch;
# otherwise prefer the cross assemblers listed above.
HOST_ARCH="$(uname -m)"
[[ "$HOST_ARCH" == "arm64" ]] && HOST_ARCH="aarch64"
if [[ "$HOST_ARCH" == "$TARGET_OPT" ]]; then
  REF_CANDIDATES="$REF_CANDIDATES as"
fi

if [[ -z "$AS_CMD" ]]; then
  for c in $REF_CANDIDATES; do
    if command -v "$c" >/dev/null 2>&1; then AS_CMD="$c"; break; fi
  done
fi
if (( ! FETCH_ONLY && ! LIST_ONLY )); then
  [[ -n "$AS_CMD" ]] && command -v "$AS_CMD" >/dev/null 2>&1 || {
    echo "gas-testsuite: no reference assembler found (tried: $REF_CANDIDATES); install one or pass --as=CMD" >&2
    exit 1
  }
fi

# --- fetch the suite (never vendored; cache lives under target/) ------

case "$DEST" in
  "$ROOT"|"$ROOT"/*)
    case "$DEST" in
      "$ROOT"/target|"$ROOT"/target/*) ;;
      *) echo "gas-testsuite: warning: cache dir $DEST is inside the repo but outside target/;" >&2
         echo "gas-testsuite: the downloaded binutils suite is GPLv3+ — do not commit it" >&2;;
    esac;;
esac

SRC="$DEST/binutils-$VERSION"
SUITE="$SRC/gas/testsuite"
GASDIR="$SUITE/gas"
TARBALL="$DEST/binutils-$VERSION.tar.xz"

fetch_urls() {
    local path="$1"
    if [[ -n "${BINUTILS_MIRROR:-}" ]]; then
        printf '%s\n' "${BINUTILS_MIRROR%/}/$path"
    fi
    printf '%s\n' \
        "https://ftp.gnu.org/gnu/binutils/$path" \
        "https://mirrors.kernel.org/gnu/binutils/$path" \
        "https://sourceware.org/pub/binutils/releases/$path"
}

download() {
    local url
    while IFS= read -r url; do
        echo "gas-testsuite: downloading $url" >&2
        if command -v curl >/dev/null 2>&1; then
            curl -fL --retry 3 --connect-timeout 30 -o "$2.part" "$url" && mv "$2.part" "$2" && return 0
        elif command -v wget >/dev/null 2>&1; then
            wget -q -O "$2.part" "$url" && mv "$2.part" "$2" && return 0
        else
            echo "gas-testsuite: need curl or wget" >&2
            return 1
        fi
        rm -f "$2.part"
    done < <(fetch_urls "$1")
    return 1
}

fetch_one() {
    # $1 = path component, $2 = destination file; first success wins.
    local url
    while IFS= read -r url; do
        if command -v curl >/dev/null 2>&1; then
            curl -fsL --retry 2 --connect-timeout 30 -o "$2.part" "$url" 2>/dev/null \
                && mv "$2.part" "$2" && return 0
        elif command -v wget >/dev/null 2>&1; then
            wget -q -O "$2.part" "$url" 2>/dev/null && mv "$2.part" "$2" && return 0
        fi
        rm -f "$2.part"
    done < <(fetch_urls "$1")
    return 1
}

if [[ ! -d "$GASDIR" || $FORCE -eq 1 ]]; then
    mkdir -p "$DEST"
    if ((FORCE == 1)); then
        rm -rf "$SRC" "$TARBALL" "$DEST/binutils-$VERSION.sha512.sum"
    fi
    if [[ ! -f "$TARBALL" ]]; then
        download "binutils-$VERSION.tar.xz" "$TARBALL" || {
            echo "gas-testsuite: could not download binutils $VERSION" >&2
            exit 1
        }
    fi
    # Verify when a release checksum can be fetched. (binutils does
    # not publish a sha512.sum next to the tarballs the way GCC does,
    # so this normally warns; the .sig is a detached GnuPG signature.)
    SUM="$DEST/binutils-$VERSION.sha512.sum"
    [[ -s "$SUM" ]] || fetch_one "sha512.sum" "$SUM" 2>/dev/null || true
    if [[ -s "$SUM" ]] && command -v sha512sum >/dev/null 2>&1; then
        expected="$(awk -v f="binutils-$VERSION.tar.xz" '$2 == f {print $1; exit}' "$SUM")"
        if [[ -n "$expected" ]]; then
            actual="$(sha512sum "$TARBALL" | awk '{print $1}')"
            if [[ "$expected" != "$actual" ]]; then
                echo "gas-testsuite: checksum mismatch for $TARBALL" >&2
                echo "  expected $expected" >&2
                echo "  actual   $actual" >&2
                rm -f "$TARBALL"
                exit 1
            fi
            echo "gas-testsuite: checksum ok" >&2
        else
            echo "gas-testsuite: warning: no checksum entry for binutils-$VERSION.tar.xz" >&2
        fi
    else
        echo "gas-testsuite: warning: release checksum unavailable; not verifying" >&2
    fi
    command -v tar >/dev/null 2>&1 || {
        echo "gas-testsuite: need tar" >&2
        exit 1
    }
    if ! tar -tJf "$TARBALL" "binutils-$VERSION/gas/testsuite" >/dev/null 2>&1; then
        echo "gas-testsuite: $TARBALL does not contain gas/testsuite" >&2
        exit 1
    fi
    echo "gas-testsuite: extracting gas/testsuite from binutils $VERSION" >&2
    rm -rf "$SRC"
    if ! tar -xJf "$TARBALL" -C "$DEST" --wildcards "binutils-$VERSION/gas/testsuite/*"; then
        echo "gas-testsuite: extraction failed" >&2
        exit 1
    fi
fi

if [[ ! -d "$GASDIR" ]]; then
    echo "gas-testsuite: $GASDIR missing after fetch" >&2
    exit 1
fi

if ((FETCH_ONLY)); then
    echo "$SUITE"
    exit 0
fi

# --- select candidates --------------------------------------------------

CANDIDATES_TMP="$(mktemp "${TMPDIR:-/tmp}/gas-testsuite-candidates-XXXXXX")"
trap 'rm -f "$CANDIDATES_TMP"' EXIT
: > "$CANDIDATES_TMP"
SKIPPED_S_FILES=0
for sub in "${SUBDIRS[@]}"; do
  dir="$GASDIR/$sub"
  if [[ ! -d "$dir" ]]; then
    echo "gas-testsuite: warning: subdir '$sub' not present in binutils $VERSION; skipping" >&2
    continue
  fi
  while IFS= read -r f; do
    printf '%s %s\n' "${f#"$GASDIR"/}" "$f" >> "$CANDIDATES_TMP"
  done < <(find "$dir" -name '*.s' -type f | sort)
  n_S=$(find "$dir" -name '*.S' -type f | wc -l)
  SKIPPED_S_FILES=$((SKIPPED_S_FILES + n_S))
done

if ((${#PATTERNS[@]})); then
  FILTERED="${CANDIDATES_TMP}.filtered"
  : > "$FILTERED"
  while IFS= read -r line; do
    for p in "${PATTERNS[@]}"; do
      if [[ "$line" == *"$p"* ]]; then printf '%s\n' "$line" >> "$FILTERED"; break; fi
    done
  done < "$CANDIDATES_TMP"
  mv "$FILTERED" "$CANDIDATES_TMP"
fi

TOTAL=$(wc -l < "$CANDIDATES_TMP")
if ((LIST_ONLY)); then
  cat "$CANDIDATES_TMP"
  exit 0
fi
((TOTAL)) || { echo "no tests selected (subdirs: ${SUBDIRS[*]})"; exit 0; }
((SKIPPED_S_FILES)) && echo "note: $SKIPPED_S_FILES .S files skipped (need a preprocessor; only *.s are run)"

# --- build glasm and check tools ---------------------------------------

if ((BUILD)); then
  echo "building glasm..."
  (cd "$ROOT" && cargo build -p glasm 2>&1 | tail -2) || exit 1
fi
[[ -x "$GLASM" ]] || { echo "error: glasm binary not found: $GLASM (see --no-build)" >&2; exit 1; }
command -v python3 >/dev/null || { echo "error: python3 not found (compares the ELF objects)" >&2; exit 1; }
command -v timeout >/dev/null || { echo "error: timeout not found" >&2; exit 1; }

TMP="$(mktemp -d "${TMPDIR:-/tmp}/gas-testsuite-XXXXXX")"
BIN="$TMP/bin"; LOG="$TMP/log"; RES="$TMP/res"
mkdir -p "$BIN" "$LOG" "$RES"
if [[ -z "$KEEP" ]]; then
  trap 'rm -rf "$TMP" "$CANDIDATES_TMP"' EXIT
else
  echo "tmpdir: $TMP"
fi

# --- ELF comparator (sections + relocations, stdlib only) ----------------
# Exit codes: 0 match, 1 differ, 3 skip (GNU as output is not ELF64).

cat > "$TMP/compare.py" <<'PYEOF'
import struct
import sys

class Skip(Exception):
    pass

EXCLUDE_NAMES = {".symtab", ".strtab", ".shstrtab", ".comment",
                 ".note.GNU-stack", ".note.gnu.property"}
EXCLUDE_TYPES = {0, 2, 3, 4, 9}  # NULL, SYMTAB, STRTAB, RELA, REL
SHT_NOBITS = 8
SHN_UNDEF = 0
SHN_LORESERVE = 0xFF00


def getstr(data, tab_off, idx):
    start = tab_off + idx
    if start >= len(data):
        return ""
    end = data.find(b"\0", start)
    if end < 0:
        end = len(data)
    return data[start:end].decode("utf-8", "replace")


class Elf:
    def __init__(self, path):
        with open(path, "rb") as fh:
            self.data = fh.read()
        d = self.data
        if len(d) < 16 or d[:4] != b"\x7fELF":
            raise ValueError("not an ELF object")
        if d[4] != 2:
            raise Skip("GNU as output is not ELF64")
        if d[5] == 1:
            e = "<"
        elif d[5] == 2:
            e = ">"
        else:
            raise ValueError("unknown ELF data encoding")
        self.e = e
        (_typ, self.machine, _ver, _entry, _phoff, shoff, _flags,
         _ehsz, _phsz, _phnum, shentsize, shnum, shstrndx) = \
            struct.unpack_from(e + "HHIQQQIHHHHHH", d, 16)
        if shentsize == 0:
            shentsize = 64
        first = struct.unpack_from(e + "IIQQQQIIQQ", d, shoff)
        if shnum == 0:
            shnum = first[5]  # sh_size of section 0
        if shstrndx == 0xFFFF:
            shstrndx = first[6]  # sh_link of section 0
        self.sections = [struct.unpack_from(e + "IIQQQQIIQQ", d, shoff + i * shentsize)
                         for i in range(shnum)]
        shstr_off = self.sections[shstrndx][4] if 0 <= shstrndx < len(self.sections) else 0
        self.names = [getstr(d, shstr_off, s[0]) if shstr_off else "" for s in self.sections]

    def symbols(self, rela):
        # Symbols of the symtab `rela` links to: (name_off, info, shndx, value).
        d, e = self.data, self.e
        symsec = self.sections[rela[6]]
        strsec = self.sections[symsec[6]]
        entsize = symsec[9] or 24
        out = []
        for off in range(symsec[4], symsec[4] + symsec[5], entsize):
            nm, info, _other, shndx, value, _size = struct.unpack_from(e + "IBBHQQ", d, off)
            out.append((nm, info, shndx, value, strsec[4]))
        return out

    def sym_token(self, syms, idx, addend):
        if idx >= len(syms):
            return ("?", addend)
        nm, info, shndx, value, stroff = syms[idx]
        bind = info >> 4
        if shndx != SHN_UNDEF and shndx < SHN_LORESERVE and shndx < len(self.sections):
            if bind == 0:
                # Defined local: the section anchors it, so the symbol
                # value folds into the addend on both sides.
                return ("sec:" + self.names[shndx], addend + value)
            return ("sym:" + getstr(self.data, stroff, nm), addend)
        if (info & 0xF) == 3 and shndx < len(self.sections):  # STT_SECTION
            return ("sec:" + self.names[shndx], addend)
        return ("sym:" + getstr(self.data, stroff, nm), addend)

    def payloads(self):
        out = {}
        for sec, name in zip(self.sections, self.names):
            if sec[1] in EXCLUDE_TYPES or name in EXCLUDE_NAMES:
                continue
            if sec[1] == SHT_NOBITS:
                content = ("nobits", sec[5])
            else:
                content = self.data[sec[4]:sec[4] + sec[5]]
            out.setdefault(name, []).append(content)
        return out

    def relocs(self):
        out = {}
        d, e = self.data, self.e
        for sec in self.sections:
            if sec[1] not in (4, 9):  # SHT_RELA, SHT_REL
                continue
            tgt = sec[7]
            name = self.names[tgt] if tgt < len(self.names) else "#" + str(tgt)
            syms = self.symbols(sec)
            entsize = sec[9] or (24 if sec[1] == 4 else 16)
            entry = out.setdefault(name, [])
            for off in range(sec[4], sec[4] + sec[5], entsize):
                if sec[1] == 4:
                    roff, rinfo, add = struct.unpack_from(e + "QQq", d, off)
                else:
                    roff, rinfo = struct.unpack_from(e + "QQ", d, off)
                    add = 0
                token, eff = self.sym_token(syms, rinfo >> 32, add)
                entry.append((roff, rinfo & 0xFFFFFFFF, token, eff))
            entry.sort()
        return out


def first_diff_bytes(a, b):
    k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    ra = a[k:k + 4].hex() if k < len(a) else "-"
    rb = b[k:k + 4].hex() if k < len(b) else "-"
    return "len ref %d ours %d, first diff at %d: ref %s ours %s" % (len(a), len(b), k, ra, rb)


def main(argv):
    try:
        ref = Elf(argv[1])
    except Skip as ex:
        print("SKIP " + str(ex))
        return 3
    except (ValueError, OSError, struct.error) as ex:
        print("cannot parse GNU as output: %s" % ex)
        return 1
    try:
        ours = Elf(argv[2])
    except Skip as ex:
        print("glasm output is not ELF64 (%s)" % ex)
        return 1
    except (ValueError, OSError, struct.error) as ex:
        print("cannot parse glasm output: %s" % ex)
        return 1

    diffs = []
    if ref.machine != ours.machine:
        diffs.append("e_machine differs: ref %d ours %d" % (ref.machine, ours.machine))

    rp, op = ref.payloads(), ours.payloads()
    for name in sorted(set(rp) | set(op)):
        # An absent section is equivalent to an empty one: GNU as
        # emits an empty .bss unconditionally, glasm omits it.
        def norm(payload):
            if payload is None:
                return [b""]
            return [b"" if c == ("nobits", 0) else c for c in payload]
        if name not in op:
            if norm(op.get(name)) != norm(rp[name]):
                diffs.append("section %s only in GNU as" % name)
        elif name not in rp:
            if norm(rp.get(name)) != norm(op[name]):
                diffs.append("section %s only in glasm" % name)
        elif norm(rp[name]) != norm(op[name]):
            a, b = rp[name][0], op[name][0]
            if isinstance(a, tuple) or isinstance(b, tuple):
                diffs.append("section %s differs (nobits size: ref %s ours %s)" % (name, a, b))
            else:
                diffs.append("section %s differs (%s)" % (name, first_diff_bytes(a, b)))

    rr, orr = ref.relocs(), ours.relocs()
    for name in sorted(set(rr) | set(orr)):
        a, b = rr.get(name, []), orr.get(name, [])
        if a != b:
            detail = "count ref %d ours %d" % (len(a), len(b))
            for i, (x, y) in enumerate(zip(a, b)):
                if x != y:
                    detail = "reloc %d: ref %r ours %r" % (i, x, y)
                    break
            diffs.append("relocations for %s differ (%s)" % (name, detail))

    for line in diffs[:10]:
        print(line)
    if len(diffs) > 10:
        print("... and %d more differences" % (len(diffs) - 10))
    return 1 if diffs else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
PYEOF

# --- per-test runner ------------------------------------------------------

run_one() {
  local label="$1" src="$2"
  local srcdir base safe ref ours log_ref log_our log_cmp res line
  srcdir="$(dirname "$src")"
  base="$(basename "$src")"
  safe="$(printf '%s' "$label" | tr '/.' '__')"
  ref="$BIN/$safe.ref.o"
  ours="$BIN/$safe.our.o"
  log_ref="$LOG/$safe.ref.log"
  log_our="$LOG/$safe.our.log"
  log_cmp="$LOG/$safe.cmp.log"
  res="$RES/$safe.result"

  # Flags for GNU as from the sibling .d file's `#as:` line, if any.
  # Tokens that would defeat the harness (-o/-I) are dropped.
  local flags=() extra=() defsyms=()
  local dfile="${src%.s}.d"
  if [[ -f "$dfile" ]]; then
    line="$(grep -m1 '^#as:' "$dfile" 2>/dev/null || true)"
    if [[ -n "$line" ]]; then
      local tok skip_next=0 want_defsym=0
      read -ra extra <<< "${line#\#as:}"
      for tok in "${extra[@]}"; do
        if ((want_defsym)); then
          want_defsym=0
          defsyms+=("--defsym" "$tok")
          flags+=("$tok")
          continue
        fi
        if ((skip_next)); then skip_next=0; continue; fi
        case "$tok" in
          -o|-I|--output) skip_next=1;;      # harness supplies these
          -o*) ;;
          -I*) ;;
          --defsym=*) defsyms+=("$tok"); flags+=("$tok");;
          --defsym) want_defsym=1; flags+=("$tok");;
          *) flags+=("$tok");;
        esac
      done
    fi
  fi
  local user_flags=()
  if [[ -n "$AS_FLAGS_USER" ]]; then
    read -ra user_flags <<< "$AS_FLAGS_USER"
  fi

  (cd "$srcdir" && timeout "$TIMEOUT_S" "$AS_CMD" "${flags[@]}" "${user_flags[@]}" \
      -I "$srcdir" -o "$ref" "$src") >"$log_ref" 2>&1
  local st=$?
  if ((st == 124)); then
    echo "TIMEOUT $label gnu-as timeout (${TIMEOUT_S}s)" > "$res"
    echo "TIMEOUT $label (gnu as)"
    return
  elif ((st != 0)); then
    echo "SKIP_REF_FAIL $label" > "$res"
    [[ -n "$VERBOSE" ]] && echo "SKIP_REF_FAIL $label"
    return
  fi

  (cd "$srcdir" && timeout "$TIMEOUT_S" "$GLASM" --gas -a "$GLASM_ARCH" "${defsyms[@]}" \
      -o "$ours" "$src") >"$log_our" 2>&1
  st=$?
  if ((st == 124)); then
    echo "TIMEOUT $label glasm timeout (${TIMEOUT_S}s)" > "$res"
    echo "TIMEOUT $label (glasm)"
    return
  elif ((st != 0)); then
    local first
    first="$(head -n1 "$log_our" 2>/dev/null)"
    echo "FAIL_GLAM $label glasm failed: $first" > "$res"
    echo "FAIL_GLAM $label"
    return
  fi

  python3 "$TMP/compare.py" "$ref" "$ours" >"$log_cmp" 2>&1
  st=$?
  case $st in
    0)
      echo "PASS $label" > "$res"
      [[ -n "$VERBOSE" ]] && echo "PASS $label";;
    3)
      echo "SKIP_ELF32 $label $(head -n1 "$log_cmp")" > "$res"
      [[ -n "$VERBOSE" ]] && echo "SKIP_ELF32 $label";;
    1)
      echo "FAIL_DIFF $label $(head -n1 "$log_cmp")" > "$res"
      echo "FAIL_DIFF $label";;
    *)
      echo "FAIL_DIFF $label comparator error (exit $st)" > "$res"
      echo "FAIL_DIFF $label (comparator error $st)";;
  esac
}
export -f run_one
export BIN LOG RES GLASM AS_CMD GLASM_ARCH TIMEOUT_S VERBOSE TMP AS_FLAGS_USER

echo "running $TOTAL tests (target=$TARGET_OPT subdirs=${SUBDIRS[*]} ref=$AS_CMD jobs=$JOBS timeout=${TIMEOUT_S}s)"
xargs -P "$JOBS" -n 2 bash -c 'run_one "$@"' _ < "$CANDIDATES_TMP"

# --- aggregate --------------------------------------------------------------

allowed() {
  local label="$1" e
  for e in "${ALLOW[@]}"; do
    if [[ "$e" == "$label" || "$e" == "$(basename "$label")" ]]; then
      return 0
    fi
  done
  return 1
}

pass=0; fail_glam=0; fail_diff=0; timeouts=0; skip_ref=0; skip_elf32=0; known_fail=0
FAIL_LIST="$TMP/failures.txt"; : > "$FAIL_LIST"
KNOWN_LIST="$TMP/known-failures.txt"; : > "$KNOWN_LIST"
ALL_FAIL_LABELS="$TMP/all-failures.txt"; : > "$ALL_FAIL_LABELS"

for r in "$RES"/*.result; do
  [[ -f "$r" ]] || continue
  status="$(cut -d' ' -f1 "$r")"
  label="$(cut -d' ' -f2 "$r")"
  case "$status" in
    PASS)
      pass=$((pass+1))
      if allowed "$label"; then
        echo "note: allowlisted test $label PASSES now — remove it from the allowlist"
      fi;;
    FAIL_GLAM|FAIL_DIFF|TIMEOUT)
      echo "$label" >> "$ALL_FAIL_LABELS"
      if allowed "$label"; then
        known_fail=$((known_fail+1)); cat "$r" >> "$KNOWN_LIST"
      else
        case "$status" in
          FAIL_GLAM) fail_glam=$((fail_glam+1));;
          FAIL_DIFF) fail_diff=$((fail_diff+1));;
          TIMEOUT) timeouts=$((timeouts+1));;
        esac
        cat "$r" >> "$FAIL_LIST"
      fi;;
    SKIP_REF_FAIL) skip_ref=$((skip_ref+1));;
    SKIP_ELF32) skip_elf32=$((skip_elf32+1));;
  esac
done

grand_fail=$((fail_glam + fail_diff + timeouts))

if ((GEN_ALLOW)); then
  {
    echo "# Known glasm failures against the binutils $VERSION gas testsuite"
    echo "# (target $TARGET_OPT, subdirs: ${SUBDIRS[*]}). One label per line;"
    echo "# regenerate with: tools/gas-testsuite.bash --gen-allowlist"
    echo "# Labels only — the suite itself is never committed (GPLv3+)."
    sort -u "$ALL_FAIL_LABELS"
  } > "$ALLOW_FILE"
  echo "allowlist written to $ALLOW_FILE ($(sort -u "$ALL_FAIL_LABELS" | wc -l) entries; re-run to apply)"
fi

echo "----------------------------------------"
printf '%s: total: %d  pass: %d  fail: %d (glasm-fail: %d, diff: %d, timeout: %d)  known-fail: %d  skip-ref-fail: %d  skip-elf32: %d\n' \
  "$TARGET_OPT/${SUBDIRS[*]// /,}" "$TOTAL" "$pass" "$grand_fail" "$fail_glam" "$fail_diff" "$timeouts" "$known_fail" "$skip_ref" "$skip_elf32"

if [[ -s "$FAIL_LIST" ]]; then
  echo "--- failures ---"
  sort "$FAIL_LIST"
  cp "$FAIL_LIST" "$ROOT/gas-testsuite-failures.txt"
  echo "(full list also saved to $ROOT/gas-testsuite-failures.txt)"
fi
if [[ -s "$KNOWN_LIST" ]]; then
  echo "--- known failures (suppressed via allowlist) ---"
  sort "$KNOWN_LIST"
fi
if [[ -n "$KEEP" ]]; then
  echo "logs kept in $LOG"
fi

((grand_fail)) && exit 1 || exit 0
