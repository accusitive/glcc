#!/usr/bin/env bash
# Compare the object trees two bootstrap stages produced.
#
# Usage: tools/stage2-compare.bash <stage-a-dir> <stage-b-dir>
#
# Both directories are either a `tools/stage2.bash link` output directory
# (front end objects at the top, bridge objects under `bridge/`) or a plain
# compile-mode output directory.
#
# The bootstrap fixpoint is exact bytes for almost every object. Two inputs
# legitimately vary between runs and are compared structurally instead:
#
#   * `.rodata` may differ: `fe_init.c` embeds `__DATE__`/`__TIME__`.
#   * Relocation/symbol names for internal-linkage template instances carry
#     EDG's "module id" (`_INTERNAL_<n>_<file>_<crc>`), whose CRC is derived
#     from the compilation time. The 8 hex digits are normalized before
#     comparing relocation records, and `.strtab` (their home on ELF) may
#     differ.
#
# Everything else -- `.text`, `.data`, `.rdata`, unwind tables, and every
# relocation offset/type/target -- must match byte for byte. The script
# needs `objcopy`, `objdump`, and `sha256sum` on PATH and exits nonzero on
# any mismatch or missing object.
set -u

if [ $# -ne 2 ]; then
  echo "usage: tools/stage2-compare.bash <stage-a-dir> <stage-b-dir>" >&2
  exit 2
fi
A=$1
B=$2

for tool in objcopy objdump sha256sum; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "stage2-compare: missing $tool (binutils/coreutils)" >&2
    exit 2
  fi
done

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

fail=0
exact=0
equivalent=0
differing=()

hash_file() {
  sha256sum <"$1" | cut -d' ' -f1
}

section_sizes() {
  objdump -h "$1" | sed -e '/^$/d' -e '/file format/d' -e 's/^[[:space:]]*//'
}

normalize_symbols() {
  # EDG appends a CRC to internal-linkage module ids: `_c_<crc>` for C
  # sources and `_cpp_<crc>` for C++ sources (the CRC follows the source
  # base name with the dot spelled as an underscore). The CRC is compile-
  # time derived, so compare the names with that one field erased. The
  # trailing group keeps the digit run that follows the CRC (a mangled
  # length prefix) intact.
  sed -E 's/(_c(pp)?_)[0-9a-f]{8}([0-9]|[^0-9a-f]|$)/\1<module-id>\3/g'
}

# compare_object <label> <a> <b>
compare_object() {
  local label=$1 a=$2 b=$3
  if [ ! -f "$b" ]; then
    echo "stage2-compare: $label: missing in $B" >&2
    fail=1
    return
  fi
  if [ "$(hash_file "$a")" = "$(hash_file "$b")" ]; then
    exact=$((exact + 1))
    return
  fi

  # Same sections in the same order and at the same sizes/offsets.
  if [ "$(section_sizes "$a")" != "$(section_sizes "$b")" ]; then
    echo "stage2-compare: $label: section layout differs" >&2
    fail=1
    return
  fi

  # Every section except the two documented nondeterministic ones must be
  # identical. `objcopy --only-section` yields the raw payload so padding
  # and headers do not mask or fake a difference. Only sections that carry
  # file contents are compared (`.bss`/`.note.GNU-stack` and friends are
  # NOBITS and have no payload to diff).
  local section
  for section in $(objdump -h "$a" | awk '/^ *[0-9]+ / { name=$2; next } /CONTENTS/ && name != "" { print name; name="" }'); do
    case "$section" in
      .rodata*|.strtab) continue ;;
    esac
    if ! objcopy -O binary --only-section="$section" "$a" "$tmp/a.bin" 2>/dev/null ||
       ! objcopy -O binary --only-section="$section" "$b" "$tmp/b.bin" 2>/dev/null; then
      echo "stage2-compare: $label: cannot dump $section" >&2
      fail=1
      return
    fi
    if [ "$(hash_file "$tmp/a.bin")" != "$(hash_file "$tmp/b.bin")" ]; then
      echo "stage2-compare: $label: $section differs" >&2
      fail=1
      return
    fi
  done

  # Relocation records: offsets, types, and target symbols. The header line
  # carries the file name, so drop it and the blank line before it.
  objdump -r "$a" | tail -n +3 | normalize_symbols >"$tmp/a.rel"
  objdump -r "$b" | tail -n +3 | normalize_symbols >"$tmp/b.rel"
  if [ "$(hash_file "$tmp/a.rel")" != "$(hash_file "$tmp/b.rel")" ]; then
    echo "stage2-compare: $label: relocations differ" >&2
    fail=1
    return
  fi

  equivalent=$((equivalent + 1))
  differing+=("$label")
}

compare_tree() {
  local sub=$1
  local dir_a dir_b
  if [ -n "$sub" ]; then
    dir_a="$A/$sub"
    dir_b="$B/$sub"
  else
    dir_a=$A
    dir_b=$B
  fi
  [ -d "$dir_a" ] || { echo "stage2-compare: no object directory $dir_a" >&2; fail=1; return; }
  local f name
  for f in "$dir_a"/*.o; do
    [ -f "$f" ] || continue
    name=$(basename "$f")
    compare_object "${sub:+$sub/}$name" "$f" "$dir_b/$name"
  done
  # Objects only in B are a set mismatch too.
  for f in "$dir_b"/*.o; do
    [ -f "$f" ] || continue
    name=$(basename "$f")
    if [ ! -f "$dir_a/$name" ]; then
      echo "stage2-compare: ${sub:+$sub/}$name: missing in $A" >&2
      fail=1
    fi
  done
}

echo "stage2-compare: $A vs $B"
compare_tree ""
if [ -d "$A/bridge" ] || [ -d "$B/bridge" ]; then
  compare_tree bridge
fi

echo "stage2-compare: $exact byte-identical, $equivalent layout-equivalent"
if [ ${#differing[@]} -gt 0 ]; then
  echo "stage2-compare: layout-equivalent: ${differing[*]}"
fi
[ "$fail" -eq 0 ]
