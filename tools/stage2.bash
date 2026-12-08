#!/usr/bin/env bash
# Stage2 bootstrap probe: compile EDG's own sources with glcpp instead of the
# host C++ compiler, the way a gcc stage2 build recompiles the compiler with
# the compiler.
#
# Three source sets:
#   frontend  edg/src -- the EDG front end glcpp links against. This is the
#             interesting one: every failure is a glcpp bug (or a gap in the
#             C++/native backend).
#   runtime   edg/lib_src -- EDG's C++ runtime. Those sources are written to
#             be compiled by cpfe in `--building_runtime` mode against EDG's
#             own headers; the host build excludes the files that redefine
#             libstdc++ entities (see `build_runtime_with_host_cc` in
#             crates/edg-sys/build.rs) and this mode mirrors that list.
#   bridge    crates/edg-sys/bridge -- the C++ glue glcpp itself uses. Its
#             headers and the EDG IL types come from edg/src, so this mode
#             uses the frontend defines as well.
#
# Usage: tools/stage2.bash [frontend|runtime|bridge|link|all] [file ...]
#   link      compile EDG's front end and the bridge with the stage1 glcpp,
#             archive both, and link a stage2 glcpp against those archives
#             (needs a mingw Rust target on Windows hosts). Set
#             STAGE2_HOST_BRIDGE=1 to compile the bridge with edg-sys' host
#             C++ compiler instead.
# Env:   GLCPP       (default target/debug/glcpp)
#        STAGE2_OUT  (default target/stage2)
#        STAGE2_TARGET (default x86_64-pc-windows-gnu on Windows hosts,
#                       x86_64-unknown-linux-gnu elsewhere)
#        STAGE2_BACKEND (default native)
#        STAGE2_RUST_TARGET (default x86_64-pc-windows-gnu on Windows,
#                       STAGE2_TARGET elsewhere)
#        STAGE2_HOST_BRIDGE (default 0: the bridge is self-compiled too)
#        STAGE2_SKIP_COMPILE (default 0: reuse objects already in STAGE2_OUT)
#        STAGE2_JOBS (default: one per logical CPU; 1 compiles serially)
#        EDG_SYS_OUT  (default: the newest host-target edg-sys out dir)
#        AR           (default ar)
#
# `frontend`/`runtime`/`bridge`/`all` only compile. `link` performs the
# stage2 bootstrap end to end; run it again with GLCPP pointing at the
# stage2 binary for the stage3 fixpoint check (stage3 compiles EDG to the
# same objects as stage2, modulo __DATE__/__TIME__ and EDG's module ids).
set -u

cd "$(dirname "$0")/.."

# The stage2 link needs the mingw toolchain (gcc as cargo's linker, ar for
# the archive). A plain msys shell does not put it on PATH.
MINGW_BIN=${MINGW_BIN:-/mingw64/bin}
if [ -d "$MINGW_BIN" ]; then
  PATH="$MINGW_BIN:$PATH"
  export PATH
fi
# Likewise cargo lives under the Windows user profile, which a login msys
# shell does not include.
if ! command -v cargo >/dev/null 2>&1 && [ -n "${USERPROFILE:-}" ]; then
  cargo_bin=$(cygpath -u "$USERPROFILE" 2>/dev/null)/.cargo/bin
  if [ -d "$cargo_bin" ]; then
    PATH="$cargo_bin:$PATH"
    export PATH
  fi
fi
# edg-sys runs edg-cmakedef, which needs Python 3.
if ! command -v python3 >/dev/null 2>&1 && ! command -v python >/dev/null 2>&1 && ! command -v py >/dev/null 2>&1 && [ -n "${LOCALAPPDATA:-}" ]; then
  localapp=$(cygpath -u "$LOCALAPPDATA" 2>/dev/null)
  for d in "$localapp"/Programs/Python/Launcher "$localapp"/Programs/Python/Python*; do
    if [ -d "$d" ]; then
      PATH="$d:$PATH"
    fi
  done
  export PATH
fi

GLCPP=${GLCPP:-target/debug/glcpp}
OUT=${STAGE2_OUT:-target/stage2}
BACKEND=${STAGE2_BACKEND:-native}

# Each TU is an independent glcpp invocation with its own log and object, so
# a compile pass runs one job per logical CPU. NUMBER_OF_PROCESSORS is set on
# Windows (including MSYS/Cygwin, which may not have nproc).
detect_jobs() {
  if [ -n "${NUMBER_OF_PROCESSORS:-}" ]; then
    printf '%s' "$NUMBER_OF_PROCESSORS"
  elif command -v nproc >/dev/null 2>&1; then
    nproc
  elif command -v getconf >/dev/null 2>&1; then
    getconf _NPROCESSORS_ONLN 2>/dev/null || printf 1
  else
    printf 1
  fi
}

JOBS=${STAGE2_JOBS:-$(detect_jobs)}
case "$JOBS" in
  '' | *[!0-9]*) JOBS=1 ;;
esac
[ "$JOBS" -ge 1 ] || JOBS=1

host_windows() {
  case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*) return 0 ;;
    *) return 1 ;;
  esac
}

if host_windows; then
  TARGET=${STAGE2_TARGET:-x86_64-pc-windows-gnu}
else
  TARGET=${STAGE2_TARGET:-x86_64-unknown-linux-gnu}
fi

# Windows paths for -I/-o and for the build-script metadata: the tools are
# native Windows binaries and do not understand the /c/... spellings msys
# bash hands them. Relative paths are made absolute because build scripts
# run with the crate directory as their cwd.
winpath() {
  local p=$1
  case "$p" in
    /* | [A-Za-z]:[\\/]*) ;;
    *) p="$(pwd)/$p" ;;
  esac
  if host_windows; then
    cygpath -w "$p" 2>/dev/null || printf '%s' "$p"
  else
    printf '%s' "$p"
  fi
}

find_edg_out() {
  if [ -n "${EDG_SYS_OUT:-}" ]; then
    printf '%s' "$EDG_SYS_OUT"
    return
  fi
  # The stage1 glcpp is the host build (`target/debug`), so prefer the
  # defines it was built with over a cross-target build's out dir.
  local host_matches=() any_matches=()
  local f
  # Cargo names the build dir `edg-sys-<hash>` in current releases and
  # `edg-sys/<hash>` in older ones; accept both layouts.
  for f in target/debug/build/edg-sys*/out/cmake_defines.h \
           target/debug/build/edg-sys/*/out/cmake_defines.h \
           target/release/build/edg-sys*/out/cmake_defines.h \
           target/release/build/edg-sys/*/out/cmake_defines.h; do
    [ -f "$f" ] && host_matches+=("$f")
  done
  for f in target/*/build/edg-sys*/out/cmake_defines.h \
           target/*/build/edg-sys/*/out/cmake_defines.h; do
    [ -f "$f" ] && any_matches+=("$f")
  done
  local candidates=("${host_matches[@]}")
  if [ ${#candidates[@]} -eq 0 ]; then
    candidates=("${any_matches[@]}")
  fi
  [ ${#candidates[@]} -gt 0 ] || { echo "stage2: no edg-sys build output (build with --features cxx)" >&2; exit 2; }
  local newest=
  local newest_time=0
  for f in "${candidates[@]}"; do
    local t
    t=$(stat -c %Y "$f" 2>/dev/null || echo 0)
    if [ "$t" -ge "$newest_time" ]; then
      newest_time=$t
      newest=$(dirname "$f")
    fi
  done
  printf '%s' "$newest"
}

# The EDG front end is compiled as the host C++ compiler sees it, so the
# defines come from the generated cmake_defines.h rather than a command line.
# Two host-only knobs are overridden because glcpp is not MSVC:
#   * NATIVE_MULTIBYTE_CHARS_SUPPORTED_WITH_UNICODE -- host_envir.h requires
#     _MSC_VER when EDG_WIN32 is set, which the mingw target is, so only the
#     Windows-hosted build needs it.
#   * GNU_X86_ASM_EXTENSIONS_ALLOWED -- lang_feat.h derives it from the host
#     compiler's __x86_64, which MSVC spells _M_X64; build.rs pins it for
#     the same reason.
FRONTEND_DEFINES=(
  -DUSE_CMAKE_DEFINES
  -DGNU_X86_ASM_EXTENSIONS_ALLOWED=1
)
if host_windows; then
  FRONTEND_DEFINES+=(-DNATIVE_MULTIBYTE_CHARS_SUPPORTED_WITH_UNICODE=0)
fi

# Mirrors build_runtime_with_host_cc: the files that clash with the libstdc++
# headers glcpp links (placement new/delete, std::exception/-bad_alloc/
# -type_info) and c99_complex (needs the host __float128 keyword) are not part
# of the host runtime either.
RUNTIME_SKIP=(
  array_pdel array_pnew bad_alloc c99_complex eh_util exception
  placedel placenew typeinfo
)
RUNTIME_PREDEFINES=(
  -D__EDG_RUNTIME_USES_NAMESPACES=1
  -D__EDG_IA64_ABI=1
  -D__EDG_IA64_ABI_VARIANT_CTORS_AND_DTORS_RETURN_THIS=1
  -D__EDG_IA64_ABI_USE_INT_STATIC_INIT_GUARD=1
  -D__EDG_TYPE_TRAITS_ENABLED=1
  -D__EDG_CONSTEXPR_ENABLED__=1
  -D__EDG__=1
  -D__EDG_VERSION__=700
  -D__EDG_SIZE_TYPE__="unsigned long"
  -D__EDG_PTRDIFF_TYPE__=long
  -D__EDG_JMP_BUF_ELEMENT_TYPE="long long"
  -D__EDG_JMP_BUF_NUM_ELEMENTS=39
  -D__EDG_DELTA_TYPE=long
  -D__EDG_IA64_VTABLE_ENTRY_TYPE=long
  -D__EDG_VIRTUAL_FUNCTION_INDEX_TYPE=short
  -D__EDG_VAR_HANDLE_TYPE="unsigned short"
  -D__EDG_REGION_NUMBER_TYPE="unsigned short"
  -D__EDG_ETS_FLAG_TYPE="unsigned int"
  -D__EDG_NULL_EH_REGION_NUMBER=65535
  -D__EDG_LOWER_VARIABLE_LENGTH_ARRAYS=0
  -D__EDG_IA64_ABI_USE_VARIANT_ARRAY_COOKIES=1
  -D__EDG_ABI_COMPATIBILITY_VERSION=99999
  -D__EDG_ABI_CHANGES_FOR_RTTI=1
  -D__EDG_ABI_CHANGES_FOR_ARRAY_NEW_AND_DELETE=1
  -D__EDG_ABI_CHANGES_FOR_PLACEMENT_DELETE=1
  -D__EDG_BSD=0
  -D__EDG_SYSV=0
  -D__EDG_ANSIC=1
  -D__EDG_CPP11_IL_EXTENSIONS_SUPPORTED=1
  -D__EDG_HOST_HAS_FLOAT16_TYPE=1
  -D__EDG_FLOAT80_ENABLING_POSSIBLE=1
  -D__EDG_FLOAT128_ENABLING_POSSIBLE=1
  -D__EDG_INT128_EXTENSIONS_ALLOWED=1
  -D__EDG_BFLOAT16_ENABLING_POSSIBLE=0
  -DCHECKING=1
  -DDEBUG=1
)

mkdir -p "$OUT"

pass=0
fail=0
skipped=0
failed=()
skipped_names=()

compile_one() {
  local src=$1 log=$2 out_dir=$3
  shift 3
  local stem
  stem=$(basename "$src")
  stem=${stem%.c}
  stem=${stem%.cpp}
  local object
  object=$(winpath "$out_dir/$stem.o")
  if [ "$JOBS" -le 1 ]; then
    "$GLCPP" --target="$TARGET" -fbackend="$BACKEND" -c "$src" "$@" \
        -o "$object" >"$log" 2>&1
    record_result $? "$stem"
    return
  fi
  while [ ${#job_pids[@]} -ge "$JOBS" ]; do
    reap_job
  done
  "$GLCPP" --target="$TARGET" -fbackend="$BACKEND" -c "$src" "$@" \
      -o "$object" >"$log" 2>&1 </dev/null &
  job_pids+=("$!")
  job_stems+=("$stem")
}

record_result() {
  if [ "$1" -eq 0 ]; then
    pass=$((pass + 1))
  else
    fail=$((fail + 1))
    failed+=("$2")
  fi
}

# Background jobs cannot update the parent's counters, so the parent reaps
# them in launch order and tallies the exit status here.
job_pids=()
job_stems=()

reap_job() {
  local pid=${job_pids[0]} stem=${job_stems[0]}
  job_pids=("${job_pids[@]:1}")
  job_stems=("${job_stems[@]:1}")
  wait "$pid"
  record_result $? "$stem"
}

drain_jobs() {
  while [ ${#job_pids[@]} -gt 0 ]; do
    reap_job
  done
}

frontend_files() {
  if [ $# -gt 0 ]; then printf '%s\n' "$@"; else printf '%s\n' edg/src/*.c; fi
}

runtime_files() {
  local f base
  for f in edg/lib_src/*.c; do
    base=$(basename "$f" .c)
    if printf '%s\n' "${RUNTIME_SKIP[@]}" | grep -qx "$base"; then
      skipped=$((skipped + 1))
      skipped_names+=("$base")
      continue
    fi
    printf '%s\n' "$f"
  done
}

run_frontend() {
  local out_dir
  out_dir=$(find_edg_out)
  local includes=(-I "$(winpath edg/src)" -I "$(winpath "$out_dir")")
  while IFS= read -r f; do
    local extra=()
    # build.rs compiles the legacy C-generating back end separately: it
    # needs the portable EH lowering and inliner, and its `back_end` symbol
    # is renamed so both back ends fit in one binary.
    case "$(basename "${f%.c}")" in
      c_gen_be) extra=(-DDO_FULL_PORTABLE_EH_LOWERING=TRUE -DMINIMAL_INLINING=TRUE -Dback_end=c_gen_be_back_end) ;;
    esac
    compile_one "$f" "$OUT/$(basename "${f%.c}").log" "$OUT" "${FRONTEND_DEFINES[@]}" "${extra[@]}" "${includes[@]}"
  done < <(frontend_files "$@")
  drain_jobs
}

run_runtime() {
  local includes=(-I "$(winpath edg/lib_src)" -I "$(winpath edg/include_c++)" -I "$(winpath edg/include_c99)")
  while IFS= read -r f; do
    compile_one "$f" "$OUT/$(basename "${f%.c}").log" "$OUT" "${RUNTIME_PREDEFINES[@]}" "${includes[@]}"
  done < <(runtime_files)
  drain_jobs
}

bridge_files() {
  if [ $# -gt 0 ]; then printf '%s\n' "$@"; else printf '%s\n' crates/edg-sys/bridge/*.cpp; fi
}

run_bridge() {
  local out_dir=${BRIDGE_OUT:-$OUT}
  mkdir -p "$out_dir"
  local edg_out includes
  edg_out=$(find_edg_out)
  includes=(-I "$(winpath edg/src)" -I "$(winpath "$edg_out")")
  while IFS= read -r f; do
    local stem
    stem=$(basename "${f%.cpp}")
    compile_one "$f" "$out_dir/$stem.log" "$out_dir" "${FRONTEND_DEFINES[@]}" "${includes[@]}"
  done < <(bridge_files "$@")
  drain_jobs
}

# The stage2 archive is exactly the objects glcpp compiled for EDG's front
# end (including c_gen_be.o). Runtime objects would duplicate libstdc++
# symbols, so they are never archived.
stage2_members() {
  local f stem
  for f in edg/src/*.c; do
    stem=$(basename "$f")
    stem=${stem%.c}
    printf '%s\n' "$OUT/$stem.o"
  done
}

bridge_members() {
  local f stem
  for f in crates/edg-sys/bridge/*.cpp; do
    stem=$(basename "$f")
    stem=${stem%.cpp}
    printf '%s\n' "$BRIDGE_OUT/$stem.o"
  done
}

# Read object paths on stdin, verify they exist, and archive them into the
# named library. Prints the member count on success.
archive_objects() {
  local archive=$1 label=$2
  local ar=${AR:-ar}
  local members=() missing=0 f
  while IFS= read -r f; do
    if [ -f "$f" ]; then
      members+=("$(winpath "$f")")
    else
      echo "stage2: missing $label object $f" >&2
      missing=1
    fi
  done
  [ "$missing" -eq 0 ] || return 1
  [ ${#members[@]} -gt 0 ] || { echo "stage2: no $label objects" >&2; return 1; }
  rm -f "$archive"
  "$ar" rcs "$(winpath "$archive")" "${members[@]}" || return 1
  echo "stage2: archived ${#members[@]} $label objects -> $archive"
}

run_link() {
  local ar=${AR:-ar}
  if ! command -v "$ar" >/dev/null 2>&1; then
    echo "stage2: no ar found (set AR, or put the mingw toolchain on PATH)" >&2
    return 2
  fi

  local bridge_archive=
  if [ "${STAGE2_HOST_BRIDGE:-0}" = 1 ]; then
    echo "stage2: bridge stays with the host compiler (STAGE2_HOST_BRIDGE=1)"
  else
    BRIDGE_OUT="$OUT/bridge"
    bridge_archive="$OUT/libglcc_edg_bridge_stage2.a"
  fi

  if [ "${STAGE2_SKIP_COMPILE:-0}" = 1 ]; then
    echo "stage2: reusing objects in $OUT"
  else
    run_frontend "$@"
    if [ "$fail" -ne 0 ]; then
      echo "stage2: not linking: $fail compile failure(s)" >&2
      return 1
    fi
    if [ -n "$bridge_archive" ]; then
      run_bridge
      if [ "$fail" -ne 0 ]; then
        echo "stage2: not linking: $fail bridge compile failure(s)" >&2
        return 1
      fi
    fi
  fi

  local archive="$OUT/libglcc_edg_stage2.a"
  archive_objects "$archive" frontend < <(stage2_members) || return 1
  if [ -n "$bridge_archive" ]; then
    archive_objects "$bridge_archive" bridge < <(bridge_members) || return 1
  fi

  local rust_target built exe
  if host_windows; then
    rust_target=${STAGE2_RUST_TARGET:-x86_64-pc-windows-gnu}
    built="target/$rust_target/debug/glcpp.exe"
    exe=glcpp-stage2.exe
  else
    rust_target=${STAGE2_RUST_TARGET:-$TARGET}
    built="target/$rust_target/debug/glcpp"
    exe=glcpp-stage2
  fi
  echo "stage2: linking glcpp for $rust_target"
  local cargo=${CARGO:-cargo}
  if ! command -v "$cargo" >/dev/null 2>&1; then
    echo "stage2: no cargo found (set CARGO)" >&2
    return 2
  fi
  local stage2_env=(GLCPP_EDG_STAGE2_DIR="$(winpath "$OUT")")
  if [ -n "$bridge_archive" ]; then
    stage2_env+=(GLCPP_EDG_STAGE2_BRIDGE_DIR="$(winpath "$OUT")")
  fi
  env "${stage2_env[@]}" "$cargo" build -p glcc_cxx --features cxx --target "$rust_target" || return 1
  cp "$built" "$OUT/$exe" || return 1
  echo "stage2: wrote $OUT/$exe"
  # `--version` does not touch EDG, but it catches a broken link or a
  # missing runtime DLL on PATH before the slower end-to-end smoke test.
  if "$OUT/$exe" --version >/dev/null 2>&1; then
    echo "stage2: $exe runs"
  else
    echo "stage2: warning: $exe did not run (missing DLLs on PATH?)" >&2
  fi
}

mode=${1:-frontend}
shift || true
if [ "$JOBS" -gt 1 ]; then
  echo "stage2: $JOBS parallel compile jobs"
fi
case "$mode" in
  frontend) run_frontend "$@" ;;
  runtime)  run_runtime ;;
  bridge)   run_bridge "$@" ;;
  # link has its own compile phase; a failure must reach the caller
  # instead of being summarized as an empty compile run.
  link)     run_link "$@" || exit $? ;;
  all)      run_frontend "$@"; run_runtime; run_bridge ;;
  *) echo "stage2: unknown mode '$mode' (frontend|runtime|bridge|link|all)" >&2; exit 2 ;;
esac

echo "stage2 ($mode, $TARGET): $pass passed, $fail failed, $skipped skipped"
if [ ${#failed[@]} -gt 0 ]; then
  echo "failed: ${failed[*]}"
fi
if [ ${#skipped_names[@]} -gt 0 ]; then
  echo "skipped: ${skipped_names[*]}"
fi
[ "$fail" -eq 0 ]
