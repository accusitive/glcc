#!/usr/bin/env bash
# gxx-testsuite.bash — run GCC's C++ testsuite (g++.dg) through glcpp.
#
# The testsuite is GPLv3+ and is NOT vendored here: this script downloads
# the selected directories into target/gcc-testsuite through
# tools/gcc-testsuite-fetch.bash (checksum-verified, never committed).
#
# Each *.C file is read for its DejaGNU directives:
#   dg-do run        compile, link, execute; success (and dg-output, when
#                    present) decides PASS. dg-shouldfail flips the exit
#                    status expectation.
#   dg-do compile    compile only. A test with dg-error/dg-excess-errors
#                    passes when the compiler rejects it.
#   everything else  assemble/link/preprocess, dg-final, diagnostics-only
#                    (dg-warning/dg-message without dg-error), plugin/LTO/
#                    module/sanitizer tests, subdirectories with their own
#                    .exp harness (coroutines, gomp, tm, ...), and target
#                    selectors this runner does not understand are SKIPped
#                    with a reason.
#
# Tests whose result is defined by a GCC optimizer pass glcc does not
# implement are skipped individually: the -fipa-icf cases that assert
# identical functions/constants were merged, and the -flifetime-dse
# cases that assert stores were eliminated at object lifetime boundaries.
# Other tests carrying those options (lifetime-dse8, store-merging-*)
# do not depend on the transform and still run.
#
# Target selectors are evaluated for the host triple and for the
# C++ standard the test asks for. A test with no explicit -std runs once
# at the newest standard its selector requires (C++17 otherwise), instead
# of GCC's full {98,14,17,20} sweep.
#
# Usage:
#   ./tools/gxx-testsuite.bash [options] [pattern ...]
#
#   pattern filters by path substring (e.g. expr, pr1234, cpp20).
#   -j N                     parallel jobs (default: nproc)
#   --compile-timeout S      per-compile limit (default 60)
#   --timeout S              per-run limit (default 20)
#   --dirs "g++.dg ..."      testsuite directories (default: g++.dg)
#   --suite DIR              use an existing GCC testsuite dir
#   --version V              GCC release to fetch (default 14.2.0)
#   --no-build               do not run cargo
#   --keep-tmp               keep logs and binaries
#   --limit N                stop after N selected tests
#   --list                   report selection/skip counts without compiling
#   --allow FILE             known-failure list, one label per line
#                            (repeatable; # comments, blank lines ignored)
#   -v, --verbose            print PASS lines too
#
# Env overrides: GLCPP (default target/debug/glcpp), GCC_VERSION,
# GLCPP_TEST_FLAGS (extra compiler flags), ALLOW (paths, like --allow).
#
# Labels are paths relative to the testsuite directory (g++.dg/foo.C);
# an allow entry also matches the label without .C and its basename.

set -u
shopt -s nullglob globstar
# Bash 5.2 expands `&` in ${var//pat/rep}; the selector normalizer
# substitutes literal "&&" tokens.
shopt -u patsub_replacement 2>/dev/null || true

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GLCPP="${GLCPP:-$ROOT/target/debug/glcpp}"
VERSION="${GCC_VERSION:-14.2.0}"
DIRS="${GCC_TESTS_DIRS:-g++.dg}"
SUITE_OPT=""
JOBS="$(nproc 2>/dev/null || echo 8)"
CTIMEOUT=60
RTIMEOUT=20
BUILD=1
KEEP=""
VERBOSE=""
LIST=""
LIMIT=0
ALLOW_ARGS=()
PATTERNS=()

if [[ -n "${ALLOW:-}" ]]; then
    ALLOW_ARGS+=("$ALLOW")
fi

while (($#)); do
    case "$1" in
        -j|--jobs) JOBS="$2"; shift 2;;
        -j*) JOBS="${1#-j}"; shift;;
        --compile-timeout) CTIMEOUT="$2"; shift 2;;
        --timeout) RTIMEOUT="$2"; shift 2;;
        --dirs) DIRS="$2"; shift 2;;
        --suite) SUITE_OPT="$2"; shift 2;;
        --version|-V) VERSION="$2"; shift 2;;
        --no-build) BUILD=0; shift;;
        --keep-tmp) KEEP=1; shift;;
        --limit) LIMIT="$2"; shift 2;;
        --list) LIST=1; shift;;
        --allow) ALLOW_ARGS+=("$2"); shift 2;;
        --allow=*) ALLOW_ARGS+=("${1#--allow=}"); shift;;
        -v|--verbose) VERBOSE=1; shift;;
        -h|--help) sed -n '2,/^$/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0;;
        -*) echo "unknown option: $1 (see --help)" >&2; exit 2;;
        *) PATTERNS+=("$1"); shift;;
    esac
done

if ((BUILD)); then
    echo "building glcpp..."
    (cd "$ROOT" && cargo build -p glcc_cxx --features cxx 2>&1 | tail -2) || exit 1
fi

# Resolve the compiler before any test cd's away from the repo.
if [[ "$GLCPP" != /* ]]; then
    if command -v realpath >/dev/null 2>&1; then
        GLCPP="$(realpath -m "$GLCPP")"
    else
        GLCPP="$(cd "$(dirname "$GLCPP")" 2>/dev/null && pwd)/$(basename "$GLCPP")"
    fi
fi
if [[ -z "$LIST" ]]; then
    [[ -x "$GLCPP" ]] || { echo "error: glcpp binary not found: $GLCPP" >&2; exit 1; }
fi
command -v timeout >/dev/null || { echo "error: 'timeout' not found" >&2; exit 1; }
command -v awk >/dev/null || { echo "error: 'awk' not found" >&2; exit 1; }
[[ -f "$ROOT/tools/gxx-dg.awk" ]] || { echo "error: tools/gxx-dg.awk missing" >&2; exit 1; }

if [[ -n "$SUITE_OPT" ]]; then
    SUITE="$SUITE_OPT"
    [[ -d "$SUITE" ]] || { echo "error: testsuite directory not found: $SUITE" >&2; exit 1; }
else
    echo "fetching GCC $VERSION testsuite (cached under target/)..."
    SUITE="$("$ROOT/tools/gcc-testsuite-fetch.bash" --version "$VERSION" --dirs "$DIRS")" || exit 1
fi
SUITE="$(cd "$SUITE" && pwd)"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/glcc-gxx-XXXXXX")"
BIN="$TMP/bin"; LOG="$TMP/log"; RES="$TMP/res"; META="$TMP/meta"; RUN="$TMP/run"
mkdir -p "$BIN" "$LOG" "$RES" "$META" "$RUN"
if [[ -z "$KEEP" ]]; then
    trap 'rm -rf "$TMP"' EXIT
else
    echo "tmpdir: $TMP"
fi

# ---- known-failure allowlist ------------------------------------------------
ALLOW=()
for spec in "${ALLOW_ARGS[@]}"; do
    if [[ -f "$spec" ]]; then
        while IFS= read -r line; do
            line="${line%%#*}"
            line="$(printf '%s' "$line" | tr -d '[:space:]')"
            [[ -n "$line" ]] && ALLOW+=("$line")
        done < "$spec"
    else
        for word in ${spec//,/ }; do
            ALLOW+=("$word")
        done
    fi
done

is_allowed() {
    local label="$1" noext="${1%.*}" base="${1##*/}"
    base="${base%.*}"
    local p
    for p in "${ALLOW[@]}"; do
        [[ "$p" == "$label" || "$p" == "$noext" || "$p" == "$base" ]] && return 0
    done
    return 1
}

# ---- DejaGNU target-selector evaluation -------------------------------------
# Tri-state: SEL_VAL is true/false/unknown. Expressions use &&, ||, ! and
# implicit OR between adjacent operands (braces are grouping).
SEL_TOK=()
SEL_I=0
SEL_VAL=unknown
STD_LEVEL=2017
HOST_TRIPLE="$(gcc -dumpmachine 2>/dev/null)"
[[ -n "$HOST_TRIPLE" ]] || HOST_TRIPLE="$(uname -m)-unknown-linux-gnu"

and3() {
    if [[ "$1" == false || "$2" == false ]]; then SEL_VAL=false
    elif [[ "$1" == unknown || "$2" == unknown ]]; then SEL_VAL=unknown
    else SEL_VAL=true; fi
}

or3() {
    if [[ "$1" == true || "$2" == true ]]; then SEL_VAL=true
    elif [[ "$1" == unknown || "$2" == unknown ]]; then SEL_VAL=unknown
    else SEL_VAL=false; fi
}

not3() {
    case "$1" in
        true) SEL_VAL=false;;
        false) SEL_VAL=true;;
        *) SEL_VAL=unknown;;
    esac
}

# Map a C++ standard spelling to a year; empty on no match.
cxx_year() {
    local v="${1#gnu}"
    case "$v" in
        c++98|c++03) echo 1998;;
        c++0x|c++11) echo 2011;;
        c++1y|c++14) echo 2014;;
        c++1z|c++17) echo 2017;;
        c++2a|c++20) echo 2020;;
        c++2b|c++23) echo 2023;;
        c++2c|c++26) echo 2026;;
        *) echo "";;
    esac
}

eval_atom() {
    local atom="$1" year suffix base
    case "$atom" in
        ""|target) SEL_VAL=unknown; return;;
        native|c++|lp64|int128|int32|int64) SEL_VAL=true; return;;
        ilp32|ia32) SEL_VAL=false; return;;
        concepts) [[ "$STD_LEVEL" -ge 2020 ]] && SEL_VAL=true || SEL_VAL=false; return;;
        c++98|c++03|c++0x|c++11|c++1y|c++14|c++1z|c++17|c++2a|c++20|c++2b|c++23|c++2c|c++26)
            year="$(cxx_year "$atom")"
            [[ "$STD_LEVEL" -ge "$year" ]] && SEL_VAL=true || SEL_VAL=false
            return;;
    esac
    base="$atom"
    suffix=""
    if [[ "$atom" == *_only ]]; then base="${atom%_only}"; suffix=only
    elif [[ "$atom" == *_down ]]; then base="${atom%_down}"; suffix=down
    fi
    year="$(cxx_year "$base")"
    if [[ -n "$year" ]]; then
        case "$suffix" in
            only) [[ "$STD_LEVEL" -eq "$year" ]] && SEL_VAL=true || SEL_VAL=false;;
            down) [[ "$STD_LEVEL" -le "$year" ]] && SEL_VAL=true || SEL_VAL=false;;
            *) [[ "$STD_LEVEL" -ge "$year" ]] && SEL_VAL=true || SEL_VAL=false;;
        esac
        return
    fi
    case "$HOST_TRIPLE" in
        $atom) SEL_VAL=true;;
        *)
            # A glob is a target triple that does not match; a bare name
            # is a feature (tls, weak, sse4, ...) this runner cannot
            # query, so leave it unknown rather than guessing false.
            case "$atom" in
                *'*'*|*'?'*) SEL_VAL=false;;
                *) SEL_VAL=unknown;;
            esac
            ;;
    esac
}

sel_not() {
    if [[ "${SEL_TOK[$SEL_I]:-}" == "!" ]]; then
        SEL_I=$((SEL_I + 1))
        sel_not
        not3 "$SEL_VAL"
    elif [[ "${SEL_TOK[$SEL_I]:-}" == "(" ]]; then
        SEL_I=$((SEL_I + 1))
        sel_or
        if [[ "${SEL_TOK[$SEL_I]:-}" == ")" ]]; then
            SEL_I=$((SEL_I + 1))
        else
            SEL_VAL=unknown
        fi
    else
        eval_atom "${SEL_TOK[$SEL_I]:-}"
        SEL_I=$((SEL_I + 1))
    fi
}

sel_and() {
    local lhs
    sel_not; lhs="$SEL_VAL"
    while [[ "${SEL_TOK[$SEL_I]:-}" == "&&" ]]; do
        SEL_I=$((SEL_I + 1))
        sel_not
        and3 "$lhs" "$SEL_VAL"; lhs="$SEL_VAL"
    done
    SEL_VAL="$lhs"
}

sel_or() {
    local lhs
    sel_and; lhs="$SEL_VAL"
    while [[ "${SEL_TOK[$SEL_I]:-}" == "||" ]]; do
        SEL_I=$((SEL_I + 1))
        sel_and
        or3 "$lhs" "$SEL_VAL"; lhs="$SEL_VAL"
    done
    SEL_VAL="$lhs"
}

# selector_eval "target { a b } && c" -> prints true/false/unknown.
selector_eval() {
    local expr="$1" raw=() out=() w prev_operand=0
    expr="${expr//\{/ ( }"
    expr="${expr//\}/ ) }"
    expr="${expr//&&/ && }"
    expr="${expr//||/ || }"
    expr="${expr//!/ ! }"
    read -r -a raw <<< "$expr"
    for w in "${raw[@]}"; do
        # "target" is the dg-do selector keyword, not an operand.
        [[ "$w" == "target" ]] && continue
        if ((prev_operand)) && [[ "$w" != ")" && "$w" != "&&" && "$w" != "||" ]]; then
            out+=("||")
        fi
        out+=("$w")
        case "$w" in
            "&&"|"||"|"!"|"(") prev_operand=0;;
            *) prev_operand=1;;
        esac
    done
    SEL_TOK=("${out[@]}")
    SEL_I=0
    sel_or
    if ((SEL_I < ${#SEL_TOK[@]})); then
        echo unknown
    else
        echo "$SEL_VAL"
    fi
}

# ---- read directives --------------------------------------------------------
CANDIDATES="$TMP/candidates.txt"
: > "$CANDIDATES"
for d in $DIRS; do
    [[ -d "$SUITE/$d" ]] || { echo "warning: $SUITE/$d not found; skipping" >&2; continue; }
    find "$SUITE/$d" -type f -name '*.C' -print0 | sort -z >> "$CANDIDATES"
done

TOTAL_FILES=$(awk 'BEGIN { RS = "\0" } END { print NR }' "$CANDIDATES")
((TOTAL_FILES)) || { echo "no tests found in $SUITE ($DIRS)"; exit 0; }

DIRECTIVES="$TMP/directives.tsv"
: > "$DIRECTIVES"
xargs -0 -r -n 200 awk -f "$ROOT/tools/gxx-dg.awk" < "$CANDIDATES" >> "$DIRECTIVES" || {
    echo "error: directive extraction failed" >&2
    exit 1
}

# GCC's g++.dg/dg.exp does not recurse into subdirectories that carry
# their own .exp harness (coroutines, gomp, tm, sanitizers, ...). Those
# need their own flags/runtime and are a separate suite; skip them so
# this runner measures the main dg harness. torture/dg-torture.exp is the
# ordinary driver, so its directory stays in.
declare -A EXP_DIR=()
while IFS= read -r f; do
    EXP_DIR["$(dirname "$f")"]=1
done < <(for d in $DIRS; do
    [[ -d "$SUITE/$d" ]] && find "$SUITE/$d" -type f -name '*.exp'
done)

subdir_exp_skip() {
    local rel="$1" first root dir
    first="${rel%%/*}"
    root="$SUITE/$first"
    dir="$(dirname "$SUITE/$rel")"
    while [[ "$dir" != "$root" && "$dir" != "$SUITE" && "$dir" != "/" ]]; do
        if [[ -n "${EXP_DIR[$dir]:-}" ]]; then
            [[ "$rel" == g++.dg/torture/* && "$dir" == "$SUITE/g++.dg/torture" ]] && return 1
            return 0
        fi
        dir="$(dirname "$dir")"
    done
    return 1
}

# ---- classify ---------------------------------------------------------------
declare -A SKIP=()
JOBS_FILE="$TMP/jobs.txt"
: > "$JOBS_FILE"
selected=0
skipped=0
listed=0

add_skip() { SKIP["$1"]=$(( ${SKIP["$1"]:-0} + 1 )); skipped=$((skipped + 1)); }

# Split a whitespace-separated directive argument, keeping this simple:
# DejaGNU option strings are Tcl lists, and the suite does not rely on
# quoted spaces in the flags this runner forwards.
split_words() {
    local -n _out="$1"
    _out=()
    read -r -a _out <<< "$2"
}

matches_patterns() {
    local src="$1" p
    ((${#PATTERNS[@]})) || return 0
    for p in "${PATTERNS[@]}"; do
        [[ "$src" == *"$p"* ]] && return 0
    done
    return 1
}

while IFS=$'\036' read -r src action selector opts sources files outputs requires flags tfactor unsup; do
    [[ -n "$src" ]] || continue
    rel="${src#"$SUITE"/}"

    matches_patterns "$rel" || continue

    if subdir_exp_skip "$rel"; then
        add_skip "subdir-exp"; continue
    fi

    # Paths whose harness contract this runner cannot reproduce.
    case "$rel" in
        */plugin/*|*/lto/*|*/modules/*|*/analyzer/*)
            add_skip "path"; continue;;
    esac

    # Assertions that only hold when a GCC IPA pass glcc lacks runs.
    case "$rel" in
        g++.dg/opt/icf1.C|g++.dg/opt/icf2.C|g++.dg/opt/icf3.C)
            add_skip "ipa-icf-unsupported"; continue;;
        g++.dg/opt/flifetime-dse2.C|g++.dg/opt/flifetime-dse4.C|g++.dg/opt/flifetime-dse7.C)
            add_skip "lifetime-dse-unsupported"; continue;;
    esac

    # No dg-do: the file is an include/helper or an auxiliary source.
    if [[ -z "$action" ]]; then
        add_skip "no-dg-do"; continue
    fi

    if [[ "$action" != run && "$action" != compile ]]; then
        add_skip "dg-do-$action"; continue
    fi

    if [[ -n "$unsup" ]]; then
        if [[ "$unsup" == *cross-suite-include* ]]; then
            add_skip "cross-suite"; continue
        fi
        add_skip "directive"; continue
    fi

    if [[ "$flags" == *F* ]]; then
        add_skip "dg-final"; continue
    fi

    # A dg-error/dg-excess-errors expectation means "compile must fail".
    expect_fail=0
    [[ "$flags" == *e* || "$flags" == *x* ]] && expect_fail=1
    # Warning/note checks need diagnostics matching, which this runner
    # does not attempt. Error tests are still meaningful (reject/accept),
    # and a run test's execution is worth checking even if its expected
    # warning is not.
    if ((!expect_fail)) && [[ "$flags" == *w* || "$flags" == *m* ]] && [[ "$action" == compile ]]; then
        add_skip "diagnostics"; continue
    fi

    expect_nonzero=0
    [[ "$flags" == *s* ]] && expect_nonzero=1

    # Choose the dialect before evaluating selectors that mention it.
    opts_trim="$(printf '%s' "$opts" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')"
    split_words opt_words "$opts_trim"
    explicit_std=""
    for w in "${opt_words[@]}"; do
        case "$w" in
            -std=*) explicit_std="${w#-std=}";;
            # g++ -ansi selects C++98.
            -ansi) explicit_std="c++98";;
        esac
    done
    if [[ -n "$explicit_std" ]]; then
        STD_LEVEL="$(cxx_year "$explicit_std")"
        [[ -n "$STD_LEVEL" ]] || STD_LEVEL=2017
    else
        want=0; negstd=0; prev=""
        for word in $(printf '%s %s' "$selector" "$requires" | tr '{}()&|' '      ' | sed 's/!/ ! /g'); do
            base="${word%_only}"; base="${base%_down}"
            year="$(cxx_year "$base")"
            if [[ -n "$year" ]]; then
                if [[ "$prev" == "!" ]]; then
                    negstd=1
                else
                    ((year > want)) && want="$year"
                fi
            fi
            prev="$word"
        done
        # A selector of the form "! c++NN" is only runnable before NN.
        if ((want == 0)) && ((negstd)); then
            want=1998
        fi
        if ((want > 0)); then
            STD_LEVEL="$want"
            case "$want" in
                1998) explicit_std="c++98";;
                2011) explicit_std="c++11";;
                2014) explicit_std="c++14";;
                2017) explicit_std="c++17";;
                2020) explicit_std="c++20";;
                2023) explicit_std="c++23";;
                2026) explicit_std="c++26";;
            esac
            opts_trim="$opts_trim -std=$explicit_std"
        else
            STD_LEVEL=2017
        fi
    fi

    # dg-do target selector.
    if [[ -n "$selector" ]]; then
        case "$(selector_eval "$selector")" in
            true) ;;
            false) add_skip "selector"; continue;;
            *) add_skip "selector-unknown"; continue;;
        esac
    fi

    # dg-require-effective-target (separated by ';').
    if [[ -n "$requires" ]]; then
        skip_req=""
        IFS=';' read -r -a reqs <<< "$requires"
        for req in "${reqs[@]}"; do
            req="${req#target }"
            [[ -z "$req" ]] && continue
            res="$(selector_eval "$req")"
            if [[ "$res" != true ]]; then
                skip_req="$req"; break
            fi
        done
        if [[ -n "$skip_req" ]]; then
            case "$(selector_eval "${skip_req#target }")" in
                false) add_skip "require";;
                *) add_skip "require-unknown";;
            esac
            continue
        fi
    fi

    # Options this runner cannot honor faithfully (or that would write
    # outside the build directory).
    split_words opt_words "$opts_trim"
    bad_opt=""
    for w in "${opt_words[@]}"; do
        case "$w" in
            -m32|-mx32|-fsanitize*|-fanalyzer*|-fplugin*|-fmodules*|-flto*|-fprofile*|--coverage|-ftest-coverage|-fstack-usage|-fdump*|-fopt-info*|-fcompare-debug*|-fchecking*|-fno-exceptions|-fno-rtti|-fno-threadsafe-statics|-fno-operator-names|-fno-implicit-templates|-fno-elide-constructors|-gsplit-dwarf|-gz*|-save-temps*|-S)
                bad_opt="$w"; break;;
        esac
    done
    if [[ -n "$bad_opt" ]]; then
        add_skip "option"; continue
    fi

    # Build the metadata record.
    selected=$((selected + 1))
    if ((LIMIT > 0 && selected > LIMIT)); then
        selected=$((selected - 1))
        break
    fi
    id=$(printf '%06d' "$selected")
    split_words source_words "$sources"
    split_words file_words "$files"
    {
        printf '%s\036%s\036%s\036%s\036%s\036%s\036%s\036%s\036%s\n' \
            "$src" "$rel" "$action" "$expect_fail" "$expect_nonzero" \
            "$opts_trim" "${source_words[*]}" "${file_words[*]}" "$tfactor"
        printf '%s\n' "$outputs"
    } > "$META/$id"
    printf '%s\n' "$id" >> "$JOBS_FILE"

    if [[ -n "$LIST" ]]; then
        if ((listed < 20)); then
            printf '  %s\n' "$rel"
        elif ((listed == 20)); then
            echo "  ..."
        fi
        listed=$((listed + 1))
    fi
done < "$DIRECTIVES"

echo "selected $selected of $TOTAL_FILES test file(s) from $SUITE"
if ((skipped)); then
    printf 'skipped %d:\n' "$skipped"
    for r in "${!SKIP[@]}"; do printf '%s=%d\n' "$r" "${SKIP[$r]}"; done | sort | sed 's/^/  /'
fi

if [[ -n "$LIST" ]]; then
    exit 0
fi
((selected)) || { echo "no tests selected"; exit 0; }

echo "running with $GLCPP (jobs=$JOBS, compile-timeout=${CTIMEOUT}s, run-timeout=${RTIMEOUT}s, std default C++17)"

# ---- run one ----------------------------------------------------------------
run_one() {
    local id="$1"
    local src rel action expect_fail expect_nonzero opts sources files tfactor outputs
    local meta="$META/$id"
    {
        IFS=$'\036' read -r src rel action expect_fail expect_nonzero opts sources files tfactor
        IFS= read -r outputs
    } < "$meta"

    local label="$rel"
    local bin="$BIN/$id" log="$LOG/$id.log" res="$RES/$id.result"
    local srcdir rdir out rc ct rt factor
    srcdir="$(dirname "$src")"
    rdir="$RUN/$id"
    mkdir -p "$rdir"

    factor="${tfactor%%.*}"
    [[ "$factor" =~ ^[0-9]+$ ]] || factor=1
    ((factor > 0)) || factor=1
    ct=$((CTIMEOUT * factor))
    rt=$((RTIMEOUT * factor))

    local -a optarr=() srcarr=() filearr=() extra=()
    # dg-options may spell the testsuite root as ${srcdir} (a DejaGNU
    # variable), which must be expanded before the compiler sees it.
    opts="${opts//\$\{srcdir\}/$SUITE}"
    [[ -n "$opts" ]] && read -r -a optarr <<< "$opts"
    [[ -n "$sources" ]] && read -r -a srcarr <<< "$sources"
    [[ -n "$files" ]] && read -r -a filearr <<< "$files"

    local -a cmd=("$GLCPP" -w -pedantic-errors -Wno-long-long)
    if [[ -n "${GLCPP_TEST_FLAGS:-}" ]]; then
        read -r -a extra <<< "$GLCPP_TEST_FLAGS"
        cmd+=("${extra[@]}")
    fi
    # dg-do compile stops before linking, like GCC's harness; run tests
    # are linked into an executable.
    if [[ "$action" == compile ]]; then
        cmd+=(-c)
    fi
    cmd+=("${optarr[@]}" "$(basename "$src")")
    ((${#srcarr[@]})) && cmd+=("${srcarr[@]}")
    if [[ "$action" == compile ]]; then
        cmd+=(-o "$BIN/$id.o")
    else
        cmd+=(-o "$bin")
    fi

    ( cd "$srcdir" && timeout "$ct" "${cmd[@]}" ) >"$log" 2>&1
    rc=$?

    if ((expect_fail)); then
        if ((rc != 0 && rc != 124)); then
            echo "PASS	$label	expected compile failure" > "$res"
            [[ -n "$VERBOSE" ]] && echo "PASS $label (expected error)"
        elif ((rc == 124)); then
            echo "COMPILE_TIMEOUT	$label" > "$res"; echo "COMPILE_TIMEOUT $label"
        else
            echo "UNEXPECTED_COMPILE	$label" > "$res"; echo "UNEXPECTED_COMPILE $label (compiled, expected an error)"
        fi
        return
    fi

    if ((rc == 124)); then
        echo "COMPILE_TIMEOUT	$label" > "$res"; echo "COMPILE_TIMEOUT $label"
        return
    elif ((rc != 0)); then
        echo "COMPILE_FAIL	$label" > "$res"; echo "COMPILE_FAIL $label  log: $log"
        return
    fi

    if [[ "$action" == compile ]]; then
        echo "PASS	$label	compiled" > "$res"
        [[ -n "$VERBOSE" ]] && echo "PASS $label (compiled)"
        return
    fi

    # Runtime data files are copied beside the executable so a test never
    # writes into the fetched (shared, cached) source tree.
    local f
    for f in "${filearr[@]}"; do
        if [[ -f "$srcdir/$f" ]]; then
            cp "$srcdir/$f" "$rdir/$(basename "$f")" 2>/dev/null || true
        fi
    done

    out="$rdir/.glcc-output.txt"
    ( cd "$rdir" && LC_ALL=C timeout "$rt" "$bin" ) >"$out" 2>&1
    rc=$?
    if ((rc == 124)); then
        echo "RUN_TIMEOUT	$label" > "$res"; echo "RUN_TIMEOUT $label"
        return
    fi

    if ((expect_nonzero)); then
        if ((rc == 0)); then
            echo "RUN_FAIL	$label	expected nonzero exit" > "$res"
            echo "RUN_FAIL $label (expected nonzero exit, got 0)"
            return
        fi
    elif ((rc != 0)); then
        echo "RUN_FAIL	$label	exit=$rc" > "$res"
        echo "RUN_FAIL $label (exit=$rc)  log: $log"
        return
    fi

    if [[ -n "$outputs" ]]; then
        local pat bad=0
        while IFS= read -r -d $'\037' pat; do
            # DejaGNU/Tcl line-ending idioms are not useful when the whole
            # output is grepped as one blob.
            pat="${pat//\(\\n\|\\r\\n\|\\r\)/}"
            pat="${pat//\\n/}"
            pat="${pat//\\r/}"
            [[ -z "$pat" ]] && continue
            grep -Eq -- "$pat" "$out"
            case $? in
                0) ;;
                1) bad=1; break;;
                *) bad=2; break;;
            esac
        done < <(printf '%s\037' "$outputs")
        if ((bad == 1)); then
            echo "OUTPUT_FAIL	$label" > "$res"
            echo "OUTPUT_FAIL $label  log: $log"
            return
        elif ((bad == 2)); then
            echo "SKIP_OUTPUT	$label" > "$res"
            [[ -n "$VERBOSE" ]] && echo "SKIP $label (unsupported dg-output regex)"
            return
        fi
    fi

    echo "PASS	$label	ran" > "$res"
    [[ -n "$VERBOSE" ]] && echo "PASS $label (ran)"
}

export -f run_one
export META BIN LOG RES RUN GLCPP CTIMEOUT RTIMEOUT VERBOSE SUITE GLCPP_TEST_FLAGS="${GLCPP_TEST_FLAGS:-}"

xargs -r -P "$JOBS" -n 1 bash -c 'run_one "$@"' _ < "$JOBS_FILE"

# ---- aggregate --------------------------------------------------------------
pass=0; cfail=0; ctimeout=0; rfail=0; rtimeout=0; ofail=0; ufail=0; kfail=0; skipout=0; xpass=0
FAIL_LIST="$TMP/failures.txt"; : > "$FAIL_LIST"
KNOWN_LIST="$TMP/known.txt"; : > "$KNOWN_LIST"

for r in "$RES"/*.result; do
    [[ -f "$r" ]] || continue
    IFS=$'\t' read -r status label detail < "$r"
    if is_allowed "$label"; then
        case "$status" in
            PASS)
                echo "note: allowlisted test $label PASSES now -- remove it from the allowlist"
                xpass=$((xpass + 1));;
            SKIP_OUTPUT) skipout=$((skipout + 1));;
            *) kfail=$((kfail + 1)); printf '%s\t%s\n' "$status" "$label" >> "$KNOWN_LIST";;
        esac
        continue
    fi
    case "$status" in
        PASS) pass=$((pass + 1));;
        COMPILE_FAIL) cfail=$((cfail + 1)); printf '%s\t%s\n' "$status" "$label" >> "$FAIL_LIST";;
        COMPILE_TIMEOUT) ctimeout=$((ctimeout + 1)); printf '%s\t%s\n' "$status" "$label" >> "$FAIL_LIST";;
        RUN_FAIL) rfail=$((rfail + 1)); printf '%s\t%s\n' "$status" "$label" >> "$FAIL_LIST";;
        RUN_TIMEOUT) rtimeout=$((rtimeout + 1)); printf '%s\t%s\n' "$status" "$label" >> "$FAIL_LIST";;
        OUTPUT_FAIL) ofail=$((ofail + 1)); printf '%s\t%s\n' "$status" "$label" >> "$FAIL_LIST";;
        UNEXPECTED_COMPILE) ufail=$((ufail + 1)); printf '%s\t%s\n' "$status" "$label" >> "$FAIL_LIST";;
        SKIP_OUTPUT) skipout=$((skipout + 1));;
        *) ;;
    esac
done

echo "----------------------------------------"
echo "selected: $selected  pass: $pass  compile-fail: $cfail  compile-timeout: $ctimeout"
echo "run-fail: $rfail  run-timeout: $rtimeout  output-fail: $ofail  unexpected-compile: $ufail"
echo "known-fail (allowlisted): $kfail  skipped-output-check: $skipout  stale-allow-entries: $xpass"

if [[ -s "$FAIL_LIST" ]]; then
    echo "--- failures ---"
    sort "$FAIL_LIST"
    cp "$FAIL_LIST" "$ROOT/gxx-testsuite-failures.txt"
    echo "(full list also saved to $ROOT/gxx-testsuite-failures.txt)"
fi
if [[ -s "$KNOWN_LIST" ]]; then
    echo "--- known failures (allowlisted) ---"
    sort "$KNOWN_LIST" | head -40
    [[ "$(wc -l < "$KNOWN_LIST")" -gt 40 ]] && echo "... ($(wc -l < "$KNOWN_LIST") total)"
fi
if [[ -n "$KEEP" ]]; then
    echo "logs kept in $LOG"
fi

((cfail + ctimeout + rfail + rtimeout + ofail + ufail + xpass)) && exit 1 || exit 0
