# gxx-dg.awk -- extract the DejaGNU directives a GCC C++ test needs.
#
# Prints one tab-separated record per input file:
#   file, dg-do action, dg-do selector, dg-options, additional sources,
#   additional files, dg-output patterns (US-separated), effective-target
#   requirements (;-separated), flag letters, unsupported directives.
#
# Flag letters: e=expected error, w=warning check, m=message/note check,
# s=dg-shouldfail, x=dg-excess-errors, F=dg-final. The runner turns these
# into skip/pass criteria; this program only reads the source.

BEGIN {
    US = "\037"
    SEP = "\036"
    prev = ""
    reset()
}

FNR == 1 {
    if (prev != "") {
        flush(prev)
    }
    prev = FILENAME
    reset()
}

END {
    if (prev != "") {
        flush(prev)
    }
}

function reset() {
    do_action = ""
    do_selector = ""
    options = ""
    sources = ""
    files = ""
    outputs = ""
    requires = ""
    flags = ""
    unsupported = ""
    timeout_factor = ""
}

function add_flag(c) {
    if (index(flags, c) == 0) {
        flags = flags c
    }
}

function add_unsupported(k) {
    if (index(unsupported, k) == 0) {
        unsupported = unsupported (unsupported == "" ? "" : ",") k
    }
}

function append(old, value) {
    gsub(/^[ \t]+|[ \t]+$/, "", value)
    if (value == "") {
        return old
    }
    return old == "" ? value : old " " value
}

# s[i] is '"'; return the contents, leaving END_POS just past the quote.
function quoted_end(s, i,    out, c) {
    out = ""
    i++
    while (i <= length(s)) {
        c = substr(s, i, 1)
        if (c == "\\") {
            out = out c substr(s, i + 1, 1)
            i += 2
            continue
        }
        if (c == "\"") {
            END_POS = i + 1
            return out
        }
        out = out c
        i++
    }
    END_POS = length(s) + 1
    return out
}

# s[i] is '{'; return the balanced contents, leaving END_POS after '}'.
function brace_end(s, i,    depth, start, c) {
    depth = 0
    start = i + 1
    while (i <= length(s)) {
        c = substr(s, i, 1)
        if (c == "{") {
            depth++
        } else if (c == "}") {
            depth--
            if (depth == 0) {
                END_POS = i + 1
                return substr(s, start, i - start)
            }
        }
        i++
    }
    END_POS = length(s) + 1
    return substr(s, start)
}

# Unquoted value: everything up to the comment's closing brace/newline.
function rest_end(s, i,    v) {
    v = substr(s, i)
    sub(/[ \t]*\*\/.*$/, "", v)
    sub(/[ \t]*\}.*$/, "", v)
    sub(/[ \t]+$/, "", v)
    END_POS = length(s) + 1
    return v
}

function handle(kind, val, sel) {
    if (kind == "do" || kind == "do-compile" || kind == "do-preprocess") {
        if (kind == "do") {
            do_action = val
        } else if (kind == "do-compile") {
            do_action = "compile"
        } else {
            do_action = "preprocess"
        }
        if (sel != "") {
            do_selector = append(do_selector, sel)
        }
        return
    }
    if (kind == "options" || kind == "additional-options") {
        options = append(options, val)
    } else if (kind == "additional-sources") {
        sources = append(sources, val)
    } else if (kind == "additional-files") {
        files = append(files, val)
    } else if (kind == "output") {
        outputs = outputs (outputs == "" ? "" : US) val
    } else if (kind == "require-effective-target") {
        requires = requires (requires == "" ? "" : ";") val
    } else if (kind == "timeout-factor") {
        timeout_factor = val
    } else if (kind == "error" || kind == "excess-errors") {
        add_flag(kind == "error" ? "e" : "x")
    } else if (kind == "warning") {
        add_flag("w")
    } else if (kind == "message" || kind == "note") {
        add_flag("m")
    } else if (kind == "shouldfail") {
        add_flag("s")
    } else if (kind == "final") {
        add_flag("F")
    } else if (kind ~ /^final-use/) {
        add_unsupported("dg-final-use")
    } else if (kind == "skip-if" || kind == "xfail-if" || kind == "xfail-run-if") {
        add_unsupported("dg-" kind)
    } else if (kind ~ /^require-/ && kind != "require-effective-target") {
        add_unsupported("dg-" kind)
    } else if (kind == "add-options" || kind == "set-target-env-var" ||
               kind == "extra-ld-options" || kind == "suppress-ld-options") {
        add_unsupported("dg-" kind)
    } else if (kind ~ /^lto-/) {
        add_unsupported("dg-lto")
    } else if (kind ~ /^module-/) {
        add_unsupported("dg-module")
    }
    # dg-bogus, dg-prune-output, dg-line, dg-regexp, dg-allow-blank-lines-in-output,
    # dg-enable-nn-line-numbers, dg-keep-saved-temps, dg-optimized, dg-missed,
    # dg-ice and the multiline-output markers do not affect a run/compile
    # pass criterion here.
}

{
    # Includes into sibling suites (gcc.dg, c-c++-common) are not in the
    # fetched tree; the runner skips such tests rather than reporting a
    # missing-header failure.
    if ($0 ~ /^[ \t]*#[ \t]*include[ \t]*"(\.\.\/)+(gcc\.dg|c-c\+\+-common)\//) {
        add_unsupported("cross-suite-include")
    }
    line = $0
    pos = 1
    while (pos <= length(line)) {
        rest = substr(line, pos)
        if (!match(rest, /dg-[A-Za-z0-9_-]+/)) {
            break
        }
        start = pos + RSTART - 1
        kind = substr(line, start + 3, RLENGTH - 3)
        i = start + RLENGTH
        while (i <= length(line) && substr(line, i, 1) ~ /[ \t]/) {
            i++
        }
        val = ""
        sel = ""
        if (kind == "do" || kind == "do-compile" || kind == "do-preprocess") {
            if (kind == "do") {
                word = i
                while (i <= length(line) && substr(line, i, 1) ~ /[A-Za-z0-9_+-]/) {
                    i++
                }
                val = substr(line, word, i - word)
                j = i
                while (j <= length(line) && substr(line, j, 1) ~ /[ \t]/) {
                    j++
                }
                if (substr(line, j, 1) == "{") {
                    sel = brace_end(line, j)
                    i = END_POS
                }
            }
        } else if (kind == "options" || kind == "additional-options" ||
                   kind == "additional-sources" || kind == "additional-files" ||
                   kind == "output" || kind == "require-effective-target" ||
                   kind == "timeout-factor") {
            if (substr(line, i, 1) == "\"") {
                val = quoted_end(line, i)
                i = END_POS
            } else if (substr(line, i, 1) == "{") {
                val = brace_end(line, i)
                i = END_POS
            } else {
                val = rest_end(line, i)
                i = END_POS
            }
        } else {
            # Presence-only directive: step over its argument so text such
            # as a diagnostic regex cannot be mistaken for a new directive.
            if (substr(line, i, 1) == "\"") {
                quoted_end(line, i)
                i = END_POS
            } else if (substr(line, i, 1) == "{") {
                brace_end(line, i)
                i = END_POS
            } else {
                i = length(line) + 1
            }
        }
        handle(kind, val, sel)
        pos = (i > start) ? i : start + RLENGTH
    }
}

function flush(file) {
    # RS (0x1e) is not whitespace, so empty fields survive `read` with
    # IFS set to it (bash collapses runs of whitespace IFS characters).
    printf "%s%s%s%s%s%s%s%s%s%s%s%s%s%s%s%s%s%s%s%s%s\n", \
        file, SEP, do_action, SEP, do_selector, SEP, options, SEP, sources, SEP, \
        files, SEP, outputs, SEP, requires, SEP, flags, SEP, timeout_factor, SEP, \
        unsupported
}
