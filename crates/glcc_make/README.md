# glcc_make — `glccmake`

`glccmake` is a from-scratch, GNU make-compatible makefile runner. It is
a normal Rust crate in this workspace and does not link, wrap, or vendor
GNU make.

It exists because the glcc tree (and its examples and some external test
suites) is driven by makefiles, and because a make implementation is a
useful external check on the compiler's own build. It is deliberately
dependency-free: `cargo build -p glcc_make` adds no crates to the
compiler's dependency graph.

## Usage

```bash
cargo build -p glcc_make
target/debug/glccmake [options] [target ...]
```

Common options match GNU make: `-f FILE`, `-C DIR`, `-I DIR`, `-j`,
`-k`, `-n`, `-s`, `-i`, `-B`, `-q`, `-t`, `-r`, `-R`, `-e`, `-w`,
`-p`, `-o FILE`, `-W FILE`, `--eval=TEXT`, and command-line variable
assignments (`VAR=value`).

## What is implemented

- Recursive (`=`), simple (`:=`, `::=`, `:::=`), append (`+=`),
  conditional (`?=`), and shell (`!=`) assignments, plus `define`/`endef`
  and `override`/`export`/`unexport`/`undefine`.
- Quoting, backslash-newline continuation, comments, `include` /
  `-include` / `sinclude`, `vpath`, and `MAKEFILE_LIST`.
- Conditionals: `ifeq`, `ifneq`, `ifdef`, `ifndef`, `else`, `endif`.
- Rules, multiple targets, double-colon rules, order-only prerequisites,
  static pattern rules, pattern (implicit) rules, suffix rules, `.DEFAULT`,
  and the usual special targets (`.PHONY`, `.SUFFIXES`, `.PRECIOUS`,
  `.INTERMEDIATE`, `.SECONDARY`, `.DELETE_ON_ERROR`, `.ONESHELL`,
  `.SILENT`, `.IGNORE`, `.EXPORT_ALL_VARIABLES`, `.POSIX`).
- Target- and pattern-specific variables, VPATH search, the automatic
  variables `$@ $< $^ $+ $? $* $| $%` with their `D`/`F` variants, and
  the usual built-in variables and implicit C/C++/assembly rules.
- Functions: `subst`, `patsubst`, `strip`, `findstring`, `filter`,
  `filter-out`, `sort`, `word`, `wordlist`, `words`, `firstword`,
  `lastword`, `dir`, `notdir`, `suffix`, `basename`, `addsuffix`,
  `addprefix`, `join`, `wildcard`, `realpath`, `abspath`, `if`, `or`,
  `and`, `foreach`, `let`, `call`, `value`, `eval`, `origin`, `flavor`,
  `shell`, `info`, `warning`, `error`, `file`, and `intcmp`.
- Sequential recipe execution through `$(SHELL)` with the normal recipe
  prefixes (`@`, `-`, `+`), command echoing, `-n`/`-s`/`-i`/`-k`/`-q`/
  `-t`, `--trace`, exported variables, `MAKELEVEL`, `MAKEFLAGS`, and
  recursive invocations via `$(MAKE)`.

## Known gaps

`glccmake` is not a bit-for-bit replacement for GNU make. In particular:

- Recipes run sequentially. `-j` is accepted and propagated through
  `MAKEFLAGS`, but there is no job server yet.
- `.SECONDEXPANSION`, archive-member rules, `load`/Guile extensions, and
  output synchronization are not implemented.
- Some diagnostic wording and less common `MAKEFLAGS` normalizations
  differ from GNU make.
- Makefile remaking (restarting after an included makefile is rebuilt) is
  not implemented.

These gaps are reflected in the advertised `.FEATURES` list, so the GNU
make test suite skips features it knows are absent.

## GNU make's test suite

GNU make and its test suite are GPLv3+, while this repository is
MIT/Apache-2.0. The suite is therefore **not vendored**. The runner
downloads a source tree into `target/gnumake-suite/` (git-ignored) and
runs it there:

```bash
tools/gnumake-tests.bash                 # all tests
tools/gnumake-tests.bash functions      # one directory
tools/gnumake-tests.bash functions/word # one test file
tools/gnumake-tests.bash --list
tools/gnumake-fetch.bash                 # only download, print the path
```

Set `GNUMAKE_VERSION` to test another release and `GNUMAKE_CACHE` to
choose a different cache location. The only file written into the
downloaded tree is `tests/config-flags.pm`, normally produced by GNU
make's `configure`; the script generates the trivial version itself.

The suite currently passes a substantial subset (the bulk of the
`functions/` tests, `features/exec`, `features/default_names`,
`features/echoing`, and many variable tests). Remaining failures are
tracked informally; the largest clusters are `MAKEFLAGS` normalization,
parallel/jobserver tests, and GNU-exact diagnostics.
