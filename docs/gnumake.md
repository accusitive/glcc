# glccmake: the GNU make-compatible runner

`crates/glcc_make` builds `glccmake`, a dependency-free makefile
interpreter used by the glcc tree and its external test drivers. It is
not a wrapper around GNU make: parsing, variable expansion, implicit-rule
search, and recipe execution are implemented in Rust.

The crate README has the feature list, known gaps, and usage:

- [../crates/glcc_make/README.md](../crates/glcc_make/README.md)

## Compatibility testing and licensing

GNU make's own test suite is GPLv3+, so it must never be committed here.
`tools/gnumake-fetch.bash` downloads a release into `target/gnumake-suite`
(git-ignored), and `tools/gnumake-tests.bash` builds `glccmake`, generates
the trivial `tests/config-flags.pm`, and runs the suite with the downloaded
tree as its source directory:

```bash
tools/gnumake-tests.bash
tools/gnumake-tests.bash functions
tools/gnumake-tests.bash --list
```

The runner advertises only the `.FEATURES` it implements, so the suite
skips areas that are known to be absent. Recipes are currently sequential;
`-j` is accepted and propagated but there is no jobserver.
