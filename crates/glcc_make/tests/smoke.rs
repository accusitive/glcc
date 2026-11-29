//! End-to-end smoke tests for the `glccmake` binary.
//!
//! Each test builds a tiny directory and runs the real executable, so the
//! tests cover argument handling, parsing, expansion, and recipe
//! execution together.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> TempDir {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("glccmake-test-{}-{}-{}", std::process::id(), name, id));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        TempDir(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn write(&self, name: &str, contents: &str) {
        let path = self.0.join(name);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, contents).unwrap();
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run(dir: &TempDir, args: &[&str]) -> Output {
    let mut all: Vec<&str> = Vec::new();
    if cfg!(windows) {
        all.push("SHELL=sh");
    }
    all.extend_from_slice(args);
    Command::new(env!("CARGO_BIN_EXE_glccmake"))
        .args(all)
        .current_dir(dir.path())
        .env_remove("MAKEFLAGS")
        .env_remove("MFLAGS")
        .env_remove("MAKELEVEL")
        .env("LC_ALL", "C")
        .output()
        .expect("run glccmake")
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[test]
fn identifies_as_a_make_compatible_program() {
    let dir = TempDir::new("version");
    let out = run(&dir, &["-v"]);
    assert!(out.status.success());
    assert!(stdout(&out).starts_with("GNU Make 4.4.1"), "{}", stdout(&out));

    let out = run(&dir, &["--help"]);
    assert!(out.status.success());
    assert!(stdout(&out).contains("-f FILE"));
}

#[test]
fn builds_with_pattern_rules_and_automatic_variables() {
    let dir = TempDir::new("pattern");
    dir.write("a.c", "");
    dir.write("b.c", "");
    dir.write(
        "Makefile",
        "\
OBJS = a.o b.o
all: prog
prog: $(OBJS)
	@echo link $^ first=$< > out
	@touch $@
%.o: %.c
	@echo cc $< $@
	@touch $@
.PHONY: all
",
    );

    let out = run(&dir, &["all"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let text = stdout(&out);
    assert!(text.contains("cc a.c a.o"), "{text}");
    assert!(text.contains("cc b.c b.o"), "{text}");
    let written = fs::read_to_string(dir.path().join("out")).unwrap();
    assert_eq!(written, "link a.o b.o first=a.o\n");

    let again = run(&dir, &["all"]);
    assert!(again.status.success(), "stderr: {}", stderr(&again));
    assert!(stdout(&again).contains("Nothing to be done"), "{}", stdout(&again));
}

#[test]
fn expands_functions_and_conditionals() {
    let dir = TempDir::new("functions");
    dir.write(
        "Makefile",
        "\
LIST = a b c
MAPPED := $(subst a,x,$(LIST))
ifeq ($(MODE),yes)
VALUE = enabled
else
VALUE = disabled
endif
all: ; @echo $(MAPPED) $(words $(LIST)) $(patsubst %.c,%.o,a.c b.c) $(VALUE)
",
    );
    let out = run(&dir, &["MODE=yes"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert_eq!(stdout(&out), "x b c 3 a.o b.o enabled\n");

    let out = run(&dir, &["MODE=no"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert_eq!(stdout(&out), "x b c 3 a.o b.o disabled\n");
}

#[test]
fn handles_include_and_target_specific_variables() {
    let dir = TempDir::new("include");
    dir.write("common.mk", "FROM_INC = included\n");
    dir.write(
        "Makefile",
        "\
include common.mk
a: V = one
b: V = two
all: a b
a b: ; @echo $@=$(V) $(FROM_INC)
.PHONY: all
",
    );
    let out = run(&dir, &["all"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let text = stdout(&out);
    assert!(text.contains("a=one included"), "{text}");
    assert!(text.contains("b=two included"), "{text}");
}

#[test]
fn reports_missing_rules_and_supports_dry_run() {
    let dir = TempDir::new("errors");
    dir.write("Makefile", "all: missing\n");
    let out = run(&dir, &["all"]);
    assert_eq!(out.status.code(), Some(2));
    assert!(stderr(&out).contains("No rule to make target 'missing', needed by 'all'"), "{}", stderr(&out));

    dir.write("Makefile", "all: ; @echo should-not-run\n");
    let out = run(&dir, &["-n", "all"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert_eq!(stdout(&out), "echo should-not-run\n");
}

#[test]
fn question_mode_reports_whether_targets_are_current() {
    let dir = TempDir::new("question");
    dir.write("Makefile", "out: in\n\t@cp $< $@\n");
    dir.write("in", "x");
    let out = run(&dir, &["-q", "out"]);
    assert_eq!(out.status.code(), Some(1), "stderr: {}", stderr(&out));
    assert!(out.stdout.is_empty());

    dir.write("out", "x");
    let out = run(&dir, &["-q", "out"]);
    assert_eq!(out.status.code(), Some(0), "stderr: {}", stderr(&out));
}
