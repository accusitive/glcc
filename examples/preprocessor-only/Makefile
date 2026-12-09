# Preprocessor-only demo: Rust binary embedding glcc_pp alone.
# make, make run, make clean. Builds into ./build (gitignored).
CARGO ?= cargo
export CARGO_TARGET_DIR := $(CURDIR)/build/cargo
BIN := build/cargo/release/preprocessor-only

all: build/sample.i

$(BIN): src/main.rs Cargo.toml sample.c greeting.h
	$(CARGO) build --quiet --release

build/sample.i: $(BIN) sample.c greeting.h
	mkdir -p build
	$(BIN) sample.c $@

run: build/sample.i
	cat build/sample.i

clean:
	rm -rf build

.PHONY: all run clean
