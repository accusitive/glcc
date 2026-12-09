# Brainfuck demo: transpile hello.bf to C, compile that C with glcc.
# make, make run, make clean. Builds into ./build (gitignored).
# Prefers the repo's build tree; falls back to an installed glcc.
GLCC ?= $(firstword $(wildcard ../../target/debug/glcc) glcc)
CARGO ?= cargo
export CARGO_TARGET_DIR := $(CURDIR)/build/cargo
BIN := build/cargo/debug/brainfuck-to-c

all: build/hello

$(BIN): src/main.rs Cargo.toml
	$(CARGO) build --quiet

build/hello.bf.c build/hello: $(BIN) hello.bf
	mkdir -p build
	$(BIN) hello.bf build/hello $(GLCC)

run: build/hello
	./build/hello

clean:
	rm -rf build

.PHONY: all run clean
