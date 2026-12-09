# Parser-only demo: Rust binary embedding glcc_pp + glcc_frontend.
# make, make run, make clean. Builds into ./build (gitignored).
CARGO ?= cargo
export CARGO_TARGET_DIR := $(CURDIR)/build/cargo
BIN := build/cargo/release/parser-only

all: $(BIN)

$(BIN): src/main.rs Cargo.toml sample.c
	$(CARGO) build --quiet --release

run: $(BIN)
	$(BIN) sample.c

clean:
	rm -rf build

.PHONY: all run clean
