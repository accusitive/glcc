# MIR-only demo: generate MIR, optimize it, emit + link a program.
# make, make run, make clean. Builds into ./build (gitignored).
CARGO ?= cargo
export CARGO_TARGET_DIR := $(CURDIR)/build/cargo
BIN := build/cargo/release/mir-only

all: build/prog

$(BIN): src/main.rs Cargo.toml
	$(CARGO) build --quiet --release

build/prog: $(BIN)
	mkdir -p build
	$(BIN) build/main.o build/prog

run: build/prog
	./build/prog; status=$$?; \
	if [ $$status -eq 42 ]; then echo "prog exited 42 as expected"; \
	else echo "prog exited $$status, expected 42"; exit 1; fi

clean:
	rm -rf build

.PHONY: all run clean
