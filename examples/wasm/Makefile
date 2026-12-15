# WebAssembly backend demo: make, make run, make clean.
# Prefers the repo's build tree; falls back to an installed glcc.
GLCC ?= $(firstword $(wildcard ../../target/debug/glcc) glcc)
NODE ?= node

all: build/main.wasm

build/main.wasm: main.c
	mkdir -p $(dir $@)
	$(GLCC) -O2 --target=wasm32-unknown-unknown -fbackend=wasm $< -o $@

run: build/main.wasm
	$(NODE) run.mjs build/main.wasm

clean:
	rm -rf build

.PHONY: all run clean
