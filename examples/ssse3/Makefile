# SSSE3 demo with glcc: make, make run, make clean.
# Prefers the repo's build tree; falls back to an installed glcc.
GLCC ?= $(firstword $(wildcard ../../target/debug/glcc) glcc)

# The MSVC headers' __m128i union returns are outside the native
# backend's ABI classification, so on Windows use the MinGW target
# and its <tmmintrin.h> instead.
ifeq ($(OS),Windows_NT)
TARGET := --target=x86_64-pc-windows-gnu
endif

all: build/ssse3

build/ssse3: ssse3.c
	mkdir -p $(dir $@)
	$(GLCC) -O2 -mssse3 $(TARGET) $< -o $@

run: build/ssse3
	./build/ssse3

clean:
	rm -rf build

.PHONY: all run clean
