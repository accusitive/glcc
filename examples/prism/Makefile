# Prism shader examples. Each shader compiles with
# `glcc -fprism` to shokado IR text (.sll), the shokado bytecode
# image (.sbc), and a SPIR-V module (.spv). Each scene also builds
# a runnable executable (build/<scene>, from glhost.c + the vendored
# shokado library) that renders the scene offscreen with OpenGL
# and writes build/<scene>.ppm plus an ASCII preview:
#
#   make        # shaders + executables
#   make run    # also run every executable
#   make show   # print the shokado IR
#
# Headless GL needs EGL surfaceless (or a display); under WSL2 use
# LIBGL_ALWAYS_SOFTWARE=1 make run.
GLCC ?= $(firstword $(wildcard ../../target/debug/glcc) glcc)
CC ?= cc

SHADERS := vs vs_fs frag rings tri_vs tri_fs lit_vs lit_fs sky_fs checker_fs wave_vs wave_fs toon_vs toon_fs fullscreen_vs
SCENES := vs frag rings tri lit sky checker wave toon

SLL := $(SHADERS:%=build/%.sll)
SBC := $(SHADERS:%=build/%.sbc)
SPV := $(SHADERS:%=build/%.spv)
EXES := $(SCENES:%=build/%)

SKD_SRC := $(wildcard ../../vendor/shokado/src/lib/shokado/*.c)
SKD_OBJ := $(patsubst ../../vendor/shokado/src/lib/shokado/%.c,build/obj/%.o,$(SKD_SRC))

all: $(SLL) $(SBC) $(SPV) $(EXES)

build/%.sll: %.c
	mkdir -p $(dir $@)
	$(GLCC) -fprism -O1 --emit-shokado $< -o $@

build/%.sbc: %.c
	mkdir -p $(dir $@)
	$(GLCC) -fprism -O1 --emit-sbc $< -o $@

build/%.spv: %.c
	mkdir -p $(dir $@)
	$(GLCC) -fprism -O1 --emit-spirv $< -o $@

build/libshokado.a: $(SKD_OBJ)
	ar rcs $@ $^

build/obj/%.o: ../../vendor/shokado/src/lib/shokado/%.c
	mkdir -p $(dir $@)
	$(CC) -O2 -std=c11 -I../../vendor/shokado/src/lib/shokado -c $< -o $@

build/%.host.o: glhost.c
	mkdir -p $(dir $@)
	$(CC) -O1 -DSCENE_NAME="\"$*\"" -I../../vendor/shokado/src/lib/shokado -c $< -o $@

build/%: build/%.host.o build/libshokado.a
	$(CC) $< build/libshokado.a -o $@ -lEGL -lGL -lX11 -lm

run: all
	@for exe in $(EXES); do echo "== $$exe =="; ./$$exe || exit 1; done

# Animated windowed mode (X11; under WSL2 WSLg provides the display,
# LIBGL_ALWAYS_SOFTWARE=1 may be needed there): each executable
# opens a window, S snapshots a PPM, Q/Esc/close quits.
run-window: all
	@for exe in $(EXES); do echo "== $$exe =="; ./$$exe --window || exit 1; done

show: $(SLL)
	@for f in $(SLL); do echo "== $$f =="; cat "$$f"; echo; done

# Optional: run the Khronos validator over the modules when installed.
check: $(SPV)
	@if command -v spirv-val >/dev/null 2>&1; then \
		for f in $(SPV); do echo "== $$f =="; spirv-val "$$f" || exit 1; done; \
	else echo "spirv-val not installed; skipping"; fi

clean:
	rm -rf build

.PHONY: all run run-window show check clean
