# Prism shader examples: compile each C shader to shokado IR text
# (.sll), the shokado bytecode image (.sbc), and a SPIR-V module
# with `glcc -fprism --emit-shokado|--emit-sbc|--emit-spirv`. There
# is no executable to run; `make show` prints the shokado IR.
# Prefers the repo's build tree; falls back to an installed glcc.
GLCC ?= $(firstword $(wildcard ../../target/debug/glcc) glcc)

SHADERS := vs frag rings tri_vs tri_fs lit_vs lit_fs sky_fs checker_fs wave_vs wave_fs toon_vs toon_fs
SLL := $(SHADERS:%=build/%.sll)
SBC := $(SHADERS:%=build/%.sbc)
SPV := $(SHADERS:%=build/%.spv)

all: $(SLL) $(SBC) $(SPV)

build/%.sll: %.c
	mkdir -p $(dir $@)
	$(GLCC) -fprism -O1 --emit-shokado $< -o $@

build/%.sbc: %.c
	mkdir -p $(dir $@)
	$(GLCC) -fprism -O1 --emit-sbc $< -o $@

build/%.spv: %.c
	mkdir -p $(dir $@)
	$(GLCC) -fprism -O1 --emit-spirv $< -o $@

show: $(SLL)
	@for f in $(SLL); do echo "== $$f =="; cat "$$f"; echo; done

# Optional: run the Khronos validator over the modules when installed.
check: $(SPV)
	@if command -v spirv-val >/dev/null 2>&1; then \
		for f in $(SPV); do echo "== $$f =="; spirv-val "$$f" || exit 1; done; \
	else echo "spirv-val not installed; skipping"; fi

clean:
	rm -rf build

.PHONY: all show check clean
