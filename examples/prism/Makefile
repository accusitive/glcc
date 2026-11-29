# Prism shader examples: compile each C shader to the shader IR's
# canonical ISA text and to a SPIR-V module with
# `glcc -fprism --emit-isa|--emit-spirv`. There is no executable to
# run; `make show` prints the ISA text. Prefers the repo's build tree;
# falls back to an installed glcc.
GLCC ?= $(firstword $(wildcard ../../target/debug/glcc) glcc)

SHADERS := vs frag rings
ISA := $(SHADERS:%=build/%.isa)
SPV := $(SHADERS:%=build/%.spv)

all: $(ISA) $(SPV)

build/%.isa: %.c
	mkdir -p $(dir $@)
	$(GLCC) -fprism -O1 --emit-isa $< -o $@

build/%.spv: %.c
	mkdir -p $(dir $@)
	$(GLCC) -fprism -O1 --emit-spirv $< -o $@

show: $(ISA)
	@for f in $(ISA); do echo "== $$f =="; cat "$$f"; echo; done

# Optional: run the Khronos validator over the modules when installed.
check: $(SPV)
	@if command -v spirv-val >/dev/null 2>&1; then \
		for f in $(SPV); do echo "== $$f =="; spirv-val "$$f" || exit 1; done; \
	else echo "spirv-val not installed; skipping"; fi

clean:
	rm -rf build

.PHONY: all show check clean
