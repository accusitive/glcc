# Build of bento-test and the fuzzer against the Bento at BENTO. bento-test is linked statically
# with libbento and libshokado and dynamically with SDL3. Tests are in run.py and are run with make
# test, gpu, gpu-vk, gpu-gl, gpu-dx, or fuzz-check.
# Variables such as RELEASE=1, ASAN=1, or CPLUSPLUS=1 are passed on to the build of Bento.

BENTO ?= ..
CC ?= cc
CXX ?= c++
PYTHON ?= python3

ifeq ($(RELEASE),1)
BUILD := release
OPTFLAGS := -O2 -DNDEBUG
else
BUILD := debug
OPTFLAGS := -O0 -g
endif

BUILDDIR ?= .build/$(BUILD)
OUT := $(BENTO)/$(BUILDDIR)
LIBRARY := $(OUT)/lib/libbento.a
LIBRARIES := $(LIBRARY) $(OUT)/lib/libshokado.a
BIN := $(OUT)/bin
STD := $(OUT)/std.sbc
WORK := $(OUT)/test

SANITIZE :=
ifeq ($(ASAN),1)
SANITIZE += address
endif
ifeq ($(UBSAN),1)
SANITIZE += undefined
endif
EMPTY :=
SPACE := $(EMPTY) $(EMPTY)
COMMA := ,
SANFLAGS :=
ifneq ($(strip $(SANITIZE)),)
SANFLAGS := -fsanitize=$(subst $(SPACE),$(COMMA),$(strip $(SANITIZE))) -fno-omit-frame-pointer
endif

ifeq ($(CPLUSPLUS),1)
COMPILER := $(CXX)
STDFLAGS := -x c++ -std=c++11
else
COMPILER := $(CC)
STDFLAGS := -std=c11
endif

SDL_FLAGS := $(shell pkg-config --cflags sdl3)
SDL_LIBS := $(shell pkg-config --libs sdl3)
VKD3D ?= $(BENTO)/.vkd3d-proton/install
ifneq ($(wildcard $(VKD3D)/include/vkd3d-proton/vkd3d_d3d12.h),)
VKD3D_FLAGS := -isystem $(VKD3D)/include/vkd3d-proton -DRHI_VKD3D='"$(VKD3D)/lib"'
endif
OVERLAY_FLAGS := -DOVERLAY_PATH='"$(CURDIR)/overlay"'
INCLUDES := -I$(BENTO)/src/bin -I$(BENTO)/src/lib/shokado -I$(BENTO)/src/lib/bento
WARNFLAGS := -Wall -Wextra -Wno-missing-field-initializers -pedantic
FLAGS := $(STDFLAGS) $(WARNFLAGS) $(OPTFLAGS) $(SANFLAGS) $(INCLUDES) $(SDL_FLAGS) $(VKD3D_FLAGS) \
	$(OVERLAY_FLAGS) $(CFLAGS)
SOURCES := $(filter-out src/fuzz.c $(if $(VKD3D_FLAGS),,src/dx.c),$(wildcard src/*.c))
SHARED := $(BENTO)/src/bin/skd_host.c
OBJECTS := $(patsubst src/%.c,$(WORK)/objs/%.o,$(SOURCES)) $(WORK)/objs/skd_host.o

COMPILE := $(BIN)/bto-c -i $(OUT)
RUN := $(PYTHON) run.py --out $(OUT)
FUZZDIR := $(BENTO)/.build/fuzz
FUZZER := $(FUZZDIR)/bin/fuzz
FUZZ_SECONDS ?= 60

.PHONY: all clean test gpu gpu-vk gpu-gl gpu-dx fuzz fuzz-check FORCE

all: bento-test

clean:
	$(MAKE) -C $(BENTO) clean
	rm -f bento-test

$(LIBRARY): FORCE
	$(MAKE) -C $(BENTO) lib bin

bento-test: $(WORK)/bento-test overlay/overlay.sbc FORCE
	cp $< $@

overlay/overlay.sbc: overlay/overlay.bento $(LIBRARY) $(BIN)/bto-c $(STD) Makefile
	$(COMPILE) --opt -i $(<D) -o $@ $<

$(WORK)/bento-test: $(OBJECTS) $(LIBRARIES)
	$(COMPILER) $(SANFLAGS) $(OBJECTS) $(LIBRARIES) $(SDL_LIBS) -o $@

$(WORK)/objs/skd_host.o: $(SHARED)
	@mkdir -p $(@D)
	$(COMPILER) $(FLAGS) -MD -MP -MT $@ -MF $(@:.o=.d) -c $< -o $@

$(WORK)/objs/%.o: src/%.c
	@mkdir -p $(@D)
	$(COMPILER) $(FLAGS) -MD -MP -MT $@ -MF $(@:.o=.d) -c $< -o $@

test gpu gpu-vk gpu-gl gpu-dx: bento-test
	$(RUN) $@

fuzz:
	$(MAKE) -C $(BENTO) BUILDDIR=.build/fuzz CC=clang ASAN=1 UBSAN=1 \
		CFLAGS="-O1 -fsanitize=fuzzer-no-link" lib
	@mkdir -p $(FUZZDIR)/bin
	clang -std=c11 -Wall -Wextra -pedantic -O1 -g -fsanitize=fuzzer,address,undefined \
		$(INCLUDES) src/fuzz.c $(SHARED) $(FUZZDIR)/lib/libbento.a $(FUZZDIR)/lib/libshokado.a \
		-o $(FUZZER)

fuzz-check: fuzz $(LIBRARY)
	$(RUN) --fuzz-seconds $(FUZZ_SECONDS) fuzz

-include $(wildcard $(WORK)/objs/*.d)
