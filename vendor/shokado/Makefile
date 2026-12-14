CC ?= cc
CXX ?= c++
AR ?= ar
STRIP ?= strip
PYTHON ?= python3

SHOKADO_SRC := src/lib/shokado
BENTO_SRC := src/lib/bento
BINSRC := src/bin
SHOKADO_SOURCES := $(wildcard $(SHOKADO_SRC)/*.c)
BENTO_SOURCES := $(wildcard $(BENTO_SRC)/*.c)
HEADERS := $(wildcard $(SHOKADO_SRC)/*.h $(SHOKADO_SRC)/tab/*.inl $(SHOKADO_SRC)/math/*.inl) \
	$(wildcard $(BENTO_SRC)/*.h $(BENTO_SRC)/tab/*.inl)
SKD_HOST_SOURCE := $(BINSRC)/skd_host.c
SKD_BIN_SOURCES := $(filter-out $(SKD_HOST_SOURCE),$(wildcard $(BINSRC)/skd_*.c))
BTO_HOST_SOURCE := $(BINSRC)/bto_host.c
BTO_BIN_SOURCES := $(filter-out $(BTO_HOST_SOURCE),$(wildcard $(BINSRC)/bto_*.c))
BIN_SOURCES := $(SKD_BIN_SOURCES) $(BTO_BIN_SOURCES)

ifeq ($(CPLUSPLUS),1)
COMPILER := $(CXX)
STDFLAGS := -x c++ -std=c++11 -fno-exceptions -fno-rtti
else
COMPILER := $(CC)
STDFLAGS := -std=c11
endif

TARGET := $(shell $(COMPILER) -dumpmachine)
WINDOWS := $(filter %-mingw32 %-windows-gnu %-windows-msvc,$(TARGET))
APPLE := $(findstring -apple-darwin,$(TARGET))
ifneq ($(WINDOWS),)
EXE := .exe
ifneq ($(OS),Windows_NT)
EMULATOR ?= wine
endif
endif

ifeq ($(RELEASE),1)
BUILD := release
OPTFLAGS := -O2 -DNDEBUG -U_FORTIFY_SOURCE -fno-ident
OPTFLAGS += -fno-stack-protector -fcf-protection=none
ifeq ($(WINDOWS),)
OPTFLAGS += -fno-asynchronous-unwind-tables -fno-unwind-tables
endif
OPTFLAGS += -ffunction-sections -fdata-sections
# Apple's ld and strip take their own flags, and clang has no stack clash protection there.
ifneq ($(APPLE),)
LINKFLAGS := -Wl,-dead_strip
else
LINKFLAGS := -Wl,--gc-sections -Wl,--build-id=none
STRIPFLAGS := -s -R .comment
endif
ifeq ($(WINDOWS)$(APPLE),)
OPTFLAGS += -fno-stack-clash-protection
endif
else
BUILD := debug
OPTFLAGS := -O0 -g -DBENTO_DEBUG
endif

# Windows tools are linked with the 8 MiB stack Linux uses by default. The Windows default of 1 MiB
# is less than the 2 MiB SECURITY.md asks for.
ifneq ($(filter %-mingw32 %-windows-gnu,$(TARGET)),)
LINKFLAGS += -Wl,--stack,8388608
else ifneq ($(filter %-windows-msvc,$(TARGET)),)
LINKFLAGS += -Wl,/STACK:8388608
endif

BUILDDIR := .build/$(BUILD)
LIBDIR := $(BUILDDIR)/lib
BINDIR := $(BUILDDIR)/bin
SHOKADO_LIBRARY := $(LIBDIR)/libshokado.a
BENTO_LIBRARY := $(LIBDIR)/libbento.a
STAMP := $(BUILDDIR)/flags
UNIFIED := bento.h

SANITIZE :=
ifeq ($(ASAN),1)
SANITIZE += address
endif
ifeq ($(UBSAN),1)
SANITIZE += undefined
endif
ifeq ($(TSAN),1)
SANITIZE += thread
endif

EMPTY :=
SPACE := $(EMPTY) $(EMPTY)
COMMA := ,

SANFLAGS :=
ifneq ($(strip $(SANITIZE)),)
SANFLAGS := -fsanitize=$(subst $(SPACE),$(COMMA),$(strip $(SANITIZE)))
SANFLAGS += -fno-omit-frame-pointer
endif

WARNFLAGS := -Wall -Wextra -pedantic
ifneq ($(filter %-windows-msvc,$(TARGET)),)
WARNFLAGS += -Wno-language-extension-token
endif
FLAGS := $(STDFLAGS) $(WARNFLAGS) $(OPTFLAGS) $(SANFLAGS)
FLAGS += -fvisibility=hidden $(CFLAGS)
ifneq ($(filter x86_64%linux-gnu,$(TARGET)),)
ifeq ($(strip $(SANITIZE)),)
FLAGS += -include $(BINSRC)/skd_glibc.h
PIN_GLIBC = $(PYTHON) tools/glibc.py $@
endif
endif
DEPFLAGS = -MD -MP -MT $@ -MF $(@:.o=.d)

SHOKADO_OBJECTS := $(patsubst $(SHOKADO_SRC)/%.c,$(LIBDIR)/objs/shokado/%.o,$(SHOKADO_SOURCES))
BENTO_OBJECTS := $(patsubst $(BENTO_SRC)/%.c,$(LIBDIR)/objs/bento/%.o,$(BENTO_SOURCES))
BIN_OBJECTS := $(patsubst $(BINSRC)/%.c,$(BINDIR)/objs/%.o,$(BIN_SOURCES))
# Host glue every program links, compiled once.
SKD_HOST_OBJECT := $(BINDIR)/objs/skd_host.o
BTO_HOST_OBJECT := $(BINDIR)/objs/bto_host.o
BIN_INCLUDES := -I$(SHOKADO_SRC)
# Each src/bin/skd_NAME.c is a program of its own, skd-NAME, and each bto_NAME.c is bto-NAME.
BIN_NAMES := $(patsubst $(BINSRC)/skd_%.c,skd-%,$(SKD_BIN_SOURCES)) \
	$(patsubst $(BINSRC)/bto_%.c,bto-%,$(BTO_BIN_SOURCES))
BIN_FILES := $(addsuffix $(EXE),$(BIN_NAMES))
BINS := $(addprefix $(BINDIR)/,$(BIN_FILES))
COMPILER_C := $(BINDIR)/bto-c$(EXE)
# The standard library, compiled once for every program that imports it.
STD := $(BUILDDIR)/std.sbc

.PHONY: all lib bin libshokado.a libbento.a $(BIN_NAMES) install uninstall clean unified format \
	inventory FORCE

all: lib bin

lib: libshokado.a libbento.a

bin: $(BIN_NAMES) $(STD)

$(STD): std/std.bento $(COMPILER_C)
	$(EMULATOR) ./$(COMPILER_C) -o $@ std/std.bento

libshokado.a: $(SHOKADO_LIBRARY)

libbento.a: $(BENTO_LIBRARY)

$(BIN_NAMES): %: $(BINDIR)/%$(EXE)

$(SHOKADO_LIBRARY): $(SHOKADO_OBJECTS)

$(BENTO_LIBRARY): $(BENTO_OBJECTS)

$(SHOKADO_LIBRARY) $(BENTO_LIBRARY):
	@mkdir -p $(@D)
	@rm -f $@
	$(AR) rcs $@ $^

$(LIBDIR)/objs/shokado/%.o: $(SHOKADO_SRC)/%.c $(STAMP)
	@mkdir -p $(@D)
	$(COMPILER) $(FLAGS) $(DEPFLAGS) -c $< -o $@

$(LIBDIR)/objs/bento/%.o: $(BENTO_SRC)/%.c $(STAMP)
	@mkdir -p $(@D)
	$(COMPILER) $(FLAGS) -I$(SHOKADO_SRC) $(DEPFLAGS) -c $< -o $@

# The objects aren't intermediates for make to remove.
.SECONDARY: $(BIN_OBJECTS) $(SKD_HOST_OBJECT) $(BTO_HOST_OBJECT)

$(BINDIR)/objs/bto_%.o: BIN_INCLUDES += -I$(BENTO_SRC)

$(BINDIR)/skd-%$(EXE): $(BINDIR)/objs/skd_%.o $(SKD_HOST_OBJECT) $(SHOKADO_LIBRARY)
	$(COMPILER) $(SANFLAGS) $(LINKFLAGS) $^ -o $@
ifeq ($(RELEASE),1)
	$(STRIP) $(STRIPFLAGS) $@
	$(PIN_GLIBC)
endif

$(BINDIR)/bto-%$(EXE): $(BINDIR)/objs/bto_%.o $(BTO_HOST_OBJECT) $(SKD_HOST_OBJECT) \
                       $(BENTO_LIBRARY) $(SHOKADO_LIBRARY)
	$(COMPILER) $(SANFLAGS) $(LINKFLAGS) $^ -o $@
ifeq ($(RELEASE),1)
	$(STRIP) $(STRIPFLAGS) $@
	$(PIN_GLIBC)
endif

$(BINDIR)/objs/%.o: $(BINSRC)/%.c $(STAMP)
	@mkdir -p $(@D)
	$(COMPILER) $(FLAGS) $(BIN_INCLUDES) $(DEPFLAGS) -c $< -o $@

install: $(BINS)
	install -m 755 $(BINS) .

uninstall:
	rm -f $(BIN_FILES)

$(STAMP): FORCE
	@mkdir -p $(@D)
	@echo '$(COMPILER) $(FLAGS) $(LINKFLAGS)' | cmp -s - $@ || \
		echo '$(COMPILER) $(FLAGS) $(LINKFLAGS)' > $@

unified: $(UNIFIED)

format:
	$(PYTHON) tools/format.py

inventory:
	$(PYTHON) tools/inventory.py

$(UNIFIED): tools/unified.py $(SHOKADO_SOURCES) $(BENTO_SOURCES) $(HEADERS)
	$(PYTHON) tools/unified.py $(SHOKADO_SRC) $(BENTO_SRC) $@

clean:
	rm -rf .build $(UNIFIED) $(BIN_FILES)
	find . \( -name '*.sbc' -o -name '*.sll' \) -type f -delete

-include $(wildcard $(LIBDIR)/objs/*/*.d $(BINDIR)/objs/*.d)
