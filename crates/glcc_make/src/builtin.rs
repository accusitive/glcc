//! Built-in variables and implicit rules.
//!
//! These are deliberately written as makefile source: the parser is the
//! single source of truth for how they behave, and `-r`/`-R` can disable
//! either half independently.

pub const VARIABLES: &str = r#"
AR = ar
ARFLAGS = rv
AS = as
CC = cc
CXX = g++
CO = co
CPP = $(CC) -E
FC = f77
GET = get
LD = ld
LEX = lex
LINT = lint
M2C = m2c
PC = pc
YACC = yacc
RM = rm -f
LINK.o = $(CC) $(LDFLAGS) $(TARGET_ARCH)
LINK.c = $(CC) $(CFLAGS) $(CPPFLAGS) $(LDFLAGS) $(TARGET_ARCH)
LINK.cc = $(CXX) $(CXXFLAGS) $(CPPFLAGS) $(LDFLAGS) $(TARGET_ARCH)
LINK.cpp = $(LINK.cc)
LINK.C = $(LINK.cc)
COMPILE.c = $(CC) $(CFLAGS) $(CPPFLAGS) $(TARGET_ARCH) -c
COMPILE.cc = $(CXX) $(CXXFLAGS) $(CPPFLAGS) $(TARGET_ARCH) -c
COMPILE.cpp = $(COMPILE.cc)
COMPILE.C = $(COMPILE.cc)
COMPILE.s = $(AS) $(ASFLAGS) $(TARGET_MACH)
COMPILE.S = $(CC) $(ASFLAGS) $(CPPFLAGS) $(TARGET_MACH) -c
PREPROCESS.S = $(CC) -E $(CPPFLAGS)
YACC.y = $(YACC) $(YFLAGS)
LEX.l = $(LEX) $(LFLAGS) -t
OUTPUT_OPTION = -o $@
CHECKOUT,v = +$(if $(wildcard $@),,$(CO) $(COFLAGS) $< $@)
.SHELLFLAGS = -c
"#;

pub const RULES: &str = r#"
.SUFFIXES: .out .a .ln .o .c .cc .cpp .C .p .f .F .m .r .y .l .ym .lm .s .S .mod .sym .def .h .info .dvi .tex .texinfo .texi .txinfo .w .ch .web .sh .elc .el

%.o: %.c
	$(COMPILE.c) $(OUTPUT_OPTION) $<

%.o: %.cc
	$(COMPILE.cc) $(OUTPUT_OPTION) $<

%.o: %.cpp
	$(COMPILE.cpp) $(OUTPUT_OPTION) $<

%.o: %.C
	$(COMPILE.C) $(OUTPUT_OPTION) $<

%.o: %.s
	$(COMPILE.s) $(OUTPUT_OPTION) $<

%.o: %.S
	$(COMPILE.S) $(OUTPUT_OPTION) $<

%: %.c
	$(LINK.c) $^ $(LOADLIBES) $(LDLIBS) -o $@

%: %.cc
	$(LINK.cc) $^ $(LOADLIBES) $(LDLIBS) -o $@

%: %.cpp
	$(LINK.cc) $^ $(LOADLIBES) $(LDLIBS) -o $@

%: %.C
	$(LINK.cc) $^ $(LOADLIBES) $(LDLIBS) -o $@

%: %.o
	$(LINK.o) $^ $(LOADLIBES) $(LDLIBS) -o $@

%.c: %.y
	$(YACC.y) $<
	mv -f y.tab.c $@

%.c: %.l
	$(LEX.l) $< > $@
"#;
