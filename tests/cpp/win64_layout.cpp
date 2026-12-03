// Target-relative integer layout, plain-`char` signedness, and
// over-aligned globals.
//
// `long` is 8 bytes on LP64 and 4 on Win64, and the IL->MIR bridge must
// size it from the layout EDG computed rather than from the integer kind
// (which used to hard-code 64 bits). A field after a `long` catches the
// mistake on Win64: an 8-byte store to `a` overwrites `b`.
//
// Plain `char` is `ik_char`, whose signedness is target-relative and comes
// from EDG's table; a fieldless switch in the bridge used to call it
// unsigned everywhere, so `c < 0` disagreed with <climits>.
//
// The setjmp half guards global alignment: mingw's jmp_buf is
// 16-byte aligned, and a buffer emitted at the wrong alignment makes
// _setjmp's aligned SSE stores fault.
#include <climits>
#include <csetjmp>
#include <cstdio>

struct Mixed {
  long a;
  char b;
};

static jmp_buf jump_buffer;

int main() {
  Mixed m;
  m.a = 1;
  m.b = 42;
  m.a = 2;

  char c = -1;
  bool char_signed_matches_limits = (c < 0) == (CHAR_MIN < 0);

  printf("%ld %d %d %d\n", m.a, (int)m.b, (int)sizeof(Mixed),
         (int)char_signed_matches_limits);

  int jumped = 0;
  if (setjmp(jump_buffer) == 0) {
    longjmp(jump_buffer, 7);
  } else {
    jumped = 1;
  }

  return (m.b == 42 && char_signed_matches_limits &&
          sizeof(Mixed) == 2 * sizeof(long) && jumped)
             ? 0
             : 1;
}
