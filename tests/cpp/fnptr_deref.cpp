// Calling through a function pointer spelled with an explicit
// dereference: `(*fp)(...)` is a function designator, so the callee is
// the pointer value itself and no memory is read at the code address.

#include <cstdio>

static int twice(int x) { return 2 * x; }

int (*g_fp)(int) = twice;

int apply(int (*f)(int), int v) { return (*f)(v); }

struct Ops {
  int (*fn)(int);
};

int main() {
  int a = (*g_fp)(21);
  int b = apply(twice, 4);
  Ops ops = {twice};
  int c = (*ops.fn)(5);
  printf("%d %d %d\n", a, b, c);
  return (a == 42 && b == 8 && c == 10) ? 0 : 1;
}
