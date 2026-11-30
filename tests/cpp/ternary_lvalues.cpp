// Conditional expressions whose arms are lvalues (locals and members):
// the result is an rvalue here, and a glvalue for `(c ? a : b) = v`.
#include <cstdio>

struct Pair {
  int first;
  int second;
};

static int pick(int a, int b, bool left) { return left ? a : b; }

static long mixed(int a, long b, bool left) { return left ? a : b; }

int main() {
  int a = 10;
  int b = 20;
  printf("%d %d %d\n", pick(a, b, true), pick(a, b, false),
         (int)mixed(3, 4000000000L, false));

  Pair p{1, 2};
  int &chosen = (p.first > 0) ? p.first : p.second;
  chosen = 7;
  printf("%d %d\n", p.first, p.second);

  const char *s = (a > b) ? "a>b" : "a<=b";
  printf("%s\n", s);

  int big = 100000;
  long wide = (a < big) ? a : big;
  printf("%ld\n", wide);
  return 0;
}
