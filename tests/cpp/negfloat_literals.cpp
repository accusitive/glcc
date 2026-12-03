// Negative floating literals are folded by EDG before the backend sees
// them. The fold must keep the sign bit: a target whose long double is
// plain double (Windows) used to lose it because the bridge typed the
// value as x87 f80.
#include <cstdio>

static double neg_one() { return -1.0; }
static float neg_one_f() { return -1.0f; }
static long double neg_one_ld() { return -1.0L; }
static double folded() { return 1.0 + -2.0; }
static long double folded_ld() { return 0.5L - 1.5L; }

int main() {
  printf("%.1f %.1f %.1f\n", neg_one(), (double)neg_one_f(), (double)neg_one_ld());
  printf("%.1f %.1f\n", folded(), (double)folded_ld());
  if (neg_one() != -1.0) return 1;
  if (neg_one_f() != -1.0f) return 2;
  if ((double)neg_one_ld() != -1.0) return 3;
  if (folded() != -1.0) return 4;
  if ((double)folded_ld() != -1.0) return 5;
  return 0;
}
