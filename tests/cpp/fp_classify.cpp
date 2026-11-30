// std::isnan/isinf/isfinite/isnormal/signbit and fpclassify for float,
// double, and long double: libstdc++ forwards these to the compiler
// builtins, which glcpp lowers through the per-width classification
// entry points.
#include <cmath>
#include <cstdio>

int main() {
  const double zero = 0.0;
  const double values[] = {
      0.0, -0.0, 1.0, -2.5, 1.0 / zero, -1.0 / zero, zero / zero, 1e-310,
      2.2250738585072014e-308,
  };
  for (double v : values) {
    printf("%d%d%d%d%d ", (int)std::isnan(v), (int)std::isinf(v),
           (int)std::isfinite(v), (int)std::isnormal(v), (int)std::signbit(v));
  }
  printf("\n");

  const float floats[] = {0.0f, 1.0f, -3.5f, 1e-40f, 3.4028235e38f,
                          1.0f / 0.0f, 0.0f / 0.0f};
  for (float f : floats) {
    printf("%d%d%d%d%d ", (int)std::isnan(f), (int)std::isinf(f),
           (int)std::isfinite(f), (int)std::isnormal(f), (int)std::signbit(f));
  }
  printf("\n");

  const long double lds[] = {0.0L, 1.0L, -2.0L, 1e-4940L,
                             1.0L / 0.0L, 0.0L / 0.0L};
  for (long double ld : lds) {
    printf("%d%d%d%d%d ", (int)std::isnan(ld), (int)std::isinf(ld),
           (int)std::isfinite(ld), (int)std::isnormal(ld),
           (int)std::signbit(ld));
  }
  printf("\n");

  printf("class=%d\n", (int)std::fpclassify(1.0));
  printf("class=%d\n", (int)std::fpclassify(1e-310));
  printf("class=%d\n", (int)std::fpclassify(zero / zero));
  return 0;
}
