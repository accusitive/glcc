// Variadic functions: va_start/va_arg/va_end/va_copy on ints, doubles,
// pointers, and passing a va_list through to vsnprintf.
#include <cstdarg>
#include <cstdio>
#include <cstring>

static long sum_ints(int n, ...) {
  va_list ap;
  va_start(ap, n);
  long total = 0;
  for (int i = 0; i < n; ++i) total += va_arg(ap, int);
  va_end(ap);
  return total;
}

static double sum_doubles(int n, ...) {
  va_list ap;
  va_start(ap, n);
  double total = 0;
  for (int i = 0; i < n; ++i) total += va_arg(ap, double);
  va_end(ap);
  return total;
}

static int count_strings(int n, ...) {
  va_list ap;
  va_start(ap, n);
  va_list copy;
  va_copy(copy, ap);
  int first = n > 0 ? (int)strlen(va_arg(copy, const char *)) : 0;
  int total = 0;
  for (int i = 0; i < n; ++i) total += (int)strlen(va_arg(ap, const char *));
  va_end(copy);
  va_end(ap);
  return total * 100 + first;
}

static int format(char *out, size_t cap, const char *fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  int n = vsnprintf(out, cap, fmt, ap);
  va_end(ap);
  return n;
}

int main() {
  char buf[64];
  int n = format(buf, sizeof buf, "%s-%d-%.1f", "ok", 42, 2.5);
  printf("sum=%ld dsum=%.2f strings=%d fmt=%d [%s]\n", sum_ints(4, 1, 2, 3, 4),
         sum_doubles(3, 1.5, 2.25, 3.0), count_strings(2, "ab", "cdef"), n, buf);
  return 0;
}
