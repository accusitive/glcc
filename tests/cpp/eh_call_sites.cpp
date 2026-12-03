// Exceptions through call sites without landing pads. Every call in a
// function with a personality must appear in the LSDA call-site table:
// the personality terminates on an IP it cannot find, and a call-site
// range that spills onto a preceding plain call would run destructors
// for objects that were never constructed.
#include <cstdio>
#include <stdexcept>
#include <string>

static int parse(const char *s) { return std::stoi(s); }

struct Guard {
  const char *name;
  explicit Guard(const char *n) : name(n) { printf("guard %s\n", name); }
  ~Guard() { printf("~%s\n", name); }
};

static int plain_throw_then_guard(const char *s) {
  int v = parse(s);
  Guard g("later");
  return v + 1;
}

static int caught_inside(const char *s) {
  Guard outer("outer");
  try {
    Guard inner("inner");
    int v = parse(s);
    return v;
  } catch (const std::invalid_argument &) {
    printf("caught inner\n");
  }
  return -1;
}

int main() {
  try {
    plain_throw_then_guard("nope");
  } catch (const std::invalid_argument &) {
    printf("caught outer\n");
  }
  // Sequenced explicitly: argument evaluation order is unspecified, and
  // both calls must be observed as separate call sites.
  int plain = plain_throw_then_guard("41");
  int inside = caught_inside("x");
  printf("%d %d\n", plain, inside);
  return 0;
}
