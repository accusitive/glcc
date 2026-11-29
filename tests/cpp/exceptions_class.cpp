// Class exception objects: the runtime destroys the thrown object, the
// catch parameter is copy-constructed from it, and both destructors run.
#include <cstdio>

struct E {
  int x;
  E(int v) : x(v) { std::printf("ctor %d\n", x); }
  E(const E &o) : x(o.x) { std::printf("copy %d\n", x); }
  ~E() { std::printf("dtor %d\n", x); }
};

void thrower() { throw E(5); }

int main() {
  try {
    thrower();
  } catch (E e) {
    std::printf("caught %d\n", e.x);
  }
  return 0;
}
