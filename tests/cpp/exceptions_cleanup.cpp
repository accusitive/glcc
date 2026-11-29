// Destructors run while an exception unwinds: across several frames, and
// for objects constructed inside a catch handler whose body throws on.
#include <cstdio>

struct G {
  int id;
  G(int i) : id(i) { std::printf("+%d\n", id); }
  ~G() { std::printf("-%d\n", id); }
};

void depth2() {
  G c(3);
  throw 7;
}

void depth1() {
  G b(2);
  depth2();
}

int main() {
  try {
    G a(1);
    depth1();
  } catch (int e) {
    std::printf("caught %d\n", e);
  }

  try {
    try {
      throw 1;
    } catch (int) {
      G g(2);
      throw 3;
    }
  } catch (int e) {
    std::printf("outer %d\n", e);
  }

  std::printf("done\n");
  return 0;
}
