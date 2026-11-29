// catch(...) precedence: an inner catch-all beats an enclosing typed
// handler, while an earlier typed clause in the same try beats its own
// trailing catch-all.
#include <cstdio>

int main() {
  try {
    try {
      throw 5;
    } catch (...) {
      std::printf("inner all\n");
    }
  } catch (int) {
    std::printf("outer int\n");
  }

  try {
    throw 7;
  } catch (int) {
    std::printf("inner int\n");
  } catch (...) {
    std::printf("inner all 2\n");
  }

  return 0;
}
