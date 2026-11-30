// Switch bodies that declare locals and temporaries in their cases:
// the allocations must dominate every case (a dead entry block would
// leave the case labels reading uninitialized storage).
#include <cstdio>
#include <string>
#include <vector>

struct Sink {
  std::string text;
  explicit Sink(const char *s) : text(s) {}
  ~Sink() { printf("~%s\n", text.c_str()); }
};

static int run(int kind) {
  int result = 0;
  switch (kind) {
    case 0: {
      std::string value = "zero";
      result = (int)value.size();
      break;
    }
    case 1: {
      Sink sink("one");
      std::vector<int> v{1, 2, 3};
      result = (int)v.size() + (int)sink.text.size();
      break;
    }
    case 2: {
      std::string joined;
      for (int i = 0; i < 4; ++i) joined += static_cast<char>('a' + i);
      result = (int)joined.size();
      break;
    }
    default:
      result = -1;
      break;
  }
  return result;
}

int main() {
  for (int k = -1; k <= 3; ++k) printf("%d:%d\n", k, run(k));
  return 0;
}
