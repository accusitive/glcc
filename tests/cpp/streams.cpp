// C++ streams: ostringstream/istringstream construction, << / >> chains,
// str(), and destruction (the complete destructor, including the
// virtual-base cleanup path).
#include <cstdio>
#include <sstream>
#include <string>

int main() {
  {
    std::ostringstream os;
    os << "value=" << 42 << ' ' << 3.5 << ' ' << std::string("tail");
    std::string s = os.str();
    printf("[%s] len=%zu\n", s.c_str(), s.size());
  }

  {
    std::istringstream is("12 34 word");
    int a = 0;
    int b = 0;
    std::string w;
    is >> a >> b >> w;
    printf("%d %d %s\n", a, b, w.c_str());
  }

  {
    std::ostringstream os;
    for (int i = 0; i < 3; ++i) {
      os << i;
      if (i < 2) os << ',';
    }
    printf("%s\n", os.str().c_str());
  }
  return 0;
}
