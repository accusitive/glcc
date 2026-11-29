// Main translation unit of the multi-TU test: links with
// multi_tu_part.cpp. Covers per-TU front-end state (two EDG
// invocations in one process), weak vtables/typeinfo for a class with
// virtuals defined in a header, and template instantiations (std::string
// and an explicit function template) emitted in both TUs.
#include <cstdio>
#include <string>
#include <vector>

#include "multi_tu.hpp"

int main() {
  Shape *shapes[] = {make_circle(), make_square()};
  double total = 0;
  for (Shape *s : shapes) {
    printf("%s=%.2f ", s->name(), s->area());
    total += s->area();
  }
  printf("\n");

  std::vector<std::string> words;
  words.push_back(part_prefix());
  words.push_back("world");
  std::string joined;
  for (const std::string &w : words) {
    if (!joined.empty()) joined += " ";
    joined += w;
  }
  printf("joined=[%s] len=%zu twice=%d\n", joined.c_str(), joined.size(),
         twice(21) + part_twice(0));
  return 0;
}
