// Second translation unit of multi_tu.cpp (not a standalone test; the
// runner skips *_part.cpp and links it into multi_tu).
#include <string>

#include "multi_tu.hpp"

namespace {
struct Circle : Shape {
  const char *name() const override { return "circle"; }
  double area() const override { return 3.0; }
};

struct Square : Shape {
  const char *name() const override { return "square"; }
  double area() const override { return 4.0; }
};
} // namespace

Shape *make_circle() { return new Circle(); }
Shape *make_square() { return new Square(); }

const std::string &part_prefix() {
  static const std::string prefix = "hello";
  return prefix;
}

int part_twice(int v) { return twice(v) + 1; }
