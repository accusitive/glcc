// Shared header for the multi-TU test. The virtual functions are all
// inline, so Shape's vtable/typeinfo are vague-linkage entities that
// both TUs emit; the function template is instantiated in both.
#pragma once

#include <string>

class Shape {
public:
  virtual ~Shape() {}
  virtual const char *name() const = 0;
  virtual double area() const { return 0.0; }
};

Shape *make_circle();
Shape *make_square();

const std::string &part_prefix();
int part_twice(int v);

template <typename T> T twice(T v) { return v + v; }
