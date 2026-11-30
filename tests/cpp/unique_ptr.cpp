// std::unique_ptr: the compiler-generated constructor chains
// (unique_ptr -> __uniq_ptr_data -> __uniq_ptr_impl -> tuple) must pass
// the managed pointer by value, not the address of the parameter slot.
#include <cstdio>
#include <memory>
#include <utility>
#include <vector>

struct Base {
  virtual ~Base() {}
  virtual int value() const = 0;
};

struct Derived : Base {
  int v;
  explicit Derived(int x) : v(x) {}
  int value() const override { return v; }
};

static std::unique_ptr<Base> make(int v) { return std::unique_ptr<Base>(new Derived(v)); }

int main() {
  {
    std::unique_ptr<int> p(new int(5));
    printf("%d\n", *p);
  }
  {
    std::unique_ptr<Base> a(new Derived(42));
    std::unique_ptr<Base> b = std::move(a);
    printf("%d %d\n", b->value(), a ? 1 : 0);
  }
  {
    std::unique_ptr<Base> c = make(7);
    std::vector<std::unique_ptr<Base>> owners;
    owners.push_back(std::move(c));
    owners.push_back(make(9));
    int total = 0;
    for (const auto &o : owners) total += o->value();
    printf("%zu %d\n", owners.size(), total);
  }
  {
    std::unique_ptr<int[]> arr(new int[4]{1, 2, 3, 4});
    printf("%d %d\n", arr[0], arr[3]);
  }
  return 0;
}
