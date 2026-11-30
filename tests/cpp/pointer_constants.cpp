// Non-zero integer constants cast to pointers: aggregate initializers
// (and plain assignment) keep the absolute address instead of folding
// the value to null.
#include <cstdio>

struct Holder {
  void *address;
  long tag;
  const char *text;
  bool *flag;
};

static const Holder static_holder = {(void *)0x1000, 7, "text", (bool *)0x2000};

int main() {
  Holder local = {(void *)0x3000, 9, "local", (bool *)0x4000};
  void *direct = (void *)0x5000;
  printf("%lx %ld %s %lx\n", (unsigned long)local.address, local.tag,
         local.text, (unsigned long)local.flag);
  printf("%lx %ld %s %lx\n", (unsigned long)static_holder.address,
         static_holder.tag, static_holder.text,
         (unsigned long)static_holder.flag);
  printf("%lx %d\n", (unsigned long)direct, (int)(direct != (void *)0x5000));
  return 0;
}
