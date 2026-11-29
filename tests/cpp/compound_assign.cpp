// Compound assignment operators: each must apply its own operation
// (>>= is not |=, <<= is not &, and so on), on signed and unsigned
// values and through the same statement expression.
#include <cstdio>

struct Bits {
  unsigned value;
  Bits &operator>>=(int n) {
    value >>= n;
    return *this;
  }
};

int main() {
  int a = 4096;
  a >>= 4;
  a <<= 1;
  a |= 3;
  a &= 0x7f;
  a ^= 0x55;
  a %= 97;
  a += 40;
  a -= 7;
  a *= 3;
  a /= 2;

  unsigned u = 0xdeadbeefu;
  u >>= 8;
  u <<= 4;
  u |= 0xfu;
  u &= 0xffffu;
  u ^= 0xaaaaaaaau;
  u %= 1000u;

  Bits b{0x1234};
  b >>= 4;

  long long wide = 1;
  for (int i = 0; i < 20; ++i) wide <<= 3;
  wide >>= 30;

  printf("a=%d u=%u b=%u wide=%lld\n", a, u, b.value, wide);
  return 0;
}
