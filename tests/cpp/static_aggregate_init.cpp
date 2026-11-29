// Static initializers with nested aggregates: an array of structs whose
// first member relocates to a string literal, plus nested arrays and an
// array of arrays. Each element must land at its own offset.
#include <cstdio>

struct Entity {
  const char *pattern;
  int length;
  char value;
};

static const Entity entities[5] = {
    {"quot", 4, '"'}, {"amp", 3, '&'}, {"apos", 4, '\''}, {"lt", 2, '<'},
    {"gt", 2, '>'},
};

struct Matrix {
  int rows[2][3];
  const char *name;
  double scale;
};

static const Matrix matrices[2] = {
    {{1, 2, 3, 4, 5, 6}, "first", 0.5},
    {{7, 8, 9, 10, 11, 12}, "second", 1.5},
};

static const char *names[] = {"zero", "one", "two"};

int main() {
  for (int i = 0; i < 5; ++i) {
    printf("%d:%s/%d/%c ", i, entities[i].pattern, entities[i].length,
           entities[i].value);
  }
  printf("\n");
  for (int m = 0; m < 2; ++m) {
    int sum = 0;
    for (int r = 0; r < 2; ++r)
      for (int c = 0; c < 3; ++c) sum += matrices[m].rows[r][c];
    printf("%s sum=%d scale=%.1f\n", matrices[m].name, sum, matrices[m].scale);
  }
  printf("names=%s,%s,%s\n", names[0], names[1], names[2]);
  return 0;
}
