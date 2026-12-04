// A switch without `default` falls through to the statement after it:
// the default edge must reach that code, not an unreachable block.
// Also covers falling out of a case into the next label and out of the
// last case into the code after the switch.
#include <cstdio>

static int classify(int value) {
  int result = 0;
  switch (value) {
    case 1:
      result = 10;
      break;
    case 2:
      result = 20;
      break;
  }
  return result + 1;
}

static int fall_through(int value) {
  int result = 0;
  switch (value) {
    case 1:
      result += 1;
      // falls into case 2
    case 2:
      result += 2;
      break;
    case 3:
      result += 3;
      break;
  }
  return result;
}

static int last_case(int value) {
  int result = 0;
  switch (value) {
    case 7:
      result = 7;
  }
  return result;
}

int main() {
  for (int value = 0; value <= 4; ++value)
    printf("%d:%d:%d:%d\n", value, classify(value), fall_through(value), last_case(value));
  printf("7:%d\n", last_case(7));
  return 0;
}
