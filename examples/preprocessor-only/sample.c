#include "greeting.h"

#define TIMES_TWO(x) ((x) + (x))
#define LIMIT 40

#if LIMIT > 20
#define ANSWER(msg) msg " (and preprocessing works)"
#else
#define ANSWER(msg) msg " (too small to matter)"
#endif

const char *message(void) {
    return ANSWER(GREETING);
}

int square_twice(int x) {
    return TIMES_TWO(x * x);
}
