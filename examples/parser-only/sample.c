#define SCALE 3

static int counter;

int add(int a, int b) {
    counter += a + b;
    return counter;
}

int scaled_sum(int x, int y, int z) {
    int total = add(x, y);
    total = add(total, z) * SCALE;
    return total;
}

int main(void) {
    return scaled_sum(1, 2, 3) == 18 ? 0 : 1;
}
