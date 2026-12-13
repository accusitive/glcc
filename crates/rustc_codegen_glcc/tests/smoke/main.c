#include <stdio.h>

struct Point {
    int x, y;
};
struct Point make_point(void);
int point_sum(struct Point);
int dist2(struct Point);
int shape_area_code(int);
double fcalc(double, double);
int flt_cmp(double, double);
int bump(void);
int slice_sum(const int *, unsigned long);
int array_sum(void);
int fib(int);
int divmod(int, int);
unsigned udivmod(unsigned, unsigned);
unsigned long str_len(void);
unsigned char str_byte(unsigned long);
int use_fn_ptr(void);
unsigned shifts(unsigned, unsigned);
int deref_field(const int *, unsigned long);
int char_at(void);
int bool_ops(int, int);
int checked_add(int, int);
int nested(void);
struct Node {
    int val;
    struct Node *next;
};
int list_sum(struct Node *);
int result_like(int);
int str_eq_glcc(void);

static int fails = 0;
#define CHECK(name, got, want)                                                     \
    do {                                                                           \
        long g = (long)(got), w = (long)(want);                                    \
        if (g != w) {                                                              \
            printf("FAIL %s: got %ld want %ld\n", name, g, w);                     \
            fails++;                                                               \
        } else                                                                     \
            printf("ok %s = %ld\n", name, g);                                      \
    } while (0)

int main(void) {
    struct Point p = make_point();
    CHECK("point.x", p.x, 3);
    CHECK("point.y", p.y, 4);
    CHECK("point_sum", point_sum(p), 7);
    CHECK("dist2", dist2(p), 25);
    CHECK("shape0", shape_area_code(0), 0);
    CHECK("shape1", shape_area_code(1), 100);
    CHECK("shape2", shape_area_code(9), 15);
    double fc = fcalc(6.0, 3.0);
    if (fc != 20.0) {
        printf("FAIL fcalc %f\n", fc);
        fails++;
    } else
        printf("ok fcalc\n");
    CHECK("flt_lt", flt_cmp(1.5, 2.5), -1);
    CHECK("flt_eq", flt_cmp(2.5, 2.5), 0);
    CHECK("flt_gt", flt_cmp(3.5, 2.5), 1);
    CHECK("bump1", bump(), 42);
    CHECK("bump2", bump(), 44);
    int arr[4] = {10, 20, 12, 0};
    CHECK("slice_sum", slice_sum(arr, 4), 42);
    CHECK("array_sum", array_sum(), 10);
    CHECK("fib10", fib(10), 55);
    CHECK("divmod", divmod(37, 5), 702);
    CHECK("divmod_neg", divmod(-37, 5), -702);
    CHECK("udivmod", udivmod(37, 5), 702);
    CHECK("str_len", str_len(), 11);
    CHECK("str_byte", str_byte(2), 'c');
    CHECK("fn_ptr", use_fn_ptr(), 81);
    CHECK("shifts", shifts(8, 2), 34);
    CHECK("deref_field", deref_field(arr, 3), 10);
    CHECK("char_at", char_at(), 97 + 0x1f600);
    CHECK("bool_ops", bool_ops(1, 0), 2);
    CHECK("bool_ops2", bool_ops(0, 0), 1);
    CHECK("checked_add", checked_add(20, 22), 42);
    CHECK("nested", nested(), 95);
    struct Node c = {3, 0}, b = {2, &c}, a = {1, &b};
    CHECK("list_sum", list_sum(&a), 6);
    CHECK("result_like_pos", result_like(5), 10);
    CHECK("result_like_neg", result_like(-5), 15);
    CHECK("str_eq", str_eq_glcc(), 1);
    printf(fails ? "FAILURES %d\n" : "ALL OK\n", fails);
    return fails != 0;
}
