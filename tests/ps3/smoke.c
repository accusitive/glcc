/* Feature smoke test for the PS3 (CellOS Lv-2) native backend under
 * qemu-ppc64. Exercises the ILP32 data model, unified parameter
 * slots, aggregate right-justification, variadic small aggregates,
 * function pointers through 8-byte descriptors, and 64-bit division
 * through the libgcc helpers in runtime.c. Cross-checks against
 * ppu-lv2-gcc output are documented in docs/ps3.md. */

typedef __WCHAR_TYPE__ my_wchar_t;

long g = 100;
long arr[4] = {1, 2, 3, 4};

long sum10(long a, long b, long c, long d, long e, long f, long g, long h, long i, long j) {
    return a + b + c + d + e + f + g + h + i + j;
}

long fact(int n) {
    return n <= 1 ? 1 : n * fact(n - 1);
}

struct P {
    long x, y;
};
struct P mk(long a, long b) {
    struct P p;
    p.x = a;
    p.y = b;
    return p;
}
long usep(struct P p) {
    return p.x * 10 + p.y;
}

struct S4 {
    short a;
    char b, c;
};
struct S4 mk4(short a, char b, char c) {
    struct S4 s;
    s.a = a;
    s.b = b;
    s.c = c;
    return s;
}
long use4(struct S4 s) {
    return s.a * 100 + s.b * 10 + s.c;
}

struct S1 {
    unsigned char c;
};
long use1(struct S1 s) {
    return s.c;
}

struct S3 {
    unsigned char c[3];
};
long use3(struct S3 s) {
    return s.c[2] * 100 + s.c[0];
}

struct S5 {
    unsigned char c[5];
};
long use5(struct S5 s) {
    return s.c[4] * 1000 + s.c[0];
}

struct H {
    double a, b;
};
struct H mkh(double a, double b) {
    struct H h;
    h.a = a;
    h.b = b;
    return h;
}
double useh(struct H h) {
    return h.a + h.b;
}

struct Big {
    long a[10];
};
struct Big mkbig(long x) {
    struct Big b;
    for (int i = 0; i < 10; i++)
        b.a[i] = x + i;
    return b;
}
long usebig(struct Big b) {
    return b.a[0] + b.a[9];
}

double dsum(double a, double b, double c, double d, double e, double f, double g, double h,
            double i, double j, double k, double l, double m, double n) {
    return a + b + c + d + e + f + g + h + i + j + k + l + m + n;
}

long mix(long a, double b, long c, double d, long e, long f, long g, long h, long i, long j) {
    return a + c + e + f + g + h + i + j + (long)(b + d);
}

long vsum(int n, ...) {
    __builtin_va_list ap;
    __builtin_va_start(ap, n);
    long s = 0;
    for (int i = 0; i < n; i++)
        s += __builtin_va_arg(ap, long);
    __builtin_va_end(ap);
    return s;
}

long vmix(int n, double d, ...) {
    __builtin_va_list ap;
    __builtin_va_start(ap, d);
    long s = (long)d;
    for (int i = 0; i < n; i++) {
        if (i & 1)
            s += __builtin_va_arg(ap, long);
        else
            s += (long)__builtin_va_arg(ap, double);
    }
    __builtin_va_end(ap);
    return s;
}

struct S4 vagg4(int n, ...) {
    __builtin_va_list ap;
    __builtin_va_start(ap, n);
    struct S4 s = __builtin_va_arg(ap, struct S4);
    __builtin_va_end(ap);
    return s;
}

long long vll(int n, ...) {
    __builtin_va_list ap;
    __builtin_va_start(ap, n);
    long long s = 0;
    for (int i = 0; i < n; i++)
        s += __builtin_va_arg(ap, long long);
    __builtin_va_end(ap);
    return s;
}

unsigned b32(unsigned x) {
    return __builtin_bswap32(x);
}
unsigned long long b64(unsigned long long x) {
    return __builtin_bswap64(x);
}

long addl(long a, long b) {
    return a + b;
}
long apply(long (*fp)(long, long), long a, long b) {
    return fp(a, b);
}

int sw(int x) {
    switch (x) {
    case 1: return 10;
    case 2: return 20;
    case 3: return 30;
    case 7: return 70;
    default: return 99;
    }
}

int main(void) {
    /* Data model: ILP32 with 64-bit registers. */
    if (sizeof(long) != 4) return 100;
    if (sizeof(void *) != 4) return 101;
    if (sizeof(unsigned long) != 4) return 102;
    if (sizeof(long long) != 8) return 103;
    if (sizeof(long double) != 8) return 104;
    if (sizeof(my_wchar_t) != 2) return 105;
    if (((char)-1) > 0) return 106;
    if (((my_wchar_t)-1) < 0) return 107;
    if (sizeof(__builtin_va_list) != 4) return 108;

    long s = 0;
    for (int i = 0; i < 10; i++)
        s += i;
    if (s != 45) return 1;
    if (sum10(1, 2, 3, 4, 5, 6, 7, 8, 9, 10) != 55) return 2;
    if (fact(6) != 720) return 3;
    if (usep(mk(4, 2)) != 42) return 4;
    if (use4(mk4(-12, 3, 4)) != -1166) return 26;
    {
        struct S1 s1;
        s1.c = 200;
        if (use1(s1) != 200) return 27;
        struct S3 s3;
        s3.c[0] = 1;
        s3.c[1] = 2;
        s3.c[2] = 3;
        if (use3(s3) != 301) return 28;
        struct S5 s5;
        for (int k = 0; k < 5; k++)
            s5.c[k] = (unsigned char)(k + 1);
        if (use5(s5) != 5001) return 29;
    }
    if (useh(mkh(1.5, 2.25)) != 3.75) return 5;
    struct Big b = mkbig(5);
    if (usebig(b) != 5 + 14) return 6;
    if (dsum(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14) != 105.0) return 7;
    if (mix(1, 0.5, 2, 0.25, 3, 4, 5, 6, 7, 8) != 1 + 2 + 3 + 4 + 5 + 6 + 7 + 8) return 30;
    if (vsum(5, 1L, 2L, 3L, 4L, 5L) != 15) return 8;
    if (vsum(10, 1L, 2L, 3L, 4L, 5L, 6L, 7L, 8L, 9L, 10L) != 55) return 9;
    if (vmix(4, 0.5, 1.5, 10L, 2.5, 20L) != 33) return 10;
    if (use4(vagg4(1, mk4(7, 8, 9))) != 789) return 31;
    if (vll(2, 100LL, 200LL) != 300) return 32;
    if (apply(addl, 20, 22) != 42) return 11;
    if (sw(7) != 70 || sw(4) != 99 || sw(3) != 30) return 12;
    if (g + arr[3] != 104) return 13;

    volatile long a = 100, d = 7;
    if (a / d != 14 || a % d != 2) return 14;
    volatile long na = -100;
    if (na / d != -14 || na % d != -2) return 15;
    volatile unsigned long ua = 0xffffffffUL;
    if (ua / 3 != 0x55555555UL) return 16;
    volatile long long la = 100;
    if (la / 7 != 14 || la % 7 != 2) return 33;

    volatile int i = -7;
    volatile unsigned u = 0xffffffffu;
    volatile long l = -1234567;
    volatile unsigned long ul = (1UL << 28);
    volatile short sh = -123;
    volatile unsigned short us = 65535;
    volatile signed char sc = -100;
    volatile unsigned char uc = 200;
    volatile long long ll = -1234567890123LL;
    if ((long)i != -7) return 17;
    if ((unsigned long)u != 0xffffffffUL) return 18;
    if ((double)i != -7.0) return 19;
    if ((long)(double)l != l) return 20;
    if ((unsigned long)(double)ul != ul) return 21;
    if ((long)sh != -123 || (unsigned long)us != 65535) return 22;
    if ((long)sc != -100 || (unsigned long)uc != 200) return 23;
    if ((sh >> 2) != -31 || (us >> 2) != 16383) return 24;
    if ((long long)(double)ll != ll) return 34;
    if (b32(0x12345678u) != 0x78563412u) return 35;
    if (b64(0x0123456789abcdefLL) != (long long)0xefcdab8967452301ULL) return 36;

    /* long double is double. */
    {
        long double ld = 1.5L;
        if ((double)(ld * 2.0L) != 3.0) return 37;
    }

    char src[32], dst[32];
    for (int k = 0; k < 32; k++)
        src[k] = (char)k;
    __builtin_memcpy(dst, src, 32);
    for (int k = 0; k < 32; k++)
        if (dst[k] != (char)k) return 25;
    __builtin_memset(dst, 0x5a, 32);
    for (int k = 0; k < 32; k++)
        if (dst[k] != 0x5a) return 38;
    return 0;
}
