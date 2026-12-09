/* Feature smoke test for the big-endian ppc64 native backend. */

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

unsigned b32(unsigned x) {
    return __builtin_bswap32(x);
}
unsigned long b64(unsigned long x) {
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


/* Inline asm (PPC64 native backend): register/FPR classes, ties,
 * memory operands, symbolic immediates, calls, and asm goto. */
int asm_extval = 77;
int asm_extfn(int x) { return x + 100; }
typedef float asmVF4 __attribute__((vector_size(16)));
static asmVF4 asm_vadd(asmVF4 a, asmVF4 b) { asmVF4 c; __asm__ ("vaddfp %0, %1, %2" : "=v"(c) : "v"(a), "v"(b)); return c; }
static int asm_clz(int x) { int n; __asm__ ("cntlzw %0, %1" : "=r"(n) : "r"(x)); return n; }
static double asm_fabs(double x) { double y; __asm__ ("fabs %0, %1" : "=f"(y) : "f"(x)); return y; }
static int asm_tie(int x) { __asm__ ("addi %0, %0, 3" : "+r"(x)); return x; }
static int asm_mem_load(int *p) { int v; __asm__ ("lwz %0, %1" : "=r"(v) : "m"(*p)); return v; }
static void asm_mem_store(int *p, int v) { __asm__ ("stw %1, %0" : "=m"(*p) : "r"(v)); }
static void *asm_sym(void) { void *p; __asm__ ("lis %0, %a1@ha\n\taddi %0, %0, %a1@l" : "=r"(p) : "i"(&asm_extval)); return p; }
static int asm_branch(int x) { int y; __asm__ ("mr r3, %1\n\tbl asm_extfn\n\tmr %0, r3" : "=r"(y) : "r"(x) : "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10", "r11", "r12", "lr", "ctr"); return y; }
static int asm_goto(int x) { int y = 1; __asm__ goto ("cmpwi %1, 0\n\tbeq %l[zero]" : "+r"(y) : "r"(x) : : zero); return y; zero: return 2; }

int main(void) {
    long s = 0;
    for (int i = 0; i < 10; i++)
        s += i;
    if (s != 45) return 1;
    {
        if (asm_clz(1) != 31 || asm_clz(0) != 32) return 90;
        if (asm_fabs(-2.5) != 2.5) return 91;
        if (asm_tie(4) != 7) return 92;
        int cell = 123;
        if (asm_mem_load(&cell) != 123) return 93;
        asm_mem_store(&cell, 55);
        if (cell != 55) return 94;
        if (asm_sym() != (void *)&asm_extval) return 95;
        if (asm_branch(1) != 101) return 96;
        if (asm_goto(0) != 2) return 97;
        if (asm_goto(9) != 1) return 98;
        { asmVF4 va = {1, 2, 3, 4}, vb = {10, 20, 30, 40}; asmVF4 vc = asm_vadd(va, vb); if (vc[0] != 11 || vc[3] != 44) return 84; }
    }
    if (sum10(1, 2, 3, 4, 5, 6, 7, 8, 9, 10) != 55) return 2;
    if (fact(6) != 720) return 3;
    if (usep(mk(4, 2)) != 42) return 4;
    if (use4(mk4(-12, 3, 4)) != -1166) return 26;
    if (useh(mkh(1.5, 2.25)) != 3.75) return 5;
    struct Big b = mkbig(5);
    if (usebig(b) != 5 + 14) return 6;
    if (dsum(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14) != 105.0) return 7;
    if (vsum(5, 1L, 2L, 3L, 4L, 5L) != 15) return 8;
    if (vsum(10, 1L, 2L, 3L, 4L, 5L, 6L, 7L, 8L, 9L, 10L) != 55) return 27;
    if (vmix(4, 0.5, 1.5, 10L, 2.5, 20L) != 33) return 9;
    if (apply(addl, 20, 22) != 42) return 10;
    if (sw(7) != 70 || sw(4) != 99 || sw(3) != 30) return 11;
    if (g + arr[3] != 104) return 12;

    volatile long a = 100, d = 7;
    if (a / d != 14 || a % d != 2) return 13;
    volatile long na = -100;
    if (na / d != -14 || na % d != -2) return 14;
    volatile unsigned long ua = 0xffffffffffffffffUL;
    if (ua / 3 != 0x5555555555555555UL) return 15;

    volatile int i = -7;
    volatile unsigned u = 0xffffffffu;
    volatile long l = -1234567890123L;
    volatile unsigned long ul = (1UL << 60);
    volatile short sh = -123;
    volatile unsigned short us = 65535;
    volatile signed char sc = -100;
    volatile unsigned char uc = 200;
    if ((long)i != -7) return 16;
    if ((unsigned long)u != 0xffffffffUL) return 17;
    if ((double)i != -7.0) return 18;
    if ((long)(double)l != l) return 19;
    if ((unsigned long)(double)ul != ul) return 20;
    if ((long)sh != -123 || (unsigned long)us != 65535) return 21;
    if ((long)sc != -100 || (unsigned long)uc != 200) return 22;
    if ((sh >> 2) != -31 || (us >> 2) != 16383) return 23;
    if (b32(0x12345678u) != 0x78563412u) return 28;
    if (b64(0x0123456789abcdefUL) != 0xefcdab8967452301UL) return 29;

    char src[32], dst[32];
    for (int k = 0; k < 32; k++)
        src[k] = (char)k;
    __builtin_memcpy(dst, src, 32);
    for (int k = 0; k < 32; k++)
        if (dst[k] != (char)k) return 24;
    __builtin_memset(dst, 0x5a, 32);
    for (int k = 0; k < 32; k++)
        if (dst[k] != 0x5a) return 25;
    return 0;
}
