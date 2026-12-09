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


typedef __vector float VF4;
typedef __vector signed int VI4;
typedef __vector unsigned char VUB16;
typedef unsigned int VU4 __attribute__((vector_size(16)));

VF4 vaddf(VF4 a, VF4 b) { return a + b; }
VF4 vmulf(VF4 a, VF4 b) { return a * b; }
VU4 vaddi(VU4 a, VU4 b) { return a + b; }
VU4 vmuli(VU4 a, VU4 b) { return a * b; }
VF4 vshuffle(VF4 a, VF4 b) {
    VU4 mask = {2, 3, 4, 5};
    return __builtin_shuffle(a, b, mask);
}
long vcmp(VF4 a, VF4 b) {
    VU4 m = (VU4)(a > b);
    return m[0] == 0xffffffffu && m[1] == 0 && m[2] == 0xffffffffu && m[3] == 0;
}
long vvariadic(int n, ...) {
    __builtin_va_list ap;
    __builtin_va_start(ap, n);
    VF4 s = (VF4){0, 0, 0, 0};
    for (int i = 0; i < n; i++)
        s = s + __builtin_va_arg(ap, VF4);
    __builtin_va_end(ap);
    return (long)(s[0] + s[3]);
}
struct SV { VF4 v; long x; };
long usesv(struct SV s) { return (long)s.v[2] + s.x; }
struct SV mksv(VF4 v, long x) { struct SV s; s.v = v; s.x = x; return s; }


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


    {
        VF4 a = {1, 2, 3, 4};
        VF4 b = {10, 20, 30, 40};
        VF4 c = vaddf(a, b);
        if (c[0] != 11 || c[1] != 22 || c[2] != 33 || c[3] != 44) return 40;
        VF4 d = vmulf(a, b);
        if (d[0] != 10 || d[3] != 160) return 41;
        VU4 e = vaddi((VU4){1, 2, 3, 4}, (VU4){100, 200, 300, 400});
        if (e[2] != 303) return 42;
        VU4 f = vmuli((VU4){3, 4, 5, 6}, (VU4){10, 10, 10, 10});
        if (f[1] != 40 || f[3] != 60) return 43;
        VF4 h = vshuffle(a, b);
        if (h[0] != 3 || h[1] != 4 || h[2] != 10 || h[3] != 20) return 45;
        if (vcmp(a, (VF4){0, 5, 1, 9}) != 1) return 46;
        if (vvariadic(2, a, b) != 11 + 44) return 47;
        if (usesv(mksv(a, 5)) != 8) return 48;
        VF4 lit = {7, 8, 9, 10};
        if (lit[2] != 9) return 49;
        VUB16 ub = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
        VUB16 ub2 = {16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1};
        VUB16 uc = ub + ub2;
        if (uc[0] != 17 || uc[15] != 17) return 50;
    }

    {
        VF4 a = {1, 2, 3, 4};
        VF4 b = {10, 20, 30, 40};
        VF4 c = __builtin_vec_add(a, b);
        if (c[0] != 11 || c[3] != 44) return 60;
        VF4 d = __builtin_vec_madd(a, b, (VF4){1, 1, 1, 1});
        if (d[0] != 11 || d[2] != 91) return 61;
        VF4 e = __builtin_vec_perm(a, b, (VUB16){16, 17, 18, 19, 20, 21, 22, 23, 0, 1, 2, 3, 4, 5, 6, 7});
        if (e[0] != 10 || e[1] != 20 || e[2] != 1 || e[3] != 2) return 62;
        VF4 f = __builtin_vec_sel(a, b, (VU4){0xffffffffu, 0, 0xffffffffu, 0});
        if (f[0] != 1 || f[1] != 20 || f[2] != 3 || f[3] != 40) return 63;
        VU4 h = (VU4)__builtin_vec_cmpgt(a, b);
        if (h[0] != 0 || h[1] != 0) return 64;
        VU4 h2 = (VU4)__builtin_vec_cmpgt(b, a);
        if (h2[0] != 0xffffffffu || h2[3] != 0xffffffffu) return 65;
        float i1 = __builtin_vec_extract(a, 2);
        if (i1 != 3) return 66;
        VF4 j = __builtin_vec_splat(a, 1);
        if (j[0] != 2 || j[3] != 2) return 67;
        VF4 k = __builtin_vec_promote(9.0f, 3);
        if (k[3] != 9 || k[0] != 0) return 68;
        VI4 l = __builtin_vec_cts((VF4){1.6f, 2.4f, -1.6f, 2.5f});
        if (l[0] != 2 || l[1] != 2 || l[2] != -2 || l[3] != 2) return 69;
        VF4 m = __builtin_vec_ctf((VU4){1, 2, 3, 4});
        if (m[2] != 3) return 70;
        VU4 n = __builtin_vec_splats(5u);
        if (n[1] != 5) return 71;
        VF4 o = __builtin_vec_sld(a, b, 4);
        if (o[0] != 2 || o[3] != 10) return 72;
        VF4 pp = __builtin_vec_min(a, b);
        if (pp[0] != 1 || pp[3] != 4) return 73;
        VF4 q = __builtin_vec_abs((VF4){-1.5f, 2.5f, -3.5f, 4.5f});
        if (q[0] != 1.5f || q[2] != 3.5f) return 74;
        VU4 r = __builtin_vec_sl((VU4){1, 2, 3, 4}, 2);
        if (r[1] != 8) return 75;
        VF4 t = __builtin_vec_mergel(a, b);
        if (t[0] != 1 || t[1] != 10 || t[2] != 2 || t[3] != 20) return 76;
        VF4 u = __builtin_vec_mergeh(a, b);
        if (u[0] != 3 || u[1] != 30 || u[2] != 4 || u[3] != 40) return 77;
        VU4 v = __builtin_vec_ld(0, (const VU4 *)&a);
        if (v[2] != 0x40400000u) return 78;
        unsigned char buf[16];
        __builtin_vec_st((VU4){9, 8, 7, 6}, 0, buf);
        if (buf[3] != 9 || buf[7] != 8) return 79;
        VF4 w = __builtin_vec_insert(99.0f, a, 1);
        if (w[1] != 99 || w[0] != 1) return 80;
    }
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
