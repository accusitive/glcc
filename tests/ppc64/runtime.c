/* Minimal runtime for the ppc64 smoke test: the native backend lowers
 * integer division to the libgcc helpers and memcpy/memset to libc
 * names, and the test links without a C library. */

static unsigned long udivmod(unsigned long n, unsigned long d, unsigned long *rem) {
    unsigned long q = 0, r = 0;
    for (int i = 63; i >= 0; i--) {
        r = (r << 1) | ((n >> i) & 1UL);
        if (r >= d) {
            r -= d;
            q |= 1UL << i;
        }
    }
    *rem = r;
    return q;
}

unsigned long __udivdi3(unsigned long n, unsigned long d) {
    unsigned long r;
    return udivmod(n, d, &r);
}

unsigned long __umoddi3(unsigned long n, unsigned long d) {
    unsigned long r;
    udivmod(n, d, &r);
    return r;
}

long __divdi3(long a, long b) {
    int neg = (a < 0) != (b < 0);
    unsigned long ua = a < 0 ? -(unsigned long)a : (unsigned long)a;
    unsigned long ub = b < 0 ? -(unsigned long)b : (unsigned long)b;
    unsigned long r;
    unsigned long q = udivmod(ua, ub, &r);
    return neg ? -(long)q : (long)q;
}

long __moddi3(long a, long b) {
    int neg = a < 0;
    unsigned long ua = a < 0 ? -(unsigned long)a : (unsigned long)a;
    unsigned long ub = b < 0 ? -(unsigned long)b : (unsigned long)b;
    unsigned long r;
    udivmod(ua, ub, &r);
    return neg ? -(long)r : (long)r;
}

void *memcpy(void *dst, const void *src, unsigned long n) {
    unsigned char *d = dst;
    const unsigned char *s = src;
    for (unsigned long i = 0; i < n; i++)
        d[i] = s[i];
    return dst;
}

void *memset(void *dst, int c, unsigned long n) {
    unsigned char *d = dst;
    for (unsigned long i = 0; i < n; i++)
        d[i] = (unsigned char)c;
    return dst;
}
