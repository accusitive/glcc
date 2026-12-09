/* Minimal runtime for the ppc64 smoke test: the native backend lowers
 * integer division to the libgcc helpers and memcpy/memset to libc
 * names, and the test links without a C library. */

static unsigned long long udivmod(unsigned long long n, unsigned long long d, unsigned long long *rem) {
    unsigned long long q = 0, r = 0;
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

unsigned long long __udivdi3(unsigned long long n, unsigned long long d) {
    unsigned long long r;
    return udivmod(n, d, &r);
}

unsigned long long __umoddi3(unsigned long long n, unsigned long long d) {
    unsigned long long r;
    udivmod(n, d, &r);
    return r;
}

long long __divdi3(long long a, long long b) {
    int neg = (a < 0) != (b < 0);
    unsigned long long ua = a < 0 ? -(unsigned long long)a : (unsigned long long)a;
    unsigned long long ub = b < 0 ? -(unsigned long long)b : (unsigned long long)b;
    unsigned long long r;
    unsigned long long q = udivmod(ua, ub, &r);
    return neg ? -(long long)q : (long long)q;
}

long long __moddi3(long long a, long long b) {
    int neg = a < 0;
    unsigned long long ua = a < 0 ? -(unsigned long long)a : (unsigned long long)a;
    unsigned long long ub = b < 0 ? -(unsigned long long)b : (unsigned long long)b;
    unsigned long long r;
    udivmod(ua, ub, &r);
    return neg ? -(long long)r : (long long)r;
}

void *memcpy(void *dst, const void *src, unsigned long long n) {
    unsigned char *d = dst;
    const unsigned char *s = src;
    for (unsigned long long i = 0; i < n; i++)
        d[i] = s[i];
    return dst;
}

void *memset(void *dst, int c, unsigned long long n) {
    unsigned char *d = dst;
    for (unsigned long long i = 0; i < n; i++)
        d[i] = (unsigned char)c;
    return dst;
}
