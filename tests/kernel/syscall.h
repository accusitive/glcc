/* Raw syscall layer for the freestanding kernel boot tests.
 *
 * sys6 is a naked function: it shifts the ABI argument registers
 * into syscall position with literal moves (each source is read
 * before the following move overwrites it), so no operand
 * allocation can permute the arguments. */
#ifndef GLCC_KERNEL_TEST_SYSCALL_H
#define GLCC_KERNEL_TEST_SYSCALL_H

typedef unsigned long size_t;
typedef long ssize_t;

#if defined(__x86_64__)
#define NR_read 0
#define NR_write 1
#define NR_openat 257
#define NR_close 3
#define NR_nanosleep 35
#define NR_getpid 39
#define NR_fork 57
#define NR_execve 59
#define NR_exit 60
#define NR_wait4 61
#define NR_munmap 11
#define NR_mmap 9
#define NR_brk 12
#define NR_uname 63
#define NR_exit_group 231
#define NR_clock_gettime 228
#define NR_reboot 169
#define NR_pipe2 293
__attribute__((naked)) static long sys6(long n, long a, long b, long c, long d, long e, long f)
{
    asm volatile("mov %rdi, %rax\n\t"
                 "mov %rsi, %rdi\n\t"
                 "mov %rdx, %rsi\n\t"
                 "mov %rcx, %rdx\n\t"
                 "mov %r8, %r10\n\t"
                 "mov %r9, %r8\n\t"
                 "mov 8(%rsp), %r9\n\t"
                 "syscall\n\t"
                 "ret\n");
}
#elif defined(__aarch64__)
#define NR_read 63
#define NR_write 64
#define NR_openat 56
#define NR_close 57
#define NR_nanosleep 101
#define NR_getpid 172
#define NR_fork 220
#define NR_execve 221
#define NR_exit 93
#define NR_wait4 260
#define NR_munmap 215
#define NR_mmap 222
#define NR_brk 214
#define NR_uname 160
#define NR_exit_group 94
#define NR_clock_gettime 113
#define NR_reboot 142
#define NR_pipe2 59
__attribute__((naked)) static long sys6(long n, long a, long b, long c, long d, long e, long f)
{
    asm volatile("mov x8, x0\n\t"
                 "mov x0, x1\n\t"
                 "mov x1, x2\n\t"
                 "mov x2, x3\n\t"
                 "mov x3, x4\n\t"
                 "mov x4, x5\n\t"
                 "mov x5, x6\n\t"
                 "svc #0\n\t"
                 "ret\n");
}
#elif defined(__riscv) && __riscv_xlen == 64
#define NR_read 63
#define NR_write 64
#define NR_openat 56
#define NR_close 57
#define NR_nanosleep 101
#define NR_getpid 172
#define NR_fork 220
#define NR_execve 221
#define NR_exit 93
#define NR_wait4 260
#define NR_munmap 215
#define NR_mmap 222
#define NR_brk 214
#define NR_uname 160
#define NR_exit_group 94
#define NR_clock_gettime 113
#define NR_reboot 142
#define NR_pipe2 59
__attribute__((naked)) static long sys6(long n, long a, long b, long c, long d, long e, long f)
{
    asm volatile("mv a7, a0\n\t"
                 "mv a0, a1\n\t"
                 "mv a1, a2\n\t"
                 "mv a2, a3\n\t"
                 "mv a3, a4\n\t"
                 "mv a4, a5\n\t"
                 "mv a5, a6\n\t"
                 "ecall\n\t"
                 "ret\n");
}
#else
#error "unsupported arch for kernel boot tests"
#endif

static inline long sys0(long n) { return sys6(n, 0, 0, 0, 0, 0, 0); }
static inline long sys1(long n, long a) { return sys6(n, a, 0, 0, 0, 0, 0); }
static inline long sys2(long n, long a, long b) { return sys6(n, a, b, 0, 0, 0, 0); }
static inline long sys3(long n, long a, long b, long c) { return sys6(n, a, b, c, 0, 0, 0); }
static inline long sys4(long n, long a, long b, long c, long d) { return sys6(n, a, b, c, d, 0, 0); }
static inline long sys5(long n, long a, long b, long c, long d, long e) { return sys6(n, a, b, c, d, e, 0); }

static inline long kwrite(long fd, const void *buf, size_t len)
{
    return sys3(NR_write, fd, (long)buf, (long)len);
}
static inline void kexit_group(long code)
{
    sys1(NR_exit_group, code);
    for (;;)
        ;
}
static inline void kputs(const char *s)
{
    size_t n = 0;
    while (s[n])
        n++;
    kwrite(1, s, (long)n);
}
static inline void kputnum(long v)
{
    char buf[24];
    int i = 0;
    int neg = 0;
    unsigned long u;
    if (v < 0) {
        neg = 1;
        u = (unsigned long)(-(v + 1)) + 1;
    } else {
        u = (unsigned long)v;
    }
    if (u == 0)
        buf[i++] = '0';
    char rev[24];
    int r = 0;
    while (u) {
        rev[r++] = (char)('0' + (u % 10));
        u /= 10;
    }
    if (neg)
        buf[i++] = '-';
    while (r > 0)
        buf[i++] = rev[--r];
    kwrite(1, buf, (size_t)i);
}

#endif
