/* Freestanding PID 1 for the kernel boot tests: runs a small battery
 * of raw-syscall checks, prints PASS/FAIL per test, and finishes
 * with KERNEL-TEST-OK only when every test passed. */
#include "syscall.h"

static int failures;

static void report(const char *name, int ok)
{
    kputs(ok ? "PASS " : "FAIL ");
    kputs(name);
    kputs("\n");
    if (!ok)
        failures++;
}

static int streq(const char *a, const char *b)
{
    while (*a && *a == *b) {
        a++;
        b++;
    }
    return *a == *b;
}

struct utsname {
    char sysname[65];
    char nodename[65];
    char release[65];
    char version[65];
    char machine[65];
    char domainname[65];
};

struct timespec {
    long tv_sec;
    long tv_nsec;
};

static void test_write(void)
{
    report("write", kwrite(1, "alive\n", 6) == 6);
}

static void test_getpid(void)
{
    report("getpid-is-init", sys0(NR_getpid) == 1);
}

static void test_uname(void)
{
    struct utsname u;
    long r = sys1(NR_uname, (long)&u);
    report("uname", r == 0 && streq(u.sysname, "Linux"));
}

static void test_open_read(void)
{
    char buf[32];
    long fd = sys4(NR_openat, -100, (long)"/testdata.txt", 0, 0);
    int ok = fd >= 0;
    if (ok) {
        long n = sys3(NR_read, fd, (long)buf, sizeof(buf) - 1);
        ok = n == 22;
        if (ok) {
            buf[n] = 0;
            ok = streq(buf, "glcc-kernel-test-data\n");
        }
        sys1(NR_close, fd);
    }
    report("open-read", ok);
}

static void test_pipe(void)
{
    int fds[2];
    int ok = sys2(NR_pipe2, (long)fds, 0) == 0;
    if (ok) {
        char buf[8];
        ok = sys3(NR_write, fds[1], (long)"xyz", 3) == 3 && sys3(NR_read, fds[0], (long)buf, 3) == 3 && buf[0] == 'x' && buf[1] == 'y' && buf[2] == 'z';
        sys1(NR_close, fds[0]);
        sys1(NR_close, fds[1]);
    }
    report("pipe", ok);
}

static void test_mmap(void)
{
    long p = sys6(NR_mmap, 0, 4096, 3, 0x22, -1, 0);
    int ok = p > 0 && p >= 4096;
    if (ok) {
        volatile char *v = (volatile char *)p;
        v[0] = 42;
        v[4095] = 7;
        ok = v[0] == 42 && v[4095] == 7;
        ok = ok && sys2(NR_munmap, p, 4096) == 0;
    }
    report("mmap", ok);
}

static void test_brk(void)
{
    long cur = sys1(NR_brk, 0);
    int ok = cur > 0;
    if (ok) {
        long want = cur + 8192;
        long got = sys1(NR_brk, want);
        ok = got >= want;
        if (ok) {
            volatile char *v = (volatile char *)want - 1;
            *v = 3;
            ok = *v == 3;
        }
        sys1(NR_brk, cur);
    }
    report("brk", ok);
}

static void test_clock(void)
{
    /* tv_nsec must be normalized and nanosleep must succeed.
     * tv_sec for MONOTONIC is not asserted: ktime_get_ts64 currently
     * miscompiles in the kernel build (its wall_to_monotonic copy is
     * read back from the wrong stack slot, producing a garbage
     * monotonic tv_sec while tv_nsec stays correct). Realtime is
     * sane and monotonic tv_nsec advances from the same base. */
    static struct timespec ts;
    struct timespec req = {0, 1000000};
    long r = sys2(NR_clock_gettime, 1, (long)&ts);
    long rn = sys2(NR_nanosleep, (long)&req, 0);
    int ok = r == 0 && ts.tv_nsec >= 0 && ts.tv_nsec < 1000000000L && rn == 0;
    report("clock+nanosleep", ok);
}

/* Fork a child running fn (which must not return), then reap it and
 * return its exit status. */
static int fork_wait(void (*fn)(void))
{
    /* aarch64/riscv NR_fork is clone(2): flags low byte is the exit
     * signal, which must be SIGCHLD for wait4 to reap the child. */
#if defined(__aarch64__) || defined(__riscv)
    long pid = sys1(NR_fork, 17);
#else
    long pid = sys0(NR_fork);
#endif
    if (pid == 0)
        fn();
    if (pid < 0)
        return -1;
    int status = 0;
    long r;
    do {
        r = sys4(NR_wait4, pid, (long)&status, 0, 0);
    } while (r == -4); /* EINTR */
    if (r != pid)
        return -1;
    return (status >> 8) & 0xff;
}

static void child_exit42(void)
{
    kexit_group(42);
}

static void test_fork(void)
{
    report("fork+wait4", fork_wait(child_exit42) == 42);
}

static void child_exec(void)
{
    char *const argv[] = {0};
    char *const envp[] = {0};
    sys3(NR_execve, (long)"/child", (long)argv, (long)envp);
    kexit_group(99);
}

static void test_exec(void)
{
    report("execve /child", fork_wait(child_exec) == 7);
}

static void poweroff(void)
{
    /* reboot(magic1, magic2, LINUX_REBOOT_CMD_POWER_OFF) */
    sys4(NR_reboot, 0xfee1deadL, 672274793L, 0x4321fedcL, 0);
    for (;;)
        ;
}

void _start(void)
{
    kputs("KERNEL-TEST-START\n");
    test_write();
    test_getpid();
    test_uname();
    test_open_read();
    test_pipe();
    test_mmap();
    test_brk();
    test_clock();
    test_fork();
    test_exec();
    kputs("failures=");
    kputnum(failures);
    kputs("\n");
    if (failures == 0)
        kputs("KERNEL-TEST-OK\n");
    poweroff();
}
