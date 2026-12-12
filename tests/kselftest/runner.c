/* Freestanding PID 1 for tools/kselftest.bash.
 *
 * Upstream kselftest runs tests through run_kselftest.sh, which needs
 * a shell (and coreutils) in the rootfs. This initramfs has neither,
 * so this runner is the glcc-boot equivalent of runner.sh's run_one:
 * it mounts proc/sysfs/devtmpfs/tmpfs, then for each line of
 * /kselftest-list.txt ("<target>/<binary>", binaries in /kselftest/)
 * it forks, execve()s the test with an empty environment, waits with
 * a per-test timeout, and prints a machine-readable result line:
 *
 *   KSFT-RUN <name>
 *   ... the test's own TAP output on the console ...
 *   KSFT-RESULT <name> ok|skip|fail|timeout rc=<n>
 *   KSFT-DONE pass=N skip=N fail=N total=N
 *   KSFT-ALL-OK            (only when fail == 0)
 *
 * Exit-code convention is upstream's: 0 = pass, 4 (KSFT_SKIP) =
 * skipped (feature absent from this kernel config), anything else =
 * failure. Skips do not fail the run, matching runner.sh.
 */
#include "../kernel/syscall.h"

#if defined(__x86_64__)
#define NR_mount 165
#define NR_mkdirat 258
#define NR_chdir 10
#define NR_kill 62
#elif defined(__aarch64__)
#define NR_mount 40
#define NR_mkdirat 34 /* aarch64 has no legacy mkdir */
#define NR_chdir 49
#define NR_kill 129
#endif

#define KSFT_SKIP_RC 4
/* Upstream's default per-test cap is 60s; pidfd_test exceeds it
 * under QEMU/TCG on the arm64 CI runner (it forks/execs sleep and
 * polls with real-time waits), so allow 180s. */
#define TEST_TIMEOUT_SEC 180
#define MAX_TESTS 128
#define MAX_NAME 128

struct timespec2 {
    long tv_sec;
    long tv_nsec;
};

static void mount_note(const char *what, long rc)
{
    if (rc != 0) {
        kputs("KSFT-NOTE mount ");
        kputs(what);
        kputs(" failed rc=");
        kputnum(rc);
        kputs("\n");
    }
}

static void setup_mounts(void)
{
    /* Directories are emitted into the initramfs by mkinitramfs.py,
     * but mkdir anyway in case of a hand-packed archive. */
    sys3(NR_mkdirat, -100 /* AT_FDCWD */, (long)"/proc", 0755);
    sys3(NR_mkdirat, -100, (long)"/sys", 0755);
    sys3(NR_mkdirat, -100, (long)"/tmp", 0777);
    sys3(NR_mkdirat, -100, (long)"/dev/shm", 0777);
    mount_note("proc", sys6(NR_mount, (long)"proc", (long)"/proc", (long)"proc", 0, 0, 0));
    mount_note("sysfs", sys6(NR_mount, (long)"sysfs", (long)"/sys", (long)"sysfs", 0, 0, 0));
    mount_note("devtmpfs",
               sys6(NR_mount, (long)"devtmpfs", (long)"/dev", (long)"devtmpfs", 0, 0, 0));
    mount_note("tmpfs(/tmp)",
               sys6(NR_mount, (long)"tmpfs", (long)"/tmp", (long)"tmpfs", 0, 0, 0));
    /* devtmpfs now covers /dev, hiding the ramfs shm dir created
     * above; recreate it on the devtmpfs before mounting. */
    sys3(NR_mkdirat, -100, (long)"/dev/shm", 0777);
    mount_note("tmpfs(/dev/shm)",
               sys6(NR_mount, (long)"tmpfs", (long)"/dev/shm", (long)"tmpfs", 0, 0, 0));
    /* Tests create scratch files relative to the cwd (kcmp_test's
     * kcmp-test-file, ...); /tmp is tmpfs when the mount worked and
     * the writable rootfs otherwise. */
    sys1(NR_chdir, (long)"/tmp");
}

/* The timeout is counted in poll iterations rather than read from
 * CLOCK_MONOTONIC: ktime_get_ts64's monotonic tv_sec is garbage in
 * the current kernel build (see tests/kernel/init.c), which would
 * expire every deadline instantly. Each iteration sleeps 50ms, so
 * TEST_TIMEOUT_SEC below counts in 50ms iterations. */

/* Fork+exec one binary and wait for it. Returns the exit code, or
 * -1 on timeout (child killed and reaped), -2 on fork/wait error. */
static long run_one(const char *path)
{
#if defined(__aarch64__)
    long pid = sys1(NR_fork, 17); /* clone(SIGCHLD) */
#else
    long pid = sys0(NR_fork);
#endif
    if (pid == 0) {
        char *const argv[2] = {(char *)path, 0};
        char *const envp[1] = {0};
        sys3(NR_execve, (long)path, (long)argv, (long)envp);
        kputs("KSFT-NOTE execve failed\n");
        kexit_group(127);
    }
    if (pid < 0)
        return -2;
    long polls_left = TEST_TIMEOUT_SEC * 20;
    for (;;) {
        int status = 0;
        long r = sys4(NR_wait4, pid, (long)&status, 1 /* WNOHANG */, 0);
        if (r == pid) {
            /* Reap any strays the test left behind. */
            int st2;
            while (sys4(NR_wait4, -1, (long)&st2, 1, 0) > 0)
                ;
            if ((status & 0x7f) == 0)
                return (status >> 8) & 0xff;
            return 128 + (status & 0x7f); /* killed by signal */
        }
        if (r < 0 && r != -4) /* EINTR is the only retryable error */
            return -2;
        if (--polls_left < 0) {
            sys2(NR_kill, pid, 9);
            int st3;
            sys4(NR_wait4, pid, (long)&st3, 0, 0);
            return -1;
        }
        struct timespec2 req = {0, 50000000};
        sys2(NR_nanosleep, (long)&req, 0);
    }
}

static char list_buf[16384];
static char names[MAX_TESTS][MAX_NAME];

static int load_list(void)
{
    long fd = sys4(NR_openat, -100 /* AT_FDCWD */, (long)"/kselftest-list.txt", 0, 0);
    if (fd < 0)
        return 0;
    long n = sys3(NR_read, fd, (long)list_buf, sizeof(list_buf) - 1);
    sys1(NR_close, fd);
    if (n <= 0)
        return 0;
    list_buf[n] = 0;
    int count = 0;
    long i = 0;
    while (list_buf[i] && count < MAX_TESTS) {
        while (list_buf[i] == '\n' || list_buf[i] == '\r')
            i++;
        if (!list_buf[i])
            break;
        long j = 0;
        while (list_buf[i] && list_buf[i] != '\n' && j < MAX_NAME - 1)
            names[count][j++] = list_buf[i++];
        names[count][j] = 0;
        if (j > 0)
            count++;
    }
    return count;
}

static void poweroff(void)
{
    sys4(NR_reboot, 0xfee1deadL, 672274793L, 0x4321fedcL, 0);
    for (;;)
        ;
}

void _start(void)
{
    kputs("KSFT-RUNNER-START\n");
    setup_mounts();
    int total = load_list();
    if (total == 0) {
        kputs("KSFT-RESULT (none) fail rc=2\n");
        poweroff();
    }
    long pass = 0, skip = 0, fail = 0;
    for (int t = 0; t < total; t++) {
        char path[16 + MAX_NAME];
        const char *prefix = "/kselftest/";
        long j = 0;
        while (prefix[j]) {
            path[j] = prefix[j];
            j++;
        }
        long k = 0;
        while (names[t][k] && j < (long)sizeof(path) - 1)
            path[j++] = names[t][k++];
        path[j] = 0;

        kputs("KSFT-RUN ");
        kputs(names[t]);
        kputs("\n");
        long rc = run_one(path);
        kputs("KSFT-RESULT ");
        kputs(names[t]);
        if (rc == -1) {
            kputs(" timeout rc=");
            fail++;
        } else if (rc == KSFT_SKIP_RC) {
            kputs(" skip rc=");
            skip++;
        } else if (rc == 0) {
            kputs(" ok rc=");
            pass++;
        } else {
            kputs(" fail rc=");
            fail++;
        }
        kputnum(rc < 0 ? 128 : rc);
        kputs("\n");
    }
    kputs("KSFT-DONE pass=");
    kputnum(pass);
    kputs(" skip=");
    kputnum(skip);
    kputs(" fail=");
    kputnum(fail);
    kputs(" total=");
    kputnum(total);
    kputs("\n");
    if (fail == 0)
        kputs("KSFT-ALL-OK\n");
    poweroff();
}
