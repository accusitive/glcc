/* Minimal hosted <signal.h> for environments without a filesystem
 * (the wasm explorer); see embedded.rs. Declarations only; signal
 * numbers follow Linux x86-64/AArch64/RISC-V. */
#ifndef __GLCC_EMBEDDED_SIGNAL_H
#define __GLCC_EMBEDDED_SIGNAL_H

typedef int sig_atomic_t;
typedef void (*sighandler_t)(int);

#define SIG_DFL ((sighandler_t)0)
#define SIG_IGN ((sighandler_t)1)
#define SIG_ERR ((sighandler_t)-1)
#define SIG_BLOCK 0
#define SIG_UNBLOCK 1
#define SIG_SETMASK 2

#define SIGHUP 1
#define SIGINT 2
#define SIGQUIT 3
#define SIGILL 4
#define SIGTRAP 5
#define SIGABRT 6
#define SIGBUS 7
#define SIGFPE 8
#define SIGKILL 9
#define SIGUSR1 10
#define SIGSEGV 11
#define SIGUSR2 12
#define SIGPIPE 13
#define SIGALRM 14
#define SIGTERM 15

sighandler_t signal(int signum, sighandler_t handler);
int raise(int sig);
int kill(int pid, int sig);
int sigaction(int signum, const void *act, void *oldact);
int sigprocmask(int how, const void *set, void *oldset);
unsigned int alarm(unsigned int seconds);
unsigned int sleep(unsigned int seconds);

#endif
