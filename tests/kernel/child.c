/* Exec target for the kernel boot tests: announce and exit 7. */
#include "syscall.h"

void _start(void)
{
    kputs("CHILD-OK\n");
    kexit_group(7);
}
