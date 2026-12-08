/* Minimal hosted <errno.h> for environments without a filesystem
 * (the wasm explorer); see embedded.rs. Matches the glibc shape:
 * `errno` is `(*__errno_location())`. */
#ifndef __GLCC_EMBEDDED_ERRNO_H
#define __GLCC_EMBEDDED_ERRNO_H

#define EDOM 33
#define EILSEQ 84
#define ERANGE 34

int *__errno_location(void);
#define errno (*__errno_location())

#endif
