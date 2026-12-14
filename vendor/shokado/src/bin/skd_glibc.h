#ifndef SKD_GLIBC_H
#define SKD_GLIBC_H

// Symbol versions of glibc pinned to those of glibc 2.17, the release of CentOS 7, for every
// translation unit of the tools, as in https://github.com/wheybags/glibc_version_header. Since
// fstat is only exported from glibc 2.33, it is called as the older __fxstat with the version of
// struct stat on x86_64.
#if defined(__GNUC__) && defined(__linux__) && defined(__x86_64__)
__asm__(".symver __errno_location,__errno_location@GLIBC_2.2.5");
__asm__(".symver clock_gettime,clock_gettime@GLIBC_2.17");
__asm__(".symver exit,exit@GLIBC_2.2.5");
__asm__(".symver fclose,fclose@GLIBC_2.2.5");
__asm__(".symver ferror,ferror@GLIBC_2.2.5");
__asm__(".symver fflush,fflush@GLIBC_2.2.5");
__asm__(".symver fileno,fileno@GLIBC_2.2.5");
__asm__(".symver fopen,fopen@GLIBC_2.2.5");
__asm__(".symver fread,fread@GLIBC_2.2.5");
__asm__(".symver free,free@GLIBC_2.2.5");
__asm__(".symver fseek,fseek@GLIBC_2.2.5");
__asm__(".symver fwrite,fwrite@GLIBC_2.2.5");
__asm__(".symver malloc,malloc@GLIBC_2.2.5");
__asm__(".symver memcpy,memcpy@GLIBC_2.2.5");
__asm__(".symver memmove,memmove@GLIBC_2.2.5");
__asm__(".symver memset,memset@GLIBC_2.2.5");
__asm__(".symver readlink,readlink@GLIBC_2.2.5");
__asm__(".symver realloc,realloc@GLIBC_2.2.5");
__asm__(".symver realpath,realpath@GLIBC_2.3");
__asm__(".symver strlen,strlen@GLIBC_2.2.5");
__asm__(".symver __fxstat,__fxstat@GLIBC_2.2.5");

#if defined(__cplusplus)
extern "C" {
#endif
struct stat;
extern int __fxstat(int version, int fd, struct stat* buf);
#if defined(__cplusplus)
}
#endif
#define SKD_GLIBC_FSTAT(fd, buf) __fxstat(1, fd, buf)
#endif

#endif
