/* Minimal hosted <assert.h> for environments without a filesystem
 * (the wasm explorer); see embedded.rs. No include guard, like
 * glibc's: re-including after (un)defining NDEBUG must re-decide. */
#ifndef __GLCC_EMBEDDED_ASSERT_FAIL_DECL
#define __GLCC_EMBEDDED_ASSERT_FAIL_DECL
void __assert_fail(const char *assertion, const char *file, unsigned int line, const char *function);
#endif

#undef assert
#ifdef NDEBUG
#define assert(expr) ((void)0)
#else
#define assert(expr) ((void)((expr) ? 0 : (__assert_fail(#expr, __FILE__, __LINE__, __func__), 0)))
#endif
