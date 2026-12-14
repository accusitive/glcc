#ifndef SKD_EXCEPT_H
#define SKD_EXCEPT_H

#include "skd_common.h"

SKD_EXTERN_C_BEGIN

// Runtime-free implementation of something like setjmp and longjmp. This is used for every error
// that ends a library entry to keep the compiler and library code paths simple and efficient. The
// built-in implementation leans on compiler intrinsics in clang and GCC on most platforms, while
// naked inline assembly is used for AArch64, and SEH under MSVC which is always present. Platforms
// Shokado provides no implementation for, such as WebAssembly, need one given in SKDSystem, and
// skd_context_init will fail to initialize if an implementation isn't present. In most cases setjmp
// and longjmp or C++ exceptions are enough:
//
//     #include <setjmp.h>
//
//     static SKDBool host_execute(SKDExcept* env, void (*fn)(void* udata), void* udata) {
//         jmp_buf jump;
//         env->words[0] = &jump;
//         if (setjmp(jump)) {
//             return false;
//         }
//         fn(udata);
//         return true;
//     }
//
//     static void host_raise(SKDExcept* env) {
//         longjmp(*(jmp_buf*)env->words[0], 1);
//     }
//
//     static const SKDExceptHandling HANDLING = { host_execute, host_raise };
//
// C++ exceptions thrown through Shokado require it to be compiled with unwind tables, as with
// -fexceptions:
//
//     struct Raised { SKDExcept* env; };
//
//     static SKDBool host_execute(SKDExcept* env, void (*fn)(void* udata), void* udata) {
//         try {
//             fn(udata);
//         } catch (const Raised& raised) {
//             if (raised.env != env) {
//                 throw;
//             }
//             return false;
//         }
//         return true;
//     }
//
//     static void host_raise(SKDExcept* env) {
//         throw Raised { env };
//     }
//
//     static const SKDExceptHandling HANDLING = { host_execute, host_raise };
//
// Catch points are set up by skd_context_execute and nest. When an error is raised, control is
// returned to the innermost catch point and the scratch acquired since it was set up is released
// before the error is raised again to the enclosing catch point. With no catch point set up, the
// status is recorded and skd_raise returns false. In an SKDExceptHandling, execute returns true
// when fn returned normally and false when fn was unwound by a call to raise. Calls to raise do not
// return.

typedef struct SKDExcept         SKDExcept;
typedef struct SKDExceptHandling SKDExceptHandling;

struct SKDExcept {
	void* words[SKD_EXCEPT_WORDS];
};

struct SKDExceptHandling {
	SKDBool (*execute)(SKDExcept* env, void (*fn)(void* udata), void* udata);
	void    (*raise)(SKDExcept* env);
};

SKD_API SKDBool skd_except_execute(SKDContext* ctx, SKDExcept* env, void (*fn)(void* udata),
                                   void* udata);
SKD_API void skd_except_raise(SKDContext* ctx, SKDExcept* env);

SKD_API const SKDExceptHandling* skd_except_builtin(void);

SKD_EXTERN_C_END

#endif
