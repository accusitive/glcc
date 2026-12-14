#include "skd_except.h"
#include "skd_context.h"

#if defined(SKD_ABI_MSVC) || defined(SKD_COMPILER_GCC) \
 || (defined(SKD_COMPILER_CLANG) && (defined(SKD_ARCH_X86_64) || defined(SKD_ARCH_X86) \
                                  || defined(SKD_ARCH_AARCH64) || defined(SKD_ARCH_ARM) \
                                  || defined(SKD_ARCH_POWERPC)))
#define SKD_EXCEPT_BUILTIN 1
#endif

#if defined(SKD_ABI_MSVC)

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#define SKD_EXCEPT_CODE 0xE0425430u

static int skd_except_filter(const EXCEPTION_POINTERS* info, const SKDExcept* env) {
	const EXCEPTION_RECORD* const record = info->ExceptionRecord;
	return record->ExceptionCode == SKD_EXCEPT_CODE && record->NumberParameters == 1
	    && record->ExceptionInformation[0] == (ULONG_PTR)env
		? EXCEPTION_EXECUTE_HANDLER
		: EXCEPTION_CONTINUE_SEARCH;
}

static SKDBool skd_except_builtin_execute(SKDExcept* env, void (*fn)(void* udata), void* udata) {
	__try {
		fn(udata);
	} __except (skd_except_filter(GetExceptionInformation(), env)) {
		return false;
	}
	return true;
}

static void skd_except_builtin_raise(SKDExcept* env) {
	const ULONG_PTR argument = (ULONG_PTR)env;
	RaiseException(SKD_EXCEPT_CODE, EXCEPTION_NONCONTINUABLE, 1, &argument);
	__assume(0);
}

#elif defined(SKD_COMPILER_CLANG) && defined(SKD_ARCH_AARCH64)

#define SKD_EXCEPT_BTI_C "hint #34\n"

__attribute__((naked)) static SKDBool skd_except_builtin_execute(SKDExcept* env,
                                                                 void (*fn)(void* udata),
                                                                 void* udata)
{
	__asm__(
		SKD_EXCEPT_BTI_C
		"stp x29, x30, [sp, #-16]!\n"
		"mov x29, sp\n"
		"stp x19, x20, [x0, #0]\n"
		"stp x21, x22, [x0, #16]\n"
		"stp x23, x24, [x0, #32]\n"
		"stp x25, x26, [x0, #48]\n"
		"stp x27, x28, [x0, #64]\n"
		"mov x9, sp\n"
		"stp x29, x9, [x0, #80]\n"
		"adr x9, 1f\n"
		"str x9, [x0, #96]\n"
		"stp d8, d9, [x0, #104]\n"
		"stp d10, d11, [x0, #120]\n"
		"stp d12, d13, [x0, #136]\n"
		"stp d14, d15, [x0, #152]\n"
		"mov x9, x1\n"
		"mov x0, x2\n"
		"blr x9\n"
		"mov w0, #1\n"
		"ldp x29, x30, [sp], #16\n"
		"ret\n"
		"1:\n"
		"mov w0, #0\n"
		"ldp x29, x30, [sp], #16\n"
		"ret\n");
}

__attribute__((naked)) static void skd_except_builtin_raise(SKDExcept* env) {
	__asm__(
		SKD_EXCEPT_BTI_C
		"ldp x19, x20, [x0, #0]\n"
		"ldp x21, x22, [x0, #16]\n"
		"ldp x23, x24, [x0, #32]\n"
		"ldp x25, x26, [x0, #48]\n"
		"ldp x27, x28, [x0, #64]\n"
		"ldp x29, x9, [x0, #80]\n"
		"mov sp, x9\n"
		"ldp d8, d9, [x0, #104]\n"
		"ldp d10, d11, [x0, #120]\n"
		"ldp d12, d13, [x0, #136]\n"
		"ldp d14, d15, [x0, #152]\n"
		"ldr x9, [x0, #96]\n"
		"ret x9\n");
}

#elif defined(SKD_EXCEPT_BUILTIN)

__attribute__((noinline)) static SKDBool skd_except_builtin_execute(SKDExcept* env,
                                                                    void (*fn)(void* udata),
                                                                    void* udata)
{
	if (__builtin_setjmp(env->words)) {
		return false;
	}
	fn(udata);
	return true;
}

__attribute__((noinline)) static void skd_except_builtin_raise(SKDExcept* env) {
	__builtin_longjmp(env->words, 1);
}

#endif

#if defined(SKD_EXCEPT_BUILTIN)

static const SKDExceptHandling SKD_EXCEPT_HANDLING = {
	skd_except_builtin_execute, skd_except_builtin_raise
};

const SKDExceptHandling* skd_except_builtin(void) {
	return &SKD_EXCEPT_HANDLING;
}

#else

const SKDExceptHandling* skd_except_builtin(void) {
	return SKD_NULLPTR;
}

#endif

SKDBool skd_except_execute(SKDContext* ctx, SKDExcept* env, void (*fn)(void* udata), void* udata) {
	return ctx->except->execute(env, fn, udata);
}

void skd_except_raise(SKDContext* ctx, SKDExcept* env) {
	ctx->except->raise(env);
}
