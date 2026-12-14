/* glcc runtime: one source for every target. Each block is the
   assembler for one architecture, selected by the preprocessor so
   the build needs no per-target file juggling. */
#ifndef GLCCRT_C
#define GLCCRT_C

#if defined(__x86_64__) && !defined(_WIN32)

  __asm__(
  "	# glcc runtime for x86-64, hand-written assembly.\n"
  "	#\n"
  "	# Every symbol here is either true hardware work (x87 arithmetic\n"
  "	# and conversions, which follow the live precision and rounding\n"
  "	# controls) or ABI glue with no C equivalent. Values cross as\n"
  "	# addresses (out-pointer convention, like the quad trampolines):\n"
  "	# no Cranelift FP op may touch the F128 carrier, so even moves\n"
  "	# through helpers stay bitwise.\n"
  "	#\n"
  "	# Symbol set: arithmetic (f80_add/sub/mul/div, f80_sqrt, f80_neg),\n"
  "	# ordered comparisons (f80_eq/ne/lt/le/gt/ge, via fucomip so NaN\n"
  "	# follows C: everything false except !=), widenings\n"
  "	# (f80_from_f32/f64, via fld so they are exact), narrowings\n"
  "	# (f80_to_f32/f64, via fstp so they follow the rounding control),\n"
  "	# integer conversions (f80_to_i32/i64/u32/u64 and\n"
  "	# f80_from_i32/u32/i64/u64; to-int pins round-toward-zero around\n"
  "	# fistp like gcc, so the live rounding control cannot leak in),\n"
  "	# foreign-return capture (f80_getret, below), and the variadic\n"
  "	# trampoline pair.\n"
  "	#\n"
  "	# The x87 stack discipline below is exact: every fldt/fld/fild is\n"
  "	# paired with a pop (faddp/fsubrp/fmulp/fdivrp/fucomip pop once,\n"
  "	# fstpt/fstp/fistp pop the rest), so repeated calls cannot\n"
  "	# overflow the register stack.\n"
  "\n"
  "	.text\n"
  "\n"
  "	# void __glccrt_jmp_va(void): tail-jump to the real variadic callee\n"
  "	# whose address the caller stored in the TLS slot, with al = 8\n"
  "	# (the SysV \"8 vector registers available\" upper bound). Naked:\n"
  "	# no frame, no CFI (like the old C attribute((naked)) build with\n"
  "	# -fno-asynchronous-unwind-tables).\n"
  "	.globl	__glccrt_jmp_va\n"
  "	.hidden	__glccrt_jmp_va\n"
  "	.type	__glccrt_jmp_va, @function\n"
  "__glccrt_jmp_va:\n"
  "	movq	__glccrt_va_target@gottpoff(%rip), %r11\n"
  "	movb	$8, %al\n"
  "	jmp	*%fs:(%r11)\n"
  "\n"
  "	# void __glccrt_f80_add/sub/mul/div(long double *out,\n"
  "	#     const long double *a, const long double *b):\n"
  "	# out in %rdi, a in %rsi, b in %rdx. x87 does the arithmetic at\n"
  "	# full extended precision under the live controls, exactly like\n"
  "	# the C `*out = *a OP *b` these replace. Operand order follows\n"
  "	# the loads: first-loaded ends in %st(1), so fsubrp/fdivrp yield\n"
  "	# a-b and a/b (verified against gcc over ordered operands).\n"
  "	.globl	__glccrt_f80_add\n"
  "	.type	__glccrt_f80_add, @function\n"
  "__glccrt_f80_add:\n"
  "	fldt	(%rsi)\n"
  "	fldt	(%rdx)\n"
  "	faddp	%st, %st(1)\n"
  "	fstpt	(%rdi)\n"
  "	ret\n"
  "\n"
  "	.globl	__glccrt_f80_sub\n"
  "	.type	__glccrt_f80_sub, @function\n"
  "__glccrt_f80_sub:\n"
  "	fldt	(%rsi)\n"
  "	fldt	(%rdx)\n"
  "	fsubrp	%st, %st(1)\n"
  "	fstpt	(%rdi)\n"
  "	ret\n"
  "\n"
  "	.globl	__glccrt_f80_mul\n"
  "	.type	__glccrt_f80_mul, @function\n"
  "__glccrt_f80_mul:\n"
  "	fldt	(%rsi)\n"
  "	fldt	(%rdx)\n"
  "	fmulp	%st, %st(1)\n"
  "	fstpt	(%rdi)\n"
  "	ret\n"
  "\n"
  "	.globl	__glccrt_f80_div\n"
  "	.type	__glccrt_f80_div, @function\n"
  "__glccrt_f80_div:\n"
  "	fldt	(%rsi)\n"
  "	fldt	(%rdx)\n"
  "	fdivrp	%st, %st(1)\n"
  "	fstpt	(%rdi)\n"
  "	ret\n"
  "\n"
  "	# void __glccrt_f80_sqrt(long double *out, const long double *in):\n"
  "	# kept as one instruction (like the old C inline asm) so there is\n"
  "	# no libm call: default rounding gives a correctly-rounded result.\n"
  "	.globl	__glccrt_f80_sqrt\n"
  "	.type	__glccrt_f80_sqrt, @function\n"
  "__glccrt_f80_sqrt:\n"
  "	fldt	(%rsi)\n"
  "	fsqrt\n"
  "	fstpt	(%rdi)\n"
  "	ret\n"
  "\n"
  "	# void __glccrt_f80_neg(long double *out, const long double *in):\n"
  "	# fchs flips bit 79 only (an F128 fneg would hit the quad sign at\n"
  "	# bit 127). Exact, including signed zeros and NaNs.\n"
  "	.globl	__glccrt_f80_neg\n"
  "	.type	__glccrt_f80_neg, @function\n"
  "__glccrt_f80_neg:\n"
  "	fldt	(%rsi)\n"
  "	fchs\n"
  "	fstpt	(%rdi)\n"
  "	ret\n"
  "\n"
  "	# void __glccrt_f80_ceil/floor(long double *out, const long double *in):\n"
  "	# frndint under a pinned rounding control (10 round-up, 01 round\n"
  "	# down), like the to-int helpers pin 11 truncate. Exact, including\n"
  "	# signed zeros, infinities, and NaNs (which propagate).\n"
  "	.globl	__glccrt_f80_ceil\n"
  "	.type	__glccrt_f80_ceil, @function\n"
  "__glccrt_f80_ceil:\n"
  "	subq	$16, %rsp\n"
  "	fnstcw	(%rsp)\n"
  "	movzwl	(%rsp), %eax\n"
  "	andl	$~0x0c00, %eax\n"
  "	orl	$0x0800, %eax\n"
  "	movw	%ax, 2(%rsp)\n"
  "	fldcw	2(%rsp)\n"
  "	fldt	(%rsi)\n"
  "	frndint\n"
  "	fstpt	(%rdi)\n"
  "	fldcw	(%rsp)\n"
  "	addq	$16, %rsp\n"
  "	ret\n"
  "\n"
  "	.globl	__glccrt_f80_floor\n"
  "	.type	__glccrt_f80_floor, @function\n"
  "__glccrt_f80_floor:\n"
  "	subq	$16, %rsp\n"
  "	fnstcw	(%rsp)\n"
  "	movzwl	(%rsp), %eax\n"
  "	andl	$~0x0c00, %eax\n"
  "	orl	$0x0400, %eax\n"
  "	movw	%ax, 2(%rsp)\n"
  "	fldcw	2(%rsp)\n"
  "	fldt	(%rsi)\n"
  "	frndint\n"
  "	fstpt	(%rdi)\n"
  "	fldcw	(%rsp)\n"
  "	addq	$16, %rsp\n"
  "	ret\n"
  "\n"
  "	# int __glccrt_f80_eq/ne/lt/le/gt/ge(const long double *a,\n"
  "	#     const long double *b): ordered comparisons via fucomip (a in\n"
  "	# %rdi, b in %rsi; b loads first so %st(0) holds a at compare\n"
  "	# time). FUCOMI sets ZF/PF/CF: ZF on equal, CF on less-than, PF\n"
  "	# on unordered. NaN is unordered (ZF=PF=CF=1), so equality needs\n"
  "	# ZF & !PF, less-than CF & !PF, and != is !ZF | PF; greater-than\n"
  "	# (CF=0 & ZF=0) and greater-equal (CF=0) already exclude unordered\n"
  "	# (which sets ZF/CF), so they need no PF guard.\n"
  "	.globl	__glccrt_f80_eq\n"
  "	.type	__glccrt_f80_eq, @function\n"
  "__glccrt_f80_eq:\n"
  "	fldt	(%rsi)\n"
  "	fldt	(%rdi)\n"
  "	fucomip	%st(1), %st\n"
  "	fstp	%st(0)\n"
  "	sete	%al\n"
  "	setnp	%cl\n"
  "	andb	%cl, %al\n"
  "	movzbl	%al, %eax\n"
  "	ret\n"
  "\n"
  "	.globl	__glccrt_f80_ne\n"
  "	.type	__glccrt_f80_ne, @function\n"
  "__glccrt_f80_ne:\n"
  "	fldt	(%rsi)\n"
  "	fldt	(%rdi)\n"
  "	fucomip	%st(1), %st\n"
  "	fstp	%st(0)\n"
  "	setne	%al\n"
  "	setp	%cl\n"
  "	orb	%cl, %al\n"
  "	movzbl	%al, %eax\n"
  "	ret\n"
  "\n"
  "	.globl	__glccrt_f80_lt\n"
  "	.type	__glccrt_f80_lt, @function\n"
  "__glccrt_f80_lt:\n"
  "	fldt	(%rsi)\n"
  "	fldt	(%rdi)\n"
  "	fucomip	%st(1), %st\n"
  "	fstp	%st(0)\n"
  "	setb	%al\n"
  "	setnp	%cl\n"
  "	andb	%cl, %al\n"
  "	movzbl	%al, %eax\n"
  "	ret\n"
  "\n"
  "	.globl	__glccrt_f80_le\n"
  "	.type	__glccrt_f80_le, @function\n"
  "__glccrt_f80_le:\n"
  "	fldt	(%rsi)\n"
  "	fldt	(%rdi)\n"
  "	fucomip	%st(1), %st\n"
  "	fstp	%st(0)\n"
  "	setbe	%al\n"
  "	setnp	%cl\n"
  "	andb	%cl, %al\n"
  "	movzbl	%al, %eax\n"
  "	ret\n"
  "\n"
  "	.globl	__glccrt_f80_gt\n"
  "	.type	__glccrt_f80_gt, @function\n"
  "__glccrt_f80_gt:\n"
  "	fldt	(%rsi)\n"
  "	fldt	(%rdi)\n"
  "	fucomip	%st(1), %st\n"
  "	fstp	%st(0)\n"
  "	seta	%al\n"
  "	movzbl	%al, %eax\n"
  "	ret\n"
  "\n"
  "	.globl	__glccrt_f80_ge\n"
  "	.type	__glccrt_f80_ge, @function\n"
  "__glccrt_f80_ge:\n"
  "	fldt	(%rsi)\n"
  "	fldt	(%rdi)\n"
  "	fucomip	%st(1), %st\n"
  "	fstp	%st(0)\n"
  "	setae	%al\n"
  "	movzbl	%al, %eax\n"
  "	ret\n"
  "\n"
  "	# float __glccrt_f80_to_f32(const long double *in): fstps rounds\n"
  "	# once under the live rounding control, like the C conversion.\n"
  "	.globl	__glccrt_f80_to_f32\n"
  "	.type	__glccrt_f80_to_f32, @function\n"
  "__glccrt_f80_to_f32:\n"
  "	subq	$16, %rsp\n"
  "	fldt	(%rdi)\n"
  "	fstps	(%rsp)\n"
  "	movss	(%rsp), %xmm0\n"
  "	addq	$16, %rsp\n"
  "	ret\n"
  "\n"
  "	# double __glccrt_f80_to_f64(const long double *in): same, fstpl.\n"
  "	.globl	__glccrt_f80_to_f64\n"
  "	.type	__glccrt_f80_to_f64, @function\n"
  "__glccrt_f80_to_f64:\n"
  "	subq	$16, %rsp\n"
  "	fldt	(%rdi)\n"
  "	fstpl	(%rsp)\n"
  "	movsd	(%rsp), %xmm0\n"
  "	addq	$16, %rsp\n"
  "	ret\n"
  "\n"
  "	# void __glccrt_f80_from_f32(long double *out, float in): in in\n"
  "	# %xmm0. flds widens exactly (subnormals normalized, SNaN\n"
  "	# quieted), matching the backend's integer widening bit-for-bit.\n"
  "	.globl	__glccrt_f80_from_f32\n"
  "	.type	__glccrt_f80_from_f32, @function\n"
  "__glccrt_f80_from_f32:\n"
  "	subq	$16, %rsp\n"
  "	movss	%xmm0, (%rsp)\n"
  "	flds	(%rsp)\n"
  "	fstpt	(%rdi)\n"
  "	addq	$16, %rsp\n"
  "	ret\n"
  "\n"
  "	# void __glccrt_f80_from_f64(long double *out, double in): same,\n"
  "	# fldl (exact, like above).\n"
  "	.globl	__glccrt_f80_from_f64\n"
  "	.type	__glccrt_f80_from_f64, @function\n"
  "__glccrt_f80_from_f64:\n"
  "	subq	$16, %rsp\n"
  "	movsd	%xmm0, (%rsp)\n"
  "	fldl	(%rsp)\n"
  "	fstpt	(%rdi)\n"
  "	addq	$16, %rsp\n"
  "	ret\n"
  "\n"
  "	# int __glccrt_f80_to_i32(const long double *in): C truncation\n"
  "	# (toward zero). fistp follows the live rounding control, so pin\n"
  "	# RC=11 (truncate) around it like gcc and restore after:\n"
  "	# fractions truncate, out-of-range and NaN/Inf yield the\n"
  "	# indefinite 0x80000000.\n"
  "	.globl	__glccrt_f80_to_i32\n"
  "	.type	__glccrt_f80_to_i32, @function\n"
  "__glccrt_f80_to_i32:\n"
  "	subq	$16, %rsp\n"
  "	fnstcw	(%rsp)\n"
  "	movzwl	(%rsp), %eax\n"
  "	orl	$0x0c00, %eax\n"
  "	movw	%ax, 2(%rsp)\n"
  "	fldcw	2(%rsp)\n"
  "	fldt	(%rdi)\n"
  "	fistpl	8(%rsp)\n"
  "	fldcw	(%rsp)\n"
  "	movl	8(%rsp), %eax\n"
  "	addq	$16, %rsp\n"
  "	ret\n"
  "\n"
  "	# long __glccrt_f80_to_i64(const long double *in): same at 64\n"
  "	# bits (fistpq; indefinite 0x8000000000000000).\n"
  "	.globl	__glccrt_f80_to_i64\n"
  "	.type	__glccrt_f80_to_i64, @function\n"
  "__glccrt_f80_to_i64:\n"
  "	subq	$16, %rsp\n"
  "	fnstcw	(%rsp)\n"
  "	movzwl	(%rsp), %eax\n"
  "	orl	$0x0c00, %eax\n"
  "	movw	%ax, 2(%rsp)\n"
  "	fldcw	2(%rsp)\n"
  "	fldt	(%rdi)\n"
  "	fistpq	8(%rsp)\n"
  "	fldcw	(%rsp)\n"
  "	movq	8(%rsp), %rax\n"
  "	addq	$16, %rsp\n"
  "	ret\n"
  "\n"
  "	# unsigned long __glccrt_f80_to_u64(const long double *in):\n"
  "	# gcc's 2^63-threshold sequence. NaN takes the signed path\n"
  "	# (unordered fails jae, like fcomip+jnb-not-taken in gcc's\n"
  "	# output): values below 2^63 convert signed (negatives wrap, like\n"
  "	# the integer path); values in [2^63, 2^64) convert the difference\n"
  "	# and set the top bit; larger overflow (and +Inf) yield zero.\n"
  "	.globl	__glccrt_f80_to_u64\n"
  "	.type	__glccrt_f80_to_u64, @function\n"
  "__glccrt_f80_to_u64:\n"
  "	fldt	.Lf80_two63(%rip)\n"
  "	fldt	(%rdi)\n"
  "	fucomip	%st(1), %st\n"
  "	fstp	%st(0)\n"
  "	jae	.Lf80_u64_ge\n"
  "	subq	$16, %rsp\n"
  "	fnstcw	(%rsp)\n"
  "	movzwl	(%rsp), %eax\n"
  "	orl	$0x0c00, %eax\n"
  "	movw	%ax, 2(%rsp)\n"
  "	fldcw	2(%rsp)\n"
  "	fldt	(%rdi)\n"
  "	fistpq	8(%rsp)\n"
  "	fldcw	(%rsp)\n"
  "	movq	8(%rsp), %rax\n"
  "	addq	$16, %rsp\n"
  "	ret\n"
  ".Lf80_u64_ge:\n"
  "	fldt	.Lf80_two64(%rip)\n"
  "	fldt	(%rdi)\n"
  "	fucomip	%st(1), %st\n"
  "	fstp	%st(0)\n"
  "	jae	.Lf80_u64_zero\n"
  "	subq	$16, %rsp\n"
  "	fnstcw	(%rsp)\n"
  "	movzwl	(%rsp), %eax\n"
  "	orl	$0x0c00, %eax\n"
  "	movw	%ax, 2(%rsp)\n"
  "	fldcw	2(%rsp)\n"
  "	fldt	(%rdi)\n"
  "	fldt	.Lf80_two63(%rip)\n"
  "	fsubrp	%st, %st(1)\n"
  "	fistpq	8(%rsp)\n"
  "	fldcw	(%rsp)\n"
  "	movq	8(%rsp), %rax\n"
  "	addq	$16, %rsp\n"
  "	btsq	$63, %rax\n"
  "	ret\n"
  ".Lf80_u64_zero:\n"
  "	xorl	%eax, %eax\n"
  "	ret\n"
  "\n"
  "	# unsigned __glccrt_f80_to_u32(const long double *in): the low 32\n"
  "	# bits of the 64-bit conversion (gcc-observed): large values,\n"
  "	# negatives, and NaN all funnel through __glccrt_f80_to_u64 first.\n"
  "	.globl	__glccrt_f80_to_u32\n"
  "	.type	__glccrt_f80_to_u32, @function\n"
  "__glccrt_f80_to_u32:\n"
  "	call	__glccrt_f80_to_u64\n"
  "	movl	%eax, %eax\n"
  "	ret\n"
  "\n"
  "	# void __glccrt_f80_from_i32(long double *out, int in): in in\n"
  "	# %esi. fildl is exact (every 32-bit int fits the 64-bit\n"
  "	# mantissa).\n"
  "	.globl	__glccrt_f80_from_i32\n"
  "	.type	__glccrt_f80_from_i32, @function\n"
  "__glccrt_f80_from_i32:\n"
  "	subq	$16, %rsp\n"
  "	movl	%esi, (%rsp)\n"
  "	fildl	(%rsp)\n"
  "	fstpt	(%rdi)\n"
  "	addq	$16, %rsp\n"
  "	ret\n"
  "\n"
  "	# void __glccrt_f80_from_u32(long double *out, unsigned in):\n"
  "	# zero-extend to 64 bits first (a 32-bit fild would\n"
  "	# sign-extend), then exact like above.\n"
  "	.globl	__glccrt_f80_from_u32\n"
  "	.type	__glccrt_f80_from_u32, @function\n"
  "__glccrt_f80_from_u32:\n"
  "	subq	$16, %rsp\n"
  "	movl	%esi, %eax\n"
  "	movq	%rax, (%rsp)\n"
  "	fildq	(%rsp)\n"
  "	fstpt	(%rdi)\n"
  "	addq	$16, %rsp\n"
  "	ret\n"
  "\n"
  "	# void __glccrt_f80_from_i64(long double *out, long in): in in\n"
  "	# %rsi. fildq is exact (every 64-bit int fits the mantissa).\n"
  "	.globl	__glccrt_f80_from_i64\n"
  "	.type	__glccrt_f80_from_i64, @function\n"
  "__glccrt_f80_from_i64:\n"
  "	subq	$16, %rsp\n"
  "	movq	%rsi, (%rsp)\n"
  "	fildq	(%rsp)\n"
  "	fstpt	(%rdi)\n"
  "	addq	$16, %rsp\n"
  "	ret\n"
  "\n"
  "	# void __glccrt_f80_from_u64(long double *out, unsigned long in):\n"
  "	# in in %rsi. Halve (exact, fits signed), double on the stack,\n"
  "	# add the dropped bit (exact): every u64 is exactly representable.\n"
  "	.globl	__glccrt_f80_from_u64\n"
  "	.type	__glccrt_f80_from_u64, @function\n"
  "__glccrt_f80_from_u64:\n"
  "	movq	%rsi, %rax\n"
  "	shrq	$1, %rax\n"
  "	andl	$1, %esi\n"
  "	subq	$16, %rsp\n"
  "	movq	%rax, (%rsp)\n"
  "	fildq	(%rsp)\n"
  "	fld	%st(0)\n"
  "	faddp	%st, %st(1)\n"
  "	movl	%esi, (%rsp)\n"
  "	fildl	(%rsp)\n"
  "	faddp	%st, %st(1)\n"
  "	fstpt	(%rdi)\n"
  "	addq	$16, %rsp\n"
  "	ret\n"
  "\n"
  "	# void __glccrt_f80_getret(long double *out): pop the live st(0)\n"
  "	# left by a foreign long-double-returning callee into memory.\n"
  "	# Foreign code returns extended values in st(0) (SysV), while our\n"
  "	# own functions return an F128 carrier in xmm0; a foreign call\n"
  "	# therefore declares no Clif return and fetches through here. A\n"
  "	# call never touches the x87 stack, so st(0) survives from the\n"
  "	# foreign return to here intact, and fstpt pops exactly the one\n"
  "	# value pushed. (Calling this after an *internal* call, which\n"
  "	# pushes nothing, would pop a stale value: indirect calls assume\n"
  "	# the internal convention, and callbacks returning long double\n"
  "	# stay unsupported.)\n"
  "	.globl	__glccrt_f80_getret\n"
  "	.type	__glccrt_f80_getret, @function\n"
  "__glccrt_f80_getret:\n"
  "	fstpt	(%rdi)\n"
  "	ret\n"
  "\n"
  "	# __builtin_setjmp/__builtin_longjmp. The buffer is opaque to C\n"
  "	# (GCC documents it as 5 words; tests size it that way), too small\n"
  "	# for the full callee-saved state, so word 0 holds a pointer to a\n"
  "	# context in a static pool. A context is: return address, stack\n"
  "	# pointer as after the call, frame pointer, then the callee-saved\n"
  "	# registers, so longjmp resumes exactly like a return from the\n"
  "	# setjmp call with 1 as its result. The pool wraps; only programs\n"
  "	# with hundreds of live builtin-setjmp buffers at once can tell.\n"
  "	.globl	__glccrt_setjmp\n"
  "	.type	__glccrt_setjmp, @function\n"
  "__glccrt_setjmp:\n"
  "	pushq	%rbp\n"
  "	movq	%rsp, %rbp\n"
  "	movq	.Ljmp_next(%rip), %rax\n"
  "	leaq	1(%rax), %rcx\n"
  "	movq	%rcx, .Ljmp_next(%rip)\n"
  "	andq	$63, %rax\n"
  "	shlq	$6, %rax\n"
  "	leaq	.Ljmp_pool(%rip), %rcx\n"
  "	addq	%rax, %rcx\n"
  "	movq	8(%rbp), %rax\n"
  "	movq	%rax, 0(%rcx)\n"
  "	leaq	16(%rbp), %rax\n"
  "	movq	%rax, 8(%rcx)\n"
  "	movq	0(%rbp), %rax\n"
  "	movq	%rax, 16(%rcx)\n"
  "	movq	%rbx, 24(%rcx)\n"
  "	movq	%r12, 32(%rcx)\n"
  "	movq	%r13, 40(%rcx)\n"
  "	movq	%r14, 48(%rcx)\n"
  "	movq	%r15, 56(%rcx)\n"
  "	movq	%rcx, 0(%rdi)\n"
  "	xorl	%eax, %eax\n"
  "	popq	%rbp\n"
  "	ret\n"
  "\n"
  "	.globl	__glccrt_longjmp\n"
  "	.type	__glccrt_longjmp, @function\n"
  "__glccrt_longjmp:\n"
  "	movq	0(%rdi), %rcx\n"
  "	movq	0(%rcx), %rdx\n"
  "	movq	24(%rcx), %rbx\n"
  "	movq	32(%rcx), %r12\n"
  "	movq	40(%rcx), %r13\n"
  "	movq	48(%rcx), %r14\n"
  "	movq	56(%rcx), %r15\n"
  "	movq	16(%rcx), %rbp\n"
  "	movq	8(%rcx), %rsp\n"
  "	movl	$1, %eax\n"
  "	jmp	*%rdx\n"
  "\n"
  "	# 80-bit thresholds for the unsigned conversion above: 2^63 is\n"
  "	# (mantissa 0x8000000000000000, exp 0x403e), 2^64 the same with\n"
  "	# exp 0x403f. Each entry is padded to 16 bytes.\n"
  "	.section	.rodata\n"
  "	.align	16\n"
  ".Lf80_two63:\n"
  "	.quad	0x8000000000000000\n"
  "	.word	0x403e\n"
  "	.zero	6\n"
  ".Lf80_two64:\n"
  "	.quad	0x8000000000000000\n"
  "	.word	0x403f\n"
  "	.zero	6\n"
  "\n"
  "	# TLS slot for the variadic-call target address (initial-exec\n"
  "	# model, like the old C __thread build with\n"
  "	# -ftls-model=initial-exec).\n"
  "	.section	.tbss,\"awT\",@nobits\n"
  "	.globl	__glccrt_va_target\n"
  "	.hidden	__glccrt_va_target\n"
  "	.type	__glccrt_va_target, @object\n"
  "	.align	8\n"
  "__glccrt_va_target:\n"
  "	.zero	8\n"
  "\n"
  "	# Builtin-setjmp context pool (64 contexts of 8 words, wrapping)\n"
  "	# and its bump counter; see __glccrt_setjmp above.\n"
  "	.section	.bss\n"
  "	.align	64\n"
  ".Ljmp_pool:\n"
  "	.zero	4096\n"
  ".Ljmp_next:\n"
  "	.zero	8"
  );

  /* Wide conversions the vendored soft-float entries cannot be called
     for directly from the native backend: __glcc_extendxftf2 and
     __glcc_fixxfti take the long double by value on the stack (SysV),
     and __glcc_trunctfxf2/__glcc_floattixf return it in st(0), which
     the machine-code backend has no register for. These wrappers keep
     the out-pointer convention of the x87 helpers above; the compiler
     emits exactly the calls to the vendored entries (resolved inside
     the combined glccrt.o), so every conversion is the single,
     correctly-rounded compiler-rt operation. */
  extern __float128 __glcc_extendxftf2(long double);
  extern long double __glcc_trunctfxf2(__float128);
  extern long double __glcc_floattixf(__int128);
  extern long double __glcc_floatuntixf(unsigned __int128);
  extern __int128 __glcc_fixxfti(long double);
  extern unsigned __int128 __glcc_fixunsxfti(long double);

  void __glccrt_f80_to_f128(void *out, const void *in) {
    *(__float128 *)out = __glcc_extendxftf2(*(const long double *)in);
  }
  void __glccrt_f128_to_f80(void *out, const void *in) {
    *(long double *)out = __glcc_trunctfxf2(*(const __float128 *)in);
  }
  void __glccrt_f80_from_i128(void *out, __int128 v) {
    *(long double *)out = __glcc_floattixf(v);
  }
  void __glccrt_f80_from_u128(void *out, unsigned __int128 v) {
    *(long double *)out = __glcc_floatuntixf(v);
  }
  void __glccrt_f80_to_i128(void *out, const void *in) {
    *(__int128 *)out = __glcc_fixxfti(*(const long double *)in);
  }
  void __glccrt_f80_to_u128(void *out, const void *in) {
    *(unsigned __int128 *)out = __glcc_fixunsxfti(*(const long double *)in);
  }

#elif defined(__x86_64__)

  /* Win64: only the builtin-setjmp state capture has no C equivalent.
     The x87 helpers above are SysV devices (Win64 `long double` is a
     double), quad arithmetic calls the vendored soft-float directly,
     and the variadic trampoline is a SysV `%al` device, so this block
     is just setjmp/longjmp plus their context pool.

     The bodies are naked so the asm is the whole function: reading
     `(%rsp)` for the return address and resuming through `jmp *%rdx`
     only works without a compiler prologue. */

  /* Builtin-setjmp context pool: 64 contexts of 16 words plus the XMM
     halves (256 bytes each, 16-aligned), and its bump counter. */
  unsigned char __glccrt_jmp_pool[16384] __attribute__((aligned(16)));
  unsigned long __glccrt_jmp_next;

  /* int __glccrt_setjmp(void *buf): the buffer is opaque to C (GCC
     documents it as 5 words; tests size it that way), too small for the
     full callee-saved state, so word 0 holds a pointer to a context in
     the static pool. A context is the calling function's continuation:
     return address, stack pointer as after the call, frame pointer, then
     the callee-saved registers of the Win64 ABI (rbx, rdi, rsi, r12-r15,
     mxcsr, xmm6-xmm15), so longjmp resumes exactly like a return from
     the setjmp call with 1 as its result (the ELF block ignores `val`
     the same way). The pool wraps; only programs with hundreds of live
     builtin-setjmp buffers at once can tell. */
  __attribute__((naked)) int __glccrt_setjmp(void *buf) {
    __asm__(
      "movq %rcx, %rdi\n\t"
      "movq __glccrt_jmp_next(%rip), %rax\n\t"
      "leaq 1(%rax), %rcx\n\t"
      "movq %rcx, __glccrt_jmp_next(%rip)\n\t"
      "andq $63, %rax\n\t"
      "shlq $8, %rax\n\t"
      "leaq __glccrt_jmp_pool(%rip), %rcx\n\t"
      "addq %rax, %rcx\n\t"
      "movq (%rsp), %rax\n\t"
      "movq %rax, 0(%rcx)\n\t"
      "leaq 8(%rsp), %rax\n\t"
      "movq %rax, 8(%rcx)\n\t"
      "movq %rbp, 16(%rcx)\n\t"
      "movq %rbx, 24(%rcx)\n\t"
      "movq %rdi, 32(%rcx)\n\t"
      "movq %rsi, 40(%rcx)\n\t"
      "movq %r12, 48(%rcx)\n\t"
      "movq %r13, 56(%rcx)\n\t"
      "movq %r14, 64(%rcx)\n\t"
      "movq %r15, 72(%rcx)\n\t"
      "stmxcsr 80(%rcx)\n\t"
      "movups %xmm6, 96(%rcx)\n\t"
      "movups %xmm7, 112(%rcx)\n\t"
      "movups %xmm8, 128(%rcx)\n\t"
      "movups %xmm9, 144(%rcx)\n\t"
      "movups %xmm10, 160(%rcx)\n\t"
      "movups %xmm11, 176(%rcx)\n\t"
      "movups %xmm12, 192(%rcx)\n\t"
      "movups %xmm13, 208(%rcx)\n\t"
      "movups %xmm14, 224(%rcx)\n\t"
      "movups %xmm15, 240(%rcx)\n\t"
      "movq %rcx, (%rdi)\n\t"
      "xorl %eax, %eax\n\t"
      "ret");
  }

  __attribute__((naked)) void __glccrt_longjmp(void *buf, int val) {
    __asm__(
      "movq (%rcx), %rcx\n\t"
      "movq 0(%rcx), %rdx\n\t"
      "movq 24(%rcx), %rbx\n\t"
      "movq 32(%rcx), %rdi\n\t"
      "movq 40(%rcx), %rsi\n\t"
      "movq 48(%rcx), %r12\n\t"
      "movq 56(%rcx), %r13\n\t"
      "movq 64(%rcx), %r14\n\t"
      "movq 72(%rcx), %r15\n\t"
      "movq 16(%rcx), %rbp\n\t"
      "ldmxcsr 80(%rcx)\n\t"
      "movups 96(%rcx), %xmm6\n\t"
      "movups 112(%rcx), %xmm7\n\t"
      "movups 128(%rcx), %xmm8\n\t"
      "movups 144(%rcx), %xmm9\n\t"
      "movups 160(%rcx), %xmm10\n\t"
      "movups 176(%rcx), %xmm11\n\t"
      "movups 192(%rcx), %xmm12\n\t"
      "movups 208(%rcx), %xmm13\n\t"
      "movups 224(%rcx), %xmm14\n\t"
      "movups 240(%rcx), %xmm15\n\t"
      "movq 8(%rcx), %rsp\n\t"
      "movl $1, %eax\n\t"
      "jmp *%rdx");
  }


#elif defined(__aarch64__)

  __asm__(
  "	// glcc quad trampolines for AArch64: adapt our memory-crossing\n"
  "	// convention (out*, a*, b* pointers, like the x87 helpers) to the\n"
  "	// toolchain's register convention (`long double` in Q regs) for\n"
  "	// compiler-rt's correctly-rounded `__*tf3`. Cranelift cannot name\n"
  "	// F128 values in signatures, so these adapters are the only way\n"
  "	// to reach quad arithmetic.\n"
  "	//\n"
  "	// Link one of these objects as the runtime (GLCC_RT) for quad\n"
  "	// builds; assemble with e.g.\n"
  "	//   clang --target=aarch64-linux-gnu -c rt/glccrt.c\n"
  "	// `__addtf3` and friends resolve from compiler-rt (zig cc) or\n"
  "	// libgcc (system cross gcc) at link time; `sqrtl` resolves from\n"
  "	// libc (musl) at link time.\n"
  "	.text\n"
  "\n"
  "	// void __glcc_quad_add/sub/mul/div(long double *out,\n"
  "	//     const long double *a, const long double *b):\n"
  "	// out in x0, a in x1, b in x2 (our convention). x0 is\n"
  "	// caller-saved and may not survive the call, so it parks on the\n"
  "	// stack first (16-byte push keeps SP alignment).\n"
  "	.globl	__glcc_quad_add\n"
  "	.type	__glcc_quad_add, @function\n"
  "__glcc_quad_add:\n"
  "	stp	x0, x30, [sp, #-16]!\n"
  "	ldr	q0, [x1]\n"
  "	ldr	q1, [x2]\n"
  "	bl	__addtf3\n"
  "	ldp	x1, x30, [sp], #16\n"
  "	str	q0, [x1]\n"
  "	ret\n"
  "\n"
  "	.globl	__glcc_quad_sub\n"
  "	.type	__glcc_quad_sub, @function\n"
  "__glcc_quad_sub:\n"
  "	stp	x0, x30, [sp, #-16]!\n"
  "	ldr	q0, [x1]\n"
  "	ldr	q1, [x2]\n"
  "	bl	__subtf3\n"
  "	ldp	x1, x30, [sp], #16\n"
  "	str	q0, [x1]\n"
  "	ret\n"
  "\n"
  "	.globl	__glcc_quad_mul\n"
  "	.type	__glcc_quad_mul, @function\n"
  "__glcc_quad_mul:\n"
  "	stp	x0, x30, [sp, #-16]!\n"
  "	ldr	q0, [x1]\n"
  "	ldr	q1, [x2]\n"
  "	bl	__multf3\n"
  "	ldp	x1, x30, [sp], #16\n"
  "	str	q0, [x1]\n"
  "	ret\n"
  "\n"
  "	.globl	__glcc_quad_div\n"
  "	.type	__glcc_quad_div, @function\n"
  "__glcc_quad_div:\n"
  "	stp	x0, x30, [sp, #-16]!\n"
  "	ldr	q0, [x1]\n"
  "	ldr	q1, [x2]\n"
  "	bl	__divtf3\n"
  "	ldp	x1, x30, [sp], #16\n"
  "	str	q0, [x1]\n"
  "	ret\n"
  "\n"
  "	// void __glcc_quad_sqrt(long double *out, const long double *a):\n"
  "	// same shape with one input, reaching the toolchain's `sqrtl`\n"
  "	// (correctly rounded) so complex `cabs` matches musl bit-for-bit.\n"
  "	.globl	__glcc_quad_sqrt\n"
  "	.type	__glcc_quad_sqrt, @function\n"
  "__glcc_quad_sqrt:\n"
  "	stp	x0, x30, [sp, #-16]!\n"
  "	ldr	q0, [x1]\n"
  "	bl	sqrtl\n"
  "	ldp	x1, x30, [sp], #16\n"
  "	str	q0, [x1]\n"
  "	ret"
  );


#elif defined(__riscv) && __riscv_xlen == 64

  __asm__(
  "	# glcc quad trampolines for RISC-V 64: adapt our memory-crossing\n"
  "	# convention (out*, a*, b* pointers) to the toolchain's register\n"
  "	# convention (`__float128` in a0-a3 as lo/hi pairs) for\n"
  "	# compiler-rt's correctly-rounded `__*tf3`.\n"
  "	#\n"
  "	# Assemble with e.g.\n"
  "	#   clang --target=riscv64-linux-gnu -c rt/glccrt.c\n"
  "	# and link as the runtime (GLCC_RT); `__*tf3` resolve from\n"
  "	# compiler-rt or libgcc at link time, `sqrtl` from libc (musl).\n"
  "	.text\n"
  "\n"
  "	# void __glcc_quad_add/sub/mul/div(long double *out,\n"
  "	#     const long double *a, const long double *b):\n"
  "	# out in a0, a in a1, b in a2 (our convention). a0 parks on the\n"
  "	# stack first (ra saved too for the call).\n"
  "	.globl	__glcc_quad_add\n"
  "	.type	__glcc_quad_add, @function\n"
  "__glcc_quad_add:\n"
  "	addi	sp, sp, -16\n"
  "	sd	ra, 8(sp)\n"
  "	sd	a0, 0(sp)\n"
  "	ld	a0, 0(a1)\n"
  "	ld	a1, 8(a1)\n"
  "	ld	a3, 8(a2)\n"
  "	ld	a2, 0(a2)\n"
  "	call	__addtf3\n"
  "	ld	a2, 0(sp)\n"
  "	sd	a0, 0(a2)\n"
  "	sd	a1, 8(a2)\n"
  "	ld	ra, 8(sp)\n"
  "	addi	sp, sp, 16\n"
  "	ret\n"
  "\n"
  "	.globl	__glcc_quad_sub\n"
  "	.type	__glcc_quad_sub, @function\n"
  "__glcc_quad_sub:\n"
  "	addi	sp, sp, -16\n"
  "	sd	ra, 8(sp)\n"
  "	sd	a0, 0(sp)\n"
  "	ld	a0, 0(a1)\n"
  "	ld	a1, 8(a1)\n"
  "	ld	a3, 8(a2)\n"
  "	ld	a2, 0(a2)\n"
  "	call	__subtf3\n"
  "	ld	a2, 0(sp)\n"
  "	sd	a0, 0(a2)\n"
  "	sd	a1, 8(a2)\n"
  "	ld	ra, 8(sp)\n"
  "	addi	sp, sp, 16\n"
  "	ret\n"
  "\n"
  "	.globl	__glcc_quad_mul\n"
  "	.type	__glcc_quad_mul, @function\n"
  "__glcc_quad_mul:\n"
  "	addi	sp, sp, -16\n"
  "	sd	ra, 8(sp)\n"
  "	sd	a0, 0(sp)\n"
  "	ld	a0, 0(a1)\n"
  "	ld	a1, 8(a1)\n"
  "	ld	a3, 8(a2)\n"
  "	ld	a2, 0(a2)\n"
  "	call	__multf3\n"
  "	ld	a2, 0(sp)\n"
  "	sd	a0, 0(a2)\n"
  "	sd	a1, 8(a2)\n"
  "	ld	ra, 8(sp)\n"
  "	addi	sp, sp, 16\n"
  "	ret\n"
  "\n"
  "	.globl	__glcc_quad_div\n"
  "	.type	__glcc_quad_div, @function\n"
  "__glcc_quad_div:\n"
  "	addi	sp, sp, -16\n"
  "	sd	ra, 8(sp)\n"
  "	sd	a0, 0(sp)\n"
  "	ld	a0, 0(a1)\n"
  "	ld	a1, 8(a1)\n"
  "	ld	a3, 8(a2)\n"
  "	ld	a2, 0(a2)\n"
  "	call	__divtf3\n"
  "	ld	a2, 0(sp)\n"
  "	sd	a0, 0(a2)\n"
  "	sd	a1, 8(a2)\n"
  "	ld	ra, 8(sp)\n"
  "	addi	sp, sp, 16\n"
  "	ret\n"
  "\n"
  "	# void __glcc_quad_sqrt(long double *out, const long double *a):\n"
  "	# same shape with one input, reaching the toolchain's `sqrtl`\n"
  "	# (correctly rounded) so complex `cabs` matches musl bit-for-bit.\n"
  "	.globl	__glcc_quad_sqrt\n"
  "	.type	__glcc_quad_sqrt, @function\n"
  "__glcc_quad_sqrt:\n"
  "	addi	sp, sp, -16\n"
  "	sd	ra, 8(sp)\n"
  "	sd	a0, 0(sp)\n"
  "	ld	a0, 0(a1)\n"
  "	ld	a1, 8(a1)\n"
  "	call	sqrtl\n"
  "	ld	a2, 0(sp)\n"
  "	sd	a0, 0(a2)\n"
  "	sd	a1, 8(a2)\n"
  "	ld	ra, 8(sp)\n"
  "	addi	sp, sp, 16\n"
  "	ret"
  );


#else
#error "unsupported platform"
#endif

/* The SysV x86-64 block ends in `.bss`, and GCC keeps that section for
   the C code that follows, silently emitting these helpers as
   non-executable data. Put it back before the shared definitions. The
   other blocks (and the Win64 C setjmp) already leave `.text`. */
#if defined(__x86_64__) && !defined(_WIN32)
__asm__(".text");
#endif

/* __int128 <-> __float128 conversions, behind the out-pointer
   convention of the x87 helpers: the 128-bit integer crosses in a
   register pair, the quad crosses as its 16-byte bit image through
   a pointer. Implemented on unsigned __int128 bit operations only
   (no __float128 type: clang exposes neither spelling on every
   target), with compiler-rt's saturation rules for out-of-range
   float-to-int results. Windows runtimes are compiled by glcc
   itself and keep the soft-float subset instead, so these stay
   ELF-only. Conversions are exact: one round-to-nearest-even from
   the integer, truncation toward zero with saturation back. */
#if !defined(_WIN32)
static void __glcc_u128_to_f128(unsigned __int128 v, int neg, unsigned long long *lo,
                                unsigned long long *hi) {
  if (v == 0) {
    *lo = 0;
    *hi = neg ? (1ULL << 63) : 0ULL;
    return;
  }
  unsigned long long h = (unsigned long long)(v >> 64);
  int p = h ? 64 + (63 - __builtin_clzll(h))
            : (63 - __builtin_clzll((unsigned long long)v));
  int exp = p + 16383;
  unsigned __int128 mant;
  if (p <= 112) {
    mant = v << (112 - p);
  } else {
    int sh = p - 112;
    mant = v >> sh;
    unsigned __int128 round_bit = (v >> (sh - 1)) & 1;
    unsigned __int128 sticky = 0;
    if (sh > 1)
      sticky = (v & (((unsigned __int128)1 << (sh - 1)) - 1)) != 0;
    if (round_bit && (sticky || (mant & 1))) {
      mant += 1;
      if (mant >> 113) {
        mant >>= 1;
        exp += 1;
      }
    }
  }
  *lo = (unsigned long long)mant;
  *hi = ((unsigned long long)exp << 48) | (unsigned long long)(mant >> 64) |
        (neg ? (1ULL << 63) : 0ULL);
}

static unsigned __int128 __glcc_f128_to_u128_mag(unsigned long long lo,
                                                 unsigned long long hi, int *neg) {
  *neg = (hi >> 63) != 0;
  int e = (int)((hi >> 48) & 0x7fff) - 16383;
  if (e < 0)
    return 0;
  if (e >= 128)
    return ~(unsigned __int128)0;
  unsigned __int128 sig =
      (((unsigned __int128)(hi & 0xffffffffffffULL)) << 64) | lo;
  sig |= (unsigned __int128)1 << 112;
  if (e < 112)
    return sig >> (112 - e);
  return sig << (e - 112);
}

static void __glcc_store_f128(void *out, unsigned long long lo, unsigned long long hi) {
  *(unsigned __int128 *)out = ((unsigned __int128)hi << 64) | lo;
}

void __glccrt_f128_from_i128(void *out, __int128 v) {
  unsigned long long lo, hi;
  unsigned __int128 mag = v < 0 ? -(unsigned __int128)v : (unsigned __int128)v;
  __glcc_u128_to_f128(mag, v < 0, &lo, &hi);
  __glcc_store_f128(out, lo, hi);
}
void __glccrt_f128_from_u128(void *out, unsigned __int128 v) {
  unsigned long long lo, hi;
  __glcc_u128_to_f128(v, 0, &lo, &hi);
  __glcc_store_f128(out, lo, hi);
}
void __glccrt_f128_to_i128(void *out, const void *in) {
  unsigned __int128 bits = *(const unsigned __int128 *)in;
  unsigned long long lo = (unsigned long long)bits;
  unsigned long long hi = (unsigned long long)(bits >> 64);
  int neg;
  unsigned __int128 mag = __glcc_f128_to_u128_mag(lo, hi, &neg);
  __int128 r;
  if (neg)
    r = mag >= ((unsigned __int128)1 << 127) ? (__int128)(((unsigned __int128)1 << 127))
                                             : -(__int128)mag;
  else
    r = mag > (((unsigned __int128)1 << 127) - 1) ? (__int128)(((unsigned __int128)1 << 127) - 1)
                                                  : (__int128)mag;
  *(__int128 *)out = r;
}
void __glccrt_f128_to_u128(void *out, const void *in) {
  unsigned __int128 bits = *(const unsigned __int128 *)in;
  unsigned long long lo = (unsigned long long)bits;
  unsigned long long hi = (unsigned long long)(bits >> 64);
  int neg;
  unsigned __int128 mag = __glcc_f128_to_u128_mag(lo, hi, &neg);
  *(unsigned __int128 *)out = neg ? 0 : mag;
}
#endif

/* `_Float16` helpers. The MIR legalization pass rewrites every half
   operation and conversion into a call to one of these, exchanging raw
   IEEE binary16 bits as 16-bit integers, so the same definitions work
   for every target and backend. Arithmetic matches clang: widen both
   operands to `float`, compute in binary32, then round once to binary16.
   The bit-level code avoids `_Float16` itself so glcc can compile this
   file for the mingw runtime while `_Float16` support is still booting. */
typedef unsigned short __glcc_hf_u16;
typedef unsigned int __glcc_hf_u32;
typedef int __glcc_hf_i32;
typedef unsigned long long __glcc_hf_u64;
typedef long long __glcc_hf_i64;

static __glcc_hf_u32 __glcc_hf_f32_bits(float f) {
    union { float f; __glcc_hf_u32 u; } v;
    v.f = f;
    return v.u;
}

static float __glcc_hf_bits_f32(__glcc_hf_u32 u) {
    union { float f; __glcc_hf_u32 u; } v;
    v.u = u;
    return v.f;
}

static __glcc_hf_u64 __glcc_hf_f64_bits(double d) {
    union { double d; __glcc_hf_u64 u; } v;
    v.d = d;
    return v.u;
}

static float __glcc_hf_to_f32_bits(__glcc_hf_u16 h) {
    __glcc_hf_u32 sign = ((__glcc_hf_u32)h & 0x8000u) << 16;
    __glcc_hf_u32 exp = (h >> 10) & 0x1fu;
    __glcc_hf_u32 frac = h & 0x3ffu;
    __glcc_hf_u32 bits;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign;
        } else {
            int e = -1;
            do {
                e++;
                frac <<= 1;
            } while ((frac & 0x400u) == 0);
            frac &= 0x3ffu;
            bits = sign | (((__glcc_hf_u32)(127 - 15 - e)) << 23) | (frac << 13);
        }
    } else if (exp == 0x1fu) {
        bits = sign | 0x7f800000u | (frac << 13);
        if (frac != 0) bits |= 0x00400000u;
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (frac << 13);
    }
    return __glcc_hf_bits_f32(bits);
}

static __glcc_hf_u16 __glcc_hf_from_f32_bits(__glcc_hf_u32 u) {
    __glcc_hf_u16 sign = (__glcc_hf_u16)((u >> 16) & 0x8000u);
    __glcc_hf_u32 exp = (u >> 23) & 0xffu;
    __glcc_hf_u32 mant = u & 0x7fffffu;
    int e;
    if (exp == 0xffu) {
        if (mant == 0) return (__glcc_hf_u16)(sign | 0x7c00u);
        return (__glcc_hf_u16)(sign | 0x7e00u | (mant >> 13));
    }
    if (exp == 0) return sign;
    e = (int)exp - 127 + 15;
    if (e >= 0x1f) return (__glcc_hf_u16)(sign | 0x7c00u);
    if (e <= 0) {
        __glcc_hf_u32 m, rem, halfway;
        int shift = 14 - e;
        if (shift >= 32) return sign;
        m = mant | 0x800000u;
        rem = m & ((1u << shift) - 1);
        m >>= shift;
        halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (m & 1u))) m++;
        return (__glcc_hf_u16)(sign | (__glcc_hf_u16)m);
    }
    {
        __glcc_hf_u32 m = mant;
        __glcc_hf_u32 rem = m & 0x1fffu;
        m >>= 13;
        if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
            m++;
            if (m == 0x400u) {
                m = 0;
                e++;
                if (e >= 0x1f) return (__glcc_hf_u16)(sign | 0x7c00u);
            }
        }
        return (__glcc_hf_u16)(sign | ((__glcc_hf_u16)e << 10) | (__glcc_hf_u16)m);
    }
}

static __glcc_hf_u16 __glcc_hf_from_f64_bits(__glcc_hf_u64 u) {
    __glcc_hf_u16 sign = (__glcc_hf_u16)((u >> 48) & 0x8000u);
    __glcc_hf_u32 exp = (__glcc_hf_u32)((u >> 52) & 0x7ffu);
    __glcc_hf_u64 mant = u & 0x000fffffffffffffull;
    int e;
    if (exp == 0x7ffu) {
        if (mant == 0) return (__glcc_hf_u16)(sign | 0x7c00u);
        return (__glcc_hf_u16)(sign | 0x7e00u | (__glcc_hf_u16)(mant >> 42));
    }
    if (exp == 0) return sign;
    e = (int)exp - 1023 + 15;
    if (e >= 0x1f) return (__glcc_hf_u16)(sign | 0x7c00u);
    if (e <= 0) {
        __glcc_hf_u64 m, rem, halfway;
        int shift = 43 - e;
        if (shift >= 64) return sign;
        m = mant | 0x0010000000000000ull;
        rem = m & ((1ull << shift) - 1);
        m >>= shift;
        halfway = 1ull << (shift - 1);
        if (rem > halfway || (rem == halfway && (m & 1ull))) m++;
        return (__glcc_hf_u16)(sign | (__glcc_hf_u16)m);
    }
    {
        __glcc_hf_u64 m = mant;
        __glcc_hf_u64 rem = m & 0x000003ffffffffffull;
        m >>= 42;
        if (rem > 0x0000020000000000ull || (rem == 0x0000020000000000ull && (m & 1ull))) {
            m++;
            if (m == 0x400ull) {
                m = 0;
                e++;
                if (e >= 0x1f) return (__glcc_hf_u16)(sign | 0x7c00u);
            }
        }
        return (__glcc_hf_u16)(sign | ((__glcc_hf_u16)e << 10) | (__glcc_hf_u16)m);
    }
}

static __glcc_hf_u16 __glcc_hf_from_u64_mag(__glcc_hf_u64 mag, __glcc_hf_u16 sign) {
    __glcc_hf_u64 tmp, kept, rem, halfway;
    int msb = -1;
    int e, shift;
    if (mag == 0) return sign;
    for (tmp = mag; tmp != 0; tmp >>= 1) msb++;
    if (msb <= 10) {
        __glcc_hf_u32 m = (__glcc_hf_u32)(mag << (10 - msb));
        e = msb + 15;
        return (__glcc_hf_u16)(sign | ((__glcc_hf_u16)e << 10) | (__glcc_hf_u16)(m & 0x3ffu));
    }
    shift = msb - 10;
    kept = mag >> shift;
    rem = mag & ((1ull << shift) - 1);
    halfway = 1ull << (shift - 1);
    if (rem > halfway || (rem == halfway && (kept & 1ull))) kept++;
    if (kept == 0x800ull) {
        kept >>= 1;
        msb++;
    }
    e = msb + 15;
    if (e >= 0x1f) return (__glcc_hf_u16)(sign | 0x7c00u);
    return (__glcc_hf_u16)(sign | ((__glcc_hf_u16)e << 10) | (__glcc_hf_u16)(kept & 0x3ffu));
}

float __glcc_hf_to_f32(__glcc_hf_u16 h) {
    return __glcc_hf_to_f32_bits(h);
}

__glcc_hf_u16 __glcc_hf_from_f32(float f) {
    return __glcc_hf_from_f32_bits(__glcc_hf_f32_bits(f));
}

__glcc_hf_u16 __glcc_hf_from_f64(double d) {
    return __glcc_hf_from_f64_bits(__glcc_hf_f64_bits(d));
}

__glcc_hf_u16 __glcc_hf_from_i32(__glcc_hf_i32 x) {
    __glcc_hf_u64 mag = x < 0 ? (__glcc_hf_u64)(-(__glcc_hf_i64)x) : (__glcc_hf_u64)x;
    return __glcc_hf_from_u64_mag(mag, (__glcc_hf_u16)(x < 0 ? 0x8000u : 0));
}

__glcc_hf_u16 __glcc_hf_from_u32(__glcc_hf_u32 x) {
    return __glcc_hf_from_u64_mag((__glcc_hf_u64)x, 0);
}

__glcc_hf_u16 __glcc_hf_from_i64(__glcc_hf_i64 x) {
    __glcc_hf_u64 mag = x < 0 ? (__glcc_hf_u64)(-(x + 1)) + 1ull : (__glcc_hf_u64)x;
    return __glcc_hf_from_u64_mag(mag, (__glcc_hf_u16)(x < 0 ? 0x8000u : 0));
}

__glcc_hf_u16 __glcc_hf_from_u64(__glcc_hf_u64 x) {
    return __glcc_hf_from_u64_mag(x, 0);
}

__glcc_hf_i32 __glcc_hf_to_i32(__glcc_hf_u16 h) {
    return (__glcc_hf_i32)__glcc_hf_to_f32_bits(h);
}

__glcc_hf_u32 __glcc_hf_to_u32(__glcc_hf_u16 h) {
    return (__glcc_hf_u32)__glcc_hf_to_f32_bits(h);
}

__glcc_hf_u16 __glcc_hf_add(__glcc_hf_u16 a, __glcc_hf_u16 b) {
    return __glcc_hf_from_f32_bits(__glcc_hf_f32_bits(__glcc_hf_to_f32_bits(a) + __glcc_hf_to_f32_bits(b)));
}

__glcc_hf_u16 __glcc_hf_sub(__glcc_hf_u16 a, __glcc_hf_u16 b) {
    return __glcc_hf_from_f32_bits(__glcc_hf_f32_bits(__glcc_hf_to_f32_bits(a) - __glcc_hf_to_f32_bits(b)));
}

__glcc_hf_u16 __glcc_hf_mul(__glcc_hf_u16 a, __glcc_hf_u16 b) {
    return __glcc_hf_from_f32_bits(__glcc_hf_f32_bits(__glcc_hf_to_f32_bits(a) * __glcc_hf_to_f32_bits(b)));
}

__glcc_hf_u16 __glcc_hf_div(__glcc_hf_u16 a, __glcc_hf_u16 b) {
    return __glcc_hf_from_f32_bits(__glcc_hf_f32_bits(__glcc_hf_to_f32_bits(a) / __glcc_hf_to_f32_bits(b)));
}

/* C99 complex helpers used by the EDG-lowered C++ front end. The lowered
   form of `_Complex T` is a two-element aggregate, so these take and
   return that aggregate directly; layout and calling convention then
   match the MIR `struct<...>{[2 x T]}` exactly. The definitions are weak
   so EDG's own c99_complex.c wins wherever that object is also linked. */
#if defined(__GNUC__) && !defined(_WIN32)
#define GLCCRT_C99_WEAK __attribute__((weak))
#else
#define GLCCRT_C99_WEAK
#endif

typedef struct { float v[2]; } glcc_cfloat;
typedef struct { double v[2]; } glcc_cdouble;

#define GLCC_C_NEGATE(name, C) \
    GLCCRT_C99_WEAK C name(C z) { z.v[0] = -z.v[0]; z.v[1] = -z.v[1]; return z; }

#define GLCC_C_CONJ(name, C) \
    GLCCRT_C99_WEAK C name(C z) { z.v[1] = -z.v[1]; return z; }

#define GLCC_C_ADD(name, C) \
    GLCCRT_C99_WEAK C name(C a, C b) { C r; \
        r.v[0] = a.v[0] + b.v[0]; r.v[1] = a.v[1] + b.v[1]; return r; }

#define GLCC_C_SUBTRACT(name, C) \
    GLCCRT_C99_WEAK C name(C a, C b) { C r; \
        r.v[0] = a.v[0] - b.v[0]; r.v[1] = a.v[1] - b.v[1]; return r; }

#define GLCC_C_MULTIPLY(name, C) \
    GLCCRT_C99_WEAK C name(C a, C b) { C r; \
        r.v[0] = a.v[0] * b.v[0] - a.v[1] * b.v[1]; \
        r.v[1] = a.v[0] * b.v[1] + a.v[1] * b.v[0]; return r; }

#define GLCC_C_DIVIDE(name, C, T) \
    GLCCRT_C99_WEAK C name(C a, C b) { C r; \
        T d = b.v[0] * b.v[0] + b.v[1] * b.v[1]; \
        r.v[0] = (a.v[0] * b.v[0] + a.v[1] * b.v[1]) / d; \
        r.v[1] = (a.v[1] * b.v[0] - a.v[0] * b.v[1]) / d; return r; }

#define GLCC_C_EQ(name, C) \
    GLCCRT_C99_WEAK int name(C a, C b) \
    { return a.v[0] == b.v[0] && a.v[1] == b.v[1]; }

#define GLCC_C_NE(name, C) \
    GLCCRT_C99_WEAK int name(C a, C b) \
    { return a.v[0] != b.v[0] || a.v[1] != b.v[1]; }

#define GLCC_C_RTOC(name, C, T) \
    GLCCRT_C99_WEAK C name(T x) { C r; r.v[0] = x; r.v[1] = (T)0; return r; }

#define GLCC_C_ITOC(name, C, T) \
    GLCCRT_C99_WEAK C name(T x) { C r; r.v[0] = (T)0; r.v[1] = x; return r; }

#define GLCC_C_CTOR(name, T, C) \
    GLCCRT_C99_WEAK T name(C z) { return z.v[0]; }

#define GLCC_C_CTOI(name, T, C) \
    GLCCRT_C99_WEAK T name(C z) { return z.v[1]; }

#define GLCC_C_CAST(name, R, A, T) \
    GLCCRT_C99_WEAK R name(A z) { R r; \
        r.v[0] = (T)z.v[0]; r.v[1] = (T)z.v[1]; return r; }

GLCC_C_NEGATE  (__c99_complex_float_negate, glcc_cfloat)
GLCC_C_CONJ    (__c99_complex_float_conj, glcc_cfloat)
GLCC_C_ADD     (__c99_complex_float_add, glcc_cfloat)
GLCC_C_SUBTRACT(__c99_complex_float_subtract, glcc_cfloat)
GLCC_C_MULTIPLY(__c99_complex_float_multiply, glcc_cfloat)
GLCC_C_DIVIDE  (__c99_complex_float_divide, glcc_cfloat, float)
GLCC_C_EQ      (__c99_complex_float_eq, glcc_cfloat)
GLCC_C_NE      (__c99_complex_float_ne, glcc_cfloat)
GLCC_C_ITOC    (__c99_ifloat_to_cfloat, glcc_cfloat, float)
GLCC_C_RTOC    (__c99_float_to_cfloat, glcc_cfloat, float)
GLCC_C_CTOI    (__c99_cfloat_to_ifloat, float, glcc_cfloat)
GLCC_C_CTOR    (__c99_cfloat_to_float, float, glcc_cfloat)
GLCC_C_CAST    (__c99_cfloat_to_cdouble, glcc_cdouble, glcc_cfloat, double)

GLCC_C_NEGATE  (__c99_complex_double_negate, glcc_cdouble)
GLCC_C_CONJ    (__c99_complex_double_conj, glcc_cdouble)
GLCC_C_ADD     (__c99_complex_double_add, glcc_cdouble)
GLCC_C_SUBTRACT(__c99_complex_double_subtract, glcc_cdouble)
GLCC_C_MULTIPLY(__c99_complex_double_multiply, glcc_cdouble)
GLCC_C_DIVIDE  (__c99_complex_double_divide, glcc_cdouble, double)
GLCC_C_EQ      (__c99_complex_double_eq, glcc_cdouble)
GLCC_C_NE      (__c99_complex_double_ne, glcc_cdouble)
GLCC_C_ITOC    (__c99_idouble_to_cdouble, glcc_cdouble, double)
GLCC_C_RTOC    (__c99_double_to_cdouble, glcc_cdouble, double)
GLCC_C_CTOI    (__c99_cdouble_to_idouble, double, glcc_cdouble)
GLCC_C_CTOR    (__c99_cdouble_to_double, double, glcc_cdouble)
GLCC_C_CAST    (__c99_cdouble_to_cfloat, glcc_cfloat, glcc_cdouble, float)

/* Complex long double has no helper here: the MIR ABI passes its 32-byte
   aggregate by reference, while C passes a two-member HFA in FP
   registers, so a C definition would not match the emitted call. */

#endif /* GLCCRT_C */
