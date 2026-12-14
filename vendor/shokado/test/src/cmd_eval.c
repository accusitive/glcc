#include "cmd.h"

#include <skd_math.h>
#include <skd_ir_eval.h>

#define EVAL_NAN 1e300
#define EVAL_INF 1e301
#define EVAL_NSZ SKD_IR_FAST_NOSIGNEDZERO

typedef struct EvalCase EvalCase;

enum EvalWant {
	EVAL_OK,
	EVAL_NONPORTABLE,
	EVAL_UNSUPPORTED,
	EVAL_UNDEFINED
};
typedef enum EvalWant EvalWant;

struct EvalCase {
	SKDIROpcode    opcode;
	const SKDType* type;
	const SKDType* source;
	SKDUint32      fast;
	SKDLength      count;
	SKDFloat64     x[4];
	EvalWant       want;
	SKDFloat64     value;
};

static const EvalCase EVAL_CASES[] = {
	{ SKD_IR_FMIN, &SKD_TYPE_F32, &SKD_TYPE_F32, 0, 2, { 1.0, EVAL_NAN, 0 }, EVAL_OK, 1.0 },
	{ SKD_IR_FMIN, &SKD_TYPE_F32, &SKD_TYPE_F32, 0, 2, { EVAL_NAN, EVAL_NAN, 0 }, EVAL_NONPORTABLE,
	  EVAL_NAN },
	{ SKD_IR_FMIN, &SKD_TYPE_F32, &SKD_TYPE_F32, 0, 2, { 0.0, -0.0, 0 }, EVAL_NONPORTABLE, -0.0 },
	{ SKD_IR_FMAX, &SKD_TYPE_F32, &SKD_TYPE_F32, 0, 2, { -0.0, 0.0, 0 }, EVAL_NONPORTABLE, 0.0 },
	{ SKD_IR_FMIN, &SKD_TYPE_F32, &SKD_TYPE_F32, EVAL_NSZ, 2, { 0.0, -0.0, 0 }, EVAL_OK,
	  0.0 },
	{ SKD_IR_FSQRT, &SKD_TYPE_F32, &SKD_TYPE_F32, 0, 1, { 2.25, 0, 0 }, EVAL_OK, 1.5 },
	{ SKD_IR_FSQRT, &SKD_TYPE_F32, &SKD_TYPE_F32, 0, 1, { -1.0, 0, 0 }, EVAL_NONPORTABLE,
	  EVAL_NAN },
	{ SKD_IR_FSQRT, &SKD_TYPE_F32, &SKD_TYPE_F32, SKD_IR_FAST_NONANS, 1, { -1.0, 0, 0 },
	  EVAL_OK, 0.0 },
	{ SKD_IR_FSIGN, &SKD_TYPE_F32, &SKD_TYPE_F32, 0, 1, { -0.0, 0, 0 }, EVAL_NONPORTABLE, -0.0 },
	{ SKD_IR_FSIGN, &SKD_TYPE_F32, &SKD_TYPE_F32, EVAL_NSZ, 1, { -0.0, 0, 0 }, EVAL_OK,
	  0.0 },
	{ SKD_IR_FSIGN, &SKD_TYPE_F32, &SKD_TYPE_F32, 0, 1, { -2.0, 0, 0 }, EVAL_OK, -1.0 },
	{ SKD_IR_FFRACT, &SKD_TYPE_F32, &SKD_TYPE_F32, 0, 1, { 2.75, 0, 0 }, EVAL_OK, 0.75 },
	{ SKD_IR_FFRACT, &SKD_TYPE_F32, &SKD_TYPE_F32, 0, 1, { -1e-30, 0, 0 }, EVAL_NONPORTABLE, 1.0 },
	{ SKD_IR_FFLOOR, &SKD_TYPE_F32, &SKD_TYPE_F32, 0, 1, { EVAL_NAN, 0, 0 }, EVAL_NONPORTABLE,
	  EVAL_NAN },
	{ SKD_IR_FROUND, &SKD_TYPE_F32, &SKD_TYPE_F32, 0, 1, { 2.5, 0, 0 }, EVAL_OK, 2.0 },
	{ SKD_IR_FROUND, &SKD_TYPE_F32, &SKD_TYPE_F32, 0, 1, { -3.5, 0, 0 }, EVAL_OK, -4.0 },
	{ SKD_IR_DPDX, &SKD_TYPE_F32, &SKD_TYPE_F32, 0, 1, { 2.0, 0, 0 }, EVAL_OK, 0.0 },
	{ SKD_IR_DPDX, &SKD_TYPE_F32, &SKD_TYPE_F32, 0, 1, { EVAL_INF, 0, 0 }, EVAL_NONPORTABLE,
	  EVAL_NAN },
	{ SKD_IR_DPDX, &SKD_TYPE_F32, &SKD_TYPE_F32, SKD_IR_FAST_NOINFS, 1, { EVAL_INF, 0, 0 },
	  EVAL_OK, 0.0 },
	{ SKD_IR_FCLAMP, &SKD_TYPE_F32, &SKD_TYPE_F32, 0, 3, { 5.0, 0.0, 1.0 }, EVAL_OK, 1.0 },
	{ SKD_IR_FCLAMP, &SKD_TYPE_F32, &SKD_TYPE_F32, 0, 3, { 5.0, 2.0, 1.0 }, EVAL_UNDEFINED,
	  1.0 },
	{ SKD_IR_FCLAMP, &SKD_TYPE_F32, &SKD_TYPE_F32, 0, 3, { 5.0, EVAL_NAN, 1.0 }, EVAL_NONPORTABLE,
	  1.0 },
	{ SKD_IR_FREM, &SKD_TYPE_F32, &SKD_TYPE_F32, 0, 2, { 5.5, 2.0, 0 }, EVAL_OK, 1.5 },
	{ SKD_IR_FREM, &SKD_TYPE_F32, &SKD_TYPE_F32, 0, 2, { -5.5, 2.0, 0 }, EVAL_OK, -1.5 },
	{ SKD_IR_FREM, &SKD_TYPE_F32, &SKD_TYPE_F32, 0, 2, { 3.4e38, 0.7, 0 }, EVAL_OK,
	  0.167144775390625 },
	{ SKD_IR_FREM, &SKD_TYPE_F32, &SKD_TYPE_F32, 0, 2, { 5.0, 0.0, 0 }, EVAL_NONPORTABLE, EVAL_NAN },
	{ SKD_IR_FREM, &SKD_TYPE_F32, &SKD_TYPE_F32, 0, 2, { 5.5, EVAL_INF, 0 }, EVAL_NONPORTABLE, 5.5 },
	{ SKD_IR_FLDEXP, &SKD_TYPE_F32, &SKD_TYPE_F32, 0, 2, { 1.0, 2000.0, 0 }, EVAL_NONPORTABLE,
	  EVAL_INF },
	{ SKD_IR_FLDEXP, &SKD_TYPE_F32, &SKD_TYPE_F32, 0, 2, { 1.0, -2000.0, 0 }, EVAL_NONPORTABLE, 0.0 },
	{ SKD_IR_FLDEXP, &SKD_TYPE_F32, &SKD_TYPE_F32, 0, 2, { EVAL_NAN, 1.0, 0 }, EVAL_NONPORTABLE,
	  EVAL_NAN },
	{ SKD_IR_FLDEXP, &SKD_TYPE_F32, &SKD_TYPE_F32, 0, 2, { 1.0, -149.0, 0 }, EVAL_OK,
	  1.4012984643248171e-45 },
	{ SKD_IR_FLDEXP, &SKD_TYPE_F32, &SKD_TYPE_F32, 0, 2, { 3.0, -150.0, 0 }, EVAL_NONPORTABLE,
	  2.8025969286496341e-45 },
	{ SKD_IR_ISNAN, &SKD_TYPE_B32, &SKD_TYPE_F32, 0, 1, { EVAL_NAN, 0, 0 }, EVAL_OK, 1 },
	{ SKD_IR_ISINF, &SKD_TYPE_B32, &SKD_TYPE_F32, 0, 1, { EVAL_INF, 0, 0 }, EVAL_OK, 1 },
	{ SKD_IR_FLT, &SKD_TYPE_B32, &SKD_TYPE_F32, 0, 2, { 1.0, 2.0, 0 }, EVAL_OK, 1 },
	{ SKD_IR_FLT, &SKD_TYPE_B32, &SKD_TYPE_F32, 0, 2, { EVAL_NAN, 2.0, 0 }, EVAL_OK, 0 },
	{ SKD_IR_CONVERT, &SKD_TYPE_U8, &SKD_TYPE_F32, 0, 1, { 300.0, 0, 0 }, EVAL_UNDEFINED, 255 },
	{ SKD_IR_CONVERT, &SKD_TYPE_I8, &SKD_TYPE_F32, 0, 1, { -300.0, 0, 0 }, EVAL_UNDEFINED, -128 },
	{ SKD_IR_CONVERT, &SKD_TYPE_I32, &SKD_TYPE_F32, 0, 1, { EVAL_NAN, 0, 0 }, EVAL_UNDEFINED, 0 },
	{ SKD_IR_CONVERT, &SKD_TYPE_I32, &SKD_TYPE_F32, 0, 1, { 3.7, 0, 0 }, EVAL_OK, 3 },
	{ SKD_IR_CONVERT, &SKD_TYPE_U32, &SKD_TYPE_F32, 0, 1, { -0.5, 0, 0 }, EVAL_OK, 0 },
	{ SKD_IR_CONVERT, &SKD_TYPE_U32, &SKD_TYPE_F32, 0, 1, { -1.0, 0, 0 }, EVAL_UNDEFINED, 0 },
	{ SKD_IR_CONVERT, &SKD_TYPE_U32, &SKD_TYPE_F32, 0, 1, { 1e30, 0, 0 }, EVAL_UNDEFINED,
	  4294967295.0 },
	{ SKD_IR_CONVERT, &SKD_TYPE_I32, &SKD_TYPE_F32, 0, 1, { -2147483648.5, 0, 0 }, EVAL_OK,
	  -2147483648.0 },
	{ SKD_IR_CONVERT, &SKD_TYPE_I32, &SKD_TYPE_F32, 0, 1, { -2147483904.0, 0, 0 },
	  EVAL_UNDEFINED, -2147483648.0 },
	{ SKD_IR_CONVERT, &SKD_TYPE_I64, &SKD_TYPE_F32, 0, 1, { -9223372036854775808.0, 0, 0 },
	  EVAL_OK, -9223372036854775808.0 },
	{ SKD_IR_IDIV, &SKD_TYPE_I32, &SKD_TYPE_I32, 0, 2, { 7, -2, 0 }, EVAL_OK, -3 },
	{ SKD_IR_IDIV, &SKD_TYPE_I32, &SKD_TYPE_I32, 0, 2, { 5, 0, 0 }, EVAL_UNDEFINED, 5 },
	{ SKD_IR_IDIV, &SKD_TYPE_I32, &SKD_TYPE_I32, 0, 2, { -2147483648.0, -1, 0 },
	  EVAL_UNDEFINED, -2147483648.0 },
	{ SKD_IR_IREM, &SKD_TYPE_I32, &SKD_TYPE_I32, 0, 2, { 5, 0, 0 }, EVAL_UNDEFINED, 0 },
	{ SKD_IR_IREM, &SKD_TYPE_I32, &SKD_TYPE_I32, 0, 2, { -2147483648.0, -1, 0 },
	  EVAL_UNDEFINED, 0 },
	{ SKD_IR_UDIV, &SKD_TYPE_U32, &SKD_TYPE_U32, 0, 2, { 7, 0, 0 }, EVAL_UNDEFINED, 7 },
	{ SKD_IR_UREM, &SKD_TYPE_U32, &SKD_TYPE_U32, 0, 2, { 7, 0, 0 }, EVAL_UNDEFINED, 0 },
	{ SKD_IR_ISHL, &SKD_TYPE_I32, &SKD_TYPE_I32, 0, 2, { 1, 33, 0 }, EVAL_UNDEFINED, 2 },
	{ SKD_IR_ISHR, &SKD_TYPE_I32, &SKD_TYPE_I32, 0, 2, { -8, -1, 0 }, EVAL_UNDEFINED, -1 },
	{ SKD_IR_USHR, &SKD_TYPE_U8, &SKD_TYPE_U8, 0, 2, { 128, 9, 0 }, EVAL_UNDEFINED, 64 },
	{ SKD_IR_ISHL, &SKD_TYPE_I32, &SKD_TYPE_I32, 0, 2, { 1, 31, 0 }, EVAL_OK,
	  -2147483648.0 },
	{ SKD_IR_UBFE, &SKD_TYPE_U32, &SKD_TYPE_U32, 0, 3, { 3221225472.0, 30, 4 }, EVAL_UNDEFINED,
	  3 },
	{ SKD_IR_IBFE, &SKD_TYPE_I32, &SKD_TYPE_I32, 0, 3, { 255, -1, 4 }, EVAL_UNDEFINED, 0 },
	{ SKD_IR_BFI, &SKD_TYPE_U32, &SKD_TYPE_U32, 0, 4, { 0, 255, 28, 8 }, EVAL_UNDEFINED,
	  4026531840.0 },
	{ SKD_IR_UBFE, &SKD_TYPE_U32, &SKD_TYPE_U32, 0, 3, { 240, 4, 4 }, EVAL_OK, 15 },
	{ SKD_IR_ICLAMP, &SKD_TYPE_I32, &SKD_TYPE_I32, 0, 3, { 5, 2, 1 }, EVAL_UNDEFINED, 1 },
	{ SKD_IR_UCLAMP, &SKD_TYPE_U32, &SKD_TYPE_U32, 0, 3, { 0, 9, 4 }, EVAL_UNDEFINED, 4 },
	{ SKD_IR_IABS, &SKD_TYPE_I32, &SKD_TYPE_I32, 0, 1, { -2147483648.0, 0, 0 }, EVAL_OK,
	  -2147483648.0 },
	{ SKD_IR_ILSB, &SKD_TYPE_I32, &SKD_TYPE_I32, 0, 1, { 12, 0, 0 }, EVAL_OK, 2 },
	{ SKD_IR_UMSB, &SKD_TYPE_U32, &SKD_TYPE_U32, 0, 1, { 0, 0, 0 }, EVAL_OK, 4294967295.0 }
};

static const SKDIREvalResult EVAL_RESULTS[2][4] = {
	{ SKD_IR_EVAL_OK, SKD_IR_EVAL_OK, SKD_IR_EVAL_UNSUPPORTED, SKD_IR_EVAL_UNDEFINED },
	{ SKD_IR_EVAL_OK, SKD_IR_EVAL_UNSUPPORTED, SKD_IR_EVAL_UNSUPPORTED, SKD_IR_EVAL_UNDEFINED }
};

static SKDUint64 eval_value(const SKDType* type, SKDFloat64 x) {
	const SKDScalarKind kind = skd_type_scalar_of(type).kind;
	if (x == EVAL_NAN) {
		return skd_f32_bits(skd_f32_nan());
	} else if (x == EVAL_INF) {
		return skd_f32_pack(0, SKD_F32_UEXP_MAX, 0);
	} else if (kind == SKD_SCALAR_KIND_FLOAT) {
		return skd_const_real(type, x);
	}
	return kind == SKD_SCALAR_KIND_SINT ? (SKDUint64)(SKDSint64)x : (SKDUint64)x;
}

static SKDBool eval_case(const SKDIRModule* module, const SKDIRFunction* fn, const SKDIRInst* inst,
                         const EvalCase* test, SKDIREvalFlags flags)
{
	const SKDLength skip = skd_ir_names_type(test->opcode);
	const SKDIREval eval = { module, fn, test->fast, flags };
	SKDString reason = skd_string_make(SKD_NULLPTR, 0);
	SKDUint64 lanes[4];
	SKDConst operands[4];
	SKDUint64 out;
	operands[0] = skd_agg(SKDConst){ SKD_NULLPTR, { SKD_NULLPTR, 0 } };
	for (SKDLength k = 0; k < test->count; k++) {
		const SKDType* const type = test->opcode == SKD_IR_FLDEXP && k == 1
			? &SKD_TYPE_I32
			: test->source;
		lanes[k] = eval_value(type, test->x[k]);
		operands[skip + k] = skd_agg(SKDConst){ type, { &lanes[k], 1 } };
	}
	out = 0;
	const SKDIREvalResult made = skd_ir_eval(&eval, inst, operands, &out, SKD_NULLPTR, &reason);
	return made == EVAL_RESULTS[flags][test->want]
	    && (test->want == EVAL_UNSUPPORTED || out == eval_value(test->type, test->value));
}

static SKDBool eval_test(Suite* suite) {
	SKDContext* const ctx = &suite->host.context;
	const SKDIROperand literals[4] = {
		skd_ir_literal(0), skd_ir_literal(0), skd_ir_literal(0), skd_ir_literal(0)
	};
	const SKDIRInst* insts[SKD_COUNTOF(EVAL_CASES)];
	const SKDType* signature = SKD_NULLPTR;
	SKDIRModule module;
	SKDIRBuilder b;
	skd_ir_module_init(&module, ctx);
	const SKDSigSpec spec = {
		skd_type_void(), skd_agg(SKDTypes){ SKD_NULLPTR, 0 },
		skd_agg(SKDArgs){ SKD_NULLPTR, 0 }, 0, 0, 0, false
	};
	skd_type_make_sig(&module.types, ctx, &spec, &signature);
	skd_ir_builder_init(&b, &module, ctx);
	SKDIRFunction* const fn =
		skd_ir_function_begin(&b, SKD_STRING("cases"), signature, SKD_IR_LINKAGE_INTERNAL, false);
	for (SKDLength n = SKD_COUNTOF(EVAL_CASES), i = 0; i < n; i++) {
		const EvalCase* const test = &EVAL_CASES[i];
		const SKDUint32 count = (SKDUint32)(test->count + skd_ir_names_type(test->opcode));
		insts[i] = skd_ir_build(&b, test->opcode, literals, count, &test->type, 1);
	}
	skd_ir_build_terminator(&b, SKD_IR_RETURN, SKD_NULLPTR, 0);
	skd_ir_function_end(&b);
	const SKDBool built = skd_ir_builder_finish(&b) == SKD_STATUS_OK;
	SKDBool ok = built;
	skd_ir_builder_fini(&b);
	for (SKDUint32 n = 2 * SKD_COUNTOF(EVAL_CASES), i = 0; built && i < n; i++) {
		const SKDBool right = eval_case(&module, fn, insts[i / 2], &EVAL_CASES[i / 2], i & 1);
		ok = (right || suite_fail(suite, "case {} went wrong with flags {}", i / 2, i & 1)) && ok;
	}
	skd_ir_module_fini(&module);
	return ok;
}

const Cmd CMD_EVAL = { SKD_STRING_INIT("eval"), eval_test };
