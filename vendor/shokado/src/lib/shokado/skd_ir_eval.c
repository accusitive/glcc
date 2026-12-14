#include "skd_ir_eval.h"
#include "skd_vm.h"
#include "skd_type.h"
#include "skd_math.h"

#define SKD_IR_EVAL_LANES 16

typedef struct SKDIREvalCall SKDIREvalCall;

struct SKDIREvalCall {
	const SKDIREval* eval;
	SKDIROpcode      opcode;
	SKDLength        count;
	const SKDType*   type;
	const SKDConst*  x;
	SKDUint64*       out;
	SKDConst*        view; // reference result: a slice of the data referred to
	SKDString*       reason;
};

typedef SKDIREvalResult (*SKDIREvalOp)(const SKDIREvalCall* call);

static SKDBool skd_ir_eval_has_value(const SKDConst* x) {
	return skd_slice_length(x->values) != 0;
}

SKDUint64 skd_ir_eval_canonicalize(const SKDIREval* eval, const SKDType* type, SKDUint64 lane) {
	const SKDBool nan = skd_type_is_float(type) && skd_f32_is_nan((SKDUint32)lane);
	return nan && (eval->fast & SKD_IR_FAST_NONANS) ? 0 : lane;
}

static SKDIREvalResult skd_ir_eval_portable(const SKDIREval* eval, SKDBool unspecified) {
	return unspecified && (eval->flags & SKD_IR_EVAL_PORTABLE)
		? SKD_IR_EVAL_UNSUPPORTED
		: SKD_IR_EVAL_OK;
}

static SKDIREvalResult skd_ir_eval_result(const SKDIREvalCall* call, SKDVMFaults faults) {
	if (faults & SKD_VM_FAULTS_UNDEFINED) {
		*call->reason = skd_vm_fault_text(faults);
		return SKD_IR_EVAL_UNDEFINED;
	}
	return skd_ir_eval_portable(call->eval, faults != 0);
}

static SKDUint64 skd_ir_eval_read(const SKDIREval* eval, const SKDConst* x, SKDLength i) {
	return skd_ir_eval_canonicalize(eval, x->type, skd_const_lane(x, i));
}

static SKDIREvalResult skd_ir_eval_none(const SKDIREvalCall* call) {
	(void)call;
	return SKD_IR_EVAL_UNSUPPORTED;
}

static SKDIREvalResult skd_ir_eval_construct(const SKDIREvalCall* call) {
	const SKDConst* const x = call->x;
	SKDLength at = 0;
	for (SKDLength k = 0; k < call->count; k++) {
		if (!skd_ir_eval_has_value(&x[k])) {
			return SKD_IR_EVAL_UNSUPPORTED;
		}
		for skd_slice_enumerate(i, x[k].values) {
			call->out[at++] = skd_ir_eval_read(call->eval, &x[k], i);
		}
	}
	return SKD_IR_EVAL_OK;
}

static SKDLength skd_ir_eval_member(const SKDType* type, SKDUint64 index, SKDVMFaults* faults) {
	const SKDLength length = skd_type_length(type);
	if (type->kind == SKD_TYPE_KIND_STRUCT || index < length) {
		return skd_const_offset(type, index);
	}
	*faults |= SKD_VM_FAULT(INDEX);
	return skd_const_offset(type, length - 1);
}

static SKDIREvalResult skd_ir_eval_extract(const SKDIREvalCall* call) {
	const SKDConst* const x = call->x;
	SKDVMFaults faults = 0;
	if (!skd_ir_eval_has_value(&x[0]) || !skd_ir_eval_has_value(&x[1])) {
		return SKD_IR_EVAL_UNSUPPORTED;
	}
	const SKDLength slot = skd_ir_eval_member(x[0].type, skd_const_lane(&x[1], 0), &faults);
	const SKDLength size = sizeof(SKDUint64) * skd_const_count(call->type);
	skd_memory_copy(call->out, skd_slice_data(x[0].values) + slot, size);
	return skd_ir_eval_result(call, faults);
}

static SKDIREvalResult skd_ir_eval_global(const SKDIREvalCall* call) {
	if (!call->view) {
		return SKD_IR_EVAL_UNSUPPORTED;
	}
	const SKDIRModule* const module = call->eval->module;
	const SKDIRGlobal* const global = skd_slice_load(module->globals, skd_const_lane(call->x, 0));
	if (global->storage != SKD_IR_STORAGE_CONSTANT || skd_ir_global_is_unset(global)) {
		return SKD_IR_EVAL_UNSUPPORTED;
	}
	*call->view = skd_agg(SKDConst){ global->symbol.type, global->data };
	return SKD_IR_EVAL_OK;
}

static SKDIREvalResult skd_ir_eval_access(const SKDIREvalCall* call) {
	const SKDConst* const x = call->x;
	const SKDType* const type = skd_type_nonref(call->type);
	SKDVMFaults faults = 0;
	if (!call->view || !skd_ir_eval_has_value(&x[0]) || !skd_ir_eval_has_value(&x[1])) {
		return SKD_IR_EVAL_UNSUPPORTED;
	}
	const SKDLength slot = skd_ir_eval_member(x[0].type, skd_const_lane(&x[1], 0), &faults);
	const SKDLanes values = { skd_slice_data(x[0].values) + slot, skd_const_count(type) };
	*call->view = skd_agg(SKDConst){ type, values };
	return skd_ir_eval_result(call, faults);
}

static SKDIREvalResult skd_ir_eval_load(const SKDIREvalCall* call) {
	return skd_ir_eval_construct(call);
}

static SKDIREvalResult skd_ir_eval_insert(const SKDIREvalCall* call) {
	const SKDConst* const x = call->x;
	if (!skd_ir_eval_has_value(&x[0]) || !skd_ir_eval_has_value(&x[1])
	 || !skd_ir_eval_has_value(&x[2]))
	{
		return SKD_IR_EVAL_UNSUPPORTED;
	}
	SKDVMFaults faults = 0;
	const SKDLength slot = skd_ir_eval_member(x[0].type, skd_const_lane(&x[2], 0), &faults);
	for (SKDLength n = skd_const_count(call->type), i = 0; i < n; i++) {
		call->out[i] = skd_ir_eval_read(call->eval, &x[0], i);
	}
	for skd_slice_enumerate(i, x[1].values) {
		call->out[slot + i] = skd_ir_eval_read(call->eval, &x[1], i);
	}
	return skd_ir_eval_result(call, faults);
}

static SKDIREvalResult skd_ir_eval_select(const SKDIREvalCall* call) {
	const SKDConst* const x = call->x;
	if (skd_slice_length(x[0].values) != 1) {
		return SKD_IR_EVAL_UNSUPPORTED;
	}
	const SKDConst* const chosen = &x[2 - (skd_ir_eval_read(call->eval, &x[0], 0) != 0)];
	if (!skd_ir_eval_has_value(chosen)) {
		return SKD_IR_EVAL_UNSUPPORTED;
	}
	for (SKDLength n = skd_const_count(call->type), i = 0; i < n; i++) {
		call->out[i] = skd_ir_eval_read(call->eval, chosen, i);
	}
	return SKD_IR_EVAL_OK;
}

static SKDIREvalResult skd_ir_eval_shuffle(const SKDIREvalCall* call) {
	const SKDConst* const x = call->x;
	const SKDUint64 mask = skd_const_lane(&x[1], 0);
	if (!skd_ir_eval_has_value(&x[0])) {
		return SKD_IR_EVAL_UNSUPPORTED;
	}
	for (SKDLength n = skd_const_count(call->type), i = 0; i < n; i++) {
		call->out[i] = skd_ir_eval_read(call->eval, &x[0], mask >> (i * 2) & 3);
	}
	return SKD_IR_EVAL_OK;
}

static SKDIREvalResult skd_ir_eval_range(const SKDIREvalCall* call) {
	SKDUint64 position = 0;
	if (!skd_ir_eval_has_value(&call->x[0])) {
		return SKD_IR_EVAL_UNSUPPORTED;
	}
	const SKDUint64 value = skd_ir_eval_read(call->eval, &call->x[0], 0);
	const SKDBool found = skd_type_domain_find(call->x[0].type, value, &position);
	*call->out = call->opcode == SKD_IR_MEMBER_VIRT ? found : position;
	return SKD_IR_EVAL_OK;
}

static SKDIREvalResult skd_ir_eval_bitcast(const SKDIREvalCall* call) {
	const SKDIREval* const eval = call->eval;
	const SKDType* const source = call->x[0].type;
	if (!skd_ir_eval_has_value(&call->x[0]) || skd_type_is_handle(call->type)
	 || skd_type_is_handle(source))
	{
		return SKD_IR_EVAL_UNSUPPORTED;
	}
	const SKDBool loose = (eval->fast & SKD_IR_FAST_NONANS) != 0;
	const SKDScalarType from = skd_type_scalar_of(source);
	const SKDScalarType to = skd_type_scalar_of(call->type);
	const SKDUint64 mask = to.bits == 64 ? ~0ull : (1ull << to.bits) - 1;
	SKDBool unspecified = false;
	SKDUint64 bits = 0;
	SKDUint32 n_bits = 0;
	SKDLength n_values = 0;
	for (SKDLength n = skd_type_lanes(source), i = 0; i < n; i++) {
		const SKDUint64 lane = skd_ir_eval_read(eval, &call->x[0], i);
		unspecified |= from.kind == SKD_SCALAR_KIND_FLOAT && skd_f32_is_nan((SKDUint32)lane);
		bits |= skd_const_encode(from, lane) << n_bits;
		for (n_bits += from.bits; n_bits >= to.bits; n_bits -= to.bits) {
			const SKDUint64 value = skd_const_decode(to, bits & mask);
			const SKDBool nan = to.kind == SKD_SCALAR_KIND_FLOAT && skd_f32_is_nan((SKDUint32)value);
			unspecified |= nan && !loose;
			call->out[n_values++] = value;
			bits = to.bits == 64 ? 0 : bits >> to.bits;
		}
	}
	return skd_ir_eval_portable(eval, unspecified);
}

static SKDIREvalResult skd_ir_eval_transpose(const SKDIREvalCall* call) {
	const SKDConst* const x = call->x;
	const SKDLength rows = skd_type_lanes(skd_type_member(call->type, 0));
	const SKDLength cols = skd_const_count(call->type) / rows;
	if (!skd_ir_eval_has_value(&x[0])) {
		return SKD_IR_EVAL_UNSUPPORTED;
	}
	for (SKDLength n = cols * rows, i = 0; i < n; i++) {
		call->out[i] = skd_ir_eval_read(call->eval, &x[0], i % rows * cols + i / rows);
	}
	return SKD_IR_EVAL_OK;
}

static void skd_ir_eval_encode(const SKDIREval* eval, const SKDConst* x, SKDScalarType scalar,
                               SKDLength count, SKDUint8* to)
{
	const SKDUint32 bytes = scalar.bits / 8;
	for (SKDLength i = 0; i < count; i++) {
		const SKDUint64 lane = skd_ir_eval_read(eval, x, i);
		skd_const_store_bits(to + i * bytes, bytes, skd_const_encode(scalar, lane));
	}
}

static void skd_ir_eval_decode(const SKDType* type, const SKDUint8* from, SKDUint64* out) {
	const SKDScalarType scalar = skd_type_scalar_of(type);
	const SKDUint32 bytes = scalar.bits / 8;
	for (SKDLength n = skd_const_count(type), i = 0; i < n; i++) {
		out[i] = skd_const_decode(scalar, skd_const_load_bits(from + i * bytes, bytes));
	}
}

static SKDIREvalResult skd_ir_eval_run(const SKDIREvalCall* call, SKDUint32 op) {
	const SKDConst* const x = call->x;
	const SKDLength count = call->count;
	const SKDLength lanes = SKD_MAX(skd_const_count(call->type), skd_const_count(x->type));
	const SKDUint32 width = skd_type_scalar_of(call->type).bits / 8;
	const SKDScalarType first = skd_type_scalar_of(x->type);
	SKDUint64 in[4][SKD_IR_EVAL_LANES];
	SKDUint64 result[SKD_IR_EVAL_LANES];
	SKDUint32 widths[4] = { 0, 0, 0, 0 };
	SKDVMFaults faults = 0;
	for (SKDLength k = 0; k < count; k++) {
		if (!skd_ir_eval_has_value(&x[k])) {
			return SKD_IR_EVAL_UNSUPPORTED;
		}
		// Every operand of an integer kernel is read at the width of the first.
		SKDScalarType scalar = skd_type_scalar_of(x[k].type);
		scalar.bits = first.kind == SKD_SCALAR_KIND_FLOAT ? scalar.bits : first.bits;
		widths[k] = scalar.bits / 8;
		skd_ir_eval_encode(call->eval, &x[k], scalar, lanes, (SKDUint8*)in[k]);
	}
	for (SKDLength at = 0; at < lanes; at += 4) {
		const SKDVMKernel kernel = SKD_VM_KERNELS[op + SKD_MIN(lanes - at, 4) - 1];
		SKDUint8* const out = (SKDUint8*)result + at * width;
		const SKDUint8* const a = (SKDUint8*)in[0] + at * widths[0];
		const SKDUint8* const b = (SKDUint8*)in[1] + at * widths[1];
		const SKDUint8* const c = (SKDUint8*)in[2] + at * widths[2];
		const SKDUint8* const d = (SKDUint8*)in[3] + at * widths[3];
		faults |= kernel(call->eval->fast, out, a, b, c, d);
	}
	skd_ir_eval_decode(call->type, (const SKDUint8*)result, call->out);
	return skd_ir_eval_result(call, faults);
}

static SKDIREvalResult skd_ir_eval_lanes(const SKDIREvalCall* call) {
	if (!skd_ir_eval_has_value(call->x)) {
		return SKD_IR_EVAL_UNSUPPORTED;
	}
	const SKDScalarType scalar = skd_type_scalar_of(call->x->type);
	return skd_ir_eval_run(call, skd_vm_kernel_of(call->opcode, scalar));
}

static SKDIREvalResult skd_ir_eval_convert(const SKDIREvalCall* call) {
	const SKDConst* const x = call->x;
	SKDUint64 encoded[SKD_IR_EVAL_LANES];
	if (!skd_ir_eval_has_value(x)) {
		return SKD_IR_EVAL_UNSUPPORTED;
	}
	const SKDUint32 op = skd_vm_convert(skd_type_scalar_of(x->type), skd_type_scalar_of(call->type));
	if (op != SKD_VM_OP_ILLEGAL) {
		return skd_ir_eval_run(call, op);
	}
	const SKDScalarType scalar = skd_type_scalar_of(x->type);
	skd_ir_eval_encode(call->eval, x, scalar, skd_const_count(call->type), (SKDUint8*)encoded);
	skd_ir_eval_decode(call->type, (const SKDUint8*)encoded, call->out);
	return SKD_IR_EVAL_OK;
}

static SKDUint32 skd_ir_eval_times(const SKDType* type) {
	const SKDIROpcode opcode = skd_type_is_float(type) ? SKD_IR_FMUL : SKD_IR_IMUL;
	return skd_vm_kernel_of(opcode, skd_type_scalar_of(type));
}

static SKDVMProduct skd_ir_eval_product(const SKDType* type) {
	return SKD_VM_PRODUCTS[skd_type_scalar_of(type).bits == 32];
}

// Vectors are matrices of one row on the left and of one column on the right.
static SKDIREvalResult skd_ir_eval_mmul(const SKDIREvalCall* call) {
	const SKDConst* const x = call->x;
	SKDUint64 a[SKD_IR_EVAL_LANES];
	SKDUint64 b[SKD_IR_EVAL_LANES];
	SKDUint64 product[SKD_IR_EVAL_LANES];
	if (!skd_ir_eval_has_value(&x[0]) || !skd_ir_eval_has_value(&x[1])) {
		return SKD_IR_EVAL_UNSUPPORTED;
	}
	const SKDType* const left = x[0].type;
	const SKDType* const right = x[1].type;
	const SKDBool matrix = left->kind == SKD_TYPE_KIND_MATRIX;
	if (left->kind == SKD_TYPE_KIND_SCALAR || right->kind == SKD_TYPE_KIND_SCALAR
	 || (!matrix && right->kind != SKD_TYPE_KIND_MATRIX))
	{
		return skd_ir_eval_run(call, skd_ir_eval_times(call->type));
	}
	SKDUint32 rows;
	SKDUint32 inner;
	if (matrix) {
		rows = skd_type_rows(left);
		inner = skd_type_cols(left);
	} else {
		rows = 1;
		inner = skd_type_rows(right);
	}
	const SKDUint32 cols = (SKDUint32)skd_const_count(call->type) / rows;
	const SKDUint32 dims = skd_vm_dims(rows, inner, cols, rows, inner, rows);
	const SKDScalarType scalar = skd_type_scalar_of(call->type);
	skd_ir_eval_encode(call->eval, &x[0], scalar, skd_const_count(left), (SKDUint8*)a);
	skd_ir_eval_encode(call->eval, &x[1], scalar, skd_const_count(right), (SKDUint8*)b);
	skd_ir_eval_product(call->type)(dims, product, a, b);
	skd_ir_eval_decode(call->type, (const SKDUint8*)product, call->out);
	return SKD_IR_EVAL_OK;
}

static void skd_ir_eval_multiply(const SKDIREvalCall* call, SKDUint64* into, const SKDUint64* by) {
	const SKDType* const type = call->type;
	SKDUint64 product[SKD_IR_EVAL_LANES];
	if (type->kind != SKD_TYPE_KIND_MATRIX) {
		const SKDVMKernel times = SKD_VM_KERNELS[skd_ir_eval_times(type) + skd_const_count(type) - 1];
		times(call->eval->fast, into, into, by, SKD_NULLPTR, SKD_NULLPTR);
		return;
	}
	const SKDUint32 rows = skd_type_rows(type);
	const SKDUint32 dims = skd_vm_dims(rows, rows, rows, rows, rows, rows);
	skd_ir_eval_product(type)(dims, product, into, by);
	skd_memory_copy(into, product, sizeof product);
}

// The exponent of powi is a count, taken as the type of the base.
static SKDIREvalResult skd_ir_eval_power(const SKDIREvalCall* call) {
	const SKDType* const type = call->type;
	const SKDScalarType scalar = skd_type_scalar_of(type);
	const SKDUint32 rows = type->kind == SKD_TYPE_KIND_MATRIX ? skd_type_rows(type) : 0;
	SKDUint64 result[SKD_IR_EVAL_LANES];
	SKDUint64 square[SKD_IR_EVAL_LANES];
	if (!skd_ir_eval_has_value(&call->x[0])) {
		return SKD_IR_EVAL_UNSUPPORTED;
	}
	skd_ir_eval_encode(call->eval, &call->x[0], scalar, skd_const_count(type), (SKDUint8*)square);
	for (SKDLength n = skd_const_count(type), i = 0; i < n; i++) {
		const SKDBool diagonal = rows == 0 || i % rows == i / rows;
		const SKDUint64 one = scalar.kind == SKD_SCALAR_KIND_FLOAT && diagonal
			? skd_f32_bits(1.0f)
			: diagonal;
		const SKDUint64 bits = skd_const_encode(scalar, one);
		skd_const_store_bits((SKDUint8*)result + i * scalar.bits / 8, scalar.bits / 8, bits);
	}
	for (SKDUint64 exponent = skd_const_lane(&call->x[1], 0); exponent != 0; exponent >>= 1) {
		if (exponent & 1) {
			skd_ir_eval_multiply(call, result, square);
		}
		if (exponent > 1) {
			skd_ir_eval_multiply(call, square, square);
		}
	}
	skd_ir_eval_decode(type, (const SKDUint8*)result, call->out);
	return SKD_IR_EVAL_OK;
}

static const SKDIREvalOp SKD_IR_EVAL_OPS[] = {
#define SKD(name, text, commutes, effect, results, least, most, types, kinds, op, bools, sints, \
            uints, floats, spirv, std450, glsl, llvm, fixed, dxil, air, extension, phase, eval, \
            ...) \
	skd_ir_eval_##eval,
#include "tab/ir_opcode.inl"
};

SKDBool skd_ir_evaluates(SKDUint32 opcode) {
	return SKD_IR_EVAL_OPS[opcode] != skd_ir_eval_none;
}

SKDIREvalResult skd_ir_eval_opcode(const SKDIREval* eval, SKDIROpcode opcode, const SKDType* type,
                                   const SKDConst* operands, SKDLength count, SKDUint64* out,
                                   SKDString* reason)
{
	const SKDIREvalCall call = { eval, opcode, count, type, operands, out, SKD_NULLPTR, reason };
	return SKD_IR_EVAL_OPS[opcode](&call);
}

SKDIREvalResult skd_ir_eval(const SKDIREval* eval, const SKDIRInst* inst, const SKDConst* operands,
                            SKDUint64* out, SKDConst* view, SKDString* reason)
{
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDLength first = skd_ir_names_type(opcode);
	const SKDType* const type = skd_ir_value_type(eval->function, skd_ir_result(inst));
	const SKDLength count = skd_slice_length(skd_ir_operands(inst)) - first;
	const SKDIREvalCall call = { eval, opcode, count, type, operands + first, out, view, reason };
	return SKD_IR_EVAL_OPS[opcode](&call);
}

SKDConst skd_ir_eval_operand(const SKDIRModule* module, const SKDIRFunction* function,
                             const SKDConst* constants, const SKDIRInst* inst, SKDLength index,
                             SKDUint64* storage)
{
	const SKDIROperand operand = skd_ir_operand(inst, index);
	if (!operand.literal) {
		return constants[operand.word];
	}
	const SKDIRLiteral literal = skd_ir_operand_literal(module, function, inst, index);
	*storage = literal.imm;
	return skd_agg(SKDConst){ literal.type, { storage, 1 } };
}

SKDIROperand skd_ir_eval_literal(const SKDIREval* eval, const SKDType* type, SKDUint64 lane) {
	return skd_ir_literal_of(type, skd_ir_eval_canonicalize(eval, type, lane));
}

SKDBool skd_ir_eval_fold(const SKDIRModule* module, const SKDIRFunction* function,
                         const SKDIRInst* inst, SKDIROperand* folded)
{
	const SKDIREval eval = { module, function, 0, SKD_IR_EVAL_PORTABLE };
	const SKDLength count = skd_slice_length(skd_ir_operands(inst));
	SKDString reason = skd_string_make(SKD_NULLPTR, 0);
	SKDConst operands[SKD_IR_LIMIT];
	SKDUint64 literals[SKD_IR_LIMIT];
	SKDUint64 out = 0;
	if (!skd_ir_evaluates(skd_ir_opcode(inst))) {
		return false;
	}
	const SKDType* const type = skd_ir_value_type(function, skd_ir_result(inst));
	SKDBool generic = skd_type_is_generic(type);
	if (generic || skd_type_underlying(type)->kind != SKD_TYPE_KIND_SCALAR) {
		return false;
	}
	for (SKDLength i = 0; i < count; i++) {
		if (!skd_ir_is_literal_at(inst, i)) {
			return false;
		}
		const SKDIRLiteral literal = skd_ir_operand_literal(module, function, inst, i);
		literals[i] = literal.imm;
		operands[i] = skd_agg(SKDConst){ literal.type, { &literals[i], 1 } };
		generic = generic || skd_type_is_generic(literal.type);
	}
	if (generic) {
		return false;
	} else if (skd_ir_eval(&eval, inst, operands, &out, SKD_NULLPTR, &reason) != SKD_IR_EVAL_OK) {
		return false;
	}
	*folded = skd_ir_eval_literal(&eval, type, out);
	return true;
}

// In the 'refers' column of tab/ir_typing.inl, GLOBAL and ACCESS are the evaluated opcodes with
// reference results.
SKDIREvalResult skd_ir_eval_value(SKDContext* ctx, const SKDIREval* eval, SKDConst* constants,
                                  const SKDIRInst* inst, const SKDAllocator* allocator,
                                  SKDString* reason)
{
	const SKDIRModule* const module = eval->module;
	const SKDIRFunction* const fn = eval->function;
	const SKDIRValue result = skd_ir_result(inst);
	const SKDType* const type = skd_ir_value_type(fn, result);
	const SKDLength count = skd_slice_length(skd_ir_operands(inst));
	SKDConst operands[SKD_IR_LIMIT];
	SKDUint64 literals[SKD_IR_LIMIT];
	if (!skd_ir_evaluates(skd_ir_opcode(inst)) || !skd_const_bounded(skd_type_nonref(type))) {
		return SKD_IR_EVAL_UNSUPPORTED;
	}
	for (SKDLength i = 0; i < count; i++) {
		operands[i] = skd_ir_eval_operand(module, fn, constants, inst, i, &literals[i]);
	}
	if (type->kind == SKD_TYPE_KIND_REF) {
		SKDConst view;
		const SKDIREvalResult evaluated =
			skd_ir_eval(eval, inst, operands, SKD_NULLPTR, &view, reason);
		if (evaluated == SKD_IR_EVAL_OK) {
			constants[result] = view;
		}
		return evaluated;
	}
	const SKDLength lanes = skd_const_count(type);
	SKDUint64* const out = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint64, lanes, false);
	const SKDIREvalResult evaluated = skd_ir_eval(eval, inst, operands, out, SKD_NULLPTR, reason);
	if (evaluated != SKD_IR_EVAL_OK) {
		SKD_FREE_ARRAY(allocator, out, SKDUint64, lanes);
		return evaluated;
	}
	constants[result] = skd_agg(SKDConst){ type, { out, lanes } };
	return SKD_IR_EVAL_OK;
}
