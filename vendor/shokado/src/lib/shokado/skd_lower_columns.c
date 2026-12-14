#include "skd_gen.h"
#include "skd_type.h"

static SKDIROperand skd_lower_columns_make(SKDLower* columns, SKDIRSlot* slot, SKDIROpcode opcode,
                                           const SKDType* type, const SKDIROperand* operands,
                                           SKDUint32 count)
{
	if (!slot) {
		return skd_lower_emit(columns, opcode, type, operands, count);
	}
	skd_lower_rebuild(&columns->pass, slot, opcode, operands, count);
	return skd_ir_value(skd_ir_result(slot->inst));
}

static const SKDType* skd_lower_columns_matrix(const SKDLower* columns, const SKDIRInst* inst,
                                               SKDLength index)
{
	const SKDType* const type = skd_ir_is_literal_at(inst, index)
		? SKD_NULLPTR
		: skd_ir_edit_operand_type(&columns->pass.editor, inst, index);
	return type && type->kind == SKD_TYPE_KIND_MATRIX ? type : SKD_NULLPTR;
}

static void skd_lower_columns_lanes(SKDLower* columns, SKDIRSlot* slot, const SKDType* type) {
	SKDIRPass* const pass = &columns->pass;
	const SKDIRInst* const inst = slot->inst;
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDLength first = skd_ir_names_type(opcode);
	const SKDUint32 n_operands = (SKDUint32)skd_slice_length(skd_ir_operands(inst));
	const SKDUint32 cols = skd_type_cols(type);
	const SKDType* const column = skd_type_member(type, 0);
	SKDIROperand* const operands = skd_alloca_array(&pass->stack, SKDIROperand, n_operands);
	SKDIROperand parts[4];
	if (first) {
		const SKDType* const from = skd_lower_columns_matrix(columns, inst, 1);
		SKDUint32 type_id = 0;
		skd_ir_name_type(pass->module, pass->ctx, skd_type_member(from, 0), &type_id);
		operands[0] = skd_ir_literal(type_id);
	}
	for (SKDUint32 c = 0; c < cols; c++) {
		for (SKDLength i = first; i < n_operands; i++) {
			const SKDType* const matrix = skd_lower_columns_matrix(columns, inst, i);
			operands[i] = skd_ir_operand(inst, i);
			if (matrix) {
				operands[i] = skd_lower_extract(columns, skd_type_member(matrix, 0), operands[i], c);
			}
		}
		parts[c] = skd_lower_emit(columns, opcode, column, operands, n_operands);
	}
	skd_lower_rebuild(pass, slot, SKD_IR_CONSTRUCT, parts, cols);
}

static SKDIROperand skd_lower_columns_times(SKDLower* columns, SKDIRSlot* slot, const SKDType* type,
                                            SKDIROperand matrix, SKDIROperand vector)
{
	const SKDType* const column = skd_type_member(type, 0);
	const SKDType* const lane = skd_type_scalar_part(type);
	SKDIROperand sum = SKD_IR_NONE;
	for (SKDUint32 n = skd_type_cols(type), j = 0; j < n; j++) {
		SKDIRSlot* const last = j + 1 == n ? slot : SKD_NULLPTR;
		const SKDIROperand col = skd_lower_extract(columns, column, matrix, j);
		const SKDIROperand scale = skd_lower_extract(columns, lane, vector, j);
		const SKDIROperand terms[2] = { col, scale };
		if (!j) {
			sum = skd_lower_columns_make(columns, last, SKD_IR_FMUL, column, terms, 2);
			continue;
		}
		const SKDIROperand term = skd_lower_emit(columns, SKD_IR_FMUL, column, terms, 2);
		const SKDIROperand both[2] = { sum, term };
		sum = skd_lower_columns_make(columns, last, SKD_IR_FADD, column, both, 2);
	}
	return sum;
}

static void skd_lower_columns_product(SKDLower* columns, SKDIRSlot* slot) {
	const SKDIRInst* const inst = slot->inst;
	const SKDType* const left = skd_lower_columns_matrix(columns, inst, 0);
	const SKDType* const right = skd_lower_columns_matrix(columns, inst, 1);
	const SKDIROperand a = skd_ir_operand(inst, 0);
	const SKDIROperand b = skd_ir_operand(inst, 1);
	SKDIROperand parts[4];
	if (!right) {
		skd_lower_columns_times(columns, slot, left, a, b);
		return;
	}
	const SKDUint32 cols = skd_type_cols(right);
	const SKDType* const lane = skd_type_scalar_part(right);
	for (SKDUint32 j = 0; j < cols; j++) {
		const SKDIROperand column = skd_lower_extract(columns, skd_type_member(right, 0), b, j);
		parts[j] = left
			? skd_lower_columns_times(columns, SKD_NULLPTR, left, a, column)
			: skd_lower_apply(columns, SKD_IR_FDOT, lane, a, column);
	}
	skd_lower_rebuild(&columns->pass, slot, SKD_IR_CONSTRUCT, parts, cols);
}

static void skd_lower_columns_transpose(SKDLower* columns, SKDIRSlot* slot, const SKDType* type) {
	const SKDType* const from = skd_lower_columns_matrix(columns, slot->inst, 0);
	const SKDType* const lane = skd_type_scalar_part(from);
	const SKDIROperand value = skd_ir_operand(slot->inst, 0);
	const SKDUint32 cols = skd_type_cols(from);
	const SKDUint32 rows = skd_type_rows(from);
	const SKDType* const column = skd_type_member(type, 0);
	SKDIROperand parts[4];
	SKDIROperand transposed[4];
	SKDIROperand lanes[4];
	for (SKDUint32 j = 0; j < cols; j++) {
		parts[j] = skd_lower_extract(columns, skd_type_member(from, 0), value, j);
	}
	for (SKDUint32 i = 0; i < rows; i++) {
		for (SKDUint32 j = 0; j < cols; j++) {
			lanes[j] = skd_lower_extract(columns, lane, parts[j], i);
		}
		transposed[i] = skd_lower_emit(columns, SKD_IR_CONSTRUCT, column, lanes, cols);
	}
	skd_lower_rebuild(&columns->pass, slot, SKD_IR_CONSTRUCT, transposed, rows);
}

static SKDBool skd_lower_columns_is_lowered(const SKDLower* columns, const SKDIRInst* inst,
                                            const SKDType* type)
{
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDBool matrix = skd_ir_takes_matrices(opcode);
	const SKDLowerFlags flags = columns->flags;
	if (opcode == SKD_IR_MFMUL || opcode == SKD_IR_MTRANSPOSE) {
		return skd_lower_has(flags, SKD_LOWER_BIT_PRODUCTS);
	} else if (!matrix || type->kind != SKD_TYPE_KIND_MATRIX) {
		return false;
	} else if (opcode == SKD_IR_FMUL && !skd_lower_columns_matrix(columns, inst, 0)) {
		return skd_lower_has(flags, SKD_LOWER_BIT_PRODUCTS);
	} else if (opcode == SKD_IR_FMUL && !skd_lower_columns_matrix(columns, inst, 1)) {
		return skd_lower_has(flags, SKD_LOWER_BIT_PRODUCTS);
	}
	return skd_lower_has(flags, SKD_LOWER_BIT_COLUMNS);
}

static void skd_lower_columns_visit(SKDIRPass* pass, SKDIRBlock* block, SKDLength at) {
	SKDLower* const columns = (SKDLower*)pass;
	SKDIRSlot* const slot = skd_slice_addr(block->insts, at);
	const SKDIROpcode opcode = skd_ir_opcode(slot->inst);
	const SKDType* const type = skd_ir_edit_type(&pass->editor, skd_ir_result(slot->inst));
	if (!skd_lower_columns_is_lowered(columns, slot->inst, type)) {
		return;
	}
	columns->at = skd_agg(SKDLowerPlace){ block, at };
	switch (opcode) {
	case SKD_IR_MFMUL:      skd_lower_columns_product(columns, slot); break;
	case SKD_IR_MTRANSPOSE: skd_lower_columns_transpose(columns, slot, type); break;
	default:                skd_lower_columns_lanes(columns, slot, type); break;
	}
}

SKD_LOWER_EACH(columns)

void skd_lower_columns(SKDIRModule* module, SKDLowerFlags flags, SKDContext* ctx) {
	SKDLower columns;
	SKDUint64 wants[SKD_IR_OPCODE_WORDS] = { 0 };
	skd_memory_fill(&columns, 0, sizeof columns);
	columns.flags = flags;
	for (SKDUint32 opcode = 0; opcode < SKD_IR_OPCODE_COUNT; opcode++) {
		if (skd_ir_takes_matrices(opcode) || opcode == SKD_IR_MFMUL || opcode == SKD_IR_MTRANSPOSE) {
			skd_ir_opcodes_add(wants, opcode, opcode);
		}
	}
	skd_ir_pass_apply(&columns.pass, module, ctx, skd_lower_columns_function, wants, true);
}
