#include "skd_gen.h"
#include "skd_math.h"
#include "skd_type.h"

static void skd_lower_atomic_visit(SKDIRPass* pass, SKDIRBlock* block, SKDLength at) {
	const SKDLower* const atomic = (const SKDLower*)pass;
	SKDIRSlot* const slot = skd_slice_addr(block->insts, at);
	SKDIRInst* const inst = slot->inst;
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDBool load = opcode == SKD_IR_ATOMICLOAD
	                  && skd_lower_has(atomic->flags, SKD_LOWER_BIT_ATOMICLOAD);
	const SKDBool store = opcode == SKD_IR_ATOMICSTORE
	                   && skd_lower_has(atomic->flags, SKD_LOWER_BIT_ATOMICSTORE);
	const SKDBool sub = opcode == SKD_IR_ATOMICISUB
	                 && skd_lower_has(atomic->flags, SKD_LOWER_BIT_ATOMICSUB);
	if (!load && !store && !sub) {
		return;
	}
	SKDIREditor* const editor = &pass->editor;
	const SKDLength n_operands = skd_slice_length(skd_ir_operands(inst));
	const SKDType* const type = skd_type_nonref(skd_ir_edit_operand_type(editor, inst, 0));
	const SKDUint32 scope = skd_ir_index(inst, n_operands - 2);
	const SKDUint32 wider = scope == SKD_IR_SCOPE_SIMDGROUP
		? (SKDUint32)SKD_IR_SCOPE_WORKGROUP
		: scope;
	SKDIROperand operands[4] = {
		skd_ir_operand(inst, 0), skd_ir_operand(inst, 1), skd_ir_literal(wider),
		skd_ir_operand(inst, n_operands - 1)
	};
	if (load && skd_type_is_float(type)) {
		operands[1] = skd_ir_literal_of(type, skd_f32_bits(-0.0f));
		skd_lower_rebuild(pass, slot, SKD_IR_ATOMICFADD, operands, 4);
	} else if (load) {
		operands[1] = skd_ir_literal_of(type, 0);
		skd_lower_rebuild(pass, slot, SKD_IR_ATOMICBOR, operands, 4);
	} else if (store) {
		skd_ir_edit_insert(editor, block, at, SKD_IR_ATOMICXCHG, type, operands, 4);
		skd_ir_pass_remove(pass, inst, SKD_IR_NONE);
	} else {
		const SKDIRValue negated =
			skd_ir_edit_insert(editor, block, at, SKD_IR_INEG, type, &operands[1], 1);
		operands[1] = skd_ir_value(negated);
		skd_lower_rebuild(pass, slot, SKD_IR_ATOMICIADD, operands, 4);
	}
}

SKD_LOWER_EACH(atomic)

void skd_lower_atomic(SKDIRModule* module, SKDLowerFlags flags, SKDContext* ctx) {
	SKDLower atomic;
	SKDUint64 wants[SKD_IR_OPCODE_WORDS] = { 0 };
	skd_memory_fill(&atomic, 0, sizeof atomic);
	atomic.flags = flags;
	skd_ir_opcodes_add(wants, SKD_IR_ATOMICLOAD, SKD_IR_ATOMICSTORE);
	skd_ir_opcodes_add(wants, SKD_IR_ATOMICISUB, SKD_IR_ATOMICISUB);
	skd_ir_pass_apply(&atomic.pass, module, ctx, skd_lower_atomic_function, wants, true);
}
