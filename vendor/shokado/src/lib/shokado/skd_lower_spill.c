#include "skd_gen.h"
#include "skd_type.h"

// Lowering of run-time indices into array and matrix values. A run-time index into a value is not
// allowed in SPIR-V and LLVM and needs a pointer. The value is stored into a local made at the
// start of the function and indexed through memory instead. Literal indices out of range are
// treated as run-time indices. Since both have a dynamic extract and insert for vector lanes,
// vectors are left as values.
//
//   extract a, i   -> store t, a
//                     load (access t, i)
//   insert a, v, i -> store t, a
//                     store (access t, i), v
//                     load t

static void skd_lower_spill_visit(SKDIRPass* pass, SKDIRBlock* block, SKDLength at) {
	SKDIREditor* const editor = &pass->editor;
	SKDIRSlot* const slot = skd_slice_addr(block->insts, at);
	const SKDIRInst* const inst = slot->inst;
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	if (opcode != SKD_IR_EXTRACT && opcode != SKD_IR_INSERT) {
		return;
	}
	const SKDLength last = opcode == SKD_IR_INSERT ? 2 : 1;
	const SKDType* const aggregate = skd_ir_edit_operand_type(editor, inst, 0);
	if (aggregate->kind == SKD_TYPE_KIND_VECTOR || skd_ir_is_constant(pass->function, inst, last)) {
		return;
	}
	const SKDType* const elem = skd_type_member(aggregate, 0);
	SKDIRBlock* const body = skd_ir_body(pass->function);
	const SKDLowerPlace start = { body, 0 };
	const SKDIRValue local = skd_lower_alloca(pass, start, aggregate);
	SKDIROperand stored[2] = { skd_ir_value(local), skd_ir_operand(inst, 0) };
	const SKDIROperand step[2] = { skd_ir_value(local), skd_ir_operand(inst, last) };
	skd_ir_edit_build(editor, block, at, SKD_IR_STORE, SKD_NULLPTR, 0, stored, 2, SKD_NULLPTR);
	const SKDType* const inner = skd_lower_intern_reference(pass, elem, SKD_SPACE_THREAD);
	stored[0] = skd_ir_value(skd_ir_edit_insert(editor, block, at, SKD_IR_ACCESS, inner, step, 2));
	if (opcode == SKD_IR_INSERT) {
		stored[1] = skd_ir_operand(inst, 1);
		skd_ir_edit_build(editor, block, at, SKD_IR_STORE, SKD_NULLPTR, 0, stored, 2, SKD_NULLPTR);
		stored[0] = skd_ir_value(local);
	}
	skd_lower_rebuild(pass, slot, SKD_IR_LOAD, stored, 1);
}

SKD_LOWER_EACH(spill)

void skd_lower_spill(SKDIRModule* module, SKDLowerFlags flags, SKDContext* ctx) {
	(void)flags;
	SKDIRPass pass;
	skd_ir_pass_apply(&pass, module, ctx, skd_lower_spill_function, SKD_NULLPTR, true);
}
