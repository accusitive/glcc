#include "skd_opt.h"
#include "skd_system.h"
#include "skd_context.h"
#include "skd_type.h"
#include "skd_ir.h"
#include "skd_opt_pass.h"

// Check whether 'inst' can run when its arm is not taken. It cannot have effects or convergence, or
// do anything SPIR-V leaves undefined, such as dividing an integer by zero or -1, converting a
// float that does not fit an integer, or indexing outside an array.
static SKDBool skd_opt_ifconv_speculates(const SKDIRPass* pass, const SKDIRInst* inst) {
	const SKDIRFunction* const fn = pass->function;
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDIRValues operands = skd_ir_operands(inst);
	SKDScalarType from;
	SKDScalarType to;
	if (skd_ir_effect(inst) != SKD_IR_EFFECT_PURE || opcode == SKD_IR_IMGLOAD) {
		return false;
	}
	switch (opcode) {
	// Check whether a pointer can be read on a path that didn't ask for it. Every step has to be at a
	// constant index and none into an array of unknown length.
	case SKD_IR_LOAD: {
		const SKDIRInst* source = skd_ir_value_def(fn, *skd_slice_data(operands));
		while (source && skd_ir_opcode(source) == SKD_IR_ACCESS) {
			const SKDIRValue base = skd_ir_index(source, 0);
			const SKDType* const type = skd_type_nonref(skd_ir_value_type(fn, base));
			if (!skd_ir_is_constant(fn, source, 1) || skd_type_is_unsized(type)) {
				return false;
			}
			source = skd_ir_value_def(fn, base);
		}
		return true;
	}
	case SKD_IR_ACCESS: return skd_ir_is_constant(fn, inst, 1);
	case SKD_IR_EXTRACT: case SKD_IR_INSERT:
		return skd_ir_is_constant(fn, inst, skd_slice_length(operands) - 1)
		    || skd_ir_operand_type(pass->module, fn, inst, 0)->kind == SKD_TYPE_KIND_VECTOR;
	case SKD_IR_IDIV: case SKD_IR_IREM: case SKD_IR_UDIV: case SKD_IR_UREM:
		return skd_ir_is_literal_at(inst, 1) && skd_slice_load(operands, 1) != 0
		    && (opcode == SKD_IR_UDIV || opcode == SKD_IR_UREM
		     || (SKDSint32)skd_slice_load(operands, 1) != -1);
	case SKD_IR_PICK_CONST:
		return skd_slice_load(operands, 0) != SKD_OPERATOR_DIV
		    && skd_slice_load(operands, 0) != SKD_OPERATOR_MOD;
	case SKD_IR_CONVERT:
		return !skd_type_lane(skd_ir_operand_type(pass->module, fn, inst, 1), &from)
		    || !skd_type_lane(skd_ir_value_type(fn, skd_ir_result(inst)), &to)
		    || from.kind != SKD_SCALAR_KIND_FLOAT || to.kind == SKD_SCALAR_KIND_FLOAT;
	default: return true;
	}
}

static SKDBool skd_opt_ifconv_is_convertible(const SKDIRPass* pass, const SKDIRBlock* block,
                                             const SKDIRInst* inst, const SKDIRSlot* phis,
                                             SKDLength n_phis)
{
	const SKDIRFunction* const fn = pass->function;
	SKDLength n_moved = 0;
	if (skd_ir_opcode(inst) != SKD_IR_IF || n_phis == 0) {
		return false;
	}
	for (SKDLength i = 0; i < n_phis; i++) {
		if (!skd_type_is_lane(skd_ir_value_type(fn, skd_ir_result(phis[i].inst)))) {
			return false;
		}
	}
	for (SKDLength i = 0; i < 2; i++) {
		const SKDIRBlock* const arm = skd_ir_block(fn, inst, i);
		const SKDIRInst* const tail = skd_ir_block_tail(arm);
		if (arm->fast != block->fast || skd_ir_opcode(tail) != SKD_IR_YIELD) {
			return false;
		}
		n_moved += skd_slice_length(arm->insts) - 1;
	}
	if (n_moved > SKD_OPT_IFCONV_LIMIT) {
		return false;
	}
	for (SKDLength i = 0; i < 2; i++) {
		const SKDIRBlock* const arm = skd_ir_block(fn, inst, i);
		for (SKDLength n = skd_slice_length(arm->insts) - 1, j = 0; j < n; j++) {
			if (!skd_opt_ifconv_speculates(pass, skd_slice_addr(arm->insts, j)->inst)) {
				return false;
			}
		}
	}
	return true;
}

static void skd_opt_ifconv_insts(SKDIRPass* pass, SKDIRBlock* block) {
	SKDContext* const ctx = pass->ctx;
	const SKDIRSlot* const list = skd_slice_data(block->insts);
	SKDBool converted = false;
	const SKDLength n_insts = skd_slice_length(block->insts);
	SKDVec(SKDIRSlot) out = skd_acquire_scratch_vec(ctx, SKDIRSlot, n_insts);
	for (SKDLength i = 0; i < n_insts; i++) {
		const SKDIRInst* const inst = list[i].inst;
		const SKDBool branch = skd_ir_opcode(inst) == SKD_IR_IF;
		const SKDLength n_phis = branch ? skd_ir_count_phis(block, i + 1) : 0;
		for (SKDUint32 m = skd_ir_opcode_blocks(skd_ir_opcode(inst)), j = 0; j < m; j++) {
			skd_ir_pass_each_block(pass, skd_ir_block(pass->function, inst, j), skd_opt_ifconv_insts);
		}
		if (!skd_opt_ifconv_is_convertible(pass, block, inst, list + i + 1, n_phis)) {
			skd_vec_push(ctx, out, list[i]);
			continue;
		}
		// if c { A; yield } else { B; yield }; v = phi(a, b) -> A; B; v = select c, a, b
		for (SKDLength k = 0; k < 2; k++) {
			const SKDIRInsts insts = skd_ir_block(pass->function, inst, k)->insts;
			for (SKDLength m = skd_slice_length(insts) - 1, j = 0; j < m; j++) {
				skd_vec_push(ctx, out, skd_slice_load(insts, j));
			}
		}
		for (SKDLength k = 0; k < n_phis; k++) {
			const SKDIRSlot phi = list[i + 1 + k];
			const SKDIRValue result = skd_ir_result(phi.inst);
			const SKDIROperand operands[3] = {
				skd_ir_operand(inst, 0), skd_ir_operand(phi.inst, 0), skd_ir_operand(phi.inst, 1)
			};
			const SKDIRSlot select =
				skd_ir_pass_new_inst(pass, SKD_IR_SELECT, 0, result, operands, 3, phi.location);
			skd_vec_push(ctx, out, select);
			skd_slice_addr(pass->function->values, result)->def = select.inst;
		}
		pass->changed++;
		converted = true;
		i += n_phis;
	}
	skd_ir_pass_store(pass, block, out, converted);
}

static void skd_opt_ifconv_function(SKDIRPass* pass) {
	skd_ir_pass_each_block(pass, skd_ir_body(pass->function), skd_opt_ifconv_insts);
}

void skd_opt_ifconv(SKDIRModule* module, SKDLength* converted, SKDContext* ctx) {
	SKDIRPass pass;
	*converted += skd_ir_pass_apply(&pass, module, ctx, skd_opt_ifconv_function, SKD_NULLPTR, false);
}
