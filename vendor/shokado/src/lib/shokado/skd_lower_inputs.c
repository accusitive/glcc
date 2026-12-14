#include "skd_gen.h"
#include "skd_context.h"
#include "skd_type.h"

typedef struct SKDLowerInputs SKDLowerInputs;

struct SKDLowerInputs {
	SKDIRPass       pass;
	SKDLowerFlags   flags;
	const SKDType** types; // of each function before its zero-sized parameters go, backed by the stack of the pass
};

static SKDBool skd_lower_inputs_is_empty(const SKDType* type) {
	const SKDType* const pointee = skd_type_nonref(type);
	return pointee->kind == SKD_TYPE_KIND_STRUCT && !skd_type_has_data(pointee);
}

// call f, a, e, b -> call f, a, b for parameters e of structs with no data
static void skd_lower_inputs_call(SKDLowerInputs* inputs, SKDIRSlot* slot) {
	const SKDIRInst* const inst = slot->inst;
	const SKDTypes params = skd_type_params(inputs->types[skd_ir_index(inst, 0)]);
	SKDIROperand* const operands =
		skd_alloca_array(&inputs->pass.stack, SKDIROperand, 1 + skd_slice_length(params));
	SKDUint32 n_operands = 1;
	operands[0] = skd_ir_operand(inst, 0);
	for skd_slice_enumerate(i, params) {
		operands[n_operands] = skd_ir_operand(inst, i + 1);
		n_operands += !skd_lower_inputs_is_empty(skd_slice_load(params, i));
	}
	if (n_operands != 1 + skd_slice_length(params)) {
		skd_lower_rebuild(&inputs->pass, slot, SKD_IR_CALL, operands, n_operands);
	}
}

static void skd_lower_inputs_values(SKDLowerInputs* inputs, SKDIRSlot* slot) {
	SKDIRPass* const pass = &inputs->pass;
	SKDIRInst* const inst = slot->inst;
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDType* const type = opcode == SKD_IR_STORE
		? skd_ir_edit_operand_type(&pass->editor, inst, 0)
		: skd_ir_edit_type(&pass->editor, skd_ir_result(inst));
	if (opcode == SKD_IR_CALL) {
		skd_lower_inputs_call(inputs, slot);
	} else if (skd_lower_inputs_is_empty(type)) {
		skd_ir_inst_erase(pass->module, pass->function, inst);
		skd_ir_inst_nop(inst);
		pass->changed++;
	}
}

// Native for: GLSL, SPIR-V, AIR. Lowered for: DXIL
// input point_coord -> (0.5, 0.5)
static void skd_lower_inputs_point(SKDIRPass* pass, SKDIRSlot* slot) {
	const SKDIROperand half = skd_ir_literal_of(&SKD_TYPE_F32, 0x3f000000);
	const SKDIROperand lanes[2] = { half, half };
	skd_lower_rebuild(pass, slot, SKD_IR_CONSTRUCT, lanes, 2);
}

static void skd_lower_inputs_visit(SKDIRPass* pass, SKDIRBlock* block, SKDLength at) {
	SKDLowerInputs* const inputs = (SKDLowerInputs*)pass;
	SKDIRSlot* const slot = skd_slice_addr(block->insts, at);
	if (inputs->types) {
		skd_lower_inputs_values(inputs, slot);
	}
	if (skd_ir_opcode(slot->inst) != SKD_IR_INPUT) {
		return;
	}
	const SKDUint32 context = skd_ir_index(slot->inst, 0);
	const SKDLowerFlags flags = inputs->flags;
	SKDIROperand reads[2];
	if (context == SKD_IR_CONTEXT_POINTCOORD && skd_lower_has(flags, SKD_LOWER_BIT_POINTCOORD)) {
		skd_lower_inputs_point(pass, slot);
		return;
	} else if (context == SKD_IR_CONTEXT_VERTEXID && skd_lower_has(flags, SKD_LOWER_BIT_BASEVERTEX)) {
		reads[0] = skd_ir_literal(SKD_IR_CONTEXT_DRAWVERTEXID);
		reads[1] = skd_ir_literal(SKD_IR_CONTEXT_BASEVERTEX);
	} else if (context == SKD_IR_CONTEXT_INSTANCEID
	        && skd_lower_has(flags, SKD_LOWER_BIT_BASEINSTANCE))
	{
		reads[0] = skd_ir_literal(SKD_IR_CONTEXT_DRAWINSTANCEID);
		reads[1] = skd_ir_literal(SKD_IR_CONTEXT_BASEINSTANCE);
	} else {
		return;
	}
	SKDIREditor* const editor = &pass->editor;
	const SKDType* const type = skd_ir_edit_type(editor, skd_ir_result(slot->inst));
	const SKDIRValue draw = skd_ir_edit_insert(editor, block, at, SKD_IR_INPUT, type, &reads[0], 1);
	const SKDIRValue base = skd_ir_edit_insert(editor, block, at, SKD_IR_INPUT, type, &reads[1], 1);
	const SKDIROperand sum[2] = { skd_ir_value(draw), skd_ir_value(base) };
	skd_lower_rebuild(pass, slot, SKD_IR_IADD, sum, 2);
}

SKD_LOWER_EACH(inputs)

// fn f(a, e, b) -> fn f(a, b) for a parameter e of a struct with no data
static void skd_lower_inputs_signature(SKDLowerInputs* inputs, SKDIRFunction* fn) {
	SKDIRPass* const pass = &inputs->pass;
	SKDContext* const ctx = pass->ctx;
	const SKDTypeSig* const signature = skd_type_as_sig(fn->symbol.type);
	const SKDTypes params = skd_type_params(signature);
	const SKDLength arity = skd_slice_length(params);
	const SKDLength n_args = skd_slice_length(fn->args);
	const SKDType** const kept_params = skd_alloca_array(&pass->stack, const SKDType*, arity);
	SKDIRValue* const args =
		SKD_ALLOC_ARRAY(ctx, &pass->module->arena.allocator, SKDIRValue, n_args + 1, true);
	const SKDBool defined = n_args == arity;
	const SKDLength first = skd_type_contexts_first(signature);
	SKDLength n_params = 0;
	SKDLength n_contexts = 0;
	for skd_slice_enumerate(i, params) {
		const SKDType* const param = skd_slice_load(params, i);
		kept_params[n_params] = param;
		if (defined) {
			args[n_params] = skd_slice_load(fn->args, i);
		}
		const SKDBool kept = !skd_lower_inputs_is_empty(param);
		n_params += kept;
		n_contexts += kept && i >= first;
	}
	if (n_params == arity) {
		return;
	}
	fn->method = fn->method && !skd_lower_inputs_is_empty(skd_slice_load(params, 0));
	const SKDSigSpec spec = {
		signature->result, skd_agg(SKDTypes){ kept_params, n_params }, skd_type_generics(signature),
		signature->consts, signature->implicits, (SKDUint8)n_contexts, skd_type_is_const_fn(signature)
	};
	skd_type_make_sig(&pass->module->types, ctx, &spec, &fn->symbol.type);
	fn->args = skd_agg(SKDIRValues){ args, defined ? n_params : n_args };
}

void skd_lower_inputs(SKDIRModule* module, SKDLowerFlags flags, SKDContext* ctx) {
	SKDLowerInputs inputs;
	const SKDIRFunctions functions = module->functions;
	skd_memory_fill(&inputs, 0, sizeof inputs);
	inputs.flags = flags;
	skd_ir_pass_init(&inputs.pass, module, ctx);
	inputs.pass.concrete = true;
	if (skd_lower_has(flags, SKD_LOWER_BIT_ZEROSIZE)) {
		const SKDLength n_functions = skd_slice_length(functions);
		inputs.types = skd_alloca_array(&inputs.pass.stack, const SKDType*, n_functions + 1);
		for skd_slice_enumerate(i, functions) {
			SKDIRFunction* const fn = skd_slice_load(functions, i);
			inputs.types[i] = fn->symbol.type;
			if (fn->stage == SKD_IR_STAGE_NONE) {
				skd_lower_inputs_signature(&inputs, fn);
			}
		}
	}
	skd_ir_pass_run(&inputs.pass, skd_lower_inputs_function);
	skd_ir_pass_fini(&inputs.pass);
}
