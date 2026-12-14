#include "skd_gen.h"
#include "skd_context.h"
#include "skd_type.h"

typedef struct SKDLowerDemote SKDLowerDemote;

struct SKDLowerDemote {
	SKDIRPass         pass;
	SKDBitset         reached;
	SKDVec(SKDIRSlot) out;
	const SKDType*    flag_type;
	SKDIROperand      flag;
	SKDUint16         source;
	SKDUint16         bits;
	SKDBool           kill;
	SKDBool           guards;
	SKDBool           root;
};

static SKDBool skd_lower_demote_needs(const SKDLowerDemote* demote, SKDLength index) {
	return skd_bitset_test(&demote->reached, index) && (demote->pass.effects[index] & demote->bits);
}

static SKDIROperand skd_lower_demote_truth(SKDBool value) {
	return skd_ir_literal_of(&SKD_TYPE_B32, value);
}

static SKDIROperand skd_lower_demote_flag(SKDLowerDemote* demote) {
	if (!skd_ir_is_none(demote->flag)) {
		return demote->flag;
	}
	SKDIREditor* const editor = &demote->pass.editor;
	SKDIRBlock* const body = skd_ir_body(demote->pass.function);
	const SKDLowerPlace start = { body, 0 };
	const SKDIRValue local = skd_lower_alloca(&demote->pass, start, &SKD_TYPE_B32);
	const SKDIROperand stored[2] = { skd_ir_value(local), skd_lower_demote_truth(false) };
	const SKDLength at = skd_ir_count_allocas(body);
	skd_ir_edit_build(editor, body, at, SKD_IR_STORE, SKD_NULLPTR, 0, stored, 2, SKD_NULLPTR);
	demote->flag = skd_ir_value(local);
	return demote->flag;
}

static SKDIRSlot skd_lower_demote_new_nullary(SKDLowerDemote* demote, SKDIROpcode opcode,
                                              SKDLocation location)
{
	return skd_ir_pass_new_inst(&demote->pass, opcode, 0, 0, SKD_NULLPTR, 0, location);
}

static SKDIRSlot skd_lower_demote_set(SKDLowerDemote* demote, SKDLocation location) {
	const SKDIROperand stored[2] = { skd_lower_demote_flag(demote), skd_lower_demote_truth(true) };
	return skd_ir_pass_new_inst(&demote->pass, SKD_IR_STORE, 0, 0, stored, 2, location);
}

static void skd_lower_demote_branch(SKDLowerDemote* demote, const SKDIRBlock* block,
                                    const SKDIRSlot* set, SKDLength n_set, const SKDIRSlot* clear,
                                    SKDLength n_clear)
{
	SKDIRPass* const pass = &demote->pass;
	SKDContext* const ctx = pass->ctx;
	const SKDLocation location = set->location;
	const SKDIROperand flag = skd_lower_demote_flag(demote);
	const SKDIRSlot load =
		skd_ir_pass_new_value(pass, SKD_IR_LOAD, &SKD_TYPE_B32, &flag, 1, location);
	const SKDUint32 yes = skd_ir_pass_new_arm(pass, block->fast, set, n_set);
	const SKDUint32 no = skd_ir_pass_new_arm(pass, block->fast, clear, n_clear);
	const SKDIROperand loaded = skd_ir_value(skd_ir_result(load.inst));
	const SKDIROperand arms[3] = { loaded, skd_ir_literal(yes), skd_ir_literal(no) };
	skd_vec_push(ctx, demote->out, load);
	const SKDIRSlot branch =
		skd_ir_pass_new_inst(pass, SKD_IR_IF, SKD_IR_SCOPE_THREAD, 0, arms, 3, location);
	skd_vec_push(ctx, demote->out, branch);
	pass->changed++;
}

static void skd_lower_demote_call(SKDLowerDemote* demote, SKDIRSlot* slot) {
	const SKDIROperand flag = skd_lower_demote_flag(demote);
	skd_lower_add_args(&demote->pass, slot, &flag, 1);
}

static void skd_lower_demote_helper(SKDLowerDemote* demote, SKDIRSlot* slot) {
	SKDIRPass* const pass = &demote->pass;
	SKDContext* const ctx = pass->ctx;
	const SKDLocation location = slot->location;
	const SKDIROperand flag = skd_lower_demote_flag(demote);
	const SKDIRSlot helper =
		skd_ir_pass_new_value(pass, SKD_IR_ISHELPERLANE, &SKD_TYPE_B32, SKD_NULLPTR, 0, location);
	const SKDIRSlot load =
		skd_ir_pass_new_value(pass, SKD_IR_LOAD, &SKD_TYPE_B32, &flag, 1, location);
	const SKDIROperand either[2] = {
		skd_ir_value(skd_ir_result(helper.inst)), skd_ir_value(skd_ir_result(load.inst))
	};
	skd_vec_push(ctx, demote->out, helper);
	skd_vec_push(ctx, demote->out, load);
	skd_lower_rebuild(pass, slot, SKD_IR_LOR, either, 2);
}

static SKDBool skd_lower_demote_is_write(const SKDLowerDemote* demote, const SKDIRInst* inst) {
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	if (opcode != SKD_IR_STORE) {
		return opcode == SKD_IR_IMGSTORE;
	}
	const SKDType* const target = skd_ir_edit_operand_type(&demote->pass.editor, inst, 0);
	return !skd_type_in(target, SKD_SPACE_THREAD);
}

static void skd_lower_demote_inst(SKDLowerDemote* demote, const SKDIRBlock* block, SKDIRSlot slot) {
	SKDIRPass* const pass = &demote->pass;
	const SKDIROpcode opcode = skd_ir_opcode(slot.inst);
	const SKDLocation location = slot.location;
	if (opcode == SKD_IR_DEMOTE && demote->guards) {
		slot = skd_lower_demote_set(demote, location);
		pass->changed++;
	} else if (opcode == SKD_IR_CALL && skd_lower_demote_needs(demote, skd_ir_index(slot.inst, 0))) {
		skd_lower_demote_call(demote, &slot);
	} else if (opcode == SKD_IR_ISHELPERLANE && demote->guards) {
		skd_lower_demote_helper(demote, &slot);
	} else if (opcode == SKD_IR_RETURN && demote->root) {
		const SKDIRSlot kill = skd_lower_demote_new_nullary(demote, SKD_IR_KILL, location);
		const SKDIRSlot yield = skd_lower_demote_new_nullary(demote, SKD_IR_YIELD, location);
		skd_lower_demote_branch(demote, block, &kill, 1, &yield, 1);
	} else if (demote->guards && skd_lower_demote_is_write(demote, slot.inst)) {
		const SKDIRSlot skip = skd_lower_demote_new_nullary(demote, SKD_IR_YIELD, location);
		const SKDIRSlot arm[2] = { slot, skd_lower_demote_new_nullary(demote, SKD_IR_YIELD, location) };
		skd_lower_demote_branch(demote, block, &skip, 1, arm, 2);
		return;
	}
	skd_vec_push(pass->ctx, demote->out, slot);
}

// Make undefined results and a return out of the function, and give their count.
static SKDIRSlot* skd_lower_kill_leave(SKDLowerDemote* demote, SKDLocation location,
                                       SKDLength* n_leave)
{
	SKDIRPass* const pass = &demote->pass;
	const SKDTypes parts = skd_type_results(pass->function->symbol.type);
	const SKDLength n_values = skd_slice_length(parts);
	SKDIROperand* const values = skd_alloca_array(&pass->stack, SKDIROperand, n_values);
	SKDIRSlot* const list = skd_alloca_array(&pass->stack, SKDIRSlot, n_values + 1);
	for (SKDLength i = 0; i < n_values; i++) {
		const SKDType* const part = skd_slice_load(parts, i);
		list[i] = skd_ir_pass_new_value(pass, SKD_IR_UNDEF, part, SKD_NULLPTR, 0, location);
		values[i] = skd_ir_value(skd_ir_result(list[i].inst));
	}
	list[n_values] = skd_ir_pass_new_inst(pass, SKD_IR_RETURN, 0, 0, values, n_values, location);
	*n_leave = n_values + 1;
	return list;
}

static void skd_lower_kill_inst(SKDLowerDemote* demote, const SKDIRBlock* block, SKDIRSlot slot) {
	SKDContext* const ctx = demote->pass.ctx;
	SKDIRPass* const pass = &demote->pass;
	const SKDIROpcode opcode = skd_ir_opcode(slot.inst);
	SKDLength n_leave = 0;
	if (opcode == SKD_IR_KILL && demote->guards) {
		const SKDIRSlot* const leave = skd_lower_kill_leave(demote, slot.location, &n_leave);
		const SKDIRSlot lowered = skd_lower_demote_new_nullary(demote, SKD_IR_DEMOTE, slot.location);
		skd_vec_push(ctx, demote->out, lowered);
		if (!demote->root) {
			skd_vec_push(ctx, demote->out, skd_lower_demote_set(demote, slot.location));
		}
		for (SKDLength i = 0; i < n_leave; i++) {
			skd_vec_push(ctx, demote->out, leave[i]);
		}
		pass->changed++;
	} else if (opcode == SKD_IR_CALL && skd_lower_demote_needs(demote, skd_ir_index(slot.inst, 0))) {
		const SKDIRSlot* const leave = skd_lower_kill_leave(demote, slot.location, &n_leave);
		const SKDIRSlot yield = skd_lower_demote_new_nullary(demote, SKD_IR_YIELD, slot.location);
		skd_lower_demote_call(demote, &slot);
		skd_vec_push(ctx, demote->out, slot);
		skd_lower_demote_branch(demote, block, leave, n_leave, &yield, 1);
	} else {
		skd_vec_push(ctx, demote->out, slot);
	}
}

static void skd_lower_demote_function(SKDIRPass* pass) {
	SKDContext* const ctx = pass->ctx;
	SKDLowerDemote* const demote = (SKDLowerDemote*)pass;
	SKDIRFunction* const fn = pass->function;
	const SKDBool entry = fn->stage != SKD_IR_STAGE_NONE;
	demote->guards = skd_lower_demote_needs(demote, pass->function_id);
	demote->root = demote->guards && entry;
	demote->flag = SKD_IR_NONE;
	if (demote->guards && !entry) {
		demote->flag = skd_ir_value(skd_ir_pass_add_params(pass, &demote->flag_type, 1));
	}
	for skd_slice_each(SKDIRBlock* const, block, fn->blocks) {
		const SKDLength before = pass->changed;
		demote->out = skd_acquire_scratch_vec(ctx, SKDIRSlot, skd_slice_length((*block)->insts));
		for skd_slice_each(const SKDIRSlot, elem, (*block)->insts) {
			if (demote->kill) {
				skd_lower_kill_inst(demote, *block, *elem);
			} else {
				skd_lower_demote_inst(demote, *block, *elem);
			}
		}
		skd_ir_pass_store(pass, *block, demote->out, pass->changed != before);
	}
}

static void skd_lower_demote_run(SKDIRModule* module, SKDContext* ctx, SKDBool kill) {
	const SKDIRFunctions functions = module->functions;
	const SKDLength n_functions = skd_slice_length(functions);
	SKDLowerDemote demote;
	skd_memory_fill(&demote, 0, sizeof demote);
	if (kill) {
		demote.source = SKD_IR_PASS_EFFECT_KILLS;
		demote.bits = SKD_IR_PASS_EFFECT_KILLS;
	} else {
		demote.source = SKD_IR_PASS_EFFECT_DEMOTES;
		demote.bits = demote.source | SKD_IR_PASS_EFFECT_WRITES | SKD_IR_PASS_EFFECT_HELPER;
	}
	demote.kill = kill;
	skd_ir_pass_init(&demote.pass, module, ctx);
	demote.pass.concrete = true;
	if (skd_ir_pass_effects(&demote.pass) & demote.source) {
		demote.flag_type = skd_lower_intern_reference(&demote.pass, &SKD_TYPE_B32, SKD_SPACE_THREAD);
		skd_bitset_init(ctx, &demote.reached, &demote.pass.stack.arena->allocator, n_functions);
		for (SKDLength i = 0; i < n_functions; i++) {
			if (skd_slice_load(functions, i)->stage == SKD_IR_STAGE_FRAGMENT
			 && (demote.pass.effects[i] & demote.source))
			{
				skd_bitset_mark(&demote.reached, i);
			}
		}
		skd_ir_reach(module, &demote.reached, SKD_NULLPTR, ctx);
		skd_ir_pass_run(&demote.pass, skd_lower_demote_function);
	}
	skd_ir_pass_fini(&demote.pass);
}

void skd_lower_demote(SKDIRModule* module, SKDLowerFlags flags, SKDContext* ctx) {
	(void)flags;
	skd_lower_demote_run(module, ctx, false);
}

void skd_lower_kill(SKDIRModule* module, SKDLowerFlags flags, SKDContext* ctx) {
	(void)flags;
	skd_lower_demote_run(module, ctx, true);
}
