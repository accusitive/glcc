#include "skd_ir_pass.h"
#include "skd_context.h"
#include "skd_system.h"
#include "skd_ir_eval.h"

void skd_ir_pass_init(SKDIRPass* pass, SKDIRModule* module, SKDContext* ctx) {
	skd_memory_fill(pass, 0, sizeof *pass);
	pass->module = module;
	pass->ctx = ctx;
	skd_ir_editor_init(&pass->editor, module, ctx);
	pass->stack.ctx = ctx;
	pass->stack.arena = skd_acquire_scratch(ctx);
}

void skd_ir_pass_fini(SKDIRPass* pass) {
	skd_release_scratch(pass->ctx, pass->stack.arena);
	skd_ir_editor_fini(&pass->editor);
}

static void skd_ir_pass_rewrite_block(const SKDIRPass* pass, SKDIRBlock* block, SKDLength* folded,
                                      SKDBitset* read)
{
	for (; block; block = skd_ir_next(pass->function, block)) {
		for skd_slice_each(SKDIRSlot, elem, block->insts) {
			const SKDIRInst* const inst = elem->inst;
			const SKDBool live = skd_ir_opcode(inst) != SKD_IR_NOP;
			skd_ir_pass_rewrite(pass, elem);
			*folded += live && skd_ir_opcode(elem->inst) == SKD_IR_NOP;
			for skd_slice_enumerate(i, skd_ir_operands(elem->inst)) {
				if (read && !skd_ir_is_literal_at(elem->inst, i)) {
					skd_bitset_mark(read, skd_ir_index(elem->inst, i));
				}
			}
			for (SKDUint32 m = skd_ir_opcode_blocks(skd_ir_opcode(inst)), j = 0; j < m; j++) {
				skd_ir_pass_rewrite_block(pass, skd_ir_block(pass->function, inst, j), folded, read);
			}
		}
	}
}

// Nops are dropped, and so are undefs nothing reads when read is given.
static void skd_ir_pass_tidy(const SKDIRPass* pass, const SKDBitset* read, SKDIRBlock* block) {
	for (; block; block = skd_ir_next(pass->function, block)) {
		SKDLength n_insts = 0;
		for skd_slice_each(const SKDIRSlot, elem, block->insts) {
			const SKDIRInst* const inst = elem->inst;
			const SKDIROpcode opcode = skd_ir_opcode(inst);
			if (opcode == SKD_IR_NOP
			 || (read && opcode == SKD_IR_UNDEF && !skd_bitset_test(read, skd_ir_result(inst))))
			{
				skd_ir_inst_erase(pass->module, pass->function, inst);
				continue;
			}
			for (SKDUint32 m = skd_ir_opcode_blocks(opcode), j = 0; j < m; j++) {
				skd_ir_pass_tidy(pass, read, skd_ir_block(pass->function, inst, j));
			}
			skd_slice_store(block->insts, n_insts++, *elem);
		}
		block->insts = skd_agg(SKDIRInsts){ skd_slice_data(block->insts), n_insts };
	}
}

// Walk the function, then put in the edits of the walk and rewrite every instruction with the
// replacements. Instructions whose operands are all literals are folded in the rewrite. A folded
// value can be read by PHIs rewritten before it, which another rewrite catches. Everything after
// the walk is skipped when no edits were counted during it.
void skd_ir_pass_run_function(SKDIRPass* pass, SKDIRFunction* function, SKDIRPassWalk walk) {
	SKDContext* const ctx = pass->ctx;
	SKDIRBlock* const body = skd_ir_body(function);
	const SKDLength changed = pass->changed;
	SKDLength folded = 1;
	SKDBitset read;
	pass->function = function;
	pass->values = skd_slice_length(function->values);
	pass->drop_undefs = false;
	pass->sites = SKD_NULLPTR;
	skd_ir_edit_begin(&pass->editor, function);
	pass->scratch = skd_acquire_scratch(ctx);
	pass->replace = skd_acquire_scratch_vec(ctx, SKDIROperand, pass->values);
	skd_vec_resize(ctx, pass->replace, pass->values);
	walk(pass);
	skd_ir_edit_end(&pass->editor);
	if (pass->changed == changed) {
		goto cleanup;
	}
	skd_ir_edited(pass->module, function);
	pass->values = skd_slice_length(function->values);
	skd_vec_resize(ctx, pass->replace, pass->values);
	if (pass->drop_undefs) {
		skd_bitset_init(ctx, &read, &pass->scratch->allocator, pass->values);
	}
	while (folded != 0) {
		folded = 0;
		if (pass->drop_undefs) {
			skd_bitset_clear_range(&read, 0, read.size);
		}
		skd_ir_pass_rewrite_block(pass, body, &folded, pass->drop_undefs ? &read : SKD_NULLPTR);
	}
	skd_ir_pass_tidy(pass, pass->drop_undefs ? &read : SKD_NULLPTR, body);
	skd_ir_compact(ctx, function, &pass->scratch->allocator);
cleanup:
	skd_release_scratch_vec(ctx, pass->replace);
	skd_release_scratch(ctx, pass->scratch);
}

SKDIRSite* skd_ir_pass_sites(SKDIRPass* pass) {
	const SKDIRFunction* const fn = pass->function;
	if (pass->sites) {
		return pass->sites;
	}
	pass->sites = SKD_ALLOC_ARRAY(pass->ctx, &pass->scratch->allocator, SKDIRSite, pass->values + 1,
		true);
	for skd_slice_each(const SKDIRValue, arg, fn->args) {
		pass->sites[*arg].block = skd_ir_body(fn);
	}
	for skd_slice_each(SKDIRBlock* const, block, fn->blocks) {
		for skd_slice_enumerate(at, (*block)->insts) {
			const SKDIRInst* const inst = skd_slice_addr((*block)->insts, at)->inst;
			const SKDIRValue result = skd_ir_result(inst);
			for skd_slice_enumerate(i, skd_ir_operands(inst)) {
				const SKDIRValue value = skd_ir_is_literal_at(inst, i) ? 0 : skd_ir_index(inst, i);
				pass->sites[value].uses += value != 0 && value < pass->values;
			}
			for (SKDUint32 n = skd_ir_pass_results(pass, inst), j = 0; j < n; j++) {
				pass->sites[result + j].block = *block;
				pass->sites[result + j].index = at;
			}
		}
	}
	return pass->sites;
}

void skd_ir_pass_run(SKDIRPass* pass, SKDIRPassWalk walk) {
	const SKDIRFunctions lists[2] = { pass->module->functions, pass->module->templates };
	for (SKDLength n = pass->concrete ? 1 : 2, i = 0; i < n; i++) {
		for (SKDLength m = skd_slice_length(lists[i]), id = 0; id < m; id++) {
			SKDIRFunction* const fn = skd_slice_load(lists[i], id);
			const SKDBool wanted = !pass->wants
			                    || skd_ir_opcodes_meet(pass->wants,
			                           skd_ir_summary(pass->module, fn, pass->ctx)->opcodes);
			pass->function_id = id;
			if (skd_ir_body(fn) && wanted) {
				skd_ir_pass_run_function(pass, fn, walk);
			}
		}
	}
}

void skd_ir_pass_each_block(SKDIRPass* pass, SKDIRBlock* block, SKDIRPassVisit visit) {
	for (; block; block = skd_ir_next(pass->function, block)) {
		visit(pass, block);
	}
}

void skd_ir_pass_each(SKDIRPass* pass,
                      void (*visit)(SKDIRPass* pass, SKDIRBlock* block, SKDLength at))
{
	const SKDIRFunction* const fn = pass->function;
	for skd_slice_each(SKDIRBlock* const, block, fn->blocks) {
		for (SKDLength at = 0; at < skd_slice_length((*block)->insts); at++) {
			visit(pass, *block, at);
		}
	}
}

SKDIRSlot skd_ir_pass_new_inst(SKDIRPass* pass, SKDUint32 opcode, SKDUint32 flags,
                               SKDIRValue result, const SKDIROperand* operands, SKDUint32 count,
                               SKDLocation location)
{
	SKDIRInst* const inst = skd_ir_edit_new(&pass->editor, opcode, flags, result, operands, count);
	return skd_agg(SKDIRSlot){ inst, location };
}

SKDIRSlot skd_ir_pass_new_value(SKDIRPass* pass, SKDUint32 opcode, const SKDType* type,
                                const SKDIROperand* operands, SKDUint32 count, SKDLocation location)
{
	const SKDIRValue value = skd_ir_edit_reserve(&pass->editor, 1);
	const SKDIRSlot slot = skd_ir_pass_new_inst(pass, opcode, 0, value, operands, count, location);
	skd_ir_edit_define(&pass->editor, value, type, slot.inst);
	return slot;
}

SKDUint32 skd_ir_pass_new_arm(SKDIRPass* pass, SKDUint8 fast, const SKDIRSlot* slots,
                              SKDLength count)
{
	SKDUint32 block = 0;
	skd_ir_edit_block(&pass->editor, slots, count, &block)->fast = fast;
	return block;
}

void skd_ir_pass_replace(SKDIRPass* pass, SKDIRValue value, SKDIROperand with) {
	pass->replace[value] = with;
	pass->changed++;
}

void skd_ir_pass_remove(SKDIRPass* pass, SKDIRInst* inst, SKDIROperand with) {
	skd_ir_pass_replace(pass, skd_ir_result(inst), with);
	skd_ir_inst_erase(pass->module, pass->function, inst);
	skd_ir_inst_nop(inst);
}

void skd_ir_pass_rewrite(const SKDIRPass* pass, SKDIRSlot* slot) {
	SKDIRModule* const module = pass->module;
	SKDIRFunction* const fn = pass->function;
	SKDIROperand* const replace = pass->replace;
	const SKDLength count = pass->values;
	SKDIRInst* const inst = slot->inst;
	const SKDUint32 n = inst->word >> SKD_IR_COUNT_SHIFT;
	const SKDIRValue result = skd_ir_result(inst);
	SKDIROperand* const operands = skd_alloca_array(&pass->stack, SKDIROperand, n);
	SKDIROperand folded;
	SKDBool literals = true;
	SKDBool changed = false;
	for (SKDUint32 i = 0; i < n; i++) {
		SKDIROperand operand = skd_ir_operand(inst, i);
		literals = literals && operand.literal;
		while (!operand.literal && operand.word < count && !skd_ir_is_none(replace[operand.word])) {
			operand = replace[operand.word];
			changed = true;
		}
		operands[i] = operand;
	}
	if (changed) {
		skd_ir_rebuild(module, pass->ctx, fn, slot, skd_ir_opcode(inst), operands, n);
	} else if (!literals) {
		return;
	}
	if (result < count && skd_ir_eval_fold(module, fn, slot->inst, &folded)) {
		replace[result] = folded;
		skd_ir_inst_erase(module, fn, slot->inst);
		skd_ir_inst_nop(slot->inst);
	}
}

static void skd_ir_pass_remove_incoming(SKDIRSlot* phis, SKDLength count, SKDLength edge) {
	for (SKDLength i = 0; i < count; i++) {
		skd_ir_store_operand(phis[i].inst, edge, SKD_IR_NONE);
	}
}

// Dropped code may contain a break or continue for the surrounding loop. PHI operands for that edge
// become none.
static void skd_ir_pass_drop(const SKDIRPass* pass, const SKDIRInst* inst) {
	const SKDIRFunction* const fn = pass->function;
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	if (opcode == SKD_IR_CONTINUE) {
		SKDIRBlock* const body = skd_ir_block(fn, pass->loop, 0);
		const SKDLength edge = skd_ir_index(inst, 0) + 1;
		skd_ir_pass_remove_incoming(skd_slice_data(body->insts), skd_ir_count_phis(body, 0), edge);
	} else if (opcode == SKD_IR_BREAK) {
		const SKDLength edge = skd_ir_index(inst, 0);
		skd_ir_pass_remove_incoming(skd_slice_data(pass->exits), skd_slice_length(pass->exits), edge);
	} else if (skd_ir_is_if(opcode)) {
		skd_ir_pass_detach(pass, skd_ir_block(fn, inst, 0));
		skd_ir_pass_detach(pass, skd_ir_block(fn, inst, 1));
	}
}

void skd_ir_pass_detach(const SKDIRPass* pass, const SKDIRBlock* block) {
	for (; block; block = skd_ir_next(pass->function, block)) {
		for skd_slice_each(const SKDIRSlot, elem, block->insts) {
			skd_ir_pass_drop(pass, elem->inst);
		}
	}
}

// Drop everything in the block from the index on, with the blocks a dropped branch leads to.
// Anything dropped is counted as one edit.
void skd_ir_pass_cut(SKDIRPass* pass, const SKDIRBlock* block, SKDLength at) {
	const SKDLength n = skd_slice_length(block->insts);
	if (at < n) {
		skd_ir_pass_detach(pass, skd_ir_next(pass->function, block));
		pass->changed++;
	}
	for (; at < n; at++) {
		SKDIRInst* const inst = skd_slice_addr(block->insts, at)->inst;
		skd_ir_pass_drop(pass, inst);
		skd_ir_inst_erase(pass->module, pass->function, inst);
		skd_ir_inst_nop(inst);
	}
}

void skd_ir_pass_store(SKDIRPass* pass, SKDIRBlock* block, SKDVec(SKDIRSlot) out, SKDBool changed) {
	if (changed) {
		skd_slice_clone(pass->ctx, &block->insts, &pass->module->arena.allocator, skd_vec_slice(out));
		pass->editor.rewritten |= block == skd_ir_body(pass->function);
	}
	skd_release_scratch_vec(pass->ctx, out);
}

void skd_ir_pass_prune_incoming(const SKDIRPass* pass, const SKDIRInst* branch, SKDIRSlot* phis,
                                SKDLength count)
{
	for (SKDLength n = skd_ir_is_if(skd_ir_opcode(branch)) ? 2 : 0, k = 0; k < n; k++) {
		if (!skd_ir_block_yields(pass->function, skd_ir_block(pass->function, branch, k))) {
			skd_ir_pass_remove_incoming(phis, count, k);
		}
	}
}

SKDUint16 skd_ir_pass_effects(SKDIRPass* pass) {
	SKDContext* const ctx = pass->ctx;
	SKDIRModule* const module = pass->module;
	const SKDAllocator* const allocator = &pass->stack.arena->allocator;
	const SKDLength count = skd_slice_length(module->functions);
	SKDUint16* const effects = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint16, count + 1, true);
	SKDLength* const visited = SKD_ALLOC_ARRAY(ctx, allocator, SKDLength, count + 1, true);
	SKDUint32* const stack = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint32, count + 1, false);
	SKDUint32* const order = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint32, count + 1, false);
	const SKDIRSummary** const summaries =
		SKD_ALLOC_ARRAY(ctx, allocator, const SKDIRSummary*, count + 1, false);
	SKDLength done = 0;
	SKDUint16 all = 0;
	SKDBitset seen;
	skd_bitset_init(ctx, &seen, allocator, count);
	for (SKDLength i = 0; i < count; i++) {
		summaries[i] = skd_ir_summary(module, skd_slice_load(module->functions, i), ctx);
		effects[i] = summaries[i]->effects;
	}
	for (SKDLength root = 0; root < count; root++) {
		SKDLength depth = !skd_bitset_test(&seen, root);
		stack[0] = (SKDUint32)root;
		skd_bitset_mark(&seen, root);
		while (depth != 0) {
			const SKDUint32 fn = stack[depth - 1];
			const SKDUint32 callee = visited[fn] < summaries[fn]->calls
				? summaries[fn]->names[visited[fn]]
				: 0;
			if (visited[fn] == summaries[fn]->calls) {
				order[done++] = fn;
				all |= effects[fn];
				depth--;
			} else if (!skd_bitset_test(&seen, callee)) {
				skd_bitset_mark(&seen, callee);
				stack[depth++] = callee;
			} else {
				effects[fn] |= effects[callee];
				visited[fn]++;
			}
		}
	}
	pass->effects = effects;
	pass->order = order;
	return all;
}

SKDUint16 skd_ir_pass_effect_of(const SKDUint16* effects, const SKDIRInst* inst) {
	const SKDUint32 effect = skd_ir_effect(inst) & (SKD_IR_EFFECT_IMPURE | SKD_IR_EFFECT_CONVERGENT);
	return skd_ir_opcode(inst) == SKD_IR_CALL ? effects[skd_ir_index(inst, 0)] : (SKDUint16)effect;
}

SKDIRValue skd_ir_pass_add_params(SKDIRPass* pass, const SKDType* const* types, SKDLength count) {
	SKDContext* const ctx = pass->ctx;
	SKDIRFunction* const fn = pass->function;
	const SKDTypeSig* const signature = skd_type_as_sig(fn->symbol.type);
	const SKDTypes src = skd_type_params(signature);
	const SKDLength arity = skd_slice_length(src);
	const SKDLength n_args = skd_slice_length(fn->args);
	const SKDType** const params =
		SKD_ALLOC_ARRAY(ctx, &pass->scratch->allocator, const SKDType*, arity + count, false);
	SKDIRValue* const values =
		SKD_ALLOC_ARRAY(ctx, &pass->module->arena.allocator, SKDIRValue, n_args + count, false);
	const SKDIRValue first = skd_ir_edit_reserve(&pass->editor, count);
	for (SKDLength i = 0; i < arity; i++) {
		params[i] = skd_slice_load(src, i);
	}
	for (SKDLength i = 0; i < n_args; i++) {
		values[i] = skd_slice_load(fn->args, i);
	}
	for (SKDLength i = 0; i < count; i++) {
		params[arity + i] = types[i];
		values[n_args + i] = first + (SKDIRValue)i;
		skd_ir_edit_define(&pass->editor, first + (SKDIRValue)i, types[i], SKD_NULLPTR);
	}
	const SKDSigSpec spec = {
		signature->result, skd_agg(SKDTypes){ params, arity + count }, skd_type_generics(signature),
		signature->consts, (SKDUint8)(signature->implicits + count), signature->contexts,
		skd_type_is_const_fn(signature)
	};
	skd_type_make_sig(&pass->module->types, ctx, &spec, &fn->symbol.type);
	fn->args = skd_agg(SKDIRValues){ values, n_args + count };
	return first;
}

SKDBool skd_ir_pass_generic(const SKDIRPass* pass, const SKDIRInst* inst) {
	const SKDIREditor* const editor = &pass->editor;
	const SKDIRValue result = skd_ir_result(inst);
	const SKDIRValues operands = skd_ir_operands(inst);
	if (!skd_type_is_generic(pass->function->symbol.type)) {
		return false;
	}
	for (SKDUint32 n = skd_ir_pass_results(pass, inst), i = 0; i < n; i++) {
		if (skd_type_is_generic(skd_ir_edit_type(editor, result + i))) {
			return true;
		}
	}
	for skd_slice_enumerate(i, operands) {
		const SKDBool value = !skd_ir_is_literal_at(inst, i);
		if (value && skd_type_is_generic(skd_ir_edit_type(editor, skd_slice_load(operands, i)))) {
			return true;
		}
	}
	return false;
}
