#include "skd_opt.h"
#include "skd_context.h"
#include "skd_system.h"
#include "skd_arena.h"
#include "skd_ir.h"
#include "skd_opt_pass.h"

typedef struct SKDOptLoop SKDOptLoop;

struct SKDOptLoop {
	SKDIRPass            pass;
	SKDIROperand*        map;
	SKDVec(SKDIROperand) exits;
	SKDVec(SKDIRSlot)    list;
	SKDIRBlock*          body;
	const SKDIRSlot*     slots;
	const SKDIRInst*     test;
	SKDIRInsts           outs;
	SKDLength            heads;
	SKDLength            at;
	SKDUint32            exit;
	SKDUint32            edge;
	SKDUint32            next;
	SKDUint32            scope;
};

static SKDBool skd_opt_loop_is_invertible(SKDOptLoop* lp, const SKDIRInst* loop) {
	const SKDIRFunction* const fn = lp->pass.function;
	SKDIRBlock* const body = skd_ir_block(fn, loop, 0);
	const SKDLength heads = skd_ir_count_phis(body, 0);
	SKDLength at = heads;
	while (skd_ir_effect(skd_slice_addr(body->insts, at)->inst) == SKD_IR_EFFECT_PURE) {
		at++;
	}
	const SKDIRInst* const test = skd_slice_addr(body->insts, at)->inst;
	if (skd_ir_opcode(test) != SKD_IR_IF) {
		return false;
	}
	const SKDUint32 exit = skd_ir_pass_lone(skd_ir_block(fn, test, 0), SKD_IR_BREAK) ? 0 : 1;
	const SKDIRBlock* const leave = skd_ir_block(fn, test, exit);
	const SKDIRBlock* const stay = skd_ir_block(fn, test, 1 - exit);
	const SKDLength n_clones = (at - heads) * ((SKDLength)body->continues + 1);
	const SKDLength n_breaks = (SKDLength)body->breaks - 1 + body->continues;
	if (!skd_ir_pass_lone(leave, SKD_IR_BREAK) || !skd_ir_pass_lone(stay, SKD_IR_YIELD)
	 || n_clones > SKD_OPT_INVERT_LIMIT || n_breaks > SKD_IR_LIMIT
	 || (SKDUint64)body->continues + n_breaks > SKD_IR_EDGES)
	{
		return false;
	}
	const SKDIRSite* const sites = skd_ir_pass_sites(&lp->pass);
	SKDUint64 outside = 0;
	for (SKDLength i = heads; i <= at; i++) {
		const SKDIRInst* const inst = skd_slice_addr(body->insts, i)->inst;
		const SKDIRValue result = skd_ir_result(inst);
		for (SKDUint32 n = i < at ? skd_ir_pass_results(&lp->pass, inst) : 0, r = 0; r < n; r++) {
			outside += sites[result + r].uses;
		}
		for skd_slice_enumerate(k, skd_ir_operands(inst)) {
			const SKDIRValue value = skd_ir_is_literal_at(inst, k) ? 0 : skd_ir_index(inst, k);
			const SKDIRSite* const site = &sites[value];
			outside -= site->block == body && site->index >= heads && site->index < at;
		}
	}
	if (outside != 0) {
		return false;
	}
	lp->body = body;
	lp->test = test;
	lp->heads = heads;
	lp->at = at;
	lp->exit = exit;
	lp->edge = skd_ir_index(skd_slice_data(leave->insts)->inst, 0);
	lp->next = body->breaks - 1;
	lp->scope = skd_ir_flags(test);
	return true;
}

static SKDIROperand skd_opt_loop_map(const SKDOptLoop* lp, SKDIROperand operand) {
	return operand.literal ? operand : lp->map[operand.word];
}

static SKDIROperand skd_opt_loop_clone(SKDOptLoop* lp, SKDLength edge, SKDVec(SKDIRSlot)* out) {
	SKDIRPass* const pass = &lp->pass;
	for (SKDLength i = 0; i < lp->heads; i++) {
		const SKDIRInst* const phi = lp->slots[i].inst;
		lp->map[skd_ir_result(phi)] = skd_ir_operand(phi, edge);
	}
	for (SKDLength i = lp->heads; i < lp->at; i++) {
		const SKDIRSlot slot = lp->slots[i];
		const SKDIRInst* const inst = slot.inst;
		const SKDIRValue result = skd_ir_result(inst);
		const SKDUint32 n_results = skd_ir_pass_results(pass, inst);
		const SKDUint32 n_operands = (SKDUint32)skd_slice_length(skd_ir_operands(inst));
		const SKDIROpcode opcode = skd_ir_opcode(inst);
		SKDIROperand* const operands = skd_alloca_array(&pass->stack, SKDIROperand, n_operands);
		for (SKDUint32 k = 0; k < n_operands; k++) {
			operands[k] = skd_opt_loop_map(lp, skd_ir_operand(inst, k));
		}
		const SKDIRValue first = skd_ir_edit_reserve(&pass->editor, n_results);
		const SKDUint32 flags = skd_ir_flags(inst);
		const SKDIRSlot clone =
			skd_ir_pass_new_inst(pass, opcode, flags, first, operands, n_operands, slot.location);
		skd_vec_push(pass->ctx, *out, clone);
		for (SKDUint32 r = 0; r < n_results; r++) {
			const SKDType* const type = skd_ir_edit_type(&pass->editor, result + r);
			skd_ir_edit_define(&pass->editor, first + r, type, clone.inst);
			lp->map[result + r] = skd_ir_value(first + r);
		}
	}
	return skd_opt_loop_map(lp, skd_ir_operand(lp->test, 0));
}

static void skd_opt_loop_exit_values(SKDOptLoop* lp) {
	for skd_slice_each(const SKDIRSlot, out, lp->outs) {
		const SKDIRInst* const phi = out->inst;
		skd_vec_push(lp->pass.ctx, lp->exits, skd_opt_loop_map(lp, skd_ir_operand(phi, lp->edge)));
	}
}

static void skd_opt_loop_rewrite(SKDOptLoop* lp, SKDIRBlock* block, SKDLength from) {
	SKDIRPass* const pass = &lp->pass;
	SKDContext* const ctx = pass->ctx;
	const SKDIRFunction* const fn = pass->function;
	const SKDAllocator* const allocator = &pass->module->arena.allocator;
	for (; block; block = skd_ir_next(fn, block), from = 0) {
		for (SKDLength n = skd_slice_length(block->insts), i = from; i < n; i++) {
			SKDIRInst* const inst = skd_slice_addr(block->insts, i)->inst;
			const SKDIROpcode opcode = skd_ir_opcode(inst);
			const SKDUint32 n_blocks = opcode == SKD_IR_LOOP ? 0 : skd_ir_opcode_blocks(opcode);
			if (opcode == SKD_IR_BREAK) {
				const SKDUint32 edge = skd_ir_index(inst, 0);
				skd_ir_store_operand(inst, 0, skd_ir_literal(edge - (edge > lp->edge)));
			}
			for (SKDUint32 j = 0; j < n_blocks; j++) {
				skd_opt_loop_rewrite(lp, skd_ir_block(fn, inst, j), 0);
			}
		}
		if (skd_ir_opcode(skd_ir_block_tail(block)) != SKD_IR_CONTINUE) {
			continue;
		}
		const SKDIRInsts insts = block->insts;
		const SKDIRSlot tail = skd_slice_load(insts, skd_slice_length(insts) - 1);
		const SKDIROperand edge = skd_ir_literal(lp->next++);
		SKDIROperand arms[3] = { SKD_IR_NONE, skd_ir_literal(0), skd_ir_literal(0) };
		skd_vec_clear(lp->list);
		for (SKDLength n = skd_slice_length(insts) - 1, i = 0; i < n; i++) {
			skd_vec_push(ctx, lp->list, skd_slice_load(insts, i));
		}
		arms[0] = skd_opt_loop_clone(lp, skd_ir_index(tail.inst, 0) + 1, &lp->list);
		skd_opt_loop_exit_values(lp);
		const SKDIRSlot jump = skd_ir_pass_new_inst(pass, SKD_IR_BREAK, 0, 0, &edge, 1, tail.location);
		const SKDIRSlot yield =
			skd_ir_pass_new_inst(pass, SKD_IR_YIELD, 0, 0, SKD_NULLPTR, 0, tail.location);
		arms[1 + lp->exit].word = skd_ir_pass_new_arm(pass, block->fast, &jump, 1);
		arms[2 - lp->exit].word = skd_ir_pass_new_arm(pass, block->fast, &yield, 1);
		const SKDIRSlot branch =
			skd_ir_pass_new_inst(pass, SKD_IR_IF, lp->scope, 0, arms, 3, tail.location);
		skd_vec_push(ctx, lp->list, branch);
		skd_vec_push(ctx, lp->list, tail);
		skd_slice_new(ctx, &block->insts, allocator, lp->list, skd_vec_length(lp->list));
	}
}

static void skd_opt_loop_invert(SKDOptLoop* lp, SKDUint8 fast, SKDIRSlot loop,
                                SKDVec(SKDIRSlot)* out)
{
	SKDIRPass* const pass = &lp->pass;
	SKDContext* const ctx = pass->ctx;
	SKDIRFunction* const fn = pass->function;
	const SKDAllocator* const allocator = &pass->module->arena.allocator;
	SKDIRBlock* const body = lp->body;
	const SKDIRInsts insts = body->insts;
	const SKDUint32 n_breaks = body->breaks;
	SKDIROperand arms[3] = { SKD_IR_NONE, skd_ir_literal(0), skd_ir_literal(0) };
	SKDIROperand* const operands = skd_alloca_array(&pass->stack, SKDIROperand, SKD_IR_LIMIT);
	lp->slots = skd_slice_data(insts);
	skd_vec_clear(lp->exits);
	arms[0] = skd_opt_loop_clone(lp, 0, out);
	skd_opt_loop_exit_values(lp);
	skd_vec_clear(lp->list);
	for skd_slice_enumerate(i, insts) {
		if (i != lp->at) {
			skd_vec_push(ctx, lp->list, skd_slice_load(insts, i));
		}
	}
	skd_slice_new(ctx, &body->insts, allocator, lp->list, skd_vec_length(lp->list));
	lp->slots = skd_slice_data(body->insts);
	skd_ir_inst_erase(pass->module, fn, lp->test);
	skd_opt_loop_rewrite(lp, body, lp->at);
	body->breaks = lp->next;
	const SKDBool falls = lp->next != 0;
	skd_vec_clear(lp->list);
	skd_vec_push(ctx, lp->list, loop);
	for (SKDLength n = falls ? skd_slice_length(lp->outs) : 0, i = 0; i < n; i++) {
		const SKDIRInst* const phi = skd_slice_load(lp->outs, i).inst;
		const SKDType* const type = skd_ir_edit_type(&pass->editor, skd_ir_result(phi));
		const SKDLocation location = skd_slice_load(lp->outs, i).location;
		for (SKDUint32 e = 0; e < n_breaks; e++) {
			if (e != lp->edge) {
				operands[e - (e > lp->edge)] = skd_ir_operand(phi, e);
			}
		}
		for (SKDUint32 e = n_breaks - 1; e < lp->next; e++) {
			operands[e] = lp->exits[(e - (n_breaks - 1) + 1) * n + i];
		}
		const SKDIRSlot slot =
			skd_ir_pass_new_value(pass, SKD_IR_PHI, type, operands, lp->next, location);
		skd_vec_push(ctx, lp->list, slot);
	}
	const SKDIRSlot skip =
		skd_ir_pass_new_inst(pass, SKD_IR_YIELD, 0, 0, SKD_NULLPTR, 0, loop.location);
	if (falls) {
		const SKDIRSlot yield =
			skd_ir_pass_new_inst(pass, SKD_IR_YIELD, 0, 0, SKD_NULLPTR, 0, loop.location);
		skd_vec_push(ctx, lp->list, yield);
	}
	arms[1 + lp->exit].word = skd_ir_pass_new_arm(pass, fast, &skip, 1);
	arms[2 - lp->exit].word = skd_ir_pass_new_arm(pass, fast, lp->list, skd_vec_length(lp->list));
	const SKDIRSlot branch =
		skd_ir_pass_new_inst(pass, SKD_IR_IF, lp->scope, 0, arms, 3, loop.location);
	skd_vec_push(ctx, *out, branch);
	for skd_slice_enumerate(i, lp->outs) {
		SKDIRSlot phi = skd_slice_load(lp->outs, i);
		operands[lp->exit] = lp->exits[i];
		operands[1 - lp->exit] = falls
			? skd_ir_value(skd_ir_result(lp->list[1 + i].inst))
			: SKD_IR_NONE;
		skd_ir_rebuild(pass->module, ctx, fn, &phi, SKD_IR_PHI, operands, 2);
		skd_vec_push(ctx, *out, phi);
	}
	for (SKDLength n = lp->at, i = 0; i < n; i++) {
		const SKDIRInst* const inst = lp->slots[i].inst;
		const SKDIRValue result = skd_ir_result(inst);
		for (SKDUint32 m = skd_ir_pass_results(pass, inst), r = 0; r < m; r++) {
			lp->map[result + r] = skd_ir_value(result + r);
		}
	}
	pass->changed++;
}

static void skd_opt_loop_walk(SKDIRPass* pass, SKDIRBlock* block) {
	SKDOptLoop* const lp = (SKDOptLoop*)pass;
	SKDIRSlot* const list = skd_slice_data(block->insts);
	const SKDLength n = skd_slice_length(block->insts);
	SKDBool changed = false;
	SKDVec(SKDIRSlot) out = skd_acquire_scratch_vec(pass->ctx, SKDIRSlot, n);
	for (SKDLength i = 0; i < n; i++) {
		const SKDIRSlot slot = list[i];
		const SKDIROpcode opcode = skd_ir_opcode(slot.inst);
		for (SKDUint32 m = skd_ir_opcode_blocks(opcode), j = 0; j < m; j++) {
			skd_ir_pass_each_block(pass, skd_ir_block(pass->function, slot.inst, j), skd_opt_loop_walk);
		}
		if (opcode == SKD_IR_LOOP && skd_opt_loop_is_invertible(lp, slot.inst)) {
			lp->outs = skd_agg(SKDIRInsts){ list + i + 1, skd_ir_count_phis(block, i + 1) };
			skd_opt_loop_invert(lp, block->fast, slot, &out);
			i += skd_slice_length(lp->outs);
			changed = true;
		} else {
			skd_vec_push(pass->ctx, out, slot);
		}
	}
	skd_ir_pass_store(pass, block, out, changed);
}

static void skd_opt_loop_function(SKDIRPass* pass) {
	SKDOptLoop* const lp = (SKDOptLoop*)pass;
	const SKDAllocator* const allocator = &pass->scratch->allocator;
	lp->map = SKD_ALLOC_ARRAY(pass->ctx, allocator, SKDIROperand, pass->values, false);
	for (SKDLength n = pass->values, i = 0; i < n; i++) {
		lp->map[i] = skd_ir_value(i);
	}
	skd_ir_pass_each_block(pass, skd_ir_body(pass->function), skd_opt_loop_walk);
}

void skd_opt_invert(SKDIRModule* module, SKDLength* inverted, SKDContext* ctx) {
	SKDOptLoop lp;
	skd_memory_fill(&lp, 0, sizeof lp);
	skd_ir_pass_init(&lp.pass, module, ctx);
	lp.exits = skd_acquire_scratch_vec(lp.pass.ctx, SKDIROperand, 16);
	lp.list = skd_acquire_scratch_vec(lp.pass.ctx, SKDIRSlot, 16);
	skd_ir_pass_run(&lp.pass, skd_opt_loop_function);
	*inverted += lp.pass.changed;
	skd_release_scratch_vec(ctx, lp.list);
	skd_release_scratch_vec(ctx, lp.exits);
	skd_ir_pass_fini(&lp.pass);
}
