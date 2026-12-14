#include "skd_opt.h"
#include "skd_context.h"
#include "skd_system.h"
#include "skd_arena.h"
#include "skd_type.h"
#include "skd_ir.h"
#include "skd_ir_eval.h"
#include "skd_opt_pass.h"

typedef struct SKDOptFold SKDOptFold;

struct SKDOptFold {
	SKDIRPass pass;
	SKDIREval eval;
	SKDConst* constants; // values in SKDIRPass::scratch, backed by SKDIRPass::scratch
	SKDLength list_edits;
	SKDLength edges;
};

static const SKDConst* skd_opt_fold_constant(const SKDOptFold* fold, SKDIRValue value) {
	const SKDConst* const constant = &fold->constants[value];
	return skd_slice_length(constant->values) != 0 ? constant : SKD_NULLPTR;
}

static SKDConst skd_opt_fold_operand(const SKDOptFold* fold, const SKDIRInst* inst, SKDLength index,
                                     SKDUint64* storage)
{
	const SKDIRPass* const pass = &fold->pass;
	return skd_ir_eval_operand(pass->module, pass->function, fold->constants, inst, index, storage);
}

static void skd_opt_fold_eval(SKDOptFold* fold, const SKDIRInst* inst) {
	const SKDAllocator* const scratch = &fold->pass.scratch->allocator;
	SKDString reason;
	skd_ir_eval_value(fold->pass.ctx, &fold->eval, fold->constants, inst, scratch, &reason);
}

static void skd_opt_fold_extract(SKDOptFold* fold, SKDIRInst* inst, SKDIRValue result) {
	const SKDUint32 idx = skd_ir_index(inst, 1);
	const SKDIRInst* origin = SKD_NULLPTR;
	if (!skd_ir_is_constant(fold->pass.function, inst, 1)) {
		return;
	}
	for (SKDUint32 depth = 0; depth < SKD_OPT_FOLD_DEPTH; depth++) {
		const SKDIRValue source = skd_ir_index(inst, 0);
		origin = skd_ir_value_def(fold->pass.function, source);
		if (skd_opt_fold_constant(fold, source)) {
			skd_opt_fold_eval(fold, inst);
			break;
		} else if (!origin || skd_ir_opcode(origin) != SKD_IR_INSERT) {
			break;
		} else if (!skd_ir_is_constant(fold->pass.function, origin, 2)) {
			break;
		}
		if (skd_ir_index(origin, 2) == idx) {
			// extract(insert(v, x, i), i) -> x
			skd_ir_pass_replace(&fold->pass, result, skd_ir_operand(origin, 1));
			return;
		}
		// extract(insert(v, x, j), i) -> extract(v, i)
		skd_ir_store_operand(inst, 0, skd_ir_operand(origin, 0));
		fold->pass.changed++;
	}
	if (skd_opt_fold_constant(fold, result) || !origin || skd_ir_opcode(origin) != SKD_IR_CONSTRUCT) {
		return;
	}
	const SKDType* const type = skd_ir_value_type(fold->pass.function, skd_ir_index(inst, 0));
	if (skd_slice_length(skd_ir_operands(origin)) == skd_type_length(type)) {
		// extract(construct(a, b, c), 1) -> b
		skd_ir_pass_replace(&fold->pass, result, skd_ir_operand(origin, idx));
	}
}

// A literal in place of the result has its type, as it sits where a value of the type does.
static void skd_opt_fold_forward(SKDOptFold* fold, SKDIRValue result, SKDIROperand with) {
	const SKDIRFunction* const fn = fold->pass.function;
	const SKDType* const type = skd_ir_value_type(fn, result);
	const SKDBool scalar = skd_type_underlying(type)->kind == SKD_TYPE_KIND_SCALAR;
	const SKDBool same = with.literal ? scalar : type == skd_ir_value_type(fn, with.word);
	if (same) {
		skd_ir_pass_replace(&fold->pass, result, with);
	}
}

static void skd_opt_fold_select(SKDOptFold* fold, const SKDIRInst* inst, SKDIRValue result) {
	SKDUint64 literal;
	const SKDConst condition = skd_opt_fold_operand(fold, inst, 0, &literal);
	if (skd_slice_length(condition.values) != 1) {
		return;
	}
	// select(true,  a, b) -> a
	// select(false, a, b) -> b
	const SKDUint32 arm = *skd_slice_data(condition.values) ? 1 : 2;
	skd_opt_fold_forward(fold, result, skd_ir_operand(inst, arm));
}

static void skd_opt_fold_logic(SKDOptFold* fold, const SKDIRInst* inst, SKDIRValue result) {
	const SKDBool both = skd_ir_opcode(inst) == SKD_IR_LAND;
	skd_opt_fold_eval(fold, inst);
	if (skd_opt_fold_constant(fold, result)) {
		return;
	}
	for (SKDLength i = 0; i < 2; i++) {
		SKDUint64 literal;
		const SKDConst side = skd_opt_fold_operand(fold, inst, i, &literal);
		if (skd_slice_length(side.values) != 1) {
			continue;
		}
		// true  && x -> x
		// false || x -> x
		// false && x -> false
		// true  || x -> true
		const SKDBool identity = (*skd_slice_data(side.values) != 0) == both;
		skd_opt_fold_forward(fold, result, skd_ir_operand(inst, identity ? 1 - i : i));
		break;
	}
}

static void skd_opt_fold_value(SKDOptFold* fold, SKDIRInst* inst) {
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDIRValue result = skd_ir_result(inst);
	if (skd_ir_pass_generic(&fold->pass, inst)) {
		return;
	}
	switch (opcode) {
	case SKD_IR_CONSTRUCT: case SKD_IR_INSERT: skd_opt_fold_eval(fold, inst); return;
	case SKD_IR_SELECT: skd_opt_fold_select(fold, inst, result); return;
	case SKD_IR_EXTRACT: skd_opt_fold_extract(fold, inst, result); break;
	case SKD_IR_LAND: case SKD_IR_LOR: skd_opt_fold_logic(fold, inst, result); break;
	default: skd_opt_fold_eval(fold, inst); break;
	}
	const SKDConst* const constant = skd_opt_fold_constant(fold, result);
	const SKDType* const type = skd_ir_value_type(fold->pass.function, result);
	if (constant && skd_type_underlying(type)->kind == SKD_TYPE_KIND_SCALAR) {
		const SKDUint64 lane = *skd_slice_data(constant->values);
		skd_ir_pass_replace(&fold->pass, result, skd_ir_eval_literal(&fold->eval, type, lane));
	}
}

// v = op(...) -> v = construct($x, $y, ...), when every lane of v is known
static void skd_opt_fold_materialize(SKDOptFold* fold, SKDIRSlot* slot) {
	SKDIRPass* const pass = &fold->pass;
	const SKDIRInst* const inst = slot->inst;
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDIRValue result = skd_ir_result(inst);
	const SKDBool single = skd_ir_pass_results(pass, inst) == 1;
	SKDIROperand lanes[4];
	SKDIRInst* construct = SKD_NULLPTR;
	if (!single || opcode == SKD_IR_CONSTRUCT || opcode == SKD_IR_PHI) {
		return;
	}
	const SKDConst* const constant = skd_opt_fold_constant(fold, result);
	const SKDType* const type = skd_ir_value_type(fold->pass.function, result);
	if (!constant || type->kind != SKD_TYPE_KIND_VECTOR || !skd_ir_is_none(pass->replace[result])) {
		return;
	}
	const SKDType* const lane = skd_type_member(type, 0);
	const SKDUint32 n_lanes = skd_type_lanes(type);
	for (SKDUint32 i = 0; i < n_lanes; i++) {
		lanes[i] = skd_ir_eval_literal(&fold->eval, lane, skd_const_lane(constant, i));
	}
	const SKDAllocator* const allocator = &pass->module->arena.allocator;
	skd_ir_inst_new(pass->ctx, allocator, SKD_IR_CONSTRUCT, 0, result, lanes, n_lanes, &construct);
	skd_slice_addr(pass->function->values, result)->def = construct;
	slot->inst = construct;
	pass->changed++;
	fold->list_edits++;
}

static void skd_opt_fold_list(SKDOptFold* fold, SKDIRBlock* block, SKDVec(SKDIRSlot)* out);

// if true { A; yield } else { B }; v = phi(a, b) -> A, with v -> a
static SKDBool skd_opt_fold_splice(SKDOptFold* fold, const SKDIRInst* inst, SKDLength pick,
                                   SKDIRSlot* phis, SKDLength n_phis, SKDVec(SKDIRSlot)* out)
{
	SKDIRPass* const pass = &fold->pass;
	SKDIRFunction* const fn = pass->function;
	const SKDBool loop = skd_ir_opcode(inst) == SKD_IR_LOOP;
	SKDIRBlock* const block = skd_ir_block(fn, inst, pick);
	const SKDIRInsts inner = block->insts;
	const SKDLength n_heads = skd_ir_count_phis(block, 0);
	const SKDIRInst* const last = skd_ir_block_tail(block);
	const SKDBool ends = skd_ir_opcode(last) == (loop ? SKD_IR_BREAK : SKD_IR_YIELD);
	const SKDLength edge = loop && ends ? skd_ir_index(last, 0) : pick;
	for (SKDLength n = skd_slice_length(inner) - ends, i = n_heads; i < n; i++) {
		skd_vec_push(pass->ctx, *out, skd_slice_load(inner, i));
	}
	for (SKDLength i = 0; i < n_heads; i++) {
		const SKDIRInst* const head = skd_slice_addr(inner, i)->inst;
		skd_ir_pass_replace(pass, skd_ir_result(head), skd_ir_operand(head, 0));
		skd_ir_inst_erase(pass->module, fn, head);
	}
	for (SKDLength n = ends ? n_phis : 0, i = 0; i < n; i++) {
		skd_ir_pass_rewrite(pass, &phis[i]);
		skd_ir_pass_replace(pass, skd_ir_result(phis[i].inst), skd_ir_operand(phis[i].inst, edge));
		skd_ir_inst_erase(pass->module, fn, phis[i].inst);
	}
	if (!loop) {
		skd_ir_pass_detach(pass, skd_ir_block(fn, inst, 1 - pick));
		skd_ir_block_erase(pass->module, fn, skd_ir_block(fn, inst, 1 - pick));
	}
	if (ends) {
		skd_ir_inst_erase(pass->module, fn, last);
	}
	// Nothing after the if can run when the arm ends in a jump instead of a yield. Everything after
	// it is dropped by the caller.
	pass->changed++;
	fold->list_edits++;
	return !ends;
}

// Fold a block and build the instruction list once, however many decided ifs and single-trip loops
// are spliced into it. A block it branches to with the same flags is merged into it, as nothing
// else enters that block.
static void skd_opt_fold_block(SKDOptFold* fold, SKDIRBlock* block) {
	const SKDIRFunction* const fn = fold->pass.function;
	while (block) {
		const SKDLength list_edits = fold->list_edits;
		SKDIRBlock* part = block;
		SKDIRBlock* next = SKD_NULLPTR;
		const SKDLength n_insts = skd_slice_length(block->insts);
		SKDVec(SKDIRSlot) out = skd_acquire_scratch_vec(fold->pass.ctx, SKDIRSlot, n_insts);
		skd_opt_fold_list(fold, part, &out);
		while ((next = skd_ir_next(fn, part)) && next->fast == block->fast) {
			(void)skd_vec_pop(out);
			fold->list_edits++;
			fold->pass.changed++;
			part = next;
			skd_opt_fold_list(fold, part, &out);
		}
		skd_ir_pass_store(&fold->pass, block, out, fold->list_edits != list_edits);
		block = next;
	}
}

// Record the loop and the exit PHIs while the body is folded. The edge of a dropped jump is removed
// from one of them.
static void skd_opt_fold_loop(SKDOptFold* fold, SKDIRInst* inst, SKDIRSlot* exits,
                              SKDLength n_exits, SKDBool* once)
{
	SKDIRPass* const pass = &fold->pass;
	SKDIRInst* const loop = pass->loop;
	const SKDIRInsts outer = pass->exits;
	const SKDLength edges = fold->edges;
	if (skd_ir_opcode(inst) == SKD_IR_LOOP) {
		pass->loop = inst;
		pass->exits = skd_agg(SKDIRInsts){ exits, n_exits };
		fold->edges = 0;
	}
	for (SKDUint32 n = skd_ir_opcode_blocks(skd_ir_opcode(inst)), i = 0; i < n; i++) {
		skd_opt_fold_block(fold, skd_ir_block(pass->function, inst, i));
	}
	if (pass->loop == inst) {
		const SKDIRInst* const last = skd_ir_block_tail(skd_ir_block(pass->function, inst, 0));
		*once = fold->edges == 0 || (fold->edges == 1 && skd_ir_opcode(last) == SKD_IR_BREAK);
		fold->edges = edges;
	}
	pass->loop = loop;
	pass->exits = outer;
}

static void skd_opt_fold_list(SKDOptFold* fold, SKDIRBlock* block, SKDVec(SKDIRSlot)* out) {
	SKDIRPass* const pass = &fold->pass;
	const SKDIRFunction* const fn = pass->function;
	SKDIRSlot* const list = skd_slice_data(block->insts);
	const SKDUint32 fast = skd_ir_block_fast(block);
	for (SKDLength n = skd_slice_length(block->insts), i = 0; i < n; i++) {
		skd_ir_pass_rewrite(pass, &list[i]);
		SKDIRInst* const inst = list[i].inst;
		const SKDIROpcode opcode = skd_ir_opcode(inst);
		const SKDLength n_phis = skd_ir_opcode_blocks(opcode) ? skd_ir_count_phis(block, i + 1) : 0;
		SKDUint64 literal;
		const SKDConst test = opcode == SKD_IR_IF
			? skd_opt_fold_operand(fold, inst, 0, &literal)
			: skd_agg(SKDConst){ SKD_NULLPTR, { SKD_NULLPTR, 0 } };
		const SKDBool decided = skd_slice_length(test.values) != 0;
		const SKDLength pick = decided && !*skd_slice_data(test.values);
		const SKDIRBlock* const chosen = skd_ir_opcode_blocks(opcode) != 0
			? skd_ir_block(fn, inst, pick)
			: SKD_NULLPTR;
		const SKDBool spliceable = chosen && chosen->fast == block->fast && !skd_ir_next(fn, chosen);
		SKDBool once = decided && spliceable;
		if (once) {
			skd_opt_fold_block(fold, skd_ir_block(fn, inst, pick));
		} else {
			skd_opt_fold_loop(fold, inst, list + i + 1, n_phis, &once);
		}
		if (once && spliceable) {
			if (skd_opt_fold_splice(fold, inst, pick, list + i + 1, n_phis, out)) {
				skd_ir_pass_cut(pass, block, i + 1);
				return;
			}
			i += n_phis;
			continue;
		}
		fold->eval.fast = fast;
		skd_opt_fold_value(fold, inst);
		skd_opt_fold_materialize(fold, &list[i]);
		skd_vec_push(fold->pass.ctx, *out, list[i]);
		fold->edges += opcode == SKD_IR_BREAK || opcode == SKD_IR_CONTINUE;
		skd_ir_pass_prune_incoming(pass, inst, list + i + 1, n_phis);
		if (!skd_ir_falls_through(fn, inst)) {
			skd_ir_pass_cut(pass, block, i + 1);
			fold->list_edits += i + 1 != n;
			return;
		}
	}
}

static void skd_opt_fold_function(SKDIRPass* pass) {
	SKDOptFold* const fold = (SKDOptFold*)pass;
	const SKDAllocator* const scratch = &pass->scratch->allocator;
	fold->constants = SKD_ALLOC_ARRAY(pass->ctx, scratch, SKDConst, pass->values, true);
	fold->eval.function = pass->function;
	skd_opt_fold_block(fold, skd_ir_body(pass->function));
}

void skd_opt_fold(SKDIRModule* module, SKDLength* changed, SKDContext* ctx) {
	SKDOptFold fold;
	skd_memory_fill(&fold, 0, sizeof fold);
	fold.eval.module = module;
	fold.eval.flags = SKD_IR_EVAL_PORTABLE;
	*changed += skd_ir_pass_apply(&fold.pass, module, ctx, skd_opt_fold_function, SKD_NULLPTR, false);
}
