#include "skd_opt.h"
#include "skd_context.h"
#include "skd_system.h"
#include "skd_arena.h"
#include "skd_ir.h"
#include "skd_type.h"
#include "skd_opt_pass.h"

typedef struct SKDOptInline SKDOptInline;
typedef struct SKDOptCallee SKDOptCallee;
typedef struct SKDOptTarget SKDOptTarget;

struct SKDOptCallee {
	SKDLength units;    // cloned at every call site, as 1 + results + operands per instruction
	SKDLength depth;
	SKDLength n_values; // count of the results defined in the body
	SKDLength n_edges;  // breaks of a wrapper loop
	SKDLength n_returns;
	SKDBool   ready;
	SKDBool   fits;     // every loop a return leaves stays within the edge limits
};

struct SKDOptTarget {
	SKDLength edge;  // next break edge of the loop
	SKDLength first; // start of the returned values in SKDOptInline::edges
};

struct SKDOptInline {
	SKDIRPass            pass;
	SKDOptCallee*        callees;     // one per function, backed by SKDIRPass::arena
	SKDVec(SKDIROperand) map;         // callee value to caller operand, backed by a scratch arena of the context
	SKDVec(SKDIROperand) edges;       // the values of each return by edge, backed by a scratch arena of the context
	SKDVec(SKDIRSlot)    undefs;      // backed by a scratch arena of the context
	SKDTable             undef_types; // each undef by its type, backed by a scratch arena of the context
	SKDVec(SKDIRSlot)    allocas;     // of the callees, backed by a scratch arena of the context
	const SKDIRFunction* callee;
	SKDIRValue           next;
	const SKDIRInst*     call;
	SKDUint32            n_results;   // of the call
	const SKDType*       boolean;
	SKDUint64            units_left;  // units left to clone
	SKDUint64            ceiling;     // units left to clone for calls to functions inlined always
	SKDBool              always_only; // only calls to functions inlined always are inlined
	SKDBool              has_const_ops;
	SKDLength            inlined;
	SKDLength            depth;       // nesting of the walk in the caller
	SKDLocation          location;
	SKDBool              same_file;   // the callee is in the file of the caller
};

static void skd_opt_inline_measure(const SKDIRModule* module, const SKDIRFunction* fn,
                                   SKDOptCallee* info, const SKDIRBlock* block, SKDLength depth,
                                   SKDLength results, SKDLength* edges)
{
	for (; block; block = skd_ir_next(fn, block)) {
		for skd_slice_enumerate(i, block->insts) {
			const SKDIRInst* const inst = skd_slice_addr(block->insts, i)->inst;
			const SKDIROpcode opcode = skd_ir_opcode(inst);
			const SKDUint32 n_blocks = skd_ir_opcode_blocks(opcode);
			const SKDUint32 n_values = skd_ir_result_count(module, fn, inst);
			SKDLength inner = 0;
			SKDLength* const target = opcode == SKD_IR_LOOP ? &inner : edges;
			info->units += 1u + n_values + skd_slice_length(skd_ir_operands(inst));
			info->n_values += n_values;
			info->depth = SKD_MAX(info->depth, depth + (n_blocks != 0));
			info->n_returns += opcode == SKD_IR_RETURN;
			*edges += opcode == SKD_IR_RETURN;
			for (SKDUint32 k = 0; k < n_blocks; k++) {
				const SKDIRBlock* const child = skd_ir_block(fn, inst, k);
				skd_opt_inline_measure(module, fn, info, child, depth + 1, results, target);
			}
			if (inner == 0) {
				continue;
			}
			const SKDIRBlock* const body = skd_ir_block(fn, inst, 0);
			const SKDLength n_breaks = body->breaks + inner;
			if (n_breaks > SKD_IR_LIMIT || (SKDUint64)body->continues + n_breaks > SKD_IR_EDGES) {
				info->fits = false;
			}
			info->units += skd_ir_count_phis(block, i + 1) * inner + (results + 1) * (n_breaks + 1) + 8;
			(*edges)++;
		}
	}
}

// Number values before cloning, since PHIs at the top of a loop use values defined further down the
// body.
static SKDBool skd_opt_inline_number(void* udata, SKDIRInst* inst) {
	SKDOptInline* const in = (SKDOptInline*)udata;
	const SKDIRValue result = skd_ir_result(inst);
	for (SKDUint32 n = skd_ir_result_count(in->pass.module, in->callee, inst), k = 0; k < n; k++) {
		in->map[result + k] = skd_ir_value(in->next++);
	}
	return true;
}

static SKDIROperand skd_opt_inline_map(const SKDOptInline* in, const SKDIRInst* inst,
                                       SKDLength index)
{
	const SKDIROperand operand = skd_ir_operand(inst, index);
	return operand.literal ? operand : in->map[operand.word];
}

static const SKDType* skd_opt_inline_type(const SKDOptInline* in, SKDLength result) {
	return skd_slice_addr(in->pass.function->values, skd_ir_result(in->call) + result)->type;
}

// Make or reuse an undef of the type. None is invalid on a live edge, even where the value is never
// read.
static SKDIROperand skd_opt_inline_undef(SKDOptInline* in, const SKDType* type) {
	SKDUint32 found = 0;
	if (skd_table_find_key(&in->undef_types, skd_hash_key(type), &found)) {
		return skd_ir_value(skd_ir_result(in->undefs[found].inst));
	}
	const SKDIRSlot undef =
		skd_ir_pass_new_value(&in->pass, SKD_IR_UNDEF, type, SKD_NULLPTR, 0, in->location);
	skd_table_insert(in->pass.ctx, &in->undef_types, skd_hash_key(type), skd_vec_length(in->undefs));
	skd_vec_push(in->pass.ctx, in->undefs, undef);
	return skd_ir_value(skd_ir_result(undef.inst));
}

static SKDUint32 skd_opt_inline_block(SKDOptInline* in, const SKDIRBlock* from,
                                      SKDOptTarget* target, SKDBool head);

static SKDIRSlot skd_opt_inline_clone(SKDOptInline* in, SKDIRSlot from, SKDOptTarget* target) {
	const SKDIRFunction* const callee = in->callee;
	const SKDIRInst* const inst = from.inst;
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDIRValue result = skd_ir_result(inst);
	const SKDUint32 n_results = skd_ir_result_count(in->pass.module, callee, inst);
	const SKDUint32 n_operands = (SKDUint32)skd_slice_length(skd_ir_operands(inst));
	const SKDUint32 n_blocks = skd_ir_opcode_blocks(opcode);
	const SKDIRValue first = in->map[result].word;
	SKDIROperand* const operands = skd_alloca_array(&in->pass.stack, SKDIROperand, n_operands);
	for (SKDUint32 i = 0; i < n_operands - n_blocks; i++) {
		operands[i] = skd_opt_inline_map(in, inst, i);
	}
	for (SKDUint32 i = n_operands - n_blocks; i < n_operands; i++) {
		const SKDIRBlock* const block = skd_ir_block(callee, inst, i - (n_operands - n_blocks));
		operands[i] = skd_ir_literal(skd_opt_inline_block(in, block, target, false));
	}
	const SKDUint32 flags = skd_ir_flags(inst);
	const SKDLocation at = in->same_file ? from.location : in->location;
	const SKDIRSlot clone =
		skd_ir_pass_new_inst(&in->pass, opcode, flags, first, operands, n_operands, at);
	for (SKDUint32 i = 0; i < n_results; i++) {
		const SKDType* const type = skd_slice_addr(callee->values, result + i)->type;
		skd_ir_edit_define(&in->pass.editor, first + i, type, clone.inst);
	}
	return clone;
}

// loop { return v } -> loop { break }; r = phi(false, true); x = phi(undef, v); if r { break }
static void skd_opt_inline_loop(SKDOptInline* in, const SKDIRBlock* from, SKDLength at,
                                SKDOptTarget* target, SKDVec(SKDIRSlot)* out)
{
	SKDIRPass* const pass = &in->pass;
	SKDContext* const ctx = pass->ctx;
	const SKDLocation location = in->location;
	const SKDIRSlot source = skd_slice_load(from->insts, at);
	const SKDIRBlock* const body = skd_ir_block(in->callee, source.inst, 0);
	const SKDLength n_phis = skd_ir_count_phis(from, at + 1);
	const SKDUint32 n_results = in->n_results;
	const SKDBool falls = skd_ir_falls_through(in->callee, source.inst);
	SKDOptTarget inner = { body->breaks, skd_vec_length(in->edges) };
	SKDIROperand* const operands = skd_alloca_array(&pass->stack, SKDIROperand, SKD_IR_LIMIT);
	const SKDIRSlot clone = skd_opt_inline_clone(in, source, &inner);
	skd_vec_push(ctx, *out, clone);
	const SKDUint32 n_edges = (SKDUint32)inner.edge;
	const SKDLength n_added = n_edges - body->breaks;
	skd_ir_block(pass->function, clone.inst, 0)->breaks = n_edges;
	for (SKDLength k = 0; k < n_phis; k++) {
		const SKDIRInst* const inst = skd_slice_addr(from->insts, at + 1 + k)->inst;
		const SKDUint32 n_operands = (SKDUint32)skd_slice_length(skd_ir_operands(inst));
		const SKDIRValue result = skd_ir_result(inst);
		const SKDIRValue value = in->map[result].word;
		const SKDType* const type = skd_slice_addr(in->callee->values, result)->type;
		for (SKDUint32 e = 0; e < n_operands; e++) {
			operands[e] = skd_opt_inline_map(in, inst, e);
		}
		for (SKDLength e = n_operands; e < n_operands + n_added; e++) {
			operands[e] = skd_opt_inline_undef(in, type);
		}
		const SKDIRSlot phi =
			skd_ir_pass_new_inst(pass, SKD_IR_PHI, 0, value, operands, n_operands + n_added, location);
		skd_ir_edit_define(&pass->editor, value, type, phi.inst);
		skd_vec_push(ctx, *out, phi);
	}
	if (n_added == 0) {
		return;
	}
	SKDIROperand flag = skd_ir_literal(1);
	if (falls) {
		for (SKDUint32 e = 0; e < n_edges; e++) {
			operands[e] = skd_ir_literal(e >= body->breaks);
		}
		const SKDIRSlot returned =
			skd_ir_pass_new_value(pass, SKD_IR_PHI, in->boolean, operands, n_edges, location);
		skd_vec_push(ctx, *out, returned);
		flag = skd_ir_value(skd_ir_result(returned.inst));
	}
	const SKDLength start = skd_vec_length(*out);
	for (SKDUint32 j = 0; j < n_results; j++) {
		const SKDType* const type = skd_opt_inline_type(in, j);
		const SKDIROperand undef = falls ? skd_opt_inline_undef(in, type) : SKD_IR_NONE;
		for (SKDUint32 e = 0; e < n_edges; e++) {
			operands[e] = e >= body->breaks
				? in->edges[inner.first + (e - body->breaks) * n_results + j]
				: undef;
		}
		const SKDIRSlot phi =
			skd_ir_pass_new_value(pass, SKD_IR_PHI, type, operands, n_edges, location);
		skd_vec_push(ctx, *out, phi);
	}
	const SKDIROperand edge = skd_ir_literal(target->edge++);
	const SKDIRSlot jump = skd_ir_pass_new_inst(pass, SKD_IR_BREAK, 0, 0, &edge, 1, location);
	skd_vec_resize(ctx, in->edges, inner.first);
	for (SKDUint32 j = 0; j < n_results; j++) {
		const SKDIROperand value = skd_ir_value(skd_ir_result((*out)[start + j].inst));
		skd_vec_push(ctx, in->edges, value);
	}
	if (!falls) {
		skd_vec_push(ctx, *out, jump);
		return;
	}
	SKDIROperand arms[3] = { flag, skd_ir_literal(0), skd_ir_literal(0) };
	arms[1].word = skd_ir_pass_new_arm(pass, from->fast, &jump, 1);
	const SKDIRSlot yield = skd_ir_pass_new_inst(pass, SKD_IR_YIELD, 0, 0, SKD_NULLPTR, 0, location);
	arms[2].word = skd_ir_pass_new_arm(pass, from->fast, &yield, 1);
	const SKDIRSlot branch =
		skd_ir_pass_new_inst(pass, SKD_IR_IF, SKD_IR_SCOPE_THREAD, 0, arms, 3, location);
	skd_vec_push(ctx, *out, branch);
}

static void skd_opt_inline_list(SKDOptInline* in, const SKDIRBlock* from, SKDLength n_insts,
                                SKDOptTarget* target, SKDVec(SKDIRSlot)* out)
{
	SKDContext* const ctx = in->pass.ctx;
	for (SKDLength i = 0; i < n_insts; i++) {
		const SKDIRSlot slot = skd_slice_load(from->insts, i);
		const SKDIROpcode opcode = skd_ir_opcode(slot.inst);
		if (opcode == SKD_IR_RETURN) {
			const SKDIROperand edge = skd_ir_literal(target->edge++);
			const SKDLocation at = in->same_file ? slot.location : in->location;
			const SKDIRSlot jump = skd_ir_pass_new_inst(&in->pass, SKD_IR_BREAK, 0, 0, &edge, 1, at);
			skd_vec_push(ctx, *out, jump);
			for skd_slice_enumerate(j, skd_ir_operands(slot.inst)) {
				skd_vec_push(ctx, in->edges, skd_opt_inline_map(in, slot.inst, j));
			}
		} else if (opcode == SKD_IR_LOOP) {
			skd_opt_inline_loop(in, from, i, target, out);
			i += skd_ir_count_phis(from, i + 1);
		} else if (opcode == SKD_IR_ALLOCA) {
			skd_vec_push(ctx, in->allocas, skd_opt_inline_clone(in, slot, target));
		} else {
			skd_vec_push(ctx, *out, skd_opt_inline_clone(in, slot, target));
		}
	}
}

static SKDUint32 skd_opt_inline_block(SKDOptInline* in, const SKDIRBlock* from,
                                      SKDOptTarget* target, SKDBool head)
{
	SKDContext* const ctx = in->pass.ctx;
	const SKDAllocator* const allocator = &in->pass.module->arena.allocator;
	SKDIRInst* branch = SKD_NULLPTR;
	SKDUint32 first_id = 0;
	for (; from; from = skd_ir_next(in->callee, from), head = false) {
		const SKDLength n_insts = skd_slice_length(from->insts);
		SKDUint32 block_id = 0;
		SKDIRBlock* const block = skd_ir_edit_block(&in->pass.editor, SKD_NULLPTR, 0, &block_id);
		if (branch) {
			skd_ir_store_operand(branch, 0, skd_ir_literal(block_id));
		} else {
			first_id = block_id;
		}
		SKDVec(SKDIRSlot) out = skd_acquire_scratch_vec(ctx, SKDIRSlot, n_insts);
		skd_opt_inline_list(in, from, n_insts, target, &out);
		const SKDLength first = head ? skd_vec_length(in->undefs) : 0;
		const SKDLength bytes = sizeof(SKDIRSlot) * skd_vec_length(out);
		skd_slice_new(ctx, &block->insts, allocator, SKD_NULLPTR, first + skd_vec_length(out));
		skd_memory_copy(skd_slice_data(block->insts), in->undefs, sizeof(SKDIRSlot) * first);
		skd_memory_copy(skd_slice_addr(block->insts, first), out, bytes);
		block->continues = from->continues;
		block->breaks = from->breaks;
		block->fast = from->fast;
		skd_release_scratch_vec(ctx, out);
		branch = skd_ir_block_tail(block);
	}
	return first_id;
}

static SKDBool skd_opt_inline_is_allowed(const SKDOptInline* in, const SKDIRFunction* callee) {
	if (!skd_ir_body(callee) || callee->inlining == SKD_IR_INLINE_NEVER) {
		return false;
	} else if (in->always_only && callee->inlining != SKD_IR_INLINE_ALWAYS) {
		return false;
	}
	return !in->has_const_ops || !skd_type_is_const_fn(callee->symbol.type);
}

static SKDBool skd_opt_inline_is_straight(const SKDIRFunction* callee, const SKDOptCallee* info,
                                          const SKDIRBlock* block)
{
	const SKDIRBlock* const body = skd_ir_body(callee);
	if (body->fast != block->fast || skd_ir_next(callee, body)) {
		return false;
	} else if (info->n_returns == 0) {
		return true;
	}
	return info->n_returns == 1 && skd_ir_opcode(skd_ir_block_tail(body)) == SKD_IR_RETURN;
}

static SKDBool skd_opt_inline_site(SKDOptInline* in, SKDIRSlot call, const SKDIRBlock* block,
                                   SKDVec(SKDIRSlot)* out)
{
	SKDIRPass* const pass = &in->pass;
	SKDContext* const ctx = pass->ctx;
	SKDIRFunction* const fn = pass->function;
	const SKDIRModule* const module = pass->module;
	const SKDUint32 function_id = skd_ir_index(call.inst, 0);
	const SKDIRFunction* const callee = skd_slice_load(module->functions, function_id);
	const SKDIRBlock* const body = skd_ir_body(callee);
	const SKDUint32 n_results = skd_ir_pass_results(pass, call.inst);
	const SKDBool always = callee->inlining == SKD_IR_INLINE_ALWAYS;
	SKDOptCallee* const info = &in->callees[function_id];
	if (!skd_opt_inline_is_allowed(in, callee)) {
		skd_vec_push(ctx, *out, call);
		return false;
	} else if (!info->ready) {
		info->ready = info->fits = true;
		skd_opt_inline_measure(module, callee, info, body, 0, n_results, &info->n_edges);
		if (info->n_edges > SKD_IR_LIMIT) {
			info->fits = false;
		}
		info->units += n_results * (info->n_edges + 1) + 2;
	}
	const SKDIRInst* const last = skd_ir_block_tail(body);
	const SKDBool ends = skd_ir_opcode(last) == SKD_IR_RETURN;
	const SKDBool straight = skd_opt_inline_is_straight(callee, info, block);
	const SKDUint64 left = always ? in->ceiling : in->units_left;
	if (!info->fits || info->units > left || in->depth + info->depth + !straight > SKD_DEPTH) {
		skd_vec_push(ctx, *out, call);
		return false;
	} else if (skd_vec_length(in->map) < skd_slice_length(callee->values)) {
		skd_vec_resize(ctx, in->map, skd_slice_length(callee->values));
	}
	in->next = skd_ir_edit_reserve(&pass->editor, info->n_values);
	in->map[SKD_IR_VALUE_NONE] = SKD_IR_NONE;
	for skd_slice_enumerate(i, callee->args) {
		in->map[skd_slice_load(callee->args, i)] = skd_ir_operand(call.inst, i + 1);
	}
	in->callee = callee;
	skd_ir_visit(callee, body, skd_opt_inline_number, in);
	in->call = call.inst;
	in->n_results = n_results;
	in->location = call.location;
	in->same_file = callee->symbol.file == fn->symbol.file;
	in->units_left -= SKD_MIN(info->units, in->units_left);
	in->ceiling -= always ? info->units : 0;
	in->inlined++;
	pass->changed++;
	skd_vec_clear(in->undefs);
	skd_table_clear(&in->undef_types);
	const SKDIRValue result = skd_ir_result(call.inst);
	// Nothing after a call to a function that never returns can run.
	SKDBool stopped = !ends;
	if (straight) {
		// x = f(a), with f(p) { B; return v } -> B, with p -> a and x -> v
		skd_opt_inline_list(in, body, skd_slice_length(body->insts) - ends, SKD_NULLPTR, out);
		for (SKDUint32 n = ends ? n_results : 0, i = 0; i < n; i++) {
			skd_ir_pass_replace(pass, result + i, skd_opt_inline_map(in, last, i));
		}
	} else {
		// x = f(a), with f(p) { B } -> loop { B, with p -> a and return v -> break }; x = phi(v, ...)
		SKDOptTarget target = { 0, skd_vec_length(in->edges) };
		SKDIROperand* const operands = skd_alloca_array(&pass->stack, SKDIROperand, SKD_IR_LIMIT);
		const SKDIROperand inner = skd_ir_literal(skd_opt_inline_block(in, body, &target, true));
		const SKDIRSlot loop =
			skd_ir_pass_new_inst(pass, SKD_IR_LOOP, SKD_IR_SCOPE_DISPATCH, 0, &inner, 1, in->location);
		SKDIRBlock* const wrapper = skd_slice_load(fn->blocks, inner.word);
		const SKDUint32 n_edges = (SKDUint32)target.edge;
		skd_vec_push(ctx, *out, loop);
		// A function body has no edges of its own, whatever an image says it has.
		wrapper->continues = 0;
		wrapper->breaks = n_edges;
		for (SKDUint32 j = 0; j < n_results; j++) {
			for (SKDLength e = 0; e < target.edge; e++) {
				operands[e] = in->edges[target.first + e * n_results + j];
			}
			const SKDType* const type = skd_opt_inline_type(in, j);
			const SKDIRSlot phi =
				skd_ir_pass_new_value(pass, SKD_IR_PHI, type, operands, n_edges, in->location);
			skd_vec_push(ctx, *out, phi);
			skd_ir_pass_replace(pass, result + j, skd_ir_value(skd_ir_result(phi.inst)));
		}
		skd_vec_resize(ctx, in->edges, target.first);
		stopped = target.edge == 0;
	}
	skd_ir_inst_erase(module, fn, call.inst);
	return stopped;
}

static void skd_opt_inline_walk(SKDIRPass* pass, SKDIRBlock* block) {
	SKDOptInline* const in = (SKDOptInline*)pass;
	SKDIRSlot* const list = skd_slice_data(block->insts);
	const SKDLength n = skd_slice_length(block->insts);
	SKDIRInst* const loop = pass->loop;
	const SKDIRInsts exits = pass->exits;
	SKDBool changed = false;
	SKDVec(SKDIRSlot) out = skd_acquire_scratch_vec(pass->ctx, SKDIRSlot, n);
	for (SKDLength i = 0; i < n; i++) {
		SKDIRInst* const inst = list[i].inst;
		const SKDIROpcode opcode = skd_ir_opcode(inst);
		const SKDLength n_phis = skd_ir_opcode_blocks(opcode) ? skd_ir_count_phis(block, i + 1) : 0;
		SKDBool stopped = false;
		if (opcode == SKD_IR_CALL) {
			const SKDLength inlined = in->inlined;
			stopped = skd_opt_inline_site(in, list[i], block, &out);
			if (in->inlined != inlined) {
				changed = true;
			}
		} else {
			if (opcode == SKD_IR_LOOP) {
				pass->loop = inst;
				pass->exits = skd_agg(SKDIRInsts){ list + i + 1, n_phis };
			}
			in->depth++;
			for (SKDUint32 m = skd_ir_opcode_blocks(opcode), k = 0; k < m; k++) {
				skd_ir_pass_each_block(pass, skd_ir_block(pass->function, inst, k), skd_opt_inline_walk);
			}
			in->depth--;
			pass->loop = loop;
			pass->exits = exits;
			skd_vec_push(pass->ctx, out, list[i]);
			skd_ir_pass_prune_incoming(pass, inst, list + i + 1, n_phis);
			stopped = !skd_ir_falls_through(pass->function, inst);
		}
		if (stopped && i + 1 < n) {
			skd_ir_pass_cut(pass, block, i + 1);
			changed = true;
			break;
		}
	}
	skd_ir_pass_store(pass, block, out, changed);
}

static void skd_opt_inline_function(SKDIRPass* pass) {
	SKDOptInline* const in = (SKDOptInline*)pass;
	SKDIRBlock* const body = skd_ir_body(pass->function);
	const SKDAllocator* const allocator = &pass->module->arena.allocator;
	pass->loop = SKD_NULLPTR;
	pass->exits = skd_agg(SKDIRInsts){ SKD_NULLPTR, 0 };
	in->depth = 0;
	in->has_const_ops = (skd_ir_summary(pass->module, pass->function, pass->ctx)->flags
	                     & SKD_IR_SUMMARY_CONST_OPS) != 0;
	skd_vec_clear(in->allocas);
	skd_ir_pass_each_block(pass, body, skd_opt_inline_walk);
	if (skd_vec_length(in->allocas) == 0) {
		return;
	}
	for skd_slice_each(const SKDIRSlot, elem, body->insts) {
		skd_vec_push(pass->ctx, in->allocas, *elem);
	}
	skd_slice_clone(pass->ctx, &body->insts, allocator, skd_vec_slice(in->allocas));
}

static void skd_opt_inline_module(SKDIRModule* module, SKDLength* inlined, SKDBool always_only,
                                  SKDContext* ctx)
{
	const SKDIRFunctions functions = module->functions;
	const SKDLength n_callees = skd_slice_length(functions) + 1;
	SKDOptInline in;
	skd_memory_fill(&in, 0, sizeof in);
	in.ceiling = SKD_OPT_INLINE_CEILING;
	in.always_only = always_only;
	skd_ir_pass_init(&in.pass, module, ctx);
	const SKDAllocator* const allocator = &in.pass.stack.arena->allocator;
	in.callees = SKD_ALLOC_ARRAY(ctx, allocator, SKDOptCallee, n_callees, true);
	in.boolean = &SKD_TYPE_B32;
	in.map = skd_acquire_scratch_vec(in.pass.ctx, SKDIROperand, 64);
	in.edges = skd_acquire_scratch_vec(in.pass.ctx, SKDIROperand, 64);
	in.undefs = skd_acquire_scratch_vec(in.pass.ctx, SKDIRSlot, 8);
	in.undef_types = skd_acquire_scratch_table(in.pass.ctx);
	in.allocas = skd_acquire_scratch_vec(in.pass.ctx, SKDIRSlot, 8);
	skd_ir_pass_effects(&in.pass);
	const SKDIRFunctions lists[2] = { functions, module->templates };
	SKDUint64 units = 0;
	for (SKDLength i = 0; i < 2; i++) {
		for skd_slice_each(SKDIRFunction* const, elem, lists[i]) {
			units += skd_ir_summary(module, *elem, ctx)->units;
		}
	}
	in.units_left = units * SKD_OPT_INLINE_GROWTH + SKD_OPT_INLINE_BASE;
	// Order functions with callees first, as every callee has to be final by the time it is cloned.
	for skd_slice_enumerate(i, functions) {
		SKDIRFunction* const fn = skd_slice_load(functions, in.pass.order[i]);
		if (skd_ir_body(fn)) {
			skd_ir_pass_run_function(&in.pass, fn, skd_opt_inline_function);
		}
	}
	for skd_slice_each(SKDIRFunction* const, elem, module->templates) {
		if (skd_ir_body(*elem)) {
			skd_ir_pass_run_function(&in.pass, *elem, skd_opt_inline_function);
		}
	}
	*inlined += in.inlined;
	skd_release_scratch_vec(ctx, in.allocas);
	skd_release_scratch_table(ctx, &in.undef_types);
	skd_release_scratch_vec(ctx, in.undefs);
	skd_release_scratch_vec(ctx, in.edges);
	skd_release_scratch_vec(ctx, in.map);
	skd_ir_pass_fini(&in.pass);
}

void skd_opt_inline(SKDIRModule* module, SKDLength* inlined, SKDContext* ctx) {
	skd_opt_inline_module(module, inlined, false, ctx);
}

void skd_opt_inline_always(SKDIRModule* module, SKDLength* inlined, SKDContext* ctx) {
	skd_opt_inline_module(module, inlined, true, ctx);
}
