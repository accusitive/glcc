#include "skd_opt.h"
#include "skd_system.h"
#include "skd_context.h"
#include "skd_type.h"
#include "skd_ir.h"
#include "skd_opt_pass.h"

typedef struct SKDOptPromote     SKDOptPromote;
typedef struct SKDOptChange      SKDOptChange;
typedef struct SKDOptMerge       SKDOptMerge;
typedef struct SKDOptCarry       SKDOptCarry;
typedef struct SKDOptPromoteLoop SKDOptPromoteLoop;
typedef struct SKDOptLoopStores  SKDOptLoopStores;

#define SKD_OPT_CANDIDATE 0xffffffffu
struct SKDOptChange {
	SKDUint32    slot;
	SKDIROperand previous;
};

struct SKDOptMerge {
	SKDUint32    slot;
	SKDLength    previous; // merge_at of the slot before this merge
	SKDIROperand entry;
	SKDIROperand arm[2];   // { then, else }
};

struct SKDOptCarry {
	SKDUint32  slot;
	SKDIRInst* head; // PHI for the slot at the top of the body
	SKDIRInst* exit; // PHI for the slot after the loop, when there are breaks
};

struct SKDOptPromoteLoop {
	SKDLength start; // into SKDOptPromote::carried
	SKDLength n_carried;
};

struct SKDOptLoopStores {
	SKDUint32 first;
	SKDUint32 last;
	SKDUint32 enter;
	SKDUint32 exit;
	SKDBool   unrolled;
};

struct SKDOptPromote {
	SKDIRPass                 pass;
	SKDLength                 promoted;
	SKDUint32*                slot_of;       // backed by SKDIRPass::scratch
	SKDUint32*                first_load;    // DFS timestamp of first load per value, backed by the same arena as slot_of
	SKDUint32*                last_load;     // DFS timestamp of last load per value, backed by the same arena as slot_of
	SKDUint32*                slot_first;    // DFS timestamp of first load per slot, backed by the same arena as slot_of
	SKDUint32*                slot_last;     // DFS timestamp of last load per slot, backed by the same arena as slot_of
	SKDUint32*                carried_depth; // active enclosing loops carrying each slot, backed by the same arena as slot_of
	SKDUint32                 clock;
	SKDIROperand*             current;       // backed by the same arena as slot_of
	const SKDType**           types;         // backed by the same arena as slot_of
	SKDUint32*                seen;          // backed by the same arena as slot_of
	SKDLength*                merge_at;      // last merge position of each slot, backed by the same arena as slot_of
	SKDUint32                 stamp;
	SKDVec(SKDOptChange)      trail;         // backed by a scratch arena of the context
	SKDVec(SKDOptMerge)       merges;        // backed by a scratch arena of the context
	SKDVec(SKDOptCarry)       carried;       // backed by a scratch arena of the context
	SKDVec(SKDOptPromoteLoop) loops;         // backed by a scratch arena of the context
	SKDOptLoopStores*         ranges;        // stores and load intervals per block, backed by the same arena as slot_of
	SKDVec(SKDIRValue)        stores;        // pointer of every store, in the order of the walk, backed by a scratch arena of the context
};

static void skd_opt_promote_block(SKDOptPromote* promote, SKDIRBlock* block);

static SKDBool skd_opt_is_promotable_loop(const SKDOptPromote* promote, const SKDIRInst* inst);

static void skd_opt_find_stores(SKDOptPromote* promote, const SKDIRBlock* block, SKDUint32 loop,
                                SKDBool unrolled)
{
	const SKDIRFunction* const fn = promote->pass.function;
	SKDOptLoopStores* const loops = promote->ranges;
	for (; block; block = skd_ir_next(fn, block)) {
		for skd_slice_each(const SKDIRSlot, elem, block->insts) {
			const SKDIRInst* const inst = elem->inst;
			const SKDIROpcode opcode = skd_ir_opcode(inst);
			const SKDBool access = opcode == SKD_IR_LOAD || opcode == SKD_IR_STORE;
			if (opcode == SKD_IR_STORE) {
				skd_vec_push(promote->pass.ctx, promote->stores, skd_ir_index(inst, 0));
			} else if (opcode == SKD_IR_LOAD) {
				const SKDIRValue pointer = skd_ir_index(inst, 0);
				const SKDUint32 time = ++promote->clock;
				if (promote->first_load[pointer] == 0) {
					promote->first_load[pointer] = time;
				}
				promote->last_load[pointer] = time;
			}
			for skd_slice_enumerate(i, skd_ir_operands(inst)) {
				if ((i != 0 || !access) && !skd_ir_is_literal_at(inst, i)) {
					promote->slot_of[skd_ir_index(inst, i)] = 0;
				}
			}
			loops[loop].unrolled |= unrolled && (opcode == SKD_IR_BREAK || opcode == SKD_IR_CONTINUE);
			for (SKDUint32 m = skd_ir_opcode_blocks(opcode), j = 0; j < m; j++) {
				const SKDUint32 arm = skd_ir_block_of(inst, j);
				const SKDBool nested = opcode == SKD_IR_LOOP;
				loops[arm].first = (SKDUint32)skd_vec_length(promote->stores);
				loops[arm].enter = promote->clock;
				skd_opt_find_stores(promote, skd_ir_block(fn, inst, j), nested ? arm : loop,
					!nested && (unrolled || opcode == SKD_IR_LOOP_CONST));
				loops[arm].last = (SKDUint32)skd_vec_length(promote->stores);
				loops[arm].exit = promote->clock;
			}
			if ((opcode == SKD_IR_LOOP || opcode == SKD_IR_LOOP_CONST)
			 && !skd_opt_is_promotable_loop(promote, inst))
			{
				const SKDOptLoopStores range = loops[skd_ir_block_of(inst, 0)];
				for (SKDUint32 i = range.first; i < range.last; i++) {
					promote->slot_of[promote->stores[i]] = 0;
				}
			}
		}
	}
}

static SKDBool skd_opt_is_promotable_loop(const SKDOptPromote* promote, const SKDIRInst* inst) {
	const SKDIRFunction* const fn = promote->pass.function;
	const SKDIRBlock* const body = skd_ir_block(fn, inst, 0);
	if (skd_ir_opcode(inst) != SKD_IR_LOOP) {
		return false;
	} else if (body->continues + 1 > SKD_IR_LIMIT || body->breaks > SKD_IR_LIMIT) {
		return false;
	}
	return !promote->ranges[skd_ir_block_of(inst, 0)].unrolled;
}

static void skd_opt_assign_slot(SKDOptPromote* promote, SKDUint32 slot, SKDIROperand value) {
	const SKDOptChange change = { slot, promote->current[slot] };
	promote->current[slot] = value;
	skd_vec_push(promote->pass.ctx, promote->trail, change);
}

static void skd_opt_undo(SKDOptPromote* promote, SKDLength mark) {
	while (skd_vec_length(promote->trail) > mark) {
		const SKDOptChange change = skd_vec_pop(promote->trail);
		promote->current[change.slot] = change.previous;
	}
}

static void skd_opt_collect(SKDOptPromote* promote, SKDLength mark, SKDLength base, SKDLength arm) {
	for (SKDLength n = skd_vec_length(promote->trail), i = mark; i < n; i++) {
		const SKDOptChange change = promote->trail[i];
		const SKDLength size = skd_vec_length(promote->merges);
		SKDLength at = promote->merge_at[change.slot];
		SKDOptMerge merge;
		// Indices used by merges are restored after every if. An index outside the merges of this if,
		// or one for another slot, means there is no merge for the slot yet. The value before the first
		// change after the mark is the one from before the if. Both arms start from it.
		if (at < base || at >= size || promote->merges[at].slot != change.slot) {
			merge.slot = change.slot;
			merge.previous = at;
			merge.entry = merge.arm[0] = merge.arm[1] = change.previous;
			skd_vec_push(promote->pass.ctx, promote->merges, merge);
			promote->merge_at[change.slot] = at = size;
		}
		promote->merges[at].arm[arm] = promote->current[change.slot];
	}
}

// if c { store p, a } else { store p, b } -> if c {} else {}; v = phi a, b
static void skd_opt_promote_if(SKDOptPromote* promote, SKDIRBlock* block, SKDLength at) {
	const SKDIRFunction* const fn = promote->pass.function;
	SKDIREditor* const editor = &promote->pass.editor;
	const SKDIRInst* const branch = skd_slice_addr(block->insts, at)->inst;
	SKDIRBlock* const arms[2] = { skd_ir_block(fn, branch, 0), skd_ir_block(fn, branch, 1) };
	const SKDBool yields[2] = { skd_ir_block_yields(fn, arms[0]), skd_ir_block_yields(fn, arms[1]) };
	const SKDLength mark = skd_vec_length(promote->trail);
	const SKDLength base = skd_vec_length(promote->merges);
	const SKDUint32 if_enter = promote->ranges[skd_ir_block_of(branch, 0)].enter;
	const SKDUint32 if_exit = promote->ranges[skd_ir_block_of(branch, 1)].exit;
	for (SKDLength i = 0; i < 2; i++) {
		skd_opt_promote_block(promote, arms[i]);
		if (yields[i]) {
			skd_opt_collect(promote, mark, base, i);
		}
		skd_opt_undo(promote, mark);
	}
	for (SKDLength n = skd_vec_length(promote->merges), i = base; i < n; i++) {
		const SKDOptMerge merge = promote->merges[i];
		const SKDUint32 slot = merge.slot;
		const SKDUint32 first = promote->slot_first[slot];
		const SKDUint32 last = promote->slot_last[slot];
		SKDIROperand operands[2];
		promote->merge_at[slot] = merge.previous;
		if (skd_ir_is_none(merge.entry)
		 || (promote->carried_depth[slot] == 0
		  && (last == 0 || (first > if_enter && last <= if_exit))))
		{
			continue;
		}
		operands[0] = yields[0] ? merge.arm[0] : SKD_IR_NONE;
		operands[1] = yields[1] ? merge.arm[1] : SKD_IR_NONE;
		const SKDType* const type = promote->types[slot];
		const SKDIRValue value =
			skd_ir_edit_insert(editor, block, at + 1, SKD_IR_PHI, type, operands, 2);
		skd_opt_assign_slot(promote, slot, skd_ir_value(value));
	}
	skd_vec_resize(promote->pass.ctx, promote->merges, base);
}

static SKDBool skd_opt_is_stored(const SKDOptPromote* promote, SKDUint32 slot) {
	const SKDIROperand value = promote->current[slot];
	if (skd_ir_is_none(value)) {
		return false;
	} else if (value.literal || value.word > promote->pass.values) {
		return true;
	}
	return promote->slot_of[value.word] != slot;
}

static void skd_opt_collect_carries(SKDOptPromote* promote, SKDUint32 body) {
	const SKDOptLoopStores range = promote->ranges[body];
	for (SKDUint32 i = range.first; i < range.last; i++) {
		const SKDUint32 slot = promote->slot_of[promote->stores[i]];
		if (slot != 0 && promote->slot_last[slot] != 0 && skd_opt_is_stored(promote, slot)
		 && promote->seen[slot] != promote->stamp)
		{
			const SKDOptCarry carry = { slot, SKD_NULLPTR, SKD_NULLPTR };
			promote->seen[slot] = promote->stamp;
			skd_vec_push(promote->pass.ctx, promote->carried, carry);
		}
	}
}

static void skd_opt_bind(SKDOptPromote* promote, const SKDOptPromoteLoop* frame, SKDBool exit) {
	for (SKDLength n = frame->n_carried, i = 0; i < n; i++) {
		const SKDOptCarry* const carry = &promote->carried[frame->start + i];
		const SKDIRInst* const phi = exit ? carry->exit : carry->head;
		if (phi) {
			skd_opt_assign_slot(promote, carry->slot, skd_ir_value(skd_ir_result(phi)));
		}
	}
}

// loop { store p, f(load p) } -> loop { v = phi(p0, f(v)) ... continue }
static void skd_opt_promote_loop(SKDOptPromote* promote, SKDIRBlock* block, SKDLength at) {
	const SKDIRFunction* const fn = promote->pass.function;
	SKDIRBlock* const body = skd_ir_block(fn, skd_slice_addr(block->insts, at)->inst, 0);
	SKDIREditor* const editor = &promote->pass.editor;
	SKDContext* const ctx = editor->ctx;
	SKDOptPromoteLoop frame;
	frame.start = skd_vec_length(promote->carried);
	promote->stamp++;
	skd_opt_collect_carries(promote, skd_ir_block_of(skd_slice_addr(block->insts, at)->inst, 0));
	frame.n_carried = skd_vec_length(promote->carried) - frame.start;
	const SKDLength mark = skd_vec_length(promote->trail);
	const SKDLength edges = frame.n_carried != 0 ? SKD_MAX(body->continues, body->breaks) : 0;
	SKDIROperand* const operands = skd_alloca_array(&promote->pass.stack, SKDIROperand, edges + 1);
	for (SKDLength j = 1; j <= edges; j++) {
		operands[j] = SKD_IR_NONE;
	}
	for (SKDLength n = frame.n_carried, i = 0; i < n; i++) {
		SKDOptCarry* const carry = &promote->carried[frame.start + i];
		const SKDType* const type = promote->types[carry->slot];
		promote->carried_depth[carry->slot]++;
		operands[0] = promote->current[carry->slot];
		const SKDIRValue head =
			skd_ir_edit_insert(editor, body, 0, SKD_IR_PHI, type, operands, body->continues + 1);
		carry->head = skd_ir_edit_info(editor, head)->def;
		if (body->breaks != 0) {
			const SKDIRValue exit =
				skd_ir_edit_insert(editor, block, at + 1, SKD_IR_PHI, type, operands + 1, body->breaks);
			carry->exit = skd_ir_edit_info(editor, exit)->def;
		}
	}
	skd_opt_bind(promote, &frame, false);
	skd_vec_push(ctx, promote->loops, frame);
	skd_opt_promote_block(promote, body);
	(void)skd_vec_pop(promote->loops);
	for (SKDLength n = frame.n_carried, i = 0; i < n; i++) {
		promote->carried_depth[promote->carried[frame.start + i].slot]--;
	}
	skd_opt_undo(promote, mark);
	skd_opt_bind(promote, &frame, true);
	skd_vec_resize(ctx, promote->carried, frame.start);
}

static void skd_opt_promote_at(SKDOptPromote* promote, SKDIRBlock* block, SKDLength at) {
	SKDIRPass* const pass = &promote->pass;
	SKDIRSlot* const site = skd_slice_addr(block->insts, at);
	skd_ir_pass_rewrite(pass, site);
	SKDIRInst* const inst = site->inst;
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDBool access = opcode == SKD_IR_LOAD || opcode == SKD_IR_STORE;
	const SKDIRValue ref = access ? skd_ir_index(inst, 0) : skd_ir_result(inst);
	const SKDUint32 slot = opcode == SKD_IR_ALLOCA || access ? promote->slot_of[ref] : 0;
	if (slot != 0 && opcode == SKD_IR_ALLOCA) {
		// p = alloca -> p = undef, as the first value of the slot
		skd_ir_rebuild(pass->module, pass->ctx, pass->function, site, SKD_IR_UNDEF, SKD_NULLPTR, 0);
		skd_slice_addr(pass->function->values, ref)->type = promote->types[slot];
		skd_opt_assign_slot(promote, slot, skd_ir_value(ref));
	} else if (slot != 0 && opcode == SKD_IR_LOAD) {
		// load p -> nop, with uses of the load replaced by the current value of the slot
		skd_ir_pass_remove(pass, inst, promote->current[slot]);
	} else if (slot != 0) {
		// store p, v -> nop, with v as current value of the slot
		skd_opt_assign_slot(promote, slot, skd_ir_operand(inst, 1));
		skd_ir_inst_nop(inst);
	} else if (skd_ir_is_if(opcode)) {
		skd_opt_promote_if(promote, block, at);
	} else if (opcode == SKD_IR_LOOP) {
		skd_opt_promote_loop(promote, block, at);
	} else if (opcode == SKD_IR_LOOP_CONST) {
		const SKDLength mark = skd_vec_length(promote->trail);
		skd_opt_promote_block(promote, skd_ir_block(pass->function, inst, 0));
		skd_opt_undo(promote, mark);
	} else if (opcode == SKD_IR_BREAK || opcode == SKD_IR_CONTINUE) {
		const SKDOptPromoteLoop frame = skd_vec_last(promote->loops);
		const SKDBool next = opcode == SKD_IR_CONTINUE;
		const SKDLength edge = skd_ir_index(inst, 0) + next;
		for (SKDLength n = frame.n_carried, i = 0; i < n; i++) {
			const SKDOptCarry* const carry = &promote->carried[frame.start + i];
			SKDIRInst* const phi = next ? carry->head : carry->exit;
			skd_ir_store_operand(phi, edge, promote->current[carry->slot]);
		}
	}
}

static void skd_opt_promote_block(SKDOptPromote* promote, SKDIRBlock* block) {
	for (; block; block = skd_ir_next(promote->pass.function, block)) {
		for skd_slice_enumerate(at, block->insts) {
			skd_opt_promote_at(promote, block, at);
		}
	}
}

static void skd_opt_promote_function(SKDIRPass* pass) {
	SKDContext* const ctx = pass->ctx;
	SKDOptPromote* const promote = (SKDOptPromote*)pass;
	const SKDIRFunction* const fn = pass->function;
	const SKDIRValueInfos values = fn->values;
	const SKDAllocator* const allocator = &pass->scratch->allocator;
	SKDLength n_slots = 0;
	promote->slot_of = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint32, pass->values + 1, true);
	promote->first_load = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint32, pass->values + 1, true);
	promote->last_load = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint32, pass->values + 1, true);
	promote->types = SKD_ALLOC_ARRAY(ctx, allocator, const SKDType*, pass->values + 1, true);
	for (SKDLength n = skd_slice_length(values), i = 1; i < n; i++) {
		const SKDIRInst* const inst = skd_ir_value_def(fn, i);
		promote->slot_of[i] = inst && skd_ir_opcode(inst) == SKD_IR_ALLOCA ? SKD_OPT_CANDIDATE : 0;
	}
	promote->ranges = SKD_ALLOC_ARRAY(ctx, allocator, SKDOptLoopStores,
		skd_slice_length(fn->blocks), true);
	promote->clock = 0;
	skd_vec_clear(promote->stores);
	skd_opt_find_stores(promote, skd_ir_body(fn), 0, false);
	// Slots are numbered from one. Zero is for values left in memory.
	promote->slot_first = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint32, pass->values + 1, true);
	promote->slot_last = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint32, pass->values + 1, true);
	for (SKDLength n = skd_slice_length(values), i = 1; i < n; i++) {
		if (promote->slot_of[i] != SKD_OPT_CANDIDATE) {
			continue;
		}
		const SKDUint32 slot = (SKDUint32)++n_slots;
		promote->slot_of[i] = slot;
		promote->types[slot] = skd_type_nonref(skd_slice_addr(values, i)->type);
		promote->slot_first[slot] = promote->first_load[i];
		promote->slot_last[slot] = promote->last_load[i];
	}
	pass->drop_undefs = n_slots != 0;
	pass->changed += n_slots;
	promote->promoted += n_slots;
	if (n_slots == 0) {
		return;
	}
	// Promoted allocas become undefs where they stand, so the allocas left in memory have to be
	// put back at the top of the body when the edits end.
	pass->editor.rewritten = true;
	promote->current = SKD_ALLOC_ARRAY(ctx, allocator, SKDIROperand, n_slots + 1, true);
	promote->seen = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint32, n_slots + 1, true);
	promote->merge_at = SKD_ALLOC_ARRAY(ctx, allocator, SKDLength, n_slots + 1, true);
	promote->carried_depth = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint32, n_slots + 1, true);
	skd_opt_promote_block(promote, skd_ir_body(fn));
	skd_vec_clear(promote->trail);
}

static void skd_opt_promote_init(SKDOptPromote* promote, SKDIRModule* module, SKDContext* ctx) {
	skd_memory_fill(promote, 0, sizeof *promote);
	skd_ir_pass_init(&promote->pass, module, ctx);
	promote->trail = skd_acquire_scratch_vec(ctx, SKDOptChange, 64);
	promote->merges = skd_acquire_scratch_vec(ctx, SKDOptMerge, 16);
	promote->carried = skd_acquire_scratch_vec(ctx, SKDOptCarry, 16);
	promote->loops = skd_acquire_scratch_vec(ctx, SKDOptPromoteLoop, 8);
	promote->stores = skd_acquire_scratch_vec(ctx, SKDIRValue, 16);
}

static void skd_opt_promote_fini(SKDOptPromote* promote) {
	SKDContext* const ctx = promote->pass.ctx;
	skd_release_scratch_vec(ctx, promote->stores);
	skd_release_scratch_vec(ctx, promote->loops);
	skd_release_scratch_vec(ctx, promote->carried);
	skd_release_scratch_vec(ctx, promote->merges);
	skd_release_scratch_vec(ctx, promote->trail);
	skd_ir_pass_fini(&promote->pass);
}

void skd_opt_mem2reg(SKDIRModule* module, SKDLength* promoted, SKDContext* ctx) {
	SKDOptPromote promote;
	skd_opt_promote_init(&promote, module, ctx);
	skd_ir_pass_run(&promote.pass, skd_opt_promote_function);
	*promoted += promote.promoted;
	skd_opt_promote_fini(&promote);
}
