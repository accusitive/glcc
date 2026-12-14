#include "skd_opt.h"
#include "skd_system.h"
#include "skd_context.h"
#include "skd_type.h"
#include "skd_ir.h"
#include "skd_opt_pass.h"

typedef struct SKDOptLive  SKDOptLive;
typedef struct SKDOptReach SKDOptReach;

struct SKDOptLive {
	SKDIRPass   pass;
	SKDIRInst** insts;  // every instruction, numbered in preorder
	SKDUint32*  parent; // the nest around each instruction, plus 1, or 0 for the body
	SKDUint32*  heads;  // first of what a nest needs once it is live, plus 1
	SKDUint32*  next;   // next in that list, plus 1
	SKDUint32*  end;    // one past the last instruction inside each one
	SKDUint32*  defs;   // the instruction defining each value, plus 1
	SKDUint32*  work;
	SKDBitset   live;
	SKDLength   pending;
	SKDLength   n_insts;
	SKDLength   removed;
};

struct SKDOptReach {
	SKDBitset  functions;
	SKDBitset  globals;
	SKDUint32* function_ids;
	SKDUint32* global_ids;
};

static void skd_opt_dce_mark(SKDOptLive* live, SKDUint32 id) {
	if (skd_bitset_test(&live->live, id)) {
		return;
	}
	skd_bitset_mark(&live->live, id);
	live->work[live->pending++] = id;
}

static void skd_opt_dce_need(SKDOptLive* live, SKDUint32 nest, SKDUint32 id) {
	live->next[id] = live->heads[nest];
	live->heads[nest] = id + 1;
}

// Number instructions in preorder and record what each nest needs. PHIs after an if or loop belong
// to it since the value depends on the edge taken. Loops need the breaks and continues inside them.
// Nests need any if or loop inside them that does not fall through, or they would have no end.
static void skd_opt_dce_number(SKDOptLive* live, const SKDIRBlock* block, SKDUint32 parent,
                               SKDUint32 loop)
{
	const SKDIRFunction* const fn = live->pass.function;
	for (; block; block = skd_ir_next(fn, block)) {
		SKDUint32 owner = 0;
		for skd_slice_each(const SKDIRSlot, elem, block->insts) {
			SKDIRInst* const inst = elem->inst;
			const SKDIROpcode op = skd_ir_opcode(inst);
			const SKDIRValue result = skd_ir_result(inst);
			const SKDUint32 n_results = skd_ir_pass_results(&live->pass, inst);
			const SKDUint32 n_blocks = skd_ir_opcode_blocks(op);
			const SKDUint32 id = (SKDUint32)live->n_insts++;
			live->insts[id] = inst;
			owner = op == SKD_IR_PHI ? owner : 0;
			live->parent[id] = owner != 0 ? owner : parent;
			for (SKDUint32 j = 0; j < n_results; j++) {
				live->defs[result + j] = id + 1;
			}
			for (SKDUint32 j = 0; j < n_blocks; j++) {
				const SKDIRBlock* const child = skd_ir_block(fn, inst, j);
				skd_opt_dce_number(live, child, id + 1, op == SKD_IR_LOOP ? id + 1 : loop);
			}
			live->end[id] = (SKDUint32)live->n_insts;
			const SKDBool stops = n_blocks != 0 && !skd_ir_falls_through(fn, inst);
			const SKDUint16 effect = skd_ir_pass_effect_of(live->pass.effects, inst);
			if (op == SKD_IR_BREAK || op == SKD_IR_CONTINUE) {
				skd_opt_dce_need(live, loop - 1, id);
			} else if (stops && parent != 0) {
				skd_opt_dce_need(live, parent - 1, id);
			} else if (stops) {
				skd_opt_dce_mark(live, id);
			} else if (n_blocks == 0 && op != SKD_IR_YIELD && (effect & SKD_IR_PASS_EFFECT_IMPURE)) {
				skd_opt_dce_mark(live, id);
			}
			owner = n_blocks != 0 ? id + 1 : owner;
		}
	}
}

// Remove dead instructions from a block. Jumps are not removed since only the nest they end can be
// dead.
static SKDUint32 skd_opt_dce_sweep(SKDOptLive* live, SKDIRBlock* block, SKDUint32 cursor) {
	const SKDIRFunction* const fn = live->pass.function;
	for (; block; block = skd_ir_next(fn, block)) {
		SKDLength n_live = 0;
		for skd_slice_each(const SKDIRSlot, elem, block->insts) {
			const SKDIRInst* const inst = elem->inst;
			const SKDUint32 id = cursor++;
			if (!skd_bitset_test(&live->live, id) && skd_ir_opcode(inst) < SKD_IR_YIELD) {
				live->removed += live->end[id] - id;
				cursor = live->end[id];
				skd_ir_inst_erase(live->pass.module, live->pass.function, inst);
				continue;
			}
			for (SKDUint32 m = skd_ir_opcode_blocks(skd_ir_opcode(inst)), j = 0; j < m; j++) {
				cursor = skd_opt_dce_sweep(live, skd_ir_block(fn, inst, j), cursor);
			}
			skd_slice_store(block->insts, n_live++, *elem);
		}
		block->insts = skd_agg(SKDIRInsts){ skd_slice_data(block->insts), n_live };
	}
	return cursor;
}

static void skd_opt_dce_function(SKDIRPass* pass) {
	SKDContext* const ctx = pass->ctx;
	SKDOptLive* const live = (SKDOptLive*)pass;
	SKDIRFunction* const fn = pass->function;
	const SKDAllocator* const allocator = &pass->scratch->allocator;
	const SKDLength removed = live->removed;
	const SKDLength n_insts = skd_ir_summary(pass->module, fn, ctx)->insts;
	live->n_insts = 0;
	live->insts = SKD_ALLOC_ARRAY(ctx, allocator, SKDIRInst*, n_insts, true);
	live->parent = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint32, n_insts, true);
	live->heads = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint32, n_insts, true);
	live->next = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint32, n_insts, true);
	live->end = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint32, n_insts, true);
	live->work = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint32, n_insts, false);
	live->defs = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint32, pass->values, true);
	skd_bitset_init(ctx, &live->live, allocator, n_insts);
	skd_opt_dce_number(live, skd_ir_body(fn), 0, 0);
	// Mark the operand definitions of every live instruction, the nest around or owning it, and what
	// that nest needs.
	while (live->pending != 0) {
		const SKDUint32 id = live->work[--live->pending];
		const SKDIRInst* const inst = live->insts[id];
		const SKDIRValues operands = skd_ir_operands(inst);
		for skd_slice_enumerate(i, operands) {
			const SKDIRValue value = skd_slice_load(operands, i);
			if (!skd_ir_is_literal_at(inst, i) && live->defs[value] != 0) {
				skd_opt_dce_mark(live, live->defs[value] - 1);
			}
		}
		if (live->parent[id] != 0) {
			skd_opt_dce_mark(live, live->parent[id] - 1);
		}
		for (SKDUint32 at = live->heads[id]; at != 0; at = live->next[at - 1]) {
			skd_opt_dce_mark(live, at - 1);
		}
	}
	skd_opt_dce_sweep(live, skd_ir_body(fn), 0);
	if (live->removed != removed) {
		skd_ir_compact(ctx, fn, allocator);
	}
}

static SKDBool skd_opt_dce_moves(const SKDOptReach* reach, const SKDIRSummary* summary) {
	for (SKDLength i = 0; i < summary->count; i++) {
		const SKDUint32 id = summary->names[i];
		const SKDUint32* const ids = i < summary->calls ? reach->function_ids : reach->global_ids;
		if (ids[id] != id) {
			return true;
		}
	}
	return false;
}

// Pack live items to the front and renumber them.
static SKDLength skd_opt_dce_compact(const SKDBitset* live, SKDUint32* ids, void* data,
                                     SKDLength n_items, SKDLength* removed)
{
	void** const items = (void**)data;
	SKDLength n_live = 0;
	for (SKDLength i = 0; i < n_items; i++) {
		if (!skd_bitset_test(live, i)) {
			continue;
		}
		ids[i] = (SKDUint32)n_live;
		items[n_live++] = items[i];
	}
	*removed += n_items - n_live;
	return n_live;
}

static SKDBool skd_opt_dce_renumber(void* udata, SKDIRInst* inst) {
	const SKDOptReach* const reach = (const SKDOptReach*)udata;
	const SKDIROpcode op = skd_ir_opcode(inst);
	SKDUint32* const id = skd_slice_data(skd_ir_operands(inst));
	if (skd_ir_names_function(op)) {
		*id = reach->function_ids[*id];
	} else if (op == SKD_IR_GLOBAL) {
		*id = reach->global_ids[*id];
	}
	return true;
}

void skd_opt_globaldce(SKDIRModule* module, SKDLength* removed, SKDContext* ctx) {
	const SKDLength n_functions = skd_slice_length(module->functions);
	const SKDLength n_globals = skd_slice_length(module->globals);
	SKDArena* const scratch = skd_acquire_scratch(ctx);
	SKDOptReach reach;
	const SKDAllocator* const allocator = &scratch->allocator;
	skd_memory_fill(&reach, 0, sizeof reach);
	reach.function_ids = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint32, n_functions, true);
	reach.global_ids = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint32, n_globals, true);
	skd_bitset_init(ctx, &reach.functions, allocator, n_functions);
	skd_bitset_init(ctx, &reach.globals, allocator, n_globals);
	const SKDBool program = skd_string_length(module->name) == 0;
	for (SKDLength i = 0; i < n_functions; i++) {
		const SKDIRFunction* const fn = skd_slice_load(module->functions, i);
		const SKDBool exported = fn->symbol.linkage == SKD_IR_LINKAGE_EXPORT;
		if (!exported || (program && fn->stage == SKD_IR_STAGE_NONE)) {
			continue;
		}
		skd_bitset_mark(&reach.functions, i);
	}
	for (SKDLength i = 0; i < n_globals; i++) {
		const SKDIRGlobal* const global = skd_slice_load(module->globals, i);
		const SKDBool exported = global->symbol.linkage == SKD_IR_LINKAGE_EXPORT;
		if (global->storage != SKD_IR_STORAGE_CONSTANT || (exported && !program)) {
			skd_bitset_mark(&reach.globals, i);
		}
	}
	for skd_slice_each(SKDIRFunction* const, elem, module->templates) {
		const SKDIRSummary* const summary = skd_ir_summary(module, *elem, ctx);
		for (SKDLength i = 0; i < summary->count; i++) {
			skd_bitset_mark(i < summary->calls ? &reach.functions : &reach.globals, summary->names[i]);
		}
	}
	skd_ir_reach(module, &reach.functions, &reach.globals, ctx);
	SKDIRFunction** const fns = skd_slice_data(module->functions);
	const SKDLength live_fns =
		skd_opt_dce_compact(&reach.functions, reach.function_ids, fns, n_functions, removed);
	module->functions = skd_agg(SKDIRFunctions){ fns, live_fns };
	SKDIRGlobal** const vars = skd_slice_data(module->globals);
	const SKDLength live_vars =
		skd_opt_dce_compact(&reach.globals, reach.global_ids, vars, n_globals, removed);
	module->globals = skd_agg(SKDIRGlobals){ vars, live_vars };
	const SKDIRFunctions lists[2] = { module->functions, module->templates };
	if (live_fns == n_functions && live_vars == n_globals) {
		skd_release_scratch(ctx, scratch);
		return;
	}
	for (SKDLength i = 0; i < 2; i++) {
		for skd_slice_each(SKDIRFunction* const, elem, lists[i]) {
			if (skd_opt_dce_moves(&reach, skd_ir_summary(module, *elem, ctx))) {
				skd_ir_visit(*elem, skd_ir_body(*elem), skd_opt_dce_renumber, &reach);
				skd_ir_edited(module, *elem);
			}
		}
	}
	skd_release_scratch(ctx, scratch);
}

void skd_opt_dce(SKDIRModule* module, SKDLength* removed, SKDContext* ctx) {
	SKDOptLive live;
	skd_memory_fill(&live, 0, sizeof live);
	skd_ir_pass_init(&live.pass, module, ctx);
	skd_ir_pass_effects(&live.pass);
	skd_ir_pass_run(&live.pass, skd_opt_dce_function);
	*removed += live.removed;
	skd_ir_pass_fini(&live.pass);
	skd_opt_globaldce(module, removed, ctx);
}
