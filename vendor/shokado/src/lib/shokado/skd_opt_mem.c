#include "skd_opt.h"
#include "skd_system.h"
#include "skd_context.h"
#include "skd_arena.h"
#include "skd_table.h"
#include "skd_type.h"
#include "skd_ir.h"
#include "skd_opt_pass.h"

typedef struct SKDOptMemory       SKDOptMemory;
typedef struct SKDOptMemoryNode   SKDOptMemoryNode;
typedef struct SKDOptMemoryFact   SKDOptMemoryFact;
typedef struct SKDOptNarrow       SKDOptNarrow;
typedef struct SKDOptNarrowMember SKDOptNarrowMember;
typedef struct SKDOptNarrowStep   SKDOptNarrowStep;

#define SKD_OPT_MEMORY_GLOBAL (0xffffffffull << 32)

struct SKDOptMemoryNode {
	SKDIROperand value;
	SKDIRInst*   stored;
	SKDUint32    parent;
	SKDUint32    alias;
	SKDUint32    value_at;
	SKDUint32    stored_at;
	SKDUint32    stored_calls;
	SKDUint32    subtree[2];
	SKDUint32    direct[2];
	SKDBool      listed;
};

struct SKDOptMemoryFact {
	SKDUint32    node;
	SKDIROperand value;
};

// Arrays here are backed by SKDIRPass::scratch.
struct SKDOptMemory {
	SKDIRPass                           pass;
	SKDMap(SKDUint64, SKDOptMemoryNode) nodes;
	SKDUint32*                          at;
	SKDUint32*                          touched;
	SKDOptMemoryFact*                   saved;
	SKDLength                           n_touched;
	SKDLength                           n_saved;
	SKDLength                           loads; // count of loads replaced by a known value
	SKDUint32                           calls;
	SKDOptFlags                         flags;
};

struct SKDOptNarrowMember {
	SKDIRValue access;
	SKDIRValue load;
};

struct SKDOptNarrowStep {
	SKDIRValue value;   // member of a narrowed load that is narrowed too
	SKDIRValue pointer; // access to that member
};

// Arrays here are backed by SKDIRPass::scratch.
struct SKDOptNarrow {
	SKDIRPass                             pass;
	SKDIRValue*                           users;    // first constant extract out of each value, by result
	SKDIRValue*                           next;     // next constant extract out of the same value
	SKDUint64*                            reads;    // lanes read out of each value through constant extracts
	SKDOptNarrowStep*                     work;
	SKDBitset                             direct;   // values read by anything but a constant extract
	SKDMap(SKDUint64, SKDOptNarrowMember) members;  // of one value by member index, backed by a scratch arena of the context
	SKDMap(const SKDType*, SKDUint64)     counts;   // lanes per type, backed by a scratch arena of the context
	SKDVec(const SKDIRBlock*)             chain;    // blocks of the chains being counted, backed by a scratch arena of the context
	SKDLength                             pending;
	SKDLength                             narrowed; // count of loads narrowed
};

static void skd_opt_memory_invalidate(SKDOptMemory* memory) {
	for (SKDLength n = memory->n_touched, i = 0; i < n; i++) {
		SKDOptMemoryNode* const node = &memory->nodes.values[memory->touched[i]];
		node->value = SKD_IR_NONE;
		node->stored = SKD_NULLPTR;
		node->listed = false;
	}
	memory->n_touched = 0;
}

static SKDUint32 skd_opt_memory_intern(SKDOptMemory* memory, SKDUint64 key, SKDUint32 parent,
                                       SKDBool exact)
{
	SKDUint32 found = (SKDUint32)skd_vec_length(memory->nodes.values);
	if (!skd_map_find(skd_u64, &memory->nodes, key, &found)) {
		const SKDUint32 alias = exact ? found : memory->nodes.values[parent].alias;
		const SKDOptMemoryNode node = {
			SKD_IR_NONE, SKD_NULLPTR, parent, alias, 0, 0, 0, { 0, 0 }, { 0, 0 }, false
		};
		skd_map_insert(memory->pass.ctx, skd_u64, &memory->nodes, key, node);
	}
	return found;
}

static SKDUint32 skd_opt_memory_node(SKDOptMemory* memory, SKDIRValue value) {
	if (!memory->at[value]) {
		memory->at[value] = skd_opt_memory_intern(memory, value, 0, true);
	}
	return memory->at[value];
}

static void skd_opt_memory_intern_access(SKDOptMemory* memory, const SKDIRInst* inst) {
	const SKDIRValue value = skd_ir_result(inst);
	const SKDUint32 base = skd_opt_memory_node(memory, skd_ir_index(inst, 0));
	const SKDBool exact = memory->nodes.values[base].alias == base
	                   && skd_ir_is_constant(memory->pass.function, inst, 1);
	const SKDUint64 key = exact ? (SKDUint64)base << 32 | skd_ir_index(inst, 1) : value;
	memory->at[value] = skd_opt_memory_intern(memory, key, base, exact);
}

static SKDUint32 skd_opt_memory_version(const SKDOptMemory* memory, SKDUint32 node, SKDBool store) {
	const SKDOptMemoryNode* const nodes = memory->nodes.values;
	const SKDUint32 alias = nodes[node].alias;
	SKDUint32 version = nodes[alias].subtree[store];
	for (SKDUint32 up = nodes[alias].parent; up; up = nodes[up].parent) {
		version += nodes[up].direct[store];
	}
	return version;
}

static SKDBool skd_opt_memory_is_current(const SKDOptMemory* memory, SKDUint32 at) {
	const SKDOptMemoryNode* const node = &memory->nodes.values[at];
	return !skd_ir_is_none(node->value) && node->value_at == skd_opt_memory_version(memory, at, true);
}

static void skd_opt_memory_bump(SKDOptMemory* memory, SKDUint32 node, SKDBool store) {
	SKDOptMemoryNode* const nodes = memory->nodes.values;
	const SKDUint32 alias = nodes[node].alias;
	nodes[alias].direct[store]++;
	for (SKDUint32 up = alias; up; up = nodes[up].parent) {
		nodes[up].subtree[store]++;
	}
}

// Each access path is a node, made from the node above it and a constant index. A store to a node
// changes the nodes above it and under it, as a store to v changes v.x and a store to v.x changes
// v. Nodes count the loads and stores at or under them and exactly at them. A known value is
// current while the count under its node and the counts exactly at the nodes above it are
// unchanged. An index that is dynamic or out of range stands for the whole node above it. Stores
// a later load could read are not dead.
static void skd_opt_memory_access(SKDOptMemory* memory, SKDIRInst* inst, SKDBool store) {
	const SKDIROperand value = store ? skd_ir_operand(inst, 1) : skd_ir_value(skd_ir_result(inst));
	const SKDBool rle = (memory->flags & SKD_OPT_RLE) != 0;
	const SKDUint32 at = skd_opt_memory_node(memory, skd_ir_index(inst, 0));
	SKDOptMemoryNode* const node = &memory->nodes.values[at];
	if (!store && rle && skd_opt_memory_is_current(memory, at)) {
		// store p, v; load p -> v, and load p; load p -> the first load
		skd_ir_pass_replace(&memory->pass, value.word, node->value);
		memory->loads++;
		return;
	}
	if (store && (memory->flags & SKD_OPT_DSE)) {
		// store p, a; store p, b -> store p, b
		const SKDUint32 reads = skd_opt_memory_version(memory, at, false);
		if (node->stored && node->stored_at == reads && node->stored_calls == memory->calls) {
			skd_ir_inst_nop(node->stored);
			memory->pass.changed++;
		}
		node->stored = inst;
		node->stored_at = reads;
		node->stored_calls = memory->calls;
	}
	skd_opt_memory_bump(memory, at, store);
	if (!node->listed) {
		node->listed = true;
		memory->touched[memory->n_touched++] = at;
	}
	if (rle) {
		node->value = value;
		node->value_at = skd_opt_memory_version(memory, at, true);
	}
}

static void skd_opt_memory_block(SKDOptMemory* memory, SKDIRBlock* block);

static void skd_opt_memory_nest(SKDOptMemory* memory, const SKDIRInst* inst) {
	const SKDUint32 n_blocks = skd_ir_opcode_blocks(skd_ir_opcode(inst));
	const SKDLength mark = memory->n_saved;
	for (SKDLength n = skd_ir_is_if(skd_ir_opcode(inst)) ? memory->n_touched : 0, i = 0; i < n; i++) {
		const SKDUint32 at = memory->touched[i];
		const SKDOptMemoryNode* const node = &memory->nodes.values[at];
		if (memory->n_saved >= memory->pass.values) {
			break;
		} else if (skd_opt_memory_is_current(memory, at)) {
			memory->saved[memory->n_saved++] = skd_agg(SKDOptMemoryFact){ at, node->value };
		}
	}
	skd_opt_memory_invalidate(memory);
	for (SKDUint32 i = 0; i < n_blocks; i++) {
		for (SKDLength j = mark; j < memory->n_saved; j++) {
			const SKDUint32 at = memory->saved[j].node;
			SKDOptMemoryNode* const node = &memory->nodes.values[at];
			node->value = memory->saved[j].value;
			node->value_at = skd_opt_memory_version(memory, at, true);
			node->listed = true;
			memory->touched[memory->n_touched++] = at;
		}
		skd_opt_memory_block(memory, skd_ir_block(memory->pass.function, inst, i));
	}
	memory->n_saved = mark;
}

// Images are not tracked as memory. Other memory may change across a loop or a call to a function
// with effects. Stores followed by a call that reads memory are not removed. What was known before
// an if is known again at the start of each arm. Everything known is forgotten at the end of every
// nested block.
static void skd_opt_memory_block(SKDOptMemory* memory, SKDIRBlock* block) {
	for (; block; block = skd_ir_next(memory->pass.function, block)) {
		for skd_slice_each(SKDIRSlot, elem, block->insts) {
			skd_ir_pass_rewrite(&memory->pass, elem);
			SKDIRInst* const inst = elem->inst;
			const SKDIROpcode opcode = skd_ir_opcode(inst);
			const SKDUint16 effect = skd_ir_pass_effect_of(memory->pass.effects, inst);
			if (opcode == SKD_IR_GLOBAL) {
				const SKDUint64 key = SKD_OPT_MEMORY_GLOBAL | skd_ir_index(inst, 0);
				memory->at[skd_ir_result(inst)] = skd_opt_memory_intern(memory, key, 0, true);
			} else if (opcode == SKD_IR_ACCESS) {
				skd_opt_memory_intern_access(memory, inst);
			} else if (opcode == SKD_IR_LOAD || opcode == SKD_IR_STORE) {
				skd_opt_memory_access(memory, inst, opcode == SKD_IR_STORE);
			} else if (opcode == SKD_IR_CALL && !(effect & SKD_IR_PASS_EFFECT_IMPURE)) {
				memory->calls += (effect & SKD_IR_PASS_EFFECT_READS) != 0;
			} else if (effect & SKD_IR_PASS_EFFECT_IMPURE && opcode != SKD_IR_IMGSTORE
			        && opcode != SKD_IR_BR)
			{
				skd_opt_memory_nest(memory, inst);
			}
		}
	}
	skd_opt_memory_invalidate(memory);
}

static void skd_opt_memory_function(SKDIRPass* pass) {
	SKDContext* const ctx = pass->ctx;
	SKDOptMemory* const memory = (SKDOptMemory*)pass;
	const SKDAllocator* const allocator = &pass->scratch->allocator;
	memory->at = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint32, pass->values, true);
	memory->touched = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint32, pass->values, true);
	memory->saved = SKD_ALLOC_ARRAY(ctx, allocator, SKDOptMemoryFact, pass->values, true);
	skd_map_clear(&memory->nodes);
	skd_opt_memory_intern(memory, 0, 0, true);
	skd_opt_memory_block(memory, skd_ir_body(pass->function));
}

static SKDBool skd_opt_narrow_is_member(const SKDIRFunction* fn, const SKDIRInst* inst) {
	return skd_ir_opcode(inst) == SKD_IR_EXTRACT && skd_ir_is_constant(fn, inst, 1);
}

static SKDBool skd_opt_narrow_scan(void* udata, SKDIRInst* inst) {
	SKDOptNarrow* const narrow = (SKDOptNarrow*)udata;
	const SKDIRValues operands = skd_ir_operands(inst);
	const SKDBool member = skd_opt_narrow_is_member(narrow->pass.function, inst);
	for (SKDLength n = member ? 0 : skd_slice_length(operands), i = 0; i < n; i++) {
		if (!skd_ir_is_literal_at(inst, i)) {
			skd_bitset_mark(&narrow->direct, skd_slice_load(operands, i));
		}
	}
	return true;
}

// Count the scalars of a type. Counts saturate well below where a percentage of them would
// overflow.
static SKDUint64 skd_opt_narrow_count_lanes(SKDOptNarrow* narrow, const SKDType* type) {
	const SKDUint64 cap = (SKDUint64)1 << 56;
	SKDUint64 lanes = 1;
	SKDUint32 found = 0;
	if (skd_map_find(skd_pointer, &narrow->counts, type, &found)) {
		return narrow->counts.values[found];
	} else if (skd_type_is_vector_or_matrix(type)) {
		lanes = skd_type_lanes(type);
	} else if (skd_type_is_sequence(type)) {
		const SKDUint64 part = skd_opt_narrow_count_lanes(narrow, skd_type_elem(type));
		lanes = part != 0 && skd_type_length(type) > cap / part ? cap : skd_type_length(type) * part;
	} else if (type->kind == SKD_TYPE_KIND_STRUCT) {
		lanes = 0;
		for (SKDLength n = skd_type_length(type), i = 0; i < n; i++) {
			lanes += skd_opt_narrow_count_lanes(narrow, skd_type_member(type, i));
			lanes = SKD_MIN(lanes, cap);
		}
	}
	skd_map_insert(narrow->pass.ctx, skd_pointer, &narrow->counts, type, lanes);
	return lanes;
}

static SKDBool skd_opt_narrow_is_split(SKDOptNarrow* narrow, SKDIRValue value) {
	const SKDType* const type = skd_slice_addr(narrow->pass.function->values, value)->type;
	if (type->kind != SKD_TYPE_KIND_STRUCT && !skd_type_is_sequence(type)) {
		return false;
	} else if (skd_type_is_generic(type) || narrow->users[value] == SKD_IR_VALUE_NONE) {
		return false;
	} else if (skd_bitset_test(&narrow->direct, value)) {
		return false;
	}
	const SKDUint64 n_lanes = skd_opt_narrow_count_lanes(narrow, type);
	return narrow->reads[value] * 100 < n_lanes * SKD_OPT_NARROW_SHARE;
}

// Count reads walking backwards since extracts out of a value come after it. Every extract out of
// an extract is then listed and counted before the walk reaches it.
static void skd_opt_narrow_count_reads(SKDOptNarrow* narrow, const SKDIRBlock* block);

static void skd_opt_narrow_count_block(SKDOptNarrow* narrow, const SKDIRBlock* block) {
	const SKDIRFunction* const fn = narrow->pass.function;
	const SKDIRValueInfo* const values = skd_slice_data(fn->values);
	for (SKDLength i = skd_slice_length(block->insts); i-- != 0;) {
		const SKDIRInst* const inst = skd_slice_addr(block->insts, i)->inst;
		for (SKDUint32 j = skd_ir_opcode_blocks(skd_ir_opcode(inst)); j-- != 0;) {
			skd_opt_narrow_count_reads(narrow, skd_ir_block(fn, inst, j));
		}
		if (!skd_opt_narrow_is_member(narrow->pass.function, inst)) {
			continue;
		}
		const SKDIRValue value = *skd_slice_data(skd_ir_operands(inst));
		const SKDIRValue result = skd_ir_result(inst);
		SKDUint64* const reads = &narrow->reads[value];
		narrow->next[result] = narrow->users[value];
		narrow->users[value] = result;
		*reads += skd_opt_narrow_is_split(narrow, result)
			? narrow->reads[result]
			: skd_opt_narrow_count_lanes(narrow, values[result].type);
		*reads = SKD_MIN(*reads, (SKDUint64)1 << 56);
	}
}

static void skd_opt_narrow_count_reads(SKDOptNarrow* narrow, const SKDIRBlock* block) {
	SKDContext* const ctx = narrow->pass.ctx;
	const SKDLength mark = skd_vec_length(narrow->chain);
	for (; block; block = skd_ir_next(narrow->pass.function, block)) {
		skd_vec_push(ctx, narrow->chain, block);
	}
	for (SKDLength i = skd_vec_length(narrow->chain); i-- != mark;) {
		skd_opt_narrow_count_block(narrow, narrow->chain[i]);
	}
	skd_vec_resize(ctx, narrow->chain, mark);
}

// extract(load p), $k -> load(access p, $k), when fewer than SKD_OPT_NARROW_SHARE percent of the
// lanes loaded are read. Members read the same way are narrowed again through their access.
static void skd_opt_narrow_step(SKDOptNarrow* narrow, SKDIRBlock* block, SKDLength at,
                                SKDIRValue value, SKDIRValue pointer)
{
	SKDIRFunction* const fn = narrow->pass.function;
	SKDIREditor* const editor = &narrow->pass.editor;
	skd_map_clear(&narrow->members);
	for (SKDIRValue user = narrow->users[value]; user != SKD_IR_VALUE_NONE;
		user = narrow->next[user])
	{
		SKDIRInst* const inst = skd_ir_value_def(fn, user);
		const SKDType* const type = skd_slice_addr(fn->values, user)->type;
		const SKDUint32 id = skd_ir_index(inst, 1);
		const SKDOptNarrowMember none = { SKD_IR_VALUE_NONE, SKD_IR_VALUE_NONE };
		SKDUint32 found = (SKDUint32)skd_vec_length(narrow->members.values);
		if (!skd_map_find(skd_u64, &narrow->members, id, &found)) {
			skd_map_insert(narrow->pass.ctx, skd_u64, &narrow->members, id, none);
		}
		const SKDBool split = skd_opt_narrow_is_split(narrow, user);
		SKDOptNarrowMember* const member = &narrow->members.values[found];
		if (member->access == SKD_IR_VALUE_NONE) {
			const SKDType* const space = skd_type_space_of(skd_ir_edit_type(editor, pointer));
			const SKDIROperand operands[2] = { skd_ir_value(pointer), skd_ir_literal(id) };
			const SKDType* access = SKD_NULLPTR;
			skd_type_intern_ref_in(&narrow->pass.module->types, narrow->pass.ctx, type, space,
				&access);
			member->access = skd_ir_edit_insert(editor, block, at, SKD_IR_ACCESS, access, operands, 2);
		}
		if (split) {
			narrow->work[narrow->pending++] = skd_agg(SKDOptNarrowStep){ user, member->access };
		} else {
			if (member->load == SKD_IR_VALUE_NONE) {
				const SKDIROperand operand = skd_ir_value(member->access);
				member->load = skd_ir_edit_insert(editor, block, at, SKD_IR_LOAD, type, &operand, 1);
			}
			skd_ir_pass_replace(&narrow->pass, user, skd_ir_value(member->load));
		}
		skd_ir_inst_erase(narrow->pass.module, fn, inst);
		skd_ir_inst_nop(inst);
	}
}

static void skd_opt_narrow_inst(SKDOptNarrow* narrow, SKDIRBlock* block, SKDLength at,
                                SKDIRInst* load)
{
	const SKDIRValue value = skd_ir_result(load);
	if (!skd_opt_narrow_is_split(narrow, value)) {
		return;
	}
	skd_opt_narrow_step(narrow, block, at, value, skd_ir_index(load, 0));
	skd_ir_inst_erase(narrow->pass.module, narrow->pass.function, load);
	skd_ir_inst_nop(load);
	narrow->narrowed++;
	while (narrow->pending != 0) {
		const SKDOptNarrowStep step = narrow->work[--narrow->pending];
		skd_opt_narrow_step(narrow, block, at, step.value, step.pointer);
	}
}

static void skd_opt_narrow_block(SKDOptNarrow* narrow, SKDIRBlock* block) {
	for (; block; block = skd_ir_next(narrow->pass.function, block)) {
		for skd_slice_enumerate(at, block->insts) {
			SKDIRInst* const inst = skd_slice_addr(block->insts, at)->inst;
			const SKDIROpcode opcode = skd_ir_opcode(inst);
			if (opcode == SKD_IR_LOAD) {
				skd_opt_narrow_inst(narrow, block, at, inst);
			}
			for (SKDUint32 m = skd_ir_opcode_blocks(opcode), j = 0; j < m; j++) {
				skd_opt_narrow_block(narrow, skd_ir_block(narrow->pass.function, inst, j));
			}
		}
	}
}

static void skd_opt_narrow_function(SKDIRPass* pass) {
	SKDContext* const ctx = pass->ctx;
	SKDOptNarrow* const narrow = (SKDOptNarrow*)pass;
	const SKDAllocator* const allocator = &pass->scratch->allocator;
	narrow->users = SKD_ALLOC_ARRAY(ctx, allocator, SKDIRValue, pass->values, true);
	narrow->next = SKD_ALLOC_ARRAY(ctx, allocator, SKDIRValue, pass->values, true);
	narrow->reads = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint64, pass->values, true);
	narrow->work = SKD_ALLOC_ARRAY(ctx, allocator, SKDOptNarrowStep, pass->values, false);
	skd_bitset_init(ctx, &narrow->direct, allocator, pass->values);
	skd_ir_visit(pass->function, skd_ir_body(pass->function), skd_opt_narrow_scan, narrow);
	pass->drop_undefs = true;
	skd_opt_narrow_count_reads(narrow, skd_ir_body(pass->function));
	skd_opt_narrow_block(narrow, skd_ir_body(pass->function));
}

static void skd_opt_narrow(SKDIRModule* module, SKDLength* narrowed, SKDContext* ctx) {
	SKDOptNarrow narrow;
	skd_memory_fill(&narrow, 0, sizeof narrow);
	skd_ir_pass_init(&narrow.pass, module, ctx);
	skd_acquire_scratch_map(narrow.pass.ctx, &narrow.members, 16);
	skd_acquire_scratch_map(narrow.pass.ctx, &narrow.counts, 16);
	narrow.chain = skd_acquire_scratch_vec(narrow.pass.ctx, const SKDIRBlock*, 16);
	skd_ir_pass_run(&narrow.pass, skd_opt_narrow_function);
	*narrowed += narrow.narrowed;
	skd_release_scratch_vec(ctx, narrow.chain);
	skd_release_scratch_map(ctx, &narrow.counts);
	skd_release_scratch_map(ctx, &narrow.members);
	skd_ir_pass_fini(&narrow.pass);
}

static void skd_opt_memory(SKDIRModule* module, SKDOptFlags flags, SKDLength* stores,
                           SKDLength* loads, SKDContext* ctx)
{
	SKDOptMemory memory;
	skd_memory_fill(&memory, 0, sizeof memory);
	memory.flags = flags;
	skd_ir_pass_init(&memory.pass, module, ctx);
	skd_ir_pass_effects(&memory.pass);
	skd_acquire_scratch_map(memory.pass.ctx, &memory.nodes, 16);
	skd_ir_pass_run(&memory.pass, skd_opt_memory_function);
	*stores += memory.pass.changed - memory.loads;
	*loads += memory.loads;
	skd_release_scratch_map(ctx, &memory.nodes);
	skd_ir_pass_fini(&memory.pass);
}

// Narrowing runs last since loads forwarded by RLE need no narrowing and narrowed loads could no
// longer be forwarded. Dead reads count as reads in narrowing.
void skd_opt_mem(SKDIRModule* module, SKDOptFlags flags, SKDOptStats* stats, SKDContext* ctx) {
	if (flags & (SKD_OPT_RLE | SKD_OPT_DSE)) {
		skd_opt_memory(module, flags, &stats->dse, &stats->rle, ctx);
	}
	if (flags & SKD_OPT_NARROW) {
		skd_opt_narrow(module, &stats->narrow, ctx);
	}
}
