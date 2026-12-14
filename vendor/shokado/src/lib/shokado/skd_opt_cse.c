#include "skd_opt.h"
#include "skd_context.h"
#include "skd_table.h"
#include "skd_type.h"
#include "skd_ir.h"
#include "skd_opt_pass.h"

typedef struct SKDOptCommon SKDOptCommon;

struct SKDOptCommon {
	SKDIRPass          pass;
	SKDVec(SKDIRInst*) entries; // backed by a scratch arena of the context
	SKDVec(SKDUint32)  live;    // backed by a scratch arena of the context
	SKDTable           table;   // backed by a scratch arena of the context
	SKDLength          floor;
	SKDLength          replaced;
};

static SKDBool skd_opt_is_numbered(const SKDOptCommon* common, const SKDIRInst* inst) {
	switch (skd_ir_opcode(inst)) {
	// PHIs with the same operands after different ifs select by different conditions and are not
	// merged.
	case SKD_IR_PHI: case SKD_IR_UNDEF: case SKD_IR_ALLOCA:
	case SKD_IR_IMGLOAD: // a store can come between two reads of the same texel
		return false;
	case SKD_IR_LOAD: {
		const SKDIRValue ref = *skd_slice_data(skd_ir_operands(inst));
		return skd_type_in(skd_ir_value_type(common->pass.function, ref), SKD_SPACE_CONSTANT);
	}
	default:
		return !(skd_ir_pass_effect_of(common->pass.effects, inst)
		       & (SKD_IR_PASS_EFFECT_IMPURE | SKD_IR_PASS_EFFECT_READS))
		    && skd_ir_result(inst) != SKD_IR_VALUE_NONE;
	}
}

static const SKDType* skd_opt_result_type(const SKDOptCommon* common, const SKDIRInst* inst,
                                          SKDLength idx)
{
	return skd_slice_addr(common->pass.function->values, skd_ir_result(inst) + idx)->type;
}

static SKDLength skd_opt_result_at(const SKDIRInst* inst) {
	return (SKDLength)(skd_slice_data(skd_ir_operands(inst)) - &inst->word) - 1;
}

static SKDBool skd_opt_same(const void* udata, SKDUint32 index, const void* key) {
	const SKDOptCommon* const common = (const SKDOptCommon*)udata;
	const SKDIRInst* const right = (const SKDIRInst*)key;
	// Merge convergent ops only within one block. Entries below the floor are from enclosing blocks.
	const SKDUint16 effect = skd_ir_pass_effect_of(common->pass.effects, right);
	const SKDBool convergent = (effect & SKD_IR_PASS_EFFECT_CONVERGENT) != 0;
	const SKDIRInst* const left = common->entries[index];
	if (!left || (index < common->floor && convergent)) {
		return false;
	}
	const SKDLength at = skd_opt_result_at(left);
	const SKDLength size = skd_ir_inst_size(left);
	const SKDLength rest = (size - at - 1) * sizeof(SKDUint32);
	if (size != skd_ir_inst_size(right) || at != skd_opt_result_at(right)) {
		return false;
	} else if (skd_memory_compare(left, right, at * sizeof(SKDUint32))) {
		return false;
	} else if (skd_memory_compare(&left->word + at + 1, &right->word + at + 1, rest)) {
		return false;
	}
	for (SKDLength n = skd_ir_pass_results(&common->pass, left), i = 0; i < n; i++) {
		if (skd_opt_result_type(common, left, i) != skd_opt_result_type(common, right, i)) {
			return false;
		}
	}
	return true;
}

static SKDBool skd_opt_stale(const void* udata, SKDUint32 index, const void* key) {
	(void)key;
	return !((const SKDOptCommon*)udata)->entries[index];
}

static void skd_opt_number(SKDOptCommon* common, SKDIRInst* inst) {
	const SKDUint32 index = (SKDUint32)skd_vec_length(common->entries);
	SKDTable* const table = &common->table;
	SKDLength cursor = SKD_TABLE_START;
	SKDUint32 found = 0;
	// Sort the operands of commutative ops, as in b + a -> a + b when b is numbered after a, with
	// literals after values.
	if (SKD_IR_OPCODES[skd_ir_opcode(inst)].commutes) {
		const SKDLength first = skd_ir_names_type(skd_ir_opcode(inst));
		const SKDIROperand a = skd_ir_operand(inst, first);
		const SKDIROperand b = skd_ir_operand(inst, first + 1);
		if (a.literal > b.literal || (a.literal == b.literal && a.word > b.word)) {
			skd_ir_store_operand(inst, first, b);
			skd_ir_store_operand(inst, first + 1, a);
			common->pass.changed++;
		}
	}
	const SKDLength at = skd_opt_result_at(inst);
	const SKDLength size = skd_ir_inst_size(inst);
	SKDUint64 key = skd_hash_bytes(SKD_HASH_SEED, inst, at * sizeof(SKDUint32));
	key = skd_hash_bytes(key, &inst->word + at + 1, (size - at - 1) * sizeof(SKDUint32));
	for (SKDLength n = skd_ir_pass_results(&common->pass, inst), i = 0; i < n; i++) {
		key = skd_hash_pointer(key, skd_opt_result_type(common, inst, i));
	}
	if (skd_table_find(table, key, skd_opt_same, common, inst, &found)) {
		// x = op(a); y = op(a) -> x = op(a), with y -> x
		const SKDIRValue from = skd_ir_result(inst);
		const SKDIRValue to = skd_ir_result(common->entries[found]);
		for (SKDUint32 n = skd_ir_pass_results(&common->pass, inst), i = 0; i < n; i++) {
			common->pass.replace[from + i] = skd_ir_value(to + i);
		}
		common->pass.changed++;
		common->replaced++;
		return;
	}
	if (skd_table_next(table, key, skd_opt_stale, common, SKD_NULLPTR, &cursor, &found)) {
		skd_table_replace(table, cursor, index);
	} else {
		skd_table_insert(common->pass.ctx, table, key, index);
	}
	skd_vec_push(common->pass.ctx, common->entries, inst);
	skd_vec_push(common->pass.ctx, common->live, index);
}

static void skd_opt_common_block(SKDOptCommon* common, SKDIRBlock* block) {
	const SKDIRFunction* const fn = common->pass.function;
	const SKDLength mark = skd_vec_length(common->live);
	const SKDLength floor = common->floor;
	common->floor = skd_vec_length(common->entries);
	for (; block; block = skd_ir_next(fn, block)) {
		for skd_slice_each(SKDIRSlot, elem, block->insts) {
			skd_ir_pass_rewrite(&common->pass, elem);
			SKDIRInst* const inst = elem->inst;
			if (skd_opt_is_numbered(common, inst)) {
				skd_opt_number(common, inst);
			}
			for (SKDUint32 m = skd_ir_opcode_blocks(skd_ir_opcode(inst)), j = 0; j < m; j++) {
				skd_opt_common_block(common, skd_ir_block(fn, inst, j));
			}
		}
	}
	common->floor = floor;
	for (SKDLength n = skd_vec_length(common->live), i = mark; i < n; i++) {
		common->entries[common->live[i]] = SKD_NULLPTR;
	}
	skd_vec_resize(common->pass.ctx, common->live, mark);
}

static void skd_opt_common_function(SKDIRPass* pass) {
	SKDOptCommon* const common = (SKDOptCommon*)pass;
	skd_table_clear(&common->table);
	skd_vec_resize(common->pass.ctx, common->entries, 0);
	skd_opt_common_block(common, skd_ir_body(pass->function));
}

void skd_opt_cse(SKDIRModule* module, SKDLength* replaced, SKDContext* ctx) {
	SKDOptCommon common;
	skd_memory_fill(&common, 0, sizeof common);
	skd_ir_pass_init(&common.pass, module, ctx);
	common.table = skd_acquire_scratch_table(common.pass.ctx);
	common.entries = skd_acquire_scratch_vec(common.pass.ctx, SKDIRInst*, 64);
	common.live = skd_acquire_scratch_vec(common.pass.ctx, SKDUint32, 64);
	skd_ir_pass_effects(&common.pass);
	skd_ir_pass_run(&common.pass, skd_opt_common_function);
	*replaced += common.replaced;
	skd_release_scratch_vec(ctx, common.live);
	skd_release_scratch_vec(ctx, common.entries);
	skd_release_scratch_table(ctx, &common.table);
	skd_ir_pass_fini(&common.pass);
}
