#include "skd_gen.h"
#include "skd_context.h"
#include "skd_type.h"
#include "skd_const.h"

typedef struct SKDLowerHeaps   SKDLowerHeaps;
typedef struct SKDLowerPointer SKDLowerPointer;
typedef struct SKDLowerRemoval SKDLowerRemoval;

enum SKDLowerDerive {
	SKD_LOWER_DERIVE_UNKNOWN,
	SKD_LOWER_DERIVE_VISITING,
	SKD_LOWER_DERIVE_YES,
	SKD_LOWER_DERIVE_NO
};

struct SKDLowerPointer {
	SKDIRValue   variable;
	SKDIROperand offset;
};

struct SKDLowerRemoval {
	SKDIRInst*   inst;
	SKDIROperand with;
};

struct SKDLowerHeaps {
	SKDIRPass               pass;
	SKDUint8*               kinds;
	SKDUint8*               derives;
	SKDUint8*               partly_stored;
	SKDUint8*               lowered;
	SKDIRSite*              sites;
	SKDIROperand*           slots;
	SKDLowerPointer*        pointers;
	SKDVec(SKDLowerRemoval) removals;
	SKDUint32               slot_type_id;
};

static SKDBool skd_lower_heaps_derives(SKDLowerHeaps* heaps, SKDIRValue value);

static SKDBool skd_lower_heaps_derives_at(SKDLowerHeaps* heaps, const SKDIRInst* inst,
                                          SKDLength index)
{
	const SKDIRValue value = skd_lower_value_at(inst, index);
	return value != SKD_IR_VALUE_NONE && skd_lower_heaps_derives(heaps, value);
}

static SKDBool skd_lower_heaps_decide(SKDLowerHeaps* heaps, SKDIRValue value) {
	const SKDIRInst* const inst = skd_ir_value_def(heaps->pass.function, value);
	const SKDType* const type = skd_ir_value_type(heaps->pass.function, value);
	const SKDBool aggregate = !skd_type_is_handle(type)
	                       && skd_type_has_handles(skd_type_nonref(type));
	const SKDIRGlobal* global = SKD_NULLPTR;
	if (!inst) {
		return false;
	}
	switch (skd_ir_opcode(inst)) {
	case SKD_IR_GLOBAL:
		global = skd_slice_load(heaps->pass.module->globals, skd_ir_index(inst, 0));
		return global->storage == SKD_IR_STORAGE_BOUND && global->binding.kind == SKD_IR_BIND_HEAP;
	case SKD_IR_ACCESS: return skd_lower_heaps_derives_at(heaps, inst, 0);
	case SKD_IR_LOAD: case SKD_IR_EXTRACT:
		return aggregate && skd_lower_heaps_derives_at(heaps, inst, 0);
	case SKD_IR_SELECT: case SKD_IR_PHI:
		return aggregate && heaps->kinds[value] == SKD_IR_HANDLE_EXPLICIT;
	case SKD_IR_ALLOCA:
		return aggregate && heaps->kinds[value] == SKD_IR_HANDLE_EXPLICIT
		    && !heaps->partly_stored[value];
	default: return false;
	}
}

static SKDBool skd_lower_heaps_derives(SKDLowerHeaps* heaps, SKDIRValue value) {
	if (heaps->derives[value] == SKD_LOWER_DERIVE_UNKNOWN) {
		heaps->derives[value] = SKD_LOWER_DERIVE_VISITING;
		heaps->derives[value] = skd_lower_heaps_decide(heaps, value)
			? SKD_LOWER_DERIVE_YES
			: SKD_LOWER_DERIVE_NO;
	}
	return heaps->derives[value] != SKD_LOWER_DERIVE_NO;
}

static SKDBool skd_lower_heaps_is_alloca_store(SKDLowerHeaps* heaps, const SKDIRInst* inst) {
	if (skd_ir_opcode(inst) != SKD_IR_STORE) {
		return false;
	}
	const SKDIRInst* const root = skd_ir_value_def(heaps->pass.function, skd_ir_index(inst, 0));
	if (!root || skd_ir_opcode(root) != SKD_IR_ALLOCA) {
		return false;
	}
	return skd_lower_heaps_derives_at(heaps, inst, 0) && skd_lower_heaps_derives_at(heaps, inst, 1);
}

static SKDBool skd_lower_heaps_operands(SKDLowerHeaps* heaps, const SKDIRInst* inst) {
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDBool merges = (opcode == SKD_IR_SELECT || opcode == SKD_IR_PHI)
	                    && skd_lower_heaps_derives(heaps, skd_ir_result(inst));
	const SKDBool stores = skd_lower_heaps_is_alloca_store(heaps, inst);
	const SKDBool path = opcode == SKD_IR_ACCESS || opcode == SKD_IR_LOAD || opcode == SKD_IR_EXTRACT;
	const SKDLength first = opcode == SKD_IR_SELECT;
	for (SKDLength n = skd_slice_length(skd_ir_operands(inst)), i = first; i < n; i++) {
		const SKDBool value = skd_lower_value_at(inst, i) != SKD_IR_VALUE_NONE;
		const SKDBool derived = value && skd_lower_heaps_derives_at(heaps, inst, i);
		if (merges && value && !derived) {
			return false;
		} else if (derived && !merges && !stores && (!path || i != 0)) {
			return false;
		}
	}
	return true;
}

static void skd_lower_heaps_scan(SKDLowerHeaps* heaps) {
	const SKDIRFunction* const fn = heaps->pass.function;
	for skd_slice_each(SKDIRBlock* const, block, fn->blocks) {
		for skd_slice_each(const SKDIRSlot, slot, (*block)->insts) {
			const SKDIRInst* const inst = slot->inst;
			const SKDIRValue root = skd_ir_opcode(inst) == SKD_IR_STORE
				? skd_ir_handle_root(fn, skd_ir_index(inst, 0))
				: SKD_IR_VALUE_NONE;
			if (root != SKD_IR_VALUE_NONE && root != skd_ir_index(inst, 0)) {
				heaps->partly_stored[root] = 1;
			}
		}
	}
}

static SKDBool skd_lower_heaps_is_valid(SKDLowerHeaps* heaps) {
	SKDBool has_derived = false;
	for skd_slice_each(SKDIRBlock* const, block, heaps->pass.function->blocks) {
		for skd_slice_each(const SKDIRSlot, slot, (*block)->insts) {
			const SKDIRValue result = skd_ir_result(slot->inst);
			if (!skd_lower_heaps_operands(heaps, slot->inst)) {
				return false;
			} else if (!has_derived && result != SKD_IR_VALUE_NONE) {
				has_derived = skd_lower_heaps_derives(heaps, result);
			}
		}
	}
	return has_derived;
}

static SKDIROperand skd_lower_heaps_add(SKDLowerHeaps* heaps, SKDLowerPlace at, SKDIROperand a,
                                        SKDIROperand b)
{
	const SKDIROperand operands[2] = { a, b };
	if (a.literal && b.literal) {
		return skd_ir_literal(a.word + b.word);
	} else if (b.literal && b.word == 0) {
		return a;
	} else if (a.literal && a.word == 0) {
		return b;
	}
	return skd_lower_insert(&heaps->pass, at, SKD_IR_IADD, &SKD_TYPE_U32, operands, 2);
}

static SKDIROperand skd_lower_heaps_index(SKDLowerHeaps* heaps, SKDLowerPlace at,
                                          const SKDIRInst* inst, const SKDType* aggregate)
{
	SKDIROperand index = skd_ir_operand(inst, 1);
	if (aggregate->kind == SKD_TYPE_KIND_STRUCT) {
		return skd_ir_literal(skd_const_offset(aggregate, index.word));
	}
	const SKDUint64 stride = skd_type_leaves(skd_type_elem(aggregate));
	if (index.literal) {
		return skd_ir_literal(index.word * stride);
	}
	const SKDType* const from = skd_ir_value_type(heaps->pass.function, index.word);
	if (from != &SKD_TYPE_U32) {
		index = skd_lower_insert_cast(&heaps->pass, at, SKD_IR_CONVERT, &SKD_TYPE_U32, index, from);
	}
	const SKDIROperand operands[2] = { index, skd_ir_literal(stride) };
	return stride == 1
		? index
		: skd_lower_insert(&heaps->pass, at, SKD_IR_IMUL, &SKD_TYPE_U32, operands, 2);
}

static SKDLowerPointer skd_lower_heaps_pointer(SKDLowerHeaps* heaps, SKDIRValue value) {
	SKDIRPass* const pass = &heaps->pass;
	const SKDIRInst* const inst = skd_ir_value_def(heaps->pass.function, value);
	const SKDLowerPlace at = skd_lower_site(heaps->sites, value);
	const SKDLowerPlace after = { at.block, at.index + 1 };
	const SKDIROperand base = skd_ir_value(value);
	SKDLowerPointer pointer = { SKD_IR_VALUE_NONE, skd_ir_literal(0) };
	if (heaps->lowered[value]) {
		return heaps->pointers[value];
	}
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	if (opcode == SKD_IR_GLOBAL) {
		pointer.offset = skd_lower_insert(pass, after, SKD_IR_SLOT, &SKD_TYPE_U32, &base, 1);
	} else if (opcode == SKD_IR_ALLOCA) {
		pointer.variable = skd_lower_alloca(pass, at, &SKD_TYPE_U32);
	} else {
		const SKDType* const type = skd_ir_value_type(heaps->pass.function, skd_ir_index(inst, 0));
		const SKDType* const aggregate = skd_type_nonref(type);
		pointer = skd_lower_heaps_pointer(heaps, skd_ir_index(inst, 0));
		const SKDIROperand offset = skd_lower_heaps_index(heaps, at, inst, aggregate);
		pointer.offset = skd_lower_heaps_add(heaps, at, pointer.offset, offset);
	}
	heaps->lowered[value] = 1;
	heaps->pointers[value] = pointer;
	return pointer;
}

static SKDIROperand skd_lower_heaps_slot(SKDLowerHeaps* heaps, SKDIRValue value) {
	SKDIRPass* const pass = &heaps->pass;
	const SKDIRInst* const inst = skd_ir_value_def(heaps->pass.function, value);
	const SKDLowerPlace at = skd_lower_site(heaps->sites, value);
	SKDIROperand slot = SKD_IR_NONE;
	if (heaps->lowered[value]) {
		return heaps->slots[value];
	}
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	if (opcode == SKD_IR_LOAD) {
		const SKDLowerPointer place = skd_lower_heaps_pointer(heaps, skd_ir_index(inst, 0));
		const SKDIROperand ref = skd_ir_value(place.variable);
		slot = place.offset;
		if (place.variable != SKD_IR_VALUE_NONE) {
			const SKDIROperand load = skd_lower_insert(pass, at, SKD_IR_LOAD, &SKD_TYPE_U32, &ref, 1);
			slot = skd_lower_heaps_add(heaps, at, load, place.offset);
		}
	} else if (opcode == SKD_IR_EXTRACT) {
		const SKDIRValue source = skd_ir_index(inst, 0);
		const SKDIROperand base = skd_lower_heaps_slot(heaps, source);
		const SKDType* const type = skd_ir_value_type(heaps->pass.function, source);
		const SKDIROperand offset = skd_lower_heaps_index(heaps, at, inst, type);
		slot = skd_lower_heaps_add(heaps, at, base, offset);
	} else if (opcode == SKD_IR_SELECT) {
		SKDIROperand operands[3];
		operands[0] = skd_ir_operand(inst, 0);
		operands[1] = skd_lower_heaps_slot(heaps, skd_ir_index(inst, 1));
		operands[2] = skd_lower_heaps_slot(heaps, skd_ir_index(inst, 2));
		slot = skd_lower_insert(pass, at, SKD_IR_SELECT, &SKD_TYPE_U32, operands, 3);
	} else {
		const SKDLength n_operands = skd_slice_length(skd_ir_operands(inst));
		SKDIROperand* const operands = skd_alloca_array(&pass->stack, SKDIROperand, n_operands);
		for (SKDLength i = 0; i < n_operands; i++) {
			operands[i] = skd_ir_operand(inst, i);
		}
		slot = skd_lower_insert(pass, at, SKD_IR_PHI, &SKD_TYPE_U32, operands, n_operands);
		heaps->lowered[value] = 1;
		heaps->slots[value] = slot;
		SKDIRInst* const phi = skd_ir_edit_info(&pass->editor, slot.word)->def;
		for (SKDLength i = 0; i < n_operands; i++) {
			if (skd_lower_value_at(inst, i) != SKD_IR_VALUE_NONE) {
				skd_ir_store_operand(phi, i, skd_lower_heaps_slot(heaps, skd_ir_index(inst, i)));
			}
		}
		return slot;
	}
	heaps->lowered[value] = 1;
	heaps->slots[value] = slot;
	return slot;
}

static void skd_lower_heaps_remove(SKDLowerHeaps* heaps, SKDIRInst* inst, SKDIROperand with) {
	const SKDLowerRemoval removal = { inst, with };
	skd_vec_push(heaps->pass.ctx, heaps->removals, removal);
}

static SKDBool skd_lower_heaps_has_heap(const SKDIRPass* pass) {
	const SKDIRSummary* const summary = skd_ir_summary(pass->module, pass->function, pass->ctx);
	for (SKDLength i = summary->calls; i < summary->count; i++) {
		const SKDIRGlobal* const global = skd_slice_load(pass->module->globals, summary->names[i]);
		if (global->binding.kind == SKD_IR_BIND_HEAP) {
			return true;
		}
	}
	return false;
}

static void skd_lower_heaps_function(SKDIRPass* pass) {
	SKDContext* const ctx = pass->ctx;
	SKDLowerHeaps* const heaps = (SKDLowerHeaps*)pass;
	const SKDIRFunction* const fn = pass->function;
	const SKDAllocator* const scratch = &pass->scratch->allocator;
	const SKDLength n_values = pass->values;
	SKDIREditor* const editor = &pass->editor;
	if (!skd_lower_heaps_has_heap(pass)) {
		return;
	}
	heaps->kinds = SKD_ALLOC_ARRAY(ctx, scratch, SKDUint8, n_values, true);
	heaps->derives = SKD_ALLOC_ARRAY(ctx, scratch, SKDUint8, n_values, true);
	heaps->partly_stored = SKD_ALLOC_ARRAY(ctx, scratch, SKDUint8, n_values, true);
	heaps->lowered = SKD_ALLOC_ARRAY(ctx, scratch, SKDUint8, n_values, true);
	heaps->sites = skd_ir_pass_sites(pass);
	heaps->slots = SKD_ALLOC_ARRAY(ctx, scratch, SKDIROperand, n_values, true);
	heaps->pointers = SKD_ALLOC_ARRAY(ctx, scratch, SKDLowerPointer, n_values, true);
	skd_ir_handles(pass->module, fn, heaps->kinds, ctx);
	skd_lower_heaps_scan(heaps);
	if (!skd_lower_heaps_is_valid(heaps)) {
		return;
	}
	skd_vec_clear(heaps->removals);
	for skd_slice_each(SKDIRBlock* const, block, fn->blocks) {
		for skd_slice_enumerate(j, (*block)->insts) {
			SKDIRInst* const inst = skd_slice_addr((*block)->insts, j)->inst;
			const SKDLowerPlace at = { *block, j };
			const SKDIROpcode opcode = skd_ir_opcode(inst);
			const SKDIRValue result = skd_ir_result(inst);
			const SKDBool derived = result != SKD_IR_VALUE_NONE && skd_lower_heaps_derives(heaps, result);
			const SKDBool leaf = (opcode == SKD_IR_LOAD || opcode == SKD_IR_EXTRACT) && !derived
			                  && skd_lower_heaps_derives_at(heaps, inst, 0);
			if (leaf) {
				const SKDIROperand slot = skd_lower_heaps_slot(heaps, result);
				const SKDIROperand operands[2] = { skd_ir_literal(heaps->slot_type_id), slot };
				const SKDType* const type = skd_ir_value_type(fn, result);
				const SKDIROperand handle = skd_lower_insert(pass, at, SKD_IR_BITCAST, type, operands, 2);
				skd_lower_heaps_remove(heaps, inst, handle);
			} else if (opcode == SKD_IR_STORE && skd_lower_heaps_derives_at(heaps, inst, 0)) {
				const SKDLowerPointer place = skd_lower_heaps_pointer(heaps, skd_ir_index(inst, 0));
				const SKDIROperand slot = skd_lower_heaps_slot(heaps, skd_ir_index(inst, 1));
				const SKDIROperand stored[2] = { skd_ir_value(place.variable), slot };
				skd_ir_edit_build(editor, *block, j, SKD_IR_STORE, SKD_NULLPTR, 0, stored, 2, SKD_NULLPTR);
				skd_lower_heaps_remove(heaps, inst, SKD_IR_NONE);
			} else if (derived && opcode != SKD_IR_GLOBAL) {
				skd_lower_heaps_remove(heaps, inst, SKD_IR_NONE);
			}
		}
	}
	for skd_vec_each(const SKDLowerRemoval, removal, heaps->removals) {
		skd_ir_pass_remove(pass, removal->inst, removal->with);
	}
}

void skd_lower_heaps(SKDIRModule* module, SKDLowerFlags flags, SKDContext* ctx) {
	(void)flags;
	SKDLowerHeaps heaps;
	skd_memory_fill(&heaps, 0, sizeof heaps);
	skd_ir_name_type(module, ctx, &SKD_TYPE_U32, &heaps.slot_type_id);
	heaps.removals = skd_acquire_scratch_vec(ctx, SKDLowerRemoval, 16);
	skd_ir_pass_apply(&heaps.pass, module, ctx, skd_lower_heaps_function, SKD_NULLPTR, true);
	skd_release_scratch_vec(ctx, heaps.removals);
}
