#include "skd_opt.h"
#include "skd_context.h"
#include "skd_system.h"
#include "skd_arena.h"
#include "skd_table.h"
#include "skd_type.h"
#include "skd_ir.h"
#include "skd_opt_pass.h"

typedef struct SKDOptSROA      SKDOptSROA;
typedef struct SKDOptSROAShape SKDOptSROAShape;

struct SKDOptSROAShape {
	SKDLength count;
	SKDLength kinds;
	SKDLength offsets;
};

struct SKDOptSROA {
	SKDIRPass                               pass;
	SKDLength*                              first;   // one past where the leaves of each value start, 0 for none yet, backed by SKDIRPass::scratch
	SKDIRSite*                              sites;
	SKDVec(SKDIROperand)                    leaves;  // backed by a scratch arena of the context
	SKDMap(const SKDType*, SKDOptSROAShape) shapes;  // of each type, backed by a scratch arena of the context
	SKDSet(const SKDType*)                  indexed; // types indexed at run time, backed by a scratch arena of the context
	SKDVec(const SKDType*)                  kinds;   // leaf types of the shapes, backed by a scratch arena of the context
	SKDVec(SKDLength)                       offsets; // member offsets of the shapes, backed by a scratch arena of the context
	SKDVec(SKDIRInst*)                      phis;    // split PHIs given operands last, backed by a scratch arena of the context
	SKDLength                               cost;    // instructions splitting would add
	SKDLength                               split;
};

static SKDOptSROAShape skd_opt_sroa_shape(SKDOptSROA* sroa, const SKDType* type);

static SKDLength skd_opt_sroa_count(SKDOptSROA* sroa, const SKDType* type) {
	return skd_opt_sroa_shape(sroa, type).count;
}

static void skd_opt_sroa_assign_leaves(SKDOptSROA* sroa, SKDIRValue value, SKDLength start) {
	sroa->first[value] = start + 1;
	sroa->split++;
}

static SKDLength skd_opt_sroa_width(SKDOptSROA* sroa, const SKDType* type) {
	const SKDLength width = skd_opt_sroa_count(sroa, type);
	if (width != 0 || type->kind == SKD_TYPE_KIND_REF || skd_type_is_handle(type)) {
		return width;
	}
	return 1;
}

// are split into leaves. Types that stay whole count 0.
static SKDOptSROAShape skd_opt_sroa_shape(SKDOptSROA* sroa, const SKDType* type) {
	SKDContext* const ctx = sroa->pass.ctx;
	const SKDBool sequence = skd_type_is_sequence(type);
	const SKDLength n_members = skd_type_length(type);
	SKDOptSROAShape shape = { 0, 0, 0 };
	SKDUint32 found = 0;
	if (skd_type_is_generic(type)) {
		return shape;
	} else if (skd_map_find(skd_pointer, &sroa->shapes, type, &found)) {
		return sroa->shapes.values[found];
	} else if (sequence && (skd_type_size(type) > SKD_VALUE_LIMIT
	                     || skd_set_find(skd_pointer, &sroa->indexed, type, &found)))
	{
		goto cleanup;
	} else if (!sequence && type->kind != SKD_TYPE_KIND_STRUCT) {
		goto cleanup;
	}
	for (SKDLength i = 0; i < n_members; i++) {
		const SKDLength width = skd_opt_sroa_width(sroa, skd_type_member(type, i));
		shape.count += width;
		if (width == 0 || shape.count > SKD_OPT_SROA_LEAVES) {
			shape.count = 0;
			goto cleanup;
		}
	}
	shape.kinds = skd_vec_length(sroa->kinds);
	shape.offsets = skd_vec_length(sroa->offsets);
	for (SKDLength offset = 0, i = 0; i < n_members; i++) {
		const SKDType* const member = skd_type_member(type, i);
		const SKDOptSROAShape inner = skd_opt_sroa_shape(sroa, member);
		skd_vec_push(ctx, sroa->offsets, offset);
		offset += skd_opt_sroa_width(sroa, member);
		for (SKDLength k = 0; k < inner.count; k++) {
			const SKDType* const kind = sroa->kinds[inner.kinds + k];
			skd_vec_push(ctx, sroa->kinds, kind);
		}
		if (inner.count == 0) {
			skd_vec_push(ctx, sroa->kinds, member);
		}
	}
cleanup:
	skd_map_insert(ctx, skd_pointer, &sroa->shapes, type, shape);
	return shape;
}

static SKDLength skd_opt_sroa_offset(SKDOptSROA* sroa, const SKDType* type, SKDLength member) {
	return sroa->offsets[skd_opt_sroa_shape(sroa, type).offsets + member];
}

static SKDBool skd_opt_sroa_is_split(SKDOptSROA* sroa, SKDIRValue value) {
	return skd_opt_sroa_count(sroa, skd_ir_value_type(sroa->pass.function, value)) != 0;
}

static SKDBool skd_opt_sroa_is_member(SKDOptSROA* sroa, const SKDIRInst* inst) {
	if (skd_ir_opcode(inst) != SKD_IR_EXTRACT || !skd_ir_is_constant(sroa->pass.function, inst, 1)) {
		return false;
	}
	return skd_opt_sroa_is_split(sroa, skd_ir_index(inst, 0));
}

// v = op(...) -> v = op(...); x = extract v, $0; y = extract v, $1; ...
static void skd_opt_sroa_extract(SKDOptSROA* sroa, SKDIRBlock* block, SKDLength at,
                                 SKDIRValue aggregate, const SKDType* type)
{
	for (SKDLength n = skd_type_length(type), i = 0; i < n; i++) {
		const SKDType* const member = skd_type_member(type, i);
		const SKDIROperand operands[2] = { skd_ir_value(aggregate), skd_ir_literal(i) };
		const SKDIRValue part =
			skd_ir_edit_insert(&sroa->pass.editor, block, at, SKD_IR_EXTRACT, member, operands, 2);
		sroa->pass.changed++;
		if (skd_opt_sroa_count(sroa, member) != 0) {
			skd_opt_sroa_extract(sroa, block, at, part, member);
		} else {
			skd_vec_push(sroa->pass.ctx, sroa->leaves, skd_ir_value(part));
		}
	}
}

static SKDLength skd_opt_sroa_leaves(SKDOptSROA* sroa, SKDIRValue value) {
	const SKDLength start = skd_vec_length(sroa->leaves);
	if (sroa->first[value] != 0) {
		return sroa->first[value] - 1;
	}
	const SKDType* const type = skd_ir_value_type(sroa->pass.function, value);
	const SKDIRSite site = sroa->sites[value];
	const SKDLength at = skd_ir_value_def(sroa->pass.function, value) ? site.index + 1 : 0;
	skd_opt_sroa_extract(sroa, site.block, at, value, type);
	skd_opt_sroa_assign_leaves(sroa, value, start);
	return start;
}

static void skd_opt_sroa_copy(SKDOptSROA* sroa, SKDLength from, SKDLength n_leaves) {
	for (SKDLength i = 0; i < n_leaves; i++) {
		const SKDIROperand leaf = sroa->leaves[from + i];
		skd_vec_push(sroa->pass.ctx, sroa->leaves, leaf);
	}
}

// construct(a, b, c) -> leaves of a, then of b, then of c. Leaves still to be extracted out of an
// operand are made before the run for the result starts.
static void skd_opt_sroa_construct(SKDOptSROA* sroa, const SKDIRInst* inst, const SKDType* type) {
	const SKDIRValues operands = skd_ir_operands(inst);
	for skd_slice_enumerate(i, operands) {
		if (skd_opt_sroa_count(sroa, skd_type_member(type, i)) != 0) {
			skd_opt_sroa_leaves(sroa, skd_slice_load(operands, i));
		}
	}
	const SKDLength start = skd_vec_length(sroa->leaves);
	for skd_slice_enumerate(i, operands) {
		const SKDLength n_leaves = skd_opt_sroa_count(sroa, skd_type_member(type, i));
		if (n_leaves == 0) {
			skd_vec_push(sroa->pass.ctx, sroa->leaves, skd_ir_operand(inst, i));
		} else {
			skd_opt_sroa_copy(sroa, skd_opt_sroa_leaves(sroa, skd_slice_load(operands, i)), n_leaves);
		}
	}
	skd_opt_sroa_assign_leaves(sroa, skd_ir_result(inst), start);
}

// insert(v, x, $k) -> leaves of v, with those of member k replaced by the leaves of x
static void skd_opt_sroa_insert(SKDOptSROA* sroa, const SKDIRInst* inst, const SKDType* type) {
	const SKDIRValues operands = skd_ir_operands(inst);
	const SKDUint32 member = skd_ir_index(inst, 2);
	const SKDLength n_leaves = skd_opt_sroa_count(sroa, type);
	const SKDLength offset = skd_opt_sroa_offset(sroa, type, member);
	const SKDLength n_inner = skd_opt_sroa_count(sroa, skd_type_member(type, member));
	const SKDLength from = skd_opt_sroa_leaves(sroa, *skd_slice_data(operands));
	const SKDLength start = skd_vec_length(sroa->leaves);
	skd_opt_sroa_copy(sroa, from, n_leaves);
	if (n_inner == 0) {
		sroa->leaves[start + offset] = skd_ir_operand(inst, 1);
	} else {
		const SKDLength part = skd_opt_sroa_leaves(sroa, skd_slice_load(operands, 1));
		for (SKDLength i = 0; i < n_inner; i++) {
			sroa->leaves[start + offset + i] = sroa->leaves[part + i];
		}
	}
	skd_opt_sroa_assign_leaves(sroa, skd_ir_result(inst), start);
}

// v = extract a, $k -> v is the leaf of member k, or the leaves of member k when it splits too
static void skd_opt_sroa_forward_member(SKDOptSROA* sroa, const SKDIRInst* inst) {
	const SKDIRValue result = skd_ir_result(inst);
	const SKDType* const type = skd_ir_value_type(sroa->pass.function, skd_ir_index(inst, 0));
	const SKDUint32 member = skd_ir_index(inst, 1);
	const SKDLength offset = skd_opt_sroa_offset(sroa, type, member);
	const SKDLength n_leaves = skd_opt_sroa_count(sroa, skd_type_member(type, member));
	const SKDLength first = skd_opt_sroa_leaves(sroa, skd_ir_index(inst, 0));
	if (n_leaves != 0) {
		skd_opt_sroa_assign_leaves(sroa, result, first + offset);
	} else {
		skd_ir_pass_replace(&sroa->pass, result, sroa->leaves[first + offset]);
	}
}

// v = phi(a, b) -> x = phi(leaf of a, leaf of b) for every leaf, with operands given after the walk
// v = select c, a, b -> x = select c, leaf of a, leaf of b for every leaf
static void skd_opt_sroa_split_phi(SKDOptSROA* sroa, SKDIRBlock* block, SKDLength at,
                                   SKDIRInst* inst, const SKDType* type)
{
	SKDContext* const ctx = sroa->pass.ctx;
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDBool phi = opcode == SKD_IR_PHI;
	const SKDIRValues operands = skd_ir_operands(inst);
	const SKDUint32 n_operands = (SKDUint32)skd_slice_length(operands);
	SKDIROperand* const picks =
		SKD_ALLOC_ARRAY(ctx, &sroa->pass.stack.arena->allocator, SKDIROperand, n_operands, true);
	const SKDOptSROAShape shape = skd_opt_sroa_shape(sroa, type);
	SKDLength a = 0;
	SKDLength b = 0;
	if (!phi) {
		picks[0] = skd_ir_operand(inst, 0);
		a = skd_opt_sroa_leaves(sroa, skd_slice_load(operands, 1));
		b = skd_opt_sroa_leaves(sroa, skd_slice_load(operands, 2));
	}
	const SKDLength start = skd_vec_length(sroa->leaves);
	for (SKDLength i = 0; i < shape.count; i++) {
		const SKDType* const kind = sroa->kinds[shape.kinds + i];
		if (!phi) {
			picks[1] = sroa->leaves[a + i];
			picks[2] = sroa->leaves[b + i];
		}
		const SKDIRValue leaf =
			skd_ir_edit_insert(&sroa->pass.editor, block, at, opcode, kind, picks, n_operands);
		sroa->pass.changed++;
		skd_vec_push(ctx, sroa->leaves, skd_ir_value(leaf));
	}
	skd_opt_sroa_assign_leaves(sroa, skd_ir_result(inst), start);
	if (phi) {
		skd_vec_push(ctx, sroa->phis, inst);
	}
}

static const SKDType* skd_opt_sroa_result(const SKDOptSROA* sroa, const SKDIRInst* inst) {
	const SKDIRValue result = skd_ir_result(inst);
	const SKDUint32 n_results = skd_ir_pass_results(&sroa->pass, inst);
	return n_results == 1 ? skd_ir_value_type(sroa->pass.function, result) : SKD_NULLPTR;
}

static void skd_opt_sroa_block(SKDOptSROA* sroa, SKDIRBlock* block) {
	const SKDIRFunction* const fn = sroa->pass.function;
	for (; block; block = skd_ir_next(fn, block)) {
		for skd_slice_enumerate(at, block->insts) {
			SKDIRInst* const inst = skd_slice_addr(block->insts, at)->inst;
			const SKDIROpcode opcode = skd_ir_opcode(inst);
			const SKDType* const type = skd_opt_sroa_result(sroa, inst);
			const SKDBool split = type && skd_opt_sroa_count(sroa, type) != 0;
			if (opcode == SKD_IR_CONSTRUCT && split) {
				skd_opt_sroa_construct(sroa, inst, type);
			} else if (opcode == SKD_IR_INSERT && skd_ir_is_constant(fn, inst, 2) && split) {
				skd_opt_sroa_insert(sroa, inst, type);
			} else if (skd_opt_sroa_is_member(sroa, inst)) {
				skd_opt_sroa_forward_member(sroa, inst);
			} else if ((opcode == SKD_IR_PHI || opcode == SKD_IR_SELECT) && split) {
				skd_opt_sroa_split_phi(sroa, block, at, inst, type);
			}
			for (SKDUint32 m = skd_ir_opcode_blocks(opcode), j = 0; j < m; j++) {
				skd_opt_sroa_block(sroa, skd_ir_block(fn, inst, j));
			}
		}
	}
}

static SKDBool skd_opt_sroa_place(void* udata, SKDIRInst* inst) {
	SKDOptSROA* const sroa = (SKDOptSROA*)udata;
	const SKDIRFunction* const fn = sroa->pass.function;
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	if ((opcode == SKD_IR_EXTRACT && !skd_ir_is_constant(fn, inst, 1))
	 || (opcode == SKD_IR_INSERT && !skd_ir_is_constant(fn, inst, 2)))
	{
		const SKDType* const indexed = skd_ir_value_type(fn, skd_ir_index(inst, 0));
		skd_set_insert(sroa->pass.ctx, skd_pointer, &sroa->indexed, indexed);
	}
	return true;
}

static SKDBool skd_opt_sroa_measure(void* udata, SKDIRInst* inst) {
	SKDOptSROA* const sroa = (SKDOptSROA*)udata;
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDType* const type = skd_opt_sroa_result(sroa, inst);
	const SKDLength n_leaves = type ? skd_opt_sroa_count(sroa, type) : 0;
	if (opcode == SKD_IR_PHI || opcode == SKD_IR_SELECT) {
		sroa->cost += n_leaves;
	} else if (opcode != SKD_IR_CONSTRUCT && opcode != SKD_IR_INSERT
	        && !skd_opt_sroa_is_member(sroa, inst))
	{
		sroa->cost += n_leaves * 2;
	}
	return true;
}

static void skd_opt_sroa_function(SKDIRPass* pass) {
	SKDContext* const ctx = pass->ctx;
	SKDOptSROA* const sroa = (SKDOptSROA*)pass;
	SKDIRFunction* const fn = pass->function;
	const SKDAllocator* const allocator = &pass->scratch->allocator;
	skd_vec_clear(sroa->leaves);
	skd_vec_clear(sroa->phis);
	skd_map_clear(&sroa->shapes);
	skd_set_clear(&sroa->indexed);
	skd_vec_clear(sroa->kinds);
	skd_vec_clear(sroa->offsets);
	sroa->cost = 0;
	sroa->first = SKD_ALLOC_ARRAY(ctx, allocator, SKDLength, pass->values, true);
	sroa->sites = skd_ir_pass_sites(pass);
	skd_ir_visit(fn, skd_ir_body(fn), skd_opt_sroa_place, sroa);
	for skd_slice_each(const SKDIRValue, elem, fn->args) {
		sroa->cost += 2 * skd_opt_sroa_count(sroa, skd_ir_value_type(fn, *elem));
	}
	skd_ir_visit(fn, skd_ir_body(fn), skd_opt_sroa_measure, sroa);
	const SKDLength size = skd_ir_summary(pass->module, fn, ctx)->insts;
	if (sroa->cost == 0 || sroa->cost > size * SKD_OPT_SROA_GROWTH + SKD_OPT_SROA_LEAVES) {
		return;
	}
	skd_opt_sroa_block(sroa, skd_ir_body(fn));
	// Give split PHIs their operands once every incoming value has leaves, since PHIs at the top of a
	// loop use values defined further down the body.
	for skd_vec_each(SKDIRInst* const, phi, sroa->phis) {
		const SKDIRValues operands = skd_ir_operands(*phi);
		const SKDIRValue result = skd_ir_result(*phi);
		const SKDLength first = sroa->first[result] - 1;
		const SKDLength n_leaves = skd_opt_sroa_count(sroa, skd_ir_value_type(fn, result));
		for skd_slice_enumerate(j, operands) {
			if (skd_ir_is_none(skd_ir_operand(*phi, j))) {
				continue;
			}
			const SKDLength from = skd_opt_sroa_leaves(sroa, skd_slice_load(operands, j));
			for (SKDLength k = 0; k < n_leaves; k++) {
				SKDIRInst* const leaf = skd_ir_edit_info(&pass->editor, sroa->leaves[first + k].word)->def;
				skd_ir_store_operand(leaf, j, sroa->leaves[from + k]);
			}
		}
	}
}

void skd_opt_sroa(SKDIRModule* module, SKDLength* split, SKDContext* ctx) {
	SKDOptSROA sroa;
	skd_memory_fill(&sroa, 0, sizeof sroa);
	skd_ir_pass_init(&sroa.pass, module, ctx);
	sroa.leaves = skd_acquire_scratch_vec(sroa.pass.ctx, SKDIROperand, 256);
	skd_acquire_scratch_map(sroa.pass.ctx, &sroa.shapes, 16);
	skd_acquire_scratch_set(sroa.pass.ctx, &sroa.indexed, 16);
	sroa.kinds = skd_acquire_scratch_vec(sroa.pass.ctx, const SKDType*, 16);
	sroa.offsets = skd_acquire_scratch_vec(sroa.pass.ctx, SKDLength, 16);
	sroa.phis = skd_acquire_scratch_vec(sroa.pass.ctx, SKDIRInst*, 16);
	skd_ir_pass_run(&sroa.pass, skd_opt_sroa_function);
	*split += sroa.split;
	skd_release_scratch_vec(ctx, sroa.phis);
	skd_release_scratch_vec(ctx, sroa.offsets);
	skd_release_scratch_vec(ctx, sroa.kinds);
	skd_release_scratch_set(ctx, &sroa.indexed);
	skd_release_scratch_map(ctx, &sroa.shapes);
	skd_release_scratch_vec(ctx, sroa.leaves);
	skd_ir_pass_fini(&sroa.pass);
}
