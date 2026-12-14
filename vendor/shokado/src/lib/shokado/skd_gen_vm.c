#include "skd_vm.h"
#include "skd_gen.h"
#include "skd_stream.h"
#include "skd_context.h"
#include "skd_math.h"

#define SKD_VM_FRAME_LIMIT  0x7ffffff0u
#define SKD_VM_SCRATCH_SIZE 32u
#define SKD_VM_UNPLACED     0x80000000u
#define SKD_VM_GROUP_LIMIT  64u

typedef struct SKDVMBuilder SKDVMBuilder;
typedef struct SKDVMLive    SKDVMLive;
typedef struct SKDVMSpan    SKDVMSpan;
typedef struct SKDVMCopy    SKDVMCopy;
typedef struct SKDVMArm     SKDVMArm;
typedef struct SKDVMLoop    SKDVMLoop;

typedef void (*SKDVMStep)(SKDVMBuilder* b, const SKDIRBlock* block, SKDLength index);

struct SKDVMLive {
	SKDUint32 root;
	SKDUint32 first;
	SKDUint32 next;
	SKDUint32 count;
	SKDUint32 start;
	SKDUint32 end;
	SKDUint32 outer;
	SKDUint32 copies;
	SKDBool   tracked;
};

struct SKDVMSpan {
	SKDUint32 start;
	SKDUint32 end;
};

struct SKDVMCopy {
	SKDUint32 to;
	SKDUint32 next;
};

struct SKDVMArm {
	const SKDIRBlock* join;
	SKDLength         first;
	SKDLength         edge;
	SKDBool           tail;
};

struct SKDVMLoop {
	const SKDIRBlock* body;
	const SKDIRBlock* exit;
	SKDLength         after;
	SKDUint32         start;
};

struct SKDVMBuilder {
	SKDGenerator        base;
	SKDOffset           image;
	SKDUint32           origin;
	SKDVec(SKDUint32)   lines;
	SKDVec(SKDLocation) locations;
	SKDVec(SKDUint64)   calls;
	SKDVec(SKDUint64)   relocs;
	SKDVec(SKDUint64)   globals;
	SKDVec(SKDUint32)   slots;
	SKDVec(SKDVMLive)   live;
	SKDVec(SKDVMSpan)   spans;
	SKDVec(SKDUint32)   stack;
	SKDVec(SKDVMCopy)   copies;
	SKDVec(SKDUint64)   sources;
	SKDVec(SKDIRValue)  inserts;
	SKDBitset           phis;
	SKDVec(SKDUint32)   yields;
	SKDVec(SKDUint32)   breaks;
	SKDUint64           locals;
	SKDUint64           size;
	SKDUint32           scratch;
	SKDUint32           temps;
	SKDLocation         location;
	SKDVMArm            arm;
	SKDVMLoop           loop;
	SKDUint32           at;
	SKDBool             unchecked;
	SKDUint32           results[SKD_IR_LIMIT];
};

static SKDUint32 skd_vm_size(const SKDType* type) {
	return (SKDUint32)type->size;
}

static SKDUint32 skd_vm_reserve(SKDVMBuilder* b, SKDUint64 size, SKDUint64 align) {
	b->locals = SKD_ALIGN(b->locals + size, align);
	return 0u - (SKDUint32)SKD_MIN(b->locals, SKD_VM_FRAME_LIMIT);
}

static SKDUint32 skd_vm_local(SKDVMBuilder* b, const SKDType* type) {
	return skd_vm_reserve(b, type->size, skd_type_align(type));
}

static SKDUint32 skd_vm_here(const SKDVMBuilder* b) {
	return (SKDUint32)((skd_stream_tell(b->base.stream) - b->image) / 4);
}

static void skd_vm_word(SKDVMBuilder* b, SKDUint32 word) {
	skd_stream_write(b->base.stream, &word, sizeof word);
}

static void skd_vm_patch(SKDVMBuilder* b, SKDUint32 at, SKDUint32 word) {
	skd_stream_write_at(b->base.stream, b->image + (SKDOffset)at * 4, &word, sizeof word);
}

static SKDUint32 skd_vm_begin(SKDVMBuilder* b, SKDUint32 op) {
	SKDContext* const ctx = b->base.ctx;
	const SKDUint32 at = skd_vm_here(b);
	const SKDLength n_lines = skd_vec_length(b->lines);
	if (n_lines == 0 || b->locations[n_lines - 1] != b->location) {
		skd_vec_push(ctx, b->lines, b->origin + at);
		skd_vec_push(ctx, b->locations, b->location);
	}
	skd_vm_word(b, op * 2 + b->unchecked);
	return at;
}

static SKDUint32 skd_vm_emit1(SKDVMBuilder* b, SKDUint32 op, SKDUint32 x) {
	const SKDUint32 at = skd_vm_begin(b, op);
	skd_vm_word(b, x);
	return at;
}

static SKDUint32 skd_vm_emit2(SKDVMBuilder* b, SKDUint32 op, SKDUint32 x, SKDUint32 y) {
	const SKDUint32 at = skd_vm_emit1(b, op, x);
	skd_vm_word(b, y);
	return at;
}

static SKDUint32 skd_vm_emit3(SKDVMBuilder* b, SKDUint32 op, SKDUint32 x, SKDUint32 y, SKDUint32 z)
{
	const SKDUint32 at = skd_vm_emit2(b, op, x, y);
	skd_vm_word(b, z);
	return at;
}

static SKDUint32 skd_vm_element(SKDVMBuilder* b, const SKDType* type, SKDUint32 index) {
	const SKDLength length = skd_type_length(type);
	if (type->kind != SKD_TYPE_KIND_STRUCT && index >= length) {
		skd_vm_emit1(b, SKD_VM_OP_TRAP, SKD_VM_FAULT(INDEX));
		index = (SKDUint32)(length - 1);
	}
	return (SKDUint32)skd_layout_offset(type, index);
}

static void skd_vm_emit_imm(SKDVMBuilder* b, SKDUint32 to, SKDUint32 bytes, SKDUint64 bits) {
	skd_vm_emit2(b, SKD_VM_OP_MOVE_IMM + skd_ctz(bytes), to, (SKDUint32)bits);
	if (bytes == 8) {
		skd_vm_word(b, (SKDUint32)(bits >> 32));
	}
}

static void skd_vm_emit_literal(SKDVMBuilder* b, SKDUint32 to, SKDUint32 bytes, SKDUint64 bits,
                                SKDUint32 lanes)
{
	const SKDUint32 size = lanes * bytes;
	for (SKDUint32 done = 0, width = 8; done < size; done += width) {
		SKDUint64 imm = 0;
		for (width = 8; width > size - done || ((to + done) & (width - 1)) != 0;) {
			width >>= 1;
		}
		for (SKDUint32 i = 0; i < width; i += bytes) {
			imm |= bits << i * 8;
		}
		skd_vm_emit_imm(b, to + done, width, imm);
	}
}

static void skd_vm_emit_chunks(SKDVMBuilder* b, SKDUint32 family, const SKDType* type, SKDUint32 x,
                               SKDUint32 y)
{
	const SKDBool load = family == SKD_VM_OP_LOAD;
	const SKDBool store = family == SKD_VM_OP_STORE;
	const SKDUint32 size = (SKDUint32)type->size;
	const SKDUint32 offsets = (store ? 0 : x) | (load ? 0 : y);
	const SKDUint32 low = offsets & (0 - offsets);
	const SKDUint32 align = SKD_MIN(SKD_MIN(low == 0 ? 16 : low, skd_type_align(type)), 16);
	const SKDBool blocks = family != SKD_VM_OP_EXTRACT && family != SKD_VM_OP_INSERT;
	const SKDUint32 block = load
		? SKD_VM_OP_LOAD_BLOCK
		: (store ? SKD_VM_OP_STORE_BLOCK : SKD_VM_OP_MOVE_BLOCK);
	for (SKDUint32 at = 0, width = 16; at < size; at += width) {
		for (width = 16; width > size - at || width > align || (at & (width - 1)) != 0;) {
			width >>= 1;
		}
		const SKDUint32 count = (size - at) / width;
		const SKDBool bulk = blocks && count > 4;
		const SKDUint32 op = (bulk ? block : family) + skd_ctz(width);
		skd_vm_emit2(b, op, x + (store ? 0 : at), y + (load ? 0 : at));
		if (load || store) {
			skd_vm_word(b, at);
		}
		if (bulk) {
			skd_vm_word(b, count);
			width *= count;
		}
	}
}

static void skd_vm_emit_move(SKDVMBuilder* b, SKDUint32 to, SKDUint32 from, const SKDType* type) {
	if (to != from) {
		skd_vm_emit_chunks(b, SKD_VM_OP_MOVE, type, to, from);
	}
}

static SKDUint32 skd_vm_bytes(const SKDType* type) {
	return skd_type_scalar_of(type).bits / 8;
}

static SKDUint64 skd_vm_bits(const SKDVMBuilder* b, const SKDIRInst* inst, SKDLength index) {
	const SKDGenerator* const gen = &b->base;
	const SKDIRLiteral literal = skd_ir_operand_literal(gen->module, gen->function, inst, index);
	return skd_const_encode(skd_type_scalar_of(literal.type), literal.imm);
}

static SKDUint32 skd_vm_scratch(const SKDVMBuilder* b, SKDLength index) {
	return b->scratch + (SKDUint32)(index % 4) * SKD_VM_SCRATCH_SIZE;
}

static SKDUint32 skd_vm_slot(SKDVMBuilder* b, const SKDIRInst* inst, SKDLength index) {
	if (!skd_ir_is_literal_at(inst, index)) {
		return b->slots[skd_ir_index(inst, index)];
	}
	const SKDUint32 to = skd_vm_scratch(b, index);
	const SKDUint32 bytes = skd_vm_bytes(skd_gen_operand_type(&b->base, inst, index));
	skd_vm_emit_literal(b, to, bytes, skd_vm_bits(b, inst, index), 1);
	return to;
}

static void skd_vm_emit_splat(SKDVMBuilder* b, SKDUint32 to, SKDUint32 from, SKDUint32 bytes,
                              SKDUint32 lanes)
{
	skd_vm_emit2(b, SKD_VM_OP_SPLAT + skd_ctz(bytes) * 3 + lanes - 2, to, from);
}

static void skd_vm_emit_copy(SKDVMBuilder* b, const SKDIRInst* inst, SKDLength index, SKDUint32 to,
                             const SKDType* type)
{
	const SKDType* const under = skd_type_underlying(type);
	const SKDType* const have = skd_type_underlying(skd_gen_operand_type(&b->base, inst, index));
	const SKDUint32 bytes = skd_vm_bytes(under);
	SKDUint32 cols = 1;
	SKDUint32 lanes = skd_type_lanes(under);
	SKDUint32 stride = 0;
	if (under->kind == SKD_TYPE_KIND_MATRIX) {
		cols = skd_type_cols(under);
		lanes = skd_type_rows(under);
		stride = skd_layout_stride(under);
	}
	if (skd_ir_is_literal_at(inst, index)) {
		for (SKDUint32 c = 0; c < cols; c++) {
			skd_vm_emit_literal(b, to + c * stride, bytes, skd_vm_bits(b, inst, index), lanes);
		}
		return;
	}
	const SKDUint32 from = b->slots[skd_ir_index(inst, index)];
	if (have->kind != SKD_TYPE_KIND_SCALAR || under->kind == SKD_TYPE_KIND_SCALAR) {
		skd_vm_emit_move(b, to, from, have);
		return;
	}
	for (SKDUint32 c = 0; c < cols; c++) {
		skd_vm_emit_splat(b, to + c * stride, from, bytes, lanes);
	}
}

static void skd_vm_mark_phis(SKDVMBuilder* b, const SKDIRBlock* block, SKDLength first, SKDBool on)
{
	for (SKDLength n = first + skd_ir_count_phis(block, first), i = first; i < n; i++) {
		const SKDUint32 root = b->live[skd_ir_result(skd_slice_addr(block->insts, i)->inst)].root;
		if (on) {
			skd_bitset_mark(&b->phis, root);
		} else {
			skd_bitset_clear(&b->phis, root);
		}
	}
}

static void skd_vm_emit_moves(SKDVMBuilder* b, const SKDIRBlock* block, SKDLength first,
                              SKDLength edge)
{
	const SKDLength count = skd_ir_count_phis(block, first);
	skd_vm_mark_phis(b, block, first, true);
	for (SKDUint32 pass = 0; pass < 2; pass++) {
		SKDUint64 at = 0;
		for (SKDLength i = 0; i < count; i++) {
			const SKDIRInst* const phi = skd_slice_addr(block->insts, first + i)->inst;
			const SKDIRValue result = skd_ir_result(phi);
			const SKDIRValue source = skd_ir_index(phi, edge);
			const SKDType* const type = skd_gen_type_of(&b->base, result);
			const SKDBool literal = skd_ir_is_literal_at(phi, edge);
			const SKDBool moved = literal || b->slots[source] != b->slots[result];
			const SKDBool staged = !literal && moved
			                    && skd_bitset_test(&b->phis, b->live[source].root);
			b->unchecked = !b->live[result].tracked;
			if (staged) {
				const SKDUint32 temp = b->temps + skd_type_place(type, &at);
				if (pass == 0) {
					skd_vm_emit_move(b, temp, b->slots[source], type);
				} else {
					skd_vm_emit_move(b, b->slots[result], temp, type);
				}
			} else if (pass == 1 && moved) {
				skd_vm_emit_copy(b, phi, edge, b->slots[result], type);
			}
		}
	}
	skd_vm_mark_phis(b, block, first, false);
}

static SKDBool skd_vm_is_empty_arm(const SKDVMBuilder* b, const SKDIRBlock* arm,
                                   const SKDIRBlock* join, SKDLength first, SKDLength edge)
{
	if (skd_ir_next(b->base.function, arm) || skd_slice_length(arm->insts) != 1
	 || skd_ir_opcode(skd_slice_addr(arm->insts, 0)->inst) != SKD_IR_YIELD)
	{
		return false;
	}
	for (SKDLength n = skd_ir_count_phis(join, first), i = 0; i < n; i++) {
		const SKDIRInst* const phi = skd_slice_addr(join->insts, first + i)->inst;
		if (skd_ir_is_literal_at(phi, edge)
		 || b->slots[skd_ir_index(phi, edge)] != b->slots[skd_ir_result(phi)])
		{
			return false;
		}
	}
	return true;
}

static void skd_vm_backpatch(SKDVMBuilder* b, SKDVec(SKDUint32) patches, SKDLength first) {
	const SKDUint32 here = skd_vm_here(b);
	for (SKDLength n = skd_vec_length(patches), i = first; i < n; i++) {
		skd_vm_patch(b, patches[i] + 1, here - patches[i]);
	}
	skd_vec_resize(b->base.ctx, patches, first);
}

static void skd_vm_emit_inst(SKDVMBuilder* b, const SKDIRBlock* block, SKDLength index);

static void skd_vm_blocks(SKDVMBuilder* b, const SKDIRBlock* block, SKDVMStep step) {
	for (; block; block = skd_ir_next(b->base.function, block)) {
		for (SKDLength n = skd_slice_length(block->insts), i = 0; i < n; i++) {
			step(b, block, i);
		}
	}
}

static void skd_vm_emit_if(SKDVMBuilder* b, const SKDIRBlock* block, SKDLength index) {
	const SKDIRInst* const inst = skd_slice_addr(block->insts, index)->inst;
	const SKDIRFunction* const fn = b->base.function;
	const SKDIRBlock* const arms[2] = { skd_ir_block(fn, inst, 0), skd_ir_block(fn, inst, 1) };
	const SKDBool skip0 = skd_vm_is_empty_arm(b, arms[0], block, index + 1, 0);
	const SKDBool skip1 = skd_vm_is_empty_arm(b, arms[1], block, index + 1, 1);
	const SKDVMArm outer = b->arm;
	const SKDLength patches = skd_vec_length(b->yields);
	if (skip0 && skip1) {
		return;
	}
	const SKDUint32 test = skd_vm_slot(b, inst, 0);
	const SKDUint32 at = skd_vm_emit2(b, skip0 ? SKD_VM_OP_JUMP_IF : SKD_VM_OP_JUMP_IFNOT, test, 0);
	b->arm = skd_agg(SKDVMArm){ block, index + 1, skip0, skip0 || skip1 };
	skd_vm_blocks(b, arms[skip0], skd_vm_emit_inst);
	skd_vm_patch(b, at + 2, skd_vm_here(b) - at);
	b->arm.edge = 1;
	b->arm.tail = true;
	if (!skip0 && !skip1) {
		skd_vm_blocks(b, arms[1], skd_vm_emit_inst);
	}
	skd_vm_backpatch(b, b->yields, patches);
	b->arm = outer;
}

static void skd_vm_emit_loop(SKDVMBuilder* b, const SKDIRBlock* block, SKDLength index) {
	const SKDIRInst* const inst = skd_slice_addr(block->insts, index)->inst;
	const SKDVMLoop outer = b->loop;
	const SKDLength patches = skd_vec_length(b->breaks);
	b->loop.body = skd_ir_block(b->base.function, inst, 0);
	b->loop.exit = block;
	b->loop.after = index + 1;
	skd_vm_emit_moves(b, b->loop.body, 0, 0);
	b->loop.start = skd_vm_here(b);
	skd_vm_blocks(b, b->loop.body, skd_vm_emit_inst);
	skd_vm_backpatch(b, b->breaks, patches);
	b->loop = outer;
}

static void skd_vm_emit_lanes(SKDVMBuilder* b, const SKDIRBlock* block, const SKDIRInst* inst,
                              SKDUint32 op, SKDIRValue result)
{
	const SKDType* const type = skd_type_underlying(skd_gen_type_of(&b->base, result));
	const SKDLength first = skd_ir_names_type(skd_ir_opcode(inst));
	const SKDLength count = skd_slice_length(skd_ir_operands(inst)) - first;
	const SKDType* const source = skd_type_underlying(skd_gen_operand_type(&b->base, inst, first));
	const SKDBool matrix = type->kind == SKD_TYPE_KIND_MATRIX;
	SKDUint32 cols = 1;
	SKDUint32 lanes = SKD_MAX(skd_type_lanes(type), skd_type_lanes(source));
	SKDUint32 into = 0;
	if (matrix) {
		cols = skd_type_cols(type);
		lanes = skd_type_rows(type);
		into = skd_layout_stride(type);
	}
	SKDUint32 x[4] = { 0, 0, 0, 0 };
	SKDUint32 step[4] = { 0, 0, 0, 0 };
	for (SKDLength k = 0; k < count; k++) {
		const SKDType* const operand = skd_gen_operand_type(&b->base, inst, first + k);
		const SKDType* const have = skd_type_underlying(operand);
		const SKDBool splat = have->kind == SKD_TYPE_KIND_SCALAR && (lanes > 1 || matrix);
		const SKDUint32 bytes = skd_vm_bytes(have);
		x[k] = skd_vm_scratch(b, k);
		if (skd_ir_is_literal_at(inst, first + k)) {
			const SKDUint64 bits = skd_vm_bits(b, inst, first + k);
			skd_vm_emit_literal(b, x[k], bytes, bits, splat ? lanes : 1);
		} else if (splat) {
			skd_vm_emit_splat(b, x[k], b->slots[skd_ir_index(inst, first + k)], bytes, lanes);
		} else {
			x[k] = b->slots[skd_ir_index(inst, first + k)];
			step[k] = matrix ? skd_layout_stride(have) : 0;
		}
	}
	for (SKDUint32 c = 0; c < cols; c++) {
		skd_vm_emit2(b, op + lanes - 1, skd_ir_block_fast(block), b->slots[result] + c * into);
		for (SKDLength k = 0; k < count; k++) {
			skd_vm_word(b, x[k] + c * step[k]);
		}
	}
}

static void skd_vm_emit_convert(SKDVMBuilder* b, const SKDIRBlock* block, const SKDIRInst* inst) {
	const SKDIRValue result = skd_ir_result(inst);
	const SKDType* const type = skd_gen_type_of(&b->base, result);
	const SKDScalarType from = skd_type_scalar_of(skd_gen_operand_type(&b->base, inst, 1));
	const SKDUint32 op = skd_vm_convert(from, skd_type_scalar_of(type));
	if (op == SKD_VM_OP_ILLEGAL) {
		skd_vm_emit_copy(b, inst, 1, b->slots[result], type);
		return;
	}
	skd_vm_emit_lanes(b, block, inst, op, result);
}

static void skd_vm_emit_pair(SKDVMBuilder* b, const SKDIRBlock* block, const SKDIRInst* inst,
                             SKDIROpcode low, SKDIROpcode high)
{
	const SKDIRValue result = skd_ir_result(inst);
	const SKDScalarType scalar = skd_type_scalar_of(skd_gen_operand_type(&b->base, inst, 0));
	skd_vm_emit_lanes(b, block, inst, skd_vm_kernel_of(low, scalar), result);
	skd_vm_emit_lanes(b, block, inst, skd_vm_kernel_of(high, scalar), result + 1);
}

static void skd_vm_emit_mmul(SKDVMBuilder* b, const SKDIRBlock* block, const SKDIRInst* inst) {
	const SKDType* const type = skd_type_underlying(skd_gen_type_of(&b->base, skd_ir_result(inst)));
	const SKDType* const left = skd_gen_operand_type(&b->base, inst, 0);
	const SKDType* const right = skd_gen_operand_type(&b->base, inst, 1);
	const SKDBool lmatrix = left->kind == SKD_TYPE_KIND_MATRIX;
	const SKDBool rmatrix = right->kind == SKD_TYPE_KIND_MATRIX;
	const SKDUint32 bytes = skd_vm_bytes(type);
	if (left->kind == SKD_TYPE_KIND_SCALAR || right->kind == SKD_TYPE_KIND_SCALAR
	 || (!lmatrix && !rmatrix))
	{
		const SKDIROpcode opcode = skd_type_is_float(type) ? SKD_IR_FMUL : SKD_IR_IMUL;
		const SKDUint32 op = skd_vm_kernel_of(opcode, skd_type_scalar_of(type));
		skd_vm_emit_lanes(b, block, inst, op, skd_ir_result(inst));
		return;
	}
	SKDUint32 rows = 1;
	SKDUint32 inner;
	SKDUint32 left_stride = 1;
	if (lmatrix) {
		rows = skd_type_rows(left);
		inner = skd_type_cols(left);
		left_stride = skd_layout_stride(left) / bytes;
	} else {
		inner = skd_type_rows(right);
	}
	SKDUint32 cols = 1;
	SKDUint32 right_stride = inner;
	if (rmatrix) {
		cols = skd_type_cols(right);
		right_stride = skd_layout_stride(right) / bytes;
	}
	const SKDBool square = type->kind == SKD_TYPE_KIND_MATRIX;
	const SKDUint32 out_stride = square ? skd_layout_stride(type) / bytes : 1;
	const SKDUint32 dims = skd_vm_dims(rows, inner, cols, left_stride, right_stride, out_stride);
	const SKDUint32 fast = skd_ir_block_fast(block);
	const SKDUint32 out = b->slots[skd_ir_result(inst)];
	skd_vm_emit3(b, SKD_VM_OP_PRODUCT_F16 + (bytes == 4), fast, out, b->slots[skd_ir_index(inst, 0)]);
	skd_vm_word(b, b->slots[skd_ir_index(inst, 1)]);
	skd_vm_word(b, dims);
}

static void skd_vm_emit_index(SKDVMBuilder* b, const SKDIRInst* inst, SKDLength index,
                              const SKDType* type)
{
	const SKDUint32 bytes = skd_vm_bytes(skd_gen_operand_type(&b->base, inst, index));
	const SKDUint32 stride = skd_layout_stride(type);
	const SKDUint64 length = skd_type_length(skd_type_underlying(type));
	const SKDUint32 op = SKD_VM_OP_INDEX + skd_ctz(bytes);
	skd_vm_emit3(b, op, b->slots[skd_ir_index(inst, index)], stride, (SKDUint32)length);
	skd_vm_word(b, (SKDUint32)(length >> 32));
}

static void skd_vm_emit_access(SKDVMBuilder* b, const SKDIRInst* inst) {
	const SKDType* const pointee = skd_type_nonref(skd_gen_operand_type(&b->base, inst, 0));
	const SKDUint32 out = b->slots[skd_ir_result(inst)];
	const SKDUint32 ref = b->slots[skd_ir_index(inst, 0)];
	if (skd_ir_is_literal_at(inst, 1)) {
		const SKDUint32 offset = skd_vm_element(b, pointee, skd_ir_index(inst, 1));
		skd_vm_emit3(b, SKD_VM_OP_LEA, out, ref, offset);
		return;
	}
	skd_vm_emit_index(b, inst, 1, pointee);
	skd_vm_emit2(b, SKD_VM_OP_LEA_INDEX, out, ref);
}

static void skd_vm_emit_extract(SKDVMBuilder* b, const SKDIRInst* inst) {
	const SKDType* const type = skd_gen_operand_type(&b->base, inst, 0);
	const SKDType* const part = skd_gen_type_of(&b->base, skd_ir_result(inst));
	const SKDUint32 out = b->slots[skd_ir_result(inst)];
	const SKDUint32 from = b->slots[skd_ir_index(inst, 0)];
	if (skd_ir_is_literal_at(inst, 1)) {
		skd_vm_emit_move(b, out, from + skd_vm_element(b, type, skd_ir_index(inst, 1)), part);
		return;
	}
	skd_vm_emit_index(b, inst, 1, type);
	skd_vm_emit_chunks(b, SKD_VM_OP_EXTRACT, part, out, from);
}

static void skd_vm_emit_insert(SKDVMBuilder* b, const SKDIRInst* inst) {
	const SKDType* const type = skd_gen_type_of(&b->base, skd_ir_result(inst));
	const SKDType* const part = skd_gen_operand_type(&b->base, inst, 1);
	const SKDUint32 out = b->slots[skd_ir_result(inst)];
	skd_vm_emit_move(b, out, b->slots[skd_ir_index(inst, 0)], type);
	if (skd_ir_is_literal_at(inst, 2)) {
		const SKDUint32 offset = skd_vm_element(b, type, skd_ir_index(inst, 2));
		skd_vm_emit_copy(b, inst, 1, out + offset, part);
		return;
	}
	const SKDUint32 from = skd_vm_slot(b, inst, 1);
	skd_vm_emit_index(b, inst, 2, type);
	skd_vm_emit_chunks(b, SKD_VM_OP_INSERT, part, out, from);
}

static void skd_vm_emit_construct(SKDVMBuilder* b, const SKDIRInst* inst) {
	const SKDIRValue result = skd_ir_result(inst);
	const SKDType* const type = skd_type_underlying(skd_gen_type_of(&b->base, result));
	SKDUint64 at = 0;
	for skd_slice_enumerate(i, skd_ir_operands(inst)) {
		const SKDType* const part = skd_gen_operand_type(&b->base, inst, i);
		const SKDUint64 offset = type->kind == SKD_TYPE_KIND_VECTOR ? at : skd_layout_offset(type, i);
		skd_vm_emit_copy(b, inst, i, b->slots[result] + (SKDUint32)offset, part);
		at += skd_vm_size(part);
	}
}

static void skd_vm_emit_shuffle(SKDVMBuilder* b, const SKDIRInst* inst) {
	const SKDIRValue result = skd_ir_result(inst);
	const SKDType* const type = skd_gen_type_of(&b->base, result);
	const SKDUint32 mask = skd_ir_index(inst, 1);
	const SKDUint32 from = b->slots[skd_ir_index(inst, 0)];
	const SKDUint32 bytes = skd_vm_bytes(type);
	const SKDUint32 op = SKD_VM_OP_MOVE + skd_ctz(bytes);
	for (SKDUint32 n = skd_type_lanes(type), i = 0; i < n; i++) {
		const SKDUint32 lane = mask >> i * 2 & 3;
		skd_vm_emit2(b, op, b->slots[result] + i * bytes, from + lane * bytes);
	}
}

static void skd_vm_emit_transpose(SKDVMBuilder* b, const SKDIRInst* inst) {
	const SKDIRValue result = skd_ir_result(inst);
	const SKDType* const type = skd_gen_type_of(&b->base, result);
	const SKDUint32 from = b->slots[skd_ir_index(inst, 0)];
	const SKDUint32 bytes = skd_vm_bytes(type);
	const SKDUint32 into = skd_layout_stride(type);
	const SKDUint32 stride = skd_layout_stride(skd_gen_operand_type(&b->base, inst, 0));
	const SKDUint32 op = SKD_VM_OP_MOVE + skd_ctz(bytes);
	const SKDUint32 cols = skd_type_cols(type);
	const SKDUint32 rows = skd_type_rows(type);
	for (SKDUint32 c = 0; c < cols; c++) {
		for (SKDUint32 r = 0; r < rows; r++) {
			skd_vm_emit2(b, op, b->slots[result] + c * into + r * bytes, from + r * stride + c * bytes);
		}
	}
}

static void skd_vm_emit_select(SKDVMBuilder* b, const SKDIRInst* inst) {
	const SKDIRValue result = skd_ir_result(inst);
	const SKDType* const type = skd_gen_type_of(&b->base, result);
	const SKDType* const cond = skd_gen_operand_type(&b->base, inst, 0);
	const SKDUint32 out = b->slots[result];
	const SKDUint32 bytes = skd_vm_bytes(type);
	if (skd_ir_is_literal_at(inst, 0)) {
		skd_vm_emit_copy(b, inst, skd_vm_bits(b, inst, 0) ? 1 : 2, out, type);
		return;
	} else if (cond->kind == SKD_TYPE_KIND_SCALAR) {
		const SKDUint32 test = b->slots[skd_ir_index(inst, 0)];
		const SKDUint32 branch = skd_vm_emit2(b, SKD_VM_OP_JUMP_IFNOT, test, 0);
		skd_vm_emit_copy(b, inst, 1, out, type);
		const SKDUint32 jump = skd_vm_emit1(b, SKD_VM_OP_JUMP, 0);
		skd_vm_patch(b, branch + 2, skd_vm_here(b) - branch);
		skd_vm_emit_copy(b, inst, 2, out, type);
		skd_vm_patch(b, jump + 1, skd_vm_here(b) - jump);
		return;
	}
	const SKDType* const yes_type = skd_gen_operand_type(&b->base, inst, 1);
	const SKDType* const no_type = skd_gen_operand_type(&b->base, inst, 2);
	const SKDUint32 yes_stride = yes_type->kind == SKD_TYPE_KIND_SCALAR ? 0 : bytes;
	const SKDUint32 no_stride = no_type->kind == SKD_TYPE_KIND_SCALAR ? 0 : bytes;
	const SKDUint32 yes = skd_vm_slot(b, inst, 1);
	const SKDUint32 no = skd_vm_slot(b, inst, 2);
	const SKDUint32 op = SKD_VM_OP_SELECT + skd_ctz(bytes);
	const SKDUint32 test = b->slots[skd_ir_index(inst, 0)];
	for (SKDUint32 n = skd_type_lanes(type), i = 0; i < n; i++) {
		skd_vm_emit3(b, op, out + i * bytes, test + i * 4, yes + i * yes_stride);
		skd_vm_word(b, no + i * no_stride);
	}
}

static SKDBool skd_vm_is_undef(const SKDVMBuilder* b, const SKDIRInst* inst, SKDLength index) {
	const SKDIRInst* const def = skd_ir_operand_def(b->base.function, inst, index);
	return def && skd_ir_opcode(def) == SKD_IR_UNDEF;
}

static void skd_vm_emit_store(SKDVMBuilder* b, const SKDIRInst* inst) {
	const SKDType* const type = skd_gen_operand_type(&b->base, inst, 1);
	const SKDUint32 to = b->slots[skd_ir_index(inst, 0)];
	if (skd_vm_is_undef(b, inst, 1)) {
		skd_vm_emit3(b, SKD_VM_OP_STORE_UNDEF, to, skd_vm_size(type), 0);
		return;
	}
	skd_vm_emit_chunks(b, SKD_VM_OP_STORE, type, to, skd_vm_slot(b, inst, 1));
}

static SKDUint32 skd_vm_extern(const SKDVMBuilder* b, SKDUint32 function) {
	const SKDWords externs = b->base.options->externs;
	return function < skd_slice_length(externs) ? skd_slice_load(externs, function) : 0;
}

static void skd_vm_emit_call(SKDVMBuilder* b, const SKDIRInst* inst) {
	const SKDUint32 function = skd_ir_index(inst, 0);
	const SKDIRFunction* const callee = skd_slice_load(b->base.module->functions, function);
	const SKDType* const signature = callee->symbol.type;
	const SKDTypes inputs = skd_type_params(signature);
	const SKDTypes outputs = skd_type_results(signature);
	const SKDUint32 outgoing = 0u - (SKDUint32)b->size;
	SKDUint32 params[SKD_IR_PARAMS + SKD_IR_IMPLICIT];
	SKDUint32 results[SKD_IR_LIMIT];
	skd_vm_signature_frame(signature, params, results);
	if (!skd_ir_body(callee) && !skd_vm_extern(b, function)) {
		skd_vm_begin(b, SKD_VM_OP_ILLEGAL);
		return;
	}
	for skd_slice_enumerate(i, inputs) {
		skd_vm_emit_copy(b, inst, i + 1, outgoing + params[i], skd_slice_load(inputs, i));
	}
	const SKDUint32 call = skd_vm_emit1(b, SKD_VM_OP_CALL, 0);
	skd_vec_push(b->base.ctx, b->calls, (SKDUint64)(call + 1) << 32 | function);
	const SKDUint32 n_results = skd_ir_result_count(b->base.module, b->base.function, inst);
	for (SKDUint32 i = 0; i < n_results; i++) {
		const SKDType* const type = skd_slice_load(outputs, i);
		skd_vm_emit_move(b, b->slots[skd_ir_result(inst) + i], outgoing + results[i], type);
	}
}

static void skd_vm_emit_scan(SKDVMBuilder* b, const SKDIRInst* inst, SKDUint32 out,
                             const SKDType* type)
{
	if (skd_ir_index(inst, 1) != SKD_IR_SCAN_EXCLUSIVE) {
		skd_vm_emit_copy(b, inst, 0, out, type);
		return;
	}
	const SKDScalarType scalar = skd_type_scalar_of(type);
	const SKDUint64 identity = skd_const_encode(scalar, skd_ir_identity(skd_ir_opcode(inst), scalar));
	skd_vm_emit_literal(b, out, skd_vm_bytes(type), identity, skd_type_lanes(type));
}

static void skd_vm_emit_bit(SKDVMBuilder* b, const SKDIRInst* inst, SKDUint32 out) {
	const SKDUint32 one = skd_vm_scratch(b, 1);
	skd_vm_emit_imm(b, one, 4, 1);
	skd_vm_emit2(b, skd_vm_kernel_of(SKD_IR_BAND, SKD_TYPE_U32_.scalar), 0, out);
	skd_vm_word(b, b->slots[skd_ir_index(inst, 0)]);
	skd_vm_word(b, one);
}

static void skd_vm_emit_atomic(SKDVMBuilder* b, const SKDIRInst* inst) {
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDIRValue result = skd_ir_result(inst);
	const SKDType* const type = skd_type_nonref(skd_gen_operand_type(&b->base, inst, 0));
	const SKDScalarType scalar = skd_type_scalar_of(type);
	const SKDBool swaps = opcode == SKD_IR_ATOMICCMPXCHG;
	const SKDUint32 ref = b->slots[skd_ir_index(inst, 0)];
	const SKDUint32 update = skd_vm_scratch(b, 0);
	SKDUint32 old = 0;
	if (result) {
		old = b->slots[result];
		skd_vm_emit_chunks(b, SKD_VM_OP_LOAD, type, old, ref);
	}
	if (opcode == SKD_IR_ATOMICLOAD) {
		return;
	}
	const SKDUint32 value = skd_vm_slot(b, inst, 1 + swaps);
	SKDUint32 stored = update;
	if (swaps) {
		const SKDScalarType word = skd_type_scalar_make(SKD_SCALAR_KIND_UINT, scalar.bits);
		const SKDUint32 compare = skd_vm_slot(b, inst, 1);
		const SKDUint32 equal = skd_vm_scratch(b, 3);
		skd_vm_emit3(b, skd_vm_kernel_of(SKD_IR_IEQ, word), 0, equal, old);
		skd_vm_word(b, compare);
		skd_vm_emit3(b, SKD_VM_OP_SELECT + skd_ctz(scalar.bits / 8), update, equal, value);
		skd_vm_word(b, old);
	} else if (skd_vm_kernel(opcode) != SKD_VM_OP_ILLEGAL) {
		skd_vm_emit3(b, skd_vm_kernel_of(opcode, scalar), 0, update, old);
		skd_vm_word(b, value);
	} else {
		stored = value;
	}
	skd_vm_emit_chunks(b, SKD_VM_OP_STORE, type, ref, stored);
}

static SKDBool skd_vm_is_unchecked(const SKDVMBuilder* b, const SKDIRBlock* block,
                                   const SKDIRInst* inst)
{
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDIRValue result = skd_ir_result(inst);
	const SKDUint32 promises = SKD_IR_FAST_NONANS | SKD_IR_FAST_NOINFS;
	const SKDBool promised = (skd_ir_block_fast(block) & promises) != 0;
	if (opcode == SKD_IR_LOAD || opcode == SKD_IR_STORE || opcode == SKD_IR_UNDEF
	 || opcode == SKD_IR_CALL || opcode == SKD_IR_RETURN || skd_ir_is_atomic(opcode)
	 || (result && b->live[result].tracked))
	{
		return false;
	}
	for skd_slice_enumerate(i, skd_ir_operands(inst)) {
		if (skd_ir_is_literal_at(inst, i) || skd_ir_is_none(skd_ir_operand(inst, i))) {
			continue;
		} else if (b->live[skd_ir_index(inst, i)].tracked
		        || (promised && skd_type_is_float(skd_gen_operand_type(&b->base, inst, i))))
		{
			return false;
		}
	}
	return true;
}

static void skd_vm_emit_inst(SKDVMBuilder* b, const SKDIRBlock* block, SKDLength index) {
	SKDContext* const ctx = b->base.ctx;
	const SKDIRSlot slot = skd_slice_load(block->insts, index);
	const SKDIRInst* const inst = slot.inst;
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDIRValue result = skd_ir_result(inst);
	SKDUint32 out = 0;
	const SKDType* type = SKD_NULLPTR;
	if (result) {
		out = b->slots[result];
		type = skd_gen_type_of(&b->base, result);
	}
	b->location = slot.location;
	b->unchecked = skd_vm_is_unchecked(b, block, inst);
	switch (opcode) {
	case SKD_IR_NOP: case SKD_IR_PHI: case SKD_IR_BR: case SKD_IR_ALLOCA: return;
	case SKD_IR_UNDEF:
		if (b->live[result].start) {
			skd_vm_emit2(b, SKD_VM_OP_UNDEF, out, skd_vm_size(type));
		}
		return;
	case SKD_IR_GLOBAL: {
		const SKDUint32 id = skd_ir_index(inst, 0);
		const SKDIRGlobal* const global = skd_slice_load(b->base.module->globals, id);
		if (global->storage == SKD_IR_STORAGE_BOUND || skd_ir_global_is_unset(global)) {
			skd_vm_begin(b, SKD_VM_OP_ILLEGAL);
			return;
		}
		skd_vec_push(ctx, b->relocs, (SKDUint64)(skd_vm_here(b) + 2) << 32 | id);
		skd_vm_emit_imm(b, out, 8, 0);
		return;
	}
	case SKD_IR_BITCAST: skd_vm_emit_move(b, out, skd_vm_slot(b, inst, 1), type); return;
	case SKD_IR_LOAD:
		skd_vm_emit_chunks(b, SKD_VM_OP_LOAD, type, out, b->slots[skd_ir_index(inst, 0)]);
		return;
	case SKD_IR_STORE:      skd_vm_emit_store(b, inst);          return;
	case SKD_IR_ACCESS:     skd_vm_emit_access(b, inst);         return;
	case SKD_IR_EXTRACT:    skd_vm_emit_extract(b, inst);        return;
	case SKD_IR_INSERT:     skd_vm_emit_insert(b, inst);         return;
	case SKD_IR_CONSTRUCT:  skd_vm_emit_construct(b, inst);      return;
	case SKD_IR_SHUFFLE:    skd_vm_emit_shuffle(b, inst);        return;
	case SKD_IR_MTRANSPOSE: skd_vm_emit_transpose(b, inst);      return;
	case SKD_IR_SELECT:     skd_vm_emit_select(b, inst);         return;
	case SKD_IR_MFMUL:      skd_vm_emit_mmul(b, block, inst);    return;
	case SKD_IR_CONVERT:    skd_vm_emit_convert(b, block, inst); return;
	case SKD_IR_IF:         skd_vm_emit_if(b, block, index);     return;
	case SKD_IR_LOOP:       skd_vm_emit_loop(b, block, index);   return;
	case SKD_IR_YIELD:
		skd_vm_emit_moves(b, b->arm.join, b->arm.first, b->arm.edge);
		if (!b->arm.tail) {
			skd_vec_push(ctx, b->yields, skd_vm_emit1(b, SKD_VM_OP_JUMP, 0));
		}
		return;
	case SKD_IR_BREAK:
		skd_vm_emit_moves(b, b->loop.exit, b->loop.after, skd_ir_index(inst, 0));
		skd_vec_push(ctx, b->breaks, skd_vm_emit1(b, SKD_VM_OP_JUMP, 0));
		return;
	case SKD_IR_CONTINUE: {
		skd_vm_emit_moves(b, b->loop.body, 0, skd_ir_index(inst, 0) + 1);
		const SKDUint32 at = skd_vm_emit1(b, SKD_VM_OP_JUMP_BACK, 0);
		skd_vm_patch(b, at + 1, b->loop.start - at);
		return;
	}
	case SKD_IR_RETURN: {
		const SKDTypes outputs = skd_type_results(b->base.function->symbol.type);
		for skd_slice_enumerate(i, skd_ir_operands(inst)) {
			skd_vm_emit_copy(b, inst, i, 16 + b->results[i], skd_slice_load(outputs, i));
		}
		skd_vm_begin(b, SKD_VM_OP_RET);
		return;
	}
	case SKD_IR_CALL:  skd_vm_emit_call(b, inst); return;
	case SKD_IR_IADDC: skd_vm_emit_pair(b, block, inst, SKD_IR_IADD, SKD_IR_IADDC); return;
	case SKD_IR_ISUBB: skd_vm_emit_pair(b, block, inst, SKD_IR_ISUB, SKD_IR_ISUBB); return;
	case SKD_IR_IMULE: skd_vm_emit_pair(b, block, inst, SKD_IR_IMUL, SKD_IR_IMULHI); return;
	case SKD_IR_UMULE: skd_vm_emit_pair(b, block, inst, SKD_IR_IMUL, SKD_IR_UMULHI); return;
	case SKD_IR_BARRIER: case SKD_IR_FENCE: return;
	case SKD_IR_SIMDELECT: case SKD_IR_SIMDIALLEQUAL: case SKD_IR_SIMDFALLEQUAL:
	case SKD_IR_SIMDBALLEQUAL: skd_vm_emit_imm(b, out, 4, 1); return;
	case SKD_IR_SIMDBALLOTLSB: case SKD_IR_SIMDBALLOTMSB: case SKD_IR_ISHELPERLANE:
		skd_vm_emit_imm(b, out, 4, 0);
		return;
	case SKD_IR_SIMDBALLOT:
		skd_vm_emit_copy(b, inst, 0, out, &SKD_TYPE_B32);
		skd_vm_emit_literal(b, out + 4, 4, 0, 3);
		return;
	case SKD_IR_SIMDINVERSEBALLOT: case SKD_IR_SIMDBALLOTBIT: skd_vm_emit_bit(b, inst, out); return;
	case SKD_IR_SIMDBALLOTCOUNT:
		if (skd_ir_index(inst, 1) == SKD_IR_SCAN_EXCLUSIVE) {
			skd_vm_emit_imm(b, out, 4, 0);
		} else {
			skd_vm_emit_bit(b, inst, out);
		}
		return;
	case SKD_IR_SIMDALL: case SKD_IR_SIMDANY: case SKD_IR_SIMDBROADCAST:
	case SKD_IR_SIMDBROADCASTFIRST: case SKD_IR_SIMDSHUFFLE: case SKD_IR_SIMDSHUFFLEXOR:
	case SKD_IR_SIMDSHUFFLEUP: case SKD_IR_SIMDSHUFFLEDOWN: case SKD_IR_SIMDROTATE:
	case SKD_IR_QUADBROADCAST: case SKD_IR_QUADSWAP: skd_vm_emit_copy(b, inst, 0, out, type); return;
	default:
		if (skd_ir_is_atomic(opcode)) {
			skd_vm_emit_atomic(b, inst);
		} else if (skd_ir_is_scan(opcode)) {
			skd_vm_emit_scan(b, inst, out, type);
		} else if (skd_vm_kernel(opcode) == SKD_VM_OP_ILLEGAL) {
			skd_vm_begin(b, SKD_VM_OP_ILLEGAL);
		} else {
			const SKDType* const source = skd_gen_operand_type(&b->base, inst, skd_ir_names_type(opcode));
			const SKDUint32 op = skd_vm_kernel_of(opcode, skd_type_scalar_of(source));
			skd_vm_emit_lanes(b, block, inst, op, result);
		}
		return;
	}
}

static SKDBool skd_vm_is_staged(SKDVMBuilder* b, const SKDIRInst* phi) {
	const SKDUint32 root = b->live[skd_ir_result(phi)].root;
	for skd_slice_enumerate(e, skd_ir_operands(phi)) {
		if (skd_ir_is_literal_at(phi, e)) {
			continue;
		}
		const SKDUint32 from = b->live[skd_ir_index(phi, e)].root;
		if (from != root && skd_bitset_test(&b->phis, from)) {
			return true;
		}
	}
	return false;
}

static SKDUint64 skd_vm_measure_staging(SKDVMBuilder* b, const SKDIRBlock* block, SKDLength first) {
	const SKDLength count = skd_ir_count_phis(block, first);
	SKDUint64 at = 0;
	skd_vm_mark_phis(b, block, first, true);
	for (SKDLength i = first; i < first + count; i++) {
		const SKDIRInst* const phi = skd_slice_addr(block->insts, i)->inst;
		if (skd_vm_is_staged(b, phi)) {
			skd_type_place(skd_gen_type_of(&b->base, skd_ir_result(phi)), &at);
		}
	}
	skd_vm_mark_phis(b, block, first, false);
	return at;
}

static void skd_vm_extents(SKDVMBuilder* b, SKDUint64* temps, SKDUint64* outgoing) {
	const SKDIRFunction* const fn = b->base.function;
	for skd_slice_each(SKDIRBlock* const, block, fn->blocks) {
		for skd_slice_enumerate(i, (*block)->insts) {
			const SKDIRInst* const inst = skd_slice_addr((*block)->insts, i)->inst;
			const SKDIROpcode opcode = skd_ir_opcode(inst);
			if (opcode == SKD_IR_CALL) {
				const SKDUint32 function_id = skd_ir_index(inst, 0);
				const SKDIRFunction* const callee = skd_slice_load(b->base.module->functions, function_id);
				*outgoing = SKD_MAX(*outgoing, skd_vm_signature_frame(callee->symbol.type, SKD_NULLPTR,
					SKD_NULLPTR));
			} else if (opcode == SKD_IR_LOOP) {
				const SKDUint64 header = skd_vm_measure_staging(b, skd_ir_block(fn, inst, 0), 0);
				const SKDUint64 exit = skd_vm_measure_staging(b, *block, i + 1);
				*temps = SKD_MAX(*temps, SKD_MAX(header, exit));
			} else if (opcode == SKD_IR_IF) {
				const SKDUint64 join = skd_vm_measure_staging(b, *block, i + 1);
				*temps = SKD_MAX(*temps, join);
			}
		}
	}
}

static void skd_vm_live_use(SKDVMBuilder* b, const SKDIRInst* inst, SKDLength index) {
	if (skd_ir_is_literal_at(inst, index)) {
		return;
	}
	SKDVMLive* const live = &b->live[skd_ir_index(inst, index)];
	const SKDLength depth = skd_vec_length(b->stack);
	SKDLength low = 0;
	for (SKDLength high = depth; low < high;) {
		const SKDLength mid = low + (high - low) / 2;
		if (b->spans[b->stack[mid]].start > live->start) {
			high = mid;
		} else {
			low = mid + 1;
		}
	}
	live->end = b->at;
	if (low < depth) {
		live->outer = b->stack[low];
	}
}

static void skd_vm_live_link(SKDVMBuilder* b, const SKDIRInst* inst, SKDLength index, SKDIRValue to)
{
	if (skd_ir_is_literal_at(inst, index)) {
		return;
	}
	SKDVMLive* const from = &b->live[skd_ir_index(inst, index)];
	const SKDVMCopy link = { to, from->copies };
	skd_vec_push(b->base.ctx, b->copies, link);
	from->copies = (SKDUint32)skd_vec_length(b->copies);
}

static void skd_vm_live_edge(SKDVMBuilder* b, const SKDIRBlock* block, SKDLength first,
                             SKDLength edge)
{
	for (SKDLength n = skd_ir_count_phis(block, first), i = 0; i < n; i++) {
		skd_vm_live_use(b, skd_slice_addr(block->insts, first + i)->inst, edge);
	}
}

static void skd_vm_live_inst(SKDVMBuilder* b, const SKDIRBlock* block, SKDLength index);

static void skd_vm_live_if(SKDVMBuilder* b, const SKDIRBlock* block, SKDLength index) {
	const SKDIRInst* const inst = skd_slice_addr(block->insts, index)->inst;
	const SKDVMArm outer = b->arm;
	b->arm.join = block;
	b->arm.first = index + 1;
	for (b->arm.edge = 0; b->arm.edge < 2; b->arm.edge++) {
		skd_vm_blocks(b, skd_ir_block(b->base.function, inst, b->arm.edge), skd_vm_live_inst);
	}
	b->arm = outer;
}

static void skd_vm_live_loop(SKDVMBuilder* b, const SKDIRBlock* block, SKDLength index) {
	SKDContext* const ctx = b->base.ctx;
	const SKDIRInst* const inst = skd_slice_addr(block->insts, index)->inst;
	const SKDVMLoop outer = b->loop;
	const SKDUint32 loop = (SKDUint32)skd_vec_length(b->spans);
	const SKDVMSpan span = { b->at + 1, 0 };
	b->loop.body = skd_ir_block(b->base.function, inst, 0);
	b->loop.exit = block;
	b->loop.after = index + 1;
	skd_vm_live_edge(b, b->loop.body, 0, 0);
	skd_vec_push(ctx, b->spans, span);
	skd_vec_push(ctx, b->stack, loop);
	skd_vm_blocks(b, b->loop.body, skd_vm_live_inst);
	b->spans[loop].end = b->at;
	skd_vec_resize(ctx, b->stack, skd_vec_length(b->stack) - 1);
	b->loop = outer;
}

static void skd_vm_live_inst(SKDVMBuilder* b, const SKDIRBlock* block, SKDLength index) {
	SKDContext* const ctx = b->base.ctx;
	const SKDIRInst* const inst = skd_slice_addr(block->insts, index)->inst;
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDIRValue result = skd_ir_result(inst);
	const SKDGenerator* const gen = &b->base;
	const SKDUint32 n_results = result ? skd_ir_result_count(gen->module, gen->function, inst) : 0;
	const SKDLength n_operands = skd_slice_length(skd_ir_operands(inst));
	const SKDBool source = opcode == SKD_IR_UNDEF || opcode == SKD_IR_LOAD || opcode == SKD_IR_CALL
	                    || skd_ir_is_atomic(opcode);
	b->at++;
	for (SKDUint32 i = 0; i < n_results; i++) {
		b->live[result + i].start = b->at;
		b->live[result + i].tracked = source;
	}
	for (SKDLength n = opcode == SKD_IR_PHI ? 0 : n_operands, i = 0; i < n; i++) {
		if (opcode != SKD_IR_STORE || i != 1 || !skd_vm_is_undef(b, inst, i)) {
			skd_vm_live_use(b, inst, i);
		}
	}
	switch (opcode) {
	case SKD_IR_PHI:
		for (SKDLength i = 0; i < n_operands; i++) {
			skd_vm_live_link(b, inst, i, result);
			if (!skd_ir_is_literal_at(inst, i)) {
				skd_vec_push(ctx, b->sources, (SKDUint64)skd_ir_index(inst, i) << 32 | result);
			}
		}
		return;
	case SKD_IR_INSERT:
		skd_vm_live_link(b, inst, 0, result);
		skd_vm_live_link(b, inst, 1, result);
		skd_vec_push(ctx, b->inserts, result);
		return;
	case SKD_IR_EXTRACT: case SKD_IR_SHUFFLE: case SKD_IR_MTRANSPOSE: case SKD_IR_SIMDALL:
	case SKD_IR_SIMDANY: case SKD_IR_SIMDBALLOT: case SKD_IR_SIMDBROADCAST:
	case SKD_IR_SIMDBROADCASTFIRST: case SKD_IR_SIMDSHUFFLE: case SKD_IR_SIMDSHUFFLEXOR:
	case SKD_IR_SIMDSHUFFLEUP: case SKD_IR_SIMDSHUFFLEDOWN: case SKD_IR_SIMDROTATE:
	case SKD_IR_QUADBROADCAST: case SKD_IR_QUADSWAP:
		skd_vm_live_link(b, inst, 0, result);
		return;
	case SKD_IR_SELECT:
		skd_vm_live_link(b, inst, 1, result);
		skd_vm_live_link(b, inst, 2, result);
		return;
	case SKD_IR_BITCAST: skd_vm_live_link(b, inst, 1, result); return;
	case SKD_IR_CONVERT: {
		const SKDScalarType from = skd_type_scalar_of(skd_gen_operand_type(&b->base, inst, 1));
		const SKDScalarType to = skd_type_scalar_of(skd_gen_type_of(&b->base, result));
		if (skd_vm_convert(from, to) == SKD_VM_OP_ILLEGAL) {
			skd_vm_live_link(b, inst, 1, result);
		}
		return;
	}
	case SKD_IR_CONSTRUCT:
		for (SKDLength i = 0; i < n_operands; i++) {
			skd_vm_live_link(b, inst, i, result);
		}
		return;
	case SKD_IR_IF:    skd_vm_live_if(b, block, index); return;
	case SKD_IR_LOOP:  skd_vm_live_loop(b, block, index); return;
	case SKD_IR_YIELD: skd_vm_live_edge(b, b->arm.join, b->arm.first, b->arm.edge); return;
	case SKD_IR_BREAK:
		skd_vm_live_edge(b, b->loop.exit, b->loop.after, skd_ir_index(inst, 0));
		return;
	case SKD_IR_CONTINUE: skd_vm_live_edge(b, b->loop.body, 0, skd_ir_index(inst, 0) + 1); return;
	default:
		if (skd_ir_is_scan(opcode)) {
			skd_vm_live_link(b, inst, 0, result);
		}
		return;
	}
}

// PHIs of one block are all written on each edge into it, so each stays live until the last of them
// is defined, read or not.
static void skd_vm_live_phis(SKDVMBuilder* b) {
	for skd_slice_each(SKDIRBlock* const, block, b->base.function->blocks) {
		const SKDIRInsts insts = (*block)->insts;
		for (SKDLength n = skd_slice_length(insts), i = 0; i < n; i++) {
			const SKDLength count = skd_ir_count_phis(*block, i);
			if (count == 0) {
				continue;
			}
			const SKDIRValue last = skd_ir_result(skd_slice_addr(insts, i + count - 1)->inst);
			for (SKDLength k = 0; k < count; k++) {
				SKDVMLive* const live = &b->live[skd_ir_result(skd_slice_addr(insts, i + k)->inst)];
				live->end = SKD_MAX(live->end, b->live[last].start);
			}
			i += count - 1;
		}
	}
}

static SKDBool skd_vm_has_slot(const SKDVMBuilder* b, SKDIRValue value) {
	return skd_slice_addr(b->base.function->values, value)->type
	    && (b->live[value].start || b->slots[value] != SKD_VM_UNPLACED);
}

static SKDBool skd_vm_is_in_place(const SKDVMBuilder* b, SKDIRValue from, SKDIRValue value) {
	const SKDIRInst* const inst = skd_ir_value_def(b->base.function, value);
	const SKDIROpcode opcode = inst ? skd_ir_opcode(inst) : SKD_IR_NOP;
	if (opcode == SKD_IR_INSERT) {
		return skd_ir_index(inst, 0) == from;
	} else if (skd_vm_kernel(opcode) == SKD_VM_OP_ILLEGAL || opcode == SKD_IR_IADDC
	        || opcode == SKD_IR_ISUBB || skd_ir_is_atomic(opcode))
	{
		return false;
	}
	for skd_slice_enumerate(i, skd_ir_operands(inst)) {
		if (!skd_ir_is_literal_at(inst, i) && skd_ir_index(inst, i) == from) {
			return true;
		}
	}
	return false;
}

static SKDUint32 skd_vm_merge_next(const SKDVMLive* live, SKDUint32* x, SKDUint32* y) {
	SKDUint32* const from = !*y || (*x && live[*x].start <= live[*y].start) ? x : y;
	const SKDUint32 value = *from;
	*from = live[value].next;
	return value;
}

static SKDBool skd_vm_interferes(const SKDVMBuilder* b, SKDUint32 x, SKDUint32 y) {
	const SKDVMLive* const live = b->live;
	SKDUint32 active = 0;
	while (x || y) {
		const SKDUint32 value = skd_vm_merge_next(live, &x, &y);
		if (active && (live[value].start < live[active].end
		 || (live[value].start == live[active].end && !skd_vm_is_in_place(b, active, value))))
		{
			return true;
		}
		if (!active || live[value].end > live[active].end) {
			active = value;
		}
	}
	return false;
}

static void skd_vm_coalesce(SKDVMBuilder* b, SKDIRValue from, SKDIRValue to) {
	SKDVMLive* const live = b->live;
	const SKDUint32 x = live[from].root;
	const SKDUint32 y = live[to].root;
	const SKDUint32 count = live[x].count + live[y].count;
	if (x == y || !skd_vm_has_slot(b, from) || !skd_vm_has_slot(b, to)
	 || live[from].tracked != live[to].tracked
	 || skd_gen_type_of(&b->base, from) != skd_gen_type_of(&b->base, to)
	 || count > SKD_VM_GROUP_LIMIT
	 || skd_vm_interferes(b, live[x].first, live[y].first))
	{
		return;
	}
	const SKDUint32 root = b->slots[y] != SKD_VM_UNPLACED ? y : x;
	SKDUint32 p = live[x].first;
	SKDUint32 q = live[y].first;
	SKDUint32* link = &live[root].first;
	while (p || q) {
		const SKDUint32 value = skd_vm_merge_next(live, &p, &q);
		live[value].root = root;
		*link = value;
		link = &live[value].next;
	}
	*link = 0;
	live[root].count = count;
}

static void skd_vm_analyze(SKDVMBuilder* b) {
	SKDContext* const ctx = b->base.ctx;
	SKDVMLive* const live = b->live;
	const SKDVMSpan none = { 0, 0 };
	skd_vec_push(ctx, b->spans, none);
	for skd_vec_enumerate(i, b->live) {
		live[i].root = live[i].first = (SKDUint32)i;
		live[i].count = 1;
	}
	for skd_slice_each(const SKDIRValue, arg, b->base.function->args) {
		live[*arg].tracked = true;
	}
	b->at = 0;
	skd_vm_blocks(b, skd_ir_body(b->base.function), skd_vm_live_inst);
	skd_vm_live_phis(b);
	for (SKDLength n = skd_vec_length(b->live), i = 1; i < n; i++) {
		const SKDIRInst* const def = skd_ir_value_def(b->base.function, (SKDIRValue)i);
		if (!live[i].end && def && skd_ir_opcode(def) == SKD_IR_UNDEF) {
			live[i].start = 0;
		}
		live[i].end = SKD_MAX(SKD_MAX(live[i].end, b->spans[live[i].outer].end), live[i].start);
		if (live[i].tracked) {
			skd_vec_push(ctx, b->stack, (SKDUint32)i);
		}
	}
	while (skd_vec_length(b->stack) != 0) {
		const SKDUint32 value = skd_vec_pop(b->stack);
		for (SKDUint32 at = live[value].copies; at; at = b->copies[at - 1].next) {
			const SKDUint32 to = b->copies[at - 1].to;
			if (!live[to].tracked) {
				live[to].tracked = true;
				skd_vec_push(ctx, b->stack, to);
			}
		}
	}
	for skd_vec_each(const SKDIRValue, result, b->inserts) {
		skd_vm_coalesce(b, skd_ir_index(skd_ir_value_def(b->base.function, *result), 0), *result);
	}
	for skd_vec_each(const SKDUint64, merge, b->sources) {
		skd_vm_coalesce(b, (SKDIRValue)(*merge >> 32), (SKDIRValue)*merge);
	}
}

static void skd_vm_place_args(SKDVMBuilder* b) {
	const SKDIRFunction* const fn = b->base.function;
	SKDUint32 params[SKD_IR_PARAMS + SKD_IR_IMPLICIT];
	skd_vm_signature_frame(fn->symbol.type, params, b->results);
	for skd_vec_each(SKDUint32, slot, b->slots) {
		*slot = SKD_VM_UNPLACED;
	}
	for skd_slice_enumerate(i, fn->args) {
		b->slots[skd_slice_load(fn->args, i)] = 16 + params[i];
	}
}

static void skd_vm_place_values(SKDVMBuilder* b, SKDBool tracked) {
	const SKDIRFunction* const fn = b->base.function;
	for (SKDLength n = skd_slice_length(fn->values), i = 1; i < n; i++) {
		const SKDVMLive* const live = &b->live[i];
		if (live->root == i && live->tracked == tracked && skd_vm_has_slot(b, (SKDIRValue)i)
		 && b->slots[i] == SKD_VM_UNPLACED)
		{
			b->slots[i] = skd_vm_local(b, skd_slice_addr(fn->values, i)->type);
		}
	}
}

static void skd_vm_frame(SKDVMBuilder* b) {
	const SKDIRFunction* const fn = b->base.function;
	const SKDIRBlock* const body = skd_ir_body(fn);
	const SKDUint32 enter = skd_vm_emit1(b, SKD_VM_OP_ENTER, 0);
	SKDUint64 temps = 0;
	SKDUint64 outgoing = 0;
	b->scratch = skd_vm_reserve(b, 4 * SKD_VM_SCRATCH_SIZE, 16);
	skd_vm_place_values(b, false);
	const SKDUint32 untracked = (SKDUint32)SKD_MIN(b->locals, SKD_VM_FRAME_LIMIT);
	skd_vm_emit2(b, SKD_VM_OP_DEFINED, 0u - untracked, untracked);
	skd_vm_place_values(b, true);
	for (SKDLength n = skd_slice_length(fn->values), i = 1; i < n; i++) {
		b->slots[i] = b->slots[b->live[i].root];
	}
	for (SKDLength n = skd_ir_count_allocas(body), i = 0; i < n; i++) {
		const SKDIRSlot slot = skd_slice_load(body->insts, i);
		const SKDIRValue value = skd_ir_result(slot.inst);
		const SKDType* const type = skd_type_nonref(skd_ir_value_type(fn, value));
		b->location = slot.location;
		const SKDUint32 size = skd_vm_size(type);
		skd_vm_emit3(b, SKD_VM_OP_ALLOCA, b->slots[value], skd_vm_local(b, type), size);
	}
	skd_vm_extents(b, &temps, &outgoing);
	b->temps = skd_vm_reserve(b, temps, 16);
	b->size = SKD_ALIGN(b->locals + outgoing, 16);
	skd_vm_patch(b, enter + 1, (SKDUint32)SKD_MIN(b->size, SKD_VM_FRAME_LIMIT));
}

#define SKD_VM_SCRATCH(o, V, H, M, S) \
	V(o, lines, SKDUint32, 256) V(o, locations, SKDLocation, 256) V(o, calls, SKDUint64, 64) \
	V(o, relocs, SKDUint64, 16) V(o, globals, SKDUint64, 16) V(o, yields, SKDUint32, 16) \
	V(o, breaks, SKDUint32, 16)
#define SKD_VM_FUNCTION_SCRATCH(o, V, H, M, S) \
	V(o, slots, SKDUint32, count) V(o, live, SKDVMLive, count) V(o, spans, SKDVMSpan, 16) \
	V(o, stack, SKDUint32, 16) V(o, copies, SKDVMCopy, count) V(o, sources, SKDUint64, 16) \
	V(o, inserts, SKDIRValue, 16)

static void skd_vm_compile_function(SKDVMBuilder* b, const SKDIRFunction* fn) {
	SKDContext* const ctx = b->base.ctx;
	const SKDLength count = skd_slice_length(fn->values);
	b->base.function = fn;
	b->locals = 0;
	b->unchecked = false;
	b->arm.tail = false;
	b->location = skd_slice_addr(skd_ir_body(fn)->insts, 0)->location;
	skd_acquire_scratch_members(SKD_VM_FUNCTION_SCRATCH, b)
	b->phis = skd_acquire_scratch_bitset(ctx, count);
	skd_vec_resize(ctx, b->slots, count);
	skd_vec_resize(ctx, b->live, count);
	skd_vm_place_args(b);
	skd_vm_analyze(b);
	skd_vm_frame(b);
	skd_vm_blocks(b, skd_ir_body(fn), skd_vm_emit_inst);
	skd_release_scratch_bitset(ctx, &b->phis);
	skd_release_scratch_members(SKD_VM_FUNCTION_SCRATCH, b)
}

static void skd_vm_build(SKDStack* stack, void* udata) {
	(void)stack;
	SKDVMBuilder* const b = (SKDVMBuilder*)udata;
	SKDContext* const ctx = b->base.ctx;
	SKDStream* const stream = b->base.stream;
	const SKDIRModule* const module = b->base.module;
	const SKDLength n_functions = skd_slice_length(module->functions);
	const SKDOffset start = skd_stream_tell(stream);
	const SKDVMHeader none = { 0, 0, 0, 0, 0 };
	SKDUint64 data = 0;
	skd_stream_write(stream, &none, sizeof none);
	b->image = skd_stream_tell(stream);
	b->origin = (SKDUint32)(b->base.options->origin / 4);
	b->location = SKD_LOCATION_NONE;
	skd_acquire_scratch_members(SKD_VM_SCRATCH, b)
	SKDVec(SKDUint32) entries = skd_acquire_scratch_vec(ctx, SKDUint32, n_functions);
	for skd_slice_each(SKDIRGlobal* const, global, module->globals) {
		const SKDUint64 at = (*global)->storage != SKD_IR_STORAGE_BOUND
			? skd_type_place((*global)->symbol.type, &data)
			: 0;
		skd_vec_push(ctx, b->globals, at);
	}
	for skd_slice_enumerate(i, module->functions) {
		const SKDIRFunction* const fn = skd_slice_load(module->functions, i);
		if (!skd_ir_body(fn)) {
			skd_vec_push(ctx, entries, skd_vm_extern(b, (SKDUint32)i));
			continue;
		}
		skd_vec_push(ctx, entries, b->origin + skd_vm_here(b));
		skd_vm_compile_function(b, fn);
	}
	for skd_vec_each(const SKDUint64, call, b->calls) {
		skd_vm_patch(b, (SKDUint32)(*call >> 32), entries[(SKDUint32)*call]);
	}
	skd_stream_align(stream, b->image, 16);
	const SKDUint64 rodata = skd_stream_tell(stream) - b->image;
	for skd_vec_each(const SKDUint64, reloc, b->relocs) {
		const SKDUint64 address = (SKDUint64)b->origin * 4 + rodata + b->globals[(SKDUint32)*reloc];
		skd_vm_patch(b, (SKDUint32)(*reloc >> 32), (SKDUint32)address);
		skd_vm_patch(b, (SKDUint32)(*reloc >> 32) + 1, (SKDUint32)(address >> 32));
	}
	SKDVec(SKDUint8) bytes = skd_acquire_scratch_vec(ctx, SKDUint8, data);
	skd_vec_resize(ctx, bytes, data);
	for skd_slice_enumerate(i, module->globals) {
		const SKDIRGlobal* const global = skd_slice_load(module->globals, i);
		if (global->storage != SKD_IR_STORAGE_CONSTANT || skd_ir_global_is_unset(global)) {
			continue;
		}
		const SKDUint64* const values = skd_slice_data(global->data);
		SKDLength at = 0;
		skd_const_store(global->symbol.type, bytes + b->globals[i], values, &at);
	}
	skd_stream_write(stream, bytes, data);
	skd_stream_align(stream, start, 4);
	skd_stream_write(stream, entries, sizeof(SKDUint32) * n_functions);
	skd_stream_write(stream, b->lines, sizeof(SKDUint32) * skd_vec_length(b->lines));
	skd_stream_write(stream, b->locations, sizeof(SKDLocation) * skd_vec_length(b->locations));
	const SKDVMHeader header = {
		rodata + data, rodata, (SKDUint64)b->origin * 4, n_functions, skd_vec_length(b->lines)
	};
	skd_stream_write_at(stream, start, &header, sizeof header);
	skd_release_scratch_vec(ctx, bytes);
	skd_release_scratch_vec(ctx, entries);
	skd_release_scratch_members(SKD_VM_SCRATCH, b)
}

#undef SKD_VM_FUNCTION_SCRATCH
#undef SKD_VM_SCRATCH

SKDStatus skd_gen_vm(SKDGenerator base) {
	SKDVMBuilder b;
	return skd_gen_execute(&b.base, sizeof b, base, skd_vm_build);
}
