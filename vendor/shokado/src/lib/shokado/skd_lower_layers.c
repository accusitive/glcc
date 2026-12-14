#include "skd_gen.h"
#include "skd_context.h"
#include "skd_type.h"

typedef struct SKDLowerLayers      SKDLowerLayers;
typedef struct SKDLowerLayersFound SKDLowerLayersFound;

struct SKDLowerLayersFound {
	SKDIRValue     base;
	SKDUint32      global;
	const SKDType* image;
	const SKDType* index;
};

struct SKDLowerLayers {
	SKDIRPass     pass;
	SKDIRSite*    sites;
	SKDIROperand* indices;
	SKDUint8*     has_index;
};

static SKDBool skd_lower_layers_one(const SKDLowerLayers* layers, SKDIRValue value,
                                    SKDLowerLayersFound* found)
{
	const SKDIRInst* const inst = skd_ir_value_def(layers->pass.function, value);
	if (!inst || skd_ir_opcode(inst) != SKD_IR_LAYER) {
		return false;
	}
	const SKDIRInst* const root = skd_ir_value_def(layers->pass.function, skd_ir_index(inst, 0));
	found->base = skd_ir_index(inst, 0);
	found->global = root && skd_ir_opcode(root) == SKD_IR_GLOBAL ? skd_ir_index(root, 0) + 1 : 0;
	found->image = skd_ir_edit_type(&layers->pass.editor, found->base);
	found->index = skd_ir_is_literal_at(inst, 1)
		? SKD_NULLPTR
		: skd_ir_edit_operand_type(&layers->pass.editor, inst, 1);
	return true;
}

static SKDBool skd_lower_layers_find(const SKDLowerLayers* layers, SKDIRValue value,
                                     SKDLowerLayersFound* found)
{
	const SKDIRInst* const inst = skd_ir_value_def(layers->pass.function, value);
	const SKDIROpcode opcode = inst ? skd_ir_opcode(inst) : SKD_IR_NOP;
	if (opcode != SKD_IR_PHI && opcode != SKD_IR_SELECT) {
		return skd_lower_layers_one(layers, value, found);
	}
	const SKDLength first = opcode == SKD_IR_SELECT;
	SKDLowerLayersFound each;
	SKDBool any = false;
	for (SKDLength n = skd_slice_length(skd_ir_operands(inst)), i = first; i < n; i++) {
		const SKDIRValue in = skd_lower_value_at(inst, i);
		if (opcode == SKD_IR_PHI && in == SKD_IR_VALUE_NONE) {
			continue;
		} else if (!skd_lower_layers_one(layers, in, &each)) {
			return false;
		} else if (!any) {
			*found = each;
		} else if ((found->base != each.base && (!found->global || found->global != each.global))
		        || (found->index && each.index && found->index != each.index))
		{
			return false;
		} else {
			found->base = found->base == each.base ? found->base : SKD_IR_VALUE_NONE;
			found->index = found->index ? found->index : each.index;
		}
		any = true;
	}
	return any;
}

static SKDIROperand skd_lower_layers_coordinate(SKDLowerLayers* layers, SKDLowerPlace at,
                                                const SKDIRInst* inst, const SKDType* image,
                                                SKDIROperand index, const SKDType* type)
{
	SKDIRPass* const pass = &layers->pass;
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDBool texel = opcode == SKD_IR_IMGLOAD || opcode == SKD_IR_IMGSTORE;
	const SKDType* const lane = texel ? &SKD_TYPE_I32 : &SKD_TYPE_F32;
	const SKDUint32 lanes = skd_type_coordinates(image);
	SKDIROperand layer = index;
	if (!index.literal && type != &SKD_TYPE_I32) {
		layer = skd_lower_insert_cast(pass, at, SKD_IR_CONVERT, &SKD_TYPE_I32, index, type);
	}
	const SKDUint64 imm = skd_const_number(lane, index.word);
	SKDIROperand operands[3] = { skd_ir_operand(inst, 1), layer, skd_ir_literal(2) };
	if (!texel) {
		operands[1] = index.literal
			? skd_ir_literal_of(lane, imm)
			: skd_lower_insert_cast(pass, at, SKD_IR_CONVERT, lane, layer, &SKD_TYPE_I32);
	}
	if (!texel || !skd_type_is_cube(image)) {
		const SKDType* const vector =
			skd_lower_intern_vector(pass, skd_type_scalar_of(lane), lanes + 1);
		return skd_lower_insert(pass, at, SKD_IR_CONSTRUCT, vector, operands, 2);
	}
	const SKDIROperand pick[2] = { operands[0], skd_ir_literal(2) };
	const SKDIROperand times[2] = { operands[1], skd_ir_literal(6) };
	const SKDIROperand faces = index.literal
		? skd_ir_literal(6 * index.word)
		: skd_lower_insert(pass, at, SKD_IR_IMUL, lane, times, 2);
	const SKDIROperand face = skd_lower_insert(pass, at, SKD_IR_EXTRACT, lane, pick, 2);
	const SKDIROperand sum[2] = { face, faces };
	operands[1] = skd_lower_insert(pass, at, SKD_IR_IADD, lane, sum, 2);
	const SKDType* const vector = skd_ir_edit_operand_type(&pass->editor, inst, 1);
	return skd_lower_insert(pass, at, SKD_IR_INSERT, vector, operands, 3);
}

static void skd_lower_layers_query(SKDLowerLayers* layers, SKDLowerPlace at, SKDIRInst* inst,
                                   SKDIROperand base)
{
	SKDIRPass* const pass = &layers->pass;
	const SKDType* const type = skd_ir_edit_type(&pass->editor, skd_ir_result(inst));
	const SKDUint32 lanes = skd_type_lanes(type);
	const SKDLength n_operands = skd_slice_length(skd_ir_operands(inst));
	const SKDIROperand lod = n_operands == 2 ? skd_ir_operand(inst, 1) : SKD_IR_NONE;
	const SKDIROperand operands[2] = { base, lod };
	const SKDScalarType scalar = skd_type_scalar_of(type);
	const SKDType* const wider = skd_lower_intern_vector(pass, scalar, lanes + 1);
	const SKDIROperand size =
		skd_lower_insert(pass, at, SKD_IR_QUERYSIZE, wider, operands, n_operands);
	SKDIRSlot* const slot = skd_slice_addr(at.block->insts, at.index);
	if (lanes == 1) {
		const SKDIROperand pick[2] = { size, skd_ir_literal(0) };
		skd_lower_rebuild(pass, slot, SKD_IR_EXTRACT, pick, 2);
	} else {
		const SKDIROperand pick[2] = { size, skd_ir_literal(1u << 2 | 2u << 4) };
		skd_lower_rebuild(pass, slot, SKD_IR_SHUFFLE, pick, 2);
	}
}

static void skd_lower_layers_visit(SKDIRPass* pass, SKDIRBlock* block, SKDLength at) {
	SKDLowerLayers* const layers = (SKDLowerLayers*)pass;
	SKDIRInst* const inst = skd_slice_addr(block->insts, at)->inst;
	const SKDLowerPlace here = { block, at };
	const SKDIROpcode uncompared = skd_ir_uncompared(skd_ir_dense(skd_ir_opcode(inst)));
	const SKDBool queried = uncompared == SKD_IR_QUERYSIZE || uncompared == SKD_IR_QUERYLEVELS
	                     || uncompared == SKD_IR_QUERYSAMPLES;
	const SKDBool imaged = uncompared == SKD_IR_IMGLOAD || uncompared == SKD_IR_IMGSTORE
	                    || uncompared == SKD_IR_SAMPLE || uncompared == SKD_IR_SAMPLELOD
	                    || uncompared == SKD_IR_GATHER || queried;
	if (!imaged) {
		return;
	}
	const SKDIRValue image = skd_ir_index(inst, 0);
	const SKDIRInst* const def = skd_ir_value_def(pass->function, image);
	const SKDBool sampled = def && skd_ir_opcode(def) == SKD_IR_SAMPLED;
	const SKDIRValue layer = sampled ? skd_ir_index(def, 0) : image;
	SKDLowerLayersFound found;
	if (!skd_lower_layers_find(layers, layer, &found)) {
		return;
	}
	const SKDType* const type = found.index ? found.index : &SKD_TYPE_I32;
	const SKDIRInst* const chosen = skd_ir_value_def(pass->function, layer);
	const SKDIROpcode opcode = skd_ir_opcode(chosen);
	if (opcode != SKD_IR_LAYER && !layers->has_index[layer] && !queried) {
		const SKDLength n_operands = skd_slice_length(skd_ir_operands(chosen));
		SKDIROperand* const operands = skd_alloca_array(&pass->stack, SKDIROperand, n_operands);
		const SKDLowerPlace place = skd_lower_site(layers->sites, layer);
		for (SKDLength i = 0; i < n_operands; i++) {
			const SKDIRValue in = skd_lower_value_at(chosen, i);
			const SKDBool skip = in == SKD_IR_VALUE_NONE || (opcode == SKD_IR_SELECT && i == 0);
			const SKDIROperand operand = skd_ir_operand(chosen, i);
			operands[i] = skip ? operand : skd_ir_operand(skd_ir_value_def(pass->function, in), 1);
		}
		layers->has_index[layer] = 1;
		layers->indices[layer] = skd_lower_insert(pass, place, opcode, type, operands, n_operands);
	}
	const SKDIROperand global = skd_ir_literal(found.global - 1);
	const SKDType* target = found.image;
	SKDIROperand base = found.base != SKD_IR_VALUE_NONE
		? skd_ir_value(found.base)
		: skd_lower_insert(pass, here, SKD_IR_GLOBAL, found.image, &global, 1);
	if (sampled) {
		const SKDTypeImage* const img = skd_type_as_image(found.image);
		const SKDImageInfo info = {
			img->dimensions, SKD_IMAGE_SAMPLED, skd_type_is_layered(img),
			skd_type_is_multisampled(img)
		};
		const SKDIROperand operands[2] = { base, skd_ir_operand(def, 1) };
		skd_type_intern_image(&pass->module->types, pass->ctx, img->texel, info,
			skd_type_image_arg(found.image, 0), skd_type_image_arg(found.image, 1), &target);
		base = skd_lower_insert(pass, here, SKD_IR_SAMPLED, target, operands, 2);
	}
	skd_ir_store_operand(inst, 0, base);
	if (uncompared == SKD_IR_QUERYSIZE) {
		skd_lower_layers_query(layers, here, inst, base);
	} else if (!queried) {
		const SKDIROperand index = opcode == SKD_IR_LAYER
			? skd_ir_operand(chosen, 1)
			: layers->indices[layer];
		const SKDIROperand coord = skd_lower_layers_coordinate(layers, here, inst, target, index, type);
		skd_ir_store_operand(inst, 1, coord);
	}
	layers->sites[image].uses--;
	if (found.base != SKD_IR_VALUE_NONE) {
		layers->sites[found.base].uses++;
	}
	pass->changed++;
}

static void skd_lower_layers_sweep(SKDLowerLayers* layers, SKDIRInst* inst) {
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDIRValue result = skd_ir_result(inst);
	const SKDType* const type = skd_ir_edit_type(&layers->pass.editor, result);
	const SKDBool chosen = opcode == SKD_IR_LAYER || opcode == SKD_IR_SAMPLED
	                    || opcode == SKD_IR_PHI || opcode == SKD_IR_SELECT;
	if (!chosen || type->kind != SKD_TYPE_KIND_IMAGE || layers->sites[result].uses != 0) {
		return;
	}
	SKDArray(SKDIRValue, SKD_IR_LIMIT) unused;
	skd_array_init(unused);
	for skd_slice_enumerate(i, skd_ir_operands(inst)) {
		const SKDIRValue value = skd_lower_value_at(inst, i);
		if (value != SKD_IR_VALUE_NONE && --layers->sites[value].uses == 0) {
			skd_array_push(unused, value);
		}
	}
	skd_ir_pass_remove(&layers->pass, inst, SKD_IR_NONE);
	for skd_array_each(const SKDIRValue, value, unused) {
		SKDIRInst* const def = skd_ir_value_def(layers->pass.function, *value);
		if (def) {
			skd_lower_layers_sweep(layers, def);
		}
	}
}

static void skd_lower_layers_function(SKDIRPass* pass) {
	SKDContext* const ctx = pass->ctx;
	SKDLowerLayers* const layers = (SKDLowerLayers*)pass;
	const SKDIRFunction* const fn = pass->function;
	const SKDAllocator* const scratch = &pass->scratch->allocator;
	const SKDLength n_values = pass->values;
	layers->sites = skd_ir_pass_sites(pass);
	layers->indices = SKD_ALLOC_ARRAY(ctx, scratch, SKDIROperand, n_values, true);
	layers->has_index = SKD_ALLOC_ARRAY(ctx, scratch, SKDUint8, n_values, true);
	skd_ir_pass_each(pass, skd_lower_layers_visit);
	for skd_slice_each(SKDIRBlock* const, block, fn->blocks) {
		for skd_slice_each(const SKDIRSlot, slot, (*block)->insts) {
			skd_lower_layers_sweep(layers, slot->inst);
		}
	}
}

void skd_lower_layers(SKDIRModule* module, SKDLowerFlags flags, SKDContext* ctx) {
	(void)flags;
	SKDLowerLayers layers;
	skd_memory_fill(&layers, 0, sizeof layers);
	skd_ir_pass_apply(&layers.pass, module, ctx, skd_lower_layers_function, SKD_NULLPTR, true);
}
