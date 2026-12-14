#include "skd_ir_verify.h"
#include "skd_ir_eval.h"
#include "skd_context.h"
#include "skd_fmt.h"
#include "skd_math.h"
#include "skd_system.h"
#include "skd_table.h"
#include "skd_type.h"
#include "skd_ir.h"
#include "skd_const.h"

typedef struct SKDIRVerifyOwners SKDIRVerifyOwners;
typedef struct SKDIRVerifyCall   SKDIRVerifyCall;

enum SKDIRVerifyVisit {
	SKD_IR_VERIFY_NEW, SKD_IR_VERIFY_OPEN, SKD_IR_VERIFY_DONE
};

struct SKDIRVerifyOwners {
	const SKDIRBlock* body;
	const SKDIRInst*  owner;
	SKDIRInsts        joins; // after the innermost if
	SKDLength         arm;   // index of the current arm in the innermost if
	SKDIRInsts        exits; // after the innermost loop
	SKDBitset*        edges;
	SKDLength         depth; // in ifs and loops
	SKDUint32         region;
	const SKDIRInst*  loop_const;
};

struct SKDIRVerifyCall {
	const SKDIRModule* module;
	SKDContext*        ctx;
};

static void skd_ir_verify_block(SKDIRVerifier* verifier, const SKDIRBlock* block,
                                SKDIRVerifyOwners owners);

static SKDBool skd_ir_verify_all(SKDString text, SKDBool (*in)(SKDUint8 c)) {
	for (SKDLength n = skd_string_length(text), i = 0; i < n; i++) {
		if (!in(skd_string_at(text, i))) {
			return false;
		}
	}
	return true;
}

static SKDBool skd_ir_verify_is_identifier(SKDString name) {
	return skd_char_is_alpha(skd_string_at(name, 0)) && skd_ir_verify_all(name, skd_char_is_alnum);
}

// Check that 'name' is made of identifiers and numbers joined by '.'. Overloads and instances end
// in a number. Structs written in place are named after the field they are written for.
static SKDBool skd_ir_verify_is_unqualified(SKDString name) {
	SKDString rest = name;
	for (SKDBool first = true;; first = false) {
		const SKDLength dot = skd_string_index(rest, '.');
		const SKDString part = skd_string_slice(rest, 0, dot);
		const SKDBool number = !first && skd_string_length(part) != 0
		                    && skd_ir_verify_all(part, skd_char_is_digit);
		if (!number && !skd_ir_verify_is_identifier(part)) {
			return false;
		} else if (dot == skd_string_length(rest)) {
			return true;
		}
		rest = skd_string_drop(rest, dot + 1);
	}
}

static SKDBool skd_ir_verify_is_name(SKDString name) {
	const SKDLength split = skd_string_index(name, ':');
	const SKDString rest = skd_string_drop(name, split);
	if (split == skd_string_length(name)) {
		return skd_ir_verify_is_unqualified(name);
	}
	return skd_ir_verify_is_identifier(skd_string_slice(name, 0, split))
	    && skd_string_begins(rest, SKD_STRING("::"))
	    && skd_ir_verify_is_unqualified(skd_string_drop(rest, 2));
}

static SKDString skd_ir_verify_label(const SKDIRInst* inst) {
	return inst ? SKD_IR_OPCODES[skd_ir_opcode(inst)].name : SKD_STRING("parameters");
}

static void skd_ir_verify_report_(SKDIRVerifier* verifier, SKDString subject, SKDString message,
                                  SKDIRValue value)
{
	SKDContext* const ctx = verifier->ctx;
	const SKDDiagnostic diag = skd_diagnostic_bare(SKD_STATUS_INVALID);
	const SKDString named = verifier->owner;
	const SKDBool shown = skd_string_length(named) == 0 || skd_ir_verify_is_name(named);
	const SKDString owner = shown ? named : SKD_STRING("?");
	if (value != SKD_IR_VALUE_NONE) {
		skd_report(ctx, diag, "in @{}, {}: {} %r{}", owner, subject, message, value);
	} else {
		skd_report(ctx, diag, "in @{}, {}: {}", owner, subject, message);
	}
	skd_raise(ctx, SKD_STATUS_INVALID);
}

#define skd_ir_verify_report_at(verifier, subject, message, value) \
	skd_ir_verify_report_((verifier), SKD_STRING(subject), SKD_STRING(message), (value))
#define skd_ir_verify_report(verifier, subject, message) \
	skd_ir_verify_report_at((verifier), subject, message, SKD_IR_VALUE_NONE)
#define skd_ir_verify_fail_at(verifier, inst, message, value) \
	skd_ir_verify_report_((verifier), skd_ir_verify_label(inst), SKD_STRING(message), (value))
#define skd_ir_verify_fail(verifier, inst, message) \
	skd_ir_verify_fail_at((verifier), (inst), message, SKD_IR_VALUE_NONE)

static void skd_ir_verify_encodings(SKDIRVerifier* verifier) {
	const SKDIRBlocks blocks = verifier->function->blocks;
	for skd_slice_each(SKDIRBlock* const, elem, blocks) {
		const SKDIRInsts insts = (*elem)->insts;
		for skd_slice_each(const SKDIRSlot, slot, insts) {
			const SKDIRInst* const inst = slot->inst;
			const SKDUint32 word = inst->word;
			const SKDUint32 opcode = word & SKD_IR_OPCODE_MASK;
			const SKDLength count = word >> SKD_IR_COUNT_SHIFT;
			const SKDLength masks = skd_ir_masks(word);
			const SKDUint32* const mask = &inst->word + 1;
			const SKDLength spare = masks * 32 - (count - 4);
			SKDUint32 marked = 0;
			verifier->has_const_ops |= SKD_IR_OPCODES[opcode].phase == SKD_IR_PHASE_CONST;
			for (SKDLength i = 0; i < masks; i++) {
				marked |= mask[i];
			}
			if ((word & SKD_IR_MORE) != 0
			 && (count <= 4 || marked == 0 || (spare != 0 && mask[masks - 1] >> (32 - spare) != 0)))
			{
				skd_ir_verify_fail(verifier, inst, "has masks that mark nothing or operands it lacks");
			} else if ((word & SKD_IR_WIDE) != 0 && (word & SKD_IR_MARKS) == 0) {
				skd_ir_verify_fail(verifier, inst, "is wide without a literal");
			} else if (count < SKD_IR_OPCODES[opcode].least || count > SKD_IR_OPCODES[opcode].most) {
				skd_ir_verify_fail(verifier, inst, "has operands or results its opcode does not allow");
			}
			for (SKDLength i = 0; i < count; i++) {
				const SKDUint32 block_id = skd_ir_index(inst, i);
				const SKDIRWord word = skd_ir_word(opcode, i);
				if (skd_ir_is_fixed(opcode, i) && !skd_ir_is_literal_at(inst, i)) {
					skd_ir_verify_fail(verifier, inst, "has a value where only a literal can be");
				} else if (word != SKD_IR_WORD_BLOCK && word != SKD_IR_WORD_TARGET) {
					continue;
				} else if (block_id == 0 || block_id >= skd_slice_length(blocks)
				        || skd_bitset_test(&verifier->owned, block_id))
				{
					skd_ir_verify_fail(verifier, inst,
						"names a block that doesn't exist, is the body, or another instruction names");
				}
				skd_bitset_mark(&verifier->owned, block_id);
			}
		}
	}
}

static void skd_ir_verify_define(SKDIRVerifier* verifier, const SKDIRInst* owner, SKDIRValue value)
{
	const SKDIRValueInfos table = verifier->function->values;
	if (value == SKD_IR_VALUE_NONE || value >= skd_slice_length(table)
	 || skd_bitset_test(&verifier->defined, value))
	{
		skd_ir_verify_fail_at(verifier, owner,
			"defines a value that is out of range or already defined,", value);
	} else if (skd_slice_addr(table, value)->def != owner) {
		skd_ir_verify_fail_at(verifier, owner,
			"defines a value whose record names another instruction,", value);
	}
	skd_vec_push(verifier->ctx, verifier->scope, value);
	skd_bitset_mark(&verifier->defined, value);
	skd_bitset_mark(&verifier->ever_defined, value);
}

static void skd_ir_verify_defines(SKDIRVerifier* verifier, const SKDIRInst* inst) {
	const SKDIRValue first = skd_ir_result(inst);
	const SKDUint32 count = skd_ir_result_count(verifier->module, verifier->function, inst);
	if (count == 0 && first != SKD_IR_VALUE_NONE) {
		skd_ir_verify_fail(verifier, inst, "has a result but its callee returns nothing");
	}
	for (SKDUint32 i = 0; i < count; i++) {
		skd_ir_verify_define(verifier, inst, first + i);
	}
}

static SKDBool skd_ir_verify_is_defined(const SKDIRVerifier* verifier, SKDIRValue value) {
	return value != SKD_IR_VALUE_NONE && value < skd_slice_length(verifier->function->values)
	    && skd_bitset_test(&verifier->defined, value);
}

static void skd_ir_verify_uses(SKDIRVerifier* verifier, const SKDIRInst* inst) {
	const SKDIRValues operands = skd_ir_operands(inst);
	// PHI operands are checked at the incoming edges instead.
	const SKDBool phi = skd_ir_opcode(inst) == SKD_IR_PHI;
	for (SKDLength n = phi ? 0 : skd_slice_length(operands), i = 0; i < n; i++) {
		const SKDIRValue value = skd_slice_load(operands, i);
		if (!skd_ir_is_literal_at(inst, i) && !skd_ir_verify_is_defined(verifier, value)) {
			skd_ir_verify_fail_at(verifier, inst, "uses a value that isn't defined here,", value);
		}
	}
}

// Check that every PHI operand is defined where the corresponding edge leaves.
static void skd_ir_verify_edge(SKDIRVerifier* verifier, const SKDIRInst* jump, SKDIRInsts phis,
                               SKDLength edge)
{
	for skd_slice_each(const SKDIRSlot, elem, phis) {
		const SKDIRInst* const phi = elem->inst;
		const SKDIRValues operands = skd_ir_operands(phi);
		const SKDBool present = edge < skd_slice_length(operands);
		const SKDIRValue value = present ? skd_slice_load(operands, edge) : SKD_IR_VALUE_NONE;
		const SKDBool literal = present && skd_ir_is_literal_at(phi, edge);
		if (!literal && !skd_ir_verify_is_defined(verifier, value)) {
			skd_ir_verify_fail_at(verifier, jump, "leaves a phi without a defined value,", value);
		}
	}
}

static void skd_ir_verify_untaken(SKDIRVerifier* verifier, SKDIRInsts phis, SKDLength edge) {
	for skd_slice_each(const SKDIRSlot, elem, phis) {
		const SKDIRInst* const phi = elem->inst;
		const SKDBool present = edge < skd_slice_length(skd_ir_operands(phi));
		if (present && !skd_ir_is_none(skd_ir_operand(phi, edge))) {
			skd_ir_verify_fail(verifier, phi, "has a value from an untaken edge");
		}
	}
}

static void skd_ir_verify_mark_edge(SKDIRVerifier* verifier, const SKDIRInst* inst,
                                    SKDBitset* edges, SKDUint32 n_edges, SKDLength edge)
{
	if (skd_ir_index(inst, 0) >= n_edges) {
		skd_ir_verify_fail(verifier, inst, "has an edge its loop never numbered");
	} else if (skd_bitset_test(edges, edge)) {
		skd_ir_verify_fail(verifier, inst, "has an edge another jump of its loop has");
	}
	skd_bitset_mark(edges, edge);
}

static void skd_ir_verify_jump(SKDIRVerifier* verifier, const SKDIRInst* inst,
                               SKDIRVerifyOwners owners)
{
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDBool yield = opcode == SKD_IR_YIELD;
	const SKDIRBlock* const body = owners.body;
	if (!yield && opcode != SKD_IR_CONTINUE && opcode != SKD_IR_BREAK) {
		return;
	} else if (yield && skd_slice_data(owners.joins)) {
		skd_ir_verify_edge(verifier, inst, owners.joins, owners.arm);
		return;
	} else if (yield || !body) {
		skd_ir_verify_fail(verifier, inst, "has nothing to jump to");
	}
	const SKDUint32 index = skd_ir_index(inst, 0);
	// PHIs at the top of the body are given the entry edge first, then one edge per continue.
	if (opcode == SKD_IR_CONTINUE) {
		const SKDIRInsts heads = { skd_slice_data(body->insts), skd_ir_count_phis(body, 0) };
		skd_ir_verify_mark_edge(verifier, inst, owners.edges, body->continues, index);
		skd_ir_verify_edge(verifier, inst, heads, index + 1);
	} else {
		skd_ir_verify_mark_edge(verifier, inst, owners.edges, body->breaks, body->continues + index);
		skd_ir_verify_edge(verifier, inst, owners.exits, index);
	}
}

// Count the IDs in range for a word. Every 32-bit value is allowed for words that are not IDs.
static SKDUint64 skd_ir_verify_n_ids(const SKDIRVerifier* verifier, SKDIRWord word) {
	switch (word) {
	case SKD_IR_WORD_GLOBAL:   return skd_slice_length(verifier->module->globals);
	case SKD_IR_WORD_FUNCTION: return skd_slice_length(verifier->module->functions);
	case SKD_IR_WORD_CALLEE:   return skd_slice_length(verifier->function->callees);
	case SKD_IR_WORD_NAMED:    return skd_slice_length(verifier->module->named);
	default:                   return (SKDUint64)1 << 32;
	}
}

static void skd_ir_verify_index(SKDIRVerifier* verifier, const SKDIRInst* inst, SKDUint32 region) {
	SKDContext* const ctx = verifier->ctx;
	const SKDIRModule* const module = verifier->module;
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDIRValues operands = skd_ir_operands(inst);
	const SKDUint32 idx = skd_slice_length(operands) != 0 ? *skd_slice_data(operands) : 0;
	const SKDLength n_functions = skd_slice_length(module->functions);
	for skd_slice_enumerate(i, operands) {
		const SKDIRWord word = skd_ir_word(opcode, i);
		const SKDUint32 value = skd_slice_load(operands, i);
		if (!skd_ir_word_fits(word, value) || value >= skd_ir_verify_n_ids(verifier, word)) {
			skd_ir_verify_report_(verifier, skd_ir_verify_label(inst), skd_ir_word_problem(word),
			                      SKD_IR_VALUE_NONE);
		}
	}
	if (opcode == SKD_IR_GLOBAL
	 && skd_slice_load(module->globals, idx)->storage == SKD_IR_STORAGE_BOUND)
	{
		skd_vec_push(ctx, verifier->calls, (SKDUint32)n_functions + idx);
	} else if (opcode == SKD_IR_GLOBAL) {
		verifier->reads_unset |= skd_ir_global_is_unset(skd_slice_load(module->globals, idx));
	}
	if (opcode == SKD_IR_INPUT
	 && (verifier->function->stages & ~skd_ir_context_row((SKDIRContext)idx)->stages) != 0)
	{
		skd_ir_verify_fail(verifier, inst, "reads a context parameter from stages that do not have it");
	} else if ((verifier->function->stages & ~SKD_IR_OPCODES[opcode].stages) != 0) {
		skd_ir_verify_fail(verifier, inst, "is used from stages that do not have it");
	} else if (skd_ir_flags(inst) > (skd_ir_opcode_blocks(opcode) != 0) * SKD_IR_SCOPE_THREAD) {
		skd_ir_verify_fail(verifier, inst, "has flags that don't exist");
	} else if (!skd_ir_names_function(opcode)) {
		return;
	}
	const SKDIRFunction* const callee = skd_slice_load(module->functions, idx);
	if (callee->opcode != SKD_IR_NOP) {
		skd_ir_verify_fail(verifier, inst,
			"calls a primitive and primitives are instructions that cannot be called");
	} else if ((verifier->function->stages & ~callee->stages) != 0) {
		skd_ir_verify_fail(verifier, inst,
			"calls a function from stages the function is not allowed in");
	} else if (region > callee->scope && opcode == SKD_IR_CALL) {
		skd_ir_verify_fail(verifier, inst,
			"calls a function from a region less uniform than the function allows");
	}
	skd_vec_push(ctx, verifier->calls, idx);
}

// Look up the types of the results and operands of an instruction once for the checks after.
static void skd_ir_verify_view(SKDIRVerifier* verifier, const SKDIRInst* inst) {
	SKDContext* const ctx = verifier->ctx;
	const SKDIRValue result = skd_ir_result(inst);
	const SKDUint32 results = skd_ir_result_count(verifier->module, verifier->function, inst);
	const SKDLength count = skd_slice_length(skd_ir_operands(inst));
	skd_vec_resize(ctx, verifier->results, results);
	skd_vec_resize(ctx, verifier->operands, count);
	for (SKDUint32 i = 0; i < results; i++) {
		verifier->results[i] = skd_ir_value_type(verifier->function, result + i);
	}
	for (SKDLength i = 0; i < count; i++) {
		SKDIROperandType* const operand = &verifier->operands[i];
		operand->type = skd_ir_operand_type(verifier->module, verifier->function, inst, i);
		operand->value = skd_ir_index(inst, i);
		operand->literal = skd_ir_is_literal_at(inst, i);
	}
}

// Check the type of every operand from 'first' on against the type wanted at the position.
static SKDBool skd_ir_verify_wants(const SKDIRVerifier* verifier, const SKDIRInst* inst,
                                   SKDLength first, SKDLength n_operands)
{
	if (skd_slice_length(skd_ir_operands(inst)) != n_operands) {
		return false;
	}
	for (SKDLength i = first; i < n_operands; i++) {
		const SKDType* const want = skd_ir_operand_want(verifier->module, verifier->function, inst, i);
		if (verifier->operands[i].type != want) {
			return false;
		}
	}
	return true;
}

static SKDBool skd_ir_verify_returns(const SKDIRVerifier* verifier, const SKDIRInst* inst,
                                     const SKDType* callee)
{
	const SKDIRValue first = skd_ir_result(inst);
	const SKDTypes results = skd_type_results(callee);
	for skd_slice_enumerate(i, results) {
		const SKDType* const type = skd_ir_value_type(verifier->function, first + (SKDIRValue)i);
		if (type != skd_slice_load(results, i)) {
			return false;
		}
	}
	return true;
}

static SKDBool skd_ir_verify_literal(const SKDType* type, SKDIROperand operand) {
	const SKDType* const underlying = skd_type_underlying(type);
	const SKDBool param = type->kind == SKD_TYPE_KIND_PARAM;
	if (param && skd_type_kinds(type) == 0) {
		return false;
	} else if (!param && underlying->kind != SKD_TYPE_KIND_SCALAR) {
		return false;
	}
	const SKDUint64 imm = skd_ir_literal_imm(type, operand);
	const SKDIROperand encoded = skd_ir_literal_of(type, imm);
	return encoded.word == operand.word && (!operand.wide || encoded.high == operand.high)
	    && skd_ir_is_canonical(type, imm);
}

static SKDBool skd_ir_verify_literals(const SKDIRVerifier* verifier, const SKDIRInst* inst) {
	for (SKDLength n = skd_vec_length(verifier->operands), i = 0; i < n; i++) {
		const SKDIROperandType* const operand = &verifier->operands[i];
		if (!operand->literal) {
			continue;
		} else if (!operand->type || !skd_ir_verify_literal(operand->type, skd_ir_operand(inst, i))) {
			return false;
		}
	}
	return true;
}

static SKDBool skd_ir_verify_context(const SKDIRVerifier* verifier, const SKDIRInst* inst) {
	const SKDType* const r = skd_ir_value_type(verifier->function, skd_ir_result(inst));
	switch (skd_ir_opcode(inst)) {
	case SKD_IR_GLOBAL: {
		const SKDUint32 id = skd_ir_index(inst, 0);
		const SKDIRGlobal* const global = skd_slice_load(verifier->module->globals, id);
		const SKDIRBind kind = (SKDIRBind)global->binding.kind;
		return global->storage == SKD_IR_STORAGE_BOUND && skd_ir_bind_is_handle(kind)
			? r == global->symbol.type
			: skd_type_in(r, skd_ir_global_space(global)) && skd_type_nonref(r) == global->symbol.type;
	}
	case SKD_IR_SLOT: {
		const SKDIRInst* const def = skd_ir_operand_def(verifier->function, inst, 0);
		if (!def || skd_ir_opcode(def) != SKD_IR_GLOBAL) {
			return false;
		}
		const SKDIRGlobal* const global =
			skd_slice_load(verifier->module->globals, skd_ir_index(def, 0));
		return global->binding.kind == SKD_IR_BIND_HEAP;
	}
	case SKD_IR_CALL: {
		const SKDUint32 id = skd_ir_index(inst, 0);
		const SKDType* const callee = skd_slice_load(verifier->module->functions, id)->symbol.type;
		const SKDLength n_params = skd_slice_length(skd_type_params(callee));
		return callee->kind == SKD_TYPE_KIND_SIG
		    && skd_slice_length(skd_type_generics(callee)) == 0
		    && skd_type_arguments(callee) == n_params
		    && skd_ir_verify_wants(verifier, inst, 1, 1 + skd_ir_call_operands(SKD_IR_CALL, callee))
		    && skd_ir_verify_returns(verifier, inst, callee);
	}
	case SKD_IR_RETURN: {
		const SKDTypes results = skd_type_results(verifier->function->symbol.type);
		return skd_ir_verify_wants(verifier, inst, 0, skd_slice_length(results));
	}
	default: return true;
	}
}

static SKDBool skd_ir_verify_typing(SKDIRVerifier* verifier, const SKDIRInst* inst) {
	const SKDUint32 opcode = skd_ir_opcode(inst);
	const SKDUint32 results = (SKDUint32)skd_vec_length(verifier->results);
	const SKDLength count = skd_vec_length(verifier->operands);
	const SKDType* const named = skd_ir_names_type(opcode)
		? skd_slice_load(verifier->module->named, skd_ir_index(inst, 0))
		: SKD_NULLPTR;
	const SKDIRInstTypes types = {
		verifier->operands, verifier->results, named, opcode, count, results
	};
	return skd_ir_verify_literals(verifier, inst) && skd_ir_check_typing(&types)
	    && skd_ir_verify_context(verifier, inst);
}

static SKDBool skd_ir_verify_has_generic_type(const SKDIRVerifier* verifier, const SKDIRInst* inst)
{
	const SKDType* const returns = skd_type_result(verifier->function->symbol.type);
	for (SKDLength n = skd_vec_length(verifier->results), i = 0; i < n; i++) {
		if (skd_type_is_generic(verifier->results[i])) {
			return true;
		}
	}
	for (SKDLength n = skd_vec_length(verifier->operands), i = 0; i < n; i++) {
		const SKDType* const type = verifier->operands[i].type;
		if (type && skd_type_is_generic(type)) {
			return true;
		}
	}
	return skd_ir_opcode(inst) == SKD_IR_RETURN && skd_type_is_generic(returns);
}

static SKDBool skd_ir_verify_operand_types(SKDIRVerifier* verifier, const SKDIRInst* inst) {
	const SKDIRFunction* const fn = verifier->function;
	const SKDUint32 opcode = skd_ir_opcode(inst);
	const SKDIRValues operands = skd_ir_operands(inst);
	const SKDLength n_operands = skd_slice_length(operands);
	const SKDUint32 idx = n_operands != 0 ? *skd_slice_data(operands) : 0;
	skd_ir_verify_view(verifier, inst);
	switch (opcode) {
	case SKD_IR_CALL_CONST: {
		const SKDType* const callee = skd_ir_callee_type(verifier->module, fn, inst);
		return n_operands == 1 + skd_ir_call_operands(opcode, callee)
		    && skd_ir_verify_literals(verifier, inst);
	}
	case SKD_IR_PICK_CONST: {
		const SKDUint32 count = (SKDUint32)n_operands - 1;
		const SKDType* const type = verifier->operands[1].type;
		const SKDUint32 kinds = type ? skd_type_kinds(type) : 0;
		for (SKDUint32 kind = 0; kinds >> kind != 0; kind++) {
			if ((kinds >> kind & 1u) && skd_ir_pick(idx, (SKDScalarKind)kind, count) == SKD_IR_NOP) {
				return false;
			}
		}
		return kinds != 0 && skd_ir_verify_literals(verifier, inst);
	}
	default:
		return verifier->generic && skd_ir_verify_has_generic_type(verifier, inst)
			? skd_ir_verify_literals(verifier, inst)
			: skd_ir_verify_typing(verifier, inst);
	}
}

static void skd_ir_verify_nested(SKDIRVerifier* verifier, const SKDIRInst* inst,
                                 SKDIRVerifyOwners owners, SKDIRInsts after)
{
	const SKDIRFunction* const fn = verifier->function;
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDUint32 count = skd_ir_opcode_blocks(opcode);
	const SKDIRBlock* const body = opcode == SKD_IR_LOOP ? skd_ir_block(fn, inst, 0) : SKD_NULLPTR;
	const SKDIRInsts none = { SKD_NULLPTR, 0 };
	SKDIRVerifyOwners inner = owners;
	SKDBitset edges;
	inner.owner = inst;
	inner.depth++;
	if (opcode == SKD_IR_LOOP_CONST) {
		inner.loop_const = inst;
	} else if (opcode != SKD_IR_IF_CONST) {
		inner.loop_const = SKD_NULLPTR;
	}
	inner.region = SKD_MAX(skd_ir_flags(inst), owners.region);
	if (count != 0 && inner.depth > SKD_DEPTH) {
		skd_ir_verify_fail(verifier, inst, "nests deeper than a module may");
	} else if (body && (SKDUint64)body->continues + body->breaks > SKD_IR_EDGES) {
		skd_ir_verify_fail(verifier, inst, "has more edges than a loop may");
	} else if (body) {
		const SKDIRInsts heads = { skd_slice_data(body->insts), skd_ir_count_phis(body, 0) };
		skd_ir_verify_edge(verifier, inst, heads, 0);
		const SKDLength bits = (SKDLength)body->continues + body->breaks;
		skd_bitset_init(verifier->ctx, &edges, verifier->allocator, bits);
		inner.body = body;
		inner.joins = none;
		inner.exits = after;
		inner.edges = &edges;
	} else if (opcode == SKD_IR_LOOP_CONST && skd_slice_length(after) != 0) {
		skd_ir_verify_fail(verifier, inst, "is followed by PHIs");
	} else if (skd_ir_is_if(opcode) || opcode == SKD_IR_LOOP_CONST) {
		inner.joins = after;
	}
	for (SKDUint32 i = 0; i < count; i++) {
		inner.arm = i;
		skd_bitset_mark(&verifier->reached, skd_ir_block_of(inst, i));
		skd_ir_verify_block(verifier, skd_ir_block(fn, inst, i), inner);
	}
	if (body) {
		const SKDIRInsts heads = { skd_slice_data(body->insts), skd_ir_count_phis(body, 0) };
		for (SKDLength n = (SKDLength)body->continues + body->breaks, i = 0; i < n; i++) {
			if (skd_bitset_test(&edges, i)) {
				continue;
			} else if (i < body->continues) {
				skd_ir_verify_untaken(verifier, heads, i + 1);
			} else {
				skd_ir_verify_untaken(verifier, after, i - body->continues);
			}
		}
		skd_bitset_fini(&edges);
	}
}

static void skd_ir_verify_phi(SKDIRVerifier* verifier, const SKDIRInst* phi,
                              const SKDIRInst* construct, SKDBool head, SKDUint32 yields)
{
	const SKDIRFunction* const fn = verifier->function;
	const SKDIRValues operands = skd_ir_operands(phi);
	const SKDIROpcode opcode = skd_ir_opcode(construct);
	const SKDIRBlock* const first = skd_ir_block(fn, construct, 0);
	const SKDLength expected = head
		? first->continues + 1
		: (opcode == SKD_IR_LOOP ? first->breaks : 2);
	if (skd_slice_length(operands) != expected) {
		skd_ir_verify_fail(verifier, phi, "has the wrong number of values for its edges");
	}
	for (SKDLength n = head || opcode == SKD_IR_LOOP ? 0 : 2, i = 0; i < n; i++) {
		if (!(yields >> i & 1u) && !skd_ir_is_none(skd_ir_operand(phi, i))) {
			skd_ir_verify_fail(verifier, phi, "has a value from an arm that never reaches it");
		}
	}
}

// References to constant data are compile-time operands of evaluated instructions and are not
// compile-time values.
static SKDBool skd_ir_verify_is_constant(const SKDIRVerifier* verifier, const SKDIRInst* inst,
                                         SKDLength first, SKDLength last)
{
	const SKDIRFunction* const fn = verifier->function;
	const SKDBool reads = skd_ir_evaluates(skd_ir_opcode(inst));
	for (SKDLength i = first; i < last; i++) {
		const SKDUint32 value = skd_ir_index(inst, i);
		if (skd_ir_is_literal_at(inst, i)) {
			continue;
		} else if (!skd_bitset_test(&verifier->constant, value)
		        || (!reads && skd_ir_value_type(fn, value)->kind == SKD_TYPE_KIND_REF))
		{
			return false;
		}
	}
	return true;
}

static SKDBool skd_ir_verify_calls_const_fn(const SKDIRVerifier* verifier, const SKDIRInst* inst) {
	const SKDType* const callee = skd_ir_callee_type(verifier->module, verifier->function, inst);
	return skd_type_is_const_fn(skd_type_sig(callee));
}

static SKDBool skd_ir_verify_is_compile_time(const SKDIRVerifier* verifier, const SKDIRInst* inst) {
	const SKDIRFunction* const fn = verifier->function;
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDLength count = skd_slice_length(skd_ir_operands(inst));
	if (opcode == SKD_IR_IV_CONST) {
		return true;
	} else if (opcode == SKD_IR_GLOBAL) {
		const SKDUint32 id = skd_ir_index(inst, 0);
		return skd_slice_load(verifier->module->globals, id)->storage == SKD_IR_STORAGE_CONSTANT;
	} else if (opcode == SKD_IR_CALL || opcode == SKD_IR_CALL_CONST) {
		return skd_ir_verify_calls_const_fn(verifier, inst)
		    && skd_ir_verify_is_constant(verifier, inst, 1, count);
	} else if (!skd_ir_evaluates(opcode)) {
		return false;
	}
	const SKDType* const type = skd_ir_value_type(fn, skd_ir_result(inst));
	return !skd_type_is_generic(type) && skd_ir_verify_is_constant(verifier, inst, 0, count);
}

static void skd_ir_verify_construct(SKDIRVerifier* verifier, const SKDIRInst* inst) {
	if (skd_ir_opcode(inst) != SKD_IR_CONSTRUCT) {
		return;
	}
	for skd_slice_enumerate(i, skd_ir_operands(inst)) {
		if (!skd_ir_is_literal_at(inst, i)
		 && !skd_bitset_test(&verifier->constructs, skd_ir_index(inst, i)))
		{
			return;
		}
	}
	skd_bitset_mark(&verifier->constructs, skd_ir_result(inst));
}

static void skd_ir_verify_constant(SKDIRVerifier* verifier, const SKDIRInst* inst) {
	const SKDIRValue result = skd_ir_result(inst);
	if (!verifier->generic && !verifier->has_const_ops) {
		return;
	} else if (result == SKD_IR_VALUE_NONE) {
		return;
	} else if (skd_ir_result_count(verifier->module, verifier->function, inst) != 1) {
		return;
	} else if (skd_ir_verify_is_compile_time(verifier, inst)) {
		skd_bitset_mark(&verifier->constant, result);
	}
}

static const SKDIRInst* skd_ir_verify_loop_iv(const SKDIRFunction* fn, const SKDIRInst* loop) {
	const SKDIRInsts insts = skd_ir_block(fn, loop, 0)->insts;
	const SKDIRInst* const first = skd_slice_length(insts) != 0
		? skd_slice_data(insts)->inst
		: SKD_NULLPTR;
	return first && skd_ir_opcode(first) == SKD_IR_IV_CONST ? first : SKD_NULLPTR;
}

// Calls through a function parameter pass the 'const' arguments of its function type as operands,
// and the instance pass binds them into the function it calls.
static SKDBool skd_ir_verify_passes_constants(const SKDIRVerifier* verifier, const SKDIRInst* inst)
{
	const SKDType* const callee = skd_ir_callee_type(verifier->module, verifier->function, inst);
	const SKDType* const signature = skd_type_sig(callee);
	SKDLength operand = 1;
	for skd_slice_enumerate(i, skd_type_params(signature)) {
		if (!skd_ir_is_passed(callee, i)) {
			continue;
		} else if (skd_type_is_const_param_at(signature, i)
		        && !skd_ir_verify_is_constant(verifier, inst, operand, operand + 1))
		{
			return false;
		}
		operand++;
	}
	return true;
}

static SKDBool skd_ir_verify_offsets(const SKDIRVerifier* verifier, const SKDIRInst* inst) {
	const SKDUint32 opcode = skd_ir_opcode(inst);
	const SKDUint32 bits = skd_ir_index(inst, skd_ir_image_mask(opcode));
	SKDLength positions[SKD_IR_IMAGE_OPERAND_COUNT];
	skd_ir_image_layout(opcode, bits, positions);
	for (SKDLength i = 0; i < SKD_IR_IMAGE_OPERAND_COUNT; i++) {
		const SKDLength operand = positions[i];
		if (SKD_IR_IMAGE_OPERANDS[i].constant && operand != SKD_LENGTH_MAX
		 && !skd_ir_is_literal_at(inst, operand)
		 && !skd_bitset_test(&verifier->constructs, skd_ir_index(inst, operand)))
		{
			return false;
		}
	}
	return true;
}

static void skd_ir_verify_compile_time(SKDIRVerifier* verifier, const SKDIRInst* inst,
                                       SKDIRVerifyOwners owners)
{
	const SKDIRFunction* const fn = verifier->function;
	const SKDIROpcode opcode = skd_ir_opcode(inst);
	const SKDUint32 decided = SKD_IR_OPCODES[opcode].decided;
	const SKDIRInst* const iv = owners.loop_const
		? skd_ir_verify_loop_iv(fn, owners.loop_const)
		: SKD_NULLPTR;
	for (SKDLength i = 0; decided >> i != 0; i++) {
		if ((decided >> i & 1u) != 0 && !skd_ir_verify_is_constant(verifier, inst, i, i + 1)) {
			skd_ir_verify_fail_at(verifier, inst, "expected a compile-time value but found",
			                      skd_ir_index(inst, i));
		}
	}
	if (opcode == SKD_IR_LOOP_CONST && !skd_ir_verify_loop_iv(fn, inst)) {
		skd_ir_verify_fail(verifier, inst, "has no 'iv.const' at the top of its body");
	} else if (opcode == SKD_IR_CALL_CONST && !skd_ir_verify_passes_constants(verifier, inst)) {
		skd_ir_verify_fail(verifier, inst, "has a 'const' argument that is not a compile-time value");
	} else if (opcode == SKD_IR_IV_CONST && (owners.owner != owners.loop_const || iv != inst)) {
		skd_ir_verify_fail(verifier, inst, "is not at the top of a 'loop.const'");
	} else if (opcode == SKD_IR_LATCH_CONST
	        && (!iv || skd_ir_is_literal_at(inst, 0) || skd_ir_index(inst, 0) != skd_ir_result(iv)))
	{
		skd_ir_verify_fail(verifier, inst,
			"has a first operand that is not the variable of its 'loop.const'");
	} else if (skd_ir_is_masked(opcode) && !skd_ir_verify_offsets(verifier, inst)) {
		skd_ir_verify_fail(verifier, inst, "has an offset that is not a compile-time value");
	}
}

static void skd_ir_verify_insts(SKDIRVerifier* verifier, const SKDIRBlock* block,
                                SKDIRVerifyOwners owners, SKDBool head)
{
	const SKDIRFunction* const fn = verifier->function;
	const SKDIRInst* const owner = owners.owner;
	const SKDIRInsts insts = block->insts;
	const SKDIRInst* const last = skd_ir_block_tail(block);
	const SKDBool falls = !last || skd_ir_falls_through(fn, last);
	const SKDLength allocas = block == skd_ir_body(fn) ? skd_ir_count_allocas(block) : 0;
	const SKDIRInst* before = SKD_NULLPTR;
	const SKDIRInst* prev = SKD_NULLPTR;
	SKDUint32 yields = ~0u;
	if (block->fast >> SKD_IR_FAST_COUNT) {
		skd_ir_verify_fail(verifier, owner, "has a block with unknown fast-math flags");
	} else if (falls && owner) {
		skd_ir_verify_fail(verifier, owner, "has a block that doesn't end in a jump");
	} else if (falls) {
		skd_ir_verify_report(verifier, "its body", "doesn't end in a jump");
	}
	for skd_slice_enumerate(i, insts) {
		const SKDIRInst* const inst = skd_slice_addr(insts, i)->inst;
		const SKDIROpcode opcode = skd_ir_opcode(inst);
		const SKDIRInst* const construct = head ? owner : before;
		if (prev && !skd_ir_falls_through(fn, prev)) {
			skd_ir_verify_fail(verifier, inst, "comes after the end of its block");
		} else if (opcode == SKD_IR_ALLOCA && i >= allocas) {
			skd_ir_verify_fail(verifier, inst, "isn't with the allocas at the top of the body");
		} else if (opcode == SKD_IR_PHI && !head && !before) {
			skd_ir_verify_fail(verifier, inst,
				"isn't right after an if or loop, or first in a loop body");
		} else if (opcode == SKD_IR_PHI) {
			const SKDBool arms = !head && skd_ir_opcode_blocks(skd_ir_opcode(construct)) == 2;
			if (arms && yields == ~0u) {
				yields = skd_ir_block_yields(fn, skd_ir_block(fn, construct, 0))
				       | (SKDUint32)skd_ir_block_yields(fn, skd_ir_block(fn, construct, 1)) << 1;
			}
			skd_ir_verify_phi(verifier, inst, construct, head, yields);
		} else {
			head = false;
			before = skd_ir_opcode_blocks(opcode) != 0 ? inst : SKD_NULLPTR;
			yields = ~0u;
		}
		const SKDLength joins = before == inst ? skd_ir_count_phis(block, i + 1) : 0;
		const SKDIRInsts after = { skd_slice_data(insts) + i + 1, joins };
		// Results are checked only after the nested blocks. Inside an if or loop, the results of that
		// same if or loop are not in scope yet.
		skd_ir_verify_uses(verifier, inst);
		skd_ir_verify_jump(verifier, inst, owners);
		skd_ir_verify_index(verifier, inst, owners.region);
		if (!skd_ir_verify_operand_types(verifier, inst)) {
			skd_ir_verify_fail(verifier, inst, "has operands or results its opcode does not allow");
		} else if (opcode == SKD_IR_BARRIER && owners.region > skd_ir_index(inst, 0)) {
			skd_ir_verify_fail(verifier, inst, "is in a region less uniform than its execution scope");
		}
		skd_ir_verify_compile_time(verifier, inst, owners);
		skd_ir_verify_nested(verifier, inst, owners, after);
		skd_ir_verify_defines(verifier, inst);
		skd_ir_verify_constant(verifier, inst);
		skd_ir_verify_construct(verifier, inst);
		prev = inst;
	}
}

static void skd_ir_verify_block(SKDIRVerifier* verifier, const SKDIRBlock* block,
                                SKDIRVerifyOwners owners)
{
	const SKDIRFunction* const fn = verifier->function;
	const SKDLength mark = skd_vec_length(verifier->scope);
	SKDBool head = owners.owner && skd_ir_opcode(owners.owner) == SKD_IR_LOOP;
	for (; block; block = skd_ir_next(fn, block), head = false) {
		const SKDIRInst* const tail = skd_ir_block_tail(block);
		skd_ir_verify_insts(verifier, block, owners, head);
		if (skd_ir_opcode(tail) == SKD_IR_BR) {
			skd_bitset_mark(&verifier->reached, *skd_slice_data(skd_ir_operands(tail)));
		}
	}
	// Everything defined in this block goes out of scope as it closes. Nested blocks may still use
	// those values, unlike siblings or anything after the owner.
	for (SKDLength n = skd_vec_length(verifier->scope), i = mark; i < n; i++) {
		skd_bitset_clear(&verifier->defined, verifier->scope[i]);
	}
	skd_vec_resize(verifier->ctx, verifier->scope, mark);
}

static void skd_ir_verify_entry(SKDIRVerifier* verifier, SKDIRValue arg, const SKDType* want) {
	skd_ir_verify_define(verifier, SKD_NULLPTR, arg);
	if (skd_ir_value_type(verifier->function, arg) != want) {
		skd_ir_verify_report(verifier, "its body",
			"has arguments of other types than its type's parameters");
	}
}

static void skd_ir_verify_args(SKDIRVerifier* verifier) {
	const SKDIRFunction* const fn = verifier->function;
	const SKDType* const type = fn->symbol.type;
	const SKDTypes params = skd_type_params(type);
	const SKDArgs generics = skd_type_generics(type);
	const SKDLength constants = skd_type_sig_constants(type, ~(SKDLength)0);
	SKDLength at = constants;
	if (skd_slice_length(fn->args) != constants + skd_type_arguments(type)) {
		skd_ir_verify_report(verifier, "its body", "has a different number of arguments than its type");
	}
	for (SKDLength n = skd_slice_length(generics), i = 0, j = 0; i < n; i++) {
		if (!skd_arg_is_constant(skd_slice_load(generics, i))) {
			continue;
		}
		const SKDIRValue arg = skd_slice_load(fn->args, j++);
		skd_ir_verify_entry(verifier, arg, skd_type_param_type(skd_slice_addr(generics, i)->type));
		skd_bitset_mark(&verifier->constant, arg);
	}
	for skd_slice_enumerate(i, params) {
		if (skd_type_is_static(type, i)) {
			continue;
		}
		skd_ir_verify_entry(verifier, skd_slice_load(fn->args, at++), skd_slice_load(params, i));
	}
}

static SKDBool skd_ir_verify_binding(SKDIRBinding binding, const SKDType* type, SKDIRStage stage,
                                     SKDBool output)
{
	const SKDIRBind kind = (SKDIRBind)binding.kind;
	const SKDIRBuiltin builtin = (SKDIRBuiltin)binding.number;
	if (kind >= SKD_IR_BIND_COUNT || binding.interpolate >= SKD_IR_INTERPOLATE_COUNT
	 || binding.sampling >= SKD_IR_SAMPLING_COUNT
	 || (binding.flags & ~(SKD_IR_BIND_INDEX | SKD_IR_BIND_INVARIANT)) != 0
	 || skd_ir_bind_index(binding) > (output && kind == SKD_IR_BIND_COLOR && binding.number == 0)
	 || (skd_ir_bind_invariant(binding) && (!output || stage != SKD_IR_STAGE_VERTEX)))
	{
		return false;
	} else if (binding.sampling != SKD_IR_SAMPLING_CENTER
	        && !skd_ir_is_sampled((SKDIRInterpolate)binding.interpolate))
	{
		return false;
	} else if (kind == SKD_IR_BIND_BUILTIN && binding.number >= SKD_IR_BUILTIN_COUNT) {
		return false;
	} else if (kind == SKD_IR_BIND_BUILTIN && !skd_ir_builtin_fits(builtin, type)) {
		return false;
	} else if (!skd_ir_bind_allowed(kind, builtin, stage, output)) {
		return false;
	} else if (output) {
		return true;
	}
	return skd_ir_bind_row(kind)->set == SKD_IR_SET_NONE && type->kind != SKD_TYPE_KIND_REF
	    && !skd_type_is_handle(type);
}

static SKDBool skd_ir_verify_bindings(SKDIRVerifier* verifier, const SKDIRFunction* fn,
                                      SKDIRBindings bindings, const SKDType* owner, SKDBool output)
{
	SKDBool apart = true;
	SKDUint32 other = 0;
	SKDLength distances = 0;
	skd_table_clear(&verifier->slots);
	for skd_slice_enumerate(i, bindings) {
		const SKDIRBinding binding = skd_slice_load(bindings, i);
		const SKDIRBind kind = (SKDIRBind)binding.kind;
		const SKDIRBuiltin builtin = (SKDIRBuiltin)binding.number;
		const SKDType* const type = output
			? skd_type_member(owner, i)
			: skd_slice_load(skd_type_params(owner), i);
		const SKDBool fits = skd_ir_verify_binding(binding, type, (SKDIRStage)fn->stage, output);
		if (fits && kind == SKD_IR_BIND_BUILTIN && skd_ir_builtin_row(builtin)->length != 0) {
			distances += skd_type_length(type);
		}
		if (!fits || distances > SKD_IR_DISTANCE_LIMIT) {
			skd_ir_verify_fail(verifier, SKD_NULLPTR, "don't fit the function's stage and type");
		}
		const SKDUint32 slot = binding.number + skd_ir_bind_index(binding);
		if (!skd_ir_bind_occupy(verifier->ctx, &verifier->slots, kind, slot, type, i, &other)) {
			apart = false;
		}
	}
	return apart;
}

static SKDBool skd_ir_verify_count(SKDArg arg, SKDUint64 least, SKDUint64 most) {
	const SKDUint64 count = skd_arg_count(arg);
	if (!skd_arg_has_value(arg)) {
		return skd_type_is_count_param(arg.type);
	}
	return arg.type == &SKD_TYPE_U32 && skd_slice_length(arg.value) == 1 && count >= least
	    && count <= most;
}

static SKDBool skd_ir_verify_leaves(const SKDType* type, const SKDUint64* values, SKDLength* at) {
	const SKDType* const scalar = skd_type_underlying(type);
	if (scalar->kind == SKD_TYPE_KIND_SCALAR) {
		const SKDUint64 value = values[*at];
		(*at)++;
		return skd_ir_is_canonical(scalar, value);
	}
	for (SKDLength n = skd_type_length(type), i = 0; i < n; i++) {
		if (!skd_ir_verify_leaves(skd_type_member(type, i), values, at)) {
			return false;
		}
	}
	return true;
}

static SKDBool skd_ir_verify_inputs(const SKDType* type) {
	SKDUint32 context = 0;
	for skd_slice_enumerate(i, skd_type_fields(type)) {
		if (skd_type_input(type, i, &context)
		 && !skd_ir_context_fits((SKDIRContext)context, skd_type_struct_fields(type)[i].type))
		{
			return false;
		}
	}
	return true;
}

static SKDBool skd_ir_verify_feature(const SKDType* type) {
	for skd_slice_each(const SKDTypeField, field, skd_type_fields(type)) {
		const SKDBool flag = field->type->kind == SKD_TYPE_KIND_SCALAR
		                  && skd_type_is_bool(field->type);
		if (!flag && !skd_type_is_key(field->type)) {
			return false;
		}
	}
	return true;
}

static SKDBool skd_ir_verify_param_type(const SKDType* param) {
	const SKDTypeParam* const p = skd_type_as_param(param);
	if (!p->type) {
		return true;
	} else if (p->bound != SKD_BOUND_ANY) {
		return false;
	}
	const SKDType* const held = p->type;
	if (held->kind == SKD_TYPE_KIND_SIG) {
		return true;
	}
	return !skd_type_is_generic(held) && skd_const_bounded(held) && skd_type_leaves(held) != 0
	    && held->kind != SKD_TYPE_KIND_FN && held->kind != SKD_TYPE_KIND_REF
	    && held->kind != SKD_TYPE_KIND_TUPLE;
}

static SKDBool skd_ir_verify_range(SKDScalarType scalar, SKDRange range) {
	if (scalar.kind != SKD_SCALAR_KIND_FLOAT) {
		return skd_type_domain_compare(scalar, range.high, range.low) >= 0;
	}
	return range.low == range.high && !skd_f32_is_nan((SKDUint32)range.low)
	    && (skd_f32_from_bits((SKDUint32)range.low) != 0.0f || range.low == 0);
}

// Check that ranges of a scalar have canonical bounds and are sorted with gaps between them.
static SKDBool skd_ir_verify_ranges(const SKDType* scalar, SKDRanges ranges) {
	const SKDScalarType kind = skd_type_scalar_of(scalar);
	const SKDBool real = kind.kind == SKD_SCALAR_KIND_FLOAT;
	for skd_slice_enumerate(i, ranges) {
		const SKDRange range = skd_slice_load(ranges, i);
		const SKDRange last = skd_slice_load(ranges, i ? i - 1 : 0);
		const SKDBool after = i == 0
		                   || (skd_type_domain_compare(kind, last.high, range.low) < 0
		                    && (real || last.high + 1 != range.low));
		if (!skd_ir_is_canonical(scalar, range.low) || !skd_ir_is_canonical(scalar, range.high)
		 || !after || !skd_ir_verify_range(kind, range))
		{
			return false;
		}
	}
	return true;
}

static SKDBool skd_ir_verify_domain_ranges(const SKDType* scalar, const SKDTypeDomain* d) {
	const SKDScalarType kind = skd_type_scalar_of(scalar);
	const SKDBool real = kind.kind == SKD_SCALAR_KIND_FLOAT;
	const SKDTypeRange* const ranges = skd_type_domain_ranges(d);
	for (SKDLength i = 0; i < d->n_ranges; i++) {
		const SKDRange range = { ranges[i].low, ranges[i].high };
		const SKDRange last = { ranges[i ? i - 1 : 0].low, ranges[i ? i - 1 : 0].high };
		const SKDBool after = i == 0
		                   || (skd_type_domain_compare(kind, last.high, range.low) < 0
		                    && (real || last.high + 1 != range.low));
		if (!skd_ir_is_canonical(scalar, range.low) || !skd_ir_is_canonical(scalar, range.high)
		 || !after || !skd_ir_verify_range(kind, range))
		{
			return false;
		}
	}
	return true;
}

static SKDBool skd_ir_verify_values(const SKDType* param) {
	const SKDRanges values = skd_type_param_values(param);
	const SKDLength count = skd_slice_length(values);
	return count <= SKD_TYPE_SPANS && (count == 0 || skd_type_is_count_param(param))
	    && skd_ir_verify_ranges(&SKD_TYPE_U32, values);
}

static SKDBool skd_ir_verify_enum_names(const SKDType* enumeration) {
	const SKDTypeEnum* const e = skd_type_as_enum(enumeration);
	for skd_slice_each(const SKDEnumerator, elem, skd_type_enums(e)) {
		if (!skd_ir_verify_is_identifier(elem->name)) {
			return false;
		}
	}
	return skd_ir_verify_is_name(e->name);
}

static SKDBool skd_ir_verify_field_names(const SKDType* structure) {
	for skd_slice_each(const SKDTypeField, field, skd_type_fields(structure)) {
		if (!skd_ir_verify_is_identifier(field->name)) {
			return false;
		}
	}
	return skd_ir_verify_is_name(skd_type_nominal_name(structure));
}

static SKDBool skd_ir_verify_first(const SKDTypeKindRow* row, const SKDType* first) {
	const SKDUint32 kinds = skd_type_kinds(first);
	return (row->first >> first->kind & 1u) != 0
	    && (row->lanes == 0 || (kinds != 0 && (kinds & ~row->lanes) == 0));
}

static SKDBool skd_ir_verify_kind(const SKDType* type) {
	const SKDTypeKindRow* const row = &SKD_TYPE_KINDS[type->kind];
	const SKDLength n = skd_type_part_count(type);
	const SKDType* const first = n != 0 ? skd_type_part(type, 0) : SKD_NULLPTR;
	const SKDLength m = skd_type_arg_count(type);
	if (first && !skd_ir_verify_first(row, first)) {
		return false;
	} else if (row->high != 0 && !skd_ir_verify_count(skd_type_arg(type, 0), row->low, row->high)) {
		return false;
	}
	switch (type->kind) {
	case SKD_TYPE_KIND_PARAM:
		return skd_ir_verify_param_type(type) && skd_ir_verify_values(type)
		    && skd_ir_verify_is_identifier(skd_type_as_param(type)->name);
	case SKD_TYPE_KIND_FN:
		return skd_slice_length(skd_type_generics(first)) == 0
		    && skd_ir_verify_is_name(skd_type_as_fn(type)->name);
	case SKD_TYPE_KIND_TABLE:
		return (first->kind != SKD_TYPE_KIND_DOMAIN || skd_type_domain_count(first) <= 0xffffffffu)
		    && skd_type_key_count(first) != 0;
	case SKD_TYPE_KIND_ENUM:
		return skd_ir_verify_enum_names(type);
	case SKD_TYPE_KIND_DOMAIN: {
		const SKDTypeDomain* const d = skd_type_as_domain(type);
		return d->n_ranges != 0 && skd_ir_verify_domain_ranges(first, d)
		    && skd_ir_verify_is_name(d->name);
	}
	case SKD_TYPE_KIND_STRUCT:
		return (!skd_type_is_generic(type) || m != 0) && skd_ir_verify_inputs(type)
		    && skd_ir_verify_field_names(type)
		    && (!skd_type_is_feature(type) || skd_ir_verify_feature(type));
	case SKD_TYPE_KIND_REF:
		return !skd_type_in(type, SKD_SPACE_IMAGE)
		    || skd_ir_verify_first(&SKD_TYPE_KINDS[SKD_TYPE_KIND_IMAGE], first);
	case SKD_TYPE_KIND_SIG: {
		const SKDTypeSig* const s = skd_type_as_sig(type);
		const SKDLength arity = s->n_params;
		const SKDLength implicits = s->implicits;
		return implicits <= SKD_IR_IMPLICIT && implicits <= arity
		    && arity - implicits <= SKD_IR_PARAMS && s->contexts <= arity - implicits
		    && (arity >= 64 || s->consts >> arity == 0);
	}
	case SKD_TYPE_KIND_TUPLE: return n <= SKD_IR_LIMIT;
	case SKD_TYPE_KIND_IMAGE: {
		const SKDTypeImage* const image = skd_type_as_image(type);
		const SKDArg a0 = skd_type_image_arg(type, 0);
		const SKDArg a1 = skd_type_image_arg(type, 1);
		const SKDImageDimension dimension = skd_type_dimension_row(image->dimensions);
		const SKDUint64 samples = skd_arg_count(a1);
		const SKDBool power = (samples & (samples - 1)) == 0;
		const SKDBool layering = skd_type_is_layered(image)
			? SKD_IMAGE_DIMENSIONS[dimension].layered && skd_ir_verify_count(a0, 0, 0x7fffffff)
			: skd_arg_has_value(a0) && skd_ir_verify_count(a0, 0, 0);
		const SKDBool sampling = skd_type_is_multisampled(image)
			? SKD_IMAGE_DIMENSIONS[dimension].multisampled && !skd_type_is_sampled(type)
			  && skd_ir_verify_count(a1, 0, SKD_IR_SAMPLE_LIMIT) && power
			: skd_arg_has_value(a1) && skd_ir_verify_count(a1, 0, 0);
		const SKDBool texel = first->kind != SKD_TYPE_KIND_SCALAR
		                   || skd_type_scalar_of(first).bits == 32;
		return texel && layering && sampling;
	}
	default: return true;
	}
}

static SKDBool skd_ir_verify_type(SKDIRVerifier* verifier, const SKDType* type, SKDBool top);

static SKDBool skd_ir_verify_unique(SKDIRVerifier* verifier, const SKDType* type) {
	SKDUint32 found = 0;
	if (!skd_type_is_nominal(type)) {
		return true;
	}
	const SKDString name = skd_type_nominal_name(type);
	if (skd_set_find(skd_string, &verifier->nominals, name, &found)) {
		return false;
	}
	skd_set_insert(verifier->ctx, skd_string, &verifier->nominals, name);
	return true;
}

// Args are counts for kinds with a fixed number of args and are checked in skd_ir_verify_kind.
// Otherwise args are values.
static SKDBool skd_ir_verify_arg(SKDIRVerifier* verifier, const SKDType* type, SKDLength index) {
	const SKDArg arg = skd_type_arg(type, index);
	SKDLength at = 0;
	if (!skd_ir_verify_type(verifier, arg.type, false)) {
		return false;
	} else if (SKD_TYPE_KINDS[type->kind].args != SKD_TYPE_ANY_COUNT) {
		return true;
	} else if (!skd_arg_has_value(arg)) {
		return arg.type->kind != SKD_TYPE_KIND_SIG && arg.type->kind != SKD_TYPE_KIND_TUPLE;
	}
	return !skd_type_is_generic(arg.type) && skd_const_bounded(arg.type)
	    && skd_slice_length(arg.value) == skd_type_leaves(arg.type)
	    && skd_ir_verify_leaves(arg.type, skd_slice_data(arg.value), &at);
}

// Every part of a type is visited. Types loaded from an image are not to be trusted. Any of them
// can be null, garbage, or even contain itself. Shared types are checked the first time they are
// seen.
static SKDBool skd_ir_verify_has_valid_layout(const SKDType* type) {
	const SKDLayoutRule rule = skd_type_layout(type);
	if (rule == SKD_LAYOUT_NONE) {
		return true;
	} else if (skd_type_is_bound(type)) {
		return false;
	}
	for (SKDLength n = skd_type_part_count(type), i = 0; i < n; i++) {
		const SKDType* const part = skd_type_part(type, i);
		const SKDType* const leaf = skd_type_unarray(part);
		if (leaf->kind == SKD_TYPE_KIND_STRUCT && skd_type_layout(leaf) != rule) {
			return false;
		} else if (!skd_layout_fits(part, rule)) {
			return false;
		}
	}
	return true;
}

static SKDBool skd_ir_verify_type(SKDIRVerifier* verifier, const SKDType* type, SKDBool top) {
	const SKDLength idx = skd_vec_length(verifier->types.values);
	SKDUint32 found = 0;
	if (!type || type->size > SKD_TYPE_SIZE_LIMIT
	 || (top && (skd_type_is_const_param(type) || skd_type_is_space(type))))
	{
		return false;
	} else if (skd_map_find(skd_pointer, &verifier->types, type, &found)) {
		return verifier->types.values[found];
	}
	skd_map_insert(verifier->ctx, skd_pointer, &verifier->types, type, false);
	if (!skd_ir_verify_unique(verifier, type) || !skd_ir_verify_has_valid_layout(type)) {
		return false;
	}
	for (SKDLength n = skd_type_part_count(type), i = 0; i < n; i++) {
		const SKDType* const part = skd_type_part(type, i);
		const SKDBool param = (type->kind == SKD_TYPE_KIND_SIG && i != 0)
		                   || (skd_type_is_fn(type) && i == 0);
		const SKDBool referred = type->kind == SKD_TYPE_KIND_REF && i == 1;
		if (!skd_ir_verify_type(verifier, part, false)
		 || (part->kind == SKD_TYPE_KIND_SIG && !param)
		 || (part->kind == SKD_TYPE_KIND_TUPLE && (type->kind != SKD_TYPE_KIND_SIG || i != 0))
		 || skd_type_is_const_param(part) || skd_type_is_space(part) != referred)
		{
			return false;
		}
	}
	for (SKDLength n = skd_type_arg_count(type), i = 0; i < n; i++) {
		if (!skd_ir_verify_arg(verifier, type, i)) {
			return false;
		}
	}
	const SKDBool valid = skd_ir_verify_kind(type);
	verifier->types.values[idx] = valid;
	return valid;
}

static SKDBool skd_ir_verify_in_scope(SKDIRVerifier* verifier, const SKDType* type,
                                      SKDArgs generics)
{
	SKDUint32 found = 0;
	if (!skd_type_is_generic(type) || skd_set_find(skd_pointer, &verifier->scoped, type, &found)) {
		return true;
	}
	skd_set_insert(verifier->ctx, skd_pointer, &verifier->scoped, type);
	if (type->kind == SKD_TYPE_KIND_PARAM) {
		const SKDUint32 index = skd_type_as_param(type)->index;
		return index < skd_slice_length(generics)
		    && skd_slice_addr(generics, index)->type == type;
	}
	for (SKDLength n = skd_type_part_count(type), i = 0; i < n; i++) {
		if (!skd_ir_verify_in_scope(verifier, skd_type_part(type, i), generics)) {
			return false;
		}
	}
	for (SKDLength n = skd_type_arg_count(type), i = 0; i < n; i++) {
		if (!skd_ir_verify_in_scope(verifier, skd_type_arg(type, i).type, generics)) {
			return false;
		}
	}
	return true;
}

static SKDBool skd_ir_verify_generics(SKDIRVerifier* verifier, const SKDType* type) {
	const SKDArgs generics = skd_type_generics(type);
	skd_set_clear(&verifier->scoped);
	for skd_slice_enumerate(i, generics) {
		const SKDArg param = skd_slice_load(generics, i);
		if (skd_arg_has_value(param) || param.type->kind != SKD_TYPE_KIND_PARAM
		 || skd_type_as_param(param.type)->index != i)
		{
			return false;
		}
	}
	return skd_ir_verify_in_scope(verifier, type, generics);
}

static SKDBool skd_ir_verify_function_generics(SKDIRVerifier* verifier, const SKDIRFunction* fn) {
	const SKDArgs generics = skd_type_generics(fn->symbol.type);
	if (!verifier->generic && !skd_type_is_generic(fn->symbol.type)) {
		return true;
	} else if (!verifier->generic && fn->opcode == SKD_IR_NOP) {
		return false;
	} else if (!skd_ir_verify_generics(verifier, fn->symbol.type)) {
		return false;
	}
	for (SKDLength n = skd_slice_length(fn->values), i = 1; i < n; i++) {
		if (!skd_ir_verify_in_scope(verifier, skd_slice_addr(fn->values, i)->type, generics)) {
			return false;
		}
	}
	for skd_slice_each(const SKDIRCallee, elem, fn->callees) {
		if (!skd_ir_verify_in_scope(verifier, elem->type, generics)) {
			return false;
		}
	}
	return true;
}

static SKDBool skd_ir_verify_param_arg(const SKDType* param, SKDArg bound) {
	const SKDRanges values = skd_type_param_values(param);
	const SKDUint64 count = skd_arg_count(bound);
	if (!skd_type_is_const_param(param)) {
		return !skd_arg_has_value(bound);
	} else if (!skd_arg_has_value(bound)) {
		return skd_type_param_type(bound.type) == skd_type_param_type(param);
	} else if (!skd_type_is_count_param(param)) {
		return bound.type == skd_type_param_type(param);
	} else if (!skd_ir_verify_count(bound, 0, 0xffffffffu)) {
		return false;
	} else if (skd_slice_length(values) == 0) {
		return true;
	}
	for skd_slice_each(const SKDRange, range, values) {
		if (count >= range->low && count <= range->high) {
			return true;
		}
	}
	return false;
}

static SKDBool skd_ir_verify_binds(SKDIRVerifier* verifier, const SKDType* pattern,
                                   const SKDType* type)
{
	const SKDArgs generics = skd_type_generics(pattern);
	skd_vec_resize(verifier->ctx, verifier->bindings, skd_slice_length(generics));
	for skd_slice_enumerate(i, generics) {
		verifier->bindings[i] = skd_arg_of(SKD_NULLPTR);
	}
	if (!skd_type_deduce(verifier->ctx, pattern, type, verifier->bindings)) {
		return false;
	}
	for skd_slice_enumerate(i, generics) {
		const SKDType* const param = skd_slice_addr(generics, i)->type;
		const SKDArg bound = verifier->bindings[i];
		if (!bound.type || !skd_arg_allows(param, bound) || !skd_ir_verify_param_arg(param, bound)) {
			return false;
		} else if (!skd_type_is_fn(param)) {
			continue;
		}
		const SKDType* const have = skd_type_sig(bound.type);
		if (!skd_type_deduce(verifier->ctx, skd_type_sig(param), have, verifier->bindings)) {
			return false;
		}
	}
	return true;
}

static SKDBool skd_ir_verify_is_instance_signature(const SKDType* type, const SKDType* instance) {
	const SKDTypes params = skd_type_params(type);
	const SKDTypes wanted = skd_type_params(instance);
	SKDLength at = 0;
	if (skd_slice_length(params) != skd_type_arguments(instance)
	 || skd_type_result(type) != skd_type_result(instance))
	{
		return false;
	}
	for skd_slice_enumerate(i, wanted) {
		if (skd_type_is_static(instance, i)) {
			continue;
		} else if (skd_slice_load(params, at) != skd_slice_load(wanted, i)) {
			return false;
		}
		at++;
	}
	return true;
}

static SKDBool skd_ir_verify_imported(const SKDIRVerifier* verifier, SKDString name) {
	const SKDLength split = skd_string_index(name, ':');
	const SKDString module = skd_string_slice(name, 0, split);
	SKDUint32 found = 0;
	return split < skd_string_length(name) && skd_ir_verify_is_name(name)
	    && skd_set_find(skd_string, &verifier->imports, module, &found);
}

static SKDBool skd_ir_verify_file(const SKDIRVerifier* verifier, SKDUint32 file) {
	return file == SKD_IR_FILE_NONE || file < skd_slice_length(verifier->module->files);
}

static SKDBool skd_ir_verify_writes_depth(const SKDIRFunction* fn) {
	for skd_slice_each(const SKDIRBinding, binding, fn->outputs) {
		if (binding->kind == SKD_IR_BIND_BUILTIN && binding->number == SKD_IR_BUILTIN_DEPTH) {
			return true;
		}
	}
	return false;
}

static void skd_ir_verify_header(SKDIRVerifier* verifier) {
	const SKDIRModule* const module = verifier->module;
	verifier->owner = module->name;
	if (skd_string_length(module->name) != 0 && !skd_ir_verify_is_identifier(module->name)) {
		skd_ir_verify_report(verifier, "its module name", "isn't an identifier");
	}
	for skd_slice_each(const SKDString, elem, module->imports) {
		verifier->owner = *elem;
		if (!skd_ir_verify_is_identifier(*elem)) {
			skd_ir_verify_report(verifier, "an import", "isn't an identifier");
		}
		skd_set_insert(verifier->ctx, skd_string, &verifier->imports, *elem);
	}
	for skd_slice_each(const SKDType* const, elem, module->named) {
		if (!skd_ir_verify_type(verifier, *elem, true)) {
			skd_ir_verify_report(verifier, "its type table", "has a type that is damaged");
		}
	}
	for skd_slice_each(const SKDIRAlias, alias, module->aliases) {
		const SKDIRSymbol* const symbol = &alias->symbol;
		const SKDType* const type = symbol->type;
		verifier->owner = symbol->name;
		if (!skd_ir_verify_is_unqualified(symbol->name)) {
			skd_ir_verify_report(verifier, "an exported type", "has no unqualified name");
		} else if (!skd_ir_verify_type(verifier, type, true)
		        || (skd_type_is_generic(type) && (type->kind != SKD_TYPE_KIND_STRUCT
		         || !skd_ir_verify_generics(verifier, type))))
		{
			skd_ir_verify_report(verifier, "an exported type", "is damaged");
		} else if (!skd_ir_verify_file(verifier, symbol->file)) {
			skd_ir_verify_report(verifier, "an exported type's file", "is none in the file table");
		}
	}
}

static SKDBool skd_ir_verify_instance(SKDIRVerifier* verifier, const SKDIRFunction* fn) {
	const SKDIRFunctions templates = verifier->module->templates;
	const SKDType* const instance = fn->instance;
	if ((fn->template_id == SKD_IR_TEMPLATE_NONE) != !instance) {
		return false;
	} else if (!instance) {
		return true;
	} else if (fn->template_id >= skd_slice_length(templates)) {
		return false;
	} else if (!skd_ir_verify_type(verifier, instance, true) || skd_type_is_generic(instance)) {
		return false;
	}
	const SKDType* const pattern = skd_slice_load(templates, fn->template_id)->symbol.type;
	return skd_ir_verify_binds(verifier, pattern, instance)
	    && skd_ir_verify_is_instance_signature(fn->symbol.type, instance);
}

static void skd_ir_verify_signature(SKDIRVerifier* verifier, const SKDIRFunction* fn) {
	const SKDIRValueInfos values = fn->values;
	const SKDBool primitive = fn->opcode != SKD_IR_NOP || fn->intrinsic != SKD_IR_INTRINSIC_NONE;
	const SKDType* const signature = fn->symbol.type;
	verifier->owner = fn->symbol.name;
	if (!skd_ir_verify_is_name(fn->symbol.name)) {
		skd_ir_verify_report(verifier, "its name", "isn't an identifier");
	} else if (fn->symbol.linkage > SKD_IR_LINKAGE_IMPORT) {
		skd_ir_verify_report(verifier, "its linkage", "is none that exists");
	} else if (!skd_ir_is_declarable(fn->opcode)) {
		skd_ir_verify_report(verifier, "its opcode", "is none a function can be lowered to");
	} else if (fn->scope > SKD_IR_SCOPE_THREAD) {
		skd_ir_verify_report(verifier, "its scope", "is none that exists");
	} else if (!skd_ir_verify_file(verifier, fn->symbol.file)) {
		skd_ir_verify_report(verifier, "its file", "is none in the file table");
	} else if (fn->stage >= SKD_IR_STAGE_COUNT) {
		skd_ir_verify_report(verifier, "its stage", "is none that exists");
	} else if ((fn->stages & ~SKD_IR_STAGE_ALL) != 0
	        || (fn->stage != SKD_IR_STAGE_NONE && (fn->stages >> fn->stage & 1u) == 0))
	{
		skd_ir_verify_report(verifier, "its stages",
			"name one that doesn't exist, or leave out its own");
	} else if (fn->modes >= SKD_IR_MODE_DEPTH_LESS * 2 || skd_ir_depth(fn) >= SKD_IR_DEPTH_COUNT) {
		skd_ir_verify_report(verifier, "its modes", "include one that doesn't exist");
	} else if (fn->modes != 0 && fn->stage != SKD_IR_STAGE_FRAGMENT) {
		skd_ir_verify_report(verifier, "its modes", "are only allowed on a fragment entry point");
	} else if (skd_ir_depth(fn) != SKD_IR_DEPTH_ANY && !skd_ir_verify_writes_depth(fn)) {
		skd_ir_verify_report(verifier, "its modes", "limit a depth it doesn't write");
	} else if (fn->inlining >= SKD_IR_INLINE_COUNT) {
		skd_ir_verify_report(verifier, "its inlining", "is none that exists");
	} else if (fn->method > 1) {
		skd_ir_verify_report(verifier, "its method flag", "is neither set nor clear");
	} else if (fn->intrinsic >= SKD_IR_INTRINSIC_COUNT
	        || (fn->intrinsic != SKD_IR_INTRINSIC_NONE && !verifier->generic))
	{
		skd_ir_verify_report(verifier, "its intrinsic", "is none that exists, or not a template's");
	} else if (verifier->generic
	        && (fn->stage != SKD_IR_STAGE_NONE || fn->opcode != SKD_IR_NOP || fn->instance))
	{
		skd_ir_verify_report(verifier, "it",
			"is a template and an entry point, primitive, or instance");
	} else if (fn->instance && primitive) {
		skd_ir_verify_report(verifier, "it", "is an instance and a primitive");
	} else if (!fn->instance
	        && !skd_ir_body(fn) != (primitive || fn->symbol.linkage == SKD_IR_LINKAGE_IMPORT))
	{
		skd_ir_verify_report(verifier, "its body",
			"is there for a primitive or an import, or missing for anything else");
	} else if ((fn->symbol.linkage == SKD_IR_LINKAGE_IMPORT || (fn->instance && !skd_ir_body(fn)))
	        && !skd_ir_verify_imported(verifier, fn->symbol.name))
	{
		skd_ir_verify_report(verifier, "its name", "isn't qualified by a module it imports");
	} else if (!skd_ir_verify_type(verifier, signature, true)
	        || signature->kind != SKD_TYPE_KIND_SIG)
	{
		skd_ir_verify_report(verifier, "its type", "is damaged or not a function's");
	} else if (fn->intrinsic != SKD_IR_INTRINSIC_NONE
	        && (skd_slice_length(skd_type_generics(signature)) != 1
	         || skd_slice_length(skd_type_params(signature)) != 0
	         || skd_type_result(signature) != &SKD_TYPE_U32))
	{
		skd_ir_verify_report(verifier, "its type", "isn't an intrinsic's, 'fn[T]() -> u32'");
	} else if (fn->opcode != SKD_IR_NOP && !skd_ir_fits_opcode(signature, fn->opcode)) {
		skd_ir_verify_report(verifier, "its type", "doesn't fit its opcode");
	} else if (fn->method
	        && (fn->stage != SKD_IR_STAGE_NONE || skd_slice_length(skd_type_params(signature)) == 0))
	{
		skd_ir_verify_report(verifier, "it", "is a method and an entry point, or has no receiver");
	} else if (!skd_ir_verify_instance(verifier, fn)) {
		skd_ir_verify_report(verifier, "its instance", "doesn't fit its template");
	} else if (!verifier->generic && skd_slice_length(fn->callees) != 0) {
		skd_ir_verify_report(verifier, "its calls of templates", "are only allowed in a template");
	}
	for (SKDLength n = skd_slice_length(values), i = 1; i < n; i++) {
		const SKDType* const type = skd_slice_addr(values, i)->type;
		const SKDBool passed = type && skd_type_is_const_param(type);
		const SKDBool open = type && !verifier->generic && skd_type_is_generic(type);
		if (!skd_ir_verify_type(verifier, type, !passed) || open) {
			skd_ir_verify_report_at(verifier, "values", "include one whose type is damaged,", i);
		}
	}
	for skd_slice_each(const SKDIRCallee, elem, fn->callees) {
		if (!skd_ir_verify_type(verifier, elem->type, true)) {
			skd_ir_verify_report(verifier, "its calls of templates", "include one whose type is damaged");
		}
	}
	if (!skd_ir_verify_function_generics(verifier, fn)) {
		skd_ir_verify_report(verifier, "its type",
			"has generic parameters that are not its own, or is generic and not a primitive");
	}
}

static SKDBool skd_ir_verify_binding_counts(const SKDIRFunction* fn) {
	const SKDType* const result = skd_type_result(fn->symbol.type);
	const SKDLength n_inputs = skd_slice_length(fn->inputs);
	const SKDLength n_outputs = skd_slice_length(fn->outputs);
	if (fn->stage == SKD_IR_STAGE_NONE) {
		return n_inputs == 0 && n_outputs == 0;
	} else if (n_inputs != skd_slice_length(skd_type_params(fn->symbol.type))) {
		return false;
	} else if (skd_type_length(result) != n_outputs) {
		return false;
	}
	return result->kind == SKD_TYPE_KIND_STRUCT || skd_type_is_void(result);
}

static void skd_ir_verify_body(SKDIRVerifier* verifier, const SKDIRFunction* fn) {
	SKDContext* const ctx = verifier->ctx;
	const SKDLength count = skd_slice_length(fn->values);
	const SKDType* const result = skd_type_result(fn->symbol.type);
	SKDIRVerifyOwners owners;
	skd_memory_fill(&owners, 0, sizeof owners);
	owners.region = fn->stage != SKD_IR_STAGE_NONE ? (SKDUint32)SKD_IR_SCOPE_WORKGROUP : fn->scope;
	verifier->function = fn;
	verifier->owner = fn->symbol.name;
	if (!skd_ir_verify_binding_counts(fn)) {
		skd_ir_verify_fail(verifier, SKD_NULLPTR, "don't fit the function's stage and type");
	}
	const SKDBool in = skd_ir_verify_bindings(verifier, fn, fn->inputs, fn->symbol.type, false);
	const SKDBool out = skd_ir_verify_bindings(verifier, fn, fn->outputs, result, true);
	if (!in) {
		skd_ir_verify_report(verifier, "its inputs", "bind two values to one slot");
	} else if (!out) {
		skd_ir_verify_report(verifier, "its outputs", "bind two values to one slot");
	} else if (!skd_ir_body(fn)) {
		return;
	} else if (count == 0) {
		skd_ir_verify_report(verifier, "values", "lack value 0 for none");
	}
	SKDArena* const scratch = skd_acquire_scratch(ctx);
	verifier->allocator = &scratch->allocator;
	const SKDLength blocks = skd_slice_length(fn->blocks);
	skd_bitset_init(ctx, &verifier->defined, verifier->allocator, count);
	skd_bitset_init(ctx, &verifier->ever_defined, verifier->allocator, count);
	skd_bitset_init(ctx, &verifier->owned, verifier->allocator, blocks);
	skd_bitset_init(ctx, &verifier->reached, verifier->allocator, blocks);
	skd_bitset_init(ctx, &verifier->constant, verifier->allocator, count);
	skd_bitset_init(ctx, &verifier->constructs, verifier->allocator, count);
	skd_ir_verify_encodings(verifier);
	skd_ir_verify_args(verifier);
	skd_ir_verify_block(verifier, skd_ir_body(fn), owners);
	if (!skd_bitset_test_range(&verifier->reached, 1, blocks - 1)) {
		skd_ir_verify_report(verifier, "its blocks", "include one outside its body");
	}
	// Check that every value with an instruction recorded for it is one of the results of that
	// instruction.
	for skd_slice_enumerate(i, fn->values) {
		if (skd_slice_addr(fn->values, i)->def && !skd_bitset_test(&verifier->ever_defined, i)) {
			skd_ir_verify_report_at(verifier, "values",
				"include one whose record names an instruction that doesn't define it,", i);
		}
	}
	skd_release_scratch(ctx, scratch);
}

static void skd_ir_verify_acyclic(SKDIRVerifier* verifier, SKDUint8* visits, SKDLength* next,
                                  SKDUint32* stack)
{
	for (SKDLength n = skd_slice_length(verifier->module->functions), i = 0; i < n; i++) {
		SKDLength depth = 0;
		if (visits[i] == SKD_IR_VERIFY_NEW) {
			visits[i] = SKD_IR_VERIFY_OPEN;
			next[i] = verifier->starts[i];
			stack[depth++] = (SKDUint32)i;
		}
		while (depth != 0) {
			const SKDUint32 fn = stack[depth - 1];
			if (next[fn] == verifier->starts[fn + 1]) {
				visits[fn] = SKD_IR_VERIFY_DONE;
				depth--;
				continue;
			}
			const SKDUint32 callee = verifier->calls[next[fn]++];
			if (callee >= n) {
				continue;
			} else if (visits[callee] == SKD_IR_VERIFY_OPEN) {
				verifier->owner = skd_slice_load(verifier->module->functions, fn)->symbol.name;
				skd_ir_verify_report(verifier, "call",
					"makes a cycle of calls and recursion is not allowed");
			} else if (visits[callee] == SKD_IR_VERIFY_NEW) {
				visits[callee] = SKD_IR_VERIFY_OPEN;
				next[callee] = verifier->starts[callee];
				stack[depth++] = callee;
			}
		}
	}
}

// The bound globals an entry reaches through its calls must fit its stage and not share a slot.
static void skd_ir_verify_reach(SKDIRVerifier* verifier, SKDUint32 entry, SKDUint32* stamps,
                                SKDUint32* stack)
{
	const SKDIRModule* const module = verifier->module;
	const SKDLength n_functions = skd_slice_length(module->functions);
	const SKDIRStage stage = (SKDIRStage)skd_slice_load(module->functions, entry)->stage;
	SKDLength depth = 0;
	SKDUint32 other = 0;
	skd_table_clear(&verifier->slots);
	stamps[entry] = entry + 1;
	stack[depth++] = entry;
	while (depth != 0) {
		const SKDUint32 fn = stack[--depth];
		for (SKDLength i = verifier->starts[fn]; i < verifier->starts[fn + 1]; i++) {
			const SKDUint32 next = verifier->calls[i];
			if (stamps[next] == entry + 1) {
				continue;
			}
			stamps[next] = entry + 1;
			if (next < n_functions) {
				stack[depth++] = next;
				continue;
			}
			const SKDUint32 id = next - (SKDUint32)n_functions;
			const SKDIRGlobal* const global = skd_slice_load(module->globals, id);
			const SKDIRBind kind = (SKDIRBind)global->binding.kind;
			const SKDUint32 number = global->binding.number;
			const SKDType* const type = global->symbol.type;
			if (!skd_ir_bind_allowed(kind, SKD_IR_BUILTIN_POSITION, stage, false)
			 || !skd_ir_bind_occupy(verifier->ctx, &verifier->slots, kind, number, type, id, &other))
			{
				verifier->owner = skd_slice_load(module->functions, entry)->symbol.name;
				skd_ir_verify_report(verifier, "its bindings", "don't fit its stage or share a slot");
			}
		}
	}
}

static void skd_ir_verify_calls(SKDIRVerifier* verifier) {
	SKDContext* const ctx = verifier->ctx;
	const SKDIRFunctions functions = verifier->module->functions;
	const SKDLength n_functions = skd_slice_length(functions);
	const SKDLength n_visits = n_functions + skd_slice_length(verifier->module->globals);
	SKDArena* const scratch = skd_acquire_scratch(ctx);
	const SKDAllocator* const allocator = &scratch->allocator;
	SKDUint8* const visits = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint8, n_visits, true);
	SKDUint32* const stamps = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint32, n_visits, true);
	SKDLength* const next = SKD_ALLOC_ARRAY(ctx, allocator, SKDLength, n_functions, true);
	SKDUint32* const stack = SKD_ALLOC_ARRAY(ctx, allocator, SKDUint32, n_functions, false);
	skd_ir_verify_acyclic(verifier, visits, next, stack);
	for (SKDUint32 i = 0; i < n_functions; i++) {
		if (skd_slice_load(functions, i)->stage != SKD_IR_STAGE_NONE) {
			skd_ir_verify_reach(verifier, i, stamps, stack);
		}
	}
	skd_release_scratch(ctx, scratch);
}

#define SKD_IR_VERIFY_SCRATCH(o, V, H, M, S) \
	M(o, types, 64) S(o, nominals, 16) S(o, imports, 8) S(o, scoped, 16) H(o, slots) \
	V(o, bindings, SKDArg, 8) V(o, scope, SKDIRValue, 64) V(o, calls, SKDUint32, 64) \
	V(o, operands, SKDIROperandType, SKD_IR_LIMIT + 1) V(o, results, const SKDType*, SKD_IR_LIMIT + 1)

void skd_ir_verifier_init(SKDIRVerifier* verifier, const SKDIRModule* module, SKDContext* ctx) {
	skd_memory_fill(verifier, 0, sizeof *verifier);
	verifier->ctx = ctx;
	verifier->module = module;
	skd_acquire_scratch_members(SKD_IR_VERIFY_SCRATCH, verifier)
}

void skd_ir_verifier_fini(SKDIRVerifier* verifier) {
	SKDContext* const ctx = verifier->ctx;
	skd_release_scratch_members(SKD_IR_VERIFY_SCRATCH, verifier)
}

#undef SKD_IR_VERIFY_SCRATCH

static SKDBool skd_ir_verify_callee(SKDIRVerifier* verifier, const SKDIRFunction* fn,
                                    SKDIRCallee callee)
{
	const SKDIRFunctions templates = verifier->module->templates;
	const SKDLength n_templates = skd_slice_length(templates);
	const SKDArgs generics = skd_type_generics(fn->symbol.type);
	const SKDType* const type = callee.type;
	if (callee.template_id == SKD_IR_TEMPLATE_NONE && type && type->kind == SKD_TYPE_KIND_PARAM) {
		const SKDUint32 index = skd_type_as_param(type)->index;
		if (index < skd_slice_length(generics) && skd_slice_addr(generics, index)->type == type
		 && skd_type_is_fn(type))
		{
			return true;
		}
	}
	if (callee.template_id >= n_templates || !skd_ir_verify_type(verifier, type, true)) {
		return false;
	}
	const SKDType* const pattern = skd_slice_load(templates, callee.template_id)->symbol.type;
	return skd_ir_verify_binds(verifier, pattern, type);
}

static void skd_ir_verify_template_signatures(SKDIRVerifier* verifier) {
	verifier->generic = true;
	for skd_slice_each(SKDIRFunction* const, elem, verifier->module->templates) {
		skd_ir_verify_signature(verifier, *elem);
	}
	verifier->generic = false;
}

static void skd_ir_verify_templates(SKDIRVerifier* verifier) {
	const SKDIRFunctions templates = verifier->module->templates;
	verifier->generic = true;
	for skd_slice_each(SKDIRFunction* const, elem, templates) {
		const SKDIRFunction* const fn = *elem;
		verifier->owner = fn->symbol.name;
		for skd_slice_each(const SKDIRCallee, callee, fn->callees) {
			if (!skd_ir_verify_callee(verifier, fn, *callee)) {
				skd_ir_verify_report(verifier, "its calls of templates",
					"include one that doesn't fit its template");
			}
		}
		skd_ir_verify_body(verifier, fn);
	}
	skd_vec_clear(verifier->calls);
	verifier->generic = false;
}

static SKDBool skd_ir_verify_bound(const SKDIRGlobal* global) {
	const SKDIRBinding binding = global->binding;
	const SKDIRBind kind = (SKDIRBind)binding.kind;
	const SKDType* const type = global->symbol.type;
	const SKDBool image_flags = kind == SKD_IR_BIND_IMAGE
	                         && (binding.flags & (SKD_IR_BIND_INDEX | SKD_IR_BIND_INVARIANT)) == 0;
	if (kind >= SKD_IR_BIND_COUNT || skd_slice_length(global->data) != 0 || binding.interpolate != 0
	 || binding.sampling != 0 || (!image_flags && binding.flags != 0))
	{
		return false;
	} else if (skd_ir_bind_is_handle(kind)) {
		return skd_ir_bind_takes(kind, type)
		    && (kind != SKD_IR_BIND_IMAGE || skd_ir_format_fits(skd_ir_bind_format(binding), type));
	} else if (kind == SKD_IR_BIND_HEAP) {
		return skd_type_heap(type) != 0 && skd_type_leaves(type) < 0xffffffffu;
	}
	const SKDType* const leaf = skd_type_unarray(type);
	const SKDBool data = skd_ir_bind_is_buffer(kind)
	                  || (kind == SKD_IR_BIND_IMMEDIATE
	                   && binding.number % skd_type_align(type) == 0);
	return data && type->kind != SKD_TYPE_KIND_REF
	    && (kind == SKD_IR_BIND_STORAGE || !skd_type_is_unsized(type))
	    && (leaf->kind != SKD_TYPE_KIND_STRUCT || skd_type_layout(leaf) != SKD_LAYOUT_NONE);
}

static SKDBool skd_ir_verify_unbound(SKDIRBinding binding) {
	return binding.number == 0 && binding.kind == SKD_IR_BIND_NONE && binding.interpolate == 0
	    && binding.sampling == 0 && binding.flags == 0;
}

static SKDBool skd_ir_verify_data(const SKDIRGlobal* global) {
	const SKDType* const type = global->symbol.type;
	const SKDLength n_values = skd_slice_length(global->data);
	if (global->storage == SKD_IR_STORAGE_WORKGROUP) {
		return n_values == 0;
	}
	SKDLength at = 0;
	return global->storage == SKD_IR_STORAGE_CONSTANT && skd_const_bounded(type)
	    && (n_values == 0 || (n_values == skd_const_count(type)
	                       && skd_ir_verify_leaves(type, skd_slice_data(global->data), &at)));
}

static void skd_ir_verify_module(SKDIRVerifier* verifier) {
	const SKDIRModule* const module = verifier->module;
	SKDLength* start = verifier->starts;
	skd_ir_verify_header(verifier);
	skd_ir_verify_template_signatures(verifier);
	for skd_slice_each(SKDIRGlobal* const, elem, module->globals) {
		const SKDIRGlobal* const global = *elem;
		const SKDType* const type = global->symbol.type;
		verifier->owner = global->symbol.name;
		if (!skd_ir_verify_is_name(global->symbol.name)) {
			skd_ir_verify_report(verifier, "its name", "isn't an identifier");
		} else if (!skd_ir_verify_type(verifier, type, true) || skd_type_is_generic(type)) {
			skd_ir_verify_report(verifier, "its type", "is damaged");
		} else if (global->symbol.linkage > SKD_IR_LINKAGE_IMPORT) {
			skd_ir_verify_report(verifier, "its linkage", "is none that exists");
		} else if (!skd_ir_verify_file(verifier, global->symbol.file)) {
			skd_ir_verify_report(verifier, "its file", "is none in the file table");
		}
		const SKDBool bound = global->storage == SKD_IR_STORAGE_BOUND;
		if (bound && !skd_ir_verify_bound(global)) {
			skd_ir_verify_report(verifier, "its binding", "doesn't fit its type");
		} else if (!bound && !skd_ir_verify_unbound(global->binding)) {
			skd_ir_verify_report(verifier, "its binding", "is set on a global that isn't bound");
		} else if (!bound && !skd_ir_verify_data(global)) {
			skd_ir_verify_report(verifier, "its data", "doesn't fit its type and storage");
		}
	}
	SKDVec(SKDIRImmediate) immediates = skd_acquire_scratch_vec(verifier->ctx, SKDIRImmediate, 8);
	if (!skd_ir_immediates(module, verifier->ctx, &immediates)) {
		verifier->owner = SKD_STRING("immediates");
		skd_ir_verify_report(verifier, "an immediate",
			"overlaps another or has a different type from another at its offset");
	}
	skd_release_scratch_vec(verifier->ctx, immediates);
	// All signatures are checked before any body. Calls are checked against the type of the callee.
	for skd_slice_each(SKDIRFunction* const, elem, module->functions) {
		skd_ir_verify_signature(verifier, *elem);
	}
	skd_ir_verify_templates(verifier);
	for skd_slice_each(SKDIRFunction* const, elem, module->functions) {
		verifier->has_const_ops = verifier->reads_unset = false;
		skd_ir_verify_body(verifier, *elem);
		if (verifier->has_const_ops && !verifier->reads_unset) {
			skd_ir_verify_report(verifier, "its compile-time instructions",
				"remain though every constant it reads has a value");
		}
		*++start = skd_vec_length(verifier->calls);
	}
	skd_ir_verify_calls(verifier);
}

static void skd_ir_verify_execute(SKDStack* stack, void* udata) {
	(void)stack;
	const SKDIRVerifyCall* const call = (const SKDIRVerifyCall*)udata;
	SKDContext* const ctx = call->ctx;
	const SKDLength count = skd_slice_length(call->module->functions);
	SKDIRVerifier verifier;
	skd_ir_verifier_init(&verifier, call->module, ctx);
	verifier.starts = skd_acquire_scratch_vec(ctx, SKDLength, count + 1);
	skd_vec_resize(ctx, verifier.starts, count + 1);
	skd_ir_verify_module(&verifier);
	skd_release_scratch_vec(ctx, verifier.starts);
	skd_ir_verifier_fini(&verifier);
}

SKDStatus skd_ir_verify(const SKDIRModule* module, SKDContext* ctx) {
	SKDIRVerifyCall call = { module, ctx };
	skd_profile_begin(ctx, SKD_STRING("verify"));
	const SKDStatus status = skd_context_execute(ctx, skd_ir_verify_execute, &call);
	return skd_profile_end(ctx, status);
}

static void skd_ir_verify_function_execute(SKDStack* stack, void* udata) {
	(void)stack;
	SKDIRVerifier* const verifier = (SKDIRVerifier*)udata;
	const SKDIRFunction* const fn = verifier->function;
	skd_ir_verify_signature(verifier, fn);
	skd_ir_verify_body(verifier, fn);
}

SKDStatus skd_ir_verify_function(SKDIRVerifier* verifier, const SKDIRFunction* function) {
	verifier->function = function;
	verifier->has_const_ops = false;
	const SKDStatus status =
		skd_context_execute(verifier->ctx, skd_ir_verify_function_execute, verifier);
	skd_vec_clear(verifier->calls);
	return status;
}
