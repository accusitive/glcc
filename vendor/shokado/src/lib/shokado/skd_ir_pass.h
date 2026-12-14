#ifndef SKD_IR_PASS_H
#define SKD_IR_PASS_H

#include "skd_context.h"
#include "skd_ir.h"

SKD_EXTERN_C_BEGIN

typedef struct SKDIRPass SKDIRPass;
typedef struct SKDIRSite SKDIRSite;

// Arguments are defined at slot 0 of the body.
struct SKDIRSite {
	SKDIRBlock* block;
	SKDLength   index;
	SKDUint32   uses;
};

typedef void (*SKDIRPassWalk)(SKDIRPass* pass);
typedef void (*SKDIRPassVisit)(SKDIRPass* pass, SKDIRBlock* block);

// Base of every IR pass. It is imperative that every pass correctly counts its edits in changed or
// passes will break. When no edits are counted during a walk, the function is assumed to be
// untouched. The rewrite, tidy, and compact after the walk are then skipped. Edits made through
// skd_ir_pass_replace, skd_ir_pass_remove, and skd_ir_pass_cut are counted already. Edits made any
// other way must be counted by the pass. One count is enough for a whole transformation.
struct SKDIRPass {
	SKDIRModule*         module;
	SKDContext*          ctx;         // The context for this pass
	SKDIRFunction*       function;
	SKDLength            function_id;
	SKDArena*            scratch;     // the function being walked, in a scratch arena of the context
	SKDVec(SKDIROperand) replace;     // one per value of the function, a scratch vec of the context
	SKDLength            values;      // value count of the function when the walk began
	SKDLength            changed;     // count of edits during every walk so far
	SKDBool              drop_undefs; // drop undefs nothing reads as the function is written again
	SKDBool              concrete;
	SKDIREditor          editor;
	SKDIRInst*           loop;        // innermost loop around the walk
	SKDIRInsts           exits;       // PHIs after that loop
	SKDStack             stack;       // of the pass, released when it ends
	const SKDUint16*     effects;
	const SKDUint32*     order;
	const SKDUint64*     wants;       // opcodes the walk rewrites, or null for all of them
	SKDIRSite*           sites;
};

void skd_ir_pass_init(SKDIRPass* pass, SKDIRModule* module, SKDContext* ctx);
void skd_ir_pass_fini(SKDIRPass* pass);
void skd_ir_pass_run_function(SKDIRPass* pass, SKDIRFunction* function, SKDIRPassWalk walk);
void skd_ir_pass_run(SKDIRPass* pass, SKDIRPassWalk walk);
void skd_ir_pass_each_block(SKDIRPass* pass, SKDIRBlock* block, SKDIRPassVisit visit);
void skd_ir_pass_each(SKDIRPass* pass,
                      void (*visit)(SKDIRPass* pass, SKDIRBlock* block, SKDLength at));
SKDIRSlot skd_ir_pass_new_inst(SKDIRPass* pass, SKDUint32 opcode, SKDUint32 flags,
                               SKDIRValue result, const SKDIROperand* operands, SKDUint32 count,
                               SKDLocation location);
SKDIRSlot skd_ir_pass_new_value(SKDIRPass* pass, SKDUint32 opcode, const SKDType* type,
                                const SKDIROperand* operands, SKDUint32 count,
                                SKDLocation location);
SKDUint32 skd_ir_pass_new_arm(SKDIRPass* pass, SKDUint8 fast, const SKDIRSlot* slots,
                              SKDLength count);
void skd_ir_pass_replace(SKDIRPass* pass, SKDIRValue value, SKDIROperand with);
void skd_ir_pass_remove(SKDIRPass* pass, SKDIRInst* inst, SKDIROperand with);
void skd_ir_pass_rewrite(const SKDIRPass* pass, SKDIRSlot* slot);
void skd_ir_pass_detach(const SKDIRPass* pass, const SKDIRBlock* block);
void skd_ir_pass_cut(SKDIRPass* pass, const SKDIRBlock* block, SKDLength at);
void skd_ir_pass_store(SKDIRPass* pass, SKDIRBlock* block, SKDVec(SKDIRSlot) out, SKDBool changed);
void skd_ir_pass_prune_incoming(const SKDIRPass* pass, const SKDIRInst* branch, SKDIRSlot* phis,
                                SKDLength count);
SKDUint16 skd_ir_pass_effects(SKDIRPass* pass);
SKDIRSite* skd_ir_pass_sites(SKDIRPass* pass);
SKDUint16 skd_ir_pass_effect_of(const SKDUint16* effects, const SKDIRInst* inst);
SKDBool skd_ir_pass_generic(const SKDIRPass* pass, const SKDIRInst* inst);
SKDIRValue skd_ir_pass_add_params(SKDIRPass* pass, const SKDType* const* types, SKDLength count);

SKD_INLINE SKDUint32 skd_ir_pass_results(const SKDIRPass* pass, const SKDIRInst* inst) {
	return skd_ir_result_count(pass->module, pass->function, inst);
}

SKD_INLINE SKDBool skd_ir_pass_lone(const SKDIRBlock* block, SKDIROpcode opcode) {
	return skd_ir_opcode(skd_slice_data(block->insts)->inst) == opcode;
}

SKD_INLINE SKDLength skd_ir_pass_apply(SKDIRPass* pass, SKDIRModule* module, SKDContext* ctx,
                                       SKDIRPassWalk walk, const SKDUint64* wants, SKDBool concrete)
{
	skd_ir_pass_init(pass, module, ctx);
	pass->concrete = concrete;
	pass->wants = wants;
	skd_ir_pass_run(pass, walk);
	skd_ir_pass_fini(pass);
	return pass->changed;
}

SKD_EXTERN_C_END

#endif
