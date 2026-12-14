#ifndef GLCC_SHOKADO_SHIM_H
#define GLCC_SHOKADO_SHIM_H

#include <stdbool.h>
#include <stdint.h>

/* Minimal C shim over the vendored shokado library (vendor/shokado),
 * shaped for the Rust driver in crates/glcc_prism/src/sys.rs: plain
 * scalars, NUL-terminated strings, and operands encoded as
 * (word, high, flags) triples instead of SKDIROperand structs.
 * flags bit 0 = literal, bit 1 = wide. */

typedef struct GlccSkd GlccSkd;

typedef struct GlccSkdOperand {
	uint32_t word;
	uint32_t high;
	uint32_t flags;
} GlccSkdOperand;

typedef struct GlccSkdBinding {
	const char* kind;       /* bind name ("location", ...) or NULL when builtin is set */
	const char* builtin;    /* builtin name ("position", ...) or NULL */
	const char* interpolate;/* "smooth" (default), "flat", "noperspective", or NULL */
	uint32_t number;
} GlccSkdBinding;

GlccSkd* glcc_skd_new(void);
void glcc_skd_free(GlccSkd* skd);
const char* glcc_skd_error(GlccSkd* skd);
bool glcc_skd_ok(GlccSkd* skd);

GlccSkdOperand glcc_skd_operand_value(uint32_t value);
GlccSkdOperand glcc_skd_operand_literal(uint32_t value);
GlccSkdOperand glcc_skd_operand_none(void);

/* Types. All return an opaque SKDType*, NULL on failure. */
void* glcc_skd_type_scalar(GlccSkd* skd, const char* kind, uint32_t bits);
void* glcc_skd_type_vector(GlccSkd* skd, void* elem, uint32_t lanes);
void* glcc_skd_type_array(GlccSkd* skd, void* elem, uint64_t count);
void* glcc_skd_type_struct(GlccSkd* skd, const char* name, void** fields,
                           const char** names, uint32_t n, const char* layout,
                           bool bound);
void* glcc_skd_type_sig(GlccSkd* skd, void* result, void** params, uint32_t n_params,
                        uint32_t n_contexts);
void* glcc_skd_type_image(GlccSkd* skd, void* texel, uint32_t dims, const char* kind,
                          bool layered);
void* glcc_skd_type_sampler(GlccSkd* skd);
void* glcc_skd_type_void(GlccSkd* skd);
void* glcc_skd_type_ref(GlccSkd* skd, void* target, const char* space);

/* Globals: returns the global id, UINT32_MAX on failure. */
uint32_t glcc_skd_global_bind(GlccSkd* skd, const char* name, void* type,
                              GlccSkdBinding binding);

/* Function building. */
bool glcc_skd_function_begin(GlccSkd* skd, const char* name, void* sig,
                             const char* stage, GlccSkdBinding* inputs,
                             uint32_t n_inputs, GlccSkdBinding* outputs,
                             uint32_t n_outputs);
bool glcc_skd_function_end(GlccSkd* skd);
bool glcc_skd_finish(GlccSkd* skd);

/* Structured control flow. build_if returns the then-block id (else is
 * id + 1); build_loop returns the body-block id. */
uint32_t glcc_skd_build_if(GlccSkd* skd, GlccSkdOperand cond);
uint32_t glcc_skd_build_loop(GlccSkd* skd);
bool glcc_skd_block_begin(GlccSkd* skd, uint32_t block);
bool glcc_skd_block_end(GlccSkd* skd);
bool glcc_skd_terminator(GlccSkd* skd, const char* op, GlccSkdOperand* ops,
                         uint32_t n_ops);

/* Instructions. */
GlccSkdOperand glcc_skd_build(GlccSkd* skd, const char* op, void* result_type,
                              GlccSkdOperand* ops, uint32_t n_ops);
GlccSkdOperand glcc_skd_named_type(GlccSkd* skd, void* type);
GlccSkdOperand glcc_skd_literal(GlccSkd* skd, void* type, uint64_t imm);
GlccSkdOperand glcc_skd_number(GlccSkd* skd, void* type, int64_t number);
GlccSkdOperand glcc_skd_convert(GlccSkd* skd, GlccSkdOperand value, void* from,
                                void* to);
bool glcc_skd_phi_patch(GlccSkd* skd, uint32_t phi_value, uint32_t index,
                        GlccSkdOperand op);

/* Verification and rendering. Returned buffers are malloc'd; release
 * with glcc_skd_free_bytes. Return false on failure (see error). */
bool glcc_skd_verify(GlccSkd* skd);
bool glcc_skd_print(GlccSkd* skd, char** out_text);
bool glcc_skd_write_image(GlccSkd* skd, uint8_t** out, uint64_t* out_len);
bool glcc_skd_gen_spirv(GlccSkd* skd, const char* entry, uint8_t** out,
                        uint64_t* out_len);
void glcc_skd_free_bytes(void* bytes);

#endif
