//! SPIR-V binary opcodes, enums, and comparison mapping.
//!
//! The numbers are the SPIR-V 1.0 specification's; keeping them in one
//! table makes the emitter read as the spec's instruction names rather
//! than magic constants.

use crate::ir::{CmpCode, Scalar};

pub(crate) const MAGIC: u32 = 0x0723_0203;
pub(crate) const VERSION: u32 = 0x0001_0000;
pub(crate) const GENERATOR: u32 = 0;
pub(crate) const SCHEMA: u32 = 0;

pub(crate) const OP_NAME: u32 = 5;
pub(crate) const OP_EXT_INST_IMPORT: u32 = 11;
pub(crate) const OP_EXT_INST: u32 = 12;
pub(crate) const OP_MEMORY_MODEL: u32 = 14;
pub(crate) const OP_ENTRY_POINT: u32 = 15;
pub(crate) const OP_EXECUTION_MODE: u32 = 16;
pub(crate) const OP_CAPABILITY: u32 = 17;
pub(crate) const OP_TYPE_VOID: u32 = 19;
pub(crate) const OP_TYPE_BOOL: u32 = 20;
pub(crate) const OP_TYPE_INT: u32 = 21;
pub(crate) const OP_TYPE_FLOAT: u32 = 22;
pub(crate) const OP_TYPE_VECTOR: u32 = 23;
pub(crate) const OP_TYPE_IMAGE: u32 = 25;
pub(crate) const OP_TYPE_SAMPLED_IMAGE: u32 = 27;
pub(crate) const OP_TYPE_STRUCT: u32 = 30;
pub(crate) const OP_TYPE_POINTER: u32 = 32;
pub(crate) const OP_TYPE_FUNCTION: u32 = 33;
pub(crate) const OP_CONSTANT: u32 = 43;
pub(crate) const OP_CONSTANT_COMPOSITE: u32 = 44;
pub(crate) const OP_FUNCTION: u32 = 54;
pub(crate) const OP_FUNCTION_END: u32 = 56;
pub(crate) const OP_VARIABLE: u32 = 59;
pub(crate) const OP_LOAD: u32 = 61;
pub(crate) const OP_STORE: u32 = 62;
pub(crate) const OP_ACCESS_CHAIN: u32 = 65;
pub(crate) const OP_DECORATE: u32 = 71;
pub(crate) const OP_MEMBER_DECORATE: u32 = 72;
pub(crate) const OP_VECTOR_SHUFFLE: u32 = 79;
pub(crate) const OP_COMPOSITE_CONSTRUCT: u32 = 80;
pub(crate) const OP_COMPOSITE_EXTRACT: u32 = 81;
pub(crate) const OP_UNDEF: u32 = 1;
pub(crate) const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u32 = 87;
pub(crate) const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u32 = 88;
pub(crate) const OP_CONVERT_F_TO_S: u32 = 110;
pub(crate) const OP_CONVERT_F_TO_U: u32 = 109;
pub(crate) const OP_CONVERT_S_TO_F: u32 = 111;
pub(crate) const OP_CONVERT_U_TO_F: u32 = 112;
pub(crate) const OP_U_CONVERT: u32 = 113;
pub(crate) const OP_S_CONVERT: u32 = 114;
pub(crate) const OP_BITCAST: u32 = 124;
pub(crate) const OP_S_NEGATE: u32 = 126;
pub(crate) const OP_F_NEGATE: u32 = 127;
pub(crate) const OP_I_ADD: u32 = 128;
pub(crate) const OP_F_ADD: u32 = 129;
pub(crate) const OP_I_SUB: u32 = 130;
pub(crate) const OP_F_SUB: u32 = 131;
pub(crate) const OP_I_MUL: u32 = 132;
pub(crate) const OP_F_MUL: u32 = 133;
pub(crate) const OP_U_DIV: u32 = 134;
pub(crate) const OP_S_DIV: u32 = 135;
pub(crate) const OP_F_DIV: u32 = 136;
pub(crate) const OP_U_MOD: u32 = 137;
pub(crate) const OP_S_REM: u32 = 138;
pub(crate) const OP_DOT: u32 = 148;
pub(crate) const OP_SELECT: u32 = 169;
pub(crate) const OP_I_EQUAL: u32 = 170;
pub(crate) const OP_I_NOT_EQUAL: u32 = 171;
pub(crate) const OP_S_GREATER_THAN: u32 = 173;
pub(crate) const OP_S_GREATER_THAN_EQUAL: u32 = 175;
pub(crate) const OP_S_LESS_THAN: u32 = 177;
pub(crate) const OP_S_LESS_THAN_EQUAL: u32 = 179;
pub(crate) const OP_F_ORD_EQUAL: u32 = 180;
pub(crate) const OP_F_ORD_NOT_EQUAL: u32 = 182;
pub(crate) const OP_F_ORD_LESS_THAN: u32 = 184;
pub(crate) const OP_F_ORD_GREATER_THAN: u32 = 186;
pub(crate) const OP_F_ORD_LESS_THAN_EQUAL: u32 = 188;
pub(crate) const OP_F_ORD_GREATER_THAN_EQUAL: u32 = 190;
pub(crate) const OP_SHIFT_RIGHT_LOGICAL: u32 = 194;
pub(crate) const OP_SHIFT_RIGHT_ARITHMETIC: u32 = 195;
pub(crate) const OP_SHIFT_LEFT_LOGICAL: u32 = 196;
pub(crate) const OP_BITWISE_OR: u32 = 197;
pub(crate) const OP_BITWISE_XOR: u32 = 198;
pub(crate) const OP_BITWISE_AND: u32 = 199;
pub(crate) const OP_NOT: u32 = 200;
pub(crate) const OP_PHI: u32 = 245;
pub(crate) const OP_LOOP_MERGE: u32 = 246;
pub(crate) const OP_SELECTION_MERGE: u32 = 247;
pub(crate) const OP_LABEL: u32 = 248;
pub(crate) const OP_BRANCH: u32 = 249;
pub(crate) const OP_BRANCH_CONDITIONAL: u32 = 250;
pub(crate) const OP_RETURN: u32 = 253;
pub(crate) const OP_UNREACHABLE: u32 = 255;

pub(crate) const CAP_SHADER: u32 = 1;
pub(crate) const CAP_INT16: u32 = 22;
pub(crate) const CAP_INT64: u32 = 11;
pub(crate) const CAP_INT8: u32 = 39;

pub(crate) const EXEC_VERTEX: u32 = 0;
pub(crate) const EXEC_FRAGMENT: u32 = 4;
pub(crate) const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
pub(crate) const EXEC_MODE_DEPTH_REPLACING: u32 = 12;

pub(crate) const STORAGE_UNIFORM_CONSTANT: u32 = 0;
pub(crate) const STORAGE_INPUT: u32 = 1;
pub(crate) const STORAGE_UNIFORM: u32 = 2;
pub(crate) const STORAGE_OUTPUT: u32 = 3;

pub(crate) const DECOR_BLOCK: u32 = 2;
pub(crate) const DECOR_BUILT_IN: u32 = 11;
pub(crate) const DECOR_LOCATION: u32 = 30;
pub(crate) const DECOR_BINDING: u32 = 33;
pub(crate) const DECOR_DESCRIPTOR_SET: u32 = 34;
pub(crate) const DECOR_OFFSET: u32 = 35;

pub(crate) const BUILTIN_POSITION: u32 = 0;
pub(crate) const BUILTIN_FRAG_COORD: u32 = 15;
pub(crate) const BUILTIN_FRAG_DEPTH: u32 = 22;

pub(crate) const DIM_2D: u32 = 1;
pub(crate) const IMAGE_OPERAND_LOD: u32 = 0x2;

// GLSL.std.450 instruction numbers.
pub(crate) const GLSL_FABS: u32 = 4;
pub(crate) const GLSL_SABS: u32 = 5;
pub(crate) const GLSL_FLOOR: u32 = 8;
pub(crate) const GLSL_CEIL: u32 = 9;
pub(crate) const GLSL_FRACT: u32 = 10;
pub(crate) const GLSL_SQRT: u32 = 31;
pub(crate) const GLSL_INVERSE_SQRT: u32 = 32;
pub(crate) const GLSL_FMIN: u32 = 37;
pub(crate) const GLSL_SMIN: u32 = 39;
pub(crate) const GLSL_FMAX: u32 = 40;
pub(crate) const GLSL_SMAX: u32 = 42;

pub(super) fn compare_opcode(elem: Scalar, code: CmpCode) -> u32 {
    match elem {
        Scalar::F32 => match code {
            CmpCode::Lt => OP_F_ORD_LESS_THAN,
            CmpCode::Le => OP_F_ORD_LESS_THAN_EQUAL,
            CmpCode::Gt => OP_F_ORD_GREATER_THAN,
            CmpCode::Ge => OP_F_ORD_GREATER_THAN_EQUAL,
            CmpCode::Eq => OP_F_ORD_EQUAL,
            CmpCode::Ne => OP_F_ORD_NOT_EQUAL,
        },
        // PrismIR does not retain integer comparison signedness; C
        // integers are signed, and unsigned comparisons are a known
        // limitation of the shared IR.
        Scalar::Int { .. } => match code {
            CmpCode::Lt => OP_S_LESS_THAN,
            CmpCode::Le => OP_S_LESS_THAN_EQUAL,
            CmpCode::Gt => OP_S_GREATER_THAN,
            CmpCode::Ge => OP_S_GREATER_THAN_EQUAL,
            CmpCode::Eq => OP_I_EQUAL,
            CmpCode::Ne => OP_I_NOT_EQUAL,
        },
    }
}
