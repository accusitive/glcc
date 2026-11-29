//! SPIR-V binary emission for PrismIR.
//!
//! A hand-rolled writer (word stream, id allocator, type/constant
//! caches) in the spirit of `glcc_dwarf`: no external dependencies, no
//! round trip through a textual assembler. PrismIR is already SSA with
//! structured control flow, so each region maps onto the matching
//! SPIR-V construct directly:
//!
//! - `if` → `OpSelectionMerge` + `OpBranchConditional` + `OpPhi` at the
//!   merge block (the region's join registers),
//! - `loop` → a loop header with `OpPhi` for the carried registers,
//!   `OpLoopMerge`, a dedicated continue block, and a merge block whose
//!   phis gather the loop's exit registers plus the carried registers
//!   that remain live after the loop,
//! - `break`/`continue`/`ret` → `OpBranch` to the loop's merge/continue
//!   block or `OpReturn`.
//!
//! Width-typed registers become real `vec2`/`vec3`/`vec4` types, source
//! swizzles become `OpVectorShuffle`/`OpCompositeExtract`, inline
//! uniforms become `OpAccessChain`+`OpLoad` from one std140 UBO per
//! uniform object, and inputs load their `Input` variables.
//!
//! Semantics: vertex inputs take sequential `Location`s (the host's
//! vertex layout is order-based, as in HLSL); vertex outputs and
//! fragment inputs share one semantic→`Location` table so separately
//! compiled stages link; `POSITION` is the `Position`/`FragCoord`
//! builtin depending on direction; fragment outputs are `COLORn` →
//! `Location n` or `DEPTH` → `FragDepth`.

use std::collections::HashMap;
use std::format;
use std::string::{String, ToString};
use std::vec;
use std::vec::Vec;

use crate::interface::InterfaceLeaf;
use crate::ir::{Alu, Body, CmpCode, Lod, Op, Program, RegTy, Scalar, Setp, Src, Stage, Stmt, Swizzle, Tex, VReg};

// ---------------------------------------------------------------------
// opcodes, enums, and the binary layout

const MAGIC: u32 = 0x0723_0203;
const VERSION: u32 = 0x0001_0000;
const GENERATOR: u32 = 0;
const SCHEMA: u32 = 0;

const OP_NAME: u32 = 5;
const OP_EXT_INST_IMPORT: u32 = 11;
const OP_EXT_INST: u32 = 12;
const OP_MEMORY_MODEL: u32 = 14;
const OP_ENTRY_POINT: u32 = 15;
const OP_EXECUTION_MODE: u32 = 16;
const OP_CAPABILITY: u32 = 17;
const OP_TYPE_VOID: u32 = 19;
const OP_TYPE_BOOL: u32 = 20;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_IMAGE: u32 = 25;
const OP_TYPE_SAMPLED_IMAGE: u32 = 27;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_TYPE_FUNCTION: u32 = 33;
const OP_CONSTANT: u32 = 43;
const OP_CONSTANT_COMPOSITE: u32 = 44;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_VECTOR_SHUFFLE: u32 = 79;
const OP_COMPOSITE_CONSTRUCT: u32 = 80;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_UNDEF: u32 = 1;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u32 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u32 = 88;
const OP_CONVERT_F_TO_S: u32 = 110;
const OP_CONVERT_F_TO_U: u32 = 109;
const OP_CONVERT_S_TO_F: u32 = 111;
const OP_CONVERT_U_TO_F: u32 = 112;
const OP_U_CONVERT: u32 = 113;
const OP_S_CONVERT: u32 = 114;
const OP_BITCAST: u32 = 124;
const OP_S_NEGATE: u32 = 126;
const OP_F_NEGATE: u32 = 127;
const OP_I_ADD: u32 = 128;
const OP_F_ADD: u32 = 129;
const OP_I_SUB: u32 = 130;
const OP_F_SUB: u32 = 131;
const OP_I_MUL: u32 = 132;
const OP_F_MUL: u32 = 133;
const OP_U_DIV: u32 = 134;
const OP_S_DIV: u32 = 135;
const OP_F_DIV: u32 = 136;
const OP_U_MOD: u32 = 137;
const OP_S_REM: u32 = 138;
const OP_DOT: u32 = 148;
const OP_SELECT: u32 = 169;
const OP_I_EQUAL: u32 = 170;
const OP_I_NOT_EQUAL: u32 = 171;
const OP_S_GREATER_THAN: u32 = 173;
const OP_S_GREATER_THAN_EQUAL: u32 = 175;
const OP_S_LESS_THAN: u32 = 177;
const OP_S_LESS_THAN_EQUAL: u32 = 179;
const OP_F_ORD_EQUAL: u32 = 180;
const OP_F_ORD_NOT_EQUAL: u32 = 182;
const OP_F_ORD_LESS_THAN: u32 = 184;
const OP_F_ORD_GREATER_THAN: u32 = 186;
const OP_F_ORD_LESS_THAN_EQUAL: u32 = 188;
const OP_F_ORD_GREATER_THAN_EQUAL: u32 = 190;
const OP_SHIFT_RIGHT_LOGICAL: u32 = 194;
const OP_SHIFT_RIGHT_ARITHMETIC: u32 = 195;
const OP_SHIFT_LEFT_LOGICAL: u32 = 196;
const OP_BITWISE_OR: u32 = 197;
const OP_BITWISE_XOR: u32 = 198;
const OP_BITWISE_AND: u32 = 199;
const OP_NOT: u32 = 200;
const OP_PHI: u32 = 245;
const OP_LOOP_MERGE: u32 = 246;
const OP_SELECTION_MERGE: u32 = 247;
const OP_LABEL: u32 = 248;
const OP_BRANCH: u32 = 249;
const OP_BRANCH_CONDITIONAL: u32 = 250;
const OP_RETURN: u32 = 253;
const OP_UNREACHABLE: u32 = 255;

const CAP_SHADER: u32 = 1;
const CAP_INT16: u32 = 22;
const CAP_INT64: u32 = 11;
const CAP_INT8: u32 = 39;

const EXEC_VERTEX: u32 = 0;
const EXEC_FRAGMENT: u32 = 4;
const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
const EXEC_MODE_DEPTH_REPLACING: u32 = 12;

const STORAGE_UNIFORM_CONSTANT: u32 = 0;
const STORAGE_INPUT: u32 = 1;
const STORAGE_UNIFORM: u32 = 2;
const STORAGE_OUTPUT: u32 = 3;

const DECOR_BLOCK: u32 = 2;
const DECOR_BUILT_IN: u32 = 11;
const DECOR_LOCATION: u32 = 30;
const DECOR_BINDING: u32 = 33;
const DECOR_DESCRIPTOR_SET: u32 = 34;
const DECOR_OFFSET: u32 = 35;

const BUILTIN_POSITION: u32 = 0;
const BUILTIN_FRAG_COORD: u32 = 15;
const BUILTIN_FRAG_DEPTH: u32 = 22;

const DIM_2D: u32 = 1;
const IMAGE_OPERAND_LOD: u32 = 0x2;

// GLSL.std.450 instruction numbers.
const GLSL_FABS: u32 = 4;
const GLSL_SABS: u32 = 5;
const GLSL_FLOOR: u32 = 8;
const GLSL_CEIL: u32 = 9;
const GLSL_FRACT: u32 = 10;
const GLSL_SQRT: u32 = 31;
const GLSL_INVERSE_SQRT: u32 = 32;
const GLSL_FMIN: u32 = 37;
const GLSL_SMIN: u32 = 39;
const GLSL_FMAX: u32 = 40;
const GLSL_SMAX: u32 = 42;

/// Assemble one instruction: `(word count << 16) | opcode`, operands.
fn inst(opcode: u32, operands: &[u32]) -> Vec<u32> {
    let mut words = Vec::with_capacity(operands.len() + 1);
    words.push(((operands.len() as u32 + 1) << 16) | opcode);
    words.extend_from_slice(operands);
    words
}

/// Pack a string the SPIR-V way: nul-terminated, little-endian, padded
/// to a word boundary.
fn string_words(text: &str) -> Vec<u32> {
    let mut words = Vec::with_capacity(text.len() / 4 + 2);
    let mut word = 0u32;
    let mut shift = 0;
    for &byte in text.as_bytes() {
        word |= u32::from(byte) << shift;
        shift += 8;
        if shift == 32 {
            words.push(word);
            word = 0;
            shift = 0;
        }
    }
    words.push(word);
    words
}

/// A scalar-or-vector shape (the bit of `RegTy` operations care about).
fn shape(elem: Scalar, lanes: u8) -> RegTy {
    if lanes <= 1 { RegTy::Scalar(elem) } else { RegTy::Vector { elem, lanes } }
}

fn elem_of(ty: RegTy) -> Scalar {
    match ty {
        RegTy::Scalar(elem) => elem,
        RegTy::Vector { elem, .. } => elem,
        RegTy::Pred => Scalar::i32(),
    }
}

fn is_float(ty: RegTy) -> bool {
    matches!(elem_of(ty), Scalar::F32)
}

fn swizzle_of(src: &Src) -> Option<&Swizzle> {
    match src {
        Src::VReg { swizzle, .. } | Src::Input { swizzle, .. } | Src::Uniform { swizzle, .. } => swizzle.as_ref(),
        _ => None,
    }
}

// ---------------------------------------------------------------------
// entry point

/// Emit one PrismIR program as a SPIR-V binary module.
pub fn emit(program: &Program) -> Result<Vec<u8>, String> {
    let mut builder = Builder::new(program);
    builder.build()?;
    builder.finish()
}

// ---------------------------------------------------------------------
// builder state

struct Builder<'a> {
    program: &'a Program,
    next_id: u32,
    capabilities: Vec<u32>,
    ext_imports: Vec<u32>,
    glsl: u32,
    entry_points: Vec<u32>,
    execution_modes: Vec<u32>,
    names: Vec<u32>,
    decorations: Vec<u32>,
    types: Vec<u32>,
    globals: Vec<u32>,
    function: Vec<u32>,

    ty_void: Option<u32>,
    ty_bool: Option<u32>,
    ty_int: HashMap<u8, u32>,
    ty_uint: HashMap<u8, u32>,
    ty_float: HashMap<u8, u32>,
    ty_vector: HashMap<(u32, u8), u32>,
    ty_pointer: HashMap<(u32, u32), u32>,
    ty_image: Option<u32>,
    ty_sampled_image: Option<u32>,
    ty_function: Option<u32>,
    constants: HashMap<(u32, u32), u32>,
    composites: HashMap<(u32, u32), u32>,
    undefs: HashMap<u32, u32>,

    input_vars: Vec<u32>,
    output_vars: Vec<u32>,
    uniform_vars: Vec<u32>,
    sampler_vars: Vec<u32>,

    blocks: Vec<Block>,
    env: HashMap<VReg, u32>,
}

struct Block {
    label: u32,
    insts: Vec<u32>,
    terminated: bool,
}

/// Where execution resumes after a structured statement, or that the
/// enclosing region is left entirely (every path branched away).
enum Flow {
    Next(usize),
    Dead,
}

struct LoopCtx {
    break_label: u32,
    continue_label: u32,
    carried: Vec<VReg>,
    results: Vec<VReg>,
    breaks: Vec<BreakSite>,
    continues: Vec<ContinueSite>,
}

struct BreakSite {
    pred: u32,
    carried: Vec<u32>,
    results: Vec<u32>,
}

struct ContinueSite {
    pred: u32,
    args: Vec<u32>,
}

/// A uniform leaf resolved for one operand read: its member index in
/// the flat UBO struct, its register type, and whether the source's
/// swizzle was only the packed-scalar lane selector.
struct UniformRef {
    member: usize,
    ty: RegTy,
    consumed_swizzle: bool,
}

impl<'a> Builder<'a> {
    fn new(program: &'a Program) -> Builder<'a> {
        Builder {
            program,
            next_id: 1,
            capabilities: Vec::new(),
            ext_imports: Vec::new(),
            glsl: 0,
            entry_points: Vec::new(),
            execution_modes: Vec::new(),
            names: Vec::new(),
            decorations: Vec::new(),
            types: Vec::new(),
            globals: Vec::new(),
            function: Vec::new(),
            ty_void: None,
            ty_bool: None,
            ty_int: HashMap::new(),
            ty_uint: HashMap::new(),
            ty_float: HashMap::new(),
            ty_vector: HashMap::new(),
            ty_pointer: HashMap::new(),
            ty_image: None,
            ty_sampled_image: None,
            ty_function: None,
            constants: HashMap::new(),
            composites: HashMap::new(),
            undefs: HashMap::new(),
            input_vars: Vec::new(),
            output_vars: Vec::new(),
            uniform_vars: Vec::new(),
            sampler_vars: Vec::new(),
            blocks: Vec::new(),
            env: HashMap::new(),
        }
    }

    fn build(&mut self) -> Result<(), String> {
        self.capability(CAP_SHADER);
        self.emit_interface()?;
        self.emit_uniforms()?;
        self.emit_samplers()?;
        self.emit_function()?;
        Ok(())
    }

    /// Assemble the sections in the order the binary format requires.
    fn finish(self) -> Result<Vec<u8>, String> {
        let bound = self.next_id;
        let mut words = Vec::new();
        words.extend_from_slice(&[MAGIC, VERSION, GENERATOR, bound, SCHEMA]);
        for &capability in &self.capabilities {
            words.extend(inst(OP_CAPABILITY, &[capability]));
        }
        words.extend(self.ext_imports);
        words.extend(inst(OP_MEMORY_MODEL, &[0, 1])); // Logical, GLSL450
        words.extend(self.entry_points);
        words.extend(self.execution_modes);
        words.extend(self.names);
        words.extend(self.decorations);
        words.extend(self.types);
        words.extend(self.globals);
        words.extend(self.function);
        check_module(&words)?;
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for word in words {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        Ok(bytes)
    }

    // -----------------------------------------------------------------
    // ids, types, constants

    fn fresh(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn capability(&mut self, capability: u32) {
        if !self.capabilities.contains(&capability) {
            self.capabilities.push(capability);
        }
    }

    fn void_ty(&mut self) -> u32 {
        if let Some(id) = self.ty_void {
            return id;
        }
        let id = self.new_type(OP_TYPE_VOID, &[]);
        self.ty_void = Some(id);
        id
    }

    fn bool_ty(&mut self) -> u32 {
        if let Some(id) = self.ty_bool {
            return id;
        }
        let id = self.new_type(OP_TYPE_BOOL, &[]);
        self.ty_bool = Some(id);
        id
    }

    fn int_ty(&mut self, bits: u8) -> u32 {
        if let Some(&id) = self.ty_int.get(&bits) {
            return id;
        }
        match bits {
            8 => self.capability(CAP_INT8),
            16 => self.capability(CAP_INT16),
            64 => self.capability(CAP_INT64),
            _ => {}
        }
        let id = self.new_type(OP_TYPE_INT, &[u32::from(bits), 1]);
        self.ty_int.insert(bits, id);
        id
    }

    /// The unsigned twin of an integer type. PrismIR integers are
    /// signless; unsigned operations reinterpret at their boundary
    /// (`OpConvertFToU`, `OpUDiv`, ...) and bitcast back.
    fn uint_ty(&mut self, bits: u8) -> u32 {
        if let Some(&id) = self.ty_uint.get(&bits) {
            return id;
        }
        match bits {
            8 => self.capability(CAP_INT8),
            16 => self.capability(CAP_INT16),
            64 => self.capability(CAP_INT64),
            _ => {}
        }
        let id = self.new_type(OP_TYPE_INT, &[u32::from(bits), 0]);
        self.ty_uint.insert(bits, id);
        id
    }

    fn float_ty(&mut self, bits: u8) -> u32 {
        if let Some(&id) = self.ty_float.get(&bits) {
            return id;
        }
        let id = self.new_type(OP_TYPE_FLOAT, &[u32::from(bits)]);
        self.ty_float.insert(bits, id);
        id
    }

    fn scalar_ty(&mut self, scalar: Scalar) -> u32 {
        match scalar {
            Scalar::F32 => self.float_ty(32),
            Scalar::Int { bits } => self.int_ty(bits),
        }
    }

    fn vector_ty(&mut self, component: u32, lanes: u8) -> u32 {
        if let Some(&id) = self.ty_vector.get(&(component, lanes)) {
            return id;
        }
        let id = self.new_type(OP_TYPE_VECTOR, &[component, u32::from(lanes)]);
        self.ty_vector.insert((component, lanes), id);
        id
    }

    /// The SPIR-V type of one PrismIR register type.
    fn reg_ty(&mut self, ty: RegTy) -> u32 {
        match ty {
            RegTy::Pred => self.bool_ty(),
            RegTy::Scalar(scalar) => self.scalar_ty(scalar),
            RegTy::Vector { elem, lanes } => {
                let component = self.scalar_ty(elem);
                self.vector_ty(component, lanes)
            }
        }
    }

    /// The same shape as `ty` with unsigned integer components.
    fn unsigned_ty_of(&mut self, ty: RegTy) -> u32 {
        match ty {
            RegTy::Scalar(Scalar::Int { bits }) => self.uint_ty(bits),
            RegTy::Vector {
                elem: Scalar::Int { bits },
                lanes,
            } => {
                let element = self.uint_ty(bits);
                self.vector_ty(element, lanes)
            }
            _ => self.reg_ty(ty),
        }
    }

    fn as_unsigned(&mut self, value: u32, ty: RegTy, block: usize) -> u32 {
        let target = self.unsigned_ty_of(ty);
        if target == self.reg_ty(ty) {
            return value;
        }
        self.result_inst(block, OP_BITCAST, target, &[value])
    }

    fn as_signed(&mut self, value: u32, ty: RegTy, block: usize) -> u32 {
        let target = self.reg_ty(ty);
        self.result_inst(block, OP_BITCAST, target, &[value])
    }

    fn pointer_ty(&mut self, storage: u32, pointee: u32) -> u32 {
        if let Some(&id) = self.ty_pointer.get(&(storage, pointee)) {
            return id;
        }
        let id = self.new_type(OP_TYPE_POINTER, &[storage, pointee]);
        self.ty_pointer.insert((storage, pointee), id);
        id
    }

    fn function_ty(&mut self) -> u32 {
        if let Some(id) = self.ty_function {
            return id;
        }
        let void = self.void_ty();
        let id = self.new_type(OP_TYPE_FUNCTION, &[void]);
        self.ty_function = Some(id);
        id
    }

    fn image_ty(&mut self) -> u32 {
        if let Some(id) = self.ty_image {
            return id;
        }
        let float = self.float_ty(32);
        // Sampled Type, Dim, Depth, Arrayed, MS, Sampled, Format.
        let id = self.new_type(OP_TYPE_IMAGE, &[float, DIM_2D, 0, 0, 0, 1, 0]);
        self.ty_image = Some(id);
        id
    }

    fn sampled_image_ty(&mut self) -> u32 {
        if let Some(id) = self.ty_sampled_image {
            return id;
        }
        let image = self.image_ty();
        let id = self.new_type(OP_TYPE_SAMPLED_IMAGE, &[image]);
        self.ty_sampled_image = Some(id);
        id
    }

    fn new_type(&mut self, opcode: u32, operands: &[u32]) -> u32 {
        let id = self.fresh();
        let mut words = vec![id];
        words.extend_from_slice(operands);
        self.types.extend(inst(opcode, &words));
        id
    }

    /// A scalar literal. Widths above 32 bits take a second word
    /// (sign-extended: `Src::ConstI32` is the only literal form the IR
    /// has). The profile has no 64-bit source integers, but lowering
    /// can leave i64 magic-multiply intermediates in unoptimized MIR.
    fn constant(&mut self, ty: u32, width: u8, value: u32) -> u32 {
        if let Some(&id) = self.constants.get(&(ty, value)) {
            return id;
        }
        let id = self.fresh();
        let mut operands = vec![ty, id, value];
        if width > 32 {
            let high = if value & 0x8000_0000 != 0 { u32::MAX } else { 0 };
            operands.push(high);
        }
        self.types.extend(inst(OP_CONSTANT, &operands));
        self.constants.insert((ty, value), id);
        id
    }

    fn i32_const(&mut self, value: i32) -> u32 {
        let ty = self.int_ty(32);
        self.constant(ty, 32, value as u32)
    }

    fn f32_const(&mut self, value: f32) -> u32 {
        let ty = self.float_ty(32);
        self.constant(ty, 32, value.to_bits())
    }

    fn int_const(&mut self, bits: u8, value: i32) -> u32 {
        let ty = self.int_ty(bits);
        let mask = if bits >= 32 { u32::MAX } else { (1u32 << bits) - 1 };
        self.constant(ty, bits, value as u32 & mask)
    }

    fn composite(&mut self, ty: u32, component: u32, lanes: u8) -> u32 {
        if let Some(&id) = self.composites.get(&(ty, component)) {
            return id;
        }
        let id = self.fresh();
        let mut operands = vec![ty, id];
        operands.extend(std::iter::repeat_n(component, usize::from(lanes)));
        self.types.extend(inst(OP_CONSTANT_COMPOSITE, &operands));
        self.composites.insert((ty, component), id);
        id
    }

    fn undef(&mut self, ty: u32) -> u32 {
        if let Some(&id) = self.undefs.get(&ty) {
            return id;
        }
        let id = self.fresh();
        self.types.extend(inst(OP_UNDEF, &[ty, id]));
        self.undefs.insert(ty, id);
        id
    }

    fn glsl_set(&mut self) -> u32 {
        if self.glsl != 0 {
            return self.glsl;
        }
        let id = self.fresh();
        let mut words = vec![id];
        words.extend(string_words("GLSL.std.450"));
        self.ext_imports.extend(inst(OP_EXT_INST_IMPORT, &words));
        self.glsl = id;
        id
    }

    // -----------------------------------------------------------------
    // interface

    fn emit_interface(&mut self) -> Result<(), String> {
        let program = self.program;
        let stage = program.stage;
        let mut input_locations = Vec::new();
        for (index, leaf) in program.interface.inputs.iter().enumerate() {
            let ty = self.reg_ty(leaf.ty);
            let pointer = self.pointer_ty(STORAGE_INPUT, ty);
            let var = self.declare_variable(pointer, STORAGE_INPUT);
            let binding = input_binding(stage, index, leaf)?;
            self.bind_interface(var, &binding, &mut input_locations)?;
            self.name(var, &format!("in{index}.{}", leaf.semantic));
            self.input_vars.push(var);
        }
        let mut output_locations = Vec::new();
        for (index, leaf) in program.interface.outputs.iter().enumerate() {
            let ty = self.reg_ty(leaf.ty);
            let pointer = self.pointer_ty(STORAGE_OUTPUT, ty);
            let var = self.declare_variable(pointer, STORAGE_OUTPUT);
            let binding = output_binding(stage, index, leaf)?;
            self.bind_interface(var, &binding, &mut output_locations)?;
            self.name(var, &format!("out{index}.{}", leaf.semantic));
            self.output_vars.push(var);
        }
        Ok(())
    }

    fn bind_interface(&mut self, var: u32, binding: &Binding, locations: &mut Vec<u32>) -> Result<(), String> {
        match binding {
            Binding::Location(location) => {
                if locations.contains(location) {
                    return Err(format!("prism spirv: duplicate interface location {location}"));
                }
                locations.push(*location);
                self.decorations.extend(inst(OP_DECORATE, &[var, DECOR_LOCATION, *location]));
            }
            Binding::BuiltIn(builtin) => {
                self.decorations.extend(inst(OP_DECORATE, &[var, DECOR_BUILT_IN, *builtin]));
            }
        }
        Ok(())
    }

    /// One std140 UBO per uniform object. Members are the interface's
    /// flattened leaves in declaration order, each at its std140
    /// offset — the same layout the ISA targets see through c-registers.
    fn emit_uniforms(&mut self) -> Result<(), String> {
        let program = self.program;
        let mut binding = 0u32;
        for uniform in &program.interface.uniforms {
            let mut members = Vec::with_capacity(uniform.leaves.len());
            for leaf in &uniform.leaves {
                members.push(self.reg_ty(leaf.ty));
            }
            let struct_id = self.new_type(OP_TYPE_STRUCT, &members);
            for (member, leaf) in uniform.leaves.iter().enumerate() {
                self.decorations
                    .extend(inst(OP_MEMBER_DECORATE, &[struct_id, member as u32, DECOR_OFFSET, leaf.std140_offset]));
            }
            self.decorations.extend(inst(OP_DECORATE, &[struct_id, DECOR_BLOCK]));
            let pointer = self.pointer_ty(STORAGE_UNIFORM, struct_id);
            let var = self.declare_variable(pointer, STORAGE_UNIFORM);
            self.decorations.extend(inst(OP_DECORATE, &[var, DECOR_DESCRIPTOR_SET, 0]));
            self.decorations.extend(inst(OP_DECORATE, &[var, DECOR_BINDING, binding]));
            self.name(var, &uniform.name);
            self.uniform_vars.push(var);
            binding += 1;
        }
        Ok(())
    }

    fn emit_samplers(&mut self) -> Result<(), String> {
        let program = self.program;
        let binding_base = program.interface.uniforms.len() as u32;
        for (index, sampler) in program.interface.samplers.iter().enumerate() {
            let sampled = self.sampled_image_ty();
            let pointer = self.pointer_ty(STORAGE_UNIFORM_CONSTANT, sampled);
            let var = self.declare_variable(pointer, STORAGE_UNIFORM_CONSTANT);
            self.decorations.extend(inst(OP_DECORATE, &[var, DECOR_DESCRIPTOR_SET, 0]));
            self.decorations.extend(inst(OP_DECORATE, &[var, DECOR_BINDING, binding_base + index as u32]));
            self.name(var, &sampler.name);
            self.sampler_vars.push(var);
        }
        Ok(())
    }

    fn declare_variable(&mut self, pointer: u32, storage: u32) -> u32 {
        let id = self.fresh();
        self.globals.extend(inst(OP_VARIABLE, &[pointer, id, storage]));
        id
    }

    fn name(&mut self, id: u32, text: &str) {
        let mut operands = vec![id];
        operands.extend(string_words(text));
        self.names.extend(inst(OP_NAME, &operands));
    }

    // -----------------------------------------------------------------
    // function and structured control flow

    fn emit_function(&mut self) -> Result<(), String> {
        let program = self.program;
        let void = self.void_ty();
        let function_ty = self.function_ty();
        let function_id = self.fresh();
        self.function.extend(inst(OP_FUNCTION, &[void, function_id, 0, function_ty]));
        self.name(function_id, &program.name);

        let entry = self.new_block();
        let mut loops = Vec::new();
        let flow = self.emit_body(&program.body, entry, &mut loops)?;
        if let Flow::Next(block) = flow {
            self.put(block, OP_RETURN, &[]);
            self.blocks[block].terminated = true;
        }

        let exec_model = match program.stage {
            Stage::Vertex => EXEC_VERTEX,
            Stage::Fragment => EXEC_FRAGMENT,
        };
        let mut entry_operands = vec![exec_model, function_id];
        entry_operands.extend(string_words(&program.name));
        entry_operands.extend_from_slice(&self.input_vars);
        entry_operands.extend_from_slice(&self.output_vars);
        self.entry_points.extend(inst(OP_ENTRY_POINT, &entry_operands));
        if program.stage == Stage::Fragment {
            self.execution_modes.extend(inst(OP_EXECUTION_MODE, &[function_id, EXEC_MODE_ORIGIN_UPPER_LEFT]));
            if program.interface.outputs.iter().any(|leaf| parse_semantic(&leaf.semantic).0 == "DEPTH") {
                self.execution_modes.extend(inst(OP_EXECUTION_MODE, &[function_id, EXEC_MODE_DEPTH_REPLACING]));
            }
        }

        let blocks = core::mem::take(&mut self.blocks);
        for block in blocks {
            self.function.extend(inst(OP_LABEL, &[block.label]));
            self.function.extend(block.insts);
            if !block.terminated {
                // Only reachable when a construct's merge is unreachable
                // and the walk still returned it; keep the module valid.
                self.function.extend(inst(OP_UNREACHABLE, &[]));
            }
        }
        self.function.extend(inst(OP_FUNCTION_END, &[]));
        Ok(())
    }

    fn new_block(&mut self) -> usize {
        let label = self.fresh();
        self.new_block_with(label)
    }

    fn new_block_with(&mut self, label: u32) -> usize {
        self.blocks.push(Block {
            label,
            insts: Vec::new(),
            terminated: false,
        });
        self.blocks.len() - 1
    }

    fn put(&mut self, block: usize, opcode: u32, operands: &[u32]) {
        debug_assert!(!self.blocks[block].terminated, "instruction after a terminator");
        let words = inst(opcode, operands);
        self.blocks[block].insts.extend(words);
    }

    fn put_words(&mut self, block: usize, words: Vec<u32>) {
        debug_assert!(!self.blocks[block].terminated, "instruction after a terminator");
        self.blocks[block].insts.extend(words);
    }

    fn result_inst(&mut self, block: usize, opcode: u32, result_ty: u32, operands: &[u32]) -> u32 {
        let id = self.fresh();
        let mut words = vec![result_ty, id];
        words.extend_from_slice(operands);
        self.put_words(block, inst(opcode, &words));
        id
    }

    fn ext_inst(&mut self, block: usize, result_ty: u32, instruction: u32, operands: &[u32]) -> u32 {
        let glsl = self.glsl_set();
        let id = self.fresh();
        let mut words = vec![result_ty, id, glsl, instruction];
        words.extend_from_slice(operands);
        self.put_words(block, inst(OP_EXT_INST, &words));
        id
    }

    fn branch(&mut self, block: usize, target: u32) {
        self.put(block, OP_BRANCH, &[target]);
        self.blocks[block].terminated = true;
    }

    fn emit_body(&mut self, body: &Body, mut current: usize, loops: &mut Vec<LoopCtx>) -> Result<Flow, String> {
        for stmt in &body.stmts {
            match self.emit_stmt(stmt, current, loops)? {
                Flow::Next(next) => current = next,
                Flow::Dead => return Ok(Flow::Dead),
            }
        }
        Ok(Flow::Next(current))
    }

    fn emit_stmt(&mut self, stmt: &Stmt, current: usize, loops: &mut Vec<LoopCtx>) -> Result<Flow, String> {
        match stmt {
            Stmt::Op(op) => {
                self.emit_op(op, current)?;
                Ok(Flow::Next(current))
            }
            Stmt::Tex(tex) => {
                self.emit_tex(tex, current)?;
                Ok(Flow::Next(current))
            }
            Stmt::Setp(setp) => {
                self.emit_setp(setp, current)?;
                Ok(Flow::Next(current))
            }
            Stmt::If { pred, then, els, results } => self.emit_if(*pred, then, els, results, current, loops),
            Stmt::Loop { carried, body, results } => self.emit_loop(carried, body, results, current, loops),
            Stmt::Break(args) => self.emit_break(args, current, loops),
            Stmt::Continue(args) => self.emit_continue(args, current, loops),
            Stmt::Exit(outputs) => self.emit_exit(outputs, current),
        }
    }

    fn emit_if(&mut self, pred: VReg, then: &Body, els: &Body, results: &[(VReg, VReg, VReg)], current: usize, loops: &mut Vec<LoopCtx>) -> Result<Flow, String> {
        let pred_id = self.env_get(pred)?;
        let then_label = self.fresh();
        let else_label = self.fresh();
        let merge_label = self.fresh();

        self.put(current, OP_SELECTION_MERGE, &[merge_label, 0]);
        self.put(current, OP_BRANCH_CONDITIONAL, &[pred_id, then_label, else_label]);
        self.blocks[current].terminated = true;

        let then_block = self.new_block_with(then_label);
        let then_flow = self.emit_body(then, then_block, loops)?;
        let then_end = match then_flow {
            Flow::Next(block) => Some(block),
            Flow::Dead => None,
        };

        let else_block = self.new_block_with(else_label);
        let else_flow = self.emit_body(els, else_block, loops)?;
        let else_end = match else_flow {
            Flow::Next(block) => Some(block),
            Flow::Dead => None,
        };

        if let Some(block) = then_end {
            self.branch(block, merge_label);
        }
        if let Some(block) = else_end {
            self.branch(block, merge_label);
        }

        let merge_block = self.new_block_with(merge_label);
        match (then_end, else_end) {
            (Some(then_tail), Some(else_tail)) => {
                let then_pred = self.blocks[then_tail].label;
                let else_pred = self.blocks[else_tail].label;
                for (join, then_value, else_value) in results {
                    let ty = self.program.reg_ty(*join);
                    let ty_id = self.reg_ty(ty);
                    let then_id = self.env_get(*then_value)?;
                    let else_id = self.env_get(*else_value)?;
                    let phi = self.result_inst(merge_block, OP_PHI, ty_id, &[then_id, then_pred, else_id, else_pred]);
                    self.env.insert(*join, phi);
                }
                Ok(Flow::Next(merge_block))
            }
            (None, None) => {
                if !results.is_empty() {
                    return Err("prism spirv: an if join has an arm that never reaches it".to_string());
                }
                self.put(merge_block, OP_UNREACHABLE, &[]);
                self.blocks[merge_block].terminated = true;
                Ok(Flow::Dead)
            }
            _ => {
                if !results.is_empty() {
                    return Err("prism spirv: an if join has an arm that never reaches it".to_string());
                }
                Ok(Flow::Next(merge_block))
            }
        }
    }

    fn emit_loop(&mut self, carried: &[(VReg, VReg)], body: &Body, results: &[VReg], current: usize, loops: &mut Vec<LoopCtx>) -> Result<Flow, String> {
        let preheader_label = self.blocks[current].label;
        let header_label = self.fresh();
        let body_label = self.fresh();
        let continue_label = self.fresh();
        let merge_label = self.fresh();
        self.branch(current, header_label);

        let header_block = self.new_block_with(header_label);
        let mut phis = Vec::with_capacity(carried.len());
        for (register, _) in carried {
            let ty = self.program.reg_ty(*register);
            let phi = self.fresh();
            self.env.insert(*register, phi);
            phis.push((*register, ty, phi));
        }

        let body_block = self.new_block_with(body_label);
        loops.push(LoopCtx {
            break_label: merge_label,
            continue_label,
            carried: carried.iter().map(|(register, _)| *register).collect(),
            results: results.to_vec(),
            breaks: Vec::new(),
            continues: Vec::new(),
        });
        let flow = self.emit_body(body, body_block, loops)?;
        let mut context = loops.pop().expect("loop context");

        if let Flow::Next(block) = flow {
            let args = self.continue_values(&context)?;
            context.continues.push(ContinueSite {
                pred: self.blocks[block].label,
                args,
            });
            self.branch(block, continue_label);
        }

        // Continue block: one phi per carried register, gathering the
        // values from every `continue` site.
        let continue_block = self.new_block_with(continue_label);
        let mut continue_phis = Vec::with_capacity(phis.len());
        for (slot, (_, _, header_phi)) in phis.iter().enumerate() {
            if context.continues.is_empty() {
                continue_phis.push(*header_phi);
                continue;
            }
            let ty_id = self.reg_ty(phis[slot].1);
            let mut operands = Vec::with_capacity(context.continues.len() * 2);
            for site in &context.continues {
                operands.push(site.args[slot]);
                operands.push(site.pred);
            }
            let phi = self.result_inst(continue_block, OP_PHI, ty_id, &operands);
            continue_phis.push(phi);
        }
        self.branch(continue_block, header_label);

        // Header: the carried phis, the merge instruction, then the
        // branch into the body.
        let mut header = Vec::new();
        for (slot, (_, ty, phi)) in phis.iter().enumerate() {
            let ty_id = self.reg_ty(*ty);
            let init = carried[slot].1;
            let init_id = self.env_get(init)?;
            header.extend(inst(OP_PHI, &[ty_id, *phi, init_id, preheader_label, continue_phis[slot], continue_label]));
        }
        header.extend(inst(OP_LOOP_MERGE, &[merge_label, continue_label, 0]));
        header.extend(inst(OP_BRANCH, &[body_label]));
        self.blocks[header_block].insts = header;
        self.blocks[header_block].terminated = true;

        let merge_block = self.new_block_with(merge_label);
        if context.breaks.is_empty() {
            self.put(merge_block, OP_UNREACHABLE, &[]);
            self.blocks[merge_block].terminated = true;
            return Ok(Flow::Dead);
        }

        // Explicit exit registers first, then the carried registers that
        // stay live past the loop (their break-edge value is the header
        // phi, which dominates every break site).
        for (slot, register) in context.results.iter().enumerate() {
            let ty = self.program.reg_ty(*register);
            let ty_id = self.reg_ty(ty);
            let mut operands = Vec::with_capacity(context.breaks.len() * 2);
            for site in &context.breaks {
                operands.push(site.results[slot]);
                operands.push(site.pred);
            }
            let phi = self.result_inst(merge_block, OP_PHI, ty_id, &operands);
            self.env.insert(*register, phi);
        }
        for (slot, register) in context.carried.iter().enumerate() {
            let ty = self.program.reg_ty(*register);
            let ty_id = self.reg_ty(ty);
            let mut operands = Vec::with_capacity(context.breaks.len() * 2);
            for site in &context.breaks {
                operands.push(site.carried[slot]);
                operands.push(site.pred);
            }
            let phi = self.result_inst(merge_block, OP_PHI, ty_id, &operands);
            self.env.insert(*register, phi);
        }
        Ok(Flow::Next(merge_block))
    }

    fn continue_values(&self, context: &LoopCtx) -> Result<Vec<u32>, String> {
        context.carried.iter().map(|register| self.env_get(*register)).collect()
    }

    fn emit_break(&mut self, args: &[VReg], current: usize, loops: &mut Vec<LoopCtx>) -> Result<Flow, String> {
        let pred = self.blocks[current].label;
        let context = loops.last_mut().ok_or_else(|| "prism spirv: break outside a loop".to_string())?;
        let carried = context.carried.iter().map(|register| self.env_get(*register)).collect::<Result<Vec<_>, _>>()?;
        let results = args.iter().map(|value| self.env_get(*value)).collect::<Result<Vec<_>, _>>()?;
        context.breaks.push(BreakSite { pred, carried, results });
        let target = context.break_label;
        self.branch(current, target);
        Ok(Flow::Dead)
    }

    fn emit_continue(&mut self, args: &[VReg], current: usize, loops: &mut Vec<LoopCtx>) -> Result<Flow, String> {
        let pred = self.blocks[current].label;
        let context = loops.last_mut().ok_or_else(|| "prism spirv: continue outside a loop".to_string())?;
        let values = args.iter().map(|value| self.env_get(*value)).collect::<Result<Vec<_>, _>>()?;
        context.continues.push(ContinueSite { pred, args: values });
        let target = context.continue_label;
        self.branch(current, target);
        Ok(Flow::Dead)
    }

    fn emit_exit(&mut self, outputs: &[VReg], current: usize) -> Result<Flow, String> {
        for (index, value) in outputs.iter().enumerate() {
            let target = self.output_vars[index];
            let source = self.env_get(*value)?;
            self.put(current, OP_STORE, &[target, source]);
        }
        self.put(current, OP_RETURN, &[]);
        self.blocks[current].terminated = true;
        Ok(Flow::Dead)
    }

    // -----------------------------------------------------------------
    // operations

    fn emit_setp(&mut self, setp: &Setp, current: usize) -> Result<(), String> {
        let want = self.comparison_shape(&setp.a, &setp.b, 1)?;
        let a = self.value(&setp.a, want, current)?;
        let b = self.value(&setp.b, want, current)?;
        let compare = compare_opcode(elem_of(want), setp.code);
        let bool_ty = self.bool_ty();
        let result = self.result_inst(current, compare, bool_ty, &[a, b]);
        self.env.insert(setp.dst, result);
        Ok(())
    }

    fn emit_tex(&mut self, tex: &Tex, current: usize) -> Result<(), String> {
        let dst_ty = self.program.reg_ty(tex.dst);
        let sampled = self.sampled_image_ty();
        let var = self.sampler_vars[tex.sampler as usize];
        let image = self.result_inst(current, OP_LOAD, sampled, &[var]);

        let coord_ty = shape(Scalar::F32, 2);
        let coord = self.value(&tex.coord, coord_ty, current)?;

        let float = self.float_ty(32);
        let vec4 = self.vector_ty(float, 4);
        let (opcode, operand_mask, level) = match (self.program.stage, tex.lod) {
            (_, Lod::Explicit(level)) => (OP_IMAGE_SAMPLE_EXPLICIT_LOD, Some(IMAGE_OPERAND_LOD), self.f32_const(level)),
            (Stage::Vertex, Lod::Implicit) => (OP_IMAGE_SAMPLE_EXPLICIT_LOD, Some(IMAGE_OPERAND_LOD), self.f32_const(0.0)),
            (Stage::Fragment, Lod::Implicit) => (OP_IMAGE_SAMPLE_IMPLICIT_LOD, None, 0),
        };
        let mut operands = vec![image, coord];
        if let Some(mask) = operand_mask {
            operands.push(mask);
            operands.push(level);
        }
        let sampled_value = self.result_inst(current, opcode, vec4, &operands);

        let result = self.reshape(sampled_value, shape(Scalar::F32, 4), dst_ty, current)?;
        self.env.insert(tex.dst, result);
        Ok(())
    }

    fn emit_op(&mut self, op: &Op, current: usize) -> Result<(), String> {
        let dst_ty = self.program.reg_ty(op.dst);
        let result = self.emit_alu(&op.kind, dst_ty, &op.srcs, current)?;
        self.env.insert(op.dst, result);
        Ok(())
    }

    fn emit_alu(&mut self, kind: &Alu, dst_ty: RegTy, srcs: &[Src], current: usize) -> Result<u32, String> {
        let float = is_float(dst_ty);
        match kind {
            Alu::Mov => self.value(&srcs[0], dst_ty, current),
            Alu::Add => self.binary(dst_ty, srcs, current, if float { OP_F_ADD } else { OP_I_ADD }),
            Alu::Sub => self.binary(dst_ty, srcs, current, if float { OP_F_SUB } else { OP_I_SUB }),
            Alu::Mul => self.binary(dst_ty, srcs, current, if float { OP_F_MUL } else { OP_I_MUL }),
            Alu::Mad => {
                let a = self.value(&srcs[0], dst_ty, current)?;
                let b = self.value(&srcs[1], dst_ty, current)?;
                let c = self.value(&srcs[2], dst_ty, current)?;
                let ty = self.reg_ty(dst_ty);
                let product = self.result_inst(current, if float { OP_F_MUL } else { OP_I_MUL }, ty, &[a, b]);
                Ok(self.result_inst(current, if float { OP_F_ADD } else { OP_I_ADD }, ty, &[product, c]))
            }
            Alu::IDiv { unsigned } => {
                if *unsigned {
                    self.unsigned_binary(dst_ty, srcs, current, OP_U_DIV)
                } else {
                    self.binary(dst_ty, srcs, current, OP_S_DIV)
                }
            }
            Alu::IRem { unsigned } => {
                if *unsigned {
                    self.unsigned_binary(dst_ty, srcs, current, OP_U_MOD)
                } else {
                    self.binary(dst_ty, srcs, current, OP_S_REM)
                }
            }
            Alu::Rcp => {
                let value = self.value(&srcs[0], dst_ty, current)?;
                let ty = self.reg_ty(dst_ty);
                let one = self.splat(dst_ty, current, 1.0)?;
                Ok(self.result_inst(current, OP_F_DIV, ty, &[one, value]))
            }
            Alu::Rsq => {
                let value = self.value(&srcs[0], dst_ty, current)?;
                let ty = self.reg_ty(dst_ty);
                Ok(self.ext_inst(current, ty, GLSL_INVERSE_SQRT, &[value]))
            }
            Alu::Sqrt => {
                let value = self.value(&srcs[0], dst_ty, current)?;
                let ty = self.reg_ty(dst_ty);
                Ok(self.ext_inst(current, ty, GLSL_SQRT, &[value]))
            }
            Alu::Floor => {
                let value = self.value(&srcs[0], dst_ty, current)?;
                let ty = self.reg_ty(dst_ty);
                Ok(self.ext_inst(current, ty, GLSL_FLOOR, &[value]))
            }
            Alu::Ceil => {
                let value = self.value(&srcs[0], dst_ty, current)?;
                let ty = self.reg_ty(dst_ty);
                Ok(self.ext_inst(current, ty, GLSL_CEIL, &[value]))
            }
            Alu::Frac => {
                let value = self.value(&srcs[0], dst_ty, current)?;
                let ty = self.reg_ty(dst_ty);
                Ok(self.ext_inst(current, ty, GLSL_FRACT, &[value]))
            }
            Alu::Abs => {
                let value = self.value(&srcs[0], dst_ty, current)?;
                let ty = self.reg_ty(dst_ty);
                Ok(self.ext_inst(current, ty, if float { GLSL_FABS } else { GLSL_SABS }, &[value]))
            }
            Alu::Neg => {
                let value = self.value(&srcs[0], dst_ty, current)?;
                let ty = self.reg_ty(dst_ty);
                Ok(self.result_inst(current, if float { OP_F_NEGATE } else { OP_S_NEGATE }, ty, &[value]))
            }
            Alu::Min | Alu::Max => {
                let a = self.value(&srcs[0], dst_ty, current)?;
                let b = self.value(&srcs[1], dst_ty, current)?;
                let ty = self.reg_ty(dst_ty);
                let instruction = match (matches!(kind, Alu::Min), float) {
                    (true, true) => GLSL_FMIN,
                    (true, false) => GLSL_SMIN,
                    (false, true) => GLSL_FMAX,
                    (false, false) => GLSL_SMAX,
                };
                Ok(self.ext_inst(current, ty, instruction, &[a, b]))
            }
            Alu::Dp3 | Alu::Dp4 => {
                let width = if matches!(kind, Alu::Dp3) { 3 } else { 4 };
                let want = shape(Scalar::F32, width);
                let a = self.value(&srcs[0], want, current)?;
                let b = self.value(&srcs[1], want, current)?;
                let float = self.float_ty(32);
                Ok(self.result_inst(current, OP_DOT, float, &[a, b]))
            }
            Alu::Cmp(code) => {
                let want = self.comparison_shape(&srcs[0], &srcs[1], dst_ty.lanes())?;
                let a = self.value(&srcs[0], want, current)?;
                let b = self.value(&srcs[1], want, current)?;
                let bool_ty = match want.lanes() {
                    1 => self.bool_ty(),
                    lanes => {
                        let boolean = self.bool_ty();
                        self.vector_ty(boolean, lanes)
                    }
                };
                let compare = compare_opcode(elem_of(want), *code);
                let truth = self.result_inst(current, compare, bool_ty, &[a, b]);
                let mask_ty = self.reg_ty(shape(Scalar::i32(), want.lanes()));
                let (when_true, zero) = if want.lanes() == 1 {
                    (self.i32_const(1), self.i32_const(0))
                } else {
                    let minus_one = self.i32_const(-1);
                    let zero = self.i32_const(0);
                    let ones = self.composite(mask_ty, minus_one, want.lanes());
                    let zeros = self.composite(mask_ty, zero, want.lanes());
                    (ones, zeros)
                };
                Ok(self.result_inst(current, OP_SELECT, mask_ty, &[truth, when_true, zero]))
            }
            Alu::Zext | Alu::Sext | Alu::Trunc => {
                let source_ty = self.source_shape(&srcs[0], Scalar::i32());
                let value = self.value(&srcs[0], source_ty, current)?;
                let dst = self.reg_ty(dst_ty);
                if source_ty == dst_ty {
                    return Ok(value);
                }
                if matches!(kind, Alu::Sext) {
                    return Ok(self.result_inst(current, OP_S_CONVERT, dst, &[value]));
                }
                let source = self.as_unsigned(value, source_ty, current);
                let result_ty = self.unsigned_ty_of(dst_ty);
                let converted = self.result_inst(current, OP_U_CONVERT, result_ty, &[source]);
                Ok(self.as_signed(converted, dst_ty, current))
            }
            Alu::IToF { unsigned } => {
                let source_ty = self.source_shape(&srcs[0], Scalar::i32());
                let value = self.value(&srcs[0], source_ty, current)?;
                let dst = self.reg_ty(dst_ty);
                if *unsigned {
                    let value = self.as_unsigned(value, source_ty, current);
                    Ok(self.result_inst(current, OP_CONVERT_U_TO_F, dst, &[value]))
                } else {
                    Ok(self.result_inst(current, OP_CONVERT_S_TO_F, dst, &[value]))
                }
            }
            Alu::FToI { unsigned } => {
                let source_ty = self.source_shape(&srcs[0], Scalar::F32);
                let value = self.value(&srcs[0], source_ty, current)?;
                if *unsigned {
                    let result_ty = self.unsigned_ty_of(dst_ty);
                    let converted = self.result_inst(current, OP_CONVERT_F_TO_U, result_ty, &[value]);
                    Ok(self.as_signed(converted, dst_ty, current))
                } else {
                    let dst = self.reg_ty(dst_ty);
                    Ok(self.result_inst(current, OP_CONVERT_F_TO_S, dst, &[value]))
                }
            }
            Alu::Bitcast => {
                let source_ty = self.source_shape(&srcs[0], elem_of(dst_ty));
                let value = self.value(&srcs[0], source_ty, current)?;
                let dst = self.reg_ty(dst_ty);
                if source_ty == dst_ty {
                    return Ok(value);
                }
                Ok(self.result_inst(current, OP_BITCAST, dst, &[value]))
            }
            Alu::And => self.binary(dst_ty, srcs, current, OP_BITWISE_AND),
            Alu::Or => self.binary(dst_ty, srcs, current, OP_BITWISE_OR),
            Alu::Xor => self.binary(dst_ty, srcs, current, OP_BITWISE_XOR),
            Alu::Not => {
                let value = self.value(&srcs[0], dst_ty, current)?;
                let ty = self.reg_ty(dst_ty);
                Ok(self.result_inst(current, OP_NOT, ty, &[value]))
            }
            Alu::Shl => self.binary(dst_ty, srcs, current, OP_SHIFT_LEFT_LOGICAL),
            Alu::Shr { arithmetic } => {
                let opcode = if *arithmetic { OP_SHIFT_RIGHT_ARITHMETIC } else { OP_SHIFT_RIGHT_LOGICAL };
                self.binary(dst_ty, srcs, current, opcode)
            }
            Alu::Sel => {
                let cond_ty = shape(Scalar::i32(), 1);
                let cond = self.value(&srcs[0], cond_ty, current)?;
                let zero = self.i32_const(0);
                let bool_ty = self.bool_ty();
                let truth = self.result_inst(current, OP_I_NOT_EQUAL, bool_ty, &[cond, zero]);
                let a = self.value(&srcs[1], dst_ty, current)?;
                let b = self.value(&srcs[2], dst_ty, current)?;
                let ty = self.reg_ty(dst_ty);
                Ok(self.result_inst(current, OP_SELECT, ty, &[truth, a, b]))
            }
            Alu::Shuffle { lanes } => self.emit_shuffle(dst_ty, srcs, lanes, current),
        }
    }

    fn binary(&mut self, dst_ty: RegTy, srcs: &[Src], current: usize, opcode: u32) -> Result<u32, String> {
        let a = self.value(&srcs[0], dst_ty, current)?;
        let b = self.value(&srcs[1], dst_ty, current)?;
        let ty = self.reg_ty(dst_ty);
        Ok(self.result_inst(current, opcode, ty, &[a, b]))
    }

    /// An unsigned arithmetic op: reinterpret both operands (and the
    /// result) across the signless PrismIR boundary.
    fn unsigned_binary(&mut self, dst_ty: RegTy, srcs: &[Src], current: usize, opcode: u32) -> Result<u32, String> {
        let a = self.value(&srcs[0], dst_ty, current)?;
        let b = self.value(&srcs[1], dst_ty, current)?;
        let a = self.as_unsigned(a, dst_ty, current);
        let b = self.as_unsigned(b, dst_ty, current);
        let ty = self.unsigned_ty_of(dst_ty);
        let result = self.result_inst(current, opcode, ty, &[a, b]);
        Ok(self.as_signed(result, dst_ty, current))
    }

    fn emit_shuffle(&mut self, dst_ty: RegTy, srcs: &[Src], lanes: &[u8], current: usize) -> Result<u32, String> {
        let elem = elem_of(dst_ty);
        let a_shape = self.source_shape(&srcs[0], elem);
        let b_shape = self.source_shape(&srcs[1], elem);
        let a = self.value(&srcs[0], a_shape, current)?;
        let b = self.value(&srcs[1], b_shape, current)?;
        let a_lanes = a_shape.lanes();
        let result_ty = self.reg_ty(shape(elem, lanes.len() as u8));

        if a_lanes <= 1 {
            return Err("prism spirv: shuffle lhs must be a vector".to_string());
        }
        if lanes.len() == 1 {
            let lane = lanes[0];
            if lane < a_lanes {
                let scalar = self.scalar_ty(elem);
                return Ok(self.result_inst(current, OP_COMPOSITE_EXTRACT, scalar, &[a, u32::from(lane)]));
            }
            // The scalar second operand is already the selected value;
            // anything else is a lane of the rhs vector.
            if b_shape.lanes() == 1 {
                return Ok(b);
            }
            let scalar = self.scalar_ty(elem);
            return Ok(self.result_inst(current, OP_COMPOSITE_EXTRACT, scalar, &[b, u32::from(lane - a_lanes)]));
        }
        // A scalar second source acts as one lane: splatting it to the
        // lhs width makes the IR's indices line up (index `a_lanes`
        // selects the splat's lane 0).
        let second = if b_shape.lanes() == 1 { self.splat_value(b, a_lanes, elem, current)? } else { b };
        let indices: Vec<u32> = lanes.iter().map(|lane| u32::from(*lane)).collect();
        let mut operands = vec![a, second];
        operands.extend(indices);
        Ok(self.result_inst(current, OP_VECTOR_SHUFFLE, result_ty, &operands))
    }

    fn splat(&mut self, ty: RegTy, _current: usize, value: f32) -> Result<u32, String> {
        let scalar = match ty {
            RegTy::Scalar(Scalar::F32) => self.f32_const(value),
            RegTy::Vector { elem: Scalar::F32, lanes } => {
                let scalar = self.f32_const(value);
                let ty = self.reg_ty(ty);
                self.composite(ty, scalar, lanes)
            }
            _ => return Err("prism spirv: float splat of a non-float".to_string()),
        };
        Ok(scalar)
    }

    fn splat_value(&mut self, value: u32, lanes: u8, elem: Scalar, current: usize) -> Result<u32, String> {
        let ty = self.reg_ty(shape(elem, lanes));
        let constituents = vec![value; usize::from(lanes)];
        Ok(self.result_inst(current, OP_COMPOSITE_CONSTRUCT, ty, &constituents))
    }

    // -----------------------------------------------------------------
    // operands

    fn env_get(&self, register: VReg) -> Result<u32, String> {
        self.env
            .get(&register)
            .copied()
            .ok_or_else(|| format!("prism spirv: register %{register} read before its definition"))
    }

    /// The natural type of a value-producing source, before any
    /// swizzle. Constants and `undef` have none (they adapt to the
    /// consumer).
    fn natural_ty(&self, src: &Src) -> Option<RegTy> {
        match src {
            Src::VReg { v, .. } => Some(self.program.reg_ty(*v)),
            Src::Input { input, .. } => self.program.interface.inputs.get(*input as usize).map(|leaf| leaf.ty),
            Src::Uniform { object, reg, rel, swizzle, .. } => {
                if rel.is_some() {
                    return self.uniform_base_ty(*object, *reg).ok();
                }
                self.uniform_ref(*object, *reg, swizzle.as_ref()).ok().map(|uniform| uniform.ty)
            }
            Src::ConstF32(_) | Src::ConstI32(_) | Src::Undef => None,
        }
    }

    fn source_shape(&self, src: &Src, hint: Scalar) -> RegTy {
        let base = self.natural_ty(src);
        // Constants keep their own kind here: conversions and bitcasts
        // read the source as written, not as the consumer wishes.
        let elem = match &base {
            Some(ty) => elem_of(*ty),
            None => match src {
                Src::ConstF32(_) => Scalar::F32,
                Src::ConstI32(_) => Scalar::i32(),
                _ => hint,
            },
        };
        let lanes = match swizzle_of(src) {
            Some(swizzle) => swizzle.len() as u8,
            None => base.map(RegTy::lanes).unwrap_or(1),
        };
        shape(elem, lanes)
    }

    fn comparison_shape(&self, a: &Src, b: &Src, lanes: u8) -> Result<RegTy, String> {
        let elem = self.natural_ty(a).or_else(|| self.natural_ty(b)).map(elem_of).unwrap_or_else(|| {
            if matches!(a, Src::ConstF32(_)) || matches!(b, Src::ConstF32(_)) {
                Scalar::F32
            } else {
                Scalar::i32()
            }
        });
        Ok(shape(elem, lanes))
    }

    fn value(&mut self, src: &Src, want: RegTy, current: usize) -> Result<u32, String> {
        if matches!(want, RegTy::Pred) {
            return match src {
                Src::VReg { v, swizzle: None, negate: false } => self.env_get(*v),
                _ => Err("prism spirv: non-register predicate".to_string()),
            };
        }
        let want_elem = elem_of(want);

        let (mut id, base_ty, consumed_swizzle) = match src {
            Src::VReg { v, .. } => {
                let ty = self.program.reg_ty(*v);
                (self.env_get(*v)?, ty, false)
            }
            Src::Input { input, .. } => {
                let leaf = &self.program.interface.inputs[*input as usize];
                let ty = leaf.ty;
                let ty_id = self.reg_ty(ty);
                let var = self.input_vars[*input as usize];
                (self.result_inst(current, OP_LOAD, ty_id, &[var]), ty, false)
            }
            Src::Uniform { object, reg, rel, .. } => {
                let (id, ty, consumed) = self.load_uniform(*object, *reg, swizzle_of(src), *rel, current)?;
                (id, ty, consumed)
            }
            Src::ConstF32(value) => {
                let id = match want_elem {
                    Scalar::F32 => self.f32_const(*value),
                    Scalar::Int { bits } => self.int_const(bits, *value as i32),
                };
                return self.coerce(id, shape(want_elem, 1), want, current);
            }
            Src::ConstI32(value) => {
                let id = match want_elem {
                    Scalar::F32 => self.f32_const(*value as f32),
                    Scalar::Int { bits } => self.int_const(bits, *value),
                };
                return self.coerce(id, shape(want_elem, 1), want, current);
            }
            Src::Undef => {
                let ty = self.reg_ty(want);
                let id = self.undef(ty);
                return Ok(id);
            }
        };

        if matches!(base_ty, RegTy::Pred) {
            return Err("prism spirv: a predicate used as a value".to_string());
        }
        let base_elem = elem_of(base_ty);
        let mut lanes = base_ty.lanes();

        if !consumed_swizzle && let Some(swizzle) = swizzle_of(src) {
            id = self.apply_swizzle(id, base_elem, base_ty.lanes(), swizzle, current)?;
            lanes = swizzle.len() as u8;
        }

        if base_elem != want_elem {
            return Err(format!("prism spirv: operand of type {base_ty:?} used where {want:?} is expected"));
        }

        let negate = matches!(src, Src::VReg { negate: true, .. } | Src::Input { negate: true, .. } | Src::Uniform { negate: true, .. });
        if negate {
            let opcode = if matches!(base_elem, Scalar::F32) { OP_F_NEGATE } else { OP_S_NEGATE };
            let ty = self.reg_ty(shape(base_elem, lanes));
            id = self.result_inst(current, opcode, ty, &[id]);
        }

        self.coerce(id, shape(base_elem, lanes), want, current)
    }

    /// Apply a source swizzle, producing the swizzled value.
    fn apply_swizzle(&mut self, id: u32, elem: Scalar, base_lanes: u8, swizzle: &Swizzle, current: usize) -> Result<u32, String> {
        if swizzle.len() == 1 {
            let lane = swizzle[0];
            if lane >= base_lanes {
                return Err("prism spirv: swizzle lane out of range".to_string());
            }
            if base_lanes == 1 {
                return Ok(id);
            }
            let scalar = self.scalar_ty(elem);
            return Ok(self.result_inst(current, OP_COMPOSITE_EXTRACT, scalar, &[id, u32::from(lane)]));
        }
        if swizzle.len() as u8 == base_lanes && swizzle.iter().enumerate().all(|(index, lane)| *lane as usize == index) {
            return Ok(id);
        }
        let result = self.reg_ty(shape(elem, swizzle.len() as u8));
        let mut operands = vec![id, id];
        operands.extend(swizzle.iter().map(|lane| u32::from(*lane)));
        Ok(self.result_inst(current, OP_VECTOR_SHUFFLE, result, &operands))
    }

    /// Coerce a value's lane count to the consumer's shape. Scalars
    /// splat, wider vectors narrow, matching `mov`'s splat rule.
    fn coerce(&mut self, id: u32, current: RegTy, want: RegTy, block: usize) -> Result<u32, String> {
        let lanes = current.lanes();
        let want_lanes = want.lanes();
        if lanes == want_lanes {
            return Ok(id);
        }
        let elem = elem_of(current);
        if lanes == 1 && want_lanes > 1 {
            let ty = self.reg_ty(shape(elem, want_lanes));
            let mut operands = Vec::with_capacity(usize::from(want_lanes));
            operands.resize(usize::from(want_lanes), id);
            return Ok(self.result_inst(block, OP_COMPOSITE_CONSTRUCT, ty, &operands));
        }
        if lanes > want_lanes {
            if want_lanes == 1 {
                let scalar = self.scalar_ty(elem);
                return Ok(self.result_inst(block, OP_COMPOSITE_EXTRACT, scalar, &[id, 0]));
            }
            let ty = self.reg_ty(shape(elem, want_lanes));
            let mut operands = vec![id, id];
            operands.extend(0..u32::from(want_lanes));
            return Ok(self.result_inst(block, OP_VECTOR_SHUFFLE, ty, &operands));
        }
        Err(format!("prism spirv: cannot widen {lanes} lanes to {want_lanes}"))
    }

    fn reshape(&mut self, id: u32, current: RegTy, want: RegTy, block: usize) -> Result<u32, String> {
        self.coerce(id, current, want, block)
    }

    // -----------------------------------------------------------------
    // uniforms

    fn uniform_ref(&self, object: u32, reg: u8, swizzle: Option<&Swizzle>) -> Result<UniformRef, String> {
        let uniform = self
            .program
            .interface
            .uniforms
            .get(object as usize)
            .ok_or_else(|| format!("prism spirv: uniform u{object} is not declared"))?;
        if let Some(swizzle) = swizzle
            && swizzle.len() == 1
            && let Some(member) = uniform.leaves.iter().position(|leaf| leaf.creg == reg && leaf.lane == swizzle[0] && leaf.ty.lanes() == 1)
        {
            return Ok(UniformRef {
                member,
                ty: uniform.leaves[member].ty,
                consumed_swizzle: true,
            });
        }
        let member = uniform
            .leaves
            .iter()
            .position(|leaf| leaf.creg == reg && leaf.lane == 0)
            .ok_or_else(|| format!("prism spirv: uniform u{object} does not occupy c{reg}"))?;
        Ok(UniformRef {
            member,
            ty: uniform.leaves[member].ty,
            consumed_swizzle: false,
        })
    }

    fn load_uniform(&mut self, object: u32, reg: u8, swizzle: Option<&Swizzle>, rel: Option<VReg>, current: usize) -> Result<(u32, RegTy, bool), String> {
        if let Some(index) = rel {
            let ty = self.uniform_base_ty(object, reg)?;
            let value = self.load_uniform_indexed(object, reg, index, current)?;
            return Ok((value, ty, false));
        }
        let reference = self.uniform_ref(object, reg, swizzle)?;
        let ty_id = self.reg_ty(reference.ty);
        let pointer = self.pointer_ty(STORAGE_UNIFORM, ty_id);
        let member = self.i32_const(reference.member as i32);
        let var = self.uniform_vars[object as usize];
        let address = self.result_inst(current, OP_ACCESS_CHAIN, pointer, &[var, member]);
        let value = self.result_inst(current, OP_LOAD, ty_id, &[address]);
        Ok((value, reference.ty, reference.consumed_swizzle))
    }

    fn uniform_base_ty(&self, object: u32, reg: u8) -> Result<RegTy, String> {
        let uniform = self
            .program
            .interface
            .uniforms
            .get(object as usize)
            .ok_or_else(|| format!("prism spirv: uniform u{object} is not declared"))?;
        uniform
            .leaves
            .iter()
            .find(|leaf| leaf.creg == reg && leaf.ty.lanes() > 1)
            .map(|leaf| leaf.ty)
            .ok_or_else(|| format!("prism spirv: dynamic index into non-array uniform u{object}"))
    }

    /// Dynamic index into an array of vectors: the flat UBO keeps one
    /// member per element, so select from them. Uniform arrays are
    /// small and this avoids inventing an array type from flattened
    /// leaves.
    fn load_uniform_indexed(&mut self, object: u32, reg: u8, index: VReg, current: usize) -> Result<u32, String> {
        let uniform = self.program.interface.uniforms[object as usize].clone();
        let base = uniform
            .leaves
            .iter()
            .find(|leaf| leaf.creg == reg && leaf.ty.lanes() > 1)
            .ok_or_else(|| format!("prism spirv: dynamic index into non-array uniform u{object}"))?;
        let mut path = base.path.clone();
        let last = path.pop().ok_or_else(|| "prism spirv: empty uniform path".to_string())?;
        let mut elements: Vec<(u32, usize, RegTy)> = uniform
            .leaves
            .iter()
            .enumerate()
            .filter(|(_, leaf)| leaf.ty == base.ty && leaf.path.len() == path.len() + 1 && leaf.path.starts_with(&path))
            .map(|(member, leaf)| (leaf.path[path.len()], member, leaf.ty))
            .collect();
        if elements.is_empty() {
            elements.push((last, uniform.leaves.iter().position(|leaf| leaf.creg == reg).unwrap_or(0), base.ty));
        }
        elements.sort_by_key(|(index, _, _)| *index);
        elements.dedup_by_key(|(index, _, _)| *index);

        let index_value = self.value(
            &Src::VReg {
                v: index,
                swizzle: None,
                negate: false,
            },
            shape(Scalar::i32(), 1),
            current,
        )?;
        let ty = base.ty;
        let ty_id = self.reg_ty(ty);
        let pointer = self.pointer_ty(STORAGE_UNIFORM, ty_id);
        let var = self.uniform_vars[object as usize];
        let mut accumulator = None;
        for (element, member, _) in elements.iter().rev() {
            let member_id = self.i32_const(*member as i32);
            let address = self.result_inst(current, OP_ACCESS_CHAIN, pointer, &[var, member_id]);
            let value = self.result_inst(current, OP_LOAD, ty_id, &[address]);
            accumulator = Some(match accumulator {
                None => value,
                Some(other) => {
                    let index_const = self.i32_const(*element as i32);
                    let bool_ty = self.bool_ty();
                    let equal = self.result_inst(current, OP_I_EQUAL, bool_ty, &[index_value, index_const]);
                    self.result_inst(current, OP_SELECT, ty_id, &[equal, value, other])
                }
            });
        }
        accumulator.ok_or_else(|| "prism spirv: empty uniform array".to_string())
    }
}

// ---------------------------------------------------------------------
// interface bindings

enum Binding {
    Location(u32),
    BuiltIn(u32),
}

fn parse_semantic(semantic: &str) -> (String, u32) {
    let trimmed = semantic.trim();
    let split = trimmed.trim_end_matches(|c: char| c.is_ascii_digit()).len();
    let (name, digits) = trimmed.split_at(split);
    (name.to_ascii_uppercase(), digits.parse().unwrap_or(0))
}

fn require_vec4(leaf: &InterfaceLeaf, what: &str) -> Result<(), String> {
    if !matches!(leaf.ty, RegTy::Vector { elem: Scalar::F32, lanes: 4 }) {
        return Err(format!("prism spirv: {what} must be a float4"));
    }
    Ok(())
}

fn varying_location(semantic: &str) -> Result<u32, String> {
    let (name, index) = parse_semantic(semantic);
    let location = match name.as_str() {
        "TEXCOORD" if index < 8 => index,
        "COLOR" if index < 8 => 8 + index,
        "NORMAL" => 16,
        "TANGENT" => 17,
        "BINORMAL" => 18,
        "BLENDWEIGHT" => 19,
        "BLENDINDICES" => 20,
        "PSIZE" => 21,
        "FOG" => 22,
        "DEPTH" => 23,
        _ => {
            return Err(format!(
                "prism spirv: unsupported varying semantic '{semantic}' (known: TEXCOORDn, COLORn, NORMAL, TANGENT, BINORMAL, BLENDWEIGHT, BLENDINDICES, PSIZE, FOG, DEPTH)"
            ));
        }
    };
    Ok(location)
}

fn input_binding(stage: Stage, index: usize, leaf: &InterfaceLeaf) -> Result<Binding, String> {
    let (name, _) = parse_semantic(&leaf.semantic);
    match stage {
        // Vertex attributes are laid out by declaration order: the
        // host's input layout is order-based, as in HLSL.
        Stage::Vertex => Ok(Binding::Location(index as u32)),
        Stage::Fragment => match name.as_str() {
            "POSITION" | "VPOS" => {
                require_vec4(leaf, "fragment input POSITION")?;
                Ok(Binding::BuiltIn(BUILTIN_FRAG_COORD))
            }
            "SV_POSITION" => {
                require_vec4(leaf, "fragment input SV_POSITION")?;
                Ok(Binding::BuiltIn(BUILTIN_FRAG_COORD))
            }
            _ => Ok(Binding::Location(varying_location(&leaf.semantic)?)),
        },
    }
}

fn output_binding(stage: Stage, _index: usize, leaf: &InterfaceLeaf) -> Result<Binding, String> {
    let (name, index) = parse_semantic(&leaf.semantic);
    match stage {
        Stage::Vertex => match name.as_str() {
            "POSITION" | "SV_POSITION" => {
                require_vec4(leaf, "vertex output POSITION")?;
                Ok(Binding::BuiltIn(BUILTIN_POSITION))
            }
            _ => Ok(Binding::Location(varying_location(&leaf.semantic)?)),
        },
        Stage::Fragment => match name.as_str() {
            "COLOR" if index < 8 => Ok(Binding::Location(index)),
            "SV_TARGET" if index < 8 => Ok(Binding::Location(index)),
            "DEPTH" if matches!(leaf.ty, RegTy::Scalar(Scalar::F32)) => Ok(Binding::BuiltIn(BUILTIN_FRAG_DEPTH)),
            _ => Err(format!("prism spirv: fragment output semantic '{}' is not COLORn or DEPTH", leaf.semantic)),
        },
    }
}

// ---------------------------------------------------------------------
// comparisons

fn compare_opcode(elem: Scalar, code: CmpCode) -> u32 {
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

// ---------------------------------------------------------------------
// structural self-check

/// The in-tree stand-in for `spirv-val`: the word stream must be
/// well-formed, its ids in range, and its sections present. When the
/// real validator is installed the tests diff against it.
fn check_module(words: &[u32]) -> Result<(), String> {
    if words.len() < 5 {
        return Err("prism spirv: module shorter than its header".to_string());
    }
    if words[0] != MAGIC {
        return Err("prism spirv: bad magic".to_string());
    }
    if words[4] != SCHEMA {
        return Err("prism spirv: bad schema".to_string());
    }
    let bound = words[3];
    let mut position = 5;
    let mut saw_capability = false;
    let mut saw_memory_model = false;
    let mut saw_entry_point = false;
    let mut last_opcode = 0;
    while position < words.len() {
        let word = words[position];
        let word_count = (word >> 16) as usize;
        let opcode = word & 0xffff;
        if word_count == 0 {
            return Err(format!("prism spirv: zero word count at word {position}"));
        }
        if position + word_count > words.len() {
            return Err(format!("prism spirv: instruction at word {position} overruns the module"));
        }
        match opcode {
            OP_CAPABILITY => {
                if word_count >= 2 && words[position + 1] == CAP_SHADER {
                    saw_capability = true;
                }
            }
            OP_MEMORY_MODEL => saw_memory_model = true,
            OP_ENTRY_POINT => {
                saw_entry_point = true;
                if word_count < 3 || words[position + 2] >= bound {
                    return Err("prism spirv: malformed entry point".to_string());
                }
            }
            OP_NAME | OP_DECORATE | OP_MEMBER_DECORATE | OP_LABEL => {
                if word_count < 2 || words[position + 1] >= bound {
                    return Err(format!("prism spirv: id out of range at word {position}"));
                }
            }
            OP_VARIABLE | OP_PHI => {
                if word_count < 3 || words[position + 1] >= bound || words[position + 2] >= bound {
                    return Err(format!("prism spirv: malformed id-bearing instruction at word {position}"));
                }
            }
            _ => {}
        }
        last_opcode = opcode;
        position += word_count;
    }
    if position != words.len() {
        return Err("prism spirv: trailing bytes".to_string());
    }
    if !saw_capability {
        return Err("prism spirv: no capability".to_string());
    }
    if !saw_memory_model {
        return Err("prism spirv: no memory model".to_string());
    }
    if !saw_entry_point {
        return Err("prism spirv: no entry point".to_string());
    }
    if last_opcode != OP_FUNCTION_END {
        return Err("prism spirv: module does not end with OpFunctionEnd".to_string());
    }
    Ok(())
}
