//! Register shapes and the SPIR-V type/constant cache.
//!
//! PrismIR registers are width-typed; this module maps them to the
//! SPIR-V scalar/vector/pointer types and interns literals, composites,
//! and `OpUndef` values so each appears once in the type section.

use crate::ir::{RegTy, Scalar, Src, Swizzle};

use super::Builder;
use super::inst;
use super::opcodes::*;

/// A scalar-or-vector shape (the bit of `RegTy` operations care about).
pub(super) fn shape(elem: Scalar, lanes: u8) -> RegTy {
    if lanes <= 1 { RegTy::Scalar(elem) } else { RegTy::Vector { elem, lanes } }
}

pub(super) fn elem_of(ty: RegTy) -> Scalar {
    match ty {
        RegTy::Scalar(elem) => elem,
        RegTy::Vector { elem, .. } => elem,
        RegTy::Pred => Scalar::i32(),
    }
}

pub(super) fn is_float(ty: RegTy) -> bool {
    matches!(elem_of(ty), Scalar::F32)
}

pub(super) fn swizzle_of(src: &Src) -> Option<&Swizzle> {
    match src {
        Src::VReg { swizzle, .. } | Src::Input { swizzle, .. } | Src::Uniform { swizzle, .. } => swizzle.as_ref(),
        _ => None,
    }
}

impl Builder<'_> {
    pub(super) fn void_ty(&mut self) -> u32 {
        if let Some(id) = self.ty_void {
            return id;
        }
        let id = self.new_type(OP_TYPE_VOID, &[]);
        self.ty_void = Some(id);
        id
    }

    pub(super) fn bool_ty(&mut self) -> u32 {
        if let Some(id) = self.ty_bool {
            return id;
        }
        let id = self.new_type(OP_TYPE_BOOL, &[]);
        self.ty_bool = Some(id);
        id
    }

    pub(super) fn int_ty(&mut self, bits: u8) -> u32 {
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
    pub(super) fn uint_ty(&mut self, bits: u8) -> u32 {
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

    pub(super) fn float_ty(&mut self, bits: u8) -> u32 {
        if let Some(&id) = self.ty_float.get(&bits) {
            return id;
        }
        let id = self.new_type(OP_TYPE_FLOAT, &[u32::from(bits)]);
        self.ty_float.insert(bits, id);
        id
    }

    pub(super) fn scalar_ty(&mut self, scalar: Scalar) -> u32 {
        match scalar {
            Scalar::F32 => self.float_ty(32),
            Scalar::Int { bits } => self.int_ty(bits),
        }
    }

    pub(super) fn vector_ty(&mut self, component: u32, lanes: u8) -> u32 {
        if let Some(&id) = self.ty_vector.get(&(component, lanes)) {
            return id;
        }
        let id = self.new_type(OP_TYPE_VECTOR, &[component, u32::from(lanes)]);
        self.ty_vector.insert((component, lanes), id);
        id
    }

    /// The SPIR-V type of one PrismIR register type.
    pub(super) fn reg_ty(&mut self, ty: RegTy) -> u32 {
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
    pub(super) fn unsigned_ty_of(&mut self, ty: RegTy) -> u32 {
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

    pub(super) fn as_unsigned(&mut self, value: u32, ty: RegTy, block: usize) -> u32 {
        let target = self.unsigned_ty_of(ty);
        if target == self.reg_ty(ty) {
            return value;
        }
        self.result_inst(block, OP_BITCAST, target, &[value])
    }

    pub(super) fn as_signed(&mut self, value: u32, ty: RegTy, block: usize) -> u32 {
        let target = self.reg_ty(ty);
        self.result_inst(block, OP_BITCAST, target, &[value])
    }

    pub(super) fn pointer_ty(&mut self, storage: u32, pointee: u32) -> u32 {
        if let Some(&id) = self.ty_pointer.get(&(storage, pointee)) {
            return id;
        }
        let id = self.new_type(OP_TYPE_POINTER, &[storage, pointee]);
        self.ty_pointer.insert((storage, pointee), id);
        id
    }

    pub(super) fn function_ty(&mut self) -> u32 {
        if let Some(id) = self.ty_function {
            return id;
        }
        let void = self.void_ty();
        let id = self.new_type(OP_TYPE_FUNCTION, &[void]);
        self.ty_function = Some(id);
        id
    }

    pub(super) fn image_ty(&mut self) -> u32 {
        if let Some(id) = self.ty_image {
            return id;
        }
        let float = self.float_ty(32);
        // Sampled Type, Dim, Depth, Arrayed, MS, Sampled, Format.
        let id = self.new_type(OP_TYPE_IMAGE, &[float, DIM_2D, 0, 0, 0, 1, 0]);
        self.ty_image = Some(id);
        id
    }

    pub(super) fn sampled_image_ty(&mut self) -> u32 {
        if let Some(id) = self.ty_sampled_image {
            return id;
        }
        let image = self.image_ty();
        let id = self.new_type(OP_TYPE_SAMPLED_IMAGE, &[image]);
        self.ty_sampled_image = Some(id);
        id
    }

    pub(super) fn new_type(&mut self, opcode: u32, operands: &[u32]) -> u32 {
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
    pub(super) fn constant(&mut self, ty: u32, width: u8, value: u32) -> u32 {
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

    pub(super) fn i32_const(&mut self, value: i32) -> u32 {
        let ty = self.int_ty(32);
        self.constant(ty, 32, value as u32)
    }

    pub(super) fn f32_const(&mut self, value: f32) -> u32 {
        let ty = self.float_ty(32);
        self.constant(ty, 32, value.to_bits())
    }

    pub(super) fn int_const(&mut self, bits: u8, value: i32) -> u32 {
        let ty = self.int_ty(bits);
        let mask = if bits >= 32 { u32::MAX } else { (1u32 << bits) - 1 };
        self.constant(ty, bits, value as u32 & mask)
    }

    pub(super) fn composite(&mut self, ty: u32, component: u32, lanes: u8) -> u32 {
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

    pub(super) fn undef(&mut self, ty: u32) -> u32 {
        if let Some(&id) = self.undefs.get(&ty) {
            return id;
        }
        let id = self.fresh();
        self.types.extend(inst(OP_UNDEF, &[ty, id]));
        self.undefs.insert(ty, id);
        id
    }
}
