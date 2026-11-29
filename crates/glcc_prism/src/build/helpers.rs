//! Small mappings shared by the structurizer and the instruction
//! lowering: the real entry block, aggregate leaf counts, MIR register
//! types, and comparison codes.

use glcc_mir::ir::{Block, FcmpPred, Function, IcmpPred, Terminator};

use crate::ir::{CmpCode, RegTy, Scalar};

/// The real entry block, past any prep-inserted shim (`br` into the
/// real entry with the signature parameters as edge args).
pub(super) fn real_entry(func: &Function) -> Block {
    let mut block = func.entry;
    loop {
        if !func.blocks[block].params.is_empty() {
            return block;
        }
        match &func.blocks[block].term {
            Some(Terminator::Br { dest, .. }) => block = *dest,
            _ => return block,
        }
    }
}
pub(super) fn agg_leaf_count(ty: &glcc_mir::Ty) -> usize {
    match ty {
        glcc_mir::Ty::Struct { fields, .. } => fields.iter().map(agg_leaf_count).sum(),
        glcc_mir::Ty::Array { elem, len } => agg_leaf_count(elem) * *len as usize,
        _ => 1,
    }
}

pub(super) fn mir_reg_ty(ty: &glcc_mir::Ty) -> RegTy {
    match ty {
        glcc_mir::Ty::Bool => RegTy::Scalar(Scalar::i32()),
        glcc_mir::Ty::Int { bits } => RegTy::Scalar(Scalar::Int { bits: *bits as u8 }),
        glcc_mir::Ty::Float(glcc_mir::ty::FloatKind::F32) => RegTy::Scalar(Scalar::F32),
        glcc_mir::Ty::Vector { elem, lanes } => RegTy::Vector {
            elem: match &**elem {
                glcc_mir::Ty::Float(glcc_mir::ty::FloatKind::F32) => Scalar::F32,
                glcc_mir::Ty::Int { bits } => Scalar::Int { bits: *bits as u8 },
                other => panic!("prism vector lane type {other:?}"),
            },
            lanes: *lanes as u8,
        },
        other => panic!("prism value type {other:?} is not a scalar or vector"),
    }
}

pub(super) fn icmp_code(pred: IcmpPred) -> CmpCode {
    match pred {
        IcmpPred::Eq => CmpCode::Eq,
        IcmpPred::Ne => CmpCode::Ne,
        IcmpPred::Slt | IcmpPred::Ult => CmpCode::Lt,
        IcmpPred::Sle | IcmpPred::Ule => CmpCode::Le,
        IcmpPred::Sgt | IcmpPred::Ugt => CmpCode::Gt,
        IcmpPred::Sge | IcmpPred::Uge => CmpCode::Ge,
    }
}

pub(super) fn fcmp_code(pred: FcmpPred) -> CmpCode {
    match pred {
        FcmpPred::Eq => CmpCode::Eq,
        FcmpPred::Ne => CmpCode::Ne,
        FcmpPred::Lt => CmpCode::Lt,
        FcmpPred::Le => CmpCode::Le,
        FcmpPred::Gt => CmpCode::Gt,
        FcmpPred::Ge => CmpCode::Ge,
        FcmpPred::Uno | FcmpPred::Ord => CmpCode::Eq,
    }
}
