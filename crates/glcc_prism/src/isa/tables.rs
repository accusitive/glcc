//! The ISA's textual tables: register-type names, ALU mnemonics, and
//! lane characters.
//!
//! The printer and parser both read these, so every name has one
//! spelling. Types outside the canonical set (a non-32-bit integer or
//! an impossible lane count) normalize to their nearest legal shape,
//! matching the register-type invariant PrismIR construction maintains.

use crate::ir::{Alu, RegTy, Scalar};

pub(crate) const TYPES: &[(&str, RegTy)] = &[
    ("float", RegTy::Scalar(Scalar::F32)),
    ("i8", RegTy::Scalar(Scalar::Int { bits: 8 })),
    ("i16", RegTy::Scalar(Scalar::Int { bits: 16 })),
    ("i32", RegTy::Scalar(Scalar::i32())),
    ("pred", RegTy::Pred),
    ("float2", RegTy::Vector { elem: Scalar::F32, lanes: 2 }),
    ("float3", RegTy::Vector { elem: Scalar::F32, lanes: 3 }),
    ("float4", RegTy::Vector { elem: Scalar::F32, lanes: 4 }),
    (
        "i8x2",
        RegTy::Vector {
            elem: Scalar::Int { bits: 8 },
            lanes: 2,
        },
    ),
    (
        "i8x3",
        RegTy::Vector {
            elem: Scalar::Int { bits: 8 },
            lanes: 3,
        },
    ),
    (
        "i8x4",
        RegTy::Vector {
            elem: Scalar::Int { bits: 8 },
            lanes: 4,
        },
    ),
    (
        "i16x2",
        RegTy::Vector {
            elem: Scalar::Int { bits: 16 },
            lanes: 2,
        },
    ),
    (
        "i16x3",
        RegTy::Vector {
            elem: Scalar::Int { bits: 16 },
            lanes: 3,
        },
    ),
    (
        "i16x4",
        RegTy::Vector {
            elem: Scalar::Int { bits: 16 },
            lanes: 4,
        },
    ),
    ("i32x2", RegTy::Vector { elem: Scalar::i32(), lanes: 2 }),
    ("i32x3", RegTy::Vector { elem: Scalar::i32(), lanes: 3 }),
    ("i32x4", RegTy::Vector { elem: Scalar::i32(), lanes: 4 }),
];

/// Map a register type to its nearest printable shape.
fn canonical(ty: RegTy) -> RegTy {
    fn canonical_scalar(elem: Scalar) -> Scalar {
        match elem {
            Scalar::F32 => Scalar::F32,
            Scalar::Int { bits: 8 } => Scalar::Int { bits: 8 },
            Scalar::Int { bits: 16 } => Scalar::Int { bits: 16 },
            Scalar::Int { .. } => Scalar::i32(),
        }
    }
    match ty {
        RegTy::Scalar(elem) => RegTy::Scalar(canonical_scalar(elem)),
        RegTy::Vector { elem, lanes } => RegTy::Vector {
            elem: canonical_scalar(elem),
            lanes: if matches!(lanes, 2 | 3) { lanes } else { 4 },
        },
        RegTy::Pred => RegTy::Pred,
    }
}

/// The textual name of a register type.
pub(crate) fn ty_text(ty: &RegTy) -> &'static str {
    let ty = canonical(*ty);
    TYPES
        .iter()
        .find(|(_, candidate)| *candidate == ty)
        .map(|(name, _)| *name)
        .expect("every canonical register type has a name")
}

/// Parse a textual register type.
pub(crate) fn ty_from_text(text: &str) -> Option<RegTy> {
    TYPES.iter().find(|(name, _)| *name == text).map(|(_, ty)| *ty)
}

/// Mnemonics for the fixed ALU forms. `cmp.<code>` and `shuffle` carry
/// per-instruction data and are handled by the printer and parser.
pub(crate) const ALU_NAMES: &[(&str, Alu)] = &[
    ("mov", Alu::Mov),
    ("add", Alu::Add),
    ("sub", Alu::Sub),
    ("mul", Alu::Mul),
    ("mad", Alu::Mad),
    ("sdiv", Alu::IDiv { unsigned: false }),
    ("udiv", Alu::IDiv { unsigned: true }),
    ("srem", Alu::IRem { unsigned: false }),
    ("urem", Alu::IRem { unsigned: true }),
    ("rcp", Alu::Rcp),
    ("rsq", Alu::Rsq),
    ("sqrt", Alu::Sqrt),
    ("floor", Alu::Floor),
    ("ceil", Alu::Ceil),
    ("frc", Alu::Frac),
    ("abs", Alu::Abs),
    ("neg", Alu::Neg),
    ("min", Alu::Min),
    ("max", Alu::Max),
    ("dp3", Alu::Dp3),
    ("dp4", Alu::Dp4),
    ("zext", Alu::Zext),
    ("sext", Alu::Sext),
    ("trunc", Alu::Trunc),
    ("sitof", Alu::IToF { unsigned: false }),
    ("uitof", Alu::IToF { unsigned: true }),
    ("ftosi", Alu::FToI { unsigned: false }),
    ("ftoui", Alu::FToI { unsigned: true }),
    ("bitcast", Alu::Bitcast),
    ("and", Alu::And),
    ("or", Alu::Or),
    ("xor", Alu::Xor),
    ("not", Alu::Not),
    ("shl", Alu::Shl),
    ("lshr", Alu::Shr { arithmetic: false }),
    ("ashr", Alu::Shr { arithmetic: true }),
    ("sel", Alu::Sel),
];

/// A parsed ALU mnemonic. `shuffle` needs its lane list, which the
/// parser reads after the operands.
pub(crate) enum AluForm {
    Fixed(Alu),
    Shuffle,
}

/// The mnemonic of a fixed ALU form.
pub(crate) fn alu_name(kind: &Alu) -> Option<&'static str> {
    ALU_NAMES.iter().find(|(_, candidate)| *candidate == *kind).map(|(name, _)| *name)
}

/// Parse a fixed ALU mnemonic (or `shuffle`).
pub(crate) fn alu_from_text(text: &str) -> Option<AluForm> {
    if text == "shuffle" {
        return Some(AluForm::Shuffle);
    }
    ALU_NAMES.iter().find(|(name, _)| *name == text).map(|(_, kind)| AluForm::Fixed(kind.clone()))
}

const LANE_CHARS: [char; 4] = ['x', 'y', 'z', 'w'];

pub(crate) fn lane_char(lane: u8) -> char {
    LANE_CHARS[usize::from(lane).min(3)]
}

pub(crate) fn lane_from_char(c: char) -> Option<u8> {
    LANE_CHARS.iter().position(|&lane| lane == c).map(|lane| lane as u8)
}
