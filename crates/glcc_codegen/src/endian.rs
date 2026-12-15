//! Byte-order fixups for pre-built constant images.
//!
//! Lowering builds `Const::Bytes` images in little-endian order (the MIR
//! convention). Targets that read data big-endian need each scalar leaf
//! reversed; padding bytes are left alone.

use glcc_mir::{FloatKind, Ty};

/// Rewrite a little-endian constant image in place for a big-endian
/// target. `ty` describes the object the image initializes.
pub fn image_to_big(ty: &Ty, bytes: &mut [u8]) {
    match ty {
        Ty::Int { bits } => reverse(bytes, (*bits as usize).div_ceil(8)),
        Ty::Ptr { bits, .. } => reverse(bytes, (*bits as usize).div_ceil(8)),
        Ty::Bool => {}
        Ty::WasmGcStruct { .. } | Ty::WasmGcArray { .. } | Ty::WasmGcRef { .. } => panic!("WasmGC types/instructions are only supported by the wasm backend"),
        Ty::Float(kind) => {
            let width = match kind {
                FloatKind::F16 => 2,
                FloatKind::F32 => 4,
                FloatKind::F64 => 8,
                FloatKind::F80 | FloatKind::F128 => 16,
            };
            reverse(bytes, width);
        }
        Ty::Array { elem, len } => {
            let stride = elem.size_bytes().max(1) as usize;
            for i in 0..*len as usize {
                let start = i * stride;
                if start >= bytes.len() {
                    break;
                }
                let end = (start + stride).min(bytes.len());
                image_to_big(elem, &mut bytes[start..end]);
            }
        }
        Ty::Struct { fields, offsets, .. } => {
            for (field, off) in fields.iter().zip(offsets.iter()) {
                let start = *off as usize;
                if start >= bytes.len() {
                    continue;
                }
                let end = (start + field.size_bytes() as usize).min(bytes.len());
                image_to_big(field, &mut bytes[start..end]);
            }
        }
        Ty::WideInt { bits } => {
            let limbs = ((*bits as usize).div_ceil(64)).max(1);
            for i in 0..limbs {
                let start = i * 8;
                if start >= bytes.len() {
                    break;
                }
                let end = (start + 8).min(bytes.len());
                reverse(&mut bytes[start..end], 8);
            }
        }
        Ty::Vector { elem, lanes } => {
            let stride = elem.size_bytes().max(1) as usize;
            for i in 0..*lanes as usize {
                let start = i * stride;
                if start >= bytes.len() {
                    break;
                }
                let end = (start + stride).min(bytes.len());
                image_to_big(elem, &mut bytes[start..end]);
            }
        }
        Ty::Void | Ty::BuiltinVaList { .. } => {}
    }
}

fn reverse(bytes: &mut [u8], width: usize) {
    let n = width.min(bytes.len());
    bytes[..n].reverse();
}
