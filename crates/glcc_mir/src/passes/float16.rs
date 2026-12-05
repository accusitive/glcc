//! Lower `_Float16` (`Ty::Float(F16)`) to 16-bit integers plus runtime
//! calls.
//!
//! No supported backend has scalar binary16 arithmetic, and Cranelift's
//! `F16` is only a storage/vector type. Rather than teach every backend
//! half precision, this pass runs before all other passes (and before
//! codegen at every optimization level) and makes the representation
//! disappear:
//!
//! * values and signatures become `i16` (the IEEE bit pattern),
//! * `+`/`-`/`*`/`/` become calls to `__glcc_hf_add` and friends,
//! * comparisons and widenings go through `__glcc_hf_to_f32` (exact),
//! * narrowings and integer conversions call the matching runtime
//!   helper,
//! * negation becomes a sign-bit xor, exactly like every other float.
//!
//! The helpers live in `rt/glccrt.c` and exchange plain 16-bit integers,
//! so they are ABI-identical for both the Cranelift and native backends.
//! Arithmetic follows clang: operands widen to `float`, the operation
//! runs in binary32, and the result rounds once to binary16.

use smallvec::SmallVec;

use crate::ir::{Block, Const, Def, Extern, ExternEffect, Function, Inst, InstData, InstKind, Module, Value, ValueData};
use crate::pass::ModulePass;
use crate::ty::{FloatKind, Signature, Ty};

/// Rewrite every `_Float16` value into a 16-bit integer and every half
/// operation into a runtime helper call.
pub struct LegalizeFloat16;

impl ModulePass for LegalizeFloat16 {
    fn name(&self) -> &'static str {
        "legalize-float16"
    }

    fn run(&mut self, module: &mut Module) -> bool {
        if !module_has_f16(module) {
            return false;
        }
        let helpers = Helpers::new(module);
        for global in module.globals.iter_mut() {
            global.ty = map_ty(&global.ty);
            if let Some(init) = &mut global.init
                && let Some(mapped) = map_const(init)
            {
                *init = mapped;
            }
        }
        for external in module.externs.iter_mut() {
            external.sig = map_sig(&external.sig);
        }
        for func in module.funcs.iter_mut() {
            rewrite_function(func, &helpers);
        }
        true
    }
}

fn is_f16(func: &Function, value: Value) -> bool {
    matches!(func.values[value].ty, Ty::Float(FloatKind::F16))
}

fn map_ty(ty: &Ty) -> Ty {
    match ty {
        Ty::Float(FloatKind::F16) => Ty::int(16),
        Ty::Ptr { pointee, bits } => Ty::Ptr {
            pointee: Box::new(map_ty(pointee)),
            bits: *bits,
        },
        Ty::Array { elem, len } => Ty::Array {
            elem: Box::new(map_ty(elem)),
            len: *len,
        },
        Ty::Struct { fields, offsets, size } => Ty::Struct {
            fields: fields.iter().map(map_ty).collect(),
            offsets: offsets.clone(),
            size: *size,
        },
        // A half-lane vector is a bit bag in lowering; keep that shape
        // if one ever reaches MIR directly.
        Ty::Vector { elem, lanes } if ty_has_f16(elem) => Ty::int(*lanes * 16),
        Ty::Vector { elem, lanes } => Ty::Vector {
            elem: Box::new(map_ty(elem)),
            lanes: *lanes,
        },
        other => other.clone(),
    }
}

fn map_sig(sig: &Signature) -> Signature {
    Signature {
        params: sig.params.iter().map(map_ty).collect(),
        ret: map_ty(&sig.ret),
        variadic: sig.variadic,
        sret: sig.sret,
    }
}

fn map_const(c: &Const) -> Option<Const> {
    match c {
        Const::Float { kind: FloatKind::F16, bits } => Some(Const::Int {
            bits: 16,
            value: i128::from(*bits as u16 as i16),
        }),
        _ => None,
    }
}

fn ty_has_f16(ty: &Ty) -> bool {
    match ty {
        Ty::Float(FloatKind::F16) => true,
        Ty::Ptr { pointee, .. } => ty_has_f16(pointee),
        Ty::Array { elem, .. } => ty_has_f16(elem),
        Ty::Struct { fields, .. } => fields.iter().any(ty_has_f16),
        Ty::Vector { elem, .. } => ty_has_f16(elem),
        _ => false,
    }
}

fn sig_has_f16(sig: &Signature) -> bool {
    sig.params.iter().any(ty_has_f16) || ty_has_f16(&sig.ret)
}

fn module_has_f16(module: &Module) -> bool {
    module
        .globals
        .iter()
        .any(|g| ty_has_f16(&g.ty) || matches!(&g.init, Some(Const::Float { kind: FloatKind::F16, .. })))
        || module.externs.iter().any(|e| sig_has_f16(&e.sig))
        || module.funcs.iter().any(|f| {
            sig_has_f16(&f.sig)
                || f.values.iter().any(|v| ty_has_f16(&v.ty))
                || f.insts.iter().any(|inst| match &inst.kind {
                    InstKind::Alloca { pointee, .. } => ty_has_f16(pointee),
                    InstKind::CallIndirect { sig, .. } => sig_has_f16(sig),
                    InstKind::InlineAsm { block } => block.operands.iter().any(|o| ty_has_f16(&o.ty)),
                    _ => false,
                })
        })
}

/// Extern ids for the runtime helpers this module needs.
struct Helpers {
    add: Extern,
    sub: Extern,
    mul: Extern,
    div: Extern,
    to_f32: Extern,
    from_f32: Extern,
    from_f64: Extern,
    from_i32: Extern,
    from_u32: Extern,
    from_i64: Extern,
    from_u64: Extern,
    to_i32: Extern,
    to_u32: Extern,
}

impl Helpers {
    fn new(module: &mut Module) -> Helpers {
        let hf = || Ty::int(16);
        let f32_ty = || Ty::Float(FloatKind::F32);
        let f64_ty = || Ty::Float(FloatKind::F64);
        Helpers {
            add: ensure(module, "__glcc_hf_add", vec![hf(), hf()], hf()),
            sub: ensure(module, "__glcc_hf_sub", vec![hf(), hf()], hf()),
            mul: ensure(module, "__glcc_hf_mul", vec![hf(), hf()], hf()),
            div: ensure(module, "__glcc_hf_div", vec![hf(), hf()], hf()),
            to_f32: ensure(module, "__glcc_hf_to_f32", vec![hf()], f32_ty()),
            from_f32: ensure(module, "__glcc_hf_from_f32", vec![f32_ty()], hf()),
            from_f64: ensure(module, "__glcc_hf_from_f64", vec![f64_ty()], hf()),
            from_i32: ensure(module, "__glcc_hf_from_i32", vec![Ty::int(32)], hf()),
            from_u32: ensure(module, "__glcc_hf_from_u32", vec![Ty::int(32)], hf()),
            from_i64: ensure(module, "__glcc_hf_from_i64", vec![Ty::int(64)], hf()),
            from_u64: ensure(module, "__glcc_hf_from_u64", vec![Ty::int(64)], hf()),
            to_i32: ensure(module, "__glcc_hf_to_i32", vec![hf()], Ty::int(32)),
            to_u32: ensure(module, "__glcc_hf_to_u32", vec![hf()], Ty::int(32)),
        }
    }
}

fn ensure(module: &mut Module, name: &str, params: Vec<Ty>, ret: Ty) -> Extern {
    if let Some(id) = module.externs.iter_enumerated().find(|(_, e)| e.name == name).map(|(id, _)| id) {
        return id;
    }
    let id = module.push_extern(name, Signature::new(params, ret));
    module.externs[id].effect = ExternEffect::neutral();
    id
}

fn emit(func: &mut Function, block: Block, out: &mut Vec<Inst>, kind: InstKind, ty: Ty, loc: Option<crate::debug::Location>) -> Value {
    let value = func.values.push(ValueData {
        ty,
        def: Def::Inst(Inst::from_usize(0)),
    });
    let inst = func.insts.push(InstData {
        block,
        kind,
        result: Some(value),
        loc,
    });
    func.values[value].def = Def::Inst(inst);
    out.push(inst);
    value
}

fn call(func: &mut Function, block: Block, out: &mut Vec<Inst>, target: Extern, args: &[Value], ret: Ty, loc: Option<crate::debug::Location>) -> Value {
    emit(
        func,
        block,
        out,
        InstKind::CallExtern {
            target,
            args: args.iter().copied().collect::<SmallVec<[Value; 4]>>(),
        },
        ret,
        loc,
    )
}

fn rewrite_function(func: &mut Function, h: &Helpers) {
    for b in 0..func.blocks.len() {
        let block = Block::from_usize(b);
        let old = std::mem::take(&mut func.blocks[b].insts);
        let mut new = Vec::with_capacity(old.len());
        for inst in old {
            let mut data = func.insts[inst].clone();
            rewrite_inst(func, block, &mut data, h, &mut new);
            func.insts[inst] = data;
            new.push(inst);
        }
        func.blocks[b].insts = new;
    }
    for value in func.values.iter_mut() {
        value.ty = map_ty(&value.ty);
        if let Def::Const(c) = &mut value.def
            && let Some(mapped) = map_const(c)
        {
            *c = mapped;
        }
    }
    func.sig = map_sig(&func.sig);
    if let Some(ty) = &mut func.coroutine {
        *ty = map_ty(ty);
    }
    for inst in func.insts.iter_mut() {
        match &mut inst.kind {
            InstKind::Alloca { pointee, .. } => *pointee = map_ty(pointee),
            InstKind::CallIndirect { sig, .. } => *sig = map_sig(sig),
            InstKind::InlineAsm { block } => {
                for operand in &mut block.operands {
                    operand.ty = map_ty(&operand.ty);
                }
            }
            _ => {}
        }
    }
}

fn rewrite_inst(func: &mut Function, block: Block, inst: &mut InstData, h: &Helpers, out: &mut Vec<Inst>) {
    let Some(result) = inst.result else {
        return;
    };
    let dst = func.values[result].ty.clone();
    let loc = inst.loc;
    match inst.kind.clone() {
        InstKind::FAdd(a, b) if is_f16(func, a) => {
            inst.kind = InstKind::CallExtern {
                target: h.add,
                args: smallvec::smallvec![a, b],
            };
        }
        InstKind::FSub(a, b) if is_f16(func, a) => {
            inst.kind = InstKind::CallExtern {
                target: h.sub,
                args: smallvec::smallvec![a, b],
            };
        }
        InstKind::FMul(a, b) if is_f16(func, a) => {
            inst.kind = InstKind::CallExtern {
                target: h.mul,
                args: smallvec::smallvec![a, b],
            };
        }
        InstKind::FDiv(a, b) if is_f16(func, a) => {
            inst.kind = InstKind::CallExtern {
                target: h.div,
                args: smallvec::smallvec![a, b],
            };
        }
        InstKind::FNeg(a) if is_f16(func, a) => {
            let mask = func.push_const(Const::Int { bits: 16, value: -32768 });
            inst.kind = InstKind::Xor(a, mask);
        }
        InstKind::Fcmp { pred, lhs, rhs } if is_f16(func, lhs) || is_f16(func, rhs) => {
            let l = call(func, block, out, h.to_f32, &[lhs], Ty::Float(FloatKind::F32), loc);
            let r = call(func, block, out, h.to_f32, &[rhs], Ty::Float(FloatKind::F32), loc);
            inst.kind = InstKind::Fcmp { pred, lhs: l, rhs: r };
        }
        InstKind::Fpext(a) => {
            let src = func.values[a].ty.clone();
            if matches!(src, Ty::Float(FloatKind::F16)) {
                match dst {
                    Ty::Float(FloatKind::F32) => {
                        inst.kind = InstKind::CallExtern {
                            target: h.to_f32,
                            args: smallvec::smallvec![a],
                        };
                    }
                    _ => {
                        let wide = call(func, block, out, h.to_f32, &[a], Ty::Float(FloatKind::F32), loc);
                        inst.kind = InstKind::Fpext(wide);
                    }
                }
            }
        }
        InstKind::Fptrunc(a) => {
            if matches!(dst, Ty::Float(FloatKind::F16)) {
                let src = func.values[a].ty.clone();
                inst.kind = match src {
                    Ty::Float(FloatKind::F32) => InstKind::CallExtern {
                        target: h.from_f32,
                        args: smallvec::smallvec![a],
                    },
                    Ty::Float(FloatKind::F64) => InstKind::CallExtern {
                        target: h.from_f64,
                        args: smallvec::smallvec![a],
                    },
                    // Long double narrows to double first; the helper
                    // then rounds once more into binary16.
                    _ => {
                        let mid = emit(func, block, out, InstKind::Fptrunc(a), Ty::Float(FloatKind::F64), loc);
                        InstKind::CallExtern {
                            target: h.from_f64,
                            args: smallvec::smallvec![mid],
                        }
                    }
                };
            }
        }
        InstKind::SItoF(a) | InstKind::UItoF(a) if matches!(dst, Ty::Float(FloatKind::F16)) => {
            let unsigned = matches!(inst.kind, InstKind::UItoF(_));
            let src = func.values[a].ty.clone();
            let bits = match src {
                Ty::Bool => 1,
                Ty::Int { bits } => bits,
                ref other => panic!("integer-to-float source is {other:?}"),
            };
            let target = if unsigned { h.from_u32 } else { h.from_i32 };
            inst.kind = if bits > 64 {
                let mid = emit(
                    func,
                    block,
                    out,
                    if unsigned { InstKind::UItoF(a) } else { InstKind::SItoF(a) },
                    Ty::Float(FloatKind::F64),
                    loc,
                );
                InstKind::CallExtern {
                    target: h.from_f64,
                    args: smallvec::smallvec![mid],
                }
            } else if bits > 32 {
                let target = if unsigned { h.from_u64 } else { h.from_i64 };
                InstKind::CallExtern {
                    target,
                    args: smallvec::smallvec![a],
                }
            } else {
                let arg = if bits == 32 {
                    a
                } else {
                    emit(func, block, out, if unsigned { InstKind::Zext(a) } else { InstKind::Sext(a) }, Ty::int(32), loc)
                };
                InstKind::CallExtern {
                    target,
                    args: smallvec::smallvec![arg],
                }
            };
        }
        InstKind::SFtoI(a) | InstKind::UFtoI(a) if is_f16(func, a) => {
            let unsigned = matches!(inst.kind, InstKind::UFtoI(_));
            let target = if unsigned { h.to_u32 } else { h.to_i32 };
            let bits = match &dst {
                Ty::Bool => 1,
                Ty::Int { bits } => *bits,
                other => panic!("float-to-integer result is {other:?}"),
            };
            if bits == 32 {
                inst.kind = InstKind::CallExtern {
                    target,
                    args: smallvec::smallvec![a],
                };
            } else {
                let wide = call(func, block, out, target, &[a], Ty::int(32), loc);
                inst.kind = if bits < 32 {
                    InstKind::Trunc(wide)
                } else if unsigned {
                    InstKind::Zext(wide)
                } else {
                    InstKind::Sext(wide)
                };
            }
        }
        InstKind::Ceil(a) | InstKind::Floor(a) | InstKind::Sqrt(a) if is_f16(func, a) => {
            let widened = call(func, block, out, h.to_f32, &[a], Ty::Float(FloatKind::F32), loc);
            let op = match &inst.kind {
                InstKind::Ceil(_) => InstKind::Ceil(widened),
                InstKind::Floor(_) => InstKind::Floor(widened),
                _ => InstKind::Sqrt(widened),
            };
            let rounded = emit(func, block, out, op, Ty::Float(FloatKind::F32), loc);
            inst.kind = InstKind::CallExtern {
                target: h.from_f32,
                args: smallvec::smallvec![rounded],
            };
        }
        InstKind::Min { a, b } | InstKind::Max { a, b } if is_f16(func, a) => {
            let x = call(func, block, out, h.to_f32, &[a], Ty::Float(FloatKind::F32), loc);
            let y = call(func, block, out, h.to_f32, &[b], Ty::Float(FloatKind::F32), loc);
            let op = if matches!(inst.kind, InstKind::Min { .. }) {
                InstKind::Min { a: x, b: y }
            } else {
                InstKind::Max { a: x, b: y }
            };
            let rounded = emit(func, block, out, op, Ty::Float(FloatKind::F32), loc);
            inst.kind = InstKind::CallExtern {
                target: h.from_f32,
                args: smallvec::smallvec![rounded],
            };
        }
        _ => {}
    }
}
