use crate::ir::{Function, InstKind, LpadClause, Module, Terminator};
use crate::ty::{Signature, Ty, WasmGcHeapTy};

/// Structural check only: operand existence, arity, terminator presence.
/// Dominance is left to construction discipline (the builder appends in
/// order) so passes stay simple.
pub fn verify_func(func: &Function) -> Vec<String> {
    let mut errors = Vec::new();
    if func.blocks.is_empty() {
        errors.push(format!("{}: no blocks", func.name));
        return errors;
    }
    if func.entry.index() >= func.blocks.len() {
        errors.push(format!("{}: bad entry block", func.name));
    }
    for (id, block) in func.blocks.iter_enumerated() {
        if block.term.is_none() {
            errors.push(format!("{}: block {id:?} unterminated", func.name));
        }
        for param in &block.params {
            if param.index() >= func.values.len() {
                errors.push(format!("{}: bad block param", func.name));
            }
        }
        if let Some(clauses) = &block.lpad {
            if block.params.len() != 2 {
                errors.push(format!(
                    "{}: landing pad block {id:?} takes {} params, expected the two payload values",
                    func.name,
                    block.params.len()
                ));
            }
            if clauses.is_empty() {
                errors.push(format!("{}: landing pad block {id:?} has no clauses", func.name));
            }
        }
        for inst in &block.insts {
            if inst.index() >= func.insts.len() {
                errors.push(format!("{}: bad inst reference", func.name));
                continue;
            }
            let data = &func.insts[*inst];
            if data.block != id {
                errors.push(format!("{}: inst {inst:?} in wrong block", func.name));
            }
            for op in data.kind.operands() {
                if op.index() >= func.values.len() {
                    errors.push(format!("{}: inst {inst:?} bad operand", func.name));
                }
            }
            if let Some(result) = data.result
                && result.index() >= func.values.len()
            {
                errors.push(format!("{}: inst {inst:?} bad result", func.name));
            }
            check_inst_types(func, *inst, &data.kind, &mut errors);
        }
        if let Some(term) = &block.term {
            for op in term.operands() {
                if op.index() >= func.values.len() {
                    errors.push(format!("{}: terminator bad operand", func.name));
                }
            }
            for succ in term.successors() {
                if succ.index() >= func.blocks.len() {
                    errors.push(format!("{}: bad successor", func.name));
                }
            }
            check_term(func, term, &mut errors);
        }
    }
    check_eh(func, &mut errors);
    errors
}

/// Exception-handling well-formedness: landing pads carry the two payload
/// params and are reached only through `unwind` edges; EH ops require a
/// personality; `eh.typeid` names a typeinfo this function can catch.
fn check_eh(func: &Function, errors: &mut Vec<String>) {
    // Normal edges (br/condbr/switch and the invoke normal edge) must not
    // target a landing pad; collect every normal successor.
    let mut normal_succs = std::collections::HashSet::new();
    for block in func.blocks.iter() {
        let Some(term) = &block.term else { continue };
        match term {
            Terminator::Br { dest, .. } => {
                normal_succs.insert(*dest);
            }
            Terminator::CondBr { then_block, else_block, .. } => {
                normal_succs.insert(*then_block);
                normal_succs.insert(*else_block);
            }
            Terminator::BrOnCast { target, fallthrough, .. } => {
                normal_succs.insert(*target);
                normal_succs.insert(*fallthrough);
            }
            Terminator::Switch { cases, default, .. } => {
                normal_succs.insert(*default);
                for (_, dest) in cases {
                    normal_succs.insert(*dest);
                }
            }
            Terminator::Invoke { normal, .. } => {
                normal_succs.insert(*normal);
            }
            Terminator::Return { .. } | Terminator::Resume { .. } | Terminator::Unreachable => {}
        }
    }
    for (id, _) in func.blocks.iter_enumerated() {
        if normal_succs.contains(&id) && func.blocks[id].lpad.is_some() {
            errors.push(format!(
                "{}: landing pad block {id:?} is targeted by a normal edge; only unwind edges may reach it",
                func.name
            ));
        }
    }
    let has_eh = func
        .blocks
        .iter()
        .any(|b| b.lpad.is_some() || matches!(b.term, Some(Terminator::Invoke { .. }) | Some(Terminator::Resume { .. })))
        || func.insts.iter().any(|i| matches!(i.kind, InstKind::EhTypeId { .. }));
    if has_eh && func.personality.is_none() {
        errors.push(format!("{}: function has EH constructs but no personality", func.name));
    }
    for (inst, data) in func.insts.iter_enumerated() {
        let InstKind::EhTypeId { typeinfo } = data.kind else {
            continue;
        };
        let known = func
            .blocks
            .iter()
            .any(|b| b.lpad.as_ref().is_some_and(|cs| cs.iter().any(|c| matches!(c, LpadClause::Catch(g) if *g == typeinfo))));
        if !known {
            errors.push(format!(
                "{}: eh.typeid at inst {inst:?} names a typeinfo absent from every landing pad's clause list",
                func.name
            ));
        }
    }
}

fn check_inst_types(func: &Function, inst: crate::ir::Inst, kind: &InstKind, errors: &mut Vec<String>) {
    let ty_of = |v: crate::ir::Value| func.values[v].ty.clone();
    match kind {
        InstKind::Call { callee, args } => {
            let _ = (callee, args);
        }
        InstKind::CallIndirect { callee, args, .. } => {
            let _ = (callee, args);
        }
        InstKind::AtomicLoad { .. }
        | InstKind::AtomicStore { .. }
        | InstKind::AtomicRmw { .. }
        | InstKind::AtomicCas { .. }
        | InstKind::AtomicFence
        | InstKind::GetFramePointer => {}
        InstKind::GetElementPtr { base, indices } => {
            let mut cur = ty_of(*base);
            if let Ty::Ptr { pointee, .. } = cur {
                cur = pointee.as_ref().clone();
            } else {
                errors.push(format!("{}: gep on non-pointer {inst:?}", func.name));
                return;
            }
            for idx in indices.iter() {
                match Signature::gep_step(&cur, idx) {
                    Some(next) => cur = next,
                    None => {
                        errors.push(format!("{}: bad gep step {idx:?} on {cur:?}", func.name));
                        return;
                    }
                }
            }
        }
        InstKind::Load { .. } | InstKind::Store { .. } => {}
        InstKind::ShuffleVector { lhs, rhs, lanes } => {
            let lhs_lanes = match ty_of(*lhs) {
                Ty::Vector { lanes, .. } => lanes,
                other => {
                    errors.push(format!("{}: shufflevector lhs is not a vector: {other:?}", func.name));
                    return;
                }
            };
            // A scalar rhs is a one-lane vector that every out-of-range
            // index selects (prism swizzle stores).
            let rhs_lanes = match ty_of(*rhs) {
                Ty::Vector { lanes, .. } => lanes,
                other if other.is_scalar() => 1,
                other => {
                    errors.push(format!("{}: shufflevector rhs is neither a vector nor a scalar: {other:?}", func.name));
                    return;
                }
            };
            if lanes.iter().any(|&l| u32::from(l) >= lhs_lanes + rhs_lanes) {
                errors.push(format!("{}: shufflevector lane out of range (lhs {lhs_lanes} + rhs {rhs_lanes})", func.name));
            }
        }
        InstKind::Sssea { op, lhs, rhs, .. } => {
            let (elem, lanes) = match ty_of(*lhs) {
                Ty::Vector { elem, lanes } => (*elem, lanes),
                other => {
                    errors.push(format!("{}: sssea lhs is not a vector: {other:?}", func.name));
                    return;
                }
            };
            if let Some(rhs) = rhs
                && ty_of(*rhs) != ty_of(*lhs)
            {
                errors.push(format!("{}: sssea rhs type differs from lhs", func.name));
            }
            let expected = match op {
                crate::ir::SsseaOp::MaddUbs => Ty::Vector {
                    elem: Box::new(Ty::int(16)),
                    lanes: lanes / 2,
                },
                _ => ty_of(*lhs),
            };
            let _ = elem;
            if let Some(result) = func.insts[inst].result
                && ty_of(result) != expected
            {
                errors.push(format!("{}: sssea result type {:?} is not {expected:?}", func.name, ty_of(result)));
            }
        }
        InstKind::PackedInt { op, lhs, rhs, .. } => {
            let (elem, lanes) = match ty_of(*lhs) {
                Ty::Vector { elem, lanes } => (*elem, lanes),
                other => {
                    errors.push(format!("{}: packed lhs is not a vector: {other:?}", func.name));
                    return;
                }
            };
            let elem_bits = match &elem {
                Ty::Int { bits } => *bits,
                other => {
                    errors.push(format!("{}: packed lhs lanes are not integers: {other:?}", func.name));
                    return;
                }
            };
            if let Some(rhs) = rhs
                && ty_of(*rhs) != ty_of(*lhs)
            {
                errors.push(format!("{}: packed rhs type differs from lhs", func.name));
            }
            let expected = match op {
                crate::ir::PackedIntOp::Pack { .. } => Ty::Vector {
                    elem: Box::new(Ty::int(elem_bits / 2)),
                    lanes: lanes * 2,
                },
                crate::ir::PackedIntOp::Madd => Ty::Vector {
                    elem: Box::new(Ty::int(32)),
                    lanes: lanes / 2,
                },
                crate::ir::PackedIntOp::Sad | crate::ir::PackedIntOp::MulLoDq | crate::ir::PackedIntOp::MulDq => Ty::Vector {
                    elem: Box::new(Ty::int(64)),
                    lanes: 2,
                },
                _ => ty_of(*lhs),
            };
            if let Some(result) = func.insts[inst].result
                && ty_of(result) != expected
            {
                errors.push(format!("{}: packed result type {:?} is not {expected:?}", func.name, ty_of(result)));
            }
        }
        InstKind::Sse41 { op, lhs, rhs, aux, .. } => {
            let (elem, lanes) = match ty_of(*lhs) {
                Ty::Vector { elem, lanes } => (*elem, lanes),
                other => {
                    errors.push(format!("{}: sse41 lhs is not a vector: {other:?}", func.name));
                    return;
                }
            };
            let _ = elem;
            if let Some(rhs) = rhs
                && ty_of(*rhs) != ty_of(*lhs)
            {
                errors.push(format!("{}: sse41 rhs type differs from lhs", func.name));
            }
            if let Some(aux) = aux
                && ty_of(*aux) != ty_of(*lhs)
                && !matches!(op, crate::ir::Sse41Op::PcmpStr { estr: true, .. })
            {
                errors.push(format!("{}: sse41 aux type differs from lhs", func.name));
            }
            if let crate::ir::Sse41Op::PcmpStr { estr: true, .. } = op
                && let Some(aux) = aux
            {
                let len_ty = Ty::Vector {
                    elem: Box::new(Ty::int(64)),
                    lanes: 2,
                };
                if ty_of(*aux) != len_ty {
                    errors.push(format!("{}: sse41 pcmpstr aux is not <2 x i64>", func.name));
                }
            }
            let expected = match op {
                crate::ir::Sse41Op::TestZ | crate::ir::Sse41Op::TestC | crate::ir::Sse41Op::TestNzC => Ty::int(32),
                crate::ir::Sse41Op::PcmpStr { m_form: false, .. } => Ty::int(32),
                crate::ir::Sse41Op::PmovExt { dst_bits, .. } => Ty::Vector {
                    elem: Box::new(Ty::int(*dst_bits as u32)),
                    lanes: 128 / *dst_bits as u32,
                },
                crate::ir::Sse41Op::MpsAdBw => Ty::Vector {
                    elem: Box::new(Ty::int(32)),
                    lanes: 4,
                },
                _ => ty_of(*lhs),
            };
            let _ = lanes;
            if let Some(result) = func.insts[inst].result
                && ty_of(result) != expected
            {
                errors.push(format!("{}: sse41 result type {:?} is not {expected:?}", func.name, ty_of(result)));
            }
        }
        InstKind::WasmGcStructNew { ty, args } => {
            match ty {
                Ty::WasmGcStruct { fields, .. } => {
                    if args.len() != fields.len() {
                        errors.push(format!("{}: struct.new passes {} args for {} fields", func.name, args.len(), fields.len()));
                    }
                }
                other => errors.push(format!("{}: struct.new type is not a GC struct: {other:?}", func.name)),
            }
        }
        InstKind::WasmGcStructGet { obj, field } | InstKind::WasmGcStructGetS { obj, field } | InstKind::WasmGcStructGetU { obj, field } | InstKind::WasmGcStructSet { obj, field, .. } => {
            if let Some(fields) = gc_struct_fields(&ty_of(*obj)) {
                if *field as usize >= fields.len() {
                    errors.push(format!("{}: struct field {field} out of range ({} fields)", func.name, fields.len()));
                }
            }
        }
        InstKind::WasmGcRefTest { heap, .. } | InstKind::WasmGcRefCast { heap, .. } | InstKind::WasmGcRefNull { heap } => {
            let bad = match heap {
                WasmGcHeapTy::StructOf(t) => !matches!(**t, Ty::WasmGcStruct { .. }),
                WasmGcHeapTy::ArrayOf(t) => !matches!(**t, Ty::WasmGcArray { .. }),
                _ => false,
            };
            if bad {
                errors.push(format!("{}: GC heap type mismatch: {heap:?}", func.name));
            }
        }
        InstKind::SampleImage { image, coord } => {
            let _ = (image, coord);
        }
        InstKind::Min { a: _, b: _ } | InstKind::Max { a: _, b: _ } => {}
        _ => {}
    }
    let _ = term_ok(func);
}

/// Concrete field list when `ty` is a reference to a specific GC
/// struct type (abstract `struct` heap refs have no known fields).
fn gc_struct_fields(ty: &Ty) -> Option<&[Ty]> {
    let heap_ty = match ty {
        Ty::WasmGcRef { heap, .. } => heap,
        Ty::WasmGcStruct { .. } => return match ty {
            Ty::WasmGcStruct { fields, .. } => Some(fields),
            _ => None,
        },
        _ => return None,
    };
    match heap_ty {
        WasmGcHeapTy::StructOf(inner) => match &**inner {
            Ty::WasmGcStruct { fields, .. } => Some(fields),
            _ => None,
        },
        _ => None,
    }
}

fn term_ok(_func: &Function) -> bool {
    true
}

fn check_term(func: &Function, term: &Terminator, errors: &mut Vec<String>) {
    match term {
        Terminator::Br { dest, args } => {
            if args.len() != func.blocks[*dest].params.len() {
                errors.push(format!("{}: br arity mismatch", func.name));
            }
        }
        Terminator::CondBr {
            then_block,
            else_block,
            then_args,
            else_args,
            ..
        } => {
            if then_args.len() != func.blocks[*then_block].params.len() || else_args.len() != func.blocks[*else_block].params.len() {
                errors.push(format!("{}: condbr arity mismatch", func.name));
            }
        }
        Terminator::Return { val } => {
            let is_void = func.sig.ret.is_void();
            if is_void != val.is_none() {
                errors.push(format!("{}: return arity mismatch", func.name));
            }
        }
        Terminator::Invoke {
            args: _,
            sig,
            normal,
            normal_args,
            unwind,
            ..
        } => {
            // The normal edge passes the call's results first, then the
            // extra branch arguments.
            let returns = usize::from(!sig.ret.is_void());
            if func.blocks[*normal].params.len() != returns + normal_args.len() {
                errors.push(format!(
                    "{}: invoke normal edge b{} takes {} params for {} call result(s)",
                    func.name,
                    normal.index(),
                    func.blocks[*normal].params.len(),
                    returns
                ));
            }
            if func.blocks[*unwind].lpad.is_none() {
                errors.push(format!("{}: invoke unwind target b{} is not a landing pad", func.name, unwind.index()));
            }
        }
        Terminator::BrOnCast {
            target,
            target_args,
            fallthrough,
            fallthrough_args,
            heap,
            ..
        } => {
            if target_args.len() != func.blocks[*target].params.len() || fallthrough_args.len() != func.blocks[*fallthrough].params.len() {
                errors.push(format!("{}: br_on_cast arity mismatch", func.name));
            }
            let bad = match heap {
                WasmGcHeapTy::StructOf(t) => !matches!(**t, Ty::WasmGcStruct { .. }),
                WasmGcHeapTy::ArrayOf(t) => !matches!(**t, Ty::WasmGcArray { .. }),
                _ => false,
            };
            if bad {
                errors.push(format!("{}: br_on_cast heap type mismatch: {heap:?}", func.name));
            }
        }
        Terminator::Switch { .. } | Terminator::Resume { .. } | Terminator::Unreachable => {}
    }
}

pub fn verify_module(module: &Module) -> Vec<String> {
    let mut errors = Vec::new();
    for func in module.funcs.iter() {
        errors.extend(verify_func(func));
    }
    let mut seen = std::collections::HashSet::new();
    for func in &module.init_funcs {
        if func.index() >= module.funcs.len() {
            errors.push(format!(".init target f{} is out of range", func.index()));
            continue;
        }
        if !seen.insert(*func) {
            errors.push(format!("duplicate .init entry @{}", module.funcs[*func].name));
            continue;
        }
        let sig = &module.funcs[*func].sig;
        if !sig.params.is_empty() || !sig.ret.is_void() {
            errors.push(format!(
                ".init target @{} must take no parameters and return void, got {:?} -> {:?}",
                module.funcs[*func].name, sig.params, sig.ret,
            ));
        }
    }
    errors
}

#[cfg(test)]
mod tests;
