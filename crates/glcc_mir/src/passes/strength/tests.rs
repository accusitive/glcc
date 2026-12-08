use super::*;
use crate::ir::{IcmpPred, MemFlags};
use crate::ty::Signature;
use crate::ty::Ty;
use crate::verify::verify_func;
use smallvec::smallvec;

fn param(func: &mut Function, block: Block, ty: Ty, index: u32) -> Value {
    let v = func.values.push(ValueData {
        ty,
        def: Def::Param(block, index),
    });
    func.blocks[block].params.push(v);
    v
}

fn emit(func: &mut Function, block: Block, kind: InstKind, ty: Ty) -> Value {
    let result = func.values.push(ValueData {
        ty,
        def: Def::Inst(Inst::from_usize(func.insts.len())),
    });
    let inst = func.insts.push(InstData {
        block,
        kind,
        result: Some(result),
        loc: None,
    });
    func.values[result].def = Def::Inst(inst);
    func.blocks[block].insts.push(inst);
    result
}

fn emit_unit(func: &mut Function, block: Block, kind: InstKind) {
    let inst = func.insts.push(InstData { block, kind, result: None, loc: None });
    func.blocks[block].insts.push(inst);
}

fn iconst(func: &mut Function, bits: u32, value: i128) -> Value {
    func.push_const(Const::Int { bits, value })
}

/// `dst[i] = src[i] + 1` counted loop in the frontend shape. After
/// strength reduction the load/store addresses are header pointer
/// phis bumped by the element stride, not recomputed from the IV.
#[test]
fn affine_addresses_become_pointer_phis() {
    let sig = Signature::new(vec![Ty::ptr(Ty::int(32)), Ty::ptr(Ty::int(32)), Ty::int(32)], Ty::Void);
    let (mut func, entry) = Function::new("f", sig);
    let dst = param(&mut func, entry, Ty::ptr(Ty::int(32)), 0);
    let src = param(&mut func, entry, Ty::ptr(Ty::int(32)), 1);
    let n = param(&mut func, entry, Ty::int(32), 2);
    let dsti = emit(&mut func, entry, InstKind::PtrToInt(dst), Ty::int(64));
    let srci = emit(&mut func, entry, InstKind::PtrToInt(src), Ty::int(64));
    let header = func.push_block(vec![Ty::int(32)]);
    let iv = func.blocks[header].params[0];
    func.blocks[entry].term = Some(Terminator::Br { dest: header, args: smallvec![iconst(&mut func, 32, 0)] });
    let body = func.push_block(vec![]);
    let exit = func.push_block(vec![]);
    let cond = emit(&mut func, header, InstKind::Icmp { pred: IcmpPred::Slt, lhs: iv, rhs: n }, Ty::Bool);
    func.blocks[header].term = Some(Terminator::CondBr {
        cond,
        then_block: body,
        else_block: exit,
        then_args: smallvec![],
        else_args: smallvec![],
    });
    let sext = emit(&mut func, body, InstKind::Sext(iv), Ty::int(64));
    let four = iconst(&mut func, 64, 4);
    let two = iconst(&mut func, 64, 2);
    let scaled = emit(&mut func, body, InstKind::Shl(sext, two), Ty::int(64));
    let _ = four;
    let daddr = emit(&mut func, body, InstKind::Add(dsti, scaled), Ty::int(64));
    let dptr = emit(&mut func, body, InstKind::IntToPtr(daddr), Ty::ptr(Ty::int(32)));
    let saddr = emit(&mut func, body, InstKind::Add(srci, scaled), Ty::int(64));
    let sptr = emit(&mut func, body, InstKind::IntToPtr(saddr), Ty::ptr(Ty::int(32)));
    let loaded = emit(&mut func, body, InstKind::Load { addr: sptr, flags: MemFlags::plain() }, Ty::int(32));
    let one = iconst(&mut func, 32, 1);
    let bumped = emit(&mut func, body, InstKind::Add(loaded, one), Ty::int(32));
    emit_unit(&mut func, body, InstKind::Store { addr: dptr, val: bumped, flags: MemFlags::plain() });
    let next = emit(&mut func, body, InstKind::Add(iv, one), Ty::int(32));
    func.blocks[body].term = Some(Terminator::Br { dest: header, args: smallvec![next] });
    func.blocks[exit].term = Some(Terminator::Return { val: None });

    let mut pass = StrengthReduce;
    assert!(pass.run(&mut func), "expected strength reduction to fire");
    let errors = verify_func(&func);
    assert!(errors.is_empty(), "verifier: {errors:?}");

    // Two pointer phis appended to the header (src and dst families).
    assert_eq!(func.blocks[header].params.len(), 3, "iv + src phi + dst phi");
    for &inst in &func.blocks[body].insts {
        match &func.insts[inst].kind {
            InstKind::Load { addr, .. } | InstKind::Store { addr, .. } => {
                assert!(
                    matches!(func.values[*addr].def, Def::Param(b, _) if b == header),
                    "access address should be a header phi param, got {:?}",
                    func.values[*addr].def
                );
            }
            _ => {}
        }
    }
    // The latch bumps both phis by the 4-byte stride.
    let bumps = func.blocks[body].insts.iter().filter(|&&i| matches!(func.insts[i].kind, InstKind::Add(_, _))).count();
    assert!(bumps >= 2, "expected pointer bumps in the latch, saw {bumps}");
    assert!(!pass.run(&mut func), "second run is a no-op");
}
