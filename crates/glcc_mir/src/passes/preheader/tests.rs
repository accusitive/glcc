use super::*;
use crate::ir::{Const, IcmpPred, InstData, InstKind, Terminator, ValueData};
use crate::ty::{Signature, Ty};
use crate::verify::verify_func;

fn param(func: &mut Function, block: Block, ty: Ty, index: u32) -> crate::ir::Value {
    let v = func.values.push(ValueData {
        ty,
        def: crate::ir::Def::Param(block, index),
    });
    func.blocks[block].params.push(v);
    v
}

fn emit_cmp(func: &mut Function, block: Block, lhs: crate::ir::Value, rhs: crate::ir::Value) -> crate::ir::Value {
    let result = func.values.push(ValueData {
        ty: Ty::Bool,
        def: crate::ir::Def::Inst(Inst::from_usize(func.insts.len())),
    });
    let inst = func.insts.push(InstData {
        block,
        kind: InstKind::Icmp { pred: IcmpPred::Slt, lhs, rhs },
        result: Some(result),
        loc: None,
    });
    func.values[result].def = crate::ir::Def::Inst(inst);
    func.blocks[block].insts.push(inst);
    result
}

use crate::ir::Inst;

/// Nested shape: entry -> outer header (cond) -> inner header (cond)
/// -> latch -> inner header; outer header's other arm exits to a ret
/// block. The inner header's only outside edge is a conditional arm,
/// so insertion must interpose a forwarding preheader carrying the
/// inner header's parameter.
#[test]
fn inserts_preheader_on_conditional_entry_edge() {
    let sig = Signature::new(vec![Ty::int(32), Ty::int(32), Ty::Bool], Ty::Void);
    let (mut func, entry) = Function::new("f", sig);
    let n = param(&mut func, entry, Ty::int(32), 0);
    let n2 = param(&mut func, entry, Ty::int(32), 1);
    let b = param(&mut func, entry, Ty::Bool, 2);
    let outer = func.push_block(vec![]);
    let inner = func.push_block(vec![Ty::int(32)]);
    let latch = func.push_block(vec![]);
    let exit = func.push_block(vec![]);
    // entry -> outer(i = 0 as inner init comes from outer)
    let zero = func.push_const(Const::Int { bits: 32, value: 0 });
    func.blocks[entry].term = Some(Terminator::Br {
        dest: outer,
        args: Default::default(),
    });
    // outer: cond ? inner(0) : exit
    func.blocks[outer].term = Some(Terminator::CondBr {
        cond: b,
        then_block: inner,
        else_block: exit,
        then_args: [zero].into_iter().collect(),
        else_args: Default::default(),
    });
    // inner header: i < n2 ? latch : exit ; latch: i+1 -> inner
    let iv = func.blocks[inner].params[0];
    let cond = emit_cmp(&mut func, inner, iv, n2);
    func.blocks[inner].term = Some(Terminator::CondBr {
        cond,
        then_block: latch,
        else_block: exit,
        then_args: Default::default(),
        else_args: Default::default(),
    });
    let one = func.push_const(Const::Int { bits: 32, value: 1 });
    let next = func.values.push(ValueData {
        ty: Ty::int(32),
        def: crate::ir::Def::Inst(Inst::from_usize(func.insts.len())),
    });
    let inst = func.insts.push(InstData {
        block: latch,
        kind: InstKind::Add(iv, one),
        result: Some(next),
        loc: None,
    });
    func.values[next].def = crate::ir::Def::Inst(inst);
    func.blocks[latch].insts.push(inst);
    func.blocks[latch].term = Some(Terminator::Br {
        dest: inner,
        args: [next].into_iter().collect(),
    });
    func.blocks[exit].term = Some(Terminator::Return { val: None });
    let _ = n;

    let mut pass = InsertPreheaders;
    assert!(pass.run(&mut func));
    let errors = verify_func(&func);
    assert!(errors.is_empty(), "{errors:?}");

    // The outer cond arm now lands on a fresh block that forwards its
    // parameter into the inner header.
    let Terminator::CondBr { then_block, .. } = func.blocks[outer].term.clone().unwrap() else {
        panic!("outer term changed shape");
    };
    assert_ne!(then_block, inner);
    assert_eq!(func.blocks[then_block].params.len(), 1);
    match &func.blocks[then_block].term {
        Some(Terminator::Br { dest, args }) => {
            assert_eq!(*dest, inner);
            assert_eq!(args[..], func.blocks[then_block].params[..]);
        }
        other => panic!("preheader term: {other:?}"),
    }
    // Idempotent: a second run finds the dedicated preheader.
    assert!(!pass.run(&mut func));
}
