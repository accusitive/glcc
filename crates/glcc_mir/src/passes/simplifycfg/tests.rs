use super::*;
use crate::ir::{Const, IcmpPred};
use crate::ty::Signature;
use crate::verify::verify_func;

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

/// `entry -> header(i); header: i<n ? body : exit; body: use(i);
/// i+1 -> header`. Rotation must bottom-test the loop: the body is
/// entered from a fresh preheader that tests the init value, and the
/// latch tests the bumped value, with the header retired.
#[test]
fn rotates_top_tested_loop() {
    let sig = Signature::new(vec![Ty::int(32)], Ty::int(32));
    let (mut func, entry) = Function::new("f", sig);
    let n = param(&mut func, entry, Ty::int(32), 0);
    let header = func.push_block(vec![Ty::int(32)]);
    let iv = func.blocks[header].params[0];
    let body = func.push_block(vec![Ty::int(32)]);
    let exit = func.push_block(vec![Ty::int(32)]);
    let zero = func.push_const(Const::Int { bits: 32, value: 0 });
    func.blocks[entry].term = Some(Terminator::Br { dest: header, args: [zero].into_iter().collect() });
    let cond = emit(&mut func, header, InstKind::Icmp { pred: IcmpPred::Slt, lhs: iv, rhs: n }, Ty::Bool);
    func.blocks[header].term = Some(Terminator::CondBr {
        cond,
        then_block: body,
        else_block: exit,
        then_args: [iv].into_iter().collect(),
        else_args: [iv].into_iter().collect(),
    });
    // Body uses its parameter and bumps it.
    let bparam = func.blocks[body].params[0];
    let one = func.push_const(Const::Int { bits: 32, value: 1 });
    let next = emit(&mut func, body, InstKind::Add(bparam, one), Ty::int(32));
    func.blocks[body].term = Some(Terminator::Br { dest: header, args: [next].into_iter().collect() });
    let eparam = func.blocks[exit].params[0];
    func.blocks[exit].term = Some(Terminator::Return { val: Some(eparam) });

    let mut pass = SimplifyCfg;
    assert!(pass.run(&mut func));
    let errors = verify_func(&func);
    assert!(errors.is_empty(), "verifier: {errors:?}");

    // Header retired; entry now branches to a fresh testing block.
    assert!(matches!(func.blocks[header].term, Some(Terminator::Unreachable)));
    let Terminator::Br { dest, .. } = func.blocks[entry].term.clone().unwrap() else {
        panic!("entry term changed shape");
    };
    assert_ne!(dest, header);
    assert_eq!(func.blocks[dest].insts.len(), 1, "entry target should be the rotated preheader");
    // The latch tests at the bottom and branches to itself/exit.
    assert_eq!(func.blocks[body].insts.len(), 2, "body computation + cloned test");
    match &func.blocks[body].term {
        Some(Terminator::CondBr { then_block, else_block, .. }) => {
            assert_eq!(*then_block, body);
            assert_eq!(*else_block, exit);
        }
        other => panic!("latch term: {other:?}"),
    }
    // Rotation itself is idempotent (the rotated loop's header is the
    // old body, which starts with computation, not a lone test).
    assert!(!rotate_loops(&mut func));
    let _ = &pass;
}

/// A body that uses the header parameter directly (not through a body
/// parameter), with no pass-through in the header edge arguments (the
/// frontend's usual shape): rotation synthesizes a body parameter for
/// it and still rotates.
#[test]
fn rotates_body_using_header_param_directly() {
    let sig = Signature::new(vec![Ty::int(32)], Ty::int(32));
    let (mut func, entry) = Function::new("f", sig);
    let n = param(&mut func, entry, Ty::int(32), 0);
    let header = func.push_block(vec![Ty::int(32)]);
    let iv = func.blocks[header].params[0];
    let body = func.push_block(vec![]);
    let exit = func.push_block(vec![Ty::int(32)]);
    let zero = func.push_const(Const::Int { bits: 32, value: 0 });
    func.blocks[entry].term = Some(Terminator::Br { dest: header, args: [zero].into_iter().collect() });
    let cond = emit(&mut func, header, InstKind::Icmp { pred: IcmpPred::Slt, lhs: iv, rhs: n }, Ty::Bool);
    func.blocks[header].term = Some(Terminator::CondBr {
        cond,
        then_block: body,
        else_block: exit,
        then_args: Default::default(),
        else_args: [iv].into_iter().collect(),
    });
    // Body reads the header param directly.
    let one = func.push_const(Const::Int { bits: 32, value: 1 });
    let bumped = emit(&mut func, body, InstKind::Add(iv, one), Ty::int(32));
    func.blocks[body].term = Some(Terminator::Br { dest: header, args: [bumped].into_iter().collect() });
    let eparam = func.blocks[exit].params[0];
    func.blocks[exit].term = Some(Terminator::Return { val: Some(eparam) });

    let mut pass = SimplifyCfg;
    let _ = pass.run(&mut func);
    let errors = verify_func(&func);
    assert!(errors.is_empty(), "verifier: {errors:?}");
    assert!(
        matches!(func.blocks[header].term, Some(Terminator::Unreachable)),
        "header should retire after rotation synthesizes the body parameter"
    );
}
