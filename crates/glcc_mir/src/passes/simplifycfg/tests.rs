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
    func.blocks[entry].term = Some(Terminator::Br {
        dest: header,
        args: [zero].into_iter().collect(),
    });
    let cond = emit(
        &mut func,
        header,
        InstKind::Icmp {
            pred: IcmpPred::Slt,
            lhs: iv,
            rhs: n,
        },
        Ty::Bool,
    );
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
    func.blocks[body].term = Some(Terminator::Br {
        dest: header,
        args: [next].into_iter().collect(),
    });
    let eparam = func.blocks[exit].params[0];
    func.blocks[exit].term = Some(Terminator::Return { val: Some(eparam) });

    let mut pass = RotateLoops;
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
    assert!(!pass.run(&mut func));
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
    func.blocks[entry].term = Some(Terminator::Br {
        dest: header,
        args: [zero].into_iter().collect(),
    });
    let cond = emit(
        &mut func,
        header,
        InstKind::Icmp {
            pred: IcmpPred::Slt,
            lhs: iv,
            rhs: n,
        },
        Ty::Bool,
    );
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
    func.blocks[body].term = Some(Terminator::Br {
        dest: header,
        args: [bumped].into_iter().collect(),
    });
    let eparam = func.blocks[exit].params[0];
    func.blocks[exit].term = Some(Terminator::Return { val: Some(eparam) });

    let mut pass = RotateLoops;
    let _ = pass.run(&mut func);
    let errors = verify_func(&func);
    assert!(errors.is_empty(), "verifier: {errors:?}");
    assert!(
        matches!(func.blocks[header].term, Some(Terminator::Unreachable)),
        "header should retire after rotation synthesizes the body parameter"
    );
}

/// An exit block that reads the header parameter directly (the
/// matmul shape: setup after the inner loop still names the inner
/// induction variable) rotates too, passing the parameter through
/// a synthesized exit parameter on both rotated edges.
#[test]
fn rotates_exit_using_header_param_directly() {
    let sig = Signature::new(vec![Ty::int(32)], Ty::int(32));
    let (mut func, entry) = Function::new("f", sig);
    let n = param(&mut func, entry, Ty::int(32), 0);
    let header = func.push_block(vec![Ty::int(32)]);
    let iv = func.blocks[header].params[0];
    let body = func.push_block(vec![Ty::int(32)]);
    let exit = func.push_block(vec![]);
    let zero = func.push_const(Const::Int { bits: 32, value: 0 });
    func.blocks[entry].term = Some(Terminator::Br {
        dest: header,
        args: [zero].into_iter().collect(),
    });
    let cond = emit(
        &mut func,
        header,
        InstKind::Icmp {
            pred: IcmpPred::Slt,
            lhs: iv,
            rhs: n,
        },
        Ty::Bool,
    );
    func.blocks[header].term = Some(Terminator::CondBr {
        cond,
        then_block: body,
        else_block: exit,
        then_args: [iv].into_iter().collect(),
        else_args: Default::default(),
    });
    let bparam = func.blocks[body].params[0];
    let one = func.push_const(Const::Int { bits: 32, value: 1 });
    let bumped = emit(&mut func, body, InstKind::Add(bparam, one), Ty::int(32));
    func.blocks[body].term = Some(Terminator::Br {
        dest: header,
        args: [bumped].into_iter().collect(),
    });
    // Exit reads the header parameter directly.
    let two = func.push_const(Const::Int { bits: 32, value: 2 });
    let doubled = emit(&mut func, exit, InstKind::Mul(iv, two), Ty::int(32));
    func.blocks[exit].term = Some(Terminator::Return { val: Some(doubled) });

    let mut pass = RotateLoops;
    let _ = pass.run(&mut func);
    let errors = verify_func(&func);
    assert!(errors.is_empty(), "verifier: {errors:?}");
    assert!(
        matches!(func.blocks[header].term, Some(Terminator::Unreachable)),
        "header should retire after rotation synthesizes the exit parameter"
    );
    assert_eq!(func.blocks[exit].params.len(), 1, "exit gains a pass-through parameter");
}

/// Both synthesized-parameter paths at once (the nested-loop shape):
/// the body reads one header parameter directly while the header
/// edge passes a constant for another slot, and the exit reads a
/// header parameter directly. The latch gains a body parameter and
/// the exit gains a parameter, so the latch self-edge must supply
/// the synthesized body parameter too.
#[test]
fn rotates_with_synthesized_body_and_exit_params() {
    let sig = Signature::new(vec![Ty::int(32)], Ty::int(32));
    let (mut func, entry) = Function::new("f", sig);
    let n = param(&mut func, entry, Ty::int(32), 0);
    let header = func.push_block(vec![Ty::int(32), Ty::int(32)]);
    let s = func.blocks[header].params[0];
    let iv = func.blocks[header].params[1];
    let body = func.push_block(vec![Ty::int(32), Ty::int(32)]);
    let exit = func.push_block(vec![]);
    let zero = func.push_const(Const::Int { bits: 32, value: 0 });
    func.blocks[entry].term = Some(Terminator::Br {
        dest: header,
        args: [zero, zero].into_iter().collect(),
    });
    let cond = emit(
        &mut func,
        header,
        InstKind::Icmp {
            pred: IcmpPred::Slt,
            lhs: iv,
            rhs: n,
        },
        Ty::Bool,
    );
    func.blocks[header].term = Some(Terminator::CondBr {
        cond,
        then_block: body,
        else_block: exit,
        then_args: [s, zero].into_iter().collect(),
        else_args: Default::default(),
    });
    let s_body = func.blocks[body].params[0];
    let s_next = emit(&mut func, body, InstKind::Add(s_body, iv), Ty::int(32));
    let one = func.push_const(Const::Int { bits: 32, value: 1 });
    let iv_next = emit(&mut func, body, InstKind::Add(iv, one), Ty::int(32));
    func.blocks[body].term = Some(Terminator::Br {
        dest: header,
        args: [s_next, iv_next].into_iter().collect(),
    });
    func.blocks[exit].term = Some(Terminator::Return { val: Some(s) });

    let mut pass = RotateLoops;
    assert!(pass.run(&mut func));
    let errors = verify_func(&func);
    assert!(errors.is_empty(), "verifier: {errors:?}");
    assert!(matches!(func.blocks[header].term, Some(Terminator::Unreachable)));
    assert_eq!(func.blocks[body].params.len(), 3, "body gains a pass-through for the direct header use");
    assert_eq!(func.blocks[exit].params.len(), 1, "exit gains a pass-through parameter");
}

/// A rotated-loop latch whose exit argument is computed in the body
/// (`s += t`, used nowhere else) sinks onto a fresh exit-edge block
/// instead of running every iteration.
#[test]
fn sinks_exit_only_branch_arg() {
    let sig = Signature::new(vec![Ty::int(32)], Ty::int(32));
    let (mut func, entry) = Function::new("f", sig);
    let body = func.push_block(vec![Ty::int(32), Ty::int(32)]);
    let exit = func.push_block(vec![Ty::int(32)]);
    let acc = func.blocks[body].params[0];
    let t = func.blocks[body].params[1];
    let zero = func.push_const(Const::Int { bits: 32, value: 0 });
    func.blocks[entry].term = Some(Terminator::Br {
        dest: body,
        args: [zero, zero].into_iter().collect(),
    });
    // Exit-only computation living in the latch.
    let sunk = emit(&mut func, body, InstKind::Add(acc, t), Ty::int(32));
    let one = func.push_const(Const::Int { bits: 32, value: 1 });
    let next_t = emit(&mut func, body, InstKind::Add(t, one), Ty::int(32));
    let ten = func.push_const(Const::Int { bits: 32, value: 10 });
    let cond = emit(
        &mut func,
        body,
        InstKind::Icmp {
            pred: IcmpPred::Slt,
            lhs: t,
            rhs: ten,
        },
        Ty::Bool,
    );
    func.blocks[body].term = Some(Terminator::CondBr {
        cond,
        then_block: body,
        else_block: exit,
        then_args: [acc, next_t].into_iter().collect(),
        else_args: [sunk].into_iter().collect(),
    });
    func.blocks[exit].term = Some(Terminator::Return {
        val: Some(func.blocks[exit].params[0]),
    });

    let mut pass = SinkBranchArgs;
    assert!(pass.run(&mut func));
    let errors = verify_func(&func);
    assert!(errors.is_empty(), "verifier: {errors:?}");

    // The exit arm now enters a fresh edge block that recomputes the
    // add and forwards to the original exit.
    let Terminator::CondBr { else_block, else_args, .. } = func.blocks[body].term.clone().unwrap() else {
        panic!("body term changed shape");
    };
    assert_ne!(else_block, exit);
    assert!(else_args.is_empty(), "edge block takes no arguments");
    assert_eq!(func.blocks[else_block].insts.len(), 1, "edge block recomputes the sunk add");
    assert!(matches!(func.blocks[else_block].term, Some(Terminator::Br { dest, .. }) if dest == exit));
    // Idempotent: the clone's sole use is an unconditional branch.
    assert!(!pass.run(&mut func));
}

/// A dedicated loop preheader (sole outside pred, empty, branching
/// straight into the header) must survive SimplifyCfg: threading it
/// away (parameterless header) or sinking it into its predecessor
/// (parameterized header, `merge_single_pred_blocks`) makes
/// InsertPreheaders recreate it every sweep, so the pipeline
/// fixpoint never settles.
#[test]
fn preserves_dedicated_preheaders() {
    // Parameterless header: trivial-block threading is the threat.
    let sig = Signature::new(vec![Ty::int(32)], Ty::Void);
    let (mut func, entry) = Function::new("f0", sig);
    let n = param(&mut func, entry, Ty::int(32), 0);
    let preheader = func.push_block(vec![]);
    let header = func.push_block(vec![]);
    let body = func.push_block(vec![]);
    let exit = func.push_block(vec![]);
    func.blocks[entry].term = Some(Terminator::Br {
        dest: preheader,
        args: Default::default(),
    });
    func.blocks[preheader].term = Some(Terminator::Br {
        dest: header,
        args: Default::default(),
    });
    let zero = func.push_const(Const::Int { bits: 32, value: 0 });
    let cond = emit(
        &mut func,
        header,
        InstKind::Icmp {
            pred: IcmpPred::Slt,
            lhs: zero,
            rhs: n,
        },
        Ty::Bool,
    );
    func.blocks[header].term = Some(Terminator::CondBr {
        cond,
        then_block: body,
        else_block: exit,
        then_args: Default::default(),
        else_args: Default::default(),
    });
    func.blocks[body].term = Some(Terminator::Br {
        dest: header,
        args: Default::default(),
    });
    func.blocks[exit].term = Some(Terminator::Return { val: None });

    let mut pass = SimplifyCfg;
    let _ = pass.run(&mut func);
    let errors = verify_func(&func);
    assert!(errors.is_empty(), "verifier: {errors:?}");
    assert!(
        matches!(&func.blocks[entry].term, Some(Terminator::Br { dest, .. }) if *dest == preheader),
        "parameterless preheader was threaded away"
    );
    assert!(matches!(&func.blocks[preheader].term, Some(Terminator::Br { dest, .. }) if *dest == header));

    // Parameterized header: single-pred sinking is the threat.
    let sig = Signature::new(vec![Ty::int(32)], Ty::Void);
    let (mut func, entry) = Function::new("f1", sig);
    let n = param(&mut func, entry, Ty::int(32), 0);
    let preheader = func.push_block(vec![Ty::int(32)]);
    let header = func.push_block(vec![Ty::int(32)]);
    let body = func.push_block(vec![Ty::int(32)]);
    let exit = func.push_block(vec![]);
    let zero = func.push_const(Const::Int { bits: 32, value: 0 });
    func.blocks[entry].term = Some(Terminator::Br {
        dest: preheader,
        args: [zero].into_iter().collect(),
    });
    let pre_iv = func.blocks[preheader].params[0];
    func.blocks[preheader].term = Some(Terminator::Br {
        dest: header,
        args: [pre_iv].into_iter().collect(),
    });
    let iv = func.blocks[header].params[0];
    let cond = emit(
        &mut func,
        header,
        InstKind::Icmp {
            pred: IcmpPred::Slt,
            lhs: iv,
            rhs: n,
        },
        Ty::Bool,
    );
    func.blocks[header].term = Some(Terminator::CondBr {
        cond,
        then_block: body,
        else_block: exit,
        then_args: [iv].into_iter().collect(),
        else_args: Default::default(),
    });
    let bparam = func.blocks[body].params[0];
    let one = func.push_const(Const::Int { bits: 32, value: 1 });
    let next = emit(&mut func, body, InstKind::Add(bparam, one), Ty::int(32));
    func.blocks[body].term = Some(Terminator::Br {
        dest: header,
        args: [next].into_iter().collect(),
    });
    func.blocks[exit].term = Some(Terminator::Return { val: None });

    let mut pass = SimplifyCfg;
    let _ = pass.run(&mut func);
    let errors = verify_func(&func);
    assert!(errors.is_empty(), "verifier: {errors:?}");
    assert!(
        matches!(&func.blocks[entry].term, Some(Terminator::Br { dest, .. }) if *dest == preheader),
        "parameterized preheader was sunk into its predecessor"
    );
}
