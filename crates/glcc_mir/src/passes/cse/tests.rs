use super::*;
use crate::ir::{Block, Const, Def, InstData, MemFlags, Terminator, ValueData};
use crate::ty::{FloatKind, Signature};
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

fn iconst(func: &mut Function, bits: u32, value: i128) -> Value {
    func.push_const(Const::Int { bits, value })
}

fn returned(func: &Function) -> Value {
    for block in func.blocks.iter() {
        if let Some(Terminator::Return { val: Some(v) }) = &block.term {
            return *v;
        }
    }
    panic!("no value return in {func:?}");
}

fn run(func: &mut Function) -> bool {
    let changed = Cse::default().run(func);
    let errors = verify_func(func);
    assert!(errors.is_empty(), "verifier: {errors:?}");
    changed
}

fn block_insts(func: &Function, block: Block) -> Vec<Inst> {
    func.blocks[block].insts.clone()
}

fn int_func() -> (Function, Block, Value, Value) {
    let sig = Signature::new(vec![Ty::int(32), Ty::int(32)], Ty::int(32));
    let (mut func, entry) = Function::new("f", sig);
    let a = param(&mut func, entry, Ty::int(32), 0);
    let b = param(&mut func, entry, Ty::int(32), 1);
    (func, entry, a, b)
}

#[test]
fn merges_duplicate_in_one_block() {
    let (mut func, entry, a, b) = int_func();
    let first = emit(&mut func, entry, InstKind::Add(a, b), Ty::int(32));
    let second = emit(&mut func, entry, InstKind::Add(a, b), Ty::int(32));
    let sum = emit(&mut func, entry, InstKind::Add(first, second), Ty::int(32));
    func.blocks[entry].term = Some(Terminator::Return { val: Some(sum) });
    assert!(run(&mut func));
    // Both operands of the sum now name the first addition.
    let inst = crate::ir::Inst::from_usize(0);
    let _ = inst;
    let Some(inst) = def_inst(&func, sum) else {
        panic!("sum has no defining instruction");
    };
    match &func.insts[inst].kind {
        InstKind::Add(x, y) => {
            assert_eq!(*x, first);
            assert_eq!(*y, first);
        }
        other => panic!("expected add, got {other:?}"),
    }
    assert_eq!(block_insts(&func, entry).len(), 2, "duplicate must leave the block");
    assert!(!run(&mut func), "second run is a no-op");
}

#[test]
fn merges_commutative_operands() {
    let (mut func, entry, a, b) = int_func();
    let first = emit(&mut func, entry, InstKind::Add(a, b), Ty::int(32));
    let second = emit(&mut func, entry, InstKind::Add(b, a), Ty::int(32));
    let sum = emit(&mut func, entry, InstKind::Add(first, second), Ty::int(32));
    func.blocks[entry].term = Some(Terminator::Return { val: Some(sum) });
    assert!(run(&mut func));
    let Some(inst) = def_inst(&func, sum) else {
        panic!("sum has no defining instruction");
    };
    match &func.insts[inst].kind {
        InstKind::Add(x, y) => assert_eq!(*x, *y),
        other => panic!("expected add, got {other:?}"),
    }
}

#[test]
fn keeps_ordered_comparisons_apart() {
    // `a < b` and `b < a` differ, so they must not merge.
    let (mut func, entry, a, b) = int_func();
    let lt = emit(
        &mut func,
        entry,
        InstKind::Icmp {
            pred: IcmpPred::Slt,
            lhs: a,
            rhs: b,
        },
        Ty::Bool,
    );
    let gt = emit(
        &mut func,
        entry,
        InstKind::Icmp {
            pred: IcmpPred::Slt,
            lhs: b,
            rhs: a,
        },
        Ty::Bool,
    );
    let sum = emit(&mut func, entry, InstKind::Xor(lt, gt), Ty::Bool);
    func.blocks[entry].term = Some(Terminator::Return { val: Some(sum) });
    assert!(!run(&mut func));
}

#[test]
fn merges_across_dominating_blocks() {
    let (mut func, entry, a, b) = int_func();
    let first = emit(&mut func, entry, InstKind::Add(a, b), Ty::int(32));
    let body = func.push_block(vec![]);
    func.blocks[entry].term = Some(Terminator::Br {
        dest: body,
        args: Default::default(),
    });
    let second = emit(&mut func, body, InstKind::Add(a, b), Ty::int(32));
    func.blocks[body].term = Some(Terminator::Return { val: Some(second) });
    assert!(run(&mut func));
    assert_eq!(returned(&func), first);
    assert!(block_insts(&func, body).is_empty());
}

#[test]
fn keeps_sibling_branch_expressions_apart() {
    // Neither arm dominates the other, so both additions stay.
    let sig = Signature::new(vec![Ty::int(32), Ty::int(32), Ty::Bool], Ty::int(32));
    let (mut func, entry) = Function::new("f", sig);
    let a = param(&mut func, entry, Ty::int(32), 0);
    let b = param(&mut func, entry, Ty::int(32), 1);
    let cond = param(&mut func, entry, Ty::Bool, 2);
    let then_block = func.push_block(vec![]);
    let else_block = func.push_block(vec![]);
    let merge = func.push_block(vec![Ty::int(32)]);
    func.blocks[entry].term = Some(Terminator::CondBr {
        cond,
        then_block,
        else_block,
        then_args: Default::default(),
        else_args: Default::default(),
    });
    let t1 = emit(&mut func, then_block, InstKind::Add(a, b), Ty::int(32));
    func.blocks[then_block].term = Some(Terminator::Br {
        dest: merge,
        args: [t1].into_iter().collect(),
    });
    let t2 = emit(&mut func, else_block, InstKind::Add(a, b), Ty::int(32));
    func.blocks[else_block].term = Some(Terminator::Br {
        dest: merge,
        args: [t2].into_iter().collect(),
    });
    let merged = func.blocks[merge].params[0];
    func.blocks[merge].term = Some(Terminator::Return { val: Some(merged) });
    assert!(!run(&mut func));
    assert_eq!(block_insts(&func, then_block).len(), 1);
    assert_eq!(block_insts(&func, else_block).len(), 1);
}

#[test]
fn does_not_merge_memory_reads() {
    // A load sees whatever the last store left; only one alias
    // analysis could say the two loads agree.
    let sig = Signature::new(vec![Ty::ptr(Ty::int(32))], Ty::int(32));
    let (mut func, entry) = Function::new("f", sig);
    let p = param(&mut func, entry, Ty::ptr(Ty::int(32)), 0);
    let l1 = emit(
        &mut func,
        entry,
        InstKind::Load {
            addr: p,
            flags: crate::ir::MemFlags::plain(),
        },
        Ty::int(32),
    );
    let l2 = emit(
        &mut func,
        entry,
        InstKind::Load {
            addr: p,
            flags: crate::ir::MemFlags::plain(),
        },
        Ty::int(32),
    );
    let sum = emit(&mut func, entry, InstKind::Add(l1, l2), Ty::int(32));
    func.blocks[entry].term = Some(Terminator::Return { val: Some(sum) });
    assert!(!run(&mut func));
}

#[test]
fn does_not_merge_va_args() {
    // Each `VaArg` advances the list; merging two would drop one
    // advance.
    let ap_ty = Ty::BuiltinVaList { size: 24, align: 8 };
    let sig = Signature::new(vec![Ty::ptr(ap_ty.clone())], Ty::int(32));
    let (mut func, entry) = Function::new("f", sig);
    let ap = param(&mut func, entry, Ty::ptr(ap_ty), 0);
    let v1 = emit(&mut func, entry, InstKind::VaArg { ap }, Ty::int(32));
    let v2 = emit(&mut func, entry, InstKind::VaArg { ap }, Ty::int(32));
    let sum = emit(&mut func, entry, InstKind::Add(v1, v2), Ty::int(32));
    func.blocks[entry].term = Some(Terminator::Return { val: Some(sum) });
    assert!(!run(&mut func));
}

#[test]
fn merges_identical_geps() {
    let sig = Signature::new(vec![Ty::ptr(Ty::int(32)), Ty::int(32)], Ty::int(32));
    let (mut func, entry) = Function::new("f", sig);
    let base = param(&mut func, entry, Ty::ptr(Ty::int(32)), 0);
    let index = param(&mut func, entry, Ty::int(32), 1);
    let indices: SmallVec<[GepIndex; 4]> = [GepIndex::Index(index)].into_iter().collect();
    let g1 = emit(&mut func, entry, InstKind::GetElementPtr { base, indices: indices.clone() }, Ty::ptr(Ty::int(32)));
    let g2 = emit(&mut func, entry, InstKind::GetElementPtr { base, indices }, Ty::ptr(Ty::int(32)));
    let p1 = emit(&mut func, entry, InstKind::PtrToInt(g1), Ty::int(64));
    let p2 = emit(&mut func, entry, InstKind::PtrToInt(g2), Ty::int(64));
    let diff = emit(&mut func, entry, InstKind::Sub(p1, p2), Ty::int(64));
    func.blocks[entry].term = Some(Terminator::Return { val: Some(diff) });
    assert!(run(&mut func));
    // Both ptrtoint's now name the first GEP, and the subtraction
    // of a value with itself dies to inst-combine/DCE later.
    let Some(sub) = def_inst(&func, diff) else {
        panic!("difference has no defining instruction");
    };
    match &func.insts[sub].kind {
        InstKind::Sub(x, y) => {
            assert_eq!(*x, *y, "both sides must share the first GEP's address");
            let x = def_inst(&func, *x).expect("ptrtoint");
            match &func.insts[x].kind {
                InstKind::PtrToInt(g) => assert_eq!(*g, g1),
                other => panic!("expected ptrtoint, got {other:?}"),
            }
        }
        other => panic!("expected sub, got {other:?}"),
    }
}

#[test]
fn merges_selects_and_unary_ops() {
    let (mut func, entry, a, b) = int_func();
    let cond = iconst(&mut func, 1, 1);
    let s1 = emit(&mut func, entry, InstKind::Select { cond, then_val: a, else_val: b }, Ty::int(32));
    let neg1 = emit(&mut func, entry, InstKind::Neg(a), Ty::int(32));
    let neg2 = emit(&mut func, entry, InstKind::Neg(a), Ty::int(32));
    let s2 = emit(&mut func, entry, InstKind::Select { cond, then_val: a, else_val: b }, Ty::int(32));
    let sum1 = emit(&mut func, entry, InstKind::Add(s1, s2), Ty::int(32));
    let sum = emit(&mut func, entry, InstKind::Add(sum1, neg1), Ty::int(32));
    func.blocks[entry].term = Some(Terminator::Return { val: Some(sum) });
    assert!(run(&mut func));
    assert_eq!(block_insts(&func, entry).len(), 4, "one select, one neg, two adds");
    let _ = neg2;
}

#[test]
fn distinguishes_result_types() {
    // `zext x` to i32 and to i64 are different expressions.
    let sig = Signature::new(vec![Ty::int(8)], Ty::int(64));
    let (mut func, entry) = Function::new("f", sig);
    let x = param(&mut func, entry, Ty::int(8), 0);
    let z32 = emit(&mut func, entry, InstKind::Zext(x), Ty::int(32));
    let z64 = emit(&mut func, entry, InstKind::Zext(x), Ty::int(64));
    let wide = emit(&mut func, entry, InstKind::Zext(z32), Ty::int(64));
    let sum = emit(&mut func, entry, InstKind::Add(wide, z64), Ty::int(64));
    func.blocks[entry].term = Some(Terminator::Return { val: Some(sum) });
    assert!(!run(&mut func));
}

#[test]
fn merges_float_binops_commutatively() {
    let sig = Signature::new(vec![Ty::Float(FloatKind::F64), Ty::Float(FloatKind::F64)], Ty::Float(FloatKind::F64));
    let (mut func, entry) = Function::new("f", sig);
    let a = param(&mut func, entry, Ty::Float(FloatKind::F64), 0);
    let b = param(&mut func, entry, Ty::Float(FloatKind::F64), 1);
    let m1 = emit(&mut func, entry, InstKind::FMul(a, b), Ty::Float(FloatKind::F64));
    let m2 = emit(&mut func, entry, InstKind::FMul(b, a), Ty::Float(FloatKind::F64));
    let sum = emit(&mut func, entry, InstKind::FAdd(m1, m2), Ty::Float(FloatKind::F64));
    func.blocks[entry].term = Some(Terminator::Return { val: Some(sum) });
    assert!(run(&mut func));
    let Some(inst) = def_inst(&func, sum) else {
        panic!("sum has no defining instruction");
    };
    match &func.insts[inst].kind {
        InstKind::FAdd(x, y) => assert_eq!(*x, *y),
        other => panic!("expected fadd, got {other:?}"),
    }
}

#[test]
fn merges_duplicate_vector_and_mulh_expressions() {
    let vty = Ty::vector_shape(Ty::int(32), 4);
    let sig = Signature::new(vec![Ty::int(32), vty.clone()], vty.clone());
    let (mut func, entry) = Function::new("f", sig);
    let x = param(&mut func, entry, Ty::int(32), 0);
    let _v = param(&mut func, entry, vty.clone(), 1);
    let s1 = emit(&mut func, entry, InstKind::Splat(x), vty.clone());
    let s2 = emit(&mut func, entry, InstKind::Splat(x), vty.clone());
    let e1 = emit(&mut func, entry, InstKind::ExtractLane { vec: s1, lane: 2 }, Ty::int(32));
    let e2 = emit(&mut func, entry, InstKind::ExtractLane { vec: s2, lane: 2 }, Ty::int(32));
    let sum = emit(&mut func, entry, InstKind::Add(e1, e2), Ty::int(32));
    func.blocks[entry].term = Some(Terminator::Return { val: Some(sum) });
    assert!(run(&mut func));
    let Some(inst) = def_inst(&func, sum) else {
        panic!("sum has no defining instruction");
    };
    match &func.insts[inst].kind {
        InstKind::Add(a, b) => assert_eq!(a, b),
        other => panic!("expected add, got {other:?}"),
    }
}

fn call_count(func: &Function) -> usize {
    func.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|&&inst| matches!(func.insts[inst].kind, InstKind::Call { .. }))
        .count()
}

/// A one-argument callee whose body doubles its argument.
fn doubling_callee() -> Function {
    let sig = Signature::new(vec![Ty::int(32)], Ty::int(32));
    let (mut func, entry) = Function::new("double", sig);
    let x = param(&mut func, entry, Ty::int(32), 0);
    let doubled = emit(&mut func, entry, InstKind::Add(x, x), Ty::int(32));
    func.blocks[entry].term = Some(Terminator::Return { val: Some(doubled) });
    func
}

/// A caller that calls `callee` twice with the same argument.
fn twice_calling_caller(callee: Func, arg_ty: Ty, arg: impl Fn(&mut Function, Block) -> Value) -> (Function, Value) {
    let sig = Signature::new(vec![arg_ty.clone()], Ty::int(32));
    let (mut func, entry) = Function::new("caller", sig);
    let a = arg(&mut func, entry);
    let first = emit(&mut func, entry, InstKind::Call { callee, args: [a].into_iter().collect() }, Ty::int(32));
    let second = emit(&mut func, entry, InstKind::Call { callee, args: [a].into_iter().collect() }, Ty::int(32));
    let sum = emit(&mut func, entry, InstKind::Add(first, second), Ty::int(32));
    func.blocks[entry].term = Some(Terminator::Return { val: Some(sum) });
    (func, first)
}

#[test]
fn pure_call_cse_merges_identical_calls_to_a_pure_callee() {
    let mut module = Module::new();
    let callee = module.push_func(doubling_callee());
    let (caller, first) = twice_calling_caller(callee, Ty::int(32), |func, _entry| iconst(func, 32, 34));
    let caller_id = module.push_func(caller);

    // The plain function pass has no purity knowledge and must not merge.
    assert!(!Cse::default().run(&mut module.funcs[caller_id]), "plain Cse never merges calls");

    assert!(PureCallCse.run(&mut module));
    let func = &module.funcs[caller_id];
    let errors = verify_func(func);
    assert!(errors.is_empty(), "verifier: {errors:?}");
    assert_eq!(call_count(func), 1, "second identical call merged into the first");
    let returned = returned(func);
    let Some(inst) = def_inst(func, returned) else {
        panic!("sum has no defining instruction");
    };
    match &func.insts[inst].kind {
        InstKind::Add(a, b) => assert_eq!((a, b), (&first, &first)),
        other => panic!("expected add, got {other:?}"),
    }
    assert!(!PureCallCse.run(&mut module), "second run is a no-op");
}

#[test]
fn pure_call_cse_leaves_calls_to_a_storing_callee_alone() {
    let sig = Signature::new(vec![Ty::ptr(Ty::int(32))], Ty::int(32));
    let (mut impure, entry) = Function::new("store_and_return", sig);
    let p = param(&mut impure, entry, Ty::ptr(Ty::int(32)), 0);
    let one = iconst(&mut impure, 32, 1);
    emit(
        &mut impure,
        entry,
        InstKind::Store {
            addr: p,
            val: one,
            flags: MemFlags::plain(),
        },
        Ty::Void,
    );
    impure.blocks[entry].term = Some(Terminator::Return { val: Some(one) });

    let mut module = Module::new();
    let callee = module.push_func(impure);
    let (caller, _first) = twice_calling_caller(callee, Ty::ptr(Ty::int(32)), |func, entry| {
        param(func, entry, Ty::ptr(Ty::int(32)), 0)
    });
    let caller_id = module.push_func(caller);

    assert!(!pure_functions(&module).contains(&callee), "a storing callee is not pure");
    assert!(!PureCallCse.run(&mut module), "impure calls never merge");
    assert_eq!(call_count(&module.funcs[caller_id]), 2);
}

#[test]
fn pure_functions_includes_a_self_recursive_pure_callee() {
    let sig = Signature::new(vec![Ty::int(32)], Ty::int(32));
    let (mut func, entry) = Function::new("selfish", sig);
    let x = param(&mut func, entry, Ty::int(32), 0);
    // The callee gets id 0 as the module's first function.
    let doubled = emit(&mut func, entry, InstKind::Add(x, x), Ty::int(32));
    let recursive = emit(
        &mut func,
        entry,
        InstKind::Call {
            callee: Func::from_usize(0),
            args: [x].into_iter().collect(),
        },
        Ty::int(32),
    );
    let sum = emit(&mut func, entry, InstKind::Add(doubled, recursive), Ty::int(32));
    func.blocks[entry].term = Some(Terminator::Return { val: Some(sum) });

    let mut module = Module::new();
    module.push_func(func);
    assert!(pure_functions(&module).contains(&Func::from_usize(0)), "greatest fixpoint keeps the recursive callee pure");
}

fn def_inst(func: &Function, v: Value) -> Option<Inst> {
    match &func.values[v].def {
        Def::Inst(i) if i.index() < func.insts.len() => Some(*i),
        _ => None,
    }
}
