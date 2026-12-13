use super::*;
use crate::ir::{Block, Const, Def, Func, Function, Inst, InstData, InstKind, Terminator, Value, ValueData};
use crate::ty::{Signature, Ty};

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

fn returned(func: &Function) -> Value {
    let Terminator::Return { val: Some(value) } = func.blocks[func.entry].term.clone().unwrap() else {
        panic!("expected a value return");
    };
    value
}

#[test]
fn pipeline_composes_constants_and_strength_reduction() {
    let mut module = Module::new();
    let constant = module.push_global("constant", Ty::int(32), Some(Const::Int { bits: 32, value: 4 }));
    module.globals[constant].local = true;
    let dead_global = module.push_global("unused", Ty::int(32), Some(Const::Int { bits: 32, value: 9 }));
    module.globals[dead_global].local = true;

    let sig = Signature::new(vec![], Ty::int(32));
    let (mut func, entry) = Function::new("read_twice", sig.clone());
    let addr = emit(&mut func, entry, InstKind::GlobalAddr { global: constant }, Ty::ptr(Ty::int(32)));
    let left = emit(&mut func, entry, InstKind::Load { addr, flags: Default::default() }, Ty::int(32));
    let right = emit(&mut func, entry, InstKind::Load { addr, flags: Default::default() }, Ty::int(32));
    let sum = emit(&mut func, entry, InstKind::Add(left, right), Ty::int(32));
    func.blocks[entry].term = Some(Terminator::Return { val: Some(sum) });
    module.push_func(func);

    let (mut dead, dead_entry) = Function::new("unused_function", sig);
    let zero = dead.push_const(Const::Int { bits: 32, value: 0 });
    dead.blocks[dead_entry].term = Some(Terminator::Return { val: Some(zero) });
    dead.local = true;
    module.push_func(dead);

    optimize(&mut module, OptLevel::Speed);

    assert_eq!(module.funcs.len(), 1);
    assert_eq!(module.funcs[0].name, "read_twice");
    assert!(module.globals.is_empty(), "the constant was fully propagated");
    assert_eq!(module.funcs[0].const_value(returned(&module.funcs[0])), Some(&Const::Int { bits: 32, value: 8 }));
    assert!(crate::verify::verify_module(&module).is_empty());
}

/// Caller invoking `helper` (a chain of `insts` adds) `calls`
/// times; `local` marks the helper internal-linkage.
fn inline_case(insts: usize, calls: usize, local: bool) -> (Module, Func, Func) {
    let mut module = Module::new();
    let sig = Signature::new(vec![Ty::int(32)], Ty::int(32));

    let (mut helper, helper_entry) = Function::new("helper", sig.clone());
    let mut value = helper.values.push(ValueData {
        ty: Ty::int(32),
        def: Def::Param(helper_entry, 0),
    });
    helper.blocks[helper_entry].params.push(value);
    for _ in 0..insts {
        let one = helper.push_const(Const::Int { bits: 32, value: 1 });
        value = emit(&mut helper, helper_entry, InstKind::Add(value, one), Ty::int(32));
    }
    helper.blocks[helper_entry].term = Some(Terminator::Return { val: Some(value) });
    helper.local = local;
    let helper_id = module.push_func(helper);

    let (mut caller, caller_entry) = Function::new("caller", Signature::new(vec![], Ty::int(32)));
    let arg = caller.push_const(Const::Int { bits: 32, value: 41 });
    let mut results = Vec::new();
    for _ in 0..calls {
        let call = emit(
            &mut caller,
            caller_entry,
            InstKind::Call {
                callee: helper_id,
                args: [arg].into_iter().collect(),
            },
            Ty::int(32),
        );
        results.push(call);
    }
    let sum = results
        .into_iter()
        .reduce(|a, b| emit(&mut caller, caller_entry, InstKind::Add(a, b), Ty::int(32)))
        .expect("calls");
    caller.blocks[caller_entry].term = Some(Terminator::Return { val: Some(sum) });
    let caller_id = module.push_func(caller);
    (module, helper_id, caller_id)
}

fn calls_helper(module: &Module, caller: Func, helper: Func) -> bool {
    let func = &module.funcs[caller];
    func.blocks
        .iter()
        .flat_map(|block| block.insts.iter())
        .any(|inst| matches!(func.insts[*inst].kind, InstKind::Call { callee, .. } if callee == helper))
}

#[test]
fn inline_budgets_differ_by_level() {
    // A 20-instruction helper called twice: inside the `-O1`
    // budget (32) and `-O2` (64), outside the `-Os` multi-site
    // budget (12).
    for (level, inlines) in [(OptLevel::One, true), (OptLevel::Speed, true), (OptLevel::Size, false), (OptLevel::MinSize, false)] {
        let (mut module, helper, caller) = inline_case(20, 2, false);
        optimize(&mut module, level);
        assert_eq!(!calls_helper(&module, caller, helper), inlines, "{level:?}");
        assert!(crate::verify::verify_module(&module).is_empty(), "{level:?}");
    }
}

#[test]
fn size_levels_do_not_duplicate_external_single_use_callees() {
    // One call site, 100 instructions: `-O2` inlines it, but the
    // size levels only spend the single-site budget on internal
    // callees, so an external body is not duplicated.
    let (mut module, helper, caller) = inline_case(100, 1, false);
    optimize(&mut module, OptLevel::Speed);
    assert!(!calls_helper(&module, caller, helper), "-O2 inlines the single-use body");

    let (mut module, helper, caller) = inline_case(100, 1, false);
    optimize(&mut module, OptLevel::Size);
    assert!(calls_helper(&module, caller, helper), "-Os keeps the external call");

    // The internal twin does inline at `-Os` (and is then swept,
    // shifting function indices, so look the caller up by name).
    let (mut module, _helper, _caller) = inline_case(100, 1, true);
    optimize(&mut module, OptLevel::Size);
    let caller = module.funcs.iter().find(|func| func.name == "caller").expect("caller survives");
    let calls = caller
        .blocks
        .iter()
        .flat_map(|block| block.insts.iter())
        .filter(|inst| matches!(caller.insts[**inst].kind, InstKind::Call { .. }))
        .count();
    assert_eq!(calls, 0, "-Os inlines the internal single-use body");
    assert!(crate::verify::verify_module(&module).is_empty());
}

#[test]
fn pipeline_removes_inlined_and_propagated_internal_definitions() {
    let mut module = Module::new();
    let sig = Signature::new(vec![], Ty::int(32));

    let (mut helper, helper_entry) = Function::new("helper", sig.clone());
    let seven = helper.push_const(Const::Int { bits: 32, value: 7 });
    helper.blocks[helper_entry].term = Some(Terminator::Return { val: Some(seven) });
    helper.local = true;
    let helper_id = module.push_func(helper);

    let (mut caller, caller_entry) = Function::new("caller", sig.clone());
    let call = emit(
        &mut caller,
        caller_entry,
        InstKind::Call {
            callee: helper_id,
            args: Default::default(),
        },
        Ty::int(32),
    );
    caller.blocks[caller_entry].term = Some(Terminator::Return { val: Some(call) });
    module.push_func(caller);

    let seed = module.push_global("seed", Ty::int(32), Some(Const::Int { bits: 32, value: 17 }));
    module.globals[seed].local = true;
    let (mut reader, reader_entry) = Function::new("read_seed", sig);
    let addr = emit(&mut reader, reader_entry, InstKind::GlobalAddr { global: seed }, Ty::ptr(Ty::int(32)));
    let loaded = emit(&mut reader, reader_entry, InstKind::Load { addr, flags: Default::default() }, Ty::int(32));
    reader.blocks[reader_entry].term = Some(Terminator::Return { val: Some(loaded) });
    module.push_func(reader);

    optimize(&mut module, OptLevel::Speed);

    assert_eq!(module.funcs.len(), 2);
    assert!(module.globals.is_empty(), "the propagated static was dead");
    let caller = module.funcs.iter().find(|func| func.name == "caller").expect("caller survives");
    let reader = module.funcs.iter().find(|func| func.name == "read_seed").expect("reader survives");
    assert_eq!(caller.const_value(returned(caller)), Some(&Const::Int { bits: 32, value: 7 }));
    assert_eq!(reader.const_value(returned(reader)), Some(&Const::Int { bits: 32, value: 17 }));
    assert!(crate::verify::verify_module(&module).is_empty());
}

#[test]
fn o0_pipeline_folds_asm_operands_but_keeps_debug_slots() {
    // At `-O0` an `always_inline` helper's `"i"` asm operand must
    // still materialize (inlined, then folded through its spill
    // slot), while a declared variable's slot — a DWARF home —
    // must survive promotion.
    let mut module = Module::new();
    let helper_sig = Signature::new(vec![Ty::int(32)], Ty::int(32));
    let (mut helper, hentry) = Function::new("has_bit", helper_sig);
    helper.inline = true;
    helper.local = true;
    let bit = helper.values.push(ValueData {
        ty: Ty::int(32),
        def: Def::Param(hentry, 0),
    });
    helper.blocks[hentry].params.push(bit);
    let bit_slot = emit(&mut helper, hentry, InstKind::Alloca { pointee: Ty::int(32), count: 1 }, Ty::ptr(Ty::int(32)));
    let store = helper.insts.push(InstData {
        block: hentry,
        kind: InstKind::Store { addr: bit_slot, val: bit, flags: Default::default() },
        result: None,
        loc: None,
    });
    helper.blocks[hentry].insts.push(store);
    let out_slot = emit(&mut helper, hentry, InstKind::Alloca { pointee: Ty::int(32), count: 1 }, Ty::ptr(Ty::int(32)));
    let loaded_bit = emit(&mut helper, hentry, InstKind::Load { addr: bit_slot, flags: Default::default() }, Ty::int(32));
    let asm = crate::ir::AsmBlock {
        template: "mov %1, %0".to_string(),
        operands: vec![
            crate::ir::AsmOperand {
                value: out_slot,
                constraint: "=r".to_string(),
                ty: Ty::int(32),
                tie: None,
                name: None,
            },
            crate::ir::AsmOperand {
                value: loaded_bit,
                constraint: "i".to_string(),
                ty: Ty::int(32),
                tie: None,
                name: None,
            },
        ],
        outputs: 1,
        clobbers: Vec::new(),
        labels: Vec::new(),
        is_volatile: true,
        is_basic: false,
    };
    let inst = helper.insts.push(InstData {
        block: hentry,
        kind: InstKind::InlineAsm { block: Box::new(asm) },
        result: None,
        loc: None,
    });
    helper.blocks[hentry].insts.push(inst);
    let out = emit(&mut helper, hentry, InstKind::Load { addr: out_slot, flags: Default::default() }, Ty::int(32));
    helper.blocks[hentry].term = Some(Terminator::Return { val: Some(out) });
    let helper_id = module.push_func(helper);

    let (mut caller, centry) = Function::new("caller", Signature::new(vec![], Ty::int(32)));
    let home = emit(&mut caller, centry, InstKind::Alloca { pointee: Ty::int(32), count: 1 }, Ty::ptr(Ty::int(32)));
    let nine = caller.push_const(Const::Int { bits: 32, value: 9 });
    let store = caller.insts.push(InstData {
        block: centry,
        kind: InstKind::Store { addr: home, val: nine, flags: Default::default() },
        result: None,
        loc: None,
    });
    caller.blocks[centry].insts.push(store);
    let two = caller.push_const(Const::Int { bits: 32, value: 2 });
    let called = emit(&mut caller, centry, InstKind::Call { callee: helper_id, args: [two].into_iter().collect() }, Ty::int(32));
    let from_home = emit(&mut caller, centry, InstKind::Load { addr: home, flags: Default::default() }, Ty::int(32));
    let sum = emit(&mut caller, centry, InstKind::Add(from_home, called), Ty::int(32));
    caller.blocks[centry].term = Some(Terminator::Return { val: Some(sum) });
    caller.debug = Some(crate::debug::FunctionDebug {
        vars: vec![crate::debug::VarDebug {
            name: Some("x".to_string()),
            decl: None,
            debug_ty: None,
            home: crate::debug::VarHome::Slot(home),
        }],
        ..Default::default()
    });
    module.push_func(caller);

    optimize(&mut module, OptLevel::None);

    assert!(crate::verify::verify_module(&module).is_empty(), "verifier: {:?}", crate::verify::verify_module(&module));
    assert_eq!(module.funcs.len(), 1, "inlined local helper is swept");
    let caller = &module.funcs[0];
    assert_eq!(caller.name, "caller");
    let operand = caller
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .find_map(|inst| match &caller.insts[*inst].kind {
            InstKind::InlineAsm { block } => Some(block.operands[1].value),
            _ => None,
        })
        .expect("asm survives inlining");
    assert_eq!(caller.const_value(operand), Some(&Const::Int { bits: 32, value: 2 }), "asm operand folded to a constant");
    assert!(
        caller.blocks.iter().flat_map(|b| b.insts.iter()).any(|inst| matches!(&caller.insts[*inst].kind, InstKind::Alloca { .. } if caller.insts[*inst].result == Some(home))),
        "debug-home slot survives -O0 promotion"
    );
}
