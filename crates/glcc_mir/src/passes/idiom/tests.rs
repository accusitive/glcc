use super::*;
use crate::ir::{Const, Def, Function, Inst, MemFlags, Terminator, ValueData};
use crate::ty::Ty;
use crate::verify::verify_func;
use smallvec::smallvec;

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
    let inst = func.insts.push(InstData {
        block,
        kind,
        result: None,
        loc: None,
    });
    func.blocks[block].insts.push(inst);
}

fn iconst(func: &mut Function, bits: u32, value: i128) -> Value {
    func.push_const(Const::Int { bits, value })
}

/// `for (i = 0; i < n; i++) dst[i] = src[i]` over two allocas (or one
/// when `same` is set, for the overlapping negative test).
fn module_with_copy_loop(same: bool) -> (Module, crate::ir::Func) {
    let mut module = Module::new();
    let sig = Signature::new(vec![], Ty::Void);
    let (mut func, entry) = Function::new("f", sig);
    let dst = emit(&mut func, entry, InstKind::Alloca { pointee: Ty::int(8), count: 1 }, Ty::ptr(Ty::int(8)));
    let src = if same {
        dst
    } else {
        emit(&mut func, entry, InstKind::Alloca { pointee: Ty::int(8), count: 1 }, Ty::ptr(Ty::int(8)))
    };
    let header = func.push_block(vec![Ty::int(32)]);
    let iv = func.blocks[header].params[0];
    func.blocks[entry].term = Some(Terminator::Br {
        dest: header,
        args: smallvec![iconst(&mut func, 32, 0)],
    });
    let body = func.push_block(vec![]);
    let exit = func.push_block(vec![Ty::int(32)]);
    let bound = iconst(&mut func, 32, 65536);
    let cond = emit(
        &mut func,
        header,
        InstKind::Icmp {
            pred: IcmpPred::Slt,
            lhs: iv,
            rhs: bound,
        },
        Ty::Bool,
    );
    func.blocks[header].term = Some(Terminator::CondBr {
        cond,
        then_block: body,
        else_block: exit,
        then_args: smallvec![],
        else_args: smallvec![iv],
    });
    let addr_of = |func: &mut Function, base: Value| {
        let base_i = emit(func, body, InstKind::PtrToInt(base), Ty::int(64));
        let iv64 = emit(func, body, InstKind::Sext(iv), Ty::int(64));
        let a = emit(func, body, InstKind::Add(base_i, iv64), Ty::int(64));
        emit(func, body, InstKind::IntToPtr(a), Ty::ptr(Ty::int(8)))
    };
    let saddr = addr_of(&mut func, src);
    let loaded = emit(
        &mut func,
        body,
        InstKind::Load {
            addr: saddr,
            flags: MemFlags::plain(),
        },
        Ty::int(8),
    );
    let daddr = addr_of(&mut func, dst);
    emit_unit(
        &mut func,
        body,
        InstKind::Store {
            addr: daddr,
            val: loaded,
            flags: MemFlags::plain(),
        },
    );
    let one = iconst(&mut func, 32, 1);
    let next = emit(&mut func, body, InstKind::Add(iv, one), Ty::int(32));
    func.blocks[body].term = Some(Terminator::Br {
        dest: header,
        args: smallvec![next],
    });
    func.blocks[exit].term = Some(Terminator::Return { val: None });
    let id = module.funcs.push(func);
    (module, id)
}

fn has_memcpy_call(module: &Module, func_id: crate::ir::Func) -> bool {
    let f = &module.funcs[func_id];
    f.blocks.iter().flat_map(|b| &b.insts).any(|&i| {
        matches!(&f.insts[i].kind, InstKind::CallExtern { target, .. }
            if module.externs[*target].name == "memcpy")
    })
}

#[test]
fn copy_loop_becomes_memcpy_call() {
    let (mut module, id) = module_with_copy_loop(false);
    let mut pass = LoopIdiom { enabled: true };
    assert!(pass.run(&mut module), "expected the copy loop to be recognized");
    assert!(has_memcpy_call(&module, id), "expected a memcpy call");
    let errors = verify_func(&module.funcs[id]);
    assert!(errors.is_empty(), "verifier: {errors:?}");
    assert!(!pass.run(&mut module), "second run is a no-op");
}

/// `for (i = 0; i < n; i++) dst[pos++] = src[i]`: a second header
/// param steps alongside the iv and addresses the destination.
#[test]
fn cursor_copy_loop_becomes_memcpy_call() {
    let mut module = Module::new();
    let sig = Signature::new(vec![], Ty::Void);
    let (mut func, entry) = Function::new("f", sig);
    let dst = emit(&mut func, entry, InstKind::Alloca { pointee: Ty::int(8), count: 1 }, Ty::ptr(Ty::int(8)));
    let src = emit(&mut func, entry, InstKind::Alloca { pointee: Ty::int(8), count: 1 }, Ty::ptr(Ty::int(8)));
    let header = func.push_block(vec![Ty::int(32), Ty::int(32)]);
    let iv = func.blocks[header].params[0];
    let pos = func.blocks[header].params[1];
    func.blocks[entry].term = Some(Terminator::Br {
        dest: header,
        args: smallvec![iconst(&mut func, 32, 0), iconst(&mut func, 32, 7)],
    });
    let body = func.push_block(vec![]);
    let exit = func.push_block(vec![Ty::int(32)]);
    let bound = iconst(&mut func, 32, 65536);
    let cond = emit(
        &mut func,
        header,
        InstKind::Icmp {
            pred: IcmpPred::Slt,
            lhs: iv,
            rhs: bound,
        },
        Ty::Bool,
    );
    func.blocks[header].term = Some(Terminator::CondBr {
        cond,
        then_block: body,
        else_block: exit,
        then_args: smallvec![],
        else_args: smallvec![pos],
    });
    let addr_of = |func: &mut Function, base: Value, idx: Value| {
        let base_i = emit(func, body, InstKind::PtrToInt(base), Ty::int(64));
        let idx64 = emit(func, body, InstKind::Sext(idx), Ty::int(64));
        let a = emit(func, body, InstKind::Add(base_i, idx64), Ty::int(64));
        emit(func, body, InstKind::IntToPtr(a), Ty::ptr(Ty::int(8)))
    };
    let saddr = addr_of(&mut func, src, iv);
    let loaded = emit(
        &mut func,
        body,
        InstKind::Load {
            addr: saddr,
            flags: MemFlags::plain(),
        },
        Ty::int(8),
    );
    let daddr = addr_of(&mut func, dst, pos);
    emit_unit(
        &mut func,
        body,
        InstKind::Store {
            addr: daddr,
            val: loaded,
            flags: MemFlags::plain(),
        },
    );
    let one = iconst(&mut func, 32, 1);
    let next_iv = emit(&mut func, body, InstKind::Add(iv, one), Ty::int(32));
    let next_pos = emit(&mut func, body, InstKind::Add(pos, one), Ty::int(32));
    func.blocks[body].term = Some(Terminator::Br {
        dest: header,
        args: smallvec![next_iv, next_pos],
    });
    func.blocks[exit].term = Some(Terminator::Return { val: None });
    let id = module.funcs.push(func);
    let mut pass = LoopIdiom { enabled: true };
    assert!(pass.run(&mut module), "expected the cursor copy loop to be recognized");
    assert!(has_memcpy_call(&module, id), "expected a memcpy call");
    let errors = verify_func(&module.funcs[id]);
    assert!(errors.is_empty(), "verifier: {errors:?}");
}

#[test]
fn overlapping_copy_stays_a_loop() {
    let (mut module, id) = module_with_copy_loop(true);
    let mut pass = LoopIdiom { enabled: true };
    assert!(!pass.run(&mut module), "same-object copy must not become memcpy");
    assert!(!has_memcpy_call(&module, id));
}

/// The copy loop nested in an outer loop (the benchmark shape):
/// the inner header's exit edge lands in the outer latch, and the
/// rewrite's blocks must keep every edge's arity intact.
#[test]
fn nested_copy_loop_becomes_memcpy_call() {
    let mut module = Module::new();
    let sig = Signature::new(vec![], Ty::Void);
    let (mut func, entry) = Function::new("f", sig);
    let dst = emit(&mut func, entry, InstKind::Alloca { pointee: Ty::int(8), count: 1 }, Ty::ptr(Ty::int(8)));
    let src = emit(&mut func, entry, InstKind::Alloca { pointee: Ty::int(8), count: 1 }, Ty::ptr(Ty::int(8)));
    let outer = func.push_block(vec![Ty::int(32)]); // [r]
    let pre_inner = func.push_block(vec![]);
    let inner = func.push_block(vec![Ty::int(32)]); // [iv]
    let body = func.push_block(vec![]);
    let inner_latch = func.push_block(vec![]);
    let outer_latch = func.push_block(vec![Ty::int(32)]); // [r threaded]
    let exit = func.push_block(vec![]);
    let r = func.blocks[outer].params[0];
    let iv = func.blocks[inner].params[0];
    func.blocks[entry].term = Some(Terminator::Br {
        dest: outer,
        args: smallvec![iconst(&mut func, 32, 0)],
    });
    let outer_bound = iconst(&mut func, 32, 30000);
    let ocond = emit(
        &mut func,
        outer,
        InstKind::Icmp {
            pred: IcmpPred::Slt,
            lhs: r,
            rhs: outer_bound,
        },
        Ty::Bool,
    );
    func.blocks[outer].term = Some(Terminator::CondBr {
        cond: ocond,
        then_block: pre_inner,
        else_block: exit,
        then_args: smallvec![],
        else_args: smallvec![],
    });
    func.blocks[pre_inner].term = Some(Terminator::Br {
        dest: inner,
        args: smallvec![iconst(&mut func, 32, 0)],
    });
    let bound = iconst(&mut func, 32, 65536);
    let cond = emit(
        &mut func,
        inner,
        InstKind::Icmp {
            pred: IcmpPred::Slt,
            lhs: iv,
            rhs: bound,
        },
        Ty::Bool,
    );
    func.blocks[inner].term = Some(Terminator::CondBr {
        cond,
        then_block: body,
        else_block: outer_latch,
        then_args: smallvec![],
        else_args: smallvec![r],
    });
    let addr_of = |func: &mut Function, base: Value| {
        let base_i = emit(func, body, InstKind::PtrToInt(base), Ty::int(64));
        let iv64 = emit(func, body, InstKind::Sext(iv), Ty::int(64));
        let a = emit(func, body, InstKind::Add(base_i, iv64), Ty::int(64));
        emit(func, body, InstKind::IntToPtr(a), Ty::ptr(Ty::int(8)))
    };
    let saddr = addr_of(&mut func, src);
    let loaded = emit(
        &mut func,
        body,
        InstKind::Load {
            addr: saddr,
            flags: MemFlags::plain(),
        },
        Ty::int(8),
    );
    let daddr = addr_of(&mut func, dst);
    emit_unit(
        &mut func,
        body,
        InstKind::Store {
            addr: daddr,
            val: loaded,
            flags: MemFlags::plain(),
        },
    );
    func.blocks[body].term = Some(Terminator::Br {
        dest: inner_latch,
        args: smallvec![],
    });
    let one = iconst(&mut func, 32, 1);
    let next = emit(&mut func, inner_latch, InstKind::Add(iv, one), Ty::int(32));
    func.blocks[inner_latch].term = Some(Terminator::Br {
        dest: inner,
        args: smallvec![next],
    });
    let r_threaded = func.blocks[outer_latch].params[0];
    let rnext = emit(&mut func, outer_latch, InstKind::Add(r_threaded, one), Ty::int(32));
    func.blocks[outer_latch].term = Some(Terminator::Br {
        dest: outer,
        args: smallvec![rnext],
    });
    func.blocks[exit].term = Some(Terminator::Return { val: None });
    let id = module.funcs.push(func);

    let errors = verify_func(&module.funcs[id]);
    assert!(errors.is_empty(), "setup verifier: {errors:?}");
    let mut pass = LoopIdiom { enabled: true };
    assert!(pass.run(&mut module), "expected nested copy loop recognition");
    assert!(has_memcpy_call(&module, id), "expected a memcpy call");
    let errors = verify_func(&module.funcs[id]);
    assert!(errors.is_empty(), "verifier after idiom: {errors:?}");
}

/// `for (i = 0; i < n; i++) dst[i] = 0xAB` over one alloca: a fill
/// loop with a constant byte.
fn module_with_fill_loop(byte: i128) -> (Module, crate::ir::Func) {
    let mut module = Module::new();
    let sig = Signature::new(vec![], Ty::Void);
    let (mut func, entry) = Function::new("f", sig);
    let dst = emit(&mut func, entry, InstKind::Alloca { pointee: Ty::int(8), count: 1 }, Ty::ptr(Ty::int(8)));
    let header = func.push_block(vec![Ty::int(32)]);
    let iv = func.blocks[header].params[0];
    func.blocks[entry].term = Some(Terminator::Br {
        dest: header,
        args: smallvec![iconst(&mut func, 32, 0)],
    });
    let body = func.push_block(vec![]);
    let exit = func.push_block(vec![Ty::int(32)]);
    let bound = iconst(&mut func, 32, 65536);
    let cond = emit(
        &mut func,
        header,
        InstKind::Icmp {
            pred: IcmpPred::Slt,
            lhs: iv,
            rhs: bound,
        },
        Ty::Bool,
    );
    func.blocks[header].term = Some(Terminator::CondBr {
        cond,
        then_block: body,
        else_block: exit,
        then_args: smallvec![],
        else_args: smallvec![iv],
    });
    let base_i = emit(&mut func, body, InstKind::PtrToInt(dst), Ty::int(64));
    let iv64 = emit(&mut func, body, InstKind::Sext(iv), Ty::int(64));
    let a = emit(&mut func, body, InstKind::Add(base_i, iv64), Ty::int(64));
    let daddr = emit(&mut func, body, InstKind::IntToPtr(a), Ty::ptr(Ty::int(8)));
    let byte_v = iconst(&mut func, 8, byte);
    emit_unit(
        &mut func,
        body,
        InstKind::Store {
            addr: daddr,
            val: byte_v,
            flags: MemFlags::plain(),
        },
    );
    let one = iconst(&mut func, 32, 1);
    let next = emit(&mut func, body, InstKind::Add(iv, one), Ty::int(32));
    func.blocks[body].term = Some(Terminator::Br {
        dest: header,
        args: smallvec![next],
    });
    func.blocks[exit].term = Some(Terminator::Return { val: None });
    let id = module.funcs.push(func);
    (module, id)
}

fn has_memset_call(module: &Module, func_id: crate::ir::Func) -> bool {
    let f = &module.funcs[func_id];
    f.blocks.iter().flat_map(|b| &b.insts).any(|&i| {
        matches!(&f.insts[i].kind, InstKind::CallExtern { target, .. }
            if module.externs[*target].name == "memset")
    })
}

#[test]
fn fill_loop_becomes_memset_call() {
    let (mut module, id) = module_with_fill_loop(0xab);
    let mut pass = LoopIdiom { enabled: true };
    assert!(pass.run(&mut module), "expected the fill loop to be recognized");
    assert!(has_memset_call(&module, id), "expected a memset call");
    assert!(!has_memcpy_call(&module, id));
    let errors = verify_func(&module.funcs[id]);
    assert!(errors.is_empty(), "verifier: {errors:?}");
    assert!(!pass.run(&mut module), "second run is a no-op");
}

#[test]
fn disabled_pass_is_a_no_op() {
    let (mut module, id) = module_with_copy_loop(false);
    let mut pass = LoopIdiom { enabled: false };
    assert!(!pass.run(&mut module));
    assert!(!has_memcpy_call(&module, id));
}
