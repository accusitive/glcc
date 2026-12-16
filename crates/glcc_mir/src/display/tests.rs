use super::*;
use crate::debug::File;
use crate::ir::{AsmBlock, AsmOperand, Block, Const, Def, Inst, InstData, Value, ValueData, ValueOrigin};
use crate::ty::{FloatKind, GepIndex, Signature};

fn param(func: &mut Function, block: Block, ty: Ty) -> Value {
    let index = func.blocks[block].params.len() as u32;
    let value = func.values.push(ValueData {
        ty,
        def: Def::Param(block, index),
    });
    func.blocks[block].params.push(value);
    value
}

fn emit(func: &mut Function, block: Block, kind: InstKind, ty: Ty) -> Value {
    let inst = Inst::from_usize(func.insts.len());
    let value = func.values.push(ValueData { ty, def: Def::Inst(inst) });
    func.insts.push(InstData {
        block,
        kind,
        result: Some(value),
        loc: None,
    });
    func.blocks[block].insts.push(inst);
    value
}

#[test]
fn full_dump_annotates_located_instructions() {
    let sig = Signature::new(vec![], Ty::Void);
    let (mut f, entry) = Function::new("t", sig);
    let located = emit(&mut f, entry, InstKind::Alloca { pointee: Ty::int(32), count: 1 }, Ty::ptr(Ty::int(32)));
    if let Def::Inst(inst) = &f.values[located].def {
        f.insts[*inst].loc = Some(Location { file: 0, line: 4, column: 7 });
    } else {
        panic!("emit produces an instruction");
    }
    let bare = emit(&mut f, entry, InstKind::GetFramePointer, Ty::ptr(Ty::Void));
    if let Def::Inst(inst) = &f.values[bare].def {
        assert_eq!(f.insts[*inst].loc, None);
    } else {
        panic!("emit produces an instruction");
    }
    f.blocks[entry].term = Some(Terminator::Return { val: None });

    let mut module = Module::default();
    module.files.push(File { path: "t.c".to_string() });
    module.push_func(f);

    let plain = dump_module(&module);
    assert!(!plain.contains("t.c"), "{plain}");

    let full = dump_module_full(&module);
    let located_line = full.lines().find(|l| l.contains("alloca")).expect("alloca line");
    assert!(located_line.ends_with("; t.c:4:7"), "{located_line}");
    let bare_line = full.lines().find(|l| l.contains("get.frame.pointer")).expect("frame pointer line");
    assert!(!bare_line.contains(';'), "{bare_line}");
}

#[test]
fn full_dump_annotates_materialized_constants() {
    let sig = Signature::new(vec![Ty::int(32)], Ty::int(32));
    let (mut f, entry) = Function::new("t", sig);
    let base = param(&mut f, entry, Ty::int(32));
    let one = f.push_const(Const::Int { bits: 32, value: 1 });
    let sum = emit(&mut f, entry, InstKind::Add(base, one), Ty::int(32));
    f.blocks[entry].term = Some(Terminator::Return { val: Some(sum) });
    // Simulate a pass materializing `one` in place of an earlier def.
    f.origins.insert(
        one,
        ValueOrigin {
            pass: "sccp",
            text: "add %j i32(1)".to_string(),
            loc: Some(Location { file: 0, line: 7, column: 3 }),
        },
    );

    let mut module = Module::default();
    module.files.push(File { path: "t.c".to_string() });
    let one_name = val_name(&f, one);
    let base_name = val_name(&f, base);
    module.push_func(f);

    let plain = dump_module(&module);
    assert!(!plain.contains("<-"), "compact dump gained provenance:\n{plain}");

    let full = dump_module_full(&module);
    let annotation = format!("{one_name} <- sccp: add %j i32(1) @ t.c:7:3");
    assert!(full.contains(&annotation), "missing annotation:\n{full}");
    // The un-origined parameter must not be annotated.
    assert!(!full.contains(&format!("{base_name} <- ")), "{full}");
    // Compact output is still a substring of the full dump.
    for line in plain.lines() {
        assert!(full.contains(line), "compact line missing:\n{line}");
    }
}

#[test]
fn branches_print_targets_and_arguments() {
    let sig = Signature::new(vec![], Ty::Void);
    let (mut f, entry) = Function::new("t", sig);
    let scrut = param(&mut f, entry, Ty::int(32));
    let b1 = f.push_block(vec![]);
    let b2 = f.push_block(vec![]);
    let b3 = f.push_block(vec![]);
    let b4 = f.push_block(vec![Ty::ptr(Ty::int(32))]);
    let b5 = f.push_block(vec![]);
    f.blocks[entry].term = Some(Terminator::Switch {
        scrutinee: scrut,
        cases: vec![(0, b1), (1, b2)],
        default: b3,
    });
    let base = emit(&mut f, b1, InstKind::Alloca { pointee: Ty::int(32), count: 1 }, Ty::ptr(Ty::int(32)));
    let idx = f.push_const(Const::Int { bits: 64, value: 5 });
    let gep = emit(
        &mut f,
        b1,
        InstKind::GetElementPtr {
            base,
            indices: vec![GepIndex::Field(1), GepIndex::ConstIndex(3), GepIndex::Index(idx)].into(),
        },
        Ty::ptr(Ty::int(32)),
    );
    f.blocks[b1].term = Some(Terminator::Br {
        dest: b4,
        args: [gep].into_iter().collect(),
    });
    f.blocks[b2].term = Some(Terminator::Br {
        dest: b4,
        args: [idx].into_iter().collect(),
    });
    let p = f.blocks[b4].params[0];
    let cond = f.push_const(Const::Int { bits: 1, value: 0 });
    f.blocks[b4].term = Some(Terminator::CondBr {
        cond,
        then_block: b5,
        else_block: b3,
        then_args: Default::default(),
        else_args: [p].into_iter().collect(),
    });
    f.blocks[b5].term = Some(Terminator::Return { val: None });
    f.blocks[b3].term = Some(Terminator::Return { val: None });

    let mut text = String::new();
    dump_function(&mut text, &f).unwrap();
    let gep_line = format!("gep {} [.1, 3, {}]", val_name(&f, base), val_name(&f, idx));
    assert!(text.contains(&gep_line), "{text}");
    assert!(text.contains(&format!("br b4({})", val_name(&f, gep))), "{text}");
    assert!(text.contains(&format!("br b4({})", val_name(&f, idx))), "{text}");
    assert!(text.contains(&format!("switch {} [0: b1, 1: b2] default b3", val_name(&f, scrut))), "{text}");
    assert!(text.contains(&format!("brif {} b5 b3({})", val_name(&f, cond), val_name(&f, p))), "{text}");
}

#[test]
fn eh_constructs_dump() {
    use crate::ir::{InvokeCallee, LpadClause};
    let sig = Signature::new(vec![Ty::int(32)], Ty::Void);
    let (mut f, entry) = Function::new("catcher", sig);
    f.personality = Some(crate::ir::Extern::from_usize(7));
    let x = param(&mut f, entry, Ty::int(32));
    let normal = f.push_block(vec![Ty::int(32)]);
    let lpad = f.push_block(vec![Ty::ptr(Ty::Void), Ty::int(64)]);
    let cleanup = f.push_block(vec![]);
    f.blocks[lpad].lpad = Some(smallvec::smallvec![LpadClause::Catch(crate::ir::Global::from_usize(3)), LpadClause::CatchAll]);
    f.blocks[entry].term = Some(Terminator::Invoke {
        callee: InvokeCallee::Extern(crate::ir::Extern::from_usize(2)),
        args: smallvec::smallvec![x],
        sig: Signature::new(vec![Ty::int(32)], Ty::int(32)),
        normal,
        normal_args: Default::default(),
        unwind: lpad,
    });
    let exn = f.blocks[lpad].params[0];
    let sel = f.blocks[lpad].params[1];
    f.blocks[normal].term = Some(Terminator::Return { val: None });
    f.blocks[lpad].term = Some(Terminator::Resume { exn, sel });
    f.blocks[cleanup].term = Some(Terminator::Unreachable);

    let mut module = Module::default();
    module.push_func(f);
    let dump = dump_module(&module);
    assert!(dump.contains("func @catcher personality=e7:"), "{dump}");
    assert!(dump.contains(".lpad [catch g3, catchall]"), "{dump}");
    assert!(dump.contains("invoke.ext e2 sig=(i32) -> i32 (%0) to b1 unwind b2"), "{dump}");
    assert!(dump.contains("resume %2 %3"), "{dump}");
}

fn emit_unit(func: &mut Function, block: Block, kind: InstKind) {
    let inst = Inst::from_usize(func.insts.len());
    func.insts.push(InstData {
        block,
        kind,
        result: None,
        loc: None,
    });
    func.blocks[block].insts.push(inst);
}

/// Text of one instruction as the dump prints it, including a result
/// binding when the instruction produces a value.
fn asm_line(func: &Function, data: &InstData) -> String {
    match data.result {
        Some(r) => format!("%{}:{} = {}", r.index(), ty_str(&func.values[r].ty), inst_str(func, &data.kind)),
        None => inst_str(func, &data.kind),
    }
}

fn find_inline_asm(func: &Function) -> &InstData {
    func.insts
        .iter()
        .find(|data| matches!(data.kind, InstKind::InlineAsm { .. }))
        .expect("inline asm instruction")
}

/// The asm instruction's dump text must survive `parse -> display`
/// byte-for-byte (and the parsed function must verify). A full module
/// dump is a human-readable form (`func @x:`), so the round trip is
/// checked on the instruction line inside a minimal parser input.
fn asm_module_text(func: &Function) -> String {
    let line = asm_line(func, find_inline_asm(func));
    let param_types: Vec<String> = func.blocks[func.entry].params.iter().map(|p| ty_str(&func.values[*p].ty)).collect();
    let params: Vec<String> = func.blocks[func.entry]
        .params
        .iter()
        .map(|p| format!("%{}:{}", p.index(), ty_str(&func.values[*p].ty)))
        .collect();
    let params_line = if params.is_empty() { String::new() } else { format!(".params {}\n", params.join(", ")) };
    format!(".func @r sig=({}) -> void\n{params_line}b0:\n  {line}\n  ret\n", param_types.join(", "))
}

fn parse_asm(func: &Function) -> Module {
    let text = asm_module_text(func);
    let parsed = crate::parse::parse_module(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert_eq!(crate::verify::verify_module(&parsed), Vec::<String>::new(), "{text}");
    parsed
}

fn asm_text_round_trip(func: &Function) -> String {
    let line = asm_line(func, find_inline_asm(func));
    let parsed = parse_asm(func);
    let parsed_func = &parsed.funcs[crate::ir::Func::from_usize(0)];
    let again = asm_line(parsed_func, find_inline_asm(parsed_func));
    assert_eq!(line, again);
    line
}

fn only_inline_asm(module: &Module) -> &AsmBlock {
    let func = &module.funcs[crate::ir::Func::from_usize(0)];
    match &find_inline_asm(func).kind {
        InstKind::InlineAsm { block } => block,
        _ => unreachable!(),
    }
}

#[test]
fn inline_asm_round_trips_every_field() {
    let struct_ty = Ty::Struct {
        fields: vec![Ty::int(64), Ty::int(32)],
        offsets: vec![0, 8],
        size: 16,
    };
    let array_ty = Ty::Array {
        elem: Box::new(Ty::int(32)),
        len: 3,
    };
    let vector_ty = Ty::vector_shape(Ty::Float(FloatKind::F32), 4);
    let ptr_ty = Ty::ptr_bits(Ty::int(8), 32);
    let sig = Signature::new(vec![Ty::int(64), vector_ty.clone(), array_ty.clone(), ptr_ty.clone(), struct_ty.clone()], Ty::Void);
    let (mut f, entry) = Function::new("asm_all", sig);
    let i64_value = param(&mut f, entry, Ty::int(64));
    let vector_value = param(&mut f, entry, vector_ty.clone());
    let array_value = param(&mut f, entry, array_ty.clone());
    let ptr_value = param(&mut f, entry, ptr_ty.clone());
    let struct_value = param(&mut f, entry, struct_ty.clone());

    let template = "mov\t%0, %1 # \"quoted\" \\ {brace}\nsecond line";
    let block = AsmBlock {
        template: template.to_string(),
        operands: vec![
            AsmOperand {
                value: i64_value,
                constraint: "=r".into(),
                ty: Ty::int(64),
                tie: None,
                name: Some("out".into()),
            },
            AsmOperand {
                value: i64_value,
                constraint: "0".into(),
                ty: Ty::int(64),
                tie: Some(0),
                name: None,
            },
            AsmOperand {
                value: vector_value,
                constraint: "x".into(),
                ty: vector_ty.clone(),
                tie: None,
                name: Some("vec".into()),
            },
            AsmOperand {
                value: array_value,
                constraint: "m".into(),
                ty: array_ty.clone(),
                tie: None,
                name: None,
            },
            AsmOperand {
                value: ptr_value,
                constraint: "rm".into(),
                ty: ptr_ty.clone(),
                tie: None,
                name: Some("p".into()),
            },
            AsmOperand {
                value: struct_value,
                constraint: "g".into(),
                ty: struct_ty.clone(),
                tie: None,
                name: None,
            },
        ],
        outputs: 1,
        clobbers: vec!["cc".into(), "memory".into(), "xmm0".into()],
        labels: vec!["done".into(), "retry".into()],
        is_volatile: true,
        is_basic: false,
    };
    let _selector = emit(&mut f, entry, InstKind::InlineAsm { block: Box::new(block) }, Ty::int(64));
    f.blocks[entry].term = Some(Terminator::Return { val: None });

    let mut module = Module::default();
    module.push_func(f);
    let text = asm_text_round_trip(&module.funcs[crate::ir::Func::from_usize(0)]);

    assert!(text.contains("out=1"), "{text}");
    assert!(text.contains("\\t"), "tab should be escaped: {text}");
    assert!(text.contains("\\\"quoted\\\""), "quote should be escaped: {text}");
    assert!(text.contains("\\\\"), "backslash should be escaped: {text}");
    assert!(text.contains("\\nsecond line"), "newline should be escaped: {text}");
    assert!(text.contains("tie=0"), "{text}");
    assert!(text.contains("name=\"out\""), "{text}");
    assert!(text.contains("clobbers=[\"cc\", \"memory\", \"xmm0\"]"), "{text}");
    assert!(text.contains("labels=[\"done\", \"retry\"]"), "{text}");
    assert!(text.contains(" volatile"), "{text}");
    assert!(text.contains("v4xf32"), "{text}");
    assert!(text.contains("[3 x i32]"), "{text}");
    assert!(text.contains("ptr<32>(i8)"), "{text}");
    assert!(text.contains("struct<16>{0:i64,8:i32}"), "{text}");

    let parsed = parse_asm(&module.funcs[crate::ir::Func::from_usize(0)]);
    let block = only_inline_asm(&parsed);
    assert_eq!(block.template, template);
    assert_eq!(block.outputs, 1);
    assert_eq!(block.operands.len(), 6);
    assert_eq!(block.operands[1].tie, Some(0));
    assert_eq!(block.operands[0].name.as_deref(), Some("out"));
    assert_eq!(block.operands[2].ty, vector_ty);
    assert_eq!(block.operands[3].ty, array_ty);
    assert_eq!(block.operands[4].ty, ptr_ty);
    assert_eq!(block.operands[5].ty, struct_ty);
    assert_eq!(block.clobbers, ["cc", "memory", "xmm0"]);
    assert_eq!(block.labels, ["done", "retry"]);
    assert!(block.is_volatile);
    assert!(!block.is_basic);
    // Value references survive as references to the same (param) values.
    let func = &parsed.funcs[crate::ir::Func::from_usize(0)];
    let params = &func.blocks[func.entry].params;
    assert_eq!(block.operands[0].value, params[0]);
    assert_eq!(block.operands[1].value, params[0]);
    assert_eq!(block.operands[2].value, params[1]);
    assert_eq!(block.operands[5].value, params[4]);
}

#[test]
fn inline_asm_basic_keeps_hash_and_flags() {
    let (mut f, entry) = Function::new("asm_nop", Signature::new(vec![], Ty::Void));
    let block = AsmBlock {
        template: "nop # not a comment".to_string(),
        operands: vec![],
        outputs: 0,
        clobbers: vec![],
        labels: vec![],
        is_volatile: false,
        is_basic: true,
    };
    emit_unit(&mut f, entry, InstKind::InlineAsm { block: Box::new(block) });
    f.blocks[entry].term = Some(Terminator::Return { val: None });

    let mut module = Module::default();
    module.push_func(f);
    let text = asm_text_round_trip(&module.funcs[crate::ir::Func::from_usize(0)]);
    assert!(text.contains("\"nop # not a comment\""), "{text}");
    assert!(text.contains("out=0 ops=[] clobbers=[] labels=[]"), "{text}");
    assert!(text.contains(" basic"), "{text}");
    assert!(!text.contains("volatile"), "{text}");

    let parsed = parse_asm(&module.funcs[crate::ir::Func::from_usize(0)]);
    let block = only_inline_asm(&parsed);
    assert_eq!(block.template, "nop # not a comment");
    assert_eq!(block.outputs, 0);
    assert!(block.operands.is_empty());
    assert!(block.is_basic);
    assert!(!block.is_volatile);
}

#[test]
fn alloca_dump_uses_the_parser_spelling() {
    let sig = Signature::new(vec![], Ty::Void);
    let (mut f, entry) = Function::new("t", sig);
    emit(&mut f, entry, InstKind::Alloca { pointee: Ty::int(32), count: 1 }, Ty::ptr(Ty::int(32)));
    emit(&mut f, entry, InstKind::Alloca { pointee: Ty::int(32), count: 2 }, Ty::ptr(Ty::int(32)));
    f.blocks[entry].term = Some(Terminator::Return { val: None });

    let mut module = Module::default();
    module.push_func(f);
    let text = dump_module(&module);
    let lines: Vec<_> = text.lines().filter(|l| l.contains("alloca")).collect();
    // The count of one is implicit; larger counts use the `x<N>` grammar.
    assert!(lines[0].ends_with("alloca i32"), "{}", lines[0]);
    assert!(lines[1].ends_with("alloca i32 x<2>"), "{}", lines[1]);
}

#[test]
fn parser_accepts_display_spelling_of_void_return() {
    let text = ".func @g sig=() -> void\nb0:\n  ret void\n";
    let module = crate::parse::parse_module(text).expect("`ret void` parses");
    let func = &module.funcs[crate::ir::Func::from_usize(0)];
    let entry = func.blocks.iter().next().expect("entry block");
    assert!(matches!(entry.term, Some(Terminator::Return { val: None })));
}

#[test]
fn indirect_call_dump_shows_signature() {
    let sig = Signature::new(vec![], Ty::Void);
    let (mut f, entry) = Function::new("t", sig);
    let fp = param(&mut f, entry, Ty::ptr(Ty::Void));
    let arg = f.push_const(Const::Int { bits: 64, value: 0 });
    let mut call_sig = Signature::new(vec![Ty::ptr(Ty::Void), Ty::int(32)], Ty::Void);
    // A by-value aggregate return travels as an explicit `sret` first
    // parameter; the dump must expose it so ABI bugs are visible.
    call_sig.sret = true;
    emit(
        &mut f,
        entry,
        InstKind::CallIndirect {
            callee: fp,
            args: smallvec::smallvec![arg],
            sig: call_sig,
        },
        Ty::Void,
    );
    f.blocks[entry].term = Some(Terminator::Return { val: None });

    let mut module = Module::default();
    module.push_func(f);
    let text = dump_module(&module);
    let line = text.lines().find(|l| l.contains("call.ind")).expect("call.ind line");
    assert!(line.contains("sig=(sret ptr(void), i32) -> void"), "{line}");
}

#[test]
fn inline_asm_parses_constant_operand_as_literal() {
    let text = ".func @g sig=(i64) -> i64\n\
                .params %0:i64\n\
                b0:\n\
                \x20 %1:i64 = inline.asm \"add %0, %2\" out=0 ops=[\"r\" i64 %0, \"i\" i64 7] clobbers=[] labels=[\"done\"] volatile\n\
                \x20 ret %1\n";
    let module = crate::parse::parse_module(text).expect("parse inline asm");
    assert_eq!(crate::verify::verify_module(&module), Vec::<String>::new());

    let func = &module.funcs[crate::ir::Func::from_usize(0)];
    let block = only_inline_asm(&module);
    assert_eq!(block.operands.len(), 2);
    assert_eq!(block.labels, ["done"]);
    assert!(block.is_volatile);
    assert!(!block.is_basic);
    assert_eq!(block.outputs, 0);
    match &func.values[block.operands[1].value].def {
        Def::Const(Const::Int { bits: 64, value: 7 }) => {}
        other => panic!("expected the literal to be an i64 constant, got {other:?}"),
    }
    // Display re-emits the literal and still round-trips.
    let dumped = asm_line(func, find_inline_asm(func));
    assert!(dumped.contains("[\"r\" i64 %0, \"i\" i64 7]"), "{dumped}");
    asm_text_round_trip(func);
}

#[test]
fn wasm_gc_text_round_trips() {
    let text = "\
.func @main sig=(i32, i64, wasm.gc.ref.null(any)) -> i32\n\
.params %0:i32, %1:i64, %2:wasm.gc.ref.null(any)\n\
b0:\n\
  %3:wasm.gc.ref(wasm.gc.struct@7<i32,i64>) = wasm.gc.struct.new wasm.gc.struct@7<i32,i64> [%0, %1]\n\
  %4:i32 = wasm.gc.struct.get %3 0\n\
  %5:wasm.gc.ref(wasm.gc.struct@7<i32,i64>) = wasm.gc.ref.cast %2 wasm.gc.struct@7<i32,i64>\n\
  %6:i32 = wasm.gc.ref.test %3 wasm.gc.struct@7<i32,i64>\n\
  %7:wasm.gc.ref.null(wasm.gc.array@3<i32>) = wasm.gc.array.new_default @3 i32 %0\n\
  %8:i32 = wasm.gc.array.get %7 %0\n\
  %9:wasm.gc.ref.null(func) = wasm.gc.ref.null func\n\
  %10:bool = wasm.gc.ref.is_null %9\n\
  %11:wasm.gc.ref(func) = wasm.gc.ref.func f0\n\
  %12:wasm.gc.ref.null(i31) = wasm.gc.ref.i31 %0\n\
  %13:i32 = wasm.gc.i31.get_s %12\n\
  %14:wasm.gc.ref.null(wasm.gc.array<wasm.gc.ref.null(func)>) = wasm.gc.array.new_default wasm.gc.ref.null(func) %0\n\
  wasm.gc.array.init_elem %14 %0 %0 %0 [f0]\n\
  wasm.gc.array.init_data %7 %0 %0 %0 [4, 0, 0, 0]\n\
  wasm.gc.array.fill %7 %0 %0 %0\n\
  wasm.gc.array.copy %7 %0 %7 %0 %0\n\
  wasm.gc.struct.set %3 0 %0\n\
  %15:i32 = wasm.gc.array.len %7\n\
  ret %4\n";
    let module = crate::parse::parse_module(text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    let errors = crate::verify::verify_module(&module);
    assert!(errors.is_empty(), "{errors:?}\n{text}");
    let func = &module.funcs[crate::ir::Func::from_usize(0)];
    let rendered: Vec<String> = func.insts.iter().map(|inst| asm_line(func, inst)).collect();
    let original: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| l.contains("wasm.gc.") && !l.starts_with(".params") && !l.starts_with(".func"))
        .collect();
    assert_eq!(rendered.len(), original.len(), "{rendered:?}");
    for (line, want) in rendered.iter().zip(original.iter()) {
        assert_eq!(line, want);
    }
}

#[test]
fn br_on_cast_parses_and_displays() {
    let text = "\
.func @main sig=(wasm.gc.ref.null(any)) -> i32\n\
.params %0:wasm.gc.ref.null(any)\n\
b0:\n\
  br_on_cast %0 wasm.gc.struct@7<i32> b1(%0) b2\n\
b1(%1:wasm.gc.ref(wasm.gc.struct@7<i32>)):\n\
  %2:i32 = wasm.gc.struct.get %1 0\n\
  ret %2\n\
b2:\n\
  %3:i32 = wasm.gc.array.len %0\n\
  ret %3\n";
    let module = crate::parse::parse_module(text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    let errors = crate::verify::verify_module(&module);
    assert!(errors.is_empty(), "{errors:?}\n{text}");
    let dumped = dump_module(&module);
    assert!(dumped.contains("br_on_cast %0 wasm.gc.struct@7<i32> b1(%0) b2"), "{dumped}");
}

#[test]
fn function_section_parses_and_displays() {
    let text = ".func @g sig=(i64) -> i64 section=\".init.text\"\n\
                .params %0:i64\n\
                b0:\n\
                \x20 ret %0\n";
    let module = crate::parse::parse_module(text).expect("parse sectioned func");
    let func = &module.funcs[crate::ir::Func::from_usize(0)];
    assert_eq!(func.section.as_deref(), Some(".init.text"));
    let dumped = dump_module(&module);
    assert!(dumped.contains("section=\".init.text\""), "{dumped}");
}
