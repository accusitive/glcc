//! Atomic compare-and-swap through the native backend: CMPXCHG must
//! return the previous value, store the replacement only on a match,
//! and leave the cell untouched otherwise.

#![cfg(all(target_arch = "x86_64", target_os = "linux"))]

use glcc_mir as mir;

fn param(f: &mut mir::Function, block: mir::Block, ty: mir::Ty, index: u32) -> mir::Value {
    let v = f.values.push(mir::ValueData {
        ty,
        def: mir::Def::Param(block, index),
    });
    f.blocks[block].params.push(v);
    v
}

fn emit(f: &mut mir::Function, block: mir::Block, kind: mir::InstKind, ty: mir::Ty) -> mir::Value {
    let result = f.values.push(mir::ValueData {
        ty,
        def: mir::Def::Inst(mir::Inst::from_usize(f.insts.len())),
    });
    let inst = f.insts.push(mir::InstData {
        block,
        kind,
        result: Some(result),
        loc: None,
    });
    f.values[result].def = mir::Def::Inst(inst);
    f.blocks[block].insts.push(inst);
    result
}

const MAIN_C: &str = r#"
#include <stdio.h>
int cas(int expected, int replacement);
int main(void) {
    int a = cas(5, 9);
    int b = cas(5, 7);
    int c = cas(9, 7);
    printf("%d %d %d\n", a, b, c);
    return (a == 5 && b == 9 && c == 9) ? 0 : 1;
}
"#;

#[test]
fn compare_and_swap_executes() {
    let i32_ty = mir::Ty::int(32);
    let mut module = mir::Module::new();
    let cell = module.push_global("cell", i32_ty.clone(), Some(mir::Const::Int { bits: 32, value: 5 }));

    let sig = mir::Signature::new(vec![i32_ty.clone(), i32_ty.clone()], i32_ty.clone());
    let (mut f, entry) = mir::Function::new("cas", sig);
    let expected = param(&mut f, entry, i32_ty.clone(), 0);
    let replacement = param(&mut f, entry, i32_ty.clone(), 1);
    let addr = emit(&mut f, entry, mir::InstKind::GlobalAddr { global: cell }, mir::Ty::ptr(i32_ty.clone()));
    let old = emit(&mut f, entry, mir::InstKind::AtomicCas { addr, expected, replacement }, i32_ty.clone());
    f.blocks[entry].term = Some(mir::Terminator::Return { val: Some(old) });
    module.push_func(f);
    glcc_mir::optimize_with(&mut module, glcc_mir::OptLevel::None, glcc_mir::OptConfig { vectorize: false });

    let out = glcc_codegen::emit_module(&module, glcc_codegen::Arch::X86_64).expect("native object");
    let dir = std::env::temp_dir().join("glcc-native-cas");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("cas.o"), &out.object).unwrap();
    std::fs::write(dir.join("main.c"), MAIN_C).unwrap();
    let run = |cmd: &mut std::process::Command| {
        let out = cmd.output().expect("spawn");
        assert!(out.status.success(), "{cmd:?} failed:\n{}", String::from_utf8_lossy(&out.stderr));
        out
    };
    run(std::process::Command::new("cc").arg("main.c").arg("cas.o").arg("-o").arg("cas").current_dir(&dir));
    let out = run(std::process::Command::new("./cas").current_dir(&dir));
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "5 9 9");
}
