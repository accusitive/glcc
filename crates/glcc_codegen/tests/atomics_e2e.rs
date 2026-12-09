//! Atomic compare-and-swap and read-modify-write through the native
//! backend: CMPXCHG must return the previous value, store the
//! replacement only on a match, and leave the cell untouched
//! otherwise; RMW operations must return the previous value and
//! store the operation applied to it, at every width.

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
    glcc_mir::optimize_with(&mut module, glcc_mir::OptLevel::None, glcc_mir::OptConfig::native());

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

/// One `ty rmw_<name>(ty v)` function applying `op` to a global cell.
fn rmw_func(module: &mut mir::Module, name: &str, op: mir::AtomicRmwOp, cell: mir::Global, ty: mir::Ty) {
    let sig = mir::Signature::new(vec![ty.clone()], ty.clone());
    let (mut f, entry) = mir::Function::new(name, sig);
    let val = param(&mut f, entry, ty.clone(), 0);
    let addr = emit(&mut f, entry, mir::InstKind::GlobalAddr { global: cell }, mir::Ty::ptr(ty.clone()));
    let old = emit(&mut f, entry, mir::InstKind::AtomicRmw { op, addr, val }, ty);
    f.blocks[entry].term = Some(mir::Terminator::Return { val: Some(old) });
    module.push_func(f);
}

const RMW_MAIN_C: &str = r#"
#include <stdio.h>
extern int cell;
extern long long cell64;
extern unsigned char cell8;
int rmw_add(int); int rmw_sub(int); int rmw_and(int); int rmw_or(int);
int rmw_xor(int); int rmw_nand(int); int rmw_xchg(int);
int rmw_umin(int); int rmw_umax(int); int rmw_smin(int); int rmw_smax(int);
long long rmw_add64(long long); long long rmw_xchg64(long long);
unsigned char rmw_add8(unsigned char);
static int fails;
#define CHECK(cond) do { if (!(cond)) { printf("FAIL line %d: %s (cell=%d)\n", __LINE__, #cond, cell); fails++; } } while (0)
int main(void) {
    cell = 5;  CHECK(rmw_add(3) == 5 && cell == 8);
    CHECK(rmw_sub(2) == 8 && cell == 6);
    CHECK(rmw_or(8) == 6 && cell == 14);
    CHECK(rmw_and(10) == 14 && cell == 10);
    CHECK(rmw_xor(3) == 10 && cell == 9);
    CHECK(rmw_nand(12) == 9 && cell == -9);
    CHECK(rmw_xchg(100) == -9 && cell == 100);
    CHECK(rmw_umin(50) == 100 && cell == 50);
    CHECK(rmw_umax(20) == 50 && cell == 50);
    CHECK(rmw_smin(-5) == 50 && cell == -5);
    CHECK(rmw_smax(-9) == -5 && cell == -5);
    CHECK(rmw_smax(3) == -5 && cell == 3);
    CHECK(rmw_umax(-1) == 3 && cell == -1);
    CHECK(rmw_umin(0) == -1 && cell == 0);
    cell64 = 5000000000LL;
    CHECK(rmw_add64(7) == 5000000000LL && cell64 == 5000000007LL);
    CHECK(rmw_xchg64(-3) == 5000000007LL && cell64 == -3);
    cell8 = 100;
    CHECK(rmw_add8(100) == 100 && cell8 == 200);
    printf(fails ? "FAILED %d\n" : "OK\n", fails);
    return fails != 0;
}
"#;

#[test]
fn read_modify_write_executes() {
    use mir::AtomicRmwOp::*;
    let i32_ty = mir::Ty::int(32);
    let mut module = mir::Module::new();
    let cell = module.push_global("cell", i32_ty.clone(), Some(mir::Const::Zero));
    let cell64 = module.push_global("cell64", mir::Ty::int(64), Some(mir::Const::Zero));
    let cell8 = module.push_global("cell8", mir::Ty::int(8), Some(mir::Const::Zero));
    for (name, op) in [
        ("rmw_add", Add),
        ("rmw_sub", Sub),
        ("rmw_and", And),
        ("rmw_or", Or),
        ("rmw_xor", Xor),
        ("rmw_nand", Nand),
        ("rmw_xchg", Xchg),
        ("rmw_umin", Umin),
        ("rmw_umax", Umax),
        ("rmw_smin", Smin),
        ("rmw_smax", Smax),
    ] {
        rmw_func(&mut module, name, op, cell, i32_ty.clone());
    }
    rmw_func(&mut module, "rmw_add64", Add, cell64, mir::Ty::int(64));
    rmw_func(&mut module, "rmw_xchg64", Xchg, cell64, mir::Ty::int(64));
    rmw_func(&mut module, "rmw_add8", Add, cell8, mir::Ty::int(8));
    glcc_mir::optimize_with(&mut module, glcc_mir::OptLevel::None, glcc_mir::OptConfig::native());

    let out = glcc_codegen::emit_module(&module, glcc_codegen::Arch::X86_64).expect("native object");
    let dir = std::env::temp_dir().join("glcc-native-rmw");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("rmw.o"), &out.object).unwrap();
    std::fs::write(dir.join("main.c"), RMW_MAIN_C).unwrap();
    let run = |cmd: &mut std::process::Command| {
        let out = cmd.output().expect("spawn");
        assert!(out.status.success(), "{cmd:?} failed:\n{}", String::from_utf8_lossy(&out.stderr));
        out
    };
    run(std::process::Command::new("cc").arg("main.c").arg("rmw.o").arg("-o").arg("rmw").current_dir(&dir));
    let out = run(std::process::Command::new("./rmw").current_dir(&dir));
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
}
