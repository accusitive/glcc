//! End-to-end Win64 variadic definitions for the native backend: hand-written
//! MIR for `int f(int, ...)` / `double f(int, ...)` / aggregate `va_arg`
//! functions is emitted as a COFF object, linked against a mingw `gcc` main,
//! and run.
//!
//! The callee must spill the four argument registers into the caller's
//! 32-byte shadow space, seed `va_list` with a pointer into that area, walk
//! it eight bytes at a time, read a duplicated floating-point argument from
//! its positional integer slot, and follow the by-reference pointer Win64
//! uses for aggregates wider than one eightbyte.
//!
//! Skipped when no mingw-w64 toolchain is installed.

#![cfg(all(target_arch = "x86_64", target_os = "windows"))]

const MAIN_C: &str = r#"
#include <stdio.h>

extern int sum3(int n, ...);
extern double sumd(int n, ...);
extern int sump(int n, ...);

struct P { int a; int b; int c; };

int main(void) {
    printf("sum3=%d\n", sum3(1, 10, 20, 30));
    printf("sumd=%.1f\n", sumd(1, 1.5, 2.5));
    struct P p = {7, 8, 9};
    printf("sump=%d\n", sump(2, p));
    return 0;
}
"#;

const MIR: &str = r#"
.func @sum3 sig=(i32, ...) -> i32
.params %0:i32
b0:
  %1:ptr(i32) = alloca i32
  store %1, %0
  %2:ptr(ptr(i8)) = alloca ptr(i8)
  vastart %2
  %3:ptr(i32) = alloca i32
  %4:i32 = vaarg %2
  store %3, %4
  %5:ptr(i32) = alloca i32
  %6:i32 = vaarg %2
  store %5, %6
  %7:ptr(i32) = alloca i32
  %8:i32 = vaarg %2
  store %7, %8
  vaend %2
  %9:i32 = load %3
  %10:i32 = load %5
  %11:i32 = add %9, %10
  %12:i32 = load %7
  %13:i32 = add %11, %12
  %14:i32 = load %1
  %15:i32 = add %13, %14
  ret %15

.func @sumd sig=(i32, ...) -> f64
.params %0:i32
b0:
  %1:ptr(ptr(i8)) = alloca ptr(i8)
  vastart %1
  %2:f64 = vaarg %1
  %3:f64 = vaarg %1
  vaend %1
  %4:f64 = fadd %2, %3
  ret %4

.func @sump sig=(i32, ...) -> i32
.params %0:i32
b0:
  %1:ptr(i32) = alloca i32
  store %1, %0
  %2:ptr(ptr(i8)) = alloca ptr(i8)
  vastart %2
  %3:ptr(struct<12>{0:i32,4:i32,8:i32}) = alloca struct<12>{0:i32,4:i32,8:i32}
  %4:struct<12>{0:i32,4:i32,8:i32} = vaarg %2
  store %3, %4
  vaend %2
  %5:ptr(i32) = gep %3 field 0
  %6:i32 = load %5
  %7:i32 = mul %6, 100
  %8:ptr(i32) = gep %3 field 1
  %9:i32 = load %8
  %10:i32 = mul %9, 10
  %11:i32 = add %7, %10
  %12:ptr(i32) = gep %3 field 2
  %13:i32 = load %12
  %14:i32 = add %11, %13
  %15:i32 = load %1
  %16:i32 = add %14, %15
  ret %16
"#;

#[test]
fn win64_variadic_definitions_read_shadow_space_and_stack() {
    let Some(mingw) = glcc_toolchain::mingw_dirs("x86_64-w64-mingw32") else {
        eprintln!("skipping: no mingw-w64 toolchain for x86_64-w64-mingw32");
        return;
    };
    let gcc = mingw.bin.join("gcc.exe");
    assert!(gcc.is_file(), "mingw C driver not found at {}", gcc.display());

    let mut module = glcc_mir::parse_module(MIR).expect("variadic module parses");
    glcc_mir::optimize_with(&mut module, glcc_mir::OptLevel::None, glcc_mir::OptConfig { vectorize: false });
    let out = glcc_codegen::emit_module(&module, glcc_codegen::Arch::X86_64Win).expect("native COFF object");

    let out_dir = std::env::temp_dir().join("glcc-native-win64-varargs");
    std::fs::create_dir_all(&out_dir).unwrap();
    std::fs::write(out_dir.join("va.o"), &out.object).unwrap();
    std::fs::write(out_dir.join("main.c"), MAIN_C).unwrap();

    let run = |cmd: &mut std::process::Command| {
        if let Some(path) = mingw.env_path() {
            cmd.env("PATH", path);
        }
        let out = cmd.output().expect("spawn");
        assert!(out.status.success(), "{cmd:?} failed:\n{}", String::from_utf8_lossy(&out.stderr));
        out
    };
    run(std::process::Command::new(&gcc).arg("main.c").arg("va.o").arg("-o").arg("va.exe").current_dir(&out_dir));
    let out = run(std::process::Command::new(out_dir.join("va.exe")).current_dir(&out_dir));
    let stdout = String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n");
    println!("{stdout}");
    for line in ["sum3=61", "sumd=4.0", "sump=791"] {
        assert!(stdout.contains(line), "missing {line:?} in:\n{stdout}");
    }
}
