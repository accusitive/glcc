//! End-to-end SysV variadic definitions for the native backend:
//! hand-written MIR for aggregate `va_arg` functions is emitted as an
//! ELF object, linked against a `cc` main, and run.
//!
//! The float-struct callee reads five `{float, float, float}` varargs:
//! four fit the XMM register save area (two pieces each) and the fifth
//! must come wholly from the overflow area, so a wrong cursor advance
//! on either path changes the result. The 24-byte callee exercises
//! the overflow-only path for aggregates over 16 bytes. Distinct
//! values per argument make slot order observable.

#![cfg(all(target_arch = "x86_64", target_os = "linux"))]

const MAIN_C: &str = r#"
#include <stdio.h>

extern float sumh3(int n, ...);
extern long sumbig(int n, ...);

struct H3 { float a, b, c; };
struct Big { long a, b, c; };

int main(void) {
    struct H3 h1 = {1.0f, 0.0f, 0.0f};
    struct H3 h2 = {2.0f, 0.0f, 0.0f};
    struct H3 h3 = {3.0f, 0.0f, 0.0f};
    struct H3 h4 = {4.0f, 0.0f, 0.0f};
    struct H3 h5 = {5.0f, 0.0f, 0.0f};
    printf("h3=%.1f\n", sumh3(5, h1, h2, h3, h4, h5));

    struct Big b1 = {100, 200, 300};
    struct Big b2 = {4000, 5000, 6000};
    printf("big=%ld\n", sumbig(2, b1, b2));
    return 0;
}
"#;

const MIR: &str = r#"
.func @sumh3 sig=(i32, ...) -> f32
.params %0:i32
b0:
  %1:ptr(struct<24>{0:i32,4:i32,8:ptr(i8),16:ptr(i8)}) = alloca struct<24>{0:i32,4:i32,8:ptr(i8),16:ptr(i8)}
  vastart %1
  %2:ptr(struct<12>{0:f32,4:f32,8:f32}) = alloca struct<12>{0:f32,4:f32,8:f32}
  %3:struct<12>{0:f32,4:f32,8:f32} = vaarg %1
  store %2, %3
  %4:ptr(f32) = gep %2 field 0
  %5:f32 = load %4
  %6:struct<12>{0:f32,4:f32,8:f32} = vaarg %1
  store %2, %6
  %7:ptr(f32) = gep %2 field 0
  %8:f32 = load %7
  %9:f32 = fmul %5, f32:0x41200000
  %11:f32 = fadd %9, %8
  %12:struct<12>{0:f32,4:f32,8:f32} = vaarg %1
  store %2, %12
  %13:ptr(f32) = gep %2 field 0
  %14:f32 = load %13
  %15:f32 = fmul %11, f32:0x41200000
  %17:f32 = fadd %15, %14
  %18:struct<12>{0:f32,4:f32,8:f32} = vaarg %1
  store %2, %18
  %19:ptr(f32) = gep %2 field 0
  %20:f32 = load %19
  %21:f32 = fmul %17, f32:0x41200000
  %23:f32 = fadd %21, %20
  %24:struct<12>{0:f32,4:f32,8:f32} = vaarg %1
  store %2, %24
  %25:ptr(f32) = gep %2 field 0
  %26:f32 = load %25
  %27:f32 = fmul %23, f32:0x41200000
  %29:f32 = fadd %27, %26
  vaend %1
  ret %29

.func @sumbig sig=(i32, ...) -> i64
.params %0:i32
b0:
  %1:ptr(struct<24>{0:i32,4:i32,8:ptr(i8),16:ptr(i8)}) = alloca struct<24>{0:i32,4:i32,8:ptr(i8),16:ptr(i8)}
  vastart %1
  %2:ptr(struct<24>{0:i64,8:i64,16:i64}) = alloca struct<24>{0:i64,8:i64,16:i64}
  %3:struct<24>{0:i64,8:i64,16:i64} = vaarg %1
  store %2, %3
  %4:ptr(i64) = gep %2 field 0
  %5:i64 = load %4
  %6:ptr(i64) = gep %2 field 1
  %7:i64 = load %6
  %8:i64 = add %5, %7
  %9:ptr(i64) = gep %2 field 2
  %10:i64 = load %9
  %11:i64 = add %8, %10
  %12:struct<24>{0:i64,8:i64,16:i64} = vaarg %1
  store %2, %12
  %13:ptr(i64) = gep %2 field 0
  %14:i64 = load %13
  %15:i64 = add %11, %14
  %16:ptr(i64) = gep %2 field 1
  %17:i64 = load %16
  %18:i64 = add %15, %17
  %19:ptr(i64) = gep %2 field 2
  %20:i64 = load %19
  %21:i64 = add %18, %20
  vaend %1
  ret %21
"#;

#[test]
fn sysv_variadic_aggregate_va_arg() {
    let mut module = glcc_mir::parse_module(MIR).expect("MIR parses");
    glcc_mir::optimize_with(&mut module, glcc_mir::OptLevel::None, glcc_mir::OptConfig::native());
    let out = glcc_codegen::emit_module(&module, glcc_codegen::Arch::X86_64).expect("native object");

    let dir = std::env::temp_dir().join("glcc-native-sysv-vaarg");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("va.o"), &out.object).unwrap();
    std::fs::write(dir.join("main.c"), MAIN_C).unwrap();

    let run = |cmd: &mut std::process::Command| {
        let out = cmd.output().expect("spawn");
        assert!(out.status.success(), "{cmd:?} failed:\n{}", String::from_utf8_lossy(&out.stderr));
        out
    };
    run(std::process::Command::new("cc").arg("main.c").arg("va.o").arg("-o").arg("va").current_dir(&dir));
    let out = run(std::process::Command::new("./va").current_dir(&dir));
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("h3=12345.0"), "missing h3 line:\n{text}");
    assert!(text.contains("big=15600"), "missing big line:\n{text}");
}
