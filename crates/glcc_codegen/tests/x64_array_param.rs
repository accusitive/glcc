//! A by-value `Array` parameter rides one integer register as the
//! address of the caller's storage (the decayed-array slot), on both
//! sides of the call: the caller must not load the array into a
//! vector register and leave the integer register holding garbage.

#![cfg(all(target_arch = "x86_64", target_os = "linux"))]

const MIR: &str = r#"
.func @sum4 sig=([4 x i32]) -> i32
.params %0:[4 x i32]
b0:
  %1:ptr([4 x i32]) = alloca [4 x i32]
  store %1, %0
  %2:ptr(i32) = gep %1, 0
  %3:i32 = load %2
  %4:ptr(i32) = gep %1, 1
  %5:i32 = load %4
  %6:i32 = add %3, %5
  %7:ptr(i32) = gep %1, 2
  %8:i32 = load %7
  %9:i32 = add %6, %8
  %10:ptr(i32) = gep %1, 3
  %11:i32 = load %10
  %12:i32 = add %9, %11
  ret %12

.func @call_sum4 sig=() -> i32
b0:
  %1:ptr([4 x i32]) = alloca [4 x i32]
  %2:ptr(i32) = gep %1, 0
  store %2, 1
  %3:ptr(i32) = gep %1, 1
  store %3, 2
  %4:ptr(i32) = gep %1, 2
  store %4, 3
  %5:ptr(i32) = gep %1, 3
  store %5, 4
  %6:[4 x i32] = load %1
  %7:i32 = call @sum4 i32 %6
  ret %7
"#;

#[test]
fn array_param_call_execute() {
    let mut module = glcc_mir::parse_module(MIR).expect("MIR parses");
    glcc_mir::optimize_with(&mut module, glcc_mir::OptLevel::None, glcc_mir::OptConfig::native());
    let out = glcc_codegen::emit_module(&module, glcc_codegen::Arch::X86_64).expect("native object");
    let dir = std::env::temp_dir().join("glcc-native-array-param");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("arr.o"), &out.object).unwrap();
    std::fs::write(dir.join("main.c"), "int call_sum4(void);\nint main(void) { return call_sum4() == 10 ? 0 : 1; }\n").unwrap();
    let run = |cmd: &mut std::process::Command| {
        let out = cmd.output().expect("spawn");
        assert!(out.status.success(), "{cmd:?} failed:\n{}", String::from_utf8_lossy(&out.stderr));
        out
    };
    run(std::process::Command::new("cc").arg("main.c").arg("arr.o").arg("-o").arg("arr").current_dir(&dir));
    run(std::process::Command::new("./arr").current_dir(&dir));
}
