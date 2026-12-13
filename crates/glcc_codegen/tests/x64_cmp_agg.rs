//! An `icmp`/`fcmp`/`select` whose result type is an aggregate is
//! slot-homed: `result_vreg` materializes the slot address with a
//! `lea`, so defining the compare into that vreg defines it twice
//! (regalloc2 rejects it) and never writes the slot. The arms compute
//! into a temp and store it (or copy the chosen aggregate's bytes,
//! for `select`) into the result slot instead.

#![cfg(all(target_arch = "x86_64", target_os = "linux"))]

const MIR: &str = r#"
.func @icmp_agg sig=(i32, i32) -> i32
.params %0:i32, %1:i32
b0:
  br b1
b1():
  %2:struct<1>{0:i8} = icmp.sgt %0, %1
  %3:i8 = extract %2, 0
  %4:i32 = zext %3
  ret %4

.func @fcmp_agg sig=(f64, f64) -> i32
.params %0:f64, %1:f64
b0:
  br b1
b1():
  %2:struct<1>{0:i8} = fcmp.lt %0, %1
  %3:i8 = extract %2, 0
  %4:i32 = zext %3
  ret %4

.func @fcmp_agg_eq sig=(f64, f64) -> i32
.params %0:f64, %1:f64
b0:
  br b1
b1():
  %2:struct<1>{0:i8} = fcmp.eq %0, %1
  %3:i8 = extract %2, 0
  %4:i32 = zext %3
  ret %4

.func @select_agg sig=(bool, i64, i64) -> i64
.params %0:bool, %1:i64, %2:i64
b0:
  br b1
b1():
  %3:ptr(struct<8>{0:i64}) = alloca struct<8>{0:i64}
  store %3, %1
  %4:struct<8>{0:i64} = load %3
  %5:ptr(struct<8>{0:i64}) = alloca struct<8>{0:i64}
  store %5, %2
  %6:struct<8>{0:i64} = load %5
  %7:struct<8>{0:i64} = select %0, %4, %6
  %8:i64 = extract %7, 0
  ret %8
"#;

#[test]
fn cmp_to_aggregate_stores() {
    let mut module = glcc_mir::parse_module(MIR).expect("MIR parses");
    glcc_mir::optimize_with(&mut module, glcc_mir::OptLevel::None, glcc_mir::OptConfig::native());
    let out = glcc_codegen::emit_module(&module, glcc_codegen::Arch::X86_64).expect("native object");
    let dir = std::env::temp_dir().join("glcc-native-cmp-agg");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("cmp.o"), &out.object).unwrap();
    std::fs::write(
        dir.join("main.c"),
        "int icmp_agg(int, int);\nint fcmp_agg(double, double);\nint fcmp_agg_eq(double, double);\nlong select_agg(_Bool, long, long);\n#include <math.h>\nint main(void) { return icmp_agg(5, 3) == 1 && icmp_agg(3, 5) == 0 && icmp_agg(3, 3) == 0 && fcmp_agg(1.5, 2.5) == 1 && fcmp_agg(2.5, 1.5) == 0 && fcmp_agg(NAN, 1.0) == 0 && fcmp_agg_eq(2.0, 2.0) == 1 && fcmp_agg_eq(2.0, 3.0) == 0 && fcmp_agg_eq(NAN, NAN) == 0 && select_agg(1, 42, 7) == 42 && select_agg(0, 42, 7) == 7 ? 0 : 1; }\n",
    )
    .unwrap();
    let run = |cmd: &mut std::process::Command| {
        let out = cmd.output().expect("spawn");
        assert!(out.status.success(), "{cmd:?} failed:\n{}", String::from_utf8_lossy(&out.stderr));
        out
    };
    run(std::process::Command::new("cc").arg("main.c").arg("cmp.o").arg("-o").arg("cmpprog").arg("-lm").current_dir(&dir));
    run(std::process::Command::new("./cmpprog").current_dir(&dir));
}
