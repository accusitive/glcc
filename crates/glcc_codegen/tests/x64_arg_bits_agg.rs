//! A scalar-bits argument (raw i64/f64 bits) passed for an aggregate
//! by-value parameter: the call's piece loads must read the bits from
//! a spill slot, not dereference the bits register as an address.

#![cfg(all(target_arch = "x86_64", target_os = "linux"))]

const MIR: &str = r#"
.func @callee sig=(struct<8>{0:f64}) -> f64
.params %0:struct<8>{0:f64}
b0:
  %1:f64 = extract %0, 0
  ret %1

.func @caller sig=(i64) -> f64
.params %0:i64
b0:
  %1:f64 = call @callee i64 %0
  ret %1
"#;

#[test]
fn scalar_bits_arg_for_aggregate_param() {
    let mut module = glcc_mir::parse_module(MIR).expect("MIR parses");
    glcc_mir::optimize_with(&mut module, glcc_mir::OptLevel::None, glcc_mir::OptConfig::native());
    let out = glcc_codegen::emit_module(&module, glcc_codegen::Arch::X86_64).expect("native object");
    let dir = std::env::temp_dir().join("glcc-native-argbits");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("ab.o"), &out.object).unwrap();
    std::fs::write(
        dir.join("main.c"),
        "double caller(long);\n#include <math.h>\nint main(void) { return fabs(caller(4611686018427387904L) - 2.0) < 1e-9 ? 0 : 1; }\n",
    )
    .unwrap();
    let run = |cmd: &mut std::process::Command| {
        let out = cmd.output().expect("spawn");
        assert!(out.status.success(), "{cmd:?} failed:\n{}", String::from_utf8_lossy(&out.stderr));
        out
    };
    run(std::process::Command::new("cc").arg("main.c").arg("ab.o").arg("-o").arg("ab").arg("-lm").current_dir(&dir));
    run(std::process::Command::new("./ab").current_dir(&dir));
}
