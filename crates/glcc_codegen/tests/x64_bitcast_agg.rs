//! A `bitcast` involving an aggregate operand reinterprets the
//! aggregate's slot bytes: to an aggregate result it writes the
//! source bits into the result slot, from an aggregate source it
//! loads the result bits out of the source slot. Moving registers
//! instead defines the slot-address register (which `result_vreg`
//! defines with a `lea`) twice and never touches the slot.

#![cfg(all(target_arch = "x86_64", target_os = "linux"))]

const MIR: &str = r#"
.func @load_through_bitcast sig=(ptr(void)) -> ptr(void)
.params %0:ptr(void)
b0:
  br b1
b1():
  %1:struct<8>{0:ptr(void)} = bitcast %0
  %2:struct<8>{0:ptr(void)} = load %1
  %3:ptr(void) = extract %2, 0
  ret %3

.func @agg_through_bitcast sig=(ptr(void)) -> i64
.params %0:ptr(void)
b0:
  br b1
b1():
  %1:struct<8>{0:ptr(void)} = load %0
  %2:struct<8>{0:i64} = bitcast %1
  %3:i64 = extract %2, 0
  ret %3

.func @scalar_through_bitcast sig=(ptr(void)) -> i64
.params %0:ptr(void)
b0:
  br b1
b1():
  %1:struct<8>{0:ptr(void)} = load %0
  %2:i64 = bitcast %1
  ret %2
"#;

#[test]
fn bitcast_to_aggregate_loads() {
    let mut module = glcc_mir::parse_module(MIR).expect("MIR parses");
    glcc_mir::optimize_with(&mut module, glcc_mir::OptLevel::None, glcc_mir::OptConfig::native());
    let out = glcc_codegen::emit_module(&module, glcc_codegen::Arch::X86_64).expect("native object");
    let dir = std::env::temp_dir().join("glcc-native-bitcast-agg");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("bc.o"), &out.object).unwrap();
    std::fs::write(
        dir.join("main.c"),
        "void *load_through_bitcast(void *);\nlong agg_through_bitcast(void *);\nlong scalar_through_bitcast(void *);\n#include <stdint.h>\nstatic int target;\nstatic void *cell;\nint main(void) { cell = &target; void *r = load_through_bitcast(&cell); long v = agg_through_bitcast(&cell); long w = scalar_through_bitcast(&cell); return r == &cell && v == (long)(uintptr_t)&target && w == (long)(uintptr_t)&target ? 0 : 1; }\n",
    )
    .unwrap();
    let run = |cmd: &mut std::process::Command| {
        let out = cmd.output().expect("spawn");
        assert!(out.status.success(), "{cmd:?} failed:\n{}", String::from_utf8_lossy(&out.stderr));
        out
    };
    run(std::process::Command::new("cc").arg("main.c").arg("bc.o").arg("-o").arg("bc").current_dir(&dir));
    run(std::process::Command::new("./bc").current_dir(&dir));
}
