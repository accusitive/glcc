//! Nested aggregate copies with unsorted field offsets (the RawVec
//! shape the rustc translator builds: buf field at offset 8, cap at
//! offset 0): GEP field stores, nested struct loads/stores, and
//! extracts must land each field at its MIR offset.

#![cfg(all(target_arch = "x86_64", target_os = "linux"))]

const MIR: &str = r#"
.func @nested_agg sig=(i64, i64, i64) -> i64
.params %0:i64, %1:i64, %2:i64
b0:
  %3:ptr(struct<16>{8:i64,0:i64}) = alloca struct<16>{8:i64,0:i64}
  %4:ptr(i64) = gep %3, field 0
  store %4, %0
  %5:ptr(i64) = gep %3, field 1
  store %5, %1
  %6:struct<16>{8:i64,0:i64} = load %3
  %7:ptr(struct<16>{0:struct<16>{8:i64,0:i64},16:struct<0>{}}) = alloca struct<16>{0:struct<16>{8:i64,0:i64},16:struct<0>{}}
  %8:ptr(struct<16>{8:i64,0:i64}) = gep %7, field 0
  store %8, %6
  %9:struct<16>{0:struct<16>{8:i64,0:i64},16:struct<0>{}} = load %7
  %10:ptr(struct<24>{0:struct<16>{0:struct<16>{8:i64,0:i64},16:struct<0>{}},16:i64}) = alloca struct<24>{0:struct<16>{0:struct<16>{8:i64,0:i64},16:struct<0>{}},16:i64}
  %11:ptr(struct<16>{0:struct<16>{8:i64,0:i64},16:struct<0>{}}) = gep %10, field 0
  store %11, %9
  %12:ptr(i64) = gep %10, field 1
  store %12, %2
  %13:struct<24>{0:struct<16>{0:struct<16>{8:i64,0:i64},16:struct<0>{}},16:i64} = load %10
  %14:struct<16>{0:struct<16>{8:i64,0:i64},16:struct<0>{}} = extract %13, 0
  %15:struct<16>{8:i64,0:i64} = extract %14, 0
  %16:i64 = extract %15, 0
  %17:i64 = extract %15, 1
  %18:i64 = extract %13, 1
  %19:i64 = mul %16, 1000000
  %20:i64 = mul %17, 1000
  %21:i64 = add %19, %20
  %22:i64 = add %21, %18
  ret %22
"#;

#[test]
fn nested_agg_fields_land_at_offsets() {
    let mut module = glcc_mir::parse_module(MIR).expect("MIR parses");
    glcc_mir::optimize_with(&mut module, glcc_mir::OptLevel::None, glcc_mir::OptConfig::native());
    let out = glcc_codegen::emit_module(&module, glcc_codegen::Arch::X86_64).expect("native object");
    let dir = std::env::temp_dir().join("glcc-native-nested-agg");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("nagg.o"), &out.object).unwrap();
    std::fs::write(
        dir.join("main.c"),
        "long nested_agg(long, long, long);\nint main(void) { return nested_agg(111, 222, 33) == 111222033L ? 0 : 1; }\n",
    )
    .unwrap();
    let run = |cmd: &mut std::process::Command| {
        let out = cmd.output().expect("spawn");
        assert!(out.status.success(), "{cmd:?} failed:\n{}", String::from_utf8_lossy(&out.stderr));
        out
    };
    run(std::process::Command::new("cc").arg("main.c").arg("nagg.o").arg("-o").arg("nagg").current_dir(&dir));
    run(std::process::Command::new("./nagg").current_dir(&dir));
}
