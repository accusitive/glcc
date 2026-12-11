//! Regression: aarch64 selection used to panic on `popcnt`
//! (`cannot select Popcnt(2)`), the shape `__builtin_popcount`
//! lowers to. Selection emits the SWAR parallel-bit summation.

fn listing(mir: &str) -> String {
    let mut module = glcc_mir::parse_module(mir).expect("MIR parses");
    glcc_mir::optimize_with(&mut module, glcc_mir::OptLevel::None, glcc_mir::OptConfig::native());
    glcc_codegen::emit_module(&module, glcc_codegen::Arch::Aarch64).expect("native object").asm
}

#[test]
fn popcount64_selects_swar() {
    let asm = listing(
        r#"
.func @pop64 sig=(i64) -> i32
.params %0:i64
b0:
  %1:i32 = popcnt %0
  ret %1
"#,
    );
    assert!(asm.contains("mul"), "expected the SWAR gathering multiply:\n{asm}");
    assert!(asm.contains("lsr"), "expected the SWAR shifts:\n{asm}");
}

#[test]
fn popcount32_selects_swar() {
    let asm = listing(
        r#"
.func @pop32 sig=(i32) -> i32
.params %0:i32
b0:
  %1:i32 = popcnt %0
  ret %1
"#,
    );
    assert!(asm.contains("mul"), "expected the SWAR gathering multiply:\n{asm}");
}
