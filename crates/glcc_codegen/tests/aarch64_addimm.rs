//! Add/subtract immediates use the shifted imm12 encoding
//! (`#1, lsl #12` for 4096) and split into low+shifted-high pairs
//! below 2^24, instead of materializing the constant in a register.

fn listing(mir: &str) -> String {
    let mut module = glcc_mir::parse_module(mir).expect("MIR parses");
    glcc_mir::optimize_with(&mut module, glcc_mir::OptLevel::None, glcc_mir::OptConfig::native());
    glcc_codegen::emit_module(&module, glcc_codegen::Arch::Aarch64).expect("native object").asm
}

fn add_listing(c: i64) -> String {
    listing(&format!(
        r#"
.func @addc sig=(i64) -> i64
.params %0:i64
b0:
  %1:i64 = add %0, {c}
  ret %1
"#,
    ))
}

#[test]
fn shifted_imm12_for_multiples_of_4096() {
    let asm = add_listing(4096);
    assert!(asm.contains("add.i"), "expected an add-immediate:\n{asm}");
    assert!(asm.contains("$4096"), "expected the shifted imm12 form:\n{asm}");
    assert!(!asm.contains("const "), "no constant materialization:\n{asm}");
}

#[test]
fn split_low_and_high_parts() {
    let asm = add_listing(70000);
    assert!(asm.contains("$368"), "expected the low imm12 part:\n{asm}");
    assert!(asm.contains("$69632"), "expected the shifted high part:\n{asm}");
    assert!(!asm.contains("const "), "no constant materialization:\n{asm}");
}

#[test]
fn negative_constant_subtracts() {
    let asm = add_listing(-8192);
    assert!(asm.contains("sub.i"), "expected a sub-immediate:\n{asm}");
    assert!(asm.contains("$8192"), "expected the shifted imm12 magnitude:\n{asm}");
}
