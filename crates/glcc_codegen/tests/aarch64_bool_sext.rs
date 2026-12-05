//! Regression: selecting a `sext` from `bool` on aarch64 used to define the
//! destination vreg twice (`uxtb dst, src; neg dst, dst`), which the SSA
//! validator rejects as a second definition. Debug builds validate SSA, so
//! this emission panicked in `regalloc2`. The zero-extended intermediate is
//! now a fresh vreg.

fn listing(mir: &str) -> String {
    let mut module = glcc_mir::parse_module(mir).expect("MIR parses");
    glcc_mir::optimize_with(&mut module, glcc_mir::OptLevel::None, glcc_mir::OptConfig::native());
    glcc_codegen::emit_module(&module, glcc_codegen::Arch::Aarch64).expect("native object").asm
}

#[test]
fn sign_extending_a_bool_defines_distinct_vregs() {
    let asm = listing(
        r#"
.func @sext_bool sig=(bool) -> i32
.params %0:bool
b0:
  %1:i32 = sext %0
  ret %1
"#,
    );
    assert!(asm.contains("uxtb"), "expected a uxtb canonicalization:\n{asm}");
    assert!(asm.contains("neg"), "expected a neg for the sign extension:\n{asm}");
}
