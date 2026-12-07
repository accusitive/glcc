//! Native x86-64 wide floats: F80/F128 are 16-byte Vec values, and
//! everything the ISA cannot do in one instruction (arithmetic,
//! comparisons, conversions) lowers to a helper libcall instead of
//! panicking.

fn listing(mir: &str) -> String {
    let mut module = glcc_mir::parse_module(mir).expect("MIR parses");
    glcc_mir::optimize_with(&mut module, glcc_mir::OptLevel::None, glcc_mir::OptConfig::native());
    glcc_codegen::emit_module(&module, glcc_codegen::Arch::X86_64).expect("native object").asm
}

#[test]
fn f128_arithmetic_calls_the_quad_helpers() {
    let asm = listing(
        r#"
.func @qadd sig=(f128, f128) -> f128
.params %0:f128, %1:f128
b0:
  %2:f128 = fadd %0, %1
  ret %2
"#,
    );
    assert!(asm.contains("__glcc_addtf3"), "expected the quad helper call:\n{asm}");
}

#[test]
fn f80_arithmetic_calls_the_x87_helpers() {
    let asm = listing(
        r#"
.func @ladd sig=(f80, f80) -> f80
.params %0:f80, %1:f80
b0:
  %2:f80 = fadd %0, %1
  ret %2
"#,
    );
    assert!(asm.contains("__glccrt_f80_add"), "expected the x87 helper call:\n{asm}");
}

#[test]
fn f128_compare_calls_the_comparison_helpers() {
    let asm = listing(
        r#"
.func @qlt sig=(f128, f128) -> bool
.params %0:f128, %1:f128
b0:
  %2:bool = fcmp.lt %0, %1
  ret %2
"#,
    );
    assert!(asm.contains("__glcc_letf2"), "expected the quad compare call:\n{asm}");
}

#[test]
fn f128_conversions_call_the_quad_helpers() {
    let asm = listing(
        r#"
.func @qtof sig=(f128) -> f64
.params %0:f128
b0:
  %1:f64 = fptrunc %0
  ret %1
"#,
    );
    assert!(asm.contains("__glcc_trunctfdf2"), "expected the truncation helper:\n{asm}");

    let asm = listing(
        r#"
.func @ftoq sig=(f64) -> f128
.params %0:f64
b0:
  %1:f128 = fpext %0
  ret %1
"#,
    );
    assert!(asm.contains("__glcc_extenddftf2"), "expected the extension helper:\n{asm}");
}
