//! Native aarch64 quad floats: F128 values move in q registers, and
//! everything the ISA cannot do in one instruction (arithmetic,
//! comparisons, conversions) lowers to the vendored `__glcc_*tf*`
//! soft-float helpers instead of panicking.

fn listing(mir: &str) -> String {
    let mut module = glcc_mir::parse_module(mir).expect("MIR parses");
    glcc_mir::optimize_with(&mut module, glcc_mir::OptLevel::None, glcc_mir::OptConfig::native());
    glcc_codegen::emit_module(&module, glcc_codegen::Arch::Aarch64).expect("native object").asm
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

    let asm = listing(
        r#"
.func @qdiv sig=(f128, f128) -> f128
.params %0:f128, %1:f128
b0:
  %2:f128 = fdiv %0, %1
  ret %2
"#,
    );
    assert!(asm.contains("__glcc_divtf3"), "expected the quad helper call:\n{asm}");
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

    let asm = listing(
        r#"
.func @quno sig=(f128, f128) -> bool
.params %0:f128, %1:f128
b0:
  %2:bool = fcmp.uno %0, %1
  ret %2
"#,
    );
    assert!(asm.contains("__glcc_unordtf2"), "expected the quad compare call:\n{asm}");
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

    let asm = listing(
        r#"
.func @itoq sig=(i64) -> f128
.params %0:i64
b0:
  %1:f128 = uitof %0
  ret %1
"#,
    );
    assert!(asm.contains("__glcc_floatunditf"), "expected the int conversion helper:\n{asm}");

    let asm = listing(
        r#"
.func @qtoi sig=(f128) -> i32
.params %0:f128
b0:
  %1:i32 = sftoi %0
  ret %1
"#,
    );
    assert!(asm.contains("__glcc_fixtfsi"), "expected the int conversion helper:\n{asm}");
}

#[test]
fn i128_conversions_call_the_wrappers() {
    // Default config keeps i128 scalar: the backend lowers through
    // the rt/glccrt.c wrappers with the integer as a register pair.
    let listing_scalar = |mir: &str| -> String {
        let mut module = glcc_mir::parse_module(mir).expect("MIR parses");
        glcc_mir::optimize_with(&mut module, glcc_mir::OptLevel::None, glcc_mir::OptConfig::default());
        glcc_codegen::emit_module(&module, glcc_codegen::Arch::Aarch64).expect("native object").asm
    };
    let asm = listing_scalar(
        r#"
.func @itoq sig=(i128) -> f128
.params %0:i128
b0:
  %1:f128 = sitof %0
  ret %1
"#,
    );
    assert!(asm.contains("__glccrt_f128_from_i128"), "expected the from-i128 wrapper:\n{asm}");

    let asm = listing_scalar(
        r#"
.func @qtoi sig=(f128) -> i128
.params %0:f128
b0:
  %1:i128 = sftoi %0
  ret %1
"#,
    );
    assert!(asm.contains("__glccrt_f128_to_i128"), "expected the to-i128 wrapper:\n{asm}");
}

#[test]
fn f128_sqrt_calls_libm_sqrtl() {
    let asm = listing(
        r#"
.func @qsqrt sig=(f128) -> f128
.params %0:f128
b0:
  %1:f128 = sqrt %0
  ret %1
"#,
    );
    assert!(asm.contains("sqrtl"), "expected the sqrtl call:\n{asm}");
}
