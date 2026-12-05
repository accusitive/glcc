//! Regression: aarch64 selection used to panic on `clz`/`ctz`
//! (`cannot select Clz(2)`), the shape `__builtin_clz`/`__builtin_ctz`
//! lower to. The counts go through `clz`; trailing counts reverse the
//! bits first (`rbit; clz`).

fn listing(mir: &str) -> String {
    let mut module = glcc_mir::parse_module(mir).expect("MIR parses");
    glcc_mir::optimize_with(&mut module, glcc_mir::OptLevel::None, glcc_mir::OptConfig::native());
    glcc_codegen::emit_module(&module, glcc_codegen::Arch::Aarch64).expect("native object").asm
}

#[test]
fn leading_zeros_selects_clz() {
    let asm = listing(
        r#"
.func @clz32 sig=(i32) -> i32
.params %0:i32
b0:
  %1:i32 = clz %0
  ret %1
"#,
    );
    assert!(asm.contains("clz"), "expected a clz instruction:\n{asm}");
}

#[test]
fn trailing_zeros_selects_rbit_clz() {
    let asm = listing(
        r#"
.func @ctz32 sig=(i32) -> i32
.params %0:i32
b0:
  %1:i32 = ctz %0
  ret %1
"#,
    );
    assert!(asm.contains("rbit"), "expected an rbit instruction:\n{asm}");
    assert!(asm.contains("clz"), "expected a clz instruction:\n{asm}");
}

/// Narrow ctz sets a sentinel above the value (`orr`) so a zero operand
/// counts the operand width rather than the register width, matching
/// Cranelift's `ctz.i8`/`ctz.i16`.
#[test]
fn trailing_zeros_at_narrow_width_sets_sentinel() {
    let asm = listing(
        r#"
.func @ctz8 sig=(i8) -> i8
.params %0:i8
b0:
  %1:i8 = ctz %0
  ret %1
"#,
    );
    assert!(asm.contains("orr"), "expected a sentinel orr:\n{asm}");
    assert!(asm.contains("rbit"), "expected an rbit instruction:\n{asm}");
    assert!(asm.contains("clz"), "expected a clz instruction:\n{asm}");
}
