//! Regression: EDG ends a non-void function with an unreachable
//! `ret undef` when control cannot fall off the last statement. That
//! happens for float results (the bridge's `float_const_value` returns
//! `long double`, which is f64 on Windows), and the native backend used
//! to panic materializing an undef of a float type.

fn emit(mir: &str) {
    let mut module = glcc_mir::parse_module(mir).expect("MIR parses");
    glcc_mir::optimize_with(&mut module, glcc_mir::OptLevel::None, glcc_mir::OptConfig::native());
    glcc_codegen::emit_module_with_debug(&module, glcc_codegen::Arch::X86_64, false).expect("native object");
}

#[test]
fn unreachable_undef_return_of_f64() {
    emit(
        r#"
.func @undef_f64 sig=() -> f64
b0():
  ret undef
"#,
    );
}

#[test]
fn unreachable_undef_return_of_f32() {
    emit(
        r#"
.func @undef_f32 sig=() -> f32
b0():
  ret undef
"#,
    );
}
