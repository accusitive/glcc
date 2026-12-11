//! Regression: ppc64 selection used to panic on `clz`/`ctz`/`popcnt`
//! (`cannot select Clz(2)`), the shapes `__builtin_clz`/`__builtin_ctz`/
//! `__builtin_popcount` lower to. Counts go through `cntlzd`
//! (trailing counts via the low bit), popcount through `popcntb`.

fn listing(mir: &str) -> String {
    let mut module = glcc_mir::parse_module(mir).expect("MIR parses");
    glcc_mir::optimize_with(&mut module, glcc_mir::OptLevel::None, glcc_mir::OptConfig::native());
    glcc_codegen::emit_module(&module, glcc_codegen::Arch::Ppc64).expect("native object").asm
}

#[test]
fn leading_zeros_selects_cntlzd() {
    let asm = listing(
        r#"
.func @clz64 sig=(i64) -> i32
.params %0:i64
b0:
  %1:i32 = clz %0
  ret %1
"#,
    );
    assert!(asm.contains("cntlzd"), "expected a cntlzd instruction:\n{asm}");
}

#[test]
fn trailing_zeros_selects_lowbit_cntlzd() {
    let asm = listing(
        r#"
.func @ctz64 sig=(i64) -> i32
.params %0:i64
b0:
  %1:i32 = ctz %0
  ret %1
"#,
    );
    assert!(asm.contains("cntlzd"), "expected a cntlzd instruction:\n{asm}");
    assert!(asm.contains("neg"), "expected the low-bit negation:\n{asm}");
}

#[test]
fn popcount_selects_popcntb() {
    let asm = listing(
        r#"
.func @pop64 sig=(i64) -> i32
.params %0:i64
b0:
  %1:i32 = popcnt %0
  ret %1
"#,
    );
    assert!(asm.contains("popcntb"), "expected a popcntb instruction:\n{asm}");
}
