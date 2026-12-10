//! Regression: the 16-bit byte swap must not select `BSWAP r16`.
//!
//! The 66-prefixed `0F C8+r` form does not byte-swap the low word
//! on x86 — executing it zeroes the operand (and with it every
//! cell pointer `__builtin_bswap16` reads in SQLite's btree
//! headers, which is how the speedtest1 harness produced
//! "database disk image is malformed"). GCC emits `rolw $8` for
//! `__builtin_bswap16`; 32- and 64-bit swaps keep `BSWAP`.

fn listing(mir: &str) -> String {
    let mut module = glcc_mir::parse_module(mir).expect("MIR parses");
    glcc_mir::optimize_with(&mut module, glcc_mir::OptLevel::None, glcc_mir::OptConfig::native());
    glcc_codegen::emit_module(&module, glcc_codegen::Arch::X86_64).expect("native object").asm
}

#[test]
fn bswap16_rotates_instead_of_bswap() {
    let asm = listing(
        r#"
.func @b16 sig=(i16) -> i16
.params %0:i16
b0:
  %1:i16 = bswap %0
  ret %1
"#,
    );
    assert!(asm.contains("rol"), "16-bit swap should rotate by 8:\n{asm}");
    assert!(!asm.contains("bswap"), "16-bit swap must not use BSWAP r16:\n{asm}");
}

#[test]
fn bswap32_and_64_still_use_bswap() {
    for (ty, name) in [("i32", "b32"), ("i64", "b64")] {
        let asm = listing(&format!(
            ".func @{name} sig=({ty}) -> {ty}\n.params %0:{ty}\nb0:\n  %1:{ty} = bswap %0\n  ret %1\n"
        ));
        assert!(asm.contains("bswap"), "{ty} swap keeps BSWAP:\n{asm}");
        assert!(!asm.contains("rol"), "{ty} swap needs no rotate:\n{asm}");
    }
}
