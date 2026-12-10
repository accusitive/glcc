//! Regression: a remainder whose dividend is divided again must
//! not reuse the quotient the remainder's `div` left in rax.
//!
//! `x86 div` writes both halves, but the rem form's spec defined
//! only rdx (the remainder), so a dividend living in rax across a
//! remainder was silently replaced by the quotient before its
//! second divide. `%` + `/` digit loops (SQLite's `et_printf`)
//! dropped every second digit at -O2, which mangled ALTER TABLE's
//! generated schema update (`printf('%.53s', ...)` became `%.3s`).

#![cfg(all(target_arch = "x86_64", target_os = "linux"))]

const REV_MIR: &str = r#"
.func @rev sig=(i64, i64) -> i64
.params %0:i64, %1:i64
b0:
  %2:i64 = mul %0, 0
  br b1(%0, %2)
b1(%4:i64, %5:i64):
  %6:bool = icmp.ne %4, 0
  brif %6 b2 b3(%5)
b2:
  %7:i64 = urem %4, %1
  %8:i64 = mul %5, 10
  %9:i64 = add %8, %7
  %10:i64 = udiv %4, %1
  br b1(%10, %9)
b3(%11:i64):
  ret %11
"#;

const MAIN_C: &str = r#"
#include <stdio.h>
long long rev(long long, long long);
int main(void) {
    long long a = rev(12345, 10);
    long long b = rev(999, 10);
    long long c = rev(123456789, 10);
    long long d = rev(255, 16);
    printf("%lld %lld %lld %lld\n", a, b, c, d);
    return (a == 54321 && b == 999 && c == 987654321 && d == 165) ? 0 : 1;
}
"#;

#[test]
fn urem_then_udiv_of_same_dividend_executes() {
    let mut module = glcc_mir::parse_module(REV_MIR).expect("MIR parses");
    glcc_mir::optimize_with(&mut module, glcc_mir::OptLevel::Speed, glcc_mir::OptConfig::native());
    let out = glcc_codegen::emit_module(&module, glcc_codegen::Arch::X86_64).expect("native object");
    let dir = std::env::temp_dir().join("glcc-native-divrem");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("rev.o"), &out.object).unwrap();
    std::fs::write(dir.join("main.c"), MAIN_C).unwrap();
    let exe = dir.join("divrem");
    let status = std::process::Command::new("cc")
        .args([
            "-O2",
            dir.join("main.c").to_str().unwrap(),
            dir.join("rev.o").to_str().unwrap(),
            "-o",
            exe.to_str().unwrap(),
        ])
        .status()
        .expect("spawn cc");
    assert!(status.success(), "link failed");
    let out = std::process::Command::new(&exe).output().expect("spawn");
    assert!(
        out.status.success(),
        "divrem exited {:?}: stdout={} stderr={}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "54321 999 987654321 165");
}
