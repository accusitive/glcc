//! Thread-local storage through the native backend. Definitions land
//! in `.tbss`/`.tdata` (ELF) or `.tls$` (COFF) with TLS symbols, and
//! accesses resolve to the current thread's copy: a worker thread's
//! writes must not be visible in the main thread, and an initialized
//! variable reads its initializer in every thread.

#![cfg(all(target_arch = "x86_64", target_os = "linux"))]

const TLS_MIR: &str = r#"
.global @tls_var tls ty=i32 init=zeroinit
.global @tls_init tls ty=i32 init=42
.func @get_var sig=() -> i32
b0:
  %0:ptr(i32) = globaladdr @tls_var
  %1:i32 = load %0
  ret %1
.func @set_var sig=(i32) -> void
.params %0:i32
b0:
  %1:ptr(i32) = globaladdr @tls_var
  store %1, %0
  ret
.func @get_init sig=() -> i32
b0:
  %0:ptr(i32) = globaladdr @tls_init
  %1:i32 = load %0
  ret %1
.func @set_init sig=(i32) -> void
.params %0:i32
b0:
  %1:ptr(i32) = globaladdr @tls_init
  store %1, %0
  ret
"#;

const MAIN_C: &str = r#"
#include <stdio.h>
#include <pthread.h>
int get_var(void); void set_var(int);
int get_init(void); void set_init(int);
static void *worker(void *arg) {
    (void)arg;
    set_var(7);
    int seen_init = get_init();
    printf("worker var=%d init=%d\n", get_var(), seen_init);
    return (void *)(long)(get_var() == 7 && seen_init == 42);
}
int main(void) {
    set_var(1);
    set_init(1);
    pthread_t th;
    if (pthread_create(&th, 0, worker, 0) != 0) return 2;
    void *ret = 0;
    pthread_join(th, &ret);
    printf("main var=%d init=%d\n", get_var(), get_init());
    int ok = ret == (void *)1 && get_var() == 1 && get_init() == 1;
    printf(ok ? "OK\n" : "FAILED\n");
    return ok ? 0 : 1;
}
"#;

fn emit(arch: glcc_codegen::Arch) -> Vec<u8> {
    let mut module = glcc_mir::parse_module(TLS_MIR).expect("MIR parses");
    glcc_mir::optimize_with(&mut module, glcc_mir::OptLevel::None, glcc_mir::OptConfig::native());
    glcc_codegen::emit_module(&module, arch).expect("native object").object
}

#[test]
fn tls_is_per_thread() {
    let object = emit(glcc_codegen::Arch::X86_64);
    // The definitions are TLS symbols in TLS sections, not ordinary
    // data: a plain `.data` placement would share storage.
    use object::read::{Object, ObjectSection, ObjectSymbol};
    let file = object::File::parse(object.as_slice()).expect("object parses");
    for name in ["tls_var", "tls_init"] {
        let sym = file.symbols().find(|s| s.name() == Ok(name)).unwrap_or_else(|| panic!("{name} symbol"));
        assert_eq!(sym.kind(), object::SymbolKind::Tls, "{name} must be a TLS symbol");
    }
    assert!(file.sections().any(|s| s.name() == Ok(".tbss")), "zero TLS needs .tbss");
    assert!(file.sections().any(|s| s.name() == Ok(".tdata")), "initialized TLS needs .tdata");
    assert!(!file.sections().any(|s| s.name() == Ok(".bss") && s.size() > 0), "TLS must not land in .bss");

    let dir = std::env::temp_dir().join("glcc-native-tls");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("tls.o"), &object).unwrap();
    std::fs::write(dir.join("main.c"), MAIN_C).unwrap();
    let run = |cmd: &mut std::process::Command| {
        let out = cmd.output().expect("spawn");
        assert!(out.status.success(), "{cmd:?} failed:\n{}", String::from_utf8_lossy(&out.stderr));
        out
    };
    run(std::process::Command::new("cc")
        .arg("main.c")
        .arg("tls.o")
        .arg("-pthread")
        .arg("-o")
        .arg("tls")
        .current_dir(&dir));
    let out = run(std::process::Command::new("./tls").current_dir(&dir));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("worker var=7 init=42"), "worker sees its own copies:\n{stdout}");
    assert!(stdout.contains("main var=1 init=1"), "main is unaffected by the worker:\n{stdout}");
    assert!(stdout.trim_end().ends_with("OK"), "{stdout}");
}

#[test]
fn windows_tls_uses_native_tls() {
    let object = emit(glcc_codegen::Arch::X86_64Win);
    use object::read::{Object, ObjectSection, ObjectSymbol};
    let file = object::File::parse(object.as_slice()).expect("object parses");
    assert!(file.sections().any(|s| s.name() == Ok(".tls$")), "TLS definitions need a .tls$ section");
    assert!(file.symbols().any(|s| s.name() == Ok("_tls_index")), "access goes through _tls_index");
    // No plain PC-relative reference to the variables in data/bss
    // clothing: the definitions live only in `.tls$`.
    for name in ["tls_var", "tls_init"] {
        let sym = file.symbols().find(|s| s.name() == Ok(name)).expect("symbol");
        let section = sym.section_index().and_then(|i| file.section_by_index(i).ok()).expect("section");
        assert_eq!(section.name(), Ok(".tls$"), "{name} is defined in .tls$");
    }
}
