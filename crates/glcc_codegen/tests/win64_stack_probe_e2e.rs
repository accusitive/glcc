//! Windows stack probing in the native prologue: a frame larger than a
//! page must touch every page while it grows the stack, because Windows
//! commits stack pages lazily and only grows the stack when its single
//! guard page is hit. Before the probe, one large `sub rsp` skipped the
//! guard page and the first access to the bottom of the frame faulted in
//! reserved-but-uncommitted memory (EDG's `process_expr_work` has a 30 KiB
//! frame, which is how the self-hosted `glcpp` crashed).
//!
//! A thread with an explicitly small stack reserve makes the failure
//! deterministic: without probing the 16 KiB frame does not fit in the
//! initially committed page.
//!
//! Skipped when no mingw-w64 toolchain is installed (CI's Windows runner
//! has MSVC only).

#![cfg(all(target_arch = "x86_64", target_os = "windows"))]

const MAIN_CPP: &str = r#"
#include <windows.h>
#include <cstdio>

extern "C" signed char big_frame(signed char);

static DWORD WINAPI run(LPVOID) {
    return (DWORD)(unsigned char)big_frame(42);
}

int main() {
    // Reserve 1 MiB but leave the initial commit at the image default, so
    // page-by-page probing is required to reach the bottom of
    // big_frame's 256 KiB frame.
    HANDLE h = CreateThread(nullptr, 1024 * 1024, run, nullptr,
                            STACK_SIZE_PARAM_IS_A_RESERVATION, nullptr);
    if (h == nullptr) {
        std::printf("CreateThread failed: %lu\n", GetLastError());
        return 2;
    }
    WaitForSingleObject(h, INFINITE);
    DWORD code = 0;
    GetExitCodeThread(h, &code);
    std::printf("big_frame: %lu\n", code);
    return code == 42 ? 0 : 1;
}
"#;

const MIR: &str = r#"
.func @big_frame sig=(i8) -> i8
.params %0:i8
b0:
  %1:ptr(i8) = alloca i8 x<262144>
  store %1, %0
  %2:i8 = load %1
  ret %2
"#;

#[test]
fn win64_large_frame_probes_the_stack() {
    let Some(mingw) = glcc_toolchain::mingw_dirs("x86_64-w64-mingw32") else {
        eprintln!("skipping: no mingw-w64 toolchain for x86_64-w64-mingw32");
        return;
    };
    let gxx = mingw.bin.join("g++.exe");
    assert!(gxx.is_file(), "mingw C++ driver not found at {}", gxx.display());

    let mut module = glcc_mir::parse_module(MIR).expect("module parses");
    glcc_mir::optimize_with(&mut module, glcc_mir::OptLevel::None, glcc_mir::OptConfig { vectorize: false });
    let out = glcc_codegen::emit_module(&module, glcc_codegen::Arch::X86_64Win).expect("native COFF object");

    let out_dir = std::env::temp_dir().join("glcc-native-win64-probe");
    std::fs::create_dir_all(&out_dir).unwrap();
    std::fs::write(out_dir.join("probe.o"), &out.object).unwrap();
    std::fs::write(out_dir.join("main.cpp"), MAIN_CPP).unwrap();

    let run = |cmd: &mut std::process::Command| {
        if let Some(path) = mingw.env_path() {
            cmd.env("PATH", path);
        }
        let out = cmd.output().expect("spawn");
        assert!(out.status.success(), "{cmd:?} failed:\n{}", String::from_utf8_lossy(&out.stderr));
        out
    };
    run(std::process::Command::new(&gxx)
        .arg("main.cpp")
        .arg("probe.o")
        .arg("-o")
        .arg("probe.exe")
        .current_dir(&out_dir));
    let out = run(std::process::Command::new(out_dir.join("probe.exe")).current_dir(&out_dir));
    let stdout = String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n");
    println!("{stdout}");
    assert!(stdout.contains("big_frame: 42"), "unexpected output:\n{stdout}");
}
