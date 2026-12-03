//! End-to-end Windows C++ exception handling for the native backend:
//! hand-written MIR is emitted as a COFF object with SEH `.pdata`/`.xdata`,
//! linked against a mingw `g++` main, and run. The unwinder must walk
//! native frames, match types against the Itanium LSDA inside `.xdata`,
//! and hand landing pads the exception object and selector in
//! `rax`/`rdx` — including unwinding from a native throw into a C++
//! frame and catching a C++ throw in a native frame.
//!
//! Skipped when no mingw-w64 toolchain is installed (CI's Windows runner
//! has MSVC only).

#![cfg(all(target_arch = "x86_64", target_os = "windows"))]

const MAIN_CPP: &str = r#"
#include <cstdio>

extern "C" int catch_int(int x);
extern "C" int catch_two(int x);
extern "C" int catch_after_cleanup(int x);
extern "C" void throw_int(int x);
extern "C" void throw_double(double v);
extern "C" void note_cleanup();

static int cleanups;
extern "C" void note_cleanup() { ++cleanups; }

int main() {
    std::printf("catch_int: %d\n", catch_int(42));
    std::printf("catch_two: %d\n", catch_two(0));
    int after = catch_after_cleanup(44);
    std::printf("after cleanup: %d cleanups: %d\n", after, cleanups);
    // A throw from a native frame must unwind into this g++-compiled one.
    double dbl = 0;
    try {
        throw_double(2.5);
    } catch (double d) {
        dbl = d;
    }
    std::printf("cpp caught native double: %.1f\n", dbl);
    // And an exception thrown here must reach the native frame's handler.
    int escaped = 0;
    try {
        throw_int(9);
    } catch (int e) {
        escaped = e;
    }
    std::printf("cpp caught own int: %d\n", escaped);
    return 0;
}
"#;

const MIR: &str = r#"
.extern @__cxa_allocate_exception sig=(i64) -> ptr(void)
.extern @__cxa_throw sig=(ptr(void), ptr(void), ptr(void)) -> void
.extern @__gxx_personality_v0 sig=() -> i32
.extern @note_cleanup sig=() -> void
.dataextern @_ZTIi ty=ptr(void)
.dataextern @_ZTId ty=ptr(void)

.func @throw_int sig=(i32) -> void
.params %0:i32
b0:
  %1:ptr(void) = call.ext @__cxa_allocate_exception i64 4
  store %1, %0
  %2:ptr(void) = globaladdr @_ZTIi
  call.ext @__cxa_throw ptr(void) %1, ptr(void) %2, ptr(void) null
  unreachable

.func @throw_double sig=(f64) -> void
.params %0:f64
b0:
  %1:ptr(void) = call.ext @__cxa_allocate_exception i64 8
  store %1, %0
  %2:ptr(void) = globaladdr @_ZTId
  call.ext @__cxa_throw ptr(void) %1, ptr(void) %2, ptr(void) null
  unreachable

.func @middle sig=(i32) -> void
.params %0:i32
b0:
  call @throw_int i32 %0
  ret

.func @catch_int sig=(i32) -> i32 personality=@__gxx_personality_v0
.params %0:i32
b0:
  invoke @throw_int sig=(i32) -> void, i32 %0 to b1 unwind b2
b1():
  ret -1
b2(%3:ptr(void), %4:i64) .lpad [catch @_ZTIi]:
  %5:i32 = eh.typeid @_ZTIi
  ret %5

.func @cleanup sig=(i32) -> void personality=@__gxx_personality_v0
.params %0:i32
b0:
  invoke @middle sig=(i32) -> void, i32 %0 to b1 unwind b2
b1():
  ret
b2(%3:ptr(void), %4:i64) .lpad [cleanup]:
  call.ext @note_cleanup
  resume %3, %4

.func @catch_after_cleanup sig=(i32) -> i32 personality=@__gxx_personality_v0
.params %0:i32
b0:
  invoke @cleanup sig=(i32) -> void, i32 %0 to b1 unwind b2
b1():
  ret -1
b2(%3:ptr(void), %4:i64) .lpad [catch @_ZTIi]:
  %5:i32 = eh.typeid @_ZTIi
  ret %5

.func @catch_two sig=(i32) -> i32 personality=@__gxx_personality_v0
.params %0:i32
b0:
  invoke @throw_double sig=(f64) -> void, f64 f64:0x4004000000000000 to b1 unwind b2
b1():
  ret -1
b2(%3:ptr(void), %4:i64) .lpad [catch @_ZTIi, catch @_ZTId]:
  %5:i32 = eh.typeid @_ZTId
  ret %5
"#;

#[test]
fn win64_seh_unwinds_into_and_out_of_native_frames() {
    let Some(mingw) = glcc_toolchain::mingw_dirs("x86_64-w64-mingw32") else {
        eprintln!("skipping: no mingw-w64 toolchain for x86_64-w64-mingw32");
        return;
    };
    let gxx = mingw.bin.join("g++.exe");
    assert!(gxx.is_file(), "mingw C++ driver not found at {}", gxx.display());

    let mut module = glcc_mir::parse_module(MIR).expect("EH module parses");
    glcc_mir::optimize_with(&mut module, glcc_mir::OptLevel::None, glcc_mir::OptConfig { vectorize: false });
    let out = glcc_codegen::emit_module(&module, glcc_codegen::Arch::X86_64Win).expect("native COFF object");

    let out_dir = std::env::temp_dir().join("glcc-native-win64-eh");
    std::fs::create_dir_all(&out_dir).unwrap();
    std::fs::write(out_dir.join("eh.o"), &out.object).unwrap();
    std::fs::write(out_dir.join("main.cpp"), MAIN_CPP).unwrap();

    let run = |cmd: &mut std::process::Command| {
        if let Some(path) = mingw.env_path() {
            cmd.env("PATH", path);
        }
        let out = cmd.output().expect("spawn");
        assert!(out.status.success(), "{cmd:?} failed:\n{}", String::from_utf8_lossy(&out.stderr));
        out
    };
    run(std::process::Command::new(&gxx).arg("main.cpp").arg("eh.o").arg("-o").arg("eh.exe").current_dir(&out_dir));
    let out = run(std::process::Command::new(out_dir.join("eh.exe")).current_dir(&out_dir));
    let stdout = String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n");
    println!("{stdout}");
    for line in [
        "catch_int: 1",
        "catch_two: 2",
        "after cleanup: 1 cleanups: 1",
        "cpp caught native double: 2.5",
        "cpp caught own int: 9",
    ] {
        assert!(stdout.contains(line), "missing {line:?} in:\n{stdout}");
    }
}
