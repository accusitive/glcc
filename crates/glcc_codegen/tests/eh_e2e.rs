//! End-to-end EH for the native (Cranelift-free) backend: hand-written MIR
//! modules emitted through `glcc_codegen`, linked with a C++ main, and run.
//! The unwinder must walk native frames, match types against the emitted
//! LSDAs, and hand landing pads the selector, including unwinding through a
//! plain frame and resuming after a cleanup.

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
mod native_eh {
    const MAIN_CPP: &str = r#"
#include <cstdio>

extern "C" int catch_int(int x);
extern "C" int catch_through_plain(int x);
extern "C" int catch_after_cleanup(int x);
extern "C" long catch_with_frame(int x);
extern "C" int plain_call_then_invoke(int x);
extern "C" int catch_two(int x);
extern "C" int catch_all(int x);
extern "C" int catch_mismatch(int x);
extern "C" int typed_cleanup_mismatch(int x);
extern "C" int dispatch(int which);
extern "C" int throw_from_handler(int x);
extern "C" long pad_clobber(long v);
extern "C" int catch_invoke_result(int x);
extern "C" void note_cleanup();
extern "C" void throw_int(int x);
extern "C" void throw_double(double v);

static int cleanups;

extern "C" void note_cleanup() { ++cleanups; }

// Returns a value: an invoke inside a landing pad must pass its result
// through the normal edge's parameter without making the parameter a
// second definition of the call's destination.
extern "C" int bump(int x) { return x + 1; }

// Called from a landing pad: writes 16-byte-aligned stack storage (compiled
// with -O2, so the stores are SSE aligned moves) and clobbers the memory
// below the caller's rsp. A pad entered with a misaligned stack pointer
// faults here, and one whose frame slots sit below rsp loses its locals.
extern "C" long pad_clobber(long v) {
    alignas(16) volatile long buf[8];
    for (int i = 0; i < 8; ++i) buf[i] = v + i;
    return buf[0] + buf[7];
}

int main() {
    int sel = catch_int(42);
    std::printf("catch_int selector: %d\n", sel);
    int plain = catch_through_plain(43);
    std::printf("plain selector: %d\n", plain);
    int cleaned = catch_after_cleanup(44);
    std::printf("cleanup selector: %d cleanups: %d\n", cleaned, cleanups);
    long framed = catch_with_frame(45);
    std::printf("framed selector: %ld\n", framed);
    int from_native = 0;
    try {
        throw_int(46);
    } catch (int e) {
        from_native = e;
    }
    std::printf("cpp caught native throw: %d\n", from_native);
    // The throw comes from a plain call in a frame that also has a handler:
    // it must keep unwinding past that frame into this one.
    int outer = 0;
    try {
        plain_call_then_invoke(47);
    } catch (int e) {
        outer = e;
    }
    std::printf("outer caught plain call: %d\n", outer);
    int two = catch_two(0);
    std::printf("two-type selector: %d\n", two);
    int all = catch_all(0);
    std::printf("catch-all selector: %d\n", all);
    double dbl = 0;
    try {
        throw_double(3.5);
    } catch (double d) {
        dbl = d;
    }
    std::printf("cpp caught native double: %.1f\n", dbl);
    // A native frame whose only handler is for a different type must
    // decline and let the exception keep unwinding to this frame.
    double escaped = 0;
    try {
        catch_mismatch(0);
    } catch (double d) {
        escaped = d;
    }
    std::printf("mismatched native catch escaped: %.1f\n", escaped);
    // The EDG emitter spells the canonical landing pad as
    // `[catch ..., cleanup]`: a non-matching type still enters the pad
    // through the cleanup action, which must clean up and resume.
    double through = 0;
    try {
        typed_cleanup_mismatch(0);
    } catch (double d) {
        through = d;
    }
    std::printf("typed cleanup mismatch: %.1f cleanups: %d\n", through, cleanups);
    // The EDG emitter dispatches a landing pad with a switch on the
    // selector; several invokes can share one pad.
    int d0 = dispatch(0);
    int d1 = dispatch(1);
    std::printf("dispatch selectors: %d %d\n", d0, d1);
    // An exception thrown from a call inside a catch handler is not caught
    // by that try: it unwinds through the handler's cleanup pad and out of
    // the function.
    int before_handler = cleanups;
    double nested = 0;
    try {
        throw_from_handler(0);
    } catch (double d) {
        nested = d;
    }
    std::printf("throw from handler: %.1f cleanups: %d\n", nested, cleanups - before_handler);
    int bumped = catch_invoke_result(1);
    std::printf("invoke result in handler: %d\n", bumped);
    return sel == 1 && plain == 1 && cleaned == 1 && cleanups == 4 && framed == 24698 && from_native == 46 && outer == 47
        && two == 2 && all == 2 && dbl == 3.5 && escaped == 2.5 && through == 2.5 && d0 == 1 && d1 == 2 && nested == 2.5
        && bumped == 42 ? 0 : 1;
}
"#;

    fn run_object(name: &str, mir: &str, debug: bool, opt: glcc_mir::OptLevel) {
        let mut module = glcc_mir::parse_module(mir).expect("EH module parses");
        // The driver always runs the shared pass pipeline, even at -O0;
        // this helper pins the non-vectorizing config so the EH cases do
        // not depend on x86-64 SIMD selection.
        glcc_mir::optimize_with(&mut module, opt, glcc_mir::OptConfig::native());
        let out = glcc_codegen::emit_module_with_debug(&module, glcc_codegen::Arch::X86_64, debug).expect("native object");
        let out_dir = std::env::temp_dir().join(format!("glcc-native-eh-{name}"));
        std::fs::create_dir_all(&out_dir).unwrap();
        std::fs::write(out_dir.join("eh.o"), &out.object).unwrap();
        std::fs::write(out_dir.join("main.cpp"), MAIN_CPP).unwrap();
        let run = |cmd: &mut std::process::Command| {
            let out = cmd.output().expect("spawn");
            assert!(out.status.success(), "{cmd:?} failed:\n{}", String::from_utf8_lossy(&out.stderr));
            out
        };
        run(std::process::Command::new("g++")
            .arg("-O2")
            .arg("main.cpp")
            .arg("eh.o")
            .arg("-o")
            .arg("eh")
            .current_dir(&out_dir));
        let out = run(std::process::Command::new("./eh").current_dir(&out_dir));
        let stdout = String::from_utf8_lossy(&out.stdout);
        println!("{stdout}");
        assert!(stdout.contains("catch_int selector: 1"), "{stdout}");
        assert!(stdout.contains("plain selector: 1"), "{stdout}");
        assert!(stdout.contains("cleanup selector: 1 cleanups: 1"), "{stdout}");
        assert!(stdout.contains("framed selector: 24698"), "{stdout}");
        assert!(stdout.contains("cpp caught native throw: 46"), "{stdout}");
        assert!(stdout.contains("outer caught plain call: 47"), "{stdout}");
        assert!(stdout.contains("two-type selector: 2"), "{stdout}");
        assert!(stdout.contains("catch-all selector: 2"), "{stdout}");
        assert!(stdout.contains("mismatched native catch escaped: 2.5"), "{stdout}");
        assert!(stdout.contains("typed cleanup mismatch: 2.5 cleanups: 2"), "{stdout}");
        assert!(stdout.contains("dispatch selectors: 1 2"), "{stdout}");
        assert!(stdout.contains("throw from handler: 2.5 cleanups: 2"), "{stdout}");
        assert!(stdout.contains("invoke result in handler: 42"), "{stdout}");
        assert!(stdout.contains("cpp caught native double: 3.5"), "{stdout}");
    }

    const MIR: &str = r#"
.extern @__cxa_allocate_exception sig=(i64) -> ptr(void)
.extern @__cxa_throw sig=(ptr(void), ptr(void), ptr(void)) -> void
.extern @__gxx_personality_v0 sig=() -> i32
.extern @note_cleanup sig=() -> void
.extern @pad_clobber sig=(i64) -> i64
.extern @bump sig=(i32) -> i32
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

.func @catch_int sig=(i32) -> i32 personality=@__gxx_personality_v0
.params %0:i32
b0:
  invoke @throw_int sig=(i32) -> void, i32 %0 to b1 unwind b2
b1():
  ret -1
b2(%3:ptr(void), %4:i64) .lpad [catch @_ZTIi]:
  %5:i32 = eh.typeid @_ZTIi
  ret %5

.func @middle sig=(i32) -> void
.params %0:i32
b0:
  call @throw_int i32 %0
  ret

.func @catch_through_plain sig=(i32) -> i32 personality=@__gxx_personality_v0
.params %0:i32
b0:
  invoke @middle sig=(i32) -> void, i32 %0 to b1 unwind b2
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

.func @catch_with_frame sig=(i32) -> i64 personality=@__gxx_personality_v0
.params %0:i32
b0:
  invoke @throw_int sig=(i32) -> void, i32 %0 to b1 unwind b2
b1():
  ret -1
b2(%3:ptr(void), %4:i64) .lpad [catch @_ZTIi]:
  %5:ptr(i64) = alloca i64
  %6:i64 = eh.typeid @_ZTIi
  store %5, %6
  %7:i64 = call.ext @pad_clobber i64 12345
  %8:i64 = load %5
  %9:i64 = add %7, %8
  ret %9

.func @plain_call_then_invoke sig=(i32) -> i32 personality=@__gxx_personality_v0
.params %0:i32
b0:
  call @throw_int i32 %0
  invoke @throw_int sig=(i32) -> void, i32 0 to b1 unwind b2
b1():
  ret -1
b2(%3:ptr(void), %4:i64) .lpad [catch @_ZTIi]:
  %5:i32 = eh.typeid @_ZTIi
  ret %5

.func @throw_double sig=(f64) -> void
.params %0:f64
b0:
  %1:ptr(void) = call.ext @__cxa_allocate_exception i64 8
  store %1, %0
  %2:ptr(void) = globaladdr @_ZTId
  call.ext @__cxa_throw ptr(void) %1, ptr(void) %2, ptr(void) null
  unreachable

.func @catch_two sig=(i32) -> i32 personality=@__gxx_personality_v0
.params %0:i32
b0:
  invoke @throw_double sig=(f64) -> void, f64 f64:0x400C000000000000 to b1 unwind b2
b1():
  ret -1
b2(%3:ptr(void), %4:i64) .lpad [catch @_ZTIi, catch @_ZTId]:
  %5:i32 = eh.typeid @_ZTId
  ret %5

.func @catch_all sig=(i32) -> i32 personality=@__gxx_personality_v0
.params %0:i32
b0:
  invoke @throw_double sig=(f64) -> void, f64 f64:0x400C000000000000 to b1 unwind b2
b1():
  ret -1
b2(%3:ptr(void), %4:i64) .lpad [catch @_ZTIi, catchall]:
  %5:i32 = trunc %4
  ret %5

.func @catch_mismatch sig=(i32) -> i32 personality=@__gxx_personality_v0
.params %0:i32
b0:
  invoke @throw_double sig=(f64) -> void, f64 f64:0x4004000000000000 to b1 unwind b2
b1():
  ret -1
b2(%3:ptr(void), %4:i64) .lpad [catch @_ZTIi]:
  %5:i32 = eh.typeid @_ZTIi
  ret %5

.func @typed_cleanup_mismatch sig=(i32) -> i32 personality=@__gxx_personality_v0
.params %0:i32
b0:
  invoke @throw_double sig=(f64) -> void, f64 f64:0x4004000000000000 to b1 unwind b2
b1():
  ret -1
b2(%3:ptr(void), %4:i64) .lpad [catch @_ZTIi, cleanup]:
  call.ext @note_cleanup
  resume %3, %4

.func @dispatch sig=(i32) -> i32 personality=@__gxx_personality_v0
.params %0:i32
b0:
  switch %0 [0: b1, 1: b2] default b3
b1:
  invoke @throw_int sig=(i32) -> void, i32 111 to b4 unwind b5
b2:
  invoke @throw_double sig=(f64) -> void, f64 f64:0x4004000000000000 to b4 unwind b5
b3:
  ret -1
b4:
  ret 7
b5(%6:ptr(void), %7:i64) .lpad [catch @_ZTIi, catch @_ZTId, cleanup]:
  switch %7 [1: b6, 2: b7] default b8
b6:
  ret 1
b7:
  ret 2
b8:
  call.ext @note_cleanup
  resume %6, %7

.func @throw_from_handler sig=(i32) -> i32 personality=@__gxx_personality_v0
.params %0:i32
b0:
  invoke @throw_int sig=(i32) -> void, i32 %0 to b1 unwind b2
b1():
  ret -1
b2(%3:ptr(void), %4:i64) .lpad [catch @_ZTIi, catch @_ZTId, cleanup]:
  switch %4 [1: b3, 2: b4] default b5
b3:
  call.ext @note_cleanup
  invoke @throw_double sig=(f64) -> void, f64 f64:0x4004000000000000 to b6 unwind b7
b4:
  ret 2
b5:
  resume %3, %4
b6:
  ret -2
b7(%8:ptr(void), %9:i64) .lpad [cleanup]:
  call.ext @note_cleanup
  resume %8, %9

.func @catch_invoke_result sig=(i32) -> i32 personality=@__gxx_personality_v0
.params %0:i32
b0:
  invoke @throw_int sig=(i32) -> void, i32 %0 to b1 unwind b2
b1():
  ret -1
b2(%2:ptr(void), %3:i64) .lpad [catch @_ZTIi]:
  invoke.ext @bump sig=(i32) -> i32, i32 41 to b4 unwind b5
b4(%6:i32):
  ret %6
b5(%7:ptr(void), %8:i64) .lpad [cleanup]:
  resume %7, %8
"#;

    #[test]
    fn eh_object_pipeline_unwinds_end_to_end() {
        run_object("e2e", MIR, false, glcc_mir::OptLevel::None);
        // `-g` adds DWARF to the same object; the unwind tables must be
        // unaffected.
        run_object("e2e-g", MIR, true, glcc_mir::OptLevel::None);
        // The optimized pipeline inlines calls and promotes slots around
        // the invokes without disturbing the landing pads.
        run_object("e2e-o2", MIR, false, glcc_mir::OptLevel::Speed);
    }
}
