//! Unit tests for argument parsing, object emission, debug info, linking,
//! and the integrated assembler.

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};

use glcc_frontend::lang::{LangOpts, Std};
use glcc_frontend::target::Target;
use object::read::{Object, ObjectSymbol};

use super::args::*;
use super::asm::*;
use super::backend::*;
use super::compile::*;
use super::edg::*;
use super::env::*;
use super::link::*;
use super::preprocess::*;
use super::*;

fn args(words: &[&str]) -> Vec<OsString> {
    words.iter().map(OsString::from).collect()
}

fn parse(words: &[&str]) -> Job {
    parse_args(&args(words)).expect("parse failed")
}

fn parse_cpp(words: &[&str]) -> Job {
    // The native target of a Windows host is the MSVC ABI, which C++
    // compilation declines; start from the mingw-w64 triple so an
    // explicit `--target` in `words` still wins (last one wins).
    if cfg!(windows) {
        let mut all = vec!["--target=x86_64-pc-windows-gnu"];
        all.extend(words);
        parse_args_flavor(&args(&all), Flavor::Cpp).expect("parse failed")
    } else {
        parse_args_flavor(&args(words), Flavor::Cpp).expect("parse failed")
    }
}

fn order_kind(job: &Job) -> Vec<String> {
    job.order
        .iter()
        .map(|item| match item {
            OrderItem::Input(i) => format!("in:{}", job.inputs[*i].path.to_string_lossy()),
            OrderItem::LinkArg(a) => format!("flag:{}", a.to_string_lossy()),
        })
        .collect()
}

#[test]
fn compile_single_with_output() {
    let job = parse(&["-c", "foo.c", "-o", "foo.o"]);
    assert_eq!(job.action, Action::Compile);
    assert_eq!(job.inputs.len(), 1);
    assert_eq!(job.inputs[0].lang, Lang::C);
    assert_eq!(job.output.as_deref(), Some(OsStr::new("foo.o")));
    assert_eq!(order_kind(&job), ["in:foo.c"]);
}

#[test]
fn std_and_extension_flags_reach_the_frontends() {
    let job = parse(&["-c", "-std=gnu11", "a.c"]);
    assert_eq!(job.lang_std, Some(Std::Gnu11));
    assert!(job.cpp.iter().any(|a| a.as_encoded_bytes() == b"-std=gnu11"));
    assert_eq!(language(&job).std, Std::Gnu11);

    let job = parse(&["-c", "-ansi", "a.c"]);
    assert_eq!(job.lang_std, Some(Std::C89));

    let job = parse(&["-c", "-std=c2x", "a.c"]);
    assert_eq!(job.lang_std, Some(Std::C23));
    assert!(language(&job).gnu, "flag doesn't imply the GNU gate");
}

#[test]
fn cpp_std_selects_the_edg_dialect() {
    let job = parse_cpp(&["-c", "-std=c++20", "a.cpp"]);
    assert_eq!(job.cxx_std.as_deref(), Some(OsStr::new("--c++20")));
    assert!(job.cpp.iter().all(|a| !a.to_string_lossy().starts_with("-std=")));

    let job = parse_cpp(&["-c", "-std=gnu++1z", "a.cpp"]);
    assert_eq!(job.cxx_std.as_deref(), Some(OsStr::new("--c++17")));

    let job = parse_cpp(&["-c", "-ansi", "a.cpp"]);
    assert_eq!(job.cxx_std.as_deref(), Some(OsStr::new("--c++03")));

    let err = parse_args_flavor(&args(&["-c", "-std=c++20", "a.c"]), Flavor::C).unwrap_err();
    assert!(err.contains("c++20"), "'{err}'");
}

#[test]
fn cpp_feature_flags_select_the_edg_dialect() {
    fn words(job: &Job) -> Vec<String> {
        cxx_feature_args(job).iter().map(|a| a.to_string_lossy().into_owned()).collect()
    }

    let job = parse_cpp(&["-c", "-std=c++14", "-fconcepts", "a.cpp"]);
    assert_eq!(job.concepts, Some(true));
    assert_eq!(words(&job), ["--concepts"]);

    let job = parse_cpp(&["-c", "-std=c++14", "-fconcepts-ts", "a.cpp"]);
    assert_eq!(words(&job), ["--concepts"]);

    let job = parse_cpp(&["-c", "-fno-concepts", "a.cpp"]);
    assert_eq!(words(&job), ["--no_concepts"]);

    let job = parse_cpp(&["-c", "-fconcepts", "-fconcepts-diagnostics-depth=2", "a.cpp"]);
    assert_eq!(words(&job), ["--concepts"]);

    let job = parse_cpp(&["-c", "-std=c++14", "-fcoroutines", "a.cpp"]);
    assert_eq!(job.coroutines, Some(true));
    assert_eq!(words(&job), ["--set_flag=coroutines", "-D__cpp_impl_coroutine=201902L"]);

    let job = parse_cpp(&["-c", "-std=c++20", "-fcoroutines", "a.cpp"]);
    assert_eq!(words(&job), ["--set_flag=coroutines"]);

    let job = parse_cpp(&["-c", "-fno-coroutines", "a.cpp"]);
    assert_eq!(words(&job), ["--clear_flag=coroutines"]);

    let job = parse_cpp(&["-c", "-std=c++14", "-faligned-new", "a.cpp"]);
    assert_eq!(job.aligned_new, Some(true));
    assert_eq!(words(&job), ["--aligned_new"]);

    let job = parse_cpp(&["-c", "-fno-aligned-new", "a.cpp"]);
    assert_eq!(words(&job), ["--no_aligned_new"]);

    let job = parse_cpp(&["-c", "-funsigned-bitfields", "a.cpp"]);
    assert_eq!(job.unsigned_bitfields, Some(true));
    assert_eq!(words(&job), ["--unsigned_bit_fields"]);

    let job = parse_cpp(&["-c", "-fsigned-bitfields", "a.cpp"]);
    assert_eq!(job.unsigned_bitfields, Some(false));
    assert_eq!(words(&job), ["--signed_bit_fields"]);

    let job = parse_cpp(&["-c", "-fchar8_t", "a.cpp"]);
    assert_eq!(job.char8_t, Some(true));
    assert_eq!(words(&job), ["--char8_t"]);

    let job = parse_cpp(&["-c", "-fno-char8_t", "a.cpp"]);
    assert_eq!(job.char8_t, Some(false));
    assert_eq!(words(&job), ["--no_char8_t"]);

    // EDG has no sized-deallocation switch; the driver only adjusts the
    // feature-test macro, so the flag must not reach cpfe.
    let job = parse_cpp(&["-c", "-fsized-deallocation", "a.cpp"]);
    assert_eq!(job.sized_deallocation, Some(true));
    assert!(words(&job).is_empty());

    let job = parse_cpp(&["-c", "-fno-sized-deallocation", "a.cpp"]);
    assert_eq!(job.sized_deallocation, Some(false));
    assert!(words(&job).is_empty());

    let job = parse_cpp(&["-c", "-fconcepts", "-fcoroutines", "a.cpp"]);
    assert_eq!(words(&job), ["--concepts", "--set_flag=coroutines", "-D__cpp_impl_coroutine=201902L"]);

    // Contracts are accepted but this EDG release cannot implement them,
    // so they must not reach cpfe.
    let job = parse_cpp(&["-c", "-std=c++2a", "-fcontracts", "-fcontract-continuation-mode=on", "a.cpp"]);
    assert_eq!(job.contracts, Some(true));
    assert!(job.warnings.iter().any(|w| w.contains("contracts")), "{:?}", job.warnings);
    assert!(words(&job).is_empty());

    let job = parse_cpp(&["-c", "-fcontracts", "-fno-contracts", "a.cpp"]);
    assert_eq!(job.contracts, Some(false));
    assert!(job.warnings.is_empty());

    // The C driver accepts (and ignores) the same flags.
    let job = parse(&["-c", "-fconcepts", "-fcontracts", "a.c"]);
    assert_eq!(job.concepts, None);
    assert_eq!(job.contracts, None);
}

#[test]
fn pedantic_errors_reach_lang_opts() {
    let job = parse(&["-c", "-pedantic-errors", "a.c"]);
    assert!(job.pedantic_errors);
    assert!(language(&job).strict);

    let job = parse(&["-c", "-pedantic", "a.c"]);
    assert!(!job.pedantic_errors);
    assert!(!language(&job).strict);
}

#[test]
fn extension_flags_toggle_lang_opts() {
    let job = parse(&["-c", "-fno-gnu-extensions", "-fms-extensions", "-fno-clang-extensions", "a.c"]);
    let lang = language(&job);
    assert!(!lang.gnu);
    assert!(lang.ms);
    assert!(!lang.clang);
    assert_eq!(lang.std, Std::Gnu17, "default level unchanged");

    let job = parse(&["-c", "-fgnu-extensions", "-fno-ms-extensions", "-fclang-extensions", "a.c"]);
    let lang = language(&job);
    assert!(lang.gnu);
    assert!(!lang.ms);
    assert!(lang.clang);
}

#[test]
fn invalid_std_value_is_an_error() {
    let err = parse_args(&args(&["-c", "-std=c1y", "a.c"])).unwrap_err();
    assert!(err.contains("c1y"), "'{err}'");
}

#[test]
fn link_order_is_argv_order() {
    let job = parse(&["a.c", "-lfoo", "b.o", "-Llib", "c.c", "-Wl,-z,relro"]);
    assert_eq!(job.action, Action::Link);
    assert_eq!(order_kind(&job), ["in:a.c", "flag:-lfoo", "flag:b.o", "flag:-Llib", "in:c.c", "flag:-Wl,-z,relro"]);
}

#[test]
fn attached_and_separate_forms() {
    let job = parse(&["-Iinc", "-I", "other", "-DFOO=1", "-D", "BAR", "-oout", "a.c", "-lm", "-L", "lib"]);
    assert_eq!(job.cpp, ["-Iinc", "-Iother", "-DFOO=1", "-DBAR"]);
    assert_eq!(job.output.as_deref(), Some(OsStr::new("out")));
    assert_eq!(order_kind(&job), ["in:a.c", "flag:-lm", "flag:-Llib"]);
}

#[test]
fn action_last_wins() {
    assert_eq!(parse(&["-c", "-E", "a.c"]).action, Action::Preprocess);
    assert_eq!(parse(&["-E", "-c", "a.c"]).action, Action::Compile);
    assert_eq!(parse(&["-c", "-M", "a.c"]).action, Action::Deps);
    assert_eq!(parse(&["-E", "--emit-mir", "a.c"]).action, Action::EmitMir);
    assert_eq!(parse(&["-E", "--emit-full-mir", "a.c"]).action, Action::EmitFullMir);
    assert_eq!(parse(&["--emit-full-mir", "--emit-mir", "a.c"]).action, Action::EmitMir);
    assert_eq!(parse(&["--emit-mir", "--emit-full-mir", "a.c"]).action, Action::EmitFullMir);
    assert_eq!(parse(&["--emit-mir", "-fsyntax-only", "a.c"]).action, Action::SyntaxOnly);
}

#[test]
fn full_mir_annotates_instructions_with_source_locations() {
    let src = "# 1 \"t.c\"\nint add(int a, int b) { return a + b; }\nint main() { return add(2, 3); }\n";
    let plain = dump_mir_source(
        src,
        Flavor::C,
        Target::LP64,
        OptLevel::None,
        false,
        LangOpts::default(),
        ErrorFormat::Human,
        Backend::Native,
        false,
    )
    .expect("plain dump");
    let full = dump_mir_source(
        src,
        Flavor::C,
        Target::LP64,
        OptLevel::None,
        false,
        LangOpts::default(),
        ErrorFormat::Human,
        Backend::Native,
        true,
    )
    .expect("full dump");
    assert!(!plain.contains("t.c:"), "{plain}");
    assert!(full.contains("; t.c:"), "{full}");
    // The full dump is the compact text plus location suffixes:
    // every compact line survives verbatim.
    for line in plain.lines() {
        assert!(full.contains(line), "compact line missing from full dump:\n{line}");
    }
}

#[test]
fn x_language_override() {
    let job = parse(&["-x", "c", "foo.o", "-x", "none", "bar.o", "-x", "assembler", "baz.c"]);
    assert_eq!(job.inputs.len(), 2);
    assert_eq!(job.inputs[0].lang, Lang::C);
    assert_eq!(job.inputs[1].lang, Lang::Assembler);
    assert_eq!(order_kind(&job), ["in:foo.o", "flag:bar.o", "in:baz.c"]);
    assert!(parse_args(&args(&["-x", "bogus", "a.c"])).is_err());
    assert!(parse_args(&args(&["-x", "c-header", "a.h"])).is_err());
}

#[test]
fn unknown_options_warn_and_continue() {
    // Machine and warning flags are silently accepted (fixed
    // native target, no diagnostics to configure).
    let job = parse(&["-march=native", "-O2", "-Wall", "-fPIC", "-m64", "a.c"]);
    assert_eq!(job.inputs.len(), 1);
    assert!(job.warnings.is_empty());
    assert_eq!(job.cpp, ["-fPIC"]);
    let job = parse(&["-Zunknown-flag", "a.c"]);
    assert_eq!(job.inputs.len(), 1);
    assert_eq!(job.warnings, ["unrecognized option '-Zunknown-flag'; ignoring"]);
}

#[test]
fn debug_flags() {
    // Debug is on by default; `-g0` disables, any other `-g*`
    // (re)enables. Last wins, like gcc.
    assert!(parse(&["a.c"]).debug);
    assert!(parse(&["-g", "a.c"]).debug);
    assert!(parse(&["-g3", "a.c"]).debug);
    assert!(parse(&["-ggdb", "a.c"]).debug);
    assert!(!parse(&["-g0", "a.c"]).debug);
    assert!(!parse(&["-g", "-g0", "a.c"]).debug);
    assert!(parse(&["-g0", "-g", "a.c"]).debug);
    let job = parse(&["-O2", "-g0", "a.c"]);
    assert!(!job.debug);
}

/// Byte scan for a section name in an emitted object (ELF section
/// header string tables spell names in full).
#[cfg(any(feature = "cranelift", feature = "native"))]
fn has_section(bytes: &[u8], name: &[u8]) -> bool {
    bytes.windows(name.len()).any(|w| w == name)
}

#[cfg(feature = "cranelift")]
#[test]
fn debug_flag_controls_debug_sections() {
    let src = "int add(int a, int b) { return a + b; }\nint main() { return add(2, 3); }\n";
    let compile = |debug| {
        compile_source(
            src,
            Flavor::C,
            Target::LP64,
            debug,
            true,
            OptLevel::None,
            false,
            LangOpts::default(),
            ErrorFormat::Human,
            Backend::Cranelift,
        )
        .expect("compiles")
        .0
    };
    let with = compile(true);
    assert!(has_section(&with, b".debug_info"), "missing .debug_info with -g");
    assert!(has_section(&with, b".debug_line"), "missing .debug_line with -g");
    // `cranelift-object` emits unwind only for ELF (`.eh_frame`);
    // the driver's COFF `.pdata`/`.xdata` path lives in winunwind.
    #[cfg(not(windows))]
    assert!(has_section(&with, b".eh_frame"), "missing .eh_frame with -g");
    let without = compile(false);
    assert!(!has_section(&without, b".debug_info"), "unexpected .debug_info with -g0");
    assert!(!has_section(&without, b".debug_line"), "unexpected .debug_line with -g0");
    #[cfg(not(windows))]
    assert!(has_section(&without, b".eh_frame"), "missing .eh_frame with -g0");
    // Optimized builds still carry debug info through the MIR
    // passes (locations ride on instructions).
    let optimized = compile_source(
        src,
        Flavor::C,
        Target::LP64,
        true,
        true,
        OptLevel::Speed,
        false,
        LangOpts::default(),
        ErrorFormat::Human,
        Backend::Cranelift,
    )
    .expect("compiles")
    .0;
    assert!(has_section(&optimized, b".debug_info"), "missing .debug_info at -O2 -g");
    assert!(has_section(&optimized, b".debug_line"), "missing .debug_line at -O2 -g");
}

#[cfg(feature = "cranelift")]
#[test]
fn debug_sections_survive_empty_functions() {
    // A function with no statements still gets a subprogram and an
    // (empty) line sequence rather than failing emission.
    let src = "void e() {}\nint main() { e(); return 0; }\n";
    let bytes = compile_source(
        src,
        Flavor::C,
        Target::LP64,
        true,
        true,
        OptLevel::None,
        false,
        LangOpts::default(),
        ErrorFormat::Human,
        Backend::Cranelift,
    )
    .expect("compiles")
    .0;
    assert!(has_section(&bytes, b".debug_info"));
    assert!(has_section(&bytes, b".debug_line"));
}

#[cfg(feature = "native")]
#[test]
fn native_debug_flag_controls_debug_sections() {
    let src = "int add(int a, int b) { return a + b; }\nint main() { return add(2, 3); }\n";
    let compile = |debug, opt| {
        compile_source(
            src,
            Flavor::C,
            Target::LP64,
            debug,
            true,
            opt,
            false,
            LangOpts::default(),
            ErrorFormat::Human,
            Backend::Native,
        )
        .expect("compiles")
        .0
    };
    let with = compile(true, OptLevel::None);
    assert!(has_section(&with, b".debug_info"), "missing .debug_info with -g");
    assert!(has_section(&with, b".debug_line"), "missing .debug_line with -g");
    let without = compile(false, OptLevel::None);
    assert!(!has_section(&without, b".debug_info"), "unexpected .debug_info with -g0");
    assert!(!has_section(&without, b".debug_line"), "unexpected .debug_line with -g0");
    let optimized = compile(true, OptLevel::Speed);
    assert!(has_section(&optimized, b".debug_info"), "missing .debug_info at -O2 -g");
    assert!(has_section(&optimized, b".debug_line"), "missing .debug_line at -O2 -g");
}

/// `asm goto` labels in `.pushsection` side sections must be relocated
/// (not patched with a probe-layout offset). The kernel's ALTERNATIVE
/// blocks rely on this to reach `.altinstr_aux`; repeated sites in one
/// function must each reach their own copy.
#[cfg(feature = "native")]
#[test]
fn native_asm_goto_side_section_relocation_targets_the_jump_field() {
    let src = r#"
        extern unsigned char cap;
        int test(void)
        {
            int a;
            asm volatile goto("jmp 6f\n\t"
                     ".pushsection .altinstr_aux,\"ax\"\n"
                     "6:\n\t"
                     "testb $1, %a[cap]\n\t"
                     "jnz %l[yes]\n\t"
                     "jmp %l[no]\n\t"
                     ".popsection\n"
                     : : [cap] "i" (&cap) : : yes, no);
        yes:
            a = 1;
            goto first_done;
        no:
            a = 0;
        first_done:
            asm volatile goto("jmp 6f\n\t"
                     ".pushsection .altinstr_aux,\"ax\"\n"
                     "6:\n\t"
                     "testb $2, %a[cap]\n\t"
                     "jnz %l[yes2]\n\t"
                     "jmp %l[no2]\n\t"
                     ".popsection\n"
                     : : [cap] "i" (&cap) : : yes2, no2);
        yes2:
            a += 2;
            goto done;
        no2:
            a += 4;
        done:
            return a;
        }
    "#;
    let bytes = compile_source(
        src,
        Flavor::C,
        Target::LP64,
        false,
        false,
        OptLevel::None,
        false,
        LangOpts::default(),
        ErrorFormat::Human,
        Backend::Native,
    )
    .expect("compiles")
    .0;
    use object::{Object as _, ObjectSection as _, ObjectSymbol as _};
    let obj = object::File::parse(&bytes[..]).expect("object parses");
    let text = obj.section_by_name(".text").expect(".text");
    let data = text.data().expect(".text data");
    let alt = obj.section_by_name(".altinstr_aux").expect(".altinstr_aux").index();
    let mut addends = Vec::new();
    for (off, reloc) in text.relocations() {
        let object::RelocationTarget::Symbol(idx) = reloc.target() else { continue };
        let Some(sym) = obj.symbol_by_index(idx).ok() else { continue };
        if !matches!(sym.section(), object::SymbolSection::Section(i) if i == alt) {
            continue;
        }
        let off = off as usize;
        assert_eq!(data[off - 1], 0xE9, "relocation should point at a `jmp rel32` displacement");
        assert_eq!(&data[off..off + 4], &[0, 0, 0, 0], "displacement is left for the linker");
        addends.push(reloc.addend());
    }
    addends.sort_unstable();
    addends.dedup();
    assert_eq!(addends.len(), 2, "each side-section copy needs its own target: {addends:?}");
}

/// A naked function is exactly its asm: no prologue, no epilogue, and no
/// compiler-generated return. The runtime's setjmp/longjmp rely on the
/// first instruction running with the caller's `%rsp`.
#[cfg(feature = "native")]
#[test]
fn naked_function_emits_its_asm_verbatim() {
    let src = r#"
        __attribute__((naked)) int inc(int x) {
            __asm__("leal 1(%rdi), %eax\n\tret");
        }
    "#;
    let bytes = compile_source(
        src,
        Flavor::C,
        Target::LP64,
        false,
        false,
        OptLevel::None,
        false,
        LangOpts::default(),
        ErrorFormat::Human,
        Backend::Native,
    )
    .expect("compiles")
    .0;
    use object::{Object as _, ObjectSection as _};
    let obj = object::File::parse(&bytes[..]).expect("object parses");
    let text = obj.section_by_name(".text").expect(".text").data().expect(".text data");
    assert_eq!(text, [0x8d, 0x47, 0x01, 0xc3], "naked body was rewritten: {text:02x?}");
}

/// File-scope asm merges into the native object in process: the
/// driver returns no assembler text for the sidecar path, the
/// asm-defined symbol is defined in the object, and no `ld -r` merge
/// leaves a second FILE symbol behind (objtool reads >1 FILE symbol
/// as a linked object).
#[cfg(feature = "native")]
#[test]
fn file_scope_asm_merges_into_native_object() {
    let src = r#"
        asm(".globl get_answer\nget_answer:\n mov $42, %eax\n ret");
        extern int get_answer(void);
        int call_it(void) { return get_answer(); }
    "#;
    let (bytes, asm_text) = compile_source(
        src,
        Flavor::C,
        Target::LP64,
        false,
        false,
        OptLevel::None,
        false,
        LangOpts::default(),
        ErrorFormat::Human,
        Backend::Native,
    )
    .expect("compiles");
    assert!(asm_text.is_empty(), "native backend consumed the asm text: {asm_text:?}");
    use object::{Object as _, ObjectSection as _, ObjectSymbol as _};
    let obj = object::File::parse(&bytes[..]).expect("object parses");
    let files = obj.symbols().filter(|s| s.kind() == object::SymbolKind::File).count();
    assert!(files <= 1, "merged sidecar left {files} FILE symbols");
    let sym = obj.symbols().find(|s| s.name().unwrap_or_default() == "get_answer").expect("get_answer symbol");
    assert!(sym.section_index().is_some(), "get_answer is defined");
    let text = obj.section_by_name(".text").expect(".text").data().expect(".text data");
    let at = sym.address() as usize;
    assert_eq!(&text[at..at + 6], &[0xb8, 42, 0, 0, 0, 0xc3], "get_answer body: {:02x?}", &text[at..at + 6]);
}

/// An assembler-local definition satisfies the C code's global
/// undefined reference to the same name (the kernel's `int3_magic`
/// shape): merging must upgrade the placeholder row, not leave the
/// reference undefined next to a duplicate local.
#[cfg(feature = "native")]
#[test]
fn file_scope_asm_local_definition_satisfies_extern_reference() {
    let src = r#"
        asm("localfn:\n mov $9, %eax\n ret");
        extern int localfn(void);
        int call_it(void) { return localfn(); }
    "#;
    let (bytes, asm_text) = compile_source(
        src,
        Flavor::C,
        Target::LP64,
        false,
        false,
        OptLevel::None,
        false,
        LangOpts::default(),
        ErrorFormat::Human,
        Backend::Native,
    )
    .expect("compiles");
    assert!(asm_text.is_empty(), "native backend consumed the asm text: {asm_text:?}");
    use object::{Object as _, ObjectSymbol as _};
    let obj = object::File::parse(&bytes[..]).expect("object parses");
    let sym = obj.symbols().find(|s| s.name().unwrap_or_default() == "localfn").expect("localfn symbol");
    assert!(sym.section_index().is_some(), "localfn is defined, not an undefined reference");
}

/// Native alloca is a stack adjustment, not a heap allocation: the
/// object carries no `malloc`/`free` undefineds (the kernel's
/// `do_syscall_64` alloca was the motivating undefined reference).
/// The helper also exercises inlining of `DynamicAlloca` at -O2.
#[cfg(feature = "native")]
#[test]
fn native_alloca_needs_no_allocator() {
    let src = r#"
        static int touch(int n) {
            char *p = __builtin_alloca(n);
            p[0] = 3;
            return p[0] + (int)(sizeof(char*) == 8 ? 0 : 1);
        }
        int call_it(void) { return touch(24); }
    "#;
    let bytes = compile_source(
        src,
        Flavor::C,
        Target::LP64,
        false,
        false,
        OptLevel::Speed,
        false,
        LangOpts::default(),
        ErrorFormat::Human,
        Backend::Native,
    )
    .expect("compiles")
    .0;
    use object::{Object as _, ObjectSymbol as _};
    let obj = object::File::parse(&bytes[..]).expect("object parses");
    let bad: Vec<_> = obj
        .symbols()
        .filter(|s| s.is_undefined() && matches!(s.name().unwrap_or_default(), "malloc" | "free"))
        .collect();
    assert!(
        bad.is_empty(),
        "stack alloca left allocator undefineds: {:?}",
        bad.iter().map(|s| s.name().unwrap_or_default()).collect::<Vec<_>>()
    );
}

/// File-scope asm can append a new section holding a relocation
/// against a TU-local static: the kernel's initcall entries have
/// exactly this shape (`.section .initcall...; .long stub - .`).
#[cfg(feature = "native")]
#[test]
fn file_scope_asm_side_section_relocates_to_static() {
    let src = r#"
        static int stub(void) { return 7; }
        asm(".section \".initcalltest\",\"a\"\n.globl myentry\nmyentry:\n.quad stub\n.previous");
        int call_it(void) { return stub(); }
    "#;
    let bytes = compile_source(
        src,
        Flavor::C,
        Target::LP64,
        false,
        false,
        OptLevel::None,
        false,
        LangOpts::default(),
        ErrorFormat::Human,
        Backend::Native,
    )
    .expect("compiles")
    .0;
    use object::{Object as _, ObjectSection as _, ObjectSymbol as _};
    let obj = object::File::parse(&bytes[..]).expect("object parses");
    let sect = obj.section_by_name(".initcalltest").expect(".initcalltest section");
    assert_eq!(sect.size(), 8);
    let relocs: Vec<_> = sect.relocations().collect();
    assert_eq!(relocs.len(), 1);
    let object::RelocationTarget::Symbol(idx) = relocs[0].1.target() else {
        panic!("relocation is not against a symbol")
    };
    let target = obj.symbol_by_index(idx).expect("relocation target");
    assert_eq!(target.name().unwrap_or_default(), "stub", "relocation names the TU-local static");
}

#[cfg(feature = "native")]
#[test]
fn kernel_code_model_uses_absolute_address_constants() {
    // Early boot runs before the kernel virtual mapping exists, so an
    // address that becomes an integer must be the link-time absolute,
    // not a relocated RIP-relative value. Direct memory accesses stay
    // RIP-relative.
    let src = r#"
        extern char _text[];
        int g;
        unsigned long text_addr(void) { return (unsigned long)_text; }
        int read_g(void) { return g; }
    "#;
    let bytes = compile_source_with_model(
        src,
        Flavor::C,
        Target::LP64,
        false,
        false,
        true,
        false,
        false,
        false,
        OptLevel::None,
        false,
        LangOpts::default(),
        ErrorFormat::Human,
        Backend::Native,
        false,
        false,
        false,
        0,
    )
    .expect("compiles")
    .0;
    use object::{Object as _, ObjectSection as _, ObjectSymbol as _};
    let obj = object::File::parse(&bytes[..]).expect("object parses");
    let mut text_reloc = None;
    let mut g_reloc = None;
    for section in obj.sections() {
        for (_, reloc) in section.relocations() {
            let object::RelocationTarget::Symbol(idx) = reloc.target() else { continue };
            let name = obj.symbol_by_index(idx).ok().and_then(|s| s.name().ok()).map(|n| n.to_string());
            match name.as_deref() {
                Some("_text") => text_reloc = Some(reloc),
                Some("g") => g_reloc = Some(reloc),
                _ => {}
            }
        }
    }
    let text_reloc = text_reloc.expect("_text address relocation");
    assert_eq!(text_reloc.kind(), object::RelocationKind::Absolute, "_text must be a 32-bit absolute");
    assert_eq!(text_reloc.size(), 32);
    let g_reloc = g_reloc.expect("g load relocation");
    assert_eq!(g_reloc.kind(), object::RelocationKind::Relative, "ordinary data access stays RIP-relative");
}

#[cfg(feature = "native")]
#[test]
fn no_sse_suppresses_vectorized_stores() {
    // `-mno-sse` (early-boot kernel code): SLP would turn the run of
    // zero fields in this initializer into xmm broadcast stores,
    // which fault before CR4.OSFXSR is set. With `no_sse` the
    // vectorizers are off and the same TU stays in scalar stores.
    let src = r#"
        struct S { unsigned unused:16; unsigned nproc:8; unsigned apicid:8; unsigned x[8]; int cu_id; int a; int b; };
        struct S g;
        void f(void) {
            const struct S d = { .cu_id = 0xff, .a = 0xffff, .b = 0xffff };
            g = d;
        }
    "#;
    let compile = |no_sse: bool| {
        compile_source_with_model(
            src,
            Flavor::C,
            Target::LP64,
            false,
            false,
            false,
            true,
        false,
            no_sse,
            OptLevel::Speed,
            false,
            LangOpts::default(),
            ErrorFormat::Human,
            Backend::Native,
            false,
            false,
            false,
            0,
        )
        .expect("compiles")
        .0
    };
    let has_sse_store = |bytes: &[u8]| {
        use object::{Object as _, ObjectSection as _};
        let obj = object::File::parse(bytes).expect("object parses");
        let text = obj.section_by_name(".text").expect(".text section");
        let code = text.data().expect("text bytes");
        // movups store (0f 11) / pshufd (66 0f 70) / movd xmm (66 0f 6e).
        code.windows(2).any(|w| w == [0x0f, 0x11]) || code.windows(3).any(|w| w == [0x66, 0x0f, 0x70] || w == [0x66, 0x0f, 0x6e])
    };
    assert!(has_sse_store(&compile(false)), "default build vectorizes the zero run");
    assert!(!has_sse_store(&compile(true)), "-mno-sse build must not emit SSE stores");
}

#[cfg(feature = "native")]
#[test]
fn return_of_second_param_moves_to_return_register() {
    // Regression: returning a non-first parameter is a bare
    // `ret %0` in MIR after Mem2Reg. The entry pin lands it in a
    // vreg, RA pins that vreg to rax for the RET, and the copy
    // forwarding pass then folded the resulting `mov %rax,%rsi`
    // into the RET operand and deleted the move, returning
    // whatever the caller left in rax.
    let src = "int second_int(int x, int y) { return y; }";
    let bytes = compile_source_with_model(
        src,
        Flavor::C,
        Target::LP64,
        false,
        false,
        false,
        false,
        false,
        false,
        OptLevel::Speed,
        false,
        LangOpts::default(),
        ErrorFormat::Human,
        Backend::Native,
        false,
        false,
        false,
        0,
    )
    .expect("compiles")
    .0;
    use object::{Object as _, ObjectSection as _};
    let obj = object::File::parse(&bytes[..]).expect("object parses");
    let text = obj.section_by_name(".text").expect(".text section");
    let code = text.data().expect("text bytes");
    assert!(
        code.windows(3).any(|w| w == [0x48, 0x89, 0xf0]),
        "second_int must move %rsi to %rax before ret, got {code:02x?}"
    );
}

#[cfg(feature = "native")]
#[test]
fn function_section_attribute_places_function() {
    // `__attribute__((section(".init.text")))` on a function must
    // land the body in that section (the kernel's __init path),
    // while an unannotated function stays in `.text`.
    let src = r#"
        __attribute__((section(".init.text"))) int initfn(int x) { return x + 1; }
        int normalfn(int x) { return x + 2; }
        int caller(int x) { return initfn(x) + normalfn(x); }
        char *__attribute__((section(".init.text"))) ptrfn(void) { return (char *)0; }
        enum E { E0 };
        enum E __attribute__((section(".init.text"))) enumfn(void) { return E0; }
    "#;
    let bytes = compile_source_with_model(
        src,
        Flavor::C,
        Target::LP64,
        false,
        false,
        false,
        false,
        false,
        false,
        OptLevel::Speed,
        false,
        LangOpts::default(),
        ErrorFormat::Human,
        Backend::Native,
        false,
        false,
        false,
        0,
    )
    .expect("compiles")
    .0;
    use object::{Object as _, ObjectSection as _, ObjectSymbol as _};
    let obj = object::File::parse(&bytes[..]).expect("object parses");
    let section_of = |name: &str| {
        let sym = obj.symbols().find(|s| s.name().unwrap_or_default() == name).expect("symbol present");
        let idx = sym.section_index().expect("defined symbol");
        obj.section_by_index(idx).expect("section").name().expect("section name").to_string()
    };
    assert_eq!(section_of("initfn"), ".init.text");
    assert_eq!(section_of("normalfn"), ".text");
    assert_eq!(section_of("caller"), ".text");
    // Attribute after the pointer star, and after an enum specifier:
    // both are consumed by trailing-annotation skips on the way to
    // the declarator and must still bind to the function.
    assert_eq!(section_of("ptrfn"), ".init.text");
    assert_eq!(section_of("enumfn"), ".init.text");
    let init_text = obj.section_by_name(".init.text").expect(".init.text section");
    assert!(!init_text.data().expect("section bytes").is_empty());
}

#[cfg(feature = "native")]
#[test]
fn native_debug_info_records_vars_and_original_lines() {
    use gimli::constants::*;
    let src = "# 100 \"orig.c\"\n\
         struct Point { int x; int y; };\n\
         int g;\n\
         int add(int a, int b) {\n\
             int total = a + b;\n\
             struct Point p = {total, b};\n\
             return total + p.x + g;\n\
         }\n\
         int main() { g = 1; return add(2, 3); }\n";
    let bytes = compile_source(
        src,
        Flavor::C,
        Target::LP64,
        true,
        true,
        OptLevel::None,
        false,
        LangOpts::default(),
        ErrorFormat::Human,
        Backend::Native,
    )
    .expect("compiles")
    .0;
    assert!(has_section(&bytes, b"orig.c"), "line program lost the original file name");
    let (dies, rows) = read_dies(&bytes);
    let add = find(&dies, DW_TAG_subprogram, "add");
    assert_eq!(add.decl_line, Some(102));
    assert_eq!(find(&dies, DW_TAG_subprogram, "main").decl_line, Some(107));
    let params: Vec<_> = dies
        .iter()
        .filter(|d| d.tag == DW_TAG_formal_parameter && d.depth == 2)
        .map(|d| d.name.clone().unwrap())
        .collect();
    assert_eq!(params, ["a", "b"]);
    let total = find(&dies, DW_TAG_variable, "total");
    assert_eq!(total.decl_line, Some(103));
    assert!(total.has_location, "local lost its frame location");
    assert!(
        params
            .iter()
            .all(|name| dies.iter().any(|d| d.tag == DW_TAG_formal_parameter && d.name.as_deref() == Some(name) && d.has_location))
    );
    let global = find(&dies, DW_TAG_variable, "g");
    assert_eq!(global.depth, 1);
    assert_eq!(global.decl_line, Some(101));
    assert!(global.has_location, "global lost its address");
    assert!(rows.contains(&102) && rows.contains(&103) && rows.contains(&107), "missing original lines in {rows:?}");
}

#[cfg(feature = "native")]
#[test]
fn native_debug_extern_declaration_has_no_location() {
    let src = "extern int x;\nint main() { return 0; }\n";
    let bytes = compile_source(
        src,
        Flavor::C,
        Target::LP64,
        true,
        true,
        OptLevel::None,
        false,
        LangOpts::default(),
        ErrorFormat::Human,
        Backend::Native,
    )
    .expect("compiles")
    .0;
    let (dies, _) = read_dies(&bytes);
    let x = find(&dies, gimli::constants::DW_TAG_variable, "x");
    assert!(x.flags.contains(&gimli::constants::DW_AT_declaration));
    assert!(x.flags.contains(&gimli::constants::DW_AT_external));
    assert!(!x.has_location);
}

/// An `extern` declaration names storage defined elsewhere: its DIE
/// must not carry a location, or the relocation in `.debug_info`
/// references an undefined symbol and fails the link even when the
/// variable is unused (c-testsuite 00094).
#[cfg(feature = "cranelift")]
#[test]
fn debug_extern_declaration_has_no_location() {
    let src = "extern int x;\nint main() { return 0; }\n";
    let bytes = compile_source(
        src,
        Flavor::C,
        Target::LP64,
        true,
        true,
        OptLevel::None,
        false,
        LangOpts::default(),
        ErrorFormat::Human,
        Backend::Cranelift,
    )
    .expect("compiles")
    .0;
    let (dies, _) = read_dies(&bytes);
    let x = find(&dies, gimli::constants::DW_TAG_variable, "x");
    assert!(x.flags.contains(&gimli::constants::DW_AT_declaration));
    assert!(x.flags.contains(&gimli::constants::DW_AT_external));
    assert!(!x.has_location);

    use object::{Object as _, ObjectSection as _, ObjectSymbol as _};
    let obj = object::File::parse(&bytes[..]).expect("object parses");
    for section in obj.sections() {
        if !section.name().unwrap_or("").starts_with(".debug") {
            continue;
        }
        for (_, reloc) in section.relocations() {
            if let object::RelocationTarget::Symbol(idx) = reloc.target() {
                let name = obj.symbol_by_index(idx).ok().and_then(|s| s.name().ok());
                assert_ne!(name, Some("x"), "relocation against `extern int x`");
            }
        }
    }
}

/// A `__ptr32` object holding an address patches 4 bytes, but
/// Cranelift's data descriptor only emits pointer-width
/// relocations, so the driver adds a 32-bit absolute reloc itself
/// after `finish`.
#[cfg(feature = "cranelift")]
#[test]
fn ptr32_global_initializer_emits_a_32_bit_relocation() {
    let src = "int x;\nint *__ptr32 g = &x;\nint main(void) { return 0; }\n";
    let lang = LangOpts { ms: true, ..LangOpts::default() };
    let bytes = compile_source(
        src,
        Flavor::C,
        Target::LP64,
        false,
        true,
        OptLevel::None,
        false,
        lang,
        ErrorFormat::Human,
        Backend::Cranelift,
    )
    .expect("compiles")
    .0;
    use object::{Object as _, ObjectSection as _, ObjectSymbol as _};
    let obj = object::File::parse(&bytes[..]).expect("object parses");
    let g = obj.symbol_by_name("g").expect("g is defined");
    assert_eq!(g.size(), 4, "a __ptr32 object is 4 bytes");
    let mut relocs = Vec::new();
    for section in obj.sections() {
        for (_, reloc) in section.relocations() {
            if let object::RelocationTarget::Symbol(idx) = reloc.target()
                && obj.symbol_by_index(idx).ok().and_then(|s| s.name().ok()) == Some("x")
            {
                relocs.push(reloc);
            }
        }
    }
    assert_eq!(relocs.len(), 1, "one patch for the __ptr32 pointer");
    assert_eq!(relocs[0].size(), 32, "the patch is 32 bits wide");
    assert_eq!(relocs[0].kind(), object::RelocationKind::Absolute);
}

/// A variable whose slot the optimizer promoted has no home in the
/// emitted code. Its DIE must survive with a name and type but no
/// location, so a debugger reports "optimized out" (and `ptype`
/// still resolves) instead of "No symbol".
#[cfg(feature = "cranelift")]
#[test]
fn debug_optimized_out_variables_keep_their_die() {
    use gimli::constants::*;
    let src = "__attribute__((noinline)) int f(int a) {\n\
                   int t = a + 1;\n\
                   return t * 2;\n\
               }\n\
               int main(void) { return f(3); }\n";
    let bytes = compile_source(
        src,
        Flavor::C,
        Target::LP64,
        true,
        true,
        OptLevel::Speed,
        false,
        LangOpts::default(),
        ErrorFormat::Human,
        Backend::Cranelift,
    )
    .expect("compiles")
    .0;
    let (dies, _) = read_dies(&bytes);
    let param = find(&dies, DW_TAG_formal_parameter, "a");
    let local = find(&dies, DW_TAG_variable, "t");
    assert!(!param.has_location, "promoted parameter kept a location");
    assert!(!local.has_location, "promoted local kept a location");
    assert!(!param.flags.contains(&DW_AT_declaration), "parameter marked a declaration");
    assert!(!local.flags.contains(&DW_AT_declaration), "local marked a declaration");
}

/// Windows unwind tables: compiling for x86_64-pc-windows-msvc appends
/// `.pdata` (one 12-byte RUNTIME_FUNCTION per defined function, in
/// ascending `.text` order, every field
/// `IMAGE_REL_AMD64_ADDR32NB`) and `.xdata` (serialized
/// UNWIND_INFO records). Windows' unwinder (`RtlVirtualUnwind`,
/// `RtlCaptureStackBackTrace`, SEH) walks these tables; without
/// them stack walks stop at the first glcc frame. Non-Windows
/// targets emit neither section.
#[cfg(feature = "cranelift")]
#[test]
fn windows_target_emits_unwind_tables() {
    use object::{Object as _, ObjectSection as _, ObjectSymbol as _};

    let src = "int f(int x) { return x + 1; }\nint g(void) { return f(2); }\nint main(void) { return g(); }\n";
    let bytes = compile_source(
        src,
        Flavor::C,
        Target::WINDOWS_X86_64,
        false,
        true,
        OptLevel::None,
        false,
        LangOpts::default(),
        ErrorFormat::Human,
        Backend::Cranelift,
    )
    .expect("compiles")
    .0;
    let obj = object::File::parse(&bytes[..]).expect("object parses");
    assert_eq!(obj.format(), object::BinaryFormat::Coff);

    let pdata = obj.section_by_name(".pdata").expect(".pdata");
    let xdata = obj.section_by_name(".xdata").expect(".xdata");
    let xdata_data = xdata.data().expect("xdata data");
    let rows = pdata.data().expect("pdata data");
    assert_eq!(rows.len(), 3 * 12, "one RUNTIME_FUNCTION per defined function");

    // Rows must be sorted by begin address; definition order is
    // ascending `.text` order, visible as sorted symbol addresses.
    let text = obj.section_by_name(".text").expect(".text");
    let mut funcs: Vec<(u64, String)> = obj
        .symbols()
        .filter(|s| s.kind() == object::SymbolKind::Text)
        .filter(|s| s.section() == object::SymbolSection::Section(text.index()))
        .map(|s| (s.address(), s.name().unwrap_or("").to_string()))
        .collect();
    funcs.sort();
    assert_eq!(funcs.len(), 3, "f, g and main");

    // Relocations at rows[i*12 + {0,4,8}] name begin, end and
    // unwind addresses.
    let relocs: Vec<(u64, object::Relocation)> = pdata.relocations().collect();
    assert_eq!(relocs.len(), 3 * 3, "three fields per row");
    let sym_of = |reloc: &object::Relocation| -> (String, Option<object::SectionIndex>, u64) {
        let object::RelocationTarget::Symbol(idx) = reloc.target() else {
            panic!("expected a symbol relocation target");
        };
        let sym = obj.symbol_by_index(idx).expect("reloc symbol");
        let name = sym.name().unwrap_or("").to_string();
        (name, sym.section().index(), sym.address())
    };
    for (i, (_, func_name)) in funcs.iter().enumerate() {
        let row = i as u64 * 12;
        let at = |field: u64| -> &object::Relocation { &relocs.iter().find(|(o, _)| *o == row + field).unwrap_or_else(|| panic!("reloc at row {i} + {field}")).1 };
        for field in [0, 4, 8] {
            match at(field).flags() {
                object::RelocationFlags::Coff { typ } => assert_eq!(typ, object::pe::IMAGE_REL_AMD64_ADDR32NB),
                other => panic!("expected a COFF relocation kind, got {other:?}"),
            }
        }
        let (begin, _, _) = sym_of(at(0));
        let (end, _, _) = sym_of(at(4));
        let (unwind, unwind_section, anchor) = sym_of(at(8));
        assert_eq!(begin, *func_name, "row {i} begins with the {i}th function in .text order");
        assert_eq!(end, begin, "row {i} end address relocates against the same symbol");
        assert_eq!(unwind_section, Some(xdata.index()), "row {i} unwind field points into .xdata");

        let begin_addend = u32::from_le_bytes(rows[row as usize..row as usize + 4].try_into().expect("begin field"));
        let end_addend = u32::from_le_bytes(rows[row as usize + 4..row as usize + 8].try_into().expect("end field"));
        assert_eq!(begin_addend, 0);
        assert!(end_addend > 0, "row {i} end address addend is the function size");
        let anchor = anchor as usize;
        assert!(anchor + 4 <= xdata_data.len(), "row {i} anchor is inside .xdata");
        assert_eq!(xdata_data[anchor] & 0x7, 1, "row {i} anchors a version 1 UNWIND_INFO ({unwind})");
    }

    // Other targets must not grow the sections.
    let bytes = compile_source(
        src,
        Flavor::C,
        Target::AARCH64,
        false,
        true,
        OptLevel::None,
        false,
        LangOpts::default(),
        ErrorFormat::Human,
        Backend::Cranelift,
    )
    .expect("compiles")
    .0;
    let obj = object::File::parse(&bytes[..]).expect("object parses");
    assert_eq!(obj.format(), object::BinaryFormat::Elf);
    assert!(obj.section_by_name(".pdata").is_none());
}

/// DIE summary for DWARF read-back: enough to pin names, original
/// lines, and layout facts without gdb.
#[cfg(any(feature = "cranelift", feature = "native"))]
#[cfg_attr(not(feature = "cranelift"), allow(dead_code))]
struct DieSummary {
    depth: u32,
    tag: gimli::constants::DwTag,
    name: Option<String>,
    decl_line: Option<u64>,
    udata_attrs: Vec<(gimli::constants::DwAt, u64)>,
    sdata_attrs: Vec<(gimli::constants::DwAt, i64)>,
    flags: Vec<gimli::constants::DwAt>,
    has_location: bool,
}

/// Parse `bytes` as an object and summarize every DIE plus the
/// non-empty line rows of the line program.
#[cfg(any(feature = "cranelift", feature = "native"))]
fn read_dies(bytes: &[u8]) -> (Vec<DieSummary>, Vec<u64>) {
    use gimli::read::EndianSlice;
    use object::{Object as _, ObjectSection as _};

    let obj = object::File::parse(bytes).expect("emitted object parses");
    let load = |name: &str| -> Vec<u8> {
        obj.section_by_name(name)
            .and_then(|s| s.uncompressed_data().ok())
            .map(|d| d.into_owned())
            .unwrap_or_default()
    };
    let info = load(".debug_info");
    let abbrev = load(".debug_abbrev");
    let line = load(".debug_line");
    let endian = gimli::RunTimeEndian::Little;
    let dwarf = gimli::read::Dwarf::load(|id: gimli::SectionId| -> Result<EndianSlice<'_, gimli::RunTimeEndian>, gimli::Error> {
        let data: &[u8] = match id {
            gimli::SectionId::DebugInfo => &info,
            gimli::SectionId::DebugAbbrev => &abbrev,
            gimli::SectionId::DebugLine => &line,
            _ => &[],
        };
        Ok(EndianSlice::new(data, endian))
    })
    .expect("DWARF parses");
    let mut out = Vec::new();
    let mut rows = Vec::new();
    let mut units = dwarf.units();
    while let Some(header) = units.next().expect("unit header") {
        let unit = dwarf.unit(header).expect("unit");
        if let Some(program) = unit.line_program.clone() {
            let mut iter = program.rows();
            while let Some((_, row)) = iter.next_row().expect("line row") {
                if !row.end_sequence()
                    && let Some(n) = row.line()
                {
                    rows.push(n.get());
                }
            }
        }
        let mut tree = unit.entries_tree(None).expect("tree");
        let root = tree.root().expect("root");
        fn walk<R: gimli::read::Reader>(node: gimli::read::EntriesTreeNode<'_, '_, R>, depth: u32, out: &mut Vec<DieSummary>) -> Result<(), gimli::Error> {
            let entry = node.entry();
            let mut udata_attrs = Vec::new();
            let mut sdata_attrs = Vec::new();
            let mut flags = Vec::new();
            for attr in entry.attrs() {
                match attr.value() {
                    gimli::read::AttributeValue::Udata(n) => udata_attrs.push((attr.name(), n)),
                    gimli::read::AttributeValue::Sdata(n) => sdata_attrs.push((attr.name(), n)),
                    gimli::read::AttributeValue::Flag(true) => flags.push(attr.name()),
                    _ => {}
                }
            }
            let name = entry.attr_value(gimli::constants::DW_AT_name).and_then(|v| match v {
                gimli::read::AttributeValue::String(s) => s.to_string_lossy().ok().map(|s| s.into_owned()),
                _ => None,
            });
            let decl_line = entry.attr_value(gimli::constants::DW_AT_decl_line).and_then(|v| match v {
                gimli::read::AttributeValue::Udata(n) => Some(n),
                _ => None,
            });
            let has_location = entry.attr_value(gimli::constants::DW_AT_location).is_some();
            out.push(DieSummary {
                depth,
                tag: entry.tag(),
                name,
                decl_line,
                udata_attrs,
                sdata_attrs,
                flags,
                has_location,
            });
            let mut children = node.children();
            while let Some(child) = children.next()? {
                walk(child, depth + 1, out)?;
            }
            Ok(())
        }
        walk(root, 0, &mut out).expect("walk");
    }
    (out, rows)
}

#[cfg(any(feature = "cranelift", feature = "native"))]
fn find<'a>(dies: &'a [DieSummary], tag: gimli::constants::DwTag, name: &str) -> &'a DieSummary {
    dies.iter()
        .find(|d| d.tag == tag && d.name.as_deref() == Some(name))
        .unwrap_or_else(|| panic!("missing {tag:?} DIE for {name}"))
}

#[cfg(feature = "cranelift")]
fn udata(die: &DieSummary, at: gimli::constants::DwAt) -> u64 {
    die.udata_attrs
        .iter()
        .find(|(name, _)| *name == at)
        .map(|(_, n)| *n)
        .unwrap_or_else(|| panic!("missing {at:?} on {}", die.name.as_deref().unwrap_or("?")))
}

/// `DW_AT_const_value` as written for either signed or unsigned
/// enumerator representations.
#[cfg(feature = "cranelift")]
fn const_value(die: &DieSummary) -> i64 {
    use gimli::constants::DW_AT_const_value as AT;
    die.udata_attrs
        .iter()
        .find(|(name, _)| *name == AT)
        .map(|(_, n)| *n as i64)
        .or_else(|| die.sdata_attrs.iter().find(|(name, _)| *name == AT).map(|(_, n)| *n))
        .unwrap_or_else(|| panic!("missing DW_AT_const_value on {}", die.name.as_deref().unwrap_or("?")))
}

#[cfg(feature = "cranelift")]
#[test]
fn debug_info_records_types_vars_and_original_lines() {
    use gimli::constants::*;
    // Linemarker: the next line is `orig.c:100`, so DWARF must
    // store original lines, not TU-buffer lines.
    let src = "# 100 \"orig.c\"\n\
         struct Point { int x; int y; };\n\
         enum Color { RED, GREEN = 5, BLUE };\n\
         struct Bits { unsigned a : 3; unsigned b : 5; };\n\
         int g;\n\
         int add(int a, int b) {\n\
             int total = a + b;\n\
             struct Point p = {total, b};\n\
             struct Bits bs;\n\
             bs.a = 1;\n\
             enum Color col = GREEN;\n\
             return total + p.x + bs.a + col + g;\n\
         }\n\
         int main() { g = 1; return add(2, 3); }\n";
    let bytes = compile_source(
        src,
        Flavor::C,
        Target::LP64,
        true,
        true,
        OptLevel::None,
        false,
        LangOpts::default(),
        ErrorFormat::Human,
        Backend::Cranelift,
    )
    .expect("compiles")
    .0;
    assert!(has_section(&bytes, b"orig.c"), "line program lost the original file name");
    let (dies, rows) = read_dies(&bytes);
    let add = find(&dies, DW_TAG_subprogram, "add");
    assert_eq!(add.depth, 1);
    assert_eq!(add.decl_line, Some(104));
    assert_eq!(find(&dies, DW_TAG_subprogram, "main").decl_line, Some(112));
    let params: Vec<_> = dies
        .iter()
        .filter(|d| d.tag == DW_TAG_formal_parameter && d.depth == 2)
        .map(|d| d.name.clone().unwrap())
        .collect();
    assert_eq!(params, ["a", "b"]);
    assert_eq!(find(&dies, DW_TAG_variable, "total").decl_line, Some(105));
    let global = find(&dies, DW_TAG_variable, "g");
    assert_eq!(global.depth, 1);
    assert_eq!(global.decl_line, Some(103));
    // Struct members keep byte offsets; bit-fields carry widths and
    // struct-relative bit offsets.
    let members: Vec<_> = dies.iter().filter(|d| d.tag == DW_TAG_member && d.depth == 2).collect();
    let px = members.iter().find(|d| d.name.as_deref() == Some("x")).expect("Point.x");
    let py = members.iter().find(|d| d.name.as_deref() == Some("y")).expect("Point.y");
    assert_eq!(udata(px, DW_AT_data_member_location), 0);
    assert_eq!(udata(py, DW_AT_data_member_location), 4);
    let bit = |name: &str| {
        members
            .iter()
            .find(|d| d.name.as_deref() == Some(name) && d.udata_attrs.iter().any(|(at, _)| *at == DW_AT_bit_size))
            .unwrap_or_else(|| panic!("Bits.{name}"))
    };
    assert_eq!(udata(bit("a"), DW_AT_bit_size), 3);
    assert_eq!(udata(bit("a"), DW_AT_data_bit_offset), 0);
    assert_eq!(udata(bit("b"), DW_AT_bit_size), 5);
    assert_eq!(udata(bit("b"), DW_AT_data_bit_offset), 3);
    // Enumerators fold like the parser: explicit values evaluate,
    // implicit ones continue.
    let enumerator = |name: &str| find(&dies, DW_TAG_enumerator, name);
    assert_eq!(const_value(enumerator("RED")), 0);
    assert_eq!(const_value(enumerator("GREEN")), 5);
    assert_eq!(const_value(enumerator("BLUE")), 6);
    // Line rows carry the same original lines as the DIEs.
    assert!(rows.contains(&104) && rows.contains(&105) && rows.contains(&112), "missing original lines in {rows:?}");
}

#[test]
fn opt_flags() {
    // Default is `-O0`.
    assert_eq!(parse(&["a.c"]).opt_level, OptLevel::None);
    assert_eq!(parse(&["-O0", "a.c"]).opt_level, OptLevel::None);
    assert_eq!(parse(&["-O", "a.c"]).opt_level, OptLevel::One);
    assert_eq!(parse(&["-O1", "a.c"]).opt_level, OptLevel::One);
    assert_eq!(parse(&["-O2", "a.c"]).opt_level, OptLevel::Speed);
    assert_eq!(parse(&["-O3", "a.c"]).opt_level, OptLevel::Aggressive);
    assert_eq!(parse(&["-Og", "a.c"]).opt_level, OptLevel::One);
    assert_eq!(parse(&["-Ofast", "a.c"]).opt_level, OptLevel::Aggressive);
    assert_eq!(parse(&["-Os", "a.c"]).opt_level, OptLevel::Size);
    assert_eq!(parse(&["-Oz", "a.c"]).opt_level, OptLevel::MinSize);
    // Last wins, like gcc.
    assert_eq!(parse(&["-O2", "-O0", "a.c"]).opt_level, OptLevel::None);
    assert_eq!(parse(&["-O0", "-O2", "a.c"]).opt_level, OptLevel::Speed);
    assert_eq!(parse(&["-O2", "-Os", "a.c"]).opt_level, OptLevel::Size);
    assert!(!parse(&["a.c"]).fast_math);
    assert!(parse(&["-ffast-math", "a.c"]).fast_math);
    assert!(!parse(&["-ffast-math", "-fno-fast-math", "a.c"]).fast_math);
    assert!(!parse(&["a.c"]).short_wchar);
    assert!(parse(&["-fshort-wchar", "a.c"]).short_wchar);
    assert!(!parse(&["-fshort-wchar", "-fno-short-wchar", "a.c"]).short_wchar);
    assert!(!parse(&["a.c"]).riscv_soft_float);
    assert!(parse(&["-mabi=lp64", "a.c"]).riscv_soft_float);
    assert!(!parse(&["-mabi=lp64", "-mabi=lp64d", "a.c"]).riscv_soft_float);
}

#[test]
fn opt_levels_produce_different_code_sizes() {
    // A constant-trip loop (unrolled at `-O2`, rolled at `-O1`/`-Os`)
    // plus a runtime-trip loop the vectorizer claims at `-O2`.
    let src = r#"
        static int twice(int x) { return x + x; }
        static int thrice(int x) { return x + x + x; }
        int work(int *a, int n) {
            int s = 0;
            for (int i = 0; i < 8; i++) s += twice(a[i]) + thrice(a[i]);
            for (int i = 0; i < n; i++) a[i] = a[i] * 2 + 1;
            for (int i = 0; i < n; i++) s += a[i];
            return s + twice(s) + thrice(s);
        }
    "#;
    let text_size = |level: OptLevel| {
        let bytes = compile_source(
            src,
            Flavor::C,
            Target::LP64,
            false,
            false,
            level,
            false,
            LangOpts::default(),
            ErrorFormat::Human,
            Backend::Native,
        )
        .expect("compiles")
        .0;
        use object::{Object as _, ObjectSection as _};
        let obj = object::File::parse(&bytes[..]).expect("object parses");
        obj.section_by_name(".text").expect(".text section").size()
    };
    let o1 = text_size(OptLevel::One);
    let o2 = text_size(OptLevel::Speed);
    let os = text_size(OptLevel::Size);
    let oz = text_size(OptLevel::MinSize);
    assert_ne!(o1, o2, "-O1 and -O2 must not produce identical code ({o1} vs {o2})");
    assert!(os < o2, "-Os (.text {os}) must be smaller than -O2 (.text {o2})");
    assert!(oz <= os, "-Oz (.text {oz}) must not exceed -Os (.text {os})");
}

#[test]
fn size_levels_drop_function_alignment_padding() {
    // The native backend 16-byte-aligns functions at speed levels,
    // padding a 6-byte `add` with 10 nops before `main`. Size
    // levels pack functions back to back instead.
    let src = "int add(int a, int b) { return a + b; }\nint main(void) { return add(2, 3); }\n";
    let layout = |level: OptLevel| {
        let bytes = compile_source(
            src,
            Flavor::C,
            Target::LP64,
            false,
            false,
            level,
            false,
            LangOpts::default(),
            ErrorFormat::Human,
            Backend::Native,
        )
        .expect("compiles")
        .0;
        use object::{Object as _, ObjectSection as _, ObjectSymbol as _};
        let obj = object::File::parse(&bytes[..]).expect("object parses");
        let text = obj.section_by_name(".text").expect(".text section").size();
        let main = obj.symbols().find(|s| s.name().ok() == Some("main")).expect("main symbol").address();
        (text, main)
    };
    let (speed_text, speed_main) = layout(OptLevel::Speed);
    assert_eq!(speed_main % 16, 0, "speed levels keep 16-byte function alignment");
    for level in [OptLevel::Size, OptLevel::MinSize] {
        let (text, main) = layout(level);
        assert_ne!(main % 16, 0, "{level:?} must not 16-byte-align functions (main at {main})");
        assert!(text < speed_text, "{level:?} .text ({text}) must be smaller than -O2 ({speed_text})");
    }
}

#[test]
fn pic_flags_last_wins() {
    // PIC is the default for PIE/shared links.
    assert!(parse(&["a.c"]).pic);
    for flag in ["-fpic", "-fPIC", "-fpie", "-fPIE"] {
        assert!(parse(&[flag, "a.c"]).pic, "{flag}");
    }
    for flag in ["-fno-pic", "-fno-PIC", "-fno-pie", "-fno-PIE"] {
        assert!(!parse(&[flag, "a.c"]).pic, "{flag}");
    }
    assert!(!parse(&["-fPIC", "-fno-pic", "a.c"]).pic);
    assert!(parse(&["-fno-pic", "-fPIE", "a.c"]).pic);
}

#[cfg(feature = "cranelift")]
#[test]
fn string_literals_are_emitted_read_only() {
    use object::{Object as _, ObjectSection as _, ObjectSymbol as _};

    let src = "int main(void) { char *p = \"abc\"; char *e = \"\"; return p[0] + e[0]; }";
    let bytes = compile_source(
        src,
        Flavor::C,
        Target::LP64,
        false,
        true,
        OptLevel::None,
        false,
        LangOpts::default(),
        ErrorFormat::Human,
        Backend::Cranelift,
    )
    .expect("compiles")
    .0;
    let obj = object::File::parse(&bytes[..]).expect("object parses");
    let rodata = obj.section_by_name(".rodata").expect(".rodata section");
    let literals: Vec<_> = obj.symbols().filter(|symbol| symbol.name().is_ok_and(|name| name.starts_with("__str."))).collect();
    assert_eq!(literals.len(), 2, "both literals are materialized");
    for symbol in literals {
        assert_eq!(
            symbol.section(),
            object::SymbolSection::Section(rodata.index()),
            "{} must be read-only",
            symbol.name().unwrap()
        );
    }
}

#[cfg(feature = "cranelift")]
#[test]
fn non_pic_globals_avoid_the_got() {
    let reloc_kinds = |pic| {
        use object::{Object as _, ObjectSection as _};
        let src = "int x; int get(void) { return x; }";
        let bytes = compile_source(
            src,
            Flavor::C,
            Target::LP64,
            false,
            pic,
            OptLevel::None,
            false,
            LangOpts::default(),
            ErrorFormat::Human,
            Backend::Cranelift,
        )
        .expect("compiles")
        .0;
        let obj = object::File::parse(&bytes[..]).expect("object parses");
        obj.section_by_name(".text")
            .expect(".text")
            .relocations()
            .map(|(_, reloc)| reloc.kind())
            .collect::<Vec<_>>()
    };
    assert!(reloc_kinds(true).contains(&object::RelocationKind::GotRelative));
    assert!(!reloc_kinds(false).contains(&object::RelocationKind::GotRelative));
}

#[test]
fn target_flag() {
    use glcc_frontend::target::Target;
    // Native by default.
    assert_eq!(parse(&["a.c"]).target, Target::native());
    // Attached and separate spellings of the exact Rust triples.
    assert_eq!(parse(&["--target=aarch64-unknown-linux-gnu", "a.c"]).target, Target::AARCH64);
    assert_eq!(parse(&["--target", "riscv64gc-unknown-linux-gnu", "a.c"]).target, Target::RISCV64);
    assert_eq!(parse(&["--target=powerpc64-unknown-linux-gnu", "a.c"]).target, Target::PPC64);
    assert_eq!(parse(&["--target=powerpc64-unknown-ps3", "a.c"]).target, Target::PS3);
    assert_eq!(parse(&["--target=x86_64-unknown-linux-gnu", "a.c"]).target, Target::X86_64);
    assert_eq!(parse(&["--target=x86_64-pc-windows-msvc", "a.c"]).target, Target::WINDOWS_X86_64);
    assert_eq!(parse(&["--target=x86_64-pc-windows-gnu", "a.c"]).target, Target::WINDOWS_X86_64_GNU);
    // Last wins, like -O.
    assert_eq!(
        parse(&["--target=aarch64-unknown-linux-gnu", "--target=riscv64gc-unknown-linux-gnu", "a.c"]).target,
        Target::RISCV64
    );
    // Anything but an exact Rust triple is a hard error: short names,
    // aliases, clang/binutils spellings, case variants, other targets.
    for bad in [
        "aarch64",
        "riscv64",
        "x86_64",
        "ppc64",
        "ppc64le",
        "arm64",
        "amd64",
        "x86_64-linux-gnu",
        "aarch64-linux-gnu",
        "riscv64-linux-gnu",
        "powerpc64-linux-gnu",
        "riscv64-unknown-linux-gnu",
        "x86_64-w64-mingw32",
        "x86_64-windows",
        "X86_64-UNKNOWN-LINUX-GNU",
        "x86_64-unknown-linux-musl",
        "mips",
        "bogus",
        "",
    ] {
        let flag = format!("--target={bad}");
        assert!(parse_args(&args(&[&flag, "a.c"])).is_err(), "{flag}");
        assert!(parse_args(&args(&["--target", bad, "a.c"])).is_err(), "--target {bad}");
    }
    // Native forwards nothing; cross forwards the triple. The suite
    // runs on x86_64 and aarch64 hosts, so use a target that is
    // cross relative to this host.
    assert!(parse(&["a.c"]).target_args().is_empty());
    let cross = if Target::native() == Target::AARCH64 { Target::RISCV64 } else { Target::AARCH64 };
    let flag = format!("--target={}", cross.rust_triple());
    let expected = format!("--target={}", cross.triple());
    assert_eq!(parse(&[flag.as_str(), "a.c"]).target_args(), [expected.as_str()]);
    let (_, pp) = preprocess_cmd(&parse(&[flag.as_str(), "a.c"]), OsStr::new("a.c"));
    let s: Vec<String> = pp.iter().map(|a| a.to_string_lossy().into_owned()).collect();
    assert_eq!(&s[..2], ["-E", expected.as_str()]);
    assert_eq!(s.last().map(String::as_str), Some("a.c"));
    if let Some(dir) = find_glcc_include_dir() {
        let dir = dir.to_string_lossy();
        assert!(s.windows(2).any(|w| w[0] == "-I" && w[1] == dir), "was: {s:?}");
    }
}

#[test]
fn cpp_declines_msvc_target() {
    // C++ compilation refuses the MSVC ABI outright and points at the
    // mingw-w64 spelling; C compilation keeps the target.
    let err = parse_args_flavor(&args(&["--target=x86_64-pc-windows-msvc", "a.cpp"]), Flavor::Cpp).unwrap_err();
    assert!(err.contains("MSVC"), "{err}");
    assert!(err.contains("--target=x86_64-pc-windows-gnu"), "{err}");
    assert!(parse_args_flavor(&args(&["--target=x86_64-pc-windows-msvc", "a.c"]), Flavor::Cpp).is_err());
    assert_eq!(parse(&["--target=x86_64-pc-windows-msvc", "a.c"]).target, Target::WINDOWS_X86_64);
    // The mingw-w64 target and last-wins overrides are accepted.
    assert_eq!(parse_cpp(&["--target=x86_64-pc-windows-gnu", "a.cpp"]).target, Target::WINDOWS_X86_64_GNU);
    assert_eq!(
        parse_cpp(&["--target=x86_64-pc-windows-msvc", "--target=x86_64-pc-windows-gnu", "a.cpp"]).target,
        Target::WINDOWS_X86_64_GNU
    );
    assert!(parse_args_flavor(&args(&["--target=x86_64-pc-windows-gnu", "--target=x86_64-pc-windows-msvc", "a.cpp"]), Flavor::Cpp).is_err());
}

#[test]
fn hard_errors() {
    assert!(parse_args(&args(&["-m32", "a.c"])).is_err());
    assert!(parse_args(&args(&["-S", "a.c"])).is_err());
    assert!(parse_args(&args(&["-"])).is_err());
    assert!(parse_args(&args(&["-o"])).is_err());
    assert!(parse_args(&args(&["foo.cpp"])).is_err());
    assert!(parse_args(&args(&["foo.txt"])).is_err());
    // Bare `-c` parses; "no input files" is a run-time error.
    assert!(parse_args(&args(&["-c"])).unwrap().inputs.is_empty());
}

#[test]
fn default_backend_comes_from_the_build_features() {
    let job = parse(&["-c", "a.c"]);
    assert!(job.backend.is_enabled());
    assert_eq!(job.backend, default_backend(&job.target));
    assert!(!job.backend_explicit);
}

#[test]
fn explicit_backend_is_accepted_only_when_built_in() {
    for (name, backend) in [("cranelift", Backend::Cranelift), ("native", Backend::Native)] {
        let flag = format!("-fbackend={name}");
        match parse_args(&args(&[flag.as_str(), "-c", "a.c"])) {
            Ok(job) => {
                assert!(backend.is_enabled());
                assert_eq!(job.backend, backend);
                assert!(job.backend_explicit);
            }
            Err(err) => {
                assert!(!backend.is_enabled(), "{name} failed to parse but is enabled: {err}");
                assert!(err.contains("not enabled"), "{err}");
                assert!(err.contains("--features"), "{err}");
            }
        }
    }
}

#[test]
fn error_format_selects_human_or_json() {
    assert_eq!(parse(&["a.c"]).error_format, ErrorFormat::Human);
    assert_eq!(parse(&["--error-format=json", "a.c"]).error_format, ErrorFormat::Json);
    assert_eq!(parse(&["--error-format", "human", "a.c"]).error_format, ErrorFormat::Human);
    // Last wins, like other repeated options.
    assert_eq!(parse(&["--error-format=json", "--error-format=human", "a.c"]).error_format, ErrorFormat::Human);
    assert!(parse_args(&args(&["--error-format=bogus", "a.c"])).is_err());
}

#[test]
fn save_temps_flags() {
    // Off by default; bare and `=cwd` write to the working
    // directory, `=obj` beside each `-c` object. Last wins.
    assert_eq!(parse(&["a.c"]).save_temps, SaveTemps::Off);
    assert_eq!(parse(&["-save-temps", "a.c"]).save_temps, SaveTemps::Cwd);
    assert_eq!(parse(&["-save-temps=cwd", "a.c"]).save_temps, SaveTemps::Cwd);
    assert_eq!(parse(&["-save-temps=obj", "a.c"]).save_temps, SaveTemps::Obj);
    assert_eq!(parse(&["-save-temps=obj", "-save-temps", "a.c"]).save_temps, SaveTemps::Cwd);
    assert!(parse_args(&args(&["-save-temps=bogus", "a.c"])).is_err());
    assert!(parse_args(&args(&["-save-tempsfoo", "a.c"])).is_err());
}

#[test]
fn pp_selection_flag_and_env() {
    // Auto (`None`) resolves per invocation; explicit flags win.
    assert_eq!(parse(&["a.c"]).pp_native, None);
    assert_eq!(parse(&["--pp=native", "a.c"]).pp_native, Some(true));
    assert_eq!(parse(&["--pp", "clang", "a.c"]).pp_native, Some(false));
    // Last wins, like -O.
    assert_eq!(parse(&["--pp=native", "--pp=clang", "a.c"]).pp_native, Some(false));
    assert!(parse_args(&args(&["--pp=bogus", "a.c"])).is_err());
    // Flag beats env: --pp=clang disables even with GLCC_PP=native.
    // (Env itself is not mutated here; use_native_pp falls back to it.)
    assert!(use_native_pp(&parse(&["--pp=native", "a.c"])));
    assert!(!use_native_pp(&parse(&["--pp=clang", "a.c"])));
    // No `--pp=`, no `GLCC_PP`: the native preprocessor.
    assert!(native_pp_default(None));
    assert!(native_pp_default(Some(OsStr::new(""))));
    assert!(native_pp_default(Some(OsStr::new("native"))));
    assert!(!native_pp_default(Some(OsStr::new("clang"))));
    assert!(!native_pp_default(Some(OsStr::new("/usr/bin/clang-22"))));
    // clang-only preprocessor output modes keep the clang path.
    // `-dM` is native now (kbuild's cc-version probes); -CC stays clang-only.
    assert!(pp_flags_native_compatible(&[OsString::from("-dM")]));
    assert!(!pp_flags_native_compatible(&[OsString::from("-CC")]));
    assert!(pp_flags_native_compatible(&[OsString::from("-P")]));
    assert!(pp_flags_native_compatible(&[OsString::from("-Iinc")]));
}

#[test]
fn edg_c_flag_routes_c_inputs_through_edg_c_frontend() {
    // Without the flag, `.c` compiles as C++ under glcpp.
    assert_eq!(parse_cpp(&["a.c"]).inputs[0].lang, Lang::Cpp);
    assert_eq!(parse_cpp(&["a.i"]).inputs[0].lang, Lang::Preprocessed);
    // The flag is position-independent: before or after the file.
    for argv in [["--edg-c", "a.c"], ["a.c", "--edg-c"]] {
        let job = parse_cpp(&argv);
        assert!(job.force_edg_c);
        assert_eq!(job.inputs[0].lang, Lang::EdgC);
    }
    // Preprocessed and `-x c` inputs route through EDG's C mode too.
    assert_eq!(parse_cpp(&["--edg-c", "a.i"]).inputs[0].lang, Lang::EdgC);
    assert_eq!(parse_cpp(&["--edg-c", "-x", "c", "a.o"]).inputs[0].lang, Lang::EdgC);
    // `-x c` without the flag stays on the native pipeline.
    assert_eq!(parse_cpp(&["-x", "c", "a.o"]).inputs[0].lang, Lang::C);
    // C++ inputs are unaffected by the flag.
    assert_eq!(parse_cpp(&["--edg-c", "a.cc"]).inputs[0].lang, Lang::Cpp);
    // glcc cannot honor it: EDG is not linked in.
    assert!(parse_args(&args(&["--edg-c", "a.c"])).is_err());
}

#[test]
fn edg_include_dirs_rejoin_windows_drives_and_trim_crlf() {
    let dirs = include_dirs("C:\\msys64\\mingw64\\include\\c++\\16.2.0\r:D:\\SDK\\include\r");
    assert_eq!(dirs, [r"C:\msys64\mingw64\include\c++\16.2.0", r"D:\SDK\include"]);
    assert_eq!(include_dirs("/usr/include:/usr/local/include"), ["/usr/include", "/usr/local/include"]);
    assert!(include_dirs("\r\n").is_empty());
}

#[cfg(feature = "native")]
#[test]
fn native_extern_globals_stay_undefined() {
    let src = "extern int ext_counter;\nint get(void) { return ext_counter; }\n";
    let (bytes, _) = compile_source(
        src,
        Flavor::C,
        Target::LP64,
        false,
        true,
        OptLevel::None,
        false,
        LangOpts::default(),
        ErrorFormat::Human,
        Backend::Native,
    )
    .expect("compiles");
    let obj = object::File::parse(&*bytes).expect("object parses");
    let sym = obj.symbols().find(|s| s.name() == Ok("ext_counter")).expect("ext_counter symbol");
    assert!(!sym.is_definition(), "a declaration must not define storage");
}

#[cfg(feature = "native")]
#[test]
fn native_emits_exception_handling_metadata() {
    if !Backend::Native.is_enabled() {
        return;
    }
    const MIR: &str = r#"
.extern @__cxa_allocate_exception sig=(i64) -> ptr(void)
.extern @__cxa_throw sig=(ptr(void), ptr(void), ptr(void)) -> void
.extern @__gxx_personality_v0 sig=() -> i32
.dataextern @_ZTIi ty=ptr(void)
.func @thrower sig=(i32) -> void
.params %0:i32
b0:
  %1:ptr(void) = call.ext @__cxa_allocate_exception i64 4
  store %1, %0
  %2:ptr(void) = globaladdr @_ZTIi
  call.ext @__cxa_throw ptr(void) %1, ptr(void) %2, ptr(void) null
  unreachable
.func @catcher sig=(i32) -> i32 personality=@__gxx_personality_v0
.params %0:i32
b0:
  invoke @thrower sig=(i32) -> void, i32 %0 to b1 unwind b2
b1():
  ret -1
b2(%3:ptr(void), %4:i64) .lpad [catch @_ZTIi]:
  %5:i32 = eh.typeid @_ZTIi
  ret %5
"#;
    let module = glcc_mir::parse_module(MIR).expect("EH MIR parses");
    let (bytes, _) = emit_object(module, String::new(), Target::LP64, true, true, false, false, false, OptLevel::None, Backend::Native, false, false, false, 0).expect("native EH emit");
    assert_eq!(&bytes[..4], b"\x7fELF");
    assert!(has_section(&bytes, b".eh_frame"), "missing .eh_frame");
    assert!(has_section(&bytes, b".gcc_except_table"), "missing LSDA section");
    assert!(has_section(&bytes, b".data.rel.local"), "missing DW.ref storage");
    assert!(has_section(&bytes, b".debug_info"), "missing .debug_info with -g");

    // Landpad metadata exists only for x86-64 so far; other native
    // targets must fail loudly instead of emitting a frame the unwinder
    // would misread.
    let module = glcc_mir::parse_module(MIR).expect("EH MIR parses");
    assert!(emit_object(module, String::new(), Target::AARCH64, false, true, false, false, false, OptLevel::None, Backend::Native, false, false, false, 0).is_err());
}

#[cfg(feature = "native")]
#[test]
fn native_ppc64_emits_big_endian_elfv1_descriptors() {
    let src = "long add(long a, long b) { return a + b; }\n";
    let (bytes, _) = compile_source(
        src,
        Flavor::C,
        Target::PPC64,
        false,
        true,
        OptLevel::None,
        false,
        LangOpts::default(),
        ErrorFormat::Human,
        Backend::Native,
    )
    .expect("compiles");
    assert_eq!(&bytes[..4], b"\x7fELF");
    assert_eq!((bytes[4], bytes[5]), (2, 2), "ELF64 big-endian");
    assert_eq!(&bytes[18..20], &[0, 21], "EM_PPC64");
    let e_flags = u32::from_be_bytes(bytes[48..52].try_into().expect("e_flags"));
    assert_eq!(e_flags & 3, 1, "EF_PPC64_ABI selects ELFv1");
    let obj = object::File::parse(&*bytes).expect("object parses");
    assert_eq!(obj.architecture(), object::Architecture::PowerPc64);
    obj.section_by_name(".opd").expect(".opd section");
    let add = obj.symbol_by_name("add").expect("add symbol");
    assert!(add.is_definition(), "add is defined");
    assert!(add.section_index().is_some(), "function symbols carry a section");
}

#[cfg(feature = "native")]
#[test]
fn native_ps3_emits_celloslv2_two_word_descriptors() {
    use object::ObjectSection as _;
    let src = "long add(long a, long b) { return a + b; }\nlong f2(void) { return add(1, 2); }\n";
    let (bytes, _) = compile_source(
        src,
        Flavor::C,
        Target::PS3,
        false,
        true,
        OptLevel::None,
        false,
        LangOpts::default(),
        ErrorFormat::Human,
        Backend::Native,
    )
    .expect("compiles");
    assert_eq!(&bytes[..4], b"\x7fELF");
    assert_eq!((bytes[4], bytes[5]), (2, 2), "ELF64 big-endian");
    assert_eq!(bytes[7], 0x66, "EI_OSABI selects CellOS Lv-2");
    assert_eq!(&bytes[18..20], &[0, 21], "EM_PPC64");
    let e_flags = u32::from_be_bytes(bytes[48..52].try_into().expect("e_flags"));
    assert_eq!(e_flags, 0x0100_0000, "Sony ppu-lv2 e_flags");
    let obj = object::File::parse(&*bytes).expect("object parses");
    assert_eq!(obj.architecture(), object::Architecture::PowerPc64);
    let opd = obj.section_by_name(".opd").expect(".opd section");
    assert_eq!(opd.size(), 16, "two 8-byte PS3 descriptors");
    assert!(obj.section_by_name(".toc").is_some(), ".toc anchor section");
    let add = obj.symbol_by_name("add").expect("add symbol");
    assert!(add.is_definition());
    // Direct calls name the local-entry code symbol, not the
    // descriptor (the Sony linker does not retarget through .opd).
    assert!(obj.symbol_by_name(".f2").is_some(), "local-entry code symbol");
    let rela_opd = obj.section_by_name(".rela.opd").expect(".rela.opd");
    assert!(rela_opd.size() > 0, "descriptor relocations present");
}

#[cfg(feature = "cranelift")]
#[test]
fn file_scope_asm_becomes_assembler_text() {
    let src = "asm(\".globl x\\nx:\\n  ret\\n\");\nint f(void){return 0;}\n";
    let (bytes, asm_text) = compile_source(
        src,
        Flavor::C,
        Target::LP64,
        false,
        true,
        OptLevel::None,
        false,
        LangOpts::default(),
        ErrorFormat::Human,
        Backend::Cranelift,
    )
    .expect("compiles");
    assert!(!bytes.is_empty());
    assert_eq!(asm_text, ".globl x\nx:\n  ret\n\n");
}

#[cfg(feature = "cranelift")]
#[test]
fn inline_asm_wrappers_become_assembler_text() {
    let src = "int f(int x){ __asm__(\"addl $1, %0\" : \"+r\"(x)); return x; }\n\
               int g(int x){ __asm__(\"addl $1, %0\" : \"+r\"(x)); return x; }\n";
    let (bytes, asm_text) = compile_source(
        src,
        Flavor::C,
        Target::LP64,
        false,
        true,
        OptLevel::None,
        false,
        LangOpts::default(),
        ErrorFormat::Human,
        Backend::Cranelift,
    )
    .expect("compiles");
    assert!(!bytes.is_empty());
    assert!(asm_text.contains("addl $1, %eax"), "{asm_text}");
    // Identical blocks share one content-addressed wrapper.
    assert_eq!(asm_text.matches(".weak __glcc_asm_").count(), 1, "{asm_text}");
}

#[cfg(feature = "native")]
#[test]
fn native_divide_sign_extends_narrow_operands() {
    let src = "int d10(int x) { return x / 10; }\nlong ds(short x) { return (long)x / 3; }\n";
    let (mir, _) = lower_source_to_mir(
        src,
        Flavor::C,
        Target::LP64,
        OptLevel::None,
        false,
        LangOpts::default(),
        ErrorFormat::Human,
        Backend::Native,
        false,
        false,
    )
    .expect("lower");
    let out = glcc_codegen::emit_module(&mir, glcc_codegen::Arch::X86_64).expect("emit");
    // A 32-bit dividend divides at 32 bits (`cdq` sign-extends EAX
    // into EDX, so no movsxd is needed); a sub-32 dividend widened
    // to a 64-bit divide is canonicalized with a full-width movsx
    // first (a 32-bit sign-extend would leave the upper half zero
    // and cqo would consume it).
    assert!(out.asm.contains("cdq"), "{}", out.asm);
    assert!(out.asm.contains("movsx16"), "{}", out.asm);
    assert!(out.asm.contains("div.s"), "{}", out.asm);
}

#[cfg(feature = "cranelift")]
#[test]
fn asm_goto_wrapper_returns_a_selector() {
    let src = "int f(int x){ asm volatile goto(\"testl %0, %0; jnz %l[lab]\" : : \"r\"(x) : : lab); return 1; lab: return 2; }\n";
    let (bytes, asm_text) = compile_source(
        src,
        Flavor::C,
        Target::LP64,
        false,
        true,
        OptLevel::None,
        false,
        LangOpts::default(),
        ErrorFormat::Human,
        Backend::Cranelift,
    )
    .expect("compiles");
    assert!(!bytes.is_empty());
    assert!(asm_text.contains("jnz .Lasm"), "{asm_text}");
    assert!(asm_text.contains("movq $1,"), "{asm_text}");
}

#[test]
fn raw_asm_goes_to_the_assembler() {
    if std::env::var_os("GLCC_AS").is_some() {
        return; // the environment picks the program; nothing stable to assert
    }
    let job = parse(&["-Wa,-adhln,-k", "a.s"]);
    let (prog, args) = assemble_cmd(&job, OsStr::new("a.s"), Path::new("a.o"));
    let args: Vec<String> = args.iter().map(|a| a.to_string_lossy().into_owned()).collect();
    if tool_available("as") {
        assert_eq!(prog, "as");
        assert_eq!(args, ["-adhln", "-k", "-o", "a.o", "a.s"]);
    } else {
        assert_eq!(prog, link_driver(&job.target));
        assert_eq!(args, ["-c", "-Wa,-adhln,-k", "-o", "a.o", "a.s"]);
    }
}

#[test]
fn preprocessed_asm_stays_on_the_link_driver() {
    let job = parse(&["a.S"]);
    let (prog, args) = assemble_cmd(&job, OsStr::new("a.S"), Path::new("a.o"));
    assert_eq!(prog, link_driver(&job.target));
    let args: Vec<String> = args.iter().map(|a| a.to_string_lossy().into_owned()).collect();
    assert_eq!(args, ["-c", "-o", "a.o", "a.S"]);
}

#[test]
fn link_mode_flags() {
    let job = parse(&["-shared", "-fPIC", "a.c", "-o", "lib.so"]);
    assert!(job.shared);
    assert_eq!(order_kind(&job), ["flag:-shared", "in:a.c"]);
    let job = parse(&["a.c", "-static", "-pthread", "-s"]);
    assert_eq!(order_kind(&job), ["in:a.c", "flag:-static", "flag:-pthread", "flag:-s"]);
    let job = parse(&["-Xlinker", "--no-as-needed", "-lfoo", "a.c"]);
    assert_eq!(order_kind(&job), ["flag:-Xlinker", "flag:--no-as-needed", "flag:-lfoo", "in:a.c"]);
    let job = parse(&["-fuse-ld=lld", "a.c"]);
    assert_eq!(job.use_ld.as_deref(), Some(OsStr::new("lld")));
}

#[test]
fn artifact_detection() {
    let made = |extra: &[&str]| {
        let mut v = vec!["a.c"];
        v.extend(extra);
        parse(&v)
    };
    assert_eq!(decide_artifact(&made(&[])).unwrap(), Artifact::Executable);
    assert_eq!(decide_artifact(&made(&["-o", "prog"])).unwrap(), Artifact::Executable);
    assert_eq!(decide_artifact(&made(&["-o", "lib.a"])).unwrap(), Artifact::Archive);
    assert_eq!(decide_artifact(&made(&["-o", "lib.so"])).unwrap(), Artifact::Shared);
    assert_eq!(decide_artifact(&made(&["-o", "lib.so.1"])).unwrap(), Artifact::Shared);
    assert_eq!(decide_artifact(&made(&["-shared"])).unwrap(), Artifact::Shared);
    assert!(decide_artifact(&made(&["-shared", "-o", "x.a"])).is_err());
    let mut reloc = made(&["-r"]);
    reloc.output = Some(OsString::from("part.o"));
    assert_eq!(decide_artifact(&reloc).unwrap(), Artifact::Relocatable);
}

#[test]
fn compile_output_naming() {
    let job = parse(&["-c", "foo.c", "-o", "bar.o"]);
    assert_eq!(compile_outputs(&job).unwrap(), [PathBuf::from("bar.o")]);
    // Directory components are dropped: `sub/b.c` becomes `b.o`.
    let job = parse(&["-c", "a.c", "sub/b.c"]);
    assert_eq!(compile_outputs(&job).unwrap(), [PathBuf::from("a.o"), PathBuf::from("b.o")]);
    // -o with several inputs is a gcc-style error.
    assert!(compile_outputs(&parse(&["-c", "a.c", "b.c", "-o", "x.o"])).is_err());
}

#[test]
fn dep_options() {
    let job = parse(&["-M", "-MF", "foo.d", "-MT", "foo.o", "-MP", "-MG", "a.c"]);
    assert_eq!(job.action, Action::Deps);
    assert!(!job.deps_sys_excluded);
    assert_eq!(job.dep_file.as_deref(), Some(OsStr::new("foo.d")));
    assert_eq!(job.dep_target.as_deref(), Some(OsStr::new("foo.o")));
    assert!(job.dep_phony);
    assert_eq!(job.dep_extra, ["-MG"]);
    let job = parse(&["-MM", "a.c"]);
    assert!(job.deps_sys_excluded);
    let job = parse(&["-Wp,-MD,foo.d", "a.c"]);
    assert_eq!(job.depgen, Some(false));
    assert_eq!(job.dep_file.as_deref(), Some(OsStr::new("foo.d")));
    let job = parse(&["-Wp,-MMD,foo.d", "a.c"]);
    assert_eq!(job.depgen, Some(true));
}

#[test]
fn response_file_splitting() {
    assert_eq!(split_response("-c 'a b.c' -DFOO=\"a b\"\n-o\tout"), ["-c", "a b.c", "-DFOO=a b", "-o", "out"]);
    assert_eq!(split_response("a\\ b c"), ["a b", "c"]);
}

#[test]
fn response_file_expansion() {
    use std::collections::HashMap;
    let mut files = HashMap::new();
    files.insert(PathBuf::from("args.rsp"), "-O2 @more.rsp -o out".to_string());
    files.insert(PathBuf::from("more.rsp"), "a.c".to_string());
    files.insert(PathBuf::from("loop.rsp"), "@loop.rsp".to_string());
    let read = |p: &Path| files.get(p).cloned().ok_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, "nope"));
    let out = expand_response_files(args(&["@args.rsp", "b.c"]), &read).unwrap();
    assert_eq!(out, args(&["-O2", "a.c", "-o", "out", "b.c"]));
    assert!(expand_response_files(args(&["@loop.rsp"]), &read).is_err());
    assert!(expand_response_files(args(&["@missing.rsp"]), &read).is_err());
}

#[test]
fn runtime_candidates_prefer_home_over_system() {
    let cands = glcc_runtime_candidates("glccrt.o");
    let last = cands.last().unwrap();
    assert_eq!(last, &PathBuf::from("/usr/lib/glcc/glccrt.o"));
    if home_dir().is_some() {
        assert!(cands.iter().any(|p| p.ends_with(".local/lib/glcc/glccrt.o")));
    }
    let win = glcc_runtime_candidates("glccrt-win64.lib");
    assert_eq!(win.last().unwrap(), &PathBuf::from("/usr/lib/glcc/glccrt-win64.lib"));
    assert!(win.iter().any(|p| p.ends_with(".local/lib/glcc/glccrt-win64.lib")));
}

#[test]
fn staged_tgmath_is_first_in_the_include_search() {
    let dir = find_glcc_include_dir().expect("build script stages include/tgmath.h");
    assert!(dir.join("tgmath.h").is_file());
}

#[test]
fn runtime_suppressed_by_nostdlib_or_nostartfiles() {
    assert!(wants_glcc_runtime(&parse(&["a.c"])));
    assert!(!wants_glcc_runtime(&parse(&["a.c", "-nostdlib"])));
    assert!(!wants_glcc_runtime(&parse(&["a.c", "-nostartfiles"])));
    // -nodefaultlibs still wants the runtime (startup files stay).
    assert!(wants_glcc_runtime(&parse(&["a.c", "-nodefaultlibs"])));
}

#[test]
fn link_command_places_runtime_first() {
    let job = parse(&["a.c", "-lfoo"]);
    let mut expect: Vec<String> = job.target_args().iter().map(|a| a.to_string_lossy().into_owned()).collect();
    expect.extend(["-o", "a.out", "/r/glccrt.o"].map(String::from));
    if quad_runtime_needs_libm(job.target.arch) {
        expect.push("-lm".into());
    }
    expect.extend(["a.o", "-lfoo"].map(String::from));
    if !quad_runtime_needs_libm(job.target.arch) && job.target.os == glcc_frontend::target::Os::Linux {
        expect.push("-lm".into());
    }
    let (_, with) = link_command(&job, &|_| OsString::from("a.o"), OsStr::new("a.out"), false, Some(OsStr::new("/r/glccrt.o")), &[]);
    let s: Vec<String> = with.iter().map(|a| a.to_string_lossy().into_owned()).collect();
    assert_eq!(s, expect);

    let (_, without) = link_command(&job, &|_| OsString::from("a.o"), OsStr::new("a.out"), false, None, &[]);
    let s: Vec<String> = without.iter().map(|a| a.to_string_lossy().into_owned()).collect();
    let mut expect: Vec<String> = job.target_args().iter().map(|a| a.to_string_lossy().into_owned()).collect();
    expect.extend(["-o", "a.out", "a.o", "-lfoo"].map(String::from));
    assert_eq!(s, expect);
}

/// The mingw runtime is an archive, which the linker scans in order:
/// it has to follow the objects that call into it, not precede them.
#[test]
fn link_command_places_runtime_archive_after_objects() {
    let job = parse(&["--target=x86_64-pc-windows-gnu", "a.c"]);
    let (_, args) = link_command(&job, &|_| OsString::from("a.o"), OsStr::new("a.exe"), false, Some(OsStr::new("/r/glccrt-mingw.a")), &[]);
    let s: Vec<String> = args.iter().map(|a| a.to_string_lossy().into_owned()).collect();
    assert_eq!(s, ["-o", "a.exe", "a.o", "/r/glccrt-mingw.a"]);
}

/// AArch64 and RISC-V quad trampolines branch to libm's `sqrtl`
/// and get a `-lm` right after the runtime; other Linux targets
/// get one at the end of the link line.
#[test]
fn link_command_adds_libm_for_quad_runtime() {
    for target in ["aarch64-unknown-linux-gnu", "riscv64gc-unknown-linux-gnu"] {
        let job = parse(&["--target", target, "a.c"]);
        let (_, args) = link_command(&job, &|_| OsString::from("a.o"), OsStr::new("a.out"), false, Some(OsStr::new("/r/glccrt.o")), &[]);
        let s: Vec<String> = args.iter().map(|a| a.to_string_lossy().into_owned()).collect();
        let rt = s.iter().position(|a| a == "/r/glccrt.o").expect("runtime in link line");
        assert_eq!(&s[rt + 1], "-lm", "{target} link line: {s:?}");
    }

    let job = parse(&["--target", "x86_64-unknown-linux-gnu", "a.c"]);
    let (_, args) = link_command(&job, &|_| OsString::from("a.o"), OsStr::new("a.out"), false, Some(OsStr::new("/r/glccrt.o")), &[]);
    let s: Vec<String> = args.iter().map(|a| a.to_string_lossy().into_owned()).collect();
    assert_eq!(s.last().map(String::as_str), Some("-lm"), "x86-64 link line: {s:?}");
}

/// The mingw link runs through the triple-named cross gcc driver,
/// which is its own target: no `--target=` forwarding (GCC has no
/// such flag) and no mold (ELF-only).
#[test]
fn mingw_link_drives_the_cross_gcc() {
    let job = parse(&["--target=x86_64-pc-windows-gnu", "a.c"]);
    assert!(link_driver_implies_target(&job.target));
    // The driver may be a bare name or the discovered install's absolute
    // path; only the tool's own name is fixed.
    let driver_stem = |s: &std::ffi::OsStr| Path::new(s).file_stem().map(|stem| stem.to_string_lossy().into_owned());
    assert_eq!(driver_stem(&link_driver(&job.target)).as_deref(), Some("x86_64-w64-mingw32-gcc"));
    let (prog, args) = link_command(&job, &|_| OsString::from("a.o"), OsStr::new("hello.exe"), false, None, &[]);
    assert_eq!(driver_stem(&prog).as_deref(), Some("x86_64-w64-mingw32-gcc"));
    let s: Vec<String> = args.iter().map(|a| a.to_string_lossy().into_owned()).collect();
    assert_eq!(s, ["-o", "hello.exe", "a.o"]);
    // GLCC_CC still overrides, and forwards nothing target-ish.
    // (The environment-sensitive override itself is exercised by
    // the link_driver call above through its absence.)
}

/// mingw's gcc specs already supply libgcc/mingw runtime/pthread and the
/// CRT supplies libm, so the C++ flavor names only the C++ runtime. An
/// explicit `-lgcc_s` would force the shared libgcc and defeat
/// `-static`/`-static-libgcc` (g++'s spec does add it; gcc's does not).
#[test]
fn mingw_cpp_links_only_the_cpp_runtime() {
    let job = parse_cpp(&["--target=x86_64-pc-windows-gnu", "a.cpp"]);
    assert_eq!(job.link_libs, vec![OsString::from("-lstdc++")]);
    let native = parse_cpp(&["--target=x86_64-unknown-linux-gnu", "a.cpp"]);
    assert!(
        native.link_libs.iter().any(|lib| lib == "-lgcc_s"),
        "native C++ keeps g++'s library set: {:?}",
        native.link_libs
    );
}

/// `-mwindows`/`-mconsole` select the PE subsystem and the GUI import
/// libraries through the link driver's specs, so they must reach it
/// instead of being swallowed with the machine flags.
#[test]
fn mingw_subsystem_flags_reach_the_link_driver() {
    let job = parse_cpp(&["--target=x86_64-pc-windows-gnu", "-mwindows", "a.cpp"]);
    let (_, args) = link_command(&job, &|_| OsString::from("a.o"), OsStr::new("a.exe"), false, None, &[]);
    assert!(args.iter().any(|a| a == OsStr::new("-mwindows")), "{args:?}");
    let console = parse_cpp(&["--target=x86_64-pc-windows-gnu", "-mconsole", "a.cpp"]);
    let (_, args) = link_command(&console, &|_| OsString::from("a.o"), OsStr::new("a.exe"), false, None, &[]);
    assert!(args.iter().any(|a| a == OsStr::new("-mconsole")), "{args:?}");
    // The fixed LP64 machine flags are still ignored.
    let machine = parse_cpp(&["--target=x86_64-pc-windows-gnu", "-m64", "-mavx", "a.cpp"]);
    let (_, args) = link_command(&machine, &|_| OsString::from("a.o"), OsStr::new("a.exe"), false, None, &[]);
    assert!(!args.iter().any(|a| a == OsStr::new("-m64") || a == OsStr::new("-mavx")), "{args:?}");
}

/// The MSVC link path spells gcc-shaped flags in `link.exe` terms:
/// `-lfoo` names `foo.lib`, `-Ldir` adds a search path, `-e`/`-u`
/// pairs become `/entry:`/`/include:`, and gcc-only flags drop out.
#[test]
fn msvc_link_command_translates_gcc_flags() {
    let job = parse(&["--target=x86_64-pc-windows-msvc", "pre.obj", "-lm", "-lfoo", "-Ldir", "-e", "winstart", "-o", "x.exe"]);
    let (prog, args) = msvc_link_command_with(&job, &|_| OsString::from("a.obj"), OsStr::new("x.exe"), &[], OsString::from("link.exe"), &[]);
    assert_eq!(prog, OsString::from("link.exe"));
    let s: Vec<String> = args.iter().map(|a| a.to_string_lossy().into_owned()).collect();
    assert_eq!(
        s,
        [
            "/nologo",
            "/out:x.exe",
            "/subsystem:console",
            "pre.obj",
            "foo.lib",
            "/libpath:dir",
            "/entry:winstart",
            "libcmt.lib",
            "kernel32.lib",
            "user32.lib"
        ]
    );
}

/// `-shared` renames the artifact and the subsystem; `-nostdlib`
/// drops the CRT defaults like it drops the gcc-side runtime.
#[test]
fn msvc_link_command_subsystem_and_defaults() {
    let job = parse(&["--target=x86_64-pc-windows-msvc", "-shared", "a.c"]);
    let (_, args) = msvc_link_command_with(&job, &|_| OsString::from("a.obj"), OsStr::new("a.dll"), &[], OsString::from("link.exe"), &[]);
    let s: Vec<String> = args.iter().map(|a| a.to_string_lossy().into_owned()).collect();
    assert_eq!(
        s,
        ["/nologo", "/dll", "/out:a.dll", "/subsystem:windows", "a.obj", "libcmt.lib", "kernel32.lib", "user32.lib"]
    );
    let bare = parse(&["--target=x86_64-pc-windows-msvc", "-nostdlib", "a.c"]);
    let (_, args) = msvc_link_command_with(&bare, &|_| OsString::from("a.obj"), OsStr::new("a.exe"), &[], OsString::from("link.exe"), &[]);
    assert!(!args.iter().any(|a| a == OsStr::new("libcmt.lib")));
}

/// `-mwindows` selects the GUI subsystem for `link.exe` too, and the
/// gcc-only spelling is not passed through.
#[test]
fn msvc_gui_flag_selects_the_windows_subsystem() {
    let job = parse(&["--target=x86_64-pc-windows-msvc", "-mwindows", "a.c"]);
    let (_, args) = msvc_link_command_with(&job, &|_| OsString::from("a.obj"), OsStr::new("a.exe"), &[], OsString::from("link.exe"), &[]);
    let s: Vec<String> = args.iter().map(|a| a.to_string_lossy().into_owned()).collect();
    assert!(s.contains(&"/subsystem:windows".to_string()), "{s:?}");
    assert!(!s.contains(&"-mwindows".to_string()), "{s:?}");
}

#[test]
fn async_flag_defaults_off_and_parses() {
    assert!(!parse(&["a.c"]).async_enabled);
    assert!(parse(&["-fglcc-async", "a.c"]).async_enabled);
}

/// A coroutine compiles into a start/resume pair: the original
/// symbol allocates the frame, `<name>$resume` polls it.
#[cfg(feature = "cranelift")]
#[test]
fn async_functions_split_into_start_and_resume() {
    let src = "\
__attribute__((async)) int add1(int x) { return x + 1; }
int main(void) { add1(1); return 0; }
";
    let bytes = compile_source(
        src,
        Flavor::C,
        Target::LP64,
        true,
        true,
        OptLevel::None,
        true,
        LangOpts::default(),
        ErrorFormat::Human,
        Backend::Cranelift,
    )
    .expect("compiles")
    .0;
    assert!(has_section(&bytes, b"add1$resume"), "resume symbol");
    assert!(has_section(&bytes, b"__glcc_frame_alloc"), "frame hook");
}

/// Awaiting copies the child result out and frees the child frame.
#[cfg(feature = "cranelift")]
#[test]
fn awaiting_coroutines_free_child_frames() {
    let src = "\
__attribute__((async)) int add1(int x) { return x + 1; }
__attribute__((async)) int twice(int x) { return __builtin_await(add1(x)) * 2; }
int main(void) { return 0; }
";
    let bytes = compile_source(
        src,
        Flavor::C,
        Target::LP64,
        true,
        true,
        OptLevel::None,
        true,
        LangOpts::default(),
        ErrorFormat::Human,
        Backend::Cranelift,
    )
    .expect("compiles")
    .0;
    assert!(has_section(&bytes, b"twice$resume"), "resume symbol");
    assert!(has_section(&bytes, b"__glcc_frame_free"), "free hook");
}

/// The optimizer runs after the split; starts may inline into their
/// callers, resumes never do.
#[cfg(feature = "cranelift")]
#[test]
fn coroutines_survive_the_optimizer() {
    let src = "\
__attribute__((async)) int add1(int x) { return x + 1; }
__attribute__((async)) int twice(int x) { return __builtin_await(add1(x)) * 2; }
int main(void) { _Future(int) f = twice(20); (void)f; return 0; }
";
    let bytes = compile_source(
        src,
        Flavor::C,
        Target::LP64,
        true,
        true,
        OptLevel::Speed,
        true,
        LangOpts::default(),
        ErrorFormat::Human,
        Backend::Cranelift,
    )
    .expect("compiles")
    .0;
    assert!(has_section(&bytes, b"twice$resume"), "resume symbol");
}

/// Without `-fglcc-async` the attribute is ignored, so no split
/// occurs and the function stays an ordinary one.
#[cfg(feature = "cranelift")]
#[test]
fn async_extension_off_by_default() {
    let src = "\
__attribute__((async)) int add1(int x) { return x + 1; }
int main(void) { return add1(1); }
";
    let bytes = compile_source(
        src,
        Flavor::C,
        Target::LP64,
        true,
        true,
        OptLevel::None,
        false,
        LangOpts::default(),
        ErrorFormat::Human,
        Backend::Cranelift,
    )
    .expect("compiles")
    .0;
    assert!(!has_section(&bytes, b"$resume"), "no split without the flag");
}
#[test]
fn integrated_as_flag() {
    assert!(!parse(&["a.c"]).integrated_as);
    assert!(parse(&["-fintegrated-as", "a.c"]).integrated_as);
    assert!(parse(&["-integrated-as", "a.c"]).integrated_as);
    assert!(parse(&["-fintegrated-as", "-fno-integrated-as", "a.c"]).integrated_as.eq(&false));
}

#[test]
fn integrated_as_ppc64_assembles_s() {
    let dir = std::env::temp_dir().join(format!("glcc-ia-ppc64-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let s = dir.join("ia.s");
    std::fs::write(&s, ".text\n.globl f\nf:\taddi 3,4,5\n\tblr\n").unwrap();
    let obj = dir.join("ia.o");
    let out = assemble_in_process(s.as_os_str(), &obj, Target::PPC64, false);
    assert!(out.is_ok(), "{out:?}");
    let bytes = std::fs::read(&obj).unwrap();
    assert_eq!(&bytes[..4], &[0x7f, b'E', b'L', b'F']);
    let file = object::File::parse(&*bytes).unwrap();
    assert_eq!(file.architecture(), object::Architecture::PowerPc64);
    // The PS3 target assembles through the same encoder with its
    // own ELF identity.
    let obj3 = dir.join("ia3.o");
    let out3 = assemble_in_process(s.as_os_str(), &obj3, Target::PS3, false);
    assert!(out3.is_ok(), "{out3:?}");
    let bytes3 = std::fs::read(&obj3).unwrap();
    assert_eq!(bytes3[7], 0x66, "EI_OSABI for CellOS Lv-2");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn integrated_as_assembles_s_and_generated_text() {
    // Raw .s through the in-process assembler (the file is GAS syntax).
    let dir = std::env::temp_dir().join(format!("glcc-ia-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let s = dir.join("ia.s");
    std::fs::write(
        &s,
        ".text\n.globl f\n.weak __glcc_asm_wrapper\n__glcc_asm_wrapper: ret\nf: mov $60, %rax\nmov $5, %rdi\nsyscall\n",
    )
    .unwrap();
    let obj = dir.join("ia.o");
    let out = assemble_in_process(s.as_os_str(), &obj, Target::X86_64, false);
    assert!(out.is_ok(), "{out:?}");
    let bytes = std::fs::read(&obj).unwrap();
    assert_eq!(&bytes[..4], &[0x7f, b'E', b'L', b'F',]);
    // The symbol table must carry through: a .weak definition (the shape
    // glcc's inline-asm wrappers take) has to come out defined and weak,
    // not undefined, or the link fails.
    let file = object::File::parse(&*bytes).unwrap();
    let f = file
        .symbols()
        .find(|s| s.name() == Ok("__glcc_asm_wrapper"))
        .expect("weak wrapper missing from symbol table");
    assert!(f.is_weak() && f.is_definition());
    std::fs::remove_dir_all(&dir).ok();
}
