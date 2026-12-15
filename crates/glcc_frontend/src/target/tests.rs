use super::*;

#[test]
fn rust_triples_parse() {
    assert_eq!(Target::from_rust_triple("x86_64-unknown-linux-gnu"), Some(Target::X86_64));
    assert_eq!(Target::from_rust_triple("aarch64-unknown-linux-gnu"), Some(Target::AARCH64));
    assert_eq!(Target::from_rust_triple("riscv64gc-unknown-linux-gnu"), Some(Target::RISCV64));
    assert_eq!(Target::from_rust_triple("powerpc64-unknown-linux-gnu"), Some(Target::PPC64));
    assert_eq!(Target::from_rust_triple("x86_64-pc-windows-msvc"), Some(Target::WINDOWS_X86_64));
    assert_eq!(Target::from_rust_triple("x86_64-pc-windows-gnu"), Some(Target::WINDOWS_X86_64_GNU));
    for t in Target::SUPPORTED {
        assert_eq!(Target::from_rust_triple(t.rust_triple()), Some(*t), "{}", t.rust_triple());
    }
}

#[test]
fn non_rust_triple_spellings_rejected() {
    // Short names, aliases, clang/binutils spellings, case variants,
    // and Rust triples with no glcc target are all rejected.
    for name in [
        "x86_64",
        "aarch64",
        "riscv64",
        "ppc64",
        "ppc64le",
        "arm64",
        "amd64",
        "x64",
        "x86_64-linux-gnu",
        "aarch64-linux-gnu",
        "riscv64-linux-gnu",
        "powerpc64-linux-gnu",
        "riscv64-unknown-linux-gnu",
        "x86_64-w64-mingw32",
        "x86_64-windows",
        "x86_64-windows-gnu",
        "X86_64-UNKNOWN-LINUX-GNU",
        "x86_64-unknown-linux-musl",
        "aarch64-apple-darwin",
        "mips64-unknown-linux-gnu",
        "mips",
        "",
    ] {
        assert_eq!(Target::from_rust_triple(name), None, "{name:?}");
    }
}

#[test]
fn lp64_sizes_agree_across_targets() {
    // Verified against `clang -E -dM` (`__SIZEOF_*__`) for all three
    // triples: every integer and pointer size matches.
    for t in [Target::X86_64, Target::AARCH64, Target::RISCV64] {
        assert_eq!((t.int_size, t.int_align), (4, 4));
        assert_eq!((t.long_size, t.long_align), (8, 8));
        assert_eq!((t.pointer_size, t.pointer_align), (8, 8));
        assert_eq!((t.long_double_size, t.long_double_align), (16, 16));
        assert!(t.little_endian);
    }
}

#[test]
fn ppc64_is_big_endian_elfv1_shape() {
    let t = Target::PPC64;
    assert_eq!((t.int_size, t.int_align), (4, 4));
    assert_eq!((t.long_size, t.long_align), (8, 8));
    assert_eq!((t.pointer_size, t.pointer_align), (8, 8));
    assert_eq!((t.long_double_size, t.long_double_align), (16, 16));
    assert!(!t.little_endian);
    // Old-style variadic list: one pointer.
    assert_eq!((t.va_list_size, t.va_list_align), (8, 8));
    assert_eq!((t.wchar_size, t.wchar_signed), (4, true));
    assert!(!t.char_signed);
    assert_eq!(t.rust_triple(), "powerpc64-unknown-linux-gnu");
    assert_eq!(t.triple(), "powerpc64-linux-gnu");
}

#[test]
fn ps3_is_ilp32_on_64bit_registers() {
    // Verified against Sony `ppu-lv2-gcc -dM`/`sizeof` probes (SDK
    // 470): `__POINTER_32BIT__`, `__LP32__`, `__CHAR_SIGNED__`,
    // `__WCHAR_TYPE__` unsigned short, `long double` == double.
    let t = Target::PS3;
    assert_eq!(t.os, Os::Ps3);
    assert_eq!((t.int_size, t.int_align), (4, 4));
    assert_eq!((t.long_size, t.long_align), (4, 4));
    assert_eq!((t.pointer_size, t.pointer_align), (4, 4));
    assert_eq!((t.long_long_size, t.long_long_align), (8, 8));
    assert_eq!((t.long_double_size, t.long_double_align), (8, 8));
    assert_eq!(t.long_double, LongDoubleKind::F64);
    assert!(!t.little_endian);
    assert!((t.char_signed, t.wchar_size, t.wchar_signed) == (true, 2, false));
    assert_eq!((t.va_list_size, t.va_list_align), (4, 4));
    assert_eq!(t.rust_triple(), "powerpc64-unknown-ps3");
    assert_eq!(t.triple(), "powerpc64-ps3-elf");
    assert_eq!(Target::from_rust_triple("powerpc64-unknown-ps3"), Some(t));
    assert_eq!(t.size_type(), crate::parse::Ty::UnsignedLong);
    assert_eq!(t.ptrdiff_type(), crate::parse::Ty::Long);
}

#[test]
fn xenon_is_ilp32_on_64bit_registers() {
    // Verified against XDK `cl.exe` (16.00, `/MACHINE:PPCBE`) probes:
    // 4-byte `long`/pointers/`size_t`, signed plain `char`, 2-byte
    // unsigned `wchar_t`, `long double` == double, `char *` va_list.
    let t = Target::XENON;
    assert_eq!(t.os, Os::Xenon);
    assert_eq!((t.int_size, t.int_align), (4, 4));
    assert_eq!((t.long_size, t.long_align), (4, 4));
    assert_eq!((t.pointer_size, t.pointer_align), (4, 4));
    assert_eq!((t.long_long_size, t.long_long_align), (8, 8));
    assert_eq!((t.long_double_size, t.long_double_align), (8, 8));
    assert_eq!(t.long_double, LongDoubleKind::F64);
    assert!(!t.little_endian);
    assert!((t.char_signed, t.wchar_size, t.wchar_signed) == (true, 2, false));
    assert_eq!((t.va_list_size, t.va_list_align), (4, 4));
    assert_eq!(t.rust_triple(), "powerpc64-unknown-xenon");
    assert_eq!(Target::from_rust_triple("powerpc64-unknown-xenon"), Some(t));
    assert_eq!(t.size_type(), crate::parse::Ty::UnsignedLong);
    assert_eq!(t.ptrdiff_type(), crate::parse::Ty::Long);
    assert!(Target::SUPPORTED.contains(&t));
}

#[test]
fn char_signedness_matches_clang() {
    // `(char)-1 < 0` holds only on x86-64; the other targets
    // define `__CHAR_UNSIGNED__`.
    const { assert!(Target::X86_64.char_signed) };
    const { assert!(!Target::AARCH64.char_signed) };
    const { assert!(!Target::RISCV64.char_signed) };
    const { assert!(!Target::PPC64.char_signed) };
}

#[test]
fn long_double_kinds_match_clang() {
    // `__LDBL_MANT_DIG__` is 64 (extended) on x86-64, 113 (quad)
    // on the other two.
    assert_eq!(Target::X86_64.long_double, LongDoubleKind::F80);
    assert_eq!(Target::AARCH64.long_double, LongDoubleKind::F128);
    assert_eq!(Target::RISCV64.long_double, LongDoubleKind::F128);
    // PPC64's IBM double-double has the same 16-byte footprint; the
    // frontend models it as F128 and the backend rejects its arithmetic.
    assert_eq!(Target::PPC64.long_double, LongDoubleKind::F128);
}

#[test]
fn va_list_shapes_match_clang() {
    // `sizeof(__builtin_va_list)` under clang for each triple.
    assert_eq!(Target::X86_64.va_list_size, 24);
    assert_eq!(Target::AARCH64.va_list_size, 32);
    assert_eq!(Target::RISCV64.va_list_size, 8);
    // ELFv1 big-endian: `va_list` is a single `char *`.
    assert_eq!(Target::PPC64.va_list_size, 8);
}

#[test]
fn triples_are_linux_gnu() {
    assert_eq!(Target::X86_64.triple(), "x86_64-linux-gnu");
    assert_eq!(Target::AARCH64.triple(), "aarch64-linux-gnu");
    assert_eq!(Target::RISCV64.triple(), "riscv64-linux-gnu");
    assert_eq!(Target::PPC64.triple(), "powerpc64-linux-gnu");
}

#[test]
fn windows_target_is_llp64() {
    // Verified with `clang --target=x86_64-pc-windows-msvc -dM`.
    let t = Target::WINDOWS_X86_64;
    assert_eq!((t.int_size, t.int_align), (4, 4));
    assert_eq!((t.long_size, t.long_align), (4, 4));
    assert_eq!((t.long_long_size, t.long_long_align), (8, 8));
    assert_eq!((t.pointer_size, t.pointer_align), (8, 8));
    assert_eq!((t.long_double_size, t.long_double_align), (8, 8));
    assert_eq!(t.long_double, LongDoubleKind::F64);
    assert!(t.char_signed);
    assert_eq!((t.wchar_size, t.wchar_signed), (2, false));
    assert_eq!(t.wchar().ty(), crate::parse::Ty::UnsignedShort);
    assert_eq!((t.va_list_size, t.va_list_align), (8, 8));
    assert!(t.little_endian);
}

#[test]
fn wchar_shapes_match_clang() {
    // `__SIZEOF_WCHAR_T__`/`__WCHAR_TYPE__` per triple.
    assert_eq!(Target::X86_64.wchar(), WChar { size: 4, signed: true });
    assert_eq!(Target::AARCH64.wchar(), WChar { size: 4, signed: false });
    assert_eq!(Target::RISCV64.wchar(), WChar { size: 4, signed: true });
    assert_eq!(Target::X86_64.wchar().ty(), crate::parse::Ty::Int);
    assert_eq!(Target::AARCH64.wchar().ty(), crate::parse::Ty::UnsignedInt);
}

#[test]
fn windows_target_name_triple_and_size_type() {
    let t = Target::WINDOWS_X86_64;
    assert_eq!(t.rust_triple(), "x86_64-pc-windows-msvc");
    assert_eq!(t.triple(), "x86_64-pc-windows-msvc");
    assert_eq!(t.size_type(), crate::parse::Ty::UnsignedLongLong);
    assert_eq!(Target::X86_64.size_type(), crate::parse::Ty::UnsignedLong);
    assert_eq!(Target::from_rust_triple("x86_64-pc-windows-msvc"), Some(t));
}

#[test]
fn windows_gnu_flavor_matches_mingw() {
    // Same LLP64 data model as the MSVC flavor; only the toolchain
    // env and the triple spellings differ. Verified against
    // `x86_64-w64-mingw32-gcc -dM` (`__SIZEOF_LONG__` 4 and friends).
    let t = Target::WINDOWS_X86_64_GNU;
    assert_eq!(t.os, Os::Windows);
    assert_eq!(t.env, Env::Gnu);
    assert_eq!(t.long_size, 4);
    // Rust spelling for --target, binutils spelling for cross tools,
    // and the data-model-free isa triple for Cranelift.
    assert_eq!(t.rust_triple(), "x86_64-pc-windows-gnu");
    assert_eq!(t.triple(), "x86_64-w64-mingw32");
    assert_eq!(t.isa_triple(), "x86_64-pc-windows-gnu");
    assert_eq!(Target::from_rust_triple("x86_64-pc-windows-gnu"), Some(t));
    assert_eq!(t.size_type(), Target::WINDOWS_X86_64.size_type());
}

#[test]
fn wasm32_is_ilp32() {
    let t = Target::WASM32;
    assert_eq!(t.arch, Arch::Wasm32);
    assert_eq!(t.os, Os::Wasm);
    assert_eq!((t.int_size, t.int_align), (4, 4));
    assert_eq!((t.long_size, t.long_align), (4, 4));
    assert_eq!((t.pointer_size, t.pointer_align), (4, 4));
    assert_eq!((t.long_long_size, t.long_long_align), (8, 8));
    assert_eq!((t.long_double_size, t.long_double_align), (8, 8));
    assert_eq!(t.long_double, LongDoubleKind::F64);
    assert!(t.little_endian);
    assert!(!t.char_signed);
    assert_eq!((t.wchar_size, t.wchar_signed), (4, true));
    assert_eq!((t.va_list_size, t.va_list_align), (16, 4));
    assert_eq!(t.rust_triple(), "wasm32-unknown-unknown");
    assert_eq!(t.triple(), "wasm32-unknown-unknown");
    assert_eq!(Target::from_rust_triple("wasm32-unknown-unknown"), Some(t));
    assert_eq!(t.size_type(), crate::parse::Ty::UnsignedInt);
    assert_eq!(t.ptrdiff_type(), crate::parse::Ty::Int);
    assert!(Target::SUPPORTED.contains(&t));
}

#[test]
fn native_matches_the_host() {
    #[cfg(windows)]
    assert_eq!(Target::native(), Target::WINDOWS_X86_64);
    #[cfg(not(windows))]
    assert_ne!(Target::native(), Target::WINDOWS_X86_64);
}
