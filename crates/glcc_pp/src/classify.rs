//! Identifier-name classification used by expansion: keywords, the
//! `__has_*` probes, the builtins and attributes this compiler really
//! implements, and the dynamic location macros.
//!
//! These tables deliberately stay local instead of consulting
//! `glcc_frontend::check::builtins` / the lexer's `Keyword`: the
//! preprocessor's answers are a narrower, frozen contract (claiming a
//! builtin that the compiler cannot lower sends headers down a broken
//! path), and `#if` treats `_Static_assert` and friends as keywords,
//! which the lexer's C17 keyword set does not.

/// C17 keywords: everything else identifier-like in an `#if` is an
/// undefined macro meaning `0`.
pub(crate) fn is_keyword(word: &str) -> bool {
    matches!(
        word,
        "auto"
            | "break"
            | "case"
            | "char"
            | "const"
            | "continue"
            | "default"
            | "do"
            | "double"
            | "else"
            | "enum"
            | "extern"
            | "float"
            | "for"
            | "goto"
            | "if"
            | "inline"
            | "int"
            | "long"
            | "register"
            | "restrict"
            | "return"
            | "short"
            | "signed"
            | "sizeof"
            | "static"
            | "struct"
            | "switch"
            | "typedef"
            | "union"
            | "unsigned"
            | "void"
            | "volatile"
            | "while"
            | "_Alignas"
            | "_Alignof"
            | "_Atomic"
            | "_Bool"
            | "_Complex"
            | "_Generic"
            | "_Imaginary"
            | "_Noreturn"
            | "_Static_assert"
            | "_Thread_local"
    )
}

pub(crate) fn is_has_builtin_name(name: &str) -> bool {
    matches!(
        name,
        "__has_include"
            | "__has_include_next"
            | "__has_feature"
            | "__has_extension"
            | "__has_attribute"
            | "__has_builtin"
            | "__has_warning"
            | "__has_cpp_attribute"
            | "__has_c_attribute"
            | "__has_declspec_attribute"
            | "__has_embed"
            | "__building_module"
    )
}

/// Builtins the frontend and backend actually lower. `__has_builtin`
/// must stay a closed table: claiming an unimplemented builtin sends
/// headers down a path that later fails to compile.
pub(crate) fn has_builtin(name: &str) -> bool {
    matches!(
        name,
        "__builtin_va_start"
            | "__builtin_c23_va_start"
            | "__builtin_va_end"
            | "__builtin_va_copy"
            | "__builtin_va_arg"
            | "__builtin_clz"
            | "__builtin_clzl"
            | "__builtin_clzll"
            | "__builtin_ctz"
            | "__builtin_ctzl"
            | "__builtin_ctzll"
            | "__builtin_popcount"
            | "__builtin_popcountl"
            | "__builtin_popcountll"
            | "__builtin_parity"
            | "__builtin_parityl"
            | "__builtin_parityll"
            | "__builtin_clrsb"
            | "__builtin_clrsbl"
            | "__builtin_clrsbll"
            | "__builtin_bswap16"
            | "__builtin_bswap32"
            | "__builtin_bswap64"
            | "__builtin_stdc_rotate_left"
            | "__builtin_stdc_rotate_right"
            | "__builtin_abs"
            | "__builtin_labs"
            | "__builtin_llabs"
            | "__builtin_fabs"
            | "__builtin_fabsf"
            | "__builtin_fabsl"
            | "__builtin_ceil"
            | "__builtin_ceilf"
            | "__builtin_ceill"
            | "__builtin_floor"
            | "__builtin_floorf"
            | "__builtin_floorl"
            | "__builtin_copysign"
            | "__builtin_copysignf"
            | "__builtin_copysignl"
            | "__builtin_trap"
            | "__builtin_unreachable"
            | "__builtin_expect"
            | "__builtin_constant_p"
            | "__builtin_offsetof"
            | "__builtin_types_compatible_p"
            | "__builtin_alloca"
            | "__builtin_abort"
            | "__builtin_inf"
            | "__builtin_inff"
            | "__builtin_infl"
            | "__builtin_huge_val"
            | "__builtin_huge_valf"
            | "__builtin_huge_vall"
            | "__builtin_nan"
            | "__builtin_nanf"
            | "__builtin_nanl"
            | "__builtin_add_overflow"
            | "__builtin_sub_overflow"
            | "__builtin_mul_overflow"
            | "__builtin_cabs"
            | "__builtin_cabsf"
            | "__builtin_cabsl"
            | "__builtin_cimag"
            | "__builtin_cimagf"
            | "__builtin_cimagl"
            | "__builtin_creal"
            | "__builtin_crealf"
            | "__builtin_creall"
            | "__builtin_conj"
            | "__builtin_conjf"
            | "__builtin_conjl"
    ) || legacy_sync_builtin(name)
        || ia32_builtin(name)
}

/// GCC's x86 `__builtin_ia32_*` spellings with real lowering in the
/// frontend's `check/ia32.rs` and the lowerer's `lower/ia32.rs`.
fn ia32_builtin(name: &str) -> bool {
    matches!(
        name,
        "__builtin_ia32_bsrsi"
            | "__builtin_ia32_bsrdi"
            | "__builtin_ia32_crc32qi"
            | "__builtin_ia32_crc32hi"
            | "__builtin_ia32_crc32si"
            | "__builtin_ia32_crc32di"
            | "__builtin_ia32_rolqi"
            | "__builtin_ia32_rolhi"
            | "__builtin_ia32_rorqi"
            | "__builtin_ia32_rorhi"
            | "__builtin_ia32_addcarryx_u32"
            | "__builtin_ia32_addcarryx_u64"
            | "__builtin_ia32_sbb_u32"
            | "__builtin_ia32_sbb_u64"
            | "__builtin_ia32_tzcnt_u16"
            | "__builtin_ia32_tzcnt_u32"
            | "__builtin_ia32_tzcnt_u64"
            | "__builtin_ia32_bextr_u32"
            | "__builtin_ia32_bextr_u64"
            | "__builtin_ia32_bzhi_si"
            | "__builtin_ia32_bzhi_di"
            | "__builtin_ia32_pdep_si"
            | "__builtin_ia32_pdep_di"
            | "__builtin_ia32_pext_si"
            | "__builtin_ia32_pext_di"
            | "__builtin_ia32_rdsspd"
            | "__builtin_ia32_rdsspq"
            | "__builtin_ia32_incsspd"
            | "__builtin_ia32_incsspq"
            | "__builtin_ia32_saveprevssp"
            | "__builtin_ia32_rstorssp"
            | "__builtin_ia32_wrssd"
            | "__builtin_ia32_wrssq"
            | "__builtin_ia32_wrussd"
            | "__builtin_ia32_wrussq"
            | "__builtin_ia32_setssbsy"
            | "__builtin_ia32_clrssbsy"
            | "__builtin_ia32_cldemote"
            | "__builtin_ia32_clflushopt"
            | "__builtin_ia32_clwb"
            | "__builtin_ia32_clflush"
            | "__builtin_ia32_lzcnt_u16"
            | "__builtin_ia32_lzcnt_u32"
            | "__builtin_ia32_lzcnt_u64"
            | "__builtin_ia32_clzero"
            | "__builtin_ia32_directstoreu_u32"
            | "__builtin_ia32_directstoreu_u64"
            | "__builtin_ia32_movdir64b"
            | "__builtin_ia32_serialize"
            | "__builtin_ia32_xsave"
            | "__builtin_ia32_xsave64"
            | "__builtin_ia32_xrstor"
            | "__builtin_ia32_xrstor64"
            | "__builtin_ia32_xsetbv"
            | "__builtin_ia32_umonitor"
            | "__builtin_ia32_umwait"
            | "__builtin_ia32_tpause"
            | "__builtin_ia32_enqcmd"
            | "__builtin_ia32_enqcmds"
            | "__builtin_ia32_llwpcb"
            | "__builtin_ia32_slwpcb"
            | "__builtin_ia32_monitor"
            | "__builtin_ia32_monitorx"
            | "__builtin_ia32_mwait"
            | "__builtin_ia32_mwaitx"
            | "__builtin_ia32_rdpkru"
            | "__builtin_ia32_wrpkru"
            | "__builtin_ia32_aadd32"
            | "__builtin_ia32_aadd64"
            | "__builtin_ia32_aand32"
            | "__builtin_ia32_aand64"
            | "__builtin_ia32_aor32"
            | "__builtin_ia32_aor64"
            | "__builtin_ia32_axor32"
            | "__builtin_ia32_axor64"
            | "__builtin_ia32_rdseed_hi_step"
            | "__builtin_ia32_rdseed_si_step"
            | "__builtin_ia32_rdseed_di_step"
            | "__builtin_ia32_rdrand_hi_step"
            | "__builtin_ia32_rdrand_si_step"
            | "__builtin_ia32_rdrand_di_step"
            | "__builtin_ia32_xbegin"
            | "__builtin_ia32_xend"
            | "__builtin_ia32_testui"
            | "__builtin_ia32_clui"
            | "__builtin_ia32_stui"
            | "__builtin_ia32_senduipi"
            | "__builtin_ia32_wbnoinvd"
            | "__builtin_ia32_xresldtrk"
            | "__builtin_ia32_xsusldtrk"
            | "__builtin_ia32_xsaveopt"
            | "__builtin_ia32_xsaveopt64"
            | "__builtin_ia32_xsavec"
            | "__builtin_ia32_xsavec64"
            | "__builtin_ia32_xsaves"
            | "__builtin_ia32_xsaves64"
            | "__builtin_ia32_xrstors"
            | "__builtin_ia32_xrstors64"
            | "__builtin_ia32_xtest"
            | "__builtin_ia32_hreset"
            | "__builtin_ia32_wbinvd"
            | "__builtin_ia32_rdfsbase32"
            | "__builtin_ia32_rdfsbase64"
            | "__builtin_ia32_rdgsbase32"
            | "__builtin_ia32_rdgsbase64"
            | "__builtin_ia32_wrfsbase32"
            | "__builtin_ia32_wrfsbase64"
            | "__builtin_ia32_wrgsbase32"
            | "__builtin_ia32_wrgsbase64"
            | "__builtin_ia32_rdpid"
            | "__builtin_ia32_urdmsr"
            | "__builtin_ia32_uwrmsr"
            | "__builtin_ia32_rdrand16_step"
            | "__builtin_ia32_rdrand32_step"
            | "__builtin_ia32_rdrand64_step"
            | "__builtin_ia32_ptwrite32"
            | "__builtin_ia32_ptwrite64"
            | "__builtin_ia32_emms"
            | "__builtin_ia32_packsswb"
            | "__builtin_ia32_packssdw"
            | "__builtin_ia32_packuswb"
            | "__builtin_ia32_punpckhbw"
            | "__builtin_ia32_punpckhwd"
            | "__builtin_ia32_vec_init_v2si"
            | "__builtin_ia32_vec_ext_v2si"
            | "__builtin_ia32_paddb"
            | "__builtin_ia32_paddw"
            | "__builtin_ia32_paddd"
            | "__builtin_ia32_paddq"
            | "__builtin_ia32_paddsb"
            | "__builtin_ia32_paddsw"
            | "__builtin_ia32_paddusb"
            | "__builtin_ia32_paddusw"
            | "__builtin_ia32_psubb"
            | "__builtin_ia32_psubw"
            | "__builtin_ia32_psubd"
            | "__builtin_ia32_psubq"
            | "__builtin_ia32_psubsb"
            | "__builtin_ia32_psubsw"
            | "__builtin_ia32_psubusb"
            | "__builtin_ia32_psubusw"
            | "__builtin_ia32_pand"
            | "__builtin_ia32_pandn"
            | "__builtin_ia32_por"
            | "__builtin_ia32_pxor"
            | "__builtin_ia32_pcmpeqb"
            | "__builtin_ia32_pcmpeqw"
            | "__builtin_ia32_pcmpeqd"
            | "__builtin_ia32_pcmpgtb"
            | "__builtin_ia32_pcmpgtw"
            | "__builtin_ia32_pcmpgtd"
            | "__builtin_ia32_pmulhw"
            | "__builtin_ia32_pmullw"
            | "__builtin_ia32_pmaddwd"
            | "__builtin_ia32_punpckhdq"
            | "__builtin_ia32_punpcklbw"
            | "__builtin_ia32_punpcklwd"
            | "__builtin_ia32_punpckldq"
            | "__builtin_ia32_psllw"
            | "__builtin_ia32_pslld"
            | "__builtin_ia32_psllq"
            | "__builtin_ia32_psrlw"
            | "__builtin_ia32_psrld"
            | "__builtin_ia32_psrlq"
            | "__builtin_ia32_psraw"
            | "__builtin_ia32_psrad"
            | "__builtin_ia32_psllwi"
            | "__builtin_ia32_pslldi"
            | "__builtin_ia32_psllqi"
            | "__builtin_ia32_psrlwi"
            | "__builtin_ia32_psrldi"
            | "__builtin_ia32_psrlqi"
            | "__builtin_ia32_psrawi"
            | "__builtin_ia32_psradi"
            | "__builtin_ia32_vec_init_v4hi"
            | "__builtin_ia32_vec_init_v8qi"
            | "__builtin_ia32_rdtsc"
            | "__builtin_ia32_rdtscp"
            | "__builtin_ia32_rdpmc"
            | "__builtin_ia32_sfence"
            | "__builtin_ia32_pause"
            | "__builtin_ia32_xgetbv"
            | "__builtin_ia32_readeflags_u32"
            | "__builtin_ia32_readeflags_u64"
            | "__builtin_ia32_writeeflags_u32"
            | "__builtin_ia32_writeeflags_u64"
            | "__builtin_ia32_addsubps"
            | "__builtin_ia32_addsubpd"
            | "__builtin_ia32_haddps"
            | "__builtin_ia32_hsubps"
            | "__builtin_ia32_haddpd"
            | "__builtin_ia32_hsubpd"
            | "__builtin_ia32_movshdup"
            | "__builtin_ia32_movsldup"
            | "__builtin_ia32_lddqu"
    )
}

/// The legacy `__sync` atomic builtins (GCC §7.9.2), checked in the
/// frontend and lowered to the same MIR atomic instructions as the
/// `__atomic` builtins.
fn legacy_sync_builtin(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("__sync_") else {
        return false;
    };
    if rest == "synchronize" {
        return true;
    }
    let op = if let Some(op) = rest.strip_prefix("fetch_and_") {
        op
    } else if let Some(op) = rest.strip_suffix("_and_fetch") {
        op
    } else {
        rest
    };
    matches!(
        op,
        "add" | "sub" | "and" | "or" | "xor" | "nand" | "val_compare_and_swap" | "bool_compare_and_swap" | "lock_test_and_set" | "lock_release"
    )
}

/// Attributes with real parser/codegen handling. Attributes that are
/// merely skipped must not claim support: code may rely on their
/// semantics.
pub(crate) fn has_attribute(name: &str) -> bool {
    let bare = name.rsplit("::").next().unwrap_or(name).trim_matches('_');
    matches!(
        bare,
        // Attributes with codegen or declaration effects.
        "aligned"
            | "packed"
            | "weak"
            | "weakref"
            | "alias"
            | "section"
            | "constructor"
            | "destructor"
            | "noinline"
            | "naked"
            | "async"
            // Accepted and ignored; claiming support is safe because
            // they only guide diagnostics or optimization.
            | "always_inline"
            | "artificial"
            | "cold"
            | "const"
            | "deprecated"
            | "fallthrough"
            | "flatten"
            | "format"
            | "format_arg"
            | "gnu_inline"
            | "hot"
            | "leaf"
            | "malloc"
            | "may_alias"
            | "mode"
            | "no_instrument_function"
            | "noclone"
            | "noipa"
            | "nonnull"
            | "noreturn"
            | "nothrow"
            | "pure"
            | "returns_nonnull"
            | "sentinel"
            | "unused"
            | "used"
            | "visibility"
            | "warn_unused_result"
    )
}

/// Standard C23 attributes the frontend parses, plus `gnu::`/`clang::`
/// spellings that share an existing `__attribute__` implementation.
pub(crate) fn has_c_attribute(name: &str) -> bool {
    if let Some((namespace, bare)) = name.split_once("::") {
        return matches!(namespace, "gnu" | "clang") && has_attribute(bare);
    }
    matches!(
        name.trim_matches('_'),
        "deprecated" | "fallthrough" | "maybe_unused" | "nodiscard" | "noreturn" | "reproducible" | "unsequenced"
    )
}

pub(crate) fn is_location_name(name: &str) -> bool {
    matches!(
        name,
        "__LINE__" | "__FILE__" | "__DATE__" | "__TIME__" | "__TIMESTAMP__" | "__COUNTER__" | "__BASE_FILE__" | "__INCLUDE_LEVEL__"
    )
}
