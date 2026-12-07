//! COFF object level checks: the same module the ELF tests build, read
//! back as a Win64 object.

use object::read::{Object, ObjectSection, ObjectSymbol};

fn build(src: &str) -> Vec<u8> {
    let stmts = glasm::parse::parse_module(src).expect("parse");
    let module = glasm::assemble::assemble(&stmts, glasm::Arch::X86_64).expect("assemble");
    glasm::coff::write_module_coff(&module, glasm::Arch::X86_64).expect("coff")
}

const SOURCE: &str = r"
    global start
    extern helper

    section .text
start:  call helper
        mov rax, offset_tbl
        mov dword [buf], 1
        ret

    section .data
offset_tbl: dq start

    section .bss
buf:    resq 4
";

#[test]
fn emits_a_coff_object() {
    let bytes = build(SOURCE);
    assert_eq!(object::FileKind::parse(&bytes[..]).expect("file kind"), object::FileKind::Coff);
    let obj = object::File::parse(&*bytes).expect("parse object");
    assert_eq!(obj.architecture(), object::Architecture::X86_64);

    let names: Vec<_> = obj.sections().map(|s| s.name().ok().unwrap_or_default().to_string()).collect();
    for wanted in [".text", ".data", ".bss"] {
        assert!(names.iter().any(|n| n == wanted), "missing {wanted} in {names:?}");
    }

    let symbols: Vec<_> = obj.symbols().map(|s| (s.name().unwrap_or("").to_string(), s.is_definition(), s.is_global())).collect();
    let start = symbols.iter().find(|(n, ..)| n == "start").expect("start symbol");
    assert!(start.1 && start.2);
    let helper = symbols.iter().find(|(n, ..)| n == "helper").expect("helper symbol");
    assert!(!helper.1 && helper.2);
}

#[test]
fn bss_is_uninitialized_and_sized() {
    let bytes = build(SOURCE);
    let obj = object::File::parse(&*bytes).expect("parse object");
    let bss = obj.section_by_name(".bss").expect(".bss");
    assert_eq!(bss.kind(), object::SectionKind::UninitializedData);
    assert_eq!(bss.size(), 32);
}

#[test]
fn gas_source_assembles_to_coff() {
    let src = r"
        # Win64 runtime shape: GAS text with no ELF-only directives.
        .text
        .globl __glccrt_setjmp
__glccrt_setjmp:
        movq %rcx, %rdi
        movq __glccrt_jmp_next(%rip), %rax
        stmxcsr 80(%rcx)
        movups %xmm6, 96(%rcx)
        ret

        .data
        .p2align 4
__glccrt_jmp_pool:
        .zero 16
__glccrt_jmp_next:
        .zero 8
";
    let bytes = glasm::gas::assemble_to_coff(src, glasm::Arch::X86_64).expect("assemble to COFF");
    assert_eq!(object::FileKind::parse(&bytes[..]).expect("file kind"), object::FileKind::Coff);
    let obj = object::File::parse(&*bytes).expect("parse object");
    let text = obj.section_by_name(".text").expect(".text");
    assert_eq!(text.kind(), object::SectionKind::Text);
    let data = obj.section_by_name(".data").expect(".data");
    assert_eq!(data.size(), 24);
    let names: Vec<_> = obj.symbols().map(|s| s.name().unwrap_or("").to_string()).collect();
    assert!(names.iter().any(|n| n == "__glccrt_setjmp"));
    let relocs: Vec<_> = text.relocations().collect();
    assert!(relocs.iter().any(|(_, r)| r.kind() == object::RelocationKind::Relative));
}

#[test]
fn relocations_carry_their_implicit_addend() {
    let bytes = build(SOURCE);
    let obj = object::File::parse(&*bytes).expect("parse object");
    let text = obj.section_by_name(".text").expect(".text");
    let data = text.data().expect(".text data");

    let relocs: Vec<_> = text.relocations().map(|(off, r)| (off, r)).collect();
    // call helper (REL32), mov rax, offset_tbl (ADDR64), mov [buf] (REL32/ADDR32
    // depending on how the address is materialized).
    assert!(relocs.len() >= 2, "unexpected relocations: {relocs:?}");

    let call = relocs.iter().find(|(_, r)| r.kind() == object::RelocationKind::Relative).expect("relative call");
    assert_eq!(call.1.size(), 32);
    // The call's addend (-4 in ELF terms) is folded into the field, so
    // the recorded addend is zero and the bytes hold zero.
    let end = (call.0 + 4) as usize;
    assert_eq!(u32::from_le_bytes(data[end - 4..end].try_into().unwrap()), 0);

    let absolute = relocs.iter().find(|(_, r)| r.kind() == object::RelocationKind::Absolute).expect("absolute data address");
    assert_eq!(absolute.1.size(), 64);
}
