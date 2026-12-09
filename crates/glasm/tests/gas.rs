//! GAS/AT&T frontend tests: semantic link-and-run checks against the
//! system assembler's behavior, plus the asm glcc's own driver emits.

use object::read::{Object, ObjectSection, ObjectSymbol};
use std::process::Command;

fn assemble(src: &str, obj: &std::path::Path) -> Result<(), String> {
    let bytes = glasm::gas::assemble_to_elf(src, glasm::Arch::X86_64).map_err(|errs| errs.iter().map(|e| format!("line {}: {}", e.line, e.msg)).collect::<Vec<_>>().join("\n"))?;
    std::fs::write(obj, bytes).map_err(|e| e.to_string())
}

/// Runs `_start`-style source; returns the process exit code. The
/// programs exit through Linux syscalls and link as ELF, so this is
/// only meaningful on a Linux x86_64 host (another arch's `ld` cannot
/// link the objects, another OS has no `syscall` ABI at all).
#[cfg(target_os = "linux")]
fn run_exit(src: &str, name: &str) -> Option<i32> {
    if Command::new("ld").arg("--version").output().is_err() {
        return None;
    }
    let dir = std::env::temp_dir();
    let obj = dir.join(format!("{name}.o"));
    let exe = dir.join(name);
    assemble(src, &obj).expect("assemble");
    let linked = Command::new("ld").arg(&obj).arg("-o").arg(&exe).output().unwrap();
    assert!(linked.status.success(), "ld failed: {}", String::from_utf8_lossy(&linked.stderr));
    let code = Command::new(&exe).status().unwrap().code();
    std::fs::remove_file(&obj).ok();
    std::fs::remove_file(&exe).ok();
    code
}

// Links and runs a Linux ELF program; other hosts cannot.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn naked_function_asm() {
    // Exactly what glcc's driver writes for a naked function.
    let code = run_exit(
        r"
        .globl _start
_start:
        mov $60, %rax
        mov $7, %rdi
        syscall
        .size _start, .-_start
    ",
        "glasm-gas-naked",
    );
    assert_eq!(code, Some(7));
}

// Links and runs a Linux ELF program; other hosts cannot.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn rip_relative_data_and_comms() {
    // Buffer in .comm, byte store + load, arithmetic in .data.
    let code = run_exit(
        r"
        .text
        .globl _start
_start:
        movb $65, buffer(%rip)
        movzbl buffer(%rip), %edi
        movq sum(%rip), %rax
        addq %rdi, %rax
        movq %rax, sum(%rip)
        movq $60, %rax
        movq sum(%rip), %rdi
        syscall
        .comm buffer, 64, 8
        .data
sum:    .quad 100
    ",
        "glasm-gas-comm",
    );
    assert_eq!(code, Some(165));
}

// Links and runs a Linux ELF program; other hosts cannot.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn one_operand_shifts() {
    // One-operand shifts (all widths, register and memory) shift by
    // one. Exit code: (((0xd6 << 1) >> 1) + (0x157 >> 1 word)
    // + (0x57 >> 1 byte)) & 0xff = (0xd6 + 0xab + 0x2b) & 0xff = 172.
    let code = run_exit(
        r"
        .text
        .globl _start
_start:
        movq $0x80000000000000d6, %rax
        shlq %rax
        shrq %rax
        movq $0x157, mem(%rip)
        shlq mem(%rip)
        shrq mem(%rip)
        movq mem(%rip), %rbx
        shrw %bx
        movb $0x57, %cl
        shrb %cl
        movzbl %cl, %ecx
        addq %rcx, %rax
        addq %rbx, %rax
        movq %rax, %rdi
        movq $60, %rax
        syscall
        .data
mem:    .quad 0
    ",
        "glasm-gas-shifts",
    );
    assert_eq!(code, Some(172));
}

#[test]
fn rel32s_relocations() {
    // Sign-extended 32-bit relocations (R_X86_64_32S = 11) for
    // instruction fields that extend to 64 bits — against defined
    // symbols too, not just externs (`mov $defsym,%rdx` must not
    // truncate at a high link base). Plain 32-bit fields stay 32.
    let src = r"
        .data
defsym: .quad 0
        .text
        mov $defsym,%rdx
        mov $extsym,%rdx
        mov $defsym,%edx
        lea defsym,%eax
        lea defsym,%rax
        push $defsym
        movq defsym(%rax),%rax
    ";
    let bytes = glasm::gas::assemble_to_elf(src, glasm::Arch::X86_64).expect("assemble");
    let obj = object::File::parse(&*bytes).expect("parse object");
    let rela = obj.section_by_name(".rela.text").expect(".rela.text");
    let data = rela.data().expect("rela data");
    let types: Vec<u32> = data
        .chunks_exact(24)
        .map(|e| u32::from_le_bytes(e[8..12].try_into().unwrap()))
        .collect();
    assert_eq!(types, [11, 11, 10, 10, 11, 11, 11]);
}

#[test]
fn reldiff_data_relocs() {
    // `.long tgt - .` is a PC-relative relocation (R_X86_64_PC32),
    // not an absolute R_X86_64_32: the latter truncates at a high
    // link base (.altinstructions / prel32 initcall entries).
    let src = r#"
        .text
        .globl tgt
tgt:    nop
        .section .altinstructions,"a"
        .long tgt - .
        .long extsym - .
        .quad tgt - .
    "#;
    let bytes = glasm::gas::assemble_to_elf(src, glasm::Arch::X86_64).expect("assemble");
    let obj = object::File::parse(&*bytes).expect("parse object");
    let rela = obj.section_by_name(".rela.altinstructions").expect(".rela.altinstructions");
    let data = rela.data().expect("rela data");
    let types: Vec<u32> = data
        .chunks_exact(24)
        .map(|e| u32::from_le_bytes(e[8..12].try_into().unwrap()))
        .collect();
    // PC32, PC32, PC64.
    assert_eq!(types, [2, 2, 24]);
}

#[test]
fn noprefix_registers() {
    // `.att_syntax noprefix`: bare register names, `%axl` low-byte
    // spellings (forced REX), and the CR-move 0F escape.
    let src = r#"
        .att_syntax noprefix
        .text
        movq cr8, rax
        movq rax, cr8
        mov cr0, rax
        add $1, %axl
        shl %cxl, %eax
        jmp 1f
        mov r8b, axl
1:      jmp 1b
    "#;
    let bytes = glasm::gas::assemble_to_elf(src, glasm::Arch::X86_64).expect("assemble");
    let obj = object::File::parse(&*bytes).expect("parse object");
    let text = obj.section_by_name(".text").expect(".text");
    let data = text.data().expect("text data");
    let got: Vec<u8> = data.to_vec();
    assert_eq!(
        got,
        [
            0x44, 0x0f, 0x20, 0xc0, // movq cr8, rax
            0x44, 0x0f, 0x22, 0xc0, // movq rax, cr8
            0x0f, 0x20, 0xc0, // mov cr0, rax
            0x40, 0x04, 0x01, // add $1, %axl
            0x40, 0xd3, 0xe0, // shl %cxl, %eax
            0xeb, 0x03, // jmp 1f
            0x44, 0x88, 0xc0, // mov r8b, axl
            0xeb, 0xfe, // jmp 1b
        ]
    );
}

#[test]
fn equ_alias_semantics() {
    // Position-sensitive `.equ` register aliases (redefinitions do
    // not rewrite earlier uses), alias chains defined out of order,
    // and a quoted `.equ` constant as a scale factor.
    let src = r#"
        .text
        .equ r, -1
        movl (r), %eax
        .equ z, y
        .equ y, x
        .equ x, %st(1)
        fadd x
        fmul y
        .equ "scale(1)", 1
        mov (%eax, %ecx, "scale(1)"), %edx
        .intel_syntax noprefix
        .equ r, edx
        mov r, [r+r*8]
        .equ r, edx + 4
        mov eax, [r]
    "#;
    let bytes = glasm::gas::assemble_to_elf(src, glasm::Arch::X86_64).expect("assemble");
    let obj = object::File::parse(&*bytes).expect("parse object");
    let text = obj.section_by_name(".text").expect(".text");
    let data = text.data().expect("text data");
    assert_eq!(
        data,
        [
            0x8b, 0x04, 0x25, 0xff, 0xff, 0xff, 0xff, // movl -1(abs), %eax
            0xd8, 0xc1, // fadd %st(1)
            0xd8, 0xc9, // fmul %st(1)
            0x67, 0x8b, 0x14, 0x08, // mov (%eax,%ecx,1), %edx
            0x67, 0x8b, 0x14, 0xd2, // mov (%edx,%edx,8), %edx (intel mov r,[..])
            0x67, 0x8b, 0x42, 0x04, // mov 4(%edx), %eax
        ]
    );
}

// Links and runs a Linux ELF program; other hosts cannot.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn numeric_labels() {
    let code = run_exit(
        r"
        .globl _start
_start:
        movq $0, %rax
        jmp 1f
        movq $9, %rax
1:      movq $60, %rax
        movq $8, %rdi
        syscall
    ",
        "glasm-gas-numlab",
    );
    // The skipped movq must not run: exit 8, not 9.
    assert_eq!(code, Some(8));
}

// Links and runs a Linux ELF program; other hosts cannot.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn suffixes_and_special_mnemonics() {
    let code = run_exit(
        r"
        .globl _start
_start:
        movl $1, %eax
        addq $6, %rax
        movslq %eax, %rdx
        shlq $3, %rax
        cltq
        orq %rdx, %rax
        movq %rax, %rdi
        movq $60, %rax
        syscall
    ",
        "glasm-gas-suffix",
    );
    // (1+6)<<3 | 7 = 63
    assert_eq!(code, Some(63));
}

#[test]
fn glcc_generated_text() {
    // File-scope asm exactly as the driver's assemble_asm_text sees it.
    let stmts = glasm::gas::parse_module(
        r#"
        .globl marker
        .type marker, @function
marker: .quad 1234
        .size marker, .-marker
        .section .note.GNU-stack,"",@progbits
        .pushsection .text.extra,"ax",@progbits
extra:  ret
        .popsection
    "#,
        glasm::Arch::X86_64,
    )
    .expect("parse");
    assert!(stmts.iter().any(|s| matches!(s, glasm::Stmt::Label(n, _) if n == "marker")));
    // .pushsection must place subsequent code in its section.
    assert!(stmts.iter().any(|s| matches!(
        s,
        glasm::Stmt::PushSection(spec) if spec.name == ".text.extra"
    )));
}

#[test]
fn weak_symbols_reach_the_symbol_table() {
    // Regression: `.weak` was silently dropped, so glcc's out-of-line
    // inline-asm wrappers came out undefined and failed to link.
    let src = r#"
        .text
        .weak __glcc_asm_add
        .globl caller
__glcc_asm_add:
        ret
caller:
        call __glcc_asm_add
        ret
    "#;
    let bytes = glasm::gas::assemble_to_elf(src, glasm::Arch::X86_64).expect("assemble");
    let obj = object::File::parse(&*bytes).expect("parse object");
    let mut saw_weak = false;
    for sym in obj.symbols() {
        if sym.name().unwrap_or("") == "__glcc_asm_add" {
            assert!(sym.is_weak(), "wrapper must be weak");
            assert!(sym.is_definition(), "wrapper must be defined");
            saw_weak = true;
        }
    }
    assert!(saw_weak, "wrapper missing from symbol table");
}

#[test]
fn alternative_entry_uses_section_relative_target() {
    // A cross-section `label - .` is a PC-relative relocation against
    // the target's section, with the label offset in the addend. Naming
    // the label as the relocation target counts its value twice and
    // makes ALTERNATIVE patch one byte past the old instruction.
    let src = r#"
.text
.globl foo
foo:
	jmp .Lentry
.Lyes:
	nop
	jmp .Ldone
.Lno:
	nop
	jmp .Ldone
.Lentry:
771:
	# nested ALTERNATIVE_2 oldinstr
771:
	jmp 6f
772:
	.skip -(((775f-774f)-(772b-771b)) > 0) * ((775f-774f)-(772b-771b)),0x90
773:
.pushsection .altinstructions,"a"
	.long 771b - .
	.long 774f - .
	.4byte 0x75
	.byte 773b-771b
	.byte 775f-774f
.popsection
.pushsection .altinstr_replacement,"ax"
774:
	jmp .Lyes
775:
.popsection
.pushsection .altinstr_aux,"ax"
6:
	jmp .Lno
.popsection
.Ldone:
	ret
"#;
    let bytes = glasm::gas::assemble_to_elf(src, glasm::Arch::X86_64).expect("assemble");
    let obj = object::File::parse(&*bytes).expect("parse object");
    let alt = obj.section_by_name(".altinstructions").expect(".altinstructions");
    let (_, rel) = alt.relocations().next().expect("instr relocation");
    assert_eq!(rel.addend(), 8, "label offset must not be counted twice");
    let target = match rel.target() {
        object::RelocationTarget::Section(i) => obj.section_by_index(i).unwrap().name().unwrap().to_string(),
        object::RelocationTarget::Symbol(i) => {
            let sym = obj.symbol_by_index(i).unwrap();
            if sym.kind() == object::SymbolKind::Section {
                let si = sym.section_index().expect("section symbol");
                obj.section_by_index(si).unwrap().name().unwrap_or("").to_string()
            } else {
                sym.name().unwrap_or("").to_string()
            }
        }
        _ => String::new(),
    };
    assert_eq!(target, ".text", "the offset belongs in the addend, not a named label");
}

#[test]
fn multi_digit_numeric_labels() {
    // GNU as allows numeric local labels of any digit count.
    let bytes = glasm::gas::assemble_to_elf("jmp 42f\n nop\n42: nop", glasm::Arch::X86_64).unwrap();
    let obj = object::File::parse(&*bytes).unwrap();
    use object::read::{Object, ObjectSection};
    let text = obj.sections().find(|s| s.name().unwrap() == ".text").unwrap();
    assert_eq!(text.data().unwrap(), &[0xeb, 0x01, 0x90, 0x90][..]);
}

// Links and runs a Linux ELF program; other hosts cannot.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn indirect_register_call_and_jump() {
    // `call *%reg` / `jmp *%reg` encode as FF /2 and FF /4 (with REX.B
    // for r8-r15); the register forms must not fall back to a rel32
    // branch to the next instruction.
    let code = run_exit(
        r"
        .globl _start
_start:
        leaq target(%rip), %rax
        movq $5, %rdi
        call *%rax
        movq %rax, %rbx
        leaq skip(%rip), %rax
        jmp *%rax
        movq $99, %rbx
skip:
        movq $6, %rdi
        call *fp(%rip)
        addq %rax, %rbx
        movq $7, %rdi
        leaq target(%rip), %r13
        call *%r13
        addq %rax, %rbx
        movq %rbx, %rdi
        movq $60, %rax
        syscall
target:
        leaq (%rdi,%rdi,2), %rax
        incq %rax
        ret
        .data
fp:     .quad target
    ",
        "glasm-gas-indirect",
    );
    // 5*3+1 + 6*3+1 + 7*3+1 = 16+19+22; the skipped movq must not fire.
    assert_eq!(code, Some(57));
}

#[test]
fn pushsection_popsection_restores_section() {
    // The kernel emits exception-table entries this way inside function
    // bodies; the two nops must end up back in .text.
    let bytes = glasm::gas::assemble_to_elf(
        r#"
        .text
        nop
        .pushsection .foo,"a"
        .long 1
        .popsection
        nop
    "#,
        glasm::Arch::X86_64,
    )
    .expect("assemble");
    let obj = object::File::parse(&*bytes).expect("parse object");
    use object::read::{Object, ObjectSection};
    let text = obj.section_by_name(".text").expect(".text");
    assert_eq!(text.data().unwrap(), &[0x90, 0x90][..]);
    let foo = obj.section_by_name(".foo").expect(".foo");
    assert_eq!(foo.data().unwrap(), &[1, 0, 0, 0][..]);
}

#[test]
fn previous_restores_last_section() {
    let bytes = glasm::gas::assemble_to_elf(
        r#"
        .text
        nop
        .section .foo,"a"
        .long 1
        .previous
        nop
    "#,
        glasm::Arch::X86_64,
    )
    .expect("assemble");
    let obj = object::File::parse(&*bytes).expect("parse object");
    use object::read::{Object, ObjectSection};
    let text = obj.section_by_name(".text").expect(".text");
    assert_eq!(text.data().unwrap(), &[0x90, 0x90][..]);
    let foo = obj.section_by_name(".foo").expect(".foo");
    assert_eq!(foo.data().unwrap(), &[1, 0, 0, 0][..]);
}

#[test]
fn nested_pushsections() {
    let bytes = glasm::gas::assemble_to_elf(
        r#"
        .text
        nop
        .pushsection .foo,"a"
        .long 1
        .pushsection .bar,"a"
        .long 2
        .popsection
        .long 3
        .popsection
        nop
    "#,
        glasm::Arch::X86_64,
    )
    .expect("assemble");
    let obj = object::File::parse(&*bytes).expect("parse object");
    use object::read::{Object, ObjectSection};
    let text = obj.section_by_name(".text").expect(".text");
    assert_eq!(text.data().unwrap(), &[0x90, 0x90][..]);
    let foo = obj.section_by_name(".foo").expect(".foo");
    assert_eq!(foo.data().unwrap(), &[1, 0, 0, 0, 3, 0, 0, 0][..]);
    let bar = obj.section_by_name(".bar").expect(".bar");
    assert_eq!(bar.data().unwrap(), &[2, 0, 0, 0][..]);
}

#[test]
fn set_directive() {
    let bytes = glasm::gas::assemble_to_elf(
        r#"
        .text
f:      nop
        .set sz, .-f
        .globl sz
        .set K, 42
        .quad K
        .set K, 43
        .quad K
    "#,
        glasm::Arch::X86_64,
    )
    .expect("assemble");
    let obj = object::File::parse(&*bytes).expect("parse object");
    use object::read::{Object, ObjectSection, ObjectSymbol};
    let sz = obj
        .symbols()
        .find(|s| s.name().unwrap_or("") == "sz")
        .expect("sz symbol");
    assert_eq!(sz.address(), 1);
    assert!(matches!(sz.section(), object::SymbolSection::Absolute), "sz must be absolute");
    let text = obj.section_by_name(".text").expect(".text");
    let mut want = vec![0x90u8];
    want.extend_from_slice(&42i64.to_le_bytes());
    want.extend_from_slice(&43i64.to_le_bytes());
    assert_eq!(text.data().unwrap(), &want[..]);
}

#[test]
fn quoted_section_name() {
    // EXPORT_SYMBOL emits `.section ".export_symbol","a"`.
    let bytes = glasm::gas::assemble_to_elf(
        r#"
        .section ".foo","a"
        .long 1
    "#,
        glasm::Arch::X86_64,
    )
    .expect("assemble");
    let obj = object::File::parse(&*bytes).expect("parse object");
    use object::read::{Object, ObjectSection};
    let foo = obj.section_by_name(".foo").expect(".foo");
    assert_eq!(foo.data().unwrap(), &[1, 0, 0, 0][..]);
}

#[test]
fn quoted_pushsection_name() {
    let bytes = glasm::gas::assemble_to_elf(
        r#"
        .text
        nop
        .pushsection ".foo","a"
        .long 1
        .popsection
        nop
    "#,
        glasm::Arch::X86_64,
    )
    .expect("assemble");
    let obj = object::File::parse(&*bytes).expect("parse object");
    use object::read::{Object, ObjectSection};
    let text = obj.section_by_name(".text").expect(".text");
    assert_eq!(text.data().unwrap(), &[0x90, 0x90][..]);
    let foo = obj.section_by_name(".foo").expect(".foo");
    assert_eq!(foo.data().unwrap(), &[1, 0, 0, 0][..]);
}

#[test]
fn star_multiplies_in_displacement() {
    // `1*8(%rdi)` is a displacement expression: `*` mid-expression is
    // multiplication, so it must encode like `8(%rdi)`.
    let scaled = glasm::gas::assemble_to_elf(".text\n movq %rax,1*8(%rdi)\n", glasm::Arch::X86_64).expect("assemble");
    let plain = glasm::gas::assemble_to_elf(".text\n movq %rax,8(%rdi)\n", glasm::Arch::X86_64).expect("assemble");
    assert_eq!(scaled, plain);
}

#[test]
fn leading_star_is_still_indirect() {
    // The leading indirect position (`call *%rax`) is consumed before
    // the displacement expression runs; it must stay FF /2 (mod=11).
    let bytes = glasm::gas::assemble_to_elf(".text\n call *%rax\n", glasm::Arch::X86_64).expect("assemble");
    let obj = object::File::parse(&*bytes).expect("parse object");
    use object::read::{Object, ObjectSection};
    let text = obj.section_by_name(".text").expect(".text");
    assert_eq!(text.data().unwrap(), &[0xff, 0xd0][..]);
}

#[test]
fn set_assignment_alias() {
    // `symbol = expression` is the .set alias GAS also accepts.
    let bytes = glasm::gas::assemble_to_elf(
        r#"
        .text
f:      nop
sz = . - f
        .globl sz
    "#,
        glasm::Arch::X86_64,
    )
    .expect("assemble");
    let obj = object::File::parse(&*bytes).expect("parse object");
    use object::read::{Object, ObjectSymbol};
    let sz = obj
        .symbols()
        .find(|s| s.name().unwrap_or("") == "sz")
        .expect("sz symbol");
    assert_eq!(sz.address(), 1);
}


#[test]
fn gas_kernel_macros() {
    // The macro shapes arch/x86 headers generate after cpp: parameter
    // substitution, `\@` counters, `\()` joins, keyword arguments with
    // defaults, register comparisons in `.if`, nested invocations
    // separated by `;`, parenthesized argument lists, `.rept`/`.irp`
    // loops, and `.fill`.
    let src = r#"
.macro ANNOTATE
	.Lannotate_\@:
	.pushsection .altinstructions,"a"
	.long .Lannotate_\@
	.popsection
.endm

.macro __ALT oldinstr, newinstr, ft_flags
	\oldinstr ;
	.byte \ft_flags
.endm

.macro ALTERNATIVE_2 oldinstr, newinstr1, ft_flags1, newinstr2, ft_flags2
	__ALT("\oldinstr", "\newinstr1", "\ft_flags1") ;
	__ALT("\oldinstr", "\newinstr2", "\ft_flags2") ;
.endm

.macro HINT base=%rsp offset=0
	.if \base == %rsp
		.byte 1
	.else
		.byte 2
	.endif
	.byte \offset
.endm

	ANNOTATE
	ALTERNATIVE_2 nop, "xor %eax,%eax", 7, cpuid, 9
	ALTERNATIVE_2(nop, "xor %eax,%eax", 7, cpuid, 9) ;
	HINT
	HINT base=%rbp offset=8
	i = 0
	.rept 3
	.if (5 >> i) & 1
		.byte 10 + i
	.else
		.byte 20 + i
	.endif
	i = i + 1
	.endr
	.irp rs, %rax, %rbx
		mov \rs, \rs
	.endr
	.fill 2, 4, 0xdeadbeef
"#;
    match glasm::gas::assemble_to_elf(src, glasm::Arch::X86_64) {
        Ok(_) => {}
        Err(errs) => panic!("macro expansion failed: {errs:?}"),
    }
}

#[test]
fn gas_set_conditionals_and_purgem() {
    // arch/x86 asm.h defines an extable macro whose `.set` counters are
    // read by a later `.if`; `.purgem` drops the definition again.
    let src = r#"
.text
.macro extable_type_reg type:req reg:req
.set .Lfound, 0
.set .Lregnr, 0
.irp rs,rax,rcx,rdx,rbx,rsp,rbp,rsi,rdi,r8,r9,r10,r11,r12,r13,r14,r15
.ifc \reg, %\rs
.set .Lfound, .Lfound+1
.long \type + (.Lregnr << 8)
.endif
.set .Lregnr, .Lregnr+1
.endr
.set .Lregnr, 0
.irp rs,eax,ecx,edx,ebx,esp,ebp,esi,edi,r8d,r9d,r10d,r11d,r12d,r13d,r14d,r15d
.ifc \reg, %\rs
.set .Lfound, .Lfound+1
.long \type + (.Lregnr << 8)
.endif
.set .Lregnr, .Lregnr+1
.endr
.if (.Lfound != 1)
.error "bad register argument"
.endif
.endm
extable_type_reg reg=%r11d, type=(17 | ((-14) << 16)) | ((1) << 12)
.purgem extable_type_reg
"#;
    match glasm::gas::assemble_to_elf(src, glasm::Arch::X86_64) {
        Ok(_) => {}
        Err(errs) => panic!("`.set`/`.purgem` macro failed: {errs:?}"),
    }
}

#[test]
fn gas_macro_args_mix_whitespace_and_commas() {
    // The kernel's UACCESS macro takes the opcode and source as
    // whitespace-separated words before the comma-separated destination.
    let src = r#"
.text
.macro UACCESS op src dst
.ifc \op,movzbl
.else
.error "op split wrong"
.endif
.ifc \src,(%rax)
.else
.error "src split wrong"
.endif
.ifc \dst,%edx
.else
.error "dst split wrong"
.endif
.endm
UACCESS movzbl (%rax),%edx
"#;
    match glasm::gas::assemble_to_elf(src, glasm::Arch::X86_64) {
        Ok(_) => {}
        Err(errs) => panic!("mixed macro arguments failed: {errs:?}"),
    }
}

#[test]
fn iret_and_far_return_keep_their_operand_size() {
    let dir = std::env::temp_dir();
    let path = dir.join("glasm-gas-sized-returns.o");
    assemble(".text\niretq\nretfq\niretw\n", &path).expect("assemble");
    let bytes = std::fs::read(&path).expect("read object");
    let obj = object::File::parse(&bytes[..]).expect("object parses");
    let text = obj.section_by_name(".text").expect(".text");
    assert_eq!(text.data().expect("text data"), &[0x48, 0xCF, 0x48, 0xCB, 0x66, 0xCF]);
    std::fs::remove_file(&path).ok();
}

#[test]
fn sysretq_encodes_rex_w() {
    // `sysretl` returns to 32-bit compatibility mode; the kernel's
    // 64-bit fast path needs `48 0f 07`, not plain `0f 07`.
    let bytes = glasm::gas::assemble_to_elf("sysretq\nsysretl\nsysret\n", glasm::Arch::X86_64).expect("assemble");
    let obj = object::File::parse(&*bytes).expect("parse object");
    let text = obj.section_by_name(".text").expect(".text");
    assert_eq!(text.data().expect("text"), &[0x48, 0x0f, 0x07, 0x0f, 0x07, 0x0f, 0x07]);
}

#[test]
fn gas_comparisons_are_minus_one_for_skip_padding() {
    // The kernel's ALTERNATIVE padding guard is `.skip -((rlen - slen) >
    // 0) * (rlen - slen)`; GNU as yields -1 for true so the product is
    // positive.
    let dir = std::env::temp_dir();
    let path = dir.join("glasm-gas-skip-padding.o");
    assemble(".text\na:\n.skip -(((8)-(0)) > 0) * ((8)-(0)),0x90\nb:\n.byte b-a\n", &path).expect("assemble");
    let bytes = std::fs::read(&path).expect("read object");
    let obj = object::File::parse(&bytes[..]).expect("object parses");
    let text = obj.section_by_name(".text").expect(".text");
    let mut want = vec![0x90; 8];
    want.push(8);
    assert_eq!(text.data().expect("text data"), want.as_slice());
    std::fs::remove_file(&path).ok();
}

#[test]
fn gas_assembles_feature_gated_instructions() {
    // The kernel's ALTERNATIVE alternatives are assembled even when
    // the feature bit is off, so feature-gated encodings must work.
    let src = r#"
.text
popcntq %rax, %rbx
popcntl %eax, %ebx
lzcntq %rcx, %rdx
xsetbv
rep movsl
insl
mov %rax, %db7
ljmpl *(%r11)
"#;
    match glasm::gas::assemble_to_elf(src, glasm::Arch::X86_64) {
        Ok(_) => {}
        Err(errs) => panic!("feature-gated instruction failed: {errs:?}"),
    }
}
