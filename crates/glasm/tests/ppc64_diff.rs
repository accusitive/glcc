//! Differential tests against LLVM's integrated assembler
//! (`llvm-mc -triple=powerpc64-unknown-linux-gnu`): no cross GNU
//! `powerpc64-*-as` is installed on the usual dev hosts. Each case
//! is assembled by both assemblers; .text bytes and the relocation
//! tables must match exactly. Skipped quietly when llvm-mc is
//! missing. (GNU forms llvm-mc rejects — `r3` register spellings,
//! `%ha(sym)` — are covered by hand-checked unit expectations in
//! the ppc64 module instead.)

mod common;

const LLVM_MC: &[&str] = &["llvm-mc", "-triple=powerpc64-unknown-linux-gnu", "-filetype=obj"];

fn run(cases: &[(&str, &str)]) {
    common::run_ref(glasm::Arch::Ppc64, LLVM_MC, cases);
}

#[test]
fn ppc64_basic_integer() {
    run(
        &[
            (
                "d_imm",
                r"
        addi 3,4,5
        addis 3,4,-5
        li 3,0x1234
        lis 3,0x1234
        addic. 3,4,5
        subi 3,4,5
        mulli 3,4,-3
        ori 3,4,0x1234
        oris 3,4,0x1234
        xori 3,4,0xffff
        andi. 3,4,255
        andis. 3,4,0xff00
        ",
            ),
            (
                "x_arith",
                r"
        add 3,4,5
        subf 3,4,5
        addc. 3,4,5
        adde 3,4,5
        mullw 3,4,5
        divwu 3,4,5
        mulhw 3,4,5
        mulhd 3,4,5
        mulld 3,4,5
        addze 3,4
        subfme. 3,4
        ",
            ),
            (
                "x_logic",
                r"
        and 3,4,5
        or 3,4,5
        xor. 3,4,5
        nand 3,4,5
        nor 3,4,5
        eqv 3,4,5
        andc 3,4,5
        orc 3,4,5
        mr 3,4
        mr. 3,4
        not 3,4
        neg 3,4
        neg. 3,4
        ",
            ),
            (
                "cmp",
                r"
        cmpw 1,3,4
        cmpd 1,3,4
        cmplw 2,3,4
        cmpld 2,3,4
        cmpwi 0,3,-5
        cmpdi 1,3,5
        cmplwi 2,3,5
        cmpldi 2,3,5
        ",
            ),
            (
                "shifts_rotates",
                r"
        slw 3,4,5
        srw. 3,4,5
        sraw 3,4,5
        sld 3,4,5
        srd 3,4,5
        srad 3,4,5
        extsb 3,4
        extsh 3,4
        extsw 3,4
        cntlzw 3,4
        cntlzd 3,4
        popcntb 3,4
        popcntd 3,4
        rlwinm 3,4,5,6,7
        rlwimi. 3,4,5,6,7
        rlwnm 3,4,5,6,7
        slwi 3,4,5
        srwi 3,4,5
        clrlwi 3,4,5
        clrrwi 3,4,5
        rotlwi 3,4,5
        rotrwi 3,4,5
        inslwi 3,4,5,6
        srawi 3,4,5
        sradi 3,4,5
        ",
            ),
            (
                "rotates64",
                r"
        rldicl 3,4,5,6
        rldicr 3,4,5,40
        rldimi 3,4,5,6
        rldcl 3,4,5,6
        rldcr 3,4,5,6
        rldicl 3,4,40,5
        rldicl. 3,4,63,63
        sldi 3,4,5
        srdi 3,4,5
        clrldi 3,4,5
        clrrdi 3,4,5
        sldi 3,4,63
        srdi 3,4,63
        ",
            ),
        ],
    );
}

#[test]
fn ppc64_load_store() {
    run(
        &[
            (
                "d_form",
                r"
        ld 3,8(4)
        ldu 3,-16(4)
        std 3,8(4)
        stdu 3,-8(4)
        lwz 3,8(4)
        lbz 3,8(4)
        lbzu 3,8(4)
        lhz 3,8(4)
        lha 3,8(4)
        lwa 3,8(4)
        stw 3,8(4)
        stb 3,8(4)
        sth 3,8(4)
        lfs 0,8(4)
        lfd 1,8(4)
        stfs 0,8(4)
        stfd 1,-8(4)
        ",
            ),
            (
                "x_form",
                r"
        ldx 3,4,5
        lwzx 3,4,5
        lbzx 3,4,5
        lhzx 3,4,5
        lhax 3,4,5
        lwax 3,4,5
        stdx 3,4,5
        stwx 3,4,5
        stbx 3,4,5
        sthx 3,4,5
        lfdx 0,4,5
        stfdx 0,4,5
        lwarx 3,4,5
        ldarx 3,4,5
        stwcx. 3,4,5
        stdcx. 3,4,5
        dcbst 4,5
        dcbf 4,5
        ",
            ),
        ],
    );
}

#[test]
fn ppc64_branches_fp_spr() {
    run(
        &[
            (
                "branches",
                r"
        .text
foo:    b foo
        bl ext
        beq foo
        bne ext
        blr
        bctrl
        bne foo
        bdnz foo
        bdz foo
        blt foo
        bge foo
        bc 12,2,foo
        ",
            ),
            (
                "branches_local",
                r"
1:      b 1b
        bl 1b
        beq 1b
        nop
        ",
            ),
            (
                "fp",
                r"
        fadd 0,1,2
        fsub. 0,1,2
        fmul 0,1,2
        fdivs 0,1,2
        fmadd 0,1,2,3
        fmsubs. 0,1,2,3
        fnmadd 0,1,2,3
        fnmsub. 0,1,2,3
        fsel 0,1,2,3
        fcmpu 1,0,2
        fcmpo 0,1,2
        fmr 0,1
        fabs. 0,1
        fneg 0,1
        frsp 0,1
        fres 0,1
        frsqrte 0,1
        fctiwz 0,1
        fcfid 0,1
        mffs 0
        ",
            ),
            (
                "spr_cr",
                r"
        mflr 3
        mtlr 3
        mfctr 3
        mtctr 3
        mfxer 3
        mfmsr 3
        mtmsr 3
        mfspr 3,8
        mtspr 8,3
        sync
        sync 1
        lwsync
        hwsync
        eieio
        isync
        mfcr 3
        mcrf 2,3
        mtcr 3
        mtcrf 128,3
        mtcrf 240,3
        crand 2,3,4
        cror 2,3,4
        crxor 2,3,4
        crnand 2,3,4
        creqv 2,3,4
        nop
        ",
            ),
        ],
    );
}

#[test]
fn ppc64_relocations() {
    run(
        &[
            (
                "ha_lo_ext",
                r"
        addi 3,0,ext@ha
        addi 3,3,ext@l
        addis 3,0,ext@ha
        addi 3,4,ext
        ld 3,ext(4)
        lwz 3,ext@l(4)
        std 3,ext(4)
        b ext+8
        bl ext-4
        .quad ext+8
        .long ext
        .short ext
        ",
            ),
            (
                "global_defined",
                r"
        bl foo
        .globl foo
foo:    nop
        b foo
        .quad foo
        ",
            ),
            (
                "local_data",
                r"
        .data
sym:    .quad 0
        .text
        ld 3,sym(4)
        addi 3,0,sym@ha
        addi 3,3,sym@l
        .quad sym
        ",
            ),
            (
                "toc_got_tls",
                r"
        ld 3,sym@toc(2)
        std 3,sym@toc(2)
        lwa 3,sym@toc(2)
        lwz 3,sym@toc(2)
        addi 3,2,sym@toc
        addis 3,2,sym@toc@ha
        addi 3,3,sym@toc@l
        ld 3,sym@toc@l(2)
        ld 3,sym@got(2)
        lwz 3,sym@got(2)
        addi 3,2,sym@got@l
        addis 3,2,sym@got@ha
        ld 3,sym@got@l(2)
        ld 3,sym@got@tprel(2)
        addi 3,2,sym@tprel@l
        ld 3,sym@tprel(2)
        lwz 3,sym@tprel(2)
        addis 3,2,sym@tprel@ha
        ld 3,sym@dtprel(2)
        lwz 3,sym@dtprel(2)
        addi 3,2,sym@dtprel@l
        addis 3,2,sym@dtprel@ha
        addi 3,2,sym@toc@l+16
        addi 3,2,sym@toc-16
        ld 3,8+sym@toc(2)
        ",
            ),
        ],
    );
}

/// The PS3 flavor shares the encoder; only the ELF identity differs
/// (OSABI 0x66, e_flags 0x01000000).
#[test]
fn ppc64_ps3_identity() {
    let src = "\t.text\n\taddi 3,4,5\n";
    let elf = glasm::gas::assemble_to_elf(src, glasm::Arch::Ppc64Ps3).expect("ps3 assemble");
    assert_eq!(&elf[0..4], b"\x7fELF");
    assert_eq!(elf[7], 0x66, "EI_OSABI");
    assert_eq!(u16::from_be_bytes([elf[18], elf[19]]), 21, "EM_PPC64");
    assert_eq!(&elf[48..52], &[0x01, 0x00, 0x00, 0x00], "e_flags");
    // .text bytes match the plain ppc64 flavor.
    let plain = glasm::gas::assemble_to_elf(src, glasm::Arch::Ppc64).expect("ppc64 assemble");
    let text_of = |bytes: &[u8]| -> Vec<u8> {
        use object::read::{Object, ObjectSection};
        let obj = object::File::parse(bytes).unwrap();
        obj.section_by_name(".text").unwrap().data().unwrap().to_vec()
    };
    assert_eq!(text_of(&elf), text_of(&plain));
}
