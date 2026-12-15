//! Statement-level AST shared by the syntax frontends, plus the x86
//! operand model (`X86Insn`/`Operand`), which mirrors nasm's
//! `struct operand` (opflags-driven) so the generated instruction tables
//! match against it directly.

use crate::arch::Insn;
use crate::expr::Expr;

/// opflags_t constants (values from nasm's `include/opflags.h`).
pub mod op {
    pub const REGISTER: u64 = 1;
    pub const IMMEDIATE: u64 = 2;
    pub const REGMEM: u64 = 4;
    pub const MEMORY: u64 = 8 | REGMEM;

    pub const BITS8: u64 = 1 << 32;
    pub const BITS16: u64 = 1 << 33;
    pub const BITS32: u64 = 1 << 34;
    pub const BITS64: u64 = 1 << 35;
    /// x87 80-bit extended-precision memory operands (`fldt`, `fstpt`).
    pub const BITS80: u64 = 1 << 36;
    pub const BITS128: u64 = 1 << 37;
    pub const BITS256: u64 = 1 << 38;
    pub const BITS512: u64 = 1 << 39;
    pub const SIZE_MASK: u64 = 0xffff << 32;

    pub const FAR: u64 = 1 << 40;
    pub const NEAR: u64 = 1 << 41;
    pub const SHORT: u64 = 1 << 42;
    pub const ABS: u64 = 1 << 43;

    pub const TO: u64 = 1 << 4;
    pub const COLON: u64 = 1 << 5;
    pub const STRICT: u64 = 1 << 6;

    pub const REG_CLASS_GPR: u64 = 1 << (7 + 1);
    pub const REG_CLASS_SREG: u64 = 1 << (7 + 2);
    pub const REG_CLASS_FPUREG: u64 = 1 << (7 + 3);
    pub const REG_CLASS_RM_MMX: u64 = 1 << (7 + 4);
    pub const REG_CLASS_RM_XMM: u64 = 1 << (7 + 5);
    pub const REG_CLASS_RM_YMM: u64 = 1 << (7 + 6);
    pub const REG_CLASS_RM_ZMM: u64 = 1 << (7 + 7);
    pub const REG_CLASS_OPMASK: u64 = 1 << (7 + 8);
    pub const REG_CLASS_BND: u64 = 1 << (7 + 9);
    pub const REG_CLASS_RM_TMM: u64 = 1 << (7 + 10);
    pub const REG_CLASS_VECTOR: u64 = REG_CLASS_RM_XMM | REG_CLASS_RM_YMM | REG_CLASS_RM_ZMM | REG_CLASS_RM_TMM;

    pub const RN_L16: u64 = 1 << (10 + 18);
    pub const RN_ZERO: u64 = (1 << (11 + 18)) | RN_L16;
    pub const RN_NZERO: u64 = (1 << (12 + 18)) | RN_L16;

    /// VSIB memory subclasses by index-register vector size.
    pub const XMEM: u64 = (1 << (18 + 2)) | MEMORY;
    pub const YMEM: u64 = (1 << (18 + 3)) | MEMORY;
    pub const ZMEM: u64 = (1 << (18 + 4)) | MEMORY;

    pub const REG_EA: u64 = REGMEM | REGISTER;
    pub const RM_GPR: u64 = REG_CLASS_GPR | REGMEM;
    pub const RM_BND: u64 = REG_CLASS_BND | REGMEM;
    pub const REG_GPR: u64 = REG_CLASS_GPR | REG_EA;
    pub const FPUREG: u64 = REG_CLASS_FPUREG | REGISTER;
    pub const RM_MMX: u64 = REG_CLASS_RM_MMX | REGMEM;
    pub const MMXREG: u64 = REG_CLASS_RM_MMX | REG_EA;
    pub const RM_XMM: u64 = REG_CLASS_RM_XMM | REGMEM;
    pub const XMMREG: u64 = REG_CLASS_RM_XMM | REG_EA;
    pub const RM_YMM: u64 = REG_CLASS_RM_YMM | REGMEM;
    pub const YMMREG: u64 = REG_CLASS_RM_YMM | REG_EA;
    pub const RM_ZMM: u64 = REG_CLASS_RM_ZMM | REGMEM;
    pub const ZMMREG: u64 = REG_CLASS_RM_ZMM | REG_EA;
    pub const RM_OPMASK: u64 = REG_CLASS_OPMASK | REGMEM;
    pub const OPMASKREG: u64 = REG_CLASS_OPMASK | REG_EA;

    pub const REG8: u64 = REG_GPR | BITS8;
    pub const REG_HIGH: u64 = REG8 | RN_NZERO | (1 << (18 + 3));

    pub const MEM_OFFS: u64 = (1 << 18) | MEMORY;
    pub const IP_REL: u64 = (1 << (18 + 1)) | MEMORY;
    pub const RM_L16: u64 = RN_L16 | REGMEM;
    pub const RM_ZERO: u64 = RN_ZERO | REGMEM;
    pub const RM_NZERO: u64 = RN_NZERO | REGMEM;
    /// All r/m classes a memory operand can match (nasm MEMORY_ANY).
    pub const MEMORY_ANY: u64 = MEMORY | RM_GPR | RM_MMX | RM_XMM | RM_YMM | RM_ZMM | RM_L16 | RM_ZERO | RM_NZERO | RM_OPMASK | RM_BND;
    /// RM_SEL: valid segment selector class (added to unsized r/m).
    pub const RM_SEL: u64 = (1 << (18 + 13)) | REGMEM;

    pub const IMM_NORMAL: u64 = (1 << 18) | IMMEDIATE;
    pub const UNITY: u64 = (1 << (18 + 1)) | IMMEDIATE;
    pub const SBYTEWORD: u64 = (1 << (18 + 2)) | IMMEDIATE;
    pub const SBYTEDWORD: u64 = (1 << (18 + 3)) | IMMEDIATE;
    pub const SDWORD: u64 = (1 << (18 + 4)) | IMMEDIATE;
    pub const UDWORD: u64 = (1 << (18 + 5)) | IMMEDIATE;
    pub const FOURBITS: u64 = (1 << (18 + 6)) | IMMEDIATE;
    pub const IMM_KNOWN: u64 = (1 << (18 + 7)) | IMMEDIATE;
    pub const BYTEEXTMASK: u64 = SBYTEWORD | SBYTEDWORD;
    pub const DWORDEXTMASK: u64 = SDWORD | UDWORD;

    pub const REGSET_MASK: u64 = 0x1f << 48;
}

/// eaflags constants (nasm `enum ea_flags`).
pub mod eaf {
    pub const BYTEOFFS: u32 = 1;
    pub const WORDOFFS: u32 = 2;
    pub const TIMESTWO: u32 = 4;
    pub const REL: u32 = 8;
    pub const ABS: u32 = 16;
    pub const MIB: u32 = 32;
    pub const SIB: u32 = 64;
}

/// One instruction operand, the moral equivalent of nasm's
/// `struct operand`. Expressions are evaluated before matching.
#[derive(Clone, Debug)]
pub struct Operand {
    /// opflags_t: operand class/size/subclass.
    pub ty: u64,
    /// Index into `insns_gen::REGS`, or -1.
    pub basereg: i32,
    pub indexreg: i32,
    pub scale: u8,
    /// Segment override register index, or -1.
    pub seg: i32,
    /// Memory displacement expression.
    pub disp: Option<Expr>,
    /// Immediate expression.
    pub imm: Option<Expr>,
    pub eaflags: u32,
    /// EVEX opmask decorator `{kN}`: REGS index of the k register.
    pub mask: i32,
    /// EVEX `{z}` zeroing on this operand.
    pub zero: bool,
    /// EVEX broadcast `{1toN}` on this operand.
    pub bcast: bool,
    /// Broadcast factor N of `{1toN}` (0 when not broadcast).
    pub bcast_n: u32,
    /// Explicit Intel size-word byte size (`dword` = 4, ...), 0 if none.
    pub mem_size: u8,
    /// APX DFV flag mask from a `{dfv=...}` decorator (of=8, sf=4, zf=2, cf=1).
    pub dfv: u8,
    /// EVEX embedded rounding `{rn-sae}` etc: 0=rn, 1=rd, 2=ru, 3=rz.
    pub round: i8,
    /// EVEX `{sae}` suppress-all-exceptions on this operand.
    pub sae: bool,
}

impl Operand {
    pub fn imm(expr: Expr) -> Operand {
        Operand {
            ty: op::IMMEDIATE,
            basereg: -1,
            indexreg: -1,
            scale: 0,
            seg: -1,
            disp: None,
            imm: Some(expr),
            eaflags: 0,
            mask: -1,
            zero: false,
            bcast: false,
            bcast_n: 0,
            mem_size: 0,
            dfv: 0,
            round: -1,
            sae: false,
        }
    }

    pub fn reg(id: i32, flags: u64) -> Operand {
        Operand {
            ty: flags,
            basereg: id,
            indexreg: -1,
            scale: 0,
            seg: -1,
            disp: None,
            imm: None,
            eaflags: 0,
            mask: -1,
            zero: false,
            bcast: false,
            bcast_n: 0,
            mem_size: 0,
            dfv: 0,
            round: -1,
            sae: false,
        }
    }
}

/// One x86 instruction (AT&T- or Intel-syntax source).
#[derive(Clone, Debug)]
pub struct X86Insn {
    /// Index into `insns_gen::MNEMONICS`.
    pub opcode: usize,
    /// Instruction prefixes (lock/rep/...), lowercased.
    pub prefixes: Vec<String>,
    pub operands: Vec<Operand>,
    /// Assembly mode width (16/32/64) from `.code16/32/64` / `bits`.
    pub bits: u8,
    /// `.code16gcc` mode (16-bit code with 32-bit defaults).
    pub gcc16: bool,
    pub line: u32,
}

/// Data items in `db`/`dw`/... lists.
#[derive(Clone, Debug)]
pub enum DataItem {
    /// A string literal contributes its bytes verbatim.
    Str(Vec<u8>),
    /// An expression laid out in the directive's element size.
    Expr(Expr),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SectionFlags {
    Text,
    Data,
    Bss,
    Rodata,
    /// Non-allocated metadata such as `.debug_info` (ELF `SHT_PROGBITS`
    /// with no `SHF_ALLOC`).
    Debug,
    /// Initialized thread-local data (ELF `.tdata`, `SHF_TLS`).
    TlsData,
    /// Zero-initialized thread-local data (ELF `.tbss`, `SHT_NOBITS`
    /// with `SHF_TLS`).
    TlsBss,
    Custom {
        write: bool,
        exec: bool,
        nobits: bool,
        align: Option<u64>,
    },
    /// RISC-V `.riscv.attributes` (SHT_RISCV_ATTRIBUTES).
    RiscvAttributes,
}

/// A `.attribute` directive value: a quoted string or an integer.
#[derive(Clone, Debug)]
pub enum AttrVal {
    Str(String),
    Int(i64),
}

#[derive(Clone, Debug)]
pub struct SectionSpec {
    pub name: String,
    pub flags: SectionFlags,
    pub align: Option<u64>,
}

#[derive(Clone, Debug)]
pub enum Stmt {
    Label(String, u32),
    Data {
        size: u8,
        items: Vec<DataItem>,
        line: u32,
    },
    /// AArch64 `.inst expr`: a 4-byte instruction word. In an
    /// executable section GNU as aligns it to 4 bytes (zero pad)
    /// and raises the section alignment to 4.
    Inst4 {
        items: Vec<DataItem>,
        line: u32,
    },
    Reserve {
        size: u8,
        count: Expr,
        line: u32,
    },
    Align {
        value: Expr,
        /// GAS `.align n, fill`: explicit fill byte (None = default).
        fill: Option<Expr>,
        /// GAS `.align n, fill, max`: skip padding beyond this many bytes.
        max: Option<Expr>,
        line: u32,
    },
    /// GAS `.org expr`: zero-fill up to the given absolute offset in
    /// the current section (typically `label + const`, e.g. the
    /// kernel's `.org 2b+%c3` bug-table padding).
    Org(Expr, u32),
    Insn(Insn),
    Global(Vec<String>, u32),
    /// GAS `.local`: mark symbols local (a following `.comm` for one
    /// allocates in `.bss` instead of SHN_COMMON).
    Local(Vec<String>, u32),
    /// GAS `.struct`: start a throwaway measurement section at
    /// offset 0 (discarded at the next section switch or
    /// `.endstruct`); `.` inside measures instruction lengths.
    StructStart(u32),
    /// GAS `.endstruct`.
    EndStruct(u32),
    /// GAS `.size name, expr`: record a symbol's size (for `@SIZE`).
    Size {
        name: String,
        value: Expr,
        line: u32,
    },
    /// RISC-V `.attribute tag, value`.
    RiscvAttribute {
        tag: u32,
        value: AttrVal,
        line: u32,
    },
    /// GAS `.weak`: global binding with weak precedence at link time.
    Weak(Vec<String>, u32),
    Extern(Vec<String>, u32),
    Section(SectionSpec),
    /// `.pushsection`: like `.section` but the section active before it
    /// is saved for the matching `.popsection`.
    PushSection(SectionSpec),
    /// `.popsection` / `.previous`: restore a section saved by
    /// `.pushsection` / `.section`.
    PopSection(u32),
    Previous(u32),
    /// GAS `.subsection n`: switch to subsection `n` of the current
    /// section (contents are concatenated after the main section, in
    /// subsection order, at assembly end).
    Subsection(u32, u32),
    /// GAS `.set`/`symbol =`: define or reassign a symbol to an
    /// expression value (absolute, or section-relative via `.`).
    Set {
        name: String,
        value: Expr,
        line: u32,
    },
    /// Default operand size (`bits 16/32/64`); only 64 is supported.
    Bits(u8, u32),
    /// `.code16gcc`: 16-bit code with 32-bit defaults (affects
    /// far-direct offset sizes and operand-size defaults).
    BitsGcc16(u8, u32),
    /// A directive with no encoding effect (`.cfi_*`, `.ident`, ...).
    Ignored(u32),
    /// RISC-V `.option` toggle: 0 = push, 1 = pop, 2 = norvc on,
    /// 3 = norvc off.
    OptionCtl(u8, u32),
    /// `.incbin "file"[, skip[, count]]`: raw bytes from a file.
    IncBin {
        path: String,
        skip: Expr,
        count: Expr,
        line: u32,
    },
    /// GAS `.rept <count>` ... `.endr` whose count only the assembler
    /// can evaluate (label differences like `(662b-661b) / 4`): the
    /// body is spliced into the pass `count` times at assembly time.
    Rept {
        count: Expr,
        body: Vec<Stmt>,
        line: u32,
    },
    /// `times N <inner>`; N must eventually be constant.
    Times {
        count: Expr,
        inner: Box<Stmt>,
        line: u32,
    },
    /// GAS `.comm`/`.lcomm`: tentative definition carved out of .bss.
    Comm {
        name: String,
        size: Expr,
        align: Option<u64>,
        global: bool,
        line: u32,
    },
    /// GAS `.uleb128`/`.sleb128`: one LEB128-encoded value per item.
    Lleb {
        signed: bool,
        items: Vec<Expr>,
        line: u32,
    },
    /// GAS x86 `.nops count[, max]`: pad with GNU's NOP sequences.
    Nops {
        count: Expr,
        max: Option<Expr>,
        line: u32,
    },
    /// GAS `.hidden`/`.internal`/`.protected`: symbol visibility
    /// (ELF STV_* value) for the named symbols.
    Visibility {
        names: Vec<String>,
        vis: u8,
        line: u32,
    },
    /// GAS `.intel_syntax` (true) / `.att_syntax` (false): dialect
    /// switch for following lines; no encoding effect itself. The
    /// second flag is `noprefix` (registers written without `%`).
    IntelSyntax(bool, bool, u32),
    /// GAS `.arch <name>`: CPU restriction for following lines. Only
    /// affects which bare names count as registers in noprefix mode.
    Arch(String, u32),
    /// GAS `.bundle_lock [on|off]` / `.bundle_unlock`: align the
    /// next instruction to the bundle boundary (`.bundle_align_mode`).
    BundleLock(bool, u32),
    /// GAS `.bundle_align_mode <exp>`: bundle size is 2^exp bytes.
    BundleAlign(i64, u32),
    /// GAS `.insn`: a raw encoding with fully computed prefix/opcode
    /// bytes; only the ModRM displacement field is resolved at
    /// assembly time (it may be symbolic).
    InsnRaw {
        prefix: Vec<u8>,
        opcode: Vec<u8>,
        reg_field: u8,
        rm: Option<RawRm>,
        /// Immediate operands with optional `{:uN}` size hints.
        imm: Vec<(Expr, Option<u8>)>,
        /// Compressed-displacement shift for EVEX disp8*N forms.
        disp_shift: u32,
        force_disp8: bool,
        force_disp32: bool,
        line: u32,
    },
}

/// The r/m operand of an `.insn` encoding.
#[derive(Clone, Debug)]
pub enum RawRm {
    Reg(i32),
    Mem {
        base: Option<i32>,
        index: Option<i32>,
        scale: u8,
        disp: Expr,
        rel: bool,
        force_sib: bool,
    },
}

impl Stmt {
    pub fn line(&self) -> u32 {
        match self {
            Stmt::Label(_, l)
            | Stmt::IncBin { line: l, .. }
            | Stmt::Data { line: l, .. }
            | Stmt::Inst4 { line: l, .. }
            | Stmt::Reserve { line: l, .. }
            | Stmt::Align { line: l, .. }
            | Stmt::Org(_, l)
            | Stmt::Global(_, l)
            | Stmt::Local(_, l)
            | Stmt::RiscvAttribute { line: l, .. }
            | Stmt::Size { line: l, .. }
            | Stmt::StructStart(l)
            | Stmt::EndStruct(l)
            | Stmt::Weak(_, l)
            | Stmt::Extern(_, l)
            | Stmt::Bits(_, l)
            | Stmt::BitsGcc16(_, l)
            | Stmt::Ignored(l)
            | Stmt::OptionCtl(_, l)
            | Stmt::Rept { line: l, .. }
            | Stmt::Times { line: l, .. }
            | Stmt::Comm { line: l, .. }
            | Stmt::Lleb { line: l, .. }
            | Stmt::Nops { line: l, .. }
            | Stmt::Visibility { line: l, .. }
            | Stmt::IntelSyntax(_, _, l)
            | Stmt::Arch(_, l)
            | Stmt::BundleLock(_, l)
            | Stmt::BundleAlign(_, l)
            | Stmt::InsnRaw { line: l, .. }
            | Stmt::PopSection(l)
            | Stmt::Previous(l)
            | Stmt::Subsection(_, l) => *l,
            Stmt::Set { line: l, .. } => *l,
            Stmt::Insn(i) => i.line(),
            Stmt::Section(_) | Stmt::PushSection(_) => 0,
        }
    }
}
