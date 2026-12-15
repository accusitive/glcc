//! Architecture dispatch: the statement pipeline (parsing, multi-pass
//! loop, symbol/section state) is shared, while operand syntax, encoding
//! and relocation layout are per-architecture `Backend`s.

use crate::encoding::Encoded;
use crate::expr::EvalCtx;
use object::{Architecture, Endianness};

/// Target architectures. x86_64 is the nasm-port backend; RISC-V and
/// AArch64 are purpose-built fixed-width encoders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arch {
    X86_64,
    Riscv32,
    Riscv64,
    /// RV64 with soft-float ELF flags (the Linux kernel's `-mabi=lp64`
    /// objects): same encodings, EF_RISCV_FLOAT_ABI_SOFT.
    Riscv64Soft,
    Aarch64,
    /// 64-bit big-endian PowerPC (object identity only for now; the
    /// GAS frontend is not implemented).
    Ppc64,
    /// PlayStation 3 PPE objects: PowerPC64 with the CellOS Lv-2 ELF
    /// identity (OSABI 0x66, `elf64-powerpc-celloslv2`).
    Ppc64Ps3,
    /// Xbox 360 Xenon: the same PowerPC64 encoder, but objects are
    /// COFF PPCBE (written by the COFF writer, never ELF).
    Ppc64Xenon,
}

impl Arch {
    pub fn from_name(name: &str) -> Option<Arch> {
        match name {
            "x86_64" | "x86-64" | "amd64" => Some(Arch::X86_64),
            "riscv32" | "riscv" => Some(Arch::Riscv32),
            "riscv64" => Some(Arch::Riscv64),
            "riscv64-soft" => Some(Arch::Riscv64Soft),
            "aarch64" | "arm64" => Some(Arch::Aarch64),
            "ppc64" | "powerpc64" => Some(Arch::Ppc64),
            "ppc64ps3" | "powerpc64-ps3" => Some(Arch::Ppc64Ps3),
            "ppc64xenon" | "powerpc64-xenon" => Some(Arch::Ppc64Xenon),
            _ => None,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Arch::X86_64 => "x86_64",
            Arch::Riscv32 => "riscv32",
            Arch::Riscv64 => "riscv64",
            Arch::Riscv64Soft => "riscv64-soft",
            Arch::Aarch64 => "aarch64",
            Arch::Ppc64 => "ppc64",
            Arch::Ppc64Ps3 => "ppc64ps3",
            Arch::Ppc64Xenon => "ppc64xenon",
        }
    }

    pub(crate) fn backend(&self) -> Box<dyn Backend> {
        match self {
            #[cfg(feature = "text-asm")]
            Arch::X86_64 => Box::new(crate::x86::X86Backend),
            #[cfg(not(feature = "text-asm"))]
            Arch::X86_64 => Box::new(DisabledX86Backend),
            Arch::Riscv32 | Arch::Riscv64 => Box::new(crate::riscv::RiscvBackend { arch: *self, soft_float: false }),
            Arch::Riscv64Soft => Box::new(crate::riscv::RiscvBackend {
                arch: Arch::Riscv64,
                soft_float: true,
            }),
            Arch::Aarch64 => Box::new(crate::aarch64::A64Backend),
            Arch::Ppc64 => Box::new(crate::ppc64::Ppc64Backend),
            Arch::Ppc64Ps3 | Arch::Ppc64Xenon => Box::new(crate::ppc64::Ppc64Ps3Backend),
        }
    }
}

/// One instruction, whichever architecture it belongs to.
#[derive(Clone, Debug)]
pub enum Insn {
    X86(crate::insn::X86Insn),
    Riscv(crate::riscv::Insn),
    Aarch64(crate::aarch64::Insn),
    Ppc64(crate::ppc64::Insn),
}

impl Insn {
    pub fn line(&self) -> u32 {
        match self {
            Insn::X86(i) => i.line,
            Insn::Riscv(i) => i.line,
            Insn::Aarch64(i) => i.line,
            Insn::Ppc64(i) => i.line,
        }
    }
}

/// Per-architecture encoder + finalizer. Everything else (sections,
/// symbols, expressions, the pass loop) is arch-neutral.
pub(crate) trait Backend {
    /// Encode one instruction into its 4..N bytes plus fixups.
    /// `relax_state` selects the form after branch relaxation (0 is the
    /// most optimistic; higher states are progressively longer).
    fn encode(&self, insn: &Insn, ctx: &EvalCtx, relax_state: u8) -> Result<Encoded, String>;

    /// Patch all resolved fixups into section data, recording
    /// relocations. Backends see the full list so paired relocations
    /// (RISC-V %pcrel_lo references its HI20 fixup) can be resolved;
    /// `symbols` may be grown for synthesized relocation targets.
    fn finalize_all(
        &self,
        sections: &mut [crate::assemble::Section],
        symbols: &mut Vec<crate::assemble::Symbol>,
        fixups: Vec<crate::assemble::Fixup>,
        relocs: &mut Vec<crate::assemble::Reloc>,
    ) -> Result<(), Vec<String>>;

    /// The next relaxation state for this fixup when the resolved
    /// displacement `delta` outgrew the current form, or None.
    fn relax_step(&self, fixup: &crate::assemble::Fixup, delta: i64, state: u8) -> Option<u8>;

    fn object_arch(&self) -> Architecture;
    fn endianness(&self) -> Endianness;
    /// ELF `e_flags` value, when the architecture needs a non-default
    /// one (PowerPC64 uses bit 0 to declare the ELFv1 ABI).
    fn e_flags(&self) -> Option<u32> {
        None
    }
    /// ELF `EI_OSABI` byte (System V unless overridden).
    fn osabi(&self) -> object::elf::OsAbi {
        object::elf::ELFOSABI_NONE
    }
    /// Fill pattern for padding in executable sections (a NOP).
    fn text_fill(&self) -> &'static [u8];
    /// The fill byte that means "use the default NOP padding" in an
    /// explicit `.align n, fill` (x86: 0x90).
    fn default_align_fill(&self) -> Option<u8> {
        None
    }
    /// Bytes for `pad` bytes of alignment padding in an executable
    /// section (GNU as emits multi-byte NOPs on x86, the repeated
    /// `text_fill` pattern elsewhere).
    fn align_pad(&self, pad: i64, _after_insn: bool, _cur_off: i64) -> Vec<u8> {
        let pat = self.text_fill();
        (0..pad.max(0) as usize).map(|i| pat[i % pat.len()]).collect()
    }
    /// Bytes for GAS `.nops count, max` (x86 only).
    fn nops(&self, _count: i64, _max: i64) -> Result<Vec<u8>, String> {
        Err("`.nops' is not supported on this architecture".into())
    }
}

/// Without `text-asm` there is no x86 encoder to dispatch to.
#[cfg(not(feature = "text-asm"))]
struct DisabledX86Backend;

#[cfg(not(feature = "text-asm"))]
impl Backend for DisabledX86Backend {
    fn encode(&self, _insn: &Insn, _ctx: &EvalCtx, _relax_state: u8) -> Result<Encoded, String> {
        Err("x86 text assembly is disabled in this build (glasm `text-asm` feature)".to_string())
    }

    fn finalize_all(
        &self,
        _sections: &mut [crate::assemble::Section],
        _symbols: &mut Vec<crate::assemble::Symbol>,
        _fixups: Vec<crate::assemble::Fixup>,
        _relocs: &mut Vec<crate::assemble::Reloc>,
    ) -> Result<(), Vec<String>> {
        Err(vec!["x86 text assembly is disabled in this build (glasm `text-asm` feature)".to_string()])
    }

    fn relax_step(&self, _fixup: &crate::assemble::Fixup, _delta: i64, _state: u8) -> Option<u8> {
        None
    }

    fn object_arch(&self) -> Architecture {
        Architecture::X86_64
    }

    fn endianness(&self) -> Endianness {
        Endianness::Little
    }

    fn text_fill(&self) -> &'static [u8] {
        &[0x90]
    }
}

/// Parse a GAS-syntax instruction line for this arch; x86 goes through
/// the AT&T translator, the other arches have native operand syntaxes.
#[cfg(feature = "text-asm")]
pub fn parse_gas_insn(
    arch: Arch,
    g: &[crate::gas::GTok],
    line_no: u32,
    lineno: usize,
    numlabels: &crate::gas::NumLabels,
    aliases: &crate::gas::RegAliases,
    noprefix: bool,
    arch_name: &str,
    bits: u8,
    equ_defs: &crate::gas::EquDefs,
) -> Result<crate::insn::Stmt, String> {
    match arch {
        Arch::X86_64 => crate::gas::parse_x86_insn(g, line_no, lineno, numlabels, aliases, noprefix, arch_name, bits, equ_defs),
        Arch::Riscv32 | Arch::Riscv64 | Arch::Riscv64Soft => crate::riscv::parse_insn(g, line_no, lineno, numlabels),
        Arch::Aarch64 => crate::aarch64::parse_insn(g, line_no, lineno, numlabels, aliases),
        Arch::Ppc64 | Arch::Ppc64Ps3 | Arch::Ppc64Xenon => crate::ppc64::parse_insn(g, line_no, lineno, numlabels),
    }
}
