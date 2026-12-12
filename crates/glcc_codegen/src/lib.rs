//! glcc's custom machine-code backend: MIR → machine IR → (RA,
//! scheduling, frame) → encoded objects. Architecturally: the pipeline
//! (see `pipeline()` below) is arch-neutral and pass-by-pass, targets
//! describe themselves with data (opcode/encoding/pattern tables) plus
//! a small `TargetIsa` impl, and register allocation runs on regalloc2
//! through a thin adapter. Targets that are not register machines
//! (stack VMs) skip the RA pass and encode their ISel output directly.

use isa::TargetIsa;

pub mod aarch64;
#[cfg(feature = "inline-asm")]
pub mod asm;
mod debug;
mod eh;
mod endian;
pub mod frame;
pub mod isa;
pub mod machine;
pub mod object;
pub mod peephole;
pub mod ppc64;
pub mod printer;
pub mod ra;
pub mod riscv64;
pub mod sched;
pub mod sel;
pub mod x64;
#[cfg(feature = "inline-asm")]
pub use x64::FRAG_LOCAL;
/// Fragment-local symbol spelling the fragment merge in `object`
/// compares against. With `inline-asm` off no fragment is ever
/// produced, but the comparison code still compiles.
#[cfg(not(feature = "inline-asm"))]
pub const FRAG_LOCAL: &str = "<glcc-frag-local>";

/// Machine targets the native backend supports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arch {
    X86_64,
    /// Windows x86-64: the same instruction set as [`Arch::X86_64`] with
    /// the Win64 calling convention and COFF objects.
    X86_64Win,
    Aarch64,
    /// 64-bit big-endian PowerPC (ELFv1, PS3-era PowerPC 2.02).
    Ppc64,
    /// PlayStation 3 PPE: the PS3 flavor of the PowerPC64 backend —
    /// same ELFv1-style calling convention, but ILP32 slot placement,
    /// 8-byte function descriptors and CellOS Lv-2 ELF identity.
    Ppc64Ps3,
    /// Xbox 360 Xenon: the MSVC PowerPC ABI flavor — COFF PPCBE
    /// objects, unified slots 16 bytes above the caller's SP, plain
    /// code-address function pointers, hardware division.
    Ppc64Xenon,
    /// RISC-V 64 Linux (LP64D psABI, RV64GC).
    Riscv64,
    /// RISC-V 64 with soft-float object flags (`-mabi=lp64`, the
    /// Linux kernel build): same codegen, EF_RISCV_FLOAT_ABI_SOFT
    /// objects so the link editor merges them with soft-float vdso
    /// objects. The calling convention stays LP64D internally; the
    /// kernel passes no FP by value across those boundaries.
    Riscv64Soft,
    /// AArch64 with the soft-float variadic ABI (`-mabi=lp64`, the
    /// Linux kernel build): variadic FP arguments pass in GP
    /// registers and no FP register save area is spilled (which
    /// would trap before FPEN is enabled in early boot).
    Aarch64Soft,
}

impl Arch {
    pub fn isa(self) -> &'static dyn TargetIsa {
        match self {
            Arch::X86_64 => &x64::X64_ISA,
            Arch::X86_64Win => &x64::X64_WIN64_ISA,
            Arch::Aarch64 => &aarch64::A64_ISA,
            Arch::Aarch64Soft => &aarch64::A64_SOFT_ISA,
            Arch::Ppc64 => &ppc64::PPC64_ISA,
            Arch::Ppc64Ps3 => &ppc64::PPC64_PS3_ISA,
            Arch::Ppc64Xenon => &ppc64::PPC64_XENON_ISA,
            Arch::Riscv64 => &riscv64::RISCV64_ISA,
            Arch::Riscv64Soft => &riscv64::RISCV64_SOFT_ISA,
        }
    }
}

pub struct CodegenOutput {
    pub object: Vec<u8>,
    pub asm: String,
}

/// Full pipeline over one MIR module, without debug sections.
pub fn emit_module(mir: &glcc_mir::Module, arch: Arch) -> Result<CodegenOutput, String> {
    emit_module_with_debug(mir, arch, false)
}

/// Full pipeline over one MIR module. With `debug`, the object also
/// carries `.debug_info`/`.debug_line` and the rest of the DWARF set.
pub fn emit_module_with_debug(mir: &glcc_mir::Module, arch: Arch, debug: bool) -> Result<CodegenOutput, String> {
    emit_module_with_options(mir, arch, debug, false, true)
}

/// Full pipeline with target code-model options. With `want_asm`,
/// the printer's disassembly listing is built and returned in
/// `CodegenOutput.asm`; without it the listing is skipped entirely.
/// The driver backend passes false (it discards the listing), while
/// `emit_module` / tests that inspect the listing pass true.
pub fn emit_module_with_options(mir: &glcc_mir::Module, arch: Arch, debug: bool, kernel_code_model: bool, want_asm: bool) -> Result<CodegenOutput, String> {
    emit_module_with_asm_text(mir, arch, debug, kernel_code_model, false, want_asm, "", glcc_mir::OptLevel::Speed)
}

/// Like [`emit_module_with_options`], plus the translation unit's
/// file-scope assembler text (top-level `asm(...)` statements and, on
/// targets without in-place naked functions, naked bodies). The text
/// is assembled with glasm and merged into the object in process, so
/// the driver needs no sidecar object for it. `opt_level` is the
/// driver's optimization level: size levels drop function and loop
/// alignment padding (see `object::emit`).
pub fn emit_module_with_asm_text(
    mir: &glcc_mir::Module,
    arch: Arch,
    debug: bool,
    kernel_code_model: bool,
    pic: bool,
    want_asm: bool,
    asm_text: &str,
    opt_level: glcc_mir::OptLevel,
) -> Result<CodegenOutput, String> {
    let isa = arch.isa();
    let emitted = object::emit(mir, isa, debug, kernel_code_model, pic, want_asm, asm_text, opt_level)?;
    Ok(CodegenOutput {
        object: emitted.object,
        asm: emitted.asm,
    })
}
