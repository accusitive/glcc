//! Adapter for the in-repo machine-code backend (`glcc_codegen`).

use glcc_frontend::target::{Arch, Env, Os};
use glcc_mir::Module;

use crate::{BackendError, EmitOptions, Emitted, MirBackend, Target, support};

/// MIR → machine IR → regalloc2 → encoded object, without Cranelift.
///
/// x86-64, AArch64, and big-endian PowerPC64 Linux, integer and F32/F64
/// code, plus Windows x86-64 (Win64 calling convention, COFF objects).
/// C code works for both Windows flavors; C++ exception handling only
/// works on mingw, whose Itanium ABI personality the SEH metadata names
/// (MSVC needs its own `__CxxFrameHandler` tables). `pic` routes external data addresses through the GOT on x86-64
/// ELF (other targets ignore it). MIR optimization happens before
/// the backend runs; `opt_level` reaches only layout choices that
/// are not MIR's to make (size levels drop alignment padding).
#[derive(Debug, Default, Clone, Copy)]
pub struct NativeBackend;

impl NativeBackend {
    /// The adapter value. Backends are stateless, so any number can be
    /// created or shared.
    pub const fn new() -> Self {
        NativeBackend
    }
}

/// The `glcc_codegen` architecture for `target`, when this backend has
/// one. `supports` and `emit` both go through this, so they cannot
/// disagree about which targets exist.
fn codegen_arch(target: &Target, soft_float: bool, aarch64_soft_float: bool) -> Option<glcc_codegen::Arch> {
    match (target.arch, target.os) {
        (Arch::X86_64, Os::Windows) => Some(glcc_codegen::Arch::X86_64Win),
        (Arch::X86_64, _) => Some(glcc_codegen::Arch::X86_64),
        (Arch::Aarch64, _) if aarch64_soft_float => Some(glcc_codegen::Arch::Aarch64Soft),
        (Arch::Aarch64, _) => Some(glcc_codegen::Arch::Aarch64),
        (Arch::Riscv64, _) if soft_float => Some(glcc_codegen::Arch::Riscv64Soft),
        (Arch::Riscv64, _) => Some(glcc_codegen::Arch::Riscv64),
        (Arch::Ppc64, Os::Ps3) => Some(glcc_codegen::Arch::Ppc64Ps3),
        (Arch::Ppc64, Os::Xenon) => Some(glcc_codegen::Arch::Ppc64Xenon),
        (Arch::Ppc64, _) => Some(glcc_codegen::Arch::Ppc64),
        // WebAssembly is the `wasm` backend's target, not a machine
        // codegen this backend has an `Arch` for.
        (Arch::Wasm32, _) => None,
    }
}

impl MirBackend for NativeBackend {
    fn name(&self) -> &'static str {
        "native"
    }

    fn takes_asm_prefix(&self) -> bool {
        true
    }

    fn supports(&self, target: &Target) -> bool {
        let os_supported = match (target.os, target.arch) {
            (Os::Linux, _) => true,
            (Os::Ps3, Arch::Ppc64) => true,
            (Os::Ps3, _) => false,
            (Os::Xenon, Arch::Ppc64) => true,
            (Os::Xenon, _) => false,
            // Win64 codegen exists for x86-64 only. Both toolchain
            // flavors use the same calling convention and COFF object
            // format; only the unwind personality differs.
            (Os::Windows, Arch::X86_64) => true,
            (Os::Windows, _) => false,
            (Os::Wasm, _) => false,
        };
        os_supported && codegen_arch(target, false, false).is_some()
    }

    fn emit(&self, module: &Module, options: &EmitOptions) -> Result<Emitted, BackendError> {
        if let Some(path) = std::env::var_os("GLCC_NATIVE_MIR_DUMP") {
            let text = glcc_mir::display::dump_module(module);
            if let Err(error) = std::fs::write(&path, text) {
                eprintln!("glcc: warning: cannot write MIR dump '{}': {error}", std::path::Path::new(&path).display());
            }
        }
        let arch = codegen_arch(&options.target, options.riscv_soft_float, options.aarch64_soft_float).ok_or_else(|| support::unsupported("this target"))?;
        if !self.supports(&options.target) {
            return Err(support::unsupported("this target"));
        }
        if support::has_personality(module) {
            if !matches!(arch, glcc_codegen::Arch::X86_64 | glcc_codegen::Arch::X86_64Win) {
                return Err(support::unsupported("exception handling on this target"));
            }
            // The Windows SEH metadata names the mingw Itanium-ABI
            // personality; MSVC's C++ EH uses its own handler tables.
            if options.target.os == Os::Windows && options.target.env == Env::Msvc {
                return Err(support::unsupported("C++ exception handling with the MSVC toolchain"));
            }
        }
        // want_asm=false: the driver discards the printer's listing,
        // so object::emit skips building it. GLCC_NATIVE_DUMP still
        // works: object::emit upgrades want_asm when that env var is
        // set, and the listing is printed below.
        let output = glcc_codegen::emit_module_with_asm_text(
            module,
            arch,
            options.debug,
            options.kernel_code_model,
            options.pic,
            false,
            &options.asm_text,
            options.opt_level,
        )
        .map_err(|error| format!("code generation failed: {error}"))?;
        // `CodegenOutput::asm` is the printer's disassembly listing for
        // humans, not GAS text: it is not assembled or appended to the
        // translation unit. `GLCC_NATIVE_DUMP` asks to see it on stderr.
        if !output.asm.is_empty() && std::env::var_os("GLCC_NATIVE_DUMP").is_some() {
            eprintln!("{}", output.asm);
        }
        Ok(Emitted::new(output.object, String::new()))
    }
}
