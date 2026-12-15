//! Adapter for the production Cranelift backend (`glcc_lower_cl`).
//!
//! This reproduces the driver's Cranelift object pipeline exactly:
//! Clif lowering (optionally collecting DWARF records), then the
//! finished-object patchups â€” `.init_array`, Win64 `.pdata`/`.xdata`,
//! our own Itanium `.eh_frame`/`.gcc_except_table`, and `__ptr32`
//! 32-bit relocations â€” and finally the `.debug_*` sections. Patchup
//! failures degrade to a warning on stderr, as they always have.

use std::collections::HashMap;

use cranelift_codegen::settings::{self, Configurable};
use cranelift_module::default_libcall_names;
use cranelift_object::{ObjectBuilder, ObjectModule, ObjectProduct};
use glcc_frontend::target::{Arch, Env, Os};
use glcc_mir::Module;
use object::write::{Relocation, SymbolId, SymbolSection};
use object::{RelocationEncoding, RelocationFlags, RelocationKind};

use crate::{BackendError, EmitOptions, Emitted, MirBackend, Target, support};

use super::winunwind;

/// MIR â†’ Cranelift CLIF â†’ object, with our own EH/unwind/DWARF
/// emission on top.
///
/// Supports every frontend target (x86-64 Linux and Windows, AArch64,
/// RISC-V 64). This is the only backend that emits exception-handling
/// modules.
#[derive(Debug, Default, Clone, Copy)]
pub struct CraneliftBackend;

impl CraneliftBackend {
    /// The adapter value. Backends are stateless, so any number can be
    /// created or shared.
    pub const fn new() -> Self {
        CraneliftBackend
    }
}

impl MirBackend for CraneliftBackend {
    fn name(&self) -> &'static str {
        "cranelift"
    }

    fn supports(&self, target: &Target) -> bool {
        // Cranelift has no big-endian PowerPC64 backend and no
        // WebAssembly lowering (that is the `wasm` backend's target).
        !matches!(target.arch, Arch::Ppc64 | Arch::Wasm32)
    }

    fn takes_asm_prefix(&self) -> bool {
        true
    }

    fn emit(&self, module: &Module, options: &EmitOptions) -> Result<Emitted, BackendError> {
        let target = options.target;
        let cl_target = glcc_lower_cl::Target {
            arch: match target.arch {
                Arch::X86_64 => glcc_lower_cl::Arch::X86_64,
                Arch::Aarch64 => glcc_lower_cl::Arch::Aarch64,
                Arch::Riscv64 => glcc_lower_cl::Arch::Riscv64,
                Arch::Ppc64 => return Err("cranelift does not support big-endian PowerPC64".into()),
                // WebAssembly is not a Cranelift ISA here; `supports`
                // already refuses the target, so reaching this is a
                // caller bug.
                Arch::Wasm32 => panic!("cranelift backend has no WebAssembly lowering; use -fbackend=wasm"),
            },
            os: match target.os {
                Os::Linux => glcc_lower_cl::Os::Linux,
                Os::Windows => glcc_lower_cl::Os::Windows,
                Os::Ps3 | Os::Xenon => return Err("cranelift does not support big-endian PowerPC64".into()),
                Os::Wasm => panic!("cranelift backend has no WebAssembly lowering; use -fbackend=wasm"),
            },
            env: match target.env {
                Env::Msvc => glcc_lower_cl::Env::Msvc,
                Env::Gnu => glcc_lower_cl::Env::Gnu,
            },
        };

        let mut flag_builder = settings::builder();
        flag_builder.set("opt_level", options.opt_level.flag()).expect("known opt level");
        flag_builder.set("is_pic", if options.pic { "true" } else { "false" }).expect("pic");
        // Cranelift's MachInst verifier is a dev-time safety net; our own
        // MIR verifier still runs in every build.
        flag_builder
            .set("enable_verifier", if cfg!(debug_assertions) { "true" } else { "false" })
            .expect("verifier");
        // TLS access (`tls_value` for the x86-64 foreign-variadic
        // trampoline) has no lowering unless a model is selected;
        // `elf_gd` lowers on all supported ISAs.
        flag_builder.set("tls_model", "elf_gd").expect("tls model");
        // GCC aligns functions to 16 bytes by default; cranelift's
        // default is 1. The Itanium member-pointer representation
        // relies on direct function addresses having bit 0 clear
        // (odd means virtual-index), so an odd-aligned function
        // entry misclassifies as a virtual member function.
        flag_builder
            .set("log2_min_function_alignment", "4")
            .expect("function alignment");
        // MSVC has no 128-bit float and no i128: Win64 passes `F128`
        // (indirectly) and splits `I128` the way LLVM does. Our own
        // runtime is compiled with the same setting, so internal
        // `__glcc_*` calls agree by construction.
        if target.os == Os::Windows {
            flag_builder.set("enable_llvm_abi_extensions", "true").expect("llvm abi extensions");
        }
        let flags = settings::Flags::new(flag_builder);

        // SSSE3 instructions are selected only with the feature on,
        // and the baseline triples leave it off; a module that uses
        // the SSSE3 intrinsics has opted into the instruction set.
        let uses_sssea = target.arch == Arch::X86_64 && module.funcs.iter().flat_map(|f| &f.insts).any(|i| matches!(i.kind, glcc_mir::InstKind::Sssea { .. }));
        let uses_sse41 = target.arch == Arch::X86_64 && module.funcs.iter().flat_map(|f| &f.insts).any(|i| matches!(i.kind, glcc_mir::InstKind::Sse41 { .. }));
        let isa: cranelift_codegen::isa::OwnedTargetIsa = if target.is_native() {
            let mut builder = cranelift_native::builder().expect("native isa");
            if uses_sssea || uses_sse41 {
                builder.enable("ssse3").expect("ssse3 flag");
            }
            if uses_sse41 {
                builder.enable("sse41").expect("sse41 flag");
            }
            builder.finish(flags).expect("isa flags")
        } else {
            let mut builder = cranelift_codegen::isa::lookup(target.isa_triple().parse().expect("known target triple")).expect("known isa");
            if uses_sssea || uses_sse41 {
                builder.enable("ssse3").expect("ssse3 flag");
            }
            if uses_sse41 {
                builder.enable("sse41").expect("sse41 flag");
            }
            builder.finish(flags).expect("isa flags")
        };
        let mut builder = ObjectBuilder::new(isa.clone(), "glcc", default_libcall_names()).expect("object builder");
        // EH modules take over `.eh_frame` entirely (personality CIE +
        // LSDAs; see glcc_lower_cl::ehframe), so cranelift's own emission
        // must stay off there. Otherwise always emit `.eh_frame` so
        // backtraces work with or without `-g`: the DWARF variable
        // locations are CFA-relative, so gdb needs the CFI to resolve
        // them too.
        builder.unwind_info(!support::has_personality(module));

        let mut obj = ObjectModule::new(builder);
        // File-scope asm rides in front of the wrapper text the
        // lowering appends; the driver assembles the concatenation.
        let mut asm = options.asm_text.clone();
        let mut unwind = Vec::new();
        let mut eh = Vec::new();
        let bytes = if options.debug {
            let (ids, lowered, narrow) = glcc_lower_cl::lower_module_with_debug(module, &mut obj, cl_target, &mut asm, &mut unwind, &mut eh);
            let mut product = obj.finish();
            finish_product(&mut product, module, &ids, &unwind, &eh, &isa, &narrow, target);
            let ObjectProduct { mut object, .. } = product;
            glcc_dwarf::emit_with_debug(&mut object, &lowered, module);
            object.write().expect("object write")
        } else {
            let (ids, narrow) = glcc_lower_cl::lower_module_collecting_with_ids(module, &mut obj, cl_target, &mut asm, &mut unwind, &mut eh);
            let mut product = obj.finish();
            finish_product(&mut product, module, &ids, &unwind, &eh, &isa, &narrow, target);
            product.emit().expect("object emit")
        };
        Ok(Emitted::new(bytes, asm))
    }
}

/// Apply the patchups that operate on the finished object: constructors,
/// Win64 unwind tables, our own EH frame, and `__ptr32` relocations. This
/// runs before the debug sections are appended (and before the bytes are
/// written) so both lowering paths share it.
fn finish_product(
    product: &mut ObjectProduct,
    module: &Module,
    ids: &HashMap<glcc_mir::Func, cranelift_module::FuncId>,
    unwind: &[glcc_lower_cl::WinUnwindEntry],
    eh: &[glcc_lower_cl::FuncEh],
    isa: &cranelift_codegen::isa::OwnedTargetIsa,
    narrow: &[glcc_lower_cl::NarrowReloc],
    target: Target,
) {
    emit_init_array(product, module, ids, target);
    if let Err(error) = winunwind::emit(product, unwind) {
        eprintln!("glcc: warning: {error}");
    }
    emit_eh_frame(product, eh, isa, target);
    apply_narrow_relocs(product, narrow);
}

/// Append our own `.eh_frame` + `.gcc_except_table` for EH modules (the
/// plain-CFI case keeps cranelift's section). Windows has no DWARF
/// unwinder: its C++ runtime uses SEH tables, and Cranelift's Windows
/// calling convention has no exceptional edges, so `invoke` lowers as a
/// plain call there and a `throw` cannot be caught.
fn emit_eh_frame(product: &mut ObjectProduct, eh: &[glcc_lower_cl::FuncEh], isa: &cranelift_codegen::isa::OwnedTargetIsa, target: Target) {
    if !eh.iter().any(|func| func.eh) {
        return;
    }
    if target.os == Os::Windows {
        eprintln!("glcc: warning: C++ exception handling is not implemented for Windows; throw will call std::terminate");
        return;
    }
    if let Err(error) = glcc_lower_cl::emit_unwind(product, eh, &[], &**isa) {
        eprintln!("glcc: warning: cannot emit EH unwind metadata: {error}");
    }
}

/// Append the constructor table for the module's declared constructors.
/// The lowerings hand back the MIR Func â†’ Cranelift FuncId map; a
/// target without an emitter (MSVC) degrades to a warning, like
/// winunwind.
fn emit_init_array(product: &mut ObjectProduct, module: &Module, ids: &HashMap<glcc_mir::Func, cranelift_module::FuncId>, target: Target) {
    if module.init_funcs.is_empty() {
        return;
    }
    let table = match (target.os, target.env) {
        (Os::Ps3, _) => {
            eprintln!("glcc: warning: cannot emit .init_array for PS3");
            return;
        }
        (Os::Xenon, _) => {
            eprintln!("glcc: warning: cannot emit .init_array for Xenon");
            return;
        }
        (Os::Linux, _) => glcc_lower_cl::InitTable::InitArray,
        (Os::Windows, Env::Gnu) => glcc_lower_cl::InitTable::Ctors,
        (Os::Windows, Env::Msvc) => {
            eprintln!("glcc: warning: cannot emit .init_array: no .CRT$XCU emission for MSVC objects");
            return;
        }
        (Os::Wasm, _) => panic!("cranelift backend has no WebAssembly lowering; use -fbackend=wasm"),
    };
    let mapped: Vec<cranelift_module::FuncId> = module.init_funcs.iter().map(|func| ids[func]).collect();
    if let Err(error) = glcc_lower_cl::emit_init_table(product, &mapped, table) {
        eprintln!("glcc: warning: cannot emit .init_array: {error}");
    }
}

/// Patch a `__ptr32` object's 32-bit address relocations into the
/// emitted object. Cranelift's data descriptor only offers pointer-width
/// relocations, so `define_global` leaves these fields zeroed and hands
/// them here; the object writer turns each into a format-appropriate
/// 4-byte absolute reloc (`R_X86_64_32`, `IMAGE_REL_AMD64_ADDR32`) over
/// the zeroed image.
fn apply_narrow_relocs(product: &mut ObjectProduct, narrow: &[glcc_lower_cl::NarrowReloc]) {
    use glcc_lower_cl::NarrowTarget;

    for reloc in narrow {
        let container = product.data_symbol(reloc.container);
        let SymbolSection::Section(section) = product.object.symbol(container).section else {
            panic!("__ptr32 reloc container has no section");
        };
        let place = product.object.symbol(container).value + reloc.offset;
        let symbol: SymbolId = match reloc.target {
            NarrowTarget::Data(id) => product.data_symbol(id),
            NarrowTarget::Func(id) => product.function_symbol(id),
        };
        let relocation = Relocation {
            offset: place,
            symbol,
            addend: reloc.addend,
            flags: RelocationFlags::Generic {
                kind: RelocationKind::Absolute,
                encoding: RelocationEncoding::Generic,
                size: 32,
            },
        };
        product.object.add_relocation(section, relocation).expect("__ptr32 relocation");
    }
}
